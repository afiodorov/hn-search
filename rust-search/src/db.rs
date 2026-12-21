//! SQLite text/metadata store. `doc.rowid` == logical row index + 1, shared by the
//! mmap'd base and the appended tail (rowids continue past the base count).

use std::ops::Range;

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};

pub struct Doc {
    pub hn_id: String,
    pub clean_text: String,
    pub author: String,
    pub timestamp: String,
    pub doc_type: String,
    pub parent_id: Option<String>,
}

/// Idempotent: cheap no-op once the column exists. `ALTER TABLE ADD COLUMN` has
/// no `IF NOT EXISTS` in SQLite, so check `PRAGMA table_info` first — lets this
/// run on every startup instead of needing a separate one-off migration step.
fn ensure_parent_id_column(conn: &Connection) -> Result<()> {
    let mut stmt = conn.prepare("PRAGMA table_info(doc)")?;
    let has_column = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(|r| r.ok())
        .any(|name| name == "parent_id");
    if !has_column {
        conn.execute("ALTER TABLE doc ADD COLUMN parent_id TEXT", [])?;
    }
    Ok(())
}

pub fn open(path: &std::path::Path) -> Result<Connection> {
    let conn = Connection::open(path)?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    // Idempotent: cheap no-op if already present. Lets a direct hn_id lookup
    // (POST /similar, POST /docs) avoid a full table scan without a separate
    // migration step.
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hn_id ON doc(hn_id)", [])?;
    ensure_parent_id_column(&conn)?;
    ensure_author_index(&conn)?;
    Ok(conn)
}

/// The index behind `/search`'s author filter. NOCASE because HN usernames are
/// unique regardless of case and people type them loosely. Idempotent, but the
/// first run on an existing store reads the whole table (minutes on the full
/// corpus), so it says so.
fn ensure_author_index(conn: &Connection) -> Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_author')",
        [],
        |r| r.get(0),
    )?;
    if !exists {
        eprintln!("db: building idx_author (one-off, reads the whole doc table)...");
        let t = std::time::Instant::now();
        conn.execute("CREATE INDEX idx_author ON doc(author COLLATE NOCASE)", [])?;
        eprintln!("db: idx_author built in {:.1}s", t.elapsed().as_secs_f32());
    }
    Ok(())
}

/// Logical rows written by `author` (any letter case) inside `rows`, ascending.
/// The index stores rowids after the author, so the range bound costs nothing.
pub fn author_rows(conn: &Connection, author: &str, rows: Range<usize>) -> Result<Vec<usize>> {
    let mut stmt = conn.prepare_cached(
        "SELECT rowid FROM doc WHERE author = ?1 COLLATE NOCASE AND rowid > ?2 AND rowid <= ?3",
    )?;
    let out = stmt
        .query_map(rusqlite::params![author, rows.start as i64, rows.end as i64], |r| {
            Ok((r.get::<_, i64>(0)? - 1) as usize)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(out)
}

/// Total committed rows (base + tail).
pub fn total_count(conn: &Connection) -> Result<usize> {
    Ok(conn.query_row("SELECT COUNT(*) FROM doc", [], |r| r.get::<_, i64>(0))? as usize)
}

/// Largest hn_id seen (numeric); 0 when empty.
pub fn max_hn_id(conn: &Connection) -> Result<i64> {
    let v: Option<i64> = conn.query_row(
        "SELECT MAX(CAST(hn_id AS INTEGER)) FROM doc",
        [],
        |r| r.get(0),
    )?;
    Ok(v.unwrap_or(0))
}

fn row_to_doc(r: &rusqlite::Row, offset: usize) -> rusqlite::Result<Doc> {
    Ok(Doc {
        hn_id: r.get(offset)?,
        clean_text: r.get(offset + 1)?,
        author: r.get(offset + 2)?,
        timestamp: r.get(offset + 3)?,
        doc_type: r.get(offset + 4)?,
        parent_id: r.get(offset + 5)?,
    })
}

/// Newest doc timestamp. HN ids are assigned monotonically, so the max-id row is
/// the newest; looking it up via the hn_id index avoids a 12M-row scan of
/// `timestamp` at startup.
pub fn latest_timestamp(conn: &Connection, max_id: i64) -> Result<String> {
    let v: Option<String> = conn
        .query_row(
            "SELECT timestamp FROM doc WHERE hn_id = ?1",
            [max_id.to_string()],
            |r| r.get(0),
        )
        .ok();
    Ok(v.unwrap_or_default())
}

/// The logical rows whose timestamp falls inside the inclusive bounds. Rows are
/// stored in hn_id order (the builder drops ids <= the last one written; /append
/// only adds ids > max_id), and HN assigns ids at creation, so timestamps rise
/// with the row index and a time window is one contiguous range. Its edges are
/// found by binary search: ~log2(total) point lookups, no scan, no extra index.
pub fn time_range(
    conn: &Connection,
    total: usize,
    after: Option<&str>,
    before: Option<&str>,
) -> Result<Range<usize>> {
    let lo = match after {
        Some(a) => partition_point(conn, total, |ts| ts < a)?,
        None => 0,
    };
    let hi = match before {
        Some(b) => partition_point(conn, total, |ts| ts <= b)?,
        None => total,
    };
    Ok(lo..hi.max(lo))
}

/// First logical row in `0..total` for which `pred(timestamp)` is false. A
/// missing row counts as false, i.e. as newer than anything.
fn partition_point(conn: &Connection, total: usize, pred: impl Fn(&str) -> bool) -> Result<usize> {
    let mut stmt = conn.prepare_cached("SELECT timestamp FROM doc WHERE rowid = ?1")?;
    let (mut lo, mut hi) = (0, total);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let ts: Option<String> = stmt
            .query_row([(mid + 1) as i64], |r| r.get(0))
            .optional()?;
        if ts.is_some_and(|t| pred(&t)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

/// Fetch one doc by logical row index (rowid = logical + 1).
pub fn fetch(conn: &Connection, logical: usize) -> Result<Option<Doc>> {
    let mut stmt = conn.prepare_cached(
        "SELECT hn_id, clean_text, author, timestamp, type, parent_id FROM doc WHERE rowid = ?1",
    )?;
    let row = stmt
        .query_row([(logical + 1) as i64], |r| row_to_doc(r, 0))
        .ok();
    Ok(row)
}

/// Fetch one doc (with its logical row index) by hn_id — for direct link/id
/// lookup and "more like this" (POST /similar), neither of which know the rowid.
pub fn fetch_by_hn_id(conn: &Connection, hn_id: &str) -> Result<Option<(usize, Doc)>> {
    let mut stmt = conn.prepare_cached(
        "SELECT rowid, hn_id, clean_text, author, timestamp, type, parent_id FROM doc WHERE hn_id = ?1",
    )?;
    let row = stmt
        .query_row([hn_id], |r| {
            let rowid: i64 = r.get(0)?;
            Ok(((rowid - 1) as usize, row_to_doc(r, 1)?))
        })
        .ok();
    Ok(row)
}

/// Batch fetch docs by hn_id (POST /docs) — e.g. resolving a set of comments'
/// parent_ids to their own text/author/timestamp in one round trip. Missing
/// ids are silently skipped, not an error.
pub fn fetch_by_hn_ids(conn: &Connection, hn_ids: &[String]) -> Result<Vec<Doc>> {
    let mut stmt = conn.prepare_cached(
        "SELECT hn_id, clean_text, author, timestamp, type, parent_id FROM doc WHERE hn_id = ?1",
    )?;
    let mut out = Vec::with_capacity(hn_ids.len());
    for id in hn_ids {
        if let Some(doc) = stmt.query_row([id], |r| row_to_doc(r, 0)).ok() {
            out.push(doc);
        }
    }
    Ok(out)
}

/// Which of the given hn_ids already exist (for append dedup).
pub fn existing_hn_ids(conn: &Connection, ids: &[String]) -> Result<std::collections::HashSet<String>> {
    let mut set = std::collections::HashSet::new();
    let mut stmt = conn.prepare_cached("SELECT 1 FROM doc WHERE hn_id = ?1 LIMIT 1")?;
    for id in ids {
        if stmt.exists([id])? {
            set.insert(id.clone());
        }
    }
    Ok(set)
}

/// Insert tail docs starting at the given rowid (== first logical index + 1).
/// Caller guarantees rows are new (deduped) and rowids are contiguous.
pub fn insert_tail(conn: &mut Connection, start_rowid: i64, docs: &[Doc]) -> Result<()> {
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare_cached(
            "INSERT INTO doc (rowid, hn_id, clean_text, author, timestamp, type, parent_id) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )?;
        for (i, d) in docs.iter().enumerate() {
            stmt.execute(rusqlite::params![
                start_rowid + i as i64,
                d.hn_id,
                d.clean_text,
                d.author,
                d.timestamp,
                d.doc_type,
                d.parent_id,
            ])?;
        }
    }
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_with(timestamps: &[&str]) -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute(
            "CREATE TABLE doc (rowid INTEGER PRIMARY KEY, hn_id TEXT, clean_text TEXT, \
             author TEXT, timestamp TEXT, type TEXT, parent_id TEXT)",
            [],
        )
        .unwrap();
        for (i, ts) in timestamps.iter().enumerate() {
            conn.execute(
                "INSERT INTO doc (rowid, hn_id, clean_text, author, timestamp, type) \
                 VALUES (?1, ?2, '', '', ?3, 'comment')",
                rusqlite::params![i as i64 + 1, (100 + i).to_string(), ts],
            )
            .unwrap();
        }
        conn
    }

    #[test]
    fn time_range_matches_inclusive_string_bounds() {
        let conn = db_with(&[
            "2023-01-01 10:00:00+00:00",
            "2023-01-02 09:00:00+00:00",
            "2023-01-02 23:00:00+00:00",
            "2023-01-03 00:00:00+00:00",
            "2023-01-05 12:00:00+00:00",
        ]);
        let n = 5;
        assert_eq!(time_range(&conn, n, None, None).unwrap(), 0..5);
        // Same semantics as the per-row check: keep ts >= after && ts <= before.
        assert_eq!(time_range(&conn, n, Some("2023-01-02"), Some("2023-01-03")).unwrap(), 1..3);
        assert_eq!(time_range(&conn, n, Some("2023-01-03"), None).unwrap(), 3..5);
        assert_eq!(time_range(&conn, n, None, Some("2023-01-01")).unwrap(), 0..0);
        assert_eq!(time_range(&conn, n, Some("2024-01-01"), None).unwrap(), 5..5);
        // Inverted bounds give an empty range, not a panic.
        assert!(time_range(&conn, n, Some("2023-01-05"), Some("2023-01-02")).unwrap().is_empty());
    }

    #[test]
    fn time_range_treats_uncommitted_rows_as_newest() {
        // total can run ahead of SQLite mid-append; those rows sort last.
        let conn = db_with(&["2023-01-01 10:00:00+00:00", "2023-01-02 10:00:00+00:00"]);
        assert_eq!(time_range(&conn, 4, Some("2023-01-02"), None).unwrap(), 1..4);
        assert_eq!(time_range(&conn, 4, None, Some("2023-01-02 23")).unwrap(), 0..2);
    }

    #[test]
    fn author_rows_ignores_case_and_respects_the_row_range() {
        let conn = db_with(&["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"]);
        ensure_author_index(&conn).unwrap();
        ensure_author_index(&conn).unwrap(); // idempotent
        for (rowid, author) in [(1, "pg"), (2, "dang"), (3, "PG"), (4, "pg")] {
            conn.execute("UPDATE doc SET author = ?2 WHERE rowid = ?1", rusqlite::params![rowid, author])
                .unwrap();
        }
        assert_eq!(author_rows(&conn, "pg", 0..4).unwrap(), vec![0, 2, 3]);
        assert_eq!(author_rows(&conn, "Pg", 1..3).unwrap(), vec![2]);
        assert!(author_rows(&conn, "nobody", 0..4).unwrap().is_empty());
        // A prefix is not a match.
        assert!(author_rows(&conn, "p", 0..4).unwrap().is_empty());
    }
}
