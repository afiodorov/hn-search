# CLAUDE.md

Semantic search + RAG over ~12.1M Hacker News comments. A FastAPI/LangGraph web app
(Railway) talks to a hand-rolled Rust vector-search service (Hetzner VPS) over HTTPS.
Read `README.md` and `rust-search/README.md` first — they hold the architecture,
recall numbers, and cost rationale. This file is the operator's cheat-sheet.

## Layout

- `hn_search/` — Python web app: FastAPI + SSE API, agentic LangGraph RAG
  (`rag/agent.py`: a `guard` scope-filter node first, then a verbatim seed search
  and a planner that calls tools in a loop (max 4 rounds, DeepSeek with thinking
  off — thinking mode rejects multi-turn tool calls via langchain_openai) and picks
  the sources handed to DeepSeek — see `rag/tools.py` for the
  `semantic_search`/`author_search`/`similar_comments`/`get_comments` tools and
  `rag/guard.py` for the filter; `rag/translate.py` turns any non-ASCII query
  into English before embedding, since the encoder is English-only), ONNX query
  encoder, Redis cache,
  `search_backend.py` (talks to the Rust service).
- `rust-search/` — the search service (axum, rayon, memmap2, rusqlite, half).
  `src/main.rs` is the HTTP layer; `index.rs`/`quantize.rs`/`db.rs` do the work;
  `fts.rs` is the full-text index behind `/keyword`.
- `misc/` — data pipeline: BigQuery fetch, GPU/CPU embedding, artifact build, the
  hourly incremental updater.
- `airflow/dags/` — the DAG that runs that updater on the VPS (`make airflow-dags`).
- `frontend/` — React UI; `npm run build` emits assets the API serves.
- `hn_search/api/agents.py` — the surface for other agents: `/mcp` (Streamable
  HTTP MCP, tools `search`, `similar`, `comments`, `stats`, `ask`), the same as
  JSON under `/api/find`, `/api/similar`, `/api/comments`, and `/llms.txt` as
  the map. Unauthenticated on purpose. Tests: `uv run --group test pytest`.
- `hn_search/permalinks.py` — shareable answer pages. Every admitted answer is
  saved (zlib JSON) as Redis `share:<8-char id>`, expiring 90 days after its
  last view (`SHARE_TTL`; each load renews it), and served at
  `/a/<id>` (the SPA with that answer's `og:`/`twitter:` tags written into the
  head, since crawlers run no JS), `/a/<id>/og.png` (1200×630 Pillow preview)
  and `/api/answers/<id>`. The UI swaps the address bar to `/a/<id>` once an
  answer lands. Deleting a recent search deletes its saved pages too
  (`share:q:<query hash>` lists them). `share:index` (zset) holds the newest
  id per question for `/sitemap.xml` (cached 1 h). `/robots.txt` keeps
  crawlers off `/api/search` and `?q=` pages — both run the paid pipeline — and
  leaves the read-only `/api/answers/`, `/api/trends` open for rendering.
- `hn_search/ratelimit.py` — 20 new questions per hour per IP (sliding window,
  Redis zset `rl:ask:<ip>`), for `/api/search` and MCP `ask`, the two paths
  that run paid models. Only a claimed job counts: cached answers, attaching to
  an in-flight question, saved pages and every other tool are free; a refused
  claim is released (`JobManager.release_job`). The IP: Railway's edge
  rewrites `X-Forwarded-For` to `<peer it saw>, <its own edge>`, so the
  second-to-last hop is the real peer; for hn.fiodorov.es (Cloudflare-proxied)
  that is a Cloudflare edge, and the visitor is `CF-Connecting-IP`, trusted
  only when that peer is in Cloudflare's ranges. `GET /api/limits` shows a caller's count and IP.
- `hn_search/trends.py` — `/trends?terms=a,b`: up to five terms' monthly
  mention counts from the `/keyword` index, side by side (`/api/trends`, Redis
  1 h), charted per 10k comments in the UI and as `/trends.png` for previews.
  Only terms with ≥ 20 mentions are named in a title or drawn on the image.

## Two embedding paths (don't confuse them)

- **Serve** (default deps, `uv sync`): query encoding via **ONNX Runtime, no torch**
  (~300 MB RAM). This is what the web app uses.
- **Batch** (`uv sync --extra dev` / `uv run --extra dev`): torch +
  sentence-transformers for embedding the corpus or new comments. Model is
  `all-mpnet-base-v2`, **768-d**.

## The Rust service

Two-stage retrieval over mmap'd flat files + an appendable in-memory tail:
binary-quantized Hamming shortlist (`codes.bin`, hot) → f16 exact-cosine rerank
(`rerank_f16.bin`, cold mmap) → text from `docs.sqlite`. Daily `/append` rows land in
the tail and are searchable immediately, no rebuild.

Endpoints (all but `/health` need `Authorization: Bearer`):
`GET /health`, `POST /search` (accepts optional `time_after`/`time_before` ISO8601
bounds, which binary-search the time-ordered rows to a contiguous range and scan
only that, so narrow windows still return `k`; and an optional `author`, an HN
username in any letter case, which searches only that user's rows via the
`idx_author` index in `docs.sqlite` — the service builds it at startup when it
is missing, a one-off full read of the doc table during which it isn't
listening; the planner reaches it as the `author_search` tool), `POST /similar` (`{hn_id, k?}` —
reuses the doc's own stored embedding, excludes itself; 404 if not found),
`POST /append`, `GET /max_id`, `GET /stats` (read token → `{count, max_id,
earliest_timestamp, latest_timestamp}`; the web app proxies it at `/api/stats`,
Redis-cached 5 min, and the UI shows it under the tagline as "N comments since
Jan 2023 · latest …"), `POST /keyword` (read token, `{term, time_after?,
time_before?, k?}` → exact `{count, rows, first, months}` from `fts.sqlite`; 503
when that file isn't there). The planner reaches it as the `keyword_stats` tool,
outside agents as MCP `keyword` / `/api/keyword`.

Auth is **two-token**: `HN_SEARCH_TOKEN` (read → `/search`) and
`HN_SEARCH_ADMIN_TOKEN` (write → `/append`, `/max_id`). Admin is a superset.

### Request body limits

`/append` ships 768-d f32 embeddings as JSON (~10 KB/row). Both Caddy *and* axum cap
bodies — they must agree:
- Caddy: `request_body max_size 64MB` in the Caddyfile.
- axum: defaults to **2 MB**; `main.rs` lifts the `/append` route to 64 MB via
  `DefaultBodyLimit::max(...)`. (A 413 with Caddy already at 64 MB means axum's cap.)

The daily updater batches at 1000 rows (~10 MB), comfortably under 64 MB.

## Production deployment (Railway, the web app)

**Pushing `main` deploys production** — when the push touches what the image is
built from. The service's watch paths skip pushes that only change `misc/`,
`airflow/`, `rust-search/`, tests, docs or tool config in `pyproject.toml` (the
image installs from `uv.lock`, which any dependency change also touches). They
live in `.railway/railway.ts` (Railway IaC; `railway.json` stopped being read on
2026-12-01), which a push does **not** apply: edit it, then `railway config plan`
and `railway config apply --yes` (variables stay unmanaged, set in Railway).
Those need its SDK: `npm i --no-save --no-package-lock --prefix .railway
railway`, and run `railway` directly, not under `timeout` (the SDK finds the CLI
through `$_`). Railway
builds the `Dockerfile` from the GitHub repo (`hn-search-web` service, `Redis` alongside) and is live at
https://hn.fiodorov.es a few minutes later; `railway deployment list` shows it
(`railway link -p hn-search -s hn-search-web` once per machine; the CLI's
interactive prompts hang under an agent, so pass the flags). Railway variables
hold `DEEPSEEK_API_KEY`, `HN_SEARCH_URL`/`HN_SEARCH_TOKEN`, and for the admin
sign-in `GITHUB_CLIENT_ID`/`GITHUB_CLIENT_SECRET` (a GitHub OAuth app with
callback `https://hn.fiodorov.es/oauth2/callback`) and optionally
`ADMIN_GITHUB_USERS` (default `afiodorov`). Without the OAuth pair the site
works, but nobody can delete recent searches (`hn_search/api/auth.py`).

## Production deployment (Hetzner VPS, the search service)

- **Host**: `root@167.233.115.172`, public URL `https://167.233.115.172.sslip.io`
  (sslip.io maps the IP to a hostname so Caddy can issue a Let's Encrypt cert).
  The commands below use an `hnsearch` ssh alias. It lives in `~/.ssh/config`, not in
  the repo, so **on a new machine add it first** — and the box is key-only
  (`PasswordAuthentication no`), so that machine's pubkey must already be in root's
  `authorized_keys`:
  ```
  Host hnsearch
      HostName 167.233.115.172
      User root
      IdentityFile ~/.ssh/id_ed25519
      ServerAliveInterval 30
      ServerAliveCountMax 3
  ```
- **Service**: systemd unit `hnsearch` → `/usr/local/bin/rust-search`, reading
  `ARTIFACT_DIR=/var/lib/hnsearch/current` (a symlink) and `/etc/hnsearch.env`
  (holds the tokens). Unit source: `rust-search/deploy/hnsearch.service`.
- **TLS/proxy**: Caddy, `/etc/caddy/Caddyfile` → `reverse_proxy 127.0.0.1:8001`.
- **Build**: the box has cargo and a plain copy of the `rust-search/` subdir at
  `/root/rust-search` (no git). The binary is built **on the box**.

### Deploy a code change to the Rust service

```sh
# from repo root — sync source (NOT target), build on the box, install, restart
rsync -avP --exclude target --exclude .git \
  rust-search/src rust-search/Cargo.toml rust-search/Cargo.lock \
  hnsearch:/root/rust-search/
ssh hnsearch '
  cd /root/rust-search && cargo build --release &&
  install -m755 target/release/rust-search /usr/local/bin/rust-search &&
  systemctl restart hnsearch && sleep 2 &&
  journalctl -u hnsearch --no-pager -n 3'
```

The startup log line `loaded base=… tail=… max_id=… read_auth=… admin_auth=…`
confirms it came up. The **tail persists across restarts** (`tail_codes.bin` /
`tail_f16.bin` + rows in `docs.sqlite`), so a redeploy never loses appended data.

### Ship new artifacts (full rebuild only)

Use `REMOTE=hnsearch rust-search/scripts/rsync_artifacts.sh` (atomic release dir +
symlink flip). A fresh base ships with an empty tail; the next updater re-appends
`id > max_id` from BigQuery. Only flip a release built from a complete, up-to-date
dump. A new release dir has no `fts.sqlite` (its rowids would not match), so
`/keyword` is off until the index is rebuilt for it, see below.

### The full-text index (`fts.sqlite`)

A contentless FTS5 index keyed by `doc.rowid`, in its own file next to
`docs.sqlite`. **Built on a dev machine, not on the box** (the build would evict
the vector index from the box's 8 GB page cache):
`uv run python misc/build_fts.py --remote hnsearch --out data/fts/fts.sqlite`
streams `rowid, clean_text` over ssh at idle I/O priority (one read of
docs.sqlite) and indexes locally; on 2026-10-06 it took ~12 min for 13.26M rows
and came to 2.27 GB. Ship with the rsync + atomic `mv` + restart in that
script's docstring. The service indexes any rows past the file's
`fts_meta.max_rowid` at startup and after every `/append`, so a file built from
an older snapshot catches up by itself; rebuild only after a full artifact
rebuild. Tokenizer is `unicode61`: whole words, case-insensitive, punctuation
and symbols dropped ("C++" is "c"); terms are quoted as one phrase, so FTS5
syntax in user input is searched literally.

## Updating the corpus

**Hourly incremental** — automated on the VPS via Airflow (also runnable by hand):
```sh
uv run --extra dev python misc/fetch_and_embed_new_comments.py
```
Reads the service's `/max_id` → pulls newer comments from HN's official API
(`hacker-news.firebaseio.com/v0`, one request per id, ~160 ids/s from the box), up to
the first item still inside HN's 2-hour edit window → embeds on CPU (ONNX) → POSTs to
`/append`. `--source bigquery` uses the public dataset instead; it went 6 days without
refreshing in Oct 2026, which is why the API is the default. Rows must be appended as
a contiguous id range (the service's date windows binary-search rows assuming id
order), so a fetch that can't get an id stops before it and exits non-zero rather
than skipping it. Flags: `--skip-fetch`, `--skip-embed`, `--skip-append`, `--reset`. It checkpoints to `data/raw/fetch_state.json` and reuses existing
raw/embedded parquet files, so a re-run after a failure resumes cheaply.

**Automation (Airflow on the VPS).** A systemd `airflow.service` (`airflow standalone`,
Airflow 3.x in `/root/airflow-venv`, `AIRFLOW_HOME=/root/airflow`) runs the DAG
`hn_incremental_update` hourly at `10 * * * *` UTC — one `BashOperator`:
`cd /root/hn-search && /root/.local/bin/uv run --extra dev python
misc/fetch_and_embed_new_comments.py --reset`. Runs aren't hour slices: each starts
from `/max_id`, so a failed or skipped hour just enlarges the next run, and
`max_active_runs=1` keeps two runs from appending out of order. The DAG source is
`airflow/dags/hn_incremental_update.py`; `make airflow-dags` copies it to
`/root/airflow/dags/` on the box. The box has its own non-git rsync copy
of the repo at `/root/hn-search` (env in `.env` there: `HN_SEARCH_URL=http://127.0.0.1:8001`,
admin token, `GOOGLE_CLOUD_PROJECT`, and ADC copied to `/root/.config/gcloud/`). **Code
changes to the updater don't propagate automatically — re-rsync `./` to
`/root/hn-search/` to update it.** UI: `https://167.233.115.172.sslip.io:8443`
(Caddy block → 127.0.0.1:8080, ufw allows 8443), behind Caddy basic-auth **and** the
Airflow login (SimpleAuthManager admin password in
`/root/airflow/simple_auth_manager_passwords.json.generated`). Metadata DB is
local Postgres (`AIRFLOW__DATABASE__SQL_ALCHEMY_CONN` in `/root/airflow/airflow.env`;
`airflow.cfg` still says sqlite, so source `airflow.env` before any `airflow` CLI call
or it looks at an empty DB). **`airflow standalone` doesn't restart its children**: if
Postgres bounces (unattended-upgrades did this on 2026-08-22) the scheduler exits, the
api-server keeps the unit "active", and nothing schedules. A systemd timer
`airflow-watchdog.timer` (every 5 min → `/usr/local/bin/airflow-watchdog`) runs
`airflow jobs check --job-type SchedulerJob` and restarts `airflow` when it fails.

**Full rebuild** (rare): `make fetch` → `make embed` (on a GPU box) → `make artifacts`
→ `rsync_artifacts.sh`. See README.

## Dev

```sh
uv sync                                  # serve deps
uv run python -m hn_search.api           # API + UI on :8000
cd rust-search && cargo build --release  # local service
ARTIFACT_DIR=./artifacts PORT=8001 HN_SEARCH_TOKEN=dev ./target/release/rust-search
```

- Format/lint: `make format`, `make lint` (ruff). Line length 88, target py313.
- Type checking: `make typecheck` (pyright, `basic` mode; needs `uv sync --extra dev`).
- No bare `global` for lazy module-level singletons (an encoder, a compiled
  graph, an HTTP client) — decorate the getter with `@functools.cache` instead.
  Same lazy-init-once behavior, no manual `if x is None` check, and it works
  identically whether the module's called from the API, the CLI, or a script.
- Auth is **disabled** when no token env is set (local dev only).
- `make test` — unit tests, no key, no Redis, no service (everything stubbed).
- `make eval` — the guardrail eval: promptfoo runs the real `rag/guard.py`
  classifier over `evals/guard/cases.yaml`. Calls DeepSeek (needs
  `DEEPSEEK_API_KEY`), costs a fraction of a cent; run after touching the guard
  prompt, not on every commit. `make eval-view` browses the last run. The
  target pins `PROMPTFOO_PYTHON_WORKERS=1`: promptfoo's default pool of
  persistent Python workers stalled on this box (cases "timed out after
  300000ms" while the classifier answers in ~1s). If a run dies anyway, results
  are still stored: `npx promptfoo@latest list evals`, then
  `export eval <id> --output x.json`.
- A/B two pipeline versions: `misc/eval_compare.py run` each arm (old code from a
  `git worktree`, under `railway run -s hn-search-web --` for the env; caches are
  bypassed), then `judge a.jsonl b.jsonl` — blind pairwise DeepSeek judge plus
  citation/latency stats. Judge an arm against a rerun of itself for the noise
  floor (~±10 of 108 on 2026-10-06); a real win has to beat it.
- RAG regression check: `uv run python misc/eval_judge.py` replays
  `evals/production_queries.jsonl` (real logged queries, see `job_manager.py`'s
  `log_eval_record`) through the current pipeline and has an LLM judge flag any
  answer that's gotten worse on its own merits (not just "different" — retrieval
  is expected to change as tools are added). Run by hand after a meaningful RAG
  change, not on every commit; re-export the eval set with
  `misc/export_eval_log.py` periodically.
