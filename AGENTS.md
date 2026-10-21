# AGENTS.md

Kaggle-notebook-powered LLM inference farm. The real GPU workers are Kaggle notebooks; this repo holds the control plane (proxy + orchestrator + dashboard) and the worker source that gets embedded into those notebooks.

## Layout

- `Proxy-Server/proxy_server.py` — public OpenAI-compatible gateway (FastAPI, port 8000). Clients hit `/v1/chat/completions` etc.; Kaggle workers connect OUTBOUND to it via WebSocket `/worker/ws` (preferred) or long-poll. All job/worker state is **in-memory** — must run a single process (`uvicorn --workers 1`, enforced by Docker). The file is a bootstrap/re-export shim; real code is in `proxy_config.py`, `proxy_jobs.py`, `proxy_workers.py`, `proxy_dashboard.py`, `proxy_api.py`, `proxy_server_app.py` (imported top-level, e.g. `from proxy_config import ...`).
- `Orchestrator/orchestrator.py` — FastAPI app (port 5000). Also a re-export shim; modules are `config.py`, `accounts.py`, `state.py`, `deployment.py`, `kaggle_auth.py`, `worker_pool.py`, `server.py`. Deploys notebooks to Kaggle accounts and tracks deployment state. Kaggle accounts now live in **Redis** (GUI-managed), not JSON. Never imports `kaggle` at module load; `kaggle_auth.py` swaps `KAGGLE_API_TOKEN` per account and purges/reimports the `kaggle`/`kagglesdk` modules (`_authenticated_api` / `_purge_kaggle_modules`).
- Every Orchestrator/proxy module has a dual-import shim (`sys.modules.setdefault`): you can import as `Orchestrator.deployment` or `deployment`. Tests rely on this and inject `Proxy-Server`, `Proxy-Client`, `Orchestrator` onto `sys.path`.
- `Proxy-Client/` — worker source, **not run locally**: orchestrator embeds these into notebooks via `%%writefile` cells (in this order): `llama_server_binary.py`, `llama_server_supervisor.py`, `llama_server_client.py`, then `inferece_client.py` (typo intentional; deployed as `inference_server_kaggle.py`). The worker downloads and runs the **native `llama-server` binary** on loopback — no llama-cpp-python, no Python-side generation. Supports multimodal (`--mmproj`), embeddings (`--embeddings`), and native MTP (`--spec-type draft-mtp`). Binary URL/SHA are pinned in config (`llama_server` section): `https://your-domain.example/movies/llama-server-sm75`, sha256 `3d73017477cb64c9b8a9a32ae097d0a11b4ab48cab05932d5520d56edfbe8bc7`. No URLs fetched at deploy time for the sources; only the binary is downloaded at worker runtime.
- `Orchestrator/ui/` — pnpm workspace; `artifacts/dashboard` is the React/Vite dashboard, built to `dist/public` and served by BOTH orchestrator (`DASHBOARD_PATH`) and nginx in production. `lib/` holds generated API client/Zod (`api-spec`, `api-client-react`, `api-zod`) plus `db`. `ui/replit.md` is a stale Replit scaffold doc — don't trust it.
- `testing/`, `research/` — gitignored, local-only. Read `testing/deployment.md` before touching `testing/`.
- Root live scripts (run against deployed endpoints): `bench_openai.py` (streaming TPS/latency), `test-models.py` (concurrent load + dashboard polling), `openaitool_tool_calls_stress_test.py`, `test_tool_calls.py`, `eval_embeddings.py`.

Deployment: root `Dockerfile` builds the UI, then a python:3.11 image; `supervisord.conf` runs nginx + proxy + orchestrator. nginx (port 8080) serves the dashboard, routes `/api/` and `/ws` → orchestrator:5000, and `/v1/|worker/|health|kill-all|dashboard` → proxy:8000 with `proxy_read_timeout 1800s`. `Proxy-Server/Dockerfile` is a standalone proxy-only image.

## Tests

- `python -m pytest tests/` from repo root — the real suite (130 pass, 4 skip). **A pytest suite does exist**; run it after changes. Tests auto-add component dirs to `sys.path`; no `conftest.py`.
- Live GPU tests (`test_live_remote_mtp_dual_gpu.py`, `test_remote_multimodal_suite.py`) skip unless model files exist in `/tmp/test_models` etc. They set `SKIP_BACKEND_INSTALL=1`.
- Single test: `python -m pytest tests/test_ssm_checkpointing.py -k <name>`.

## Config loading (both servers)

- proxy: `PROXY_SERVER_CONFIG` env var (base64 JSON) takes precedence, else file at `PROXY_CONFIG_PATH` (default `proxy_server_config.json`). Bootstrap keys are only `host`, `port`, `worker_shared_secret`, `orchestrator_api_shared_secret`; operational settings live in `proxy_settings.json` (`PROXY_SETTINGS_PATH`) and hot-reload via `GET/PUT /api/settings`.
- orchestrator: `ORCHESTRATOR_CONFIG` env var (base64 JSON) takes precedence, else file at `ORCHESTRATOR_CONFIG_PATH` (default `/app/orchestrator_config.json`, falls back to `orchestrator_config.json`). Individual env fallbacks: `PROXY_URL`, `PROXY_SHARED_SECRET`, `ORCHESTRATOR_API_SHARED_SECRET`, `REDIS_URL`, `PORT`.
- Worker env (set in the notebook config cell): `TARGET_MODEL_REPO` and `FILE_NAME` (both **required**), `PROXY_URL`, `WORKER_ID`, `WORKER_SECRET`, `HUGGINGFACE_TOKEN`, `ENABLE_EMBEDDINGS`. `SKIP_BACKEND_INSTALL` skips the CUDA build. `WORKER_ID` is **unique per deployment** (`<account>-<deployment_id>`), not per Kaggle account — two deployments on one account (rotation overlap, `max_deployments_per_account >= 2`) would otherwise share one `WORKER_ID` and evict each other's WebSocket forever.
- Gitignored secrets/state — never commit: `.env`, `Orchestrator/orchestrator_config.json`, `Orchestrator/kaggle_sessions.json`, `orchestrator_state.json`, `session-*.md`, `testing/`, `research/`, `*.log`. Examples: `proxy_server_config.example.json`, `orchestrator_config.example.json`.

## Commands

- Proxy (dev): `python proxy_server.py` (from `Proxy-Server/`; config read from CWD).
- Orchestrator (dev): from `Orchestrator/`, `ORCHESTRATOR_CONFIG=$(base64 -w0 orchestrator_config.json) python orchestrator.py`. Needs Redis (accounts/sessions/quotas are Redis-backed).
- UI dev (from `Orchestrator/ui/`): `PORT=23183 BASE_PATH=/ pnpm --filter @workspace/dashboard run dev` — both env vars are REQUIRED or the vite config throws.
- UI checks: `pnpm run typecheck`, `pnpm run build` (typecheck + build). `pnpm --filter @workspace/api-spec run codegen` regenerates API hooks/Zod from `lib/api-spec/openapi.yaml`; run it when API shape changes.
- `Orchestrator/test.py` — standalone kaggle auth smoke test; requires `ORCHESTRATOR_CONFIG`. `Orchestrator/generate_kaggle_sessions_env.py` seeds Kaggle sessions into Redis from env vars. The previous Android seeder (`Android-Session-Seeder/`) and `generate_kaggle_sessions_redis.py` were removed; live quota now comes from the Kaggle CLI/API per account.

## Gotchas

- pnpm workspace enforces `minimumReleaseAge: 1440` — npm packages published <1 day ago will not install. Add to `minimumReleaseAgeExclude` only as a last resort.
- Orchestrator API auth: REST `/api` uses `Authorization: Bearer <orchestrator_api_shared_secret>`; `/ws` uses a `?secret=` query param (browsers can't set headers on WS handshake). Proxy admin routes (`/dashboard`, `/kill-all`, `/api/settings`, worker kill/set-context) accept either the orchestrator or worker shared secret.
- proxy_server.py must stay single-process (state is in-memory, job state must never be split across workers).
- Notebook cells are stored as lists of lines each ending in `\n` (nbformat convention), never a single flattened string. `deployment.py` builds `%%writefile` cells from worker source files at deploy time.
- Worker WS session ownership: the proxy only evicts a bound socket (close 4000 `session_takeover`) once it has been silent for `websocket.takeover_guard_seconds` (default 12), or when the newcomer is the same process reclaiming its own socket (`instance_id` match). While a live incumbent heartbeats, a *different* process claiming the same `WORKER_ID` is refused with 4009 `duplicate_session` and backs off ~15-60s (`transport.session_conflict_*`) instead of fighting — previously duplicate `WORKER_ID`s ping-ponged every ~5s and killed in-flight generations. The eviction decision and the rebind are await-free, and the dethroned socket is closed in a background task, so no connection can slip into a `worker.ws is None` gap. Workers deployed before this change (no `instance_id`) still reconnect, but may wait out the guard (~12s) after an unclean drop.
- Editing `Orchestrator/ui/lib/*` requires `pnpm run typecheck` to pass; the dashboard depends on the generated api-client — regenerate via codegen when the API contract changes.
