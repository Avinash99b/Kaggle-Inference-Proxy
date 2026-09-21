# AGENTS.md

Kaggle-notebook-powered LLM inference farm. The real GPU workers are Kaggle notebooks; this repo holds the control plane (proxy + orchestrator + dashboard) and the worker source that gets embedded into those notebooks.

## Layout

- `Proxy-Server/proxy_server.py` — public OpenAI-compatible gateway (FastAPI, port 8000). Clients hit `/v1/chat/completions` etc.; Kaggle workers connect OUTBOUND to it via WebSocket `/worker/ws` (preferred) or long-poll. All job/worker state is **in-memory** — must run a single process (`uvicorn --workers 1`, enforced by Docker).
- `Orchestrator/orchestrator.py` — FastAPI app (port 5000). Deploys notebooks to Kaggle accounts, scrapes GPU quotas headlessly via Playwright, tracks deployment state in `orchestrator_state.json` (optionally mirrored to Redis). Never imports `kaggle` at module load; it swaps `KAGGLE_API_TOKEN` per account and reimports the module tree.
- `Proxy-Client/inferece_client.py` + `inference_runner_proc.py` — worker source. **Not run locally**: the orchestrator reads these files and embeds them into generated notebooks as `%%writefile` cells. Runs llama-cpp-python with generation in a killable subprocess (see `inference_runner_proc.py`). Note the intentional typo `inferece_client.py`.
- `Orchestrator/ui/` — pnpm workspace; `artifacts/dashboard` is the React/Vite dashboard, built to `dist/public` and served by orchestrator (and nginx in production).
- `testing/` — gitignored local-only fleet manager for live-debugging notebooks; read `testing/deployment.md` before touching it.

Deployment: root `Dockerfile` builds everything; `supervisord.conf` runs nginx + proxy + orchestrator. nginx (port 8080) serves the dashboard, routes `/api/` and `/ws` → orchestrator:5000, and `/v1/|worker/|health|kill-all|dashboard` → proxy:8000.

## Config loading (both servers)

- proxy: `PROXY_SERVER_CONFIG` env var (base64 JSON) takes precedence, else file at `PROXY_CONFIG_PATH` (default `proxy_server_config.json`).
- orchestrator: `ORCHESTRATOR_CONFIG` env var (base64 JSON) takes precedence, else file at `ORCHESTRATOR_CONFIG_PATH` (default `/app/orchestrator_config.json`).
- Worker env (set in the notebook config cell): `TARGET_MODEL_REPO`, `FILE_NAME`, `PROXY_URL`, `WORKER_ID`, `WORKER_SECRET`, `HUGGINGFACE_TOKEN`, `ENABLE_EMBEDDINGS`.
- Local run requires configs/secrets that are gitignored: `.env`, `Orchestrator/orchestrator_config.json`, `Orchestrator/kaggle_sessions.json`. These contain live Kaggle credentials — never commit them. Same for `orchestrator_state.json`, `session-*.md`, and `testing/`.

## Commands

- Proxy (dev): `python proxy_server.py` (config read from `proxy_server_config.json` in CWD).
- Orchestrator (dev): `ORCHESTRATOR_CONFIG=$(base64 -w0 orchestrator_config.json) python orchestrator.py` from `Orchestrator/`. Needs playwright chromium installed; quota scraping logs into every Kaggle account at startup (bad creds/CAPTCHA just skips the account).
- UI dev (from `Orchestrator/ui/`): `PORT=23183 BASE_PATH=/ pnpm --filter @workspace/dashboard run dev` — both env vars are REQUIRED or the vite config throws.
- UI checks: `pnpm run typecheck`, `pnpm run build` (typecheck + build). `pnpm --filter @workspace/api-spec run codegen` regenerates API hooks/Zod schemas from the OpenAPI spec (used by the dashboard build).
- Bench/load tests (root, against live endpoints): `bench_openai.py` (streaming TPS/latency), `test-models.py` (concurrent load test with live dashboard polling), `openaitool_tool_calls_stress_test.py` (tool-call stress). No pytest suite exists.
- `Orchestrator/test.py` — standalone kaggle auth smoke test; requires `ORCHESTRATOR_CONFIG`.

## Gotchas

- pnpm workspace enforces `minimumReleaseAge: 1440` — npm packages published <1 day ago will not install. Add to `minimumReleaseAgeExclude` only as a last resort.
- Orchestrator API auth: REST `/api` endpoints use `Authorization: Bearer <orchestrator_api_shared_secret>`; the `/ws` WebSocket uses a `?secret=` query param (browsers can't set headers on WS handshake).
- proxy_server.py must stay single-process (state is in-memory, job state must never be split across workers).
- nginx sets `proxy_read_timeout 1800s` on the proxy routes on purpose — long generations exceed default 60s.
- Notebook cells are stored as lists of lines each ending in `\n` (nbformat convention), never a single flattened string. Worker source is embedded via `%%writefile` — no URLs fetched at deploy time.
- Editing `Orchestrator/ui/lib/*` packages requires `pnpm run typecheck` to pass; the dashboard depends on generated api-client (regenerate via codegen when the API shape changes).