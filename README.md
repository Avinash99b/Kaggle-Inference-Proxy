# Kaggle Inference Proxy

Turn Kaggle notebooks into a pool of GPU/CPU inference workers behind a single OpenAI-compatible API.

This project is a control plane for running LLM, VLM, embedding, and decision-model inference on Kaggle's notebook infrastructure. A public-facing **Proxy Server** accepts OpenAI-compatible requests and routes them to **workers** running inside Kaggle notebooks. An **Orchestrator** manages Kaggle accounts, GPU quotas, notebook deployments, persistent sessions, and a React dashboard for operating the whole farm.

## Architecture

```
                         Clients
                            │
                            ▼
                 ┌─────────────────────┐
                 │    Proxy Server     │  :8000
                 │  OpenAI-compatible  │
                 │  API + routing      │
                 └──────────┬──────────┘
                            │  WebSocket /worker/ws
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
       ┌───────────┐ ┌───────────┐ ┌───────────┐
       │  Worker   │ │  Worker   │ │  Worker   │
       │ (Kaggle)  │ │ (Kaggle)  │ │ (Kaggle)  │
       │ llama-    │ │ llama-    │ │ llama-    │
       │ server    │ │ server    │ │ server    │
       └───────────┘ └───────────┘ └───────────┘

                 ┌─────────────────────┐
                 │    Orchestrator     │  :5000
                 │  accounts, quotas,  │
                 │  deployments, Redis │
                 └──────────┬──────────┘
                            │
                     ┌──────┴──────┐
                     │  Dashboard  │  nginx :8080
                     │ React + Vite│
                     └─────────────┘
```

In the Docker deployment, nginx listens on `:8080`, serves the dashboard, and routes `/api/` and `/ws` to the Orchestrator and `/v1/`, `/worker/`, `/health`, `/kill-all`, `/dashboard` to the Proxy Server.

## Features

- **OpenAI-compatible API**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, plus streaming SSE with usage and reasoning support.
- **Multi-account Kaggle scheduling**: accounts live in Redis, are managed from the dashboard, and are scheduled using live GPU quota and account capacity.
- **Native `llama-server` workers**: workers download a pinned `llama-server` binary, verify its SHA256, and run it on loopback inside Kaggle notebooks.
- **Model workload support**: GGUF models, multimodal projectors (`--mmproj`), embeddings (`--embeddings`), native MTP speculative decoding (`--spec-type draft-mtp`), and Jev / System One decision models (`POST /v1/systemone`).
- **Generic workloads**: deploy model servers, Python scripts, or Jupyter notebooks with custom dependencies and environment variables.
- **Persistent deployments**: automatic blue-green session rotation before Kaggle's 12-hour limit, quota-aware account selection, drain windows, and crash-loop-safe auto-restart.
- **Worker reliability**: outbound WebSocket transport, heartbeat/liveness tracking, job cancellation on client disconnect, and duplicate-session protection.
- **Operations dashboard**: live accounts, quotas, deployments, request/inference logs, proxy settings, and orchestrator settings.
- **Hugging Face integration**: repository file browsing, nested quant folders, and split GGUF shard handling.

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `Proxy-Server/` | FastAPI OpenAI-compatible gateway, worker registry, routing, job lifecycle, proxy dashboard, settings API. |
| `Orchestrator/` | FastAPI control plane: Kaggle accounts/quotas, deployment generation, Redis state, rotation, worker pool, REST/WS API. |
| `Orchestrator/ui/` | pnpm workspace with the React/Vite dashboard and generated API client/Zod packages. |
| `Proxy-Client/` | Worker sources embedded into generated Kaggle notebooks (`llama_server_binary.py`, `llama_server_supervisor.py`, `llama_server_client.py`, `inferece_client.py`). The typo in `inferece_client.py` is intentional and preserved by the deployment pipeline. |
| `tests/` | Pytest suite for the proxy, orchestrator, worker lifecycle, and dashboard API contracts. |
| `bench_openai.py`, `test-models.py`, `eval_embeddings.py`, `openaitool_tool_calls_stress_test.py` | Standalone load/benchmark/stress scripts for live endpoints. |
| `Dockerfile`, `nginx.conf`, `supervisord.conf` | Single-container production image running nginx, the proxy, and the orchestrator. |

Additional component documentation:

- [`Orchestrator/README.md`](Orchestrator/README.md)
- [`Proxy-Server/README.md`](Proxy-Server/README.md)
- [`AGENTS.md`](AGENTS.md) — detailed architecture, invariants, and contributor notes.

## Requirements

- Python 3.11+
- Redis 5+
- Node.js 24+ and pnpm (only for building or developing the dashboard)
- Kaggle account(s) with API tokens (`KGAT_...`)
- Optional: Hugging Face token for private/gated models

## Quick Start (Docker)

The root `Dockerfile` builds the dashboard and packages nginx, the Proxy Server, and the Orchestrator into one image. Redis must be reachable from the container.

```bash
docker build -t kaggle-inference-proxy .

docker run --rm -p 8080:8080 \
  -e PROXY_SERVER_CONFIG="$(base64 -w0 proxy_server_config.json)" \
  -e ORCHESTRATOR_CONFIG="$(base64 -w0 orchestrator_config.json)" \
  kaggle-inference-proxy
```

Then open `http://localhost:8080` and sign in with your `orchestrator_api_shared_secret`.

> **Before deploying a model:** configure the pinned `llama-server` binary URL and SHA256 in **Settings → Orchestrator Settings → llama-server Binary**. Model deployments are refused until the SHA256 pin is set.

## Local Development

### 1. Proxy Server

```bash
cd Proxy-Server
cp ../proxy_server_config.example.json proxy_server_config.json
# Edit the shared secrets, then run:
python proxy_server.py
```

The proxy listens on `http://127.0.0.1:8000` by default.

### 2. Orchestrator

Requires a running Redis instance.

```bash
cd Orchestrator
cp ../orchestrator_config.example.json orchestrator_config.json
# Edit proxy_url, shared secrets, and redis_url, then run:
ORCHESTRATOR_CONFIG=$(base64 -w0 orchestrator_config.json) python orchestrator.py
```

The orchestrator listens on `http://127.0.0.1:5000` by default.

### 3. Dashboard UI

```bash
cd Orchestrator/ui
pnpm install
PORT=23183 BASE_PATH=/ pnpm --filter @workspace/dashboard run dev
```

For production, build the UI with `pnpm run build` and serve the generated `artifacts/dashboard/dist/public` via the orchestrator or nginx.

## Configuration

Both services use a minimal bootstrap configuration; operational settings are managed at runtime through the dashboard/API and persisted separately.

### Proxy Server bootstrap

`proxy_server_config.json` (or `PROXY_SERVER_CONFIG` as base64 JSON):

```json
{
  "host": "0.0.0.0",
  "port": 8000,
  "worker_shared_secret": "change-me-worker-secret",
  "orchestrator_api_shared_secret": "change-me-orchestrator-secret"
}
```

Runtime settings (client API keys, timeouts, retries, ping intervals, CORS, logging) live in `proxy_settings.json` and hot-reload through `GET/PUT /api/settings`.

### Orchestrator bootstrap

`orchestrator_config.json` (or `ORCHESTRATOR_CONFIG` as base64 JSON):

```json
{
  "proxy_url": "http://127.0.0.1:8000",
  "proxy_shared_secret": "change-me-worker-secret",
  "orchestrator_api_shared_secret": "change-me-orchestrator-secret",
  "orchestrator_port": 5000,
  "redis_url": "redis://127.0.0.1:6379/0"
}
```

Kaggle accounts and runtime settings are stored in Redis and managed from the dashboard. Legacy `accounts` arrays in config files are migrated into Redis on a fresh store only.

### Common environment variables

| Variable | Service | Purpose |
| :--- | :--- | :--- |
| `PROXY_SERVER_CONFIG` | Proxy | Base64-encoded bootstrap JSON. |
| `PROXY_CONFIG_PATH` | Proxy | Path to bootstrap JSON (default `proxy_server_config.json`). |
| `PROXY_SETTINGS_PATH` | Proxy | Path to runtime settings JSON (default `proxy_settings.json`). |
| `ORCHESTRATOR_CONFIG` | Orchestrator | Base64-encoded bootstrap JSON. |
| `ORCHESTRATOR_CONFIG_PATH` | Orchestrator | Path to bootstrap JSON. |
| `REDIS_URL` | Orchestrator | Redis connection string fallback. |
| `DASHBOARD_PATH` | Orchestrator | Built dashboard directory. |
| `LLAMA_SERVER_URL` / `LLAMA_SERVER_SHA256` | Worker | Runtime binary pin injected into generated notebooks. |

### Secrets and state

Never commit:

- `.env`
- `orchestrator_config.json`
- `proxy_settings.json`
- `orchestrator_state.json`
- `session-*.md`
- `*.log`
- `__pycache__/`

Example config files are committed as `*.example.json`; copy them locally and set strong secrets.

## Using the API

All inference routes require a configured client API key when `client_api_keys` is set in proxy settings:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-change-me-client-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

Supported proxy endpoints include:

- `GET /v1/models` — list available models
- `GET /v1/models/{model_id}` — model capabilities and context info
- `POST /v1/chat/completions` — chat completions, streaming or batch
- `POST /v1/completions` — text completions
- `POST /v1/embeddings` — embeddings
- `POST /v1/systemone` — Jev / System One decision models
- `GET /health` — proxy health
- `GET /dashboard` — proxy operator dashboard
- `GET/PUT /api/settings` — proxy runtime settings (admin secret)

Orchestrator control endpoints are under `/api/*` and require `Authorization: Bearer <orchestrator_api_shared_secret>` (WebSocket `/ws` uses `?secret=`). See [`Orchestrator/README.md`](Orchestrator/README.md) for the full endpoint list.

## How Worker Deployment Works

When a model deployment is created, the Orchestrator generates a Kaggle notebook and pushes it to the selected account. The notebook embeds the worker sources from `Proxy-Client/` as `%%writefile` cells, then starts the worker. The worker:

1. Downloads the pinned `llama-server` binary and verifies its SHA256.
2. Discovers CUDA library paths and starts `llama-server` on loopback.
3. Connects **outbound** to the Proxy Server over WebSocket `/worker/ws` (or long-poll fallback).
4. Executes inference jobs and streams tokens back through the proxy.

Workers are addressed by a unique `WORKER_ID` per deployment. Job cancellation is job-scoped, so a client disconnect stops only that request without killing the `llama-server` process.

## Testing

From the repository root:

```bash
python -m pytest tests/
```

UI checks (from `Orchestrator/ui/`):

```bash
pnpm run typecheck
pnpm run build
```

Some UI-serving tests expect the built dashboard to exist at `Orchestrator/ui/artifacts/dashboard/dist/public`; build the UI first if those tests are enabled.

## Operational Notes

- The Proxy Server keeps job/worker state in memory and must run as a **single process** (`uvicorn --workers 1`).
- Persistent deployments are protected from automatic cleanup and are restarted in place if they enter a terminal state, unless stopped by the user.
- Kaggle's 12-hour notebook limit is handled by blue-green session rotation with quota-aware account selection.
- Large prompts and long generations can take several minutes; nginx is configured with a 1800-second proxy timeout.
- The dashboard and API should be exposed over HTTPS (for example via a reverse proxy) when reachable from the public internet.
