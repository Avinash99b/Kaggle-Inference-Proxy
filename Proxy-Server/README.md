# OpenAI-Compatible Multi-Worker Inference Proxy

Public-facing OpenAI-compatible API gateway and router for Kaggle-hosted LLM/VLM inference workers.

## Architecture & Module Layout

The proxy server is modularized into clean, single-responsibility, strongly-typed components:

```
Proxy-Server/
├── __init__.py          # Package exports and public interface
├── config.py            # Configuration models, loading, constants, logging, auth, token estimation
├── jobs.py              # Job dataclass, OpenAI response formatters, SSE stream generators, param extractors
├── workers.py           # WorkerState, WorkerRegistry, load-balanced routing, worker lifecycle & control commands
├── dashboard.py         # Live status HTML rendering & operator dashboard handler (/dashboard)
├── api.py               # FastAPI routers & endpoints (OpenAI /v1 API, worker WS, worker long-poll, controls)
├── server.py            # FastAPI application factory (create_app), CORS, background watchdog loop
├── proxy_server.py      # Bootstrap entrypoint (re-exports symbols for 100% backward compatibility)
└── README.md            # Architecture and module documentation
```

---

### Module Responsibilities

#### 1. `config.py`
- **Responsibilities:**
  - Configuration loading with priority: `PROXY_SERVER_CONFIG` (base64 JSON env var) > `PROXY_CONFIG_PATH` (JSON file) > `DEFAULT_CONFIG`.
  - Logging setup with custom log formatting and level controls.
  - Per-model request/response logging persisted to disk (`PROXY_LOGS_FILE`) with token usage accounting.
  - Authentication helpers:
    - Client API key validation (`check_client_key`).
    - Worker HMAC-SHA256 signature verification with timestamp skew tolerance (`verify_worker_auth`, `make_worker_signature`).
    - Admin/Operator endpoint authentication supporting Bearer token, Basic Auth, query parameter (`?secret=`), and cookie (`require_proxy_shared_secret`).
  - Rough token estimation (`_estimate_tokens_from_chars`, `_estimate_chat_prompt_tokens`) and context window validation (`_validate_context_fits_or_400`).

#### 2. `jobs.py`
- **Responsibilities:**
  - `Job` dataclass tracking full lifecycle state, return-path liveness, cancellation flags, and streaming diagnostic counters.
  - Response formatting matching OpenAI API schema:
    - `format_chat_completion` (chat completions with optional tool calls)
    - `format_text_completion` (text completions)
    - `format_embeddings_response` (1D and 2D vector outputs)
    - `to_stream_chat_chunk`, `to_stream_text_chunk`, `fake_sse_stream`
  - `real_stream_generator`: True token-by-token SSE streaming generator with keepalive pings and multi-layered disconnect detection.
  - Request parameter extraction and validation:
    - `extract_tool_call_fields` (`tools`, `tool_choice`, `parallel_tool_calls`)
    - `normalize_generation_params` (`max_tokens`, `temperature`, `stop`, `reasoning_effort`, etc.)
    - `affinity_worker_id` (via `X-Worker-Id` header)
    - `validate_chat_messages` (multimodal vision content block shape validation)
    - `extract_conversation_id`

#### 3. `workers.py`
- **Responsibilities:**
  - `WorkerState`: Tracks individual connected workers, queue depth, in-flight jobs, loaded model, context size (`n_ctx`), pending context reloads, and GPU utilization.
  - `WorkerRegistry`: Central in-memory registry managing all workers across the fleet:
    - Scoring & least-busy routing (`score_worker`, `route_request`).
    - Queue management & job dispatching (`submit_job`, `pop_next_for_delivery`, `wait_next_for_delivery`).
    - Liveness monitoring (`watch_job_liveness`).
    - Failure handling, job retry/requeueing, and worker cancellation (`requeue_or_fail`, `cancel_job_on_worker`).
    - Administrative operations (`kill_all`, `kill_worker`, `set_worker_context`).
    - Reconnect grace period enforcement and stale worker reaping (`reap_unreconnected_workers`, `prune_dead_workers`).
  - Worker transport negotiation (`apply_worker_hello`, `replay_pending_worker_controls`).

#### 4. `dashboard.py`
- **Responsibilities:**
  - Live HTML status dashboard rendering (`render_dashboard_html`, `handle_dashboard_request`).
  - Real-time display of connected workers, model assignments, context lengths, GPU VRAM and utilization, in-flight request counts, and queue depth.
  - Interactive operator controls: per-worker context resize (`Set`), per-worker emergency reset (`Kill`), and global fleet reset (`Kill ALL Workers`).
  - Live stream diagnostics dialog for deep debugging of active SSE streams and disconnect signals.

#### 5. `api.py`
- **Responsibilities:**
  - OpenAI-compatible REST API endpoints:
    - `POST /v1/chat/completions` (supports multimodal vision and streaming)
    - `POST /v1/completions`
    - `POST /v1/embeddings`
    - `GET /v1/models` & `GET /v1/models/{model_id}`
  - Operator and health endpoints:
    - `GET /health`
    - `GET /kill-all`
    - `GET /worker/{worker_id}/detail`
    - `POST /worker/{worker_id}/kill`
    - `POST /worker/{worker_id}/set-context`
    - `GET /dashboard`
    - `GET /api/proxy-logs`
  - Worker communication channels:
    - `WebSocket /worker/ws` (preferred push channel with session takeover)
    - Long-poll fallback endpoints: `POST /worker/register`, `GET /worker/poll`, `POST /worker/result`, `POST /worker/heartbeat`, `POST /worker/deregister`

#### 6. `server.py`
- **Responsibilities:**
  - FastAPI application factory (`create_app`) with CORS configuration.
  - Background watchdog loop (`watchdog_loop`) managing request timeouts, stalled stream detection, heartbeat expiration, and reconnect grace sweeps.
  - Lifespan management for clean startup and shutdown.

#### 7. `proxy_server.py`
- **Responsibilities:**
  - Thin bootstrap entry point starting single-process `uvicorn.run(...)`.
  - Default `app` instance.
  - 100% backward-compatible symbol re-exports for existing tests and external consumers.

---

## Running & Development

### Local Dev
```bash
# Run with local config file:
python Proxy-Server/proxy_server.py

# Run with base64 environment variable:
PROXY_SERVER_CONFIG=$(base64 -w0 proxy_server_config.json) python Proxy-Server/proxy_server.py
```

### Verification
Run the test suite:
```bash
pytest tests/
```
