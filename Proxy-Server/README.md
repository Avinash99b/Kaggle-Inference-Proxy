# OpenAI-Compatible Multi-Worker Inference Proxy

Public-facing OpenAI-compatible API gateway and router for Kaggle-hosted LLM/VLM inference workers.

## Minimal Bootstrap & GUI-Managed Runtime Configuration

The Proxy Server adheres to the **minimal bootstrap configuration + runtime configuration** model:

1. **Bootstrap Configuration:** Only the host/port binding, worker shared secret, and proxy admin shared secret are required in the static bootstrap config.
2. **Persistent Runtime Settings:** Operational parameters (API keys, timeouts, WebSocket ping rates, retry attempts, CORS origins, logging options) are managed dynamically through the Orchestrator/Proxy Settings interface or REST API and persisted in `proxy_settings.json`.
3. **Hot-Reload Support:** Settings changes are applied immediately to in-flight routing and worker management without restarting the proxy process.

### 1. Minimal Bootstrap Configuration

A minimal `proxy_server_config.json` requires only:

```json
{
  "host": "0.0.0.0",
  "port": 8000,
  "proxy_shared_secret": "your-proxy-shared-secret",
  "worker_shared_secret": "your-worker-shared-secret"
}
```

- `host`: Bind address (default `0.0.0.0`).
- `port`: Port to listen on (default `8000`).
- `proxy_shared_secret`: Secret for administrative and operator access (CORS settings, `/dashboard`, `/kill-all`, `/api/settings`).
- `worker_shared_secret`: Secret for HMAC authentication of connected Kaggle workers.

### 2. Runtime Settings & Persistence

All operational parameters are stored in `proxy_settings.json` (configurable via `PROXY_SETTINGS_PATH`):

- **API Keys:** Authorized client API keys (`client_api_keys`).
- **Timeouts & Deadlines:**
  - `request_timeout_seconds`: Client request execution deadline (default `1800.0`).
  - `worker_heartbeat_timeout_seconds`: Inactivity timeout before a worker is marked offline (default `90.0`).
  - `reconnect_grace_seconds`: Grace period for disconnected workers before jobs are requeued (default `90.0`).
  - `stalled_stream_timeout_seconds`: Maximum gap between SSE tokens (default `60.0`).
  - `worker_job_delivery_timeout_seconds`: Time allowed for a worker to acknowledge job dispatch (default `30.0`).
- **Retries:** `max_job_retries` (default `2`).
- **WebSocket & Keepalive:**
  - `ws_ping_interval_seconds`: Ping frequency to workers (default `20.0`).
  - `ws_ping_timeout_seconds`: Ping reply timeout (default `20.0`).
  - `sse_ping_interval_seconds`: SSE ping interval to client (default `15.0`).
- **CORS & Logging:**
  - `cors_origins`: Allowed CORS origins (e.g. `["*"]`).
  - `log_level`: Python logging level (`INFO`, `DEBUG`, etc.).
  - `proxy_logs_keep_entries`: Number of request logs retained on disk.

### 3. Settings API Endpoints

- `GET /api/settings` — Returns current runtime settings (secrets/keys masked). Requires admin secret.
- `PUT /api/settings` — Updates runtime settings, persists them to disk, and hot-reloads the active configuration without restarting. Requires admin secret.

### 4. Hot-Reload vs Restart Required

| Setting | Hot-Reloadable | Requires Restart |
| :--- | :---: | :---: |
| Client API keys | **Yes** | No |
| Timeouts (request, heartbeat, stalled stream, reconnect) | **Yes** | No |
| Retries (`max_job_retries`) | **Yes** | No |
| WebSocket & SSE ping intervals | **Yes** | No |
| CORS origins | **Yes** | No |
| Log level & logging limits | **Yes** | No |
| Host / Bind Port | No | **Yes** (Bootstrap) |
| Proxy shared secret | No | **Yes** (Bootstrap) |
| Worker shared secret | No | **Yes** (Bootstrap) |

---

## Architecture & Module Layout

The proxy server is modularized into clean, single-responsibility, strongly-typed components:

```
Proxy-Server/
├── __init__.py          # Package exports and public interface
├── config.py            # Bootstrap config models, runtime settings loading, constants, auth helpers
├── jobs.py              # Job dataclass, OpenAI response formatters, SSE stream generators, param extractors
├── workers.py           # WorkerState, WorkerRegistry, load-balanced routing, worker lifecycle & control commands
├── dashboard.py         # Live status HTML rendering & operator dashboard handler (/dashboard)
├── api.py               # FastAPI routers & endpoints (OpenAI /v1 API, worker WS, worker long-poll, settings API)
├── server.py            # FastAPI application factory (create_app), CORS, background watchdog loop
├── proxy_server.py      # Bootstrap entrypoint (re-exports symbols for 100% backward compatibility)
└── README.md            # Architecture and configuration documentation
```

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
