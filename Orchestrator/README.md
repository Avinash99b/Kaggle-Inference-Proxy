# Kaggle Inference Orchestrator

Multi-account Kaggle deployment orchestrator: manages GPU quotas, deploys inference servers, tracks deployment status via REST API and WebSocket.

## Architecture & Module Layout

The orchestrator is split into clean, single-responsibility, strongly-typed modules:

```
Orchestrator/
├── __init__.py          # Package exports and public interface
├── config.py            # Configuration models, constants, and loading utilities
├── state.py             # Persistent state storage (RedisStore, StateManager)
├── deployment.py        # Notebook generation (NotebookGenerator) & HuggingFace integration
├── kaggle_auth.py       # Kaggle API (KaggleService) & Playwright session management (KaggleSessionManager)
├── worker_pool.py       # Orchestrator core engine, worker pool management, lifecycle & failover loops
├── server.py            # FastAPI application factory, REST endpoints, WebSocket routing, auth middleware, and SPA UI serving
├── ui/                  # Native dashboard frontend workspace (React/Vite pnpm workspace)
│   ├── build.py         # Programmatic/CLI build trigger (`python -m Orchestrator.ui.build`)
│   ├── artifacts/dashboard/ # React/Vite dashboard app
│   └── lib/             # Shared TypeScript API client and Zod schemas
├── orchestrator.py      # Thin bootstrap entrypoint (re-exports symbols for backwards compatibility)
└── README.md            # Architecture documentation
```

### 1. `config.py`
- **Responsibilities:**
  - Constants definition (`CONFIG_ENV_VAR`, `SESSIONS_ENV_VAR`, `VALID_MACHINE_SHAPES`, Redis keys, etc.)
  - Data models: `DeploymentState`, `AccountState`, and `OrchestratorConfig`
  - Helpers: JSON normalization (`_normalize_status`, `_json_safe_default`), datetime parsing, slug parsing
  - Environment/File configuration loading (`load_orchestrator_config`)

### 2. `state.py`
- **Responsibilities:**
  - `RedisStore`: Redis-backed persistence for Kaggle login sessions (Playwright `storage_state`), quota snapshots, account credentials, and deployment state cache with graceful fallback.
  - `StateManager`: Local state persistence (`orchestrator_state.json`), loading and saving state safely.

### 3. `deployment.py`
- **Responsibilities:**
  - `NotebookGenerator`: Generates multi-cell Kaggle notebooks with embedded `%%writefile` cells for `inferece_client.py`, `inference_runner_proc.py`, `ssm_checkpoint_manager.py`, and `model_capabilities.py`.
  - `HuggingFaceService`: Cached listing and querying of GGUF model files from HuggingFace Hub.
  - Notebook cell newline formatting utilities.

### 4. `kaggle_auth.py`
- **Responsibilities:**
  - `KaggleSessionManager`: Headless Playwright browser session manager running on a dedicated single-thread executor to scrape GPU quotas without thread-affinity conflicts.
  - `KaggleService`: Official Kaggle API client with lazy per-account token swapping (`KAGGLE_API_TOKEN`) and module cache purging to prevent credential leakage.

### 5. `worker_pool.py`
- **Responsibilities:**
  - `WebSocketManager`: Client connection tracking and broadcast event dispatching.
  - `Orchestrator`: Core orchestration engine managing:
    - Account state and deployment tracking.
    - Startup and periodic reconciliation against live Kaggle kernels.
    - Background loops: quota refresh, deployment status checks, idle failovers (>60s queue timeout), automatic cleanup of expired deployments, and scheduled auto-kill.
    - Worker pool scaling and deployment lifecycle actions (`create_deployment`, `delete_deployment`, `refresh_deployment`).

### 6. `server.py`
- **Responsibilities:**
  - FastAPI application factory (`create_app`) and CORS configuration.
  - Authentication middleware (`require_shared_secret`, `_websocket_secret_is_valid`) supporting Bearer tokens, Basic Auth, query params, and cookies.
  - REST endpoints (`/api/accounts`, `/api/deployments`, `/api/settings`, `/api/health`, `/dashboard`, `/api/proxy-logs`, `/api/workers-count`) and WebSocket endpoint (`/ws`).

### 7. `orchestrator.py`
- **Responsibilities:**
  - Top-level bootstrap entry point starting `uvicorn.run(...)`.
  - Global `orch` and `app` instances.
  - Re-exports all public classes, functions, and models to preserve 100% backward compatibility for all test suites and legacy imports.
