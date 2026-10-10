# Kaggle Inference Orchestrator

Multi-account Kaggle deployment orchestrator: manages GPU quotas, deploys inference servers, tracks deployment status via REST API and WebSocket, and provides a web control plane.

## Minimal Bootstrap & GUI-Managed Runtime Configuration

The Orchestrator follows a **minimal bootstrap configuration + GUI-managed runtime configuration** model:

1. **Bootstrap Configuration:** Only the essential credentials and addresses required to start the service and establish communication with the Proxy Server are specified in the static configuration.
2. **Persistent Runtime Settings:** Operational parameters (intervals, machine shapes, timeouts, scheduler, API keys) are managed dynamically through the Orchestrator Settings GUI and persisted without manual JSON editing.
3. **Redis-Backed Accounts:** Kaggle credentials and accounts are managed through the GUI, stored in Redis, and restored automatically across restarts.

### 1. Minimal Bootstrap Configuration

The bootstrap configuration requires only:

```json
{
  "proxy_url": "http://127.0.0.1:8000",
  "proxy_shared_secret": "your-worker-shared-secret",
  "orchestrator_api_shared_secret": "your-orchestrator-api-secret",
  "orchestrator_port": 5000,
  "redis_url": "redis://127.0.0.1:6379/0"
}
```

- `proxy_url`: Address of the Proxy Server.
- `proxy_shared_secret`: Shared secret for Kaggle worker authentication and communication.
- `orchestrator_api_shared_secret`: Secret required to authenticate API and WebSocket connections.
- `redis_url`: Connection string for Redis persistence.
- `orchestrator_port`: (Optional, defaults to `5000`).

All other operational parameters have safe defaults and are managed at runtime.

**Kaggle quota source:** live GPU quota is read from the Kaggle CLI/API via each
account's `kaggle_api_token` (`kaggle_auth.py` / `KaggleService.quota_view`);
the Orchestrator no longer depends on any Android session-seeding client.

### 2. Orchestrator Accounts Management & Redis Storage

Accounts are **no longer maintained in static JSON configuration files**. Instead, they are managed via the **Settings -> Accounts** interface in the dashboard:

- **Data Model:**
  - `account_id`: Unique identifier (Kaggle username).
  - `username`: Kaggle login email or username.
  - `password`: Masked login password.
  - `kaggle_username`: Public Kaggle username used for kernel push/status.
  - `kaggle_api_token`: Masked Kaggle API token (`KGAT_...`).
  - `enabled`: Toggle activation for deployment scheduling.
- **Redis Storage:**
  - Stored under Redis key `orchestrator-accounts-<suffix>` and synchronized with `account_creds` for compatibility.
  - Source of truth is the Orchestrator backend repository.
- **Automatic Startup Restoration:**
  - Upon startup, the Orchestrator connects to Redis and loads existing accounts.
  - If Redis has no accounts but a legacy static config file contains an `accounts` array, the accounts are **idempotently migrated into Redis** without duplicate entries.
  - If Redis is temporarily offline, accounts are preserved from local state (`orchestrator_state.json`) and are never erased.
- **Security & Secret Masking:**
  - Passwords and API tokens are masked in all standard GET responses (`••••••••`).
  - API responses expose `password_configured` and `kaggle_token_configured` booleans.
  - Sensitive values are never printed in cleartext in server logs.

### 3. Orchestrator Settings Categories

The dashboard exposes structured settings under **Settings -> Orchestrator Settings**:

- **Accounts:** Add, edit, remove, and toggle Kaggle accounts.
- **General:** Session limit hours (warning threshold for continuous GPU runtime), max deployment age (hours), completed record retention (days).
- **Deployment:** Machine shape (`NvidiaTeslaT4`, `NvidiaTeslaP100`, `NvidiaTpuVmV38`), Cloud TPU VM toggle, status check polling interval (seconds), kernel reconcile interval (seconds).
- **Quotas:** Quota refresh interval (minutes).
- **Authentication:** Hugging Face API token (`hf_...`) with masked display and update capabilities.
- **Scheduler:** Scheduled Worker Auto-Kill daily execution time (HH:MM IST) with Worker Kill Lock protection.
- **Logging:** Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`).

### 4. Hot-Reload vs Restart Required

| Setting | Hot-Reloadable | Requires Restart |
| :--- | :---: | :---: |
| Kaggle Accounts (add/edit/delete/toggle) | **Yes** (Instant via Redis & WS) | No |
| Quota refresh interval | **Yes** | No |
| Deployment status check interval | **Yes** | No |
| Kernel reconcile interval | **Yes** | No |
| Machine shape / TPU toggle | **Yes** (Applied to next deployment) | No |
| Hugging Face API token | **Yes** | No |
| Auto-kill schedule | **Yes** | No |
| Session limit threshold | **Yes** | No |
| Log level | **Yes** | No |
| Service bind port / Proxy URL | No | **Yes** (Bootstrap) |

---

## Architecture & Module Layout

```
Orchestrator/
├── __init__.py          # Package exports and public interface
├── config.py            # Bootstrap config models, loading, constants, runtime settings dataclasses
├── accounts.py          # Redis-backed AccountRepository, legacy migration, secret masking
├── state.py             # Persistent state storage (RedisStore, StateManager)
├── deployment.py        # Workload generation (Model, Script, Notebook launchers) & HuggingFace integration
├── rotation.py          # Blue-Green Session Rotation coordinator & SessionLifetimeCalculator for persistent workloads
├── kaggle_auth.py       # Kaggle API (KaggleService) & live quota_view integration
├── worker_pool.py       # Orchestrator core engine, account lifecycle, failover & status loops
├── server.py            # FastAPI application factory, REST settings/accounts endpoints, WebSocket, and SPA UI serving
├── ui/                  # Native dashboard frontend workspace (React/Vite pnpm workspace)
├── orchestrator.py      # Bootstrap entrypoint (uvicorn runner and symbol re-export)
└── README.md            # Architecture and configuration documentation
```

---

## Generic Workload Deployment & Persistent Deployment

### 1. Workload Types (`workload_type`)

The Orchestrator supports three primary workload types:

- **`model`:** LLM inference server powered by the **native `llama-server` binary** (no llama-cpp-python). Supports multimodal projectors (`--mmproj`), embeddings (`--embeddings`), and native MTP speculative decoding (`--spec-type draft-mtp`).
- **`script`:** Custom Python `.py` script execution with configurable pip dependencies (`requirements`), environment variables (`env_vars`), CLI arguments, and output logging.
- **`notebook`:** Native Jupyter notebook (`.ipynb`) execution preserving cell structure, markdown, outputs, and metadata, with injected dependency and environment setup cells.

#### Model worker notebook packaging

The model launcher embeds **four** worker sources into the generated Kaggle
notebook via separate `%%writefile` cells, in dependency order:

1. `llama_server_binary.py` — downloads/verifies/caches the pinned `llama-server` binary (streamed download, SHA256 verification, `--version` sanity check, atomic install).
2. `llama_server_supervisor.py` — starts/supervises llama-server on loopback (process group, log draining, OOM context-shrink retries).
3. `llama_server_client.py` — loopback HTTP/SSE client that translates worker jobs to llama-server OpenAI-compatible endpoints.
4. `inference_server_kaggle.py` — the worker entrypoint (deployed from `Proxy-Client/inferece_client.py`).

The pinned binary is downloaded from
`https://your-domain.example/movies/llama-server-sm75` and verified against
SHA256 `3d73017477cb64c9b8a9a32ae097d0a11b4ab48cab05932d5520d56edfbe8bc7`
(configurable via the `llama_server` config section or `LLAMA_SERVER_*`
environment variables). The per-deployment `inference_server_config.json`
override is written with safe JSON quoting and merged over the worker defaults.

### 2. Keep-Alive & Daemon Execution (`keep_alive`)

When `keep_alive: true` is configured, the container does not exit when the main script or notebook execution finishes; it enters an idle keep-alive loop so background services, webhooks, or daemons remain reachable.

### 3. Persistent Deployment & Blue-Green Rotation (`is_persistent`)

> **Protection:** a persistent deployment is treated like a kill-locked
> deployment by every *automatic* cleanup path (scheduled auto-kill, max-age
> expiry, scale-down, idle failover). It is only ever stopped explicitly by the
> user or retired by the rotation coordinator.
>
> **History independence:** a deployment *record* is application history whose
> lifetime is independent of its Kaggle notebook. Deleting/terminating a notebook
> never removes the record. A record is removed only by (a) explicit user
> deletion from the Deployments tab, or (b) expiry of the configured
> `completed_deployment_retention_days`. Reconciliation continuously searches
> every account and reconstructs records for notebooks that still exist, so an
> explicit delete whose notebook deletion failed is rediscovered (never a
> permanent blacklist).

Kaggle enforces a maximum continuous execution limit of **12 hours** per GPU container session. With Persistent Deployment enabled, the Orchestrator continuously monitors the remaining session runtime and account GPU quota:

- **Expiration Timing:** Computes remaining safe execution window as:
  $$\text{Remaining Time} = \min\Big(\text{Session Limit} - \text{Elapsed},\ \text{Account GPU Quota Remaining}\Big)$$
- **Rotation Lead Time:** Initiates rotation when remaining time reaches the configured threshold (default: **45 minutes** lead time) to accommodate queueing and provisioning delays.
- **Blue-Green Overlap Handover:**
  1. Selects candidate account with highest remaining GPU quota.
  2. Provisions replacement Session B (Green) while Session A (Blue) continues serving.
  3. Validates that Session B reaches the `running` healthy state.
  4. If `rotation_strategy: "drain"`, permits Session A a drain window (default 300s) to finish in-flight tasks.
  5. Automatically deletes Session A on Kaggle (`kernels_delete`) and promotes Session B to active.
  6. Includes bounded retries (circuit breaker: max 3 attempts) to prevent quota exhaustion on permanent workload errors.
- **Stateful Workload Note:** Kaggle local disk (`/kaggle/working`) is ephemeral. Stateful workloads requiring persistence across rotations should checkpoint state to external object storage (e.g. S3, GCS, Kaggle Datasets).

---

### Endpoints Reference

- `GET /api/settings/orchestrator` — Fetch Orchestrator runtime settings.
- `PUT /api/settings/orchestrator` — Update and hot-reload Orchestrator runtime settings.
- `GET /api/settings/orchestrator/accounts` — List configured Kaggle accounts (secrets masked).
- `POST /api/settings/orchestrator/accounts` — Add a new Kaggle account (persisted to Redis).
- `PUT /api/settings/orchestrator/accounts/{id}` — Update Kaggle account credentials or status.
- `DELETE /api/settings/orchestrator/accounts/{id}` — Remove a Kaggle account from Redis.
- `GET /api/settings/proxy` — Proxy to Proxy Server runtime settings.
- `PUT /api/settings/proxy` — Update and hot-reload Proxy Server runtime settings.
