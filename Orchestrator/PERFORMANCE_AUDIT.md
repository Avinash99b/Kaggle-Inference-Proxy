# Orchestrator — Performance Audit

- Scope: `Orchestrator/**` (control plane)
- Audited: 2026-10-19
- Reviewer: project-critic (gemini-coder-combo), read-only audit
- Performance rating: 3.5/10

---

## 1. Verdict & Rating

**Verdict:** The Orchestrator control plane is bottlenecked by a global threading lock across all Kaggle API operations, dynamic module purging/re-importing on every external call, serial N+1 HTTP polling, and synchronous full-state JSON disk/Redis serialization directly on the asyncio event loop.
**Performance Rating: 3.5 / 10**

---

## 2. Findings Ranked by Severity

### [CRITICAL] Global Threading Lock and Dynamic Module Purge/Re-Import on Every Kaggle Call
**Location:** `Orchestrator/kaggle_auth.py:571-626` (`KaggleService._authenticated_api`)

* **The Cost:** Every single Kaggle API invocation (`kernels_status`, `kernels_push`, `quota_view`, `kernels_list`, `kernels_delete`) acquires `self._kaggle_env_lock` (`threading.Lock()`), purges all `kaggle` and `kagglesdk` modules from `sys.modules`, re-imports the entire SDK from disk (parsing/loading dozens of Python modules), makes an un-cached HTTP call to `api.authenticate()`, executes the target call, and purges `sys.modules` again in `finally`.
* **Why It Matters:**
  1. **Zero concurrency across accounts:** Even though `worker_pool.py` uses `asyncio.gather` for quota refreshes (`line 1165`) and reconciliation (`line 1078`), all account operations are strictly serialized behind `self._kaggle_env_lock`.
  2. **Executor Starvation:** Each call offloads to `run_in_executor(None, ...)`. When 10 accounts are polled concurrently, 10 threadpool workers are allocated, but 9 immediately block on the lock while 1 performs disk imports and network round-trips (~1.5–3.0s). The default thread pool (`min(32, cpu_count + 4)`) quickly starves.
  3. **Multi-minute latency under load:** 10 accounts with 1 deployment each generate ~30–40 Kaggle calls/minute across status, quota, and reconciliation loops. At ~2s per serialized call, that is 60–80 seconds of serialized work per 60 seconds of wall clock time. Loops perpetually lag, and user requests (like `POST /api/deployments`) hang for 30–90+ seconds before acquiring the lock.
* **Concrete Fix:** 
  Instantiate and retain account-specific `KaggleApi` client instances in a memory pool (keyed by `account.username`). The `KaggleApiExtended` client allows setting `api.api_client.configuration.api_key` or headers directly per instance without modifying global `os.environ` or purging `sys.modules`. Remove `_purge_kaggle_modules()` and `_kaggle_env_lock`.
* **Estimated Impact:** Eliminates 100% of SDK module re-imports; enables true concurrent network calls across all accounts; reduces batch quota refresh latency from ~25s to ~2s for 10 accounts.

---

### [CRITICAL] Sequential N+1 Status Polling Loop Running on 100% Duty Cycle
**Location:** `Orchestrator/worker_pool.py:1305-1317` (`Orchestrator.deployment_status_loop`)

* **The Cost:** Every 30 seconds, `deployment_status_loop` iterates through all non-terminal deployments in a sequential `for` loop, awaiting `self.kaggle.get_notebook_status(deployment, account)` one by one.
* **Why It Matters:** Because of Finding 1, each status check performs an auth HTTP request + a `kernels_status` HTTP request (~1.5–2.5s). With 15 active deployments, the loop takes $15 \times 2\text{s} = 30\text{s}$ to execute. The loop never sleeps, spending 100% of wall-clock time executing status checks sequentially. If deployments scale to 20+, each iteration takes 40–50 seconds, exceeding the 30-second interval and starving all other orchestrator tasks.
* **Concrete Fix:**
  1. Once Finding 1 is fixed (per-instance auth without global lock), dispatch status checks concurrently with `asyncio.gather(*[...], return_exceptions=True)`.
  2. Batch status querying by account via `api.kernels_list(mine=True)` rather than individual `kernels_status` calls, resolving all deployment states for an account in a single API call.
* **Estimated Impact:** Reduces 30s status polling time for 15 deployments from ~30,000ms to <1,500ms; cuts HTTP requests to Kaggle by 50% (removes redundant `authenticate()` round-trips).

---

### [HIGH] Synchronous Full-State Serialization and Disk I/O on the Asyncio Event Loop
**Location:** `Orchestrator/worker_pool.py:350-363` (`Orchestrator.save_state`) & `Orchestrator/state.py:382-401` (`StateManager.save`)

* **The Cost:** `save_state()` calls `self.state.save()`, which runs `asdict()` across all accounts and deployments, followed by `json.dump(data, f, indent=2)` directly inside a synchronous `with open(...)` file block on the main asyncio thread.
* **Why It Matters:**
  1. `asdict()` performs a recursive deep-copy of all fields. For `WORKLOAD_TYPE_NOTEBOOK`, `workload_spec` stores entire Jupyter notebook files with embedded outputs/base64 figures (often 500 KB to 5 MB each). With 20 deployments, memory graph traversal and deep copying generates 20–50 MB of transient objects.
  2. `indent=2` doubles JSON size and adds massive string formatting overhead.
  3. Synchronous disk writes of 20–50 MB directly on the event loop block all incoming REST requests, WebSocket heartbeats, and proxy proxies for 100–400ms.
  4. `save_state()` is invoked indiscriminately: on every 30s status loop tick (`worker_pool.py:1361`), on every rotation evaluation, on deployment creations/deletions, and on runtime settings updates.
* **Concrete Fix:**
  1. Exclude bulky static specs (`workload_spec`) from `orchestrator_state.json` (store them in dedicated files in `KERNELS_WORKDIR`), or strip them before saving state.
  2. Remove `indent=2` from production state persistence.
  3. Offload the file write and JSON dump to a background thread using `await asyncio.to_thread(...)`, and only save when state has actually mutated (dirty flag check).
* **Estimated Impact:** Eliminates 100–400ms event loop stalls; prevents memory spikes of 50+ MB per tick; reduces disk write bandwidth from ~80 MB/min to <1 MB/min.

---

### [HIGH] Unpipelined, Serial N-Key Redis Writes Inside `save_state()`
**Location:** `Orchestrator/worker_pool.py:379-385` & `Orchestrator/state.py:248-255`

* **The Cost:** In `save_state()`, the orchestrator iterates over all deployments and writes each one individually to Redis:
  ```python
  for dep_id, deployment in self.deployments.items():
      self.sessions.redis.save_deployment(dep_id, asdict(deployment), ttl=deployment_ttl)
  ```
  `save_deployment` calls `client.set(key, json.dumps(...), ex=ttl)` synchronously.
* **Why It Matters:** For 50 deployments, this executes 50 individual synchronous TCP round-trips to Redis on the event loop. At 1–2ms per RTT, this adds 50–100ms of synchronous socket stalls every time `save_state()` runs (every 30s + on every state transition).
* **Concrete Fix:** Use Redis pipelining:
  ```python
  pipe = self._client.pipeline(transaction=False)
  for dep_id, deployment in self.deployments.items():
      pipe.set(self.deployment_key(dep_id), json.dumps(...), ex=deployment_ttl)
  pipe.execute()
  ```
  Even better: persist only the specific deployment that changed (`save_deployment(dep_id)`) rather than rewriting all $N$ deployments on every state change.
* **Estimated Impact:** Compresses 50 round-trips into 1 single round-trip; reduces Redis I/O latency from ~75ms to ~2ms per save.

---

### [HIGH] Redundant N+1 Status Queries During Account Reconciliation
**Location:** `Orchestrator/worker_pool.py:870-894` (`Orchestrator._reconcile_account_deployment`)

* **The Cost:** `_reconcile_account_deployment` first lists all kernels via `await self.kaggle.list_notebooks(account)`. Then, for every kernel matching the deployment slug prefix, it issues an individual `await self.kaggle.get_notebook_status(probe, account)` call.
* **Why It Matters:** If an account has 3 matching kernels, reconciliation executes 1 `kernels_list` call + 3 `kernels_status` calls. Across 10 accounts, this triggers 40 serialized Kaggle calls. Running every reconcile interval (default 3600s, but also triggered during startup and failover), this locks the orchestrator for 60–120 seconds.
* **Concrete Fix:** The kernel object returned by `kernels_list` already contains the execution status or worker status metadata. Extract status directly from the listing result; only fall back to `kernels_status` if the list object lacks status information.
* **Estimated Impact:** Eliminates up to $N$ Kaggle API calls per account during reconciliation; reduces reconciliation runtime from >60s to <10s.

---

### [MEDIUM] `RedisStore.load_all_deployments` Uses Blocking `KEYS *` and Serial GETs
**Location:** `Orchestrator/state.py:268-282` (`RedisStore.load_all_deployments`)

* **The Cost:** Executes `self._client.keys(f"{DEPLOYMENT_REDIS_KEY_PREFIX}:*")`, followed by a sequential Python loop:
  ```python
  for key in keys:
      raw = self._client.get(key)
  ```
* **Why It Matters:**
  1. `KEYS *` is an $O(N)$ operation over the entire Redis keyspace that runs synchronously on the Redis server, freezing all other Redis clients for the duration of the scan.
  2. After keys are retrieved, it makes $N$ sequential network round-trips to fetch values.
* **Concrete Fix:** Replace `client.keys()` with `client.scan_iter(match=prefix, count=100)`. Fetch values using `client.mget(keys)` or an un-transacted pipeline.
* **Estimated Impact:** Eliminates Redis server blocking; replaces $N + 1$ Redis round-trips with 1 batch fetch at startup.

---

### [MEDIUM] WebSocket Broadcast Sequential Await and Per-Client Re-Serialization
**Location:** `Orchestrator/worker_pool.py:204-215` (`WebSocketManager.broadcast`)

* **The Cost:** 
  ```python
  for client in self.clients:
      try:
          await client.send_json(message)
  ```
* **Why It Matters:**
  1. `client.send_json(message)` re-serializes `message` into JSON on every loop iteration. With 10 connected dashboard clients, the same payload is serialized 10 times.
  2. `await client.send_json(...)` sequentially awaits each socket. If one client is on a high-latency connection or experiencing TCP window stalls, the loop blocks, delaying subsequent clients and delaying the background worker/caller awaiting `broadcast()`.
* **Concrete Fix:** Serialize the payload once to a string (`text = json.dumps(message)`), and fan out concurrently using:
  ```python
  await asyncio.gather(*[client.send_text(text) for client in self.clients], return_exceptions=True)
  ```
* **Estimated Impact:** $O(1)$ JSON serialization instead of $O(C)$ ($C = \text{clients}$); immune to single-client latency stalling broadcasts.

---

### [MEDIUM] Quadratic $O(A \times D)$ Deployment Scans in Hot Polling Paths
**Location:** `Orchestrator/server.py:157-171` (`list_accounts`), `accounts.py:65-70` (`account_to_safe_dict`), and `Orchestrator/worker_pool.py:271-293` (`active_deployments_for_account`)

* **The Cost:** `active_deployments_for_account` iterates linearly through `self.deployments.values()` ($O(D)$). The dashboard polls `GET /api/accounts` every 5 seconds. `list_accounts` iterates over all accounts ($A$) and calls `account_to_safe_dict`. Inside `account_to_safe_dict`, it calls `account_capacity_snapshot` (which calls `active_deployments_for_account`) and then immediately calls `active_deployments_for_account` *again*.
* **Why It Matters:** Every 5-second dashboard poll performs $2 \times A \times D$ iterations. For 20 accounts and 100 deployments, that is 4,000 dictionary iterations per poll. The exact same $O(A \times D)$ scan occurs inside `_refresh_all_account_deployment_ids` (called every 30s in `save_state`).
* **Concrete Fix:** Maintain an index mapping `account_id -> set of active deployment_ids` updated on deployment creation, status change, and deletion. `active_deployments_for_account` becomes an $O(1)$ dictionary lookup.
* **Estimated Impact:** Eliminates 4,000+ unnecessary object scans every 5 seconds.

---

### [MEDIUM] Ephemeral HTTP Clients Created on Every Polled Endpoint Request
**Location:** `Orchestrator/server.py:464, 500, 869, 1062, 1096, 1125` & `Orchestrator/deployment.py:753`

* **The Cost:** `async with httpx.AsyncClient(...) as client:` is instantiated inside the route handlers for `get_proxy_logs`, `get_inference_logs`, `get_proxy_settings`, and `list_repo_files`.
* **Why It Matters:** The frontend dashboard polls `GET /api/proxy-logs` every 3 seconds (`refetchInterval: 3000` in `ProxyDashboardTab.tsx`) and `GET /api/inference-logs` every 5 seconds. Creating a new `httpx.AsyncClient` every 3 seconds tears down TCP connections immediately, causing continuous socket setup/teardown churn and accumulation of sockets in `TIME_WAIT` on loopback.
* **Concrete Fix:** Maintain a single, shared `httpx.AsyncClient` instance on the `Orchestrator` service (with keep-alive connection pooling) initialized in `startup()` and closed in `shutdown()`.
* **Estimated Impact:** Eliminates ~30 socket creations/teardowns per minute; cuts local proxy request latency from ~3–6ms to <1ms.

---

### [LOW] Unbounded Memory Growth in `HuggingFaceService._cache`
**Location:** `Orchestrator/deployment.py:738-773` (`HuggingFaceService`)

* **The Cost:** `self._cache: Dict[str, tuple] = {}` caches HuggingFace repo file listings.
* **Why It Matters:** Entries check TTL (`time.time() - timestamp < self.cache_ttl`) when accessed, but expired entries are never evicted or pruned. If users browse many repos or model files over extended uptimes, this dictionary grows monotonically without an upper bound.
* **Concrete Fix:** Use an LRU or bounded cache (e.g. `collections.OrderedDict` limited to 100 items with periodic eviction of expired entries).
* **Estimated Impact:** Prevents slow unbounded memory leak over weeks of uptime.

---

## 3. "Biggest Wins First" Ordered Action List

1. **Decouple Kaggle SDK Auth from `sys.modules` Purge & Remove `_kaggle_env_lock` (`kaggle_auth.py:571`)**
   * *Action:* Instantiate dedicated `KaggleApi` instances per account without clearing `sys.modules`. Remove the global `threading.Lock`.
   * *Gain:* Unblocks concurrent account operations; eliminates thread pool starvation; speeds up all Kaggle operations by 2–5x.
2. **Make `deployment_status_loop` Concurrent & Account-Batched (`worker_pool.py:1305`)**
   * *Action:* Replace serial loop with `asyncio.gather` across accounts.
   * *Gain:* Reduces 30s status polling runtime from 30s (100% saturation) to <2s.
3. **Move State File I/O Off the Event Loop & Strip Bulky Specs (`state.py:382`)**
   * *Action:* Offload `StateManager.save()` to `asyncio.to_thread`. Remove `indent=2`. Strip or externalize `workload_spec` notebooks.
   * *Gain:* Eliminates 100–400ms event loop stalls every 30 seconds; saves tens of megabytes of RAM.
4. **Pipeline Redis Writes in `save_state()` (`worker_pool.py:379`)**
   * *Action:* Wrap deployment persistence in `client.pipeline()`.
   * *Gain:* Reduces Redis network wait from ~75ms to ~2ms per save.
5. **Pre-Serialize and Gather WebSocket Broadcasts (`worker_pool.py:204`)**
   * *Action:* Call `json.dumps()` once; broadcast using `asyncio.gather` with `send_text()`.
   * *Gain:* Prevents a single slow dashboard connection from stalling orchestrator tasks.
6. **Reuse Persistent `httpx.AsyncClient` Across Handlers (`server.py:869, 1062`)**
   * *Action:* Create a shared connection pool on `Orchestrator` for proxy communications.
   * *Gain:* Eliminates ~30 TCP handshake/teardown cycles per minute.
7. **Index Deployments by Account (`worker_pool.py:271`)**
   * *Action:* Maintain an in-memory `Dict[str, Set[str]]` of account-to-deployment IDs.
   * *Gain:* Turns $O(A \times D)$ scans on `GET /api/accounts` (every 5s) into $O(1)$ lookups.

---

## 4. Coverage Audit

### Files Read Whole & Assessed:
* `Orchestrator/config.py` (all 733 lines)
* `Orchestrator/state.py` (all 406 lines)
* `Orchestrator/accounts.py` (all 392 lines)
* `Orchestrator/kaggle_auth.py` (all 980 lines)
* `Orchestrator/deployment.py` (all 777 lines)
* `Orchestrator/rotation.py` (all 540 lines)
* `Orchestrator/worker_pool.py` (all 2,740 lines)
* `Orchestrator/server.py` (all 1,422 lines)
* `Orchestrator/orchestrator.py` (all 210 lines)
* `Orchestrator/generate_kaggle_sessions_env.py` (entrypoint inspected)
* `Orchestrator/test.py` (smoke harness inspected)
* `Orchestrator/ui/` (dashboard polling hooks and refetch intervals inspected)

### Areas Outside Assessment Scope:
* Upstream Kaggle API latency and rate limits imposed by Kaggle servers.
* `Proxy-Server/` internal routing and inference streaming performance (outside Orchestrator control plane scope).
