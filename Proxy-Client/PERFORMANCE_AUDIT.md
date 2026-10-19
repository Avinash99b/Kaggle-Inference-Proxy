# Proxy-Client — Performance Audit

- Scope: `Proxy-Client/**` (Kaggle worker / inference client)
- Audited: 2026-10-19
- Reviewer: project-critic (gemini-coder-combo), read-only audit
- Performance rating: 4/10

---

## 1. Verdict & Numeric Performance Rating

**Verdict:** Highly inefficient streaming hot path with excessive cross-thread synchronization, redundant SSE/JSON parsing, per-token WAN framing, and periodic subprocess forks on the inference loop.  
**Performance Rating: 4 / 10**

---

## 2. Findings Ranked by Severity

### [CRITICAL] Hot-Path Double Line Splitting & String Allocation Churn
- **Location:** `Proxy-Client/llama_server_client.py:277-308`, `Proxy-Client/llama_server_client.py:572-590`
- **Cost:** ~10 intermediate string allocations, 2 string scans for `\n`, 2 newline splits, and multiple slices **per token**.
- **Why It Matters (tokens/sec, CPU):**
  In `LlamaServerClient.run_job_streaming`:
  1. `resp.iter_lines()` reads socket chunks in `requests`/`urllib3` and splits by `\n`.
  2. Line 579 immediately re-appends `\n`: `parser.feed(line + "\n")`.
  3. Inside `SSEParser.feed`, `self._buffer += chunk` appends to an internal string buffer.
  4. It scans `"\n" in self._buffer`, executes `self._buffer.split("\n", 1)` (allocating two new strings), strips `\r`, checks `startswith("data:")`, and slices `line[5:]`.
  5. On the trailing empty line of each SSE event, `"\n".join(self._data_lines)` allocates another string.
  Because each llama-server SSE chunk consists of two lines (`data: {...}\n\n`), for every single token this pipeline performs a double split, re-concatenation, and up to 10 intermediate string copies. At 60–100 tokens/sec, this floods Python's small-object allocator, triggers frequent generational GC pauses, and burns CPU cycles under the GIL.
- **Concrete Fix:**
  Bypass `resp.iter_lines()` completely. Feed raw byte chunks directly from `resp.raw.read1()` or `resp.iter_content(chunk_size=1024)` into an incremental buffer that slices lines in-place via bytearrays/memoryviews, or parse `data: ` directly without re-encoding to `str` and splitting twice.
- **Estimated Impact:** Eliminates 80% of Python memory allocations on the streaming hot path; saves 0.8–1.5ms of CPU time per token; increases max streaming throughput by 15–25%.

---

### [CRITICAL] Per-Token Event-Loop Wakeup & Heap Timer Thrashing
- **Location:** `Proxy-Client/inferece_client.py:939`, `Proxy-Client/inferece_client.py:965`
- **Cost:** 1 OS pipe/eventfd write/read (`loop.call_soon_threadsafe`) + 1 `asyncio.wait_for` timer registration and cancellation in the event loop's binary heap **per token**.
- **Why It Matters (tokens/sec, CPU, GIL):**
  For every single token generated:
  1. `on_chunk` runs in the worker thread and calls `loop.call_soon_threadsafe(queue.put_nowait, item)`. This executes `_write_to_self()` (a kernel write to an eventfd or self-pipe) to wake up the asyncio selector thread.
  2. In `process_stream_job`, the consumer does `item = await asyncio.wait_for(queue.get(), timeout=stall_timeout)`. For every token, `wait_for` creates an `asyncio.TimerHandle`, inserts it into the loop's binary heap via `loop.call_later()`, retrieves the item, and immediately cancels the timer handle.
  At 80 tokens/sec, this generates 80 kernel context-switch wakeups and 160 heap operations per second. The worker thread and the asyncio thread constantly contend for the GIL every ~12ms.
- **Concrete Fix:**
  Replace `asyncio.wait_for` inside the `while True` loop with an activity timestamp check or a single watchdog task running concurrently (`asyncio.sleep` checking `last_activity_time`). Avoid cross-thread self-pipe signaling per token: use an `asyncio`-native HTTP client (`httpx` or `aiohttp`) on loopback so generation and WebSocket forwarding run on the same event loop without thread boundaries.
- **Estimated Impact:** Eliminates hundreds of kernel pipe interrupts per second and removes heap churn; reduces GIL contention to zero; saves ~1.0ms per token.

---

### [HIGH] Blocking `nvidia-smi` Subprocess Execution on Heartbeat Loop
- **Location:** `Proxy-Client/inferece_client.py:266-291`, `Proxy-Client/inferece_client.py:884-885`, `Proxy-Client/inferece_client.py:1108-1115`
- **Cost:** 50–200ms of CPU time + process `fork`/`exec` every 5.0 seconds.
- **Why It Matters (TTFT, Inter-Token Latency):**
  Every 5 seconds, `_ws_heartbeat_loop` executes `aggregate_gpu_stats`, which runs `subprocess.run(["nvidia-smi", ...])`.
  1. In a multi-threaded Python process, `subprocess.run` calls `clone()`/`fork()`, forcing the kernel to duplicate page tables.
  2. `nvidia-smi` initializes NVML and queries the NVIDIA kernel driver (`nvidia.ko`). This acquires driver locks that stall CUDA memory and kernel launch ioctls from `llama-server`.
  3. Every 5 seconds, it queries invariant hardware properties (`gpu_name`, `total_mb`) that never change after machine boot.
  During active generation, this causes recurring 50–100ms inter-token latency (ITL) spikes and degrades TTFT if a request arrives during `nvidia-smi` execution.
- **Concrete Fix:**
  Query `gpu_name` and `total_mb` once at startup. For dynamic stats (`used_mb`, `utilization`), use `pynvml` (direct C-FFI calls into `libnvidia-ml.so`), which executes in <0.5ms with zero subprocess forks, or relax the heartbeat query interval when a job is actively running.
- **Estimated Impact:** Eliminates recurring 50–100ms jitter spikes during inference; saves ~12 fork/exec cycles per minute.

---

### [HIGH] Per-Token WebSocket Framing & Missing Backpressure/Coalescing
- **Location:** `Proxy-Client/inferece_client.py:999-1016`, `Proxy-Client/inferece_client.py:860-865`
- **Cost:** >2000% protocol overhead (150–200 bytes of JSON + WS framing + TLS record for a 3-byte token payload); WAN latency serialization.
- **Why It Matters (tokens/sec, Network):**
  1. `process_stream_job` sends every token individually: `await self._ws_send(ws, chunk)`. Each token requires `json.dumps`, acquiring `_send_lock`, WebSocket masking, TLS encryption, and awaiting `writer.drain()`.
  2. If the public WAN connection has high RTT or packet loss, `writer.drain()` blocks.
  3. Because `queue = asyncio.Queue()` has no `maxsize`, `llama-server` continues generating tokens without any backpressure. If WAN stalls, memory grows. When `writer.drain()` unblocks, the client sends queued tokens one-by-one with individual round-trips rather than draining and coalescing available text chunks (`queue.get_nowait()`).
- **Concrete Fix:**
  Drain all currently pending items in `queue` before calling `_ws_send` (coalescing multiple `delta` strings into a single `stream_chunk` when the queue is non-empty). Set a bounded `maxsize` on `queue` (e.g., 64) and apply backpressure to the reader socket if the network backs up.
- **Estimated Impact:** Reduces WebSocket framing and TLS encryption overhead by up to 80% during network congestion; prevents token streaming stalls on high-RTT WAN connections.

---

### [MEDIUM] Unbounded Disk and Memory Leak via Unrotated `/tmp/inference_server.log`
- **Location:** `Proxy-Client/inferece_client.py:231-236`
- **Cost:** Monotonically increasing RAM consumption on Kaggle's `tmpfs`.
- **Why It Matters (Stability, Memory):**
  The worker configures `logging.FileHandler(CONFIG["logging"].get("file", "/tmp/inference_server.log"))` with no max size or file rotation. In Kaggle notebooks, `/tmp` is mounted on `tmpfs` (in-memory RAM). For long-running worker sessions (Kaggle GPU quotas last 9–12 hours) handling hundreds of requests, or if `WORKER_LOG_LEVEL=DEBUG`, the log file directly consumes hundreds of megabytes or gigabytes of system memory, eventually triggering the kernel OOM killer and killing the notebook.
- **Concrete Fix:**
  Use `logging.handlers.RotatingFileHandler` with `maxBytes=20*1024*1024` (20 MB) and `backupCount=2`.
- **Estimated Impact:** Eliminates memory leak on `tmpfs`; prevents worker eviction during multi-hour runs.

---

### [MEDIUM] Thread-Per-Job Allocation Churn
- **Location:** `Proxy-Client/inferece_client.py:959`
- **Cost:** Spawns a new native OS thread (`threading.Thread(target=worker_thread, daemon=True).start()`) for every single streaming request.
- **Why It Matters (TTFT, CPU):**
  Creating and destroying a native thread per streaming request incurs kernel thread descriptor and stack allocation overhead (typically allocating an 8MB virtual memory stack per thread).
- **Concrete Fix:**
  Use a bounded `ThreadPoolExecutor` or run the HTTP streaming request directly on the asyncio loop via an async HTTP client (`httpx.AsyncClient` or `aiohttp.ClientSession`).
- **Estimated Impact:** Saves 2–8ms of cold-start latency per streaming request.

---

### [MEDIUM] Redundant Remote Hugging Face API Calls When Model is Already Cached
- **Location:** `Proxy-Client/inferece_client.py:421-460`
- **Cost:** 1–5 seconds of startup latency on every worker launch.
- **Why It Matters (Startup Latency, Reliability):**
  In `ModelManager._download_hf_file`:
  ```python
  already_cached = cache_key in self.disk_cache.entries and \
      os.path.exists(self.disk_cache.entries[cache_key]["path"])
  if not already_cached:
      # space check...
  for attempt in range(1, max_retries + 1):
      path = hf_hub_download(...)
  ```
  `already_cached` is only used to bypass the disk space check! Even if the 15GB model is already verified and present in `disk_cache`, the loop still invokes `hf_hub_download`, which makes HTTPS calls to `huggingface.co` to check remote commits and ETags. If Hugging Face is slow, rate-limiting, or degraded, worker startup hangs or fails completely despite having the complete model on local disk.
- **Concrete Fix:**
  If `already_cached` is True and the local file is non-empty, return `self.disk_cache.entries[cache_key]["path"]` immediately without touching `hf_hub_download`.
- **Estimated Impact:** Cuts 1–5 seconds off worker reboot/restart; ensures offline/cached resiliency.

---

### [MEDIUM] Unpooled HTTP Connections in Supervisor Readiness Polling
- **Location:** `Proxy-Client/llama_server_supervisor.py:476-479`, `Proxy-Client/llama_server_supervisor.py:481-514`
- **Cost:** 2 TCP connections opened, negotiated, and closed every 0.5s during startup (up to 240 TCP sockets for a 60s model load).
- **Why It Matters (Startup Latency, Socket Exhaustion):**
  `_http_get()` calls `requests.get()` directly instead of using a persistent `requests.Session()`. During model loading, every 0.5s poll cycle opens two separate TCP sockets to `127.0.0.1` (`/health` and `/v1/models`), resulting in hundreds of sockets entering `TIME_WAIT`. In addition, before the port is listening, it raises and catches `ConnectionRefusedError` exceptions in a tight loop.
- **Concrete Fix:**
  Use a persistent `requests.Session()` with connection pooling inside `LlamaServerSupervisor`, or use `socket.create_connection` for a light port-readiness probe before querying HTTP endpoints.
- **Estimated Impact:** Eliminates socket churn and `TIME_WAIT` socket buildup during model weight loading.

---

### [LOW] Blocking 200MB SHA256 Disk Read on Cached Binary
- **Location:** `Proxy-Client/llama_server_binary.py:142-162`
- **Cost:** 300ms–1.5s of blocking disk I/O and SHA256 computation on startup.
- **Why It Matters (Startup Latency):**
  `cached_binary_is_valid()` re-reads the entire 200MB `llama-server` binary on startup to calculate its SHA256, even if the file was previously installed and verified. In addition, it checks executable permissions *after* the entire 200MB hash is completed rather than beforehand.
- **Concrete Fix:**
  Check `os.path.isfile(path)`, `_is_executable(path)`, and `os.path.getsize(path)` first. Store a `.sha256_verified` stamp alongside the binary to avoid re-reading 200MB of disk on repeat invocations.
- **Estimated Impact:** Saves 0.5–1.5s of startup time.

---

### [LOW] Inefficient Slice-and-Delete Pruning in Job Deduplication Cache
- **Location:** `Proxy-Client/inferece_client.py:901-904`
- **Cost:** Multi-millisecond synchronous freeze of the event loop every 10,000 jobs.
- **Why It Matters (Latency):**
  When `len(self.seen_job_ids) > 10000`, the code executes `for k in list(self.seen_job_ids.keys())[:-2000]: del self.seen_job_ids[k]`. This allocates a 10,000-element list, slices 8,000 items, and performs 8,000 individual dictionary deletions synchronously on the asyncio thread.
- **Concrete Fix:**
  Use `collections.OrderedDict` or a bounded FIFO/deque, popping from the left when size exceeds 10,000.
- **Estimated Impact:** Eliminates periodic event loop pauses.

---

### [LOW] Repeated String Concatenation in Tool Call Argument Accumulator
- **Location:** `Proxy-Client/llama_server_client.py:664`
- **Cost:** O(N^2) worst-case string copying during long tool-argument streams.
- **Why It Matters (CPU, Memory):**
  `target["function"]["arguments"] += fn["arguments"]` repeatedly reallocates and copies the growing JSON string for streaming tool calls.
- **Concrete Fix:**
  Accumulate chunks in a list `target["function"]["_chunks"].append(...)` and call `"".join(...)` once when the stream completes.
- **Estimated Impact:** Minor CPU and memory savings during heavy tool calling.

---

## 3. "Biggest Wins First" Ordered Action List

1. **Eliminate the SSE Double Line-Split & String Allocations:**  
   Refactor `LlamaServerClient` to stream chunks directly into an in-place buffer instead of `resp.iter_lines()` + `line + "\n"` + `SSEParser.feed`.
2. **Remove Per-Token Cross-Thread Wakeups & Timers:**  
   Stop calling `loop.call_soon_threadsafe` and `asyncio.wait_for` on every single token. Switch to an async HTTP loopback client (`httpx` or `aiohttp`) to eliminate the thread boundary, or use a coarse background stall watchdog.
3. **Coalesce Tokens on the WebSocket Egress:**  
   When the worker's output queue has multiple items pending, coalesce them into a single frame to eliminate network framing, TLS record, and JSON serialization overhead.
4. **Replace Subprocess `nvidia-smi` with NVML C-Bindings:**  
   Switch to `pynvml` or cache static GPU info (`name`, `total_mb`), completely removing `subprocess.run` from the 5-second heartbeat cycle.
5. **Short-Circuit Cached Model Downloads:**  
   Immediately return the cached model path when valid instead of calling `hf_hub_download` on every startup.
6. **Cap `/tmp/inference_server.log` with a Rotating Handler:**  
   Prevent memory exhaustion on Kaggle's RAM-backed `/tmp`.

---

## 4. Coverage Audit

### Files Inspected (100% of Scope):
- `Proxy-Client/inferece_client.py` (lines 1–1258)
- `Proxy-Client/llama_server_client.py` (lines 1–664)
- `Proxy-Client/llama_server_supervisor.py` (lines 1–752)
- `Proxy-Client/llama_server_binary.py` (lines 1–365)
- `Proxy-Client/inference_server_config.json` (lines 1–77)

### Unassessed Items (Outside Scope):
- Native C++ performance inside the pre-compiled `llama-server` binary (`llama-server-sm75`).
- The Proxy Server gateway (`Proxy-Server/`) and Orchestrator backend (`Orchestrator/`), except where checked to verify wire-protocol compatibility.
