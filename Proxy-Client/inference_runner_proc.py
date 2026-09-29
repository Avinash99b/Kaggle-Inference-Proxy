"""
inference_runner_proc.py
================================================================================
PERSISTENT child-process entrypoint used by inference_client.py to run
llama.cpp generation calls in a KILLABLE, isolated process.

Why this exists
----------------
llama-cpp-python's create_chat_completion()/__call__() is a blocking native
call with no cancellation hook. If a client disconnects or a job times out
while that call is running in-process, there is no way to stop it: it just
keeps burning GPU time and holding the model's single execution context,
blocking every other queued job behind it until it finally returns on its
own.

Running generation in a separate OS process fixes this: the parent
(inference_client.py) can terminate()/kill() this process the instant a
cancellation is needed, which immediately frees the GPU/context. That's the
only reliable way to "force kill" a stuck inference call.

Persistent, not per-job
------------------------
This process loads the model ONCE at startup and then serves jobs one at a
time in a loop for as long as it lives -- it is NOT spawned fresh per job,
because reloading a multi-GB GGUF model for every single request would add
unacceptable latency to normal (non-cancelled) traffic. The parent only
kills and respawns this process when a job actually needs to be cancelled;
every other job reuses the same warm model.

Protocol (line-delimited JSON over stdin/stdout)
-------------------------------------------------
On startup, this process reads ONE "load" line describing how to load the
model:

    {"type": "load", "model_path": "...", "n_ctx": 4096, "n_batch": 512,
     "n_threads": 8, "n_gpu_layers": -1, "tensor_split": [0.5, 0.5] | null,
     "split_mode": 3, "embedding": false}

"split_mode" (default 1 = LAYER) is llama.cpp's split mode; 3 = TENSOR
splits individual tensors across both GPUs, which measures ~2x faster
decode than LAYER on dual-GPU. Ignored when "tensor_split" is null.

"embedding" (default false) tells llama.cpp to build the model with
embedding output enabled, which is required before any "embeddings"-kind
job will work -- see the embeddings section below.

and emits either:

    {"type": "loaded"}                      -- ready for jobs
    {"type": "load_error", "error": "..."}  -- fatal, process should be
                                                treated as dead by the parent

After a successful load, it then reads one "job" line at a time in a loop:

    {"type": "job", "job_id": "...", "job": { ...same shape as before... }}

and emits, per job:

    {"type": "token", "job_id": ..., "delta": "...", "finish_reason": null|"stop"}
      (zero or more, streaming chat/completion jobs only -- never emitted
       for jobs where tool calling was requested, see TOOL CALLING below)
    {"type": "done", "job_id": ..., "result": {"text": ..., "finish_reason": ...,
                                                 "usage": {...}}}
      (chat/completion jobs)
    {"type": "done", "job_id": ..., "result": {"embeddings": [[...], ...],
                                                 "usage": {...}}}
      (embeddings jobs -- always non-streaming, one vector per input string)
    {"type": "error", "job_id": ..., "error": "..."}

job["kind"] is one of "chat", "completion", or "embeddings". For chat/
completion jobs, job["max_tokens"] may be None/absent, meaning UNLIMITED
generation -- llama-cpp-python itself already treats max_tokens<=0 or None
as "generate until EOS/stop/context limit" (see run_job() below), so this
script passes it straight through rather than substituting its own
default cap.

Embeddings jobs require the model to have been loaded with
{"embedding": true} in the "load" message (see below) -- llama.cpp needs
this flag set at load time to build the model with an embedding-capable
compute graph/pooling head. A model loaded without it will fail any
embeddings job with a clear error rather than silently returning
garbage. Whether a given GGUF actually has good embedding quality still
depends on the model itself (dedicated embedding models like
nomic-embed-text or bge-* work well; a generic chat model's embeddings
are usable but not optimized for retrieval).

then waits for the next "job" line. job_id is included purely so the parent
can sanity-check it's reading events for the job it thinks is running
(this process only ever works on one job at a time).

If the parent kills this process (SIGTERM/SIGKILL) at any point -- during
load, during a job, or while idle between jobs -- the OS tears the whole
thing down immediately, including whatever CUDA context/VRAM it was
holding. There is no cleanup this script needs to do for that case; that's
the entire point of running generation here instead of in-process.

TOOL CALLING
--------------------------------------------------------------------------
This is the ONLY place in the whole stack (proxy / worker / runner) that
knows anything about how a particular model expresses a tool call in text.
The proxy is completely model-agnostic: it just forwards "tools",
"tool_choice", and "parallel_tool_calls" from the client request straight
through, and expects a normalized OpenAI-compatible response back. This
runner is what does that normalization.

Different model families emit tool calls in wildly different text shapes
when there's no llama-cpp-python chat-handler support that already returns
structured tool_calls (which, empirically, is the common case -- e.g. with
chat_format left as None, so llama-cpp-python renders prompts using the
GGUF's own tokenizer.chat_template, Qwen3-Coder happily accepts a "tools"
list and produces correct native XML in message.content, but
llama-cpp-python does NOT parse that XML back into message.tool_calls
itself -- note there is no registered chat_format="qwen" handler in
llama-cpp-python; don't reintroduce that string here). Rather than
hardcode one model's tag format,
tool-call extraction is done by a small PARSER REGISTRY
(TOOL_CALL_PARSERS below): each registered ToolCallParser knows how to
recognize and parse ONE text shape. normalize_model_output() tries each
parser in order and uses the first one that successfully matches:

    QwenXMLParser     -- Qwen3-Coder's native <tool_call><function=...>
                          <parameter=...>...</parameter></function>
                          </tool_call> XML-ish tags.
    HermesJSONParser  -- NousResearch Hermes-style
                          <tool_call>{"name": ..., "arguments": {...}}
                          </tool_call> (plain JSON inside the XML tag,
                          no nested function/parameter tags).
    OpenAIJSONParser   -- a raw OpenAI-shaped tool_calls JSON array/object
                          emitted directly as/within the text, no XML tag
                          wrapper at all (some models/prompt templates do
                          this).
    GenericJSONParser  -- last-resort fallback for models with no native
                          tool-calling training (e.g. Gemma) that have
                          instead been PROMPTED to emit a JSON object
                          naming a function and arguments. Scans the text
                          for the first JSON value that looks tool-call
                          shaped ({"name": ..., "arguments": {...}} or a
                          list of those) and accepts it if it does.

Adding support for a new model's tag format later means writing one new
ToolCallParser subclass and adding it to TOOL_CALL_PARSERS -- nothing
else in this file, the worker, or the proxy needs to change.

Every chat job (streaming or not) is funneled through
normalize_model_output(), which returns a single canonical shape:

    {"content": "...", "tool_calls": None,      "finish_reason": "stop"}
    {"content": "",    "tool_calls": [...],      "finish_reason": "tool_calls"}

"tool_calls", when present, is already OpenAI-shaped:

    [{"id": "call_...", "type": "function",
      "function": {"name": "...", "arguments": "<json string>"}}, ...]

The proxy and inference_client.py never need to know which parser matched
or what the model's native format was -- they only ever see this shape.

Streaming is intentionally disabled whenever tool calling is requested
(tools present and tool_choice != "none"), even if the client asked for
stream=True. Detecting a tagged tool call reliably requires seeing the
model's full output -- a partial "<tool_c" at the end of a token chunk is
indistinguishable from prose that happens to start the same way -- so a
non-streaming generation pass followed by parsing is the simple, correct
choice here. Streamed/incremental tool-call detection could be added
later by teaching each parser to work against a growing text buffer, but
that's deliberately out of scope for now.
"""

from __future__ import annotations

import base64
import collections
import json
import logging
import os
import re
import sys
import time
import traceback
import hashlib
import threading
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Dict, List, Tuple

try:
    import numpy as np
except ImportError:
    np = None

# Import or define SSM Checkpoint Manager
try:
    from ssm_checkpoint_manager import (
        SSMCheckpoint,
        SSMCheckpointStore,
        GLOBAL_CHECKPOINT_STORE,
        is_recurrent_model,
        get_recurrent_state_bytes,
        set_recurrent_state_bytes,
        reset_recurrent_state,
        apply_checkpoint_to_llm,
    )
except ImportError:
    # Inline fallback if ssm_checkpoint_manager is not present
    @dataclass
    class SSMCheckpoint:
        conversation_id: str
        pos: int
        prefix_tokens: Tuple[int, ...]
        prefix_hash: str
        model_id: str
        valid: bool
        state_bytes: bytes
        created_at: float
        state_kind: str = "recurrent_partial"
        size_bytes: int = field(init=False)

        def __post_init__(self):
            if self.state_kind not in ("recurrent_partial", "sequence_full"):
                raise ValueError(f"Invalid state_kind '{self.state_kind}', must be 'recurrent_partial' or 'sequence_full'")
            self.size_bytes = len(self.state_bytes)

    class SSMCheckpointStore:
        def __init__(
            self,
            rolling_limit: int = 10,
            storage_dir: Optional[str] = None,
            max_conversations: int = 50,
            max_disk_bytes: Optional[int] = None,
        ):
            self.rolling_limit = max(1, rolling_limit)
            self.max_conversations = max(1, max_conversations)
            self.max_disk_bytes = (
                max_disk_bytes
                if max_disk_bytes is not None
                else int(os.environ.get("SSM_CHECKPOINT_MAX_DISK_BYTES", 2 * 1024 * 1024 * 1024))
            )
            self.storage_dir = (
                storage_dir
                if storage_dir is not None
                else os.environ.get("SSM_CHECKPOINT_DIR", "/tmp/kaggle_proxy_ssm_checkpoints")
            )
            self._lock = threading.Lock()
            self.store: Dict[str, List[SSMCheckpoint]] = collections.defaultdict(list)
            self.metrics = {
                "created": 0,
                "evicted": 0,
                "lookups": 0,
                "hits": 0,
                "misses": 0,
                "restores_success": 0,
                "restores_failed": 0,
                "rejections": 0,
                "tokens_reevaluated_saved": 0,
            }
            if self.storage_dir:
                try:
                    os.makedirs(self.storage_dir, exist_ok=True)
                    self._load_from_disk_unlocked()
                except Exception:
                    pass

        def _get_conv_file_path(self, conversation_id: str) -> str:
            safe_key = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:24]
            return os.path.join(self.storage_dir, f"conv_{safe_key}.json")

        def _load_from_disk_unlocked(self) -> None:
            if not self.storage_dir or not os.path.isdir(self.storage_dir):
                return
            try:
                files = [
                    f for f in os.listdir(self.storage_dir)
                    if f.startswith("conv_") and f.endswith(".json")
                ]
            except Exception:
                return

            for fname in sorted(files):
                fpath = os.path.join(self.storage_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if not isinstance(data, dict):
                        continue
                    conv_id = data.get("conversation_id")
                    raw_ckpts = data.get("checkpoints", [])
                    if not conv_id or not isinstance(raw_ckpts, list):
                        continue
                    expected_fname = f"conv_{hashlib.sha256(conv_id.encode('utf-8')).hexdigest()[:24]}.json"
                    if fname != expected_fname:
                        continue

                    valid_ckpts = []
                    for item in raw_ckpts:
                        if not isinstance(item, dict):
                            continue
                        try:
                            pos = int(item["pos"])
                            if pos <= 0:
                                continue
                            prefix_tokens = tuple(int(x) for x in item["prefix_tokens"])
                            if len(prefix_tokens) < pos:
                                continue
                            model_id = str(item.get("model_id", "")).strip()
                            if not model_id:
                                continue
                            b64_str = item.get("state_bytes_b64", "")
                            state_bytes = base64.b64decode(b64_str.encode("ascii"), validate=True)
                            if not state_bytes:
                                continue
                            prefix_hash = str(item.get("prefix_hash", ""))
                            valid = bool(item.get("valid", True))
                            created_at = float(item.get("created_at", time.time()))
                            state_kind = str(item.get("state_kind", "recurrent_partial")).strip()
                            if state_kind not in ("recurrent_partial", "sequence_full"):
                                continue
                            valid_ckpts.append(
                                SSMCheckpoint(
                                    conversation_id=conv_id,
                                    pos=pos,
                                    prefix_tokens=prefix_tokens,
                                    prefix_hash=prefix_hash,
                                    model_id=model_id,
                                    valid=valid,
                                    state_bytes=state_bytes,
                                    created_at=created_at,
                                    state_kind=state_kind,
                                )
                            )
                        except Exception:
                            continue
                    if valid_ckpts:
                        valid_ckpts.sort(key=lambda c: c.pos)
                        if len(valid_ckpts) > self.rolling_limit:
                            valid_ckpts = valid_ckpts[-self.rolling_limit:]
                        self.store[conv_id] = valid_ckpts
                except Exception:
                    continue
            self._enforce_max_conversations_unlocked()
            self._enforce_disk_byte_cap_unlocked()

        def _write_conversation_to_disk_unlocked(self, conversation_id: str) -> None:
            if not self.storage_dir:
                return
            file_path = self._get_conv_file_path(conversation_id)
            checkpoints = self.store.get(conversation_id, [])
            if not checkpoints:
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except Exception:
                        pass
                return
            tmp_path = f"{file_path}.tmp.{os.getpid()}_{time.time()}"
            try:
                data = {
                    "conversation_id": str(conversation_id),
                    "checkpoints": [
                        {
                            "pos": int(c.pos),
                            "prefix_tokens": [int(token) for token in c.prefix_tokens],
                            "prefix_hash": str(c.prefix_hash),
                            "model_id": str(c.model_id),
                            "valid": bool(c.valid),
                            "created_at": float(c.created_at),
                            "state_kind": str(c.state_kind),
                            "state_bytes_b64": base64.b64encode(c.state_bytes).decode("ascii"),
                        }
                        for c in checkpoints
                    ],
                }
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                os.replace(tmp_path, file_path)
            except Exception:
                pass
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

        def _remove_conversation_from_disk_unlocked(self, conversation_id: str) -> None:
            if not self.storage_dir:
                return
            file_path = self._get_conv_file_path(conversation_id)
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except Exception:
                    pass

        def _enforce_max_conversations_unlocked(self) -> None:
            while len(self.store) > self.max_conversations:
                oldest_conv = min(
                    self.store.keys(),
                    key=lambda cid: min((c.created_at for c in self.store[cid]), default=0.0)
                )
                del self.store[oldest_conv]
                self._remove_conversation_from_disk_unlocked(oldest_conv)

        def _enforce_disk_byte_cap_unlocked(self) -> None:
            if self.max_disk_bytes <= 0:
                return
            while self.store:
                total_bytes = sum(
                    sum(c.size_bytes for c in ckpts)
                    for ckpts in self.store.values()
                )
                if total_bytes <= self.max_disk_bytes:
                    break
                oldest_conv = min(
                    self.store.keys(),
                    key=lambda cid: min((c.created_at for c in self.store[cid]), default=0.0)
                )
                if self.store[oldest_conv]:
                    self.store[oldest_conv].pop(0)
                    self.metrics["evicted"] += 1
                    if not self.store[oldest_conv]:
                        del self.store[oldest_conv]
                        self._remove_conversation_from_disk_unlocked(oldest_conv)
                    else:
                        self._write_conversation_to_disk_unlocked(oldest_conv)
                else:
                    del self.store[oldest_conv]
                    self._remove_conversation_from_disk_unlocked(oldest_conv)

        def set_rolling_limit(self, limit: int) -> None:
            with self._lock:
                self.rolling_limit = max(1, limit)

        def save_checkpoint(
            self,
            conversation_id: str,
            pos: int,
            tokens: Sequence[int],
            model_id: str,
            state_bytes: bytes,
            state_kind: str = "recurrent_partial",
        ) -> SSMCheckpoint:
            if pos <= 0 or not state_bytes:
                raise ValueError("Invalid checkpoint pos or empty state_bytes")
            if len(tokens) < pos:
                raise ValueError("tokens length is less than checkpoint pos")
            if not model_id or not str(model_id).strip():
                raise ValueError("model_id must be non-empty")
            if state_kind not in ("recurrent_partial", "sequence_full"):
                raise ValueError(f"Invalid state_kind '{state_kind}', must be 'recurrent_partial' or 'sequence_full'")
            prefix_tuple = tuple(int(x) for x in tokens[:pos])
            prefix_hash = hashlib.sha256(
                f"{model_id}:{pos}:".encode() + str(prefix_tuple).encode()
            ).hexdigest()[:16]
            ckpt = SSMCheckpoint(
                conversation_id, pos, prefix_tuple, prefix_hash, model_id, True, state_bytes, time.time(), state_kind
            )
            with self._lock:
                checkpoints = self.store[conversation_id]
                self.store[conversation_id] = [c for c in checkpoints if c.pos != pos]
                self.store[conversation_id].append(ckpt)
                self.store[conversation_id].sort(key=lambda c: c.pos)
                self.metrics["created"] += 1
                while len(self.store[conversation_id]) > self.rolling_limit:
                    self.store[conversation_id].pop(0)
                    self.metrics["evicted"] += 1
                self._enforce_max_conversations_unlocked()
                self._enforce_disk_byte_cap_unlocked()
                self._write_conversation_to_disk_unlocked(conversation_id)
                return ckpt

        def get_newest_compatible_checkpoint(
            self,
            conversation_id: str,
            tokens: Sequence[int],
            model_id: str,
        ) -> Tuple[Optional[SSMCheckpoint], int]:
            with self._lock:
                self.metrics["lookups"] += 1
                checkpoints = self.store.get(conversation_id, [])
                for ckpt in reversed(checkpoints):
                    if not ckpt.valid or ckpt.model_id != model_id or ckpt.pos > len(tokens):
                        continue
                    if tuple(tokens[:ckpt.pos]) == ckpt.prefix_tokens:
                        self.metrics["hits"] += 1
                        return ckpt, ckpt.pos
                    else:
                        debug_env = os.environ.get("SSM_CHECKPOINT_DEBUG", "0").strip().lower() in ("1", "true", "yes")
                        if debug_env:
                            lcp = 0
                            for a, b in zip(tokens, ckpt.prefix_tokens):
                                if a == b:
                                    lcp += 1
                                else:
                                    break
                            logger.info(
                                "[ssm_checkpoint_debug] conv=%s candidate_pos=%d requested_len=%d lcp=%d mismatch_at=%d",
                                conversation_id, ckpt.pos, len(tokens), lcp, lcp
                            )
                self.metrics["misses"] += 1
                return None, 0

        def clear_conversation(self, conversation_id: str) -> int:
            with self._lock:
                ckpts = self.store.pop(conversation_id, [])
                self._remove_conversation_from_disk_unlocked(conversation_id)
                return len(ckpts)

        def get_memory_usage(self) -> Dict[str, Any]:
            with self._lock:
                total_bytes = sum(sum(c.size_bytes for c in ckpts) for ckpts in self.store.values())
                return {"total_bytes": total_bytes, "metrics": dict(self.metrics)}

    GLOBAL_CHECKPOINT_STORE = SSMCheckpointStore(10)

    def is_recurrent_model(llm: Any) -> bool:
        if getattr(llm, "_is_recurrent", False) or getattr(llm, "_is_hybrid", False):
            return True
        try:
            import llama_cpp.llama_cpp as lc
            model_ptr = getattr(getattr(llm, "_model", None), "model", None) or getattr(llm, "model", None)
            if model_ptr and (
                getattr(lc, "llama_model_is_recurrent", lambda m: False)(model_ptr)
                or getattr(lc, "llama_model_is_hybrid", lambda m: False)(model_ptr)
            ):
                return True
            ctx_ptr = getattr(getattr(llm, "_ctx", None), "ctx", None) or getattr(llm, "ctx", None)
            if ctx_ptr and hasattr(lc, "llama_state_seq_get_size_ext"):
                if lc.llama_state_seq_get_size_ext(ctx_ptr, 0, 1) > 0:
                    return True
        except Exception:
            pass
        return False

    def get_recurrent_state_bytes(llm: Any, full_sequence: bool = False) -> Optional[bytes]:
        if hasattr(llm, "recurrent_state"):
            return getattr(llm, "recurrent_state")
        try:
            import llama_cpp.llama_cpp as lc
            import ctypes
            ctx_ptr = getattr(getattr(llm, "_ctx", None), "ctx", None) or getattr(llm, "ctx", None)
            flags = 0 if full_sequence else getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
            if ctx_ptr and hasattr(lc, "llama_state_seq_get_size_ext"):
                sz = lc.llama_state_seq_get_size_ext(ctx_ptr, 0, flags)
                if sz > 0:
                    buf = (ctypes.c_ubyte * sz)()
                    written = lc.llama_state_seq_get_data_ext(ctx_ptr, buf, sz, 0, flags)
                    if written > 0:
                        return bytes(buf[:written])
            elif ctx_ptr and hasattr(lc, "llama_state_seq_get_size"):
                sz = lc.llama_state_seq_get_size(ctx_ptr, 0)
                if sz > 0:
                    buf = (ctypes.c_ubyte * sz)()
                    written = lc.llama_state_seq_get_data(ctx_ptr, buf, sz, 0)
                    if written > 0:
                        return bytes(buf[:written])
        except Exception:
            pass
        return None

    def set_recurrent_state_bytes(llm: Any, state_bytes: bytes, full_sequence: bool = False) -> bool:
        if hasattr(llm, "recurrent_state"):
            llm.recurrent_state = state_bytes
            return True
        try:
            import llama_cpp.llama_cpp as lc
            import ctypes
            ctx_ptr = getattr(getattr(llm, "_ctx", None), "ctx", None) or getattr(llm, "ctx", None)
            flags = 0 if full_sequence else getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
            if ctx_ptr and hasattr(lc, "llama_state_seq_set_data_ext"):
                sz = len(state_bytes)
                buf = (ctypes.c_ubyte * sz).from_buffer_copy(state_bytes)
                return lc.llama_state_seq_set_data_ext(ctx_ptr, buf, sz, 0, flags) > 0
            elif ctx_ptr and hasattr(lc, "llama_state_seq_set_data"):
                sz = len(state_bytes)
                buf = (ctypes.c_ubyte * sz).from_buffer_copy(state_bytes)
                return lc.llama_state_seq_set_data(ctx_ptr, buf, sz, 0) > 0
        except Exception:
            pass
        return False

    def reset_recurrent_state(llm: Any) -> bool:
        if hasattr(llm, "recurrent_state"):
            llm.recurrent_state = b""
            return True
        try:
            import llama_cpp.llama_cpp as lc
            import ctypes
            ctx_ptr = getattr(getattr(llm, "_ctx", None), "ctx", None) or getattr(llm, "ctx", None)
            if ctx_ptr:
                if hasattr(lc, "llama_state_seq_clear"):
                    lc.llama_state_seq_clear(ctx_ptr, 0)
                    return True
                if hasattr(lc, "llama_state_seq_get_size_ext") and hasattr(lc, "llama_state_seq_set_data_ext"):
                    sz = lc.llama_state_seq_get_size_ext(ctx_ptr, 0, 1)
                    if sz > 0:
                        buf = (ctypes.c_ubyte * sz)()
                        lc.llama_state_seq_set_data_ext(ctx_ptr, buf, sz, 0, 1)
                        return True
        except Exception:
            pass
        return False

    def apply_checkpoint_to_llm(llm: Any, checkpoint: SSMCheckpoint, full_prompt_tokens: Sequence[int]) -> int:
        pos = checkpoint.pos
        current_active = getattr(llm, "_active_conversation_id", None)
        same_conversation = (current_active == checkpoint.conversation_id)

        model_is_hybrid = False
        if getattr(llm, "_is_hybrid", None) is not None:
            model_is_hybrid = bool(llm._is_hybrid)
        else:
            try:
                import llama_cpp.llama_cpp as lc
                model_ptr = getattr(getattr(llm, "_model", None), "model", None) or getattr(llm, "model", None)
                if model_ptr and hasattr(lc, "llama_model_is_hybrid"):
                    model_is_hybrid = bool(lc.llama_model_is_hybrid(model_ptr))
            except Exception:
                pass

        if not same_conversation:
            if model_is_hybrid:
                if checkpoint.state_kind == "sequence_full":
                    if set_recurrent_state_bytes(llm, checkpoint.state_bytes, full_sequence=True):
                        llm.n_tokens = pos
                        prefix_slice = list(full_prompt_tokens[:pos])
                        if hasattr(llm, "_input_ids"):
                            for i, t in enumerate(prefix_slice):
                                llm._input_ids[i] = t
                        setattr(llm, "_active_conversation_id", checkpoint.conversation_id)
                        llm._requires_eval = True
                        setattr(llm, "_ssm_restored_pos", pos)
                        return pos
                    else:
                        reset_recurrent_state(llm)
                        llm.n_tokens = 0
                        return 0
                else:
                    try:
                        ctx_obj = getattr(llm, "_ctx", None)
                        if ctx_obj and hasattr(ctx_obj, "kv_cache_seq_rm"):
                            ctx_obj.kv_cache_seq_rm(-1, 0, -1)
                    except Exception:
                        pass
                    reset_recurrent_state(llm)
                    llm.n_tokens = 0
                    setattr(llm, "_active_conversation_id", checkpoint.conversation_id)
                    return 0
            else:
                try:
                    ctx_obj = getattr(llm, "_ctx", None)
                    if ctx_obj and hasattr(ctx_obj, "kv_cache_seq_rm"):
                        ctx_obj.kv_cache_seq_rm(-1, 0, -1)
                except Exception:
                    pass
                llm.n_tokens = 0
                setattr(llm, "_active_conversation_id", checkpoint.conversation_id)
                if set_recurrent_state_bytes(llm, checkpoint.state_bytes, full_sequence=False):
                    llm.n_tokens = pos
                    prefix_slice = list(full_prompt_tokens[:pos])
                    if hasattr(llm, "_input_ids"):
                        for i, t in enumerate(prefix_slice):
                            llm._input_ids[i] = t
                    llm._requires_eval = True
                    setattr(llm, "_ssm_restored_pos", pos)
                    return pos
                else:
                    reset_recurrent_state(llm)
                    return 0

        is_full = (checkpoint.state_kind == "sequence_full")
        if not set_recurrent_state_bytes(llm, checkpoint.state_bytes, full_sequence=is_full):
            reset_recurrent_state(llm)
            llm.n_tokens = 0
            return 0

        rm_ok = False
        try:
            ctx_obj = getattr(llm, "_ctx", None)
            if ctx_obj and hasattr(ctx_obj, "kv_cache_seq_rm"):
                res = ctx_obj.kv_cache_seq_rm(-1, pos, -1)
                if res is True or (isinstance(res, int) and not isinstance(res, bool) and res > 0):
                    rm_ok = True
            else:
                import llama_cpp.llama_cpp as lc
                ctx_ptr = getattr(getattr(llm, "_ctx", None), "ctx", None) or getattr(llm, "ctx", None)
                if ctx_ptr and hasattr(lc, "llama_memory_seq_rm"):
                    res = lc.llama_memory_seq_rm(ctx_ptr, 0, pos, -1)
                    if res is True or (isinstance(res, int) and not isinstance(res, bool) and res > 0):
                        rm_ok = True
                elif ctx_ptr and hasattr(lc, "llama_kv_cache_seq_rm"):
                    res = lc.llama_kv_cache_seq_rm(ctx_ptr, -1, pos, -1)
                    if res is True or (isinstance(res, int) and not isinstance(res, bool) and res > 0):
                        rm_ok = True
        except Exception:
            rm_ok = False

        if not rm_ok:
            reset_recurrent_state(llm)
            llm.n_tokens = 0
            return 0

        llm.n_tokens = pos
        prefix_slice = list(full_prompt_tokens[:pos])
        if hasattr(llm, "_input_ids"):
            for i, t in enumerate(prefix_slice):
                llm._input_ids[i] = t
        setattr(llm, "_active_conversation_id", checkpoint.conversation_id)
        llm._requires_eval = True
        setattr(llm, "_ssm_restored_pos", pos)
        return pos

_LLM_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Logging -- goes to stderr so it never gets mixed into the stdout
# line-protocol the parent process is reading token/done/error frames from.
# --------------------------------------------------------------------------- #

logger = logging.getLogger("inference_runner")
_LOG_LEVEL = os.environ.get("RUNNER_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    stream=sys.stderr,
    level=getattr(logging, _LOG_LEVEL, logging.INFO),
    format="[runner] %(levelname)s %(message)s",
)

# Global active MtpDraftModel instance when MTP speculative decoding is enabled
CURRENT_MTP_DRAFT = None


# --------------------------------------------------------------------------- #
# Protect the stdout line-protocol from llama.cpp's native (C-level) logging.
#
# llama-cpp-python's verbose=True (and, on some builds/versions, even
# verbose=False -- see e.g. abetlen/llama-cpp-python#478/#1245) does NOT
# route through Python's sys.stdout/sys.stderr. The underlying llama.cpp
# library logs via printf()/fprintf() directly against the OS-level file
# descriptors (FD 1 = stdout, FD 2 = stderr), completely bypassing any
# Python-level stream redirection. That native logging includes, among
# other things, a full dump of the GGUF's Jinja2 chat_template -- a
# multi-thousand-character blob containing literal embedded newlines --
# printed once per model load ("Using gguf chat template: ...").
#
# This runner's entire IPC contract with its parent (inference_client.py)
# is a STRICT line-delimited JSON channel over stdout: the parent calls
# proc.stdout.readline() expecting exactly one JSON object per line. If
# llama.cpp's native logger writes to the real FD 1 at any point --
# especially something as large and multi-line as the chat template dump
# -- it corrupts that channel: the parent's readline()/json.loads() either
# throws or blocks forever waiting for a line boundary that never arrives
# in the shape it expects. In production this showed up as a job_lock
# acquisition timeout (30s), a forced subprocess kill, and a garbled
# fragment of raw Jinja2 template source showing up inside what looked
# like a stderr-based error explanation (it was really just whatever
# unconsumed bytes were sitting in the pipe at cleanup time).
#
# Fix: before doing ANYTHING else (importing llama_cpp, loading a model),
# duplicate the process's real stdout FD aside so _emit() can keep writing
# well-formed JSON through it directly, then redirect the process's actual
# FD 1 to point at FD 2 (stderr). Any native C-level printf() to "stdout"
# after this point -- verbose=True or not, this llama-cpp-python version
# or a future one -- lands harmlessly on stderr instead of corrupting the
# JSON protocol. sys.stdout (the Python-level object _emit() uses) is
# replaced with a file object wrapping the duplicated FD, so no code below
# needs to change how it calls _emit()/print().
# --------------------------------------------------------------------------- #

def _protect_stdout_protocol() -> None:
    """Redirect the OS-level stdout FD to stderr, after saving a private
    duplicate of the original stdout FD for _emit() to write the JSON
    protocol through. Idempotent-ish: safe to call once, early, before any
    native library that might log to stdout gets imported/used."""
    try:
        real_stdout_fd = os.dup(sys.stdout.fileno())
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        # Reopen sys.stdout as a proper Python file object wrapping the
        # saved duplicate, line-buffered, so _emit()'s existing
        # sys.stdout.write(...)/.flush() calls keep working unchanged --
        # they just now go through the private duplicate FD instead of
        # the (now stderr-aliased) original FD 1.
        sys.stdout = os.fdopen(real_stdout_fd, mode="w", buffering=1)
    except Exception:
        # If this fails for any reason (unusual stdio setup, FDs already
        # closed, etc.), fall back to the old behavior rather than
        # crashing the runner outright -- worst case we're back to the
        # pre-fix corruption risk, not a new failure mode.
        logger.warning(
            "could not isolate stdout FD from native library logging; "
            "the JSON protocol channel may be at risk if any native "
            "library logs to stdout",
        )


_protect_stdout_protocol()


def _emit(obj: dict) -> None:
    try:
        sys.stdout.write(json.dumps(obj, default=str) + "\n")
        sys.stdout.flush()
    except (BrokenPipeError, IOError):
        pass


def _read_line() -> dict:
    """Read and parse one JSON line from stdin. Returns {} on EOF (parent
    closed the pipe / this process should exit)."""
    raw = sys.stdin.readline()
    if not raw:
        return {}
    raw = raw.strip()
    if not raw:
        return {}
    return json.loads(raw)


# =============================================================================
# Tool-call parser registry
# =============================================================================


@dataclass
class ParsedToolCalls:
    """Result of a successful parse: the leftover prose (if any) that came
    before/around the tool-call block, plus the extracted calls already in
    OpenAI tool_calls shape."""

    content: str
    tool_calls: list[dict]


class ToolCallParser:
    """One parser = one model family's native (or prompted) tool-call text
    shape. Implementations should be conservative: return None quickly if
    the text clearly doesn't match this parser's shape, rather than
    guessing. normalize_model_output() relies on that to try the next
    parser in the registry instead of misfiring on partially-matching
    text."""

    name = "base"

    def parse(
        self, text: str, tools: Any, job_id: str
    ) -> Optional[ParsedToolCalls]:
        raise NotImplementedError


def _clean_tag_value(value: str) -> str:
    return value.strip().strip('"').strip("'")


def _extract_tool_schema_map(tools: object) -> dict:
    schema_map = {}
    if not isinstance(tools, list):
        return schema_map
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = (
            tool.get("function") if isinstance(tool.get("function"), dict) else None
        )
        if not function:
            continue
        name = function.get("name")
        if not name:
            continue
        schema_map[str(name)] = function.get("parameters") or {}
    return schema_map


def _convert_tools_for_template(tools: object) -> object:
    """Return the tools list in the format llama-cpp-python's chat handler
    and the GGUF chat templates both expect.

    This is intentionally a pass-through of the ORIGINAL OpenAI tools format:
        [{"type": "function", "function": {"name": "...", "description": "...",
          "parameters": {...}}}]

    Two consumers share this same list, and both require the OpenAI shape:

    1. llama-cpp-python's own chat handler. When tool_choice forces a
       specific function it does `tool = next(t for t in tools if
       t["function"]["name"] == name)` (llama_chat_format.py line ~709) and
       reads `tool["function"]["parameters"]` to build an output grammar.
       Any flat/abbreviated format crashes that lookup with KeyError:
       'function' (exactly the failure seen in local testing when tools
       were converted to [{"name", "parameters"}]).

    2. The GGUF chat templates. Modern templates (Qwen3/Qwen3-Coder,
       Hermes, Llama 3.x, etc.) either render each tool with
       `t | tojson(indent=4)` (Llama 3.2), or explicitly unwrap the OpenAI
       wrapper with `{%- if tool.function is defined %}{%- set tool =
       tool.function %}{%- endif %}` before reading tool.name /
       tool.parameters (Qwen3-Coder's own chat_template.jinja does
       exactly this). Passing the OpenAI shape satisfies both, and it also
       preserves the "description" field which some templates render.

    Do NOT flatten/re-key this here: an earlier version that converted to a
    dict {func_name: schema} caused "Can only get item pairs from a mapping"
    and 'str object' has no attribute 'parameters' Jinja errors (iterating a
    dict yields its string keys), and a later flat-list variant caused the
    KeyError: 'function' above. The OpenAI shape is the one both consumers
    agree on.
    """
    return tools


def _known_tool_names(tools: object) -> set[str]:
    return set(_extract_tool_schema_map(tools).keys())


def _normalize_jsonish_text(value: str) -> str:
    text = value.strip()
    if not text:
        return text
    lowered = text.lower()
    if lowered in {"true", "false", "null"}:
        return lowered
    return text


def _coerce_scalar_value(raw_value: str, schema: dict | None = None):
    text = _normalize_jsonish_text(raw_value)
    schema_type = None
    if isinstance(schema, dict):
        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            schema_type = next(
                (t for t in schema_type if t != "null"),
                schema_type[0] if schema_type else None,
            )
    if schema_type == "boolean":
        lowered = text.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    if schema_type == "integer":
        try:
            return int(float(text))
        except Exception:
            return text
    if schema_type == "number":
        try:
            return float(text)
        except Exception:
            return text
    if schema_type in {"array", "object"}:
        try:
            return json.loads(text)
        except Exception:
            return text
    lowered = text.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if re.fullmatch(r"[-+]?\d+", text.strip()):
        try:
            return int(text.strip())
        except Exception:
            pass
    if re.fullmatch(
        r"[-+]?((\d+\.\d*)|(\d*\.\d+))(e[-+]?\d+)?", text.strip(), re.IGNORECASE
    ) or re.fullmatch(r"[-+]?\d+[eE][-+]?\d+", text.strip()):
        try:
            return float(text.strip())
        except Exception:
            pass
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except Exception:
            pass
    return raw_value.strip()


def _emit_tool_call_streaming(job_id: str, tc: dict, index: int) -> None:
    """Emit a fully-assembled tool call as two properly-indexed OpenAI
    streaming delta fragments:
      - Fragment 1: id + type + name (no arguments)
      - Fragment 2: arguments content only (no id/type/name)
    This matches the OpenAI streaming spec which clients use to reconstruct
    parallel tool calls keyed by `index`."""
    _emit({
        "type": "token",
        "job_id": job_id,
        "delta": "",
        "finish_reason": None,
        "tool_calls": [{
            "index": index,
            "id": tc["id"],
            "type": "function",
            "function": {"name": tc["function"]["name"], "arguments": ""},
        }],
    })
    _emit({
        "type": "token",
        "job_id": job_id,
        "delta": "",
        "finish_reason": None,
        "tool_calls": [{
            "index": index,
            "function": {"arguments": tc["function"]["arguments"]},
        }],
    })


def _make_tool_call(name: str, arguments: dict, job_id: str, idx: int) -> dict:
    # Deterministic ID derived from the call's content. The streaming
    # parser re-parses its buffer on every chunk (with a 100-char overlap
    # before the tool name), so a call can be re-detected many times; a
    # random UUID here would give each re-detection a NEW id, defeating the
    # emitted-call dedup and re-emitting the same call (the client then
    # concatenates the name fragments, e.g. "analyze_textanalyze_text").
    args_json = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(f"{name}:{args_json}".encode()).hexdigest()[:10]
    return {
        "id": f"call_{job_id or 'job'}_{digest}_{idx}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


class QwenXMLParser(ToolCallParser):
    """Qwen3-Coder native format:

        <tool_call>
        <function=write_file>
        <parameter=content>
        print("hi")
        </parameter>
        <parameter=absolute_path>
        hello.py
        </parameter>
        </function>
        </tool_call>

    Confirmed against a real Qwen3-Coder-30B-A3B-Instruct GGUF: with
    chat_format left as None (letting llama-cpp-python use the GGUF's own
    tokenizer.chat_template -- there is no registered chat_format="qwen"
    handler), passing a "tools" list produces this exact shape in
    message.content, but llama-cpp-python does not parse it into
    message.tool_calls itself -- that's what this parser is for.
    """

    name = "QwenXMLParser"

    _BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
    _FUNCTION_RE = re.compile(
        r"<function(?:=|\s+name=)([^>\s]+)>(.*?)</function>", re.IGNORECASE | re.DOTALL
    )
    _PARAMETER_RE = re.compile(
        r"<parameter(?:=|\s+name=)([^>\s]+)>(.*?)</parameter>",
        re.IGNORECASE | re.DOTALL,
    )

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text or "<tool_call>" not in text.lower():
            return None
        matches = list(self._BLOCK_RE.finditer(text))
        if not matches:
            return None

        schema_map = _extract_tool_schema_map(tools)
        tool_calls: list[dict] = []

        for idx, match in enumerate(matches):
            block = match.group(1).strip()
            func_match = self._FUNCTION_RE.search(block)
            if not func_match:
                # Doesn't have the <function=...> nesting this parser
                # expects -- likely a different family's format (e.g.
                # Hermes' plain-JSON-in-tag). Bail out entirely rather
                # than partially matching, so the next parser gets a
                # clean shot at it.
                return None

            tool_name = _clean_tag_value(func_match.group(1))
            body = func_match.group(2)
            params: dict = {}
            tool_schema = schema_map.get(tool_name, {})
            for p_match in self._PARAMETER_RE.finditer(body):
                param_name = _clean_tag_value(p_match.group(1))
                raw_value = p_match.group(2).strip()
                schema = {}
                if isinstance(tool_schema, dict):
                    properties = tool_schema.get("properties") or {}
                    if isinstance(properties, dict):
                        schema = properties.get(param_name) or {}
                params[param_name] = _coerce_scalar_value(raw_value, schema=schema)

            tool_calls.append(_make_tool_call(tool_name, params, job_id, idx))

        if not tool_calls:
            return None

        prefix = text[: matches[0].start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


class HermesJSONParser(ToolCallParser):
    """Hermes-style format: plain JSON directly inside a <tool_call> tag,
    no nested XML function/parameter tags:

        <tool_call>
        {"name": "write_file", "arguments": {"content": "...", "absolute_path": "hello.py"}}
        </tool_call>

    One or more such tags may appear back to back for parallel calls.
    """

    name = "HermesJSONParser"

    _BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text or "<tool_call>" not in text.lower():
            return None
        matches = list(self._BLOCK_RE.finditer(text))
        if not matches:
            return None

        tool_calls: list[dict] = []
        for idx, match in enumerate(matches):
            block = match.group(1).strip()
            try:
                payload = json.loads(block)
            except Exception:
                # Not plain JSON inside the tag -- leave this to
                # QwenXMLParser (nested tags) instead.
                return None
            name, arguments = _extract_name_and_arguments(payload)
            if not name:
                return None
            tool_calls.append(_make_tool_call(name, arguments, job_id, idx))

        if not tool_calls:
            return None
        prefix = text[: matches[0].start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


def _extract_name_and_arguments(payload: Any) -> tuple[Optional[str], dict]:
    """Pull a function name + arguments dict out of one of the several
    JSON shapes different models/templates use for a single tool call."""
    if not isinstance(payload, dict):
        return None, {}
    name = (
        payload.get("name")
        or payload.get("function")
        or payload.get("tool")
        or payload.get("tool_name")
    )
    if isinstance(name, dict):
        # Some templates nest as {"function": {"name": ..., "arguments": ...}}
        inner_name, inner_args = _extract_name_and_arguments(name)
        if inner_name:
            return inner_name, inner_args
        return None, {}
    if not name:
        return None, {}
    args = (
        payload.get("arguments")
        or payload.get("args")
        or payload.get("parameters")
        or {}
    )
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"arguments": args}
    if not isinstance(args, dict):
        args = {"value": args}
    return str(name), args


class OpenAIJSONParser(ToolCallParser):
    """Some models/prompt templates emit an already-OpenAI-shaped
    tool_calls array or a single {"type": "function", "function": {...}}
    object directly in the text, with no XML tag wrapper at all:

        [{"type": "function", "function": {"name": "...", "arguments": "{...}"}}]

    or a single object of that same inner shape. This parser looks for
    that specific shape anywhere a JSON array/object appears in the
    output; it deliberately checks for the "type": "function" /
    "function": {"name": ...} marker so it doesn't fire on arbitrary JSON
    a model might output for unrelated reasons (that's GenericJSONParser's
    much looser job, and it runs after this one).
    """

    name = "OpenAIJSONParser"

    _JSON_VALUE_RE = re.compile(r"(\[[\s\S]*\]|\{[\s\S]*\})")

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text or '"function"' not in text:
            return None
        match = self._JSON_VALUE_RE.search(text)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except Exception:
            return None

        items = payload if isinstance(payload, list) else [payload]
        tool_calls: list[dict] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                return None
            function = item.get("function")
            if not isinstance(function, dict) or not function.get("name"):
                return None
            name = str(function["name"])
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    arguments = {"arguments": arguments}
            if not isinstance(arguments, dict):
                arguments = {"value": arguments}
            tool_calls.append(_make_tool_call(name, arguments, job_id, idx))

        if not tool_calls:
            return None
        prefix = text[: match.start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


class GenericJSONParser(ToolCallParser):
    """Last-resort fallback for models with no native tool-calling
    training (e.g. Gemma) that have instead been PROMPTED to emit a JSON
    object naming a function and its arguments, with no special tag or
    OpenAI-shaped wrapper -- just something like:

        {"name": "write_file", "arguments": {"content": "...", "absolute_path": "hello.py"}}

    This is intentionally the loosest parser and the last one tried.
    To avoid false-positiving on a model that happens to output unrelated
    JSON, it requires the parsed object's "name" to match one of the tool
    names actually offered in this request (when tools were provided) --
    unmatched names are rejected rather than accepted, since accepting an
    arbitrary name here would create a tool_call the client's tool
    dispatcher was never going to be able to handle in the first place.
    """

    name = "GenericJSONParser"

    _JSON_VALUE_RE = re.compile(r"(\[[\s\S]*\]|\{[\s\S]*\})")

    def parse(self, text: str, tools: Any, job_id: str) -> Optional[ParsedToolCalls]:
        if not text:
            return None
        match = self._JSON_VALUE_RE.search(text)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except Exception:
            return None

        known_names = _known_tool_names(tools)
        items = payload if isinstance(payload, list) else [payload]
        tool_calls: list[dict] = []
        for idx, item in enumerate(items):
            name, arguments = _extract_name_and_arguments(item)
            if not name:
                return None
            if known_names and name not in known_names:
                return None
            tool_calls.append(_make_tool_call(name, arguments, job_id, idx))

        if not tool_calls:
            return None
        prefix = text[: match.start()].rstrip()
        return ParsedToolCalls(content=prefix, tool_calls=tool_calls)


# Order matters: each parser should be conservative and bail (return None)
# fast on text that isn't its shape, so trying them in sequence is safe.
# Most-specific/least-ambiguous first, GenericJSONParser last since it's
# the loosest match and most likely to false-positive on unrelated JSON.
TOOL_CALL_PARSERS: list[ToolCallParser] = [
    QwenXMLParser(),
    HermesJSONParser(),
    OpenAIJSONParser(),
    GenericJSONParser(),
]


class StreamingToolCallParser:
    """Incrementally parses tool calls from a streaming text output.

    Accumulates text chunks and attempts to extract complete tool calls
    using the registered parsers. Emits tool calls as soon as they are
    fully detected, allowing streaming responses to include tool calls.
    """

    _OPEN = "<tool_call"
    _BLOCK_RE = re.compile(r"<tool_call\b.*?</tool_call\s*>", re.IGNORECASE | re.DOTALL)

    def __init__(self, tools: Any, job_id: str):
        self.tools = tools
        self.job_id = job_id
        self.buffer = ""
        self.emitted_tool_calls: list[dict] = []
        # Stable, monotonically increasing index per emitted call. This is the
        # OpenAI streaming `index` the client uses as the accumulation key.
        # It must never be re-based per feed() call, otherwise two distinct
        # calls can both be emitted at index 0 and the client concatenates
        # their arguments into invalid JSON ("Extra data" parse errors).
        self.next_index = 0

    def _parse_call_region(self, text: str) -> Optional[ParsedToolCalls]:
        """Return the first parser result for `text`, or None."""
        if not text:
            return None
        for parser in TOOL_CALL_PARSERS:
            try:
                result = parser.parse(text, self.tools, self.job_id)
            except Exception as e:
                logger.debug("streaming parser %s raised: %s", parser.name, e)
                continue
            if result is not None and result.tool_calls:
                return result
        return None

    def _register(self, tc: dict, new_calls: list) -> None:
        # Each complete block/region is parsed exactly once (consumed or
        # cleared from the buffer), so every detected call is a genuinely new
        # one -- even two identical parallel calls must both be emitted. Assign
        # a fresh stable index and a unique id; never re-base the index, or the
        # client will concatenate distinct calls' arguments under one key.
        index = self.next_index
        self.next_index += 1
        tc = dict(tc)
        tc["id"] = f"{tc.get('id', 'call')}_i{index}"
        self.emitted_tool_calls.append(tc)
        new_calls.append((index, tc))

    @staticmethod
    def _strip_control_tags(text: str) -> str:
        if not text:
            return text
        text = re.sub(
            r"<tool_call\b.*?</tool_call\s*>", "", text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        text = re.sub(r"<tool_call\b.*$", "", text, flags=re.IGNORECASE | re.DOTALL)
        return text

    def _earliest_opener_index(self, text: str) -> Optional[int]:
        """Index of the earliest complete `<tool_call` opener, or a trailing
        partial opener (e.g. `"<tool_cal"`), whichever comes first. Returns
        None when no opener is present anywhere. Withholding the partial
        opener is what prevents tag fragments leaking into delta.content."""
        lower = text.lower()
        best: Optional[int] = None
        complete = lower.find(self._OPEN)
        if complete >= 0:
            best = complete
        for plen in range(1, len(self._OPEN)):
            if lower.endswith(self._OPEN[:plen]):
                start = len(text) - plen
                if best is None or start < best:
                    best = start
        return best

    def feed(self, chunk: str) -> tuple[str, list]:
        """Feed a text chunk and return (safe_content, [(index, call), ...]).

        Safe content excludes everything inside a (possibly still in-progress)
        <tool_call> block, so control tags never leak into delta.content.
        """
        if not chunk:
            return "", []

        self.buffer += chunk
        content_parts: list[str] = []
        new_calls: list = []

        # Consume every complete <tool_call>...</tool_call> block in order.
        while True:
            match = self._BLOCK_RE.search(self.buffer)
            if not match:
                break
            content_parts.append(self.buffer[: match.start()])
            result = self._parse_call_region(self.buffer[match.start(): match.end()])
            if result is not None:
                for tc in result.tool_calls:
                    self._register(tc, new_calls)
            self.buffer = self.buffer[match.end():]

        # No complete block remains. Withhold any opener (complete or trailing
        # partial) and everything after it so its tags are not streamed.
        cut = self._earliest_opener_index(self.buffer)
        if cut is not None:
            content_parts.append(self.buffer[:cut])
            self.buffer = self.buffer[cut:]
        else:
            # Tagless formats (OpenAIJSONParser / GenericJSONParser): a call is
            # raw JSON with no tags. Release leading prose, then try to parse
            # the JSON candidate that starts at the first brace/bracket. If it
            # doesn't parse yet it may still be arriving, so withhold it; if it
            # parses to valid JSON that isn't a tool call, release it as content.
            brace = min(
                (i for i in (self.buffer.find("{"), self.buffer.find("[")) if i >= 0),
                default=-1,
            )
            if brace < 0:
                content_parts.append(self.buffer)
                self.buffer = ""
            else:
                content_parts.append(self.buffer[:brace])
                region = self.buffer[brace:]
                result = self._parse_call_region(region)
                if result is not None:
                    content_parts.append(result.content or "")
                    for tc in result.tool_calls:
                        self._register(tc, new_calls)
                    self.buffer = ""
                else:
                    try:
                        json.loads(region)
                    except Exception:
                        # Incomplete JSON; wait for more chunks.
                        self.buffer = region
                    else:
                        content_parts.append(region)
                        self.buffer = ""

        return "".join(content_parts), new_calls

    def finalize(self) -> tuple[str, list]:
        """Return (safe_content, [(index, call), ...]) for anything left."""
        final_content = ""
        new_calls: list = []
        leftover = self.buffer
        self.buffer = ""
        if leftover:
            result = self._parse_call_region(leftover)
            if result is not None:
                final_content = self._strip_control_tags(result.content or "")
                for tc in result.tool_calls:
                    self._register(tc, new_calls)
            else:
                cut = self._earliest_opener_index(leftover)
                final_content = self._strip_control_tags(
                    leftover[:cut] if cut is not None else leftover
                )
        return final_content, new_calls


def normalize_model_output(
    text: str, tools: Any, tool_calling_requested: bool, job_id: str
) -> dict:
    """Single entrypoint that turns raw model text into the canonical
    internal response shape used everywhere downstream of this file:

        {"content": "...", "tool_calls": None,     "finish_reason": "stop"}
        {"content": "",    "tool_calls": [...],     "finish_reason": "tool_calls"}

    Tries each parser in TOOL_CALL_PARSERS in order and uses the first
    one that successfully matches. Only attempted at all when the caller
    requested tool calling for this job (tools present / tool_choice !=
    "none") -- a model rambling something that happens to look like JSON
    on a job where no tools were even offered should never be
    reinterpreted as a tool call.
    """
    if not tool_calling_requested:
        return {"content": text, "tool_calls": None, "finish_reason": "stop"}

    for parser in TOOL_CALL_PARSERS:
        try:
            result = parser.parse(text, tools, job_id)
        except Exception as e:
            logger.debug("parser %s raised while parsing job %s: %s", parser.name, job_id, e)
            continue
        if result is not None:
            names = [tc["function"]["name"] for tc in result.tool_calls]
            logger.info(
                "job %s: tool calls parsed by %s (%d call(s))",
                job_id, parser.name, len(result.tool_calls),
            )
            logger.debug("job %s: detected tool name(s): %s", job_id, names)
            return {
                "content": result.content,
                "tool_calls": result.tool_calls,
                "finish_reason": "tool_calls",
            }

    logger.info(
        "job %s: tool calling was requested but no parser matched the "
        "model's output; falling back to plain text content",
        job_id,
    )
    return {"content": text, "tool_calls": None, "finish_reason": "stop"}


# =============================================================================
# Job execution
# =============================================================================


def _coerce_content_text(content) -> str:
    """Normalize a chat content field to a plain string.

    llama-cpp-python 0.3.x can return content as a list of content parts
    (OpenAI multimodal shape: [{"type": "text", "text": "..."}, ...]) for
    models whose chat template emits structured content, or as a bare
    string for others. Downstream consumers in this file (the streaming
    parser's `self.buffer += chunk`, SSE delta forwarding, non-streaming
    result text) all expect a str, so collapse the list form to its text
    parts here.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part.get("content"), str):
                    parts.append(part["content"])
        return "".join(parts)
    return str(content)


def _message_content_from_choice(choice: dict) -> str:
    message = choice.get("message") or {}
    if isinstance(message, dict):
        content = message.get("content")
        if content is None:
            content = choice.get("text")
        return _coerce_content_text(content)
    return _coerce_content_text(choice.get("text"))


def _structured_tool_calls_from_choice(choice: dict) -> list | None:
    """Return llama-cpp-python's OWN structured tool_calls if it produced
    them, otherwise None.

    When `tool_choice` forces a specific function (a dict, not "auto"/"none"),
    llama-cpp-python's chat handler generates the call itself under a JSON
    grammar and returns it as message.tool_calls in the choice -- content is
    None and the raw generated text is the arguments blob (see
    _convert_completion_to_chat_function in llama_chat_format.py). In that
    case the text-based parser registry below has nothing to chew on, so the
    runner must prefer these structured calls directly.

    The returned objects are already OpenAI-shaped:
        [{"id": "call_...", "type": "function",
          "function": {"name": "...", "arguments": "<json string>"}}]
    """
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        return None
    tool_calls = message.get("tool_calls")
    if not tool_calls or not isinstance(tool_calls, list):
        return None
    # Normalize each call to the canonical OpenAI shape -- llama-cpp-python
    # may return dicts (non-stream) which we can pass through as-is.
    normalized = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            normalized.append(tc)
    return normalized or None


def run_embeddings_job(llm, job: dict, job_id: str) -> None:
    """Non-streaming only -- embeddings are a blocking call.
    Requires the model to have been loaded with embedding=True.
    To avoid llama.cpp batching assertion errors (GGML_ASSERT(offset == 0))
    on multi-string input arrays, we evaluate single inputs sequentially when
    len(inputs) > 1 and aggregate prompt tokens and vectors."""
    raw_inputs = job.get("input") or []
    inputs = [raw_inputs] if isinstance(raw_inputs, str) else list(raw_inputs)

    if not inputs:
        _emit({"type": "done", "job_id": job_id, "result": {"embeddings": [], "usage": {"prompt_tokens": 0, "total_tokens": 0}}})
        return

    vectors = []
    total_prompt_tokens = 0

    for inp in inputs:
        try:
            out = llm.create_embedding(input=inp)
        except Exception as e:
            raise RuntimeError(
                "embeddings_not_supported: this worker's loaded model was not "
                f"initialized with embedding=True, or does not support embeddings: {e}"
            ) from e

        data = sorted(out.get("data", []), key=lambda d: d.get("index", 0))
        for d in data:
            vectors.append(d["embedding"])

        usage = out.get("usage", {})
        total_prompt_tokens += usage.get("prompt_tokens", usage.get("total_tokens", 0))

    usage_summary = {
        "prompt_tokens": total_prompt_tokens,
        "total_tokens": total_prompt_tokens,
    }

    _emit(
        {
            "type": "done",
            "job_id": job_id,
            "result": {"embeddings": vectors, "usage": usage_summary},
        }
    )


def _is_multimodal_content(content) -> bool:
    """Check if content contains multimodal blocks (e.g. image_url, image, video)."""
    if isinstance(content, list):
        return any(
            isinstance(item, dict) and (
                item.get("type") in ("image_url", "image", "video", "input_audio", "file")
                or "image_url" in item
                or "image" in item
            )
            for item in content
        )
    return False


def _sanitize_messages_for_template(messages: list) -> list:
    """Coerce `content: None` to `content: ""` on every message before it
    reaches llama-cpp-python's Jinja renderer, while preserving multimodal
    content blocks (e.g. image_url) for vision models.
    """
    sanitized = []
    for msg in messages:
        if isinstance(msg, dict):
            content = msg.get("content")
            if content is None:
                msg = {**msg, "content": ""}
            elif isinstance(content, list):
                if not _is_multimodal_content(content):
                    # Only collapse non-multimodal (text-only) list parts
                    msg = {**msg, "content": _coerce_content_text(content)}
            elif not isinstance(content, str):
                msg = {**msg, "content": _coerce_content_text(content)}
            tool_calls = msg.get("tool_calls")
            if tool_calls and isinstance(tool_calls, list):
                msg = {**msg, "tool_calls": _sanitize_tool_calls_for_template(tool_calls)}
        sanitized.append(msg)
    return sanitized


def _sanitize_tool_calls_for_template(tool_calls: list) -> list:
    """Convert OpenAI-shaped tool_calls to the shape Qwen-family GGUF
    templates expect when re-rendering assistant tool-call history.

    Incoming entries are OpenAI-shaped: {"id": ..., "type": "function",
    "function": {"name": ..., "arguments": "<json string>"}}. The
    template unwraps `.function` itself and then iterates
    `.arguments|items`, so arguments must ALWAYS be a real dict/mapping.
    """
    sanitized = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            sanitized.append(tc)
            continue
        tc_copy = dict(tc)
        fn = tc_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            args = fn_copy.get("arguments")
            if isinstance(args, str):
                if not args.strip():
                    parsed = {}
                else:
                    try:
                        parsed = json.loads(args)
                    except Exception:
                        try:
                            decoder = json.JSONDecoder()
                            parsed, _ = decoder.raw_decode(args.strip())
                        except Exception:
                            parsed = {"raw": args}
                if isinstance(parsed, dict):
                    fn_copy["arguments"] = parsed
                elif isinstance(parsed, (list, str, int, float, bool)):
                    fn_copy["arguments"] = {"value": parsed}
                else:
                    fn_copy["arguments"] = {"raw": str(args)}
            elif not isinstance(args, dict):
                fn_copy["arguments"] = {"value": args} if args is not None else {}
            tc_copy["function"] = fn_copy
        elif "arguments" in tc_copy:
            args = tc_copy.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except Exception:
                    parsed = {"raw": args}
                tc_copy["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
            elif not isinstance(args, dict):
                tc_copy["arguments"] = {"value": args} if args is not None else {}
        sanitized.append(tc_copy)
    return sanitized


def _estimate_prompt_tokens(llm, messages: list, tools=None) -> int:
    """Conservative estimate of the rendered prompt token count, using the
    model's own tokenizer on each message's text plus a per-message template
    overhead and the tools-definition block. Deliberately overestimates a
    little so truncation based on it never actually overflows n_ctx."""
    def _msg_tokens(m: dict) -> int:
        parts = []
        n = 0
        if m.get("content"):
            content = m["content"]
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            parts.append(str(item.get("text") or ""))
                        elif item.get("type") in ("image_url", "image", "video") or "image_url" in item or "image" in item:
                            n += 2048  # conservative vision tokens estimate
                        else:
                            parts.append(str(item))
                    elif isinstance(item, str):
                        parts.append(item)
            else:
                parts.append(str(content))
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function") or {}
            if fn.get("name"):
                parts.append(fn["name"])
            if fn.get("arguments"):
                parts.append(fn["arguments"])
        for p in parts:
            try:
                n += len(llm.tokenize(p.encode("utf-8"), add_bos=False))
            except Exception:
                n += max(1, len(p) // 3)
        return n + 8  # role tags / template overhead per message

    try:
        tools_est = len(llm.tokenize(json.dumps(tools).encode("utf-8"), add_bos=False)) + 32 if tools else 0
    except Exception:
        tools_est = 256 if tools else 0
    return sum(_msg_tokens(m) for m in messages) + tools_est


def _truncate_messages_to_fit(llm, messages: list, max_prompt_tokens: int,
                              tools=None) -> tuple:
    """Drop the OLDEST messages (keeping the system prompt, the LAST user
    query, and the most recent context) so the estimated rendered prompt fits
    within max_prompt_tokens. Returns (kept_messages, dropped_count).

    Tool-call/result groups are never split at the head of the kept history:
    if the first kept message would be a 'tool' result whose assistant
    tool_call was just dropped, that tool message is dropped too. The last
    'user' message is always retained -- chat templates (Qwen's included)
    hard-error with "No user query found in messages" when one is missing."""
    if not messages:
        return messages, 0

    keep_base = 1 if messages[0].get("role") == "system" else 0
    last_user_idx = max(
        (i for i, m in enumerate(messages) if m.get("role") == "user"),
        default=None,
    )

    def cost_of(candidate: list) -> int:
        return _estimate_prompt_tokens(llm, candidate, tools)

    # Fast path: everything already fits.
    if cost_of(messages) <= max_prompt_tokens:
        return messages, 0

    # Find the LARGEST kept suffix (most context) that still fits. Iterate
    # the cut point forward so the first fit is the most context kept. Never
    # cut past the last user message, so the actual query is always present.
    best = None
    cut_limit = last_user_idx if last_user_idx is not None else len(messages) - 1
    for i in range(keep_base, cut_limit + 1):
        candidate = messages[i:] if keep_base == 0 else messages[:1] + messages[i:]
        while candidate and candidate[0].get("role") == "tool":
            candidate = candidate[1:]
        if candidate and any(m.get("role") == "user" for m in candidate) \
                and cost_of(candidate) <= max_prompt_tokens:
            best = candidate
            break

    if best is None:
        # Can't fit the recent context within the budget; keep from the last
        # user message onward (the actual query + whatever follows it) and
        # let llama-cpp-python raise its own context-window error rather
        # than silently dropping the request.
        start = last_user_idx if last_user_idx is not None else len(messages) - 1
        candidate = messages[start:] if keep_base == 0 else messages[:1] + messages[start:]
        while candidate and candidate[0].get("role") == "tool":
            candidate = candidate[1:]
        best = candidate or messages[-1:]

    dropped = len(messages) - len(best)
    return best, dropped


def _extract_conversation_id(job: dict) -> Optional[str]:
    cid = job.get("conversation_id") or job.get("session_id") or job.get("user")
    if cid and str(cid).strip():
        return str(cid).strip()

    messages = job.get("messages")
    if isinstance(messages, list):
        sys_text = ""
        user_text = ""
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            text = ""
            if isinstance(content, str):
                text = content.strip()
            elif isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(str(part.get("text", "")))
                    elif isinstance(part, str):
                        parts.append(part)
                text = "".join(parts).strip()

            if role in ("system", "developer") and not sys_text and text:
                sys_text = text
            elif role == "user" and not user_text and text:
                user_text = text

        if user_text:
            model_id = str(job.get("model") or "").strip()
            payload = f"model:{model_id}|sys:{sys_text}|user:{user_text}"
            h = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
            return f"auto_{h}"

    return None


def _extract_chat_formatter_from_closure(handler: Any) -> Optional[Any]:
    """Safely extracts the chat_formatter callable from a completion handler closure
    without executing the completion handler itself."""
    if handler is None:
        return None
    # If handler is already a formatter (e.g. Jinja2ChatFormatter instance or callable formatter)
    if hasattr(handler, "template") or hasattr(handler, "add_generation_prompt"):
        return handler
    if hasattr(handler, "__self__") and hasattr(handler.__self__, "chat_formatter"):
        return getattr(handler.__self__, "chat_formatter")
    if hasattr(handler, "chat_formatter") and callable(getattr(handler, "chat_formatter")):
        return getattr(handler, "chat_formatter")
    if not hasattr(handler, "__closure__") or not handler.__closure__:
        return None
    if not hasattr(handler, "__code__") or not hasattr(handler.__code__, "co_freevars"):
        return None
    try:
        freevars = handler.__code__.co_freevars
        for var_name in ("chat_formatter", "formatter"):
            if var_name in freevars:
                idx = freevars.index(var_name)
                cell = handler.__closure__[idx]
                val = cell.cell_contents
                if callable(val):
                    return val
    except Exception as e:
        logger.debug("[_extract_chat_formatter_from_closure] Failed: %s", e)
    return None


def _tokenize_formatted_prompt(llm: Any, res: Any) -> list[int]:
    """Tokenizes prompt result returned by a verified formatter."""
    if hasattr(res, "prompt_tokens") and res.prompt_tokens is not None:
        return [int(x) for x in list(res.prompt_tokens)]
    prompt_text = getattr(res, "prompt", None) if hasattr(res, "prompt") else (res if isinstance(res, str) else None)
    if isinstance(prompt_text, str) and prompt_text:
        added_special = bool(getattr(res, "added_special", False))
        add_bos = not added_special
        try:
            tokens = llm.tokenize(prompt_text.encode("utf-8"), add_bos=add_bos, special=True)
        except TypeError:
            tokens = llm.tokenize(prompt_text.encode("utf-8"), add_bos=add_bos)
        return [int(x) for x in list(tokens)]
    return []


def _call_chat_formatter_safely(
    formatter: Any,
    messages: list,
    fmt_kwargs: dict,
    add_generation_prompt: bool,
) -> Any:
    """Calls a llama_cpp ChatFormatter object safely, cloning it with requested
    add_generation_prompt if needed, without passing add_generation_prompt as a kwarg."""
    call_kwargs = dict(fmt_kwargs)
    call_kwargs.pop("add_generation_prompt", None)

    active_formatter = formatter
    if hasattr(formatter, "add_generation_prompt"):
        current_prompt_mode = getattr(formatter, "add_generation_prompt")
        if current_prompt_mode != add_generation_prompt:
            cls = formatter.__class__
            template = getattr(formatter, "template", None)
            eos_token = getattr(formatter, "eos_token", "") or ""
            bos_token = getattr(formatter, "bos_token", "") or ""
            stop_token_ids = getattr(formatter, "stop_token_ids", None)
            if template is not None:
                try:
                    active_formatter = cls(
                        template=template,
                        eos_token=eos_token,
                        bos_token=bos_token,
                        add_generation_prompt=add_generation_prompt,
                        stop_token_ids=stop_token_ids,
                    )
                except Exception as e:
                    logger.debug("[_call_chat_formatter_safely] Formatter clone failed: %s", e)
                    return None
            else:
                return None
        return active_formatter(messages=messages, **call_kwargs)

    # If formatter does not expose add_generation_prompt attribute (e.g. plain function/method)
    try:
        return active_formatter(messages=messages, add_generation_prompt=add_generation_prompt, **call_kwargs)
    except TypeError:
        return active_formatter(messages=messages, **call_kwargs)


def _get_prompt_tokens_for_job(
    llm,
    kind: str,
    chat_kwargs: dict | None,
    prompt_str: str | None,
    tools=None,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Obtains exact prompt tokens using the model's actual chat formatter path.

    Returns token IDs directly from the verified formatter or tokenized from its
    exact prompt string output. If no verified formatter is available, returns []
    so checkpoint restore/save is safely skipped rather than relying on an inexact
    Jinja approximation.
    """
    if kind != "chat":
        if not prompt_str:
            return []
        try:
            return [int(x) for x in list(llm.tokenize(prompt_str.encode("utf-8"), add_bos=True))]
        except Exception:
            return []

    if not chat_kwargs:
        return []

    raw_messages = chat_kwargs.get("messages", [])
    messages = _sanitize_messages_for_template(raw_messages)
    if tools is None:
        tools = chat_kwargs.get("tools")
    tool_choice = chat_kwargs.get("tool_choice")
    parallel_tool_calls = chat_kwargs.get("parallel_tool_calls")
    if enable_thinking is None:
        enable_thinking = chat_kwargs.get("enable_thinking")
    if reasoning_effort is None:
        reasoning_effort = chat_kwargs.get("reasoning_effort")

    fmt_kwargs = {}
    if tools is not None:
        fmt_kwargs["tools"] = tools
    if tool_choice is not None:
        fmt_kwargs["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        fmt_kwargs["parallel_tool_calls"] = parallel_tool_calls
    if enable_thinking is not None:
        fmt_kwargs["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        fmt_kwargs["reasoning_effort"] = reasoning_effort

    debug_mode = os.environ.get("SSM_CHECKPOINT_DEBUG", "0").strip().lower() in ("1", "true", "yes")

    # 1. Primary path: Extract chat_formatter closure from llm._chat_handlers mapping
    chat_handlers = getattr(llm, "_chat_handlers", None)
    chat_format = getattr(llm, "chat_format", None)
    handler = None
    if isinstance(chat_handlers, dict):
        if chat_format is not None and chat_format in chat_handlers:
            handler = chat_handlers[chat_format]
        elif "chat_template.default" in chat_handlers:
            handler = chat_handlers["chat_template.default"]
        elif len(chat_handlers) == 1:
            handler = next(iter(chat_handlers.values()))
    if handler is None and hasattr(llm, "chat_handler") and getattr(llm, "chat_handler") is not None:
        handler = getattr(llm, "chat_handler")
    if handler is None and chat_format:
        try:
            import llama_cpp.llama_chat_format as lcf
            if hasattr(lcf, "get_chat_completion_handler"):
                handler = lcf.get_chat_completion_handler(chat_format)
            elif hasattr(lcf, "LlamaChatCompletionHandlerRegistry"):
                handler = lcf.LlamaChatCompletionHandlerRegistry().get_chat_completion_handler_by_name(chat_format)
        except Exception:
            pass

    if handler is not None:
        formatter_fn = _extract_chat_formatter_from_closure(handler)
        if formatter_fn is not None:
            try:
                res = _call_chat_formatter_safely(
                    formatter_fn, messages, fmt_kwargs, add_generation_prompt
                )
                if res is not None:
                    toks = _tokenize_formatted_prompt(llm, res)
                    if toks:
                        if debug_mode:
                            logger.info("[ssm_checkpoint_debug] selected branch=closure_chat_formatter token_count=%d", len(toks))
                        return toks
            except Exception as e:
                logger.debug("[_get_prompt_tokens_for_job] branch=closure_chat_formatter error=%s: %s", type(e).__name__, e)
                if debug_mode:
                    logger.info("[ssm_checkpoint_debug] branch=closure_chat_formatter error=%s: %s", type(e).__name__, e)
                return []

    # 2. Direct _chat_formatter on Llama instance
    formatter = getattr(llm, "_chat_formatter", None)
    if formatter is not None and callable(formatter):
        try:
            res = _call_chat_formatter_safely(
                formatter, messages, fmt_kwargs, add_generation_prompt
            )
            if res is not None:
                toks = _tokenize_formatted_prompt(llm, res)
                if toks:
                    if debug_mode:
                        logger.info("[ssm_checkpoint_debug] selected branch=_chat_formatter token_count=%d", len(toks))
                    return toks
        except Exception as e:
            logger.debug("[_get_prompt_tokens_for_job] branch=_chat_formatter error=%s: %s", type(e).__name__, e)
            if debug_mode:
                logger.info("[ssm_checkpoint_debug] branch=_chat_formatter error=%s: %s", type(e).__name__, e)
            return []

    # 3. Model metadata embedded chat template (Jinja2)
    metadata = getattr(llm, "metadata", {}) or {}
    template_str = metadata.get("tokenizer.chat_template")
    if isinstance(template_str, str) and template_str:
        try:
            import llama_cpp.llama_chat_format as lcf
            eos_id = llm.token_eos() if hasattr(llm, "token_eos") else -1
            bos_id = llm.token_bos() if hasattr(llm, "token_bos") else -1
            model_obj = getattr(llm, "_model", None) or getattr(llm, "model", None)
            eos_str = ""
            bos_str = ""
            if model_obj and hasattr(model_obj, "token_get_text"):
                if eos_id != -1:
                    eos_str = model_obj.token_get_text(eos_id) or ""
                if bos_id != -1:
                    bos_str = model_obj.token_get_text(bos_id) or ""
            jinja_formatter = lcf.Jinja2ChatFormatter(
                template=template_str,
                eos_token=eos_str,
                bos_token=bos_str,
                add_generation_prompt=add_generation_prompt,
                stop_token_ids=[eos_id] if eos_id != -1 else None,
            )
            res = _call_chat_formatter_safely(jinja_formatter, messages, fmt_kwargs, add_generation_prompt)
            if res is not None:
                toks = _tokenize_formatted_prompt(llm, res)
                if toks:
                    if debug_mode:
                        logger.info("[ssm_checkpoint_debug] selected branch=metadata_jinja_formatter token_count=%d", len(toks))
                    return toks
        except Exception as e:
            logger.debug("[_get_prompt_tokens_for_job] branch=metadata_jinja_formatter error=%s: %s", type(e).__name__, e)
            if debug_mode:
                logger.info("[ssm_checkpoint_debug] branch=metadata_jinja_formatter error=%s: %s", type(e).__name__, e)

    # 4. Model/tokenizer apply_chat_template API
    if hasattr(llm, "apply_chat_template") and callable(getattr(llm, "apply_chat_template")):
        try:
            template_kwargs = dict(fmt_kwargs)
            template_kwargs["add_generation_prompt"] = add_generation_prompt
            prompt_text = llm.apply_chat_template(
                messages,
                tokenize=False,
                **template_kwargs
            )
            if isinstance(prompt_text, str) and prompt_text:
                try:
                    tokens = llm.tokenize(prompt_text.encode("utf-8"), add_bos=False, special=True)
                except TypeError:
                    tokens = llm.tokenize(prompt_text.encode("utf-8"), add_bos=False)
                toks = [int(x) for x in list(tokens)]
                if debug_mode:
                    logger.info("[ssm_checkpoint_debug] selected branch=apply_chat_template token_count=%d", len(toks))
                return toks
        except Exception as e:
            if debug_mode:
                logger.info("[ssm_checkpoint_debug] branch=apply_chat_template error=%s: %s", type(e).__name__, e)
            return []

    # 5. llama_chat_format module formatter getter
    try:
        import llama_cpp.llama_chat_format as lcf
        cf_getter = getattr(lcf, "get_chat_formatter", None)
        if cf_getter and callable(cf_getter):
            cf = cf_getter(chat_format)
            if cf and callable(cf):
                res = _call_chat_formatter_safely(
                    cf, messages, fmt_kwargs, add_generation_prompt
                )
                if res is not None:
                    toks = _tokenize_formatted_prompt(llm, res)
                    if toks:
                        if debug_mode:
                            logger.info("[ssm_checkpoint_debug] selected branch=llama_chat_format token_count=%d", len(toks))
                        return toks
    except Exception as e:
        if debug_mode:
            logger.info("[ssm_checkpoint_debug] branch=llama_chat_format error=%s: %s", type(e).__name__, e)
        return []

    # Strict fallback guard: exact formatter unavailable -> return []
    if debug_mode:
        logger.info("[ssm_checkpoint_debug] exact chat formatter unavailable; returning empty tokens")
    return []


def run_job(llm, job: dict, job_id: str) -> None:
    with _LLM_LOCK:
        _run_job_unlocked(llm, job, job_id)


def _run_job_unlocked(llm, job: dict, job_id: str) -> None:
    kind = job["kind"]

    if kind == "embeddings":
        run_embeddings_job(llm, job, job_id)
        return

    tools = job.get("tools")
    tool_choice = job.get("tool_choice")
    parallel_tool_calls = job.get("parallel_tool_calls")
    tool_calling_requested = bool(tools) or tool_choice not in (None, "none")

    gen_kwargs = dict(
        temperature=job.get("temperature", 0.8),
        top_p=job.get("top_p", 0.95),
        max_tokens=job.get("max_tokens"),
        stop=job.get("stop"),
        presence_penalty=job.get("presence_penalty", 0.0),
        frequency_penalty=job.get("frequency_penalty", 0.0),
    )
    if job.get("seed") is not None:
        gen_kwargs["seed"] = job["seed"]
    if job.get("reasoning_effort") is not None:
        gen_kwargs["reasoning_effort"] = job["reasoning_effort"]
    if job.get("enable_thinking") is not None:
        gen_kwargs["enable_thinking"] = job["enable_thinking"]

    if kind == "chat":
        messages = _sanitize_messages_for_template(job["messages"])

        chat_kwargs = {
            "messages": messages,
            **gen_kwargs,
        }
        enable_thinking = chat_kwargs.pop("enable_thinking", False)
        reasoning_effort = chat_kwargs.pop("reasoning_effort", None)
        if tools is not None:
            chat_kwargs["tools"] = _convert_tools_for_template(tools)
        if tool_choice is not None:
            chat_kwargs["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            chat_kwargs["parallel_tool_calls"] = parallel_tool_calls
    else:
        chat_kwargs = None

    # Check for SSM recurrent checkpoint restoration
    conv_id = _extract_conversation_id(job)
    model_id = getattr(llm, "model_path", "default_model")
    is_ssm = is_recurrent_model(llm) and (conv_id is not None)

    if is_ssm:
        prompt_tokens = _get_prompt_tokens_for_job(
            llm,
            kind,
            chat_kwargs,
            job.get("prompt"),
            tools=chat_kwargs.get("tools") if chat_kwargs else tools,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        if prompt_tokens:
            ckpt, match_pos = GLOBAL_CHECKPOINT_STORE.get_newest_compatible_checkpoint(
                conv_id, prompt_tokens, model_id
            )
            if ckpt and match_pos > 0:
                reused = apply_checkpoint_to_llm(llm, ckpt, prompt_tokens)
                logger.info(
                    "job %s: restored SSM checkpoint conv=%s pos=%d reused_tokens=%d reevaluated_tokens=%d",
                    job_id, conv_id, match_pos, reused, len(prompt_tokens) - reused
                )

    global CURRENT_MTP_DRAFT
    if CURRENT_MTP_DRAFT is not None:
        try:
            CURRENT_MTP_DRAFT.reset_for_job()
        except Exception:
            pass

    # Streaming is now enabled for tool calls as well. We use incremental parsing
    # to detect tool calls as they stream in, emitting them as soon as they're
    # complete. For models that emit tool calls in tagged formats (Qwen, Hermes),
    # we buffer until a complete tag is seen.
    stream = bool(job.get("stream", False))

    if not stream:
        if kind == "chat":
            n_prompt_tokens_hint = sum(
                len(str(m.get("content", ""))) for m in chat_kwargs.get("messages", [])
            ) // 4  # very rough char->token estimate, just for the log line below
            logger.info(
                "job %s: calling create_chat_completion (tools=%s, tool_choice=%s, "
                "~%d prompt chars/4 est. tokens, max_tokens=%s)",
                job_id, bool(tools), tool_choice, n_prompt_tokens_hint,
                gen_kwargs.get("max_tokens"),
            )
            _t0 = time.time()
            if enable_thinking is not None:
                chat_kwargs["enable_thinking"] = enable_thinking
            handler = (
                llm.chat_handler
                or llm._chat_handlers.get(llm.chat_format)
                or getattr(llm, "create_chat_completion", None)
            )
            if handler and handler != llm.create_chat_completion:
                out = handler(llama=llm, **chat_kwargs)
            else:
                out = llm.create_chat_completion(**chat_kwargs)
            logger.info(
                "job %s: create_chat_completion returned after %.1fs",
                job_id, time.time() - _t0,
            )
            choice = out["choices"][0]
            raw_text = _message_content_from_choice(choice)
            if raw_text and "</think>" in raw_text and not raw_text.lstrip().startswith("<think>"):
                raw_text = "<think>\n" + raw_text
            # When llama-cpp-python was forced (via tool_choice=<dict>) it
            # generates the call itself and returns structured message.tool_calls
            # with content=None -- prefer those directly; otherwise fall back
            # to the text-based parser registry (auto/none modes).
            structured_tc = _structured_tool_calls_from_choice(choice)
            if structured_tc:
                logger.info(
                    "job %s: llama-cpp-python returned structured tool call(s) directly "
                    "(%d call(s))", job_id, len(structured_tc),
                )
                normalized = {
                    "content": raw_text,
                    "tool_calls": structured_tc,
                    "finish_reason": "tool_calls",
                }
            else:
                normalized = normalize_model_output(
                    raw_text, tools, tool_calling_requested, job_id
                )
            result = {
                "text": normalized["content"],
                "finish_reason": normalized["finish_reason"],
                "usage": out.get("usage", {}),
            }
            if normalized["tool_calls"]:
                result["tool_calls"] = normalized["tool_calls"]
        else:
            out = llm(prompt=job["prompt"], **gen_kwargs)
            choice = out["choices"][0]
            text = choice["text"]
            finish_reason = choice.get("finish_reason", "stop")
            result = {
                "text": text,
                "finish_reason": finish_reason,
                "usage": out.get("usage", {}),
            }
        if CURRENT_MTP_DRAFT is not None:
            try:
                stats = CURRENT_MTP_DRAFT.get_stats()
                result["speculative_stats"] = stats
                logger.info(
                    "job %s: MTP speculative stats — proposed: %d, accepted: %d, rejected: %d, acceptance_rate: %.1f%%",
                    job_id, stats["proposed"], stats["accepted"], stats["rejected"], stats["acceptance_rate_percent"],
                )
            except Exception as e:
                logger.debug("Failed collecting MTP stats: %s", e)
        asst_msg = None
        if kind == "chat":
            asst_msg = {"role": "assistant", "content": normalized["content"]}
            if normalized.get("tool_calls"):
                asst_msg["tool_calls"] = normalized["tool_calls"]
        _emit({"type": "done", "job_id": job_id, "result": result})
        _maybe_save_ssm_checkpoint(llm, is_ssm, conv_id, model_id, job_id, chat_kwargs=chat_kwargs, asst_msg=asst_msg)
        return

    completion_tokens = 0
    all_tool_calls = []
    structured_streamed_tc = {}
    streamed_text_parts = []
    if kind == "chat":
        if enable_thinking is not None:
            chat_kwargs["enable_thinking"] = enable_thinking
        handler = (
            llm.chat_handler
            or llm._chat_handlers.get(llm.chat_format)
            or getattr(llm, "create_chat_completion", None)
        )
        if handler and handler != llm.create_chat_completion:
            gen = handler(llama=llm, stream=True, **chat_kwargs)
        else:
            gen = llm.create_chat_completion(stream=True, **chat_kwargs)

        # Initialize streaming tool call parser if tool calling is requested.
        # When tool_choice forces a specific function (dict value), llama-cpp-python
        # uses grammar-constrained generation and emits the call via delta.tool_calls
        # (structured path). Running the text parser in parallel risks double-emission
        # if the handler also echoes generated tokens to delta.content.
        streaming_parser = None
        _tool_choice = job.get("tool_choice")
        _forced_structured = isinstance(_tool_choice, dict)
        if tool_calling_requested and not _forced_structured:
            streaming_parser = StreamingToolCallParser(tools, job_id)

        # Accumulates llama-cpp-python's structured streamed tool_calls
        # (produced when tool_choice forces a specific function). Keyed by
        # tool index -> {id, name, arguments}; initialized before the loop
        # in run_job so the shared done-result path can merge it.
        model_template = getattr(llm, "metadata", {}).get("tokenizer.chat_template", "") or ""
        model_uses_think = "<think>" in model_template
        emitted_think_prefix = False
        last_raw_finish_reason = None
        has_emitted_finish_reason = False

        for chunk in gen:
            choice = chunk["choices"][0]
            delta = choice.get("delta", {}) or {}
            text = _coerce_content_text(delta.get("content"))
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                last_raw_finish_reason = finish_reason

            if text:
                completion_tokens += 1
                streamed_text_parts.append(text)
                if not emitted_think_prefix:
                    emitted_think_prefix = True
                    if model_uses_think and enable_thinking and not text.lstrip().startswith("<think>"):
                        _emit(
                            {
                                "type": "token",
                                "job_id": job_id,
                                "delta": "<think>\n",
                                "finish_reason": None,
                            }
                        )

            # If llama-cpp-python is streaming a FORCED tool call it emits
            # delta.tool_calls (with a JSON-grammar-constrained arguments
            # blob split across chunks) instead of delta.content. Collect
            # those fragments and emit the full call when the stream ends.
            structured_chunks = delta.get("tool_calls") or []
            for tc_chunk in structured_chunks:
                if not isinstance(tc_chunk, dict):
                    continue
                idx = tc_chunk.get("index", 0)
                function = tc_chunk.get("function") or {}
                entry = structured_streamed_tc.setdefault(idx, {
                    "id": tc_chunk.get("id"),
                    "name": function.get("name"),
                    "arguments": "",
                })
                if tc_chunk.get("id"):
                    entry["id"] = tc_chunk["id"]
                if function.get("name"):
                    entry["name"] = function["name"]
                entry["arguments"] += _coerce_content_text(function.get("arguments"))

            # If tool calling is requested, feed text to streaming parser.
            # The parser returns (safe_content, [(stable_index, call), ...]);
            # safe_content has tool-call control tags stripped so they never
            # leak into delta.content, and the index is stable per call so
            # clients accumulate arguments under distinct keys.
            if streaming_parser is not None and text:
                safe_content, new_tool_calls = streaming_parser.feed(text)
                for tc_idx, tc in new_tool_calls:
                    _emit_tool_call_streaming(job_id, tc, tc_idx)
                if safe_content:
                    _emit(
                        {
                            "type": "token",
                            "job_id": job_id,
                            "delta": safe_content,
                            "finish_reason": None,
                        }
                    )
            else:
                if text or finish_reason:
                    if finish_reason:
                        has_emitted_finish_reason = True
                    _emit(
                        {
                            "type": "token",
                            "job_id": job_id,
                            "delta": text,
                            "finish_reason": finish_reason,
                        }
                    )

        # Emit any fully-collected structured (forced) tool calls as token
        # events before finalizing, so the SSE stream carries them.
        if structured_streamed_tc:
            for idx in sorted(structured_streamed_tc.keys()):
                entry = structured_streamed_tc[idx]
                tc = {
                    "id": entry.get("id") or f"call_{job_id}_{idx}",
                    "type": "function",
                    "function": {
                        "name": entry.get("name") or "unknown",
                        "arguments": entry["arguments"],
                    },
                }
                _emit_tool_call_streaming(job_id, tc, idx)

        # Finalize tool calls at end of stream
        all_tool_calls = []
        if streaming_parser is not None:
            final_content, new_final_calls = streaming_parser.finalize()
            for tc_idx, tc in new_final_calls:
                _emit_tool_call_streaming(job_id, tc, tc_idx)
            all_tool_calls = list(streaming_parser.emitted_tool_calls)

            # Emit clean terminating token choice for the streaming parser
            final_finish_reason = "tool_calls" if all_tool_calls else (last_raw_finish_reason or "stop")
            _emit(
                {
                    "type": "token",
                    "job_id": job_id,
                    "delta": "",
                    "finish_reason": final_finish_reason,
                }
            )
            has_emitted_finish_reason = True
        elif not has_emitted_finish_reason:
            _emit(
                {
                    "type": "token",
                    "job_id": job_id,
                    "delta": "",
                    "finish_reason": last_raw_finish_reason or "stop",
                }
            )
            has_emitted_finish_reason = True
    else:
        has_emitted_finish_reason = False
        last_raw_finish_reason = None
        gen = llm(prompt=job["prompt"], stream=True, **gen_kwargs)
        for chunk in gen:
            choice = chunk["choices"][0]
            text = choice.get("text", "") or ""
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                last_raw_finish_reason = finish_reason
                has_emitted_finish_reason = True
            if text:
                completion_tokens += 1
            if text or finish_reason:
                _emit(
                    {
                        "type": "token",
                        "job_id": job_id,
                        "delta": text,
                        "finish_reason": finish_reason,
                    }
                )
        if not has_emitted_finish_reason:
            _emit(
                {
                    "type": "token",
                    "job_id": job_id,
                    "delta": "",
                    "finish_reason": last_raw_finish_reason or "stop",
                }
            )
            has_emitted_finish_reason = True

    logger.debug(
        "job %s finished streaming, completion_tokens=%d", job_id, completion_tokens
    )

    # Merge in any fully-collected structured (forced) tool calls so the
    # done result mirrors the non-streaming path. Dedup against calls already
    # in all_tool_calls (from the text-parser path) by function name+arguments
    # identity to prevent the same call appearing twice when both paths fired.
    if structured_streamed_tc:
        existing_signatures = {
            (tc["function"]["name"], tc["function"]["arguments"])
            for tc in all_tool_calls
            if isinstance(tc.get("function"), dict)
        }
        for idx in sorted(structured_streamed_tc.keys()):
            entry = structured_streamed_tc[idx]
            tc = {
                "id": entry.get("id") or f"call_{job_id}_{idx}",
                "type": "function",
                "function": {
                    "name": entry.get("name") or "unknown",
                    "arguments": entry["arguments"],
                },
            }
            sig = (tc["function"]["name"], tc["function"]["arguments"])
            if sig not in existing_signatures:
                all_tool_calls.append(tc)
                existing_signatures.add(sig)

    done_result = {"usage": {"completion_tokens": completion_tokens}}
    if CURRENT_MTP_DRAFT is not None:
        try:
            stats = CURRENT_MTP_DRAFT.get_stats()
            done_result["speculative_stats"] = stats
            logger.info(
                "job %s: MTP speculative stats — proposed: %d, accepted: %d, rejected: %d, acceptance_rate: %.1f%%",
                job_id, stats["proposed"], stats["accepted"], stats["rejected"], stats["acceptance_rate_percent"],
            )
        except Exception as e:
            logger.debug("Failed collecting MTP stats: %s", e)
    if all_tool_calls:
        done_result["tool_calls"] = all_tool_calls
        done_result["finish_reason"] = "tool_calls"

    asst_msg = None
    if kind == "chat":
        asst_content = "".join(streamed_text_parts)
        if all_tool_calls:
            if streaming_parser is not None and "final_content" in locals():
                asst_content = final_content
            asst_msg = {"role": "assistant", "content": asst_content, "tool_calls": all_tool_calls}
        else:
            asst_msg = {"role": "assistant", "content": asst_content}

    _emit(
        {
            "type": "done",
            "job_id": job_id,
            "result": done_result,
        }
    )
    _maybe_save_ssm_checkpoint(llm, is_ssm, conv_id, model_id, job_id, chat_kwargs=chat_kwargs, asst_msg=asst_msg)


def _maybe_save_ssm_checkpoint(
    llm,
    is_ssm: bool,
    conv_id: str,
    model_id: str,
    job_id: str,
    chat_kwargs: Optional[dict] = None,
    asst_msg: Optional[dict] = None,
) -> None:
    if not is_ssm or not hasattr(llm, "n_tokens") or llm.n_tokens <= 0:
        return
    try:
        evaluated_tokens = [int(x) for x in list(llm._input_ids[:llm.n_tokens])] if hasattr(llm, "_input_ids") else []
        if not evaluated_tokens:
            logger.info("job %s: no evaluated tokens in context; skipping checkpoint save", job_id)
            return

        debug_mode = os.environ.get("SSM_CHECKPOINT_DEBUG", "0").strip().lower() in ("1", "true", "yes")

        checkpoint_tokens = evaluated_tokens
        save_pos = len(evaluated_tokens)

        if chat_kwargs is not None:
            if not asst_msg or not chat_kwargs.get("messages"):
                logger.info("job %s: missing assistant message for chat history; skipping checkpoint save", job_id)
                return

            sanitized_asst = _sanitize_messages_for_template([asst_msg])[0]
            post_chat_kwargs = dict(chat_kwargs)
            post_chat_kwargs["messages"] = list(chat_kwargs["messages"]) + [sanitized_asst]
            canonical_tokens = _get_prompt_tokens_for_job(
                llm, "chat", post_chat_kwargs, None, add_generation_prompt=False
            )
            if not canonical_tokens:
                logger.info("job %s: skipping checkpoint save: exact continuation formatter unavailable", job_id)
                return

            # Compute longest common prefix between evaluated tokens and canonical continuation tokens
            lcp = 0
            for a, b in zip(evaluated_tokens, canonical_tokens):
                if a == b:
                    lcp += 1
                else:
                    break

            if debug_mode:
                logger.info(
                    "[ssm_checkpoint_debug] job=%s evaluated_len=%d canonical_len=%d lcp=%d",
                    job_id, len(evaluated_tokens), len(canonical_tokens), lcp
                )

            # Save ONLY if evaluated tokens are an exact prefix of canonical continuation tokens
            if lcp != len(evaluated_tokens) or len(evaluated_tokens) > len(canonical_tokens):
                logger.info(
                    "job %s: evaluated tokens (%d) do not align with canonical continuation prefix (%d, lcp=%d); skipping checkpoint save",
                    job_id, len(evaluated_tokens), len(canonical_tokens), lcp
                )
                return

            save_pos = len(evaluated_tokens)
            checkpoint_tokens = canonical_tokens[:save_pos]

        model_is_hybrid = False
        if getattr(llm, "_is_hybrid", None) is not None:
            model_is_hybrid = bool(llm._is_hybrid)
        else:
            try:
                import llama_cpp.llama_cpp as lc
                model_ptr = getattr(getattr(llm, "_model", None), "model", None) or getattr(llm, "model", None)
                if model_ptr and hasattr(lc, "llama_model_is_hybrid"):
                    model_is_hybrid = bool(lc.llama_model_is_hybrid(model_ptr))
            except Exception:
                pass

        state_bytes = None
        state_kind = "recurrent_partial"
        if model_is_hybrid:
            # Attempt to extract full sequence state for restart-restorable hybrid checkpoint
            state_bytes = get_recurrent_state_bytes(llm, full_sequence=True)
            if state_bytes:
                state_kind = "sequence_full"
            else:
                logger.info("job %s: full sequence state not available for hybrid model; extracting partial recurrent state", job_id)
                state_bytes = get_recurrent_state_bytes(llm, full_sequence=False)
                state_kind = "recurrent_partial"
        else:
            state_bytes = get_recurrent_state_bytes(llm, full_sequence=False)
            state_kind = "recurrent_partial"

        if state_bytes:
            ckpt = GLOBAL_CHECKPOINT_STORE.save_checkpoint(
                conv_id, save_pos, checkpoint_tokens, model_id, state_bytes, state_kind=state_kind
            )
            logger.info(
                "job %s: saved turn-boundary SSM checkpoint conv=%s pos=%d size_bytes=%d kind=%s",
                job_id, conv_id, ckpt.pos, ckpt.size_bytes, ckpt.state_kind
            )
    except Exception as e:
        logger.warning("job %s: failed to save SSM checkpoint: %s", job_id, e)


def _validate_chat_format(chat_format) -> None:
    """Fail loudly, at load time, if chat_format names a handler that
    llama-cpp-python doesn't actually have registered -- rather than
    letting Llama(...) raise an opaque
    LlamaChatCompletionHandlerNotFoundException deep in a subprocess, or
    (worse) silently mis-templating if some future llama-cpp-python
    version ever treats an unknown name as a no-op instead of raising.

    chat_format=None is always valid: it means "let llama-cpp-python use
    the GGUF's own tokenizer.chat_template", which is the default and
    correct choice for most modern instruct-tuned GGUFs (including
    Qwen3-Coder).
    """
    if chat_format is None:
        return
    try:
        from llama_cpp.llama_chat_format import LlamaChatCompletionHandlerRegistry
    except Exception:
        # Older/newer llama-cpp-python versions may not expose this
        # registry at this import path -- don't block startup over a
        # best-effort sanity check.
        return
    try:
        LlamaChatCompletionHandlerRegistry().get_chat_completion_handler_by_name(chat_format)
    except Exception as e:
        raise RuntimeError(
            f"chat_format={chat_format!r} is not a registered llama-cpp-python "
            f"chat format. Leave chat_format unset (None) to use the GGUF's "
            f"own tokenizer.chat_template instead, which is almost always "
            f"the correct choice. Original error: {e}"
        ) from e


_LLAMA_NATIVE_LOG_LEVEL = os.environ.get(
    "LLAMA_NATIVE_LOG_LEVEL", "quiet"
).strip().lower()

# llama.cpp native log levels (ggml_log_level enum):
#   0=NONE, 1=INFO, 2=WARN, 3=ERROR, 4=DEBUG, 5=CONT(continue previous line)
# A filter threshold means "show only messages at this level or more severe
# (numerically HIGHER)". "quiet" suppresses everything.
_LLAMA_NATIVE_LOG_FILTERS = {
    "quiet": None,        # suppress all native llama.cpp output
    "error": {3},
    "warn": {2, 3},
    "info": {1, 2, 3},
    "debug": None,        # pass everything through unchanged
}


# MUST keep a reference to the installed ctypes callback alive for the whole
# process. ctypes does not hold a ref itself: if the CFUNCTYPE object gets
# garbage-collected, llama.cpp's llama_log_set() keeps calling a dangling
# function pointer -> SIGSEGV on the next native log line (e.g. during model
# load). Module-level storage prevents that.
_LLAMA_LOG_CALLBACK_KEEPALIVE = None


def _install_llama_native_log_filter() -> None:
    """Install a llama.cpp native-log callback that drops the noisy CUDA
    graph warmup / ggml chatter llama.cpp prints to stderr (bypassing the
    Llama(verbose=...) flag entirely). Controlled by the
    LLAMA_NATIVE_LOG_LEVEL env var: "quiet" (default) silences everything,
    "error"/"warn"/"info" allow progressively more through, and "debug"
    passes everything through unchanged."""
    global _LLAMA_LOG_CALLBACK_KEEPALIVE
    allowed_levels = _LLAMA_NATIVE_LOG_FILTERS.get(_LLAMA_NATIVE_LOG_LEVEL)
    try:
        from llama_cpp import llama_cpp as lc

        @lc.llama_log_callback
        def _filter(level_code, text, user_data):
            if allowed_levels is None:
                if _LLAMA_NATIVE_LOG_LEVEL == "debug":
                    sys.stderr.write(text.decode("utf-8", "replace"))
                    sys.stderr.flush()
            elif level_code in allowed_levels:
                sys.stderr.write(text.decode("utf-8", "replace"))
                sys.stderr.flush()
            return 0

        _LLAMA_LOG_CALLBACK_KEEPALIVE = _filter
        lc.llama_log_set(_filter, None)
        logger.info(
            "llama native log filter installed (LLAMA_NATIVE_LOG_LEVEL=%s)",
            _LLAMA_NATIVE_LOG_LEVEL,
        )
    except Exception as e:  # pragma: no cover - defensive; never crash on logging
        logger.warning("could not install llama native log filter: %s", e)


def create_vision_chat_handler(
    clip_model_path: str,
    model_path: Optional[str] = None,
    chat_format: Optional[str] = None,
    verbose: bool = False,
    enable_mtp_config: Optional[bool] = None,
):
    """Instantiate the appropriate multimodal vision chat handler for llama-cpp-python.

    Validates that:
    1. clip_model_path exists on disk.
    2. Model is not combining MTP speculative decoding with mmproj.
    3. Selects the best matching handler from llama_chat_format:
       - MTMDChatHandler (unified MTMD handler in modern llama.cpp / llama-cpp-python 0.3.x)
       - Qwen25VLChatHandler (for Qwen2-VL, Qwen2.5-VL, Qwen3.5)
       - Llava15ChatHandler / Llava16ChatHandler (for LLaVA family)
       - MiniCPMv26ChatHandler (for MiniCPM-V)
       - MoondreamChatHandler (for Moondream)
       - NanoLlavaChatHandler (for NanoLlava)
       - Gemma4ChatHandler (for Gemma vision)
    """
    if not clip_model_path or not os.path.exists(clip_model_path):
        raise FileNotFoundError(f"Multimodal projector file not found on disk: {clip_model_path}")

    # If enable_mtp_config is not explicitly provided, resolve from environment
    if enable_mtp_config is None:
        try:
            from model_capabilities import resolve_enable_mtp_from_env
            enable_mtp_config = resolve_enable_mtp_from_env()
        except ImportError:
            pass

    # If MTP is explicitly disabled (e.g. for vision deployment), allow vision to proceed
    if enable_mtp_config is False:
        pass
    elif (
        os.environ.get("SPEC_TYPE", "").lower() in ("mtp", "draft-mtp")
        or os.environ.get("ENABLE_MTP", "").lower() in ("1", "true", "yes")
        or enable_mtp_config is True
    ):
        raise RuntimeError(
            "llama.cpp multimodal vision (--mmproj) is currently incompatible with MTP speculative decoding. "
            "Please disable MTP to run vision models with an mmproj projector."
        )
    elif model_path and os.path.exists(model_path):
        try:
            from model_capabilities import (
                detect_model_capabilities,
                validate_deployment_compatibility,
            )
            caps = detect_model_capabilities(model_path)
            validate_deployment_compatibility(
                capabilities=caps,
                clip_model_path=clip_model_path,
                enable_mtp_config=enable_mtp_config,
            )
        except (ImportError, RuntimeError, ValueError) as e:
            if isinstance(e, (RuntimeError, ValueError)):
                raise

    try:
        from llama_cpp import llama_chat_format
    except ImportError as e:
        raise RuntimeError(f"Cannot import llama_cpp.llama_chat_format to initialize vision support: {e}")

    # Determine candidate handler classes based on model name / chat_format / available handlers
    model_name_lower = os.path.basename(model_path or "").lower()
    format_lower = (chat_format or "").lower()

    # Prioritized handler selection
    selected_cls = None

    # MTMDChatHandler is the modern, unified native MTMD handler in llama-cpp-python (0.3.x+)
    # It delegates multimodal prompt templating to the GGUF's embedded tokenizer chat template
    # and handles Qwen3.5, Qwen3.8, Qwen2.5-VL, LLaVA, etc. natively via mtmd_cpp without hardcoded template bugs.
    if hasattr(llama_chat_format, "MTMDChatHandler"):
        selected_cls = getattr(llama_chat_format, "MTMDChatHandler")
    elif "qwen" in model_name_lower or "qwen" in format_lower:
        if hasattr(llama_chat_format, "Qwen25VLChatHandler"):
            selected_cls = getattr(llama_chat_format, "Qwen25VLChatHandler")
    elif "llava-1.6" in model_name_lower or "llava-1.6" in format_lower or "llava16" in format_lower:
        if hasattr(llama_chat_format, "Llava16ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Llava16ChatHandler")
    elif "llava" in model_name_lower or "llava" in format_lower:
        if hasattr(llama_chat_format, "Llava15ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Llava15ChatHandler")
    elif "minicpm" in model_name_lower or "minicpm" in format_lower:
        if hasattr(llama_chat_format, "MiniCPMv26ChatHandler"):
            selected_cls = getattr(llama_chat_format, "MiniCPMv26ChatHandler")
    elif "moondream" in model_name_lower or "moondream" in format_lower:
        if hasattr(llama_chat_format, "MoondreamChatHandler"):
            selected_cls = getattr(llama_chat_format, "MoondreamChatHandler")
    elif "nanollava" in model_name_lower or "nanollava" in format_lower:
        if hasattr(llama_chat_format, "NanoLlavaChatHandler"):
            selected_cls = getattr(llama_chat_format, "NanoLlavaChatHandler")
    elif "gemma" in model_name_lower or "gemma" in format_lower:
        if hasattr(llama_chat_format, "Gemma4ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Gemma4ChatHandler")

    # If no family-specific match, fall back to Llava15ChatHandler
    if selected_cls is None:
        if hasattr(llama_chat_format, "Llava15ChatHandler"):
            selected_cls = getattr(llama_chat_format, "Llava15ChatHandler")

    if selected_cls is None:
        raise RuntimeError("No suitable multimodal vision chat handler found in llama-cpp-python.")

    cls_name = getattr(selected_cls, "__name__", str(selected_cls))
    logger.info("Initializing vision chat handler %s with projector %s", cls_name, clip_model_path)
    try:
        import inspect
        sig = inspect.signature(selected_cls.__init__)
        init_kwargs = {"clip_model_path": clip_model_path}
        if "verbose" in sig.parameters:
            init_kwargs["verbose"] = verbose
        return selected_cls(**init_kwargs)
    except Exception as e:
        logger.error("Failed to initialize vision chat handler %s: %s", cls_name, e)
        raise RuntimeError(f"Vision projector initialization failed with {cls_name}: {e}")


def main() -> None:
    load_req = _read_line()
    if not load_req or load_req.get("type") != "load":
        _emit(
            {
                "type": "load_error",
                "error": "expected a 'load' message as the first line",
            }
        )
        return

    model_path = load_req["model_path"]
    n_ctx = load_req["n_ctx"]
    n_batch = load_req.get("n_batch", 512)
    n_threads = load_req.get("n_threads") or (os.cpu_count() or 4)
    n_gpu_layers = load_req.get("n_gpu_layers", -1)
    tensor_split = load_req.get("tensor_split")
    split_mode = load_req.get("split_mode")
    flash_attn = bool(load_req.get("flash_attn", True))
    force_cublas = bool(load_req.get("force_cublas", True))
    offload_kqv = bool(load_req.get("offload_kqv", True))
    use_mmap = bool(load_req.get("use_mmap", True))
    if force_cublas:
        os.environ["GGML_CUDA_FORCE_CUBLAS"] = "1"
    else:
        os.environ["GGML_CUDA_FORCE_CUBLAS"] = "0"
    # Must be set at load time -- llama.cpp builds a different compute
    # graph/pooling head for embedding output. A model loaded with
    # embedding=False can still run chat/completion jobs fine, but any
    # "embeddings" job against it will fail with a clear error from
    # run_embeddings_job() above rather than silently misbehaving.
    embedding = bool(load_req.get("embedding", False))
    # TurboQuant KV cache quantization: when set, passes type_k / type_v
    # directly to llama-cpp-python's Llama() constructor so the KV cache
    # uses a quantised format (e.g. "q4_0", "q8_0") instead of default FP16.
    cache_type_k = load_req.get("cache_type_k")  # None = FP16 default
    cache_type_v = load_req.get("cache_type_v")  # None = FP16 default
    # Which chat template llama-cpp-python uses to render messages (and,
    # for some formats, tool definitions) into the model's expected
    # prompt shape. Default is None, NOT a model-family shorthand like
    # "qwen" -- llama-cpp-python's chat_format is looked up in a fixed
    # registry of pre-registered handlers (chatml, llama-2, gemma,
    # functionary-v1/v2, chatml-function-calling, llava-1-5, ...);
    # "qwen" was never one of them, and passing it raises
    # LlamaChatCompletionHandlerNotFoundException at load time. Leaving
    # this None lets llama-cpp-python fall through to the GGUF's own
    # embedded tokenizer.chat_template, which is what actually encodes
    # Qwen3-Coder's real tool-calling prompt format. _validate_chat_format()
    # below fails loudly instead of silently mis-templating if an
    # invalid name is ever passed in again.
    chat_format = load_req.get("chat_format")
    try:
        _validate_chat_format(chat_format)
    except Exception as e:
        _emit({"type": "load_error", "error": str(e)})
        return

    clip_model_path = load_req.get("clip_model_path")

    # Capability detection & MTP compatibility validation
    mtp_enabled = False
    mtp_mech = "standard"
    enable_mtp_env = None
    try:
        from model_capabilities import (
            detect_model_capabilities,
            validate_deployment_compatibility,
            resolve_enable_mtp_from_env,
            patch_llama_for_mtp_if_needed,
        )
        caps = detect_model_capabilities(model_path) if os.path.exists(model_path) else None
        enable_mtp_env = resolve_enable_mtp_from_env()
        req_mtp = load_req.get("enable_mtp") if "enable_mtp" in load_req else load_req.get("mtp_enabled")
        if req_mtp is not None:
            enable_mtp_env = bool(req_mtp)

        if caps is not None:
            mtp_enabled, mtp_mech = validate_deployment_compatibility(
                capabilities=caps,
                clip_model_path=clip_model_path,
                enable_mtp_config=enable_mtp_env,
            )
            logger.info(
                "Model capabilities: MTP detected=%s (layers=%d), vision=%s, recurrent=%s",
                caps.supports_mtp, caps.n_mtp_layers, caps.supports_vision, caps.is_recurrent,
            )
            logger.info(
                "Deployment configuration: MTP enabled=%s, mechanism=%s, clip_projector=%s",
                mtp_enabled, mtp_mech, bool(clip_model_path),
            )
            if mtp_enabled:
                patch_llama_for_mtp_if_needed(load_mtp=True, n_rs_seq=8)
    except Exception as e:
        logger.error("Capability validation failed: %s", e)
        _emit({"type": "load_error", "error": str(e)})
        return

    chat_handler = None
    if clip_model_path:
        try:
            chat_handler = create_vision_chat_handler(
                clip_model_path=clip_model_path,
                model_path=model_path,
                chat_format=chat_format,
                verbose=False,
                enable_mtp_config=enable_mtp_env,
            )
        except Exception as e:
            _emit({"type": "load_error", "error": f"Failed to initialize multimodal vision projector: {e}"})
            return

    try:
        from llama_cpp import Llama
        try:
            from model_capabilities import patch_llama_eval_and_scores_safe
            patch_llama_eval_and_scores_safe()
        except Exception as e:
            logger.debug("Could not patch safe eval/scores: %s", e)
    except Exception as e:
        _emit({"type": "load_error", "error": f"could not import llama_cpp: {e}"})
        return

    _install_llama_native_log_filter()

    # The n_ctx we're handed here was validated once by the parent's
    # startup probe, but that validation can go stale by the time this
    # (freshly spawned, separate) process actually tries to allocate its
    # own llama_context: VRAM fragments, other Kaggle processes claim
    # memory, or the compute-buffer allocation is simply right on the
    # edge (see "sched_reserve: compute buffer allocation failed,
    # retrying without pipeline parallelism" in worker logs -- that retry
    # already tells you the probe barely fit). Rather than treating a
    # single failed attempt at the parent's cached n_ctx as fatal, retry
    # a few times with a smaller n_ctx, same as the parent's own
    # load_startup_model() OOM-shrink loop.
    min_ctx = load_req.get("min_ctx", 256)
    shrink_factor = load_req.get("oom_shrink_factor", 0.75)
    max_retries = load_req.get("max_load_retries", 3)

    attempts = 0
    last_error = None
    llm = None
    cur_ctx = n_ctx
    while True:
        attempts += 1
        try:
            kwargs = dict(
                model_path=model_path,
                n_ctx=cur_ctx,
                n_batch=n_batch,
                n_threads=n_threads,
                n_gpu_layers=n_gpu_layers,
                flash_attn=flash_attn,
                offload_kqv=offload_kqv,
                use_mmap=use_mmap,
                embedding=embedding,
                chat_format=chat_format,
                # verbose=True makes llama-cpp-python print its KV-cache
                # prefix-match decisions ("Llama.generate: N prefix-match hit,
                # remaining M prompt tokens to eval" / "full prompt already
                # cached, skipping reset"). That is the single most useful
                # signal for diagnosing prefix-cache misses. The noisy native
                # ggml/CUDA chatter (which verbose=True would normally also
                # enable) is independently silenced by the llama_log_set filter
                # installed in _install_llama_native_log_filter(), so turning
                # this on is safe. Set LLAMA_CPP_VERBOSE=0 to disable.
                verbose=os.environ.get("LLAMA_CPP_VERBOSE", "1").strip().lower()
                not in ("0", "false", "no"),
            )
            # TurboQuant KV cache quantization: inject type_k / type_v into
            # the Llama() kwargs only when explicitly configured (non-None),
            # so the default FP16 KV cache is preserved when TurboQuant is
            # disabled.
            if cache_type_k is not None:
                kwargs["type_k"] = cache_type_k
            if cache_type_v is not None:
                kwargs["type_v"] = cache_type_v
            if chat_handler is not None:
                kwargs["chat_handler"] = chat_handler
            # When MTP speculative decoding is enabled, passing a bootstrap draft model
            # triggers llama-cpp-python's speculative decode init path (setting _logits_all=True
            # on the context) while keeping explicit logits_all=False in kwargs. This keeps
            # Python score allocation at zero or bounded by (n_batch, n_vocab), rather than (n_ctx, n_vocab),
            # preventing host-RAM OOM / SIGKILL on large context windows.
            if mtp_enabled:
                try:
                    from model_capabilities import create_bootstrap_draft_model
                    kwargs["draft_model"] = create_bootstrap_draft_model()
                except Exception as e:
                    logger.warning("Could not create bootstrap draft model: %s", e)
            logger.debug(
                "Loading llama.cpp with config:\n%s",
                json.dumps(
                    {
                        "model_path": model_path,
                        "clip_model_path": clip_model_path,
                        "n_ctx": cur_ctx,
                        "n_batch": n_batch,
                        "n_threads": n_threads,
                        "n_gpu_layers": n_gpu_layers,
                        "tensor_split": tensor_split,
                        "split_mode": split_mode,
                        "flash_attn": flash_attn,
                        "force_cublas": force_cublas,
                        "offload_kqv": offload_kqv,
                        "use_mmap": use_mmap,
                        "embedding": embedding,
                        "chat_format": chat_format,
                        "cache_type_k": cache_type_k,
                        "cache_type_v": cache_type_v,
                        "has_chat_handler": chat_handler is not None,
                        "verbose": True,
                    },
                    indent=2,
                ),
            )

            if tensor_split:
                llm = Llama(split_mode=split_mode or 1, tensor_split=tensor_split, **kwargs)
            else:
                llm = Llama(**kwargs)

            global CURRENT_MTP_DRAFT
            CURRENT_MTP_DRAFT = None
            if mtp_enabled:
                try:
                    from model_capabilities import attach_mtp_draft_model
                    CURRENT_MTP_DRAFT = attach_mtp_draft_model(llm)
                    if CURRENT_MTP_DRAFT:
                        logger.info("Runtime: MTP speculative decoding successfully attached (mechanism=%s)", mtp_mech)
                    else:
                        logger.warning("Runtime: MTP draft model attachment failed; falling back to standard autoregressive generation")
                except Exception as e:
                    logger.warning("Could not attach MTP draft model: %s", e)
            # Llama(verbose=True) installs its own llama_log_set callback that
            # forwards ALL native llama.cpp output (CUDA graph warmup spam
            # included) into Python logging. Re-apply our level filter AFTER
            # construction so the quiet default actually wins.
            _install_llama_native_log_filter()
            break
        except Exception as e:
            last_error = f"{e}\n{traceback.format_exc()}"
            if attempts >= max_retries + 1 or cur_ctx <= min_ctx:
                _emit(
                    {
                        "type": "load_error",
                        "error": f"model load failed in runner after {attempts} attempt(s) "
                        f"(last n_ctx={cur_ctx}): {last_error}",
                    }
                )
                return
            new_ctx = max(min_ctx, int(cur_ctx * shrink_factor))
            logger.warning(
                "load failed at n_ctx=%d (attempt %d/%d); retrying at n_ctx=%d",
                cur_ctx, attempts, max_retries + 1, new_ctx,
            )
            cur_ctx = new_ctx

    mtp_attached = CURRENT_MTP_DRAFT is not None
    loaded_msg = {"type": "loaded", "mtp_attached": mtp_attached}
    if cur_ctx != n_ctx:
        loaded_msg["n_ctx"] = cur_ctx
    _emit(loaded_msg)

    # Main job loop: block waiting for the next job, run it, emit results,
    # repeat. Exits cleanly on EOF (parent closed stdin, e.g. during a
    # graceful shutdown) or gets torn down instantly by SIGTERM/SIGKILL at
    # any point (including mid-job) when the parent needs to cancel.
    while True:
        req = _read_line()
        if not req:
            return  # EOF: parent closed the pipe, nothing more to do
        if req.get("type") != "job":
            continue
        job_id = req.get("job_id", "")
        job = req.get("job", {})
        logger.info(
            "job %s: received by runner subprocess (kind=%s, stream=%s, tools=%s, reasoning_effort=%s, enable_thinking=%s, max_tokens=%s, temp=%s, top_p=%s)",
            job_id,
            job.get("kind"),
            job.get("stream"),
            bool(job.get("tools")),
            job.get("reasoning_effort", "unspecified"),
            job.get("enable_thinking", "default"),
            job.get("max_tokens", "unlimited"),
            job.get("temperature", 0.8),
            job.get("top_p", 0.95),
        )
        try:
            run_job(llm, job, job_id)
        except Exception as e:
            logger.error(
                "job %s failed: %s\n%s",
                job_id, e, traceback.format_exc(),
            )
            _emit(
                {
                    "type": "error",
                    "job_id": job_id,
                    "error": _normalize_runner_error(e),
                }
            )


def _is_cuda_oom_error(e: BaseException) -> bool:
    """True for llama.cpp CUDA OOM failures (recognized by their message
    shape; same heuristic the worker uses). Kept local because this
    subprocess must not depend on the parent's module."""
    msg = str(e).lower()
    return "out of memory" in msg or ("cuda" in msg and "memory" in msg)


def _normalize_runner_error(e: BaseException) -> str:
    """Turn an exception raised by run_job() into a clean, single-line error
    message for the worker/proxy.

    The previous behavior emitted the raw exception + full traceback for
    every failure. That was fine for genuine crashes (the worker logs it
    anyway), but it leaked ugly, huge stack traces all the way out to
    clients for errors that are really the *request's* fault -- most
    notably when a prompt exceeds the loaded context window, which
    llama-cpp-python reports as:

        ValueError: Requested tokens (30886) exceed context window of 4864

    The proxy classifies worker errors it can recognize by prefix; the
    streaming path already special-cases a "context_length_exceeded:"
    prefix, and the proxy's HTTP handler maps unknown errors to 502. Keep
    that contract here: detect the context-window condition by its
    distinctive message shape and emit the recognized prefix, drop the
    traceback for all other well-known one-line errors, and only include a
    traceback when the message itself carries no useful detail.
    """
    message = f"{e}"
    # llama-cpp-python's exact wording, e.g. "Requested tokens (30886)
    # exceed context window of 4864".
    if "exceed context window" in message or "context_length_exceeded" in message:
        requested = ""
        m = re.search(r"Requested tokens \((\d+)\)", message)
        if m:
            requested = f" requested={m.group(1)} tokens"
        window = ""
        m = re.search(r"context window of (\d+)", message)
        if m:
            window = f" context_window={m.group(1)}"
        return (
            f"context_length_exceeded: prompt exceeds the model's context window"
            f"{requested}{window}; shorten the prompt or raise the model's n_ctx"
        )
    # CUDA OOM from llama.cpp is also a recognizable, request-independent
    # class of failure -- keep it one line too (worker maps it specially).
    if _is_cuda_oom_error(e):
        return "cuda_out_of_memory: the model ran out of GPU memory for this request"
    # Everything else: keep the leading exception line, but drop the full
    # traceback -- the worker's own logger already captured one (the runner
    # prints it to stderr, which the worker drains into its error log).
    first_line = message.splitlines()[0] if message.splitlines() else message
    return f"inference_error: {first_line}"


if __name__ == "__main__":
    main()
