"""
ssm_checkpoint_manager.py
================================================================================
Recurrent SSM state checkpoint store and manager for llama.cpp / llama-cpp-python.

Provides host-RAM storage of native llama.cpp recurrent/SSM checkpoints,
exact prefix matching, state restoration, rolling eviction, state isolation,
and structured metrics logging.
"""

from __future__ import annotations

import base64
import collections
import ctypes
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Sequence

logger = logging.getLogger("ssm_checkpoint_manager")

try:
    import numpy as np
except ImportError:
    np = None


@dataclass
class SSMCheckpoint:
    """Metadata and raw recurrent or full-sequence state bytes for a single conversation checkpoint."""
    conversation_id: str
    pos: int
    prefix_tokens: Tuple[int, ...]
    prefix_hash: str
    model_id: str
    valid: bool
    state_bytes: bytes
    created_at: float
    state_kind: str = "recurrent_partial"  # "recurrent_partial" or "sequence_full"
    size_bytes: int = field(init=False)

    def __post_init__(self):
        if self.state_kind not in ("recurrent_partial", "sequence_full"):
            raise ValueError(f"Invalid state_kind '{self.state_kind}', must be 'recurrent_partial' or 'sequence_full'")
        self.size_bytes = len(self.state_bytes)


class SSMCheckpointStore:
    """Configurable rolling store of recurrent SSM checkpoints grouped by conversation_id."""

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
        # conversation_id -> list of SSMCheckpoint sorted by pos ascending
        self.store: Dict[str, List[SSMCheckpoint]] = collections.defaultdict(list)
        # Metrics counter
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
            except Exception as e:
                logger.warning("[ssm_checkpoint] Could not initialize storage_dir %s: %s", self.storage_dir, e)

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
        except Exception as e:
            logger.warning("[ssm_checkpoint] Failed to list storage directory %s: %s", self.storage_dir, e)
            return

        loaded_convs = 0
        for fname in sorted(files):
            fpath = os.path.join(self.storage_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    logger.warning("[ssm_checkpoint] Ignoring corrupt checkpoint file %s (not a dict)", fpath)
                    continue
                conv_id = data.get("conversation_id")
                raw_ckpts = data.get("checkpoints", [])
                if not conv_id or not isinstance(raw_ckpts, list):
                    logger.warning("[ssm_checkpoint] Ignoring corrupt checkpoint file %s (missing fields)", fpath)
                    continue

                # Validate filename hash matches conversation ID
                expected_fname = f"conv_{hashlib.sha256(conv_id.encode('utf-8')).hexdigest()[:24]}.json"
                if fname != expected_fname:
                    logger.warning("[ssm_checkpoint] Ignoring corrupt file %s (filename hash mismatch with conv_id %s)", fpath, conv_id)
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
                            logger.warning("[ssm_checkpoint] Skipping checkpoint item with invalid state_kind '%s' in %s", state_kind, fpath)
                            continue

                        ckpt = SSMCheckpoint(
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
                        valid_ckpts.append(ckpt)
                    except Exception as item_err:
                        logger.warning("[ssm_checkpoint] Skipping corrupt checkpoint item in %s: %s", fpath, item_err)

                if valid_ckpts:
                    valid_ckpts.sort(key=lambda c: c.pos)
                    # Enforce rolling limit
                    if len(valid_ckpts) > self.rolling_limit:
                        valid_ckpts = valid_ckpts[-self.rolling_limit:]
                    self.store[conv_id] = valid_ckpts
                    loaded_convs += 1
            except Exception as file_err:
                logger.warning("[ssm_checkpoint] Failed to read checkpoint file %s: %s", fpath, file_err)

        self._enforce_max_conversations_unlocked()
        self._enforce_disk_byte_cap_unlocked()
        if loaded_convs > 0:
            logger.info("[ssm_checkpoint] Restored %d conversation(s) from disk store %s", loaded_convs, self.storage_dir)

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

        tmp_path = f"{file_path}.tmp.{os.getpid()}_{threading.get_ident()}_{time.time()}"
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
        except Exception as e:
            logger.warning("[ssm_checkpoint] Failed to write conversation %s to disk: %s", conversation_id, e)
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
            except Exception as e:
                logger.warning("[ssm_checkpoint] Failed to remove conversation file %s: %s", file_path, e)

    def _enforce_max_conversations_unlocked(self) -> None:
        while len(self.store) > self.max_conversations:
            # Evict conversation with the oldest latest-checkpoint created_at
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
            # Find the conversation with the oldest checkpoint
            oldest_conv = min(
                self.store.keys(),
                key=lambda cid: min((c.created_at for c in self.store[cid]), default=0.0)
            )
            if self.store[oldest_conv]:
                evicted = self.store[oldest_conv].pop(0)
                self.metrics["evicted"] += 1
                logger.info(
                    "[ssm_checkpoint] evicted conv=%s pos=%d reason=disk_cap_exceeded",
                    oldest_conv, evicted.pos
                )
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
            self._enforce_all_limits_unlocked()
            for conv_id in list(self.store.keys()):
                self._write_conversation_to_disk_unlocked(conv_id)

    def _enforce_all_limits_unlocked(self) -> None:
        for conv_id in list(self.store.keys()):
            self._evict_excess_unlocked(conv_id)
        self._enforce_disk_byte_cap_unlocked()

    def _evict_excess_unlocked(self, conversation_id: str) -> None:
        checkpoints = self.store.get(conversation_id, [])
        evicted_any = False
        while len(checkpoints) > self.rolling_limit:
            evicted = checkpoints.pop(0)
            self.metrics["evicted"] += 1
            evicted_any = True
            logger.info(
                "[ssm_checkpoint] evicted conv=%s pos=%d reason=rolling_limit_exceeded total_conv_checkpoints=%d",
                conversation_id, evicted.pos, len(checkpoints)
            )
        if evicted_any:
            self._write_conversation_to_disk_unlocked(conversation_id)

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
            conversation_id=conversation_id,
            pos=pos,
            prefix_tokens=prefix_tuple,
            prefix_hash=prefix_hash,
            model_id=model_id,
            valid=True,
            state_bytes=state_bytes,
            created_at=time.time(),
            state_kind=state_kind,
        )

        with self._lock:
            checkpoints = self.store[conversation_id]
            # Remove any existing checkpoint at the exact same position
            self.store[conversation_id] = [c for c in checkpoints if c.pos != pos]
            self.store[conversation_id].append(ckpt)
            self.store[conversation_id].sort(key=lambda c: c.pos)

            self.metrics["created"] += 1
            logger.info(
                "[ssm_checkpoint] created conv=%s pos=%d size_bytes=%d prefix_hash=%s kind=%s total_conv_checkpoints=%d",
                conversation_id, pos, ckpt.size_bytes, prefix_hash, state_kind, len(self.store[conversation_id])
            )

            self._evict_excess_unlocked(conversation_id)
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
            logger.info(
                "[ssm_checkpoint] lookup conv=%s requested_len=%d candidate_count=%d",
                conversation_id, len(tokens), len(checkpoints)
            )

            if not checkpoints:
                self.metrics["misses"] += 1
                logger.info("[ssm_checkpoint] fallback conv=%s reason=no_checkpoints_found", conversation_id)
                return None, 0

            best_ckpt: Optional[SSMCheckpoint] = None
            best_pos = 0

            # Check candidates in reverse order (newest / highest position first)
            for ckpt in reversed(checkpoints):
                if not ckpt.valid:
                    self.metrics["rejections"] += 1
                    logger.info(
                        "[ssm_checkpoint] compatibility conv=%s pos=%d result=rejected_invalid",
                        conversation_id, ckpt.pos
                    )
                    continue

                if ckpt.model_id != model_id:
                    self.metrics["rejections"] += 1
                    logger.info(
                        "[ssm_checkpoint] compatibility conv=%s pos=%d result=rejected_model_mismatch expected=%s got=%s",
                        conversation_id, ckpt.pos, model_id, ckpt.model_id
                    )
                    continue

                if ckpt.pos > len(tokens):
                    logger.info(
                        "[ssm_checkpoint] compatibility conv=%s pos=%d result=skipped_pos_exceeds_requested requested_len=%d",
                        conversation_id, ckpt.pos, len(tokens)
                    )
                    continue

                # Verify exact prefix identity
                req_prefix = tuple(tokens[:ckpt.pos])
                if req_prefix == ckpt.prefix_tokens:
                    best_ckpt = ckpt
                    best_pos = ckpt.pos
                    logger.info(
                        "[ssm_checkpoint] compatibility conv=%s pos=%d result=match prefix_hash=%s",
                        conversation_id, ckpt.pos, ckpt.prefix_hash
                    )
                    break
                else:
                    self.metrics["rejections"] += 1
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
                    logger.info(
                        "[ssm_checkpoint] compatibility conv=%s pos=%d result=rejected_prefix_mismatch",
                        conversation_id, ckpt.pos
                    )

            if best_ckpt:
                self.metrics["hits"] += 1
                logger.info(
                    "[ssm_checkpoint] selected conv=%s branch_pos=%d token_pos=%d match_len=%d",
                    conversation_id, best_pos, best_pos, best_pos
                )
                return best_ckpt, best_pos
            else:
                self.metrics["misses"] += 1
                logger.info("[ssm_checkpoint] fallback conv=%s reason=no_compatible_checkpoint", conversation_id)
                return None, 0

    def clear_conversation(self, conversation_id: str) -> int:
        with self._lock:
            ckpts = self.store.pop(conversation_id, [])
            self._remove_conversation_from_disk_unlocked(conversation_id)
            return len(ckpts)

    def get_memory_usage(self) -> Dict[str, Any]:
        with self._lock:
            total_bytes = 0
            per_conversation = {}
            total_checkpoints = 0
            for conv_id, ckpts in self.store.items():
                conv_bytes = sum(c.size_bytes for c in ckpts)
                total_bytes += conv_bytes
                total_checkpoints += len(ckpts)
                per_conversation[conv_id] = {
                    "count": len(ckpts),
                    "bytes": conv_bytes,
                }
            return {
                "total_bytes": total_bytes,
                "total_checkpoints": total_checkpoints,
                "per_conversation": per_conversation,
                "metrics": dict(self.metrics),
            }


# Global store instance
GLOBAL_CHECKPOINT_STORE = SSMCheckpointStore(rolling_limit=10)


def is_recurrent_model(llm: Any) -> bool:
    """Check whether the loaded llama-cpp model is recurrent or hybrid."""
    if getattr(llm, "_is_recurrent", False) or getattr(llm, "_is_hybrid", False):
        return True
    try:
        import llama_cpp.llama_cpp as lc
        model_ptr = None
        if hasattr(llm, "_model") and hasattr(llm._model, "model"):
            model_ptr = llm._model.model
        elif hasattr(llm, "model"):
            model_ptr = llm.model

        if model_ptr:
            if hasattr(lc, "llama_model_is_recurrent") and lc.llama_model_is_recurrent(model_ptr):
                return True
            if hasattr(lc, "llama_model_is_hybrid") and lc.llama_model_is_hybrid(model_ptr):
                return True

        ctx_ptr = None
        if hasattr(llm, "_ctx") and hasattr(llm._ctx, "ctx"):
            ctx_ptr = llm._ctx.ctx
        elif hasattr(llm, "ctx"):
            ctx_ptr = llm.ctx

        if ctx_ptr and hasattr(lc, "llama_state_seq_get_size_ext"):
            flags = getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
            sz = lc.llama_state_seq_get_size_ext(ctx_ptr, 0, flags)
            if sz > 0:
                return True
    except Exception as e:
        logger.debug("[ssm_checkpoint] is_recurrent_model check: %s", e)
    return False


def get_recurrent_state_bytes(llm: Any, full_sequence: bool = False) -> Optional[bytes]:
    """Extract llama.cpp state bytes for sequence 0 (full sequence or partial recurrent)."""
    if hasattr(llm, "recurrent_state"):
        return getattr(llm, "recurrent_state")
    try:
        import llama_cpp.llama_cpp as lc
        ctx_ptr = None
        if hasattr(llm, "_ctx") and hasattr(llm._ctx, "ctx"):
            ctx_ptr = llm._ctx.ctx
        elif hasattr(llm, "ctx"):
            ctx_ptr = llm.ctx

        if not ctx_ptr:
            return None

        flags = 0 if full_sequence else getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
        if hasattr(lc, "llama_state_seq_get_size_ext") and hasattr(lc, "llama_state_seq_get_data_ext"):
            sz = lc.llama_state_seq_get_size_ext(ctx_ptr, 0, flags)
            if sz > 0:
                buf = (ctypes.c_ubyte * sz)()
                written = lc.llama_state_seq_get_data_ext(ctx_ptr, buf, sz, 0, flags)
                if written > 0:
                    return bytes(buf[:written])
        elif hasattr(lc, "llama_state_seq_get_size") and hasattr(lc, "llama_state_seq_get_data"):
            sz = lc.llama_state_seq_get_size(ctx_ptr, 0)
            if sz > 0:
                buf = (ctypes.c_ubyte * sz)()
                written = lc.llama_state_seq_get_data(ctx_ptr, buf, sz, 0)
                if written > 0:
                    return bytes(buf[:written])
    except Exception as e:
        logger.warning("[ssm_checkpoint] Failed to extract state bytes (full=%s): %s", full_sequence, e)
    return None


def set_recurrent_state_bytes(llm: Any, state_bytes: bytes, full_sequence: bool = False) -> bool:
    """Restore llama.cpp state bytes into sequence 0."""
    if hasattr(llm, "recurrent_state"):
        llm.recurrent_state = state_bytes
        return True
    try:
        import llama_cpp.llama_cpp as lc
        ctx_ptr = None
        if hasattr(llm, "_ctx") and hasattr(llm._ctx, "ctx"):
            ctx_ptr = llm._ctx.ctx
        elif hasattr(llm, "ctx"):
            ctx_ptr = llm.ctx

        if not ctx_ptr or not state_bytes:
            return False

        flags = 0 if full_sequence else getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
        sz = len(state_bytes)
        buf = (ctypes.c_ubyte * sz).from_buffer_copy(state_bytes)

        if hasattr(lc, "llama_state_seq_set_data_ext"):
            read = lc.llama_state_seq_set_data_ext(ctx_ptr, buf, sz, 0, flags)
            return read > 0
        elif hasattr(lc, "llama_state_seq_set_data"):
            read = lc.llama_state_seq_set_data(ctx_ptr, buf, sz, 0)
            return read > 0
    except Exception as e:
        logger.warning("[ssm_checkpoint] Failed to restore state bytes (full=%s): %s", full_sequence, e)
    return False


def reset_recurrent_state(llm: Any) -> bool:
    """Reset / zero-out llama.cpp recurrent SSM state bytes for sequence 0."""
    if hasattr(llm, "recurrent_state"):
        llm.recurrent_state = b""
        return True
    try:
        import llama_cpp.llama_cpp as lc
        ctx_ptr = None
        if hasattr(llm, "_ctx") and hasattr(llm._ctx, "ctx"):
            ctx_ptr = llm._ctx.ctx
        elif hasattr(llm, "ctx"):
            ctx_ptr = llm.ctx

        if not ctx_ptr:
            return False

        if hasattr(lc, "llama_state_seq_clear"):
            lc.llama_state_seq_clear(ctx_ptr, 0)
            return True

        flags = getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
        if hasattr(lc, "llama_state_seq_get_size_ext"):
            sz = lc.llama_state_seq_get_size_ext(ctx_ptr, 0, flags)
            if sz > 0:
                buf = (ctypes.c_ubyte * sz)()
                if hasattr(lc, "llama_state_seq_set_data_ext"):
                    lc.llama_state_seq_set_data_ext(ctx_ptr, buf, sz, 0, flags)
                    return True
    except Exception as e:
        logger.warning("[ssm_checkpoint] Failed to reset recurrent state: %s", e)
    return False


_GENERATE_PATCHED = False

def patch_llama_generate() -> None:
    """Monkey-patch Llama.generate to bypass default reset when SSM checkpoint is restored."""
    global _GENERATE_PATCHED
    if _GENERATE_PATCHED:
        return
    try:
        import llama_cpp
        orig_generate = llama_cpp.Llama.generate

        def ssm_aware_generate(self, tokens, *args, **kwargs):
            restored_pos = getattr(self, "_ssm_restored_pos", 0)
            if restored_pos > 0 and len(tokens) >= restored_pos:
                setattr(self, "_ssm_restored_pos", 0)
                kwargs["reset"] = False
                tokens = list(tokens)[restored_pos:]
                self.n_tokens = restored_pos
                self._requires_eval = True
            return orig_generate(self, tokens, *args, **kwargs)

        llama_cpp.Llama.generate = ssm_aware_generate
        _GENERATE_PATCHED = True
        logger.info("[ssm_checkpoint] Patched Llama.generate for seamless SSM checkpoint reuse")
    except Exception as e:
        logger.debug("[ssm_checkpoint] Could not patch Llama.generate: %s", e)


patch_llama_generate()


def apply_checkpoint_to_llm(llm: Any, checkpoint: SSMCheckpoint, full_prompt_tokens: Sequence[int]) -> int:
    """Restores SSM checkpoint and aligns llama.cpp KV cache / input_ids to position."""
    patch_llama_generate()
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
        # Cross-conversation / fresh process restore
        if model_is_hybrid:
            if checkpoint.state_kind == "sequence_full":
                if set_recurrent_state_bytes(llm, checkpoint.state_bytes, full_sequence=True):
                    llm.n_tokens = pos
                    prefix_slice = list(full_prompt_tokens[:pos])
                    if hasattr(llm, "_input_ids"):
                        if np is not None:
                            llm._input_ids[:pos] = np.array(prefix_slice, dtype=np.intc)
                        else:
                            for i, t in enumerate(prefix_slice):
                                llm._input_ids[i] = t
                    if hasattr(llm, "input_ids"):
                        for i, t in enumerate(prefix_slice):
                            llm.input_ids[i] = t
                    setattr(llm, "_active_conversation_id", checkpoint.conversation_id)
                    llm._requires_eval = True
                    setattr(llm, "_ssm_restored_pos", pos)
                    GLOBAL_CHECKPOINT_STORE.metrics["restores_success"] += 1
                    logger.info(
                        "[ssm_checkpoint] restore conv=%s pos=%d status=success hybrid_full_sequence=True kv_reuse_tokens=%d",
                        checkpoint.conversation_id, pos, pos
                    )
                    return pos
                else:
                    reset_recurrent_state(llm)
                    llm.n_tokens = 0
                    GLOBAL_CHECKPOINT_STORE.metrics["restores_failed"] += 1
                    logger.error("[ssm_checkpoint] restore conv=%s pos=%d status=failed reason=hybrid_full_sequence_restore_failed", checkpoint.conversation_id, pos)
                    return 0
            else:
                # Partial recurrent state cannot restore attention KV across process restart / conversation switch
                try:
                    ctx_obj = getattr(llm, "_ctx", None)
                    if ctx_obj and hasattr(ctx_obj, "kv_cache_seq_rm"):
                        ctx_obj.kv_cache_seq_rm(-1, 0, -1)
                except Exception:
                    pass
                reset_recurrent_state(llm)
                llm.n_tokens = 0
                setattr(llm, "_active_conversation_id", checkpoint.conversation_id)
                GLOBAL_CHECKPOINT_STORE.metrics["restores_success"] += 1
                logger.info(
                    "[ssm_checkpoint] restore conv=%s pos=%d status=reset_for_conv_switch reason=hybrid_requires_sequence_full kv_reuse_tokens=0",
                    checkpoint.conversation_id, pos
                )
                return 0
        else:
            # Pure recurrent model (e.g. Mamba) has no attention KV cache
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
                    if np is not None:
                        llm._input_ids[:pos] = np.array(prefix_slice, dtype=np.intc)
                    else:
                        for i, t in enumerate(prefix_slice):
                            llm._input_ids[i] = t
                if hasattr(llm, "input_ids"):
                    for i, t in enumerate(prefix_slice):
                        llm.input_ids[i] = t
                llm._requires_eval = True
                setattr(llm, "_ssm_restored_pos", pos)
                GLOBAL_CHECKPOINT_STORE.metrics["restores_success"] += 1
                logger.info(
                    "[ssm_checkpoint] restore conv=%s pos=%d status=success pure_recurrent=True kv_reuse_tokens=%d",
                    checkpoint.conversation_id, pos, pos
                )
                return pos
            else:
                reset_recurrent_state(llm)
                GLOBAL_CHECKPOINT_STORE.metrics["restores_failed"] += 1
                logger.error("[ssm_checkpoint] restore conv=%s pos=%d status=failed reason=pure_recurrent_restore_failed", checkpoint.conversation_id, pos)
                return 0

    # Same conversation continuation: restore state and verify KV removal
    is_full = (checkpoint.state_kind == "sequence_full")
    if not set_recurrent_state_bytes(llm, checkpoint.state_bytes, full_sequence=is_full):
        GLOBAL_CHECKPOINT_STORE.metrics["restores_failed"] += 1
        logger.error("[ssm_checkpoint] restore conv=%s pos=%d status=failed reason=set_recurrent_state_failed", checkpoint.conversation_id, pos)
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
    except Exception as e:
        logger.debug("[ssm_checkpoint] kv removal call raised: %s", e)
        rm_ok = False

    if not rm_ok:
        GLOBAL_CHECKPOINT_STORE.metrics["restores_failed"] += 1
        logger.warning(
            "[ssm_checkpoint] restore conv=%s pos=%d status=failed reason=partial_kv_removal_failed kv_reuse_tokens=0",
            checkpoint.conversation_id, pos
        )
        reset_recurrent_state(llm)
        llm.n_tokens = 0
        return 0

    llm.n_tokens = pos
    prefix_slice = list(full_prompt_tokens[:pos])
    if hasattr(llm, "_input_ids"):
        if np is not None:
            llm._input_ids[:pos] = np.array(prefix_slice, dtype=np.intc)
        else:
            for i, t in enumerate(prefix_slice):
                llm._input_ids[i] = t
    if hasattr(llm, "input_ids"):
        for i, t in enumerate(prefix_slice):
            llm.input_ids[i] = t

    setattr(llm, "_active_conversation_id", checkpoint.conversation_id)
    llm._requires_eval = True
    setattr(llm, "_ssm_restored_pos", pos)
    GLOBAL_CHECKPOINT_STORE.metrics["restores_success"] += 1
    GLOBAL_CHECKPOINT_STORE.metrics["kv_reuse_tokens"] = GLOBAL_CHECKPOINT_STORE.metrics.get("kv_reuse_tokens", 0) + pos
    logger.info(
        "[ssm_checkpoint] restore conv=%s pos=%d status=success same_conv=True kv_reuse_tokens=%d",
        checkpoint.conversation_id, pos, pos
    )
    return pos
