"""
ssm_checkpoint_manager.py
================================================================================
Recurrent SSM state checkpoint store and manager for llama.cpp / llama-cpp-python.

Provides host-RAM storage of native llama.cpp recurrent/SSM checkpoints,
exact prefix matching, state restoration, rolling eviction, state isolation,
and structured metrics logging.
"""

from __future__ import annotations

import collections
import ctypes
import hashlib
import logging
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
    """Metadata and raw recurrent state bytes for a single conversation checkpoint."""
    conversation_id: str
    pos: int
    prefix_tokens: Tuple[int, ...]
    prefix_hash: str
    model_id: str
    valid: bool
    state_bytes: bytes
    created_at: float
    size_bytes: int = field(init=False)

    def __post_init__(self):
        self.size_bytes = len(self.state_bytes)


class SSMCheckpointStore:
    """Configurable rolling store of recurrent SSM checkpoints grouped by conversation_id."""

    def __init__(self, rolling_limit: int = 10):
        self.rolling_limit = max(1, rolling_limit)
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

    def set_rolling_limit(self, limit: int) -> None:
        with self._lock:
            self.rolling_limit = max(1, limit)
            self._enforce_all_limits_unlocked()

    def _enforce_all_limits_unlocked(self) -> None:
        for conv_id in list(self.store.keys()):
            self._evict_excess_unlocked(conv_id)

    def _evict_excess_unlocked(self, conversation_id: str) -> None:
        checkpoints = self.store.get(conversation_id, [])
        while len(checkpoints) > self.rolling_limit:
            evicted = checkpoints.pop(0)
            self.metrics["evicted"] += 1
            logger.info(
                "[ssm_checkpoint] evicted conv=%s pos=%d reason=rolling_limit_exceeded total_conv_checkpoints=%d",
                conversation_id, evicted.pos, len(checkpoints)
            )

    def save_checkpoint(
        self,
        conversation_id: str,
        pos: int,
        tokens: Sequence[int],
        model_id: str,
        state_bytes: bytes,
    ) -> SSMCheckpoint:
        if pos <= 0 or not state_bytes:
            raise ValueError("Invalid checkpoint pos or empty state_bytes")

        prefix_tuple = tuple(tokens[:pos])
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
        )

        with self._lock:
            checkpoints = self.store[conversation_id]
            # Remove any existing checkpoint at the exact same position
            self.store[conversation_id] = [c for c in checkpoints if c.pos != pos]
            self.store[conversation_id].append(ckpt)
            self.store[conversation_id].sort(key=lambda c: c.pos)

            self.metrics["created"] += 1
            logger.info(
                "[ssm_checkpoint] created conv=%s pos=%d size_bytes=%d prefix_hash=%s total_conv_checkpoints=%d",
                conversation_id, pos, ckpt.size_bytes, prefix_hash, len(self.store[conversation_id])
            )

            self._evict_excess_unlocked(conversation_id)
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
    if getattr(llm, "_is_recurrent", None) is not None:
        return bool(llm._is_recurrent)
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


def get_recurrent_state_bytes(llm: Any) -> Optional[bytes]:
    """Extract llama.cpp recurrent SSM state bytes for sequence 0."""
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

        flags = getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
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
        logger.warning("[ssm_checkpoint] Failed to extract recurrent state: %s", e)
    return None


def set_recurrent_state_bytes(llm: Any, state_bytes: bytes) -> bool:
    """Restore llama.cpp recurrent SSM state bytes into sequence 0."""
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

        flags = getattr(lc, "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY", 1)
        sz = len(state_bytes)
        buf = (ctypes.c_ubyte * sz).from_buffer_copy(state_bytes)

        if hasattr(lc, "llama_state_seq_set_data_ext"):
            read = lc.llama_state_seq_set_data_ext(ctx_ptr, buf, sz, 0, flags)
            return read > 0
        elif hasattr(lc, "llama_state_seq_set_data"):
            read = lc.llama_state_seq_set_data(ctx_ptr, buf, sz, 0)
            return read > 0
    except Exception as e:
        logger.warning("[ssm_checkpoint] Failed to restore recurrent state: %s", e)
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
        # Conversation switch: Attention KV cache for this conversation is missing in sequence 0.
        try:
            ctx_obj = getattr(llm, "_ctx", None)
            if ctx_obj and hasattr(ctx_obj, "kv_cache_seq_rm"):
                ctx_obj.kv_cache_seq_rm(-1, 0, -1)
            else:
                import llama_cpp.llama_cpp as lc
                ctx_ptr = getattr(getattr(llm, "_ctx", None), "ctx", None) or getattr(llm, "ctx", None)
                if ctx_ptr and hasattr(lc, "llama_memory_seq_rm"):
                    lc.llama_memory_seq_rm(ctx_ptr, 0, 0, -1)
        except Exception:
            pass

        llm.n_tokens = 0
        setattr(llm, "_active_conversation_id", checkpoint.conversation_id)

        if not model_is_hybrid and set_recurrent_state_bytes(llm, checkpoint.state_bytes):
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
            GLOBAL_CHECKPOINT_STORE.metrics["restores_success"] += 1
            logger.info(
                "[ssm_checkpoint] restore conv=%s pos=%d status=reset_for_conv_switch kv_reuse_tokens=0",
                checkpoint.conversation_id, pos
            )
            return 0

    # Same conversation continuation: restore SSM state and reuse Attention KV cache up to pos
    if not set_recurrent_state_bytes(llm, checkpoint.state_bytes):
        GLOBAL_CHECKPOINT_STORE.metrics["restores_failed"] += 1
        logger.error("[ssm_checkpoint] restore conv=%s pos=%d status=failed", checkpoint.conversation_id, pos)
        return 0

    try:
        ctx_obj = getattr(llm, "_ctx", None)
        if ctx_obj and hasattr(ctx_obj, "kv_cache_seq_rm"):
            ctx_obj.kv_cache_seq_rm(-1, pos, -1)
        else:
            import llama_cpp.llama_cpp as lc
            ctx_ptr = getattr(getattr(llm, "_ctx", None), "ctx", None) or getattr(llm, "ctx", None)
            if ctx_ptr and hasattr(lc, "llama_memory_seq_rm"):
                lc.llama_memory_seq_rm(ctx_ptr, 0, pos, -1)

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
    except Exception as e:
        GLOBAL_CHECKPOINT_STORE.metrics["restores_failed"] += 1
        logger.error("[ssm_checkpoint] restore conv=%s pos=%d status=failed error=%s", checkpoint.conversation_id, pos, e)
        return 0
