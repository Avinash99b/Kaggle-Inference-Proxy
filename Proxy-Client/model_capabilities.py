"""
model_capabilities.py
================================================================================
Centralized model capability detection, deployment compatibility validation,
and native MTP (Multi-Token Prediction) speculative decoding for llama.cpp.

Provides:
  1. ModelCapabilities & detect_model_capabilities():
     Pure-inspection of GGUF metadata, architecture, and tensor names to
     determine true capabilities (MTP, vision, recurrent SSM) without
     relying on filenames, repo names, or environment variables.
  2. validate_deployment_compatibility():
     Enforces strict deployment rules, including automatic prevention of
     --mmproj with MTP models before invalid runtime states can occur.
  3. MtpDraftModel:
     Real speculative decoding implementation utilizing llama.cpp's native
     in-model MTP context (LLAMA_CONTEXT_TYPE_MTP) and NextN hidden embeddings.
  4. Runtime stats tracking:
     Measures proposed tokens, accepted tokens, rejected tokens, and acceptance
     rate directly by verifying sampled tokens against proposed draft tokens.
================================================================================
"""

import os
import sys
import struct
import ctypes
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import numpy.typing as npt

logger = logging.getLogger("model_capabilities")

# ============================================================================ #
# GGUF Low-Level Header Parser (Pure Python, Zero External Dependencies)
# ============================================================================ #

GGUF_MAGIC = b"GGUF"


def read_gguf_metadata_and_tensors(filepath: str) -> Optional[Tuple[Dict[str, Any], List[str]]]:
    """Reads GGUF metadata key-value pairs and tensor names directly from the file header.
    
    Returns (metadata_dict, tensor_names_list) or None if not a valid GGUF.
    Does not load tensor weight data into memory.
    """
    if not filepath or not os.path.exists(filepath) or not os.path.isfile(filepath):
        return None

    try:
        with open(filepath, "rb") as f:
            header = f.read(24)
            if len(header) < 24:
                return None
            magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", header)
            if magic != GGUF_MAGIC:
                return None

            metadata: Dict[str, Any] = {}

            def read_string() -> str:
                len_bytes = f.read(8)
                if len(len_bytes) < 8:
                    raise EOFError("Truncated string length in GGUF")
                str_len, = struct.unpack("<Q", len_bytes)
                raw = f.read(str_len)
                return raw.decode("utf-8", errors="replace")

            def read_value(vtype: int) -> Any:
                # 0: UINT8, 1: INT8, 2: UINT16, 3: INT16, 4: UINT32, 5: INT32,
                # 6: FLOAT32, 7: BOOL, 8: STRING, 9: ARRAY, 10: UINT64, 11: INT64, 12: FLOAT64
                if vtype == 0:
                    return struct.unpack("<B", f.read(1))[0]
                elif vtype == 1:
                    return struct.unpack("<b", f.read(1))[0]
                elif vtype == 2:
                    return struct.unpack("<H", f.read(2))[0]
                elif vtype == 3:
                    return struct.unpack("<h", f.read(2))[0]
                elif vtype == 4:
                    return struct.unpack("<I", f.read(4))[0]
                elif vtype == 5:
                    return struct.unpack("<i", f.read(4))[0]
                elif vtype == 6:
                    return struct.unpack("<f", f.read(4))[0]
                elif vtype == 7:
                    return bool(struct.unpack("<?", f.read(1))[0])
                elif vtype == 8:
                    return read_string()
                elif vtype == 9:
                    arr_hdr = f.read(12)
                    if len(arr_hdr) < 12:
                        raise EOFError("Truncated array header in GGUF")
                    item_type, item_count = struct.unpack("<IQ", arr_hdr)
                    # For huge token arrays, skip bytes directly rather than decoding millions of strings
                    if item_type in (0, 1, 7):
                        f.seek(item_count, os.SEEK_CUR)
                        return f"[array of {item_count} bytes]"
                    elif item_type in (2, 3):
                        f.seek(item_count * 2, os.SEEK_CUR)
                        return f"[array of {item_count} int16]"
                    elif item_type in (4, 5, 6):
                        f.seek(item_count * 4, os.SEEK_CUR)
                        return f"[array of {item_count} int32/f32]"
                    elif item_type in (10, 11, 12):
                        f.seek(item_count * 8, os.SEEK_CUR)
                        return f"[array of {item_count} int64/f64]"
                    elif item_type == 8:
                        # String array: capture up to 10 sample items, then fast-seek over remaining entries
                        items = []
                        for idx in range(item_count):
                            slen_bytes = f.read(8)
                            if len(slen_bytes) < 8:
                                break
                            slen, = struct.unpack("<Q", slen_bytes)
                            if idx < 10:
                                sval = f.read(slen).decode("utf-8", errors="replace")
                                items.append(sval)
                            else:
                                f.seek(slen, os.SEEK_CUR)
                        return items
                    return []
                elif vtype == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                elif vtype == 11:
                    return struct.unpack("<q", f.read(8))[0]
                elif vtype == 12:
                    return struct.unpack("<d", f.read(8))[0]
                return None

            for _ in range(kv_count):
                key = read_string()
                vtype_bytes = f.read(4)
                if len(vtype_bytes) < 4:
                    break
                vtype, = struct.unpack("<I", vtype_bytes)
                metadata[key] = read_value(vtype)

            tensor_names: List[str] = []
            for _ in range(tensor_count):
                tname = read_string()
                dim_bytes = f.read(4)
                if len(dim_bytes) < 4:
                    break
                n_dims, = struct.unpack("<I", dim_bytes)
                # Skip dims (n_dims * 8) + type (4) + offset (8)
                f.seek(n_dims * 8 + 4 + 8, os.SEEK_CUR)
                tensor_names.append(tname)

            return metadata, tensor_names
    except Exception as e:
        logger.debug("Failed reading GGUF header from %s: %s", filepath, e)
        return None


# ============================================================================ #
# Model Capabilities Structure & Detection
# ============================================================================ #

@dataclass
class ModelCapabilities:
    """True capabilities derived directly from the model weights/metadata."""
    model_path: str
    architecture: str = "unknown"
    supports_mtp: bool = False
    n_mtp_layers: int = 0
    supports_vision: bool = False
    is_recurrent: bool = False
    is_valid_gguf: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


def detect_model_capabilities(model_path: str) -> ModelCapabilities:
    """Analyzes a model file to determine its intrinsic capabilities.
    
    Uses GGUF metadata keys and tensor specifications.
    NEVER uses filenames, repository names, UI strings, or environment variables.
    """
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found on disk: {model_path}")

    res = read_gguf_metadata_and_tensors(model_path)
    if res is None:
        return ModelCapabilities(
            model_path=model_path,
            architecture="unknown",
            supports_mtp=False,
            n_mtp_layers=0,
            supports_vision=False,
            is_recurrent=False,
            is_valid_gguf=False,
            details={"error": "Not a valid or readable GGUF file"},
        )

    metadata, tensor_names = res
    arch = str(metadata.get("general.architecture", "unknown"))

    # 1. Detect MTP capability from metadata and tensor structure
    n_mtp_layers = 0
    # Check arch-specific nextn_predict_layers keys
    for k, v in metadata.items():
        if k.endswith(".nextn_predict_layers") or k == "nextn_predict_layers":
            try:
                n_mtp_layers = max(n_mtp_layers, int(v))
            except (ValueError, TypeError):
                pass

    # Check for MTP-specific tensors across the entire tensor catalog
    mtp_tensor_matches = [
        t for t in tensor_names
        if any(marker in t.lower() for marker in [
            "nextn.eh_proj",
            "nextn.enorm",
            "nextn.hnorm",
            "nextn.shared_head_norm",
            "nextn.shared_head_head",
            ".nextn.",
        ])
    ]

    if n_mtp_layers == 0 and mtp_tensor_matches:
        # Tensors present even if explicit metadata key was omitted
        n_mtp_layers = 1

    supports_mtp = bool(n_mtp_layers > 0 or mtp_tensor_matches)

    # 2. Detect vision architecture across the full tensor list
    # Avoid substring matching on "v." which false-positives on standard "attn_v" projection weights
    supports_vision = bool(
        arch in ("clip", "mllama") or
        any(
            t.startswith("v.") or
            t.startswith("vision_model.") or
            "mmproj" in t.lower() or
            "multi_modal_projector" in t.lower()
            for t in tensor_names
        )
    )

    # 3. Detect recurrent/hybrid architecture across the full tensor list
    is_recurrent = bool(
        metadata.get(f"{arch}.ssm.conv_kernel") is not None or
        any("ssm" in k for k in metadata.keys()) or
        any(".ssm_" in t for t in tensor_names)
    )

    details = {
        "metadata_nextn_keys": {k: v for k, v in metadata.items() if "nextn" in k},
        "mtp_tensor_count": len(mtp_tensor_matches),
        "mtp_tensors": mtp_tensor_matches[:5],
        "is_recurrent": is_recurrent,
        "raw_architecture": arch,
    }

    caps = ModelCapabilities(
        model_path=model_path,
        architecture=arch,
        supports_mtp=supports_mtp,
        n_mtp_layers=n_mtp_layers,
        supports_vision=supports_vision,
        is_recurrent=is_recurrent,
        is_valid_gguf=True,
        details=details,
    )

    logger.debug(
        "Model capability detection for %s: arch=%s, supports_mtp=%s (n_layers=%d), vision=%s, recurrent=%s",
        model_path, arch, caps.supports_mtp, caps.n_mtp_layers, caps.supports_vision, caps.is_recurrent,
    )
    return caps


# ============================================================================ #
# Deployment Compatibility Validation
# ============================================================================ #

def validate_deployment_compatibility(
    capabilities: ModelCapabilities,
    clip_model_path: Optional[str] = None,
    enable_mtp_config: Optional[bool] = None,
) -> Tuple[bool, str]:
    """Validates compatibility between model capabilities, vision projectors, and MTP settings.
    
    Rules:
      1. If the model provides MTP capabilities and MTP is explicitly requested with mmproj:
         - Combining with a vision projector (--mmproj) is strictly prohibited.
           Raises RuntimeError with explicit diagnostic.
      2. If ENABLE_MTP was explicitly requested (True) on a non-MTP model:
         - Raises ValueError with explicit diagnostic (never silently fakes MTP).
      3. If MTP is explicitly disabled (enable_mtp_config == False):
         - Model runs with normal token-by-token generation (and mmproj is allowed if provided).
      4. Auto mode (enable_mtp_config is None):
         - If model supports MTP and no projector is present, MTP is activated.
         - If projector is present on an MTP model, MTP is automatically disabled so vision
           inference runs cleanly without crashing the deployment.
         - If model does not support MTP, runs normally.
    
    Returns (mtp_enabled: bool, mechanism: str).
    """
    has_projector = bool(clip_model_path and str(clip_model_path).strip())

    # Explicit MTP request on a model that does NOT support it
    if enable_mtp_config is True and not capabilities.supports_mtp:
        raise ValueError(
            f"MTP speculative decoding was explicitly requested via configuration/environment, "
            f"but model '{os.path.basename(capabilities.model_path)}' does not provide MTP capabilities "
            f"(no MTP nextn layers or metadata found in GGUF)."
        )

    # User explicitly disabled MTP
    if enable_mtp_config is False:
        logger.info("MTP speculative decoding intentionally disabled via configuration.")
        return False, "disabled_by_config"

    # Model is MTP capable
    if capabilities.supports_mtp:
        if has_projector:
            if enable_mtp_config is True:
                raise RuntimeError(
                    "This model provides MTP/speculative decoding capabilities, which are "
                    "incompatible with the configured vision projector (--mmproj). "
                    "Disable MTP or deploy without --mmproj."
                )
            logger.info(
                "Model '%s' provides MTP capabilities but vision projector (--mmproj) is configured; "
                "auto-disabling MTP to ensure clean vision deployment.",
                os.path.basename(capabilities.model_path),
            )
            return False, "disabled_due_to_projector_incompatibility"
        return True, "native_in_model_mtp"

    # Standard model without MTP
    return False, "standard_autoregressive"


def resolve_enable_mtp_from_env() -> Optional[bool]:
    """Parses ENABLE_MTP and SPEC_TYPE environment variables.
    
    Returns True if explicitly enabled, False if explicitly disabled,
    or None if unset (auto-detect based on capability).
    """
    val = os.environ.get("ENABLE_MTP", "").strip().lower()
    spec = os.environ.get("SPEC_TYPE", "").strip().lower()

    if val in ("1", "true", "yes", "on") or spec in ("mtp", "draft-mtp"):
        return True
    if val in ("0", "false", "no", "off") or spec in ("none", "off", "disabled"):
        return False
    return None


# ============================================================================ #
# C-Level llama.cpp NextN Symbol Wrappers
# ============================================================================ #

_set_embeddings_nextn_fn = None
_get_embeddings_nextn_ith_fn = None
_llama_model_n_layer_nextn_fn = None
_symbols_resolved = False
_symbols_attempted = False


def _resolve_llama_cpp_symbols():
    global _set_embeddings_nextn_fn, _get_embeddings_nextn_ith_fn, _llama_model_n_layer_nextn_fn, _symbols_resolved, _symbols_attempted
    if _symbols_resolved or _symbols_attempted:
        return
    try:
        import llama_cpp.llama_cpp as _lib
        lib = getattr(_lib, "_lib", None)
        if lib is None or not isinstance(lib, ctypes.CDLL):
            return

        # 1. llama_model_n_layer_nextn (C linkage preferred, then mangled)
        for sym in ("llama_model_n_layer_nextn", "_Z25llama_model_n_layer_nextnPK11llama_model"):
            if hasattr(lib, sym):
                fn = getattr(lib, sym)
                if not hasattr(fn, "argtypes") or fn.argtypes is None:
                    fn.argtypes = [ctypes.c_void_p]
                    fn.restype = ctypes.c_int32
                _llama_model_n_layer_nextn_fn = fn
                break

        # 2. llama_set_embeddings_nextn (C linkage preferred, then mangled)
        for sym in ("llama_set_embeddings_nextn", "_Z26llama_set_embeddings_nextnP13llama_contextbb"):
            if hasattr(lib, sym):
                fn = getattr(lib, sym)
                if not hasattr(fn, "argtypes") or fn.argtypes is None:
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool]
                    fn.restype = None
                _set_embeddings_nextn_fn = fn
                break

        # 3. llama_get_embeddings_nextn_ith (C linkage preferred, then mangled)
        for sym in ("llama_get_embeddings_nextn_ith", "_Z30llama_get_embeddings_nextn_ithP13llama_contexti"):
            if hasattr(lib, sym):
                fn = getattr(lib, sym)
                if not hasattr(fn, "argtypes") or fn.argtypes is None:
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                    fn.restype = ctypes.POINTER(ctypes.c_float)
                _get_embeddings_nextn_ith_fn = fn
                break

        if _set_embeddings_nextn_fn and _get_embeddings_nextn_ith_fn:
            _symbols_resolved = True
        else:
            _symbols_attempted = True
    except Exception as e:
        _symbols_attempted = True
        logger.debug("Could not resolve low-level llama.cpp nextn symbols: %s", e)


def are_mtp_symbols_available() -> bool:
    """Returns True if the underlying llama.cpp library exports required nextn symbols."""
    _resolve_llama_cpp_symbols()
    return bool(_set_embeddings_nextn_fn and _get_embeddings_nextn_ith_fn)


def llama_model_n_layer_nextn(model_ptr) -> int:
    _resolve_llama_cpp_symbols()
    if _llama_model_n_layer_nextn_fn and model_ptr:
        try:
            return int(_llama_model_n_layer_nextn_fn(model_ptr))
        except Exception:
            return 0
    return 0


def set_embeddings_nextn(ctx_ptr, enabled: bool, masked: bool = False):
    _resolve_llama_cpp_symbols()
    if _set_embeddings_nextn_fn and ctx_ptr:
        try:
            _set_embeddings_nextn_fn(ctx_ptr, enabled, masked)
        except Exception as e:
            logger.debug("set_embeddings_nextn failed: %s", e)


def get_embeddings_nextn_ith(ctx_ptr, i: int):
    _resolve_llama_cpp_symbols()
    if _get_embeddings_nextn_ith_fn and ctx_ptr:
        try:
            return _get_embeddings_nextn_ith_fn(ctx_ptr, i)
        except Exception as e:
            logger.debug("get_embeddings_nextn_ith failed: %s", e)
            return None
    return None


# ============================================================================ #
# Native MTP Draft Model (LlamaDraftModel Implementation)
# ============================================================================ #

try:
    from llama_cpp.llama_speculative import LlamaDraftModel
except ImportError:
    # Fallback base class if llama-cpp-python speculative is not importable locally
    class LlamaDraftModel:  # type: ignore
        pass


class BoundedBootstrapDraftModel(LlamaDraftModel):
    """No-op speculative draft model used only during Llama constructor bootstrap.

    Passing this during Llama(...) initialization triggers llama-cpp-python's
    speculative decode init paths without requiring logits_all=True (which would
    allocate a massive (n_ctx, n_vocab) Python score array). After initialization,
    it is replaced with MtpDraftModel.
    """

    def __call__(self, input_ids: Any = None, **kwargs: Any) -> Any:
        if np is not None:
            return np.array([], dtype=np.intc)
        return []


def create_bootstrap_draft_model() -> BoundedBootstrapDraftModel:
    """Creates a no-op LlamaDraftModel instance for bounded Llama constructor bootstrap."""
    return BoundedBootstrapDraftModel()


class MtpDraftModel(LlamaDraftModel):
    """Speculative draft model driver using native in-model MTP heads.
    
    Integrates with llama-cpp-python's Llama.generate() loop.
    For each target step at position p, feeds (id_last, h_nextn) into
    the MTP context (LLAMA_CONTEXT_TYPE_MTP) to propose the next token candidate,
    which is evaluated in parallel with the verified token.
    """

    def __init__(self, llm: Any, num_pred_tokens: int = 1):
        if not are_mtp_symbols_available():
            raise RuntimeError(
                "llama.cpp shared library does not export native nextn embeddings symbols "
                "required for MTP speculative decoding."
            )

        import weakref
        self._llm_ref = weakref.ref(llm)
        self.num_pred_tokens = num_pred_tokens
        self.model = llm._model
        self.ctx_tgt = llm._ctx

        import llama_cpp
        from llama_cpp import _internals

        if hasattr(llama_cpp, "llama_model_get_vocab"):
            self.n_vocab = llama_cpp.llama_vocab_n_tokens(llama_cpp.llama_model_get_vocab(self.model.model))
        elif hasattr(llama_cpp, "llama_n_vocab"):
            self.n_vocab = llama_cpp.llama_n_vocab(self.model.model)
        else:
            self.n_vocab = getattr(llm, "_n_vocab", 152064)

        if hasattr(llama_cpp, "llama_model_n_embd_out"):
            self.n_embd = llama_cpp.llama_model_n_embd_out(self.model.model)
        elif hasattr(llama_cpp, "llama_model_n_embd"):
            self.n_embd = llama_cpp.llama_model_n_embd(self.model.model)
        else:
            self.n_embd = getattr(llm, "n_embd", 2560)

        # Enable nextn hidden-state extraction on the target model context
        set_embeddings_nextn(self.ctx_tgt.ctx, True, False)

        # Initialize native MTP draft context sharing the model and pointing ctx_other to target.
        # Check actual context length via llm.n_ctx() method or attributes.
        try:
            if callable(getattr(llm, "n_ctx", None)):
                model_ctx = int(llm.n_ctx())
            else:
                model_ctx = int(getattr(llm, "_n_ctx", getattr(llm, "n_ctx", 512)))
        except (TypeError, ValueError):
            model_ctx = 512
        self.n_ctx_dft = int(model_ctx)
        cparams_dft = llama_cpp.llama_context_default_params()
        cparams_dft.n_ctx = self.n_ctx_dft
        cparams_dft.ctx_type = getattr(llama_cpp, "LLAMA_CONTEXT_TYPE_MTP", 1)
        cparams_dft.ctx_other = self.ctx_tgt.ctx
        if hasattr(cparams_dft, "n_rs_seq"):
            cparams_dft.n_rs_seq = 8  # allows recurrent rollback for hybrid/SSM models
        self.ctx_dft = _internals.LlamaContext(model=self.model, params=cparams_dft, verbose=False)
        set_embeddings_nextn(self.ctx_dft.ctx, True, True)

        # Allocate reusable batch for MTP draft generation with retained ctypes buffer reference
        self.batch_dft = llama_cpp.llama_batch_init(self.num_pred_tokens, self.n_embd, 1)
        self._token_buffer = (llama_cpp.llama_token * self.num_pred_tokens)()
        self.batch_dft.token = self._token_buffer

        # Measurable speculative statistics
        self.proposed_tokens = 0
        self.accepted_tokens = 0
        self.rejected_tokens = 0
        self.draft_calls = 0
        self.pending_draft: List[int] = []

    def __del__(self):
        try:
            import llama_cpp
            if hasattr(self, "batch_dft") and self.batch_dft is not None:
                # Reset batch.token so C free() is not called on Python-allocated ctypes buffer
                self.batch_dft.token = None
                llama_cpp.llama_batch_free(self.batch_dft)
                self.batch_dft = None
        except Exception:
            pass

    def __call__(self, input_ids: npt.NDArray[np.intc], /, **kwargs: Any) -> npt.NDArray[np.intc]:
        if len(input_ids) == 0:
            return np.array([], dtype=np.intc)

        self.draft_calls += 1
        pos = len(input_ids) - 1
        id_last = int(input_ids[-1])

        # Retrieve the hidden state from the last token of the target context's previous batch.
        # After prompt evaluation (B > 1) or single-token generation (B = 1), the newest token's
        # NextN embedding is located at index B - 1 in the target context's output batch.
        batch_tokens = 1
        llm = self._llm_ref() if hasattr(self, "_llm_ref") and self._llm_ref is not None else None
        if llm is not None and hasattr(llm, "_batch") and hasattr(llm._batch, "batch"):
            try:
                raw_n_tok = getattr(llm._batch.batch, "n_tokens", 1)
                batch_tokens = max(1, int(raw_n_tok))
            except (TypeError, ValueError):
                batch_tokens = 1

        last_batch_idx = batch_tokens - 1
        try:
            h_ptr = get_embeddings_nextn_ith(self.ctx_tgt.ctx, last_batch_idx)
            if not h_ptr:
                # Fallback to index 0 if batch query is unaligned
                h_ptr = get_embeddings_nextn_ith(self.ctx_tgt.ctx, 0)
            if not h_ptr:
                return np.array([], dtype=np.intc)
        except Exception:
            return np.array([], dtype=np.intc)

        # Ensure draft position stays strictly within the draft context bounds
        if hasattr(self, "n_ctx_dft") and pos >= self.n_ctx_dft:
            return np.array([], dtype=np.intc)

        self.batch_dft.token[0] = id_last
        self.batch_dft.pos[0] = pos
        self.batch_dft.n_seq_id[0] = 1
        self.batch_dft.seq_id[0][0] = 0
        self.batch_dft.logits[0] = True
        self.batch_dft.n_tokens = 1

        ctypes.memmove(self.batch_dft.embd, h_ptr, self.n_embd * ctypes.sizeof(ctypes.c_float))

        import llama_cpp
        rc = llama_cpp.llama_decode(self.ctx_dft.ctx, self.batch_dft)
        if rc != 0:
            return np.array([], dtype=np.intc)

        logits = llama_cpp.llama_get_logits_ith(self.ctx_dft.ctx, 0)
        if not logits:
            return np.array([], dtype=np.intc)

        logits_arr = np.ctypeslib.as_array(logits, shape=(self.n_vocab,))
        pred_token = int(np.argmax(logits_arr))

        self.proposed_tokens += 1
        self.pending_draft = [pred_token]
        return np.array([pred_token], dtype=np.intc)

    def on_sample(self, sampled_token: int) -> None:
        """Called directly on each sampled token to verify if the draft token was accepted."""
        if self.pending_draft:
            expected = self.pending_draft.pop(0)
            if sampled_token == expected:
                self.accepted_tokens += 1
            else:
                self.rejected_tokens += 1
                self.pending_draft.clear()
                # Roll back draft context KV cache to prevent stale KV entries at discarded positions
                try:
                    llm = self._llm_ref() if hasattr(self, "_llm_ref") and self._llm_ref is not None else None
                    pos_now = getattr(llm, "n_tokens", 0) if llm is not None else 0
                    if hasattr(self.ctx_dft, "kv_cache_seq_rm"):
                        self.ctx_dft.kv_cache_seq_rm(0, pos_now, -1)
                    else:
                        import llama_cpp
                        if hasattr(llama_cpp, "llama_kv_cache_seq_rm"):
                            llama_cpp.llama_kv_cache_seq_rm(self.ctx_dft.ctx, 0, pos_now, -1)
                except Exception as e:
                    logger.debug("Could not rollback draft KV cache: %s", e)

    def reset_for_job(self) -> None:
        """Cleans draft context memory and resets statistics before a new inference request."""
        self.reset_stats()
        try:
            if hasattr(self.ctx_dft, "kv_cache_seq_rm"):
                self.ctx_dft.kv_cache_seq_rm(-1, 0, -1)
            else:
                import llama_cpp
                if hasattr(llama_cpp, "llama_kv_cache_clear"):
                    llama_cpp.llama_kv_cache_clear(self.ctx_dft.ctx)
                elif hasattr(llama_cpp, "llama_kv_cache_seq_rm"):
                    llama_cpp.llama_kv_cache_seq_rm(self.ctx_dft.ctx, -1, 0, -1)
        except Exception as e:
            logger.debug("Could not clear MTP draft KV cache: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        acc_rate = 0.0
        if self.proposed_tokens > 0:
            acc_rate = (self.accepted_tokens / self.proposed_tokens) * 100.0
        return {
            "proposed": self.proposed_tokens,
            "accepted": self.accepted_tokens,
            "rejected": self.rejected_tokens,
            "draft_calls": self.draft_calls,
            "acceptance_rate_percent": round(acc_rate, 2),
        }

    def reset_stats(self) -> None:
        self.proposed_tokens = 0
        self.accepted_tokens = 0
        self.rejected_tokens = 0
        self.draft_calls = 0
        self.pending_draft.clear()


# ============================================================================ #
# Llama Setup Helper for MTP
# ============================================================================ #

_MTP_LOAD_ENABLED = False
_MTP_RS_SEQ = 8


def patch_llama_eval_and_scores_safe() -> bool:
    """Patches llama_cpp.Llama.eval, _scores property, and reset to prevent ValueError:
    'could not broadcast input array from shape (...) into shape (0,)'
    when speculative decoding / _logits_all is enabled and prompt length or n_past
    exceeds n_batch, and avoids giant host-RAM allocations on large context windows.
    """
    try:
        import llama_cpp
        if getattr(llama_cpp.Llama, "_safe_scores_eval_patched", False):
            return True
        llama_cpp.Llama._safe_scores_eval_patched = True

        def safe_eval(self, tokens: Any):
            self._ctx.kv_cache_seq_rm(-1, self.n_tokens, -1)
            for i in range(0, len(tokens), self.n_batch):
                batch = tokens[i : min(len(tokens), i + self.n_batch)]
                n_past = self.n_tokens
                n_tokens = len(batch)
                self._batch.set_batch(
                    batch=batch, n_past=n_past, logits_all=self._logits_all
                )
                self._ctx.decode(self._batch)
                # Save tokens
                if hasattr(self, "input_ids") and self.input_ids is not None:
                    if n_past + n_tokens > len(self.input_ids):
                        new_len = max(len(self.input_ids) * 2, n_past + n_tokens)
                        self.input_ids = np.resize(self.input_ids, new_len)
                    self.input_ids[n_past : n_past + n_tokens] = batch
                # Save logits
                if self._logits_all:
                    rows = n_tokens
                    cols = getattr(self, "_n_vocab", None) or (self.n_vocab() if hasattr(self, "n_vocab") else 0)
                    raw_logits = self._ctx.get_logits()
                    if raw_logits and cols > 0:
                        logits = np.ctypeslib.as_array(
                            raw_logits, shape=(rows * cols,)
                        )
                        target_batch_cap = max(rows, getattr(self, "n_batch", 512))
                        if (
                            not hasattr(self, "scores")
                            or self.scores is None
                            or getattr(self.scores, "ndim", 0) != 2
                            or self.scores.shape[0] < rows
                            or self.scores.shape[1] != cols
                        ):
                            self.scores = np.ndarray((target_batch_cap, cols), dtype=np.single)

                        if not getattr(self, "_bounded_scores", False) and (n_past + n_tokens) <= self.scores.shape[0]:
                            self.scores[n_past : n_past + n_tokens, :].reshape(-1)[::] = logits
                        else:
                            self._bounded_scores = True
                            self.scores[:rows, :].reshape(-1)[::] = logits
                        self._last_eval_n_tokens = rows
                # Update n_tokens
                self.n_tokens += n_tokens
                self._requires_eval = False

        llama_cpp.Llama.eval = safe_eval

        def safe_scores(self) -> np.ndarray:
            if not hasattr(self, "scores") or self.scores is None:
                n_vocab = getattr(self, "_n_vocab", None) or (self.n_vocab() if hasattr(self, "n_vocab") else 0)
                return np.zeros((0, n_vocab), dtype=np.single)
            if getattr(self, "_bounded_scores", False) or self.n_tokens > len(self.scores):
                last_tokens = getattr(self, "_last_eval_n_tokens", 1)
                valid_len = max(1, min(last_tokens, len(self.scores)))
                return self.scores[:valid_len, :]
            return self.scores[: self.n_tokens, :]

        llama_cpp.Llama._scores = property(safe_scores)

        orig_reset = llama_cpp.Llama.reset
        def safe_reset(self):
            orig_reset(self)
            self._bounded_scores = False
            self._last_eval_n_tokens = 0

        llama_cpp.Llama.reset = safe_reset
        return True
    except Exception as e:
        logger.debug("Could not patch llama_cpp safe eval/scores: %s", e)
        return False


def patch_llama_for_mtp_if_needed(load_mtp: bool = True, n_rs_seq: int = 8):
    """Configures llama-cpp-python internals so models load MTP weights
    and enable recurrent state rollback snapshots.
    """
    global _MTP_LOAD_ENABLED, _MTP_RS_SEQ
    _MTP_LOAD_ENABLED = bool(load_mtp)
    _MTP_RS_SEQ = max(_MTP_RS_SEQ, n_rs_seq)

    # Always ensure safe eval and scores are patched
    patch_llama_eval_and_scores_safe()

    try:
        from llama_cpp import _internals

        if getattr(_internals.LlamaModel, "_mtp_patched", False):
            return
        _internals.LlamaModel._mtp_patched = True

        # Patch LlamaModel.__init__ to ensure load_mtp is passed to llama_model_params
        orig_model_init = _internals.LlamaModel.__init__
        def patched_model_init(self, *args, **kwargs):
            params = kwargs.get("params") if "params" in kwargs else (args[1] if len(args) > 1 else None)
            if _MTP_LOAD_ENABLED and params is not None and hasattr(params, "load_mtp"):
                params.load_mtp = True
            return orig_model_init(self, *args, **kwargs)
        _internals.LlamaModel.__init__ = patched_model_init

        # Patch LlamaContext.__init__ to set n_rs_seq for hybrid/recurrent model rollback
        orig_ctx_init = _internals.LlamaContext.__init__
        def patched_ctx_init(self, *args, **kwargs):
            params = kwargs.get("params") if "params" in kwargs else (args[1] if len(args) > 1 else None)
            if _MTP_LOAD_ENABLED and _MTP_RS_SEQ > 0 and params is not None and hasattr(params, "n_rs_seq"):
                params.n_rs_seq = max(params.n_rs_seq, _MTP_RS_SEQ)
            return orig_ctx_init(self, *args, **kwargs)
        _internals.LlamaContext.__init__ = patched_ctx_init
    except Exception as e:
        logger.debug("Could not patch llama_cpp internals for MTP: %s", e)


def attach_mtp_draft_model(llm: Any) -> Optional[MtpDraftModel]:
    """Attaches an MtpDraftModel to a loaded Llama instance if MTP is supported."""
    patch_llama_eval_and_scores_safe()
    if not are_mtp_symbols_available():
        logger.warning("llama.cpp shared library does not export native nextn symbols; disabling MTP draft model")
        return None

    try:
        draft = MtpDraftModel(llm)
        llm.draft_model = draft

        # Hook llm.sample directly so each verified draft token is accurately tracked
        orig_sample = llm.sample
        def tracking_sample(*args, **kwargs):
            tok = orig_sample(*args, **kwargs)
            draft.on_sample(tok)
            return tok
        llm.sample = tracking_sample

        return draft
    except Exception as e:
        logger.error("Failed to initialize MtpDraftModel on Llama instance: %s", e)
        return None
