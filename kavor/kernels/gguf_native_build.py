"""JIT build for the native GGUF GEMV/dequant CUDA kernels."""

import hashlib
import os
import sys
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parents[1] / "csrc" / "gguf" / "gguf_gemv.cu"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_ops = None
_failure: Exception | None = None
_loaded = False


def _use_repo_cache() -> None:
    if not (_REPO_ROOT / "setup.py").is_file():
        return
    tag = getattr(sys, "abiflags", "")
    cuda = (torch.version.cuda or "").replace(".", "")
    cache = _REPO_ROOT / ".cache" / "torch_extensions" / (
        f"py{sys.version_info.major}{sys.version_info.minor}{tag}_cu{cuda}"
    )
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(cache))


def _arch_flags() -> list[str]:
    from kavor.hardware import get_device_spec
    cc = get_device_spec().capability
    if cc is None:
        raise RuntimeError("GGUF CUDA kernels need a CUDA device")
    return [f"-gencode=arch=compute_{cc[0]}{cc[1]},code=sm_{cc[0]}{cc[1]}"]


def _name() -> str:
    from kavor.hardware import get_device_spec
    cc = get_device_spec().capability
    h = hashlib.sha256()
    h.update(_SRC.read_bytes())
    h.update(torch.__version__.encode())
    h.update((torch.version.cuda or "").encode())
    h.update(f"{cc}".encode())
    return f"kavor_gguf_{cc[0]}{cc[1]}_{h.hexdigest()[:12]}"


def load_gguf_ops():
    """Build/load the extension once; return None on failure (no CUDA/nvcc)."""
    global _ops, _failure, _loaded
    if _loaded:
        return _ops
    _loaded = True
    if os.environ.get("KAVOR_GGUF_NATIVE_DISABLE", "") not in ("", "0"):
        _failure = RuntimeError("disabled by KAVOR_GGUF_NATIVE_DISABLE")
        return None
    if not torch.cuda.is_available():
        _failure = RuntimeError("CUDA unavailable")
        return None
    try:
        from torch.utils.cpp_extension import load
        _use_repo_cache()
        verbose = os.environ.get("KAVOR_GGUF_VERBOSE", "") not in ("", "0")
        ops = load(
            name=_name(),
            sources=[str(_SRC)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math", *_arch_flags()],
            verbose=verbose,
        )
        _init_tables(ops)
        _ops = ops
    except Exception as exc:  # noqa: BLE001
        _failure = exc
        from kavor.utils.logger import logger
        logger.warning("GGUF native CUDA kernels unavailable: %s", exc)
        _ops = None
    return _ops


def _init_tables(ops) -> None:
    """Upload the gguf-py codebooks/sign tables once and hand them to the extension."""
    import numpy as np
    from gguf.quants import IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL

    def grid(cls):
        cls.init_grid()
        return np.asarray(cls.grid)

    # IQ1_S/IQ1_M: ggml GPU nibble layout: values+1 in 4-bit fields,
    # weights 0..3 in low nibbles of bytes 0..3, weights 4..7 in high nibbles.
    g1 = (grid(IQ1_S).reshape(2048, 8).astype(np.int16) + 1).astype(np.uint32)
    nib = np.zeros(2048, dtype=np.uint32)
    for j in range(4):
        nib |= g1[:, j] << (8 * j)
        nib |= g1[:, j + 4] << (8 * j + 4)

    def expand_sign_mask(b: int) -> int:
        lo = hi = 0
        for j in range(4):
            if (b >> j) & 1:
                lo |= 0xFF << (8 * j)
            if (b >> (j + 4)) & 1:
                hi |= 0xFF << (8 * j)
        return lo | (hi << 32)

    sign_masks8 = np.array(
        [expand_sign_mask(b) for b in range(256)], dtype=np.uint64)
    ksigns = IQ2_XXS.ksigns
    ksigns_masks = np.array(
        [expand_sign_mask(ksigns[i]) for i in range(128)], dtype=np.uint64)

    # IQ4_XS kvalues pair lookup: byte = two 4-bit indices -> two int8 values.
    kv = np.asarray(IQ4_NL.kvalues, dtype=np.int8).view(np.uint8).astype(np.uint16)
    iq4_lut = np.zeros(256, dtype=np.uint16)
    for b in range(256):
        iq4_lut[b] = int(kv[b & 0xF]) | (int(kv[b >> 4]) << 8)

    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda()
    ops.set_tables(
        t(nib),
        t(grid(IQ2_XXS).reshape(256, 8).astype(np.int8)),
        t(grid(IQ2_XS).reshape(512, 8).astype(np.int8)),
        t(grid(IQ2_S).reshape(1024, 8).astype(np.int8)),
        t(sign_masks8),
        t(ksigns_masks),
        t(grid(IQ3_XXS).reshape(256, 4).astype(np.int8)),
        t(grid(IQ3_S).reshape(512, 4).astype(np.int8)),
        t(iq4_lut),
    )
