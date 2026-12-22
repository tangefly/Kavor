"""Python side of the native GGUF low-bit CUDA kernels (build, scratch, dispatch)."""

import torch
import torch.nn.functional as F

from kavor.kernels.gguf_native_build import load_gguf_ops

_ops = None
_checked = False
_scratch_cache: dict[tuple, torch.Tensor] = {}


def warm_gguf_ops():
    """Build/load the extension once (called during model prepare)."""
    global _ops, _checked
    if not _checked:
        _checked = True
        _ops = load_gguf_ops()
    return _ops


def _require_ops():
    ops = warm_gguf_ops()
    if ops is None:
        raise RuntimeError(
            "GGUF native CUDA kernels are unavailable (need CUDA + nvcc)")
    return ops


def ensure_gguf_scratch(device: torch.device, numel: int) -> torch.Tensor:
    key = (device.type, device.index)
    buf = _scratch_cache.get(key)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.bfloat16, device=device)
        _scratch_cache[key] = buf
    return buf


def gguf_gemv(x: torch.Tensor, weight: torch.Tensor, qtype_id: int, bias=None):
    return _require_ops().gemv(x, weight, qtype_id, bias)


def gguf_dequant(weight: torch.Tensor, out: torch.Tensor, qtype_id: int) -> None:
    _require_ops().dequant(weight, out, qtype_id)


def gguf_linear(x2: torch.Tensor, weight: torch.Tensor, bias, block: int,
                type_size: int, qtype_id: int, m: int) -> torch.Tensor:
    """x2 [m, K] bf16 @ packed weight [N, row_bytes] -> [m, N] bf16."""
    ops = _require_ops()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if m == 1:
        return ops.gemv(x2, weight, qtype_id, bias)
    n, row_bytes = weight.shape
    k = row_bytes // type_size * block
    scratch = ensure_gguf_scratch(weight.device, n * k)
    out_w = scratch[: n * k].view(n, k)
    ops.dequant(weight, out_w, qtype_id)
    return F.linear(x2, out_w, bias)


def quant_q8(x: torch.Tensor, perm: torch.Tensor | None = None):
    """Quantize bf16 activations [M, K] to int8 + per-32 scales.

    With `perm`, gathers x[:, perm] directly during quantization.
    """
    ops = _require_ops()
    if perm is not None:
        return ops.quant_q8_perm(x, perm)
    return ops.quant_q8(x)


def gemv_dp4a(xq, xs, weight: torch.Tensor, qtype_id: int, bias=None):
    return _require_ops().gemv_dp4a(xq, xs, weight, qtype_id, bias)


def gemv_dp4a_batched(xq, xs, weight: torch.Tensor, qtype_id: int, bias, m: int):
    return _require_ops().gemv_dp4a_batched(xq, xs, weight, qtype_id, bias, m)


def gemv_q3k(xq, xs, weight: torch.Tensor, bias=None, m: int = 1):
    return _require_ops().gemv_q3k(xq, xs, weight, bias, m)
