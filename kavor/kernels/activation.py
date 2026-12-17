import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


@triton.jit
def _silu_mul_kernel(x_ptr, out_ptr, numel, d, BLOCK: tl.constexpr):
    """``out[t, c] = silu(x[t, c]) * x[t, c + d]`` for packed gate/up rows."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // d
    col = idx - row * d
    mask = idx < numel
    gate = tl.load(x_ptr + row * (2 * d) + col, mask=mask, other=0.0)
    up = tl.load(x_ptr + row * (2 * d) + d + col, mask=mask, other=0.0)
    g = gate.to(tl.float32)
    y = g * tl.sigmoid(g) * up.to(tl.float32)
    tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """Packed gate/up activation; fused Triton implementation on CUDA."""
    d = x.shape[-1] // 2
    if not (HAS_TRITON and x.is_cuda and x.is_contiguous()):
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
    out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
    numel = out.numel()
    if numel == 0:
        return out
    BLOCK = 1024
    grid = ((numel + BLOCK - 1) // BLOCK,)
    _silu_mul_kernel[grid](x, out, numel, d, BLOCK=BLOCK, num_warps=4)
    return out


class SiluAndMul(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return silu_and_mul(x)


@triton.jit
def _sigmoid_mul_add_kernel(
    out_ptr, shared_ptr, gate_ptr, numel, hidden_size, BLOCK: tl.constexpr,
):
    """``out += shared * sigmoid(gate)``, gate is one scalar per hidden row.

    Fuses the shared-expert gate (sigmoid + multiply) into the routed-output
    accumulation, so the MoE block needs one elementwise pass instead of three.
    Grid: (ceil(numel / BLOCK),).
    """
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < numel
    o = tl.load(out_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(shared_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + idx // hidden_size, mask=mask, other=0.0).to(tl.float32)
    y = o + s * tl.sigmoid(g)
    tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


def sigmoid_mul_add(out: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """In-place ``out += shared * sigmoid(gate)``; returns ``out``.

    ``gate`` is ``(T, 1)`` and ``shared``/``out`` are ``(T, H)``. Hot path for
    the MoE shared-expert gate; falls back to eager torch off CUDA.
    """
    if not (HAS_TRITON and out.is_cuda and out.is_contiguous()
            and shared.is_contiguous() and gate.is_contiguous()):
        return out.add_(shared * torch.sigmoid(gate))
    numel = out.numel()
    if numel == 0:
        return out
    block = 1024
    _sigmoid_mul_add_kernel[((numel + block - 1) // block,)](
        out, shared, gate, numel, out.shape[-1], BLOCK=block, num_warps=4)
    return out
