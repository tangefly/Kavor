import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y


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
