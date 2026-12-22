"""Small-batch BF16 GEMV kernels used on the decode path.

cuBLAS expands an M=1 BF16 linear into one or more kernels (a GEMV+reduce pair
or a tiny N-tile GEMM).  The small projections in the decode graph (router
gate, shared-expert gate, GDN a/b, QSA indexer) are latency/launch bound, so
these Triton kernels use small-N tensor-core dots (the same MMA accumulation
order as cuBLAS, giving bitwise-aligned outputs) and fuse projections sharing
one input to cut launches.
"""

import os

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:      # CPU-only: callers fall back to F.linear.
    HAS_TRITON = False


_DOT_BLOCK_M = 16
_DOT_BLOCK_N = 16
_DOT_BLOCK_K = 512


if HAS_TRITON:
    @triton.jit
    def _bf16_gemv_dot_kernel(
        x_ptr, w_ptr, y_ptr,
        N, K, stride_xm, stride_w,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        """y[m, n] = sum_k x[m, k] * w[n, k], one token row per program."""
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = tl.arange(0, BLOCK_M)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = on < N
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        x_row = x_ptr + row.to(tl.int64) * stride_xm
        w_rows = w_ptr + on[:, None].to(tl.int64) * stride_w
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + offs_k
            if EVEN_K:
                xv = tl.load(x_row + rk)
                wv = tl.load(w_rows + rk[None, :], mask=nm[:, None], other=0.0)
            else:
                km = rk < K
                xv = tl.load(x_row + rk, mask=km, other=0.0)
                wv = tl.load(w_rows + rk[None, :],
                             mask=nm[:, None] & km[None, :], other=0.0)
            xt = tl.broadcast_to(xv[None, :], (BLOCK_M, BLOCK_K))
            acc += tl.dot(xt, tl.trans(wv))
        y_ptrs = y_ptr + row.to(tl.int64) * N + on[None, :] + om[:, None] * 0
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty),
                 mask=(om[:, None] == 0) & nm[None, :])

    @triton.jit
    def _router_shared_gate_dot_kernel(
        x_ptr, rw_ptr, sw_ptr, logits_ptr, gate_ptr,
        E, K, stride_x, stride_rw, stride_sw,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        ROUTER_BLOCKS: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        """Fused router logits + shared-expert gate for a single token row."""
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        x_row = x_ptr + row.to(tl.int64) * stride_x
        if pid_n < ROUTER_BLOCKS:
            on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            nm = on < E
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            w_rows = rw_ptr + on[:, None].to(tl.int64) * stride_rw
            for k0 in range(0, K, BLOCK_K):
                rk = k0 + offs_k
                if EVEN_K:
                    xv = tl.load(x_row + rk)
                    wv = tl.load(w_rows + rk[None, :],
                                 mask=nm[:, None], other=0.0)
                else:
                    km = rk < K
                    xv = tl.load(x_row + rk, mask=km, other=0.0)
                    wv = tl.load(w_rows + rk[None, :],
                                 mask=nm[:, None] & km[None, :], other=0.0)
                xt = tl.broadcast_to(xv[None, :], (BLOCK_M, BLOCK_K))
                acc += tl.dot(xt, tl.trans(wv))
            y_ptrs = (logits_ptr + row.to(tl.int64) * E + on[None, :]
                      + om[:, None] * 0)
            tl.store(y_ptrs, acc.to(logits_ptr.dtype.element_ty),
                     mask=(om[:, None] == 0) & nm[None, :])
        else:
            # Shared-expert gate is a 1-row projection: only column 0 is
            # valid; masked pointer lanes reuse row 0 so loads stay in bounds.
            on = tl.arange(0, BLOCK_N)
            nm = on == 0
            zero_col = on * 0
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for k0 in range(0, K, BLOCK_K):
                rk = k0 + offs_k
                if EVEN_K:
                    xv = tl.load(x_row + rk)
                    wv = tl.load(sw_ptr + zero_col[:, None].to(tl.int64) * stride_sw
                                 + rk[None, :], mask=nm[:, None], other=0.0)
                else:
                    km = rk < K
                    xv = tl.load(x_row + rk, mask=km, other=0.0)
                    wv = tl.load(sw_ptr + zero_col[:, None].to(tl.int64) * stride_sw
                                 + rk[None, :],
                                 mask=nm[:, None] & km[None, :], other=0.0)
                xt = tl.broadcast_to(xv[None, :], (BLOCK_M, BLOCK_K))
                acc += tl.dot(xt, tl.trans(wv))
            gate_ptrs = gate_ptr + row + om[:, None] * 0 + on[None, :] * 0
            tl.store(gate_ptrs, acc.to(gate_ptr.dtype.element_ty),
                     mask=(om[:, None] == 0) & (on[None, :] == 0))


def bf16_gemv_supported(
    x: torch.Tensor, weight: torch.Tensor | None = None,
) -> bool:
    """Cheap preconditions for the M=1 decode GEMV path."""
    if not (HAS_TRITON and x.is_cuda and x.dim() == 2 and x.shape[0] == 1):
        return False
    if os.environ.get("KAVOR_DISABLE_DECODE_GEMV", "") not in ("", "0"):
        return False
    if x.dtype != torch.bfloat16 or x.stride(-1) != 1:
        return False
    if weight is not None:
        if (weight.dim() != 2 or weight.dtype != torch.bfloat16
                or not weight.is_contiguous()
                or weight.shape[1] != x.shape[1]):
            return False
    return True


def bf16_gemv_linear(
    x: torch.Tensor, weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """M=1 BF16 linear via one small-N tensor-core Triton launch."""
    assert bias is None, "bf16_gemv_linear does not support bias"
    n, k = weight.shape
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    _bf16_gemv_dot_kernel[(x.shape[0], triton.cdiv(n, _DOT_BLOCK_N))](
        x, weight, out, n, k, x.stride(0), weight.stride(0),
        BLOCK_M=_DOT_BLOCK_M, BLOCK_N=_DOT_BLOCK_N, BLOCK_K=_DOT_BLOCK_K,
        EVEN_K=(k % _DOT_BLOCK_K == 0),
        num_warps=4, num_stages=3)
    return out


def router_shared_gate_supported(
    x: torch.Tensor, router_weight: torch.Tensor,
    shared_weight: torch.Tensor,
) -> bool:
    if (os.environ.get("KAVOR_DISABLE_ROUTER_GATE_GEMV", "") not in ("", "0")
            or os.environ.get("KAVOR_DISABLE_DECODE_GEMV", "") not in ("", "0")):
        return False
    if not (HAS_TRITON and x.is_cuda and x.dim() == 2
            and 0 < x.shape[0] <= 16 and x.dtype == torch.bfloat16
            and x.stride(-1) == 1):
        return False
    if (router_weight.dim() != 2 or router_weight.dtype != torch.bfloat16
            or not router_weight.is_contiguous()
            or router_weight.shape[1] != x.shape[1]):
        return False
    return (shared_weight.dim() == 2 and shared_weight.shape[0] == 1
            and shared_weight.shape[1] == x.shape[1]
            and shared_weight.dtype == x.dtype
            and shared_weight.is_contiguous())


def moe_router_and_shared_gate(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    shared_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(router_logits [T, E], shared_gate [T, 1])`` in one launch."""
    num_tokens, k = x.shape
    num_experts = router_weight.shape[0]
    logits = torch.empty((num_tokens, num_experts), dtype=x.dtype, device=x.device)
    gate = torch.empty((num_tokens, 1), dtype=x.dtype, device=x.device)
    router_blocks = triton.cdiv(num_experts, _DOT_BLOCK_N)
    _router_shared_gate_dot_kernel[(num_tokens, router_blocks + 1)](
        x, router_weight, shared_weight, logits, gate,
        num_experts, k, x.stride(0), router_weight.stride(0),
        shared_weight.stride(0),
        BLOCK_M=_DOT_BLOCK_M, BLOCK_N=_DOT_BLOCK_N, BLOCK_K=_DOT_BLOCK_K,
        ROUTER_BLOCKS=router_blocks, EVEN_K=(k % _DOT_BLOCK_K == 0),
        num_warps=4, num_stages=3)
    return logits, gate
