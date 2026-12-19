"""Small-batch W8A16 block-INT8 GEMM for decode-time dense layers.

Dense layers in this checkpoint are BF16; for decode we attach symmetric
per-128x128-block INT8 copies (1 byte/weight, ~0.4% max block-relative error
vs ~2.5% for E4M3) to halve weight bandwidth while staying near-lossless.
Activations stay BF16.
Tuned tile shapes for M <= 64 (decode CUDA graphs) on Ada:
  * M <= 16: BM=16, BN=32 (BN=64 for very wide output heads)
  * M <= 32: BM=16, BN=64
  * M <= 64: BM=32, BN=64
Each tile lies inside one 128-row scale block, so a single fp32 scale scalar
multiplies the partial product per K block. Keeps the original BF16 weights
for prefill; this path is only used when the model's decode copy is active.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _w8a16_decode_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_sn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    OUT_FP32: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m[:, None] < M
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] + offs_n[None, :] * stride_wn
    n_block = (pid_n * BLOCK_N) // 128
    s_row = s_ptr + n_block * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs).to(tl.bfloat16)
        scale = tl.load(s_row + (k0 // BLOCK_K)).to(tl.float32)
        acc += tl.dot(x, w) * scale
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    if OUT_FP32:
        tl.store(y_ptrs, acc, mask=m_mask)
    else:
        tl.store(y_ptrs, acc.to(tl.bfloat16), mask=m_mask)


def decode_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """x [..., K] bf16 @ (W_fp8 * scale)^T -> bf16 (bias optional)."""
    orig_shape = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    n = weight.shape[0]
    assert weight.dtype == torch.int8 and weight.is_contiguous()
    assert weight.shape[1] == k and scale.shape == (n // 128, k // 128)
    if m <= 16:
        block_m = 16
        block_n = 64 if n >= 8192 else 32
    elif m <= 32:
        block_m = 16
        block_n = 64
    else:
        block_m = 32
        block_n = 64
    out_fp32 = out_dtype is torch.float32
    out = torch.empty((m, n), dtype=(torch.float32 if out_fp32 else torch.bfloat16),
                      device=x.device)
    grid = (triton.cdiv(m, block_m), n // block_n)
    _w8a16_decode_gemm_kernel[grid](
        x2, weight, scale, out,
        m, n, k,
        x2.stride(0), weight.stride(0), scale.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128,
        OUT_FP32=out_fp32,
        num_warps=4, num_stages=3)
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape, n)


@triton.jit
def _w8a16_block128_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_sn, stride_ym,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    OUT_FP32: tl.constexpr,
):
    """Large-M W8A16 path for 128x128 blockwise INT8 weights."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[:, None] < N
    x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]
    n_block = (pid_n * BLOCK_N) // 128
    s_row = s_ptr + n_block.to(tl.int64) * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs, mask=n_mask, other=0).to(tl.bfloat16)
        scale = tl.load(s_row + k0 // 128).to(tl.float32)
        acc += tl.dot(x, tl.trans(w)) * scale
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    y_ptrs = y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if OUT_FP32:
        tl.store(y_ptrs, acc, mask=m_mask & (offs_n[None, :] < N))
    else:
        tl.store(y_ptrs, acc.to(tl.bfloat16), mask=m_mask & (offs_n[None, :] < N))


def int8_w8a16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Block-INT8 weight x BF16 activation linear (decode + prefill)."""
    orig_shape = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    n = weight.shape[0]
    out_fp32 = out_dtype is torch.float32
    if m == 0:
        dt = torch.float32 if out_fp32 else x.dtype
        return torch.empty((*orig_shape, n), dtype=dt, device=x.device)
    if m <= 64:
        return decode_fp8_linear(x2, weight, scale, bias, out_dtype=out_dtype).view(
            *orig_shape, n)
    assert weight.dtype == torch.int8 and weight.is_contiguous()
    assert scale.shape == (n // 128, k // 128), (scale.shape, n, k)
    assert n % 64 == 0 and k % 128 == 0
    BLOCK_M, BLOCK_K = 64, 128
    BLOCK_N = 128 if n >= 4096 else 64
    while BLOCK_N > 64 and n % BLOCK_N:
        BLOCK_N //= 2
    out = torch.empty(
        (m, n), dtype=(torch.float32 if out_fp32 else x.dtype), device=x.device)
    grid = (triton.cdiv(m, BLOCK_M), n // BLOCK_N)
    _w8a16_block128_gemm_kernel[grid](
        x2, weight, scale, out,
        m, n, k,
        x2.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        OUT_FP32=out_fp32, num_warps=4, num_stages=2)
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape, n)
