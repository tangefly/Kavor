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

from kavor.kernels.device_configs import decode_gemm_config


@triton.jit
def _w8a16_decode_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_sn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    OUT_FP32: tl.constexpr = False,
    output_token_ids=None,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if output_token_ids is not None:
        if tl.load(output_token_ids + pid_n * BLOCK_N) < 0:
            return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m[:, None] < M
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] + offs_n[None, :] * stride_wn
    n_block = (pid_n * BLOCK_N) // 128
    s_row = s_ptr + n_block * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # Weight scales are 128x128 blocks.  Keep BLOCK_K >= 128 for wide
    # memory loads, but consume one 128-wide block (and its scale) at a time
    # so BLOCK_K=256 does not reuse the first block's scale for the second.
    SUB: tl.constexpr = 128
    NSUB: tl.constexpr = BLOCK_K // SUB
    for k0 in range(0, K, BLOCK_K):
        for j in tl.static_range(NSUB):
            kk = k0 + j * SUB
            x = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
                + (kk + tl.arange(0, SUB))[None, :],
                mask=m_mask, other=0.0)
            w = tl.load(
                w_ptr + (kk + tl.arange(0, SUB))[:, None]
                + offs_n[None, :].to(tl.int64) * stride_wn).to(tl.bfloat16)
            scale = tl.load(s_row + (kk // SUB)).to(tl.float32)
            acc += tl.dot(x, w) * scale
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
    out: torch.Tensor | None = None,
    *,
    output_token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the block-INT8 projection to a small BF16 input batch.

    When given, negative token IDs mark whole 128-column blocks whose output
    is unused. These blocks are skipped and their output is undefined.
    """
    orig_shape = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    n = weight.shape[0]
    assert weight.dtype == torch.int8 and weight.is_contiguous()
    assert weight.shape[1] == k and scale.shape == (n // 128, k // 128)
    cfg = decode_gemm_config(m, n, k)
    block_m, block_n = cfg.block_m, cfg.block_n
    out_fp32 = out_dtype is torch.float32
    if out is None:
        out = torch.empty((m, n), dtype=(torch.float32 if out_fp32 else torch.bfloat16),
                          device=x.device)
    else:
        want_dtype = torch.float32 if out_fp32 else torch.bfloat16
        assert out.shape == (m, n) and out.dtype == want_dtype and out.is_contiguous()
    grid = (triton.cdiv(m, block_m), n // block_n)
    _w8a16_decode_gemm_kernel[grid](
        x2, weight, scale, out,
        m, n, k,
        x2.stride(0), weight.stride(0), scale.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=cfg.block_k,
        OUT_FP32=out_fp32, output_token_ids=output_token_ids,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape, n)


@triton.jit
def _w8a16_decode_gemm_tail_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    tail_w_ptr, tail_y_ptr, tail_n,
    M, N, K,
    stride_xm, stride_wn, stride_sn,
    stride_tw, stride_tym,
    MAIN_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """INT8 block-weight GEMM plus a BF16 tail projection in one launch.

    Decode layers often have a large quantized projection and a small bf16
    projection consuming the same activation (GDN qkv+z + a/b, QSA qkv +
    indexer).  Appending the bf16 rows as extra grid columns keeps the two
    projections concurrent and removes a serialized launch.  The tail uses
    128-wide sequential tensor-core dots, matching cuBLAS/GEMM accumulation.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m[:, None] < M
    if pid_n >= MAIN_TILES:
        tpid = pid_n - MAIN_TILES
        offs_tn = tpid * BLOCK_N + tl.arange(0, BLOCK_N)
        tn_mask = offs_tn < tail_n
        acc_t = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        SUB: tl.constexpr = 128
        offs_ks = tl.arange(0, SUB)
        for kk in range(0, K, SUB):
            rk = kk + offs_ks
            xt = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + rk[None, :],
                mask=m_mask, other=0.0)
            wt = tl.load(
                tail_w_ptr + offs_tn[:, None].to(tl.int64) * stride_tw + rk[None, :],
                mask=tn_mask[:, None], other=0.0)
            acc_t += tl.dot(xt, tl.trans(wt))
        yt_ptrs = (tail_y_ptr
                   + offs_m[:, None].to(tl.int64) * stride_tym + offs_tn[None, :])
        tl.store(yt_ptrs, acc_t.to(tail_y_ptr.dtype.element_ty),
                 mask=m_mask & tn_mask[None, :])
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_block = (pid_n * BLOCK_N) // 128
    s_row = s_ptr + n_block.to(tl.int64) * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    SUB: tl.constexpr = 128
    NSUB: tl.constexpr = BLOCK_K // SUB
    for k0 in range(0, K, BLOCK_K):
        for j in tl.static_range(NSUB):
            kk = k0 + j * SUB
            rk = kk + tl.arange(0, SUB)
            x = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + rk[None, :],
                mask=m_mask, other=0.0)
            w = tl.load(
                w_ptr + rk[:, None] + offs_n[None, :].to(tl.int64) * stride_wn
            ).to(tl.bfloat16)
            acc += tl.dot(x, w) * tl.load(s_row + (kk // SUB)).to(tl.float32)
    y_ptrs = y_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(tl.bfloat16), mask=m_mask)


def decode_fp8_linear_tail(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    tail_weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``decode_fp8_linear`` + bf16 tail projection (M <= 64)."""
    assert bias is None
    orig_shape = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    n = weight.shape[0]
    tail_n = tail_weight.shape[0]
    assert weight.dtype == torch.int8 and weight.is_contiguous()
    assert weight.shape[1] == k and scale.shape == (n // 128, k // 128)
    assert (tail_weight.dtype == torch.bfloat16 and tail_weight.is_contiguous()
            and tail_weight.dim() == 2 and tail_weight.shape[1] == k)
    cfg = decode_gemm_config(m, n, k)
    block_m, block_n = cfg.block_m, cfg.block_n
    assert n % block_n == 0 and tail_n % block_n == 0, (n, tail_n, block_n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out_tail = torch.empty((m, tail_n), dtype=torch.bfloat16, device=x.device)
    main_tiles = n // block_n
    grid = (triton.cdiv(m, block_m), main_tiles + tail_n // block_n)
    _w8a16_decode_gemm_tail_kernel[grid](
        x2, weight, scale, out,
        tail_weight, out_tail, tail_n,
        m, n, k,
        x2.stride(0), weight.stride(0), scale.stride(0),
        tail_weight.stride(0), out_tail.stride(0),
        MAIN_TILES=main_tiles,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=cfg.block_k,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    return out.view(*orig_shape, n), out_tail.view(*orig_shape, tail_n)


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
    out: torch.Tensor | None = None,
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
        return decode_fp8_linear(
            x2, weight, scale, bias, out_dtype=out_dtype, out=out).view(
                *orig_shape, n)
    if out is not None:
        raise ValueError("out= is only supported for the decode (M <= 64) path")
    assert weight.dtype == torch.int8 and weight.is_contiguous()
    assert scale.shape == (n // 128, k // 128), (scale.shape, n, k)
    assert n % 64 == 0 and k % 128 == 0
    if m >= 1024 and n % 128 == 0:
        # Large-M prefill: wider M tile + 3 stages keep the tensor cores fed
        # (~247 TFLOPS vs ~232 TFLOPS on the NemoChonk GDP projection).
        BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 128
        num_warps, num_stages = 8, 3
    else:
        BLOCK_M, BLOCK_K = 64, 128
        BLOCK_N = 128 if n >= 4096 else 64
        while BLOCK_N > 64 and n % BLOCK_N:
            BLOCK_N //= 2
        num_warps, num_stages = 4, 2
    out = torch.empty(
        (m, n), dtype=(torch.float32 if out_fp32 else x.dtype), device=x.device)
    grid = (triton.cdiv(m, BLOCK_M), n // BLOCK_N)
    _w8a16_block128_gemm_kernel[grid](
        x2, weight, scale, out,
        m, n, k,
        x2.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        OUT_FP32=out_fp32, num_warps=num_warps, num_stages=num_stages)
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape, n)
