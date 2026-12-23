"""MXFP8 (E4M3 values + E8M0 per-32-column block scales) linear kernels.

This is the trunk weight format of the NemoChonk / Mistral 5 checkpoints:
``weight`` is ``float8_e4m3fn`` [N, K] and ``weight_scale`` is a uint8 E8M0
exponent [N, K // 32] (one power-of-two scale per 32 consecutive weights in
each output row, matching the checkpoint's ``qscale_weight`` tensors).

The W8A16 kernel dequantizes each weight tile in registers:
``w_bf16 = w_fp8 * 2**(exponent - 127)`` (exact: E4M3 has 3 mantissa bits and
the scale is a power of two) and runs a BF16 tensor-core GEMM with fp32
accumulation. Activations stay BF16, so the result is at least as precise as
the checkpoint's MXFP8 weight + dynamic MXFP8 activation reference.
"""

import torch
import torch.nn.functional as F

from kavor.hardware import get_device_spec
from kavor.kernels.device_configs import mxfp8_tile_config

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    HAS_TRITON = False


FP8_MAX = 448.0


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, qscale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight with its checkpoint FP32 power-of-two scale.

    Matches the reference ``quantize_weight_to_mxfp8``: divide by the 1x32
    block scale in fp32, clamp to E4M3 range and convert with round-to-nearest.
    Returns ``(weight_fp8 [N, K], scale_e8m0 [N, K // 32] uint8)``.
    """
    assert weight.dim() == 2, weight.shape
    n, k = weight.shape
    assert k % 32 == 0, (n, k)
    scale = qscale.to(device=weight.device, dtype=torch.float32).contiguous()
    assert scale.shape == (n, k // 32), (scale.shape, weight.shape)
    bits = scale.view(torch.int32)
    e8m0 = ((bits >> 23) & 0xFF).to(torch.uint8)
    wf = weight.float().contiguous()
    scaled = wf.view(n, k // 32, 32) / scale.unsqueeze(-1)
    qweight = scaled.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(n, k)
    return qweight.contiguous(), e8m0.contiguous()


def dequantize_mxfp8_weight(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize MXFP8 weight/scale to BF16 (exact for power-of-two scales)."""
    n, k = weight.shape
    assert k % 32 == 0 and scale.shape == (n, k // 32)
    sf = (scale.to(torch.int32) << 23).view(torch.float32)
    w = weight.float().view(n, k // 32, 32) * sf.unsqueeze(-1)
    return w.view(n, k).to(torch.bfloat16)


if HAS_TRITON:
    @triton.jit
    def _mxfp8_w8a16_kernel(
        x_ptr, w_ptr, s_ptr, bias_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_wn, stride_sn, stride_ym,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_CLAMP: tl.constexpr,
        clamp, inv_clamp,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        n_mask = offs_n < N
        offs_s = tl.arange(0, BLOCK_K // 32)

        x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
        w_ptrs = (
            w_ptr
            + offs_n[:, None].to(tl.int64) * stride_wn
            + offs_k[None, :]
        )
        s_ptrs = (
            s_ptr
            + offs_n[:, None].to(tl.int64) * stride_sn
            + offs_s[None, :]
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
            w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
            sb = tl.load(s_ptrs, mask=n_mask[:, None], other=0)
            # E8M0 exponent byte -> exact BF16 power of two.  E4M3 values are
            # exact in BF16 too, so the BF16 product matches the FP32 path.
            sf = (sb.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
            sf_exp = tl.reshape(
                tl.broadcast_to(sf[:, :, None], (BLOCK_N, BLOCK_K // 32, 32)),
                (BLOCK_N, BLOCK_K),
            )
            w_bf = w.to(tl.bfloat16) * sf_exp
            acc += tl.dot(x, tl.trans(w_bf))
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
            s_ptrs += BLOCK_K // 32

        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc += b[None, :]
        if HAS_CLAMP:
            # Match the reference clamped squared-ReLU rounding: round the GEMM
            # output to BF16, apply the clamp/tanh in fp32, store BF16.
            v = acc.to(tl.bfloat16).to(tl.float32)
            v = clamp * tl.extra.cuda.libdevice.tanh(v * inv_clamp)
            v = tl.maximum(v, 0.0)
            out = (v * v).to(y_ptr.dtype.element_ty)
        else:
            out = acc.to(y_ptr.dtype.element_ty)
        y_ptrs = y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
        tl.store(
            y_ptrs, out,
            mask=m_mask[:, None] & n_mask[None, :],
        )


if HAS_TRITON:
    @triton.jit
    def _mxfp8_f16_kernel(
        x_ptr, w_ptr, s_ptr, bias_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_wn, stride_sn, stride_ym,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_CLAMP: tl.constexpr,
        clamp, inv_clamp,
    ):
        """FP16-activation MXFP8 W8A16 kernel for decode (M <= 16).

        E4M3 values convert exactly to FP16 and the BF16 activations of the
        normalized decode layers fit FP16 exactly, so running the dot in FP16
        removes Triton's FP8->FP16->BF16 double conversion (about 1.5 extra
        instructions per weight in the BF16 kernel).  The E8M0 scale is
        converted to FP16 and folded into the weight tile; the accumulator
        stays FP32.  Measured 15-25% faster on the decode shapes.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        offs_s = tl.arange(0, BLOCK_K // 32)
        m_mask = offs_m < M
        n_mask = offs_n < N
        x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
        w_ptrs = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]
        s_ptrs = s_ptr + offs_n[:, None].to(tl.int64) * stride_sn + offs_s[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float16)
            w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float16)
            sb = tl.load(s_ptrs, mask=n_mask[:, None], other=0)
            sf = (sb.to(tl.uint32) << 23).to(tl.float32, bitcast=True).to(
                tl.float16)
            sf_exp = tl.reshape(
                tl.broadcast_to(sf[:, :, None], (BLOCK_N, BLOCK_K // 32, 32)),
                (BLOCK_N, BLOCK_K))
            w = w * sf_exp
            acc += tl.dot(x, tl.trans(w))
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
            s_ptrs += BLOCK_K // 32
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc += b[None, :]
        if HAS_CLAMP:
            v = acc.to(tl.bfloat16).to(tl.float32)
            v = clamp * tl.extra.cuda.libdevice.tanh(v * inv_clamp)
            v = tl.maximum(v, 0.0)
            out = (v * v).to(y_ptr.dtype.element_ty)
        else:
            out = acc.to(y_ptr.dtype.element_ty)
        y_ptrs = y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
        tl.store(y_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


def _pick_mxfp8_tile(M: int, N: int, K: int):
    """Tile heuristic selected by the active device profile (Ada/Hopper/...)."""
    return mxfp8_tile_config(M, N, K)


def _pick_mxfp8_f16_tile(M: int, N: int, K: int) -> tuple[int, int, int, int, int]:
    """Decode-size tile config for the FP16-activation MXFP8 kernel."""
    if K % 512 == 0 and K >= 4096:
        bn, bk, warps, stages = 16, 512, 2, 3
    elif N <= 512:
        if K % 512 == 0:
            bn, bk, warps, stages = 16, 512, 2, 3
        elif K % 256 == 0:
            bn, bk, warps, stages = 16, 256, 2, 3
        else:
            bn, bk, warps, stages = 16, 128, 2, 3
    elif N >= 8192:
        bn, bk, warps, stages = 64, 128, 2, 4
    elif K % 256 == 0:
        bn, bk, warps, stages = 32, 256, 2, 3
    elif K % 128 == 0:
        bn, bk, warps, stages = 32, 128, 2, 3
    else:
        bn, bk, warps, stages = 32, 64, 2, 3
    while bn > 16 and N % bn:
        bn //= 2
    while bk > 32 and (K % bk or bk > K):
        bk //= 2
    return 16, bn, bk, warps, stages


def _clamped_relu2_torch(x: torch.Tensor, clamp: float) -> torch.Tensor:
    v = clamp * torch.tanh(x.float() / clamp)
    return F.relu(v).square().to(x.dtype)


def mxfp8_w8a16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    clamp: float | None = None,
) -> torch.Tensor:
    """x [..., K] bf16 @ (MXFP8 weight * E8M0 scale)^T -> bf16.

    When ``clamp`` is set, the output applies the NemoChonk dense/shared-expert
    activation ``relu(clamp * tanh(x / clamp))^2`` with the reference BF16
    rounding point, fused into the GEMM epilogue.
    """
    assert weight.dim() == 2 and weight.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.uint8
    N, K = weight.shape
    assert scale.shape == (N, K // 32), (scale.shape, weight.shape)
    assert x.shape[-1] == K, (x.shape, weight.shape)
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    if M == 0:
        return torch.empty((*orig_shape, N), dtype=x.dtype, device=x.device)
    if not (HAS_TRITON and x.is_cuda) or x2.dtype != torch.bfloat16:
        w = dequantize_mxfp8_weight(
            weight.to(x.device), scale.to(x.device))
        out = F.linear(
            x2.float(), w.float(), bias.float() if bias is not None else None)
        out = out.to(x.dtype)
        if clamp is not None:
            out = _clamped_relu2_torch(out, clamp)
        return out.view(*orig_shape, N)

    assert K % 32 == 0
    use_f16 = M <= 16 and get_device_spec(x.device).is_hopper
    if use_f16:
        BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages = (
            _pick_mxfp8_f16_tile(M, N, K))
    else:
        BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages = (
            _pick_mxfp8_tile(M, N, K))
    if K % BLOCK_K:
        w = dequantize_mxfp8_weight(weight, scale)
        out = F.linear(
            x2.float(), w.float(), bias.float() if bias is not None else None)
        out = out.to(x.dtype)
        if clamp is not None:
            out = _clamped_relu2_torch(out, clamp)
        return out.view(*orig_shape, N)

    w = weight.contiguous()
    s = scale.contiguous()
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    kernel = _mxfp8_f16_kernel if use_f16 else _mxfp8_w8a16_kernel
    kernel[grid](
        x2, w, s, bias if bias is not None else x2, out,
        M, N, K,
        x2.stride(0), w.stride(0), s.stride(0), out.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        HAS_BIAS=bias is not None, HAS_CLAMP=clamp is not None,
        clamp=float(clamp) if clamp is not None else 0.0,
        inv_clamp=1.0 / float(clamp) if clamp is not None else 0.0,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out.view(*orig_shape, N)
