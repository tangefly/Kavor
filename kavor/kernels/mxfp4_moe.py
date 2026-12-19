"""MXFP4 routed-expert MoE kernels for NemoChonk.

Packed experts store two E2M1 values per byte (low nibble = even column) and
one E8M0 scale byte per 32 columns. ``w1`` maps the latent input to the
expert intermediate (``[E, N, K/2]``), ``w2`` maps back to the latent output
(``[E, N, K/2]``), both without gate/up gating and using the clamped squared
ReLU activation.

The GPU path groups routes by expert, runs fused MXFP4 dequant + GEMM Triton
kernels for up/down, and sums the top-k latent outputs in fp32. A pure-torch
reference is kept for CPU and tests.
"""

import torch
import torch.nn.functional as F

from kavor.kernels.moe import moe_align_block_size, pick_block_m

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

MXFP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor,
                  out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize packed E2M1 weights [..., K/2] + E8M0 scales [..., K/32]."""
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    lut = MXFP4_E2M1_LUT.to(packed.device)
    # interleave even/odd columns: low nibble is the even column
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(*packed.shape[:-1], -1)
    scale_f = torch.bitwise_left_shift(
        scale.to(torch.int32), 23).view(torch.float32).repeat_interleave(32, dim=-1)
    return (vals * scale_f).to(out_dtype)


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """``relu(clamp * tanh(x / clamp))^2`` with the bf16 rounding point."""
    if clamp is None:
        return F.relu(x).square()
    c = clamp * torch.tanh(x.float() / clamp)
    c = c.to(x.dtype)
    return F.relu(c).square()


def torch_mxfp4_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    clamp: float | None,
) -> torch.Tensor:
    """Pure-torch reference: dequantize each touched expert and sum in fp32."""
    num_tokens, latent = x.shape
    num_experts = w1.shape[0]
    out = torch.zeros(num_tokens, latent, dtype=torch.float32, device=x.device)
    xf = x.float()
    for expert in range(num_experts):
        tok_idx, slot_idx = torch.where(topk_ids == expert)
        if tok_idx.numel() == 0:
            continue
        we1 = dequant_mxfp4(w1[expert].cpu(), s1[expert].cpu()).to(x.device)
        we2 = dequant_mxfp4(w2[expert].cpu(), s2[expert].cpu()).to(x.device)
        h = xf[tok_idx] @ we1.t()
        c = clamp * torch.tanh(h / clamp) if clamp is not None else h
        c = F.relu(c)
        y = (c * c) @ we2.t()
        y = y * topk_weights[tok_idx, slot_idx].float()[:, None]
        out.index_add_(0, tok_idx, y)
    return out


if HAS_TRITON:
    @triton.jit
    def _e2m1_decode(code):
        """Fast E2M1 decode via bfloat16 bit construction."""
        ci = code.to(tl.int32)
        mag = ci & 7
        # mag 0/1: 0 and 0.5; mag 2..7: 1 + (mag-2)/2 -> (mag<<6)+0x3F00.
        bits = tl.where(mag < 2, mag * 0x3F00, (mag << 6) + 0x3F00)
        bits = bits | ((ci & 8) << 12)
        return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _e8m0_decode(byte):
        """E8M0 exponent byte -> bf16 power of two (exact exponent shift)."""
        return (byte.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _mxfp4_up_kernel(
        x_ptr, sid_ptr, eid_ptr, w_ptr, s_ptr, out_ptr,
        num_tokens, N, K2, Ks, clamp,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
    ):
        # N-tile is the fastest-varying grid axis so all N tiles of one
        # expert block are scheduled together and reuse its activation rows
        # from L2 instead of re-reading them from HBM per N tile.
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        expert = tl.load(eid_ptr + pid_m)
        if expert < 0:
            return
        rows = pid_m * BM + tl.arange(0, BM)
        tok = tl.load(sid_ptr + rows)
        valid = tok < num_tokens
        tok = tl.where(valid, tok, 0).to(tl.int64)
        offs_n = pid_n * BN + tl.arange(0, BN)
        e = expert.to(tl.int64)
        N64 = N.to(tl.int64)
        K264 = K2.to(tl.int64)
        Ks64 = Ks.to(tl.int64)
        K = K2 * 2
        w_base = w_ptr + e * (N64 * K264) + offs_n[:, None].to(tl.int64) * K264
        s_base = s_ptr + e * (N64 * Ks64) + offs_n[:, None].to(tl.int64) * Ks64
        offs_k = tl.arange(0, BK)
        offs_kb = tl.arange(0, BK // 2)
        offs_ks = tl.arange(0, BK // 32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            x = tl.load(
                x_ptr + tok[:, None] * K + (k0 + offs_k)[None, :],
                mask=valid[:, None], other=0.0,
            )
            packed = tl.load(w_base + (k0 // 2 + offs_kb)[None, :])
            codes = tl.interleave(packed & 0xF, (packed >> 4) & 0xF)
            wval = _e2m1_decode(codes)
            sb = tl.load(s_base + (k0 // 32 + offs_ks)[None, :])
            scale = _e8m0_decode(sb)
            scale_exp = tl.reshape(
                tl.broadcast_to(scale[:, :, None], (BN, BK // 32, 32)),
                (BN, BK))
            w = wval * scale_exp
            acc += tl.dot(x, tl.trans(w))
        v = acc.to(tl.bfloat16).to(tl.float32)
        if HAS_CLAMP:
            c = clamp
            v = c * tl.extra.cuda.libdevice.tanh(v / c)
            v = v.to(tl.bfloat16).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = v * v
        out_ptrs = out_ptr + rows[:, None] * N + offs_n[None, :]
        tl.store(out_ptrs, y.to(tl.bfloat16), mask=valid[:, None])

    @triton.jit
    def _mxfp4_down_kernel(
        x_ptr, eid_ptr, w_ptr, s_ptr, out_ptr,
        total_rows, N, K2, Ks,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        expert = tl.load(eid_ptr + pid_m)
        if expert < 0:
            return
        rows = pid_m * BM + tl.arange(0, BM)
        mask_row = rows < total_rows
        offs_n = pid_n * BN + tl.arange(0, BN)
        e = expert.to(tl.int64)
        N64 = N.to(tl.int64)
        K264 = K2.to(tl.int64)
        Ks64 = Ks.to(tl.int64)
        K = K2 * 2
        w_base = w_ptr + e * (N64 * K264) + offs_n[:, None].to(tl.int64) * K264
        s_base = s_ptr + e * (N64 * Ks64) + offs_n[:, None].to(tl.int64) * Ks64
        offs_k = tl.arange(0, BK)
        offs_kb = tl.arange(0, BK // 2)
        offs_ks = tl.arange(0, BK // 32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            x = tl.load(
                x_ptr + rows[:, None].to(tl.int64) * K + (k0 + offs_k)[None, :],
                mask=mask_row[:, None], other=0.0,
            )
            packed = tl.load(w_base + (k0 // 2 + offs_kb)[None, :])
            codes = tl.interleave(packed & 0xF, (packed >> 4) & 0xF)
            wval = _e2m1_decode(codes)
            sb = tl.load(s_base + (k0 // 32 + offs_ks)[None, :])
            scale = _e8m0_decode(sb)
            scale_exp = tl.reshape(
                tl.broadcast_to(scale[:, :, None], (BN, BK // 32, 32)),
                (BN, BK))
            w = wval * scale_exp
            acc += tl.dot(x, tl.trans(w))
        out_ptrs = out_ptr + rows[:, None].to(tl.int64) * N + offs_n[None, :]
        tl.store(out_ptrs, acc, mask=mask_row[:, None])

    @triton.jit
    def _mxfp4_unpermute_kernel(
        slot_out_ptr, slot_rows_ptr, weights_ptr, out_ptr,
        N, BN: tl.constexpr, TOP_K: tl.constexpr,
        DIRECT: tl.constexpr = False,
    ):
        t = tl.program_id(0)
        offs = tl.program_id(1) * BN + tl.arange(0, BN)
        mask = offs < N
        acc = tl.zeros((BN,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            if DIRECT:
                row = t * TOP_K + k
            else:
                row = tl.load(slot_rows_ptr + t * TOP_K + k).to(tl.int64)
            w = tl.load(weights_ptr + t * TOP_K + k).to(tl.float32)
            v = tl.load(
                slot_out_ptr + row * N + offs, mask=mask, other=0.0,
            ).to(tl.float32)
            acc += w * v
        tl.store(out_ptr + t * N + offs, acc, mask=mask)

    @triton.jit
    def _mxfp4_route_kernel(
        x_ptr, topk_ids_ptr, w_ptr, s_ptr, out_ptr,
        N, K2, Ks, clamp,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        TOP_K: tl.constexpr, PER_ROUTE_X: tl.constexpr,
        HAS_CLAMP: tl.constexpr, OUT_BF16: tl.constexpr,
    ):
        """Single-route MXFP4 GEMM for small decode batches.

        One program computes one (token, top-k slot) route's row for a BN
        column tile. With ``PER_ROUTE_X`` the input row is the route index
        (down projection), otherwise the token index ``route // TOP_K`` (up).
        The input vector is broadcast into row 0 of the tensor-core tile.
        """
        r = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        expert = tl.load(topk_ids_ptr + r).to(tl.int64)
        if expert < 0:
            return
        if PER_ROUTE_X:
            t = r
        else:
            t = r // TOP_K
        offs_n = pid_n * BN + tl.arange(0, BN)
        N64 = N.to(tl.int64)
        K264 = K2.to(tl.int64)
        Ks64 = Ks.to(tl.int64)
        K = K2 * 2
        w_base = w_ptr + expert * (N64 * K264) + offs_n[:, None].to(tl.int64) * K264
        s_base = s_ptr + expert * (N64 * Ks64) + offs_n[:, None].to(tl.int64) * Ks64
        offs_k = tl.arange(0, BK)
        offs_kb = tl.arange(0, BK // 2)
        offs_ks = tl.arange(0, BK // 32)
        rows = tl.arange(0, BM)
        zero_mat = tl.zeros((BM, BK), dtype=tl.bfloat16)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            xvec = tl.load(x_ptr + t * K + (k0 + offs_k))
            x = tl.where(rows[:, None] == 0, xvec[None, :], zero_mat)
            packed = tl.load(w_base + (k0 // 2 + offs_kb)[None, :])
            codes = tl.interleave(packed & 0xF, (packed >> 4) & 0xF)
            wval = _e2m1_decode(codes)
            sb = tl.load(s_base + (k0 // 32 + offs_ks)[None, :])
            scale = _e8m0_decode(sb)
            scale_exp = tl.reshape(
                tl.broadcast_to(scale[:, :, None], (BN, BK // 32, 32)),
                (BN, BK))
            w = wval * scale_exp
            acc += tl.dot(x, tl.trans(w))
        v = tl.sum(acc, axis=0)
        if OUT_BF16:
            # Match the grouped up kernel's bf16 rounding point.
            v = v.to(tl.bfloat16).to(tl.float32)
            if HAS_CLAMP:
                c = clamp
                v = c * tl.extra.cuda.libdevice.tanh(v / c)
                v = v.to(tl.bfloat16).to(tl.float32)
            v = tl.maximum(v, 0.0)
            v = v * v
            tl.store(out_ptr + r * N + offs_n, v.to(tl.bfloat16))
        else:
            tl.store(out_ptr + r * N + offs_n, v)


def _pick_unpermute_bn(n: int) -> int:
    for bn in (256, 128, 64, 32, 16):
        if n % bn == 0:
            return bn
    raise ValueError(f"latent size {n} is not divisible by 16")


def mxfp4_fused_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    clamp: float | None,
) -> torch.Tensor:
    """Fused MXFP4 MoE forward; returns fp32 latent output [T, K]."""
    T = x.shape[0]
    latent = x.shape[1]
    E = w1.shape[0]
    local_inter = w1.shape[1]
    if not (HAS_TRITON and x.is_cuda and latent % 32 == 0
            and local_inter % 32 == 0):
        return torch_mxfp4_moe(x, topk_ids, topk_weights, w1, s1, w2, s2, clamp)
    top_k = topk_ids.shape[1]
    num_slots = T * top_k
    x_cont = x.contiguous()
    out = torch.empty((T, latent), dtype=torch.float32, device=x.device)
    # Small decode batches: each top-k slot maps to a single route; a direct
    # per-route kernel avoids the align/sort passes entirely and keeps CUDA
    # graph overhead low.
    if num_slots <= 64 and local_inter % 32 == 0 and latent % 32 == 0:
        BN_u = 32 if local_inter % 32 == 0 else 16
        BK_u = 128 if latent % 128 == 0 else 64 if latent % 64 == 0 else 32
        act = torch.empty((num_slots, local_inter), dtype=torch.bfloat16, device=x.device)
        ids_flat = topk_ids.reshape(-1).contiguous()
        _mxfp4_route_kernel[(num_slots, local_inter // BN_u)](
            x_cont, ids_flat, w1, s1, act,
            local_inter, w1.shape[2], s1.shape[2],
            float(clamp) if clamp is not None else 0.0,
            BM=16, BN=BN_u, BK=BK_u, TOP_K=top_k,
            PER_ROUTE_X=False, HAS_CLAMP=clamp is not None, OUT_BF16=True,
            num_warps=4, num_stages=2,
        )
        partial = torch.empty((num_slots, latent), dtype=torch.float32, device=x.device)
        BN_d = 32 if latent % 32 == 0 else 16
        BK_d = 256 if local_inter % 256 == 0 else (
            128 if local_inter % 128 == 0 else 64)
        _mxfp4_route_kernel[(num_slots, latent // BN_d)](
            act, ids_flat, w2, s2, partial,
            latent, w2.shape[2], s2.shape[2], 0.0,
            BM=16, BN=BN_d, BK=BK_d, TOP_K=top_k,
            PER_ROUTE_X=True, HAS_CLAMP=False, OUT_BF16=False,
            num_warps=4, num_stages=2,
        )
        if T > 0:
            bn_out = _pick_unpermute_bn(latent)
            _mxfp4_unpermute_kernel[(T, triton.cdiv(latent, bn_out))](
                partial, partial, topk_weights, out,
                latent, BN=bn_out, TOP_K=top_k,
                DIRECT=True, num_warps=4,
            )
        return out
    block_m = pick_block_m(num_slots)
    sorted_ids, expert_ids, slot_rows = moe_align_block_size(
        topk_ids, E, block_m)
    num_blocks = expert_ids.numel()
    total_rows = num_blocks * block_m
    act = torch.empty((total_rows, local_inter), dtype=torch.bfloat16, device=x.device)
    def pick_tiles(N, K, desired_bn, desired_bk):
        BK = desired_bk
        while BK > 32 and K % BK:
            BK //= 2
        if K % BK:
            BK = 32
        BN = desired_bn
        while BN > 16 and N % BN:
            BN //= 2
        if N % BN:
            BN = 16
        assert K % BK == 0 and N % BN == 0, (N, K)
        return BN, BK
    # Wider N tiles amortize activation loads; smaller BK on the larger
    # block_m regime trims register pressure.  All choices are bit-identical
    # to the reference accumulation order.
    desired_bn = 128
    desired_bk = 256 if block_m <= 16 else 64
    BN_u, BK_u = pick_tiles(local_inter, latent, desired_bn, desired_bk)
    num_warps = 4
    # Grid x-axis is the N tile (see kernel) for L2 activation reuse.
    _mxfp4_up_kernel[(local_inter // BN_u, num_blocks)](
        x_cont, sorted_ids, expert_ids, w1, s1, act,
        T, local_inter, w1.shape[2], s1.shape[2],
        float(clamp) if clamp is not None else 0.0,
        BM=block_m, BN=BN_u, BK=BK_u, HAS_CLAMP=clamp is not None,
        num_warps=num_warps, num_stages=2,
    )
    slot_out = torch.empty((total_rows, latent), dtype=torch.float32, device=x.device)
    BN_d, BK_d = pick_tiles(latent, local_inter, desired_bn, desired_bk)
    _mxfp4_down_kernel[(latent // BN_d, num_blocks)](
        act, expert_ids, w2, s2, slot_out,
        total_rows, latent, w2.shape[2], s2.shape[2],
        BM=block_m, BN=BN_d, BK=BK_d,
        num_warps=num_warps, num_stages=2,
    )
    if T > 0:
        bn_out = _pick_unpermute_bn(latent)
        _mxfp4_unpermute_kernel[(T, triton.cdiv(latent, bn_out))](
            slot_out, slot_rows, topk_weights, out,
            latent, BN=bn_out, TOP_K=top_k,
            DIRECT=False, num_warps=4,
        )
    return out
