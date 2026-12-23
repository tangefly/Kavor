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

from time import perf_counter

import os

import torch
import torch.nn.functional as F

from kavor.hardware import get_device_spec
from kavor.kernels.moe import (
    build_host_moe_alignment,
    moe_align_block_size,
    pick_block_m,
)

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
    expert_slot_map: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> torch.Tensor:
    """Pure-torch reference: dequantize each touched expert and sum in fp32.

    With ``expert_slot_map`` the packed tensors hold S GPU cache slots and the
    map translates expert id -> slot (``-1`` skips the expert).
    """
    num_tokens, latent = x.shape
    slot_count = w1.shape[0]
    if expert_slot_map is not None:
        slot_ids = expert_slot_map.detach().to("cpu").reshape(-1).tolist()
        num_experts = int(num_experts) if num_experts is not None else len(slot_ids)
    else:
        slot_ids = list(range(int(num_experts) if num_experts is not None else slot_count))
        num_experts = len(slot_ids)
    out = torch.zeros(num_tokens, latent, dtype=torch.float32, device=x.device)
    xf = x.float()
    for expert in range(num_experts):
        slot = slot_ids[expert]
        if slot < 0:
            continue
        tok_idx, slot_idx = torch.where(topk_ids == expert)
        if tok_idx.numel() == 0:
            continue
        we1 = dequant_mxfp4(w1[slot].cpu(), s1[slot].cpu()).to(x.device)
        we2 = dequant_mxfp4(w2[slot].cpu(), s2[slot].cpu()).to(x.device)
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
    def _e8m0_decode_fp16(byte):
        """E8M0 exponent byte -> fp16 power of two (via exact fp32 bitcast)."""
        return (byte.to(tl.uint32) << 23).to(tl.float32, bitcast=True).to(
            tl.float16)

    @triton.jit
    def _e2m1_decode_fp16(packed):
        """[BN, K/2] uint8 packed E2M1 -> [BN, K] fp16 values.

        Low nibble = even column, high nibble = odd column.  The nibble ->
        fp16 high-byte table is applied with ``prmt`` (8-entry table split
        across its two source registers); the selector packs both nibble
        magnitudes into one word with multiply+mask, and the sign bits are
        moved to bit 15/31 with one multiply+mask.  The asm returns the two
        fp16 lanes directly ("=h,=h") and ``join+reshape`` keeps them in the
        thread-local order without Triton's byte-unpack/interleave shuffles
        (measured ~1.9x faster than the original bit-field decode).
        """
        lo, hi = tl.inline_asm_elementwise(
            asm="""
            {
              .reg .b32 t, sel, sgn, r;
              .reg .b16 l, h;
              and.b32 t, $2, 0x77;
              mul.lo.u32 sel, t, 0x110;
              and.b32 sel, sel, 0x7070;
              prmt.b32 t, 0x3E3C3800, 0x46444240, sel;
              mul.lo.u32 sgn, $2, 0x01001000;
              lop3.b32 r, t, sgn, 0x80008000, 0xF8;
              mov.b32 {l, h}, r;
              mov.b16 $0, l;
              mov.b16 $1, h;
            }
            """,
            constraints="=h,=h,r",
            args=[packed.to(tl.uint32)],
            dtype=(tl.float16, tl.float16), is_pure=True, pack=1)
        return tl.reshape(tl.join(lo, hi),
                          (packed.shape[0], packed.shape[1] * 2))

    @triton.jit
    def _unpack_packed_nibbles(words, BN: tl.constexpr, W: tl.constexpr):
        """Unpack 32-bit little-endian MXFP4 words to [BN, W*8] nibble codes.

        byte b holds even column (low nibble) then odd column (high nibble).
        Permute/reshape keeps the exact column order of the byte kernel while
        letting the compiler emit wide 32-bit loads from dynamic pointers.
        """
        s0 = (words >> 0) & 0xF
        s1 = (words >> 4) & 0xF
        s2 = (words >> 8) & 0xF
        s3 = (words >> 12) & 0xF
        s4 = (words >> 16) & 0xF
        s5 = (words >> 20) & 0xF
        s6 = (words >> 24) & 0xF
        s7 = (words >> 28) & 0xF
        j0 = tl.join(s0, s1)
        j1 = tl.join(s2, s3)
        j2 = tl.join(s4, s5)
        j3 = tl.join(s6, s7)
        g0 = tl.permute(tl.join(j0, j1), (0, 1, 3, 2)).reshape(BN, W, 4)
        g1 = tl.permute(tl.join(j2, j3), (0, 1, 3, 2)).reshape(BN, W, 4)
        return tl.permute(tl.join(g0, g1), (0, 1, 3, 2)).reshape(BN, W * 8)

    @triton.jit
    def _mxfp4_up_kernel(
        x_ptr, sid_ptr, eid_ptr, slot_ptr, w_ptr, s_ptr, out_ptr,
        num_tokens, N, K2, Ks, clamp,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        HAS_CLAMP: tl.constexpr, HAS_SLOT_MAP: tl.constexpr,
        HAS_PTR_TABLE: tl.constexpr = False,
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
        N64 = N.to(tl.int64)
        K264 = K2.to(tl.int64)
        Ks64 = Ks.to(tl.int64)
        K = K2 * 2
        if HAS_PTR_TABLE:
            wp = tl.load(w_ptr + expert)
            sp = tl.load(s_ptr + expert)
            if wp == 0 or sp == 0:
                return
            w_base = wp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * K264
            s_base = sp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * Ks64
        else:
            if HAS_SLOT_MAP:
                slot = tl.load(slot_ptr + expert)
                if slot < 0:
                    return
            else:
                slot = expert
            e = slot.to(tl.int64)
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
            ).to(tl.float16)
            packed = tl.load(w_base + (k0 // 2 + offs_kb)[None, :])
            wval = _e2m1_decode_fp16(packed)
            sb = tl.load(s_base + (k0 // 32 + offs_ks)[None, :])
            scale = _e8m0_decode_fp16(sb)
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
        x_ptr, eid_ptr, slot_ptr, w_ptr, s_ptr, out_ptr,
        total_rows, N, K2, Ks,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        HAS_SLOT_MAP: tl.constexpr,
        HAS_PTR_TABLE: tl.constexpr = False,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        expert = tl.load(eid_ptr + pid_m)
        if expert < 0:
            return
        rows = pid_m * BM + tl.arange(0, BM)
        mask_row = rows < total_rows
        offs_n = pid_n * BN + tl.arange(0, BN)
        N64 = N.to(tl.int64)
        K264 = K2.to(tl.int64)
        Ks64 = Ks.to(tl.int64)
        K = K2 * 2
        if HAS_PTR_TABLE:
            wp = tl.load(w_ptr + expert)
            sp = tl.load(s_ptr + expert)
            if wp == 0 or sp == 0:
                return
            w_base = wp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * K264
            s_base = sp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * Ks64
        else:
            if HAS_SLOT_MAP:
                slot = tl.load(slot_ptr + expert)
                if slot < 0:
                    return
            else:
                slot = expert
            e = slot.to(tl.int64)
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
            ).to(tl.float16)
            packed = tl.load(w_base + (k0 // 2 + offs_kb)[None, :])
            wval = _e2m1_decode_fp16(packed)
            sb = tl.load(s_base + (k0 // 32 + offs_ks)[None, :])
            scale = _e8m0_decode_fp16(sb)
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
    def _mxfp4_heat_kernel(
        topk_ids_ptr, heat_ptr, n_slots, num_experts,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_slots
        e = tl.load(topk_ids_ptr + offs, mask=mask, other=0)
        ok = mask & (e >= 0) & (e < num_experts)
        e = tl.where(ok, e, 0)
        tl.atomic_add(heat_ptr + e, 1.0, mask=ok)

    @triton.jit
    def _mxfp4_route_fma_kernel(
        x_ptr, ids_ptr, slot_ptr, w_ptr, s_ptr, out_ptr,
        N, K2, Ks, clamp,
        BN: tl.constexpr, BK: tl.constexpr,
        TOP_K: tl.constexpr, PER_ROUTE_X: tl.constexpr,
        HAS_CLAMP: tl.constexpr, OUT_BF16: tl.constexpr,
        HAS_SLOT_MAP: tl.constexpr,
        HAS_PTR_TABLE: tl.constexpr = False,
    ):
        """Single-route MXFP4 GEMV for small decode batches.

        Same route mapping as ``_mxfp4_route_kernel`` but accumulates the
        single active input row with FMA instead of a 16-row tensor-core dot,
        which avoids the 15/16 wasted MMA rows and the shared-memory operand
        staging.  The FP4 decode still uses the ``prmt`` table; measured
        ~20% faster than the tensor-core route kernel on H100 decode.
        """
        r = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        expert = tl.load(ids_ptr + r).to(tl.int64)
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
        if HAS_PTR_TABLE:
            wp = tl.load(w_ptr + expert)
            sp = tl.load(s_ptr + expert)
            if wp == 0 or sp == 0:
                return
            w_base = wp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * K264
            s_base = sp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * Ks64
        else:
            if HAS_SLOT_MAP:
                slot = tl.load(slot_ptr + expert).to(tl.int64)
                if slot < 0:
                    return
            else:
                slot = expert
            w_base = w_ptr + slot * (N64 * K264) + offs_n[:, None].to(tl.int64) * K264
            s_base = s_ptr + slot * (N64 * Ks64) + offs_n[:, None].to(tl.int64) * Ks64
        offs_k = tl.arange(0, BK)
        offs_kb = tl.arange(0, BK // 2)
        offs_ks = tl.arange(0, BK // 32)
        acc = tl.zeros((BN,), dtype=tl.float32)
        for k0 in range(0, K, BK):
            xvec = tl.load(x_ptr + t * K + (k0 + offs_k)).to(tl.float16)
            packed = tl.load(w_base + (k0 // 2 + offs_kb)[None, :])
            wval = _e2m1_decode_fp16(packed)
            sb = tl.load(s_base + (k0 // 32 + offs_ks)[None, :])
            scale = _e8m0_decode_fp16(sb)
            scale_exp = tl.reshape(
                tl.broadcast_to(scale[:, :, None], (BN, BK // 32, 32)),
                (BN, BK))
            w = wval * scale_exp
            acc += tl.sum(w.to(tl.float32) * xvec[None, :].to(tl.float32), axis=1)
        if OUT_BF16:
            v = acc.to(tl.bfloat16).to(tl.float32)
            if HAS_CLAMP:
                c = clamp
                v = c * tl.extra.cuda.libdevice.tanh(v / c)
                v = v.to(tl.bfloat16).to(tl.float32)
            v = tl.maximum(v, 0.0)
            v = v * v
            tl.store(out_ptr + r * N + offs_n, v.to(tl.bfloat16))
        else:
            tl.store(out_ptr + r * N + offs_n, acc)

    @triton.jit
    def _mxfp4_route_kernel(
        x_ptr, topk_ids_ptr, slot_ptr, w_ptr, s_ptr, out_ptr,
        N, K2, Ks, clamp,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        TOP_K: tl.constexpr, PER_ROUTE_X: tl.constexpr,
        HAS_CLAMP: tl.constexpr, OUT_BF16: tl.constexpr,
        HAS_SLOT_MAP: tl.constexpr,
        HAS_PTR_TABLE: tl.constexpr = False,
    ):
        """Single-route MXFP4 GEMM for small decode batches.

        One program computes one (token, top-k slot) route's row for a BN
        column tile. With ``PER_ROUTE_X`` the input row is the route index
        (down projection), otherwise the token index ``route // TOP_K`` (up).
        The input vector is broadcast into row 0 of the tensor-core tile.
        ``HAS_SLOT_MAP`` translates expert id -> GPU slot; ``-1`` skips routes
        outside the current wave.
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
        if HAS_PTR_TABLE:
            wp = tl.load(w_ptr + expert)
            sp = tl.load(s_ptr + expert)
            if wp == 0 or sp == 0:
                return
            w_base = wp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * K264
            s_base = sp.to(tl.pointer_type(tl.uint8)) + offs_n[:, None].to(tl.int64) * Ks64
        else:
            if HAS_SLOT_MAP:
                slot = tl.load(slot_ptr + expert).to(tl.int64)
                if slot < 0:
                    return
            else:
                slot = expert
            w_base = w_ptr + slot * (N64 * K264) + offs_n[:, None].to(tl.int64) * K264
            s_base = s_ptr + slot * (N64 * Ks64) + offs_n[:, None].to(tl.int64) * Ks64
        offs_k = tl.arange(0, BK)
        offs_kb = tl.arange(0, BK // 2)
        offs_ks = tl.arange(0, BK // 32)
        rows = tl.arange(0, BM)
        zero_mat = tl.zeros((BM, BK), dtype=tl.float16)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            xvec = tl.load(x_ptr + t * K + (k0 + offs_k)).to(tl.float16)
            x = tl.where(rows[:, None] == 0, xvec[None, :], zero_mat)
            packed = tl.load(w_base + (k0 // 2 + offs_kb)[None, :])
            wval = _e2m1_decode_fp16(packed)
            sb = tl.load(s_base + (k0 // 32 + offs_ks)[None, :])
            scale = _e8m0_decode_fp16(sb)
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


def _pick_bk(k: int, preferred: int) -> int:
    bk = preferred
    while bk > 32 and (k % bk):
        bk //= 2
    return max(32, bk)


def pick_mxfp4_block_m(num_slots: int, num_experts: int) -> int:
    """Block-M that keeps ~one aligned block per expert.

    MXFP4 grouped MoE dequantizes/loads the full expert weight tile once per
    aligned block, so using several blocks per expert multiplies the E2M1
    decode work.  Targeting ~1 block per expert (based on the mean route
    count) cut prefill MoE time ~1.7-2.1x on H100 (e.g. T=3584: block_m=32
    -> 9.5ms/layer vs block_m=128 -> 4.7ms/layer).
    """
    override = os.environ.get("KAVOR_MOE_BLOCK_M")
    if override:
        return int(override)
    mean = num_slots / max(1, int(num_experts))
    if mean <= 12:
        return 16
    if mean <= 28:
        return 32
    if mean <= 56:
        return 64
    return 128


def _pick_unpermute_bn(n: int) -> int:
    for bn in (256, 128, 64, 32, 16):
        if n % bn == 0:
            return bn
    raise ValueError(f"latent size {n} is not divisible by 16")


class Mxfp4MoEPlan:
    """Reusable buffers/metadata for one MXFP4 MoE forward."""

    __slots__ = (
        "x", "x_cont", "num_tokens", "latent", "num_experts", "local_inter",
        "top_k", "clamp", "route_path", "num_slots", "ids_flat", "act",
        "partial", "slot_out", "block_m", "num_blocks", "total_rows",
        "sorted_ids", "expert_ids", "slot_rows", "BN_u", "BK_u", "BN_d",
        "BK_d", "num_warps", "warps_u", "stages_u", "warps_d", "stages_d",
        "w1_k2", "s1_ks", "w2_k2", "s2_ks",
    )


def prepare_mxfp4_moe_plan(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    clamp: float | None,
    *,
    num_experts: int | None = None,
    alignment: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    route_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
    force_grouped: bool = False,
) -> Mxfp4MoEPlan:
    T = x.shape[0]
    latent = x.shape[1]
    slot_count = w1.shape[0]
    E = int(num_experts) if num_experts is not None else int(slot_count)
    local_inter = w1.shape[1]
    top_k = topk_ids.shape[1]
    num_slots = T * top_k
    plan = Mxfp4MoEPlan()
    plan.x = x
    plan.x_cont = x.contiguous()
    plan.num_tokens = T
    plan.latent = latent
    plan.num_experts = E
    plan.local_inter = local_inter
    plan.top_k = top_k
    plan.clamp = clamp
    plan.num_slots = num_slots
    plan.ids_flat = topk_ids.reshape(-1).contiguous()
    plan.num_warps = 4
    plan.w1_k2 = w1.shape[2]
    plan.s1_ks = s1.shape[2]
    plan.w2_k2 = w2.shape[2]
    plan.s2_ks = s2.shape[2]

    if (not force_grouped and num_slots <= 64
            and local_inter % 32 == 0 and latent % 32 == 0):
        plan.route_path = True
        plan.BN_u = 32 if local_inter % 32 == 0 else 16
        plan.BK_u = _pick_bk(latent, 256)
        if (route_buffers is not None
                and tuple(route_buffers[0].shape) == (num_slots, local_inter)
                and tuple(route_buffers[1].shape) == (num_slots, latent)
                and route_buffers[0].device == x.device):
            plan.act, plan.partial = route_buffers
        else:
            plan.act = torch.empty(
                (num_slots, local_inter), dtype=torch.bfloat16, device=x.device)
            plan.partial = torch.empty(
                (num_slots, latent), dtype=torch.float32, device=x.device)
        plan.BN_d = 32 if latent % 32 == 0 else 16
        plan.BK_d = _pick_bk(local_inter, 256)
        plan.warps_u = plan.warps_d = 4
        plan.stages_u = plan.stages_d = 3
        plan.slot_out = None
        plan.block_m = None
        plan.num_blocks = 0
        plan.total_rows = 0
        plan.sorted_ids = plan.expert_ids = plan.slot_rows = None
        return plan

    plan.route_path = False
    plan.ids_flat = None
    plan.partial = None
    block_m = pick_mxfp4_block_m(num_slots, E)
    if alignment is None:
        sorted_ids, expert_ids, slot_rows = moe_align_block_size(
            topk_ids, E, block_m)
    else:
        sorted_ids, expert_ids, slot_rows = alignment
    num_blocks = expert_ids.numel()
    total_rows = num_blocks * block_m
    plan.block_m = block_m
    plan.num_blocks = num_blocks
    plan.total_rows = total_rows
    plan.sorted_ids = sorted_ids
    plan.expert_ids = expert_ids
    plan.slot_rows = slot_rows
    plan.act = torch.empty(
        (total_rows, local_inter), dtype=torch.bfloat16, device=x.device)
    plan.slot_out = torch.empty(
        (total_rows, latent), dtype=torch.float32, device=x.device)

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
    # block_m regime trims register pressure.  The up projection prefers a
    # smaller K tile than the down projection on Ada (measured on the real
    # NemoChonk shapes), which keeps its register-limited occupancy higher;
    # at T>2048 the down projection also prefers BK=64.  All choices are
    # bit-identical to the reference accumulation order.
    desired_bn = 128
    bk_u, bk_d = 64, 64
    # Measured fastest across T=512..3584 on H100: 4 warps + 4 stages keeps
    # the register tile small and hides the K-loop loads; 8 warps was 15-25%
    # slower even at block_m=128.
    plan.warps_u = plan.warps_d = 4
    plan.stages_u = plan.stages_d = 4
    plan.BN_u, plan.BK_u = pick_tiles(local_inter, latent, desired_bn, bk_u)
    plan.BN_d, plan.BK_d = pick_tiles(latent, local_inter, desired_bn, bk_d)
    return plan


def launch_mxfp4_moe_wave(
    plan: Mxfp4MoEPlan,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    expert_slot_map: torch.Tensor | None = None,
    pointer_tables: dict[str, torch.Tensor] | None = None,
) -> None:
    """Run one wave of an MXFP4 MoE forward.

    With ``pointer_tables`` the weight arguments are per-expert device pointer
    tables instead of packed slot tensors; each block dereferences its own
    expert's GPU-slot or pinned-host address (P3 direct zero-copy mode).
    """
    has_ptr_table = pointer_tables is not None
    has_slot_map = expert_slot_map is not None
    if has_ptr_table:
        w1, s1 = pointer_tables["w1_weight"], pointer_tables["w1_scale"]
        w2, s2 = pointer_tables["w2_weight"], pointer_tables["w2_scale"]
    w1_shape2 = plan.w1_k2
    s1_shape2 = plan.s1_ks
    w2_shape2 = plan.w2_k2
    s2_shape2 = plan.s2_ks
    clamp_value = float(plan.clamp) if plan.clamp is not None else 0.0
    if plan.route_path:
        if plan.num_slots == 0:
            return
        slot_arg = expert_slot_map if has_slot_map else plan.ids_flat
        if not get_device_spec(plan.x_cont.device).is_hopper:
            _mxfp4_route_kernel[
                (plan.num_slots, plan.local_inter // plan.BN_u)
            ](
                plan.x_cont, plan.ids_flat, slot_arg, w1, s1, plan.act,
                plan.local_inter, w1_shape2, s1_shape2,
                clamp_value,
                BM=16, BN=plan.BN_u, BK=plan.BK_u, TOP_K=plan.top_k,
                PER_ROUTE_X=False, HAS_CLAMP=plan.clamp is not None,
                OUT_BF16=True, HAS_SLOT_MAP=has_slot_map,
                HAS_PTR_TABLE=has_ptr_table,
                num_warps=plan.warps_u, num_stages=2,
            )
            _mxfp4_route_kernel[
                (plan.num_slots, plan.latent // plan.BN_d)
            ](
                plan.act, plan.ids_flat, slot_arg, w2, s2, plan.partial,
                plan.latent, w2_shape2, s2_shape2, 0.0,
                BM=16, BN=plan.BN_d, BK=plan.BK_d, TOP_K=plan.top_k,
                PER_ROUTE_X=True, HAS_CLAMP=False, OUT_BF16=False,
                HAS_SLOT_MAP=has_slot_map,
                HAS_PTR_TABLE=has_ptr_table,
                num_warps=plan.warps_d, num_stages=2,
            )
            return
        _mxfp4_route_fma_kernel[
            (plan.num_slots, plan.local_inter // plan.BN_u)
        ](
            plan.x_cont, plan.ids_flat, slot_arg, w1, s1, plan.act,
            plan.local_inter, w1_shape2, s1_shape2,
            clamp_value,
            BN=plan.BN_u, BK=plan.BK_u, TOP_K=plan.top_k,
            PER_ROUTE_X=False, HAS_CLAMP=plan.clamp is not None,
            OUT_BF16=True, HAS_SLOT_MAP=has_slot_map,
            HAS_PTR_TABLE=has_ptr_table,
            num_warps=plan.warps_u, num_stages=plan.stages_u,
        )
        _mxfp4_route_fma_kernel[
            (plan.num_slots, plan.latent // plan.BN_d)
        ](
            plan.act, plan.ids_flat, slot_arg, w2, s2, plan.partial,
            plan.latent, w2_shape2, s2_shape2, 0.0,
            BN=plan.BN_d, BK=plan.BK_d, TOP_K=plan.top_k,
            PER_ROUTE_X=True, HAS_CLAMP=False, OUT_BF16=False,
            HAS_SLOT_MAP=has_slot_map,
            HAS_PTR_TABLE=has_ptr_table,
            num_warps=plan.warps_d, num_stages=plan.stages_d,
        )
        return
    slot_arg = expert_slot_map if has_slot_map else plan.expert_ids
    # Grid x-axis is the N tile (see kernel) for L2 activation reuse.
    _mxfp4_up_kernel[(plan.local_inter // plan.BN_u, plan.num_blocks)](
        plan.x_cont, plan.sorted_ids, plan.expert_ids, slot_arg,
        w1, s1, plan.act,
        plan.num_tokens, plan.local_inter, w1_shape2, s1_shape2,
        clamp_value,
        BM=plan.block_m, BN=plan.BN_u, BK=plan.BK_u,
        HAS_CLAMP=plan.clamp is not None, HAS_SLOT_MAP=has_slot_map,
        HAS_PTR_TABLE=has_ptr_table,
        num_warps=plan.warps_u, num_stages=plan.stages_u,
    )
    _mxfp4_down_kernel[(plan.latent // plan.BN_d, plan.num_blocks)](
        plan.act, plan.expert_ids, slot_arg, w2, s2, plan.slot_out,
        plan.total_rows, plan.latent, w2_shape2, s2_shape2,
        BM=plan.block_m, BN=plan.BN_d, BK=plan.BK_d,
        HAS_SLOT_MAP=has_slot_map,
        HAS_PTR_TABLE=has_ptr_table,
        num_warps=plan.warps_d, num_stages=plan.stages_d,
    )


def finish_mxfp4_moe_plan(
    plan: Mxfp4MoEPlan,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty(
        (plan.num_tokens, plan.latent), dtype=torch.float32, device=plan.x.device)
    if plan.num_tokens > 0:
        bn_out = _pick_unpermute_bn(plan.latent)
        if plan.route_path:
            _mxfp4_unpermute_kernel[(plan.num_tokens, triton.cdiv(plan.latent, bn_out))](
                plan.partial, plan.partial, topk_weights, out,
                plan.latent, BN=bn_out, TOP_K=plan.top_k,
                DIRECT=True, num_warps=4,
            )
        else:
            _mxfp4_unpermute_kernel[(plan.num_tokens, triton.cdiv(plan.latent, bn_out))](
                plan.slot_out, plan.slot_rows, topk_weights, out,
                plan.latent, BN=bn_out, TOP_K=plan.top_k,
                DIRECT=False, num_warps=4,
            )
    return out


def mxfp4_fused_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    clamp: float | None,
    expert_slot_map: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> torch.Tensor:
    """Fused MXFP4 MoE forward; returns fp32 latent output [T, K]."""
    T = x.shape[0]
    latent = x.shape[1]
    E = int(num_experts) if num_experts is not None else w1.shape[0]
    local_inter = w1.shape[1]
    if not (HAS_TRITON and x.is_cuda and latent % 32 == 0
            and local_inter % 32 == 0):
        return torch_mxfp4_moe(
            x, topk_ids, topk_weights, w1, s1, w2, s2, clamp,
            expert_slot_map, E)
    plan = prepare_mxfp4_moe_plan(
        x, topk_ids, w1, s1, w2, s2, clamp, num_experts=E)
    launch_mxfp4_moe_wave(plan, w1, s1, w2, s2, expert_slot_map)
    return finish_mxfp4_moe_plan(plan, topk_weights)


_ROUTE_BUFFER_CAPACITY = 64


def _route_buffers_for(cache, x, local_inter, num_slots):
    """Return persistent route-path scratch buffers for one layer cache.

    CUDA graphs retain raw pointers to tensors used during capture, so the
    backing storage must never be replaced and released.  Every route-path
    call has ``num_slots <= 64``; a single fixed-capacity pair per cache covers
    all batch shapes and the returned views slice its live prefix.
    """
    latent = x.shape[1]
    base = getattr(cache, "_mxfp4_route_buffers", None)
    if (base is None or base[0].device != x.device
            or base[0].shape[1] != local_inter
            or base[1].shape[1] != latent
            or base[0].shape[0] < num_slots):
        capacity = max(_ROUTE_BUFFER_CAPACITY, num_slots)
        base = (
            torch.empty((capacity, local_inter), dtype=torch.bfloat16,
                        device=x.device),
            torch.empty((capacity, latent), dtype=torch.float32,
                        device=x.device),
        )
        cache._mxfp4_route_buffers = base
    return base[0][:num_slots], base[1][:num_slots]


def _cpu_buffer(cache, attr, rows, cols, dtype, pin=False):
    buf = getattr(cache, attr, None)
    if (buf is None or buf.shape[0] < rows or tuple(buf.shape[1:]) != (cols,)
            or buf.dtype != dtype):
        capacity = max(rows, 64)
        try:
            buf = torch.empty(
                (capacity, cols), dtype=dtype,
                device="cpu", pin_memory=pin and torch.cuda.is_available())
        except RuntimeError:
            buf = torch.empty((capacity, cols), dtype=dtype, device="cpu")
        setattr(cache, attr, buf)
    return buf[:rows]


def _run_cpu_mxfp4_outputs(cache, cpu_plan, x_cpu, clamp):
    from kavor.engine.cpu_moe import mxfp4_moe_host

    store = cache.store
    w1 = [store.component_ptr(e, "w1_weight") for e in cpu_plan.experts]
    s1 = [store.component_ptr(e, "w1_scale") for e in cpu_plan.experts]
    w2 = [store.component_ptr(e, "w2_weight") for e in cpu_plan.experts]
    s2 = [store.component_ptr(e, "w2_scale") for e in cpu_plan.experts]
    local_inter = store.specs["w1_weight"].shape[0]
    latent = store.specs["w1_weight"].shape[1] * 2
    R = len(cpu_plan.route_experts)
    out = _cpu_buffer(cache, "_cpu_out", R, latent, torch.float32, pin=True)
    need = R * (latent + local_inter)
    scratch = getattr(cache, "_cpu_scratch", None)
    if scratch is None or scratch.numel() < need:
        scratch = torch.empty(
            max(need, 64 * (latent + local_inter)),
            dtype=torch.float32, device="cpu")
        cache._cpu_scratch = scratch
    return mxfp4_moe_host(
        x_cpu, w1, s1, w2, s2,
        cpu_plan.route_experts, cpu_plan.route_tokens,
        local_inter, latent, clamp,
        expert_offsets=cpu_plan.expert_offsets,
        out=out, scratch=scratch, nthreads=cache.cpu_threads)


def _gpu_buffer(cache, attr, rows, cols, dtype, device):
    buf = getattr(cache, attr, None)
    if (buf is None or buf.shape[0] < rows or tuple(buf.shape[1:]) != (cols,)
            or buf.dtype != dtype or buf.device != device):
        capacity = max(rows, 64)
        buf = torch.empty((capacity, cols), dtype=dtype, device=device)
        setattr(cache, attr, buf)
    return buf[:rows]


def _scatter_cpu_mxfp4(cache, target, out_cpu, rows_src):
    """Async pinned scatter on CUDA; synchronous fallback on CPU."""
    R = out_cpu.shape[0]
    if target.is_cuda and out_cpu.is_pinned():
        rows_buf = _cpu_buffer(
            cache, "_cpu_rows", R, 1, torch.int64, pin=True).view(-1)
        if isinstance(rows_src, torch.Tensor):
            rows_buf.copy_(rows_src.to(dtype=torch.int64, device="cpu"))
        else:
            rows_buf.copy_(torch.as_tensor(
                rows_src, dtype=torch.int64, device="cpu"))
        rows_gpu = _gpu_buffer(
            cache, "_rows_gpu", R, 1, torch.int64, target.device).view(-1)
        rows_gpu.copy_(rows_buf, non_blocking=True)
        vals_gpu = _gpu_buffer(
            cache, "_vals_gpu", R, out_cpu.shape[1], out_cpu.dtype,
            target.device)
        vals_gpu.copy_(out_cpu, non_blocking=True)
        target.index_copy_(0, rows_gpu, vals_gpu)
        return
    from kavor.kernels.moe import _scatter_cpu_outputs
    _scatter_cpu_outputs(target, out_cpu, rows_src)


def _pin_x_async(cache, x, *, ready_event=None):
    """Copy x to a persistent pinned bf16 buffer and record an event."""
    T, H = x.shape
    buf = getattr(cache, "_cpu_x_bf16", None)
    if (buf is None or buf.shape[0] < T or buf.shape[1] != H):
        try:
            buf = torch.empty(
                (max(T, 64), H), dtype=torch.bfloat16,
                device="cpu", pin_memory=torch.cuda.is_available())
        except RuntimeError:
            buf = torch.empty(
                (max(T, 64), H), dtype=torch.bfloat16, device="cpu")
        cache._cpu_x_bf16 = buf
    view = buf[:T]
    event = getattr(cache, "_cpu_x_event", None)
    if event is None:
        event = torch.cuda.Event()
        cache._cpu_x_event = event
    if x.is_cuda and ready_event is not None:
        from kavor.engine.expert_store import _route_copy_stream
        stream = _route_copy_stream(x.device)
        stream.wait_event(ready_event)
        with torch.cuda.stream(stream):
            view.copy_(x.detach(), non_blocking=True)
        event.record(stream)
    else:
        view.copy_(x.detach(), non_blocking=True)
        event.record()
    return view, event


def mxfp4_fused_moe_direct(
    cache,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp: float | None,
) -> torch.Tensor:
    """Graph-safe MXFP4 MoE using zero-copy host pointers (P3 direct mode)."""
    if x.shape[0] == 0:
        return torch.empty(
            (0, x.shape[1]), dtype=torch.float32, device=x.device)
    slots = cache.slot_tensors
    w1 = slots["w1_weight"]
    s1 = slots["w1_scale"]
    w2 = slots["w2_weight"]
    s2 = slots["w2_scale"]
    if not (HAS_TRITON and x.is_cuda and x.shape[1] % 32 == 0
            and w1.shape[1] % 32 == 0):
        raise RuntimeError(
            "expert_offload_mode='direct' requires CUDA and Triton")
    num_slots = x.shape[0] * topk_ids.shape[1]
    force_grouped = bool(
        os.environ.get("KAVOR_DIRECT_GROUPED")
        or getattr(cache, "force_grouped", False))
    route_path = (
        not force_grouped and num_slots <= 64
        and x.shape[1] % 32 == 0 and w1.shape[1] % 32 == 0)
    route_buffers = (
        _route_buffers_for(cache, x, w1.shape[1], num_slots)
        if route_path else None)
    plan = prepare_mxfp4_moe_plan(
        x, topk_ids, w1, s1, w2, s2, clamp,
        num_experts=cache.num_experts,
        route_buffers=route_buffers,
        force_grouped=force_grouped)
    heat = getattr(cache, "heat", None)
    if heat is not None:
        ids_flat = plan.ids_flat
        if ids_flat is None:
            ids_flat = topk_ids.reshape(-1).contiguous()
        _mxfp4_heat_kernel[(triton.cdiv(num_slots, 128),)](
            ids_flat, heat, num_slots, cache.num_experts, BLOCK=128,
            num_warps=4)
    # GPU-resident/cached experts use the fully vectorized slot-map kernel;
    # host-resident experts use the zero-copy pointer-table kernel (its table
    # has 0 for GPU experts so those blocks/routes return immediately).
    launch_mxfp4_moe_wave(
        plan, w1, s1, w2, s2, expert_slot_map=cache.slot_map)
    launch_mxfp4_moe_wave(
        plan, w1, s1, w2, s2, pointer_tables=cache.pointer_tables)
    return finish_mxfp4_moe_plan(plan, topk_weights)


def mxfp4_fused_moe_offload(
    cache,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp: float | None,
    *,
    route_ready_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    """MXFP4 MoE forward backed by ExpertCache (P1 swap + P2 CPU/hybrid)."""
    if getattr(cache, "offload_mode", None) == "direct":
        return mxfp4_fused_moe_direct(
            cache, x, topk_ids, topk_weights, clamp)
    if x.shape[0] == 0:
        return torch.empty(
            (0, x.shape[1]), dtype=torch.float32, device=x.device)
    host_ids = cache.sync_routing(topk_ids, ready_event=route_ready_event)
    dispatch = cache.plan_dispatch(host_ids)
    waves, cpu_plan = dispatch.waves, dispatch.cpu
    if not waves and cpu_plan is None:
        return torch.zeros(
            (x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
    slots = cache.slot_tensors
    w1 = slots["w1_weight"]
    s1 = slots["w1_scale"]
    w2 = slots["w2_weight"]
    s2 = slots["w2_scale"]
    if (HAS_TRITON and x.is_cuda and x.shape[1] % 32 == 0
            and w1.shape[1] % 32 == 0):
        num_slots = x.shape[0] * topk_ids.shape[1]
        route_path = num_slots <= 64 and x.shape[1] % 32 == 0 and w1.shape[1] % 32 == 0
        alignment = None
        slot_rows_host = None
        x_pinned = x_event = None
        stats = cache.stats
        t0 = perf_counter()
        if cpu_plan is not None:
            if not route_path:
                alignment, slot_rows_host = build_host_moe_alignment(
                    host_ids, cache.num_experts, x.device,
                    block_m=pick_mxfp4_block_m(
                        host_ids.numel(), cache.num_experts))
            x_pinned, x_event = _pin_x_async(
                cache, x, ready_event=route_ready_event)
        stats.x_copy_time += perf_counter() - t0
        route_buffers = (
            _route_buffers_for(cache, x, w1.shape[1], num_slots)
            if route_path else None)
        t0 = perf_counter()
        plan = prepare_mxfp4_moe_plan(
            x, topk_ids, w1, s1, w2, s2, clamp,
            num_experts=cache.num_experts, alignment=alignment,
            route_buffers=route_buffers)
        stats.plan_time += perf_counter() - t0
        t0 = perf_counter()
        for wave_idx, wave in enumerate(waves):
            slot_map = cache.acquire_wave(
                wave, first_wave=wave_idx == 0,
                ready_event=route_ready_event if wave_idx == 0 else None)
            launch_mxfp4_moe_wave(plan, w1, s1, w2, s2, slot_map)
        stats.gpu_launch_time += perf_counter() - t0
        if cpu_plan is not None:
            x_event.synchronize()
            x_cpu = x_pinned.to(torch.float32)
            t0 = perf_counter()
            out_cpu = _run_cpu_mxfp4_outputs(cache, cpu_plan, x_cpu, clamp)
            cpu_dt = perf_counter() - t0
            if route_path:
                rows = cpu_plan.route_flat_tensor
                target = plan.partial
            else:
                rows = slot_rows_host[cpu_plan.route_flat_tensor]
                target = plan.slot_out
            t1 = perf_counter()
            _scatter_cpu_mxfp4(cache, target, out_cpu, rows)
            scatter_dt = perf_counter() - t1
            stats.cpu_compute_time += cpu_dt
            stats.scatter_time += scatter_dt
            stats.cpu_time += cpu_dt + scatter_dt
        t0 = perf_counter()
        out = finish_mxfp4_moe_plan(plan, topk_weights)
        stats.unpermute_launch_time += perf_counter() - t0
        return out
    out = torch.zeros(
        (x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
    for wave_idx, wave in enumerate(waves):
        slot_map = cache.acquire_wave(wave, first_wave=wave_idx == 0)
        out = out + torch_mxfp4_moe(
            x, topk_ids, topk_weights, w1, s1, w2, s2, clamp,
            slot_map, cache.num_experts)
    if cpu_plan is not None:
        t0 = perf_counter()
        x_cpu = x.detach().to("cpu", dtype=torch.float32)
        out_cpu = _run_cpu_mxfp4_outputs(cache, cpu_plan, x_cpu, clamp)
        tok = torch.tensor(
            cpu_plan.route_tokens, dtype=torch.long, device="cpu")
        flat = torch.tensor(
            cpu_plan.route_flat, dtype=torch.long, device="cpu")
        w = topk_weights.detach().reshape(-1).to("cpu").float()[flat]
        y = out_cpu * w[:, None]
        if x.device.type != "cpu":
            tok = tok.to(x.device)
            y = y.to(x.device)
        out.index_add_(0, tok, y)
        cache.stats.cpu_time += perf_counter() - t0
    return out
