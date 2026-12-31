"""NemoChonk routed experts: decode GGML IQ blocks inside the selected GEMMs."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from gguf import quants

from kavor.kernels.moe import moe_align_block_size
from kavor.kernels.mxfp4_moe import _mxfp4_unpermute_kernel


IQ_TYPES = {"IQ2_XXS": quants.IQ2_XXS, "IQ2_S": quants.IQ2_S,
            "IQ3_XXS": quants.IQ3_XXS, "IQ3_S": quants.IQ3_S}


@lru_cache(maxsize=None)
def _tables(qtype, device):
    # Use gguf's actual codebooks rather than maintaining a second set of tables.
    quant = IQ_TYPES[qtype]
    quant.init_grid()
    # The four consecutive magnitudes of an IQ3 code (half an IQ2 code)
    # are small integers. One 32-bit lookup replaces four scattered loads.
    grid = torch.from_numpy(quant.grid.astype("uint8").reshape(-1)).view(torch.int32).to(device)
    signs = torch.tensor(list(quants.IQ2_XXS.ksigns), device=device, dtype=torch.uint8)
    return grid, signs


@triton.jit
def _iq_lane(mag, sign, I: tl.constexpr):
    v = (mag >> (8 * I)) & 255
    return tl.where((sign & (1 << I)) != 0, -v, v).to(tl.float32)


@triton.jit
def _unpack_iq(block, grid, signs, Q: tl.constexpr):
    """[BN, 1] block pointers -> [BN, 256] values in original column order."""
    i = tl.arange(0, 64)[None, :]  # group of four columns
    g = i // 8
    d = tl.load(block.to(tl.pointer_type(tl.float16))).to(tl.float32)
    if Q == 16 or Q == 18:  # IQ2_XXS / IQ3_XXS: 4 sign codes + scale in 32 bits
        if Q == 16:
            idx = tl.load(block + 2 + g * 8 + i // 2 % 4).to(tl.int32)
            idx = idx * 2 + i % 2
            packed = block + 6 + g * 8
        else:
            idx = tl.load(block + 2 + i).to(tl.int32)
            packed = block + 66 + g * 4
        # GGML blocks are 2-byte aligned, not necessarily 4-byte aligned.
        halves = packed.to(tl.pointer_type(tl.uint16))
        word = tl.load(halves).to(tl.uint32) | (tl.load(halves + 1).to(tl.uint32) << 16)
        code = (word >> (7 * (i // 2 % 4))) & 127
        sign = tl.load(signs + code)
        scale = 0.5 + ((word >> 28) & 15).to(tl.float32)
        if Q == 16:
            scale *= 0.25
        else:
            scale *= 0.5
    elif Q == 22:  # IQ2_S: 10-bit codes, one 4-bit scale per 16 values
        lo = tl.load(block + 2 + i // 2).to(tl.int32)
        hi = tl.load(block + 66 + g).to(tl.int32)
        idx = lo | (((hi >> (2 * (i // 2 % 4))) & 3) << 8)
        idx = idx * 2 + i % 2
        sign = tl.load(block + 34 + i // 2)
        scales = tl.load(block + 74 + g).to(tl.int32)
        scale = (0.5 + ((scales >> (4 * (i // 4 % 2))) & 15)) * 0.25
    else:  # IQ3_S: 9-bit codes, one 4-bit scale per 32 values
        lo = tl.load(block + 2 + i).to(tl.int32)
        hi = tl.load(block + 66 + g).to(tl.int32)
        idx = lo | (((hi >> (i % 8)) & 1) << 8)
        sign = tl.load(block + 74 + i // 2)
        scales = tl.load(block + 106 + g // 2).to(tl.int32)
        scale = 1.0 + 2.0 * ((scales >> (4 * (g % 2))) & 15)
    mag = tl.load(grid + idx)
    sign = sign.to(tl.int32) >> (4 * (i % 2))
    factor = d * scale
    even = tl.join(factor * _iq_lane(mag, sign, 0), factor * _iq_lane(mag, sign, 2))
    odd = tl.join(factor * _iq_lane(mag, sign, 1), factor * _iq_lane(mag, sign, 3))
    return tl.reshape(tl.join(even, odd), (block.shape[0], 256))


@triton.jit
def _iq_expert_kernel(X, W, Grid, Signs, Tokens, Experts, Out, num_tokens, clamp,
                      N: tl.constexpr, K: tl.constexpr, Q: tl.constexpr, BYTES: tl.constexpr,
                      UP: tl.constexpr, TOP_K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(1)
    expert = tl.load(Experts + pid)
    if expert < 0:
        return
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    base = W + (expert.to(tl.int64) * N + n[:, None]) * (K // 256 * BYTES)
    rows = pid * BM + tl.arange(0, BM)
    if BM == 1:  # direct route, no alignment for decode
        tokens = rows // TOP_K
    else:
        tokens = tl.load(Tokens + rows)
    valid = tokens < num_tokens
    src = tokens if UP else rows
    acc = tl.zeros((BM, BN), tl.float32)
    for b in range(K // 256):
        k = b * 256 + tl.arange(0, 256)
        x = tl.load(X + src[:, None] * K + k[None, :], mask=valid[:, None], other=0.0)
        w = _unpack_iq(base + b * BYTES, Grid, Signs, Q).to(tl.bfloat16)
        if BM == 1:
            acc += tl.sum(w.to(tl.float32) * x.to(tl.float32), axis=1)[None, :]
        else:
            acc += tl.dot(x, tl.trans(w))
    if UP:
        v = acc.to(tl.bfloat16).to(tl.float32)
        v = clamp * tl.extra.cuda.libdevice.tanh(v / clamp)
        v = tl.maximum(v.to(tl.bfloat16).to(tl.float32), 0.0)
        acc = v * v
    tl.store(Out + rows[:, None] * N + n[None, :], acc, mask=valid[:, None])


def gguf_moe(x, ids, weights, w1, w2, up_type, down_type, clamp):
    """Compute only selected routes. Both decode and grouped prefill are graph safe."""
    tokens, top_k = ids.shape
    experts, intermediate, _ = w1.shape
    latent = x.shape[1]
    direct = ids.numel() <= 128
    if direct:
        bm = 1
        sorted_ids = slot_rows = expert_ids = ids.reshape(-1)
        # One warp per output tile avoids cross-warp reductions in GEMV.
        bn, warps = 8, 1
    else:
        bm = 32 if ids.numel() > 16 * experts else 16
        sorted_ids, expert_ids, slot_rows = moe_align_block_size(ids, experts, bm)
        bn, warps = (32, 8) if bm == 32 else (16, 4)
    rows = expert_ids.numel() * bm
    act = torch.empty((rows, intermediate), device=x.device, dtype=torch.bfloat16)
    partial = torch.empty((rows, latent), device=x.device, dtype=torch.float32)
    for src, dst, w, qtype, up in ((x, act, w1, up_type, True),
                                   (act, partial, w2, down_type, False)):
        quant = IQ_TYPES[qtype]
        grid, signs = _tables(qtype, x.device)
        n, k = dst.shape[1], src.shape[1]
        # A single stage keeps the decoded 256-column tile from spilling.
        _iq_expert_kernel[(n // bn, expert_ids.numel())](
            src, w, grid, signs, sorted_ids, expert_ids, dst, tokens, clamp,
            n, k, quant.qtype.value, quant.type_size, up, top_k, bm, bn,
            num_warps=warps, num_stages=1)
    out = torch.empty_like(x, dtype=torch.float32)
    _mxfp4_unpermute_kernel[(tokens, triton.cdiv(latent, 128))](
        partial, slot_rows, weights, out, latent, 128, top_k, direct)
    return out
