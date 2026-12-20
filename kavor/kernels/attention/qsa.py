"""QSA(query sparse attention)的设备侧算子、indexer 缓存和稀疏 kernel 调度。

Qwen4 的 full attention 不是普通 causal attention:每个 query 先用"压缩键"给每
``compress_ratio`` 个 token 组成的块打分,只保留 top ``block_topk`` 个块,然后只对
选中块的 token 做 GQA。模型侧只保留投影 / norm / rope 的权重,这个文件放三件事:

* :func:`expand_block_indices` 把块号展开成 FlashInfer QSA kernel 需要的
  ``[rows, width + 1]`` token 选择(末列是有效项数);
* :class:`QSAIndexerState` 维护选块所需的两个缓存 —— 按主 KV block table 寻址的
  压缩键 paged cache,以及每序列最近 ``compress_ratio`` 个原始 index key 的环;
* :func:`sparse_attention` 调度 FlashInfer ``qsa_sparse_paged_attention``。

:func:`build_mask` 是纯 CPU 的参考实现,单测用它校验选 token 语义。
"""

import math

import torch
from torch import nn

from kavor.utils.context import get_context

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:      # CPU-only: fall back to torch implementations.
    HAS_TRITON = False


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length() if x > 1 else 1


@triton.jit
def _qsa_norm_rope_q_kernel(
    q_ptr, pos_ptr, weight_ptr, inv_freq_ptr, freq_row_ptr,
    stride_qt, stride_qh,
    stride_pos_stream, stride_pos_t,
    eps,
    NHEADS: tl.constexpr, D: tl.constexpr, R_HALF: tl.constexpr,
    IS_MROPE: tl.constexpr, BLOCK: tl.constexpr,
):
    """Gemma RMSNorm + partial MRoPE on one (token, head) row of QSA queries.

    Mirrors the eager path: fp32 RMSNorm with (1+w), rounded to bf16, then
    partial rope over the first ``2*R_HALF`` dims with bf16 cos/sin.
    """
    t = tl.program_id(0)
    h = tl.program_id(1)
    base = q_ptr + t * stride_qt + h * stride_qh
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w1 = 1.0 + w
    # Normalized values rounded to bf16 like rmsnorm_gemma's store.
    y = (x * rstd * w1).to(tl.bfloat16)
    D_HALF: tl.constexpr = D // 2
    first, second = tl.split(tl.permute(tl.reshape(y, (2, D_HALF)), (1, 0)))
    # `first` = dims [0, D/2), `second` = dims [D/2, D); rope touches the
    # first D/2 dims: split them into two R_HALF halves.
    rot2 = tl.reshape(first, (2, R_HALF))
    r0_bf, r1_bf = tl.split(tl.permute(rot2, (1, 0)))
    r0 = r0_bf.to(tl.float32)
    r1 = r1_bf.to(tl.float32)
    i = tl.arange(0, R_HALF)
    if IS_MROPE:
        row_i = tl.load(freq_row_ptr + i)
        pos = tl.load(
            pos_ptr + row_i * stride_pos_stream + t * stride_pos_t
        ).to(tl.float32)
    else:
        pos = tl.load(pos_ptr + t * stride_pos_t).to(tl.float32)
        pos = tl.full((R_HALF,), 0.0, dtype=tl.float32) + pos
    freq = tl.load(inv_freq_ptr + i)
    ang = pos * freq
    cos = tl.cos(ang).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(ang).to(tl.bfloat16).to(tl.float32)
    # bf16 rounding per elementwise op to mirror eager torch bf16 arithmetic.
    p0 = (r0 * cos).to(tl.bfloat16).to(tl.float32)
    q0 = (r1 * sin).to(tl.bfloat16).to(tl.float32)
    p1 = (r1 * cos).to(tl.bfloat16).to(tl.float32)
    q1 = (r0 * sin).to(tl.bfloat16).to(tl.float32)
    o0 = (p0 - q0).to(tl.bfloat16)
    o1 = (p1 + q1).to(tl.bfloat16)
    rotated = tl.reshape(tl.permute(tl.join(o0, o1), (1, 0)), (D_HALF,))
    out = tl.reshape(tl.permute(tl.join(rotated, second), (1, 0)), (D,))
    tl.store(base + offs, out, mask=mask)


@triton.jit
def _qsa_decode_store_kernel(
    raw_ptr, stride_rt,
    pos_ptr, slot_ptr,
    ring_ptr, stride_ring_slot,
    cache_ptr, stride_cache_row,
    block_table_ptr, stride_bt,
    weight_ptr, inv_freq_ptr,
    rows_per_block, dummy_row, eps,
    D: tl.constexpr, R_HALF: tl.constexpr, RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused decode-step QSA indexer cache update.

    Writes the new raw key into the per-sequence ring, averages the complete
    group, applies Gemma RMSNorm + partial RoPE and stores the compressed key
    into the paged compressed cache. One program per token row.
    """
    t = tl.program_id(0)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    valid = pos >= 0
    slot = tl.load(slot_ptr + t).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    raw = tl.load(raw_ptr + t * stride_rt + offs, mask=mask, other=0.0)
    slot_pos = tl.where(valid, pos % RATIO, 0).to(tl.int64)
    # ring: [slot, RATIO, 1, D] with stride_ring_slot between slots.
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for r in tl.static_range(RATIO):
        rv = tl.load(
            ring_ptr + slot * stride_ring_slot + r * D + offs,
            mask=mask, other=0.0).to(tl.float32)
        rv = tl.where((r == slot_pos) & valid, raw.to(tl.float32), rv)
        acc += rv
    mean = (acc * (1.0 / RATIO)).to(tl.bfloat16).to(tl.float32)
    # Write the new raw key into the ring (only for real rows).
    tl.store(
        ring_ptr + slot * stride_ring_slot + slot_pos * D + offs,
        raw, mask=mask & valid)

    var = tl.sum(mean * mean, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (mean * rstd * (1.0 + w)).to(tl.bfloat16)
    D_HALF: tl.constexpr = D // 2
    first, second = tl.split(tl.permute(tl.reshape(y, (2, D_HALF)), (1, 0)))
    rot2 = tl.reshape(first, (2, R_HALF))
    r0_bf, r1_bf = tl.split(tl.permute(rot2, (1, 0)))
    r0 = r0_bf.to(tl.float32)
    r1 = r1_bf.to(tl.float32)
    i = tl.arange(0, R_HALF)
    group_pos = ((pos // RATIO) * RATIO).to(tl.float32)
    group_pos = tl.full((R_HALF,), 0.0, dtype=tl.float32) + group_pos
    freq = tl.load(inv_freq_ptr + i)
    ang = group_pos * freq
    cos = tl.cos(ang).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(ang).to(tl.bfloat16).to(tl.float32)
    p0 = (r0 * cos).to(tl.bfloat16).to(tl.float32)
    q0 = (r1 * sin).to(tl.bfloat16).to(tl.float32)
    p1 = (r1 * cos).to(tl.bfloat16).to(tl.float32)
    q1 = (r0 * sin).to(tl.bfloat16).to(tl.float32)
    o0 = (p0 - q0).to(tl.bfloat16)
    o1 = (p1 + q1).to(tl.bfloat16)
    rotated = tl.reshape(tl.permute(tl.join(o0, o1), (1, 0)), (D_HALF,))
    out = tl.reshape(tl.permute(tl.join(rotated, second), (1, 0)), (D,))

    group_id = pos // RATIO
    block_idx = group_id // rows_per_block
    page = tl.load(
        block_table_ptr + t * stride_bt + block_idx,
        mask=valid, other=-1).to(tl.int64)
    row_phys = tl.maximum(page, 0) * rows_per_block + group_id % rows_per_block
    row_phys = tl.where(valid, row_phys, dummy_row).to(tl.int64)
    tl.store(
        cache_ptr + row_phys * stride_cache_row + offs,
        out.to(cache_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _qsa_prefill_store_kernel(
    raw_ptr, stride_rt,
    rope_pos_ptr, stride_pos_stream, stride_pos_t,
    tok_pos_ptr, tok_req_ptr, slots_ptr, cu_q_ptr, stride_cu_q,
    ring_ptr, stride_ring_slot,
    cache_ptr, stride_cache_row,
    block_table_ptr, stride_bt,
    weight_ptr, inv_freq_ptr, freq_row_ptr,
    rows_per_block, eps,
    D: tl.constexpr, R_HALF: tl.constexpr, RATIO: tl.constexpr,
    IS_MROPE: tl.constexpr, BLOCK: tl.constexpr,
):
    """Fused QSA prefill indexer cache update (one program per token).

    Every token writes its raw key into its sequence's ring slot (the ring ends
    holding exactly the last ``ratio`` tokens, matching the old tail copy) and
    tokens completing a group compute the group mean -> Gemma RMSNorm ->
    partial RoPE -> compressed-cache row.
    """
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    tok_pos = tl.load(tok_pos_ptr + t).to(tl.int64)
    req = tl.load(tok_req_ptr + t).to(tl.int64)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    raw = tl.load(raw_ptr + t * stride_rt + offs, mask=mask, other=0.0)
    # Only the last `RATIO` tokens of each sequence's chunk write the ring:
    # earlier tokens would race with later tokens mapping to the same slot.
    end_row = tl.load(cu_q_ptr + (req + 1) * stride_cu_q).to(tl.int64)
    if t + RATIO >= end_row:
        tl.store(
            ring_ptr + slot * stride_ring_slot + (tok_pos % RATIO) * D + offs,
            raw, mask=mask)
    if (tok_pos + 1) % RATIO != 0:
        return
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for r in tl.static_range(RATIO):
        row = t - RATIO + 1 + r
        v = tl.load(raw_ptr + row * stride_rt + offs, mask=mask, other=0.0)
        acc += v.to(tl.float32)
    mean = (acc * (1.0 / RATIO)).to(tl.bfloat16).to(tl.float32)
    var = tl.sum(mean * mean, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (mean * rstd * (1.0 + w)).to(tl.bfloat16)
    D_HALF: tl.constexpr = D // 2
    first, second = tl.split(tl.permute(tl.reshape(y, (2, D_HALF)), (1, 0)))
    rot2 = tl.reshape(first, (2, R_HALF))
    r0_bf, r1_bf = tl.split(tl.permute(rot2, (1, 0)))
    r0 = r0_bf.to(tl.float32)
    r1 = r1_bf.to(tl.float32)
    i = tl.arange(0, R_HALF)
    g_row = t - RATIO + 1
    if IS_MROPE:
        row_i = tl.load(freq_row_ptr + i)
        pos = tl.load(
            rope_pos_ptr + row_i * stride_pos_stream + g_row * stride_pos_t
        ).to(tl.float32)
    else:
        pos = tl.load(rope_pos_ptr + g_row * stride_pos_t).to(tl.float32)
        pos = tl.full((R_HALF,), 0.0, dtype=tl.float32) + pos
    freq = tl.load(inv_freq_ptr + i)
    ang = pos * freq
    cos = tl.cos(ang).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(ang).to(tl.bfloat16).to(tl.float32)
    p0 = (r0 * cos).to(tl.bfloat16).to(tl.float32)
    q0 = (r1 * sin).to(tl.bfloat16).to(tl.float32)
    p1 = (r1 * cos).to(tl.bfloat16).to(tl.float32)
    q1 = (r0 * sin).to(tl.bfloat16).to(tl.float32)
    o0 = (p0 - q0).to(tl.bfloat16)
    o1 = (p1 + q1).to(tl.bfloat16)
    rotated = tl.reshape(tl.permute(tl.join(o0, o1), (1, 0)), (D_HALF,))
    out = tl.reshape(tl.permute(tl.join(rotated, second), (1, 0)), (D,))
    group_id = tok_pos // RATIO
    block_idx = group_id // rows_per_block
    page = tl.load(
        block_table_ptr + req * stride_bt + block_idx).to(tl.int64)
    row_phys = tl.maximum(page, 0) * rows_per_block + group_id % rows_per_block
    tl.store(
        cache_ptr + row_phys * stride_cache_row + offs,
        out.to(cache_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _qsa_group_store_kernel(
    raw_ptr, stride_rt,
    pos_ptr, slot_ptr,
    ring_ptr, stride_ring_slot,
    cache_ptr, stride_cache_row,
    block_table_ptr, stride_bt,
    weight_ptr, inv_freq_ptr,
    rows_per_block, dummy_row, eps,
    D: tl.constexpr, R_HALF: tl.constexpr, RATIO: tl.constexpr,
    GROUP: tl.constexpr, BLOCK: tl.constexpr,
):
    """Multi-row QSA indexer store for verify / MTP refresh windows.

    Rows are sequence-major with ``GROUP`` rows per sequence (``row = seq *
    GROUP + t``, ``pos = window_start + t``). A row that completes a compression
    group builds the group mean from the previous ring (tokens before the
    window) and the window's own raw keys, so no intermediate ring mutation is
    needed. Ring updates are a separate kernel (``_qsa_group_ring_kernel``) run
    after this one, so reads of the old ring cannot race with the window writes.
    """
    row = tl.program_id(0)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    valid = pos >= 0
    in_seq = row % GROUP
    slot = tl.load(slot_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    raw = tl.load(raw_ptr + row * stride_rt + offs, mask=mask, other=0.0)

    if (not valid) or ((pos + 1) % RATIO) != 0:
        return

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for r in tl.static_range(RATIO):
        from_window = r <= in_seq
        from_ring = r > in_seq
        src_row = tl.where(from_window, row - r, 0).to(tl.int64)
        v_win = tl.load(
            raw_ptr + src_row * stride_rt + offs,
            mask=mask & from_window, other=0.0)
        ring_slot = tl.where(from_ring, (pos - r) % RATIO, 0).to(tl.int64)
        v_ring = tl.load(
            ring_ptr + slot * stride_ring_slot + ring_slot * D + offs,
            mask=mask & from_ring, other=0.0)
        acc += (v_win.to(tl.float32) + v_ring.to(tl.float32))
    mean = (acc * (1.0 / RATIO)).to(tl.bfloat16).to(tl.float32)

    var = tl.sum(mean * mean, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (mean * rstd * (1.0 + w)).to(tl.bfloat16)
    D_HALF: tl.constexpr = D // 2
    first, second = tl.split(tl.permute(tl.reshape(y, (2, D_HALF)), (1, 0)))
    rot2 = tl.reshape(first, (2, R_HALF))
    r0_bf, r1_bf = tl.split(tl.permute(rot2, (1, 0)))
    r0 = r0_bf.to(tl.float32)
    r1 = r1_bf.to(tl.float32)
    i = tl.arange(0, R_HALF)
    group_pos = ((pos // RATIO) * RATIO).to(tl.float32)
    group_pos = tl.full((R_HALF,), 0.0, dtype=tl.float32) + group_pos
    freq = tl.load(inv_freq_ptr + i)
    ang = group_pos * freq
    cos = tl.cos(ang).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(ang).to(tl.bfloat16).to(tl.float32)
    p0 = (r0 * cos).to(tl.bfloat16).to(tl.float32)
    q0 = (r1 * sin).to(tl.bfloat16).to(tl.float32)
    p1 = (r1 * cos).to(tl.bfloat16).to(tl.float32)
    q1 = (r0 * sin).to(tl.bfloat16).to(tl.float32)
    o0 = (p0 - q0).to(tl.bfloat16)
    o1 = (p1 + q1).to(tl.bfloat16)
    rotated = tl.reshape(tl.permute(tl.join(o0, o1), (1, 0)), (D_HALF,))
    out = tl.reshape(tl.permute(tl.join(rotated, second), (1, 0)), (D,))

    group_id = pos // RATIO
    block_idx = group_id // rows_per_block
    page = tl.load(
        block_table_ptr + row * stride_bt + block_idx, mask=True, other=-1).to(tl.int64)
    row_phys = tl.maximum(page, 0) * rows_per_block + group_id % rows_per_block
    row_phys = tl.where(page < 0, dummy_row, row_phys).to(tl.int64)
    tl.store(
        cache_ptr + row_phys * stride_cache_row + offs,
        out.to(cache_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _qsa_group_ring_kernel(
    raw_ptr, stride_rt,
    pos_ptr, slot_ptr,
    ring_ptr, stride_ring_slot,
    D: tl.constexpr, RATIO: tl.constexpr, GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Advance the raw ring for a multi-row window (last ``RATIO`` valid rows)."""
    row = tl.program_id(0)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    if pos < 0:
        return
    in_seq = row % GROUP
    base = row - in_seq
    L = 0
    for j in tl.static_range(GROUP):
        pj = tl.load(pos_ptr + base + j)
        L += (pj >= 0).to(tl.int32)
    if in_seq < L - RATIO:
        return
    slot = tl.load(slot_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    raw = tl.load(raw_ptr + row * stride_rt + offs, mask=mask, other=0.0)
    tl.store(
        ring_ptr + slot * stride_ring_slot + (pos % RATIO) * D + offs,
        raw, mask=mask)


@triton.jit
def _qsa_repair_ring_kernel(
    keys_ptr, stride_keys_row,
    pos_ptr, slots_ptr, counts_ptr,
    ring_ptr, stride_ring_slot,
    D: tl.constexpr, RATIO: tl.constexpr, W, BLOCK: tl.constexpr,
):
    """Write accepted verify rows' raw keys back into the per-sequence ring."""
    seq = tl.program_id(0).to(tl.int64)
    count = tl.load(counts_ptr + seq).to(tl.int32)
    if count <= 0:
        return
    slot = tl.load(slots_ptr + seq).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    base = seq * W
    for t in range(0, count):
        row = base + t
        pos = tl.load(pos_ptr + row).to(tl.int64)
        key = tl.load(
            keys_ptr + row * stride_keys_row + offs, mask=mask, other=0.0)
        tl.store(
            ring_ptr + slot * stride_ring_slot + (pos % RATIO) * D + offs,
            key, mask=mask)


@triton.jit
def _qsa_score_decode_kernel(
    q_ptr, stride_qt, stride_qh,
    cache_ptr, stride_cr,
    block_table_ptr, stride_bt,
    pos_ptr, logits_ptr, stride_logits,
    G, rows_per_block,
    NHEADS: tl.constexpr, D: tl.constexpr, RATIO: tl.constexpr,
    BLOCK_G: tl.constexpr, TILES: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Score compressed groups for decode rows directly from the paged cache.

    One program scores up to ``TILES * BLOCK_G`` groups of one token row and
    writes the relu-summed / scaled scores to a ``[T, G]`` fp32 logits buffer.
    """
    row = tl.program_id(0)
    tile0 = tl.program_id(1) * TILES
    n_tiles = tl.cdiv(G, BLOCK_G)
    if tile0 >= n_tiles:
        return
    tile_end = tl.minimum(tile0 + TILES, n_tiles)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    seq_len = tl.maximum(pos + 1, 0)
    visible = seq_len // RATIO

    m = tl.arange(0, 16)
    dims = tl.arange(0, BLOCK_D)
    qv = tl.load(
        q_ptr + row * stride_qt + m[:, None] * stride_qh + dims[None, :],
        mask=(m[:, None] < NHEADS) & (dims[None, :] < D), other=0.0)
    g_offs = tl.arange(0, BLOCK_G)
    scale = 1.0 / (D ** 0.5)
    for tile in range(tile0, tile_end):
        gids = tile * BLOCK_G + g_offs
        gmask = gids < G
        if visible <= 0:
            tl.store(logits_ptr + row * stride_logits + gids,
                     tl.full((BLOCK_G,), -float("inf"), dtype=tl.float32),
                     mask=gmask)
        else:
            page_idx = gids // rows_per_block
            page_off = gids - page_idx * rows_per_block
            pages = tl.load(
                block_table_ptr + row * stride_bt + page_idx,
                mask=gmask, other=-1).to(tl.int64)
            phys = tl.maximum(pages, 0) * rows_per_block + page_off
            kv = tl.load(
                cache_ptr + phys[:, None] * stride_cr + dims[None, :],
                mask=gmask[:, None] & (dims[None, :] < D), other=0.0)
            acc = tl.dot(qv, tl.trans(kv), out_dtype=tl.float32)
            acc = tl.maximum(acc, 0.0)
            score = tl.sum(acc, axis=0) * scale
            score = tl.where(gids < visible, score, -float("inf"))
            tl.store(logits_ptr + row * stride_logits + gids, score, mask=gmask)


@triton.jit
def _qsa_expand_kernel(
    block_ids_ptr, positions_ptr, out_ptr, width,
    BLOCK_TOPK: tl.constexpr, RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Expand selected compressed blocks to token indices + tail + count.

    Rows whose visible blocks fit ``block_topk`` select every visible token, so
    they are emitted as ``0..seq_len-1`` without touching ``block_ids``.
    Output layout: ``[T, WIDTH + 1]`` int32, count in the last column.
    """
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    seq_len = tl.maximum(pos + 1, 0)
    visible = seq_len // RATIO
    if visible <= BLOCK_TOPK:
        count = seq_len
        token = tl.where(cols.to(tl.int64) < seq_len, cols.to(tl.int64), -1)
    else:
        expanded = BLOCK_TOPK * RATIO
        tail_start = visible * RATIO
        tail_count = seq_len - tail_start
        is_exp = cols < expanded
        bidx = tl.minimum(cols // RATIO, BLOCK_TOPK - 1)
        block = tl.load(
            block_ids_ptr + row * BLOCK_TOPK + bidx,
            mask=is_exp, other=-1).to(tl.int64)
        token = tl.where(
            is_exp, block * RATIO + cols % RATIO,
            tail_start + (cols.to(tl.int64) - expanded))
        is_tail = (cols >= expanded) & (cols < expanded + tail_count)
        token = tl.where((is_exp & (block >= 0)) | is_tail, token, -1)
        count = expanded + tail_count
    out_col = tl.where(cols == width, count, token)
    tl.store(
        out_ptr + row.to(tl.int64) * (width + 1) + cols, out_col.to(tl.int32),
        mask=cols < width + 1)


def _qsa_expand_select(
    block_ids: torch.Tensor | None,
    positions: torch.Tensor,
    block_topk: int,
    ratio: int,
    width: int | None = None,
) -> torch.Tensor:
    full_width = selection_width(block_topk, ratio)
    if width is None or width > full_width:
        width = full_width
    width = max(1, int(width))
    rows = positions.shape[0]
    out = torch.empty((rows, width + 1), dtype=torch.int32, device=positions.device)
    if not positions.is_cuda:
        if block_ids is None:
            raise ValueError("block_ids required on CPU path")
        selected, counts = expand_block_indices(block_ids, positions, block_topk, ratio)
        return torch.cat((selected, counts.unsqueeze(-1)), dim=-1).to(torch.int32)
    idx = block_ids if block_ids is not None else positions.new_empty((1,), dtype=torch.int32)
    # Triton requires int32/int64 pointers; our kernel loads int32 block ids.
    if block_ids is not None and block_ids.dtype != torch.int32:
        idx = block_ids.to(torch.int32)
    grid = (rows, (width + 1 + 255) // 256)
    _qsa_expand_kernel[grid](
        idx, positions, out, width,
        BLOCK_TOPK=block_topk, RATIO=ratio, BLOCK=256,
        num_warps=4)
    return out


def _fast_topk(scores: torch.Tensor, k: int):
    if HAS_TRITON and scores.is_cuda and scores.dtype == torch.float32 and scores.dim() == 2:
        try:
            from flashinfer.topk import top_k
            values, indices = top_k(scores.contiguous(), k, sorted=False)
            return values, indices
        except Exception:
            pass
    return torch.topk(scores, k, dim=-1)


def _qsa_q_prepare(q, position_ids, weight, inv_freq, freq_row, rotary_dim, eps):
    """In-place fused QSA query norm + partial MRoPE (falls back to eager)."""
    if not (HAS_TRITON and q.is_cuda):
        x = q * torch.rsqrt(q.float().pow(2).mean(-1, keepdim=True) + eps)
        x = (x * (1.0 + weight.float())).to(q.dtype)
        if position_ids.dim() == 1:
            angles = position_ids.float().unsqueeze(-1) * inv_freq
        else:
            angles = position_ids[freq_row].transpose(0, 1).float() * inv_freq
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(q.dtype)
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(q.dtype)
        return apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1)
    num_tokens, num_heads, dim = q.shape
    r_half = rotary_dim // 2
    is_mrope = position_ids.dim() > 1
    if is_mrope:
        stride_stream = position_ids.stride(0)
        stride_t = position_ids.stride(1)
    else:
        stride_stream = 0
        stride_t = position_ids.stride(0)
    _qsa_norm_rope_q_kernel[(num_tokens, num_heads)](
        q, position_ids, weight, inv_freq, freq_row,
        q.stride(0), q.stride(1), stride_stream, stride_t, eps,
        NHEADS=num_heads, D=dim, R_HALF=r_half,
        IS_MROPE=is_mrope, BLOCK=_next_pow2(dim), num_warps=1)
    return q


def selection_width(block_topk: int, compress_ratio: int) -> int:
    """Selected-token columns per query: ``block_topk`` blocks plus the open group's tail."""
    return block_topk * compress_ratio + compress_ratio - 1


def expand_block_indices(
    block_ids: torch.Tensor,
    token_positions: torch.Tensor,
    block_topk: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(T, block_topk)`` block ids → the per-query token selection of the QSA kernel.

    Column ``c`` of the first ``min(visible, block_topk) * ratio`` columns is token
    ``block_ids[c // ratio] * ratio + c % ratio``; the open (incomplete) group's
    causal tail follows. Invalid columns are ``-1`` and the returned count is the
    last column FlashInfer's ``qsa_sparse_paged_attention`` expects.

    ``visible = (position + 1) // ratio`` is the number of *complete* groups a
    query may score, matching ``build_mask``'s "selected blocks + local tail"
    semantics exactly.
    """
    device = block_ids.device
    width = selection_width(block_topk, compress_ratio)
    cols = torch.arange(width, device=device)
    seq_len = token_positions + 1
    visible = torch.div(seq_len, compress_ratio, rounding_mode="floor")
    expanded = torch.minimum(visible, torch.full_like(visible, block_topk)) * compress_ratio
    tail_start = visible * compress_ratio
    tail_count = seq_len - tail_start

    is_expanded = cols[None, :] < expanded[:, None]
    block_idx = (cols // compress_ratio).clamp_max(block_topk - 1)
    block = block_ids.gather(1, block_idx.expand(block_ids.shape[0], -1))
    token = torch.where(
        is_expanded,
        block * compress_ratio + cols % compress_ratio,
        tail_start[:, None] + (cols - expanded[:, None]),
    )
    is_tail = ((cols[None, :] >= expanded[:, None])
               & (cols[None, :] < (expanded + tail_count)[:, None]))
    valid = (is_expanded & (block >= 0)) | is_tail
    return torch.where(valid, token, token.new_full((), -1)), valid.sum(-1)


def build_mask(block_ids: torch.Tensor, seq_len: int, compress_ratio: int) -> torch.Tensor:
    """把 indexer 选出的块号拼成 ``(seq_len, seq_len)`` 的 bool 可见矩阵(参考实现)。

    每个 query 能看

    * 选中的**完整块**里的 token;
    * 自己所在的**未满块**里、位置不晚于自己的 token(尾巴,不受 budget 限制)。
      块是完整的(query 是该块最后一个 token)时**没有**尾巴——和 HF
      ``Qwen4ExpTextQSAIndexer`` 的 ``select_compression_indices`` 一致。

    这里额外再与一次 causal,选块逻辑错时也不会看到未来。
    """
    device = block_ids.device
    positions = torch.arange(seq_len, device=device)
    token_block = positions // compress_ratio
    num_blocks = seq_len // compress_ratio
    # 第二维按**块号**索引(不是 budget):没选满的 -1 和落在未满块里的 token 都丢到
    # 最后一列"垃圾桶",这样既不会越界,也不会被误判成可见。
    keep = torch.zeros(seq_len, num_blocks + 1, dtype=torch.bool, device=device)
    keep[positions[:, None],
         torch.where(block_ids >= 0, block_ids, num_blocks)] = True
    visible = keep[:, token_block.clamp_max(num_blocks)]
    visible &= (token_block < num_blocks)[None, :]
    # 未满块 = 完整块数之后的那一段((pos + 1) // ratio 个完整块)
    tail_start = ((positions + 1) // compress_ratio) * compress_ratio
    visible |= ((positions[None, :] >= tail_start[:, None])
                & (positions[None, :] <= positions[:, None]))
    return visible & (positions[None, :] <= positions[:, None])


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
    """对 q(以及可选的 k)做 partial RoPE:只转前 ``cos.shape[-1]`` 列。"""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rotated = torch.cat([(q_rope * cos) + (rotate_half(q_rope) * sin), q_nope], dim=-1)

    if k is None:
        return q_rotated
    k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
    k_rotated = torch.cat([(k_rope * cos) + (rotate_half(k_rope) * sin), k_nope], dim=-1)
    return q_rotated, k_rotated


def sparse_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    is_prefill: bool,
    output_gate: torch.Tensor,
    out: torch.Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """对 indexer 选中的 token 做 gated GQA(分页 KV)。

    ``selected`` 是 :func:`expand_block_indices` 的输出(``[rows, width + 1]``
    int32,末列是有效项数);FlashInfer 的 kernel 只读这些行,并把
    ``bf16(attention) * sigmoid(gate)`` 融在里面。

    延迟导入 flashinfer:模型/单测在 CPU 上也能 import 这个模块。
    """
    if not query.is_cuda:
        from flashinfer.sparse import qsa_sparse_paged_attention

        if out is None:
            out = torch.empty_like(query)
        qsa_sparse_paged_attention(
            query, k_cache, v_cache, selected, block_table, token_to_req,
            is_prefill, out=out, k_scale=k_scale, v_scale=v_scale,
            output_gate=output_gate,
        )
        return out
    if out is None:
        out = torch.empty_like(query)
    # Hot path: call FlashInfer's JIT module directly, mirroring
    # `_qsa_sparse_paged_attention_default` without its ~40 validation checks
    # and tuple/stride bookkeeping (which cost ~0.1-0.2 ms per layer in eager
    # prefill). Fall back to the public wrapper if internals are unavailable.
    try:
        from flashinfer.sparse import (
            _QSA_FORMATS,
            _qsa_num_splits,
            _qsa_resident_ctas,
            get_qsa_sparse_paged_module,
        )
        kv_format, tile_tokens = _QSA_FORMATS[k_cache.dtype]
        num_rows = query.shape[0]
        num_kv_heads = k_cache.shape[2]
        num_tiles = (selected.shape[1] - 1 + tile_tokens - 1) // tile_tokens
        resident = _qsa_resident_ctas(query.device.index, kv_format)
        num_splits = _qsa_num_splits(
            num_rows, num_kv_heads, num_tiles, kv_format, resident)
        score_scale = float(k_scale) * 1.4426950408889634 / math.sqrt(query.shape[2])
        get_qsa_sparse_paged_module().run(
            query, k_cache, v_cache, None, None, selected, block_table,
            token_to_req, output_gate, out, score_scale, float(v_scale),
            kv_format, num_splits)
        return out
    except Exception:
        from flashinfer.sparse import qsa_sparse_paged_attention
        qsa_sparse_paged_attention(
            query, k_cache, v_cache, selected, block_table, token_to_req,
            is_prefill, out=out, k_scale=k_scale, v_scale=v_scale,
            output_gate=output_gate,
        )
        return out


class QSAIndexerState(nn.Module):
    """选块所需的状态:压缩键 paged cache + 每序列 raw key 环。

    两个缓存都按主 KV 的 block table 寻址:

    * ``compressed_cache``:每 ``compress_ratio`` 个 token 一行压缩键,shape
      ``[num_blocks * rows_per_block, kv_heads, dim]``,和主 KV 同生命周期
      (prefix cache 共享 block 时压缩行也自动共享);
    * ``raw_ring``:每条运行序列最近 ``compress_ratio`` 个原始 index key,挂在页池的
      linear-state 槽位上,decode 用它补完当前正在拼的组。

    分块 prefill 的边界都对齐到 block_size(compress_ratio 的倍数),所以组不会跨
    chunk;每个 decode step 每条序列最多补完一个组。压缩键的 norm/rope 由调用方
    通过 ``compress_fn(mean_keys, group_positions)`` 提供,这个类不依赖模型层。
    """

    # CachePool 按这个协议把 raw_ring 绑到页池的 state 页上
    state_attr_names = ("raw_ring",)

    def __init__(self, compress_ratio: int, index_kv_heads: int, index_head_dim: int,
                 block_topk: int, dtype: torch.dtype):
        super().__init__()
        self.compress_ratio = int(compress_ratio)
        self.index_kv_heads = int(index_kv_heads)
        self.index_head_dim = int(index_head_dim)
        self.block_topk = int(block_topk)
        self.selection_width = selection_width(self.block_topk, self.compress_ratio)
        self.cache_dtype = dtype

        self.state_shapes = (
            (self.compress_ratio, self.index_kv_heads, self.index_head_dim),
        )
        self.state_dtypes = (dtype,)
        self.state_group = 0
        self.register_buffer("raw_ring", torch.empty(0), persistent=False)

        # 压缩键的 paged 缓存:CachePool 在 allocate 时按真实块数分配
        self.rows_per_block = 0
        self.compressed_cache = torch.empty(0)
        # padding 行(图里的补齐 batch)往这一行写压缩键,不碰真实序列
        self.dummy_row = 0
        # 融合更新核需要的 k-norm/rope 参数(由 QSAIndexer 注入)
        self._k_norm_weight = None
        self._inv_freq = None
        self._freq_row = None
        self._norm_eps = 1e-6
        self._rotary_dim = 0

    def bind_prepare_params(self, k_norm_weight, inv_freq, freq_row,
                            eps: float, rotary_dim: int) -> None:
        self._k_norm_weight = k_norm_weight
        self._inv_freq = inv_freq
        self._freq_row = freq_row
        self._norm_eps = eps
        self._rotary_dim = rotary_dim

    # ---------------- CachePool 协议 ----------------

    def extra_cache_bytes(self, block_size: int) -> int:
        rows = block_size // self.compress_ratio
        return rows * self.index_kv_heads * self.index_head_dim * self.cache_dtype.itemsize

    def extra_cache_block_views(self, layout):
        """Per-block views used by KV cache offload (one contiguous slice per block)."""
        return [self.compressed_cache.reshape(layout.num_blocks, -1)]

    def bind_extra_cache(self, layout):
        assert layout.block_size % self.compress_ratio == 0, (
            f"kvcache block size ({layout.block_size}) must be a multiple of "
            f"compress_ratio ({self.compress_ratio})")
        # 页池最后一块固定留给 CUDA graph 的 padding(BlockManager 不分配它),
        # 它的第一行压缩键正好当 padding 行的写垃圾桶。
        assert layout.num_blocks >= 2 and layout.linear_modules, (
            "QSA 需要页池为线性注意力预留的 padding 块")
        self.rows_per_block = layout.block_size // self.compress_ratio
        self.compressed_cache = torch.empty(
            layout.num_blocks * self.rows_per_block,
            self.index_kv_heads, self.index_head_dim,
            dtype=layout.dtype, device="cuda",
        )
        self.dummy_row = (layout.num_blocks - 1) * self.rows_per_block

    def release_extra_cache(self):
        self.compressed_cache = torch.empty(0, device="cuda")
        self.rows_per_block = 0
        self.dummy_row = 0

    @property
    def cache_ready(self) -> bool:
        return (self.rows_per_block > 0 and self.compressed_cache.numel() > 0
                and self.raw_ring.numel() > 0)

    # ---------------- 缓存寻址 ----------------

    def _rows(self, block_table_row: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        """压缩块号 → 压缩缓存里的物理行(经主 KV 的 block table)。"""
        pages = block_table_row[group_ids // self.rows_per_block].to(torch.int64)
        return pages * self.rows_per_block + group_ids % self.rows_per_block

    def _token_positions_prefill(self, total_tokens: int | None = None) -> torch.Tensor:
        """每个 token 的序列内绝对位置(与 MRoPE 无关)。"""
        context = get_context()
        if context.prefill_token_pos is not None:
            return context.prefill_token_pos
        cu_q = context.cu_seqlens_q
        device = cu_q.device
        q_host = context.cu_seqlens_q_host
        k_host = context.cu_seqlens_k_host
        if q_host is not None and k_host is not None and total_tokens is not None:
            num_seqs = len(q_host) - 1
            lengths = [q_host[i + 1] - q_host[i] for i in range(num_seqs)]
            starts_list = [
                (k_host[i + 1] - k_host[i]) - lengths[i] for i in range(num_seqs)
            ]
            lengths_t = torch.tensor(lengths, dtype=torch.int64, device=device)
            starts_t = torch.tensor(starts_list, dtype=torch.int64, device=device)
            row_starts_t = torch.tensor(q_host[:-1], dtype=torch.int64, device=device)
            starts = torch.repeat_interleave(starts_t, lengths_t)
            row_starts = torch.repeat_interleave(row_starts_t, lengths_t)
            return starts + torch.arange(total_tokens, device=device) - row_starts
        lengths = cu_q[1:] - cu_q[:-1]
        cached = (context.cu_seqlens_k[1:] - context.cu_seqlens_k[:-1]) - lengths
        lengths64 = lengths.to(torch.int64)
        starts = torch.repeat_interleave(cached.to(torch.int64), lengths64)
        row_starts = torch.repeat_interleave(cu_q[:-1].to(torch.int64), lengths64)
        total = cu_q[-1].item() if total_tokens is None else total_tokens
        return starts + torch.arange(total, device=device) - row_starts

    # ---------------- 缓存写入 ----------------

    def _store_prefill(self, raw_keys: torch.Tensor, positions: torch.Tensor,
                       compress_fn) -> None:
        context = get_context()
        ratio = self.compress_ratio
        # 内核按 slots_ptr + req 线性寻址,必须先取连续列切片
        slot_ids = context.linear_slot_ids[:, self.state_group].contiguous()
        if (HAS_TRITON and raw_keys.is_cuda and self._k_norm_weight is not None
                and self.index_kv_heads == 1
                and context.prefill_token_pos is not None
                and context.prefill_token_req is not None):
            is_mrope = positions.dim() > 1
            stride_pos_stream = positions.stride(0) if is_mrope else 0
            stride_pos_t = positions.stride(1) if is_mrope else positions.stride(0)
            _qsa_prefill_store_kernel[(raw_keys.shape[0],)](
                raw_keys, raw_keys.stride(0),
                positions, stride_pos_stream, stride_pos_t,
                context.prefill_token_pos, context.prefill_token_req, slot_ids,
                context.cu_seqlens_q, context.cu_seqlens_q.stride(0),
                self.raw_ring, self.raw_ring.stride(0),
                self.compressed_cache, self.compressed_cache.stride(0),
                context.block_tables, context.block_tables.stride(0),
                self._k_norm_weight, self._inv_freq, self._freq_row,
                self.rows_per_block, self._norm_eps,
                D=self.index_head_dim, R_HALF=self._rotary_dim // 2,
                RATIO=ratio, IS_MROPE=is_mrope,
                BLOCK=_next_pow2(self.index_head_dim), num_warps=4)
            return
        if context.cu_seqlens_q_host is not None:
            cu_q = list(context.cu_seqlens_q_host)
            cu_k = list(context.cu_seqlens_k_host)
        else:
            cu_q = context.cu_seqlens_q.tolist()
            cu_k = context.cu_seqlens_k.tolist()
        for seq_idx in range(len(cu_q) - 1):
            start_row, end_row = cu_q[seq_idx], cu_q[seq_idx + 1]
            length = end_row - start_row
            if length == 0:
                continue
            token_start = (cu_k[seq_idx + 1] - cu_k[seq_idx]) - length
            assert token_start % ratio == 0, (
                f"QSA prefill chunk starts at token {token_start}, which is not aligned "
                f"to compress_ratio={ratio}; chunk boundaries must be block-aligned")
            segment = raw_keys[start_row:end_row]
            num_groups = length // ratio
            if num_groups:
                mean = segment[: num_groups * ratio].reshape(
                    num_groups, ratio, self.index_kv_heads, self.index_head_dim
                ).float().mean(dim=1).to(segment.dtype)
                if positions.dim() == 1:
                    group_positions = positions[
                        start_row: start_row + num_groups * ratio: ratio]
                else:
                    group_positions = positions[
                        ..., start_row: start_row + num_groups * ratio: ratio]
                groups = compress_fn(mean, group_positions)
                first_group = token_start // ratio
                group_ids = torch.arange(
                    first_group, first_group + num_groups,
                    device=raw_keys.device, dtype=torch.int64)
                self.compressed_cache[
                    self._rows(context.block_tables[seq_idx], group_ids)] = groups

            # 下一个 chunk / decode step 需要最近的 ratio 个 raw key
            keep = min(ratio, length)
            slots = (token_start + length - keep
                     + torch.arange(keep, device=raw_keys.device)) % ratio
            self.raw_ring[slot_ids[seq_idx], slots] = segment[-keep:]

    def _store_decode(self, raw_keys: torch.Tensor, token_positions: torch.Tensor,
                      compress_fn, *, k_norm_weight=None, inv_freq=None,
                      eps: float = 1e-6, rotary_dim: int = 0) -> None:
        context = get_context()
        ratio = self.compress_ratio
        slot_ids = context.linear_slot_ids[:, self.state_group].contiguous()
        if (HAS_TRITON and raw_keys.is_cuda and k_norm_weight is not None
                and self.index_kv_heads == 1):
            _qsa_decode_store_kernel[(raw_keys.shape[0],)](
                raw_keys, raw_keys.stride(0),
                token_positions, slot_ids,
                self.raw_ring, self.raw_ring.stride(0),
                self.compressed_cache, self.compressed_cache.stride(0),
                context.block_tables, context.block_tables.stride(0),
                k_norm_weight, inv_freq,
                self.rows_per_block, self.dummy_row, eps,
                D=self.index_head_dim, R_HALF=rotary_dim // 2, RATIO=ratio,
                BLOCK=_next_pow2(self.index_head_dim), num_warps=4)
            return
        slots = token_positions % ratio
        self.raw_ring[slot_ids, slots] = raw_keys

        # CUDA graph 里不能按"本步是否写满一组"裁剪(nonzero 是数据相关形状),
        # 所以每步对整批都写一次。未写满组的压缩键在写满前不会被 indexer 读到
        # (``visible`` 只数完整的组),写满那一步的均值会把它覆盖成正确值。
        # padding 行(token_positions < 0)写进保留块里的 dummy 行,不碰真实序列。
        valid = token_positions >= 0
        positions = torch.where(valid, token_positions, torch.zeros_like(token_positions))
        group_ids = positions // ratio
        values = self.raw_ring[slot_ids]                            # (n, ratio, kv, dim)
        mean = values.float().mean(dim=1).to(values.dtype)          # (n, kv, dim)
        # 纯文本 decode:块起点就是逻辑位置 g * ratio
        groups = compress_fn(mean, (group_ids * ratio).float())
        block_table = context.block_tables
        row_ids = torch.arange(group_ids.numel(), device=group_ids.device)
        pages = block_table[row_ids, group_ids // self.rows_per_block].to(torch.int64)
        rows = pages.clamp_min(0) * self.rows_per_block + group_ids % self.rows_per_block
        rows = torch.where(valid, rows, torch.full_like(rows, self.dummy_row))
        self.compressed_cache[rows] = groups

    def _row_slots(self, context, num_tokens: int) -> torch.Tensor:
        """Per-token state slot ids; multi-row windows repeat each sequence."""
        ids = context.linear_slot_ids
        assert ids is not None, "QSA indexer 需要线性状态块(linear_slot_ids)"
        slots = ids[:, self.state_group]
        if slots.numel() == num_tokens:
            return slots.contiguous()
        group = int(getattr(context, "decode_group_size", 1) or 1)
        if slots.numel() * group == num_tokens:
            return slots.contiguous().repeat_interleave(group)
        raise ValueError(
            f"linear_slot_ids ({slots.numel()}) 与 token 数 ({num_tokens}) "
            f"及 decode_group_size ({group}) 对不上")

    def _store_group(self, raw_keys: torch.Tensor, token_positions: torch.Tensor,
                     compress_fn, *, write_ring: bool, group: int) -> None:
        """多行(每序列 ``group`` 行)压缩键更新。

        verify 关闭写环(由接受前缀的 repair 补写),MTP refresh 窗口打开写环
        (只写每序列窗口最后 ``RATIO`` 行,与 prefill store 的环形语义一致)。
        压缩键计算读旧环,必须先把所有行的压缩键算完再更新环,避免同一次 kernel
        里窗口行写环与其它行读旧环竞态。
        """
        context = get_context()
        T = raw_keys.shape[0]
        slots = self._row_slots(context, T)
        ratio = self.compress_ratio
        if (HAS_TRITON and raw_keys.is_cuda and self._k_norm_weight is not None
                and self.index_kv_heads == 1):
            _qsa_group_store_kernel[(T,)](
                raw_keys, raw_keys.stride(0),
                token_positions, slots,
                self.raw_ring, self.raw_ring.stride(0),
                self.compressed_cache, self.compressed_cache.stride(0),
                context.block_tables, context.block_tables.stride(0),
                self._k_norm_weight, self._inv_freq,
                self.rows_per_block, self.dummy_row, self._norm_eps,
                D=self.index_head_dim, R_HALF=self._rotary_dim // 2,
                RATIO=ratio, GROUP=group, BLOCK=_next_pow2(self.index_head_dim),
                num_warps=4)
            if write_ring:
                _qsa_group_ring_kernel[(T,)](
                    raw_keys, raw_keys.stride(0),
                    token_positions, slots,
                    self.raw_ring, self.raw_ring.stride(0),
                    D=self.index_head_dim, RATIO=ratio, GROUP=group,
                    BLOCK=_next_pow2(self.index_head_dim), num_warps=4)
            return
        for row in range(T):
            pos = int(token_positions[row].item())
            if pos < 0:
                continue
            slot = int(slots[row].item())
            in_seq = row % group
            if (pos + 1) % ratio != 0:
                continue
            acc = raw_keys.new_zeros(
                (self.index_kv_heads, self.index_head_dim), dtype=torch.float32)
            for r in range(ratio):
                if r <= in_seq:
                    acc += raw_keys[row - r].float()
                else:
                    acc += self.raw_ring[slot, (pos - r) % ratio].float()
            mean = (acc / ratio).to(raw_keys.dtype)
            group_pos = torch.tensor(
                [(pos // ratio) * ratio], dtype=torch.float32,
                device=raw_keys.device)
            compressed = compress_fn(mean.unsqueeze(0), group_pos)
            group_id = pos // ratio
            page = int(context.block_tables[row, group_id // self.rows_per_block].item())
            if page < 0:
                row_phys = self.dummy_row
            else:
                row_phys = page * self.rows_per_block + group_id % self.rows_per_block
            self.compressed_cache[row_phys] = compressed[0].to(
                self.compressed_cache.dtype)
        if write_ring:
            for row in range(T):
                pos = int(token_positions[row].item())
                if pos < 0:
                    continue
                in_seq = row % group
                base = row - in_seq
                L = int((token_positions[base:base + group] >= 0).sum().item())
                if in_seq < L - ratio:
                    continue
                slot = int(slots[row].item())
                self.raw_ring[slot, pos % ratio] = raw_keys[row]

    def repair_raw_ring(self, raw_keys: torch.Tensor, positions: torch.Tensor,
                        slots: torch.Tensor, accept_counts: torch.Tensor,
                        sequence_width: int) -> None:
        """把验证窗口里接受前缀的 raw key 写回环(拒绝后缀不落环)。"""
        if self.raw_ring.numel() == 0 or raw_keys.numel() == 0:
            return
        assert self.index_kv_heads == 1, (
            "QSA ring repair kernel assumes a single index KV head")
        keys = raw_keys.contiguous()
        slots = slots.contiguous()
        counts = accept_counts.contiguous()
        B = slots.shape[0]
        _qsa_repair_ring_kernel[(B,)](
            keys, keys.stride(0),
            positions, slots, counts,
            self.raw_ring, self.raw_ring.stride(0),
            D=self.index_head_dim, RATIO=self.compress_ratio,
            W=int(sequence_width),
            BLOCK=_next_pow2(self.index_head_dim), num_warps=4)

    # ---------------- 选块 ----------------

    def _score_and_select(self, scores: torch.Tensor, visible: torch.Tensor,
                          group_ids: torch.Tensor, block_ids: torch.Tensor) -> None:
        """把 (rows, G) 的分数按 budget 取 top-k,写进 ``block_ids``(有效项在前,-1 补位)。"""
        scores = scores.masked_fill(group_ids[None, :] >= visible[:, None], float("-inf"))
        k = min(self.block_topk, scores.shape[-1])
        top_scores, top_idx = _fast_topk(scores, k)
        top_idx = top_idx.masked_fill(top_scores == float("-inf"), -1)
        block_ids[: scores.shape[0], :k] = top_idx.to(torch.int32)

    def _select(self, q: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        context = get_context()
        num_tokens = q.shape[0]
        block_ids = torch.full(
            (num_tokens, self.block_topk), -1, dtype=torch.int32, device=q.device)
        block_table = context.block_tables

        if context.is_prefill:
            if context.cu_seqlens_q_host is not None:
                cu_q = list(context.cu_seqlens_q_host)
                cu_k = list(context.cu_seqlens_k_host)
            else:
                cu_q = context.cu_seqlens_q.tolist()
                cu_k = context.cu_seqlens_k.tolist()
            for seq_idx in range(len(cu_q) - 1):
                start_row, end_row = cu_q[seq_idx], cu_q[seq_idx + 1]
                length = end_row - start_row
                if length == 0:
                    continue
                if context.cu_seqlens_q_host is not None:
                    cached = (cu_k[seq_idx + 1] - cu_k[seq_idx]) - length
                    num_groups = (cached + length) // self.compress_ratio
                    visible = (token_positions[start_row:end_row] + 1) // self.compress_ratio
                else:
                    visible = (token_positions[start_row:end_row] + 1) // self.compress_ratio
                    num_groups = int(visible.max())
                if num_groups == 0 or num_groups <= self.block_topk:
                    # Every query in this sequence sees at most block_topk
                    # complete groups -> all visible blocks are selected; the
                    # expand kernel emits 0..seq_len-1 directly without
                    # consulting block_ids.
                    continue
                group_ids = torch.arange(num_groups, device=q.device)
                keys = self.compressed_cache[
                    self._rows(block_table[seq_idx], group_ids)].float().squeeze(1)
                # 分数矩阵 (rows, heads, groups) 的 fp32 中间量按 token 分块控制
                rows_per_chunk = max(1, 8_000_000 // (q.shape[1] * num_groups))
                for row_start in range(start_row, end_row, rows_per_chunk):
                    row_end = min(row_start + rows_per_chunk, end_row)
                    query = q[row_start:row_end].float()
                    scores = torch.einsum("thd,gd->thg", query, keys)
                    scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
                    local = row_start - start_row
                    self._score_and_select(
                        scores, visible[local: local + row_end - row_start],
                        group_ids, block_ids[row_start:row_end])
            return block_ids

        num_groups = block_table.size(1) * self.rows_per_block
        if num_groups <= self.block_topk:
            # Static width fits the whole budget: every visible block is
            # selected; the expand kernel uses its all-visible path.
            return torch.empty(
                (num_tokens, 0), dtype=torch.int32, device=q.device)
        if (HAS_TRITON and q.is_cuda):
            logits = torch.empty(
                (num_tokens, num_groups), dtype=torch.float32, device=q.device)
            block_g = 64
            tiles = 4
            grid = (
                num_tokens,
                (num_groups + block_g * tiles - 1) // (block_g * tiles),
            )
            _qsa_score_decode_kernel[grid](
                q, q.stride(0), q.stride(1),
                self.compressed_cache, self.compressed_cache.stride(0),
                block_table, block_table.stride(0),
                token_positions, logits, logits.stride(0),
                num_groups, self.rows_per_block,
                NHEADS=q.shape[1], D=self.index_head_dim,
                RATIO=self.compress_ratio, BLOCK_G=block_g, TILES=tiles,
                BLOCK_D=_next_pow2(self.index_head_dim),
                num_warps=4, num_stages=2)
            top_idx = _fast_topk(logits, self.block_topk)[1]
            return top_idx if top_idx.dtype == torch.int32 else top_idx.to(torch.int32)
        # CPU / fallback path: original torch implementation.
        visible = (token_positions + 1) // self.compress_ratio
        group_ids = torch.arange(num_groups, device=q.device)
        scores = q.new_empty((num_tokens, q.shape[1], num_groups),
                             dtype=torch.float32)
        elements = 4_000_000
        rows_per_step = max(1, elements // (num_groups * self.index_head_dim))
        for row_start in range(0, num_tokens, rows_per_step):
            row_end = min(row_start + rows_per_step, num_tokens)
            rows_in_chunk = row_end - row_start
            group_step = max(1, elements // (rows_in_chunk * self.index_head_dim))
            for g_start in range(0, num_groups, group_step):
                g_end = min(g_start + group_step, num_groups)
                gids = group_ids[g_start:g_end]
                pages = block_table[row_start:row_end,
                                    gids // self.rows_per_block].to(torch.int64)
                rows = pages.clamp_min(0) * self.rows_per_block + (
                    gids % self.rows_per_block)[None, :]
                keys = self.compressed_cache[rows].float().squeeze(2)
                scores[row_start:row_end, :, g_start:g_end] = torch.einsum(
                    "bhd,bgd->bhg", q[row_start:row_end].float(), keys)
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
        self._score_and_select(scores, visible, group_ids, block_ids)
        return block_ids

    # ---------------- 前向 ----------------

    def update_and_select(self, q: torch.Tensor, raw_keys: torch.Tensor,
                          positions: torch.Tensor | None,
                          compress_fn) -> torch.Tensor | None:
        """更新两个缓存并返回 ``[T, selection_width + 1]`` 的 token 选择(末列是有效数)。

        ``None`` 表示没有可用的页池/块表(预热或空 batch),调用方退回 dense flash。
        """
        context = get_context()
        num_tokens = q.shape[0]
        if (num_tokens == 0 or positions is None or not self.cache_ready
                or context.block_tables is None):
            return None

        if context.is_prefill:
            token_positions = self._token_positions_prefill(q.shape[0])
            self._store_prefill(raw_keys, positions, compress_fn)
        else:
            token_positions = (context.context_lens - 1).to(torch.int64)
            group = int(getattr(context, "decode_group_size", 1) or 1)
            if context.verify_tokens:
                # 验证后缀:压缩键按"旧环 + 窗口内 raw keys"计算,环不在这里
                # 更新,由接受前缀的 repair 写回,拒绝的后缀不会污染状态。
                store = context.gdp_capture_store
                slot = getattr(self, "_capture_slot", None)
                if store is not None and slot is not None:
                    store.capture_qsa(slot, raw_keys, token_positions)
                self._store_group(raw_keys, token_positions, compress_fn,
                                  write_ring=False, group=group)
            elif group > 1:
                self._store_group(raw_keys, token_positions, compress_fn,
                                  write_ring=True, group=group)
            else:
                self._store_decode(
                    raw_keys, token_positions, compress_fn,
                    k_norm_weight=self._k_norm_weight,
                    inv_freq=self._inv_freq,
                    eps=self._norm_eps,
                    rotary_dim=self._rotary_dim)

        block_ids = self._select(q, token_positions)
        if block_ids.shape[1] == 0:
            block_ids = None
        width = None
        if context.is_prefill and context.cu_seqlens_k_host is not None:
            k_host = context.cu_seqlens_k_host
            num_seqs = len(k_host) - 1
            max_k = max(k_host[i + 1] - k_host[i] for i in range(num_seqs))
            width = min(selection_width(self.block_topk, self.compress_ratio), max(1, max_k))
        return _qsa_expand_select(
            block_ids, token_positions, self.block_topk, self.compress_ratio,
            width=width)
