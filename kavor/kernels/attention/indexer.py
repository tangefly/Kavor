"""Graph-safe Triton kernels for the NemoChonk lightning indexer.

* ``indexer_write_k_cache``: write normalized indexer keys to the paged
  per-token cache under ``slot_mapping`` (-1 skips padding rows) without any
  host synchronization.  When the cache is FP8 E4M3 a per-token scale is
  stored alongside it.
* ``indexer_decode_scores``: score every visible key of each decode request
  over the static block-table width (``max_keys = width * block_size``),
  producing ``[tokens, max_keys]`` fp32 scores with ``-inf`` past
  ``context_lens`` / invalid blocks.  Fixed output shape, no host sync.
* ``indexer_prefill_scores``: score one query chunk against one contiguous
  logical key range.  Keys are gathered through the block table and scored
  with bf16 tensor-core dots accumulated in fp32, so callers can stream the
  key dimension in tiles instead of materialising ``[Q * H, S]`` fp32 at once.
"""

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

FP8_MAX = 448.0
_QUANT_EPS = 1e-12


def _is_fp8_dtype(dtype: torch.dtype) -> bool:
    return dtype == torch.float8_e4m3fn


if HAS_TRITON:
    @triton.jit
    def _indexer_write_kernel(
        k_ptr, slot_ptr, cache_ptr,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        slot = tl.load(slot_ptr + t).to(tl.int64)
        if slot < 0:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(k_ptr + t * D + offs, mask=mask, other=0.0)
        tl.store(cache_ptr + slot * D + offs, v, mask=mask)

    @triton.jit
    def _indexer_write_fp8_kernel(
        k_ptr, slot_ptr, cache_ptr, scale_ptr, floor,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        slot = tl.load(slot_ptr + t).to(tl.int64)
        if slot < 0:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(k_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(v), axis=0), floor)
        raw = amax / 448.0
        bits = raw.to(tl.uint32, bitcast=True)
        scale = ((bits + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        inv = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        q = tl.minimum(tl.maximum(v * inv, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(cache_ptr + slot * D + offs, q, mask=mask)
        tl.store(scale_ptr + slot, scale)

    @triton.jit
    def _indexer_decode_scores_kernel(
        q_ptr, weights_ptr, k_cache_ptr, block_table_ptr, context_lens_ptr,
        scores_ptr, k_scale_ptr,
        q_stride_t, q_stride_h,
        block_stride, token_stride,
        block_table_stride,
        scores_stride,
        block_size, max_keys, width,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
        FP8_K: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        s0 = tl.program_id(1).to(tl.int64) * BLOCK_S
        ctx_len = tl.load(context_lens_ptr + t).to(tl.int64)
        if s0 >= ctx_len:
            return
        offs_s = s0 + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        mask_h = offs_h < H
        mask_d = offs_d < D
        mask_s = offs_s < max_keys

        q = tl.load(
            q_ptr + t * q_stride_t + offs_h[:, None] * q_stride_h + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :], other=0.0,
        )
        blk_idx = offs_s // block_size
        in_blk = offs_s % block_size
        phys_blk = tl.load(
            block_table_ptr + t * block_table_stride + blk_idx,
            mask=mask_s & (blk_idx < width), other=-1,
        ).to(tl.int64)
        valid = mask_s & (offs_s < ctx_len) & (phys_blk >= 0)
        row_off = phys_blk * block_stride + in_blk * token_stride
        k = tl.load(
            k_cache_ptr + row_off[None, :] + offs_d[:, None],
            mask=valid[None, :] & mask_d[:, None], other=0.0,
        )
        if FP8_K:
            k = k.to(tl.bfloat16)
            slot = tl.where(valid, row_off // D, 0)
            ks = tl.load(k_scale_ptr + slot, mask=valid, other=1.0).to(tl.float32)
        qk = tl.dot(q, k).to(tl.float32)
        if FP8_K:
            qk = qk * ks[None, :]
        qk = tl.maximum(qk, 0.0)
        w = tl.load(weights_ptr + t * H + offs_h, mask=mask_h, other=0.0)
        score = tl.sum(qk * w[:, None], axis=0)
        score = tl.where(valid, score, -float("inf"))
        tl.store(
            scores_ptr + t * scores_stride + offs_s,
            score, mask=mask_s,
        )

    @triton.jit
    def _indexer_decode_scores_multi_kernel(
        q_ptr, weights_ptr, k_cache_ptr, block_table_ptr, context_lens_ptr,
        scores_ptr, k_scale_ptr,
        q_stride_t, q_stride_h,
        block_stride, token_stride,
        block_table_stride,
        scores_stride,
        block_size, max_keys, width,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
        FP8_K: tl.constexpr, GROUP_T: tl.constexpr,
    ):
        """Score GROUP_T query rows sharing one block table row per program."""
        row0 = tl.program_id(0).to(tl.int64) * GROUP_T
        s0 = tl.program_id(1).to(tl.int64) * BLOCK_S
        max_ctx = tl.load(context_lens_ptr + row0).to(tl.int64)
        for gi in tl.static_range(1, GROUP_T):
            max_ctx = tl.maximum(
                max_ctx,
                tl.load(context_lens_ptr + row0 + gi).to(tl.int64))
        if s0 >= max_ctx:
            return
        offs_s = s0 + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        mask_h = offs_h < H
        mask_d = offs_d < D
        mask_s = offs_s < max_keys
        blk_idx = offs_s // block_size
        in_blk = offs_s % block_size
        phys_blk = tl.load(
            block_table_ptr + row0 * block_table_stride + blk_idx,
            mask=mask_s & (blk_idx < width), other=-1,
        ).to(tl.int64)
        valid_base = mask_s & (blk_idx < width) & (phys_blk >= 0)
        row_off = phys_blk * block_stride + in_blk * token_stride
        k = tl.load(
            k_cache_ptr + row_off[None, :] + offs_d[:, None],
            mask=valid_base[None, :] & mask_d[:, None], other=0.0,
        )
        if FP8_K:
            k = k.to(tl.bfloat16)
            slot = tl.where(valid_base, row_off // D, 0)
            ks = tl.load(k_scale_ptr + slot, mask=valid_base,
                         other=1.0).to(tl.float32)
        for i in tl.static_range(GROUP_T):
            t = row0 + i
            q = tl.load(
                q_ptr + t * q_stride_t
                + offs_h[:, None] * q_stride_h + offs_d[None, :],
                mask=mask_h[:, None] & mask_d[None, :], other=0.0,
            )
            ctx_len = tl.load(context_lens_ptr + t).to(tl.int64)
            valid = valid_base & (offs_s < ctx_len)
            qk = tl.dot(q, k).to(tl.float32)
            if FP8_K:
                qk = qk * ks[None, :]
            qk = tl.maximum(qk, 0.0)
            w = tl.load(weights_ptr + t * H + offs_h, mask=mask_h, other=0.0)
            score = tl.sum(qk * w[:, None], axis=0)
            score = tl.where(valid, score, -float("inf"))
            tl.store(
                scores_ptr + t * scores_stride + offs_s,
                score, mask=mask_s,
            )

    @triton.jit
    def _indexer_prefill_scores_kernel(
        q_ptr, w_ptr, k_ptr, k_scale_ptr, blocks_ptr, qpos_ptr, scores_ptr,
        q_len, key_start, key_len, num_blocks_bt, block_size,
        q_stride_t, q_stride_h, scores_stride,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        FP8_K: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_k = tl.program_id(1)
        q_rows = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        q_mask = q_rows < q_len
        q_rows64 = q_rows.to(tl.int64)
        d = tl.arange(0, D).to(tl.int64)

        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_k64 = offs_k.to(tl.int64)
        k_mask = offs_k < key_len
        key_pos = key_start + offs_k64
        blk_idx = key_pos // block_size
        in_blk = key_pos - blk_idx * block_size
        blk_ok = k_mask & (blk_idx < num_blocks_bt)
        phys = tl.load(
            blocks_ptr + blk_idx, mask=blk_ok, other=-1,
        ).to(tl.int64)
        k_valid = blk_ok & (phys >= 0)
        slot = phys * block_size + in_blk

        k_mat = tl.load(
            k_ptr + slot[:, None] * D + d[None, :],
            mask=k_valid[:, None], other=0.0,
        )
        if FP8_K:
            k_bf = k_mat.to(tl.bfloat16)
            scale_slot = tl.where(k_valid, slot, 0)
            ks = tl.load(
                k_scale_ptr + scale_slot, mask=k_valid, other=1.0,
            ).to(tl.float32)
        else:
            k_bf = k_mat

        qp = tl.load(qpos_ptr + q_rows64, mask=q_mask, other=-1)
        score_acc = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
        for h in tl.static_range(H):
            qh = tl.load(
                q_ptr + q_rows64[:, None] * q_stride_t + h * q_stride_h + d[None, :],
                mask=q_mask[:, None], other=0.0,
            )
            dot = tl.dot(qh, tl.trans(k_bf)).to(tl.float32)
            if FP8_K:
                dot = dot * ks[None, :]
            dot = tl.maximum(dot, 0.0)
            wh = tl.load(
                w_ptr + q_rows64 * H + h, mask=q_mask, other=0.0,
            ).to(tl.float32)
            score_acc += dot * wh[:, None]

        mask = q_mask[:, None] & k_valid[None, :] & (key_pos[None, :] <= qp[:, None])
        score_acc = tl.where(mask, score_acc, -float("inf"))
        tl.store(
            scores_ptr + q_rows64[:, None] * scores_stride + offs_k64[None, :],
            score_acc, mask=q_mask[:, None] & k_mask[None, :],
        )

    @triton.jit
    def _finalize_prefill_selection_kernel(
        run_idx_ptr, pos_ptr, blocks_ptr, out_ptr, counts_ptr,
        width, topk, stride_run, block_size, num_blocks,
        BLOCK_W: tl.constexpr,
    ):
        """Stable-partition picked top-k indices into ``out [Q, topk]``.

        Matches the reference argsort layout (picked rows first in their
        original order, then -1 padding) and writes counts in one launch
        instead of a chain of gather/where/argsort ops.
        """
        q = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_W)
        mask = offs < width
        idx = tl.load(
            run_idx_ptr + q * stride_run + offs, mask=mask, other=-1
        ).to(tl.int64)
        pos = tl.load(pos_ptr + q).to(tl.int64)
        vis = pos + 1
        valid = mask & (idx >= 0) & (idx < vis)
        idx_safe = tl.where(valid, idx, 0)
        blk = idx_safe // block_size
        blk_ok = blk < num_blocks
        phys = tl.load(
            blocks_ptr + blk, mask=valid & blk_ok, other=-1
        ).to(tl.int64)
        picked = valid & blk_ok & (phys >= 0)
        cum = tl.cumsum(picked.to(tl.int32), axis=0)
        dest = cum - 1
        tl.store(
            out_ptr + q * topk + dest, idx.to(tl.int32),
            mask=picked & (dest < topk),
        )
        cnt = tl.sum(picked.to(tl.int32), axis=0)
        tl.store(counts_ptr + q, cnt.to(tl.int32))

    @triton.jit
    def _topk_to_offsets_kernel(
        top_idx_ptr, block_table_ptr, context_lens_ptr, out_ptr,
        topk, width, block_size, stride_bt, stride_block, stride_token,
        BLOCK_K: tl.constexpr,
    ):
        """Map logical top-k positions to paged cache element offsets (-1 invalid)."""
        t = tl.program_id(0).to(tl.int64)
        k0 = tl.program_id(1) * BLOCK_K
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < topk
        top = tl.load(top_idx_ptr + t * topk + offs, mask=mask, other=-1)
        valid = mask & (top >= 0)
        pos = tl.where(valid, top, 0).to(tl.int64)
        ctx = tl.load(context_lens_ptr + t).to(tl.int64)
        valid = valid & (pos < ctx)
        blk = pos // block_size
        in_blk = pos % block_size
        valid = valid & (blk < width)
        phys = tl.load(block_table_ptr + t * stride_bt + blk,
                       mask=valid, other=-1).to(tl.int64)
        valid = valid & (phys >= 0)
        row_off = phys * stride_block + in_blk * stride_token
        row_off = tl.where(valid, row_off, -1)
        tl.store(out_ptr + t * topk + offs, row_off.to(tl.int32), mask=mask)


def topk_to_cache_offsets(
    top_idx: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    stride_block: int,
    stride_token: int,
) -> torch.Tensor:
    """Graph-safe logical top-k -> cache offsets in one kernel."""
    T, topk = top_idx.shape
    out = torch.empty((T, topk), dtype=torch.int32, device=top_idx.device)
    if T == 0 or topk == 0:
        return out
    if not (HAS_TRITON and top_idx.is_cuda):
        pos = top_idx.clamp_min(0).long()
        width = block_table.shape[1]
        blk = (pos // block_size).clamp_max(width - 1)
        blocks = torch.gather(block_table.long(), 1, blk)
        valid = ((top_idx >= 0) & (pos < context_lens[:, None].long())
                 & (blocks >= 0))
        off = blocks * stride_block + (pos % block_size) * stride_token
        return torch.where(valid, off, torch.full_like(off, -1)).to(torch.int32)
    BLOCK_K = 256
    _topk_to_offsets_kernel[(T, triton.cdiv(topk, BLOCK_K))](
        top_idx.contiguous(), block_table, context_lens, out,
        topk, block_table.shape[1], block_size,
        block_table.stride(0), stride_block, stride_token,
        BLOCK_K=BLOCK_K, num_warps=4,
    )
    return out


def finalize_prefill_selection(
    run_idx: torch.Tensor,
    token_positions: torch.Tensor,
    blocks: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    block_size: int,
) -> None:
    """Write stable-partitioned picked indices + counts for a query chunk."""
    Q, width = run_idx.shape
    if Q == 0:
        return
    if not (HAS_TRITON and run_idx.is_cuda) or width > 4096:
        vis = token_positions.long() + 1
        pos_safe = run_idx.clamp_min(0)
        blk_idx = pos_safe // block_size
        if blocks.numel() > 0:
            blk_ok = blk_idx < blocks.numel()
            phys = blocks[blk_idx.clamp_max(blocks.numel() - 1)]
            picked = ((run_idx >= 0) & (pos_safe < vis[:, None])
                      & blk_ok & (phys >= 0))
        else:
            picked = torch.zeros_like(run_idx, dtype=torch.bool)
        counts.copy_(picked.sum(dim=1).to(torch.int32))
        order = torch.argsort((~picked).to(torch.int8), dim=-1, stable=True)
        run_idx = run_idx.gather(1, order)
        picked = picked.gather(1, order)
        vals = torch.where(picked, run_idx.to(torch.int32),
                           torch.full_like(run_idx, -1, dtype=torch.int32))
        if width < out.shape[1]:
            pad = torch.full(
                (Q, out.shape[1] - width), -1,
                dtype=torch.int32, device=out.device)
            vals = torch.cat((vals, pad), dim=-1)
        out.copy_(vals)
        return
    BLOCK_W = triton.next_power_of_2(max(width, 16))
    _finalize_prefill_selection_kernel[(Q,)](
        run_idx.contiguous(), token_positions.contiguous(),
        blocks.contiguous(), out, counts,
        width, out.shape[1], run_idx.stride(0), block_size, blocks.numel(),
        BLOCK_W=BLOCK_W, num_warps=4,
    )


def indexer_write_k_cache(k: torch.Tensor, cache: torch.Tensor,
                          slot_mapping: torch.Tensor,
                          scale: torch.Tensor | None = None,
                          scale_floor: float = 0.0) -> None:
    """Write normalized indexer keys ``k [T, D]`` into ``cache [rows, D]``.

    For an FP8 E4M3 cache the per-token scale is an upward power-of-two
    (UE8M0) of ``max(amax, scale_floor) / 448``, matching the reference
    ``dsa_fp8_indexer`` cache.
    """
    if k.numel() == 0 or cache.numel() == 0:
        return
    fp8 = _is_fp8_dtype(cache.dtype)
    if fp8 and scale is None:
        raise ValueError("FP8 indexer cache requires a per-token scale tensor")
    if not (HAS_TRITON and k.is_cuda):
        slots = slot_mapping.long()
        valid = slots >= 0
        if not valid.any():
            return
        rows = k[valid].float().reshape(-1, k.shape[-1])
        if fp8:
            amax = rows.abs().amax(dim=-1)
            amax = torch.maximum(
                amax, torch.full_like(amax, float(scale_floor)))
            raw = amax / FP8_MAX
            bits = raw.view(torch.int32)
            s = ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)
            inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
            q = (rows * inv[:, None]).clamp(-FP8_MAX, FP8_MAX).to(
                torch.float8_e4m3fn)
            cache[slots[valid]] = q
            scale[slots[valid]] = s
        else:
            cache[slots[valid]] = k[valid].to(cache.dtype)
        return
    D = k.shape[1]
    BLOCK_D = triton.next_power_of_2(D)
    if fp8:
        _indexer_write_fp8_kernel[(k.shape[0],)](
            k.contiguous(), slot_mapping.contiguous(), cache, scale,
            float(scale_floor), D=D, BLOCK_D=BLOCK_D, num_warps=1,
        )
    else:
        _indexer_write_kernel[(k.shape[0],)](
            k.contiguous(), slot_mapping.contiguous(), cache,
            D=D, BLOCK_D=BLOCK_D, num_warps=1,
        )

def indexer_decode_scores(
    q: torch.Tensor,            # [T, H, D] bf16
    weights: torch.Tensor,      # [T, H] fp32 already scaled
    k_cache: torch.Tensor,      # [num_rows, D] bf16 or fp8_e4m3fn
    block_table: torch.Tensor,  # [T, W] int32
    context_lens: torch.Tensor, # [T] int32
    block_stride: int,
    token_stride: int,
    block_size: int,
    k_scale: torch.Tensor | None = None,  # [num_rows] fp32 for FP8 cache
    group_size: int = 1,
) -> torch.Tensor:
    """Return ``[T, W*block_size]`` fp32 indexer scores (graph-safe)."""
    T, H, D = q.shape
    width = block_table.shape[1]
    max_keys = width * block_size
    # Early-exit programs leave their tail untouched; initialize -inf so padded
    # keys are never selected by topk (identical semantics to the prior store).
    scores = torch.full(
        (T, max_keys), float("-inf"), dtype=torch.float32, device=q.device)
    if T == 0 or max_keys == 0:
        return scores
    fp8 = _is_fp8_dtype(k_cache.dtype)
    if fp8 and k_scale is None:
        raise ValueError("FP8 indexer cache requires a per-token scale tensor")
    if not (HAS_TRITON and q.is_cuda):
        # Pure-torch fallback (CPU/tests).
        keys = torch.arange(max_keys, device=q.device)
        blk_idx = keys // block_size
        in_blk = keys % block_size
        phys = block_table.long().index_select(1, blk_idx.clamp_max(width - 1))
        valid = (keys[None, :] < context_lens[:, None].long()) & (phys >= 0)
        slots = phys * block_size + in_blk[None, :]
        k = k_cache.index_select(0, slots.clamp_min(0).reshape(-1)).view(
            T, max_keys, D).float()
        if fp8:
            k = k * k_scale.index_select(
                0, slots.clamp_min(0).reshape(-1)).view(T, max_keys, 1).float()
        qf = q.float()
        dots = torch.einsum("thd,tkd->thk", qf, k).clamp_min(0)
        scores = (dots * weights[:, :, None]).sum(1)
        scores = scores.masked_fill(~valid, float("-inf"))
        return scores
    qc = q.contiguous()
    wc = weights.contiguous()
    if group_size > 1 and T % group_size == 0:
        _indexer_decode_scores_multi_kernel[
            (T // group_size, triton.cdiv(max_keys, 64))
        ](
            qc, wc, k_cache, block_table, context_lens, scores,
            k_scale if fp8 else k_cache,
            qc.stride(0), qc.stride(1),
            block_stride, token_stride,
            block_table.stride(0),
            scores.stride(0),
            block_size, max_keys, width,
            H=H, D=D,
            BLOCK_H=min(16, triton.next_power_of_2(H)),
            BLOCK_S=64,
            BLOCK_D=triton.next_power_of_2(D),
            FP8_K=fp8,
            GROUP_T=group_size,
            num_warps=4, num_stages=2,
        )
    else:
        _indexer_decode_scores_kernel[(T, triton.cdiv(max_keys, 64))](
            qc, wc, k_cache, block_table, context_lens, scores,
            k_scale if fp8 else k_cache,
            qc.stride(0), qc.stride(1),
            block_stride, token_stride,
            block_table.stride(0),
            scores.stride(0),
            block_size, max_keys, width,
            H=H, D=D,
            BLOCK_H=min(16, triton.next_power_of_2(H)),
            BLOCK_S=64,
            BLOCK_D=triton.next_power_of_2(D),
            FP8_K=fp8,
            num_warps=4, num_stages=2,
        )
    return scores


def indexer_prefill_scores(
    q: torch.Tensor,            # [Q, H, D] bf16
    weights: torch.Tensor,      # [Q, H] fp32 already scaled
    k_cache: torch.Tensor,      # [num_rows, D] bf16 or fp8_e4m3fn
    k_scale: torch.Tensor | None,
    blocks: torch.Tensor,       # [num_blocks] physical block ids for the sequence
    query_positions: torch.Tensor,  # [Q] logical positions
    key_start: int,
    key_len: int,
    block_size: int,
) -> torch.Tensor:
    """Score one query chunk against logical keys ``[key_start, key_start+key_len)``.

    Returns ``[Q, key_len]`` fp32 scores with causal / invalid-block / out-of-range
    entries set to ``-inf``.  Memory is O(Q * key_len) independent of the full
    context length, so the prefill caller can merge top-k across key tiles.
    """
    Q, H, D = q.shape
    scores = torch.empty((Q, key_len), dtype=torch.float32, device=q.device)
    if Q == 0 or key_len == 0:
        return scores
    fp8 = _is_fp8_dtype(k_cache.dtype)
    if fp8 and k_scale is None:
        raise ValueError("FP8 indexer cache requires a per-token scale tensor")
    if not (HAS_TRITON and q.is_cuda):
        pos = torch.arange(key_start, key_start + key_len, device=q.device)
        blk_idx = pos // block_size
        in_blk = pos - blk_idx * block_size
        num_bt = blocks.numel()
        if num_bt == 0:
            blk_ok = torch.zeros_like(pos, dtype=torch.bool)
            phys = torch.full_like(pos, -1)
        else:
            blk_ok = blk_idx < num_bt
            phys = blocks[blk_idx.clamp_max(num_bt - 1)].to(torch.long)
        k_valid = blk_ok & (phys >= 0)
        slot = (phys * block_size + in_blk).clamp_min(0)
        k = k_cache.index_select(0, slot).float()
        if fp8:
            k = k * k_scale.index_select(0, slot).float()[:, None]
        qf = q.float()
        wf = weights.float()
        acc = torch.zeros((Q, key_len), dtype=torch.float32, device=q.device)
        for h in range(H):
            dot = (qf[:, h] @ k.t()).clamp_min(0.0)
            acc += dot * wf[:, h:h + 1]
        mask = (pos[None, :] <= query_positions.long()[:, None]) & k_valid[None, :]
        return acc.masked_fill(~mask, float("-inf"))
    assert D == triton.next_power_of_2(D), f"indexer head_dim {D} must be a power of two"
    qc = q.contiguous()
    wc = weights.contiguous()
    blocks_c = blocks.contiguous()
    qpos = query_positions.long().contiguous()
    BLOCK_Q, BLOCK_K = 32, 128
    _indexer_prefill_scores_kernel[
        (triton.cdiv(Q, BLOCK_Q), triton.cdiv(key_len, BLOCK_K))
    ](
        qc, wc, k_cache, k_scale if fp8 else k_cache,
        blocks_c, qpos, scores,
        Q, int(key_start), int(key_len), blocks_c.numel(), int(block_size),
        qc.stride(0), qc.stride(1), scores.stride(0),
        H=H, D=D, BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, FP8_K=fp8,
        num_warps=4, num_stages=2,
    )
    return scores
