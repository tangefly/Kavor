"""Graph-safe Triton kernels for the NemoChonk lightning indexer.

* ``indexer_write_k_cache``: write normalized indexer keys to the paged
  per-token cache under ``slot_mapping`` (-1 skips padding rows) without any
  host synchronization.
* ``indexer_decode_scores``: score every visible key of each decode request
  over the static block-table width (``max_keys = width * block_size``),
  producing ``[tokens, max_keys]`` fp32 scores with ``-inf`` past
  ``context_lens`` / invalid blocks.  Fixed output shape, no host sync.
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
    def _indexer_decode_scores_kernel(
        q_ptr, weights_ptr, k_cache_ptr, block_table_ptr, context_lens_ptr,
        scores_ptr,
        q_stride_t, q_stride_h,
        block_stride, token_stride,
        block_table_stride,
        scores_stride,
        block_size, max_keys, width,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        s0 = tl.program_id(1).to(tl.int64) * BLOCK_S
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
        ctx_len = tl.load(context_lens_ptr + t).to(tl.int64)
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
        qk = tl.dot(q, k).to(tl.float32)
        qk = tl.maximum(qk, 0.0)
        w = tl.load(weights_ptr + t * H + offs_h, mask=mask_h, other=0.0)
        score = tl.sum(qk * w[:, None], axis=0)
        score = tl.where(valid, score, -float("inf"))
        tl.store(
            scores_ptr + t * scores_stride + offs_s,
            score, mask=mask_s,
        )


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


def indexer_write_k_cache(k: torch.Tensor, cache: torch.Tensor,
                          slot_mapping: torch.Tensor) -> None:
    """Write normalized indexer keys ``k [T, D]`` into ``cache [rows, D]``."""
    if k.numel() == 0 or cache.numel() == 0:
        return
    if not (HAS_TRITON and k.is_cuda):
        slots = slot_mapping.long()
        valid = slots >= 0
        if valid.any():
            cache[slots[valid]] = k[valid]
        return
    D = k.shape[1]
    BLOCK_D = triton.next_power_of_2(D)
    _indexer_write_kernel[(k.shape[0],)](
        k.contiguous(), slot_mapping.contiguous(), cache,
        D=D, BLOCK_D=BLOCK_D, num_warps=1,
    )


def indexer_decode_scores(
    q: torch.Tensor,            # [T, H, D] bf16
    weights: torch.Tensor,      # [T, H] fp32 already scaled
    k_cache: torch.Tensor,      # [num_rows, D] bf16
    block_table: torch.Tensor,  # [T, W] int32
    context_lens: torch.Tensor, # [T] int32
    block_stride: int,
    token_stride: int,
    block_size: int,
) -> torch.Tensor:
    """Return ``[T, W*block_size]`` fp32 indexer scores (graph-safe)."""
    T, H, D = q.shape
    width = block_table.shape[1]
    max_keys = width * block_size
    scores = torch.empty((T, max_keys), dtype=torch.float32, device=q.device)
    if T == 0 or max_keys == 0:
        return scores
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
        qf = q.float()
        dots = torch.einsum("thd,tkd->thk", qf, k).clamp_min(0)
        scores = (dots * weights[:, :, None]).sum(1)
        scores = scores.masked_fill(~valid, float("-inf"))
        return scores
    qc = q.contiguous()
    wc = weights.contiguous()
    _indexer_decode_scores_kernel[(T, triton.cdiv(max_keys, 64))](
        qc, wc, k_cache, block_table, context_lens, scores,
        qc.stride(0), qc.stride(1),
        block_stride, token_stride,
        block_table.stride(0),
        scores.stride(0),
        block_size, max_keys, width,
        H=H, D=D,
        BLOCK_H=min(16, triton.next_power_of_2(H)),
        BLOCK_S=64,
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=4, num_stages=2,
    )
    return scores
