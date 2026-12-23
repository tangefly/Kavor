"""Sparse MQA attention kernel for the NemoChonk DSA layers.

Each query token attends over a per-row list of selected KV rows (top-k from
the lightning indexer, or all visible positions when the context fits in the
indexer budget).  K/V live in Kavor's standard paged cache; the caller passes
for every selected key the element offset of its K row inside the flattened
``[num_blocks, block_size, 1, head_dim]`` cache view (the V cache has the same
strides, so the same offset addresses the matching V row).

FP8 KV caches carry one UE8M0 scale per 128 head dimensions.  Because those
scales are powers of two they are applied after the K dot / to the softmax
probabilities (or per 128-wide V group) instead of materialising a scaled
``[D, BLOCK_N]`` K/V tile in registers; the result is numerically identical
and avoids large register-resident scale tensors.

The kernel is an online-softmax MQA loop written in Triton so it works on
SM80+ without FlashMLA/FlashInfer SM90+ requirements.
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
    def _sparse_mqa_kernel(
        q_ptr, k_ptr, v_ptr, offsets_ptr, counts_ptr, out_ptr,
        k_scale_ptr, v_scale_ptr,
        scale_log2,
        stride_qt, stride_qh,
        stride_ot,
        stride_ot_out, stride_oh_out,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
        FIXED_TOPK: tl.constexpr, TOPK: tl.constexpr,
        SCALE_KV: tl.constexpr, NUM_GROUPS: tl.constexpr,
        SCALE_BLOCK_STRIDE: tl.constexpr, SCALE_BLOCK_SIZE: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h_block = tl.program_id(1)
        offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        GD: tl.constexpr = 128
        G: tl.constexpr = NUM_GROUPS
        offs_g = tl.arange(0, GD)

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_H, GD], dtype=tl.float32)
        if G == 2:
            acc1 = tl.zeros([BLOCK_H, GD], dtype=tl.float32)
        q0 = tl.load(
            q_ptr + t * stride_qt + offs_h[:, None] * stride_qh + offs_g[None, :],
            mask=mask_h[:, None], other=0.0,
        )
        if G == 2:
            q1 = tl.load(
                q_ptr + t * stride_qt + offs_h[:, None] * stride_qh
                + (GD + offs_g)[None, :],
                mask=mask_h[:, None], other=0.0,
            )
        idx_base = offsets_ptr + t * stride_ot
        if FIXED_TOPK:
            count = tl.full((), TOPK, tl.int32)
        else:
            count = tl.load(counts_ptr + t)
        n_iters = (count + BLOCK_N - 1) // BLOCK_N
        for it in range(0, n_iters):
            offs_n = it * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < count
            row_off = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
            mask_kv = mask_n & (row_off >= 0)
            k0 = tl.load(
                k_ptr + row_off[None, :] + offs_g[:, None],
                mask=mask_kv[None, :], other=0.0,
            ).to(tl.bfloat16)
            if SCALE_KV:
                # Per-key UE8M0 scales are power-of-two constants for all 128
                # dims of a group, so scaling the fp32 dot output (per key) is
                # exact and avoids 128x per-element multiplies.
                ro32 = row_off.to(tl.int32)
                token_in_block = (ro32 // D) % (SCALE_BLOCK_STRIDE // D)
                slot = tl.where(
                    mask_kv,
                    (ro32 // SCALE_BLOCK_STRIDE) * SCALE_BLOCK_SIZE
                    + token_in_block,
                    0)
                ks0 = tl.load(k_scale_ptr + slot * G, mask=mask_kv, other=1.0)
                qk = tl.dot(q0, k0).to(tl.float32) * ks0[None, :]
                if G == 2:
                    k1 = tl.load(
                        k_ptr + row_off[None, :] + (GD + offs_g)[:, None],
                        mask=mask_kv[None, :], other=0.0,
                    ).to(tl.bfloat16)
                    ks1 = tl.load(
                        k_scale_ptr + slot * G + 1, mask=mask_kv, other=1.0)
                    qk += tl.dot(q1, k1).to(tl.float32) * ks1[None, :]
            else:
                qk = tl.dot(q0, k0).to(tl.float32)
                if G == 2:
                    k1 = tl.load(
                        k_ptr + row_off[None, :] + (GD + offs_g)[:, None],
                        mask=mask_kv[None, :], other=0.0,
                    )
                    qk += tl.dot(q1, k1).to(tl.float32)
            qk = qk * scale_log2
            qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))

            tile_max = tl.max(qk, axis=1)
            new_max = tl.maximum(e_max, tile_max)
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(e_max - safe_max)
            p = tl.where(
                mask_h[:, None] & mask_kv[None, :],
                tl.exp2(qk - safe_max[:, None]), 0.0,
            )
            e_sum = e_sum * alpha + tl.sum(p, axis=1)
            e_max = new_max
            p_bf = p.to(q_ptr.dtype.element_ty)
            if SCALE_KV:
                # Scale V in bf16 (not p): p can be ~2^-120 for far-away keys,
                # and multiplying it by a small power-of-two V scale before the
                # bf16 cast underflows those tiny probabilities to zero; scaling
                # V instead keeps the reference rounding and accuracy.
                vs0 = tl.load(
                    v_scale_ptr + slot * G, mask=mask_kv, other=1.0,
                ).to(tl.bfloat16)
                v0 = tl.load(
                    v_ptr + row_off[:, None] + offs_g[None, :],
                    mask=mask_kv[:, None], other=0.0,
                ).to(tl.bfloat16)
                acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0 * vs0[:, None])
                if G == 2:
                    vs1 = tl.load(
                        v_scale_ptr + slot * G + 1, mask=mask_kv, other=1.0,
                    ).to(tl.bfloat16)
                    v1 = tl.load(
                        v_ptr + row_off[:, None] + (GD + offs_g)[None, :],
                        mask=mask_kv[:, None], other=0.0,
                    ).to(tl.bfloat16)
                    acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1 * vs1[:, None])
            else:
                v0 = tl.load(
                    v_ptr + row_off[:, None] + offs_g[None, :],
                    mask=mask_kv[:, None], other=0.0,
                )
                acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0)
                if G == 2:
                    v1 = tl.load(
                        v_ptr + row_off[:, None] + (GD + offs_g)[None, :],
                        mask=mask_kv[:, None], other=0.0,
                    )
                    acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1)

        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)
        inv_sum = tl.where(has_valid, 1.0 / e_sum_safe, 0.0)
        out_base = out_ptr + t * stride_ot_out + offs_h[:, None] * stride_oh_out
        tl.store(
            out_base + offs_g[None, :],
            (acc0 * inv_sum[:, None]).to(out_ptr.dtype.element_ty),
            mask=mask_h[:, None])
        if G == 2:
            tl.store(
                out_base + (GD + offs_g)[None, :],
                (acc1 * inv_sum[:, None]).to(out_ptr.dtype.element_ty),
                mask=mask_h[:, None])

    @triton.jit
    def _sparse_mqa_split_kernel(
        q_ptr, k_ptr, v_ptr, offsets_ptr,
        m_ptr, l_ptr, acc_ptr,
        k_scale_ptr, v_scale_ptr,
        scale_log2,
        stride_qt, stride_qh, stride_ot,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
        TOPK: tl.constexpr, SPLITS: tl.constexpr, CHUNK: tl.constexpr,
        SCALE_KV: tl.constexpr, NUM_GROUPS: tl.constexpr,
        SCALE_BLOCK_STRIDE: tl.constexpr, SCALE_BLOCK_SIZE: tl.constexpr,
    ):
        """Split-KV sparse MQA: each program covers one key chunk."""
        t = tl.program_id(0).to(tl.int64)
        h_block = tl.program_id(1)
        split = tl.program_id(2)
        offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        GD: tl.constexpr = 128
        G: tl.constexpr = NUM_GROUPS
        offs_g = tl.arange(0, GD)

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_H, GD], dtype=tl.float32)
        if G == 2:
            acc1 = tl.zeros([BLOCK_H, GD], dtype=tl.float32)
        q0 = tl.load(
            q_ptr + t * stride_qt + offs_h[:, None] * stride_qh + offs_g[None, :],
            mask=mask_h[:, None], other=0.0,
        )
        if G == 2:
            q1 = tl.load(
                q_ptr + t * stride_qt + offs_h[:, None] * stride_qh
                + (GD + offs_g)[None, :],
                mask=mask_h[:, None], other=0.0,
            )
        idx_base = offsets_ptr + t * stride_ot
        chunk_start = split * CHUNK
        for it in tl.static_range(0, CHUNK, BLOCK_N):
            local = it + tl.arange(0, BLOCK_N)
            offs_n = chunk_start + local
            mask_n = (local < CHUNK) & (offs_n < TOPK)
            row_off = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
            mask_kv = mask_n & (row_off >= 0)
            k0 = tl.load(
                k_ptr + row_off[None, :] + offs_g[:, None],
                mask=mask_kv[None, :], other=0.0,
            ).to(tl.bfloat16)
            if SCALE_KV:
                ro32 = row_off.to(tl.int32)
                token_in_block = (ro32 // D) % (SCALE_BLOCK_STRIDE // D)
                slot = tl.where(
                    mask_kv,
                    (ro32 // SCALE_BLOCK_STRIDE) * SCALE_BLOCK_SIZE
                    + token_in_block,
                    0)
                ks0 = tl.load(k_scale_ptr + slot * G, mask=mask_kv, other=1.0)
                qk = tl.dot(q0, k0).to(tl.float32) * ks0[None, :]
                if G == 2:
                    k1 = tl.load(
                        k_ptr + row_off[None, :] + (GD + offs_g)[:, None],
                        mask=mask_kv[None, :], other=0.0,
                    ).to(tl.bfloat16)
                    ks1 = tl.load(
                        k_scale_ptr + slot * G + 1, mask=mask_kv, other=1.0)
                    qk += tl.dot(q1, k1).to(tl.float32) * ks1[None, :]
            else:
                qk = tl.dot(q0, k0).to(tl.float32)
                if G == 2:
                    k1 = tl.load(
                        k_ptr + row_off[None, :] + (GD + offs_g)[:, None],
                        mask=mask_kv[None, :], other=0.0,
                    )
                    qk += tl.dot(q1, k1).to(tl.float32)
            qk = qk * scale_log2
            qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
            tile_max = tl.max(qk, axis=1)
            new_max = tl.maximum(e_max, tile_max)
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(e_max - safe_max)
            p = tl.where(
                mask_h[:, None] & mask_kv[None, :],
                tl.exp2(qk - safe_max[:, None]), 0.0,
            )
            e_sum = e_sum * alpha + tl.sum(p, axis=1)
            e_max = new_max
            p_bf = p.to(q_ptr.dtype.element_ty)
            if SCALE_KV:
                vs0 = tl.load(
                    v_scale_ptr + slot * G, mask=mask_kv, other=1.0,
                ).to(tl.bfloat16)
                v0 = tl.load(
                    v_ptr + row_off[:, None] + offs_g[None, :],
                    mask=mask_kv[:, None], other=0.0,
                ).to(tl.bfloat16)
                acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0 * vs0[:, None])
                if G == 2:
                    vs1 = tl.load(
                        v_scale_ptr + slot * G + 1, mask=mask_kv, other=1.0,
                    ).to(tl.bfloat16)
                    v1 = tl.load(
                        v_ptr + row_off[:, None] + (GD + offs_g)[None, :],
                        mask=mask_kv[:, None], other=0.0,
                    ).to(tl.bfloat16)
                    acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1 * vs1[:, None])
            else:
                v0 = tl.load(
                    v_ptr + row_off[:, None] + offs_g[None, :],
                    mask=mask_kv[:, None], other=0.0,
                )
                acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0)
                if G == 2:
                    v1 = tl.load(
                        v_ptr + row_off[:, None] + (GD + offs_g)[None, :],
                        mask=mask_kv[:, None], other=0.0,
                    )
                    acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1)

        base = (t * SPLITS + split) * H
        tl.store(m_ptr + base + offs_h, e_max, mask=mask_h)
        tl.store(l_ptr + base + offs_h, e_sum, mask=mask_h)
        acc_base = acc_ptr + (base + offs_h[:, None]).to(tl.int64) * D
        tl.store(acc_base + offs_g[None, :], acc0, mask=mask_h[:, None])
        if G == 2:
            tl.store(acc_base + (GD + offs_g)[None, :], acc1,
                     mask=mask_h[:, None])

    @triton.jit
    def _sparse_mqa_combine_kernel(
        m_ptr, l_ptr, acc_ptr, out_ptr,
        stride_ot_out, stride_oh_out,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr, SPLITS: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h_block = tl.program_id(1)
        d_block = tl.program_id(2)
        offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        offs_d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        gmax = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        gl = tl.zeros([BLOCK_H], dtype=tl.float32)
        gacc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
        for split in tl.static_range(SPLITS):
            base = (t * SPLITS + split) * H
            ms = tl.load(m_ptr + base + offs_h, mask=mask_h, other=-float("inf"))
            ls = tl.load(l_ptr + base + offs_h, mask=mask_h, other=0.0)
            as_ = tl.load(
                acc_ptr + (base + offs_h[:, None]).to(tl.int64) * D
                + offs_d[None, :],
                mask=mask_h[:, None] & mask_d[None, :], other=0.0,
            )
            new_max = tl.maximum(gmax, ms)
            safe = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(gmax - safe)
            beta = tl.exp2(ms - safe)
            gacc = gacc * alpha[:, None] + as_ * beta[:, None]
            gl = gl * alpha + ls * beta
            gmax = new_max
        has = gl > 0.0
        gl_safe = tl.where(has, gl, 1.0)
        out = tl.where(has[:, None], gacc / gl_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + t * stride_ot_out + offs_h[:, None] * stride_oh_out
            + offs_d[None, :],
            out, mask=mask_h[:, None] & mask_d[None, :])

    @triton.jit
    def _dense_row_offsets_kernel(
        block_table_ptr, context_lens_ptr, out_ptr,
        T, max_keys, block_size, width,
        stride_bt, stride_block, stride_token,
        BLOCK: tl.constexpr,
    ):
        """Logical positions -> paged cache element offsets (-1 when invalid)."""
        t = tl.program_id(0).to(tl.int64)
        s0 = tl.program_id(1) * BLOCK
        offs = s0 + tl.arange(0, BLOCK)
        mask = offs < max_keys
        ctx = tl.load(context_lens_ptr + t).to(tl.int64)
        blk = offs // block_size
        in_blk = offs - blk * block_size
        in_range = mask & (offs < ctx) & (blk < width)
        phys = tl.load(
            block_table_ptr + t * stride_bt + blk,
            mask=in_range, other=-1,
        ).to(tl.int64)
        valid = in_range & (phys >= 0)
        row_off = phys * stride_block + in_blk.to(tl.int64) * stride_token
        row_off = tl.where(valid, row_off, -1)
        tl.store(out_ptr + t * max_keys + offs, row_off.to(tl.int32), mask=mask)

    @triton.jit
    def _dense_prefill_offsets_kernel(
        bt_ptr, req_ptr, pos_ptr, out_ptr, counts_ptr,
        T, cols, block_size, width,
        stride_bt, stride_block, stride_token,
        BLOCK_C: tl.constexpr,
    ):
        """Prefill chunk: token positions -> all-visible paged row offsets."""
        t = tl.program_id(0).to(tl.int64)
        j0 = tl.program_id(1) * BLOCK_C
        offs = j0 + tl.arange(0, BLOCK_C)
        mask = offs < cols
        req = tl.load(req_ptr + t).to(tl.int64)
        p = tl.load(pos_ptr + t).to(tl.int64)
        vis = p + 1
        blk = offs.to(tl.int64) // block_size
        inb = offs.to(tl.int64) - blk * block_size
        in_range = mask & (offs < vis) & (blk < width)
        phys = tl.load(
            bt_ptr + req * stride_bt + blk, mask=in_range, other=-1,
        ).to(tl.int64)
        valid = in_range & (phys >= 0)
        row = phys * stride_block + inb * stride_token
        tl.store(
            out_ptr + t * cols + offs,
            tl.where(valid, row, -1).to(tl.int32), mask=mask)
        if tl.program_id(1) == 0:
            tl.store(counts_ptr + t, tl.minimum(vis, cols).to(tl.int32))


def dense_prefill_row_offsets(
    block_tables: torch.Tensor,
    token_reqs: torch.Tensor,
    token_positions: torch.Tensor,
    cols: int,
    block_size: int,
    stride_block: int,
    stride_token: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``[T, cols]`` paged offsets + per-row visible counts for prefill."""
    T = token_positions.shape[0]
    device = token_positions.device
    out = torch.empty((T, cols), dtype=torch.int32, device=device)
    counts = torch.empty(T, dtype=torch.int32, device=device)
    if T == 0 or cols == 0:
        return out, counts
    if not (HAS_TRITON and out.is_cuda):
        pos = torch.arange(cols, device=device)
        vis = token_positions.long() + 1
        bt_rows = block_tables.index_select(0, token_reqs.long())
        width = block_tables.shape[1]
        blk = (pos // block_size).clamp_max(max(width - 1, 0))
        blocks = torch.gather(bt_rows.long(), 1, blk.unsqueeze(0).expand(T, -1))
        valid = ((pos.unsqueeze(0) < vis[:, None])
                 & ((pos // block_size).unsqueeze(0) < width) & (blocks >= 0))
        off = blocks * stride_block + (pos.unsqueeze(0) % block_size) * stride_token
        out = torch.where(valid, off, torch.full_like(off, -1)).to(torch.int32)
        counts = vis.clamp_max(cols).to(torch.int32)
        return out, counts
    BLOCK_C = 256
    _dense_prefill_offsets_kernel[(T, triton.cdiv(cols, BLOCK_C))](
        block_tables.contiguous(), token_reqs.contiguous(),
        token_positions.contiguous(), out, counts,
        T, cols, block_size, block_tables.shape[1],
        block_tables.stride(0), stride_block, stride_token,
        BLOCK_C=BLOCK_C, num_warps=4,
    )
    return out, counts


def dense_cache_row_offsets(
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    stride_block: int,
    stride_token: int,
) -> torch.Tensor:
    """Graph-safe all-visible row offsets ``[T, width * block_size]`` int32.

    Entries past ``context_lens`` or inside invalid blocks are -1, so the
    result can be consumed directly by the fixed-topk split attention path.
    """
    T, width = block_table.shape
    max_keys = width * block_size
    out = torch.empty((T, max_keys), dtype=torch.int32, device=block_table.device)
    if T == 0 or max_keys == 0:
        return out
    if not (HAS_TRITON and block_table.is_cuda):
        pos = torch.arange(max_keys, device=block_table.device)
        blk = (pos // block_size).clamp_max(width - 1)
        blocks = torch.gather(block_table.long(), 1, blk.unsqueeze(0).expand(T, -1))
        valid = ((pos.unsqueeze(0) < context_lens[:, None].long())
                 & (pos // block_size).unsqueeze(0) < width) & (blocks >= 0)
        off = blocks * stride_block + (pos.unsqueeze(0) % block_size) * stride_token
        return torch.where(valid, off, torch.full_like(off, -1)).to(torch.int32)
    BLOCK = 256
    _dense_row_offsets_kernel[(T, triton.cdiv(max_keys, BLOCK))](
        block_table.contiguous(), context_lens.contiguous(), out,
        T, max_keys, block_size, width,
        block_table.stride(0), stride_block, stride_token,
        BLOCK=BLOCK, num_warps=4,
    )
    return out


_SM_COUNTS: dict[int, int] = {}


def _sm_count(device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNTS.get(idx)
    if count is None:
        count = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNTS[idx] = count
    return count


def _pick_splits(T: int, head_blocks: int, topk: int, block_n: int,
                 sm_count: int) -> int:
    """Split-KV factor for the fixed-width decode path.

    Tiny batches have very few CTAs; splitting keys across CTAs fills the SMs.
    Each split is ~64 keys when possible so the static per-split loop stays
    short (measured best on H100).
    """
    max_splits = max(1, topk // block_n)
    if max_splits <= 1:
        return 1
    base = max(1, T * head_blocks)
    if base >= sm_count and T * head_blocks * 2 >= sm_count and topk <= 256:
        return 1
    target_chunk = 64 if base <= 64 else 256
    splits = triton.cdiv(topk, target_chunk)
    if base < sm_count:
        splits = max(splits, triton.cdiv(sm_count, base))
    splits = min(splits, max_splits, 32)
    return max(1, splits)


def sparse_mqa_attention(
    query: torch.Tensor,       # [T, H, D] bf16
    k_cache: torch.Tensor,     # [num_blocks, block_size, kv_heads=1, D]
    v_cache: torch.Tensor,     # same strides as k_cache
    row_offsets: torch.Tensor, # [T, topk] int32/int64 element offsets into k/v
    counts: torch.Tensor | None,
    scale: float,
    fixed_topk: bool = False,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse MQA attention over selected cache rows; returns [T, H, D].

    ``fixed_topk=True`` loops over all ``row_offsets`` columns with a
    compile-time bound (entries < 0 are masked), which is CUDA-graph friendly;
    otherwise ``counts`` gives the per-row valid prefix length.

    For FP8 E4M3 caches pass the per-token ``k_scale`` / ``v_scale`` vectors
    (indexed by cache slot); scales are applied per 128-dim group after the
    dots, which is exact for the per-128 power-of-two UE8M0 scales.
    """
    T, H, D = query.shape
    out = torch.empty_like(query)
    if T == 0:
        return out
    scale_kv = k_scale is not None
    if scale_kv:
        if v_scale is None:
            raise ValueError("FP8 sparse attention requires both k_scale and v_scale")
        if k_cache.dtype != torch.float8_e4m3fn:
            raise ValueError("scales were provided for a non-FP8 KV cache")
    if D % 128:
        raise ValueError(f"head_dim must be a multiple of 128, got {D}")
    num_groups = D // 128
    if num_groups & (num_groups - 1):
        raise ValueError(f"num scale groups must be a power of two, got {num_groups}")
    if num_groups > 2:
        raise ValueError(f"head_dim {D} (num_groups={num_groups}) is not supported")
    if scale_kv:
        if k_scale.dim() != 2 or k_scale.shape[1] != num_groups:
            raise ValueError(
                f"k_scale must have shape [rows, {num_groups}], got {tuple(k_scale.shape)}")
        if v_scale.shape != k_scale.shape:
            raise ValueError(
                f"v_scale {tuple(v_scale.shape)} != k_scale {tuple(k_scale.shape)}")
    if not (HAS_TRITON and query.is_cuda):
        return _torch_sparse_attention(
            query, k_cache, v_cache, row_offsets, counts, scale,
            fixed_topk=fixed_topk, k_scale=k_scale, v_scale=v_scale)
    q = query.contiguous()
    row_offsets = row_offsets.to(torch.int32).contiguous()
    topk = row_offsets.shape[1]
    if topk == 0:
        out.zero_()
        return out
    log2e = 1.4426950408889634
    k_scale_arg = k_scale if scale_kv else k_cache
    v_scale_arg = v_scale if scale_kv else k_cache
    # Small key tiles keep per-thread register pressure low: BLOCK_N=64 hit
    # the 255-register cap (12% occupancy) on H100, while BLOCK_N=16 measured
    # ~1.9x faster on prefill shapes.
    BLOCK_N = 16
    if fixed_topk:
        # Tiny decode batches need head-splitting + aggressive KV splitting to
        # fill the SMs; larger batches keep all heads in one program (single
        # K/V load) and only split keys.
        BLOCK_H = 4 if T <= 4 else min(16, max(4, triton.next_power_of_2(H)))
        head_blocks = triton.cdiv(H, BLOCK_H)
        splits = _pick_splits(T, head_blocks, topk, BLOCK_N, _sm_count(query.device))
        if splits > 1:
            chunk = triton.cdiv(topk, splits)
            chunk = triton.cdiv(chunk, BLOCK_N) * BLOCK_N
            m = torch.empty((T, splits, H), dtype=torch.float32, device=query.device)
            l = torch.empty((T, splits, H), dtype=torch.float32, device=query.device)
            acc = torch.empty((T, splits, H, D), dtype=torch.float32,
                              device=query.device)
            _sparse_mqa_split_kernel[(T, head_blocks, splits)](
                q, k_cache, v_cache, row_offsets,
                m, l, acc,
                k_scale_arg, v_scale_arg,
                float(scale) * log2e,
                q.stride(0), q.stride(1), row_offsets.stride(0),
                H=H, D=D, BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N,
                TOPK=topk, SPLITS=splits, CHUNK=chunk,
                SCALE_KV=scale_kv, NUM_GROUPS=num_groups,
                SCALE_BLOCK_STRIDE=k_cache.stride(0),
                SCALE_BLOCK_SIZE=k_cache.shape[1],
                num_warps=4, num_stages=2,
            )
            _sparse_mqa_combine_kernel[(T, head_blocks, triton.cdiv(D, 64))](
                m, l, acc, out,
                out.stride(0), out.stride(1),
                H=H, D=D, BLOCK_H=BLOCK_H, BLOCK_D=min(64, D),
                SPLITS=splits, num_warps=4,
            )
            return out
        counts_arg = row_offsets
    else:
        BLOCK_H = min(16, max(4, triton.next_power_of_2(H)))
        head_blocks = triton.cdiv(H, BLOCK_H)
        assert counts is not None
        counts_arg = counts.to(torch.int32).contiguous()

    _sparse_mqa_kernel[(T, head_blocks)](
        q, k_cache, v_cache, row_offsets, counts_arg, out,
        k_scale_arg, v_scale_arg,
        float(scale) * log2e,
        q.stride(0), q.stride(1),
        row_offsets.stride(0),
        out.stride(0), out.stride(1),
        H=H, D=D, BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N,
        FIXED_TOPK=fixed_topk, TOPK=topk,
        SCALE_KV=scale_kv, NUM_GROUPS=num_groups,
        SCALE_BLOCK_STRIDE=k_cache.stride(0),
        SCALE_BLOCK_SIZE=k_cache.shape[1],
        num_warps=4, num_stages=2,
    )
    return out


def _torch_sparse_attention(query, k_cache, v_cache, row_offsets, counts, scale,
                            fixed_topk: bool = False, k_scale=None, v_scale=None):
    """Pure-torch reference (CPU / tests)."""
    T, H, D = query.shape
    esz = k_cache.element_size()
    k_flat = torch.as_strided(
        k_cache,
        ((k_cache.untyped_storage().nbytes() // esz) - k_cache.storage_offset(),),
        (1,), k_cache.storage_offset())
    v_flat = torch.as_strided(
        v_cache,
        ((v_cache.untyped_storage().nbytes() // esz) - v_cache.storage_offset(),),
        (1,), v_cache.storage_offset())
    kf = k_flat.view(-1, D)
    vf = v_flat.view(-1, D)
    scale_block_stride = k_cache.stride(0)
    block_size = k_cache.shape[1]
    scale_kv = k_scale is not None
    out = torch.zeros(T, H, D, dtype=query.dtype, device=query.device)
    for t in range(T):
        if fixed_topk:
            offs = row_offsets[t].to(torch.long)
            offs = offs[offs >= 0]
        else:
            c = int(counts[t].item())
            offs = row_offsets[t, :c].to(torch.long)
            offs = offs[offs >= 0]
        if offs.numel() == 0:
            continue
        k = kf[offs].float()      # offsets are element offsets into k_cache
        v = vf[offs].float()
        if scale_kv:
            blk = offs // scale_block_stride
            tok = (offs - blk * scale_block_stride) // D
            slot = blk * block_size + tok
            num_groups = D // 128
            ks = k_scale[slot].float().unsqueeze(-1)
            vs = v_scale[slot].float().unsqueeze(-1)
            k = (k.view(-1, num_groups, 128) * ks).view(-1, D)
            v = (v.view(-1, num_groups, 128) * vs).view(-1, D)
        qf = query[t].float() * scale
        scores = qf @ k.t()       # [H, C]
        p = torch.softmax(scores, dim=-1)
        out[t] = (p @ v).to(query.dtype)
    return out
