"""Sparse MQA attention kernel for the NemoChonk DSA layers.

Each query token attends over a per-row list of selected KV rows (top-k from
the lightning indexer, or all visible positions when the context fits in the
indexer budget).  K/V live in Kavor's standard paged cache; the caller passes
for every selected key the element offset of its K row inside the flattened
``[num_blocks, block_size, 1, head_dim]`` cache view (the V cache has the same
strides, so the same offset addresses the matching V row).

The kernel is a straightforward online-softmax MQA loop (one program per
query and head tile, ``BLOCK_H`` heads at once) written in Triton so it works
on SM80+ without FlashMLA/FlashInfer SM90+ requirements.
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
        scale_block_stride, block_size,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        FIXED_TOPK: tl.constexpr, TOPK: tl.constexpr,
        SCALE_KV: tl.constexpr, NUM_GROUPS: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h_block = tl.program_id(1)
        offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        q = tl.load(
            q_ptr + t * stride_qt + offs_h[:, None] * stride_qh + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :], other=0.0,
        )

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)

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
            if SCALE_KV:
                scale_blk = row_off // scale_block_stride
                scale_tok = (row_off - scale_blk * scale_block_stride) // D
                scale_slot = tl.where(mask_kv, scale_blk * block_size + scale_tok, 0)
                g_offs = tl.arange(0, NUM_GROUPS)
                ks_g = tl.load(
                    k_scale_ptr + scale_slot[None, :] * NUM_GROUPS + g_offs[:, None],
                    mask=mask_kv[None, :], other=1.0,
                ).to(tl.bfloat16)
                ks_exp = tl.reshape(
                    tl.broadcast_to(
                        ks_g[:, None, :], (NUM_GROUPS, 128, BLOCK_N)),
                    (D, BLOCK_N),
                )

            k = tl.load(
                k_ptr + row_off[None, :] + offs_d[:, None],
                mask=mask_kv[None, :] & mask_d[:, None], other=0.0,
            )
            if SCALE_KV:
                k = k.to(tl.bfloat16) * ks_exp
            qk = tl.dot(q, k).to(tl.float32)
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

            v = tl.load(
                v_ptr + row_off[:, None] + offs_d[None, :],
                mask=mask_kv[:, None] & mask_d[None, :], other=0.0,
            )
            if SCALE_KV:
                g_offs = tl.arange(0, NUM_GROUPS)
                vs_g = tl.load(
                    v_scale_ptr + scale_slot[:, None] * NUM_GROUPS + g_offs[None, :],
                    mask=mask_kv[:, None], other=1.0,
                ).to(tl.bfloat16)
                vs_exp = tl.reshape(
                    tl.broadcast_to(
                        vs_g[:, :, None], (BLOCK_N, NUM_GROUPS, 128)),
                    (BLOCK_N, D),
                )
                v = v.to(tl.bfloat16) * vs_exp
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)

        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)
        out = tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + t * stride_ot_out + offs_h[:, None] * stride_oh_out + offs_d[None, :],
            out, mask=mask_h[:, None] & mask_d[None, :],
        )


    @triton.jit
    def _sparse_mqa_split_kernel(
        q_ptr, k_ptr, v_ptr, offsets_ptr,
        m_ptr, l_ptr, acc_ptr,
        k_scale_ptr, v_scale_ptr,
        scale_log2,
        stride_qt, stride_qh, stride_ot,
        scale_block_stride, block_size,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
        TOPK: tl.constexpr, SPLITS: tl.constexpr, CHUNK: tl.constexpr,
        SCALE_KV: tl.constexpr, NUM_GROUPS: tl.constexpr,
    ):
        """Split-KV sparse MQA: each program covers one key chunk."""
        t = tl.program_id(0).to(tl.int64)
        h_block = tl.program_id(1)
        split = tl.program_id(2)
        offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        q = tl.load(
            q_ptr + t * stride_qt + offs_h[:, None] * stride_qh + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :], other=0.0,
        )
        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
        idx_base = offsets_ptr + t * stride_ot
        chunk_start = split * CHUNK
        for it in tl.static_range(0, CHUNK, BLOCK_N):
            local = it + tl.arange(0, BLOCK_N)
            offs_n = chunk_start + local
            mask_n = (local < CHUNK) & (offs_n < TOPK)
            row_off = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
            mask_kv = mask_n & (row_off >= 0)
            if SCALE_KV:
                scale_blk = row_off // scale_block_stride
                scale_tok = (row_off - scale_blk * scale_block_stride) // D
                scale_slot = tl.where(mask_kv, scale_blk * block_size + scale_tok, 0)
                g_offs = tl.arange(0, NUM_GROUPS)
                ks_g = tl.load(
                    k_scale_ptr + scale_slot[None, :] * NUM_GROUPS + g_offs[:, None],
                    mask=mask_kv[None, :], other=1.0,
                ).to(tl.bfloat16)
                ks_exp = tl.reshape(
                    tl.broadcast_to(
                        ks_g[:, None, :], (NUM_GROUPS, 128, BLOCK_N)),
                    (D, BLOCK_N),
                )
            k = tl.load(
                k_ptr + row_off[None, :] + offs_d[:, None],
                mask=mask_kv[None, :] & mask_d[:, None], other=0.0,
            )
            if SCALE_KV:
                k = k.to(tl.bfloat16) * ks_exp
            qk = tl.dot(q, k).to(tl.float32)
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
            v = tl.load(
                v_ptr + row_off[:, None] + offs_d[None, :],
                mask=mask_kv[:, None] & mask_d[None, :], other=0.0,
            )
            if SCALE_KV:
                g_offs = tl.arange(0, NUM_GROUPS)
                vs_g = tl.load(
                    v_scale_ptr + scale_slot[:, None] * NUM_GROUPS + g_offs[None, :],
                    mask=mask_kv[:, None], other=1.0,
                ).to(tl.bfloat16)
                vs_exp = tl.reshape(
                    tl.broadcast_to(
                        vs_g[:, :, None], (BLOCK_N, NUM_GROUPS, 128)),
                    (BLOCK_N, D),
                )
                v = v.to(tl.bfloat16) * vs_exp
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        base = (t * SPLITS + split) * H
        tl.store(m_ptr + base + offs_h, e_max, mask=mask_h)
        tl.store(l_ptr + base + offs_h, e_sum, mask=mask_h)
        tl.store(
            acc_ptr + (base + offs_h[:, None]).to(tl.int64) * D + offs_d[None, :],
            acc, mask=mask_h[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _sparse_mqa_combine_kernel(
        m_ptr, l_ptr, acc_ptr, out_ptr,
        stride_ot_out, stride_oh_out,
        H: tl.constexpr, D: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr, SPLITS: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h_block = tl.program_id(1)
        offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        gmax = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        gl = tl.zeros([BLOCK_H], dtype=tl.float32)
        gacc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
        for split in tl.static_range(SPLITS):
            base = (t * SPLITS + split) * H
            ms = tl.load(m_ptr + base + offs_h, mask=mask_h, other=-float("inf"))
            ls = tl.load(l_ptr + base + offs_h, mask=mask_h, other=0.0)
            as_ = tl.load(
                acc_ptr + (base + offs_h[:, None]).to(tl.int64) * D + offs_d[None, :],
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
            out_ptr + t * stride_ot_out + offs_h[:, None] * stride_oh_out + offs_d[None, :],
            out, mask=mask_h[:, None] & mask_d[None, :],
        )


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
    (indexed by cache slot); values are dequantized in registers before the
    bf16 tensor-core dots.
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
    if fixed_topk:
        counts_arg = row_offsets
    else:
        assert counts is not None
        counts_arg = counts.to(torch.int32).contiguous()
    BLOCK_H = min(16, triton.next_power_of_2(H))
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_N = 64
    log2e = 1.4426950408889634
    head_blocks = triton.cdiv(H, BLOCK_H)
    scale_block_stride = k_cache.stride(0)
    block_size = k_cache.shape[1]
    k_scale_arg = k_scale if scale_kv else k_cache
    v_scale_arg = v_scale if scale_kv else k_cache
    if fixed_topk and T * head_blocks <= 16 and topk >= 256:
        splits = 16 if topk >= 1024 else 8
        chunk = triton.cdiv(topk, splits)
        chunk = triton.cdiv(chunk, BLOCK_N) * BLOCK_N
        m = torch.empty((T, splits, H), dtype=torch.float32, device=query.device)
        l = torch.empty((T, splits, H), dtype=torch.float32, device=query.device)
        acc = torch.empty((T, splits, H, D), dtype=torch.float32, device=query.device)
        _sparse_mqa_split_kernel[(T, head_blocks, splits)](
            q, k_cache, v_cache, row_offsets,
            m, l, acc,
            k_scale_arg, v_scale_arg,
            float(scale) * log2e,
            q.stride(0), q.stride(1), row_offsets.stride(0),
            scale_block_stride, block_size,
            H=H, D=D, BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
            TOPK=topk, SPLITS=splits, CHUNK=chunk,
            SCALE_KV=scale_kv, NUM_GROUPS=num_groups,
            num_warps=4, num_stages=2,
        )
        _sparse_mqa_combine_kernel[(T, head_blocks)](
            m, l, acc, out,
            out.stride(0), out.stride(1),
            H=H, D=D, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D, SPLITS=splits,
            num_warps=4,
        )
        return out
    grid = (T, head_blocks)
    _sparse_mqa_kernel[grid](
        q, k_cache, v_cache, row_offsets, counts_arg, out,
        k_scale_arg, v_scale_arg,
        float(scale) * log2e,
        q.stride(0), q.stride(1),
        row_offsets.stride(0),
        out.stride(0), out.stride(1),
        scale_block_stride, block_size,
        H=H, D=D, BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        FIXED_TOPK=fixed_topk, TOPK=topk,
        SCALE_KV=scale_kv, NUM_GROUPS=num_groups,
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
