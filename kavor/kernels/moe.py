import os
from time import perf_counter

import torch
import torch.nn.functional as F

from kavor.kernels.device_configs import moe_triton_config

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:      # CPU-only: fall back to the torch reference.
    HAS_TRITON = False


# Block alignment granularity. Every hit expert is padded up to block_m rows.
# Too coarse wastes compute on small batches; too fine fragments the prefill
# GEMM's M dimension and makes an expert span multiple aligned blocks (its
# weights are read once per block). When the expert count is known, choose the
# smallest 16-row tile that holds the average routes per expert up to 32;
# larger averages fall back to the slot-count schedule. KAVOR_MOE_BLOCK_M
# overrides.
def pick_block_m(num_slots: int, num_experts: int | None = None) -> int:
    override = os.environ.get("KAVOR_MOE_BLOCK_M")
    if override:
        return int(override)
    if num_experts and num_experts > 0:
        if num_slots <= 16 * num_experts:
            return 16
        if num_slots <= 32 * num_experts:
            return 32
    if num_slots <= 16384:
        return 16
    if num_slots <= 65536:
        return 32
    return 64


def aligned_num_blocks(num_slots: int, num_experts: int, block_m: int) -> int:
    """Upper bound on aligned blocks: any non-empty expert owns <= c_e blocks,
    so the total is at most S = num_slots (the old +E bound is far looser at
    small batch and still static)."""
    return max(1, min((num_slots + block_m - 1) // block_m + num_experts,
                      num_slots))


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder slots so each expert is contiguous and block_m-aligned.

    Inputs:
        topk_ids:    [T, top_k] int, expert index per token slot.
        num_experts: int, E.
        block_m:     int, rows per aligned block.

    Returns:
        sorted_ids: [num_blocks * block_m] int32, token index per aligned row;
                    padding rows hold the sentinel T.
        expert_ids: [num_blocks] int32, expert owning each block; -1 for
                    invalid (tail padding) blocks.
        slot_rows:  [T * top_k] int32, aligned row of each flattened slot
                    (``slot_rows[t * top_k + k]``). The unpermute pass reads
                    the per-slot outputs through this inverse permutation.

    num_blocks is bounded by ``aligned_num_blocks``.
    """
    if HAS_TRITON and topk_ids.is_cuda and num_experts <= 2048:
        return moe_align_block_size_triton(topk_ids, num_experts, block_m)
    return moe_align_block_size_torch(topk_ids, num_experts, block_m)


def build_host_moe_alignment(host_ids, num_experts, device=None, block_m=None):
    """Deterministic CPU alignment so host can map routes to aligned rows."""
    if block_m is None:
        block_m = pick_block_m(host_ids.numel(), num_experts)
    sorted_ids, expert_ids, slot_rows = moe_align_block_size_torch(
        host_ids, num_experts, block_m)
    aligned = (sorted_ids, expert_ids, slot_rows)
    if device is not None:
        aligned = tuple(t.to(device) for t in aligned)
    return aligned, slot_rows


def moe_align_block_size_torch(topk_ids, num_experts, block_m):
    """Reference implementation (CPU fallback). Many tiny ops (~0.17 ms per
    layer); use the Triton path on GPU."""
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    device = topk_ids.device

    flat = topk_ids.reshape(-1).clamp(0, num_experts - 1).to(torch.int64)
    # Stable sort keeps slot order within each expert (reproducible for diffing).
    sorted_experts, order = torch.sort(flat, stable=True)
    # Do not use torch.bincount: its output length depends on max(element) and
    # it syncs D2H internally, which breaks CUDA graph capture. scatter_add_
    # has a static shape and never syncs.
    counts = torch.zeros(num_experts, dtype=torch.int64, device=device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    padded_counts = (counts + block_m - 1) // block_m * block_m
    expert_offsets = torch.cumsum(counts, 0) - counts
    pad_offsets = torch.cumsum(padded_counts, 0) - padded_counts
    num_pad_slots = pad_offsets[-1] + padded_counts[-1]
    # Map each sorted slot position to its unique aligned destination row.
    dst = pad_offsets[sorted_experts] + (
        torch.arange(num_slots, device=device) - expert_offsets[sorted_experts])

    num_blocks = aligned_num_blocks(num_slots, num_experts, block_m)
    sorted_ids = torch.full(
        (num_blocks * block_m,), num_tokens, dtype=torch.int32, device=device)
    # order holds slot indices; divide by top_k to get token indices.
    sorted_ids.scatter_(
        0, dst, torch.div(order, top_k, rounding_mode="floor").to(torch.int32))

    block_starts = torch.arange(num_blocks, device=device) * block_m
    # right=True skips duplicate offsets from empty experts, landing exactly on
    # the expert that owns the block.
    expert_ids = torch.searchsorted(pad_offsets, block_starts, right=True) - 1
    expert_ids = torch.where(
        block_starts < num_pad_slots,
        expert_ids.clamp(0, num_experts - 1),
        expert_ids.new_full((), -1),
    ).to(torch.int32)
    return sorted_ids, expert_ids, dst.to(torch.int32)


@triton.jit
def moe_topk_router_kernel(
    logits_ptr, ids_ptr, weights_ptr,
    num_experts, TOP_K: tl.constexpr, BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Top-k of exp(x - max) + renormalize, one launch per token row.

    Non-finite logits are clamped in-register (previously a separate
    ``torch.nan_to_num`` kernel), the top-k values are collected in a
    ``BLOCK_K`` vector and normalized in the same program (previously a second
    kernel). Grid: (T,).
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    x = tl.load(logits_ptr + row * num_experts + offs,
                mask=offs < num_experts, other=-float("inf")).to(tl.float32)
    x = tl.where(x != x, -1e30, x)
    x = tl.minimum(tl.maximum(x, -1e30), 1e30)
    e = tl.exp(x - tl.max(x, 0))
    e = tl.where(offs < num_experts, e, -1.0)

    kk = tl.arange(0, BLOCK_K)
    top_vals = tl.zeros((BLOCK_K,), dtype=tl.float32)
    base = row * TOP_K
    for k in tl.static_range(TOP_K):
        v = tl.max(e, 0)
        i = tl.min(tl.where(e == v, offs, num_experts), 0)
        top_vals = tl.where(kk == k, v, top_vals)
        tl.store(ids_ptr + base + k, i.to(tl.int32))
        e = tl.where(offs == i, -1.0, e)      # exp values are >= 0
    denom = tl.sum(top_vals, 0)
    tl.store(weights_ptr + base + kk,
             (top_vals / denom).to(weights_ptr.dtype.element_ty),
             mask=kk < TOP_K)


def moe_topk_router(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Routing weights (bf16) and expert ids (int32) from (T, E) logits."""
    num_tokens, num_experts = logits.shape
    if not (HAS_TRITON and logits.is_cuda):
        # Non-finite logits (e.g. a padding row reading a stale state) make
        # every comparison false; clamp to a finite floor first.
        logits = torch.nan_to_num(logits, nan=-1e30, posinf=-1e30, neginf=-1e30)
        probs = torch.softmax(logits.float(), dim=-1)
        values, ids = torch.topk(probs, top_k, dim=-1)
        values = values / values.sum(dim=-1, keepdim=True)
        return values.to(logits.dtype), ids.to(torch.int32)
    ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=logits.device)
    weights = torch.empty((num_tokens, top_k), dtype=torch.bfloat16, device=logits.device)
    moe_topk_router_kernel[(num_tokens,)](
        logits, ids, weights, num_experts,
        TOP_K=top_k, BLOCK_E=max(triton.next_power_of_2(num_experts), 16),
        BLOCK_K=max(triton.next_power_of_2(top_k), 1),
        num_warps=1)
    return weights, ids


@triton.jit
def moe_rank_kernel(ids_ptr, counts_ptr, pos_ptr, num_slots, BLOCK: tl.constexpr):
    """Count slots per expert and record each slot's rank within its expert.

    ``pos[i]`` is the atomic rank, so the scatter needs no sort (order within
    an expert is non-deterministic). Grid: (ceil(num_slots / BLOCK),).
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_slots
    expert = tl.load(ids_ptr + offs, mask=mask, other=0)
    rank = tl.atomic_add(counts_ptr + expert, 1, mask=mask)
    tl.store(pos_ptr + offs, rank, mask=mask)


@triton.jit
def moe_offsets_kernel(
    counts_ptr, pad_ptr, total_ptr,
    NUM_EXPERTS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Per-expert padded prefix offsets and the total aligned row count.
    Grid: (1,)."""
    offs = tl.arange(0, BLOCK_E)
    mask = offs < NUM_EXPERTS
    counts = tl.load(counts_ptr + offs, mask=mask, other=0)
    padded = (counts + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    tl.store(pad_ptr + offs, tl.cumsum(padded, 0) - padded, mask=mask)
    tl.store(total_ptr, tl.sum(padded, 0))


@triton.jit
def moe_scatter_kernel(
    ids_ptr, pos_ptr, pad_ptr, sid_ptr, row_ptr,
    num_slots, TOP_K: tl.constexpr, BLOCK: tl.constexpr,
):
    """Place each slot at ``pad_offset[expert] + rank`` (unique per slot).

    Records the destination both in ``row_ptr[slot]`` (the inverse permutation
    the unpermute pass needs) and in ``sid_ptr[row]`` (token index the GEMMs
    gather). Grid: (ceil(num_slots / BLOCK),).
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < num_slots
    expert = tl.load(ids_ptr + i, mask=mask, other=0)
    dst = (tl.load(pad_ptr + expert, mask=mask, other=0)
           + tl.load(pos_ptr + i, mask=mask, other=0))
    tl.store(sid_ptr + dst, i // TOP_K, mask=mask)
    tl.store(row_ptr + i, dst, mask=mask)


@triton.jit
def moe_expert_ids_kernel(
    pad_ptr, eid_ptr, total_ptr,
    NUM_EXPERTS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Find the expert owning each aligned block.

    Inputs:
        pad_ptr:   [E] int32, aligned start offset per expert.
        total_ptr: [1] int32, total aligned rows.
        NUM_EXPERTS, BLOCK_M, BLOCK_E: constexpr.
    Output:
        eid_ptr: [num_blocks] int32, expert per block; -1 past total_ptr.
    Grid: (num_blocks,)

    Owner = last expert with pad_offset <= block_start. Empty experts create
    duplicate offsets but own an empty range, so the "last <=" rule skips them
    and stays unique for non-empty experts.
    """
    block_start = tl.program_id(0) * BLOCK_M
    offs = tl.arange(0, BLOCK_E)
    pad = tl.load(pad_ptr + offs, mask=offs < NUM_EXPERTS, other=2**31 - 1)
    expert = tl.sum((pad <= block_start).to(tl.int32), 0) - 1
    expert = tl.where(block_start < tl.load(total_ptr), tl.maximum(expert, 0), -1)
    tl.store(eid_ptr + tl.program_id(0), expert)


def moe_align_block_size_triton(topk_ids, num_experts, block_m):
    """Triton path for moe_align_block_size (same contract)."""
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    device = topk_ids.device
    num_blocks = aligned_num_blocks(num_slots, num_experts, block_m)
    grid = ((num_slots + 1023) // 1024,)

    flat = topk_ids.reshape(-1).clamp(0, num_experts - 1).to(torch.int32)
    counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    pos = torch.empty(num_slots, dtype=torch.int32, device=device)
    moe_rank_kernel[grid](flat, counts, pos, num_slots, BLOCK=1024)

    pad_offsets = torch.empty(num_experts, dtype=torch.int32, device=device)
    total = torch.empty(1, dtype=torch.int32, device=device)
    moe_offsets_kernel[(1,)](
        counts, pad_offsets, total,
        NUM_EXPERTS=num_experts, BLOCK_M=block_m,
        BLOCK_E=max(triton.next_power_of_2(num_experts), 16))

    sorted_ids = torch.full(
        (num_blocks * block_m,), num_tokens, dtype=torch.int32, device=device)
    slot_rows = torch.empty(num_slots, dtype=torch.int32, device=device)
    moe_scatter_kernel[grid](
        flat, pos, pad_offsets, sorted_ids, slot_rows,
        num_slots, TOP_K=top_k, BLOCK=1024)

    expert_ids = torch.empty(num_blocks, dtype=torch.int32, device=device)
    moe_expert_ids_kernel[(num_blocks,)](
        pad_offsets, expert_ids, total,
        NUM_EXPERTS=num_experts, BLOCK_M=block_m,
        BLOCK_E=max(triton.next_power_of_2(num_experts), 16))
    return sorted_ids, expert_ids, slot_rows


@triton.jit
def moe_gate_up_kernel(
    x_ptr, sid_ptr, eid_ptr, slot_ptr, w_ptr, s_ptr, out_ptr,
    num_tokens, hidden_size, local_inter, inter_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,      # tile width over the intermediate dim
    BLOCK_K: tl.constexpr,      # K tile; 128 on the scale path
    HAS_SCALE: tl.constexpr,
    HAS_SLOT_MAP: tl.constexpr,
):
    """Grouped gate/up GEMM + ``silu(gate) * up``, one tile per program.

    Each program computes the matching gate and up N-tiles in one K sweep and
    stores the activated result, so the 2L-wide intermediate never hits HBM.
    With ``HAS_SLOT_MAP`` the expert id is translated through ``slot_ptr`` to a
    GPU cache slot; ``slot < 0`` skips blocks not resident in this wave.
    Grid: (NB, local_inter / BLOCK_N); out is [NB * BLOCK_M, local_inter].
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(eid_ptr + pid_m)
    if expert < 0:      # no valid tokens in this (tail padding) block
        return
    if HAS_SLOT_MAP:
        slot = tl.load(slot_ptr + expert)
        if slot < 0:
            return
    else:
        slot = expert

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    slot_tokens = tl.load(sid_ptr + rows)
    valid = slot_tokens < num_tokens
    tok = tl.where(valid, slot_tokens, 0).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    e_off = slot.to(tl.int64)
    gate_w = w_ptr + e_off * (2 * local_inter) * hidden_size
    up_w = gate_w + local_inter * hidden_size
    wg_ptrs = gate_w + offs_k[:, None] + offs_n[None, :] * hidden_size
    wu_ptrs = up_w + offs_k[:, None] + offs_n[None, :] * hidden_size
    x_ptrs = x_ptr + tok[:, None] * hidden_size + offs_k[None, :]

    if HAS_SCALE:
        # BLOCK_N <= 64 keeps each tile inside one 128-wide scale block; gate
        # and up rows live in different scale blocks of the stacked 2L weight.
        kb = hidden_size // 128
        n_start = pid_n * BLOCK_N
        s_gate = s_ptr + (e_off * inter_blocks + n_start // 128) * kb
        s_up = s_ptr + (e_off * inter_blocks + (local_inter + n_start) // 128) * kb

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # Use range (not unrolling) so Triton software-pipelines the K loop.
    if HAS_SCALE:
        SUB: tl.constexpr = 128
        NSUB: tl.constexpr = BLOCK_K // SUB
        offs_ks = tl.arange(0, SUB)
        for k0 in range(0, hidden_size, BLOCK_K):
            for j in tl.static_range(NSUB):
                kk = k0 + j * SUB
                x_tile = tl.load(
                    x_ptr + tok[:, None] * hidden_size
                    + (kk + offs_ks)[None, :],
                    mask=valid[:, None], other=0.0)
                wg = tl.load(
                    gate_w + offs_n[:, None].to(tl.int64) * hidden_size
                    + (kk + offs_ks)[None, :]).to(tl.bfloat16)
                wu = tl.load(
                    up_w + offs_n[:, None].to(tl.int64) * hidden_size
                    + (kk + offs_ks)[None, :]).to(tl.bfloat16)
                kb_idx = kk // SUB
                acc_g += tl.dot(x_tile, tl.trans(wg)) * tl.load(
                    s_gate + kb_idx).to(tl.float32)
                acc_u += tl.dot(x_tile, tl.trans(wu)) * tl.load(
                    s_up + kb_idx).to(tl.float32)
    else:
        for k0 in range(0, hidden_size, BLOCK_K):
            x_tile = tl.load(x_ptrs, mask=valid[:, None], other=0.0)
            wg = tl.load(wg_ptrs).to(tl.bfloat16)
            wu = tl.load(wu_ptrs).to(tl.bfloat16)
            acc_g += tl.dot(x_tile, wg)
            acc_u += tl.dot(x_tile, wu)
            x_ptrs += BLOCK_K
            wg_ptrs += BLOCK_K
            wu_ptrs += BLOCK_K

    y = acc_g * tl.sigmoid(acc_g) * acc_u       # silu(gate) * up
    out_ptrs = out_ptr + rows[:, None] * local_inter + offs_n[None, :]
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=valid[:, None])


@triton.jit
def moe_down_kernel(
    x2_ptr, sid_ptr, eid_ptr, slot_ptr, w_ptr, s_ptr, out_ptr,
    num_tokens, hidden_size, local_inter,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,      # tile width over the hidden dim
    BLOCK_K: tl.constexpr,      # K tile over the inter dim
    HAS_SCALE: tl.constexpr,
    HAS_SLOT_MAP: tl.constexpr,
):
    """Grouped down GEMM, one result row per aligned slot.

    Inputs:
        x2_ptr:      [NB * BLOCK_M, L] bf16, silu(gate) * up per aligned row.
        sid_ptr:     [NB * BLOCK_M] int32, token index per aligned row.
        eid_ptr:     [NB] int32, expert per block (-1 = skip).
        slot_ptr:    [E] int32 expert -> GPU slot map (or dummy when disabled).
        w_ptr:       [S, H, L] down weights (S = E without offload).
        s_ptr:       [S, H/128, L/128] fp32 block scales, or a dummy pointer
                     when HAS_SCALE is false.
        num_tokens:  runtime T.
        hidden_size: runtime H.
        local_inter: runtime L (already TP-sharded).
    Output:
        out_ptr: [NB * BLOCK_M, H] bf16, the unweighted expert output per
                 aligned slot. ``moe_unpermute_sum_kernel`` folds the routing
                 weights and sums a token's top_k slots, so no zero-fill and
                 no fp32 atomics are needed here.
    Grid: (NB, H / BLOCK_N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(eid_ptr + pid_m)
    if expert < 0:
        return
    if HAS_SLOT_MAP:
        slot = tl.load(slot_ptr + expert)
        if slot < 0:
            return
    else:
        slot = expert

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    slot_tokens = tl.load(sid_ptr + rows)
    valid = slot_tokens < num_tokens
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    e_off = slot.to(tl.int64)
    w_base = w_ptr + e_off * hidden_size * local_inter
    w_ptrs = w_base + offs_k[:, None] + offs_n[None, :] * local_inter
    x2_ptrs = x2_ptr + rows[:, None] * local_inter + offs_k[None, :]

    if HAS_SCALE:
        n_blk = (pid_n * BLOCK_N) // 128   # 128-wide scale block for this tile
        s_base = s_ptr + (e_off * (hidden_size // 128) + n_blk) * (local_inter // 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if HAS_SCALE:
        SUB: tl.constexpr = 128
        NSUB: tl.constexpr = BLOCK_K // SUB
        offs_ks = tl.arange(0, SUB)
        for k0 in range(0, local_inter, BLOCK_K):
            for j in tl.static_range(NSUB):
                kk = k0 + j * SUB
                x_tile = tl.load(
                    x2_ptr + rows[:, None] * local_inter
                    + (kk + offs_ks)[None, :],
                    mask=valid[:, None], other=0.0)
                w = tl.load(
                    w_base + offs_n[:, None].to(tl.int64) * local_inter
                    + (kk + offs_ks)[None, :]).to(tl.bfloat16)
                acc += tl.dot(x_tile, tl.trans(w)) * tl.load(
                    s_base + kk // SUB).to(tl.float32)
    else:
        for k0 in range(0, local_inter, BLOCK_K):
            x_tile = tl.load(x2_ptrs, mask=valid[:, None], other=0.0)
            w = tl.load(w_ptrs).to(tl.bfloat16)
            acc += tl.dot(x_tile, w)
            x2_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    out_ptrs = out_ptr + rows[:, None] * hidden_size + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=valid[:, None])


@triton.jit
def moe_direct_gate_up_kernel(
    x_ptr, ids_ptr, w_ptr, s_ptr, out_ptr,
    shared_w_ptr, shared_s_ptr, shared_out_ptr,
    hidden_size, local_inter, inter_blocks, num_tokens,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    """Route-per-slot gate/up GEMM + silu(gate)*up without route alignment.

    Small decode batches give each routed expert its own token; sorting and
    block-aligning eight slots costs five metadata kernels per layer.  This
    kernel uses the same 128-wide block-scale tensor-core dot order as the
    grouped path, keeping outputs bitwise identical while skipping alignment.
    With ``HAS_SHARED`` an extra program row (index ``routes``) computes the
    dense shared-expert gate/up + SiLU on the same grid, so the shared expert
    overlaps the routed experts in one launch instead of serializing before
    them.
    """
    route = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_routes = num_tokens * TOP_K
    if HAS_SHARED and route == num_routes:
        offs_t = tl.arange(0, 16)
        tm = offs_t < num_tokens
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = on < local_inter
        kb = hidden_size // 128
        n_block = (pid_n * BLOCK_N) // 128
        s_gate = shared_s_ptr + n_block * kb
        s_up = shared_s_ptr + (local_inter // 128 + n_block) * kb
        gate_w = shared_w_ptr + on.to(tl.int64) * hidden_size
        up_w = gate_w + local_inter * hidden_size
        acc_g = tl.zeros((16, BLOCK_N), tl.float32)
        acc_u = tl.zeros((16, BLOCK_N), tl.float32)
        for kk in range(0, hidden_size, 128):
            rk = kk + tl.arange(0, 128)
            xv = tl.load(
                x_ptr + offs_t[:, None].to(tl.int64) * hidden_size
                + rk[None, :], mask=tm[:, None], other=0.0)
            wg = tl.load(
                gate_w[None, :] + rk[:, None],
                mask=nm[None, :], other=0.0).to(tl.bfloat16)
            wu = tl.load(
                up_w[None, :] + rk[:, None],
                mask=nm[None, :], other=0.0).to(tl.bfloat16)
            sg = tl.load(s_gate + kk // 128).to(tl.float32)
            su = tl.load(s_up + kk // 128).to(tl.float32)
            acc_g += tl.dot(xv, wg) * sg
            acc_u += tl.dot(xv, wu) * su
        g = acc_g.to(tl.bfloat16).to(tl.float32)
        u = acc_u.to(tl.bfloat16).to(tl.float32)
        y = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
        tl.store(
            shared_out_ptr + offs_t[:, None].to(tl.int64) * local_inter
            + on[None, :], y, mask=tm[:, None] & nm[None, :])
        return
    tok = route // TOP_K
    expert = tl.load(ids_ptr + route).to(tl.int64)
    om = tl.arange(0, 16)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, 128)
    gate_w = w_ptr + expert * (2 * local_inter) * hidden_size
    up_w = gate_w + local_inter * hidden_size
    kb = hidden_size // 128
    n_start = pid_n * BLOCK_N
    s_gate = s_ptr + (expert * inter_blocks + n_start // 128) * kb
    s_up = s_ptr + (expert * inter_blocks + (local_inter + n_start) // 128) * kb
    acc_g = tl.zeros((16, BLOCK_N), tl.float32)
    acc_u = tl.zeros((16, BLOCK_N), tl.float32)
    x_row = x_ptr + tok.to(tl.int64) * hidden_size
    NSUB: tl.constexpr = BLOCK_K // 128
    for k0 in range(0, hidden_size, BLOCK_K):
        for j in tl.static_range(NSUB):
            kk = k0 + j * 128
            rk = kk + offs_k
            xv = tl.load(x_row + rk)
            xt = tl.broadcast_to(xv[None, :], (16, 128))
            wg = tl.load(
                gate_w + on[:, None].to(tl.int64) * hidden_size
                + rk[None, :]).to(tl.bfloat16)
            wu = tl.load(
                up_w + on[:, None].to(tl.int64) * hidden_size
                + rk[None, :]).to(tl.bfloat16)
            s_g = tl.load(s_gate + kk // 128).to(tl.float32)
            s_u = tl.load(s_up + kk // 128).to(tl.float32)
            acc_g += tl.dot(xt, tl.trans(wg)) * s_g
            acc_u += tl.dot(xt, tl.trans(wu)) * s_u
    y = acc_g * tl.sigmoid(acc_g) * acc_u
    out_ptrs = (out_ptr + route.to(tl.int64) * local_inter
                + on[None, :] + om[:, None] * 0)
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty),
             mask=(om[:, None] == 0))


@triton.jit
def moe_direct_down_kernel(
    x2_ptr, ids_ptr, w_ptr, s_ptr, out_ptr,
    shared_x_ptr, shared_w_ptr, shared_s_ptr, shared_out_ptr,
    hidden_size, local_inter, num_tokens,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    """Transposed tensor-core down GEMV for one routed expert slot.

    Output rows are the MMA M dimension (all useful), while the token is
    padded to one 8-wide N column; this halves the padded MMA work versus the
    standard orientation and keeps weights coalesced along K.  With
    ``HAS_SHARED`` the extra program row computes the dense shared-expert down
    projection from the shared gate/up program's activation in the same grid.
    """
    route = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_routes = num_tokens * TOP_K
    if HAS_SHARED and route == num_routes:
        offs_t = tl.arange(0, 16)
        tm = offs_t < num_tokens
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = on < hidden_size
        n_block = (pid_n * BLOCK_N) // 128
        s_base = shared_s_ptr + n_block * (local_inter // 128)
        acc_s = tl.zeros((16, BLOCK_N), tl.float32)
        for kk in range(0, local_inter, 128):
            rk = kk + tl.arange(0, 128)
            xs = tl.load(
                shared_x_ptr + offs_t[:, None].to(tl.int64) * local_inter
                + rk[None, :], mask=tm[:, None], other=0.0)
            ws = tl.load(
                shared_w_ptr + on[None, :].to(tl.int64) * local_inter
                + rk[:, None], mask=nm[None, :], other=0.0).to(tl.bfloat16)
            sc = tl.load(s_base + kk // 128).to(tl.float32)
            acc_s += tl.dot(xs, ws) * sc
        tl.store(
            shared_out_ptr + offs_t[:, None].to(tl.int64) * hidden_size
            + on[None, :], acc_s.to(tl.bfloat16),
            mask=tm[:, None] & nm[None, :])
        return
    expert = tl.load(ids_ptr + route).to(tl.int64)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, 8)
    offs_k = tl.arange(0, 128)
    w_base = w_ptr + expert * hidden_size * local_inter
    n_blk = (pid_n * BLOCK_N) // 128
    s_base = s_ptr + (
        expert * (hidden_size // 128) + n_blk) * (local_inter // 128)
    acc = tl.zeros((BLOCK_N, 8), tl.float32)
    x2_row = x2_ptr + route.to(tl.int64) * local_inter
    NSUB: tl.constexpr = BLOCK_K // 128
    for k0 in range(0, local_inter, BLOCK_K):
        for j in tl.static_range(NSUB):
            kk = k0 + j * 128
            rk = kk + offs_k
            xv = tl.load(x2_row + rk)
            xm = tl.where(cols[None, :] == 0, xv[:, None], 0.0)
            w = tl.load(
                w_base + on[:, None].to(tl.int64) * local_inter
                + rk[None, :]).to(tl.bfloat16)
            acc += tl.dot(w, xm) * tl.load(
                s_base + kk // 128).to(tl.float32)
    out_ptrs = (out_ptr + route.to(tl.int64) * hidden_size
                + on[:, None] + cols[None, :] * 0)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=(cols[None, :] == 0))


@triton.jit
def moe_unpermute_sum_kernel(
    rows_ptr, slot_rows_ptr, w_ptr, out_ptr,
    shared_ptr, gate_ptr,
    hidden_size, TOP_K: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    """Gather a token's top_k aligned rows, weight and sum them.

    Deterministic replacement for the atomic accumulation: slots are summed in
    k order, independent of the (atomic) row assignment inside ``row_ptr``.
    With ``HAS_SHARED`` the gated shared-expert output
    ``shared * sigmoid(gate)`` is folded into the same store pass (the routed
    sum is rounded to bf16 first to match the old two-kernel numerical path).
    Grid: (T, H / BLOCK_N)
    """
    t = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        row = tl.load(slot_rows_ptr + t * TOP_K + k).to(tl.int64)
        w = tl.load(w_ptr + t * TOP_K + k).to(tl.float32)
        v = tl.load(rows_ptr + row * hidden_size + offs).to(tl.float32)
        acc += w * v
    if HAS_SHARED:
        # Match `fused_moe -> bf16 -> sigmoid_mul_add` rounding.
        acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
        g = tl.load(gate_ptr + t).to(tl.float32)
        s = tl.load(shared_ptr + t * hidden_size + offs).to(tl.float32)
        acc += s * tl.sigmoid(g)
    tl.store(out_ptr + t * hidden_size + offs,
             acc.to(out_ptr.dtype.element_ty))


@triton.jit
def moe_direct_unpermute_sum_kernel(
    rows_ptr, w_ptr, out_ptr,
    shared_ptr, gate_ptr,
    hidden_size, TOP_K: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    """Weighted sum of a token's top_k direct-route rows (plus shared expert)."""
    t = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for k in tl.static_range(TOP_K):
        row = t * TOP_K + k
        w = tl.load(w_ptr + row).to(tl.float32)
        v = tl.load(rows_ptr + row.to(tl.int64) * hidden_size + offs).to(tl.float32)
        acc += w * v
    if HAS_SHARED:
        # Match `routed bf16 -> sigmoid_mul_add` rounding.
        acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
        g = tl.load(gate_ptr + t).to(tl.float32)
        s = tl.load(shared_ptr + t.to(tl.int64) * hidden_size + offs).to(tl.float32)
        acc += s * tl.sigmoid(g)
    tl.store(out_ptr + t.to(tl.int64) * hidden_size + offs,
             acc.to(out_ptr.dtype.element_ty))


def pick_gate_up_block_sizes(
    local_inter: int, hidden_size: int, has_scale: bool,
) -> tuple[int, int]:
    """gate/up tile sizes for the fused silu epilogue.

    The kernel keeps both the gate and the up tile resident, so N stays narrow:
    32 on the fp8 path (16KB of weights per pipeline stage) and 64 for bf16.
    """
    if has_scale:
        assert local_inter % 64 == 0 and hidden_size % 128 == 0, (
            f"fp8 block scale requires local_inter/hidden to be multiples of "
            f"64/128, got {local_inter}/{hidden_size}")
        return 32, 128
    block_n = 64 if local_inter % 64 == 0 else 32
    block_k = 64 if hidden_size % 64 == 0 else 32
    assert local_inter % block_n == 0 and hidden_size % block_k == 0
    return block_n, block_k


def pick_gate_up_num_stages(block_n: int, block_k: int, block_m: int) -> int:
    """Pipeline depth that fits the two weight tiles plus x in shared memory."""
    per_stage = (2 * block_n * block_k + block_m * block_k) * 2   # bytes
    return max(1, min(4, (96 * 1024) // per_stage))


def pick_unpermute_block_n(hidden_size: int) -> int:
    for block_n in (256, 128, 64, 32):
        if hidden_size % block_n == 0:
            return block_n
    assert hidden_size % 16 == 0, f"hidden_size must be a multiple of 16, got {hidden_size}"
    return 16


def pick_block_sizes(local_inter: int, hidden_size: int, has_scale: bool) -> tuple[int, int]:
    """down tile sizes. It keeps BLOCK_N=128: at small batch it already has
    H/128 blocks per expert, so it is not short of CTAs like gate/up."""
    if has_scale:
        assert local_inter % 128 == 0 and hidden_size % 128 == 0, (
            f"fp8 block scale requires local_inter/hidden to be multiples of "
            f"128, got {local_inter}/{hidden_size}")
        return 16, 128
    block_n = 128 if hidden_size % 128 == 0 else 64 if hidden_size % 64 == 0 else 32
    block_k = 64 if local_inter % 64 == 0 else 32
    assert hidden_size % block_n == 0 and local_inter % block_k == 0
    return block_n, block_k


def pick_num_stages(block_k: int, block_n: int) -> int:
    """Narrow tiles get a deeper pipeline (smaller shared-memory footprint)."""
    if block_n <= 64:
        return 4
    return 2 if block_k >= 128 else 3


class TritonMoePlan:
    """Reusable buffers/metadata for one MoE forward (shared across waves)."""

    __slots__ = (
        "x", "num_tokens", "hidden_size", "num_experts", "local_inter",
        "has_scale", "top_k", "block_m", "num_blocks", "sorted_ids",
        "expert_ids", "slot_rows", "gate_block_n", "gate_block_k",
        "down_block_n", "down_block_k", "num_warps", "inter_blocks", "act",
        "slot_out", "gate_num_warps", "gate_num_stages",
        "down_num_warps", "down_num_stages",
    )


def prepare_moe_triton_plan(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
    *,
    num_experts: int | None = None,
    alignment: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> TritonMoePlan:
    """Align routes and allocate the per-forward buffers for Triton MoE."""
    num_tokens, hidden_size = x.shape
    slot_count, two_inter, _ = gate_up_proj.shape
    local_inter = two_inter // 2
    num_experts = int(num_experts) if num_experts is not None else int(slot_count)
    has_scale = gate_up_scale is not None
    assert x.dtype == torch.bfloat16, (
        f"MoE kernel only supports bf16 activations, got {x.dtype}")

    num_slots = num_tokens * topk_ids.shape[1]
    block_m = pick_block_m(num_slots)
    if alignment is None:
        sorted_ids, expert_ids, slot_rows = moe_align_block_size(
            topk_ids, num_experts, block_m)
    else:
        sorted_ids, expert_ids, slot_rows = alignment
    num_blocks = expert_ids.numel()
    cfg = moe_triton_config(
        num_tokens, hidden_size, local_inter, has_scale, block_m)
    gate_block_n, gate_block_k = cfg.gate_block_n, cfg.gate_block_k
    down_block_n, down_block_k = cfg.down_block_n, cfg.down_block_k
    # gate/up 只开 4 warps:实测 16k prefill(BLOCK_M=64)改 8 warps 反而慢 ~5%
    # (N 方向只有 32 宽,多出来的 warp 吃不满 tile)。down 的 N 是 128,宽 tile 用 8。
    num_warps = 4 if block_m <= 16 else 8

    plan = TritonMoePlan()
    plan.x = x
    plan.num_tokens = num_tokens
    plan.hidden_size = hidden_size
    plan.num_experts = num_experts
    plan.local_inter = local_inter
    plan.has_scale = has_scale
    plan.top_k = topk_ids.shape[1]
    plan.block_m = block_m
    plan.num_blocks = num_blocks
    plan.sorted_ids = sorted_ids
    plan.expert_ids = expert_ids
    plan.slot_rows = slot_rows
    plan.gate_block_n = gate_block_n
    plan.gate_block_k = gate_block_k
    plan.down_block_n = down_block_n
    plan.down_block_k = down_block_k
    plan.num_warps = num_warps
    plan.gate_num_warps = cfg.gate_warps
    plan.gate_num_stages = cfg.gate_stages
    plan.down_num_warps = cfg.down_warps
    plan.down_num_stages = cfg.down_stages
    plan.inter_blocks = two_inter // 128
    # Offload waves fill every live expert block exactly once across waves.
    plan.act = torch.empty(
        (num_blocks * block_m, local_inter), dtype=x.dtype, device=x.device)
    # Per-slot expert output. No zero-fill and no atomics: the unpermute pass
    # reads a token's top_k rows and sums them deterministically.
    plan.slot_out = torch.empty(
        (num_blocks * block_m, hidden_size), dtype=x.dtype, device=x.device)
    return plan


def launch_moe_triton_wave(
    plan: TritonMoePlan,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
    expert_slot_map: torch.Tensor | None = None,
) -> None:
    """Run gate/up + down for one wave (all mapped experts for single-pass)."""
    x = plan.x
    has_scale = plan.has_scale
    slot_arg = expert_slot_map if expert_slot_map is not None else plan.expert_ids
    has_slot_map = expert_slot_map is not None
    moe_gate_up_kernel[(plan.num_blocks, plan.local_inter // plan.gate_block_n)](
        x, plan.sorted_ids, plan.expert_ids, slot_arg, gate_up_proj,
        gate_up_scale if has_scale else x,
        plan.act,
        plan.num_tokens, plan.hidden_size, plan.local_inter, plan.inter_blocks,
        BLOCK_M=plan.block_m, BLOCK_N=plan.gate_block_n, BLOCK_K=plan.gate_block_k,
        HAS_SCALE=has_scale,
        HAS_SLOT_MAP=has_slot_map,
        num_warps=plan.gate_num_warps,
        num_stages=plan.gate_num_stages,
    )
    moe_down_kernel[(plan.num_blocks, plan.hidden_size // plan.down_block_n)](
        plan.act, plan.sorted_ids, plan.expert_ids, slot_arg, down_proj,
        down_scale if has_scale else x,
        plan.slot_out,
        plan.num_tokens, plan.hidden_size, plan.local_inter,
        BLOCK_M=plan.block_m, BLOCK_N=plan.down_block_n, BLOCK_K=plan.down_block_k,
        HAS_SCALE=has_scale,
        HAS_SLOT_MAP=has_slot_map,
        num_warps=plan.down_num_warps,
        num_stages=plan.down_num_stages,
    )


def finish_moe_triton_plan(
    plan: TritonMoePlan,
    topk_weights: torch.Tensor,
    shared: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    wait_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    x = plan.x
    out = torch.empty(
        (plan.num_tokens, plan.hidden_size), dtype=x.dtype, device=x.device)
    unpermute_block_n = pick_unpermute_block_n(plan.hidden_size)
    has_shared = shared is not None
    if wait_event is not None:
        # Let the shared expert (aux stream) overlap the routed GEMMs, then
        # make the unpermute pass wait for it before reading `shared`.
        torch.cuda.current_stream().wait_event(wait_event)
    moe_unpermute_sum_kernel[(plan.num_tokens, plan.hidden_size // unpermute_block_n)](
        plan.slot_out, plan.slot_rows, topk_weights, out,
        shared if has_shared else x,
        shared_gate if has_shared else x,
        plan.hidden_size, TOP_K=plan.top_k, BLOCK_N=unpermute_block_n,
        HAS_SHARED=has_shared,
        num_warps=4,
    )
    return out


_MOE_DIRECT_GATE_BLOCK_N = 32
_MOE_DIRECT_GATE_BLOCK_K = 256
_MOE_DIRECT_DOWN_BLOCK_N = 32
_MOE_DIRECT_DOWN_BLOCK_K = 128


def _moe_direct_enabled() -> bool:
    return os.environ.get("KAVOR_MOE_DIRECT", "1") not in ("", "0")


def _moe_direct_max_routes() -> int:
    raw = os.environ.get("KAVOR_MOE_DIRECT_MAX_ROUTES")
    if raw not in (None, ""):
        try:
            return int(raw)
        except ValueError:
            return 0
    return 64


def _moe_direct_config(num_tokens: int, local_inter: int):
    """(gate_bn, gate_bk, gate_warps, gate_stages, down_bn, down_bk,
    down_warps, down_stages) for the direct per-route kernels."""
    if num_tokens >= 6 and local_inter % 64 == 0:
        gate_bn, gate_warps, gate_stages = 64, 8, 2
    else:
        gate_bn, gate_warps, gate_stages = 32, 4, 2
    down_bn, down_bk, down_warps, down_stages = 32, 128, 2, 2
    return (gate_bn, _MOE_DIRECT_GATE_BLOCK_K, gate_warps, gate_stages,
            down_bn, down_bk, down_warps, down_stages)


def _moe_direct_eligible(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
    expert_slot_map: torch.Tensor | None,
) -> bool:
    if (not HAS_TRITON or expert_slot_map is not None
            or not _moe_direct_enabled()):
        return False
    if (not x.is_cuda or x.dtype != torch.bfloat16 or x.dim() != 2
            or not x.is_contiguous()):
        return False
    if gate_up_scale is None or down_scale is None:
        return False
    if (not topk_ids.is_cuda or not topk_ids.is_contiguous()
            or not topk_weights.is_contiguous()):
        return False
    if topk_ids.dim() != 2 or topk_weights.shape != topk_ids.shape:
        return False
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return False
    if (gate_up_proj.dim() != 3 or gate_up_proj.shape[1] % 2
            or not gate_up_proj.is_contiguous() or not down_proj.is_contiguous()
            or not gate_up_scale.is_contiguous() or not down_scale.is_contiguous()):
        return False
    hidden = x.shape[1]
    two_inter = gate_up_proj.shape[1]
    local_inter = two_inter // 2
    if (hidden % _MOE_DIRECT_GATE_BLOCK_K or local_inter % 128
            or hidden % _MOE_DIRECT_DOWN_BLOCK_N
            or local_inter % _MOE_DIRECT_GATE_BLOCK_N
            or down_proj.shape != (gate_up_proj.shape[0], hidden, local_inter)):
        return False
    routes = x.shape[0] * topk_ids.shape[1]
    return 0 < routes <= _moe_direct_max_routes()


def moe_forward_triton_direct(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor,
    shared: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    wait_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    """Route-per-slot MoE for small decode batches (no block alignment)."""
    num_tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = num_tokens * top_k
    local_inter = gate_up_proj.shape[1] // 2
    ids = topk_ids.reshape(-1)
    (gate_bn, gate_bk, gate_warps, gate_stages,
     down_bn, down_bk, down_warps, down_stages) = _moe_direct_config(
        num_tokens, local_inter)
    act = torch.empty((routes, local_inter), dtype=x.dtype, device=x.device)
    moe_direct_gate_up_kernel[
        (routes, local_inter // gate_bn)](
        x, ids, gate_up_proj, gate_up_scale, act,
        x, x, x,
        hidden, local_inter, gate_up_proj.shape[1] // 128, num_tokens,
        TOP_K=top_k, BLOCK_N=gate_bn, BLOCK_K=gate_bk,
        HAS_SHARED=False,
        num_warps=gate_warps, num_stages=gate_stages)
    route_out = torch.empty((routes, hidden), dtype=x.dtype, device=x.device)
    moe_direct_down_kernel[
        (routes, hidden // down_bn)](
        act, ids, down_proj, down_scale, route_out,
        act, x, x, x,
        hidden, local_inter, num_tokens, TOP_K=top_k,
        BLOCK_N=down_bn, BLOCK_K=down_bk,
        HAS_SHARED=False,
        num_warps=down_warps, num_stages=down_stages)
    out = torch.empty((num_tokens, hidden), dtype=x.dtype, device=x.device)
    block_n = pick_unpermute_block_n(hidden)
    has_shared = shared is not None
    if wait_event is not None:
        torch.cuda.current_stream().wait_event(wait_event)
    moe_direct_unpermute_sum_kernel[
        (num_tokens, hidden // block_n)](
        route_out, topk_weights.reshape(-1), out,
        shared if has_shared else x,
        shared_gate if has_shared else x,
        hidden, TOP_K=top_k, BLOCK_N=block_n,
        HAS_SHARED=has_shared, num_warps=4)
    return out


def moe_direct_fused_shared_eligible(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
    shared_gate_up_w: torch.Tensor | None,
    shared_gate_up_s: torch.Tensor | None,
    shared_down_w: torch.Tensor | None,
    shared_down_s: torch.Tensor | None,
    shared_gate: torch.Tensor | None,
    expert_slot_map: torch.Tensor | None = None,
) -> bool:
    """Preconditions for folding the dense shared expert into the direct MoE."""
    if os.environ.get("KAVOR_DISABLE_MOE_SHARED_FUSE", "") not in ("", "0"):
        return False
    if not _moe_direct_eligible(
            x, topk_ids, topk_weights, gate_up_proj, gate_up_scale,
            down_proj, down_scale, expert_slot_map):
        return False
    num_tokens, hidden = x.shape
    if num_tokens > 16:
        return False
    local_inter = gate_up_proj.shape[1] // 2
    if (shared_gate_up_w is None or shared_gate_up_s is None
            or shared_down_w is None or shared_down_s is None
            or shared_gate is None):
        return False
    if (shared_gate_up_w.dtype != torch.int8
            or not shared_gate_up_w.is_cuda
            or not shared_gate_up_w.is_contiguous()
            or shared_gate_up_w.dim() != 2
            or shared_gate_up_w.shape != (2 * local_inter, hidden)):
        return False
    if (shared_gate_up_s.dtype != torch.float32
            or not shared_gate_up_s.is_cuda
            or not shared_gate_up_s.is_contiguous()
            or shared_gate_up_s.shape
            != (2 * local_inter // 128, hidden // 128)):
        return False
    if (shared_down_w.dtype != torch.int8
            or not shared_down_w.is_cuda
            or not shared_down_w.is_contiguous()
            or shared_down_w.dim() != 2
            or shared_down_w.shape != (hidden, local_inter)):
        return False
    if (shared_down_s.dtype != torch.float32
            or not shared_down_s.is_cuda
            or not shared_down_s.is_contiguous()
            or shared_down_s.shape != (hidden // 128, local_inter // 128)):
        return False
    if (shared_gate.dtype != x.dtype or shared_gate.shape != (num_tokens, 1)
            or not shared_gate.is_contiguous() or not shared_gate.is_cuda):
        return False
    (gate_bn, _, _, _, down_bn, _, _, _) = _moe_direct_config(
        num_tokens, local_inter)
    if (128 % gate_bn or 128 % down_bn
            or local_inter % gate_bn or local_inter % 128
            or hidden % down_bn or hidden % 128):
        return False
    return True


def moe_forward_triton_direct_fused_shared(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor,
    shared_gate_up_w: torch.Tensor,
    shared_gate_up_s: torch.Tensor,
    shared_down_w: torch.Tensor,
    shared_down_s: torch.Tensor,
    shared_gate: torch.Tensor,
) -> torch.Tensor:
    """Direct routed MoE with shared gate/up+SiLU and down folded into the
    routed grids (one gate/up launch and one down launch total)."""
    num_tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = num_tokens * top_k
    local_inter = gate_up_proj.shape[1] // 2
    ids = topk_ids.reshape(-1)
    (gate_bn, gate_bk, gate_warps, gate_stages,
     down_bn, down_bk, down_warps, down_stages) = _moe_direct_config(
        num_tokens, local_inter)
    act = torch.empty((routes, local_inter), dtype=x.dtype, device=x.device)
    shared_act = torch.empty((num_tokens, local_inter), dtype=x.dtype,
                             device=x.device)
    moe_direct_gate_up_kernel[
        (routes + 1, local_inter // gate_bn)](
        x, ids, gate_up_proj, gate_up_scale, act,
        shared_gate_up_w, shared_gate_up_s, shared_act,
        hidden, local_inter, gate_up_proj.shape[1] // 128, num_tokens,
        TOP_K=top_k, BLOCK_N=gate_bn, BLOCK_K=gate_bk,
        HAS_SHARED=True,
        num_warps=gate_warps, num_stages=gate_stages)
    route_out = torch.empty((routes, hidden), dtype=x.dtype, device=x.device)
    shared_out = torch.empty((num_tokens, hidden), dtype=x.dtype,
                             device=x.device)
    moe_direct_down_kernel[
        (routes + 1, hidden // down_bn)](
        act, ids, down_proj, down_scale, route_out,
        shared_act, shared_down_w, shared_down_s, shared_out,
        hidden, local_inter, num_tokens, TOP_K=top_k,
        BLOCK_N=down_bn, BLOCK_K=down_bk,
        HAS_SHARED=True,
        num_warps=down_warps, num_stages=down_stages)
    out = torch.empty((num_tokens, hidden), dtype=x.dtype, device=x.device)
    block_n = pick_unpermute_block_n(hidden)
    moe_direct_unpermute_sum_kernel[
        (num_tokens, hidden // block_n)](
        route_out, topk_weights.reshape(-1), out,
        shared_out, shared_gate,
        hidden, TOP_K=top_k, BLOCK_N=block_n,
        HAS_SHARED=True, num_warps=4)
    return out


def moe_forward_triton(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
    shared: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    wait_event: torch.cuda.Event | None = None,
    expert_slot_map: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> torch.Tensor:
    """Triton implementation of fused_moe (same contract, returns bf16)."""
    if _moe_direct_eligible(
            x, topk_ids, topk_weights, gate_up_proj, gate_up_scale,
            down_proj, down_scale, expert_slot_map):
        return moe_forward_triton_direct(
            x, topk_ids, topk_weights, gate_up_proj, gate_up_scale,
            down_proj, down_scale, shared, shared_gate, wait_event)
    plan = prepare_moe_triton_plan(
        x, topk_ids, gate_up_proj, gate_up_scale, down_proj, down_scale,
        num_experts=num_experts)
    launch_moe_triton_wave(
        plan, gate_up_proj, gate_up_scale, down_proj, down_scale,
        expert_slot_map)
    return finish_moe_triton_plan(
        plan, topk_weights, shared, shared_gate, wait_event)


def dequant_weight(weight: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Dequantize (E, N, K) weights to fp32 with 128x128 block scales.

    Used by the torch reference path only.
    """
    weight = weight.float()
    if scale is None:
        return weight
    _, n, k = weight.shape
    expanded = scale.float().repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
    return weight * expanded[:, :n, :k]


def torch_fused_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
    expert_slot_map: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> torch.Tensor:
    """Pure-torch reference/fallback (loops over experts).

    Has host syncs (``nonzero``/``numel``), so it cannot run in a CUDA graph.
    Use it for CPU, unit tests, and debugging. Returns fp32.  With
    ``expert_slot_map`` the weight tensors hold GPU cache slots and experts
    mapped to ``-1`` are skipped.
    """
    num_tokens, hidden_size = x.shape
    slot_count = gate_up_proj.shape[0]
    if expert_slot_map is not None:
        slot_ids = expert_slot_map.detach().to("cpu").reshape(-1).tolist()
        num_experts = int(num_experts) if num_experts is not None else len(slot_ids)
    else:
        slot_ids = list(range(int(num_experts) if num_experts is not None else slot_count))
        num_experts = len(slot_ids)
    local_inter = gate_up_proj.shape[1] // 2
    gate_up_proj_dequant = dequant_weight(gate_up_proj, gate_up_scale)
    down_proj_dequant = dequant_weight(down_proj, down_scale)

    xf = x.float()
    out = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=x.device)
    for expert in range(num_experts):
        slot = slot_ids[expert]
        if slot < 0:
            continue
        token_idx, slot_idx = torch.where(topk_ids == expert)
        if token_idx.numel() == 0:
            continue
        h = xf[token_idx]
        gate, up = (h @ gate_up_proj_dequant[slot].T).split(local_inter, dim=-1)
        y = (F.silu(gate) * up) @ down_proj_dequant[slot].T
        y = y * topk_weights[token_idx, slot_idx].float()[:, None]
        out.index_add_(0, token_idx, y)
    return out


def fused_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
    shared: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    wait_event: torch.cuda.Event | None = None,
    expert_slot_map: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> torch.Tensor:
    """MoE expert forward: x (T, H) -> (T, H) in the activation dtype.

    ``gate_up_proj`` is (E, 2*L, H) with gate rows first and up rows second,
    matching the fused-linear layout used elsewhere in kavor. TP slices the
    intermediate dim; each rank computes its own shard and the caller does the
    all_reduce. With ``expert_slot_map`` the tensors hold S cache slots and the
    map translates expert id -> slot (``-1`` skips the expert). The Triton path
    writes bf16 directly (the torch fallback still returns fp32, matching the
    reference accumulation).
    """
    assert x.dim() == 2 and gate_up_proj.dim() == 3
    if os.environ.get("KAVOR_MOE_TORCH"):
        # Debug/diffing: force the pure-torch reference (host sync, no CUDA graph).
        return torch_fused_moe(
            x, topk_ids, topk_weights, gate_up_proj, gate_up_scale,
            down_proj, down_scale, expert_slot_map, num_experts)
    if not (HAS_TRITON and x.is_cuda):
        return torch_fused_moe(
            x, topk_ids, topk_weights, gate_up_proj, gate_up_scale,
            down_proj, down_scale, expert_slot_map, num_experts)
    return moe_forward_triton(
        x.contiguous(), topk_ids, topk_weights,
        gate_up_proj, gate_up_scale, down_proj, down_scale,
        shared, shared_gate, wait_event, expert_slot_map, num_experts)


def _scatter_cpu_outputs(target, out_host, rows_host):
    """Copy CPU route outputs into aligned rows of a GPU/CPU slot buffer."""
    rows = torch.as_tensor(rows_host, dtype=torch.long, device="cpu")
    vals = out_host.to(dtype=target.dtype, device=target.device)
    if target.is_cuda:
        rows = rows.to(target.device)
    target.index_copy_(0, rows, vals)


def _run_cpu_fp8_outputs(cache, cpu_plan, x_cpu):
    from kavor.engine.cpu_moe import fp8_moe_host

    store = cache.store
    gate_up = [store.component_view(e, "gate_up_proj")
               for e in cpu_plan.experts]
    gate_up_scale = [store.component_view(e, "gate_up_scale_inv")
                     for e in cpu_plan.experts]
    down = [store.component_view(e, "down_proj")
            for e in cpu_plan.experts]
    down_scale = [store.component_view(e, "down_scale_inv")
                  for e in cpu_plan.experts]
    hidden = store.specs["gate_up_proj"].shape[1]
    local_inter = store.specs["down_proj"].shape[1]
    return fp8_moe_host(
        x_cpu, gate_up, gate_up_scale, down, down_scale,
        cpu_plan.route_experts, cpu_plan.route_tokens,
        local_inter, hidden, nthreads=cache.cpu_threads)


def fused_moe_offload(
    cache,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    wait_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    """MoE forward backed by ExpertCache (P1 swap + P2 CPU/hybrid)."""
    if getattr(cache, "offload_mode", None) == "direct":
        raise NotImplementedError(
            "expert_offload_mode='direct' is only implemented for the MXFP4 "
            "NemoChonk path; use swap/cpu/hybrid for FP8 MoE")
    if x.shape[0] == 0:
        return torch.empty_like(x)
    host_ids = cache.sync_routing(topk_ids)
    dispatch = cache.plan_dispatch(host_ids)
    waves, cpu_plan = dispatch.waves, dispatch.cpu
    if not waves and cpu_plan is None:
        return torch.zeros_like(x)
    slots = cache.slot_tensors
    gate_up = slots["gate_up_proj"]
    gate_up_scale = slots.get("gate_up_scale_inv")
    down = slots["down_proj"]
    down_scale = slots.get("down_scale_inv")
    if HAS_TRITON and x.is_cuda and not os.environ.get("KAVOR_MOE_TORCH"):
        alignment = None
        slot_rows_host = None
        x_cpu = None
        if cpu_plan is not None:
            alignment, slot_rows_host = build_host_moe_alignment(
                host_ids, cache.num_experts, x.device)
            x_cpu = x.detach().to("cpu", dtype=torch.float32)
        plan = prepare_moe_triton_plan(
            x.contiguous(), topk_ids, gate_up, gate_up_scale, down, down_scale,
            num_experts=cache.num_experts, alignment=alignment)
        for wave_idx, wave in enumerate(waves):
            slot_map = cache.acquire_wave(wave, first_wave=wave_idx == 0)
            launch_moe_triton_wave(
                plan, gate_up, gate_up_scale, down, down_scale, slot_map)
        if cpu_plan is not None:
            t0 = perf_counter()
            out_cpu = _run_cpu_fp8_outputs(cache, cpu_plan, x_cpu)
            flat = torch.tensor(
                cpu_plan.route_flat, dtype=torch.long, device="cpu")
            rows = slot_rows_host[flat]
            _scatter_cpu_outputs(plan.slot_out, out_cpu, rows)
            cache.stats.cpu_time += perf_counter() - t0
        return finish_moe_triton_plan(
            plan, topk_weights, shared, shared_gate, wait_event)
    # Pure-torch fallback (CPU / debug).
    out = None
    for wave_idx, wave in enumerate(waves):
        slot_map = cache.acquire_wave(wave, first_wave=wave_idx == 0)
        part = torch_fused_moe(
            x, topk_ids, topk_weights, gate_up, gate_up_scale, down, down_scale,
            slot_map, cache.num_experts)
        out = part if out is None else out + part
    if cpu_plan is not None:
        t0 = perf_counter()
        x_cpu = x.detach().to("cpu", dtype=torch.float32)
        out_cpu = _run_cpu_fp8_outputs(cache, cpu_plan, x_cpu)
        tok = torch.tensor(
            cpu_plan.route_tokens, dtype=torch.long, device="cpu")
        flat = torch.tensor(
            cpu_plan.route_flat, dtype=torch.long, device="cpu")
        w = topk_weights.detach().reshape(-1).to("cpu").float()[flat]
        y = out_cpu * w[:, None]
        if x.device.type != "cpu":
            tok = tok.to(x.device)
            y = y.to(x.device)
        part = torch.zeros(
            (x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
        part.index_add_(0, tok, y)
        out = part if out is None else out + part
        cache.stats.cpu_time += perf_counter() - t0
    if out is None:
        out = torch.zeros(
            (x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
    return out
