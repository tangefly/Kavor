import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:      # CPU-only: fall back to the torch reference.
    HAS_TRITON = False


# Block alignment granularity. Every hit expert is padded up to block_m rows.
# Too coarse wastes compute on small batches; too fine fragments the prefill
# GEMM's M dimension. Scale with the slot count; KAVOR_MOE_BLOCK_M overrides.
def pick_block_m(num_slots: int) -> int:
    override = os.environ.get("KAVOR_MOE_BLOCK_M")
    if override:
        return int(override)
    if num_slots <= 16384:
        return 16
    if num_slots <= 65536:
        return 32
    return 64


def moe_align_block_size(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder slots so each expert is contiguous and block_m-aligned.

    Inputs:
        topk_ids:     [T, top_k] int, expert index per token slot.
        topk_weights: [T, top_k] float, routing weight per slot.
        num_experts:  int, E.
        block_m:      int, rows per aligned block.

    Returns:
        sorted_ids:     [num_blocks * block_m] int32, token index per aligned
                        row; padding rows hold the sentinel T.
        expert_ids:     [num_blocks] int32, expert owning each block; -1 for
                        invalid (tail padding) blocks.
        sorted_weights: [num_blocks * block_m] fp32, routing weight matching
                        sorted_ids; padding rows are 0.

    num_blocks is bounded by ceil(S / block_m) + E (S = T * top_k): padding
    adds at most E * (block_m - 1) rows, so the bound holds for any input and
    depends only on static shapes.
    """
    if HAS_TRITON and topk_ids.is_cuda and num_experts <= 2048:
        return moe_align_block_size_triton(topk_ids, topk_weights, num_experts, block_m)
    return moe_align_block_size_torch(topk_ids, topk_weights, num_experts, block_m)


def moe_align_block_size_torch(topk_ids, topk_weights, num_experts, block_m):
    """Reference implementation (CPU fallback). Many tiny ops (~0.17 ms per
    layer); use the Triton path on GPU."""
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    device = topk_ids.device

    flat = topk_ids.reshape(-1).to(torch.int64)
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

    num_blocks = (num_slots + block_m - 1) // block_m + num_experts
    sorted_ids = torch.full(
        (num_blocks * block_m,), num_tokens, dtype=torch.int32, device=device)
    # order holds slot indices; divide by top_k to get token indices.
    sorted_ids.scatter_(
        0, dst, torch.div(order, top_k, rounding_mode="floor").to(torch.int32))
    sorted_weights = torch.zeros(
        num_blocks * block_m, dtype=torch.float32, device=device)
    sorted_weights.scatter_(
        0, dst, topk_weights.reshape(-1).float()[order])

    block_starts = torch.arange(num_blocks, device=device) * block_m
    # right=True skips duplicate offsets from empty experts, landing exactly on
    # the expert that owns the block.
    expert_ids = torch.searchsorted(pad_offsets, block_starts, right=True) - 1
    expert_ids = torch.where(
        block_starts < num_pad_slots,
        expert_ids.clamp(0, num_experts - 1),
        expert_ids.new_full((), -1),
    ).to(torch.int32)
    return sorted_ids, expert_ids, sorted_weights


@triton.jit
def moe_count_kernel(ids_ptr, counts_ptr, num_slots, BLOCK: tl.constexpr):
    """Count slots per expert (scatter-add).

    Inputs:
        ids_ptr:    [num_slots] int32, flattened topk ids.
        counts_ptr: [E] int32, pre-zeroed; updated in place.
        num_slots:  runtime scalar (T * top_k).
        BLOCK:      constexpr, slots per program.
    Output:
        counts_ptr: [E] int32, counts[e] = number of slots routed to e.
    Grid: (ceil(num_slots / BLOCK),)
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_slots
    expert = tl.load(ids_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + expert, 1, mask=mask)


@triton.jit
def moe_offsets_kernel(
    counts_ptr, pad_ptr, eoff_ptr, total_ptr,
    NUM_EXPERTS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Compute per-expert prefix offsets and the total padded row count.

    Inputs:
        counts_ptr:          [E] int32, slots per expert.
        NUM_EXPERTS, BLOCK_M: constexpr.
        BLOCK_E:             constexpr, power of two >= E.
    Outputs (written in place):
        eoff_ptr:  [E] int32, expert start in the sorted (unpadded) space.
        pad_ptr:   [E] int32, expert start in the aligned (padded) space.
        total_ptr: [1] int32, total aligned rows.
    Grid: (1,)
    """
    offs = tl.arange(0, BLOCK_E)
    mask = offs < NUM_EXPERTS
    counts = tl.load(counts_ptr + offs, mask=mask, other=0)
    padded = (counts + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    tl.store(eoff_ptr + offs, tl.cumsum(counts, 0) - counts, mask=mask)
    tl.store(pad_ptr + offs, tl.cumsum(padded, 0) - padded, mask=mask)
    tl.store(total_ptr, tl.sum(padded, 0))


@triton.jit
def moe_scatter_kernel(
    sorted_experts_ptr, order_ptr, pad_ptr, eoff_ptr, w_ptr, sid_ptr, sw_ptr,
    num_slots, TOP_K: tl.constexpr, BLOCK: tl.constexpr,
):
    """Scatter sorted slots into aligned rows (no atomics, deterministic).

    Inputs:
        sorted_experts_ptr: [num_slots] int32, expert id per sorted slot.
        order_ptr:          [num_slots] int32, original slot index per sorted slot.
        pad_ptr:            [E] int32, aligned start offset per expert.
        eoff_ptr:           [E] int32, sorted start offset per expert.
        w_ptr:              [num_slots] float, weight per original slot.
        num_slots:          runtime scalar.
        TOP_K, BLOCK:       constexpr.
    Outputs:
        sid_ptr: [num_blocks * block_m] int32, token index per aligned row
                 (slot // top_k); padding rows are pre-filled by the caller.
        sw_ptr:  [num_blocks * block_m] fp32, weight per aligned row.
    Grid: (ceil(num_slots / BLOCK),)

    Destination = pad_offset[expert] + (sorted_pos - expert_offset[expert]) is
    unique per slot, so no atomic is needed.
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < num_slots
    expert = tl.load(sorted_experts_ptr + i, mask=mask, other=0)
    slot = tl.load(order_ptr + i, mask=mask, other=0)
    dst = (tl.load(pad_ptr + expert, mask=mask, other=0) + i
           - tl.load(eoff_ptr + expert, mask=mask, other=0))
    tl.store(sid_ptr + dst, slot // TOP_K, mask=mask)
    weight = tl.load(w_ptr + slot, mask=mask, other=0.0)
    tl.store(sw_ptr + dst, weight.to(tl.float32), mask=mask)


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


def moe_align_block_size_triton(topk_ids, topk_weights, num_experts, block_m):
    """Triton path for moe_align_block_size (same contract)."""
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    device = topk_ids.device
    num_blocks = (num_slots + block_m - 1) // block_m + num_experts

    # Sort on the torch side: avoids a Triton sort and keeps per-expert order
    # stable and reproducible.
    flat = topk_ids.reshape(-1)
    sorted_experts, order = torch.sort(flat, stable=True)

    counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    moe_count_kernel[((num_slots + 1023) // 1024,)](
        flat.to(torch.int32), counts, num_slots, BLOCK=1024)

    pad_offsets = torch.empty(num_experts, dtype=torch.int32, device=device)
    expert_offsets = torch.empty(num_experts, dtype=torch.int32, device=device)
    total = torch.empty(1, dtype=torch.int32, device=device)
    moe_offsets_kernel[(1,)](
        counts, pad_offsets, expert_offsets, total,
        NUM_EXPERTS=num_experts, BLOCK_M=block_m,
        BLOCK_E=max(triton.next_power_of_2(num_experts), 16))

    sorted_ids = torch.full(
        (num_blocks * block_m,), num_tokens, dtype=torch.int32, device=device)
    sorted_weights = torch.zeros(
        num_blocks * block_m, dtype=torch.float32, device=device)
    moe_scatter_kernel[((num_slots + 1023) // 1024,)](
        sorted_experts, order.to(torch.int32), pad_offsets, expert_offsets,
        topk_weights.reshape(-1), sorted_ids, sorted_weights,
        num_slots, TOP_K=top_k, BLOCK=1024)

    expert_ids = torch.empty(num_blocks, dtype=torch.int32, device=device)
    moe_expert_ids_kernel[(num_blocks,)](
        pad_offsets, expert_ids, total,
        NUM_EXPERTS=num_experts, BLOCK_M=block_m,
        BLOCK_E=max(triton.next_power_of_2(num_experts), 16))
    return sorted_ids, expert_ids, sorted_weights


@triton.jit
def moe_gate_up_silu_kernel(
    x_ptr, sid_ptr, eid_ptr, w_ptr, s_ptr, out_ptr,
    num_tokens, hidden_size, local_inter, inter_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,      # tile width over inter dim; 128 on scale path
    BLOCK_K: tl.constexpr,      # K tile; 128 on the scale path
    HAS_SCALE: tl.constexpr,
):
    """Grouped gate/up GEMM + silu(gate) * up, one tile per program.

    Inputs:
        x_ptr:        [T, H] bf16 activations.
        sid_ptr:      [NB * BLOCK_M] int32, token index per aligned row (T = pad).
        eid_ptr:      [NB] int32, expert per aligned block (-1 = skip).
        w_ptr:        [E, 2L, H], gate rows first, then up rows.
        s_ptr:        [E, 2L/128, H/128] fp32 block scales, or a dummy pointer
                      when HAS_SCALE is false.
        num_tokens:   runtime T.
        hidden_size:  runtime H.
        local_inter:  runtime L (already TP-sharded).
        inter_blocks: 2L / 128, scale row-block count.
    Output:
        out_ptr: [NB * BLOCK_M, L] bf16, silu(gate) * up per aligned row.
    Grid: (NB, L / BLOCK_N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(eid_ptr + pid_m)
    if expert < 0:      # no valid tokens in this (tail padding) block
        return

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    slot_tokens = tl.load(sid_ptr + rows)
    valid = slot_tokens < num_tokens
    tok = tl.where(valid, slot_tokens, 0).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Weight layout: (E, 2L, H) row-major; rows [0, L) are gate, [L, 2L) up.
    e_off = expert.to(tl.int64)
    gate_w = w_ptr + e_off * (2 * local_inter) * hidden_size
    up_w = gate_w + local_inter * hidden_size
    # tl.dot needs (BLOCK_K, BLOCK_N): contiguous in k, strided in n.
    wg_ptrs = gate_w + offs_k[:, None] + offs_n[None, :] * hidden_size
    wu_ptrs = up_w + offs_k[:, None] + offs_n[None, :] * hidden_size
    x_ptrs = x_ptr + tok[:, None] * hidden_size + offs_k[None, :]

    if HAS_SCALE:
        n_blk = (pid_n * BLOCK_N) // 128       # 128-wide scale block for this tile
        s_gate = s_ptr + (e_off * inter_blocks + n_blk) * (hidden_size // 128)
        s_up = s_gate + local_inter // 128 * (hidden_size // 128)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # Use range (not unrolling) so Triton software-pipelines the K loop.
    for k0 in range(0, hidden_size, BLOCK_K):
        x_tile = tl.load(x_ptrs, mask=valid[:, None], other=0.0)
        wg = tl.load(wg_ptrs).to(tl.bfloat16)
        wu = tl.load(wu_ptrs).to(tl.bfloat16)
        if HAS_SCALE:
            kb = k0 // BLOCK_K
            acc_g += tl.dot(x_tile, wg) * tl.load(s_gate + kb).to(tl.float32)
            acc_u += tl.dot(x_tile, wu) * tl.load(s_up + kb).to(tl.float32)
        else:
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
    x2_ptr, sid_ptr, eid_ptr, sw_ptr, w_ptr, s_ptr, out_ptr,
    num_tokens, hidden_size, local_inter,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,      # tile width over the hidden dim
    BLOCK_K: tl.constexpr,      # K tile over the inter dim
    HAS_SCALE: tl.constexpr,
):
    """Grouped down GEMM, weighted and atomically accumulated into tokens.

    Inputs:
        x2_ptr:      [NB * BLOCK_M, L] bf16, silu(gate) * up per aligned row.
        sid_ptr:     [NB * BLOCK_M] int32, token index per aligned row.
        eid_ptr:     [NB] int32, expert per block (-1 = skip).
        sw_ptr:      [NB * BLOCK_M] fp32, routing weight per aligned row.
        w_ptr:       [E, H, L] down weights.
        s_ptr:       [E, H/128, L/128] fp32 block scales, or a dummy pointer
                     when HAS_SCALE is false.
        num_tokens:  runtime T.
        hidden_size: runtime H.
        local_inter: runtime L (already TP-sharded).
    Output:
        out_ptr: [T, H] fp32; a token's top_k contributions are summed via
                 atomic_add.
    Grid: (NB, H / BLOCK_N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(eid_ptr + pid_m)
    if expert < 0:
        return

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    slot_tokens = tl.load(sid_ptr + rows)
    valid = slot_tokens < num_tokens
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    e_off = expert.to(tl.int64)
    w_base = w_ptr + e_off * hidden_size * local_inter
    w_ptrs = w_base + offs_k[:, None] + offs_n[None, :] * local_inter
    x2_ptrs = x2_ptr + rows[:, None] * local_inter + offs_k[None, :]

    if HAS_SCALE:
        n_blk = (pid_n * BLOCK_N) // 128   # 128-wide scale block for this tile
        s_base = s_ptr + (e_off * (hidden_size // 128) + n_blk) * (local_inter // 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, local_inter, BLOCK_K):
        x_tile = tl.load(x2_ptrs, mask=valid[:, None], other=0.0)
        w = tl.load(w_ptrs).to(tl.bfloat16)
        if HAS_SCALE:
            acc += tl.dot(x_tile, w) * tl.load(s_base + k0 // BLOCK_K).to(tl.float32)
        else:
            acc += tl.dot(x_tile, w)
        x2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    acc *= tl.load(sw_ptr + rows).to(tl.float32)[:, None]
    tok = tl.where(valid, slot_tokens, 0)
    # A token's top_k slots live in different blocks; fp32 atomics merge them.
    tl.atomic_add(
        out_ptr + tok[:, None] * hidden_size + offs_n[None, :],
        acc, mask=valid[:, None])


def pick_block_sizes(local_inter: int, hidden_size: int, has_scale: bool) -> tuple[int, int]:
    """Pick (BLOCK_N, BLOCK_K) for the GEMMs.

    The fp8 scale path requires 128x128 tiles, hence 128. For bf16, pick the
    largest divisors that fit: two weight tiles are pipelined at once, and
    BLOCK_K=128 would need 2 x 32KB per stage (>100KB shared), so bf16 uses
    BLOCK_K=64 with num_stages=2.
    """
    if has_scale:
        assert local_inter % 128 == 0 and hidden_size % 128 == 0, (
            f"fp8 block scale requires local_inter/hidden to be multiples of "
            f"128, got {local_inter}/{hidden_size}")
        return 128, 128
    block_n = 128 if local_inter % 128 == 0 else 64 if local_inter % 64 == 0 else 32
    block_k = 64 if hidden_size % 64 == 0 and local_inter % 64 == 0 else 32
    assert local_inter % block_n == 0 and hidden_size % block_k == 0
    return block_n, block_k


def pick_num_stages(block_k: int) -> int:
    """Pipeline deeper when each stage's shared-memory footprint is small."""
    return 2 if block_k >= 128 else 3


def moe_forward_triton(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Triton implementation of fused_moe (same contract)."""
    num_tokens, hidden_size = x.shape
    num_experts, two_inter, _ = gate_up_proj.shape
    local_inter = two_inter // 2
    has_scale = gate_up_scale is not None
    assert x.dtype == torch.bfloat16, (
        f"MoE kernel only supports bf16 activations, got {x.dtype}")

    block_m = pick_block_m(num_tokens * topk_ids.shape[1])
    sorted_ids, expert_ids, sorted_w = moe_align_block_size(
        topk_ids, topk_weights, num_experts, block_m)
    block_n, block_k = pick_block_sizes(local_inter, hidden_size, has_scale)

    num_blocks = expert_ids.numel()
    inter = torch.empty(
        (num_blocks * block_m, local_inter), dtype=x.dtype, device=x.device)
    # With a small BLOCK_M, 8 warps cannot feed the MMAs (too few tiles each);
    # 4 warps is cheaper.
    num_warps = 4 if block_m <= 16 else 8

    moe_gate_up_silu_kernel[(num_blocks, local_inter // block_n)](
        x, sorted_ids, expert_ids, gate_up_proj,
        gate_up_scale if has_scale else x,
        inter,
        num_tokens, hidden_size, local_inter, two_inter // 128,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        HAS_SCALE=has_scale,
        num_warps=num_warps,
        num_stages=pick_num_stages(block_k),
    )

    # fp32 accumulation buffer: bf16 atomics lose precision, and fp32 is needed
    # to add the shared-expert output later.
    out = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=x.device)
    moe_down_kernel[(num_blocks, hidden_size // block_n)](
        inter, sorted_ids, expert_ids, sorted_w, down_proj,
        down_scale if has_scale else x,
        out,
        num_tokens, hidden_size, local_inter,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        HAS_SCALE=has_scale,
        num_warps=num_warps,
        num_stages=pick_num_stages(block_k),
    )
    return out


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
) -> torch.Tensor:
    """Pure-torch reference/fallback (loops over experts).

    Has host syncs (``nonzero``/``numel``), so it cannot run in a CUDA graph.
    Use it for CPU, unit tests, and debugging. Returns fp32.
    """
    num_tokens, hidden_size = x.shape
    num_experts = gate_up_proj.shape[0]
    local_inter = gate_up_proj.shape[1] // 2
    gate_up_proj_dequant = dequant_weight(gate_up_proj, gate_up_scale)
    down_proj_dequant = dequant_weight(down_proj, down_scale)

    xf = x.float()
    out = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=x.device)
    for expert in range(num_experts):
        token_idx, slot_idx = torch.where(topk_ids == expert)
        if token_idx.numel() == 0:
            continue
        h = xf[token_idx]
        gate, up = (h @ gate_up_proj_dequant[expert].T).split(local_inter, dim=-1)
        y = (F.silu(gate) * up) @ down_proj_dequant[expert].T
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
) -> torch.Tensor:
    """MoE expert forward: x (T, H) -> (T, H) fp32.

    ``gate_up_proj`` is (E, 2*L, H) with gate rows first and up rows second,
    matching the fused-linear layout used elsewhere in kavor. TP slices the
    intermediate dim; each rank computes its own shard and the caller does the
    all_reduce.
    """
    assert x.dim() == 2 and gate_up_proj.dim() == 3
    if os.environ.get("KAVOR_MOE_TORCH"):
        # Debug/diffing: force the pure-torch reference (host sync, no CUDA graph).
        return torch_fused_moe(
            x, topk_ids, topk_weights, gate_up_proj, gate_up_scale,
            down_proj, down_scale)
    if not (HAS_TRITON and x.is_cuda):
        return torch_fused_moe(
            x, topk_ids, topk_weights, gate_up_proj, gate_up_scale,
            down_proj, down_scale)
    return moe_forward_triton(
        x.contiguous(), topk_ids, topk_weights,
        gate_up_proj, gate_up_scale, down_proj, down_scale)
