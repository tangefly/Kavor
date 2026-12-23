"""Distributed sampling helpers for speculative verification.

Logits are vocab-sharded across TP ranks exactly like the normal sampler.
Nothing here gathers full-vocabulary logits for the common path: filtering
cutoffs use the same candidate-union logic as ``kavor.kernels.sampler``,
normalisers are reduced across ranks, and residual sampling picks a shard
first and a token inside that shard.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    HAS_TRITON = False

_all_gather_into_tensor = getattr(
    dist, "all_gather_single", dist.all_gather_into_tensor)


def _tp_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def sharded_argmax(logits: torch.Tensor, local_vocab: int) -> torch.Tensor:
    """Global argmax token ids for ``[R, V_local]`` fp32/bf16 logits."""
    rows = logits.shape[0]
    if _tp_size() == 1:
        return logits.argmax(dim=-1).to(torch.int64)
    vals_f = logits.float()
    vals, idx = vals_f.max(dim=-1)
    all_vals = vals.new_empty(rows * _tp_size())
    all_idx = torch.empty(rows * _tp_size(), dtype=torch.int64, device=logits.device)
    _all_gather_into_tensor(all_vals, vals.contiguous())
    _all_gather_into_tensor(all_idx, idx.to(torch.int64).contiguous())
    vals2 = all_vals.view(_tp_size(), rows)
    idx2 = all_idx.view(_tp_size(), rows)
    # Earliest rank wins ties: vocab shards are rank-ordered contiguous blocks,
    # so this matches global smallest-token-id tie breaking.
    best_rank = vals2.argmax(dim=0)
    best_val = vals2.gather(0, best_rank.unsqueeze(0)).squeeze(0)
    best_local = idx2.gather(0, best_rank.unsqueeze(0)).squeeze(0)
    _ = best_val
    rank_offsets = torch.arange(
        _tp_size(), device=logits.device, dtype=torch.int64) * local_vocab
    return best_local + rank_offsets[best_rank]


def filtered_probabilities(
    sampler,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    min_ps: torch.Tensor,
    *,
    min_p_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(local_probs, cutoff)`` for rows with temperature > 0.

    The support/cutoff is computed with the same helper the regular sampler
    uses, so the proposal distribution ``q`` recorded at draft time matches the
    distribution verified against the target.
    """
    assert (temperatures > 0).all()
    cutoff = sampler._candidate_cutoff(
        logits, temperatures, top_ps, top_ks, min_ps,
        min_p_only=min_p_only)
    cutoff = cutoff.to(logits.dtype)
    scaled = logits.float() / temperatures.float().unsqueeze(-1)
    masked = scaled.masked_fill(logits < cutoff.unsqueeze(-1), float("-inf"))
    local_max = masked.max(dim=-1).values
    if _tp_size() > 1:
        gmax = local_max.clone()
        dist.all_reduce(gmax, op=dist.ReduceOp.MAX)
    else:
        gmax = local_max
    sumexp = torch.exp(masked - gmax.unsqueeze(-1)).sum(dim=-1)
    if _tp_size() > 1:
        total = sumexp.clone()
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    else:
        total = sumexp
    lse = gmax + torch.log(total.clamp_min(1e-30))
    probs = torch.exp(masked - lse.unsqueeze(-1))
    return probs, cutoff


def gather_rank_sums(local_sums: torch.Tensor) -> torch.Tensor:
    """All-gather per-rank [R] sums into ``[TP, R]`` on every rank."""
    tp = _tp_size()
    rows = local_sums.shape[0]
    if tp == 1:
        return local_sums.unsqueeze(0)
    out = local_sums.new_empty(tp * rows)
    _all_gather_into_tensor(out, local_sums.contiguous())
    return out.view(tp, rows)


# ---------------------------------------------------------------------------
# Fast single-sequence min-p-only speculative verification kernels
# ---------------------------------------------------------------------------

if HAS_TRITON:
    @triton.jit
    def _minp_sumexp_partial_kernel(
        logits_ptr, maxes_ptr, out_ptr,
        temp, log_mp, V, stride_r, num_chunks,
        CHUNK: tl.constexpr,
    ):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        maxv = tl.load(maxes_ptr + row).to(tl.float32)
        cutoff = maxv + temp * log_mp
        offs = chunk * CHUNK + tl.arange(0, CHUNK)
        mask = offs < V
        lg = tl.load(
            logits_ptr + row.to(tl.int64) * stride_r + offs,
            mask=mask, other=-float("inf"),
        ).to(tl.float32)
        keep = mask & (lg >= cutoff)
        val = tl.where(keep, tl.exp((lg - maxv) / temp), 0.0)
        tl.store(out_ptr + row * num_chunks + chunk, tl.sum(val, axis=0))

    @triton.jit
    def _verify_minp_accept_kernel(
        comb_ptr, maxes_ptr, sumexp_ptr, tok_ptr, rands_ptr, accept_ptr,
        temp, log_mp, K: tl.constexpr, V, stride_r,
    ):
        j = tl.program_id(0)
        if j >= K:
            return
        tok = tl.load(tok_ptr + j).to(tl.int64)
        t_row = j
        q_row = K + 1 + j
        lt = tl.load(comb_ptr + t_row.to(tl.int64) * stride_r + tok).to(tl.float32)
        lq = tl.load(comb_ptr + q_row.to(tl.int64) * stride_r + tok).to(tl.float32)
        mt = tl.load(maxes_ptr + t_row).to(tl.float32)
        mq = tl.load(maxes_ptr + q_row).to(tl.float32)
        zt = tl.load(sumexp_ptr + t_row).to(tl.float32)
        zq = tl.load(sumexp_ptr + q_row).to(tl.float32)
        ct = mt + temp * log_mp
        cq = mq + temp * log_mp
        pt = tl.where(lt >= ct, tl.exp((lt - mt) / temp) / zt, 0.0)
        pq = tl.where(lq >= cq, tl.exp((lq - mq) / temp) / zq, 0.0)
        u = tl.load(rands_ptr + j).to(tl.float32)
        log_ratio = (
            tl.log(tl.maximum(pt, 1e-30)) - tl.log(tl.maximum(pq, 1e-30)))
        acc = tl.log(tl.maximum(u, 1e-30)) < log_ratio
        tl.store(accept_ptr + j, tl.where(acc, 1, 0).to(tl.int32))

    @triton.jit
    def _residual_chunk_sums_kernel(
        comb_ptr, maxes_ptr, sumexp_ptr, out_ptr,
        temp, log_mp, K: tl.constexpr, V, stride_r, num_chunks,
        CHUNK: tl.constexpr,
    ):
        j = tl.program_id(0)
        chunk = tl.program_id(1)
        t_row = j
        q_row = K + 1 + j
        mt = tl.load(maxes_ptr + t_row).to(tl.float32)
        mq = tl.load(maxes_ptr + q_row).to(tl.float32)
        zt = tl.load(sumexp_ptr + t_row).to(tl.float32)
        zq = tl.load(sumexp_ptr + q_row).to(tl.float32)
        ct = mt + temp * log_mp
        cq = mq + temp * log_mp
        offs = chunk * CHUNK + tl.arange(0, CHUNK)
        mask = offs < V
        lt = tl.load(
            comb_ptr + t_row.to(tl.int64) * stride_r + offs,
            mask=mask, other=-float("inf"),
        ).to(tl.float32)
        lq = tl.load(
            comb_ptr + q_row.to(tl.int64) * stride_r + offs,
            mask=mask, other=-float("inf"),
        ).to(tl.float32)
        pt = tl.where(lt >= ct, tl.exp((lt - mt) / temp) / zt, 0.0)
        pq = tl.where(lq >= cq, tl.exp((lq - mq) / temp) / zq, 0.0)
        w = tl.where(mask, tl.maximum(pt - pq, 0.0), 0.0)
        tl.store(out_ptr + j * num_chunks + chunk, tl.sum(w, axis=0))

    @triton.jit
    def _residual_choose_chunk_kernel(
        chunk_sums_ptr, u_ptr, chunk_idx_ptr, local_target_ptr,
        num_chunks, BLOCK_R: tl.constexpr,
    ):
        j = tl.program_id(0)
        offs = tl.arange(0, BLOCK_R)
        mask = offs < num_chunks
        svals = tl.load(
            chunk_sums_ptr + j * num_chunks + offs, mask=mask, other=0.0)
        total = tl.sum(svals, axis=0)
        u = tl.load(u_ptr + j).to(tl.float32)
        target = u * tl.maximum(total, 1e-30)
        cdf = tl.cumsum(svals, axis=0)
        count = tl.sum((cdf <= target).to(tl.int32), axis=0)
        chunk_idx = tl.minimum(tl.maximum(count, 0), num_chunks - 1)
        prev = tl.sum(tl.where(offs == chunk_idx - 1, cdf, 0.0), axis=0)
        prev = tl.where(chunk_idx > 0, prev, 0.0)
        tl.store(chunk_idx_ptr + j, chunk_idx.to(tl.int32))
        tl.store(local_target_ptr + j, target - prev)

    @triton.jit
    def _residual_sample_chunk_kernel(
        comb_ptr, maxes_ptr, sumexp_ptr,
        chunk_idx_ptr, local_ptr, out_ptr,
        temp, log_mp, K: tl.constexpr, V, stride_r,
        CHUNK: tl.constexpr,
    ):
        j = tl.program_id(0)
        t_row = j
        q_row = K + 1 + j
        mt = tl.load(maxes_ptr + t_row).to(tl.float32)
        mq = tl.load(maxes_ptr + q_row).to(tl.float32)
        zt = tl.load(sumexp_ptr + t_row).to(tl.float32)
        zq = tl.load(sumexp_ptr + q_row).to(tl.float32)
        ct = mt + temp * log_mp
        cq = mq + temp * log_mp
        chunk = tl.load(chunk_idx_ptr + j)
        local = tl.load(local_ptr + j).to(tl.float32)
        offs = chunk * CHUNK + tl.arange(0, CHUNK)
        mask = offs < V
        lt = tl.load(
            comb_ptr + t_row.to(tl.int64) * stride_r + offs,
            mask=mask, other=-float("inf"),
        ).to(tl.float32)
        lq = tl.load(
            comb_ptr + q_row.to(tl.int64) * stride_r + offs,
            mask=mask, other=-float("inf"),
        ).to(tl.float32)
        pt = tl.where(lt >= ct, tl.exp((lt - mt) / temp) / zt, 0.0)
        pq = tl.where(lq >= cq, tl.exp((lq - mq) / temp) / zq, 0.0)
        w = tl.where(mask, tl.maximum(pt - pq, 0.0), 0.0)
        cdf = tl.cumsum(w, axis=0)
        pos = tl.sum((cdf <= local).to(tl.int32), axis=0)
        pos = tl.minimum(pos, CHUNK - 1)
        tok = chunk * CHUNK + pos
        tok = tl.where(tok < V, tok, V - 1)
        tl.store(out_ptr + j, tok.to(tl.int64))


_RESIDUAL_CHUNK = 1024


def minp_sumexp(comb: torch.Tensor, maxes: torch.Tensor,
                temp: float, log_mp: float) -> torch.Tensor:
    """Return sum_v exp((logit_v - max)/temp) over kept min-p support."""
    rows, V = comb.shape
    num_chunks = triton.cdiv(V, _RESIDUAL_CHUNK)
    part = torch.empty((rows, num_chunks), dtype=torch.float32,
                       device=comb.device)
    _minp_sumexp_partial_kernel[(rows, num_chunks)](
        comb, maxes, part, float(temp), float(log_mp), V, comb.stride(0),
        num_chunks, CHUNK=_RESIDUAL_CHUNK, num_warps=4)
    return part.sum(dim=-1)


def fast_verify_accept(
    comb: torch.Tensor, maxes: torch.Tensor, sumexp: torch.Tensor,
    tokens: torch.Tensor, randoms: torch.Tensor,
    temp: float, log_mp: float, K: int,
) -> torch.Tensor:
    accept = torch.empty(K, dtype=torch.int32, device=comb.device)
    _verify_minp_accept_kernel[(K,)](
        comb, maxes, sumexp, tokens, randoms, accept,
        float(temp), float(log_mp), K=K, V=comb.shape[1],
        stride_r=comb.stride(0), num_warps=1)
    return accept


def fast_residual_sample(
    comb: torch.Tensor, maxes: torch.Tensor, sumexp: torch.Tensor,
    randoms: torch.Tensor, temp: float, log_mp: float, K: int,
) -> torch.Tensor:
    """Sample one residual token for each of the K candidate rejection rows."""
    V = comb.shape[1]
    num_chunks = triton.cdiv(V, _RESIDUAL_CHUNK)
    chunk_sums = torch.empty((K, num_chunks), dtype=torch.float32,
                             device=comb.device)
    _residual_chunk_sums_kernel[(K, num_chunks)](
        comb, maxes, sumexp, chunk_sums,
        float(temp), float(log_mp), K=K, V=V, stride_r=comb.stride(0),
        num_chunks=num_chunks, CHUNK=_RESIDUAL_CHUNK, num_warps=4)
    chunk_idx = torch.empty(K, dtype=torch.int32, device=comb.device)
    local = torch.empty(K, dtype=torch.float32, device=comb.device)
    _residual_choose_chunk_kernel[(K,)](
        chunk_sums, randoms, chunk_idx, local, num_chunks,
        BLOCK_R=triton.next_power_of_2(num_chunks), num_warps=1)
    tokens = torch.empty(K, dtype=torch.int64, device=comb.device)
    _residual_sample_chunk_kernel[(K,)](
        comb, maxes, sumexp, chunk_idx, local, tokens,
        float(temp), float(log_mp), K=K, V=V, stride_r=comb.stride(0),
        CHUNK=_RESIDUAL_CHUNK, num_warps=4)
    return tokens


def sample_residual_rows(
    sampler,
    p_probs: torch.Tensor,
    q_probs: torch.Tensor,
    row_keys: list[int],
    generator: torch.Generator,
) -> list[int]:
    """Sample one token per row from normalize(max(0, p - q)) across TP shards."""
    weights = torch.clamp(p_probs.float() - q_probs.float(), min=0.0)
    local_sums = weights.sum(dim=-1)
    sums_tp = gather_rank_sums(local_sums)             # [TP, R]
    totals = sums_tp.sum(dim=0)                        # [R]
    rows = weights.shape[0]
    if rows == 0:
        return []
    # Draw the shared uniform + per-row reseed in one call so TP ranks stay
    # aligned. Seeding the owner-local multinomial from a shared draw keeps
    # its output stochastic across calls (a fixed seed per row would freeze
    # the residual token forever).
    v = torch.rand(rows, generator=generator, device=weights.device, dtype=torch.float32)
    v = v.clamp(max=1.0 - 1e-6) * totals
    reseed = torch.randint(
        0, 2**31 - 1, (rows,), generator=generator, device=weights.device,
        dtype=torch.int64).tolist()
    prefix = torch.cumsum(sums_tp, dim=0)
    owner = (prefix > v.unsqueeze(0)).to(torch.int32).argmax(dim=0)
    owner_list = owner.tolist()
    tokens = []
    rank = dist.get_rank() if _tp_size() > 1 else 0
    for row in range(rows):
        owner_r = int(owner_list[row])
        token = torch.full((1,), -1, dtype=torch.int64, device=weights.device)
        if rank == owner_r:
            # Owner-local RNG: only one rank draws, and the global token id is
            # stored so the reduction broadcasts it to every rank.
            local_gen = torch.Generator(device=weights.device)
            local_gen.manual_seed(
                (int(reseed[row]) ^ (int(row_keys[row]) * 0x9E3779B1)
                 ^ (row * 0x85EBCA6B)) & 0x7FFFFFFF)
            idx = torch.multinomial(
                weights[row], 1, generator=local_gen).to(torch.int64)
            token[0] = idx[0] + sampler.vocab_start
        if _tp_size() > 1:
            dist.all_reduce(token, op=dist.ReduceOp.MAX)
        tokens.append(int(token.item()))
    return tokens
