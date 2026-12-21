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
