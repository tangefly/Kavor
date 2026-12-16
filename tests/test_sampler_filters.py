"""Top-k / top-p / min-p 过滤与 Gumbel-max 采样的数值/分布测试(需要 CUDA)。"""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")

from kavor.kernels.sampler import Sampler, cutoff_from_sorted_candidates  # noqa: E402

DEV = "cuda"


def _params(rows, *, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0):
    return (
        torch.full((rows,), temperature, dtype=torch.float32, device=DEV),
        torch.full((rows,), top_p, dtype=torch.float32, device=DEV),
        torch.full((rows,), top_k, dtype=torch.long, device=DEV),
        torch.full((rows,), min_p, dtype=torch.float32, device=DEV),
    )


def _reference_keep(logits, *, temperature, top_p, top_k, min_p):
    """Reference keep mask: temperature -> top_k -> top_p -> min_p."""
    logits = logits.float()
    if top_k > 0:
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    scaled = logits / temperature if temperature > 0 else logits
    probs = torch.softmax(scaled, dim=-1)
    keep = torch.isfinite(probs) & (probs > 0)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_before = sorted_probs.cumsum(0) - sorted_probs
        keep_sorted = (cum_before < top_p)
        keep_sorted[0] = True
        keep = torch.zeros_like(keep)
        keep[sorted_idx[keep_sorted]] = True
    if min_p > 0:
        max_prob = probs.max()
        keep = keep & (probs >= min_p * max_prob)
    if not keep.any():
        keep[probs.argmax()] = True
    return keep, probs


def test_cutoff_top_k_top_p_min_p_reference():
    logits = torch.tensor(
        [[5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.0, -1.0]], dtype=torch.float32)
    sorted_vals = torch.sort(logits, descending=True).values
    temps = torch.tensor([1.0])
    for top_p, top_k, min_p in [
        (1.0, 3, 0.0),
        (1.0, 0, 0.0),
        (0.8, 0, 0.0),
        (0.8, 4, 0.0),
        (1.0, 3, 0.0),
        (1.0, 0, 0.2),
    ]:
        cutoff = cutoff_from_sorted_candidates(
            sorted_vals, temps,
            torch.tensor([top_p]), torch.tensor([top_k]), torch.tensor([min_p]))
        keep_ref, _ = _reference_keep(
            logits[0], temperature=1.0, top_p=top_p, top_k=top_k, min_p=min_p)
        got = logits[0] >= cutoff[0]
        assert torch.equal(got, keep_ref), (top_p, top_k, min_p, cutoff, keep_ref)


def test_greedy_is_unaffected_by_filters():
    torch.manual_seed(0)
    N, V = 128, 4096
    logits = torch.randn(N, V, dtype=torch.bfloat16, device=DEV)
    sampler = Sampler()
    sampler.seed.zero_()
    temps = torch.zeros(N, dtype=torch.float32, device=DEV)
    top_ps = torch.rand(N, device=DEV)
    top_ks = torch.randint(1, 10, (N,), device=DEV)
    min_ps = torch.rand(N, device=DEV) * 0.5
    tokens = sampler(logits, temps, top_ps, top_ks, min_ps)
    assert torch.equal(tokens, logits.float().argmax(dim=-1))


@pytest.mark.parametrize(
    "top_p,top_k,min_p", [
        (1.0, 20, 0.0),
        (0.95, 20, 0.0),
        (0.8, 0, 0.0),
        (1.0, 0, 0.2),
        (0.9, 10, 0.05),
    ],
)
def test_sampler_filtered_distribution_matches_reference(top_p, top_k, min_p):
    torch.manual_seed(1)
    V = 64
    logits = (torch.randn(V, device=DEV) * 3).to(torch.bfloat16)
    keep, probs_ref = _reference_keep(
        logits, temperature=1.0, top_p=top_p, top_k=top_k, min_p=min_p)
    allowed = keep.nonzero().flatten()
    ref_probs = probs_ref[allowed]
    ref_probs = ref_probs / ref_probs.sum()

    sampler = Sampler()
    N = 40000
    batch = logits.unsqueeze(0).expand(N, V).contiguous()
    temps, top_ps, top_ks, min_ps = _params(
        N, temperature=1.0, top_p=top_p, top_k=top_k, min_p=min_p)
    # full_vocab=True exercises the full-distribution path (top_p without top_k).
    tokens = sampler(batch, temps, top_ps, top_ks, min_ps,
                     full_vocab=(top_k <= 0))
    assert torch.isin(tokens, allowed).all().item()
    freq = torch.bincount(tokens, minlength=V).float()[allowed] / N
    assert (freq - ref_probs).abs().max().item() < 0.025


def test_sampler_filtered_reproducible():
    torch.manual_seed(2)
    V = 128
    logits = torch.randn(16, V, dtype=torch.bfloat16, device=DEV)
    sampler = Sampler()
    temps, top_ps, top_ks, min_ps = _params(
        16, temperature=1.0, top_p=0.9, top_k=20)
    sampler.seed.zero_()
    a = sampler(logits, temps, top_ps, top_ks, min_ps)
    sampler.seed.zero_()
    b = sampler(logits, temps, top_ps, top_ks, min_ps)
    assert torch.equal(a, b)


def test_full_vocab_matches_candidate_path():
    torch.manual_seed(3)
    V = 256
    logits = torch.randn(8, V, dtype=torch.bfloat16, device=DEV)
    temps, top_ps, top_ks, min_ps = _params(
        8, temperature=1.0, top_p=0.95, top_k=20)
    sampler = Sampler()
    sampler.seed.zero_()
    candidate = sampler(logits, temps, top_ps, top_ks, min_ps, full_vocab=False)
    sampler.seed.zero_()
    full = sampler(logits, temps, top_ps, top_ks, min_ps, full_vocab=True)
    assert torch.equal(candidate, full)

    # Greedy temperature=0 also matches in both paths.
    samples = [sampler(logits, torch.zeros(8, device=DEV), top_ps, top_ks, min_ps,
                       full_vocab=True) for _ in range(2)]
    assert torch.equal(samples[0], logits.float().argmax(dim=-1))
