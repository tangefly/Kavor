"""GPU tests for speculative rejection-sampling helpers."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA")


@pytest.mark.parametrize("predictions", [[0, 2, 3], [1, 0, 3], [1, 2, 3]])
def test_single_greedy_device_drafts_match_host_verification(predictions):
    from kavor.spec_decode.engine import SpeculativeEngine

    engine = SpeculativeEngine.__new__(SpeculativeEngine)
    engine.runner = SimpleNamespace(_penalty_active=lambda seq: False)
    engine.states = {}
    seqs = [SimpleNamespace(seq_id=17, temperature=0, top_p=1, top_k=0)]
    logits = torch.zeros((3, 4), device="cuda")
    logits[range(3), predictions] = 1.0
    host = engine.verify(seqs, [[1, 2]], {}, logits, [5])
    device = engine.verify(seqs, torch.tensor([1, 2], device="cuda"), {}, logits, [5])
    assert device.new_tokens == host.new_tokens
    assert device.accept_lengths == host.accept_lengths
    hidden = torch.randn(3, 8, device="cuda")
    engine.commit_states(seqs, [5], device, hidden)
    state = engine.states[17]
    torch.testing.assert_close(state.hidden, hidden.index_select(0, host.row_indices))
    assert state.input_ids.tolist() == host.new_tokens[0]


def test_direct_greedy_sampler_preserves_chunk_ties_and_seed():
    from kavor.kernels.sampler import Sampler

    logits = torch.full((2, 2050), -1.0, device="cuda", dtype=torch.bfloat16)
    logits[0, [3, 2049]] = 1.0
    logits[1, 2048] = 2.0
    sampler = Sampler()
    expected = sampler(logits, torch.zeros(2, device="cuda"))
    result = sampler.greedy(logits)
    assert result.tolist() == expected.tolist() == [3, 2048]
    assert sampler.seed.item() == 2


def test_draft_shortlist_argmax_uses_global_ids_and_masks_padding():
    from kavor.kernels.sampler import Sampler

    ids = torch.arange(2050, device="cuda", dtype=torch.int32) + 20000
    ids[2048] = 30
    ids[2049] = -1
    logits = torch.zeros((2, ids.numel()), device="cuda")
    logits[:, 17] = 1
    logits[0, 2048] = 1
    logits[:, 2049] = 100
    assert Sampler().greedy(logits, token_ids=ids).tolist() == [30, 20017]


def test_residual_sampling_distribution():
    from kavor.spec_decode.sampler import sample_residual_rows

    p = torch.tensor([0.55, 0.15, 0.10, 0.05, 0.05, 0.04, 0.03, 0.03],
                     device="cuda", dtype=torch.float32)
    q = torch.tensor([0.05, 0.30, 0.20, 0.20, 0.10, 0.05, 0.05, 0.05],
                     device="cuda", dtype=torch.float32)
    residual = torch.clamp(p - q, min=0)
    residual = residual / residual.sum()
    sampler = SimpleNamespace(vocab_start=0)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(1234)
    n = 4000
    counts = torch.zeros(8, dtype=torch.float64, device="cuda")
    for _ in range(n):
        tok = sample_residual_rows(
            sampler, p.unsqueeze(0), q.unsqueeze(0), [7], gen)[0]
        counts[tok] += 1
    empirical = counts / n
    assert (empirical - residual).abs().max().item() < 0.04
    # Tokens with zero residual mass must never be sampled.
    assert empirical[2:].sum().item() < 0.02


def test_filtered_probabilities_matches_reference():
    from kavor.kernels.sampler import Sampler
    from kavor.spec_decode.sampler import filtered_probabilities

    torch.manual_seed(0)
    vocab = 128
    logits = torch.randn(2, vocab, device="cuda", dtype=torch.float32) * 2
    temps = torch.tensor([1.0, 0.7], device="cuda")
    top_ps = torch.tensor([0.9, 1.0], device="cuda")
    top_ks = torch.tensor([0, 32], device="cuda", dtype=torch.long)
    min_ps = torch.tensor([0.0, 0.01], device="cuda")
    samp = Sampler(tp_size=1, vocab_start=0, total_vocab_size=vocab)
    probs, cutoff = filtered_probabilities(
        samp, logits, temps, top_ps, top_ks, min_ps)
    # Reference: mask by the same cutoff, then softmax with temperature.
    ref = logits.float() / temps[:, None]
    ref = ref.masked_fill(logits < cutoff.to(logits.dtype)[:, None],
                          float("-inf"))
    ref = torch.softmax(ref, dim=-1)
    torch.testing.assert_close(probs, ref, rtol=1e-5, atol=1e-6)


def test_indexer_multi_query_matches_single():
    from kavor.kernels.attention.indexer import indexer_decode_scores

    torch.manual_seed(1)
    T, H, D = 4, 4, 128
    block_size, width = 64, 4
    q = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
    w = torch.rand(T, H, device="cuda", dtype=torch.float32)
    k_cache = torch.randn(width * block_size, D, device="cuda").to(
        torch.float8_e4m3fn)
    k_scale = torch.rand(width * block_size, device="cuda",
                         dtype=torch.float32) + 0.5
    block_table = torch.arange(width, device="cuda", dtype=torch.int32)
    block_table = block_table.unsqueeze(0).repeat(T, 1).contiguous()
    context_lens = torch.tensor([130, 131, 132, 255], device="cuda",
                                dtype=torch.int32)
    args = (q, w, k_cache, block_table, context_lens,
            block_size * D, D, block_size)
    ref = indexer_decode_scores(*args, k_scale=k_scale, group_size=1)
    out = indexer_decode_scores(*args, k_scale=k_scale, group_size=T)
    torch.testing.assert_close(out, ref)
