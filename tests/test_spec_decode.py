"""Unit tests for speculative decoding scheduling/commit and config parsing."""

import pickle

import pytest

from kavor.engine.scheduler import Scheduler
from kavor.engine.sequence import SequenceStatus
from kavor.models.nemochonk import adapt_params_json


def spec_config(make_config, **overrides):
    defaults = dict(
        has_linear_attention=True,
        num_linear_state_groups=1,
        num_kvcache_blocks=64,
        speculative_method="mtp",
        speculative_num_tokens=3,
    )
    defaults.update(overrides)
    return make_config(**defaults)


def test_sequence_spec_num_tokens_pickle_roundtrip(make_seq):
    seq = make_seq([1, 2, 3], max_tokens=8)
    seq.spec_num_tokens = 3
    seq.is_prefill = False
    seq.append_token(4)
    data = pickle.loads(pickle.dumps(seq))
    assert data.spec_num_tokens == 3


def test_scheduler_spec_decode_reserves_and_commits_multiple_tokens(
        make_seq, make_config):
    sched = Scheduler(spec_config(make_config))
    seq = make_seq(list(range(4)), max_tokens=10)  # block_size=4
    sched.add(seq)

    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq]
    sched.postprocess(batch, [5], True)
    assert seq.num_tokens == 5 and seq.num_cached_tokens == 4

    batch, is_prefill = sched.schedule()
    assert not is_prefill and batch == [seq]
    assert seq.spec_num_tokens == 3
    # One extra KV block is reserved for positions up to 5+3-1=7.
    assert len(seq.block_table) == 2

    sched.postprocess(batch, [[11, 12, 13]], False)
    assert seq.token_ids == list(range(4)) + [5, 11, 12, 13]
    assert seq.num_cached_tokens == 7
    assert seq.last_token == 13
    assert not seq.is_finished


def test_scheduler_spec_decode_truncates_at_eos(make_seq, make_config):
    sched = Scheduler(spec_config(make_config))
    seq = make_seq([1, 2, 3, 4], max_tokens=10)
    sched.add(seq)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [5], True)

    batch, is_prefill = sched.schedule()
    assert not is_prefill
    sched.postprocess(batch, [[11, 0, 12]], False)
    assert seq.is_finished
    assert seq.completion_token_ids == [5, 11, 0]
    assert not sched.running
    # All request blocks and state blocks were returned to the free list.
    assert len(sched.block_manager.free_block_ids) == 63  # 64 - 1 padding block


def test_scheduler_disables_spec_for_penalty_and_unsupported_sampling(
        make_seq, make_config):
    sched = Scheduler(spec_config(make_config, num_kvcache_blocks=32))
    seq_pen = make_seq([1, 2, 3, 4], max_tokens=10)
    seq_pen.repetition_penalty = 1.1
    sched.add(seq_pen)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [5], True)
    sched.schedule()
    assert seq_pen.spec_num_tokens == 0


def test_scheduler_spec_k_keeps_full_width_near_max_tokens_and_trims(
        make_seq, make_config):
    sched = Scheduler(spec_config(make_config))
    seq = make_seq([1, 2, 3, 4], max_tokens=3)  # after prefill: completion=1
    sched.add(seq)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [5], True)

    batch, is_prefill = sched.schedule()
    assert not is_prefill
    # Full draft width is kept so the captured verify graph still applies.
    assert seq.spec_num_tokens == 3
    sched.postprocess(batch, [[6, 7, 8]], False)
    # Postprocess appends only up to max_tokens and finishes the request.
    assert seq.is_finished
    assert seq.completion_token_ids == [5, 6, 7]


def test_scheduler_spec_k_shrinks_near_max_model_len(make_seq, make_config):
    sched = Scheduler(spec_config(make_config, max_model_len=10))
    seq = make_seq([1, 2, 3, 4], max_tokens=100)
    seq.num_cached_tokens = 8
    assert sched._spec_decode_tokens(seq) == 1  # room = 10 - 1 - 8 = 1
    seq.num_cached_tokens = 9
    assert sched._spec_decode_tokens(seq) == 0
    seq.num_cached_tokens = 5
    assert sched._spec_decode_tokens(seq) == 3


def test_adapt_params_json_exposes_mtp_metadata():
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    params = {
        "dim": 128,
        "n_layers": len(pattern),
        "head_dim": 32,
        "hidden_dim": 256,
        "n_heads": 2,
        "n_kv_heads": 1,
        "max_position_embeddings": 4096,
        "vocab_size": 1024,
        "norm_eps": 1e-5,
        "hybrid_layer_pattern": pattern,
        "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32,
            "v_head_dim": 16, "conv_kernel_size": 4, "num_householder": 2,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "moe": {
            "num_experts": 8, "num_experts_per_tok": 2,
            "expert_hidden_dim": 128, "expert_latent_dim": 32,
            "routed_scale": 2.0, "router_bias_space": "score",
            "num_shared_experts": 1,
        },
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6,
                "fp8_indexer": True, "fp8_kv_cache": True},
        "mtp": {"n_layers": 1, "depth": 3, "is_moe": True,
                "shortcut_moe": True},
    }
    adapted = adapt_params_json(params)
    assert adapted["mtp_depth"] == 3
    assert adapted["mtp_num_layers"] == 1
    assert adapted["mtp_config"]["depth"] == 3
