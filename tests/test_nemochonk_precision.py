"""Precision-focused GPU tests for the NemoChonk reference adaptation.

Covers:
- MXFP8 (1x32 UE8M0) weight conversion and W8A16 GEMM vs torch reference;
- indexer query UE8M0 quantization;
- wide-residual fused read/write rounding vs reference formulas;
- causal conv1d fp32-silu path (reference NemoChonk semantics).
"""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA")


def _mxfp8_dequant(weight, scale):
    n, k = weight.shape
    sf = (scale.to(torch.int32) << 23).view(torch.float32)
    return (weight.float().view(n, k // 32, 32) * sf.unsqueeze(-1)).view(n, k)


def test_draft_shortlist_keeps_target_int8_blocks_and_clears_old_context():
    from kavor.layers.quant.fp8 import quantize_weight_blocks_int8
    from kavor.models.nemochonk import NemoChonkForCausalLM

    output_weight = torch.randn(512, 128, device="cuda", dtype=torch.bfloat16)
    all_weights, all_scales = quantize_weight_blocks_int8(output_weight)
    head = SimpleNamespace(tp_rank=1, tp_size=2, vocab_start_idx=256,
                           vocab_end_idx=512, num_embeddings_per_partition=256,
                           weight=all_weights[256:], _i8_scale=all_scales[2:])
    model = SimpleNamespace(lm_head=head, text_config=SimpleNamespace(
        speculative_draft_vocab_size=256, speculative_draft_context_blocks=1))
    NemoChonkForCausalLM._load_mtp_draft_head(model, output_weight.cpu())
    NemoChonkForCausalLM.mtp_prepare_shortlist(model, 1, [290, 291, 490])
    assert model.mtp_draft_token_ids.tolist() == list(range(128, 384))
    assert torch.equal(model._mtp_draft_weight, all_weights[128:384])
    assert torch.equal(model._mtp_draft_scale, all_scales[1:3])
    NemoChonkForCausalLM.mtp_prepare_shortlist(model, 2, [1, 15])
    assert model.mtp_draft_token_ids[128:].tolist() == [-1] * 128
    assert model.mtp_draft_context_seq_id == 2


def test_draft_projection_skips_padded_columns():
    from kavor.kernels.fp8.decode_gemm import decode_fp8_linear
    from kavor.layers.quant.fp8 import quantize_weight_blocks_int8

    hidden = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")
    weight, scale = quantize_weight_blocks_int8(
        torch.randn(384, 256, dtype=torch.bfloat16, device="cuda"))
    token_ids = torch.arange(384, dtype=torch.int32, device="cuda")
    token_ids[128:256] = -1
    out = torch.full((1, 384), float("nan"), dtype=torch.float32, device="cuda")
    reference = decode_fp8_linear(hidden, weight, scale, out_dtype=torch.float32)
    decode_fp8_linear(hidden, weight, scale, out_dtype=torch.float32, out=out,
                      output_token_ids=token_ids)
    torch.testing.assert_close(out[:, token_ids >= 0], reference[:, token_ids >= 0],
                               rtol=0, atol=0)
    assert out[:, 128:256].isnan().all()


@pytest.mark.parametrize(("rows", "verify_tokens"), [(3, True), (2, True), (3, False)])
def test_verification_stages_experts_without_moving_collectives(monkeypatch, rows, verify_tokens):
    from kavor.models import nemochonk
    from kavor.utils.context import reset_context, set_context

    main = torch.cuda.current_stream()
    expert_calls = []
    reductions = []

    def all_reduce(value, *, async_op=False):
        assert torch.cuda.current_stream() == main
        reductions.append(async_op)
        return SimpleNamespace(wait=lambda: None)

    def experts(x, ids, weights, route_ready_event=None, *, reduce_results=True):
        expert_calls.append((torch.cuda.current_stream() == main, reduce_results))
        result = x.float() + 2
        if reduce_results:
            all_reduce(result)
        return result

    monkeypatch.setattr(nemochonk.dist, "all_reduce", all_reduce)
    model = SimpleNamespace(
        tp_size=2, _stage_verify_experts=True, experts=experts,
        _route=lambda x: (None, None), routed_expert_down_proj=lambda x: x + 1,
        shared_experts=lambda x: x + 4, routed_expert_norm=lambda x: x,
        routed_expert_up_proj=lambda x: x,
    )
    hidden = torch.ones((rows, 16), dtype=torch.bfloat16, device="cuda")
    set_context(False, verify_tokens=verify_tokens)
    try:
        staged = nemochonk.NemoChonkMoE.begin_staged(model, hidden)
        early = rows == 3 and verify_tokens
        assert expert_calls == ([(False, False)] if early else [])
        assert not reductions
        routed, shared = nemochonk.NemoChonkMoE.finish_staged(model, hidden, staged)
    finally:
        reset_context()

    assert expert_calls == ([(False, False)] if early else [(True, True)])
    assert reductions == [False, True]
    torch.testing.assert_close(routed, hidden + 3)
    torch.testing.assert_close(shared, hidden + 4)


def test_offloaded_decode_router_preserves_topk_across_small_batches():
    from kavor.models.nemochonk import NemoChonkMoE
    from kavor.utils.context import reset_context, set_context

    gen = torch.Generator(device="cuda").manual_seed(12)
    gate = torch.randn(512, 2048, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.02
    inputs = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda", generator=gen)
    router = SimpleNamespace(
        router_bias_space="score", gate_weight=gate, scoring_func="sigmoid",
        router_biases=torch.zeros(512, dtype=torch.float32, device="cuda"),
        top_k=10, routed_scaling_factor=1.0, _stable_decode_router=True,
    )
    set_context(False)
    try:
        ids, weights = NemoChonkMoE._route(router, inputs)
        for rows in (1, 3, 6, 8, 15):
            actual_ids, actual_weights = NemoChonkMoE._route(router, inputs[:rows])
            torch.testing.assert_close(actual_ids, ids[:rows], rtol=0, atol=0)
            torch.testing.assert_close(actual_weights, weights[:rows], rtol=0, atol=0)
        set_context(False, context_lens=torch.tensor([12, 12, 0, 0], device="cuda"))
        padded_ids, padded_weights = NemoChonkMoE._route(router, inputs[:4])
        torch.testing.assert_close(padded_ids[:2], ids[:2], rtol=0, atol=0)
        torch.testing.assert_close(padded_ids[2:], ids[:1].expand(2, -1), rtol=0, atol=0)
        torch.testing.assert_close(padded_weights[:2], weights[:2], rtol=0, atol=0)
    finally:
        reset_context()


def test_decode_padding_leaves_recurrent_state_untouched():
    from kavor.kernels.attention.causal_conv1d import causal_conv1d_update_inplace
    from kavor.kernels.attention.gdp import gdp_decode_fused

    def bf16(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    active = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device="cuda")
    live = active > 0
    slots = torch.arange(4, dtype=torch.int32, device="cuda")
    state = torch.randn(4, 2, 32, 32, dtype=torch.float32, device="cuda")
    conv_state = bf16(4, 128, 2)
    q, k, v, decay, beta = bf16(4, 2, 32), bf16(4, 2, 2, 32), bf16(4, 2, 2, 32), bf16(4, 2), bf16(4, 2, 2)
    a_log = torch.rand(2, dtype=torch.float32, device="cuda")
    dt_bias = torch.rand_like(a_log)
    x, weight = bf16(4, 128), bf16(128, 3)

    def gdp(pool, rows=None):
        return gdp_decode_fused(q, k, v, decay, beta, a_log, dt_bias, None,
                                pool, slots, 0.2, active_rows=rows)

    def conv(pool, rows=None):
        return causal_conv1d_update_inplace(x, pool, slots, weight, active_rows=rows)

    for update, initial in ((gdp, state), (conv, conv_state)):
        full_state, masked_state = initial.clone(), initial.clone()
        expected = update(full_state)
        actual = update(masked_state, active)
        torch.testing.assert_close(actual[live], expected[live], rtol=0, atol=0)
        torch.testing.assert_close(masked_state[live], full_state[live], rtol=0, atol=0)
        torch.testing.assert_close(masked_state[~live], initial[~live], rtol=0, atol=0)
        assert torch.count_nonzero(actual[~live]).item() == 0


def test_mxfp8_linear_matches_dequant_reference():
    from kavor.kernels.fp8.mxfp8 import (
        dequantize_mxfp8_weight, mxfp8_w8a16_linear, quantize_weight_to_mxfp8,
    )

    torch.manual_seed(0)
    N, K = 512, 3072
    w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.1
    raw = (w.float().view(N, K // 32, 32).abs().amax(-1) / 448.0)
    bits = raw.view(torch.int32)
    scale = ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    q, e8m0 = quantize_weight_to_mxfp8(w, scale)
    w_ref = dequantize_mxfp8_weight(q, e8m0).float()
    assert torch.equal(
        _mxfp8_dequant(q, e8m0).to(torch.bfloat16), w_ref.to(torch.bfloat16))
    for M in (1, 7, 16, 33, 65):
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        y = mxfp8_w8a16_linear(x, q, e8m0)
        ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
        rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 5e-4, (M, rel)


def test_indexer_q_ue8m0_quantization():
    from kavor.kernels.nemochonk_ops import quantize_indexer_q_ue8m0

    torch.manual_seed(1)
    q = torch.randn(5, 4, 128, dtype=torch.bfloat16, device="cuda")
    out = quantize_indexer_q_ue8m0(q, 0.0)
    # torch reference with upward power-of-two per-head scales
    qf = q.float()
    amax = qf.abs().amax(-1)
    raw = amax / 448.0
    bits = raw.view(torch.int32)
    scale = ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q8 = (qf * inv[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    ref = (q8.float() * scale[..., None]).to(torch.bfloat16)
    assert torch.equal(out, ref)


def test_wide_residual_fused_matches_reference():
    from kavor.kernels.nemochonk_ops import wide_read_norm, wide_write

    torch.manual_seed(2)
    B, H, S = 32, 3072, 3
    streams = torch.randn(B, H * S, dtype=torch.bfloat16, device="cuda")
    rl = torch.randn(S, device="cuda")
    wl = torch.randn(S, device="cuda")
    rtl = torch.randn(S, device="cuda")
    norm_w = torch.ones(H, dtype=torch.bfloat16, device="cuda")
    read = wide_read_norm(streams, rl, norm_w, 1e-5, S)
    rs = streams.unflatten(-1, (S, H))
    mix = torch.matmul(torch.sigmoid(rl.float()).to(rs.dtype), rs).to(
        norm_w.dtype).float()
    ref = (mix * torch.rsqrt(mix.pow(2).mean(-1, keepdim=True) + 1e-5)
           * norm_w.float()).to(norm_w.dtype)
    assert torch.equal(read, ref)

    u = torch.randn(B, H, dtype=torch.bfloat16, device="cuda")
    e = torch.randn(B, H, dtype=torch.bfloat16, device="cuda")
    out = wide_write(streams, u, wl, rtl, 0.1, S, extra_update=e)
    shape = (1, S, 1)
    write = (2.0 * torch.sigmoid(wl.float())).view(shape)
    retention = (1.0 - 0.1 * torch.sigmoid(-rtl.float())).view(shape)
    ref_w = (rs.float() * retention
             + (u.float() + e.float()).unsqueeze(-2) * write).to(torch.bfloat16)
    assert (out.float() - ref_w.flatten(-2).float()).abs().max().item() < 0.02


def test_causal_conv_fp32_silu_path():
    from kavor.kernels.attention.causal_conv1d import varlen_causal_conv1d

    torch.manual_seed(3)
    T, C, K = 7, 64, 4
    x = torch.randn(T, C, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(C, K, dtype=torch.bfloat16, device="cuda") * 0.2
    cu = torch.tensor([0, 3, T], dtype=torch.int64, device="cuda")
    states = torch.zeros(2, C, K - 1, dtype=torch.bfloat16, device="cuda")
    y = varlen_causal_conv1d(
        x, cu, states, w, None, "silu", max_len=4, round_before_act=False)
    ref = torch.zeros_like(x)
    for s, e in ((0, 3), (3, T)):
        pad = torch.nn.functional.pad(x[s:e].float().T, (K - 1, 0))
        yy = torch.nn.functional.conv1d(
            pad.unsqueeze(0), w.float().unsqueeze(1), groups=C).squeeze(0).T
        ref[s:e] = (yy / (1 + torch.exp(-yy))).to(torch.bfloat16)
    assert torch.equal(y, ref)
