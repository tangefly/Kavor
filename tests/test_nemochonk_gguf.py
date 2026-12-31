from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kavor.config import Config
from kavor.utils.tekken import TekkenTokenizer

gguf = pytest.importorskip("gguf")

from kavor.models.nemochonk_gguf import (
    GGUFExperts, _gdp_shard, _mtp_config_from_gguf, _mtp_target,
    _restore_logits, _unpack_mxfp4_shard, _vision_config_from_mmproj,
    _vision_target,
)


def test_single_file_config_and_tekken(tmp_path):
    pytest.importorskip("tiktoken")
    path = tmp_path / "nano.gguf"
    writer = gguf.GGUFWriter(path, "nemochonk")
    writer.add_tokenizer_pre("tekken-num3")
    special = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "<pad>"]
    special += [f"<SPECIAL_{i}>" for i in range(len(special), 1000)]
    alphabet = gguf.vocab.bytes_to_unicode()
    writer.add_token_list(special + [alphabet[b] for b in range(256)])
    writer.add_float32("general.sampling.temp", 0.7)
    for key, value in {
        "block_count": 3, "context_length": 1048576, "vocab_size": 1256,
        "embedding_length": 3072, "attention.head_count": 16, "attention.key_length": 256,
        "ssm.group_count": 24, "ssm.time_step_rank": 24, "ssm.state_size": 128,
        "ssm.inner_size": 1536, "ssm.conv_kernel": 4, "hyper_connection.count": 3,
        "expert_count": 512, "expert_used_count": 10, "expert_shared_count": 1,
        "expert_gating_func": 2, "moe_latent_size": 768, "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048,
    }.items():
        writer.add_uint32("nemochonk." + key, value)
    writer.add_bool("nemochonk.expert_weights_norm", True)
    writer.add_float32("nemochonk.attention.layer_norm_epsilon", 1e-6)
    writer.add_float32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32("nemochonk.expert_weights_scale", 3.16)
    writer.add_string("nemochonk.router_bias_space", "score")
    writer.add_array("nemochonk.feed_forward_length", [12288, 0, 0])
    writer.add_array("nemochonk.expert_feed_forward_length", [0, 0, 4096])
    writer.add_array("nemochonk.attention.head_count_kv", [0, 0, 1])
    writer.add_tensor("output_norm.weight", np.ones(3072, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    config = Config(str(path), rdzv_port=12345)
    assert config.text_config.hybrid_layer_pattern == "M-M*E"
    assert config.text_config.linear_value_head_dim == 64
    assert config.generation_config["temperature"] == pytest.approx(0.7)
    assert config.vision_config is None and config.text_config.mtp_depth is None
    with pytest.raises(ValueError, match="GPU-resident"):
        Config(str(path), rdzv_port=12345, expert_offload=True)
    with pytest.raises(ValueError, match="MTP weights"):
        Config(str(path), rdzv_port=12345, speculative_config={"method": "mtp"})
    tok = TekkenTokenizer.from_gguf(path)
    text = "你好 1234567!"
    assert tok.encode("[INST]" + text) == [1, 3] + [1000 + b for b in text.encode()]
    assert tok.decode(tok.encode(text, add_special_tokens=False)) == text


def test_gdp_householder_order_before_tp_split():
    attn = SimpleNamespace(num_k_heads=4, num_householder=3, q_dim_total=4,
                           k_dim_total=12, tp_size=2, tp_rank=1)
    rows = np.arange(28).reshape(28, 1)
    expected = [2, 6, 10, 3, 7, 11]
    for name in ("attn_k.weight", "attn_v.weight", "ssm_beta.weight"):
        np.testing.assert_array_equal(_gdp_shard(name, rows[:12], attn)[:, 0], expected)
    conv = _gdp_shard("ssm_conv1d.weight", rows, attn)
    np.testing.assert_array_equal(conv[:, 0], [2, 3, 6, 10, 14, 7, 11, 15, 18, 22, 26, 19, 23, 27])


def test_wide_residual_inverse():
    logits = torch.tensor([-5.0, 0.0, 2.0])
    for name, data in [("read_logit", logits.sigmoid()), ("write_logit", 2 * logits.sigmoid()),
                       ("retention_logit", (1 - 0.1 * (-logits).sigmoid()).diag())]:
        torch.testing.assert_close(_restore_logits(name, data, 0.1), logits, atol=1e-4, rtol=0)
    with pytest.raises(ValueError, match="diagonal"):
        _restore_logits("retention_logit", torch.ones(3, 3), 0.1)
    tiny = torch.tensor([1e-17])
    torch.testing.assert_close(2 * _restore_logits("write_logit", tiny, 0.1).sigmoid(),
                               tiny, rtol=1e-5, atol=0)


def test_packed_expert_tp_shards(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    cfg = SimpleNamespace(n_routed_experts=3, moe_latent_size=256,
                          moe_intermediate_size=512, activation_tanh_clamp_scale=16.0)
    experts = GGUFExperts(cfg)
    up = np.arange(3 * 512 * 110, dtype=np.uint8).reshape(3, 512, 110)
    down = np.arange(3 * 256 * 196, dtype=np.uint8).reshape(3, 256, 196)
    experts.load("w1", up, "IQ3_S", "cpu")
    experts.load("w2", down, "IQ3_XXS", "cpu")
    assert experts.w1.is_contiguous() and experts.w2.is_contiguous()
    np.testing.assert_array_equal(experts.w1.numpy(), up[:, 256:, :])
    np.testing.assert_array_equal(experts.w2.numpy(), down[:, :, 98:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("tokens", [1, 65])
@pytest.mark.parametrize("up,down", [("IQ3_S", "IQ3_XXS"), ("IQ2_XXS", "IQ2_S")])
def test_gguf_moe_matches_dequantized_reference(tokens, up, down):
    from kavor.kernels.gguf_moe import gguf_moe

    rng = np.random.default_rng(42)

    def packed(qtype, n, k):
        qt = gguf.GGMLQuantizationType[qtype]
        block, size = gguf.GGML_QUANT_SIZES[qt]
        data = rng.integers(0, 256, (5, n, k // block * size), dtype=np.uint8)
        data.reshape(-1, size)[:, :2].view(np.float16)[:] = 0.0005
        dequant = torch.from_numpy(gguf.dequantize(data, qt)).cuda().bfloat16().float()
        return torch.from_numpy(data).cuda(), dequant

    w1, ref1 = packed(up, 512, 256)
    w2, ref2 = packed(down, 256, 512)
    x = torch.tensor(rng.standard_normal((tokens, 256)), device="cuda", dtype=torch.bfloat16)
    weights, ids = torch.tensor(rng.random((tokens, 5)), device="cuda", dtype=torch.float32).topk(2)
    actual = gguf_moe(x, ids.int(), weights, w1, w2, up, down, 16.0)
    h = (ref1[ids] @ x.float()[:, None, :, None]).bfloat16()
    act = (16 * torch.tanh(h.float() / 16)).bfloat16().relu().square()
    expected = ((ref2[ids] @ act.float()).squeeze(-1) * weights[..., None]).sum(1)
    assert (expected - actual).norm() < 0.002 * expected.norm()


def test_sidecar_configs_and_mappings():
    tokens = ["[IMG]", "[IMG_BREAK]", "[IMG_END]"]
    fields = {
        "general.architecture": "clip", "clip.has_vision_encoder": True,
        "clip.vision.embedding_length": 2048, "clip.vision.feed_forward_length": 6144,
        "clip.vision.block_count": 30, "clip.vision.attention.head_count": 16,
        "clip.vision.image_size": 1540, "clip.vision.preproc_image_size": 1540,
        "clip.vision.patch_size": 14, "clip.vision.spatial_merge_size": 2,
        "clip.rope.freq_base": 10000.0,
        "clip.vision.attention.layer_norm_epsilon": 1e-6,
        "clip.vision.projection_dim": 3072,
    }
    tensors = {"mm.input_norm.weight": (0, (2048,), "F32"),
               "v.patch_embd.weight": (0, (2048, 3, 14, 14), "F32")}
    vc = _vision_config_from_mmproj(tokens, fields, tensors)
    assert vc["hidden_size"] == 2048 and vc["out_hidden_size"] == 3072
    assert vc["image_token_id"] == 0 and vc["add_pre_mm_projector_layer_norm"]
    assert vc["projector_gelu_tanh_approximate"] is True
    assert (_vision_target("v.blk.3.ffn_gate.weight")
            == "vision_encoder.transformer.layers.3.feed_forward.w1.weight")
    assert (_vision_target("v.blk.3.ffn_up.weight")
            == "vision_encoder.transformer.layers.3.feed_forward.w3.weight")
    assert _vision_target("mm.2.weight") == "vision_language_adapter.w_out.weight"
    assert _vision_target("v.token_embd.img_break") is None

    mtp_fields = {
        "general.architecture": "nemochonk", "nemochonk.block_count": 41,
        "nemochonk.nextn_predict_layers": 1,
        "nemochonk.attention.indexer.top_k": 2048,
        "nemochonk.attention.indexer.head_count": 4,
        "nemochonk.attention.indexer.key_length": 128,
        "nemochonk.attention.layer_norm_epsilon": 1e-6,
    }
    mc = _mtp_config_from_gguf({"block_count": 40}, mtp_fields)
    assert mc["mtp_depth"] == 3 and mc["mtp_num_layers"] == 1
    assert mc["mtp_config"]["dsa"]["topk"] == 2048
    assert (_mtp_target("blk.40.attn_q.weight", mtp_fields, {})
            == "mtp.layers.0.self_attn.wq.weight")
    assert (_mtp_target("blk.40.nextn.eh_proj.weight", mtp_fields, {})
            == "mtp.eh_proj.weight")
    assert (_mtp_target("blk.40.ffn_down_exps.weight", mtp_fields, {})
            == "mtp.layers.0.moe.experts.w2")
    assert _mtp_target("token_embd.weight", mtp_fields, {}) is None


@pytest.mark.parametrize("proj", ["w1", "w2"])
def test_mxfp4_gguf_unpack_matches_reference(proj):
    from kavor.kernels.mxfp4_moe import dequant_mxfp4

    rng = np.random.default_rng(7)
    experts, rows, k = 2, 64, 128
    blocks = k // 32
    raw = rng.integers(0, 256, (experts, rows, blocks, 17), dtype=np.uint8)
    raw[..., 0] = rng.integers(120, 132, (experts, rows, blocks), dtype=np.uint8)
    data = raw.reshape(experts, rows, blocks * 17)
    ref = torch.from_numpy(
        gguf.dequantize(data, gguf.GGMLQuantizationType.MXFP4)).float()
    for rank in (0, 1):
        weight, scale = _unpack_mxfp4_shard(data, proj, k, 2, rank)
        got = dequant_mxfp4(torch.from_numpy(weight),
                            torch.from_numpy(scale)).float()
        if proj == "w1":
            expected = ref[:, rank * (rows // 2):(rank + 1) * (rows // 2)]
        else:
            expected = ref[..., rank * (k // 2):(rank + 1) * (k // 2)]
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
