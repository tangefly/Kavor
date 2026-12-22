"""GGUF 加载器的纯函数单测(不需要真实权重文件)。"""

from types import SimpleNamespace

import pytest
import torch

from kavor.models.gguf_loader import _Qwen35Layout, resolve_gguf_file


def _text_config(num_layers=2, key_heads=2, value_heads=6,
                 key_head_dim=4, value_head_dim=4):
    return SimpleNamespace(
        num_hidden_layers=num_layers,
        linear_num_key_heads=key_heads,
        linear_num_value_heads=value_heads,
        linear_key_head_dim=key_head_dim,
        linear_value_head_dim=value_head_dim,
    )


def test_resolve_gguf_file(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"")
    assert resolve_gguf_file(str(gguf)) == str(gguf)
    assert resolve_gguf_file(str(tmp_path)) == str(gguf)

    # A normal HF directory (config.json) is not treated as a GGUF model.
    (tmp_path / "config.json").write_text("{}")
    assert resolve_gguf_file(str(tmp_path)) is None
    (tmp_path / "config.json").unlink()

    (tmp_path / "other.gguf").write_bytes(b"")
    with pytest.raises(ValueError, match="multiple"):
        resolve_gguf_file(str(tmp_path))


def test_qwen35_layout_names():
    layout = _Qwen35Layout(_text_config())
    assert layout.map("token_embd.weight") == (
        "model.language_model.embed_tokens.weight", None)
    assert layout.map("output.weight") == ("lm_head.weight", None)
    assert layout.map("blk.0.attn_norm.weight")[0] == (
        "model.language_model.layers.0.input_layernorm.weight")
    assert layout.map("blk.1.attn_k.weight")[0] == (
        "model.language_model.layers.1.self_attn.k_proj.weight")
    assert layout.map("blk.0.attn_qkv.weight")[0] == (
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
    # MTP block (blk.{num_hidden_layers}) is skipped via the mtp. prefix.
    assert layout.map("blk.2.ffn_up.weight")[0].startswith("mtp.")
    with pytest.raises(ValueError, match="unsupported GGUF tensor"):
        layout.map("blk.0.unknown.weight")


def test_qwen35_linear_attention_permutations():
    cfg = _text_config()  # key_dim=8, value_dim=24, query_key_rows=16
    layout = _Qwen35Layout(cfg)

    # Tiled order lists which grouped head index each position holds.
    tiled_idx = torch.arange(cfg.linear_num_value_heads).reshape(
        cfg.linear_num_key_heads, cfg.linear_num_value_heads // cfg.linear_num_key_heads,
    ).transpose(0, 1).reshape(-1)
    _, transform = layout.map("blk.0.ssm_dt.bias")
    assert torch.equal(
        transform(tiled_idx.float()), torch.arange(cfg.linear_num_value_heads).float())

    # in_proj_qkv: q/k rows untouched, value rows tiled -> grouped.
    heads, per_k, dim = cfg.linear_num_key_heads, 3, cfg.linear_value_head_dim
    grouped = torch.arange(heads * per_k * dim, dtype=torch.float32)
    tiled = grouped[torch.arange(heads * per_k * dim).reshape(
        heads, per_k, dim).transpose(0, 1).reshape(-1)]
    qkv = torch.zeros(16 + heads * per_k * dim, 1)
    qkv[:16, 0] = 7.0
    qkv[16:, 0] = tiled
    _, transform = layout.map("blk.0.attn_qkv.weight")
    out = transform(qkv)
    assert torch.equal(out[:16, 0], torch.full((16,), 7.0))
    assert torch.equal(out[16:, 0], grouped)


def test_qwen35_log_negate_and_subtract_one():
    cfg = _text_config()
    layout = _Qwen35Layout(cfg)
    _, transform = layout.map("blk.0.ssm_a")
    grouped = torch.arange(cfg.linear_num_value_heads).float()
    tiled = grouped[torch.arange(cfg.linear_num_value_heads).reshape(
        cfg.linear_num_key_heads, 3).transpose(0, 1).reshape(-1)]
    # ssm_a stores -exp(A_log); the loader applies log(-x) then tiled -> grouped.
    out = transform(-torch.exp(tiled))
    assert torch.allclose(out, grouped)

    _, norm_transform = layout.map("blk.0.attn_norm.weight")
    w = torch.tensor([1.5, 0.5], dtype=torch.float32)
    assert torch.allclose(norm_transform(w), torch.tensor([0.5, -0.5]))


def test_qwen35_conv1d_unsqueeze():
    layout = _Qwen35Layout(_text_config())
    _, transform = layout.map("blk.0.ssm_conv1d.weight")
    rows = 2 * _text_config().linear_num_key_heads * _text_config().linear_key_head_dim + (
        _text_config().linear_num_value_heads * _text_config().linear_value_head_dim)
    out = transform(torch.zeros(rows, 4))
    assert out.shape == (rows, 1, 4)


def test_repack_q8_0_layout():
    import torch

    from kavor.models.gguf_loader import _repack_q8_0

    # Two 256-weight chunks (8 Q8_0 blocks each): each block is d(2) + qs(32).
    rows = 2
    chunks = 2
    raw = torch.arange(rows * chunks * 8 * 34, dtype=torch.int64).to(torch.uint8)
    raw = raw.reshape(rows, chunks * 8 * 34)
    rep = _repack_q8_0(raw)
    assert rep.shape == raw.shape
    old = raw.reshape(rows, chunks, 8, 34)
    new = rep.reshape(rows, chunks, 272)
    # d's of all 8 blocks first, then the qs bytes block by block.
    assert torch.equal(new[:, :, :16], old[:, :, :, :2].reshape(rows, chunks, 16))
    assert torch.equal(new[:, :, 16:], old[:, :, :, 2:].reshape(rows, chunks, 256))


def test_pack_native_weight_layouts():
    from kavor.models.gguf_loader import _pack_native_weight

    rows, chunks = 2, 2
    # IQ4_NL: per 8-block chunk, d(2)+qs(16) -> ds first then all qs.
    raw = torch.arange(rows * chunks * 8 * 18, dtype=torch.int64).to(torch.uint8)
    raw = raw.reshape(rows, chunks * 8 * 18)
    rep = _pack_native_weight("IQ4_NL", raw)
    assert rep.shape == raw.shape
    old = raw.reshape(rows, chunks, 8, 18)
    new = rep.reshape(rows, chunks, 144)
    assert torch.equal(new[:, :, :16], old[:, :, :, :2].reshape(rows, chunks, 16))
    assert torch.equal(new[:, :, 16:], old[:, :, :, 2:].reshape(rows, chunks, 128))

    # Q3_K/Q6_K blocks are padded to 112/224 bytes with zeros.
    for qtype, src, dst in (("Q3_K", 110, 112), ("Q6_K", 210, 224)):
        nb = 2
        raw = torch.randint(0, 256, (rows, nb * src), dtype=torch.uint8)
        out = _pack_native_weight(qtype, raw)
        assert out.shape == (rows, nb * dst)
        blocks = out.view(rows, nb, dst)
        assert torch.equal(blocks[:, :, :src], raw.view(rows, nb, src))
        assert int(blocks[:, :, src:].abs().max()) == 0
