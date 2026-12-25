"""NemoChonk multimodal support: Tekken image template, processor, config, vision tower."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from kavor.engine.multimodal import (
    PromptInputs,
    build_token_media_hashes,
    placeholder_positions,
)
from kavor.models.nemochonk import (
    NemoChonkConfig,
    adapt_params_json,
)
from kavor.models.nemochonk_processor import NemoChonkProcessor
from kavor.utils.tekken import TekkenTokenizer


def _vision_config(**overrides):
    values = dict(
        model_type="nemochonk_vision",
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_channels=3, in_channels=3,
        temporal_patch_size=1, patch_size=14, spatial_merge_size=2,
        max_image_size=112, image_size=112, rope_theta=10000.0, norm_eps=1e-5,
        image_token_id=10, image_break_token_id=12, image_end_token_id=13,
        mm_projector_id="patch_merge", add_pre_mm_projector_layer_norm=True,
        adapter_bias=False, projector_gelu_tanh_approximate=True,
        hidden_act="silu", out_hidden_size=32, deepstack_visual_indexes=[],
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _fake_tekken_tokenizer():
    """A TekkenTokenizer with deterministic byte-level base encoding and real
    v15 chat-template methods (no 33 MB tekken.json needed in unit tests)."""
    tok = object.__new__(TekkenTokenizer)
    special = {
        "<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4,
        "[AVAILABLE_TOOLS]": 5, "[/AVAILABLE_TOOLS]": 6,
        "[TOOL_RESULTS]": 7, "[/TOOL_RESULTS]": 8, "[TOOL_CALLS]": 9,
        "[IMG]": 10, "<pad>": 11, "[IMG_BREAK]": 12, "[IMG_END]": 13,
        "[PREFIX]": 14, "[MIDDLE]": 15, "[SUFFIX]": 16,
        "[SYSTEM_PROMPT]": 17, "[/SYSTEM_PROMPT]": 18,
        "[TOOL_CONTENT]": 19, "[THINK]": 20, "[/THINK]": 21,
        "[ARGS]": 22, "[CALL_ID]": 23,
        "[MODEL_SETTINGS]": 24, "[/MODEL_SETTINGS]": 25,
    }
    tok._special_rev = special
    tok._special = [None] * 32
    for text, token_id in special.items():
        tok._special[token_id] = text
    tok.num_special_tokens = 1000
    tok.vocab_size = 262144
    tok.bos_token_id = 1
    tok.eos_token_id = 2
    tok.pad_token_id = 11
    tok.unk_token_id = 0
    tok.bos_token = "<s>"
    tok.eos_token = "</s>"
    tok.pad_token = "<pad>"
    tok.unk_token = "<unk>"
    tok._encode_base = lambda text: [
        1000 + byte for byte in text.encode("utf-8")]

    def decode(token_ids, skip_special_tokens=False):
        pieces = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id < len(tok._special):
                if not skip_special_tokens and tok._special[token_id] is not None:
                    pieces.append(tok._special[token_id])
            else:
                pieces.append(bytes([token_id - 1000]).decode("utf-8", errors="replace"))
        return "".join(pieces)

    tok.decode = decode
    return tok


def _messages(images):
    content = [{"type": "text", "text": "描述这张图"}]
    content.extend({"type": "image", "image": image} for image in images)
    return [{"role": "user", "content": content}]


def test_processor_expands_image_tokens_and_keeps_literal_text_safe():
    tokenizer = _fake_tekken_tokenizer()
    config = _vision_config()
    processor = NemoChonkProcessor(tokenizer, config)
    assert tokenizer.image_token_id == 10

    image1 = Image.new("RGB", (64, 64), (255, 0, 0))
    image2 = Image.new("RGB", (100, 190), (0, 255, 0))
    messages = _messages([image1, image2])
    messages[0]["content"].insert(0, {"type": "text", "text": "literal [IMG] "})

    inputs = PromptInputs.build_inputs(
        tokenizer, processor, messages, max_pixels=None)

    # image1: 64x64 -> 3x3 merged tokens (6x6 patches); image2: 100x190 within
    # max_image_size 112 -> 3x4 merged tokens (6x8 patches).
    assert inputs.mm_inputs.image.grid_thw.tolist() == [[1, 6, 6], [1, 8, 6]]
    items = inputs.mm_inputs.image.items
    assert [item.embed_rows for item in items] == [9, 12]
    assert [item.pixel_rows for item in items] == [36, 48]
    assert inputs.mm_inputs.image.pixel_values.shape == (84, 3 * 14 * 14)

    # Each image row is its own contiguous [IMG] run (break/end between rows).
    runs = inputs.mm_inputs.image.placeholder_runs
    assert [length for _, length in runs] == [3, 3, 3, 3, 3, 3, 3]
    positions = placeholder_positions(runs)
    assert len(positions) == 9 + 12

    # The literal [IMG] in user text was encoded from bytes, not promoted to id 10.
    assert inputs.token_ids.count(10) == 21
    hashes = inputs.mm_inputs.token_media_hashes
    assert all(hashes[pos] is not None for pos in positions)
    image1_positions, image2_positions = positions[:9], positions[9:]
    assert {hashes[pos] for pos in image1_positions} == {items[0].hash_id}
    assert {hashes[pos] for pos in image2_positions} == {items[1].hash_id}


def test_processor_max_pixels_caps_token_grid():
    tokenizer = _fake_tekken_tokenizer()
    processor = NemoChonkProcessor(tokenizer, _vision_config())
    image = Image.new("RGB", (112, 112), "blue")  # 4x4 merged tokens without cap

    capped = PromptInputs.build_inputs(
        tokenizer, processor, _messages([image]),
        max_pixels=28 * 28 * 4)
    assert capped.mm_inputs.image.grid_thw.tolist() == [[1, 4, 4]]
    assert sum(i.embed_rows for i in capped.mm_inputs.image.items) == 4

    uncapped = PromptInputs.build_inputs(
        tokenizer, processor, _messages([image]), max_pixels=None)
    assert uncapped.mm_inputs.image.grid_thw.tolist() == [[1, 8, 8]]
    assert sum(i.embed_rows for i in uncapped.mm_inputs.image.items) == 16


def test_processor_rejects_video_and_placeholder_mismatch():
    tokenizer = _fake_tekken_tokenizer()
    processor = NemoChonkProcessor(tokenizer, _vision_config())
    with pytest.raises(ValueError, match="视频"):
        processor(
            input_ids=[1, 3, 10, 10, 4],
            videos=[[Image.new("RGB", (8, 8))]],
        )
    with pytest.raises(ValueError, match="placeholder"):
        processor(
            input_ids=[1, 3, 10, 4],
            images=[Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))],
        )


def test_tokenizer_image_chunk_and_image_first_order():
    tokenizer = _fake_tekken_tokenizer()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"},
        {"type": "image", "image": Image.new("RGB", (8, 8))},
    ]}]
    tokens = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True)
    inst = tokenizer.get_special_token("[INST]")
    end = tokenizer.get_special_token("[/INST]")
    assert tokens[tokens.index(inst) + 1] == 10
    assert tokens[-1] == end
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    assert text.startswith("<s>")
    assert text.index("[IMG]") < text.index("first")


def test_build_token_media_hashes_handles_multi_run_items():
    item = SimpleNamespace(hash_id=b"img", embed_rows=5)
    hashes = build_token_media_hashes(
        10,
        SimpleNamespace(placeholder_runs=[(1, 2), (4, 1), (6, 2)], items=[item]),
    )
    assert [i for i, value in enumerate(hashes) if value is not None] == [1, 2, 4, 6, 7]
    assert all(hashes[i] == b"img" for i in [1, 2, 4, 6, 7])


def _text_params():
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    return {
        "dim": 128, "n_layers": len(pattern), "head_dim": 32,
        "hidden_dim": 256, "n_heads": 2, "n_kv_heads": 1,
        "max_position_embeddings": 4096, "vocab_size": 1024,
        "norm_eps": 1e-5, "hybrid_layer_pattern": pattern,
        "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32,
            "v_head_dim": 16, "conv_kernel_size": 4, "num_householder": 2,
        },
        "residual": {"wide_residual": {
            "num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "moe": {
            "num_experts": 8, "num_experts_per_tok": 2,
            "expert_hidden_dim": 128, "expert_latent_dim": 32,
            "routed_scale": 2.0, "router_bias_space": "score",
            "num_shared_experts": 1,
        },
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6,
                "fp8_indexer": True, "fp8_kv_cache": True},
        "vision_encoder": {
            "image_token_id": 10, "image_break_token_id": 12,
            "image_end_token_id": 13, "intermediate_size": 512,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "mm_projector_id": "patch_merge", "spatial_merge_size": 2,
            "hidden_size": 64, "num_channels": 3,
            "image_size": 1540, "max_image_size": 1540, "patch_size": 14,
            "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False, "projector_gelu_tanh_approximate": True,
        },
    }


def test_adapt_params_json_and_config_split():
    adapted = adapt_params_json(_text_params())
    vision = adapted["vision_config"]
    assert vision["hidden_size"] == 64
    assert vision["out_hidden_size"] == 128
    assert vision["in_channels"] == 3
    assert vision["temporal_patch_size"] == 1
    assert vision["image_break_token_id"] == 12
    assert vision["projector_gelu_tanh_approximate"] is True

    config = NemoChonkConfig.from_json(".", adapted)
    assert config.vision_config is not None
    assert config.vision_config.head_dim == 16
    assert config.text_config.hidden_size == 128
    assert config.text_config.quantization_config["quant_method"] == "mxfp8"

    text_only = dict(_text_params())
    text_only.pop("vision_encoder")
    text_only_adapted = adapt_params_json(text_only)
    assert "vision_config" not in text_only_adapted
    text_cfg = NemoChonkConfig.from_json(".", text_only_adapted)
    assert text_cfg.vision_config is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 和 flash-attn")
def test_vision_tower_matches_eager_reference():
    from kavor.models.nemochonk_vision import (
        NemoChonkPatchMerger,
        NemoChonkVisionLanguageAdapter,
        NemoChonkVisionTransformer,
        VisionRMSNorm,
        apply_vision_rope,
        vision_embeddings_parallel,
    )

    torch.manual_seed(0)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        cfg = _vision_config(
            hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, patch_size=14, spatial_merge_size=2,
            max_image_size=112, image_size=112, out_hidden_size=32,
        )
        with torch.device("cuda"):
            encoder = NemoChonkVisionTransformer(cfg).eval()
            norm = VisionRMSNorm(64, eps=1e-5)
            merger = NemoChonkPatchMerger(cfg).eval()
            adapter = NemoChonkVisionLanguageAdapter(cfg, 32).eval()
            for module in (encoder, norm, merger, adapter):
                for param in module.parameters():
                    param.data.normal_(0, 0.05)

        # images: 64x64 -> 6x6 patches, 40x80 -> 6x4 patches? compute grids:
        # 64x64 resized to 84x84 -> 6x6; 56x112 -> 8x4? use explicit grids.
        grid = torch.tensor([[1, 6, 8], [1, 4, 6]], dtype=torch.long, device="cuda")
        num_patches = 48 + 24
        patches = torch.randn(num_patches, 3 * 14 * 14, device="cuda")
        with torch.no_grad():
            features = encoder(patches, grid)
            projected = adapter(merger(norm(features), grid))

        # Eager fp32 reference with the same weights and grid segmentation.
        def rms(x, weight, eps=1e-5):
            xf = x.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            return xf.to(x.dtype) * weight

        with torch.no_grad():
            weight = encoder.patch_conv.weight
            x = F.linear(patches.bfloat16(), weight.reshape(64, -1))
            x = rms(x, encoder.ln_pre.weight)
            positions, rows = [], []
            for _, h, w in grid.tolist():
                rows.append(h * w)
                hh, ww = torch.meshgrid(
                    torch.arange(h, device="cuda"),
                    torch.arange(w, device="cuda"), indexing="ij")
                positions.append(torch.stack((hh.reshape(-1), ww.reshape(-1)), dim=1))
            positions = torch.cat(positions, dim=0)
            inv = encoder.inv_freq
            angles = torch.cat((
                positions[:, 0].float()[:, None] * inv[0::2],
                positions[:, 1].float()[:, None] * inv[1::2],
            ), dim=-1)
            cos, sin = angles.cos(), angles.sin()
            heads, head_dim = 4, 16
            for layer in encoder.transformer.layers:
                attn = layer.attention
                a_in = rms(x, layer.attention_norm.weight)
                q = attn.wq(a_in).view(-1, heads, head_dim)
                k = attn.wk(a_in).view(-1, heads, head_dim)
                v = attn.wv(a_in).view(-1, heads, head_dim)
                q, k = apply_vision_rope(q, k, cos, sin)
                parts, offset = [], 0
                for length in rows:
                    qq = q[offset:offset + length].float().transpose(0, 1)
                    kk = k[offset:offset + length].float().transpose(0, 1)
                    vv = v[offset:offset + length].float().transpose(0, 1)
                    att = (qq @ kk.transpose(-1, -2) * head_dim ** -0.5).softmax(-1) @ vv
                    parts.append(att.transpose(0, 1).reshape(length, -1).bfloat16())
                    offset += length
                x = x + attn.wo(torch.cat(parts, dim=0))
                ff = layer.feed_forward
                f_in = rms(x, layer.ffn_norm.weight)
                x = x + ff.w2(F.silu(ff.w1(f_in)) * ff.w3(f_in))
            ref_merged = norm(x)
            merged_parts = []
            for (h, w), part in zip([(6, 8), (4, 6)], ref_merged.split([48, 24])):
                image_grid = part.view(h, w, 64).permute(2, 0, 1).unsqueeze(0)
                grid_out = F.unfold(image_grid, kernel_size=2, stride=2)
                merged_parts.append(grid_out.view(64 * 4, -1).t())
            ref_merge = merger.merging_layer(torch.cat(merged_parts, dim=0))
            ref_out = adapter.w_out(
                F.gelu(adapter.w_in(ref_merge), approximate="tanh"))

        assert features.shape == (num_patches, 64)
        assert projected.shape == (18, 32)
        assert torch.allclose(features.float(), x.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(projected.float(), ref_out.float(), atol=2e-2, rtol=2e-2)

        holder = SimpleNamespace(
            vision_config=cfg, vision_encoder=encoder,
            pre_mm_projector_norm=norm, patch_merger=merger,
            vision_language_adapter=adapter)
        with torch.no_grad():
            merged_parallel, deepstack = vision_embeddings_parallel(
                holder, patches, grid)
        assert deepstack == []
        assert merged_parallel.shape == (48 // 4 + 24 // 4, 32)
        assert torch.allclose(
            merged_parallel.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    finally:
        torch.set_default_dtype(prev_dtype)


def test_text_only_build_inputs_bypasses_processor():
    tokenizer = _fake_tekken_tokenizer()
    processor = NemoChonkProcessor(tokenizer, _vision_config())

    def fail_call(*args, **kwargs):
        raise AssertionError("text-only fast path should not call processor")

    processor.__call__ = fail_call  # type: ignore[method-assign]
    inputs = PromptInputs.build_inputs(
        tokenizer, processor, [{"role": "user", "content": "hello"}],
        need_prompt=False)
    assert inputs.mm_inputs is None
    assert inputs.prompt == ""
    expected = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        tokenize=True, add_generation_prompt=True)
    assert inputs.token_ids == expected


def test_tekken_message_token_cache_consistency():
    tokenizer = _fake_tekken_tokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "long user message " * 50},
    ]
    first = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True)
    second = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True)
    assert first == second
    changed = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "different message"},
    ]
    other = tokenizer.apply_chat_template(
        changed, tokenize=True, add_generation_prompt=True)
    assert other != first
    expected = tokenizer.apply_chat_template(
        changed, tokenize=True, add_generation_prompt=True)
    assert other == expected
