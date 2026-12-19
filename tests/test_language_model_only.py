"""--language-model-only: CLI/config flag, multimodal rejection, weight skipping."""

import argparse
import json

import pytest
import torch
from PIL import Image

from kavor.config import Config
from kavor.engine.multimodal import PromptInputs
from kavor.interface.cli import add_server_args
from kavor.models.modeling_auto import AutoModelForCausalLM


def _minimal_params():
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


def test_cli_language_model_only_flag():
    parser = argparse.ArgumentParser()
    add_server_args(parser)
    default = parser.parse_args(["/tmp/model"])
    assert default.language_model_only is False
    enabled = parser.parse_args(["/tmp/model", "--language-model-only"])
    assert enabled.language_model_only is True


def test_config_language_model_only_hides_vision_config(tmp_path):
    (tmp_path / "params.json").write_text(
        json.dumps(_minimal_params()), encoding="utf-8")

    text_only = Config(str(tmp_path), language_model_only=True)
    assert text_only.language_model_only is True
    assert text_only.vision_config is None
    assert text_only.hf_config.language_model_only is True
    assert text_only.text_config.language_model_only is True
    assert text_only.text_config.hidden_size == 128

    multimodal = Config(str(tmp_path))
    assert multimodal.language_model_only is False
    assert multimodal.vision_config is not None
    assert multimodal.hf_config.language_model_only is False


def test_prompt_inputs_rejects_media_without_processor():
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=True, **kwargs):
            text = "|".join(str(m.get("content")) for m in messages)
            return [ord(c) for c in text] if tokenize else text

        def __call__(self, prompt, return_tensors="pt"):
            return {"input_ids": torch.tensor([[ord(c) for c in prompt]])}

    tokenizer = FakeTokenizer()
    inputs = PromptInputs.build_inputs(
        tokenizer, None, [{"role": "user", "content": "hello"}])
    assert inputs.token_ids == [ord(c) for c in "hello"]

    with pytest.raises(ValueError, match="language-model-only"):
        PromptInputs.build_inputs(
            tokenizer, None,
            [{"role": "user", "content": [
                {"type": "image", "image": Image.new("RGB", (8, 8))},
            ]}])


def test_vision_weight_prefixes_ignored_only_in_text_only_mode():
    class DummyModel:
        ignore_weight_prefixes = ("mtp.",)
        vision_weight_prefixes = ("model.visual.",)
        language_model_only = False

    assert AutoModelForCausalLM._weight_ignore_prefixes(DummyModel()) == ("mtp.",)
    DummyModel.language_model_only = True
    assert AutoModelForCausalLM._weight_ignore_prefixes(DummyModel()) == (
        "mtp.", "model.visual.")
