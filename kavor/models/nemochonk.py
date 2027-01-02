"""NemoChonk (Mistral 5 Nano / Mistral Large 5) text model for Kavor.

Architecture summary (from the checkpoint's ``params.json``):

* 72 sublayers collapsed to 40 decoder blocks: 32 GDP linear-attention mixers
  and 8 DSA sparse-attention mixers; FFNs are 28 latent MoE, 4 dense
  clamped-ReLU^2 MLPs and 8 none.
* 3-stream wide residual connections (read/write logits per branch, learned
  retention) around every mixer and FFN.
* GDP: gated delta rule with ``num_householder`` delta steps per token, depthwise
  causal conv over q/k/v, per-token decay and output gate.
* DSA: NoPE MQA (16 heads / 1 KV head, head_dim 256) with a lightning indexer
  (LayerNorm + 4 heads x 128, weighted ReLU scores) selecting top-k tokens; the
  context fits the budget -> dense causal flash attention.
* Latent MoE: router on the shortcut input (sigmoid + bias, score space),
  routed experts in 768-dim latent space stored as packed MXFP4, RMSNorm +
  latent->hidden up-projection, plus a shared clamped-ReLU^2 expert.
* Multimodal: an optional Pixtral-style vision tower (image input only) with
  patch merger + two-layer GELU adapter into the text hidden size; image
  tokens replace the ``[IMG]`` placeholder embeddings before the wide residual
  streams. MTP draft weights are built when speculative decoding is enabled.
* Decode-oriented vLLM-inspired schedule: MoE routing + latent down-projection
  run on a side stream overlapped with the mixer for decode batches, and the
  shared expert overlaps the routed-expert path on the main stream.

Trunk linears follow the checkpoint's reference precision for the quantized
projections: layers carrying `qscale_weight` (DSA attention, indexer wq_b,
dense and shared experts) use MXFP8 (E4M3 + 1x32 UE8M0 checkpoint scales);
routed experts stay packed MXFP4. For bandwidth-bound BF16 linears (GDP
projections and output projection, MoE latent down/up projections, LM head)
weights are blockwise (128x128 symmetric) INT8 with BF16 activations, cutting
weight bytes in half while preserving BF16 accumulation. `dsa.fp8_indexer`
and `dsa.fp8_kv_cache` use the reference FP8 cache layouts (UE8M0 per-token
indexer scales, per-128 UE8M0 scales for the DSA K/V cache). GDP/DSA
projections are fused after loading to reduce launches; the output head
computes logits in fp32 (`unemb_logits_in_fp32`).
"""

import math
import os
import re
from collections import Counter
from copy import copy
from glob import glob

import torch
import torch.distributed as dist
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from safetensors import safe_open
from torch import nn
from tqdm.auto import tqdm

from kavor.hardware import get_device_spec
from kavor.kernels.attention.causal_conv1d import (
    causal_conv1d_update_inplace,
    conv_state_repair,
    conv_state_repair_multi,
    varlen_causal_conv1d,
    varlen_causal_conv1d_pool,
    varlen_conv_state_update,
)
from kavor.kernels.attention.flash_attention_kvcache import (
    store_kvcache,
    store_kvcache_fp8,
)
from kavor.kernels.attention.indexer import (
    finalize_prefill_selection,
    indexer_decode_scores,
    indexer_prefill_scores,
    indexer_write_k_cache,
    topk_to_cache_offsets,
)
from kavor.kernels.attention.gdp import (
    compute_log_decay,
    gdp_decode,
    gdp_decode_fused,
    gdp_prefill,
    gdp_prefill_recurrent,
    gdp_state_replay,
    gdp_state_replay_multi,
    gdp_verify_g_beta,
)
from kavor.kernels.attention.sparse_mqa import (
    dense_cache_row_offsets,
    dense_prefill_row_offsets,
    sparse_mqa_attention,
)
from kavor.kernels.fp8.decode_gemm import decode_fp8_linear, int8_w8a16_linear
from kavor.kernels.fp8.mxfp8 import mxfp8_w8a16_linear, quantize_weight_to_mxfp8
from kavor.kernels.layernorm import RMSNorm
from kavor.kernels.mxfp4_moe import mxfp4_fused_moe
from kavor.kernels.nemochonk_ops import (
    clamped_relu2,
    grouped_rmsnorm_gated,
    layer_norm as fused_layer_norm,
    quantize_indexer_q_ue8m0,
    router_sigmoid_topk,
    small_m_bf16_linear,
    wide_read_norm,
    wide_read_norm_dual,
    wide_write,
    wide_write_read,
)
from kavor.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from kavor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    ReplicatedLinear,
    RowParallelLinear,
)
from kavor.layers.quant.fp8 import Mxfp8LinearMethod, quantize_weight_blocks_int8
from kavor.models.configuration_auto import KavorConfig, register_config
from kavor.models.nemochonk_vision import (
    NemoChonkPatchMerger,
    NemoChonkVisionLanguageAdapter,
    NemoChonkVisionTransformer,
    VisionRMSNorm,
    select_visible_rows,
    vision_embeddings_parallel,
)
from kavor.utils.context import get_context

try:
    from kavor.utils.fla_fast import install as _install_fla_fast
    _install_fla_fast()
except Exception:
    pass


# torch 2.14 renamed all_gather_into_tensor -> all_gather_single (old name kept).
_all_gather_into_tensor = getattr(
    dist, "all_gather_single", dist.all_gather_into_tensor)


# One side stream per device for the MoE shared expert (overlaps with the
# routed experts and hides its all-reduce latency).
_AUX_STREAMS = {}


def _aux_stream(device):
    ctx = _AUX_STREAMS.get(device.index)
    if ctx is None:
        # ready/done bracket the shared-expert side-stream work; the extra
        # route events bracket the MoE router + down projection that is
        # staged before the mixer (vLLM staged-MoE style overlap).
        ctx = (torch.cuda.Stream(device=device),
               torch.cuda.Event(), torch.cuda.Event(),
               torch.cuda.Event(), torch.cuda.Event())
        _AUX_STREAMS[device.index] = ctx
    return ctx


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a hybrid pattern into decoder blocks: (mixer_types, ffn_types)."""
    mixers: list[str] = []
    ffns: list[str] = []
    for idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            mixers.append("linear_attention" if ch == "M" else "full_attention")
            ffns.append("none")
        elif ch in ("-", "E"):
            if not ffns or ffns[-1] != "none":
                raise ValueError(
                    f"unexpected {ch!r} at position {idx} of hybrid_layer_pattern")
            ffns[-1] = "dense" if ch == "-" else "moe"
        else:
            raise ValueError(
                f"unexpected {ch!r} at position {idx} of hybrid_layer_pattern")
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in the 72-char pattern to its decoder block."""
    blocks: list[int] = []
    block = -1
    for ch in pattern:
        if ch in ("M", "*"):
            block += 1
        blocks.append(block)
    return blocks


def adapt_params_json(params: dict, model_dir: str = "") -> dict:
    """Convert Mistral ``params.json`` into a KavorConfig dict."""
    if not params.get("hybrid_layer_pattern") or not params.get("gdp"):
        raise ValueError("params.json is not a NemoChonk / Mistral Large 5 config")
    pattern = params["hybrid_layer_pattern"]
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    if len(pattern) != params["n_layers"]:
        raise ValueError(
            f"hybrid_layer_pattern has {len(pattern)} sublayers, n_layers={params['n_layers']}")
    if params.get("layer_naming_convention") not in (None, "megatron"):
        raise ValueError("only megatron layer_naming_convention is supported")
    if params.get("nope") not in (None, "nope"):
        raise ValueError("NemoChonk text attention is NoPE")

    gdp = params["gdp"]
    wide = params["residual"]["wide_residual"]
    moe = params["moe"]
    dsa = params.get("dsa") or {}

    # index_topk_pattern per decoder block: full/shared/off -> F/S/D
    sharing = dsa.get("sharing")
    if sharing:
        sub = sharing.split(",")
        if len(sub) == 1:
            sub = sub * len(pattern)
        if len(sub) != len(pattern):
            raise ValueError(
                f"dsa.sharing has {len(sub)} entries, expected {len(pattern)}")
        block_sharing = [mode for mode, ch in zip(sub, pattern) if ch in ("M", "*")]
        idx_map = {"full": "F", "shared": "S", "off": "D"}
        index_topk_pattern = [idx_map.get(mode, "D") for mode in block_sharing]
        if "S" in index_topk_pattern:
            raise NotImplementedError(
                "dsa.sharing='shared' indexers are not supported")
    else:
        index_topk_pattern = [
            "F" if lt == "full_attention" else "D" for lt in layer_types]

    max_pos = max(int(params.get("max_position_embeddings") or 0),
                  int(params.get("max_seq_len") or 0), 128000)
    if gdp.get("n_v_heads") != gdp.get("n_qk_heads"):
        raise NotImplementedError("GDP requires n_qk_heads == n_v_heads")
    decay = gdp.get("decay") or {}
    if decay.get("activation", "softplus") != "softplus":
        raise NotImplementedError("only softplus GDP decay is supported")
    mtp = params.get("mtp") or {}
    if mtp and int(mtp.get("n_layers", 1)) != 1:
        raise NotImplementedError("NemoChonk MTP currently supports one physical layer")
    if mtp and mtp.get("dspark"):
        raise NotImplementedError("NemoChonk DSpark draft heads are not supported")

    adapted = {
        "model_type": "nemochonk",
        "architectures": ["NemoChonkForCausalLM"],
        "torch_dtype": "bfloat16",
        "hidden_size": int(params["dim"]),
        "intermediate_size": int(params["hidden_dim"]),
        "num_hidden_layers": len(layer_types),
        "num_attention_heads": int(params["n_heads"]),
        "num_key_value_heads": int(params["n_kv_heads"]),
        "head_dim": int(params["head_dim"]),
        "rms_norm_eps": float(params["norm_eps"]),
        "vocab_size": int(params["vocab_size"]),
        "max_position_embeddings": max_pos,
        "tie_word_embeddings": bool(params.get("tied_embeddings", False)),
        "eos_token_id": 2,
        "hybrid_layer_pattern": pattern,
        "layer_types": layer_types,
        "ffn_layer_types": ffn_layer_types,
        # GDP
        "linear_attention_type": "gdp",
        "linear_num_key_heads": int(gdp["n_qk_heads"]),
        "linear_num_value_heads": int(gdp["n_v_heads"]),
        "linear_key_head_dim": int(gdp["qk_head_dim"]),
        "linear_value_head_dim": int(gdp["v_head_dim"]),
        "linear_conv_kernel_dim": int(gdp["conv_kernel_size"]),
        "linear_num_householder": int(gdp["num_householder"]),
        "linear_decay_lower_bound": decay.get("lower_bound"),
        # wide residual
        "num_residual_streams": int(wide["num_residuals"]),
        "wide_residual_max_forget": float(wide["retention"]["max_forget"]),
        "residual_in_fp32": bool(params.get("residual_in_fp32", False)),
        # FFN / MoE
        "hidden_act": "clamped_relu2",
        "activation_tanh_clamp_scale": float(
            params.get("squared_relu_tanh_clamp_scale", 16.0)),
        "n_routed_experts": int(moe["num_experts"]),
        "num_experts_per_tok": int(moe["num_experts_per_tok"]),
        "moe_intermediate_size": int(moe["expert_hidden_dim"]),
        "moe_latent_size": int(moe["expert_latent_dim"]),
        "n_shared_experts": int(moe.get("num_shared_experts", 1)),
        "routed_scaling_factor": float(moe.get("routed_scale", 1.0)),
        "router_bias_space": moe.get("router_bias_space", "score"),
        "use_load_balancing_bias": bool(moe.get("use_load_balancing_bias", True)),
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        # DSA / indexer
        "index_topk": int(dsa["topk"]) if dsa.get("topk") else None,
        "index_n_heads": int(dsa.get("n_heads", 4)),
        "index_head_dim": int(dsa.get("head_dim", 128)),
        "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
        "dsa_fp8_indexer": bool(dsa.get("fp8_indexer", True)),
        "dsa_fp8_kv_cache": bool(dsa.get("fp8_kv_cache", False)),
        "dsa_fp8_kv_cache_scale_floor": float(
            dsa.get("fp8_kv_cache_scale_floor") or 0.0),
        "dsa_fp8_indexer_k_amax_floor": float(
            dsa.get("fp8_indexer_k_amax_floor") or 0.0),
        "dsa_fp8_indexer_q_amax_floor": float(
            dsa.get("fp8_indexer_q_amax_floor") or 0.0),
        "index_topk_pattern": index_topk_pattern,
        "head_dtype": "float32" if params.get("unemb_logits_in_fp32") else None,
        # MTP draft head metadata. ``mtp_depth`` is the trained recursion depth
        # (default speculative token count); the checkpoint stores one physical
        # shortcut-MoE block reused for every step.
        "mtp_depth": int(mtp.get("depth", 0)) or None,
        "mtp_num_layers": int(mtp.get("n_layers", 0)) or None,
        "mtp_config": mtp or None,
        # Trunk quantization: only the linears that ship `qscale_weight` in the
        # checkpoint are MXFP8 (1x32 UE8M0); the rest stay BF16.
        "quantization_config": {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
            "use_ue8m0_for_qscales": True,
            "modules_to_not_convert": [],
        },
    }
    vision = params.get("vision_encoder")
    if vision:
        if vision.get("mm_projector_id", "patch_merge") != "patch_merge":
            raise NotImplementedError(
                f"unsupported NemoChonk projector: {vision.get('mm_projector_id')!r}")
        adapted["vision_config"] = {
            "model_type": "nemochonk_vision",
            "hidden_size": int(vision["hidden_size"]),
            "intermediate_size": int(vision["intermediate_size"]),
            "num_hidden_layers": int(vision["num_hidden_layers"]),
            "num_attention_heads": int(vision["num_attention_heads"]),
            "num_channels": int(vision.get("num_channels", 3)),
            "in_channels": int(vision.get("num_channels", 3)),
            "temporal_patch_size": 1,
            "image_size": int(vision.get("image_size", vision.get("max_image_size", 1540))),
            "max_image_size": int(vision.get("max_image_size", vision.get("image_size", 1540))),
            "patch_size": int(vision["patch_size"]),
            "spatial_merge_size": int(vision.get("spatial_merge_size", 1)),
            "rope_theta": float(vision.get("rope_theta", 10000.0)),
            "norm_eps": float(vision.get("norm_eps", 1e-5)),
            "image_token_id": int(vision.get("image_token_id", 10)),
            "image_break_token_id": int(vision.get("image_break_token_id", 12)),
            "image_end_token_id": int(vision.get("image_end_token_id", 13)),
            "mm_projector_id": vision.get("mm_projector_id", "patch_merge"),
            "add_pre_mm_projector_layer_norm": bool(
                vision.get("add_pre_mm_projector_layer_norm", False)),
            "adapter_bias": bool(vision.get("adapter_bias", False)),
            "projector_gelu_tanh_approximate": bool(
                vision.get("projector_gelu_tanh_approximate", False)),
            "hidden_act": "silu",
            "out_hidden_size": int(params["dim"]),
            "deepstack_visual_indexes": [],
        }
    return adapted


class NemoChonkTextConfig(KavorConfig):
    model_type = "nemochonk_text"


class NemoChonkVisionConfig(KavorConfig):
    model_type = "nemochonk_vision"

    @classmethod
    def from_json(cls, model_dir: str, config_dict: dict) -> "NemoChonkVisionConfig":
        config = super().from_json(model_dir, config_dict)
        config.head_dim = int(config.hidden_size) // int(config.num_attention_heads)
        config.num_heads = int(config.num_attention_heads)
        config.depth = int(config.num_hidden_layers)
        if getattr(config, "norm_eps", None) is None:
            config.norm_eps = 1e-5
        return config


@register_config("nemochonk")
class NemoChonkConfig(KavorConfig):
    model_type = "nemochonk"

    @classmethod
    def from_json(cls, model_dir: str, config_dict: dict) -> "NemoChonkConfig":
        raw = dict(config_dict)
        config_dict = dict(config_dict)
        vision_dict = config_dict.pop("vision_config", None)
        config = super().from_json(model_dir, config_dict)
        config._raw = raw
        config.vision_config = (
            NemoChonkVisionConfig.from_json(model_dir, vision_dict)
            if isinstance(vision_dict, dict) else None)
        if config.vision_config is not None:
            config.text_config = NemoChonkTextConfig.from_json(model_dir, config_dict)
        return config


def _fp8_quant_config(config, out_dim: int, in_dim: int,
                      sharded_out: bool = False, sharded_in: bool = False):
    """Return the MXFP8 config for linears that use MXFP8 weights.

    Only the checkpoint's `qscale_weight`-bearing linears (DSA attention,
    indexer wq_b, dense/shared experts) pass through this helper; GDP
    projections, the routed latent projections and the LM head stay BF16.
    """
    quant_config = getattr(config, "quant_config", None)
    if quant_config is None or not getattr(quant_config, "is_mxfp8", False):
        return None
    tp = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    out_local = out_dim // tp if sharded_out else out_dim
    in_local = in_dim // tp if sharded_in else in_dim
    if out_local == 0 or in_local == 0 or in_local % 32:
        return None
    return quant_config


# ---------------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """LayerNorm with bias, computed in fp32 and cast back to the input dtype."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_layer_norm(x, self.weight, self.bias, self.eps)


class GroupedRMSNormGated(nn.Module):
    """RMSNorm over ``group_size`` groups + silu gate (GDP output norm)."""

    def __init__(self, value_dim: int, group_size: int, eps: float,
                 activation: str = "silu"):
        super().__init__()
        self.value_dim = value_dim
        self.group_size = group_size
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(value_dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # vLLM RMSNormGated(norm_before_gate=False): gate first, then group RMSNorm:
        #   out = RMSNorm_group(x * silu(gate)) * weight
        return grouped_rmsnorm_gated(
            x, gate, self.weight, self.eps, self.group_size, self.activation)


class WideResidualReadout(nn.Module):
    """Mix the wide residual streams down to one hidden-size activation."""

    def __init__(self, num_streams: int):
        super().__init__()
        self.num_streams = num_streams
        self.read_logit = nn.Parameter(
            torch.empty(num_streams, dtype=torch.float32))

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        rs = streams.unflatten(-1, (self.num_streams, -1))
        factors = torch.sigmoid(self.read_logit.float()).to(rs.dtype)
        return torch.matmul(factors, rs)

    def read_normed(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return wide_read_norm(streams, self.read_logit, norm.weight,
                              norm.eps, self.num_streams)


class WideResidualConnection(WideResidualReadout):
    """Per-branch read/write ports into the wide residual streams."""

    def __init__(self, num_streams: int, max_forget: float):
        super().__init__(num_streams)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(
            torch.empty(num_streams, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.empty(num_streams, dtype=torch.float32))

    def write(self, streams: torch.Tensor, update: torch.Tensor,
              extra_update: torch.Tensor | None = None) -> torch.Tensor:
        return wide_write(streams, update, self.write_logit,
                          self.retention_logit, self.max_forget,
                          self.num_streams, extra_update=extra_update)


class Int8Linear(nn.Module):
    """BF16-activation linear with 128x128 blockwise INT8 weights."""

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        assert input_size % 128 == 0 and output_size % 128 == 0
        self.input_size = input_size
        self.output_size = output_size
        self.weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=torch.int8),
            requires_grad=False)
        self.weight_scale = nn.Parameter(
            torch.empty(output_size // 128, input_size // 128,
                        dtype=torch.float32),
            requires_grad=False)

    def load_from_bf16(self, loaded_weight: torch.Tensor) -> None:
        assert tuple(loaded_weight.shape) == (self.output_size, self.input_size)
        w = loaded_weight.to(self.weight.device)
        q, scale = quantize_weight_blocks_int8(w)
        self.weight.data.copy_(q)
        self.weight_scale.data.copy_(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_w8a16_linear(x, self.weight, self.weight_scale)


_GDP_REMOTE_SCRATCH: dict = {}


def _gdp_remote_scratch(device, hidden_size: int, local_input: int):
    key = (device.index, hidden_size, local_input)
    bufs = _GDP_REMOTE_SCRATCH.get(key)
    if bufs is None:
        bufs = (
            torch.empty((hidden_size, local_input), dtype=torch.int8, device=device),
            torch.empty((hidden_size // 128, local_input // 128),
                        dtype=torch.float32, device=device),
        )
        _GDP_REMOTE_SCRATCH[key] = bufs
    return bufs


class GDPOutputProjection(nn.Module):
    """Wide output projection with block-INT8 weights and prefill all-gather.

    Rank-local half lives on GPU as 128x128 blockwise INT8 (decode + prefill).
    The other rank's INT8 half is kept in pinned CPU memory and streamed
    through one reusable scratch tile during prefill all-gather, preserving
    KV-cache capacity.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.tp_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        self.tp_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.local_input = input_size // self.tp_size
        assert hidden_size % 128 == 0 and self.local_input % 128 == 0
        self.weight = nn.Parameter(
            torch.empty(hidden_size, self.local_input, dtype=torch.int8),
            requires_grad=False)
        self.weight_scale = nn.Parameter(
            torch.empty(hidden_size // 128, self.local_input // 128,
                        dtype=torch.float32),
            requires_grad=False)
        self._remote_cpu: list = []

    def load_weight(self, loaded_weight: torch.Tensor) -> None:
        assert tuple(loaded_weight.shape) == (self.hidden_size, self.input_size)
        self._remote_cpu = []
        dev = self.weight.device
        for h in range(self.tp_size):
            start = h * self.local_input
            src = loaded_weight.narrow(1, start, self.local_input).to(dev)
            q, s = quantize_weight_blocks_int8(src)
            if h == self.tp_rank:
                self.weight.data.copy_(q)
                self.weight_scale.data.copy_(s)
            else:
                pin = torch.cuda.is_available()
                cpu_q = torch.empty(q.shape, dtype=torch.int8, device="cpu",
                                    pin_memory=pin)
                cpu_s = torch.empty(s.shape, dtype=torch.float32, device="cpu",
                                    pin_memory=pin)
                cpu_q.copy_(q.cpu())
                cpu_s.copy_(s.cpu())
                self._remote_cpu.append((h, cpu_q, cpu_s))
            del src

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        x = x.reshape(T, self.local_input).contiguous()
        if self.tp_size == 1:
            return int8_w8a16_linear(x, self.weight, self.weight_scale)
        if get_context().is_prefill:
            gathered = torch.empty(
                (self.tp_size * T, self.local_input),
                dtype=x.dtype, device=x.device)
            _all_gather_into_tensor(gathered, x)
            per_rank = gathered.view(self.tp_size, T, self.local_input)
            total = int8_w8a16_linear(
                per_rank[self.tp_rank], self.weight, self.weight_scale).float()
            for h, cpu_q, cpu_s in self._remote_cpu:
                scratch_q, scratch_s = _gdp_remote_scratch(
                    x.device, self.hidden_size, self.local_input)
                scratch_q.copy_(cpu_q, non_blocking=True)
                scratch_s.copy_(cpu_s, non_blocking=True)
                y_h = int8_w8a16_linear(per_rank[h], scratch_q, scratch_s)
                total = total + y_h.float()
            return total.to(x.dtype)
        y = int8_w8a16_linear(x, self.weight, self.weight_scale)
        dist.all_reduce(y)
        return y


# ---------------------------------------------------------------------------
# GDP linear attention
# ---------------------------------------------------------------------------

class NemoChonkGDPAttention(nn.Module):
    """Gated DeltaProduct mixer with state-pool integration."""

    def __init__(self, config, quant_config=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        assert self.num_k_heads == self.num_v_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.num_householder = config.linear_num_householder
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.eps = config.rms_norm_eps
        self._skip_decode_padding = (
            getattr(config, "expert_offload", False)
            and getattr(config, "expert_offload_mode", None) == "direct")

        tp_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        tp_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        assert self.num_k_heads % tp_size == 0
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.local_heads = self.num_k_heads // tp_size
        n = self.num_householder

        self.q_dim_total = self.num_k_heads * self.head_k_dim
        self.k_dim_total = self.num_k_heads * n * self.head_k_dim
        self.v_dim_total = self.num_v_heads * n * self.head_v_dim
        self.output_dim_total = self.num_v_heads * self.head_v_dim
        self.q_dim = self.local_heads * self.head_k_dim
        self.k_dim = self.local_heads * n * self.head_k_dim
        self.v_dim = self.local_heads * n * self.head_v_dim
        self.output_dim = self.local_heads * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim

        # The GDP checkpoint projections have no qscale_weight: reference
        # keeps them in BF16.
        self.wq = ColumnParallelLinear(
            self.hidden_size, self.q_dim_total, bias=False, quant_config=None)
        self.wk = ColumnParallelLinear(
            self.hidden_size, self.k_dim_total, bias=False, quant_config=None)
        self.wv = ColumnParallelLinear(
            self.hidden_size, self.v_dim_total, bias=False, quant_config=None)
        self.w_gate = ColumnParallelLinear(
            self.hidden_size, self.output_dim_total, bias=False, quant_config=None)
        self.w_beta = ColumnParallelLinear(
            self.hidden_size, self.num_v_heads * n, bias=False, quant_config=None)
        self.w_decay = ColumnParallelLinear(
            self.hidden_size, self.num_v_heads, bias=False, quant_config=None)
        if getattr(config, "gguf_tensors", None):
            # Keep the dequantized BF16 projection for prefill; the GGUF loader
            # attaches a decode-only INT8 copy after loading.
            self.o_proj = RowParallelLinear(self.output_dim_total, self.hidden_size)
        else:
            self.o_proj = GDPOutputProjection(
                self.output_dim_total, self.hidden_size)

        # depthwise causal conv filter stacked [q, k, v] for this rank's heads
        self.conv_weight = nn.Parameter(
            torch.empty(self.conv_dim, self.conv_kernel_size))
        self.A_log = nn.Parameter(torch.empty(self.local_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.local_heads, dtype=torch.float32))
        self.o_norm = GroupedRMSNormGated(
            self.output_dim, self.head_v_dim, self.eps, activation="silu")

        self.state_shapes = (
            (self.conv_dim, self.conv_kernel_size - 1),
            (self.local_heads, self.head_k_dim, self.head_v_dim),
        )
        self.state_dtypes = (self.conv_weight.dtype, torch.float32)
        self.state_group = 0
        self.register_buffer("conv_pool", torch.empty(0), persistent=False)
        self.register_buffer("recurrent_pool", torch.empty(0), persistent=False)

    # ---------------- state helpers ----------------

    def _linear_slots(self):
        context = get_context()
        ids = context.linear_slot_ids
        if ids is None:
            return None
        return ids[:, self.state_group]

    def _split_projection(self, mixed: torch.Tensor):
        q, k, v, gate = mixed.split(
            [self.q_dim, self.k_dim, self.v_dim, self.output_dim], dim=-1)
        T = mixed.shape[0]
        qh = q.view(T, self.local_heads, self.head_k_dim)
        kh = k.view(T, self.local_heads, self.num_householder, self.head_k_dim)
        vh = v.view(T, self.local_heads, self.num_householder, self.head_v_dim)
        return qh, kh, vh, gate

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.gdp_input_capture is not None:
            # Verification replays only the accepted prefix after sampling;
            # the per-layer mixer input is causal, so keeping these tensors
            # lets the state repair skip the rest of the target network.
            context.gdp_input_capture.append(hidden_states)
        T = hidden_states.shape[0]
        store = context.gdp_capture_store
        verify_fast = (
            context.verify_tokens and store is not None
            and getattr(store, "mixed_width", 0) == self.conv_dim + self.output_dim)
        fused = getattr(self, "_fused_qkvg", None)
        verify_qkvg = False
        if fused is not None:
            if (isinstance(fused, tuple) and verify_fast
                    and T <= store.max_rows
                    and self._gdp_layer_index < store.num_layers):
                qkvg_buf = store.layer_qkvg(self._gdp_layer_index, T)
                qkvg = int8_w8a16_linear(
                    hidden_states, fused[0], fused[1], out=qkvg_buf)
                verify_qkvg = True
            elif isinstance(fused, tuple):
                qkvg = int8_w8a16_linear(hidden_states, fused[0], fused[1])
            else:
                qkvg = F.linear(hidden_states, fused)
            # q/k/v are the leading conv_dim columns (strided view, no cat copy)
            mixed = qkvg[:, :self.conv_dim]
            gate = qkvg[:, self.conv_dim:]
        else:
            q = self.wq(hidden_states)
            k = self.wk(hidden_states)
            v = self.wv(hidden_states)
            gate = self.w_gate(hidden_states)
            mixed = torch.cat((q, k, v), dim=-1)
        fused_bd = getattr(self, "_fused_bd", None)
        if fused_bd is not None:
            bw, bdim = fused_bd
            bd = small_m_bf16_linear(hidden_states, bw)
            beta_logits = bd[:, :bdim].view(
                T, self.local_heads, self.num_householder)
            decay_in = bd[:, bdim:]
        else:
            decay_in = self.w_decay(hidden_states)                   # [T, H]
            beta_logits = self.w_beta(hidden_states).view(
                T, self.local_heads, self.num_householder)           # [T, H, n]

        prefill_path = context.is_prefill or context.verify_tokens
        slots = self._linear_slots()
        active_rows = context.context_lens if self._skip_decode_padding else None
        if prefill_path:
            if verify_qkvg and slots is not None:
                cu_q = context.cu_seqlens_q
                cu_k = context.cu_seqlens_k
                max_len = int(context.max_seqlen_q)
                if max_len <= 0:
                    max_len = int((cu_q[1:] - cu_q[:-1]).max().item())
                conv_out = varlen_causal_conv1d_pool(
                    mixed, cu_q, cu_k, self.conv_pool, slots,
                    self.conv_weight, None, "silu", max_len=max_len,
                    round_before_act=False,
                    out=store.layer_qkv(self._gdp_layer_index, T))
            else:
                conv_out = self._prefill_conv(mixed, context, slots)
        else:
            conv_out = causal_conv1d_update_inplace(
                mixed, self.conv_pool, slots, self.conv_weight, None, "silu",
                round_before_act=False, active_rows=active_rows)

        q_part, k_part, v_part = conv_out.split(
            [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        qh = q_part.view(T, self.local_heads, self.head_k_dim)
        kh = k_part.view(T, self.local_heads, self.num_householder, self.head_k_dim)
        vh = v_part.view(T, self.local_heads, self.num_householder, self.head_v_dim)
        gate_c = gate
        scale = self.head_k_dim ** -0.5
        if prefill_path:
            max_q = int(context.max_seqlen_q)
            if (verify_qkvg and slots is not None and T <= 64
                    and 0 < max_q <= 16):
                g_cap = store.layer_g(self._gdp_layer_index, T)
                beta_cap = store.layer_beta(self._gdp_layer_index, T)
                gdp_verify_g_beta(
                    decay_in, beta_logits, self.A_log, self.dt_bias,
                    self.decay_lower_bound, g_cap, beta_cap)
                beta_view = beta_cap.view(
                    T, self.local_heads, self.num_householder)
                out = gdp_prefill_recurrent(
                    qh, kh, vh, g_cap, beta_view,
                    self.recurrent_pool, slots,
                    context.cu_seqlens_q, context.cu_seqlens_k, scale,
                    write_state=False, store_out=True)
            else:
                g = compute_log_decay(self.A_log, decay_in, self.dt_bias,
                                      self.decay_lower_bound)
                beta = torch.sigmoid(beta_logits.float())
                if store is not None:
                    store.capture(self._gdp_layer_index, mixed, conv_out, g, beta)
                out, final_state = self._prefill_core(
                    qh, kh, vh, g, beta, context, slots, scale)
        else:
            out = gdp_decode_fused(
                qh, kh, vh, decay_in, beta_logits,
                self.A_log, self.dt_bias, self.decay_lower_bound,
                self.recurrent_pool, slots, scale, active_rows=active_rows)
        out = out.reshape(T, self.output_dim)
        out = self.o_norm(out, gate_c)
        return self.o_proj(out)

    def _prefill_conv(self, mixed, context, slots):
        cu_q = context.cu_seqlens_q
        cu_k = context.cu_seqlens_k
        num_seqs = cu_q.numel() - 1
        state_len = self.conv_kernel_size - 1
        conv_states = mixed.new_zeros(num_seqs, self.conv_dim, state_len)
        if context.cu_seqlens_q_host is not None:
            has_prefix = context.has_prefix
        else:
            has_prefix = bool(
                ((cu_k[1:] - cu_k[:-1]) > (cu_q[1:] - cu_q[:-1])).any().item())
        if has_prefix and slots is not None:
            prefix = (cu_k[1:] - cu_k[:-1]) > (cu_q[1:] - cu_q[:-1])
            gathered = self.conv_pool[slots]
            conv_states = torch.where(prefix[:, None, None], gathered, conv_states)
        max_len = int(context.max_seqlen_q)
        if max_len <= 0:
            max_len = int((cu_q[1:] - cu_q[:-1]).max().item())
        conv_out = varlen_causal_conv1d(
            mixed, cu_q, conv_states, self.conv_weight, None, "silu",
            max_len=max_len, round_before_act=False)
        if slots is not None and not context.defer_linear_state:
            varlen_conv_state_update(mixed, cu_q, conv_states, slots, self.conv_pool)
        return conv_out

    def _prefill_core(self, qh, kh, vh, g, beta, context, slots, scale):
        cu_q = context.cu_seqlens_q
        cu_k = context.cu_seqlens_k
        num_seqs = cu_q.numel() - 1
        # FLA's chunk kernel has a sizeable fixed cost for the tiny suffixes
        # used by speculative verification (and tiny prompts); the recurrent
        # row kernel is much faster there and supports deferring the state write.
        max_q = int(context.max_seqlen_q)
        if max_q <= 0 and qh.shape[0] <= 64:
            max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
        if slots is not None and qh.shape[0] <= 64 and max_q <= 16:
            out = gdp_prefill_recurrent(
                qh, kh, vh, g, beta, self.recurrent_pool, slots,
                cu_q, cu_k, scale,
                write_state=not context.defer_linear_state,
                store_out=True)
            return out, None
        has_prefix = (
            context.has_prefix if context.cu_seqlens_q_host is not None else
            bool(((cu_k[1:] - cu_k[:-1]) > (cu_q[1:] - cu_q[:-1])).any().item()))
        initial_state = None
        if has_prefix and slots is not None:
            prefix = (cu_k[1:] - cu_k[:-1]) > (cu_q[1:] - cu_q[:-1])
            initial_state = torch.where(
                prefix[:, None, None, None],
                self.recurrent_pool[slots].float(),
                torch.zeros(
                    num_seqs, self.local_heads, self.head_k_dim, self.head_v_dim,
                    dtype=torch.float32, device=qh.device))
        cu_cpu = None
        if context.cu_seqlens_q_host is not None:
            cu_cpu = context.gdp_cu_seqlens_cpu
            if cu_cpu is None:
                cu_cpu = torch.tensor(context.cu_seqlens_q_host, dtype=torch.long)
                context.gdp_cu_seqlens_cpu = cu_cpu
        chunk_indices = context.gdp_chunk_indices
        chunk_indices_dp = context.gdp_chunk_indices_dp
        if (chunk_indices is None and context.gdn_chunk_indices is not None
                and context.cu_seqlens_q_host is not None):
            chunk_indices = context.gdn_chunk_indices
            cu_host = context.cu_seqlens_q_host
            nn = self.num_householder
            pairs = []
            for si in range(len(cu_host) - 1):
                length = (cu_host[si + 1] - cu_host[si]) * nn
                pairs.extend((si, t) for t in range((length + 63) // 64))
            if pairs:
                chunk_indices_dp = torch.tensor(
                    pairs, dtype=torch.long, pin_memory=True).to(
                        qh.device, non_blocking=True)
            else:
                chunk_indices_dp = torch.empty(
                    (0, 2), dtype=torch.long, device=qh.device)
            context.gdp_chunk_indices = chunk_indices
            context.gdp_chunk_indices_dp = chunk_indices_dp
        out, final_state = gdp_prefill(
            qh, kh, vh, g, beta, initial_state, cu_q, scale,
            self.num_householder, cu_seqlens_cpu=cu_cpu,
            chunk_indices=chunk_indices, chunk_indices_dp=chunk_indices_dp)
        if slots is not None and not context.defer_linear_state:
            self.recurrent_pool[slots] = final_state.to(torch.float32)
        return out, final_state

    def repair_state(self, hidden_states: torch.Tensor) -> None:
        """Replay the accepted verification prefix into the linear state pool.

        The verify forward ran with ``defer_linear_state`` so the pool still
        holds the state before this step. This recomputes only the projections
        needed by the state recurrence (skipping the output gate, output norm
        and o_proj) and writes the accepted final state back.
        """
        context = get_context()
        T = hidden_states.shape[0]
        fused = getattr(self, "_fused_qkvg", None)
        if fused is not None:
            if isinstance(fused, tuple):
                # k/v conv-state update still needs q channels, but the output
                # gate lives after conv_dim and is not part of the state.
                w = fused[0][:self.conv_dim]
                s = fused[1][:self.conv_dim // 128]
                mixed = int8_w8a16_linear(hidden_states, w, s)
            else:
                mixed = F.linear(hidden_states, fused[:self.conv_dim])
        else:
            mixed = torch.cat(
                (self.wq(hidden_states), self.wk(hidden_states),
                 self.wv(hidden_states)), dim=-1)
        fused_bd = getattr(self, "_fused_bd", None)
        if fused_bd is not None:
            bw, bdim = fused_bd
            bd = small_m_bf16_linear(hidden_states, bw)
            beta_logits = bd[:, :bdim].view(
                T, self.local_heads, self.num_householder)
            decay_in = bd[:, bdim:]
        else:
            decay_in = self.w_decay(hidden_states)
            beta_logits = self.w_beta(hidden_states).view(
                T, self.local_heads, self.num_householder)
        slots = self._linear_slots()
        conv_out = self._prefill_conv(mixed, context, slots)
        q_part, k_part, v_part = conv_out.split(
            [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        qh = q_part.view(T, self.local_heads, self.head_k_dim)
        kh = k_part.view(T, self.local_heads, self.num_householder, self.head_k_dim)
        vh = v_part.view(T, self.local_heads, self.num_householder, self.head_v_dim)
        g = compute_log_decay(
            self.A_log, decay_in, self.dt_bias, self.decay_lower_bound)
        beta = torch.sigmoid(beta_logits.float())
        self._prefill_core(
            qh, kh, vh, g, beta, context, slots,
            self.head_k_dim ** -0.5)


# ---------------------------------------------------------------------------
# DSA sparse attention + indexer
# ---------------------------------------------------------------------------

# Prefill indexer streaming tile sizes.  The score tile is
# [query_chunk, key_tile] fp32 (~8 MiB at the defaults) instead of
# [query_chunk * n_heads, full_context] fp32; top-k is merged exactly across
# key tiles, so selection semantics match the previous dense computation.
_INDEXER_PREFILL_Q_CHUNK = 256
_INDEXER_PREFILL_KEY_TILE = 8192
# Above this context length, streamed tile top-k merging does more selection
# work (one top-k per tile plus a merge top-k per tile) than scoring the whole
# accumulated context for a small query chunk and running one top-k over it.
# The full score matrix is capped by this byte budget (Q is rounded down to
# 16-row steps between 16 and 64); selection semantics are identical.
_INDEXER_PREFILL_FULL_SCORE_THRESHOLD = _INDEXER_PREFILL_KEY_TILE
_INDEXER_PREFILL_FULL_SCORE_BUDGET = 40 * 1024 * 1024


def _prefill_token_meta(context, num_tokens: int, device):
    """Positions / request ids for prefill tokens, deriving them for warmup."""
    token_positions = context.prefill_token_pos
    token_reqs = context.prefill_token_req
    if token_positions is None:
        cu_q = context.cu_seqlens_q
        cu_k = context.cu_seqlens_k
        lengths = (cu_q[1:] - cu_q[:-1]).long()
        starts = (cu_k[1:] - cu_k[:-1]).long() - lengths
        row_starts = cu_q[:-1].long()
        token_positions = (
            torch.repeat_interleave(starts, lengths)
            + torch.arange(num_tokens, device=device)
            - torch.repeat_interleave(row_starts, lengths))
        token_reqs = torch.repeat_interleave(
            torch.arange(lengths.numel(), device=device, dtype=torch.long),
            lengths)
    if token_reqs is None:
        token_reqs = torch.arange(num_tokens, device=device, dtype=torch.long)
    else:
        token_reqs = token_reqs.long()
    return token_positions.long(), token_reqs


class NemoChonkIndexer(nn.Module):
    """Lightning indexer: scores keys and selects top-k token positions."""

    def __init__(self, config, quant_config=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk
        eps = config.indexer_norm_eps
        self.q_input_norm = LayerNorm(self.hidden_size, eps=eps)
        self.wq_b = ReplicatedLinear(
            self.hidden_size, self.n_heads * self.head_dim, bias=False,
            quant_config=quant_config)
        self.wk = ReplicatedLinear(
            self.hidden_size, self.head_dim, bias=False, quant_config=None)
        self.weights_proj = ReplicatedLinear(
            self.hidden_size, self.n_heads, bias=False, quant_config=None)
        self.k_norm = LayerNorm(self.head_dim, eps=eps)
        self.weights_scale = self.head_dim ** -0.5 * self.n_heads ** -0.5
        self.fp8_cache = bool(getattr(config, "dsa_fp8_indexer", False))
        self.k_amax_floor = float(
            getattr(config, "dsa_fp8_indexer_k_amax_floor", 0.0))
        self.q_amax_floor = float(
            getattr(config, "dsa_fp8_indexer_q_amax_floor", 0.0))
        self.block_size = 0
        self.num_rows = 0
        self.register_buffer("k_cache", torch.empty(0), persistent=False)
        self.register_buffer("k_scale", torch.empty(0), persistent=False)

    # CachePool extra-cache protocol
    def extra_cache_bytes(self, block_size: int) -> int:
        if self.fp8_cache:
            # E4M3 keys + one fp32 scale per token.
            return block_size * self.head_dim + block_size * 4
        return block_size * self.head_dim * 2

    def extra_cache_block_views(self, layout):
        """Per-block views used by KV cache offload."""
        views = [self.k_cache.reshape(layout.num_blocks, -1)]
        if self.fp8_cache:
            views.append(self.k_scale.reshape(layout.num_blocks, -1))
        return views

    def bind_extra_cache(self, layout):
        self.block_size = layout.block_size
        self.num_rows = layout.num_blocks * layout.block_size
        if self.fp8_cache:
            self.k_cache = torch.zeros(
                self.num_rows, self.head_dim, dtype=torch.float8_e4m3fn)
            self.k_scale = torch.ones(self.num_rows, dtype=torch.float32)
        else:
            self.k_cache = torch.empty(
                self.num_rows, self.head_dim, dtype=torch.bfloat16)
            self.k_scale = torch.empty(0)

    def release_extra_cache(self):
        self.k_cache = torch.empty(0)
        self.k_scale = torch.empty(0)
        self.block_size = 0
        self.num_rows = 0

    @property
    def cache_ready(self) -> bool:
        return self.num_rows > 0 and self.k_cache.numel() > 0

    def forward(self, hidden_normed, block_table, token_positions,
                token_reqs, slot_mapping, context_lens, is_prefill,
                k_proj=None, group_size: int = 1):
        """Returns selected token info or ``None`` for the dense path."""
        if not self.cache_ready or block_table is None or hidden_normed.shape[0] == 0:
            return None
        if not is_prefill:
            return self._forward_decode(
                hidden_normed, block_table, slot_mapping, context_lens,
                k_proj=k_proj, group_size=group_size)
        return self._forward_prefill(
            hidden_normed, block_table, token_positions, token_reqs,
            slot_mapping, k_proj=k_proj)

    def _write_k_cache(self, k, slot_mapping) -> None:
        if slot_mapping is None or slot_mapping.numel() != k.shape[0]:
            return
        indexer_write_k_cache(
            k, self.k_cache, slot_mapping,
            scale=self.k_scale if self.fp8_cache else None,
            scale_floor=self.k_amax_floor)

    def _forward_decode(self, hidden_normed, block_table, slot_mapping,
                        context_lens, k_proj=None, group_size: int = 1):
        T = hidden_normed.shape[0]
        k = self.k_norm(k_proj if k_proj is not None else self.wk(hidden_normed))
        self._write_k_cache(k, slot_mapping)
        max_keys = block_table.shape[1] * self.block_size
        if max_keys <= self.topk:
            return None
        q_in = self.q_input_norm(hidden_normed)
        q = self.wq_b(q_in).view(T, self.n_heads, self.head_dim)
        if self.fp8_cache:
            q = quantize_indexer_q_ue8m0(q, self.q_amax_floor)
        w = self.weights_proj(hidden_normed).float() * self.weights_scale
        scores = indexer_decode_scores(
            q, w, self.k_cache, block_table, context_lens,
            self.block_size * self.head_dim, self.head_dim, self.block_size,
            k_scale=self.k_scale if self.fp8_cache else None,
            group_size=group_size)
        return torch.topk(scores, k=self.topk, dim=-1,
                          sorted=False).indices.to(torch.int32)

    def _prefill_q_chunk_size(self, max_p: int) -> int:
        """Query chunk for the full-context score path under the memory budget."""
        key_len = max_p + 1
        q = _INDEXER_PREFILL_FULL_SCORE_BUDGET // (4 * key_len)
        q = (q // 16) * 16
        return max(16, min(64, q))

    def _prefill_topk_indices(self, q_chunk, w_chunk, p_rows, blocks, max_p,
                              block_size, k_cache, k_scale):
        """Selected logical key positions [Q, <=topk] for one query chunk."""
        key_len = max_p + 1
        if key_len > _INDEXER_PREFILL_FULL_SCORE_THRESHOLD:
            scores = indexer_prefill_scores(
                q_chunk, w_chunk, k_cache, k_scale, blocks, p_rows,
                0, key_len, block_size)
            k_take = min(self.topk, key_len)
            return torch.topk(
                scores, k=k_take, dim=-1, largest=True, sorted=False).indices
        run_val = None
        run_idx = None
        for key_start in range(0, key_len, _INDEXER_PREFILL_KEY_TILE):
            tile_len = min(_INDEXER_PREFILL_KEY_TILE, key_len - key_start)
            scores = indexer_prefill_scores(
                q_chunk, w_chunk, k_cache, k_scale, blocks, p_rows,
                key_start, tile_len, block_size)
            k_take = min(self.topk, tile_len)
            tile_val, tile_idx = torch.topk(
                scores, k=k_take, dim=-1, largest=True, sorted=False)
            tile_idx = tile_idx + key_start
            if run_val is None:
                run_val, run_idx = tile_val, tile_idx
            else:
                all_val = torch.cat((run_val, tile_val), dim=1)
                all_idx = torch.cat((run_idx, tile_idx), dim=1)
                keep = min(self.topk, all_val.shape[1])
                run_val, sel = torch.topk(
                    all_val, k=keep, dim=-1, largest=True, sorted=False)
                run_idx = all_idx.gather(1, sel)
        return run_idx

    def _forward_prefill(self, hidden_normed, block_table, token_positions,
                         token_reqs, slot_mapping, k_proj=None):
        T = hidden_normed.shape[0]
        device = hidden_normed.device
        if token_positions is None:
            token_positions, token_reqs = _prefill_token_meta(
                get_context(), T, device)
        elif token_reqs is None:
            token_reqs = torch.arange(T, device=device, dtype=torch.long)
        else:
            token_reqs = token_reqs.long()
        token_positions = token_positions.long()

        k = self.k_norm(k_proj if k_proj is not None else self.wk(hidden_normed))
        self._write_k_cache(k, slot_mapping)

        context = get_context()
        pos_host = context.prefill_token_pos_host
        req_host = context.prefill_token_req_host
        use_host = (T > 0 and pos_host is not None and req_host is not None
                    and len(pos_host) == T and len(req_host) == T)
        if use_host:
            max_visible = max(pos_host) + 1
        else:
            visible = token_positions + 1
            max_visible = int(visible.max().item()) if T > 0 else 0
        if max_visible <= self.topk:
            return None

        q_in = self.q_input_norm(hidden_normed)
        q = self.wq_b(q_in).view(T, self.n_heads, self.head_dim)
        if self.fp8_cache:
            q = quantize_indexer_q_ue8m0(q, self.q_amax_floor)
        w = self.weights_proj(hidden_normed).float() * self.weights_scale
        selected = torch.full(
            (T, self.topk), -1, dtype=torch.int32, device=device)
        counts = torch.zeros(T, dtype=torch.int32, device=device)
        block_size = self.block_size
        k_cache = self.k_cache
        k_scale = self.k_scale if self.fp8_cache else None
        if use_host:
            # Queries whose visible prefix already fits in the indexer budget
            # select every visible position; skip scoring/top-k for them and
            # use the host metadata to avoid per-chunk GPU->CPU syncs.
            start_idx = 0
            while start_idx < T:
                r = req_host[start_idx]
                end_idx = start_idx + 1
                while end_idx < T and req_host[end_idx] == r:
                    end_idx += 1
                cheap_end = start_idx
                while cheap_end < end_idx and pos_host[cheap_end] < self.topk:
                    cheap_end += 1
                if cheap_end > start_idx:
                    vis = token_positions[start_idx:cheap_end] + 1
                    pos = torch.arange(
                        self.topk, device=device, dtype=torch.int32)
                    selected[start_idx:cheap_end] = torch.where(
                        pos[None, :] < vis.to(torch.int32)[:, None],
                        pos[None, :], -1)
                    counts[start_idx:cheap_end] = vis.to(torch.int32)
                if cheap_end < end_idx:
                    max_p_seq = int(pos_host[end_idx - 1])
                    num_blocks = (max_p_seq + 1 + block_size - 1) // block_size
                    blocks = block_table[r, :num_blocks].to(torch.long).contiguous()
                    exp_start = cheap_end
                    if max_p_seq + 1 > _INDEXER_PREFILL_FULL_SCORE_THRESHOLD:
                        q_chunk_size = self._prefill_q_chunk_size(max_p_seq)
                    else:
                        q_chunk_size = _INDEXER_PREFILL_Q_CHUNK
                    for off in range(0, end_idx - exp_start, q_chunk_size):
                        lo = exp_start + off
                        hi = min(lo + q_chunk_size, end_idx)
                        p_rows = token_positions[lo:hi]
                        max_p = int(pos_host[hi - 1])
                        q_chunk = q[lo:hi].contiguous()
                        w_chunk = w[lo:hi].contiguous()
                        run_idx = self._prefill_topk_indices(
                            q_chunk, w_chunk, p_rows, blocks, max_p,
                            block_size, k_cache, k_scale)
                        finalize_prefill_selection(
                            run_idx, p_rows, blocks, selected[lo:hi],
                            counts[lo:hi], block_size)
                start_idx = end_idx
            return selected, counts
        num_seqs = int(token_reqs.max().item()) + 1 if T > 0 else 0
        for r in range(num_seqs):
            rows = torch.nonzero(token_reqs == r, as_tuple=False).squeeze(1)
            if rows.numel() == 0:
                continue
            p_all = token_positions[rows]
            max_p_seq = int(p_all.max().item())
            num_blocks = (max_p_seq + 1 + block_size - 1) // block_size
            blocks = block_table[r, :num_blocks].to(torch.long).contiguous()
            if max_p_seq + 1 > _INDEXER_PREFILL_FULL_SCORE_THRESHOLD:
                q_chunk_size = self._prefill_q_chunk_size(max_p_seq)
            else:
                q_chunk_size = _INDEXER_PREFILL_Q_CHUNK
            for start in range(0, rows.numel(), q_chunk_size):
                r_idx = rows[start:start + q_chunk_size]
                Q = r_idx.numel()
                p_rows = token_positions[r_idx]
                max_p = int(p_rows.max().item())
                q_chunk = q[r_idx].contiguous()
                w_chunk = w[r_idx].contiguous()
                run_idx = self._prefill_topk_indices(
                    q_chunk, w_chunk, p_rows, blocks, max_p,
                    block_size, k_cache, k_scale)
                # Keep the same selected layout as the dense path: valid
                # logical positions first, then -1 padding, with the exact
                # count of visible picked keys.
                vis = p_rows + 1
                pos_safe = run_idx.clamp_min(0)
                blk_idx = pos_safe // block_size
                if blocks.numel() > 0:
                    blk_ok = blk_idx < blocks.numel()
                    phys = blocks[blk_idx.clamp_max(blocks.numel() - 1)]
                    picked = (run_idx >= 0) & (pos_safe < vis[:, None]) & blk_ok & (phys >= 0)
                else:
                    picked = torch.zeros_like(run_idx, dtype=torch.bool)
                counts[r_idx] = picked.sum(dim=1).to(torch.int32)
                order = torch.argsort(
                    (~picked).to(torch.int8), dim=-1, stable=True)
                run_idx = run_idx.gather(1, order)
                picked = picked.gather(1, order)
                out = torch.where(
                    picked, run_idx.to(torch.int32),
                    torch.full_like(run_idx, -1, dtype=torch.int32))
                if out.shape[1] < self.topk:
                    pad = torch.full(
                        (Q, self.topk - out.shape[1]), -1,
                        dtype=torch.int32, device=device)
                    out = torch.cat((out, pad), dim=-1)
                selected[r_idx] = out
        return selected, counts


class NemoChonkDSAAttention(nn.Module):
    """Sparse MQA attention (NoPE) with lightning indexer and paged KV cache."""

    def __init__(self, config, quant_config=None):
        super().__init__()
        tp_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        tp_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads == 1, "DSA attention uses one KV head"
        self.num_kv_heads = 1
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        def qc(out_dim, in_dim, sharded_out=False, sharded_in=False):
            return _fp8_quant_config(config, out_dim, in_dim,
                                     sharded_out, sharded_in)

        self.wq = ColumnParallelLinear(
            config.hidden_size, self.total_num_heads * self.head_dim, bias=False,
            quant_config=qc(self.total_num_heads * self.head_dim, config.hidden_size,
                            True, False))
        # one KV head: replicated across TP ranks (kv_heads < tp_size)
        self.wk = ReplicatedLinear(
            config.hidden_size, self.head_dim, bias=False,
            quant_config=qc(self.head_dim, config.hidden_size))
        self.wv = ReplicatedLinear(
            config.hidden_size, self.head_dim, bias=False,
            quant_config=qc(self.head_dim, config.hidden_size))
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim, config.hidden_size, bias=False,
            quant_config=qc(config.hidden_size, self.total_num_heads * self.head_dim,
                            False, True))
        self.indexer = NemoChonkIndexer(
            config, quant_config=qc(config.index_n_heads * config.index_head_dim,
                                    config.hidden_size))
        self.fp8_kv = bool(getattr(config, "dsa_fp8_kv_cache", False))
        # Reference fp8_ds_mla layout: one power-of-two scale per 128 values
        # of K and V (2 groups for head_dim 256).
        assert self.head_dim % 128 == 0, self.head_dim
        self.num_kv_groups = self.head_dim // 128
        self.kv_scale_floor = float(
            getattr(config, "dsa_fp8_kv_cache_scale_floor", 0.0))
        # CachePool binds k_cache/v_cache to this module's single KV slot
        self.num_kv_slots = 1
        self.k_cache = [torch.tensor([]) for _ in range(self.num_kv_slots)]
        self.v_cache = [torch.tensor([]) for _ in range(self.num_kv_slots)]
        self.register_buffer("k_scale", torch.empty(0), persistent=False)
        self.register_buffer("v_scale", torch.empty(0), persistent=False)

    # CachePool extra-cache protocol: FP8 KV per-128 power-of-two scales
    def extra_cache_bytes(self, block_size: int) -> int:
        if not self.fp8_kv:
            return 0
        return block_size * 2 * self.num_kv_groups * 4

    def extra_cache_block_views(self, layout):
        """Per-block views used by KV cache offload."""
        if not self.fp8_kv:
            return []
        return [
            self.k_scale.reshape(layout.num_blocks, -1),
            self.v_scale.reshape(layout.num_blocks, -1),
        ]

    def bind_extra_cache(self, layout):
        if not self.fp8_kv:
            return
        num_rows = layout.num_blocks * layout.block_size
        self.k_scale = torch.ones(
            num_rows, self.num_kv_groups, dtype=torch.float32)
        self.v_scale = torch.ones(
            num_rows, self.num_kv_groups, dtype=torch.float32)

    def release_extra_cache(self):
        self.k_scale = torch.empty(0)
        self.v_scale = torch.empty(0)

    def _dense_fp8_attention(self, q, k_cache, v_cache, context):
        """Short-context (< topk) attention over an FP8 paged cache.

        FlashAttention cannot consume the E4M3 cache directly, so this path
        builds all-visible row offsets and reuses the scale-aware sparse MQA
        kernel (graph-safe: shapes derive only from the block table).
        """
        block_size = k_cache.shape[1]
        stride_block = k_cache.stride(0)
        stride_token = k_cache.stride(1)
        scale_kwargs = {"k_scale": self.k_scale, "v_scale": self.v_scale}
        T = q.shape[0]
        if T == 0:
            return q
        if context.is_prefill:
            token_positions, token_reqs = _prefill_token_meta(
                context, T, q.device)
            out = torch.empty_like(q)
            chunk = 1024
            cached = context.dense_prefill_chunks
            if (cached is None or cached[0] != T
                    or cached[1] != stride_block
                    or cached[2] != context.block_tables.shape[1]):
                chunks = []
                for start in range(0, T, chunk):
                    end = min(start + chunk, T)
                    p_chunk = token_positions[start:end]
                    req_chunk = token_reqs[start:end]
                    cols = int((p_chunk + 1).max().item())
                    if cols == 0:
                        chunks.append((start, end, None, None, 0))
                        continue
                    row_offsets, counts = dense_prefill_row_offsets(
                        context.block_tables, req_chunk, p_chunk, cols,
                        block_size, stride_block, stride_token)
                    chunks.append((start, end, row_offsets, counts, cols))
                cached = (T, stride_block, context.block_tables.shape[1], chunks)
                context.dense_prefill_chunks = cached
            for start, end, row_offsets, counts, cols in cached[3]:
                if cols == 0:
                    out[start:end].zero_()
                    continue
                out[start:end] = sparse_mqa_attention(
                    q[start:end], k_cache, v_cache, row_offsets, counts,
                    self.scaling, **scale_kwargs)
            return out
        max_keys = context.block_tables.shape[1] * block_size
        if max_keys == 0:
            return torch.zeros_like(q)
        # Same block table across all DSA layers in this step: compute the
        # paged row offsets once and reuse (captured once per CUDA graph).
        row_offsets = context.dense_row_offsets
        if (row_offsets is None or row_offsets.shape[0] != T
                or row_offsets.shape[1] != max_keys):
            row_offsets = dense_cache_row_offsets(
                context.block_tables, context.context_lens,
                block_size, stride_block, stride_token)
            context.dense_row_offsets = row_offsets
        return sparse_mqa_attention(
            q, k_cache, v_cache, row_offsets, None, self.scaling,
            fixed_topk=True, **scale_kwargs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        T = hidden_states.shape[0]
        fused = getattr(self, "_fused_qkv", None)
        idx_k = None
        if fused is not None:
            fw, fs, splits = fused
            qkv = mxfp8_w8a16_linear(hidden_states, fw, fs, None)
            q_size, kv_size = splits[0], splits[1]
            q = qkv[:, :q_size].view(T, self.num_heads, self.head_dim)
            k = qkv[:, q_size:q_size + kv_size].view(T, 1, self.head_dim)
            v = qkv[:, q_size + kv_size:q_size + 2 * kv_size].view(
                T, 1, self.head_dim)
        else:
            q = self.wq(hidden_states).view(T, self.num_heads, self.head_dim)
            k = self.wk(hidden_states).view(T, 1, self.head_dim)
            v = self.wv(hidden_states).view(T, 1, self.head_dim)

        context = get_context()
        k_cache = self.k_cache[0]
        v_cache = self.v_cache[0]
        cache_ready = (
            k_cache.numel() > 0 and v_cache.numel() > 0
            and context.block_tables is not None
            and context.slot_mapping is not None
            and context.slot_mapping.numel() == T)
        if cache_ready:
            if self.fp8_kv:
                store_kvcache_fp8(
                    k, v, k_cache, v_cache, context.slot_mapping,
                    self.k_scale, self.v_scale,
                    scale_floor=self.kv_scale_floor)
            else:
                store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        # indexer input is the RMSNorm'd mixer input (hidden_states itself)
        selection = None
        if cache_ready:
            if context.is_prefill:
                selection = self.indexer(
                    hidden_states, context.block_tables,
                    context.prefill_token_pos, context.prefill_token_req,
                    context.slot_mapping, context.context_lens, True,
                    k_proj=idx_k)
            else:
                selection = self.indexer(
                    hidden_states, context.block_tables, None, None,
                    context.slot_mapping, context.context_lens, False,
                    k_proj=idx_k,
                    group_size=getattr(context, "decode_group_size", 1))

        if selection is not None:
            block_size = k_cache.shape[1]
            stride_block = k_cache.stride(0)
            stride_token = k_cache.stride(1)
            scale_kwargs = (
                {"k_scale": self.k_scale, "v_scale": self.v_scale}
                if self.fp8_kv else {})
            if context.is_prefill:
                selected_pos, counts = selection
                token_reqs = context.prefill_token_req
                if token_reqs is None:
                    cu_q = context.cu_seqlens_q
                    lengths = (cu_q[1:] - cu_q[:-1]).long()
                    token_reqs = torch.repeat_interleave(
                        torch.arange(lengths.numel(), device=q.device, dtype=torch.long),
                        lengths)
                req_long = token_reqs.long()
                bt_rows = context.block_tables.index_select(0, req_long)
                pos_safe = selected_pos.clamp_min(0).long()
                max_blocks = bt_rows.shape[1]
                blk_idx = (pos_safe // block_size).clamp_max(max_blocks - 1)
                blocks = torch.gather(bt_rows.long(), 1, blk_idx)
                valid = (selected_pos >= 0) & (blocks >= 0)
                row_offsets = blocks * stride_block + (pos_safe % block_size) * stride_token
                row_offsets = torch.where(
                    valid, row_offsets,
                    torch.full_like(row_offsets, -1)).to(torch.int32)
                attn_out = sparse_mqa_attention(
                    q, k_cache, v_cache, row_offsets, counts, self.scaling,
                    **scale_kwargs)
            else:
                # decode: logical key positions (topk) -> cache row offsets,
                # fixed topk loop -> CUDA-graph friendly
                row_offsets = topk_to_cache_offsets(
                    selection, context.block_tables, context.context_lens,
                    block_size, stride_block, stride_token)
                attn_out = sparse_mqa_attention(
                    q, k_cache, v_cache, row_offsets, None, self.scaling,
                    fixed_topk=True, **scale_kwargs)
        else:
            if self.fp8_kv and cache_ready:
                attn_out = self._dense_fp8_attention(
                    q, k_cache, v_cache, context)
            elif context.is_prefill:
                if cache_ready and context.block_tables is not None:
                    attn_out = flash_attn_varlen_func(
                        q, k_cache, v_cache,
                        cu_seqlens_q=context.cu_seqlens_q,
                        cu_seqlens_k=context.cu_seqlens_k,
                        max_seqlen_q=context.max_seqlen_q,
                        max_seqlen_k=context.max_seqlen_k,
                        softmax_scale=self.scaling, causal=True,
                        block_table=context.block_tables)
                else:
                    attn_out = flash_attn_varlen_func(
                        q, k, v,
                        cu_seqlens_q=context.cu_seqlens_q,
                        cu_seqlens_k=context.cu_seqlens_k,
                        max_seqlen_q=context.max_seqlen_q,
                        max_seqlen_k=context.max_seqlen_k,
                        softmax_scale=self.scaling, causal=True)
            else:
                attn_out = flash_attn_with_kvcache(
                    q.unsqueeze(1), k_cache, v_cache,
                    cache_seqlens=context.context_lens,
                    block_table=context.block_tables,
                    softmax_scale=self.scaling, causal=True)
                if attn_out.dim() == 4:
                    attn_out = attn_out.squeeze(1)
        attn_out = attn_out.reshape(T, self.q_size)
        return self.o_proj(attn_out)

    def store_kv_only(self, hidden_states: torch.Tensor) -> None:
        """Write KV/indexer cache rows without computing attention outputs.

        Used for prompt rows whose MTP hidden state is discarded after fill:
        only the paged K/V and lightning-indexer key entries are observable.
        """
        T = hidden_states.shape[0]
        if T == 0:
            return
        fused_kv = getattr(self, "_fused_kv", None)
        if fused_kv is not None:
            fw, fs = fused_kv
            kv = mxfp8_w8a16_linear(hidden_states, fw, fs, None)
            k = kv[:, :self.kv_size].view(T, 1, self.head_dim)
            v = kv[:, self.kv_size:2 * self.kv_size].view(
                T, 1, self.head_dim)
        else:
            fused = getattr(self, "_fused_qkv", None)
            if fused is not None:
                fw, fs, splits = fused
                qkv = mxfp8_w8a16_linear(hidden_states, fw, fs, None)
                q_size, kv_size = splits[0], splits[1]
                k = qkv[:, q_size:q_size + kv_size].view(
                    T, 1, self.head_dim)
                v = qkv[:, q_size + kv_size:q_size + 2 * kv_size].view(
                    T, 1, self.head_dim)
            else:
                k = self.wk(hidden_states).view(T, 1, self.head_dim)
                v = self.wv(hidden_states).view(T, 1, self.head_dim)
        context = get_context()
        k_cache = self.k_cache[0]
        v_cache = self.v_cache[0]
        cache_ready = (
            k_cache.numel() > 0 and v_cache.numel() > 0
            and context.block_tables is not None
            and context.slot_mapping is not None
            and context.slot_mapping.numel() == T)
        if not cache_ready:
            return
        if self.fp8_kv:
            store_kvcache_fp8(
                k, v, k_cache, v_cache, context.slot_mapping,
                self.k_scale, self.v_scale,
                scale_floor=self.kv_scale_floor)
        else:
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if self.indexer.cache_ready:
            idx_k = self.indexer.k_norm(self.indexer.wk(hidden_states))
            self.indexer._write_k_cache(idx_k, context.slot_mapping)


# ---------------------------------------------------------------------------
# FFN / MoE
# ---------------------------------------------------------------------------

class NemoChonkClampedReLU2MLP(nn.Module):
    """Dense (or shared-expert) clamped squared-ReLU MLP."""

    def __init__(self, config, intermediate_size: int,
                 reduce_results: bool = True):
        super().__init__()
        self.clamp = config.activation_tanh_clamp_scale
        hidden = config.hidden_size
        self.w1 = ColumnParallelLinear(
            hidden, intermediate_size, bias=False,
            quant_config=_fp8_quant_config(
                config, intermediate_size, hidden, sharded_out=True))
        # Fuse clamped-ReLU^2 into the MXFP8 GEMM epilogue (reference rounding).
        self.w1.fused_activation_clamp = self.clamp
        self.w2 = RowParallelLinear(
            intermediate_size, hidden, bias=False,
            quant_config=_fp8_quant_config(
                config, hidden, intermediate_size, sharded_in=True),
            reduce_results=reduce_results)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1_out = self.w1(x)
        if not isinstance(getattr(self.w1, "quant_method", None), Mxfp8LinearMethod):
            w1_out = clamped_relu2(w1_out, self.clamp)
        return self.w2(w1_out)


class NemoChonkMxfp4Experts(nn.Module):
    """Packed MXFP4 routed experts (non-gated, latent space)."""

    def __init__(self, config, moe_layer_idx: int | None = None):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.latent = config.moe_latent_size
        self.intermediate = config.moe_intermediate_size
        self.clamp = config.activation_tanh_clamp_scale
        self.tp_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        self.tp_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        assert self.intermediate % self.tp_size == 0
        self.local_intermediate = self.intermediate // self.tp_size
        E, L, I = self.num_experts, self.latent, self.local_intermediate
        self.expert_offload = bool(getattr(config, "expert_offload", False))
        self.pin_host_experts = bool(getattr(config, "pin_host_experts", True))
        self.moe_layer_idx = moe_layer_idx
        self.expert_label = (
            f"layer{moe_layer_idx}" if moe_layer_idx is not None else "")
        self.expert_store = None
        self.expert_offload_plan = None
        self.expert_slot_tensors = None
        self.expert_cache = None
        self._resident_slot: dict[int, int] = {}
        if self.expert_offload:
            from kavor.engine.expert_store import ExpertStore, plan_expert_offload

            components = [
                ("w1_weight", (I, L // 2), torch.uint8),
                ("w1_scale", (I, L // 32), torch.uint8),
                ("w2_weight", (L, I // 2), torch.uint8),
                ("w2_scale", (L, I // 32), torch.uint8),
            ]
            plan = plan_expert_offload(
                E, components, config, tp_size=self.tp_size,
                layer_idx=moe_layer_idx)
            if plan is not None:
                self.expert_store = ExpertStore(
                    E, components, pin_memory=self.pin_host_experts,
                    expert_ids=plan.offloaded_ids, label="")
                self.expert_offload_plan = plan
                self._resident_slot = {
                    int(e): slot for slot, e in enumerate(plan.resident_ids)}
                slots = plan.total_slots
                self.register_buffer(
                    "w1_weight",
                    torch.empty(slots, I, L // 2, dtype=torch.uint8),
                    persistent=True)
                self.register_buffer(
                    "w1_scale",
                    torch.empty(slots, I, L // 32, dtype=torch.uint8),
                    persistent=True)
                self.register_buffer(
                    "w2_weight",
                    torch.empty(slots, L, I // 2, dtype=torch.uint8),
                    persistent=True)
                self.register_buffer(
                    "w2_scale",
                    torch.empty(slots, L, I // 32, dtype=torch.uint8),
                    persistent=True)
                self.expert_slot_tensors = {
                    "w1_weight": self.w1_weight,
                    "w1_scale": self.w1_scale,
                    "w2_weight": self.w2_weight,
                    "w2_scale": self.w2_scale,
                }
                return

            self.expert_store = ExpertStore(
                E, components, pin_memory=self.pin_host_experts, label="")
            # Keep lightweight CPU placeholders so attribute access / state
            # inspection still works without allocating full CUDA buffers.
            for name, dtype in (
                ("w1_weight", torch.uint8), ("w1_scale", torch.uint8),
                ("w2_weight", torch.uint8), ("w2_scale", torch.uint8),
            ):
                self.register_buffer(
                    name, torch.empty(0, dtype=dtype, device="cpu"),
                    persistent=True)
            return
        self.register_buffer(
            "w1_weight",
            torch.empty(E, I, L // 2, dtype=torch.uint8), persistent=True)
        self.register_buffer(
            "w1_scale",
            torch.empty(E, I, L // 32, dtype=torch.uint8), persistent=True)
        self.register_buffer(
            "w2_weight",
            torch.empty(E, L, I // 2, dtype=torch.uint8), persistent=True)
        self.register_buffer(
            "w2_scale",
            torch.empty(E, L, I // 32, dtype=torch.uint8), persistent=True)

    def load_expert_tensor(self, proj: str, kind: str, expert: int,
                           loaded_weight: torch.Tensor) -> None:
        e = int(expert)
        if proj == "w1" and kind == "weight":
            start = self.tp_rank * self.local_intermediate
            name = "w1_weight"
            src = loaded_weight.narrow(0, start, self.local_intermediate)
        elif proj == "w1" and kind == "weight_scale":
            start = self.tp_rank * self.local_intermediate
            name = "w1_scale"
            src = loaded_weight.narrow(0, start, self.local_intermediate)
        elif proj == "w2" and kind == "weight":
            local_bytes = self.local_intermediate // 2
            start = self.tp_rank * local_bytes
            name = "w2_weight"
            src = loaded_weight[:, start:start + local_bytes]
        elif proj == "w2" and kind == "weight_scale":
            local_scales = self.local_intermediate // 32
            start = self.tp_rank * local_scales
            name = "w2_scale"
            src = loaded_weight[:, start:start + local_scales]
        else:
            raise ValueError(f"unknown expert tensor {proj}.{kind}")

        store = getattr(self, "expert_store", None)
        if store is not None and store.has_expert(e):
            dst_spec = store.specs[name]
            assert tuple(src.shape) == dst_spec.shape, (src.shape, dst_spec.shape)
            store.load_component(e, name, src)
            return
        slot = self._resident_slot.get(e, e)
        dst = getattr(self, name)[slot]
        assert dst.shape == src.shape, (dst.shape, src.shape)
        if src.device != dst.device:
            src = src.to(dst.device)
        dst.copy_(src)

    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor,
                topk_weights: torch.Tensor,
                route_ready_event: torch.cuda.Event | None = None, *,
                reduce_results: bool = True) -> torch.Tensor:
        store = getattr(self, "expert_store", None)
        if store is not None:
            cache = getattr(self, "expert_cache", None)
            if cache is None:
                raise RuntimeError(
                    "MoE expert offload is enabled but the GPU expert cache "
                    "was not initialized; call setup_expert_offload(model, config)")
            from kavor.kernels.mxfp4_moe import mxfp4_fused_moe_offload

            out = mxfp4_fused_moe_offload(
                cache, x, topk_ids, topk_weights, self.clamp,
                route_ready_event=route_ready_event)
        else:
            out = mxfp4_fused_moe(
                x, topk_ids, topk_weights,
                self.w1_weight, self.w1_scale, self.w2_weight, self.w2_scale,
                self.clamp)
        if reduce_results and self.tp_size > 1:
            dist.all_reduce(out)
        return out


class NemoChonkMoE(nn.Module):
    """Latent shortcut MoE: router + latent projections + experts + shared MLP."""

    def __init__(self, config, quant_config=None, plain_shortcut: bool = False,
                 moe_layer_idx: int | None = None):
        super().__init__()
        hidden = config.hidden_size
        latent = config.moe_latent_size
        num_experts = config.n_routed_experts

        # The MTP block runs outside the wide residual streams: its routed
        # input is a plain hidden state normed by ``shortcut_norm``.
        self.shortcut_read = (
            None if plain_shortcut
            else WideResidualReadout(config.num_residual_streams))
        self.shortcut_norm = RMSNorm(hidden, eps=config.rms_norm_eps)

        # Router weights come from BF16 checkpoints; keep them in bf16 and
        # accumulate logits in fp32 (router_biases stay fp32).
        self.gate_weight = nn.Parameter(
            torch.empty(num_experts, hidden, dtype=torch.bfloat16))
        self.router_biases = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32))
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.router_bias_space = config.router_bias_space
        self.scoring_func = getattr(config, "scoring_func", "sigmoid")

        self.tp_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        # Latent projections use block-INT8 weights on the safetensors path;
        # the GGUF loader attaches decode-only INT8 copies instead.
        linear = Int8Linear
        if getattr(config, "gguf_tensors", None):
            from kavor.models.nemochonk_gguf import GGUFExperts

            linear = ReplicatedLinear
            self.experts = GGUFExperts(config)
        else:
            self.experts = NemoChonkMxfp4Experts(
                config, moe_layer_idx=moe_layer_idx)
        self._stage_verify_experts = (
            not plain_shortcut and self.tp_size == 2
            and isinstance(self.experts, NemoChonkMxfp4Experts)
            and self.experts.expert_store is None
            and get_device_spec(self.gate_weight.device).is_ada)
        self._stable_decode_router = (
            isinstance(self.experts, NemoChonkMxfp4Experts)
            and self.experts.expert_store is not None
            and getattr(config, "expert_offload_mode", None) == "direct")
        self.routed_expert_down_proj = linear(hidden, latent)
        self.routed_expert_norm = RMSNorm(latent, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = linear(latent, hidden)
        # The shared expert runs on a side stream while routed experts execute
        # on the main stream. Its row-parallel all-reduce is deferred to the
        # main stream: issuing collectives from two CUDA streams on the same
        # NCCL communicator can deadlock across ranks.
        self.shared_experts = NemoChonkClampedReLU2MLP(
            config, config.moe_intermediate_size, reduce_results=False)

    def _route(self, hidden: torch.Tensor):
        if (self.router_bias_space == "score" and hidden.is_cuda
                and self.gate_weight.dtype == torch.bfloat16
                and self.scoring_func == "sigmoid"):
            rows = hidden.shape[0]
            router_input = hidden
            context = get_context()
            stable_decode = self._stable_decode_router and not context.is_prefill
            if stable_decode and rows < 16:
                # Keep cuBLAS's FP32 accumulation order independent of the
                # small decode batch size. Only real rows enter top-k or MoE.
                router_input = F.pad(hidden, (0, 0, 0, 16 - rows))
            logits = torch.mm(router_input, self.gate_weight.t(), out_dtype=torch.float32)[:rows]
            ids, weights = router_sigmoid_topk(
                logits, self.router_biases, self.top_k,
                self.routed_scaling_factor)
            if stable_decode and context.context_lens is not None:
                # The grouped pass can share the first live row's expert tiles
                # with padded rows without fetching any additional experts.
                ids = torch.where(context.context_lens[:, None] > 0, ids, ids[:1])
            return ids, weights
        logits = F.linear(hidden.float(), self.gate_weight.float())  # [T, E] fp32
        scores = torch.sigmoid(logits)
        if self.router_bias_space == "logit":
            keys = logits + self.router_biases
        else:
            keys = scores + self.router_biases
        topk_ids = torch.topk(keys, k=self.top_k, dim=-1).indices.to(torch.int32)
        topk_w = scores.gather(1, topk_ids.long())
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        topk_w = topk_w * self.routed_scaling_factor
        return topk_ids, topk_w

    def begin_staged(self, shortcut: torch.Tensor):
        """Start MoE work based on the shortcut before the attention mixer.

        The router and latent down-projection use the side stream. Three-row
        verification can also run the resident experts' rank-local compute
        there. The completion event covers all work started on the stream.
        """
        # Decode-sized batches overlap routing with the mixer on every
        # topology (on a single GPU the side-stream kernels fill the mixer's
        # launch/ALU gaps too); large prefill batches stay single-stream.
        stage = (shortcut.is_cuda and shortcut.shape[0] <= 64
                 and (self.tp_size > 1 or os.environ.get(
                     "KAVOR_SINGLE_GPU_SIDE_STREAM", "1") != "0"))
        if not stage:
            topk_ids, topk_w = self._route(shortcut)
            routed_in = self.routed_expert_down_proj(shortcut)
            return topk_ids, topk_w, routed_in, None, None
        stage_experts = (self._stage_verify_experts and shortcut.shape[0] == 3
                         and get_context().verify_tokens)
        stream, _, _, route_ready, route_done = _aux_stream(shortcut.device)
        main = torch.cuda.current_stream()
        route_ready.record(main)
        routed = None
        with torch.cuda.stream(stream):
            stream.wait_event(route_ready)
            topk_ids, topk_w = self._route(shortcut)
            routed_in = self.routed_expert_down_proj(shortcut)      # [T, latent]
            if stage_experts:
                routed = self.experts(routed_in, topk_ids, topk_w, reduce_results=False)
        route_done.record(stream)
        return topk_ids, topk_w, routed_in, route_done, routed

    def finish_staged(self, ffn_input: torch.Tensor, staged):
        topk_ids, topk_w, routed_in, route_done, routed = staged
        # Shared expert runs on the side stream for decode-sized batches only;
        # for large prefills the serial path gives better tensor-core occupancy.
        use_shared_side = (ffn_input.is_cuda and ffn_input.shape[0] <= 64
                           and (self.tp_size > 1 or os.environ.get(
                               "KAVOR_SINGLE_GPU_SIDE_STREAM", "1") != "0"))
        main = (torch.cuda.current_stream()
                if (use_shared_side or route_done is not None) else None)
        shared = None
        shared_work = None
        if use_shared_side:
            stream, ready, done, _, _ = _aux_stream(ffn_input.device)
            ready.record(main)
            with torch.cuda.stream(stream):
                stream.wait_event(ready)
                shared = self.shared_experts(ffn_input)
            done.record(stream)
        elif self.tp_size > 1:
            # Large prefill batch: start the shared-expert all-reduce before
            # the routed experts so its communication overlaps routed MoE
            # compute (they are independent until the wide-residual write).
            shared = self.shared_experts(ffn_input)
            shared_work = dist.all_reduce(shared, async_op=True)
        if route_done is not None:
            main.wait_event(route_done)
        if routed is None:
            routed = self.experts(routed_in, topk_ids, topk_w, route_ready_event=route_done)
        else:
            # Preserve collective order across ranks by reducing on the main
            # stream after the mixer, at the same point as the ordinary path.
            routed.record_stream(main)
            dist.all_reduce(routed)
        routed = routed.to(torch.bfloat16) if routed.dtype != torch.bfloat16 else routed
        if use_shared_side:
            main.wait_event(done)
            if self.tp_size > 1:
                # Keep collectives on the main stream: issuing them concurrently
                # from two CUDA streams on one NCCL communicator can deadlock ranks.
                # Start it before the routed norm/up-proj kernels so communication
                # overlaps their compute.
                shared_work = dist.all_reduce(shared, async_op=True)
        routed = self.routed_expert_norm(routed)
        routed = self.routed_expert_up_proj(routed)
        if shared_work is not None:
            shared_work.wait()
        elif shared is None:
            shared = self.shared_experts(ffn_input)
        # Return the two partial updates separately so the wide-residual write
        # adds them in fp32 (reference fused write kernel) instead of rounding
        # their sum to bf16 first.
        return routed, shared

    def forward(self, ffn_input: torch.Tensor, shortcut: torch.Tensor) -> torch.Tensor:
        return self.finish_staged(ffn_input, self.begin_staged(shortcut))


class NemoChonkDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int, quant_config=None,
                 moe_layer_idx: int | None = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.mixer_type = config.layer_types[layer_idx]
        self.ffn_type = config.ffn_layer_types[layer_idx]
        hidden = config.hidden_size
        num_streams = config.num_residual_streams
        max_forget = config.wide_residual_max_forget

        self.input_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(num_streams, max_forget)
        if self.mixer_type == "linear_attention":
            self.self_attn = NemoChonkGDPAttention(config, quant_config)
        elif self.mixer_type == "full_attention":
            self.self_attn = NemoChonkDSAAttention(config, quant_config)
        else:
            raise ValueError(f"unknown mixer type {self.mixer_type!r}")

        self.post_attention_layernorm = None
        self.ffn_wide_residual = None
        self.mlp = None
        if self.ffn_type != "none":
            self.post_attention_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)
            self.ffn_wide_residual = WideResidualConnection(num_streams, max_forget)
            if self.ffn_type == "moe":
                self.mlp = NemoChonkMoE(
                    config, quant_config, moe_layer_idx=moe_layer_idx)
            elif self.ffn_type == "dense":
                self.mlp = NemoChonkClampedReLU2MLP(
                    config, config.intermediate_size)
            else:
                raise ValueError(f"unknown ffn type {self.ffn_type!r}")

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        staged_moe = None
        if isinstance(self.mlp, NemoChonkMoE):
            mixer_input, shortcut = wide_read_norm_dual(
                streams,
                self.attention_wide_residual.read_logit,
                self.input_layernorm.weight, self.input_layernorm.eps,
                self.mlp.shortcut_read.read_logit,
                self.mlp.shortcut_norm.weight, self.mlp.shortcut_norm.eps,
                self.attention_wide_residual.num_streams)
            staged_moe = self.mlp.begin_staged(shortcut)
        else:
            mixer_input = self.attention_wide_residual.read_normed(
                streams, self.input_layernorm)
            shortcut = None
        mixer_out = self.self_attn(mixer_input)
        if self.mlp is None:
            return self.attention_wide_residual.write(streams, mixer_out)
        streams, ffn_input = wide_write_read(
            streams, mixer_out,
            self.attention_wide_residual.write_logit,
            self.attention_wide_residual.retention_logit,
            self.attention_wide_residual.max_forget,
            self.ffn_wide_residual.read_logit,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.attention_wide_residual.num_streams)
        if isinstance(self.mlp, NemoChonkMoE):
            routed_out, shared_out = self.mlp.finish_staged(ffn_input, staged_moe)
            return self.ffn_wide_residual.write(
                streams, routed_out, extra_update=shared_out)
        ffn_out = self.mlp(ffn_input)
        return self.ffn_wide_residual.write(streams, ffn_out)


class NemoChonkTextModel(nn.Module):
    def __init__(self, config, quant_config=None):
        super().__init__()
        self.config = config
        self.num_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size)
        layers = []
        moe_idx = 0
        ffn_types = getattr(config, "ffn_layer_types", None) or []
        for i in range(config.num_hidden_layers):
            is_moe = i < len(ffn_types) and ffn_types[i] == "moe"
            layers.append(NemoChonkDecoderLayer(
                config, i, quant_config,
                moe_layer_idx=moe_idx if is_moe else None))
            if is_moe:
                moe_idx += 1
        self.layers = nn.ModuleList(layers)
        self.wide_residual_readout = WideResidualReadout(self.num_streams)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor,
                positions: torch.Tensor | None = None,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if self.residual_in_fp32:
            h = h.float()
        streams = h.repeat(1, self.num_streams)
        for layer in self.layers:
            streams = layer(streams)
        # Reference fuses this readout with the final RMSNorm (single bf16
        # cast after the weight multiply), same helper as inter-block reads.
        return wide_read_norm(
            streams, self.wide_residual_readout.read_logit,
            self.norm.weight, self.norm.eps, self.num_streams)


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def _map_sublayer_rest(rest: str) -> str | None:
    """Map a sublayer-relative checkpoint name to our module path."""
    conn = re.match(
        r"^(attention|ffn)_connection\.(?:reader\.|writer\.|writer\.discount\.)"
        r"(read|write|retention)_logit$", rest)
    if conn is not None:
        branch, kind = conn.groups()
        return f"{branch}_wide_residual.{kind}_logit"
    if rest == "shortcut_moe_reader.read_logit":
        return "mlp.shortcut_read.read_logit"
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention.o_norm."):
        return "self_attn.o_norm." + rest.removeprefix("attention.o_norm.")
    if rest.startswith("attention.wo_gate."):
        return "self_attn.w_gate." + rest.removeprefix("attention.wo_gate.")
    if rest.startswith("attention.indexer."):
        return "self_attn.indexer." + rest.removeprefix("attention.indexer.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith("gate."):
        return "mlp.gate_weight" if rest == "gate.weight" else None
    if rest == "router_biases":
        return "mlp.router_biases"
    if rest.startswith("routed_expert_") or rest.startswith("shared_experts."):
        return "mlp." + rest
    return None


class NemoChonkMTPBlock(nn.Module):
    """One shortcut-MoE DSA block reused by every MTP draft step.

    Outside the wide residual streams: the mixer writes an ordinary residual,
    the routed experts read the pre-mixer state (normed by
    ``shortcut_moe_pre_norm``) and the shared expert reads the post-mixer
    state (normed by ``ffn_norm``).
    """

    def __init__(self, config, quant_config=None):
        super().__init__()
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.attention_norm = RMSNorm(hidden, eps=eps)
        self.self_attn = NemoChonkDSAAttention(config, quant_config)
        self.ffn_norm = RMSNorm(hidden, eps=eps)
        self.moe = NemoChonkMoE(
            config, quant_config, plain_shortcut=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed_input = self.moe.shortcut_norm(hidden_states)
        staged = self.moe.begin_staged(routed_input)
        mixer = self.self_attn(self.attention_norm(hidden_states))
        hidden_states = hidden_states + mixer.to(hidden_states.dtype)
        shared_input = self.ffn_norm(hidden_states)
        routed, shared = self.moe.finish_staged(shared_input, staged)
        update = (routed + shared).to(hidden_states.dtype)
        return hidden_states + update


class NemoChonkMTP(nn.Module):
    """DeepSeek-style MTP shell around one NemoChonk shortcut-MoE block."""

    def __init__(self, config, quant_config=None):
        super().__init__()
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.tp_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        self.enorm = RMSNorm(hidden, eps=eps)
        self.hnorm = RMSNorm(hidden, eps=eps)
        # vLLM uses ColumnParallelLinear(gather_output=True): shard the output
        # rows across TP and all-gather the full hidden back for the block.
        self.eh_proj = ColumnParallelLinear(
            hidden * 2, hidden, bias=False,
            quant_config=_fp8_quant_config(
                config, hidden, hidden * 2, sharded_out=True))
        # Repeated layer: the checkpoint has one physical block used at every
        # predict depth (params.json mtp.n_layers=1, mtp.depth=3).
        self.layers = nn.ModuleList([
            NemoChonkMTPBlock(config, quant_config)])
        self.final_norm = RMSNorm(hidden, eps=eps)

    def _project_eh(self, fused: torch.Tensor) -> torch.Tensor:
        y = self.eh_proj(fused)
        if self.tp_size == 1:
            return y
        T, local = y.shape
        gathered = torch.empty(
            (self.tp_size * T, local), dtype=y.dtype, device=y.device)
        _all_gather_into_tensor(gathered, y.contiguous())
        return (gathered.view(self.tp_size, T, local)
                .permute(1, 0, 2).reshape(T, local * self.tp_size).contiguous())

    def forward(self, inputs_embeds: torch.Tensor,
                hidden_states: torch.Tensor,
                layer_idx: int = 0) -> torch.Tensor:
        fused = torch.cat(
            (self.enorm(inputs_embeds), self.hnorm(hidden_states)), dim=-1)
        hidden_states = self._project_eh(fused)
        for layer in self.layers[layer_idx:layer_idx + 1]:
            hidden_states = layer(hidden_states)
        return self.final_norm(hidden_states)

    def store_prefill_kv(self, inputs_embeds: torch.Tensor,
                         hidden_states: torch.Tensor,
                         layer_idx: int = 0) -> None:
        """Populate MTP KV/indexer caches for prompt rows (outputs unused)."""
        fused = torch.cat(
            (self.enorm(inputs_embeds), self.hnorm(hidden_states)), dim=-1)
        hidden_states = self._project_eh(fused)
        layer = self.layers[layer_idx]
        layer.self_attn.store_kv_only(layer.attention_norm(hidden_states))


def _fuse_nemochonk_projections(model) -> None:
    """Fuse GDP per-layer projections and DSA MXFP8 q/k/v projections.

    Old parameters are freed right after copying. Shared by the safetensors
    and GGUF loaders so both execute the same decode fast paths.
    """
    if not torch.cuda.is_available():
        return
    with torch.no_grad():
        for layer in model.model.layers:
            attn = layer.self_attn
            if isinstance(attn, NemoChonkGDPAttention):
                mods = [attn.wq, attn.wk, attn.wv, attn.w_gate]
                if all(getattr(m, "weight", None) is not None
                       and m.weight.dim() == 2
                       and m.weight.dtype == torch.bfloat16
                       and m.weight.numel() > 0 for m in mods):
                    K = mods[0].weight.shape[1]
                    if all(m.weight.shape[1] == K for m in mods):
                        fw = torch.cat(
                            [m.weight.data for m in mods], dim=0
                        ).contiguous()
                        dev = fw.device
                        if fw.shape[0] % 128 == 0 and fw.shape[1] % 128 == 0:
                            qi, si = quantize_weight_blocks_int8(fw)
                            attn._fused_qkvg = (qi, si)
                            del fw
                        else:
                            attn._fused_qkvg = fw
                        for m in mods:
                            m.weight = nn.Parameter(
                                torch.empty(0, dtype=torch.bfloat16,
                                            device=dev),
                                requires_grad=False)
                wb, wd = attn.w_beta.weight, attn.w_decay.weight
                if (wb is not None and wd is not None
                        and wb.dtype == torch.bfloat16 and wd.dtype == torch.bfloat16
                        and wb.dim() == 2 and wd.dim() == 2
                        and wb.shape[1] == wd.shape[1]):
                    bdim = wb.shape[0]
                    dev = wb.device
                    bw = torch.empty((bdim + wd.shape[0], wb.shape[1]),
                                     dtype=torch.bfloat16, device=dev)
                    bw[:bdim].copy_(wb.data)
                    bw[bdim:].copy_(wd.data)
                    attn._fused_bd = (bw, bdim)
                    attn.w_beta.weight = nn.Parameter(
                        torch.empty(0, dtype=torch.bfloat16, device=dev),
                        requires_grad=False)
                    attn.w_decay.weight = nn.Parameter(
                        torch.empty(0, dtype=torch.bfloat16, device=dev),
                        requires_grad=False)
            elif isinstance(attn, NemoChonkDSAAttention):
                mods = [attn.wq, attn.wk, attn.wv]
                if all(isinstance(getattr(m, "quant_method", None), Mxfp8LinearMethod)
                       and getattr(m, "weight", None) is not None
                       and m.weight.dtype == torch.float8_e4m3fn
                       and m.weight.numel() > 0 for m in mods):
                    Ns = [m.weight.shape[0] for m in mods]
                    K = mods[0].weight.shape[1]
                    if all(m.weight.shape[1] == K for m in mods):
                        dev = mods[0].weight.device
                        fw = torch.cat(
                            [m.weight.data for m in mods], dim=0
                        ).contiguous()
                        fs = torch.cat(
                            [m.weight_scale.data for m in mods], dim=0
                        ).contiguous()
                        attn._fused_qkv = (fw, fs, tuple(Ns))
                        for m in mods:
                            m.weight = nn.Parameter(
                                torch.empty(0, dtype=torch.float8_e4m3fn,
                                            device=dev),
                                requires_grad=False)
                            m.weight_scale = nn.Parameter(
                                torch.empty(0, dtype=torch.uint8,
                                            device=dev),
                                requires_grad=False)
                            m.quant_method = None
        if model.mtp is not None:
            for block in model.mtp.layers:
                attn = block.self_attn
                mods = [attn.wq, attn.wk, attn.wv]
                if all(isinstance(getattr(m, "quant_method", None), Mxfp8LinearMethod)
                       and getattr(m, "weight", None) is not None
                       and m.weight.dtype == torch.float8_e4m3fn
                       and m.weight.numel() > 0 for m in mods):
                    Ns = [m.weight.shape[0] for m in mods]
                    K = mods[0].weight.shape[1]
                    if all(m.weight.shape[1] == K for m in mods):
                        dev = mods[0].weight.device
                        fw = torch.cat(
                            [m.weight.data for m in mods], dim=0
                        ).contiguous()
                        fs = torch.cat(
                            [m.weight_scale.data for m in mods], dim=0
                        ).contiguous()


class NemoChonkForCausalLM(nn.Module):
    """NemoChonk causal LM (text-only or text + image with a vision tower)."""

    requires_kv_cache = True
    needs_prefill_block_table = True
    supports_cuda_graph = True
    supports_direct_expert_offload = True
    dense_decode_graph_max_bs = 16
    disable_decode_fp8 = True
    supports_mtp = True
    # The MTP head's logits are slightly sharper than the target's; softening
    # the proposal by this factor raises acceptance while rejection sampling
    # keeps the target output distribution exact.
    speculative_draft_logit_scale = 1.2

    ignore_weight_prefixes = (
        "mtp_", "vision_encoder.", "patch_merger.",
        "pre_mm_projector_norm.", "vision_language_adapter.",
    )
    vision_weight_prefixes = (
        "vision_encoder.", "patch_merger.",
        "pre_mm_projector_norm.", "vision_language_adapter.",
    )

    def __init__(self, config):
        super().__init__()
        self.config = config
        text_config = getattr(config, "text_config", None) or config
        self.text_config = text_config
        language_model_only = bool(
            getattr(config, "language_model_only", False)
            or getattr(text_config, "language_model_only", False))
        self.language_model_only = language_model_only
        vision_config = (
            None if language_model_only else getattr(config, "vision_config", None))
        self.vision_config = vision_config
        quant_config = getattr(config, "quant_config", None)
        if quant_config is not None:
            # _fp8_quant_config reads it from the config object handed down to
            # attention/MLP constructors (the split text_config).
            text_config.quant_config = quant_config
        self.model = NemoChonkTextModel(text_config, quant_config)
        self.lm_head = ParallelLMHead(
            text_config.vocab_size, text_config.hidden_size)
        self.mtp_draft_context_seq_id: int | None = None
        self.register_buffer("mtp_draft_token_ids", None, persistent=False)
        self.register_buffer("_mtp_draft_weight", None, persistent=False)
        self.register_buffer("_mtp_draft_scale", None, persistent=False)
        self._sublayer_blocks = blocks_of_sublayers(text_config.hybrid_layer_pattern)
        self.head_dtype_fp32 = getattr(text_config, "head_dtype", None) == "float32"
        base_dtype = getattr(text_config, "dtype", torch.bfloat16)
        if not isinstance(base_dtype, torch.dtype):
            base_dtype = torch.bfloat16
        self.kv_cache_dtype = (
            torch.float8_e4m3fn
            if getattr(text_config, "dsa_fp8_kv_cache", False) else base_dtype)
        self._gdp_attn_modules = [
            layer.self_attn for layer in self.model.layers
            if isinstance(layer.self_attn, NemoChonkGDPAttention)]
        for idx, module in enumerate(self._gdp_attn_modules):
            module._gdp_layer_index = idx

        self.vision_encoder = None
        self.pre_mm_projector_norm = None
        self.patch_merger = None
        self.vision_language_adapter = None
        self.image_token_id = None
        if vision_config is not None:
            if getattr(vision_config, "mm_projector_id", "patch_merge") != "patch_merge":
                raise NotImplementedError(
                    "only the patch_merge NemoChonk projector is supported")
            self.vision_encoder = NemoChonkVisionTransformer(vision_config)
            if bool(getattr(vision_config, "add_pre_mm_projector_layer_norm", False)):
                self.pre_mm_projector_norm = VisionRMSNorm(
                    int(vision_config.hidden_size),
                    eps=float(getattr(vision_config, "norm_eps", 1e-5)))
            self.patch_merger = NemoChonkPatchMerger(vision_config)
            self.vision_language_adapter = NemoChonkVisionLanguageAdapter(
                vision_config, text_config.hidden_size)
            self.image_token_id = int(vision_config.image_token_id)

        self.mtp = None
        self.mtp_depth = 0
        if getattr(text_config, "speculative_method", "none") == "mtp":
            mtp_meta = getattr(text_config, "mtp_config", None) or {}
            if not getattr(text_config, "mtp_depth", None):
                raise ValueError(
                    "checkpoint has no MTP config (params.json mtp.depth)")
            mtp_config = copy(text_config)
            dsa = mtp_meta.get("dsa") or {}
            if dsa:
                if dsa.get("topk") is not None:
                    mtp_config.index_topk = int(dsa["topk"])
                if dsa.get("n_heads") is not None:
                    mtp_config.index_n_heads = int(dsa["n_heads"])
                if dsa.get("head_dim") is not None:
                    mtp_config.index_head_dim = int(dsa["head_dim"])
                if dsa.get("norm_eps") is not None:
                    mtp_config.indexer_norm_eps = float(dsa["norm_eps"])
                if dsa.get("fp8_indexer") is not None:
                    mtp_config.dsa_fp8_indexer = bool(dsa["fp8_indexer"])
            # The MTP DSA layer shares the target's unified page pool, so its
            # KV layout dtype must match the target cache layout. FP8 cache is
            # exact enough for a draft head (the target always verifies).
            mtp_config.dsa_fp8_kv_cache = bool(
                getattr(text_config, "dsa_fp8_kv_cache", False))
            mtp_config.speculative_method = "none"
            # MTP is disabled alongside expert offload (P1); keep this guard
            # so a future P3 enablement does not accidentally offload MTP.
            mtp_config.expert_offload = False
            self.mtp = NemoChonkMTP(mtp_config, quant_config)
            self.mtp_depth = int(
                getattr(text_config, "mtp_depth", 0)
                or getattr(text_config, "speculative_num_tokens", 1))

    def forward(self, input_ids: torch.Tensor,
                positions: torch.Tensor | None = None,
                image_embeds: torch.Tensor | None = None,
                deepstack_image_embeds: list[torch.Tensor] | None = None,
                pixel_values: torch.Tensor | None = None,
                image_grid_thw: torch.Tensor | None = None,
                image_visible_ranges: list[tuple[int, int]] | None = None,
                video_embeds: torch.Tensor | None = None,
                **kwargs) -> torch.Tensor:
        if video_embeds is not None or kwargs.get("pixel_values_videos") is not None:
            raise ValueError("NemoChonk 只支持图片输入,不支持视频")
        inputs_embeds = None
        if image_embeds is not None or pixel_values is not None:
            if self.image_token_id is None:
                raise ValueError("NemoChonk checkpoint has no vision tower")
            if image_embeds is None:
                if image_grid_thw is None:
                    raise ValueError("传了 pixel_values 就要同时传 image_grid_thw")
                image_embeds, _ = self.get_mm_embeddings(
                    pixel_values, image_grid_thw, "image")
                image_embeds = select_visible_rows(
                    image_embeds, image_grid_thw,
                    int(self.vision_config.spatial_merge_size),
                    image_visible_ranges)
            inputs_embeds = self.model.embed_tokens(input_ids)
            image_embeds = image_embeds.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            mask = input_ids == self.image_token_id
            n_tokens = int(mask.sum())
            n_features = image_embeds.numel() // inputs_embeds.shape[-1]
            if n_tokens != n_features:
                raise ValueError(
                    f"图像特征和占位符对不上: 本步有 {n_tokens} 个占位符,"
                    f"但特征有 {n_features} 个 token。检查 processor 的输入 "
                    "或 image_visible_ranges 是否算错")
            inputs_embeds = inputs_embeds.masked_scatter(
                mask.unsqueeze(-1), image_embeds.contiguous())
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    @property
    def mm_pixel_dtype(self) -> torch.dtype:
        if self.vision_encoder is None:
            raise RuntimeError("NemoChonk checkpoint has no vision tower")
        return self.vision_encoder.patch_conv.weight.dtype

    def get_mm_embeddings(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor,
        modality: str = "image"
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Engine mm-cache hook: run only the vision tower + adapter."""
        if modality != "image":
            raise ValueError(f"NemoChonk 不支持模态 {modality!r}")
        if self.vision_encoder is None:
            raise RuntimeError("NemoChonk checkpoint has no vision tower")
        return vision_embeddings_parallel(self, pixel_values, grid_thw)

    def mm_position_ids(self, seq) -> torch.LongTensor:
        """Sequential token positions in the (3, tokens) layout used with mm batches.

        NemoChonk's text tower is NoPE/DSA + GDP, so there is no 3D M-RoPE
        mesh to compute; image tokens simply consume one sequence position
        each, and decode keeps ``rope_delta == 0``.
        """
        if seq.mm_inputs is not None:
            seq.mm_inputs.rope_delta = 0
        length = len(seq.prompt_token_ids)
        positions = torch.arange(length, dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1)

    def compute_logits_all(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.contiguous()
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        scale = getattr(self.lm_head, "_i8_scale", None)
        if scale is not None:
            logits = int8_w8a16_linear(
                flat, self.lm_head.weight, scale, out_dtype=torch.float32)
        elif self.head_dtype_fp32:
            logits = torch.mm(flat, self.lm_head.weight.t(),
                              out_dtype=torch.float32)
        else:
            logits = F.linear(flat, self.lm_head.weight)
        return logits

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.is_prefill and not context.logits_all:
            last = context.cu_seqlens_q[1:] - 1
            hidden_states = hidden_states[last].contiguous()
        return self.compute_logits_all(hidden_states)

    # ---------------- MTP hooks ----------------

    def mtp_forward(self, hidden_states: torch.Tensor,
                    input_ids: torch.Tensor,
                    layer_idx: int = 0) -> torch.Tensor:
        """Run one physical MTP block over target hidden states + next tokens."""
        inputs_embeds = self.model.embed_tokens(input_ids)
        return self.mtp(inputs_embeds, hidden_states, layer_idx)

    def mtp_store_prefill_kv(self, hidden_states: torch.Tensor,
                             input_ids: torch.Tensor,
                             layer_idx: int = 0) -> None:
        """Fill draft KV for prompt rows; the MTP output rows are unused."""
        inputs_embeds = self.model.embed_tokens(input_ids)
        self.mtp.store_prefill_kv(inputs_embeds, hidden_states, layer_idx)

    def mtp_compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The MTP head shares the target's LM head (checkpoint has no separate
        # MTP output projection).
        return self.compute_logits_all(hidden_states)

    def mtp_compute_shortlist_logits(self, hidden_states: torch.Tensor, *,
                                     out: torch.Tensor | None = None) -> torch.Tensor:
        return decode_fp8_linear(
            hidden_states, self._mtp_draft_weight, self._mtp_draft_scale,
            out_dtype=torch.float32, out=out,
            output_token_ids=(self.mtp_draft_token_ids
                              if self.text_config.speculative_draft_context_blocks else None))

    def _load_mtp_draft_head(self, output_weight: torch.Tensor) -> None:
        size = getattr(self.text_config, "speculative_draft_vocab_size", 0)
        if not size:
            return
        head = self.lm_head
        rows = size // head.tp_size
        start = head.tp_rank * rows
        local = start - head.vocab_start_idx
        if 0 <= local and local + rows <= head.num_embeddings_per_partition:
            weight = head.weight.detach().narrow(0, local, rows)
            scale = head._i8_scale.narrow(0, local // 128, rows // 128)
        else:
            # Balance the draft vocabulary independently of the full head.
            source = output_weight.narrow(0, start, rows).to(head.weight.device)
            weight, scale = quantize_weight_blocks_int8(source)
        self._mtp_draft_weight = weight
        self._mtp_draft_scale = scale
        self.mtp_draft_token_ids = torch.arange(
            start, start + rows, dtype=torch.int32, device=weight.device)
        blocks = self.text_config.speculative_draft_context_blocks
        if blocks:
            self._mtp_draft_weight = F.pad(weight, (0, 0, 0, blocks * 128))
            self._mtp_draft_scale = F.pad(scale, (0, 0, 0, blocks))
            self.mtp_draft_token_ids = F.pad(
                self.mtp_draft_token_ids, (0, blocks * 128), value=-1)

    def mtp_prepare_shortlist(self, seq_id: int, prompt_ids: list[int]) -> None:
        blocks = self.text_config.speculative_draft_context_blocks
        head = self.lm_head
        size = self.text_config.speculative_draft_vocab_size
        rows = size // head.tp_size
        low = max(size, head.vocab_start_idx)
        high = head.vocab_end_idx
        counts = Counter(token // 128 for token in prompt_ids if low <= token < high)
        # Reuse the target's exact 128-row scale blocks. Padding stays masked
        # to keep graph input sizes fixed even when few prompt blocks qualify.
        picked = sorted(block for block, _ in counts.most_common(blocks))
        self.mtp_draft_token_ids[rows:].fill_(-1)
        if picked:
            dev = head.weight.device
            block_ids = torch.tensor(picked, dtype=torch.int64, device=dev)
            ids = (block_ids[:, None] * 128 + torch.arange(128, device=dev)).flatten()
            self._mtp_draft_weight[rows:rows + ids.numel()].copy_(
                head.weight.index_select(0, ids - head.vocab_start_idx))
            first_block = rows // 128
            self._mtp_draft_scale[first_block:first_block + len(picked)].copy_(
                head._i8_scale.index_select(0, block_ids - head.vocab_start_idx // 128))
            self.mtp_draft_token_ids[rows:rows + ids.numel()].copy_(ids)
        self.mtp_draft_context_seq_id = seq_id

    def setup_spec_capture(self, max_bs: int, max_spec_tokens: int):
        """Allocate verify capture buffers that hold the full fused qkvg rows."""
        from kavor.spec_decode.capture import GDPCaptureStore

        mods = self._gdp_attn_modules
        if not mods:
            return None
        first = mods[0]
        max_rows = max(1, int(max_bs) * (int(max_spec_tokens) + 1))
        device = next(first.parameters()).device
        widths = {m.conv_dim + getattr(m, "output_dim", 0) for m in mods}
        mixed_width = (widths.pop() if len(widths) == 1
                       and all(hasattr(m, "output_dim") for m in mods)
                       and all(hasattr(m, "conv_dim") for m in mods)
                       else None)
        return GDPCaptureStore(
            len(mods), max_rows, first.conv_dim,
            first.local_heads, first.num_householder, device,
            mixed_width=mixed_width)

    def repair_linear_state(self, captured_inputs: list[torch.Tensor],
                            row_indices: torch.Tensor) -> None:
        """Replay accepted verify rows into all GDP stateful layers."""
        if not captured_inputs:
            return
        for module, captured in zip(self._gdp_attn_modules, captured_inputs):
            module.repair_state(captured.index_select(0, row_indices))

    def _repair_pool_tables(self, mods):
        """Cached device pointer tables for the multi-layer repair kernels."""
        dev = mods[0].conv_pool.device
        key = (
            len(mods), dev,
            tuple(m.conv_pool.data_ptr() for m in mods),
            tuple(m.recurrent_pool.data_ptr() for m in mods),
        )
        cache = getattr(self, "_repair_pool_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1], cache[2], cache[3]
        conv_ptrs = torch.tensor(
            [m.conv_pool.data_ptr() for m in mods],
            dtype=torch.int64, device=dev)
        rec_ptrs = torch.tensor(
            [m.recurrent_pool.data_ptr() for m in mods],
            dtype=torch.int64, device=dev)
        groups = torch.tensor(
            [int(m.state_group) for m in mods],
            dtype=torch.int32, device=dev)
        self._repair_pool_cache = (key, conv_ptrs, rec_ptrs, groups)
        return conv_ptrs, rec_ptrs, groups

    def repair_linear_state_verify(self, capture_store, accept_counts,
                                   linear_slot_ids, sequence_width: int) -> None:
        """Repair conv + recurrent state from captured verify projections."""
        mods = self._gdp_attn_modules
        if not mods:
            return
        first = mods[0]
        uniform = (
            all(
                m.conv_dim == first.conv_dim and m.q_dim == first.q_dim
                and m.k_dim == first.k_dim and m.v_dim == first.v_dim
                and m.local_heads == first.local_heads
                and m.num_householder == first.num_householder
                and m.head_k_dim == first.head_k_dim
                and m.head_v_dim == first.head_v_dim
                and m.conv_kernel_size == first.conv_kernel_size
                and m.conv_pool.stride(0) == first.conv_pool.stride(0)
                and m.recurrent_pool.stride(0) == first.recurrent_pool.stride(0)
                for m in mods)
            and linear_slot_ids.dim() == 2)
        if (uniform and capture_store is not None
                and capture_store.mixed.is_cuda
                and linear_slot_ids.is_cuda):
            conv_ptrs, rec_ptrs, groups = self._repair_pool_tables(mods)
            conv_state_repair_multi(
                capture_store.mixed, first.conv_dim,
                conv_ptrs, linear_slot_ids, groups, accept_counts,
                pool_stride_slot=first.conv_pool.stride(0),
                kernel_size=first.conv_kernel_size,
                sequence_width=sequence_width,
                layer_count=len(mods))
            gdp_state_replay_multi(
                capture_store.qkv, capture_store.g, capture_store.beta,
                rec_ptrs, linear_slot_ids, groups, accept_counts,
                q_dim=first.q_dim, k_dim=first.k_dim, v_dim=first.v_dim,
                num_heads=first.local_heads,
                num_householder=first.num_householder,
                key_dim=first.head_k_dim, value_dim=first.head_v_dim,
                pool_stride_slot=first.recurrent_pool.stride(0),
                sequence_width=sequence_width,
                layer_count=len(mods))
            return
        bs = linear_slot_ids.shape[0]
        rows = bs * sequence_width
        for idx, module in enumerate(mods):
            slots = linear_slot_ids[:, module.state_group].contiguous()
            conv_state_repair(
                capture_store.layer_mixed(idx, rows),
                module.conv_pool, slots, accept_counts,
                kernel_size=module.conv_kernel_size,
                sequence_width=sequence_width)
            gdp_state_replay(
                capture_store.layer_qkv(idx, rows),
                capture_store.layer_g(idx, rows),
                capture_store.layer_beta(idx, rows),
                module.recurrent_pool, slots, accept_counts,
                q_dim=module.q_dim, k_dim=module.k_dim, v_dim=module.v_dim,
                num_heads=module.local_heads,
                num_householder=module.num_householder,
                key_dim=module.head_k_dim, value_dim=module.head_v_dim,
                sequence_width=sequence_width)

    # ---------------- custom loader ----------------

    @classmethod
    def load_weight(cls, model: "NemoChonkForCausalLM", path: str,
                    use_tqdm: bool):
        if getattr(model.text_config, "gguf_tensors", None):
            from kavor.models.nemochonk_gguf import load_gguf_weights

            return load_gguf_weights(model, path, use_tqdm)
        files = sorted(glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(
                f"No weight files (*.safetensors) found under {path}")
        block_pattern = model._sublayer_blocks
        has_vision = getattr(model, "vision_encoder", None) is not None
        ignore_prefixes = tuple(
            p for p in cls.ignore_weight_prefixes
            if not (p == "mtp_" and getattr(model, "mtp", None) is not None)
            and not (has_vision and p in cls.vision_weight_prefixes))
        expert_re = re.compile(
            r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
        mtp_expert_re = re.compile(
            r"^mtp_layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
        mtp_layer_re = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
        layer_re = re.compile(r"^layers\.(\d+)\.(.+)$")
        skipped_bytes = 0
        skipped_count = 0
        loaded_names: set[str] = set()
        # Free the pre-allocated BF16 output head; it is replaced by a block-INT8
        # shard when ``output.weight`` is loaded.
        head_w = getattr(getattr(model, "lm_head", None), "weight", None)
        if head_w is not None and head_w.numel() > 0 and head_w.is_cuda:
            model.lm_head.weight = nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device=head_w.device),
                requires_grad=False)
            del head_w
            torch.cuda.empty_cache()
        iterable = tqdm(files, desc="Loading weights") if use_tqdm else files

        # The checkpoint stores MXFP8 trunk weights as BF16 + FP32 power-of-two
        # `qscale_weight` [N, K // 32]. Read the tiny scales first so each
        # weight can be converted with the checkpoint's own UE8M0 scales.
        qscales: dict[str, torch.Tensor] = {}
        for file in files:
            with safe_open(file, "pt", "cpu") as f:
                for raw_name in f.keys():
                    if raw_name.startswith(ignore_prefixes):
                        continue
                    if not raw_name.endswith(".qscale_weight"):
                        continue
                    sc = f.get_tensor(raw_name).float()
                    bits = sc.view(torch.int32)
                    exp = (bits >> 23) & 0xFF
                    if not bool(((bits & 0x807FFFFF) == 0).all()) or not bool(
                            ((exp >= 1) & (exp <= 254)).all()):
                        raise RuntimeError(
                            f"{raw_name}: qscale_weight is not a positive "
                            "power-of-two FP32 scale")
                    qscales[raw_name[:-len(".qscale_weight")]] = sc
        qscale_total = len(qscales)

        def load_linear_or_param(param_path: str, raw_name: str,
                                 loaded_weight: torch.Tensor):
            mod_path, _, leaf = param_path.rpartition(".")
            module = model.get_submodule(mod_path) if mod_path else model
            loaded_names.add(param_path)
            param = model.get_parameter(param_path)
            loader = getattr(param, "weight_loader", None)
            if loader is not None and isinstance(module, LinearBase):
                loader(param, loaded_weight)
            else:
                param.data.copy_(loaded_weight)

        def load_mxfp8_linear(module, mod_path: str, raw_base: str,
                              param_path: str, loaded_weight: torch.Tensor):
            qscale = qscales.pop(raw_base, None)
            if qscale is None:
                raise RuntimeError(
                    f"{param_path}: missing qscale_weight for MXFP8 layer "
                    f"{raw_base}")
            tp = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            w, sc = loaded_weight, qscale
            if isinstance(module, ReplicatedLinear):
                pass
            elif isinstance(module, ColumnParallelLinear):
                local = w.shape[0] // tp
                w = w.narrow(0, rank * local, local)
                sc = sc.narrow(0, rank * local, local)
            elif isinstance(module, RowParallelLinear):
                local = w.shape[1] // tp
                w = w.narrow(1, rank * local, local)
                local_sc = sc.shape[1] // tp
                sc = sc.narrow(1, rank * local_sc, local_sc)
            else:
                raise TypeError(
                    f"MXFP8 layer {mod_path} has unsupported type {type(module)}")
            assert w.shape == module.weight.shape, (
                f"{param_path}: sharded weight {tuple(w.shape)} != "
                f"param {tuple(module.weight.shape)}")
            assert (sc.shape[0], sc.shape[1] * 32) == w.shape, (
                f"{param_path}: qscale {tuple(sc.shape)} does not match weight "
                f"{tuple(w.shape)}")
            dev = module.weight.device
            qw, e8m0 = quantize_weight_to_mxfp8(
                w.contiguous().to(dev), sc.contiguous().to(dev))
            module.weight.data.copy_(qw)
            module.weight_scale.data.copy_(e8m0)
            loaded_names.add(param_path)
            loaded_names.add(f"{mod_path}.weight_scale")

        def load_gdp_param(module, leaf: str, sub: str | None,
                           loaded_weight: torch.Tensor):
            if sub in ("A_log", "dt_bias"):
                param = getattr(module, sub)
                tp = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
                rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
                local = param.shape[0]
                start = rank * local
                param.data.copy_(loaded_weight.narrow(0, start, local).float())
                return True
            if leaf == "o_norm.weight":
                tp = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
                rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
                param = module.o_norm.weight
                local = param.shape[0]
                param.data.copy_(loaded_weight.narrow(0, rank * local, local))
                return True
            return False

        def load_conv_segment(module, raw_seg: str, loaded_weight: torch.Tensor):
            seg_offsets = {"q_conv1d": 0, "k_conv1d": module.q_dim,
                           "v_conv1d": module.q_dim + module.k_dim}
            tp = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            local = loaded_weight.shape[0] // tp
            start = rank * local
            dst_off = seg_offsets[raw_seg]
            module.conv_weight.data[dst_off:dst_off + local].copy_(
                loaded_weight.narrow(0, start, local))

        for file in iterable:
            with safe_open(file, "pt", "cpu") as f:
                for raw_name in f.keys():
                    if raw_name.startswith(ignore_prefixes):
                        skipped_count += 1
                        try:
                            sl = f.get_slice(raw_name)
                            n = 1
                            for d in sl.get_shape():
                                n *= d
                            skipped_bytes += n * (1 if sl.get_dtype() == "U8" else
                                                  2 if sl.get_dtype() in ("BF16", "F16") else 4)
                        except Exception:
                            pass
                        continue
                    if raw_name.endswith(".qscale_weight") or raw_name.endswith(".qscale_act"):
                        continue
                    if raw_name.startswith("mm_embeddings.tok_embeddings.weight"):
                        raw_name = "tok_embeddings.weight"
                    elif raw_name.startswith("mm_embeddings."):
                        continue
                    if "image_tokens_fake_quantizer" in raw_name:
                        continue

                    # Vision tower + projector weights keep checkpoint naming
                    # one-to-one, so each one maps straight to a parameter.
                    if raw_name.startswith(cls.vision_weight_prefixes):
                        if not has_vision:
                            skipped_count += 1
                            continue
                        loaded = f.get_tensor(raw_name)
                        param = model.get_parameter(raw_name)
                        param.data.copy_(loaded.to(
                            device=param.device, dtype=param.dtype))
                        loaded_names.add(raw_name)
                        continue

                    # root tensors
                    if raw_name == "output.weight":
                        loaded = f.get_tensor(raw_name)
                        local_rows = model.lm_head.num_embeddings_per_partition
                        rank = model.lm_head.tp_rank
                        src = loaded.narrow(
                            0, rank * local_rows, local_rows).to(
                                model.lm_head.weight.device)
                        q, scale = quantize_weight_blocks_int8(src)
                        del src
                        model.lm_head.weight = nn.Parameter(q, requires_grad=False)
                        model.lm_head._i8_scale = scale
                        model._load_mtp_draft_head(loaded)
                        del loaded
                        loaded_names.add("lm_head.weight")
                        continue
                    if raw_name in ("tok_embeddings.weight", "output.weight", "norm.weight",
                                    "wide_residual_readout.read_logit"):
                        target = {
                            "tok_embeddings.weight": "model.embed_tokens.weight",
                            "output.weight": "lm_head.weight",
                            "norm.weight": "model.norm.weight",
                            "wide_residual_readout.read_logit":
                                "model.wide_residual_readout.read_logit",
                        }[raw_name]
                        loaded = f.get_tensor(raw_name)
                        param = model.get_parameter(target)
                        if raw_name in ("tok_embeddings.weight", "output.weight"):
                            param.weight_loader(param, loaded)
                        else:
                            param.data.copy_(loaded)
                        loaded_names.add(target)
                        continue

                    # MTP shell parameters (shared target embedding and head are
                    # loaded from the root weights above; these are draft-only).
                    if raw_name in ("mtp_linear.weight", "mtp_norm.weight",
                                    "mtp_norm_e.weight", "mtp_norm_h.weight"):
                        if model.mtp is None:
                            skipped_count += 1
                            continue
                        loaded = f.get_tensor(raw_name)
                        if raw_name == "mtp_linear.weight":
                            load_mxfp8_linear(
                                model.mtp.eh_proj, "mtp.eh_proj",
                                "mtp_linear", "mtp.eh_proj.weight", loaded)
                        else:
                            target = {
                                "mtp_norm.weight": "mtp.final_norm.weight",
                                "mtp_norm_e.weight": "mtp.enorm.weight",
                                "mtp_norm_h.weight": "mtp.hnorm.weight",
                            }[raw_name]
                            param = model.get_parameter(target)
                            param.data.copy_(loaded.to(param.dtype))
                            loaded_names.add(target)
                        continue

                    mtp_em = mtp_expert_re.match(raw_name)
                    if mtp_em is not None:
                        if model.mtp is None:
                            skipped_count += 1
                            continue
                        mtp_idx = int(mtp_em.group(1))
                        expert = int(mtp_em.group(2))
                        proj, kind = mtp_em.group(3), mtp_em.group(4)
                        experts = model.get_submodule(
                            f"mtp.layers.{mtp_idx}.moe.experts")
                        experts.load_expert_tensor(
                            proj, kind, expert, f.get_tensor(raw_name))
                        continue

                    mtp_lm = mtp_layer_re.match(raw_name)
                    if mtp_lm is not None:
                        if model.mtp is None:
                            skipped_count += 1
                            continue
                        mtp_idx = int(mtp_lm.group(1))
                        rest = mtp_lm.group(2)
                        loaded = f.get_tensor(raw_name)
                        if rest.startswith("attention_norm."):
                            sub = "attention_norm." + rest.removeprefix("attention_norm.")
                        elif rest.startswith("ffn_norm."):
                            sub = "ffn_norm." + rest.removeprefix("ffn_norm.")
                        elif rest.startswith("shortcut_moe_pre_norm."):
                            sub = "moe.shortcut_norm." + rest.removeprefix(
                                "shortcut_moe_pre_norm.")
                        elif rest == "gate.weight":
                            sub = "moe.gate_weight"
                        elif rest == "router_biases":
                            sub = "moe.router_biases"
                        elif rest.startswith("routed_expert_"):
                            sub = "moe." + rest
                        elif rest.startswith("shared_experts."):
                            sub = "moe." + rest
                        elif rest.startswith("attention.wo."):
                            sub = "self_attn.o_proj." + rest.removeprefix("attention.wo.")
                        elif rest.startswith("attention.indexer."):
                            sub = "self_attn.indexer." + rest.removeprefix(
                                "attention.indexer.")
                        elif rest.startswith("attention."):
                            sub = "self_attn." + rest.removeprefix("attention.")
                        else:
                            raise RuntimeError(
                                f"unmapped MTP checkpoint tensor {raw_name}")
                        target_path = f"mtp.layers.{mtp_idx}.{sub}"
                        if sub in ("moe.gate_weight", "moe.router_biases"):
                            param = model.get_parameter(target_path)
                            param.data.copy_(loaded.to(param.dtype))
                            loaded_names.add(target_path)
                            continue
                        if sub in ("self_attn.indexer.q_input_norm.weight",
                                   "self_attn.indexer.q_input_norm.bias",
                                   "self_attn.indexer.k_norm.weight",
                                   "self_attn.indexer.k_norm.bias"):
                            param = model.get_parameter(target_path)
                            param.data.copy_(loaded.to(param.dtype))
                            loaded_names.add(target_path)
                            continue
                        mod_path = target_path.rpartition(".")[0]
                        mod = model.get_submodule(mod_path)
                        if isinstance(mod, Int8Linear):
                            if not raw_name.endswith(".weight"):
                                raise RuntimeError(
                                    f"unexpected parameter for INT8 layer: {raw_name}")
                            mod.load_from_bf16(loaded)
                            loaded_names.add(target_path)
                            loaded_names.add(f"{mod_path}.weight_scale")
                            continue
                        if isinstance(getattr(mod, "quant_method", None), Mxfp8LinearMethod):
                            if not raw_name.endswith(".weight"):
                                raise RuntimeError(
                                    f"unexpected parameter for MXFP8 layer: {raw_name}")
                            load_mxfp8_linear(
                                mod, mod_path, raw_name[:-len(".weight")],
                                target_path, loaded)
                            continue
                        load_linear_or_param(target_path, raw_name, loaded)
                        loaded_names.add(target_path)
                        continue

                    em = expert_re.match(raw_name)
                    if em is not None:
                        sl_idx = int(em.group(1))
                        expert = int(em.group(2))
                        proj, kind = em.group(3), em.group(4)
                        block = block_pattern[sl_idx]
                        experts = model.get_submodule(
                            f"model.layers.{block}.mlp.experts")
                        experts.load_expert_tensor(
                            proj, kind, expert, f.get_tensor(raw_name))
                        continue

                    lm = layer_re.match(raw_name)
                    if lm is None:
                        # unknown root key: ignore (could be an extra metadata tensor)
                        skipped_count += 1
                        continue
                    sl_idx = int(lm.group(1))
                    block = block_pattern[sl_idx]
                    rest = lm.group(2)
                    loaded = f.get_tensor(raw_name)
                    sub = _map_sublayer_rest(rest)
                    if sub is None:
                        raise RuntimeError(f"unmapped checkpoint tensor {raw_name}")
                    layer_prefix = f"model.layers.{block}"

                    # GDP conv filters split per q/k/v segment
                    if re.match(r"attention\.(q|k|v)_conv1d\.weight$", rest):
                        seg = rest.split(".")[1]
                        module = model.get_submodule(f"{layer_prefix}.self_attn")
                        load_conv_segment(module, seg, loaded)
                        loaded_names.add(f"{layer_prefix}.self_attn.conv_weight")
                        continue

                    target_path = f"{layer_prefix}.{sub}"
                    # GDP special sharded params
                    if re.match(r"attention\.(decay\.(A_log|dt_bias)|o_norm\.weight)$", rest):
                        module = model.get_submodule(f"{layer_prefix}.self_attn")
                        leaf = "o_norm.weight" if "o_norm" in rest else rest.rsplit(".", 1)[-1]
                        if load_gdp_param(module, leaf, leaf, loaded):
                            loaded_names.add(f"{layer_prefix}.self_attn.{leaf}")
                            continue

                    if sub in ("mlp.gate_weight", "mlp.router_biases"):
                        param = model.get_parameter(target_path)
                        param.data.copy_(loaded.to(param.dtype))
                        loaded_names.add(target_path)
                        continue

                    if sub in ("self_attn.indexer.q_input_norm.weight",
                               "self_attn.indexer.q_input_norm.bias",
                               "self_attn.indexer.k_norm.weight",
                               "self_attn.indexer.k_norm.bias"):
                        param = model.get_parameter(target_path)
                        param.data.copy_(loaded)
                        loaded_names.add(target_path)
                        continue

                    mod_path = target_path.rpartition(".")[0]
                    mod = model.get_submodule(mod_path) if mod_path else model
                    if isinstance(mod, GDPOutputProjection):
                        if not raw_name.endswith(".weight"):
                            raise RuntimeError(
                                f"unexpected parameter for GDP output projection: {raw_name}")
                        mod.load_weight(loaded)
                        loaded_names.add(f"{mod_path}.weight")
                        loaded_names.add(f"{mod_path}.weight_scale")
                        continue
                    if isinstance(mod, Int8Linear):
                        if not raw_name.endswith(".weight"):
                            raise RuntimeError(
                                f"unexpected parameter for INT8 layer: {raw_name}")
                        mod.load_from_bf16(loaded)
                        loaded_names.add(target_path)
                        loaded_names.add(f"{mod_path}.weight_scale")
                        continue
                    if isinstance(getattr(mod, "quant_method", None), Mxfp8LinearMethod):
                        if not raw_name.endswith(".weight"):
                            raise RuntimeError(
                                f"unexpected parameter for MXFP8 layer: {raw_name}")
                        load_mxfp8_linear(
                            mod, mod_path, raw_name[:-len(".weight")],
                            target_path, loaded)
                        continue
                    load_linear_or_param(target_path, raw_name, loaded)
                    loaded_names.add(target_path)

        missing = [name for name, _ in model.named_parameters()
                   if name not in loaded_names]
        if missing:
            raise RuntimeError(
                f"{len(missing)} NemoChonk parameters were not loaded: "
                + ", ".join(missing[:8]))
        if qscales:
            raise RuntimeError(
                f"{len(qscales)} qscale_weight tensors were not consumed by an "
                "MXFP8 layer: " + ", ".join(sorted(qscales)[:8]))
        _fuse_nemochonk_projections(model)
        if use_tqdm or skipped_count:
            from kavor.utils.logger import logger
            logger.info(
                "NemoChonk weight load: ignored %d tensors (%.1f GB disabled MTP/vision), "
                "%d qscale_weight scales converted MXFP8 1x32 trunk linears",
                skipped_count, skipped_bytes / 2**30, qscale_total)
        if torch.cuda.is_available():
            # Fusion frees tensors into the caching allocator; release them so
            # KV-cache planning can use the memory.
            torch.cuda.empty_cache()
