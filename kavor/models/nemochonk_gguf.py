"""Single-file NemoChonk Nano GGUF: metadata, Tekken vocabulary and TP weights."""

import glob
import os
import struct
from functools import lru_cache

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from tqdm.auto import tqdm

try:
    import gguf
except ImportError as exc:
    raise ImportError("NemoChonk GGUF requires the kavor[gguf] extra") from exc


class _NanoReader(gguf.GGUFReader):
    """Avoid a recursive NumPy/memmap read per token, merge and token type."""

    def _get_field_parts(self, orig_offs, raw_type):
        # Keep gguf's parser for normal metadata, tensor offsets and validation.
        # Only whole-array contents() are used here, never indexed field edits.
        typ = gguf.GGUFValueType
        if raw_type != typ.ARRAY or self.byte_order != "I":
            return super()._get_field_parts(orig_offs, raw_type)
        elem, count = struct.unpack_from("=IQ", self.data, orig_offs)
        elem = typ(elem)
        start = orig_offs + 12
        if elem == typ.STRING:
            view = memoryview(self.data)
            parts = []
            pos = start
            for _ in range(count):
                if pos + 8 > len(view):
                    raise ValueError("Truncated GGUF string length")
                length, = struct.unpack_from("=Q", view, pos)
                pos += 8
                if pos + length > len(view):
                    raise ValueError("Truncated GGUF string array")
                parts.append(view[pos:pos + length])
                pos += length
            return pos - orig_offs, parts, range(count), [typ.ARRAY, elem]
        dtype = self.gguf_scalar_to_np.get(elem)
        if dtype is not None:
            values = self._get(start, dtype, count)
            if values.size != count:
                raise ValueError("Truncated GGUF numeric array")
            return 12 + values.nbytes, [values], [0], [typ.ARRAY, elem]
        return super()._get_field_parts(orig_offs, raw_type)


@lru_cache(maxsize=1)
def _read_header(path, mtime_ns, size):
    # Keep only a compact, picklable tensor index for TP workers, not the mmap/views.
    reader = _NanoReader(path)
    arch = reader.fields["general.architecture"].contents()
    if arch != "nemochonk":
        raise ValueError(f"Unsupported GGUF architecture {arch!r}; expected nemochonk")
    if reader.fields["tokenizer.ggml.pre"].contents() != "tekken-num3":
        raise ValueError("NemoChonk GGUF requires the tekken-num3 tokenizer")
    meta = {k.removeprefix("nemochonk."): v.contents()
            for k, v in reader.fields.items() if k.startswith("nemochonk.")}
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    if len(tokens) != meta["vocab_size"] or tokens[:3] != ["<unk>", "<s>", "</s>"]:
        raise ValueError("Invalid NemoChonk GGUF vocabulary")
    sampling = {k.removeprefix("general.sampling."): v.contents()
                for k, v in reader.fields.items() if k.startswith("general.sampling.")}
    if "temp" in sampling:
        sampling["temperature"] = sampling.pop("temp")
    tensors = {t.name: (t.data_offset, t.data.shape, t.tensor_type.name)
               for t in reader.tensors}
    if not tensors:
        raise ValueError("NemoChonk GGUF contains no weights")
    if reader.byte_order != "I":
        raise ValueError("NemoChonk GGUF requires native byte order")
    return meta, tensors, sampling, tokens


def _header(path):
    stat = os.stat(path)
    return _read_header(os.path.abspath(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _read_sidecar_header(path, mtime_ns, size):
    reader = _NanoReader(path)
    if reader.byte_order != "I":
        raise ValueError(f"{path} requires native byte order")
    # The MTP sidecar carries a full copy of the tokenizer metadata; sidecar
    # loading only needs architecture/vision fields, so skip those large arrays.
    fields = {k: v.contents() for k, v in reader.fields.items()
              if not k.startswith("tokenizer.")}
    tensors = {t.name: (t.data_offset, t.data.shape, t.tensor_type.name)
               for t in reader.tensors}
    return fields, tensors


def _sidecar_header(path):
    stat = os.stat(path)
    return _read_sidecar_header(os.path.abspath(path), stat.st_mtime_ns, stat.st_size)


def _sidecar_path(model_path, prefix, env_name):
    override = os.environ.get(env_name)
    if override:
        if not os.path.isfile(override):
            raise FileNotFoundError(f"{env_name} points to missing file: {override}")
        return os.path.abspath(override)
    root = os.path.dirname(os.path.abspath(model_path))
    matches = sorted(glob.glob(os.path.join(root, prefix + "*.gguf")))
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(
            f"Multiple {prefix}*.gguf sidecars found next to {model_path}: "
            + ", ".join(matches) + f"; set {env_name} to pick one")
    return matches[0]


def _vision_config_from_mmproj(tokens, fields, tensors):
    if (fields.get("general.architecture") != "clip"
            or not fields.get("clip.has_vision_encoder")):
        raise ValueError("mmproj GGUF is not a NemoChonk clip vision projector")

    def token_id(text, default):
        try:
            return tokens.index(text)
        except ValueError:
            return default

    patch_shape = tensors.get("v.patch_embd.weight", (None, (0, 3), None))[1]
    num_channels = int(patch_shape[1]) if len(patch_shape) == 4 else 3
    return {
        "model_type": "nemochonk_vision",
        "hidden_size": int(fields["clip.vision.embedding_length"]),
        "intermediate_size": int(fields["clip.vision.feed_forward_length"]),
        "num_hidden_layers": int(fields["clip.vision.block_count"]),
        "num_attention_heads": int(fields["clip.vision.attention.head_count"]),
        "num_channels": num_channels,
        "in_channels": num_channels,
        "temporal_patch_size": 1,
        "image_size": int(fields["clip.vision.image_size"]),
        "max_image_size": int(fields.get("clip.vision.preproc_image_size",
                                         fields["clip.vision.image_size"])),
        "patch_size": int(fields["clip.vision.patch_size"]),
        "spatial_merge_size": int(fields["clip.vision.spatial_merge_size"]),
        "rope_theta": float(fields.get("clip.rope.freq_base", 10000.0)),
        "norm_eps": float(fields.get("clip.vision.attention.layer_norm_epsilon", 1e-5)),
        "image_token_id": token_id("[IMG]", 10),
        "image_break_token_id": token_id("[IMG_BREAK]", 12),
        "image_end_token_id": token_id("[IMG_END]", 13),
        "mm_projector_id": "patch_merge",
        "add_pre_mm_projector_layer_norm": "mm.input_norm.weight" in tensors,
        "adapter_bias": any(k in tensors for k in ("mm.1.bias", "mm.2.bias")),
        "projector_gelu_tanh_approximate": True,
        "hidden_act": "silu",
        "out_hidden_size": int(fields["clip.vision.projection_dim"]),
        "deepstack_visual_indexes": [],
    }


def _mtp_config_from_gguf(main_meta, fields):
    if fields.get("general.architecture") != "nemochonk":
        raise ValueError("MTP sidecar must use the nemochonk GGUF architecture")
    layers = int(fields.get("nemochonk.nextn_predict_layers", 0))
    if layers != 1:
        raise NotImplementedError(
            "NemoChonk GGUF MTP currently supports one physical layer")
    if int(fields.get("nemochonk.block_count", 0)) != int(main_meta["block_count"]) + layers:
        raise ValueError("MTP sidecar block_count does not extend the target model")
    dsa = {
        "topk": int(fields["nemochonk.attention.indexer.top_k"]),
        "n_heads": int(fields["nemochonk.attention.indexer.head_count"]),
        "head_dim": int(fields["nemochonk.attention.indexer.key_length"]),
        "norm_eps": float(fields["nemochonk.attention.layer_norm_epsilon"]),
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    }
    # The sidecar stores one physical layer reused for the checkpoint's trained
    # recursion depth (mistral-common defaults to 3 for NemoChonk MTP).
    depth = int(fields.get("nemochonk.mtp_depth") or 3)
    return {
        "mtp_depth": depth,
        "mtp_num_layers": layers,
        "mtp_config": {
            "depth": depth, "n_layers": layers,
            "shortcut_moe": True, "is_moe": True, "dsa": dsa,
        },
    }


def gguf_tokens(path):
    return _header(path)[3]


def read_gguf_config(path):
    from kavor.models.nemochonk import adapt_params_json

    meta, tensors, sampling, tokens = _header(path)
    kv = meta["attention.head_count_kv"]
    dense = meta["feed_forward_length"]
    experts = meta["expert_feed_forward_length"]
    pattern = "".join(("*" if heads else "M") + ("-" if d else "E" if e else "")
                      for heads, d, e in zip(kv, dense, experts, strict=True))
    if (len(kv) != meta["block_count"] or max(kv) != 1
            or meta["expert_gating_func"] != 2 or not meta["expert_weights_norm"]
            or meta["expert_shared_count"] != 1):
        raise ValueError("Unsupported NemoChonk GGUF attention or MoE layout")
    # Nano constants not serialized as GGUF keys: three Householder steps,
    # max_forget=0.1, clamped ReLU² (16), and the FP8 DSA cache policy.
    config = adapt_params_json({
        "hybrid_layer_pattern": pattern, "n_layers": len(pattern),
        "dim": meta["embedding_length"], "hidden_dim": max(dense),
        "n_heads": meta["attention.head_count"], "n_kv_heads": max(kv),
        "head_dim": meta["attention.key_length"], "vocab_size": meta["vocab_size"],
        "norm_eps": meta["attention.layer_norm_rms_epsilon"],
        "max_position_embeddings": meta["context_length"], "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": meta["ssm.group_count"], "n_v_heads": meta["ssm.time_step_rank"],
            "qk_head_dim": meta["ssm.state_size"], "num_householder": 3,
            "v_head_dim": meta["ssm.inner_size"] // meta["ssm.time_step_rank"],
            "conv_kernel_size": meta["ssm.conv_kernel"],
        },
        "residual": {"wide_residual": {
            "num_residuals": meta["hyper_connection.count"], "retention": {"max_forget": 0.1},
        }},
        "moe": {
            "num_experts": meta["expert_count"], "num_experts_per_tok": meta["expert_used_count"],
            "expert_hidden_dim": max(experts), "expert_latent_dim": meta["moe_latent_size"],
            "routed_scale": meta["expert_weights_scale"], "router_bias_space": meta["router_bias_space"],
        },
        "dsa": {
            "n_heads": meta["attention.indexer.head_count"], "fp8_kv_cache": True,
            "head_dim": meta["attention.indexer.key_length"], "topk": meta["attention.indexer.top_k"],
            "norm_eps": meta["attention.layer_norm_epsilon"],
        },
    })
    # Unlike safetensors, there are no MXFP8 qscale_weight tensors.
    config.pop("quantization_config")
    config.update(gguf_tensors=tensors, gguf_sampling=sampling)
    mmproj = _sidecar_path(path, "mmproj", "KAVOR_GGUF_MMPROJ")
    if mmproj:
        fields, vtensors = _sidecar_header(mmproj)
        config["vision_config"] = _vision_config_from_mmproj(tokens, fields, vtensors)
        config["gguf_vision_path"] = mmproj
    mtp = _sidecar_path(path, "mtp", "KAVOR_GGUF_MTP")
    if mtp:
        fields, _ = _sidecar_header(mtp)
        config.update(_mtp_config_from_gguf(meta, fields))
        config["gguf_mtp_path"] = mtp
    return config


def _unpack_mxfp4_shard(data, proj, k, tp_size, tp_rank, chunk_experts=32):
    """Convert GGUF MXFP4 blocks for one TP shard into Kavor's layout.

    GGUF stores per 32-value block ``[e8m0 scale][16 packed bytes]`` where a
    byte's low nibble is column j and high nibble is column j+16. Kavor's
    MXFP4 kernels expect separate scale/weight planes with consecutive even/odd
    columns in each packed byte.
    """
    if data.ndim != 3 or data.shape[2] % 17:
        raise ValueError(f"Invalid MXFP4 tensor shape {data.shape}")
    experts, rows, nbytes = data.shape
    blocks = nbytes // 17
    if blocks * 32 != k:
        raise ValueError(f"MXFP4 {proj}: expected k={k}, got {(blocks * 32)}")
    if proj == "w1":
        if rows % tp_size:
            raise ValueError("MXFP4 expert rows must divide across TP ranks")
        rows_local = rows // tp_size
        start = tp_rank * rows_local
        src = data[:, start:start + rows_local, :]
        blocks_local = blocks
    elif proj == "w2":
        if blocks % tp_size:
            raise ValueError("MXFP4 expert blocks must divide across TP ranks")
        blocks_local = blocks // tp_size
        start = tp_rank * blocks_local
        src = data[:, :, start * 17:(start + blocks_local) * 17]
        rows_local = rows
    else:
        raise ValueError(f"Unknown expert projection {proj!r}")
    weight = np.empty((experts, rows_local, blocks_local * 16), dtype=np.uint8)
    scale = np.empty((experts, rows_local, blocks_local), dtype=np.uint8)
    for e0 in range(0, experts, chunk_experts):
        c = min(chunk_experts, experts - e0)
        raw = np.ascontiguousarray(src[e0:e0 + c]).reshape(
            c, rows_local, blocks_local, 17)
        scale[e0:e0 + c] = raw[..., 0]
        qs = raw[..., 1:]
        even = qs[..., 0::2]
        odd = qs[..., 1::2]
        packed = np.empty((c, rows_local, blocks_local, 16), dtype=np.uint8)
        packed[..., :8] = (even & 0x0F) | ((odd & 0x0F) << 4)
        packed[..., 8:] = (even >> 4) | (odd & 0xF0)
        weight[e0:e0 + c] = packed.reshape(c, rows_local, blocks_local * 16)
    return weight, scale


class GGUFExperts(nn.Module):
    """Keep GGML blocks intact, sharding the intermediate axis over TP ranks."""

    def __init__(self, config):
        super().__init__()
        self.tp_size = dist.get_world_size()
        self.tp_rank = dist.get_rank()
        self.num_experts = config.n_routed_experts
        self.latent = config.moe_latent_size
        self.intermediate = config.moe_intermediate_size
        self.clamp = config.activation_tanh_clamp_scale
        if self.latent % 256 or self.intermediate % (256 * self.tp_size):
            raise ValueError("GGUF expert shards must be aligned to 256 values")
        # Allocate only when we know this projection's actual format.
        self.register_buffer("w1", None)
        self.register_buffer("w2", None)
        self.register_buffer("w1_scale", None)
        self.register_buffer("w2_scale", None)

    def load(self, proj, data, qtype, device):
        from kavor.kernels.gguf_moe import IQ_TYPES

        if qtype == "MXFP4":
            k = self.latent if proj == "w1" else self.intermediate
            rows = self.intermediate if proj == "w1" else self.latent
            expected = (self.num_experts, rows, k // 32 * 17)
            if data.shape != expected:
                raise ValueError(
                    f"GGUF MXFP4 expert {proj}: expected {expected}, got {data.shape}")
            weight, scale = _unpack_mxfp4_shard(
                data, proj, k, self.tp_size, self.tp_rank)
            local_rows = rows // self.tp_size if proj == "w1" else rows
            local_k = k if proj == "w1" else k // self.tp_size
            if weight.shape != (self.num_experts, local_rows, local_k // 2):
                raise ValueError(f"MXFP4 expert {proj} weight shape mismatch")
            if scale.shape != (self.num_experts, local_rows, local_k // 32):
                raise ValueError(f"MXFP4 expert {proj} scale shape mismatch")
            setattr(self, proj, torch.from_numpy(weight).to(device))
            setattr(self, proj + "_scale", torch.from_numpy(scale).to(device))
            setattr(self, proj + "_type", qtype)
            return
        if qtype not in IQ_TYPES:
            raise ValueError(f"Unsupported GGUF expert format: {qtype}")
        n, k = self.intermediate, self.latent
        if proj == "w2":
            n, k = k, n
        shape = (self.num_experts, n, k // 256 * IQ_TYPES[qtype].type_size)
        if data.shape != shape:
            raise ValueError(f"GGUF expert {proj}: expected {shape}, got {data.shape}")
        shard = torch.from_numpy(data).chunk(self.tp_size, dim=1 if proj == "w1" else 2)
        # Compact the strided slice before H2D; GPU kernels index packed rows.
        setattr(self, proj, shard[self.tp_rank].contiguous().to(device))
        setattr(self, proj + "_type", qtype)

    def forward(self, x, topk_ids, topk_weights, route_ready_event=None):
        if self.w1_type == "MXFP4":
            from kavor.kernels.mxfp4_moe import mxfp4_fused_moe

            out = mxfp4_fused_moe(
                x, topk_ids, topk_weights,
                self.w1, self.w1_scale, self.w2, self.w2_scale, self.clamp)
        else:
            from kavor.kernels.gguf_moe import gguf_moe

            out = gguf_moe(x, topk_ids, topk_weights, self.w1, self.w2,
                           self.w1_type, self.w2_type, self.clamp)
        if self.tp_size > 1:
            dist.all_reduce(out)
        return out


_ROOT = {
    "hc_head_read.weight": "model.wide_residual_readout.read_logit",
    "output.weight": "lm_head.weight",
    "output_norm.weight": "model.norm.weight",
    "token_embd.weight": "model.embed_tokens.weight",
}

_BLOCK = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.wq.weight",
    "attn_k.weight": "self_attn.wk.weight",
    "attn_v.weight": "self_attn.wv.weight",
    "attn_gate.weight": "self_attn.w_gate.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ssm_a.weight": "self_attn.A_log",
    "ssm_dt.bias": "self_attn.dt_bias",
    "ssm_alpha.weight": "self_attn.w_decay.weight",
    "ssm_beta.weight": "self_attn.w_beta.weight",
    "ssm_conv1d.weight": "self_attn.conv_weight",
    "ssm_norm.weight": "self_attn.o_norm.weight",
    "indexer.attn_k.weight": "self_attn.indexer.wk.weight",
    "indexer.attn_q_b.weight": "self_attn.indexer.wq_b.weight",
    "indexer.proj.weight": "self_attn.indexer.weights_proj.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "indexer.k_norm.bias": "self_attn.indexer.k_norm.bias",
    "indexer.q_norm.weight": "self_attn.indexer.q_input_norm.weight",
    "indexer.q_norm.bias": "self_attn.indexer.q_input_norm.bias",
    "hc_attn_mix.weight": "attention_wide_residual.retention_logit",
    "hc_attn_read.weight": "attention_wide_residual.read_logit",
    "hc_attn_write.weight": "attention_wide_residual.write_logit",
    "hc_ffn_mix.weight": "ffn_wide_residual.retention_logit",
    "hc_ffn_read.weight": "ffn_wide_residual.read_logit",
    "hc_ffn_write.weight": "ffn_wide_residual.write_logit",
    "hc_moe_read.weight": "mlp.shortcut_read.read_logit",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_up.weight": "mlp.w1.weight",
    "ffn_down.weight": "mlp.w2.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.w1.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.w2.weight",
    "ffn_gate_inp.weight": "mlp.gate_weight",
    "exp_probs_b.bias": "mlp.router_biases",
    "ffn_latent_down.weight": "mlp.routed_expert_down_proj.weight",
    "ffn_latent_up.weight": "mlp.routed_expert_up_proj.weight",
    "ffn_pre_exp_norm.weight": "mlp.shortcut_norm.weight",
    "ffn_routed_norm.weight": "mlp.routed_expert_norm.weight",
    "ffn_up_exps.weight": "mlp.experts.w1",
    "ffn_down_exps.weight": "mlp.experts.w2",
}


def _gdp_rows(data, heads, steps):
    # GGUF: [Householder, head, channel]; Kavor: [head, Householder, channel].
    return data.reshape(steps, heads, -1, *data.shape[1:]).swapaxes(0, 1).reshape(data.shape)


def _gdp_shard(name, data, attn):
    def local(x):
        return np.split(x, attn.tp_size, axis=0)[attn.tp_rank]

    def reordered(x):
        return _gdp_rows(x, attn.num_k_heads, attn.num_householder)

    if name == "ssm_conv1d.weight":
        q, k, v = np.split(data, [attn.q_dim_total, attn.q_dim_total + attn.k_dim_total])
        return np.concatenate([local(q), local(reordered(k)), local(reordered(v))])
    if name in ("attn_k.weight", "attn_v.weight", "ssm_beta.weight"):
        data = reordered(data)
    return local(data)


def _restore_logits(name, weight, max_forget):
    # GGUF has already applied the activations used by Kavor's wide kernels.
    if name.endswith("retention_logit"):
        if not torch.equal(weight, weight.diag().diag()):
            raise ValueError("NemoChonk requires a diagonal GGUF residual mix")
        weight = 1.0 - (1.0 - weight.diag()) / max_forget
    elif name.endswith("write_logit"):
        weight = weight * 0.5
    # Some write factors are smaller than 1e-15; avoid raising them to eps.
    return torch.logit(weight.clamp(torch.finfo(weight.dtype).tiny, 1.0 - 1e-7))


_VISION_ROOTS = {
    "v.patch_embd.weight": "vision_encoder.patch_conv.weight",
    "v.pre_ln.weight": "vision_encoder.ln_pre.weight",
    "mm.patch_merger.weight": "patch_merger.merging_layer.weight",
    "mm.input_norm.weight": "pre_mm_projector_norm.weight",
    "mm.1.weight": "vision_language_adapter.w_in.weight",
    "mm.2.weight": "vision_language_adapter.w_out.weight",
}

_VISION_BLOCK = {
    "attn_q.weight": "attention.wq.weight",
    "attn_k.weight": "attention.wk.weight",
    "attn_v.weight": "attention.wv.weight",
    "attn_out.weight": "attention.wo.weight",
    "ln1.weight": "attention_norm.weight",
    "ln2.weight": "ffn_norm.weight",
    "ffn_gate.weight": "feed_forward.w1.weight",
    "ffn_down.weight": "feed_forward.w2.weight",
    "ffn_up.weight": "feed_forward.w3.weight",
}

_MTP_ROOTS = {
    "eh_proj.weight": "eh_proj.weight",
    "shared_head_norm.weight": "final_norm.weight",
    "enorm.weight": "enorm.weight",
    "hnorm.weight": "hnorm.weight",
}

_MTP_BLOCK = {
    "attn_norm.weight": "attention_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "attn_q.weight": "self_attn.wq.weight",
    "attn_k.weight": "self_attn.wk.weight",
    "attn_v.weight": "self_attn.wv.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "indexer.attn_k.weight": "self_attn.indexer.wk.weight",
    "indexer.attn_q_b.weight": "self_attn.indexer.wq_b.weight",
    "indexer.proj.weight": "self_attn.indexer.weights_proj.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "indexer.k_norm.bias": "self_attn.indexer.k_norm.bias",
    "indexer.q_norm.weight": "self_attn.indexer.q_input_norm.weight",
    "indexer.q_norm.bias": "self_attn.indexer.q_input_norm.bias",
    "ffn_gate_inp.weight": "moe.gate_weight",
    "exp_probs_b.bias": "moe.router_biases",
    "ffn_latent_down.weight": "moe.routed_expert_down_proj.weight",
    "ffn_latent_up.weight": "moe.routed_expert_up_proj.weight",
    "ffn_pre_exp_norm.weight": "moe.shortcut_norm.weight",
    "ffn_routed_norm.weight": "moe.routed_expert_norm.weight",
    "ffn_up_shexp.weight": "moe.shared_experts.w1.weight",
    "ffn_down_shexp.weight": "moe.shared_experts.w2.weight",
    "ffn_up_exps.weight": "moe.experts.w1",
    "ffn_down_exps.weight": "moe.experts.w2",
}


def _vision_target(name, fields=None, tensors=None):
    if name == "v.token_embd.img_break":
        # Duplicate of the main text embedding row for [IMG_BREAK].
        return None
    if name in _VISION_ROOTS:
        return _VISION_ROOTS[name]
    if name.startswith("v.blk."):
        _, _, idx, rest = name.split(".", 3)
        if rest in _VISION_BLOCK:
            return f"vision_encoder.transformer.layers.{idx}.{_VISION_BLOCK[rest]}"
    raise ValueError(f"Unmapped mmproj tensor: {name}")


def _mtp_target(name, fields, tensors):
    if name in ("token_embd.weight", "output.weight"):
        # The MTP head shares the target model's token embedding and LM head.
        return None
    if not name.startswith("blk."):
        raise ValueError(f"Unmapped MTP tensor: {name}")
    _, idx, rest = name.split(".", 2)
    layers = int(fields.get("nemochonk.nextn_predict_layers", 0))
    start = int(fields.get("nemochonk.block_count", 0)) - layers
    if int(idx) != start:
        raise ValueError(f"MTP tensor {name} has unexpected block index")
    if rest.startswith("nextn."):
        leaf = rest.removeprefix("nextn.")
        if leaf in _MTP_ROOTS:
            return f"mtp.{_MTP_ROOTS[leaf]}"
        raise ValueError(f"Unmapped MTP root tensor: {name}")
    if rest in _MTP_BLOCK:
        return f"mtp.layers.0.{_MTP_BLOCK[rest]}"
    raise ValueError(f"Unmapped MTP block tensor: {name}")


def _load_sidecar_tensors(model, path, target_fn, params, missing, device,
                          tp, rank, use_tqdm, desc):
    fields, tensors = _sidecar_header(path)
    buf = np.memmap(path, mode="c")
    for name, (offset, shape, qtype) in tqdm(
            tensors.items(), desc=desc, disable=not use_tqdm):
        target = target_fn(name, fields, tensors)
        if target is None:
            continue
        dtype = np.float32 if qtype == "F32" else np.uint8
        data = np.ndarray(shape, dtype=dtype, buffer=buf, offset=offset)
        missing.discard(target)
        module_path, _, leaf = target.rpartition(".")
        mod = model.get_submodule(module_path)
        if isinstance(mod, GGUFExperts):
            mod.load(leaf, data, qtype, device)
            continue
        if qtype == "MXFP4":
            raise ValueError(f"Unexpected MXFP4 tensor {name} -> {target}")
        if getattr(mod, "tp_dim", None) is not None:
            data = np.split(data, tp, axis=mod.tp_dim)[rank]
        _copy_dense(params[target], data, qtype)


def _copy_dense(param, data, qtype):
    if qtype == "BF16":
        weight = torch.from_numpy(data).view(torch.bfloat16)
    elif qtype == "F32":
        weight = torch.from_numpy(data)
    else:
        qt = gguf.GGMLQuantizationType[qtype]
        shape = gguf.quant_shape_from_byte_shape(data.shape, qt)
        if shape != tuple(param.shape):
            raise ValueError(f"Expected shape {tuple(param.shape)}, got {shape}")
        # Bound temporary FP32 dequantization memory, even for the output head.
        for start in range(0, shape[0], 2048):
            chunk = gguf.dequantize(data[start:start + 2048], qt)
            param[start:start + 2048].copy_(torch.from_numpy(chunk))
        return
    if weight.shape != param.shape:
        raise ValueError(f"Expected shape {tuple(param.shape)}, got {tuple(weight.shape)}")
    param.copy_(weight)


@torch.no_grad()
def load_gguf_weights(model, path, use_tqdm):
    config = model.text_config
    tp, rank = dist.get_world_size(), dist.get_rank()
    params = dict(model.named_parameters())
    missing = set(params)
    for name, mod in model.named_modules():
        if isinstance(mod, GGUFExperts):
            missing.update((name + ".w1", name + ".w2"))
    device = model.lm_head.weight.device
    # Copy-on-write mmap gives torch a writable view without changing the file.
    buf = np.memmap(path, mode="c")
    for name, (offset, shape, qtype) in tqdm(config.gguf_tensors.items(),
                                             desc="Loading GGUF", disable=not use_tqdm):
        dtype = np.float32 if qtype == "F32" else np.uint8
        data = np.ndarray(shape, dtype=dtype, buffer=buf, offset=offset)
        attn = None
        key = name
        if name.startswith("blk."):
            _, idx, key = name.split(".", 2)
            target = f"model.layers.{idx}.{_BLOCK[key]}"
            attn = model.model.layers[int(idx)].self_attn
        else:
            target = _ROOT[name]
        missing.remove(target)
        module, _, leaf = target.rpartition(".")
        mod = model.get_submodule(module)
        if isinstance(mod, GGUFExperts):
            mod.load(leaf, data, qtype, device)
            continue
        if (target.endswith("_logit") or key == "ssm_a.weight") and qtype != "F32":
            raise ValueError(f"{name} must be F32, got {qtype}")
        if target.endswith("_logit"):
            weight = _restore_logits(target, torch.from_numpy(data), config.wide_residual_max_forget)
            data = weight.numpy()
        elif name in ("token_embd.weight", "output.weight"):
            data = np.split(data, tp)[rank]
        elif (attn is not None and hasattr(attn, "num_householder") and
              (key.startswith("ssm_") or key in ("attn_k.weight", "attn_v.weight"))):
            data = _gdp_shard(key, data, attn)
            if key == "ssm_a.weight":
                data = np.log(-data)
        elif getattr(mod, "tp_dim", None) is not None:
            data = np.split(data, tp, axis=mod.tp_dim)[rank]
        _copy_dense(params[target], data, qtype)
    del buf
    vision_path = getattr(config, "gguf_vision_path", None)
    if model.vision_encoder is not None:
        if not vision_path:
            raise RuntimeError(
                "NemoChonk GGUF has a vision tower but no mmproj-*.gguf sidecar")
        _load_sidecar_tensors(
            model, vision_path, _vision_target, params, missing, device, tp,
            rank, use_tqdm, "Loading mmproj GGUF")
    mtp_path = getattr(config, "gguf_mtp_path", None)
    if model.mtp is not None:
        if not mtp_path:
            raise RuntimeError(
                "NemoChonk GGUF has an MTP head but no mtp-*.gguf sidecar")
        _load_sidecar_tensors(
            model, mtp_path, _mtp_target, params, missing, device, tp,
            rank, use_tqdm, "Loading MTP GGUF")
    del params
    if missing:
        raise RuntimeError("Missing NemoChonk GGUF weights: " + ", ".join(sorted(missing)[:8]))
    from kavor.layers.quant.fp8 import enable_decode_fp8, quantize_weight_blocks_int8
    from kavor.models.nemochonk import _fuse_nemochonk_projections

    # Same decode fast paths as the safetensors loader: fused INT8 GDP
    # projections, an INT8 output head, and decode-only INT8 weight copies
    # for the remaining BF16 linears (prefill keeps BF16 for quality/speed).
    _fuse_nemochonk_projections(model)
    head = model.lm_head
    if head.weight.numel() and head.weight.dtype == torch.bfloat16:
        n, k = head.weight.shape
        if n % 128 == 0 and k % 128 == 0:
            q, scale = quantize_weight_blocks_int8(head.weight.detach())
            head.weight = torch.nn.Parameter(q, requires_grad=False)
            head._i8_scale = scale
    enable_decode_fp8(model, force=True, min_n=768)
    if torch.cuda.is_available():
        # Release fused/quantized temporaries so KV-cache planning sees the memory.
        torch.cuda.empty_cache()
