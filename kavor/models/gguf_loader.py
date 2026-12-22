"""GGUF checkpoint loading for qwen35 (Qwen3.5 text models).

GGUF ships no config.json: the file's metadata is the config (rebuilt with
transformers' GGUF reader). Linear shards whose quant type has a native CUDA
kernel stay packed in their GGUF block layout (Q8_0/IQ4_NL shards are repacked
to lane-aligned 256-weight chunks, Q3_K/Q6_K blocks are padded to 112/224
bytes); the remaining tensors are dequantized with the `gguf` package, and
llama.cpp's value/layout transforms are undone so every tensor matches the
HF-style name Kavor's `_assign_weights` expects.
"""

import os
from collections.abc import Callable

import torch

GGUF_EXT = ".gguf"

# GGUF `general.architecture` -> Kavor model_type (kavor/models/model_mapping.py)
GGUF_ARCH_MODEL_TYPE = {"qwen35": "qwen3_5"}


def resolve_gguf_file(path: str) -> str | None:
    """Return the GGUF file at `path`, or the one in the directory `path`."""
    if os.path.isfile(path):
        return path if path.lower().endswith(GGUF_EXT) else None
    if not os.path.isdir(path):
        return None
    if os.path.isfile(os.path.join(path, "config.json")):
        return None
    files = sorted(
        os.path.join(path, name)
        for name in os.listdir(path)
        if name.lower().endswith(GGUF_EXT)
    )
    if len(files) == 1:
        return files[0]
    if len(files) > 1:
        raise ValueError(
            f"multiple .gguf files found under {path}: "
            f"{[os.path.basename(f) for f in files]}; split GGUF is not supported yet")
    return None


def is_gguf_path(path: str) -> bool:
    return resolve_gguf_file(path) is not None


def _require_gguf_file(path: str) -> str:
    gguf_file = resolve_gguf_file(path)
    if gguf_file is None:
        raise FileNotFoundError(f"no .gguf file found at {path}")
    return gguf_file


def read_gguf_model_type(path: str) -> str:
    from transformers.integrations.gguf import read_gguf_metadata

    metadata, _ = read_gguf_metadata(_require_gguf_file(path))
    arch = metadata["general.architecture"]
    if arch not in GGUF_ARCH_MODEL_TYPE:
        raise ValueError(
            f"unsupported GGUF architecture {arch!r}; "
            f"supported: {sorted(GGUF_ARCH_MODEL_TYPE)}")
    return GGUF_ARCH_MODEL_TYPE[arch]


def register_gguf_special_tokens(tokenizer, gguf_path: str) -> list[str]:
    """Mark GGUF control/user-defined tokens as special in the HF tokenizer.

    transformers builds the tokenizer from GGUF using only the bos/eos/pad
    metadata, so tokens such as ``<think>``, ``</think>``, ``<tool_call>`` and
    ``<tool_response>`` stay ordinary vocab entries. Encoding the chat template
    then splits them into subwords (``<th``/``ink``/``>``), breaking the model's
    thinking/tool format. Adding them back as additional special tokens maps
    them to their existing vocab ids (the vocabulary size does not change).
    """
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)
    fields = reader.fields
    if "tokenizer.ggml.tokens" not in fields:
        return []
    tokens = fields["tokenizer.ggml.tokens"].contents()
    if "tokenizer.ggml.token_type" not in fields:
        return []
    types = fields["tokenizer.ggml.token_type"].contents()
    existing = set(getattr(tokenizer, "all_special_tokens", ()))
    existing.update(
        added.content
        for added in getattr(tokenizer, "added_tokens_decoder", {}).values()
    )
    extra = [
        token for token, token_type in zip(tokens, types)
        if int(token_type) in (3, 4) and token not in existing
    ]
    if extra:
        tokenizer.add_special_tokens({"additional_special_tokens": extra})
    return extra


def load_gguf_config(path: str):
    """Build a transformers config object from a GGUF file's metadata."""
    from transformers import Qwen3_5Config, Qwen3_5TextConfig
    from transformers.integrations.gguf import (
        GGUF_CONFIG_ARCHS,
        get_gguf_config,
        read_gguf_metadata,
    )

    gguf_file = _require_gguf_file(path)
    metadata, tensor_names = read_gguf_metadata(gguf_file)
    arch = metadata["general.architecture"]
    if arch not in GGUF_CONFIG_ARCHS:
        raise ValueError(
            f"cannot rebuild a config from GGUF architecture {arch!r}; "
            f"supported: {sorted(GGUF_CONFIG_ARCHS)}")

    config_dict = get_gguf_config(metadata, tensor_names)
    if arch == "qwen35":
        text_config = Qwen3_5TextConfig(**config_dict)
        text_config.dtype = torch.bfloat16
        config = Qwen3_5Config(text_config=text_config)
        # A text-only GGUF has no vision tower; mmproj is a separate file.
        config.vision_config = None
    else:  # pragma: no cover - guarded by GGUF_CONFIG_ARCHS above
        raise ValueError(f"GGUF architecture {arch!r} is not wired into Kavor yet")
    config._name_or_path = path
    config.dtype = torch.bfloat16
    config._gguf_file = gguf_file
    return config


def _row_permutation(num_k_heads: int, heads_per_k: int, head_dim: int) -> torch.Tensor:
    """Undo llama.cpp tiling value heads instead of grouping them by key head."""
    total = num_k_heads * heads_per_k * head_dim
    indices = torch.arange(total)
    tiled_from_grouped = (
        indices.reshape(num_k_heads, heads_per_k, head_dim).transpose(0, 1).reshape(-1))
    return torch.argsort(tiled_from_grouped)


def _permute_rows(tensor: torch.Tensor, permutation: torch.Tensor, offset: int = 0):
    if offset:
        head, tail = tensor[:offset], tensor[offset:]
        return torch.cat(
            [head, tail[permutation.to(tensor.device)]], dim=0).contiguous()
    return tensor[permutation.to(tensor.device)].contiguous()


def _permute_cols(tensor: torch.Tensor, permutation: torch.Tensor):
    return tensor[:, permutation.to(tensor.device)].contiguous()


def _subtract_one(tensor: torch.Tensor) -> torch.Tensor:
    """llama.cpp stores zero-centred RMSNorm weights as `w + 1`."""
    return (tensor.float() - 1.0).to(tensor.dtype)


def _log_negate(tensor: torch.Tensor) -> torch.Tensor:
    """llama.cpp stores `ssm_a = -exp(A_log)`."""
    return torch.log(-tensor.float()).to(tensor.dtype)


class _Qwen35Layout:
    """GGUF tensor name -> Kavor parameter name + layout transform for qwen35."""

    # Blobs that exist in every block.
    _COMMON = {
        "attn_norm.weight": ("input_layernorm.weight", _subtract_one),
        "post_attention_norm.weight": ("post_attention_layernorm.weight", _subtract_one),
        "ffn_gate.weight": ("mlp.gate_proj.weight", None),
        "ffn_up.weight": ("mlp.up_proj.weight", None),
        "ffn_down.weight": ("mlp.down_proj.weight", None),
    }
    _FULL_ATTN = {
        "attn_q.weight": ("self_attn.q_proj.weight", None),
        "attn_k.weight": ("self_attn.k_proj.weight", None),
        "attn_v.weight": ("self_attn.v_proj.weight", None),
        "attn_output.weight": ("self_attn.o_proj.weight", None),
        "attn_q_norm.weight": ("self_attn.q_norm.weight", _subtract_one),
        "attn_k_norm.weight": ("self_attn.k_norm.weight", _subtract_one),
    }
    _GLOBAL = {
        "token_embd.weight": "model.language_model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "output_norm.weight": "model.language_model.norm.weight",
    }

    def __init__(self, text_config):
        self.num_layers = text_config.num_hidden_layers
        num_k_heads = text_config.linear_num_key_heads
        heads_per_k = text_config.linear_num_value_heads // num_k_heads
        value_head_dim = text_config.linear_value_head_dim
        # in_proj_qkv / conv1d are fused [q, k, v]: only the value rows are reordered.
        query_key_rows = 2 * text_config.linear_key_head_dim * num_k_heads
        per_value = _row_permutation(num_k_heads, heads_per_k, value_head_dim)
        per_head = _row_permutation(num_k_heads, heads_per_k, 1)
        self.per_value = per_value
        self.query_key_rows = query_key_rows

        self._linear_attn = {
            "attn_qkv.weight": (
                "linear_attn.in_proj_qkv.weight",
                lambda t, p=per_value, o=query_key_rows: _permute_rows(t, p, o)),
            "attn_gate.weight": (
                "linear_attn.in_proj_z.weight",
                lambda t, p=per_value: _permute_rows(t, p)),
            "ssm_alpha.weight": (
                "linear_attn.in_proj_a.weight",
                lambda t, p=per_head: _permute_rows(t, p)),
            "ssm_beta.weight": (
                "linear_attn.in_proj_b.weight",
                lambda t, p=per_head: _permute_rows(t, p)),
            "ssm_conv1d.weight": (
                "linear_attn.conv1d.weight",
                lambda t, p=per_value, o=query_key_rows: _permute_rows(t, p, o).unsqueeze(1)),
            "ssm_dt.bias": (
                "linear_attn.dt_bias",
                lambda t, p=per_head: _permute_rows(t, p)),
            "ssm_a": (
                "linear_attn.A_log",
                lambda t, p=per_head: _permute_rows(_log_negate(t), p)),
            "ssm_norm.weight": ("linear_attn.norm.weight", None),
            "ssm_out.weight": (
                "linear_attn.out_proj.weight",
                lambda t, p=per_value: _permute_cols(t, p)),
        }

    def map(self, name: str) -> tuple[str, Callable | None] | None:
        """(target_name, transform) for a GGUF tensor name, or None if ignored."""
        if name in self._GLOBAL:
            target = self._GLOBAL[name]
            transform = _subtract_one if name == "output_norm.weight" else None
            return target, transform
        if not name.startswith("blk."):
            return None
        _, layer_str, leaf = name.split(".", 2)
        layer = int(layer_str)
        if layer >= self.num_layers:
            # llama.cpp writes the MTP block as `blk.{num_hidden_layers}.*`;
            # Kavor's qwen3_5 model declares no MTP here, so skip it.
            return f"mtp.{name}", None
        if leaf in self._COMMON:
            suffix, transform = self._COMMON[leaf]
        elif leaf in self._linear_attn:
            suffix, transform = self._linear_attn[leaf]
        elif leaf in self._FULL_ATTN:
            suffix, transform = self._FULL_ATTN[leaf]
        else:
            raise ValueError(f"unsupported GGUF tensor {name!r}")
        return f"model.language_model.layers.{layer}.{suffix}", transform


# GGUF quant types with a native kernel: name -> (block_elems, block_bytes, type_id)
NATIVE_QTYPES = {
    "IQ1_S": (256, 50, 19),
    "IQ2_XXS": (256, 66, 16),
    "IQ1_M": (256, 56, 29),
    "IQ2_XS": (256, 74, 17),
    "IQ2_S": (256, 82, 22),
    "Q2_K": (256, 84, 10),
    "Q3_K": (256, 112, 11),
    "Q4_K": (256, 144, 12),
    "Q5_K": (256, 176, 13),
    "Q6_K": (256, 224, 14),
    "IQ3_XXS": (256, 98, 18),
    "IQ4_NL": (32, 18, 20),
    "IQ3_S": (256, 110, 21),
    "IQ4_XS": (256, 136, 23),
    "Q8_0": (32, 34, 8),
}


def _module_and_shard(target: str):
    """HF-style weight name -> (Kavor module prefix, packed shard id or None)."""
    if not target.endswith(".weight"):
        return None, None
    module = target[: -len(".weight")]
    head, _, leaf = module.rpartition(".")
    if leaf in ("q_proj", "k_proj", "v_proj"):
        return f"{head}.qkv_proj", {"q_proj": "q", "k_proj": "k", "v_proj": "v"}[leaf]
    if leaf == "gate_proj":
        return f"{head}.gate_up_proj", 0
    if leaf == "up_proj":
        return f"{head}.gate_up_proj", 1
    return module, None


_SHARD_ORDER = {"q": 0, "k": 1, "v": 2, 0: 0, 1: 1, None: 0}


def build_native_plan(gguf_path: str, reader=None, layout=None) -> dict:
    """Decide which GGUF tensors stay in their native packed blocks.

    Returns {"modules": {module_prefix: spec}, "packed_tensors": set[str],
    "transforms": {tensor_name: callable|None}}.
    A module is packed only when every one of its shards uses a native type
    (all types in NATIVE_QTYPES); otherwise it falls back to the
    dequant->FP8 path.
    """
    from gguf import GGUFReader

    if reader is None:
        reader = GGUFReader(gguf_path)
    if layout is None:
        config = load_gguf_config(gguf_path)
        layout = _Qwen35Layout(config.text_config)

    groups: dict[str, list[dict]] = {}
    for tensor in reader.tensors:
        mapped = layout.map(tensor.name)
        if mapped is None or mapped[0].startswith("mtp."):
            continue
        target, transform = mapped
        module, shard_id = _module_and_shard(target)
        if module is None or module in ("model.language_model.embed_tokens", "lm_head"):
            continue
        qtype = tensor.tensor_type.name
        if qtype not in NATIVE_QTYPES:
            continue
        shape = [int(v) for v in tensor.shape]  # GGUF order: (in_dim, out_rows)
        if len(shape) != 2:
            continue
        groups.setdefault(module, []).append({
            "name": tensor.name,
            "shard_id": shard_id,
            "qtype": qtype,
            "in_dim": shape[0],
            "rows": shape[1],
            "transform": transform,
        })

    modules: dict[str, dict] = {}
    packed: set[str] = set()
    transforms: dict[str, object] = {}
    for module, entries in groups.items():
        entries.sort(key=lambda e: _SHARD_ORDER.get(e["shard_id"], 0))
        # Completeness/shape checks for merged modules.
        ids = [e["shard_id"] for e in entries]
        if module.endswith(".qkv_proj") and ids != ["q", "k", "v"]:
            continue
        if module.endswith(".gate_up_proj") and ids != [0, 1]:
            continue
        in_dims = {e["in_dim"] for e in entries}
        if len(in_dims) != 1:
            continue
        qtypes = {e["qtype"] for e in entries}
        if not qtypes <= set(NATIVE_QTYPES):
            continue
        in_dim = entries[0]["in_dim"]
        if any(in_dim % NATIVE_QTYPES[e["qtype"]][0] for e in entries):
            continue
        if any(e["qtype"] in ("Q8_0", "IQ4_NL") and in_dim % 256 for e in entries):
            continue
        shards = []
        input_perm = None
        for e in entries:
            block, type_size, qtype_id = NATIVE_QTYPES[e["qtype"]]
            row_bytes = in_dim // block * type_size
            tr = e["transform"]
            if e["name"].endswith(".ssm_out.weight"):
                # Column permutation crosses blocks: permute the input instead.
                tr = None
                input_perm = torch.argsort(layout.per_value)
            shards.append({
                "shard_id": e["shard_id"],
                "name": e["name"],
                "qtype": e["qtype"],
                "qtype_id": qtype_id,
                "rows": e["rows"],
                "row_bytes": row_bytes,
                "in_dim": in_dim,
                "block": block,
                "type_size": type_size,
            })
            transforms[e["name"]] = tr
            packed.add(e["name"])
        uniform = len(qtypes) == 1
        modules[module] = {
            "module": module,
            "uniform": uniform,
            "shards": shards,
            "input_perm": input_perm,
        }
    return {"modules": modules, "packed_tensors": packed, "transforms": transforms}


def _lm_head_spec_from_tensor(tensor) -> dict | None:
    """Describe a native-type output.weight that can stay packed."""
    qtype = tensor.tensor_type.name
    if qtype not in NATIVE_QTYPES:
        return None
    shape = [int(v) for v in tensor.shape]  # GGUF: (in_dim, out_rows)
    if len(shape) != 2:
        return None
    in_dim, rows = shape
    block, type_size, qtype_id = NATIVE_QTYPES[qtype]
    if in_dim % block:
        return None
    if qtype in ("Q8_0", "IQ4_NL") and in_dim % 256:
        return None
    n_blocks = in_dim // block
    return {
        "qtype": qtype, "qtype_id": qtype_id,
        "in_dim": in_dim, "rows": rows,
        "n_blocks": n_blocks, "block": block,
        "type_size": type_size,
        "row_bytes": n_blocks * type_size,
    }


def native_lm_head_spec(gguf_path: str, reader=None, layout=None) -> dict | None:
    """Describe a native-type output.weight that can stay packed."""
    from gguf import GGUFReader

    if reader is None:
        reader = GGUFReader(gguf_path)
    if layout is None:
        config = load_gguf_config(gguf_path)
        layout = _Qwen35Layout(config.text_config)
    for tensor in reader.tensors:
        mapped = layout.map(tensor.name)
        if mapped is None or mapped[0] != "lm_head.weight":
            continue
        return _lm_head_spec_from_tensor(tensor)
    return None


def _repack_q8_0(weight: torch.Tensor) -> torch.Tensor:
    """Q8_0 rows: per 8-block (256 weight) chunk, group d's then qs bytes.

    This preserves the row byte count while aligning each lane's 8 int8
    weights to an 8-byte load at chunk + 16 + 8*lane.
    """
    rows, row_bytes = weight.shape
    if row_bytes % (8 * 34):
        return weight
    chunks = row_bytes // (8 * 34)
    old = weight.reshape(rows, chunks, 8, 34)
    ds = old[:, :, :, :2].reshape(rows, chunks, 16)
    qs = old[:, :, :, 2:].reshape(rows, chunks, 256)
    return torch.cat([ds, qs], dim=-1).reshape(rows, chunks * 272)


def _pad_blocks(weight: torch.Tensor, src_bytes: int,
                dst_bytes: int) -> torch.Tensor:
    """Pad every K-quant block from `src_bytes` to `dst_bytes`."""
    rows, row_bytes = weight.shape
    if row_bytes % src_bytes:
        return weight
    n_blocks = row_bytes // src_bytes
    dst = torch.zeros(rows, n_blocks * dst_bytes, dtype=torch.uint8)
    dst.view(rows, n_blocks, dst_bytes)[:, :, :src_bytes] = weight.view(
        rows, n_blocks, src_bytes)
    return dst


def _repack_iq4_nl(weight: torch.Tensor) -> torch.Tensor:
    """IQ4_NL rows: per 8-block (256 weight) chunk, group d's then qs."""
    rows, row_bytes = weight.shape
    if row_bytes % (8 * 18):
        return weight
    chunks = row_bytes // (8 * 18)
    old = weight.reshape(rows, chunks, 8, 18)
    ds = old[:, :, :, :2].reshape(rows, chunks, 16)
    qs = old[:, :, :, 2:].reshape(rows, chunks, 128)
    return torch.cat([ds, qs], dim=-1).reshape(rows, chunks * 144)


def _pack_native_weight(qtype: str, weight: torch.Tensor) -> torch.Tensor:
    if qtype == "Q8_0":
        return _repack_q8_0(weight)
    if qtype == "IQ4_NL":
        return _repack_iq4_nl(weight)
    if qtype == "Q3_K":
        return _pad_blocks(weight, 110, 112)
    if qtype == "Q6_K":
        return _pad_blocks(weight, 210, 224)
    return weight


def iter_gguf_weights(gguf_path: str, use_tqdm: bool = False):
    """Yield `(kavor parameter name, torch.Tensor)` for every used GGUF tensor.

    Native-type linear tensors are yielded as raw uint8 rows (Q8_0/IQ4_NL
    repacked to lane-aligned 256-weight chunks, Q3_K/Q6_K blocks padded to
    112/224 bytes); every other tensor is dequantized to float.
    """
    from gguf import GGUFReader, dequantize

    config = load_gguf_config(gguf_path)
    layout = _Qwen35Layout(config.text_config)
    reader = GGUFReader(gguf_path)
    plan = build_native_plan(gguf_path, reader=reader, layout=layout)
    packed = plan["packed_tensors"]
    transforms = plan["transforms"]
    tensors = reader.tensors
    if use_tqdm:
        from tqdm import tqdm

        tensors = tqdm(tensors, desc="Loading GGUF weights")

    for tensor in tensors:
        mapped = layout.map(tensor.name)
        if mapped is None or mapped[0].startswith("mtp."):
            continue
        target_name, transform = mapped
        if target_name == "lm_head.weight":
            spec = _lm_head_spec_from_tensor(tensor)
            if spec is not None:
                raw = torch.from_numpy(tensor.data.copy())
                weight = _pack_native_weight(spec["qtype"], raw)
                yield target_name, weight
                continue
        if tensor.name in packed:
            # Raw GGUF blocks, already shaped (out_rows, bytes_per_row).
            weight = torch.from_numpy(tensor.data.copy())
            weight = _pack_native_weight(tensor.tensor_type.name, weight)
            tr = transforms.get(tensor.name)
            if tr is not None:
                weight = tr(weight)
            yield target_name, weight
            continue
        values = dequantize(tensor.data, tensor.tensor_type)
        if not values.flags.writeable:  # F32 tensors point straight into the mmap
            values = values.copy()
        weight = torch.from_numpy(values)
        if transform is not None:
            weight = transform(weight)
        yield target_name, weight
