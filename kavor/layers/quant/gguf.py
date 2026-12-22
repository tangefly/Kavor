"""GGUF quantized linear layers.

* ``GgufLinearMethod``: native packed GGUF weights (IQ1_S / IQ1_M / IQ2_XXS /
  IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_K / Q3_K / Q4_K /
  Q5_K / Q6_K / Q8_0) decoded inside CUDA kernels; decode uses W1.5A8 dp4a
  integer dot products, prefill dequantizes to a scratch buffer once. Supports
  uniform and mixed-shard merged modules.
* ``GgufFp8LinearMethod``: fallback for modules with unsupported quant types:
  dequantized bf16 weights are converted once to FP8 128x128 blockwise and use
  Kavor's existing W8A16 kernels.
"""

import os

import torch
from torch import nn

from kavor.kernels.gguf_native import (
    ensure_gguf_scratch,
    gemv_dp4a,
    gemv_dp4a_batched,
    gguf_linear,
    quant_q8,
    warm_gguf_ops,
)
from kavor.layers.quant.base import (
    BlockQuantScaleParameter,
    UnquantizedLinearMethod,
    UnquantizedMoeMethod,
)

# One-entry cache so linear projections sharing the same activation tensor
# (in_proj_qkv / in_proj_z / in_proj_a / in_proj_b) quantize it once.
_Q8_CACHE = [None, None, None, None]  # x, xq, xs, (ptr, version)


def _quant_q8_shared(x: torch.Tensor):
    entry = _Q8_CACHE
    key = (x.data_ptr(), tuple(x.shape), tuple(x.stride()), x.dtype)
    if entry[3] == key:
        return entry[1], entry[2]
    xq, xs = quant_q8(x)
    entry[0] = x  # keep storage alive so data_ptr cannot be recycled
    entry[1] = xq
    entry[2] = xs
    entry[3] = key
    return xq, xs


class _GgufNativeKernel:
    def __init__(self, name: str, scheme: str):
        self.name = name
        self.scheme = scheme


class _GgufFp8Kernel:
    name = "gguf_fp8"
    scheme = "W8A16"


class _GgufBf16Kernel:
    name = "gguf_bf16"
    scheme = "W16A16"


class GgufLinearMethod:
    """Native packed GGUF weights decoded by the CUDA GEMV/dequant kernels."""

    def __init__(self, spec: dict, prefix: str = ""):
        self.spec = spec
        self.prefix = prefix
        self.kernel = None
        self.uniform = bool(spec["uniform"])
        self.shards = spec["shards"]

    def create_weights(self, layer, input_size, output_size, weight_loader):
        import torch.distributed as dist

        if self.uniform:
            sh = self.shards[0]
            assert input_size % sh["block"] == 0, (
                f"GGUF {sh['qtype']} input_size {input_size} "
                f"is not a multiple of {sh['block']}")
            row_bytes = input_size // sh["block"] * sh["type_size"]
            weight = nn.Parameter(
                torch.empty(output_size, row_bytes, dtype=torch.uint8),
                requires_grad=False,
            )
            weight.weight_loader = weight_loader
            layer.weight = weight
            layer.gguf_uniform = True
            layer.gguf_shards = [{
                "offset": 0, "rows": output_size, "row_bytes": row_bytes,
                "block": sh["block"], "type_size": sh["type_size"],
                "qtype": sh["qtype"], "qtype_id": sh["qtype_id"],
                "n_blocks": sh["in_dim"] // sh["block"],
            }]
        else:
            tp = dist.get_world_size() if dist.is_initialized() else 1
            rank = dist.get_rank() if dist.is_initialized() else 0
            slots = []
            slot_map = {}
            offset = 0
            for sh in self.shards:
                assert sh["rows"] % tp == 0
                local_rows = sh["rows"] // tp
                rb = sh["row_bytes"]
                nbytes = local_rows * rb
                slot = {
                    "offset": offset, "rows": local_rows, "row_bytes": rb,
                    "block": sh["block"], "type_size": sh["type_size"],
                    "qtype": sh["qtype"], "qtype_id": sh["qtype_id"],
                    "n_blocks": sh["in_dim"] // sh["block"],
                }
                slots.append(slot)
                slot_map[sh["shard_id"]] = slot
                offset += nbytes
            weight = nn.Parameter(
                torch.empty(offset, dtype=torch.uint8), requires_grad=False)

            def _loader(param, loaded_weight, shard_id, _slots=slot_map,
                        _tp=tp, _rank=rank):
                slot = _slots[shard_id]
                if _tp > 1:
                    loaded_weight = loaded_weight.chunk(_tp, 0)[_rank]
                assert tuple(loaded_weight.shape) == (slot["rows"], slot["row_bytes"]), (
                    tuple(loaded_weight.shape), slot)
                n = slot["rows"] * slot["row_bytes"]
                param.data[slot["offset"]:slot["offset"] + n].view(
                    slot["rows"], slot["row_bytes"]).copy_(loaded_weight)

            weight.weight_loader = _loader
            layer.weight = weight
            layer.gguf_uniform = False
            layer.gguf_shards = slots
        if self.spec.get("input_perm") is not None:
            layer.gguf_input_perm = self.spec["input_perm"]

    def prepare_kernel(self, layer):
        if warm_gguf_ops() is None:
            raise RuntimeError(
                "GGUF native CUDA kernels are unavailable (need CUDA + nvcc)")
        shards = layer.gguf_shards
        qtypes = sorted({sh["qtype"] for sh in shards})
        name = "gguf_" + ("+".join(q.lower() for q in qtypes))
        bits = max(sh["type_size"] * 8.0 / sh["block"] for sh in shards)
        self.kernel = _GgufNativeKernel(name, f"W{bits:.2f}A16")
        max_elems = 0
        for sh in shards:
            k = sh["row_bytes"] // sh["type_size"] * sh["block"]
            max_elems = max(max_elems, sh["rows"] * k)
        ensure_gguf_scratch(layer.weight.device, max_elems)

    def apply(self, layer, x: torch.Tensor, bias) -> torch.Tensor:
        if self.kernel is None:
            self.prepare_kernel(layer)
        perm = getattr(layer, "gguf_input_perm", None)
        shards = layer.gguf_shards
        sh0 = shards[0]
        k = sh0["row_bytes"] // sh0["type_size"] * sh0["block"]
        out_shape = x.shape[:-1]
        x2 = x.reshape(-1, k)
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        m = x2.shape[0]
        use_batched = 1 < m <= 8
        if m == 1:
            if perm is not None and perm.numel() == k:
                if perm.device != x2.device:
                    perm = perm.to(x2.device)
                xq, xs = quant_q8(x2, perm)
            else:
                xq, xs = _quant_q8_shared(x2)
        else:
            if perm is not None:
                x2 = x2.index_select(-1, perm.to(x2.device))
                if not x2.is_contiguous():
                    x2 = x2.contiguous()
            if use_batched:
                xq, xs = quant_q8(x2)
        if layer.gguf_uniform:
            if m == 1:
                y = gemv_dp4a(xq, xs, layer.weight, sh0["qtype_id"], bias)
            elif use_batched:
                y = gemv_dp4a_batched(
                    xq, xs, layer.weight, sh0["qtype_id"], bias, m)
            else:
                y = gguf_linear(
                    x2, layer.weight, bias, sh0["block"], sh0["type_size"],
                    sh0["qtype_id"], m)
            n = layer.weight.shape[0]
        else:
            ys = []
            for sh in shards:
                off, rows, rb = sh["offset"], sh["rows"], sh["row_bytes"]
                w2d = layer.weight[off:off + rows * rb].view(rows, rb)
                if m == 1:
                    ys.append(gemv_dp4a(xq, xs, w2d, sh["qtype_id"], None))
                elif use_batched:
                    ys.append(gemv_dp4a_batched(
                        xq, xs, w2d, sh["qtype_id"], None, m))
                else:
                    ys.append(gguf_linear(
                        x2, w2d, None, sh["block"], sh["type_size"],
                        sh["qtype_id"], m))
            y = torch.cat(ys, dim=1)
            if bias is not None:
                y = y + bias
            n = y.shape[1]
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y.reshape(*out_shape, n)


def quantize_bf16_to_fp8_blockwise(weight: torch.Tensor, chunk_rows: int = 1024):
    """bf16 [N, K] -> FP8 e4m3 [N, K] + fp32 scale [N/128, K/128] (128x128 blocks).

    Follows Kavor's FP8 checkpoint convention: weight = fp8 * weight_scale_inv.
    """
    n, k = weight.shape
    assert n % 128 == 0 and k % 128 == 0, (n, k)
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty(
        (n // 128, k // 128), dtype=torch.float32, device=weight.device)
    for n0 in range(0, n, chunk_rows):
        rows = min(chunk_rows, n - n0)
        wf = weight[n0:n0 + rows].float().view(rows // 128, 128, k // 128, 128)
        amax = wf.abs().amax(dim=(1, 3)).clamp_min(1e-12)
        s = amax / 448.0
        qb = (wf / s[:, None, :, None]).clamp(-448.0, 448.0)
        q[n0:n0 + rows] = qb.to(torch.float8_e4m3fn).view(rows, k)
        scale[n0 // 128:n0 // 128 + rows // 128] = s
    return q, scale


class GgufFp8LinearMethod:
    """Fallback for unsupported quant types: bf16 -> FP8 blockwise + W8A16 kernels."""

    def __init__(self, prefix: str = ""):
        self.prefix = prefix
        self.kernel = None
        self._inner = UnquantizedLinearMethod()
        self._is_fp8 = False

    def create_weights(self, layer, input_size, output_size, weight_loader):
        self._inner.create_weights(layer, input_size, output_size, weight_loader)

    def prepare_kernel(self, layer):
        w = layer.weight
        if (w.dtype != torch.bfloat16 or w.dim() != 2
                or w.shape[0] % 128 or w.shape[1] % 128):
            self.kernel = _GgufBf16Kernel()
            self._is_fp8 = False
            return
        q, scale = quantize_bf16_to_fp8_blockwise(w)
        old = layer.weight
        weight = nn.Parameter(q, requires_grad=False)
        if hasattr(old, "weight_loader"):
            weight.weight_loader = old.weight_loader
        layer.weight = weight
        layer.weight_block_size = (128, 128)
        layer.orig_dtype = torch.bfloat16
        layer.register_parameter(
            "weight_scale_inv",
            BlockQuantScaleParameter(scale, requires_grad=False),
        )
        from kavor.kernels.fp8.registry import Fp8LinearConfig, select_kernel
        cfg = Fp8LinearConfig(
            n=w.shape[0], k=w.shape[1], block_n=128, block_k=128,
            input_dtype=torch.bfloat16,
            has_bias=getattr(layer, "bias", None) is not None,
        )
        self.kernel = select_kernel(cfg, "auto", prefix=self.prefix)
        self.kernel.prepare(layer)
        self._is_fp8 = True

    def apply(self, layer, x: torch.Tensor, bias):
        if self.kernel is None:
            self.prepare_kernel(layer)
        if self._is_fp8:
            return self.kernel.apply(layer, x, bias)
        return self._inner.apply(layer, x, bias)


class GgufQuantConfig:
    """Per-module plan: native packed layers, FP8 fallback, or bf16."""

    def __init__(self, modules: dict, residual_fp8: bool = True):
        self.modules = dict(modules)
        self.residual_fp8 = residual_fp8

    @classmethod
    def from_gguf(cls, gguf_path: str, config=None):
        from kavor.models.gguf_loader import build_native_plan
        plan = build_native_plan(gguf_path)
        residual_fp8 = os.environ.get("KAVOR_GGUF_RESIDUAL_BF16", "") in ("", "0")
        return cls(plan["modules"], residual_fp8=residual_fp8)

    def _plan_fits_tp(self, spec: dict) -> bool:
        import torch.distributed as dist
        tp = dist.get_world_size() if dist.is_initialized() else 1
        if tp == 1:
            return True
        if spec.get("input_perm") is not None:
            return False
        for sh in spec["shards"]:
            if sh["rows"] % tp or (sh["in_dim"] // tp) % sh["block"]:
                return False
        return True

    def get_linear_method(self, prefix: str):
        spec = self.modules.get(prefix)
        if spec is not None and self._plan_fits_tp(spec):
            return GgufLinearMethod(spec, prefix=prefix)
        if self.residual_fp8:
            return GgufFp8LinearMethod(prefix=prefix)
        return UnquantizedLinearMethod()

    def get_moe_method(self, prefix: str):
        return UnquantizedMoeMethod()

    def finalize_model(self, model):
        """Attach an INT8 decode copy of a non-native (bf16) lm_head."""
        head = getattr(model, "lm_head", None)
        weight = getattr(head, "weight", None)
        if (not isinstance(weight, nn.Parameter) or weight.dim() != 2
                or weight.dtype != torch.bfloat16
                or weight.shape[0] % 128 or weight.shape[1] % 128):
            return
        from kavor.layers.quant.fp8 import quantize_weight_blocks_int8
        q, scale = quantize_weight_blocks_int8(weight)
        head._fp8_weight = q
        head._fp8_scale = scale
