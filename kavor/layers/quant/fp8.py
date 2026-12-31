import os

import torch
from torch import nn

from kavor.kernels.fp8.decode_gemm import decode_fp8_linear
from kavor.kernels.fp8.registry import Fp8LinearConfig, select_kernel
from kavor.utils.context import get_context
from kavor.layers.quant.base import (
    BlockQuantScaleParameter,
    UnquantizedLinearMethod,
    UnquantizedMoeMethod,
)


# 融合层名 → checkpoint 里的原始子模块名。
# HF 的 ``modules_to_not_convert`` 写的是原始名字(q/k/v_proj、gate/up_proj),而这里
# 把它们融合成了 qkv_proj / gate_up_proj,所以判断"这一层要不要量化"时必须按子模块名
# 回查,否则 bf16 权重会被灌进 fp8 参数里(值被静默截断)。
_PACKED_SUBMODULES = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


class Fp8BlockLinearMethod:
    """FP8 E4M3 weights with 128x128 blockwise scales.

    The backend is chosen once in ``prepare_kernel``, so forward is CUDA-graph safe.
    """

    def __init__(self, quant_config, prefix: str = ""):
        self.weight_block_size = quant_config.weight_block_size
        self.fp8_backend = quant_config.fp8_backend
        self.prefix = prefix
        self.kernel = None

    def create_weights(self, layer, input_size, output_size, weight_loader):
        block_n, block_k = self.weight_block_size
        assert output_size % block_n == 0 and input_size % block_k == 0, (
            f"FP8 weight [{output_size}, {input_size}] is not aligned to block "
            f"{self.weight_block_size}"
        )
        # Marlin needs the model dtype for its scale exponent bias and activation dtype.
        layer.orig_dtype = torch.get_default_dtype()
        
        weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn),
            requires_grad=False
        )
        weight.weight_loader = weight_loader
        layer.weight = weight
        layer.weight_block_size = self.weight_block_size
        
        # fp32 scales: one per block, and FlashInfer requires fp32.
        scale = BlockQuantScaleParameter(
            torch.empty(output_size // block_n, input_size // block_k, dtype=torch.float32),
            requires_grad=False)
        scale.weight_loader = weight_loader
        layer.register_parameter("weight_scale_inv", scale)

    def prepare_kernel(self, layer):
        """Pick a kernel and convert the layout once, after loading."""
        cfg = Fp8LinearConfig(
            n=layer.weight.shape[0],
            k=layer.weight.shape[1],
            block_n=self.weight_block_size[0],
            block_k=self.weight_block_size[1],
            input_dtype=getattr(layer, "orig_dtype", torch.get_default_dtype()),
            has_bias=getattr(layer, "bias", None) is not None,
        )
        self.kernel = select_kernel(cfg, self.fp8_backend, prefix=self.prefix)
        self.kernel.prepare(layer)

    def apply(self, layer, x, bias):
        # Lazy prepare for paths that skip loading-time setup.
        if self.kernel is None:
            self.prepare_kernel(layer)
        return self.kernel.apply(layer, x, bias)


class Mxfp8LinearMethod:
    """MXFP8 weights: E4M3 values with one uint8 E8M0 scale per 32 columns.

    Matches the NemoChonk / Mistral 5 checkpoint convention (``qscale_weight``
    with block shape [1, 32] and UE8M0 scales). Activations stay BF16.
    """

    def __init__(self, quant_config=None, prefix: str = ""):
        self.quant_config = quant_config
        self.prefix = prefix
        self.weight_block_size = (1, 32)

    def create_weights(self, layer, input_size, output_size, weight_loader):
        assert input_size % 32 == 0, (
            f"MXFP8 weight [{output_size}, {input_size}] input dim is not "
            "aligned to 32")
        layer.orig_dtype = torch.get_default_dtype()
        weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        weight.weight_loader = weight_loader
        layer.weight = weight
        layer.weight_block_size = self.weight_block_size

        scale = nn.Parameter(
            torch.empty(output_size, input_size // 32, dtype=torch.uint8),
            requires_grad=False,
        )
        scale.weight_loader = weight_loader
        layer.register_parameter("weight_scale", scale)

    def apply(self, layer, x, bias):
        from kavor.kernels.fp8.mxfp8 import mxfp8_w8a16_linear

        clamp = getattr(layer, "fused_activation_clamp", None)
        return mxfp8_w8a16_linear(
            x, layer.weight, layer.weight_scale, bias, clamp=clamp)


class Fp8BlockMoeMethod:
    """FP8 E4M3 expert weights with 128x128 blockwise scales, stacked per expert.

    ``weight_loader`` packs per-expert 2D checkpoint weights into
    ``gate_up_proj`` (E, 2*local_inter, H) and ``down_proj`` (E, H, local_inter).
    """

    def __init__(self, quant_config, prefix: str = ""):
        self.weight_block_size = quant_config.weight_block_size
        self.prefix = prefix

    def create_weights(self, layer, num_experts, local_inter, hidden_size, weight_loader):
        block_n, block_k = self.weight_block_size
        two_inter = 2 * local_inter
        assert two_inter % block_n == 0 and hidden_size % block_k == 0, (
            f"Expert gate/up weight [{two_inter}, {hidden_size}] is not aligned "
            f"to block {self.weight_block_size}"
        )
        assert hidden_size % block_n == 0 and local_inter % block_k == 0, (
            f"Expert down weight [{hidden_size}, {local_inter}] is not aligned "
            f"to block {self.weight_block_size}"
        )
        layer.orig_dtype = torch.get_default_dtype()
        layer.weight_block_size = self.weight_block_size

        if getattr(layer, "expert_offload", False):
            from kavor.engine.expert_store import (
                ExpertStore,
                create_offload_placeholder,
                plan_expert_offload,
            )
            components = [
                ("gate_up_proj", (two_inter, hidden_size), torch.float8_e4m3fn),
                ("gate_up_scale_inv",
                 (two_inter // block_n, hidden_size // block_k), torch.float32),
                ("down_proj", (hidden_size, local_inter), torch.float8_e4m3fn),
                ("down_scale_inv",
                 (hidden_size // block_n, local_inter // block_k), torch.float32),
            ]
            plan = plan_expert_offload(
                num_experts, components,
                getattr(layer, "expert_offload_config", None),
                tp_size=getattr(layer, "tp_size", 1))
            if plan is not None:
                store = ExpertStore(
                    num_experts, components,
                    pin_memory=bool(getattr(layer, "pin_host_experts", True)),
                    expert_ids=plan.offloaded_ids,
                    label=getattr(layer, "expert_label", ""),
                )
                layer.expert_store = store
                layer.expert_offload_plan = plan
                slots = plan.total_slots
                gate_up = nn.Parameter(
                    torch.empty(slots, two_inter, hidden_size,
                                dtype=torch.float8_e4m3fn),
                    requires_grad=False)
                gate_up.weight_loader = weight_loader
                layer.gate_up_proj = gate_up
                gate_up_scale = BlockQuantScaleParameter(
                    torch.empty(slots, two_inter // block_n,
                                hidden_size // block_k, dtype=torch.float32),
                    requires_grad=False)
                gate_up_scale.weight_loader = weight_loader
                layer.gate_up_scale_inv = gate_up_scale
                down = nn.Parameter(
                    torch.empty(slots, hidden_size, local_inter,
                                dtype=torch.float8_e4m3fn),
                    requires_grad=False)
                down.weight_loader = weight_loader
                layer.down_proj = down
                down_scale = BlockQuantScaleParameter(
                    torch.empty(slots, hidden_size // block_n,
                                local_inter // block_k, dtype=torch.float32),
                    requires_grad=False)
                down_scale.weight_loader = weight_loader
                layer.down_scale_inv = down_scale
                layer.expert_slot_tensors = {
                    "gate_up_proj": layer.gate_up_proj,
                    "gate_up_scale_inv": layer.gate_up_scale_inv,
                    "down_proj": layer.down_proj,
                    "down_scale_inv": layer.down_scale_inv,
                }
                return

            store = ExpertStore(
                num_experts, components,
                pin_memory=bool(getattr(layer, "pin_host_experts", True)),
                label=getattr(layer, "expert_label", ""),
            )
            layer.expert_store = store
            create_offload_placeholder(
                layer, "gate_up_proj", weight_loader, torch.float8_e4m3fn)
            create_offload_placeholder(
                layer, "gate_up_scale_inv", weight_loader, torch.float32,
                scale_parameter=True)
            create_offload_placeholder(
                layer, "down_proj", weight_loader, torch.float8_e4m3fn)
            create_offload_placeholder(
                layer, "down_scale_inv", weight_loader, torch.float32,
                scale_parameter=True)
            return

        gate_up = nn.Parameter(
            torch.empty(num_experts, two_inter, hidden_size, dtype=torch.float8_e4m3fn), 
            requires_grad=False
        )
        gate_up.weight_loader = weight_loader
        layer.gate_up_proj = gate_up
        
        gate_up_scale = BlockQuantScaleParameter(
            torch.empty(num_experts, two_inter // block_n, hidden_size // block_k,
            dtype=torch.float32),
            requires_grad=False
        )
        gate_up_scale.weight_loader = weight_loader
        layer.gate_up_scale_inv = gate_up_scale

        down = nn.Parameter(
            torch.empty(num_experts, hidden_size, local_inter,
                        dtype=torch.float8_e4m3fn),
            requires_grad=False)
        down.weight_loader = weight_loader
        layer.down_proj = down
        
        down_scale = BlockQuantScaleParameter(
            torch.empty(num_experts, hidden_size // block_n, local_inter // block_k,
                        dtype=torch.float32),
            requires_grad=False)
        down_scale.weight_loader = weight_loader
        layer.down_scale_inv = down_scale

    def prepare_kernel(self, layer):
        from kavor.utils.logger import logger

        store = getattr(layer, "expert_store", None)
        if store is not None:
            plan = getattr(layer, "expert_offload_plan", None)
            placement = (f", resident={plan.num_resident}, "
                         f"cache_slots={plan.cache_slots}" if plan is not None else "")
            logger.debug(
                "%sFP8 MoE experts (offload%s): %s",
                f"{self.prefix}: " if self.prefix else "",
                placement, store.summary())
            return
        logger.debug(
            "%sFP8 MoE experts: E=%d gate_up=%s down=%s",
            f"{self.prefix}: " if self.prefix else "",
            layer.gate_up_proj.shape[0],
            tuple(layer.gate_up_proj.shape), tuple(layer.down_proj.shape)
        )

    def apply(self, layer, x, topk_ids, topk_weights,
              shared=None, shared_gate=None, wait_event=None):
        if getattr(layer, "expert_store", None) is not None:
            cache = getattr(layer, "expert_cache", None)
            if cache is None:
                raise RuntimeError(
                    "MoE expert offload is enabled but the GPU expert cache "
                    "was not initialized; call setup_expert_offload(model, config) "
                    "after loading weights and before the KV cache is allocated")
            from kavor.kernels.moe import fused_moe_offload

            return fused_moe_offload(
                cache, x, topk_ids, topk_weights,
                shared, shared_gate, wait_event)

        from kavor.kernels.moe import fused_moe

        return fused_moe(
            x, topk_ids, topk_weights,
            layer.gate_up_proj, layer.gate_up_scale_inv,
            layer.down_proj, layer.down_scale_inv,
            shared, shared_gate, wait_event)


class Fp8Config:
    """Parsed HF FP8 config; decides per module prefix whether to quantize."""

    def __init__(
        self, 
        weight_block_size, 
        modules_to_not_convert,
        fp8_backend="auto", 
        activation_scheme=None,
        is_mxfp8: bool = False,
    ):
        from kavor.kernels.fp8.registry import BACKENDS

        self.weight_block_size = tuple(weight_block_size)
        self.modules_to_not_convert = list(modules_to_not_convert or [])
        assert fp8_backend in BACKENDS, (
            f"fp8_backend must be one of {', '.join(BACKENDS)}, got {fp8_backend!r}")
        self.fp8_backend = fp8_backend
        # Only recorded for logs; ``fp8_backend`` picks the actual route.
        self.activation_scheme = activation_scheme
        self.is_mxfp8 = is_mxfp8

    @classmethod
    def from_config(cls, quantization_config: dict | None, fp8_backend: str = "auto"):
        if not quantization_config:
            return None
        method = quantization_config.get("quant_method")
        if method == "mxfp8":
            block_size = tuple(
                quantization_config.get("weight_block_size", (1, 32)))
            assert block_size == (1, 32), (
                f"only 1x32 MXFP8 blocks are supported, got {block_size}")
            return cls(
                block_size, quantization_config.get("modules_to_not_convert"),
                fp8_backend, quantization_config.get("activation_scheme"),
                is_mxfp8=True)
        assert method == "fp8", f"only fp8 quantization is implemented, got {method!r}"
        # 有些 FP8 checkpoint(Qwen4 这一版)不带 fmt 字段,缺省就是 e4m3
        assert quantization_config.get("fmt", "e4m3") == "e4m3", "only e4m3 is supported"
        block_size = tuple(quantization_config["weight_block_size"])
        assert block_size == (128, 128), f"only 128x128 blocks are supported, got {block_size}"
        return cls(block_size, quantization_config.get("modules_to_not_convert"),
                   fp8_backend, quantization_config.get("activation_scheme"))

    def is_layer_skipped(self, prefix: str) -> bool:
        """Matches full paths (model.layers.0.xxx) or leaf names (xxx); unmatched layers are quantized."""
        def listed(name: str) -> bool:
            return any(name == entry or name.endswith(f".{entry}")
                       for entry in self.modules_to_not_convert)

        if listed(prefix):
            return True
        # 融合层(qkv_proj / gate_up_proj)要按 checkpoint 里的原始子模块名再查一遍
        head, _, leaf = prefix.rpartition(".")
        return any(
            listed(f"{head}.{part}" if head else part)
            for part in _PACKED_SUBMODULES.get(leaf, ())
        )

    def get_linear_method(self, prefix: str):
        if self.is_layer_skipped(prefix):
            return UnquantizedLinearMethod()
        if self.is_mxfp8:
            return Mxfp8LinearMethod(self, prefix=prefix)
        return Fp8BlockLinearMethod(self, prefix=prefix)

    def get_moe_method(self, prefix: str):
        if self.is_layer_skipped(prefix):
            return UnquantizedMoeMethod()
        if self.is_mxfp8:
            raise NotImplementedError(
                "MXFP8 config is for dense linears only; MoE experts are "
                "handled by the model")
        return Fp8BlockMoeMethod(self, prefix=prefix)

# ---------------------------------------------------------------------------
# Decode-time INT8 copies for dense BF16 linears
# ---------------------------------------------------------------------------

class DecodeInt8LinearMethod:
    """Wraps an UnquantizedLinearMethod with an INT8 decode copy.

    Prefill stays on the original BF16 weights (cuBLAS, low launch overhead);
    decode (``is_prefill=False``, M <= 64) uses the INT8 copy, halving weight
    bandwidth. The original BF16 weight is kept on the module.
    """

    def __init__(self, inner):
        self.inner = inner

    def apply(self, layer, x, bias):
        weight = getattr(layer, "_decode_fp8_weight", None)
        use = (weight is not None and x.is_cuda and x.shape[0] <= 64
               and not get_context().is_prefill)
        if use:
            return decode_fp8_linear(x, weight, layer._decode_fp8_scale, bias)
        return self.inner.apply(layer, x, bias)


def quantize_weight_blocks_int8(weight: torch.Tensor, chunk_rows: int = 1024):
    """Quantize a 2D bf16 weight to symmetric INT8 with 128x128 block scales.

    Returns (int8_weight [N, K] contiguous, scale [N/128, K/128] fp32) with
    dequant weight = q * scale, scale = block_amax / 127.
    """
    n, k = weight.shape
    assert n % 128 == 0 and k % 128 == 0, (n, k)
    w = weight.detach()
    q = torch.empty((n, k), dtype=torch.int8, device=w.device)
    scale = torch.empty((n // 128, k // 128), dtype=torch.float32, device=w.device)
    for n0 in range(0, n, chunk_rows):
        rows = min(chunk_rows, n - n0)
        wf = w[n0:n0 + rows].float().view(rows // 128, 128, k // 128, 128)
        amax = wf.abs().amax(dim=(1, 3)).clamp_min(1e-12)
        s = amax / 127.0
        qb = torch.round(wf / s[:, None, :, None]).clamp(-127.0, 127.0)
        q[n0:n0 + rows] = qb.to(torch.int8).view(rows, k)
        scale[n0 // 128:n0 // 128 + rows // 128] = s
    return q, scale


def _decode_fp8_enabled() -> bool:
    if os.environ.get("KAVOR_DECODE_FP8") == "0":
        return False
    return os.environ.get("KAVOR_DECODE_INT8", "1") not in ("", "0")


def _decode_fp8_scope() -> tuple[str, str]:
    # Optional targeted quantisation for experiments: ONLY/SKIP substring lists.
    only = os.environ.get("KAVOR_DECODE_FP8_ONLY", "")
    skip = os.environ.get("KAVOR_DECODE_FP8_SKIP", "")
    return only, skip


def enable_decode_fp8(model: nn.Module, *, force: bool = False,
                      min_n: int = 1024) -> None:
    """Attach decode-only INT8 copies to eligible dense linear layers + lm_head."""
    if not _decode_fp8_enabled() or not torch.cuda.is_available():
        return
    if getattr(model, "disable_decode_fp8", False) and not force:
        return
    from kavor.layers.quant.base import UnquantizedLinearMethod

    only, skip = _decode_fp8_scope()
    with torch.no_grad():
        for name, module in model.named_modules():
            method = getattr(module, "quant_method", None)
            if not isinstance(method, UnquantizedLinearMethod):
                continue
            if "hyper_connection" in name:
                continue
            if only and not any(tok in name for tok in only.split(",")):
                continue
            if skip and any(tok in name for tok in skip.split(",")):
                continue
            weight = getattr(module, "weight", None)
            if not isinstance(weight, nn.Parameter) or weight.dim() != 2:
                continue
            n, k = weight.shape
            if (n % 128 or k % 128 or n < min_n
                    or weight.dtype != torch.bfloat16):
                continue
            q, scale = quantize_weight_blocks_int8(weight)
            module._decode_fp8_weight = q
            module._decode_fp8_scale = scale
            module.quant_method = DecodeInt8LinearMethod(method)
        # Fuse each GDN block's already-quantized qkv+z projections into one
        # INT8 GEMM, and optionally merge its two BF16 gate projections (a/b)
        # into one BF16 linear.  Both keep the exact arithmetic path of the
        # original per-projection calls (verified bitwise) while cutting
        # launches and improving weight-streaming efficiency on Hopper.
        disable_gdn_fuse = os.environ.get("KAVOR_DISABLE_FUSED_GDN", "") not in ("", "0")
        for name, module in model.named_modules():
            if disable_gdn_fuse:
                break
            if not all(hasattr(module, attr) for attr in (
                    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")):
                continue
            if not all(hasattr(module, attr) for attr in (
                    "conv_dim", "value_dim", "num_v_heads", "decode")):
                continue
            if only and not any(tok in name for tok in only.split(",")):
                continue
            if skip and any(tok in name for tok in skip.split(",")):
                continue
            qkv_z = [module.in_proj_qkv, module.in_proj_z]
            a_b = [module.in_proj_a, module.in_proj_b]
            if any(getattr(sub, "bias", None) is not None for sub in qkv_z + a_b):
                continue
            parts = []
            ok = True
            for sub in qkv_z:
                w = getattr(sub, "_decode_fp8_weight", None)
                sc = getattr(sub, "_decode_fp8_scale", None)
                if w is None or sc is None:
                    ok = False
                    break
                rows = int(sub.weight.shape[0])
                parts.append((w, sc, rows))
            if ok:
                fused_w = torch.cat([p[0] for p in parts], dim=0).contiguous()
                fused_s = torch.cat([p[1] for p in parts], dim=0).contiguous()
                widths = tuple(p[2] for p in parts)
                module._fused_decode_proj = (fused_w, fused_s, widths, widths)
                for sub in qkv_z:
                    if hasattr(sub, "_decode_fp8_weight"):
                        delattr(sub, "_decode_fp8_weight")
                    if hasattr(sub, "_decode_fp8_scale"):
                        delattr(sub, "_decode_fp8_scale")
            wa = getattr(module.in_proj_a, "weight", None)
            wb = getattr(module.in_proj_b, "weight", None)
            if (isinstance(wa, nn.Parameter) and isinstance(wb, nn.Parameter)
                    and wa.dim() == 2 and wb.dim() == 2
                    and wa.shape[1] == wb.shape[1]
                    and wa.dtype == torch.bfloat16 and wb.dtype == torch.bfloat16):
                module._fused_decode_ab = torch.cat([wa.detach(), wb.detach()],
                                                    dim=0).contiguous()
                module._fused_decode_ab_widths = (
                    int(wa.shape[0]), int(wb.shape[0]))
        # Fuse PLE key/value projections into one INT8 GEMM.
        disable_ple_fuse = os.environ.get("KAVOR_DISABLE_PLE_FUSED", "") not in ("", "0")
        for name, module in model.named_modules():
            if disable_ple_fuse:
                break
            key_proj = getattr(module, "key_proj", None)
            value_proj = getattr(module, "value_proj", None)
            if key_proj is None or value_proj is None:
                continue
            if not (hasattr(module, "norm_key") and hasattr(module, "norm_query")
                    and hasattr(module, "hc_count")):
                continue
            if only and not any(tok in name for tok in only.split(",")):
                continue
            if skip and any(tok in name for tok in skip.split(",")):
                continue
            if (getattr(key_proj, "bias", None) is not None
                    or getattr(value_proj, "bias", None) is not None):
                continue
            parts = []
            ok = True
            for sub in (key_proj, value_proj):
                w = getattr(sub, "_decode_fp8_weight", None)
                sc = getattr(sub, "_decode_fp8_scale", None)
                if w is None or sc is None:
                    ok = False
                    break
                parts.append((w, sc, int(sub.weight.shape[0])))
            if ok:
                fused_w = torch.cat([p[0] for p in parts], dim=0).contiguous()
                fused_s = torch.cat([p[1] for p in parts], dim=0).contiguous()
                widths = tuple(p[2] for p in parts)
                module._fused_decode_kv = (fused_w, fused_s, widths)
                for sub in (key_proj, value_proj):
                    if hasattr(sub, "_decode_fp8_weight"):
                        delattr(sub, "_decode_fp8_weight")
                    if hasattr(sub, "_decode_fp8_scale"):
                        delattr(sub, "_decode_fp8_scale")
        # HC (hyper-connection) fused decode path reads raw replicated weights;
        # attach per-row INT8 copies for the small-batch fused kernels.
        def _quantize_rows(w):
            wf = w.detach().float()
            s = (wf.abs().amax(dim=1).clamp_min(1e-12) / 127.0).contiguous()
            q = torch.round(wf / s[:, None]).clamp(-127.0, 127.0).to(torch.int8).contiguous()
            return q, s
        for name, module in model.named_modules():
            down = getattr(module, "input_mix_weight_down", None)
            up = getattr(module, "input_mix_weight_up", None)
            if (down is None or up is None
                    or not hasattr(down, "weight") or not hasattr(up, "weight")):
                continue
            if only and not any(tok in name for tok in only.split(",")):
                continue
            if skip and any(tok in name for tok in skip.split(",")):
                continue
            wd, wu = down.weight, up.weight
            if wd.dtype != torch.bfloat16 or wu.dtype != torch.bfloat16:
                continue
            qd, sd = _quantize_rows(wd)
            qu, su = _quantize_rows(wu)
            module._int8_down_weight = qd
            module._int8_down_scale = sd
            module._int8_up_weight = qu
            module._int8_up_scale = su
        # Output head (VocabParallelEmbedding subclass, not a LinearBase).
        head = getattr(model, "lm_head", None)
        if (head is not None and not (only and "lm_head" not in only.split(","))
                and not (skip and "lm_head" in skip.split(","))
                and hasattr(head, "weight")
                and isinstance(head.weight, nn.Parameter)
                and head.weight.dim() == 2):
            n, k = head.weight.shape
            if n % 128 == 0 and k % 128 == 0 and head.weight.dtype == torch.bfloat16:
                q, scale = quantize_weight_blocks_int8(head.weight)
                head._fp8_weight = q
                head._fp8_scale = scale
