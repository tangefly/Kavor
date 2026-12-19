import torch
import torch.nn.functional as F
from torch import nn


class BlockQuantScaleParameter(nn.Parameter):
    """Marker type for 128x128 blockwise weight scales.

    ``weight_loader`` uses ``isinstance`` to tell scale params from weights and
    convert an element-sized shard into the corresponding block-sized shard.
    """


class UnquantizedLinearMethod:
    """Unquantized linear: weights in their default dtype, computed with ``F.linear``."""

    def create_weights(self, layer, input_size, output_size, weight_loader):
        weight = nn.Parameter(torch.empty(output_size, input_size))
        weight.weight_loader = weight_loader
        layer.weight = weight

    def apply(self, layer, x, bias):
        return F.linear(x, layer.weight, bias)


class UnquantizedMoeMethod:
    """Unquantized MoE experts, stored as per-expert stacked 3D bf16 weights.

    ``gate_up_proj`` is ``(E, 2 * local_inter, H)`` with gate first and up
    second; ``down_proj`` is ``(E, H, local_inter)``. ``local_inter`` is
    already sharded by TP.
    """

    def create_weights(self, layer, num_experts, local_inter, hidden_size, weight_loader):
        if getattr(layer, "expert_offload", False):
            from kavor.engine.expert_store import (
                ExpertStore,
                create_offload_placeholder,
                plan_expert_offload,
            )
            dtype = torch.get_default_dtype()
            components = [
                ("gate_up_proj", (2 * local_inter, hidden_size), dtype),
                ("down_proj", (hidden_size, local_inter), dtype),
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
                    torch.empty(slots, 2 * local_inter, hidden_size, dtype=dtype),
                    requires_grad=False)
                gate_up.weight_loader = weight_loader
                layer.gate_up_proj = gate_up
                down = nn.Parameter(
                    torch.empty(slots, hidden_size, local_inter, dtype=dtype),
                    requires_grad=False)
                down.weight_loader = weight_loader
                layer.down_proj = down
                layer.register_parameter("gate_up_scale_inv", None)
                layer.register_parameter("down_scale_inv", None)
                layer.expert_slot_tensors = {
                    "gate_up_proj": layer.gate_up_proj,
                    "down_proj": layer.down_proj,
                }
                return

            store = ExpertStore(
                num_experts, components,
                pin_memory=bool(getattr(layer, "pin_host_experts", True)),
                label=getattr(layer, "expert_label", ""),
            )
            layer.expert_store = store
            create_offload_placeholder(layer, "gate_up_proj", weight_loader, dtype)
            create_offload_placeholder(layer, "down_proj", weight_loader, dtype)
            # Same interface as quantized methods: no scales here.
            layer.register_parameter("gate_up_scale_inv", None)
            layer.register_parameter("down_scale_inv", None)
            return

        gate_up = nn.Parameter(
            torch.empty(num_experts, 2 * local_inter, hidden_size))
        gate_up.weight_loader = weight_loader
        layer.gate_up_proj = gate_up
        down = nn.Parameter(torch.empty(num_experts, hidden_size, local_inter))
        down.weight_loader = weight_loader
        layer.down_proj = down
        # Same interface as quantized methods: no scales here, so the kernel is
        # selected by passing None below.
        layer.register_parameter("gate_up_scale_inv", None)
        layer.register_parameter("down_scale_inv", None)

    def prepare_kernel(self, layer):
        store = getattr(layer, "expert_store", None)
        if store is not None:
            from kavor.utils.logger import logger

            logger.debug("Unquantized MoE experts (offload): %s", store.summary())

    def apply(self, layer, x, topk_ids, topk_weights,
              shared=None, shared_gate=None, wait_event=None):
        if getattr(layer, "expert_store", None) is not None:
            cache = getattr(layer, "expert_cache", None)
            if cache is None:
                raise RuntimeError(
                    "MoE expert offload is enabled but the GPU expert cache "
                    "was not initialized; call setup_expert_offload(model, config)")
            from kavor.kernels.moe import fused_moe_offload

            return fused_moe_offload(
                cache, x, topk_ids, topk_weights,
                shared, shared_gate, wait_event)

        from kavor.kernels.moe import fused_moe

        return fused_moe(
            x, topk_ids, topk_weights,
            layer.gate_up_proj, None, layer.down_proj, None,
            shared, shared_gate, wait_event)
