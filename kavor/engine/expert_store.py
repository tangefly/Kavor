"""Host-side MoE expert store and GPU expert slot cache (P0/P1).

The store keeps every routed expert as one aligned host-memory blob.  The cache
owns a fixed number of GPU slots per layer and swaps experts into those slots on
demand.  All *compute* still happens on the GPU (swap-only P1); P2 will add CPU
execution of the same host blobs.

Layout of one host blob (offsets are byte-aligned):

    [ gate_up_proj | gate_up_scale | down_proj | down_scale | padding ... ]

Every expert starts at a page-aligned offset and every component at a 256-byte
aligned offset so a component view can be copied with a regular tensor copy.
"""

from __future__ import annotations

import contextlib
import heapq
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import torch
from torch import nn

from kavor.utils.logger import logger

COMPONENT_ALIGN_BYTES = 256
EXPERT_ALIGN_BYTES = 4096

_ROUTE_COPY_STREAMS: dict[int, torch.cuda.Stream] = {}


_EXPERT_COPY_STREAMS: dict[int, torch.cuda.Stream] = {}


def _expert_copy_stream(device_index: int) -> torch.cuda.Stream:
    stream = _EXPERT_COPY_STREAMS.get(device_index)
    if stream is None:
        stream = torch.cuda.Stream(device=device_index)
        _EXPERT_COPY_STREAMS[device_index] = stream
    return stream


_GPU_EXCHANGE_STAGING: dict[tuple, dict[str, torch.Tensor]] = {}


def _exchange_staging(device: torch.device,
                      specs: Mapping[str, ExpertComponentSpec],
                      ) -> dict[str, torch.Tensor]:
    """One shared GPU staging buffer set per device/layout for async exchanges."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, tuple(
        (name, tuple(spec.shape), str(spec.dtype))
        for name, spec in specs.items()))
    staging = _GPU_EXCHANGE_STAGING.get(key)
    if staging is None:
        staging = {
            name: torch.empty(
                spec.shape, dtype=spec.dtype, device=f"cuda:{idx}")
            for name, spec in specs.items()
        }
        _GPU_EXCHANGE_STAGING[key] = staging
    return staging


def _route_copy_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _ROUTE_COPY_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _ROUTE_COPY_STREAMS[idx] = stream
    return stream


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class ExpertComponentSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= int(dim)
        return n

    @property
    def nbytes(self) -> int:
        itemsize = torch.empty((), dtype=self.dtype).element_size()
        return self.numel * itemsize


def _layout_components(
    components: Sequence[tuple[str, Sequence[int], torch.dtype]],
    component_align: int = COMPONENT_ALIGN_BYTES,
    expert_align: int = EXPERT_ALIGN_BYTES,
) -> tuple[dict[str, ExpertComponentSpec], dict[str, int], int, int]:
    specs: dict[str, ExpertComponentSpec] = {}
    offsets: dict[str, int] = {}
    offset = 0
    for name, shape, dtype in components:
        spec = ExpertComponentSpec(name, tuple(int(d) for d in shape), dtype)
        offset = _align_up(offset, component_align)
        specs[name] = spec
        offsets[name] = offset
        offset += spec.nbytes
    return specs, offsets, offset, _align_up(offset, expert_align)


@dataclass(frozen=True)
class ExpertOffloadPlan:
    """Per-layer placement plan: resident GPU experts + host-offloaded experts."""

    num_experts: int
    num_resident: int
    num_offloaded: int
    cache_slots: int
    total_slots: int
    offloaded_ids: tuple[int, ...]
    resident_ids: tuple[int, ...] = ()
    preload_ids: tuple[int, ...] = ()


class ExpertStore:
    """Host storage for one MoE layer's expert subset.

    With ``expert_ids`` only the listed logical expert ids are stored (used by
    partial offload, where the other experts stay resident on the GPU).  The
    default stores every expert ``0 .. num_experts-1``.
    """

    def __init__(
        self,
        num_experts: int,
        components: Sequence[tuple[str, Sequence[int], torch.dtype]],
        *,
        pin_memory: bool = True,
        expert_ids: Sequence[int] | None = None,
        label: str = "",
        component_align: int = COMPONENT_ALIGN_BYTES,
        expert_align: int = EXPERT_ALIGN_BYTES,
    ):
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        self.num_experts = int(num_experts)
        self.label = label
        (self.specs, self._offsets, self.expert_bytes,
         self.expert_blob_bytes) = _layout_components(
            components, component_align, expert_align)
        self._component_align = component_align
        self._expert_align = expert_align
        if expert_ids is None:
            expert_ids = range(self.num_experts)
        self.expert_ids = tuple(int(e) for e in expert_ids)
        self._host_index = [-1] * self.num_experts
        for idx, expert in enumerate(self.expert_ids):
            if not 0 <= expert < self.num_experts:
                raise ValueError(
                    f"expert id {expert} out of range for store with "
                    f"{self.num_experts} experts")
            if self._host_index[expert] != -1:
                raise ValueError(f"duplicate expert id {expert} in expert_ids")
            self._host_index[expert] = idx
        self.num_stored = len(self.expert_ids)
        total_bytes = self.num_stored * self.expert_blob_bytes
        self.buffer, self.backing = self._allocate(total_bytes, pin_memory)
        self.total_bytes = total_bytes
        self.is_pinned = self.backing == "pinned"
        self._view_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._ptr_cache: dict[tuple[int, str], int] = {}

    @staticmethod
    def _allocate(nbytes: int, pin_memory: bool) -> tuple[torch.Tensor, str]:
        if pin_memory and torch.cuda.is_available():
            try:
                # Device is explicit: callers may have torch default device = cuda.
                return torch.empty(
                    nbytes, dtype=torch.uint8, device="cpu", pin_memory=True
                ), "pinned"
            except (RuntimeError, MemoryError) as exc:
                logger.warning(
                    "Failed to pin %.2f MiB of host expert memory (%s); "
                    "falling back to pageable memory",
                    nbytes / 2**20, exc,
                )
        return torch.empty(nbytes, dtype=torch.uint8, device="cpu"), "pageable"

    def has_expert(self, expert: int) -> bool:
        expert = int(expert)
        return (0 <= expert < self.num_experts
                and self._host_index[expert] >= 0)

    def host_index(self, expert: int) -> int:
        return self._host_index[int(expert)]

    def component_view(self, expert: int, name: str) -> torch.Tensor:
        """Return the host tensor view for one expert's component."""
        expert = int(expert)
        key = (expert, name)
        cached = self._view_cache.get(key)
        if cached is not None:
            return cached
        spec = self.specs[name]
        if not 0 <= expert < self.num_experts:
            raise IndexError(
                f"expert {expert} out of range for store[{self.label}] "
                f"with {self.num_experts} experts"
            )
        idx = self._host_index[expert]
        if idx < 0:
            raise KeyError(
                f"store[{self.label}]: expert {expert} is resident on GPU, "
                "not stored on host")
        start = idx * self.expert_blob_bytes + self._offsets[name]
        raw = self.buffer[start:start + spec.nbytes]
        view = raw.view(spec.dtype).view(spec.shape)
        self._view_cache[key] = view
        return view

    def component_ptr(self, expert: int, name: str) -> int:
        expert = int(expert)
        key = (expert, name)
        cached = self._ptr_cache.get(key)
        if cached is not None:
            return cached
        if not self.has_expert(expert):
            raise KeyError(f"expert {expert} is not stored in {self.label}")
        ptr = (self.buffer.data_ptr()
               + self._host_index[expert] * self.expert_blob_bytes
               + self._offsets[name])
        self._ptr_cache[key] = ptr
        return ptr

    def expert_blob(self, expert: int) -> torch.Tensor:
        """Contiguous byte slice covering all components of one stored expert."""
        expert = int(expert)
        if not self.has_expert(expert):
            raise IndexError(f"expert {expert} is not stored in {self.label}")
        start = self._host_index[expert] * self.expert_blob_bytes
        return self.buffer[start:start + self.expert_blob_bytes]

    def component_slice_view(self, buffer: torch.Tensor, name: str) -> torch.Tensor:
        """Shaped component view into an expert-sized raw byte buffer."""
        spec = self.specs[name]
        start = self._offsets[name]
        return buffer[start:start + spec.nbytes].view(spec.dtype).view(spec.shape)

    def reassign_host_expert(self, old_expert: int, new_expert: int) -> None:
        """Reassign the host blob owned by ``old_expert`` to ``new_expert``.

        The caller must have copied the new expert's bytes into the blob first
        (``write_host_blob`` or equivalent).  Used by adaptive GPU/host expert
        exchanges so the host tier keeps a fixed capacity.
        """
        old_expert = int(old_expert)
        new_expert = int(new_expert)
        old_idx = self._host_index[old_expert]
        if old_idx < 0:
            raise KeyError(
                f"store[{self.label}]: expert {old_expert} is not host-stored")
        if self._host_index[new_expert] >= 0:
            raise ValueError(
                f"store[{self.label}]: expert {new_expert} already host-stored")
        self._host_index[old_expert] = -1
        self._host_index[new_expert] = old_idx
        self.expert_ids = tuple(
            new_expert if i == old_idx else e
            for i, e in enumerate(self.expert_ids))
        # Only the experts sharing this blob changed addresses.
        for name in self.specs:
            for expert in (old_expert, new_expert):
                self._view_cache.pop((expert, name), None)
                self._ptr_cache.pop((expert, name), None)

    def load_component(self, expert: int, name: str, data: torch.Tensor) -> None:
        """Copy one checkpoint tensor into the host store (CPU-side copy)."""
        spec = self.specs[name]
        dst = self.component_view(expert, name)
        if data.device.type != "cpu":
            data = data.cpu()
        if data.dtype != spec.dtype:
            data = data.to(spec.dtype)
        if tuple(data.shape) != spec.shape:
            raise ValueError(
                f"store[{self.label}] {name} expert {expert}: expected shape "
                f"{spec.shape}, got {tuple(data.shape)}"
            )
        dst.copy_(data)

    def copy_expert_to(
        self,
        expert: int,
        slot_tensors: Mapping[str, torch.Tensor],
        slot: int,
        *,
        non_blocking: bool = True,
    ) -> int:
        """Copy every component of ``expert`` into GPU slot ``slot``.

        Returns the number of payload bytes copied.  Copies are issued on the
        current stream; callers must make sure the stream ordering covers the
        subsequent compute kernel (all P1 callers use the forward stream).
        """
        copied = 0
        for name, spec in self.specs.items():
            src = self.component_view(expert, name)
            dst = slot_tensors[name][slot]
            dst.copy_(src, non_blocking=non_blocking)
            copied += spec.nbytes
        return copied

    def summary(self) -> str:
        stored = (f"stored={self.num_stored}/{self.num_experts}, "
                  if self.num_stored != self.num_experts else
                  f"E={self.num_experts}, ")
        return (
            f"{self.label or 'experts'}: {stored}"
            f"blob={self.expert_blob_bytes / 2**20:.2f} MiB, "
            f"total={self.total_bytes / 2**30:.2f} GiB, backing={self.backing}"
        )


_PROFILE_CACHE: dict[str, list[list[int]]] = {}


def _profile_layers_for_config(config) -> list[list[int]] | None:
    path = getattr(config, "expert_profile", None)
    if not path:
        return None
    cached = _PROFILE_CACHE.get(path)
    if cached is None:
        try:
            cached = load_expert_profile(path)
        except Exception:
            cached = None
        if cached is not None:
            _PROFILE_CACHE[path] = cached
    return cached


_PROFILE_HEAT_CACHE: dict[str, list[list[float]] | None] = {}
_PROFILE_SLOT_ALLOC_CACHE: dict[tuple, dict[int, tuple[int, int, int]] | None] = {}


def _profile_heat_for_config(config) -> list[list[float]] | None:
    path = getattr(config, "expert_profile", None)
    if not path:
        return None
    if path in _PROFILE_HEAT_CACHE:
        return _PROFILE_HEAT_CACHE[path]
    heat = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("heat") if isinstance(data, dict) else None
        if isinstance(raw, list) and raw:
            rows: list[list[float]] = []
            for row in raw:
                if not isinstance(row, list):
                    rows = []
                    break
                rows.append([float(v) for v in row])
            heat = rows or None
    except Exception:
        heat = None
    _PROFILE_HEAT_CACHE[path] = heat
    return heat


def _profile_slot_allocation(
    config,
    *,
    num_experts: int,
    blob_stride: int,
    tp_size: int,
    num_moe_layers: int,
    base_offloaded: int,
    base_cache: int,
    layer_idx: int,
) -> tuple[int, int, int] | None:
    """Redistribute per-layer GPU slots using profile heat (same totals).

    Total GPU slot count and total host blobs are kept identical to the
    uniform plan; layers with lower coverage receive more GPU slots and layers
    already near 100% give slots away.  Returns (num_offloaded, cache_slots,
    total_slots) for ``layer_idx`` or None to keep the uniform allocation.
    """
    path = getattr(config, "expert_profile", None)
    if not path or num_moe_layers <= 1 or base_cache <= 0:
        return None
    E = int(num_experts)
    L = int(num_moe_layers)
    C = int(base_cache)
    O0 = int(base_offloaded)
    base_S = E - O0 + C
    if base_S < C or base_S > E:
        return None
    key = (path, E, C, O0, L)
    if key in _PROFILE_SLOT_ALLOC_CACHE:
        alloc = _PROFILE_SLOT_ALLOC_CACHE[key]
    else:
        heat_rows = _profile_heat_for_config(config)
        alloc = None
        if heat_rows is not None and len(heat_rows) >= L:
            hs: list[list[float]] = []
            valid = True
            for i in range(L):
                row = heat_rows[i]
                if len(row) != E:
                    valid = False
                    break
                hs.append([max(0.0, float(v)) for v in row])
            totals = [sum(h) for h in hs]
            if valid and sum(totals) > 0:
                total_slots = base_S * L
                # Bound per-layer slots at E//2 when the uniform plan allows
                # it, so redistribution cannot degenerate into zero-slot
                # layers on tiny/uniform profiles.
                min_S = max(C, min(base_S, max(C, E // 2)))
                max_S = E
                if min_S * L <= total_slots <= max_S * L:
                    S = [min_S] * L
                    remaining = total_slots - min_S * L
                    sorted_h = [sorted(h, reverse=True) for h in hs]
                    heap: list[tuple[float, int, int]] = []
                    for i in range(L):
                        gain = (sorted_h[i][S[i]] / totals[i]
                                if totals[i] > 0 and S[i] < max_S else 0.0)
                        heapq.heappush(heap, (-gain, S[i], i))
                    while remaining > 0 and heap:
                        neg_gain, s_cur, i = heapq.heappop(heap)
                        if s_cur != S[i] or S[i] >= max_S:
                            continue
                        S[i] += 1
                        remaining -= 1
                        if S[i] < max_S:
                            gain = (sorted_h[i][S[i]] / totals[i]
                                    if totals[i] > 0 else 0.0)
                            heapq.heappush(heap, (-gain, S[i], i))
                    if remaining == 0:
                        alloc = {}
                        for i, s_val in enumerate(S):
                            resident = s_val - C
                            offloaded = E - resident
                            alloc[i] = (offloaded, C, s_val)
        _PROFILE_SLOT_ALLOC_CACHE[key] = alloc
    if not alloc:
        return None
    return alloc.get(int(layer_idx))


def plan_expert_offload(
    num_experts: int,
    components: Sequence[tuple[str, Sequence[int], torch.dtype]],
    config,
    *,
    tp_size: int = 1,
    layer_idx: int | None = None,
) -> ExpertOffloadPlan | None:
    """Plan partial host offload when ``cpu_offload_gb`` is configured.

    Returns ``None`` when ``cpu_offload_gb`` is unset (the legacy all-experts
    offload path plans GPU cache slots later in :func:`setup_expert_offload`).
    Offloaded experts are the suffix ``[num_resident, num_experts)``; resident
    experts ``[0, num_resident)`` keep slot index == expert id on the GPU.
    """
    if not getattr(config, "expert_offload", False):
        return None
    cpu_gb = getattr(config, "cpu_offload_gb", None)
    if cpu_gb is None:
        return None
    if cpu_gb <= 0:
        raise ValueError("cpu_offload_gb must be positive")
    num_experts = int(num_experts)
    _, _, _, blob_stride = _layout_components(components)
    num_moe_layers = None
    pattern = getattr(config, "hybrid_layer_pattern", None)
    if pattern:
        num_moe_layers = pattern.count("E")
    if not num_moe_layers:
        num_moe_layers = int(
            getattr(config, "num_moe_layers", None)
            or getattr(config, "num_hidden_layers", 1) or 1)
    num_moe_layers = max(1, int(num_moe_layers))
    tp_size = max(1, int(tp_size))
    # cpu_offload_gb is a total host budget shared by all TP ranks.
    per_rank_budget = float(cpu_gb) * 2**30 / tp_size
    per_layer_budget = per_rank_budget / num_moe_layers
    num_offloaded = min(num_experts, int(per_layer_budget // blob_stride))
    if num_offloaded <= 0:
        min_gb = num_moe_layers * blob_stride * tp_size / 2**30
        raise ValueError(
            f"cpu_offload_gb={cpu_gb} GiB is too small to offload one expert "
            f"per MoE layer; need at least {min_gb:.3f} GiB total "
            f"({num_moe_layers} MoE layers x {tp_size} TP ranks)")
    num_resident = num_experts - num_offloaded

    top_k = (getattr(config, "num_experts_per_tok", None)
             or getattr(config, "top_k", None) or 8)
    cache_slots = min(num_offloaded, max(1, int(top_k)))
    cache_gb = getattr(config, "expert_cache_gb", None)
    if cache_gb is not None:
        if cache_gb <= 0:
            raise ValueError("expert_cache_gb must be positive")
        budget_slots = int(
            (float(cache_gb) * 2**30) / (num_moe_layers * blob_stride))
        cache_slots = max(1, min(num_offloaded, budget_slots))
    max_gpu_experts = getattr(config, "max_gpu_experts", None)
    if max_gpu_experts is not None:
        if max_gpu_experts <= 0:
            raise ValueError("max_gpu_experts must be positive")
        allowed_cache = int(max_gpu_experts) - num_resident
        if allowed_cache < 1:
            need_offload = num_experts - int(max_gpu_experts) + 1
            raise ValueError(
                f"max_gpu_experts={max_gpu_experts} is not larger than the "
                f"{num_resident} resident experts per layer; offload at least "
                f"{need_offload} experts per layer (raise --cpu-offload-gb) or "
                "raise --max-gpu-experts")
        cache_slots = min(cache_slots, allowed_cache)
    cache_slots = max(1, min(cache_slots, num_offloaded))
    total_slots = num_resident + cache_slots
    profile_layer = None
    if layer_idx is not None:
        layers = _profile_layers_for_config(config)
        if layers is not None and 0 <= int(layer_idx) < len(layers):
            profile_layer = layers[int(layer_idx)]
    # Non-uniform per-layer slot allocation is only safe when no explicit
    # per-layer cap/budget overrides the uniform plan.
    if (profile_layer and layer_idx is not None
            and getattr(config, "expert_cache_gb", None) is None
            and getattr(config, "max_gpu_experts", None) is None):
        alloc = _profile_slot_allocation(
            config, num_experts=num_experts, blob_stride=blob_stride,
            tp_size=tp_size, num_moe_layers=num_moe_layers,
            base_offloaded=num_offloaded, base_cache=cache_slots,
            layer_idx=int(layer_idx))
        if alloc is not None:
            num_offloaded, cache_slots, total_slots = alloc
            num_resident = num_experts - num_offloaded
            if total_slots != num_resident + cache_slots:
                raise RuntimeError("inconsistent profile slot allocation")
    if profile_layer:
        order: list[int] = []
        seen: set[int] = set()
        for e in profile_layer:
            e = int(e)
            if 0 <= e < num_experts and e not in seen:
                seen.add(e)
                order.append(e)
        for e in range(num_experts):
            if e not in seen:
                order.append(e)
        resident_ids = tuple(order[:num_resident])
        offloaded_ids = tuple(order[num_resident:])
    else:
        resident_ids = tuple(range(num_resident))
        offloaded_ids = tuple(range(num_resident, num_experts))
    preload_ids = offloaded_ids[:cache_slots]
    return ExpertOffloadPlan(
        num_experts=num_experts,
        num_resident=num_resident,
        num_offloaded=num_offloaded,
        cache_slots=cache_slots,
        total_slots=total_slots,
        offloaded_ids=offloaded_ids,
        resident_ids=resident_ids,
        preload_ids=preload_ids,
    )


@dataclass
class ExpertCacheStats:
    routes: int = 0
    hits: int = 0
    misses: int = 0
    expert_loads: int = 0
    evictions: int = 0
    h2d_bytes: int = 0
    h2d_time: float = 0.0
    sync_time: float = 0.0
    cpu_routes: int = 0
    cpu_time: float = 0.0
    x_copy_time: float = 0.0
    cpu_compute_time: float = 0.0
    scatter_time: float = 0.0
    dispatch_time: float = 0.0
    plan_time: float = 0.0
    gpu_launch_time: float = 0.0
    unpermute_launch_time: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.routes if self.routes else 0.0

    @property
    def cpu_rate(self) -> float:
        return self.cpu_routes / self.routes if self.routes else 0.0


@dataclass
class ExpertWave:
    experts: list[int]
    counts: list[int]

    @property
    def routes(self) -> int:
        return sum(self.counts)


@dataclass
class CpuRoutePlan:
    """CPU-computed routes for one layer."""

    experts: list[int]            # unique global expert ids (order == pointer lists)
    route_experts: list[int]      # local index into ``experts`` per route
    route_tokens: list[int]       # token row per route
    route_flat: list[int]         # flat top-k route index per route
    expert_offsets: list[int]     # prefix offsets of routes per local expert
    route_flat_tensor: torch.Tensor  # sorted flat route indices (CPU int64)


@dataclass
class DispatchPlan:
    waves: list[ExpertWave]
    cpu: CpuRoutePlan | None


class ExpertCache:
    """Per-layer GPU expert slot cache (swap-only P1)."""

    def __init__(
        self,
        store: ExpertStore,
        num_slots: int,
        *,
        device: torch.device | str | None = None,
        policy: str = "lru",
        label: str = "",
        resident_experts: int = 0,
        resident_ids: Sequence[int] | None = None,
        slot_tensors: Mapping[str, torch.Tensor] | None = None,
        offload_mode: str = "swap",
        cpu_threads: int = 1,
        pcie_frac: float | None = None,
        hybrid_cpu_max_rows: int = 4,
        deterministic: bool = False,
        adapt_decay: float = 0.95,
        adapt_swaps: int = 2,
        adapt_burst_swaps: int = 16,
        adapt_margin: float = 1.5,
        adapt_min_heat: float = 1.0,
        record_heat: bool | None = None,
        direct_heat: torch.Tensor | None = None,
    ):
        if policy not in ("lru", "adaptive", "static"):
            raise ValueError(f"unsupported expert cache policy: {policy!r}")
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        self.store = store
        self.label = label or store.label
        self.num_experts = store.num_experts
        self.num_resident = int(resident_experts)
        if resident_ids is not None:
            resident_ids = tuple(int(e) for e in resident_ids)
            self.num_resident = len(resident_ids)
        else:
            resident_ids = tuple(range(self.num_resident))
        if not 0 <= self.num_resident <= self.num_experts:
            raise ValueError(
                f"resident_experts={resident_experts} out of range for "
                f"{self.num_experts} experts")
        if len(set(resident_ids)) != len(resident_ids) or any(
                not 0 <= e < self.num_experts for e in resident_ids):
            raise ValueError(
                f"invalid resident expert ids for {self.num_experts} experts")
        self.resident_ids = resident_ids
        num_offloaded = self.num_experts - self.num_resident
        if num_offloaded > 0 and num_slots <= self.num_resident:
            raise ValueError(
                f"num_slots={num_slots} must exceed resident_experts="
                f"{self.num_resident} to cache offloaded experts")
        self.num_slots = min(int(num_slots), self.num_experts)
        self.cache_slots = self.num_slots - self.num_resident
        self.policy = policy
        self.adapt_decay = float(adapt_decay)
        self.adapt_swaps = max(0, int(adapt_swaps))
        self.adapt_burst_swaps = max(0, int(adapt_burst_swaps))
        self.adapt_margin = float(adapt_margin)
        self.adapt_min_heat = float(adapt_min_heat)
        self.record_heat = (
            bool(record_heat) if record_heat is not None
            else policy == "adaptive")
        self._heat_ema: list[float] = [0.0] * self.num_experts
        self._heat_pending: list[float] = [0.0] * self.num_experts
        self._copy_stream: torch.cuda.Stream | None = None
        self._pending_event: torch.cuda.Event | None = None
        self._staging_blob: torch.Tensor | None = None
        self._heat_host_buf: torch.Tensor | None = None
        if offload_mode not in ("swap", "cpu", "hybrid", "direct"):
            raise ValueError(f"unsupported expert offload mode: {offload_mode!r}")
        self.offload_mode = offload_mode
        self.cpu_threads = max(1, int(cpu_threads))
        self.pcie_frac = pcie_frac
        self.hybrid_cpu_max_rows = int(hybrid_cpu_max_rows)
        self.deterministic = bool(deterministic)
        if slot_tensors is not None:
            missing = set(store.specs) - set(slot_tensors)
            if missing:
                raise ValueError(f"missing slot tensors: {sorted(missing)}")
            for name, spec in store.specs.items():
                t = slot_tensors[name]
                expected = (self.num_slots, *spec.shape)
                if tuple(t.shape) != expected or t.dtype != spec.dtype:
                    raise ValueError(
                        f"slot tensor {name}: expected {expected} {spec.dtype}, "
                        f"got {tuple(t.shape)} {t.dtype}")
            self.slot_tensors = {name: slot_tensors[name] for name in store.specs}
            first = next(iter(self.slot_tensors.values()))
            self.device = first.device
        else:
            self.device = torch.device(device if device is not None else "cuda")
            self.slot_tensors = {
                name: torch.empty(
                    (self.num_slots, *spec.shape), dtype=spec.dtype,
                    device=self.device)
                for name, spec in store.specs.items()
            }
        self.slot_of_expert = [-1] * self.num_experts
        self.slot_expert = [-1] * self.num_slots
        self._is_resident = [False] * self.num_experts
        for slot, expert in enumerate(self.resident_ids):
            self.slot_of_expert[expert] = slot
            self.slot_expert[slot] = expert
            self._is_resident[expert] = True
        self.free_slots: deque[int] = deque(
            range(self.num_resident, self.num_slots))
        self.last_used = [0] * self.num_slots
        self.clock = 0
        self.stats = ExpertCacheStats()
        self._map_host = torch.full(
            (self.num_experts,), -1, dtype=torch.int32, device="cpu")
        self._map_is_pinned = False
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                self._map_host = torch.full(
                    (self.num_experts,), -1, dtype=torch.int32,
                    device="cpu", pin_memory=True)
                self._map_is_pinned = True
            except RuntimeError:
                pass
        self.slot_map = torch.full(
            (self.num_experts,), -1, dtype=torch.int32, device=self.device
        )
        self._route_host: torch.Tensor | None = None
        # Keep the slot map and each expert's current weight addresses in one
        # stable device buffer so CUDA graphs can replay after cache moves.
        self.pointer_tables: dict[str, torch.Tensor] | None = None
        self._ptr_table_host: torch.Tensor | None = None
        self._ptr_table_device: torch.Tensor | None = None
        self._ptr_table_rows: list[list[int]] = []
        self.heat: torch.Tensor | None = None
        # P3 profile prior: previous profile order used to rank zero-heat
        # experts so a short new session cannot erase learned hot experts.
        self._profile_prior_rank: list[int] | None = None
        if self.offload_mode == "direct":
            if self.device.type != "cuda":
                raise ValueError(
                    "expert_offload_mode='direct' requires CUDA tensor slots")
            if not torch.cuda.is_available():
                raise ValueError(
                    "expert_offload_mode='direct' requires CUDA")
            if store.backing != "pinned":
                raise ValueError(
                    "expert_offload_mode='direct' requires pinned host expert "
                    "memory (enable --pin-host-experts and free pinned memory)")
            for name, t in self.slot_tensors.items():
                if not t.is_contiguous():
                    raise ValueError(
                        f"slot tensor {name} must be contiguous for direct mode")
            shape = (1 + len(store.specs), self.num_experts)
            self._ptr_table_device = torch.empty(
                shape, dtype=torch.int64, device=self.device)
            self._ptr_table_host = torch.empty(
                shape, dtype=torch.int64, device="cpu", pin_memory=True)
            self._ptr_table_rows = [self.slot_of_expert] + [
                [0] * self.num_experts for _ in store.specs]
            self.slot_map, *pointer_rows = self._ptr_table_device.unbind()
            self.pointer_tables = dict(zip(store.specs, pointer_rows))
            if self.record_heat:
                self.heat = direct_heat if direct_heat is not None else torch.zeros(
                    self.num_experts, dtype=torch.float32, device=self.device)
            self.refresh_pointer_tables()

    def refresh_pointer_tables(
        self,
        stream: torch.cuda.Stream | None = None,
        *,
        changed_experts: Sequence[int] | None = None,
    ) -> None:
        """Update the direct-mode slots and GPU or pinned-host addresses.

        ``stream`` defaults to the current stream; callers that mutate slots
        on a background copy stream must issue the table copy after the slot
        copies complete on that stream.
        """
        host = self._ptr_table_host
        device = self._ptr_table_device
        if host is None or device is None:
            return
        experts = changed_experts if changed_experts is not None else range(self.num_experts)
        pointer_rows = [
            (name, values, tensor.data_ptr(), tensor.stride(0) * tensor.element_size())
            for (name, tensor), values in zip(self.slot_tensors.items(), self._ptr_table_rows[1:])
        ]
        for expert in experts:
            slot = self.slot_of_expert[expert]
            if slot >= 0:
                for _, values, base, stride in pointer_rows:
                    values[expert] = base + slot * stride
            else:
                stored = self.store.has_expert(expert)
                for name, values, _, _ in pointer_rows:
                    values[expert] = self.store.component_ptr(expert, name) if stored else 0
        host.copy_(torch.tensor(self._ptr_table_rows, dtype=torch.int64, device="cpu"))
        if stream is not None:
            with torch.cuda.stream(stream):
                device.copy_(host, non_blocking=True)
        else:
            device.copy_(host, non_blocking=True)

    # ---------------- P3 adaptive tier ----------------

    def _accumulate_host_heat(self, counts: Sequence[int]) -> None:
        if not self.record_heat and self.policy != "adaptive":
            return
        pending = self._heat_pending
        for e, c in enumerate(counts):
            if c:
                pending[e] += float(c)

    def _copy_stream_obj(self) -> torch.cuda.Stream:
        if self._copy_stream is None:
            idx = (self.device.index if self.device.index is not None
                   else torch.cuda.current_device())
            self._copy_stream = _expert_copy_stream(idx)
        return self._copy_stream

    def _read_direct_heat(self, reset: bool = True) -> list[float]:
        if self.heat is None:
            return [0.0] * self.num_experts
        if self._heat_host_buf is None:
            self._heat_host_buf = torch.empty(
                self.num_experts, dtype=torch.float32,
                device="cpu", pin_memory=True)
        self._heat_host_buf.copy_(self.heat)
        values = self._heat_host_buf.tolist()
        if reset:
            self.heat.zero_()
        return values

    def stage_direct_heat_async(self) -> bool:
        """Queue one async D2H heat copy and zero the GPU counter in-stream."""
        if self.heat is None:
            return False
        if self._heat_host_buf is None:
            self._heat_host_buf = torch.empty(
                self.num_experts, dtype=torch.float32,
                device="cpu", pin_memory=True)
        self._heat_host_buf.copy_(self.heat, non_blocking=True)
        self.heat.zero_()
        return True

    def _select_swaps(self, max_swaps: int) -> list[tuple[int, int, int, bool]]:
        """Return (hot_expert, victim_expert, victim_slot, cache_slot) swaps."""
        if max_swaps <= 0 or self.num_slots <= 0:
            return []
        host_experts = [e for e in range(self.num_experts)
                        if self.slot_of_expert[e] < 0 and self.store.has_expert(e)]
        if not host_experts:
            return []
        heat = [self._heat_ema[e] for e in range(self.num_experts)]
        host_sorted = sorted(host_experts, key=lambda e: (-heat[e], e))
        # Prefer evicting the coldest cache slots first (H2D-only promotion),
        # then coldest resident slots (exchange requires a D2H copy too).
        victim_slots = sorted(
            [s for s, e in enumerate(self.slot_expert)
             if e >= 0 and s >= self.num_resident]
            + [s for s, e in enumerate(self.slot_expert)
               if e >= 0 and s < self.num_resident],
            key=lambda s: (
                0 if s >= self.num_resident else 1,
                heat[self.slot_expert[s]], self.last_used[s]))
        swaps: list[tuple[int, int, int, bool]] = []
        used_victims: set[int] = set()
        used_hot: set[int] = set()
        for hot in host_sorted:
            if len(swaps) >= max_swaps:
                break
            hot_heat = heat[hot]
            if hot_heat < self.adapt_min_heat or hot in used_hot:
                continue
            chosen = None
            for slot in victim_slots:
                if slot in used_victims or self.slot_expert[slot] < 0:
                    continue
                victim = self.slot_expert[slot]
                victim_heat = heat[victim]
                if victim_heat == 0.0:
                    margin_ok = True
                else:
                    margin_ok = hot_heat >= victim_heat * self.adapt_margin
                if hot_heat >= self.adapt_min_heat and margin_ok:
                    chosen = slot
                    break
            if chosen is None:
                break
            used_victims.add(chosen)
            used_hot.add(hot)
            swaps.append((
                hot, self.slot_expert[chosen], chosen,
                chosen >= self.num_resident))
        return swaps

    def _ensure_staging(self) -> torch.Tensor:
        if self._staging_blob is None:
            self._staging_blob = torch.empty(
                self.store.expert_blob_bytes, dtype=torch.uint8,
                device="cpu", pin_memory=True)
        return self._staging_blob

    def adaptive_round(
        self,
        max_swaps: int | None = None,
        direct_delta: Sequence[float] | None = None,
    ) -> int:
        """Decay heat, pick hot host experts and promote them into GPU slots.

        Returns the number of swaps applied.  Cache-slot promotions are issued
        on a background copy stream (H2D only) and become visible to the next
        forward via :meth:`wait_pending_copy`.  Resident exchanges do a D2H of
        the victim into the promoted expert's host blob and complete before
        returning.
        """
        if self.policy != "adaptive" or self.adapt_swaps <= 0:
            return 0
        if self.offload_mode == "direct":
            if direct_delta is None:
                delta = self._read_direct_heat(reset=True)
            else:
                delta = direct_delta
            pending = self._heat_pending
            for e in range(self.num_experts):
                pending[e] += float(delta[e])
        for e in range(self.num_experts):
            self._heat_ema[e] = (
                self._heat_ema[e] * self.adapt_decay + self._heat_pending[e])
            self._heat_pending[e] = 0.0
        if self.offload_mode != "direct":
            # Eager modes use the heat-decayed scores for victim selection in
            # _take_slot; proactive swaps there would race per-layer streams.
            return 0
        if max_swaps is None:
            total = sum(self._heat_ema)
            if total > 0:
                gpu_heat = sum(
                    self._heat_ema[e] for e in range(self.num_experts)
                    if self.slot_of_expert[e] >= 0)
                coverage = gpu_heat / total
            else:
                coverage = 1.0
            budget = self.adapt_swaps
            # Trigger larger batches only when placement is clearly behind the
            # current routing heat; 0.85 avoids repeated bursts when a layer's
            # top-362 theoretical coverage is itself ~90%.
            if coverage < 0.85 and self.adapt_burst_swaps > budget:
                budget = self.adapt_burst_swaps
        else:
            budget = max_swaps
        if budget <= 0:
            return 0
        swaps = self._select_swaps(budget)
        if not swaps:
            return 0
        applied = 0
        cache_swaps = [s for s in swaps if s[3]]
        resident_swaps = [s for s in swaps if not s[3]]
        # Avoid overwriting pinned pointer tables while a previous async copy
        # may still be reading them.  Normal serving already waits for the
        # copy event before the next forward, so this is usually immediate.
        if self._pending_event is not None:
            self._pending_event.synchronize()
            self._pending_event = None
        stream = self._copy_stream_obj()
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        staging = _exchange_staging(self.device, self.store.specs)
        with torch.cuda.stream(stream):
            for hot, victim, slot, _ in resident_swaps:
                # D2D victim -> staging, H2D host hot -> slot, then D2H
                # staging -> hot's old host blob (which now stores the victim).
                for name in self.store.specs:
                    staging[name].copy_(
                        self.slot_tensors[name][slot], non_blocking=True)
                for name in self.store.specs:
                    self.slot_tensors[name][slot].copy_(
                        self.store.component_view(hot, name),
                        non_blocking=True)
                for name in self.store.specs:
                    dst = self.store.component_slice_view(
                        self.store.expert_blob(hot), name)
                    dst.copy_(staging[name], non_blocking=True)
                self.store.reassign_host_expert(hot, victim)
                self.slot_of_expert[hot] = slot
                self.slot_of_expert[victim] = -1
                self.slot_expert[slot] = hot
                self._is_resident[hot] = True
                self._is_resident[victim] = False
                self.stats.evictions += 1
                self.stats.expert_loads += 1
                self.stats.h2d_bytes += self.store.expert_bytes
                applied += 1
            for hot, victim, slot, _ in cache_swaps:
                for name in self.store.specs:
                    self.slot_tensors[name][slot].copy_(
                        self.store.component_view(hot, name),
                        non_blocking=True)
                self.slot_of_expert[hot] = slot
                self.slot_of_expert[victim] = -1
                self.slot_expert[slot] = hot
                self.stats.evictions += 1
                self.stats.expert_loads += 1
                self.stats.h2d_bytes += self.store.expert_bytes
                applied += 1
        changed_experts = [expert for hot, victim, _, _ in swaps
                           for expert in (hot, victim)]
        self.refresh_pointer_tables(stream=stream, changed_experts=changed_experts)
        event = torch.cuda.Event()
        event.record(stream)
        self._pending_event = event
        return applied

    def wait_pending_copy(self, stream: torch.cuda.Stream | None = None) -> None:
        if self._pending_event is None:
            return
        target = stream if stream is not None else torch.cuda.current_stream()
        target.wait_event(self._pending_event)
        self._pending_event = None

    def stage_heat_snapshot(self) -> bool:
        """Queue a non-destructive async D2H copy of the heat counters."""
        if self.heat is None:
            return False
        if self._heat_host_buf is None:
            self._heat_host_buf = torch.empty(
                self.num_experts, dtype=torch.float32,
                device="cpu", pin_memory=True)
        self._heat_host_buf.copy_(self.heat, non_blocking=True)
        return True

    def profile_scores(self, *, staged: bool = False) -> list[float]:
        scores = [self._heat_ema[e] + self._heat_pending[e]
                  for e in range(self.num_experts)]
        if self.heat is not None:
            try:
                if staged and self._heat_host_buf is not None:
                    raw = self._heat_host_buf.tolist()
                else:
                    raw = self.heat.detach().to(
                        "cpu", dtype=torch.float32).tolist()
            except Exception:
                raw = []
            if len(raw) == self.num_experts:
                scores = [scores[e] + float(raw[e])
                          for e in range(self.num_experts)]
        return scores

    def set_profile_prior(self, order: Sequence[int]) -> None:
        """Remember a loaded profile ordering for zero-heat tie-breaking."""
        seen: set[int] = set()
        rank = [self.num_experts] * self.num_experts
        pos = 0
        for raw in order:
            e = int(raw)
            if 0 <= e < self.num_experts and e not in seen:
                seen.add(e)
                rank[e] = pos
                pos += 1
        # Experts absent from the profile keep their current resident-first
        # ordering after the ranked ones.
        for e in range(self.num_experts):
            if e not in seen:
                rank[e] = pos
                pos += 1
                seen.add(e)
        self._profile_prior_rank = rank

    def profile_ranking(self, *, staged: bool = False) -> list[int]:
        """Full expert ordering: heat descending, then profile prior order."""
        scores = self.profile_scores(staged=staged)
        prior = self._profile_prior_rank
        if prior is not None:
            return sorted(
                range(self.num_experts),
                key=lambda e: (-float(scores[e]), prior[e], e))
        return sorted(
            range(self.num_experts),
            key=lambda e: (
                -float(scores[e]),
                0 if self.slot_of_expert[e] >= 0 else 1, e))

    # ---------------- startup population ----------------

    def preload(self, experts: Iterable[int]) -> int:
        """Fill free slots with ``experts`` (profile order); returns loaded count."""
        loaded = 0
        seen: set[int] = set()
        for expert in experts:
            expert = int(expert)
            if expert in seen or not 0 <= expert < self.num_experts:
                continue
            if expert in seen or self.slot_of_expert[expert] >= 0:
                continue
            if not self.store.has_expert(expert) or not self.free_slots:
                continue
            seen.add(expert)
            slot = self.free_slots.popleft()
            self._load_into_slot(expert, slot)
            self.stats.h2d_bytes += self.store.expert_bytes
            loaded += 1
        self._refresh_host_map()
        if self.pointer_tables is not None:
            self.refresh_pointer_tables()
        return loaded

    def _load_into_slot(self, expert: int, slot: int) -> None:
        self.clock += 1
        self.slot_expert[slot] = expert
        self.slot_of_expert[expert] = slot
        self.last_used[slot] = self.clock
        self.store.copy_expert_to(
            expert, self.slot_tensors, slot,
            non_blocking=self.device.type == "cuda" and self.store.is_pinned,
        )

    # ---------------- routing / swapping ----------------

    def sync_routing(self, topk_ids: torch.Tensor,
                     *, ready_event: torch.cuda.Event | None = None) -> torch.Tensor:
        """Copy this layer's topk expert ids to host and synchronize (P1/P2).

        With ``ready_event`` (NemoChonk staged router on an aux stream), the
        D2H copy runs on a private copy stream that only waits for the router
        event, so it can overlap the mixer/attention still running on the main
        stream.
        """
        t0 = time.perf_counter()
        if not topk_ids.is_cuda:
            host = topk_ids.detach().to("cpu")
        else:
            flat = topk_ids.reshape(-1)
            n = flat.numel()
            if self._route_host is None or self._route_host.numel() < n:
                self._route_host = torch.empty(
                    n, dtype=topk_ids.dtype, device="cpu", pin_memory=True
                )
            host = self._route_host[:n]
            if ready_event is not None:
                stream = _route_copy_stream(self.device)
                stream.wait_event(ready_event)
                with torch.cuda.stream(stream):
                    host.copy_(flat, non_blocking=True)
                stream.synchronize()
            else:
                host.copy_(flat, non_blocking=True)
                torch.cuda.current_stream().synchronize()
            host = host.view(topk_ids.shape)
        self.stats.sync_time += time.perf_counter() - t0
        return host

    def _route_counts(self, host_ids: torch.Tensor):
        flat = host_ids.reshape(-1).to(torch.int64)
        if flat.numel() == 0:
            return flat, [0] * self.num_experts
        flat = flat.clamp_(0, self.num_experts - 1)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        return flat, counts

    def _build_waves(self, counts, resident, offloaded) -> list[ExpertWave]:
        waves: list[ExpertWave] = []
        resident = sorted(resident)
        offloaded = sorted(offloaded, key=lambda e: (counts[e], e))
        if self.num_resident:
            # All routed resident experts fit in their fixed slots and ride
            # along with the first offloaded chunk (each wave <= num_slots).
            first_chunk = offloaded[:self.cache_slots]
            if resident or first_chunk:
                experts = resident + first_chunk
                waves.append(ExpertWave(experts, [counts[e] for e in experts]))
            offloaded = offloaded[self.cache_slots:]
            chunk_size = self.cache_slots
        else:
            chunk_size = self.num_slots
        if chunk_size > 0:
            for start in range(0, len(offloaded), chunk_size):
                experts = offloaded[start:start + chunk_size]
                waves.append(ExpertWave(experts, [counts[e] for e in experts]))
        elif offloaded:
            raise RuntimeError(
                f"{self.label}: offloaded experts require at least one GPU cache slot")
        return waves

    def plan_waves(self, host_ids: torch.Tensor) -> list[ExpertWave]:
        """Partition unique routed experts into GPU waves (swap-only helper)."""
        flat, counts = self._route_counts(host_ids)
        if flat.numel() == 0:
            return []
        self.stats.routes += int(flat.numel())
        self._accumulate_host_heat(counts)
        unique = [e for e, c in enumerate(counts) if c > 0]
        resident = [e for e in unique if self._is_resident[e]]
        offloaded = [e for e in unique if not self._is_resident[e]]
        return self._build_waves(counts, resident, offloaded)

    def plan_dispatch(self, host_ids: torch.Tensor,
                      *, mode: str | None = None) -> DispatchPlan:
        """Split routed experts into GPU waves (resident/hit/PCIe) and CPU tasks."""
        t_dispatch = time.perf_counter()
        flat, counts = self._route_counts(host_ids)
        if flat.numel() == 0:
            self.stats.dispatch_time += time.perf_counter() - t_dispatch
            return DispatchPlan([], None)
        self.stats.routes += int(flat.numel())
        mode = mode or self.offload_mode
        if self.deterministic:
            mode = "swap"
        # For small decode/MTP-verify batches pure-Python dispatch avoids the
        # many tiny torch dispatcher calls per MoE layer.
        small_flat = None
        if flat.numel() <= 512:
            small_flat = [min(max(int(e), 0), self.num_experts - 1)
                          for e in flat.tolist()]
            counts = [0] * self.num_experts
            for e in small_flat:
                counts[e] += 1
        self._accumulate_host_heat(counts)
        unique = [e for e, c in enumerate(counts) if c > 0]
        resident = [e for e in unique if self._is_resident[e]]
        off_unique = [e for e in unique if not self._is_resident[e]]
        hits = [e for e in off_unique if self.slot_of_expert[e] >= 0]
        misses = [e for e in off_unique if self.slot_of_expert[e] < 0]
        if mode == "swap":
            pcie_misses, cpu_misses = misses, []
        elif mode == "cpu":
            pcie_misses, cpu_misses = [], misses
        elif mode == "hybrid":
            n = len(misses)
            if self.pcie_frac is not None:
                k = min(n, max(0, int(n * float(self.pcie_frac) + 0.5)))
                ordered = sorted(misses, key=lambda e: (-counts[e], e))
                pcie_misses, cpu_misses = ordered[:k], ordered[k:]
            elif (host_ids.dim() == 2 and host_ids.shape[0] > 8):
                # Prefill / wide windows: GPU tensor cores + PCIe streaming
                # beat CPU expert compute; keep CPU for decode/verify windows.
                pcie_misses, cpu_misses = misses, []
            else:
                pcie_misses = [
                    e for e in misses if counts[e] > self.hybrid_cpu_max_rows]
                cpu_misses = [
                    e for e in misses if counts[e] <= self.hybrid_cpu_max_rows]
        else:
            raise ValueError(f"unsupported expert offload mode: {mode!r}")
        gpu_offloaded = hits + pcie_misses
        waves = self._build_waves(counts, resident, gpu_offloaded)
        cpu_plan = None
        if cpu_misses:
            cpu_misses = sorted(cpu_misses)
            local_of = [-1] * self.num_experts
            for i, e in enumerate(cpu_misses):
                local_of[e] = i
            top_k = host_ids.shape[1] if host_ids.dim() == 2 else 1
            if small_flat is not None:
                import torch as _torch
                by_local = [[] for _ in cpu_misses]
                for idx, e in enumerate(small_flat):
                    li = local_of[e]
                    if li >= 0:
                        by_local[li].append(idx)
                route_experts = []
                route_tokens = []
                route_flat = []
                offsets = [0]
                for li, routes in enumerate(by_local):
                    for idx in routes:
                        route_experts.append(li)
                        route_flat.append(idx)
                        route_tokens.append(idx // top_k)
                    offsets.append(offsets[-1] + len(routes))
                route_flat_tensor = _torch.tensor(
                    route_flat, dtype=_torch.int64, device="cpu")
                cpu_plan = CpuRoutePlan(
                    experts=cpu_misses,
                    route_experts=route_experts,
                    route_tokens=route_tokens,
                    route_flat=route_flat,
                    expert_offsets=offsets,
                    route_flat_tensor=route_flat_tensor,
                )
            else:
                mask = torch.zeros(
                    self.num_experts, dtype=torch.bool, device="cpu")
                mask[cpu_misses] = True
                sel = torch.nonzero(mask[flat], as_tuple=False).flatten()
                flat_sel = flat[sel]
                local_lookup = torch.tensor(
                    local_of, dtype=torch.int32, device="cpu")
                local_route = local_lookup[flat_sel]
                order = torch.argsort(local_route, stable=True)
                sel = sel[order]
                flat_sel = flat_sel[order]
                local_route = local_route[order]
                tokens = torch.div(sel, top_k, rounding_mode="floor")
                offsets = [0]
                for e in cpu_misses:
                    offsets.append(offsets[-1] + int(counts[e]))
                cpu_plan = CpuRoutePlan(
                    experts=cpu_misses,
                    route_experts=local_route.tolist(),
                    route_tokens=tokens.tolist(),
                    route_flat=sel.tolist(),
                    expert_offsets=offsets,
                    route_flat_tensor=sel,
                )
            for e in cpu_misses:
                self.stats.misses += counts[e]
                self.stats.cpu_routes += counts[e]
        self.stats.dispatch_time += time.perf_counter() - t_dispatch
        return DispatchPlan(waves, cpu_plan)

    def acquire_wave(
        self, wave: ExpertWave,
        *,
        first_wave: bool = False,
        ready_event: torch.cuda.Event | None = None,
    ) -> torch.Tensor:
        """Load a wave's miss experts into slots and return its GPU slot map.

        The returned map has ``slot_map[e] = slot`` for experts in this wave
        and ``-1`` everywhere else.  Kernels skip blocks whose slot is -1, which
        is what lets a layer run in multiple waves while keeping one shared
        aligned output buffer.  For the first wave on CUDA the H2D copies are
        issued on a private copy stream ordered after ``ready_event`` (the
        staged router completion); the forward stream waits for that copy event
        just before launching the MoE kernels.  This overlaps expert loads with
        the current layer's mixer/attention instead of serializing them on the
        forward stream (P3 background copy pipeline).
        """
        if not wave.experts:
            raise ValueError("empty expert wave")
        if len(wave.experts) > self.num_slots:
            raise ValueError(
                f"wave has {len(wave.experts)} experts but cache has "
                f"{self.num_slots} slots"
            )
        t0 = time.perf_counter()
        use_copy_stream = self.device.type == "cuda" and first_wave
        copy_stream = None
        if self.device.type == "cuda" and not first_wave:
            # Later waves may reload slots while the previous wave's kernels
            # are still in flight; wait for the forward stream first.
            torch.cuda.current_stream().synchronize()
        if use_copy_stream:
            copy_stream = self._copy_stream_obj()
            current = torch.cuda.current_stream()
            if ready_event is not None:
                copy_stream.wait_event(ready_event)
            else:
                copy_stream.wait_stream(current)
        required = set(wave.experts)
        stream_ctx = (
            torch.cuda.stream(copy_stream)
            if copy_stream is not None else contextlib.nullcontext())
        with stream_ctx:
            for expert, count in zip(wave.experts, wave.counts):
                if self._is_resident[expert]:
                    self.stats.hits += count
                    continue
                slot = self.slot_of_expert[expert]
                if slot >= 0:
                    self.clock += 1
                    self.last_used[slot] = self.clock
                    self.stats.hits += count
                else:
                    self.stats.misses += count
                    self.stats.expert_loads += 1
                    slot = self._take_slot(required)
                    self._load_into_slot(expert, slot)
                    self.stats.h2d_bytes += self.store.expert_bytes
        self.stats.h2d_time += time.perf_counter() - t0
        self._refresh_host_map(only=wave.experts)
        if copy_stream is not None:
            done = torch.cuda.Event()
            done.record(copy_stream)
            torch.cuda.current_stream().wait_event(done)
        self.slot_map.copy_(self._map_host, non_blocking=self._map_is_pinned)
        return self.slot_map

    def _take_slot(self, required: set[int]) -> int:
        if self.free_slots:
            return self.free_slots.popleft()
        # Evict the least recently used slot that does not hold an expert
        # needed by this wave.  There is always one because len(required) <= S.
        victim = -1
        victim_key = None
        for slot in range(self.num_resident, self.num_slots):
            expert = self.slot_expert[slot]
            if expert in required:
                continue
            if self.policy == "adaptive":
                heat = self._heat_ema[expert] + self._heat_pending[expert]
                key = (heat, self.last_used[slot])
            else:
                key = (self.last_used[slot],)
            if victim_key is None or key < victim_key:
                victim = slot
                victim_key = key
        if victim < 0:
            raise RuntimeError(
                f"{self.label}: no evictable slot for {len(required)} required experts "
                f"with {self.num_slots} slots"
            )
        old = self.slot_expert[victim]
        if old >= 0:
            self.slot_of_expert[old] = -1
        self.slot_expert[victim] = -1
        self.stats.evictions += 1
        return victim

    def _refresh_host_map(self, only: Sequence[int] | None = None) -> None:
        if only is None:
            self._map_host.copy_(torch.tensor(
                self.slot_of_expert, dtype=torch.int32, device="cpu"))
            return
        self._map_host.fill_(-1)
        for expert in only:
            self._map_host[expert] = self.slot_of_expert[expert]

    # ---------------- observability ----------------

    def summary(self) -> str:
        slot_bytes = self.num_slots * self.store.expert_bytes
        if self.num_resident:
            placement = (
                f"resident={self.num_resident}, cache_slots={self.cache_slots}, "
                f"gpu_slots={self.num_slots}/{self.num_experts}")
        else:
            placement = f"slots={self.num_slots}/{self.num_experts}"
        return (
            f"{self.label}: {placement}, "
            f"gpu={slot_bytes / 2**30:.2f} GiB, policy={self.policy}"
        )

    def stats_summary(self) -> str:
        s = self.stats
        return (
            f"{self.label}: hit_rate={s.hit_rate:.3f} "
            f"routes={s.routes} hits={s.hits} misses={s.misses} "
            f"loads={s.expert_loads} evictions={s.evictions} "
            f"h2d={s.h2d_bytes / 2**20:.1f} MiB "
            f"h2d_time={s.h2d_time:.3f}s sync_time={s.sync_time:.3f}s "
            f"cpu_routes={s.cpu_routes} cpu_time={s.cpu_time:.3f}s"
        )


def create_offload_placeholder(
    layer: nn.Module,
    name: str,
    weight_loader,
    dtype: torch.dtype,
    *,
    scale_parameter: bool = False,
) -> nn.Parameter:
    """Create a tiny CPU placeholder parameter for the normal checkpoint loader.

    The real weights live in ``layer.expert_store``.  Keeping a named parameter
    lets ``AutoModelForCausalLM`` resolve fused 3D checkpoint keys and keeps its
    "every parameter loaded" check working without allocating a CUDA tensor.
    """
    if scale_parameter:
        from kavor.layers.quant.base import BlockQuantScaleParameter

        param = BlockQuantScaleParameter(
            torch.empty(1, dtype=dtype, device="cpu"), requires_grad=False
        )
    else:
        param = nn.Parameter(
            torch.empty(1, dtype=dtype, device="cpu"), requires_grad=False
        )
    param.weight_loader = weight_loader
    setattr(layer, name, param)
    return param


def load_expert_profile(path: str) -> list[list[int]]:
    """Read a JSON profile of hot expert ids per MoE layer.

    Accepted shapes: ``{"layers": [[3, 7, ...], ...]}`` (or a numeric-keyed
    dict/list under ``layers``).  Entries are ordered hottest first.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "layers" in data:
            data = data["layers"]
        else:
            try:
                data = [data[str(i)] for i in sorted(map(int, data))]
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"invalid expert profile {path}: expected a 'layers' list "
                    "or numeric layer keys"
                ) from exc
    if not isinstance(data, list):
        raise ValueError(f"invalid expert profile {path}: expected a JSON list")
    layers: list[list[int]] = []
    for layer in data:
        if not isinstance(layer, list):
            raise ValueError(f"invalid expert profile {path}: each layer must be a list")
        layers.append([int(e) for e in layer])
    return layers


def _infer_device(model: nn.Module, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    for param in model.parameters():
        return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _plan_slot_counts(
    stores: Sequence[ExpertStore],
    *,
    cache_gb: float | None,
    max_gpu_experts: int | None,
    device: torch.device,
) -> list[int]:
    caps = []
    for store in stores:
        cap = store.num_experts
        if max_gpu_experts is not None:
            if max_gpu_experts <= 0:
                raise ValueError("--max-gpu-experts must be positive")
            cap = min(cap, int(max_gpu_experts))
        caps.append(cap)

    if cache_gb is not None:
        if cache_gb <= 0:
            raise ValueError("--expert-cache-gb must be positive")
        budget = float(cache_gb) * 2**30
    elif device.type == "cuda":
        # Automatic planning: keep half of the currently free VRAM for the
        # expert cache and leave the rest to the KV pool / activations.
        free, _ = torch.cuda.mem_get_info(device)
        budget = free * 0.5
    else:
        return caps

    n = len(stores)
    slots = [0] * n
    spent = 0.0
    # Every layer needs at least one slot; report a clear error if impossible.
    min_cost = sum(store.expert_bytes for store in stores)
    if budget < min_cost:
        raise ValueError(
            f"expert cache budget {budget / 2**30:.2f} GiB cannot hold one expert "
            f"slot per MoE layer ({len(stores)} layers need "
            f"{min_cost / 2**30:.2f} GiB)"
        )
    for i, store in enumerate(stores):
        slots[i] = 1
        spent += store.expert_bytes
    progress = True
    while progress:
        progress = False
        for i, store in enumerate(stores):
            if slots[i] >= caps[i]:
                continue
            cost = store.expert_bytes
            if spent + cost <= budget:
                slots[i] += 1
                spent += cost
                progress = True
    return slots


def setup_expert_offload(
    model: nn.Module,
    config,
    *,
    device: torch.device | str | None = None,
) -> list[ExpertCache]:
    """Allocate per-layer GPU expert caches after weights are loaded.

    Must be called before the KV cache is planned/allocated: the slots count as
    live GPU memory, so the KV pool automatically uses what remains.
    """
    modules = [
        m for m in model.modules() if getattr(m, "expert_store", None) is not None
    ]
    if not modules:
        if getattr(config, "expert_offload", False):
            logger.warning(
                "MoE expert offload is enabled but the model has no offloadable "
                "expert modules; running with the normal resident paths")
        return []
    pending = [m for m in modules if getattr(m, "expert_cache", None) is None]
    if not pending:
        return [m.expert_cache for m in modules]

    dev = _infer_device(model, device)
    legacy_idx = [
        i for i, m in enumerate(pending)
        if getattr(m, "expert_offload_plan", None) is None
    ]
    legacy_slots = {}
    if legacy_idx:
        slots = _plan_slot_counts(
            [pending[i].expert_store for i in legacy_idx],
            cache_gb=getattr(config, "expert_cache_gb", None),
            max_gpu_experts=getattr(config, "max_gpu_experts", None),
            device=dev,
        )
        legacy_slots = dict(zip(legacy_idx, slots))
    profile = None
    profile_path = getattr(config, "expert_profile", None)
    if profile_path:
        profile = load_expert_profile(profile_path)
        if len(profile) < len(pending):
            logger.warning(
                "Expert profile %s has %d layers but the model has %d MoE layers; "
                "missing layers fall back to sequential preload",
                profile_path, len(profile), len(pending),
            )
    policy = getattr(config, "expert_cache_policy", "lru") or "lru"
    offload_mode = getattr(config, "expert_offload_mode", "swap") or "swap"
    deterministic = bool(getattr(config, "offload_deterministic", False))
    cpu_threads = getattr(config, "cpu_moe_threads", None)
    if cpu_threads is None:
        from kavor.engine.cpu_moe import default_cpu_threads
        tp_size = int(getattr(config, "tensor_parallel_size", 1) or 1)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_size = torch.distributed.get_world_size()
        cpu_threads = default_cpu_threads(tp_size)
    pcie_frac = getattr(config, "pcie_frac", None)
    adapt_decay = float(getattr(config, "expert_adapt_decay", 0.95))
    adapt_swaps = int(getattr(config, "expert_adapt_swaps", 2))
    adapt_burst_swaps = int(
        getattr(config, "expert_adapt_burst_swaps", 16))
    adapt_margin = float(getattr(config, "expert_adapt_margin", 1.5))
    adapt_min_heat = float(getattr(config, "expert_adapt_min_heat", 1.0))
    record_heat = (
        policy == "adaptive"
        or bool(getattr(config, "expert_profile_save", None)))
    # All direct caches on this rank can share one heat snapshot transfer.
    heat_pool = heat_host = None
    heat_views = (None,) * len(pending)
    if (offload_mode == "direct" and policy == "adaptive" and dev.type == "cuda"
            and len(pending) == len(modules)):
        sizes = [module.expert_store.num_experts for module in pending]
        heat_pool = torch.zeros(sum(sizes), dtype=torch.float32, device=dev)
        heat_host = torch.empty(sum(sizes), dtype=torch.float32, device="cpu", pin_memory=True)
        heat_views = heat_pool.split(sizes)
    total_host = 0
    total_gpu = 0
    backing_types: set[str] = set()
    placement_counts: dict[str, int] = {}
    for idx, module in enumerate(pending):
        store = module.expert_store
        plan = getattr(module, "expert_offload_plan", None)
        if plan is not None:
            cache = ExpertCache(
                store, plan.total_slots, device=dev, policy=policy,
                label=getattr(module, "expert_label", "") or f"layer{idx}",
                resident_experts=plan.num_resident,
                resident_ids=plan.resident_ids or None,
                slot_tensors=getattr(module, "expert_slot_tensors", None),
                offload_mode=offload_mode, cpu_threads=cpu_threads,
                pcie_frac=pcie_frac, deterministic=deterministic,
                adapt_decay=adapt_decay, adapt_swaps=adapt_swaps,
                adapt_burst_swaps=adapt_burst_swaps,
                adapt_margin=adapt_margin, adapt_min_heat=adapt_min_heat,
                record_heat=record_heat, direct_heat=heat_views[idx],
            )
            preload_range = (
                plan.preload_ids if plan.preload_ids else range(min(
                    plan.num_resident + plan.cache_slots, plan.num_experts)))
        else:
            num_slots = legacy_slots[idx]
            cache = ExpertCache(
                store, num_slots, device=dev, policy=policy,
                label=getattr(module, "expert_label", "") or f"layer{idx}",
                offload_mode=offload_mode, cpu_threads=cpu_threads,
                pcie_frac=pcie_frac, deterministic=deterministic,
                adapt_decay=adapt_decay, adapt_swaps=adapt_swaps,
                adapt_burst_swaps=adapt_burst_swaps,
                adapt_margin=adapt_margin, adapt_min_heat=adapt_min_heat,
                record_heat=record_heat, direct_heat=heat_views[idx],
            )
            preload_range = range(min(num_slots, store.num_experts))
        if profile is not None and idx < len(profile):
            cache.set_profile_prior(profile[idx])
            cache.preload(profile[idx])
        else:
            cache.preload(preload_range)
        module.expert_cache = cache
        total_host += store.total_bytes
        total_gpu += cache.num_slots * store.expert_bytes
        backing_types.add(store.backing)
        logger.debug("GPU expert cache %s", cache.summary())
        if cache.num_resident:
            placement = (
                f"resident={cache.num_resident}, cache_slots={cache.cache_slots}, "
                f"gpu_slots={cache.num_slots}/{cache.num_experts}")
        else:
            placement = f"slots={cache.num_slots}/{cache.num_experts}"
        placement_counts[placement] = placement_counts.get(placement, 0) + 1
    if dev.type == "cuda":
        # Complete preload copies on the setup stream before the forward stream
        # can read these slots.
        torch.cuda.synchronize()
    if len(placement_counts) == 1:
        placement = next(iter(placement_counts))
    else:
        placement = ", ".join(
            f"{desc} x{count}" if count > 1 else desc
            for desc, count in placement_counts.items())
    if (not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0):
        graph_note = (
            "CUDA graph compatible (direct zero-copy host access)"
            if offload_mode == "direct" else
            "CUDA graph disabled (eager mode)")
        logger.info(
            "MoE expert offload enabled: %d layers (%s), host store %.2f GiB (%s), "
            "GPU expert cache %.2f GiB, policy=%s, mode=%s, cpu_threads=%d, %s",
            len(pending), placement, total_host / 2**30,
            "/".join(sorted(backing_types)), total_gpu / 2**30, policy,
            offload_mode, cpu_threads, graph_note,
        )
    caches = [m.expert_cache for m in modules]
    if heat_pool is not None:
        model._direct_expert_heat = (heat_pool, heat_host, tuple(caches))
    return caches


def reset_expert_offload_stats(model: nn.Module) -> None:
    for module in model.modules():
        cache = getattr(module, "expert_cache", None)
        if cache is not None:
            cache.stats = ExpertCacheStats()
            if getattr(cache, "heat", None) is not None:
                cache.heat.zero_()


def log_expert_offload_stats(model: nn.Module, prefix: str = "MoE expert offload stats") -> None:
    caches = [
        m.expert_cache for m in model.modules()
        if getattr(m, "expert_cache", None) is not None
    ]
    if not caches:
        return
    routes = sum(c.stats.routes for c in caches)
    hits = sum(c.stats.hits for c in caches)
    misses = sum(c.stats.misses for c in caches)
    loads = sum(c.stats.expert_loads for c in caches)
    evictions = sum(c.stats.evictions for c in caches)
    h2d_bytes = sum(c.stats.h2d_bytes for c in caches)
    h2d_time = sum(c.stats.h2d_time for c in caches)
    sync_time = sum(c.stats.sync_time for c in caches)
    cpu_routes = sum(c.stats.cpu_routes for c in caches)
    cpu_time = sum(c.stats.cpu_time for c in caches)
    if routes == 0:
        return
    logger.info(
        "%s: hit_rate=%.3f routes=%d hits=%d misses=%d loads=%d evictions=%d "
        "h2d=%.1f MiB h2d_time=%.3fs sync_time=%.3fs cpu_routes=%d cpu_time=%.3fs",
        prefix, hits / routes, routes, hits, misses, loads, evictions,
        h2d_bytes / 2**20, h2d_time, sync_time, cpu_routes, cpu_time,
    )


def save_expert_profile(model: nn.Module, path: str) -> bool:
    """Write learned per-layer expert ranking (hottest first) as JSON."""
    caches = [
        m.expert_cache for m in model.modules()
        if getattr(m, "expert_cache", None) is not None
    ]
    if not caches:
        return False
    layers: list[list[int]] = []
    heat_rows: list[list[float]] = []
    staged: set[int] = set()
    for cache in caches:
        if cache.heat is not None and cache.stage_heat_snapshot():
            staged.add(id(cache))
    if staged:
        torch.cuda.current_stream().synchronize()
    for cache in caches:
        use_staged = id(cache) in staged
        values = cache.profile_scores(staged=use_staged)
        layers.append(cache.profile_ranking(staged=use_staged))
        heat_rows.append([float(v) for v in values])
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "layers": layers, "heat": heat_rows}, f)
    os.replace(tmp, path)
    return True


def wait_pending_expert_copies(model: nn.Module) -> None:
    """Order async adaptive promotions before a forward on the current stream."""
    for module in model.modules():
        cache = getattr(module, "expert_cache", None)
        if cache is not None:
            cache.wait_pending_copy()


def adaptive_update_experts(model: nn.Module) -> int:
    """Run one adaptive round for every layer; returns swaps applied."""
    batched = getattr(model, "_direct_expert_heat", None)
    if batched is not None:
        heat, host, caches = batched
        host.copy_(heat, non_blocking=True)
        heat.zero_()
        torch.cuda.current_stream(heat.device).synchronize()
        counts = host.tolist()
        offset = 0
        applied = 0
        for cache in caches:
            end = offset + cache.num_experts
            applied += cache.adaptive_round(direct_delta=counts[offset:end])
            offset = end
        return applied

    caches = [
        getattr(module, "expert_cache", None)
        for module in model.modules()
        if getattr(module, "expert_cache", None) is not None
        and getattr(module.expert_cache, "policy", "") == "adaptive"
    ]
    if not caches:
        return 0
    staged: list[ExpertCache] = []
    for cache in caches:
        if (cache.offload_mode == "direct" and cache.heat is not None
                and cache.stage_direct_heat_async()):
            staged.append(cache)
    deltas: dict[int, Sequence[float]] = {}
    if staged:
        # One synchronization for all layers' heat D2H copies.
        torch.cuda.current_stream().synchronize()
        for cache in staged:
            deltas[id(cache)] = cache._heat_host_buf.tolist()
    applied = 0
    for cache in caches:
        applied += cache.adaptive_round(direct_delta=deltas.get(id(cache)))
    return applied
