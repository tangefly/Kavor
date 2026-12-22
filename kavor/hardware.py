"""Device capability description shared by kernel selection and model planning.

Hardware checks should go through :func:`get_device_spec` instead of calling
``torch.cuda.get_device_capability`` / hard-coding ``sm90`` in individual
kernels.  The probe is cached per capability so it stays cheap while still
picking up monkey-patched capabilities in unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os

import torch


@dataclass(frozen=True)
class DeviceSpec:
    name: str
    capability: tuple[int, int] | None
    family: str
    sm_count: int
    vram_bytes: int
    smem_per_sm: int
    memory_bandwidth_gbps: float

    @property
    def is_cuda(self) -> bool:
        return self.capability is not None

    @property
    def cc_number(self) -> int:
        if self.capability is None:
            return 0
        return self.capability[0] * 10 + self.capability[1]

    @property
    def is_ada(self) -> bool:
        return self.family == "ada"

    @property
    def is_hopper(self) -> bool:
        return self.family == "hopper"

    @property
    def is_blackwell(self) -> bool:
        return self.family == "blackwell"

    @property
    def supports_fp8(self) -> bool:
        return self.cc_number >= 89

    @property
    def supports_tma(self) -> bool:
        return self.capability is not None and self.capability[0] >= 9

    @property
    def supports_wgmma(self) -> bool:
        return self.family == "hopper"


_CPU_SPEC = DeviceSpec(
    name="cpu", capability=None, family="cpu", sm_count=0, vram_bytes=0,
    smem_per_sm=0, memory_bandwidth_gbps=0.0,
)


def _family_from_cc(cc: tuple[int, int]) -> str:
    major, minor = cc
    if major == 8:
        return "ada" if minor == 9 else "ampere"
    if major == 9:
        return "hopper"
    if major >= 10:
        return "blackwell"
    return "unknown"


def _bandwidth_from_name(name: str, family: str) -> float:
    """Approximate peak HBM bandwidth in GB/s (used for planning/logs only)."""
    lower = name.lower()
    if "h100" in lower:
        return 3350.0 if "sxm" in lower else 2000.0
    if "h200" in lower:
        return 4800.0
    if "b200" in lower or "b100" in lower:
        return 8000.0
    if "4090" in lower or "4080" in lower:
        return 736.0
    if "a100" in lower:
        return 1555.0 if "pcie" in lower else 2039.0
    if family == "hopper":
        return 2000.0
    if family == "blackwell":
        return 4000.0
    if family in ("ada", "ampere"):
        return 700.0
    return 0.0


def _forced_spec() -> DeviceSpec | None:
    forced = os.environ.get("KAVOR_FORCE_DEVICE_PROFILE", "").strip().lower()
    if not forced:
        return None
    if forced in ("cpu", "none"):
        return _CPU_SPEC
    aliases = {
        "sm80": (8, 0), "ampere": (8, 0),
        "sm89": (8, 9), "ada": (8, 9),
        "sm90": (9, 0), "hopper": (9, 0),
        "sm100": (10, 0), "blackwell": (10, 0),
    }
    if forced not in aliases:
        return None
    cc = aliases[forced]
    return DeviceSpec(
        name=forced, capability=cc, family=_family_from_cc(cc),
        sm_count=114 if cc[0] == 9 else 0,
        vram_bytes=0, smem_per_sm=233472 if cc[0] == 9 else 0,
        memory_bandwidth_gbps=_bandwidth_from_name(forced, _family_from_cc(cc)),
    )


@lru_cache(maxsize=32)
def _build_spec(key: tuple, device_index: int | None) -> DeviceSpec:
    name, cc, sm_count, vram, smem = key
    family = _family_from_cc(cc)
    return DeviceSpec(
        name=name, capability=cc, family=family, sm_count=int(sm_count),
        vram_bytes=int(vram), smem_per_sm=int(smem),
        memory_bandwidth_gbps=_bandwidth_from_name(name, family),
    )


def get_device_spec(device: int | torch.device | None = None) -> DeviceSpec:
    """Return the cached hardware description for ``device`` (default: cuda:0)."""
    forced = _forced_spec()
    if forced is not None:
        return forced
    if not torch.cuda.is_available():
        return _CPU_SPEC
    try:
        cc = tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return _CPU_SPEC
    # Normalize device index so callers passing "cuda" and "cuda:0" share a cache entry.
    index = None
    if isinstance(device, torch.device):
        index = device.index
    elif isinstance(device, int):
        index = device
    elif isinstance(device, str) and ":" in device:
        try:
            index = int(device.rsplit(":", 1)[1])
        except ValueError:
            index = None
    if index is None:
        try:
            index = torch.cuda.current_device()
        except Exception:
            index = None
    name = f"cuda:{index}" if index is not None else "cuda"
    sm_count = vram = smem = 0
    try:
        props = torch.cuda.get_device_properties(device)
        name = props.name
        sm_count = props.multi_processor_count
        vram = props.total_memory
        smem = getattr(props, "shared_memory_per_multiprocessor", 0) or 0
    except Exception:
        # CPU-only test environments may monkey-patch is_available/capability
        # without providing CUDA device properties.
        defaults = {
            "hopper": (114, 85_000_000_000, 233_472),
            "blackwell": (132, 190_000_000_000, 233_472),
            "ada": (76, 16_000_000_000, 102_400),
            "ampere": (108, 40_000_000_000, 164_000),
        }
        sm_count, vram, smem = defaults.get(_family_from_cc(cc), (0, 0, 0))
    key = (name, cc, sm_count, vram, smem)
    return _build_spec(key, index)


def current_family() -> str:
    return get_device_spec().family
