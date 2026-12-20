"""Tiered KV cache offload: GPU page pool -> CPU memory -> disk.

The GPU page pool is still the only place attention kernels read from.  When a
page holding cached prefix KV (or a linear-attention state snapshot) is about to
be reused, the planner in this module decides whether to keep a copy on the host
tier and records copy operations.  Prefix-cache hits whose pages are no longer
resident on the GPU are restored from the host tier before the next forward.

Rank 0 owns the planner (metadata, LRU policy, slot allocation) and ships the
concrete operation list to every TP rank through the existing ``run`` call.  Each
rank executes the same operations against its own KV shard and its own CPU/disk
storage, so the decisions stay bit-for-bit aligned across ranks.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import OrderedDict
from dataclasses import dataclass

import torch

from kavor.utils.logger import logger

CPU_TIER = "cpu"
DISK_TIER = "disk"


@dataclass(frozen=True, slots=True)
class OffloadOp:
    """One batch of block copies executed by :class:`KVOffloadExecutor`.

    ``src`` and ``dst`` have the same length.  Depending on ``kind``:

    * ``gpu_to_cpu`` / ``gpu_to_disk``: src = GPU block ids, dst = host slots.
    * ``cpu_to_disk``: src = CPU unit slots, dst = disk unit slots.
    * ``cpu_to_gpu`` / ``disk_to_gpu``: src = host slots, dst = GPU block ids.
    """

    kind: str
    src: tuple[int, ...]
    dst: tuple[int, ...]
    include_extra: bool = True


class _TierEntry:
    __slots__ = ("kind", "token_ids", "tier", "slots", "pins")

    def __init__(self, kind: str, tier: str, slots: list[int], token_ids):
        self.kind = kind
        self.tier = tier
        self.slots = list(slots)
        self.token_ids = token_ids
        self.pins = 0


class KVOffloadPlanner:
    """Host-tier metadata and eviction policy (pure CPU, rank 0 only)."""

    def __init__(
        self,
        unit_bytes: int,
        cpu_units: int,
        disk_units: int,
        num_state_groups: int = 0,
    ):
        if unit_bytes <= 0:
            raise ValueError(f"unit_bytes must be positive, got {unit_bytes}")
        self.unit_bytes = int(unit_bytes)
        self.num_state_groups = int(num_state_groups)
        self.capacity = {
            CPU_TIER: max(0, int(cpu_units)),
            DISK_TIER: max(0, int(disk_units)),
        }
        self.free = {
            CPU_TIER: list(range(self.capacity[CPU_TIER])),
            DISK_TIER: list(range(self.capacity[DISK_TIER])),
        }
        self.lru: dict[str, OrderedDict] = {
            CPU_TIER: OrderedDict(),
            DISK_TIER: OrderedDict(),
        }
        # key = (kind, block_hash) -> _TierEntry
        self.entries: dict[tuple[str, object], _TierEntry] = {}
        self.pending_ops: list[OffloadOp] = []
        self._deferred_free = {CPU_TIER: [], DISK_TIER: []}
        self._deferred_unpins: list[tuple[str, object]] = []
        self.stats = {
            "kv_saved_cpu": 0,
            "kv_saved_disk": 0,
            "state_saved_cpu": 0,
            "state_saved_disk": 0,
            "kv_loaded_cpu": 0,
            "kv_loaded_disk": 0,
            "state_loaded_cpu": 0,
            "state_loaded_disk": 0,
            "cpu_to_disk": 0,
            "evicted_cpu": 0,
            "evicted_disk": 0,
            "kv_save_skipped": 0,
            "state_save_skipped": 0,
        }

    @property
    def enabled(self) -> bool:
        return self.capacity[CPU_TIER] > 0 or self.capacity[DISK_TIER] > 0

    # ------------------------------------------------------------ lookups

    @staticmethod
    def _key(kind: str, block_hash):
        return kind, block_hash

    @staticmethod
    def _tokens_match(entry: _TierEntry, token_ids) -> bool:
        if token_ids is None or entry.token_ids is None:
            return True
        return tuple(token_ids) == entry.token_ids

    def has_kv(self, block_hash, token_ids=None) -> bool:
        entry = self.entries.get(self._key("kv", block_hash))
        return entry is not None and self._tokens_match(entry, token_ids)

    def has_state(self, block_hash) -> bool:
        return self._key("state", block_hash) in self.entries

    def pin_kv(self, block_hash, token_ids=None) -> bool:
        entry = self.entries.get(self._key("kv", block_hash))
        if entry is None or not self._tokens_match(entry, token_ids):
            return False
        entry.pins += 1
        return True

    def pin_state(self, block_hash) -> bool:
        entry = self.entries.get(self._key("state", block_hash))
        if entry is None:
            return False
        entry.pins += 1
        return True

    # ------------------------------------------------------------ slot pool

    def _evict_one(self, tier: str) -> bool:
        lru = self.lru[tier]
        victim_key = None
        victim = None
        for key in lru:
            entry = self.entries.get(key)
            if entry is not None and entry.pins == 0:
                victim_key = key
                victim = entry
                break
        if victim is None:
            return False
        lru.pop(victim_key)
        self.entries.pop(victim_key, None)

        if tier == CPU_TIER and self.capacity[DISK_TIER] > 0:
            disk_slots = self._alloc_units(DISK_TIER, len(victim.slots))
            if disk_slots is not None:
                self.pending_ops.append(OffloadOp(
                    "cpu_to_disk", tuple(victim.slots), disk_slots, False))
                self.free[CPU_TIER].extend(victim.slots)
                victim.tier = DISK_TIER
                victim.slots = list(disk_slots)
                self.entries[victim_key] = victim
                self.lru[DISK_TIER][victim_key] = None
                self.stats["cpu_to_disk"] += 1
                return True

        self.free[tier].extend(victim.slots)
        self.stats[f"evicted_{tier}"] += 1
        return True

    def _alloc_units(self, tier: str, units: int) -> tuple[int, ...] | None:
        if units <= 0 or units > self.capacity[tier]:
            return None
        free = self.free[tier]
        if len(free) < units:
            reclaimable = len(free) + sum(
                len(entry.slots)
                for key, entry in (
                    (key, self.entries.get(key)) for key in self.lru[tier])
                if entry is not None and entry.pins == 0)
            if reclaimable < units:
                # Do not evict entries when the allocation still cannot fit.
                return None
        while len(free) < units:
            if not self._evict_one(tier):
                return None
        return tuple(free.pop() for _ in range(units))

    def _insert(self, key, kind: str, tier: str, slots: list[int], token_ids) -> None:
        entry = _TierEntry(kind, tier, slots, token_ids)
        self.entries[key] = entry
        self.lru[tier][key] = None

    # ------------------------------------------------------------ save paths

    def plan_save_kv(self, block_hash, token_ids, src_block: int) -> bool:
        key = self._key("kv", block_hash)
        if key in self.entries:
            return True
        tokens = None if token_ids is None else tuple(token_ids)
        for tier, prefix in ((CPU_TIER, "kv_saved_cpu"), (DISK_TIER, "kv_saved_disk")):
            if self.capacity[tier] <= 0:
                continue
            slots = self._alloc_units(tier, 1)
            if slots is None:
                continue
            kind = "gpu_to_cpu" if tier == CPU_TIER else "gpu_to_disk"
            self.pending_ops.append(OffloadOp(
                kind, (int(src_block),), slots, True))
            self._insert(key, "kv", tier, list(slots), tokens)
            self.stats[prefix] += 1
            return True
        self.stats["kv_save_skipped"] += 1
        return False

    def plan_save_state(self, state_hash, src_blocks) -> bool:
        key = self._key("state", state_hash)
        if key in self.entries:
            return True
        src = tuple(int(block_id) for block_id in src_blocks)
        units = len(src)
        if units == 0:
            return False
        for tier, prefix in ((CPU_TIER, "state_saved_cpu"),
                             (DISK_TIER, "state_saved_disk")):
            if self.capacity[tier] < units:
                continue
            slots = self._alloc_units(tier, units)
            if slots is None:
                continue
            kind = "gpu_to_cpu" if tier == CPU_TIER else "gpu_to_disk"
            self.pending_ops.append(OffloadOp(kind, src, slots, False))
            self._insert(key, "state", tier, list(slots), None)
            self.stats[prefix] += 1
            return True
        self.stats["state_save_skipped"] += 1
        return False

    # ------------------------------------------------------------ load paths

    def plan_load_kv(self, block_hash, dst_block: int, token_ids=None) -> bool:
        key = self._key("kv", block_hash)
        entry = self.entries.get(key)
        if entry is None or not self._tokens_match(entry, token_ids):
            return False
        tier = entry.tier
        self.lru[tier].pop(key, None)
        del self.entries[key]
        if tier == CPU_TIER:
            self.pending_ops.append(OffloadOp(
                "cpu_to_gpu", tuple(entry.slots), (int(dst_block),), True))
            # H2D may be asynchronous on the compute stream; keep the host
            # slots reserved until the step completes.
            self._deferred_free[CPU_TIER].extend(entry.slots)
        else:
            self.pending_ops.append(OffloadOp(
                "disk_to_gpu", tuple(entry.slots), (int(dst_block),), True))
            # Disk reads are synchronous in the executor, so the slot is free
            # as soon as its op has been appended; later ops were appended after.
            self.free[DISK_TIER].extend(entry.slots)
        self.stats[f"kv_loaded_{tier}"] += 1
        return True

    def plan_load_state(self, state_hash, dst_blocks) -> bool:
        key = self._key("state", state_hash)
        entry = self.entries.get(key)
        if entry is None:
            return False
        dst = tuple(int(block_id) for block_id in dst_blocks)
        if len(entry.slots) != len(dst):
            return False
        tier = entry.tier
        self.lru[tier].move_to_end(key)
        if tier == CPU_TIER:
            self.pending_ops.append(OffloadOp(
                "cpu_to_gpu", tuple(entry.slots), dst, False))
        else:
            self.pending_ops.append(OffloadOp(
                "disk_to_gpu", tuple(entry.slots), dst, False))
        # The snapshot entry stays cached for other sequences; the caller pins
        # it while scheduling and this unpin lands once the ops have executed.
        if entry.pins > 0:
            self._deferred_unpins.append(key)
        self.stats[f"state_loaded_{tier}"] += 1
        return True

    # ------------------------------------------------------------ lifecycle

    def take_ops(self) -> list[OffloadOp]:
        ops = self.pending_ops
        self.pending_ops = []
        return ops

    def commit(self) -> None:
        """Apply bookkeeping for ops that have already been executed."""
        for tier in (CPU_TIER, DISK_TIER):
            pending = self._deferred_free[tier]
            if pending:
                self.free[tier].extend(pending)
                self._deferred_free[tier] = []
        if self._deferred_unpins:
            for key in self._deferred_unpins:
                entry = self.entries.get(key)
                if entry is not None and entry.pins > 0:
                    entry.pins -= 1
            self._deferred_unpins = []

    def summary(self) -> str:
        used_cpu = self.capacity[CPU_TIER] - len(self.free[CPU_TIER])
        used_disk = self.capacity[DISK_TIER] - len(self.free[DISK_TIER])
        return (
            f"cpu={used_cpu}/{self.capacity[CPU_TIER]} units, "
            f"disk={used_disk}/{self.capacity[DISK_TIER]} units, "
            f"kv_saved={self.stats['kv_saved_cpu'] + self.stats['kv_saved_disk']}, "
            f"state_saved={self.stats['state_saved_cpu'] + self.stats['state_saved_disk']}, "
            f"kv_loaded={self.stats['kv_loaded_cpu'] + self.stats['kv_loaded_disk']}, "
            f"state_loaded={self.stats['state_loaded_cpu'] + self.stats['state_loaded_disk']}, "
            f"cpu_spilled={self.stats['cpu_to_disk']}, "
            f"evicted={self.stats['evicted_cpu'] + self.stats['evicted_disk']}, "
            f"skipped={self.stats['kv_save_skipped'] + self.stats['state_save_skipped']}"
        )


def _alloc_host_bytes(nbytes: int, pin_memory: bool, cuda_device: bool,
                      label: str, rank: int) -> tuple[torch.Tensor, bool]:
    if pin_memory and cuda_device and torch.cuda.is_available():
        try:
            tensor = torch.empty(
                nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            return tensor, True
        except (RuntimeError, MemoryError) as exc:
            logger.warning(
                "Failed to pin %.2f MiB of host KV offload memory on rank %d "
                "(%s, %s); falling back to pageable memory",
                nbytes / 2**20, rank, label, exc)
    try:
        return torch.empty(nbytes, dtype=torch.uint8, device="cpu"), False
    except (RuntimeError, MemoryError) as exc:
        raise RuntimeError(
            f"failed to allocate {nbytes / 2**30:.2f} GiB of host KV offload "
            f"memory ({label}) on rank {rank}; lower the kv_offload budget") from exc


class KVOffloadExecutor:
    """Per-rank GPU <-> host/disk copy engine."""

    def __init__(self, cache_pool, layout, config, rank: int, world_size: int,
                 device=None):
        self.cache = cache_pool
        self.rank = int(rank)
        self.unit_bytes = int(
            layout.num_pools * layout.page_bytes + layout.extra_bytes)
        self.device = torch.device(device) if device is not None else torch.device("cuda")
        is_cuda = self.device.type == "cuda"
        self.cpu_units = max(0, int(getattr(config, "kv_offload_cpu_units", 0) or 0))
        self.disk_units = max(0, int(getattr(config, "kv_offload_disk_units", 0) or 0))
        pin_memory = bool(getattr(config, "kv_offload_pin_memory", True))

        self.cpu_buffer: torch.Tensor | None = None
        self.cpu_pinned = False
        if self.cpu_units > 0:
            nbytes = self.cpu_units * self.unit_bytes
            buffer, self.cpu_pinned = _alloc_host_bytes(
                nbytes, pin_memory, is_cuda, "kv-cpu", self.rank)
            self.cpu_buffer = buffer.view(self.cpu_units, self.unit_bytes)
            logger.info(
                "[rank %d] KV offload CPU tier: %.2f GiB / %d units (%s)",
                self.rank, nbytes / 2**30, self.cpu_units,
                "pinned" if self.cpu_pinned else "pageable")

        self.disk_fd: int | None = None
        self.disk_path: str | None = None
        self.disk_dir: str | None = None
        self.disk_staging: torch.Tensor | None = None
        self.disk_staging_pinned = False
        if self.disk_units > 0:
            disk_dir = getattr(config, "kv_offload_disk_dir", None)
            if not disk_dir:
                base = os.environ.get("KAVOR_CACHE_DIR")
                if not base:
                    base = os.path.join(os.path.expanduser("~"), ".cache", "kavor")
                disk_dir = os.path.join(base, "kv_offload")
            self.disk_dir = disk_dir
            os.makedirs(disk_dir, exist_ok=True)
            needed_total = self.disk_units * self.unit_bytes * max(1, world_size)
            free = shutil.disk_usage(disk_dir).free
            if free < needed_total:
                raise RuntimeError(
                    f"KV offload disk tier needs {needed_total / 2**30:.2f} GiB "
                    f"under {disk_dir}, but only {free / 2**30:.2f} GiB is free; "
                    "lower --kv-offload-disk-gb or free disk space")
            fd, path = tempfile.mkstemp(
                prefix=f"kavor-kv-r{self.rank}-", suffix=".bin", dir=disk_dir)
            self.disk_fd = fd
            self.disk_path = path
            staging, self.disk_staging_pinned = _alloc_host_bytes(
                self.unit_bytes, pin_memory, is_cuda, "kv-disk-staging", self.rank)
            self.disk_staging = staging
            logger.info(
                "[rank %d] KV offload disk tier: %.2f GiB / %d units under %s",
                self.rank, self.disk_units * self.unit_bytes / 2**30,
                self.disk_units, disk_dir)

        self.stats = {
            "gpu_to_cpu": 0, "gpu_to_disk": 0, "cpu_to_disk": 0,
            "cpu_to_gpu": 0, "disk_to_gpu": 0, "bytes_copied": 0,
        }

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _as_byte_view(tensor: torch.Tensor) -> memoryview:
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        return memoryview(tensor.detach().numpy()).cast("B")

    def _disk_write(self, slot: int, tensor: torch.Tensor) -> None:
        assert self.disk_fd is not None
        assert 0 <= slot < self.disk_units, (
            f"disk slot {slot} out of range [0, {self.disk_units})")
        offset = slot * self.unit_bytes
        view = self._as_byte_view(tensor)
        if len(view) < self.unit_bytes:
            raise ValueError(
                f"disk write needs {self.unit_bytes} bytes, got {len(view)}")
        written = 0
        while written < self.unit_bytes:
            n = os.pwrite(self.disk_fd, view[written:self.unit_bytes], offset + written)
            if n <= 0:
                raise OSError(f"short pwrite to {self.disk_path} at offset {offset + written}")
            written += n
        self.stats["bytes_copied"] += self.unit_bytes

    def _disk_read(self, slot: int, tensor: torch.Tensor) -> None:
        assert self.disk_fd is not None
        assert 0 <= slot < self.disk_units, (
            f"disk slot {slot} out of range [0, {self.disk_units})")
        offset = slot * self.unit_bytes
        view = self._as_byte_view(tensor)
        if len(view) < self.unit_bytes:
            raise ValueError(
                f"disk read needs {self.unit_bytes} bytes, got {len(view)}")
        read = 0
        preadv = getattr(os, "preadv", None)
        while read < self.unit_bytes:
            if preadv is not None:
                n = preadv(
                    self.disk_fd, [view[read:self.unit_bytes]], offset + read)
            else:
                chunk = os.pread(
                    self.disk_fd, self.unit_bytes - read, offset + read)
                n = len(chunk)
                if n:
                    view[read:read + n] = chunk
            if n <= 0:
                raise EOFError(
                    f"truncated KV offload file {self.disk_path} at offset {offset + read}")
            read += n
        self.stats["bytes_copied"] += self.unit_bytes

    def _execute_op(self, op: OffloadOp) -> None:
        kind = op.kind
        if kind == "gpu_to_cpu":
            if self.cpu_buffer is None:
                raise RuntimeError("KV offload op needs a CPU tier that is not configured")
            for src_block, dst_slot in zip(op.src, op.dst):
                self.cache.save_block_to_host(
                    int(src_block), self.cpu_buffer[dst_slot],
                    include_extra=op.include_extra, non_blocking=False)
                self.stats["bytes_copied"] += self.unit_bytes
            self.stats[kind] += len(op.src)
        elif kind == "gpu_to_disk":
            if self.disk_staging is None:
                raise RuntimeError("KV offload op needs a disk tier that is not configured")
            for src_block, dst_slot in zip(op.src, op.dst):
                self.cache.save_block_to_host(
                    int(src_block), self.disk_staging,
                    include_extra=op.include_extra, non_blocking=False)
                self._disk_write(int(dst_slot), self.disk_staging)
            self.stats[kind] += len(op.src)
        elif kind == "cpu_to_disk":
            if self.cpu_buffer is None or self.disk_staging is None:
                raise RuntimeError("KV offload cpu_to_disk without both tiers")
            for src_slot, dst_slot in zip(op.src, op.dst):
                self._disk_write(int(dst_slot), self.cpu_buffer[int(src_slot)])
            self.stats[kind] += len(op.src)
        elif kind == "cpu_to_gpu":
            if self.cpu_buffer is None:
                raise RuntimeError("KV offload op needs a CPU tier that is not configured")
            non_blocking = self.cpu_pinned and self.device.type == "cuda"
            for src_slot, dst_block in zip(op.src, op.dst):
                self.cache.load_block_from_host(
                    int(dst_block), self.cpu_buffer[int(src_slot)],
                    include_extra=op.include_extra, non_blocking=non_blocking)
                self.stats["bytes_copied"] += self.unit_bytes
            self.stats[kind] += len(op.src)
        elif kind == "disk_to_gpu":
            if self.disk_staging is None:
                raise RuntimeError("KV offload op needs a disk tier that is not configured")
            for src_slot, dst_block in zip(op.src, op.dst):
                self._disk_read(int(src_slot), self.disk_staging)
                self.cache.load_block_from_host(
                    int(dst_block), self.disk_staging,
                    include_extra=op.include_extra, non_blocking=False)
            self.stats[kind] += len(op.src)
        else:
            raise ValueError(f"unknown KV offload op kind: {kind!r}")

    # ------------------------------------------------------------ public API

    def execute(self, ops) -> None:
        for op in ops:
            self._execute_op(op)

    def close(self) -> None:
        if self.disk_fd is not None:
            try:
                os.close(self.disk_fd)
            except OSError:
                pass
            self.disk_fd = None
        if self.disk_path is not None:
            try:
                os.unlink(self.disk_path)
            except OSError:
                pass
            self.disk_path = None

    def summary(self) -> str:
        return (
            f"ops(g2c={self.stats['gpu_to_cpu']}, g2d={self.stats['gpu_to_disk']}, "
            f"c2d={self.stats['cpu_to_disk']}, c2g={self.stats['cpu_to_gpu']}, "
            f"d2g={self.stats['disk_to_gpu']}), "
            f"copied={self.stats['bytes_copied'] / 2**30:.2f} GiB"
        )
