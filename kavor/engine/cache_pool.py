import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from kavor.engine.block_manager import resident_blocks_per_seq
from kavor.engine.sequence import Sequence
from kavor.utils.logger import logger


@dataclass(frozen=True)
class CacheLayout:
    attn_slots: list[tuple[torch.nn.Module, int]]   # [(attention module, KV slot index)]
    linear_modules: list[torch.nn.Module]           # all linear-attention layers
    num_pools: int                                  # number of pools (= max layers per state group)
    num_blocks: int                                 # rows per pool (the range of block ids)
    block_size: int                                 # tokens per KV block
    page_bytes: int                                 # bytes per page per layer
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    dtype_size: int
    num_state_groups: int                           # number of state block groups for linear layers
    max_state_bytes: int                            # bytes used by the heaviest linear state
    extra_bytes: int = 0                            # per-block bytes for module-owned side caches (indexer, KV scales)


class CachePool:

    def __init__(self, model: torch.nn.Module, config, world_size: int):
        self.model = model
        self.config = config
        self.world_size = world_size
        self.layout: CacheLayout | None = None
        self.pools: torch.Tensor | None = None
        self.linear_state_len: list[int] = []
        # Per-block views into module-owned side caches (QSA compressed keys,
        # NemoChonk indexer / FP8 scales).  Each entry is
        # ``(view [num_blocks, per_block_elems], byte_offset, nbytes)`` packed
        # after the attention pages in one offload payload unit.
        self._extra_block_views: list[tuple[torch.Tensor, int, int]] = []
        self._extra_views_complete = True
        # Small GPU tensor cache for decode metadata (see prepare_linear_slot_ids).
        self._linear_slot_cache: dict[tuple, torch.Tensor] = {}

    # plan and allocate

    def plan(self, reserve: int = 0, num_blocks: int | None = None) -> CacheLayout:
        # model config
        text_config = self.config.text_config
        # When the model has fewer KV heads than TP ranks (MQA with TP>1, e.g.
        # NemoChonk's DSA layers), each rank keeps a replicated copy of the KV
        # head rather than splitting it.
        num_kv_heads = max(1, text_config.num_key_value_heads // self.world_size)
        head_dim = getattr(
            text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads)
        # Models may request a narrower KV cache dtype (e.g. NemoChonk's
        # dsa_fp8_kv_cache stores E4M3 with per-token side-cache scales).
        kv_dtype = getattr(self.model, "kv_cache_dtype", None) or text_config.dtype
        dtype_size = kv_dtype.itemsize

        # attenton modules
        attn_slots = self._collect_attention_slots()
        linear_modules = self._collect_linear_layers()
        
        # calculate page bytes
        max_state_bytes = max(
            (self._linear_state_nbytes(m) for m in linear_modules), default=0)
        attn_bytes_per_token = 2 * num_kv_heads * head_dim * dtype_size
        block_size = self._choose_block_size(max_state_bytes, attn_bytes_per_token)
        page_bytes = attn_bytes_per_token * block_size
        assert max_state_bytes <= page_bytes, (
            f"Linear state ({max_state_bytes} B) does not fit in one attention page ({page_bytes} B)")

        # calculate num blocks
        num_pools = len(attn_slots)
        num_state_groups = ((len(linear_modules) + num_pools - 1) // num_pools
                            if linear_modules else 0)
        # Side caches that follow the KV block lifecycle but live in their own
        # tensors (paged compressed index keys / FP8 per-token scales). They
        # are budgeted per block here so ``_probe_num_blocks`` keeps the pool
        # honest.
        extra_modules = self._collect_extra_cache_modules()
        extra_bytes = sum(m.extra_cache_bytes(block_size) for m in extra_modules)
        num_blocks = (self._probe_num_blocks(num_pools, page_bytes, reserve, extra_bytes)
                      if num_blocks is None
                      else self._all_reduce_int(num_blocks, dist.ReduceOp.MIN))
        if num_state_groups:
            assert num_blocks > num_state_groups, (
                f"Page pool has only {num_blocks} blocks but needs "
                f"{num_state_groups} reserved padding blocks plus at least one "
                "for requests; raise gpu_memory_utilization or lower max_model_len")

        self.layout = CacheLayout(
            attn_slots=attn_slots,
            linear_modules=linear_modules,
            num_pools=num_pools,
            num_blocks=num_blocks,
            block_size=block_size,
            page_bytes=page_bytes,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=kv_dtype,
            dtype_size=dtype_size,
            num_state_groups=num_state_groups,
            max_state_bytes=max_state_bytes,
            extra_bytes=extra_bytes,
        )
        return self.layout

    def allocate(self, reserve: int = 0, num_blocks: int | None = None) -> CacheLayout:
        self.unbind()
        layout = self.plan(reserve=reserve, num_blocks=num_blocks)
        self.pools = torch.empty(
            layout.num_pools, layout.num_blocks, layout.page_bytes, dtype=torch.uint8)

        self._bind_attention_pages(layout)
        self._bind_linear_state_pages(layout)
        for module in self._collect_extra_cache_modules():
            module.bind_extra_cache(layout)
        self._build_extra_block_views(layout)
        self._init_linear_state(layout)
        return layout

    def unbind(self):
        self._extra_block_views = []
        self._extra_views_complete = True
        self._linear_slot_cache.clear()
        if self.pools is None:
            return
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = [torch.empty(0, device="cuda") for _ in module.k_cache]
                module.v_cache = [torch.empty(0, device="cuda") for _ in module.v_cache]
            if hasattr(module, "state_shapes"):
                for name in self._state_attr_names(module):
                    setattr(module, name, torch.empty(0, device="cuda"))
            if hasattr(module, "release_extra_cache"):
                module.release_extra_cache()
        self.pools = None
        self.layout = None
        self.linear_state_len = []
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def max_concurrent(self) -> int:
        
        layout = self.layout
        assert layout is not None, "page pool has not been planned yet"
        # 每组线性状态各占一个 padding 块,不能分给请求。
        usable = layout.num_blocks - layout.num_state_groups
        return max(1, usable // resident_blocks_per_seq(1, layout.num_state_groups))

    @property
    def block_size(self) -> int:
        assert self.layout is not None, "page pool has not been planned yet"
        return self.layout.block_size

    @property
    def num_blocks(self) -> int:
        assert self.layout is not None, "page pool has not been planned yet"
        return self.layout.num_blocks

    @property
    def num_state_groups(self) -> int:
        assert self.layout is not None, "page pool has not been planned yet"
        return self.layout.num_state_groups

    @property
    def has_linear_attention(self) -> bool:
        assert self.layout is not None, "page pool has not been planned yet"
        return bool(self.layout.linear_modules)

    @property
    def linear_padding_slots(self) -> list[int] | None:
        """每个状态组一个 padding 块;None 表示模型没有线性注意力层。

        不同组必须指向不同的块:同一个 pool 的同一页会被不同组的状态区域复用,
        共用一块时 padding 行就会读到别的组写的字节。
        """
        if not self.has_linear_attention:
            return None
        start = self.num_blocks - self.num_state_groups
        return list(range(start, self.num_blocks))

    # offload payloads

    @property
    def supports_block_offload(self) -> bool:
        """Whether every module-owned side cache exposes per-block views."""
        return self._extra_views_complete

    @property
    def block_payload_bytes(self) -> int:
        assert self.layout is not None, "page pool has not been planned yet"
        layout = self.layout
        return layout.num_pools * layout.page_bytes + layout.extra_bytes

    def _build_extra_block_views(self, layout: CacheLayout):
        self._extra_block_views = []
        self._extra_views_complete = True
        modules = self._collect_extra_cache_modules()
        if not modules and layout.extra_bytes == 0:
            return
        offset = layout.num_pools * layout.page_bytes
        total = 0
        for module in modules:
            builder = getattr(module, "extra_cache_block_views", None)
            if builder is None:
                self._extra_views_complete = False
                continue
            for view in builder(layout):
                if view.dim() != 2 or view.shape[0] != layout.num_blocks:
                    raise ValueError(
                        f"{type(module).__name__}.extra_cache_block_views() must "
                        f"return [num_blocks, elems] views, got {tuple(view.shape)}")
                nbytes = view.shape[1] * view.element_size()
                self._extra_block_views.append((view, offset, nbytes))
                offset += nbytes
                total += nbytes
        if total != layout.extra_bytes:
            self._extra_views_complete = False

    def save_block_to_host(self, block_id: int, host_unit: torch.Tensor,
                           include_extra: bool = True, non_blocking: bool = False):
        """Copy one GPU page block into a host payload unit."""
        layout = self.layout
        assert layout is not None and self.pools is not None
        offset = 0
        page_bytes = layout.page_bytes
        for pool in range(layout.num_pools):
            host_unit[offset:offset + page_bytes].copy_(
                self.pools[pool, block_id], non_blocking=non_blocking)
            offset += page_bytes
        if include_extra:
            for view, extra_offset, nbytes in self._extra_block_views:
                dst = host_unit[extra_offset:extra_offset + nbytes].view(view.dtype)
                dst.copy_(view[block_id], non_blocking=non_blocking)

    def load_block_from_host(self, block_id: int, host_unit: torch.Tensor,
                             include_extra: bool = True, non_blocking: bool = False):
        """Copy a host payload unit back into one GPU page block."""
        layout = self.layout
        assert layout is not None and self.pools is not None
        offset = 0
        page_bytes = layout.page_bytes
        for pool in range(layout.num_pools):
            self.pools[pool, block_id].copy_(
                host_unit[offset:offset + page_bytes], non_blocking=non_blocking)
            offset += page_bytes
        if include_extra:
            for view, extra_offset, nbytes in self._extra_block_views:
                src = host_unit[extra_offset:extra_offset + nbytes].view(view.dtype)
                view[block_id].copy_(src, non_blocking=non_blocking)

    def copy_blocks(self, src_ids: list[int], dst_ids: list[int]):
        """Whole-page D2D copy across all layer pools; currently only the linear
        state handoff uses it (see copy_linear_states).

        Runs on the forward stream, so the caller must launch it before the step's forward.
        """
        if not src_ids:
            return
        self.pools[:, dst_ids] = self.pools[:, src_ids]

    # meta data

    def prepare_linear_slot_ids(self, seqs: list[Sequence]) -> torch.Tensor | None:
        """State block ids for this batch, shape [B, num_state_groups] (None without linear layers).

        Like block_table, this is batch metadata: the model only uses it for indexing,
        with no dict lookups and no GPU->CPU sync.
        """
        if self.linear_padding_slots is None:
            return None
        rows = []
        for seq in seqs:
            ids = seq.state_block_ids
            if ids is None:
                # Warmup builds fake sequences without the scheduler, so point them at the padding blocks
                assert not seq.block_table, (
                    f"Sequence {seq.seq_id} is about to run without state blocks: "
                    "they are allocated during prefill scheduling")
                rows.append(list(self.linear_padding_slots))
                continue
            assert len(ids) == self.num_state_groups, (
                f"Sequence {seq.seq_id} has {len(ids)} state blocks, "
                f"but the model needs {self.num_state_groups}")
            first_padding = self.num_blocks - self.num_state_groups
            assert all(0 <= i < first_padding for i in ids), (
                f"State block ids out of range ({ids}): valid range is [0, {first_padding}); "
                f"the last {self.num_state_groups} blocks are reserved for CUDA graphs")
            assert len(set(ids)) == len(ids), (
                f"Duplicate state blocks in one sequence ({ids}): "
                "block groups sharing a page would overwrite each other")
            rows.append(ids)
        key = tuple(tuple(row) for row in rows)
        cached = self._linear_slot_cache.get(key)
        if cached is not None:
            return cached
        tensor = torch.tensor(
            rows, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        if len(self._linear_slot_cache) >= 16:
            self._linear_slot_cache.clear()
        self._linear_slot_cache[key] = tensor
        return tensor
    
    def copy_linear_states(self, seqs: list[Sequence]):
        """Copy each sequence's pending linear state into its own mutable blocks;
        runs before that step's forward.

        When a sequence crosses a chunk boundary or hits a prefix snapshot, BlockManager
        records the frozen pages in ``state_copy_src`` and swaps empty blocks into
        ``state_block_ids``. The whole-page copy below also hands the old blocks' state
        ledger to the new ones, which keeps the check_linear_states self-check valid.
        """
        src_ids, dst_ids = [], []
        for seq in seqs:
            src = seq.state_copy_src
            if src is None:
                continue
            src_ids.extend(src)
            dst_ids.extend(seq.state_block_ids)
            for s, d in zip(src, seq.state_block_ids):
                self.linear_state_len[d] = self.linear_state_len[s]
        if src_ids:
            self.copy_blocks(src_ids, dst_ids)

    def check_linear_states(self, seqs: list[Sequence]):
        """Self-check before decode: each sequence's state blocks should stop exactly at len(seq) - 1 tokens.

        Block ids come from BlockManager; reuse or misalignment fails loudly here instead of
        silently producing garbage.
        """
        if self.linear_padding_slots is None:
            return
        for seq in seqs:
            assert seq.state_block_ids is not None, (
                f"Sequence {seq.seq_id} is about to decode without state blocks")
            got, want = self.linear_state_len[seq.state_block_ids[0]], len(seq) - 1
            assert got == want, (
                f"Sequence {seq.seq_id} has a misaligned state: blocks {seq.state_block_ids} "
                f"stopped at token {got}, but this step handles token {want} "
                "(did prefill not run? did a prefix-cache hit skip the prefix? "
                "was it preempted without re-prefill?)")

    def record_linear_states(self, seqs: list[Sequence]):
        """Record how many tokens each sequence's state blocks have consumed.

        Pure host-side bookkeeping: no GPU work and no synchronization.
        """
        if self.linear_padding_slots is None:
            return
        for seq in seqs:
            if seq.state_block_ids is None:
                continue
            for block_id in seq.state_block_ids:
                self.linear_state_len[block_id] = seq.num_cached_tokens + seq.num_scheduled_tokens

    # layout planning

    @staticmethod
    def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
        strides = []
        acc = 1
        for size in reversed(shape):
            strides.append(acc)
            acc *= size
        return tuple(reversed(strides))

    @staticmethod
    def _state_attr_names(module) -> tuple[str, ...]:
        """Names of a module's packed state buffers; defaults to the GDN conv/recurrent pair."""
        return tuple(getattr(module, "state_attr_names", ("conv_pool", "recurrent_pool")))

    @classmethod
    def _state_regions(cls, module) -> tuple[list[tuple[str, tuple[int, ...], torch.dtype, int]], int]:
        """``[(attr, shape, dtype, offset_bytes)]`` packed at the head of a state page."""
        names = cls._state_attr_names(module)
        assert len(names) == len(module.state_shapes) == len(module.state_dtypes), (
            f"{type(module).__name__}: state_attr_names ({names}) must match state_shapes")
        regions = []
        offset = 0
        for name, shape, dtype in zip(names, module.state_shapes, module.state_dtypes):
            offset = (offset + dtype.itemsize - 1) // dtype.itemsize * dtype.itemsize
            regions.append((name, tuple(shape), dtype, offset))
            offset += math.prod(shape) * dtype.itemsize
        return regions, offset

    @classmethod
    def _linear_state_nbytes(cls, module) -> int:
        """Bytes a linear-attention layer's state page needs (regions packed in order)."""
        return cls._state_regions(module)[1]

    def _collect_extra_cache_modules(self) -> list[torch.nn.Module]:
        return [m for m in self.model.modules() if hasattr(m, "extra_cache_bytes")]

    def _all_reduce_int(self, value: int, op) -> int:
        """All ranks must agree on block_size/num_blocks, otherwise the block tables will not line up."""
        if self.world_size == 1:
            return value
        t = torch.tensor([value], dtype=torch.int64, device="cuda")
        dist.all_reduce(t, op=op)
        return int(t.item())

    def _collect_attention_slots(self) -> list[tuple[torch.nn.Module, int]]:
        """List every attention KV slot in model order; each slot will own one layer page pool."""
        slots = []
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                slots.extend((module, i) for i in range(module.num_kv_slots))
        assert slots, "Pure linear-attention models have no page-pool layout yet; not supported"
        return slots

    def _collect_linear_layers(self) -> list[torch.nn.Module]:
        return [m for m in self.model.modules() if hasattr(m, "state_shapes")]

    def _choose_block_size(self, max_state_bytes: int, attn_bytes_per_token: int) -> int:
        """Increase the attention logical block_size so one attention page can hold one linear state.

        Any shortfall is padded on the state page (see _bind_state_page).
        FlashAttention's paged KV requires page_block_size to be a multiple of 256.
        """
        block_size = self.config.kvcache_block_size
        if max_state_bytes == 0:
            return block_size
        need = (max_state_bytes + attn_bytes_per_token - 1) // attn_bytes_per_token
        block_size = max(block_size, ((need + 255) // 256) * 256)
        return self._all_reduce_int(block_size, dist.ReduceOp.MAX)

    def _probe_num_blocks(self, num_pools: int, page_bytes: int, reserve: int = 0,
                          extra_bytes: int = 0) -> int:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()      # peak == current from here on
        free, total = torch.cuda.mem_get_info()
        used = total - free                       # weights + CUDA context/NCCL, i.e. not page pool
        budget = int(total * self.config.gpu_memory_utilization - used) - reserve
        num_blocks = self._all_reduce_int(
            budget // (num_pools * page_bytes + extra_bytes), dist.ReduceOp.MIN)
        assert num_blocks >= 2, (
            f"Page pool fits only {num_blocks} blocks, below the minimum of 2 "
            "(at least 1 for requests plus one padding block per linear state group). "
            f"The activation reserve is {reserve / 2**20:.0f} MB and the memory budget "
            f"(total * gpu_memory_utilization - used) is "
            f"{(total * self.config.gpu_memory_utilization - used) / 2**30:.2f} GiB; "
            "lower --max-num-seqs / --max-model-len / --gpu-memory-utilization")
        return num_blocks

    # memory binding

    def _bind_attention_pages(self, layout: CacheLayout):
        """Attention slot i maps to pool i; K lives in the first half of each page, V in the second half."""
        block_elems = layout.block_size * layout.num_kv_heads * layout.head_dim
        block_stride = layout.page_bytes // layout.dtype_size
        inner = (layout.num_kv_heads * layout.head_dim, layout.head_dim, 1)
        shape = (layout.num_blocks, layout.block_size, layout.num_kv_heads, layout.head_dim)
        for pool, (module, slot) in enumerate(layout.attn_slots):
            flat = self.pools[pool].view(layout.dtype)
            base = flat.storage_offset()
            module.k_cache[slot] = flat.as_strided(shape, (block_stride, *inner), base)
            module.v_cache[slot] = flat.as_strided(
                shape, (block_stride, *inner), base + block_elems)

    def _bind_linear_state_pages(self, layout: CacheLayout):
        """Linear layer j maps to pool j % num_pools; layers in the same group share one state block id."""
        for j, module in enumerate(layout.linear_modules):
            module.state_group = j // layout.num_pools
            self._bind_state_page(module, self.pools[j % layout.num_pools], layout)

    def _bind_state_page(self, module, pool: torch.Tensor, layout: CacheLayout):
        regions, state_bytes = self._state_regions(module)
        assert state_bytes <= layout.page_bytes, (
            f"Linear state ({state_bytes} B) does not fit in one page ({layout.page_bytes} B)")
        for _, _, dtype, _ in regions:
            assert layout.page_bytes % dtype.itemsize == 0, (
                f"page size {layout.page_bytes} is not a multiple of {dtype}")

        for name, shape, dtype, offset in regions:
            assert offset % dtype.itemsize == 0
            flat = pool.view(dtype)
            view = flat.as_strided(
                (layout.num_blocks, *shape),
                (layout.page_bytes // dtype.itemsize, *self._contiguous_strides(shape)),
                flat.storage_offset() + offset // dtype.itemsize,
            )
            setattr(module, name, view)

    def _init_linear_state(self, layout: CacheLayout):
        """Initialize the state ledger; zero every padding block so padding rows are harmless."""
        self.linear_state_len = [-1] * layout.num_blocks
        if not layout.linear_modules:
            return
        self.pools[:, self.linear_padding_slots] = 0

    def log_summary(self):
        layout = self.layout
        assert layout is not None, "page pool has not been allocated yet"
        usable_blocks = layout.num_blocks - layout.num_state_groups
        kv_tokens = usable_blocks * layout.block_size
        max_model_len = self.config.max_model_len
        logger.info(
            "GPU KV cache size: %s tokens, Maximum concurrency for %s tokens per request: %.2fx",
            f"{kv_tokens:,}", f"{max_model_len:,}", kv_tokens / max_model_len)
        logger.info(
            "Unified page pool: %d blocks x %d layer pages x %.2f MB = %.2f GB "
            "(block_size=%d, kv_dtype=%s, %.1f KB per token per layer)",
            layout.num_blocks, layout.num_pools, layout.page_bytes / 2**20,
            layout.num_blocks * layout.num_pools * layout.page_bytes / 2**30,
            layout.block_size, layout.dtype,
            layout.page_bytes / layout.block_size / 1024,
        )
        if layout.linear_modules:
            logger.info(
                "Linear attention state: %.2f MB per layer across %d layers, split into "
                "%d block groups of %d layers, with %.2f MB of page padding per layer",
                layout.max_state_bytes / 2**20, len(layout.linear_modules),
                layout.num_state_groups, layout.num_pools,
                (layout.page_bytes - layout.max_state_bytes) / 2**20,
            )
        if layout.extra_bytes:
            logger.info(
                "Module-owned side caches (indexer / KV scales): %.2f MB per block, %.2f GB total",
                layout.extra_bytes / 2**20,
                layout.extra_bytes * layout.num_blocks / 2**30,
            )
