import hashlib
import pickle
from collections import deque

from kavor.engine.sequence import Sequence
from kavor.utils.logger import logger

NONE_HASH = -1


def resident_blocks_per_seq(num_kv_blocks: int, num_state_groups: int) -> int:
    return num_kv_blocks + num_state_groups


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        has_linear_attention: bool = False,
        num_state_groups: int = 0,
        disable_cache: bool = False,
        kv_offload=None,
    ):
        self.block_size = block_size
        self.kv_offload = kv_offload
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.linear_hash_to_block_id: dict[int, list[int]] = dict()
        self.has_linear_attention = has_linear_attention
        self.num_state_groups = num_state_groups if has_linear_attention else 0
        self.enable_prefix_cache = not disable_cache
        # 每个状态组独占一个 padding 块。各组若共用同一块,同一个 pool 里不同组的
        # 状态区域就会互相覆盖:profiling / CUDA graph 的补齐行会读到别的组写下的
        # 字节(PLE 读到 GDN 的 fp32 状态),产生 NaN 和越界专家号。
        self.padding_block_ids = (
            list(range(num_blocks - self.num_state_groups, num_blocks))
            if self.num_state_groups else [])
        free_end = num_blocks - self.num_state_groups
        assert free_end > 0, (
            f"页池只有 {num_blocks} 块,不够给 {self.num_state_groups} 个线性状态组"
            "各留一个占位块:调大 gpu_memory_utilization 或减小 max_model_len")
        self.free_block_ids: deque[int] = deque(range(free_end))
        self.used_block_ids: set[int] = set()
        # prefix cache 命中统计:每个请求开始 prefill 时累计一次
        self.prefix_cache_hit_tokens = 0
        self.prefix_cache_prompt_tokens = 0
        # chunk 快照可见性:冻结过的快照数 / 因缺页没留快照的边界数
        self.linear_state_cached = 0
        self.linear_state_skipped = 0
        self.linear_state_shortage_warned = False
        # 最近一次 can_allocate_prefill 的完整计划(含 host 层命中的块);
        # allocate_prefill 紧跟着消费它,避免重复哈希和丢失 host 命中信息。
        self._prefill_plans: dict[int, dict] = {}

    @classmethod
    def hash_block_tokens(cls, parent_block_hash: int, curr_block_token_ids: list[int], extra_keys=None):
        if not parent_block_hash:
            parent_block_hash = NONE_HASH
        curr_block_token_ids_tuple = tuple(curr_block_token_ids)
        hush_group = (parent_block_hash, curr_block_token_ids_tuple, extra_keys)
        return hashlib.sha256(pickle.dumps(hush_group, protocol=5)).digest()

    def allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1:
            block_hash = block.hash
            kv_block = self.hash_to_block_id.get(block_hash) == block_id
            state_ids = self.linear_hash_to_block_id.get(block_hash)
            state_block = state_ids is not None and block_id in state_ids
            if self.kv_offload is not None:
                if kv_block:
                    self.kv_offload.plan_save_kv(
                        block_hash, block.token_ids, block_id)
                if state_block:
                    self.kv_offload.plan_save_state(block_hash, state_ids)
            if kv_block:
                del self.hash_to_block_id[block_hash]
            if state_block:
                del self.linear_hash_to_block_id[block_hash]
                for other in state_ids:
                    self.blocks[other].hash = -1
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def _hold_block(self, block_id: int):
        """让一条序列持有一块页:已被别的序列持有就加引用,否则从 free list 里拿回来。"""
        block = self.blocks[block_id]
        if block_id in self.used_block_ids:
            block.ref_count += 1
        else:
            block.ref_count = 1
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)

    def _release_block(self, block_id: int):
        """引用减一;归零的页回到 free list 尾部(最近用过,最后被逐出)。"""
        block = self.blocks[block_id]
        block.ref_count -= 1
        if block.ref_count == 0:
            self.deallocate_block(block_id)

    def _prefill_prefix_chain(self, seq: Sequence):
        """Longest cached prefix chain, allowing blocks that live in the host tier.

        Entries are ``(block_hash, gpu_block_id or None, token_ids)``; ``None``
        marks a block that is only present in CPU memory / disk and must be
        restored into a fresh GPU block during allocation.
        """
        chain = []
        prefix_hash_id = NONE_HASH
        offload = self.kv_offload
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            prefix_hash_id = self.hash_block_tokens(
                prefix_hash_id, token_ids, seq.block_media_hashes(i))
            block_id = self.hash_to_block_id.get(prefix_hash_id, -1)
            if block_id != -1 and self.blocks[block_id].token_ids == token_ids:
                chain.append((prefix_hash_id, block_id, token_ids))
                continue
            if offload is not None and offload.has_kv(prefix_hash_id, token_ids):
                chain.append((prefix_hash_id, None, token_ids))
                continue
            break
        return chain

    def can_allocate_prefill(self, seq: Sequence):
        num_cached_blocks = 0
        state_ids = None
        state_host_hash = None
        chain = []
        num_needed_blocks = seq.num_blocks

        if self.enable_prefix_cache:
            chain = self._prefill_prefix_chain(seq)
            if self.has_linear_attention:
                for i in range(len(chain) - 1, -1, -1):
                    block_hash = chain[i][0]
                    state_ids = self.linear_hash_to_block_id.get(block_hash)
                    if state_ids is not None:
                        num_cached_blocks = i + 1
                        break
                    if (self.kv_offload is not None
                            and self.kv_offload.has_state(block_hash)):
                        state_ids = None
                        state_host_hash = block_hash
                        num_cached_blocks = i + 1
                        break
            else:
                num_cached_blocks = len(chain)
            num_needed_blocks -= sum(
                1 for _, block_id, _ in chain[:num_cached_blocks]
                if block_id is not None and block_id in self.used_block_ids)
            if state_ids is not None:
                # A cached linear-state snapshot is held on top of the new state
                # blocks; count snapshot pages that currently sit in the free list.
                num_needed_blocks += sum(
                    1 for block_id in state_ids
                    if block_id not in self.used_block_ids)
        num_needed_blocks = resident_blocks_per_seq(num_needed_blocks, self.num_state_groups)
        # lack of enough blocks for prefill
        if len(self.free_block_ids) < num_needed_blocks:
            self._prefill_plans.pop(seq.seq_id, None)
            return -1, None
        self._prefill_plans[seq.seq_id] = {
            "num_tokens": seq.num_tokens,
            "num_cached_blocks": num_cached_blocks,
            "chain": chain[:num_cached_blocks],
            "state_ids": state_ids,
            "state_host_hash": state_host_hash,
        }
        return num_cached_blocks, state_ids

    def allocate_prefill(self, seq: Sequence, num_cached_blocks: int, state_ids: list[int] | None):
        assert not seq.block_table
        plan = self._prefill_plans.pop(seq.seq_id, None)
        if plan is not None and (
                plan["num_cached_blocks"] != num_cached_blocks
                or plan["num_tokens"] != seq.num_tokens):
            plan = None
        if plan is None:
            # Direct/manual callers that did not go through can_allocate_prefill:
            # reconstruct the GPU-resident plan the old way.
            chain = []
            prefix_hash_id = NONE_HASH
            for i in range(num_cached_blocks):
                token_ids = seq.block(i)
                prefix_hash_id = self.hash_block_tokens(
                    prefix_hash_id, token_ids, seq.block_media_hashes(i))
                block_id = self.hash_to_block_id[prefix_hash_id]
                chain.append((prefix_hash_id, block_id, token_ids))
            state_host_hash = None
        else:
            chain = plan["chain"]
            state_ids = plan["state_ids"]
            state_host_hash = plan["state_host_hash"]

        # Hold GPU-resident snapshot / prefix pages first, so the allocations
        # below (host restores and new blocks) cannot evict them.
        if state_ids is not None:
            for state_block_id in state_ids:
                self._hold_block(state_block_id)
            seq.state_copy_src = list(state_ids)
        for _, block_id, _ in chain:
            if block_id is not None:
                self._hold_block(block_id)

        # Pin host-resident entries so our own allocations cannot evict them
        # from the CPU/disk LRU before their restore ops are appended.
        host_entries = [
            (block_hash, token_ids)
            for block_hash, block_id, token_ids in chain if block_id is None]
        if host_entries:
            assert self.kv_offload is not None
            for block_hash, token_ids in host_entries:
                if not self.kv_offload.pin_kv(block_hash, token_ids):
                    raise RuntimeError(
                        f"KV offload entry for block hash {block_hash!r} vanished "
                        "between prefill planning and allocation")
        if state_host_hash is not None:
            assert self.kv_offload is not None
            if not self.kv_offload.pin_state(state_host_hash):
                raise RuntimeError(
                    f"KV offload state snapshot {state_host_hash!r} vanished "
                    "between prefill planning and allocation")

        # KV cache block reuse / restore
        for block_hash, block_id, token_ids in chain:
            if block_id is not None:
                seq.block_table.append(block_id)
                continue
            new_id = self.allocate_block()
            if not self.kv_offload.plan_load_kv(block_hash, new_id, token_ids):
                raise RuntimeError(
                    f"failed to plan KV offload restore for block hash {block_hash!r}")
            self.blocks[new_id].update(block_hash, list(token_ids))
            self.hash_to_block_id[block_hash] = new_id
            seq.block_table.append(new_id)
        cached_tokens = num_cached_blocks * self.block_size

        # allocate new KV blocks
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self.allocate_block())

        # allocate state blocks
        if self.has_linear_attention:
            assert seq.state_block_ids is None
            seq.state_block_ids = [self.allocate_block() for _ in range(self.num_state_groups)]
            if state_host_hash is not None:
                if not self.kv_offload.plan_load_state(
                        state_host_hash, seq.state_block_ids):
                    raise RuntimeError(
                        f"failed to plan state snapshot restore for {state_host_hash!r}")
        seq.num_cached_tokens = cached_tokens
        if self.enable_prefix_cache:
            self.prefix_cache_hit_tokens += cached_tokens
            self.prefix_cache_prompt_tokens += seq.num_tokens

    def cache_linear_state(self, seq: Sequence, rotate: bool = True):
        if not self.has_linear_attention or not self.enable_prefix_cache:
            return
        if seq.num_cached_tokens % self.block_size:
            return
        parent_hash = self.blocks[seq.block_table[seq.num_cached_tokens // self.block_size - 1]].hash
        if parent_hash in self.linear_hash_to_block_id:
            return
        if (self.kv_offload is not None
                and self.kv_offload.has_state(parent_hash)):
            # 这个边界的状态快照已经在 host 层缓存里,不需要再冻结一份 GPU 快照
            return
        new_ids = None
        if rotate:
            if len(self.free_block_ids) < self.num_state_groups:
                self.linear_state_skipped += 1
                if not self.linear_state_shortage_warned:
                    self.linear_state_shortage_warned = True
                    logger.warning(
                        "页池没有空闲块,chunk 边界上的线性状态快照被跳过(序列仍可正常续算,"
                        "只是这个边界不进前缀缓存)。需要命中率时,把 --max-num-seqs 调到容量以下,"
                        "给快照留出空闲页")
                return
            new_ids = [self.allocate_block() for _ in range(self.num_state_groups)]
        frozen = list(seq.state_block_ids)
        self.linear_hash_to_block_id[parent_hash] = frozen
        for block_id in frozen:
            self.blocks[block_id].hash = parent_hash
        self.linear_state_cached += 1
        if rotate:
            seq.state_copy_src = frozen
            seq.state_block_ids = new_ids

    def release_state_copy(self, seq: Sequence):
        """copy 已经发射过(本序列这一步的 forward 之前):冻结的快照页还给缓存。

        归还的页进 free list 尾部,哈希表里的登记留着,别的序列照样能命中。
        """
        if seq.state_copy_src is None:
            return
        for block_id in seq.state_copy_src:
            self._release_block(block_id)
        seq.state_copy_src = None

    def deallocate(self, seq: Sequence):
        self._prefill_plans.pop(seq.seq_id, None)
        for block_id in reversed(seq.block_table):
            self._release_block(block_id)
        if seq.state_block_ids is not None:
            for block_id in seq.state_block_ids:
                self._release_block(block_id)
            seq.state_block_ids = None
        self.release_state_copy(seq)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append_block(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append_block(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self.allocate_block())

    def decode_new_blocks(self, seq: Sequence, spec_tokens: int) -> int:
        """Blocks to reserve so positions through ``len(seq) - 1 + spec_tokens`` fit."""
        needed_positions = seq.num_tokens + spec_tokens
        required = (needed_positions + self.block_size - 1) // self.block_size
        return max(0, required - len(seq.block_table))

    def allocate_decode_blocks(self, seq: Sequence, count: int) -> None:
        for _ in range(count):
            seq.block_table.append(self.allocate_block())

    def hash_blocks(self, seq: Sequence):
        if not self.enable_prefix_cache:
            return
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        prefix_hash_id = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            prefix_hash_id = self.hash_block_tokens(prefix_hash_id, token_ids, seq.block_media_hashes(i))
            block.update(prefix_hash_id, token_ids)
            self.hash_to_block_id[prefix_hash_id] = block.block_id
