"""KV cache 分级 offload 的单测:planner 策略、BlockManager 前缀/快照恢复、
以及 CPU/磁盘执行器的数据往返。全部可在 CPU 上运行。
"""

from types import SimpleNamespace

import torch

from kavor.engine.block_manager import BlockManager
from kavor.engine.kv_offload import KVOffloadExecutor, KVOffloadPlanner, OffloadOp

TEST_BLOCK_SIZE = 4


# ---------------------------------------------------------------- planner

def test_planner_cpu_save_and_load_roundtrip():
    planner = KVOffloadPlanner(unit_bytes=128, cpu_units=4, disk_units=0)
    tokens = [1, 2, 3, 4]
    assert planner.plan_save_kv(b"h1", tokens, 7)
    ops = planner.take_ops()
    assert len(ops) == 1
    op = ops[0]
    assert op.kind == "gpu_to_cpu" and op.src == (7,) and op.include_extra
    assert planner.has_kv(b"h1", tokens)
    assert not planner.has_kv(b"h1", [1, 2, 3, 5])       # token 校验
    slot = op.dst[0]

    # Duplicate saves are no-ops.
    assert planner.plan_save_kv(b"h1", tokens, 8)
    assert planner.take_ops() == []

    assert planner.pin_kv(b"h1", tokens)
    assert planner.plan_load_kv(b"h1", 12, tokens)
    assert not planner.has_kv(b"h1")
    load_ops = planner.take_ops()
    assert load_ops == [
        OffloadOp("cpu_to_gpu", (slot,), (12,), True)]
    # Host slot is reserved until commit (H2D may still be in flight).
    assert slot not in planner.free["cpu"]
    planner.commit()
    assert slot in planner.free["cpu"]


def test_planner_cpu_lru_spills_to_disk():
    planner = KVOffloadPlanner(unit_bytes=128, cpu_units=1, disk_units=2)
    assert planner.plan_save_kv(b"a", [1], 1)
    first = planner.take_ops()
    first_slot = first[0].dst[0]

    assert planner.plan_save_kv(b"b", [2], 2)
    ops = planner.take_ops()
    # a: GPU->CPU (from the previous batch), CPU->disk, then b reuses the CPU slot.
    assert [op.kind for op in ops] == ["cpu_to_disk", "gpu_to_cpu"]
    assert ops[0].src == (first_slot,)
    disk_slot = ops[0].dst[0]
    assert ops[1].src == (2,) and ops[1].dst == (first_slot,)
    assert planner.has_kv(b"a")
    assert planner.has_kv(b"b")

    assert planner.pin_kv(b"a")
    assert planner.plan_load_kv(b"a", 20)
    assert planner.take_ops() == [
        OffloadOp("disk_to_gpu", (disk_slot,), (20,), True)]


def test_planner_state_pin_blocks_eviction_and_load_keeps_entry():
    planner = KVOffloadPlanner(unit_bytes=128, cpu_units=2, disk_units=0)
    assert planner.plan_save_state(b"s1", [1, 2])
    ops = planner.take_ops()
    assert ops == [OffloadOp("gpu_to_cpu", (1, 2), ops[0].dst, False)]
    assert planner.has_state(b"s1")

    assert planner.pin_state(b"s1")
    # All units are occupied by the pinned snapshot: a second snapshot cannot
    # evict it and is skipped instead.
    assert not planner.plan_save_state(b"s2", [3, 4])
    assert not planner.has_state(b"s2")

    # State loads keep the cached snapshot so other requests can reuse it.
    assert planner.plan_load_state(b"s1", [7, 8])
    load = planner.take_ops()
    assert load == [OffloadOp("cpu_to_gpu", ops[0].dst, (7, 8), False)]
    assert planner.has_state(b"s1")
    planner.commit()                                    # releases the pin

    # Once unpinned the entry is evictable again.
    assert not planner.pin_state(b"s2")
    assert planner.plan_save_state(b"s2", [3, 4])
    assert planner.has_state(b"s2")
    assert not planner.has_state(b"s1")


def test_planner_skips_when_capacity_too_small():
    planner = KVOffloadPlanner(unit_bytes=128, cpu_units=1, disk_units=0)
    assert not planner.plan_save_state(b"s", [1, 2])
    assert planner.stats["state_save_skipped"] == 1


# ---------------------------------------------------------------- BlockManager

def _prefill_full(bm: BlockManager, seq):
    cached, state_ids = bm.can_allocate_prefill(seq)
    assert cached != -1
    bm.allocate_prefill(seq, cached, state_ids)
    seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
    bm.hash_blocks(seq)
    seq.num_cached_tokens += seq.num_scheduled_tokens
    seq.num_scheduled_tokens = 0


def _evict_all_blocks(bm: BlockManager):
    """Force every GPU block through allocate_block, then return them to free."""
    blocks = [bm.allocate_block() for _ in range(len(bm.free_block_ids))]
    for block_id in blocks:
        bm._release_block(block_id)


def _hash_chain(tokens, count):
    hashes = []
    parent = -1
    for i in range(count):
        block = tokens[i * TEST_BLOCK_SIZE:(i + 1) * TEST_BLOCK_SIZE]
        parent = BlockManager.hash_block_tokens(parent, block)
        hashes.append(parent)
    return hashes


def test_prefix_kv_restores_from_host_after_gpu_eviction(make_seq):
    planner = KVOffloadPlanner(unit_bytes=64, cpu_units=32, disk_units=0)
    bm = BlockManager(num_blocks=8, block_size=TEST_BLOCK_SIZE,
                      kv_offload=planner)
    tokens = list(range(12))
    seq1 = make_seq(tokens)
    _prefill_full(bm, seq1)
    hashes = _hash_chain(tokens, 3)
    assert bm.blocks[seq1.block_table[0]].hash == hashes[0]
    bm.deallocate(seq1)

    _evict_all_blocks(bm)
    assert not bm.hash_to_block_id
    for idx, h in enumerate(hashes[:2]):
        block_tokens = tokens[idx * TEST_BLOCK_SIZE:(idx + 1) * TEST_BLOCK_SIZE]
        assert planner.has_kv(h, block_tokens)

    # Same prompt, shorter than the cached prefix: blocks 0..num_blocks-2 can
    # be restored from the host tier.
    seq2 = make_seq(tokens)
    cached, state_ids = bm.can_allocate_prefill(seq2)
    assert cached == 2 and state_ids is None
    bm.allocate_prefill(seq2, cached, state_ids)
    assert len(seq2.block_table) == 3
    assert seq2.num_cached_tokens == 8
    restored = seq2.block_table[:2]
    assert all(bm.blocks[b].hash in hashes[:2] for b in restored)
    for idx, (b, h) in enumerate(zip(restored, hashes[:2])):
        assert bm.hash_to_block_id[h] == b
        block_tokens = tokens[idx * TEST_BLOCK_SIZE:(idx + 1) * TEST_BLOCK_SIZE]
        assert bm.blocks[b].token_ids == block_tokens

    ops = planner.take_ops()
    loads = [op for op in ops if op.kind == "cpu_to_gpu"]
    assert len(loads) == 2
    assert all(op.include_extra for op in loads)
    planner.commit()


def test_linear_state_snapshot_restores_from_host(make_seq):
    planner = KVOffloadPlanner(unit_bytes=64, cpu_units=64, disk_units=0)
    bm = BlockManager(num_blocks=16, block_size=TEST_BLOCK_SIZE,
                      has_linear_attention=True, num_state_groups=1,
                      kv_offload=planner)
    tokens = list(range(8))
    # Freeze a state snapshot at the first block boundary, mirroring chunked prefill.
    seq = make_seq(tokens)
    cached, state_ids = bm.can_allocate_prefill(seq)
    assert (cached, state_ids) == (0, None)
    bm.allocate_prefill(seq, cached, state_ids)
    seq.num_scheduled_tokens = 4
    bm.hash_blocks(seq)
    bm.release_state_copy(seq)
    seq.num_cached_tokens += 4
    bm.cache_linear_state(seq, rotate=True)
    seq.num_scheduled_tokens = 4
    bm.hash_blocks(seq)
    bm.release_state_copy(seq)
    seq.num_cached_tokens += 4
    bm.cache_linear_state(seq, rotate=False)
    bm.deallocate(seq)

    hashes = _hash_chain(tokens, 2)
    assert hashes[0] in bm.linear_hash_to_block_id
    _evict_all_blocks(bm)
    # Eviction copied both the KV blocks and the state snapshot to the host tier.
    assert planner.has_kv(hashes[0])
    state_hash = hashes[0] if planner.has_state(hashes[0]) else hashes[1]
    assert planner.has_state(state_hash)

    longer = make_seq(tokens + [42])
    cached, state_ids = bm.can_allocate_prefill(longer)
    assert cached >= 1 and state_ids is None
    bm.allocate_prefill(longer, cached, state_ids)
    assert longer.state_copy_src is None
    assert longer.state_block_ids is not None
    ops = planner.take_ops()
    state_loads = [
        op for op in ops
        if op.kind == "cpu_to_gpu" and not op.include_extra]
    assert state_loads, "host state snapshot must be restored into working state blocks"
    assert state_loads[-1].dst == tuple(longer.state_block_ids)
    planner.commit()
    assert planner.has_state(state_hash)                # snapshot stays cached


def test_host_prefix_hit_does_not_lose_resident_prefix_block(make_seq):
    """Restoring a host-hit prefix block must not allocate over a later resident block."""
    planner = KVOffloadPlanner(unit_bytes=64, cpu_units=32, disk_units=0)
    bm = BlockManager(num_blocks=8, block_size=TEST_BLOCK_SIZE,
                      kv_offload=planner)
    tokens = list(range(16))
    seq = make_seq(tokens)
    _prefill_full(bm, seq)
    # Evict only block 0's content to host while keeping blocks 1..3 resident.
    h = _hash_chain(tokens, 4)
    block0 = seq.block_table[0]
    bm.deallocate(seq)
    # Move block0 to the head of the free list so it is evicted first.
    bm.free_block_ids.remove(block0)
    bm.free_block_ids.appendleft(block0)
    bm.allocate_block()                                  # evicts block0 -> host
    assert planner.has_kv(h[0])

    # A fresh copy of the prompt should use host block 0 + resident blocks 1,2.
    seq2 = make_seq(tokens)
    cached, state_ids = bm.can_allocate_prefill(seq2)
    assert cached == 3
    bm.allocate_prefill(seq2, cached, state_ids)
    assert len(seq2.block_table) == 4
    assert bm.blocks[seq2.block_table[1]].hash == h[1]
    assert bm.blocks[seq2.block_table[2]].hash == h[2]
    assert bm.blocks[seq2.block_table[3]].hash == -1


# ---------------------------------------------------------------- CachePool payloads

def test_cache_pool_offload_payload_includes_extra_cache():
    from kavor.engine.cache_pool import CachePool

    class _Attn:
        num_kv_slots = 1

        def __init__(self):
            self.k_cache = [torch.tensor([])]
            self.v_cache = [torch.tensor([])]

        def extra_cache_bytes(self, block_size):
            return 4 * 4                         # 4 float32 per block

        def bind_extra_cache(self, layout):
            self.extra = torch.arange(
                layout.num_blocks * 4, dtype=torch.float32).reshape(
                layout.num_blocks, 4)

        def release_extra_cache(self):
            self.extra = torch.empty(0)

        def extra_cache_block_views(self, layout):
            return [self.extra]

    class _Model:
        def __init__(self):
            self.attn = _Attn()

        def modules(self):
            yield self.attn

    class _TextCfg:
        num_key_value_heads = 1
        head_dim = 4
        hidden_size = 16
        num_attention_heads = 4
        dtype = torch.float32

    cfg = SimpleNamespace(
        text_config=_TextCfg(), kvcache_block_size=4,
        gpu_memory_utilization=0.9, max_model_len=64)
    model = _Model()
    pool = CachePool(model, cfg, world_size=1)
    layout = pool.allocate(num_blocks=4)
    assert pool.supports_block_offload
    assert layout.extra_bytes == 16
    assert pool.block_payload_bytes == layout.num_pools * layout.page_bytes + 16

    pool.pools[:, 2, :].fill_(7)
    expected_extra = model.attn.extra[2].clone()
    host = torch.empty(pool.block_payload_bytes, dtype=torch.uint8)
    pool.save_block_to_host(2, host, include_extra=True)
    pool.pools[:, 2, :].zero_()
    model.attn.extra[2].zero_()
    pool.load_block_from_host(2, host, include_extra=True)
    assert torch.all(pool.pools[:, 2, :] == 7)
    assert torch.equal(model.attn.extra[2], expected_extra)


# ---------------------------------------------------------------- executor

class _FakeCache:

    def __init__(self, unit_bytes: int, num_blocks: int = 8):
        self.unit_bytes = unit_bytes
        self.blocks = {
            i: torch.zeros(unit_bytes, dtype=torch.uint8)
            for i in range(num_blocks)
        }

    def save_block_to_host(self, block_id, host_unit, include_extra=True,
                           non_blocking=False):
        host_unit.copy_(self.blocks[block_id])

    def load_block_from_host(self, block_id, host_unit, include_extra=True,
                             non_blocking=False):
        self.blocks[block_id].copy_(host_unit)


def test_executor_cpu_and_disk_roundtrip(tmp_path):
    unit_bytes = 32
    cache = _FakeCache(unit_bytes)
    cache.blocks[1].copy_(torch.arange(unit_bytes, dtype=torch.uint8))
    layout = SimpleNamespace(num_pools=4, page_bytes=7, extra_bytes=4)
    assert layout.num_pools * layout.page_bytes + layout.extra_bytes == unit_bytes
    cfg = SimpleNamespace(
        kv_offload_cpu_units=3, kv_offload_disk_units=3,
        kv_offload_disk_dir=str(tmp_path), kv_offload_pin_memory=False)
    executor = KVOffloadExecutor(
        cache, layout, cfg, rank=0, world_size=1, device="cpu")
    try:
        # GPU -> CPU -> GPU
        executor.execute([
            OffloadOp("gpu_to_cpu", (1,), (0,), True),
            OffloadOp("cpu_to_gpu", (0,), (2,), True),
        ])
        assert torch.equal(cache.blocks[2], cache.blocks[1])

        # GPU -> disk -> GPU
        executor.execute([
            OffloadOp("gpu_to_disk", (2,), (1,), True),
            OffloadOp("disk_to_gpu", (1,), (3,), True),
        ])
        assert torch.equal(cache.blocks[3], cache.blocks[1])

        # CPU -> disk -> GPU and multi-unit ordering.
        cache.blocks[4].fill_(9)
        executor.execute([OffloadOp("gpu_to_cpu", (4,), (1,), True)])
        executor.execute([OffloadOp("cpu_to_disk", (1,), (2,), False)])
        executor.execute([OffloadOp("disk_to_gpu", (2,), (5,), True)])
        assert torch.equal(cache.blocks[5], cache.blocks[4])

        executor.execute([OffloadOp("gpu_to_cpu", (1, 4), (0, 2), False)])
        assert torch.equal(executor.cpu_buffer[0], cache.blocks[1])
        assert torch.equal(executor.cpu_buffer[2], cache.blocks[4])
        path = executor.disk_path
        assert path is not None and path.startswith(str(tmp_path))
    finally:
        executor.close()
    assert not __import__("os").path.exists(path)
