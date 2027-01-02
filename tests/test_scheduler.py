"""Scheduler 单元测试:full attention / linear attention 两条调度路径。

模拟引擎主循环:schedule() → postprocess(注入固定 token),不需要模型。
生成 token 固定为 5(eos=0),靠 max_tokens 终止。
"""

import pytest

from kavor.engine.multimodal import MMInputs, ModalityData
from kavor.engine.scheduler import Scheduler
from kavor.engine.sequence import SequenceStatus

THINK_TOKEN = 248068   # Qwen3.5 的 <think>:现在只是普通 token,不再触发任何快照


def drive(scheduler, token=5, max_steps=1000):
    """跑到所有序列结束,返回每步的 is_prefill 标记。"""
    steps = []
    while not scheduler.is_finished():
        batch, is_prefill = scheduler.schedule()
        assert batch
        scheduler.postprocess(batch, [token] * len(batch), is_prefill)
        steps.append(is_prefill)
        assert len(steps) < max_steps, "调度器未收敛"
    return steps


def prefill(scheduler, seq, token=5):
    """把一条序列的 prefill 跑到毕业,返回每段 prefill 的 token 数。"""
    chunks = []
    while seq.status == SequenceStatus.WAITING:
        batch, is_prefill = scheduler.schedule()
        assert is_prefill and batch == [seq]
        chunks.append(seq.num_scheduled_tokens)
        scheduler.postprocess(batch, [token], True)
    return chunks


# ---------------------------------------------------------------- full attention

def test_single_seq_prefill_then_decode(make_seq, make_config):
    sched = Scheduler(make_config())
    seq = make_seq(list(range(6)), max_tokens=3)
    sched.add(seq)

    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq]
    assert seq.num_scheduled_tokens == 6
    assert seq.status == SequenceStatus.RUNNING
    assert list(sched.running) == [seq]
    sched.postprocess(batch, [5], True)         # prefill 收尾补一个生成 token
    assert seq.num_tokens == 7 and seq.num_completion_tokens == 1

    batch, is_prefill = sched.schedule()
    assert not is_prefill and batch == [seq]
    assert seq.num_scheduled_tokens == 1 and not seq.is_prefill
    assert drive(sched) == [False, False]        # 补齐 max_tokens=3 的两步 decode


def test_chunked_prefill_splits_by_token_budget(make_seq, make_config):
    sched = Scheduler(make_config(max_num_batched_tokens=4))
    seq = make_seq(list(range(10)), max_tokens=2)
    sched.add(seq)

    batch, is_prefill = sched.schedule()         # 第 1 段:4 个 token
    assert is_prefill and seq.num_scheduled_tokens == 4
    sched.postprocess(batch, [5], True)          # 分段 prefill 不补生成 token
    assert seq.num_cached_tokens == 4 and seq.num_tokens == 10
    assert list(sched.waiting) == [seq]          # 没毕业,留在队头继续

    batch, _ = sched.schedule()                  # 第 2 段:4 个 token
    assert seq.num_scheduled_tokens == 4
    sched.postprocess(batch, [5], True)
    assert seq.num_cached_tokens == 8

    batch, _ = sched.schedule()                  # 第 3 段:收尾 2 个 token
    assert seq.num_scheduled_tokens == 2
    assert seq.status == SequenceStatus.RUNNING
    sched.postprocess(batch, [5], True)          # 毕业段补生成 token
    assert seq.num_completion_tokens == 1

    assert drive(sched) == [False]               # decode 到 max_tokens=2 结束


def test_chunked_prefill_applies_to_multimodal(make_seq, make_config):
    """长多模态 prompt(如长文本历史 + 一张图)也要按预算分块,不能一直卡在 waiting。"""
    sched = Scheduler(make_config(max_num_batched_tokens=4))
    seq = make_seq(
        list(range(10)), max_tokens=2, mm_inputs=MMInputs(image=ModalityData()))
    sched.add(seq)

    assert prefill(sched, seq) == [4, 4, 2]
    assert drive(sched) == [False]


def test_prefill_batches_multiple_seqs(make_seq, make_config):
    sched = Scheduler(make_config(max_num_batched_tokens=32))
    seqs = [make_seq(list(range(i, i + 6)), max_tokens=2) for i in range(3)]
    for seq in seqs:
        sched.add(seq)

    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == seqs
    assert all(seq.status == SequenceStatus.RUNNING for seq in seqs)
    sched.postprocess(batch, [5] * len(batch), True)
    assert drive(sched) == [False]               # 一个 decode 步齐收尾


def test_max_num_seqs_limits_batch(make_seq, make_config):
    sched = Scheduler(make_config(max_num_seqs=1, max_num_batched_tokens=32))
    seq1 = make_seq([1, 2, 3, 4], max_tokens=2)
    seq2 = make_seq([5, 6, 7, 8], max_tokens=2)
    sched.add(seq1)
    sched.add(seq2)

    _, is_prefill = sched.schedule()
    assert is_prefill                            # 只排得下 seq1 的 prefill
    sched.postprocess([seq1], [5], True)

    batch, is_prefill = sched.schedule()         # seq2 prefill
    assert is_prefill and batch == [seq2]
    sched.postprocess(batch, [5], True)

    batch, is_prefill = sched.schedule()         # decode 同样受 max_num_seqs 限制
    assert not is_prefill and batch == [seq1]
    sched.postprocess(batch, [5], False)
    assert drive(sched) == [False]


def test_head_of_line_blocking_on_budget(make_seq, make_config):
    sched = Scheduler(make_config(max_num_batched_tokens=10))
    seq1 = make_seq(list(range(6)), max_tokens=2)
    seq2 = make_seq(list(range(10, 16)), max_tokens=2)
    sched.add(seq1)
    sched.add(seq2)

    batch, is_prefill = sched.schedule()
    # seq1 用掉 6 预算后,seq2 还差 2 个 token 且已有人排队 → 让路
    assert is_prefill and batch == [seq1]
    sched.postprocess(batch, [5], True)

    assert drive(sched)                          # seq2 随后单独 prefill 再 decode
    assert seq1.is_finished and seq2.is_finished


def test_preempt_on_block_exhaustion(make_seq, make_config):
    """块耗尽时从 running 尾部抢占:资源回收、回到 waiting 队头重算。"""
    sched = Scheduler(make_config(num_kvcache_blocks=4, max_num_batched_tokens=64))
    seq1 = make_seq([10], max_tokens=12)
    seq2 = make_seq([20], max_tokens=12)
    sched.add(seq1)
    sched.add(seq2)

    preempted = []
    real_preempt = sched.preempt

    def spy(seq):
        preempted.append(seq)
        real_preempt(seq)

    sched.preempt = spy
    while not sched.is_finished():
        batch, is_prefill = sched.schedule()
        sched.postprocess(batch, [5] * len(batch), is_prefill)
        if preempted:
            break

    assert preempted == [seq2]                   # 队尾的 seq2 被牺牲
    assert seq2.status == SequenceStatus.WAITING
    assert seq2.block_table == []                # 块已全部回收
    assert seq2.state_block_ids is None
    assert list(sched.waiting)[0] is seq2        # 回到队头等待重算

    drive(sched)                                 # seq1 先完成,seq2 重新 prefill
    assert seq1.is_finished and seq2.is_finished
    assert len(sched.block_manager.free_block_ids) == 4


def test_decode_finishes_on_eos(make_seq, make_config):
    sched = Scheduler(make_config())             # eos=0
    seq = make_seq([1, 2, 3, 4], max_tokens=100)
    sched.add(seq)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [5], True)          # prefill 毕业,补生成 token

    batch, _ = sched.schedule()                  # decode
    assert list(sched.running) == [seq]
    sched.postprocess(batch, [0], False)         # 生成 eos
    assert seq.is_finished
    assert not sched.running and sched.is_finished()
    assert len(sched.block_manager.free_block_ids) == 64   # 块全部归还


def test_decode_finishes_on_any_configured_eos(make_seq, make_config):
    sched = Scheduler(make_config(eos_token_ids=(0, 7)))
    seq = make_seq([1, 2, 3, 4], max_tokens=100)
    sched.add(seq)
    batch, is_prefill = sched.schedule()
    sched.postprocess(batch, [5], is_prefill)

    batch, is_prefill = sched.schedule()
    sched.postprocess(batch, [7], is_prefill)     # secondary EOS
    assert seq.is_finished and sched.is_finished()


def test_finishes_on_max_tokens(make_seq, make_config):
    sched = Scheduler(make_config())
    seq = make_seq(list(range(6)), max_tokens=3)
    sched.add(seq)
    assert drive(sched) == [True, False, False]  # prefill 补 1 + decode 补 2
    assert seq.num_completion_tokens == 3
    assert seq.is_finished and sched.is_finished()


# ---------------------------------------------------------------- linear attention

def linear_scheduler(make_config, **overrides):
    values = dict(has_linear_attention=True, num_linear_state_groups=2)
    values.update(overrides)
    return Scheduler(make_config(**values))


def test_linear_full_prefill_and_state_blocks(make_seq, make_config):
    sched = linear_scheduler(make_config, num_kvcache_blocks=32)
    seq = make_seq(list(range(3)), max_tokens=2)   # 不足一个 chunk:一段算完
    sched.add(seq)

    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq]
    assert len(seq.state_block_ids) == 2
    assert seq.state_copy_src is None            # 从头算,没有快照要 copy
    sched.postprocess(batch, [5], True)

    assert drive(sched) == [False]
    assert seq.is_finished
    assert seq.state_block_ids is None and seq.state_copy_src is None
    assert len(sched.block_manager.free_block_ids) == 30   # 两组占位块除外全部归还


def test_linear_prefill_stops_at_the_last_complete_block(make_seq, make_config):
    """段尾对齐到最后一个完整 block;段内跨过的边界不单独切段,也不留快照。"""
    sched = linear_scheduler(make_config)
    bm = sched.block_manager
    seq = make_seq(list(range(9)), max_tokens=1)
    sched.add(seq)

    assert prefill(sched, seq) == [8, 1]         # 一个整段到最后一个完整块 + prompt 尾巴
    assert seq.is_finished
    assert len(bm.linear_hash_to_block_id) == 1  # 只有 8 这一处快照
    assert len(bm.free_block_ids) == 62


def test_linear_chunked_prefill_applies_to_multimodal(make_seq, make_config):
    """线性注意力路径同样要能分块;每段仍然停在 block 边界上。"""
    sched = linear_scheduler(make_config, max_num_batched_tokens=8, num_kvcache_blocks=32)
    seq = make_seq(
        list(range(18)), max_tokens=2, mm_inputs=MMInputs(image=ModalityData()))
    sched.add(seq)

    assert prefill(sched, seq) == [8, 8, 2]
    assert drive(sched) == [False]


def test_linear_prefill_snapshots_only_at_segment_ends(make_seq, make_config):
    """预算把一个 prompt 切成多段时,每段只留段尾一处快照,段内边界不产生快照。"""
    sched = linear_scheduler(make_config, max_num_batched_tokens=16)
    bm = sched.block_manager
    seq = make_seq(list(range(24)), max_tokens=1)
    sched.add(seq)

    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq]
    assert seq.num_scheduled_tokens == 16
    sched.postprocess(batch, [5], True)
    # 只有 16 处(第 4 个 KV 块)登记了快照;4/8/12 处没有
    assert list(bm.linear_hash_to_block_id) == [bm.blocks[seq.block_table[3]].hash]

    assert prefill(sched, seq) == [8]
    assert seq.is_finished
    assert len(bm.linear_hash_to_block_id) == 2  # 16 和 24 两处段尾
    assert len(bm.free_block_ids) == 62


def test_linear_prefill_realigns_to_the_boundary_on_a_small_budget(make_seq, make_config):
    """预算不够走到边界就先用完预算,下一段从块中间起步、到边界再停。"""
    sched = linear_scheduler(make_config, max_num_batched_tokens=3)
    seq = make_seq(list(range(10)), max_tokens=1)
    sched.add(seq)

    assert prefill(sched, seq) == [3, 1, 3, 1, 2]   # 3 | 1(到 4) | 3 | 1(到 8) | 2(结尾)
    assert len(sched.block_manager.linear_hash_to_block_id) == 2


def test_think_token_no_longer_splits_the_prefill(make_seq, make_config):
    sched = linear_scheduler(make_config)
    seq = make_seq([1, 2, THINK_TOKEN, 3, 4, 5], max_tokens=1)
    sched.add(seq)

    assert prefill(sched, seq) == [4, 2]         # 不是停在 <think> 前面的 2


def test_repeated_prompt_resumes_from_the_last_chunk_boundary(make_seq, make_config):
    sched = linear_scheduler(make_config)
    bm = sched.block_manager
    tokens = list(range(1, 15))
    seq1 = make_seq(tokens, max_tokens=1)
    sched.add(seq1)
    assert drive(sched) and seq1.is_finished
    assert len(bm.linear_hash_to_block_id) == 1  # 只留 prompt 最后一个完整块(12)处的快照

    seq2 = make_seq(tokens + [50, 51], max_tokens=1)   # 同前缀,多 2 个 token
    sched.add(seq2)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq2]
    assert seq2.num_cached_tokens == 12          # 3 个整 chunk;最后 2 个 token 不复用
    assert seq2.state_copy_src is not None       # 从快照 copy 起步
    assert seq2.stats.prefix_cache_hit_tokens == 12
    assert seq2.num_scheduled_tokens == 4        # 只算 12..16
    assert drive(sched) and seq2.is_finished
    assert len(bm.free_block_ids) == 62


def test_decode_boundary_freezes_state_and_swaps_in_a_new_block(make_seq, make_config):
    """打开 snapshot_decode_states 时:decode 原地更新状态块;走到 chunk 边界时冻结 + 换块,
    下一步 forward 前 copy。"""
    sched = linear_scheduler(make_config, snapshot_decode_states=True)
    bm = sched.block_manager
    seq = make_seq(list(range(5)), max_tokens=8)   # 5 + 8 = 13 个 token,decode 跨过 8 和 12
    sched.add(seq)
    assert prefill(sched, seq) == [4, 1]
    assert seq.state_copy_src is None             # 第一个边界的 copy 已随第二段 prefill 发完
    first = bm.linear_hash_to_block_id[bm.blocks[seq.block_table[0]].hash]   # 4 处的快照
    working = list(seq.state_block_ids)           # 接过 4 处状态的可变块
    assert not set(working) & set(first)
    assert all(b in bm.free_block_ids for b in first)          # 已还给缓存,登记还在
    # 一直 decode 到可变块停在下一个边界(8)上
    while seq.state_copy_src is None:
        batch, is_prefill = sched.schedule()
        assert not is_prefill and batch == [seq]
        sched.postprocess(batch, [5], False)
    assert seq.num_tokens - 1 == 8                # 状态块停在 8 个 token 上
    assert bm.linear_hash_to_block_id[bm.blocks[seq.block_table[1]].hash] == working
    assert seq.state_copy_src == working          # 下一步 decode 的 forward 前 copy 进新块
    assert not set(seq.state_block_ids) & set(working)
    assert all(b not in bm.free_block_ids for b in working)

    # copy 发完的那一步:旧块归还缓存,登记留着
    batch, is_prefill = sched.schedule()
    sched.postprocess(batch, [5], False)
    assert seq.state_copy_src is None
    assert all(b in bm.free_block_ids for b in working)
    assert bm.linear_hash_to_block_id[bm.blocks[seq.block_table[1]].hash] == working

    assert drive(sched) and seq.is_finished
    assert len(bm.free_block_ids) == 62


def test_next_turn_hits_the_state_frozen_during_decode(make_seq, make_config):
    """多轮对话:上一轮在 decode 阶段跨过 chunk 边界,下一轮的 prompt 就能从这里续算。

    上一轮的 prompt 不足一个 chunk,prefill 阶段只留得下 4 这一处快照;8 这一处全靠
    decode 跨边界时冻结(需要 snapshot_decode_states=True)。
    """
    sched = linear_scheduler(make_config, snapshot_decode_states=True)
    seq1 = make_seq(list(range(5)), max_tokens=4)   # 5 + 4 = 9 个 token,decode 跨过 8
    sched.add(seq1)
    assert drive(sched) and seq1.is_finished
    history = seq1.token_ids                      # 下一轮的 prompt = 上一轮的全部 token
    assert len(history) == 9

    seq2 = make_seq(history + [30, 31], max_tokens=1)   # 11 个 token:2 个整块 + 3
    sched.add(seq2)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq2]
    assert seq2.num_cached_tokens == 8
    assert seq2.num_scheduled_tokens == 3
    assert drive(sched) and seq2.is_finished


def test_decode_does_not_snapshot_states_by_default(make_seq, make_config):
    """默认关:decode 跨过 block 边界也不冻结快照、不换块,只保留 prefill 段尾那处快照。"""
    sched = linear_scheduler(make_config)          # snapshot_decode_states 默认 False
    bm = sched.block_manager
    seq = make_seq(list(range(5)), max_tokens=8)
    sched.add(seq)
    assert prefill(sched, seq) == [4, 1]
    working = list(seq.state_block_ids)
    assert len(bm.linear_hash_to_block_id) == 1    # 只有 prefill 的 4 处

    while seq.num_tokens - 1 < 8:                  # 让 decode 跨过 8 这个边界
        batch, is_prefill = sched.schedule()
        assert not is_prefill and batch == [seq]
        sched.postprocess(batch, [5], False)
    assert seq.state_copy_src is None              # 没有冻结,也没有换块
    assert seq.state_block_ids == working
    assert len(bm.linear_hash_to_block_id) == 1    # decode 没有新增快照

    assert drive(sched) and seq.is_finished
    assert len(bm.free_block_ids) == 62


def test_preempt_with_a_pending_copy_frees_every_block(make_seq, make_config):
    """刚冻结、copy 还没发时被抢占:冻结的页留给缓存,其余全部归还,重新准入时照常命中。"""
    sched = linear_scheduler(make_config, num_kvcache_blocks=10)   # 8 个可用块
    bm = sched.block_manager
    seq = make_seq(list(range(8)), max_tokens=6)
    sched.add(seq)
    assert prefill(sched, seq) == [8]             # prompt 正好在边界上,一段算完
    snapshot = list(seq.state_copy_src)           # 8 处的快照;copy 要到下一步 decode 的 forward 前才发
    assert snapshot is not None
    assert len(bm.free_block_ids) == 2            # 2 KV + 2 状态 + 2 待 copy 的快照

    # 这一步还没轮到它就被抢占(调度器只对 running 里的序列调用 preempt)
    sched.running.remove(seq)
    sched.preempt(seq)
    assert seq.state_copy_src is None and seq.state_block_ids is None
    assert seq.block_table == []
    assert all(bm.blocks[b].ref_count == 0 for b in range(8))
    assert len(bm.free_block_ids) == 8         # 快照也已还给缓存,登记还在
    assert len(bm.linear_hash_to_block_id) == 1   # 快照留给缓存

    # 重新准入:它已经有 9 个 token,前两个整块的 KV 和 8 处的状态快照都还在缓存里,
    # 从 8 个 token 处续算(刚生成的那个 token 还没进 KV,本来就要重算)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq]
    assert seq.num_cached_tokens == 8 and seq.state_copy_src == snapshot
    assert drive(sched) and seq.is_finished
    assert len(bm.free_block_ids) == 8


def test_linear_decode_holds_only_resident_blocks(make_seq, make_config):
    """无快照符的负载:每条序列只占 1 个 KV 块 + num_state_groups 个状态块。"""
    sched = linear_scheduler(make_config, num_kvcache_blocks=17, max_num_batched_tokens=256)
    seqs = [make_seq([3 * i, 3 * i + 1, 3 * i + 2], max_tokens=2) for i in range(5)]
    for seq in seqs:
        sched.add(seq)

    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == seqs
    assert all(seq.state_copy_src is None for seq in seqs)
    # 15 个可用块(17 减两组占位块)/ 3 = 5,正好装下,没有为快照多留一倍
    assert not sched.block_manager.free_block_ids
    assert drive(sched)
    assert all(seq.is_finished for seq in seqs)
    assert len(sched.block_manager.free_block_ids) == 15


def test_full_pool_skips_the_snapshot_but_sequences_still_finish(make_seq, make_config):
    """池满时边界不留快照,序列在原块上原地继续,不会被卡住。"""
    sched = linear_scheduler(make_config, num_kvcache_blocks=8)   # 6 个可用块
    bm = sched.block_manager
    # 3 个 KV 块 + 2 个状态块,只剩 1 个空闲:凑不出下一组状态块(要 2 个)
    # 12 + 4 = 16 个 token,正好是 4 个 KV 块,decode 时还能拿到第 4 个 KV 块
    seq = make_seq(list(range(12)), max_tokens=4)
    sched.add(seq)

    assert drive(sched)
    assert seq.is_finished and seq.num_tokens == 16
    assert bm.linear_state_skipped == 1           # 唯一一次段尾(12 处)没留下快照
    assert bm.linear_hash_to_block_id == {}
    assert len(bm.free_block_ids) == 6


def test_linear_prefill_skips_unallocatable_head(make_seq, make_config):
    """池满时队头新请求分不到块,不能让已经持有块的分块 prefill 饿死。"""
    # 12 块 - 2 个状态组占位块 = 10 可用块;每条 6 token 的 prompt 占
    # 2 个 KV 块 + 2 个状态块 = 4 块,4 条共需 16 块 > 10,必然出现分不到块的请求。
    sched = linear_scheduler(
        make_config, num_kvcache_blocks=12, max_num_batched_tokens=8)
    seqs = [make_seq(list(range(i * 10 + 1, i * 10 + 7)), max_tokens=4)
            for i in range(4)]
    for seq in seqs:
        sched.add(seq)

    assert drive(sched) and all(seq.is_finished for seq in seqs)
    assert len(sched.block_manager.free_block_ids) == 10


def test_clamp_tokens_unit(make_seq, make_config):
    sched = linear_scheduler(make_config)

    # 从块中间起步:截到下一个边界
    seq = make_seq([9, 8, 7, 6, 5, 4])
    seq.num_cached_tokens = 1
    assert sched.clamp_tokens(seq, 5, 10) == 3
    # 预算内尽量多算,只把段尾对齐到最后一个完整 block
    seq.num_cached_tokens = 4
    assert sched.clamp_tokens(seq, 9, 10) == 8
    # prompt 正好在边界上结束:一段算完
    seq.num_cached_tokens = 0
    assert sched.clamp_tokens(seq, 8, 10) == 8
    # prompt 在边界内结束 / 预算不够走到边界:取更短的那个
    seq.num_cached_tokens = 4
    assert sched.clamp_tokens(seq, 2, 10) == 2
    assert sched.clamp_tokens(seq, 9, 1) == 1


# ---------------------------------------------------------------- disable_cache

def test_disable_cache_propagates_to_block_manager(make_config):
    sched = Scheduler(make_config(disable_cache=True))
    assert sched.block_manager.enable_prefix_cache is False


def test_disable_cache_reruns_prefill_for_repeated_prompt(make_seq, make_config):
    """关缓存后,相同 prompt 的第二个请求不会命中前缀,仍从 0 开始 prefill。"""
    sched = Scheduler(make_config(disable_cache=True))
    for _ in range(2):
        seq = make_seq(list(range(8)), max_tokens=2)
        sched.add(seq)
        assert prefill(sched, seq) == [8]        # 没有可复用的 cache,整段一次算完
        assert seq.num_cached_tokens == 8
        assert drive(sched)
        assert seq.is_finished


# ---------------------------------------------------------------- disable_kv_cache

def test_cacheless_raises_token_budget_to_model_len(make_config):
    """无 KV cache 时 prompt 不能切块,单步预算必须装得下整条序列。"""
    sched = Scheduler(make_config(
        disable_kv_cache=True, max_num_batched_tokens=4, max_model_len=16))
    assert sched.max_num_batched_tokens == 16
    assert sched.block_manager is None          # 没有页池,也就没有块管理


def test_cacheless_schedules_whole_sequence_every_step(make_seq, make_config):
    """无 KV cache:每步都把整条序列当 prefill 重算,``num_cached_tokens`` 恒为 0。"""
    sched = Scheduler(make_config(disable_kv_cache=True))
    seq = make_seq(list(range(6)), max_tokens=3)
    sched.add(seq)

    for expected_len in (6, 7, 8):
        batch, is_prefill = sched.schedule()
        assert is_prefill and batch == [seq]
        assert seq.num_scheduled_tokens == expected_len
        assert seq.num_cached_tokens == 0
        assert seq.is_prefill                    # 每步都是 prefill(TP worker 要整段 token)
        sched.postprocess(batch, [5], True)
        assert seq.num_cached_tokens == 0
    assert seq.is_finished
    assert list(sched.running) == [] and list(sched.waiting) == []


def test_cacheless_budget_admits_one_sequence_at_a_time(make_seq, make_config):
    sched = Scheduler(make_config(
        disable_kv_cache=True, max_num_batched_tokens=8, max_model_len=8))
    first = make_seq(list(range(6)), max_tokens=1)
    second = make_seq(list(range(7)), max_tokens=1)
    sched.add(first)
    sched.add(second)

    batch, _ = sched.schedule()
    assert batch == [first]                     # 6 + 7 > 8,后一条得等
    sched.postprocess(batch, [5], True)
    assert first.is_finished

    batch, _ = sched.schedule()
    assert batch == [second]


# ---------------------------------------------------------------- fair scheduling

def test_fair_scheduler_interleaves_prefill_and_decode_linear(make_seq, make_config):
    sched = linear_scheduler(
        make_config, max_num_batched_tokens=4, num_kvcache_blocks=64,
        decode_steps_per_prefill=2)
    decode_seq = make_seq([1, 2], max_tokens=100)
    prefill_seq = make_seq(list(range(10)), max_tokens=2)
    sched.add(decode_seq)
    sched.add(prefill_seq)

    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [decode_seq]
    sched.postprocess(batch, [5], True)
    assert list(sched.running) == [decode_seq]
    assert list(sched.waiting) == [prefill_seq]

    # One prefill chunk followed by two decode steps, repeatedly.
    pattern = []
    for _ in range(9):
        if sched.is_finished():
            break
        batch, is_prefill = sched.schedule()
        assert batch
        pattern.append(is_prefill)
        sched.postprocess(batch, [5] * len(batch), is_prefill)
    assert pattern[:8] == [False, False, True, False, False, True, False, False]
    # Both queues made progress: prefill_seq reached RUNNING.
    assert prefill_seq.status == SequenceStatus.RUNNING


def test_direct_offload_forms_initial_short_batch_without_absorbing_late_arrivals(
        make_seq, make_config):
    sched = linear_scheduler(
        make_config, max_num_batched_tokens=4, decode_steps_per_prefill=3,
        expert_offload=True, expert_offload_mode="direct")
    seqs = [make_seq([i] * 4, max_tokens=12) for i in range(1, 5)]
    for seq in seqs:
        sched.add(seq)

    for index, seq in enumerate(seqs):
        batch, is_prefill = sched.schedule()
        assert is_prefill and batch == [seq]
        sched.postprocess(batch, [5], True)
        if index == 0:
            late = make_seq([9] * 4, max_tokens=12)
            sched.add(late)
        if index < len(seqs) - 1:
            batch, is_prefill = sched.schedule()
            assert not is_prefill and batch == seqs[:index + 1]
            sched.postprocess(batch, [5] * len(batch), False)

    for _ in range(3):
        batch, is_prefill = sched.schedule()
        assert not is_prefill and batch == seqs
        sched.postprocess(batch, [5] * len(batch), False)
    assert sched.schedule() == ([late], True)


def test_fair_scheduler_interleaves_prefill_and_decode_full(make_seq, make_config):
    sched = Scheduler(make_config(
        max_num_batched_tokens=4, num_kvcache_blocks=64,
        decode_steps_per_prefill=1))
    decode_seq = make_seq([1, 2], max_tokens=100)
    prefill_seq = make_seq(list(range(8)), max_tokens=2)
    sched.add(decode_seq)
    sched.add(prefill_seq)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [decode_seq]
    sched.postprocess(batch, [5], True)
    # After the prefill chunk that graduates decode_seq, credit=1 -> one
    # decode, then one prefill chunk, etc.
    pattern = []
    for _ in range(6):
        batch, is_prefill = sched.schedule()
        pattern.append(is_prefill)
        sched.postprocess(batch, [5] * len(batch), is_prefill)
    # seq2's second chunk finishes its prompt; after that both sequences
    # decode together (still a decode step).
    assert pattern == [False, True, False, True, False, False]


def test_fair_scheduler_zero_restores_prefill_priority(make_seq, make_config):
    sched = linear_scheduler(
        make_config, max_num_batched_tokens=4, num_kvcache_blocks=64,
        decode_steps_per_prefill=0)
    decode_seq = make_seq([1, 2], max_tokens=100)
    prefill_seq = make_seq(list(range(10)), max_tokens=2)
    sched.add(decode_seq)
    sched.add(prefill_seq)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [decode_seq]
    sched.postprocess(batch, [5], True)
    # Legacy behavior: all remaining prefill chunks run before decode resumes.
    prefills = 0
    while prefill_seq.status == SequenceStatus.WAITING:
        batch, is_prefill = sched.schedule()
        assert is_prefill and batch == [prefill_seq]
        sched.postprocess(batch, [5], True)
        prefills += 1
    assert prefills == 3
    batch, is_prefill = sched.schedule()
    assert not is_prefill and decode_seq in batch and prefill_seq in batch


def test_prefill_chunks_round_robin_between_waiting_linear(make_seq, make_config):
    sched = linear_scheduler(
        make_config, max_num_batched_tokens=4, num_kvcache_blocks=64,
        decode_steps_per_prefill=0)
    seq_a = make_seq(list(range(12)), max_tokens=2)
    seq_b = make_seq(list(range(100, 112)), max_tokens=2)
    sched.add(seq_a)
    sched.add(seq_b)
    order = []
    for _ in range(6):
        batch, is_prefill = sched.schedule()
        assert is_prefill and len(batch) == 1
        seq = batch[0]
        order.append("a" if seq is seq_a else "b")
        sched.postprocess(batch, [5], True)
    assert order == ["a", "b", "a", "b", "a", "b"]


def test_prefill_chunks_round_robin_between_waiting_full(make_seq, make_config):
    sched = Scheduler(make_config(
        max_num_batched_tokens=4, num_kvcache_blocks=64,
        decode_steps_per_prefill=0))
    seq_a = make_seq(list(range(12)), max_tokens=2)
    seq_b = make_seq(list(range(100, 112)), max_tokens=2)
    sched.add(seq_a)
    sched.add(seq_b)
    order = []
    for _ in range(6):
        batch, is_prefill = sched.schedule()
        assert is_prefill and len(batch) == 1
        seq = batch[0]
        order.append("a" if seq is seq_a else "b")
        sched.postprocess(batch, [5], True)
    assert order == ["a", "b", "a", "b", "a", "b"]


def test_fair_decode_self_preempt_retries_prefill_instead_of_asserting(
        make_seq, make_config):
    """池满时 fairness decode 若把 running 全部抢占,下一步必须回退 prefill,不能空断言。"""
    sched = linear_scheduler(
        make_config,
        num_kvcache_blocks=16,
        max_num_batched_tokens=4,
        decode_steps_per_prefill=1,
    )
    bm = sched.block_manager
    seq_a = make_seq([1, 2, 3, 4], max_tokens=10)
    sched.add(seq_a)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq_a]
    sched.postprocess(batch, [5], True)
    assert seq_a.status == SequenceStatus.RUNNING
    assert len(seq_a.block_table) == 1

    # Put a second prompt into a partially-prefilled waiting state so it holds
    # blocks without being in running. Disable the fair interleave briefly.
    sched.decode_steps_per_prefill = 0
    sched._decode_steps_left = 0
    seq_b = make_seq(list(range(10)), max_tokens=2)
    sched.add(seq_b)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [seq_b]
    sched.postprocess(batch, [5], True)
    assert seq_b.status == SequenceStatus.WAITING and seq_b.block_table

    # Exhaust the remaining free blocks: seq_a's next decode step needs a new
    # KV block, but none is available and the pool has no other victim.
    filler = [bm.allocate_block() for _ in range(len(bm.free_block_ids))]
    assert not bm.free_block_ids
    assert bm.decode_new_blocks(seq_a, 0) > 0
    sched.decode_steps_per_prefill = 1
    sched._decode_steps_left = 1

    batch, is_prefill = sched.schedule()
    assert batch and is_prefill                    # fell back to prefill
    assert batch[0] in (seq_a, seq_b)
    sched.postprocess(batch, [5], True)
    assert seq_a.status == SequenceStatus.WAITING   # self-preempted, no crash

    for block_id in filler:
        bm._release_block(block_id)
    assert drive(sched) and seq_a.is_finished and seq_b.is_finished


def test_decode_shrinks_draft_width_before_preempting(make_seq, make_config):
    """MTP decode 缺块时先降到更小的 draft width;k=0 能装下就不必自抢占。"""
    sched = linear_scheduler(
        make_config,
        num_kvcache_blocks=8,
        max_num_batched_tokens=16,
        speculative_method="mtp",
        speculative_num_tokens=2,
        max_model_len=64,
        decode_steps_per_prefill=1,
    )
    bm = sched.block_manager
    seq = make_seq(list(range(6)), max_tokens=4)
    sched.add(seq)
    assert prefill(sched, seq) == [4, 2]           # stops at block boundary 4
    # prompt 6 tokens -> 2 KV blocks + 2 state blocks; after prefill len is 7.
    assert seq.num_tokens == 7 and len(seq.block_table) == 2
    filler = [bm.allocate_block() for _ in range(len(bm.free_block_ids))]
    assert not bm.free_block_ids
    # k=2 would need a 3rd KV block; k=1 still fits the two existing blocks.
    assert bm.decode_new_blocks(seq, 2) == 1
    assert bm.decode_new_blocks(seq, 1) == 0

    batch, is_prefill = sched.schedule()
    assert not is_prefill and batch == [seq]
    assert seq.spec_num_tokens == 1
    for block_id in filler:
        bm._release_block(block_id)
