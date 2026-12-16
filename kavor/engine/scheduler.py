from collections import deque

from kavor.config import Config, normalize_eos_token_ids
from kavor.engine.block_manager import BlockManager
from kavor.engine.sequence import Sequence, SequenceStatus


class Scheduler:

    def __init__(self, config: Config):
        self.config = config
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        eos_ids = normalize_eos_token_ids(getattr(config, "eos_token_ids", ()))
        if not eos_ids and getattr(config, "eos", -1) >= 0:
            eos_ids = [int(config.eos)]
        self.eos_ids = set(eos_ids)
        # 兼容旧属性:第一个 EOS id(通常主终止符)
        self.eos = next(iter(self.eos_ids), -1)
        self.block_size = config.kvcache_block_size
        self.snapshot_decode_states = getattr(config, "snapshot_decode_states", False)
        self.disable_kv_cache = getattr(config, "disable_kv_cache", False)
        if self.disable_kv_cache:
            # 无 KV cache:没有页池,也就没有块管理;每步都要装下整条序列
            self.block_manager = None
            self.max_num_batched_tokens = max(
                self.max_num_batched_tokens, config.max_model_len)
        else:
            self.block_manager = BlockManager(
                config.num_kvcache_blocks, config.kvcache_block_size,
                has_linear_attention=config.has_linear_attention,
                num_state_groups=config.num_linear_state_groups,
                disable_cache=getattr(config, "disable_cache", False))
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)
        
    def schedule(self) -> tuple[list[Sequence], bool]:
        if self.disable_kv_cache:
            return self.schedule_cacheless()
        if self.config.has_linear_attention:
            return self.schedule_linear_attention()
        else:
            return self.schedule_full_attention()

    def schedule_cacheless(self) -> tuple[list[Sequence], bool]:
        """无 KV cache 模式:每个 step 都把整段序列当 prefill 重算。

        没有页池,所以没有块分配、前缀复用和抢占;``num_cached_tokens`` 恒为 0,
        调度单位是"整条序列"。``max_num_batched_tokens`` 在 ``__init__`` 里已经抬到
        ≥ ``max_model_len``,否则一条序列都放不下。
        """
        scheduled_seqs: list[Sequence] = []
        num_batched_tokens = 0

        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens:
                break
            self.waiting.popleft()
            num_batched_tokens += len(seq)
            seq.status = SequenceStatus.RUNNING
            seq.stats.mark_prefill_start()
            scheduled_seqs.append(seq)

        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens:
                self.running.appendleft(seq)
                break
            num_batched_tokens += len(seq)
            scheduled_seqs.append(seq)

        assert scheduled_seqs, (
            "没有序列能塞进单步预算(max_num_batched_tokens="
            f"{self.max_num_batched_tokens}):无 KV cache 模式要求它不小于最长上下文")
        for seq in scheduled_seqs:
            seq.num_cached_tokens = 0
            seq.num_scheduled_tokens = len(seq)
            seq.is_prefill = True
        # postprocess 里完成的序列要从 running 摘掉,所以先全部挂回 running
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, True
    
    def schedule_linear_attention(self) -> tuple[list[Sequence], bool]:
            scheduled_seqs = []
            num_batched_tokens = 0
    
            # prefill
            skipped = 0
            while (self.waiting and len(scheduled_seqs) < self.max_num_seqs
                    and skipped < len(self.waiting)):
                seq = self.waiting[0]
                remaining = self.max_num_batched_tokens - num_batched_tokens
                if remaining == 0:
                    break
                if not seq.block_table:
                    num_cached_blocks, state_ids = self.block_manager.can_allocate_prefill(seq)
                    if num_cached_blocks == -1:
                        break
                    num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
                else:
                    num_tokens = seq.num_tokens - seq.num_cached_tokens
                if remaining < num_tokens and scheduled_seqs:
                    break
                if not seq.block_table:
                    self.block_manager.allocate_prefill(seq, num_cached_blocks, state_ids)
                    seq.stats.mark_prefill_start()
                    if self.block_manager.enable_prefix_cache:
                        seq.stats.record_prefix_cache(seq.num_cached_tokens)
                # 每段 prefill 停在 chunk 边界上,线性状态才留得下可复用的快照
                seq.num_scheduled_tokens = self.clamp_tokens(seq, num_tokens, remaining)
                
                num_batched_tokens += seq.num_scheduled_tokens
                if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                    seq.status = SequenceStatus.RUNNING             # 毕业:出队进 running，准备 decode
                    self.waiting.popleft()
                    self.running.append(seq)
                elif seq.num_scheduled_tokens < remaining:
                    self.waiting.rotate(-1)                         # 主动停在 chunk 边界:让路,本步不再回访
                    skipped += 1
                else:
                    pass                                            # 预算耗尽:留在队头,下步优先续算
                scheduled_seqs.append(seq)
    
            if scheduled_seqs:
                return scheduled_seqs, True
    
            # decode
            while self.running and len(scheduled_seqs) < self.max_num_seqs:
                seq = self.running.popleft()
                # 如果 seq 不够 block，就从后面的 seq 抢占
                while not self.block_manager.can_append_block(seq):
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                else:
                    seq.num_scheduled_tokens = 1
                    seq.is_prefill = False
                    self.block_manager.may_append_block(seq)
                    scheduled_seqs.append(seq)
            assert scheduled_seqs
            self.running.extendleft(reversed(scheduled_seqs))
            return scheduled_seqs, False

    def schedule_full_attention(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks, state_ids = self.block_manager.can_allocate_prefill(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:
                break
            if not seq.block_table:
                self.block_manager.allocate_prefill(seq, num_cached_blocks, state_ids)
                seq.stats.mark_prefill_start()
                if self.block_manager.enable_prefix_cache:
                    seq.stats.record_prefix_cache(seq.num_cached_tokens)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            # 如果 seq 不够 block，就从后面的 seq 抢占
            while not self.block_manager.can_append_block(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append_block(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        if self.disable_kv_cache:
            self.postprocess_cacheless(seqs, token_ids)
            return
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            self.block_manager.release_state_copy(seq)    # 这一步 forward 前该发的 copy 已经发过
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                # 停在 chunk 边界上:冻结快照、换新块(postprocess 里不在边界时是空操作)
                self.block_manager.cache_linear_state(seq)
                continue
            seq.append_token(token_id)
            finished = ((not seq.ignore_eos and token_id in self.eos_ids)
                        or seq.num_completion_tokens == seq.max_tokens)
            if is_prefill or self.snapshot_decode_states:
                self.block_manager.cache_linear_state(seq, rotate=not finished)
            if finished:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)

    def postprocess_cacheless(self, seqs: list[Sequence], token_ids: list[int]):
        """无 KV cache:没有块要回收,``num_cached_tokens`` 永远是 0(每步重算整段)。"""
        for seq, token_id in zip(seqs, token_ids):
            seq.num_cached_tokens = 0
            seq.num_scheduled_tokens = 0
            seq.append_token(token_id)
            finished = ((not seq.ignore_eos and token_id in self.eos_ids)
                        or seq.num_completion_tokens == seq.max_tokens)
            if finished:
                seq.status = SequenceStatus.FINISHED
                self.running.remove(seq)

    def clamp_tokens(self, seq: Sequence, num_tokens: int, remaining: int):
        """把一段 prefill 截在最后一个完整 block 的边界上。"""
        budget = min(num_tokens, remaining)
        end = seq.num_cached_tokens + budget
        aligned_end = end - end % self.block_size
        if aligned_end <= seq.num_cached_tokens:
            # 这一段跨不过任何 block 边界(prompt 尾巴,或预算不到边界):直接算完
            return budget
        return aligned_end - seq.num_cached_tokens
