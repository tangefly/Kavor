from collections import deque
from itertools import islice

from kavor.config import Config, normalize_eos_token_ids
from kavor.engine.block_manager import BlockManager
from kavor.engine.kv_offload import KVOffloadPlanner
from kavor.engine.sequence import Sequence, SequenceStatus
from kavor.kernels.sampler import Sampler
from kavor.utils.logger import logger


class Scheduler:

    def __init__(self, config: Config):
        self.config = config
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        # Fair scheduling without PD disaggregation: when both a prefill queue
        # and running decode sequences exist, alternate one prefill chunk with
        # up to decode_steps_per_prefill decode steps.  0 restores strict
        # prefill priority.
        self.decode_steps_per_prefill = int(
            getattr(config, "decode_steps_per_prefill", 0) or 0)
        self._decode_steps_left = 0
        self._direct_expert_offload = (
            getattr(config, "expert_offload", False)
            and getattr(config, "expert_offload_mode", None) == "direct")
        self._initial_prefill_end: int | None = None
        self.decode_graph_batch_target = 0
        eos_ids = normalize_eos_token_ids(getattr(config, "eos_token_ids", ()))
        if not eos_ids and getattr(config, "eos", -1) >= 0:
            eos_ids = [int(config.eos)]
        self.eos_ids = set(eos_ids)
        # 兼容旧属性:第一个 EOS id(通常主终止符)
        self.eos = next(iter(self.eos_ids), -1)
        self.block_size = config.kvcache_block_size
        self.snapshot_decode_states = getattr(config, "snapshot_decode_states", False)
        self.disable_kv_cache = getattr(config, "disable_kv_cache", False)
        self.speculative_method = getattr(config, "speculative_method", "none")
        self.speculative_num_tokens = int(
            getattr(config, "speculative_num_tokens", 0) or 0)
        self.speculative_max_batch_size = int(
            getattr(config, "speculative_max_batch_size", 0) or 0)
        self.kv_offload = None
        if self.disable_kv_cache:
            # 无 KV cache:没有页池,也就没有块管理;每步都要装下整条序列
            self.kv_offload = None
            self.block_manager = None
            self.max_num_batched_tokens = max(
                self.max_num_batched_tokens, config.max_model_len)
        else:
            self.kv_offload = self._build_kv_offload_planner()
            self.block_manager = BlockManager(
                config.num_kvcache_blocks, config.kvcache_block_size,
                has_linear_attention=config.has_linear_attention,
                num_state_groups=config.num_linear_state_groups,
                disable_cache=getattr(config, "disable_cache", False),
                kv_offload=self.kv_offload)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def _build_kv_offload_planner(self) -> KVOffloadPlanner | None:
        config = self.config
        if getattr(config, "disable_cache", False):
            return None
        unit_bytes = int(getattr(config, "kv_offload_unit_bytes", 0) or 0)
        cpu_units = int(getattr(config, "kv_offload_cpu_units", 0) or 0)
        disk_units = int(getattr(config, "kv_offload_disk_units", 0) or 0)
        if unit_bytes <= 0 or (cpu_units <= 0 and disk_units <= 0):
            return None
        return KVOffloadPlanner(
            unit_bytes=unit_bytes,
            cpu_units=cpu_units,
            disk_units=disk_units,
            num_state_groups=getattr(config, "num_linear_state_groups", 0) or 0)

    def take_kv_offload_ops(self):
        return [] if self.kv_offload is None else self.kv_offload.take_ops()

    def commit_kv_offload_ops(self):
        if self.kv_offload is not None:
            self.kv_offload.commit()

    def log_kv_offload_summary(self):
        if self.kv_offload is not None:
            logger.info("KV cache offload summary: %s", self.kv_offload.summary())

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)
        
    def schedule(self) -> tuple[list[Sequence], bool]:
        if self.disable_kv_cache:
            return self.schedule_cacheless()
        if self.config.has_linear_attention:
            if self._direct_expert_offload:
                pending = min(len(self.waiting) + len(self.running), self.max_num_seqs)
                if not self.running and not any(s.num_completion_tokens for s in self.waiting):
                    self.decode_graph_batch_target = pending
                else:
                    # Keep a cohort's graph shape as early requests finish.
                    self.decode_graph_batch_target = max(self.decode_graph_batch_target, pending)
            if not self.running and self._direct_expert_offload:
                self._initial_prefill_end = None
                if self.decode_steps_per_prefill > 1 and len(self.waiting) >= 4:
                    cohort = list(islice(self.waiting, min(16, self.max_num_seqs)))
                    short_prompt = min(self.max_num_batched_tokens, 2048)
                    if len(cohort) >= 4 and all(
                            seq.num_completion_tokens == 0 and seq.num_tokens <= short_prompt
                            for seq in cohort):
                        self._initial_prefill_end = cohort[-1].seq_id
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
    
    def _finish_prefill_batch(
        self, scheduled_seqs: list[Sequence],
    ) -> tuple[list[Sequence], bool]:
        if scheduled_seqs and self.decode_steps_per_prefill > 0 and (
                self.running or self.waiting):
            self._decode_steps_left = self.decode_steps_per_prefill
            if self._initial_prefill_end is not None:
                if (self.waiting and self.waiting[0].seq_id <= self._initial_prefill_end
                        and len(self.running) < self.max_num_seqs):
                    # Keep one decode step between chunks while forming the
                    # initial batch. Later arrivals use the configured quantum.
                    self._decode_steps_left = 1
                else:
                    self._initial_prefill_end = None
        return scheduled_seqs, True

    def _maybe_disable_spec(self):
        """Stick the whole active set to the ordinary path above the batch cap.

        MTP verify processes K+1 target rows per sequence, multiplying MoE
        expert traffic at concurrency; also, requests that share a batch with a
        disabled request must switch too so the path stays uniform and MTP KV
        state never becomes stale mid-batch. Sticky until all requests finish.
        """
        if self.speculative_method != "mtp":
            return
        active = list(self.running) + list(self.waiting)
        if not active:
            return
        if (any(seq.spec_disabled for seq in active)
                or (self.speculative_max_batch_size > 0
                    and len(active) > self.speculative_max_batch_size)):
            for seq in active:
                seq.spec_disabled = True

    def _schedule_fallback(self, prefill_fn) -> tuple[list[Sequence], bool]:
        """Prefill first, then decode; retry prefill after a self-preempt."""
        batch = prefill_fn()
        if batch:
            return self._finish_prefill_batch(batch)
        batch, is_prefill = self._schedule_decode()
        if batch:
            return batch, is_prefill
        # _schedule_decode may have preempted its last running sequence,
        # returning its blocks to the pool; retry prefill with those blocks.
        batch = prefill_fn()
        if batch:
            return self._finish_prefill_batch(batch)
        bm = self.block_manager
        raise RuntimeError(
            "no sequence can be scheduled: waiting prompts do not fit in the "
            f"KV page pool ({len(bm.blocks)} blocks, "
            f"{bm.num_state_groups} state groups, "
            f"{len(bm.free_block_ids)} free); lower --max-model-len or raise "
            "--gpu-memory-utilization")

    def schedule_linear_attention(self) -> tuple[list[Sequence], bool]:
        if not self.waiting:
            self._decode_steps_left = 0
        elif (self.running and self.decode_steps_per_prefill > 0
              and self._decode_steps_left > 0):
            self._decode_steps_left -= 1
            batch, is_prefill = self._schedule_decode()
            if batch:
                return batch, is_prefill
            # Decode preempted all running sequences to free blocks; retry as
            # prefill below instead of returning an empty step.
        if self.waiting:
            batch = self._schedule_prefill_linear()
            if batch:
                return self._finish_prefill_batch(batch)
        return self._schedule_fallback(self._schedule_prefill_linear)

    def _schedule_prefill_linear(self) -> list[Sequence]:
        self._maybe_disable_spec()
        scheduled_seqs: list[Sequence] = []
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
                    # 池满时这条新请求暂时拿不到块;轮转到队尾,让后面已经
                    # 持有块的分块 prefill 继续推进。
                    self.waiting.rotate(-1)
                    skipped += 1
                    continue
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
            seq.spec_num_tokens = 0
            # 每段 prefill 停在 chunk 边界上,线性状态才留得下可复用的快照
            seq.num_scheduled_tokens = self.clamp_tokens(seq, num_tokens, remaining)

            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING             # 毕业:出队进 running，准备 decode
                self.waiting.popleft()
                self.running.append(seq)
            else:
                # Chunk-level round-robin: even when this chunk used the
                # whole budget, move it behind other waiting prompts so a
                # huge prompt cannot head-of-line block the rest.
                if len(self.waiting) > 1:
                    self.waiting.rotate(-1)
                skipped += 1
            scheduled_seqs.append(seq)
        return scheduled_seqs

    def schedule_full_attention(self) -> tuple[list[Sequence], bool]:
        if not self.waiting:
            self._decode_steps_left = 0
        elif (self.running and self.decode_steps_per_prefill > 0
              and self._decode_steps_left > 0):
            self._decode_steps_left -= 1
            batch, is_prefill = self._schedule_decode()
            if batch:
                return batch, is_prefill
            # Decode preempted all running sequences to free blocks; retry as
            # prefill below instead of returning an empty step.
        if self.waiting:
            batch = self._schedule_prefill_full()
            if batch:
                return self._finish_prefill_batch(batch)
        return self._schedule_fallback(self._schedule_prefill_full)

    def _schedule_prefill_full(self) -> list[Sequence]:
        self._maybe_disable_spec()
        scheduled_seqs: list[Sequence] = []
        num_batched_tokens = 0

        # prefill (chunk-level round-robin among waiting prompts)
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
                    self.waiting.rotate(-1)
                    skipped += 1
                    continue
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
            seq.spec_num_tokens = 0
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            else:
                if len(self.waiting) > 1:
                    self.waiting.rotate(-1)
                skipped += 1
            scheduled_seqs.append(seq)
        return scheduled_seqs

    def _spec_decode_tokens(self, seq: Sequence) -> int:
        """Speculative draft count for a decode step (0 disables)."""
        if (self.speculative_method != "mtp"
                or self.speculative_num_tokens <= 0
                or seq.spec_disabled):
            return 0
        if self._penalty_active(seq):
            return 0
        if seq.temperature > 0:
            if seq.top_k <= 0 and seq.top_p < 1.0:
                return 0
            if seq.top_k > Sampler.CANDIDATE_TOPK:
                return 0
        room = self.config.max_model_len - 1 - seq.num_cached_tokens
        # Keep the full draft width even when max_tokens is close: the target
        # verify graph is captured for the full width, and postprocess trims
        # any extra accepted tokens at the request's max_tokens/eos limit.
        return max(0, min(self.speculative_num_tokens, room))

    @staticmethod
    def _penalty_active(seq: Sequence) -> bool:
        return (seq.repetition_penalty != 1.0
                or seq.presence_penalty != 0.0
                or seq.frequency_penalty != 0.0)

    def _schedule_decode(self):
        self._maybe_disable_spec()
        scheduled_seqs: list[Sequence] = []
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            k = self._spec_decode_tokens(seq)
            preempted_self = False
            while True:
                needed = self.block_manager.decode_new_blocks(seq, k)
                if needed <= len(self.block_manager.free_block_ids):
                    break
                if self.running:
                    self.preempt(self.running.pop())
                    continue
                if k > 0:
                    # Shrink this step's draft width instead of preempting when
                    # fewer reserved positions would fit in the free blocks.
                    k -= 1
                    continue
                self.preempt(seq)
                preempted_self = True
                break
            if preempted_self:
                continue
            seq.num_scheduled_tokens = 1
            seq.is_prefill = False
            seq.spec_num_tokens = k
            self.block_manager.allocate_decode_blocks(seq, needed)
            scheduled_seqs.append(seq)
        if not scheduled_seqs:
            # No running sequence fit.  They have all been moved back to
            # waiting (with blocks returned); callers retry prefill, which can
            # use the freed blocks instead of crashing on an empty decode.
            return [], False
        # Verify graphs/captured repair assume a uniform suffix width across
        # the batch; use the conservative common draft count.
        if self.speculative_method == "mtp":
            common = min(seq.spec_num_tokens for seq in scheduled_seqs)
            if common == 0 and any(
                    seq.spec_disabled for seq in scheduled_seqs):
                for seq in scheduled_seqs:
                    seq.spec_disabled = True
            for seq in scheduled_seqs:
                seq.spec_num_tokens = common
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.spec_num_tokens = 0
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        if self.disable_kv_cache:
            self.postprocess_cacheless(seqs, token_ids)
            return
        if (not is_prefill and token_ids
                and isinstance(token_ids[0], (list, tuple))):
            self.postprocess_spec_decode(seqs, token_ids)
            return
        for seq, token_id in zip(seqs, token_ids):
            # Non-spec decode does not update the MTP layer's KV cache, so
            # blocks produced in that mode must not enter prefix cache. Prefill
            # still runs the MTP pass and remains cacheable.
            disabled_decode = (not is_prefill) and seq.spec_disabled
            if not disabled_decode:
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
            if is_prefill or (self.snapshot_decode_states
                              and not disabled_decode):
                self.block_manager.cache_linear_state(seq, rotate=not finished)
            if finished:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)

    def postprocess_spec_decode(self, seqs: list[Sequence],
                                token_batches: list[list[int]]):
        """Commit speculative decode outputs (accepted drafts + bonus token)."""
        for seq, toks in zip(seqs, token_batches):
            seq.spec_num_tokens = 0
            seq.num_scheduled_tokens = 0
            if not toks:
                continue
            old_cached = seq.num_cached_tokens
            accepted: list[int] = []
            finished = False
            for raw in toks:
                tok = int(raw)
                seq.append_token(tok)
                accepted.append(tok)
                if ((not seq.ignore_eos and tok in self.eos_ids)
                        or seq.num_completion_tokens >= seq.max_tokens):
                    finished = True
                    break
            if finished:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                continue
            # Hash only the full KV blocks crossed by the accepted tokens.
            seq.num_cached_tokens = old_cached
            seq.num_scheduled_tokens = len(accepted)
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens = old_cached + len(accepted)
            seq.num_scheduled_tokens = 0
            self.block_manager.release_state_copy(seq)
            if self.snapshot_decode_states:
                self.block_manager.cache_linear_state(seq, rotate=True)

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
