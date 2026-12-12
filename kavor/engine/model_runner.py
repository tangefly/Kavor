import pickle
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Event

import torch
import torch.distributed as dist
from tqdm.auto import tqdm

from kavor.config import Config
from kavor.engine.cache_pool import CachePool
from kavor.engine.mm_assembler import MMInputAssembler
from kavor.engine.mm_cache import MMCache
from kavor.engine.sequence import Sequence
from kavor.kernels.sampler import Sampler
from kavor.models import AutoModelForCausalLM
from kavor.utils.context import get_context, reset_context, set_context
from kavor.utils.logger import logger


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        # Set for real by capture_cudagraph(); stays False when graphs are off.
        self.graph_captures_head = False
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.enable_log = self.rank == 0

        dist.init_process_group(
            "nccl", f"tcp://localhost:{config.rdzv_port}",
            world_size=self.world_size, rank=rank, device_id=torch.device(f"cuda:{rank}"))
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(config.text_config.dtype)
        torch.set_default_device("cuda")
        Sequence.block_size = config.kvcache_block_size
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_config, use_tqdm=self.enable_log)
        # 模型自己声明"我的注意力表达不成 分页KV+causal kernel"时,引擎走无 KV cache
        # 的全量重算模式:不建页池、不做 chunked prefill、每个 step 重算整段序列。
        self.config.disable_kv_cache = not getattr(self.model, "requires_kv_cache", True)
        if self.config.disable_kv_cache:
            # 图捕获要求形状固定,而这个模式每步的 token 数都随序列增长
            self.enforce_eager = True
            self.config.enforce_eager = True
            if self.enable_log:
                logger.info(
                    "This model has no KV cache: every step re-runs the whole sequence "
                    "(no page pool, no chunked prefill, no CUDA graph). "
                    "--gpu-memory-utilization / --kvcache-block-size are ignored.")
        elif not getattr(self.model, "supports_cuda_graph", True):
            # 前向里还有 host 侧同步(例如 PLE 的 .tolist()),图捕获会把它固化
            self.enforce_eager = True
            self.config.enforce_eager = True
            if self.enable_log:
                logger.info(
                    "This model disables CUDA graphs: its forward still has host-side "
                    "synchronization. KV cache / chunked prefill are unaffected.")
        self.sampler = self._build_sampler()
        self.mm_cache = None
        # 码表常驻 CPU 的模型(例如 Qwen4 的 PLE)把 decode 查表放在图外:模型自己提供
        # prepare_ple_step(input_ids_host, bs),这里只负责建静态 buffer 和每步调用。
        self.prepare_ple_step = getattr(self.model, "prepare_ple_step", None)
        if self.prepare_ple_step is not None:
            if self.config.disable_kv_cache:
                # 没有页池就没有 linear 状态槽,PLE 的 host 前处理无法寻址
                self.prepare_ple_step = None
            else:
                self.model.setup_graph_ple(max(1, self.config.max_num_seqs))
        self.allocate_kv_cache()
        self.mm_assembler = MMInputAssembler(
            self.model, config, self.mm_cache, self.rank, self.world_size, self.enable_log)
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                try:
                    self.shm = SharedMemory(name="kavor")
                    self.shm.close()
                    self.shm.unlink()
                    logger.warning("Removed stale shared memory.")
                except FileNotFoundError:
                    pass
                self.shm = SharedMemory(name="kavor", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="kavor")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        if n + 4 > len(self.shm.buf):
            raise RuntimeError(
                f"TP worker payload is {n / 2**20:.1f} MB, over the "
                f"{len(self.shm.buf) / 2**20:.0f} MB shared buffer: keep large tensors "
                "out of args; multimodal pixels travel over NCCL "
                "(mm_inputs.scatter_pixels_to_ranks), not shared memory")
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def profile_prefill_shape(self) -> tuple[int, int]:
        """Worst-case prefill shape: (longest single sequence, number of sequences)."""
        seq_len = min(self.config.max_num_batched_tokens, self.config.max_model_len)
        num_seqs = max(1, min(self.config.max_num_batched_tokens // seq_len,
                              self.config.max_num_seqs))
        return seq_len, num_seqs

    def _padding_slot_ids(self, bs: int) -> torch.Tensor | None:
        if self.cache is None:
            return None
        slots = self.cache.linear_padding_slots
        if slots is None:
            return None
        row = torch.tensor(slots, dtype=torch.int64, device="cuda")
        return row.unsqueeze(0).expand(bs, -1).contiguous()

    @torch.inference_mode()
    def warmup_model(self):
        """Run the worst-case prefill once: profiling plus the one-off kernel/compile cost.

        The real ``run()`` path cannot be used here: fake sequences have no block table,
        which would leave ``slot_mapping`` empty and trip the store-kvcache assertion.
        """
        seq_len, num_seqs = self.profile_prefill_shape()
        total = seq_len * num_seqs
        input_ids = torch.zeros(total, dtype=torch.int64, device="cuda")
        positions = torch.arange(seq_len, device="cuda").repeat(num_seqs)
        cu_seqlens = torch.arange(0, total + 1, seq_len, dtype=torch.int32, device="cuda")
        # the temporary profiling pool is sized for ``total`` tokens, so these slots are valid
        slot_mapping = torch.arange(total, dtype=torch.int32, device="cuda")
        block_tables = None
        if getattr(self.model, "needs_prefill_block_table", False):
            # QSA 的压缩缓存按 block table 寻址;预热也给一张合法表,让稀疏路径进 profile
            block_size = self.cache.block_size
            num_blocks = (total + block_size - 1) // block_size
            block_tables = torch.arange(
                num_blocks, dtype=torch.int32, device="cuda").repeat(num_seqs, 1)
        set_context(True, cu_seqlens, cu_seqlens, seq_len, seq_len,
                    slot_mapping, None, block_tables, self._padding_slot_ids(num_seqs))
        try:
            logits = self.model.compute_logits(self.model(input_ids, positions))
            # TP 下每个 rank 只持有自己的词表分片,sampler 内部 all_gather 合并
            # 候选,所以每个 rank 都要参与(峰值里要算上这段 scratch)
            self.sampler(logits, torch.ones(num_seqs, dtype=torch.float32, device="cuda"))
        finally:
            reset_context()

    @torch.inference_mode()
    def _profile_decode(self, bs: int):
        """Run one decode step at ``bs`` (the largest captured graph) to measure its peak."""
        slot_mapping = torch.zeros(bs, dtype=torch.int32, device="cuda")
        context_lens = torch.ones(bs, dtype=torch.int32, device="cuda")
        block_tables = torch.zeros(bs, 1, dtype=torch.int32, device="cuda")
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens,
                    block_tables=block_tables, linear_slot_ids=self._padding_slot_ids(bs))
        try:
            input_ids = torch.zeros(bs, dtype=torch.int64, device="cuda")
            positions = torch.zeros(bs, dtype=torch.int64, device="cuda")
            logits = self.model.compute_logits(self.model(input_ids, positions))
            # 同 warmup_model:sampler 是 vocab-parallel 的,每个 rank 都要调用
            self.sampler(logits, torch.ones(bs, dtype=torch.float32, device="cuda"))
        finally:
            reset_context()

    @torch.inference_mode()
    def profile_activation_peak(self, max_bs: int) -> int:
        """Measure prefill/decode activation peaks and return the bytes to keep free.

        With CUDA graphs we must keep a second decode peak: capture warms up eagerly and
        ``torch.cuda.graph`` allocates its own private pool, so the eager warmup's cached
        blocks cannot be reused by the graph pool.

        No extra margin is added on purpose: the pool is sized from
        ``gpu_memory_utilization``, so whatever is left between that and the total stays
        unused and is the actual safety net. Keep the utilization at or below ~0.95 if you
        want that net to stay larger than allocator/graph-exec noise.
        """
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        def measure(fn) -> int:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_stats()["allocated_bytes.all.current"]
            fn()
            torch.cuda.synchronize()
            return torch.cuda.memory_stats()["allocated_bytes.all.peak"] - base

        print(f"[dbg r{self.rank}] warmup start", flush=True)
        prefill_peak = measure(self.warmup_model)
        print(f"[dbg r{self.rank}] warmup done", flush=True)
        decode_peak = measure(lambda: self._profile_decode(max_bs))
        print(f"[dbg r{self.rank}] prof_decode done", flush=True)
        graph_pool = 0 if self.enforce_eager else decode_peak
        reserve = graph_pool + max(prefill_peak, decode_peak)
        if self.enable_log:
            logger.info(
                "Reserving %.2f GiB for activations: prefill %.2f GiB, "
                "decode %.2f GiB at bs=%d, CUDA graph pool %.2f GiB",
                reserve / 2**30, prefill_peak / 2**30,
                decode_peak / 2**30, max_bs, graph_pool / 2**30)
        return reserve

    def _build_sampler(self) -> Sampler:
        """按输出头的词表切分配置 sampler;TP=1 时就是普通全词表采样。

        ``ParallelLMHead`` 只返回本 rank 的词表分片,采样器需要知道分片起点和整张
        词表宽度(Gumbel 噪声按全局列号算,结果与单卡逐位一致)。
        """
        head = getattr(self.model, "lm_head", None)
        if (self.world_size > 1 and head is not None
                and hasattr(head, "vocab_start_idx")
                and hasattr(head, "num_embeddings")):
            return Sampler(
                tp_size=self.world_size,
                vocab_start=head.vocab_start_idx,
                total_vocab_size=head.num_embeddings)
        return Sampler()

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        mm_kwargs: dict | None = None,
        temperatures: torch.Tensor | None = None,
    ):
        if is_prefill or self.enforce_eager or input_ids.size(0) > self.graph_bs[-1]:
            logits = self.model(input_ids, positions, **(mm_kwargs or {}))
            return self.model.compute_logits(logits)
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            if graph_vars["linear_slot_ids"] is not None:
                # padding 行按组填各自的预留块;真实行随后覆盖。
                graph_vars["linear_slot_ids"].copy_(self.padding_slot_row)
                graph_vars["linear_slot_ids"][:bs] = context.linear_slot_ids
            if self.graph_captures_head:
                # lm_head + sampling live in the graph: temperatures go to a
                # persistent buffer and replay produces the tokens directly
                graph_vars["temperatures"][:bs].copy_(temperatures)
                graph.replay()
                return None
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        try:
            mm_kwargs = self.mm_assembler.prepare(seqs) if is_prefill else {}
            # TP>1 时 sampler 也要在每个 rank 上跑(本地取候选 + all_gather 合并)
            temperatures = self.prepare_sample(seqs)
            logits = self.run_model(input_ids, positions, is_prefill, mm_kwargs, temperatures)
        finally:
            self.mm_assembler.release_pins()
        if self.cache is not None:
            self.cache.record_linear_states(seqs)
        # ``logits is None`` 只出现在 head 被捕获进 CUDA graph 的路径:此时图内已经
        # 采完样,tokens 在静态 buffer 里。其余情况每个 rank 都持有自己的词表分片
        # logits,并在本地参与采样。
        if logits is None and self.graph_captures_head:
            bs = input_ids.size(0)
            # 只有 rank 0 需要 tolist(一次 D2H 同步);其余 rank 直接进入下一步,
            # 由 shm event 与 rank 0 对齐。
            token_ids = (self.graph_vars["sampled_tokens"][:bs].tolist()
                         if self.rank == 0 else None)
        else:
            tokens = self.sampler(logits, temperatures)
            token_ids = tokens.tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        text_config = config.text_config
        max_bs = min(self.config.max_num_seqs, 512, self.cache.max_concurrent())
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, text_config.hidden_size)
        temperatures = torch.ones(max_bs, dtype=torch.float32)
        sampled_tokens = torch.zeros(max_bs, dtype=torch.int64)
        # vocab-parallel 采样后 head 只剩一次 [rows, TP] 的候选 all_gather(NCCL
        # 采集进图是引擎已有的能力),head + 采样整体进图:decode 每步只有一次
        # graph replay,不再有 eager 的通信调用(和图的 NCCL 流混用会偶发毫秒级停顿)。
        self.graph_captures_head = True
        padding_slots = self.cache.linear_padding_slots
        linear_slot_ids = (None if padding_slots is None else
                           torch.tensor(padding_slots, dtype=torch.int64)
                           .unsqueeze(0).expand(max_bs, -1).contiguous())
        self.padding_slot_row = (None if padding_slots is None else
                                 torch.tensor(padding_slots, dtype=torch.int64))
        self.graph_bs = [bs for bs in (1, 2, 4, 8) if bs <= max_bs]
        self.graph_bs += list(range(16, max_bs + 1, 16))
        if self.graph_bs[-1] != max_bs:
            self.graph_bs.append(max_bs)
        self.graphs = {}
        self.graph_pool = None

        def forward_with_head(bs):
            logits = self.model.compute_logits(outputs[:bs])
            self.sampler(logits, temperatures[:bs], out=sampled_tokens[:bs])

        pbar = tqdm(reversed(self.graph_bs), total=len(self.graph_bs),
                    desc="Capturing CUDA graphs", dynamic_ncols=True,
                    disable=not self.enable_log)
        for bs in pbar:
            pbar.set_postfix(batch_size=bs)
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs],
                        block_tables=block_tables[:bs],
                        linear_slot_ids=None if linear_slot_ids is None else linear_slot_ids[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            if self.graph_captures_head:
                forward_with_head(bs)    # eager first: JIT and memory land in the pool
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
                if self.graph_captures_head:
                    forward_with_head(bs)
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            linear_slot_ids=linear_slot_ids,
            outputs=outputs,
            temperatures=temperatures,
            sampled_tokens=sampled_tokens,
        )

    def allocate_kv_cache(self):
        """Build the page pool in two phases: probe the forward peak on a small
        temporary pool, then plan the real pool around the measured reserve.

        ``gpu_memory_utilization`` bounds weights + page pool + forward peak, and
        the pool size itself moves that peak (its largest term is the batch-sized
        linear-attention state), so plan optimistically, profile, then plan again.
        """
        if self.config.disable_kv_cache:
            # 无 KV cache 模式:不要页池,线性注意力的状态也不复用(每步重算整段)。
            # self.cache = None 是后续所有"有页池才做的事"的开关。
            self.cache = None
            self.mm_cache = None
            self.config.num_kvcache_blocks = 0
            self.config.has_linear_attention = False
            self.config.num_linear_state_groups = 0
            return
        # the mm pool must come first: the KV budget is derived from mem_get_info,
        # so a live mm pool is subtracted automatically
        self.mm_cache = MMCache.from_config(self.config)
        if self.mm_cache is not None and not hasattr(self.model, "get_mm_embeddings"):
            if self.enable_log:
                logger.warning(
                    "mm cache disabled: the model does not implement get_mm_embeddings")
            self.mm_cache = None
        if self.enable_log:
            if self.mm_cache is not None:
                self.mm_cache.log_summary()
            elif self.config.enable_mm_cache:
                reason = (
                    "the model has no vision tower" if self.config.vision_config is None
                    else "--mm-cache-size-gb is not positive")
                logger.warning("mm cache disabled: enable_mm_cache is on but %s", reason)

        self.cache = CachePool(self.model, self.config, self.world_size)
        print(f"[dbg r{self.rank}] cache created", flush=True)

        # 1) optimistic plan without an activation reserve; real capacity never
        #    exceeds it, so it caps the batch size used for profiling
        self.cache.plan()
        probe_bs = min(self.config.max_num_seqs, 512, self.cache.max_concurrent())

        # 2) temporary pool just big enough for the prefill profiling pass, since
        #    prefill slot_mapping must land inside the pool. The probe forwards
        #    also address one padding block per state group, so reserve those.
        seq_len, num_seqs = self.profile_prefill_shape()
        profile_blocks = ((seq_len * num_seqs + self.cache.block_size - 1) // self.cache.block_size
                          + self.cache.num_state_groups)
        self.cache.allocate(num_blocks=profile_blocks)
        print(f"[dbg r{self.rank}] temp pool allocated ({profile_blocks} blocks)", flush=True)

        # 3) measure the peak, then build the real pool (allocate frees the temp one)
        reserve = self.profile_activation_peak(probe_bs)
        layout = self.cache.allocate(reserve=reserve)

        self.block_size = layout.block_size
        Sequence.block_size = self.block_size
        self.config.kvcache_block_size = self.block_size
        self.config.num_kvcache_blocks = layout.num_blocks
        self.config.has_linear_attention = self.cache.has_linear_attention
        self.config.num_linear_state_groups = self.cache.num_state_groups

        # 4) clamp max_num_seqs to what the pool can really hold; the Scheduler and
        #    the CUDA graphs both use this value
        capacity = self.cache.max_concurrent()
        if capacity < self.config.max_num_seqs:
            if self.enable_log:
                logger.warning(
                    "Lowering max_num_seqs from %d to %d: the pool has %d blocks "
                    "and each sequence needs 1 KV block plus %d state blocks",
                    self.config.max_num_seqs, capacity, self.cache.num_blocks,
                    self.cache.num_state_groups)
            self.config.max_num_seqs = capacity
        if self.enable_log:
            self.cache.log_summary()

    def prepare_prefill(self, seqs: list[Sequence]):
        # sequences that hit a prefix snapshot or just crossed a chunk boundary:
        # copy the frozen state into their own mutable blocks first
        if self.cache is not None:
            self.cache.copy_linear_states(seqs)
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        has_mm = any(seq.is_multimodal for seq in seqs)
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            if has_mm:
                positions.append(self.position_ids(seq, start, end))
            else:
                positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if (cu_seqlens_k[-1] > cu_seqlens_q[-1]     # prefix cache
                or getattr(self.model, "needs_prefill_block_table", False)):
            # QSA 层即使没有 prefix cache 也要用 block table 寻址压缩缓存
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        if has_mm:
            positions = torch.cat(positions, dim=1).cuda(non_blocking=True)     # (3, total tokens)
        else:
            positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        linear_slot_ids = (None if self.cache is None
                           else self.cache.prepare_linear_slot_ids(seqs))
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables, linear_slot_ids)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        # sequences that just crossed a chunk boundary: copy the frozen snapshot
        # into the new block, then decode in place on it
        self.cache.copy_linear_states(seqs)
        self.cache.check_linear_states(seqs)
        input_ids_host = [seq.last_token for seq in seqs]
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1 + (seq.mm_inputs.rope_delta if seq.mm_inputs is not None else 0))
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        linear_slot_ids = self.cache.prepare_linear_slot_ids(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens,
                    block_tables=block_tables, linear_slot_ids=linear_slot_ids)
        if self.prepare_ple_step is not None:
            # 码表在 CPU 上的模型:图外的 host 查表,结果写进静态 buffer
            self.prepare_ple_step(input_ids_host, len(seqs))
        return input_ids, positions

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def position_ids(self, seq: Sequence, start: int, end: int) -> torch.Tensor:
        if seq.is_multimodal:
            return self.model.mm_position_ids(seq)[:, start:end] 
        return torch.arange(start, end).unsqueeze(0).expand(3, -1)
