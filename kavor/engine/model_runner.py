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
        # Set by capture_cudagraph(); stays False when graphs are off.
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
        # Models that cannot express attention as paged KV + causal kernels disable
        # the KV cache entirely: no page pool, no chunked prefill, full recompute.
        self.config.disable_kv_cache = not getattr(self.model, "requires_kv_cache", True)
        if self.config.disable_kv_cache:
            # Every step has a different token count, so graph capture is impossible.
            self.enforce_eager = True
            self.config.enforce_eager = True
            if self.enable_log:
                logger.info(
                    "This model has no KV cache: every step re-runs the whole sequence "
                    "(no page pool, no chunked prefill, no CUDA graph). "
                    "--gpu-memory-utilization / --kvcache-block-size are ignored.")
        elif not getattr(self.model, "supports_cuda_graph", True):
            # The forward still has host-side sync, which capture would freeze in.
            self.enforce_eager = True
            self.config.enforce_eager = True
            if self.enable_log:
                logger.info(
                    "This model disables CUDA graphs: its forward still has host-side "
                    "synchronization. KV cache / chunked prefill are unaffected.")
        self.sampler = self.build_sampler()
        # Penalty state is tracked per sequence id on every rank when a request
        # asks for repetition/presence/frequency penalties. Those requests use
        # the eager path (penalties need host-side token history).
        self._penalty_state: dict[int, dict] = {}
        self._penalty_step = 0
        self.mm_cache = None
        # Models with a CPU-resident lookup table (Qwen4 PLE) do their decode lookup
        # outside the graph: the model exposes prepare_ple_step(input_ids_host, bs).
        self.prepare_ple_step = getattr(self.model, "prepare_ple_step", None)
        if self.prepare_ple_step is not None:
            if self.config.disable_kv_cache:
                # No page pool means no linear state slots to address.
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
                # Sequence.__getstate__ ships the whole prompt during prefill, so
                # the payload grows with context length: 1 MB is not enough for
                # long-context models. /dev/shm holds the buffer, not GPU memory.
                self.shm = SharedMemory(name="kavor", create=True, size=2**26)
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
            del self.graph_block_tables, self.graph_widths_by_bs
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

    def padding_slot_ids(self, bs: int) -> torch.Tensor | None:
        if self.cache is None:
            return None
        slots = self.cache.linear_padding_slots
        if slots is None:
            return None
        row = torch.tensor(slots, dtype=torch.int64, device="cuda")
        return row.unsqueeze(0).expand(bs, -1).contiguous()

    @torch.inference_mode()
    def warmup_model(self):
        """Run the worst-case prefill once: profiling plus one-off kernel/compile cost.

        The real run() path cannot be used here: fake sequences have no block table,
        which would leave slot_mapping empty and trip the store-kvcache assertion.
        """
        seq_len, num_seqs = self.profile_prefill_shape()
        total = seq_len * num_seqs
        input_ids = torch.zeros(total, dtype=torch.int64, device="cuda")
        positions = torch.arange(seq_len, device="cuda").repeat(num_seqs)
        cu_seqlens = torch.arange(0, total + 1, seq_len, dtype=torch.int32, device="cuda")
        # The temporary profiling pool is sized for total tokens, so these slots are valid.
        slot_mapping = torch.arange(total, dtype=torch.int32, device="cuda")
        block_tables = None
        if getattr(self.model, "needs_prefill_block_table", False):
            # QSA addresses its compressed cache through the block table; hand the
            # warmup a valid table so the sparse path is profiled too.
            block_size = self.cache.block_size
            num_blocks = (total + block_size - 1) // block_size
            block_tables = torch.arange(
                num_blocks, dtype=torch.int32, device="cuda").repeat(num_seqs, 1)
        set_context(True, cu_seqlens, cu_seqlens, seq_len, seq_len,
                    slot_mapping, None, block_tables, self.padding_slot_ids(num_seqs))
        try:
            logits = self.model.compute_logits(self.model(input_ids, positions))
            # With TP every rank samples its own vocab shard and all_gathers the
            # candidates, so every rank must run the sampler to size the scratch.
            self.sampler(logits, torch.ones(num_seqs, dtype=torch.float32, device="cuda"))
        finally:
            reset_context()

    @torch.inference_mode()
    def profile_decode(self, bs: int, blocks: int):
        """Run one eager decode step at batch size bs with a blocks-wide block table."""
        slot_mapping = torch.zeros(bs, dtype=torch.int32, device="cuda")
        context_lens = torch.ones(bs, dtype=torch.int32, device="cuda")
        block_tables = torch.zeros(bs, blocks, dtype=torch.int32, device="cuda")
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens,
                    block_tables=block_tables, linear_slot_ids=self.padding_slot_ids(bs))
        try:
            input_ids = torch.zeros(bs, dtype=torch.int64, device="cuda")
            positions = torch.zeros(bs, dtype=torch.int64, device="cuda")
            logits = self.model.compute_logits(self.model(input_ids, positions))
            # Same as warmup_model: the sampler runs on every rank under TP.
            self.sampler(logits, torch.ones(bs, dtype=torch.float32, device="cuda"))
        finally:
            reset_context()

    @torch.inference_mode()
    def profile_activation_peak(self, max_bs: int) -> int:
        """Measure activation peaks and return the bytes to keep free.

        Eager activations and the CUDA graph pool are budgeted separately: capture
        warms the forward up eagerly and then allocates a private pool, so the eager
        blocks cannot serve as the pool.

        QSA's decode indexer scores across the whole static block-table width and
        keeps an fp32 score buffer of shape [rows, groups]. Graphs of different
        (batch, width) shapes do not reliably share that scratch, so budget the
        sum of their measured peaks.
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

        prefill_peak = measure(self.warmup_model)
        decode_peak = measure(lambda: self.profile_decode(max_bs, 1))
        if self.enforce_eager:
            graph_pool = 0
        else:
            graph_pool = sum(
                measure(lambda b=bs, w=w: self.profile_decode(b, w))
                for bs, w in self.graph_combos())
        reserve = graph_pool + max(prefill_peak, decode_peak)
        if self.enable_log:
            logger.info(
                "Reserving %.2f GiB for activations: prefill %.2f GiB, "
                "decode %.2f GiB at bs=%d, CUDA graph pool %.2f GiB",
                reserve / 2**30, prefill_peak / 2**30,
                decode_peak / 2**30, max_bs, graph_pool / 2**30)
        return reserve

    def build_sampler(self) -> Sampler:
        """Build a sampler around the output head's vocab shard; plain at TP=1.

        ParallelLMHead returns only this rank's shard, so the sampler needs the
        shard start and the full vocab width (Gumbel noise uses global columns,
        which keeps results bit-identical to single-GPU).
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

    @staticmethod
    def _to_cuda(values, dtype):
        return torch.tensor(values, dtype=dtype, pin_memory=True).cuda(non_blocking=True)

    def prepare_sample(self, seqs: list[Sequence]) -> dict[str, torch.Tensor]:
        return {
            "temperatures": self._to_cuda([seq.temperature for seq in seqs], torch.float32),
            "top_ps": self._to_cuda([seq.top_p for seq in seqs], torch.float32),
            "top_ks": self._to_cuda([seq.top_k for seq in seqs], torch.int64),
            "min_ps": self._to_cuda([seq.min_p for seq in seqs], torch.float32),
        }

    @staticmethod
    def _penalty_active(seq: Sequence) -> bool:
        return (seq.repetition_penalty != 1.0
                or seq.presence_penalty != 0.0
                or seq.frequency_penalty != 0.0)

    @classmethod
    def _needs_full_vocab_sampling(cls, seq: Sequence) -> bool:
        # Greedy argmax is invariant to top-k/top-p/min-p.
        if seq.temperature <= 0:
            return False
        if seq.top_k > Sampler.CANDIDATE_TOPK:
            return True
        # top-p over the whole distribution needs the full vocab when top-k does
        # not bound the candidate set first.
        return seq.top_k <= 0 and seq.top_p < 1.0

    def _refresh_penalty_state(self, seqs: list[Sequence], is_prefill: bool):
        self._penalty_step += 1
        for seq in seqs:
            if not self._penalty_active(seq):
                continue
            if is_prefill:
                # Prefill carries the complete token sequence on both rank0 and
                # TP workers, so state can be rebuilt after preemption/blocks.
                state = {"seen": set(seq.token_ids), "output_counts": {},
                         "last_seen": self._penalty_step}
                prompt_len = seq.num_prompt_tokens
                for tok in seq.token_ids[prompt_len:]:
                    state["output_counts"][tok] = state["output_counts"].get(tok, 0) + 1
                self._penalty_state[seq.seq_id] = state
            elif seq.seq_id not in self._penalty_state:
                self._penalty_state[seq.seq_id] = {
                    "seen": set(), "output_counts": {},
                    "last_seen": self._penalty_step,
                }
            else:
                self._penalty_state[seq.seq_id]["last_seen"] = self._penalty_step
        self._prune_penalty_state()

    def _prune_penalty_state(self):
        limit = max(2 * self.config.max_num_seqs, 64)
        if len(self._penalty_state) <= limit:
            return
        ordered = sorted(self._penalty_state.items(),
                         key=lambda item: item[1]["last_seen"])
        for seq_id, _ in ordered[:len(ordered) - limit]:
            del self._penalty_state[seq_id]

    @torch.inference_mode()
    def _apply_penalties(self, logits: torch.Tensor, seqs: list[Sequence]):
        local_vocab = logits.shape[1]
        start = self.sampler.vocab_start
        end = start + local_vocab
        for row, seq in enumerate(seqs):
            if not self._penalty_active(seq):
                continue
            state = self._penalty_state.get(seq.seq_id)
            if state is None:
                continue
            rep = float(seq.repetition_penalty)
            if rep != 1.0 and state["seen"]:
                ids = [t - start for t in state["seen"] if start <= t < end]
                if ids:
                    idx = torch.tensor(ids, dtype=torch.long, device=logits.device)
                    vals = logits[row].index_select(0, idx).float()
                    vals = torch.where(vals > 0, vals / rep, vals * rep)
                    logits[row].index_copy_(0, idx, vals.to(logits.dtype))
            pres = float(seq.presence_penalty)
            freq = float(seq.frequency_penalty)
            if (pres != 0.0 or freq != 0.0) and state["output_counts"]:
                items = [(t, c) for t, c in state["output_counts"].items()
                         if start <= t < end]
                if items:
                    idx = torch.tensor([t - start for t, _ in items],
                                       dtype=torch.long, device=logits.device)
                    counts = torch.tensor([c for _, c in items],
                                          dtype=torch.float32, device=logits.device)
                    vals = logits[row].index_select(0, idx).float()
                    vals = vals - pres - freq * counts
                    logits[row].index_copy_(0, idx, vals.to(logits.dtype))

    def _update_penalty_state(self, seqs: list[Sequence],
                              token_ids: list[int], is_prefill: bool):
        self._penalty_step += 1
        for seq, token_id in zip(seqs, token_ids):
            if not self._penalty_active(seq):
                continue
            if is_prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_tokens:
                continue  # intermediate chunked-prefill step: token is discarded
            state = self._penalty_state.get(seq.seq_id)
            if state is None:
                continue
            state["seen"].add(token_id)
            counts = state["output_counts"]
            counts[token_id] = counts.get(token_id, 0) + 1
            state["last_seen"] = self._penalty_step
        self._prune_penalty_state()

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        mm_kwargs: dict | None = None,
        sample_tensors: dict[str, torch.Tensor] | None = None,
        force_eager: bool = False,
    ):
        if is_prefill or self.enforce_eager or force_eager or input_ids.size(0) > self.graph_bs[-1]:
            logits = self.model(input_ids, positions, **(mm_kwargs or {}))
            return self.model.compute_logits(logits)
        else:
            bs = input_ids.size(0)
            context = get_context()
            bs_key = next(x for x in self.graph_bs if x >= bs)
            # Pick the narrowest block-table bucket that still fits this batch. The
            # QSA indexer scores the whole static block-table width, so a narrower
            # bucket directly cuts the wasted groups scored per decode step.
            needed_blocks = context.block_tables.size(1)
            width = next(
                (w for w in self.graph_widths_by_bs[bs_key] if w >= needed_blocks), None)
            if width is None:
                # The pool should never allow a batch wider than its widest captured
                # graph; fall back to eager instead of overrunning the buffer.
                logits = self.model(input_ids, positions, **(mm_kwargs or {}))
                return self.model.compute_logits(logits)
            graph = self.graphs[(bs_key, width)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            block_tables = self.graph_block_tables[width]
            block_tables[:bs, :needed_blocks] = context.block_tables
            # Columns past needed_blocks may hold stale block ids from a longer
            # sequence; the indexer masks invisible groups with -inf, and filling
            # -1 here keeps that independent of the previous step.
            block_tables[:bs, needed_blocks:] = -1
            if graph_vars["linear_slot_ids"] is not None:
                # Padding rows address their reserved block per group; real rows
                # overwrite afterwards.
                graph_vars["linear_slot_ids"].copy_(self.padding_slot_row)
                graph_vars["linear_slot_ids"][:bs] = context.linear_slot_ids
            if self.graph_captures_head:
                # lm_head + sampling live in the graph: sampling tensors go to
                # persistent buffers and replay produces the tokens directly.
                if sample_tensors is not None:
                    for name, value in sample_tensors.items():
                        graph_vars[name][:bs].copy_(value)
                graph.replay()
                return None
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        penalty_active = any(self._penalty_active(seq) for seq in seqs)
        full_vocab = any(self._needs_full_vocab_sampling(seq) for seq in seqs)
        # Penalties need host-side token history and full-vocab sampling needs
        # variable-shape ops; both use eager forward + eager sampling.
        force_eager = penalty_active or full_vocab
        if penalty_active:
            self._refresh_penalty_state(seqs, is_prefill)
        try:
            mm_kwargs = self.mm_assembler.prepare(seqs) if is_prefill else {}
            # Under TP>1 the sampler runs on every rank (local candidates + all_gather).
            sample_tensors = self.prepare_sample(seqs)
            logits = self.run_model(
                input_ids, positions, is_prefill, mm_kwargs,
                sample_tensors, force_eager=force_eager)
        finally:
            self.mm_assembler.release_pins()
        if self.cache is not None:
            self.cache.record_linear_states(seqs)
        # logits is None only when the head is captured into the graph: sampling
        # already ran inside, so tokens sit in a static buffer. Otherwise every
        # rank holds its own vocab shard and samples locally.
        if logits is None and self.graph_captures_head:
            bs = input_ids.size(0)
            # Only rank 0 needs the tolist (one D2H sync); the other ranks move
            # on and stay aligned with rank 0 through the shm event.
            token_ids = (self.graph_vars["sampled_tokens"][:bs].tolist()
                         if self.rank == 0 else None)
        else:
            if penalty_active:
                self._apply_penalties(logits, seqs)
            tokens = self.sampler(
                logits,
                sample_tensors["temperatures"],
                sample_tensors["top_ps"],
                sample_tensors["top_ks"],
                sample_tensors["min_ps"],
                full_vocab=full_vocab,
            )
            if penalty_active:
                tokens_list = tokens.tolist()
                self._update_penalty_state(seqs, tokens_list, is_prefill)
                token_ids = tokens_list if self.rank == 0 else None
            else:
                token_ids = tokens.tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        text_config = config.text_config
        max_bs = self.plan_bs
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        outputs = torch.zeros(max_bs, text_config.hidden_size)
        temperatures = torch.ones(max_bs, dtype=torch.float32)
        top_ps = torch.ones(max_bs, dtype=torch.float32)
        top_ks = torch.zeros(max_bs, dtype=torch.int64)
        min_ps = torch.zeros(max_bs, dtype=torch.float32)
        sampled_tokens = torch.zeros(max_bs, dtype=torch.int64)
        # With a vocab-parallel head, sampling ends in one small [rows, TP] NCCL
        # all_gather. Capturing head + sampling keeps decode at one graph replay
        # per step and avoids eager communication mixing into the graph stream.
        self.graph_captures_head = True
        padding_slots = self.cache.linear_padding_slots
        linear_slot_ids = (None if padding_slots is None else
                           torch.tensor(padding_slots, dtype=torch.int64)
                           .unsqueeze(0).expand(max_bs, -1).contiguous())
        self.padding_slot_row = (None if padding_slots is None else
                                 torch.tensor(padding_slots, dtype=torch.int64))
        self.graph_bs = self.graph_batch_sizes()
        self.graphs = {}
        self.graph_pool = None
        # The QSA indexer scores the whole static block-table width, and CUDA graphs
        # cannot take data-dependent shapes. Capture the (batch, width) combinations
        # from graph_combos and replay the narrowest width that fits the batch, so a
        # short request on a long-context model does not score the full width.
        combos = self.graph_combos()
        block_widths = sorted({width for _, width in combos})
        self.graph_block_tables: dict[int, torch.Tensor] = {
            width: torch.zeros(max_bs, width, dtype=torch.int32)
            for width in block_widths
        }
        self.graph_widths_by_bs: dict[int, list[int]] = {bs: [] for bs in self.graph_bs}

        def forward_with_head(bs):
            logits = self.model.compute_logits(outputs[:bs])
            self.sampler(
                logits, temperatures[:bs], top_ps[:bs], top_ks[:bs], min_ps[:bs],
                out=sampled_tokens[:bs])

        # Capture the widest combinations first so the shared graph pool is sized
        # up front and narrower combinations can reuse it.
        combos.sort(key=lambda item: (item[1], item[0]), reverse=True)
        pbar = tqdm(combos, total=len(combos),
                    desc="Capturing CUDA graphs", dynamic_ncols=True,
                    disable=not self.enable_log)
        for bs, width in pbar:
            pbar.set_postfix(batch_size=bs, block_width=width)
            block_tables = self.graph_block_tables[width]
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs],
                        block_tables=block_tables[:bs],
                        linear_slot_ids=None if linear_slot_ids is None else linear_slot_ids[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            # Drop per-step caches populated during the eager warmup so the
            # captured graph allocates and recomputes them in its own pool.
            get_context().dense_row_offsets = None
            if self.graph_captures_head:
                forward_with_head(bs)    # eager first so JIT and memory land in the pool
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
                if self.graph_captures_head:
                    forward_with_head(bs)
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[(bs, width)] = graph
            self.graph_widths_by_bs[bs].append(width)
            torch.cuda.synchronize()
            reset_context()
        for widths in self.graph_widths_by_bs.values():
            widths.sort()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            linear_slot_ids=linear_slot_ids,
            outputs=outputs,
            temperatures=temperatures,
            top_ps=top_ps,
            top_ks=top_ks,
            min_ps=min_ps,
            sampled_tokens=sampled_tokens,
        )

    @staticmethod
    def cuda_graph_block_widths(max_num_blocks: int) -> list[int]:
        """Block-table widths to capture, 4x apart up to the full width.

        A bucket's width caps how many groups the QSA indexer scores per decode
        step. Four-fold steps keep the bucket count (and capture time, and graph
        pool memory) small while still cutting the full-width waste by an order
        of magnitude or more at every realistic context length.
        """
        widths = {max_num_blocks}
        # Small widths let short-context decode fit its whole budget: width 1
        # always has <= rows_per_block groups, and with G <= block_topk the QSA
        # indexer skips scoring/top-k entirely.
        for small in (1, 2):
            if small <= max_num_blocks:
                widths.add(small)
        width = 4
        while width < max_num_blocks:
            widths.add(width)
            width *= 4
        return sorted(widths)

    def graph_batch_sizes(self) -> list[int]:
        """Batch-size buckets used by the captured graphs."""
        sizes = [bs for bs in (1, 2, 4, 8) if bs <= self.plan_bs]
        sizes += list(range(16, self.plan_bs + 1, 16))
        if sizes[-1] != self.plan_bs:
            sizes.append(self.plan_bs)
        return sizes

    def max_blocks_for_bs(self, bs: int) -> int:
        """Most KV blocks one sequence can own when bs sequences share the pool."""
        groups = self.cache.layout.num_state_groups
        usable = self.plan_blocks - groups
        return max(1, usable // bs - groups)

    def graph_combos(self) -> list[tuple[int, int]]:
        """(batch, block-table width) pairs to capture.

        The width is capped by what the pool can hold at that batch size. Without
        the cap a wide bucket at a large batch would allocate a huge indexer score
        buffer (rows x groups) in the graph pool. One bucket at or above the cap is
        kept so replay still covers the largest schedulable batch.
        """
        max_num_blocks = -(-self.config.max_model_len // self.cache.block_size)
        widths = self.cuda_graph_block_widths(max_num_blocks)
        combos = []
        for bs in self.graph_batch_sizes():
            cap = self.max_blocks_for_bs(bs)
            chosen = [w for w in widths if w <= cap]
            if not chosen or chosen[-1] < cap:
                wider = next((w for w in widths if w >= cap), widths[-1])
                if wider not in chosen:
                    chosen.append(wider)
            combos.extend((bs, w) for w in chosen)
        return combos

    def allocate_kv_cache(self):
        """Build the page pool in two phases: probe the forward peak on a small
        temporary pool, then plan the real pool around the measured reserve.

        gpu_memory_utilization bounds weights + page pool + forward peak, and the
        pool size itself moves that peak (its largest term is the batch-sized
        linear-attention state), so plan optimistically, profile, then plan again.
        """
        if self.config.disable_kv_cache:
            # No KV cache mode: no page pool, no reused linear state (full recompute
            # every step). self.cache = None gates every pool-dependent path.
            self.cache = None
            self.mm_cache = None
            self.config.num_kvcache_blocks = 0
            self.config.has_linear_attention = False
            self.config.num_linear_state_groups = 0
            return
        # The mm pool must come first: the KV budget comes from mem_get_info, so a
        # live mm pool is subtracted automatically.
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

        # 1) Optimistic plan without an activation reserve; real capacity never
        #    exceeds it, so it caps the batch size and block widths used for
        #    profiling and graph capture.
        self.cache.plan()
        self.plan_bs = min(self.config.max_num_seqs, 512, self.cache.max_concurrent())
        self.plan_blocks = self.cache.num_blocks

        # 2) Temporary pool just big enough for the prefill profiling pass, since
        #    prefill slot_mapping must land inside the pool. The probe forwards also
        #    address one padding block per state group, so reserve those.
        seq_len, num_seqs = self.profile_prefill_shape()
        profile_blocks = ((seq_len * num_seqs + self.cache.block_size - 1) // self.cache.block_size
                          + self.cache.num_state_groups)
        self.cache.allocate(num_blocks=profile_blocks)

        # 3) Measure the peak, then build the real pool (allocate frees the temp one).
        reserve = self.profile_activation_peak(self.plan_bs)
        layout = self.cache.allocate(reserve=reserve)

        self.block_size = layout.block_size
        Sequence.block_size = self.block_size
        self.config.kvcache_block_size = self.block_size
        self.config.num_kvcache_blocks = layout.num_blocks
        self.config.has_linear_attention = self.cache.has_linear_attention
        self.config.num_linear_state_groups = self.cache.num_state_groups

        # 4) Clamp max_num_seqs to what the pool can hold; the Scheduler and the
        #    CUDA graphs both use this value.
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
        # Sequences that hit a prefix snapshot or just crossed a chunk boundary:
        # copy the frozen state into their own mutable blocks first.
        if self.cache is not None:
            self.cache.copy_linear_states(seqs)
        input_ids = []
        positions = []
        req_ids = []
        token_pos = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        has_mm = any(seq.is_multimodal for seq in seqs)
        for seq_idx, seq in enumerate(seqs):
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            if has_mm:
                # Mixed batches put text and multimodal sequences together: all of
                # their positions need the (3, tokens) M-RoPE layout.
                positions.append(self.position_ids(seq, start, end))
            else:
                positions.extend(range(start, end))
            req_ids.extend([seq_idx] * seqlen_q)
            token_pos.extend(range(start, end))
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
            # QSA addresses its compressed cache through the block table even
            # without prefix cache hits.
            block_tables = self.prepare_block_tables(seqs)
        cu_seqlens_q_host = tuple(cu_seqlens_q)
        cu_seqlens_k_host = tuple(cu_seqlens_k)
        has_prefix = any(
            cu_seqlens_k_host[i + 1] - cu_seqlens_k_host[i]
            > cu_seqlens_q_host[i + 1] - cu_seqlens_q_host[i]
            for i in range(len(cu_seqlens_q_host) - 1))
        chunk_pairs = []
        for i in range(len(cu_seqlens_q_host) - 1):
            length = cu_seqlens_q_host[i + 1] - cu_seqlens_q_host[i]
            chunk_pairs.extend((i, t) for t in range((length + 63) // 64))
        gdn_chunk_indices = None
        if chunk_pairs:
            gdn_chunk_indices = torch.tensor(
                chunk_pairs, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        prefill_token_pos = torch.tensor(
            token_pos, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        prefill_token_req = torch.tensor(
            req_ids, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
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
        set_context(
            True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            slot_mapping, None, block_tables, linear_slot_ids,
            cu_seqlens_q_host=cu_seqlens_q_host,
            cu_seqlens_k_host=cu_seqlens_k_host,
            has_prefix=has_prefix,
            gdn_chunk_indices=gdn_chunk_indices,
            prefill_token_pos=prefill_token_pos,
            prefill_token_req=prefill_token_req,
            prefill_token_pos_host=tuple(token_pos),
            prefill_token_req_host=tuple(req_ids))
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        # Sequences that just crossed a chunk boundary: copy the frozen snapshot
        # into the new block, then decode in place on it.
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
            # CPU-resident lookup table: host-side lookup outside the graph, result
            # written into a static buffer.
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
