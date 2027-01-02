import os
import pickle
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Event

import torch
import torch.distributed as dist
from tqdm.auto import tqdm

from kavor.config import Config
from kavor.engine.cache_pool import CachePool
from kavor.engine.expert_store import (
    adaptive_update_experts,
    log_expert_offload_stats,
    reset_expert_offload_stats,
    save_expert_profile,
    setup_expert_offload,
    wait_pending_expert_copies,
)
from kavor.engine.kv_offload import KVOffloadExecutor
from kavor.engine.mm_assembler import MMInputAssembler
from kavor.engine.mm_cache import MMCache
from kavor.engine.sequence import Sequence
from kavor.kernels.sampler import Sampler
from kavor.models import AutoModelForCausalLM
from kavor.spec_decode import SpeculativeEngine
from kavor.utils.context import get_context, reset_context, set_context
from kavor.utils.logger import logger


def graph_vars_device(graph_vars: dict[str, torch.Tensor]) -> torch.device:
    return graph_vars["sampled_tokens"].device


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
        self.expert_offload = bool(getattr(config, "expert_offload", False))
        self._expert_offload_log_interval = int(
            os.environ.get("KAVOR_EXPERT_OFFLOAD_LOG_INTERVAL", "0") or 0)
        self._expert_offload_steps = 0
        self._expert_adapt_steps = 0
        self._expert_adapt_every = int(
            getattr(config, "expert_adapt_every", 0) or 0)
        self._expert_profile_save_steps = 0
        self._expert_profile_save_every = int(
            getattr(config, "expert_profile_save_every", 0) or 0)
        self.expert_offload_mode = (
            getattr(config, "expert_offload_mode", "swap") or "swap")
        self.expert_offload_direct = (
            self.expert_offload and self.expert_offload_mode == "direct")
        if self.expert_offload_direct and not getattr(
                self.model, "supports_direct_expert_offload", False):
            raise ValueError(
                "expert_offload_mode='direct' is currently only implemented "
                "for NemoChonk MXFP4; use swap/cpu/hybrid for this model")
        if self.expert_offload:
            if not self.expert_offload_direct:
                # Dynamic per-layer host sync + expert swapping/CPU results
                # cannot be captured into the full-model CUDA graphs; those
                # modes run in eager mode.
                self.enforce_eager = True
                self.config.enforce_eager = True
                if self.enable_log:
                    logger.info(
                        "MoE expert offload enabled: CUDA graph disabled, "
                        "running eager")
            elif self.enable_log:
                logger.info(
                    "MoE expert offload enabled: direct zero-copy host expert "
                    "access (CUDA graph compatible)")
            # Allocate GPU expert slots before KV planning so the KV pool sees
            # the remaining VRAM budget (see allocate_kv_cache).
            setup_expert_offload(self.model, self.config)
        self.sampler = self.build_sampler()
        self.spec = None
        if getattr(config, "speculative_method", "none") != "none":
            if self.config.disable_kv_cache:
                raise ValueError(
                    "speculative decoding requires a paged KV cache "
                    "(the model disabled it)")
            if getattr(self.model, "mtp", None) is None:
                raise ValueError(
                    f"speculative method {config.speculative_method!r} requires "
                    "the checkpoint to ship MTP weights and the model to build "
                    "an MTP head")
            self.spec = SpeculativeEngine(self, config, self.model)
            if self.enable_log:
                logger.info(
                    "Speculative decoding enabled: method=%s, drafts=%d, "
                    "MTP depth=%d, cuda_graph=%s",
                    config.speculative_method,
                    self.spec.max_spec_tokens,
                    getattr(self.model, "mtp_depth", 0),
                    "off" if self.enforce_eager else "on")
            self.spec_verify_graphs = None
            self.spec_mtp_refresh_graphs = None
            self.spec_mtp_decode_graphs = None
            self.spec_repair_graphs = None
            self.spec_mtp_logits_graphs = None
            self.spec_mtp_shortlist_graph = None
            self.spec_graph_pool = None
        spec_limit = int(
            getattr(config, "speculative_max_batch_size", 0) or 0)
        self.spec_fallback = (
            self.spec is not None and self.spec.enabled
            and spec_limit > 0
            and int(getattr(config, "max_num_seqs", 0)) > spec_limit)
        # Penalty state is tracked per sequence id on every rank when a request
        # asks for repetition/presence/frequency penalties. Those requests use
        # the eager path (penalties need host-side token history).
        self._penalty_state: dict[int, dict] = {}
        self._penalty_step = 0
        # Decode fast-path caches: sampling parameter tensors and the static
        # CUDA-graph metadata buffers.  Signatures avoid re-uploading unchanged
        # block tables / state slots every step.
        self._sample_param_cache: dict[tuple, dict[str, torch.Tensor]] = {}
        self._last_sample_key = None
        self._decode_host: dict[str, torch.Tensor] | None = None
        self._decode_host_bs = 0
        self._graph_bt_sig = None
        self._graph_linear_sig = None
        self._graph_sample_sig = None
        self._spec_bt_sig: dict[str, tuple | None] = {
            "verify": None, "refresh": None, "decode": None}
        self.mm_cache = None
        self.kv_offload = None
        # Models with a CPU-resident lookup table (Qwen4 PLE) do their decode lookup
        # outside the graph: the model exposes prepare_ple_step(input_ids_host, bs).
        self.prepare_ple_step = getattr(self.model, "prepare_ple_step", None)
        self.prepare_ple_verify = getattr(self.model, "prepare_ple_verify", None)
        if self.prepare_ple_step is not None:
            if self.config.disable_kv_cache:
                # No page pool means no linear state slots to address.
                self.prepare_ple_step = None
                self.prepare_ple_verify = None
            else:
                ple_rows = max(1, self.config.max_num_seqs)
                if self.spec is not None:
                    # verify 步一次要算 bs * (K+1) 行的 PLE embedding
                    ple_rows *= (self.spec.max_spec_tokens + 1)
                self.model.setup_graph_ple(ple_rows)
        self.allocate_kv_cache()
        self.mm_assembler = MMInputAssembler(
            self.model, config, self.mm_cache, self.rank, self.world_size, self.enable_log)
        if not self.enforce_eager:
            if self.spec is not None:
                self.capture_spec_cudagraph()
                if self.spec_fallback:
                    # Ordinary decode graphs used once a concurrent batch
                    # exceeds speculative_max_batch_size.
                    self.capture_cudagraph()
            else:
                self.capture_cudagraph()
        elif (self.spec is not None and self.expert_offload
              and not self.expert_offload_direct):
            # Dynamic host sync/swaps keep the target forward eager, but the
            # MTP draft head has GPU-resident weights and can still run from
            # captured graphs (P3 partial graph support for eager offload).
            self.capture_spec_cudagraph(mtp_only=True)
        if self.expert_offload:
            # Eager forwards during profiling and graph warmup use synthetic
            # tokens. Start serving with routing counters from real requests.
            reset_expert_offload_stats(self.model)
            self._expert_adapt_steps = 0
            self._expert_profile_save_steps = 0
        # Clearing (None), rather than switching to "cpu", removes PyTorch's
        # DeviceContext torch_function wrapper; keeping a cpu DeviceContext
        # adds ~2us to every torch API call (50ms+ on a prefill step).
        torch.set_default_device(None)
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
        if not self.enforce_eager and hasattr(self, "graphs"):
            del self.graphs, self.graph_pool
            del self.graph_block_tables, self.graph_widths_by_bs
        if self.spec is not None:
            self.spec_verify_graphs = None
            self.spec_mtp_refresh_graphs = None
            self.spec_mtp_decode_graphs = None
            self.spec_repair_graphs = None
            self.spec_mtp_logits_graphs = None
            self.spec_mtp_shortlist_graph = None
            self.spec_graph_pool = None
        if self.enable_log and getattr(self, "expert_offload", False):
            # Heat/host staging tensors were created inside inference_mode
            # during serving; exit() itself runs outside it.
            with torch.inference_mode():
                log_expert_offload_stats(self.model)
                save_path = getattr(self.config, "expert_profile_save", None)
                if save_path:
                    try:
                        if save_expert_profile(self.model, save_path):
                            logger.info("Saved expert profile to %s", save_path)
                    except Exception as exc:  # pragma: no cover - best effort
                        logger.warning(
                            "Failed to save expert profile to %s: %s",
                            save_path, exc)
        if self.kv_offload is not None:
            if self.enable_log:
                logger.info("KV cache offload executor: %s", self.kv_offload.summary())
            self.kv_offload.close()
            self.kv_offload = None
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
        combo_peaks = {}
        if self.enforce_eager:
            graph_pool = 0
        else:
            for bs, w in self.graph_combos():
                combo_peaks[(bs, w)] = measure(
                    lambda b=bs, w=w: self.profile_decode(b, w))
            graph_pool = sum(combo_peaks.values())
        spec_extra = 0
        if self.spec is not None and not self.enforce_eager:
            # Only spec graphs are captured when speculative decoding is on
            # (capture_cudagraph is not called) unless the batch-size fallback
            # also needs the ordinary decode graphs. When MTP is limited to
            # small batches, only those small-batch spec graphs are captured.
            cap = self._spec_capture_bs_cap()
            spec_batches = {bs for bs in self.graph_batch_sizes() if bs <= cap}
            spec_pool = sum(p for (b, _), p in combo_peaks.items() if b in spec_batches)
            spec_extra = spec_pool * (
                1 if self.spec.max_spec_tokens <= 3 else 2)
            if getattr(self, "spec_fallback", False):
                reserve = graph_pool + spec_extra + max(prefill_peak, decode_peak)
            else:
                reserve = spec_extra + max(prefill_peak, decode_peak)
        else:
            reserve = graph_pool + max(prefill_peak, decode_peak)
        if self.enable_log:
            logger.info(
                "Reserving %.2f GiB for activations: prefill %.2f GiB, "
                "decode %.2f GiB at bs=%d, ordinary graph pool %.2f GiB, "
                "speculative graph %.2f GiB",
                reserve / 2**30, prefill_peak / 2**30,
                decode_peak / 2**30, max_bs, graph_pool / 2**30,
                spec_extra / 2**30)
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
        key = tuple(
            (float(seq.temperature), float(seq.top_p),
             int(seq.top_k), float(seq.min_p))
            for seq in seqs)
        self._last_sample_key = key
        cached = self._sample_param_cache.get(key)
        if cached is not None:
            return cached
        tensors = {
            "temperatures": self._to_cuda([seq.temperature for seq in seqs], torch.float32),
            "top_ps": self._to_cuda([seq.top_p for seq in seqs], torch.float32),
            "top_ks": self._to_cuda([seq.top_k for seq in seqs], torch.int64),
            "min_ps": self._to_cuda([seq.min_p for seq in seqs], torch.float32),
        }
        if len(self._sample_param_cache) >= 64:
            self._sample_param_cache.clear()
        self._sample_param_cache[key] = tensors
        return tensors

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

    def _ensure_decode_host(self):
        if self._decode_host is not None:
            return
        max_bs = max(1, int(self.plan_bs))
        self._decode_host = {
            "input_ids": torch.zeros(max_bs, dtype=torch.int64, pin_memory=True),
            "positions": torch.zeros(max_bs, dtype=torch.int64, pin_memory=True),
            "slot_mapping": torch.full(
                (max_bs,), -1, dtype=torch.int32, pin_memory=True),
            "context_lens": torch.zeros(max_bs, dtype=torch.int32, pin_memory=True),
        }
        self._decode_host_bs = 0

    def _copy_decode_inputs(self, input_ids_host, positions, slot_mapping,
                            context_lens, bs):
        """Write per-step decode metadata into static graph buffers.

        Uses persistent pinned staging buffers and copies all ``max_bs`` rows
        so padding rows stay at safe values without an extra fill/zero kernel.
        """
        self._ensure_decode_host()
        host = self._decode_host
        prev_bs = self._decode_host_bs
        if bs < prev_bs:
            host["input_ids"][bs:prev_bs].zero_()
            host["positions"][bs:prev_bs].zero_()
            host["slot_mapping"][bs:prev_bs].fill_(-1)
            host["context_lens"][bs:prev_bs].zero_()
        self._decode_host_bs = bs
        host["input_ids"][:bs].copy_(
            torch.tensor(input_ids_host, dtype=torch.int64))
        host["positions"][:bs].copy_(
            torch.tensor(positions, dtype=torch.int64))
        host["slot_mapping"][:bs].copy_(
            torch.tensor(slot_mapping, dtype=torch.int32))
        host["context_lens"][:bs].copy_(
            torch.tensor(context_lens, dtype=torch.int32))
        gv = self.graph_vars
        gv["input_ids"].copy_(host["input_ids"], non_blocking=True)
        gv["positions"].copy_(host["positions"], non_blocking=True)
        gv["slot_mapping"].copy_(host["slot_mapping"], non_blocking=True)
        gv["context_lens"].copy_(host["context_lens"], non_blocking=True)

    def _try_graph_decode(self, seqs: list[Sequence]):
        """Fast ordinary decode: fill captured graph buffers directly.

        Returns ``(handled, token_ids)``.  Avoids ``prepare_decode``'s
        per-step GPU tensor allocations and the second copy into graph_vars,
        and skips re-uploading block tables / state slots when unchanged.
        """
        if (self.enforce_eager or not self.graph_captures_head
                or not seqs or not hasattr(self, "graphs")):
            return False, None
        bs = len(seqs)
        needed_blocks = max(len(seq.block_table) for seq in seqs)
        if needed_blocks <= 0:
            return False, None
        key = self._decode_graph_key(bs, needed_blocks)
        if key is None:
            return False, None
        width = key[1]
        graph = self.graphs[key]

        if self.cache is not None:
            self.cache.copy_linear_states(seqs)
            self.cache.check_linear_states(seqs)
        if self.expert_offload:
            wait_pending_expert_copies(self.model)
        input_ids_host = [seq.last_token for seq in seqs]
        positions = [
            len(seq) - 1 + (
                seq.mm_inputs.rope_delta if seq.mm_inputs is not None else 0)
            for seq in seqs
        ]
        context_lens = [len(seq) for seq in seqs]
        slot_mapping = [
            seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            for seq in seqs
        ]
        self._copy_decode_inputs(
            input_ids_host, positions, slot_mapping, context_lens, bs)

        # Block table rows only change on new KV blocks or batch membership.
        seq_bt_sig = tuple(
            (seq.seq_id, len(seq.block_table),
             seq.block_table[-1] if seq.block_table else -1)
            for seq in seqs)
        bt_sig = (width, seq_bt_sig)
        if bt_sig != self._graph_bt_sig:
            bt_cpu = [
                seq.block_table + [-1] * (width - len(seq.block_table))
                for seq in seqs
            ]
            block_tables = self.graph_block_tables[width]
            block_tables[:bs].copy_(
                torch.tensor(bt_cpu, dtype=torch.int32, pin_memory=True).to(
                    graph_vars_device(self.graph_vars), non_blocking=True))
            self._graph_bt_sig = bt_sig

        gv = self.graph_vars
        if gv["linear_slot_ids"] is not None:
            lin_sig = tuple(
                tuple(seq.state_block_ids) if seq.state_block_ids else ()
                for seq in seqs)
            if lin_sig != self._graph_linear_sig:
                if self.padding_slot_row is not None:
                    gv["linear_slot_ids"].copy_(self.padding_slot_row)
                rows = [list(seq.state_block_ids) for seq in seqs]
                gv["linear_slot_ids"][:bs].copy_(
                    torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(
                        graph_vars_device(gv), non_blocking=True))
                self._graph_linear_sig = lin_sig

        sample_tensors = self.prepare_sample(seqs)
        sample_sig = (self._last_sample_key, bs)
        if sample_sig != self._graph_sample_sig:
            for name, value in sample_tensors.items():
                gv[name][:bs].copy_(value)
            self._graph_sample_sig = sample_sig
        if self.prepare_ple_step is not None:
            self.prepare_ple_step(input_ids_host, bs)
        graph.replay()
        if self.cache is not None:
            self.cache.record_linear_states(seqs)
        token_ids = (
            self.graph_vars["sampled_tokens"][:bs].tolist()
            if self.rank == 0 else None)
        return True, token_ids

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
        if self.expert_offload:
            wait_pending_expert_copies(self.model)
        if is_prefill or self.enforce_eager or force_eager or input_ids.size(0) > self.graph_bs[-1]:
            logits = self.model(input_ids, positions, **(mm_kwargs or {}))
            return self.model.compute_logits(logits)
        else:
            bs = input_ids.size(0)
            context = get_context()
            needed_blocks = context.block_tables.size(1)
            key = self._decode_graph_key(bs, needed_blocks)
            if key is None:
                # The pool should never allow a batch wider than its widest captured
                # graph; fall back to eager instead of overrunning the buffer.
                logits = self.model(input_ids, positions, **(mm_kwargs or {}))
                return self.model.compute_logits(logits)
            width = key[1]
            graph = self.graphs[key]
            # This legacy path writes the same static graph buffers; make the
            # fast-path signatures re-upload on their next use.
            self._graph_bt_sig = None
            self._graph_linear_sig = None
            self._graph_sample_sig = None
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

    def _finish_run(self, seqs, is_prefill, token_ids):
        if (self.expert_offload and self.enable_log
                and self._expert_offload_log_interval > 0):
            self._expert_offload_steps += 1
            if self._expert_offload_steps % self._expert_offload_log_interval == 0:
                log_expert_offload_stats(
                    self.model,
                    prefix=f"MoE expert offload step {self._expert_offload_steps}",
                )
        reset_context()
        self._maybe_adaptive_experts(prefill=is_prefill)
        return token_ids

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool,
            kv_offload_ops=(), decode_graph_batch_target: int = 0) -> list[int]:
        self._decode_graph_batch_target = decode_graph_batch_target
        if kv_offload_ops:
            if self.kv_offload is None:
                raise RuntimeError(
                    "received KV cache offload ops but offload is not configured")
            self.kv_offload.execute(kv_offload_ops)
        if is_prefill:
            # Any prefill can allocate/replace block tables or linear state
            # blocks, so invalidate cached decode buffer signatures.
            self._graph_bt_sig = None
            self._graph_linear_sig = None
            self._spec_bt_sig = {"verify": None, "refresh": None, "decode": None}
        if self.spec is not None and self.spec.enabled:
            if is_prefill:
                # Keep the MTP prefill pass even when the decode batch is
                # disabled: it populates the draft KV cache so prompt blocks
                # stay valid for prefix-cache reuse by later requests.
                return self._spec_run_prefill(seqs)
            if not any(seq.spec_disabled for seq in seqs):
                return self._spec_run_decode(seqs)
            # Concurrent fallback: decode on the ordinary CUDA graph path.
            # Scheduler has already stopped hashing these blocks into the
            # prefix cache because the MTP layer cache is not updated here.
        penalty_active = any(self._penalty_active(seq) for seq in seqs)
        full_vocab = any(self._needs_full_vocab_sampling(seq) for seq in seqs)
        # Penalties need host-side token history and full-vocab sampling needs
        # variable-shape ops; both use eager forward + eager sampling.
        force_eager = penalty_active or full_vocab
        if not is_prefill and not force_eager:
            handled, token_ids = self._try_graph_decode(seqs)
            if handled:
                return self._finish_run(seqs, is_prefill, token_ids)
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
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
        return self._finish_run(seqs, is_prefill, token_ids)

    def _maybe_adaptive_experts(self, prefill: bool = False):
        if not self.expert_offload:
            return
        if self.enable_log:
            save_path = getattr(self.config, "expert_profile_save", None)
            if (save_path and self._expert_profile_save_every > 0):
                self._expert_profile_save_steps += 1
                if (self._expert_profile_save_steps
                        % self._expert_profile_save_every == 0):
                    try:
                        if save_expert_profile(self.model, save_path):
                            logger.debug(
                                "Periodically saved expert profile to %s",
                                save_path)
                    except Exception as exc:  # pragma: no cover
                        logger.warning(
                            "Failed to save expert profile to %s: %s",
                            save_path, exc)
        if self._expert_adapt_every <= 0 and not prefill:
            return
        self._expert_adapt_steps += 1
        due = prefill or (
            self._expert_adapt_every > 0
            and self._expert_adapt_steps % self._expert_adapt_every == 0)
        if not due:
            return
        applied = adaptive_update_experts(self.model)
        if applied and self.enable_log:
            logger.debug(
                "MoE adaptive round applied %d expert swaps (step %d%s)",
                applied, self._expert_adapt_steps,
                ", after prefill" if prefill else "")

    def _spec_capture_bs_cap(self) -> int:
        """Largest batch bucket that can still reach the speculative path."""
        limit = int(
            getattr(self.config, "speculative_max_batch_size", 0) or 0)
        if limit <= 0:
            return self.plan_bs
        for bs in self.graph_batch_sizes():
            if bs >= limit:
                return min(self.plan_bs, bs)
        return self.plan_bs

    @torch.inference_mode()
    def capture_spec_cudagraph(self, mtp_only: bool = False):
        """Capture verify + draft CUDA graphs for fixed-width speculative steps."""
        W = self.spec.max_spec_tokens + 1
        self.spec_verify_W = W
        max_bs = self._spec_capture_bs_cap()
        rows_max = max_bs * W
        text_config = self.config.text_config
        H = getattr(self.model, "spec_hidden_size", text_config.hidden_size)
        G = self.cache.num_state_groups if self.cache is not None else 0
        dev = torch.device("cuda", self.rank)
        dtype = text_config.dtype

        # Verify graph metadata buffers.
        self.spec_verify_input_ids = torch.zeros(rows_max, dtype=torch.int64, device=dev)
        self.spec_verify_positions = torch.zeros(rows_max, dtype=torch.int64, device=dev)
        self.spec_verify_slots = torch.zeros(rows_max, dtype=torch.int32, device=dev)
        self.spec_verify_context_lens = torch.ones(rows_max, dtype=torch.int32, device=dev)
        self.spec_verify_hidden = torch.zeros(rows_max, H, dtype=dtype, device=dev)
        self.spec_verify_cu_q = torch.tensor(
            [i * W for i in range(max_bs + 1)], dtype=torch.int32, device=dev)
        self.spec_verify_cu_k = torch.tensor(
            [i * (W + 1) for i in range(max_bs + 1)], dtype=torch.int32, device=dev)
        if self.cache is not None and self.cache.linear_padding_slots is not None:
            self.spec_padding_slot_row = torch.tensor(
                self.cache.linear_padding_slots, dtype=torch.int64, device=dev)
            self.spec_verify_linear_slots = (
                self.spec_padding_slot_row.unsqueeze(0)
                .expand(max_bs, -1).clone())
            self.spec_refresh_linear_slots = (
                self.spec_padding_slot_row.unsqueeze(0)
                .expand(max_bs, -1).clone())
            self.spec_decode_linear_slots = (
                self.spec_padding_slot_row.unsqueeze(0)
                .expand(max_bs, -1).clone())
        else:
            self.spec_padding_slot_row = None
            self.spec_verify_linear_slots = torch.zeros(
                max_bs, G, dtype=torch.int64, device=dev)
            self.spec_refresh_linear_slots = None
            self.spec_decode_linear_slots = None

        # MTP context-refresh buffers (bs * W rows) and recursive decode buffers.
        self.spec_refresh_hidden_in = torch.zeros(rows_max, H, dtype=dtype, device=dev)
        self.spec_refresh_input_ids = torch.zeros(rows_max, dtype=torch.int64, device=dev)
        self.spec_refresh_slots = torch.zeros(rows_max, dtype=torch.int32, device=dev)
        self.spec_refresh_context_lens = torch.ones(rows_max, dtype=torch.int32, device=dev)
        self.spec_refresh_hidden_out = torch.zeros(rows_max, H, dtype=dtype, device=dev)
        self.spec_decode_hidden_in = torch.zeros(max_bs, H, dtype=dtype, device=dev)
        self.spec_decode_input_ids = torch.zeros(max_bs, dtype=torch.int64, device=dev)
        self.spec_decode_slots = torch.zeros(max_bs, dtype=torch.int32, device=dev)
        self.spec_decode_context_lens = torch.ones(max_bs, dtype=torch.int32, device=dev)
        self.spec_decode_hidden_out = torch.zeros(max_bs, H, dtype=dtype, device=dev)

        combos = [(bs, width) for bs, width in self.graph_combos(include_exact=False)
                  if bs <= max_bs]
        spec_batch_sizes = sorted({bs for bs, _ in combos})
        widths = sorted({width for _, width in combos})
        self.spec_verify_bt = {
            width: torch.zeros(rows_max, width, dtype=torch.int32, device=dev)
            for width in widths}
        self.spec_refresh_bt = {
            width: torch.zeros(rows_max, width, dtype=torch.int32, device=dev)
            for width in widths}
        self.spec_decode_bt = {
            width: torch.zeros(max_bs, width, dtype=torch.int32, device=dev)
            for width in widths}
        self.spec_verify_graphs = {}
        self.spec_mtp_refresh_graphs = {}
        self.spec_mtp_decode_graphs = {}
        self.spec_verify_gdn_chunks = {}
        self.spec_graph_widths_by_bs = {
            bs: [] for bs in spec_batch_sizes}
        self.spec_graph_bs = spec_batch_sizes
        self.spec_graph_pool = None

        combos.sort(key=lambda item: (item[1], item[0]), reverse=True)
        pbar = tqdm(combos, total=len(combos), desc="Capturing spec CUDA graphs",
                    dynamic_ncols=True, disable=not self.enable_log)

        def verify_context(bs, width):
            rows = bs * W
            cu_q_host = tuple(i * W for i in range(bs + 1))
            cu_k_host = tuple(i * (W + 1) for i in range(bs + 1))
            chunk = self.spec_verify_gdn_chunks.get(bs)
            if chunk is None:
                pairs = [(i, c) for i in range(bs)
                         for c in range((W + 63) // 64)]
                chunk = torch.tensor(pairs, dtype=torch.int64, device=dev)
                self.spec_verify_gdn_chunks[bs] = chunk
            set_context(
                False, self.spec_verify_cu_q[:bs + 1], self.spec_verify_cu_k[:bs + 1],
                W, W, self.spec_verify_slots[:rows],
                self.spec_verify_context_lens[:rows],
                self.spec_verify_bt[width][:rows],
                self.spec_verify_linear_slots[:bs],
                cu_seqlens_q_host=cu_q_host,
                cu_seqlens_k_host=cu_k_host,
                has_prefix=True,
                gdn_chunk_indices=chunk,
                prefill_token_pos=None, prefill_token_req=None,
                prefill_token_pos_host=None, prefill_token_req_host=None,
                defer_linear_state=True, gdp_input_capture=None,
                verify_tokens=True,
                gdp_capture_store=self.spec.capture_store,
                logits_all=True,
                decode_group_size=W)

        def refresh_context(bs, width, w_sel=W):
            rows = bs * w_sel
            set_context(
                False,
                slot_mapping=self.spec_refresh_slots[:rows],
                context_lens=self.spec_refresh_context_lens[:rows],
                block_tables=self.spec_refresh_bt[width][:rows],
                linear_slot_ids=(None if self.spec_refresh_linear_slots is None
                                 else self.spec_refresh_linear_slots[:bs]),
                decode_group_size=w_sel)

        def decode_context(bs, width):
            set_context(
                False,
                slot_mapping=self.spec_decode_slots[:bs],
                context_lens=self.spec_decode_context_lens[:bs],
                block_tables=self.spec_decode_bt[width][:bs],
                linear_slot_ids=(None if self.spec_decode_linear_slots is None
                                 else self.spec_decode_linear_slots[:bs]))

        for bs, width in pbar:
            rows = bs * W
            # Verify graph only when the GDP recurrent small-W kernel applies.
            capture_verify = (not mtp_only) and rows <= 64
            if capture_verify:
                verify_context(bs, width)
                _ = self.model(self.spec_verify_input_ids[:rows],
                               self.spec_verify_positions[:rows])
                torch.cuda.synchronize()
                reset_context()
                verify_context(bs, width)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, self.spec_graph_pool):
                    self.spec_verify_hidden[:rows].copy_(
                        self.model(self.spec_verify_input_ids[:rows],
                                   self.spec_verify_positions[:rows]))
                if self.spec_graph_pool is None:
                    self.spec_graph_pool = graph.pool()
                self.spec_verify_graphs[(bs, width)] = graph
                torch.cuda.synchronize()
                reset_context()

            # MTP context-refresh graphs for every accepted-prefix width
            # 1..W: running only the accepted rows (no padded rows routed
            # through the draft MoE) saves ~1-2x draft-block work on steps
            # where fewer draft tokens were accepted.
            for w_sel in range(1, W + 1):
                rows_sel = bs * w_sel
                refresh_context(bs, width, w_sel)
                _ = self.spec.adapter.mtp_forward(
                    self.spec_refresh_hidden_in[:rows_sel],
                    self.spec_refresh_input_ids[:rows_sel], 0)
                torch.cuda.synchronize()
                reset_context()
                refresh_context(bs, width, w_sel)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, self.spec_graph_pool):
                    self.spec_refresh_hidden_out[:rows_sel].copy_(
                        self.spec.adapter.mtp_forward(
                            self.spec_refresh_hidden_in[:rows_sel],
                            self.spec_refresh_input_ids[:rows_sel], 0))
                if self.spec_graph_pool is None:
                    self.spec_graph_pool = graph.pool()
                self.spec_mtp_refresh_graphs[(bs, width, w_sel)] = graph
                torch.cuda.synchronize()
                reset_context()

            # Recursive MTP single-token draft graph (bs rows).
            decode_context(bs, width)
            _ = self.spec.adapter.mtp_forward(
                self.spec_decode_hidden_in[:bs],
                self.spec_decode_input_ids[:bs], 0)
            torch.cuda.synchronize()
            reset_context()
            decode_context(bs, width)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, self.spec_graph_pool):
                self.spec_decode_hidden_out[:bs].copy_(
                    self.spec.adapter.mtp_forward(
                        self.spec_decode_hidden_in[:bs],
                        self.spec_decode_input_ids[:bs], 0))
            if self.spec_graph_pool is None:
                self.spec_graph_pool = graph.pool()
            self.spec_mtp_decode_graphs[(bs, width)] = graph
            torch.cuda.synchronize()
            reset_context()
            self.spec_graph_widths_by_bs[bs].append(width)
        for vals in self.spec_graph_widths_by_bs.values():
            vals.sort()
        # MTP logits graphs (collapse + shared lm_head): proposal calls this
        # twice per step outside any long graph, so Python/Triton launch gaps
        # would otherwise sit on the critical path.
        self.spec_mtp_logits_graphs = {}
        self.spec_logits_hidden = None
        self.spec_logits_out = None
        self.spec_mtp_shortlist_graph = None
        logits_fn = getattr(self.spec.adapter, "mtp_logits", None)
        if logits_fn is not None:
            self.spec_logits_hidden = torch.zeros(
                max_bs, H, dtype=dtype, device=dev)
            probe = logits_fn(self.spec_logits_hidden[:1])
            self.spec_logits_out = torch.empty(
                (max_bs, probe.shape[-1]), dtype=probe.dtype, device=dev)
            del probe
            torch.cuda.synchronize()
            reset_context()
            for bs_log in spec_batch_sizes:
                h_in = self.spec_logits_hidden[:bs_log]
                _ = logits_fn(h_in)
                torch.cuda.synchronize()
                reset_context()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, self.spec_graph_pool):
                    self.spec_logits_out[:bs_log].copy_(logits_fn(h_in))
                if self.spec_graph_pool is None:
                    self.spec_graph_pool = graph.pool()
                self.spec_mtp_logits_graphs[bs_log] = graph
                torch.cuda.synchronize()
                reset_context()
            if getattr(self.model, "mtp_draft_token_ids", None) is not None:
                hidden = self.spec_logits_hidden[:1]
                shortlist_logits = self.model.mtp_compute_shortlist_logits
                self.spec_shortlist_logits = shortlist_logits(hidden)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, self.spec_graph_pool):
                    shortlist_logits(hidden, out=self.spec_shortlist_logits)
                self.spec_mtp_shortlist_graph = graph
                torch.cuda.synchronize()
        # Repair graphs (independent of block-table width): state kernels read
        # the captured projection buffers and per-batch acceptance metadata.
        self.spec_repair_graphs = {}
        if (self.spec.capture_store is not None
                and getattr(self.model, "capture_repair_graphs", True)):
            self.spec_repair_counts = torch.zeros(max_bs, dtype=torch.int32, device=dev)
            if self.spec_padding_slot_row is not None:
                self.spec_repair_slots = (
                    self.spec_padding_slot_row.unsqueeze(0)
                    .expand(max_bs, -1).clone())
            else:
                self.spec_repair_slots = torch.zeros(
                    max_bs, G, dtype=torch.int64, device=dev)
            for bs_rep in sorted({bs for bs, _ in combos}):
                self.spec_repair_counts.zero_()
                if self.spec_padding_slot_row is not None:
                    self.spec_repair_slots[:bs_rep].copy_(
                        self.spec_padding_slot_row)
                self.spec.adapter.repair_verify_state(
                    self.spec.capture_store,
                    self.spec_repair_counts[:bs_rep],
                    self.spec_repair_slots[:bs_rep], W)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, self.spec_graph_pool):
                    self.spec.adapter.repair_verify_state(
                        self.spec.capture_store,
                        self.spec_repair_counts[:bs_rep],
                        self.spec_repair_slots[:bs_rep], W)
                if self.spec_graph_pool is None:
                    self.spec_graph_pool = graph.pool()
                self.spec_repair_graphs[bs_rep] = graph
                torch.cuda.synchronize()
            # Warm the W=1 specialization (Triton specializes integer arg 1).
            self.spec_repair_counts.zero_()
            self.spec.adapter.repair_verify_state(
                self.spec.capture_store, self.spec_repair_counts[:1],
                self.spec_repair_slots[:1], 1)
            torch.cuda.synchronize()
        if self.enable_log:
            logger.info(
                "Captured %d verify, %d MTP refresh, %d MTP decode, "
                "%d repair CUDA graphs%s",
                len(self.spec_verify_graphs),
                len(self.spec_mtp_refresh_graphs),
                len(self.spec_mtp_decode_graphs),
                len(self.spec_repair_graphs),
                " (MTP-only; target eager)" if mtp_only else "")

    def _select_spec_graph(self, graphs, bs, needed_blocks, sequence_width=None):
        if not graphs:
            return None
        bs_key = next((x for x in self.spec_graph_bs if x >= bs), None)
        if bs_key is None:
            return None
        widths = self.spec_graph_widths_by_bs.get(bs_key, [])
        width = next((w for w in widths if w >= needed_blocks), None)
        if width is None:
            return None
        if sequence_width is None:
            graph = graphs.get((bs_key, width))
            if graph is None and (bs_key, width, 1) in graphs:
                graph = graphs.get((bs_key, width, 1))
            if graph is None and (bs_key, width, self.spec_verify_W) in graphs:
                graph = graphs.get((bs_key, width, self.spec_verify_W))
        else:
            graph = graphs.get((bs_key, width, sequence_width))
        if graph is None:
            return None
        return graph, bs_key, width

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        text_config = config.text_config
        max_bs = self.plan_bs
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        # With MTP enabled, Qwen4's forward returns the pre-mixer multi-stream
        # hidden (hc_count * hidden_size) and compute_logits collapses it, so
        # size the buffer from spec_hidden_size instead of text hidden_size.
        output_hidden_size = getattr(
            self.model, "spec_hidden_size", text_config.hidden_size)
        outputs = torch.zeros(max_bs, output_hidden_size)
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
        self.graphs = {}
        self.graph_pool = None
        # The QSA indexer scores the whole static block-table width, and CUDA graphs
        # cannot take data-dependent shapes. Capture the (batch, width) combinations
        # from graph_combos and replay the narrowest width that fits the batch, so a
        # short request on a long-context model does not score the full width.
        combos = self.graph_combos()
        self.graph_bs = sorted({bs for bs, _ in combos})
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

        self._graph_sample_sig = None
        self._graph_bt_sig = None
        self._graph_linear_sig = None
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

    @staticmethod
    def fine_cuda_graph_block_widths(max_num_blocks: int) -> list[int]:
        """Finer block-table widths for small batches (bs<=4): cut indexer waste.

        The DSA decode indexer scores ``width * block_size`` keys per row, so
        4x-wide buckets waste up to 4x work at long contexts (e.g. 65 blocks
        falling into width 256).  Small batches only add a handful of small
        graphs, so use 2x-spaced buckets there; larger batches keep the coarse
        schedule to bound graph-pool memory.
        """
        widths = {max_num_blocks}
        for small in (1, 2):
            if small <= max_num_blocks:
                widths.add(small)
        width = 4
        while width < max_num_blocks:
            widths.add(width)
            width *= 2
        return sorted(widths)

    def graph_batch_sizes(self) -> list[int]:
        """Batch-size buckets used by the captured graphs."""
        sizes = [bs for bs in (1, 2, 4, 8) if bs <= self.plan_bs]
        sizes += list(range(16, self.plan_bs + 1, 16))
        if sizes[-1] != self.plan_bs:
            sizes.append(self.plan_bs)
        return sizes

    def _decode_graph_key(self, bs: int, needed_blocks: int) -> tuple[int, int] | None:
        """Select a graph bucket that covers the batch and its contexts."""
        if getattr(self, "expert_offload_direct", False):
            # Keep the shape for a cohort while its decode batch fills and
            # drains. A wider context may still need a smaller batch bucket.
            target = getattr(self, "_decode_graph_batch_target", 0)
            target = min(max(bs, target), 16, self.graph_bs[-1])
            stable_bs = next(b for b in self.graph_bs if b >= target)
            if bs <= stable_bs:
                for width in self.graph_widths_by_bs[stable_bs]:
                    if width >= needed_blocks:
                        return stable_bs, width
        for captured_bs in self.graph_bs:
            if captured_bs < bs:
                continue
            for width in self.graph_widths_by_bs[captured_bs]:
                if width >= needed_blocks:
                    return captured_bs, width
        return None

    def max_blocks_for_bs(self, bs: int) -> int:
        """Most KV blocks one sequence can own when bs sequences share the pool."""
        groups = self.cache.layout.num_state_groups
        usable = self.plan_blocks - groups
        return max(1, usable // bs - groups)

    def graph_combos(self, *, include_exact: bool = True) -> list[tuple[int, int]]:
        """(batch, block-table width) pairs to capture.

        The width is capped by what the pool can hold at that batch size. Without
        the cap a wide bucket at a large batch would allocate a huge indexer score
        buffer (rows x groups) in the graph pool. One bucket at or above the cap is
        kept so replay still covers the largest schedulable batch.
        """
        max_num_blocks = -(-self.config.max_model_len // self.cache.block_size)
        coarse = self.cuda_graph_block_widths(max_num_blocks)
        fine = self.fine_cuda_graph_block_widths(max_num_blocks)
        combos = []
        batches = self.graph_batch_sizes()
        for bs in batches:
            widths = fine if bs <= 4 else coarse
            cap = self.max_blocks_for_bs(bs)
            chosen = [w for w in widths if w <= cap]
            if not chosen or chosen[-1] < cap:
                wider = next((w for w in widths if w >= cap), widths[-1])
                if wider not in chosen:
                    chosen.append(wider)
            combos.extend((bs, w) for w in chosen)
        if include_exact and not getattr(self, "expert_offload_direct", False):
            # Avoid routing padding rows while requests join and leave common
            # small batches. Long contexts use the existing batch buckets.
            dense_max = min(self.plan_bs, getattr(self.model, "dense_decode_graph_max_bs", 0))
            for bs in range(1, dense_max + 1):
                if bs not in batches:
                    cap = min(max_num_blocks, self.max_blocks_for_bs(bs))
                    combos.extend((bs, w) for w in sorted({min(cap, w) for w in (2, 4, 16)}))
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
            self.config.kv_offload_unit_bytes = 0
            self.config.kv_offload_cpu_units = 0
            self.config.kv_offload_disk_units = 0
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
                if self.config.language_model_only:
                    reason = "language_model_only is enabled (vision tower not loaded)"
                elif self.config.vision_config is None:
                    reason = "the model has no vision tower"
                else:
                    reason = "--mm-cache-size-gb is not positive"
                logger.warning("mm cache disabled: enable_mm_cache is on but %s", reason)

        self.cache = CachePool(self.model, self.config, self.world_size)

        # 1) Optimistic plan without an activation reserve; real capacity never
        #    exceeds it, so it caps the batch size and block widths used for
        #    profiling and graph capture.
        optimistic_layout = self.cache.plan()
        # Linear-attention models share one page pool between KV blocks and
        # the (large) recurrent state, which forces a large kvcache block
        # size (1792 tokens for NemoChonk).  The scheduler aligns every
        # intermediate prefill chunk down to a whole block, so a budget that
        # is not a block multiple wastes up to block_size-1 tokens and adds a
        # mostly-empty tail prefill step (e.g. 4096 -> 3584 + 512).  Round the
        # budget up to a whole block here, before profiling/prefill-shape
        # reservation, so memory planning and actual chunks use the same
        # effective budget and chunk boundaries still save linear-state
        # snapshots for prefix caching.
        if (optimistic_layout.linear_modules
                and optimistic_layout.block_size >= 256
                and self.config.max_num_batched_tokens >= optimistic_layout.block_size):
            bs = optimistic_layout.block_size
            rounded = ((self.config.max_num_batched_tokens + bs - 1) // bs) * bs
            if rounded != self.config.max_num_batched_tokens:
                if self.enable_log:
                    logger.info(
                        "Rounding max_num_batched_tokens %d -> %d to a whole "
                        "linear-attention KV block (%d tokens)",
                        self.config.max_num_batched_tokens, rounded, bs)
                self.config.max_num_batched_tokens = rounded
        self.plan_bs = min(self.config.max_num_seqs, 512, self.cache.max_concurrent())
        self.plan_blocks = self.cache.num_blocks
        if self.spec is not None:
            self.spec.setup_capture(self.plan_bs)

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
        self._setup_kv_offload(layout)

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
    def _setup_kv_offload(self, layout):
        config = self.config
        self.kv_offload = None
        config.kv_offload_unit_bytes = 0
        config.kv_offload_cpu_units = 0
        config.kv_offload_disk_units = 0
        cpu_gb = float(getattr(config, "kv_offload_cpu_gb", 0.0) or 0.0)
        disk_gb = float(getattr(config, "kv_offload_disk_gb", 0.0) or 0.0)
        if cpu_gb <= 0 and disk_gb <= 0:
            return
        if getattr(config, "disable_cache", False):
            if self.enable_log:
                logger.warning(
                    "KV cache offload disabled: --disable-cache disables prefix caching")
            return
        if not self.cache.supports_block_offload:
            raise ValueError(
                "KV cache offload is not supported: a module-owned side cache "
                "does not expose per-block views for offload")
        unit_bytes = self.cache.block_payload_bytes
        # Budgets are total across TP ranks; every rank owns an identical shard.
        cpu_units = int(cpu_gb * 2**30) // self.world_size // unit_bytes
        disk_units = int(disk_gb * 2**30) // self.world_size // unit_bytes
        if cpu_gb > 0 and cpu_units <= 0:
            raise ValueError(
                f"kv_offload_cpu_gb={cpu_gb} is too small: one KV payload unit is "
                f"{unit_bytes / 2**20:.2f} MiB per rank (TP={self.world_size}); "
                "raise --kv-offload-cpu-gb or set it to 0")
        if disk_gb > 0 and disk_units <= 0:
            raise ValueError(
                f"kv_offload_disk_gb={disk_gb} is too small: one KV payload unit is "
                f"{unit_bytes / 2**20:.2f} MiB per rank (TP={self.world_size}); "
                "raise --kv-offload-disk-gb or set it to 0")
        config.kv_offload_unit_bytes = unit_bytes
        config.kv_offload_cpu_units = cpu_units
        config.kv_offload_disk_units = disk_units
        self.kv_offload = KVOffloadExecutor(
            self.cache, layout, config, self.rank, self.world_size,
            device=torch.device("cuda", self.rank))
        if self.enable_log:
            logger.info(
                "KV cache offload enabled: unit=%.2f MiB, CPU=%s, disk=%s%s",
                unit_bytes / 2**20,
                (f"{cpu_units} units/rank (~{cpu_units * unit_bytes * self.world_size / 2**30:.2f} GiB total)"
                 if cpu_units else "off"),
                (f"{disk_units} units/rank (~{disk_units * unit_bytes * self.world_size / 2**30:.2f} GiB total)"
                 if disk_units else "off"),
                (f", dir={config.kv_offload_disk_dir}" if disk_units else ""),
            )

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
        gdp_chunk_indices_dp = None
        if chunk_pairs:
            gdn_chunk_indices = torch.tensor(
                chunk_pairs, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
            n_house = int(getattr(
                self.config.text_config, "linear_num_householder", 0) or 0)
            if n_house > 1:
                dp_pairs = []
                for i in range(len(cu_seqlens_q_host) - 1):
                    length = (cu_seqlens_q_host[i + 1]
                              - cu_seqlens_q_host[i]) * n_house
                    dp_pairs.extend((i, t) for t in range((length + 63) // 64))
                if dp_pairs:
                    gdp_chunk_indices_dp = torch.tensor(
                        dp_pairs, dtype=torch.int64, pin_memory=True).cuda(
                            non_blocking=True)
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
            prefill_token_req_host=tuple(req_ids),
            gdp_chunk_indices=gdn_chunk_indices,
            gdp_chunk_indices_dp=gdp_chunk_indices_dp)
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

    # ------------------------------------------------------------------
    # Speculative decoding helpers
    # ------------------------------------------------------------------

    def release_spec_states(self, seq_ids: list[int]) -> None:
        if self.spec is not None:
            self.spec.release(seq_ids)

    @staticmethod
    def _slots_for_positions(seq: Sequence, positions: list[int],
                             block_size: int) -> list[int]:
        slots = []
        for pos in positions:
            blk_idx = pos // block_size
            assert blk_idx < len(seq.block_table), (
                f"seq {seq.seq_id}: position {pos} needs KV block {blk_idx}, "
                f"but block_table has {len(seq.block_table)} blocks")
            slots.append(seq.block_table[blk_idx] * block_size + pos % block_size)
        return slots

    @torch.inference_mode()
    def _spec_mtp_prefill_windows(self, seqs, hidden_rows_list,
                                  input_ids_list, start_positions,
                                  layer_idx: int = 0):
        """Run the draft head over packed variable-length context windows."""
        assert len(seqs) == len(hidden_rows_list) == len(input_ids_list)
        assert len(seqs) == len(start_positions)
        hidden_parts = []
        input_parts = []
        positions = []
        req_ids = []
        slot_mapping = []
        cu_q = [0]
        cu_k = [0]
        lengths = []
        max_q = 0
        max_k = 0
        for r, (seq, hidden, input_ids, start) in enumerate(
                zip(seqs, hidden_rows_list, input_ids_list, start_positions)):
            length = int(hidden.shape[0])
            assert length > 0 and input_ids.numel() == length
            lengths.append(length)
            hidden_parts.append(hidden.to(torch.bfloat16))
            input_parts.append(input_ids.to(torch.int64).to(hidden.device))
            pos = list(range(int(start), int(start) + length))
            positions.extend(pos)
            req_ids.extend([r] * length)
            slot_mapping.extend(
                self._slots_for_positions(seq, pos, self.block_size))
            cu_q.append(cu_q[-1] + length)
            cu_k.append(cu_k[-1] + int(start) + length)
            max_q = max(max_q, length)
            max_k = max(max_k, int(start) + length)
        dev = hidden_parts[0].device
        hidden_cat = torch.cat(hidden_parts, dim=0).contiguous()
        input_cat = torch.cat(input_parts, dim=0).contiguous()
        pos_t = torch.tensor(positions, dtype=torch.int64, pin_memory=True).to(
            dev, non_blocking=True)
        req_t = torch.tensor(req_ids, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        cu_q_t = torch.tensor(cu_q, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        cu_k_t = torch.tensor(cu_k, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        slots_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        linear_slots = (None if self.cache is None
                        else self.cache.prepare_linear_slot_ids(seqs))
        set_context(
            True, cu_q_t, cu_k_t, max_q, max_k, slots_t, None,
            block_tables, linear_slots,
            cu_seqlens_q_host=tuple(cu_q),
            cu_seqlens_k_host=tuple(cu_k),
            has_prefix=any(int(s) > 0 for s in start_positions),
            gdn_chunk_indices=None,
            prefill_token_pos=pos_t,
            prefill_token_req=req_t,
            prefill_token_pos_host=tuple(positions),
            prefill_token_req_host=tuple(req_ids),
            defer_linear_state=False,
            gdp_input_capture=None,
            logits_all=False)
        try:
            self.spec.adapter.mtp_prefill_kv(
                hidden_cat, input_cat, layer_idx)
            return None
        finally:
            reset_context()

    @torch.inference_mode()
    def _spec_mtp_logits(self, hidden_states):
        """Draft logits via the captured collapse + lm_head graph when possible."""
        graphs = getattr(self, "spec_mtp_logits_graphs", None)
        if (graphs and hidden_states.is_cuda
                and self.spec_logits_hidden is not None
                and hidden_states.shape[-1] == self.spec_logits_hidden.shape[-1]):
            rows = hidden_states.shape[0]
            bucket = next((b for b in sorted(graphs) if b >= rows), None)
            if bucket is not None:
                self.spec_logits_hidden[:rows].copy_(
                    hidden_states.to(torch.bfloat16).contiguous())
                graphs[bucket].replay()
                return self.spec_logits_out[:rows]
        return self.spec.adapter.mtp_logits(hidden_states)

    def _spec_mtp_shortlist(self, hidden: torch.Tensor) -> torch.Tensor:
        graph = getattr(self, "spec_mtp_shortlist_graph", None)
        if graph is None:
            logits = self.model.mtp_compute_shortlist_logits(hidden)
        else:
            self.spec_logits_hidden[:1].copy_(hidden)
            graph.replay()
            logits = self.spec_shortlist_logits
        scale = self.spec.draft_logit_scale
        if scale != 1.0:
            logits = logits / scale
        return self.sampler.greedy(logits, token_ids=self.model.mtp_draft_token_ids)

    def _spec_mtp_refresh(self, seqs, hidden_list, input_list, starts,
                          sequence_width: int, layer_idx: int = 0):
        """Refresh MTP KV for accepted context windows using decode rows.

        Each sequence contributes ``sequence_width`` decode-style rows (the
        accepted prefix padded with dummy rows); every real row has its own
        ``context_lens`` so real causal attention ignores padded rows.
        """
        bs = len(seqs)
        W = int(sequence_width)
        rows = bs * W
        dev = hidden_list[0].device
        H = hidden_list[0].shape[1]
        last_indices = []
        slots_cpu = [-1] * rows
        lens_cpu = [0] * rows
        for i, seq in enumerate(seqs):
            L = int(hidden_list[i].shape[0])
            assert 1 <= L <= W, (L, W)
            base = i * W
            start = int(starts[i])
            slots_cpu[base:base + L] = self._slots_for_positions(
                seq, list(range(start, start + L)), self.block_size)
            lens_cpu[base:base + L] = [start + t + 1 for t in range(L)]
            last_indices.append(base + L - 1)
        last_t = (torch.tensor(last_indices, dtype=torch.int64, pin_memory=True).to(
            dev, non_blocking=True) if bs > 1 else None)
        linear_slots = (None if self.cache is None
                        else self.cache.prepare_linear_slot_ids(seqs))

        needed_blocks = max(len(seq.block_table) for seq in seqs)
        info = self._select_spec_graph(
            self.spec_mtp_refresh_graphs, bs, needed_blocks,
            sequence_width=W)
        if info is not None and layer_idx == 0:
            graph, bs_key, width = info
            rows_key = bs_key * W
            hi = self.spec_refresh_hidden_in[:rows_key]
            ii = self.spec_refresh_input_ids[:rows_key]
            sl = self.spec_refresh_slots[:rows_key]
            ln = self.spec_refresh_context_lens[:rows_key]
            bt = self.spec_refresh_bt[width][:rows_key]
            if rows < rows_key:
                hi[rows:].zero_()
                ii[rows:].zero_()
                sl[rows:].fill_(-1)
                ln[rows:].zero_()
            for i, seq in enumerate(seqs):
                L = int(hidden_list[i].shape[0])
                base = i * W
                hi[base:base + L].copy_(hidden_list[i].to(torch.bfloat16))
                ii[base:base + L].copy_(input_list[i].to(torch.int64))
                if L < W:
                    hi[base + L:base + W].zero_()
                    ii[base + L:base + W].zero_()
            sl[:rows].copy_(torch.tensor(
                slots_cpu, dtype=torch.int32, pin_memory=True), non_blocking=True)
            ln[:rows].copy_(torch.tensor(
                lens_cpu, dtype=torch.int32, pin_memory=True), non_blocking=True)
            bt_sig = (
                "refresh", width, W, rows_key,
                tuple((seq.seq_id, len(seq.block_table),
                       seq.block_table[-1] if seq.block_table else -1)
                      for seq in seqs))
            if bt_sig != self._spec_bt_sig["refresh"]:
                bt_cpu = []
                for seq in seqs:
                    row = seq.block_table + [-1] * (width - len(seq.block_table))
                    bt_cpu.extend([row] * W)
                while len(bt_cpu) < rows_key:
                    bt_cpu.append([-1] * width)
                bt.copy_(torch.tensor(
                    bt_cpu, dtype=torch.int32, pin_memory=True), non_blocking=True)
                self._spec_bt_sig["refresh"] = bt_sig
            if self.spec_refresh_linear_slots is not None and linear_slots is not None:
                buf = self.spec_refresh_linear_slots[:bs_key]
                if self.spec_padding_slot_row is not None:
                    buf.copy_(self.spec_padding_slot_row.unsqueeze(0).expand(
                        bs_key, -1))
                buf[:bs].copy_(linear_slots)
            graph.replay()
            if last_t is None:
                last = last_indices[0]
                return self.spec_refresh_hidden_out[last:last + 1]
            return self.spec_refresh_hidden_out[:rows].index_select(0, last_t)

        # Eager fallback (variable/full-width or non-graph mode).
        hidden = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
        input_ids = torch.zeros(rows, dtype=torch.int64, device=dev)
        slots = torch.tensor(slots_cpu, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        lens = torch.tensor(lens_cpu, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        for i, seq in enumerate(seqs):
            L = int(hidden_list[i].shape[0])
            base = i * W
            hidden[base:base + L] = hidden_list[i].to(torch.bfloat16)
            input_ids[base:base + L] = input_list[i].to(torch.int64)
        bt_rows = []
        for seq in seqs:
            bt_rows.extend([seq.block_table] * W)
        max_len = max(len(row) for row in bt_rows)
        bt_cpu = [row + [-1] * (max_len - len(row)) for row in bt_rows]
        block_tables = torch.tensor(
            bt_cpu, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        set_context(False, slot_mapping=slots, context_lens=lens,
                    block_tables=block_tables, linear_slot_ids=linear_slots,
                    decode_group_size=W)
        try:
            out = self.spec.adapter.mtp_forward(hidden, input_ids, layer_idx)
            if last_t is None:
                last = last_indices[0]
                return out[last:last + 1]
            return out.index_select(0, last_t)
        finally:
            reset_context()

    @torch.inference_mode()
    def _spec_mtp_decode_step(self, seqs, hidden, input_ids, positions,
                              context_lens, layer_idx: int = 0):
        """One draft step per sequence (recursive MTP drafting)."""
        bs = len(seqs)
        slots = []
        for seq, pos in zip(seqs, positions):
            slots.extend(self._slots_for_positions(
                seq, [int(pos)], self.block_size))
        dev = hidden.device
        linear_slots = (None if self.cache is None
                        else self.cache.prepare_linear_slot_ids(seqs))
        needed_blocks = max(len(seq.block_table) for seq in seqs)
        info = self._select_spec_graph(
            self.spec_mtp_decode_graphs, bs, needed_blocks)
        if info is not None and layer_idx == 0:
            graph, bs_key, width = info
            hi = self.spec_decode_hidden_in[:bs_key]
            ii = self.spec_decode_input_ids[:bs_key]
            sl = self.spec_decode_slots[:bs_key]
            ln = self.spec_decode_context_lens[:bs_key]
            bt = self.spec_decode_bt[width][:bs_key]
            if bs < bs_key:
                hi[bs:].zero_()
                ii[bs:].zero_()
                sl[bs:].fill_(-1)
                ln[bs:].zero_()
            hi[:bs].copy_(hidden.to(torch.bfloat16).contiguous())
            ii[:bs].copy_(input_ids.to(dev).to(torch.int64).contiguous())
            sl[:bs].copy_(torch.tensor(
                slots, dtype=torch.int32, pin_memory=True), non_blocking=True)
            ln[:bs].copy_(torch.tensor(
                context_lens, dtype=torch.int32, pin_memory=True), non_blocking=True)
            bt_sig = (
                "decode", width, bs_key,
                tuple((seq.seq_id, len(seq.block_table),
                       seq.block_table[-1] if seq.block_table else -1)
                      for seq in seqs))
            if bt_sig != self._spec_bt_sig["decode"]:
                bt_cpu = [[-1] * width for _ in range(bs_key)]
                for i, seq in enumerate(seqs):
                    bt_cpu[i] = seq.block_table + [-1] * (
                        width - len(seq.block_table))
                bt.fill_(-1)
                bt.copy_(torch.tensor(
                    bt_cpu, dtype=torch.int32, pin_memory=True).to(
                    dev, non_blocking=True))
                self._spec_bt_sig["decode"] = bt_sig
            if self.spec_decode_linear_slots is not None and linear_slots is not None:
                buf = self.spec_decode_linear_slots[:bs_key]
                if self.spec_padding_slot_row is not None:
                    buf.copy_(self.spec_padding_slot_row.unsqueeze(0).expand(
                        bs_key, -1))
                buf[:bs].copy_(linear_slots)
            graph.replay()
            return self.spec_decode_hidden_out[:bs]
        slots_t = torch.tensor(slots, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        lens_t = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slots_t, context_lens=lens_t,
                    block_tables=block_tables, linear_slot_ids=linear_slots)
        try:
            return self.spec.adapter.mtp_forward(
                hidden.contiguous(),
                input_ids.to(dev, non_blocking=True).contiguous(),
                layer_idx)
        finally:
            reset_context()

    @torch.inference_mode()
    def _spec_run_prefill(self, seqs: list[Sequence]):
        input_ids, positions = self.prepare_prefill(seqs)
        penalty_active = any(self._penalty_active(seq) for seq in seqs)
        full_vocab = any(self._needs_full_vocab_sampling(seq) for seq in seqs)
        if penalty_active:
            self._refresh_penalty_state(seqs, True)
        try:
            mm_kwargs = self.mm_assembler.prepare(seqs)
            sample_tensors = self.prepare_sample(seqs)
            if self.expert_offload:
                wait_pending_expert_copies(self.model)
            hidden = self.model(input_ids, positions, **mm_kwargs)
            logits = self.model.compute_logits(hidden)
            if self.cache is not None:
                self.cache.record_linear_states(seqs)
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
                self._update_penalty_state(seqs, tokens_list, True)

            # Populate the draft KV cache for prompt rows whose following
            # token is already known; the last prompt token's row is deferred
            # until the first token is sampled and becomes part of MTP state.
            mtp_seqs = []
            mtp_hidden = []
            mtp_inputs = []
            mtp_starts = []
            finishing = []
            offset = 0
            for i, seq in enumerate(seqs):
                start = seq.num_cached_tokens
                qlen = seq.num_scheduled_tokens
                end = start + qlen
                offset += 0
                prompt_end = seq.num_tokens
                finishing_prompt = end == prompt_end
                count = qlen - 1 if finishing_prompt else qlen
                if count > 0:
                    h_rows = hidden[offset:offset + count]
                    next_ids = [
                        seq.token_ids[pos + 1]
                        for pos in range(start, start + count)]
                    mtp_seqs.append(seq)
                    mtp_hidden.append(h_rows)
                    mtp_inputs.append(torch.tensor(
                        next_ids, dtype=torch.int64, device=h_rows.device))
                    mtp_starts.append(start)
                if finishing_prompt:
                    last_row = offset + qlen - 1
                    finishing.append(
                        (i, seq, last_row, start + qlen - 1))
                offset += qlen
            if mtp_seqs:
                self.spec.update_prefill_windows(
                    mtp_seqs, mtp_hidden, mtp_inputs, mtp_starts, 0)
            for i, seq, last_row, pos in finishing:
                self.spec.set_state(
                    seq.seq_id,
                    hidden[last_row:last_row + 1].clone(),
                    tokens[i].reshape(1).to(torch.int64).clone(),
                    pos)
                if (len(seqs) == 1 and seq.temperature <= 0 and not seq.spec_disabled
                        and self.config.speculative_draft_context_blocks):
                    self.model.mtp_prepare_shortlist(seq.seq_id, seq.prompt_token_ids)
        finally:
            self.mm_assembler.release_pins()
        token_ids = tokens.tolist() if self.rank == 0 else None
        if (self.expert_offload and self.enable_log
                and self._expert_offload_log_interval > 0):
            self._expert_offload_steps += 1
            if self._expert_offload_steps % self._expert_offload_log_interval == 0:
                log_expert_offload_stats(
                    self.model,
                    prefix=f"MoE expert offload step {self._expert_offload_steps}",
                )
        reset_context()
        self._maybe_adaptive_experts(prefill=True)
        return token_ids

    @torch.inference_mode()
    def _spec_verify_forward(self, seqs, W, input_ids, positions, slot_mapping,
                             context_lens, cu_q, cu_k, linear_slots,
                             block_tables_expanded, dev, *, draft_tokens=None):
        if self.expert_offload:
            wait_pending_expert_copies(self.model)
        bs = len(seqs)
        rows = bs * W
        if block_tables_expanded is not None:
            needed_blocks = block_tables_expanded.shape[1]
        else:
            needed_blocks = max(len(seq.block_table) for seq in seqs)
        info = self._select_spec_graph(
            self.spec_verify_graphs, bs, needed_blocks)
        if info is not None and W == self.spec_verify_W:
            graph, bs_key, width = info
            rows_key = bs_key * W
            inp = self.spec_verify_input_ids[:rows_key]
            pos = self.spec_verify_positions[:rows_key]
            sl = self.spec_verify_slots[:rows_key]
            ln = self.spec_verify_context_lens[:rows_key]
            bt = self.spec_verify_bt[width][:rows_key]
            if rows < rows_key:
                inp[rows:].zero_()
                pos[rows:].zero_()
                sl[rows:].fill_(-1)
                ln[rows:].zero_()
            inp[:len(input_ids)].copy_(torch.tensor(
                input_ids, dtype=torch.int64, pin_memory=True), non_blocking=True)
            if draft_tokens is not None:
                inp[len(input_ids):rows].copy_(draft_tokens)
            pos[:rows].copy_(torch.tensor(
                positions, dtype=torch.int64, pin_memory=True), non_blocking=True)
            sl[:rows].copy_(torch.tensor(
                slot_mapping, dtype=torch.int32, pin_memory=True), non_blocking=True)
            ln[:rows].copy_(torch.tensor(
                context_lens, dtype=torch.int32, pin_memory=True), non_blocking=True)
            bt_sig = (
                "verify", width, rows_key,
                tuple((seq.seq_id, len(seq.block_table),
                       seq.block_table[-1] if seq.block_table else -1)
                      for seq in seqs))
            if bt_sig != self._spec_bt_sig["verify"]:
                bt_cpu = []
                for seq in seqs:
                    row = seq.block_table + [-1] * (width - len(seq.block_table))
                    bt_cpu.extend([row] * W)
                while len(bt_cpu) < rows_key:
                    bt_cpu.append([-1] * width)
                bt.copy_(torch.tensor(
                    bt_cpu, dtype=torch.int32, pin_memory=True), non_blocking=True)
                self._spec_bt_sig["verify"] = bt_sig
            if linear_slots is not None:
                self.spec_verify_linear_slots[:bs].copy_(linear_slots)
                if bs_key > bs:
                    if self.spec_padding_slot_row is not None:
                        self.spec_verify_linear_slots[bs:bs_key].copy_(
                            self.spec_padding_slot_row)
                    else:
                        self.spec_verify_linear_slots[bs:bs_key].zero_()
            cu_k_full = list(cu_k)
            while len(cu_k_full) < bs_key + 1:
                cu_k_full.append(cu_k_full[-1] + W)
            self.spec_verify_cu_k[:bs_key + 1].copy_(torch.tensor(
                cu_k_full, dtype=torch.int32, pin_memory=True), non_blocking=True)
            if self.prepare_ple_verify is not None and linear_slots is not None:
                self.prepare_ple_verify(input_ids, bs, W, linear_slots)
            graph.replay()
            return self.spec_verify_hidden[:rows]

        if block_tables_expanded is None:
            block_tables_expanded = self.prepare_block_tables(seqs)
            block_tables_expanded = block_tables_expanded.repeat_interleave(
                W, dim=0).contiguous()
        input_ids_t = torch.tensor(
            input_ids, dtype=torch.int64, pin_memory=True).to(
            dev, non_blocking=True)
        if draft_tokens is not None:
            input_ids_t = torch.cat((input_ids_t, draft_tokens))
        positions_t = torch.tensor(
            positions, dtype=torch.int64, pin_memory=True).to(
            dev, non_blocking=True)
        slots_t = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        context_lens_t = torch.tensor(
            context_lens, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        cu_q_t = torch.tensor(
            cu_q, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        cu_k_t = torch.tensor(
            cu_k, dtype=torch.int32, pin_memory=True).to(
            dev, non_blocking=True)
        chunk_pairs = [(i, c) for i in range(bs)
                       for c in range((W + 63) // 64)]
        gdn_chunk_t = torch.tensor(
            chunk_pairs, dtype=torch.int64, pin_memory=True).to(
            dev, non_blocking=True)
        set_context(
            False, cu_q_t, cu_k_t, W, W, slots_t, context_lens_t,
            block_tables_expanded, linear_slots,
            cu_seqlens_q_host=tuple(cu_q),
            cu_seqlens_k_host=tuple(cu_k),
            has_prefix=True,
            gdn_chunk_indices=gdn_chunk_t,
            prefill_token_pos=None,
            prefill_token_req=None,
            prefill_token_pos_host=None,
            prefill_token_req_host=None,
            defer_linear_state=True,
            gdp_input_capture=None,
            verify_tokens=True,
            gdp_capture_store=self.spec.capture_store,
            logits_all=True,
            decode_group_size=W)
        try:
            if self.prepare_ple_verify is not None and linear_slots is not None:
                self.prepare_ple_verify(input_ids, bs, W, linear_slots)
            return self.model(input_ids_t, positions_t)
        finally:
            reset_context()

    @torch.inference_mode()
    def _spec_run_decode(self, seqs: list[Sequence]):
        if self.cache is not None:
            # Frozen chunk/prefix state is copied into the sequence's own
            # blocks before any speculative work touches it.
            self.cache.copy_linear_states(seqs)
            self.cache.check_linear_states(seqs)
        old_cached = [seq.num_cached_tokens for seq in seqs]
        keep_drafts_on_device = (len(seqs) == 1 and seqs[0].temperature <= 0
                                 and self.prepare_ple_verify is None)
        drafts, draft_logits = self.spec.propose(
            seqs, keep_drafts_on_device=keep_drafts_on_device)

        try:
            # Uniform suffix width across the batch (the scheduler clamps it);
            # one decode-style row per verified token lets attention/MoE use
            # the fast decode kernels and makes the forward graph-capturable.
            draft_tokens = drafts if isinstance(drafts, torch.Tensor) else None
            seq_widths = ([draft_tokens.numel() + 1] if draft_tokens is not None
                          else [len(dr) + 1 for dr in drafts])
            assert seq_widths and all(w == seq_widths[0] for w in seq_widths), (
                f"speculative verify requires uniform suffix width, got {seq_widths}")
            W = seq_widths[0]
            bs = len(seqs)
            input_ids = []
            positions = []
            slot_mapping = []
            context_lens = []
            cu_q = [0]
            cu_k = [0]
            for i, seq in enumerate(seqs):
                old = old_cached[i]
                pos = list(range(old, old + W))
                input_ids.append(int(seq.last_token))
                if draft_tokens is None:
                    input_ids.extend(drafts[i])
                positions.extend(pos)
                context_lens.extend(old + t + 1 for t in range(W))
                slot_mapping.extend(
                    self._slots_for_positions(seq, pos, self.block_size))
                cu_q.append(cu_q[-1] + W)
                cu_k.append(cu_k[-1] + old + W)
            dev = torch.device("cuda", self.rank)
            linear_slots = (None if self.cache is None
                            else self.cache.prepare_linear_slot_ids(seqs))
            hidden = self._spec_verify_forward(
                seqs, W, input_ids, positions, slot_mapping, context_lens,
                cu_q, cu_k, linear_slots, None, dev, draft_tokens=draft_tokens)
            logits_all_fn = getattr(self.model, "compute_logits_all", None)
            target_logits = (logits_all_fn(hidden) if logits_all_fn is not None
                             else self.model.compute_logits(hidden))
            result = self.spec.verify(
                seqs, drafts, draft_logits, target_logits, old_cached)
            reset_context()

            # Restore both GDP state regions to the accepted prefix using the
            # projections captured during verify.
            if self.spec.capture_store is not None:
                repair_graph = None
                bs_key = None
                if (self.spec_repair_graphs and W == self.spec_verify_W):
                    bs_key = next(
                        (x for x in self.spec_graph_bs if x >= bs), None)
                    repair_graph = (
                        self.spec_repair_graphs.get(bs_key)
                        if bs_key is not None else None)
                if repair_graph is not None:
                    self.spec_repair_counts[:bs_key].zero_()
                    self.spec_repair_counts[:bs].copy_(torch.tensor(
                        result.accept_lengths, dtype=torch.int32,
                        device=dev))
                    if linear_slots is not None:
                        self.spec_repair_slots[:bs].copy_(linear_slots)
                        if bs_key > bs:
                            if self.spec_padding_slot_row is not None:
                                self.spec_repair_slots[bs:bs_key].copy_(
                                    self.spec_padding_slot_row)
                            else:
                                self.spec_repair_slots[bs:bs_key].zero_()
                    repair_graph.replay()
                else:
                    accept_counts = torch.tensor(
                        result.accept_lengths, dtype=torch.int32,
                        device=dev)
                    self.spec.adapter.repair_verify_state(
                        self.spec.capture_store, accept_counts, linear_slots, W)
            elif getattr(self.model, "repair_linear_state_verify", None) is None:
                # Future models without captured-state hooks still commit
                # through the adapter (no-op by default).
                pass

            if (self.cache is not None
                    and self.cache.linear_padding_slots is not None):
                for seq, old, n in zip(
                        seqs, old_cached, result.accept_lengths):
                    if seq.state_block_ids:
                        for block_id in seq.state_block_ids:
                            self.cache.linear_state_len[block_id] = old + n
            self.spec.commit_states(seqs, old_cached, result, hidden)
            self._maybe_adaptive_experts()
            return result.new_tokens if self.rank == 0 else None
        finally:
            reset_context()
