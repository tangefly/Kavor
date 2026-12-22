import atexit
import logging
import os
import signal
from time import monotonic, perf_counter

import torch
import torch.multiprocessing as mp
from tqdm.auto import tqdm
from transformers import AutoProcessor, AutoTokenizer

from kavor.config import Config, normalize_eos_token_ids
from kavor.engine.model_runner import ModelRunner
from kavor.engine.scheduler import Scheduler
from kavor.engine.sequence import Sequence
from kavor.sampling_params import SamplingParams
from kavor.utils.logger import setup_logging
from kavor.utils.tekken import TekkenTokenizer

from .multimodal import PromptInputs

logger = logging.getLogger(__name__)

WORKER_EXIT_TIMEOUT = 10.0
WORKER_KILL_TIMEOUT = 5.0


def validate_prompt_length(seq: Sequence, config: Config) -> None:
    """Admission checks for the model's position window.

    Prefill (both text and multimodal) is split into chunks by
    ``max_num_batched_tokens`` in the Scheduler, so a prompt may exceed the
    per-step budget. Generation must stay within the model's position limit, so
    ``max_tokens`` is clamped to the remaining window.
    """
    prompt_len = seq.num_prompt_tokens
    if prompt_len >= config.max_model_len:
        raise ValueError(
            f"prompt has {prompt_len} tokens, which leaves no room for "
            f"generation within max_model_len ({config.max_model_len})")
    seq.max_tokens = min(seq.max_tokens, config.max_model_len - prompt_len)


def _worker_entry(config: Config, rank: int, event):
    setup_logging(rank=rank)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ModelRunner(config, rank, event)


class LLMEngine:

    def __init__(self, model, **kwargs):
        self.config = Config(model, **kwargs)
        Sequence.block_size = self.config.kvcache_block_size
        self.worker_processes = []
        self.events = []
        self._exiting = False
        self.step_stats: list[dict] = []
        self.request_stats: list[dict] = []
        ctx = mp.get_context("spawn")
        
        for i in range(1, self.config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=_worker_entry, args=(self.config, i, event))
            process.daemon = True
            process.start()
            self.worker_processes.append(process)
            self.events.append(event)
        atexit.register(self.exit)
        
        try:
            self.model_runner = ModelRunner(self.config, 0, self.events)
            from kavor.models.gguf_loader import resolve_gguf_file
            gguf_file = resolve_gguf_file(self.config.model)
            tekken_path = os.path.join(self.config.model, "tekken.json")
            if gguf_file is not None:
                # GGUF embeds the vocabulary/merges; transformers builds the fast tokenizer from it.
                self.tokenizer = AutoTokenizer.from_pretrained(
                    os.path.dirname(os.path.abspath(gguf_file)),
                    gguf_file=os.path.basename(gguf_file),
                    use_fast=True,
                    trust_remote_code=self.config.trust_remote_code,
                )
                from kavor.models.gguf_loader import register_gguf_special_tokens
                extra = register_gguf_special_tokens(self.tokenizer, gguf_file)
                logger.info("GGUF tokenizer: registered %d extra special tokens%s",
                            len(extra),
                            f" ({', '.join(extra[:6])}{', ...' if len(extra) > 6 else ''})"
                            if extra else "")
            elif os.path.isfile(tekken_path) and not os.path.isfile(
                    os.path.join(self.config.model, "tokenizer_config.json")):
                self.tokenizer = TekkenTokenizer(tekken_path)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.config.model, use_fast=True,
                    trust_remote_code=self.config.trust_remote_code
                )
            if getattr(self.config, "vision_config", None) is not None:
                if (isinstance(self.tokenizer, TekkenTokenizer)
                        and getattr(self.config.hf_config, "model_type", None) == "nemochonk"):
                    from kavor.models.nemochonk_processor import NemoChonkProcessor
                    self.processor = NemoChonkProcessor(
                        self.tokenizer, self.config.vision_config)
                else:
                    self.processor = AutoProcessor.from_pretrained(
                        self.config.model,
                        trust_remote_code=self.config.trust_remote_code
                    )
            else:
                self.processor = None
            eos_ids = normalize_eos_token_ids(self.tokenizer.eos_token_id)
            eos_ids += normalize_eos_token_ids(
                self.config.generation_config.get("eos_token_id"))
            eos_ids += normalize_eos_token_ids(
                getattr(self.config.text_config, "eos_token_id", None))
            # 去重保序:tokenizer 的 eos 优先,随后是 generation_config/文本配置
            eos_ids = list(dict.fromkeys(eos_ids))
            self.config.eos_token_ids = tuple(eos_ids)
            self.config.eos = eos_ids[0] if eos_ids else -1
            self.scheduler = Scheduler(self.config)
        except BaseException:
            self.exit()
            raise
        logger.info("Engine initialized with config: %s", self.config)

    def exit(self):
        if self._exiting:
            return
        self._exiting = True
        scheduler = getattr(self, "scheduler", None)
        if scheduler is not None:
            try:
                scheduler.log_kv_offload_summary()
            except Exception:
                pass
        workers_alive = all(
            process.is_alive() for process in self.worker_processes)
        if getattr(self, "model_runner", None) is not None and workers_alive:
            self.model_runner.call("exit")
            del self.model_runner
            self._shutdown_tp_workers(graceful=True)
        else:
            self._shutdown_tp_workers(graceful=False)

    def _shutdown_tp_workers(self, graceful: bool):
        """Stop the TP worker processes, escalating from join to SIGTERM to SIGKILL.

        With ``graceful=True`` the workers have already been told to exit (via
        ``model_runner.call("exit")``), so give them WORKER_EXIT_TIMEOUT to wind
        down before signalling anything.
        """
        if graceful:
            deadline = monotonic() + WORKER_EXIT_TIMEOUT
            for process in self.worker_processes:
                process.join(timeout=max(0.0, deadline - monotonic()))
        for process in self.worker_processes:
            if process.is_alive():
                logger.warning("TP worker %s did not exit, sending SIGTERM", process.name)
                process.terminate()
        deadline = monotonic() + WORKER_KILL_TIMEOUT
        for process in self.worker_processes:
            process.join(timeout=max(0.0, deadline - monotonic()))
        for process in self.worker_processes:
            if process.is_alive():
                logger.warning("TP worker %s did not respond to SIGTERM, sending SIGKILL", process.name)
                process.kill()
                process.join(timeout=2.0)

    def build_inputs(
        self, 
        messages: list[dict], 
        max_pixels: int | None = None,
        processor_kwargs: dict | None = None,
        **template_kwargs
    ) -> PromptInputs:
        return PromptInputs.build_inputs(
            self.tokenizer, 
            self.processor, 
            messages, 
            max_pixels=max_pixels,
            processor_kwargs=processor_kwargs, 
            **template_kwargs
        )

    def add_request(
        self,
        inputs: PromptInputs,
        sampling_params: SamplingParams,
        request_id: str | None = None,
    ) -> int:
        seq = Sequence(inputs, sampling_params)
        validate_prompt_length(seq, self.config)
        seq.request_id = request_id
        self.scheduler.add(seq)
        return seq.seq_id

    def step(self):
        scheduled_seqs, is_prefill = self.scheduler.schedule()
        kv_ops = self.scheduler.take_kv_offload_ops()
        token_ids = self.model_runner.call(
            "run", scheduled_seqs, is_prefill, kv_ops)
        self.scheduler.commit_kv_offload_ops()
        if is_prefill:
            for seq in scheduled_seqs:
                # 无 KV cache 模式下每步都是 prefill,首 token 时间只记第一次
                if (seq.stats.first_token_time is None
                        or not self.config.disable_kv_cache):
                    seq.stats.first_token_time = perf_counter()
        self.scheduler.postprocess(scheduled_seqs, token_ids, is_prefill)
        finished_ids = [seq.seq_id for seq in scheduled_seqs if seq.is_finished]
        if finished_ids and getattr(self.model_runner, "spec", None) is not None:
            self.model_runner.call("release_spec_states", finished_ids)
        for seq in scheduled_seqs:
            if seq.is_finished:
                self.log_request_stats(seq, perf_counter())
        # 第三个元素是 prefix cache 命中的 prompt token 数(未开缓存时为 None),
        # 供 API 层填 usage.prompt_tokens_details
        outputs = [(seq.seq_id, seq.completion_token_ids, seq.stats.prefix_cache_hit_tokens)
                   for seq in scheduled_seqs if seq.is_finished]

        return outputs

    def is_finished(self):
        return self.scheduler.is_finished()
    
    def normalize_inputs(
        self, 
        inputs: list[str] | list[list[int]] | list[PromptInputs]
    ) -> list[PromptInputs]:
        normalized = []
        for item in inputs:
            if isinstance(item, PromptInputs):
                normalized.append(item)
            elif isinstance(item, str):
                token_ids = self.tokenizer.encode(item)
                normalized.append(PromptInputs(token_ids, item))
            elif isinstance(item, list):
                normalized.append(PromptInputs(item, None))
            elif isinstance(item, int):
                normalized.append(PromptInputs(torch.tensor(item), None))
            else:
                raise RuntimeError("Not supported data type!")
        return normalized

    def generate(
        self,
        inputs: list[str] | list[list[int]] | list[PromptInputs],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # In profile mode keep only the latest generate()'s stats (a warmup call clears them)
        if self.config.profile:
            self.step_stats.clear()
            self.request_stats.clear()
        inputs = self.normalize_inputs(inputs)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(inputs)
        for item, sp in zip(inputs, sampling_params):
            self.add_request(item, sp)
        
        outputs = {}

        pbar = tqdm(total=len(inputs), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        step = self.profile_step if self.config.profile else self.step
        while not self.is_finished():
            for seq_id, token_ids, _ in step():
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs

    def profile_step(self):
        """Step variant that also records timings (used when config.profile=True).

        Per-step timings go to self.step_stats, per-request timings of finished
        requests go to self.request_stats.
        """
        start = perf_counter()
        scheduled_seqs, is_prefill = self.scheduler.schedule()
        # postprocess zeroes num_scheduled_tokens, so read the count first
        num_tokens = sum(seq.num_scheduled_tokens for seq in scheduled_seqs)
        before_lens = [seq.num_tokens for seq in scheduled_seqs]
        forward = perf_counter()
        kv_ops = self.scheduler.take_kv_offload_ops()
        token_ids = self.model_runner.call(
            "run", scheduled_seqs, is_prefill, kv_ops)
        self.scheduler.commit_kv_offload_ops()
        forward_time = perf_counter() - forward
        if is_prefill:
            for seq in scheduled_seqs:
                if (seq.stats.first_token_time is None
                        or not self.config.disable_kv_cache):
                    seq.stats.first_token_time = perf_counter()
        self.scheduler.postprocess(scheduled_seqs, token_ids, is_prefill)
        if not is_prefill:
            # Speculative decode may commit several accepted tokens in one
            # step; count actual generated tokens instead of 1 per sequence.
            num_tokens = sum(
                seq.num_tokens - before
                for seq, before in zip(scheduled_seqs, before_lens))
        finished_ids = [seq.seq_id for seq in scheduled_seqs if seq.is_finished]
        if finished_ids and getattr(self.model_runner, "spec", None) is not None:
            self.model_runner.call("release_spec_states", finished_ids)
        now = perf_counter()
        self.step_stats.append({
            "ts": now,
            "prefill": is_prefill,
            "tokens": num_tokens,
            "step_time": now - start,
            "forward_time": forward_time,
        })
        for seq in scheduled_seqs:
            if seq.is_finished:
                stats = seq.stats
                stats.finish_time = now
                self.request_stats.append({
                    "seq_id": seq.seq_id,
                    "request_id": seq.request_id,
                    "num_prompt_tokens": seq.num_prompt_tokens,
                    "num_completion_tokens": seq.num_completion_tokens,
                    "arrival_time": stats.arrival_time,
                    "prefill_start_time": stats.prefill_start_time,
                    "first_token_time": stats.first_token_time,
                    "finish_time": stats.finish_time,
                    "prefix_cache_hit_tokens": stats.prefix_cache_hit_tokens,
                })
                self.log_request_stats(seq, now)
        outputs = [(seq.seq_id, seq.completion_token_ids, seq.stats.prefix_cache_hit_tokens)
                   for seq in scheduled_seqs if seq.is_finished]

        return outputs

    def log_request_stats(self, seq: Sequence, finish: float):
        stats = seq.stats
        prompt = seq.num_prompt_tokens
        completion = seq.num_completion_tokens
        first = stats.first_token_time

        label = f"seq {seq.seq_id}"
        if seq.request_id:
            label += f" ({seq.request_id})"
        parts = [f"{label} finished", f"prompt length: {prompt} tokens"]
        prefix_hit = stats.prefix_cache_hit_tokens
        if prefix_hit is not None:
            parts.append(
                f"prefix cache hit rate: {prefix_hit}/{prompt}"
                f" ({100.0 * prefix_hit / prompt:.1f}%)"
            )
        parts.append(f"output length: {completion} tokens")
        if stats.mm_total_items:
            parts.append(
                f"mm cache hit items: {stats.mm_hit_items}/{stats.mm_total_items}")
            parts.append(
                f"mm cache hit rate:"
                f" {100.0 * stats.mm_hit_items / stats.mm_total_items:.1f}%"
            )

        decode_tokens = completion - 1
        decode_time = finish - first if first is not None else 0.0
        if first is not None:
            parts.append(f"TTFT: {first - stats.arrival_time:.2f}s")
        if decode_tokens > 0 and decode_time > 0:
            parts.append(f"TPOT: {1000.0 * decode_time / decode_tokens:.1f}ms")
        if first is not None and stats.prefill_start_time is not None:
            prefill = first - stats.prefill_start_time
            if prefill > 0:
                computed = prompt - (prefix_hit or 0)
                parts.append(f"prefill throughput: {computed / prefill:.0f} tok/s")
        if decode_tokens > 0 and decode_time > 0:
            parts.append(f"decode throughput: {decode_tokens / decode_time:.0f} tok/s")
        parts.append(f"elapsed: {finish - stats.arrival_time:.2f}s")

        logger.info("%s", ", ".join(parts))