import asyncio
import logging
import queue
import threading
import traceback
from dataclasses import dataclass

import torch

from kavor.engine.llm_engine import LLMEngine
from kavor.sampling_params import SamplingParams

from .multimodal import PromptInputs

logger = logging.getLogger(__name__)


@dataclass
class RequestState:
    request_id: str
    queue: asyncio.Queue
    max_tokens: int


class AsyncEngine:

    EXIT_TIMEOUT = 10.0

    def __init__(self, model: str, model_name: str | None = None, **kwargs):

        self.model_name = model_name or model
        self.engine = LLMEngine(model, **kwargs)
        self.tokenizer = self.engine.tokenizer
        self.processor = self.engine.processor

        self.loop: asyncio.AbstractEventLoop | None = None

        self.incoming: queue.Queue = queue.Queue()
        self.new_request_event = threading.Event()

        self.tracker: dict[int, RequestState] = {}
        self._cursors: dict[int, int] = {}

        self._shutdown = False
        self._exiting = False
        self._exc: BaseException | None = None
        self._traceback: str | None = None

        self.thread = threading.Thread(target=self._engine_loop, name="kavor-engine", daemon=True)
        self.thread.start()

    async def add_request(
        self, 
        request_id: str, 
        inputs: str | list[int] | PromptInputs,
        sampling_params: SamplingParams
    ) -> asyncio.Queue:
        
        if self._exc is not None:
            raise RuntimeError(f"Engine thread exited with an exception: {self._exc!r}")
        if self._shutdown:
            raise RuntimeError("Engine is shut down, rejecting new requests")
        if self.loop is None:
            raise RuntimeError("AsyncEngine.loop is not set; assign it in the lifespan")

        q: asyncio.Queue = asyncio.Queue()
        self.incoming.put((request_id, inputs, sampling_params, q))
        self.new_request_event.set()
        return q

    def is_alive(self) -> bool:
        return not self._shutdown and self._exc is None and self.thread.is_alive()

    def metrics(self) -> dict:
        """Lightweight scheduler/queue snapshot for /metrics."""
        engine = self.engine
        scheduler = getattr(engine, "scheduler", None)
        waiting = running = active = spec_disabled = 0
        free_blocks = None
        if scheduler is not None:
            try:
                waiting = len(scheduler.waiting)
                running = len(scheduler.running)
                active_seqs = list(scheduler.running) + list(scheduler.waiting)
                active = len(active_seqs)
                spec_disabled = sum(
                    1 for seq in active_seqs if seq.spec_disabled)
                block_manager = getattr(scheduler, "block_manager", None)
                if block_manager is not None:
                    free_blocks = len(block_manager.free_block_ids)
            except Exception:
                pass
        return {
            "model": self.model_name,
            "engine_alive": self.is_alive(),
            "waiting": waiting,
            "running": running,
            "active": active,
            "spec_disabled": spec_disabled,
            "tracked_requests": len(self.tracker),
            "max_num_seqs": getattr(
                getattr(engine, "config", None), "max_num_seqs", None),
            "kv_free_blocks": free_blocks,
        }

    def exit(self):
        if self._exiting:
            return
        self._exiting = True

        self._shutdown = True
        self.new_request_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=self.EXIT_TIMEOUT)

        if self.thread.is_alive():
            logger.warning("Engine thread did not exit within %.1fs; skipping explicit "
                           "cleanup and leaving it to atexit", self.EXIT_TIMEOUT)
            return

        self.engine.exit()

        while True:
            try:
                _, _, _, q = self.incoming.get_nowait()
            except queue.Empty:
                break
            q.put_nowait(("finish", "abort"))
            q.put_nowait(None)

    def _push(self, aio_queue: asyncio.Queue, item):
        self._push_many([(aio_queue, item)])

    def _push_many(self, deliveries):
        """Deliver a batch of queue items with one event-loop wakeup."""
        if not deliveries:
            return
        loop = self.loop
        if loop is None or loop.is_closed():
            return

        def deliver():
            for aio_queue, item in deliveries:
                aio_queue.put_nowait(item)

        try:
            loop.call_soon_threadsafe(deliver)
        except RuntimeError:
            pass
    
    def _engine_loop(self):
        try:
            torch.cuda.set_device(self.engine.model_runner.rank)
            step = (self.engine.profile_step
                    if self.engine.config.profile else self.engine.step)

            while not self._shutdown:
                self._drain_incoming()
                if self._shutdown:
                    break

                if self.engine.is_finished():
                    self.new_request_event.wait()
                    self.new_request_event.clear()
                    continue

                outputs = step()

                deliveries = []
                self._dispatch_running(deliveries)
                self._dispatch_finished(outputs, deliveries)
                self._push_many(deliveries)
        except BaseException as e:
            self._exc = e
            self._traceback = traceback.format_exc()
            logger.exception("Engine thread crashed")
        finally:
            self._fail_all_requests()

    def _drain_incoming(self):
        while True:
            try:
                request_id, inputs, sampling_params, q = self.incoming.get_nowait()
            except queue.Empty:
                break
            try:
                seq_id = self.engine.add_request(
                    inputs, sampling_params, request_id=request_id)
            except BaseException as e:
                logger.exception("Failed to submit request %s", request_id)
                self._push(q, ("error", f"{type(e).__name__}: {e}"))
                self._push(q, ("finish", "error"))
                self._push(q, None)
                continue
            self.tracker[seq_id] = RequestState(
                request_id=request_id,
                queue=q,
                max_tokens=sampling_params.max_tokens,
            )
            self._cursors[seq_id] = 0

    def _dispatch_running(self, deliveries=None):
        if deliveries is None:
            deliveries = []
            self._dispatch_running(deliveries)
            self._push_many(deliveries)
            return
        for seq in self.engine.scheduler.running:
            seen = self._cursors.get(seq.seq_id, 0)
            num_new = seq.num_completion_tokens - seen
            if num_new <= 0:
                continue
            new = seq.token_ids[seq.num_prompt_tokens + seen:]
            self._cursors[seq.seq_id] = seen + num_new
            state = self.tracker.get(seq.seq_id)
            if state is not None:
                deliveries.append((state.queue, ("delta", new)))

    def _dispatch_finished(self, outputs: list[tuple[int, list[int], int | None]],
                           deliveries=None):
        if deliveries is None:
            deliveries = []
            self._dispatch_finished(outputs, deliveries)
            self._push_many(deliveries)
            return
        for seq_id, token_ids, cached_tokens in outputs:
            state = self.tracker.pop(seq_id, None)
            seen = self._cursors.pop(seq_id, 0)
            if state is None:
                continue
            new = token_ids[seen:]
            if new:
                deliveries.append((state.queue, ("delta", new)))
            if cached_tokens is not None:
                # prefix cache 命中的 prompt token 数,供 API 层填
                # usage.prompt_tokens_details;未开缓存时引擎报 None,不推送
                deliveries.append(
                    (state.queue, ("stats", {"cached_tokens": cached_tokens})))
            reason = "length" if len(token_ids) >= state.max_tokens else "stop"
            deliveries.append((state.queue, ("finish", reason)))
            deliveries.append((state.queue, None))

    def _fail_all_requests(self):
        message = None
        if self._exc is not None:
            message = f"{type(self._exc).__name__}: {self._exc}"
        deliveries = []
        for state in self.tracker.values():
            if message is not None:
                deliveries.append((state.queue, ("error", message)))
            deliveries.append((state.queue, ("finish", "abort")))
            deliveries.append((state.queue, None))
        self._push_many(deliveries)
        self.tracker.clear()
        self._cursors.clear()
