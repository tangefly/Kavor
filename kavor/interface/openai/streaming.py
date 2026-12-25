"""OpenAI-compatible streaming output.

The engine pushes newly generated tokens per step into an ``asyncio.Queue``.
This module is responsible for three things:

1. incrementally decoding tokens into text (``IncrementalDecoder``);
2. incrementally splitting text into reasoning/content/tool_calls
   (``IncrementalParser``);
3. serializing SSE lines (``data: {...}\\n\\n``), terminated by ``data: [DONE]``.

``/v1/chat/completions`` emits standard ``chat.completion.chunk`` objects;
``/generate`` keeps its original ``{"text": ...}`` format.
"""

import asyncio
import json
import time

from kavor.interface.parser.base import IncrementalParser, ParsedOutput

from .response import (
    ChatCompletionChunk,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    StreamChoice,
    Usage,
    make_prompt_tokens_details,
)

# Reverse proxies such as nginx buffer responses until they fill up by default;
# these headers disable caching and buffering.
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _sse(data: str) -> str:
    return f"data: {data}\n\n"


def _json_sse(payload: dict) -> str:
    return _sse(json.dumps(payload, ensure_ascii=False))


class IncrementalDecoder:
    """Incrementally decode batches of tokens into text.

    Decoding only the new tokens is not enough: byte-level BPE can split one
    multi-byte character across several tokens (decoding a prefix yields
    U+FFFD), and space cleanup may depend on the preceding context. Re-decoding
    the whole history is wasteful, so only the ``[prefix_offset:]`` window is
    decoded and aligned against the decode of ``[prefix_offset:read_offset]``.
    A window ending in U+FFFD means the character is not complete yet; wait for
    the next batch of tokens.
    """

    def __init__(self, tokenizer, skip_special_tokens: bool = False):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.token_ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0

    def decode(self, token_ids: list[int]) -> str:
        self.token_ids.extend(token_ids)
        prefix_text = self._decode_window(self.prefix_offset, self.read_offset)
        text = self._decode_window(self.prefix_offset, len(self.token_ids))
        if len(text) <= len(prefix_text) or text[-1] == chr(0xFFFD):
            return ""
        self.prefix_offset, self.read_offset = self.read_offset, len(self.token_ids)
        return text[len(prefix_text):]

    def flush(self) -> str:
        """End of stream: emit the tail held back for an incomplete character
        (truncated bytes remain U+FFFD)."""
        prefix_text = self._decode_window(self.prefix_offset, self.read_offset)
        text = self._decode_window(self.prefix_offset, len(self.token_ids))
        self.prefix_offset = self.read_offset = len(self.token_ids)
        return text[len(prefix_text):] if len(text) > len(prefix_text) else ""

    def _decode_window(self, start: int, end: int) -> str:
        return self.tokenizer.decode(
            self.token_ids[start:end],
            skip_special_tokens=self.skip_special_tokens)


class ChunkWriter:
    """Serialize incremental content into ``chat.completion.chunk`` SSE lines.

    Builds the small JSON envelopes directly instead of constructing and
    validating Pydantic models for every token delta.
    """

    def __init__(self, request_id: str, model: str):
        self.request_id = request_id
        self.model = model
        self.created = int(time.time())
        self._base = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": model,
        }

    def delta(self, delta: DeltaMessage) -> str:
        return _json_sse({**self._base, "choices": [{
            "index": 0, "delta": delta.model_dump(exclude_none=True)}]})

    def delta_dict(self, delta: dict) -> str:
        return _json_sse({**self._base, "choices": [
            {"index": 0, "delta": delta}]})

    def finish(self, finish_reason: str) -> str:
        return _json_sse({**self._base, "choices": [{
            "index": 0, "delta": {}, "finish_reason": finish_reason}]})

    def usage(self, usage: Usage) -> str:
        # OpenAI convention: with include_usage, send one extra chunk with
        # empty choices before [DONE].
        return _json_sse({**self._base, "choices": [],
                          "usage": usage.model_dump(exclude_none=True)})

    def usage_dict(self, usage: dict) -> str:
        return _json_sse({**self._base, "choices": [], "usage": usage})


def _render(writer: ChunkWriter, parsed: ParsedOutput | None,
            tool_call_offset: int) -> tuple[list[str], int]:
    """Turn one incremental parse result into chunks and advance the tool_call index."""
    if parsed is None:
        return [], tool_call_offset

    chunks = []
    if parsed.reasoning:
        chunks.append(writer.delta_dict({"reasoning_content": parsed.reasoning}))
    if parsed.content:
        chunks.append(writer.delta_dict({"content": parsed.content}))
    for call in parsed.tool_calls or []:
        chunks.append(writer.delta_dict({"tool_calls": [{
            "index": tool_call_offset,
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.function.name,
                "arguments": call.function.arguments,
            },
        }]}))
        tool_call_offset += 1
    return chunks, tool_call_offset


async def stream_chat_completion(
    queue: asyncio.Queue,
    tokenizer,
    parser,
    prompt: str,
    *,
    request_id: str,
    model: str,
    prompt_tokens: int,
    include_usage: bool = False,
    enable_prompt_tokens_details: bool = False,
):
    """``stream=true`` branch of ``/v1/chat/completions``.

    Queue protocol from AsyncEngine: ``("delta", [token_id, ...])`` /
    ``("stats", {"cached_tokens": n})`` / ``("finish", reason)`` /
    ``("error", message)`` / ``None`` (end).
    """
    writer = ChunkWriter(request_id, model)
    decoder = IncrementalDecoder(tokenizer)
    incremental = IncrementalParser(parser, prompt)

    completion_tokens = 0
    finish_reason = "stop"
    error_message: str | None = None
    tool_call_offset = 0
    cached_tokens: int | None = None

    # Send the role first so the client can render an assistant placeholder
    # immediately.
    yield writer.delta_dict({"role": "assistant", "content": ""})

    # Coalesce deltas that are already queued: if the engine outpaces
    # parsing/network, one decode + parse pass covers several tokens instead
    # of re-entering the event loop for every token. The first token is still
    # yielded as soon as the queue is empty (no added latency).
    max_batch_tokens = 64
    while True:
        item = await queue.get()
        if item is None:
            break
        pending_tokens: list[int] = []
        end_of_stream = False
        while True:
            if item is None:
                end_of_stream = True
                break
            kind, payload = item
            if kind == "delta":
                pending_tokens.extend(payload)
                if len(pending_tokens) >= max_batch_tokens:
                    break
            elif kind == "stats":
                cached_tokens = payload.get("cached_tokens")
            elif kind == "finish":
                finish_reason = payload
            elif kind == "error":
                error_message = payload
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        if pending_tokens:
            completion_tokens += len(pending_tokens)
            text = decoder.decode(pending_tokens)
            if text:
                chunks, tool_call_offset = _render(
                    writer, incremental.feed(text), tool_call_offset)
                for chunk in chunks:
                    yield chunk
        if end_of_stream:
            break

    # Drain the tail: the decoder and the parser may still hold the last bytes
    # or markers.
    tail = decoder.flush()
    chunks, tool_call_offset = _render(
        writer, incremental.feed(tail) if tail else None, tool_call_offset)
    for chunk in chunks:
        yield chunk
    chunks, tool_call_offset = _render(
        writer, incremental.finish(), tool_call_offset)
    for chunk in chunks:
        yield chunk

    if finish_reason in ("abort", "error"):
        # The stream has already started, so the HTTP status cannot change;
        # emit an error data line, following the OpenAI ecosystem convention.
        yield _json_sse({"error": {
            "message": error_message or f"generation {finish_reason}",
            "type": "server_error" if finish_reason == "abort" else "invalid_request_error",
            "code": finish_reason,
        }})
        yield _sse("[DONE]")
        return

    if tool_call_offset:
        # Match the non-stream response: a parsed tool call ends the turn with
        # finish_reason=tool_calls.
        finish_reason = "tool_calls"

    yield writer.finish(finish_reason)
    if include_usage:
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        details = make_prompt_tokens_details(
            enable_prompt_tokens_details, cached_tokens)
        if details is not None:
            usage["prompt_tokens_details"] = details.model_dump(exclude_none=True)
        yield writer.usage_dict(usage)
    yield _sse("[DONE]")


async def stream_generate(queue: asyncio.Queue, tokenizer):
    """``stream=true`` branch of ``/generate``; keeps the original ``{"text": ...}`` format."""
    # /generate does not go through Parser, so there is no special-token
    # stripping step; skip them during decoding instead.
    decoder = IncrementalDecoder(tokenizer, skip_special_tokens=True)
    finish_reason = "stop"
    error_message: str | None = None

    while True:
        item = await queue.get()
        if item is None:
            break
        kind, payload = item
        if kind == "delta":
            text = decoder.decode(payload)
            if text:
                yield _json_sse({"text": text})
        elif kind == "finish":
            finish_reason = payload
        elif kind == "error":
            error_message = payload

    tail = decoder.flush()
    if tail:
        yield _json_sse({"text": tail})
    if error_message is not None:
        yield _json_sse({"error": error_message})
    yield _json_sse({"finish_reason": finish_reason})
    yield _sse("[DONE]")
