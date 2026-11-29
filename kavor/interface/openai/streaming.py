"""OpenAI 兼容的流式输出。

引擎按 step 把新 token 推到 ``asyncio.Queue``,这里负责三件事:

1. token -> 文本的增量解码(``IncrementalDecoder``);
2. 文本 -> reasoning/content/tool_calls 的增量切分(``IncrementalParser``);
3. 序列化成 SSE(``data: {...}\\n\\n``),最后以 ``data: [DONE]`` 收尾。

``/v1/chat/completions`` 用标准的 ``chat.completion.chunk``;
``/generate`` 保持原来的 ``{"text": ...}`` 自定义格式。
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
)

# 反向代理(nginx)默认会攒够缓冲区再转发,这两个头关掉它的缓存/缓冲
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _sse(data: str) -> str:
    return f"data: {data}\n\n"


def _json_sse(payload: dict) -> str:
    return _sse(json.dumps(payload, ensure_ascii=False))


class IncrementalDecoder:
    """把逐批到达的 token 增量解码成文本。

    不能只 decode 新 token:byte-level BPE 的一个多字节字符会拆成几个 token,
    单独解码前几个 token 得到的是替换符;空格清理也可能依赖前文。
    整段重解码又太浪费,所以只解码 ``[prefix_offset:]`` 这一小段,
    并用 ``[prefix_offset:read_offset]`` 的解码结果做前缀对齐。
    窗口以 U+FFFD 结尾说明字符还没收全,等下一批 token。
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
        """流结束:把因为字符没收全而压住的尾巴也吐出来(截断的字节就是 U+FFFD)。"""
        prefix_text = self._decode_window(self.prefix_offset, self.read_offset)
        text = self._decode_window(self.prefix_offset, len(self.token_ids))
        self.prefix_offset = self.read_offset = len(self.token_ids)
        return text[len(prefix_text):] if len(text) > len(prefix_text) else ""

    def _decode_window(self, start: int, end: int) -> str:
        return self.tokenizer.decode(
            self.token_ids[start:end],
            skip_special_tokens=self.skip_special_tokens)


class ChunkWriter:
    """把增量内容序列化成 ``chat.completion.chunk`` 的 SSE 行。"""

    def __init__(self, request_id: str, model: str):
        self.request_id = request_id
        self.model = model
        self.created = int(time.time())

    def delta(self, delta: DeltaMessage) -> str:
        return self._dump([StreamChoice(index=0, delta=delta)])

    def finish(self, finish_reason: str) -> str:
        return self._dump([
            StreamChoice(index=0, delta=DeltaMessage(), finish_reason=finish_reason)
        ])

    def usage(self, usage: Usage) -> str:
        # OpenAI 约定:include_usage 时在 [DONE] 前多发一个 choices 为空的块
        return self._dump([], usage=usage)

    def _dump(self, choices: list[StreamChoice],
              usage: Usage | None = None) -> str:
        chunk = ChatCompletionChunk(
            id=self.request_id,
            created=self.created,
            model=self.model,
            choices=choices,
            usage=usage,
        )
        return _json_sse(chunk.model_dump(exclude_none=True))


def _render(writer: ChunkWriter, parsed: ParsedOutput | None,
            tool_call_offset: int) -> tuple[list[str], int]:
    """把一次增量解析结果转成若干 chunk,并推进 tool_call 的下标。"""
    if parsed is None:
        return [], tool_call_offset

    chunks = []
    if parsed.reasoning:
        chunks.append(writer.delta(DeltaMessage(reasoning_content=parsed.reasoning)))
    if parsed.content:
        chunks.append(writer.delta(DeltaMessage(content=parsed.content)))
    for call in parsed.tool_calls or []:
        chunks.append(writer.delta(DeltaMessage(tool_calls=[DeltaToolCall(
            index=tool_call_offset,
            id=call.id,
            type="function",
            function=DeltaFunctionCall(
                name=call.function.name,
                arguments=call.function.arguments,
            ),
        )])))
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
):
    """``/v1/chat/completions`` 的 ``stream=true`` 分支。

    队列协议来自 AsyncEngine:``("delta", [token_id, ...])`` /
    ``("finish", reason)`` / ``None``(结束)。
    """
    writer = ChunkWriter(request_id, model)
    decoder = IncrementalDecoder(tokenizer)
    incremental = IncrementalParser(parser, prompt)

    completion_tokens = 0
    finish_reason = "stop"
    tool_call_offset = 0

    # 先发 role:客户端收到第一块就能渲染 assistant 占位
    yield writer.delta(DeltaMessage(role="assistant", content=""))

    while True:
        item = await queue.get()
        if item is None:
            break
        kind, payload = item
        if kind == "delta":
            completion_tokens += len(payload)
            text = decoder.decode(payload)
            if not text:
                continue
            chunks, tool_call_offset = _render(
                writer, incremental.feed(text), tool_call_offset)
            for chunk in chunks:
                yield chunk
        elif kind == "finish":
            finish_reason = payload

    # 收尾:解码器和解析器里都可能还压着最后几个字节/标记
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
        # 流已经开始,HTTP 状态码改不了了;OpenAI 生态里用一条 error data 收尾
        yield _json_sse({"error": {
            "message": f"generation {finish_reason}",
            "type": "server_error",
            "code": finish_reason,
        }})
        yield _sse("[DONE]")
        return

    if tool_call_offset:
        # 和 non-stream 的返回保持一致:只要解析出工具调用就以 tool_calls 结束
        finish_reason = "tool_calls"

    yield writer.finish(finish_reason)
    if include_usage:
        yield writer.usage(Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ))
    yield _sse("[DONE]")


async def stream_generate(queue: asyncio.Queue, tokenizer):
    """``/generate`` 的 ``stream=true`` 分支,保持原有 ``{"text": ...}`` 格式。"""
    # /generate 不经过 Parser,没有剥特殊 token 的步骤,解码时直接跳过
    decoder = IncrementalDecoder(tokenizer, skip_special_tokens=True)
    finish_reason = "stop"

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

    tail = decoder.flush()
    if tail:
        yield _json_sse({"text": tail})
    yield _json_sse({"finish_reason": finish_reason})
    yield _sse("[DONE]")
