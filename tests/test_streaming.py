"""流式输出:增量解码、增量解析、OpenAI chunk 序列化。

核心不变量:同一段文本无论切成多碎的块喂进去,流式拼出来的
reasoning/content/tool_calls 都要和非流式 ``Parser.parse`` 完全一致。
"""

import asyncio
import json

import pytest

from kavor.interface.openai.streaming import (
    IncrementalDecoder,
    stream_chat_completion,
    stream_generate,
)
from kavor.interface.parser.base import IncrementalParser, ParsedOutput
from kavor.interface.parser.qwen3 import Qwen3Paser


# ---------------------------------------------------------------------------
# 增量解析:任意切分下与非流式结果一致
# ---------------------------------------------------------------------------

def stream_parse(text, chunk_sizes, prompt="", parser=None):
    parser = parser or Qwen3Paser()
    incremental = IncrementalParser(parser, prompt)
    reasoning, content, tool_calls = "", "", []

    def accumulate(parsed):
        nonlocal reasoning, content
        if parsed is None:
            return
        reasoning += parsed.reasoning or ""
        content += parsed.content
        tool_calls.extend(parsed.tool_calls or [])

    pos, i = 0, 0
    while pos < len(text):
        size = chunk_sizes[i % len(chunk_sizes)]
        accumulate(incremental.feed(text[pos:pos + size]))
        pos += size
        i += 1
    accumulate(incremental.finish())
    return ParsedOutput(
        reasoning=reasoning or None,
        content=content,
        tool_calls=tool_calls or None,
    )


SAMPLES = [
    "简单的一句话。",
    "<think>\n先想一想。\n</think>\n答案是 42。",
    '正文<tool_call>{"name": "list_files", "arguments": {"path": "/tmp"}}</tool_call>收尾',
    (
        "<think>\n列目录。\n</think>\n"
        "<tool_call><function=run_command>"
        "<parameter=command>\ncd /tmp\n  ls -la\n</parameter>"
        "</function></tool_call>"
    ),
    "<tool_call><parameter=path>/tmp</parameter></tool_call>",  # 畸形块留正文
    "a</think>b<tool_call>c</tool_call>d",                        # 游离标记
    "结尾是半个标记<thi",                                        # 流结束时才收尾
]


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("chunk_sizes", [(1,), (2, 3, 5), (7, 1, 11)])
def test_stream_parse_matches_non_stream(text, chunk_sizes):
    expected = Qwen3Paser().parse(text)
    actual = stream_parse(text, chunk_sizes)

    assert actual.reasoning == expected.reasoning
    assert actual.content == expected.content
    assert [(c.function.name, c.function.arguments)
            for c in actual.tool_calls or []] == \
           [(c.function.name, c.function.arguments)
            for c in expected.tool_calls or []]


def test_partial_marker_is_not_emitted_as_content():
    incremental = IncrementalParser(Qwen3Paser())
    out = incremental.feed("你好<thi")
    assert out is not None
    assert out.content == "你好"
    # 补全后进入 think,之前压住的 "<thi" 不会变成正文
    out = incremental.feed("nk>思考</think>")
    assert out.reasoning == "思考"
    assert out.content == ""


def test_tool_call_only_appears_when_block_closes():
    incremental = IncrementalParser(Qwen3Paser())
    assert incremental.feed("<tool_call>{\"name\": \"x\"") is None
    out = incremental.feed(', "arguments": {}}</tool_call>')
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "x"


def test_prompt_already_in_think_state():
    incremental = IncrementalParser(Qwen3Paser(), prompt="<|im_start|>assistant\n<think>")
    out = incremental.feed("思考中")
    assert out.reasoning == "思考中"


# ---------------------------------------------------------------------------
# 增量解码:多字节字符被拆到多个 token 时不能吐替换符
# ---------------------------------------------------------------------------

class ByteTokenizer:
    """每个 token 是一段原始字节,decode 按 UTF-8 拼接(模拟 byte-fallback)。"""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=False):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")


def test_incremental_decoder_waits_for_complete_utf8():
    tokenizer = ByteTokenizer([b"hi", b"\xe4", b"\xbd", b"\xa0", b"!"])
    decoder = IncrementalDecoder(tokenizer)

    assert decoder.decode([0]) == "hi"
    assert decoder.decode([1]) == ""      # 半个汉字,先压住
    assert decoder.decode([2]) == ""
    assert decoder.decode([3]) == "你"
    assert decoder.decode([4]) == "!"
    assert decoder.flush() == ""


def test_incremental_decoder_flush_emits_truncated_tail():
    tokenizer = ByteTokenizer([b"hi", b"\xe4"])
    decoder = IncrementalDecoder(tokenizer)
    assert decoder.decode([0]) == "hi"
    assert decoder.decode([1]) == ""
    assert decoder.flush() == "�"
    assert decoder.flush() == ""


# ---------------------------------------------------------------------------
# OpenAI chunk:形状、拼接、finish_reason、usage
# ---------------------------------------------------------------------------

class CharTokenizer:
    """一个 token 一个字符;文本里的标记会被拆到多个 token。"""

    def __init__(self, text):
        self.vocab = dict(enumerate(text))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.vocab[i] for i in ids)


@pytest.fixture
def run_chat_stream():
    def run(text, *, include_usage=False, tokens_per_chunk=3):
        tokenizer = CharTokenizer(text)
        ids = list(range(len(text)))
        deltas = [ids[i:i + tokens_per_chunk]
                  for i in range(0, len(ids), tokens_per_chunk)]

        async def collect():
            queue = asyncio.Queue()
            for delta in deltas:
                queue.put_nowait(("delta", delta))
            queue.put_nowait(("finish", "stop"))
            queue.put_nowait(None)
            return [
                chunk async for chunk in stream_chat_completion(
                    queue, tokenizer, Qwen3Paser(), "",
                    request_id="chatcmpl-test", model="m",
                    prompt_tokens=10, include_usage=include_usage,
                )
            ]

        return [json.loads(line[len("data: "):]) if line != "data: [DONE]\n\n"
                else "[DONE]" for line in asyncio.run(collect())]

    return run


def test_chat_stream_content_chunks(run_chat_stream):
    chunks = run_chat_stream("你好，世界")

    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert all(c["object"] == "chat.completion.chunk" for c in chunks[:-1])
    assert all(c["id"] == "chatcmpl-test" for c in chunks[:-1])
    # 同一批 chunk 的 created 必须一致
    assert len({c["created"] for c in chunks[:-1]}) == 1

    text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks[:-1] if c["choices"])
    assert text == "你好，世界"

    finish = chunks[-2]["choices"][0]
    assert finish["delta"] == {}
    assert finish["finish_reason"] == "stop"
    assert chunks[-1] == "[DONE]"


def test_chat_stream_reasoning_and_content(run_chat_stream):
    chunks = run_chat_stream("<think>思考</think>答案")

    reasoning = "".join(
        c["choices"][0]["delta"].get("reasoning_content", "")
        for c in chunks[:-1] if c["choices"])
    content = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks[:-1] if c["choices"])
    assert reasoning == "思考"
    assert content == "答案"


def test_chat_stream_tool_call(run_chat_stream):
    chunks = run_chat_stream(
        '<tool_call>{"name": "list_files", "arguments": {"path": "/tmp"}}</tool_call>')

    calls = [tc for c in chunks[:-1] if c["choices"]
             for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert len(calls) == 1
    call = calls[0]
    assert call["index"] == 0
    assert call["id"].startswith("call_")
    assert call["function"]["name"] == "list_files"
    assert json.loads(call["function"]["arguments"]) == {"path": "/tmp"}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_chat_stream_include_usage(run_chat_stream):
    chunks = run_chat_stream("abc", include_usage=True)

    usage_chunk = chunks[-2]
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"] == {
        "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
    }
    assert chunks[-1] == "[DONE]"


def test_chat_stream_abort_is_reported_as_error():
    tokenizer = CharTokenizer("x")

    async def collect():
        queue = asyncio.Queue()
        queue.put_nowait(("finish", "abort"))
        queue.put_nowait(None)
        return [chunk async for chunk in stream_chat_completion(
            queue, tokenizer, Qwen3Paser(), "",
            request_id="chatcmpl-test", model="m", prompt_tokens=1,
        )]

    chunks = asyncio.run(collect())
    assert json.loads(chunks[-2][len("data: "):])["error"]["code"] == "abort"
    assert chunks[-1] == "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# /generate 的流式格式保持兼容
# ---------------------------------------------------------------------------

class SpecialAwareTokenizer:
    """像真实 tokenizer 一样,skip_special_tokens=True 时跳过 <eos>。"""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=False):
        return "".join(
            "" if skip_special_tokens and self.pieces[i] == "<eos>" else self.pieces[i]
            for i in ids
        )


def test_generate_stream_keeps_custom_format():
    tokenizer = CharTokenizer("hello")

    async def collect():
        queue = asyncio.Queue()
        queue.put_nowait(("delta", [0, 1]))
        queue.put_nowait(("delta", [2, 3, 4]))
        queue.put_nowait(("finish", "length"))
        queue.put_nowait(None)
        return [chunk async for chunk in stream_generate(queue, tokenizer)]

    chunks = asyncio.run(collect())
    assert json.loads(chunks[0][len("data: "):]) == {"text": "he"}
    assert json.loads(chunks[1][len("data: "):]) == {"text": "llo"}
    assert json.loads(chunks[2][len("data: "):]) == {"finish_reason": "length"}
    assert chunks[3] == "data: [DONE]\n\n"


def test_generate_stream_skips_special_tokens():
    tokenizer = SpecialAwareTokenizer(["a", "<eos>", "b"])

    async def collect():
        queue = asyncio.Queue()
        queue.put_nowait(("delta", [0]))
        queue.put_nowait(("delta", [1]))
        queue.put_nowait(("delta", [2]))
        queue.put_nowait(("finish", "stop"))
        queue.put_nowait(None)
        return [chunk async for chunk in stream_generate(queue, tokenizer)]

    texts = [json.loads(chunk[len("data: "):]).get("text")
             for chunk in asyncio.run(collect())[:-2]]
    assert "".join(text for text in texts if text) == "ab"
