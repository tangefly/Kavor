"""Streaming output: incremental decoding, incremental parsing, OpenAI chunks.

Core invariant: no matter how finely the same text is split into chunks, the
streamed reasoning/content/tool_calls must exactly match non-streaming
``Parser.parse``.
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
from kavor.interface.parser.nemochonk import NemoChonkParser
from kavor.interface.parser.qwen3 import Qwen3Paser


# ---------------------------------------------------------------------------
# Incremental parsing: matches non-streaming results under any chunking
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
    "<tool_call><parameter=path>/tmp</parameter></tool_call>",  # malformed block stays in content
    "a</think>b<tool_call>c</tool_call>d",                        # stray markers
    "结尾是半个标记<thi",                                        # held until end of stream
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
    # Once completed it enters think; the held-back "<thi" never becomes content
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


NEMO_SAMPLES = [
    (
        "[THINK]I need inspect the repo.[/THINK]我会先定位配置。"
        '[TOOL_CALLS]list_files[ARGS]{"path": "/tmp"}'
    ),
    (
        "[THINK]think[/THINK]前文"
        '[TOOL_CALLS]read[ARGS]{"path": "/a"}[TOOL_CALLS]grep[ARGS]{"q": "x"}'
        "后文"
    ),
    "纯文本回答。",
    "[THINK]unclosed reasoning",
    "[TOOL_CALLS]broken no args",                 # malformed block stays in content
    "[TOOL_CALLS]broken[ARGS]{not json",          # malformed args kept at end of stream
]


@pytest.mark.parametrize("text", NEMO_SAMPLES)
@pytest.mark.parametrize("chunk_sizes", [(1,), (2, 3, 5), (7, 1, 11)])
def test_stream_parse_matches_non_stream_nemochonk(text, chunk_sizes):
    expected = NemoChonkParser().parse(text)
    actual = stream_parse(text, chunk_sizes, parser=NemoChonkParser())

    assert actual.reasoning == expected.reasoning
    assert actual.content == expected.content
    assert [(c.function.name, c.function.arguments)
            for c in actual.tool_calls or []] == \
           [(c.function.name, c.function.arguments)
            for c in expected.tool_calls or []]


def test_nemochonk_incomplete_tool_call_is_held_back():
    incremental = IncrementalParser(NemoChonkParser())
    out = incremental.feed("[THINK]想[/THINK]先看目录[TOOL_CALLS]list_files")
    assert out is not None
    assert out.reasoning == "想"
    assert out.content == "先看目录"
    # The incomplete block never leaks as content; it appears once with final args.
    assert incremental.feed('[ARGS]{"path": "/tmp"') is None
    out = incremental.feed("}")
    assert out is not None
    assert out.content == ""
    assert len(out.tool_calls or []) == 1
    assert out.tool_calls[0].function.name == "list_files"
    assert json.loads(out.tool_calls[0].function.arguments) == {"path": "/tmp"}
    assert incremental.finish() is None


# ---------------------------------------------------------------------------
# Incremental decoding: no replacement chars when a multi-byte char spans tokens
# ---------------------------------------------------------------------------

class ByteTokenizer:
    """Each token is a raw byte segment; decode joins them as UTF-8 (byte fallback)."""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=False):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")


def test_incremental_decoder_waits_for_complete_utf8():
    tokenizer = ByteTokenizer([b"hi", b"\xe4", b"\xbd", b"\xa0", b"!"])
    decoder = IncrementalDecoder(tokenizer)

    assert decoder.decode([0]) == "hi"
    assert decoder.decode([1]) == ""      # half a CJK char: hold it back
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
# OpenAI chunks: shape, concatenation, finish_reason, usage
# ---------------------------------------------------------------------------

class CharTokenizer:
    """One token per character; markers in the text get split across tokens."""

    def __init__(self, text):
        self.vocab = dict(enumerate(text))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.vocab[i] for i in ids)


@pytest.fixture
def run_chat_stream():
    def run(text, *, include_usage=False, tokens_per_chunk=3,
            cached_tokens=None, enable_prompt_tokens_details=False):
        tokenizer = CharTokenizer(text)
        ids = list(range(len(text)))
        deltas = [ids[i:i + tokens_per_chunk]
                  for i in range(0, len(ids), tokens_per_chunk)]

        async def collect():
            queue = asyncio.Queue()
            for delta in deltas:
                queue.put_nowait(("delta", delta))
            if cached_tokens is not None:
                queue.put_nowait(("stats", {"cached_tokens": cached_tokens}))
            queue.put_nowait(("finish", "stop"))
            queue.put_nowait(None)
            return [
                chunk async for chunk in stream_chat_completion(
                    queue, tokenizer, Qwen3Paser(), "",
                    request_id="chatcmpl-test", model="m",
                    prompt_tokens=10, include_usage=include_usage,
                    enable_prompt_tokens_details=enable_prompt_tokens_details,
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
    # All chunks of one response must share the same created timestamp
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


def test_chat_stream_usage_prompt_tokens_details(run_chat_stream):
    # 开关打开且引擎报了命中数:usage 里带 prompt_tokens_details.cached_tokens
    chunks = run_chat_stream("abc", include_usage=True, cached_tokens=8,
                             enable_prompt_tokens_details=True)
    assert chunks[-2]["usage"]["prompt_tokens_details"] == {"cached_tokens": 8}


def test_chat_stream_usage_omits_details_when_flag_off(run_chat_stream):
    # 开关关闭:即使引擎报了命中数也不返回该字段
    chunks = run_chat_stream("abc", include_usage=True, cached_tokens=8,
                             enable_prompt_tokens_details=False)
    assert "prompt_tokens_details" not in chunks[-2]["usage"]


def test_chat_stream_usage_omits_details_without_stats(run_chat_stream):
    # 未开缓存/引擎没报 stats:开关打开也不返回该字段(与 vLLM 同语义)
    chunks = run_chat_stream("abc", include_usage=True,
                             enable_prompt_tokens_details=True)
    assert "prompt_tokens_details" not in chunks[-2]["usage"]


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


def test_chat_stream_error_includes_engine_message():
    tokenizer = CharTokenizer("x")

    async def collect():
        queue = asyncio.Queue()
        queue.put_nowait(("error", "ValueError: prompt too long"))
        queue.put_nowait(("finish", "error"))
        queue.put_nowait(None)
        return [chunk async for chunk in stream_chat_completion(
            queue, tokenizer, Qwen3Paser(), "",
            request_id="chatcmpl-test", model="m", prompt_tokens=1,
        )]

    chunks = asyncio.run(collect())
    error = json.loads(chunks[-2][len("data: "):])["error"]
    assert error["message"] == "ValueError: prompt too long"
    assert error["type"] == "invalid_request_error"
    assert chunks[-1] == "data: [DONE]\n\n"


def test_consume_all_surfaces_engine_error():
    from kavor.interface.openai.api_server import APIError, consume_all

    async def collect():
        queue = asyncio.Queue()
        queue.put_nowait(("error", "ValueError: prompt too long"))
        queue.put_nowait(("finish", "error"))
        queue.put_nowait(None)
        return await consume_all(queue)

    with pytest.raises(APIError) as excinfo:
        asyncio.run(collect())
    assert "prompt too long" in excinfo.value.message
    assert excinfo.value.status_code == 400


# ---------------------------------------------------------------------------
# /generate streaming format stays backward compatible
# ---------------------------------------------------------------------------

class SpecialAwareTokenizer:
    """Like a real tokenizer, skips <eos> when skip_special_tokens=True."""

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


class SpecialTokenTokenizer:
    """Like Tekken: many special tokens, including structural markers."""

    def __init__(self, markers):
        self.special_tokens_map = {}
        self.all_special_tokens = list(markers) + [
            f"[SPECIAL_{i}]" for i in range(1000 - len(markers))]
        self.added_tokens_decoder = {}


@pytest.mark.parametrize("text", [
    "[THINK]想[/THINK]前文[TOOL_CALLS]read[ARGS]{\"path\": \"/a\"}后文[SPECIAL_7]",
    "a[THINK]b[THINK]c[/THINK]d[SPECIAL_2]e",
    "<think>想</think>正文<tool_call>{\"name\": \"x\", \"arguments\": {}}</tool_call>[SPECIAL_9]",
    "a</think>b<tool_call>bad</tool_call>c[SPECIAL_3]d",
])
@pytest.mark.parametrize("parser_cls, marks", [
    (NemoChonkParser, ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")),
    (Qwen3Paser, ("<think>", "</think>", "<tool_call>", "</tool_call>")),
])
@pytest.mark.parametrize("chunk_sizes", [(1,), (3, 7, 2)])
def test_stream_parse_with_special_tokens_matches_non_stream(
        text, parser_cls, marks, chunk_sizes):
    parser = parser_cls(SpecialTokenTokenizer(marks))
    expected = parser.parse(text)
    actual = stream_parse(text, chunk_sizes, parser=parser)
    assert actual.reasoning == expected.reasoning
    assert actual.content == expected.content
    assert [(c.function.name, c.function.arguments)
            for c in actual.tool_calls or []] == \
           [(c.function.name, c.function.arguments)
            for c in expected.tool_calls or []]


@pytest.mark.parametrize("parser_cls", [NemoChonkParser, Qwen3Paser])
def test_incremental_feed_does_not_reparse_full_text(parser_cls, monkeypatch):
    parser = parser_cls()
    calls = []
    orig_parse = parser.parse

    def tracked_parse(*args, **kwargs):
        calls.append(1)
        return orig_parse(*args, **kwargs)

    monkeypatch.setattr(parser, "parse", tracked_parse)
    incremental = IncrementalParser(parser)
    text = "hi <think>ok</think> done"
    for ch in text:
        incremental.feed(ch)
    assert calls == []
    incremental.finish()
    assert len(calls) == 1
