"""HTTP 层验证:--enable-prompt-tokens-details 控制 usage.prompt_tokens_details。

用假引擎代替 GPU 引擎:请求队列按 AsyncEngine 的协议预置
("delta" / "stats" / "finish") 消息,覆盖 非流式 与 流式(include_usage) 两条路径。
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from kavor.interface.openai import api_server
from kavor.interface.parser.qwen3 import Qwen3Paser


class FakeTokenizer:
    """纯文本 tokenizer:chat template 拼接 content,字符即 token。"""

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, **kwargs):
        return "".join(m.get("content") or "" for m in messages)

    def __call__(self, prompt, return_tensors="pt"):
        return {"input_ids": torch.tensor([[ord(c) for c in prompt]])}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


class FakeEngine:
    """按 AsyncEngine 的队列协议回放固定输出。"""

    def __init__(self, messages):
        self.model_name = "fake-model"
        self.tokenizer = FakeTokenizer()
        self.processor = None
        self.loop = None
        self.messages = messages

    async def add_request(self, request_id, inputs, sampling_params):
        queue = asyncio.Queue()
        for item in self.messages:
            queue.put_nowait(item)
        queue.put_nowait(None)
        return queue

    def is_alive(self):
        return True

    def exit(self):
        pass


def make_args(enable_prompt_tokens_details):
    return SimpleNamespace(
        model="fake-model",
        temperature=0.0,
        max_model_len=4096,
        enable_prompt_tokens_details=enable_prompt_tokens_details,
    )


# 引擎输出:两个 token 的 completion;cached_tokens 为 None 时不推 stats
def completion(cached_tokens):
    messages = [("delta", [ord("h"), ord("i")])]
    if cached_tokens is not None:
        messages.append(("stats", {"cached_tokens": cached_tokens}))
    messages.append(("finish", "stop"))
    return messages


@pytest.fixture
def make_client(monkeypatch):
    # get_paser 要读模型目录的 config.json,测试里固定成 Qwen3 parser
    monkeypatch.setattr(
        api_server, "get_paser", lambda model, tokenizer=None: Qwen3Paser())

    def _make(cached_tokens, *, enable):
        engine = FakeEngine(completion(cached_tokens))
        app = api_server.build_app(make_args(enable), engine)
        return TestClient(app)

    return _make


def chat_body(**overrides):
    body = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": "hi"}],
    }
    body.update(overrides)
    return body


def read_sse(response):
    chunks = []
    for line in response.iter_lines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):]
        chunks.append("[DONE]" if data == "[DONE]" else json.loads(data))
    return chunks


# ---------------------------------------------------------------------------
# 非流式 /v1/chat/completions
# ---------------------------------------------------------------------------

def test_non_stream_usage_includes_cached_tokens(make_client):
    with make_client(6, enable=True) as client:
        body = client.post("/v1/chat/completions", json=chat_body()).json()

    usage = body["usage"]
    assert usage["prompt_tokens"] == len("hi")
    assert usage["prompt_tokens_details"] == {"cached_tokens": 6}


def test_non_stream_usage_omits_details_when_flag_off(make_client):
    with make_client(6, enable=False) as client:
        body = client.post("/v1/chat/completions", json=chat_body()).json()

    assert body["usage"]["prompt_tokens_details"] is None


def test_non_stream_usage_omits_details_when_cache_disabled(make_client):
    # --disable-cache 时引擎不推 stats:开关打开也不返回命中数
    with make_client(None, enable=True) as client:
        body = client.post("/v1/chat/completions", json=chat_body()).json()

    assert body["usage"]["prompt_tokens_details"] is None


# ---------------------------------------------------------------------------
# 流式 /v1/chat/completions(stream_options.include_usage)
# ---------------------------------------------------------------------------

def stream_body():
    return chat_body(stream=True, stream_options={"include_usage": True})


def test_stream_usage_includes_cached_tokens(make_client):
    with make_client(6, enable=True) as client:
        chunks = read_sse(client.post("/v1/chat/completions", json=stream_body()))

    usage_chunk = chunks[-2]
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["prompt_tokens_details"] == {"cached_tokens": 6}
    assert chunks[-1] == "[DONE]"


def test_stream_usage_omits_details_when_flag_off(make_client):
    with make_client(6, enable=False) as client:
        chunks = read_sse(client.post("/v1/chat/completions", json=stream_body()))

    assert "prompt_tokens_details" not in chunks[-2]["usage"]


def test_stream_usage_omits_details_when_cache_disabled(make_client):
    with make_client(None, enable=True) as client:
        chunks = read_sse(client.post("/v1/chat/completions", json=stream_body()))

    assert "prompt_tokens_details" not in chunks[-2]["usage"]