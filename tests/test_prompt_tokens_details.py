"""--enable-prompt-tokens-details:CLI 参数、队列 stats 消息、usage 组装。

与 vLLM 同语义:开关打开且引擎报了 prefix cache 命中数时,
usage.prompt_tokens_details.cached_tokens 才出现在响应里。
"""

import argparse
import asyncio

from kavor.interface.cli import add_server_args
from kavor.interface.openai.response import (
    PromptTokenUsageInfo,
    Usage,
    make_prompt_tokens_details,
)


# ---------------------------------------------------------------------------
# CLI 参数
# ---------------------------------------------------------------------------

def parse(argv):
    parser = argparse.ArgumentParser()
    add_server_args(parser)
    return parser.parse_args(argv)


def test_cli_flag_defaults_to_off():
    assert parse(["model"]).enable_prompt_tokens_details is False


def test_cli_flag_can_be_enabled():
    args = parse(["model", "--enable-prompt-tokens-details"])
    assert args.enable_prompt_tokens_details is True


# ---------------------------------------------------------------------------
# make_prompt_tokens_details:开关 + 命中数共同决定
# ---------------------------------------------------------------------------

def test_details_built_when_enabled_and_reported():
    details = make_prompt_tokens_details(True, 64)
    assert isinstance(details, PromptTokenUsageInfo)
    assert details.cached_tokens == 64


def test_details_omitted_when_disabled():
    assert make_prompt_tokens_details(False, 64) is None


def test_details_omitted_when_cache_disabled():
    # 引擎未开 prefix cache 时报 None:即使开关打开也不返回该字段
    assert make_prompt_tokens_details(True, None) is None


def test_usage_serialization_drops_none_details():
    # 流式 chunk 用 exclude_none 序列化:未开启时字段整体消失
    usage = Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    assert "prompt_tokens_details" not in usage.model_dump(exclude_none=True)
    usage.prompt_tokens_details = PromptTokenUsageInfo(cached_tokens=1)
    assert usage.model_dump(exclude_none=True)["prompt_tokens_details"] == {
        "cached_tokens": 1}


# ---------------------------------------------------------------------------
# consume_all:解析引擎的 ("stats", ...) 消息
# ---------------------------------------------------------------------------

def test_consume_all_returns_cached_tokens():
    from kavor.interface.openai.api_server import consume_all

    async def collect():
        queue = asyncio.Queue()
        queue.put_nowait(("delta", [1, 2]))
        queue.put_nowait(("stats", {"cached_tokens": 64}))
        queue.put_nowait(("finish", "stop"))
        queue.put_nowait(None)
        return await consume_all(queue)

    token_ids, finish_reason, cached_tokens = asyncio.run(collect())
    assert token_ids == [1, 2]
    assert finish_reason == "stop"
    assert cached_tokens == 64


def test_consume_all_without_stats_returns_none():
    from kavor.interface.openai.api_server import consume_all

    async def collect():
        queue = asyncio.Queue()
        queue.put_nowait(("delta", [1]))
        queue.put_nowait(("finish", "stop"))
        queue.put_nowait(None)
        return await consume_all(queue)

    _, _, cached_tokens = asyncio.run(collect())
    assert cached_tokens is None