"""工具调用解析与 OpenAI 消息归一化。

Qwen3 用 <tool_call>{"name": …}</tool_call>,Qwen3.5 / Qwen3-Coder 用
<tool_call><function=…><parameter=…>…</parameter></function></tool_call>;
两种都要能从同一段输出里正确切出 tool_calls。
"""

import json

import pytest

from kavor.interface.openai.api_server import normalize_tool_calls, to_template_message
from kavor.interface.openai.request import ChatMessage
from kavor.interface.parser.qwen3 import Qwen3Paser
from kavor.interface.parser.qwen3_5 import Qwen3_5Paser


def parse(text, parser=None):
    return (parser or Qwen3Paser()).parse(text)


# ---------------------------------------------------------------------------
# JSON 格式(Qwen3)
# ---------------------------------------------------------------------------

def test_json_tool_call():
    text = '<tool_call>\n{"name": "list_files", "arguments": {"path": "/tmp"}}\n</tool_call>'
    out = parse(text)
    assert out.content == ""
    assert len(out.tool_calls) == 1
    call = out.tool_calls[0]
    assert call.function.name == "list_files"
    assert json.loads(call.function.arguments) == {"path": "/tmp"}


def test_json_tool_call_with_string_arguments():
    text = '<tool_call>{"name": "grep", "arguments": "{\\"pattern\\": \\"TODO\\"}"}</tool_call>'
    out = parse(text)
    assert out.tool_calls[0].function.arguments == '{"pattern": "TODO"}'


def test_json_with_text_around_tool_call():
    text = (
        "我先看看目录。\n"
        '<tool_call>{"name": "list_files", "arguments": {"path": "/tmp"}}</tool_call>\n'
        "然后继续。"
    )
    out = parse(text)
    assert out.content.strip() == "我先看看目录。\n\n然后继续。".strip()
    assert out.tool_calls[0].function.name == "list_files"


# ---------------------------------------------------------------------------
# XML 格式(Qwen3.5 / Qwen3-Coder)
# ---------------------------------------------------------------------------

def test_xml_tool_call():
    text = (
        "<tool_call>\n"
        "<function=list_files>\n"
        "<parameter=path>\n"
        "/tmp\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    out = parse(text)
    assert out.content == ""
    assert len(out.tool_calls) == 1
    call = out.tool_calls[0]
    assert call.function.name == "list_files"
    assert json.loads(call.function.arguments) == {"path": "/tmp"}


def test_xml_tool_call_is_available_on_qwen3_5_parser():
    text = "<tool_call><function=read_file><parameter=path>/etc/hosts</parameter></function></tool_call>"
    out = parse(text, Qwen3_5Paser())
    assert out.tool_calls[0].function.name == "read_file"
    assert json.loads(out.tool_calls[0].function.arguments) == {"path": "/etc/hosts"}


def test_xml_parameter_types_are_restored():
    text = (
        "<tool_call><function=search>"
        "<parameter=limit>100</parameter>"
        "<parameter=fuzzy>true</parameter>"
        "<parameter=filter>{\"lang\": \"zh\"}</parameter>"
        "<parameter=tags>[\"a\", \"b\"]</parameter>"
        "<parameter=query>hello world</parameter>"
        "</function></tool_call>"
    )
    args = json.loads(parse(text).tool_calls[0].function.arguments)
    assert args == {
        "limit": 100,
        "fuzzy": True,
        "filter": {"lang": "zh"},
        "tags": ["a", "b"],
        "query": "hello world",
    }


def test_xml_multiline_parameter_keeps_inner_whitespace():
    text = (
        "<tool_call><function=run_command><parameter=command>\n"
        "cd /tmp\n"
        "  ls -la\n"
        "</parameter></function></tool_call>"
    )
    args = json.loads(parse(text).tool_calls[0].function.arguments)
    assert args["command"] == "cd /tmp\n  ls -la"


def test_xml_think_then_tool_call():
    text = (
        "<think>\n先列出目录。\n</think>\n"
        "<tool_call><function=list_files><parameter=path>/tmp</parameter></function></tool_call>"
    )
    out = parse(text)
    assert out.reasoning == "先列出目录。"
    assert out.content == ""
    assert out.tool_calls[0].function.name == "list_files"


def test_invalid_xml_block_stays_in_content():
    # 没有 <function=…> 的畸形块不应该吞掉,应作为正文返回
    text = "<tool_call><parameter=path>/tmp</parameter></tool_call>"
    out = parse(text)
    assert out.tool_calls is None
    assert "<parameter=path>" in out.content


# ---------------------------------------------------------------------------
# 历史消息归一化:Kavor 的 chat template 需要 arguments 是 mapping
# ---------------------------------------------------------------------------

def test_openai_tool_call_arguments_string_is_parsed():
    calls = [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "list_files", "arguments": '{"path": "/tmp"}'},
    }]
    normalized = normalize_tool_calls(calls)
    assert normalized[0]["function"]["arguments"] == {"path": "/tmp"}
    # 原始请求不被修改
    assert calls[0]["function"]["arguments"] == '{"path": "/tmp"}'


def test_openai_tool_call_arguments_dict_is_kept():
    calls = [{"function": {"name": "x", "arguments": {"a": 1}}}]
    assert normalize_tool_calls(calls)[0]["function"]["arguments"] == {"a": 1}


def test_openai_tool_call_empty_arguments_becomes_empty_dict():
    calls = [{"function": {"name": "job_list", "arguments": ""}}]
    assert normalize_tool_calls(calls)[0]["function"]["arguments"] == {}


def test_to_template_message_keeps_history_fields():
    assistant = ChatMessage(
        role="assistant",
        content=None,
        reasoning_content="想一想",
        tool_calls=[{
            "id": "call_1",
            "type": "function",
            "function": {"name": "list_files", "arguments": '{"path": "/tmp"}'},
        }],
    )
    msg = to_template_message(assistant)
    assert msg["reasoning_content"] == "想一想"
    assert msg["tool_calls"][0]["function"]["arguments"] == {"path": "/tmp"}

    tool = ChatMessage(role="tool", content="ok", tool_call_id="call_1")
    assert to_template_message(tool)["tool_call_id"] == "call_1"


def test_invalid_arguments_json_is_rejected():
    calls = [{"function": {"name": "x", "arguments": "{not json"}}]
    with pytest.raises(Exception):
        normalize_tool_calls(calls)


def test_arguments_must_be_an_object():
    calls = [{"function": {"name": "x", "arguments": "[1, 2]"}}]
    with pytest.raises(Exception):
        normalize_tool_calls(calls)
