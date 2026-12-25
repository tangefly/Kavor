import json
import re
import uuid

from kavor.interface.openai.response import *

from .base import ParsedOutput, Parser, StreamTextChannel
from .registry import register_parser

# Qwen3.5 / Qwen3-Coder 的 XML 工具调用:
#   <tool_call>
#   <function=name>
#   <parameter=key>
#   value
#   </parameter>
#   </function>
#   </tool_call>
_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
_PARAMETER_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)


class _Qwen3Stream:
    """Stateful streaming implementation matching ``Qwen3Paser.parse``.

    Processes only newly arrived stable text (markers/special tokens already
    complete) instead of re-splitting and re-parsing the whole output on every
    token delta.
    """

    def __init__(self, parser: "Qwen3Paser", prompt: str = ""):
        self.parser = parser
        self.marker_re = parser.marker_re
        self.state = (
            "think" if prompt.rstrip().endswith(parser.think_begin) else "text")
        self.reasoning = StreamTextChannel()
        self.content = StreamTextChannel()
        self.tool_parts: list[str] = []

    def feed(self, text: str) -> ParsedOutput | None:
        out_reasoning: list[str] = []
        out_content: list[str] = []
        tool_calls = []
        parser = self.parser
        parts = self.marker_re.split(text)
        for i, part in enumerate(parts):
            if i % 2 == 0:
                if not part:
                    continue
                if self.state == "text":
                    chunk = self.content.push(parser.remove_special_tokens(part))
                    if chunk:
                        out_content.append(chunk)
                elif self.state == "think":
                    chunk = self.reasoning.push(
                        parser.remove_special_tokens(part))
                    if chunk:
                        out_reasoning.append(chunk)
                else:
                    self.tool_parts.append(part)
                continue
            if self.state == "text":
                if part == parser.think_begin:
                    self.state = "think"
                elif part == parser.tool_begin:
                    self.state = "tool"
                    self.tool_parts = []
            elif self.state == "think":
                if part == parser.think_end:
                    self.state = "text"
            else:
                if part == parser.tool_end:
                    block = "".join(self.tool_parts)
                    self.tool_parts = []
                    call = parser._parse_tool_block(block)
                    if call is None:
                        chunk = self.content.push(
                            parser.remove_special_tokens(block))
                        if chunk:
                            out_content.append(chunk)
                    else:
                        tool_calls.append(call)
                    self.state = "text"
        if not out_reasoning and not out_content and not tool_calls:
            return None
        return ParsedOutput(
            reasoning="".join(out_reasoning) or None,
            content="".join(out_content),
            tool_calls=tool_calls or None,
        )


@register_parser("qwen3")
class Qwen3Paser(Parser):

    think_begin = "<think>"
    think_end = "</think>"
    tool_begin = "<tool_call>"
    tool_end = "</tool_call>"
    markers = (think_begin, think_end, tool_begin, tool_end)

    def __init__(self, tokenizer=None):
        super().__init__(tokenizer)
        markers = (self.think_begin, self.think_end, self.tool_begin, self.tool_end)
        self.marker_re = re.compile(f"({'|'.join(map(re.escape, markers))})")

    def open_stream(self, prompt: str = ""):
        return _Qwen3Stream(self, prompt)

    def parse(self, text: str, prompt: str = "", final: bool = True) -> ParsedOutput:
        reasoning, content, tool_calls = [], [], []
        buf: list[str] = []
        state = "text"

        if prompt.rstrip().endswith(self.think_begin):
            text = self.think_begin + text

        for i, part in enumerate(self.marker_re.split(text)):
            if i % 2 == 0:
                buf.append(part)
                continue

            if state == "think":
                if part == self.think_end:
                    reasoning.append("".join(buf))
                    buf, state = [], "text"
            elif state == "tool":
                if part == self.tool_end:
                    block = "".join(buf)
                    buf, state = [], "text"
                    call = self._parse_tool_block(block)
                    if call is None:
                        content.append(block)
                    else:
                        tool_calls.append(call)
            elif part == self.think_begin:
                content.append("".join(buf))
                buf, state = [], "think"
            elif part == self.tool_begin:
                content.append("".join(buf))
                buf, state = [], "tool"

        if state == "think":
            reasoning.append("".join(buf))
        elif state == "text":
            content.append("".join(buf))

        return ParsedOutput(
            reasoning=self.strip_special_tokens("".join(reasoning)) or None,
            content=self.strip_special_tokens("".join(content)),
            tool_calls=tool_calls or None,
        )

    def _parse_tool_block(self, block: str) -> ToolCall | None:
        """解析 <tool_call> 的内容,兼容两种模板:

        - Qwen3:<tool_call>{"name": …, "arguments": {…}}</tool_call>
        - Qwen3.5 / Qwen3-Coder:
          <tool_call><function=name><parameter=k>v</parameter></function></tool_call>
        """
        block = block.strip()
        if block.startswith("<function="):
            return self._parse_xml_tool_block(block)
        try:
            tool = json.loads(block)
            name = tool["name"]
            if not isinstance(name, str) or name == "":
                return None
            arguments = tool["arguments"]
            return ToolCall(
                id=f"call_{uuid.uuid4().hex[:24]}",
                type="function",
                function=FunctionCall(
                    name=name,
                    # arguments 可能是 mapping,也可能已是 JSON 字符串
                    arguments=arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False),
                ),
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def _parse_xml_tool_block(self, block: str) -> ToolCall | None:
        """解析 Qwen3.5 的 <function=…> / <parameter=…> XML 工具调用。"""
        match = _FUNCTION_RE.search(block)
        if match is None:
            return None
        arguments: dict = {}
        for parameter in _PARAMETER_RE.finditer(match.group(2)):
            value = parameter.group(2)
            # 模板在开始/结束标签和各留了一个换行,只剥掉这一层,
            # 多行参数内部的换行和缩进保持原样。
            if value.startswith("\n"):
                value = value[1:]
            if value.endswith("\n"):
                value = value[:-1]
            arguments[parameter.group(1)] = _convert_parameter_value(value)
        return ToolCall(
            id=f"call_{uuid.uuid4().hex[:24]}",
            type="function",
            function=FunctionCall(
                name=match.group(1),
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
        )


def _convert_parameter_value(value: str):
    """XML 参数本质是文本;能按 JSON 解析的还原类型(数字/布尔/对象/数组),
    否则保持字符串。裸词(如路径、命令)不是合法 JSON,会原样保留。"""
    candidate = value.strip()
    if candidate == "":
        return value
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return value
