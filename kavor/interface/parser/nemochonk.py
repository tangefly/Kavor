import json
import re

from kavor.interface.openai.response import FunctionCall, ToolCall
from kavor.utils.tekken import TekkenTokenizer

from .base import ParsedOutput, Parser, StreamTextChannel, _StreamFallback
from .registry import register_parser


_CONTENT_MARKER_RE = re.compile(r"\[THINK\]|\[/THINK\]|\[TOOL_CALLS\]")
_THINK_BEGIN = "[THINK]"
_THINK_END = "[/THINK]"
_TOOL_CALLS = "[TOOL_CALLS]"
_TOOL_ARGS = "[ARGS]"


class _NemoChonkStream:
    """Incremental NemoChonk parser (THINK blocks + TOOL_CALLS blocks).

    Text is processed once as it arrives; incomplete tool blocks are buffered
    until their JSON arguments are complete (same streaming contract as
    ``parse(final=False)``). ``finish()`` in ``IncrementalParser`` still runs a
    final full parse so malformed/unclosed tails match non-streaming exactly.
    """

    def __init__(self, parser: "NemoChonkParser"):
        self.parser = parser
        self.in_think = False
        self.reasoning = StreamTextChannel()
        self.content = StreamTextChannel()
        self.tool_active = False
        # Tool block state: raw name text after [TOOL_CALLS] until [ARGS],
        # then raw argument bytes and a small JSON brace/string scanner.
        self.tool_name = ""
        self.tool_has_args = False
        self.tool_args = ""
        self.tool_args_start = 0       # index of first non-ws arg char
        self.tool_args_failed = False
        self.json_stack: list[str] = []
        self.json_in_str = False
        self.json_esc = False
        self.json_started = False
        self.json_end: int | None = None

    def _reset_tool(self):
        self.tool_active = False
        self.tool_name = ""
        self.tool_has_args = False
        self.tool_args = ""
        self.tool_args_start = 0
        self.tool_args_failed = False
        self.json_stack = []
        self.json_in_str = False
        self.json_esc = False
        self.json_started = False
        self.json_end = None

    def _start_tool(self):
        self._reset_tool()
        self.tool_active = True

    def _feed_tool_text(self, text: str):
        # Reasoning extraction in the non-stream parser runs over the whole
        # raw text before tool parsing; a THINK marker inside a tool block
        # would need full re-parse. Fall back for that pathological case.
        if _THINK_BEGIN in text or _THINK_END in text:
            raise _StreamFallback()
        if not self.tool_has_args:
            idx = text.find(_TOOL_ARGS)
            if idx < 0:
                self.tool_name += text
                return
            self.tool_name += text[:idx]
            self.tool_has_args = True
            text = text[idx + len(_TOOL_ARGS):]
        if not text:
            return
        old_len = len(self.tool_args)
        self.tool_args += text
        if self.tool_args_failed or self.json_end is not None:
            return
        if not self.json_started:
            stripped = self.tool_args.lstrip()
            if not stripped:
                self.tool_args_start = len(self.tool_args)
                return
            self.tool_args_start = len(self.tool_args) - len(stripped)
            if stripped[0] not in "{[":
                # Primitive/string JSON arguments are rare; let the caller
                # retry raw_decode on the whole buffer.
                self.json_started = True
                return
            self.json_started = True
            scan_from = old_len if old_len > self.tool_args_start else self.tool_args_start
        else:
            scan_from = old_len
        if scan_from < self.tool_args_start:
            scan_from = self.tool_args_start
        for i in range(scan_from, len(self.tool_args)):
            ch = self.tool_args[i]
            if self.json_in_str:
                if self.json_esc:
                    self.json_esc = False
                elif ch == "\\":
                    self.json_esc = True
                elif ch == '"':
                    self.json_in_str = False
                continue
            if ch == '"':
                self.json_in_str = True
            elif ch in "{[":
                self.json_stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if not self.json_stack or self.json_stack[-1] != ch:
                    self.tool_args_failed = True
                    return
                self.json_stack.pop()
                if not self.json_stack:
                    self.json_end = i + 1
                    return

    def _try_finish_tool(self):
        if not self.tool_has_args or self.tool_args_failed:
            return None, ""
        stripped = self.tool_args[self.tool_args_start:]
        if not stripped:
            return None, ""
        if self.json_started and stripped[0] in "{[" and self.json_end is None:
            return None, ""
        try:
            obj, end_pos = json.JSONDecoder().raw_decode(stripped, 0)
        except json.JSONDecodeError:
            return None, ""
        abs_end = self.tool_args_start + end_pos
        remainder = self.tool_args[abs_end:]
        name = self.tool_name
        if "[CALL_ID]" in name:
            name = name.split("[CALL_ID]", 1)[0]
        name = self.parser.strip_special_tokens(name)
        call = ToolCall(
            id=TekkenTokenizer.random_tool_call_id(),
            type="function",
            function=FunctionCall(
                name=name,
                arguments=json.dumps(obj, ensure_ascii=False),
            ),
        )
        self._reset_tool()
        return call, remainder

    def feed(self, text: str) -> ParsedOutput | None:
        out_reasoning: list[str] = []
        out_content: list[str] = []
        tool_calls = []
        parser = self.parser

        while text:
            if self.tool_active:
                before_len = len(self.tool_args)
                self._feed_tool_text(text)
                if self.tool_args_failed:
                    return self._result(out_reasoning, out_content, tool_calls)
                if self.tool_has_args:
                    call, remainder = self._try_finish_tool()
                    if call is not None:
                        tool_calls.append(call)
                        text = remainder
                        continue
                # Incoming text consumed into the active tool block.
                return self._result(out_reasoning, out_content, tool_calls)
            if self.in_think:
                end = text.find(_THINK_END)
                if end < 0:
                    chunk = self.reasoning.push(
                        parser.remove_special_tokens(text))
                    if chunk:
                        out_reasoning.append(chunk)
                    text = ""
                    break
                segment = text[:end]
                if segment:
                    chunk = self.reasoning.push(
                        parser.remove_special_tokens(segment))
                    if chunk:
                        out_reasoning.append(chunk)
                self.in_think = False
                text = text[end + len(_THINK_END):]
                continue
            m = _CONTENT_MARKER_RE.search(text)
            if m is None:
                chunk = self.content.push(parser.remove_special_tokens(text))
                if chunk:
                    out_content.append(chunk)
                text = ""
                break
            segment = text[:m.start()]
            if segment:
                chunk = self.content.push(parser.remove_special_tokens(segment))
                if chunk:
                    out_content.append(chunk)
            marker = m.group(0)
            text = text[m.end():]
            if marker == _THINK_BEGIN:
                self.in_think = True
            elif marker == _THINK_END:
                # Stray [/THINK] in content: removed by parse() as well.
                continue
            else:  # [TOOL_CALLS]
                self._start_tool()
        return self._result(out_reasoning, out_content, tool_calls)

    @staticmethod
    def _result(out_reasoning, out_content, tool_calls):
        if not out_reasoning and not out_content and not tool_calls:
            return None
        return ParsedOutput(
            reasoning="".join(out_reasoning) or None,
            content="".join(out_content),
            tool_calls=tool_calls or None,
        )

@register_parser("nemochonk")
class NemoChonkParser(Parser):
    """Mistral v15 output parser: ``[THINK]...[/THINK]`` and ``[TOOL_CALLS]name[ARGS]{...}``."""

    markers = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")
    needs_prompt = False

    def open_stream(self, prompt: str = ""):
        return _NemoChonkStream(self)

    def parse(self, text: str, prompt: str = "", final: bool = True) -> ParsedOutput:
        # 1. reasoning blocks
        reasoning_parts: list[str] = []
        remaining: list[str] = []
        rest = text
        while True:
            start = rest.find("[THINK]")
            if start == -1:
                break
            end = rest.find("[/THINK]", start + len("[THINK]"))
            if end == -1:
                reasoning_parts.append(rest[start + len("[THINK]"):])
                remaining.append(rest[:start])
                rest = ""
                break
            reasoning_parts.append(rest[start + len("[THINK]"):end])
            remaining.append(rest[:start])
            rest = rest[end + len("[/THINK]"):]
        remaining.append(rest)
        content_text = "".join(remaining)
        # stray [/THINK] markers
        content_text = content_text.replace("[/THINK]", "")
        reasoning = self.strip_special_tokens("".join(reasoning_parts)) or None

        # 2. tool calls: [TOOL_CALLS]name[ARGS]{json}
        tool_calls: list[ToolCall] = []
        content_parts: list[str] = []
        cursor = 0
        decoder = json.JSONDecoder()
        while True:
            idx = content_text.find("[TOOL_CALLS]", cursor)
            if idx == -1:
                content_parts.append(content_text[cursor:])
                break
            content_parts.append(content_text[cursor:idx])
            body_start = idx + len("[TOOL_CALLS]")
            args_pos = content_text.find("[ARGS]", body_start)
            if args_pos == -1:
                if final:
                    # malformed; keep raw text as content
                    content_parts.append(content_text[idx:])
                # Streaming: hold the incomplete block back instead of emitting
                # it as content, which would have to be taken back once [ARGS]
                # arrives.
                break
            # optional call id segment (v11 style) is skipped; v15 has none
            name = content_text[body_start:args_pos]
            for marker in ("[CALL_ID]",):
                if marker in name:
                    name = name.split(marker, 1)[0]
            name = self.strip_special_tokens(name)
            arg_start = args_pos + len("[ARGS]")
            while arg_start < len(content_text) and content_text[arg_start].isspace():
                arg_start += 1
            try:
                obj, end_pos = decoder.raw_decode(content_text, arg_start)
                args_str = json.dumps(obj, ensure_ascii=False)
                cursor = end_pos
            except json.JSONDecodeError:
                if not final:
                    # Incomplete JSON arguments: wait until the object is complete so
                    # the streaming tool call is emitted once with final arguments.
                    break
                next_call = content_text.find("[TOOL_CALLS]", arg_start)
                end_pos = next_call if next_call != -1 else len(content_text)
                args_str = content_text[arg_start:end_pos].strip()
                cursor = end_pos
            tool_calls.append(ToolCall(
                id=TekkenTokenizer.random_tool_call_id(),
                type="function",
                function=FunctionCall(name=name, arguments=args_str),
            ))
        content = self.strip_special_tokens("".join(content_parts))
        return ParsedOutput(
            reasoning=reasoning,
            content=content,
            tool_calls=tool_calls or None,
        )
