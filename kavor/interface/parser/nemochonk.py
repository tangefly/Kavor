import json

from kavor.interface.openai.response import FunctionCall, ToolCall
from kavor.utils.tekken import TekkenTokenizer

from .base import ParsedOutput, Parser
from .registry import register_parser


@register_parser("nemochonk")
class NemoChonkParser(Parser):
    """Mistral v15 output parser: ``[THINK]...[/THINK]`` and ``[TOOL_CALLS]name[ARGS]{...}``."""

    markers = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")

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
