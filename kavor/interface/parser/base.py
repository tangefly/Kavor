import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from kavor.interface.openai.response import ToolCall

logger = logging.getLogger(__name__)


@dataclass
class ParsedOutput:
    """解析结果:思考、正文、工具调用都从同一段原始输出里切出来。"""

    reasoning: str | None = None
    content: str = ""
    tool_calls: list[ToolCall] | None = None


def collect_special_tokens(tokenizer) -> list[str]:
    """所有会被 decode(skip_special_tokens=True) 删掉的字符串,长的排前面。

    all_special_tokens 只含 special_tokens_map 里那几个(bos/eos/unk/pad…),
    <think>/<file_sep> 这种"加进词表时标了 special"的只在 added_tokens_decoder 里,
    两者合起来才是 decode 眼里的特殊 token。
    """
    if tokenizer is None:
        return []
    tokens = set(tokenizer.all_special_tokens)
    tokens.update(
        added.content for added in getattr(tokenizer, "added_tokens_decoder", {}).values()
        if added.special)
    return sorted(tokens, key=len, reverse=True)


class Parser(ABC):
    """把模型原始输出切成 思考 / 正文 / 工具调用。

    传给 parse 的 text 必须保留特殊标记(也就是 decode 时别 skip_special_tokens):
    <think> 这类标记正是切分依据,残留的其它特殊 token 由 strip_special_tokens 清掉。
    prompt 是这段输出对应的输入(同一段模板渲染结果),用来判断开头处在什么状态。
    """

    # Markers used for splitting. During streaming they may be split across
    # several tokens, so they must not be emitted before they are complete.
    markers: tuple[str, ...] = ()

    def __init__(self, tokenizer=None):
        self.special_tokens = collect_special_tokens(tokenizer)

    @abstractmethod
    def parse(self, text: str, prompt: str = "", final: bool = True) -> ParsedOutput:
        raise NotImplementedError

    def strip_special_tokens(self, text: str) -> str:
        for token in self.special_tokens:
            text = text.replace(token, "")
        return text.strip()


class IncrementalParser:
    """Feed streaming text incrementally into a stateless ``Parser``.

    ``Parser.parse`` always consumes "all text received so far"; here every new
    chunk is re-parsed and diffed against the previous result, and only the new
    part is returned. This keeps streaming and non-streaming splits naturally
    consistent (reasoning/content stripping and tool-call error tolerance do
    not need a second implementation).

    If the text ends with a prefix of a marker or special token (e.g.
    ``"<thi"``), hold it back: once emitted as content, it cannot be taken back
    when ``<think>`` completes.
    """

    def __init__(self, parser: Parser, prompt: str = ""):
        self.parser = parser
        self.prompt = prompt
        self.text = ""
        self.reasoning = ""
        self.content = ""
        self.tool_calls: list[ToolCall] = []
        holdbacks = tuple(parser.markers) + tuple(parser.special_tokens)
        self._prefixes = {
            token[:i] for token in holdbacks for i in range(1, len(token))
        }
        self._max_prefix = max((len(prefix) for prefix in self._prefixes), default=0)

    def feed(self, text: str) -> ParsedOutput | None:
        """Feed a new chunk and return only what was added since the last call
        (None if nothing new)."""
        self.text += text
        return self._diff(
            self.parser.parse(self._stable_text(), self.prompt, final=False))

    def finish(self) -> ParsedOutput | None:
        """End of stream: also parse the tail that was held back."""
        return self._diff(self.parser.parse(self.text, self.prompt, final=True))

    def _stable_text(self) -> str:
        # Find the longest suffix that is a prefix of some marker, from longest
        # to shortest, and hold the whole suffix back.
        for size in range(min(len(self.text), self._max_prefix), 0, -1):
            if self.text[-size:] in self._prefixes:
                return self.text[:-size]
        return self.text

    def _diff(self, parsed: ParsedOutput) -> ParsedOutput | None:
        reasoning = parsed.reasoning or ""
        content = parsed.content or ""
        tool_calls = parsed.tool_calls or []

        if (not reasoning.startswith(self.reasoning)
                or not content.startswith(self.content)
                or len(tool_calls) < len(self.tool_calls)):
            # This should never happen (parse results only grow). If it does,
            # already-sent content cannot be taken back; keep the sent part
            # unchanged rather than letting clients concatenate duplicated text.
            logger.warning("incremental parse went backwards: reasoning=%r content=%r",
                           self.reasoning[:40], self.content[:40])
            return None

        new_reasoning = reasoning[len(self.reasoning):]
        new_content = content[len(self.content):]
        new_tool_calls = tool_calls[len(self.tool_calls):]
        self.reasoning = reasoning
        self.content = content
        self.tool_calls = list(tool_calls)

        if not new_reasoning and not new_content and not new_tool_calls:
            return None
        return ParsedOutput(
            reasoning=new_reasoning or None,
            content=new_content,
            tool_calls=new_tool_calls or None,
        )
