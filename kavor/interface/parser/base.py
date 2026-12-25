import logging
import re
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
    tokens = {token for token in getattr(tokenizer, "all_special_tokens", ())
              if isinstance(token, str) and token}
    tokens.update(
        added.content for added in getattr(tokenizer, "added_tokens_decoder", {}).values()
        if getattr(added, "special", False)
        and isinstance(getattr(added, "content", None), str)
        and added.content)
    # Longest first so a special token that starts with another special token
    # is matched as a whole by the compiled alternation.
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
    # Some parsers inspect the rendered prompt (e.g. whether it already opened
    # a think block). Callers can skip rendering the prompt string when False.
    needs_prompt: bool = True

    def __init__(self, tokenizer=None):
        self.special_tokens = collect_special_tokens(tokenizer)
        if self.special_tokens:
            pattern = "|".join(re.escape(token) for token in self.special_tokens)
            self._special_re = re.compile(pattern)
        else:
            self._special_re = None

    @abstractmethod
    def parse(self, text: str, prompt: str = "", final: bool = True) -> ParsedOutput:
        raise NotImplementedError

    def remove_special_tokens(self, text: str) -> str:
        """Remove all complete special tokens in one regex scan (no strip)."""
        if self._special_re is None or not text:
            return text
        return self._special_re.sub("", text)

    def strip_special_tokens(self, text: str) -> str:
        return self.remove_special_tokens(text).strip()

    def open_stream(self, prompt: str = ""):
        """Optional stateful incremental parser for ``IncrementalParser``.

        Parsers that implement this return an object with
        ``feed(stable_text) -> ParsedOutput | None``.  Returning None keeps the
        generic full-reparse fallback.
        """
        return None

    def holdback_info(self) -> tuple[frozenset[str], int]:
        """Cached set of proper prefixes of markers/special tokens."""
        cached = getattr(self, "_holdback_cache", None)
        if cached is None:
            holdbacks = tuple(self.markers) + tuple(self.special_tokens)
            prefixes = {
                token[:i]
                for token in holdbacks
                for i in range(1, len(token))
            }
            max_prefix = max((len(prefix) for prefix in prefixes), default=0)
            cached = (frozenset(prefixes), max_prefix)
            self._holdback_cache = cached
        return cached


class _StreamFallback(Exception):
    """Signal that an incremental streamer cannot guarantee equivalence."""


class StreamTextChannel:
    """Streaming text accumulator matching ``str.strip()`` semantics.

    Holds back trailing whitespace so trailing spaces at a chunk boundary are
    never emitted before later non-space text (or the final trim) decides
    whether they belong to the output.
    """

    __slots__ = ("started", "pending")

    def __init__(self):
        self.started = False
        self.pending = ""

    def push(self, text: str) -> str:
        if not text:
            return ""
        if not self.started:
            text = text.lstrip()
            if not text:
                return ""
            self.started = True
        buf = self.pending + text
        core = buf.rstrip()
        if not core:
            self.pending = buf
            return ""
        self.pending = buf[len(core):]
        return core


class IncrementalParser:
    """Feed streaming text incrementally into a ``Parser``.

    ``Parser.parse`` consumes "all text received so far"; the generic fallback
    re-parses that text and diffs against the previous result.  Parsers that
    provide ``open_stream`` are driven incrementally in O(chunk) time instead,
    while keeping the exact same output for any chunk split.  ``finish`` still
    runs one final full parse so trailing/malformed tails are always identical
    to the non-streaming parser.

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
        self._prefixes, self._max_prefix = parser.holdback_info()
        self._streamer = parser.open_stream(prompt)
        self._pending = ""
        # Incremental mode avoids O(n^2) cumulative string concatenation:
        # keep chunks and lengths, materialize strings only for finish/fallback.
        self._chunks: list[str] = []
        self._reasoning_chunks: list[str] = []
        self._content_chunks: list[str] = []
        self._reasoning_len = 0
        self._content_len = 0
        self._materialized = False

    def _materialize(self):
        if self._materialized:
            return
        self.text = "".join(self._chunks)
        self.reasoning = "".join(self._reasoning_chunks)
        self.content = "".join(self._content_chunks)
        self._chunks = []
        self._reasoning_chunks = []
        self._content_chunks = []
        self._materialized = True

    def feed(self, text: str) -> ParsedOutput | None:
        """Feed a new chunk and return only what was added since the last call
        (None if nothing new)."""
        if self._streamer is not None:
            self._chunks.append(text)
            self._pending += text
            stable, self._pending = self._split_stable(self._pending)
            if not stable:
                return None
            try:
                parsed = self._streamer.feed(stable)
            except _StreamFallback:
                # Pathological input (e.g. THINK markers inside a tool block):
                # fall back to the exact full-reparse implementation.
                self._materialize()
                self._streamer = None
                self._pending = ""
                return self._full_feed()
            return self._accept_incremental(parsed)
        if self._materialized:
            self.text += text
        else:
            self._chunks.append(text)
        return self._full_feed()

    def finish(self) -> ParsedOutput | None:
        """End of stream: also parse the tail that was held back."""
        self._materialize()
        # One final full parse is O(output length) and guarantees exact
        # agreement with non-streaming for unclosed/malformed tails.
        return self._diff(self.parser.parse(self.text, self.prompt, final=True))

    def _split_stable(self, pending: str) -> tuple[str, str]:
        limit = min(len(pending), self._max_prefix)
        for size in range(limit, 0, -1):
            if pending[-size:] in self._prefixes:
                return pending[:-size], pending[-size:]
        return pending, ""

    def _full_feed(self) -> ParsedOutput | None:
        return self._diff(
            self.parser.parse(self._stable_text(), self.prompt, final=False))

    def _accept_incremental(self, parsed: ParsedOutput | None) -> ParsedOutput | None:
        if parsed is None:
            return None
        if parsed.reasoning:
            self._reasoning_chunks.append(parsed.reasoning)
            self._reasoning_len += len(parsed.reasoning)
        if parsed.content:
            self._content_chunks.append(parsed.content)
            self._content_len += len(parsed.content)
        if parsed.tool_calls:
            self.tool_calls.extend(parsed.tool_calls)
        return parsed

    def _stable_text(self) -> str:
        stable, pending = self._split_stable(self.text)
        self._pending = pending
        return stable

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
