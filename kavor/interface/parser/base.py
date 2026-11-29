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

    # 切分用的标记。流式解析时这些标记可能被拆到多个 token,没收全前不能输出
    markers: tuple[str, ...] = ()

    def __init__(self, tokenizer=None):
        self.special_tokens = collect_special_tokens(tokenizer)

    @abstractmethod
    def parse(self, text: str, prompt: str = "") -> ParsedOutput:
        raise NotImplementedError

    def strip_special_tokens(self, text: str) -> str:
        for token in self.special_tokens:
            text = text.replace(token, "")
        return text.strip()


class IncrementalParser:
    """把流式文本增量喂给无状态的 ``Parser``。

    ``Parser.parse`` 每次吃“到目前为止的全部文本”;这里每来一段新文本就重解析,
    和上次的结果做 diff,只把新增部分交给上层。这样流式和非流式的切分结果
    天然一致(reasoning/content 的 strip、工具调用的容错都不用重写一套)。

    结尾若是某个标记或特殊 token 的前缀(比如 ``"<thi"``),先压住不解析:
    否则它会被当成正文发出去,等 ``<think>`` 收全后已经收不回来了。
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
        """喂入一段新文本,返回相对上次新增的解析结果(没有新增时返回 None)。"""
        self.text += text
        return self._diff(self.parser.parse(self._stable_text(), self.prompt))

    def finish(self) -> ParsedOutput | None:
        """流结束:把之前压住的尾巴也解析掉。"""
        return self._diff(self.parser.parse(self.text, self.prompt))

    def _stable_text(self) -> str:
        # 从长到短找最长的“是某个标记前缀”的后缀,整段压住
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
            # 正常不会发生(解析结果是单调增长的)。真回退了的话已发出去的内容
            # 也收不回来,保持已发部分不动,避免客户端拼出重复文本。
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
