from .qwen3_5_moe import Qwen3_5MoePaser
from .registry import register_parser


@register_parser("qwen4_moe")
class Qwen4MoePaser(Qwen3_5MoePaser):
    """Qwen4 的对话/工具调用标记与 Qwen3.5 同源。

    tokenizer 的特殊 token 也是 ``<|im_start|>`` / ``<think>`` / ``<tool_call>``
    这一套(见模型目录的 tokenizer_config.json),所以解析逻辑直接复用。
    如果之后 Qwen4 改了工具调用的 XML 形状,只需要覆盖这里的正则。
    """
