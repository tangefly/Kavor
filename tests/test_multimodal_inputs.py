"""PromptInputs.build_inputs 该走 processor 的哪条入口。

Qwen4 的 processor 有 ``__call__(input_ids=...)`` 入口,只有在这条路上才按 grid
在 token 空间展开占位符;把渲染好的整段 text 交回去会重新分词,content 里字面量
形式的 ``<|video_pad|>`` 会被提升成真正的控制 token,直接撞上"每个媒体一个占位
符"的校验 —— 一个贴了报错原文的请求(报错里就带 ``<|video_pad|>``)会让下一次
推理 500,再报同一个错。

没有 ids 入口的 processor(transformers 5.x 的 Qwen3VLProcessor)只能继续传 text。
这两条都由 ``takes_pretokenized_ids`` 判定,这里用假 processor 锁住选择。
"""

from types import SimpleNamespace

import torch
from PIL import Image

from kavor.engine.multimodal import (
    PromptInputs,
    merge_processor_kwargs,
    resize_kwargs_for_processor,
    takes_pretokenized_ids,
)


class FakeTokenizer:
    """纯文本 tokenizer:分段分词,content 里的特殊 token 字面量保持普通字符 id。"""

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, **kwargs):
        parts = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.append("".join(part.get("text", "") for part in content))
        text = "|".join(parts)
        return [ord(char) for char in text] if tokenize else text

    def __call__(self, prompt, return_tensors="pt"):
        return {"input_ids": torch.tensor([[ord(char) for char in prompt]])}


class FakeQwen4Processor:
    """模拟 Qwen4VLProcessor:只认预分词 ids,收到 text 就算失败。"""

    image_processor = SimpleNamespace(
        merge_size=2, patch_size=16,
        size={"shortest_edge": 65536, "longest_edge": 16777216})
    video_processor = SimpleNamespace(patch_size=16, merge_size=2)
    image_token_id = -1
    video_token_id = -2

    def __init__(self):
        self.input_ids = None
        self.text = None
        self.kwargs = None

    def __call__(self, images=None, text=None, videos=None, input_ids=None, **kwargs):
        assert input_ids is not None, "build_inputs 把整段 text 交回来了"
        self.input_ids = list(input_ids)
        self.text = text
        self.kwargs = kwargs
        return {
            "input_ids": torch.tensor([self.input_ids]),
            "mm_token_type_ids": torch.zeros((1, len(self.input_ids)), dtype=torch.long),
        }


class FakeLegacyProcessor:
    """模拟 transformers 5.x 的 Qwen3VLProcessor:没有 ids 入口,只收 text。"""

    image_processor = SimpleNamespace(merge_size=2)
    image_token_id = -1
    video_token_id = -2

    def __init__(self):
        self.text = None

    def __call__(self, images=None, text=None, videos=None, **kwargs):
        assert text is not None, "老 processor 只能靠 text 入口"
        self.text = text
        token_ids = [ord(char) for char in text]
        return {
            "input_ids": torch.tensor([token_ids]),
            "mm_token_type_ids": torch.zeros((1, len(token_ids)), dtype=torch.long),
        }


def test_detects_ids_entry_point():
    assert takes_pretokenized_ids(FakeQwen4Processor())
    assert not takes_pretokenized_ids(FakeLegacyProcessor())


def test_content_special_token_literals_go_through_ids():
    # 这段就是 processor 报错原文,content 里带着字面量的 <|video_pad|>
    text = "got 0 video(s) but `input_ids` carry 1 <|video_pad|> placeholder(s)"
    processor = FakeQwen4Processor()
    tokenizer = FakeTokenizer()

    inputs = PromptInputs.build_inputs(
        tokenizer, processor, [{"role": "user", "content": text}])

    assert processor.text is None                       # 没有退回 text 入口
    assert processor.input_ids == [ord(char) for char in text]
    assert inputs.token_ids == processor.input_ids       # 字面量没有被当成控制 token
    assert inputs.mm_inputs is None                      # 没有媒体就没有多媒体载荷


def test_legacy_processor_still_gets_rendered_text():
    processor = FakeLegacyProcessor()
    tokenizer = FakeTokenizer()

    inputs = PromptInputs.build_inputs(
        tokenizer, processor, [{"role": "user", "content": "hi"}])

    assert processor.text == "hi"
    assert inputs.token_ids == [ord("h"), ord("i")]
    assert inputs.prompt == "hi"


def test_max_pixels_caps_images_and_video_frames():
    """transformers 5.x 只认 size / min+max 成对参数,单传 max_pixels 会被静默忽略。

    默认 --mm-max-pixels(1280*28*28) 本该把每张图限制在约一千个视觉 token;
    如果只传 max_pixels,processor 会退回 checkpoint 的 size(最多 16384 token/图),
    几张图就会撑爆 max_num_batched_tokens。
    """
    processor = FakeQwen4Processor()
    max_pixels = 1280 * 28 * 28

    kwargs = resize_kwargs_for_processor(processor, max_pixels)

    assert kwargs["images_kwargs"] == {
        "min_pixels": 65536,
        "max_pixels": max_pixels,
    }
    # Qwen4 的视觉塔 patch=16、merge=2:每帧上限换算成 token 数是
    # max_pixels / (16*2)^2。
    assert kwargs["videos_kwargs"] == {
        "cap_pixels_per_frame": True,
        "max_video_tokens": max_pixels // (16 * 2) ** 2,
    }


def test_processor_kwargs_are_merged_not_replaced():
    """调用方传的 fps / images_kwargs 不能把像素上限整块覆盖掉。"""
    base = resize_kwargs_for_processor(FakeQwen4Processor(), 1280 * 28 * 28)

    merged = merge_processor_kwargs(
        base,
        {"videos_kwargs": {"fps": 2.0}, "images_kwargs": {"do_resize": True}},
    )

    assert merged["videos_kwargs"]["fps"] == 2.0
    assert merged["videos_kwargs"]["cap_pixels_per_frame"] is True
    assert merged["images_kwargs"]["do_resize"] is True
    assert merged["images_kwargs"]["max_pixels"] == 1280 * 28 * 28


def test_build_inputs_forwards_resize_limits_to_processor():
    processor = FakeQwen4Processor()
    tokenizer = FakeTokenizer()
    image = Image.new("RGB", (8, 8))
    frames = [Image.new("RGB", (8, 8))]

    PromptInputs.build_inputs(
        tokenizer, processor,
        [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "video", "video": frames},
        ]}],
        max_pixels=1280 * 28 * 28,
        processor_kwargs={"videos_kwargs": {"fps": 2.0}},
    )

    assert processor.kwargs["images_kwargs"]["min_pixels"] == 65536
    assert processor.kwargs["images_kwargs"]["max_pixels"] == 1280 * 28 * 28
    assert processor.kwargs["videos_kwargs"] == {
        "cap_pixels_per_frame": True,
        "max_video_tokens": 980,
        "fps": 2.0,
    }


def test_text_only_passthrough_skips_processor_roundtrip():
    class PassthroughProcessor(FakeQwen4Processor):
        text_only_passthrough = True

        def __init__(self):
            super().__init__()
            self.calls = 0

        def __call__(self, *args, **kwargs):
            self.calls += 1
            return super().__call__(*args, **kwargs)

    class CountingTokenizer(FakeTokenizer):
        def __init__(self):
            self.tokenize_false_calls = 0
            self.tokenize_true_calls = 0

        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=True, **kwargs):
            if tokenize:
                self.tokenize_true_calls += 1
            else:
                self.tokenize_false_calls += 1
            return super().apply_chat_template(
                messages, tokenize=tokenize,
                add_generation_prompt=add_generation_prompt, **kwargs)

    processor = PassthroughProcessor()
    tokenizer = CountingTokenizer()
    messages = [{"role": "user", "content": "hello"}]
    inputs = PromptInputs.build_inputs(
        tokenizer, processor, messages, need_prompt=False)
    assert processor.calls == 0
    assert tokenizer.tokenize_true_calls == 1
    assert tokenizer.tokenize_false_calls == 0
    assert inputs.token_ids == [ord(c) for c in "hello"]
    assert inputs.prompt == ""


def test_need_prompt_false_skips_full_prompt_decode():
    class Tokenizer(FakeTokenizer):
        def __init__(self):
            self.tokenize_false_calls = 0
            self.tokenize_true_calls = 0

        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=True, **kwargs):
            if tokenize:
                self.tokenize_true_calls += 1
            else:
                self.tokenize_false_calls += 1
            return super().apply_chat_template(
                messages, tokenize=tokenize,
                add_generation_prompt=add_generation_prompt, **kwargs)

    tokenizer = Tokenizer()
    inputs = PromptInputs.build_inputs(
        tokenizer, None, [{"role": "user", "content": "hi"}], need_prompt=False)
    assert inputs.token_ids == [ord(c) for c in "hi"]
    assert tokenizer.tokenize_true_calls == 1
    assert tokenizer.tokenize_false_calls == 0
