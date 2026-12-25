import hashlib
import inspect
from dataclasses import dataclass

import torch

from kavor.engine.media_io import normalize_messages


@dataclass
class MediaItem:
    """一个媒体(图片/视频)在 grid、pixel 张量里的位置,以及内容哈希。"""

    hash_id: bytes
    embed_rows: int     # merge 后的视觉 token 数 = 缓存行数
    grid_start: int     # 在(视频拆帧后的)grid 张量里的起始行
    grid_rows: int      # 占用的 grid 行数:图片 1,视频 = 时域 patch 数
    pixel_start: int    # 在 pixel 张量里的起始行
    pixel_rows: int     # 占用的 pixel 行数:图片 prod(thw),视频 t*h*w


def build_media_items(
    pixel_values: torch.Tensor | None,
    grid_thw: torch.Tensor | None,
    merge_unit: int,
    *,
    split_video: bool = False,
) -> list[MediaItem]:
    if grid_thw is None or pixel_values is None:
        return []
    items = []
    pixel_start = 0
    grid_start = 0
    for row in grid_thw:
        t, h, w = (int(value) for value in row.tolist())
        pixel_rows = t * h * w
        # 图片的 grid 张量一行就是一张图;视频拆帧后一行是一帧
        grid_rows = t if split_video else 1
        assert pixel_rows > 0, f"非法的 grid {row.tolist()}"
        digest = hashlib.sha256()
        digest.update(b"video" if split_video else b"image")
        slice_ = pixel_values[pixel_start:pixel_start + pixel_rows]
        digest.update(slice_.detach().to("cpu").contiguous().view(torch.uint8).numpy())
        digest.update(row.detach().to("cpu").contiguous().view(torch.uint8).numpy())
        items.append(MediaItem(
            hash_id=digest.digest(),
            embed_rows=pixel_rows // merge_unit,
            grid_start=grid_start,
            grid_rows=grid_rows,
            pixel_start=pixel_start,
            pixel_rows=pixel_rows,
        ))
        pixel_start += pixel_rows
        grid_start += grid_rows
    assert pixel_start == pixel_values.shape[0], (
        f"pixel 行数 {pixel_values.shape[0]} 和 grid 推出的 {pixel_start} 对不上")
    return items


def placeholder_positions(placeholder_runs) -> list[int]:
    """把 [(start, len), ...] 展开成占位符在 prompt 里的位置列表(升序)。"""
    positions = []
    for placeholder_start, placeholder_len in placeholder_runs:
        positions.extend(range(placeholder_start, placeholder_start + placeholder_len))
    return positions


def takes_pretokenized_ids(processor) -> bool:
    """processor 是否提供预分词 ids 入口(``__call__(input_ids=...)``)。

    有这条入口的 processor(如 Qwen4 自带的 Qwen4VLProcessor)按 ids 做占位符
    展开:每个媒体在 ids 里只有一个占位符,真实 token 数由 grid 在 token 空间
    补出来。没有入口的 processor(如 transformers 5.x 的 Qwen3VLProcessor)只能
    传渲染好的整段 text,由它自己做字符串替换再分词。
    """
    try:
        parameters = inspect.signature(processor.__call__).parameters
    except (TypeError, ValueError):
        return False
    return "input_ids" in parameters


def _processor_size(preprocessor, key: str):
    """读取预处理器配置里的 size 字段(如 ``shortest_edge``)。"""
    size = getattr(preprocessor, "size", None)
    if size is not None:
        if hasattr(size, "get"):
            value = size.get(key)
        else:
            value = getattr(size, key, None)
        if value is not None:
            return value
    return getattr(preprocessor, key, None)


def resize_kwargs_for_processor(processor, max_pixels: int | None) -> dict:
    """把 ``max_pixels`` 换成 processor 真正生效的 per-modality kwargs。

    transformers 5.x 的 Qwen2VLImageProcessor 只在调用时同时收到
    ``min_pixels`` 和 ``max_pixels`` 才会覆盖 ``size``;只传 ``max_pixels``
    会被静默忽略,退回 checkpoint 自己的 size(如 Qwen4 的 16777216 像素,
    一张图就能展开成 16384 个视觉 token,顶满整个 prefill 预算)。

    视频同理:Qwen3VLVideoProcessor 的 ``max_pixels`` 是整段视频的总像素预算,
    单帧上限要通过 ``cap_pixels_per_frame`` + ``max_video_tokens`` 表达,否则
    帧数一多 token 数仍会失控。
    """
    if not max_pixels:
        return {}
    image_processor = getattr(processor, "image_processor", None)
    image_kwargs = {"max_pixels": max_pixels}
    # 保留 checkpoint 的最短边下限,避免小图被放大;老版本没有 size 时退回
    # 原来只传 max_pixels 的行为。
    min_pixels = _processor_size(image_processor, "shortest_edge")
    if min_pixels is not None:
        image_kwargs["min_pixels"] = min_pixels

    kwargs = {"images_kwargs": image_kwargs}

    video_processor = getattr(processor, "video_processor", None)
    if video_processor is not None:
        patch_size = getattr(video_processor, "patch_size", None)
        if patch_size is None:
            patch_size = getattr(image_processor, "patch_size", None)
        merge_size = getattr(video_processor, "merge_size", None)
        if merge_size is None:
            merge_size = getattr(image_processor, "merge_size", None)
        if patch_size and merge_size:
            # 单帧像素上限 -> 合并后的视觉 token 数;与 smart_resize 的
            # frame_cap = max_video_tokens * (patch_size * merge_size)^2 对齐。
            max_video_tokens = max(1, max_pixels // (patch_size * merge_size) ** 2)
            kwargs["videos_kwargs"] = {
                "cap_pixels_per_frame": True,
                "max_video_tokens": max_video_tokens,
            }
    return kwargs


def merge_processor_kwargs(base: dict, overrides: dict | None) -> dict:
    """合并 processor kwargs;嵌套的 images_kwargs / videos_kwargs 按键合并。"""
    merged = dict(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


@dataclass
class ModalityData:
    """一种模态的 processor 输出 + 引擎侧的位置/身份簿记。

    placeholder_runs 与 items 一一对应:第 i 段占位符属于第 i 个媒体项。
    """

    pixel_values: torch.Tensor | None = None
    grid_thw: torch.Tensor | None = None
    placeholder_runs: list[tuple[int, int]] | None = None
    items: list[MediaItem] | None = None

    def for_workers(self, prefill: bool) -> "ModalityData":
        if not prefill:
            return ModalityData()
        # 像素与媒体簿记只留在 rank0:块哈希在 scheduler 的 block_manager 里算,
        # worker 不需要这些信息
        return ModalityData(
            grid_thw=self.grid_thw,
            placeholder_runs=self.placeholder_runs,
            items=self.items,
        )


def build_token_media_hashes(
    num_tokens: int,
    *modalities: ModalityData | None,
) -> list[bytes | None]:
    hashes: list[bytes | None] = [None] * num_tokens
    for modality in modalities:
        if modality is None or not modality.placeholder_runs or not modality.items:
            continue
        # 占位符 run 是按 token 连续性切的:Pixtral 用 [IMG_BREAK] 把一张图分成
        # 多行,所以一张图可以对应多段 run。按展开后的位置顺序把每个媒体的
        # embed_rows 个位置分给对应 item(和 mm_assembler.item_spans 一致)。
        positions = placeholder_positions(modality.placeholder_runs)
        offset = 0
        for item in modality.items:
            for pos in positions[offset:offset + item.embed_rows]:
                hashes[pos] = item.hash_id
            offset += item.embed_rows
    return hashes


@dataclass
class MMInputs:
    """一条序列的多模态输入:每种模态的 processor 输出 + 引擎簿记,再加 M-RoPE 状态。"""

    mm_token_type_ids: list[int] | None = None
    image: ModalityData | None = None
    video: ModalityData | None = None
    token_media_hashes: list[bytes | None] | None = None
    rope_delta: int = 0

    def for_workers(self, prefill: bool) -> "MMInputs":
        if not prefill:
            return MMInputs(rope_delta=self.rope_delta)
        return MMInputs(
            mm_token_type_ids=self.mm_token_type_ids,
            image=None if self.image is None else self.image.for_workers(prefill=True),
            video=None if self.video is None else self.video.for_workers(prefill=True),
            rope_delta=self.rope_delta,
        )


@dataclass
class PromptInputs:
    """一次请求的 prompt:token ids + 文本,以及可选的 multimodal 载荷。"""

    token_ids: list[int]
    prompt: str
    mm_inputs: MMInputs | None = None

    @classmethod
    def build_inputs(
        cls,
        tokenizer,
        processor,
        messages: list[dict],
        max_pixels: int | None = None,
        processor_kwargs: dict | None = None,
        need_prompt: bool = True,
        **template_kwargs,
    ) -> "PromptInputs":
        messages, images, videos = normalize_messages(messages)
        has_media = bool(images or videos)
        if has_media and processor is None:
            raise ValueError(
                "多模态输入已禁用(模型以 --language-model-only 运行,或该模型没有多模态 processor)")

        # Text-only fast paths avoid the tokenize + decode + re-tokenize round
        # trip (and, for models with a processor, the input_ids -> tensor ->
        # list round trip) on every request.
        if processor is None:
            if not need_prompt:
                prompt_ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    **template_kwargs)
                if hasattr(prompt_ids, "tolist"):
                    prompt_ids = prompt_ids.tolist()
                if (isinstance(prompt_ids, (list, tuple))
                        and (not prompt_ids or isinstance(prompt_ids[0], int))):
                    return cls(token_ids=list(prompt_ids),
                               prompt="", mm_inputs=None)
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                **template_kwargs)
            inputs = tokenizer(prompt, return_tensors="pt")
            token_ids = inputs["input_ids"][0]
            if hasattr(token_ids, "tolist"):
                token_ids = token_ids.tolist()
            return cls(token_ids=list(token_ids), prompt=prompt)

        if (not has_media
                and getattr(processor, "text_only_passthrough", False)):
            prompt_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                **template_kwargs)
            if hasattr(prompt_ids, "tolist"):
                prompt_ids = prompt_ids.tolist()
            if (isinstance(prompt_ids, (list, tuple))
                    and (not prompt_ids or isinstance(prompt_ids[0], int))):
                prompt = ""
                if need_prompt:
                    prompt = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        **template_kwargs)
                return cls(token_ids=list(prompt_ids),
                           prompt=prompt, mm_inputs=None)

        takes_ids = takes_pretokenized_ids(processor)
        prompt = ""
        if need_prompt or not takes_ids:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                **template_kwargs)
        if processor:
            mm_kwargs = {"return_tensors": "pt"}
            mm_kwargs.update(resize_kwargs_for_processor(processor, max_pixels))
            mm_kwargs = merge_processor_kwargs(mm_kwargs, processor_kwargs)
            if takes_ids:
                # 走 ids 入口,而不是把渲染好的 prompt 整段重新分词:整段 text 分不出
                # 模板脚手架和用户内容,content 里字面量形式的 <|video_pad|> /
                # <|image_pad|>(比如把报错原文贴回来、或工具回显了处理器的源码)会被
                # 提升成真正的控制 token,既破坏防注入,又会和"每个媒体一个占位符"的
                # 约束撞车直接报错。分段 tokenize 出来的 ids 里这些字面量还是普通文本。
                prompt_ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, **template_kwargs)
                inputs = processor(
                    input_ids=prompt_ids,
                    images=images or None,
                    videos=videos or None,
                    **mm_kwargs,
                )
            else:
                inputs = processor(
                    text=prompt,
                    images=images or None,
                    videos=videos or None,
                    **mm_kwargs,
                )
            token_ids = inputs["input_ids"][0]
            if hasattr(token_ids, "tolist"):
                token_ids = token_ids.tolist()
            mm_inputs = None
            if images or videos:
                # build_media_items 拿的是未拆分的 video grid,拆帧发生在 MMInputs 里
                merge_unit = processor.image_processor.merge_size ** 2
                image_items = build_media_items(
                    inputs.get("pixel_values"), inputs.get("image_grid_thw"), merge_unit)
                video_items = build_media_items(
                    inputs.get("pixel_values_videos"), inputs.get("video_grid_thw"),
                    merge_unit, split_video=True)
                image_inputs = ModalityData(
                    pixel_values=inputs.get("pixel_values"),
                    grid_thw=inputs.get("image_grid_thw"),
                    placeholder_runs=find_placeholder_runs(
                        token_ids, processor.image_token_id),
                    items=image_items,
                ) if image_items else None
                video_inputs = ModalityData(
                    pixel_values=inputs.get("pixel_values_videos"),
                    grid_thw=split_video_grid(inputs.get("video_grid_thw")),
                    placeholder_runs=find_placeholder_runs(
                        token_ids, processor.video_token_id),
                    items=video_items,
                ) if video_items else None
                mm_inputs = MMInputs(
                    mm_token_type_ids=inputs["mm_token_type_ids"][0].tolist(),
                    image=image_inputs,
                    video=video_inputs,
                    token_media_hashes=build_token_media_hashes(
                        len(token_ids), image_inputs, video_inputs),
                )
            return cls(token_ids=list(token_ids),
                       prompt=prompt if need_prompt else "",
                       mm_inputs=mm_inputs)
        inputs = tokenizer(prompt, return_tensors="pt")
        token_ids = inputs["input_ids"][0]
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        return cls(token_ids=list(token_ids), prompt=prompt)


def split_video_grid(video_grid_thw: torch.Tensor | None) -> torch.Tensor | None:
    """Expand each video row (T, H, W) into T rows of (1, H, W).

    (num_videos, 3) -> (sum(T), 3): one grid row per temporal patch, matching the
    one <|video_pad|> run per patch in the prompt. Pixel rows are already ordered
    t-major, so row order is preserved and the per-frame vision attention sees
    the same layout.
    """
    if video_grid_thw is None:
        return None
    rows = video_grid_thw.repeat_interleave(video_grid_thw[:, 0], dim=0)
    rows[:, 0] = 1
    return rows


def find_placeholder_runs(token_ids, placeholder_token_id):
    tokens = torch.as_tensor(token_ids)
    mask = tokens == placeholder_token_id

    start_mask = mask.clone()
    start_mask[1:] &= ~mask[:-1]

    end_mask = mask.clone()
    end_mask[:-1] &= ~mask[1:]

    starts = torch.where(start_mask)[0].tolist()
    ends = torch.where(end_mask)[0].tolist()

    lengths = [end - start + 1 for start, end in zip(starts, ends)]

    runs = list(zip(starts, lengths))
    return runs
