"""Native multimodal processor for NemoChonk (Mistral Tekken v15 checkpoints).

The checkpoint ships ``params.json`` with a ``vision_encoder`` block but no
Hugging Face processor files.  This processor mirrors mistral-common's image
encoder:

* resize so the longest side fits ``vision_encoder.max_image_size`` (aspect
  preserved, then rounded up to a multiple of ``patch_size * spatial_merge_size``);
* normalize with the CLIP dataset mean/std;
* split into patch rows and expand each image placeholder into
  ``([IMG] * width_tokens + [IMG_BREAK]) * height_tokens`` with the final token
  replaced by ``[IMG_END]``;
* optionally cap each image by ``max_pixels`` (CLI ``--mm-max-pixels``).

Prompt ids come from ``TekkenTokenizer.apply_chat_template(tokenize=True)``,
which emits one ``[IMG]`` placeholder per image; expanding by ids keeps
literal ``[IMG]`` text in user content from being promoted to an image token.
"""

import math

import numpy as np
import torch
from PIL import Image

try:
    from torchvision.transforms import InterpolationMode, functional as tvF
except ImportError:  # pragma: no cover - pillow fallback keeps the processor usable
    tvF = None
    InterpolationMode = None

DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)


class NemoChonkImageProcessor:

    def __init__(self, vision_config):
        self.patch_size = int(vision_config.patch_size)
        self.spatial_merge_size = int(vision_config.spatial_merge_size)
        # PromptInputs.build_inputs reads image_processor.merge_size to turn
        # patch rows into merged visual-token rows.
        self.merge_size = self.spatial_merge_size
        self.max_image_size = int(
            getattr(vision_config, "max_image_size", None)
            or getattr(vision_config, "image_size", 1540))
        self.num_channels = int(getattr(vision_config, "num_channels", 3))
        self.size = {"longest_edge": self.max_image_size}
        self.patch_dim = self.num_channels * self.patch_size ** 2


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    """RGBA/transparent images are composited on white, matching mistral-common."""
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    background.paste(rgba, (0, 0), rgba)
    return background.convert("RGB")


class NemoChonkProcessor:

    # Text-only requests do not need placeholder expansion; PromptInputs can
    # return the tokenizer ids directly without the tensor round trip.
    text_only_passthrough = True

    def __init__(self, tokenizer, vision_config):
        self.tokenizer = tokenizer
        self.vision_config = vision_config
        self.image_processor = NemoChonkImageProcessor(vision_config)
        self.image_token_id = int(getattr(vision_config, "image_token_id", 10))
        self.image_break_token_id = int(
            getattr(vision_config, "image_break_token_id", 12))
        self.image_end_token_id = int(getattr(vision_config, "image_end_token_id", 13))
        # The chat template needs the placeholder id before the processor runs.
        tokenizer.image_token_id = self.image_token_id
        self.image_token = "[IMG]"
        self.image_break_token = "[IMG_BREAK]"
        self.image_end_token = "[IMG_END]"

    def _token_grid(
        self, image: Image.Image, max_pixels: int | None
    ) -> tuple[int, int]:
        w, h = image.size
        max_side = self.image_processor.max_image_size
        ratio = max(h / max_side, w / max_side)
        if ratio > 1:
            w = max(1, round(w / ratio))
            h = max(1, round(h / ratio))
        patch_side = self.image_processor.patch_size * self.image_processor.merge_size
        width_tokens = (w - 1) // patch_side + 1
        height_tokens = (h - 1) // patch_side + 1
        if max_pixels and max_pixels > 0:
            budget = max(1, int(max_pixels) // (patch_side * patch_side))
            if width_tokens * height_tokens > budget:
                scale = math.sqrt(budget / float(width_tokens * height_tokens))
                width_tokens = max(1, min(width_tokens, int(width_tokens * scale)))
                height_tokens = max(1, min(height_tokens, int(height_tokens * scale)))
                while width_tokens * height_tokens > budget:
                    if width_tokens >= height_tokens and width_tokens > 1:
                        width_tokens -= 1
                    elif height_tokens > 1:
                        height_tokens -= 1
                    else:
                        break
        return width_tokens, height_tokens

    def _preprocess_image(
        self, image: Image.Image, max_pixels: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        if not isinstance(image, Image.Image):
            raise TypeError(f"expected PIL.Image, got {type(image).__name__}")
        image = _convert_to_rgb(image)
        width_tokens, height_tokens = self._token_grid(image, max_pixels)
        patch_side = self.image_processor.patch_size * self.image_processor.merge_size
        new_w = width_tokens * patch_side
        new_h = height_tokens * patch_side

        if tvF is not None:
            tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()
            resized = tvF.resize(
                tensor, [new_h, new_w],
                interpolation=InterpolationMode.BICUBIC, antialias=True)
            x = resized.to(torch.float32)
        else:  # pragma: no cover
            resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
            x = torch.from_numpy(
                np.asarray(resized, dtype=np.float32)).permute(2, 0, 1).contiguous()
        mean = torch.tensor(DATASET_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(DATASET_STD, dtype=torch.float32).view(3, 1, 1)
        x = (x / 255.0 - mean) / std

        patch_size = self.image_processor.patch_size
        h_patches = new_h // patch_size
        w_patches = new_w // patch_size
        patches = x.view(
            3, h_patches, patch_size, w_patches, patch_size
        ).permute(1, 3, 0, 2, 4).reshape(
            h_patches * w_patches, 3 * patch_size * patch_size).contiguous()
        grid = torch.tensor([1, h_patches, w_patches], dtype=torch.long)
        tokens = (
            [self.image_token_id] * width_tokens + [self.image_break_token_id]
        ) * height_tokens
        tokens[-1] = self.image_end_token_id
        return patches, grid, tokens

    def __call__(
        self,
        input_ids=None,
        text: str | None = None,
        images=None,
        videos=None,
        return_tensors: str = "pt",
        images_kwargs: dict | None = None,
        **kwargs,
    ):
        if videos:
            raise ValueError("NemoChonk 只支持图片输入,不支持视频")
        if input_ids is None:
            if text is None:
                raise ValueError("NemoChonkProcessor requires input_ids or text")
            input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        elif isinstance(input_ids, torch.Tensor):
            input_ids = input_ids[0].tolist() if input_ids.ndim > 1 else input_ids.tolist()
        input_ids = [int(token) for token in input_ids]

        if images is None:
            images = []
        elif isinstance(images, Image.Image):
            images = [images]
        else:
            images = list(images)

        images_kwargs = dict(images_kwargs or {})
        max_pixels = images_kwargs.get("max_pixels", kwargs.get("max_pixels"))

        if not images:
            return {
                "input_ids": torch.tensor([input_ids], dtype=torch.long),
                "mm_token_type_ids": torch.zeros((1, len(input_ids)), dtype=torch.long),
            }

        placeholder_positions = [
            index for index, token in enumerate(input_ids)
            if token == self.image_token_id
        ]
        if len(placeholder_positions) != len(images):
            raise ValueError(
                f"input_ids carry {len(placeholder_positions)} image placeholder(s) "
                f"but {len(images)} image(s) were provided")
        if not placeholder_positions:
            raise ValueError("input_ids carry no image placeholders")

        expanded_ids: list[int] = []
        mm_token_types: list[int] = []
        patch_parts: list[torch.Tensor] = []
        grids: list[torch.Tensor] = []
        image_index = 0
        for token in input_ids:
            if token != self.image_token_id:
                expanded_ids.append(token)
                mm_token_types.append(0)
                continue
            patches, grid, image_tokens = self._preprocess_image(
                images[image_index], max_pixels)
            image_index += 1
            expanded_ids.extend(image_tokens)
            mm_token_types.extend(
                1 if image_token == self.image_token_id else 0
                for image_token in image_tokens)
            patch_parts.append(patches)
            grids.append(grid)

        return {
            "input_ids": torch.tensor([expanded_ids], dtype=torch.long),
            "mm_token_type_ids": torch.tensor([mm_token_types], dtype=torch.long),
            "pixel_values": torch.cat(patch_parts, dim=0),
            "image_grid_thw": torch.stack(grids, dim=0),
        }
