"""多模态 embedding 缓存与输入组装:池的 LRU/pin、可见切片、视觉塔分批。"""

from types import SimpleNamespace

import torch

from kavor.engine import mm_assembler
from kavor.engine.mm_assembler import ItemEmbeds, MMInputAssembler, VisibleSlice
from kavor.engine.mm_cache import MMCache, MMFeatureSpec
from kavor.engine.multimodal import MediaItem, MMInputs, ModalityData


def _spec(hidden=4, deepstack=0):
    return MMFeatureSpec(hidden=hidden, num_deepstack=deepstack, dtype=torch.float32)


def test_mm_cache_lru_pin_and_eviction():
    cache = MMCache(_spec(), num_rows=8, device="cpu")
    a = torch.zeros(3, 4)
    b = torch.ones(3, 4)
    assert cache.put(b"a", a, []).rows == 3
    cache.release(b"a")
    assert cache.put(b"b", b, []).rows == 3
    cache.release(b"b")

    # 访问 a 让它成为 MRU,淘汰应挑最旧的 b
    assert cache.acquire(b"a") is not None
    cache.release(b"a")
    assert list(cache.entries) == [b"b", b"a"]

    # 一次 6 行的写入:空闲只有 2 行,必须逐出 b
    entry = cache.put(b"c", torch.full((6, 4), 2.0), [])
    assert entry is not None and entry.start == 0
    assert list(cache.entries) == [b"c"]
    assert cache.evictions == 2          # 先逐出 b,腾出的空间仍不够 6 行,再逐出 a
    assert cache.used_rows == 6
    assert cache.free == [[6, 2]]


def test_mm_cache_pinned_entry_is_not_evicted():
    cache = MMCache(_spec(), num_rows=8, device="cpu")
    cache.put(b"a", torch.zeros(3, 4), [])
    cache.release(b"a")
    cache.put(b"b", torch.ones(3, 4), [])
    cache.release(b"b")
    assert cache.acquire(b"a") is not None       # pin a
    # 空闲 2 行,要 6 行只能逐出 b,b 腾出后也只有 5 行,不够 -> 失败
    assert cache.put(b"c", torch.zeros(6, 4), []) is None
    assert b"b" not in cache.entries and b"a" in cache.entries
    cache.release(b"a")
    assert cache.put(b"c", torch.zeros(6, 4), []) is not None


def test_mm_cache_rejects_item_larger_than_pool():
    cache = MMCache(_spec(), num_rows=4, device="cpu")
    assert cache.put(b"big", torch.zeros(5, 4), []) is None
    assert not cache.entries
    assert cache.used_rows == 0


def _make_seq(num_items=5, embed_rows=4, pixel_rows=100,
              cached=0, scheduled=None):
    items = [
        MediaItem(
            hash_id=bytes([index]),
            embed_rows=embed_rows,
            grid_start=index,
            grid_rows=1,
            pixel_start=index * pixel_rows,
            pixel_rows=pixel_rows,
        )
        for index in range(num_items)
    ]
    pixel_values = torch.cat([
        torch.full((pixel_rows, 2), float(index)) for index in range(num_items)
    ])
    runs = [(index * embed_rows, embed_rows) for index in range(num_items)]
    image = ModalityData(
        pixel_values=pixel_values,
        grid_thw=torch.zeros(num_items, 3, dtype=torch.long),
        placeholder_runs=runs,
        items=items,
    )
    if scheduled is None:
        scheduled = num_items * embed_rows
    return SimpleNamespace(
        is_multimodal=True,
        mm_inputs=MMInputs(image=image, video=None),
        num_cached_tokens=cached,
        num_scheduled_tokens=scheduled,
        stats=None,
    )


class FakeVisionModel:
    """按输入像素里的标记值给每个媒体项生成 embed_rows 行输出。"""

    def __init__(self, embed_rows=4, pixel_rows=100):
        self.embed_rows = embed_rows
        self.pixel_rows = pixel_rows
        self.calls: list[int] = []

    def get_mm_embeddings(self, pixel_values, grid_thw, modality="image"):
        self.calls.append(int(grid_thw.shape[0]))
        parts = []
        for index in range(grid_thw.shape[0]):
            marker = pixel_values[index * self.pixel_rows, 0]
            parts.append(marker.expand(self.embed_rows, 2))
        return torch.cat(parts, dim=0), []


def _make_assembler(model, cache=None):
    config = SimpleNamespace(vision_config=SimpleNamespace(
        spatial_merge_size=2, patch_size=16,
        in_channels=3, temporal_patch_size=2))
    assembler = MMInputAssembler(
        model, config, cache, rank=0, world_size=1, enable_log=False)
    assembler.device = torch.device("cpu")
    # 单卡/测试机上不走 NCCL,scatter 直接拼成局部像素
    assembler.scatter_pixels_to_ranks = lambda pixels, grid: torch.cat(pixels, dim=0)
    return assembler


def test_embed_path_chunks_misses_without_cache(monkeypatch):
    monkeypatch.setattr(mm_assembler, "VISION_MAX_PIXEL_ROWS", 250)
    model = FakeVisionModel()
    assembler = _make_assembler(model)
    seq = _make_seq(num_items=5)

    kwargs = assembler.prepare([seq])

    # 每个媒体 100 patch 行:250 行预算 -> 2 + 2 + 1
    assert model.calls == [2, 2, 1]
    assert "pixel_values" not in kwargs
    embeds = kwargs["image_embeds"]
    assert embeds.shape == (20, 2)
    # 顺序与媒体项一致,每项 4 行都是自己的标记值
    assert embeds[:, 0].tolist() == [float(i) for i in range(5) for _ in range(4)]
    assert kwargs["deepstack_image_embeds"] == []
    assert assembler.pins == []


def test_embed_path_partial_visibility_only_computes_needed_items(monkeypatch):
    monkeypatch.setattr(mm_assembler, "VISION_MAX_PIXEL_ROWS", 250)
    model = FakeVisionModel()
    assembler = _make_assembler(model)
    # 第二张图(位置 4..7)完全可见,其余在窗口外
    seq = _make_seq(num_items=5, cached=4, scheduled=4)

    kwargs = assembler.prepare([seq])

    assert model.calls == [1]
    embeds = kwargs["image_embeds"]
    assert embeds.shape == (4, 2)
    assert torch.all(embeds == 1.0)


def test_embed_path_cache_hits_skip_vision(monkeypatch):
    monkeypatch.setattr(mm_assembler, "VISION_MAX_PIXEL_ROWS", 250)
    model = FakeVisionModel()
    cache = MMCache(_spec(hidden=2), num_rows=64, device="cpu")
    assembler = _make_assembler(model, cache)
    seq = _make_seq(num_items=5)

    first = assembler.prepare([seq])
    assert model.calls == [2, 2, 1]
    assert len(cache.entries) == 5
    assert len(assembler.pins) == 5
    assert all(entry.ref_count == 1 for entry in cache.entries.values())
    assembler.release_pins()
    assert all(entry.ref_count == 0 for entry in cache.entries.values())

    second = assembler.prepare([seq])
    assert model.calls == [2, 2, 1]                 # 全部命中,视觉塔不再跑
    assert cache.hits == 5
    assert first["image_embeds"].tolist() == second["image_embeds"].tolist()
    assembler.release_pins()


def test_splice_visible_rows_preserves_deepstack_layout():
    merged_a = torch.arange(12, dtype=torch.float32).view(3, 4)
    ds_a = [torch.arange(6, dtype=torch.float32).view(3, 2)]
    merged_b = torch.arange(12, 24, dtype=torch.float32).view(3, 4)
    ds_b = [torch.arange(6, 12, dtype=torch.float32).view(3, 2)]
    resolved = {
        b"a": ItemEmbeds(merged_a, ds_a),
        b"b": ItemEmbeds(merged_b, ds_b),
    }
    rows = [
        VisibleSlice(None, SimpleNamespace(hash_id=b"a"), 1, 2),
        VisibleSlice(None, SimpleNamespace(hash_id=b"b"), 0, 1),
    ]
    assembler = SimpleNamespace()
    out = MMInputAssembler.splice_visible_rows(assembler, rows, resolved)
    assert out.merged.tolist() == merged_a[1:3].tolist() + merged_b[0:1].tolist()
    assert len(out.deepstack) == 1
    assert out.deepstack[0].tolist() == ds_a[0][1:3].tolist() + ds_b[0][0:1].tolist()
