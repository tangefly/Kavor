"""Qwen4 MoE 里纯张量/纯函数的单测(不需要 GPU 和权重)。

QSA 的可见集合语义是这一段最容易写错的地方,单独覆盖:
选中的完整块 + 当前未满块到本 query 为止的尾巴。
"""

import os

import pytest
import torch

from kavor.kernels.attention.qsa import (
    build_mask as build_qsa_mask,
    expand_block_indices,
    selection_width as qsa_selection_width,
)


def _select_all_blocks(seq_len: int, ratio: int) -> torch.Tensor:
    """每个 query 选中它前面所有完整块(等价于 dense causal)。"""
    num_blocks = seq_len // ratio
    block_ids = torch.full((seq_len, num_blocks), -1, dtype=torch.long)
    for position in range(seq_len):
        complete = (position + 1) // ratio
        block_ids[position, :complete] = torch.arange(complete)
    return block_ids


def test_qsa_mask_with_full_budget_is_causal():
    ratio, seq_len = 4, 16
    mask = build_qsa_mask(_select_all_blocks(seq_len, ratio), seq_len, ratio)
    assert torch.equal(mask, torch.ones(seq_len, seq_len, dtype=torch.bool).tril())


def test_qsa_mask_drops_unselected_blocks_but_keeps_local_tail():
    ratio, seq_len = 4, 16
    block_ids = _select_all_blocks(seq_len, ratio)
    block_ids[block_ids == 1] = -1              # 所有 query 都不再选第二个块(token 4..7)
    mask = build_qsa_mask(block_ids, seq_len, ratio)

    # 位置 8 属于第 2 个块:被丢掉的整块(4..7)看不见,其它照旧
    assert not mask[8, 4] and not mask[8, 7]
    assert mask[8, 3] and mask[8, 8]
    # 位置 5 自己就在第 1 个块里:未满块的尾巴不受 budget 影响
    assert mask[5, 4] and mask[5, 5]
    assert not mask[5, 6]                       # 绝不看未来


def test_qsa_mask_handles_incomplete_last_block():
    """序列长度不是 compress_ratio 的整数倍时,尾块里的 token 不能越界、也不能凭空可见。"""
    ratio, seq_len = 4, 14                      # 3 个完整块 + 尾块(12, 13)
    block_ids = _select_all_blocks(seq_len, ratio)     # 宽 3(只有完整块)
    mask = build_qsa_mask(block_ids, seq_len, ratio)
    assert mask.shape == (seq_len, seq_len)
    assert torch.equal(mask, torch.ones(seq_len, seq_len, dtype=torch.bool).tril())

    # 把最后一个完整块丢掉:位置 12/13 只能靠"自己的未满块"看到 12、13,看不到 8..11
    block_ids[block_ids == 2] = -1
    mask = build_qsa_mask(block_ids, seq_len, ratio)
    assert not mask[12, 8] and not mask[12, 11]
    assert mask[12, 12] and mask[13, 12] and mask[13, 13]


def test_qsa_mask_has_no_tail_for_a_complete_own_block():
    """query 正好是完整块的最后一个 token 时,这个块没有"尾巴":没被选中就看不见。

    和 HF ``select_compression_indices`` 的 ``tail`` 定义一致(``num_complete_blocks``
    之后的那一段),也是 FlashInfer QSA kernel 的选 token 语义。
    """
    ratio, seq_len = 4, 16
    block_ids = _select_all_blocks(seq_len, ratio)
    block_ids[block_ids == 1] = -1              # 所有 query 都不选块 1(token 4..7)
    mask = build_qsa_mask(block_ids, seq_len, ratio)
    # 位置 7 在块 1 的末尾,块 1 完整且未选中 → 4..7 不可见
    assert not mask[7, 4] and not mask[7, 7]
    # 位置 5 所在块未满 → 4..5 作为尾巴可见
    assert mask[5, 4] and mask[5, 5]


def _expand_reference(seq_len: int, ratio: int, block_topk: int, keep_fn) -> torch.Tensor:
    """逐 query 的 (selected blocks[:block_topk], tail) 参考集合。"""
    selected = torch.full((seq_len, max(seq_len // ratio, 1)), -1, dtype=torch.long)
    for position in range(seq_len):
        visible = (position + 1) // ratio
        ids = [b for b in range(visible) if keep_fn(b)][:block_topk]
        selected[position, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return selected


def _check_expansion(seq_len: int, ratio: int, block_topk: int, keep_fn) -> None:
    selected = _expand_reference(seq_len, ratio, block_topk, keep_fn)
    padded = torch.full((seq_len, block_topk), -1, dtype=torch.long)
    width = min(selected.shape[1], block_topk)
    padded[:, :width] = selected[:, :width]
    positions = torch.arange(seq_len, dtype=torch.long)

    logical, counts = expand_block_indices(padded, positions, block_topk, ratio)
    assert logical.shape == (seq_len, qsa_selection_width(block_topk, ratio))
    reference = build_qsa_mask(selected[:, :seq_len // ratio], seq_len, ratio)

    for query in range(seq_len):
        got = {int(t) for t in logical[query] if t >= 0}
        want = set(reference[query].nonzero().flatten().tolist())
        assert got == want, f"query {query}: expanded {sorted(got)} != mask {sorted(want)}"
        assert int(counts[query]) == len(got)


def test_expand_matches_mask_semantics_with_full_budget():
    _check_expansion(16, 4, 512, lambda block: True)


def test_expand_matches_mask_when_a_block_is_dropped():
    _check_expansion(16, 4, 512, lambda block: block != 1)
    _check_expansion(14, 4, 512, lambda block: block != 2)


def test_expand_respects_the_budget_and_orders_selected_blocks_first():
    # 只选偶数块,budget 只够 4 个块
    _check_expansion(64, 4, 4, lambda block: block % 2 == 0)
    _check_expansion(9, 4, 512, lambda block: True)      # 2 个完整块 + 1 个尾巴 token


def test_expand_tail_is_empty_for_a_complete_own_block():
    # 位置 7 所在的块完整且未被选中:展开结果里不应出现 4..7
    _check_expansion(7, 4, 512, lambda block: block != 0)


# ---------------------------------------------------------------------------
# PLE 的 decode host 前处理(码表常驻 CPU,查表在 CUDA graph 外)
# ---------------------------------------------------------------------------

def _reference_decode_history(past: list[int], current: int, eos: int,
                              ngram_size: int) -> list[int]:
    """逐位复刻 ``Qwen4MoeTextPLELayer.token_history`` 在 decode(单 token 段)上的语义。"""
    tokens = torch.tensor(list(past) + [current])
    positions = torch.arange(tokens.numel())
    eos_positions = torch.where(tokens == eos, positions, -1)
    previous_eos = torch.nn.functional.pad(
        eos_positions.cummax(0).values[:-1], (1, 0), value=-1)
    position_in_segment = positions - (previous_eos + 1)
    history = []
    for shift in range(ngram_size):
        source = positions - shift
        value = tokens[source.clamp_min(0)]
        valid = (position_in_segment >= shift) & (source >= 0)
        history.append(int(torch.where(valid, value, eos)[-1]))
    return history


def test_ple_decode_history_matches_eager_token_history():
    pytest.importorskip("flash_attn")
    from kavor.models.qwen4_moe import Qwen4MoeTextPLELayer

    eos = 7
    cases = [
        ([1, 2], 3), ([eos, 2], 3), ([1, eos], 3),
        ([1, 2], eos), ([eos, eos], eos), ([eos, eos], 3),
    ]
    for past, current in cases:
        got = Qwen4MoeTextPLELayer._decode_history(past, current, eos)
        assert got == _reference_decode_history(past, current, eos, len(past) + 1), (
            past, current, got)


def test_ple_ngram_ids_match_reference_formula():
    pytest.importorskip("flash_attn")
    from kavor.models.qwen4_moe import ngram_ids_from_history

    ngram_size, heads_per_ngram = 3, 4
    num_heads = (ngram_size - 1) * heads_per_ngram
    multipliers = torch.tensor([101, 103, 107])
    vocab_sizes = torch.tensor([1009 + 13 * i for i in range(num_heads)])
    offsets = torch.tensor([0] + [1000 * (i + 1) for i in range(num_heads - 1)])
    history = torch.tensor([[1, 2, 3], [0, 0, 0], [999, 5, 7], [4, 4, 4]])

    got = ngram_ids_from_history(
        history, ngram_size, heads_per_ngram, multipliers, vocab_sizes, offsets)
    assert got.shape == (history.shape[0], num_heads)

    for row in range(history.shape[0]):
        for index in range(num_heads):
            ngram = 2 + index // heads_per_ngram
            mixed = int(history[row, 0]) * int(multipliers[0])
            for position in range(1, ngram):
                mixed ^= int(history[row, position]) * int(multipliers[position])
            expected = mixed % int(vocab_sizes[index]) + int(offsets[index])
            assert int(got[row, index]) == expected, (row, index)


# ---------------------------------------------------------------------------
# PLE 码表的 disk offload(参考 vLLM Qwen4Exp EngramConfig.disk_offload)
# ---------------------------------------------------------------------------

def _mock_ngram_dist(monkeypatch, tp_size: int = 1, tp_rank: int = 0) -> None:
    from kavor.models import qwen4_moe

    monkeypatch.setattr(qwen4_moe.dist, "get_world_size", lambda: tp_size)
    monkeypatch.setattr(qwen4_moe.dist, "get_rank", lambda: tp_rank)


def _write_ngram_checkpoint(path, rows: int, dim: int, parts: int):
    from safetensors.torch import save_file

    values = torch.linspace(-2.0, 2.0, rows * dim).reshape(rows, dim)
    weight = values.to(torch.float8_e4m3fn)
    scale = torch.tensor([0.25], dtype=torch.bfloat16)
    tensors = {
        f"shard_{index}.weight": shard.contiguous().clone()
        for index, shard in enumerate(weight.chunk(parts))
    }
    tensors["weight_scale"] = scale
    save_file(tensors, path)
    return weight, scale


def _make_disk_table(monkeypatch, tmp_path, *, tp_size: int = 1, tp_rank: int = 0,
                     rows: int = 24, dim: int = 16, parts: int = 3):
    pytest.importorskip("flash_attn")
    from safetensors import safe_open

    from kavor.models import qwen4_moe

    _mock_ngram_dist(monkeypatch, tp_size, tp_rank)
    path = tmp_path / "model.safetensors"
    weight, scale = _write_ngram_checkpoint(path, rows, dim, parts)
    table = qwen4_moe.NgramEmbeddingTable(rows, dim, disk_offload=True)
    assert table.weight.numel() == 0
    with safe_open(path, framework="pt") as checkpoint:
        for index in range(parts):
            table.load_shard(index, checkpoint.get_tensor(f"shard_{index}.weight"))
        table.weight_scale.data.copy_(checkpoint.get_tensor("weight_scale"))
    table.bind_disk_shards()
    reference = weight.to(torch.bfloat16) * scale
    return table, reference, path


def test_ngram_disk_offload_lookup_matches_resident_table(monkeypatch, tmp_path):
    table, reference, _ = _make_disk_table(monkeypatch, tmp_path)
    ids = torch.tensor(
        [[0, 8], [7, 9], [23, 23], [16, 0], [5, 18]], dtype=torch.long)

    want = reference[ids]
    assert torch.equal(table.lookup_host(ids), want)
    # forward 在 CPU 输入上也能跑通(结果搬回 ids.device)
    assert torch.equal(table(ids), want)

    empty = table.lookup_host(torch.empty((0, 2), dtype=torch.long))
    assert empty.shape == (0, 2, 16) and empty.dtype == torch.bfloat16


def test_ngram_disk_offload_handles_uneven_last_shard(monkeypatch, tmp_path):
    # 25 行切 3 片 → 9 / 9 / 7 行
    table, reference, _ = _make_disk_table(
        monkeypatch, tmp_path, rows=25, dim=16, parts=3)
    ids = torch.tensor([[8, 9], [16, 17], [24, 0]], dtype=torch.long)
    assert torch.equal(table.lookup_host(ids), reference[ids])


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_ngram_disk_offload_serves_full_rows_under_tp(monkeypatch, tmp_path, tp_rank):
    table, reference, _ = _make_disk_table(
        monkeypatch, tmp_path, tp_size=2, tp_rank=tp_rank)
    assert table.needs_tp_reduce is False
    ids = torch.tensor([[3, 21], [8, 8]], dtype=torch.long)
    # 每个 rank 都能拿到完整行,不依赖 all_reduce(这里没有初始化进程组)
    assert torch.equal(table.lookup_host(ids), reference[ids])
    assert torch.equal(table(ids), reference[ids])


def test_ngram_disk_offload_rejects_non_file_backed_shard(monkeypatch, tmp_path):
    pytest.importorskip("flash_attn")
    from kavor.models import qwen4_moe

    _mock_ngram_dist(monkeypatch)
    table = qwen4_moe.NgramEmbeddingTable(24, 16, disk_offload=True)
    weight = torch.zeros((8, 16), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="不是文件映射视图"):
        table.load_shard(0, weight)


def test_ngram_disk_offload_rejects_dtype_mismatch(monkeypatch, tmp_path):
    pytest.importorskip("flash_attn")
    from safetensors import safe_open
    from safetensors.torch import save_file

    from kavor.models import qwen4_moe

    _mock_ngram_dist(monkeypatch)
    path = tmp_path / "bf16.safetensors"
    save_file({"shard_0.weight": torch.zeros((8, 16), dtype=torch.bfloat16)}, path)
    table = qwen4_moe.NgramEmbeddingTable(24, 16, disk_offload=True)
    with safe_open(path, framework="pt") as checkpoint:
        with pytest.raises(ValueError, match="dtype"):
            table.load_shard(0, checkpoint.get_tensor("shard_0.weight"))


def test_ngram_disk_offload_rejects_incomplete_or_gapped_shards(monkeypatch, tmp_path):
    pytest.importorskip("flash_attn")
    from safetensors import safe_open

    from kavor.models import qwen4_moe

    _mock_ngram_dist(monkeypatch)
    path = tmp_path / "model.safetensors"
    _write_ngram_checkpoint(path, 24, 16, 3)
    with safe_open(path, framework="pt") as checkpoint:
        for indices, error in (([0, 1], "期望"), ([0, 2], "不连续")):
            table = qwen4_moe.NgramEmbeddingTable(24, 16, disk_offload=True)
            for index in indices:
                table.load_shard(index, checkpoint.get_tensor(f"shard_{index}.weight"))
            with pytest.raises(ValueError, match=error):
                table.bind_disk_shards()


def test_ngram_disk_offload_fails_on_truncated_file(monkeypatch, tmp_path):
    table, _, path = _make_disk_table(monkeypatch, tmp_path)
    # 文件末尾是 2 字节 weight_scale + 最后一片最后一行;裁掉 6 字节让最后一行读不满
    os.truncate(path, path.stat().st_size - 6)
    with pytest.raises(ValueError, match="截断"):
        table.lookup_host(torch.tensor([[23, 23]], dtype=torch.long))


def test_ngram_disk_offload_rejects_reload(monkeypatch, tmp_path):
    from safetensors import safe_open

    table, _, path = _make_disk_table(monkeypatch, tmp_path)
    with safe_open(path, framework="pt") as checkpoint:
        with pytest.raises(RuntimeError, match="重新加载"):
            table.load_shard(0, checkpoint.get_tensor("shard_0.weight"))
