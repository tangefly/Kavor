"""Qwen4 MoE 里纯张量/纯函数的单测(不需要 GPU 和权重)。

QSA 的可见集合语义是这一段最容易写错的地方,单独覆盖:
选中的完整块 + 当前未满块到本 query 为止的尾巴。
"""

import torch

from kavor.models.qwen4_moe import build_qsa_mask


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
