"""QSA(query sparse attention)的设备侧算子、indexer 缓存和稀疏 kernel 调度。

Qwen4 的 full attention 不是普通 causal attention:每个 query 先用"压缩键"给每
``compress_ratio`` 个 token 组成的块打分,只保留 top ``block_topk`` 个块,然后只对
选中块的 token 做 GQA。模型侧只保留投影 / norm / rope 的权重,这个文件放三件事:

* :func:`expand_block_indices` 把块号展开成 FlashInfer QSA kernel 需要的
  ``[rows, width + 1]`` token 选择(末列是有效项数);
* :class:`QSAIndexerState` 维护选块所需的两个缓存 —— 按主 KV block table 寻址的
  压缩键 paged cache,以及每序列最近 ``compress_ratio`` 个原始 index key 的环;
* :func:`sparse_attention` 调度 FlashInfer ``qsa_sparse_paged_attention``。

:func:`build_mask` 是纯 CPU 的参考实现,单测用它校验选 token 语义。
"""

import math

import torch
from torch import nn

from kavor.utils.context import get_context


def selection_width(block_topk: int, compress_ratio: int) -> int:
    """Selected-token columns per query: ``block_topk`` blocks plus the open group's tail."""
    return block_topk * compress_ratio + compress_ratio - 1


def expand_block_indices(
    block_ids: torch.Tensor,
    token_positions: torch.Tensor,
    block_topk: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(T, block_topk)`` block ids → the per-query token selection of the QSA kernel.

    Column ``c`` of the first ``min(visible, block_topk) * ratio`` columns is token
    ``block_ids[c // ratio] * ratio + c % ratio``; the open (incomplete) group's
    causal tail follows. Invalid columns are ``-1`` and the returned count is the
    last column FlashInfer's ``qsa_sparse_paged_attention`` expects.

    ``visible = (position + 1) // ratio`` is the number of *complete* groups a
    query may score, matching ``build_mask``'s "selected blocks + local tail"
    semantics exactly.
    """
    device = block_ids.device
    width = selection_width(block_topk, compress_ratio)
    cols = torch.arange(width, device=device)
    seq_len = token_positions + 1
    visible = torch.div(seq_len, compress_ratio, rounding_mode="floor")
    expanded = torch.minimum(visible, torch.full_like(visible, block_topk)) * compress_ratio
    tail_start = visible * compress_ratio
    tail_count = seq_len - tail_start

    is_expanded = cols[None, :] < expanded[:, None]
    block_idx = (cols // compress_ratio).clamp_max(block_topk - 1)
    block = block_ids.gather(1, block_idx.expand(block_ids.shape[0], -1))
    token = torch.where(
        is_expanded,
        block * compress_ratio + cols % compress_ratio,
        tail_start[:, None] + (cols - expanded[:, None]),
    )
    is_tail = ((cols[None, :] >= expanded[:, None])
               & (cols[None, :] < (expanded + tail_count)[:, None]))
    valid = (is_expanded & (block >= 0)) | is_tail
    return torch.where(valid, token, token.new_full((), -1)), valid.sum(-1)


def build_mask(block_ids: torch.Tensor, seq_len: int, compress_ratio: int) -> torch.Tensor:
    """把 indexer 选出的块号拼成 ``(seq_len, seq_len)`` 的 bool 可见矩阵(参考实现)。

    每个 query 能看

    * 选中的**完整块**里的 token;
    * 自己所在的**未满块**里、位置不晚于自己的 token(尾巴,不受 budget 限制)。
      块是完整的(query 是该块最后一个 token)时**没有**尾巴——和 HF
      ``Qwen4ExpTextQSAIndexer`` 的 ``select_compression_indices`` 一致。

    这里额外再与一次 causal,选块逻辑错时也不会看到未来。
    """
    device = block_ids.device
    positions = torch.arange(seq_len, device=device)
    token_block = positions // compress_ratio
    num_blocks = seq_len // compress_ratio
    # 第二维按**块号**索引(不是 budget):没选满的 -1 和落在未满块里的 token 都丢到
    # 最后一列"垃圾桶",这样既不会越界,也不会被误判成可见。
    keep = torch.zeros(seq_len, num_blocks + 1, dtype=torch.bool, device=device)
    keep[positions[:, None],
         torch.where(block_ids >= 0, block_ids, num_blocks)] = True
    visible = keep[:, token_block.clamp_max(num_blocks)]
    visible &= (token_block < num_blocks)[None, :]
    # 未满块 = 完整块数之后的那一段((pos + 1) // ratio 个完整块)
    tail_start = ((positions + 1) // compress_ratio) * compress_ratio
    visible |= ((positions[None, :] >= tail_start[:, None])
                & (positions[None, :] <= positions[:, None]))
    return visible & (positions[None, :] <= positions[:, None])


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
    """对 q(以及可选的 k)做 partial RoPE:只转前 ``cos.shape[-1]`` 列。"""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rotated = torch.cat([(q_rope * cos) + (rotate_half(q_rope) * sin), q_nope], dim=-1)

    if k is None:
        return q_rotated
    k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
    k_rotated = torch.cat([(k_rope * cos) + (rotate_half(k_rope) * sin), k_nope], dim=-1)
    return q_rotated, k_rotated


def sparse_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    is_prefill: bool,
    output_gate: torch.Tensor,
    out: torch.Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """对 indexer 选中的 token 做 gated GQA(分页 KV)。

    ``selected`` 是 :func:`expand_block_indices` 的输出(``[rows, width + 1]``
    int32,末列是有效项数);FlashInfer 的 kernel 只读这些行,并把
    ``bf16(attention) * sigmoid(gate)`` 融在里面。

    延迟导入 flashinfer:模型/单测在 CPU 上也能 import 这个模块。
    """
    from flashinfer.sparse import qsa_sparse_paged_attention

    if out is None:
        out = torch.empty_like(query)
    qsa_sparse_paged_attention(
        query, k_cache, v_cache, selected, block_table, token_to_req,
        is_prefill, out=out, k_scale=k_scale, v_scale=v_scale,
        output_gate=output_gate,
    )
    return out


class QSAIndexerState(nn.Module):
    """选块所需的状态:压缩键 paged cache + 每序列 raw key 环。

    两个缓存都按主 KV 的 block table 寻址:

    * ``compressed_cache``:每 ``compress_ratio`` 个 token 一行压缩键,shape
      ``[num_blocks * rows_per_block, kv_heads, dim]``,和主 KV 同生命周期
      (prefix cache 共享 block 时压缩行也自动共享);
    * ``raw_ring``:每条运行序列最近 ``compress_ratio`` 个原始 index key,挂在页池的
      linear-state 槽位上,decode 用它补完当前正在拼的组。

    分块 prefill 的边界都对齐到 block_size(compress_ratio 的倍数),所以组不会跨
    chunk;每个 decode step 每条序列最多补完一个组。压缩键的 norm/rope 由调用方
    通过 ``compress_fn(mean_keys, group_positions)`` 提供,这个类不依赖模型层。
    """

    # CachePool 按这个协议把 raw_ring 绑到页池的 state 页上
    state_attr_names = ("raw_ring",)

    def __init__(self, compress_ratio: int, index_kv_heads: int, index_head_dim: int,
                 block_topk: int, dtype: torch.dtype):
        super().__init__()
        self.compress_ratio = int(compress_ratio)
        self.index_kv_heads = int(index_kv_heads)
        self.index_head_dim = int(index_head_dim)
        self.block_topk = int(block_topk)
        self.selection_width = selection_width(self.block_topk, self.compress_ratio)
        self.cache_dtype = dtype

        self.state_shapes = (
            (self.compress_ratio, self.index_kv_heads, self.index_head_dim),
        )
        self.state_dtypes = (dtype,)
        self.state_group = 0
        self.register_buffer("raw_ring", torch.empty(0), persistent=False)

        # 压缩键的 paged 缓存:CachePool 在 allocate 时按真实块数分配
        self.rows_per_block = 0
        self.compressed_cache = torch.empty(0)
        # padding 行(图里的补齐 batch)往这一行写压缩键,不碰真实序列
        self.dummy_row = 0

    # ---------------- CachePool 协议 ----------------

    def extra_cache_bytes(self, block_size: int) -> int:
        rows = block_size // self.compress_ratio
        return rows * self.index_kv_heads * self.index_head_dim * self.cache_dtype.itemsize

    def bind_extra_cache(self, layout):
        assert layout.block_size % self.compress_ratio == 0, (
            f"kvcache block size ({layout.block_size}) must be a multiple of "
            f"compress_ratio ({self.compress_ratio})")
        # 页池最后一块固定留给 CUDA graph 的 padding(BlockManager 不分配它),
        # 它的第一行压缩键正好当 padding 行的写垃圾桶。
        assert layout.num_blocks >= 2 and layout.linear_modules, (
            "QSA 需要页池为线性注意力预留的 padding 块")
        self.rows_per_block = layout.block_size // self.compress_ratio
        self.compressed_cache = torch.empty(
            layout.num_blocks * self.rows_per_block,
            self.index_kv_heads, self.index_head_dim,
            dtype=layout.dtype, device="cuda",
        )
        self.dummy_row = (layout.num_blocks - 1) * self.rows_per_block

    def release_extra_cache(self):
        self.compressed_cache = torch.empty(0, device="cuda")
        self.rows_per_block = 0
        self.dummy_row = 0

    @property
    def cache_ready(self) -> bool:
        return (self.rows_per_block > 0 and self.compressed_cache.numel() > 0
                and self.raw_ring.numel() > 0)

    # ---------------- 缓存寻址 ----------------

    def _rows(self, block_table_row: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        """压缩块号 → 压缩缓存里的物理行(经主 KV 的 block table)。"""
        pages = block_table_row[group_ids // self.rows_per_block].to(torch.int64)
        return pages * self.rows_per_block + group_ids % self.rows_per_block

    def _token_positions_prefill(self) -> torch.Tensor:
        """每个 token 的序列内绝对位置(与 MRoPE 无关)。"""
        context = get_context()
        cu_q = context.cu_seqlens_q
        lengths = cu_q[1:] - cu_q[:-1]
        cached = (context.cu_seqlens_k[1:] - context.cu_seqlens_k[:-1]) - lengths
        lengths64 = lengths.to(torch.int64)
        # 段起点(prefix cache 命中后的 num_cached_tokens)+ 段内偏移
        starts = torch.repeat_interleave(cached.to(torch.int64), lengths64)
        row_starts = torch.repeat_interleave(cu_q[:-1].to(torch.int64), lengths64)
        return starts + torch.arange(cu_q[-1].item(), device=cu_q.device) - row_starts

    # ---------------- 缓存写入 ----------------

    def _store_prefill(self, raw_keys: torch.Tensor, positions: torch.Tensor,
                       compress_fn) -> None:
        context = get_context()
        cu_q = context.cu_seqlens_q.tolist()
        cu_k = context.cu_seqlens_k.tolist()
        slot_ids = context.linear_slot_ids[:, self.state_group]
        ratio = self.compress_ratio
        for seq_idx in range(len(cu_q) - 1):
            start_row, end_row = cu_q[seq_idx], cu_q[seq_idx + 1]
            length = end_row - start_row
            if length == 0:
                continue
            token_start = (cu_k[seq_idx + 1] - cu_k[seq_idx]) - length
            assert token_start % ratio == 0, (
                f"QSA prefill chunk starts at token {token_start}, which is not aligned "
                f"to compress_ratio={ratio}; chunk boundaries must be block-aligned")
            segment = raw_keys[start_row:end_row]
            num_groups = length // ratio
            if num_groups:
                mean = segment[: num_groups * ratio].reshape(
                    num_groups, ratio, self.index_kv_heads, self.index_head_dim
                ).float().mean(dim=1).to(segment.dtype)
                if positions.dim() == 1:
                    group_positions = positions[
                        start_row: start_row + num_groups * ratio: ratio]
                else:
                    group_positions = positions[
                        ..., start_row: start_row + num_groups * ratio: ratio]
                groups = compress_fn(mean, group_positions)
                first_group = token_start // ratio
                group_ids = torch.arange(
                    first_group, first_group + num_groups,
                    device=raw_keys.device, dtype=torch.int64)
                self.compressed_cache[
                    self._rows(context.block_tables[seq_idx], group_ids)] = groups

            # 下一个 chunk / decode step 需要最近的 ratio 个 raw key
            keep = min(ratio, length)
            slots = (token_start + length - keep
                     + torch.arange(keep, device=raw_keys.device)) % ratio
            self.raw_ring[slot_ids[seq_idx], slots] = segment[-keep:]

    def _store_decode(self, raw_keys: torch.Tensor, token_positions: torch.Tensor,
                      compress_fn) -> None:
        context = get_context()
        ratio = self.compress_ratio
        slot_ids = context.linear_slot_ids[:, self.state_group]
        slots = token_positions % ratio
        self.raw_ring[slot_ids, slots] = raw_keys

        # CUDA graph 里不能按"本步是否写满一组"裁剪(nonzero 是数据相关形状),
        # 所以每步对整批都写一次。未写满组的压缩键在写满前不会被 indexer 读到
        # (``visible`` 只数完整的组),写满那一步的均值会把它覆盖成正确值。
        # padding 行(token_positions < 0)写进保留块里的 dummy 行,不碰真实序列。
        valid = token_positions >= 0
        positions = torch.where(valid, token_positions, torch.zeros_like(token_positions))
        group_ids = positions // ratio
        values = self.raw_ring[slot_ids]                            # (n, ratio, kv, dim)
        mean = values.float().mean(dim=1).to(values.dtype)          # (n, kv, dim)
        # 纯文本 decode:块起点就是逻辑位置 g * ratio
        groups = compress_fn(mean, (group_ids * ratio).float())
        block_table = context.block_tables
        row_ids = torch.arange(group_ids.numel(), device=group_ids.device)
        pages = block_table[row_ids, group_ids // self.rows_per_block].to(torch.int64)
        rows = pages.clamp_min(0) * self.rows_per_block + group_ids % self.rows_per_block
        rows = torch.where(valid, rows, torch.full_like(rows, self.dummy_row))
        self.compressed_cache[rows] = groups

    # ---------------- 选块 ----------------

    def _score_and_select(self, scores: torch.Tensor, visible: torch.Tensor,
                          group_ids: torch.Tensor, block_ids: torch.Tensor) -> None:
        """把 (rows, G) 的分数按 budget 取 top-k,写进 ``block_ids``(有效项在前,-1 补位)。"""
        scores = scores.masked_fill(group_ids[None, :] >= visible[:, None], float("-inf"))
        k = min(self.block_topk, scores.shape[-1])
        top_scores, top_idx = scores.topk(k, dim=-1)
        top_idx = top_idx.masked_fill(top_scores == float("-inf"), -1)
        block_ids[: scores.shape[0], :k] = top_idx.to(torch.int32)

    def _select(self, q: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        context = get_context()
        num_tokens = q.shape[0]
        block_ids = torch.full(
            (num_tokens, self.block_topk), -1, dtype=torch.int32, device=q.device)
        block_table = context.block_tables

        if context.is_prefill:
            cu_q = context.cu_seqlens_q.tolist()
            for seq_idx in range(len(cu_q) - 1):
                start_row, end_row = cu_q[seq_idx], cu_q[seq_idx + 1]
                length = end_row - start_row
                if length == 0:
                    continue
                visible = (token_positions[start_row:end_row] + 1) // self.compress_ratio
                num_groups = int(visible.max())
                if num_groups == 0:
                    continue
                group_ids = torch.arange(num_groups, device=q.device)
                keys = self.compressed_cache[
                    self._rows(block_table[seq_idx], group_ids)].float().squeeze(1)
                # 分数矩阵 (rows, heads, groups) 的 fp32 中间量按 token 分块控制
                rows_per_chunk = max(1, 8_000_000 // (q.shape[1] * num_groups))
                for row_start in range(start_row, end_row, rows_per_chunk):
                    row_end = min(row_start + rows_per_chunk, end_row)
                    query = q[row_start:row_end].float()
                    scores = torch.einsum("thd,gd->thg", query, keys)
                    scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
                    local = row_start - start_row
                    self._score_and_select(
                        scores, visible[local: local + row_end - row_start],
                        group_ids, block_ids[row_start:row_end])
            return block_ids

        visible = (token_positions + 1) // self.compress_ratio
        # Graph capture cannot read visible.max() (host sync, and context_lens is
        # still 0 during capture), so the full static block-table width is scored
        # and groups past the real context are masked with -inf below.
        num_groups = block_table.size(1) * self.rows_per_block
        group_ids = torch.arange(num_groups, device=q.device)
        # Chunk rows and groups under a fixed element budget. The gathered-key
        # tensor then has roughly the same size for every block-table width, so
        # CUDA graphs of different widths can share one private pool instead of
        # each reserving its own G-wide scratch.
        elements = 4_000_000
        scores = q.new_empty((num_tokens, q.shape[1], num_groups),
                             dtype=torch.float32)
        rows_per_step = max(1, elements // (num_groups * self.index_head_dim))
        for row_start in range(0, num_tokens, rows_per_step):
            row_end = min(row_start + rows_per_step, num_tokens)
            rows_in_chunk = row_end - row_start
            group_step = max(1, elements // (rows_in_chunk * self.index_head_dim))
            for g_start in range(0, num_groups, group_step):
                g_end = min(g_start + group_step, num_groups)
                gids = group_ids[g_start:g_end]
                pages = block_table[row_start:row_end,
                                    gids // self.rows_per_block].to(torch.int64)
                # Unallocated block-table columns are -1; clamping to 0 keeps the
                # gather in bounds, and those groups are masked out anyway.
                rows = pages.clamp_min(0) * self.rows_per_block + (
                    gids % self.rows_per_block)[None, :]
                keys = self.compressed_cache[rows].float().squeeze(2)   # (b, g, dim)
                scores[row_start:row_end, :, g_start:g_end] = torch.einsum(
                    "bhd,bgd->bhg", q[row_start:row_end].float(), keys)
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
        self._score_and_select(scores, visible, group_ids, block_ids)
        return block_ids

    # ---------------- 前向 ----------------

    def update_and_select(self, q: torch.Tensor, raw_keys: torch.Tensor,
                          positions: torch.Tensor | None,
                          compress_fn) -> torch.Tensor | None:
        """更新两个缓存并返回 ``[T, selection_width + 1]`` 的 token 选择(末列是有效数)。

        ``None`` 表示没有可用的页池/块表(预热或空 batch),调用方退回 dense flash。
        """
        context = get_context()
        num_tokens = q.shape[0]
        if (num_tokens == 0 or positions is None or not self.cache_ready
                or context.block_tables is None):
            return None

        if context.is_prefill:
            token_positions = self._token_positions_prefill()
            self._store_prefill(raw_keys, positions, compress_fn)
        else:
            token_positions = (context.context_lens - 1).to(torch.int64)
            self._store_decode(raw_keys, token_positions, compress_fn)

        block_ids = self._select(q, token_positions)
        selected, counts = expand_block_indices(
            block_ids, token_positions, self.block_topk, self.compress_ratio)
        return torch.cat((selected, counts.unsqueeze(-1)), dim=-1).to(torch.int32)
