from dataclasses import dataclass

import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # [B, num_state_groups]:每条序列的状态块 id,和 KV 块共用同一个页池。
    # 和 block_tables 一样是 batch 元数据:模型侧只用它做索引,不查表、不同步。
    linear_slot_ids: torch.Tensor | None = None
    # prefill 的 cu_seqlens 主机副本:层内大量逻辑只需要每个序列的边界/长度,
    # 从主机列表直接算可以避免每层一次 GPU->CPU 同步(会打断整条流水线)。
    cu_seqlens_q_host: tuple[int, ...] | None = None
    cu_seqlens_k_host: tuple[int, ...] | None = None
    # 是否有序列带着前缀(chunked prefill / prefix cache):由调度侧在主机上算好。
    has_prefix: bool = False
    # GDN prefill 的 FLA chunk 索引 [total_chunks, 2]:预计算一次供 30 层复用,
    # 避免 FLA 内部每层 repeat_interleave 触发一次 GPU->CPU 同步。
    gdn_chunk_indices: torch.Tensor | None = None
    # prefill 的 QSA indexer 主机元数据:每个 token 的序列内绝对位置和所属序列号。
    prefill_token_pos: torch.Tensor | None = None
    prefill_token_req: torch.Tensor | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None, linear_slot_ids=None, cu_seqlens_q_host=None, cu_seqlens_k_host=None, has_prefix=False, gdn_chunk_indices=None, prefill_token_pos=None, prefill_token_req=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables, linear_slot_ids, cu_seqlens_q_host, cu_seqlens_k_host, has_prefix, gdn_chunk_indices, prefill_token_pos, prefill_token_req)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
