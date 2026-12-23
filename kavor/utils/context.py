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
    # decode 时 NemoChonk 稠密 FP8 attention 的 paged 行偏移,同一 step 内 8 层共享。
    dense_row_offsets: torch.Tensor | None = None
    # prefill indexer 的 token 元数据主机副本:避免层内 .item() 逐块同步。
    prefill_token_pos_host: tuple[int, ...] | None = None
    prefill_token_req_host: tuple[int, ...] | None = None
    # 稠密 FP8 prefill attention 按 chunk 预计算的 paged 偏移,8 个 DSA 层共享。
    dense_prefill_chunks: tuple | None = None
    # GDP prefill 的 cu_seqlens CPU 副本,供 FLA prepare_chunk_indices 免同步复用。
    gdp_cu_seqlens_cpu: torch.Tensor | None = None
    # Precomputed FLA chunk index tables [num_chunks, 2] for the GDP prefill
    # kernels (chunk size 64 for q tokens and for num_householder-expanded k/v).
    gdp_chunk_indices: torch.Tensor | None = None
    gdp_chunk_indices_dp: torch.Tensor | None = None
    # Speculative verification processes a multi-token suffix through the
    # prefill kernel path, but only the accepted prefix becomes live state.
    # Stateful layers (GDP) defer state writes and capture their mixer inputs
    # so the accepted prefix can be replayed into the pool after acceptance.
    defer_linear_state: bool = False
    gdp_input_capture: list | None = None
    # Speculative verify runs multi-token rows through the fast decode kernels
    # for attention/MoE while stateful GDP mixers still process their per-token
    # recurrence. ``gdp_capture_store`` collects the projected q/k/v + decay/
    # beta so the accepted prefix can be replayed without re-running the trunk.
    verify_tokens: bool = False
    gdp_capture_store: object | None = None
    # Verification needs logits for every query token, not only each
    # sequence's last token.
    logits_all: bool = False
    # Consecutive decode rows that share one block table row (speculative
    # verify/refresh); lets the QSA indexer share key-cache loads across rows.
    decode_group_size: int = 1

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None, linear_slot_ids=None, cu_seqlens_q_host=None, cu_seqlens_k_host=None, has_prefix=False, gdn_chunk_indices=None, prefill_token_pos=None, prefill_token_req=None, prefill_token_pos_host=None, prefill_token_req_host=None, defer_linear_state=False, gdp_input_capture=None, verify_tokens=False, gdp_capture_store=None, logits_all=False, decode_group_size=1, gdp_chunk_indices=None, gdp_chunk_indices_dp=None):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        linear_slot_ids=linear_slot_ids,
        cu_seqlens_q_host=cu_seqlens_q_host,
        cu_seqlens_k_host=cu_seqlens_k_host,
        has_prefix=has_prefix,
        gdn_chunk_indices=gdn_chunk_indices,
        prefill_token_pos=prefill_token_pos,
        prefill_token_req=prefill_token_req,
        prefill_token_pos_host=prefill_token_pos_host,
        prefill_token_req_host=prefill_token_req_host,
        defer_linear_state=defer_linear_state,
        gdp_input_capture=gdp_input_capture,
        verify_tokens=verify_tokens,
        gdp_capture_store=gdp_capture_store,
        logits_all=logits_all,
        decode_group_size=decode_group_size,
        gdp_chunk_indices=gdp_chunk_indices,
        gdp_chunk_indices_dp=gdp_chunk_indices_dp,
    )

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
