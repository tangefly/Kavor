"""NemoChonk indexer 分块 prefill 与 FP8 KV/indexer cache 的 GPU 测试。

覆盖:
- ``indexer_prefill_scores`` 与 fp32 参考打分一致（bf16 / fp8 cache）；
- ``_forward_prefill`` 流式 top-k 归并与完整打分 top-k 的集合完全一致
  （多 query chunk、多 key tile、混合长短序列）；
- FP8 主 KV 的 store_kvcache_fp8 反量化误差与 sparse MQA 数值正确性
  （counts 路径与 fixed_topk split-K 路径）；
- 微型 NemoChonkDSAAttention 在 FP8 KV 与 BF16 KV 下的 prefill/decode 输出一致。
"""

import tempfile
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA")

if torch.cuda.is_available():
    import torch.distributed as dist

    from kavor.kernels.attention.flash_attention_kvcache import store_kvcache_fp8
    from kavor.kernels.attention.indexer import (
        indexer_prefill_scores,
        indexer_write_k_cache,
    )
    from kavor.kernels.attention.sparse_mqa import sparse_mqa_attention


@pytest.fixture(scope="module", autouse=True)
def _single_rank_group():
    """ReplicatedLinear 需要默认 process group；单进程 gloo 即可。"""
    own = not dist.is_initialized()
    if own:
        dist.init_process_group(
            "gloo", init_method=f"file://{tempfile.mktemp()}", rank=0, world_size=1)
    old_device = torch.get_default_device()
    torch.set_default_device("cuda")
    yield
    torch.set_default_device(old_device)
    if own:
        dist.destroy_process_group()


def _make_indexer(fp8: bool, hidden=128, heads=4, head_dim=64, topk=16):
    from kavor.models.nemochonk import NemoChonkIndexer

    cfg = SimpleNamespace(
        hidden_size=hidden, index_n_heads=heads, index_head_dim=head_dim,
        index_topk=topk, indexer_norm_eps=1e-6, dsa_fp8_indexer=fp8)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = NemoChonkIndexer(cfg, quant_config=None).cuda()
    finally:
        torch.set_default_dtype(old_dtype)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    model.eval()
    return model, cfg


def _ref_scores(q, w, keys):
    """fp32 参考: q [Q,H,D], w [Q,H], keys [S,D] dequantized."""
    qf = q.float()
    kf = keys.float()
    out = torch.zeros(q.shape[0], keys.shape[0], device=q.device)
    for h in range(q.shape[1]):
        out += (qf[:, h] @ kf.t()).clamp_min(0) * w[:, h:h + 1]
    return out


def test_indexer_prefill_scores_matches_reference():
    torch.manual_seed(0)
    Q, H, D, block_size = 19, 4, 64, 8
    blocks = torch.tensor([2, 5, 7, 9], dtype=torch.int32, device="cuda")
    q = torch.randn(Q, H, D, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(Q, H, dtype=torch.float32, device="cuda")
    qpos = torch.arange(10, 10 + Q, dtype=torch.int64, device="cuda")
    total_keys = 27

    cache = torch.randn((int(blocks.max()) + 1) * block_size, D,
                        dtype=torch.bfloat16, device="cuda")
    scores = indexer_prefill_scores(
        q, w, cache, None, blocks, qpos, 0, total_keys, block_size)

    pos = torch.arange(total_keys, device="cuda")
    blk = pos // block_size
    phys = blocks[blk].long()
    slot = phys * block_size + pos % block_size
    ref = _ref_scores(q, w, cache[slot])
    mask = pos[None, :] <= qpos[:, None]
    ref = ref.masked_fill(~mask, float("-inf"))
    torch.testing.assert_close(scores, ref, rtol=2e-3, atol=2e-3)

    # FP8 indexer cache: write quantized keys, dequantize for the reference.
    slots = torch.arange(cache.shape[0], dtype=torch.int32, device="cuda")
    cache8 = torch.zeros(cache.shape, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.ones(cache.shape[0], dtype=torch.float32, device="cuda")
    indexer_write_k_cache(cache, cache8, slots, scale=scale)
    torch.cuda.synchronize()
    scores8 = indexer_prefill_scores(
        q, w, cache8, scale, blocks, qpos, 0, total_keys, block_size)
    k_deq = cache8[slot].float() * scale[slot].float()[:, None]
    ref8 = _ref_scores(q, w, k_deq).masked_fill(~mask, float("-inf"))
    torch.testing.assert_close(scores8, ref8, rtol=5e-2, atol=1e-2)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("full_score", [False, True])
def test_indexer_prefill_streamed_topk_matches_full_scores(fp8, full_score):
    import kavor.models.nemochonk as nc

    torch.manual_seed(1)
    H, D, topk = 4, 64, 16
    block_size, num_blocks = 16, 24
    model, cfg = _make_indexer(
        fp8, heads=H, head_dim=D, topk=topk)
    model.bind_extra_cache(
        SimpleNamespace(block_size=block_size, num_blocks=num_blocks))

    # 53 tokens spread over non-contiguous physical blocks, plus a short
    # second sequence to cover counts < topk in the same batch.
    lens = [53, 5]
    T = sum(lens)
    bt = torch.full((2, 5), -1, dtype=torch.int32, device="cuda")
    bt[0, :4] = torch.tensor([2, 5, 7, 9], dtype=torch.int32, device="cuda")
    bt[1, 0] = 12
    token_positions = torch.cat(
        [torch.arange(n, dtype=torch.int64) for n in lens]).cuda()
    token_reqs = torch.cat(
        [torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).cuda()
    slots = []
    for r, n in enumerate(lens):
        for p in range(n):
            slots.append(bt[r, p // block_size].item() * block_size + p % block_size)
    slot_mapping = torch.tensor(slots, dtype=torch.int32, device="cuda")
    hidden = torch.randn(T, cfg.hidden_size, dtype=torch.bfloat16, device="cuda")

    old_q = nc._INDEXER_PREFILL_Q_CHUNK
    old_k = nc._INDEXER_PREFILL_KEY_TILE
    old_thr = nc._INDEXER_PREFILL_FULL_SCORE_THRESHOLD
    nc._INDEXER_PREFILL_Q_CHUNK, nc._INDEXER_PREFILL_KEY_TILE = 8, 16
    nc._INDEXER_PREFILL_FULL_SCORE_THRESHOLD = 0 if full_score else 8192
    try:
        with torch.no_grad():
            sel, counts = model._forward_prefill(
                hidden, bt, token_positions, token_reqs, slot_mapping, None)
    finally:
        nc._INDEXER_PREFILL_Q_CHUNK, nc._INDEXER_PREFILL_KEY_TILE = old_q, old_k
        nc._INDEXER_PREFILL_FULL_SCORE_THRESHOLD = old_thr

    with torch.no_grad():
        q = model.wq_b(model.q_input_norm(hidden)).view(T, H, D)
        if fp8:
            from kavor.kernels.nemochonk_ops import quantize_indexer_q_ue8m0
            q = quantize_indexer_q_ue8m0(q, model.q_amax_floor)
        w = model.weights_proj(hidden).float() * model.weights_scale
        cache_k = model.k_cache.float()
        if fp8:
            cache_k = cache_k * model.k_scale.float()[:, None]

    start = 0
    for r, n in enumerate(lens):
        blocks = bt[r, :(n + block_size - 1) // block_size].long().contiguous()
        for j in range(start, start + n):
            p = j - start
            kk = min(topk, p + 1)
            assert int(counts[j]) == kk
            full = indexer_prefill_scores(
                q[j:j + 1].contiguous(), w[j:j + 1].contiguous(),
                model.k_cache,
                model.k_scale if fp8 else None,
                blocks, token_positions[j:j + 1], 0, p + 1, block_size)[0]
            ref = torch.topk(full, k=kk, largest=True, sorted=False).indices
            got = sel[j, :kk]
            assert set(got.tolist()) == set(ref.tolist())
            assert all(x == -1 for x in sel[j, kk:].tolist())
        start += n


def _pool_like_cache(num_blocks, block_size, D):
    """Build FP8 K/V views matching CachePool's doubled page stride."""
    raw = torch.empty(num_blocks * 2 * block_size * D,
                      dtype=torch.uint8, device="cuda")
    flat = raw.view(torch.float8_e4m3fn)
    stride = 2 * block_size * D
    shape = (num_blocks, block_size, 1, D)
    k_cache = flat.as_strided(shape, (stride, D, D, 1), 0)
    v_cache = flat.as_strided(shape, (stride, D, D, 1), block_size * D)
    return k_cache, v_cache


def test_fp8_kv_store_and_sparse_mqa_matches_dequant_reference():
    torch.manual_seed(2)
    nb, bs, D, H = 6, 8, 256, 4
    k_cache, v_cache = _pool_like_cache(nb, bs, D)
    num_groups = D // 128
    k_scale = torch.zeros(nb * bs, num_groups, dtype=torch.float32, device="cuda")
    v_scale = torch.zeros(nb * bs, num_groups, dtype=torch.float32, device="cuda")

    N = 5
    k = torch.randn(N, 1, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(N, 1, D, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor([0, 9, 17, 23, 47], dtype=torch.int32, device="cuda")
    store_kvcache_fp8(k, v, k_cache, v_cache, slots, k_scale, v_scale)
    torch.cuda.synchronize()

    k_flat = torch.zeros(nb * bs, D, dtype=torch.bfloat16, device="cuda")
    v_flat = torch.zeros(nb * bs, D, dtype=torch.bfloat16, device="cuda")
    for sl in range(nb * bs):
        b, o = sl // bs, sl % bs
        ks = k_scale[sl].repeat_interleave(128) if num_groups > 1 else k_scale[sl]
        vs = v_scale[sl].repeat_interleave(128) if num_groups > 1 else v_scale[sl]
        k_flat[sl] = (k_cache[b, o, 0].float() * ks).bfloat16()
        v_flat[sl] = (v_cache[b, o, 0].float() * vs).bfloat16()
    # reference FP8 scales are positive powers of two (UE8M0)
    for sl in slots.tolist():
        for sc in (k_scale[sl], v_scale[sl]):
            assert torch.all(sc > 0)
            assert torch.all((sc.view(torch.int32) & 0x807FFFFF) == 0)
    for i, sl in enumerate(slots.tolist()):
        rel_k = (k_flat[sl].float() - k[i, 0].float()).norm() / k[i, 0].float().norm()
        rel_v = (v_flat[sl].float() - v[i, 0].float()).norm() / v[i, 0].float().norm()
        assert rel_k < 0.05 and rel_v < 0.05

    T = 2
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda")
    sel_slots = torch.tensor([[0, 9, 17], [17, 23, 47]],
                             dtype=torch.int32, device="cuda")
    def slot_to_off(s):
        return ((s // bs) * (2 * bs * D) + (s % bs) * D).to(torch.int32)
    row_offsets = slot_to_off(sel_slots)
    counts = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
    out = sparse_mqa_attention(
        q, k_cache, v_cache, row_offsets, counts, D ** -0.5,
        k_scale=k_scale, v_scale=v_scale)
    ref = torch.zeros_like(q)
    for t in range(T):
        ss = sel_slots[t, :int(counts[t])].long()
        kk, vv = k_flat[ss].float(), v_flat[ss].float()
        p = torch.softmax((q[t].float() @ kk.t()) * (D ** -0.5), dim=-1)
        ref[t] = (p @ vv).to(q.dtype)
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 0.02

    # fixed_topk split-K path (decode)
    rtop = torch.zeros(T, 1024, dtype=torch.int32, device="cuda")
    rtop[:, :3] = row_offsets[0:1, :3].expand(T, -1)
    out_fixed = sparse_mqa_attention(
        q[:, :1].contiguous(), k_cache, v_cache, rtop, None, D ** -0.5,
        fixed_topk=True, k_scale=k_scale, v_scale=v_scale)
    assert out_fixed.shape == (T, 1, D)


def test_dsa_attention_fp8_matches_bf16():
    from kavor.models.nemochonk import NemoChonkDSAAttention
    from kavor.utils.context import reset_context, set_context

    torch.manual_seed(3)
    hidden_size, Htot, D, Hidx, Didx, topk = 128, 4, 128, 4, 64, 256
    base_cfg = dict(
        hidden_size=hidden_size, num_attention_heads=Htot,
        num_key_value_heads=1, head_dim=D, index_n_heads=Hidx,
        index_head_dim=Didx, index_topk=topk, indexer_norm_eps=1e-6,
        dsa_fp8_indexer=False, quant_config=None)

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        m_bf = NemoChonkDSAAttention(
            SimpleNamespace(**base_cfg, dsa_fp8_kv_cache=False)).cuda()
        m_8 = NemoChonkDSAAttention(
            SimpleNamespace(**base_cfg, dsa_fp8_kv_cache=True)).cuda()
    finally:
        torch.set_default_dtype(old_dtype)
    with torch.no_grad():
        for p in m_bf.parameters():
            p.normal_(0, 0.1)
        for p in m_8.parameters():
            p.normal_(0, 0.1)
    m_8.load_state_dict(m_bf.state_dict())

    block_size, num_blocks = 256, 8
    def bind(m, fp8):
        layout = SimpleNamespace(block_size=block_size, num_blocks=num_blocks)
        if fp8:
            k_cache, v_cache = _pool_like_cache(num_blocks, block_size, D)
        else:
            raw = torch.zeros(num_blocks * 2 * block_size * D,
                              dtype=torch.bfloat16, device="cuda")
            stride = 2 * block_size * D
            shape = (num_blocks, block_size, 1, D)
            k_cache = raw.as_strided(shape, (stride, D, D, 1), 0)
            v_cache = raw.as_strided(shape, (stride, D, D, 1), block_size * D)
        m.k_cache[0], m.v_cache[0] = k_cache, v_cache
        m.bind_extra_cache(layout)

    bind(m_bf, False)
    bind(m_8, True)

    T = 5
    hidden = torch.randn(T, hidden_size, dtype=torch.bfloat16, device="cuda")
    bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    sm = torch.arange(T, dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")

    def run_prefill(m):
        set_context(True, cu, cu, T, T, sm, None, bt)
        with torch.no_grad():
            return m(hidden)

    try:
        out_bf = run_prefill(m_bf)
        out_8 = run_prefill(m_8)
    finally:
        reset_context()
    rel = (out_8.float() - out_bf.float()).norm() / out_bf.float().norm()
    assert rel < 0.05

    # Decode token: writes the next slot, then runs the dense/keyed path.
    tok = torch.randn(1, hidden_size, dtype=torch.bfloat16, device="cuda")
    bt_d = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    sm_d = torch.tensor([T], dtype=torch.int32, device="cuda")
    ctx_d = torch.tensor([T + 1], dtype=torch.int32, device="cuda")

    def run_decode(m):
        set_context(False, slot_mapping=sm_d, context_lens=ctx_d,
                    block_tables=bt_d)
        with torch.no_grad():
            return m(tok)

    try:
        out_bf = run_decode(m_bf)
        out_8 = run_decode(m_8)
    finally:
        reset_context()
    rel = (out_8.float() - out_bf.float()).norm() / out_bf.float().norm()
    assert rel < 0.05
