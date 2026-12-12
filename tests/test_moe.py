"""MoE fused-expert kernel tests (GPU only)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

from kavor.kernels.moe import (  # noqa: E402
    aligned_num_blocks,
    fused_moe,
    moe_align_block_size,
    moe_topk_router,
    torch_fused_moe,
)

DEV = "cuda"
E, TOP_K = 256, 8
H, L = 2048, 256


def _make_case(num_tokens, fp8=True, seed=0, ids=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, H, generator=g).to(DEV).to(torch.bfloat16)
    if ids is None:
        ids = torch.randint(0, E, (num_tokens, TOP_K), generator=g, dtype=torch.int32)
    ids = ids.to(DEV)
    weights = torch.softmax(torch.randn(num_tokens, TOP_K, generator=g), dim=-1).to(DEV)
    if fp8:
        gate_up = (torch.randn(E, 2 * L, H, generator=g) * 0.02).to(DEV).to(torch.float8_e4m3fn)
        down = (torch.randn(E, H, L, generator=g) * 0.02).to(DEV).to(torch.float8_e4m3fn)
        gate_up_scale = (torch.rand(E, 2 * L // 128, H // 128, generator=g) * 0.05 + 0.01).to(DEV)
        down_scale = (torch.rand(E, H // 128, L // 128, generator=g) * 0.05 + 0.01).to(DEV)
    else:
        gate_up = (torch.randn(E, 2 * L, H, generator=g) * 0.02).to(DEV).to(torch.bfloat16)
        down = (torch.randn(E, H, L, generator=g) * 0.02).to(DEV).to(torch.bfloat16)
        gate_up_scale = down_scale = None
    return x, ids, weights, gate_up, gate_up_scale, down, down_scale


@pytest.mark.parametrize("num_tokens", [1, 7, 64, 512])
@pytest.mark.parametrize("fp8", [False, True])
def test_fused_moe_matches_reference(num_tokens, fp8):
    args = _make_case(num_tokens, fp8=fp8)
    with torch.no_grad():
        ref = torch_fused_moe(*args)
        out = fused_moe(*args)
    assert out.dtype == args[0].dtype
    torch.testing.assert_close(out.float(), ref, rtol=0.15 if fp8 else 2e-2,
                               atol=2e-2 if fp8 else 1e-2)


def test_fused_moe_handles_skewed_and_colliding_routes():
    collide = torch.zeros(4, TOP_K, dtype=torch.int32)      # all slots -> expert 0
    spread = torch.arange(4 * TOP_K, dtype=torch.int32).reshape(4, TOP_K) % E
    for ids in (collide, spread):
        args = _make_case(4, fp8=True, ids=ids)
        with torch.no_grad():
            torch.testing.assert_close(fused_moe(*args).float(), torch_fused_moe(*args),
                                       rtol=0.15, atol=2e-2)


@pytest.mark.parametrize("num_tokens", [1, 8, 64])
def test_aligned_num_blocks_covers_every_live_block(num_tokens):
    _, ids, *_ = _make_case(num_tokens, fp8=False)
    num_slots = num_tokens * TOP_K
    for block_m in (16, 32, 64):
        num_blocks = aligned_num_blocks(num_slots, E, block_m)
        sorted_ids, expert_ids, slot_rows = moe_align_block_size(ids, E, block_m)
        assert sorted_ids.numel() == num_blocks * block_m
        assert expert_ids.numel() == num_blocks
        assert slot_rows.numel() == num_slots
        # slot_rows is a permutation of the slots onto the live aligned rows.
        live_rows = slot_rows.long()
        assert torch.unique(live_rows).numel() == num_slots
        token_of_slot = torch.arange(num_slots, device=DEV) // TOP_K
        assert torch.equal(sorted_ids[live_rows], token_of_slot.int())
        counts = torch.bincount(ids.flatten().long(), minlength=E)
        live = int((torch.div(counts + block_m - 1, block_m, rounding_mode="floor")).sum())
        # Live blocks fit in the capped grid, and every slot lands in the buffer.
        assert live <= num_blocks
        assert int((expert_ids >= 0).sum()) == live
        assert int((sorted_ids != num_tokens).sum()) == num_slots


@pytest.mark.parametrize("num_tokens", [1, 7, 64])
def test_topk_router_matches_reference(num_tokens):
    torch.manual_seed(0)
    logits = (torch.randn(num_tokens, E, device=DEV) * 2).to(torch.bfloat16)
    weights, ids = moe_topk_router(logits, TOP_K)

    probs = torch.softmax(logits.float(), dim=-1)
    ref_weights, ref_ids = torch.topk(probs, TOP_K, dim=-1)
    ref_weights = ref_weights / ref_weights.sum(-1, keepdim=True)
    torch.testing.assert_close(weights, ref_weights.to(weights.dtype),
                               rtol=0.0, atol=0.0)
    # bf16 logits can tie; both sides then pick the same value multiset.
    got = torch.gather(logits, 1, ids.long()).float().sort(-1).values
    ref = torch.gather(logits, 1, ref_ids).float().sort(-1).values
    assert torch.equal(got, ref)
    order = ids.sort(-1).values
    assert (order[:, 1:] != order[:, :-1]).all()


def test_topk_router_sanitizes_non_finite_logits():
    """NaN/Inf 行(例如 padding 行读到脏状态)必须仍给出合法专家号。

    修复前:整行 NaN 时 top-k 比较全部为 false,kernel 会写出 id == num_experts,
    后续 align/scatter 越界写,触发 illegal memory access。
    """
    logits = torch.zeros(3, E, device=DEV, dtype=torch.bfloat16)
    logits[0] = float("nan")
    logits[1] = float("inf")
    logits[2, 7] = 3.0                     # 正常行
    weights, ids = moe_topk_router(logits, TOP_K)
    assert ids.min() >= 0 and ids.max() < E
    assert bool(torch.isfinite(weights).all())
    # 全非法行的回退是确定性的:依次取最小的专家号
    assert torch.equal(ids[0], torch.arange(TOP_K, dtype=ids.dtype, device=DEV))


def test_align_block_size_clamps_out_of_range_expert_ids():
    """越界专家号不能再写进 counts/pad/row 之外的地址。"""
    ids = torch.tensor([[0, 1, E, -1, 2, 3, 4, E]], dtype=torch.int32, device=DEV)
    sorted_ids, expert_ids, slot_rows = moe_align_block_size(ids, E, 16)
    num_rows = expert_ids.numel() * 16
    assert int(slot_rows.min()) >= 0 and int(slot_rows.max()) < num_rows
    assert int(sorted_ids.min()) >= 0 and int(sorted_ids.max()) <= ids.shape[0]
    assert -1 <= int(expert_ids.min()) and int(expert_ids.max()) < E


def test_fused_moe_is_deterministic():
    """No atomics on the token output: repeated calls are bitwise identical."""
    args = _make_case(64, fp8=True)
    with torch.no_grad():
        first = fused_moe(*args)
        second = fused_moe(*args)
    assert torch.equal(first, second)


def test_fused_moe_cuda_graph_replay():
    args = _make_case(8, fp8=True)
    with torch.no_grad():
        ref = fused_moe(*args)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fused_moe(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fused_moe(*args)
        graph.replay()
        torch.cuda.synchronize()
    # atomics are order-dependent; allow ULP drift.
    torch.testing.assert_close(out, ref, rtol=0.0, atol=1e-5)
