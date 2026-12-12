"""P1 融合算子的 CPU 参考路径(没有 CUDA 时自动走 torch fallback)。

GPU 上还有一份 fused-vs-eager 的等价性脚本(见提交说明);这里保证 fallback 与
eager 的数学公式一致,以及两个激活的 gated norm 都走同一套语义。
"""

import pytest
import torch

from kavor.kernels.hyperconnection import (
    hc_fused_mix,
    hc_fused_supported,
    hc_inject,
    hc_mix_mean,
)
from kavor.kernels.layernorm import RMSNormGated, rmsnorm_gemma_grouped


def test_hc_mix_mean_matches_eager():
    torch.manual_seed(0)
    tokens, hc, hidden = 5, 4, 8
    up = torch.randn(tokens, hc * hidden)
    normed = torch.randn(tokens, hc * hidden)
    got = hc_mix_mean(up, normed, hc, hidden)
    want = (torch.sigmoid(up).unflatten(-1, (hc, hidden))
            * normed.unflatten(-1, (hc, hidden))).mean(dim=-2)
    assert torch.equal(got, want)


def test_hc_inject_matches_eager():
    torch.manual_seed(0)
    tokens, hc, hidden = 5, 4, 8
    block = torch.randn(tokens, hidden)
    weights = torch.rand(tokens, hc)
    residual = torch.randn(tokens, hc * hidden)
    got = hc_inject(block, weights, residual, hc, hidden)
    want = residual + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    assert torch.equal(got, want)


def test_grouped_gemma_rmsnorm_fallback_matches_eager():
    torch.manual_seed(0)
    tokens, groups, group_size = 3, 4, 8
    x = torch.randn(tokens, groups * group_size)
    weight = torch.randn(groups * group_size)
    got = rmsnorm_gemma_grouped(x, weight, 1e-6, group_size)

    xf = x.reshape(tokens, groups, group_size)
    want = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).reshape(tokens, -1)
    want = want * (1.0 + weight)
    assert torch.allclose(got, want)


def test_gated_rmsnorm_sigmoid_matches_eager():
    torch.manual_seed(0)
    norm = RMSNormGated(8, eps=1e-6, activation="sigmoid")
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.1)
    x = torch.randn(3, 8)
    gate = torch.randn(3, 8)
    got = norm(x, gate)

    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    h = norm.weight * h.to(x.dtype)
    want = (h * torch.sigmoid(gate.float())).to(x.dtype)
    assert torch.equal(got, want)


def test_gated_rmsnorm_rejects_unknown_activation():
    try:
        RMSNormGated(8, activation="relu")
    except ValueError:
        return
    raise AssertionError("unknown activation should be rejected")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_hc_fused_mix_matches_linear_chain():
    """小 batch 的融合 GEMV 链路 vs ``F.linear + silu + hc_mix_mean`` 链路。

    累加顺序不同,只能要求 bf16 末位量级的误差;形状/dtype/门控语义必须一致。
    """
    torch.manual_seed(0)
    tokens, hc, hidden, lowrank = 3, 4, 64, 32
    dev = "cuda"
    normed = torch.randn(tokens, hc * hidden, dtype=torch.bfloat16, device=dev)
    w_down = torch.randn(lowrank, hc * hidden, dtype=torch.bfloat16, device=dev) * 0.05
    w_up = torch.randn(hc * hidden, lowrank, dtype=torch.bfloat16, device=dev) * 0.05
    w_inj = torch.randn(hc, hc * hidden, dtype=torch.bfloat16, device=dev) * 0.05
    assert hc_fused_supported(normed, w_down, w_up, w_inj, hc, hidden)

    got_mixed, got_inj = hc_fused_mix(normed, w_down, w_up, w_inj, hc, hidden)
    mix = torch.nn.functional.silu(
        torch.nn.functional.linear(normed, w_down) / hc)
    want_mixed = (torch.sigmoid(torch.nn.functional.linear(mix, w_up))
                  .unflatten(-1, (hc, hidden))
                  * normed.unflatten(-1, (hc, hidden))).mean(dim=-2)
    want_inj = 2 * torch.sigmoid(torch.nn.functional.linear(normed, w_inj) / hc)

    assert got_mixed.dtype == torch.bfloat16 and got_inj.dtype == torch.bfloat16
    assert got_mixed.shape == (tokens, hidden) and got_inj.shape == (tokens, hc)
    torch.testing.assert_close(got_mixed.float(), want_mixed.float(),
                               atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_inj.float(), want_inj.float(),
                               atol=2e-2, rtol=2e-2)

    # w_inj=None(mixer):只做混流,结果与带 injection 时相同
    only_mixed, inj = hc_fused_mix(normed, w_down, w_up, None, hc, hidden)
    assert inj is None
    assert torch.equal(only_mixed, got_mixed)

    # 超出小 batch 阈值 / 非 bf16 权重必须退回非融合路径
    big = torch.randn(9, hc * hidden, dtype=torch.bfloat16, device=dev)
    assert not hc_fused_supported(big, w_down, w_up, w_inj, hc, hidden)
    assert not hc_fused_supported(
        normed.float(), w_down.float(), w_up.float(), w_inj.float(), hc, hidden)
