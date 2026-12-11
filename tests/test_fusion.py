"""Fused add+RMSNorm / shared-gate tests (GPU only)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

from kavor.kernels.activation import sigmoid_mul_add  # noqa: E402
from kavor.kernels.layernorm import rmsnorm_gemma, rmsnorm_gemma_add  # noqa: E402

DEV = "cuda"


@pytest.mark.parametrize("num_tokens", [1, 7, 64])
def test_fused_add_rmsnorm_matches_eager(num_tokens):
    torch.manual_seed(0)
    hidden = 2048
    x = torch.randn(num_tokens, hidden, device=DEV).to(torch.bfloat16)
    residual = torch.randn(num_tokens, hidden, device=DEV).to(torch.bfloat16)
    weight = (torch.randn(hidden, device=DEV) * 0.1).to(torch.bfloat16)
    eps = 1e-6

    # Eager path: bf16 add (rounds) followed by the standalone norm kernel.
    summed = residual + x
    ref = rmsnorm_gemma(summed, weight, eps)

    normed, new_residual = rmsnorm_gemma_add(x, residual.clone(), weight, eps)
    assert torch.equal(new_residual, summed)
    torch.testing.assert_close(normed, ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("num_tokens", [1, 7, 64])
def test_sigmoid_mul_add_matches_eager(num_tokens):
    torch.manual_seed(0)
    hidden = 2048
    out = torch.randn(num_tokens, hidden, device=DEV).to(torch.bfloat16)
    shared = torch.randn(num_tokens, hidden, device=DEV).to(torch.bfloat16)
    gate = torch.randn(num_tokens, 1, device=DEV).to(torch.bfloat16)

    ref = out + shared * torch.sigmoid(gate)
    got = sigmoid_mul_add(out.clone(), shared, gate)
    # One fp32-rounded pass vs the eager bf16 sigmoid/mul/add chain: allow a
    # couple of ulps.
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.05)
