"""视觉塔变长 FlashAttention 与逐段 eager 参考实现的数值一致性(需要 CUDA)。"""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 和 flash-attn")
def test_vision_attention_flash_matches_eager_reference():
    from kavor.models.qwen3_5 import (
        Qwen3_5VisionAttention,
        apply_rotary_pos_emb_vision,
    )

    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=64, num_heads=4)
    attn = Qwen3_5VisionAttention(config).to("cuda", dtype=torch.bfloat16).eval()

    seq_len = 12
    hidden = torch.randn(seq_len, 64, device="cuda", dtype=torch.bfloat16)
    # 两段变长序列:4 + 8
    cu_seqlens = torch.tensor([0, 4, seq_len], dtype=torch.int32, device="cuda")
    cos = torch.randn(seq_len, 16, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(seq_len, 16, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        out = attn(hidden, cu_seqlens, position_embeddings=(cos, sin))

        # eager 参考:逐段 softmax,不跨图混合
        q, k, v = (
            attn.qkv(hidden)
            .reshape(seq_len, 3, attn.num_heads, attn.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        refs = []
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            qq = q[start:end].transpose(0, 1).unsqueeze(0)
            kk = k[start:end].transpose(0, 1).unsqueeze(0)
            vv = v[start:end].transpose(0, 1).unsqueeze(0)
            weights = torch.matmul(qq, kk.transpose(2, 3)).float() * attn.scaling
            weights = torch.softmax(weights, dim=-1)
            refs.append(
                torch.matmul(weights, vv.float())
                .transpose(1, 2)
                .reshape(end - start, -1)
            )
        ref = attn.proj(torch.cat(refs, dim=0).to(torch.bfloat16))

    assert out.shape == (seq_len, 64)
    assert torch.isfinite(out).all()
    # flash 与 eager 只应有 bf16 舍入级差异
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
