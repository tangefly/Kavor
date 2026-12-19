import torch
import triton
import triton.language as tl
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from torch import nn

from kavor.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx).to(tl.int64)
    if slot == -1: return
    key_offsets = idx.to(tl.int64) * key_stride + tl.arange(0, D)
    value_offsets = idx.to(tl.int64) * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    block = slot // BLOCK_SIZE
    offset_in_block = slot - block * BLOCK_SIZE
    cache_offsets = block * BLOCK_STRIDE + offset_in_block * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](
        key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping,
        D, BLOCK_SIZE=k_cache.size(1), BLOCK_STRIDE=k_cache.stride(0))


FP8_MAX = 448.0
_QUANT_EPS = 1e-12


@triton.jit
def store_kvcache_fp8_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    slot_mapping_ptr,
    amax_floor,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx).to(tl.int64)
    if slot < 0:
        return
    g = tl.arange(0, BLOCK_G)
    g_mask = g < NUM_GROUPS
    o = tl.arange(0, GROUP)
    offs = g[:, None] * GROUP + o[None, :]
    mask2 = g_mask[:, None]

    base_k = key_ptr + idx.to(tl.int64) * key_stride
    base_v = value_ptr + idx.to(tl.int64) * value_stride
    key = tl.load(base_k + offs, mask=mask2, other=0.0).to(tl.float32)
    val = tl.load(base_v + offs, mask=mask2, other=0.0).to(tl.float32)

    k_amax = tl.maximum(tl.max(tl.abs(key), axis=1), amax_floor)
    v_amax = tl.maximum(tl.max(tl.abs(val), axis=1), amax_floor)
    k_raw = k_amax / 448.0
    v_raw = v_amax / 448.0
    k_scale = (
        (k_raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    ).to(tl.float32, bitcast=True)
    v_scale = (
        (v_raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    ).to(tl.float32, bitcast=True)
    k_inv = tl.where(k_scale == 0.0, 0.0, 1.0 / k_scale)
    v_inv = tl.where(v_scale == 0.0, 0.0, 1.0 / v_scale)
    k_q = tl.minimum(tl.maximum(key * k_inv[:, None], -448.0), 448.0).to(
        tl.float8e4nv)
    v_q = tl.minimum(tl.maximum(val * v_inv[:, None], -448.0), 448.0).to(
        tl.float8e4nv)

    block = slot // BLOCK_SIZE
    offset_in_block = slot - block * BLOCK_SIZE
    cache_offsets = block * BLOCK_STRIDE + offset_in_block * D + offs
    tl.store(k_cache_ptr + cache_offsets, k_q, mask=mask2)
    tl.store(v_cache_ptr + cache_offsets, v_q, mask=mask2)
    tl.store(
        k_scale_ptr + slot * NUM_GROUPS + g, k_scale, mask=g_mask)
    tl.store(
        v_scale_ptr + slot * NUM_GROUPS + g, v_scale, mask=g_mask)


def store_kvcache_fp8(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    scale_floor: float = 0.0,
):
    """Quantize K/V to E4M3 with per-128 power-of-two (UE8M0) scales.

    The scale layout matches the reference `fp8_ds_mla` cache: one fp32
    power-of-two scale per 128 values of K and V (2 groups for head_dim 256).
    ``scale_floor`` is the config's `dsa_fp8_kv_cache_scale_floor`, applied as
    an absolute floor ``448 * scale_floor`` before taking the scale.
    """
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert D % 128 == 0, D
    num_groups = D // 128
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert k_cache.dtype == torch.float8_e4m3fn
    assert v_cache.dtype == torch.float8_e4m3fn
    assert k_scale.dtype == torch.float32 and v_scale.dtype == torch.float32
    assert k_scale.dim() == 2 and k_scale.shape[1] == num_groups, k_scale.shape
    assert v_scale.shape == k_scale.shape, (v_scale.shape, k_scale.shape)
    assert slot_mapping.numel() == N
    amax_floor = FP8_MAX * float(scale_floor)
    if not key.is_cuda:
        slots = slot_mapping.long()
        valid = slots >= 0
        if not valid.any():
            return
        kf = key[valid].float().reshape(-1, num_groups, 128)
        vf = value[valid].float().reshape(-1, num_groups, 128)

        def _quant(x):
            amax = torch.maximum(
                x.abs().amax(dim=-1),
                torch.full((x.shape[0], num_groups), amax_floor, device=x.device))
            raw = amax / FP8_MAX
            bits = raw.view(torch.int32)
            s = ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)
            inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
            q = (x * inv.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(
                torch.float8_e4m3fn).reshape(-1, D)
            return q, s

        kq, ks = _quant(kf)
        vq, vs = _quant(vf)
        block = slots[valid] // k_cache.shape[1]
        offset = slots[valid] % k_cache.shape[1]
        k_cache[block, offset] = kq.view(-1, num_heads, head_dim)
        v_cache[block, offset] = vq.view(-1, num_heads, head_dim)
        k_scale[slots[valid]] = ks
        v_scale[slots[valid]] = vs
        return
    store_kvcache_fp8_kernel[(N,)](
        key, key.stride(0), value, value.stride(0), k_cache, v_cache,
        k_scale, v_scale, slot_mapping, amax_floor,
        D=D, GROUP=128, NUM_GROUPS=num_groups,
        BLOCK_G=triton.next_power_of_2(num_groups),
        BLOCK_SIZE=k_cache.size(1), BLOCK_STRIDE=k_cache.stride(0))


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        num_kv_slots: int = 1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.num_kv_slots = num_kv_slots
        self.k_cache = [torch.tensor([]) for _ in range(num_kv_slots)]
        self.v_cache = [torch.tensor([]) for _ in range(num_kv_slots)]

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slot: int = 0):
        context = get_context()
        k_cache, v_cache = self.k_cache[slot], self.v_cache[slot]
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
