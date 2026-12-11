import torch
import triton
import triton.language as tl
from torch import nn

# 每个 program 扫描的 vocab 元素数。vocab 约 25 万,2048 时 bs=1 也有 ~122 个
# CTA(旧实现是 1 个 CTA 串行扫完),同时保持第二阶段的 partial 数很小。
_CHUNK = 2048


@triton.jit
def _sample_partial_kernel(
    logits_ptr,
    temps_ptr,
    seed_ptr,
    vals_ptr,
    idxs_ptr,
    vocab_size,
    num_chunks,
    CHUNK: tl.constexpr,
):
    """第一阶段:每个 (row, chunk) 写一个局部 max 和它的最小下标。

    token = argmax(logits / T + Gumbel):Gumbel 噪声只依赖 (seed, row·V+col),
    和 chunk 切法无关;块内平局取最小下标、块间取第一个达到全局 max 的 chunk,
    与旧的单 program 流式扫描逐位一致。
    """
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    temp = tl.load(temps_ptr + row)
    seed = tl.load(seed_ptr)

    offs = chunk * CHUNK + tl.arange(0, CHUNK)
    mask = offs < vocab_size
    lg = tl.load(logits_ptr + row.to(tl.int64) * vocab_size + offs,
                 mask=mask, other=-float("inf")).to(tl.float32)
    if temp > 0.0:
        u = tl.rand(seed, offs + row * vocab_size)
        val = lg / temp + (-tl.log(-tl.log(u)))
    else:
        val = lg

    chunk_max = tl.max(val, axis=0)
    chunk_idx = tl.min(tl.where(val == chunk_max, offs, vocab_size), axis=0)
    base = row * num_chunks + chunk
    tl.store(vals_ptr + base, chunk_max)
    tl.store(idxs_ptr + base, chunk_idx)


@triton.jit
def _sample_reduce_kernel(
    vals_ptr,
    idxs_ptr,
    out_ptr,
    num_chunks,
    BLOCK_R: tl.constexpr,
):
    """第二阶段:合并每个 row 的 partial,取全局 max 所在的最早 chunk。"""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < num_chunks
    vals = tl.load(vals_ptr + row * num_chunks + offs, mask=mask, other=-float("inf"))
    idxs = tl.load(idxs_ptr + row * num_chunks + offs, mask=mask, other=0)
    best = tl.max(vals, 0)
    first = tl.min(tl.where(vals == best, offs, num_chunks), 0)
    idx = tl.sum(tl.where(offs == first, idxs, 0), 0)
    tl.store(out_ptr + row, idx.to(tl.int64))


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()
        # graph 捕获后 python 自增不会随 replay 执行,seed 必须是 GPU 上的
        # 持久 buffer,由捕获在内的 add_(1) 每步推进
        self.register_buffer("seed", torch.zeros((), dtype=torch.int32, device="cuda"))

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor,
                out: torch.Tensor | None = None):
        assert logits.is_contiguous() and temperatures.is_contiguous()
        self.seed.add_(1)
        rows, vocab_size = logits.shape
        if out is None:
            out = torch.empty(rows, dtype=torch.int64, device=logits.device)

        num_chunks = (vocab_size + _CHUNK - 1) // _CHUNK
        vals = torch.empty((rows, num_chunks), dtype=torch.float32, device=logits.device)
        idxs = torch.empty((rows, num_chunks), dtype=torch.int32, device=logits.device)
        _sample_partial_kernel[(rows, num_chunks)](
            logits, temperatures, self.seed, vals, idxs,
            vocab_size, num_chunks, CHUNK=_CHUNK, num_warps=4)
        _sample_reduce_kernel[(rows,)](
            vals, idxs, out, num_chunks,
            BLOCK_R=triton.next_power_of_2(num_chunks), num_warps=1)
        return out
