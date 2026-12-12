import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import nn

# 每个 program 扫描的 vocab 元素数。vocab 约 25 万,2048 时 bs=1 也有 ~122 个
# CTA(旧实现是 1 个 CTA 串行扫完),同时保持第二阶段的 partial 数很小。
# TP 下每个 rank 只扫自己的 vocab 分片,分片内 chunk 数相应变少。
_CHUNK = 2048

# torch 2.14 把 all_gather_into_tensor 改名为 all_gather_single(旧名仍可用,但会告警)
# 两个名字都是"把各 rank 的等长张量按 rank 顺序拼成一个输出",语义不变。
_all_gather_into_tensor = getattr(
    dist, "all_gather_single", dist.all_gather_into_tensor)


@triton.jit
def _sample_partial_kernel(
    logits_ptr,
    temps_ptr,
    seed_ptr,
    vals_ptr,
    idxs_ptr,
    vocab_size,
    num_chunks,
    col_start,
    row_stride,
    CHUNK: tl.constexpr,
):
    """第一阶段:每个 (row, chunk) 写一个局部 max 和它的最小下标。

    token = argmax(logits / T + Gumbel):Gumbel 噪声只依赖 (seed, row·V+col),
    和 chunk 切法无关;块内平局取最小下标、块间取第一个达到全局 max 的 chunk,
    与旧的单 program 流式扫描逐位一致。

    ``vocab_size`` 是本程序负责的分片宽度;``col_start`` 是分片在整张词表里的
    起始列,``row_stride`` 是整张词表的行宽。噪声用**全局**列号算,下标也存全局
    列号,所以 TP 分片采样和不分片采样给出逐位相同的 token。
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
        u = tl.rand(seed, offs + col_start + row * row_stride)
        val = lg / temp + (-tl.log(-tl.log(u)))
    else:
        val = lg

    chunk_max = tl.max(val, axis=0)
    chunk_idx = tl.min(tl.where(val == chunk_max, offs, vocab_size), axis=0) + col_start
    base = row * num_chunks + chunk
    tl.store(vals_ptr + base, chunk_max)
    tl.store(idxs_ptr + base, chunk_idx)


@triton.jit
def _sample_reduce_kernel(
    vals_ptr,
    idxs_ptr,
    out_ptr,
    val_out_ptr,
    num_chunks,
    BLOCK_R: tl.constexpr,
):
    """第二阶段:合并每个 row 的 partial,取全局 max 所在的最早 chunk。

    ``out_ptr`` 收本 rank 的候选下标(TP>1 时是分片内全局列号,int32;TP=1 时
    直接写 int64 的 token 输出),``val_out_ptr`` 收对应的值供跨 rank 合并。
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < num_chunks
    vals = tl.load(vals_ptr + row * num_chunks + offs, mask=mask, other=-float("inf"))
    idxs = tl.load(idxs_ptr + row * num_chunks + offs, mask=mask, other=0)
    best = tl.max(vals, 0)
    first = tl.min(tl.where(vals == best, offs, num_chunks), 0)
    idx = tl.sum(tl.where(offs == first, idxs, 0), 0)
    tl.store(out_ptr + row, idx.to(out_ptr.dtype.element_ty))
    tl.store(val_out_ptr + row, best)


@triton.jit
def _sample_tp_reduce_kernel(
    vals_ptr,
    idxs_ptr,
    out_ptr,
    rows,
    TP: tl.constexpr,
    BLOCK_TP: tl.constexpr,
):
    """第三阶段(仅 TP>1):在 rank 候选里取全局 max。

    ``all_gather`` 的结果是 rank-major 的 ``[TP * rows]``,rank 0..TP-1 的词表
    分片正好按列号升序排列;平局取 rank 号最小的那个,与不分片时"平局取最小
    下标"逐位一致。
    """
    row = tl.program_id(0)
    kk = tl.arange(0, BLOCK_TP)
    mask = kk < TP
    vals = tl.load(vals_ptr + kk * rows + row, mask=mask, other=-float("inf"))
    idxs = tl.load(idxs_ptr + kk * rows + row, mask=mask, other=0)
    best = tl.max(vals, 0)
    first = tl.min(tl.where(vals == best, kk, TP), 0)
    idx = tl.sum(tl.where(kk == first, idxs, 0), 0)
    tl.store(out_ptr + row, idx.to(tl.int64))


class Sampler(nn.Module):
    """Gumbel-max 采样器,支持 vocab 按 TP 切分。

    ``ParallelLMHead`` 不再把整个词表的 logits gather 到 rank 0:每个 rank 在
    自己的分片上算局部 max,再用一次 ``all_gather`` 交换 ``[rows, TP]`` 的候选
    (值 + 列号)合并。通信量从 ``rows × vocab`` 降到 ``rows × TP``,大 batch
    下省掉每步十几 MB 的 PCIe 传输,也让并行度不再受词表大小牵制。

    构造参数默认 ``tp_size=1``:此时行为与旧实现完全相同(一次 partial + 一次
    reduce,不分片)。
    """

    def __init__(self, tp_size: int = 1, vocab_start: int = 0,
                 total_vocab_size: int | None = None):
        super().__init__()
        assert tp_size >= 1
        self.tp_size = tp_size
        self.vocab_start = vocab_start
        # 整张词表的宽度(算 Gumbel 噪声用);None 表示就是本 rank 看到的宽度
        self.total_vocab_size = total_vocab_size
        # graph 捕获后 python 自增不会随 replay 执行,seed 必须是 GPU 上的
        # 持久 buffer,由捕获在内的 add_(1) 每步推进
        self.register_buffer("seed", torch.zeros((), dtype=torch.int32, device="cuda"))

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor,
                out: torch.Tensor | None = None):
        assert logits.is_contiguous() and temperatures.is_contiguous()
        self.seed.add_(1)
        rows, local_vocab = logits.shape
        row_stride = (self.total_vocab_size
                      if self.total_vocab_size is not None else local_vocab)
        if out is None:
            out = torch.empty(rows, dtype=torch.int64, device=logits.device)

        num_chunks = (local_vocab + _CHUNK - 1) // _CHUNK
        vals = torch.empty((rows, num_chunks), dtype=torch.float32, device=logits.device)
        idxs = torch.empty((rows, num_chunks), dtype=torch.int32, device=logits.device)
        _sample_partial_kernel[(rows, num_chunks)](
            logits, temperatures, self.seed, vals, idxs,
            local_vocab, num_chunks, self.vocab_start, row_stride,
            CHUNK=_CHUNK, num_warps=4)

        best_val = torch.empty(rows, dtype=torch.float32, device=logits.device)
        if self.tp_size == 1:
            _sample_reduce_kernel[(rows,)](
                vals, idxs, out, best_val, num_chunks,
                BLOCK_R=triton.next_power_of_2(num_chunks), num_warps=1)
            return out

        best_idx = torch.empty(rows, dtype=torch.int32, device=logits.device)
        _sample_reduce_kernel[(rows,)](
            vals, idxs, best_idx, best_val, num_chunks,
            BLOCK_R=triton.next_power_of_2(num_chunks), num_warps=1)
        all_val = best_val.new_empty(rows * self.tp_size)
        all_idx = best_idx.new_empty(rows * self.tp_size)
        _all_gather_into_tensor(all_val, best_val)
        _all_gather_into_tensor(all_idx, best_idx)
        _sample_tp_reduce_kernel[(rows,)](
            all_val, all_idx, out, rows,
            TP=self.tp_size, BLOCK_TP=triton.next_power_of_2(self.tp_size),
            num_warps=1)
        return out
