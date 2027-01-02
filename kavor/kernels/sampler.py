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
    GREEDY: tl.constexpr = False,
    MAPPED: tl.constexpr = False,
    token_ids_ptr=None,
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
    offs = chunk * CHUNK + tl.arange(0, CHUNK)
    mask = offs < vocab_size
    if MAPPED:
        token_ids = tl.load(token_ids_ptr + offs, mask=mask, other=-1)
        mask &= token_ids >= 0
    val = tl.load(logits_ptr + row.to(tl.int64) * vocab_size + offs,
                  mask=mask, other=-float("inf")).to(tl.float32)
    if not GREEDY:
        temp = tl.load(temps_ptr + row)
        if temp > 0.0:
            seed = tl.load(seed_ptr)
            u = tl.rand(seed, offs + col_start + row * row_stride)
            val = val / temp + (-tl.log(-tl.log(u)))

    chunk_max = tl.max(val, axis=0)
    if MAPPED:
        chunk_idx = tl.min(tl.where(mask & (val == chunk_max), token_ids, 0x7fffffff), 0)
    else:
        chunk_idx = tl.min(tl.where(val == chunk_max, offs, vocab_size), axis=0) + col_start
    base = row * num_chunks + chunk
    tl.store(vals_ptr + base, chunk_max)
    tl.store(idxs_ptr + base, chunk_idx)


@triton.jit
def _sample_minp_partial_kernel(
    logits_ptr,
    maxv_ptr,
    temps_ptr,
    minps_ptr,
    seed_ptr,
    vals_ptr,
    idxs_ptr,
    vocab_size,
    num_chunks,
    col_start,
    row_stride,
    CHUNK: tl.constexpr,
):
    """Fused min-p-only sampling pass (no masked logits materialization).

    Equivalent to computing cutoff = max_logit + T*log(min_p), masking logits
    below cutoff, then running the Gumbel-max chunk scan: the cutoff is applied
    on the fly from the precomputed row max and the per-row sampling params.
    """
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    temp = tl.load(temps_ptr + row)
    min_p = tl.minimum(tl.maximum(tl.load(minps_ptr + row), 0.0), 1.0)
    maxv = tl.load(maxv_ptr + row)
    seed = tl.load(seed_ptr)

    offs = chunk * CHUNK + tl.arange(0, CHUNK)
    mask = offs < vocab_size
    lg = tl.load(logits_ptr + row.to(tl.int64) * vocab_size + offs,
                 mask=mask, other=-float("inf")).to(tl.float32)
    if temp > 0.0:
        log_mp = tl.where(
            min_p > 0.0,
            tl.extra.cuda.libdevice.log(tl.maximum(min_p, 1e-12)),
            -float("inf"))
        cutoff = maxv + temp * log_mp
        keep = lg >= cutoff
        u = tl.rand(seed, offs + col_start + row * row_stride)
        val = lg / temp + (-tl.log(-tl.log(u)))
        val = tl.where(keep, val, -float("inf"))
    else:
        val = lg

    chunk_max = tl.max(val, axis=0)
    chunk_idx = tl.min(tl.where(val == chunk_max, offs, vocab_size), axis=0) + col_start
    base = row * num_chunks + chunk
    tl.store(vals_ptr + base, chunk_max)
    tl.store(idxs_ptr + base, chunk_idx)


def launch_minp_sample(
    logits: torch.Tensor,
    max_vals: torch.Tensor,
    temperatures: torch.Tensor,
    min_ps: torch.Tensor,
    seed: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    vocab_start: int = 0,
    row_stride: int | None = None,
) -> torch.Tensor:
    """Sample rows from logits with min-p-only filtering (TP=1, fp32 logits).

    ``max_vals`` must hold the per-row max raw logit (and the caller has
    already advanced ``seed`` for this sampling call).
    """
    rows, local_vocab = logits.shape
    if out is None:
        out = torch.empty(rows, dtype=torch.int64, device=logits.device)
    num_chunks = (local_vocab + _CHUNK - 1) // _CHUNK
    vals = torch.empty((rows, num_chunks), dtype=torch.float32, device=logits.device)
    idxs = torch.empty((rows, num_chunks), dtype=torch.int32, device=logits.device)
    _sample_minp_partial_kernel[(rows, num_chunks)](
        logits, max_vals.contiguous(), temperatures, min_ps, seed, vals, idxs,
        local_vocab, num_chunks, vocab_start,
        local_vocab if row_stride is None else row_stride,
        CHUNK=_CHUNK, num_warps=4)
    best_val = torch.empty(rows, dtype=torch.float32, device=logits.device)
    _sample_reduce_kernel[(rows,)](
        vals, idxs, out, best_val, num_chunks,
        BLOCK_R=triton.next_power_of_2(num_chunks), num_warps=1)
    return out


@triton.jit
def _sample_reduce_kernel(
    vals_ptr,
    idxs_ptr,
    out_ptr,
    val_out_ptr,
    num_chunks,
    BLOCK_R: tl.constexpr,
    MAPPED: tl.constexpr = False,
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
    if MAPPED:
        idx = tl.min(tl.where(mask & (vals == best), idxs, 0x7fffffff), 0)
    else:
        first = tl.min(tl.where(vals == best, offs, num_chunks), 0)
        idx = tl.sum(tl.where(offs == first, idxs, 0), 0)
    tl.store(out_ptr + row, idx.to(out_ptr.dtype.element_ty))
    tl.store(val_out_ptr + row, best)


@triton.jit
def _sample_tp_reduce_kernel(
    candidates_ptr,
    out_ptr,
    rows,
    TP: tl.constexpr,
    BLOCK_TP: tl.constexpr,
    MAPPED: tl.constexpr = False,
):
    """第三阶段(仅 TP>1):在 rank 候选里取全局 max。

    Each rank contributes consecutive rows of FP32 value bits and int32 token
    IDs. Vocabulary shards are ordered by rank, so ties favor the earliest ID.
    """
    row = tl.program_id(0)
    kk = tl.arange(0, BLOCK_TP)
    mask = kk < TP
    base = candidates_ptr + (kk * 2) * rows + row
    bits = tl.load(base, mask=mask, other=0)
    vals = tl.where(mask, bits.to(tl.float32, bitcast=True), -float("inf"))
    idxs = tl.load(base + rows, mask=mask, other=0)
    best = tl.max(vals, 0)
    if MAPPED:
        idx = tl.min(tl.where(mask & (vals == best), idxs, 0x7fffffff), 0)
    else:
        first = tl.min(tl.where(vals == best, kk, TP), 0)
        idx = tl.sum(tl.where(kk == first, idxs, 0), 0)
    tl.store(out_ptr + row, idx.to(tl.int64))


def cutoff_from_sorted_candidates(
    sorted_vals: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    min_ps: torch.Tensor,
) -> torch.Tensor:
    """Compute a per-row raw-logit cutoff from candidate logits sorted descending.

    ``sorted_vals`` is ``[rows, M]`` float32, descending. For ``M`` equal to the
    whole vocabulary this is exact top-k/top-p/min-p filtering; for the TP
    candidate path ``M`` is the merged local-top-k union (requires
    ``1 <= top_k <= local_k``). Tokens with raw logit ``>= cutoff`` are kept.

    ``top_k <= 0`` disables top-k; ``top_p >= 1`` disables top-p; ``min_p <= 0``
    disables min-p. Greedy rows (temperature <= 0) are never filtered: argmax is
    invariant to top-k/top-p/min-p.
    """
    device = sorted_vals.device
    rows, width = sorted_vals.shape
    temp = temperatures.float()
    top_p = top_ps.float().clamp(0.0, 1.0)
    top_k = top_ks.long()
    min_p = min_ps.float().clamp(0.0, 1.0)

    pos = torch.arange(width, device=device, dtype=torch.long).unsqueeze(0)
    k_eff = torch.where(
        top_k > 0, top_k.clamp(max=width), torch.full_like(top_k, width))
    valid_k = pos < k_eff.unsqueeze(1)

    neg_inf = torch.full_like(sorted_vals, float("-inf"))
    scaled_input = torch.where(valid_k, sorted_vals, neg_inf)
    safe_temp = torch.where(temp > 0, temp, torch.ones_like(temp))
    probs = torch.softmax(scaled_input / safe_temp.unsqueeze(1), dim=-1)
    cum_before = probs.cumsum(dim=-1) - probs
    keep_p = (top_p >= 1.0).unsqueeze(1) | (cum_before < top_p.unsqueeze(1))
    keep = valid_k & keep_p
    # Always keep the most likely token (top_p=0 / min_p=1 edge cases).
    first = torch.zeros_like(keep)
    first[:, 0] = True
    keep = keep | first

    last_idx = torch.where(
        keep, pos, torch.full_like(pos, -1)).max(dim=-1).values
    cutoff_pk = sorted_vals.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    # For rows that did not apply top-k or top-p, don't truncate to the candidate
    # union minimum (min_p may keep tokens outside the top-k candidates).
    use_pk = (top_k > 0) | (top_p < 1.0)
    cutoff_pk = torch.where(
        use_pk, cutoff_pk, torch.full_like(cutoff_pk, float("-inf")))

    log_min_p = torch.where(
        min_p > 0, torch.log(min_p.clamp_min(1e-12)),
        torch.full_like(min_p, float("-inf")))
    max_raw = sorted_vals[:, 0]
    cutoff_min_p = max_raw + temp * log_min_p
    cutoff = torch.maximum(cutoff_pk, cutoff_min_p)
    return torch.where(
        temp > 0, cutoff, torch.full_like(cutoff, float("-inf")))


class Sampler(nn.Module):
    """Gumbel-max 采样器,支持 vocab 按 TP 切分与 top-k/top-p/min-p 过滤。

    ``ParallelLMHead`` 不再把整个词表的 logits gather 到 rank 0:每个 rank 在
    自己的分片上算局部 max,再用一次 ``all_gather`` 交换 ``[rows, TP]`` 的候选
    (值 + 列号)合并。通信量从 ``rows × vocab`` 降到 ``rows × TP``,大 batch
    下省掉每步十几 MB 的 PCIe 传输,也让并行度不再受词表大小牵制。

    采样参数过滤(temperature/top-k/top-p/min-p)在采样前按行算出一个 logit
    阈值,把低于阈值的 logit 置为 -inf,再交给原来的 Gumbel-max kernel。常规
    ``top_k <= CANDIDATE_TOPK`` 路径只需要交换每个 rank 的局部 top-k 值
    (``[rows, CANDIDATE_TOPK]``),不需要 gather 全词表 logits。

    构造参数默认 ``tp_size=1``:此时行为与旧实现完全相同(一次 partial + 一次
    reduce,不分片)。
    """

    # 常规过滤路径最多支持的 top_k;更大的 top_k 由 ModelRunner 走全词表路径。
    CANDIDATE_TOPK = 64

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

    # ------------------------------------------------------------------
    # 过滤阈值计算
    # ------------------------------------------------------------------

    def _min_p_only_cutoff(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        min_ps: torch.Tensor,
    ) -> torch.Tensor:
        """Cutoff when top-k is disabled and top-p is 1 (min-p only).

        ``cutoff_from_sorted_candidates`` reduces to ``max(logit) + T*log(min_p)``
        in this case, so scanning for the row max avoids full-vocab top-k.
        """
        max_raw = logits.float().amax(dim=-1)
        if self.tp_size > 1:
            dist.all_reduce(max_raw, op=dist.ReduceOp.MAX)
        temp = temperatures.float()
        min_p = min_ps.float().clamp(0.0, 1.0)
        neg_inf = torch.full_like(min_p, float("-inf"))
        log_min_p = torch.where(
            min_p > 0, torch.log(min_p.clamp_min(1e-12)), neg_inf)
        cutoff = max_raw + temp * log_min_p
        return torch.where(temp > 0, cutoff, neg_inf)

    def _candidate_cutoff(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
        min_ps: torch.Tensor,
        min_p_only: bool = False,
    ) -> torch.Tensor:
        """Local shard logits -> raw logit cutoff per row (candidate path)."""
        if min_p_only:
            return self._min_p_only_cutoff(logits, temperatures, min_ps)
        rows, local_vocab = logits.shape
        k = min(self.CANDIDATE_TOPK, local_vocab)
        # topk returns (values, indices); we only need values for the threshold.
        local_vals = torch.topk(logits, k, dim=-1, largest=True, sorted=False).values
        if self.tp_size > 1:
            gathered = local_vals.new_empty(rows * self.tp_size, k)
            _all_gather_into_tensor(gathered, local_vals.contiguous())
            # rank-major [TP, rows, k] -> [rows, TP * k]
            merged = (gathered.view(self.tp_size, rows, k)
                      .permute(1, 0, 2).reshape(rows, self.tp_size * k))
        else:
            merged = local_vals
        sorted_vals = torch.sort(merged.float(), dim=-1, descending=True).values
        return cutoff_from_sorted_candidates(
            sorted_vals, temperatures, top_ps, top_ks, min_ps)

    @staticmethod
    def _full_cutoff(
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
        min_ps: torch.Tensor,
    ) -> torch.Tensor:
        sorted_vals = torch.sort(logits.float(), dim=-1, descending=True).values
        return cutoff_from_sorted_candidates(
            sorted_vals, temperatures, top_ps, top_ks, min_ps)

    def gather_full_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """All-gather vocab-sharded logits into ``[rows, total_vocab]``."""
        if self.tp_size == 1:
            return logits
        rows, local_vocab = logits.shape
        full = logits.new_empty(rows * self.tp_size, local_vocab)
        _all_gather_into_tensor(full, logits.contiguous())
        return (full.view(self.tp_size, rows, local_vocab)
                .permute(1, 0, 2).reshape(rows, self.tp_size * local_vocab))

    # ------------------------------------------------------------------
    # 采样 kernel 调度
    # ------------------------------------------------------------------

    def _sample_local(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor | None,
        out: torch.Tensor | None,
        *,
        tp_size: int,
        vocab_start: int,
        row_stride: int,
        token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows, local_vocab = logits.shape
        if out is None:
            out = torch.empty(rows, dtype=torch.int64, device=logits.device)
        assert logits.is_contiguous()
        assert temperatures is None or temperatures.is_contiguous()
        mapped = token_ids is not None

        num_chunks = (local_vocab + _CHUNK - 1) // _CHUNK
        vals = torch.empty((rows, num_chunks), dtype=torch.float32, device=logits.device)
        idxs = torch.empty((rows, num_chunks), dtype=torch.int32, device=logits.device)
        _sample_partial_kernel[(rows, num_chunks)](
            logits, self.seed if temperatures is None else temperatures,
            self.seed, vals, idxs,
            local_vocab, num_chunks, vocab_start, row_stride,
            CHUNK=_CHUNK, GREEDY=temperatures is None, MAPPED=mapped,
            token_ids_ptr=token_ids, num_warps=4)

        if tp_size == 1:
            best_val = torch.empty(rows, dtype=torch.float32, device=logits.device)
            _sample_reduce_kernel[(rows,)](
                vals, idxs, out, best_val, num_chunks,
                BLOCK_R=triton.next_power_of_2(num_chunks), MAPPED=mapped, num_warps=1)
            return out

        candidates = torch.empty((2, rows), dtype=torch.int32, device=logits.device)
        best_val = candidates[0].view(torch.float32)
        best_idx = candidates[1]
        _sample_reduce_kernel[(rows,)](
            vals, idxs, best_idx, best_val, num_chunks,
            BLOCK_R=triton.next_power_of_2(num_chunks), MAPPED=mapped, num_warps=1)
        gathered = candidates.new_empty((2 * tp_size, rows))
        _all_gather_into_tensor(gathered, candidates)
        _sample_tp_reduce_kernel[(rows,)](
            gathered, out, rows,
            TP=tp_size, BLOCK_TP=triton.next_power_of_2(tp_size), MAPPED=mapped,
            num_warps=1)
        return out

    def greedy(self, logits: torch.Tensor, *, token_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Sample greedy rows, optionally mapping columns to global IDs (-1 masks a column)."""
        if token_ids is not None:
            assert token_ids.shape == (logits.shape[-1],) and token_ids.is_contiguous()
        self.seed.add_(1)
        return self._sample_local(
            logits, None, None, tp_size=self.tp_size, vocab_start=self.vocab_start,
            row_stride=self.total_vocab_size or logits.shape[1], token_ids=token_ids)

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
        min_ps: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        *,
        full_vocab: bool = False,
        min_p_only: bool = False,
    ) -> torch.Tensor:
        assert temperatures.is_contiguous()
        if top_ps is None:
            top_ps = torch.ones_like(temperatures)
        if top_ks is None:
            top_ks = torch.zeros_like(temperatures, dtype=torch.long)
        if min_ps is None:
            min_ps = torch.zeros_like(temperatures)

        self.seed.add_(1)
        if full_vocab:
            # 全词表路径:先在所有 rank 上得到完整 logits,再用单 rank kernel 采样。
            # 所有 rank 输入一致、seed 同步推进,因此得到相同的 token。
            full_logits = self.gather_full_logits(logits).contiguous()
            if min_p_only:
                cutoff = self._min_p_only_cutoff(
                    full_logits, temperatures, min_ps)
            else:
                cutoff = self._full_cutoff(
                    full_logits, temperatures, top_ps, top_ks, min_ps)
            cutoff = cutoff.to(full_logits.dtype).unsqueeze(1)
            full_logits = full_logits.masked_fill(full_logits < cutoff, float("-inf"))
            return self._sample_local(
                full_logits, temperatures, out,
                tp_size=1, vocab_start=0, row_stride=full_logits.shape[1])

        rows, local_vocab = logits.shape
        row_stride = (self.total_vocab_size
                      if self.total_vocab_size is not None else local_vocab)
        assert logits.is_contiguous()
        if (min_p_only and self.tp_size == 1 and logits.is_cuda
                and logits.dtype == torch.float32
                and temperatures.dtype == torch.float32
                and min_ps.dtype == torch.float32
                and temperatures.is_contiguous() and min_ps.is_contiguous()):
            max_vals = logits.amax(dim=-1)
            return launch_minp_sample(
                logits, max_vals, temperatures, min_ps, self.seed, out,
                vocab_start=self.vocab_start, row_stride=row_stride)
        cutoff = self._candidate_cutoff(
            logits, temperatures, top_ps, top_ks, min_ps,
            min_p_only=min_p_only)
        cutoff = cutoff.to(logits.dtype).unsqueeze(1)
        filtered = logits.masked_fill(logits < cutoff, float("-inf"))
        return self._sample_local(
            filtered, temperatures, out,
            tp_size=self.tp_size, vocab_start=self.vocab_start,
            row_stride=row_stride)
