import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from kavor.utils.context import get_context


class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y
            dist.all_reduce(y)
        return y


class ParallelLMHead(VocabParallelEmbedding):
    """词表按 rank 切分的输出头,只返回**本 rank 分片**的 logits。

    不做跨 rank gather:采样走 :class:`kavor.kernels.sampler.Sampler` 的
    vocab-parallel 路径(各 rank 本地取候选,只交换 ``[rows, TP]`` 的值/列号),
    比把整张词表的 logits 搬到 rank 0 省一个数量级的通信量。需要完整 logits 的
    调试代码自己拼 ``vocab_start_idx`` 分片。
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        gguf_spec = getattr(self, "_gguf_q3k", None)
        if gguf_spec is not None and x.is_cuda:
            from kavor.kernels.gguf_native import (
                gemv_dp4a,
                gemv_dp4a_batched,
                quant_q8,
            )
            orig_shape = x.shape[:-1]
            k = x.shape[-1]
            x2 = x.reshape(-1, k)
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            if not x2.is_contiguous():
                x2 = x2.contiguous()
            xq, xs = quant_q8(x2)
            m = x2.shape[0]
            if m == 1:
                y = gemv_dp4a(xq, xs, self.weight, gguf_spec["qtype_id"], None)
            else:
                y = gemv_dp4a_batched(
                    xq, xs, self.weight, gguf_spec["qtype_id"], None, m)
            return y.view(*orig_shape, self.weight.shape[0])
        fp8_weight = getattr(self, "_fp8_weight", None)
        if (fp8_weight is not None and x.is_cuda and x.shape[0] <= 64):
            from kavor.kernels.fp8.decode_gemm import decode_fp8_linear
            return decode_fp8_linear(x, fp8_weight, self._fp8_scale, None)
        return F.linear(x, self.weight)
