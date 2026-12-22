"""Qwen4 MoE(qwen4_moe)在 Kavor 上的实现。

和 Qwen3.5/3.6 MoE 的差别集中在三处,所以这个文件基本上是"复用 + 三块新东西":

1. **hyper-connection 残差流**:每层没有 ``input_layernorm`` / ``post_attention_layernorm``,
   残差是 ``hc_count``(=4)条并列的流,子层前"混流"、子层后按 injection 权重注回
   (:class:`Qwen4MoeTextGatedResidual`);
2. **PLE(per-layer embedding)**:第 2 层用 n-gram 哈希表给每条残差流注入词法特征
   (:class:`Qwen4MoeTextPLELayer`),表是 per-tensor FP8 的 20GB 大表;
3. **QSA indexer**:full attention 先按块打分、再按 ``indexer_budget``(=2048)挑块
   (:class:`Qwen4MoeTextQSAIndexer`)。

其余全部复用 Qwen3.5 侧的实现:GDN 线性注意力(:class:`Qwen4MoeTextGatedDeltaNet`
只把输出门换成 sigmoid)、MRoPE、视觉塔、MoE 块(``Qwen3_5MoeSparseMoeBlock``)。
"""

import math
import mmap
import os
import re
from copy import copy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func
from torch import nn

from kavor.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from kavor.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from kavor.kernels.attention.flash_attention_kvcache import store_kvcache
from kavor.kernels.attention.qsa import (
    HAS_TRITON,
    QSAIndexerState,
    apply_rotary_pos_emb,
    sparse_attention,
    _qsa_q_prepare,
)
from kavor.kernels.hyperconnection import (
    hc_fused_mix,
    hc_fused_mix_int8,
    hc_fused_supported,
    hc_inject,
    hc_inject_and_norm,
    hc_inject_norm_supported,
    hc_inject_weights_dense,
    hc_mix_mean,
    hc_silu_div,
)
from kavor.kernels.decode_gemv import bf16_gemv_linear, bf16_gemv_supported
from kavor.kernels.device_configs import decode_gemm_config
from kavor.kernels.fp8.decode_gemm import decode_fp8_linear_tail
from kavor.kernels.layernorm import RMSNormGated, rmsnorm_gemma_grouped
from kavor.kernels.ple_conv import (
    ple_norm_gate,
    ple_norm_gate_supported,
    ple_short_conv_decode,
    ple_short_conv_decode_supported,
    ple_short_conv_window,
    ple_short_conv_window_supported,
    ple_token_ring_advance,
)
from kavor.kernels.rotary_embedding import apply_mrope_partial_norm
from kavor.models.configuration_auto import KavorConfig, register_config, resolve_dtype
from kavor.models.qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5MRotaryEmbedding,
    Qwen3_5RMSNorm,
    Qwen3_5VisionModel,
)
from kavor.models.qwen3_5_moe import (
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeModel,
    Qwen3_5MoeSparseMoeBlock,
)
from kavor.utils.context import get_context


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

# transformers 的 Qwen4MoeTextConfig 有默认值 `seed = 1234`,但 checkpoint 的
# config.json 里**没有**这个字段。哈希乘子完全由它决定,读错会静默地把 n-gram 查表
# 指到别的行上,所以这里必须显式补默认值。
DEFAULT_NGRAM_SEED = 1234
# Qwen4MoeVisionConfig 的 `default_rope_type="axial"` + `default_theta=10000`,
# 这两个值由 transformers 在构造 config 时注入,json 里也没有。
DEFAULT_VISION_ROPE = {"rope_type": "axial", "rope_theta": 10000.0}


def normalize_layer_type(layer_type: str) -> str:
    """把 HF 的 ``indexed_attention`` 归一化成内部的 ``full_attention``。

    checkpoint 里写的是 ``full_attention``,但 HF 的 config 会把它改写成
    ``indexed_attention``;两种写法都出现在不同版本的配置里,统一成本模块内部用的
    名字,decoder layer 就不用两边都判断。
    """
    return "full_attention" if layer_type == "indexed_attention" else layer_type


class Qwen4MoeVisionConfig(KavorConfig):
    """视觉塔配置:补上 json 里省略、由 HF ``PreTrainedConfig`` 兜底的字段。"""

    model_type = "qwen4_moe_vision"

    @classmethod
    def from_json(cls, model_dir: str, config_dict: dict) -> "Qwen4MoeVisionConfig":
        config = super().from_json(model_dir, config_dict)
        # HF 的 attribute_map:{"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}
        config.num_attention_heads = config.num_heads
        config.num_hidden_layers = config.depth
        if not getattr(config, "rope_parameters", None):
            config.rope_parameters = dict(DEFAULT_VISION_ROPE)
        # transformers 的 `is_flash_attention_requested()` / `get_max_seqlen()` 会直接读
        # 这个属性;Kavor 视觉塔自己固定走变长 flash attention(见 Qwen3_5VisionAttention),
        # 这里把它置成 eager 免得 helper 额外做 host 同步。
        config._attn_implementation = "eager"
        return config


class Qwen4MoeTextConfig(KavorConfig):
    """语言模型配置:补 ``seed`` 默认值并归一化 ``layer_types``。"""

    model_type = "qwen4_moe_text"

    @classmethod
    def from_json(cls, model_dir: str, config_dict: dict) -> "Qwen4MoeTextConfig":
        config = super().from_json(model_dir, config_dict)
        if getattr(config, "seed", None) is None:
            config.seed = DEFAULT_NGRAM_SEED
        config.layer_types = [normalize_layer_type(t) for t in config.layer_types]
        if getattr(config, "ple_layer_ids", None) is None:
            config.ple_layer_ids = []
        if getattr(config, "ple_embed_dim", None) is None:
            config.ple_embed_dim = config.hidden_size
        if getattr(config, "mtp_depth", None) is None:
            # 默认草稿步数(= 物理 MTP 层数);用户可用
            # --speculative-config '{"method":"mtp","num_speculative_tokens":K}' 覆盖。
            mtp = getattr(config, "mtp", None) or {}
            depth = (mtp.get("num_hidden_layers")
                     or getattr(config, "mtp_num_hidden_layers", None))
            config.mtp_depth = int(depth) if depth else None
        return config


@register_config("qwen4_moe")
class Qwen4MoeConfig(KavorConfig):
    """顶层多模态配置:``text_config`` / ``vision_config`` 都建成 Kavor 侧的对象。"""

    model_type = "qwen4_moe"

    @classmethod
    def from_json(cls, model_dir: str, config_dict: dict) -> "Qwen4MoeConfig":
        config = cls(**config_dict)
        config.name_or_path = model_dir
        config.dtype = resolve_dtype(config_dict.get("torch_dtype") or config_dict.get("dtype"))
        config._raw = config_dict
        config.text_config = Qwen4MoeTextConfig.from_json(model_dir, config_dict["text_config"])
        vision_dict = config_dict.get("vision_config")
        config.vision_config = (
            Qwen4MoeVisionConfig.from_json(model_dir, vision_dict)
            if isinstance(vision_dict, dict) else None)
        return config


class Qwen4MoeTextRMSNorm(nn.Module):
    """Gemma 式 (1+w) RMSNorm,支持按 ``group_size`` 分组(hyper-connection 用)。

    分组版把最后一维切成 ``hidden_size`` 一段,各自做 RMS:hyper-connection 的 4 条
    流正好是 4 段,不能当成一个 8192 维向量归一化。
    """

    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size = group_size
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size}).")

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.flatten(-2) if self.group_size is not None else out

    def forward(self, x):
        # 分组版走 Triton(Triton 的 grid 加一维,weight 按流偏移);其余退回 eager
        if self.group_size is not None:
            return rmsnorm_gemma_grouped(x, self.weight, self.eps, self.group_size)
        output = self._norm(x.float())
        # (x * w).to(float16) 而不是 x.to(float16) * w,和 Qwen 的参考实现一致
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Qwen4MoeTextRMSNormGated(RMSNormGated):
    """GDN 的输出门控 norm:``norm(x) * act(gate)``。

    Qwen4 的 ``output_gate_type`` 是 sigmoid(Qwen3.5 是 silu);融合 kernel 现在
    两种激活都支持,直接复用 ``kernels/layernorm.RMSNormGated``。
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid") -> None:
        super().__init__(hidden_size, eps, activation=activation)


class Qwen4MoeTextGatedDeltaNet(Qwen3_5GatedDeltaNet):
    """线性注意力层:结构/权重名/KV 外状态池全部复用 Qwen3.5,只换输出门控 norm。"""

    def __init__(self, config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__(config, layer_idx, quant_config, prefix)
        self.norm = Qwen4MoeTextRMSNormGated(
            self.head_v_dim, eps=config.rms_norm_eps,
            activation=getattr(config, "output_gate_type", None) or config.hidden_act)


# MoE 块(router + 堆叠的 3D 专家 + sigmoid 门控 shared expert)与 Qwen3.5/3.6 完全一致
Qwen4MoeTextSparseMoeBlock = Qwen3_5MoeSparseMoeBlock


# ---------------------------------------------------------------------------
# PLE:per-layer embedding
# ---------------------------------------------------------------------------

MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007


def splitmix64(value: int) -> int:
    value = (value + SPLITMIX_GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * SPLITMIX_M1) & MASK64
    value = ((value ^ (value >> 27)) * SPLITMIX_M2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + SPLITMIX_GAMMA * (index + 1)) & MASK64
        multipliers.append(2 * (splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not is_prime(prime):
            prime += 1
    return prime


def _file_mapping_entry(ptr: int) -> tuple[str, int]:
    """返回地址 ``ptr`` 所在文件映射的 (路径, 文件内字节偏移)。

    safetensors 的 ``get_tensor`` 返回的是文件 mmap 视图;加载期靠这个找到
    分片在 checkpoint 文件里的真实位置,后续就不需要保留这张大表。
    """
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            low, high = (int(bound, 16) for bound in fields[0].split("-"))
            if low <= ptr < high:
                path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                return path, ptr - low + int(fields[2], 16)
    return "", 0


class NgramEmbeddingTable(nn.Module):
    """PLE 的 n-gram 码表:FP8(e4m3)+ per-tensor 标量 scale。

    checkpoint 把整张 ~160M x 128 的表按行切成 ``shard_{i}.weight``,外加一个标量
    ``weight_scale``(不在 128x128 block 量化里,所以不能走 Fp8BlockLinearMethod)。

    默认模式按 rank 切行并常驻 CPU(:attr:`device`),查表后乘 scale 反量化;跨 rank
    的行靠 all_reduce 补。整表 19.07 GiB,TP2 下每 rank 也要 9.54 GiB,显存放不下,
    所以权重留在 CPU,只有查表结果搬回 GPU。用例:prefill 16k token 约 32 MB H2D。

    ``disk_offload=True`` 时不分配常驻表:加载期只记录每个分片在 safetensors 文件里
    的路径和字节偏移,查表时用 ``preadv`` 按行读取(参考 vLLM Qwen4Exp 的
    ``disk_offload``)。各 rank 都读完整行,不按 TP 切分,因此也不需要 all_reduce;
    代价是每步查表会触发对模型文件的随机读,依赖 SSD 和 OS page cache。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int,
                 device: str | torch.device = "cpu", disk_offload: bool = False):
        super().__init__()
        self.tp_size = dist.get_world_size()
        self.tp_rank = dist.get_rank()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.disk_offload = disk_offload
        # disk offload 由各 rank 读完整行,不需要按 TP 切行与 all_reduce
        self.row_sharded = not disk_offload
        if self.row_sharded:
            assert num_embeddings % self.tp_size == 0, (
                f"n-gram 码表行数({num_embeddings})不能被 tensor_parallel_size={self.tp_size} 整除")
            self.rows_per_rank = num_embeddings // self.tp_size
            self.vocab_start_index = self.rows_per_rank * self.tp_rank
            self.vocab_end_index = self.vocab_start_index + self.rows_per_rank
        else:
            self.rows_per_rank = 0
            self.vocab_start_index = 0
            self.vocab_end_index = num_embeddings
        # ModelRunner 里 set_default_device("cuda"),CPU 常驻必须显式指定
        self.weight = nn.Parameter(
            torch.empty(self.rows_per_rank, embedding_dim, dtype=torch.float8_e4m3fn,
                        device=device),
            requires_grad=False)
        self.weight_scale = nn.Parameter(
            torch.ones(1, dtype=torch.bfloat16, device=device), requires_grad=False)
        self._row_bytes = embedding_dim * self.weight.element_size()

        # disk offload 状态:分片下标 → (文件路径, 文件内字节偏移, 行数)
        self._disk_shards: dict[int, tuple[str, int, int]] = {}
        self._disk_bound = False
        self._fds: dict[str, int] = {}
        self._shard_size = 0
        self._shard_fds_np = None
        self._shard_bases_np = None
        self._raw_pinned: torch.Tensor | None = None
        self._gpu_scale: torch.Tensor | None = None

    @property
    def needs_tp_reduce(self) -> bool:
        """常驻模式按 rank 切行时,查表结果需要跨 rank all_reduce。"""
        return self.row_sharded and self.tp_size > 1

    def load_shard(self, shard_index: int, loaded_weight: torch.Tensor) -> int:
        """把 ``shard_{index}`` 落到自己负责的行区间,返回实际写入的行数。

        disk offload 下不复制权重,只记录分片文件位置。
        """
        if self.disk_offload:
            self._accept_shard(shard_index, loaded_weight)
            return loaded_weight.shape[0]
        shard_start = shard_index * loaded_weight.shape[0]
        shard_end = shard_start + loaded_weight.shape[0]
        lo, hi = max(shard_start, self.vocab_start_index), min(shard_end, self.vocab_end_index)
        if lo >= hi:
            return 0
        self.weight.data[lo - self.vocab_start_index : hi - self.vocab_start_index].copy_(
            loaded_weight[lo - shard_start : hi - shard_start])
        return hi - lo

    def _accept_shard(self, shard_index: int, loaded_weight: torch.Tensor) -> None:
        """记录一个分片在 checkpoint 文件里的位置,不读取权重内容。"""
        if self._disk_bound:
            raise RuntimeError("n-gram 码表 disk offload 不支持重新加载权重")
        if loaded_weight.dtype != self.weight.dtype:
            raise ValueError(
                f"n-gram 码表分片 {shard_index} 的 dtype {loaded_weight.dtype} 与表 "
                f"{self.weight.dtype} 不一致;disk offload 按原样读取,不做转换")
        if loaded_weight.dim() != 2 or loaded_weight.shape[1] != self.embedding_dim:
            raise ValueError(
                f"n-gram 码表分片 {shard_index} 形状 {tuple(loaded_weight.shape)} "
                f"不符合 (rows, {self.embedding_dim})")
        if not loaded_weight.is_contiguous():
            raise ValueError(f"n-gram 码表分片 {shard_index} 不是连续内存视图")
        if shard_index in self._disk_shards:
            raise ValueError(f"n-gram 码表分片 {shard_index} 重复")
        path, offset = _file_mapping_entry(loaded_weight.data_ptr())
        if not path or not os.path.isfile(path):
            raise ValueError(
                f"n-gram 码表分片 {shard_index} 不是文件映射视图"
                f"({path or 'anonymous'});disk offload 需要 safetensors 检查点")
        self._disk_shards[shard_index] = (path, offset, loaded_weight.shape[0])

    def bind_disk_shards(self) -> None:
        """校验 disk offload 分片覆盖整张表,并打开只读文件描述符。"""
        if not self.disk_offload or self._disk_bound:
            return
        if not self._disk_shards:
            raise ValueError("n-gram 码表没有加载到任何 disk offload 分片")
        count = len(self._disk_shards)
        if sorted(self._disk_shards) != list(range(count)):
            raise ValueError(
                f"n-gram 码表分片下标不连续: {sorted(self._disk_shards)[:5]}")
        shard_size = (self.num_embeddings + count - 1) // count
        for index, (_, _, rows) in sorted(self._disk_shards.items()):
            expected = min(shard_size, self.num_embeddings - index * shard_size)
            if rows != expected:
                raise ValueError(
                    f"n-gram 码表分片 {index} 有 {rows} 行,期望 {expected} 行"
                    f"(总行数 {self.num_embeddings} 分 {count} 片)")
        # 分片文件只保留 fd 与文件内偏移,真正读取交给 OpenMP 并行 pread:
        # 页缓存命中时一行只是一次 pread 拷贝,冷页由线程池并发触发 NVMe 读
        # (2048 行冷读从串行 mmap 的 ~300ms 降到 ~7ms,热读 ~0.08ms)。
        import numpy as np
        fds_np = np.zeros(count, dtype=np.int32)
        bases_np = np.zeros(count, dtype=np.int64)
        for index, (path, offset, _) in sorted(self._disk_shards.items()):
            if path not in self._fds:
                self._fds[path] = os.open(path, os.O_RDONLY)
            fds_np[index] = self._fds[path]
            bases_np[index] = offset
        self._shard_size = shard_size
        self._shard_fds_np = fds_np
        self._shard_bases_np = bases_np
        self._disk_shards.clear()
        self._disk_bound = True

    def _read_rows(self, ids: torch.Tensor, rows: torch.Tensor) -> None:
        """把 ``ids`` 从分片文件读进 uint8 缓冲 ``rows``。"""
        from kavor.utils.fast_gather import read_rows

        shard = ids // self._shard_size
        local = ids - shard * self._shard_size
        read_rows(
            rows,
            self._shard_fds_np,
            self._shard_bases_np,
            shard.to(torch.int32).numpy(),
            local.numpy(),
            rows.shape[1],
        )

    def _lookup_disk(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids`` 在 CPU 上;从 checkpoint 文件按行读取并反量化,返回 CPU bf16。"""
        if not self._disk_bound:
            raise RuntimeError("n-gram 码表的 disk 分片尚未绑定,请先 bind_disk_shards()")
        with torch.no_grad():
            out_shape = (*ids.shape, self.embedding_dim)
            flat = ids.reshape(-1).to(torch.long)
            if flat.numel() == 0:
                return torch.empty(out_shape, dtype=torch.bfloat16, device="cpu")
            if int(flat.min()) < 0 or int(flat.max()) >= self.num_embeddings:
                raise IndexError(
                    f"n-gram id 超出码表范围 [0, {self.num_embeddings}): "
                    f"[{int(flat.min())}, {int(flat.max())}]")
            raw = torch.empty(
                (flat.numel(), self._row_bytes), dtype=torch.uint8, device="cpu")
            self._read_rows(flat, raw)
            rows = raw.view(self.weight.dtype).to(torch.bfloat16) * self.weight_scale
            return rows.view(out_shape)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids`` 在 GPU 上;(T, heads) → (T, heads, dim) bf16,已反量化回 GPU。"""
        if self.disk_offload:
            if not ids.is_cuda:
                return self.lookup_host(ids)
            out_shape = (*ids.shape, self.embedding_dim)
            world = (dist.get_world_size()
                     if dist.is_available() and dist.is_initialized() else 1)
            if world > 1 and dist.get_rank() != 0:
                # Only rank 0 reads the 19 GiB table from disk; the full rows are
                # already replicated, so broadcast the bf16 embeddings instead of
                # duplicating the random reads on every rank.
                out = torch.empty(out_shape, dtype=torch.bfloat16, device=ids.device)
                dist.broadcast(out, src=0)
                return out
            flat = ids.reshape(-1).to("cpu", torch.long)
            if flat.numel() == 0:
                return torch.empty(
                    out_shape, dtype=torch.bfloat16, device=ids.device)
            if int(flat.min()) < 0 or int(flat.max()) >= self.num_embeddings:
                raise IndexError(
                    f"n-gram id 超出码表范围 [0, {self.num_embeddings}): "
                    f"[{int(flat.min())}, {int(flat.max())}]")
            nbytes = flat.numel() * self._row_bytes
            pinned = self._raw_pinned
            if pinned is None or pinned.numel() < nbytes:
                # 预填充的原始 fp8 行直接 pread 进 pinned 缓冲,再异步搬到
                # GPU 反量化(比 CPU 反量化 + pageable H2D 少一次拷贝/同步)。
                self._raw_pinned = pinned = torch.empty(
                    nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            raw = pinned[:nbytes].view(flat.numel(), self._row_bytes)
            self._read_rows(flat, raw)
            gpu_raw = torch.empty(
                (flat.numel(), self._row_bytes), dtype=torch.uint8, device=ids.device)
            gpu_raw.copy_(raw, non_blocking=True)
            scale = self._gpu_scale
            if scale is None or scale.device != ids.device:
                scale = self.weight_scale.detach().to(ids.device)
                self._gpu_scale = scale
            out = gpu_raw.view(self.weight.dtype).view(out_shape)
            out = (out.to(torch.bfloat16) * scale).contiguous()
            if world > 1:
                dist.broadcast(out, src=0)
            return out
        # 掩码/查表/反量化都在 CPU 做完再搬一次,避免半张表来回搬
        device = ids.device
        ids = ids.to("cpu")
        mask = None
        if self.needs_tp_reduce:
            mask = (ids >= self.vocab_start_index) & (ids < self.vocab_end_index)
            ids = mask * (ids - self.vocab_start_index)
        out = F.embedding(ids, self.weight).to(torch.bfloat16) * self.weight_scale
        out = out.to(device, non_blocking=True)
        if mask is not None:
            mask = mask.to(device)
            out = mask.unsqueeze(-1) * out
            dist.all_reduce(out)
        return out

    def lookup_host(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids`` 在 CPU 上;(T, heads) → (T, heads, dim) bf16。

        常驻模式只返回本 rank 的行区间;disk offload 返回完整行。
        CUDA graph 的 decode 前处理用:查表完全在 host 上做,不碰 GPU,也不做
        all_reduce(调用方把各 rank 的分片搬上去后统一 reduce 一次),所以图里
        不会出现任何 host 同步。
        """
        if self.disk_offload:
            return self._lookup_disk(ids)
        with torch.no_grad():
            mask = None
            if self.needs_tp_reduce:
                mask = (ids >= self.vocab_start_index) & (ids < self.vocab_end_index)
                ids = mask * (ids - self.vocab_start_index)
            out = F.embedding(ids, self.weight).to(torch.bfloat16) * self.weight_scale
            if mask is not None:
                out = mask.unsqueeze(-1) * out
            return out


def ngram_ids_from_history(history: torch.Tensor, ngram_size: int, heads_per_ngram: int,
                           multipliers: torch.Tensor, vocab_sizes: torch.Tensor,
                           offsets: torch.Tensor) -> torch.Tensor:
    """``history`` (T, ngram_size) → (T, ngram_heads) 的行号(整张 n-gram 表里的下标)。

    GPU(prefill)和 CPU(decode 前处理)两条路径共用这一份算术,避免 device/host
    两份实现漂移。所有参数都跟随 ``history`` 的 device/dtype。
    """
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start_idx = (ngram - 2) * heads_per_ngram
        end_idx = start_idx + heads_per_ngram
        mixed_ids = history[:, 0] * multipliers[0]
        for position in range(1, ngram):
            mixed_ids = torch.bitwise_xor(
                mixed_ids, history[:, position] * multipliers[position])
        ngram_ids = torch.remainder(
            mixed_ids.unsqueeze(-1), vocab_sizes[start_idx:end_idx].view(1, -1))
        blocks.append(ngram_ids + offsets[start_idx:end_idx].view(1, -1))
    return torch.cat(blocks, dim=-1)


class Qwen4MoeTextNGramEmbedding(nn.Module):
    """把 token history 哈希成 n-gram id,再查表得到 ``ple_embed_dim`` 维特征。

    ``ngram_size=3``、``heads_per_ngram=8`` → 16 个 head(2-gram 8 个 + 3-gram 8 个),
    每个 head 一张以素数(``ngram_vocab_size_base`` 附近)为长度的子表,id 越界部分用
    remainder 折回,再加上该 head 在整表里的行偏移。
    """

    def __init__(self, config, embedding_dim: int, ple_layer_index: int, prefix: str = ""):
        super().__init__()
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.embedding_dim = embedding_dim
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        # json 里没有 seed 字段,HF 侧默认 1234;读错会让所有 n-gram id 偏掉(静默错误)
        seed = getattr(config, "seed", None)
        self.seed = DEFAULT_NGRAM_SEED if seed is None else seed
        self.eos_token_id = config.eos_token_id
        if isinstance(self.eos_token_id, list):
            self.eos_token_id = self.eos_token_id[0]

        head_dim_per_ngram = embedding_dim // self.ngram_heads
        head_vocab_sizes, head_offsets, total = [], [], 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total)
            total += size

        divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(total / divisor) * divisor
        self.ngram_embedding = NgramEmbeddingTable(
            padded_vocab_size, head_dim_per_ngram,
            disk_offload=bool(getattr(config, "ngram_disk_offload", False)))

        # checkpoint 里就是这几张表(不在参数里的 buffer 加载不到,统一注册成只读参数)
        self.layer_multipliers = nn.Parameter(
            build_layer_multipliers(self.unigram_vocab_size, self.ngram_size,
                                    self.ple_layer_index, self.seed),
            requires_grad=False)
        self.ngram_heads_vocab_sizes = nn.Parameter(
            torch.tensor(head_vocab_sizes, dtype=torch.long), requires_grad=False)
        self.ngram_heads_offsets = nn.Parameter(
            torch.tensor(head_offsets, dtype=torch.long), requires_grad=False)

        # decode 的 CUDA graph 前处理在 host 上算 n-gram id,这里留一份小的 CPU 副本
        # (只有几 MB;真正大的 n-gram 码表本来就在 CPU 上)。权重加载完再取,
        # 避免 checkpoint 里的值和构造时算出来的不一致。
        self._host_params: tuple | None = None

    def _host_tables(self):
        if self._host_params is None:
            self._host_params = (
                self.layer_multipliers.detach().to("cpu", copy=True),
                self.ngram_heads_vocab_sizes.detach().to("cpu", copy=True),
                self.ngram_heads_offsets.detach().to("cpu", copy=True),
            )
        return self._host_params

    def forward(self, token_history: torch.Tensor) -> torch.Tensor:
        """``token_history``: ``(T, ngram_size)``,第 s 列是往前第 s 个 token。

        返回 ``(T, ple_embed_dim)``。
        """
        ngram_ids = ngram_ids_from_history(
            token_history, self.ngram_size, self.heads_per_ngram,
            self.layer_multipliers, self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets)
        return self.ngram_embedding(ngram_ids).flatten(-2)

    def embed_host(self, token_history: torch.Tensor) -> torch.Tensor:
        """host 版(参数/表都在 CPU):``(T, ngram_size)`` → ``(T, ple_embed_dim)`` bf16。

        常驻模式只含本 rank 的行分片,调用方负责 H2D 和跨 rank all_reduce;
        disk offload 返回完整行,不需要 all_reduce。两者都负责 H2D。
        """
        multipliers, vocab_sizes, offsets = self._host_tables()
        ngram_ids = ngram_ids_from_history(
            token_history, self.ngram_size, self.heads_per_ngram,
            multipliers, vocab_sizes, offsets)
        return self.ngram_embedding.lookup_host(ngram_ids).flatten(-2)


class Qwen4MoeTextPLELayer(nn.Module):
    """PLE 层:把 n-gram 特征投影成 key/value,门控后注入每条 hyper-connection 流。

    - ``key_proj``: n-gram 特征 → ``hc_count * hidden_size``(每条流一个 key)
    - ``value_proj``: n-gram 特征 → ``hidden_size``(所有流共用一个 value)
    - 用 ``norm_query`` 归一化当前残差流、和 key 逐流点积得到标量门,再按流复制 value
    - 最后加一路 **dilated depthwise conv**(kernel=4, dilation=ngram_size=3),给局部语序信息

    这个模块同时注册成一个"带状态的线性层":conv 的历史(9 步)和一个序列最近
    ``context_len`` 个 token id 都存在统一页池里(见 CachePool 的 state 槽)。
    页池没绑定时(无 KV cache 的执行模式)一切按 fresh 序列处理:history 用 eos 填充、
    conv 用零状态,行为和 HF 的 ``cache=None`` 路径一致。
    """

    def __init__(self, config, layer_idx: int, ple_layer_index: int,
                 quant_config=None, prefix: str = ""):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        ple_embed_dim = config.ple_embed_dim
        self.ple_embedding = Qwen4MoeTextNGramEmbedding(
            config, ple_embed_dim, ple_layer_index, f"{prefix}.ple_embedding")

        # 这些投影在 checkpoint 里是 bf16 且各 rank 结果相同(残差流本来就是复制的),
        # 所以用 ReplicatedLinear,不需要 all_reduce。
        self.key_proj = ReplicatedLinear(
            ple_embed_dim, hc_hidden_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.key_proj")
        self.value_proj = ReplicatedLinear(
            ple_embed_dim, self.hidden_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.value_proj")
        self.norm_key = Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)

        conv_kernel_size = config.ple_conv_kernel_size
        self.ngram_size = config.ngram_size
        self.conv_dilation = config.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * self.conv_dilation
        self.conv1d = nn.Conv1d(
            hc_hidden_size, hc_hidden_size,
            kernel_size=conv_kernel_size, groups=hc_hidden_size,
            dilation=self.conv_dilation, bias=False)

        # 状态:conv 历史 + 最近 context_len 个 token id
        self.state_shapes = (
            (hc_hidden_size, self.short_conv_state_len),
            (self.ple_embedding.context_len,),
        )
        self.state_dtypes = (self.conv1d.weight.dtype, torch.int64)
        self.state_group = 0
        self.register_buffer("conv_pool", torch.empty(0), persistent=False)
        self.register_buffer("recurrent_pool", torch.empty(0), persistent=False)

        # CUDA graph 的 decode 路径:host 侧查表的结果写进这个静态 buffer,图里只读它。
        # `_pinned_embed` 是 H2D 的暂存(必须 pinned,否则 copy_ 不是异步的)。
        self._graph_embed: torch.Tensor | None = None
        self._pinned_embed: torch.Tensor | None = None
        # 验证步捕获缓冲槽位(由 Qwen4MoeForCausalLM 分配,用于接受前缀的状态修复)
        self._capture_slot: int | None = None

    # ---------------- CUDA graph 的 host 前处理 ----------------

    def bind_graph_embed(self, buffer: torch.Tensor) -> None:
        """绑定每步 PLE embedding 的静态 buffer(shape ``[max_bs, ple_embed_dim]``)。"""
        assert buffer.dim() == 2 and buffer.shape[-1] == self.ple_embedding.embedding_dim
        self._graph_embed = buffer

    @staticmethod
    def _decode_history(prev_row, current: int, eos: int) -> list[int]:
        """单条序列 decode 的 history,和 :meth:`token_history` 的 eos 分段逐位一致。

        ``prev_row`` 是 token ring 里的 ``context_len`` 个 id(可能不足,左侧补 eos)。
        """
        tokens = list(prev_row) + [current]
        last = len(tokens) - 1
        previous_eos = -1
        for position in range(last):           # cummax 到当前位置的**前一位**
            if tokens[position] == eos:
                previous_eos = position
        position_in_segment = last - (previous_eos + 1)
        return [tokens[last - shift] if position_in_segment >= shift else eos
                for shift in range(len(tokens))]

    def prepare_step(self, input_ids_host: list[int], bs: int) -> None:
        """graph 外的前处理:用 CPU 上的码表算好本步 PLE embedding。

        只做一次小的 D2H(读 token ring)和一次 H2D;查表的随机读都在 host,
        所以图里既没有 host 同步,也不会为 19 GiB 的码表挤占 KV cache。
        """
        embed = self._graph_embed
        assert embed is not None, "prepare_step 之前要先 bind_graph_embed"
        slot_ids = self._state_slot_ids()
        assert slot_ids is not None, "PLE 需要线性状态块(linear_slot_ids),调度器没分配"
        table = self.ple_embedding.ngram_embedding
        tp = (dist.is_available() and dist.is_initialized()
              and dist.get_world_size() > 1)
        rank0_reads = tp and getattr(table, "disk_offload", False)
        if rank0_reads and dist.get_rank() != 0:
            # Full rows are replicated: rank 1 waits for rank 0's broadcast
            # instead of duplicating the per-token random disk lookups.
            dist.broadcast(embed[:bs], src=0)
            return

        prev = self.recurrent_pool[slot_ids[:bs]].cpu().tolist()    # (bs, context_len)
        eos = self.ple_embedding.eos_token_id
        history = torch.tensor(
            [self._decode_history(prev[row], input_ids_host[row], eos) for row in range(bs)],
            dtype=torch.long, device="cpu")
        emb = self.ple_embedding.embed_host(history)                # (bs, ple_embed_dim)
        if self._pinned_embed is None or self._pinned_embed.shape[0] < bs:
            self._pinned_embed = torch.empty(
                (bs, emb.shape[-1]), dtype=emb.dtype, device="cpu", pin_memory=True)
        self._pinned_embed[:bs].copy_(emb)
        embed[:bs].copy_(self._pinned_embed[:bs], non_blocking=True)
        if rank0_reads:
            dist.broadcast(embed[:bs], src=0)
        elif table.needs_tp_reduce:
            dist.all_reduce(embed[:bs])

    def prepare_step_verify(self, input_ids_rows_host: list[int], bs: int,
                            seq_width: int, linear_slot_ids: torch.Tensor) -> None:
        """验证步的 graph 外前处理:一次算好 ``bs * seq_width`` 行的 PLE embedding。

        每序列的 ``seq_width`` 个输入 token 依次推进 host 侧 token ring,和逐 token
        decode 的 ``_decode_history`` 语义逐位一致。
        """
        embed = self._graph_embed
        assert embed is not None, "prepare_step_verify 之前要先 bind_graph_embed"
        rows_n = bs * seq_width
        if rows_n == 0:
            return
        table = self.ple_embedding.ngram_embedding
        tp = (dist.is_available() and dist.is_initialized()
              and dist.get_world_size() > 1)
        rank0_reads = tp and getattr(table, "disk_offload", False)
        if rank0_reads and dist.get_rank() != 0:
            dist.broadcast(embed[:rows_n], src=0)
            return
        slot_ids = linear_slot_ids[:bs, self.state_group]
        prev = self.recurrent_pool[slot_ids].cpu().tolist()    # (bs, context_len)
        eos = self.ple_embedding.eos_token_id
        context_len = self.ple_embedding.context_len
        histories = []
        for seq in range(bs):
            ring = list(prev[seq])
            base = seq * seq_width
            for t in range(seq_width):
                token = int(input_ids_rows_host[base + t])
                histories.append(self._decode_history(ring, token, eos))
                ring = (ring + [token])[-context_len:]
        history = torch.tensor(histories, dtype=torch.long, device="cpu")
        emb = self.ple_embedding.embed_host(history)
        if self._pinned_embed is None or self._pinned_embed.shape[0] < rows_n:
            self._pinned_embed = torch.empty(
                (rows_n, emb.shape[-1]), dtype=emb.dtype, device="cpu", pin_memory=True)
        self._pinned_embed[:rows_n].copy_(emb)
        embed[:rows_n].copy_(self._pinned_embed[:rows_n], non_blocking=True)
        if rank0_reads:
            dist.broadcast(embed[:rows_n], src=0)
        elif table.needs_tp_reduce:
            dist.all_reduce(embed[:rows_n])

    def _advance_recurrent_state(self, slot_ids: torch.Tensor | None,
                                 input_ids: torch.Tensor | None) -> None:
        """图内推进 token ring:下一步的 host 前处理要读它(decode 不再走 token_history)。"""
        if slot_ids is None or input_ids is None:
            return
        if (os.environ.get("KAVOR_DISABLE_PLE_FUSED", "") in ("", "0")
                and ple_token_ring_advance(
                    self.recurrent_pool, slot_ids, input_ids)):
            return
        prev = self.recurrent_pool[slot_ids]                        # (T, context_len)
        self.recurrent_pool[slot_ids] = torch.cat(
            (prev[:, 1:], input_ids.reshape(-1, 1).to(prev.dtype)), dim=1)

    # ---------------- 状态 ----------------

    @property
    def has_state_pool(self) -> bool:
        return self._state_slot_ids() is not None

    def _state_slot_ids(self) -> torch.Tensor | None:
        """本组的状态块 id;页池未绑定时返回 None(全程按 fresh 序列算)。"""
        if self.recurrent_pool.numel() == 0:
            return None
        ids = get_context().linear_slot_ids
        if ids is None:
            return None
        return ids[:, self.state_group]

    def get_linear_slot_ids(self) -> torch.Tensor:
        ids = self._state_slot_ids()
        assert ids is not None, "PLE 需要线性状态块(linear_slot_ids),调度器没分配"
        return ids

    def sequence_bounds(self) -> list[tuple[int, int, int]]:
        """逐序列的 ``(start, end, num_cached)``;``num_cached`` 是本段之前已有的 token 数。

        ``num_cached == 0`` 说明这条序列是 fresh 的,状态池里那格是上一次用过的脏数据,
        不能读(和 GDN 的 ``prefix`` 判断一致)。
        """
        context = get_context()
        if context.is_prefill:
            if context.cu_seqlens_q_host is not None:
                starts = list(context.cu_seqlens_q_host)
                ends = list(context.cu_seqlens_k_host)
            else:
                starts = context.cu_seqlens_q.tolist()
                ends = context.cu_seqlens_k.tolist()
            return [(starts[i], starts[i + 1],
                     ends[i + 1] - ends[i] - (starts[i + 1] - starts[i]))
                    for i in range(len(starts) - 1)]
        lengths = context.context_lens.tolist()
        return [(i, i + 1, lengths[i] - 1) for i in range(len(lengths))]

    def token_history(self, input_ids: torch.Tensor,
                      slot_ids: torch.Tensor | None) -> torch.Tensor:
        """``(T, ngram_size)`` 的 token history:段内往前取,段首回退到上一段留在块里的 id。

        和 HF 的 ``_shift_right_ignore_eos`` 对齐的两条语义:

        1. **以 eos 分段**:每遇到一个 ``eos_token_id``,n-gram 上下文从头开始
           (``segment_start = 上一个 eos 的位置 + 1``);
        2. **位置是序列内绝对位置**:状态里的 ``context_len`` 个 id 也算进 history,不能
           用「本段内的相对偏移」判越界 —— 否则 decode 时 shift≥1 全被判成 eos,
           chunked prefill 每段的头两个 token 也会算错。
        """
        eos = self.ple_embedding.eos_token_id
        context_len = self.ple_embedding.context_len
        bounds = self.sequence_bounds()
        prev_ids = None if slot_ids is None else self.recurrent_pool[slot_ids]

        history = input_ids.new_full((input_ids.numel(), self.ngram_size), eos)
        new_prev = input_ids.new_zeros(len(bounds), context_len)
        for row, (start, end, num_cached) in enumerate(bounds):
            if prev_ids is not None and num_cached > 0:
                past = prev_ids[row]
            else:                                   # fresh:上下文用 eos 填充
                past = input_ids.new_full((context_len,), eos)
            tokens = torch.cat((past, input_ids[start:end]))
            positions = torch.arange(tokens.numel(), device=input_ids.device)
            # 上一个 eos 的位置(不含当前位置)→ 段起点
            eos_positions = torch.where(tokens == eos, positions, -1)
            previous_eos = F.pad(eos_positions.cummax(0).values[:-1], (1, 0), value=-1)
            position_in_segment = positions - (previous_eos + 1)
            for shift in range(self.ngram_size):
                source = positions - shift
                value = tokens[source.clamp_min(0)]
                valid = (position_in_segment >= shift) & (source >= 0)
                history[start:end, shift] = torch.where(valid, value, eos)[context_len:]
            new_prev[row] = tokens[-context_len:]
        if slot_ids is not None:
            self.recurrent_pool[slot_ids] = new_prev
        return history

    def short_conv(self, hidden_states: torch.Tensor,
                   slot_ids: torch.Tensor | None) -> torch.Tensor:
        """dilated depthwise conv + silu,历史长度 ``short_conv_state_len``。"""
        # decode 每条序列只有一个 token,而且一定接着 prefill(状态有效):整批一次算,
        # 无逐序列 Python 循环、无 host 同步,可以进 CUDA graph。
        if slot_ids is not None and not get_context().is_prefill:
            return self._short_conv_decode(hidden_states, slot_ids)

        bounds = self.sequence_bounds()
        weight = self.conv1d.weight
        out = torch.empty_like(hidden_states)
        for row, (start, end, num_cached) in enumerate(bounds):
            if slot_ids is not None and num_cached > 0:
                state = self.conv_pool[slot_ids[row]]               # (C, L)
            else:                                   # fresh:卷积历史从零开始
                state = hidden_states.new_zeros(
                    hidden_states.shape[-1], self.short_conv_state_len)
            current = hidden_states[start:end].transpose(0, 1)     # (C, T)
            window = torch.cat((state, current), dim=1)
            conv = F.conv1d(window.unsqueeze(0), weight, dilation=self.conv_dilation,
                            groups=weight.shape[0])[0]
            out[start:end] = F.silu(conv).transpose(0, 1)
            if slot_ids is not None:
                self.conv_pool[slot_ids[row]] = window[:, -self.short_conv_state_len:]
        return out

    def _short_conv_decode(self, hidden_states: torch.Tensor,
                           slot_ids: torch.Tensor) -> torch.Tensor:
        """decode 整批 depthwise conv:跨序列一次读写,状态按 slot 原地前移。"""
        weight = self.conv1d.weight                              # (C, 1, K)
        kernel_size = weight.shape[-1]
        state = self.conv_pool[slot_ids]                         # (T, C, L)
        window = torch.cat((state, hidden_states.unsqueeze(-1)), dim=-1)  # (T, C, L+1)
        acc = None
        for tap in range(kernel_size):                           # dilation 抽头
            term = (window[..., tap * self.conv_dilation].float()
                    * weight[:, 0, tap].float())
            acc = term if acc is None else acc + term
        self.conv_pool[slot_ids] = window[..., 1:]               # 整体前移一格
        return F.silu(acc).to(hidden_states.dtype)

    def _short_conv_window(self, hidden_states: torch.Tensor,
                           slot_ids: torch.Tensor, seq_width: int,
                           defer: bool) -> torch.Tensor:
        """多行窗口(每序列 ``seq_width`` 行)的 depthwise conv,状态按序列推进。

        张量形状只依赖 batch 和 ``seq_width``,无逐序列循环/主机同步,可进 CUDA graph。
        ``defer=True`` 时只读旧状态不写回(验证步由接受前缀的 repair 更新)。
        """
        B = slot_ids.numel()
        T, C = hidden_states.shape
        assert T == B * seq_width, (T, B, seq_width)
        x = hidden_states.view(B, seq_width, C)
        state = self.conv_pool[slot_ids]                          # (B, C, L)
        weight = self.conv1d.weight                              # (C, 1, K)
        kernel_size = weight.shape[-1]
        out = torch.empty_like(x)
        for t in range(seq_width):
            window = torch.cat((state, x[:, t].unsqueeze(-1)), dim=-1)
            acc = None
            for tap in range(kernel_size):
                term = (window[..., tap * self.conv_dilation].float()
                        * weight[:, 0, tap].float())
                acc = term if acc is None else acc + term
            out[:, t] = F.silu(acc).to(hidden_states.dtype)
            state = window[..., 1:]
        if not defer:
            self.conv_pool[slot_ids] = state
        return out.view(T, C)

    # ---------------- 前向 ----------------

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        context = get_context()
        slot_ids = self._state_slot_ids()
        is_verify = context.verify_tokens and not context.is_prefill
        group = int(getattr(context, "decode_group_size", 1) or 1)
        # decode 用 graph 外算好的 embedding(prefill 永远是 eager,走真实查表)
        graph_embed = None if context.is_prefill else self._graph_embed
        if graph_embed is not None:
            embeddings = graph_embed[: hidden_states.shape[0]]
            if not is_verify and not context.defer_linear_state:
                self._advance_recurrent_state(slot_ids, input_ids)
        else:
            embeddings = self.ple_embedding(self.token_history(input_ids, slot_ids))

        fused_ok = os.environ.get("KAVOR_DISABLE_PLE_FUSED", "") in ("", "0")
        fused_kv = getattr(self, "_fused_decode_kv", None)
        gated_value = None
        if (fused_ok and fused_kv is not None and embeddings.is_cuda
                and embeddings.shape[0] <= 64 and not context.is_prefill):
            from kavor.kernels.fp8.decode_gemm import decode_fp8_linear
            fw, fs, widths = fused_kv
            kv = decode_fp8_linear(embeddings, fw, fs)
            key_raw, value = kv.split(widths, dim=-1)
            if ple_norm_gate_supported(
                    key_raw, hidden_states, value, self.norm_key.weight,
                    self.norm_query.weight, self.hc_count, self.hidden_size):
                gated_value = ple_norm_gate(
                    key_raw, hidden_states, value, self.norm_key.weight,
                    self.norm_query.weight, self.hc_count, self.hidden_size,
                    self.norm_query.eps)
        if gated_value is None:
            key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(
                -1, (self.hc_count, self.hidden_size))
            value = self.value_proj(embeddings)
            query_normed = self.norm_query(hidden_states).unflatten(
                -1, (self.hc_count, self.hidden_size))
            gate = (key_normed * query_normed).sum(
                dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)

        normed = self.norm_conv(gated_value)
        if is_verify or (not context.is_prefill and group > 1):
            store = getattr(context, "gdp_capture_store", None)
            if is_verify and store is not None and self._capture_slot is not None:
                store.capture_ple(self._capture_slot, normed, input_ids)
            if (fused_ok and slot_ids is not None
                    and ple_short_conv_window_supported(
                        normed, gated_value, self.conv1d.weight, self.conv_pool,
                        slot_ids, group, context.defer_linear_state)):
                return ple_short_conv_window(
                    gated_value, normed, self.conv1d.weight, self.conv_pool,
                    slot_ids, group, defer=context.defer_linear_state)
            return gated_value + self._short_conv_window(
                normed, slot_ids, group, defer=context.defer_linear_state)
        if (fused_ok and slot_ids is not None and not context.is_prefill
                and ple_short_conv_decode_supported(
                    normed, gated_value, self.conv1d.weight, self.conv_pool,
                    slot_ids)):
            return ple_short_conv_decode(
                gated_value, normed, self.conv1d.weight, self.conv_pool,
                slot_ids)
        return gated_value + self.short_conv(normed, slot_ids)


# ---------------------------------------------------------------------------
# QSA indexer + attention(设备侧算子与缓存在 kavor/kernels/attention/qsa.py)
# ---------------------------------------------------------------------------

class Qwen4MoeTextQSAIndexer(nn.Module):
    """QSA indexer 的权重 + 压缩/选块状态。

    投影、norm、rope 在这里;压缩键 paged cache、每序列 raw key 环、top-k 选块和
    token 展开都在 :class:`kavor.kernels.attention.qsa.QSAIndexerState` 里,
    和模型层解耦。
    """

    def __init__(self, config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads            # 4
        self.index_kv_heads = config.indexer_kv_heads          # 1
        self.index_head_dim = config.indexer_head_dim          # 128
        self.token_topk = int(config.indexer_budget)           # 2048
        self.compress_ratio = int(config.indexer_compress_ratio)   # 4
        assert self.token_topk % self.compress_ratio == 0
        self.block_topk = self.token_topk // self.compress_ratio    # 512
        self.cache_dtype = getattr(config, "dtype", torch.bfloat16)
        self.norm_eps = config.rms_norm_eps

        # checkpoint 里是 bf16(不在 quantization_config 里),不用量化方法
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False, prefix=f"{prefix}.index_qk_proj",
        )
        self.q_layernorm = Qwen3_5RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen3_5RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)

        # 和主干 attention 同一套 partial MRoPE(rotary_dim = head_dim * 0.25),
        # 但作用在 index_head_dim 上;这里只借用它的 inv_freq / freq_row。
        rope_parameters = getattr(config, "rope_parameters", None) or {}
        self.rotary_emb = Qwen3_5MRotaryEmbedding(
            int(rope_parameters.get("partial_rotary_factor", 1.0) * config.head_dim),
            rope_parameters.get("rope_theta", 10000000),
            rope_parameters.get("mrope_section") or [11, 11, 10],
        )
        self.rotary_dim = self.rotary_emb.rotary_dim

        # 压缩键 paged cache + 每序列 raw key 环:CachePool 通过这个子模块的
        # state_shapes / extra_cache_bytes 协议绑定页池
        self.state = QSAIndexerState(
            self.compress_ratio, self.index_kv_heads, self.index_head_dim,
            self.block_topk, self.cache_dtype,
        )
        self.state.bind_prepare_params(
            self.k_layernorm.weight,
            self.rotary_emb.inv_freq,
            self.rotary_emb.freq_row,
            config.rms_norm_eps,
            self.rotary_dim,
        )

    def rope(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """(T, H, D) 上只转前 ``rotary_dim`` 列。

        ``positions`` 可以是 (T,) 的逻辑位置(纯文本),也可以是 (3, T) 的 MRoPE
        三轴位置;后者的每个频率维走自己的位置流。
        """
        inv_freq = self.rotary_emb.inv_freq
        if positions.dim() == 1:      # 纯文本:三条 mrope 流相同
            angles = positions.float().unsqueeze(-1) * inv_freq
        else:                          # (3, T):每个频率维取自己的位置流
            angles = positions[self.rotary_emb.freq_row].transpose(0, 1).float() * inv_freq
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)

        return apply_rotary_pos_emb(x, cos=cos, sin=sin, unsqueeze_dim=1)

    def _compress(self, mean_keys: torch.Tensor, group_positions: torch.Tensor) -> torch.Tensor:
        """块均值 → k_layernorm → 块起点 rope;``QSAIndexerState`` 的回调。"""
        normed = self.k_layernorm(
            mean_keys.reshape(-1, self.index_head_dim)
        ).view(-1, self.index_kv_heads, self.index_head_dim)
        return self.rope(group_positions, normed)

    def forward(self, hidden_states: torch.Tensor,
                position_ids: torch.Tensor | None = None,
                qk: torch.Tensor | None = None) -> torch.Tensor | None:
        """返回 ``[T, selection_width + 1]`` 的 token 选择(末列是有效数)。"""
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0 or position_ids is None:
            return None

        if qk is None:
            if (os.environ.get("KAVOR_DISABLE_QSA_IDX_GEMV", "") in ("", "0")
                    and bf16_gemv_supported(
                        hidden_states, self.index_qk_proj.weight)):
                qk = bf16_gemv_linear(
                    hidden_states, self.index_qk_proj.weight)
            else:
                qk = self.index_qk_proj(hidden_states)
        q, raw_keys = qk.split(
            (self.index_n_heads * self.index_head_dim,
             self.index_kv_heads * self.index_head_dim), dim=-1)
        q = q.view(num_tokens, self.index_n_heads, self.index_head_dim)
        if HAS_TRITON and q.is_cuda:
            _qsa_q_prepare(
                q, position_ids, self.q_layernorm.weight,
                self.rotary_emb.inv_freq, self.rotary_emb.freq_row,
                self.rotary_dim, self.norm_eps)
        else:
            q = self.q_layernorm(q)
            q = self.rope(position_ids, q)
        raw_keys = raw_keys.view(num_tokens, self.index_kv_heads, self.index_head_dim)
        return self.state.update_and_select(q, raw_keys, position_ids, self._compress)


class Qwen4MoeTextAttention(nn.Module):
    """Qwen4 的 full attention:分页 KV + QSA 稀疏消费端。

    K/V 和其它 attention 层一样写进统一页池(``store_kvcache``),然后 QSA indexer
    为每个 query 选出 ``block_topk`` 个压缩块;FlashInfer 的
    ``qsa_sparse_paged_attention`` 只 gather 这些块的 token(外加当前未满组的
    causal tail),并把 sigmoid 输出门融在 kernel 里。

    没有页池/块表时(预热或空 batch)退回 packed causal flash,保证 profile 路径
    仍然能跑。
    """

    def __init__(self, config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()

        tp_size = dist.get_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0, (
            f"注意力头数({self.total_num_heads})不能被 tensor_parallel_size={tp_size} 整除")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0, (
            f"KV 头数({self.total_num_kv_heads})不能被 tensor_parallel_size={tp_size} 整除:"
            f"这个模型的 TP 上限是 {self.total_num_kv_heads}")
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.num_key_value_groups = self.total_num_heads // self.total_num_kv_heads
        self.head_dim = config.head_dim or config.hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5

        output_size = (2 * self.total_num_heads + 2 * self.total_num_kv_heads) * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            output_size,
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            q_gate=True,    # q_proj 里 q 和门控拼在一起(q 占两份宽度)
            bias=config.attention_bias,
            quant_config=quant_config, prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            config.attention_bias,
            quant_config=quant_config, prefix=f"{prefix}.o_proj",
        )

        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        rope_parameters = getattr(config, "rope_parameters", None) or {}
        # partial_rotary_factor=0.25:只转 head_dim 的前 1/4,其余维度原样通过。
        self.rotary_emb = Qwen3_5MRotaryEmbedding(
            int(self.head_dim * rope_parameters.get("partial_rotary_factor", 1.0)),
            rope_parameters.get("rope_theta", 10000000),
            rope_parameters.get("mrope_section") or [11, 11, 10],
        )

        # index_qk_proj / q_layernorm / k_layernorm 在 checkpoint 里是 bf16
        # (不在 quantization_config 里),所以只需要名字对上,不需要量化方法。
        self.indexer = Qwen4MoeTextQSAIndexer(config, layer_idx, quant_config, f"{prefix}.indexer")

        # CachePool 按 k_cache/v_cache 发现并绑定每个 attention 层的主 KV 页
        self.num_kv_slots = 1
        self.k_cache = [torch.tensor([]) for _ in range(self.num_kv_slots)]
        self.v_cache = [torch.tensor([]) for _ in range(self.num_kv_slots)]

    def _attend_varlen(self, query: torch.Tensor, key: torch.Tensor,
                       value: torch.Tensor) -> torch.Tensor:
        """无页池时的 packed causal fallback(预热 / 空块表)。"""
        context = get_context()
        assert context.is_prefill, (
            "Qwen4 的 attention 需要页池;decode 走 flashinfer QSA kernel,"
            "走到这里说明 KV cache 没绑定")
        return flash_attn_varlen_func(
            query, key, value,
            cu_seqlens_q=context.cu_seqlens_q,
            cu_seqlens_k=context.cu_seqlens_k,
            max_seqlen_q=context.max_seqlen_q,
            max_seqlen_k=context.max_seqlen_k,
            softmax_scale=self.scaling,
            causal=True,
        )

    def _qsa_attend(self, query: torch.Tensor, gate: torch.Tensor,
                    selected: torch.Tensor) -> torch.Tensor:
        """只对 indexer 选中的 token 做 gated GQA(分页 KV)。"""
        context = get_context()
        num_tokens = query.shape[0]
        if context.is_prefill:
            if context.prefill_token_req is not None:
                token_to_req = context.prefill_token_req
            else:
                cu_q = context.cu_seqlens_q
                lengths = (cu_q[1:] - cu_q[:-1]).to(torch.int64)
                token_to_req = torch.repeat_interleave(
                    torch.arange(cu_q.numel() - 1, dtype=torch.int32, device=query.device),
                    lengths)
        else:
            token_to_req = torch.arange(
                num_tokens, dtype=torch.int32, device=query.device)

        return sparse_attention(
            query, self.k_cache[0], self.v_cache[0], selected,
            context.block_tables, token_to_req, context.is_prefill, gate,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        context = get_context()
        qk = None
        q_w = getattr(self.qkv_proj, "_decode_fp8_weight", None)
        q_s = getattr(self.qkv_proj, "_decode_fp8_scale", None)
        idx_w = self.indexer.index_qk_proj.weight
        if (q_w is not None and q_s is not None
                and hidden_states.is_cuda and hidden_states.shape[0] <= 16
                and not context.is_prefill
                and os.environ.get("KAVOR_DISABLE_QSA_IDX_GEMV", "") in ("", "0")
                and idx_w.dtype == torch.bfloat16 and idx_w.is_contiguous()):
            cfg = decode_gemm_config(1, q_w.shape[0], q_w.shape[1])
            if (q_w.shape[0] % cfg.block_n == 0
                    and idx_w.shape[0] % cfg.block_n == 0):
                qkv, qk = decode_fp8_linear_tail(
                    hidden_states, q_w, q_s, idx_w)
            else:
                qkv = self.qkv_proj(hidden_states)
        else:
            qkv = self.qkv_proj(hidden_states)
        query_gate, key_states, value_states = qkv.split(
            [2 * self.q_size, self.kv_size, self.kv_size], dim=-1)
        query_states, gate = query_gate.view(
            *input_shape, -1, self.head_dim * 2).chunk(2, dim=-1)
        gate = gate.contiguous()

        query_states = query_states.view(hidden_shape)
        key_states = key_states.view(hidden_shape)
        value_states = value_states.view(hidden_shape)

        # 融合 q/k Gemma RMSNorm + partial MRoPE 单 kernel(in-place);回退到
        # 原来的 norm kernel + rope kernel。
        if query_states.is_cuda and self.rotary_emb.rotary_dim * 2 <= self.head_dim:
            apply_mrope_partial_norm(
                position_ids, query_states, key_states,
                self.q_norm.weight, self.k_norm.weight,
                self.rotary_emb.inv_freq, self.rotary_emb.freq_row,
                self.rotary_emb.rotary_dim, self.q_norm.eps)
        else:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)
            self.rotary_emb(position_ids, query_states, key_states)

        use_cache = (self.k_cache[0].numel() > 0
                     and context.block_tables is not None
                     and context.slot_mapping is not None
                     and context.slot_mapping.numel() == query_states.shape[0])
        selected = None
        if use_cache:
            store_kvcache(key_states, value_states,
                          self.k_cache[0], self.v_cache[0], context.slot_mapping)
            selected = self.indexer(hidden_states, position_ids, qk=qk)

        if selected is not None:
            attn_output = self._qsa_attend(query_states, gate, selected)
        else:
            attn_output = self._attend_varlen(query_states, key_states, value_states)
            attn_output = attn_output * torch.sigmoid(gate)

        return self.o_proj(attn_output.reshape(*input_shape, -1))


# ---------------------------------------------------------------------------
# hyper-connection 残差 + 层
# ---------------------------------------------------------------------------

class Qwen4MoeTextGatedResidual(nn.Module):
    """hyper-connection 的"混流/注回"单元。

    ``hc_norm`` 按 ``hidden_size`` 分组归一化 ``hc_count`` 条流;低秩(``hc_lowrank``)
    的 down/up 给出每条流在每个通道上的混合权重,把 4 条流压成 1 路喂给子层;
    ``block_inject_weight`` 再给出子层输出注回各条流的权重(``use_combine=False``
    时只做混流,用于模型末尾的 ``hyper_connection_mixer``,它同时充当最终 RMSNorm)。
    """

    def __init__(self, config, use_combine: bool = True, quant_config=None, prefix: str = ""):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4MoeTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        # 这些线性层在 checkpoint 里都是 bf16,TP 下各 rank 结果相同 → Replicated
        self.input_mix_weight_down = ReplicatedLinear(
            hc_hidden_size, config.hc_lowrank, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.input_mix_weight_down")
        self.input_mix_weight_up = ReplicatedLinear(
            config.hc_lowrank, hc_hidden_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.input_mix_weight_up")
        self.block_inject_weight = (
            ReplicatedLinear(hc_hidden_size, self.hc_count, bias=False,
                             quant_config=quant_config, prefix=f"{prefix}.block_inject_weight")
            if use_combine else None)

    def forward(self, hyper_input: torch.Tensor,
                pre_normed: torch.Tensor | None = None):
        hyper_normed = (self.hc_norm(hyper_input) if pre_normed is None
                        else pre_normed)
        w_inj = (None if self.block_inject_weight is None
                 else self.block_inject_weight.weight)
        if hc_fused_supported(
                hyper_normed, self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight, w_inj,
                self.hc_count, self.hidden_size):
            # decode 小 batch:down+silu / up+sigmoid 均值 / injection 三个融合
            # GEMV,silu、两次除 hc、sigmoid、乘 2 都不再单独发 kernel
            down_i8 = getattr(self, "_int8_down_weight", None)
            if (down_i8 is not None and not get_context().is_prefill):
                mixed_input, injection_weights = hc_fused_mix_int8(
                    hyper_normed, down_i8, self._int8_down_scale,
                    self._int8_up_weight, self._int8_up_scale, w_inj,
                    self.hc_count, self.hidden_size)
            else:
                mixed_input, injection_weights = hc_fused_mix(
                    hyper_normed, self.input_mix_weight_down.weight,
                    self.input_mix_weight_up.weight, w_inj,
                    self.hc_count, self.hidden_size)
            if injection_weights is None:
                return mixed_input
            return mixed_input, hyper_input, injection_weights
        down_out = self.input_mix_weight_down(hyper_normed)
        if down_out.is_cuda and down_out.is_contiguous():
            mix_weight = hc_silu_div(down_out, self.hc_count)
        else:
            mix_weight = F.silu(down_out / self.hc_count)
        up_logits = self.input_mix_weight_up(mix_weight)
        # sigmoid/乘/跨流均值融合成一个 kernel,不物化 (T, hc, hidden) 的中间量
        mixed_input = hc_mix_mean(
            up_logits, hyper_normed, self.hc_count, self.hidden_size)
        if self.block_inject_weight is None:
            return mixed_input
        w_inj = self.block_inject_weight.weight
        if (hyper_normed.is_cuda and hyper_normed.is_contiguous()
                and w_inj.is_cuda and w_inj.is_contiguous()
                and w_inj.dtype == torch.bfloat16):
            injection_weights = hc_inject_weights_dense(
                hyper_normed, w_inj, self.hc_count, self.hidden_size)
        else:
            injection_weights = 2 * torch.sigmoid(
                self.block_inject_weight(hyper_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights


class Qwen4MoeTextDecoderLayer(nn.Module):
    """一个 decoder 层:(GDN 线性注意力 | QSA full 注意力) + MoE,跑在 hc_count 条流上。

    与 Qwen3.5 的 decoder layer 相比没有 ``input_layernorm`` / ``post_attention_layernorm``,
    也没有裸残差相加:每个子层前用 hyper-connection 混流,输出再按 injection 权重注回。
    """

    def __init__(self, config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen4MoeTextGatedDeltaNet(
                config, layer_idx, quant_config, f"{prefix}.linear_attn")
        elif self.block_type == "full_attention":
            self.self_attn = Qwen4MoeTextAttention(
                config, layer_idx, quant_config, f"{prefix}.self_attn")
        else:
            raise ValueError(f"未知的 layer_types[{layer_idx}]={self.block_type!r}")
        self.mlp = Qwen4MoeTextSparseMoeBlock(config, quant_config, f"{prefix}.mlp")

        # ple_layer_ids 是 1-based 的层号,绝大多数层没有 PLE
        ple_layer_index = (config.ple_layer_ids.index(layer_idx + 1)
                           if layer_idx + 1 in config.ple_layer_ids else None)
        self.ple = (Qwen4MoeTextPLELayer(
            config, layer_idx, ple_layer_index, quant_config, f"{prefix}.ple")
            if ple_layer_index is not None else None)

        self.attn_hyper_connection = Qwen4MoeTextGatedResidual(
            config, quant_config=quant_config, prefix=f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection = Qwen4MoeTextGatedResidual(
            config, quant_config=quant_config, prefix=f"{prefix}.mlp_hyper_connection")
        # Look-ahead norm of the next sublayer (set by Qwen4MoeTextModel) so
        # hc_inject can fuse with the next grouped RMSNorm on decode steps.
        self._next_hc_norm = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
        ple_input_ids: torch.LongTensor | None = None,
        pre_normed: torch.Tensor | None = None,
        return_normed: bool = False,
    ) -> torch.Tensor:
        ctx = get_context()
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids)
            pre_normed = None
        use_fused = (
            hidden_states.is_cuda and not ctx.is_prefill
            and hidden_states.shape[0] <= 64
            and os.environ.get("KAVOR_DISABLE_HC_INJECT_NORM", "") in ("", "0")
        )

        # Token Mixer
        mixed, hyper_input, injection_weights = self.attn_hyper_connection(
            hidden_states, pre_normed=pre_normed if use_fused else None)
        if self.block_type == "linear_attention":
            block_out = self.linear_attn(mixed)
        else:
            block_out = self.self_attn(mixed, position_ids=position_ids)
        mlp_norm = self.mlp_hyper_connection.hc_norm
        if (use_fused and injection_weights is not None
                and hc_inject_norm_supported(
                    block_out, injection_weights, hyper_input,
                    mlp_norm.weight, self.hc_count, self.hidden_size)):
            hidden_states, normed = hc_inject_and_norm(
                block_out, injection_weights, hyper_input,
                self.hc_count, self.hidden_size, mlp_norm.weight, mlp_norm.eps)
            mixed, hyper_input, injection_weights = self.mlp_hyper_connection(
                hidden_states, pre_normed=normed)
        else:
            hidden_states = hc_inject(
                block_out, injection_weights, hyper_input,
                self.hc_count, self.hidden_size)
            mixed, hyper_input, injection_weights = self.mlp_hyper_connection(
                hidden_states)

        # Fully Connected(MoE)
        block_out = self.mlp(mixed)
        next_norm = self._next_hc_norm
        if (use_fused and return_normed and next_norm is not None
                and injection_weights is not None
                and hc_inject_norm_supported(
                    block_out, injection_weights, hyper_input,
                    next_norm[0], self.hc_count, self.hidden_size)):
            hidden_states, normed = hc_inject_and_norm(
                block_out, injection_weights, hyper_input,
                self.hc_count, self.hidden_size, next_norm[0], next_norm[1])
            return hidden_states, normed
        hidden_states = hc_inject(
            block_out, injection_weights, hyper_input, self.hc_count, self.hidden_size)
        return (hidden_states, None) if return_normed else hidden_states


class Qwen4MoeTextModel(nn.Module):
    """embedding → hc_count 条残差流 → 40 层 → mixer 混回 hidden_size。

    checkpoint 里没有独立的 ``model.norm``:最终归一化在 ``hyper_connection_mixer``
    (``use_combine=False``)的 ``hc_norm`` 里。
    """

    def __init__(self, config, quant_config=None, prefix: str = "model.language_model"):
        super().__init__()
        self.config = config
        self.hc_count = config.hc_count
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen4MoeTextDecoderLayer(config, layer_idx, quant_config,
                                      f"{prefix}.layers.{layer_idx}")
             for layer_idx in range(config.num_hidden_layers)]
        )
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(
            config, use_combine=False, quant_config=quant_config,
            prefix=f"{prefix}.hyper_connection_mixer")
        self.has_linear_attention = any(
            t == "linear_attention" for t in config.layer_types)
        self.has_ple = any(ple is not None for ple in
                           (layer.ple for layer in self.layers))
        self.linear_padding_slot: int | None = None
        # MTP 投机解码需要把"最终 mixer 之前"的 multi-stream hidden 交给草稿头;
        # 开启时 forward 返回 hc_count * hidden_size 维隐藏状态,compute_logits 再收拢。
        self.return_multi_stream = (
            getattr(config, "speculative_method", "none") == "mtp")
        # Fuse each layer's final hc_inject with the next sublayer's grouped
        # RMSNorm; PLE layers mutate the residual stream before their norm, so
        # the look-ahead link is skipped across them.
        for idx, layer in enumerate(self.layers):
            if idx + 1 < len(self.layers):
                nxt = self.layers[idx + 1]
                if nxt.ple is None:
                    hc_norm = nxt.attn_hyper_connection.hc_norm
                    layer._next_hc_norm = (hc_norm.weight, hc_norm.eps)
            elif not self.return_multi_stream:
                hc_norm = self.hyper_connection_mixer.hc_norm
                layer._next_hc_norm = (hc_norm.weight, hc_norm.eps)
        # 上层 Qwen3_5Model.forward 只把 inputs_embeds 传下来,PLE 需要原始 token ids,
        # 这里留一个"待用 id"的槽(Qwen4MoeModel.forward 填,本层消费一次)。
        self.pending_input_ids: torch.LongTensor | None = None

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
    ) -> torch.Tensor:
        if input_ids is None:
            input_ids = self.pending_input_ids
            self.pending_input_ids = None

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("You must specify at least one of input_ids or inputs_embeds")
            inputs_embeds = self.embed_tokens(input_ids)
        elif input_ids is None and self.has_ple:
            raise ValueError(
                "Qwen4 的 PLE 需要原始 token id(算 n-gram 特征);只给 inputs_embeds 跑不了")

        # Kavor 侧没有 batch 维:(T, H) -> (T, hc_count * H)。
        # 注意不能写 repeat(1, 1, hc),那会在前面补一维变成 (1, T, hc*H)。
        hidden_states = inputs_embeds.repeat(1, self.hc_count)
        ctx = get_context()
        use_fused = (
            not ctx.is_prefill
            and os.environ.get("KAVOR_DISABLE_HC_INJECT_NORM", "") in ("", "0")
        )
        pre_normed = None
        num_layers = len(self.layers)
        for idx, decoder_layer in enumerate(self.layers):
            if decoder_layer.ple is not None:
                pre_normed = None
            want_normed = use_fused and (
                (idx < num_layers - 1 and self.layers[idx + 1].ple is None)
                or (idx == num_layers - 1 and not self.return_multi_stream))
            if want_normed:
                hidden_states, pre_normed = decoder_layer(
                    hidden_states,
                    position_ids=position_ids,
                    ple_input_ids=input_ids,
                    pre_normed=pre_normed,
                    return_normed=True,
                )
            else:
                hidden_states = decoder_layer(
                    hidden_states,
                    position_ids=position_ids,
                    ple_input_ids=input_ids,
                    pre_normed=pre_normed if use_fused else None,
                )
                pre_normed = None

        if self.return_multi_stream:
            return hidden_states
        return self.hyper_connection_mixer(hidden_states, pre_normed=pre_normed)


class Qwen4CaptureStore:
    """验证步的中间结果缓冲:接受前缀的 GDN / PLE / QSA 状态修复用。

    GDN 保存 pre-conv 投影 + 门控投影,PLE 保存 conv 输入(normed)与 token id,
    QSA indexer 保存 raw keys 与每行绝对位置。缓冲区按 (模块槽位, max_rows) 排布,
    verify 图里的写入是固定切片,repair 按接受长度挑行回放。
    """

    def __init__(self, num_gdn: int, gdn_conv_dim: int, gdn_v_heads: int,
                 num_qsa: int, qsa_kv_heads: int, qsa_head_dim: int,
                 num_ple: int, ple_dim: int, max_rows: int, device):
        bf16 = torch.bfloat16
        self.max_rows = int(max_rows)
        self.device = device
        self.gdn_mixed = torch.empty(
            (num_gdn, self.max_rows, gdn_conv_dim), dtype=bf16, device=device)
        self.gdn_a = torch.empty(
            (num_gdn, self.max_rows, gdn_v_heads), dtype=bf16, device=device)
        self.gdn_beta = torch.empty(
            (num_gdn, self.max_rows, gdn_v_heads), dtype=bf16, device=device)
        self.qsa_keys = torch.empty(
            (num_qsa, self.max_rows, qsa_kv_heads, qsa_head_dim),
            dtype=bf16, device=device)
        self.ple_normed = torch.empty(
            (num_ple, self.max_rows, ple_dim), dtype=bf16, device=device)
        self.positions = torch.empty(
            self.max_rows, dtype=torch.int64, device=device)
        self.ple_input_ids = torch.empty(
            self.max_rows, dtype=torch.int64, device=device)

    def capture_gdn(self, slot: int, mixed: torch.Tensor, a: torch.Tensor,
                    beta: torch.Tensor) -> None:
        T = mixed.shape[0]
        assert T <= self.max_rows, (T, self.max_rows)
        self.gdn_mixed[slot, :T].copy_(mixed)
        self.gdn_a[slot, :T].copy_(a)
        self.gdn_beta[slot, :T].copy_(beta)

    def capture_qsa(self, slot: int, raw_keys: torch.Tensor,
                    positions: torch.Tensor) -> None:
        T = raw_keys.shape[0]
        assert T <= self.max_rows, (T, self.max_rows)
        self.qsa_keys[slot, :T].copy_(raw_keys)
        if slot == 0:
            self.positions[:T].copy_(positions)

    def capture_ple(self, slot: int, normed: torch.Tensor,
                    input_ids: torch.Tensor) -> None:
        T = normed.shape[0]
        assert T <= self.max_rows, (T, self.max_rows)
        self.ple_normed[slot, :T].copy_(normed)
        if slot == 0:
            self.ple_input_ids[:T].copy_(input_ids)


class Qwen4MoeMTP(nn.Module):
    """Qwen4 的 MTP 草稿头。

    输入 = target(或上一步草稿)的 **最终 mixer 之前**的 multi-stream hidden
    (``hc_count * hidden_size`` 维)+ 右移一位的 token embedding:
    ``hidden = fc_hidden(norm_h(hidden_multi))`` 逐条流投影,
    ``emb = fc_embedding(norm_e(embed(next_token)))`` 作为单位权重残差加到每条流,
    过一层 full-attention decoder layer(与主干同构),输出仍是 multi-stream hidden;
    采样 logits 时再用 ``hyper_connection_mixer`` 收拢回 ``hidden_size``。
    """

    def __init__(self, config, quant_config=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        eps = config.rms_norm_eps
        self.pre_fc_norm_embedding = Qwen4MoeTextRMSNorm(
            self.hidden_size, eps=eps)
        self.pre_fc_norm_hidden = Qwen4MoeTextRMSNorm(
            self.hidden_size * self.hc_count, eps=eps)
        self.fc_embedding = ReplicatedLinear(
            self.hidden_size, self.hidden_size, bias=False,
            quant_config=quant_config, prefix="mtp.fc_embedding")
        self.fc_hidden = ReplicatedLinear(
            self.hidden_size, self.hidden_size, bias=False,
            quant_config=quant_config, prefix="mtp.fc_hidden")
        self.layers = nn.ModuleList([
            Qwen4MoeTextDecoderLayer(
                config, layer_idx, quant_config, f"mtp.layers.{layer_idx}")
            for layer_idx in range(config.num_hidden_layers)])
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(
            config, use_combine=False, quant_config=quant_config,
            prefix="mtp.hyper_connection_mixer")

    def forward(self, inputs_embeds: torch.Tensor,
                hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None,
                layer_idx: int = 0) -> torch.Tensor:
        T = hidden_states.shape[0]
        emb = self.pre_fc_norm_embedding(inputs_embeds)
        hid = self.pre_fc_norm_hidden(hidden_states)
        emb_proj = self.fc_embedding(emb)                         # [T, H]
        hid_proj = self.fc_hidden(
            hid.reshape(T, self.hc_count, self.hidden_size)).reshape(
                T, self.hc_count * self.hidden_size)
        # embedding 分支以单位权重加到每条 hyper-connection 流上
        hidden = hid_proj + emb_proj.unsqueeze(1).expand(
            -1, self.hc_count, self.hidden_size).reshape(T, -1)
        layer = self.layers[layer_idx % len(self.layers)]
        return layer(hidden, position_ids=position_ids, ple_input_ids=None)

    def collapse(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.hyper_connection_mixer(hidden_states)


class Qwen4MoeModel(Qwen3_5MoeModel):
    """视觉塔 + Qwen4 语言模型;多模态/MRoPE 逻辑沿用 Qwen3.5。"""

    def __init__(self, config, quant_config=None, prefix: str = "model"):
        nn.Module.__init__(self)
        self.config = config
        language_model_only = bool(getattr(config, "language_model_only", False))
        self.visual = (
            None if language_model_only else Qwen3_5VisionModel(config.vision_config))
        self.language_model = Qwen4MoeTextModel(
            config.text_config, quant_config, f"{prefix}.language_model")
        self.rope_deltas = None

    def forward(self, input_ids=None, **kwargs):
        # 基类 forward 先做 embedding 再把 inputs_embeds 传下去,PLE 会丢掉原始 id,
        # 这里把它寄存到语言模型上(基类逻辑一行都不用改)。
        self.language_model.pending_input_ids = input_ids
        return super().forward(input_ids=input_ids, **kwargs)


class Qwen4MoeForCausalLM(Qwen3_5MoeForCausalLM):
    """对外入口:只多两条 loader —— 逐专家 3D 堆叠、以及 PLE n-gram 大表的分片。"""

    # 主 attention 走分页 KV + FlashInfer QSA,线性注意力复用已有的 state 池。
    requires_kv_cache = True
    # prefill 需要 block table 来寻址压缩缓存(即使没有 prefix cache 命中)。
    needs_prefill_block_table = True
    # PLE 的 19 GiB 码表留在 CPU,查表放到 CUDA graph 外(见 prepare_ple_step),
    # 图里只读静态的 ple_embed buffer,所以 decode 可以图捕获。
    supports_cuda_graph = True

    _EXPERT_KEY = re.compile(
        r"^(?P<base>.*\.mlp\.experts)\.(?P<expert>\d+)\."
        r"(?P<proj>gate_proj|up_proj|down_proj)\."
        r"(?P<kind>weight|weight_scale_inv)$")

    _NGRAM_KEY = re.compile(
        r"^(?P<base>.*\.ple_embedding\.ngram_embedding)\.shard_(?P<index>\d+)\.weight$")

    def __init__(self, config):
        nn.Module.__init__(self)
        self.language_model_only = bool(getattr(config, "language_model_only", False))
        self.config = config
        text_config = config.text_config
        self._text_hidden_size = int(text_config.hidden_size)
        self._hc_count = int(text_config.hc_count)
        self._multi_hidden_size = self._text_hidden_size * self._hc_count
        self.return_multi_stream = (
            getattr(text_config, "speculative_method", "none") == "mtp")
        quant_config = getattr(config, "quant_config", None)
        self.model = Qwen4MoeModel(config, quant_config)
        self.lm_head = ParallelLMHead(
            text_config.vocab_size, self._text_hidden_size)
        if text_config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.language_model.embed_tokens.weight.data
        self._ple_layers = [
            module for module in self.model.modules()
            if isinstance(module, Qwen4MoeTextPLELayer)]
        self.mtp = None
        self.mtp_depth = 0
        self.supports_mtp = True
        self.spec_hidden_size = self._text_hidden_size
        self.capture_repair_graphs = True
        self._gdn_layers: list[nn.Module] = []
        self._qsa_states: list[nn.Module] = []
        if self.return_multi_stream:
            self._build_mtp(config)
            if self.mtp is not None:
                # 启用 MTP 时不再忽略 checkpoint 的 mtp.* 权重
                self.ignore_weight_prefixes = ()
                self.spec_hidden_size = self._multi_hidden_size
                self._collect_spec_capture_modules()

    def _build_mtp(self, config):
        text_config = config.text_config
        quant_config = getattr(config, "quant_config", None)
        mtp_meta = getattr(text_config, "mtp", None) or {}
        layer_types = mtp_meta.get("layer_types") or ["full_attention"]
        layer_types = [normalize_layer_type(t) for t in layer_types]
        num_layers = int(
            mtp_meta.get("num_hidden_layers")
            or getattr(text_config, "mtp_num_hidden_layers", 1) or 1)
        if len(layer_types) < num_layers:
            layer_types = (layer_types * num_layers)[:num_layers]
        layer_types = layer_types[:num_layers]
        mtp_config = copy(text_config)
        mtp_config.layer_types = layer_types
        mtp_config.num_hidden_layers = len(layer_types)
        mtp_config.ple_layer_ids = []
        mtp_config.speculative_method = "none"
        mtp_config.expert_offload = False
        self.mtp = Qwen4MoeMTP(mtp_config, quant_config)
        depth = getattr(text_config, "mtp_depth", None)
        self.mtp_depth = int(depth) if depth else int(len(layer_types))

    def _collect_spec_capture_modules(self):
        from kavor.kernels.attention.qsa import QSAIndexerState
        self._gdn_layers = [
            layer.linear_attn for layer in self.model.language_model.layers
            if hasattr(layer, "linear_attn")]
        for i, layer in enumerate(self._gdn_layers):
            layer._capture_slot = i
        for i, layer in enumerate(self._ple_layers):
            layer._capture_slot = i
        self._qsa_states = [
            m for m in self.model.modules() if isinstance(m, QSAIndexerState)]
        for i, state in enumerate(self._qsa_states):
            state._capture_slot = i
        self._mtp_qsa_states = [
            m for m in self.mtp.modules() if isinstance(m, QSAIndexerState)]

    # ---------------- decode 的 graph 前处理 ----------------

    def setup_graph_ple(self, max_bs: int) -> None:
        """给每条 PLE 层分配每步 embedding 的静态 buffer(必须在建池/捕获前调用)。"""
        for layer in self._ple_layers:
            layer.bind_graph_embed(torch.zeros(
                max_bs, layer.ple_embedding.embedding_dim,
                dtype=torch.bfloat16, device="cuda"))

    def prepare_ple_step(self, input_ids_host: list[int], bs: int) -> None:
        """CUDA graph 外的前处理:把本步的 PLE embedding 算好放进静态 buffer。"""
        for layer in self._ple_layers:
            layer.prepare_step(input_ids_host, bs)

    def prepare_ple_verify(self, input_ids_rows_host: list[int], bs: int,
                           seq_width: int, linear_slot_ids: torch.Tensor) -> None:
        """验证步的 graph 外前处理:按 ``bs * seq_width`` 行 token 查 PLE 码表。"""
        for layer in self._ple_layers:
            layer.prepare_step_verify(
                input_ids_rows_host, bs, seq_width, linear_slot_ids)

    def finalize_weight_loading(self) -> None:
        """权重加载完后绑定 PLE 码表的 disk offload 分片(常驻模式为空操作)。"""
        for layer in self._ple_layers:
            layer.ple_embedding.ngram_embedding.bind_disk_shards()

    # ---------------- 多流隐藏状态 / logits ----------------

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] == self._multi_hidden_size:
            hidden_states = self.model.language_model.hyper_connection_mixer(
                hidden_states)
        return self.lm_head(hidden_states)

    # ---------------- MTP hooks ----------------

    def _mtp_position_ids(self, num_tokens: int, device) -> torch.Tensor:
        context = get_context()
        if context.is_prefill:
            if context.prefill_token_pos is not None:
                return context.prefill_token_pos.to(device=device, dtype=torch.int64)
            cu_q = context.cu_seqlens_q
            cu_k = context.cu_seqlens_k
            lengths = (cu_q[1:] - cu_q[:-1]).to(torch.int64)
            starts = (cu_k[1:] - cu_k[:-1]).to(torch.int64) - lengths
            row_starts = cu_q[:-1].to(torch.int64)
            return (torch.repeat_interleave(starts, lengths)
                    + torch.arange(num_tokens, device=device)
                    - torch.repeat_interleave(row_starts, lengths))
        if context.context_lens is not None:
            return (context.context_lens - 1).to(torch.int64)
        return torch.arange(num_tokens, device=device, dtype=torch.int64)

    def mtp_forward(self, hidden_states: torch.Tensor,
                    input_ids: torch.Tensor,
                    layer_idx: int = 0) -> torch.Tensor:
        """一轮 MTP 草稿:multi-stream hidden + 右移 token → multi-stream hidden。"""
        position_ids = self._mtp_position_ids(
            hidden_states.shape[0], hidden_states.device)
        inputs_embeds = self.model.language_model.embed_tokens(input_ids)
        return self.mtp(inputs_embeds, hidden_states, position_ids, layer_idx)

    def mtp_compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """草稿头 logits:先用 MTP 自己的最终 mixer 收拢 multi-stream,再走共享 LM head。"""
        return self.lm_head(self.mtp.collapse(hidden_states))

    def mtp_snapshot_state(self, linear_slot_ids):
        """草稿递归开始时快照 MTP indexer 的 raw ring(只含当前 batch 槽位)。

        递归草稿步会以推测位置写环;若草稿被拒绝,这些位置取模后可能覆盖接受上下文
        的旧环槽位。propose 结束前用 :meth:`mtp_restore_state` 恢复,让下一次
        refresh 从"只含接受前缀"的状态继续。
        """
        if linear_slot_ids is None or not getattr(self, "_mtp_qsa_states", None):
            return None
        backups = []
        for state in self._mtp_qsa_states:
            slots = linear_slot_ids[:, state.state_group]
            backups.append((state, slots.clone(), state.raw_ring[slots].clone()))
        return backups

    def mtp_restore_state(self, backups) -> None:
        if not backups:
            return
        for state, slots, ring in backups:
            state.raw_ring[slots] = ring

    # ---------------- verify 捕获 / 状态修复 ----------------

    def setup_spec_capture(self, max_bs: int, max_spec_tokens: int):
        if self.mtp is None:
            return None
        max_rows = max(1, int(max_bs)) * (int(max_spec_tokens) + 1)
        gdn = self._gdn_layers[0] if self._gdn_layers else None
        state0 = self._qsa_states[0] if self._qsa_states else None
        ple0 = self._ple_layers[0] if self._ple_layers else None
        return Qwen4CaptureStore(
            len(self._gdn_layers),
            gdn.conv_dim if gdn is not None else 0,
            gdn.num_v_heads if gdn is not None else 0,
            len(self._qsa_states),
            state0.index_kv_heads if state0 is not None else 0,
            state0.index_head_dim if state0 is not None else 0,
            len(self._ple_layers),
            ple0.hidden_size * ple0.hc_count if ple0 is not None else 0,
            max_rows, torch.device("cuda"))

    def repair_linear_state_verify(self, capture_store, accept_counts,
                                   linear_slot_ids, sequence_width: int) -> None:
        """用接受前缀回放 GDN / PLE / QSA indexer 的状态池。

        全程只用固定形状张量与 GPU 上的 ``accept_counts``(不读回 host),因此既能
        eager 调用,也能整体捕获进修复 CUDA graph。padding 序列的 count 为 0,
        对应分支全部跳过。
        """
        if capture_store is None:
            return
        W = int(sequence_width)
        bs = int(accept_counts.shape[0])
        if bs == 0 or linear_slot_ids is None:
            return
        R = bs * W
        counts_t = accept_counts.contiguous()

        # ---- GDN: recurrent + conv 状态回放(先读旧 conv 状态,再写回 conv 池)----
        if self._gdn_layers:
            from kavor.kernels.attention.gated_delta_rule import gdn_state_repair
            from kavor.kernels.attention.causal_conv1d import conv_state_repair
            for li, layer in enumerate(self._gdn_layers):
                slots = linear_slot_ids[:, layer.state_group].contiguous()
                mixed = capture_store.gdn_mixed[li, :R]
                gdn_state_repair(
                    mixed,
                    capture_store.gdn_a[li, :R],
                    capture_store.gdn_beta[li, :R],
                    layer.conv1d.weight.view(
                        layer.conv_dim, layer.conv_kernel_size),
                    layer.A_log, layer.dt_bias,
                    layer.conv_pool, layer.recurrent_pool, slots, counts_t,
                    key_dim=layer.key_dim,
                    num_k_heads=layer.num_k_heads,
                    num_v_heads=layer.num_v_heads,
                    head_k_dim=layer.head_k_dim,
                    head_v_dim=layer.head_v_dim,
                    conv_kernel_size=layer.conv_kernel_size,
                    sequence_width=W)
                conv_state_repair(
                    mixed, layer.conv_pool, slots, counts_t,
                    kernel_size=layer.conv_kernel_size, sequence_width=W)

        # ---- PLE: conv 状态 + token ring ----
        for slot_i, layer in enumerate(self._ple_layers):
            slots = linear_slot_ids[:, layer.state_group].contiguous()
            state = layer.conv_pool[slots]
            normed = capture_store.ple_normed[slot_i, :R].view(bs, W, -1)
            for t in range(W):
                active = counts_t > t
                window = torch.cat(
                    (state[:, :, 1:], normed[:, t].unsqueeze(-1)), dim=-1)
                state = torch.where(active[:, None, None], window, state)
            layer.conv_pool[slots] = state
            ring = layer.recurrent_pool[slots]
            tokens = capture_store.ple_input_ids[:R].view(bs, W)
            for t in range(W):
                active = counts_t > t
                new_ring = torch.cat(
                    (ring[:, 1:], tokens[:, t:t + 1].to(ring.dtype)), dim=1)
                ring = torch.where(active[:, None], new_ring, ring)
            layer.recurrent_pool[slots] = ring

        # ---- QSA indexer: raw key 环 ----
        if self._qsa_states:
            positions = capture_store.positions[:R]
            for slot_i, state in enumerate(self._qsa_states):
                slots = linear_slot_ids[:, state.state_group].contiguous()
                state.repair_raw_ring(
                    capture_store.qsa_keys[slot_i, :R], positions, slots,
                    counts_t, W)

    def resolve_stacked_weight(self, weight_name: str, loaded_weight: torch.Tensor):
        match = self._EXPERT_KEY.match(weight_name)
        if match is not None:
            base = match.group("base")
            experts = self.get_submodule(base)
            suffix = experts.load_expert_tensor(
                match.group("proj"), match.group("kind"),
                match.group("expert"), loaded_weight)
            return f"{base}.{suffix}"

        match = self._NGRAM_KEY.match(weight_name)
        if match is not None:
            base = match.group("base")
            table = self.get_submodule(base)
            table.load_shard(int(match.group("index")), loaded_weight)
            return f"{base}.weight"
        return None
