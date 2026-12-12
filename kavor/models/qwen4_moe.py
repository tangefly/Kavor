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
import re

import torch
import torch.distributed as dist
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func
from torch import nn

from kavor.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from kavor.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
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
        # 这个属性,视觉塔自己也会按它决定走 flash 还是逐段 eager;这里固定 eager。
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
        output = self._norm(x.float())
        # (x * w).to(float16) 而不是 x.to(float16) * w,和 Qwen 的参考实现一致
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Qwen4MoeTextRMSNormGated(nn.Module):
    """GDN 的输出门控 norm:``norm(x) * act(gate)``。

    Qwen4 的 ``output_gate_type`` 是 sigmoid(Qwen3.5 是 silu),所以不能直接用
    ``kernels/layernorm.RMSNormGated`` 那个 silu 融合 kernel。
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.activation = activation

    def act(self, gate: torch.Tensor) -> torch.Tensor:
        if self.activation == "sigmoid":
            return torch.sigmoid(gate)
        if self.activation == "silu":
            return F.silu(gate)
        raise ValueError(f"未知的 output_gate_type={self.activation!r}")

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        h = hidden_states.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        h = self.weight * h.to(input_dtype)
        return (h * self.act(gate.float())).to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}, act={self.activation}"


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


class NgramEmbeddingTable(nn.Module):
    """PLE 的 n-gram 码表:FP8(e4m3)+ per-tensor 标量 scale,按 rank 切行,常驻 CPU。

    checkpoint 把整张 ~160M x 128 的表按行切成 ``shard_{i}.weight``,外加一个标量
    ``weight_scale``(不在 128x128 block 量化里,所以不能走 Fp8BlockLinearMethod)。
    这里每 rank 只留自己那段行,查表后乘 scale 反量化;跨 rank 的行靠 all_reduce 补。

    整表 19.07 GiB,TP2 下每 rank 也要 9.54 GiB,显存放不下,所以**权重留在 CPU**
    (:attr:`device`),只有查表结果搬回 GPU。用例:prefill 16k token 约 32 MB H2D。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int,
                 device: str | torch.device = "cpu"):
        super().__init__()
        self.tp_size = dist.get_world_size()
        self.tp_rank = dist.get_rank()
        assert num_embeddings % self.tp_size == 0, (
            f"n-gram 码表行数({num_embeddings})不能被 tensor_parallel_size={self.tp_size} 整除")
        self.num_embeddings = num_embeddings
        self.rows_per_rank = num_embeddings // self.tp_size
        self.vocab_start_index = self.rows_per_rank * self.tp_rank
        self.vocab_end_index = self.vocab_start_index + self.rows_per_rank
        # ModelRunner 里 set_default_device("cuda"),CPU 常驻必须显式指定
        self.weight = nn.Parameter(
            torch.empty(self.rows_per_rank, embedding_dim, dtype=torch.float8_e4m3fn,
                        device=device),
            requires_grad=False)
        self.weight_scale = nn.Parameter(
            torch.ones(1, dtype=torch.bfloat16, device=device), requires_grad=False)

    def load_shard(self, shard_index: int, loaded_weight: torch.Tensor) -> int:
        """把 ``shard_{index}`` 落到自己负责的行区间,返回实际写入的行数。"""
        shard_start = shard_index * loaded_weight.shape[0]
        shard_end = shard_start + loaded_weight.shape[0]
        lo, hi = max(shard_start, self.vocab_start_index), min(shard_end, self.vocab_end_index)
        if lo >= hi:
            return 0
        self.weight.data[lo - self.vocab_start_index : hi - self.vocab_start_index].copy_(
            loaded_weight[lo - shard_start : hi - shard_start])
        return hi - lo

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids`` 在 GPU 上;(T, heads) → (T, heads, dim) bf16,已反量化回 GPU。"""
        # 掩码/查表/反量化都在 CPU 做完再搬一次,避免半张表来回搬
        device = ids.device
        ids = ids.to("cpu")
        mask = None
        if self.tp_size > 1:
            mask = (ids >= self.vocab_start_index) & (ids < self.vocab_end_index)
            ids = mask * (ids - self.vocab_start_index)
        out = F.embedding(ids, self.weight).to(torch.bfloat16) * self.weight_scale
        out = out.to(device, non_blocking=True)
        if mask is not None:
            mask = mask.to(device)
            out = mask.unsqueeze(-1) * out
            dist.all_reduce(out)
        return out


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
        self.ngram_embedding = NgramEmbeddingTable(padded_vocab_size, head_dim_per_ngram)

        # checkpoint 里就是这几张表(不在参数里的 buffer 加载不到,统一注册成只读参数)
        self.layer_multipliers = nn.Parameter(
            build_layer_multipliers(self.unigram_vocab_size, self.ngram_size,
                                    self.ple_layer_index, self.seed),
            requires_grad=False)
        self.ngram_heads_vocab_sizes = nn.Parameter(
            torch.tensor(head_vocab_sizes, dtype=torch.long), requires_grad=False)
        self.ngram_heads_offsets = nn.Parameter(
            torch.tensor(head_offsets, dtype=torch.long), requires_grad=False)

    def forward(self, token_history: torch.Tensor) -> torch.Tensor:
        """``token_history``: ``(T, ngram_size)``,第 s 列是往前第 s 个 token。

        返回 ``(T, ple_embed_dim)``。
        """
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = token_history[:, 0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids, token_history[:, position] * self.layer_multipliers[position])
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)
        return self.ngram_embedding(ngram_ids).flatten(-2)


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

    # ---------------- 前向 ----------------

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        slot_ids = self._state_slot_ids()
        embeddings = self.ple_embedding(self.token_history(input_ids, slot_ids))

        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)

        normed = self.norm_conv(gated_value)
        return gated_value + self.short_conv(normed, slot_ids)


# ---------------------------------------------------------------------------
# QSA indexer + attention
# ---------------------------------------------------------------------------

def select_topk_indices(scores: torch.Tensor, budget: int, deterministic: bool = False) -> torch.Tensor:
    """Select the highest-scoring entries, returning -1 for masked selections."""
    k = min(budget, scores.shape[-1])
    if deterministic:
        top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
        top_scores, indices = top_scores[..., :k], indices[..., :k]
    else:
        top_scores, indices = scores.topk(k, dim=-1)

    return indices.masked_fill(top_scores == float("-inf"), -1)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
    """对 q(以及可选的 k)做 partial RoPE:只转前 ``cos.shape[-1]`` 列。"""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rotated = torch.cat([(q_rope * cos) + (rotate_half(q_rope) * sin), q_nope], dim=-1)

    if k is None:
        return q_rotated
    k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
    k_rotated = torch.cat([(k_rope * cos) + (rotate_half(k_rope) * sin), k_nope], dim=-1)
    return q_rotated, k_rotated


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, kv_heads, T, D) -> (B, kv_heads * n_rep, T, D)"""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
):
    """eager attention:``(B, H, T, D)`` 进、``(B, T, H, D)`` 出(和 HF 一致)。

    只在 QSA 的稀疏路径上用(序列超过 ``indexer_budget`` 时),所以没有分页 KV,
    mask 就是一张 ``(T, K)`` 的加性矩阵。
    """
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def build_qsa_mask(block_ids: torch.Tensor, seq_len: int, compress_ratio: int) -> torch.Tensor:
    """把 indexer 选出的块号拼成 ``(seq_len, seq_len)`` 的 bool 可见矩阵。

    和 HF 的 ``select_compression_indices(include_tail=True)`` 同语义:每个 query 能看

    * 选中的**完整块**里的 token;
    * 自己所在那个**未满块**里、位置不晚于自己的 token(尾巴,不受 budget 限制)。

    这里额外再与一次 causal,选块逻辑错时也不会看到未来。
    """
    device = block_ids.device
    positions = torch.arange(seq_len, device=device)
    token_block = positions // compress_ratio
    num_blocks = seq_len // compress_ratio
    # 第二维按**块号**索引(不是 budget):没选满的 -1 和落在未满块里的 token 都丢到
    # 最后一列"垃圾桶",这样既不会越界,也不会被误判成可见。
    keep = torch.zeros(seq_len, num_blocks + 1, dtype=torch.bool, device=device)
    keep[positions[:, None],
         torch.where(block_ids >= 0, block_ids, num_blocks)] = True
    visible = keep[:, token_block.clamp_max(num_blocks)]
    visible &= (token_block < num_blocks)[None, :]
    block_start = token_block * compress_ratio
    visible |= ((positions[None, :] >= block_start[:, None])
                & (positions[None, :] <= positions[:, None]))
    return visible & (positions[None, :] <= positions[:, None])


class Qwen4MoeTextQSAIndexer(nn.Module):
    """QSA indexer:把 KV 压成块后,给 full attention 挑出真正要计算的 token 块。

    分数只用于排序(不进输出),所以这个小模块全程按输入的 dtype 算就够。
    流程:``index_qk_proj`` 出一份 q(4 个 index head)和一份 k(1 个 head)→ q 走
    q_layernorm + partial MRoPE → k 不做 token 级 rope,而是先按
    ``indexer_compress_ratio``(=4)压块取均值、再在**块起点**位置做 partial MRoPE
    → q·k 打分、relu、按 head 求和 → 每层取 ``indexer_budget``(=2048)个 token
    对应的块。

    注意:压缩键的跨步携带(上一轮未满一块的尾巴、块起点的 cos/sin)还没接进
    Kavor 的页池,现在只按当前这批 token 自己算——够单轮 prefill 用,decode 需要
    等状态池和稀疏 kernel。
    """

    def __init__(self, config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads            # 4
        self.index_kv_heads = config.indexer_kv_heads          # 1
        self.index_head_dim = config.indexer_head_dim          # 128
        self.token_budget = config.indexer_budget              # 2048
        self.compress_ratio = config.indexer_compress_ratio    # 4
        self.block_budget = self.token_budget // self.compress_ratio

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

    def rope(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """(T, H, D) 上只转前 ``rotary_dim`` 列。

        Kavor 主干没有现成的 cos/sin(走 ``apply_mrope_partial`` 那个 Triton kernel,
        只持有 inv_freq/freq_row),所以这里按 mrope 位置算出 cos/sin,旋转本身交给
        现成的 :func:`apply_rotary_pos_emb`(它按 cos 的宽度自动做 partial)。
        """
        inv_freq = self.rotary_emb.inv_freq
        if positions.dim() == 1:      # 纯文本:三条 mrope 流相同
            angles = positions.float().unsqueeze(-1) * inv_freq
        else:                          # (3, T):每个频率维取自己的位置流
            angles = positions[self.rotary_emb.freq_row].transpose(0, 1).float() * inv_freq
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)

        return apply_rotary_pos_emb(x, cos=cos, sin=sin, unsqueeze_dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """返回选中块的块号 ``(T, block_budget)``,没选满的位置填 -1。

        Kavor 侧没有 batch 维:``hidden_states`` 是 ``(T, hidden)`` 的打包 token。
        """
        seq_len = hidden_states.shape[0]
        head_dim = self.index_head_dim

        qk = self.index_qk_proj(hidden_states)
        q, k = qk.split(
            [self.index_n_heads * head_dim, self.index_kv_heads * head_dim], dim=-1)
        q = self.q_layernorm(q.view(seq_len, self.index_n_heads, head_dim))
        # token 级 k 不做 rope:rope 是在压缩后的块起点上做的(见下)
        keys = k.view(seq_len, self.index_kv_heads, head_dim)

        # 1) 按 compress_ratio 压块:块内均值;不足一块的尾巴丢掉(和 HF 一致)
        num_blocks = seq_len // self.compress_ratio
        if num_blocks == 0:
            return hidden_states.new_zeros(seq_len, 0, dtype=torch.long)
        keys = keys[: num_blocks * self.compress_ratio].view(
            num_blocks, self.compress_ratio, head_dim).mean(dim=1)
        keys = self.k_layernorm(keys.view(num_blocks, self.index_kv_heads, head_dim))

        # 2) 块起点位置的 partial mrope(跨步时这些位置要跟着压缩键一起缓存)
        if position_ids is not None:
            group_positions = position_ids[..., : num_blocks * self.compress_ratio : self.compress_ratio]
            keys = self.rope(group_positions, keys)
            q = self.rope(position_ids, q)

        # 3) 打分:每个 query 对每个块
        #    scores 是 (q, head, block),对 **head** 维求和(dim=-2)按 head 累加分数;
        #    HF 里是 (b, q, h, k) 上的 sum(dim=-2),同一个维度。
        scores = torch.einsum("qhd,bd->qhb", q.float(), keys.float().squeeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(head_dim)

        # 4) causal:第 i 个 query 只能看自己所在块之前的完整块
        complete_blocks = (torch.arange(seq_len, device=scores.device) + 1) // self.compress_ratio
        block_ids = torch.arange(num_blocks, device=scores.device)
        scores = scores.masked_fill(block_ids[None, :] >= complete_blocks[:, None], float("-inf"))

        return select_topk_indices(scores, self.block_budget)


class Qwen4MoeTextAttention(nn.Module):
    """Qwen4 的 full attention:gated qkv + partial MRoPE + QSA indexer。

    q_proj 仍然把 q 和门控拼成一份宽权重(``q_gate=True``),q_norm/k_norm、partial
    MRoPE 和 sigmoid 输出门与 Qwen3.5 相同;但这一层**不能**套 ``Qwen3_5Attention``:
    QSA 选块之后要按 query 各自的可见集合算注意力,而 Kavor 的 ``Attention``
    (flash-attn varlen / kvcache)只支持 causal。所以这里自己持有投影,按序列处理:

    * 序列长度 ≤ ``indexer_budget``(=2048):完整块数不超过 budget,QSA 选块等价于
      causal,直接走 flash-attn 的 packed varlen(快、省显存);
    * 超过 budget:逐序列跑 indexer 选块 → :func:`build_qsa_mask` 拼 mask →
      :func:`eager_attention_forward`(和 HF eager 路径同语义,只是慢)。

    这条路径**不需要 KV cache**(每步都要看整段序列),所以引擎侧对应的执行模式是
    "无 KV cache 的全量重算",见 :attr:`Qwen4MoeForCausalLM.requires_kv_cache`。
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        qkv = self.qkv_proj(hidden_states)
        query_gate, key_states, value_states = qkv.split(
            [2 * self.q_size, self.kv_size, self.kv_size], dim=-1)
        query_states, gate = query_gate.view(
            *input_shape, -1, self.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape))
        key_states = self.k_norm(key_states.view(hidden_shape))
        value_states = value_states.view(hidden_shape)

        # 原地 partial mrope:kernel 只旋转前 rotary_dim 列,无需切片/拼接
        self.rotary_emb(position_ids, query_states, key_states)

        attn_output = self.attend(
            query_states, key_states, value_states, hidden_states, position_ids)
        attn_output = attn_output.reshape(*input_shape, -1)
        attn_output = attn_output * torch.sigmoid(gate)

        return self.o_proj(attn_output)

    def attend(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """逐序列算 attention,返回 ``(T, num_heads * head_dim)``。"""
        context = get_context()
        assert context.is_prefill, (
            "Qwen4 的 full attention 需要看到整段可见序列(QSA 选块),只能在无 KV cache "
            "的全量重算模式下跑;decode 会成为问题说明引擎没有按 requires_kv_cache=False 走")
        bounds = list(zip(context.cu_seqlens_q[:-1].tolist(),
                          context.cu_seqlens_q[1:].tolist()))
        max_len = max(end - start for start, end in bounds)

        if max_len <= self.indexer.token_budget:
            # 选块不可能丢东西(完整块数 ≤ budget),等价于 packed causal
            out = flash_attn_varlen_func(
                query_states, key_states, value_states,
                cu_seqlens_q=context.cu_seqlens_q,
                cu_seqlens_k=context.cu_seqlens_k,
                max_seqlen_q=context.max_seqlen_q,
                max_seqlen_k=context.max_seqlen_k,
                softmax_scale=self.scaling,
                causal=True,
            )
            return out.reshape(out.shape[0], -1) if out.dim() == 3 else out

        outputs = []
        min_dtype = torch.finfo(query_states.dtype).min
        for start, end in bounds:
            seq_len = end - start
            seq_positions = None if position_ids is None else position_ids[..., start:end]
            block_ids = self.indexer(hidden_states[start:end], seq_positions)
            if block_ids.shape[-1] == 0:
                mask = torch.ones(seq_len, seq_len, dtype=torch.bool,
                                  device=query_states.device).tril()
            else:
                mask = build_qsa_mask(block_ids, seq_len, self.indexer.compress_ratio)
            additive = torch.where(
                mask[None, None], torch.zeros((), dtype=query_states.dtype,
                                              device=query_states.device),
                torch.full((), min_dtype, dtype=query_states.dtype,
                           device=query_states.device))
            out, _ = eager_attention_forward(
                self,
                query_states[start:end].transpose(0, 1).unsqueeze(0),
                key_states[start:end].transpose(0, 1).unsqueeze(0),
                value_states[start:end].transpose(0, 1).unsqueeze(0),
                additive,
                scaling=self.scaling,
            )
            outputs.append(out.reshape(seq_len, -1))       # (1, T, H, D) -> (T, H*D)
        return torch.cat(outputs, dim=0)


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

    def forward(self, hyper_input: torch.Tensor):
        hyper_normed = self.hc_norm(hyper_input)
        mix_weight = F.silu(self.input_mix_weight_down(hyper_normed) / self.hc_count)
        mix_weight = torch.sigmoid(self.input_mix_weight_up(mix_weight)).unflatten(
            -1, (self.hc_count, self.hidden_size))
        streams = hyper_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (mix_weight * streams).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed_input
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
        ple_input_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids)

        # Token Mixer
        mixed, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.block_type == "linear_attention":
            block_out = self.linear_attn(mixed)
        else:
            block_out = self.self_attn(mixed, position_ids=position_ids)
        injection = block_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)

        # Fully Connected(MoE)
        mixed, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        block_out = self.mlp(mixed)
        injection = block_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        return hyper_input + injection.flatten(-2)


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
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                position_ids=position_ids,
                ple_input_ids=input_ids,
            )

        return self.hyper_connection_mixer(hidden_states)


class Qwen4MoeModel(Qwen3_5MoeModel):
    """视觉塔 + Qwen4 语言模型;多模态/MRoPE 逻辑沿用 Qwen3.5。"""

    def __init__(self, config, quant_config=None, prefix: str = "model"):
        nn.Module.__init__(self)
        self.config = config
        self.visual = Qwen3_5VisionModel(config.vision_config)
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

    # QSA 的 full attention 要按每个 query 各自的可见集合算注意力,Kavor 的分页 KV
    # kernel(只支持 causal)表达不了,所以这个模型走"无 KV cache 的全量重算"模式:
    # 引擎据此不建页池、每步把整段序列喂进来(见 ModelRunner / Scheduler)。
    requires_kv_cache = False

    _EXPERT_KEY = re.compile(
        r"^(?P<base>.*\.mlp\.experts)\.(?P<expert>\d+)\."
        r"(?P<proj>gate_proj|up_proj|down_proj)\."
        r"(?P<kind>weight|weight_scale_inv)$")

    _NGRAM_KEY = re.compile(
        r"^(?P<base>.*\.ple_embedding\.ngram_embedding)\.shard_(?P<index>\d+)\.weight$")

    def __init__(self, config):
        nn.Module.__init__(self)
        self.model = Qwen4MoeModel(config, getattr(config, "quant_config", None))
        self.lm_head = ParallelLMHead(
            config.text_config.vocab_size, config.text_config.hidden_size)
        if config.text_config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.language_model.embed_tokens.weight.data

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
