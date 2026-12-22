import itertools
import os
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func
from torch import nn
from transformers import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
from transformers.activations import ACT2FN
from transformers.utils import torch_compilable_check
from transformers.utils.generic import maybe_autocast
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from kavor.kernels.activation import SiluAndMul
from kavor.kernels.capture_ops import capture_gdn, capture_gdn_supported
from kavor.kernels.decode_gemv import bf16_gemv_linear, bf16_gemv_supported
from kavor.kernels.device_configs import decode_gemm_config
from kavor.kernels.fp8.decode_gemm import decode_fp8_linear_tail
from kavor.kernels.attention.causal_conv1d import (
    causal_conv1d_update_inplace,
    varlen_causal_conv1d,
    varlen_causal_conv1d_qkv_l2norm,
    varlen_causal_conv1d_qkv_l2norm_pool,
    varlen_conv_state_update,
)
from kavor.kernels.attention.flash_attention_kvcache import Attention
from kavor.kernels.attention.gated_delta_rule import (
    fused_recurrent_gdn_decode,
    fused_recurrent_gdn_verify,
)
from kavor.kernels.layernorm import (
    RMSNorm,
    RMSNormGated,
    rmsnorm_gemma,
    rmsnorm_gemma_add,
)
from kavor.kernels.rotary_embedding import apply_mrope_partial
from kavor.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from kavor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from kavor.utils.context import get_context
from kavor.utils.mm_plan import plan_shards, visible_row_index

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule as recurrent_gated_delta_rule,
    )
    from fla.modules.norm.l2norm import l2norm_fwd as _fla_l2norm_fwd
    from fla.ops.gated_delta_rule.chunk import (
        chunk_gated_delta_rule_fwd as _fla_chunk_gdn_fwd,
    )
    from kavor.utils.fla_fast import install as _install_fla_fast
    _install_fla_fast()
    _HAS_FLA = True
except ImportError:
    from kavor.kernels.attention.gated_delta_rule import (
        torch_chunk_gated_delta_rule as chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule as recurrent_gated_delta_rule,
    )
    _HAS_FLA = False
    from kavor.utils.logger import logger
    logger.warning(
        "未安装 flash-linear-attention,线性注意力 prefill 回退到纯 torch 实现"
        "(慢 1.6x 左右):pip install 'flash-linear-attention[cuda]'")


class Qwen3_5VisionRotaryEmbedding(nn.Module):

    def __init__(self, config: Qwen3_5VisionConfig, device=None):
        super().__init__()
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_axial_rope_parameters
        if self.rope_type != "axial":
            raise ValueError(f"{self.__class__.__name__} supports only axial rope, but requested {self.rope_type}")
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(
        config: Qwen3_5VisionConfig, device=None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        spatial_dim = dim // 2

        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        return inv_freq.to(device), attention_factor

    @torch.no_grad()
    def forward(self, x, position_ids):
        # position_ids: (2, N) — row 0 = h coords, row 1 = w coords
        position_ids_expanded = position_ids[..., None].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = position_ids_expanded * self.inv_freq.float()
            cos = freqs.cos() * self.attention_scaling
            sin = freqs.sin() * self.attention_scaling

        cos = self.recomposition_frequencies(cos)
        sin = self.recomposition_frequencies(sin)
        return cos, sin

    def recomposition_frequencies(self, freq):
        """
        Recompose the frequencies into the final spatial layout used per each grid.
        """
        freq_h, freq_w = freq[:, 0], freq[:, 1]
        freq_hw = torch.cat([freq_h, freq_w], dim=-1)
        return torch.cat([freq_hw, freq_hw], dim=-1)


# norm + silu(gate) 单 Triton kernel(数值路径同原 eager 实现,见 layernorm.py)
Qwen3_5RMSNormGated = RMSNormGated


def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    **kwargs,
):
    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1

    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


class Qwen3_5GatedDeltaNet(nn.Module):

    def __init__(self, config: Qwen3_5Config, layer_idx: int,
                 quant_config=None, prefix: str = ""):
        super().__init__()
        tp_size = dist.get_world_size()
        self.tp_size = tp_size
        self.tp_rank = dist.get_rank()
        self.hidden_size = config.hidden_size
        self.total_num_v_heads = config.linear_num_value_heads
        self.total_num_k_heads = config.linear_num_key_heads
        assert self.total_num_k_heads % tp_size == 0 and self.total_num_v_heads % tp_size == 0, (
            f"线性注意力的头数(k={self.total_num_k_heads}, v={self.total_num_v_heads})"
            f"必须都能被 tensor_parallel_size={tp_size} 整除")
        assert self.total_num_v_heads % self.total_num_k_heads == 0, (
            f"v 头数({self.total_num_v_heads})必须是 k 头数({self.total_num_k_heads})的整数倍(GQA 展开)")
        self.num_v_heads = self.total_num_v_heads // tp_size
        self.num_k_heads = self.total_num_k_heads // tp_size
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.total_key_dim = self.head_k_dim * self.total_num_k_heads
        self.total_value_dim = self.head_v_dim * self.total_num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.conv1d.weight.weight_loader = self.conv_weight_loader

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.dt_bias.weight_loader = self.v_head_weight_loader

        # Lower bound kept away from 0 so log(A) never becomes -inf
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log.weight_loader = self.v_head_weight_loader

        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.out_proj = RowParallelLinear(
            self.total_value_dim, self.hidden_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.out_proj")

        self.layer_type = config.layer_types[layer_idx]

        self.in_proj_qkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.total_key_dim, self.total_key_dim, self.total_value_dim],
            bias=False,
            quant_config=quant_config, prefix=f"{prefix}.in_proj_qkv",
        )
        self.in_proj_qkv.weight.weight_loader = self.qkv_weight_loader
        if hasattr(self.in_proj_qkv, "weight_scale_inv"):
            self.in_proj_qkv.weight_scale_inv.weight_loader = self.qkv_scale_loader
        self.in_proj_z = ColumnParallelLinear(
            self.hidden_size, self.total_value_dim, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.in_proj_z")
        self.in_proj_b = ColumnParallelLinear(
            self.hidden_size, self.total_num_v_heads, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.in_proj_b")
        self.in_proj_a = ColumnParallelLinear(
            self.hidden_size, self.total_num_v_heads, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.in_proj_a")

        self.state_shapes = (
            (self.conv_dim, self.conv_kernel_size - 1),
            (self.num_v_heads, self.head_k_dim, self.head_v_dim),
        )
        self.state_dtypes = (self.conv1d.weight.dtype, torch.float32)
        self.state_group = 0
        self.register_buffer("conv_pool", torch.empty(0), persistent=False)
        self.register_buffer("recurrent_pool", torch.empty(0), persistent=False)

    def _qkv_segment_sizes(self) -> tuple[int, int, int]:
        return self.total_key_dim, self.total_key_dim, self.total_value_dim

    def qkv_weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        offset = 0
        for shard_id, size in enumerate(self._qkv_segment_sizes()):
            MergedColumnParallelLinear.weight_loader(
                self.in_proj_qkv, param, loaded_weight.narrow(0, offset, size), shard_id)
            offset += size

    def qkv_scale_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """in_proj_qkv 的合并 scale 三段切,镜像 qkv_weight_loader:
        2048/2048/6144 元素 == 16/16/48 个 block。"""
        block_n = self.in_proj_qkv.weight_block_size[0]
        offset = 0
        for shard_id, size in enumerate(self._qkv_segment_sizes()):
            MergedColumnParallelLinear.weight_loader(
                self.in_proj_qkv, param,
                loaded_weight.narrow(0, offset // block_n, size // block_n), shard_id)
            offset += size

    def conv_weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        pieces = []
        offset = 0
        for size in self._qkv_segment_sizes():
            local = size // self.tp_size
            pieces.append(loaded_weight.narrow(0, offset + self.tp_rank * local, local))
            offset += size
        param.data.copy_(torch.cat(pieces, dim=0))

    def v_head_weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        local = self.num_v_heads
        param.data.copy_(loaded_weight.narrow(0, self.tp_rank * local, local))

    def get_linear_slot_ids(self):
        ids = get_context().linear_slot_ids
        assert ids is not None, "..."
        return ids[:, self.state_group]

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        context = get_context()
        if context.is_prefill or context.verify_tokens:
            return self.prefill(hidden_states)
        return self.decode(hidden_states)

    def _beta_g(self, hidden_states: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.in_proj_a(hidden_states).view(-1, seq_len, self.num_v_heads)
        beta = self.in_proj_b(hidden_states).view(-1, seq_len, self.num_v_heads).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        return beta, g

    def _split_qkv(
        self, mixed_qkv: torch.Tensor, expand_gqa: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = mixed_qkv.shape
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
        if expand_gqa and self.num_v_heads // self.num_k_heads > 1:
            # 融合路径(decode kernel / FLA varlen chunk)自带 GVA 映射,不展开;
            # 只有纯 torch fallback 需要 q/k 头数与 v 对齐
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        return query, key, value

    def _finalize(
        self,
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
        batch_size: int,
        seq_len: int,
    ) -> torch.Tensor:
        """gated RMSNorm + out_proj: [B, T, num_v_heads, head_v_dim] -> [B, T, hidden].

        Keeps the 3D [tokens, heads, head_dim] shape so a strided slice of the
        fused qkv/z projection can be consumed without a contiguous copy.
        """
        core_attn_out = core_attn_out.reshape(
            batch_size * seq_len, self.num_v_heads, self.head_v_dim)
        z = z.reshape(batch_size * seq_len, self.num_v_heads, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    def prefill(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _HAS_FLA:
            return self._prefill_varlen(hidden_states)
        return self._prefill_loop(hidden_states)

    def _prefill_varlen(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """变长打包:整 batch 一次投影/卷积/chunk(cu_seqlens),替代逐序列 Python 循环。

        旧实现 N 条序列 = 24 层 × N 次独立小 GEMM + chunk 调用,CPU 串行喂不动 GPU
        (32K token prefill 只到 27% 利用率)。这里 qkv/z/a/b 全 batch 一次 GEMM,
        conv 走 varlen Triton kernel(序列头部窗口从 conv 状态取),线性注意力走
        FLA chunk 的 cu_seqlens 变长模式(GVA 直传,不展开 q/k)。
        """
        context = get_context()
        cu_q_t = context.cu_seqlens_q
        cu_k_t = context.cu_seqlens_k
        # 没有绑定状态页池(无 KV cache 的执行模式)时,一切序列都按 fresh 处理:
        # 不从池里读历史、也不写回,等价于每步重算整段。
        slots_t = (None if context.linear_slot_ids is None
                   else self.get_linear_slot_ids())               # [N](任意 stride)
        kernel_size = self.conv_kernel_size - 1
        num_seqs = cu_q_t.numel() - 1
        total_tokens = hidden_states.shape[0]

        # 1) 全 batch 一次投影。verify 步(is_prefill=False 但走 varlen prefill 路径)
        # 同样走融合 INT8 投影,避免 4 个独立小 GEMV;真实 prefill 保持原 BF16 路径。
        decode_style = (not context.is_prefill
                        and hasattr(self, "_fused_decode_proj"))
        b_raw = None
        if decode_style:
            mixed_qkv, z, a, b_raw = self._decode_projections(hidden_states)
            beta = None
        else:
            mixed_qkv = self.in_proj_qkv(hidden_states)            # [T, conv_dim] 卷积前的值
            z = self.in_proj_z(hidden_states)                      # [T, value_dim]
            beta = self.in_proj_b(hidden_states).sigmoid()         # [T, HV]
            a = self.in_proj_a(hidden_states)                      # raw gate (fused in FLA)
        store = getattr(context, "gdp_capture_store", None)
        capture_slot = getattr(self, "_capture_slot", None)
        if (context.verify_tokens and store is not None
                and capture_slot is not None):
            # 验证步延迟写状态:保留恢复接受前缀所需的原始投影。
            if (decode_style and b_raw is not None
                    and capture_gdn_supported(
                        mixed_qkv, a, b_raw, self.conv_dim,
                        self.num_v_heads, store)):
                beta = capture_gdn(
                    store, capture_slot, mixed_qkv, a, b_raw)
            else:
                if beta is None:
                    beta = b_raw.sigmoid()
                store.capture_gdn(capture_slot, mixed_qkv, a, beta)
        elif beta is None:
            beta = b_raw.sigmoid()

        # 2) conv:前缀序列的状态从池里取,fresh 序列补零;一个 kernel 卷完整个 batch。
        #    `has_prefix` 由调度侧在主机上算好:避免 per-layer `.any()` / `.max()`
        #    两次 GPU->CPU 同步,prefill 时它们会把 30 层流水线切成串行段。
        if context.cu_seqlens_q_host is not None:
            has_prefix = context.has_prefix
        else:
            prefix_probe = (cu_k_t[1:] - cu_k_t[:-1]) > (cu_q_t[1:] - cu_q_t[:-1])
            has_prefix = bool(prefix_probe.any().item())
        max_len = int(context.max_seqlen_q)
        if max_len <= 0:
            max_len = int((cu_q_t[1:] - cu_q_t[:-1]).max())
        conv_fused_ok = (
            self.conv1d.weight.dtype == torch.bfloat16
            and self.key_dim % 128 == 0)
        verify_pool_conv = (
            context.verify_tokens and not context.is_prefill
            and context.defer_linear_state
            and has_prefix and slots_t is not None and conv_fused_ok
            and self.conv_pool.stride(1) == kernel_size
            and self.conv_pool.stride(2) == 1)
        if verify_pool_conv:
            # Verify windows always carry a prefix: read the conv state
            # directly from the page pool instead of gather/where/zero-fill.
            q_flat, k_flat, v_flat = varlen_causal_conv1d_qkv_l2norm_pool(
                mixed_qkv, cu_q_t, self.conv_pool, slots_t,
                self.conv1d.weight.view(self.conv_dim, self.conv_kernel_size),
                self.conv1d.bias, self.activation,
                self.key_dim, self.key_dim, self.value_dim,
                eps=1e-6, max_len=max_len)
            conv_states = None
        else:
            conv_states = mixed_qkv.new_zeros(num_seqs, self.conv_dim, kernel_size)
            if has_prefix and slots_t is not None:
                prefix = (cu_k_t[1:] - cu_k_t[:-1]) > (cu_q_t[1:] - cu_q_t[:-1])
                gathered_conv = self.conv_pool[slots_t]
                conv_states = torch.where(
                    prefix[:, None, None], gathered_conv, conv_states)
        if verify_pool_conv:
            pass
        elif conv_fused_ok:
            # Fused conv + split + contiguous + L2-norm of q/k heads in one kernel.
            q_flat, k_flat, v_flat = varlen_causal_conv1d_qkv_l2norm(
                mixed_qkv, cu_q_t, conv_states,
                self.conv1d.weight.view(self.conv_dim, self.conv_kernel_size),
                self.conv1d.bias, self.activation,
                self.key_dim, self.key_dim, self.value_dim,
                eps=1e-6, max_len=max_len)
        else:
            conv_out = varlen_causal_conv1d(
                mixed_qkv, cu_q_t, conv_states,
                self.conv1d.weight.view(self.conv_dim, self.conv_kernel_size),
                self.conv1d.bias, self.activation, max_len=max_len)
            query, key_states, value = self._split_qkv(conv_out.view(1, total_tokens, -1))
            q_flat = _fla_l2norm_fwd(query.contiguous())[0].view(total_tokens, self.key_dim)
            k_flat = _fla_l2norm_fwd(key_states.contiguous())[0].view(total_tokens, self.key_dim)
            v_flat = value.contiguous().view(total_tokens, self.value_dim)

        # 3) 新 conv 状态直接写回状态池(单 Triton kernel,无 eager gather/scatter)
        if slots_t is not None and not context.defer_linear_state:
            # Triton 内核按 slots_ptr + i 线性寻址,列切片需先转连续
            varlen_conv_state_update(
                mixed_qkv, cu_q_t, conv_states, slots_t.contiguous(),
                self.conv_pool)

        # 3.5) Verify 步:每序列 W 个 token 用单 kernel recurrent 递推,替代
        # FLA chunk 的 5 个 kernel;状态只读(accepted prefix 由 repair 写回)。
        use_verify_recurrent = (
            context.verify_tokens and not context.is_prefill
            and context.defer_linear_state
            and slots_t is not None and has_prefix
            and self.conv1d.weight.dtype == torch.bfloat16
            and self.key_dim % 128 == 0
            and os.environ.get("KAVOR_DISABLE_GDN_VERIFY_RECURRENT", "") in ("", "0")
        )
        if use_verify_recurrent:
            if context.cu_seqlens_q_host is not None:
                qhost = context.cu_seqlens_q_host
                lengths = [qhost[i + 1] - qhost[i] for i in range(len(qhost) - 1)]
            else:
                lengths = (cu_q_t[1:] - cu_q_t[:-1]).tolist()
            use_verify_recurrent = (
                bool(lengths) and max_len > 0
                and all(length == max_len for length in lengths)
                and total_tokens == num_seqs * max_len)
        if use_verify_recurrent:
            core_attn_out = fused_recurrent_gdn_verify(
                q_flat.view(total_tokens, self.num_k_heads, self.head_k_dim),
                k_flat.view(total_tokens, self.num_k_heads, self.head_k_dim),
                v_flat.view(total_tokens, self.num_v_heads, self.head_v_dim),
                a, beta,
                self.recurrent_pool, slots_t,
                self.A_log, self.dt_bias,
                batch_size=num_seqs, sequence_width=max_len,
                scale=self.head_k_dim ** -0.5,
                use_qk_l2norm_in_kernel=False,
            )
            return self._finalize(
                core_attn_out,
                z.reshape(1, total_tokens, self.num_v_heads, self.head_v_dim),
                1, total_tokens)[0]

        # 4) varlen chunk:初始状态只给有前缀的行,其余从零开始(同旧逻辑)
        initial_state = None
        if has_prefix and slots_t is not None:
            prefix = (cu_k_t[1:] - cu_k_t[:-1]) > (cu_q_t[1:] - cu_q_t[:-1])
            initial_state = torch.where(
                prefix[:, None, None, None],
                self.recurrent_pool[slots_t],
                mixed_qkv.new_zeros(
                    num_seqs, self.num_v_heads, self.head_k_dim, self.head_v_dim,
                    dtype=torch.float32))

        # Direct FLA kernels: skip ChunkGatedDeltaRuleFunction's autograd/input_guard
        # Python overhead; gate activation is fused into FLA's cumsum kernel.
        _, core_attn_out, _, last_state, _, _ = _fla_chunk_gdn_fwd(
            q=q_flat.view(1, total_tokens, self.num_k_heads, self.head_k_dim),
            k=k_flat.view(1, total_tokens, self.num_k_heads, self.head_k_dim),
            v=v_flat.view(1, total_tokens, self.num_v_heads, self.head_v_dim),
            g=a.view(1, total_tokens, self.num_v_heads),
            beta=beta.view(1, total_tokens, self.num_v_heads),
            scale=self.head_k_dim ** -0.5,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=context.cu_seqlens_q,
            chunk_indices=context.gdn_chunk_indices,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        core_attn_out = core_attn_out.to(mixed_qkv.dtype)

        # 5) 状态落池(tensor 索引,无 host 同步)。这块页之后由 BlockManager 决定去向:
        #    跨过 chunk 边界就冻结成前缀快照,序列换新块接着算(见 CachePool.copy_linear_states)
        if slots_t is not None and not context.defer_linear_state:
            self.recurrent_pool[slots_t] = last_state

        return self._finalize(
            core_attn_out, z.reshape(1, total_tokens, self.num_v_heads, self.head_v_dim),
            1, total_tokens)[0]

    def _tail_conv_states(self, mixed_qkv, cu_t, old_states):
        """每序列的新 conv 状态:本段尾部 kernel_size 个输入 token;段长不足 kernel_size
        时,左侧缺口沿用旧状态列(等价旧实现 cat([old_state, x]) 后取尾部)。
        全程 GPU 张量运算,无 host 中转。"""
        kernel_size = self.conv_kernel_size - 1
        starts = cu_t[:-1]
        pos = (cu_t[1:] - kernel_size).unsqueeze(1) + torch.arange(kernel_size, device=cu_t.device)
        valid = pos >= starts[:, None]
        new = mixed_qkv[pos.clamp_min(starts[:, None]).long()]                    # [N, k, C]
        # 旧状态第 j 列对应 token (start - kernel_size + j),即 col = pos - start + kernel_size
        old_cols = (pos - starts[:, None] + kernel_size).clamp(0, kernel_size - 1).long()
        old = old_states.gather(
            2, old_cols.unsqueeze(1).expand(-1, self.conv_dim, kernel_size))
        return torch.where(valid[:, None], new.transpose(1, 2), old)

    def _prefill_loop(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FLA 缺失时的逐序列 eager 路径(慢,仅保底)。"""
        context = get_context()
        slot_ids = (None if context.linear_slot_ids is None
                    else self.get_linear_slot_ids().tolist())
        cu_seqlens_q = context.cu_seqlens_q.tolist()
        cu_seqlens_k = context.cu_seqlens_k.tolist()
        kernel_size = self.conv_kernel_size - 1
        outputs = []
        for i, slot in enumerate(slot_ids if slot_ids is not None else [None] * (len(cu_seqlens_q) - 1)):
            q_start, q_end = cu_seqlens_q[i], cu_seqlens_q[i + 1]
            seq_len = q_end - q_start
            # 本段 query 之前已缓存的 token 数:prefix cache 命中(chunk 边界上的状态快照)或切块续算。
            # 这些 token 的线性状态不在本段 hidden_states 里,从 slot 的状态块恢复。
            num_cached = (cu_seqlens_k[i + 1] - cu_seqlens_k[i]) - seq_len

            x = hidden_states[q_start:q_end].unsqueeze(0)                    # [1, T, hidden]
            mixed_qkv = self.in_proj_qkv(x).transpose(1, 2)                  # [1, conv_dim, T],卷积前的值
            if num_cached > 0 and slot is not None:
                # 前缀卷积状态拼在本段输入前面,无 padding 卷积后输出长度正好是 T
                conv_inputs = torch.cat([self.conv_pool[slot].unsqueeze(0), mixed_qkv], dim=-1)
                conv_state = conv_inputs[:, :, -kernel_size:]
                mixed_qkv = F.conv1d(
                    conv_inputs, self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim
                )
                if self.activation is not None:
                    mixed_qkv = ACT2FN[self.activation](mixed_qkv)
                mixed_qkv = mixed_qkv.transpose(1, 2)
                initial_state = self.recurrent_pool[slot].unsqueeze(0)       # [1, H, K, V]
            else:
                conv_state = mixed_qkv[:, :, -kernel_size:]
                if conv_state.shape[-1] < kernel_size:
                    conv_state = F.pad(conv_state, (kernel_size - conv_state.shape[-1], 0))
                mixed_qkv = causal_conv1d_fn(
                    mixed_qkv,
                    self.conv1d.weight.squeeze(1),
                    self.conv1d.bias,
                    activation=self.activation,
                ).transpose(1, 2)
                initial_state = None

            query, key_states, value = self._split_qkv(mixed_qkv, expand_gqa=True)
            z = self.in_proj_z(x).reshape(1, seq_len, -1, self.head_v_dim)
            beta, g = self._beta_g(x, seq_len)

            core_attn_out, last_recurrent_state = chunk_gated_delta_rule(
                query,
                key_states,
                value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            if slot is not None:
                self.conv_pool[slot] = conv_state[0]
                self.recurrent_pool[slot] = last_recurrent_state[0]
            outputs.append(self._finalize(core_attn_out, z, 1, seq_len)[0])

        return torch.cat(outputs, dim=0)

    def _decode_projections(self, hidden_states: torch.Tensor):
        """qkv/z/a/b projections, using the fused decode INT8 weight when available."""
        fused = getattr(self, "_fused_decode_proj", None)
        ctx = get_context()
        if (fused is not None and hidden_states.is_cuda
                and hidden_states.shape[0] <= 64 and not ctx.is_prefill):
            import torch.nn.functional as F
            from kavor.kernels.fp8.decode_gemm import decode_fp8_linear
            fused_w, fused_s, padded_widths, widths = fused
            fused_ab = getattr(self, "_fused_decode_ab", None)
            ab = None
            use_tail = (
                fused_ab is not None and hidden_states.shape[0] <= 16
                and os.environ.get("KAVOR_DISABLE_GDN_AB_GEMV", "") in ("", "0")
                and fused_ab.dtype == torch.bfloat16 and fused_ab.is_contiguous())
            if use_tail:
                cfg = decode_gemm_config(1, fused_w.shape[0], fused_w.shape[1])
                use_tail = (fused_w.shape[0] % cfg.block_n == 0
                            and fused_ab.shape[0] % cfg.block_n == 0)
            if use_tail:
                # One launch: qkv+z INT8 tiles + a/b bf16 tail tiles.
                out, ab = decode_fp8_linear_tail(
                    hidden_states, fused_w, fused_s, fused_ab)
            else:
                out = decode_fp8_linear(hidden_states, fused_w, fused_s)
            chunks = out.split(padded_widths, dim=-1)
            qkv, z = tuple(
                chunk if chunk.shape[-1] == width else chunk.narrow(-1, 0, width)
                for chunk, width in zip(chunks, widths))
            if ab is not None:
                aw, bw = self._fused_decode_ab_widths
                a, b = ab.split((aw, bw), dim=-1)
            elif fused_ab is not None:
                if (os.environ.get("KAVOR_DISABLE_GDN_AB_GEMV", "") in ("", "0")
                        and bf16_gemv_supported(hidden_states, fused_ab)):
                    ab = bf16_gemv_linear(hidden_states, fused_ab)
                else:
                    ab = F.linear(hidden_states, fused_ab)
                aw, bw = self._fused_decode_ab_widths
                a, b = ab.split((aw, bw), dim=-1)
            else:
                a = self.in_proj_a(hidden_states)
                b = self.in_proj_b(hidden_states)
            return qkv, z, a, b
        return (
            self.in_proj_qkv(hidden_states),
            self.in_proj_z(hidden_states),
            self.in_proj_a(hidden_states),
            self.in_proj_b(hidden_states),
        )

    def decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        slot_ids = self.get_linear_slot_ids()                      # [B] 本组的状态块 id
        mixed_qkv, z, a, b = self._decode_projections(hidden_states)
        # 单 kernel:conv(+silu) + conv 状态按 slot 原地前移,替代
        # gather + cat + copy_ + conv1d + silu + scatter 六步
        mixed_qkv = causal_conv1d_update_inplace(
            mixed_qkv,
            self.conv_pool,
            slot_ids,
            self.conv1d.weight.view(self.conv_dim, self.conv_kernel_size),
            self.conv1d.bias,
            self.activation,
        )

        query, key_states, value = self._split_qkv(mixed_qkv.unsqueeze(1))
        z = z.view(-1, self.num_v_heads, self.head_v_dim)
        a = a.view(-1, 1, self.num_v_heads)
        b = b.view(-1, 1, self.num_v_heads)

        # GDN 单步:状态池原地更新 + gate(a/b 的 softplus/sigmoid)核内计算
        core_attn_out = fused_recurrent_gdn_decode(
            query,
            key_states,
            value,
            state_pool=self.recurrent_pool,
            state_indices=slot_ids,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_qk_l2norm_in_kernel=True,
        )

        return self._finalize(core_attn_out, z, slot_ids.numel(), 1)[:, 0]


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Adapted from transformers.models.glm.modular_glm.apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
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
    **kwargs,
):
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


class Qwen3_5MRotaryEmbedding(nn.Module):

    def __init__(self, rotary_dim: int, base: float, mrope_section):
        super().__init__()
        self.rotary_dim = rotary_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        freq_row = torch.zeros(inv_freq.numel(), dtype=torch.long)
        for dim, offset in enumerate((1, 2), start=1):      # dim=1 → H,dim=2 → W
            freq_row[offset : mrope_section[dim] * 3 : 3] = dim
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("freq_row", freq_row, persistent=False)

    def forward(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor):
        """原地 partial mrope:单 Triton kernel 旋转 q/k 的前 rotary_dim 列(rotate_half
        语义,其余列原样),替代 eager 的 expand/mul/where/cos/sin/cat ~25 个算子。"""
        if positions.dim() == 1:    # 纯文本:三条流相同
            positions = positions.unsqueeze(0).expand(3, -1)
        apply_mrope_partial(positions, query, key, self.inv_freq, self.freq_row, self.rotary_dim)
        return query, key


class Qwen3_5Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int,
                 quant_config=None, prefix: str = ""):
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
        self.head_dim = config.head_dim or config.hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = config.attention_bias
        
        output_size = (2 * self.total_num_heads + 2 * self.total_num_kv_heads) * self.head_dim
                
        self.qkv_proj = QKVParallelLinear(
            output_size,
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            q_gate=True,    # attn_output_gate:q_proj 里 q 和门控拼在一起(q 占两份宽度)
            bias=self.qkv_bias,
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
        
        rope_parameters = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        rope_theta = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 1000000))
        # partial_rotary_factor=0.25:只转 head_dim 的前 1/4,其余维度原样通过。
        self.rotary_dim = int(self.head_dim * rope_parameters.get("partial_rotary_factor", 1.0))
        self.rotary_emb = Qwen3_5MRotaryEmbedding(
            self.rotary_dim,
            rope_theta,
            rope_parameters.get("mrope_section") or [11, 11, 10],
        )
        
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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

        attn_output = self.attn(query_states, key_states, value_states)

        attn_output = attn_output.flatten(1, -1)
        attn_output = attn_output * torch.sigmoid(gate)

        attn_output = self.o_proj(attn_output)
        return attn_output


class Qwen3_5MLP(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, intermediate_size: int,
                 quant_config=None, prefix: str = "", reduce_results: bool = True):
        super().__init__()

        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size

        self.gate_up_proj = MergedColumnParallelLinear(
            self.hidden_size,
            [self.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config, prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config, prefix=f"{prefix}.down_proj",
            reduce_results=reduce_results,
        )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class Qwen3_5RMSNorm(nn.Module):
    """Gemma 式 (1+w) RMSNorm;forward 走 Triton 融合(rmsnorm_gemma)。

    weight 保持原始 w(不加 1):kernel 在 fp32 里加 1,与 eager 数值路径一致,
    折进 bf16 权重会损失 ~2^-9 相对精度。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x, residual=None):
        if residual is None:
            return rmsnorm_gemma(x, self.weight, self.eps)
        # Fused residual add + norm: returns (normalized, updated residual).
        return rmsnorm_gemma_add(x, residual, self.weight, self.eps)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int,
                 quant_config=None, prefix: str = ""):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(
                config, layer_idx, quant_config, f"{prefix}.linear_attn")
        elif self.block_type == "full_attention":
            self.self_attn = Qwen3_5Attention(
                config, layer_idx, quant_config, f"{prefix}.self_attn")
        self.mlp = Qwen3_5MLP(config, config.intermediate_size, quant_config, f"{prefix}.mlp")
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> torch.FloatTensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Token Mixer
        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        elif self.block_type == "full_attention":
            # Self Attention
            hidden_states = self.self_attn(hidden_states, position_ids=position_ids)

        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3_5VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3_5VisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen3_5VisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3_5VisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


class Qwen3_5VisionAttention(nn.Module):
    def __init__(self, config: Qwen3_5VisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        if hidden_states.is_cuda:
            # 变长打包的视觉塔 attention 走 FlashAttention:每张图的 S×S
            # 注意力矩阵不落显存(一张 1024px 图 eager softmax 就要 ~900 MiB,
            # 多图 batch 会直接顶穿 KV 池之外的安全余量)。
            if max_seqlen is None:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            attn_output = flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                softmax_scale=self.scaling,
                causal=False,
            )
            attn_output = attn_output.reshape(seq_length, -1)
        else:
            # CPU 上只用于调试/测试:保留逐 chunk 的 eager 路径
            query_states = query_states.transpose(0, 1).unsqueeze(0)
            key_states = key_states.transpose(0, 1).unsqueeze(0)
            value_states = value_states.transpose(0, 1).unsqueeze(0)
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]
            attn_outputs = [
                eager_attention_forward(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen3_5VisionBlock(nn.Module):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5VisionAttention(config=config)
        self.mlp = Qwen3_5VisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        cu_seqlens (`torch.Tensor`):
            Cumulative sequence lengths used for packed variable-length attention in Flash Attention kernels.
        """
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen3_5VisionModel(nn.Module):
    config: Qwen3_5VisionConfig

    def __init__(self, config, **kwargs) -> None:
        super().__init__(**kwargs)
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3_5VisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        # How the (square) learned position grid is resampled to each image's grid.
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"

        self.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(config)

        self.blocks = nn.ModuleList([Qwen3_5VisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3_5VisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.config.spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)

        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        position_embeddings = self.rotary_pos_emb(hidden_states, position_ids)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        merged_hidden_states = self.merger(hidden_states)

        return merged_hidden_states


class Qwen3_5TextModel(nn.Module):
    config: Qwen3_5TextConfig

    def __init__(self, config: Qwen3_5TextConfig,
                 quant_config=None, prefix: str = "model.language_model"):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, layer_idx, quant_config, f"{prefix}.layers.{layer_idx}")
             for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.has_linear_attention = any(t == "linear_attention" for t in config.layer_types)
        self.linear_padding_slot: int | None = None

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                position_ids=position_ids,
            )

        hidden_states = self.norm(hidden_states)

        return hidden_states


class Qwen3_5Model(nn.Module):
    base_model_prefix = "model"
    accepts_loss_kwargs = False

    def __init__(self, config, quant_config=None, prefix: str = "model"):
        super().__init__()
        self.config = config
        language_model_only = bool(getattr(config, "language_model_only", False))
        vision_config = getattr(config, "vision_config", None)
        self.visual = (
            None if (language_model_only or vision_config is None)
            else Qwen3_5VisionModel(vision_config))
        self.language_model = Qwen3_5TextModel(
            config.text_config, quant_config, f"{prefix}.language_model")
        self.rope_deltas = None

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: list[int, int, int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device: str | torch.device | None = None,
    ):
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = torch.arange(llm_grid_w, device=device) + start_position

        T_grid, H_grid, W_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
        vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_position
        return vision_position_ids

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        mrope_position_deltas = []
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                # text == 0
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                # image == 1, video == 2
                else:
                    grid_thw = next(grid_iters[modality_type])
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas


    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs,
    ):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs,
    ):
        if self.visual is None:
            raise RuntimeError("模型以 --language-model-only 运行,没有加载视觉塔")
        pixel_values = pixel_values.type(self.visual.patch_embed.proj.weight.dtype)
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)

        return image_embeds

    def get_mm_embeddings(self, pixel_values, grid_thw, modality: str = "image"):
        """引擎侧缓存接口:只跑视觉塔。Qwen3_5 没有 deepstack,第二项恒为空列表。"""
        get_features = self.get_video_features if modality == "video" else self.get_image_features
        return self._vision_features_parallel(get_features, pixel_values, grid_thw), []

    def _vision_features_parallel(self, get_features, pixel_values, grid_thw, **kwargs) -> torch.Tensor:
        if self.visual is None:
            raise RuntimeError("模型以 --language-model-only 运行,没有加载视觉塔")
        world = dist.get_world_size()
        rank = dist.get_rank()
        rows = grid_thw.prod(-1).tolist()
        shards = plan_shards(rows, world)
        tokens = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        offsets, total = [], 0
        for shard in shards:
            n = sum(tokens[shard.item_start:shard.item_end])
            offsets.append((total, total + n))
            total += n

        full = torch.empty(total, self.config.vision_config.out_hidden_size,
                           dtype=self.visual.patch_embed.proj.weight.dtype,
                           device=pixel_values.device)
        mine = shards[rank]
        if mine.row_end > mine.row_start:
            embeds = get_features(pixel_values, grid_thw[mine.item_start:mine.item_end], **kwargs)
            full[offsets[rank][0]:offsets[rank][1]] = torch.cat(embeds, dim=0)

        if world > 1:
            for src, (start, end) in enumerate(offsets):
                if end > start:
                    dist.broadcast(full[start:end], src=src)
        return full

    def _select_visible_rows(
        self,
        embeds: torch.Tensor,
        grid_thw: torch.Tensor,
        visible_ranges: list[tuple[int, int]] | None,
    ) -> torch.Tensor:
        rows = (grid_thw.prod(-1) // (self.visual.spatial_merge_size ** 2)).tolist()
        keep = visible_row_index(rows, visible_ranges)
        if keep is None:
            return embeds
        return embeds.index_select(
            0, torch.tensor(keep, dtype=torch.long, device=embeds.device))

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
        image_features: torch.FloatTensor | None = None,
        video_features: torch.FloatTensor | None = None,
    ):
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_video_mask = special_video_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        if image_features is not None:
            torch_compilable_check(
                n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {image_features.shape[0]}",
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).to(inputs_embeds.device)
        if video_features is not None:
            torch_compilable_check(
                n_video_tokens * inputs_embeds.shape[-1] == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features: {video_features.shape[0]}",
            )
        return special_image_mask, special_video_mask

    def compute_3d_position_ids(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
    ) -> torch.Tensor | None:
        past_key_values_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError(
                "Multimodal data was passed (via `image_grid_thw` or `video_grid_thw`) but `mm_token_type_ids` is "
                "missing. Please pass `mm_token_type_ids` to the model so that multimodal RoPE (M-RoPE) can be "
                "computed correctly. `mm_token_type_ids` is returned by the processor alongside `input_ids`."
            )
        can_compute_mrope = input_ids is not None and mm_token_type_ids is not None and has_multimodal

        if can_compute_mrope and (self.rope_deltas is None or past_key_values_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            self.rope_deltas = rope_deltas
        elif self.rope_deltas is not None and (past_key_values_length > 0 or input_ids is None):
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(past_key_values_length, past_key_values_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(device=inputs_embeds.device)
        else:
            position_ids = None
        return position_ids
    
    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        image_visible_ranges: list[tuple[int, int]] | None = None,
        video_visible_ranges: list[tuple[int, int]] | None = None,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
        deepstack_image_embeds=None,       # 统一接口占位;Qwen3_5 没有 deepstack
        deepstack_video_embeds=None,
        **kwargs,
    ):
        inputs_embeds = self.get_input_embeddings()(input_ids)

        if image_embeds is not None:
            # 引擎侧 mm cache 拼好的特征,视觉塔已经跑过了
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        elif pixel_values is not None:
            image_embeds = self._vision_features_parallel(
                self.get_image_features, pixel_values, image_grid_thw, **kwargs)
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_embeds = self._select_visible_rows(
                image_embeds, image_grid_thw, image_visible_ranges)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if video_embeds is not None:
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        elif pixel_values_videos is not None:
            # 本步一段视频占位符都没有(整段视频都在 prefix cache 里):视觉塔不用跑
            if (input_ids == self.config.video_token_id).any():
                video_embeds = self._vision_features_parallel(
                    self.get_video_features, pixel_values_videos, video_grid_thw, **kwargs)
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                video_embeds = self._select_visible_rows(
                    video_embeds, video_grid_thw, video_visible_ranges)
                _, video_mask = self.get_placeholder_mask(
                    input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
                )
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            # 纯文本且外部没给位置时退化到 arange;decode / 带 prefix cache 的
            # prefill 必须用调用方给的绝对位置(否则位置恒从 0 开始,注意力对不上)
            position_ids = torch.arange(
                inputs_embeds.shape[0], device=inputs_embeds.device)

        return self.language_model(
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )


class Qwen3_5ForCausalLM(nn.Module):
    ignore_weight_prefixes = ("mtp.",)
    vision_weight_prefixes = ("model.visual.",)
    
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config):
        super().__init__()
        self.language_model_only = bool(getattr(config, "language_model_only", False))
        self.model = Qwen3_5Model(config, getattr(config, "quant_config", None))
        self.lm_head = ParallelLMHead(config.text_config.vocab_size, config.text_config.hidden_size)
        
        if config.text_config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.language_model.embed_tokens.weight.data

    @property
    def mm_pixel_dtype(self):
        if self.model.visual is None:
            raise RuntimeError("模型以 --language-model-only 运行,没有加载视觉塔")
        return self.model.visual.patch_embed.proj.weight.dtype

    def get_mm_embeddings(self, pixel_values, grid_thw, modality: str = "image"):
        """给 ModelRunner 的 mm cache 用:只算视觉塔,不做占位符填充。"""
        if self.model.visual is None:
            raise RuntimeError("模型以 --language-model-only 运行,没有加载视觉塔")
        return self.model.get_mm_embeddings(pixel_values, grid_thw, modality)

    @property
    def linear_padding_slot(self) -> int | None:
        """线性注意力状态池的占位块 id(模型没有线性注意力层时为 None),见 Qwen3_5TextModel。"""
        return self.model.language_model.linear_padding_slot

    @linear_padding_slot.setter
    def linear_padding_slot(self, value: int | None):
        self.model.language_model.linear_padding_slot = value

    def mm_position_ids(self, seq) -> torch.LongTensor:
        inputs = seq.mm_inputs
        input_ids = torch.tensor([seq.prompt_token_ids], dtype=torch.long, device="cpu")
        mm_token_type_ids = torch.tensor([inputs.mm_token_type_ids], dtype=torch.long, device="cpu")
        image_grid_thw = (None if inputs.image is None or inputs.image.grid_thw is None
                          else inputs.image.grid_thw.cpu())
        video_grid_thw = (None if inputs.video is None or inputs.video.grid_thw is None
                          else inputs.video.grid_thw.cpu().clone())
        positions, deltas = self.model.get_rope_index(
            input_ids,
            mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
        )
        inputs.rope_delta = int(deltas.flatten()[0])
        return positions[:, 0]

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        **kwargs,
    ):
        hidden_states = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )

        return hidden_states
    
    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)