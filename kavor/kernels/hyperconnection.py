"""Qwen4 hyper-connection 的融合算子。

每个子层前要把 ``hc_count`` 条残差流"混"成 1 路,子层输出再按 injection 权重
"注"回各条流。朴素实现的中间量是 ``hc_count * hidden`` 宽,每步多出几遍 64MB
级读写;这里各用一个 kernel:

* :func:`hc_mix_mean` 把 ``sigmoid(up) * normed`` 按流求和取均值,不物化
  ``(T, hc, hidden)`` 的乘积;
* :func:`hc_inject` 直接写 ``residual + block_out * injection_weight``,把
  unsqueeze/乘/flatten/加合成一次读写。

两者都有纯 torch fallback(CPU / 不连续输入),数值上都是 fp32 计算、末尾
一次 cast;和 eager 的 bf16 逐元素路径相比只有累加精度更稳,误差在 bf16 量级。

小 batch(decode 单流到 bs≈8)再进一步:down/up/injection 三个 GEMV 的中间量
只有一个 token,瓶颈是每个 GEMV 都要把整块 bf16 权重从 HBM 读一遍(每层
hc_count=4 时 down/up 各 4MB)。:func:`hc_fused_mix` 把它们融成
``down+silu`` / ``up+sigmoid 加权均值`` / ``injection+2*sigmoid`` 三个 kernel,
省掉 silu、两次除法、sigmoid、乘 2 等 6 次小 kernel 发射,也避免物化
``up_logits``;权重访存不变,但少了中间量的往返和 kernel 间的空转。
batch 变大后逐行 GEMV 会重复读权重,只有 cuBLAS 的 GEMM 划算,所以按 token
数设阈值,超过就退回原来的 ``F.linear`` 链路。
"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:      # CPU-only: fall back to the torch reference.
    HAS_TRITON = False


@triton.jit
def _hc_mix_mean_kernel(
    up_ptr, normed_ptr, out_ptr, hidden, stride_t,
    HC: tl.constexpr, BLOCK: tl.constexpr,
):
    """``out[t, d] = mean_i(sigmoid(up[t, i, d]) * normed[t, i, d])``。"""
    t = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = d < hidden
    base = t * stride_t
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in tl.static_range(HC):
        u = tl.load(up_ptr + base + i * hidden + d, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(normed_ptr + base + i * hidden + d, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(u) * x
    tl.store(out_ptr + t * hidden + d,
             (acc / HC).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _hc_inject_kernel(
    block_ptr, weight_ptr, res_ptr, out_ptr, hidden, stride_t,
    HC: tl.constexpr, BLOCK: tl.constexpr,
):
    """``out[t, i, d] = res[t, i, d] + block[t, d] * weight[t, i]``。"""
    t = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = d < hidden
    b = tl.load(block_ptr + t * hidden + d, mask=mask, other=0.0).to(tl.float32)
    base = t * stride_t
    for i in tl.static_range(HC):
        w = tl.load(weight_ptr + t * HC + i).to(tl.float32)
        r = tl.load(res_ptr + base + i * hidden + d, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + i * hidden + d,
                 (r + b * w).to(out_ptr.dtype.element_ty), mask=mask)


def hc_mix_mean(
    up_logits: torch.Tensor,         # (T, hc * hidden):输入 = silu(down(normed) / hc)
    normed: torch.Tensor,            # (T, hc * hidden):分组 norm 之后的残差流
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:                   # (T, hidden)
    """``mean_i(sigmoid(up_i) * normed_i)``,融 sigmoid/乘/跨流均值。"""
    if not (HAS_TRITON and up_logits.is_cuda and up_logits.is_contiguous()
            and normed.is_contiguous() and up_logits.shape == normed.shape
            and up_logits.shape[-1] == hc_count * hidden_size):
        return (torch.sigmoid(up_logits).unflatten(-1, (hc_count, hidden_size))
                * normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)

    tokens = up_logits.shape[0]
    out = torch.empty((tokens, hidden_size), dtype=up_logits.dtype,
                      device=up_logits.device)
    block = 256
    _hc_mix_mean_kernel[(tokens, triton.cdiv(hidden_size, block))](
        up_logits, normed, out, hidden_size, up_logits.stride(0),
        HC=hc_count, BLOCK=block, num_warps=4)
    return out


def hc_inject(
    block_out: torch.Tensor,             # (T, hidden):子层输出
    injection_weights: torch.Tensor,     # (T, hc):每条流的注回权重
    residual: torch.Tensor,              # (T, hc * hidden):注回前的残差流
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:                       # (T, hc * hidden)
    """``residual + block_out * injection_weights``,一次读写写回各条流。"""
    if not (HAS_TRITON and block_out.is_cuda and block_out.is_contiguous()
            and injection_weights.is_contiguous() and residual.is_contiguous()
            and residual.shape[-1] == hc_count * hidden_size
            and injection_weights.shape[-1] == hc_count):
        return residual + (block_out.unsqueeze(-2)
                           * injection_weights.unsqueeze(-1)).flatten(-2)

    tokens = block_out.shape[0]
    out = torch.empty_like(residual)
    block = 256
    _hc_inject_kernel[(tokens, triton.cdiv(hidden_size, block))](
        block_out, injection_weights, residual, out, hidden_size,
        residual.stride(0), HC=hc_count, BLOCK=block, num_warps=4)
    return out


# ---------------------------------------------------------------------------
# 小 batch 的融合 GEMV 链路
# ---------------------------------------------------------------------------

# token 数超过这个值就退回 cuBLAS:逐行 GEMV 会让每个 rank 把权重读 T 遍
# (只有 L2 命中撑着),bs=8 以上 GEMM 更划算。
_HC_FUSED_MAX_TOKENS = 8
_HC_DOWN_BLOCK_K = 2048
# 冷权重微基准(16 份权重轮换)里 bd=16 在 T=4/8 最好,T=1 与 bd=8 只差 0.15us
_HC_UP_BLOCK_D = 16
_HC_INJ_BLOCK_K = 2048


@triton.jit
def _hc_down_silu_kernel(
    normed_ptr,
    w_ptr,
    mix_ptr,
    K,
    N,
    stride_x,
    stride_w,
    hc_inv,
    BLOCK_K: tl.constexpr,
):
    """一个 program 算一个 down 输出:``silu(bf16(dot(normed, w[row])) / hc)``。

    先舍入到 bf16 再除以 hc、再做 silu,复刻 ``silu(F.linear(x) / hc)`` 的
    PyTorch 数值路径(/hc 是 2 的幂,不会二次舍入)。
    """
    t = tl.program_id(0)
    row = tl.program_id(1)
    x_row = normed_ptr + t.to(tl.int64) * stride_x
    w_row = w_ptr + row.to(tl.int64) * stride_w
    acc = tl.zeros((), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mask = rk < K
        xv = tl.load(x_row + rk, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_row + rk, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(xv * wv, axis=0)
    tv = acc.to(tl.bfloat16).to(tl.float32) * hc_inv
    tl.store(mix_ptr + t * N + row, (tv * tl.sigmoid(tv)).to(tl.bfloat16))


@triton.jit
def _hc_up_mix_kernel(
    mix_ptr,
    w_ptr,
    normed_ptr,
    out_ptr,
    K,
    stride_x,
    HC: tl.constexpr,
    H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``out[t, d] = mean_i(sigmoid(bf16(up_i · mix_t)) * normed[t, i, d])``。

    一个 program 算 BLOCK_D 个 feature,对 4 条流各做一次 K 维点积;up 的
    bf16 舍入、sigmoid 的 fp32 计算、最后除 HC 再 cast,和
    ``hc_mix_mean(F.linear(mix, w_up), normed)`` 一致。
    """
    t = tl.program_id(0)
    rd = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = rd < H
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for i in tl.static_range(HC):
        row = i * H + rd
        dot = tl.zeros((BLOCK_D,), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            kmask = rk < K
            w = tl.load(w_ptr + row[:, None].to(tl.int64) * K + rk[None, :],
                        mask=mask[:, None] & kmask[None, :], other=0.0)
            mv = tl.load(mix_ptr + t * K + rk, mask=kmask, other=0.0)
            dot += tl.sum(w.to(tl.float32) * mv[None, :].to(tl.float32), axis=1)
        u = dot.to(tl.bfloat16).to(tl.float32)          # up_logits 的 bf16 舍入
        nv = tl.load(normed_ptr + t.to(tl.int64) * stride_x + row.to(tl.int64),
                     mask=mask, other=0.0)
        acc += tl.sigmoid(u) * nv.to(tl.float32)
    tl.store(out_ptr + t * H + rd, (acc * (1.0 / HC)).to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_inject_weight_kernel(
    normed_ptr,
    w_ptr,
    out_ptr,
    K,
    stride_x,
    stride_w,
    hc_inv,
    HC: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``inj[t, i] = bf16(2 * sigmoid(bf16(dot(normed, w[i])) / hc))``。"""
    t = tl.program_id(0)
    row = tl.program_id(1)
    x_row = normed_ptr + t.to(tl.int64) * stride_x
    w_row = w_ptr + row.to(tl.int64) * stride_w
    acc = tl.zeros((), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mask = rk < K
        xv = tl.load(x_row + rk, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_row + rk, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(xv * wv, axis=0)
    tv = acc.to(tl.bfloat16).to(tl.float32) * hc_inv
    tl.store(out_ptr + t * HC + row, (2.0 * tl.sigmoid(tv)).to(tl.bfloat16))


def _hc_fused_block_k(k: int, cap: int) -> int:
    return min(max(triton.next_power_of_2(k), 16), cap)


def hc_fused_supported(
    normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inj: torch.Tensor | None,
    hc_count: int,
    hidden_size: int,
) -> bool:
    """融合链路的前置条件;权重必须是 bf16(未量化)且形状/布局匹配。"""
    if not (HAS_TRITON and normed.is_cuda and normed.is_contiguous()
            and normed.dim() == 2 and normed.dtype == torch.bfloat16
            and normed.shape[0] <= _HC_FUSED_MAX_TOKENS
            and normed.shape[1] == hc_count * hidden_size):
        return False
    expected = hc_count * hidden_size
    if not (w_down.dtype == torch.bfloat16 and w_up.dtype == torch.bfloat16
            and w_down.is_contiguous() and w_up.is_contiguous()
            and w_down.dim() == 2 and w_up.dim() == 2
            and w_down.shape[0] == w_up.shape[1]
            and w_down.shape[1] == expected and w_up.shape[0] == expected):
        return False
    if w_inj is not None and not (
            w_inj.dtype == torch.bfloat16 and w_inj.is_contiguous()
            and w_inj.shape == (hc_count, expected)):
        return False
    return True


def hc_fused_mix(
    normed: torch.Tensor,          # (T, hc * hidden):hc_norm 之后的残差流
    w_down: torch.Tensor,          # (lowrank, hc * hidden)
    w_up: torch.Tensor,            # (hc * hidden, lowrank)
    w_inj: torch.Tensor | None,    # (hc, hc * hidden),None 表示只做混流
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """小 batch 下融合 ``down → silu → up → sigmoid 加权均值(+ injection)``。

    返回 ``(mixed, injection_weights)``;``w_inj`` 为 None 时第二个返回 None。
    数值上与 ``F.linear`` 链路只有 fp32 累加顺序(bf16 舍入前的末位)不同。
    """
    tokens, lowrank = normed.shape[0], w_down.shape[0]
    k_normed = normed.shape[1]
    mix = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=normed.device)
    _hc_down_silu_kernel[(tokens, lowrank)](
        normed, w_down, mix, k_normed, lowrank,
        normed.stride(0), w_down.stride(0), 1.0 / hc_count,
        BLOCK_K=_hc_fused_block_k(k_normed, _HC_DOWN_BLOCK_K), num_warps=4)

    mixed = torch.empty((tokens, hidden_size), dtype=torch.bfloat16,
                        device=normed.device)
    _hc_up_mix_kernel[(tokens, triton.cdiv(hidden_size, _HC_UP_BLOCK_D))](
        mix, w_up, normed, mixed, lowrank, normed.stride(0),
        HC=hc_count, H=hidden_size, BLOCK_D=_HC_UP_BLOCK_D,
        BLOCK_K=_hc_fused_block_k(lowrank, 512), num_warps=4)

    if w_inj is None:
        return mixed, None
    injection = torch.empty((tokens, hc_count), dtype=torch.bfloat16,
                            device=normed.device)
    _hc_inject_weight_kernel[(tokens, hc_count)](
        normed, w_inj, injection, k_normed,
        normed.stride(0), w_inj.stride(0), 1.0 / hc_count,
        HC=hc_count, BLOCK_K=_hc_fused_block_k(k_normed, _HC_INJ_BLOCK_K),
        num_warps=4)
    return mixed, injection

# ---------------------------------------------------------------------------
# Decode-time INT8 fused HC GEMV (per-output-row scales)
# ---------------------------------------------------------------------------

@triton.jit
def _hc_down_silu_int8_kernel(
    normed_ptr, w_ptr, scale_ptr, mix_ptr,
    K, N, stride_x, stride_w, hc_inv,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    row = tl.program_id(1)
    x_row = normed_ptr + t.to(tl.int64) * stride_x
    w_row = w_ptr + row.to(tl.int64) * stride_w
    acc = tl.zeros((), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mask = rk < K
        xv = tl.load(x_row + rk, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_row + rk, mask=mask, other=0).to(tl.float32)
        acc += tl.sum(xv * wv, axis=0)
    acc = acc * tl.load(scale_ptr + row).to(tl.float32)
    tv = acc.to(tl.bfloat16).to(tl.float32) * hc_inv
    tl.store(mix_ptr + t * N + row, (tv * tl.sigmoid(tv)).to(tl.bfloat16))


@triton.jit
def _hc_up_mix_int8_kernel(
    mix_ptr, w_ptr, scale_ptr, normed_ptr, out_ptr,
    K, stride_x,
    HC: tl.constexpr, H: tl.constexpr,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    rd = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = rd < H
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for i in tl.static_range(HC):
        row = i * H + rd
        dot = tl.zeros((BLOCK_D,), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            kmask = rk < K
            w = tl.load(
                w_ptr + row[:, None].to(tl.int64) * K + rk[None, :],
                mask=mask[:, None] & kmask[None, :], other=0).to(tl.float32)
            mv = tl.load(mix_ptr + t * K + rk, mask=kmask, other=0.0).to(tl.float32)
            dot += tl.sum(w * mv[None, :], axis=1)
        s = tl.load(scale_ptr + row, mask=mask, other=0.0).to(tl.float32)
        u = (dot * s).to(tl.bfloat16).to(tl.float32)
        nv = tl.load(
            normed_ptr + t.to(tl.int64) * stride_x + row.to(tl.int64),
            mask=mask, other=0.0)
        acc += tl.sigmoid(u) * nv.to(tl.float32)
    tl.store(out_ptr + t * H + rd, (acc * (1.0 / HC)).to(tl.bfloat16), mask=mask)


def hc_fused_mix_int8(
    normed, w_down, s_down, w_up, s_up, w_inj,
    hc_count, hidden_size,
):
    tokens, lowrank = normed.shape[0], w_down.shape[0]
    k_normed = normed.shape[1]
    mix = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=normed.device)
    _hc_down_silu_int8_kernel[(tokens, lowrank)](
        normed, w_down, s_down, mix,
        k_normed, lowrank, normed.stride(0), w_down.stride(0), 1.0 / hc_count,
        BLOCK_K=_hc_fused_block_k(k_normed, _HC_DOWN_BLOCK_K), num_warps=4)
    mixed = torch.empty((tokens, hidden_size), dtype=torch.bfloat16,
                        device=normed.device)
    _hc_up_mix_int8_kernel[(tokens, triton.cdiv(hidden_size, _HC_UP_BLOCK_D))](
        mix, w_up, s_up, normed, mixed, lowrank, normed.stride(0),
        HC=hc_count, H=hidden_size, BLOCK_D=_HC_UP_BLOCK_D,
        BLOCK_K=_hc_fused_block_k(lowrank, 512), num_warps=4)
    if w_inj is None:
        return mixed, None
    injection = torch.empty((tokens, hc_count), dtype=torch.bfloat16,
                            device=normed.device)
    _hc_inject_weight_kernel[(tokens, hc_count)](
        normed, w_inj, injection, k_normed,
        normed.stride(0), w_inj.stride(0), 1.0 / hc_count,
        HC=hc_count, BLOCK_K=_hc_fused_block_k(k_normed, _HC_INJ_BLOCK_K),
        num_warps=4)
    return mixed, injection

@triton.jit
def _hc_silu_div_kernel(x_ptr, out_ptr, n, hc_inv, BLOCK: tl.constexpr):
    """out = silu(x / hc) for dense (prefill) HC mix weights."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32) * hc_inv
    y = v * tl.sigmoid(v)
    tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


def hc_silu_div(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    if not (HAS_TRITON and x.is_cuda and x.is_contiguous()):
        return F.silu(x / hc_count)
    out = torch.empty_like(x)
    n = x.numel()
    if n:
        block = 1024
        _hc_silu_div_kernel[((n + block - 1) // block,)](
            x, out, n, 1.0 / hc_count, BLOCK=block, num_warps=4)
    return out


def hc_inject_weights_dense(
    normed: torch.Tensor, w_inj: torch.Tensor, hc_count: int, hidden_size: int
) -> torch.Tensor:
    """Compute ``2 * sigmoid(linear(normed, w_inj) / hc)`` with one Triton launch."""
    tokens = normed.shape[0]
    k = normed.shape[1]
    out = torch.empty((tokens, hc_count), dtype=torch.bfloat16, device=normed.device)
    _hc_inject_weight_kernel[(tokens, hc_count)](
        normed, w_inj, out, k, normed.stride(0), w_inj.stride(0),
        1.0 / hc_count, HC=hc_count,
        BLOCK_K=_hc_fused_block_k(k, _HC_INJ_BLOCK_K), num_warps=4)
    return out
