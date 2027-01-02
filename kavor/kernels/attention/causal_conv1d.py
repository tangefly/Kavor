"""Qwen3_5 线性注意力的 causal conv1d 融合算子(Triton)。

decode:`causal_conv1d_update_inplace` 单 kernel 完成「读状态池 → 卷积(+silu)→
状态前移写回」,替代 eager 的 gather + cat + copy_ + F.conv1d + silu + scatter。

prefill:`varlen_causal_conv1d` 对打包的变长 token 流一次算完,序列头部不足
kernel_size-1 的窗口从各序列的 conv 状态(state)取,和 F.conv1d 前缀拼接语义一致。

默认数值路径与 eager F.conv1d 对齐:bf16 累加在 fp32 做、输出先落回原 dtype,
silu 再按 fp32 opmath 计算后落回原 dtype。``round_before_act=False`` 跳过早于
silu 的中间舍入,与 vLLM/Mistral 5 参考 causal_conv1d kernel 的 fp32 silu 一致
(NemoChonk 使用该路径)。
"""

import torch
import triton
import triton.language as tl

HAS_TRITON = True


@triton.jit
def _causal_conv1d_update_kernel(
    x_ptr,                # [B, C] 当前 token 的 mixed qkv
    state_ptr,            # conv 状态池视图 [num_slots, C, K-1]
    state_indices,        # [B] slot id(任意 stride)
    w_ptr,                # [C, K]
    b_ptr,                # [C],无 bias 时传 dummy
    o_ptr,                # [B, C]
    stride_x_b,
    stride_o_b,
    stride_state_slot,    # 池行 stride(页池跨块不连续)
    stride_idx,
    C,
    BC: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,
    ROUND_ACT: tl.constexpr,
    active_rows=None,
):
    i_n = tl.program_id(0)
    i_c = tl.program_id(1)
    c = i_c * BC + tl.arange(0, BC)
    mask_c = c < C
    if active_rows is not None:
        if tl.load(active_rows + i_n) <= 0:
            tl.store(o_ptr + i_n * stride_o_b + c, 0.0, mask=mask_c)
            return
    # int64:状态池可超 2^31 元素
    idx = tl.load(state_indices + i_n * stride_idx).to(tl.int64)
    p_s = state_ptr + idx * stride_state_slot + c * (K - 1)

    x = tl.load(x_ptr + i_n * stride_x_b + c, mask=mask_c, other=0.0)
    acc = tl.zeros([BC], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + c, mask=mask_c, other=0.0).to(tl.float32)
    # xw = [state | x] 共 K 列,FIR 一趟
    for j in tl.static_range(K):
        wj = tl.load(w_ptr + c * K + j, mask=mask_c, other=0.0).to(tl.float32)
        if j == K - 1:
            v = x.to(tl.float32)
        else:
            v = tl.load(p_s + j, mask=mask_c, other=0.0).to(tl.float32)
        acc += wj * v
    if ACT:
        if ROUND_ACT:
            # eager F.conv1d path: conv output rounds to the storage dtype
            # before silu.
            acc = acc.to(o_ptr.dtype.element_ty).to(tl.float32)
        # Reference causal_conv1d kernels keep the conv/silu in fp32 and cast
        # once at the store (NemoChonk / Mistral 5 uses ROUND_ACT=False).
        acc = acc / (1.0 + tl.exp(-acc))
    tl.store(o_ptr + i_n * stride_o_b + c, acc.to(o_ptr.dtype.element_ty), mask=mask_c)

    # 新状态 = xw[1:],整体前移一格;原地写回池
    for j in tl.static_range(K - 1):
        if j == K - 2:
            v = x
        else:
            v = tl.load(p_s + j + 1, mask=mask_c, other=0.0)
        tl.store(p_s + j, v, mask=mask_c)


def causal_conv1d_update_inplace(
    x: torch.Tensor,
    conv_state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    round_before_act: bool = True,
    *,
    active_rows: torch.Tensor | None = None,
):
    """decode 单步:输入 [B, C],状态在池内原地前移,返回卷积输出 [B, C]。"""
    B, C = x.shape
    K = weight.shape[-1]
    assert conv_state_pool.stride(1) == K - 1 and conv_state_pool.stride(2) == 1
    assert x.stride(-1) == 1
    has_bias = bias is not None
    if bias is None:
        bias = x  # HAS_BIAS=False: pointer is never read
    if active_rows is not None:
        active_rows = active_rows.contiguous()
    o = torch.empty((B, C), dtype=x.dtype, device=x.device)
    BC = 128
    _causal_conv1d_update_kernel[(B, triton.cdiv(C, BC))](
        x, conv_state_pool, state_indices, weight, bias, o,
        x.stride(0), o.stride(0),
        conv_state_pool.stride(0), state_indices.stride(0),
        C, BC=BC, K=K,
        HAS_BIAS=has_bias,
        ACT=activation is not None,
        ROUND_ACT=round_before_act,
        active_rows=active_rows,
        num_warps=1, num_stages=2,
    )
    return o


@triton.jit
def _varlen_causal_conv1d_kernel(
    x_ptr,                # [total, C] 打包 token 流
    y_ptr,                # [total, C]
    s_ptr,                # [N, C, K-1] 各序列的头部状态(fresh 序列为 0)
    cu_ptr,               # [N+1] 每序列 token 偏移
    w_ptr,                # [C, K]
    b_ptr,
    stride_s_n,
    stride_x_t,
    stride_y_t,
    C,
    BC: tl.constexpr,
    BT: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,
    ROUND_ACT: tl.constexpr,
):
    i_n = tl.program_id(0)
    i_c = tl.program_id(1)
    i_t = tl.program_id(2)
    start = tl.load(cu_ptr + i_n)
    end = tl.load(cu_ptr + i_n + 1)
    t0 = start + i_t * BT
    if t0 >= end:
        return
    c = i_c * BC + tl.arange(0, BC)
    mask_c = c < C
    t = tl.arange(0, BT)
    mask_t = t0 + t < end

    acc = tl.zeros([BT, BC], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    for j in tl.static_range(K):
        a = (t0 - (K - 1) + j + t).to(tl.int64)    # 该窗口列对应的绝对 token 下标
        from_x = a >= start
        xv = tl.load(x_ptr + a[:, None] * stride_x_t + c[None, :],
                     mask=(from_x & mask_t)[:, None] & mask_c[None, :],
                     other=0.0).to(tl.float32)
        sc = a - start + (K - 1)                   # 落在状态里的列号
        sv = tl.load(s_ptr + i_n * stride_s_n + c[None, :] * (K - 1) + sc[:, None],
                     mask=((~from_x) & (sc >= 0) & (sc < K - 1))[:, None] & mask_c[None, :],
                     other=0.0).to(tl.float32)
        v = tl.where(from_x[:, None], xv, sv)
        wj = tl.load(w_ptr + c * K + j, mask=mask_c, other=0.0).to(tl.float32)
        acc += v * wj[None, :]
    if ACT:
        if ROUND_ACT:
            acc = acc.to(y_ptr.dtype.element_ty).to(tl.float32)
        acc = acc / (1.0 + tl.exp(-acc))
    ta = (t0 + t).to(tl.int64)
    tl.store(y_ptr + ta[:, None] * stride_y_t + c[None, :],
             acc.to(y_ptr.dtype.element_ty),
             mask=mask_t[:, None] & mask_c[None, :])


def varlen_causal_conv1d(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    max_len: int | None = None,
    round_before_act: bool = True,
) -> torch.Tensor:
    """prefill:打包变长 token 流一次卷完,返回 [total, C]。

    states [N, C, K-1] 是本段之前已消费 token 的尾部(fresh 序列传零),等价于
    旧实现里 cat([conv_state, x]) 再 F.conv1d 的语义。max_len 已知时传入可省
    一次 GPU->CPU 同步。
    """
    total, C = x.shape
    N = cu_seqlens.numel() - 1
    K = weight.shape[-1]
    assert states.shape == (N, C, K - 1) and states.is_contiguous()
    assert x.stride(-1) == 1
    has_bias = bias is not None
    if bias is None:
        bias = x  # HAS_BIAS=False: pointer is never read
    y = torch.empty((total, C), dtype=x.dtype, device=x.device)
    if max_len is None:
        max_len = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    # BT=8 measured ~1.55x faster than BT=16 on NemoChonk's 16896-channel,
    # 3584-token prefill shape (the 16-row tile halves persistent occupancy).
    BC, BT = 128, 8
    _varlen_causal_conv1d_kernel[(N, triton.cdiv(C, BC), triton.cdiv(max_len, BT))](
        x, y, states, cu_seqlens, weight, bias,
        states.stride(0), x.stride(0), y.stride(0),
        C, BC=BC, BT=BT, K=K,
        HAS_BIAS=has_bias,
        ACT=activation is not None,
        ROUND_ACT=round_before_act,
        num_warps=4, num_stages=2,
    )
    return y

@triton.jit
def _varlen_causal_conv1d_pool_kernel(
    x_ptr, y_ptr, pool_ptr, slots_ptr, cu_q_ptr, cu_k_ptr, w_ptr, b_ptr,
    stride_pool_slot, stride_slots, stride_x_t, stride_y_t,
    C,
    BC: tl.constexpr, BT: tl.constexpr, K: tl.constexpr,
    HAS_BIAS: tl.constexpr, ACT: tl.constexpr, ROUND_ACT: tl.constexpr,
):
    """Pool-backed varlen causal conv for decode verification.

    Reads the prefix state directly from the linear-state page for each
    sequence's slot (no gather/where/zero-fill materialization) and can write
    directly into the verify capture buffer.
    """
    i_n = tl.program_id(0)
    i_c = tl.program_id(1)
    i_t = tl.program_id(2)
    start = tl.load(cu_q_ptr + i_n)
    end = tl.load(cu_q_ptr + i_n + 1)
    t0 = start + i_t * BT
    if t0 >= end:
        return
    q_len = end - start
    k_len = (tl.load(cu_k_ptr + i_n + 1).to(tl.int64)
             - tl.load(cu_k_ptr + i_n).to(tl.int64))
    has_prefix = k_len > q_len
    slot = tl.where(
        has_prefix, tl.load(slots_ptr + i_n.to(tl.int64) * stride_slots), 0
    ).to(tl.int64)
    c = i_c * BC + tl.arange(0, BC)
    mask_c = c < C
    t = tl.arange(0, BT)
    mask_t = t0 + t < end
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    for j in tl.static_range(K):
        a = (t0 - (K - 1) + j + t).to(tl.int64)
        from_x = a >= start
        xv = tl.load(
            x_ptr + a[:, None] * stride_x_t + c[None, :],
            mask=(from_x & mask_t)[:, None] & mask_c[None, :], other=0.0,
        ).to(tl.float32)
        sc = a - start + (K - 1)
        sv = tl.load(
            pool_ptr + slot * stride_pool_slot
            + c[None, :] * (K - 1) + sc[:, None],
            mask=(has_prefix & (~from_x) & (sc >= 0) & (sc < K - 1))[:, None]
                 & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)
        v = tl.where(from_x[:, None], xv, sv)
        wj = tl.load(w_ptr + c * K + j, mask=mask_c, other=0.0).to(tl.float32)
        acc += v * wj[None, :]
    if ACT:
        if ROUND_ACT:
            acc = acc.to(y_ptr.dtype.element_ty).to(tl.float32)
        acc = acc / (1.0 + tl.exp(-acc))
    ta = (t0 + t).to(tl.int64)
    tl.store(y_ptr + ta[:, None] * stride_y_t + c[None, :],
             acc.to(y_ptr.dtype.element_ty),
             mask=mask_t[:, None] & mask_c[None, :])


def varlen_causal_conv1d_pool(
    x: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    conv_pool: torch.Tensor,
    slots: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    max_len: int | None = None,
    round_before_act: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verify-path varlen conv reading prefix state from the state pool."""
    total, C = x.shape
    N = cu_seqlens_q.numel() - 1
    K = weight.shape[-1]
    assert conv_pool.dtype == x.dtype and conv_pool.stride(1) == K - 1
    assert conv_pool.stride(2) == 1
    assert slots.shape[0] == N
    has_bias = bias is not None
    if bias is None:
        bias = x
    if out is None:
        y = torch.empty((total, C), dtype=x.dtype, device=x.device)
    else:
        assert out.shape == (total, C) and out.dtype == x.dtype
        assert out.stride(-1) == 1
        y = out
    if max_len is None:
        max_len = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
    BC = 128
    BT = 4 if max_len <= 4 else 8
    _varlen_causal_conv1d_pool_kernel[
        (N, triton.cdiv(C, BC), triton.cdiv(max_len, BT))](
        x, y, conv_pool, slots, cu_seqlens_q, cu_seqlens_k, weight, bias,
        conv_pool.stride(0), slots.stride(0), x.stride(0), y.stride(0),
        C, BC=BC, BT=BT, K=K,
        HAS_BIAS=has_bias,
        ACT=activation is not None,
        ROUND_ACT=round_before_act,
        num_warps=4, num_stages=2)
    return y


@triton.jit
def _varlen_conv_state_update_kernel(
    x_ptr, stride_x_t,
    cu_ptr,
    state_in_ptr, stride_sn,
    slots_ptr,
    pool_ptr, stride_pool_slot,
    C,
    BC: tl.constexpr,
    L: tl.constexpr,
):
    """Write each sequence's new conv state (last ``L`` inputs, or old state
    columns before its start) into the state pool slot, one launch for all
    sequences. Replaces the eager gather/where/scatter of ``_tail_conv_states``."""
    i_n = tl.program_id(0)
    i_c = tl.program_id(1)
    c = i_c * BC + tl.arange(0, BC)
    mask_c = c < C
    start = tl.load(cu_ptr + i_n).to(tl.int64)
    end = tl.load(cu_ptr + i_n + 1).to(tl.int64)
    slot = tl.load(slots_ptr + i_n).to(tl.int64)
    for j in tl.static_range(L):
        pos = end - L + j
        valid = pos >= start
        src_pos = tl.maximum(pos, start)
        new_v = tl.load(
            x_ptr + src_pos * stride_x_t + c, mask=mask_c & valid, other=0.0)
        col = tl.minimum(tl.maximum(pos - start + L, 0), L - 1).to(tl.int64)
        old_v = tl.load(
            state_in_ptr + i_n * stride_sn + c * L + col,
            mask=mask_c, other=0.0)
        val = tl.where(valid, new_v, old_v)
        tl.store(
            pool_ptr + slot * stride_pool_slot + c * L + j,
            val, mask=mask_c)


def varlen_conv_state_update(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    states_in: torch.Tensor,
    state_indices: torch.Tensor,
    pool: torch.Tensor,
) -> None:
    """Update conv state pool rows in place for every variable-length sequence."""
    total, C = x.shape
    L = states_in.shape[-1]
    N = cu_seqlens.numel() - 1
    assert states_in.shape == (N, C, L) and states_in.is_contiguous()
    assert pool.stride(1) == L and pool.stride(2) == 1
    BC = 128
    _varlen_conv_state_update_kernel[(N, triton.cdiv(C, BC))](
        x, x.stride(0),
        cu_seqlens,
        states_in, states_in.stride(0),
        state_indices,
        pool, pool.stride(0),
        C, BC=BC, L=L, num_warps=4)

@triton.jit
def _varlen_conv_qkv_l2norm_kernel(
    x_ptr, q_ptr, k_ptr, v_ptr,
    s_ptr, cu_ptr, w_ptr, b_ptr,
    stride_s_n, stride_x_t,
    q_dim, k_dim, v_dim, eps,
    C: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr, K: tl.constexpr,
    HAS_BIAS: tl.constexpr, ACT: tl.constexpr,
):
    """Prefill conv for GDN's packed q/k/v: computes the dilated conv (+silu)
    for one 128-channel head tile and writes contiguous q/k/v tensors directly,
    applying L2 normalization to q/k heads in-register (replaces separate
    conv + contiguity copies + two l2norm kernels + split views)."""
    i_n = tl.program_id(0)
    i_c = tl.program_id(1)
    i_t = tl.program_id(2)
    start = tl.load(cu_ptr + i_n)
    end = tl.load(cu_ptr + i_n + 1)
    t0 = start + i_t * BT
    if t0 >= end:
        return
    c = i_c * BC + tl.arange(0, BC)
    mask_c = c < C
    t = tl.arange(0, BT)
    mask_t = t0 + t < end

    acc = tl.zeros([BT, BC], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    for j in tl.static_range(K):
        a = (t0 - (K - 1) + j + t).to(tl.int64)
        from_x = a >= start
        xv = tl.load(
            x_ptr + a[:, None] * stride_x_t + c[None, :],
            mask=(from_x & mask_t)[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        sc = a - start + (K - 1)
        sv = tl.load(
            s_ptr + i_n * stride_s_n + c[None, :] * (K - 1) + sc[:, None],
            mask=((~from_x) & (sc >= 0) & (sc < K - 1))[:, None] & mask_c[None, :],
            other=0.0).to(tl.float32)
        v = tl.where(from_x[:, None], xv, sv)
        wj = tl.load(w_ptr + c * K + j, mask=mask_c, other=0.0).to(tl.float32)
        acc += v * wj[None, :]
    if ACT:
        acc = acc.to(q_ptr.dtype.element_ty).to(tl.float32)
        acc = acc * tl.sigmoid(acc)
    # Round to bf16 like the eager conv output, then L2-normalize q/k heads.
    x_bf = acc.to(q_ptr.dtype.element_ty).to(tl.float32)
    c0 = i_c * BC
    if c0 < q_dim:
        rstd = 1.0 / tl.sqrt(tl.sum(x_bf * x_bf, axis=1) + eps)
        y = (x_bf * rstd[:, None]).to(q_ptr.dtype.element_ty)
        ta = (t0 + t).to(tl.int64)
        tl.store(q_ptr + ta[:, None] * q_dim + c[None, :], y,
                 mask=mask_t[:, None] & mask_c[None, :])
    elif c0 < q_dim + k_dim:
        rstd = 1.0 / tl.sqrt(tl.sum(x_bf * x_bf, axis=1) + eps)
        y = (x_bf * rstd[:, None]).to(k_ptr.dtype.element_ty)
        cc = c - q_dim
        ta = (t0 + t).to(tl.int64)
        tl.store(k_ptr + ta[:, None] * k_dim + cc[None, :], y,
                 mask=mask_t[:, None] & mask_c[None, :])
    else:
        y = x_bf.to(v_ptr.dtype.element_ty)
        cc = c - q_dim - k_dim
        ta = (t0 + t).to(tl.int64)
        tl.store(v_ptr + ta[:, None] * v_dim + cc[None, :], y,
                 mask=mask_t[:, None] & mask_c[None, :])


@triton.jit
def _varlen_conv_qkv_l2norm_pool_kernel(
    x_ptr, q_ptr, k_ptr, v_ptr,
    pool_ptr, slots_ptr, cu_ptr, w_ptr, b_ptr,
    stride_pool_slot, stride_slots, stride_x_t,
    q_dim, k_dim, v_dim, eps,
    C: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr, K: tl.constexpr,
    HAS_BIAS: tl.constexpr, ACT: tl.constexpr,
):
    """Pool-backed variant of the qkv conv: reads the prefix state directly
    from the state page for ``slots[i_n]`` (no gather/where materialization)."""
    i_n = tl.program_id(0)
    i_c = tl.program_id(1)
    i_t = tl.program_id(2)
    start = tl.load(cu_ptr + i_n)
    end = tl.load(cu_ptr + i_n + 1)
    t0 = start + i_t * BT
    if t0 >= end:
        return
    slot = tl.load(slots_ptr + i_n.to(tl.int64) * stride_slots).to(tl.int64)
    c = i_c * BC + tl.arange(0, BC)
    mask_c = c < C
    t = tl.arange(0, BT)
    mask_t = t0 + t < end
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    for j in tl.static_range(K):
        a = (t0 - (K - 1) + j + t).to(tl.int64)
        from_x = a >= start
        xv = tl.load(
            x_ptr + a[:, None] * stride_x_t + c[None, :],
            mask=(from_x & mask_t)[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        sc = a - start + (K - 1)
        sv = tl.load(
            pool_ptr + slot * stride_pool_slot
            + c[None, :] * (K - 1) + sc[:, None],
            mask=((~from_x) & (sc >= 0) & (sc < K - 1))[:, None] & mask_c[None, :],
            other=0.0).to(tl.float32)
        v = tl.where(from_x[:, None], xv, sv)
        wj = tl.load(w_ptr + c * K + j, mask=mask_c, other=0.0).to(tl.float32)
        acc += v * wj[None, :]
    if ACT:
        acc = acc.to(q_ptr.dtype.element_ty).to(tl.float32)
        acc = acc * tl.sigmoid(acc)
    x_bf = acc.to(q_ptr.dtype.element_ty).to(tl.float32)
    c0 = i_c * BC
    if c0 < q_dim:
        rstd = 1.0 / tl.sqrt(tl.sum(x_bf * x_bf, axis=1) + eps)
        y = (x_bf * rstd[:, None]).to(q_ptr.dtype.element_ty)
        ta = (t0 + t).to(tl.int64)
        tl.store(q_ptr + ta[:, None] * q_dim + c[None, :], y,
                 mask=mask_t[:, None] & mask_c[None, :])
    elif c0 < q_dim + k_dim:
        rstd = 1.0 / tl.sqrt(tl.sum(x_bf * x_bf, axis=1) + eps)
        y = (x_bf * rstd[:, None]).to(k_ptr.dtype.element_ty)
        cc = c - q_dim
        ta = (t0 + t).to(tl.int64)
        tl.store(k_ptr + ta[:, None] * k_dim + cc[None, :], y,
                 mask=mask_t[:, None] & mask_c[None, :])
    else:
        y = x_bf.to(v_ptr.dtype.element_ty)
        cc = c - q_dim - k_dim
        ta = (t0 + t).to(tl.int64)
        tl.store(v_ptr + ta[:, None] * v_dim + cc[None, :], y,
                 mask=mask_t[:, None] & mask_c[None, :])


def varlen_causal_conv1d_qkv_l2norm_pool(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    conv_pool: torch.Tensor,
    slots: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    eps: float = 1e-6,
    max_len: int | None = None,
):
    """varlen conv qkv + L2 norm, reading prefix states from a page pool."""
    total, C = x.shape
    assert C == q_dim + k_dim + v_dim
    assert q_dim % 128 == 0 and k_dim % 128 == 0 and v_dim % 128 == 0
    N = cu_seqlens.numel() - 1
    K = weight.shape[-1]
    assert conv_pool.dtype == x.dtype and conv_pool.stride(1) == K - 1
    assert conv_pool.stride(2) == 1
    assert slots.shape[0] == N
    has_bias = bias is not None
    if bias is None:
        bias = x  # HAS_BIAS=False: pointer is never read
    q_out = torch.empty((total, q_dim), dtype=x.dtype, device=x.device)
    k_out = torch.empty((total, k_dim), dtype=x.dtype, device=x.device)
    v_out = torch.empty((total, v_dim), dtype=x.dtype, device=x.device)
    if max_len is None:
        max_len = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    BC, BT = 128, 16
    _varlen_conv_qkv_l2norm_pool_kernel[
        (N, triton.cdiv(C, BC), triton.cdiv(max_len, BT))](
        x, q_out, k_out, v_out,
        conv_pool, slots, cu_seqlens, weight, bias,
        conv_pool.stride(0), slots.stride(0), x.stride(0),
        q_dim, k_dim, v_dim, eps,
        C=C, BC=BC, BT=BT, K=K,
        HAS_BIAS=has_bias, ACT=activation is not None,
        num_warps=4, num_stages=2)
    return q_out, k_out, v_out


def varlen_causal_conv1d_qkv_l2norm(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    eps: float = 1e-6,
    max_len: int | None = None,
):
    total, C = x.shape
    assert C == q_dim + k_dim + v_dim
    assert q_dim % 128 == 0 and k_dim % 128 == 0 and v_dim % 128 == 0
    N = cu_seqlens.numel() - 1
    K = weight.shape[-1]
    assert states.shape == (N, C, K - 1) and states.is_contiguous()
    has_bias = bias is not None
    if bias is None:
        bias = x  # HAS_BIAS=False: pointer is never read
    q_out = torch.empty((total, q_dim), dtype=x.dtype, device=x.device)
    k_out = torch.empty((total, k_dim), dtype=x.dtype, device=x.device)
    v_out = torch.empty((total, v_dim), dtype=x.dtype, device=x.device)
    if max_len is None:
        max_len = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    BC, BT = 128, 16
    _varlen_conv_qkv_l2norm_kernel[
        (N, triton.cdiv(C, BC), triton.cdiv(max_len, BT))
    ](
        x, q_out, k_out, v_out, states, cu_seqlens, weight, bias,
        states.stride(0), x.stride(0),
        q_dim, k_dim, v_dim, eps,
        C=C, BC=BC, BT=BT, K=K,
        HAS_BIAS=has_bias, ACT=activation is not None,
        num_warps=4, num_stages=2)
    return q_out, k_out, v_out


@triton.jit
def _conv_state_repair_kernel(
    mixed_ptr, state_ptr, slots_ptr, counts_ptr,
    stride_mixed_row, stride_state_slot, stride_idx,
    W,
    C: tl.constexpr, L: tl.constexpr,
    BC: tl.constexpr,
):
    """Write conv state after ``counts[seq]`` accepted raw-mixed rows."""
    s = tl.program_id(0).to(tl.int64)
    i_c = tl.program_id(1)
    c = i_c * BC + tl.arange(0, BC)
    mask = c < C
    n = tl.load(counts_ptr + s).to(tl.int32)
    slot = tl.load(slots_ptr + s * stride_idx).to(tl.int64)
    p_state = state_ptr + slot * stride_state_slot + c * L
    for j in tl.static_range(L):
        idx = n + j
        if idx < L:
            val = tl.load(p_state + idx, mask=mask, other=0.0)
        else:
            row = idx - L
            val = tl.load(
                mixed_ptr + (s * W + row) * stride_mixed_row + c,
                mask=mask, other=0.0)
        tl.store(p_state + j, val, mask=mask)


def conv_state_repair(
    mixed_rows: torch.Tensor,
    state_pool: torch.Tensor,
    slots: torch.Tensor,
    accept_counts: torch.Tensor,
    *,
    kernel_size: int,
    sequence_width: int,
) -> None:
    """Restore the conv state pool to the accepted verification prefix.

    ``mixed_rows`` is the captured raw q/k/v projection ``[B*W, C]``. The
    conv state holds the last ``kernel_size - 1`` raw inputs.
    """
    C = mixed_rows.shape[1]
    B = slots.shape[0]
    W = sequence_width
    L = kernel_size - 1
    assert mixed_rows.shape[0] >= B * W
    if not (HAS_TRITON and mixed_rows.is_cuda):
        counts = accept_counts.tolist()
        for s in range(B):
            n = int(counts[s])
            slot = int(slots[s].item())
            for c in range(C):
                if n >= L:
                    vals = mixed_rows[s * W + n - L:s * W + n, c].clone()
                else:
                    old = state_pool[slot, c, L - n:L].clone() if n > 0 else \
                        state_pool[slot, c, :L].clone()
                    vals = torch.cat((old, mixed_rows[s * W:s * W + n, c]), 0)
                state_pool[slot, c, :L] = vals
        return
    assert mixed_rows.stride(-1) == 1 and mixed_rows.shape[1] == C
    BC = 128
    _conv_state_repair_kernel[(B, triton.cdiv(C, BC))](
        mixed_rows, state_pool, slots, accept_counts,
        mixed_rows.stride(0), state_pool.stride(0), slots.stride(0),
        W,
        C=C, L=L, BC=BC, num_warps=4)


@triton.jit
def _conv_state_repair_multi_kernel(
    mixed_ptr, pool_ptrs_ptr, slots_ptr, groups_ptr, counts_ptr,
    mixed_layer_stride, mixed_row_stride,
    stride_state_slot, stride_slot0, stride_slot1,
    W,
    C: tl.constexpr, L: tl.constexpr, BC: tl.constexpr,
    BLOCKS_C: tl.constexpr,
):
    """Multi-layer conv state repair (one launch for all GDP layers)."""
    s = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    layer = pid // BLOCKS_C
    i_c = pid - layer * BLOCKS_C
    c = i_c * BC + tl.arange(0, BC)
    mask = c < C
    n = tl.load(counts_ptr + s).to(tl.int32)
    group = tl.load(groups_ptr + layer).to(tl.int64)
    slot = tl.load(slots_ptr + s * stride_slot0 + group * stride_slot1).to(tl.int64)
    base = tl.load(pool_ptrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    p_state = base + slot * stride_state_slot + c * L
    mixed_base = mixed_ptr + layer.to(tl.int64) * mixed_layer_stride + s * W * mixed_row_stride
    for j in tl.static_range(L):
        idx = n + j
        if idx < L:
            val = tl.load(p_state + idx, mask=mask, other=0.0)
        else:
            row = idx - L
            val = tl.load(mixed_base + row * mixed_row_stride + c, mask=mask, other=0.0)
        tl.store(p_state + j, val, mask=mask)


def conv_state_repair_multi(
    mixed_buf: torch.Tensor,
    conv_dim: int,
    pool_ptrs: torch.Tensor,
    slot_ids: torch.Tensor,
    state_groups: torch.Tensor,
    accept_counts: torch.Tensor,
    *,
    pool_stride_slot: int,
    kernel_size: int,
    sequence_width: int,
    layer_count: int,
) -> None:
    """Repair conv state for all layers in one launch from capture buffers."""
    B = slot_ids.shape[0]
    if B == 0 or layer_count == 0:
        return
    L = kernel_size - 1
    BC = 128
    blocks_c = triton.cdiv(conv_dim, BC)
    _conv_state_repair_multi_kernel[(B, layer_count * blocks_c)](
        mixed_buf, pool_ptrs, slot_ids, state_groups, accept_counts,
        mixed_buf.stride(0), mixed_buf.stride(1),
        pool_stride_slot, slot_ids.stride(0), slot_ids.stride(1),
        sequence_width,
        C=conv_dim, L=L, BC=BC, BLOCKS_C=blocks_c,
        num_warps=4)
