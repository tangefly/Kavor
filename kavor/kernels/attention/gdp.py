"""Gated DeltaProduct (GDP) linear-attention kernels for NemoChonk (Mistral Large 5).

GDP applies ``num_householder`` delta-rule steps per token after one decay:
``g = -exp(A_log) * softplus(a + dt_bias)`` (log space), ``beta = sigmoid(b)``.
Keys/values/beta are projected per Householder step; the query and decay are per
token. The prefill path uses FLA's chunked gated delta product (Triton, runs on
SM80+); decode uses a small fused recurrent Triton kernel that updates the
fp32 state pool in place.

State layout is ``[heads, key_dim, value_dim]`` (the same orientation FLA and
Kavor's own GDN kernels use).
"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # CPU-only fallback
    triton = None
    tl = None
    HAS_TRITON = False

try:
    from fla.ops.gated_delta_product import chunk_gated_delta_product
    HAS_FLA_GDP = True
except Exception:  # pragma: no cover - optional dependency
    chunk_gated_delta_product = None
    HAS_FLA_GDP = False


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def compute_log_decay(a_log: torch.Tensor, decay_in: torch.Tensor,
                      dt_bias: torch.Tensor, lower_bound: float | None = None) -> torch.Tensor:
    """``-exp(A_log) * softplus(decay_in + dt_bias)`` in fp32, optionally clamped."""
    x = decay_in.float() + dt_bias.float()
    log_decay = -a_log.float().exp() * F.softplus(x)
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


def gdp_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    num_householder: int,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed chunked prefill.

    q: [T, H, K]; k: [T, H, n, K]; v: [T, H, n, V]; g: [T, H] fp32 log decay;
    beta: [T, H, n] (already sigmoid). Returns (out [T, H, V], final_state
    [num_seqs, H, K, V] fp32).
    """
    T, H, n, K = k.shape
    V = v.shape[-1]
    if not (HAS_FLA_GDP and q.is_cuda):
        return _torch_prefill(q, k, v, g, beta, initial_state, cu_seqlens, scale)
    q_f = q.unsqueeze(0).contiguous()                     # [1, T, H, K]
    k_f = k.transpose(1, 2).reshape(T * n, H, K).unsqueeze(0).contiguous()
    v_f = v.transpose(1, 2).reshape(T * n, H, V).unsqueeze(0).contiguous()
    beta_f = beta.transpose(1, 2).reshape(T * n, H).unsqueeze(0).float().contiguous()
    g_f = g.unsqueeze(0).float().contiguous()             # [1, T, H]
    cu = None if cu_seqlens is None else cu_seqlens.to(torch.long)
    out, final_state = chunk_gated_delta_product(
        q_f, k_f, v_f, g_f, beta_f,
        num_householder=n,
        scale=scale,
        initial_state=None if initial_state is None else initial_state.float().contiguous(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return out[0], final_state


def _torch_prefill(q, k, v, g, beta, initial_state, cu_seqlens, scale):
    """Pure-torch reference prefill (CPU / tests / fallback)."""
    T, H, n, K = k.shape
    V = v.shape[-1]
    device = q.device
    qf = l2norm(q).float() * scale
    kf = l2norm(k).float()
    vf = v.float()
    if cu_seqlens is None:
        starts = [0]
        ends = [T]
    else:
        cu = cu_seqlens.tolist()
        starts, ends = cu[:-1], cu[1:]
    outs = torch.zeros(T, H, V, dtype=torch.float32, device=device)
    final_states = []
    for si, (s, e) in enumerate(zip(starts, ends)):
        if initial_state is not None:
            state = initial_state[si].float().clone()
        else:
            state = torch.zeros(H, K, V, dtype=torch.float32, device=device)
        for t in range(s, e):
            state = state * g[t].float().exp()[:, None, None]
            for j in range(n):
                kj = kf[t, :, j]
                bj = beta[t, :, j].float()
                y = torch.einsum("hkv,hk->hv", state, kj)
                delta = bj[:, None] * (vf[t, :, j] - y)
                state = state + kj.unsqueeze(-1) * delta.unsqueeze(1)
            outs[t] = torch.einsum("hkv,hk->hv", state, qf[t])
        final_states.append(state)
    final_state = torch.stack(final_states, 0) if final_states else torch.empty(0, H, K, V, device=device)
    return outs.to(q.dtype), final_state


if HAS_TRITON:
    @triton.jit
    def _gdp_decode_kernel(
        q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
        state_ptr, state_indices_ptr, out_ptr,
        scale,
        stride_q_b, stride_k_b, stride_v_b,
        stride_g_b, stride_beta_b,
        stride_state_slot, stride_idx,
        H: tl.constexpr, N: tl.constexpr,
        K: tl.constexpr, V: tl.constexpr,
        BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        """One decode token per program: decay, N householder steps, q readout."""
        pid = tl.program_id(0).to(tl.int64)
        n = pid // H
        h = pid % H

        ok = tl.arange(0, BLOCK_K)
        ov = tl.arange(0, BLOCK_V)
        mk = ok < K
        mv = ov < V
        mkv = mk[:, None] & mv[None, :]

        # state [K, V] from the fp32 pool
        slot = tl.load(state_indices_ptr + n * stride_idx).to(tl.int64)
        p_state = state_ptr + slot * stride_state_slot + h * K * V
        state = tl.load(p_state + ok[:, None] * V + ov[None, :],
                        mask=mkv, other=0.0).to(tl.float32)

        # query
        q_base = q_ptr + n * stride_q_b + h * K
        qv = tl.load(q_base + ok, mask=mk, other=0.0).to(tl.float32)
        qv = qv * tl.rsqrt(tl.sum(qv * qv, axis=0) + 1e-6) * scale

        decay = tl.exp(tl.load(g_ptr + n * stride_g_b + h).to(tl.float32))
        state = state * decay

        for j in tl.static_range(N):
            k_base = k_ptr + n * stride_k_b + (h * N + j) * K
            kv = tl.load(k_base + ok, mask=mk, other=0.0).to(tl.float32)
            kv = kv * tl.rsqrt(tl.sum(kv * kv, axis=0) + 1e-6)
            v_base = v_ptr + n * stride_v_b + (h * N + j) * V
            vv = tl.load(v_base + ov, mask=mv, other=0.0).to(tl.float32)
            bj = tl.load(
                beta_ptr + n * stride_beta_b + h * N + j).to(tl.float32)
            # kv_mem[v] = sum_k state[k, v] * key[k]
            kv_mem = tl.sum(state * kv[:, None], axis=0)
            delta = bj * (vv - kv_mem)
            state = state + kv[:, None] * delta[None, :]

        outv = tl.sum(state * qv[:, None], axis=0)
        out_base = out_ptr + pid * V
        tl.store(out_base + ov, outv.to(out_ptr.dtype.element_ty), mask=mv)
        tl.store(p_state + ok[:, None] * V + ov[None, :], state, mask=mkv)


    @triton.jit
    def _gdp_decode_raw_kernel(
        q_ptr, k_ptr, v_ptr, decay_in_ptr, beta_logits_ptr,
        a_log_ptr, dt_bias_ptr,
        state_ptr, state_indices_ptr, out_ptr,
        scale, lower_bound,
        stride_q_b, stride_k_b, stride_v_b,
        stride_din_b, stride_beta_b,
        stride_state_slot, stride_idx,
        H: tl.constexpr, N: tl.constexpr,
        K: tl.constexpr, V: tl.constexpr,
        BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        HAS_LOWER: tl.constexpr,
    ):
        """Decode without materializing decay/beta: reads bf16 projections."""
        pid = tl.program_id(0).to(tl.int64)
        n = pid // H
        h = pid % H

        ok = tl.arange(0, BLOCK_K)
        ov = tl.arange(0, BLOCK_V)
        mk = ok < K
        mv = ov < V
        mkv = mk[:, None] & mv[None, :]

        slot = tl.load(state_indices_ptr + n * stride_idx).to(tl.int64)
        p_state = state_ptr + slot * stride_state_slot + h * K * V
        state = tl.load(p_state + ok[:, None] * V + ov[None, :],
                        mask=mkv, other=0.0).to(tl.float32)

        q_base = q_ptr + n * stride_q_b + h * K
        qv = tl.load(q_base + ok, mask=mk, other=0.0).to(tl.float32)
        qv = qv * tl.rsqrt(tl.sum(qv * qv, axis=0) + 1e-6) * scale

        din = tl.load(decay_in_ptr + n * stride_din_b + h).to(tl.float32)
        dtb = tl.load(dt_bias_ptr + h).to(tl.float32)
        alog = tl.load(a_log_ptr + h).to(tl.float32)
        x = din + dtb
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        log_decay = -tl.exp(alog) * sp
        if HAS_LOWER:
            log_decay = tl.maximum(log_decay, lower_bound)
        decay = tl.exp(log_decay)
        state = state * decay

        beta_base = beta_logits_ptr + n * stride_beta_b + h * N
        for j in tl.static_range(N):
            k_base = k_ptr + n * stride_k_b + (h * N + j) * K
            kv = tl.load(k_base + ok, mask=mk, other=0.0).to(tl.float32)
            kv = kv * tl.rsqrt(tl.sum(kv * kv, axis=0) + 1e-6)
            v_base = v_ptr + n * stride_v_b + (h * N + j) * V
            vv = tl.load(v_base + ov, mask=mv, other=0.0).to(tl.float32)
            blog = tl.load(beta_base + j).to(tl.float32)
            bj = 1.0 / (1.0 + tl.exp(-blog))
            kv_mem = tl.sum(state * kv[:, None], axis=0)
            delta = bj * (vv - kv_mem)
            state = state + kv[:, None] * delta[None, :]

        outv = tl.sum(state * qv[:, None], axis=0)
        out_base = out_ptr + pid * V
        tl.store(out_base + ov, outv.to(out_ptr.dtype.element_ty), mask=mv)
        tl.store(p_state + ok[:, None] * V + ov[None, :], state, mask=mkv)



def gdp_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Single-token decode updating ``state_pool`` in place.

    q: [B, H, K]; k: [B, H, n, K]; v: [B, H, n, V]; g: [B, H] log decay;
    beta: [B, H, n] sigmoid; state_pool: [..., H, K, V] fp32 strided view.
    """
    B, H, n, K = k.shape
    V = v.shape[-1]
    if not (HAS_TRITON and q.is_cuda):
        return _torch_decode(q, k, v, g, beta, state_pool, state_indices, scale)
    out = torch.empty(B, H, V, dtype=q.dtype, device=q.device)
    if B == 0:
        return out
    if state_pool.stride()[-3:] != (K * V, V, 1):
        raise ValueError(f"state pool must be contiguous per slot [H,K,V], got {state_pool.stride()}")
    if state_indices.ndim != 1 or state_indices.shape[0] != B:
        raise ValueError(f"state_indices must be [B], got {state_indices.shape}")
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    _gdp_decode_kernel[(B * H,)](
        q, k, v, g, beta,
        state_pool, state_indices, out,
        scale,
        q.stride(0), k.stride(0), v.stride(0),
        g.stride(0), beta.stride(0),
        state_pool.stride(0), state_indices.stride(0),
        H=H, N=n, K=K, V=V, BLOCK_K=BK, BLOCK_V=BV,
        num_warps=4, num_stages=2,
    )
    return out


def gdp_decode_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_in: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Single-token decode fusing decay/beta projection post-processing.

    q: [B, H, K]; k: [B, H, n, K]; v: [B, H, n, V];
    decay_in: [B, H] bf16 projection output; beta_logits: [B, H, n] bf16;
    a_log/dt_bias: [H] fp32; state_pool [..., H, K, V] fp32 strided view.
    """
    B, H, n, K = k.shape
    V = v.shape[-1]
    if not (HAS_TRITON and q.is_cuda):
        g = compute_log_decay(a_log, decay_in, dt_bias, lower_bound)
        beta = torch.sigmoid(beta_logits.float())
        return _torch_decode(q, k, v, g, beta, state_pool, state_indices, scale)
    out = torch.empty(B, H, V, dtype=q.dtype, device=q.device)
    if B == 0:
        return out
    if state_pool.stride()[-3:] != (K * V, V, 1):
        raise ValueError(f"state pool must be contiguous per slot [H,K,V], got {state_pool.stride()}")
    if state_indices.ndim != 1 or state_indices.shape[0] != B:
        raise ValueError(f"state_indices must be [B], got {state_indices.shape}")
    if beta_logits.stride(-1) != 1 or beta_logits.stride(-2) != n:
        beta_logits = beta_logits.contiguous()
    if decay_in.stride(-1) != 1:
        decay_in = decay_in.contiguous()
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    _gdp_decode_raw_kernel[(B * H,)](
        q, k, v, decay_in, beta_logits, a_log, dt_bias,
        state_pool, state_indices, out,
        scale, float(lower_bound) if lower_bound is not None else 0.0,
        q.stride(0), k.stride(0), v.stride(0),
        decay_in.stride(0), beta_logits.stride(0),
        state_pool.stride(0), state_indices.stride(0),
        H=H, N=n, K=K, V=V, BLOCK_K=BK, BLOCK_V=BV,
        HAS_LOWER=lower_bound is not None,
        num_warps=4, num_stages=2,
    )
    return out


def _torch_decode(q, k, v, g, beta, state_pool, state_indices, scale):
    B, H, n, K = k.shape
    V = v.shape[-1]
    qf = l2norm(q).float() * scale
    kf = l2norm(k).float()
    vf = v.float()
    out = torch.empty(B, H, V, dtype=q.dtype, device=q.device)
    for b in range(B):
        idx = int(state_indices[b].item())
        state = state_pool[idx].float().clone()  # [H, K, V]
        state = state * g[b].float().exp()[:, None, None]
        for j in range(n):
            kj = kf[b, :, j]
            delta = beta[b, :, j].float()[:, None] * (
                vf[b, :, j] - torch.einsum("hkv,hk->hv", state, kj))
            state = state + kj.unsqueeze(-1) * delta.unsqueeze(1)
        out[b] = torch.einsum("hkv,hk->hv", state, qf[b]).to(q.dtype)
        state_pool[idx] = state
    return out
