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
    from fla.ops.gated_delta_product.chunk import chunk_gated_delta_product_fwd
    from fla.modules.l2norm import l2norm_fwd
    HAS_FLA_GDP = True
except Exception:  # pragma: no cover - optional dependency
    chunk_gated_delta_product = None
    chunk_gated_delta_product_fwd = None
    l2norm_fwd = None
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
    chunk_indices: torch.Tensor | None = None,
    chunk_indices_dp: torch.Tensor | None = None,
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
    init = None if initial_state is None else initial_state.float().contiguous()
    if (chunk_indices is not None and chunk_indices_dp is not None
            and chunk_gated_delta_product_fwd is not None):
        # Replicate ChunkGatedDeltaProductFunction.forward for inference with
        # precomputed chunk index tables.  The stock wrapper rebuilds a CPU
        # index tensor (cu_seqlens * num_householder is a fresh object, so its
        # tensor_cache misses) and copies it H2D every layer, dragging the
        # whole GPU pipeline to a stop 32 times per prefill chunk.
        q_f, _ = l2norm_fwd(q_f)
        k_f, _ = l2norm_fwd(k_f)
        _, _, o, _, final_state, _ = chunk_gated_delta_product_fwd(
            q=q_f, k=k_f, v=v_f, g=g_f, beta=beta_f, scale=scale,
            cu_seqlens=cu, initial_state=init, output_final_state=True,
            num_householder=n, chunk_indices=chunk_indices,
            chunk_indices_dp=chunk_indices_dp)
        return o[0], final_state
    out, final_state = chunk_gated_delta_product(
        q_f, k_f, v_f, g_f, beta_f,
        num_householder=n,
        scale=scale,
        initial_state=init,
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
        active_rows=None,
    ):
        """Decode without materializing decay/beta: reads bf16 projections."""
        pid = tl.program_id(0).to(tl.int64)
        n = pid // H
        h = pid % H

        ok = tl.arange(0, BLOCK_K)
        ov = tl.arange(0, BLOCK_V)
        mk = ok < K
        mv = ov < V
        if active_rows is not None:
            if tl.load(active_rows + n) <= 0:
                tl.store(out_ptr + pid * V + ov, 0.0, mask=mv)
                return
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

    @triton.jit
    def _gdp_prefill_recurrent_kernel(
        q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
        state_ptr, state_indices_ptr, cu_q_ptr, cu_k_ptr, out_ptr,
        scale,
        stride_q_t, stride_k_t, stride_v_t,
        stride_g_t, stride_beta_t,
        stride_state_slot, stride_idx, stride_out_t,
        H: tl.constexpr, N: tl.constexpr,
        K: tl.constexpr, V: tl.constexpr,
        BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        WRITE_STATE: tl.constexpr, STORE_OUT: tl.constexpr,
    ):
        """Small-W packed prefill using the recurrent row update.

        FLA's chunk kernel has a large fixed cost for 1-8 token verification
        suffixes; one program per (sequence, head) keeps the state in registers
        and walks the suffix tokens, optionally skipping the state write for
        speculative verification (the accepted prefix is replayed later).
        """
        seq = tl.program_id(0)
        h = tl.program_id(1)
        ok = tl.arange(0, BLOCK_K)
        ov = tl.arange(0, BLOCK_V)
        mk = ok < K
        mv = ov < V
        mkv = mk[:, None] & mv[None, :]

        start = tl.load(cu_q_ptr + seq).to(tl.int64)
        end = tl.load(cu_q_ptr + seq + 1).to(tl.int64)
        q_len = end - start
        k_len = (tl.load(cu_k_ptr + seq + 1).to(tl.int64)
                 - tl.load(cu_k_ptr + seq).to(tl.int64))
        has_prefix = k_len > q_len
        slot = tl.load(state_indices_ptr + seq * stride_idx).to(tl.int64)
        p_state = state_ptr + slot * stride_state_slot + h * K * V
        if has_prefix:
            state = tl.load(p_state + ok[:, None] * V + ov[None, :],
                            mask=mkv, other=0.0).to(tl.float32)
        else:
            state = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)

        for t in range(start, end):
            g = tl.load(g_ptr + t * stride_g_t + h).to(tl.float32)
            state = state * tl.exp(g)
            beta_base = beta_ptr + t * stride_beta_t + h * N
            for j in tl.static_range(N):
                k_base = k_ptr + t * stride_k_t + (h * N + j) * K
                kv = tl.load(k_base + ok, mask=mk, other=0.0).to(tl.float32)
                kv = kv * tl.rsqrt(tl.sum(kv * kv, axis=0) + 1e-6)
                v_base = v_ptr + t * stride_v_t + (h * N + j) * V
                vv = tl.load(v_base + ov, mask=mv, other=0.0).to(tl.float32)
                bj = tl.load(beta_base + j).to(tl.float32)
                kv_mem = tl.sum(state * kv[:, None], axis=0)
                delta = bj * (vv - kv_mem)
                state = state + kv[:, None] * delta[None, :]

            if STORE_OUT:
                q_base = q_ptr + t * stride_q_t + h * K
                qv = tl.load(q_base + ok, mask=mk, other=0.0).to(tl.float32)
                qv = qv * tl.rsqrt(tl.sum(qv * qv, axis=0) + 1e-6) * scale
                outv = tl.sum(state * qv[:, None], axis=0)
                tl.store(
                    out_ptr + t * stride_out_t + h * V + ov,
                    outv.to(out_ptr.dtype.element_ty), mask=mv)
        if WRITE_STATE:
            tl.store(p_state + ok[:, None] * V + ov[None, :], state, mask=mkv)


def gdp_prefill_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float,
    write_state: bool = True,
    store_out: bool = True,
) -> torch.Tensor:
    """Recurrent packed prefill for short suffixes (verify / repair / tiny prompts).

    q: [T, H, K]; k: [T, H, n, K]; v: [T, H, n, V]; g: [T, H] log-decay fp32;
    beta: [T, H, n] sigmoid fp32. State pool is updated only when write_state.
    """
    T, H, n, K = k.shape
    V = v.shape[-1]
    device = q.device
    out = torch.empty((T, H, V), dtype=q.dtype, device=device)
    if T == 0:
        return out
    if not (HAS_TRITON and q.is_cuda):
        cu_q = cu_seqlens_q.tolist()
        cu_k = cu_seqlens_k.tolist()
        qf = l2norm(q).float() * scale
        kf = l2norm(k).float()
        vf = v.float()
        for s in range(len(cu_q) - 1):
            q_start, q_end = cu_q[s], cu_q[s + 1]
            has_prefix = (cu_k[s + 1] - cu_k[s]) > (q_end - q_start)
            slot = int(state_indices[s].item())
            state = (state_pool[slot].float().clone() if has_prefix
                     else torch.zeros(H, K, V, dtype=torch.float32, device=device))
            for t in range(q_start, q_end):
                state = state * g[t].float().exp()[:, None, None]
                for j in range(n):
                    kj = kf[t, :, j]
                    delta = beta[t, :, j].float()[:, None] * (
                        vf[t, :, j] - torch.einsum("hkv,hk->hv", state, kj))
                    state = state + kj.unsqueeze(-1) * delta.unsqueeze(1)
                if store_out:
                    out[t] = torch.einsum("hkv,hk->hv", state, qf[t]).to(q.dtype)
            if write_state:
                state_pool[slot] = state
        return out

    assert state_pool.stride()[-3:] == (K * V, V, 1)
    assert g.stride(-1) == 1
    if beta.stride(-1) != 1 or beta.stride(-2) != n:
        beta = beta.contiguous()
    if beta.dtype != torch.float32:
        beta = beta.float()
    if g.dtype != torch.float32:
        g = g.float()
    num_seqs = cu_seqlens_q.numel() - 1
    if num_seqs == 0:
        return out
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    _gdp_prefill_recurrent_kernel[(int(num_seqs), H)](
        q, k, v, g, beta,
        state_pool, state_indices, cu_seqlens_q, cu_seqlens_k, out,
        scale,
        q.stride(0), k.stride(0), v.stride(0),
        g.stride(0), beta.stride(0),
        state_pool.stride(0), state_indices.stride(0), H * V,
        H=H, N=n, K=K, V=V, BLOCK_K=BK, BLOCK_V=BV,
        WRITE_STATE=write_state,
        STORE_OUT=store_out,
        num_warps=4, num_stages=2,
    )
    return out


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
    *,
    active_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-token decode fusing decay/beta projection post-processing.

    q: [B, H, K]; k: [B, H, n, K]; v: [B, H, n, V];
    decay_in: [B, H] bf16 projection output; beta_logits: [B, H, n] bf16;
    a_log/dt_bias: [H] fp32; state_pool [..., H, K, V] fp32 strided view.
    Nonpositive entries in active_rows mark padding, with zero output and
    no state update.
    """
    B, H, n, K = k.shape
    V = v.shape[-1]
    if not (HAS_TRITON and q.is_cuda):
        g = compute_log_decay(a_log, decay_in, dt_bias, lower_bound)
        beta = torch.sigmoid(beta_logits.float())
        if active_rows is not None:
            active = active_rows > 0
            out = q.new_zeros((B, H, V))
            out[active] = _torch_decode(q[active], k[active], v[active], g[active],
                                        beta[active], state_pool, state_indices[active], scale)
            return out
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
    if active_rows is not None:
        active_rows = active_rows.contiguous()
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
        active_rows=active_rows,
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



@triton.jit
def _gdp_g_beta_kernel(
    beta_in_ptr, decay_in_ptr, a_log_ptr, dt_bias_ptr,
    g_out_ptr, beta_out_ptr,
    stride_beta_in_t, stride_decay_t,
    H: tl.constexpr, N: tl.constexpr,
    HAS_LOWER: tl.constexpr, lower_bound,
):
    """Compute verify g (log-decay) and beta (sigmoid) into capture buffers."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    x = tl.load(decay_in_ptr + t * stride_decay_t + h).to(tl.float32) \
        + tl.load(dt_bias_ptr + h).to(tl.float32)
    ex = tl.extra.cuda.libdevice.exp(x)
    sp = tl.where(x > 20.0, x, tl.extra.cuda.libdevice.log1p(ex))
    g = -tl.extra.cuda.libdevice.exp(
        tl.load(a_log_ptr + h).to(tl.float32)) * sp
    if HAS_LOWER:
        g = tl.maximum(g, lower_bound)
    tl.store(g_out_ptr + t * H + h, g)
    beta_row = beta_in_ptr + t * stride_beta_in_t + h * N
    out_row = beta_out_ptr + t * (H * N) + h * N
    for j in tl.static_range(N):
        bv = tl.math.div_rn(
            1.0, 1.0 + tl.extra.cuda.libdevice.exp(
                -tl.load(beta_row + j).to(tl.float32)))
        tl.store(out_row + j, bv)


def gdp_verify_g_beta(
    decay_in: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    g_out: torch.Tensor,
    beta_out: torch.Tensor,
) -> None:
    """Compute verify g/beta directly into the capture buffers (fp32)."""
    T, H, N = beta_logits.shape
    if T == 0:
        return
    assert g_out.shape == (T, H) and beta_out.shape == (T, H * N)
    _gdp_g_beta_kernel[(T, H)](
        beta_logits, decay_in, a_log, dt_bias, g_out, beta_out,
        beta_logits.stride(0), decay_in.stride(0),
        H=H, N=N,
        HAS_LOWER=lower_bound is not None,
        lower_bound=float(lower_bound) if lower_bound is not None else 0.0,
        num_warps=1)


@triton.jit
def _gdp_state_replay_kernel(
    qkv_ptr, g_ptr, beta_ptr,
    state_ptr, slots_ptr, counts_ptr,
    q_dim, k_dim,
    stride_row, stride_g, stride_beta,
    stride_state_slot, stride_idx,
    W,
    H: tl.constexpr, N: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Replay accepted post-conv q/k/v rows into the recurrent state pool."""
    seq = tl.program_id(0)
    h = tl.program_id(1)
    ok = tl.arange(0, BLOCK_K)
    ov = tl.arange(0, BLOCK_V)
    mk = ok < K
    mv = ov < V
    mkv = mk[:, None] & mv[None, :]
    slot = tl.load(slots_ptr + seq * stride_idx).to(tl.int64)
    count = tl.load(counts_ptr + seq).to(tl.int32)
    p_state = state_ptr + slot * stride_state_slot + h * K * V
    state = tl.load(p_state + ok[:, None] * V + ov[None, :],
                    mask=mkv, other=0.0).to(tl.float32)
    for t in range(0, count):
        row = seq * W + t
        gv = tl.load(g_ptr + row * stride_g + h).to(tl.float32)
        state = state * tl.exp(gv)
        for j in tl.static_range(N):
            k_base = qkv_ptr + row * stride_row + q_dim + (h * N + j) * K
            kv = tl.load(k_base + ok, mask=mk, other=0.0).to(tl.float32)
            kv = kv * tl.rsqrt(tl.sum(kv * kv, axis=0) + 1e-6)
            v_base = (qkv_ptr + row * stride_row + q_dim + k_dim
                      + (h * N + j) * V)
            vv = tl.load(v_base + ov, mask=mv, other=0.0).to(tl.float32)
            bj = tl.load(
                beta_ptr + row * stride_beta + h * N + j).to(tl.float32)
            kv_mem = tl.sum(state * kv[:, None], axis=0)
            delta = bj * (vv - kv_mem)
            state = state + kv[:, None] * delta[None, :]
    tl.store(p_state + ok[:, None] * V + ov[None, :], state, mask=mkv)


def gdp_state_replay(
    conv_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_pool: torch.Tensor,
    slots: torch.Tensor,
    accept_counts: torch.Tensor,
    *,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    num_heads: int,
    num_householder: int,
    key_dim: int,
    value_dim: int,
    sequence_width: int,
) -> None:
    """Replay accepted rows of captured GDP verify projections into state.

    ``conv_qkv`` is the captured post-conv ``[B*W, q+k+v]`` tensor, ``g`` is
    log-decay ``[B*W, H]`` and ``beta`` is sigmoid ``[B*W, H*n]``.
    """
    B = slots.shape[0]
    W = sequence_width
    T = conv_qkv.shape[0]
    assert T >= B * W
    if not (HAS_TRITON and conv_qkv.is_cuda):
        counts = accept_counts.tolist()
        for s in range(B):
            h_slot = int(slots[s].item())
            state = state_pool[h_slot].float().clone()
            rows = range(s * W, s * W + int(counts[s]))
            for row in rows:
                qkv_row = conv_qkv[row]
                k_part = qkv_row[q_dim:q_dim + k_dim].view(
                    num_heads, num_householder, key_dim).float()
                v_part = qkv_row[q_dim + k_dim:q_dim + k_dim + v_dim].view(
                    num_heads, num_householder, value_dim).float()
                state = state * g[row].float().exp()[:, None, None]
                for j in range(num_householder):
                    kj = k_part[:, j]
                    kj = kj * torch.rsqrt((kj * kj).sum(-1, keepdim=True) + 1e-6)
                    delta = beta[row, :, j].float()[:, None] * (
                        v_part[:, j] - torch.einsum("hkv,hk->hv", state, kj))
                    state = state + kj.unsqueeze(-1) * delta.unsqueeze(1)
            state_pool[h_slot] = state
        return
    BK = triton.next_power_of_2(key_dim)
    BV = triton.next_power_of_2(value_dim)
    conv_qkv = conv_qkv.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    _gdp_state_replay_kernel[(B, num_heads)](
        conv_qkv, g, beta,
        state_pool, slots, accept_counts,
        q_dim, k_dim,
        conv_qkv.stride(0), g.stride(0), beta.stride(0),
        state_pool.stride(0), slots.stride(0),
        W,
        H=num_heads, N=num_householder, K=key_dim, V=value_dim,
        BLOCK_K=BK, BLOCK_V=BV,
        num_warps=4, num_stages=2)


@triton.jit
def _gdp_state_replay_multi_kernel(
    qkv_ptr, g_ptr, beta_ptr,
    pool_ptrs_ptr, slots_ptr, groups_ptr, counts_ptr,
    q_dim, k_dim,
    qkv_layer_stride, qkv_row_stride,
    g_layer_stride, g_row_stride,
    beta_layer_stride, beta_row_stride,
    stride_state_slot, stride_slot0, stride_slot1,
    W,
    H: tl.constexpr, N: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Multi-layer GDP recurrent state replay (one launch for all layers)."""
    seq = tl.program_id(0)
    pid = tl.program_id(1)
    layer = pid // H
    h = pid - layer * H
    ok = tl.arange(0, BLOCK_K)
    ov = tl.arange(0, BLOCK_V)
    mk = ok < K
    mv = ov < V
    mkv = mk[:, None] & mv[None, :]
    group = tl.load(groups_ptr + layer).to(tl.int64)
    slot = tl.load(slots_ptr + seq * stride_slot0 + group * stride_slot1).to(tl.int64)
    count = tl.load(counts_ptr + seq).to(tl.int32)
    base = tl.load(pool_ptrs_ptr + layer).to(tl.pointer_type(tl.float32))
    base = tl.multiple_of(base, 16)
    p_state = base + slot * stride_state_slot + h * K * V
    state = tl.load(p_state + ok[:, None] * V + ov[None, :],
                    mask=mkv, other=0.0).to(tl.float32)
    qkv_layer = qkv_ptr + layer.to(tl.int64) * qkv_layer_stride
    g_layer = g_ptr + layer.to(tl.int64) * g_layer_stride
    beta_layer = beta_ptr + layer.to(tl.int64) * beta_layer_stride
    for t in range(0, count):
        row = seq * W + t
        gv = tl.load(g_layer + row * g_row_stride + h).to(tl.float32)
        state = state * tl.exp(gv)
        for j in tl.static_range(N):
            k_base = (qkv_layer + row * qkv_row_stride + q_dim
                      + (h * N + j) * K)
            kv = tl.load(k_base + ok, mask=mk, other=0.0).to(tl.float32)
            kv = kv * tl.rsqrt(tl.sum(kv * kv, axis=0) + 1e-6)
            v_base = (qkv_layer + row * qkv_row_stride + q_dim + k_dim
                      + (h * N + j) * V)
            vv = tl.load(v_base + ov, mask=mv, other=0.0).to(tl.float32)
            bj = tl.load(beta_layer + row * beta_row_stride + h * N + j).to(tl.float32)
            kv_mem = tl.sum(state * kv[:, None], axis=0)
            delta = bj * (vv - kv_mem)
            state = state + kv[:, None] * delta[None, :]
    tl.store(p_state + ok[:, None] * V + ov[None, :], state, mask=mkv)


def gdp_state_replay_multi(
    qkv_buf: torch.Tensor,
    g_buf: torch.Tensor,
    beta_buf: torch.Tensor,
    pool_ptrs: torch.Tensor,
    slot_ids: torch.Tensor,
    state_groups: torch.Tensor,
    accept_counts: torch.Tensor,
    *,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    num_heads: int,
    num_householder: int,
    key_dim: int,
    value_dim: int,
    pool_stride_slot: int,
    sequence_width: int,
    layer_count: int,
) -> None:
    """Replay accepted verify rows for all GDP layers in one launch."""
    B = slot_ids.shape[0]
    if B == 0 or layer_count == 0:
        return
    BK = triton.next_power_of_2(key_dim)
    BV = triton.next_power_of_2(value_dim)
    _gdp_state_replay_multi_kernel[(B, layer_count * num_heads)](
        qkv_buf, g_buf, beta_buf,
        pool_ptrs, slot_ids, state_groups, accept_counts,
        q_dim, k_dim,
        qkv_buf.stride(0), qkv_buf.stride(1),
        g_buf.stride(0), g_buf.stride(1),
        beta_buf.stride(0), beta_buf.stride(1),
        pool_stride_slot, slot_ids.stride(0), slot_ids.stride(1),
        sequence_width,
        H=num_heads, N=num_householder, K=key_dim, V=value_dim,
        BLOCK_K=BK, BLOCK_V=BV,
        num_warps=4, num_stages=2)
