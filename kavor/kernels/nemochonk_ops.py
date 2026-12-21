"""Fused Triton kernels for NemoChonk hot paths.

These replace chains of tiny torch elementwise ops (which are launch-bound in
decode and memory-bound in prefill) with single-pass kernels:

* ``grouped_rmsnorm_gated``: GDP output norm ``RMSNorm_group(x * silu(gate)) * w``
* ``wide_read_norm`` / ``wide_write`` / ``wide_write_read``: wide-residual
  stream mixing + RMSNorm and stream write (optionally fused with the next
  read + RMSNorm, avoiding a round trip of the 3-stream tensor)
* ``layer_norm``: indexer LayerNorm (fp32 statistics, bf16 in/out)
* ``clamped_relu2``: MLP / shared-expert activation
"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    # ------------------------------------------------------------------
    # Grouped RMSNormGated (norm_before_gate=False, silu/sigmoid)
    # ------------------------------------------------------------------
    @triton.jit
    def _grouped_norm_gated_kernel(
        x_ptr, gate_ptr, w_ptr, out_ptr,
        eps, stride_x_t, stride_gate_t,
        GROUPS: tl.constexpr, GS: tl.constexpr, BLOCK: tl.constexpr,
        SIGMOID: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1)
        offs = tl.arange(0, BLOCK)
        mask = offs < GS
        base = t * (GROUPS * GS) + g * GS
        x = tl.load(x_ptr + t * stride_x_t + g * GS + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + t * stride_gate_t + g * GS + offs, mask=mask, other=0.0).to(tl.float32)
        if SIGMOID:
            act = tl.sigmoid(gate)
        else:
            act = gate * tl.sigmoid(gate)
        x = x * act
        var = tl.sum(x * x, axis=0) * (1.0 / GS)
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + g * GS + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    # ------------------------------------------------------------------
    # Wide residual read + RMSNorm
    # ------------------------------------------------------------------
    @triton.jit
    def _wide_read_norm_kernel(
        streams_ptr, read_logit_ptr, w_ptr, out_ptr,
        stride_t, eps,
        NUM_STREAMS: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < H
        mix = tl.zeros((BLOCK,), dtype=tl.float32)
        base = t * stride_t
        for s in tl.static_range(NUM_STREAMS):
            logit = tl.load(read_logit_ptr + s).to(tl.float32)
            factor = tl.math.div_rn(
                tl.full((), 1.0, tl.float32), 1.0 + tl.exp(-logit))
            factor = factor.to(tl.bfloat16).to(tl.float32)
            x = tl.load(streams_ptr + base + s * H + cols, mask=mask, other=0.0)
            mix = tl.fma(factor, x.to(tl.float32), mix)
        # Reference `_rms_norm_store`: round the mix to bf16, normalize in fp32
        # and cast once after multiplying the weight.
        mix = mix.to(tl.bfloat16).to(tl.float32)
        var = tl.math.div_rn(
            tl.sum(mix * mix, axis=0), tl.full((), H, tl.float32))
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = mix * rstd * w
        tl.store(out_ptr + t * H + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _wide_read_norm_dual_kernel(
        streams_ptr, read_logit_a_ptr, w_a_ptr, out_a_ptr,
        read_logit_b_ptr, w_b_ptr, out_b_ptr,
        stride_t, eps_a, eps_b,
        NUM_STREAMS: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < H
        mix_a = tl.zeros((BLOCK,), dtype=tl.float32)
        mix_b = tl.zeros((BLOCK,), dtype=tl.float32)
        base = t * stride_t
        for s in tl.static_range(NUM_STREAMS):
            x = tl.load(streams_ptr + base + s * H + cols, mask=mask, other=0.0)
            la = tl.load(read_logit_a_ptr + s).to(tl.float32)
            fa = tl.math.div_rn(
                tl.full((), 1.0, tl.float32), 1.0 + tl.exp(-la))
            fa = fa.to(tl.bfloat16).to(tl.float32)
            mix_a = tl.fma(fa, x.to(tl.float32), mix_a)
            lb = tl.load(read_logit_b_ptr + s).to(tl.float32)
            fb = tl.math.div_rn(
                tl.full((), 1.0, tl.float32), 1.0 + tl.exp(-lb))
            fb = fb.to(tl.bfloat16).to(tl.float32)
            mix_b = tl.fma(fb, x.to(tl.float32), mix_b)
        mix_a = mix_a.to(tl.bfloat16).to(tl.float32)
        var_a = tl.math.div_rn(
            tl.sum(mix_a * mix_a, axis=0), tl.full((), H, tl.float32))
        rstd_a = tl.rsqrt(var_a + eps_a)
        wa = tl.load(w_a_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        ya = mix_a * rstd_a * wa
        tl.store(out_a_ptr + t * H + cols,
                 ya.to(out_a_ptr.dtype.element_ty), mask=mask)
        mix_b = mix_b.to(tl.bfloat16).to(tl.float32)
        var_b = tl.math.div_rn(
            tl.sum(mix_b * mix_b, axis=0), tl.full((), H, tl.float32))
        rstd_b = tl.rsqrt(var_b + eps_b)
        wb = tl.load(w_b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        yb = mix_b * rstd_b * wb
        tl.store(out_b_ptr + t * H + cols,
                 yb.to(out_b_ptr.dtype.element_ty), mask=mask)

    # ------------------------------------------------------------------
    # Wide residual write (optionally fused with next read+norm)
    # ------------------------------------------------------------------
    @triton.jit
    def _wide_write_kernel(
        streams_ptr, update_ptr, extra_update_ptr,
        write_logit_ptr, retention_logit_ptr, max_forget,
        new_streams_ptr, out_norm_ptr, read_logit_ptr, norm_w_ptr,
        stride_t, eps,
        NUM_STREAMS: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
        DO_READ: tl.constexpr, HAS_EXTRA: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < H
        base = t * stride_t
        update = tl.load(update_ptr + t * H + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_EXTRA:
            update += tl.load(
                extra_update_ptr + t * H + cols, mask=mask, other=0.0
            ).to(tl.float32)
        mix = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in tl.static_range(NUM_STREAMS):
            x = tl.load(streams_ptr + base + s * H + cols, mask=mask, other=0.0)
            wl = tl.load(write_logit_ptr + s).to(tl.float32)
            rl = tl.load(retention_logit_ptr + s).to(tl.float32)
            write = 2.0 * tl.sigmoid(wl)
            retention = tl.fma(tl.sigmoid(-rl), -max_forget, 1.0)
            y = tl.fma(update, write, x.to(tl.float32) * retention)
            y_store = y.to(new_streams_ptr.dtype.element_ty)
            tl.store(new_streams_ptr + base + s * H + cols, y_store, mask=mask)
            if DO_READ:
                logit = tl.load(read_logit_ptr + s).to(tl.float32)
                factor = tl.math.div_rn(
                    tl.full((), 1.0, tl.float32), 1.0 + tl.exp(-logit))
                factor = factor.to(tl.bfloat16).to(tl.float32)
                mix = tl.fma(factor, y_store.to(tl.float32), mix)
        if DO_READ:
            mix = mix.to(tl.bfloat16).to(tl.float32)
            var = tl.math.div_rn(
                tl.sum(mix * mix, axis=0), tl.full((), H, tl.float32))
            rstd = tl.rsqrt(var + eps)
            w = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            out = mix * rstd * w
            tl.store(out_norm_ptr + t * H + cols,
                     out.to(out_norm_ptr.dtype.element_ty), mask=mask)

    # ------------------------------------------------------------------
    # LayerNorm
    # ------------------------------------------------------------------
    @triton.jit
    def _layer_norm_kernel(
        x_ptr, w_ptr, b_ptr, out_ptr, stride_x_t,
        D: tl.constexpr, BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        base = t * D
        x = tl.load(x_ptr + t * stride_x_t + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) * (1.0 / D)
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) * (1.0 / D)
        rstd = tl.rsqrt(var + 1e-6)  # only called when eps == 1e-6
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = diff * rstd * w + b
        tl.store(out_ptr + base + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _clamped_relu2_kernel(
        x_ptr, out_ptr, numel, clamp, inv_clamp, BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        v = clamp * tl.extra.cuda.libdevice.tanh(x * inv_clamp)
        v = tl.maximum(v, 0.0)
        # Reference dense/shared MLP kernel squares in fp32 and casts once.
        tl.store(out_ptr + idx, (v * v).to(out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def _router_sigmoid_topk_kernel(
        logits_ptr, bias_ptr, ids_ptr, weights_ptr,
        num_experts, routed_scale,
        TOP_K: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Sigmoid router: scores -> +bias -> top-k -> normalize -> scale."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        mask = offs < num_experts
        logit = tl.load(
            logits_ptr + row * num_experts + offs, mask=mask, other=0.0
        ).to(tl.float32)
        logit = tl.where(logit != logit, -1e30, logit)
        logit = tl.minimum(tl.maximum(logit, -1e30), 1e30)
        scores = 1.0 / (1.0 + tl.exp(-logit))
        keys = scores + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        keys = tl.where(mask, keys, -float("inf"))
        kk = tl.arange(0, BLOCK_K)
        sel = tl.zeros((BLOCK_K,), dtype=tl.float32)
        base = row * TOP_K
        for k in tl.static_range(TOP_K):
            v = tl.max(keys, axis=0)
            idx = tl.min(tl.where(keys == v, offs, num_experts), axis=0)
            s = tl.sum(tl.where(offs == idx, scores, 0.0), axis=0)
            sel = tl.where(kk == k, s, sel)
            tl.store(ids_ptr + base + k, idx.to(tl.int32))
            keys = tl.where(offs == idx, -float("inf"), keys)
        denom = tl.maximum(tl.sum(sel, axis=0), 1e-20)
        w = sel / denom * routed_scale
        tl.store(weights_ptr + base + kk, w, mask=kk < TOP_K)



def router_sigmoid_topk(logits: torch.Tensor, bias: torch.Tensor,
                        top_k: int, routed_scale: float):
    T, E = logits.shape
    ids = torch.empty((T, top_k), dtype=torch.int32, device=logits.device)
    weights = torch.empty((T, top_k), dtype=torch.float32, device=logits.device)
    if not (HAS_TRITON and logits.is_cuda):
        scores = torch.sigmoid(logits.float())
        keys = scores + bias
        ids = torch.topk(keys, k=top_k, dim=-1).indices.to(torch.int32)
        w = scores.gather(1, ids.long())
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-20) * routed_scale
        return ids, w
    _router_sigmoid_topk_kernel[(T,)](
        logits.contiguous(), bias.contiguous(), ids, weights,
        E, float(routed_scale),
        TOP_K=top_k,
        BLOCK_E=max(triton.next_power_of_2(E), 16),
        BLOCK_K=max(triton.next_power_of_2(top_k), 1),
        num_warps=4,
    )
    return ids, weights

def grouped_rmsnorm_gated(x: torch.Tensor, gate: torch.Tensor,
                          weight: torch.Tensor, eps: float,
                          group_size: int, activation: str = "silu") -> torch.Tensor:
    if (HAS_TRITON and x.is_cuda and x.stride(-1) == 1 and gate.stride(-1) == 1
            and x.shape == gate.shape and group_size <= 1024
            and x.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16):
        T = x.shape[0]
        value_dim = x.shape[-1]
        G = value_dim // group_size
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(group_size)
        _grouped_norm_gated_kernel[(T, G)](
            x, gate, weight, out, eps, x.stride(0), gate.stride(0),
            GROUPS=G, GS=group_size, BLOCK=BLOCK,
            SIGMOID=(activation != "silu"), num_warps=1)
        return out
    tokens = x.shape[0]
    groups = x.shape[-1] // group_size
    xf = x.contiguous().float()
    g = gate.contiguous().float()
    g = F.silu(g) if activation == "silu" else torch.sigmoid(g)
    xf = (xf * g).view(tokens, groups, group_size)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    xn = (xf * torch.rsqrt(var + eps)).reshape(tokens, -1)
    return (xn * weight.float()).to(x.dtype)


def wide_read_norm(streams: torch.Tensor, read_logit: torch.Tensor,
                   weight: torch.Tensor, eps: float,
                   num_streams: int) -> torch.Tensor:
    T, width = streams.shape
    H = width // num_streams
    if (HAS_TRITON and streams.is_cuda and streams.is_contiguous()
            and streams.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and H <= 8192 and read_logit.device == streams.device):
        out = torch.empty((T, H), dtype=weight.dtype, device=streams.device)
        BLOCK = triton.next_power_of_2(H)
        _wide_read_norm_kernel[(T,)](
            streams, read_logit, weight, out,
            streams.stride(0), eps,
            NUM_STREAMS=num_streams, H=H, BLOCK=BLOCK, num_warps=4)
        return out
    rs = streams.unflatten(-1, (num_streams, H))
    factors = torch.sigmoid(read_logit.float()).to(rs.dtype)
    mix = torch.matmul(factors, rs).to(weight.dtype)
    xf = mix.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * weight.float()).to(weight.dtype)


def wide_read_norm_dual(
    streams: torch.Tensor,
    read_logit_a: torch.Tensor, weight_a: torch.Tensor, eps_a: float,
    read_logit_b: torch.Tensor, weight_b: torch.Tensor, eps_b: float,
    num_streams: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, width = streams.shape
    H = width // num_streams
    if (HAS_TRITON and streams.is_cuda and streams.is_contiguous()
            and streams.dtype == torch.bfloat16
            and weight_a.dtype == torch.bfloat16 and weight_b.dtype == torch.bfloat16
            and H <= 8192 and read_logit_a.device == streams.device):
        out_a = torch.empty((T, H), dtype=weight_a.dtype, device=streams.device)
        out_b = torch.empty((T, H), dtype=weight_b.dtype, device=streams.device)
        BLOCK = triton.next_power_of_2(H)
        _wide_read_norm_dual_kernel[(T,)](
            streams, read_logit_a, weight_a, out_a,
            read_logit_b, weight_b, out_b,
            streams.stride(0), eps_a, eps_b,
            NUM_STREAMS=num_streams, H=H, BLOCK=BLOCK, num_warps=4)
        return out_a, out_b
    return (
        wide_read_norm(streams, read_logit_a, weight_a, eps_a, num_streams),
        wide_read_norm(streams, read_logit_b, weight_b, eps_b, num_streams),
    )


def wide_write(streams: torch.Tensor, update: torch.Tensor,
               write_logit: torch.Tensor, retention_logit: torch.Tensor,
               max_forget: float, num_streams: int,
               extra_update: torch.Tensor | None = None) -> torch.Tensor:
    T, width = streams.shape
    H = width // num_streams
    if (HAS_TRITON and streams.is_cuda and streams.is_contiguous()
            and update.is_contiguous() and streams.dtype == torch.bfloat16
            and update.dtype == torch.bfloat16 and H <= 8192
            and (extra_update is None or (
                extra_update.is_contiguous()
                and extra_update.dtype == torch.bfloat16))):
        out = torch.empty_like(streams)
        BLOCK = triton.next_power_of_2(H)
        _wide_write_kernel[(T,)](
            streams, update,
            update if extra_update is None else extra_update,
            write_logit, retention_logit, max_forget,
            out, out, update, update,
            streams.stride(0), 0.0,
            NUM_STREAMS=num_streams, H=H, BLOCK=BLOCK,
            DO_READ=False, HAS_EXTRA=extra_update is not None,
            num_warps=4)
        return out
    rs = streams.unflatten(-1, (num_streams, H))
    shape = (1,) * (rs.ndim - 2) + (num_streams, 1)
    write = (2.0 * torch.sigmoid(write_logit.float())).view(shape)
    retention = (
        1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(shape)
    upd = update.float()
    if extra_update is not None:
        upd = upd + extra_update.float()
    y = rs.float() * retention + upd.unsqueeze(-2) * write
    return y.to(streams.dtype).flatten(-2)


def wide_write_read(
    streams: torch.Tensor, update: torch.Tensor,
    write_logit: torch.Tensor, retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor, weight: torch.Tensor, eps: float,
    num_streams: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, width = streams.shape
    H = width // num_streams
    if (HAS_TRITON and streams.is_cuda and streams.is_contiguous()
            and update.is_contiguous() and streams.dtype == torch.bfloat16
            and update.dtype == torch.bfloat16 and H <= 8192):
        new_streams = torch.empty_like(streams)
        normed = torch.empty((T, H), dtype=weight.dtype, device=streams.device)
        BLOCK = triton.next_power_of_2(H)
        _wide_write_kernel[(T,)](
            streams, update, update, write_logit, retention_logit, max_forget,
            new_streams, normed, read_logit, weight,
            streams.stride(0), eps,
            NUM_STREAMS=num_streams, H=H, BLOCK=BLOCK,
            DO_READ=True, HAS_EXTRA=False, num_warps=4)
        return new_streams, normed
    new_streams = wide_write(streams, update, write_logit, retention_logit,
                             max_forget, num_streams)
    return new_streams, wide_read_norm(new_streams, read_logit, weight, eps,
                                       num_streams)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
               eps: float) -> torch.Tensor:
    if (HAS_TRITON and x.is_cuda and x.stride(-1) == 1
            and x.shape[-1] <= 8192 and x.dtype == torch.bfloat16):
        D = x.shape[-1]
        T = x.numel() // D
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(D)
        # kernel uses fixed 1e-6 currently; only use when eps == 1e-6
        if abs(eps - 1e-6) < 1e-12:
            _layer_norm_kernel[(T,)](
                x, weight, bias, out, x.stride(0), D=D, BLOCK=BLOCK, num_warps=4)
            return out
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    return (y * weight.float() + bias.float()).to(x.dtype)


def clamped_relu2(x: torch.Tensor, clamp: float | None) -> torch.Tensor:
    if clamp is None:
        return F.relu(x).square()
    if (HAS_TRITON and x.is_cuda and x.is_contiguous()):
        n = x.numel()
        if n == 0:
            return torch.empty_like(x)
        out = torch.empty_like(x)
        BLOCK = 1024
        _clamped_relu2_kernel[(triton.cdiv(n, BLOCK),)](
            x, out, n, float(clamp), 1.0 / float(clamp),
            BLOCK=BLOCK, num_warps=4)
        return out
    c = clamp * torch.tanh(x.float() / clamp)
    return F.relu(c).square().to(x.dtype)


# ------------------------------------------------------------------
# Indexer query FP8 quantization (UE8M0, reference `dsa_fp8_indexer`)
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _indexer_q_quant_kernel(
        q_ptr, out_ptr, floor,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(q_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(v), axis=0), floor)
        scale_raw = amax / 448.0
        bits = scale_raw.to(tl.uint32, bitcast=True)
        scale_bits = (bits + 0x007FFFFF) & 0x7F800000
        scale = scale_bits.to(tl.float32, bitcast=True)
        inv = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        q = tl.minimum(tl.maximum(v * inv, -448.0), 448.0).to(tl.float8e4nv)
        # Fold the power-of-two scale back into the BF16 value consumed by the
        # score kernels: q_dequant == q_fp8 * scale exactly.
        q_deq = q.to(tl.float32) * scale
        tl.store(
            out_ptr + row * D + offs, q_deq.to(out_ptr.dtype.element_ty),
            mask=mask)


if HAS_TRITON:
    @triton.jit
    def _small_m_bf16_linear_kernel(
        x_ptr, w_ptr, out_ptr,
        M, N, K,
        stride_xm, stride_wn, stride_om,
        BLOCK_K: tl.constexpr, MAX_M: tl.constexpr,
    ):
        """Tiny-M bf16 linear: one program per output column.

        cuBLAS picks a poor tile for M in 2..8 on narrow projections (e.g. the
        48-column GDP beta/decay readout), whereas a row-broadcast dot product
        keeps the weight read to a single pass over K.
        """
        n = tl.program_id(0)
        rows = tl.arange(0, MAX_M)
        mask_m = rows < M
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((MAX_M,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            mk = (k0 + offs_k) < K
            w = tl.load(
                w_ptr + n * stride_wn + k0 + offs_k,
                mask=mk, other=0.0).to(tl.float32)
            x = tl.load(
                x_ptr + rows[:, None] * stride_xm
                + (k0 + offs_k)[None, :],
                mask=mask_m[:, None] & mk[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(x * w[None, :], axis=1)
        tl.store(
            out_ptr + rows * stride_om + n, acc.to(tl.bfloat16),
            mask=mask_m)


def small_m_bf16_linear(
    x: torch.Tensor, weight: torch.Tensor,
) -> torch.Tensor:
    """Compute ``x @ weight.T`` for tiny M without cuBLAS's slow tile choices."""
    M, K = x.shape
    N = weight.shape[0]
    if not (HAS_TRITON and x.is_cuda and weight.is_cuda
            and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
            and x.is_contiguous() and weight.is_contiguous()
            and 2 <= M <= 8 and K >= 64):
        return torch.mm(x, weight.t())
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _small_m_bf16_linear_kernel[(N,)](
        x, weight, out, M, N, K,
        x.stride(0), weight.stride(0), out.stride(0),
        BLOCK_K=512, MAX_M=triton.next_power_of_2(M),
        num_warps=4)
    return out


def quantize_indexer_q_ue8m0(
    q: torch.Tensor, floor: float = 0.0,
) -> torch.Tensor:
    """Quantize indexer queries to E4M3 with UE8M0 per-head scales (in place safe).

    Returns a BF16 tensor holding the exact dequantized FP8 values
    ``round_e4m3(q / scale) * scale`` so the existing BF16 indexer score
    kernels match the reference FP8 indexer scores.
    """
    orig_shape = q.shape
    D = q.shape[-1]
    q2 = q.reshape(-1, D)
    if not (HAS_TRITON and q.is_cuda):
        qf = q2.float()
        amax = qf.abs().amax(dim=-1).clamp_min(0.0)
        amax = torch.maximum(amax, torch.tensor(float(floor), device=q.device))
        raw = amax / 448.0
        bits = raw.view(torch.int32)
        scale = ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)
        inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
        q8 = (qf * inv[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q8.float() * scale[:, None]).to(q.dtype).view(orig_shape)
    assert D == triton.next_power_of_2(D), f"indexer head_dim {D}"
    qc = q2.contiguous()
    out = torch.empty_like(qc)
    BLOCK_D = triton.next_power_of_2(D)
    _indexer_q_quant_kernel[(qc.shape[0],)](
        qc, out, float(floor), D=D, BLOCK_D=BLOCK_D, num_warps=1)
    return out.view(orig_shape)
