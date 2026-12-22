"""Fused PLE short-convolution kernels (Qwen4 n-gram embedding layer).

The PLE layer applies a dilated depthwise conv (kernel=4, dilation=3) over a
9-step history and returns ``gated_value + silu(conv)``.  The torch reference
loops over taps/tokens with many tiny elementwise/cat/copy kernels; these
kernels keep the same fp32 multiply-add order and bf16 rounding in one launch,
while advancing the conv state in place on decode rows.
"""

import math

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


_BLOCK_C = 256
_STATE_LEN = 9
_KERNEL_SIZE = 4
_DILATION = 3


if HAS_TRITON:
    @triton.jit
    def _ple_conv_decode_kernel(
        x_ptr, gate_ptr, w_ptr, state_ptr, out_ptr, slots_ptr,
        C, stride_x, stride_gate, stride_state_slot, stride_slots,
        stride_out, BLOCK_C: tl.constexpr,
    ):
        t = tl.program_id(0)
        pc = tl.program_id(1)
        c = pc * BLOCK_C + tl.arange(0, BLOCK_C)
        m = c < C
        slot = tl.load(slots_ptr + t.to(tl.int64) * stride_slots).to(tl.int64)
        sp = state_ptr + slot * stride_state_slot + c * 9
        s0 = tl.load(sp + 0, mask=m, other=0.0)
        s1 = tl.load(sp + 1, mask=m, other=0.0)
        s2 = tl.load(sp + 2, mask=m, other=0.0)
        s3 = tl.load(sp + 3, mask=m, other=0.0)
        s4 = tl.load(sp + 4, mask=m, other=0.0)
        s5 = tl.load(sp + 5, mask=m, other=0.0)
        s6 = tl.load(sp + 6, mask=m, other=0.0)
        s7 = tl.load(sp + 7, mask=m, other=0.0)
        s8 = tl.load(sp + 8, mask=m, other=0.0)
        row = t.to(tl.int64)
        x = tl.load(x_ptr + row * stride_x + c, mask=m, other=0.0)
        g = tl.load(gate_ptr + row * stride_gate + c, mask=m, other=0.0)
        wp = w_ptr + c * 4
        w0 = tl.load(wp + 0, mask=m, other=0.0).to(tl.float32)
        w1 = tl.load(wp + 1, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(wp + 2, mask=m, other=0.0).to(tl.float32)
        w3 = tl.load(wp + 3, mask=m, other=0.0).to(tl.float32)
        acc = s0.to(tl.float32) * w0
        acc = acc + s3.to(tl.float32) * w1
        acc = acc + s6.to(tl.float32) * w2
        acc = acc + x.to(tl.float32) * w3
        y = (acc * tl.sigmoid(acc)).to(tl.bfloat16)
        tl.store(out_ptr + row * stride_out + c,
                 (g.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16), mask=m)
        tl.store(sp + 0, s1, mask=m)
        tl.store(sp + 1, s2, mask=m)
        tl.store(sp + 2, s3, mask=m)
        tl.store(sp + 3, s4, mask=m)
        tl.store(sp + 4, s5, mask=m)
        tl.store(sp + 5, s6, mask=m)
        tl.store(sp + 6, s7, mask=m)
        tl.store(sp + 7, s8, mask=m)
        tl.store(sp + 8, x, mask=m)

    @triton.jit
    def _ple_conv_window_kernel(
        x_ptr, gate_ptr, w_ptr, state_ptr, out_ptr, slots_ptr,
        C, stride_x, stride_gate, stride_state_slot, stride_slots,
        stride_out, W: tl.constexpr, WRITE_STATE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        pc = tl.program_id(1)
        c = pc * BLOCK_C + tl.arange(0, BLOCK_C)
        m = c < C
        slot = tl.load(slots_ptr + b.to(tl.int64) * stride_slots).to(tl.int64)
        sp = state_ptr + slot * stride_state_slot + c * 9
        s0 = tl.load(sp + 0, mask=m, other=0.0)
        s1 = tl.load(sp + 1, mask=m, other=0.0)
        s2 = tl.load(sp + 2, mask=m, other=0.0)
        s3 = tl.load(sp + 3, mask=m, other=0.0)
        s4 = tl.load(sp + 4, mask=m, other=0.0)
        s5 = tl.load(sp + 5, mask=m, other=0.0)
        s6 = tl.load(sp + 6, mask=m, other=0.0)
        s7 = tl.load(sp + 7, mask=m, other=0.0)
        s8 = tl.load(sp + 8, mask=m, other=0.0)
        wp = w_ptr + c * 4
        w0 = tl.load(wp + 0, mask=m, other=0.0).to(tl.float32)
        w1 = tl.load(wp + 1, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(wp + 2, mask=m, other=0.0).to(tl.float32)
        w3 = tl.load(wp + 3, mask=m, other=0.0).to(tl.float32)
        for t in tl.static_range(W):
            row = (b * W + t).to(tl.int64)
            x = tl.load(x_ptr + row * stride_x + c, mask=m, other=0.0)
            g = tl.load(gate_ptr + row * stride_gate + c, mask=m, other=0.0)
            acc = s0.to(tl.float32) * w0
            acc = acc + s3.to(tl.float32) * w1
            acc = acc + s6.to(tl.float32) * w2
            acc = acc + x.to(tl.float32) * w3
            y = (acc * tl.sigmoid(acc)).to(tl.bfloat16)
            tl.store(out_ptr + row * stride_out + c,
                     (g.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16),
                     mask=m)
            s0, s1, s2, s3, s4, s5, s6, s7, s8 = (
                s1, s2, s3, s4, s5, s6, s7, s8, x)
        if WRITE_STATE:
            tl.store(sp + 0, s0, mask=m)
            tl.store(sp + 1, s1, mask=m)
            tl.store(sp + 2, s2, mask=m)
            tl.store(sp + 3, s3, mask=m)
            tl.store(sp + 4, s4, mask=m)
            tl.store(sp + 5, s5, mask=m)
            tl.store(sp + 6, s6, mask=m)
            tl.store(sp + 7, s7, mask=m)
            tl.store(sp + 8, s8, mask=m)

    @triton.jit
    def _ple_token_ring_advance_kernel(
        pool_ptr, slots_ptr, ids_ptr,
        stride_slot, stride_slots, stride_ids,
    ):
        t = tl.program_id(0).to(tl.int64)
        slot = tl.load(slots_ptr + t * stride_slots).to(tl.int64)
        base = pool_ptr + slot * stride_slot
        old = tl.load(base + 1)
        new = tl.load(ids_ptr + t * stride_ids).to(tl.int64)
        tl.store(base + 0, old)
        tl.store(base + 1, new)


    @triton.jit
    def _ple_norm_gate_kernel(
        key_ptr, query_ptr, kw_ptr, qw_ptr, val_ptr, out_ptr,
        stride_key, stride_query, stride_val, eps,
        INV_SQRT_H: tl.constexpr, HC: tl.constexpr, H: tl.constexpr,
    ):
        t = tl.program_id(0)
        g = tl.program_id(1)
        cols = tl.arange(0, H)
        k_off = t.to(tl.int64) * stride_key + g * H + cols
        k = tl.load(key_ptr + k_off).to(tl.float32)
        kr = tl.math.rsqrt(tl.sum(k * k, axis=0) / H + eps)
        kw = tl.load(kw_ptr + g * H + cols).to(tl.float32)
        kn = (k * kr * (1.0 + kw)).to(tl.bfloat16)
        q_off = t.to(tl.int64) * stride_query + g * H + cols
        q = tl.load(query_ptr + q_off).to(tl.float32)
        qr = tl.math.rsqrt(tl.sum(q * q, axis=0) / H + eps)
        qw = tl.load(qw_ptr + g * H + cols).to(tl.float32)
        qn = (q * qr * (1.0 + qw)).to(tl.bfloat16)
        kqf = (kn.to(tl.float32) * qn.to(tl.float32)).to(tl.bfloat16).to(
            tl.float32)
        s = tl.sum(kqf, axis=0).to(tl.bfloat16).to(tl.float32)
        gv = (s * INV_SQRT_H).to(tl.bfloat16).to(tl.float32)
        cm = tl.maximum(tl.abs(gv), 1e-6).to(tl.bfloat16).to(tl.float32)
        rt = tl.sqrt(cm).to(tl.bfloat16).to(tl.float32)
        sign = tl.where(gv > 0, 1.0, tl.where(gv < 0, -1.0, 0.0))
        sg = (rt * sign).to(tl.bfloat16).to(tl.float32)
        sig = tl.sigmoid(sg).to(tl.bfloat16).to(tl.float32)
        v = tl.load(val_ptr + t.to(tl.int64) * stride_val + cols)
        y = (sig * v.to(tl.float32)).to(tl.bfloat16)
        out_base = t.to(tl.int64) * (HC * H) + g * H + cols
        tl.store(out_ptr + out_base, y)


def ple_norm_gate_supported(
    key_raw, hidden_states, value, norm_key_w, norm_query_w,
    hc_count: int, hidden_size: int,
) -> bool:
    return (
        HAS_TRITON and key_raw.is_cuda and hidden_states.is_cuda
        and value.is_cuda and norm_key_w.is_cuda and norm_query_w.is_cuda
        and key_raw.dtype == torch.bfloat16
        and hidden_states.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and key_raw.dim() == 2 and hidden_states.dim() == 2
        and value.dim() == 2
        and key_raw.shape == hidden_states.shape
        and key_raw.shape[1] == hc_count * hidden_size
        and value.shape == (key_raw.shape[0], hidden_size)
        and key_raw.stride(-1) == 1 and hidden_states.stride(-1) == 1
        and value.stride(-1) == 1
        and norm_key_w.is_contiguous() and norm_query_w.is_contiguous()
        and norm_key_w.dtype in (torch.bfloat16, torch.float32)
        and norm_query_w.dtype in (torch.bfloat16, torch.float32)
        and norm_key_w.numel() == hc_count * hidden_size
        and norm_query_w.numel() == hc_count * hidden_size
        and hidden_size > 0 and hidden_size <= 8192
        and (hidden_size & (hidden_size - 1)) == 0)


def ple_norm_gate(
    key_raw, hidden_states, value, norm_key_w, norm_query_w,
    hc_count: int, hidden_size: int, eps: float,
):
    """One-launch grouped RMSNorm(key/query) + PLE gate + gated value."""
    T = hidden_states.shape[0]
    out = torch.empty((T, hc_count * hidden_size),
                      dtype=torch.bfloat16, device=hidden_states.device)
    warps = max(1, min(8, hidden_size // 256))
    _ple_norm_gate_kernel[(T, hc_count)](
        key_raw, hidden_states, norm_key_w, norm_query_w, value, out,
        key_raw.stride(0), hidden_states.stride(0), value.stride(0), eps,
        INV_SQRT_H=1.0 / math.sqrt(hidden_size),
        HC=hc_count, H=hidden_size, num_warps=warps)
    return out


def _ple_conv_supported(x, gate, weight, pool, slots) -> bool:
    return (
        HAS_TRITON and x.is_cuda and gate.is_cuda and weight.is_cuda
        and pool.is_cuda and slots.is_cuda
        and x.dim() == 2 and gate.shape == x.shape and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.is_contiguous() and gate.is_contiguous()
        and weight.dim() == 3 and weight.shape[1:] == (1, 4)
        and weight.dtype == torch.bfloat16 and weight.is_contiguous()
        and pool.dtype == torch.bfloat16 and pool.dim() == 3
        and pool.shape[2] == 9 and pool.stride(1) == 9 and pool.stride(2) == 1
        and slots.dim() == 1 and slots.shape[0] > 0
        and slots.dtype in (torch.int32, torch.int64)
    )


def ple_short_conv_decode_supported(x, gate, weight, pool, slots) -> bool:
    return (_ple_conv_supported(x, gate, weight, pool, slots)
            and slots.shape[0] == x.shape[0])


def ple_short_conv_decode(gated_value, x, weight, conv_pool, slot_ids):
    """Return ``gated_value + silu(dilated_conv(x))`` and shift state in place."""
    assert _ple_conv_supported(x, gated_value, weight, conv_pool, slot_ids)
    C = x.shape[1]
    out = torch.empty_like(x)
    _ple_conv_decode_kernel[(x.shape[0], triton.cdiv(C, _BLOCK_C))](
        x, gated_value, weight, conv_pool, out, slot_ids,
        C, x.stride(0), gated_value.stride(0), conv_pool.stride(0),
        slot_ids.stride(0), out.stride(0), BLOCK_C=_BLOCK_C, num_warps=4)
    return out


def ple_short_conv_window_supported(x, gate, weight, pool, slots, width, defer):
    if not _ple_conv_supported(x, gate, weight, pool, slots):
        return False
    return (width > 0 and width <= 64
            and x.shape[0] == slots.shape[0] * int(width))


def ple_short_conv_window(gated_value, x, weight, conv_pool, slot_ids,
                          width, defer):
    """Windowed variant; returns ``gated_value + silu(conv)`` for B*W rows."""
    assert _ple_conv_supported(x, gated_value, weight, conv_pool, slot_ids)
    assert x.shape[0] == slot_ids.shape[0] * int(width)
    C = x.shape[1]
    out = torch.empty_like(x)
    _ple_conv_window_kernel[(slot_ids.shape[0], triton.cdiv(C, _BLOCK_C))](
        x, gated_value, weight, conv_pool, out, slot_ids,
        C, x.stride(0), gated_value.stride(0), conv_pool.stride(0),
        slot_ids.stride(0), out.stride(0),
        W=int(width), WRITE_STATE=not defer,
        BLOCK_C=_BLOCK_C, num_warps=4)
    return out


def ple_token_ring_advance(pool, slots, input_ids) -> bool:
    """Shift the 2-token PLE history ring in place; False when unsupported."""
    if not (HAS_TRITON and pool.is_cuda and slots.is_cuda and input_ids.is_cuda
            and pool.dim() == 2 and pool.shape[1] == 2
            and pool.dtype == torch.int64 and input_ids.dim() == 1
            and input_ids.shape[0] == slots.shape[0]
            and input_ids.stride(-1) == 1):
        return False
    _ple_token_ring_advance_kernel[(slots.shape[0],)](
        pool, slots, input_ids, pool.stride(0), slots.stride(0),
        input_ids.stride(0), num_warps=1)
    return True
