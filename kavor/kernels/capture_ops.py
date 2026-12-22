"""Fused verify-capture copies for the Qwen4 MTP state repair store."""

import os

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _capture_gdn_kernel(
        mixed_ptr, a_ptr, b_ptr, dst_mixed_ptr, dst_a_ptr, dst_beta_ptr,
        stride_m, stride_a, stride_b, conv_dim, hv,
        BLOCK: tl.constexpr, HV_PAD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        cols = blk * BLOCK + tl.arange(0, BLOCK)
        mask = cols < conv_dim
        x = tl.load(mixed_ptr + row * stride_m + cols, mask=mask, other=0.0)
        tl.store(dst_mixed_ptr + row * conv_dim + cols, x, mask=mask)
        if blk == 0:
            idx = tl.arange(0, HV_PAD)
            m = idx < hv
            av = tl.load(a_ptr + row * stride_a + idx, mask=m, other=0.0)
            bv = tl.load(b_ptr + row * stride_b + idx, mask=m, other=0.0)
            tl.store(dst_a_ptr + row * hv + idx, av, mask=m)
            beta = tl.sigmoid(bv.to(tl.float32)).to(tl.bfloat16)
            tl.store(dst_beta_ptr + row * hv + idx, beta, mask=m)


def capture_gdn_supported(mixed, a, b, conv_dim: int, hv: int, store) -> bool:
    if not (HAS_TRITON and mixed.is_cuda and a.is_cuda and b.is_cuda
            and mixed.dim() == 2 and a.dim() == 2 and b.dim() == 2):
        return False
    T = mixed.shape[0]
    if (mixed.dtype != torch.bfloat16 or a.dtype != torch.bfloat16
            or b.dtype != torch.bfloat16):
        return False
    if (mixed.shape[1] != conv_dim or a.shape != (T, hv)
            or b.shape != (T, hv)):
        return False
    if (mixed.stride(-1) != 1 or a.stride(-1) != 1 or b.stride(-1) != 1):
        return False
    if getattr(store, "gdn_mixed", None) is None:
        return False
    if (store.gdn_mixed.shape[1] < T or store.gdn_mixed.shape[2] != conv_dim
            or store.gdn_a.shape[2] != hv):
        return False
    if os.environ.get("KAVOR_DISABLE_CAPTURE_FUSE", "") not in ("", "0"):
        return False
    return True


def capture_gdn(store, slot: int, mixed, a, b_raw):
    """Copy conv input + a + sigmoid(b_raw) into the capture store at once.

    Returns the captured beta view ``[T, hv]`` so the verify GDN kernel can
    consume it without a separate torch sigmoid tensor.
    """
    T = mixed.shape[0]
    conv_dim = mixed.shape[1]
    hv = a.shape[1]
    HV_PAD = max(triton.next_power_of_2(hv), 16)
    BLOCK = 1024
    _capture_gdn_kernel[(T, triton.cdiv(conv_dim, BLOCK))](
        mixed, a, b_raw,
        store.gdn_mixed[slot], store.gdn_a[slot], store.gdn_beta[slot],
        mixed.stride(0), a.stride(0), b_raw.stride(0), conv_dim, hv,
        BLOCK=BLOCK, HV_PAD=HV_PAD, num_warps=4)
    return store.gdn_beta[slot, :T]
