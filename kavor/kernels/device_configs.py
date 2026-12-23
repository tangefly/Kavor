"""Per-architecture kernel tile/config profiles.

Kernel implementations stay architecture-agnostic; this module owns the
shape/device heuristics so tuning a new GPU family does not scatter magic
numbers across kernel files.  Unknown devices fall back to the portable
(generic Ada-era) configs that shipped before the hardware-abstraction split.
"""

from __future__ import annotations

from dataclasses import dataclass

from kavor.hardware import DeviceSpec, get_device_spec


@dataclass(frozen=True)
class DecodeGemmConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True)
class MoeTritonConfig:
    gate_block_n: int
    gate_block_k: int
    gate_warps: int
    gate_stages: int
    down_block_n: int
    down_block_k: int
    down_warps: int
    down_stages: int


@dataclass(frozen=True)
class HcDecodeConfig:
    down_block_k: int
    down_warps: int
    up_block_d: int
    up_warps: int
    inj_block_k: int
    inj_warps: int
    up_block_k: int


@dataclass(frozen=True)
class GdnDecodeConfig:
    block_v: int
    block_k_tile: int
    num_warps: int
    num_stages: int
    repair_block_v: int
    repair_warps: int
    repair_stages: int


def _spec(spec: DeviceSpec | None) -> DeviceSpec:
    return spec if spec is not None else get_device_spec()


def _fit_divisor(value: int, preferred: int, minimum: int = 32) -> int:
    while preferred > minimum and value % preferred:
        preferred //= 2
    return preferred


def decode_gemm_config(
    m: int, n: int, k: int, spec: DeviceSpec | None = None,
) -> DecodeGemmConfig:
    """Tile config for decode_fp8_linear's INT8 W8A16 kernel.

    Hopper has 2x the memory bandwidth of Ada and far more SMs; the narrow
    N<=2048 shapes were CTA-starved with BN=64, and BK=256 cuts the K-loop
    trip count while keeping 128-wide scale blocks valid.
    """
    hw = _spec(spec)
    if hw.is_hopper:
        if m <= 16:
            block_m = 16
            block_n = 32 if n <= 2048 else 64
            block_k = 256 if (k >= 1024 and k % 256 == 0 and n <= 65536) else 128
            num_stages = 4 if (block_n == 32 and k >= 1024) else 3
            warps = 4
        elif m <= 32:
            block_m, block_n = 16, 64
            block_k = 256 if (k >= 1024 and k % 256 == 0 and n <= 65536) else 128
            num_stages, warps = 3, 4
        else:
            block_m, block_n = 32, 64
            block_k = 256 if (k >= 1024 and k % 256 == 0 and n <= 65536) else 128
            num_stages, warps = 3, 4
        block_n = _fit_divisor(n, block_n)
    else:
        if m <= 16:
            block_m = 16
            block_n = 64 if n >= 8192 else 32
        elif m <= 32:
            block_m, block_n = 16, 64
        else:
            block_m, block_n = 32, 64
        block_k = 128
        num_stages = 3
        warps = 4
        block_n = _fit_divisor(n, block_n, minimum=16)
    return DecodeGemmConfig(block_m, block_n, block_k, warps, num_stages)


def moe_triton_config(
    num_tokens: int,
    hidden_size: int,
    local_inter: int,
    has_scale: bool,
    block_m: int,
    spec: DeviceSpec | None = None,
    *,
    gate_block_n: int | None = None,
    gate_block_k: int | None = None,
    down_block_n: int | None = None,
    down_block_k: int | None = None,
) -> MoeTritonConfig:
    """Tile/pipeline config for the Triton routed-MoE kernels."""
    hw = _spec(spec)
    # Non-FP8 shapes keep the original heuristics (only fp8 block-scale MoE
    # was profiled/tuned here).
    if not has_scale:
        bn = 64 if local_inter % 64 == 0 else 32
        bk = 64 if hidden_size % 64 == 0 else 32
        dbn = 128 if hidden_size % 128 == 0 else 64 if hidden_size % 64 == 0 else 32
        dbk = 64 if local_inter % 64 == 0 else 32
        gate_stages = max(1, min(4, (96 * 1024) // (
            (2 * bn * bk + block_m * bk) * 2)))
        down_stages = 4 if dbn <= 64 else (2 if dbk >= 128 else 3)
        return MoeTritonConfig(
            bn, bk, 4, gate_stages, dbn, dbk,
            4 if block_m <= 16 else 8, down_stages)

    if hw.is_hopper:
        if num_tokens <= 2:
            # Tiny-batch decode is CTA/latency bound; more warps and narrower
            # gate tiles raise occupancy on the sampled experts.
            gbn, gbk, gw, gs = 64, 128, 8, 3
            dbn, dbk, dw, ds = 64, 128, 4, 4
        else:
            gbn = 32
            gbk = 256 if (hidden_size >= 256 and hidden_size % 256 == 0) else 128
            gw, gs = 4, 2
            dbn = 64 if num_tokens <= 16 else 128
            dbk = 128
            dw = 4 if block_m <= 16 else 8
            ds = 4 if dbn <= 64 else 2
        # Keep tile/scale alignment invariants.
        gbn = _fit_divisor(local_inter, gbn, minimum=16)
        dbn = _fit_divisor(hidden_size, dbn, minimum=64)
        gbk = _fit_divisor(hidden_size, gbk, minimum=128)
        dbk = _fit_divisor(local_inter, dbk, minimum=128)
    else:
        gbn = gate_block_n if gate_block_n is not None else (
            32 if local_inter % 64 == 0 and hidden_size % 128 == 0 else 16)
        gbk = gate_block_k if gate_block_k is not None else 128
        dbn = down_block_n if down_block_n is not None else 128
        dbk = down_block_k if down_block_k is not None else 128
        gw = 4
        gs = max(1, min(4, (96 * 1024) // (
            (2 * gbn * gbk + block_m * gbk) * 2)))
        dw = 4 if block_m <= 16 else 8
        ds = 4 if dbn <= 64 else (2 if dbk >= 128 else 3)
    if local_inter % gbn or hidden_size % gbk or hidden_size % dbn or local_inter % dbk:
        raise ValueError(
            f"MoE tile sizes do not divide weight shape: gate=({gbn},{gbk}) "
            f"down=({dbn},{dbk}) inter={local_inter} hidden={hidden_size}")
    return MoeTritonConfig(gbn, gbk, gw, gs, dbn, dbk, dw, ds)


def hc_decode_config(spec: DeviceSpec | None = None) -> HcDecodeConfig:
    """Hyper-connection small-GEMV config.

    The decode kernels fuse bf16 outputs; changing the K-reduction order
    (BLOCK_K/warps) can move values across a bf16 rounding boundary and alter
    greedy decoding.  Keep the tuned baseline values for all architectures
    until a bitwise-verified Hopper profile is available.
    """
    return HcDecodeConfig(
        down_block_k=2048, down_warps=4,
        up_block_d=8, up_warps=4,
        inj_block_k=2048, inj_warps=4, up_block_k=512,
    )


def gdn_decode_config(spec: DeviceSpec | None = None) -> GdnDecodeConfig:
    hw = _spec(spec)
    if hw.is_hopper:
        return GdnDecodeConfig(
            block_v=32, block_k_tile=128, num_warps=2, num_stages=3,
            repair_block_v=32, repair_warps=2, repair_stages=2,
        )
    return GdnDecodeConfig(
        block_v=32, block_k_tile=128, num_warps=2, num_stages=3,
        repair_block_v=32, repair_warps=2, repair_stages=2,
    )


def mxfp8_tile_config(
    m: int, n: int, k: int, spec: DeviceSpec | None = None,
) -> tuple[int, int, int, int, int]:
    """Tile heuristic (BM, BN, BK, warps, stages) for MXFP8 W8A16 linears."""
    hw = _spec(spec)
    if hw.is_hopper:
        if m <= 16:
            # Small-M decode is latency/CTA-count bound: BN=32 doubles the
            # number of CTAs over BN=64 on the shared-expert/DSA shapes and
            # BK=256 halves the K-loop trip count (measured ~15-20% faster).
            bm = 16
            if n <= 512:
                bn, bk, warps, stages = 16, 256, 4, 3
            else:
                bn = 32
                bk = 512 if (k >= 3072 and k % 512 == 0) else 256
                warps, stages = 4, 3
        elif m <= 64:
            # H100 shared memory comfortably holds BK=256 with 2 stages.
            bm, bn, bk, warps, stages = 32, 64, 256, 4, 2
        elif m < 1024:
            bm, bn, bk, warps, stages = 64, 64, 128, 4, 3
        else:
            # Large-M prefill is tensor-core bound. BM=128/BN=128 with a
            # narrow BK=64 and 3 pipeline stages measured ~1.6x faster than
            # the old 64x128x128 config on the NemoChonk shared-expert and
            # DSA QKV shapes (~270-290 TFLOPS vs ~180 TFLOPS).
            bm, bn, bk, warps, stages = 128, 128, 64, 8, 3
    else:
        # Preserve the original Ada-tuned heuristic.
        if m <= 16:
            if n <= 512:
                bn, bk, warps, stages = 16, 128, 4, 3
            elif n <= 2048:
                bn, bk, warps, stages = 64, 128, 4, 3
            else:
                bn, bk, warps, stages = 64, 256, 4, 3
            bm = 16
        elif m <= 64:
            bm, bn, bk, warps, stages = 32, 64, 128, 4, 3
        elif m < 1024:
            bm, bn, bk, warps, stages = 64, 64, 128, 4, 2
        else:
            bm = 64
            bn = 128 if n >= 4096 or n <= 2560 else 64
            bk, warps, stages = 128, 4, 2
    while bn > 16 and n % bn:
        bn //= 2
    while bk > 32 and (k % bk or bk > k):
        bk //= 2
    return bm, bn, bk, warps, stages
