"""Device capability / kernel-profile selection tests (CPU-safe)."""

import pytest

from kavor.hardware import DeviceSpec
from kavor.kernels.device_configs import (
    decode_gemm_config,
    hc_decode_config,
    moe_triton_config,
    mxfp8_tile_config,
)


def _spec(cc, family, name=None):
    return DeviceSpec(
        name=name or f"sm{cc[0]}{cc[1]}", capability=cc, family=family,
        sm_count=114, vram_bytes=80 << 30, smem_per_sm=233472,
        memory_bandwidth_gbps=2000.0,
    )


def test_device_spec_capability_flags():
    ada = _spec((8, 9), "ada")
    hopper = _spec((9, 0), "hopper")
    blackwell = _spec((10, 0), "blackwell")
    assert ada.supports_fp8 and not ada.supports_wgmma
    assert hopper.supports_fp8 and hopper.supports_tma and hopper.supports_wgmma
    assert blackwell.supports_fp8 and blackwell.supports_tma
    assert not blackwell.supports_wgmma


def test_forced_device_profile(monkeypatch):
    from kavor.hardware import get_device_spec

    monkeypatch.setenv("KAVOR_FORCE_DEVICE_PROFILE", "sm90")
    hw = get_device_spec()
    assert hw.family == "hopper" and hw.supports_wgmma
    monkeypatch.setenv("KAVOR_FORCE_DEVICE_PROFILE", "sm89")
    assert get_device_spec().family == "ada"
    monkeypatch.setenv("KAVOR_FORCE_DEVICE_PROFILE", "cpu")
    assert get_device_spec().family == "cpu"
    monkeypatch.delenv("KAVOR_FORCE_DEVICE_PROFILE")


def test_decode_gemm_profiles():
    hopper = _spec((9, 0), "hopper")
    ada = _spec((8, 9), "ada")
    h = decode_gemm_config(1, 2048, 4096, hopper)
    a = decode_gemm_config(1, 2048, 4096, ada)
    assert (h.block_m, h.block_n, h.block_k, h.num_stages) == (16, 32, 256, 4)
    assert (a.block_m, a.block_n, a.block_k, a.num_stages) == (16, 32, 128, 3)
    # Huge lm_head keeps the bandwidth-friendlier BK=128 on Hopper.
    lm = decode_gemm_config(1, 248320, 2048, hopper)
    assert lm.block_k == 128 and lm.block_n == 64


def test_moe_triton_profiles():
    hopper = _spec((9, 0), "hopper")
    ada = _spec((8, 9), "ada")
    small = moe_triton_config(1, 2048, 512, True, 16, hopper)
    assert small.gate_block_n <= 64 and small.down_block_n <= 128
    assert small.gate_warps == 8 and small.gate_stages == 3
    mid = moe_triton_config(8, 2048, 512, True, 16, hopper)
    assert mid.gate_block_k == 256 and mid.down_block_n == 64
    old = moe_triton_config(8, 2048, 512, True, 16, ada)
    assert old.gate_block_k == 128 and old.down_block_n == 128
    # Non-divisible expert geometry must fail loudly instead of reading OOB.
    with pytest.raises(ValueError):
        moe_triton_config(1, 2000, 500, True, 16, hopper)


def test_mxfp8_and_hc_profiles():
    hopper = _spec((9, 0), "hopper")
    ada = _spec((8, 9), "ada")
    assert mxfp8_tile_config(1, 4096, 2048, hopper)[2] == 256
    assert mxfp8_tile_config(1, 4096, 2048, ada)[2] == 256
    assert mxfp8_tile_config(64, 4096, 2048, hopper)[2] == 256
    assert mxfp8_tile_config(64, 4096, 2048, ada)[2] == 128
    # HC profile stays on the bitwise-verified baseline values.
    hc = hc_decode_config(hopper)
    assert (hc.down_block_k, hc.up_block_d, hc.inj_block_k) == (2048, 8, 2048)
