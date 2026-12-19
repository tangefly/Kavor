"""CPU execution of host-resident MoE experts (P2).

The hot path is a small C++/OpenMP shared library compiled on first use and
cached under ``~/.cache/kavor`` (same pattern as ``kavor/utils/fast_gather.py``).
It computes one layer's CPU-routed experts directly from the packed host-store
blobs, so offloaded experts never need to be copied to the GPU.

Supported formats:
* MXFP4 (NemoChonk): E2M1 nibbles + E8M0 scale per 32 columns, clamped ReLU^2.
* FP8 E4M3 blockwise (Qwen3.5/Qwen4): 128x128 block scales, gated SiLU.

A pure-PyTorch reference implementation is kept for tests and when no compiler
is available.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import tempfile

import torch

_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

static inline float bf16_round(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return f; // inf/nan
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    memcpy(&f, &u, 4);
    return f;
}

static inline float e8m0_to_float(uint8_t b) {
    uint32_t bits = ((uint32_t)b) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float fp8_scalar(uint8_t b) {
    uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    uint32_t exp = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0) {
        float v = (float)mant * (1.0f / 512.0f);
        uint32_t bits;
        memcpy(&bits, &v, 4);
        bits ^= sign;
        memcpy(&v, &bits, 4);
        return v;
    }
    if (exp == 15 && mant == 7) {
        uint32_t bits = 0x7FC00000u | sign;
        float v;
        memcpy(&v, &bits, 4);
        return v;
    }
    uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    float v;
    memcpy(&v, &bits, 4);
    return v;
}

#ifdef __AVX512F__
static inline __m512 fp8_decode16(__m128i bytes) {
    __m512i v = _mm512_cvtepu8_epi32(bytes);
    const __m512i m80 = _mm512_set1_epi32(0x80);
    const __m512i m0f = _mm512_set1_epi32(0x0F);
    const __m512i m07 = _mm512_set1_epi32(0x07);
    __m512i sign = _mm512_slli_epi32(_mm512_and_si512(v, m80), 24);
    __m512i exp = _mm512_and_si512(_mm512_srli_epi32(v, 3), m0f);
    __m512i mant = _mm512_and_si512(v, m07);
    __m512i normal_bits = _mm512_or_si512(
        sign,
        _mm512_or_si512(
            _mm512_slli_epi32(_mm512_add_epi32(exp, _mm512_set1_epi32(120)), 23),
            _mm512_slli_epi32(mant, 20)));
    __m512 normal = _mm512_castsi512_ps(normal_bits);
    __m512 sub_mag = _mm512_mul_ps(
        _mm512_cvtepi32_ps(mant), _mm512_set1_ps(1.0f / 512.0f));
    __m512 sub = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_castps_si512(sub_mag), sign));
    __mmask16 is_sub = _mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512());
    __m512 res = _mm512_mask_blend_ps(is_sub, normal, sub);
    __mmask16 is_nan = _mm512_cmpeq_epi32_mask(v, _mm512_set1_epi32(0x7F))
                     | _mm512_cmpeq_epi32_mask(v, _mm512_set1_epi32(0xFF));
    res = _mm512_mask_blend_ps(is_nan, res, _mm512_set1_ps(NAN));
    return res;
}

static inline __m512 mxfp4_decode16(__m128i bytes, __m512 lut, int high) {
    __m512i v = _mm512_cvtepu8_epi32(bytes);
    if (high) v = _mm512_srli_epi32(v, 4);
    v = _mm512_and_si512(v, _mm512_set1_epi32(0x0F));
    return _mm512_permutexvar_ps(v, lut);
}
#endif

static inline void pack_x_row(const float* src, float* dst, int64_t K) {
    // For each 32-wide block store 16 even columns then 16 odd columns.
    for (int64_t kb = 0; kb < K / 32; ++kb) {
        const float* s = src + kb * 32;
        float* d = dst + kb * 32;
        for (int i = 0; i < 16; ++i) {
            d[i] = s[2 * i];
            d[16 + i] = s[2 * i + 1];
        }
    }
}

static inline int64_t packed_pos(int64_t j) {
    int64_t block = j >> 5;
    int64_t off = j & 31;
    return (block << 5) + ((off & 1) ? (16 + (off >> 1)) : (off >> 1));
}

// MXFP4 route kernel with routes sorted/grouped by expert (up to CHUNK rows
// reuse each weight row).
extern "C" int kavor_mxfp4_moe(
    const float* x, int64_t T, int64_t K, int64_t I,
    const int64_t* route_tokens, int64_t R,
    int64_t num_tasks, const int64_t* expert_offsets,
    const uint8_t* const* w1s, const uint8_t* const* s1s,
    const uint8_t* const* w2s, const uint8_t* const* s2s,
    float clamp_v, int32_t has_clamp,
    float* out, float* scratch, int32_t nthreads) {
    if (R <= 0) return 0;
    if (nthreads < 1) nthreads = 1;
    const int64_t Kb = K / 32;
    const int64_t Ib = I / 32;
    float* px_all = scratch;              // [R, K]
    float* act_all = scratch + R * K;     // [R, I]
    static const float LUT_F[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    (void)T;
    constexpr int CHUNK = 8;
    #ifdef __AVX512F__
    alignas(64) static const float LUT_A[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    __m512 lut = _mm512_load_ps(LUT_A);
    #endif
    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < R; ++r) {
            pack_x_row(x + route_tokens[r] * K, px_all + r * K, K);
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int64_t job = 0; job < num_tasks * I; ++job) {
            int64_t g = job / I;
            int64_t j = job - g * I;
            int64_t s0 = expert_offsets[g];
            int64_t e0 = expert_offsets[g + 1];
            if (s0 == e0) continue;
            const uint8_t* wrow = w1s[g] + j * (K / 2);
            const uint8_t* srow = s1s[g] + j * Kb;
            for (int64_t r0 = s0; r0 < e0; r0 += CHUNK) {
                int m = (int)((e0 - r0 < CHUNK) ? (e0 - r0) : CHUNK);
                float h[CHUNK];
                #ifdef __AVX512F__
                __m512 acc[CHUNK];
                for (int q = 0; q < m; ++q) acc[q] = _mm512_setzero_ps();
                for (int64_t kb = 0; kb < Kb; ++kb) {
                    __m128i packed = _mm_loadu_si128(
                        (const __m128i*)(wrow + kb * 16));
                    __m512 wlo = mxfp4_decode16(packed, lut, 0);
                    __m512 whi = mxfp4_decode16(packed, lut, 1);
                    __m512 sc = _mm512_set1_ps(e8m0_to_float(srow[kb]));
                    for (int q = 0; q < m; ++q) {
                        const float* px = px_all + (r0 + q) * K + kb * 32;
                        __m512 xlo = _mm512_loadu_ps(px);
                        __m512 xhi = _mm512_loadu_ps(px + 16);
                        __m512 blk = _mm512_mul_ps(wlo, xlo);
                        blk = _mm512_fmadd_ps(whi, xhi, blk);
                        acc[q] = _mm512_fmadd_ps(blk, sc, acc[q]);
                    }
                }
                for (int q = 0; q < m; ++q) {
                    h[q] = _mm512_reduce_add_ps(acc[q]);
                }
                #else
                for (int q = 0; q < m; ++q) h[q] = 0.0f;
                for (int64_t kb = 0; kb < Kb; ++kb) {
                    const uint8_t* p = wrow + kb * 16;
                    float sc = e8m0_to_float(srow[kb]);
                    for (int q = 0; q < m; ++q) {
                        const float* px = px_all + (r0 + q) * K + kb * 32;
                        double blk = 0.0;
                        for (int i = 0; i < 16; ++i) {
                            uint8_t b = p[i];
                            blk += (double)LUT_F[b & 0xF] * px[i]
                                 + (double)LUT_F[b >> 4] * px[16 + i];
                        }
                        h[q] += (float)(blk * sc);
                    }
                }
                #endif
                int64_t apos = packed_pos(j);
                for (int q = 0; q < m; ++q) {
                    float v = bf16_round(h[q]);
                    if (has_clamp) {
                        v = bf16_round(clamp_v * tanhf(v / clamp_v));
                    }
                    if (v < 0.0f) v = 0.0f;
                    act_all[(r0 + q) * I + apos] = bf16_round(v * v);
                }
            }
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int64_t job = 0; job < num_tasks * K; ++job) {
            int64_t g = job / K;
            int64_t o = job - g * K;
            int64_t s0 = expert_offsets[g];
            int64_t e0 = expert_offsets[g + 1];
            if (s0 == e0) continue;
            const uint8_t* wrow = w2s[g] + o * (I / 2);
            const uint8_t* srow = s2s[g] + o * Ib;
            for (int64_t r0 = s0; r0 < e0; r0 += CHUNK) {
                int m = (int)((e0 - r0 < CHUNK) ? (e0 - r0) : CHUNK);
                float res[CHUNK];
                #ifdef __AVX512F__
                __m512 acc[CHUNK];
                for (int q = 0; q < m; ++q) acc[q] = _mm512_setzero_ps();
                for (int64_t kb = 0; kb < Ib; ++kb) {
                    __m128i packed = _mm_loadu_si128(
                        (const __m128i*)(wrow + kb * 16));
                    __m512 wlo = mxfp4_decode16(packed, lut, 0);
                    __m512 whi = mxfp4_decode16(packed, lut, 1);
                    __m512 sc = _mm512_set1_ps(e8m0_to_float(srow[kb]));
                    for (int q = 0; q < m; ++q) {
                        const float* act = act_all + (r0 + q) * I + kb * 32;
                        __m512 xlo = _mm512_loadu_ps(act);
                        __m512 xhi = _mm512_loadu_ps(act + 16);
                        __m512 blk = _mm512_mul_ps(wlo, xlo);
                        blk = _mm512_fmadd_ps(whi, xhi, blk);
                        acc[q] = _mm512_fmadd_ps(blk, sc, acc[q]);
                    }
                }
                for (int q = 0; q < m; ++q) {
                    res[q] = _mm512_reduce_add_ps(acc[q]);
                }
                #else
                for (int q = 0; q < m; ++q) res[q] = 0.0f;
                for (int64_t kb = 0; kb < Ib; ++kb) {
                    const uint8_t* p = wrow + kb * 16;
                    float sc = e8m0_to_float(srow[kb]);
                    for (int q = 0; q < m; ++q) {
                        const float* act = act_all + (r0 + q) * I + kb * 32;
                        double blk = 0.0;
                        for (int i = 0; i < 16; ++i) {
                            uint8_t b = p[i];
                            blk += (double)LUT_F[b & 0xF] * act[i]
                                 + (double)LUT_F[b >> 4] * act[16 + i];
                        }
                        res[q] += (float)(blk * sc);
                    }
                }
                #endif
                for (int q = 0; q < m; ++q) {
                    out[(r0 + q) * K + o] = res[q];
                }
            }
        }
    }
    return 0;
}

// FP8 E4M3 blockwise (128x128) route kernel. H = hidden, L = local_inter.
extern "C" int kavor_fp8_moe(
    const float* x, int64_t T, int64_t H,
    const int64_t* route_tokens, const int32_t* route_expert_idx, int64_t R,
    const uint8_t* const* gate_up, const float* const* gate_up_scale,
    const uint8_t* const* down, const float* const* down_scale,
    int64_t L,
    float* out, float* scratch, int32_t nthreads) {
    if (R <= 0) return 0;
    if (nthreads < 1) nthreads = 1;
    const int64_t Hk = H / 128;
    const int64_t Lk = L / 128;
    float* act_all = scratch; // [R, L]
    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for collapse(2) schedule(static)
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t l = 0; l < L; ++l) {
                int32_t ei = route_expert_idx[r];
                const float* xrow = x + route_tokens[r] * H;
                const uint8_t* grow = gate_up[ei] + l * H;
                const uint8_t* urow = gate_up[ei] + (L + l) * H;
                const float* gs = gate_up_scale[ei] + (l / 128) * Hk;
                const float* us = gate_up_scale[ei] + ((L + l) / 128) * Hk;
                float acc_g = 0.0f, acc_u = 0.0f;
                for (int64_t kb = 0; kb < Hk; ++kb) {
                    #ifdef __AVX512F__
                    __m512 bg = _mm512_setzero_ps();
                    __m512 bu = _mm512_setzero_ps();
                    for (int chunk = 0; chunk < 8; ++chunk) {
                        int64_t off = kb * 128 + chunk * 16;
                        __m512 xv = _mm512_loadu_ps(xrow + off);
                        __m128i gb = _mm_loadu_si128(
                            (const __m128i*)(grow + off));
                        __m128i ub = _mm_loadu_si128(
                            (const __m128i*)(urow + off));
                        __m512 wg = fp8_decode16(gb);
                        __m512 wu = fp8_decode16(ub);
                        bg = _mm512_fmadd_ps(wg, xv, bg);
                        bu = _mm512_fmadd_ps(wu, xv, bu);
                    }
                    acc_g += _mm512_reduce_add_ps(bg) * gs[kb];
                    acc_u += _mm512_reduce_add_ps(bu) * us[kb];
                    #else
                    float bg = 0.0f, bu = 0.0f;
                    const uint8_t* gp = grow + kb * 128;
                    const uint8_t* up = urow + kb * 128;
                    const float* xp = xrow + kb * 128;
                    for (int i = 0; i < 128; ++i) {
                        bg += fp8_scalar(gp[i]) * xp[i];
                        bu += fp8_scalar(up[i]) * xp[i];
                    }
                    acc_g += bg * gs[kb];
                    acc_u += bu * us[kb];
                    #endif
                }
                float y = acc_g * (1.0f / (1.0f + expf(-acc_g))) * acc_u;
                act_all[r * L + l] = bf16_round(y);
            }
        }
        #pragma omp barrier
        #pragma omp for collapse(2) schedule(static)
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t o = 0; o < H; ++o) {
                int32_t ei = route_expert_idx[r];
                const float* act = act_all + r * L;
                const uint8_t* drow = down[ei] + o * L;
                const float* ds = down_scale[ei] + (o / 128) * Lk;
                float acc = 0.0f;
                for (int64_t kb = 0; kb < Lk; ++kb) {
                    #ifdef __AVX512F__
                    __m512 ba = _mm512_setzero_ps();
                    for (int chunk = 0; chunk < 8; ++chunk) {
                        int64_t off = kb * 128 + chunk * 16;
                        __m512 av = _mm512_loadu_ps(act + off);
                        __m128i db = _mm_loadu_si128(
                            (const __m128i*)(drow + off));
                        __m512 wv = fp8_decode16(db);
                        ba = _mm512_fmadd_ps(wv, av, ba);
                    }
                    acc += _mm512_reduce_add_ps(ba) * ds[kb];
                    #else
                    float ba = 0.0f;
                    const uint8_t* dp = drow + kb * 128;
                    const float* ap = act + kb * 128;
                    for (int i = 0; i < 128; ++i) {
                        ba += fp8_scalar(dp[i]) * ap[i];
                    }
                    acc += ba * ds[kb];
                    #endif
                }
                out[r * H + o] = bf16_round(acc);
            }
        }
    }
    return 0;
}
"""

_LIB = None
_TRIED = False


def _cache_dir() -> str:
    base = os.environ.get("KAVOR_CACHE_DIR")
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "kavor")
    path = os.path.join(base, "cpu_moe")
    os.makedirs(path, exist_ok=True)
    return path


def _build_library():
    directory = _cache_dir()
    digest = hashlib.sha1(_SOURCE.encode()).hexdigest()[:12]
    so_path = os.path.join(directory, f"cpu_moe_{digest}.so")
    if os.path.isfile(so_path):
        return ctypes.CDLL(so_path)
    lock_path = so_path + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.isfile(so_path):
            return ctypes.CDLL(so_path)
        src_path = os.path.join(directory, f"cpu_moe_{digest}.cpp")
        with open(src_path, "w") as f:
            f.write(_SOURCE)
        fd, tmp_so = tempfile.mkstemp(
            prefix="cpu_moe_", suffix=".so", dir=directory)
        os.close(fd)
        try:
            subprocess.run(
                ["g++", "-O3", "-std=c++17", "-march=native", "-fopenmp",
                 "-shared", "-fPIC", "-o", tmp_so, src_path],
                check=True, capture_output=True)
            os.replace(tmp_so, so_path)
        finally:
            if os.path.exists(tmp_so):
                os.unlink(tmp_so)
    return ctypes.CDLL(so_path)


def _lib():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("KAVOR_CPU_MOE_TORCH"):
        return None
    try:
        lib = _build_library()
        c_vp = ctypes.c_void_p
        c_i64 = ctypes.c_int64
        c_i32 = ctypes.c_int32
        c_f32 = ctypes.c_float
        lib.kavor_mxfp4_moe.argtypes = [
            c_vp, c_i64, c_i64, c_i64,
            c_vp, c_i64, c_i64, c_vp,
            c_vp, c_vp, c_vp, c_vp,
            c_f32, c_i32, c_vp, c_vp, c_i32,
        ]
        lib.kavor_mxfp4_moe.restype = ctypes.c_int
        lib.kavor_fp8_moe.argtypes = [
            c_vp, c_i64, c_i64,
            c_vp, c_vp, c_i64,
            c_vp, c_vp, c_vp, c_vp,
            c_i64, c_vp, c_vp, c_i32,
        ]
        lib.kavor_fp8_moe.restype = ctypes.c_int
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def _ptr_array(tensors):
    arr = (ctypes.c_void_p * len(tensors))()
    for i, t in enumerate(tensors):
        arr[i] = t if isinstance(t, int) else t.data_ptr()
    return arr


def physical_cpu_threads() -> int:
    """Number of physical CPU cores (ignores SMT siblings)."""
    try:
        pairs = set()
        phys = core = None
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                elif line.strip() == "":
                    if phys is not None and core is not None:
                        pairs.add((phys, core))
                    phys = core = None
        if pairs:
            return max(1, len(pairs))
    except OSError:
        pass
    return max(1, (os.cpu_count() or 8) // 2)


def default_cpu_threads(tp_size: int = 1) -> int:
    return max(1, physical_cpu_threads() // max(1, int(tp_size)))


def _nthreads(value):
    if value is not None and int(value) > 0:
        return int(value)
    return default_cpu_threads()


def mxfp4_moe_host(
    x_cpu: torch.Tensor,
    w1_list,
    s1_list,
    w2_list,
    s2_list,
    route_experts,
    route_tokens,
    local_inter: int,
    latent: int,
    clamp: float | None,
    *,
    expert_offsets=None,
    out: torch.Tensor | None = None,
    scratch: torch.Tensor | None = None,
    nthreads: int | None = None,
) -> torch.Tensor:
    """Evaluate MXFP4 routes on CPU; returns [R, latent] float32.

    ``route_experts`` must be grouped by local expert (non-decreasing) and
    indexes ``w1_list``; ``route_tokens`` indexes rows of ``x_cpu``.
    """
    R = len(route_experts)
    if out is None:
        out = torch.empty((R, latent), dtype=torch.float32, device="cpu")
    if R == 0:
        return out
    assert out.shape == (R, latent) and out.dtype == torch.float32
    assert out.is_contiguous()
    x_cont = x_cpu.detach()
    if x_cont.is_cuda:
        x_cont = x_cont.to("cpu")
    if not x_cont.is_contiguous():
        x_cont = x_cont.contiguous()
    lib = _lib()
    if lib is None:
        w1_t = [t if not isinstance(t, int) else None for t in w1_list]
        if any(t is None for t in w1_t):
            raise RuntimeError(
                "raw pointer weights require the compiled CPU MoE library")
        route_tokens_t = torch.tensor(
            route_tokens, dtype=torch.int64, device="cpu")
        route_experts_t = torch.tensor(
            route_experts, dtype=torch.int32, device="cpu")
        return _mxfp4_reference(
            x_cont, w1_t, s1_list, w2_list, s2_list,
            route_tokens_t, route_experts_t, out, clamp)
    num_tasks = len(w1_list)
    if expert_offsets is None:
        counts = [0] * num_tasks
        prev = -1
        for e in route_experts:
            e = int(e)
            if e < prev or e >= num_tasks:
                raise ValueError(
                    "route_experts must be non-decreasing local indices in "
                    f"[0,{num_tasks})")
            prev = e
            counts[e] += 1
        head = [0]
        for c in counts:
            head.append(head[-1] + c)
        expert_offsets = head
    if len(expert_offsets) != num_tasks + 1:
        raise ValueError(
            f"expert_offsets must have {num_tasks + 1} entries, got "
            f"{len(expert_offsets)}")
    if int(expert_offsets[-1]) != R:
        raise ValueError(
            f"expert_offsets[-1]={expert_offsets[-1]} does not match R={R}")
    tokens_arr = (ctypes.c_int64 * R)(*[int(t) for t in route_tokens])
    offsets_arr = (ctypes.c_int64 * len(expert_offsets))(
        *[int(v) for v in expert_offsets])
    need = R * (latent + local_inter)
    if scratch is None or scratch.numel() < need or not scratch.is_contiguous():
        scratch = torch.empty(need, dtype=torch.float32, device="cpu")
    else:
        scratch = scratch[:need]
    w1_arr = _ptr_array(w1_list)
    s1_arr = _ptr_array(s1_list)
    w2_arr = _ptr_array(w2_list)
    s2_arr = _ptr_array(s2_list)
    lib.kavor_mxfp4_moe(
        x_cont.data_ptr(), int(x_cont.shape[0]), int(latent),
        int(local_inter), ctypes.cast(tokens_arr, ctypes.c_void_p), int(R),
        int(num_tasks), ctypes.cast(offsets_arr, ctypes.c_void_p),
        ctypes.cast(w1_arr, ctypes.c_void_p),
        ctypes.cast(s1_arr, ctypes.c_void_p),
        ctypes.cast(w2_arr, ctypes.c_void_p),
        ctypes.cast(s2_arr, ctypes.c_void_p),
        float(clamp) if clamp is not None else 0.0,
        1 if clamp is not None else 0,
        out.data_ptr(), scratch.data_ptr(), int(_nthreads(nthreads)))
    return out


def _mxfp4_reference(x, w1_list, s1_list, w2_list, s2_list,
                     route_tokens, route_experts, out, clamp=None):
    from kavor.kernels.mxfp4_moe import dequant_mxfp4
    w1_deq = [dequant_mxfp4(w1_list[i].cpu(), s1_list[i].cpu())
              for i in range(len(w1_list))]
    w2_deq = [dequant_mxfp4(w2_list[i].cpu(), s2_list[i].cpu())
              for i in range(len(w2_list))]
    for r in range(len(route_experts)):
        e = int(route_experts[r])
        xr = x[int(route_tokens[r])].float()
        h = xr @ w1_deq[e].t()
        # Match the GPU kernel's bf16 rounding points.
        v = h.to(torch.bfloat16).float()
        if clamp is not None:
            c = clamp
            v = (c * torch.tanh(v / c)).to(torch.bfloat16).float()
        v = torch.relu(v)
        y = (v * v).to(torch.bfloat16).float()
        out[r] = y @ w2_deq[e].t()
    return out


def fp8_moe_host(
    x_cpu: torch.Tensor,
    gate_up_list,
    gate_up_scale_list,
    down_list,
    down_scale_list,
    route_experts,
    route_tokens,
    local_inter: int,
    hidden: int,
    *,
    out: torch.Tensor | None = None,
    nthreads: int | None = None,
) -> torch.Tensor:
    """Evaluate FP8 blockwise routes on CPU; returns [R, hidden] float32."""
    R = len(route_experts)
    if out is None:
        out = torch.empty((R, hidden), dtype=torch.float32, device="cpu")
    if R == 0:
        return out
    assert out.shape == (R, hidden) and out.dtype == torch.float32
    assert out.is_contiguous()
    x_cont = x_cpu.detach().to("cpu").contiguous()
    route_tokens_t = torch.tensor(
        route_tokens, dtype=torch.int64, device="cpu")
    route_experts_t = torch.tensor(
        route_experts, dtype=torch.int32, device="cpu")
    lib = _lib()
    if lib is None:
        return _fp8_reference(
            x_cont, gate_up_list, gate_up_scale_list, down_list,
            down_scale_list, route_tokens_t, route_experts_t, out)
    scratch = torch.empty(
        R * local_inter, dtype=torch.float32, device="cpu")
    gu_arr = _ptr_array(gate_up_list)
    gus_arr = _ptr_array(gate_up_scale_list)
    d_arr = _ptr_array(down_list)
    ds_arr = _ptr_array(down_scale_list)
    lib.kavor_fp8_moe(
        x_cont.data_ptr(), int(x_cont.shape[0]), int(hidden),
        route_tokens_t.data_ptr(), route_experts_t.data_ptr(), int(R),
        ctypes.cast(gu_arr, ctypes.c_void_p),
        ctypes.cast(gus_arr, ctypes.c_void_p),
        ctypes.cast(d_arr, ctypes.c_void_p),
        ctypes.cast(ds_arr, ctypes.c_void_p),
        int(local_inter), out.data_ptr(), scratch.data_ptr(),
        int(_nthreads(nthreads)))
    return out


def _fp8_reference(x, gate_up_list, gate_up_scale_list, down_list,
                   down_scale_list, route_tokens, route_experts, out):
    import torch.nn.functional as F
    H = gate_up_list[0].shape[1]
    L = down_list[0].shape[1]
    for r in range(len(route_experts)):
        e = int(route_experts[r])
        gu = gate_up_list[e].float() * gate_up_scale_list[e].float().repeat_interleave(
            128, dim=0).repeat_interleave(128, dim=1)[:2 * L, :H]
        dn = down_list[e].float() * down_scale_list[e].float().repeat_interleave(
            128, dim=0).repeat_interleave(128, dim=1)[:H, :L]
        xr = x[int(route_tokens[r])].float()
        gate, up = (xr @ gu.t()).split(L, dim=-1)
        y = (F.silu(gate) * up).to(torch.bfloat16).float()
        out[r] = (y @ dn.t()).to(torch.bfloat16).float()
    return out
