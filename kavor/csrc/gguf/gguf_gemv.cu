// Native GGUF low-bit GEMV (decode M=1), W1.5A8 dp4a GEMV, and dequant
// kernels. Supported ggml types: IQ1_S(19), IQ2_XXS(16), IQ1_M(29),
// IQ2_XS(17), IQ2_S(22), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
// IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ4_XS(23), Q8_0(8).
//
// Block layouts are the file's native layout (no repack); codebooks/sign
// masks/kvalues are uploaded once via set_tables() and copied into per-block
// shared memory so lookups avoid global random-access paths.
//
// Every kernel uses one warp per output row and lane l owns weights 8l..8l+7
// of each 256-weight block. The dp4a kernels quantize activations per 32
// elements to int8 (one scale per 4 lanes) and compute integer dot products
// with decoded weight codes.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <tuple>

namespace {

constexpr int kBlockWeights = 256;
constexpr int kWarpsPerBlock = 8;

constexpr int QT_IQ1_S = 19;
constexpr int QT_IQ2_XXS = 16;
constexpr int QT_IQ1_M = 29;
constexpr int QT_IQ2_XS = 17;
constexpr int QT_IQ2_S = 22;
constexpr int QT_Q2_K = 10;
constexpr int QT_Q3_K = 11;
constexpr int QT_Q8_0 = 8;
constexpr int QT_IQ3_XXS = 18;
constexpr int QT_IQ3_S = 21;
constexpr int QT_IQ4_XS = 23;
constexpr int QT_Q4_K = 12;
constexpr int QT_Q5_K = 13;
constexpr int QT_Q6_K = 14;
constexpr int QT_IQ4_NL = 20;

struct Tables {
  const uint32_t* iq1s_nib;     // [2048] 4-bit value+1 fields (0..3 low, 4..7 high)
  const int8_t* iq2xxs_grid;    // [256 * 8]
  const int8_t* iq2xs_grid;     // [512 * 8]
  const int8_t* iq2s_grid;      // [1024 * 8]
  const uint64_t* sign_masks8;  // [256] expanded sign bytes for 8-bit sign mask
  const uint64_t* ksigns_masks; // [128] expanded ksigns 7-bit -> sign bytes
  const int8_t* iq3xxs_grid;    // [256 * 4]
  const int8_t* iq3s_grid;      // [512 * 4]
  const uint16_t* iq4xs_lut;    // [256] packed pair lookup into kvalues_iq4nl
};

struct LaneTables {
  const uint32_t* iq1s_nib;
  const int8_t* grid8;
  const uint32_t* grid4;
  const uint64_t* masks;
  const uint16_t* lut;
};

Tables g_tables{};
torch::Tensor g_t_nib, g_t_xxs, g_t_xs, g_t_s, g_t_sm, g_t_km,
    g_t_iq3xxs, g_t_iq3s, g_t_iq4lut;

template <int QT> struct BlockTraits;
template <> struct BlockTraits<QT_IQ1_S>   { static constexpr int kBytes = 50; };
template <> struct BlockTraits<QT_IQ2_XXS> { static constexpr int kBytes = 66; };
template <> struct BlockTraits<QT_IQ1_M>   { static constexpr int kBytes = 56; };
template <> struct BlockTraits<QT_IQ2_XS>  { static constexpr int kBytes = 74; };
template <> struct BlockTraits<QT_IQ2_S>   { static constexpr int kBytes = 82; };
template <> struct BlockTraits<QT_Q2_K>    { static constexpr int kBytes = 84; };
template <> struct BlockTraits<QT_IQ3_XXS> { static constexpr int kBytes = 98; };
template <> struct BlockTraits<QT_IQ3_S>   { static constexpr int kBytes = 110; };
template <> struct BlockTraits<QT_IQ4_XS>  { static constexpr int kBytes = 136; };
template <> struct BlockTraits<QT_Q8_0>    { static constexpr int kBytes = 272; };
template <> struct BlockTraits<QT_Q3_K>    { static constexpr int kBytes = 112; };
template <> struct BlockTraits<QT_Q4_K>    { static constexpr int kBytes = 144; };
template <> struct BlockTraits<QT_Q5_K>    { static constexpr int kBytes = 176; };
template <> struct BlockTraits<QT_Q6_K>    { static constexpr int kBytes = 224; };
template <> struct BlockTraits<QT_IQ4_NL>  { static constexpr int kBytes = 144; };

template <int QT> struct SharedBytes;
template <> struct SharedBytes<QT_IQ1_S>   { static constexpr int kBytes = 2048 * 4; };
template <> struct SharedBytes<QT_IQ1_M>   { static constexpr int kBytes = 2048 * 4; };
template <> struct SharedBytes<QT_IQ2_XXS> { static constexpr int kBytes = 256 * 8 + 128 * 8; };
template <> struct SharedBytes<QT_IQ2_XS>  { static constexpr int kBytes = 512 * 8 + 128 * 8; };
template <> struct SharedBytes<QT_IQ2_S>   { static constexpr int kBytes = 1024 * 8 + 256 * 8; };
template <> struct SharedBytes<QT_Q2_K>    { static constexpr int kBytes = 0; };
template <> struct SharedBytes<QT_IQ3_XXS> { static constexpr int kBytes = 256 * 4 + 128 * 8; };
template <> struct SharedBytes<QT_IQ3_S>   { static constexpr int kBytes = 512 * 4 + 256 * 8; };
template <> struct SharedBytes<QT_IQ4_XS>  { static constexpr int kBytes = 256 * 2; };
template <> struct SharedBytes<QT_Q8_0>    { static constexpr int kBytes = 0; };
template <> struct SharedBytes<QT_Q3_K>    { static constexpr int kBytes = 0; };
template <> struct SharedBytes<QT_Q4_K>    { static constexpr int kBytes = 0; };
template <> struct SharedBytes<QT_Q5_K>    { static constexpr int kBytes = 0; };
template <> struct SharedBytes<QT_Q6_K>    { static constexpr int kBytes = 0; };
template <> struct SharedBytes<QT_IQ4_NL>  { static constexpr int kBytes = 256 * 2; };

__device__ __forceinline__ uint16_t ld_u16a(const uint8_t* p) {
  return *reinterpret_cast<const uint16_t*>(p);
}
__device__ __forceinline__ float ld_f16(const uint8_t* p) {
  __half h; memcpy(&h, p, 2); return __half2float(h);
}
__device__ __forceinline__ float f16_bits_to_float(uint16_t bits) {
  __half h; memcpy(&h, &bits, 2); return __half2float(h);
}

__device__ __forceinline__ void scale_min_k4(
    int j, const uint8_t* q, int& d, int& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

__device__ __forceinline__ int q3_scale_at(const uint8_t* scales, int is) {
  const int b = is & 7;
  const int low = (scales[b] >> (4 * ((is >> 3) & 1))) & 0xF;
  const int high = (scales[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
  return (low | (high << 4)) - 32;
}

__device__ __forceinline__ void stage_shared(
    uint8_t* smem, int offset, const void* src, int nbytes, int tid, int nthreads) {
  const uint4* s = reinterpret_cast<const uint4*>(src);
  uint4* d = reinterpret_cast<uint4*>(smem + offset);
  const int n = nbytes >> 4;
  for (int i = tid; i < n; i += nthreads) d[i] = s[i];
}

template <int QT>
__device__ __forceinline__ void load_shared_tables(
    uint8_t* smem, const Tables& t, int tid, int nthreads, LaneTables& lt) {
  lt = LaneTables{nullptr, nullptr, nullptr, nullptr, nullptr};
  if constexpr (QT == QT_IQ1_S || QT == QT_IQ1_M) {
    stage_shared(smem, 0, t.iq1s_nib, 2048 * 4, tid, nthreads);
    lt.iq1s_nib = reinterpret_cast<const uint32_t*>(smem);
  } else if constexpr (QT == QT_IQ2_XXS) {
    stage_shared(smem, 0, t.iq2xxs_grid, 256 * 8, tid, nthreads);
    stage_shared(smem, 256 * 8, t.ksigns_masks, 128 * 8, tid, nthreads);
    lt.grid8 = reinterpret_cast<const int8_t*>(smem);
    lt.masks = reinterpret_cast<const uint64_t*>(smem + 256 * 8);
  } else if constexpr (QT == QT_IQ2_XS) {
    stage_shared(smem, 0, t.iq2xs_grid, 512 * 8, tid, nthreads);
    stage_shared(smem, 512 * 8, t.ksigns_masks, 128 * 8, tid, nthreads);
    lt.grid8 = reinterpret_cast<const int8_t*>(smem);
    lt.masks = reinterpret_cast<const uint64_t*>(smem + 512 * 8);
  } else if constexpr (QT == QT_IQ2_S) {
    stage_shared(smem, 0, t.iq2s_grid, 1024 * 8, tid, nthreads);
    stage_shared(smem, 1024 * 8, t.sign_masks8, 256 * 8, tid, nthreads);
    lt.grid8 = reinterpret_cast<const int8_t*>(smem);
    lt.masks = reinterpret_cast<const uint64_t*>(smem + 1024 * 8);
  } else if constexpr (QT == QT_IQ3_XXS) {
    stage_shared(smem, 0, t.iq3xxs_grid, 256 * 4, tid, nthreads);
    stage_shared(smem, 256 * 4, t.ksigns_masks, 128 * 8, tid, nthreads);
    lt.grid4 = reinterpret_cast<const uint32_t*>(smem);
    lt.masks = reinterpret_cast<const uint64_t*>(smem + 256 * 4);
  } else if constexpr (QT == QT_IQ3_S) {
    stage_shared(smem, 0, t.iq3s_grid, 512 * 4, tid, nthreads);
    stage_shared(smem, 512 * 4, t.sign_masks8, 256 * 8, tid, nthreads);
    lt.grid4 = reinterpret_cast<const uint32_t*>(smem);
    lt.masks = reinterpret_cast<const uint64_t*>(smem + 512 * 4);
  } else if constexpr (QT == QT_IQ4_XS || QT == QT_IQ4_NL) {
    stage_shared(smem, 0, t.iq4xs_lut, 256 * 2, tid, nthreads);
    lt.lut = reinterpret_cast<const uint16_t*>(smem);
  }
}

__device__ __forceinline__ int signed_grid4(uint32_t grid, uint32_t mask) {
  return static_cast<int>((grid ^ mask) + (mask & 0x01010101u));
}

// Decode 8 weights (positions lane*8 .. lane*8+7) as floats from a block.
template <int QT>
__device__ __forceinline__ void decode_lane8(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]);

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ1_S>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const float d = ld_f16(blk);
  const uint16_t qh = ld_u16a(blk + 34 + 2 * (lane >> 2));
  const int sub = lane & 3;
  const float a = d * (2.0f * static_cast<float>((qh >> 12) & 7) + 1.0f);
  const float dterm = (qh & 0x8000) ? -1.125f : -0.875f;
  const uint16_t idx = static_cast<uint16_t>(blk[2 + lane])
                       | static_cast<uint16_t>(((qh >> (3 * sub)) & 7) << 8);
  const uint32_t g = lt.iq1s_nib[idx];
  const uint32_t lo = g & 0x0F0F0F0Fu;
  const uint32_t hi = (g >> 4) & 0x0F0F0F0Fu;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = a * (static_cast<float>((lo >> (8 * j)) & 0xF) + dterm);
    out[j + 4] = a * (static_cast<float>((hi >> (8 * j)) & 0xF) + dterm);
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ1_M>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const uint2 sw64 = *reinterpret_cast<const uint2*>(blk + 48);
  const uint16_t d_bits = static_cast<uint16_t>(
      ((sw64.x >> 12) & 0xF) | (((sw64.x >> 28) & 0xF) << 4) |
      (((sw64.y >> 12) & 0xF) << 8) | (((sw64.y >> 28) & 0xF) << 12));
  const float d = f16_bits_to_float(d_bits);
  const int s16 = lane >> 1;
  const uint32_t sel = (s16 & 8) ? sw64.y : sw64.x;
  const uint32_t sw = (s16 & 4) ? (sel >> 16) : (sel & 0xFFFFu);
  const float scale_val = static_cast<float>((sw >> (3 * (s16 & 3))) & 7);
  const float a = d * (2.0f * scale_val + 1.0f);
  const uint8_t qh_byte = blk[32 + (lane >> 1)];
  const int nib = (qh_byte >> (4 * (lane & 1))) & 0xF;
  const float dterm = (nib & 8) ? -1.125f : -0.875f;
  const uint16_t idx = static_cast<uint16_t>(blk[lane])
                       | static_cast<uint16_t>((nib & 7) << 8);
  const uint32_t g = lt.iq1s_nib[idx];
  const uint32_t lo = g & 0x0F0F0F0Fu;
  const uint32_t hi = (g >> 4) & 0x0F0F0F0Fu;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = a * (static_cast<float>((lo >> (8 * j)) & 0xF) + dterm);
    out[j + 4] = a * (static_cast<float>((hi >> (8 * j)) & 0xF) + dterm);
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ2_XXS>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const float d = ld_f16(blk);
  const int g = lane >> 2;
  const int sub = lane & 3;
  const uint8_t* qs = blk + 2 + g * 8;
  const uint32_t grid_idx = qs[sub];
  const uint32_t qs1 = static_cast<uint32_t>(ld_u16a(qs + 4))
                       | (static_cast<uint32_t>(ld_u16a(qs + 6)) << 16);
  const int sc = (qs1 >> 28) & 0xF;
  const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
  const uint64_t mm = lt.masks[(qs1 >> (7 * sub)) & 0x7F];
  const uint2 gv = reinterpret_cast<const uint2*>(lt.grid8)[grid_idx];
  const int slo = signed_grid4(gv.x, static_cast<uint32_t>(mm));
  const int shi = signed_grid4(gv.y, static_cast<uint32_t>(mm >> 32));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = db * static_cast<float>(static_cast<int8_t>((slo >> (8 * j)) & 0xFF));
    out[j + 4] = db * static_cast<float>(static_cast<int8_t>((shi >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ2_XS>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const float d = ld_f16(blk);
  const uint16_t q = ld_u16a(blk + 2 + 2 * lane);
  const uint32_t grid_idx = q & 511;
  const uint8_t sc_byte = blk[66 + (lane >> 2)];
  const int sc = (sc_byte >> (4 * ((lane >> 1) & 1))) & 0xF;
  const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
  const uint64_t mm = lt.masks[(q >> 9) & 0x7F];
  const uint2 gv = reinterpret_cast<const uint2*>(lt.grid8)[grid_idx];
  const int slo = signed_grid4(gv.x, static_cast<uint32_t>(mm));
  const int shi = signed_grid4(gv.y, static_cast<uint32_t>(mm >> 32));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = db * static_cast<float>(static_cast<int8_t>((slo >> (8 * j)) & 0xFF));
    out[j + 4] = db * static_cast<float>(static_cast<int8_t>((shi >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ2_S>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const float d = ld_f16(blk);
  const uint8_t low = blk[2 + lane];
  const uint8_t sign_byte = blk[34 + lane];
  const uint8_t qh_byte = blk[66 + (lane >> 2)];
  const uint32_t high = (qh_byte >> (2 * (lane & 3))) & 3;
  const uint32_t grid_idx = static_cast<uint32_t>(low) | (high << 8);
  const uint8_t sc_byte = blk[74 + (lane >> 2)];
  const int sc = (sc_byte >> (4 * ((lane >> 1) & 1))) & 0xF;
  const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
  const uint64_t mm = lt.masks[sign_byte];
  const uint2 gv = reinterpret_cast<const uint2*>(lt.grid8)[grid_idx];
  const int slo = signed_grid4(gv.x, static_cast<uint32_t>(mm));
  const int shi = signed_grid4(gv.y, static_cast<uint32_t>(mm >> 32));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = db * static_cast<float>(static_cast<int8_t>((slo >> (8 * j)) & 0xFF));
    out[j + 4] = db * static_cast<float>(static_cast<int8_t>((shi >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_Q2_K>(
    const uint8_t* blk, int lane, const LaneTables&, float out[8]) {
  const float d = ld_f16(blk + 80);
  const float dmin = ld_f16(blk + 82);
  const int s = lane >> 1;
  const int half = s >> 3;
  const int shift_idx = (s >> 1) & 3;
  const int w0 = 8 * (lane & 1);
  const uint8_t sc = blk[s];
  const float dl = d * static_cast<float>(sc & 0xF);
  const float ml = dmin * static_cast<float>(sc >> 4);
  const uint8_t* qs = blk + 16;
  const int base = half * 32 + (s & 1) * 16 + w0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float code = static_cast<float>((qs[base + j] >> (2 * shift_idx)) & 3);
    out[j] = fmaf(dl, code, -ml);
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ3_XXS>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const float d = ld_f16(blk);
  const int g = lane >> 2;
  const int sub = lane & 3;
  const uint16_t gi = ld_u16a(blk + 2 + 8 * g + 2 * sub);
  const uint32_t word = static_cast<uint32_t>(ld_u16a(blk + 66 + 4 * g))
                        | (static_cast<uint32_t>(ld_u16a(blk + 68 + 4 * g)) << 16);
  const int sc = (word >> 28) & 0xF;
  const float db = d * (0.5f + static_cast<float>(sc)) * 0.5f;
  const uint64_t mm = lt.masks[(word >> (7 * sub)) & 0x7F];
  const uint32_t gv0 = lt.grid4[gi & 0xFF];
  const uint32_t gv1 = lt.grid4[gi >> 8];
  const int s0 = signed_grid4(gv0, static_cast<uint32_t>(mm));
  const int s1 = signed_grid4(gv1, static_cast<uint32_t>(mm >> 32));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = db * static_cast<float>(static_cast<int8_t>((s0 >> (8 * j)) & 0xFF));
    out[j + 4] = db * static_cast<float>(static_cast<int8_t>((s1 >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ3_S>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const float d = ld_f16(blk);
  const int g = lane >> 2;
  const int sub = lane & 3;
  const uint16_t gi = ld_u16a(blk + 2 + 8 * g + 2 * sub);
  const uint8_t qh = blk[66 + g];
  const uint32_t hb = (qh >> (2 * sub)) & 3;
  const uint32_t idx0 = (gi & 0xFF) | ((hb & 1) << 8);
  const uint32_t idx1 = (gi >> 8) | (((hb >> 1) & 1) << 8);
  const uint8_t sbyte = blk[74 + 4 * g + sub];
  const uint64_t mm = lt.masks[sbyte];
  const uint32_t gv0 = lt.grid4[idx0];
  const uint32_t gv1 = lt.grid4[idx1];
  const int s0 = signed_grid4(gv0, static_cast<uint32_t>(mm));
  const int s1 = signed_grid4(gv1, static_cast<uint32_t>(mm >> 32));
  const uint8_t scb = blk[106 + (g >> 1)];
  const int sc = (scb >> (4 * (g & 1))) & 0xF;
  const float db = d * (1.0f + 2.0f * static_cast<float>(sc));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = db * static_cast<float>(static_cast<int8_t>((s0 >> (8 * j)) & 0xFF));
    out[j + 4] = db * static_cast<float>(static_cast<int8_t>((s1 >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ4_XS>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const float d = ld_f16(blk);
  const int g = lane >> 2;
  const int sub = lane & 3;
  const uint2 q = *reinterpret_cast<const uint2*>(blk + 8 + 16 * g + 8 * (sub & 1));
  uint32_t q0, q1;
  if (sub >= 2) {
    q0 = (q.x >> 4) & 0x0F0F0F0Fu;
    q1 = (q.y >> 4) & 0x0F0F0F0Fu;
  } else {
    q0 = q.x & 0x0F0F0F0Fu;
    q1 = q.y & 0x0F0F0F0Fu;
  }
  const uint32_t p0 = q0 | (q0 >> 4);
  const uint32_t p1 = q1 | (q1 >> 4);
  const uint32_t packed = __byte_perm(p0, p1, 0x6420);
  const uint16_t t0 = lt.lut[packed & 0xFF];
  const uint16_t t1 = lt.lut[(packed >> 8) & 0xFF];
  const uint16_t t2 = lt.lut[(packed >> 16) & 0xFF];
  const uint16_t t3 = lt.lut[packed >> 24];
  const uint32_t v0 = static_cast<uint32_t>(t0) | (static_cast<uint32_t>(t1) << 16);
  const uint32_t v1 = static_cast<uint32_t>(t2) | (static_cast<uint32_t>(t3) << 16);
  const uint8_t slb = blk[4 + (g >> 1)];
  const int sl = (slb >> (4 * (g & 1))) & 0xF;
  const uint16_t sh = ld_u16a(blk + 2);
  const int shigh = (sh >> (2 * g)) & 3;
  const int scs = (sl | (shigh << 4)) - 32;
  const float dl = d * static_cast<float>(scs);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = dl * static_cast<float>(static_cast<int8_t>((v0 >> (8 * j)) & 0xFF));
    out[j + 4] = dl * static_cast<float>(static_cast<int8_t>((v1 >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_Q8_0>(
    const uint8_t* blk, int lane, const LaneTables&, float out[8]) {
  const float d = ld_f16(blk + 2 * (lane >> 2));
  const uint2 q = *reinterpret_cast<const uint2*>(blk + 16 + 8 * lane);
  const uint32_t lo = q.x, hi = q.y;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = d * static_cast<float>(static_cast<int8_t>((lo >> (8 * j)) & 0xFF));
    out[j + 4] = d * static_cast<float>(static_cast<int8_t>((hi >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_Q3_K>(
    const uint8_t* blk, int lane, const LaneTables&, float out[8]) {
  const int g = lane >> 2, sub = lane & 3;
  const int n2 = lane >> 4;
  const int jj = g & 3;
  const int shift = 2 * jj;
  const int bitpos = n2 * 4 + jj;
  const int is = lane >> 1;
  const uint2 q = *reinterpret_cast<const uint2*>(blk + 32 + n2 * 32 + sub * 8);
  const uint2 h = *reinterpret_cast<const uint2*>(blk + sub * 8);
  const uint32_t ql0 = (q.x >> shift) & 0x03030303u;
  const uint32_t ql1 = (q.y >> shift) & 0x03030303u;
  const uint32_t hb0 = (h.x >> bitpos) & 0x01010101u;
  const uint32_t hb1 = (h.y >> bitpos) & 0x01010101u;
  const uint32_t w0 = ql0 + (hb0 ^ 0x01010101u) * 0xFCu;
  const uint32_t w1 = ql1 + (hb1 ^ 0x01010101u) * 0xFCu;
  const float d = ld_f16(blk + 108);
  const int sc = q3_scale_at(blk + 96, is);
  const float dl = d * static_cast<float>(sc);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = dl * static_cast<float>(static_cast<int8_t>((w0 >> (8 * j)) & 0xFF));
    out[j + 4] = dl * static_cast<float>(static_cast<int8_t>((w1 >> (8 * j)) & 0xFF));
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_Q4_K>(
    const uint8_t* blk, int lane, const LaneTables&, float out[8]) {
  const int g = lane >> 2, sub = lane & 3;
  const uint2 q = *reinterpret_cast<const uint2*>(blk + 16 + 32 * (g >> 1) + 8 * sub);
  uint32_t q0, q1;
  if (g & 1) {
    q0 = (q.x >> 4) & 0x0F0F0F0Fu;
    q1 = (q.y >> 4) & 0x0F0F0F0Fu;
  } else {
    q0 = q.x & 0x0F0F0F0Fu;
    q1 = q.y & 0x0F0F0F0Fu;
  }
  int sc, m;
  scale_min_k4(g, blk + 4, sc, m);
  const float d = ld_f16(blk);
  const float dmin = ld_f16(blk + 2);
  const float d1 = d * static_cast<float>(sc);
  const float m1 = dmin * static_cast<float>(m);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = d1 * static_cast<float>((q0 >> (8 * j)) & 0xFF) - m1;
    out[j + 4] = d1 * static_cast<float>((q1 >> (8 * j)) & 0xFF) - m1;
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_Q5_K>(
    const uint8_t* blk, int lane, const LaneTables&, float out[8]) {
  const int g = lane >> 2, sub = lane & 3;
  const uint2 q = *reinterpret_cast<const uint2*>(blk + 48 + 32 * (g >> 1) + 8 * sub);
  const uint2 h = *reinterpret_cast<const uint2*>(blk + 16 + 8 * sub);
  uint32_t q0, q1;
  if (g & 1) {
    q0 = (q.x >> 4) & 0x0F0F0F0Fu;
    q1 = (q.y >> 4) & 0x0F0F0F0Fu;
  } else {
    q0 = q.x & 0x0F0F0F0Fu;
    q1 = q.y & 0x0F0F0F0Fu;
  }
  const uint32_t b0 = ((h.x >> g) & 0x01010101u) << 4;
  const uint32_t b1 = ((h.y >> g) & 0x01010101u) << 4;
  q0 |= b0;
  q1 |= b1;
  int sc, m;
  scale_min_k4(g, blk + 4, sc, m);
  const float d = ld_f16(blk);
  const float dmin = ld_f16(blk + 2);
  const float d1 = d * static_cast<float>(sc);
  const float m1 = dmin * static_cast<float>(m);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = d1 * static_cast<float>((q0 >> (8 * j)) & 0xFF) - m1;
    out[j + 4] = d1 * static_cast<float>((q1 >> (8 * j)) & 0xFF) - m1;
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_Q6_K>(
    const uint8_t* blk, int lane, const LaneTables&, float out[8]) {
  const int n = lane >> 4;
  const int qu = (lane >> 2) & 3;
  const int sub = lane & 3;
  const uint2 ql = *reinterpret_cast<const uint2*>(
      blk + 64 * n + ((qu & 1) ? 32 : 0) + sub * 8);
  const uint2 qh = *reinterpret_cast<const uint2*>(blk + 128 + 32 * n + sub * 8);
  uint32_t l0, l1;
  if (qu >= 2) {
    l0 = (ql.x >> 4) & 0x0F0F0F0Fu;
    l1 = (ql.y >> 4) & 0x0F0F0F0Fu;
  } else {
    l0 = ql.x & 0x0F0F0F0Fu;
    l1 = ql.y & 0x0F0F0F0Fu;
  }
  const int sh = 2 * qu;
  const uint32_t h0 = ((qh.x >> sh) & 0x03030303u) << 4;
  const uint32_t h1 = ((qh.y >> sh) & 0x03030303u) << 4;
  const uint32_t v0 = l0 | h0;
  const uint32_t v1 = l1 | h1;
  const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
  const float d = ld_f16(blk + 208);
  const float ds = d * static_cast<float>(scales[lane >> 1]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = static_cast<int>((v0 >> (8 * j)) & 0xFF);
    const int c1 = static_cast<int>((v1 >> (8 * j)) & 0xFF);
    out[j] = ds * static_cast<float>(c0 - 32);
    out[j + 4] = ds * static_cast<float>(c1 - 32);
  }
}

template <>
__device__ __forceinline__ void decode_lane8<QT_IQ4_NL>(
    const uint8_t* blk, int lane, const LaneTables& lt, float out[8]) {
  const int g = lane >> 2;
  const int sub = lane & 3;
  const float d = ld_f16(blk + 2 * g);
  const uint2 q = *reinterpret_cast<const uint2*>(blk + 16 + 16 * g + 8 * (sub & 1));
  uint32_t q0, q1;
  if (sub >= 2) {
    q0 = (q.x >> 4) & 0x0F0F0F0Fu;
    q1 = (q.y >> 4) & 0x0F0F0F0Fu;
  } else {
    q0 = q.x & 0x0F0F0F0Fu;
    q1 = q.y & 0x0F0F0F0Fu;
  }
  const uint32_t p0 = q0 | (q0 >> 4);
  const uint32_t p1 = q1 | (q1 >> 4);
  const uint32_t packed = __byte_perm(p0, p1, 0x6420);
  const uint16_t t0 = lt.lut[packed & 0xFF];
  const uint16_t t1 = lt.lut[(packed >> 8) & 0xFF];
  const uint16_t t2 = lt.lut[(packed >> 16) & 0xFF];
  const uint16_t t3 = lt.lut[packed >> 24];
  const uint32_t v0 = static_cast<uint32_t>(t0) | (static_cast<uint32_t>(t1) << 16);
  const uint32_t v1 = static_cast<uint32_t>(t2) | (static_cast<uint32_t>(t3) << 16);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = d * static_cast<float>(static_cast<int8_t>((v0 >> (8 * j)) & 0xFF));
    out[j + 4] = d * static_cast<float>(static_cast<int8_t>((v1 >> (8 * j)) & 0xFF));
  }
}

template <int QT>
__global__ void gguf_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int64_t n, int64_t n_blocks, Tables tables) {
  constexpr int BB = BlockTraits<QT>::kBytes;
  extern __shared__ __align__(16) uint8_t smem[];
  LaneTables lt;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nthreads = blockDim.y * blockDim.x;
  load_shared_tables<QT>(smem, tables, tid, nthreads, lt);
  __syncthreads();

  const int lane = threadIdx.x;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  if (row >= n) return;
  const int64_t row_stride = n_blocks * BB;
  const uint8_t* row_ptr = w + row * row_stride;
  float acc = 0.0f;
  for (int64_t kb = 0; kb < n_blocks; ++kb) {
    const uint4 xv = reinterpret_cast<const uint4*>(x + kb * kBlockWeights)[lane];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    const float xf[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    float wf[8];
    decode_lane8<QT>(row_ptr + kb * BB, lane, lt, wf);
    float part = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) part = fmaf(wf[j], xf[j], part);
    acc += part;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) acc += __bfloat162float(bias[row]);
    y[row] = __float2bfloat16(acc);
  }
}

template <int QT>
__global__ void gguf_dequant_kernel(
    const uint8_t* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int64_t n, int64_t n_blocks, Tables tables) {
  constexpr int BB = BlockTraits<QT>::kBytes;
  extern __shared__ __align__(16) uint8_t smem[];
  LaneTables lt;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nthreads = blockDim.y * blockDim.x;
  load_shared_tables<QT>(smem, tables, tid, nthreads, lt);
  __syncthreads();

  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  const int lane = threadIdx.x;
  if (row >= n) return;
  const uint8_t* row_ptr = w + row * n_blocks * BB;
  __nv_bfloat16* out_row = out + row * n_blocks * kBlockWeights;
  for (int64_t kb = 0; kb < n_blocks; ++kb) {
    float wf[8];
    decode_lane8<QT>(row_ptr + kb * BB, lane, lt, wf);
    __nv_bfloat16* dst = out_row + kb * kBlockWeights + 8 * lane;
    uint4 packed;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
    p[0] = __floats2bfloat162_rn(wf[0], wf[1]);
    p[1] = __floats2bfloat162_rn(wf[2], wf[3]);
    p[2] = __floats2bfloat162_rn(wf[4], wf[5]);
    p[3] = __floats2bfloat162_rn(wf[6], wf[7]);
    *reinterpret_cast<uint4*>(dst) = packed;
  }
}

template <int QT>
__device__ __forceinline__ void dp4a_block_accum(
    const uint8_t* blk, const uint2 xv, float sx, int lane,
    const LaneTables& lt, float& acc) {
  const int g = lane >> 2;
  const int sub = lane & 3;
    if constexpr (QT == QT_IQ1_S || QT == QT_IQ1_M) {
      float a, dterm;
      uint16_t idx;
      if constexpr (QT == QT_IQ1_S) {
        const float d = ld_f16(blk);
        const uint16_t qh = ld_u16a(blk + 34 + 2 * g);
        a = d * (2.0f * static_cast<float>((qh >> 12) & 7) + 1.0f);
        dterm = (qh & 0x8000) ? -1.125f : -0.875f;
        idx = static_cast<uint16_t>(blk[2 + lane])
              | static_cast<uint16_t>(((qh >> (3 * sub)) & 7) << 8);
      } else {
        const uint2 sw64 = *reinterpret_cast<const uint2*>(blk + 48);
        const uint16_t d_bits = static_cast<uint16_t>(
            ((sw64.x >> 12) & 0xF) | (((sw64.x >> 28) & 0xF) << 4) |
            (((sw64.y >> 12) & 0xF) << 8) | (((sw64.y >> 28) & 0xF) << 12));
        const float d = f16_bits_to_float(d_bits);
        const int s16 = lane >> 1;
        const uint32_t sel = (s16 & 8) ? sw64.y : sw64.x;
        const uint32_t sw = (s16 & 4) ? (sel >> 16) : (sel & 0xFFFFu);
        const float scale_val = static_cast<float>((sw >> (3 * (s16 & 3))) & 7);
        a = d * (2.0f * scale_val + 1.0f);
        const uint8_t qh_byte = blk[32 + (lane >> 1)];
        const int nib = (qh_byte >> (4 * (lane & 1))) & 0xF;
        dterm = (nib & 8) ? -1.125f : -0.875f;
        idx = static_cast<uint16_t>(blk[lane])
              | static_cast<uint16_t>((nib & 7) << 8);
      }
      const uint32_t grid = lt.iq1s_nib[idx];
      const uint32_t lo = grid & 0x0F0F0F0Fu;
      const uint32_t hi = (grid >> 4) & 0x0F0F0F0Fu;
      int sumi = __dp4a(static_cast<int>(lo), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(hi), static_cast<int>(xv.y), sumi);
      int sumx = __dp4a(0x01010101, static_cast<int>(xv.x), 0);
      sumx = __dp4a(0x01010101, static_cast<int>(xv.y), sumx);
      acc = fmaf(sx * a, fmaf(dterm, static_cast<float>(sumx),
                              static_cast<float>(sumi)), acc);
    } else if constexpr (QT == QT_IQ2_XXS) {
      const float d = ld_f16(blk);
      const uint8_t* qs = blk + 2 + g * 8;
      const uint32_t grid_idx = qs[sub];
      const uint32_t qs1 = static_cast<uint32_t>(ld_u16a(qs + 4))
                           | (static_cast<uint32_t>(ld_u16a(qs + 6)) << 16);
      const int sc = (qs1 >> 28) & 0xF;
      const uint64_t mm = lt.masks[(qs1 >> (7 * sub)) & 0x7F];
      const uint2 gv = reinterpret_cast<const uint2*>(lt.grid8)[grid_idx];
      const int s0 = signed_grid4(gv.x, static_cast<uint32_t>(mm));
      const int s1 = signed_grid4(gv.y, static_cast<uint32_t>(mm >> 32));
      int sumi = __dp4a(s0, static_cast<int>(xv.x), 0);
      sumi = __dp4a(s1, static_cast<int>(xv.y), sumi);
      const float dbs = sx * d * (0.5f + static_cast<float>(sc)) * 0.25f;
      acc = fmaf(dbs, static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_IQ2_XS) {
      const float d = ld_f16(blk);
      const uint16_t q = ld_u16a(blk + 2 + 2 * lane);
      const uint32_t grid_idx = q & 511;
      const uint8_t sc_byte = blk[66 + g];
      const int sc = (sc_byte >> (4 * ((lane >> 1) & 1))) & 0xF;
      const uint64_t mm = lt.masks[(q >> 9) & 0x7F];
      const uint2 gv = reinterpret_cast<const uint2*>(lt.grid8)[grid_idx];
      const int s0 = signed_grid4(gv.x, static_cast<uint32_t>(mm));
      const int s1 = signed_grid4(gv.y, static_cast<uint32_t>(mm >> 32));
      int sumi = __dp4a(s0, static_cast<int>(xv.x), 0);
      sumi = __dp4a(s1, static_cast<int>(xv.y), sumi);
      const float dbs = sx * d * (0.5f + static_cast<float>(sc)) * 0.25f;
      acc = fmaf(dbs, static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_IQ2_S) {
      const float d = ld_f16(blk);
      const uint8_t low = blk[2 + lane];
      const uint8_t sign_byte = blk[34 + lane];
      const uint8_t qh_byte = blk[66 + g];
      const uint32_t high = (qh_byte >> (2 * sub)) & 3;
      const uint32_t grid_idx = static_cast<uint32_t>(low) | (high << 8);
      const uint8_t sc_byte = blk[74 + g];
      const int sc = (sc_byte >> (4 * ((lane >> 1) & 1))) & 0xF;
      const uint64_t mm = lt.masks[sign_byte];
      const uint2 gv = reinterpret_cast<const uint2*>(lt.grid8)[grid_idx];
      const int s0 = signed_grid4(gv.x, static_cast<uint32_t>(mm));
      const int s1 = signed_grid4(gv.y, static_cast<uint32_t>(mm >> 32));
      int sumi = __dp4a(s0, static_cast<int>(xv.x), 0);
      sumi = __dp4a(s1, static_cast<int>(xv.y), sumi);
      const float dbs = sx * d * (0.5f + static_cast<float>(sc)) * 0.25f;
      acc = fmaf(dbs, static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_IQ3_XXS) {
      const float d = ld_f16(blk);
      const uint16_t gi = ld_u16a(blk + 2 + 8 * g + 2 * sub);
      const uint32_t word = static_cast<uint32_t>(ld_u16a(blk + 66 + 4 * g))
                            | (static_cast<uint32_t>(ld_u16a(blk + 68 + 4 * g)) << 16);
      const int sc = (word >> 28) & 0xF;
      const uint64_t mm = lt.masks[(word >> (7 * sub)) & 0x7F];
      const uint32_t gv0 = lt.grid4[gi & 0xFF];
      const uint32_t gv1 = lt.grid4[gi >> 8];
      const int s0 = signed_grid4(gv0, static_cast<uint32_t>(mm));
      const int s1 = signed_grid4(gv1, static_cast<uint32_t>(mm >> 32));
      int sumi = __dp4a(s0, static_cast<int>(xv.x), 0);
      sumi = __dp4a(s1, static_cast<int>(xv.y), sumi);
      const float dbs = sx * d * (0.5f + static_cast<float>(sc)) * 0.5f;
      acc = fmaf(dbs, static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_IQ3_S) {
      const float d = ld_f16(blk);
      const uint16_t gi = ld_u16a(blk + 2 + 8 * g + 2 * sub);
      const uint8_t qh = blk[66 + g];
      const uint32_t hb = (qh >> (2 * sub)) & 3;
      const uint32_t idx0 = (gi & 0xFF) | ((hb & 1) << 8);
      const uint32_t idx1 = (gi >> 8) | (((hb >> 1) & 1) << 8);
      const uint8_t sbyte = blk[74 + 4 * g + sub];
      const uint64_t mm = lt.masks[sbyte];
      const uint32_t gv0 = lt.grid4[idx0];
      const uint32_t gv1 = lt.grid4[idx1];
      const int s0 = signed_grid4(gv0, static_cast<uint32_t>(mm));
      const int s1 = signed_grid4(gv1, static_cast<uint32_t>(mm >> 32));
      int sumi = __dp4a(s0, static_cast<int>(xv.x), 0);
      sumi = __dp4a(s1, static_cast<int>(xv.y), sumi);
      const uint8_t scb = blk[106 + (g >> 1)];
      const int sc = (scb >> (4 * (g & 1))) & 0xF;
      const float dbs = sx * d * (1.0f + 2.0f * static_cast<float>(sc));
      acc = fmaf(dbs, static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_IQ4_XS) {
      const uint2 q = *reinterpret_cast<const uint2*>(blk + 8 + 16 * g + 8 * (sub & 1));
      uint32_t q0, q1;
      if (sub >= 2) {
        q0 = (q.x >> 4) & 0x0F0F0F0Fu;
        q1 = (q.y >> 4) & 0x0F0F0F0Fu;
      } else {
        q0 = q.x & 0x0F0F0F0Fu;
        q1 = q.y & 0x0F0F0F0Fu;
      }
      const uint32_t p0 = q0 | (q0 >> 4);
      const uint32_t p1 = q1 | (q1 >> 4);
      const uint32_t packed = __byte_perm(p0, p1, 0x6420);
      const uint16_t t0 = lt.lut[packed & 0xFF];
      const uint16_t t1 = lt.lut[(packed >> 8) & 0xFF];
      const uint16_t t2 = lt.lut[(packed >> 16) & 0xFF];
      const uint16_t t3 = lt.lut[packed >> 24];
      const uint32_t v0 = static_cast<uint32_t>(t0) | (static_cast<uint32_t>(t1) << 16);
      const uint32_t v1 = static_cast<uint32_t>(t2) | (static_cast<uint32_t>(t3) << 16);
      int sumi = __dp4a(static_cast<int>(v0), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(v1), static_cast<int>(xv.y), sumi);
      const uint8_t slb = blk[4 + (g >> 1)];
      const int sl = (slb >> (4 * (g & 1))) & 0xF;
      const uint16_t sh = ld_u16a(blk + 2);
      const int shigh = (sh >> (2 * g)) & 3;
      const int scs = (sl | (shigh << 4)) - 32;
      const float d = ld_f16(blk);
      acc = fmaf(sx * d * static_cast<float>(scs), static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_Q3_K) {
      const int n2 = lane >> 4;
      const int jj = g & 3;
      const int shift = 2 * jj;
      const int bitpos = n2 * 4 + jj;
      const int is = lane >> 1;
      const uint2 q = *reinterpret_cast<const uint2*>(blk + 32 + n2 * 32 + sub * 8);
      const uint2 h = *reinterpret_cast<const uint2*>(blk + sub * 8);
      const uint32_t ql0 = (q.x >> shift) & 0x03030303u;
      const uint32_t ql1 = (q.y >> shift) & 0x03030303u;
      const uint32_t hb0 = (h.x >> bitpos) & 0x01010101u;
      const uint32_t hb1 = (h.y >> bitpos) & 0x01010101u;
      const uint32_t w0 = ql0 + (hb0 ^ 0x01010101u) * 0xFCu;
      const uint32_t w1 = ql1 + (hb1 ^ 0x01010101u) * 0xFCu;
      int sumi = __dp4a(static_cast<int>(w0), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(w1), static_cast<int>(xv.y), sumi);
      const int sc = q3_scale_at(blk + 96, is);
      const float d = ld_f16(blk + 108);
      acc += sx * d * static_cast<float>(sc) * static_cast<float>(sumi);
    } else if constexpr (QT == QT_Q4_K) {
      const uint2 q = *reinterpret_cast<const uint2*>(blk + 16 + 32 * (g >> 1) + 8 * sub);
      uint32_t q0, q1;
      if (g & 1) {
        q0 = (q.x >> 4) & 0x0F0F0F0Fu;
        q1 = (q.y >> 4) & 0x0F0F0F0Fu;
      } else {
        q0 = q.x & 0x0F0F0F0Fu;
        q1 = q.y & 0x0F0F0F0Fu;
      }
      int sumi = __dp4a(static_cast<int>(q0), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(q1), static_cast<int>(xv.y), sumi);
      int sumx = __dp4a(0x01010101, static_cast<int>(xv.x), 0);
      sumx = __dp4a(0x01010101, static_cast<int>(xv.y), sumx);
      int sc, m;
      scale_min_k4(g, blk + 4, sc, m);
      const float a = ld_f16(blk) * static_cast<float>(sc);
      const float b = ld_f16(blk + 2) * static_cast<float>(m);
      acc += sx * (a * static_cast<float>(sumi) - b * static_cast<float>(sumx));
    } else if constexpr (QT == QT_Q5_K) {
      const uint2 q = *reinterpret_cast<const uint2*>(blk + 48 + 32 * (g >> 1) + 8 * sub);
      const uint2 h = *reinterpret_cast<const uint2*>(blk + 16 + 8 * sub);
      uint32_t q0, q1;
      if (g & 1) {
        q0 = (q.x >> 4) & 0x0F0F0F0Fu;
        q1 = (q.y >> 4) & 0x0F0F0F0Fu;
      } else {
        q0 = q.x & 0x0F0F0F0Fu;
        q1 = q.y & 0x0F0F0F0Fu;
      }
      q0 |= ((h.x >> g) & 0x01010101u) << 4;
      q1 |= ((h.y >> g) & 0x01010101u) << 4;
      int sumi = __dp4a(static_cast<int>(q0), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(q1), static_cast<int>(xv.y), sumi);
      int sumx = __dp4a(0x01010101, static_cast<int>(xv.x), 0);
      sumx = __dp4a(0x01010101, static_cast<int>(xv.y), sumx);
      int sc, m;
      scale_min_k4(g, blk + 4, sc, m);
      const float a = ld_f16(blk) * static_cast<float>(sc);
      const float b = ld_f16(blk + 2) * static_cast<float>(m);
      acc += sx * (a * static_cast<float>(sumi) - b * static_cast<float>(sumx));
    } else if constexpr (QT == QT_Q6_K) {
      const int n = lane >> 4;
      const int qu = (lane >> 2) & 3;
      const uint2 ql = *reinterpret_cast<const uint2*>(
          blk + 64 * n + ((qu & 1) ? 32 : 0) + sub * 8);
      const uint2 qh = *reinterpret_cast<const uint2*>(blk + 128 + 32 * n + sub * 8);
      uint32_t l0, l1;
      if (qu >= 2) {
        l0 = (ql.x >> 4) & 0x0F0F0F0Fu;
        l1 = (ql.y >> 4) & 0x0F0F0F0Fu;
      } else {
        l0 = ql.x & 0x0F0F0F0Fu;
        l1 = ql.y & 0x0F0F0F0Fu;
      }
      const int sh = 2 * qu;
      const uint32_t q0 = l0 | (((qh.x >> sh) & 0x03030303u) << 4);
      const uint32_t q1 = l1 | (((qh.y >> sh) & 0x03030303u) << 4);
      const uint32_t c0 = (q0 & 0x1F1F1F1Fu) | (((q0 & 0x20202020u) ^ 0x20202020u) * 7u);
      const uint32_t c1 = (q1 & 0x1F1F1F1Fu) | (((q1 & 0x20202020u) ^ 0x20202020u) * 7u);
      int sumi = __dp4a(static_cast<int>(c0), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(c1), static_cast<int>(xv.y), sumi);
      const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
      const float d = ld_f16(blk + 208);
      const float ds = d * static_cast<float>(scales[lane >> 1]);
      acc = fmaf(sx * ds, static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_IQ4_NL) {
      const uint2 q = *reinterpret_cast<const uint2*>(blk + 16 + 16 * g + 8 * (sub & 1));
      uint32_t q0, q1;
      if (sub >= 2) {
        q0 = (q.x >> 4) & 0x0F0F0F0Fu;
        q1 = (q.y >> 4) & 0x0F0F0F0Fu;
      } else {
        q0 = q.x & 0x0F0F0F0Fu;
        q1 = q.y & 0x0F0F0F0Fu;
      }
      const uint32_t p0 = q0 | (q0 >> 4);
      const uint32_t p1 = q1 | (q1 >> 4);
      const uint32_t packed = __byte_perm(p0, p1, 0x6420);
      const uint16_t t0 = lt.lut[packed & 0xFF];
      const uint16_t t1 = lt.lut[(packed >> 8) & 0xFF];
      const uint16_t t2 = lt.lut[(packed >> 16) & 0xFF];
      const uint16_t t3 = lt.lut[packed >> 24];
      const uint32_t v0 = static_cast<uint32_t>(t0) | (static_cast<uint32_t>(t1) << 16);
      const uint32_t v1 = static_cast<uint32_t>(t2) | (static_cast<uint32_t>(t3) << 16);
      int sumi = __dp4a(static_cast<int>(v0), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(v1), static_cast<int>(xv.y), sumi);
      const float d = ld_f16(blk + 2 * g);
      acc = fmaf(sx * d, static_cast<float>(sumi), acc);
    } else if constexpr (QT == QT_Q2_K) {
      const int s = lane >> 1;
      const int shift = 2 * ((s >> 1) & 3);
      const int base = 16 + (s >> 3) * 32 + (s & 1) * 16 + 8 * (lane & 1);
      const uint32_t q0 = *reinterpret_cast<const uint32_t*>(blk + base);
      const uint32_t q1 = *reinterpret_cast<const uint32_t*>(blk + base + 4);
      const uint32_t c0 = (q0 >> shift) & 0x03030303u;
      const uint32_t c1 = (q1 >> shift) & 0x03030303u;
      int sumi = __dp4a(static_cast<int>(c0), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(c1), static_cast<int>(xv.y), sumi);
      int sumx = __dp4a(0x01010101, static_cast<int>(xv.x), 0);
      sumx = __dp4a(0x01010101, static_cast<int>(xv.y), sumx);
      const uint8_t sc = blk[s];
      const float d = ld_f16(blk + 80);
      const float dmin = ld_f16(blk + 82);
      acc += sx * (d * static_cast<float>(sc & 0xF) * static_cast<float>(sumi)
                   - dmin * static_cast<float>(sc >> 4) * static_cast<float>(sumx));
    } else if constexpr (QT == QT_Q8_0) {
      const uint2 q = *reinterpret_cast<const uint2*>(blk + 16 + 8 * lane);
      int sumi = __dp4a(static_cast<int>(q.x), static_cast<int>(xv.x), 0);
      sumi = __dp4a(static_cast<int>(q.y), static_cast<int>(xv.y), sumi);
      const float d = ld_f16(blk + 2 * g);
      acc = fmaf(sx * d, static_cast<float>(sumi), acc);
    }
}

template <int QT, int MINB>
__global__ void __launch_bounds__(256, MINB) gemv_dp4a_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y, int64_t n, int64_t n_blocks, Tables tables) {
  constexpr int BB = BlockTraits<QT>::kBytes;
  extern __shared__ __align__(16) uint8_t smem[];
  LaneTables lt;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nthreads = blockDim.y * blockDim.x;
  load_shared_tables<QT>(smem, tables, tid, nthreads, lt);
  __syncthreads();
  const int lane = threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  if (row >= n) return;
  const uint8_t* rp = w + row * n_blocks * BB;
  const int g = lane >> 2;
  float acc = 0.0f;
  for (int64_t kb = 0; kb < n_blocks; ++kb) {
    const uint8_t* blk = rp + kb * BB;
    const uint2 xv = reinterpret_cast<const uint2*>(xq + kb * 256)[lane];
    const float sx = xs[kb * 8 + g];
    dp4a_block_accum<QT>(blk, xv, sx, lane, lt, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) acc += __bfloat162float(bias[row]);
    y[row] = __float2bfloat16(acc);
  }
}

// Split-K=2 variant: 16 warps per block, two warps per row (even/odd blocks)
// reduced through shared memory. Used for long-K (host-nblocks >= 24) shapes
// where the 8-warp kernel's last wave is too narrow to hide DRAM latency.
template <int QT>
__global__ void __launch_bounds__(512, 3) gemv_dp4a_split2_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y, int64_t n, int64_t n_blocks, Tables tables) {
  constexpr int BB = BlockTraits<QT>::kBytes;
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ float part[8][2];
  LaneTables lt;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nthreads = blockDim.y * blockDim.x;
  load_shared_tables<QT>(smem, tables, tid, nthreads, lt);
  __syncthreads();
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int r = warp >> 1;
  const int half = warp & 1;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + r;
  const int g = lane >> 2;
  if (row < n) {
    const uint8_t* rp = w + row * n_blocks * BB;
    float acc = 0.0f;
    for (int64_t kb = half; kb < n_blocks; kb += 2) {
      const uint8_t* blk = rp + kb * BB;
      const uint2 xv = reinterpret_cast<const uint2*>(xq + kb * 256)[lane];
      const float sx = xs[kb * 8 + g];
      dp4a_block_accum<QT>(blk, xv, sx, lane, lt, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) part[r][half] = acc;
  }
  __syncthreads();
  if (lane == 0 && half == 0 && row < n) {
    float acc = part[r][0] + part[r][1];
    if (bias != nullptr) acc += __bfloat162float(bias[row]);
    y[row] = __float2bfloat16(acc);
  }
}

// Batched decode (2 <= m <= 64): each warp computes one output row for up
// to T activation rows, reusing the weight block across the T rows (weight
// metadata is re-read from L1, DRAM weight traffic is shared).
template <int QT, int T>
__global__ void gemv_dp4a_batched_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y, int64_t n, int64_t n_blocks, int64_t m,
    Tables tables) {
  constexpr int BB = BlockTraits<QT>::kBytes;
  extern __shared__ __align__(16) uint8_t smem[];
  LaneTables lt;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nthreads = blockDim.y * blockDim.x;
  load_shared_tables<QT>(smem, tables, tid, nthreads, lt);
  __syncthreads();
  const int lane = threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * T;
  if (row >= n || m0 >= m) return;
  const uint8_t* rp = w + row * n_blocks * BB;
  const int g = lane >> 2;
  const int64_t k = n_blocks * kBlockWeights;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;
  for (int64_t kb = 0; kb < n_blocks; ++kb) {
    const uint8_t* blk = rp + kb * BB;
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int64_t tt = m0 + t;
      if (tt < m) {
        const uint2 xv = reinterpret_cast<const uint2*>(
            xq + tt * k + kb * kBlockWeights)[lane];
        const float sx = xs[tt * n_blocks * 8 + kb * 8 + g];
        dp4a_block_accum<QT>(blk, xv, sx, lane, lt, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int64_t tt = m0 + t;
    if (tt < m) {
      float a = acc[t];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        a += __shfl_down_sync(0xffffffffu, a, off);
      if (lane == 0) {
        if (bias != nullptr) a += __bfloat162float(bias[row]);
        y[tt * n + row] = __float2bfloat16(a);
      }
    }
  }
}

// Q8_0 with very few rows (e.g. gated-delta-net in_proj_a/b): one block per
// row, 8 warps split K and reduce through shared memory.
__global__ void gemv_q8_0_small_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y, int64_t n, int64_t n_chunks) {
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int64_t row = blockIdx.x;
  if (row >= n) return;
  const uint8_t* rp = w + row * n_chunks * 272;
  const int g = lane >> 2;
  float acc = 0.0f;
  for (int64_t kb = warp; kb < n_chunks; kb += blockDim.y) {
    const uint8_t* blk = rp + kb * 272;
    const uint2 q = *reinterpret_cast<const uint2*>(blk + 16 + 8 * lane);
    const uint2 xv = reinterpret_cast<const uint2*>(xq + kb * 256)[lane];
    int sumi = __dp4a(static_cast<int>(q.x), static_cast<int>(xv.x), 0);
    sumi = __dp4a(static_cast<int>(q.y), static_cast<int>(xv.y), sumi);
    const float d = ld_f16(blk + 2 * g);
    const float sx = xs[kb * 8 + g];
    acc = fmaf(sx * d, static_cast<float>(sumi), acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ float partials[8];
  if (lane == 0) partials[warp] = acc;
  __syncthreads();
  if (warp == 0 && lane == 0) {
    float total = 0.0f;
    for (int i = 0; i < blockDim.y; ++i) total += partials[i];
    if (bias != nullptr) total += __bfloat162float(bias[row]);
    y[row] = __float2bfloat16(total);
  }
}

// Q3_K reads blocks padded to 112 bytes: hmask[32], qs[64], scales[12], d[2], pad[2].

__global__ void __launch_bounds__(256, 6) gemv_q3k_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y, int64_t n, int64_t n_blocks) {
  constexpr int BB = 112;
  const int lane = threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  if (row >= n) return;
  const uint8_t* rp = w + row * n_blocks * BB;
  const int g = lane >> 2, sub = lane & 3;
  const int n2 = lane >> 4;
  const int jj = g & 3;
  const int shift = 2 * jj;
  const int bitpos = n2 * 4 + jj;
  const int is = lane >> 1;
  float acc = 0.0f;
  for (int64_t kb = 0; kb < n_blocks; ++kb) {
    const uint8_t* blk = rp + kb * BB;
    const uint2 xv = reinterpret_cast<const uint2*>(xq + kb * 256 + 8 * lane)[0];
    const float sx = xs[kb * 8 + g];
    const uint2 q = *reinterpret_cast<const uint2*>(blk + 32 + n2 * 32 + sub * 8);
    const uint2 h = *reinterpret_cast<const uint2*>(blk + sub * 8);
    const uint32_t ql0 = (q.x >> shift) & 0x03030303u;
    const uint32_t ql1 = (q.y >> shift) & 0x03030303u;
    const uint32_t hb0 = (h.x >> bitpos) & 0x01010101u;
    const uint32_t hb1 = (h.y >> bitpos) & 0x01010101u;
    const uint32_t m0 = (hb0 ^ 0x01010101u) * 0xFCu;
    const uint32_t m1 = (hb1 ^ 0x01010101u) * 0xFCu;
    const uint32_t w0 = ql0 + m0;
    const uint32_t w1 = ql1 + m1;
    int sumi = __dp4a(static_cast<int>(w0), static_cast<int>(xv.x), 0);
    sumi = __dp4a(static_cast<int>(w1), static_cast<int>(xv.y), sumi);
    const int sc = q3_scale_at(blk + 96, is);
    const float d = ld_f16(blk + 108);
    acc += sx * d * static_cast<float>(sc) * static_cast<float>(sumi);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) acc += __bfloat162float(bias[row]);
    y[row] = __float2bfloat16(acc);
  }
}


template <int T>
__global__ void gemv_q3k_batched_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y, int64_t n, int64_t n_blocks, int64_t m) {
  constexpr int BB = 112;
  const int lane = threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * T;
  if (row >= n || m0 >= m) return;
  const uint8_t* rp = w + row * n_blocks * BB;
  const int g = lane >> 2, sub = lane & 3;
  const int n2 = lane >> 4;
  const int jj = g & 3;
  const int shift = 2 * jj;
  const int bitpos = n2 * 4 + jj;
  const int is = lane >> 1;
  const int64_t k = n_blocks * kBlockWeights;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;
  for (int64_t kb = 0; kb < n_blocks; ++kb) {
    const uint8_t* blk = rp + kb * BB;
    const uint2 q = *reinterpret_cast<const uint2*>(blk + 32 + n2 * 32 + sub * 8);
    const uint2 h = *reinterpret_cast<const uint2*>(blk + sub * 8);
    const uint32_t ql0 = (q.x >> shift) & 0x03030303u;
    const uint32_t ql1 = (q.y >> shift) & 0x03030303u;
    const uint32_t hb0 = (h.x >> bitpos) & 0x01010101u;
    const uint32_t hb1 = (h.y >> bitpos) & 0x01010101u;
    const uint32_t w0 = ql0 + (hb0 ^ 0x01010101u) * 0xFCu;
    const uint32_t w1 = ql1 + (hb1 ^ 0x01010101u) * 0xFCu;
    const int sc = q3_scale_at(blk + 96, is);
    const float d = ld_f16(blk + 108);
    const float wscale = d * static_cast<float>(sc);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (m0 + t < m) {
        const int64_t tt = m0 + t;
        const uint2 xv = reinterpret_cast<const uint2*>(
            xq + tt * k + kb * kBlockWeights + 8 * lane)[0];
        int sumi = __dp4a(static_cast<int>(w0), static_cast<int>(xv.x), 0);
        sumi = __dp4a(static_cast<int>(w1), static_cast<int>(xv.y), sumi);
        const float sx = xs[tt * n_blocks * 8 + kb * 8 + g];
        acc[t] += sx * wscale * static_cast<float>(sumi);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    if (m0 + t < m) {
      float a = acc[t];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        a += __shfl_down_sync(0xffffffffu, a, off);
      if (lane == 0) {
        if (bias != nullptr) a += __bfloat162float(bias[row]);
        y[(m0 + t) * n + row] = __float2bfloat16(a);
      }
    }
  }
}

// Warp-coalesced activation quantizer: one warp per 32-group. With a
// permutation, gathers x[perm[pos]] before quantizing (fused input permute).
template <bool PERM>
__global__ void quant_q8_kernel(const __nv_bfloat16* __restrict__ x,
                                int8_t* __restrict__ xq, float* __restrict__ sx,
                                int64_t ngroups,
                                const int64_t* __restrict__ perm) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int64_t g = warp;
  if (g >= ngroups) return;
  const int64_t pos = g * 32 + lane;
  const int64_t src = PERM ? perm[pos] : pos;
  const float v = __bfloat162float(x[src]);
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = amax > 1e-12f ? amax / 127.0f : 1.0f;
  float q = rintf(v / scale);
  q = fminf(127.0f, fmaxf(-127.0f, q));
  xq[pos] = static_cast<int8_t>(q);
  if (lane == 0) sx[g] = scale;
}

template <int QT>
void launch_gemv(const torch::Tensor& x, const torch::Tensor& w,
                 const __nv_bfloat16* bias, torch::Tensor& y,
                 int64_t n, int64_t n_blocks, cudaStream_t stream) {
  dim3 block(32, kWarpsPerBlock);
  dim3 grid((n + kWarpsPerBlock - 1) / kWarpsPerBlock);
  gguf_gemv_kernel<QT><<<grid, block, SharedBytes<QT>::kBytes, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      w.data_ptr<uint8_t>(), bias,
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), n, n_blocks, g_tables);
}

template <int QT>
void launch_dequant(const torch::Tensor& w, torch::Tensor& out,
                    int64_t n, int64_t n_blocks, cudaStream_t stream) {
  dim3 block(32, kWarpsPerBlock);
  dim3 grid((n + kWarpsPerBlock - 1) / kWarpsPerBlock);
  gguf_dequant_kernel<QT><<<grid, block, SharedBytes<QT>::kBytes, stream>>>(
      w.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n, n_blocks, g_tables);
}

template <int QT, int MINB>
void launch_dp4a(const torch::Tensor& xq, const torch::Tensor& xs,
                 const torch::Tensor& w, const __nv_bfloat16* bias,
                 torch::Tensor& y, int64_t n, int64_t n_blocks,
                 cudaStream_t stream) {
  if (n_blocks >= 24 && QT != QT_Q8_0) {
    dim3 block(32, 16);
    dim3 grid((n + 7) / 8);
    gemv_dp4a_split2_kernel<QT><<<grid, block, SharedBytes<QT>::kBytes, stream>>>(
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(), w.data_ptr<uint8_t>(),
        bias, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), n, n_blocks,
        g_tables);
    return;
  }
  dim3 block(32, kWarpsPerBlock);
  dim3 grid((n + kWarpsPerBlock - 1) / kWarpsPerBlock);
  gemv_dp4a_kernel<QT, MINB><<<grid, block, SharedBytes<QT>::kBytes, stream>>>(
      xq.data_ptr<int8_t>(), xs.data_ptr<float>(), w.data_ptr<uint8_t>(),
      bias, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), n, n_blocks,
      g_tables);
}

int block_bytes_of(int64_t qtype) {
  switch (qtype) {
    case QT_IQ1_S: return 50;
    case QT_IQ2_XXS: return 66;
    case QT_IQ1_M: return 56;
    case QT_IQ2_XS: return 74;
    case QT_IQ2_S: return 82;
    case QT_Q2_K: return 84;
    case QT_IQ3_XXS: return 98;
    case QT_IQ3_S: return 110;
    case QT_IQ4_XS: return 136;
    case QT_Q3_K: return 112;
    case QT_Q4_K: return 144;
    case QT_Q5_K: return 176;
    case QT_Q6_K: return 224;
    case QT_IQ4_NL: return 144;
    case QT_Q8_0: return 272;
    default: TORCH_CHECK(false, "unsupported gguf qtype ", qtype);
  }
}

void set_tables(torch::Tensor nib, torch::Tensor xxs, torch::Tensor xs,
                torch::Tensor s, torch::Tensor sm, torch::Tensor km,
                torch::Tensor iq3xxs, torch::Tensor iq3s, torch::Tensor lut) {
  g_t_nib = nib; g_t_xxs = xxs; g_t_xs = xs; g_t_s = s;
  g_t_sm = sm; g_t_km = km; g_t_iq3xxs = iq3xxs; g_t_iq3s = iq3s;
  g_t_iq4lut = lut;
  g_tables.iq1s_nib = reinterpret_cast<const uint32_t*>(nib.data_ptr());
  g_tables.iq2xxs_grid = reinterpret_cast<const int8_t*>(xxs.data_ptr());
  g_tables.iq2xs_grid = reinterpret_cast<const int8_t*>(xs.data_ptr());
  g_tables.iq2s_grid = reinterpret_cast<const int8_t*>(s.data_ptr());
  g_tables.sign_masks8 = reinterpret_cast<const uint64_t*>(sm.data_ptr());
  g_tables.ksigns_masks = reinterpret_cast<const uint64_t*>(km.data_ptr());
  g_tables.iq3xxs_grid = reinterpret_cast<const int8_t*>(iq3xxs.data_ptr());
  g_tables.iq3s_grid = reinterpret_cast<const int8_t*>(iq3s.data_ptr());
  g_tables.iq4xs_lut = reinterpret_cast<const uint16_t*>(lut.data_ptr());
}

torch::Tensor gguf_gemv(torch::Tensor x, torch::Tensor w, int64_t qtype,
                        c10::optional<torch::Tensor> bias) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "needs CUDA tensors");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "needs contiguous tensors");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bf16");
  TORCH_CHECK(w.dim() == 2 && w.scalar_type() == torch::kUInt8, "bad weight");
  const int bb = block_bytes_of(qtype);
  TORCH_CHECK(w.size(1) % bb == 0, "bad packed row");
  const int64_t n = w.size(0);
  const int64_t n_blocks = w.size(1) / bb;
  TORCH_CHECK(x.numel() == n_blocks * kBlockWeights, "x length mismatch");
  const __nv_bfloat16* bp = nullptr;
  if (bias.has_value()) {
    auto b = *bias;
    TORCH_CHECK(b.is_cuda() && b.is_contiguous() &&
                b.scalar_type() == torch::kBFloat16 && b.numel() == n, "bad bias");
    bp = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  }
  auto y = torch::empty({1, n}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  switch (qtype) {
    case QT_IQ1_S: launch_gemv<QT_IQ1_S>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ2_XXS: launch_gemv<QT_IQ2_XXS>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ1_M: launch_gemv<QT_IQ1_M>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ2_XS: launch_gemv<QT_IQ2_XS>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ2_S: launch_gemv<QT_IQ2_S>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_Q2_K: launch_gemv<QT_Q2_K>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ3_XXS: launch_gemv<QT_IQ3_XXS>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ3_S: launch_gemv<QT_IQ3_S>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ4_XS: launch_gemv<QT_IQ4_XS>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_Q3_K: launch_gemv<QT_Q3_K>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_Q4_K: launch_gemv<QT_Q4_K>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_Q5_K: launch_gemv<QT_Q5_K>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_Q6_K: launch_gemv<QT_Q6_K>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ4_NL: launch_gemv<QT_IQ4_NL>(x, w, bp, y, n, n_blocks, stream); break;
    case QT_Q8_0: launch_gemv<QT_Q8_0>(x, w, bp, y, n, n_blocks, stream); break;
    default: TORCH_CHECK(false, "unsupported gguf qtype ", qtype);
  }
  return y;
}

void gguf_dequant(torch::Tensor w, torch::Tensor out, int64_t qtype) {
  TORCH_CHECK(w.is_cuda() && out.is_cuda(), "needs CUDA tensors");
  TORCH_CHECK(w.is_contiguous() && out.is_contiguous(), "needs contiguous tensors");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "out must be bf16");
  TORCH_CHECK(w.dim() == 2 && w.scalar_type() == torch::kUInt8, "bad weight");
  const int bb = block_bytes_of(qtype);
  TORCH_CHECK(w.size(1) % bb == 0, "bad packed row");
  const int64_t n = w.size(0);
  const int64_t n_blocks = w.size(1) / bb;
  TORCH_CHECK(out.numel() == n * n_blocks * kBlockWeights, "out size mismatch");
  auto stream = at::cuda::getCurrentCUDAStream();
  switch (qtype) {
    case QT_IQ1_S: launch_dequant<QT_IQ1_S>(w, out, n, n_blocks, stream); break;
    case QT_IQ2_XXS: launch_dequant<QT_IQ2_XXS>(w, out, n, n_blocks, stream); break;
    case QT_IQ1_M: launch_dequant<QT_IQ1_M>(w, out, n, n_blocks, stream); break;
    case QT_IQ2_XS: launch_dequant<QT_IQ2_XS>(w, out, n, n_blocks, stream); break;
    case QT_IQ2_S: launch_dequant<QT_IQ2_S>(w, out, n, n_blocks, stream); break;
    case QT_Q2_K: launch_dequant<QT_Q2_K>(w, out, n, n_blocks, stream); break;
    case QT_IQ3_XXS: launch_dequant<QT_IQ3_XXS>(w, out, n, n_blocks, stream); break;
    case QT_IQ3_S: launch_dequant<QT_IQ3_S>(w, out, n, n_blocks, stream); break;
    case QT_IQ4_XS: launch_dequant<QT_IQ4_XS>(w, out, n, n_blocks, stream); break;
    case QT_Q3_K: launch_dequant<QT_Q3_K>(w, out, n, n_blocks, stream); break;
    case QT_Q4_K: launch_dequant<QT_Q4_K>(w, out, n, n_blocks, stream); break;
    case QT_Q5_K: launch_dequant<QT_Q5_K>(w, out, n, n_blocks, stream); break;
    case QT_Q6_K: launch_dequant<QT_Q6_K>(w, out, n, n_blocks, stream); break;
    case QT_IQ4_NL: launch_dequant<QT_IQ4_NL>(w, out, n, n_blocks, stream); break;
    case QT_Q8_0: launch_dequant<QT_Q8_0>(w, out, n, n_blocks, stream); break;
    default: TORCH_CHECK(false, "unsupported gguf qtype ", qtype);
  }
}

std::tuple<torch::Tensor, torch::Tensor> quant_q8_opt(
    torch::Tensor x, c10::optional<torch::Tensor> perm) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() &&
              x.scalar_type() == torch::kBFloat16, "bad x");
  const int64_t k = x.numel();
  TORCH_CHECK(k % 32 == 0, "K must be a multiple of 32");
  auto xq = torch::empty({k}, x.options().dtype(torch::kInt8));
  auto sx = torch::empty({k / 32}, x.options().dtype(torch::kFloat32));
  const int64_t ng = k / 32;
  const int warps = 256 / 32;
  const int blocks = static_cast<int>((ng + warps - 1) / warps);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (perm.has_value()) {
    auto p = *perm;
    TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.numel() == k &&
                p.scalar_type() == torch::kInt64, "bad perm");
    quant_q8_kernel<true><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        xq.data_ptr<int8_t>(), sx.data_ptr<float>(), ng,
        reinterpret_cast<const int64_t*>(p.data_ptr()));
  } else {
    quant_q8_kernel<false><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        xq.data_ptr<int8_t>(), sx.data_ptr<float>(), ng, nullptr);
  }
  return {xq, sx};
}

std::tuple<torch::Tensor, torch::Tensor> quant_q8(torch::Tensor x) {
  return quant_q8_opt(x, c10::nullopt);
}

std::tuple<torch::Tensor, torch::Tensor> quant_q8_perm(torch::Tensor x,
                                                        torch::Tensor perm) {
  return quant_q8_opt(x, perm);
}

torch::Tensor gemv_dp4a(torch::Tensor xq, torch::Tensor xs, torch::Tensor w,
                        int64_t qtype, c10::optional<torch::Tensor> bias) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
              w.scalar_type() == torch::kUInt8, "bad weight");
  const int bb = block_bytes_of(qtype);
  TORCH_CHECK(w.size(1) % bb == 0, "bad packed row");
  const int64_t n = w.size(0);
  const int64_t n_blocks = w.size(1) / bb;
  TORCH_CHECK(xq.numel() == n_blocks * kBlockWeights && xs.numel() == n_blocks * 8,
              "bad xq/xs");
  const __nv_bfloat16* bp = nullptr;
  if (bias.has_value()) {
    auto b = *bias;
    TORCH_CHECK(b.is_cuda() && b.is_contiguous() &&
                b.scalar_type() == torch::kBFloat16 && b.numel() == n, "bad bias");
    bp = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  }
  auto y = torch::empty({1, n}, xq.options().dtype(torch::kBFloat16));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (qtype == QT_Q8_0 && n <= 256) {
    dim3 block(32, 8);
    gemv_q8_0_small_kernel<<<static_cast<unsigned>(n), block, 0, stream>>>(
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(), w.data_ptr<uint8_t>(), bp,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), n, n_blocks);
    return y;
  }
  switch (qtype) {
    case QT_IQ1_S: launch_dp4a<QT_IQ1_S, 6>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ2_XXS: launch_dp4a<QT_IQ2_XXS, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ1_M: launch_dp4a<QT_IQ1_M, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ2_XS: launch_dp4a<QT_IQ2_XS, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ2_S: launch_dp4a<QT_IQ2_S, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_Q2_K: launch_dp4a<QT_Q2_K, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ3_XXS: launch_dp4a<QT_IQ3_XXS, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ3_S: launch_dp4a<QT_IQ3_S, 6>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ4_XS: launch_dp4a<QT_IQ4_XS, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_Q3_K: launch_dp4a<QT_Q3_K, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_Q4_K: launch_dp4a<QT_Q4_K, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_Q5_K: launch_dp4a<QT_Q5_K, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_Q6_K: launch_dp4a<QT_Q6_K, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_IQ4_NL: launch_dp4a<QT_IQ4_NL, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    case QT_Q8_0: launch_dp4a<QT_Q8_0, 5>(xq, xs, w, bp, y, n, n_blocks, stream); break;
    default: TORCH_CHECK(false, "gemv_dp4a unsupported qtype ", qtype);
  }
  return y;
}

torch::Tensor gemv_dp4a_batched(torch::Tensor xq, torch::Tensor xs,
                                torch::Tensor w, int64_t qtype,
                                c10::optional<torch::Tensor> bias, int64_t m) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
              w.scalar_type() == torch::kUInt8, "bad weight");
  TORCH_CHECK(m >= 1, "m must be >= 1");
  const int bb = block_bytes_of(qtype);
  TORCH_CHECK(w.size(1) % bb == 0, "bad packed row");
  const int64_t n = w.size(0);
  const int64_t n_blocks = w.size(1) / bb;
  TORCH_CHECK(xq.numel() == m * n_blocks * kBlockWeights &&
              xs.numel() == m * n_blocks * 8, "bad xq/xs");
  const __nv_bfloat16* bp = nullptr;
  if (bias.has_value()) {
    auto b = *bias;
    TORCH_CHECK(b.is_cuda() && b.is_contiguous() &&
                b.scalar_type() == torch::kBFloat16 && b.numel() == n, "bad bias");
    bp = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  }
  auto y = torch::empty({m, n}, xq.options().dtype(torch::kBFloat16));
  if (m == 1) return gemv_dp4a(xq, xs, w, qtype, bias);
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int T = 8;
  dim3 block(32, kWarpsPerBlock);
  dim3 grid((n + kWarpsPerBlock - 1) / kWarpsPerBlock,
            static_cast<unsigned>((m + T - 1) / T));
#define LAUNCH_BATCHED(QT) \
  gemv_dp4a_batched_kernel<QT, T><<<grid, block, SharedBytes<QT>::kBytes, stream>>>( \
      xq.data_ptr<int8_t>(), xs.data_ptr<float>(), w.data_ptr<uint8_t>(), bp, \
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), n, n_blocks, m, g_tables); \
  return y;
  switch (qtype) {
    case QT_IQ1_S: LAUNCH_BATCHED(QT_IQ1_S)
    case QT_IQ2_XXS: LAUNCH_BATCHED(QT_IQ2_XXS)
    case QT_IQ1_M: LAUNCH_BATCHED(QT_IQ1_M)
    case QT_IQ2_XS: LAUNCH_BATCHED(QT_IQ2_XS)
    case QT_IQ2_S: LAUNCH_BATCHED(QT_IQ2_S)
    case QT_Q2_K: LAUNCH_BATCHED(QT_Q2_K)
    case QT_IQ3_XXS: LAUNCH_BATCHED(QT_IQ3_XXS)
    case QT_IQ3_S: LAUNCH_BATCHED(QT_IQ3_S)
    case QT_IQ4_XS: LAUNCH_BATCHED(QT_IQ4_XS)
    case QT_Q3_K: LAUNCH_BATCHED(QT_Q3_K)
    case QT_Q4_K: LAUNCH_BATCHED(QT_Q4_K)
    case QT_Q5_K: LAUNCH_BATCHED(QT_Q5_K)
    case QT_Q6_K: LAUNCH_BATCHED(QT_Q6_K)
    case QT_IQ4_NL: LAUNCH_BATCHED(QT_IQ4_NL)
    case QT_Q8_0: LAUNCH_BATCHED(QT_Q8_0)
    default: TORCH_CHECK(false, "gemv_dp4a_batched unsupported qtype ", qtype);
  }
  return y;
}

torch::Tensor gemv_q3k(torch::Tensor xq, torch::Tensor xs, torch::Tensor w,
                       c10::optional<torch::Tensor> bias, int64_t m) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
              w.scalar_type() == torch::kUInt8, "bad weight");
  TORCH_CHECK(w.size(1) % 112 == 0, "q3k padded rows must be multiple of 112");
  TORCH_CHECK(m >= 1, "m must be >= 1");
  const int64_t n = w.size(0);
  const int64_t n_blocks = w.size(1) / 112;
  TORCH_CHECK(xq.numel() == m * n_blocks * kBlockWeights &&
              xs.numel() == m * n_blocks * 8, "bad xq/xs");
  const __nv_bfloat16* bp = nullptr;
  if (bias.has_value()) {
    auto b = *bias;
    TORCH_CHECK(b.is_cuda() && b.is_contiguous() &&
                b.scalar_type() == torch::kBFloat16 && b.numel() == n, "bad bias");
    bp = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  }
  auto y = torch::empty({m, n}, xq.options().dtype(torch::kBFloat16));
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 block(32, kWarpsPerBlock);
  if (m == 1) {
    dim3 grid((n + kWarpsPerBlock - 1) / kWarpsPerBlock);
    gemv_q3k_kernel<<<grid, block, 0, stream>>>(
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(), w.data_ptr<uint8_t>(), bp,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), n, n_blocks);
  } else {
    constexpr int T = 8;
    dim3 grid((n + kWarpsPerBlock - 1) / kWarpsPerBlock,
              static_cast<unsigned>((m + T - 1) / T));
    gemv_q3k_batched_kernel<T><<<grid, block, 0, stream>>>(
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(), w.data_ptr<uint8_t>(), bp,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), n, n_blocks, m);
  }
  return y;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_tables", &set_tables);
  m.def("gemv", &gguf_gemv);
  m.def("dequant", &gguf_dequant);
  m.def("quant_q8", &quant_q8);
  m.def("quant_q8_perm", &quant_q8_perm);
  m.def("gemv_dp4a", &gemv_dp4a);
  m.def("gemv_dp4a_batched", &gemv_dp4a_batched);
  m.def("gemv_q3k", &gemv_q3k);
}
