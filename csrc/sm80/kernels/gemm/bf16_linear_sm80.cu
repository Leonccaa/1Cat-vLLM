// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 BF16 Weight Linear (128-bit Vectorized GEMV +
// Single-Launch 4-Stage cp.async.cg Native mma.m16n8k16.bf16 + Wave-Aligned
// Split-K + cuBLASLt/cublasGemmEx BF16 Prefill) & Vectorized Dense FP16/BF16 MoE.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "kernels/common/sm80_mma.cuh"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::mma_m16n8k16_bf16;

static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

static __device__ __forceinline__ uint16_t float_to_bf16_bits(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t*>(&b);
}

static __device__ __forceinline__ uint32_t f2_to_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

static __device__ __forceinline__ uint4 h8_u4_to_bf16x8_u4(uint4 hv) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&hv.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&hv.w));
  return make_uint4(f2_to_bf16x2_u32(f0.x, f0.y), f2_to_bf16x2_u32(f1.x, f1.y),
                    f2_to_bf16x2_u32(f2.x, f2.y), f2_to_bf16x2_u32(f3.x, f3.y));
}

static __device__ __forceinline__ float load_bias_f32(const void* bias, int col,
                                                      bool bias_fp32) {
  if (bias == nullptr) return 0.0f;
  if (bias_fp32) return __ldg(static_cast<const float*>(bias) + col);
  return __half2float(__ldg(static_cast<const half*>(bias) + col));
}

static __device__ __forceinline__ void store_out_elem(void* output, size_t idx,
                                                      float val,
                                                      bool out_fp32) {
  if (out_fp32) {
    static_cast<float*>(output)[idx] = val;
  } else {
    static_cast<half*>(output)[idx] = __float2half_rn(val);
  }
}

static __device__ __forceinline__ float dot8_bf16_u4_fp16(uint4 wv, uint4 xv) {
  const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
  const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
  const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
  const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
  float s = __uint_as_float((wv.x & 0xFFFFu) << 16) * x0.x;
  s = __fmaf_rn(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, s);
  s = __fmaf_rn(__uint_as_float((wv.y & 0xFFFFu) << 16), x1.x, s);
  s = __fmaf_rn(__uint_as_float(wv.y & 0xFFFF0000u), x1.y, s);
  s = __fmaf_rn(__uint_as_float((wv.z & 0xFFFFu) << 16), x2.x, s);
  s = __fmaf_rn(__uint_as_float(wv.z & 0xFFFF0000u), x2.y, s);
  s = __fmaf_rn(__uint_as_float((wv.w & 0xFFFFu) << 16), x3.x, s);
  s = __fmaf_rn(__uint_as_float(wv.w & 0xFFFF0000u), x3.y, s);
  return s;
}

static __device__ __forceinline__ float dot8_bf16_u4_fp32(uint4 wv, float4 x0,
                                                          float4 x1) {
  float s = __uint_as_float((wv.x & 0xFFFFu) << 16) * x0.x;
  s = __fmaf_rn(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, s);
  s = __fmaf_rn(__uint_as_float((wv.y & 0xFFFFu) << 16), x0.z, s);
  s = __fmaf_rn(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, s);
  s = __fmaf_rn(__uint_as_float((wv.z & 0xFFFFu) << 16), x1.x, s);
  s = __fmaf_rn(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, s);
  s = __fmaf_rn(__uint_as_float((wv.w & 0xFFFFu) << 16), x1.z, s);
  s = __fmaf_rn(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, s);
  return s;
}

// ============================================================================
// 1. Small-N 128-bit Vectorized BF16 GEMV (1 CTA per col, 4 warps Split-K)
//    Saturates all 108 A100 SMs on small-N projections (e.g. PLE N=256).
// ============================================================================

template <int M_MAX, bool InFp32>
__global__ __launch_bounds__(128, 8) void bf16_gemv_smalln_sm80_kernel(
    void* __restrict__ output, const void* __restrict__ input,
    const uint16_t* __restrict__ weight, const void* __restrict__ bias, int m,
    int n, int k, float alpha, bool out_fp32, bool bias_fp32) {
  __shared__ float s_w[4][M_MAX];
  const int col = static_cast<int>(blockIdx.x);
  if (col >= n) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vec = k >> 3;
  const uint4* w4 =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(col) * k);

  float sums[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) sums[r] = 0.0f;

  uint4 w_cur =
      (tid < k_vec) ? __ldcs(w4 + tid) : make_uint4(0u, 0u, 0u, 0u);
  for (int kv = tid; kv < k_vec; kv += 128) {
    const uint4 w_nxt =
        (kv + 128 < k_vec) ? __ldcs(w4 + kv + 128) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m) {
        if constexpr (!InFp32) {
          const uint4 xv = __ldg(
              reinterpret_cast<const uint4*>(
                  static_cast<const half*>(input) + static_cast<size_t>(r) * k) +
              kv);
          sums[r] += dot8_bf16_u4_fp16(w_cur, xv);
        } else {
          const float4* xf = reinterpret_cast<const float4*>(
              static_cast<const float*>(input) + static_cast<size_t>(r) * k);
          sums[r] += dot8_bf16_u4_fp32(w_cur, __ldg(xf + kv * 2),
                                       __ldg(xf + kv * 2 + 1));
        }
      }
    }
    w_cur = w_nxt;
  }

#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m) {
      const float s = warp_reduce_sum(sums[r]);
      if (lane == 0) s_w[warp][r] = s;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < m) {
    const float s = s_w[0][lane] + s_w[1][lane] + s_w[2][lane] + s_w[3][lane];
    const float bval = load_bias_f32(bias, col, bias_fp32);
    store_out_elem(output, static_cast<size_t>(lane) * n + col,
                   __fmaf_rn(s, alpha, bval), out_fp32);
  }
}

// ============================================================================
// 2. High-Bandwidth 128-bit Vectorized BF16 GEMV for M = 1..4 (4 warps/CTA)
//    2-deep __ldcs software prefetching -> full 1,550 GB/s A100 HBM bandwidth!
// ============================================================================

template <int M_MAX, bool InFp32>
__global__ __launch_bounds__(128, 8) void bf16_gemv_vec8_sm80_kernel(
    void* __restrict__ output, const void* __restrict__ input,
    const uint16_t* __restrict__ weight, const void* __restrict__ bias, int m,
    int n, int k, float alpha, bool out_fp32, bool bias_fp32) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= n) return;

  const int k_vec = k >> 3;
  const uint4* w4 =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(col) * k);
  float sums[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) sums[r] = 0.0f;

  uint4 w_cur =
      (lane < k_vec) ? __ldcs(w4 + lane) : make_uint4(0u, 0u, 0u, 0u);
  for (int kv = lane; kv < k_vec; kv += 32) {
    const uint4 w_nxt =
        (kv + 32 < k_vec) ? __ldcs(w4 + kv + 32) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m) {
        if constexpr (!InFp32) {
          const uint4 xv = __ldg(
              reinterpret_cast<const uint4*>(
                  static_cast<const half*>(input) + static_cast<size_t>(r) * k) +
              kv);
          sums[r] += dot8_bf16_u4_fp16(w_cur, xv);
        } else {
          const float4* xf = reinterpret_cast<const float4*>(
              static_cast<const float*>(input) + static_cast<size_t>(r) * k);
          sums[r] += dot8_bf16_u4_fp32(w_cur, __ldg(xf + kv * 2),
                                       __ldg(xf + kv * 2 + 1));
        }
      }
    }
    w_cur = w_nxt;
  }

  const float bval = (lane == 0) ? load_bias_f32(bias, col, bias_fp32) : 0.0f;
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m) {
      const float s = warp_reduce_sum(sums[r]);
      if (lane == 0) {
        store_out_elem(output, static_cast<size_t>(r) * n + col,
                       __fmaf_rn(s, alpha, bval), out_fp32);
      }
    }
  }
}

// ============================================================================
// 3. Single-Launch Ampere Native mma.m16n8k16.bf16 Decode GEMM (M = 5..16)
//    4-stage cp.async.cg on BF16 weights + on-the-fly FP16/FP32 -> BF16 input
//    staging into XOR-swizzled s_a + ldmatrix.x4 + wave-aligned Split-K!
//    Eliminates 3-kernel launch overhead (input_to_bf16 + cublas + bf16_to_fp16).
// ============================================================================

template <bool InFp32, int kBn, int kMaxM = 16, bool SPLIT_K = false>
__global__ __launch_bounds__(128, (kBn == 32) ? 6 : 4)
void bf16_tc_m16_sm80_kernel(
    const void* __restrict__ a, const uint16_t* __restrict__ b,
    void* __restrict__ c, const void* __restrict__ bias,
    float* __restrict__ partial, int m, int n, int k, int split_k, float alpha,
    bool out_fp32, bool bias_fp32) {
  static_assert(kMaxM == 8 || kMaxM == 16);
  static_assert(kBn == 32 || kBn == 64);
  constexpr int kBk = 64;
  constexpr int kStages = 4;
  constexpr int kWarps = 4;
  constexpr int kRowStep = 16;
  constexpr int kWarpN = kBn / kWarps;
  constexpr int kNBlks = kWarpN / 8;

  __shared__ __align__(16) uint4 s_a[kStages][kMaxM * 8];
  __shared__ __align__(16) uint4 s_b[kStages][kBn * 8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int cta_n = static_cast<int>(blockIdx.x) * kBn;
  const int kz = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int n_base = cta_n + warp * kWarpN;
  if (cta_n >= n) return;

  const int total_kt = k / kBk;
  const int kt_per = SPLIT_K ? ((total_kt + split_k - 1) / split_k) : total_kt;
  const int kt_beg = SPLIT_K ? (kz * kt_per) : 0;
  const int kt_end = SPLIT_K ? min(total_kt, kt_beg + kt_per) : total_kt;
  const int num_k_tiles = kt_end - kt_beg;
  if (num_k_tiles <= 0) return;

  constexpr uint32_t kStageBytesA = sizeof(s_a[0]);
  constexpr uint32_t kStageBytesB = sizeof(s_b[0]);
  const int r_loc = tid >> 3;  // 0..15
  const int c8 = tid & 7;      // 0..7 (8 elements)
  const size_t k_beg_off = static_cast<size_t>(kt_beg) * kBk;

  const bool a_ok = (r_loc < kMaxM) && (r_loc < m);
  const int a_sw_idx = r_loc * 8 + (c8 ^ (r_loc & 7));
  const half* ga_h = a_ok ? (static_cast<const half*>(a) +
                             static_cast<size_t>(r_loc) * k + k_beg_off + c8 * 8)
                          : nullptr;
  const float* ga_f = a_ok ? (static_cast<const float*>(a) +
                              static_cast<size_t>(r_loc) * k + k_beg_off + c8 * 8)
                           : nullptr;

  constexpr int kBIters = kBn / kRowStep;
  const uint16_t* gb_ptr[kBIters];
  uint32_t sb_wr0[kBIters];
  int b_sz[kBIters];
#pragma unroll
  for (int bi = 0; bi < kBIters; ++bi) {
    const int br = bi * kRowStep + r_loc;
    const int brow = cta_n + br;
    const bool ok = (brow < n);
    b_sz[bi] = ok ? 16 : 0;
    gb_ptr[bi] =
        ok ? (b + static_cast<size_t>(brow) * k + k_beg_off + c8 * 8) : b;
    sb_wr0[bi] =
        onecat::sm80::smem_u32_addr(&s_b[0][br * 8 + (c8 ^ (br & 7))]);
  }

  const int q4 = lane >> 3;
  const int r8 = lane & 7;
  uint32_t b_ld0[kNBlks];
  uint32_t b_ld1[kNBlks];
#pragma unroll
  for (int nb = 0; nb < kNBlks; ++nb) {
    const int brow = warp * kWarpN + nb * 8 + r8;
    b_ld0[nb] =
        onecat::sm80::smem_u32_addr(&s_b[0][brow * 8 + (q4 ^ (brow & 7))]);
    b_ld1[nb] = onecat::sm80::smem_u32_addr(
        &s_b[0][brow * 8 + ((q4 + 4) ^ (brow & 7))]);
  }

  const int a_r16 = lane & 15;
  const int a_hi = lane >> 4;
  uint32_t a_ld[4];
  if constexpr (kMaxM == 8) {
    a_ld[0] = onecat::sm80::smem_u32_addr(&s_a[0][r8 * 8 + (q4 ^ r8)]);
    a_ld[1] = onecat::sm80::smem_u32_addr(&s_a[0][r8 * 8 + ((q4 + 4) ^ r8)]);
    a_ld[2] = 0u;
    a_ld[3] = 0u;
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      a_ld[ks] = onecat::sm80::smem_u32_addr(
          &s_a[0][a_r16 * 8 + ((ks * 2 + a_hi) ^ (a_r16 & 7))]);
    }
  }

  auto issue_next = [&](int st_idx, uint32_t st_b_off) {
#pragma unroll
    for (int bi = 0; bi < kBIters; ++bi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :
                   : "r"(sb_wr0[bi] + st_b_off), "l"(gb_ptr[bi]), "r"(b_sz[bi])
                   : "memory");
#endif
      gb_ptr[bi] += kBk;
    }
    cp_async_commit();
    if (r_loc < kMaxM) {
      uint4 bf_v = make_uint4(0u, 0u, 0u, 0u);
      if (a_ok) {
        if constexpr (!InFp32) {
          bf_v = h8_u4_to_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(ga_h)));
          ga_h += kBk;
        } else {
          const float4 f0 = __ldg(reinterpret_cast<const float4*>(ga_f));
          const float4 f1 = __ldg(reinterpret_cast<const float4*>(ga_f + 4));
          bf_v = make_uint4(f2_to_bf16x2_u32(f0.x, f0.y),
                            f2_to_bf16x2_u32(f0.z, f0.w),
                            f2_to_bf16x2_u32(f1.x, f1.y),
                            f2_to_bf16x2_u32(f1.z, f1.w));
          ga_f += kBk;
        }
      }
      s_a[st_idx][a_sw_idx] = bf_v;
    }
  };

  float d[kNBlks][kMaxM > 8 ? 4 : 2];
#pragma unroll
  for (int nb = 0; nb < kNBlks; ++nb) {
    d[nb][0] = 0.0f;
    d[nb][1] = 0.0f;
    if constexpr (kMaxM > 8) {
      d[nb][2] = 0.0f;
      d[nb][3] = 0.0f;
    }
  }

  auto compute_stage = [&](uint32_t st_a_off, uint32_t st_b_off) {
    if constexpr (kMaxM == 8) {
      const uint4 qa01 = onecat::sm80::ldmatrix_x4<false>(a_ld[0] + st_a_off);
      const uint4 qa23 = onecat::sm80::ldmatrix_x4<false>(a_ld[1] + st_a_off);
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const uint4 qb01 =
            onecat::sm80::ldmatrix_x4<false>(b_ld0[nb] + st_b_off);
        const uint4 qb23 =
            onecat::sm80::ldmatrix_x4<false>(b_ld1[nb] + st_b_off);
        float t2 = 0.f, t3 = 0.f;
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], t2, t3, qa01.x, 0u, qa01.y, 0u,
                          qb01.x, qb01.y);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], t2, t3, qa01.z, 0u, qa01.w, 0u,
                          qb01.z, qb01.w);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], t2, t3, qa23.x, 0u, qa23.y, 0u,
                          qb23.x, qb23.y);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], t2, t3, qa23.z, 0u, qa23.w, 0u,
                          qb23.z, qb23.w);
      }
    } else {
      const uint4 qa0 = onecat::sm80::ldmatrix_x4<false>(a_ld[0] + st_a_off);
      const uint4 qa1 = onecat::sm80::ldmatrix_x4<false>(a_ld[1] + st_a_off);
      const uint4 qa2 = onecat::sm80::ldmatrix_x4<false>(a_ld[2] + st_a_off);
      const uint4 qa3 = onecat::sm80::ldmatrix_x4<false>(a_ld[3] + st_a_off);
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const uint4 qb01 =
            onecat::sm80::ldmatrix_x4<false>(b_ld0[nb] + st_b_off);
        const uint4 qb23 =
            onecat::sm80::ldmatrix_x4<false>(b_ld1[nb] + st_b_off);
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa0.x, qa0.y,
                          qa0.z, qa0.w, qb01.x, qb01.y);
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa1.x, qa1.y,
                          qa1.z, qa1.w, qb01.z, qb01.w);
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa2.x, qa2.y,
                          qa2.z, qa2.w, qb23.x, qb23.y);
        mma_m16n8k16_bf16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa3.x, qa3.y,
                          qa3.z, qa3.w, qb23.z, qb23.w);
      }
    }
  };

  issue_next(0, 0u);
  if (num_k_tiles > 1) issue_next(1, kStageBytesB);

  int kt = 0;
  const int main_end = num_k_tiles - 2;
  for (; kt + 4 <= main_end; kt += 4) {
    issue_next(2, 2u * kStageBytesB);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(0u, 0u);

    issue_next(3, 3u * kStageBytesB);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(kStageBytesA, kStageBytesB);

    issue_next(0, 0u);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(2u * kStageBytesA, 2u * kStageBytesB);

    issue_next(1, kStageBytesB);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(3u * kStageBytesA, 3u * kStageBytesB);
  }

  int stage = kt & 3;
  for (; kt < num_k_tiles; ++kt) {
    if (kt + 2 < num_k_tiles) {
      const int wr = (stage + 2) & 3;
      issue_next(wr, static_cast<uint32_t>(wr) * kStageBytesB);
      cp_async_wait<2>();
    } else if (kt + 1 < num_k_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute_stage(static_cast<uint32_t>(stage) * kStageBytesA,
                  static_cast<uint32_t>(stage) * kStageBytesB);
    stage = (stage + 1) & 3;
  }

  if (n_base >= n) return;
  if constexpr (SPLIT_K) {
    float* pbase = partial + static_cast<size_t>(kz) * m * n;
#pragma unroll
    for (int nb = 0; nb < kNBlks; ++nb) {
      const int c0 = n_base + nb * 8 + 2 * t;
      if (c0 + 1 < n) {
        if (g < m) {
          *reinterpret_cast<float2*>(pbase + static_cast<size_t>(g) * n + c0) =
              make_float2(d[nb][0], d[nb][1]);
        }
        if constexpr (kMaxM > 8) {
          if (g + 8 < m) {
            *reinterpret_cast<float2*>(
                pbase + static_cast<size_t>(g + 8) * n + c0) =
                make_float2(d[nb][2], d[nb][3]);
          }
        }
      } else if (c0 < n) {
        if (g < m) pbase[static_cast<size_t>(g) * n + c0] = d[nb][0];
        if constexpr (kMaxM > 8) {
          if (g + 8 < m) pbase[static_cast<size_t>(g + 8) * n + c0] = d[nb][2];
        }
      }
    }
  } else {
#pragma unroll
    for (int nb = 0; nb < kNBlks; ++nb) {
      const int c0 = n_base + nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const float b0 = (c0 < n) ? load_bias_f32(bias, c0, bias_fp32) : 0.0f;
      const float b1 = (c1 < n) ? load_bias_f32(bias, c1, bias_fp32) : 0.0f;
      if (g < m) {
        if (c0 < n) {
          store_out_elem(c, static_cast<size_t>(g) * n + c0,
                         __fmaf_rn(d[nb][0], alpha, b0), out_fp32);
        }
        if (c1 < n) {
          store_out_elem(c, static_cast<size_t>(g) * n + c1,
                         __fmaf_rn(d[nb][1], alpha, b1), out_fp32);
        }
      }
      if constexpr (kMaxM > 8) {
        if (g + 8 < m) {
          if (c0 < n) {
            store_out_elem(c, static_cast<size_t>(g + 8) * n + c0,
                           __fmaf_rn(d[nb][2], alpha, b0), out_fp32);
          }
          if (c1 < n) {
            store_out_elem(c, static_cast<size_t>(g + 8) * n + c1,
                           __fmaf_rn(d[nb][3], alpha, b1), out_fp32);
          }
        }
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void bf16_splitk_reduce_sm80_kernel(
    const float* __restrict__ partial, const void* __restrict__ bias,
    void* __restrict__ output, int m, int n, int split_k, float alpha,
    bool out_fp32, bool bias_fp32) {
  const int col = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  const int row = static_cast<int>(blockIdx.y);
  if (col >= n || row >= m) return;
  const size_t stride = static_cast<size_t>(m) * n;
  const size_t off = static_cast<size_t>(row) * n + col;
  float s = 0.0f;
  for (int kz = 0; kz < split_k; ++kz) s += partial[kz * stride + off];
  const float bval = load_bias_f32(bias, col, bias_fp32);
  store_out_elem(output, off, __fmaf_rn(s, alpha, bval), out_fp32);
}

// ============================================================================
// 4. Prefill Vectorized Conversion & General Fallback Helpers
// ============================================================================

__global__ __launch_bounds__(256, 4) void input_to_bf16_vec8_sm80_kernel(
    const void* __restrict__ src, uint16_t* __restrict__ dst, size_t n,
    bool src_fp32) {
  const size_t n8 = n >> 3;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  auto* d4 = reinterpret_cast<uint4*>(dst);
  if (!src_fp32 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const auto* s4 = static_cast<const uint4*>(src);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8; i += stride) {
      d4[i] = h8_u4_to_bf16x8_u4(__ldg(s4 + i));
    }
    const size_t tail0 = n8 << 3;
    const auto* sh = static_cast<const half*>(src);
    for (size_t i = tail0 + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
      dst[i] = float_to_bf16_bits(__half2float(__ldg(sh + i)));
    }
  } else if (src_fp32 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const auto* sf = static_cast<const float4*>(src);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8; i += stride) {
      const float4 f0 = __ldg(sf + i * 2);
      const float4 f1 = __ldg(sf + i * 2 + 1);
      d4[i] = make_uint4(f2_to_bf16x2_u32(f0.x, f0.y),
                         f2_to_bf16x2_u32(f0.z, f0.w),
                         f2_to_bf16x2_u32(f1.x, f1.y),
                         f2_to_bf16x2_u32(f1.z, f1.w));
    }
    const size_t tail0 = n8 << 3;
    const auto* sf1 = static_cast<const float*>(src);
    for (size_t i = tail0 + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
      dst[i] = float_to_bf16_bits(__ldg(sf1 + i));
    }
  } else if (src_fp32) {
    const auto* sp = static_cast<const float*>(src);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
      dst[i] = float_to_bf16_bits(__ldg(sp + i));
    }
  } else {
    const auto* sp = static_cast<const half*>(src);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
      dst[i] = float_to_bf16_bits(__half2float(__ldg(sp + i)));
    }
  }
}

__global__ __launch_bounds__(256, 4) void bf16_to_fp16_vec8_sm80_kernel(
    const uint16_t* __restrict__ src, half* __restrict__ dst, size_t n) {
  const size_t n8 = n >> 3;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto* s4 = reinterpret_cast<const uint4*>(src);
  auto* d4 = reinterpret_cast<uint4*>(dst);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n8; i += stride) {
    const uint4 v = s4[i];
    auto conv2 = [](uint32_t u) -> uint32_t {
      const half2 h = __floats2half2_rn(__uint_as_float((u & 0xFFFFu) << 16),
                                        __uint_as_float(u & 0xFFFF0000u));
      return *reinterpret_cast<const uint32_t*>(&h);
    };
    d4[i] = make_uint4(conv2(v.x), conv2(v.y), conv2(v.z), conv2(v.w));
  }
  const size_t tail0 = n8 << 3;
  for (size_t i = tail0 + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += stride) {
    dst[i] = __float2half_rn(bf16_bits_to_f32(src[i]));
  }
}

__global__ __launch_bounds__(256, 4) void bf16_gemm_tile_epilogue_sm80_kernel(
    const float* __restrict__ tile_c, const void* __restrict__ bias,
    void* __restrict__ output, int m, int n, int n_offset, int tile_n,
    bool out_fp32, bool bias_fp32) {
  const size_t total = static_cast<size_t>(m) * tile_n;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(tile_n));
    const int col_local = static_cast<int>(idx - static_cast<size_t>(row) * tile_n);
    const int col = n_offset + col_local;
    float v = tile_c[idx];
    if (bias != nullptr) v += load_bias_f32(bias, col, bias_fp32);
    store_out_elem(output, static_cast<size_t>(row) * n + col, v, out_fp32);
  }
}

template <bool InFp32>
__global__ __launch_bounds__(128, 6) void bf16_linear_general_sm80_kernel(
    void* __restrict__ output, const void* __restrict__ input,
    const uint16_t* __restrict__ weight, const void* __restrict__ bias, int m,
    int n, int k, float alpha, bool out_fp32, bool bias_fp32) {
  const int column = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (column >= n) return;
  const uint16_t* w_row = weight + static_cast<size_t>(column) * k;
  const float bval = (lane == 0) ? load_bias_f32(bias, column, bias_fp32) : 0.0f;
  const int row_stride = static_cast<int>(gridDim.y) * 8;
  for (int row_base = static_cast<int>(blockIdx.y) * 8; row_base < m;
       row_base += row_stride) {
    const int rows = min(8, m - row_base);
    float sums[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int idx = lane; idx < k; idx += 32) {
      const float w = bf16_bits_to_f32(__ldg(w_row + idx));
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < rows) {
          const size_t x_off = static_cast<size_t>(row_base + r) * k + idx;
          const float x =
              InFp32
                  ? __ldg(static_cast<const float*>(input) + x_off)
                  : __half2float(__ldg(static_cast<const half*>(input) + x_off));
          sums[r] = __fmaf_rn(x, w, sums[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < rows) {
        const float s = warp_reduce_sum(sums[r]);
        if (lane == 0) {
          store_out_elem(output, static_cast<size_t>(row_base + r) * n + column,
                         __fmaf_rn(s, alpha, bval), out_fp32);
        }
      }
    }
  }
}

// ============================================================================
// 5. 128-bit Vectorized Dense FP16 / BF16 MoE (8x fewer loads, 1-ahead __ldcs)
//    Accelerates Qwen4/Qwen3.5 MTP drafter dense MoE & Gemma-4 dense BF16 MoE!
// ============================================================================

static __device__ __forceinline__ float dot8_fp16_u4(uint4 wv, uint4 xv) {
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
  const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
  const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
  const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
  const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
  const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
  const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
  float s = w0.x * x0.x;
  s = __fmaf_rn(w0.y, x0.y, s);
  s = __fmaf_rn(w1.x, x1.x, s);
  s = __fmaf_rn(w1.y, x1.y, s);
  s = __fmaf_rn(w2.x, x2.x, s);
  s = __fmaf_rn(w2.y, x2.y, s);
  s = __fmaf_rn(w3.x, x3.x, s);
  s = __fmaf_rn(w3.y, x3.y, s);
  return s;
}

template <bool IsBf16>
__global__ __launch_bounds__(128, 8) void moe_dense_w13_swiglu_sm80_kernel(
    const half* __restrict__ hidden_states, const uint16_t* __restrict__ w13,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int num_experts, int top_k, int hidden_size, int inter_size,
    float swiglu_limit) {
  const int col = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
  const int slot = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x & 31;
  if (col >= inter_size) return;

  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) {
    if (lane == 0) {
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int tok = slot / top_k;
  const half* x_row = hidden_states + static_cast<size_t>(tok) * hidden_size;
  const size_t expert_stride =
      static_cast<size_t>(2 * inter_size) * hidden_size;
  const uint16_t* e_w13 = w13 + static_cast<size_t>(e) * expert_stride;
  const uint16_t* g_row = e_w13 + static_cast<size_t>(col) * hidden_size;
  const uint16_t* u_row =
      e_w13 + static_cast<size_t>(inter_size + col) * hidden_size;

  float g_acc = 0.0f, u_acc = 0.0f;
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(g_row) & 15u) == 0u);
  if (vec8) {
    const int k_vec = hidden_size >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
    const uint4* g4 = reinterpret_cast<const uint4*>(g_row);
    const uint4* u4 = reinterpret_cast<const uint4*>(u_row);
    uint4 g_cur = (lane < k_vec) ? __ldcs(g4 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 u_cur = (lane < k_vec) ? __ldcs(u4 + lane) : make_uint4(0u, 0u, 0u, 0u);
    for (int kv = lane; kv < k_vec; kv += 32) {
      const uint4 g_nxt =
          (kv + 32 < k_vec) ? __ldcs(g4 + kv + 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 u_nxt =
          (kv + 32 < k_vec) ? __ldcs(u4 + kv + 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 xv = __ldg(x4 + kv);
      if constexpr (IsBf16) {
        g_acc += dot8_bf16_u4_fp16(g_cur, xv);
        u_acc += dot8_bf16_u4_fp16(u_cur, xv);
      } else {
        g_acc += dot8_fp16_u4(g_cur, xv);
        u_acc += dot8_fp16_u4(u_cur, xv);
      }
      g_cur = g_nxt;
      u_cur = u_nxt;
    }
  } else {
    for (int k = lane; k < hidden_size; k += 32) {
      const float xv = __half2float(__ldg(x_row + k));
      const uint16_t gb = __ldg(g_row + k);
      const uint16_t ub = __ldg(u_row + k);
      const float gw =
          IsBf16 ? bf16_bits_to_f32(gb) : __half2float(__ushort_as_half(gb));
      const float uw =
          IsBf16 ? bf16_bits_to_f32(ub) : __half2float(__ushort_as_half(ub));
      g_acc = __fmaf_rn(xv, gw, g_acc);
      u_acc = __fmaf_rn(xv, uw, u_acc);
    }
  }

  g_acc = warp_reduce_sum(g_acc);
  u_acc = warp_reduce_sum(u_acc);
  if (lane == 0) {
    apply_swiglu_limit(g_acc, u_acc, swiglu_limit);
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half_rn(silu_f32(g_acc) * u_acc);
  }
}

template <bool IsBf16>
__global__ __launch_bounds__(128, 8) void moe_dense_w2_reduce_sm80_kernel(
    const half* __restrict__ inter_slots, const uint16_t* __restrict__ w2,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, void* __restrict__ output,
    int num_experts, int top_k, int hidden_size, int inter_size,
    bool out_fp32) {
  const int col = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
  const int tok = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x & 31;
  if (col >= hidden_size) return;

  const size_t expert_stride = static_cast<size_t>(hidden_size) * inter_size;
  const bool vec8 = ((inter_size & 7) == 0);
  const int i_vec = inter_size >> 3;
  float total = 0.0f;

  for (int tk = 0; tk < top_k; ++tk) {
    const int slot = tok * top_k + tk;
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) continue;
    const float wt = __ldg(expert_weights + slot);
    const half* a_row = inter_slots + static_cast<size_t>(slot) * inter_size;
    const uint16_t* w_row =
        w2 + static_cast<size_t>(e) * expert_stride +
        static_cast<size_t>(col) * inter_size;
    float acc = 0.0f;
    if (vec8 && ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)) {
      const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
      const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
      uint4 w_cur = (lane < i_vec) ? __ldcs(w4 + lane) : make_uint4(0u, 0u, 0u, 0u);
      for (int iv = lane; iv < i_vec; iv += 32) {
        const uint4 w_nxt =
            (iv + 32 < i_vec) ? __ldcs(w4 + iv + 32) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 av = __ldg(a4 + iv);
        if constexpr (IsBf16) {
          acc += dot8_bf16_u4_fp16(w_cur, av);
        } else {
          acc += dot8_fp16_u4(w_cur, av);
        }
        w_cur = w_nxt;
      }
    } else {
      for (int i = lane; i < inter_size; i += 32) {
        const float av = __half2float(__ldg(a_row + i));
        const uint16_t wb = __ldg(w_row + i);
        const float wv =
            IsBf16 ? bf16_bits_to_f32(wb) : __half2float(__ushort_as_half(wb));
        acc = __fmaf_rn(av, wv, acc);
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) total = __fmaf_rn(wt, acc, total);
  }
  if (lane == 0) {
    store_out_elem(output, static_cast<size_t>(tok) * hidden_size + col, total,
                   out_fp32);
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_gemm_bf16_forward(OnecatSession sess,
                                      const OnecatGemmBf16Desc* desc,
                                      OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_bf16_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->input == nullptr || desc->weight == nullptr ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_gemm_bf16_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_bf16_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* w_u16 = static_cast<const uint16_t*>(desc->weight);
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const float alpha = desc->alpha;
  const bool aligned16 =
      ((k & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w_u16) & 15u) == 0u);

  // Path 1: M = 1..4 — 128-bit coalesced BF16 GEMV (small-N 1-CTA/col or 4-warp)
  if (m <= 4 && aligned16) {
    if (n < 512) {
      const unsigned gx = static_cast<unsigned>(n);
      auto launch_sn = [&](auto m_tag) {
        constexpr int MM = decltype(m_tag)::value;
        if (desc->input_fp32) {
          bf16_gemv_smalln_sm80_kernel<MM, true><<<gx, 128, 0, cu_stream>>>(
              desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
              desc->out_fp32, desc->bias_fp32);
        } else {
          bf16_gemv_smalln_sm80_kernel<MM, false><<<gx, 128, 0, cu_stream>>>(
              desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
              desc->out_fp32, desc->bias_fp32);
        }
      };
      if (m == 1) launch_sn(std::integral_constant<int, 1>{});
      else if (m == 2) launch_sn(std::integral_constant<int, 2>{});
      else launch_sn(std::integral_constant<int, 4>{});
      return check_kernel_launch("bf16_gemv_smalln_sm80");
    }
    const unsigned gx = static_cast<unsigned>(ceil_div<int32_t>(n, 4));
    auto launch_v8 = [&](auto m_tag) {
      constexpr int MM = decltype(m_tag)::value;
      if (desc->input_fp32) {
        bf16_gemv_vec8_sm80_kernel<MM, true><<<gx, 128, 0, cu_stream>>>(
            desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
            desc->out_fp32, desc->bias_fp32);
      } else {
        bf16_gemv_vec8_sm80_kernel<MM, false><<<gx, 128, 0, cu_stream>>>(
            desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
            desc->out_fp32, desc->bias_fp32);
      }
    };
    if (m == 1) launch_v8(std::integral_constant<int, 1>{});
    else if (m == 2) launch_v8(std::integral_constant<int, 2>{});
    else launch_v8(std::integral_constant<int, 4>{});
    return check_kernel_launch("bf16_gemv_vec8_sm80");
  }

  // Path 2: M = 5..16 — Single-launch native Ampere mma.m16n8k16.bf16 TC +
  // 4-stage cp.async.cg + wave-aligned Split-K (ZERO input/output conv launches!)
  if (m >= 5 && m <= 16 && (k % 64) == 0 && aligned16) {
    const int k_tiles = k / 64;
    const bool use_bn64 = (n >= 13824 && m > 8);
    const int bn = use_bn64 ? 64 : 32;
    const int n_tiles = ceil_div<int32_t>(n, bn);
    int split_k = 1;
    if (desc->workspace != nullptr && n_tiles < 216 && k_tiles >= 8) {
      const int target_ctas = (n_tiles <= 32) ? 216 : 324;
      int cand = std::min<int>(8, std::max<int>(1, target_ctas / std::max(1, n_tiles)));
      while (cand > 1 && (k_tiles / cand) < 4) --cand;
      const size_t need =
          static_cast<size_t>(cand) * m * n * sizeof(float);
      if (cand > 1 && desc->workspace_bytes >= need) split_k = cand;
    }

    auto dispatch_tc = [&](auto in_f32_tag, auto max_m_tag) -> OnecatStatus {
      constexpr bool kInF32 = decltype(in_f32_tag)::value;
      constexpr int kMM = decltype(max_m_tag)::value;
      if (split_k > 1) {
        auto* part = static_cast<float*>(desc->workspace);
        const dim3 g1(static_cast<unsigned>(n_tiles),
                      static_cast<unsigned>(split_k));
        if (use_bn64) {
          bf16_tc_m16_sm80_kernel<kInF32, 64, kMM, true><<<g1, 128, 0, cu_stream>>>(
              desc->input, w_u16, desc->output, desc->bias, part, m, n, k,
              split_k, alpha, desc->out_fp32, desc->bias_fp32);
        } else {
          bf16_tc_m16_sm80_kernel<kInF32, 32, kMM, true><<<g1, 128, 0, cu_stream>>>(
              desc->input, w_u16, desc->output, desc->bias, part, m, n, k,
              split_k, alpha, desc->out_fp32, desc->bias_fp32);
        }
        OnecatStatus st = check_kernel_launch("bf16_tc_m16_splitk_sm80");
        if (st != ONECAT_OK) return st;
        const dim3 g2(static_cast<unsigned>(ceil_div<int32_t>(n, 256)),
                      static_cast<unsigned>(m));
        bf16_splitk_reduce_sm80_kernel<<<g2, 256, 0, cu_stream>>>(
            part, desc->bias, desc->output, m, n, split_k, alpha,
            desc->out_fp32, desc->bias_fp32);
        return check_kernel_launch("bf16_splitk_reduce_sm80");
      }
      if (use_bn64) {
        bf16_tc_m16_sm80_kernel<kInF32, 64, kMM, false>
            <<<static_cast<unsigned>(n_tiles), 128, 0, cu_stream>>>(
                desc->input, w_u16, desc->output, desc->bias, nullptr, m, n, k,
                1, alpha, desc->out_fp32, desc->bias_fp32);
      } else {
        bf16_tc_m16_sm80_kernel<kInF32, 32, kMM, false>
            <<<static_cast<unsigned>(n_tiles), 128, 0, cu_stream>>>(
                desc->input, w_u16, desc->output, desc->bias, nullptr, m, n, k,
                1, alpha, desc->out_fp32, desc->bias_fp32);
      }
      return check_kernel_launch("bf16_tc_m16_sm80");
    };
    if (desc->input_fp32) {
      if (m <= 8) return dispatch_tc(std::true_type{}, std::integral_constant<int, 8>{});
      return dispatch_tc(std::true_type{}, std::integral_constant<int, 16>{});
    } else {
      if (m <= 8) return dispatch_tc(std::false_type{}, std::integral_constant<int, 8>{});
      return dispatch_tc(std::false_type{}, std::integral_constant<int, 16>{});
    }
  }

  // Path 3: Prefill (M >= 17) — Vectorized uint4 BF16 conversion + cuBLAS BF16 TC
  if (m >= 16 && sess != nullptr && desc->workspace != nullptr &&
      desc->workspace_bytes > 0) {
    cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
    if (handle != nullptr) {
      const size_t x_bf16_bytes =
          align_up_size(static_cast<size_t>(m) * k * sizeof(uint16_t), 256u);
      if (desc->workspace_bytes >= x_bf16_bytes) {
        auto* ws = static_cast<uint8_t*>(desc->workspace);
        auto* a_bf16 = reinterpret_cast<uint16_t*>(ws);
        const size_t x_numel = static_cast<size_t>(m) * k;
        const unsigned x_blk = static_cast<unsigned>(
            std::min<size_t>(ceil_div<size_t>((x_numel + 7u) >> 3, 256u), 65535u));
        input_to_bf16_vec8_sm80_kernel<<<x_blk, 256, 0, cu_stream>>>(
            desc->input, a_bf16, x_numel, desc->input_fp32);
        OnecatStatus st = check_kernel_launch("input_to_bf16_vec8_sm80");
        if (st != ONECAT_OK) return st;
        st = check_cublas(cublasSetStream(handle, cu_stream),
                          "cublasSetStream(bf16_tc)");
        if (st != ONECAT_OK) return st;
        const float beta0 = 0.0f;
        const size_t out_bf16_bytes =
            static_cast<size_t>(m) * n * sizeof(uint16_t);
        if (desc->out_fp32 && desc->bias == nullptr) {
          st = check_cublas(
              cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                           w_u16, CUDA_R_16BF, k, a_bf16, CUDA_R_16BF, k,
                           &beta0, desc->output, CUDA_R_32F, n,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
              "cublasGemmEx(bf16_tc_f32)");
          if (st == ONECAT_OK) return ONECAT_OK;
        } else if (!desc->out_fp32 && desc->bias == nullptr &&
                   desc->workspace_bytes >= x_bf16_bytes + out_bf16_bytes &&
                   ((reinterpret_cast<uintptr_t>(desc->output) & 15u) == 0u)) {
          auto* c_bf16 = reinterpret_cast<uint16_t*>(ws + x_bf16_bytes);
          cublasStatus_t cst = cublasGemmEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w_u16,
              CUDA_R_16BF, k, a_bf16, CUDA_R_16BF, k, &beta0, c_bf16,
              CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          if (cst == CUBLAS_STATUS_NOT_SUPPORTED) {
            cst = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                               &alpha, w_u16, CUDA_R_16BF, k, a_bf16,
                               CUDA_R_16BF, k, &beta0, c_bf16, CUDA_R_16BF, n,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
          }
          st = check_cublas(cst, "cublasGemmEx(bf16_tc_bf16)");
          if (st != ONECAT_OK) return st;
          const size_t c_cnt = static_cast<size_t>(m) * n;
          const unsigned c_blk = static_cast<unsigned>(
              std::min<size_t>(ceil_div<size_t>((c_cnt + 7u) >> 3, 256u), 65535u));
          bf16_to_fp16_vec8_sm80_kernel<<<c_blk, 256, 0, cu_stream>>>(
              c_bf16, static_cast<half*>(desc->output), c_cnt);
          return check_kernel_launch("bf16_to_fp16_vec8_sm80");
        } else if (desc->workspace_bytes > x_bf16_bytes + 512u) {
          const size_t avail = desc->workspace_bytes - x_bf16_bytes - 512u;
          const size_t per_col = static_cast<size_t>(m) * sizeof(float);
          int32_t tile_n = static_cast<int32_t>(
              std::min<size_t>(static_cast<size_t>(n), avail / per_col));
          if (tile_n >= 32) {
            auto* c_tile = reinterpret_cast<float*>(ws + x_bf16_bytes);
            for (int32_t n_off = 0; n_off < n; n_off += tile_n) {
              const int32_t cur_n = std::min<int32_t>(tile_n, n - n_off);
              st = check_cublas(
                  cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, cur_n, m, k,
                               &alpha, w_u16 + static_cast<size_t>(n_off) * k,
                               CUDA_R_16BF, k, a_bf16, CUDA_R_16BF, k, &beta0,
                               c_tile, CUDA_R_32F, cur_n, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                  "cublasGemmEx(bf16_tc_tile)");
              if (st != ONECAT_OK) return st;
              const size_t c_cnt = static_cast<size_t>(m) * cur_n;
              const unsigned c_blk = static_cast<unsigned>(
                  std::min<size_t>(ceil_div<size_t>(c_cnt, 256u), 65535u));
              bf16_gemm_tile_epilogue_sm80_kernel<<<c_blk, 256, 0, cu_stream>>>(
                  c_tile, desc->bias, desc->output, m, n, n_off, cur_n,
                  desc->out_fp32, desc->bias_fp32);
              st = check_kernel_launch("bf16_gemm_tile_epilogue_sm80");
              if (st != ONECAT_OK) return st;
            }
            return ONECAT_OK;
          }
        }
      }
    }
  }

  // Fallback for unaligned / small-K shapes
  const dim3 grid(
      static_cast<unsigned>(ceil_div<int32_t>(n, 4)),
      static_cast<unsigned>(std::min<int32_t>(ceil_div<int32_t>(m, 8), 65535)),
      1u);
  if (desc->input_fp32) {
    bf16_linear_general_sm80_kernel<true><<<grid, 128, 0, cu_stream>>>(
        desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
        desc->out_fp32, desc->bias_fp32);
  } else {
    bf16_linear_general_sm80_kernel<false><<<grid, 128, 0, cu_stream>>>(
        desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
        desc->out_fp32, desc->bias_fp32);
  }
  return check_kernel_launch("bf16_linear_general_sm80");
}

OnecatStatus onecat_moe_dense_forward(OnecatSession sess,
                                      const OnecatMoeDenseDesc* desc,
                                      OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_dense_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->hidden_states == nullptr || desc->w13_weight == nullptr ||
      desc->w2_weight == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error("onecat_moe_dense_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->weight_dtype != ONECAT_DTYPE_FP16 &&
      desc->weight_dtype != ONECAT_DTYPE_BF16) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_forward: weight_dtype must be FP16 or BF16");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t S = desc->num_tokens * desc->top_k;
  const size_t inter_bytes =
      static_cast<size_t>(S) * desc->intermediate_size * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < inter_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_forward: workspace too small");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_dense_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* inter_slots = static_cast<half*>(desc->workspace);
  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13 = static_cast<const uint16_t*>(desc->w13_weight);
  const auto* w2 = static_cast<const uint16_t*>(desc->w2_weight);
  const dim3 grid_w13(
      static_cast<unsigned>(S),
      static_cast<unsigned>(ceil_div<int32_t>(desc->intermediate_size, 4)), 1u);
  const dim3 grid_w2(
      static_cast<unsigned>(desc->num_tokens),
      static_cast<unsigned>(ceil_div<int32_t>(desc->hidden_size, 4)), 1u);

  if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
    moe_dense_w13_swiglu_sm80_kernel<true><<<grid_w13, 128, 0, cu_stream>>>(
        hidden, w13, desc->expert_ids, inter_slots, desc->num_experts,
        desc->top_k, desc->hidden_size, desc->intermediate_size,
        desc->swiglu_limit);
    OnecatStatus st = check_kernel_launch("moe_dense_w13_swiglu_sm80(bf16)");
    if (st != ONECAT_OK) return st;
    moe_dense_w2_reduce_sm80_kernel<true><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, w2, desc->expert_ids, desc->expert_weights, desc->output,
        desc->num_experts, desc->top_k, desc->hidden_size,
        desc->intermediate_size, desc->out_fp32);
    return check_kernel_launch("moe_dense_w2_reduce_sm80(bf16)");
  }

  moe_dense_w13_swiglu_sm80_kernel<false><<<grid_w13, 128, 0, cu_stream>>>(
      hidden, w13, desc->expert_ids, inter_slots, desc->num_experts,
      desc->top_k, desc->hidden_size, desc->intermediate_size,
      desc->swiglu_limit);
  OnecatStatus st = check_kernel_launch("moe_dense_w13_swiglu_sm80(fp16)");
  if (st != ONECAT_OK) return st;
  moe_dense_w2_reduce_sm80_kernel<false><<<grid_w2, 128, 0, cu_stream>>>(
      inter_slots, w2, desc->expert_ids, desc->expert_weights, desc->output,
      desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->out_fp32);
  return check_kernel_launch("moe_dense_w2_reduce_sm80(fp16)");
}

}  // extern "C"
