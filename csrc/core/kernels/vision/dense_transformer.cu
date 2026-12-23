// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "kernels/common/core_common.cuh"

#include <cstdint>

namespace onecat::vision_detail {

OnecatStatus launch_dense_flash_sdpa(const __half* q, const __half* k,
                                     const __half* v, __half* out,
                                     int32_t batch, int32_t seq, int32_t heads,
                                     int32_t dim, bool causal, int32_t cur_dev,
                                     cudaStream_t cu);

}  // namespace onecat::vision_detail

namespace {
using onecat::detail::unwrap_stream;
using onecat::sm70::block_reduce_max;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

__host__ __forceinline__ bool is_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ half2 u32_to_h2(uint32_t u) {
  return *reinterpret_cast<const half2*>(&u);
}

__device__ __forceinline__ uint32_t h2_to_u32(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float sum_sq_u4(uint4 v) {
  const float2 f0 = __half22float2(u32_to_h2(v.x));
  const float2 f1 = __half22float2(u32_to_h2(v.y));
  const float2 f2 = __half22float2(u32_to_h2(v.z));
  const float2 f3 = __half22float2(u32_to_h2(v.w));
  return fmaf(f0.x, f0.x,
              fmaf(f0.y, f0.y,
                   fmaf(f1.x, f1.x,
                        fmaf(f1.y, f1.y,
                             fmaf(f2.x, f2.x,
                                  fmaf(f2.y, f2.y,
                                       fmaf(f3.x, f3.x, f3.y * f3.y)))))));
}

__device__ __forceinline__ uint32_t norm_mod_h2(uint32_t x_u, uint32_t g_u,
                                                uint32_t sh_u, uint32_t sc_u,
                                                float inv, bool has_mod) {
  const float2 xf = __half22float2(u32_to_h2(x_u));
  const float2 gf = __half22float2(u32_to_h2(g_u));
  float v0 = xf.x * inv * gf.x;
  float v1 = xf.y * inv * gf.y;
  if (has_mod) {
    const float2 sh = __half22float2(u32_to_h2(sh_u));
    const float2 sc = __half22float2(u32_to_h2(sc_u));
    v0 = fmaf(v0, 1.0f + sc.x, sh.x);
    v1 = fmaf(v1, 1.0f + sc.y, sh.y);
  }
  return h2_to_u32(__floats2half2_rn(v0, v1));
}

__device__ __forceinline__ uint4 norm_mod_u4(uint4 x, uint4 g, uint4 sh,
                                             uint4 sc, float inv,
                                             bool has_mod) {
  return make_uint4(norm_mod_h2(x.x, g.x, sh.x, sc.x, inv, has_mod),
                    norm_mod_h2(x.y, g.y, sh.y, sc.y, inv, has_mod),
                    norm_mod_h2(x.z, g.z, sh.z, sc.z, inv, has_mod),
                    norm_mod_h2(x.w, g.w, sh.w, sc.w, inv, has_mod));
}

__device__ __forceinline__ uint32_t gated_add_h2(uint32_t x_u, uint32_t dx_u,
                                                 uint32_t g_u, bool has_gate) {
  const float2 xf = __half22float2(u32_to_h2(x_u));
  const float2 dxf = __half22float2(u32_to_h2(dx_u));
  float g0 = 1.0f;
  float g1 = 1.0f;
  if (has_gate) {
    const float2 gf = __half22float2(u32_to_h2(g_u));
    g0 = gf.x;
    g1 = gf.y;
  }
  return h2_to_u32(__floats2half2_rn(fmaf(g0, dxf.x, xf.x),
                                     fmaf(g1, dxf.y, xf.y)));
}

__device__ __forceinline__ uint4 gated_add_u4(uint4 x, uint4 dx, uint4 g,
                                              bool has_gate) {
  return make_uint4(gated_add_h2(x.x, dx.x, g.x, has_gate),
                    gated_add_h2(x.y, dx.y, g.y, has_gate),
                    gated_add_h2(x.z, dx.z, g.z, has_gate),
                    gated_add_h2(x.w, dx.w, g.w, has_gate));
}

// H4 has one minus sign per row, at the antidiagonal. Its fourth Kronecker
// power is symmetric and self-inverse after division by 16. All intermediate
// sums are small integers, so the only rounding is the final scale and store.
__global__ void unpack(const int8_t* codes, const float* scales, half* y,
                       int width) {
  __shared__ int shared[256];
  const int lane = threadIdx.x;
  const int i = blockIdx.x * 256 + lane;
  int v = codes[i];
#pragma unroll
  for (int stride = 1; stride <= 4; stride *= 4) {
    v += __shfl_xor_sync(0xffffffff, v, stride) +
         __shfl_xor_sync(0xffffffff, v, 2 * stride) -
         __shfl_xor_sync(0xffffffff, v, 3 * stride);
  }
#pragma unroll
  for (int stride = 16; stride <= 64; stride *= 4) {
    shared[lane] = v;
    __syncthreads();
    v += shared[lane ^ stride] + shared[lane ^ (2 * stride)] -
         shared[lane ^ (3 * stride)];
    __syncthreads();
  }
  y[i] = __float2half_rn(v * (scales[i / width] * 0.0625f));
}

// A half warp rotates 256 codes in registers. Encode two integer sums as
// low + 65536 * high (mod 2^32). Even the last H4 tensor power has only
// 136 positive and 120 negative terms, so both signed results fit in i16.
// Adding 32768 just before extraction compensates for a negative low sum.
__global__ void unpack_aligned(const int8_t* codes, const float* scales,
                               half* y, int width) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
  uint4 raw = reinterpret_cast<const uint4*>(codes)[i / 16];
  float scale = scales[i / width] * 0.0625f;
  uint32_t v[8];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int w = reinterpret_cast<const int*>(&raw)[g];
    int a = static_cast<int8_t>(w), b = static_cast<int8_t>(w >> 8),
        c = static_cast<int8_t>(w >> 16), d = static_cast<int8_t>(w >> 24);
    int total = a + b + c + d;
    v[g * 2] = uint32_t(total - 2 * d) + (uint32_t(total - 2 * c) << 16);
    v[g * 2 + 1] = uint32_t(total - 2 * b) + (uint32_t(total - 2 * a) << 16);
  }
#pragma unroll
  for (int j = 0; j < 2; j++) {
    unsigned s = v[j] + v[j + 2] + v[j + 4] + v[j + 6];
    unsigned a = v[j], b = v[j + 2];
    v[j] = s - 2 * v[6 + j];
    v[j + 2] = s - 2 * v[4 + j];
    v[j + 4] = s - 2 * b;
    v[j + 6] = s - 2 * a;
  }
#pragma unroll
  for (int stride = 1; stride <= 4; stride *= 4) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      uint32_t x = v[j];
      v[j] = x + __shfl_xor_sync(0xffffffff, x, stride) +
             __shfl_xor_sync(0xffffffff, x, stride * 2) -
             __shfl_xor_sync(0xffffffff, x, stride * 3);
    }
  }
  alignas(16) half2 a[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int lo = static_cast<int16_t>(v[j]),
        hi = static_cast<int16_t>((v[j] + 32768u) >> 16);
    a[j] = __floats2half2_rn(float(lo) * scale, float(hi) * scale);
  }
  reinterpret_cast<uint4*>(y)[i / 8] = *reinterpret_cast<uint4*>(a);
  reinterpret_cast<uint4*>(y)[i / 8 + 1] = *reinterpret_cast<uint4*>(a + 4);
}

// Vectorized 1-pass-over-X Segment RMSNorm (registers cache up to 2 uint4/tid,
// covering width <= 6144 at 384 threads with zero HBM re-reads).
__global__ __launch_bounds__(384, 2) void segment_rms_vec8(
    const half* __restrict__ x, const half* __restrict__ gamma,
    const half* __restrict__ mod, const int32_t* __restrict__ row_slots,
    half* __restrict__ y, int width, int prefix, int slot_stride_vecs,
    float eps) {
  __shared__ float sums[12];
  const int row = static_cast<int>(blockIdx.x);
  const int vec_w = width >> 3;
  const uint4* xv =
      reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * width);
  uint4* yv = reinterpret_cast<uint4*>(y + static_cast<int64_t>(row) * width);
  const uint4* gv = reinterpret_cast<const uint4*>(gamma);
  const bool has_mod = (mod != nullptr);
  const int64_t slot = row_slots ? static_cast<int64_t>(row_slots[row])
                                 : (row < prefix ? 1 : 0);
  const half* mod_row =
      has_mod ? (mod + slot * slot_stride_vecs * width) : nullptr;
  const uint4* shv =
      has_mod ? reinterpret_cast<const uint4*>(mod_row) : nullptr;
  const uint4* scv =
      has_mod ? reinterpret_cast<const uint4*>(mod_row + width) : nullptr;

  uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
  float sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x), it = 0; i < vec_w;
       i += 384, ++it) {
    const uint4 v = xv[i];
    if (it == 0) rx0 = v;
    if (it == 1) rx1 = v;
    sq += sum_sq_u4(v);
  }
  const float inv = rsqrtf(block_reduce_sum<12>(sq, sums) / width + eps);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (int i = static_cast<int>(threadIdx.x), it = 0; i < vec_w;
       i += 384, ++it) {
    const uint4 v = (it == 0) ? rx0 : ((it == 1) ? rx1 : xv[i]);
    const uint4 g = __ldg(gv + i);
    const uint4 sh = has_mod ? __ldg(shv + i) : z4;
    const uint4 sc = has_mod ? __ldg(scv + i) : z4;
    yv[i] = norm_mod_u4(v, g, sh, sc, inv, has_mod);
  }
}

__global__ void segment_rms_scalar(const half* x, const half* gamma,
                                   const half* mod, const int32_t* row_slots,
                                   half* y, int width, int prefix,
                                   int slot_stride_vecs, float eps) {
  __shared__ float sums[8];
  const int row = static_cast<int>(blockIdx.x);
  const int64_t base = static_cast<int64_t>(row) * width;
  if (mod) {
    const int64_t slot = row_slots ? static_cast<int64_t>(row_slots[row])
                                   : (row < prefix ? 1 : 0);
    mod += slot * slot_stride_vecs * width;
  }
  float sq = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float v = __half2float(x[base + i]);
    sq += v * v;
  }
  const float inv = rsqrtf(block_reduce_sum<8>(sq, sums) / width + eps);
  for (int i = threadIdx.x; i < width; i += 256) {
    float v = __half2float(x[base + i]) * inv * __half2float(gamma[i]);
    if (mod) v = v * (1.0f + __half2float(mod[i + width])) + __half2float(mod[i]);
    y[base + i] = __float2half_rn(v);
  }
}

__global__ __launch_bounds__(256, 4) void segment_add_vec8(
    half* __restrict__ x, const half* __restrict__ dx,
    const half* __restrict__ gate, int width, int prefix) {
  const int row = static_cast<int>(blockIdx.x);
  const int vec_w = width >> 3;
  uint4* xv =
      reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * width);
  const uint4* dxv =
      reinterpret_cast<const uint4*>(dx + static_cast<int64_t>(row) * width);
  const bool has_gate = (gate != nullptr);
  const uint4* gv =
      has_gate
          ? reinterpret_cast<const uint4*>(gate +
                                           (row < prefix ? 6 * width : 0))
          : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (int i = static_cast<int>(threadIdx.x); i < vec_w; i += 256) {
    const uint4 g = has_gate ? __ldg(gv + i) : z4;
    xv[i] = gated_add_u4(xv[i], dxv[i], g, has_gate);
  }
}

__global__ void segment_add_scalar(half* x, const half* dx, const half* gate,
                                   int n, int width, int prefix) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float g =
        gate ? __half2float(
                   gate[(i < prefix * width ? 6 * width : 0) + i % width])
             : 1.0f;
    x[i] = __float2half_rn(__half2float(x[i]) + g * __half2float(dx[i]));
  }
}

// Vectorized Q/K RMSNorm + partial split-half RoPE + layout transpose to
// contiguous [B, H, S, D] for FlashAttention-2 (zero global re-reads, L1-shared
// RoPE across heads of the same token, coalesced uint2/uint32 stores).
template <int D>
__global__ __launch_bounds__(256, 4) void prepare_flash_vec(
    const half* __restrict__ src, const half* __restrict__ qw,
    const half* __restrict__ kw, const float* __restrict__ rope,
    half* __restrict__ dst_q, half* __restrict__ dst_k,
    half* __restrict__ dst_v, int seq, int heads, int kv, int pairs, float eps,
    bool interleaved) {
  constexpr int kVec = D / 32;  // 4 for D=128, 2 for D=64
  __shared__ float s_buf[8][D];

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y) * 8 + warp;
  if (h >= heads) return;
  const int b = static_cast<int>(blockIdx.z);

  const int64_t src_row =
      (static_cast<int64_t>(b) * seq + t) * (heads + 2 * kv);
  const int q_idx = interleaved ? h * 3 : h;
  const int k_idx = interleaved ? q_idx + 1 : heads + h / (heads / kv);
  const int v_idx = interleaved ? q_idx + 2 : k_idx + kv;
  const half* row_base = src + src_row * D;

  const int64_t dst_off =
      ((static_cast<int64_t>(b) * heads + h) * seq + t) * D;
  const int d0 = lane * kVec;

  // Coalesced V copy (256B/warp for D=128, 128B/warp for D=64).
  if constexpr (D == 128) {
    reinterpret_cast<uint2*>(dst_v + dst_off)[lane] =
        __ldg(reinterpret_cast<const uint2*>(row_base + v_idx * D) + lane);
  } else {
    reinterpret_cast<uint32_t*>(dst_v + dst_off)[lane] =
        __ldg(reinterpret_cast<const uint32_t*>(row_base + v_idx * D) + lane);
  }

  const float* rope_t = (pairs > 0) ? (rope + static_cast<int64_t>(t) * pairs * 2)
                                    : nullptr;

#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const half* x_ptr = row_base + (p ? k_idx : q_idx) * D;
    const half* w_ptr = p ? kw : qw;
    half* out_ptr = (p ? dst_k : dst_q) + dst_off;

    float xv[kVec];
    float wv[kVec];
    if constexpr (D == 128) {
      const uint2 raw =
          __ldg(reinterpret_cast<const uint2*>(x_ptr) + lane);
      const float2 f0 = __half22float2(u32_to_h2(raw.x));
      const float2 f1 = __half22float2(u32_to_h2(raw.y));
      xv[0] = f0.x;
      xv[1] = f0.y;
      xv[2] = f1.x;
      xv[3] = f1.y;
      if (w_ptr != nullptr) {
        const uint2 wr = __ldg(reinterpret_cast<const uint2*>(w_ptr) + lane);
        const float2 wf0 = __half22float2(u32_to_h2(wr.x));
        const float2 wf1 = __half22float2(u32_to_h2(wr.y));
        wv[0] = wf0.x;
        wv[1] = wf0.y;
        wv[2] = wf1.x;
        wv[3] = wf1.y;
      } else {
        wv[0] = wv[1] = wv[2] = wv[3] = 1.0f;
      }
    } else {
      const uint32_t raw =
          __ldg(reinterpret_cast<const uint32_t*>(x_ptr) + lane);
      const float2 f0 = __half22float2(u32_to_h2(raw));
      xv[0] = f0.x;
      xv[1] = f0.y;
      if (w_ptr != nullptr) {
        const uint32_t wr =
            __ldg(reinterpret_cast<const uint32_t*>(w_ptr) + lane);
        const float2 wf0 = __half22float2(u32_to_h2(wr));
        wv[0] = wf0.x;
        wv[1] = wf0.y;
      } else {
        wv[0] = wv[1] = 1.0f;
      }
    }

    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kVec; ++j) ss = fmaf(xv[j], xv[j], ss);
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
      ss += __shfl_xor_sync(0xffffffffu, ss, step);
    }
    const float inv = rsqrtf(ss / static_cast<float>(D) + eps);

    float scaled[kVec];
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      scaled[j] = xv[j] * wv[j];
      if (pairs > 0) s_buf[warp][d0 + j] = scaled[j];
    }
    if (pairs > 0) {
      __syncwarp();
      const int two_pairs = pairs * 2;
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const int d = d0 + j;
        if (d < two_pairs) {
          const bool lo = (d < pairs);
          const int other = lo ? (d + pairs) : (d - pairs);
          const int pair_idx = lo ? d : (d - pairs);
          const float2 ang =
              __ldg(reinterpret_cast<const float2*>(rope_t + 2 * pair_idx));
          const float bval = s_buf[warp][other];
          scaled[j] =
              fmaf(scaled[j], ang.x, (lo ? -bval : bval) * ang.y);
        }
      }
    }

    if constexpr (D == 128) {
      const half2 o0 = __floats2half2_rn(scaled[0] * inv, scaled[1] * inv);
      const half2 o1 = __floats2half2_rn(scaled[2] * inv, scaled[3] * inv);
      reinterpret_cast<uint2*>(out_ptr)[lane] =
          make_uint2(h2_to_u32(o0), h2_to_u32(o1));
    } else {
      const half2 o0 = __floats2half2_rn(scaled[0] * inv, scaled[1] * inv);
      reinterpret_cast<uint32_t*>(out_ptr)[lane] = h2_to_u32(o0);
    }
  }
}

// Legacy fallback prepare + softmax (only used if qkv/output are not 16B aligned).
template <int D>
__global__ void prepare(const half* src, const half* qw, const half* kw,
                        const float* rope, half* dst, int seq, int physical,
                        int heads, int kv, int pairs, float eps, int count,
                        bool interleaved, int gap) {
  int id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (id >= count) return;
  const int lane = threadIdx.x & 31;
  const int t = id % physical, h = id / physical % heads,
            b = id / (physical * heads);
  const int split = seq % 32;
  const int vid =
      t >= seq && gap ? id - seq + split : id + (t >= split ? gap : 0);
  if (t >= seq) {
#pragma unroll
    for (int p = 0; p < 3; ++p) {
#pragma unroll
      for (int i = 0; i < D; i += 32)
        dst[(p * count + (p == 2 ? vid : id)) * D + i + lane] =
            __float2half_rn(0.f);
    }
    return;
  }
  const int row = (b * seq + t) * (heads + 2 * kv);
  const int q = interleaved ? h * 3 : h;
  const int k = interleaved ? q + 1 : heads + h / (heads / kv);
  const int v = interleaved ? q + 2 : k + kv;
  src += row * D;
#pragma unroll
  for (int i = 0; i < D; i += 32)
    dst[(2 * count + vid) * D + i + lane] = src[v * D + i + lane];
  dst += id * D;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const half* x = src + (p ? k : q) * D;
    const half* w = p ? kw : qw;
    float ss = 0;
#pragma unroll
    for (int i = 0; i < D; i += 32) {
      float a = __half2float(x[lane + i]);
      ss += a * a;
    }
#pragma unroll
    for (int step = 16; step; step >>= 1)
      ss += __shfl_xor_sync(0xffffffff, ss, step);
    float inv = rsqrtf(ss / D + eps);
#pragma unroll
    for (int i = 0; i < D; i += 32) {
      int d = lane + i;
      float a = __half2float(x[d]) * (w ? __half2float(w[d]) : 1.f);
      if (d < pairs * 2) {
        const int other = d < pairs ? d + pairs : d - pairs;
        float bval =
            __half2float(x[other]) * (w ? __half2float(w[other]) : 1.f);
        const float* angle =
            rope + 2 * (t * pairs + (d < pairs ? d : d - pairs));
        a = a * angle[0] + (d < pairs ? -bval : bval) * angle[1];
      }
      dst[p * count * D + d] = __float2half_rn(a * inv);
    }
  }
}

template <int Items>
__global__ void softmax(half* scores, int seq, bool causal, int gap) {
  __shared__ float sums[8];
  half* row = scores + size_t(blockIdx.x) * ((seq + 7) & ~7);
  const int end = causal ? blockIdx.x % seq + 1 : seq;
  if (seq <= Items * 256) {
    float r[Items];
    float peak = -INFINITY;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      const int i = threadIdx.x + j * 256;
      r[j] = i < end ? __half2float(row[i]) : -INFINITY;
      peak = fmaxf(peak, r[j]);
    }
    peak = block_reduce_max<8>(peak, sums);
    float total = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      r[j] = __expf(r[j] - peak);
      total += r[j];
    }
    float scale = 1.f / block_reduce_sum<8>(total, sums);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      const int i = threadIdx.x + j * 256;
      if (i < seq)
        row[i + (i >= seq % 32 ? gap : 0)] = __float2half_rn(r[j] * scale);
    }
    if (threadIdx.x < gap) row[seq % 32 + threadIdx.x] = __float2half_rn(0.f);
    return;
  }
  float best = -INFINITY;
  for (int i = threadIdx.x; i < end; i += 256)
    best = fmaxf(best, __half2float(row[i]));
  best = block_reduce_max<8>(best, sums);
  float z = 0;
  for (int i = threadIdx.x; i < end; i += 256)
    z += __expf(__half2float(row[i]) - best);
  float inv = 1.f / block_reduce_sum<8>(z, sums);
  for (int i = threadIdx.x; i < seq; i += 256)
    row[i] = __float2half_rn(i < end ? __expf(__half2float(row[i]) - best) * inv
                                     : 0.f);
}
}  // namespace

extern "C" OnecatStatus onecat_convrot_i8_unpack(const void* codes,
                                                 const float* scales,
                                                 void* output, int32_t rows,
                                                 int32_t width,
                                                 OnecatStream stream) {
  if (!codes || !scales || !output || rows <= 0 || width <= 0 || width % 256 ||
      rows > INT_MAX / width)
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  if (rows * width % 2048 == 0 && ((reinterpret_cast<uintptr_t>(codes) |
                                    reinterpret_cast<uintptr_t>(output)) &
                                   15) == 0) {
    unpack_aligned<<<rows * width / 2048, 128, 0, unwrap_stream(stream)>>>(
        static_cast<const int8_t*>(codes), scales, static_cast<half*>(output),
        width);
  } else {
    unpack<<<rows * width / 256, 256, 0, unwrap_stream(stream)>>>(
        static_cast<const int8_t*>(codes), scales, static_cast<half*>(output),
        width);
  }
  return check_kernel_launch("convrot_i8_unpack");
}

extern "C" OnecatStatus onecat_vision_segment_rms(
    const void* x, const void* gamma, const void* modulation, void* y,
    int32_t rows, int32_t width, int32_t prefix, float eps,
    OnecatStream stream) {
  if (!x || !gamma || !y || rows <= 0 || width <= 0 || rows > INT_MAX / width ||
      prefix < 0 || prefix > rows || !(eps > 0))
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto cu = unwrap_stream(stream);
  const bool vec8 = ((width & 7) == 0) && is_aligned16(x) &&
                    is_aligned16(gamma) && is_aligned16(y) &&
                    (modulation == nullptr || is_aligned16(modulation));
  if (vec8) {
    segment_rms_vec8<<<rows, 384, 0, cu>>>(
        static_cast<const half*>(x), static_cast<const half*>(gamma),
        static_cast<const half*>(modulation), nullptr, static_cast<half*>(y),
        width, prefix, 6, eps);
    return check_kernel_launch("vision_segment_rms_vec8");
  }
  segment_rms_scalar<<<rows, 256, 0, cu>>>(
      static_cast<const half*>(x), static_cast<const half*>(gamma),
      static_cast<const half*>(modulation), nullptr, static_cast<half*>(y),
      width, prefix, 6, eps);
  return check_kernel_launch("vision_segment_rms_scalar");
}

extern "C" OnecatStatus onecat_vision_indexed_segment_rms(
    const void* x, const void* gamma, const void* modulation,
    const int32_t* row_slots, void* y, int32_t rows, int32_t width,
    int32_t slot_stride_vecs, float eps, OnecatStream stream) {
  if (!x || !gamma || !y || rows <= 0 || width <= 0 || rows > INT_MAX / width ||
      slot_stride_vecs < 0 || !(eps > 0))
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto cu = unwrap_stream(stream);
  const bool vec8 = ((width & 7) == 0) && is_aligned16(x) &&
                    is_aligned16(gamma) && is_aligned16(y) &&
                    (modulation == nullptr || is_aligned16(modulation));
  if (vec8) {
    segment_rms_vec8<<<rows, 384, 0, cu>>>(
        static_cast<const half*>(x), static_cast<const half*>(gamma),
        static_cast<const half*>(modulation), row_slots, static_cast<half*>(y),
        width, 0, slot_stride_vecs, eps);
    return check_kernel_launch("vision_indexed_segment_rms_vec8");
  }
  segment_rms_scalar<<<rows, 256, 0, cu>>>(
      static_cast<const half*>(x), static_cast<const half*>(gamma),
      static_cast<const half*>(modulation), row_slots, static_cast<half*>(y),
      width, 0, slot_stride_vecs, eps);
  return check_kernel_launch("vision_indexed_segment_rms_scalar");
}

extern "C" OnecatStatus onecat_vision_segment_add(void* x, const void* update,
                                                  const void* gate,
                                                  int32_t rows, int32_t width,
                                                  int32_t prefix,
                                                  OnecatStream stream) {
  if (!x || !update || rows <= 0 || width <= 0 ||
      rows > (INT_MAX - 255) / width || prefix < 0 || prefix > rows)
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto cu = unwrap_stream(stream);
  const bool vec8 = ((width & 7) == 0) && is_aligned16(x) &&
                    is_aligned16(update) &&
                    (gate == nullptr || is_aligned16(gate));
  if (vec8) {
    segment_add_vec8<<<rows, 256, 0, cu>>>(
        static_cast<half*>(x), static_cast<const half*>(update),
        static_cast<const half*>(gate), width, prefix);
    return check_kernel_launch("vision_segment_add_vec8");
  }
  segment_add_scalar<<<(rows * width + 255) / 256, 256, 0, cu>>>(
      static_cast<half*>(x), static_cast<const half*>(update),
      static_cast<const half*>(gate), rows * width, width, prefix);
  return check_kernel_launch("vision_segment_add_scalar");
}

static OnecatStatus dense_sdpa(bool pad, OnecatSession sess, const void* input,
                               const void* qw, const void* kw,
                               const float* rope, void* qkv, void* scores,
                               void* output, int32_t batch, int32_t seq,
                               int32_t heads, int32_t kv, int32_t dim,
                               int32_t pairs, float eps, bool interleaved,
                               bool causal, OnecatStream stream) {
  if (!sess || !input || !qkv || !output || (dim != 128 && dim != 64) ||
      batch <= 0 || seq <= 0 || heads <= 0 || kv <= 0 || heads % kv ||
      pairs < 0 || pairs > dim / 2 || (pairs && !rope) || !(eps > 0) ||
      (interleaved && heads != kv) || batch > INT_MAX / 3 / dim / seq / heads)
    return ONECAT_ERR_INVALID_ARG;
  const bool flash_aligned = is_aligned16(input) && is_aligned16(qkv) &&
                             is_aligned16(output) &&
                             (qw == nullptr || is_aligned16(qw)) &&
                             (kw == nullptr || is_aligned16(kw)) &&
                             (rope == nullptr ||
                              (reinterpret_cast<uintptr_t>(rope) & 7u) == 0u);
  if (!flash_aligned && !scores) return ONECAT_ERR_INVALID_ARG;

  const int32_t cur_dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice guard(cur_dev);
  ONECAT_CUDA_CHECK(guard.err);
  auto cu = unwrap_stream(stream);

  // Fast path: SM70 HMMA884 FlashAttention-2 (zero scores HBM traffic, FP32
  // online softmax, coalesced QKV prepare).
  if (flash_aligned) {
    const int64_t bh_s_d =
        static_cast<int64_t>(batch) * heads * seq * dim;
    auto* q = static_cast<half*>(qkv);
    auto* k = q + bh_s_d;
    auto* v = k + bh_s_d;
    const dim3 prep_grid(static_cast<unsigned int>(seq),
                         static_cast<unsigned int>((heads + 7) / 8),
                         static_cast<unsigned int>(batch));
    if (dim == 128) {
      prepare_flash_vec<128><<<prep_grid, 256, 0, cu>>>(
          static_cast<const half*>(input), static_cast<const half*>(qw),
          static_cast<const half*>(kw), rope, q, k, v, seq, heads, kv, pairs,
          eps, interleaved);
    } else {
      prepare_flash_vec<64><<<prep_grid, 256, 0, cu>>>(
          static_cast<const half*>(input), static_cast<const half*>(qw),
          static_cast<const half*>(kw), rope, q, k, v, seq, heads, kv, pairs,
          eps, interleaved);
    }
    auto st = check_kernel_launch("vision_prepare_flash_vec");
    if (st != ONECAT_OK) return st;
    return onecat::vision_detail::launch_dense_flash_sdpa(
        q, k, v, static_cast<half*>(output), batch, seq, heads, dim, causal,
        cur_dev, cu);
  }

  // Unaligned fallback: 3-pass cuBLAS QK^T -> softmax -> PV.
  const int physical = pad && heads > 1 ? (seq + 7) & ~7 : seq;
  if (pad && (batch != 1 || causal || physical > INT_MAX / 3 / dim / heads))
    return ONECAT_ERR_INVALID_ARG;
  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu));
  int count = batch * heads * physical;
  auto q = static_cast<half*>(qkv);
  auto k = q + count * dim;
  auto v = k + count * dim;
  const int gap = (seq <= 18 * 256 && dim == 128) ? physical - seq : 0;
  auto launch = [&](auto d) {
    prepare<decltype(d)::value><<<(count + 7) / 8, 256, 0, cu>>>(
        static_cast<const half*>(input), static_cast<const half*>(qw),
        static_cast<const half*>(kw), rope, q, seq, physical, heads, kv, pairs,
        eps, count, interleaved, gap);
  };
  if (dim == 64)
    launch(std::integral_constant<int, 64>{});
  else
    launch(std::integral_constant<int, 128>{});
  auto st = check_kernel_launch("vision_prepare_qkv");
  if (st != ONECAT_OK) return st;
  float alpha = 1.f / sqrtf(float(dim)), zero = 0.f, one = 1.f;
  const int pitch = (seq + 7) & ~7;
  long long area = int64_t(physical) * pitch;
  ONECAT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, physical, physical, dim, &alpha, k,
      CUDA_R_16F, dim, physical * dim, q, CUDA_R_16F, dim, physical * dim,
      &zero, scores, CUDA_R_16F, pitch, area, batch * heads, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  auto normalize = [&](auto items) {
    softmax<decltype(items)::value>
        <<<count, 256, 0, cu>>>(static_cast<half*>(scores), seq, causal, gap);
  };
  if (seq <= 1024)
    normalize(std::integral_constant<int, 4>{});
  else if (seq <= 2048)
    normalize(std::integral_constant<int, 8>{});
  else if (seq <= 3072)
    normalize(std::integral_constant<int, 12>{});
  else
    normalize(std::integral_constant<int, 18>{});
  st = check_kernel_launch("vision_softmax");
  if (st != ONECAT_OK) return st;
  for (int i = 0; i < batch; ++i) {
    const int off = i * heads * physical * dim;
    ONECAT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, seq, seq + gap, &one, v + off,
        CUDA_R_16F, dim, physical * dim,
        static_cast<half*>(scores) + i * heads * area, CUDA_R_16F, pitch, area,
        &zero, static_cast<half*>(output) + off, CUDA_R_16F, dim * heads, dim,
        heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_vision_dense_sdpa(
    OnecatSession sess, const void* input, const void* qw, const void* kw,
    const float* rope, void* qkv, void* scores, void* output, int32_t batch,
    int32_t seq, int32_t heads, int32_t kv, int32_t dim, int32_t pairs,
    float eps, bool interleaved, bool causal, OnecatStream stream) {
  return dense_sdpa(false, sess, input, qw, kw, rope, qkv, scores, output,
                    batch, seq, heads, kv, dim, pairs, eps, interleaved, causal,
                    stream);
}

extern "C" OnecatStatus onecat_vision_dense_sdpa_padded(
    OnecatSession sess, const void* input, const void* qw, const void* kw,
    const float* rope, void* qkv, void* scores, void* output, int32_t batch,
    int32_t seq, int32_t heads, int32_t kv, int32_t dim, int32_t pairs,
    float eps, bool interleaved, bool causal, OnecatStream stream) {
  return dense_sdpa(true, sess, input, qw, kw, rope, qkv, scores, output, batch,
                    seq, heads, kv, dim, pairs, eps, interleaved, causal,
                    stream);
}
