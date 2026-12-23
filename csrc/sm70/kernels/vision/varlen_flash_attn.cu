// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Vision: Volta SM70 HMMA884 FlashAttention-2 for the
// variable-length multi-image ViT self-attention (head_dim a multiple of 8 in
// [64, 128]: 72 Qwen, 96 Muse Glimmer, 128 Pixtral).
// QK and PV on the tensor cores with FP32 accumulation, FP32 online softmax.

#include "../common/sm70_common.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace onecat::vision_detail {

namespace {

constexpr int32_t kBM = 128;       // query rows a block
constexpr int32_t kBN = 64;        // key/value rows a step
constexpr int32_t kThreads = 512;  // 16 warps, 8 query rows each
constexpr int32_t kW = 128;        // columns of a shared-memory row

// K and V are adjacent on purpose: together they hold the block's output rows
// in the epilogue, so Q survives when a block spans several images.
struct VarlenSmem {
  alignas(16) __half Q[kBM][kW];
  alignas(16) __half K[kBN][kW];
  alignas(16) __half V[kBN][kW];
  alignas(16) __half P[kBM][72];
};
static_assert(offsetof(VarlenSmem, V) - offsetof(VarlenSmem, K) ==
                  sizeof(__half) * kBN * kW,
              "K and V must be adjacent");

__device__ __forceinline__ float vexp2(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

// 8-byte column `c4` of `row`, permuted per row so that the 32 lanes of a warp
// spread over the shared-memory banks.
__device__ __forceinline__ int32_t swz(int32_t row, int32_t c4) {
  return c4 ^ ((row & 1) | ((row & 2) << 2) | ((row & 8) >> 2) |
               ((row & 16) >> 2));
}

// Reductions over the four lane groups that hold one query row.
__device__ __forceinline__ float row_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
}
__device__ __forceinline__ float row_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 8);
}

// One 8x32 result tile a warp: each lane holds two values of an even and two of
// an odd row, twice (columns +0,+1 and +4,+5).
struct Tile {
  float v[8];
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) v[i] = 0.0f;
  }
  template <bool kRowMajorB>
  __device__ __forceinline__ void mma(uint2 a, uint2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if constexpr (kRowMajorB) {
      asm volatile(
          "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
          "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
          : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]),
            "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
          : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
    } else {
      asm volatile(
          "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
          "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
          : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]),
            "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
          : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
    }
#endif
  }
  __device__ __forceinline__ void scale_rows(float even, float odd) {
    v[0] *= even;
    v[1] *= even;
    v[4] *= even;
    v[5] *= even;
    v[2] *= odd;
    v[3] *= odd;
    v[6] *= odd;
    v[7] *= odd;
  }
};

template <int32_t kD>
__global__ __launch_bounds__(kThreads, 1) void varlen_flash_sdpa_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ output, int32_t total_tokens, int32_t num_images,
    int32_t num_heads, float scale_log2) {
  static_assert(kD % 8 == 0 && kD >= 64 && kD <= kW, "unsupported head_dim");
  constexpr int32_t kCols8 = kD / 8;           // 16-byte columns of a row
  constexpr int32_t kC4 = kD / 4;              // HMMA steps along head_dim
  constexpr int32_t kTiles = (kD + 31) / 32;   // 32-column output tiles

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<VarlenSmem*>(smem_raw);
  __half(*out_sm)[kW] = &sm.K[0];  // K and V once a segment is finished

  const int32_t base = static_cast<int32_t>(blockIdx.x) * kBM;
  if (base >= total_tokens) return;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tile_end = min(base + kBM, total_tokens);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r0 = tid >> 4;  // each warp stages rows 2w, 2w+1 and +32
  const int32_t c8 = tid & 15;
  const bool loads = c8 < kCols8;
  const int64_t row_stride = static_cast<int64_t>(num_heads) * kD;
  const int64_t col_off = static_cast<int64_t>(head) * kD + c8 * 8;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const auto load = [&](const __half* p, int32_t row, int32_t end) -> uint4 {
    return (loads && row < end)
               ? __ldg(reinterpret_cast<const uint4*>(p + row * row_stride +
                                                      col_off))
               : z4;
  };
  const auto stage = [&](__half(*dst)[kW], int32_t r, uint4 x) {
    if (!loads) return;
    *reinterpret_cast<uint2*>(&dst[r][swz(r, c8 * 2) * 4]) =
        make_uint2(x.x, x.y);
    *reinterpret_cast<uint2*>(&dst[r][swz(r, c8 * 2 + 1) * 4]) =
        make_uint2(x.z, x.w);
  };

#pragma unroll
  for (int32_t r = r0; r < kBM; r += kThreads / 16) {
    stage(sm.Q, r, load(q, base + r, total_tokens));
  }

  // Lane geometry of HMMA884: rows of A, rows (QK) and columns (PV) of B, and
  // the four values each lane holds of an 8x8 result.
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row = warp * 8 + in_quad;
  const int32_t k_row0 = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t k_row1 = k_row0 + 32;
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t v_sub = lane & 3;
  const int32_t pv_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  const int32_t qm = swz(q_row, 0);
  const int32_t k0m = swz(k_row0, 0);
  const int32_t k1m = swz(k_row1, 0);

  int32_t lo = 0;
  int32_t hi = num_images - 1;
  while (lo < hi) {  // first image that ends behind `base`
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (__ldg(cu_seqlens + mid + 1) <= base) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  for (int32_t img = lo; img < num_images; ++img) {
    const int32_t img_start = __ldg(cu_seqlens + img);
    const int32_t img_end = __ldg(cu_seqlens + img + 1);
    if (img_start >= tile_end) break;
    if (img_end <= base || img_end <= img_start) continue;

    stage(sm.K, r0, load(k, img_start + r0, img_end));
    stage(sm.K, r0 + 32, load(k, img_start + r0 + 32, img_end));
    __syncthreads();

    Tile o[kTiles];
#pragma unroll
    for (int32_t t = 0; t < kTiles; ++t) o[t].zero();
    float m_e = -FLT_MAX, m_o = -FLT_MAX;  // running maximum of a row
    float l_e = 0.0f, l_o = 0.0f;          // running sum of exponentials

#pragma unroll 1
    for (int32_t kv = img_start; kv < img_end; kv += kBN) {
      // Fetch V while QK runs, and the next K while PV runs.
      const uint4 v0 = load(v, kv + r0, img_end);
      const uint4 v1 = load(v, kv + r0 + 32, img_end);

      Tile s0, s1;
      s0.zero();
      s1.zero();
#pragma unroll 4
      for (int32_t c = 0; c < kC4; ++c) {
        const uint2 qa =
            *reinterpret_cast<const uint2*>(&sm.Q[q_row][(c ^ qm) * 4]);
        s0.mma<false>(
            qa, *reinterpret_cast<const uint2*>(&sm.K[k_row0][(c ^ k0m) * 4]));
        s1.mma<false>(
            qa, *reinterpret_cast<const uint2*>(&sm.K[k_row1][(c ^ k1m) * 4]));
      }
      stage(sm.V, r0, v0);
      stage(sm.V, r0 + 32, v1);

      const int32_t valid = img_end - kv;  // rows of this step that exist
      const auto softmax_row = [&](int32_t row, int32_t i, float& m,
                                   float& l) -> float {
        float x[8] = {s0.v[i],     s0.v[i + 1], s0.v[i + 4], s0.v[i + 5],
                      s1.v[i],     s1.v[i + 1], s1.v[i + 4], s1.v[i + 5]};
        const int32_t col[8] = {c0,      c0 + 1,  c0 + 4,  c0 + 5,
                                c0 + 32, c0 + 33, c0 + 36, c0 + 37};
        float top = -FLT_MAX;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          x[j] = (col[j] < valid) ? x[j] * scale_log2 : -FLT_MAX;
          top = fmaxf(top, x[j]);
        }
        const float m_new = fmaxf(m, row_max(top));
        const float alpha = (l > 0.0f) ? vexp2(m - m_new) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          x[j] = vexp2(x[j] - m_new);
          sum += x[j];
        }
        l = l * alpha + row_sum(sum);
        m = m_new;
#pragma unroll
        for (int32_t j = 0; j < 8; j += 2) {
          *reinterpret_cast<half2*>(&sm.P[row][col[j]]) =
              __floats2half2_rn(x[j], x[j + 1]);
        }
        return alpha;
      };
      const float a_e = softmax_row(r_e, 0, m_e, l_e);
      const float a_o = softmax_row(r_o, 2, m_o, l_o);
#pragma unroll
      for (int32_t t = 0; t < kTiles; ++t) o[t].scale_rows(a_e, a_o);
      __syncthreads();  // V and P are ready, K is free

      const int32_t next = kv + kBN;
      const uint4 k0 = load(k, next + r0, img_end);
      const uint4 k1 = load(k, next + r0 + 32, img_end);

#pragma unroll 2
      for (int32_t c = 0; c < kBN; c += 4) {
        const uint2 pa = *reinterpret_cast<const uint2*>(&sm.P[q_row][c]);
        const int32_t vr = c + v_sub;
        const int32_t vm = swz(vr, 0);
#pragma unroll
        for (int32_t t = 0; t < kTiles; ++t) {
          o[t].template mma<true>(pa, *reinterpret_cast<const uint2*>(
                                 &sm.V[vr][((t * 8 + pv_c4) ^ vm) * 4]));
        }
      }
      if (next < img_end) {
        stage(sm.K, r0, k0);
        stage(sm.K, r0 + 32, k1);
      }
      __syncthreads();  // next K is ready, V and P are free
    }

    const float inv_e = (l_e > 0.0f) ? 1.0f / l_e : 0.0f;
    const float inv_o = (l_o > 0.0f) ? 1.0f / l_o : 0.0f;
#pragma unroll
    for (int32_t t = 0; t < kTiles; ++t) {
      const int32_t c = t * 32 + c0;
      const float* x = o[t].v;
      *reinterpret_cast<half2*>(&out_sm[r_e][c]) =
          __floats2half2_rn(x[0] * inv_e, x[1] * inv_e);
      *reinterpret_cast<half2*>(&out_sm[r_e][c + 4]) =
          __floats2half2_rn(x[4] * inv_e, x[5] * inv_e);
      *reinterpret_cast<half2*>(&out_sm[r_o][c]) =
          __floats2half2_rn(x[2] * inv_o, x[3] * inv_o);
      *reinterpret_cast<half2*>(&out_sm[r_o][c + 4]) =
          __floats2half2_rn(x[6] * inv_o, x[7] * inv_o);
    }
    __syncthreads();
    if (loads) {
#pragma unroll
      for (int32_t r = r0; r < kBM; r += kThreads / 16) {
        const int32_t row = base + r;
        if (row >= img_start && row < img_end) {
          *reinterpret_cast<uint4*>(output + row * row_stride + col_off) =
              *reinterpret_cast<const uint4*>(&out_sm[r][c8 * 8]);
        }
      }
    }
    if (img_end >= tile_end) break;
    __syncthreads();  // the next image stages its first K over the output
  }
}

template <int32_t kD>
OnecatStatus launch(const __half* q, const __half* k, const __half* v,
                    const int32_t* cu_seqlens, __half* output,
                    int32_t total_tokens, int32_t num_images, int32_t num_heads,
                    float softmax_scale, int32_t cur_dev, cudaStream_t cu) {
  static std::atomic<uint32_t> prepared{0u};
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((prepared.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    (void)cudaFuncSetAttribute(varlen_flash_sdpa_kernel<kD>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(sizeof(VarlenSmem)));
    (void)cudaFuncSetAttribute(varlen_flash_sdpa_kernel<kD>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
    prepared.fetch_or(dev_bit, std::memory_order_relaxed);
  }
  constexpr float kLog2E = 1.44269504088896340736f;
  const dim3 grid(static_cast<unsigned int>((total_tokens + kBM - 1) / kBM),
                  static_cast<unsigned int>(num_heads), 1u);
  varlen_flash_sdpa_kernel<kD><<<grid, kThreads, sizeof(VarlenSmem), cu>>>(
      q, k, v, cu_seqlens, output, total_tokens, num_images, num_heads,
      softmax_scale * kLog2E);
  return onecat::sm70::check_kernel_launch("varlen_flash_sdpa_kernel");
}

}  // namespace

// ONECAT_ERR_UNSUPPORTED (nothing launched) for a head_dim without a kernel.
OnecatStatus launch_varlen_flash_sdpa(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t total_tokens,
    int32_t num_images, int32_t num_heads, int32_t head_dim,
    float softmax_scale, int32_t cur_dev, cudaStream_t cu) {
  switch (head_dim) {
#define ONECAT_VARLEN_CASE(D)                                                \
  case D:                                                                    \
    return launch<D>(q, k, v, cu_seqlens, output, total_tokens, num_images,  \
                     num_heads, softmax_scale, cur_dev, cu)
    ONECAT_VARLEN_CASE(64);
    ONECAT_VARLEN_CASE(72);
    ONECAT_VARLEN_CASE(80);
    ONECAT_VARLEN_CASE(96);
    ONECAT_VARLEN_CASE(128);
#undef ONECAT_VARLEN_CASE
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::vision_detail
