// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Vision: Volta SM70 HMMA884 FlashAttention-2 for the
// variable-length multi-image ViT self-attention (head_dim a multiple of 8 in
// [64, 128]: 72 Qwen, 96 Muse Glimmer, 128 Pixtral).
// QK and PV on the tensor cores with FP32 accumulation, FP32 online softmax.
// A warp owns 16 query rows over every key, so each K and V fragment feeds two
// MMAs and P needs no barrier across the block.

#include "../common/sm70_common.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace onecat::vision_detail {

namespace {

constexpr int32_t kBM = 128;       // query rows a block
constexpr int32_t kBN = 96;        // key/value rows a step
constexpr int32_t kThreads = 256;  // 8 warps, two groups of 8 query rows each
constexpr int32_t kGroup = 64;     // rows between the two groups of a warp
constexpr int32_t kW = 128;        // columns of a K or V row
constexpr int32_t kPW = 40;        // columns of a P row: 32 and a bank shift
constexpr int32_t kLoads = kBN / (kThreads / 16);  // K rows a thread stages

// Columns of a Q row: an odd number of 16-byte steps modulo the 128 bytes of a
// shared-memory cycle, so the eight rows a warp reads at once never collide.
template <int32_t kD>
constexpr int32_t kQW = kD + ((kD / 8) % 2 == 0 ? 8 : 0);

// K and V are adjacent on purpose: together they hold the block's output rows
// in the epilogue, so Q survives when a block spans several images.
template <int32_t kD>
struct VarlenSmem {
  alignas(16) __half Q[kBM][kQW<kD>];
  alignas(16) __half K[kBN][kW];
  alignas(16) __half V[kBN][kW];
  alignas(16) __half P[kBM][kPW];
};
static_assert(offsetof(VarlenSmem<128>, V) - offsetof(VarlenSmem<128>, K) ==
                  sizeof(__half) * kBN * kW,
              "K and V must be adjacent");
static_assert(sizeof(VarlenSmem<128>) <= 98304u, "SM70 allows 96 KiB");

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
    __half* __restrict__ output, int32_t first_row, int32_t num_rows,
    int32_t num_images, int32_t num_heads, float scale_log2) {
  static_assert(kD % 8 == 0 && kD >= 64 && kD <= kW, "unsupported head_dim");
  constexpr int32_t kCols8 = kD / 8;          // 16-byte columns of a row
  constexpr int32_t kC4 = kD / 4;             // HMMA steps along head_dim
  constexpr int32_t kTiles = (kD + 31) / 32;  // 32-column output tiles
  constexpr int32_t kNB = kBN / 32;           // 32-key tiles of a step

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<VarlenSmem<kD>*>(smem_raw);
  __half(*out_sm)[kW] = &sm.K[0];  // K and V once a segment is finished

  // `q` and `output` start at `first_row`; `base` and the image bounds count
  // the rows of the whole batch.
  const int32_t q_base = static_cast<int32_t>(blockIdx.x) * kBM;
  if (q_base >= num_rows) return;
  const int32_t base = first_row + q_base;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tile_end = base + min(kBM, num_rows - q_base);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r0 = tid >> 4;  // each warp stages rows 2w, 2w+1, +16, ...
  const int32_t c8 = tid & 15;
  const bool loads = c8 < kCols8;
  const int64_t row_stride = static_cast<int64_t>(num_heads) * kD;
  const int64_t col_off = static_cast<int64_t>(head) * kD + c8 * 8;

  const auto load = [&](const __half* p, int32_t row, int32_t end) -> uint4 {
    return (loads && row < end)
               ? __ldg(reinterpret_cast<const uint4*>(p + row * row_stride +
                                                      col_off))
               : make_uint4(0u, 0u, 0u, 0u);
  };
  const auto stage = [&](__half(*dst)[kW], int32_t r, uint4 x) {
    if (!loads) return;
    const int32_t m = swz(r, 0);  // the 8-byte columns (2 * c8, 2 * c8 + 1) ^ m
    *reinterpret_cast<uint4*>(&dst[r][(c8 ^ (m >> 1)) * 8]) =
        (m & 1) ? make_uint4(x.z, x.w, x.x, x.y) : x;
  };

#pragma unroll 1
  for (int32_t r = r0; r < kBM; r += kThreads / 16) {
    const uint4 x = load(q, q_base + r, num_rows);
    if (loads) *reinterpret_cast<uint4*>(&sm.Q[r][c8 * 8]) = x;
  }

  // Lane geometry of HMMA884: rows of A, rows (QK) and columns (PV) of B, and
  // the four values each lane holds of an 8x8 result.
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row = warp * 8 + in_quad;
  const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t v_sub = lane & 3;
  const int32_t pv_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  const int32_t km = swz(k_row, 0);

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

    uint4 k_next[kLoads], v_next[kLoads];
    const auto fetch = [&](int32_t kv) {
#pragma unroll
      for (int32_t j = 0; j < kLoads; ++j) {
        k_next[j] = load(k, kv + r0 + j * (kThreads / 16), img_end);
        v_next[j] = load(v, kv + r0 + j * (kThreads / 16), img_end);
      }
    };
    fetch(img_start);

    Tile o[2][kTiles];
#pragma unroll
    for (int32_t t = 0; t < kTiles; ++t) {
      o[0][t].zero();
      o[1][t].zero();
    }
    // Even and odd row of both groups: running maximum, sum of exponentials.
    float m_run[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int32_t kv = img_start; kv < img_end; kv += kBN) {
      __syncthreads();  // every warp is done with the last K and V
#pragma unroll
      for (int32_t j = 0; j < kLoads; ++j) {
        stage(sm.K, r0 + j * (kThreads / 16), k_next[j]);
        stage(sm.V, r0 + j * (kThreads / 16), v_next[j]);
      }
      __syncthreads();
      if (kv + kBN < img_end) fetch(kv + kBN);  // while QK and PV run

      Tile s[2][kNB];
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
        s[0][b].zero();
        s[1][b].zero();
      }
#pragma unroll
      for (int32_t c = 0; c < kC4; ++c) {
        const uint2 qa0 = *reinterpret_cast<const uint2*>(&sm.Q[q_row][c * 4]);
        const uint2 qa1 =
            *reinterpret_cast<const uint2*>(&sm.Q[q_row + kGroup][c * 4]);
#pragma unroll
        for (int32_t b = 0; b < kNB; ++b) {
          const uint2 kb = *reinterpret_cast<const uint2*>(
              &sm.K[b * 32 + k_row][(c ^ km) * 4]);
          s[0][b].template mma<false>(qa0, kb);
          s[1][b].template mma<false>(qa1, kb);
        }
      }

      const int32_t valid = img_end - kv;  // rows of this step that exist
      const auto step = [&](auto whole) {
        constexpr bool kAll = decltype(whole)::value;
        const auto on = [&](int32_t b, int32_t j) {
          return kAll || b * 32 + c0 + (j < 2 ? j : j + 2) < valid;
        };
        float alpha[4];
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          float top = -FLT_MAX;
#pragma unroll
          for (int32_t b = 0; b < kNB; ++b) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              const float x =
                  s[i >> 1][b].v[(i & 1) * 2 + (j & 1) + (j >> 1) * 4];
              if (on(b, j)) top = fmaxf(top, x);
            }
          }
          const float m_new = fmaxf(m_run[i], row_max(top) * scale_log2);
          alpha[i] = vexp2(m_run[i] - m_new);
          m_run[i] = m_new;
          l_run[i] *= alpha[i];
        }
#pragma unroll
        for (int32_t t = 0; t < kTiles; ++t) {
          o[0][t].scale_rows(alpha[0], alpha[1]);
          o[1][t].scale_rows(alpha[2], alpha[3]);
        }
        // P goes through 32 columns that only this warp reads.
#pragma unroll
        for (int32_t b = 0; b < kNB; ++b) {
#pragma unroll
          for (int32_t i = 0; i < 4; ++i) {
            float x[4];
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              const float y =
                  s[i >> 1][b].v[(i & 1) * 2 + (j & 1) + (j >> 1) * 4];
              x[j] = on(b, j) ? vexp2(fmaf(y, scale_log2, -m_run[i])) : 0.0f;
            }
            l_run[i] += (x[0] + x[1]) + (x[2] + x[3]);
            __half* p = sm.P[r_e + (i >> 1) * kGroup + (i & 1) * 2] + c0;
            *reinterpret_cast<half2*>(p) = __floats2half2_rn(x[0], x[1]);
            *reinterpret_cast<half2*>(p + 4) = __floats2half2_rn(x[2], x[3]);
          }
          __syncwarp();
#pragma unroll
          for (int32_t c = 0; c < 32; c += 4) {
            const uint2 pa0 =
                *reinterpret_cast<const uint2*>(&sm.P[q_row][c]);
            const uint2 pa1 =
                *reinterpret_cast<const uint2*>(&sm.P[q_row + kGroup][c]);
            const int32_t vm = swz(c + v_sub, 0);
#pragma unroll
            for (int32_t t = 0; t < kTiles; ++t) {
              const uint2 vb = *reinterpret_cast<const uint2*>(
                  &sm.V[b * 32 + c + v_sub][((t * 8 + pv_c4) ^ vm) * 4]);
              o[0][t].template mma<true>(pa0, vb);
              o[1][t].template mma<true>(pa1, vb);
            }
          }
          __syncwarp();
        }
      };
      if (valid >= kBN) {
        step(std::true_type{});
      } else {
        step(std::false_type{});
      }
    }

    float inv[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const float sum = row_sum(l_run[i]);
      inv[i] = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();  // K and V become the output rows
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      __half* dst = out_sm[r_e + (i >> 1) * kGroup + (i & 1) * 2] + c0;
#pragma unroll
      for (int32_t t = 0; t < kTiles; ++t) {
        const float* x = o[i >> 1][t].v + (i & 1) * 2;
        *reinterpret_cast<half2*>(dst + t * 32) =
            __floats2half2_rn(x[0] * inv[i], x[1] * inv[i]);
        *reinterpret_cast<half2*>(dst + t * 32 + 4) =
            __floats2half2_rn(x[4] * inv[i], x[5] * inv[i]);
      }
    }
    __syncwarp();
    if (loads) {
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {  // a warp writes its own 16 rows
        const int32_t r = (lane >> 4) + j * 2;
        const int32_t at = warp * 8 + (r & 7) + (r >> 3) * kGroup;
        const int32_t row = base + at;
        if (row >= img_start && row < min(img_end, tile_end)) {
          *reinterpret_cast<uint4*>(output + (q_base + at) * row_stride +
                                    col_off) =
              *reinterpret_cast<const uint4*>(&out_sm[at][c8 * 8]);
        }
      }
    }
    if (img_end >= tile_end) break;
  }
}

template <int32_t kD>
OnecatStatus launch(const __half* q, const __half* k, const __half* v,
                    const int32_t* cu_seqlens, __half* output,
                    int32_t first_row, int32_t num_rows, int32_t num_images,
                    int32_t num_heads, float softmax_scale, int32_t cur_dev,
                    cudaStream_t cu) {
  static std::atomic<uint32_t> prepared{0u};
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((prepared.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    (void)cudaFuncSetAttribute(varlen_flash_sdpa_kernel<kD>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(sizeof(VarlenSmem<kD>)));
    (void)cudaFuncSetAttribute(varlen_flash_sdpa_kernel<kD>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
    prepared.fetch_or(dev_bit, std::memory_order_relaxed);
  }
  constexpr float kLog2E = 1.44269504088896340736f;
  const dim3 grid(static_cast<unsigned int>((num_rows + kBM - 1) / kBM),
                  static_cast<unsigned int>(num_heads), 1u);
  varlen_flash_sdpa_kernel<kD><<<grid, kThreads, sizeof(VarlenSmem<kD>), cu>>>(
      q, k, v, cu_seqlens, output, first_row, num_rows, num_images, num_heads,
      softmax_scale * kLog2E);
  return onecat::sm70::check_kernel_launch("varlen_flash_sdpa_kernel");
}

}  // namespace

// ONECAT_ERR_UNSUPPORTED (nothing launched) for a head_dim without a kernel.
OnecatStatus launch_varlen_flash_sdpa_rows(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t first_row,
    int32_t num_rows, int32_t num_images, int32_t num_heads, int32_t head_dim,
    float softmax_scale, int32_t cur_dev, cudaStream_t cu) {
  switch (head_dim) {
#define ONECAT_VARLEN_CASE(D)                                                \
  case D:                                                                    \
    return launch<D>(q, k, v, cu_seqlens, output, first_row, num_rows,       \
                     num_images, num_heads, softmax_scale, cur_dev, cu)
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

OnecatStatus launch_varlen_flash_sdpa(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t total_tokens,
    int32_t num_images, int32_t num_heads, int32_t head_dim,
    float softmax_scale, int32_t cur_dev, cudaStream_t cu) {
  return launch_varlen_flash_sdpa_rows(q, k, v, cu_seqlens, output, 0,
                                       total_tokens, num_images, num_heads,
                                       head_dim, softmax_scale, cur_dev, cu);
}

}  // namespace onecat::vision_detail
