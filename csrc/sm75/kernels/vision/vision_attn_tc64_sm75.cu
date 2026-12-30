// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tensor-core varlen vision self-attention for head_dim 64 (FP16), mma.sync.m16n8k8 +
// ldmatrix. It serves buffers aligned to kVisionTc64Alignment; the other head_dims, and head_dim 64 with less
// aligned buffers, run the kernel of vision_attn_tc_sm75.cu.
//
// One CTA = 4 warps = 64 query rows of one head; a warp owns 16 consecutive rows (g = lane / 4,
// t = lane % 4: rows g and g + 8). Per 32-key tile:
//   S (16 x 32) = Q K^T   A = Q fragments held in registers for the whole kernel, B = K through ldmatrix
//   O (16 x 64) += P V    A = P straight from the S accumulators (the C layout of m16n8k8 is the A layout
//                         of the next product), B = V through ldmatrix.trans
// Row statistics are over the four lanes of a row (shuffle over t); the sum l is kept per lane and
// reduced once in the epilogue. Attention is bidirectional and bounded per row to the image of that row
// (vision_common.cuh), a query tile may straddle images; its rows search only the images of the tile. The
// K/V tile of the next iteration is loaded into registers while the current one is computed (Turing has no
// asynchronous copy).
// Calls with many small images are bound by memory traffic, not by the products: K and V come through
// evict-first loads, and the output leaves through shared memory in 16-byte stores that fill whole sectors.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/vision/vision_attn_tc64_sm75.h"

#include "kernels/common/sm75_mma.cuh"
#include "kernels/vision/vision_common.cuh"

#include <cfloat>

namespace onecat::sm75 {
namespace {

using onecat::vision::find_first_image_in_range;
using onecat::vision::ImageSpan;

// [total_tokens, num_heads, kHeadDim] FP16, pointers aligned to kVisionTc64Alignment.
struct VisionTc64Args {
  const __half* q;
  const __half* k;
  const __half* v;
  const int32_t* cu_seqlens;
  __half* output;
  int32_t total_tokens;
  int32_t num_images;
  int32_t num_heads;
  float softmax_scale;
};

constexpr int kHeadDim = 64;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kBm = kWarps * 16;     // query rows per CTA
constexpr int kBn = 32;              // keys per tile
constexpr int kLd = kHeadDim + 8;    // padded tile row (halves): conflict-free ldmatrix rows
constexpr int kKSteps = kHeadDim / 8;  // k8 steps of the QK product
constexpr int kSTiles = kBn / 8;     // n8 tiles of S = k8 steps of the PV product
constexpr int kOTiles = kHeadDim / 8;  // n8 tiles of O
constexpr int kTileVecs = kBn * kHeadDim / 8 / kThreads;  // 16-byte loads per thread and matrix
constexpr int kOutVecs = kBm * kHeadDim / 8 / kThreads;   // 16-byte stores per thread
static_assert(kBm == 2 * kBn, "the output tile takes the place of the K and the V tile");

// Warp-wide max / sum over the four lanes that share g = lane >> 2 (lane bits 0..1), the lanes that
// together hold one row of a C fragment.
__device__ __forceinline__ float max_over_t(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ float sum_over_t(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// The keys [kv_tile, kv_tile + 32) of K and V into registers (rows behind kv_end: 0).
__device__ __forceinline__ void load_kv_tile(const VisionTc64Args& a,
                                             int32_t head, int32_t kv_tile,
                                             int32_t kv_end, int32_t tid,
                                             uint4 (&k_reg)[kTileVecs],
                                             uint4 (&v_reg)[kTileVecs]) {
#pragma unroll
  for (int i = 0; i < kTileVecs; ++i) {
    const int idx = tid + i * kThreads;
    const int row = idx >> 3;
    const int c8 = idx & 7;
    const int32_t pos = kv_tile + row;
    k_reg[i] = make_uint4(0u, 0u, 0u, 0u);
    v_reg[i] = make_uint4(0u, 0u, 0u, 0u);
    if (pos < kv_end) {
      const int64_t off =
          (static_cast<int64_t>(pos) * a.num_heads + head) * kHeadDim + c8 * 8;
      k_reg[i] = ld_global_cs_u4(a.k + off);
      v_reg[i] = ld_global_cs_u4(a.v + off);
    }
  }
}

// The four 8x8 matrices of one ldmatrix.x4 (.trans) load from shared memory.
template <bool Transpose>
__device__ __forceinline__ void load_fragments(uint32_t (&r)[4], const __half* ptr) {
  const uint4 x = ldmatrix_x4<Transpose>(smem_u32_addr(ptr));
  r[0] = x.x;
  r[1] = x.y;
  r[2] = x.z;
  r[3] = x.w;
}

__global__ __launch_bounds__(kThreads, 4) void vision_varlen_sdpa_tc64_sm75_kernel(
    const VisionTc64Args a) {
  // K tile, V tile; after the last tile the 64 output rows.
  __shared__ alignas(16) __half s_tile[kBm * kLd];
  __half* const s_k = s_tile;
  __half* const s_v = s_tile + kBn * kLd;

  const int32_t tile_base = static_cast<int32_t>(blockIdx.x) * kBm;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t valid_end = onecat::vision::valid_token_end(
      a.total_tokens, a.cu_seqlens, a.num_images);
  if (tile_base >= valid_end) {
    return;
  }
  const int32_t first_image = find_first_image_in_range(
      tile_base, a.cu_seqlens, 0, a.num_images - 1);
  const int32_t last_image =
      find_first_image_in_range(min(tile_base + kBm, valid_end) - 1,
                                a.cu_seqlens, first_image, a.num_images - 1);
  const ImageSpan keys{__ldg(a.cu_seqlens + first_image),
                       __ldg(a.cu_seqlens + last_image + 1)};

  // This lane's two query rows and the images they attend (rows behind the valid range: any image, they
  // are not stored).
  const int32_t row_a = tile_base + warp * 16 + g;
  const int32_t row_b = row_a + 8;
  const int32_t image_a =
      find_first_image_in_range(row_a, a.cu_seqlens, first_image, last_image);
  const int32_t image_b =
      find_first_image_in_range(row_b, a.cu_seqlens, first_image, last_image);
  const ImageSpan span_a{__ldg(a.cu_seqlens + image_a),
                         __ldg(a.cu_seqlens + image_a + 1)};
  const ImageSpan span_b{__ldg(a.cu_seqlens + image_b),
                         __ldg(a.cu_seqlens + image_b + 1)};

  // A fragments of Q (rows g and g + 8, d = 8 kk + 2 t, +1) straight from global memory; rows
  // behind the valid range are zero.
  uint32_t q_frag[kKSteps][2];
#pragma unroll
  for (int kk = 0; kk < kKSteps; ++kk) {
    q_frag[kk][0] = 0u;
    q_frag[kk][1] = 0u;
    if (row_a < valid_end) {
      q_frag[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(
          a.q + (static_cast<int64_t>(row_a) * a.num_heads + head) * kHeadDim +
          kk * 8 + 2 * t));
    }
    if (row_b < valid_end) {
      q_frag[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(
          a.q + (static_cast<int64_t>(row_b) * a.num_heads + head) * kHeadDim +
          kk * 8 + 2 * t));
    }
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = a.softmax_scale * kLog2E;

  float o_acc[kOTiles][4];
#pragma unroll
  for (int j = 0; j < kOTiles; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) o_acc[j][c] = 0.0f;
  }
  float m_a = -FLT_MAX, l_a = 0.0f, m_b = -FLT_MAX, l_b = 0.0f;

  uint4 k_reg[kTileVecs];
  uint4 v_reg[kTileVecs];
  load_kv_tile(a, head, keys.begin, keys.end, tid, k_reg, v_reg);

  for (int32_t kv_tile = keys.begin; kv_tile < keys.end; kv_tile += kBn) {
#pragma unroll
    for (int i = 0; i < kTileVecs; ++i) {
      const int idx = tid + i * kThreads;
      const int row = idx >> 3;
      const int c8 = idx & 7;
      *reinterpret_cast<uint4*>(s_k + row * kLd + c8 * 8) = k_reg[i];
      *reinterpret_cast<uint4*>(s_v + row * kLd + c8 * 8) = v_reg[i];
    }
    __syncthreads();
    if (kv_tile + kBn < keys.end) {
      load_kv_tile(a, head, kv_tile + kBn, keys.end, tid, k_reg, v_reg);
    }

    // S = Q K^T: lane i addresses key row i, so matrix m of the x4 load is the B fragment of the
    // 8-key tile m.
    float s[kSTiles][4];
#pragma unroll
    for (int m = 0; m < kSTiles; ++m) {
#pragma unroll
      for (int c = 0; c < 4; ++c) s[m][c] = 0.0f;
    }
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
      uint32_t r[4];
      load_fragments<false>(r, s_k + lane * kLd + kk * 8);
#pragma unroll
      for (int m = 0; m < kSTiles; ++m) {
        mma_m16n8k8_f16_f32(s[m][0], s[m][1], s[m][2], s[m][3], q_frag[kk][0],
                            q_frag[kk][1], r[m]);
      }
    }

    // Masked scores (log2 domain) and the row maxima of this tile: s[m][c] is row a for c < 2, row b
    // for c >= 2, key kv_tile + 8 m + 2 t + (c & 1).
    float tile_max_a = -FLT_MAX;
    float tile_max_b = -FLT_MAX;
#pragma unroll
    for (int m = 0; m < kSTiles; ++m) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const bool upper = (c >> 1) != 0;
        const ImageSpan& span = upper ? span_b : span_a;
        const int32_t key = kv_tile + m * 8 + 2 * t + (c & 1);
        const bool visible = (key >= span.begin) && (key < span.end);
        s[m][c] = visible ? (s[m][c] * scale_log2) : -FLT_MAX;
        if (upper) {
          tile_max_b = fmaxf(tile_max_b, s[m][c]);
        } else {
          tile_max_a = fmaxf(tile_max_a, s[m][c]);
        }
      }
    }
    tile_max_a = max_over_t(tile_max_a);
    tile_max_b = max_over_t(tile_max_b);
    // A row without a visible key in this tile keeps its statistics (alpha = 1, P = 0).
    const float m_new_a = (tile_max_a > -1e30f) ? fmaxf(m_a, tile_max_a) : m_a;
    const float m_new_b = (tile_max_b > -1e30f) ? fmaxf(m_b, tile_max_b) : m_b;
    const float alpha_a = fast_exp2_f32(m_a - m_new_a);
    const float alpha_b = fast_exp2_f32(m_b - m_new_b);
    m_a = m_new_a;
    m_b = m_new_b;

    // P (FP16 A fragments of the PV product) and the per-lane partial row sums.
    uint32_t p_frag[kSTiles][2];
    float sum_a = 0.0f;
    float sum_b = 0.0f;
#pragma unroll
    for (int m = 0; m < kSTiles; ++m) {
      float p[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float m_row = (c >> 1) ? m_b : m_a;
        p[c] = (s[m][c] > -1e30f) ? fast_exp2_f32(s[m][c] - m_row) : 0.0f;
      }
      sum_a += p[0] + p[1];
      sum_b += p[2] + p[3];
      p_frag[m][0] = pack_half2(p[0], p[1]);
      p_frag[m][1] = pack_half2(p[2], p[3]);
    }
    l_a = l_a * alpha_a + sum_a;
    l_b = l_b * alpha_b + sum_b;
#pragma unroll
    for (int j = 0; j < kOTiles; ++j) {
      o_acc[j][0] *= alpha_a;
      o_acc[j][1] *= alpha_a;
      o_acc[j][2] *= alpha_b;
      o_acc[j][3] *= alpha_b;
    }

    // O += P V: matrix q of the x4.trans load is the B fragment of the 8-dimension tile 4 jp + q for
    // the 8 keys of k step kk (lane i addresses key row 8 kk + (i & 7), dimension block i >> 3).
#pragma unroll
    for (int kk = 0; kk < kSTiles; ++kk) {
#pragma unroll
      for (int jp = 0; jp < kOTiles / 4; ++jp) {
        uint32_t r[4];
        load_fragments<true>(r, s_v + (kk * 8 + (lane & 7)) * kLd +
                                   (jp * 4 + (lane >> 3)) * 8);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float(&c)[4] = o_acc[jp * 4 + q];
          mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], p_frag[kk][0],
                              p_frag[kk][1], r[q]);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize the two rows of this lane into shared memory, then store whole 16-byte vectors.
  const float inv_a = 1.0f / sum_over_t(l_a);
  const float inv_b = 1.0f / sum_over_t(l_b);
#pragma unroll
  for (int j = 0; j < kOTiles; ++j) {
    __half* const o_a = s_tile + (warp * 16 + g) * kLd + j * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(o_a) =
        pack_half2(o_acc[j][0] * inv_a, o_acc[j][1] * inv_a);
    *reinterpret_cast<uint32_t*>(o_a + 8 * kLd) =
        pack_half2(o_acc[j][2] * inv_b, o_acc[j][3] * inv_b);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kOutVecs; ++i) {
    const int idx = tid + i * kThreads;
    const int row = idx >> 3;
    const int c8 = idx & 7;
    const int32_t pos = tile_base + row;
    if (pos < valid_end) {
      *reinterpret_cast<uint4*>(
          a.output + (static_cast<int64_t>(pos) * a.num_heads + head) * kHeadDim +
          c8 * 8) = *reinterpret_cast<const uint4*>(s_tile + row * kLd + c8 * 8);
    }
  }
}

}  // namespace

OnecatStatus launch_vision_varlen_sdpa_tc64(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t total_tokens,
    int32_t num_images, int32_t num_heads, float softmax_scale,
    cudaStream_t stream) {
  const VisionTc64Args args{q,          k,         v,
                            cu_seqlens, output,    total_tokens,
                            num_images, num_heads, softmax_scale};
  const dim3 grid(static_cast<unsigned>(ceil_div(total_tokens, kBm)),
                  static_cast<unsigned>(num_heads), 1u);
  vision_varlen_sdpa_tc64_sm75_kernel<<<grid, kThreads, 0, stream>>>(args);
  return check_kernel_launch("vision_varlen_sdpa_tc64_sm75");
}

}  // namespace onecat::sm75
