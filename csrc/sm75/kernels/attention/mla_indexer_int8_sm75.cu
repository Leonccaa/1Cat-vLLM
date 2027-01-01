// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 INT8 MLA indexer scorer
// (`onecat_attn_mla_index_score_int8_dcp`, Mode A full DCP and Mode B candidate blocks).
//
// Contract (`ops_attention_mla.h`):
//   * the key cache is sharded by whole blocks: a rank holds virtual block `vb` when
//     vb % dcp_size == dcp_rank, as physical block vb / dcp_size of `page_size_comp` rows;
//   * Mode A compacts the owned logical blocks of every sequence into `out_owned_lb` /
//     `out_owned_counts` (reused under flag 0x10 of `q_is_ag_layout`) and scores column c as key
//     owned_lb[c / page] * page + c % page; `onecat_attn_mla_index_topk_local` reads the same lists;
//   * Q and weights come flat, all-gathered or packed (low bits of `q_is_ag_layout`);
//   * cells with no visible key hold -inf, `out_blk_max_fp16` holds the maximum of each 8 columns
//     and +inf for the newest 8-key block of a row. As on sm70, Mode A leaves 128-key tiles past
//     the owned keys of a sequence untouched: readers stop at `out_owned_counts`.
//
// Every tensor-core op is a mma.m16n8k8:
//   C (16 keys x 8 heads) = K (16 keys x 8 dims) * Q^T (8 dims x 8 heads)
//   A = K, B = Q^T, both fed straight from global memory in fragment layout: lane (g, t) holds
//   keys g and g + 8 and the dims of its 32-column slice, so the keys never pass through shared
//   memory and scoring the rows of a tile needs no barrier (two remain per key-tile load, for the
//   block lookup).
// A lane (g = lane >> 2, t = lane & 3) owns, per 8-head tile, the heads 2t and 2t + 1 of keys g
// and g + 8: the head sum of a key is then a register sum plus two xor shuffles over t. With 4
// heads the tile's heads 4..7 have zero Q and zero weight, so they add +0 to every sum.
//
// The reduction (k) order is free as long as K and Q agree: k-step (v, s) takes the dims
// 8 (4 v + t) + 2 s + {0, 1}, so a lane reads each key as four 8-byte INT8 groups and each
// Q row as four 16-byte vectors, both fully coalesced over the four lanes of a key.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "onecat/ops_attention_mla.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm75::check_kernel_launch;
using onecat::sm75::int8x4_to_h2x2;
using onecat::sm75::mma_m16n8k8_f16_f32;
using onecat::sm75::resolve_device;

constexpr int kD = 128;
constexpr int kKeyTile = 128;       // Mode A: keys per CTA tile (4 warps x 32 keys)
constexpr int kModeAThreads = 128;
constexpr int kModeBThreads = 256;  // Mode B: 8 warps x 16 keys = 16 candidate blocks per step
constexpr int kKSteps = kD / 8;     // k-steps of one dot product

__host__ __device__ __forceinline__ int32_t idx_dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

// Physical block of virtual block `vb` on this DCP rank, or -1 when another rank owns it (or `vb`
// is unmapped). A positive `virtual_dummy_block` maps to `phys_dummy_block`.
__device__ __forceinline__ int32_t idx_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  if ((vb & dcp_mask) == dcp_rank) return vb >> dcp_shift;
  return -1;
}

__device__ __forceinline__ __half idx_neg_inf_half() {
  return __ushort_as_half(0xFC00u);
}

// Eight INT8 codes of one key times the scale of their 64-dim group, as four FP16 pairs. The codes
// are exact in FP16, so a scale with a normal FP16 value multiplies there; other scales go through
// FP32.
__device__ __forceinline__ uint4 idx_dequant_i8x8(uint2 raw8, float scale) {
  const float magnitude = fabsf(scale);
  uint32_t h[4];
  if (magnitude >= 1e-4f && magnitude <= 511.75f) {
    int8x4_to_h2x2(raw8.x, h[0], h[1]);
    int8x4_to_h2x2(raw8.y, h[2], h[3]);
    const half2 sc = __float2half2_rn(scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half2 v = __hmul2(*reinterpret_cast<const half2*>(&h[i]), sc);
      h[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t codes = (i < 2 ? raw8.x : raw8.y) >> (16 * (i & 1));
      const half2 v = __floats2half2_rn(
          static_cast<float>(static_cast<int8_t>(codes & 0xFFu)) * scale,
          static_cast<float>(static_cast<int8_t>((codes >> 8) & 0xFFu)) * scale);
      h[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
  }
  return make_uint4(h[0], h[1], h[2], h[3]);
}

struct IndexParams {
  OnecatMlaIndexInt8Desc d;
  int32_t dcp_mask, dcp_shift, q_layout, t_tile;
};

IndexParams make_params(const OnecatMlaIndexInt8Desc& desc, int32_t t_tile) {
  const int32_t dcp_size = (desc.dcp_size > 0) ? desc.dcp_size : 1;
  IndexParams p{};
  p.d = desc;
  p.d.dcp_size = dcp_size;
  p.dcp_mask = dcp_size - 1;
  p.dcp_shift = idx_dcp_pow2_shift(dcp_size);
  p.q_layout = desc.q_is_ag_layout & 0xF;
  p.t_tile = t_tile;
  return p;
}

// ============================================================================
// Mode A step 0: owned logical blocks of every sequence, in ascending order.
// ============================================================================

__global__ __launch_bounds__(1024, 1) void mla_index_compact_blocks_sm75_kernel(
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ out_owned_lb, int32_t* __restrict__ out_owned_counts,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t scan_blocks,
    int32_t max_owned_blocks, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  __shared__ int32_t s_warp_cnt[2][32];
  __shared__ int32_t s_total;

  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t* seq_bt =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  int32_t* dst_lb = out_owned_lb + static_cast<int64_t>(seq) * max_owned_blocks;
  const bool bt_a16 = ((reinterpret_cast<uintptr_t>(seq_bt) & 15u) == 0u);

  if (tid == 0) s_total = 0;
  __syncthreads();

  for (int32_t base = 0; base < scan_blocks; base += 4096) {
    const int32_t vb0 = __ldg(seq_bt + base);
    if (vb0 < 0 || (virtual_dummy_block > 0 && vb0 == virtual_dummy_block)) break;
    const int buf = (base >> 12) & 1;
    const int32_t lb0 = base + (tid << 2);
    int32_t vbs[4] = {-1, -1, -1, -1};
    if (bt_a16 && lb0 + 3 < scan_blocks) {
      const int4 v4 = __ldg(reinterpret_cast<const int4*>(seq_bt + lb0));
      vbs[0] = v4.x; vbs[1] = v4.y; vbs[2] = v4.z; vbs[3] = v4.w;
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (lb0 + k < scan_blocks) vbs[k] = __ldg(seq_bt + lb0 + k);
      }
    }
    uint32_t mask4 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int32_t vb = vbs[k];
      if (vb >= 0 && !(virtual_dummy_block > 0 && vb == virtual_dummy_block) &&
          idx_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                               virtual_dummy_block, phys_dummy_block) >= 0) {
        mask4 |= (1u << k);
      }
    }
    const int32_t cnt4 = __popc(mask4);
    int32_t linc = cnt4;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t n = __shfl_up_sync(0xFFFFFFFFu, linc, off);
      if (lane >= off) linc += n;
    }
    const int32_t lane_off = linc - cnt4;
    if (lane == 31) s_warp_cnt[buf][warp] = linc;
    __syncthreads();

    if (warp == 0) {
      const int32_t wc = s_warp_cnt[buf][lane];
      int32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
        if (lane >= off) winc += n;
      }
      const int32_t base_out = s_total;
      s_warp_cnt[buf][lane] = base_out + (winc - wc);
      if (lane == 31) s_total = base_out + winc;
    }
    __syncthreads();

    if (mask4 != 0u) {
      int32_t pos = s_warp_cnt[buf][warp] + lane_off;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if ((mask4 & (1u << k)) != 0u) {
          if (pos < max_owned_blocks) dst_lb[pos] = lb0 + k;
          ++pos;
        }
      }
    }
  }

  if (tid == 0) out_owned_counts[seq] = min(s_total, max_owned_blocks);
}

// ============================================================================
// Shared pieces of the two scorer kernels
// ============================================================================

// Addresses of the heads in the three Q/W layouts of the descriptor: flat [row, H, 128], separate
// all-gathered Q/W [dcp, row, H/dcp, ...] and the packed Q+W one (every rank block carries Q rows
// of 130 halves-worth of storage and the weights behind them). A head h lives in rank block
// h / local_h; local_h is a power of two (H and dcp_size are).
template <int kH>
struct QwLayout {
  int32_t shift, mask;
  int64_t q_tok_stride, q_rank_stride, w_rank_stride, w_in_rank_off;
  int32_t w_tok_stride;

  __device__ explicit QwLayout(const IndexParams& p) {
    const OnecatMlaIndexInt8Desc& d = p.d;
    const bool is_ag = (p.q_layout != 0 && d.dcp_size > 1);
    const bool is_packed = (p.q_layout == 2 && d.dcp_size > 1);
    const int32_t local_h = is_ag ? (kH / d.dcp_size) : kH;
    const int64_t rows_local = static_cast<int64_t>(d.num_rows) * local_h;
    shift = __ffs(local_h) - 1;
    mask = local_h - 1;
    q_tok_stride = static_cast<int64_t>(local_h) * kD;
    w_tok_stride = local_h;
    q_rank_stride = is_packed ? rows_local * (kD + 2) : rows_local * kD;
    w_rank_stride = is_packed ? rows_local * (kD / 2 + 1) : rows_local;
    w_in_rank_off = is_packed ? rows_local * (kD / 2) : 0;
  }
  __device__ int64_t q_head(int h) const {
    return static_cast<int64_t>(h >> shift) * q_rank_stride + static_cast<int64_t>(h & mask) * kD;
  }
  __device__ int64_t w_head(int h) const {
    return static_cast<int64_t>(h >> shift) * w_rank_stride + w_in_rank_off + (h & mask);
  }
};

// Weights of the lane's heads 8 nt + 2 t and 8 nt + 2 t + 1 of one row (zero past kH).
template <int kH>
__device__ __forceinline__ void load_weights(const QwLayout<kH>& lay, const float* w_tok, int t,
                                             float (&w)[(kH + 7) / 8][2]) {
#pragma unroll
  for (int nt = 0; nt < (kH + 7) / 8; ++nt) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int h = 8 * nt + 2 * t + i;
      w[nt][i] = (h < kH) ? __ldg(w_tok + lay.w_head(h)) : 0.0f;
    }
  }
}

// The four 8-column groups (4 v + t) of one INT8 key row, dequantised, in the k-step order above:
// a[4 v + s] is the A register of k-step (v, s). Invalid rows (ridx < 0) are zero.
__device__ __forceinline__ void load_key_regs(const OnecatMlaIndexInt8Desc& d, int64_t ridx, int t,
                                              uint32_t (&a)[16]) {
  if (ridx < 0) {
#pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = 0u;
    return;
  }
  const int8_t* row = static_cast<const int8_t*>(d.k_idx_cache_i8) + ridx * kD;
  uint2 raw[4];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    raw[v] = __ldg(reinterpret_cast<const uint2*>(row + 8 * (4 * v + t)));
  }
  const float sc0 = __ldg(d.k_idx_scales_fp32 + ridx * 2);
  const float sc1 = __ldg(d.k_idx_scales_fp32 + ridx * 2 + 1);
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 h = idx_dequant_i8x8(raw[v], v < 2 ? sc0 : sc1);
    a[4 * v + 0] = h.x;
    a[4 * v + 1] = h.y;
    a[4 * v + 2] = h.z;
    a[4 * v + 3] = h.w;
  }
}

// Score of one key per lane quartet: sum over the lane's heads of w * relu(dot), then the two xor
// shuffles over t that complete the head sum.
template <int kNT>
__device__ __forceinline__ float head_sum(const float (&acc)[kNT][4], int half,
                                          const float (&w)[kNT][2]) {
  float s = 0.0f;
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    s = fmaf(w[nt][0], fmaxf(acc[nt][2 * half], 0.0f), s);
    s = fmaf(w[nt][1], fmaxf(acc[nt][2 * half + 1], 0.0f), s);
  }
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
  return s;
}

// One 16-key tile (A registers a0 = keys g, a1 = keys g + 8) times the Q fragments of every
// 8-head tile: acc[nt] += K Q_nt^T over all 128 dims.
template <int kNT>
__device__ __forceinline__ void score_tile(const uint32_t (&a0)[16], const uint32_t (&a1)[16],
                                           const uint32_t (&q)[kNT][16], float (&acc)[kNT][4]) {
#pragma unroll
  for (int k = 0; k < kKSteps; ++k) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      mma_m16n8k8_f16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0[k], a1[k], q[nt][k]);
    }
  }
}

// ============================================================================
// Mode A: all owned columns of the sequence, 128-key tiles x t_tile rows per CTA row.
// ============================================================================

// 32 heads keep 64 key registers, 32 accumulators and the Q fragments live: three CTAs per SM would
// cap them at 168 registers and spill (lmem must be 0), so two.
template <int kH, bool kEmitBlkMax>
__global__ __launch_bounds__(kModeAThreads, kH == 32 ? 2 : 3) void mla_index_score_mode_a_sm75_kernel(
    const IndexParams p) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8 or 4");
  constexpr int kNT = (kH + 7) / 8;
  const OnecatMlaIndexInt8Desc& d = p.d;
  __shared__ int32_t s_gcol[kKeyTile];
  __shared__ int64_t s_row_idx[kKeyTile];

  const int32_t score_stride = d.score_stride;
  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * kKeyTile;
  if (col_start >= score_stride) return;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKeyTile;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;

  // The lane's B column is head 8 nt + g; with 4 heads the lanes g >= 4 hold zero Q.
  const bool q_lane = (g < kH);
  const QwLayout<kH> lay(p);
  int64_t q_off[kNT];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) q_off[nt] = q_lane ? lay.q_head(8 * nt + g) + 8 * t : 0;
  const int32_t page = d.page_size_comp;
  const bool p_pow2 = ((page & (page - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page) : -1;
  const int32_t p_mask = page - 1;
  const __half neg_inf = idx_neg_inf_half();
  const __half* q_all = static_cast<const __half*>(d.q_idx_fp16);
  __half* out_scores = static_cast<__half*>(d.out_scores_fp16);
  __half* out_blk_max = static_cast<__half*>(d.out_blk_max_fp16);

  // Keys of the lane: i = 2 mt + half is row g + 8 half of the warp's 16-key tile mt.
  uint32_t a[4][16];
  int32_t loaded_seq = -2, loaded_valid_cols = 0;

  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * p.t_tile;
  for (int32_t col0 = col_start; col0 < score_stride; col0 += col_step) {
    loaded_seq = -2;
    loaded_valid_cols = 0;
    bool any_active = false;
    for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * p.t_tile; t_beg < d.num_rows;
         t_beg += t_stride) {
      const int32_t t_end = min(d.num_rows, t_beg + p.t_tile);
      for (int32_t tok = t_beg; tok < t_end;) {
        const int32_t cur_seq = __ldg(d.token_to_seq + tok);
        if (cur_seq != loaded_seq) {
          const int32_t ocnt = (cur_seq >= 0) ? __ldg(d.out_owned_counts + cur_seq) : 0;
          const int32_t total_local = min(ocnt * page, score_stride);
          const int32_t next_valid = max(0, min(kKeyTile, total_local - col0));
          if (next_valid <= 0) {
            loaded_seq = cur_seq;
            loaded_valid_cols = 0;
            do {
              ++tok;
            } while (tok < t_end && __ldg(d.token_to_seq + tok) == cur_seq);
            continue;
          }
          any_active = true;
          __syncthreads();
          loaded_valid_cols = next_valid;
          {
            int32_t gcol = -1;
            int64_t ridx = -1;
            if (tid < loaded_valid_cols) {
              const int32_t lc = col0 + tid;
              const int32_t loc_blk = (p_shift >= 0) ? (lc >> p_shift) : (lc / page);
              const int32_t off = (p_shift >= 0) ? (lc & p_mask) : (lc - loc_blk * page);
              const int32_t lb = __ldg(d.out_owned_lb +
                                       static_cast<int64_t>(cur_seq) * d.max_owned_blocks + loc_blk);
              gcol = lb * page + off;
              const int32_t pb = idx_dcp_filter_block(
                  __ldg(d.block_table + static_cast<int64_t>(cur_seq) * d.max_blocks_per_seq + lb),
                  p.dcp_mask, p.dcp_shift, d.dcp_rank, d.virtual_dummy_block, d.phys_dummy_block);
              if (pb >= 0) ridx = static_cast<int64_t>(pb) * page + off;
            }
            s_gcol[tid] = gcol;
            s_row_idx[tid] = ridx;
          }
          __syncthreads();
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            load_key_regs(d, s_row_idx[warp * 32 + 16 * (i >> 1) + 8 * (i & 1) + g], t, a[i]);
          }
          loaded_seq = cur_seq;
        }
        // A sequence without owned keys in this tile that goes on in a later row range of the CTA
        // (gridDim.y capped) has no tile loaded: its rows are left untouched.
        if (loaded_valid_cols <= 0) {
          ++tok;
          continue;
        }

        const int32_t first_gcol = s_gcol[0];
        const int32_t pos = __ldg(d.positions + tok);
        const int32_t vis = (cur_seq >= 0 && pos >= 0) ? ((pos + 1) / d.ratio) : 0;
        if (first_gcol < 0 || first_gcol >= vis) {
          if (col0 + tid < score_stride) {
            out_scores[static_cast<int64_t>(tok) * score_stride + col0 + tid] = neg_inf;
          }
          if constexpr (kEmitBlkMax) {
            if (tid < (kKeyTile >> 3) && ((col0 >> 3) + tid) < (score_stride >> 3)) {
              out_blk_max[static_cast<int64_t>(tok) * (score_stride >> 3) + (col0 >> 3) + tid] =
                  neg_inf;
            }
          }
          ++tok;
          continue;
        }

        float acc[2][kNT][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;
        const __half* q_tok = q_all + static_cast<int64_t>(tok) * lay.q_tok_stride;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          uint32_t q[kNT][4];
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) {
            const uint4 r = q_lane
                                ? __ldg(reinterpret_cast<const uint4*>(q_tok + q_off[nt] + 32 * v))
                                : make_uint4(0u, 0u, 0u, 0u);
            q[nt][0] = r.x;
            q[nt][1] = r.y;
            q[nt][2] = r.z;
            q[nt][3] = r.w;
          }
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
              for (int nt = 0; nt < kNT; ++nt) {
                mma_m16n8k8_f16_f32(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                    a[2 * mt][4 * v + s], a[2 * mt + 1][4 * v + s], q[nt][s]);
              }
            }
          }
        }

        float w[kNT][2];
        load_weights<kH>(lay, d.q_weights_fp32 + static_cast<int64_t>(tok) * lay.w_tok_stride, t,
                         w);
        const float s00 = head_sum<kNT>(acc[0], 0, w), s01 = head_sum<kNT>(acc[0], 1, w);
        const float s10 = head_sum<kNT>(acc[1], 0, w), s11 = head_sum<kNT>(acc[1], 1, w);
        // Lane quartet member t publishes key row (mt, half) = (t >> 1, t & 1) of the warp.
        const float tot = (t == 0) ? s00 : ((t == 1) ? s01 : ((t == 2) ? s10 : s11));
        const int j = warp * 32 + 16 * (t >> 1) + 8 * (t & 1) + g;
        const int32_t gcol = s_gcol[j];
        const bool ok = (j < loaded_valid_cols) && (gcol >= 0) && (gcol < vis);
        const __half hv = ok ? __float2half_rn(tot) : neg_inf;
        if ((col0 + j) < score_stride) {
          out_scores[static_cast<int64_t>(tok) * score_stride + col0 + j] = hv;
        }
        if constexpr (kEmitBlkMax) {
          // The newest (possibly partially filled) 8-token block is pinned to +inf.
          const bool is_last_blk = ok && (vis > 0) && ((gcol >> 3) == ((vis - 1) >> 3));
          float bm = is_last_blk ? INFINITY : (ok ? __half2float(hv) : -INFINITY);
          bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4));
          bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 8));
          bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 16));
          if (g == 0) {
            const int32_t b_idx = (col0 >> 3) + (j >> 3);
            if (b_idx < (score_stride >> 3)) {
              out_blk_max[static_cast<int64_t>(tok) * (score_stride >> 3) + b_idx] =
                  (isinf(bm) && (bm > 0.0f)) ? __ushort_as_half(0x7C00u)
                                             : (isfinite(bm) ? __float2half_rn(bm) : neg_inf);
            }
          }
        }
        ++tok;
      }
    }
    if (!any_active) break;
  }
}

// ============================================================================
// Mode B: compacted candidate blocks of one row per CTA row; the Q fragments of the row stay in
// registers, every warp scores 16 keys (two candidate blocks) per step.
// ============================================================================

// Shared-memory lists of the DCP-owned candidates of one step (up to kModeBThreads blocks).
struct OwnedBlocks {
  int32_t bi[kModeBThreads];  // candidate index within the row (output column / 8)
  int32_t cb[kModeBThreads];  // candidate block (key column / 8)
  int32_t pb[kModeBThreads];  // physical block of the owning rank
  int32_t warp_cnt[kModeBThreads / 32];
  int32_t n_owned;
};

// The candidate slice [cb_beg, cb_end) of row `tok`. Every exit is taken by the whole CTA.
template <int kH>
__device__ __forceinline__ void mode_b_row(const IndexParams& p, int32_t tok, int32_t cb_beg,
                                           int32_t cb_end, OwnedBlocks& own) {
  constexpr int kNT = (kH + 7) / 8;
  const OnecatMlaIndexInt8Desc& d = p.d;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const __half neg_inf = idx_neg_inf_half();
  const uint4 neg_inf_u4 = make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);

  // 1. Bulk -inf fill for this CTA's candidate-block slice.
  const int32_t score_stride = d.score_stride;
  __half* out_row = static_cast<__half*>(d.out_scores_fp16) + static_cast<int64_t>(tok) * score_stride;
  const bool row_a16 = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
  for (int32_t bi = cb_beg + tid; bi < cb_end; bi += kModeBThreads) {
    const int32_t c0 = bi * 8;
    if (row_a16 && c0 + 8 <= score_stride) {
      *reinterpret_cast<uint4*>(out_row + c0) = neg_inf_u4;
    } else {
      for (int k = 0; k < 8 && c0 + k < score_stride; ++k) out_row[c0 + k] = neg_inf;
    }
  }

  const int32_t seq = __ldg(d.token_to_seq + tok);
  const int32_t pos = __ldg(d.positions + tok);
  const int32_t vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / d.ratio) : 0;
  if (seq < 0 || vis <= 0) return;

  const int32_t* seq_bt = d.block_table + static_cast<int64_t>(seq) * d.max_blocks_per_seq;
  const int32_t* row_cand = d.cand_blocks + static_cast<int64_t>(tok) * d.num_cand_blocks;
  const int32_t page = d.page_size_comp;
  const bool p_pow2 = ((page & (page - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page) : -1;
  const int32_t p_mask = page - 1;

  // The row's Q fragments (B operand of the 8-head tiles) and this lane's weights; with 4 heads the
  // lanes g >= 4 hold zero Q.
  const QwLayout<kH> lay(p);
  const __half* q_tok = static_cast<const __half*>(d.q_idx_fp16) + static_cast<int64_t>(tok) * lay.q_tok_stride;
  uint32_t q[kNT][16];
  float w[kNT][2];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    const bool q_lane = (8 * nt + g) < kH;
    const __half* q_row = q_tok + (q_lane ? lay.q_head(8 * nt + g) : 0) + 8 * t;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 r = q_lane ? __ldg(reinterpret_cast<const uint4*>(q_row + 32 * v))
                             : make_uint4(0u, 0u, 0u, 0u);
      q[nt][4 * v + 0] = r.x;
      q[nt][4 * v + 1] = r.y;
      q[nt][4 * v + 2] = r.z;
      q[nt][4 * v + 3] = r.w;
    }
  }
  load_weights<kH>(lay, d.q_weights_fp32 + static_cast<int64_t>(tok) * lay.w_tok_stride, t, w);

  for (int32_t c_base = cb_beg; c_base < cb_end; c_base += kModeBThreads) {
    // 2. Compact the DCP-owned candidate blocks of [c_base, min(cb_end, c_base + 256)).
    const int32_t bi = c_base + tid;
    int32_t cb = -1, pb = -1;
    if (bi < cb_end) {
      cb = __ldg(row_cand + bi);
      if (cb >= 0 && cb * 8 < vis) {
        const int32_t lb = (p_shift >= 0) ? ((cb * 8) >> p_shift) : ((cb * 8) / page);
        if (lb >= 0 && lb < d.max_blocks_per_seq) {
          pb = idx_dcp_filter_block(__ldg(seq_bt + lb), p.dcp_mask, p.dcp_shift, d.dcp_rank,
                                    d.virtual_dummy_block, d.phys_dummy_block);
        }
      }
    }
    const bool take = (pb >= 0);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) own.warp_cnt[warp] = __popc(ballot);
    __syncthreads();
    if (tid == 0) {
      int32_t acc = 0;
      for (int wi = 0; wi < kModeBThreads / 32; ++wi) {
        const int32_t c = own.warp_cnt[wi];
        own.warp_cnt[wi] = acc;
        acc += c;
      }
      own.n_owned = acc;
    }
    __syncthreads();
    if (take) {
      const int32_t dst = own.warp_cnt[warp] + lane_off;
      own.bi[dst] = bi;
      own.cb[dst] = cb;
      own.pb[dst] = pb;
    }
    __syncthreads();

    // 3. Warp w scores the keys of owned blocks 2 w and 2 w + 1 of each group of 16 blocks:
    //    key row g of block 2 w (lane quartet rows g) and of block 2 w + 1 (rows g + 8).
    const int32_t n_owned = own.n_owned;
    for (int32_t o0 = 0; o0 < n_owned; o0 += 16) {
      const int32_t blk0 = o0 + 2 * warp;
      if (blk0 >= n_owned) continue;
      uint32_t a[2][16];
      bool key_ok[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t blk = blk0 + i;
        int64_t ridx = -1;
        if (blk < n_owned) {
          const int32_t gcol = own.cb[blk] * 8 + g;
          if (gcol < vis) {
            const int32_t rib = (p_shift >= 0) ? (gcol & p_mask) : (gcol % page);
            ridx = static_cast<int64_t>(own.pb[blk]) * page + rib;
          }
        }
        key_ok[i] = (ridx >= 0);
        load_key_regs(d, ridx, t, a[i]);
      }
      float acc[kNT][4];
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;
      score_tile<kNT>(a[0], a[1], q, acc);
      // Lane (g, t): t == 0 publishes block blk0 (row g), t == 1 block blk0 + 1 (row g + 8).
      const float s0 = head_sum<kNT>(acc, 0, w), s1 = head_sum<kNT>(acc, 1, w);
      // key_ok is selected, not indexed with t: a runtime index would put it in local memory.
      if (t < 2 && (t == 0 ? key_ok[0] : key_ok[1])) {
        const int32_t blk = blk0 + t;
        const int32_t out_col = own.bi[blk] * 8 + g;
        if (out_col < score_stride) out_row[out_col] = __float2half_rn(t == 0 ? s0 : s1);
      }
    }
    __syncthreads();
  }
}

// CTA (x, y) takes the candidate slice x of the rows y, y + gridDim.y, ...
template <int kH>
__global__ __launch_bounds__(kModeBThreads, 1) void mla_index_score_mode_b_sm75_kernel(
    const IndexParams p) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8 or 4");
  __shared__ OwnedBlocks own;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t cb_beg = (bx * p.d.num_cand_blocks) / gx;
  const int32_t cb_end = ((bx + 1) * p.d.num_cand_blocks) / gx;
  if (cb_beg >= cb_end) return;
  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < p.d.num_rows;
       tok += static_cast<int32_t>(gridDim.y)) {
    mode_b_row<kH>(p, tok, cb_beg, cb_end, own);
  }
}

template <int kH>
void launch_mode_a(const IndexParams& p, dim3 grid, cudaStream_t stream) {
  if (p.d.out_blk_max_fp16 != nullptr) {
    mla_index_score_mode_a_sm75_kernel<kH, true><<<grid, kModeAThreads, 0, stream>>>(p);
  } else {
    mla_index_score_mode_a_sm75_kernel<kH, false><<<grid, kModeAThreads, 0, stream>>>(p);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_attn_mla_index_score_int8_dcp(
    OnecatSession sess, const OnecatMlaIndexInt8Desc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->score_stride <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const bool mode_b = (desc->cand_blocks != nullptr);
  const bool reuse_owned = ((desc->q_is_ag_layout & 0x10) != 0);
  const int32_t q_layout = desc->q_is_ag_layout & 0xF;
  // Ratio 4 (pooled keys) only changes the visible columns, (pos + 1) / ratio. It is
  // taken for Mode A: Mode B needs page_size_comp % 8 == 0, which four pools per
  // block do not give.
  const bool ratio_supported = desc->ratio == 1 || desc->ratio == 2 ||
                               (desc->ratio == 4 && !mode_b);
  if (!desc->q_idx_fp16 || !desc->k_idx_cache_i8 || !desc->k_idx_scales_fp32 ||
      !desc->q_weights_fp32 || !desc->block_table || !desc->token_to_seq ||
      !desc->positions || !desc->out_scores_fp16 ||
      (desc->idx_heads != 4 && desc->idx_heads != 8 && desc->idx_heads != 32) ||
      desc->page_size_comp <= 0 || desc->max_blocks_per_seq <= 0 ||
      !ratio_supported ||
      (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size ||
      (q_layout != 0 && dcp_size > 1 && (desc->idx_heads % dcp_size) != 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!mode_b &&
      (!desc->out_owned_lb || !desc->out_owned_counts || desc->num_seqs <= 0 ||
       desc->max_owned_blocks <= 0 || desc->max_comp_len <= 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid Mode A args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (mode_b &&
      (desc->num_cand_blocks <= 0 || (desc->page_size_comp % 8) != 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid Mode B args");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mi8");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t num_rows_grid = std::min<int32_t>(desc->num_rows, 65535);

  if (mode_b) {
    // Candidate-block slices x rows: more columns for short decode steps.
    const int32_t max_x = std::max<int32_t>(1, (desc->num_cand_blocks + 7) / 8);
    const int32_t target_x =
        (desc->num_rows >= 64)
            ? 4
            : ((desc->num_rows >= 16) ? 8 : ((desc->num_rows <= 8) ? 16 : 32));
    const dim3 grid(static_cast<unsigned>(std::min<int32_t>(max_x, target_x)),
                    static_cast<unsigned>(num_rows_grid));
    const IndexParams p = make_params(*desc, 0);
    if (desc->idx_heads == 32) {
      mla_index_score_mode_b_sm75_kernel<32><<<grid, kModeBThreads, 0, cu_stream>>>(p);
    } else if (desc->idx_heads == 8) {
      mla_index_score_mode_b_sm75_kernel<8><<<grid, kModeBThreads, 0, cu_stream>>>(p);
    } else {
      mla_index_score_mode_b_sm75_kernel<4><<<grid, kModeBThreads, 0, cu_stream>>>(p);
    }
    return check_kernel_launch("mla_index_score_mode_b_sm75");
  }

  if (!reuse_owned) {
    const int32_t scan_blocks = std::min<int32_t>(
        desc->max_blocks_per_seq,
        (desc->max_comp_len + desc->page_size_comp - 1) / desc->page_size_comp);
    mla_index_compact_blocks_sm75_kernel<<<static_cast<unsigned>(desc->num_seqs),
                                           1024, 0, cu_stream>>>(
        desc->block_table, desc->out_owned_lb, desc->out_owned_counts,
        desc->num_seqs, desc->max_blocks_per_seq, scan_blocks,
        desc->max_owned_blocks, dcp_size - 1, idx_dcp_pow2_shift(dcp_size),
        desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block);
    const OnecatStatus st = check_kernel_launch("mla_index_compact_blocks_sm75");
    if (st != ONECAT_OK) return st;
  }

  // A CTA loads the keys of its tile once per sequence: split the rows per sequence for
  // multi-sequence decode (M <= 64).
  const int32_t t_tile =
      (desc->num_rows <= 64 && desc->num_seqs > 1)
          ? std::max<int32_t>(
                1, (desc->num_rows + desc->num_seqs - 1) / desc->num_seqs)
          : 64;
  const int32_t max_gx =
      std::max<int32_t>(1, (desc->score_stride + kKeyTile - 1) / kKeyTile);
  const int32_t gx = (desc->num_rows <= 64)
                         ? ((max_gx <= 656) ? max_gx : 512)
                         : std::min<int32_t>(max_gx, 640);
  const int32_t gy = std::max<int32_t>(
      1, std::min<int32_t>((desc->num_rows + t_tile - 1) / t_tile, 65535));
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  const IndexParams p = make_params(*desc, t_tile);
  if (desc->idx_heads == 32) {
    launch_mode_a<32>(p, grid, cu_stream);
  } else if (desc->idx_heads == 8) {
    launch_mode_a<8>(p, grid, cu_stream);
  } else {
    launch_mode_a<4>(p, grid, cu_stream);
  }
  return check_kernel_launch("mla_index_score_mode_a_sm75");
}
