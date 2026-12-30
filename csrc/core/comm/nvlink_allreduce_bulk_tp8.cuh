// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Full-mesh TP=8 NVSwitch direct-out bulk RS-AG and MoE route-sum AllReduce kernels.

#pragma once

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {


// ---- TP8 Full-Mesh NVSwitch Pipelined Direct-Out RS-AG (FP16 & FP32) ----
// Eliminates stage_out NVLink writes, Phase 3 stage_out->dst_v HBM2 copies,
// and mid-loop gather_flags barriers on 8-GPU full-mesh NVSwitch (e.g. V100-SXM3).
// Reduces in exact canonical rank 0..7 FP32 order (bit-exact with generic RS-AG).
struct PeerDst8 {
  uint4* p[8];
};

__device__ __forceinline__ uint4* pick_peer_dst8(const PeerDst8& d, int peer) {
  switch (peer) {
    case 0: return d.p[0];
    case 1: return d.p[1];
    case 2: return d.p[2];
    case 3: return d.p[3];
    case 4: return d.p[4];
    case 5: return d.p[5];
    case 6: return d.p[6];
    default: return d.p[7];
  }
}

template <bool IS_FP16>
__global__ __launch_bounds__(256, 3) void p2p_allreduce_rs_ag_pipe8_direct_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ src_v,
    uint4* __restrict__ dst_v, PeerDst8 peer_dst, size_t total_per_rank,
    size_t step_u4, int self) {
  const uint32_t tid =
      static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint32_t stride = static_cast<uint32_t>(gridDim.x) * blockDim.x;
  const int rot = static_cast<int>(blockIdx.x) % 7;
  auto slot_of8 = [](int src, int dst) -> int {
    return (src < dst) ? src : (src - 1);
  };
  uint32_t gen = ld_global_cv_u32(tbl->local_gen);

  for (size_t base = 0u; base < total_per_rank; base += step_u4) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const uint32_t cur_len = static_cast<uint32_t>(
        (total_per_rank - base < step_u4) ? (total_per_rank - base) : step_u4);

    // Phase 1: Ring-rotated NVSwitch P2P PUSH directly into all 7 peers stage_in.
    for (int s = 0; s < 7; ++s) {
      const int peer = (self + 1 + ((s + rot) % 7)) & 7;
      const uint4* const sp =
          src_v + static_cast<size_t>(peer) * total_per_rank + base;
      uint4* const bp =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][peer]) +
          static_cast<size_t>(slot_of8(self, peer)) * step_u4;
#pragma unroll 1
      for (uint32_t k = tid; k < cur_len; k += stride) {
        st_cg_v4_u32(bp + k, __ldcs(sp + k));
      }
    }

    p2p_block_barrier<8>(tbl, tbl->ready_flags[slot], self, 8, gen);

    // Phase 2: Exact canonical rank 0..7 FP32 reduce + direct PUSH to peers recv_buf.
    const size_t my_off = static_cast<size_t>(self) * total_per_rank + base;
    const uint4* const li =
        reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
    const uint4* const my_s = src_v + my_off;
    uint4* const my_d = dst_v + my_off;

#pragma unroll 1
    for (uint32_t k = tid; k < cur_len; k += stride) {
      uint4 out_v;
      if constexpr (IS_FP16) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const uint4 v =
              (p == self)
                  ? __ldcs(my_s + k)
                  : ld_global_cv_v4_u32(
                        li + static_cast<size_t>(slot_of8(p, self)) * step_u4 +
                        k);
          if (p == 0) {
            unpack_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
          } else {
            add_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
          }
        }
        out_v = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const uint4 v =
              (p == self)
                  ? __ldcs(my_s + k)
                  : ld_global_cv_v4_u32(
                        li + static_cast<size_t>(slot_of8(p, self)) * step_u4 +
                        k);
          s0 += __uint_as_float(v.x);
          s1 += __uint_as_float(v.y);
          s2 += __uint_as_float(v.z);
          s3 += __uint_as_float(v.w);
        }
        out_v = make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                           __float_as_uint(s2), __float_as_uint(s3));
      }
      my_d[k] = out_v;
#pragma unroll
      for (int s = 0; s < 7; ++s) {
        const int peer = (self + 1 + ((s + rot) % 7)) & 7;
        st_cg_v4_u32(pick_peer_dst8(peer_dst, peer) + my_off + k, out_v);
      }
    }
  }

  p2p_block_barrier<8>(tbl, tbl->gather_flags[gen & 1u], self, 8, gen);
  p2p_commit_generation(tbl, gen);
}

// ---- Fused MoE Route-Sum (FP16 down_slots + optional FP16 shared -> FP32) +
//      TP8 Full-Mesh NVSwitch Direct-Out RS-AG FP32 AllReduce ----
// Eliminates standalone moe_qpn_route_sum_fp32 HBM2 round-trip + stage_out copies.
// Canonical rank 0..7 FP32 reduction order (bit-exact with standalone route_sum + AR).
static __device__ __forceinline__ int32_t moe_pipe8_rank_tok_beg(int32_t m,
                                                                 int r) {
  const int32_t q = m >> 3;
  const int32_t rem = m & 7;
  return r * q + ((r < rem) ? r : rem);
}

static __device__ __forceinline__ int32_t moe_pipe8_rank_tok_len(int32_t m,
                                                                 int r) {
  return (m >> 3) + ((r < (m & 7)) ? 1 : 0);
}

template <int TOPK>
__global__ __launch_bounds__(256, 2) void p2p_moe_route_sum_rs_ag_fp32_pipe8_direct_kernel(
    const P2PDevTable* __restrict__ tbl, const uint2* __restrict__ down_u2,
    const int32_t* __restrict__ inv_perm, const uint2* __restrict__ shared_u2,
    uint4* __restrict__ out_v, PeerDst8 peer_dst, int32_t num_tokens,
    int32_t h4, int32_t top_k_arg, int32_t step_tok, int32_t num_col_tiles,
    int self) {
  const int32_t top_k = (TOPK > 0) ? TOPK : top_k_arg;
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;
  const int total_warps = static_cast<int>(gridDim.x) * 8;
  const int rot = static_cast<int>(blockIdx.x) % 7;
  auto slot_of8 = [](int src, int dst) -> int {
    return (src < dst) ? src : (src - 1);
  };

  const int32_t max_tok_per_rank = (num_tokens + 7) >> 3;
  const size_t slot_stride_u4 =
      static_cast<size_t>(step_tok) * static_cast<size_t>(h4);
  uint32_t gen = ld_global_cv_u32(tbl->local_gen);

  for (int32_t base = 0; base < max_tok_per_rank; base += step_tok) {
    ++gen;
    const uint32_t slot = gen & 1u;

    // Phase 1: Route-sum FP16 -> FP32 for each peer owned tokens and push to peer stage_in.
    for (int s = 0; s < 7; ++s) {
      const int peer = (self + 1 + ((s + rot) % 7)) & 7;
      const int32_t p_beg = moe_pipe8_rank_tok_beg(num_tokens, peer);
      const int32_t p_len = moe_pipe8_rank_tok_len(num_tokens, peer);
      const int32_t cur_toks =
          (base < p_len)
              ? ((p_len - base < step_tok) ? (p_len - base) : step_tok)
              : 0;
      if (cur_toks <= 0) continue;
      uint4* const bp =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][peer]) +
          static_cast<size_t>(slot_of8(self, peer)) * slot_stride_u4;
      const int32_t total_jobs = cur_toks * num_col_tiles;
      for (int32_t job = global_warp; job < total_jobs; job += total_warps) {
        const int32_t lt = job / num_col_tiles;
        const int32_t tile = job - lt * num_col_tiles;
        const int32_t tok = p_beg + base + lt;
        const int32_t col_base = tile * kMoePipeWarpCols;
        int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
        moe_pipe_load_inv_perm<TOPK>(inv_perm, tok, lane, r0, r1, r2, r3, r4, r5);
        const size_t dst_row = static_cast<size_t>(lt) * static_cast<size_t>(h4);
#pragma unroll
        for (int st_i = 0; st_i < kMoePipeWarpStrips; ++st_i) {
          const int32_t col = col_base + st_i * 32 + lane;
          if (col < h4) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if constexpr (TOPK == 6) {
              if (r0 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r0) * h4 + col), s0, s1, s2, s3);
              if (r1 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r1) * h4 + col), s0, s1, s2, s3);
              if (r2 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r2) * h4 + col), s0, s1, s2, s3);
              if (r3 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r3) * h4 + col), s0, s1, s2, s3);
              if (r4 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r4) * h4 + col), s0, s1, s2, s3);
              if (r5 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r5) * h4 + col), s0, s1, s2, s3);
            } else {
              for (int k = 0; k < top_k; ++k) {
                const int32_t sid =
                    (inv_perm != nullptr)
                        ? __ldg(inv_perm + static_cast<size_t>(tok) * top_k + k)
                        : (tok * top_k + k);
                if (sid >= 0) {
                  moe_pipe_accum_half4(
                      __ldg(down_u2 + static_cast<size_t>(sid) * h4 + col), s0,
                      s1, s2, s3);
                }
              }
            }
            if (shared_u2 != nullptr) {
              moe_pipe_accum_half4(
                  __ldg(shared_u2 + static_cast<size_t>(tok) * h4 + col), s0,
                  s1, s2, s3);
            }
            st_cg_v4_u32(
                bp + dst_row + col,
                make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                           __float_as_uint(s2), __float_as_uint(s3)));
          }
        }
      }
    }

    p2p_block_barrier<8>(tbl, tbl->ready_flags[slot], self, 8, gen);

    // Phase 2: Route-sum self owned tokens + canonical rank 0..7 FP32 reduce + direct push to peers out_fp32.
    const int32_t my_beg = moe_pipe8_rank_tok_beg(num_tokens, self);
    const int32_t my_len = moe_pipe8_rank_tok_len(num_tokens, self);
    const int32_t my_toks =
        (base < my_len)
            ? ((my_len - base < step_tok) ? (my_len - base) : step_tok)
            : 0;
    if (my_toks > 0) {
      const uint4* const li =
          reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const int32_t total_jobs = my_toks * num_col_tiles;
      for (int32_t job = global_warp; job < total_jobs; job += total_warps) {
        const int32_t lt = job / num_col_tiles;
        const int32_t tile = job - lt * num_col_tiles;
        const int32_t tok = my_beg + base + lt;
        const int32_t col_base = tile * kMoePipeWarpCols;
        int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
        moe_pipe_load_inv_perm<TOPK>(inv_perm, tok, lane, r0, r1, r2, r3, r4, r5);
        const size_t src_row = static_cast<size_t>(lt) * static_cast<size_t>(h4);
        const size_t out_row =
            static_cast<size_t>(tok) * static_cast<size_t>(h4);
#pragma unroll
        for (int st_i = 0; st_i < kMoePipeWarpStrips; ++st_i) {
          const int32_t col = col_base + st_i * 32 + lane;
          if (col < h4) {
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if constexpr (TOPK == 6) {
              if (r0 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r0) * h4 + col), l0, l1, l2, l3);
              if (r1 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r1) * h4 + col), l0, l1, l2, l3);
              if (r2 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r2) * h4 + col), l0, l1, l2, l3);
              if (r3 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r3) * h4 + col), l0, l1, l2, l3);
              if (r4 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r4) * h4 + col), l0, l1, l2, l3);
              if (r5 >= 0) moe_pipe_accum_half4(__ldg(down_u2 + static_cast<size_t>(r5) * h4 + col), l0, l1, l2, l3);
            } else {
              for (int k = 0; k < top_k; ++k) {
                const int32_t sid =
                    (inv_perm != nullptr)
                        ? __ldg(inv_perm + static_cast<size_t>(tok) * top_k + k)
                        : (tok * top_k + k);
                if (sid >= 0) {
                  moe_pipe_accum_half4(
                      __ldg(down_u2 + static_cast<size_t>(sid) * h4 + col), l0,
                      l1, l2, l3);
                }
              }
            }
            if (shared_u2 != nullptr) {
              moe_pipe_accum_half4(
                  __ldg(shared_u2 + static_cast<size_t>(tok) * h4 + col), l0,
                  l1, l2, l3);
            }
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              if (p == self) {
                s0 += l0;
                s1 += l1;
                s2 += l2;
                s3 += l3;
              } else {
                const uint4 v = ld_global_cv_v4_u32(
                    li + static_cast<size_t>(slot_of8(p, self)) * slot_stride_u4 +
                    src_row + col);
                s0 += __uint_as_float(v.x);
                s1 += __uint_as_float(v.y);
                s2 += __uint_as_float(v.z);
                s3 += __uint_as_float(v.w);
              }
            }
            const uint4 res = make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                         __float_as_uint(s2), __float_as_uint(s3));
            out_v[out_row + col] = res;
#pragma unroll
            for (int s = 0; s < 7; ++s) {
              const int peer = (self + 1 + ((s + rot) % 7)) & 7;
              st_cg_v4_u32(pick_peer_dst8(peer_dst, peer) + out_row + col, res);
            }
          }
        }
      }
    }
  }

  p2p_block_barrier<8>(tbl, tbl->gather_flags[gen & 1u], self, 8, gen);
  p2p_commit_generation(tbl, gen);
}


}  // namespace

}  // namespace onecat::comm
