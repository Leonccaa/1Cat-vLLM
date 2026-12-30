// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 DCP-DSA Token-Sparse/Dense MQA Prefill (D=256):
//   - Packs all n_sub * 8 Q heads (up to 16 heads) of each token into ONE m16
//     Turing TensorCore tile (paired m16n8k8) -> 16x less KV bandwidth, zero WS!
//   - 128-thread parallel DCP-rank compaction into dense Bc=32 KV tiles
//   - XOR-swizzled SMEM (26.5 KiB -> 2 CTAs/SM <= 64 KiB!), streaming __ldcs
//     GDDR6 KV loads + ldmatrix.x4/.trans + fast_exp2_f32
//   - Emits exact natural-log LSE for DCP multi-rank reduction.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.

#include "onecat/ops_attention.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm75::dsa_detail {

namespace {

using onecat::sm75::check_kernel_launch;
using onecat::sm75::fast_exp2_f32;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

static constexpr float kNegInf = -1e38f;
static constexpr float kLog2E = 1.4426950408889634074f;
static constexpr float kLn2 = 0.6931471805599453094f;

template <int kVecs>
static __device__ __forceinline__ int swiz8(int row, int c8) {
  return row * kVecs + (c8 ^ (row & 7));
}

static __device__ __forceinline__ uint32_t pack_f2h2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Single shared s_kv tile (reused for K, s_part reduction, then V):
// 8,192 + 16,384 + 1,024 + 256 + 256 + 1,024 + 16 = 27,152 B (~26.5 KiB)
// -> 2 CTAs/SM = 53.0 KiB <= 64 KiB Turing SMEM ceiling!
struct __align__(16) SmemDcpMqaTc16Sm75 {
  uint4 s_q[16 * 32];         //  8,192 B (16 Q heads x 256 halfs, XOR-swizzled)
  union {
    uint4 s_kv[32 * 32];      // 16,384 B (32 K or V tokens x 256 halfs, XOR-swizzled)
    float s_part[3][16 * 32]; //  6,144 B (dw=1..3 partial S)
  };
  uint32_t s_p[2][32 * 4];    //  1,024 B (kb=0,1 packed P frags)
  float s_so[32 * 2];         //    256 B
  float s_invl[32 * 2];       //    256 B
  size_t s_qth[128];          //  1,024 B (compacted local-rank th_idx queue)
  uint32_t s_qcnt;            //      4 B
};

static_assert(sizeof(SmemDcpMqaTc16Sm75) <= kSm75MaxSharedBytes,
              "SmemDcpMqaTc16Sm75 exceeds SM75 64 KiB SMEM ceiling");
static_assert(sizeof(SmemDcpMqaTc16Sm75) <= 49152u,
              "SmemDcpMqaTc16Sm75 must stay <= 48 KiB static SMEM");

__global__ __launch_bounds__(128, 2) void dcp_mqa_prefill_tc16_d256_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_tokens,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, void* __restrict__ out_local,
    float* __restrict__ lse_local, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t max_q_len, int32_t top_k, int32_t topk_stride,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t dcp_size,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t q_is_ag_layout, float softmax_scale) {
  __shared__ SmemDcpMqaTc16Sm75 sm;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t dw = tid >> 5;   // 0..3 (each warp owns 64 D dims)
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t d_slice0 = dw * 64;

  const int32_t n_sub = (q_is_ag_layout != 0) ? dcp_size : 1;
  const int32_t total_qh = n_sub * 8;  // 8 or 16
  const size_t q_sub_stride = static_cast<size_t>(num_tokens) * 8u * 256u;

  // Coalesced 128-bit load of all total_qh (8 or 16) Q heads into XOR-swizzled s_q
#pragma unroll 1
  for (int v = tid; v < 16 * 32; v += 128) {
    const int qr = v >> 5;
    const int c8 = v & 31;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (qr < total_qh) {
      const int sub = qr >> 3;
      const int qh = qr & 7;
      const half* gptr = q + static_cast<size_t>(sub) * q_sub_stride +
                         (static_cast<size_t>(tok) * 8u + qh) * 256u + c8 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(gptr));
    }
    sm.s_q[swiz8<32>(qr, c8)] = qv;
  }

  const int32_t seq = (token_to_seq != nullptr)
                          ? __ldg(token_to_seq + tok)
                          : ((max_q_len > 0) ? (tok / max_q_len) : tok);
  const int32_t seq_len = __ldg(seq_lens + seq);
  const int32_t max_pos =
      (query_positions != nullptr) ? min(seq_len - 1, __ldg(query_positions + tok))
                                   : (seq_len - 1);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
  const bool dense_mode =
      (topk_tokens == nullptr || topk_stride < 0 || top_k <= 0);
  const int32_t* tk =
      dense_mode ? nullptr : (topk_tokens + static_cast<size_t>(tok) * topk_stride);
  const int32_t n_iters = dense_mode ? (max_pos + 1) : top_k;

  const int32_t bs_shift = __ffs(block_size) - 1;
  const int32_t bs_mask = block_size - 1;
  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = __ffs(dcp_size) - 1;
  const float log2_scale = softmax_scale * kLog2E;

  float o[8][4];
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;

  __syncthreads();

  // Stream n_iters in 128-candidate batches, compacting local-rank KV tokens
  for (int32_t ki_base = 0; ki_base < n_iters; ki_base += 128) {
    if (tid == 0) sm.s_qcnt = 0u;
    __syncthreads();

    const int32_t ki = ki_base + tid;
    bool valid = false;
    size_t my_th = 0u;
    if (ki < n_iters) {
      const int32_t pos = dense_mode ? ki : __ldg(tk + ki);
      if (pos >= 0 && pos <= max_pos) {
        const int32_t lblk = pos >> bs_shift;
        if (lblk >= 0 && lblk < max_blocks_per_seq) {
          const int32_t vblk = __ldg(bt + lblk);
          if (vblk >= 0) {
            int32_t pblk = -1;
            if (virtual_dummy_block > 0 && vblk == virtual_dummy_block) {
              pblk = phys_dummy_block;
            } else if (dcp_mask == 0) {
              pblk = vblk;
            } else if ((vblk & dcp_mask) == dcp_rank) {
              pblk = vblk >> dcp_shift;
            }
            if (pblk >= 0) {
              my_th = static_cast<size_t>(pblk) * block_size + (pos & bs_mask);
              valid = true;
            }
          }
        }
      }
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, valid);
    if (ballot != 0u) {
      uint32_t base = 0u;
      if (lane == 0) {
        base = atomicAdd(&sm.s_qcnt, static_cast<uint32_t>(__popc(ballot)));
      }
      base = __shfl_sync(0xFFFFFFFFu, base, 0);
      if (valid) {
        const uint32_t off =
            base + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        sm.s_qth[off] = my_th;
      }
    }
    __syncthreads();

    const int32_t qcnt = static_cast<int32_t>(sm.s_qcnt);
    for (int32_t t0 = 0; t0 < qcnt; t0 += 32) {
      const int32_t kv_cnt = min(32, qcnt - t0);

      // 1. Streaming 128-bit load K[32 x 256] into XOR-swizzled s_kv
#pragma unroll 1
      for (int v = tid; v < 32 * 32; v += 128) {
        const int r = v >> 5;
        const int c8 = v & 31;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (r < kv_cnt) {
          kv = ld_global_cs_u4(k_cache + sm.s_qth[t0 + r] * 256u + c8 * 8);
        }
        sm.s_kv[swiz8<32>(r, c8)] = kv;
      }
      __syncthreads();

      // 2. Q[16 x 64] @ K[32 x 64]^T per D-warp using native paired m16n8k8
      float s[4][4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
      }
#pragma unroll 1
      for (int dk = 0; dk < 64; dk += 16) {
        const int c8_base = (d_slice0 + dk) >> 3;
        const uint4 qa = ldmatrix_x4<false>(
            smem_u32_addr(&sm.s_q[swiz8<32>(lane & 15, c8_base + (lane >> 4))]));
#pragma unroll
        for (int nb = 0; nb < 4; nb += 2) {
          const uint4 kb = ldmatrix_x4<false>(
              smem_u32_addr(&sm.s_kv[swiz8<32>(
                  nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                  c8_base + ((lane >> 3) & 1))]));
          mma_m16n8k8_pair_f16_f32(s[nb][0], s[nb][1], s[nb][2], s[nb][3],
                                   qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
          mma_m16n8k8_pair_f16_f32(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2],
                                   s[nb + 1][3], qa.x, qa.y, qa.z, qa.w,
                                   kb.z, kb.w);
        }
      }
      __syncthreads();  // Done reading K from s_kv; reuse union for s_part

      // 3. Reduce 4 D-warps -> dw=0
      if (dw != 0) {
        float* dst = sm.s_part[dw - 1];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int c0 = nb * 8 + 2 * t;
          dst[g * 32 + c0 + 0] = s[nb][0];
          dst[g * 32 + c0 + 1] = s[nb][1];
          dst[(g + 8) * 32 + c0 + 0] = s[nb][2];
          dst[(g + 8) * 32 + c0 + 1] = s[nb][3];
        }
      }
      __syncthreads();

      float so0 = 1.0f, so1 = 1.0f;
      if (dw == 0) {
        float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int c0 = nb * 8 + 2 * t;
          const int c1 = c0 + 1;
          const float x00 = s[nb][0] + sm.s_part[0][g * 32 + c0] +
                            sm.s_part[1][g * 32 + c0] +
                            sm.s_part[2][g * 32 + c0];
          const float x01 = s[nb][1] + sm.s_part[0][g * 32 + c1] +
                            sm.s_part[1][g * 32 + c1] +
                            sm.s_part[2][g * 32 + c1];
          const float x10 = s[nb][2] + sm.s_part[0][(g + 8) * 32 + c0] +
                            sm.s_part[1][(g + 8) * 32 + c0] +
                            sm.s_part[2][(g + 8) * 32 + c0];
          const float x11 = s[nb][3] + sm.s_part[0][(g + 8) * 32 + c1] +
                            sm.s_part[1][(g + 8) * 32 + c1] +
                            sm.s_part[2][(g + 8) * 32 + c1];
          s[nb][0] = (c0 < kv_cnt) ? (x00 * log2_scale) : kNegInf;
          s[nb][1] = (c1 < kv_cnt) ? (x01 * log2_scale) : kNegInf;
          s[nb][2] = (c0 < kv_cnt) ? (x10 * log2_scale) : kNegInf;
          s[nb][3] = (c1 < kv_cnt) ? (x11 * log2_scale) : kNegInf;
          rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
          rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        so0 = (m0 > -1e30f && nm0 > -1e30f) ? fast_exp2_f32(m0 - nm0) : 0.0f;
        so1 = (m1 > -1e30f && nm1 > -1e30f) ? fast_exp2_f32(m1 - nm1) : 0.0f;
        l0 *= so0;
        l1 *= so1;

        float pl0 = 0.0f, pl1 = 0.0f;
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          s[nb][0] = (s[nb][0] > -1e30f) ? fast_exp2_f32(s[nb][0] - nm0) : 0.0f;
          s[nb][1] = (s[nb][1] > -1e30f) ? fast_exp2_f32(s[nb][1] - nm0) : 0.0f;
          s[nb][2] = (s[nb][2] > -1e30f) ? fast_exp2_f32(s[nb][2] - nm1) : 0.0f;
          s[nb][3] = (s[nb][3] > -1e30f) ? fast_exp2_f32(s[nb][3] - nm1) : 0.0f;
          pl0 += s[nb][0] + s[nb][1];
          pl1 += s[nb][2] + s[nb][3];
        }
        pl0 += __shfl_xor_sync(0xFFFFFFFFu, pl0, 1);
        pl0 += __shfl_xor_sync(0xFFFFFFFFu, pl0, 2);
        pl1 += __shfl_xor_sync(0xFFFFFFFFu, pl1, 1);
        pl1 += __shfl_xor_sync(0xFFFFFFFFu, pl1, 2);
        l0 += pl0;
        l1 += pl1;
        m0 = nm0;
        m1 = nm1;

        sm.s_p[0][lane * 4 + 0] = pack_f2h2(s[0][0], s[0][1]);
        sm.s_p[0][lane * 4 + 1] = pack_f2h2(s[0][2], s[0][3]);
        sm.s_p[0][lane * 4 + 2] = pack_f2h2(s[1][0], s[1][1]);
        sm.s_p[0][lane * 4 + 3] = pack_f2h2(s[1][2], s[1][3]);
        sm.s_p[1][lane * 4 + 0] = pack_f2h2(s[2][0], s[2][1]);
        sm.s_p[1][lane * 4 + 1] = pack_f2h2(s[2][2], s[2][3]);
        sm.s_p[1][lane * 4 + 2] = pack_f2h2(s[3][0], s[3][1]);
        sm.s_p[1][lane * 4 + 3] = pack_f2h2(s[3][2], s[3][3]);
        sm.s_so[lane * 2 + 0] = so0;
        sm.s_so[lane * 2 + 1] = so1;
      }
      __syncthreads();  // Done reading s_part; reuse s_kv for V!

      if (dw != 0) {
        so0 = sm.s_so[lane * 2 + 0];
        so1 = sm.s_so[lane * 2 + 1];
      }
#pragma unroll
      for (int db = 0; db < 8; ++db) {
        o[db][0] *= so0; o[db][1] *= so0;
        o[db][2] *= so1; o[db][3] *= so1;
      }

      // 4. Streaming 128-bit load V[32 x 256] into XOR-swizzled s_kv
#pragma unroll 1
      for (int v = tid; v < 32 * 32; v += 128) {
        const int r = v >> 5;
        const int c8 = v & 31;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (r < kv_cnt) {
          vv = ld_global_cs_u4(v_cache + sm.s_qth[t0 + r] * 256u + c8 * 8);
        }
        sm.s_kv[swiz8<32>(r, c8)] = vv;
      }
      __syncthreads();

      // 5. P @ V via hardware ldmatrix.x4.trans + paired m16n8k8
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint32_t pa0 = sm.s_p[kb][lane * 4 + 0];
        const uint32_t pa1 = sm.s_p[kb][lane * 4 + 1];
        const uint32_t pa2 = sm.s_p[kb][lane * 4 + 2];
        const uint32_t pa3 = sm.s_p[kb][lane * 4 + 3];
        const int kv_k = kb * 16;
#pragma unroll
        for (int db = 0; db < 8; db += 2) {
          const int c8_base = (d_slice0 + db * 8) >> 3;
          const uint4 vb = ldmatrix_x4<true>(
              smem_u32_addr(&sm.s_kv[swiz8<32>(kv_k + (lane & 15),
                                               c8_base + (lane >> 4))]));
          mma_m16n8k8_pair_f16_f32(o[db][0], o[db][1], o[db][2], o[db][3],
                                   pa0, pa1, pa2, pa3, vb.x, vb.y);
          mma_m16n8k8_pair_f16_f32(o[db + 1][0], o[db + 1][1], o[db + 1][2],
                                   o[db + 1][3], pa0, pa1, pa2, pa3,
                                   vb.z, vb.w);
        }
      }
      __syncthreads();
    }
  }

  // Final normalize & write out_local + natural-log lse_local
  if (dw == 0) {
    sm.s_invl[lane * 2 + 0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    sm.s_invl[lane * 2 + 1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  }
  __syncthreads();
  const float inv0 = sm.s_invl[lane * 2 + 0];
  const float inv1 = sm.s_invl[lane * 2 + 1];

  auto get_out_sub = [&](int sub) -> half* {
    return (q_is_ag_layout != 0 && peer_stride_bytes > 0)
               ? reinterpret_cast<half*>(static_cast<uint8_t*>(out_local) +
                                         static_cast<int64_t>(sub) *
                                             peer_stride_bytes)
               : (static_cast<half*>(out_local) +
                  static_cast<size_t>(sub) * q_sub_stride);
  };
  auto get_lse_sub = [&](int sub) -> float* {
    return (q_is_ag_layout != 0 && peer_stride_bytes > 0)
               ? reinterpret_cast<float*>(
                     reinterpret_cast<uint8_t*>(lse_local) +
                     static_cast<int64_t>(sub) * peer_stride_bytes)
               : (lse_local + static_cast<size_t>(sub) * num_tokens * 8u);
  };

  // Row g belongs to sub=0, qh=g; row g+8 belongs to sub=1, qh=g (when n_sub==2)
  half* out0 = get_out_sub(0) + (static_cast<size_t>(tok) * 8u + g) * 256u;
  half* out1 = (n_sub == 2)
                   ? (get_out_sub(1) + (static_cast<size_t>(tok) * 8u + g) * 256u)
                   : nullptr;
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    *reinterpret_cast<half2*>(out0 + d0) =
        __floats2half2_rn(o[db][0] * inv0, o[db][1] * inv0);
    if (out1 != nullptr) {
      *reinterpret_cast<half2*>(out1 + d0) =
          __floats2half2_rn(o[db][2] * inv1, o[db][3] * inv1);
    }
  }
  if (lse_local != nullptr && dw == 0 && t == 0) {
    get_lse_sub(0)[static_cast<size_t>(tok) * 8u + g] =
        (l0 > 0.0f) ? (m0 * kLn2 + logf(l0)) : kNegInf;
    if (n_sub == 2) {
      get_lse_sub(1)[static_cast<size_t>(tok) * 8u + g] =
          (l1 > 0.0f) ? (m1 * kLn2 + logf(l1)) : kNegInf;
    }
  }
}

}  // namespace

OnecatStatus try_launch_dcp_mqa_prefill_tc16_d256_sm75(
    const OnecatDcpTokenSparseMqaDesc* desc, int32_t dcp_size, int32_t n_sub,
    int32_t tk_stride, cudaStream_t cu_stream, bool* launched) {
  *launched = false;
  const bool bs_pow2 =
      (desc->block_size > 0) && ((desc->block_size & (desc->block_size - 1)) == 0);
  if (desc->num_tokens <= 8 || desc->head_dim != 256 || desc->num_q_heads != 8 ||
      desc->num_kv_heads != 1 || (n_sub != 1 && n_sub != 2) ||
      desc->kv_codec != ONECAT_KV_FP16 || !bs_pow2 ||
      ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) != 0u)) {
    return ONECAT_OK;
  }

  // Request 64 KiB SMEM carveout once per device so 2 CTAs/SM (53 KiB) fit.
  static std::atomic<uint32_t> s_carveout_mask{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    const uint32_t bit = 1u << (dev & 31);
    if ((s_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(
          reinterpret_cast<const void*>(dcp_mqa_prefill_tc16_d256_sm75_kernel),
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_carveout_mask.fetch_or(bit, std::memory_order_release);
    }
  }

  *launched = true;
  dcp_mqa_prefill_tc16_d256_sm75_kernel<<<static_cast<unsigned>(desc->num_tokens),
                                          128, 0, cu_stream>>>(
      static_cast<const half*>(desc->q),
      static_cast<const half*>(desc->k_cache),
      static_cast<const half*>(desc->v_cache), desc->block_table,
      desc->topk_tokens, desc->token_to_seq, desc->seq_lens,
      desc->query_positions, desc->out_local, desc->lse_local,
      desc->peer_stride_bytes, desc->num_tokens, desc->max_q_len, desc->top_k,
      tk_stride, desc->max_blocks_per_seq, desc->block_size, dcp_size,
      desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
      desc->q_is_ag_layout, desc->softmax_scale);
  return check_kernel_launch("dcp_mqa_prefill_tc16_d256_sm75");
}

}  // namespace onecat::sm75::dsa_detail
