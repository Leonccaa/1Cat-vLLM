// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: Turing (sm_75) tensor-core prefill of the
// latent MLA attention over the per-64-group INT8 cache (mma.m16n8k8).
// Work split: `mla_latent_int8_tc.cuh` (csrc/core); fragment layouts:
// `common/sm75_mma.cuh` (g = lane >> 2, t = lane & 3).
//
// The keys never pass through shared memory. The order of the latent columns
// inside a k-step is free as long as Q and K agree, so k-step s of the warp's
// slice takes the columns 16 c' + 2 s + {0, 1} for c' = 0..3: lane (g, t) then
// needs exactly the 16 consecutive codes 16 t .. 16 t + 15 of key g, which is
// the lane's own 16-byte load. Dequantised, register s of that load is the QK
// B fragment of k-step s. Its transpose (movmatrix) is the PV B fragment of
// output tile s, columns 16 (n >> 1) + 2 s + (n & 1) for n = 0..7, so the C
// fragment of that tile holds output columns 16 t + 2 s + {0, 1}.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "kernels/attention/mla_latent_int8_switch.cuh"

#include "kernels/common/sm75_mma.cuh"

namespace onecat::mla_detail {
namespace {

using onecat::sm75::ldmatrix_x4;
using onecat::sm75::movmatrix_trans_b16;
using onecat::sm75::smem_u32_addr;
using onecat::sm75::mma_m16n8k8_f16_f32;

constexpr int kPld = kTcKeys + 8;  // probability row stride (16-byte rows)
using Smem = TcSmem<kPld, 1, 0>;
constexpr float kLog2e = 1.4426950408889634f;

// Column of key `key` in partial-score row `row`: the stores of a half-warp
// (rows r .. r + 3, eight columns) land on distinct banks.
struct TuringScoreCol {
  __device__ __forceinline__ int operator()(int row, int key) const {
    return key ^ (8 * ((row >> 1) & 1));
  }
};

__global__ __launch_bounds__(kTcThreads, 2) void mla_latent_int8_tc_sm75_kernel(
    const MlaLatentTcArgs a) {
  extern __shared__ __align__(16) unsigned char dsm[];
  __shared__ int32_t s_count[kTcSeg / 32];
  __shared__ float s_alpha[kTcHeads];
  __shared__ float s_l[kTcHeads];

  const int32_t head_groups = (a.num_heads + kTcHeads - 1) / kTcHeads;
  const int32_t tok = static_cast<int32_t>(blockIdx.x) / head_groups;
  const int32_t h0 =
      (static_cast<int32_t>(blockIdx.x) - tok * head_groups) * kTcHeads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const TuringScoreCol scol;

  float* s_scores = reinterpret_cast<float*>(dsm + Smem::kScores);
  __half* s_p = reinterpret_cast<__half*>(dsm + Smem::kProbs);
  int32_t* s_rows = reinterpret_cast<int32_t*>(dsm + Smem::kRows);

  // A fragments of Q in the permuted column order: register s of row g holds
  // columns 16 t + 2 s, + 1 of the slice (a0), likewise row g + 8 (a1).
  uint32_t qa[16];
  {
    const int64_t row0 = static_cast<int64_t>(tok) * a.num_heads + h0 + g;
    const uint4* q0 = reinterpret_cast<const uint4*>(
        a.q + row0 * kTcDim + warp * kTcSlice + 16 * t);
    const uint4* q8 = q0 + 8 * kTcDim / 8;
    const bool v0 = h0 + g < a.num_heads, v8 = h0 + g + 8 < a.num_heads;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 r0 = v0 ? __ldg(q0 + h) : zero;
      const uint4 r8 = v8 ? __ldg(q8 + h) : zero;
      const uint32_t w0[4] = {r0.x, r0.y, r0.z, r0.w};
      const uint32_t w8[4] = {r8.x, r8.y, r8.z, r8.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        qa[2 * (4 * h + i)] = w0[i];
        qa[2 * (4 * h + i) + 1] = w8[i];
      }
    }
  }

  float o[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  const float scale_log2 = a.softmax_scale * kLog2e;
  const TcToken tk = tc_token(a, tok);
  TcSliceRegs<kTcKeys / 8> regs;

  for (int32_t base = 0; base < a.topk; base += kTcSeg) {
    const int32_t n = tc_compact_segment<kTcThreads>(a, tk, base, s_rows, s_count);
    if (n > 0) tc_load_slice(a, s_rows, 0, min(kTcKeys, n), warp, 0, lane, regs);
    for (int32_t first = 0; first < n; first += kTcKeys) {
      const int32_t count = min(kTcKeys, n - first);
      // Key tile j (keys 8 j + g): register s is the B fragment of k-step s.
      uint32_t kb[kTcKeys / 8][8];
#pragma unroll
      for (int j = 0; j < kTcKeys / 8; ++j) {
        const uint4 lo = dequant_i8x8_fast(
            make_uint2(regs.codes[j].x, regs.codes[j].y), regs.scale[j]);
        const uint4 hi = dequant_i8x8_fast(
            make_uint2(regs.codes[j].z, regs.codes[j].w), regs.scale[j]);
        kb[j][0] = lo.x;
        kb[j][1] = lo.y;
        kb[j][2] = lo.z;
        kb[j][3] = lo.w;
        kb[j][4] = hi.x;
        kb[j][5] = hi.y;
        kb[j][6] = hi.z;
        kb[j][7] = hi.w;
      }
      if (first + kTcKeys < n) {
        tc_load_slice(a, s_rows, first + kTcKeys,
                      min(kTcKeys, n - first - kTcKeys), warp, 0, lane, regs);
      }

      // Partial scores over the warp's slice: 16 heads x 16 keys.
      float* mine = s_scores + warp * kTcHeads * kTcKeys;
#pragma unroll
      for (int j = 0; j < kTcKeys / 8; ++j) {
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          mma_m16n8k8_f16_f32(sc[0], sc[1], sc[2], sc[3], qa[2 * s],
                              qa[2 * s + 1], kb[j][s]);
        }
        const int c = 8 * j + 2 * t;
        *reinterpret_cast<float2*>(mine + g * kTcKeys + scol(g, c)) =
            make_float2(sc[0], sc[1]);
        *reinterpret_cast<float2*>(mine + (g + 8) * kTcKeys + scol(g + 8, c)) =
            make_float2(sc[2], sc[3]);
      }
      __syncthreads();
      tc_softmax_chunk<kPld>(s_scores, s_p, s_alpha, warp, lane, count,
                             scale_log2, scol, m, l);
      __syncthreads();

      // Rescale O only when a running max moved (alpha 1 elsewhere: exact).
      const float al0 = s_alpha[g], al8 = s_alpha[g + 8];
      if (__any_sync(0xFFFFFFFFu, al0 != 1.0f || al8 != 1.0f)) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o[nt][0] *= al0;
          o[nt][1] *= al0;
          o[nt][2] *= al8;
          o[nt][3] *= al8;
        }
      }
      // O[:, slice] += P V[:, slice]: k-step e = key tile e.
      const uint4 p4 = ldmatrix_x4(smem_u32_addr(
          s_p + ((lane & 7) + 8 * ((lane >> 3) & 1)) * kPld + 8 * (lane >> 4)));
      const uint32_t pa[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
      for (int e = 0; e < kTcKeys / 8; ++e) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          mma_m16n8k8_f16_f32(o[s][0], o[s][1], o[s][2], o[s][3], pa[2 * e],
                              pa[2 * e + 1], movmatrix_trans_b16(kb[e][s]));
        }
      }
    }
  }

  tc_publish_sum(l, s_l, warp, lane);
  __syncthreads();
  const float l0 = s_l[g], l8 = s_l[g + 8];
  const float inv0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
  const float inv8 = (l8 > 0.0f) ? 1.0f / l8 : 0.0f;
  __half* dst0 = a.out + (static_cast<int64_t>(tok) * a.num_heads + h0 + g) *
                             kTcDim + warp * kTcSlice + 16 * t;
  __half* dst8 = dst0 + 8 * kTcDim;
  const bool w0 = h0 + g < a.num_heads, w8 = h0 + g + 8 < a.num_heads;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (w0) {
      *reinterpret_cast<half2*>(dst0 + 2 * s) =
          __floats2half2_rn(o[s][0] * inv0, o[s][1] * inv0);
    }
    if (w8) {
      *reinterpret_cast<half2*>(dst8 + 2 * s) =
          __floats2half2_rn(o[s][2] * inv8, o[s][3] * inv8);
    }
  }
}

}  // namespace

OnecatStatus mla_latent_int8_tc_launch(const MlaLatentTcArgs& args, int dev,
                                       cudaStream_t stream) {
  // Below the 48 KiB a kernel may request without raising its limit, on every device.
  static_assert(Smem::kBytes <= 48 * 1024);
  (void)dev;
  const int32_t head_groups = (args.num_heads + kTcHeads - 1) / kTcHeads;
  const unsigned grid = static_cast<unsigned>(args.num_tokens) *
                        static_cast<unsigned>(head_groups);
  mla_latent_int8_tc_sm75_kernel<<<grid, kTcThreads, Smem::kBytes, stream>>>(
      args);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_latent_int8(tc sm75)");
}

}  // namespace onecat::mla_detail

extern "C" OnecatStatus onecat_attn_mla_latent_int8(
    OnecatSession sess, const OnecatMlaLatentInt8Desc* desc,
    OnecatStream stream) {
  return onecat::mla_detail::v41_mla_latent_int8_dispatch(
      sess, desc, stream, onecat::mla_detail::v41_mla_latent_int8_switched);
}
