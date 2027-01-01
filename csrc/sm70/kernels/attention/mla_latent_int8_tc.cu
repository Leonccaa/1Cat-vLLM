// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: Volta (sm_70) tensor-core kernel of the
// latent MLA attention over the per-64-group INT8 cache (mma.m8n8k4). Layout
// and work split: `mla_latent_int8_tc.cuh`.
//
// Quad-pair arrangement (both products): quad-pair qp computes the 8 x 8 block
// rows 8 (qp & 1) .. +7, columns 8 (qp >> 1) .. +7 of a 16 x 16 tile, so A
// (heads) and B are each held by two quad-pairs. Lane coordinates:
//   A row  = in_quad + 8 (qp & 1),   in_quad = (lane & 3) | ((lane & 16) >> 2)
//   C rows = c_row, c_row + 2,       c_row = (lane & 1) + ((lane & 16) >> 2) + 8 (qp & 1)
//   C cols = c_col + {0, 1, 4, 5},   c_col = (lane & 2) + 8 (qp >> 1)
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "kernels/attention/mla_dcp_int8_common.cuh"
#include "kernels/attention/mla_latent_int8_tc.cuh"

namespace onecat::mla_detail {
namespace {

// Dequantises the slice into the FP16 tile [kTcKeys][64]; `swz(key, unit)`
// maps the 16-byte unit of a key row (the architecture's bank swizzle). An
// 8-lane store phase covers keys 2j and 2j + 1: the first store writes the
// lane's unit of even (swizzled) parity for the even key and of odd parity for
// the odd key, so the two keys never share a bank.
template <int kBlocks, typename Swizzle>
static __device__ __forceinline__ void tc_store_slice(
    const TcSliceRegs<kBlocks>& r, __half* tile, int key0, int lane,
    Swizzle swz) {
#pragma unroll
  for (int i = 0; i < kBlocks; ++i) {
    const int key = key0 + (lane >> 2) + 8 * i;
    const int unit_lo = swz(key, 2 * (lane & 3));
    const int unit_hi = swz(key, 2 * (lane & 3) + 1);
    const uint4 lo =
        dequant_i8x8_fast(make_uint2(r.codes[i].x, r.codes[i].y), r.scale[i]);
    const uint4 hi =
        dequant_i8x8_fast(make_uint2(r.codes[i].z, r.codes[i].w), r.scale[i]);
    const bool lo_first = ((unit_lo ^ key) & 1) == 0;
    __half* row = tile + key * kTcSlice;
    *reinterpret_cast<uint4*>(row + (lo_first ? unit_lo : unit_hi) * 8) =
        lo_first ? lo : hi;
    *reinterpret_cast<uint4*>(row + (lo_first ? unit_hi : unit_lo) * 8) =
        lo_first ? hi : lo;
  }
}

constexpr int kPld = kTcKeys + 4;  // probability row stride (LDS.64 conflict-free)
// Head groups per CTA. With two, warps w and w + 8 own the same slice and share
// its key tile (each dequantises half of the chunk's keys), which halves loads
// and dequantisation per MMA; the tile is then double-buffered, so the CTA
// barriers of a chunk also free the buffer of the chunk before it. Either
// variant runs kCtasPerSm CTAs per SM. A CTA of one group is the shorter one,
// a CTA of two serves more heads per time: the launcher takes one group while
// that grid is one wave of the device, and always for at most 16 heads
// (tests/bench_mla_latent_tc.cu, "one against two head groups per CTA": one
// group is the faster one up to and at the grid of one CTA per SM, two from
// the next CTA on).
constexpr int kCtasPerSm = 1;
template <int kGroups>
struct VoltaCta {
  static constexpr int kThreads = kGroups * kTcThreads;
  static constexpr int kHeads = kGroups * kTcHeads;
  using Smem = TcSmem<kPld, kGroups, kGroups>;
};
constexpr float kLog2e = 1.4426950408889634f;

// 16-byte unit of key row `key` in the warp tile: the QK reads (keys
// {0..3, 8..11} per half-warp) and the PV reads (4 keys x 2 units) hit
// distinct banks.
struct VoltaSwizzle {
  __device__ __forceinline__ int operator()(int key, int unit) const {
    return unit ^ (((key & 3) << 1) | ((key >> 3) & 1));
  }
};

// Column of key `key` in partial-score row `row`: the stores of a half-warp
// (rows r and r + 8, columns {0..3, 8..11}) land on distinct banks.
struct VoltaScoreCol {
  __device__ __forceinline__ int operator()(int row, int key) const {
    return key ^ (4 * ((row >> 3) & 1));
  }
};

// Waits for both warps of slice `slice` (named barrier 1 + slice, 64 threads).
__device__ __forceinline__ void pair_sync(int slice) {
  asm volatile("bar.sync %0, 64;" : : "r"(1 + slice) : "memory");
}

// With `kSplit` the grid is (tokens x head groups of a CTA, parts) and the CTA runs one part of the
// token's list; the CTA that joins the last parts writes the output.
template <int kGroups, bool kSplit>
__global__ __launch_bounds__(VoltaCta<kGroups>::kThreads, kCtasPerSm) void
mla_latent_int8_tc_kernel(const MlaLatentTcArgs a, const MlaLatentTcPartials p) {
  using Cta = VoltaCta<kGroups>;
  using Smem = typename Cta::Smem;
  extern __shared__ __align__(16) unsigned char dsm[];
  __shared__ int32_t s_count[kTcSeg / 32];
  __shared__ float s_alpha[kGroups * kTcHeads];
  __shared__ float s_l[kGroups * kTcHeads];

  const int32_t cta_groups = (a.num_heads + Cta::kHeads - 1) / Cta::kHeads;
  const int32_t tok = static_cast<int32_t>(blockIdx.x) / cta_groups;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int group = (kGroups == 1) ? 0 : warp / kTcWarps;
  const int slice = (kGroups == 1) ? warp : warp % kTcWarps;
  const int32_t h0 =
      (static_cast<int32_t>(blockIdx.x) - tok * cta_groups) * Cta::kHeads +
      group * kTcHeads;
  const int32_t part = kSplit ? static_cast<int32_t>(blockIdx.y) : 0;
  const VoltaSwizzle swz;
  const VoltaScoreCol scol;

  __half* tiles = reinterpret_cast<__half*>(dsm + Smem::kTiles) +
                  slice * kTcKeys * kTcSlice;
  constexpr int kBufStride = kTcWarps * kTcKeys * kTcSlice;
  float* s_scores = reinterpret_cast<float*>(dsm + Smem::kScores);
  __half* s_p = reinterpret_cast<__half*>(dsm + Smem::kProbs);
  int32_t* s_rows = reinterpret_cast<int32_t*>(dsm + Smem::kRows);

  const int qp = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int a_row = in_quad + 8 * (qp & 1);
  const int c_row = (lane & 1) + ((lane & 16) >> 2) + 8 * (qp & 1);
  const int c_col = (lane & 2) + 8 * (qp >> 1);

  TcToken t;
  int32_t key_begin = 0, key_end = a.topk, used = 1;
  if constexpr (kSplit) {
    t = tc_token(a, tok);
    if (!tc_part_range<Cta::kThreads>(a, t, p, part, used, key_begin, key_end)) return;
  }

  // A fragments of Q: row a_row, columns 64 warp + 4 s .. +3 for s = 0..15.
  uint32_t qa[32];
  {
    const int32_t h = h0 + a_row;
    const uint2* src = reinterpret_cast<const uint2*>(
        a.q + (static_cast<int64_t>(tok) * a.num_heads + h) * kTcDim +
        slice * kTcSlice);
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const uint2 v = (h < a.num_heads) ? __ldg(src + s) : make_uint2(0u, 0u);
      qa[2 * s] = v.x;
      qa[2 * s + 1] = v.y;
    }
  }

  float o[4][8];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) o[dt][i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  const float scale_log2 = a.softmax_scale * kLog2e;
  if constexpr (!kSplit) t = tc_token(a, tok);
  TcSliceRegs<2 / kGroups> regs;
  const int key0 = 8 * group;  // the warp's share of each chunk's keys
  int buf = 0;

  for (int32_t base = key_begin; base < key_end; base += kTcSeg) {
    const int32_t n =
        tc_compact_segment<Cta::kThreads>(a, t, base, key_end, s_rows, s_count);
    if (n > 0) {
      tc_load_slice(a, s_rows, 0, min(kTcKeys, n), slice, key0, lane, regs);
    }
    for (int32_t first = 0; first < n; first += kTcKeys) {
      const int32_t count = min(kTcKeys, n - first);
      __half* tile = tiles + buf * kBufStride;
      if constexpr (kGroups == 2) {
        buf ^= 1;
      } else {
        // One tile buffer: the previous chunk's reads of it end before this store.
        __syncwarp();
      }
      tc_store_slice(regs, tile, key0, lane, swz);
      if constexpr (kGroups == 2) {
        pair_sync(slice);
      } else {
        __syncwarp();
      }
      if (first + kTcKeys < n) {
        tc_load_slice(a, s_rows, first + kTcKeys,
                      min(kTcKeys, n - first - kTcKeys), slice, key0, lane,
                      regs);
      }

      // Partial scores over the warp's slice: 16 heads x 16 keys.
      float sc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) sc[i] = 0.0f;
      {
        const int key = in_quad + 8 * (qp >> 1);
        const __half* krow = tile + key * kTcSlice;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
          const uint2 b = *reinterpret_cast<const uint2*>(
              krow + swz(key, s >> 1) * 8 + (s & 1) * 4);
          mla_mma_m8n8k4_rc(sc, qa[2 * s], qa[2 * s + 1], b.x, b.y);
        }
      }
      float* mine = s_scores + warp * kTcHeads * kTcKeys;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r0 = c_row + 2 * half;
        float* row = mine + r0 * kTcKeys;
        *reinterpret_cast<float2*>(row + scol(r0, c_col)) =
            make_float2(sc[2 * half], sc[2 * half + 1]);
        *reinterpret_cast<float2*>(row + scol(r0, c_col + 4)) =
            make_float2(sc[2 * half + 4], sc[2 * half + 5]);
      }
      __syncthreads();
      tc_softmax_chunk<kPld>(s_scores, s_p, s_alpha, warp, lane, count,
                             scale_log2, scol, m, l);
      __syncthreads();

      const float al0 = s_alpha[group * kTcHeads + c_row];
      const float al2 = s_alpha[group * kTcHeads + c_row + 2];
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        o[dt][0] *= al0;
        o[dt][1] *= al0;
        o[dt][4] *= al0;
        o[dt][5] *= al0;
        o[dt][2] *= al2;
        o[dt][3] *= al2;
        o[dt][6] *= al2;
        o[dt][7] *= al2;
      }
      // O[:, slice] += P V[:, slice] over 4 keys per step.
#pragma unroll
      for (int ks = 0; ks < kTcKeys / 4; ++ks) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(
                s_p + (group * kTcHeads + a_row) * kPld + 4 * ks);
        const int key = 4 * ks + (lane & 3);
        const __half* vrow = tile + key * kTcSlice;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
          const int col = 16 * dt + 8 * (qp >> 1) + 4 * (lane >> 4);
          const uint2 b = *reinterpret_cast<const uint2*>(
              vrow + swz(key, col >> 3) * 8 + (col & 7));
          mla_mma_m8n8k4_rr(o[dt], pa.x, pa.y, b.x, b.y);
        }
      }
    }
  }

  if constexpr (kSplit) {
    static_assert(kGroups == 1);
    if (!tc_join_parts(
            p, static_cast<int32_t>(blockIdx.x), part, used, warp, lane, m, l, s_scores,
            [&](int i) -> float& { return o[i >> 3][i & 7]; },
            [&](int i) { return c_row + (i & 2); })) {
      return;
    }
  }
  tc_publish_sum(l, s_l, warp, lane);
  __syncthreads();
  const float l0 = s_l[group * kTcHeads + c_row];
  const float l2 = s_l[group * kTcHeads + c_row + 2];
  const float inv0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
  const float inv2 = (l2 > 0.0f) ? 1.0f / l2 : 0.0f;
  __half* dst0 = a.out + (static_cast<int64_t>(tok) * a.num_heads + h0 + c_row) *
                             kTcDim + slice * kTcSlice + c_col;
  __half* dst2 = dst0 + 2 * kTcDim;
  const bool w0 = h0 + c_row < a.num_heads;
  const bool w2 = h0 + c_row + 2 < a.num_heads;
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    if (w0) {
      *reinterpret_cast<half2*>(dst0 + 16 * dt) =
          __floats2half2_rn(o[dt][0] * inv0, o[dt][1] * inv0);
      *reinterpret_cast<half2*>(dst0 + 16 * dt + 4) =
          __floats2half2_rn(o[dt][4] * inv0, o[dt][5] * inv0);
    }
    if (w2) {
      *reinterpret_cast<half2*>(dst2 + 16 * dt) =
          __floats2half2_rn(o[dt][2] * inv2, o[dt][3] * inv2);
      *reinterpret_cast<half2*>(dst2 + 16 * dt + 4) =
          __floats2half2_rn(o[dt][6] * inv2, o[dt][7] * inv2);
    }
  }
}

template <int kGroups, bool kSplit>
OnecatStatus launch_with_groups(const MlaLatentTcArgs& args,
                                const MlaLatentTcPartials& partials, int dev,
                                cudaStream_t stream) {
  using Cta = VoltaCta<kGroups>;
  static std::atomic<uint32_t> smem_set{0u};
  mla_ensure_max_smem(mla_latent_int8_tc_kernel<kGroups, kSplit>, smem_set, 1u << (dev & 31),
                      static_cast<int>(Cta::Smem::kBytes));
  const int32_t cta_groups = (args.num_heads + Cta::kHeads - 1) / Cta::kHeads;
  const unsigned grid = static_cast<unsigned>(args.num_tokens) *
                        static_cast<unsigned>(cta_groups);
  const dim3 dims(grid, kSplit ? static_cast<unsigned>(partials.parts) : 1u);
  mla_latent_int8_tc_kernel<kGroups, kSplit>
      <<<dims, Cta::kThreads, Cta::Smem::kBytes, stream>>>(args, partials);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_latent_int8(tc)");
}

}  // namespace

OnecatStatus mla_latent_int8_tc_launch_groups(const MlaLatentTcArgs& args,
                                              int head_groups, int dev,
                                              cudaStream_t stream) {
  const MlaLatentTcPartials none{};
  if (head_groups == 1) return launch_with_groups<1, false>(args, none, dev, stream);
  if (head_groups == 2) return launch_with_groups<2, false>(args, none, dev, stream);
  onecat::detail::set_last_error(
      "onecat_attn_mla_latent_int8(tc): head groups per CTA must be 1 or 2");
  return ONECAT_ERR_INVALID_ARG;
}

OnecatStatus mla_latent_int8_tc_launch(const MlaLatentTcArgs& args, int dev,
                                       cudaStream_t stream) {
  int32_t sm_count = 0;
  const OnecatStatus st = onecat::detail::device_sm_count(dev, &sm_count);
  if (st != ONECAT_OK) return st;
  // One group per CTA while that grid is one wave (kCtasPerSm CTAs on every SM, the grid of
  // exactly one wave included), two beyond it; a batch of at most one group of heads has no
  // second group to pair.
  const int64_t one_group_ctas = static_cast<int64_t>(args.num_tokens) *
                                 ((args.num_heads + kTcHeads - 1) / kTcHeads);
  const bool paired = args.num_heads > kTcHeads &&
                      one_group_ctas > static_cast<int64_t>(kCtasPerSm) * sm_count;
  return mla_latent_int8_tc_launch_groups(args, paired ? 2 : 1, dev, stream);
}

// A CTA has an SM of its own, so the parts of a call run at once while tokens x head groups x parts
// stay within the SMs, and one CTA more costs the time of a whole part. The count keeps a call of
// kWaveTokens tokens within one wave; five parts at least, which stay ahead of fewer parts in two or
// three waves (tests/bench_mla_latent_tc.cu, 80 SMs, 16 to 128 heads).
int32_t mla_latent_int8_tc_max_parts(int32_t heads, int32_t sm_count) {
  constexpr int32_t kWaveTokens = 4, kFewestParts = 5;
  const int32_t head_groups = static_cast<int32_t>(tc_head_groups(heads));
  return max(kFewestParts, min(kTcMaxParts, sm_count / (kWaveTokens * head_groups)));
}

// One CTA per SM: a CTA more than a multiple of the SMs waits for another whole round.
int32_t mla_latent_int8_tc_waves(int32_t ctas, int32_t sm_count) {
  return 4 * ((ctas + sm_count - 1) / sm_count);
}

// One head group per CTA: a list of one part runs in one CTA beside CTAs without keys, where a
// second head group would only double its time.
OnecatStatus mla_latent_int8_tc_split_launch(const MlaLatentTcArgs& args,
                                             const MlaLatentTcPartials& partials, int dev,
                                             cudaStream_t stream) {
  int32_t sm_count = 0;
  const OnecatStatus st = onecat::detail::device_sm_count(dev, &sm_count);
  if (st != ONECAT_OK) return st;
  MlaLatentTcPartials p = partials;
  p.parts_of = tc_parts_of(p.parts, args.num_heads, sm_count);
  return launch_with_groups<1, true>(args, p, dev, stream);
}

}  // namespace onecat::mla_detail
