// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: KDA chunked prefill on Volta (sm_70): the recurrence over the chunks on mma.m8n8k4. Prep kernel
// and forward are in kda_chunk_prefill.cuh.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.

#include "kernels/common/func_attr_once.hpp"
#include "kernels/ssm/chunk_wy_volta.cuh"
#include "kernels/ssm/kda_chunk_prefill.cuh"

namespace {

// ---- Recurrence over the chunks of one (head, V slice): mma.m8n8k4 fragments ----
//
// The chunk loop, the operand prefetch and the staging are in kda_chunk_recurrent_common.cuh; this policy
// holds what depends on the m8n8k4 fragment layouts. The channel gate is already inside the three operand
// tiles, so the only gate work left is the scale of the K rows of the register state by 2^G_last
// (GdnMma8x32::scale_rows) and there is no vn = vd * grev pass (unlike the GDN recurrence kernel,
// gdn_chunk_recurrent_sm70_kernel, whose fragment layouts this follows).
//
// Every product of two pairs takes three MMAs (hi*hi, hi*lo, lo*hi) into accumulators that start at zero;
// the FP32 sums are joined outside the tensor cores. u and vd are pairs as well, and so is the scaled
// state. Shared memory: 86656 bytes, index [0] of every tile the high halves and [1] the low ones.
struct VoltaMma {
  using TilePrefetch = onecat::kda_chunk::TilePrefetch;

  struct __align__(16) Smem {
    __half s_a[2][64][136];  // K~, then Q~, then Kg (136 = 128 + 8 halves of padding against bank conflicts)
    __half s_ap[2][64][72];  // A_bar, then P
    __half s_h[2][128][32];  // H_old scaled, [K][V slice]; the 32-column tiles are swizzled, see swz()
    __half s_v[2][64][32];   // V (exact in FP16: its low halves are 0), then u
    __half s_vd[2][64][32];  // vd
    float s_decay[128];      // 2^G_last of the chunk per K channel
    float warp_max[8][4];    // max |H| per warp and 8-column quad, input of slice_q_scale
  };

  // Bank swizzle of the 32-column tiles (s_h, s_v, s_vd): the column index of row `row` is XORed with
  // swz(row). A row is 64 bytes, so rows two apart share their banks; the B fragments read four consecutive
  // rows (vk = 0..3) with the same columns and met in a 2-way conflict. Toggling the 8-byte slot of bit 1 of
  // the row index separates rows 0 and 2 (and 1 and 3) inside a half warp. Bit 2 of the row index (constant
  // inside one B-fragment load) separates the rows 0 and 4 that the half2 stores of the accumulators (r_off 0
  // and 4) put on the same banks. Every access of these tiles goes through it; only the position of a column
  // changes, never a value or the order of a sum.
  __device__ __forceinline__ static int32_t swz(int32_t row) { return (((row >> 1) ^ (row >> 2)) & 1) << 2; }

  // Element (row, col) of a swizzled 32-column tile.
  template <class Half>
  __device__ __forceinline__ static Half* tile_at(Half (*tile)[32], int32_t row, int32_t col) {
    return &tile[row][col ^ swz(row)];
  }

  __device__ __forceinline__ static void stage_chunk_head(Smem& sm, const TilePrefetch& kt,
                                                          const SquarePrefetch& av) {
    stage_tile(sm.s_a[0], kt.hi);
    stage_tile(sm.s_a[1], kt.lo);
    stage_square(sm.s_ap[0], av.hi);
    stage_square(sm.s_ap[1], av.lo);
  }

  __device__ __forceinline__ static void stage_output(Smem& sm, const TilePrefetch& qt, const SquarePrefetch& pp) {
    stage_square(sm.s_ap[0], pp.hi);
    stage_square(sm.s_ap[1], pp.lo);
    stage_tile(sm.s_a[0], qt.hi);
    stage_tile(sm.s_a[1], qt.lo);
  }

  __device__ __forceinline__ static void stage_gate(Smem& sm, const TilePrefetch& kg) {
    stage_tile(sm.s_a[0], kg.hi);
    stage_tile(sm.s_a[1], kg.lo);
  }

  // V of the CTA's 32 columns for token row tid >> 2: two 8-byte halves, because the swizzle can swap them.
  __device__ __forceinline__ static void stage_v(Smem& sm, int32_t tid, const uint4& v) {
    const int32_t row = tid >> 2, col = (tid & 3) * 8, s = swz(row);
    *reinterpret_cast<uint2*>(&sm.s_v[0][row][col ^ s]) = make_uint2(v.x, v.y);
    *reinterpret_cast<uint2*>(&sm.s_v[0][row][(col + 4) ^ s]) = make_uint2(v.z, v.w);
    *reinterpret_cast<uint4*>(&sm.s_v[1][row][col]) = make_uint4(0u, 0u, 0u, 0u);
  }

  struct Lane {
    int32_t warp, lane, quad, mma_row, r_off, c_b, vn_col, vk, am, kb0, kb1, sb, sr0, sr2;
    __device__ Lane() {
      const int32_t tid = static_cast<int32_t>(threadIdx.x);
      warp = tid >> 5;
      lane = tid & 31;
      quad = (lane >> 2) & 3;
      mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
      r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
      c_b = quad * 8 + (lane & 2);
      vn_col = quad * 8 + ((lane & 16) ? 4 : 0);
      vk = lane & 3;
      am = (lane & 16) ? 4 : 0;
      kb0 = warp * 16 + am;
      kb1 = warp * 16 + 8 + am;
      sb = warp * 8;
      sr0 = sb + r_off;
      sr2 = sr0 + 2;
    }
  };

  // The 8 V columns of a quad share one dynamic scale; has_h: any quad of the CTA holds a non-zero state.
  struct Scales {
    float s_scale = 0.0f, inv_s_scale = 0.0f;
    bool has_h = false;
    __device__ __forceinline__ void compute(const float (*warp_max)[4], const Lane& l) {
      slice_q_scale(warp_max, l.quad, s_scale, inv_s_scale, has_h);
    }
  };

  // Two neighbouring values of a swizzled tile pair (s_h, s_v, s_vd) as pairs.
  template <int kRows>
  __device__ __forceinline__ static void put_values(__half (&tile)[2][kRows][32], int32_t row, int32_t col,
                                                    float a, float b) {
    float ah, al, bh, bl;
    split_pair(clamp_fp16(a), ah, al);
    split_pair(clamp_fp16(b), bh, bl);
    *reinterpret_cast<half2*>(tile_at(tile[0], row, col)) = __floats2half2_rn(ah, bh);
    *reinterpret_cast<half2*>(tile_at(tile[1], row, col)) = __floats2half2_rn(al, bl);
  }

  // The eight values of an accumulator at their places (rows r_e and r_o, columns c_b.. and c_b + 4..).
  template <int kRows>
  __device__ __forceinline__ static void put_acc(__half (&tile)[2][kRows][32], const GdnMma8x32& v, int32_t r_e,
                                                 int32_t r_o, int32_t c_b) {
    put_values(tile, r_e, c_b + 0, v.v0, v.v1);
    put_values(tile, r_o, c_b + 0, v.v2, v.v3);
    put_values(tile, r_e, c_b + 4, v.v4, v.v5);
    put_values(tile, r_o, c_b + 4, v.v6, v.v7);
  }

  __device__ __forceinline__ static void add(GdnMma8x32& a, const GdnMma8x32& b) {
    a.v0 += b.v0; a.v1 += b.v1; a.v2 += b.v2; a.v3 += b.v3;
    a.v4 += b.v4; a.v5 += b.v5; a.v6 += b.v6; a.v7 += b.v7;
  }

  // The three sums of a product of pairs: hi*hi in `m`, hi*lo and lo*hi in `x` and `y`.
  struct PairSums {
    GdnMma8x32 m, x, y;
    __device__ __forceinline__ void zero() {
      m.zero();
      x.zero();
      y.zero();
    }
    // m + (x + y) / 2^11.
    __device__ __forceinline__ GdnMma8x32 value() const {
      GdnMma8x32 low = x;
      add(low, y);
      low.scale(kLoInv);
      GdnMma8x32 v = m;
      add(v, low);
      return v;
    }
  };

  // State [V][K] of the slot: this thread holds K rows kr0 / kr2 of two 8-row tiles (h0, h1).
  struct State {
    GdnMma8x32 h0, h1;

    __device__ __forceinline__ void load(const float* st_head, int32_t col_start, const Lane& l) {
      auto load_h_tile = [&](GdnMma8x32& acc, int32_t kb) {
        const int32_t kr0 = kb + l.r_off, kr2 = kr0 + 2;
        auto rd = [&](int32_t kr, int32_t vc) -> float {
          return __ldg(st_head + static_cast<int64_t>(col_start + vc) * kHeadDim + kr);
        };
        acc.v0 = rd(kr0, l.c_b + 0); acc.v1 = rd(kr0, l.c_b + 1);
        acc.v2 = rd(kr2, l.c_b + 0); acc.v3 = rd(kr2, l.c_b + 1);
        acc.v4 = rd(kr0, l.c_b + 4); acc.v5 = rd(kr0, l.c_b + 5);
        acc.v6 = rd(kr2, l.c_b + 4); acc.v7 = rd(kr2, l.c_b + 5);
      };
      load_h_tile(h0, l.warp * 16);
      load_h_tile(h1, l.warp * 16 + 8);
    }

    __device__ __forceinline__ void store(float* st_head, int32_t col_start, const Lane& l) const {
      auto store_h_tile = [&](const GdnMma8x32& acc, int32_t kb) {
        const int32_t kr0 = kb + l.r_off, kr2 = kr0 + 2;
        auto wr = [&](int32_t kr, int32_t vc, float val) {
          st_head[static_cast<int64_t>(col_start + vc) * kHeadDim + kr] = val;
        };
        wr(kr0, l.c_b + 0, acc.v0); wr(kr0, l.c_b + 1, acc.v1);
        wr(kr2, l.c_b + 0, acc.v2); wr(kr2, l.c_b + 1, acc.v3);
        wr(kr0, l.c_b + 4, acc.v4); wr(kr0, l.c_b + 5, acc.v5);
        wr(kr2, l.c_b + 4, acc.v6); wr(kr2, l.c_b + 5, acc.v7);
      };
      store_h_tile(h0, l.warp * 16);
      store_h_tile(h1, l.warp * 16 + 8);
    }

    // Input of slice_q_scale for the next chunk.
    __device__ __forceinline__ void publish_max(Smem& sm, const Lane& l) const {
      const float qm = quad_reduce_max_abs(fmaxf(h0.max_abs(), h1.max_abs()));
      if ((l.lane & 19) == 0) {
        sm.warp_max[l.warp][l.quad] = qm;
      }
    }

    // H_old / s_scale as pairs into s_h.
    __device__ __forceinline__ void stage(Smem& sm, const Scales& sc, const Lane& l) const {
      GdnMma8x32 a = h0, b = h1;
      a.scale(sc.inv_s_scale);
      b.scale(sc.inv_s_scale);
      const int32_t r0 = l.warp * 16 + l.r_off;
      put_acc(sm.s_h, a, r0, r0 + 2, l.c_b);
      put_acc(sm.s_h, b, r0 + 8, r0 + 10, l.c_b);
    }

    __device__ __forceinline__ void decay_rows(const Smem& sm, const Lane& l) {
      const int32_t kr0 = l.warp * 16 + l.r_off;
      h0.scale_rows(sm.s_decay[kr0], sm.s_decay[kr0 + 2]);
      h1.scale_rows(sm.s_decay[kr0 + 8], sm.s_decay[kr0 + 10]);
    }
  };

  // Sum over the 128 K channels of A[rows of this warp][k] * H[k][cols], A = s_a and H = s_h as pairs; two
  // independent chains per sum.
  __device__ __forceinline__ static GdnMma8x32 times_state(const Smem& sm, const Lane& l) {
    PairSums s0, s1;
    s0.zero();
    s1.zero();
#pragma unroll
    for (int32_t k_off = 0; k_off < kHeadDim; k_off += 8) {
      const uint4 ah = *reinterpret_cast<const uint4*>(&sm.s_a[0][l.sb + l.mma_row][k_off]);
      const uint4 al = *reinterpret_cast<const uint4*>(&sm.s_a[1][l.sb + l.mma_row][k_off]);
      const uint2 bh0 = *reinterpret_cast<const uint2*>(tile_at(sm.s_h[0], k_off + l.vk, l.vn_col));
      const uint2 bh1 = *reinterpret_cast<const uint2*>(tile_at(sm.s_h[0], k_off + 4 + l.vk, l.vn_col));
      const uint2 bl0 = *reinterpret_cast<const uint2*>(tile_at(sm.s_h[1], k_off + l.vk, l.vn_col));
      const uint2 bl1 = *reinterpret_cast<const uint2*>(tile_at(sm.s_h[1], k_off + 4 + l.vk, l.vn_col));
      s0.m.mma_rr(ah.x, ah.y, bh0.x, bh0.y);
      s1.m.mma_rr(ah.z, ah.w, bh1.x, bh1.y);
      s0.x.mma_rr(ah.x, ah.y, bl0.x, bl0.y);
      s1.x.mma_rr(ah.z, ah.w, bl1.x, bl1.y);
      s0.y.mma_rr(al.x, al.y, bh0.x, bh0.y);
      s1.y.mma_rr(al.z, al.w, bh1.x, bh1.y);
    }
    add(s0.m, s1.m);
    add(s0.x, s1.x);
    add(s0.y, s1.y);
    return s0.value();
  }

  // Sum over the 64 tokens of P_or_Abar[rows of this warp][k] * rhs[k][cols], both as pairs.
  __device__ __forceinline__ static GdnMma8x32 times_chunk(const Smem& sm, const Lane& l,
                                                           const __half (&rhs)[2][64][32]) {
    PairSums s0, s1;
    s0.zero();
    s1.zero();
#pragma unroll
    for (int32_t k_off = 0; k_off < kChunk; k_off += 8) {
      const uint4 ah = *reinterpret_cast<const uint4*>(&sm.s_ap[0][l.sb + l.mma_row][k_off]);
      const uint4 al = *reinterpret_cast<const uint4*>(&sm.s_ap[1][l.sb + l.mma_row][k_off]);
      const uint2 bh0 = *reinterpret_cast<const uint2*>(tile_at(rhs[0], k_off + l.vk, l.vn_col));
      const uint2 bh1 = *reinterpret_cast<const uint2*>(tile_at(rhs[0], k_off + 4 + l.vk, l.vn_col));
      const uint2 bl0 = *reinterpret_cast<const uint2*>(tile_at(rhs[1], k_off + l.vk, l.vn_col));
      const uint2 bl1 = *reinterpret_cast<const uint2*>(tile_at(rhs[1], k_off + 4 + l.vk, l.vn_col));
      s0.m.mma_rr(ah.x, ah.y, bh0.x, bh0.y);
      s1.m.mma_rr(ah.z, ah.w, bh1.x, bh1.y);
      s0.x.mma_rr(ah.x, ah.y, bl0.x, bl0.y);
      s1.x.mma_rr(ah.z, ah.w, bl1.x, bl1.y);
      s0.y.mma_rr(al.x, al.y, bh0.x, bh0.y);
      s1.y.mma_rr(al.z, al.w, bh1.x, bh1.y);
    }
    add(s0.m, s1.m);
    add(s0.x, s1.x);
    add(s0.y, s1.y);
    return s0.value();
  }

  // u = V - s_scale (K~ H_old), in place in s_v. V is exact in FP16, so its high half is the value.
  __device__ __forceinline__ static void u_step(Smem& sm, const Scales& sc, const Lane& l) {
    const GdnMma8x32 kh = times_state(sm, l);
    const float2 v01 = __half22float2(*reinterpret_cast<const half2*>(tile_at(sm.s_v[0], l.sr0, l.c_b + 0)));
    const float2 v23 = __half22float2(*reinterpret_cast<const half2*>(tile_at(sm.s_v[0], l.sr2, l.c_b + 0)));
    const float2 v45 = __half22float2(*reinterpret_cast<const half2*>(tile_at(sm.s_v[0], l.sr0, l.c_b + 4)));
    const float2 v67 = __half22float2(*reinterpret_cast<const half2*>(tile_at(sm.s_v[0], l.sr2, l.c_b + 4)));
    GdnMma8x32 u;
    u.v0 = v01.x - sc.s_scale * kh.v0; u.v1 = v01.y - sc.s_scale * kh.v1;
    u.v2 = v23.x - sc.s_scale * kh.v2; u.v3 = v23.y - sc.s_scale * kh.v3;
    u.v4 = v45.x - sc.s_scale * kh.v4; u.v5 = v45.y - sc.s_scale * kh.v5;
    u.v6 = v67.x - sc.s_scale * kh.v6; u.v7 = v67.y - sc.s_scale * kh.v7;
    put_acc(sm.s_v, u, l.sr0, l.sr2, l.c_b);
  }

  using VdAcc = GdnMma8x32;

  __device__ __forceinline__ static VdAcc vd_step(const Smem& sm, const Lane& l, const SquarePrefetch&) {
    return times_chunk(sm, l, sm.s_v);
  }

  __device__ __forceinline__ static void vd_store(Smem& sm, const VdAcc& vd, const Lane& l) {
    put_acc(sm.s_vd, vd, l.sr0, l.sr2, l.c_b);
  }

  using OAcc = GdnMma8x32;

  // O = s_scale (Q~ H_old) + P vd.
  __device__ __forceinline__ static OAcc o_step(const Smem& sm, const Scales& sc, const Lane& l,
                                                const TilePrefetch&) {
    OAcc o;
    o.zero();
    if (sc.has_h) {
      o = times_state(sm, l);
      o.scale(sc.s_scale);
    }
    add(o, times_chunk(sm, l, sm.s_vd));
    return o;
  }

  __device__ __forceinline__ static void emit_output(const OAcc& o, float* output, int32_t num_heads, int32_t head,
                                                     int32_t col_start, int32_t left, const Lane& l) {
    auto emit_o2 = [&](int32_t sr, int32_t cb_off, float v0, float v1) {
      __stcs(reinterpret_cast<float2*>(output + (static_cast<int64_t>(left + sr) * num_heads + head) * kHeadDim +
                                       col_start + cb_off),
             make_float2(v0, v1));
    };
    emit_o2(l.sr0, l.c_b + 0, o.v0, o.v1);
    emit_o2(l.sr2, l.c_b + 0, o.v2, o.v3);
    emit_o2(l.sr0, l.c_b + 4, o.v4, o.v5);
    emit_o2(l.sr2, l.c_b + 4, o.v6, o.v7);
  }

  // H += Kg^T vd (MMA_884_CR: Kg, in s_a, is read without a transpose). The product is summed from zero
  // and added to the decayed state in FP32.
  __device__ __forceinline__ static void update_state(const Smem& sm, State& state, const Lane& l) {
    PairSums s0, s1;
    s0.zero();
    s1.zero();
#pragma unroll
    for (int32_t k_off = 0; k_off < kChunk; k_off += 4) {
      const uint2 vh = *reinterpret_cast<const uint2*>(tile_at(sm.s_vd[0], k_off + l.vk, l.vn_col));
      const uint2 vl = *reinterpret_cast<const uint2*>(tile_at(sm.s_vd[1], k_off + l.vk, l.vn_col));
      const uint2 kh0 = *reinterpret_cast<const uint2*>(&sm.s_a[0][k_off + l.vk][l.kb0]);
      const uint2 kh1 = *reinterpret_cast<const uint2*>(&sm.s_a[0][k_off + l.vk][l.kb1]);
      const uint2 kl0 = *reinterpret_cast<const uint2*>(&sm.s_a[1][k_off + l.vk][l.kb0]);
      const uint2 kl1 = *reinterpret_cast<const uint2*>(&sm.s_a[1][k_off + l.vk][l.kb1]);
      s0.m.mma_cr(kh0.x, kh0.y, vh.x, vh.y);
      s1.m.mma_cr(kh1.x, kh1.y, vh.x, vh.y);
      s0.x.mma_cr(kh0.x, kh0.y, vl.x, vl.y);
      s1.x.mma_cr(kh1.x, kh1.y, vl.x, vl.y);
      s0.y.mma_cr(kl0.x, kl0.y, vh.x, vh.y);
      s1.y.mma_cr(kl1.x, kl1.y, vh.x, vh.y);
    }
    add(state.h0, s0.value());
    add(state.h1, s1.value());
  }
};

// Volta allows 96 KiB per block with the opt-in, static and dynamic together.
constexpr size_t kMaxVoltaSmemBytes = 96u * 1024u;
static_assert(sizeof(VoltaMma::Smem) <= kMaxVoltaSmemBytes,
              "the recurrence must fit the shared memory of a Volta block");

__global__ __launch_bounds__(kRecThreads, 1) void kda_chunk_recurrent_kernel(const RecurrentArgs args) {
  extern __shared__ __align__(16) char raw_smem[];
  run_recurrence<VoltaMma>(args, *reinterpret_cast<VoltaMma::Smem*>(raw_smem));
}

OnecatStatus launch_recurrence(const RecurrentArgs& args, dim3 grid, cudaStream_t stream, int device) {
  static onecat::sm70::FuncAttrOnce smem_limit;
  const OnecatStatus st = smem_limit.ensure_dynamic_smem(
      reinterpret_cast<const void*>(kda_chunk_recurrent_kernel), device,
      static_cast<int>(sizeof(VoltaMma::Smem)), "onecat_kda_chunk_prefill_forward");
  if (st != ONECAT_OK) {
    return st;
  }
  kda_chunk_recurrent_kernel<<<grid, kRecThreads, sizeof(VoltaMma::Smem), stream>>>(args);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_kda_chunk_prefill_forward");
}

}  // namespace

extern "C" int32_t onecat_kda_chunk_prefill_available(void) { return 1; }
