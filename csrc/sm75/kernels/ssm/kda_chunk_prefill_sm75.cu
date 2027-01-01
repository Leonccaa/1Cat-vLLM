// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: KDA chunk recurrence on Turing (sm_75), mma.sync.m16n8k8 + ldmatrix.
//
// The chunk loop, prefetch, windows and operand pairs are those of kda_chunk_recurrent_common.cuh (the
// Volta kernel in sm70 runs the same loop); this policy maps the four products onto the
// m16n8k8 fragments of Turing, whose tensor cores run at full rate where the 8x8x4 MMA of Volta does not.
//
// Mapping (8 warps, the 64 x 32 output tiles of u, vd and O are 4 x 4 tiles of 16 x 8):
//   u, vd, O   M = tokens, N = V columns: warp w owns token rows 16 (w & 3) .. +16 and the two
//              n-tiles 2 (w >> 2), 2 (w >> 2) + 1. A (K~, Q~, A_bar, P) comes from ldmatrix of the
//              row-major tile, B (H_old, u, vd: [k][n] in shared memory) from ldmatrix.trans.
//   H update   M = K channels, N = V columns, reduction over the 64 tokens: warp w owns the 16 K rows
//              16 w .. +16 and all four n-tiles, so the state stays in 16 registers of the lane. A is
//              Kg^T (ldmatrix.trans of the [token][k] tile Kg), B = vd (ldmatrix.trans).
// An 8-column n-tile is one dynamic-scale group of slice_q_scale, as the quad of the Volta kernel.
//
// Operand pairs: every product takes the three MMAs hi*hi, hi*lo and lo*hi into sums that start at zero and
// are joined in FP32, as in the Volta kernel.
//
// Shared memory (62080 of the 65536 bytes of a Turing block): the pairs of a whole 64 x 128 tile next to
// the other operands do not fit, so shared memory holds two 64 x 64 pair tiles, `s_a` and `s_ap`, and the
// state (s_h) and one right-hand side (s_v: V, then u, then vd). What each step holds in the two tiles:
//   u      s_a, s_ap = the two K halves of K~
//   vd     s_ap      = A_bar (staged once K~ is consumed)
//   O      s_ap      = P, s_a = K half 0 of Q~; then s_ap = K half 1 of Q~
//   H      s_a, s_ap = the two K halves of Kg: warps 0..3 own rows of half 0, warps 4..7 of half 1
// The two stagings inside a step cost a barrier each more than Volta's schedule (nine per chunk).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.

#include "kernels/common/sm75_mma.cuh"
#include "kernels/ssm/kda_chunk_prefill.cuh"

#include <atomic>
#include <mutex>

namespace {

using onecat::sm75::smem_u32_addr;

// The fragment helpers of sm75_mma.cuh on the four-word arrays this kernel carries.
__device__ __forceinline__ void mma_acc(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  onecat::sm75::mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], a0, a1, b0);
}

template <bool Transpose = false>
__device__ __forceinline__ void load4(uint32_t (&r)[4], const void* smem_row_ptr) {
  const uint4 v = onecat::sm75::ldmatrix_x4<Transpose>(smem_u32_addr(smem_row_ptr));
  r[0] = v.x;
  r[1] = v.y;
  r[2] = v.z;
  r[3] = v.w;
}

constexpr int kTiles = kRecBv / 8;   // n8 tiles of the V slice (= dynamic-scale groups)
constexpr int kHalfK = kHeadDim / 2;  // K channels of one staged half of K~, Q~ or Kg
constexpr int kRowStride = 72;       // 64 halves + 8 of padding against bank conflicts of ldmatrix
static_assert(kHalfK == kChunk, "a K half of a tile is staged like a 64 x 64 tile");

// Register prefetch of one 64 x 128 tile pair, K half by K half: [half][i] is what stage_square writes.
struct HalvedPrefetch {
  uint4 hi[2][2], lo[2][2];

  __device__ __forceinline__ void load(const PairTile& tile, int64_t head_base) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
    for (int32_t half = 0; half < 2; ++half) {
#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
        const int32_t idx = tid + i * kRecThreads;
        const int64_t off = (head_base + (idx >> 3)) * kHeadDim + half * kHalfK + (idx & 7) * 8;
        hi[half][i] = __ldg(reinterpret_cast<const uint4*>(tile.hi + off));
        lo[half][i] = __ldg(reinterpret_cast<const uint4*>(tile.lo + off));
      }
    }
  }
};

// FP32 values of the two n-tiles of a warp's 16 token rows: [n-tile][c0..c3].
struct TokenTiles {
  float c[2][4];
};

// The three sums of a product of pairs for one chain: hi*hi in `m`, hi*lo and lo*hi in `x` and `y`.
struct PairSums {
  TokenTiles m, x, y;
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) m.c[j][i] = x.c[j][i] = y.c[j][i] = 0.0f;
    }
  }
};

// Two independent accumulation chains (even / odd k-step of 8) of a product.
struct PairProduct {
  PairSums even, odd;
  __device__ __forceinline__ void zero() {
    even.zero();
    odd.zero();
  }
  // m + (x + y) / 2^11 over both chains.
  __device__ __forceinline__ TokenTiles value() const {
    TokenTiles v;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float m = even.m.c[j][i] + odd.m.c[j][i];
        const float x = even.x.c[j][i] + odd.x.c[j][i];
        const float y = even.y.c[j][i] + odd.y.c[j][i];
        v.c[j][i] = m + (x + y) * kLoInv;
      }
    }
    return v;
  }
};

struct TuringMma {
  using TilePrefetch = HalvedPrefetch;

  struct __align__(16) Smem {
    __half s_a[2][kChunk][kRowStride];   // [0] high and [1] low halves, as in every tile
    __half s_ap[2][kChunk][kRowStride];
    __half s_h[2][kHeadDim][kRecBv];     // H_old scaled, [K][V slice], swizzled (swz)
    __half s_v[2][kChunk][kRecBv];       // V (exact in FP16: its low halves are 0), then u, then vd; swizzled
    float s_decay[kHeadDim];             // 2^G_last of the chunk per K channel
    float warp_max[8][4];                // max |H| per warp and 8-column n-tile, input of slice_q_scale
  };

  // Bank swizzle of the 32-column tiles (s_h, s_v): the eight rows of a ldmatrix are 64 bytes apart and
  // would meet on the same banks; XORing the 16-byte group of the column with bits 1..2 of the row sends the
  // eight rows to eight groups. Every access of these tiles goes through it.
  __device__ __forceinline__ static int32_t swz(int32_t row) { return ((row >> 1) & 3) << 3; }

  // A 64 x 128 tile as its two K halves: the first into s_a, the second into s_ap.
  __device__ __forceinline__ static void stage_halves(Smem& sm, const TilePrefetch& tile) {
    stage_square(sm.s_a[0], tile.hi[0]);
    stage_square(sm.s_a[1], tile.lo[0]);
    stage_square(sm.s_ap[0], tile.hi[1]);
    stage_square(sm.s_ap[1], tile.lo[1]);
  }

  // A_bar follows in vd_step, once K~ is consumed.
  __device__ __forceinline__ static void stage_chunk_head(Smem& sm, const TilePrefetch& kt, const SquarePrefetch&) {
    stage_halves(sm, kt);
  }

  __device__ __forceinline__ static void stage_output(Smem& sm, const TilePrefetch& qt, const SquarePrefetch& pp) {
    stage_square(sm.s_ap[0], pp.hi);
    stage_square(sm.s_ap[1], pp.lo);
    stage_square(sm.s_a[0], qt.hi[0]);
    stage_square(sm.s_a[1], qt.lo[0]);
  }

  __device__ __forceinline__ static void stage_gate(Smem& sm, const TilePrefetch& kg) {
    stage_halves(sm, kg);
  }

  __device__ __forceinline__ static void stage_v(Smem& sm, int32_t tid, const uint4& v) {
    const int32_t row = tid >> 2, col = ((tid & 3) * 8) ^ swz(row);
    *reinterpret_cast<uint4*>(&sm.s_v[0][row][col]) = v;
    *reinterpret_cast<uint4*>(&sm.s_v[1][row][col]) = make_uint4(0u, 0u, 0u, 0u);
  }

  struct Lane {
    int32_t warp, lane, g, t, token_tile, col_pair;
    __device__ Lane() {
      warp = static_cast<int32_t>(threadIdx.x) >> 5;
      lane = static_cast<int32_t>(threadIdx.x) & 31;
      g = lane >> 2;
      t = lane & 3;
      token_tile = warp & 3;
      col_pair = warp >> 2;
    }
    // First V column (within the slice) of this warp's n-tile j and the column pair of this lane.
    __device__ __forceinline__ int32_t col(int32_t j) const { return col_pair * 16 + j * 8 + 2 * t; }
    __device__ __forceinline__ int32_t row0() const { return token_tile * 16 + g; }
  };

  // Two neighbouring values of a swizzled tile pair (s_h, s_v) as pairs.
  template <int kRows>
  __device__ __forceinline__ static void put_values(__half (&tile)[2][kRows][kRecBv], int32_t row, int32_t col,
                                                    float a, float b) {
    float ah, al, bh, bl;
    split_pair(clamp_fp16(a), ah, al);
    split_pair(clamp_fp16(b), bh, bl);
    *reinterpret_cast<half2*>(&tile[0][row][col ^ swz(row)]) = __floats2half2_rn(ah, bh);
    *reinterpret_cast<half2*>(&tile[1][row][col ^ swz(row)]) = __floats2half2_rn(al, bl);
  }

  // The values of a warp's token tiles at their places in s_v.
  __device__ __forceinline__ static void put_tokens(Smem& sm, const TokenTiles& v, const Lane& l) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      put_values(sm.s_v, l.row0(), l.col(j), v.c[j][0], v.c[j][1]);
      put_values(sm.s_v, l.row0() + 8, l.col(j), v.c[j][2], v.c[j][3]);
    }
  }

  // The 8 V columns of an n-tile share one dynamic scale; has_h: any n-tile of the CTA holds a non-zero state.
  struct Scales {
    float s_scale[kTiles], inv_s_scale[kTiles];
    bool has_h = false;
    __device__ __forceinline__ void compute(const float (*warp_max)[4], const Lane&) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        bool tile_has_h = false;
        slice_q_scale(warp_max, j, s_scale[j], inv_s_scale[j], tile_has_h);
        has_h = has_h || tile_has_h;
      }
    }
    // Scale of n-tile j of this warp's column pair (the pair is warp-uniform: no dynamic register index).
    __device__ __forceinline__ float of_pair(int32_t col_pair, int32_t j) const {
      return col_pair == 0 ? s_scale[j] : s_scale[2 + j];
    }
  };

  // State [V][K] of the slot: this lane holds K rows 16 w + g and +8 of the four n-tiles
  // (c0,c1: row g, V columns 2t,2t+1; c2,c3: row g + 8).
  struct State {
    float h[kTiles][4];

    __device__ __forceinline__ void load(const float* st_head, int32_t col_start, const Lane& l) {
      const int32_t kr = l.warp * 16 + l.g;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const float* column = st_head + static_cast<int64_t>(col_start + j * 8 + 2 * l.t) * kHeadDim;
        h[j][0] = __ldg(column + kr);
        h[j][1] = __ldg(column + kHeadDim + kr);
        h[j][2] = __ldg(column + kr + 8);
        h[j][3] = __ldg(column + kHeadDim + kr + 8);
      }
    }

    __device__ __forceinline__ void store(float* st_head, int32_t col_start, const Lane& l) const {
      const int32_t kr = l.warp * 16 + l.g;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        float* column = st_head + static_cast<int64_t>(col_start + j * 8 + 2 * l.t) * kHeadDim;
        column[kr] = h[j][0];
        column[kHeadDim + kr] = h[j][1];
        column[kr + 8] = h[j][2];
        column[kHeadDim + kr + 8] = h[j][3];
      }
    }

    // Input of slice_q_scale for the next chunk: max |H| of this warp per n-tile.
    __device__ __forceinline__ void publish_max(Smem& sm, const Lane& l) const {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        float m = fmaxf(fmaxf(fabsf(h[j][0]), fabsf(h[j][1])), fmaxf(fabsf(h[j][2]), fabsf(h[j][3])));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
        }
        if (l.lane == 0) {
          sm.warp_max[l.warp][j] = m;
        }
      }
    }

    // H_old / s_scale as pairs into s_h.
    __device__ __forceinline__ void stage(Smem& sm, const Scales& sc, const Lane& l) const {
      const int32_t kr = l.warp * 16 + l.g;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const float inv = sc.inv_s_scale[j];
        put_values(sm.s_h, kr, j * 8 + 2 * l.t, h[j][0] * inv, h[j][1] * inv);
        put_values(sm.s_h, kr + 8, j * 8 + 2 * l.t, h[j][2] * inv, h[j][3] * inv);
      }
    }

    __device__ __forceinline__ void decay_rows(const Smem& sm, const Lane& l) {
      const float lo = sm.s_decay[l.warp * 16 + l.g];
      const float hi = sm.s_decay[l.warp * 16 + l.g + 8];
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        h[j][0] *= lo;
        h[j][1] *= lo;
        h[j][2] *= hi;
        h[j][3] *= hi;
      }
    }
  };

  // Address of the ldmatrix row this lane supplies. Matrix index lane >> 3; rows are consecutive within a matrix.
  // A tile [token][k] (non-transposed A): matrices (rows 0-7, k), (rows 8-15, k), (rows 0-7, k+8), (rows 8-15, k+8).
  __device__ __forceinline__ static void load_a(uint32_t (&a)[4], const __half (*tile)[kRowStride], int32_t row_base,
                                                int32_t k0, const Lane& l) {
    load4(a, &tile[row_base + (l.lane & 7) + ((l.lane >> 3) & 1) * 8][k0 + (l.lane >> 4) * 8]);
  }

  // B from a swizzled [k][n] tile: matrices (k, n-tile 0), (k, n-tile 1), (k+8, n-tile 0), (k+8, n-tile 1)
  // of this warp's column pair; b[0], b[1] serve k-step k, b[2], b[3] k-step k + 8.
  __device__ __forceinline__ static void load_b(uint32_t (&b)[4], const __half (*tile)[kRecBv], int32_t k0,
                                                const Lane& l) {
    const int32_t row = k0 + (l.lane >> 4) * 8 + (l.lane & 7);
    load4<true>(b, &tile[row][(l.col_pair * 16 + ((l.lane >> 3) & 1) * 8) ^ swz(row)]);
  }

  __device__ __forceinline__ static void mma_pairs(PairSums& sums, const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                                   int32_t a_at, const uint32_t (&bh)[4], const uint32_t (&bl)[4]) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      mma_acc(sums.m.c[j], ah[a_at], ah[a_at + 1], bh[a_at + j]);
      mma_acc(sums.x.c[j], ah[a_at], ah[a_at + 1], bl[a_at + j]);
      mma_acc(sums.y.c[j], al[a_at], al[a_at + 1], bh[a_at + j]);
    }
  }

  // sums += A[16 token rows][64 k] * B[rows b_row .. b_row + 64 of b][n], both as pairs.
  template <int kRows>
  __device__ __forceinline__ static void times(const __half (&a)[2][kChunk][kRowStride],
                                               const __half (&b)[2][kRows][kRecBv], int32_t b_row, PairProduct& sums,
                                               const Lane& l) {
#pragma unroll
    for (int32_t k0 = 0; k0 < kChunk; k0 += 16) {
      uint32_t ah[4], al[4], bh[4], bl[4];
      load_a(ah, a[0], l.token_tile * 16, k0, l);
      load_a(al, a[1], l.token_tile * 16, k0, l);
      load_b(bh, b[0], b_row + k0, l);
      load_b(bl, b[1], b_row + k0, l);
      mma_pairs(sums.even, ah, al, 0, bh, bl);
      mma_pairs(sums.odd, ah, al, 2, bh, bl);
    }
  }

  // u = V - s_scale (K~ H_old), in place in s_v. V is exact in FP16, so its high half is the value.
  __device__ __forceinline__ static void u_step(Smem& sm, const Scales& sc, const Lane& l) {
    PairProduct sums;
    sums.zero();
    times(sm.s_a, sm.s_h, 0, sums, l);
    times(sm.s_ap, sm.s_h, kHalfK, sums, l);
    const TokenTiles kh = sums.value();
    TokenTiles u;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float s = sc.of_pair(l.col_pair, j);
#pragma unroll
      for (int half_rows = 0; half_rows < 2; ++half_rows) {
        const int32_t row = l.row0() + half_rows * 8;
        const float2 v = __half22float2(*reinterpret_cast<const half2*>(&sm.s_v[0][row][l.col(j) ^ swz(row)]));
        u.c[j][2 * half_rows] = v.x - s * kh.c[j][2 * half_rows];
        u.c[j][2 * half_rows + 1] = v.y - s * kh.c[j][2 * half_rows + 1];
      }
    }
    put_tokens(sm, u, l);
  }

  using VdAcc = TokenTiles;

  // vd = A_bar u. K~ is consumed by all warps: the barrier behind u_step stands before this staging, and a
  // chunk without u_step has no reader of s_ap.
  __device__ __forceinline__ static VdAcc vd_step(Smem& sm, const Lane& l, const SquarePrefetch& av) {
    stage_square(sm.s_ap[0], av.hi);
    stage_square(sm.s_ap[1], av.lo);
    __syncthreads();
    PairProduct sums;
    sums.zero();
    times(sm.s_ap, sm.s_v, 0, sums, l);
    return sums.value();
  }

  __device__ __forceinline__ static void vd_store(Smem& sm, const VdAcc& vd, const Lane& l) { put_tokens(sm, vd, l); }

  using OAcc = TokenTiles;

  // O = s_scale (Q~ H_old) + P vd.
  __device__ __forceinline__ static OAcc o_step(Smem& sm, const Scales& sc, const Lane& l, const TilePrefetch& qt) {
    PairProduct p_vd;
    p_vd.zero();
    times(sm.s_ap, sm.s_v, 0, p_vd, l);
    OAcc o = p_vd.value();
    if (sc.has_h) {
      PairProduct q_h;
      q_h.zero();
      times(sm.s_a, sm.s_h, 0, q_h, l);
      __syncthreads();  // CTA-uniform branch: every warp is done with P
      stage_square(sm.s_ap[0], qt.hi[1]);
      stage_square(sm.s_ap[1], qt.lo[1]);
      __syncthreads();
      times(sm.s_ap, sm.s_h, kHalfK, q_h, l);
      const TokenTiles q = q_h.value();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float s = sc.of_pair(l.col_pair, j);
#pragma unroll
        for (int i = 0; i < 4; ++i) o.c[j][i] += s * q.c[j][i];
      }
    }
    return o;
  }

  __device__ __forceinline__ static void emit_output(const OAcc& o, float* output, int32_t num_heads, int32_t head,
                                                     int32_t col_start, int32_t left, const Lane& l) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int half_rows = 0; half_rows < 2; ++half_rows) {
        const int32_t row = l.row0() + half_rows * 8;
        __stcs(reinterpret_cast<float2*>(output + (static_cast<int64_t>(left + row) * num_heads + head) * kHeadDim +
                                         col_start + l.col(j)),
               make_float2(o.c[j][2 * half_rows], o.c[j][2 * half_rows + 1]));
      }
    }
  }

  // H += Kg^T vd: A = Kg^T (the [token][k] tile read transposed), B = vd (token = k, V = n). The product is
  // summed from zero and added to the decayed state in FP32.
  __device__ __forceinline__ static void update_state(const Smem& sm, State& state, const Lane& l) {
    const bool upper = l.warp >= 4;  // warp-uniform: the K half that holds the rows of this warp
    const __half (*kg_hi)[kRowStride] = upper ? sm.s_ap[0] : sm.s_a[0];
    const __half (*kg_lo)[kRowStride] = upper ? sm.s_ap[1] : sm.s_a[1];
    const int32_t k_col = (l.warp & 3) * 16 + ((l.lane >> 3) & 1) * 8;
    float m[kTiles][4], x[kTiles][4], y[kTiles][4];
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) m[j][i] = x[j][i] = y[j][i] = 0.0f;
    }
#pragma unroll
    for (int32_t t0 = 0; t0 < kChunk; t0 += 16) {
      uint32_t ah[4], al[4];
      // matrices (tokens t0.., k 16w..), (tokens t0.., k 16w+8..), (tokens t0+8.., k 16w..), (tokens t0+8.., k 16w+8..)
      const int32_t a_row = t0 + (l.lane >> 4) * 8 + (l.lane & 7);
      load4<true>(ah, &kg_hi[a_row][k_col]);
      load4<true>(al, &kg_lo[a_row][k_col]);
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        // the four n-tiles of one 8-token block
        const int32_t row = t0 + step * 8 + (l.lane & 7);
        const int32_t col = ((l.lane >> 3) * 8) ^ swz(row);
        uint32_t bh[4], bl[4];
        load4<true>(bh, &sm.s_v[0][row][col]);
        load4<true>(bl, &sm.s_v[1][row][col]);
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          mma_acc(m[j], ah[2 * step], ah[2 * step + 1], bh[j]);
          mma_acc(x[j], ah[2 * step], ah[2 * step + 1], bl[j]);
          mma_acc(y[j], al[2 * step], al[2 * step + 1], bh[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) state.h[j][i] += m[j][i] + (x[j][i] + y[j][i]) * kLoInv;
    }
  }
};
static_assert(sizeof(TuringMma::Smem) <= onecat::sm75::kSm75MaxSharedBytes,
              "the recurrence must fit the 64 KiB of a Turing block");

// Name contains "kda_chunk_recurrent": the register allowlist of onecat audit-ptx covers it like the Volta kernel.
__global__ __launch_bounds__(kRecThreads, 1) void kda_chunk_recurrent_sm75_kernel(const RecurrentArgs args) {
  extern __shared__ __align__(16) char raw_smem[];
  run_recurrence<TuringMma>(args, *reinterpret_cast<TuringMma::Smem*>(raw_smem));
}

OnecatStatus launch_recurrence(const RecurrentArgs& args, dim3 grid, cudaStream_t stream, int device) {
  // The block needs more than the default 48 KiB of dynamic shared memory: raised once per device.
  static std::mutex raise_mutex;
  static std::atomic<uint32_t> raised{0u};
  const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
  if ((raised.load(std::memory_order_acquire) & bit) == 0u) {
    std::lock_guard<std::mutex> lock(raise_mutex);
    if ((raised.load(std::memory_order_relaxed) & bit) == 0u) {
      const OnecatStatus st = onecat::detail::check_cuda(
          cudaFuncSetAttribute(reinterpret_cast<const void*>(kda_chunk_recurrent_sm75_kernel),
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(sizeof(TuringMma::Smem))),
          "onecat_kda_chunk_prefill_forward");
      if (st != ONECAT_OK) {
        (void)cudaGetLastError();
        return st;
      }
      raised.fetch_or(bit, std::memory_order_release);
    }
  }
  kda_chunk_recurrent_sm75_kernel<<<grid, kRecThreads, sizeof(TuringMma::Smem), stream>>>(args);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_kda_chunk_prefill_forward");
}

}  // namespace

extern "C" int32_t onecat_kda_chunk_prefill_available(void) { return 1; }
