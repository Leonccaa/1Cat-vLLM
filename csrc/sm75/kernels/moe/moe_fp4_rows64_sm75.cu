// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) grouped NVFP4 MoE over 64-row expert tiles: W13 + gated
// activation and W2, for the QPN2 weight layout.
//
//   * Tensor cores: mma.sync.m16n8k8 + ldmatrix.
//   * Weights never touch shared memory. Every warp owns one 32-column weight
//     tile and all 64 rows; it streams the tile's codes from global memory (a
//     register ring, one group of 16 k per entry), brings them into the
//     m16n8k8 B fragment order with two warp shuffles per group and dequantizes
//     them in registers, so each weight is read once per 64 tokens. The scales
//     are exchanged once per K stage, for its four groups together.
//   * One accumulator per output value, summed in ascending K like the 16-row
//     kernels of moe_fp4_prefill_sm75.cu: a row has the same bits whichever of
//     the two paths its chunk size selects.
//   * Only the activations (A) are staged in shared memory, in K=64 stages
//     with an XOR-swizzled layout (conflict-free stores and ldmatrix).
//
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/moe/moe_fp4_rows64_sm75.h"

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "kernels/moe/moe_gated_act_sm75.cuh"
#include "kernels/moe/moe_fp4_scales_sm75.cuh"

#include <cuda_fp16.h>

namespace onecat::sm75::moe_detail {
namespace {

using onecat::sm70::qpn2_lane_from_col;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_f16_f32;
using onecat::sm75::smem_u32_addr;

constexpr int kRows = kRows64TileRows;
constexpr int kStageK = 64;                    // K per A stage
constexpr int kStageGroups = kStageK / 16;     // k16 groups per A stage
constexpr int kThreads = 256;
constexpr int kChunkHalves = 8;                // one 16-byte shared-memory chunk
constexpr int kTilesPerHalf = kRows64W13Columns / 32;  // W13, gate (and up)
constexpr int kTilesPerCta = kThreads / 32;    // one 32-column tile per warp
constexpr int kW2Strip = kTilesPerCta * 32;    // W2 output columns per CTA
static_assert(kW2Strip == kRows64W2Columns);

// Dense 128-byte A rows (eight 16-byte chunks); chunk c of row r is stored at
// c ^ (r & 7): ldmatrix (eight consecutive rows, one chunk) and the staging
// stores (two rows x four chunks per quarter warp) are both conflict-free.
struct ASmem {
  half a[2][kRows][kStageK];  // 16,384 B
};

__device__ __forceinline__ int a_offset(int row, int chunk) {
  return (chunk ^ (row & 7)) * kChunkHalves;
}

// B fragments of m16n8k8 (lane (g, t) holds k = 2t, 2t+1 of column g):
// [8-column sub-tile][k8 block] as half2 (k even, k odd).
struct BFrag {
  uint32_t v[4][2];
};

struct WeightArgs {
  const uint8_t* qcodes;
  const uint8_t* qscales;
};

// Hides from the compiler how `v` was computed, so that a value every group
// needs stays in a register instead of being computed again for each of them.
__device__ __forceinline__ uint32_t pin_register(uint32_t v) {
#ifdef __CUDA_ARCH__
  asm volatile("mov.b32 %0, %0;" : "+r"(v));
#endif
  return v;
}

// Bytes of {b, a} picked by the low three bits of each nibble of `sel`; with
// bit 3 set the byte's sign fills the result byte.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r = 0;
#ifdef __CUDA_ARCH__
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
#endif
  return r;
}

// (a & mask) | (b & ~mask) in one instruction.
__device__ __forceinline__ uint32_t bit_select(uint32_t a, uint32_t b,
                                               uint32_t mask) {
#ifdef __CUDA_ARCH__
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(mask));
  return r;
#else
  return (a & mask) | (b & ~mask);
#endif
}

// Two E2M1 values, the upper nibbles of bytes `byte` and `byte + 2` of `codes`,
// as half2 times `sc7`.
__device__ __forceinline__ uint32_t e2m1_pair_scaled(uint32_t codes, int byte,
                                                     half2 sc7) {
  // Every half: the byte, sign-extended; then sign, exponent and mantissa go to
  // bits 15, 11..10 and 9.
  const uint32_t v =
      (prmt(codes, codes, 0xA280u + 0x1111u * byte) << 5) & 0x8E008E00u;
  const half2 r = __hmul2(*reinterpret_cast<const half2*>(&v), sc7);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Two FP8 scales, sign-extended to 16 bits in `pair`, as half2 {s0, s1} * 2^7.
__device__ __forceinline__ half2 fp8_pair_to_half2_pow7(uint32_t pair) {
  const uint32_t v = (pair << 7) & 0xBF80BF80u;
  constexpr uint32_t kPow15 = 0x78007800u;
  return __hmul2(*reinterpret_cast<const half2*>(&v),
                 *reinterpret_cast<const half2*>(&kPow15));
}

// The scales of a lane's column for one stage, from the FP8 raster or from the
// six-bit planes (moe_fp4_scales_sm75.cuh). `load` runs a stage ahead and does
// no arithmetic on what it loads; `bytes` gives the FP8 bytes, byte j for group
// j of the stage. Stages come in ascending order.
struct RasterStageScales {
  struct Token {
    uint32_t group[kStageGroups];
  };
  Fp8ScaleSrc src;  // at the first group of the stage `load` reads

  __device__ static RasterStageScales open(const uint8_t* scales, size_t tile,
                                           int groups, int lane) {
    return {Fp8ScaleSrc::open(scales, tile, groups, lane)};
  }
  __device__ void load(Token& token, int j) const {
    token.group[j] = src.load(j);
  }
  __device__ void next_stage(int) { src.bytes += kStageGroups * 32; }
  __device__ uint32_t bytes(const Token& token, int) {
    return token.group[0] | (token.group[1] << 8) | (token.group[2] << 16) |
           (token.group[3] << 24);
  }
};

// A stage is one quad of groups: one plane word. The fourth quad of a chunk is
// gathered from the spare bits of the three words before and takes no load.
struct S6StageScales {
  struct Token {
    uint32_t word;
  };
  const uint32_t* word;  // of the stage `load` reads; a fourth stage reads the
                         // third word again rather than branch
  uint32_t bases;        // the row base in every byte
  // Bits 6..7 of every byte: the spare bits of the last word; below them, two
  // bits further down each, those of the words before.
  uint32_t spare = 0u;

  __device__ static S6StageScales open(const uint8_t* scales, size_t tile,
                                       int groups, int lane) {
    const S6ScaleSrc s = S6ScaleSrc::open(scales, tile, groups, lane);
    return {s.words, s.base * 0x01010101u};
  }
  __device__ void load(Token& token, int j) const {
    if (j == 0) token.word = __ldg(word);
  }
  __device__ void next_stage(int stage) {
    if ((stage & 3) != kS6ChunkWords - 1) word += 32;
  }
  __device__ uint32_t bytes(const Token& token, int stage) {
    // After three words `spare` >> 2 is the fourth quad; a chunk later its bits
    // have left the bytes.
    const uint32_t older = spare >> 2;
    const uint32_t deltas = (stage & 3) < kS6ChunkWords ? token.word : older;
    spare = bit_select(deltas, older, 0xC0C0C0C0u);
    // base + delta <= 255 in every byte: no carry between the bytes.
    return bases + (deltas & 0x3F3F3F3Fu);
  }
};

template <bool S6>
using StageScaleSrc = std::conditional_t<S6, S6StageScales, RasterStageScales>;

// The FP8 scales of a stage: byte j of column[n] belongs to group j of the
// stage and column 8n + g.
struct StageScales {
  uint32_t column[4];
};

// QPN2 weights [tile, group, lane] of one 32-column tile as m16n8k8 fragments;
// the nibbles of a code word are k = 0,2,4,6,1,3,5,7. Lane (g = lane >> 2,
// t = lane & 3) loads the 16 k of column 8t + g and its scale; the four lanes
// of one g then exchange nibbles, so lane (g, t) ends up with k = 2t, 2t+1 of
// the columns 8n + g, n = 0..3.
//
// That exchange is a 4x4 transpose of nibbles in both halves of both code
// words, done in two steps: with lane t ^ 2 in pairs of nibbles (bytes), then
// with lane t ^ 1 in single nibbles. Each step sends half of the 64 bits, one
// shuffle.
template <class Scales>
class Qpn2Src {
 public:
  __device__ Qpn2Src(const WeightArgs& w, int expert, int n_tiles, int tile,
                     int K, int lane, bool valid) {
    const bool upper = (lane & 2) != 0;
    const bool odd = (lane & 1) != 0;
    send_bytes_ = pin_register(upper ? 0x6420u : 0x7531u);
    merge_x_ = pin_register(upper ? 0x3514u : 0x5240u);
    merge_y_ = pin_register(upper ? 0x3716u : 0x7260u);
    own_nibbles_ = pin_register(odd ? 0xF0F0F0F0u : 0x0F0F0F0Fu);
    rotation_ = pin_register(odd ? 28u : 4u);
    if (!valid) return;
    const size_t groups = static_cast<size_t>(K >> 4);
    const size_t tb = static_cast<size_t>(expert) * n_tiles + tile;
    // The lane whose column this lane loads.
    const int src_lane = qpn2_lane_from_col(8 * (lane & 3) + (lane >> 2));
    const size_t off = tb * groups * 32 + src_lane;
    codes_ = reinterpret_cast<const uint2*>(w.qcodes) + off;
    scales_ = Scales::open(w.qscales, tb, static_cast<int>(groups), src_lane);
  }

  __device__ bool active() const { return codes_ != nullptr; }

  // Codes of the lane's column and its scales for one stage.
  struct Stage {
    uint2 codes[kStageGroups];
    typename Scales::Token scales;
  };

  // Group j of the stage the source stands at.
  __device__ void load(Stage& ring, int j) const {
    ring.codes[j] = __ldg(codes_ + j * 32);
    scales_.load(ring.scales, j);
  }

  // From stage `stage` to the one after it.
  __device__ void next_stage(int stage) {
    codes_ += kStageGroups * 32;
    scales_.next_stage(stage);
  }

  // Warp-collective; once per stage, in order.
  __device__ StageScales exchange_scales(const Stage& ring, int stage,
                                         int lane) {
    const uint32_t own = scales_.bytes(ring.scales, stage);
    StageScales s;
#pragma unroll
    for (int n = 0; n < 4; ++n)
      s.column[n] = __shfl_sync(0xffffffffu, own, (lane & ~3) | n);
    return s;
  }

  // Warp-collective: group j of a stage into the mma B fragment.
  __device__ void dequant(const uint2& codes, const StageScales& scales, int j,
                          int lane, BFrag& b) const {
    uint32_t got = __shfl_sync(
        0xffffffffu, __byte_perm(codes.x, codes.y, send_bytes_), lane ^ 2);
    const uint32_t x = __byte_perm(codes.x, got, merge_x_);
    const uint32_t y = __byte_perm(codes.y, got, merge_y_);
    got = __shfl_sync(
        0xffffffffu,
        bit_select(__funnelshift_r(y, y, rotation_), x, own_nibbles_),
        lane ^ 1);
    // Nibble n = k 2t and nibble n + 4 = k 2t + 1 of column 8n + g; qx holds
    // k 0..7 of the group, qy k 8..15.
    const uint32_t qx =
        bit_select(x, __funnelshift_l(got, got, rotation_), own_nibbles_);
    const uint32_t qy = bit_select(y, got, own_nibbles_);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const half2 sc = fp8_pair_to_half2_pow7(prmt(scales.column[2 * p],
                                                   scales.column[2 * p + 1],
                                                   0xC480u + 0x1111u * j));
      const half2 sc7[2] = {__halves2half2(__low2half(sc), __low2half(sc)),
                            __halves2half2(__high2half(sc), __high2half(sc))};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int n = 2 * p + i;
        b.v[n][0] = e2m1_pair_scaled(i == 0 ? qx << 4 : qx, p, sc7[i]);
        b.v[n][1] = e2m1_pair_scaled(i == 0 ? qy << 4 : qy, p, sc7[i]);
      }
    }
  }

 private:
  const uint2* codes_ = nullptr;
  Scales scales_{};
  // Of the exchange, by lane: byte selectors, nibbles kept, rotation in bits.
  uint32_t send_bytes_, merge_x_, merge_y_, own_nibbles_, rotation_;
};

__device__ __forceinline__ float load_gscale(const float* gs, int e,
                                             float fallback) {
  return (gs != nullptr) ? __ldg(gs + e) : fallback;
}

template <bool IsGeglu>
struct Nvfp4Act {
  const float* gscales;
  float gscale_host;
  float swiglu_limit;
  __device__ float scale(int expert) const {
    return load_gscale(gscales, expert, gscale_host) * 128.0f;
  }
  __device__ float act(float g, float u) const {
    return apply_gated_act(g, u, swiglu_limit,
                           IsGeglu ? ONECAT_MOE_ACT_GEGLU
                                   : ONECAT_MOE_ACT_SWIGLU);
  }
  __device__ half2 pair(float s, float g0, float g1, float u0, float u1) const {
    return __floats2half2_rn(act(g0 * s, u0 * s), act(g1 * s, u1 * s));
  }
};

// Shared K loop of both kernels. Every warp accumulates 64 rows x 32 columns
// of its weight tile over all of K.
template <class Scales>
__device__ __forceinline__ void mainloop(ASmem& smem,
                                         const half* __restrict__ a_row_ptr,
                                         int a_row, int a_chunk0, int K,
                                         Qpn2Src<Scales>& src, int rows,
                                         int lane, float (&acc)[4][4][4]) {
  const int n_groups = K >> 4;
  const int n_stages = (K + kStageK - 1) / kStageK;
  const bool b_active = src.active();

  uint4 a_reg[2];
  auto load_a = [&](int stage) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = stage * kStageK + (a_chunk0 + c) * kChunkHalves;
      a_reg[c] = (a_row_ptr != nullptr && col < K)
                     ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + col))
                     : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_a = [&](int buf) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      *reinterpret_cast<uint4*>(
          &smem.a[buf][a_row][a_offset(a_row, a_chunk0 + c)]) = a_reg[c];
    }
  };
  // K is a multiple of 32, so a stage has two groups or all four. Groups past
  // the end keep what the ring held: nothing reads them.
  auto is_full = [&](int stage) {
    return (stage + 1) * kStageGroups <= n_groups;
  };
  auto load_b = [&](auto& ring, bool full, int j) {
    if (j < kStageGroups / 2 || full) src.load(ring, j);
  };

  // Shared-memory address of the lane's row in the first 16-row block of A:
  // the chunk of group j is (2j + (lane >> 4)) ^ (row & 7), see a_offset.
  const uint32_t a_row_addr = smem_u32_addr(&smem.a[0][lane & 15][0]);
  constexpr uint32_t kChunkBytes = kChunkHalves * sizeof(half);
  const uint32_t a_chunk =
      pin_register(((lane >> 4) ^ (lane & 7)) * kChunkBytes);

  typename Qpn2Src<Scales>::Stage ring = {};
  load_a(0);
#pragma unroll
  for (int j = 0; j < kStageGroups; ++j) {
    if (b_active) load_b(ring, is_full(0), j);
  }
  store_a(0);
  __syncthreads();

  for (int stage = 0; stage < n_stages; ++stage) {
    const int cur = stage & 1;
    const bool has_next = stage + 1 < n_stages;
    if (has_next) load_a(stage + 1);
    if (b_active) {
      const StageScales scales = src.exchange_scales(ring, stage, lane);
      const uint32_t a_stage =
          pin_register(a_row_addr + cur * sizeof(smem.a[0]));
      src.next_stage(stage);
      const bool full = is_full(stage);
      const bool next_full = is_full(stage + 1);
#pragma unroll
      for (int j = 0; j < kStageGroups; ++j) {
        if (j < kStageGroups / 2 || full) {
          BFrag b;
          src.dequant(ring.codes[j], scales, j, lane, b);
          if (has_next) load_b(ring, next_full, j);
          const uint32_t a_addr = a_stage + (a_chunk ^ (j * 2 * kChunkBytes));
#pragma unroll
          for (int mblk = 0; mblk < 4; ++mblk) {
            // A tile has at least one row: the first block needs no test, and
            // the address above is shared by all four.
            if (mblk == 0 || mblk * 16 < rows) {
              const uint4 fa =
                  ldmatrix_x4<false>(a_addr + mblk * 16 * sizeof(smem.a[0][0]));
#pragma unroll
              for (int n = 0; n < 4; ++n) {
                mma_m16n8k8_f16_f32(acc[mblk][n][0], acc[mblk][n][1],
                                    acc[mblk][n][2], acc[mblk][n][3], fa.x,
                                    fa.y, b.v[n][0]);
                mma_m16n8k8_f16_f32(acc[mblk][n][0], acc[mblk][n][1],
                                    acc[mblk][n][2], acc[mblk][n][3], fa.z,
                                    fa.w, b.v[n][1]);
              }
            }
          }
        }
      }
    }
    if (has_next) {
      store_a(cur ^ 1);
      __syncthreads();
    }
  }
}

// W13 gate exchange: per (tile warp, 16-row block pair, n sub-tile) one float4
// per lane, laid out so each lane reads back what its partner warp wrote at the
// same fragment position.
using ExchangeBuffer = float4[kTilesPerHalf][2][4][32];  // 16,384 B

union StageOrExchange {
  ASmem stage;
  ExchangeBuffer exchange;
};

// W13 + gated activation. Warps 0..3 accumulate gate, warps 4..7 up of the same
// four 32-column tiles (128 intermediate columns per CTA). With kSkipEmptyBlocks
// the gate exchange passes over the 16-row blocks that hold no row of the tile.
// It takes as long for one row as for 64, which shows where most tiles are
// part-filled and H is small.
template <class Act, class Scales, bool kSkipEmptyBlocks>
__global__ __launch_bounds__(kThreads, kRows64CtasPerSm)
void nvfp4_rows64_w13_sm75_kernel(
    WeightArgs weights, Act act, const half* __restrict__ x,
    half* __restrict__ act_sorted, const int32_t* __restrict__ perm,
    const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles, int N, int K, int top_k) {
  const int n_tiles = N >> 5;
  const int half_tiles = n_tiles >> 1;
  const int inter = N >> 1;
  const int n_y = (half_tiles + kTilesPerHalf - 1) / kTilesPerHalf;

  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_y;
  if (t_idx >= *num_tiles) return;
  const int ny_idx = bid - t_idx * n_y;
  const MoeFp4TileDesc td = tiles[t_idx];
  const int rows = td.cnt;
  const int m_start = td.beg;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const bool is_up = wid >= kTilesPerHalf;
  const int tile_in_cta = wid & (kTilesPerHalf - 1);
  const int gate_tile = ny_idx * kTilesPerHalf + tile_in_cta;
  const bool valid = gate_tile < half_tiles;

  __shared__ __align__(16) StageOrExchange smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows)
          ? x + static_cast<size_t>(__ldg(perm + m_start + a_row) / top_k) * K
          : nullptr;
  Qpn2Src<Scales> src(weights, td.expert, n_tiles,
                      gate_tile + (is_up ? half_tiles : 0), K, lane, valid);

  float acc[4][4][4] = {};
  mainloop(smem.stage, a_ptr, a_row, a_chunk0, K, src, rows, lane, acc);

  const float s = act.scale(td.expert);
  const int g = lane >> 2;
  const int t = lane & 3;
  half* const out_base = act_sorted + static_cast<size_t>(m_start) * inter +
                         gate_tile * 32 + t * 2;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (kSkipEmptyBlocks && pass * 32 >= rows) break;
    __syncthreads();
    if (!is_up) {
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
        if (kSkipEmptyBlocks && (pass * 2 + mm) * 16 >= rows) break;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float(&c)[4] = acc[pass * 2 + mm][n];
          smem.exchange[tile_in_cta][mm][n][lane] =
              make_float4(c[0], c[1], c[2], c[3]);
        }
      }
    }
    __syncthreads();
    if (is_up && valid) {
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
        if (kSkipEmptyBlocks && (pass * 2 + mm) * 16 >= rows) break;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float4 gate4 = smem.exchange[tile_in_cta][mm][n][lane];
          const float(&up)[4] = acc[pass * 2 + mm][n];
          const float gate[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
#pragma unroll
          for (int half_row = 0; half_row < 2; ++half_row) {
            const int row = (pass * 2 + mm) * 16 + g + half_row * 8;
            if (row < rows) {
              *reinterpret_cast<half2*>(out_base +
                                        static_cast<size_t>(row) * inter +
                                        n * 8) =
                  act.pair(s, gate[half_row * 2], gate[half_row * 2 + 1],
                           up[half_row * 2], up[half_row * 2 + 1]);
            }
          }
        }
      }
    }
  }
}

// W2 (one 256-column output strip per CTA, no atomics).
template <class Scales>
__global__ __launch_bounds__(kThreads, kRows64CtasPerSm)
void nvfp4_rows64_w2_sm75_kernel(
    WeightArgs weights, const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ act_sorted, half* __restrict__ out_slots,
    const int32_t* __restrict__ perm, const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles, int N, int K) {
  const int num_slices = (N + kW2Strip - 1) / kW2Strip;
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / num_slices;
  if (t_idx >= *num_tiles) return;
  const int n_blk = bid - t_idx * num_slices;
  const MoeFp4TileDesc td = tiles[t_idx];
  const int rows = td.cnt;
  const int m_start = td.beg;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_tiles = N >> 5;
  const int tile = n_blk * kTilesPerCta + wid;
  const bool valid = tile < n_tiles;

  __shared__ __align__(16) ASmem smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows) ? act_sorted + static_cast<size_t>(m_start + a_row) * K
                     : nullptr;
  Qpn2Src<Scales> src(weights, td.expert, n_tiles, tile, K, lane, valid);

  float acc[4][4][4] = {};
  mainloop(smem, a_ptr, a_row, a_chunk0, K, src, rows, lane, acc);
  if (!valid) return;

  // The expert weights and per_expert_scale are applied by the reduction.
  const float s = load_gscale(gscales, td.expert, gscale_host) * 128.0f;
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mblk = 0; mblk < 4; ++mblk) {
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
      const int row = mblk * 16 + g + half_row * 8;
      if (row >= rows) continue;
      half* const out_row =
          out_slots + static_cast<size_t>(__ldg(perm + m_start + row)) * N +
          tile * 32 + t * 2;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float (&c)[4] = acc[mblk][n];
        *reinterpret_cast<half2*>(out_row + n * 8) =
            __floats2half2_rn(c[half_row * 2] * s, c[half_row * 2 + 1] * s);
      }
    }
  }
}

WeightArgs weight_args(const void* codes, const void* scales) {
  return {static_cast<const uint8_t*>(codes),
          static_cast<const uint8_t*>(scales)};
}

template <bool IsGeglu, bool kSkipEmptyBlocks>
void launch_w13(const OnecatMoeNvfp4GroupedDesc& d, dim3 grid, const half* x,
                half* act_sorted, const int32_t* perm,
                const MoeFp4TileDesc* tiles, const int32_t* num_tiles,
                cudaStream_t stream) {
  with_s6(d.scale_format, [&](auto s6) {
    nvfp4_rows64_w13_sm75_kernel<Nvfp4Act<IsGeglu>, StageScaleSrc<s6()>,
                                 kSkipEmptyBlocks>
        <<<grid, kThreads, 0, stream>>>(
            weight_args(d.w13_codes, d.w13_scales),
            Nvfp4Act<IsGeglu>{d.w13_gscales, d.w13_global_scale_host,
                              d.swiglu_limit},
            x, act_sorted, perm, tiles, num_tiles, 2 * d.intermediate_size,
            d.hidden_size, d.top_k);
  });
}

}  // namespace

OnecatStatus launch_nvfp4_rows64_w13(const OnecatMoeNvfp4GroupedDesc& d,
                                     const half* x, half* act_sorted,
                                     const int32_t* perm,
                                     const MoeFp4TileDesc* tiles,
                                     const int32_t* num_tiles,
                                     int32_t max_tiles, bool skip_empty_blocks,
                                     cudaStream_t stream) {
  const int n_y = ceil_div(d.intermediate_size >> 5, kTilesPerHalf);
  const dim3 grid(static_cast<unsigned>(max_tiles) * n_y);
  const bool geglu = d.activation == ONECAT_MOE_ACT_GEGLU;
  const auto launch =
      skip_empty_blocks
          ? (geglu ? launch_w13<true, true> : launch_w13<false, true>)
          : (geglu ? launch_w13<true, false> : launch_w13<false, false>);
  launch(d, grid, x, act_sorted, perm, tiles, num_tiles, stream);
  return check_kernel_launch("moe_nvfp4_grouped_w13_rows64_sm75");
}

OnecatStatus launch_nvfp4_rows64_w2(const OnecatMoeNvfp4GroupedDesc& d,
                                    const half* act_sorted, half* out_slots,
                                    const int32_t* perm,
                                    const MoeFp4TileDesc* tiles,
                                    const int32_t* num_tiles, int32_t max_tiles,
                                    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(max_tiles) *
                  ceil_div(d.hidden_size, kW2Strip));
  with_s6(d.scale_format, [&](auto s6) {
    nvfp4_rows64_w2_sm75_kernel<StageScaleSrc<s6()>>
        <<<grid, kThreads, 0, stream>>>(
            weight_args(d.w2_codes, d.w2_scales), d.w2_gscales,
            d.w2_global_scale_host, act_sorted, out_slots, perm, tiles,
            num_tiles, d.hidden_size, d.intermediate_size);
  });
  return check_kernel_launch("moe_nvfp4_grouped_w2_rows64_sm75");
}

}  // namespace onecat::sm75::moe_detail
