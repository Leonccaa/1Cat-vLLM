// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) grouped-GQA split-K decode/verify attention, head_dim 256
// (FP16, INT8, FP8 KV) on mma.sync.m16n8k8 + ldmatrix. The splits take turns at
// the 32-key tiles of a fixed grid (gqa_grouped_common_sm75.cuh), and a
// CTA computes one or more splits for a block of grouped query rows of a KV
// head: eight rows, so that many CTAs work side by side, all rows up to 48, so
// that they share the K and V loads, or sixteen where short rows of eight would
// need a second wave on the card. Every CTA takes the block of each sequence
// from the sequence lengths itself (unit_of_block), since the host does not
// know them. The combine kernel adds up the splits of the rows that
// take several. A row's bits depend on neither the block nor the number of
// CTAs. STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/attention/gqa_grouped_sm75.h"

#include "kernels/attention/gqa_grouped_d256_sm75.cuh"
#include "kernels/attention/gqa_grouped_common_sm75.cuh"
#include "kernels/attention/paged_attn_core.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace onecat::sm75 {
namespace {

using namespace gqa_d256;
using gqa_grouped::apply_gate_row8;
using gqa_grouped::kOneUnitKeys;
using gqa_grouped::ldmatrix_x2;
using gqa_grouped::ldmatrix_x4;
using gqa_grouped::ldmatrix_x4_trans;
using gqa_grouped::mma_m16n8k8_f16_f32;
using gqa_grouped::row_splits;
using gqa_grouped::row_window;
using gqa_grouped::RowSplits;
using gqa_grouped::SplitTiles;
using gqa_grouped::store_row8;

// CTAs of the kernel that share an SM. Two CTAs of eight query rows with a
// byte V stage do; the others need more than half of its shared memory or
// registers and run alone.
constexpr int32_t gqa_d256_ctas_per_sm(int32_t row_tiles, bool byte_kv) {
  return (row_tiles == 1 && byte_kv) ? 2 : 1;
}

// The arguments of gqa_grouped_d256_sm75_kernel.
struct GqaD256Args {
  const __half* q;
  const void* k_cache;
  const void* v_cache;
  const float* k_scales;
  const float* v_scales;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* query_start_loc;
  __half* output;
  float* partial_o;
  float* partial_lse;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t gqa_ratio;       // query heads per KV head
  uint32_t ratio_inverse;  // for token_of_row()
  int32_t block_size;
  int32_t sliding_window;
  float softmax_scale;
  bool is_causal;
  int32_t num_splits;
  int32_t num_seqs;
  int32_t places;  // CTAs of the kernel that the card runs at once
};

// The query token of grouped row `row`, row / gqa_ratio without a division:
// exact for the rows of a step and ratios up to 8.
constexpr uint32_t kRatioShift = 16;

__device__ __forceinline__ int32_t token_of_row(const GqaD256Args& a,
                                                int32_t row) {
  return static_cast<int32_t>((static_cast<uint32_t>(row) * a.ratio_inverse) >>
                              kRatioShift);
}

// The work of a CTA: its share of the splits of a block of `rows` grouped query
// rows of a (sequence, KV head).
struct GqaD256Unit {
  int32_t seq;  // -1: the block has no work
  int32_t kv_head;
  int32_t q_tile;
  int32_t rows;
  int32_t cta, num_ctas;
};

// What the CTAs work out about each sequence of a call: its block size and
// query tiles, its 32-key tiles, and the CTAs of each of its units (first the
// most it can use, its splits with keys).
struct GqaD256Seq {
  int32_t rows, q_tiles, key_tiles, ctas;
};

// The time of a sequence with `group_rows` grouped query rows in blocks of
// `rows`, if every sequence of the call were like it, in units that compare
// between two block sizes: the key tiles a CTA goes through, times the load of
// a tile plus the rows it serves, times the waves of the CTAs on the card. A
// unit can use up to `splits` CTAs.
__device__ __forceinline__ int64_t block_cost(const GqaD256Args& a,
                                              int32_t group_rows,
                                              int32_t key_tiles, int32_t splits,
                                              int32_t rows) {
  const int32_t units =
      a.num_seqs * a.num_kv_heads * max((group_rows + rows - 1) / rows, 1);
  const int32_t ctas = max(min(splits, a.places / units), 1);
  return static_cast<int64_t>((key_tiles + ctas - 1) / ctas) *
         ((attn_detail::kGqaKvLoadRows + rows) *
          ((units * ctas + a.places - 1) / a.places));
}

__device__ __forceinline__ GqaD256Seq seq_shape(const GqaD256Args& a,
                                                int32_t seq,
                                                int32_t large_rows) {
  const int32_t len = __ldg(a.seq_lens + seq);
  const int32_t keys =
      (a.sliding_window > 0) ? min(len, a.sliding_window) : len;
  const int32_t q_len =
      __ldg(a.query_start_loc + seq + 1) - __ldg(a.query_start_loc + seq);
  const int32_t group_rows = q_len * a.gqa_ratio;
  const int32_t key_tiles = max((keys + 31) >> 5, 1);
  const int32_t splits = row_splits(len - keys, len, a.num_splits).count;
  // The blocks with rows of up to kOneUnitKeys keys have one CTA.
  const int32_t cost_splits = (len - q_len < kOneUnitKeys) ? 1 : splits;
  const int32_t small_units =
      a.num_seqs * a.num_kv_heads * ((group_rows + 7) >> 3);
  int32_t rows =
      (large_rows > 8 &&
       // One CTA per unit and room for all small blocks: they win for any cost.
       ((cost_splits == 1 && small_units <= a.places) ||
        block_cost(a, group_rows, key_tiles, cost_splits, 8) <
            block_cost(a, group_rows, key_tiles, cost_splits, large_rows)))
          ? 8
          : large_rows;
  // Short rows with up to 48 grouped rows a sequence: where the blocks of
  // eight rows would need a second wave on the card, blocks of sixteen take
  // one.
  if (large_rows > 16 && group_rows <= 48 && cost_splits == 1 &&
      small_units > a.places &&
      a.num_seqs * a.num_kv_heads * ((group_rows + 15) >> 4) <= a.places) {
    rows = 16;
  }
  return {rows, (group_rows + rows - 1) / rows, key_tiles, splits};
}

// What block `block` of the grid computes. A unit is a (sequence, KV head,
// query tile). Each has one CTA, and the places the card has beyond that go to
// the units in proportion to their key tiles, at most one CTA per split with
// keys. The count of CTAs changes no bit. Thread i works out sequence i in
// `seqs`, in shared memory.
__device__ __forceinline__ GqaD256Unit unit_of_block(const GqaD256Args& a,
                                                     int32_t block,
                                                     int32_t large_rows,
                                                     GqaD256Seq* seqs) {
  // Longer sequences weigh as much as one of this many tiles, which keeps the
  // products below in 32 bits.
  constexpr int32_t kMaxWeight = 1 << 16;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < a.num_seqs) seqs[tid] = seq_shape(a, tid, large_rows);
  __syncthreads();
  if (tid < a.num_seqs && seqs[tid].ctas > 1) {
    int32_t units = 0, weight = 0;
    for (int32_t seq = 0; seq < a.num_seqs; ++seq) {
      const int32_t n = a.num_kv_heads * seqs[seq].q_tiles;
      units += n;
      weight += n * min(seqs[seq].key_tiles, kMaxWeight);
    }
    const int32_t share = max(a.places - units, 0) *
                          min(seqs[tid].key_tiles, kMaxWeight) / weight;
    seqs[tid].ctas = min(1 + share, seqs[tid].ctas);
  }
  __syncthreads();
  GqaD256Unit out{-1, 0, 0, 0, 0, 1};
  for (int32_t seq = 0; seq < a.num_seqs; ++seq) {
    const GqaD256Seq s = seqs[seq];
    const int32_t n = a.num_kv_heads * s.q_tiles;
    if (block < n * s.ctas) {
      const int32_t cta = s.ctas > 1 ? block / n : 0;
      const int32_t unit = block - cta * n;
      const int32_t kv_head = s.q_tiles > 1 ? unit / s.q_tiles : unit;
      out = {seq, kv_head, unit - kv_head * s.q_tiles, s.rows, cta, s.ctas};
      break;
    }
    block -= n * s.ctas;
  }
  // The unit writes this shared memory.
  __syncthreads();
  return out;
}

// Position of the 16-byte unit u of a token within the token's stage row.
__device__ __forceinline__ int32_t kv_unit(int32_t tok, int32_t u) {
  return u ^ (tok & 7) ^ ((u >> 3) & 1);
}

// 16-byte units of a token's stage row: 256 head dims of stored bytes or FP16.
template <bool kByteStage>
constexpr int32_t kTokenUnits = kByteStage ? 16 : 32;

// Bytes lo and hi (0 .. 3) of a word of stage bytes as FP16x2, FP8 / 256.
template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint32_t stage_bytes_to_half2(uint32_t w,
                                                         uint32_t lo,
                                                         uint32_t hi) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return hm_i8_biased_u8x2_to_half2(w, 0x4040u | (hi << 8) | lo);
  } else {
    // Each half gets its byte and, above it, eight copies of the byte's sign
    // (selector bit 3). The shift then puts exponent and mantissa at bit 7 and
    // the sign at bit 15.
    const uint32_t sel = 0x8080u | (hi << 12) | (hi << 8) | (lo << 4) | lo;
    uint32_t x;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "r"(sel));
    return (x << 7) & 0xBF80BF80u;
  }
}

// E4M3 NaN bytes (0x7F, 0xFF) of a word as zero, the value the KV codec gives
// them.
__device__ __forceinline__ uint32_t e4m3x4_zero_nan(uint32_t w) {
  const uint32_t nan = ((w & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
  return w & ~((nan << 1) - (nan >> 7));
}

// Stored bytes as stage_bytes_to_half2 takes them: INT8 biased by 128, FP8
// without NaN.
__device__ __forceinline__ void to_stage_bytes(
    HmByteKvBuf<ONECAT_KV_INT8_PER_TOKEN_HEAD>& buf) {
  constexpr uint32_t kBias = 0x80808080u;
  for (uint4* v : {&buf.r0, &buf.r1}) {
    *v = make_uint4(v->x ^ kBias, v->y ^ kBias, v->z ^ kBias, v->w ^ kBias);
  }
}

__device__ __forceinline__ void to_stage_bytes(
    HmByteKvBuf<ONECAT_KV_FP8_E4M3>& buf) {
  // Adding one to every byte flips the top bit of the lowest NaN byte of a
  // word, and of no byte if the word has none.
  uint32_t flips = 0u;
  for (const uint4* v : {&buf.r0, &buf.r1}) {
    flips |= (v->x + 0x01010101u) ^ v->x;
    flips |= (v->y + 0x01010101u) ^ v->y;
    flips |= (v->z + 0x01010101u) ^ v->z;
    flips |= (v->w + 0x01010101u) ^ v->w;
  }
  if ((flips & 0x80808080u) != 0u) {
    for (uint4* v : {&buf.r0, &buf.r1}) {
      *v = make_uint4(e4m3x4_zero_nan(v->x), e4m3x4_zero_nan(v->y),
                      e4m3x4_zero_nan(v->z), e4m3x4_zero_nan(v->w));
    }
  }
}

__device__ __forceinline__ void store_kv_stage(const HmFp16KvBuf& buf,
                                               __half* stage, int32_t tok,
                                               int32_t ld_sub) {
  uint4* row = reinterpret_cast<uint4*>(stage) + tok * kTokenUnits<false>;
  row[kv_unit(tok, ld_sub)] = buf.r0;
  row[kv_unit(tok, 8 + ld_sub)] = buf.r1;
  row[kv_unit(tok, 16 + ld_sub)] = buf.r2;
  row[kv_unit(tok, 24 + ld_sub)] = buf.r3;
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void store_kv_stage(HmByteKvBuf<kCodec> buf,
                                               __half* stage, int32_t tok,
                                               int32_t ld_sub) {
  to_stage_bytes(buf);
  uint4* row = reinterpret_cast<uint4*>(stage) + tok * kTokenUnits<true>;
  row[kv_unit(tok, ld_sub)] = buf.r0;
  row[kv_unit(tok, 8 + ld_sub)] = buf.r1;
}

// Head dims 4 t + lo and 4 t + lo + 1, t = 0 .. 3, of 16 stage bytes as FP16.
template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint4 stage_bytes_to_half8(uint4 v, uint32_t lo) {
  return make_uint4(stage_bytes_to_half2<kCodec>(v.x, lo, lo + 1),
                    stage_bytes_to_half2<kCodec>(v.y, lo, lo + 1),
                    stage_bytes_to_half2<kCodec>(v.z, lo, lo + 1),
                    stage_bytes_to_half2<kCodec>(v.w, lo, lo + 1));
}

// The same stored bytes, converted to an FP16 stage. An 8-dim unit of the stage
// holds the head dims an 8-dim step of a byte stage multiplies, so that the MMA
// adds the same eight products in one instruction and a row gets the same bits
// after either stage.
template <OnecatKvCodec kCodec>
__device__ __forceinline__ void store_kv_stage_fp16(HmByteKvBuf<kCodec> buf,
                                                    __half* stage, int32_t tok,
                                                    int32_t ld_sub) {
  to_stage_bytes(buf);
  uint4* row = reinterpret_cast<uint4*>(stage) + tok * kTokenUnits<false>;
  const int32_t c8 = ld_sub << 1;
  row[kv_unit(tok, c8)] = stage_bytes_to_half8<kCodec>(buf.r0, 0);
  row[kv_unit(tok, c8 + 1)] = stage_bytes_to_half8<kCodec>(buf.r0, 2);
  row[kv_unit(tok, 16 + c8)] = stage_bytes_to_half8<kCodec>(buf.r1, 0);
  row[kv_unit(tok, 16 + c8 + 1)] = stage_bytes_to_half8<kCodec>(buf.r1, 2);
}

// The eight warps of the QK product: row groups x 16-key halves x head dim
// parts. One block of eight rows has one row group and four head dim parts.
template <int kRowTiles>
constexpr int32_t kRowGroups = (kRowTiles == 1) ? 1 : 2;
template <int kRowTiles>
constexpr int32_t kDimParts = (kRowTiles == 1) ? 4 : 2;

// Score slots of a QK product: the softmax adds them in order. One block of
// eight rows writes its four 64-dim parts. With two row groups a warp covers
// two of the parts: the first warp adds its two itself, the second leaves them
// apart, so that a score is ((p0 + p1) + p2) + p3 in both cases and a row gets
// the same bits in a decode step and in a verify step.
template <int kRowTiles>
constexpr int32_t kScoreSlots = (kRowTiles == 1) ? 4 : 3;

// Byte stages: V always, K only when one row group reads each K byte.
template <OnecatKvCodec kCodec>
constexpr bool kByteV = kCodec != ONECAT_KV_FP16;
template <int kRowTiles, OnecatKvCodec kCodec>
constexpr bool kByteK = kByteV<kCodec> && kRowGroups<kRowTiles> == 1;

template <int kRowTiles, OnecatKvCodec kCodec>
constexpr int32_t kCtasPerSm = gqa_d256_ctas_per_sm(kRowTiles, kByteV<kCodec>);

// s_w of the combine kernel holds this many splits per row.
constexpr int32_t kMaxSplits = 240;

// The head dim that position `p` of a partial row holds: position 32 warp + 4 g
// + j is element j of the float4 that lane (g, t) of the warp stores, whose
// dims lie 8 apart after an FP16 V stage and in two pairs after a byte one.
template <bool kByteStageV>
__device__ __forceinline__ int32_t partial_dim(int32_t p) {
  const int32_t warp = p >> 5, g = (p >> 2) & 7, j = p & 3;
  if constexpr (kByteStageV) {
    return warp * 32 + (j >> 1) * 16 + 2 * g + (j & 1);
  } else {
    return warp * 32 + j * 8 + g;
  }
}

// Shared memory of a CTA for any number of row tiles. Where two CTAs share an
// SM, a byte stage takes the size of its 32 x 256 bytes, otherwise that of an
// FP16 stage.
template <int kRowTiles, OnecatKvCodec kCodec>
struct QRegSmem {
  static constexpr int32_t kRows = kRowTiles * 8;
  static constexpr bool kCompact = kCtasPerSm<kRowTiles, kCodec> > 1;
  static constexpr int32_t kHalfsK =
      (kCompact && kByteK<kRowTiles, kCodec>) ? 4096 : 8192;
  static constexpr int32_t kHalfsV = (kCompact && kByteV<kCodec>) ? 4096 : 8192;
  union {
    struct {
      alignas(16) __half k[kHalfsK];
      alignas(16) __half v[kHalfsV];
      alignas(16) float scores[kScoreSlots<kRowTiles> * kRows * 32];
      alignas(16) __half p[2 * kRows * 32];  // hi, then lo
    } loop;
    struct {
      alignas(16) __half k[kHalfsK];      // K of the first tile
      alignas(16) __half q[kRows * 256];  // until the fragments are loaded
    } first;
  } u;
  alignas(16) float row_max[kRows];
  alignas(16) float row_sum[kRows];
  alignas(16) float row_scale[kRows];
  alignas(16) int64_t q_row[kRows];
  alignas(16) int32_t q_lo[kRows];
  alignas(16) int32_t q_hi[kRows];
  // The split that writes the row's output itself, or -1 if the combine kernel
  // does: a row with one split needs none. It depends on the row's own window
  // alone, so a decode step and a verify step take the same way.
  alignas(16) int32_t q_direct[kRows];
  alignas(16) int64_t next_sh[32];
  HmScaleSmem sc;
  alignas(16) uint8_t valid[2][32];
  alignas(8) uint8_t p_nz_w[8];
  uint8_t tile_ok[2];
};

// A unit's CTA on kRowTiles 1, 2, 4 or 6 blocks of eight query rows.
template <int kRowTiles, OnecatKvCodec kCodec, bool kBlk16Aligned>
__device__ __forceinline__ void gqa_d256_unit(const GqaD256Args& a,
                                              const __half* gate,
                                              int32_t block_size_shift,
                                              const GqaD256Unit& unit,
                                              uint4* smem_raw) {
  static_assert(kRowTiles == 1 || kRowTiles == 2 || kRowTiles == 4 ||
                kRowTiles == 6);
  constexpr bool kHasScales = (kCodec != ONECAT_KV_FP16);
  constexpr int32_t kRows = kRowTiles * 8;
  constexpr int32_t kParts = kDimParts<kRowTiles>;
  constexpr int32_t kSteps = 32 / kParts;  // 8-dim steps of a QK warp
  constexpr bool kByteStageV = kByteV<kCodec>;
  constexpr bool kByteStageK = kByteK<kRowTiles, kCodec>;
  // 8-dim steps in one 16-byte unit of the K stage.
  constexpr int32_t kUnitSteps = kByteStageK ? 2 : 1;
  constexpr int32_t kWarpTiles =
      kRowTiles / kRowGroups<kRowTiles>;        // row tiles of a QK warp
  constexpr int32_t kScoreStride = kRows * 32;  // floats per head dim part
  using KvBuf = std::conditional_t<kCodec == ONECAT_KV_FP16, HmFp16KvBuf,
                                   HmByteKvBuf<kCodec>>;
  using Smem = QRegSmem<kRowTiles, kCodec>;
  static_assert(sizeof(Smem) * kCtasPerSm<kRowTiles, kCodec> <= 64u * 1024u,
                "shared memory of an SM");
  auto& smem = *reinterpret_cast<Smem*>(smem_raw);
  const int32_t num_kv_heads = a.num_kv_heads;
  const int32_t num_splits = a.num_splits;
  const int32_t kv_head = unit.kv_head;
  const int32_t q_tile_base = unit.q_tile * kRows;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = unit.seq;

  const int32_t kv_len = __ldg(a.seq_lens + seq);
  const int32_t q_start = __ldg(a.query_start_loc + seq);
  const int32_t q_len = __ldg(a.query_start_loc + seq + 1) - q_start;
  const int32_t gqa_ratio = a.gqa_ratio;
  const int32_t num_group_queries = q_len * gqa_ratio;

  // Keys read by any row of the CTA: from the window of its first row to the
  // window of its last row.
  const int32_t prefix_len = kv_len - q_len;
  const int32_t q_pos_min = prefix_len + token_of_row(a, q_tile_base);
  const int32_t q_pos_max =
      prefix_len +
      token_of_row(a, min(q_tile_base + kRows, num_group_queries) - 1);
  int32_t tile_kv_lo, tile_kv_hi, q_hi_min, unused;
  row_window(q_pos_min, kv_len, a.sliding_window, a.is_causal, tile_kv_lo,
             q_hi_min);
  row_window(q_pos_max, kv_len, a.sliding_window, a.is_causal, unused,
             tile_kv_hi);
  // Rows that add up the first two tiles as one unit need both in one CTA. The
  // block then has three tiles at most, and its first CTA takes them all.
  const bool one_cta = num_splits > 1 && q_hi_min <= kOneUnitKeys;
  if (one_cta && unit.cta > 0) return;
  const SplitTiles tiles(tile_kv_lo, tile_kv_hi, num_splits,
                         one_cta ? 1 : unit.num_ctas);
  // Whether a row of the block may take a single split and is written here.
  const bool writes_rows = num_splits == 1 || q_hi_min <= kOneUnitKeys;
  int32_t ordinal = unit.cta;
  const int32_t first_key = tiles.first_key(ordinal);
  if (tid < kRows) {
    const int32_t gq = q_tile_base + tid;
    smem.row_max[tid] = -FLT_MAX;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
    if (gq < num_group_queries) {
      const int32_t qi = token_of_row(a, gq);
      const int32_t q_pos = prefix_len + qi;
      smem.q_row[tid] = static_cast<int64_t>(q_start + qi) * a.num_q_heads +
                        kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      int32_t lo, hi;
      row_window(q_pos, kv_len, a.sliding_window, a.is_causal, lo, hi);
      smem.q_lo[tid] = lo;
      smem.q_hi[tid] = hi;
      const RowSplits s = row_splits(lo, hi, num_splits);
      smem.q_direct[tid] = s.count == 1 ? s.first : -1;
    } else {
      smem.q_row[tid] = -1;
      smem.q_lo[tid] = 0;
      smem.q_hi[tid] = 0;
    }
  }
  __syncthreads();

  // The rows of an empty sequence are zero.
  if (tile_kv_hi <= tile_kv_lo) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx = tid; idx < kRows * 32; idx += 256) {
      const int64_t qr = smem.q_row[idx >> 5];
      if (qr >= 0) store_row8(a.output + qr * 256 + ((idx & 31) << 3), zero4);
    }
    return;
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = a.softmax_scale * kLog2E;
  const int32_t g = lane >> 2;    // row group of the fragments
  const int32_t t = lane & 3;     // position within the group
  const int32_t lm = lane & 7;    // row this lane addresses in ldmatrix
  const int32_t lmi = lane >> 3;  // matrix this lane addresses
  const int32_t ld_tok = tid >> 3;
  const int32_t ld_sub = tid & 7;
  const int32_t* seq_blocks =
      a.block_table + static_cast<int64_t>(seq) * a.max_blocks_per_seq;

  const int32_t rg = warp / (2 * kParts);  // row group of the QK product
  const int32_t nh = (warp / kParts) & 1;  // 16-key half
  const int32_t dw = warp & (kParts - 1);  // head dim part
  const int32_t c8_base = dw * kSteps;

  // Q^T fragments of the QK product, [row tile][8-dim step]. For FP16 KV step
  // s holds the head dims 8 (c8_base + s) + 2 t, + 1. A 32-bit ldmatrix element
  // of a byte stage holds the head dims 4 t .. 4 t + 3 of a 16-dim unit, so for
  // byte codecs the pair of step s is 4 t + 2 (s & 1), + 1 of the unit, in the
  // byte K stage and in the FP16 K stage alike.
  uint32_t q_frag[kWarpTiles][kSteps];

  constexpr int32_t kSoftmaxRounds = (kRowTiles == 6) ? 2 : 1;
  float r_max[kSoftmaxRounds], r_sum[kSoftmaxRounds];
#pragma unroll
  for (int32_t it = 0; it < kSoftmaxRounds; ++it) {
    r_max[it] = -FLT_MAX;
    r_sum[it] = 0.0f;
  }
  // O^T, [row tile][16-dim block][fragment]: element c of row tile * 8 + 2 t +
  // (c & 1) is head dim warp * 32 + block * 16 + (c >> 1) * 8 + g after an FP16
  // V stage, and warp * 32 + block * 16 + 2 g + (c >> 1) after a byte V stage.
  float o[kRowTiles][2][4];
#pragma unroll
  for (int32_t rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
    for (int32_t c = 0; c < 8; ++c) o[rt][c >> 2][c & 3] = 0.0f;
  }

  auto run_qkt = [&]() {
    const int32_t tok = (nh << 4) + ((lmi & 1) << 3) + lm;
    const uint4* k_row = reinterpret_cast<const uint4*>(smem.u.loop.k) +
                         tok * kTokenUnits<kByteStageK>;
    // One sum per 64-dim part of this warp.
    constexpr int32_t kWarpParts = 4 / kParts;
    float s[kWarpTiles][kWarpParts][4];
#pragma unroll
    for (int32_t i = 0; i < kWarpTiles; ++i) {
#pragma unroll
      for (int32_t c = 0; c < kWarpParts * 4; ++c) s[i][c >> 2][c & 3] = 0.0f;
    }
    // One ldmatrix.x4 (two units) holds the A operands of this many steps.
    constexpr int32_t kLoadSteps = 2 * kUnitSteps;
#pragma unroll
    for (int32_t j = 0; j < kSteps; j += kLoadSteps) {
      uint32_t k[4];
      ldmatrix_x4(
          k, k_row + kv_unit(tok, (c8_base + j) / kUnitSteps + (lmi >> 1)));
#pragma unroll
      for (int32_t h = 0; h < kLoadSteps; ++h) {
        uint32_t a0, a1;  // the 16 keys' two halves of this step
        if constexpr (kByteStageK) {
          const uint32_t lo = 2 * (h & 1);
          a0 = stage_bytes_to_half2<kCodec>(k[h & 2], lo, lo + 1);
          a1 = stage_bytes_to_half2<kCodec>(k[(h & 2) + 1], lo, lo + 1);
        } else {
          a0 = k[2 * h];
          a1 = k[2 * h + 1];
        }
#pragma unroll
        for (int32_t i = 0; i < kWarpTiles; ++i) {
          mma_m16n8k8_f16_f32(s[i][(j + h) / 8], a0, a1, q_frag[i][j + h]);
        }
      }
    }
    const int32_t col = hm_scale_pack_idx((nh << 4) + g) ^ (t << 3);
#pragma unroll
    for (int32_t i = 0; i < kWarpTiles; ++i) {
      const int32_t row = (rg * kWarpTiles + i) * 8 + 2 * t;
      const auto put = [&](int32_t slot, const float (&v)[4]) {
        float* dst = smem.u.loop.scores + slot * kScoreStride + row * 32;
        dst[col] = v[0];
        dst[32 + col] = v[1];
        dst[col ^ 8] = v[2];
        dst[32 + (col ^ 8)] = v[3];
      };
      if constexpr (kWarpParts == 1) {
        put(dw, s[i][0]);
      } else if (dw == 0) {
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) s[i][0][c] += s[i][1][c];
        put(0, s[i][0]);
      } else {
        put(1, s[i][0]);
        put(2, s[i][1]);
      }
    }
  };

  auto softmax_4 = [&](int32_t sm_w, int32_t kv_tile, int32_t cur, float& rm,
                       float& rs) -> bool {
    const int32_t sm_row = (sm_w << 2) | (lane >> 3);
    const int32_t sm_sub = lane & 7;
    const int32_t sm_c0 = ((sm_sub >> 1) << 3) | ((sm_sub & 1) << 1);
    const float4* src = reinterpret_cast<const float4*>(smem.u.loop.scores) +
                        sm_row * 8 + (sm_sub ^ (sm_row & 6));
    float4 d4 = src[0];
#pragma unroll
    for (int32_t slot = 1; slot < kScoreSlots<kRowTiles>; ++slot) {
      const float4 d = src[slot * (kScoreStride / 4)];
      d4.x += d.x;
      d4.y += d.y;
      d4.z += d.z;
      d4.w += d.w;
    }
    const float4 ks =
        kHasScales
            ? reinterpret_cast<const float4*>(smem.sc.k_scales[cur])[sm_sub]
            : make_float4(scale_log2, scale_log2, scale_log2, scale_log2);
    const float4 vs =
        kHasScales
            ? reinterpret_cast<const float4*>(smem.sc.v_scales[cur])[sm_sub]
            : ks;
    const bool tile_interior = (kBlk16Aligned || a.sliding_window <= 0) &&
                               (smem.tile_ok[cur] != 0u) &&
                               (kv_tile + 32 <= q_hi_min);
    return hm_softmax_4rows<kBlk16Aligned, kHasScales>(
        d4, ks, vs, tile_interior, smem.q_row[sm_row] >= 0, kv_tile, sm_c0,
        smem.q_lo[sm_row], smem.q_hi[sm_row], smem.valid[cur], sm_sub, rm, rs,
        smem.u.loop.p + sm_row * 32 + ((sm_sub ^ (sm_row & 6)) << 2),
        QRegSmem<kRowTiles, kCodec>::kRows * 32, &smem.row_scale[sm_row]);
  };

  auto run_softmax = [&](int32_t kv_tile, int32_t cur) {
    bool nz = false;
#pragma unroll
    for (int32_t it = 0; it < kSoftmaxRounds; ++it) {
      if (it * 8 + warp < kRowTiles * 2) {
        const bool nz_it =
            softmax_4(it * 8 + warp, kv_tile, cur, r_max[it], r_sum[it]);
        nz = nz || nz_it;
      }
    }
    if (lane == 0) smem.p_nz_w[warp] = nz ? 1u : 0u;
  };

  auto run_pv = [&]() {
#pragma unroll
    for (int32_t rt = 0; rt < kRowTiles; ++rt) {
      const float s0 = smem.row_scale[rt * 8 + 2 * t];
      const float s1 = smem.row_scale[rt * 8 + 2 * t + 1];
      if (s0 != 1.0f || s1 != 1.0f) {
#pragma unroll
        for (int32_t c = 0; c < 8; ++c) {
          o[rt][c >> 2][c & 3] *= (c & 1) ? s1 : s0;
        }
      }
    }
    if (*reinterpret_cast<const uint64_t*>(smem.p_nz_w) == 0ULL) return;
    const uint4* v_stage = reinterpret_cast<const uint4*>(smem.u.loop.v);
    const uint4* p_u4 = reinterpret_cast<const uint4*>(smem.u.loop.p);
    // The two units of this warp's 32 head dims that this lane addresses.
    const int32_t v_unit = kByteStageV ? warp * 2 + (lmi & 1) : warp * 4 + lmi;
    const int32_t p_sw = (lm >> 1) & 3;
    // One 8-key step: x is the A operand pair of the first 16 head dims, y of
    // the second.
    auto pv_step = [&](int32_t k8, uint32_t x0, uint32_t x1, uint32_t y0,
                       uint32_t y1) {
    // P^T fragments of up to four row tiles per ldmatrix.
#pragma unroll
      for (int32_t rt0 = 0; rt0 < kRowTiles; rt0 += 4) {
        constexpr int32_t kLast = (kRowTiles - 1) % 4 + 1;
        const int32_t count = (rt0 + 4 <= kRowTiles) ? 4 : kLast;
        const uint4* p_row =
            p_u4 + ((rt0 * 8 + (lmi % count) * 8 + lm) << 2) + (k8 ^ p_sw);
        uint32_t p[4], pl[4];
        const uint4* lo_row = p_row + QRegSmem<kRowTiles, kCodec>::kRows * 4;
        if (count > 2) {
          ldmatrix_x4(p, p_row);
          ldmatrix_x4(pl, lo_row);
        } else {
          uint32_t p2[2], l2[2];
          ldmatrix_x2(p2, p_row);
          ldmatrix_x2(l2, lo_row);
          p[0] = p2[0];
          p[1] = p2[1];
          pl[0] = l2[0];
          pl[1] = l2[1];
        }
#pragma unroll
        for (int32_t rt = 0; rt < count; ++rt) {
          mma_m16n8k8_f16_f32(o[rt0 + rt][0], x0, x1, p[rt]);
          mma_m16n8k8_f16_f32(o[rt0 + rt][0], x0, x1, pl[rt]);
        }
#pragma unroll
        for (int32_t rt = 0; rt < count; ++rt) {
          mma_m16n8k8_f16_f32(o[rt0 + rt][1], y0, y1, p[rt]);
          mma_m16n8k8_f16_f32(o[rt0 + rt][1], y0, y1, pl[rt]);
        }
      }
    };
    // One ldmatrix.x4.trans holds the A operands of this many 8-key steps.
    constexpr int32_t kLoadKeys = kByteStageV ? 2 : 1;
#pragma unroll
    for (int32_t k8 = 0; k8 < 4; k8 += kLoadKeys) {
      const int32_t tok = ((k8 + (kByteStageV ? lmi >> 1 : 0)) << 3) + lm;
      uint32_t v[4];
      ldmatrix_x4_trans(
          v, v_stage + tok * kTokenUnits<kByteStageV> + kv_unit(tok, v_unit));
      if constexpr (kByteStageV) {
#pragma unroll
        for (int32_t e = 0; e < 2; ++e) {
          pv_step(k8 + e, stage_bytes_to_half2<kCodec>(v[2 * e], 0, 2),
                  stage_bytes_to_half2<kCodec>(v[2 * e], 1, 3),
                  stage_bytes_to_half2<kCodec>(v[2 * e + 1], 0, 2),
                  stage_bytes_to_half2<kCodec>(v[2 * e + 1], 1, 3));
        }
      } else {
        pv_step(k8, v[0], v[1], v[2], v[3]);
      }
    }
  };

  auto load_q_frag = [&]() {
    const uint4* q_u4 = reinterpret_cast<const uint4*>(smem.u.first.q);
#pragma unroll
    for (int32_t i = 0; i < kWarpTiles; ++i) {
      if constexpr (kByteStageV) {
        // The head dim pairs of a byte codec straddle the 8-dim units that
        // ldmatrix delivers: load them as words.
        const int32_t row = (rg * kWarpTiles + i) * 8 + g;
#pragma unroll
        for (int32_t s = 0; s < kSteps; ++s) {
          const int32_t d = 8 * (c8_base + (s & ~1)) + 4 * t + 2 * (s & 1);
          q_frag[i][s] = *reinterpret_cast<const uint32_t*>(
              smem.u.first.q + row * 256 + kv_unit(row, d >> 3) * 8 + (d & 7));
        }
      } else {
        const int32_t row = (rg * kWarpTiles + i) * 8 + lm;
#pragma unroll
        for (int32_t j = 0; j < kSteps; j += 4) {
          uint32_t f[4];
          ldmatrix_x4(f, q_u4 + row * 32 + kv_unit(row, c8_base + j + lmi));
#pragma unroll
          for (int32_t m = 0; m < 4; ++m) q_frag[i][j + m] = f[m];
        }
      }
    }
  };

  auto resolve = [&](int32_t tile_base, int32_t slot, bool store_next_sh,
                     bool& valid, int64_t& sh, float& ks, float& vs,
                     bool& deferred) {
    hm_resolve_tile_issue<kCodec, kBlk16Aligned>(
        smem, seq_blocks, a.k_scales, a.v_scales, a.max_blocks_per_seq,
        num_kv_heads, kv_head, a.block_size, block_size_shift, a.softmax_scale,
        tile_kv_lo, tile_kv_hi, tid, lane, tile_base, slot, store_next_sh,
        valid, sh, ks, vs, deferred);
  };
  auto commit = [&](int32_t slot, float ks, float vs, bool deferred) {
    hm_commit_scales<kCodec, kBlk16Aligned>(smem, a.softmax_scale, tid, slot,
                                            ks, vs, deferred);
  };

  auto store_k = [&](const KvBuf& buf) {
    if constexpr (kByteStageV && !kByteStageK) {
      store_kv_stage_fp16(buf, smem.u.loop.k, ld_tok, ld_sub);
    } else {
      store_kv_stage(buf, smem.u.loop.k, ld_tok, ld_sub);
    }
  };

  // The head dim of element j of a lane's four values of a row, element j of a
  // partial row's float4 at position 32 warp + 4 g and o[..][j >> 1][2 (j & 1)
  // + (row & 1)].
  auto out_dim = [&](int32_t j) {
    return partial_dim<kByteStageV>(warp * 32 + g * 4 + j);
  };
  // After a split's last tile: its softmax state, then FP32 partials and
  // natural-log LSEs, and the output of the rows that take this split alone,
  // which goes through the dead V stage for coalesced stores.
  auto flush = [&](int32_t split) {
    __half* out_buf = smem.u.loop.v;
    if ((lane & 7) == 0) {
#pragma unroll
      for (int32_t it = 0; it < kSoftmaxRounds; ++it) {
        const int32_t sm_row = it * 32 + ((warp << 2) | (lane >> 3));
        if (sm_row < kRows) {
          smem.row_max[sm_row] = r_max[it];
          smem.row_sum[sm_row] = r_sum[it];
        }
      }
    }
    __syncthreads();

    constexpr float kVDiv =
        (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
#pragma unroll
    for (int32_t rt = 0; rt < kRowTiles; ++rt) {
      const int32_t row = rt * 8 + 2 * t;
      const float l0 = smem.row_sum[row], l1 = smem.row_sum[row + 1];
      const float inv0 = (l0 > 0.0f) ? (1.0f / (l0 * kVDiv)) : 0.0f;
      const float inv1 = (l1 > 0.0f) ? (1.0f / (l1 * kVDiv)) : 0.0f;
      if (writes_rows) {
#pragma unroll
        for (int32_t c = 0; c < 8; ++c) {
          out_buf[(row + (c & 1)) * 256 + out_dim(c >> 1)] =
              __float2half_rn(o[rt][c >> 2][c & 3] * ((c & 1) ? inv1 : inv0));
        }
      }
      // Partial rows in the order of the registers (partial_dim).
      for (int32_t odd = 0; odd < 2; ++odd) {
        const int64_t qr = smem.q_row[row + odd];
        if (qr < 0 || smem.q_direct[row + odd] >= 0) continue;
        const float inv = odd ? inv1 : inv0;
        *reinterpret_cast<float4*>(
            a.partial_o + (qr * num_splits + split) * 256 + warp * 32 + g * 4) =
            make_float4(o[rt][0][odd] * inv, o[rt][0][2 + odd] * inv,
                        o[rt][1][odd] * inv, o[rt][1][2 + odd] * inv);
      }
    }
    if (num_splits > 1 && tid < kRows) {
      const int64_t qr = smem.q_row[tid];
      if (qr >= 0 && smem.q_direct[tid] < 0) {
        constexpr float kLn2 = 0.69314718055994530942f;
        const float l = smem.row_sum[tid], m = smem.row_max[tid];
        a.partial_lse[qr * num_splits + split] =
            (l > 0.0f) ? ((m + __log2f(l)) * kLn2) : -FLT_MAX;
      }
    }
    if (writes_rows) {
      __syncthreads();
      for (int32_t idx = tid; idx < kRows * 32; idx += 256) {
        const int32_t r = idx >> 5, c8 = idx & 31;
        const int64_t qr = smem.q_row[r];
        if (qr < 0 || smem.q_direct[r] != split) continue;
        uint4 val =
            *reinterpret_cast<const uint4*>(out_buf + r * 256 + (c8 << 3));
        const int64_t at = qr * 256 + (c8 << 3);
        if (gate != nullptr) val = apply_gate_row8(val, gate + at);
        store_row8(a.output + at, val);
      }
      // The V stage is written again.
      __syncthreads();
    }
    // A row that takes several splits starts over; one that takes a single
    // split may still be before it.
#pragma unroll
    for (int32_t it = 0; it < kSoftmaxRounds; ++it) {
      const int32_t sm_row = it * 32 + ((warp << 2) | (lane >> 3));
      if (sm_row < kRows && smem.q_direct[sm_row] < 0) {
        r_max[it] = -FLT_MAX;
        r_sum[it] = 0.0f;
      }
    }
#pragma unroll
    for (int32_t rt = 0; rt < kRowTiles; ++rt) {
      const bool over0 = smem.q_direct[rt * 8 + 2 * t] < 0;
      const bool over1 = smem.q_direct[rt * 8 + 2 * t + 1] < 0;
#pragma unroll
      for (int32_t c = 0; c < 8; ++c) {
        if ((c & 1) ? over1 : over0) o[rt][c >> 2][c & 3] = 0.0f;
      }
    }
  };

  if (first_key != SplitTiles::kNone) {
    KvBuf v_buf, nk_buf;
    {
      // Q goes through shared memory: one coalesced load per split, where
      // loading the fragments directly takes eight lines per warp and step.
      uint4 q_buf[kRowTiles];
#pragma unroll
      for (int32_t rt = 0; rt < kRowTiles; ++rt) {
        const int64_t qr = smem.q_row[rt * 8 + warp];
        q_buf[rt] = (qr >= 0) ? __ldg(reinterpret_cast<const uint4*>(
                                    a.q + qr * 256 + (lane << 3)))
                              : make_uint4(0u, 0u, 0u, 0u);
      }
      bool v0 = false, def0 = false;
      int64_t sh0 = 0;
      float ks0 = 0.0f, vs0 = 0.0f;
      resolve(first_key, 0, false, v0, sh0, ks0, vs0, def0);
      KvBuf k0_buf;
      k0_buf.load(a.k_cache, sh0 << 8, ld_sub, v0);
      v_buf.load(a.v_cache, sh0 << 8, ld_sub, v0);
      store_k(k0_buf);
      commit(0, ks0, vs0, def0);
      uint4* q_u4 = reinterpret_cast<uint4*>(smem.u.first.q);
#pragma unroll
      for (int32_t rt = 0; rt < kRowTiles; ++rt) {
        q_u4[(rt * 8 + warp) * 32 + kv_unit(warp, lane)] = q_buf[rt];
      }
    }
    __syncthreads();
    load_q_frag();
    // Q of more than 32 rows reaches into the scores the QK product writes.
    if (sizeof(smem.u.first) > sizeof(smem.u.loop.k) + sizeof(smem.u.loop.v)) {
      __syncthreads();
    }
    float ks1 = 0.0f, vs1 = 0.0f;
    bool def1 = false;
    int32_t next_ordinal = ordinal;
    int32_t next_tile = tiles.next(first_key, next_ordinal);
    if (next_tile != SplitTiles::kNone) {
      bool v1 = false;
      int64_t sh1 = 0;
      resolve(next_tile, 1, true, v1, sh1, ks1, vs1, def1);
      nk_buf.load(a.k_cache, sh1 << 8, ld_sub, v1);
    }
    run_qkt();
    if (next_tile != SplitTiles::kNone) commit(1, ks1, vs1, def1);
    __syncthreads();

    int32_t cur = 0;
    for (int32_t kv_tile = first_key; kv_tile != SplitTiles::kNone;) {
      const int32_t nxt = cur ^ 1;
      int32_t after_ordinal = next_ordinal;
      const int32_t after_tile = tiles.next(next_tile, after_ordinal);
      store_kv_stage(v_buf, smem.u.loop.v, ld_tok, ld_sub);
      if (next_tile != SplitTiles::kNone) {
        store_k(nk_buf);
        v_buf.load(a.v_cache, smem.next_sh[ld_tok] << 8, ld_sub,
                   smem.valid[nxt][ld_tok] != 0u);
      }
      run_softmax(kv_tile, cur);
      __syncthreads();

      float ks2 = 0.0f, vs2 = 0.0f;
      bool def2 = false;
      if (after_tile != SplitTiles::kNone) {
        bool v2 = false;
        int64_t sh2 = 0;
        resolve(after_tile, cur, true, v2, sh2, ks2, vs2, def2);
        nk_buf.load(a.k_cache, sh2 << 8, ld_sub, v2);
      }
      run_pv();
      if (next_tile == SplitTiles::kNone || next_ordinal != ordinal) {
        flush(tiles.split(ordinal));
      }
      if (next_tile != SplitTiles::kNone) {
        run_qkt();
        if (after_tile != SplitTiles::kNone) commit(cur, ks2, vs2, def2);
        __syncthreads();
        cur = nxt;
      }
      kv_tile = next_tile;
      ordinal = next_ordinal;
      next_tile = after_tile;
      next_ordinal = after_ordinal;
    }
  }
}

// The grid is one dimension of CTAs, each of which finds its unit itself.
// kLargeTiles is the block of a long sequence; a short one takes blocks of
// eight or sixteen rows.
template <int kLargeTiles, OnecatKvCodec kCodec, bool kBlk16Aligned>
__global__ __launch_bounds__(
    256,
    (kCtasPerSm<
        kLargeTiles,
        kCodec>)) void gqa_grouped_d256_sm75_kernel(GqaD256Args a,
                                                    const __half* __restrict__ gate,
                                                    int32_t block_size_shift) {
  extern __shared__ uint4 smem_raw[];
  const GqaD256Unit unit =
      unit_of_block(a, static_cast<int32_t>(blockIdx.x), kLargeTiles * 8,
                    reinterpret_cast<GqaD256Seq*>(smem_raw));
  if (unit.seq < 0) return;
  if constexpr (kLargeTiles > 1) {
    static_assert(sizeof(QRegSmem<1, kCodec>) <=
                  sizeof(QRegSmem<kLargeTiles, kCodec>));
    if (unit.rows == 8) {
      gqa_d256_unit<1, kCodec, kBlk16Aligned>(a, gate, block_size_shift, unit,
                                              smem_raw);
      return;
    }
  }
  if constexpr (kLargeTiles > 2) {
    static_assert(sizeof(QRegSmem<2, kCodec>) <=
                  sizeof(QRegSmem<kLargeTiles, kCodec>));
    if (unit.rows == 16) {
      gqa_d256_unit<2, kCodec, kBlk16Aligned>(a, gate, block_size_shift, unit,
                                              smem_raw);
      return;
    }
  }
  gqa_d256_unit<kLargeTiles, kCodec, kBlk16Aligned>(a, gate, block_size_shift,
                                                    unit, smem_raw);
}

// One CTA per output row that takes several splits: the softmax of their LSEs
// (a split without a key of the row has none and no weight),
// then warp w adds the partials of the splits w, w + 8, ..., lane l holding the
// elements from 8 l on.
template <bool kByteStageV>
__global__ __launch_bounds__(256, 4) void gqa_grouped_combine_sm75_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_lse,
    __half* __restrict__ output, const __half* __restrict__ gate,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t num_q_heads, int32_t num_splits, int32_t sliding_window,
    bool is_causal) {
  __shared__ float s_w[256];
  __shared__ float s_wmax[8];
  __shared__ float s_wsum[8];
  __shared__ float s_inv_denom;
  __shared__ float s_red[8][256];

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const int64_t row = static_cast<int64_t>(tok) * num_q_heads + q_head;
  const int64_t row_base = row * num_splits;

  // A row whose keys lie in one split is written by it.
  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t kv_len = __ldg(seq_lens + seq);
  int32_t lo, hi;
  row_window(kv_len - q_len + (tok - q_start), kv_len, sliding_window,
             is_causal, lo, hi);
  const RowSplits row_sp = row_splits(lo, hi, num_splits);
  if (row_sp.count == 1) return;
  const auto has_keys = [&](int32_t sp) {
    const int32_t i = sp - row_sp.first;
    return sp < num_splits && (i < 0 ? i + num_splits : i) < row_sp.count;
  };
  const auto split_lse = [&](int32_t sp) {
    return has_keys(sp) ? __ldg(partial_lse + row_base + sp) : -FLT_MAX;
  };

  // The first partial of each warp is on its way while the weights are made.
  const auto partial = [&](int32_t sp) {
    return reinterpret_cast<const float4*>(partial_o + (row_base + sp) * 256 +
                                           lane * 8);
  };
  float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v1 = v0;
  if (has_keys(warp)) {
    v0 = __ldg(partial(warp));
    v1 = __ldg(partial(warp) + 1);
  }

  float inv_denom = 0.0f;
  if (num_splits <= 32) {
    // One warp takes the softmax of the splits.
    if (warp == 0) {
      const float v = split_lse(lane);
      const float valid_v = (v > -1e30f) ? v : -FLT_MAX;
      const float m_max = warp_reduce_max(valid_v);
      const float w0 = (valid_v > -1e30f) ? __expf(valid_v - m_max) : 0.0f;
      const float denom = warp_reduce_sum(w0);
      if (lane < num_splits) {
        s_w[lane] = w0;
      }
      if (lane == 0) {
        s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
      }
    }
    __syncthreads();
    inv_denom = s_inv_denom;
  } else {
    float v_reg = -FLT_MAX;
    float local_max = -FLT_MAX;
    if (tid < num_splits) {
      v_reg = split_lse(tid);
      if (v_reg > -1e30f) {
        local_max = v_reg;
      }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
      s_wmax[warp] = local_max;
    }
    __syncthreads();

    const float m_max =
        fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
              fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));

    float local_sum = 0.0f;
    if (tid < num_splits) {
      const float w = (v_reg > -1e30f) ? __expf(v_reg - m_max) : 0.0f;
      s_w[tid] = w;
      local_sum = w;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
      s_wsum[warp] = local_sum;
    }
    __syncthreads();

    const float denom = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                        ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
    inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }

  float acc[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;
  for (int32_t sp = warp; sp < num_splits; sp += 8) {
    const float w = s_w[sp];
    if (w > 0.0f) {
      if (sp != warp) {
        v0 = __ldg(partial(sp));
        v1 = __ldg(partial(sp) + 1);
      }
      acc[0] = fmaf(w, v0.x, acc[0]);
      acc[1] = fmaf(w, v0.y, acc[1]);
      acc[2] = fmaf(w, v0.z, acc[2]);
      acc[3] = fmaf(w, v0.w, acc[3]);
      acc[4] = fmaf(w, v1.x, acc[4]);
      acc[5] = fmaf(w, v1.y, acc[5]);
      acc[6] = fmaf(w, v1.z, acc[6]);
      acc[7] = fmaf(w, v1.w, acc[7]);
    }
  }
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) s_red[warp][lane * 8 + i] = acc[i];
  __syncthreads();

  // Element by element: the output and the gate may be only 2-byte aligned.
  const float total =
      (((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) +
       ((s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid]))) *
      inv_denom;
  const int64_t at = row * 256 + partial_dim<kByteStageV>(tid);
  output[at] = (gate != nullptr)
                   ? paged_attn_apply_gate_f32(total, __ldg(gate + at))
                   : __float2half_rn(total);
}

template <int kRowTiles, OnecatKvCodec kCodec, bool kBlk16Aligned>
OnecatStatus launch_rows(dim3 grid, const GqaD256Args& args, const __half* gate,
                         int32_t block_size_shift, cudaStream_t stream) {
  constexpr size_t kSmemBytes = sizeof(QRegSmem<kRowTiles, kCodec>);
  static std::atomic<uint32_t> s_smem_mask{0u};
  int device = 0;
  cudaGetDevice(&device);
  const uint32_t bit = 1u << (device & 31);
  if ((s_smem_mask.load(std::memory_order_acquire) & bit) == 0u) {
    const cudaError_t err = cudaFuncSetAttribute(
        gqa_grouped_d256_sm75_kernel<kRowTiles, kCodec, kBlk16Aligned>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return onecat::detail::check_cuda(err, "gqa_grouped_d256_sm75");
    }
    s_smem_mask.fetch_or(bit, std::memory_order_release);
  }
  gqa_grouped_d256_sm75_kernel<kRowTiles, kCodec, kBlk16Aligned>
      <<<grid, 256, kSmemBytes, stream>>>(args, gate, block_size_shift);
  return check_kernel_launch("gqa_grouped_d256_sm75");
}

// The split-K partials of a call in its workspace: `num_splits` FP32 rows and
// natural-log LSEs per output row. One split and none of them when the call has
// no workspace.
struct GqaD256Splits {
  int32_t num_splits = 1;
  float* partial_o = nullptr;
  float* partial_lse = nullptr;
};

// `splits`, halved until they fit the workspace.
GqaD256Splits fit_splits(const OnecatPagedAttnDesc* desc, int32_t splits) {
  GqaD256Splits out;
  if (desc->workspace == nullptr) return out;
  // Room for a step of up to kDecodeTokens tokens per sequence, the longest one
  // that takes the decode path, so that a decode step and a verify step of the
  // same sequences end up with the same count.
  constexpr int32_t kDecodeTokens = 16;
  const int64_t fit_rows =
      static_cast<int64_t>(
          std::max(desc->num_tokens, kDecodeTokens * desc->num_seqs)) *
      desc->num_q_heads;
  const int64_t rows =
      static_cast<int64_t>(desc->num_tokens) * desc->num_q_heads;
  const auto partial_o_bytes = [&](int64_t n_rows, int32_t n) {
    return (static_cast<size_t>(n_rows) * n * desc->head_dim * sizeof(float) +
            255u) &
           ~static_cast<size_t>(255u);
  };
  for (; splits > 1; splits /= 2) {
    const size_t need = partial_o_bytes(fit_rows, splits) +
                        static_cast<size_t>(fit_rows) * splits * sizeof(float);
    if (need <= desc->workspace_bytes) {
      out.num_splits = splits;
      out.partial_o = static_cast<float*>(desc->workspace);
      out.partial_lse =
          reinterpret_cast<float*>(static_cast<uint8_t*>(desc->workspace) +
                                   partial_o_bytes(rows, splits));
      break;
    }
  }
  return out;
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_d256(const OnecatPagedAttnDesc* desc, const __half* gate,
                         cudaStream_t cu_stream) {
  const int32_t group_rows =
      desc->max_q_len * (desc->num_q_heads / desc->num_kv_heads);
  // Grouped query rows per CTA of a long sequence.
  const int32_t row_tile = group_rows <= 8    ? 8
                           : group_rows <= 16 ? 16
                           : group_rows <= 32 ? 32
                           : group_rows <= 48 ? 48
                                              : 32;
  // One split per SM and KV head of a sequence. The count follows from the
  // card, the KV heads and, if the workspace is too small for it, the number of
  // sequences, never from the query tokens of a step.
  int device = 0;
  cudaGetDevice(&device);
  const int32_t sms = device_sm_count_cached(device);
  GqaD256Splits splits =
      fit_splits(desc, std::clamp(sms / desc->num_kv_heads, 1, kMaxSplits));
  // No more splits than the longest sequence has keys for: a short call then
  // needs no combine kernel. The splits left out hold no key, so that this
  // changes no bit. A captured graph passes its capacity and keeps them all.
  if (desc->max_kv_len > 0) {
    splits.num_splits =
        desc->max_kv_len <= kOneUnitKeys
            ? 1
            : std::min(splits.num_splits, (desc->max_kv_len + 31) / 32);
  }

  GqaD256Args args{};
  args.q = static_cast<const __half*>(desc->q);
  args.k_cache = desc->k_cache;
  args.v_cache = desc->v_cache;
  args.k_scales = static_cast<const float*>(desc->k_scales);
  args.v_scales = static_cast<const float*>(desc->v_scales);
  args.block_table = desc->block_table;
  args.seq_lens = desc->seq_lens;
  args.query_start_loc = desc->query_start_loc;
  args.output = static_cast<__half*>(desc->output);
  args.partial_o = splits.partial_o;
  args.partial_lse = splits.partial_lse;
  args.max_blocks_per_seq = desc->max_blocks_per_seq;
  args.num_q_heads = desc->num_q_heads;
  args.num_kv_heads = desc->num_kv_heads;
  args.gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  args.ratio_inverse =
      (1u << kRatioShift) / static_cast<uint32_t>(args.gqa_ratio) + 1u;
  args.block_size = desc->block_size;
  args.sliding_window = desc->sliding_window;
  args.softmax_scale = desc->softmax_scale;
  args.is_causal = desc->is_causal;
  args.num_splits = splits.num_splits;
  args.num_seqs = desc->num_seqs;
  args.places =
      sms * gqa_d256_ctas_per_sm(row_tile / 8, kCodec != ONECAT_KV_FP16);
  // As many CTAs as the card runs at once, at least one per unit when every
  // sequence takes blocks of eight rows, at most one per unit and split.
  const int32_t most_units =
      desc->num_seqs * desc->num_kv_heads * ((group_rows + 7) / 8);
  const dim3 grid(static_cast<unsigned>(
      std::clamp(args.places, most_units, most_units * splits.num_splits)));

  const int32_t block_size_shift = compute_pow2_shift(desc->block_size);
  const bool blk16 = desc->block_size == 16 && desc->sliding_window <= 0;
  const auto launch = [&]<int kRowTiles>() {
    return blk16 ? launch_rows<kRowTiles, kCodec, true>(
                       grid, args, gate, block_size_shift, cu_stream)
                 : launch_rows<kRowTiles, kCodec, false>(
                       grid, args, gate, block_size_shift, cu_stream);
  };
  const OnecatStatus st = row_tile == 8    ? launch.template operator()<1>()
                          : row_tile == 16 ? launch.template operator()<2>()
                          : row_tile == 32 ? launch.template operator()<4>()
                                           : launch.template operator()<6>();
  if (st != ONECAT_OK || splits.num_splits == 1) return st;
  const dim3 rows_grid(static_cast<unsigned>(desc->num_q_heads),
                       static_cast<unsigned>(desc->num_tokens));
  gqa_grouped_combine_sm75_kernel<kByteV<kCodec>>
      <<<rows_grid, 256, 0, cu_stream>>>(splits.partial_o, splits.partial_lse,
                                         args.output, gate, desc->seq_lens,
                                         desc->query_start_loc, desc->num_seqs,
                                         desc->num_q_heads, splits.num_splits,
                                         desc->sliding_window, desc->is_causal);
  return check_kernel_launch("gqa_grouped_combine_sm75");
}

}  // namespace

namespace attn_detail {

OnecatStatus launch_gqa_grouped_sm75(const OnecatPagedAttnDesc* desc,
                                     const void* gate, cudaStream_t cu_stream) {
  const bool has_scales =
      desc->k_scales != nullptr && desc->v_scales != nullptr;
  // A short prompt whose every key is a query keeps its kernel, which goes
  // through a few keys per row faster. No decode or verify step is like that.
  if (desc->max_q_len < 1 || desc->max_q_len == desc->max_kv_len ||
      !gqa_grouped_serves(desc->num_seqs, desc->head_dim,
                          desc->num_q_heads / desc->num_kv_heads,
                          desc->kv_codec, has_scales, desc->is_causal,
                          desc->sliding_window)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const __half* g = static_cast<const __half*>(gate);
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_d256<ONECAT_KV_FP16>(desc, g, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_d256<ONECAT_KV_INT8_PER_TOKEN_HEAD>(desc, g, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_d256<ONECAT_KV_FP8_E4M3>(desc, g, cu_stream);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace attn_detail
}  // namespace onecat::sm75
