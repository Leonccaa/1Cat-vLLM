// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Group split of the decode path of the grouped NVFP4 MoE: whether the routed
// expert groups of one call run as two halves on two streams. One W13 launch
// runs `groups * blocks per group` blocks and the card holds `sms * resident`
// of them at once; beyond one wave the last wave is partly empty and the
// staircase of the W13 and W2 times follows. Two halves let the tail of one
// half be filled with blocks of the other. The rule is a pure function of its
// inputs (the one place of the rule), shared by skinny_moe_nvfp4_w2.cu and the
// test that checks the split was taken; the launch facts it reads (resident
// blocks, grid shape, dispatch condition) live here too, next to it. STRICT
// HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>

#include "skinny_moe_common.cuh"

namespace onecat::sm70::nvfp4_moe_detail {

// Resident blocks per SM the decode W13 kernel is compiled for
// (`__launch_bounds__` minimum): up to 8 token rows (one pass) and the wider
// row-reuse variant.
inline constexpr int kW13MinBlocksOneRowPass = 3;
inline constexpr int kW13MinBlocksRowReuse = 2;

// What the kernels compiled to: the blocks that are resident on one SM of
// `device` (registers, shared memory and threads of the compiled kernel
// against the limits of the device), the least and the most over the kernels
// the VEC4 decode dispatch launches for up to 8 rows (`one_row_pass`) or
// above. The launch bounds only promise the minimum; a kernel that needs
// fewer registers than they allow is resident more often, and the wave model
// of decide_group_split would count too few blocks a wave. The test holds
// both numbers against the constants above, on every card it runs on.
struct W13ResidentBlocks {
  int32_t least, most;
};
OnecatStatus w13_vec4_resident_blocks(int32_t device, bool one_row_pass,
                                      W13ResidentBlocks* out);

// The row-reuse kernel (more than 8 rows) multiplies the grid of a group by `1
// << z_shift`.
inline int w13_z_shift(int32_t rows) {
  return (rows <= 16) ? 0 : ((rows <= 64) ? 1 : ((rows <= 256) ? 2 : 3));
}

// The decode W13 launches (the two kernels above) serve VEC4 weights with H a
// multiple of 256 and at most 512 rows; every other call runs the generic W13
// kernel.
inline bool w13_uses_vec4_dispatch(bool vec4_interleaved, int32_t hidden,
                                   int32_t rows) {
  return vec4_interleaved && (hidden % 256) == 0 && rows <= 512;
}

// The 1-kernel fused W2 path of the flagship / Flash-Next shapes; it has no
// workspace stage.
inline bool w2_uses_fused_m8(int32_t M, int32_t H, int32_t I, int32_t tk) {
  const bool flagship = (H == 2048 && I == 128 && tk == 8);
  const bool flashnext = (H == 2560 && tk == 10 && I == 160);
  return M <= 8 && (flagship || flashnext);
}

// 32-column tiles of the W2 workspace that fit one strip (all tiles = one
// strip, one kernel and one reduce). 0 when the workspace cannot hold even one
// pass.
inline int32_t w2_ws_strip_tiles(int32_t S, int32_t M, int32_t H,
                                 bool has_shared, size_t workspace_bytes) {
  using onecat::sm70::skinny_moe_detail::align256;
  const int32_t total_tiles = H >> 5;
  const size_t tile_bytes =
      align256(static_cast<size_t>(S) * 32u * sizeof(half)) +
      (has_shared ? align256(static_cast<size_t>(M) * 32u * sizeof(half)) : 0u);
  if (workspace_bytes < tile_bytes) return 0;
  const size_t full_y =
      align256(static_cast<size_t>(S) * static_cast<size_t>(H) * sizeof(half));
  const size_t full_sh = has_shared
                             ? align256(static_cast<size_t>(M) *
                                        static_cast<size_t>(H) * sizeof(half))
                             : 0u;
  if (workspace_bytes >= full_y + full_sh) return total_tiles;
  const size_t bytes_per_tile =
      static_cast<size_t>(S) * 32u * 2u +
      (has_shared ? static_cast<size_t>(M) * 32u * 2u : 0u);
  const size_t usable =
      workspace_bytes > 512u ? (workspace_bytes - 512u) : workspace_bytes;
  int32_t strip_tiles = std::max<int32_t>(
      1, std::min<int32_t>(total_tiles,
                           static_cast<int32_t>(usable / bytes_per_tile)));
  if (strip_tiles >= 4) strip_tiles &= ~3;
  return strip_tiles;
}

// Stages of the W2 launcher: its kernel writes the per-slot partials into the
// workspace, its reduce sums them into the output. The grouped forward runs
// the kernel of two group halves concurrently and the reduce once after the
// join; every other caller runs both. A single stage exists for the
// single-strip workspace route without a shared expert only: the launcher
// rejects it for the fused M8 route, for a workspace of several strips or
// none, for the direct push and for a descriptor with a shared expert (its
// blocks belong to the kernel stage of the whole call, not of one half).
enum class W2Stage { kKernelAndReduce, kKernelOnly, kReduceOnly };

// The W2 launcher of skinny_moe_nvfp4_w2.cu behind onecat_moe_skinny_nvfp4_w2
// and the grouped forward.
OnecatStatus launch_skinny_nvfp4_w2_ex(const OnecatMoeSkinnyNvfp4W2Desc* d,
                                       const float* per_expert_scale,
                                       OnecatStream stream, W2Stage stage);

// Byte offsets inside the workspace of the decode path: the plan arrays (counts
// at 0, then perm, the group ids, the group offsets), the W13 output `inter`
// and the rest for the W2 stage.
struct DecodeWorkspaceLayout {
  size_t perm, gids, goff, inter, w2;
};

inline DecodeWorkspaceLayout decode_workspace_layout(int32_t S, int32_t E,
                                                     int32_t max_groups,
                                                     int32_t I) {
  using onecat::sm70::skinny_moe_detail::align256;
  DecodeWorkspaceLayout l{};
  l.perm = align256(static_cast<size_t>(E) * 4u);
  l.gids = l.perm + align256(static_cast<size_t>(S) * 4u);
  l.goff = l.gids + align256(static_cast<size_t>(max_groups) * 4u);
  l.inter = l.goff + align256(static_cast<size_t>(max_groups + 1) * 4u);
  l.w2 = l.inter + align256(static_cast<size_t>(S) * static_cast<size_t>(I) *
                            sizeof(half));
  return l;
}

struct GroupSplitQuery {
  bool stream_can_branch;  // the stream has fork/join resources
  int32_t rows;            // M
  int32_t hidden;          // H
  int32_t inter;           // I
  int32_t top_k;
  int32_t
      max_groups;  // min(M * top_k, experts): the group capacity of the plan
  bool vec4_interleaved;      // weight layout of the call
  size_t w2_workspace_bytes;  // workspace behind the plan arrays
};

// Where the split pays off. It costs a fork, a join and two launches more
// (about 4 us a call on a Tesla V100) and wins what the tail of a wave leaves
// idle, which grows with the time one W13 block runs: a block walks all H
// inputs of its 32 outputs. The groups are halved by count, not by work, so
// the halves even out only when there are enough of them. V100 sweeps (80 SMs,
// interleaved A/B graph times, random routing; H 512 to 8192, I 128 to 2048, 8
// to 512 experts, top-2 to top-10) measured:
//  - 2 to 8 rows (the one-pass W13 kernel: every block runs one pass whatever
//    the routing): a gain from H 3072 on when the plan can hold 16 groups,
//    about even at H 2048, a loss below;
//  - one row and 9 to 143 rows: no gain that pays the fork, or one that turns
//    into a loss when the rows share their experts;
//  - wide calls, up to the 512 rows of the decode dispatch: a gain from 144
//    rows on for H 3072 and more and from 224 rows on below, when the plan can
//    hold 32 groups; with 8 or 16 experts the split lost up to 16 %.
// The routed groups are known only on the device: rows that share their
// experts route fewer groups than the plan can hold, down to top_k. With 8 to
// 15 routed groups (H 4096, I 2048, top-8, 2 to 8 rows) the split measured
// between 2 % faster and 3 % slower, the cost of the fork where the waves are
// full; from 16 routed groups on it was faster or even. A wide call of 8
// groups (144 and 224 rows) measured up to 5 % slower with the split.
inline constexpr int32_t kSplitMinRows = 2;
inline constexpr int32_t kSplitLongBlockMinHidden = 3072;
inline constexpr int32_t kSplitLowBandMaxRows = 8;
inline constexpr int32_t kSplitLowBandMinGroups = 16;
inline constexpr int32_t kSplitWideMinRowsLongBlock = 144;
inline constexpr int32_t kSplitWideMinRows = 224;
inline constexpr int32_t kSplitWideMinGroups = 32;
inline bool split_pays_off(int32_t rows, int32_t hidden, int32_t max_groups) {
  const bool long_block = hidden >= kSplitLongBlockMinHidden;
  if (rows <= kSplitLowBandMaxRows)
    return long_block && rows >= kSplitMinRows &&
           max_groups >= kSplitLowBandMinGroups;
  const int32_t wide_min_rows =
      long_block ? kSplitWideMinRowsLongBlock : kSplitWideMinRows;
  return rows >= wide_min_rows && max_groups >= kSplitWideMinGroups;
}

// Whether the launches of a call can run as two halves at all: the stream can
// branch, W2 takes the single-strip workspace route (the fused M8 route has no
// workspace stage, several strips share one workspace) and W13 is the VEC4
// decode dispatch, the kernel the wave model describes.
inline bool split_route_exists(const GroupSplitQuery& q) {
  const int32_t slots = q.rows * q.top_k;
  const bool w2_single_strip =
      !w2_uses_fused_m8(q.rows, q.hidden, q.inter, q.top_k) &&
      w2_ws_strip_tiles(slots, q.rows, q.hidden, false, q.w2_workspace_bytes) ==
          (q.hidden >> 5);
  return q.stream_can_branch && w2_single_strip &&
         w13_uses_vec4_dispatch(q.vec4_interleaved, q.hidden, q.rows);
}

// The exclusions that need no device query: no route for two halves, or a call
// the split does not pay off for.
inline bool split_is_possible(const GroupSplitQuery& q) {
  return split_route_exists(q) &&
         split_pays_off(q.rows, q.hidden, q.max_groups);
}

// Whether the call runs as two halves (the plan kernel then lays the groups
// out as two windows). `sm_count` is the SM count of the device the call runs
// on. The routed groups are known only on the device, so the split is decided
// on a lower bound: the top_k experts of one token are distinct, hence every
// call has at least top_k groups. The call is split when
// that least number is two or more and exceeds the groups one wave holds (SMs
// x resident blocks / blocks of one group, the row-reuse grid of a wide call
// included): then the call needs more than one wave and, with valid routing
// ids, each half holds a group. A call whose groups may fit one wave keeps the
// single stream, however many groups it has in the end. The row-reuse grid of
// a wide call can give one group more blocks than one wave holds;
// `groups_per_wave` is then 0. Ids outside the expert range or repeated within
// a token can leave fewer groups than top_k, down to none: the launches of an
// empty half then find no selection and the output is the same.
inline bool decide_group_split(const GroupSplitQuery& q, int32_t sm_count) {
  if (!split_is_possible(q)) return false;
  const int32_t resident_per_sm =
      (q.rows <= 8) ? kW13MinBlocksOneRowPass : kW13MinBlocksRowReuse;
  const int32_t blocks_per_group = (q.inter >> 5) << w13_z_shift(q.rows);
  const int32_t groups_per_wave = sm_count * resident_per_sm / blocks_per_group;
  const int32_t least_groups = std::min(q.top_k, q.max_groups);
  return least_groups >= 2 && least_groups > groups_per_wave;
}

}  // namespace onecat::sm70::nvfp4_moe_detail
