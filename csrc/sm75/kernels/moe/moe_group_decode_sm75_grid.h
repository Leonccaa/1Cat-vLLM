// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) expert-grouped NVFP4 MoE decode kernels: which calls they take
// and the shape of their launches, as pure host functions a test can pin.
#pragma once

namespace onecat::sm75::moe_detail {

// Geometry of a call. `groups` is the capacity of the expert groups of the plan.
struct GroupDecodeDims {
  int tokens;
  int top_k;
  int groups;
  int hidden;
  int inter;
};

// Token limits of the grouped forward. From 5 tokens on main's W2 sums in
// another order than up to 4, and from 8 tokens on main takes its tile path,
// whose bytes a prefill chunk of any size has to keep, so the new kernels serve
// 5 to 7 tokens.
constexpr int kDecodeMinTokens = 5;
constexpr int kDecodeMaxTokens = 7;
// Below this intermediate size main sums 1 to 7 tokens in one order.
constexpr int kDecodeMinInter = 128;
// The weights of one expert must be large enough to pay for the plan.
constexpr long long kDecodeMinWeights = 15LL << 17;  // hidden x inter

// 5 to 7 tokens with large experts and at most one routed slot per expert.
// `capacity` is the number of experts the slots can spread over.
constexpr bool decode_takes(int tokens, int top_k, int capacity, int hidden,
                            int inter) {
  const long long slots = static_cast<long long>(tokens) * top_k;
  if (hidden % 32 != 0 || inter % 32 != 0 || inter < kDecodeMinInter ||
      slots > capacity) {
    return false;
  }
  return tokens >= kDecodeMinTokens && tokens <= kDecodeMaxTokens &&
         static_cast<long long>(hidden) * inter >= kDecodeMinWeights;
}

// The skinny entry points have faster kernels of their own to compete with: the
// grouped ones win from two token blocks on and only for small experts.
constexpr int kSkinnyDecodeMinTokens = 16;
constexpr int kSkinnyDecodeMaxTokens = 64;
constexpr long long kSkinnyDecodeWeightsEnd = 1LL << 19;  // hidden x inter

// 16 to 64 tokens with at most one routed slot per expert and small experts.
constexpr bool skinny_decode_takes(int tokens, int top_k, int capacity,
                                   int hidden, int inter) {
  const long long slots = static_cast<long long>(tokens) * top_k;
  return hidden % 32 == 0 && inter % 32 == 0 && slots <= capacity &&
         tokens >= kSkinnyDecodeMinTokens && tokens <= kSkinnyDecodeMaxTokens &&
         static_cast<long long>(hidden) * inter < kSkinnyDecodeWeightsEnd;
}

constexpr int kDecodeTokensPerBlock = 8;  // the n8 side of one weight pass
// CTAs per SM of the instances: the bound sets the register budget.
constexpr int kDecodeW13CtasPerSm = 4;      // four K slices per tile pair
constexpr int kDecodeW13CtasPerSmWide = 3;  // eight K slices per tile pair
constexpr int kDecodeW2CtasPerSm = 6;

// Items are equal (one weight pass each) while no group can hold more tokens
// than one token block.
constexpr bool decode_equal_items(const GroupDecodeDims& g) {
  return g.tokens <= kDecodeTokensPerBlock;
}

// Two groups per CTA if the launch would run as one full wave and a second one
// of less than half the resident CTAs.
constexpr int decode_items_per_cta(int items, int resident) {
  return items > resident && 2 * items < 3 * resident ? 2 : 1;
}

constexpr int decode_grid_rows(int groups, int items_per_cta) {
  return (groups + items_per_cta - 1) / items_per_cta;
}

struct GroupDecodeLaunch {
  int ctas_per_sm;
  int items_per_cta;
};

constexpr GroupDecodeLaunch decode_w13_launch(const GroupDecodeDims& g,
                                              int sm_count) {
  const int items = (g.inter >> 5) * g.groups;
  if (!decode_equal_items(g)) {
    // The wide instance, except where only the narrow one holds all items at
    // once.
    const bool one_narrow_wave = items > kDecodeW13CtasPerSmWide * sm_count &&
                                 items <= kDecodeW13CtasPerSm * sm_count;
    return {one_narrow_wave ? kDecodeW13CtasPerSm : kDecodeW13CtasPerSmWide, 1};
  }
  return {kDecodeW13CtasPerSm,
          decode_items_per_cta(items, kDecodeW13CtasPerSm * sm_count)};
}

// `strip_ctas`: CTAs per expert group of the column strip (four 32-column tiles
// each).
constexpr GroupDecodeLaunch decode_w2_launch(const GroupDecodeDims& g,
                                             int strip_ctas, int sm_count) {
  if (!decode_equal_items(g)) return {kDecodeW2CtasPerSm, 1};
  return {kDecodeW2CtasPerSm,
          decode_items_per_cta(strip_ctas * g.groups,
                               kDecodeW2CtasPerSm * sm_count)};
}

}  // namespace onecat::sm75::moe_detail
