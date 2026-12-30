// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Split-KV count of the Turing FA2 paged prefill (head_dim 128 and 256, FP16 KV in pages of 16):
// a host function of the grid the launch would run, tested without a card.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onecat::sm75 {

// The grid of one launch. CTAs start in grid order, query heads fastest, then query tile (the last
// one first if causal), then split, then sequence. The planner schedules one sequence, each CTA on
// the CTA slot that is free first.
struct Fa2SplitGrid {
  int32_t q_len;    // query tokens per sequence, 1..kv_len; the longest of the call
  int32_t kv_len;   // keys per sequence, the longest of the call
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t num_seqs;
  int32_t kv_tile;  // keys per iteration of the kernel's KV loop
  int32_t slots;    // CTAs resident at once: SMs of the stream x CTAs per SM, at least 1
  int32_t sms;      // SMs of the stream, at least 1
  int32_t card_sms;        // SMs of the card, partition or not, at least 1
  int32_t sliding_window;  // keys a token sees, 0: all
  bool is_causal;
};

// Costs in units of one KV tile of one CTA, fitted on a Quadro RTX 8000 (72 SMs) to the times of
// the split counts below, on 272 grids of head_dim 128 and 256.
inline constexpr double kFa2CtaOverheadTiles = 5.0;    // prologue + epilogue of a CTA
inline constexpr double kFa2CombineRowTiles = 0.035;   // per output row and split, on one SM
// The second kernel launch of a split call, whatever its size. Where the parts save a single KV tile
// or less they have been measured slower than unsplit, so this is one tile.
inline constexpr double kFa2CombineFixedTiles = 1.0;
// The time all SMs together take to read one KV tile of one KV head from memory, counted once for
// every query tile that reads it: with many KV heads at head_dim 128 the grid waits for its keys,
// and more parts did not end sooner.
inline constexpr double kFa2KvReadTiles = 0.03;
inline constexpr int32_t kFa2QueryTileRows = 64;
// The counts the planner chooses from, ascending. Each split adds a row of partials to the
// workspace and a term to the combine pass.
inline constexpr int32_t kFa2SplitCounts[] = {1, 2, 3, 4, 6, 8, 12, 16};
inline constexpr int32_t kFa2MaxSplits = 16;
// From this many keys fa2_wave_splits splits, and its count is taken; below, its count is 1.
inline constexpr int32_t kFa2WaveMinKv = 8192;
// A grid is split only if the schedule then ends this much earlier than unsplit.
inline constexpr double kFa2MinGain = 0.01;

// The CTA slots, grouped by the time at which they become free.
class Fa2SlotSchedule {
 public:
  void reset(int32_t slots) {
    free_.clear();
    free_.push_back({0.0, slots});
    head_ = 0;
  }

  // `count` CTAs of length `duration`, in grid order.
  void run(int32_t count, double duration) {
    while (count > 0) {
      const Group first = free_[head_];
      const int32_t taken = std::min(count, first.slots);
      count -= taken;
      if (taken == first.slots) {
        ++head_;
      } else {
        free_[head_].slots -= taken;
      }
      const double done = first.time + duration;
      std::size_t at = free_.size();
      while (at > head_ && free_[at - 1].time > done) --at;
      if (at > head_ && free_[at - 1].time == done) {
        free_[at - 1].slots += taken;
      } else {
        free_.insert(free_.begin() + static_cast<std::ptrdiff_t>(at), {done, taken});
      }
    }
  }

  double end() const { return free_.back().time; }

 private:
  struct Group {
    double time;
    int32_t slots;
  };
  std::size_t head_ = 0;     // groups before it are used up
  std::vector<Group> free_;  // ascending by time from head_
};

// The split count of a grid of `ctas` unsplit CTAs by full waves of the SMs: from kFa2WaveMinKv
// keys and below four waves, up to four parts, each only if it fills the last wave 3 % better.
inline int32_t fa2_wave_splits(int64_t ctas, int32_t sms, int32_t kv_len, int32_t max_splits) {
  if (kv_len < kFa2WaveMinKv || ctas >= int64_t{4} * sms) return 1;
  auto fill = [&](int64_t c) {
    return static_cast<float>(c) / static_cast<float>((c + sms - 1) / sms * sms);
  };
  int32_t split_k = 1;
  float best = fill(ctas);
  for (int32_t s = 2; s <= std::min(4, max_splits); ++s) {
    if (fill(ctas * s) > best + 0.03f) {
      best = fill(ctas * s);
      split_k = s;
    }
  }
  return split_k;
}

// The split count of a grid. With one sequence and fewer than kFa2WaveMinKv keys it is the smallest
// of kFa2SplitCounts up to max_splits with the lowest estimated time: the time at which the last CTA
// ends on the slots of the stream, plus the combine pass. All other grids get fa2_wave_splits with
// the SMs of the card, on an SM partition too:
//
// - From kFa2WaveMinKv keys on. That rule splits there as well, and against its counts the estimate
//   has picked counts up to 30 % slower on the card (sliding windows on SM partitions).
// - Several sequences. The host knows only the longest lengths of a call (those of each sequence
//   are on the card), while the kernel splits each sequence by its own length.
// - A grid that fills every slot of SMs with two CTAs each. A CTA that is alone on its SM in the
//   last wave runs faster, and here the differences between split counts are of that size.
inline int32_t fa2_prefill_splits(const Fa2SplitGrid& g, int32_t max_splits) {
  const int32_t q_tiles = (g.q_len + kFa2QueryTileRows - 1) / kFa2QueryTileRows;
  const int64_t ctas = static_cast<int64_t>(g.num_q_heads) * q_tiles * g.num_seqs;
  if (g.kv_len >= kFa2WaveMinKv || g.num_seqs > 1 || (g.slots > g.sms && ctas >= g.slots)) {
    return fa2_wave_splits(ctas, g.card_sms, g.kv_len, max_splits);
  }
  const double rows = static_cast<double>(g.q_len) * g.num_q_heads;
  // Both keep their memory between calls.
  static thread_local std::vector<int32_t> tiles;  // KV tiles of each query tile, last first
  static thread_local Fa2SlotSchedule schedule;
  tiles.clear();
  for (int32_t qt = q_tiles - 1; qt >= 0; --qt) {
    const int32_t end_row = std::min(g.q_len, (qt + 1) * kFa2QueryTileRows);
    const int32_t keys = g.is_causal ? g.kv_len - g.q_len + end_row : g.kv_len;
    // As the kernel: a window starts at a multiple of 16 keys.
    const int32_t first_token = g.kv_len - g.q_len + qt * kFa2QueryTileRows;
    const int32_t start =
        g.sliding_window > 0 ? std::max(0, first_token + 1 - g.sliding_window) & ~15 : 0;
    // At least one, so that a descriptor with fewer keys than query tokens cannot divide by zero.
    tiles.push_back(std::max(1, (keys - start + g.kv_tile - 1) / g.kv_tile));
  }

  int32_t split_k = 1;
  double best_cost = 0.0;
  // Of one part and of the chosen count: when the last CTA ends, and the combine pass.
  double one_end = 0.0;
  double split_end = 0.0;
  double split_combine = 0.0;
  const int32_t useful = std::min(max_splits, (g.kv_len + g.kv_tile - 1) / g.kv_tile);
  for (const int32_t sk : kFa2SplitCounts) {
    if (sk > useful) break;
    const double combine =
        sk > 1 ? kFa2CombineFixedTiles + kFa2CombineRowTiles * sk * rows / g.sms : 0.0;
    // The grid takes at least as long as its work spread evenly over the slots: a split count
    // that loses even so needs no schedule.
    if (sk > 1) {
      double work = 0.0;
      for (const int32_t t : tiles) {
        const int32_t parts = (t + (t + sk - 1) / sk - 1) / ((t + sk - 1) / sk);
        work += t + kFa2CtaOverheadTiles * parts;
      }
      if (work * g.num_q_heads / g.slots + combine >= best_cost) continue;
    }
    schedule.reset(g.slots);
    for (int32_t split = 0; split < sk; ++split) {
      for (const int32_t t : tiles) {
        const int32_t per_split = (t + sk - 1) / sk;
        const int32_t mine = std::min(t - split * per_split, per_split);
        if (mine > 0) schedule.run(g.num_q_heads, mine + kFa2CtaOverheadTiles);
      }
    }
    const double cost = schedule.end() + combine;
    if (sk == 1) {
      one_end = cost;
      best_cost = cost;
    } else if (cost < best_cost) {
      best_cost = cost;
      split_k = sk;
      split_end = schedule.end();
      split_combine = combine;
    }
  }
  if (split_k > 1) {
    // Split or not, every KV head is read from memory, and no grid ends before that: the gain of
    // kFa2MinGain has to remain with both ends taken no earlier.
    int64_t read_tiles = 0;
    for (const int32_t t : tiles) read_tiles += t;
    const double kv_read = kFa2KvReadTiles * g.num_kv_heads * static_cast<double>(read_tiles);
    if (std::max(split_end, kv_read) + split_combine >=
        std::max(one_end, kv_read) * (1.0 - kFa2MinGain)) {
      split_k = 1;
    }
  }
  return split_k;
}

}  // namespace onecat::sm75
