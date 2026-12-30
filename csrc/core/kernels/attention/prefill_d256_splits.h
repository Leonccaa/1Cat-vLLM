// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Split-KV count of the grouped-query head_dim 256 paged prefill (sm_70 and sm_75):
// a host function of its arguments, tested without a card.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace onecat::paged_attn_detail {

// The grid has one CTA per (row block, split), and an SM holds one such CTA. The
// GPU hands the CTAs to the SMs in grid order, split by split and from the last
// row block down, each to the SM that is free next. The cost of a split count is
// the time at which the last SM is done, plus the combine pass, both in units of
// one KV tile (128 keys) of one CTA. Both constants are fitted to the times of
// every split count on a V100 (the sm_70 kernel) and on an RTX 8000 (the sm_75
// kernel with the same grid).
inline constexpr double kV37CtaOverheadTiles = 0.5;  // prologue + epilogue
inline constexpr double kV37CombineTiles = 0.018;    // per row block and split

// The SMs, grouped by the time at which they become free.
class V37SmSchedule {
 public:
  void reset(int32_t sms) {
    free_.clear();
    free_.push_back({0.0, sms});
    head_ = 0;
  }

  // `count` CTAs of length `duration`, in grid order.
  void run(int32_t count, double duration) {
    while (count > 0) {
      const Group first = free_[head_];
      const int32_t taken = std::min(count, first.sms);
      count -= taken;
      if (taken == first.sms) {
        ++head_;
      } else {
        free_[head_].sms -= taken;
      }
      const double done = first.time + duration;
      std::size_t at = free_.size();
      while (at > head_ && free_[at - 1].time > done) --at;
      if (at > head_ && free_[at - 1].time == done) {
        free_[at - 1].sms += taken;
      } else {
        free_.insert(free_.begin() + static_cast<std::ptrdiff_t>(at),
                     {done, taken});
      }
    }
  }

  double end() const { return free_.back().time; }

 private:
  struct Group {
    double time;
    int32_t sms;
  };
  std::size_t head_ = 0;     // groups before it are used up
  std::vector<Group> free_;  // ascending by time from head_
};

// The smallest split count with the lowest cost. A query of q_len tokens,
// gqa_ratio heads each, is cut into row blocks of 128; a causal row block reads
// the keys up to that of its last token. sms is the SM count of the stream that
// runs the grid, at least 1; q_len <= kv_len.
inline int32_t v37_prefill_splits(int32_t q_len, int32_t kv_len,
                                  int32_t gqa_ratio, bool is_causal,
                                  int32_t max_splits, int32_t sms) {
  const int32_t m_rows = q_len * gqa_ratio;
  const int32_t m_tiles = (m_rows + 127) >> 7;
  const int32_t kv_tiles = (kv_len + 127) >> 7;

  // Row blocks in grid order as runs that read the same number of KV tiles.
  struct Run {
    int32_t tiles;
    int32_t blocks;
  };
  // Both keep their memory between calls.
  static thread_local std::vector<Run> runs;
  static thread_local V37SmSchedule schedule;
  runs.clear();
  for (int32_t m = m_tiles - 1; m >= 0;) {
    const int32_t last_row = std::min(m * 128 + 127, m_rows - 1);
    const int32_t keys =
        is_causal ? kv_len - q_len + last_row / gqa_ratio + 1 : kv_len;
    const int32_t tiles = (keys + 127) >> 7;
    // The first row block whose last token still reads a key of the last tile.
    const int32_t first =
        is_causal ? std::clamp(
                        (gqa_ratio * ((tiles - 1) * 128 - (kv_len - q_len))) >> 7,
                        0, m)
                  : 0;
    runs.push_back({tiles, m - first + 1});
    m = first - 1;
  }

  int32_t split_k = 1;
  double best_cost = 0.0;
  for (int32_t sk = 1; sk <= max_splits; ++sk) {
    const int32_t per_split = (kv_tiles + sk - 1) / sk;
    const double combine = kV37CombineTiles * sk * m_tiles;
    // The grid takes at least as long as its longest CTA and as its work spread
    // evenly over the SMs: a split count that loses even so needs no schedule.
    if (sk > 1) {
      double work = 0.0;
      for (const Run& run : runs) {
        const int32_t ctas = (run.tiles + per_split - 1) / per_split * run.blocks;
        work += run.tiles * run.blocks + kV37CtaOverheadTiles * ctas;
      }
      const double longest =
          std::min(runs.front().tiles, per_split) + kV37CtaOverheadTiles;
      if (std::max(longest, work / sms) + combine >= best_cost) continue;
    }
    schedule.reset(sms);
    int32_t blocks = 0;  // consecutive CTAs with `length` KV tiles each
    int32_t length = 0;
    for (int32_t split = 0; split < sk; ++split) {
      for (const Run& run : runs) {
        const int32_t tiles = std::min(run.tiles - split * per_split, per_split);
        if (tiles <= 0) break;  // later runs read no more keys, their CTAs return
        if (tiles != length) {
          if (blocks > 0) schedule.run(blocks, length + kV37CtaOverheadTiles);
          blocks = 0;
          length = tiles;
        }
        blocks += run.blocks;
      }
    }
    schedule.run(blocks, length + kV37CtaOverheadTiles);
    const double cost = schedule.end() + combine;
    if (sk == 1 || cost < best_cost) {
      best_cost = cost;
      split_k = sk;
    }
  }
  return split_k;
}

// v37_prefill_splits for a launch. Every layer of a prefill launches the same
// shape, so each thread remembers its last answer.
inline int32_t v37_prefill_splits_of_launch(int32_t q_len, int32_t kv_len,
                                            int32_t gqa_ratio, bool is_causal,
                                            int32_t max_splits, int32_t sms) {
  struct Shape {
    int32_t q_len, kv_len, gqa_ratio;
    bool is_causal;
    int32_t max_splits, sms;
    bool operator==(const Shape&) const = default;
  };
  static thread_local Shape last{};  // no launch has a q_len of 0
  static thread_local int32_t splits = 0;
  const Shape shape{q_len, kv_len, gqa_ratio, is_causal, max_splits, sms};
  if (!(shape == last)) {
    splits = v37_prefill_splits(q_len, kv_len, gqa_ratio, is_causal, max_splits,
                                sms);
    last = shape;
  }
  return splits;
}

}  // namespace onecat::paged_attn_detail
