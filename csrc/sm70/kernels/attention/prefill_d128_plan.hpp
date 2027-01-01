// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include <cstdint>

namespace onecat::paged_attn_detail {

// One resident CTA per SM. Return 1 to leave the whole/tail search in charge.
// Prefer the first dense grid: each extra split writes and combines another
// FP32 (O, max, sum) per row. Never round a preferred split down to fit.
constexpr int32_t dense_splits(int32_t tiles, int32_t sms, int32_t kv, int32_t limit) {
  if (sms <= 0 || kv < 65536 || tiles < sms || tiles % sms == 0) return 1;
  const bool long_kv = kv >= 131072;
  // At shorter KV lengths keep the tail planner if at most a quarter
  // wave is idle. Otherwise target at most that much slack.
  if (!long_kv && (sms - tiles % sms) * 4 <= sms) return 1;
  for (int32_t sk = 2; sk <= limit; ++sk) {
    const int64_t blocks = int64_t{tiles} * sk;
    const int64_t slots = (blocks + sms - 1) / sms * sms;
    if (slots - blocks <= (long_kv ? 0 : sms / 4)) return sk;
  }
  return 1;
}

}  // namespace onecat::paged_attn_detail
