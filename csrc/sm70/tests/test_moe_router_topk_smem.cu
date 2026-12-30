// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_moe_router_topk at the expert counts where its (2E + K) floats of dynamic shared memory
// reach the 48 KiB default and the 96 KiB device limit of one block. The device counts the kernel's
// static shared memory against both, so each size around them must launch and match a host FP64
// softmax Top-K.

#include "onecat/ops_moe.h"
#include "two_stream_check.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace {

using namespace two_stream_check;

constexpr int kTokens = 3;
constexpr double kTolerance = 1e-5;

void check_shape(OnecatSession session, OnecatStream stream, int experts, int top_k) {
  Pool pool(session);
  // Distinct logits per token, so the Top-K order has no ties.
  std::vector<float> logits(static_cast<size_t>(kTokens) * experts);
  for (int t = 0; t < kTokens; ++t) {
    std::vector<int> rank(experts);
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), std::mt19937(static_cast<uint32_t>(experts + t)));
    for (int e = 0; e < experts; ++e)
      logits[static_cast<size_t>(t) * experts + e] = static_cast<float>(rank[e]) / 1024.0f;
  }
  const size_t slots = static_cast<size_t>(kTokens) * top_k;
  void* ids_dev = pool.alloc(slots * sizeof(int32_t));
  void* weights_dev = pool.alloc(slots * sizeof(float));

  OnecatMoeRouterDesc desc{};
  desc.logits = pool.upload(logits, stream);
  desc.out_expert_ids = static_cast<int32_t*>(ids_dev);
  desc.out_expert_weights = static_cast<float*>(weights_dev);
  desc.num_tokens = kTokens;
  desc.num_experts = experts;
  desc.top_k = top_k;
  desc.norm_topk_prob = true;
  desc.routed_scaling_factor = 1.0f;
  desc.logits_fp32 = true;

  const OnecatStatus status = onecat_moe_router_topk(&desc, stream);
  EXPECT(status == ONECAT_OK, "E=%d K=%d: %s", experts, top_k, onecat_last_error());
  if (status != ONECAT_OK) return;

  std::vector<int32_t> ids(slots);
  std::vector<float> weights(slots);
  REQUIRE_OK(onecat_memcpy_d2h_async(ids.data(), ids_dev, slots * sizeof(int32_t), stream));
  REQUIRE_OK(onecat_memcpy_d2h_async(weights.data(), weights_dev, slots * sizeof(float), stream));
  REQUIRE_OK(onecat_stream_sync(stream));

  for (int t = 0; t < kTokens; ++t) {
    const float* row = logits.data() + static_cast<size_t>(t) * experts;
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [row](int a, int b) { return row[a] > row[b]; });
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) sum += std::exp(static_cast<double>(row[order[k]]));
    for (int k = 0; k < top_k; ++k) {
      const size_t at = static_cast<size_t>(t) * top_k + k;
      const double expected = std::exp(static_cast<double>(row[order[k]])) / sum;
      EXPECT(ids[at] == order[k], "E=%d K=%d token %d slot %d: expert %d, expected %d", experts,
             top_k, t, k, ids[at], order[k]);
      EXPECT(std::fabs(weights[at] - expected) <= kTolerance,
             "E=%d K=%d token %d slot %d: weight %.8f, expected %.8f", experts, top_k, t, k,
             weights[at], expected);
    }
  }
}

}  // namespace

int main() {
  return run("test_moe_router_topk_smem",
             [](OnecatSession session, OnecatStream first, OnecatStream) {
               // (experts, top_k) with 8 * E + 4 * K bytes of dynamic shared memory around 48 KiB
               // and 96 KiB. In ascending size, so that no earlier launch has raised the
               // kernel's shared-memory limit for a later one.
               std::vector<std::pair<int, int>> shapes;
               for (const int limit_kib : {48, 96}) {
                 for (const int top_k : {4, 8}) {
                   const int at_limit = (limit_kib * 1024 - 4 * top_k) / 8;
                   for (int experts = at_limit - 6; experts <= at_limit + 2; ++experts)
                     shapes.emplace_back(experts, top_k);
                 }
               }
               std::sort(shapes.begin(), shapes.end(), [](const auto& a, const auto& b) {
                 return 2 * a.first + a.second < 2 * b.first + b.second;
               });
               for (const auto& [experts, top_k] : shapes)
                 check_shape(session, first, experts, top_k);
             });
}
