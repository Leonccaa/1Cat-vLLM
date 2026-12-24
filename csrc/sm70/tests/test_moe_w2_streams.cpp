// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The one-launch W2 of up to 8 rows (FP8 and NVFP4, and the NVFP4 grouped forward that ends in it)
// on two streams of one card at the same time, each with its own workspace and arrival counters:
// every call must equal the same call run alone. Counters shared by both streams are run too and
// their wrong calls are only printed, as an indication of how sensitive the check is. Also: the
// counters and the workspace are refused when missing or too small, the grouped forward takes its
// other route when its workspace is too small and gives the same result there, and the size query
// applies the descriptor defaults.

#include "onecat/ops_moe.h"
#include "two_stream_check.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

using namespace two_stream_check;

constexpr int kExperts = 32;

struct Shape {
  int hidden, inter, top_k;
};

// The route plan of `rows` tokens with top_k distinct random experts each.
struct Plan {
  std::vector<int32_t> ids, perm, gids, goff;
};

Plan make_plan(int rows, int top_k, uint32_t seed) {
  std::mt19937 rng(seed);
  const int slots = rows * top_k;
  Plan plan;
  for (int row = 0; row < rows; ++row) {
    std::vector<int32_t> experts(kExperts);
    std::iota(experts.begin(), experts.end(), 0);
    std::shuffle(experts.begin(), experts.end(), rng);
    plan.ids.insert(plan.ids.end(), experts.begin(), experts.begin() + top_k);
  }
  const int groups = std::min(slots, kExperts);
  for (int expert = 0; expert < kExperts; ++expert) {
    const auto begin = static_cast<int32_t>(plan.perm.size());
    for (int slot = 0; slot < slots; ++slot)
      if (plan.ids[slot] == expert) plan.perm.push_back(slot);
    if (static_cast<int32_t>(plan.perm.size()) == begin) continue;
    plan.gids.push_back(expert);
    plan.goff.push_back(begin);
  }
  plan.gids.resize(groups, 0);
  plan.goff.resize(groups + 1, slots);
  return plan;
}

// Inputs of one stream and the memory its calls work in.
struct Inputs {
  const void *hidden, *inter, *shared_act;
  const float* weights;
  const int32_t *ids, *perm, *gids, *goff;
  void* output[kBacklog];
  void* workspace;
  size_t workspace_bytes;
  void* counters;
  size_t counter_bytes;
};

// What the ops need for 1..8 rows alike.
size_t full_workspace_bytes(const Shape& s) {
  return static_cast<size_t>(8) * (s.top_k + 1) * s.hidden * 2;
}

Inputs make_inputs(Pool& pool, const Shape& s, int rows, uint32_t seed, void* counters,
                   size_t workspace_bytes, OnecatStream stream) {
  const Plan plan = make_plan(rows, s.top_k, seed);
  const size_t slots = static_cast<size_t>(rows) * s.top_k;
  Inputs in{};
  in.hidden = pool.upload(random_halves(static_cast<size_t>(rows) * s.hidden, 0.05f, seed + 1), stream);
  in.inter = pool.upload(random_halves(slots * s.inter, 0.5f, seed + 2), stream);
  in.shared_act =
      pool.upload(random_halves(static_cast<size_t>(rows) * s.inter, 0.5f, seed + 3), stream);
  in.weights = pool.upload(std::vector<float>(slots, 1.0f / static_cast<float>(s.top_k)), stream);
  in.ids = pool.upload(plan.ids, stream);
  in.perm = pool.upload(plan.perm, stream);
  in.gids = pool.upload(plan.gids, stream);
  in.goff = pool.upload(plan.goff, stream);
  for (void*& out : in.output) out = pool.alloc(static_cast<size_t>(rows) * s.hidden * 2);
  in.workspace = pool.alloc(workspace_bytes);
  // No op may count on a cleared workspace.
  REQUIRE_OK(onecat_memset_async(in.workspace, 0xff, workspace_bytes, stream));
  in.workspace_bytes = workspace_bytes;
  in.counters = counters;
  in.counter_bytes = onecat_moe_skinny_w2_counter_bytes(s.hidden, s.inter, s.top_k);
  return in;
}

// Weights: only the bits matter, so the codes are random. FP8 bytes and scale bytes stay clear of
// the NaN codes.
struct Weights {
  const void *w13_codes, *w13_scales, *w2_codes, *w2_scales, *shared_down, *shared_gate;
};

Weights make_shared_weights(Pool& pool, const Shape& s, OnecatStream stream) {
  Weights w{};
  w.shared_down = pool.upload(random_halves(static_cast<size_t>(s.hidden) * s.inter, 0.05f, 3), stream);
  w.shared_gate = pool.upload(random_halves(s.hidden, 0.05f, 4), stream);
  return w;
}

Weights make_fp8_weights(Pool& pool, const Shape& s, OnecatStream stream) {
  Weights w = make_shared_weights(pool, s, stream);
  const size_t codes = static_cast<size_t>(kExperts) * s.hidden * s.inter;
  w.w2_codes = pool.upload(random_bytes(codes, 0x00, 0x60, 5), stream);
  w.w2_scales = pool.upload(random_halves(codes / (128 * 128), 0.05f, 6), stream);
  return w;
}

Weights make_nvfp4_weights(Pool& pool, const Shape& s, OnecatStream stream) {
  Weights w = make_shared_weights(pool, s, stream);
  const size_t w2 = static_cast<size_t>(kExperts) * s.hidden * s.inter;
  w.w2_codes = pool.upload(random_bytes(w2 / 2, 0x00, 0xff, 5), stream);
  w.w2_scales = pool.upload(random_bytes(w2 / 16, 0x20, 0x40, 6), stream);
  w.w13_codes = pool.upload(random_bytes(w2, 0x00, 0xff, 7), stream);
  w.w13_scales = pool.upload(random_bytes(w2 / 8, 0x20, 0x40, 8), stream);
  return w;
}

enum class Op { kFp8, kNvfp4Qpn2, kNvfp4Vec4, kNvfp4Grouped };

const char* op_name(Op op) {
  switch (op) {
    case Op::kFp8: return "fp8";
    case Op::kNvfp4Qpn2: return "nvfp4 qpn2";
    case Op::kNvfp4Vec4: return "nvfp4 vec4";
    default: return "nvfp4 grouped";
  }
}

OnecatStatus launch(Op op, OnecatSession session, const Shape& s, const Weights& w,
                    const Inputs& in, int rows, int call, OnecatStream stream) {
  const int groups = std::min(rows * s.top_k, kExperts);
  if (op == Op::kFp8) {
    OnecatMoeSkinnyW2Desc d{};
    d.inter_slots = in.inter;
    d.w2_qcodes = w.w2_codes;
    d.w2_scales_f16 = w.w2_scales;
    d.topk_weights = in.weights;
    d.perm = in.perm;
    d.gids = in.gids;
    d.goff = in.goff;
    d.hidden_x = in.hidden;
    d.shared_act = in.shared_act;
    d.shared_down_w = w.shared_down;
    d.shared_gate_w = w.shared_gate;
    d.output = in.output[call];
    d.workspace = in.workspace;
    d.workspace_bytes = in.workspace_bytes;
    d.num_tokens = rows;
    d.hidden_size = s.hidden;
    d.inter_size = s.inter;
    d.top_k = s.top_k;
    d.num_experts = groups;
    d.tile_counters = in.counters;
    d.tile_counter_bytes = in.counter_bytes;
    return onecat_moe_skinny_fp8_w2_fused(&d, stream);
  }
  if (op == Op::kNvfp4Grouped) {
    OnecatMoeNvfp4GroupedDesc d{};
    d.hidden_states = in.hidden;
    d.w13_codes = w.w13_codes;
    d.w13_scales = w.w13_scales;
    d.w13_global_scale_host = 1.0f;
    d.w2_codes = w.w2_codes;
    d.w2_scales = w.w2_scales;
    d.w2_global_scale_host = 1.0f;
    d.expert_ids = in.ids;
    d.expert_weights = in.weights;
    d.output = in.output[call];
    d.workspace = in.workspace;
    d.workspace_bytes = in.workspace_bytes;
    d.num_tokens = rows;
    d.num_experts = kExperts;
    d.top_k = s.top_k;
    d.hidden_size = s.hidden;
    d.intermediate_size = s.inter;
    d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    d.vec4_interleaved = true;
    d.activation = ONECAT_MOE_ACT_SWIGLU;
    return onecat_moe_nvfp4_grouped_forward(session, &d, stream);
  }
  OnecatMoeSkinnyNvfp4W2Desc d{};
  d.inter_slots = in.inter;
  d.w2_qcodes = w.w2_codes;
  d.w2_qscales = w.w2_scales;
  d.w2_global_scale_host = 1.0f;
  d.topk_weights = in.weights;
  d.perm = in.perm;
  d.gids = in.gids;
  d.goff = in.goff;
  d.hidden_x = in.hidden;
  d.shared_act = in.shared_act;
  d.shared_down_w = w.shared_down;
  d.shared_gate_w = w.shared_gate;
  d.output = in.output[call];
  d.workspace = in.workspace;
  d.workspace_bytes = in.workspace_bytes;
  d.num_tokens = rows;
  d.hidden_size = s.hidden;
  d.inter_size = s.inter;
  d.top_k = s.top_k;
  d.num_experts = groups;
  d.vec4_packed = op == Op::kNvfp4Vec4;
  d.tile_counters = in.counters;
  d.tile_counter_bytes = in.counter_bytes;
  return onecat_moe_skinny_nvfp4_w2(&d, stream);
}

// The workspace starts out as NaN, so a slot that is never written makes the outputs of its row NaN.
// Two equal calls would agree on that.
size_t count_not_finite(const std::vector<uint16_t>& halves) {
  return static_cast<size_t>(std::count_if(halves.begin(), halves.end(), [](uint16_t bits) {
    return (bits & 0x7c00) == 0x7c00;
  }));
}

void check_streams(OnecatSession session, OnecatStream first, OnecatStream second, Op op,
                   const Shape& s, int rows, int rounds) {
  Pool pool(session);
  const Weights w = op == Op::kFp8 ? make_fp8_weights(pool, s, first)
                                   : make_nvfp4_weights(pool, s, first);
  const size_t out_halves = static_cast<size_t>(rows) * s.hidden;
  const size_t counter_bytes = onecat_moe_skinny_w2_counter_bytes(s.hidden, s.inter, s.top_k);
  EXPECT(counter_bytes > 0, "%s: no counters", op_name(op));
  // The grouped forward keeps its plan, the W13 output and the counters in the workspace as well.
  const size_t workspace = op == Op::kNvfp4Grouped
                               ? full_workspace_bytes(s) + 1024 * 1024
                               : full_workspace_bytes(s);
  const auto side = [&](const Inputs& in, OnecatStream stream) -> Side {
    return {stream,
            [&, stream](int i) { return launch(op, session, s, w, in, rows, i, stream); },
            [&, stream](int i) {
              std::vector<uint8_t> out;
              append_bytes(out, download<uint16_t>(in.output[i], out_halves, stream));
              return out;
            },
            [&, stream](int i) {
              REQUIRE_OK(onecat_memset_async(in.output[i], 0xff, out_halves * 2, stream));
            }};
  };
  const Inputs a = make_inputs(pool, s, rows, 100, pool.zeroed(counter_bytes, first), workspace, first);
  const Inputs b = make_inputs(pool, s, rows, 200, pool.zeroed(counter_bytes, second), workspace, second);
  REQUIRE_OK(launch(op, session, s, w, a, rows, 0, first));
  const size_t not_finite = count_not_finite(download<uint16_t>(a.output[0], out_halves, first));
  EXPECT(not_finite == 0, "%s H %d rows %d: %zu of %zu outputs are not finite", op_name(op), s.hidden,
         rows, not_finite, out_halves);
  const WrongCalls own = count_wrong_calls(side(a, first), side(b, second), rounds);
  EXPECT(own.a == 0 && own.b == 0, "%s own memory: %d and %d wrong calls", op_name(op), own.a, own.b);
  std::printf("[w2] %s H %d I %d rows %d: own memory %d and %d wrong calls of %d", op_name(op),
              s.hidden, s.inter, rows, own.a, own.b, rounds * kBacklog);
  if (op != Op::kNvfp4Grouped) {
    Inputs common = b;
    common.counters = a.counters;
    const WrongCalls wrong = count_wrong_calls(side(a, first), side(common, second), rounds);
    std::printf(", one counter array for both %d and %d (sensitivity)", wrong.a, wrong.b);
  }
  std::printf("\n");
}

void check_arguments(OnecatSession session, OnecatStream stream, Op op, const Shape& s, int rows) {
  Pool pool(session);
  const Weights w = op == Op::kFp8 ? make_fp8_weights(pool, s, stream)
                                   : make_nvfp4_weights(pool, s, stream);
  const size_t counter_bytes = onecat_moe_skinny_w2_counter_bytes(s.hidden, s.inter, s.top_k);
  const Inputs good = make_inputs(pool, s, rows, 100, pool.zeroed(counter_bytes, stream),
                                  full_workspace_bytes(s), stream);
  const auto status = [&](const Inputs& in) {
    const OnecatStatus st = launch(op, session, s, w, in, rows, 0, stream);
    REQUIRE_OK(onecat_stream_sync(stream));
    return st;
  };
  EXPECT(status(good) == ONECAT_OK, "%s: %s", op_name(op), onecat_last_error());
  Inputs bad = good;
  bad.counters = nullptr;
  EXPECT(status(bad) == ONECAT_ERR_INVALID_ARG, "%s: no counters", op_name(op));
  bad = good;
  bad.counter_bytes -= 1;
  EXPECT(status(bad) == ONECAT_ERR_INVALID_ARG, "%s: too few counters", op_name(op));
  bad = good;
  bad.workspace = nullptr;
  EXPECT(status(bad) == ONECAT_ERR_INVALID_ARG, "%s: no workspace", op_name(op));
  bad = good;
  bad.workspace_bytes -= 1;
  EXPECT(status(bad) == ONECAT_ERR_INVALID_ARG, "%s: workspace too small", op_name(op));
}

float half_value(uint16_t bits) {
  const int exponent = (bits >> 10) & 0x1f;
  const int mantissa = bits & 0x3ff;
  const float magnitude = exponent == 0
                              ? std::ldexp(static_cast<float>(mantissa), -24)
                              : std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
  return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

// A workspace too small for the one-launch W2 sends the grouped forward down its prefill route; it
// never reaches the W2 with less memory than that needs. Every size must be accepted and give the
// result of the full workspace: bit for bit where the route is the same. The prefill route sums in
// another order, so there the two may differ by rounding: they have to stay within the bound that
// test_gemm_moe_norm puts on the NVFP4 MoE against its FP64 reference, 8e-3 of the largest magnitude
// plus 2e-2.
void check_tight_grouped_workspace(OnecatSession session, OnecatStream stream, const Shape& s, int rows) {
  Pool pool(session);
  const Weights w = make_nvfp4_weights(pool, s, stream);
  const size_t largest = full_workspace_bytes(s) + 64 * 1024;
  Inputs in = make_inputs(pool, s, rows, 100, nullptr, largest, stream);
  const size_t out_halves = static_cast<size_t>(rows) * s.hidden;
  const auto result = [&] {
    return download<uint16_t>(in.output[0], out_halves, stream);
  };
  REQUIRE_OK(launch(Op::kNvfp4Grouped, session, s, w, in, rows, 0, stream));
  REQUIRE_OK(onecat_stream_sync(stream));
  const std::vector<uint16_t> want = result();
  EXPECT(count_not_finite(want) == 0, "nvfp4 grouped H %d rows %d: full workspace not finite", s.hidden,
         rows);
  float scale = 1.0f;
  for (uint16_t bits : want) scale = std::max(scale, std::fabs(half_value(bits)));
  const float bound = 8e-3f * scale + 2e-2f;

  int refused = 0, same = 0, other = 0, out_of_bound = 0;
  float worst = 0.0f;
  for (size_t bytes = 128 * 1024; bytes <= largest; bytes += 4096) {
    in.workspace_bytes = bytes;
    REQUIRE_OK(onecat_memset_async(in.output[0], 0xff, out_halves * 2, stream));
    const OnecatStatus st = launch(Op::kNvfp4Grouped, session, s, w, in, rows, 0, stream);
    REQUIRE_OK(onecat_stream_sync(stream));
    if (st != ONECAT_OK) {
      ++refused;
      continue;
    }
    const std::vector<uint16_t> got = result();
    if (got == want) {
      ++same;
      continue;
    }
    ++other;
    bool within = count_not_finite(got) == 0;
    for (size_t i = 0; within && i < out_halves; ++i) {
      const float difference = std::fabs(half_value(got[i]) - half_value(want[i]));
      worst = std::max(worst, difference);
      within = difference <= bound;
    }
    out_of_bound += !within;
  }
  std::printf("[w2] grouped H %d rows %d workspace sweep: %d sizes bit-equal, %d on the other route, "
              "worst difference %.6f of bound %.6f\n",
              s.hidden, rows, same, other, worst, bound);
  EXPECT(refused == 0, "nvfp4 grouped H %d rows %d: %d workspace sizes refused: %s", s.hidden, rows,
         refused, onecat_last_error());
  EXPECT(out_of_bound == 0, "nvfp4 grouped H %d rows %d: %d workspace sizes out of bound", s.hidden,
         rows, out_of_bound);
  EXPECT(same > 0 && other > 0, "nvfp4 grouped H %d rows %d: the sweep did not reach both routes",
         s.hidden, rows);
}

}  // namespace

int main() {
  return run("test_moe_w2_streams", [](OnecatSession session, OnecatStream first,
                                       OnecatStream second) {
    const Shape h2048{2048, 128, 8}, h2560{2560, 160, 10};
    constexpr int kRounds = 40;
    for (int inter : {128, 256, 512})
      check_streams(session, first, second, Op::kFp8, {2048, inter, 8}, 8, kRounds);
    check_streams(session, first, second, Op::kFp8, h2048, 3, kRounds);
    for (Op op : {Op::kNvfp4Qpn2, Op::kNvfp4Vec4, Op::kNvfp4Grouped}) {
      check_streams(session, first, second, op, h2048, 8, kRounds);
      check_streams(session, first, second, op, h2560, 8, kRounds);
      check_streams(session, first, second, op, h2560, 3, kRounds);
    }
    for (int rows : {3, 8}) {
      check_arguments(session, first, Op::kFp8, h2048, rows);
      check_arguments(session, first, Op::kNvfp4Vec4, h2048, rows);
      check_arguments(session, first, Op::kNvfp4Vec4, h2560, rows);
      check_tight_grouped_workspace(session, first, h2048, rows);
      check_tight_grouped_workspace(session, first, h2560, rows);
    }
    EXPECT(onecat_moe_skinny_w2_counter_bytes(1024, 128, 8) == 0,
           "a shape without the one-launch route needs no counters");
    EXPECT(onecat_moe_skinny_w2_counter_bytes(0, 0, 0) ==
               onecat_moe_skinny_w2_counter_bytes(2048, 128, 8),
           "the size query does not apply the descriptor defaults");
  });
}
