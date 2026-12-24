// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_moe_router_plan_shared_up on two streams of one card at the same time, each with its own
// scratch: every call must equal the same call run alone. The launches of up to 16 rows meet in the
// scratch (partial sums and an arrival counter). A scratch shared by both streams is run too and its
// wrong calls are only printed, as an indication of how sensitive the check is: they vary from run
// to run and can be 0, so nothing is asserted on them. Also: the scratch is refused when missing or
// too small, shapes that need none run without, and the size query applies the descriptor defaults.

#include "onecat/ops_moe.h"
#include "two_stream_check.hpp"

#include <algorithm>
#include <memory>

namespace {

using namespace two_stream_check;

struct Shape {
  int experts, hidden, shared_inter, top_k;
  bool packed;  // weights in the layout of onecat_router_pack_fp16_weights
};

struct Weights {
  const void *router, *shared;
};

Weights make_weights(Pool& pool, const Shape& s, OnecatStream stream) {
  const size_t router_n = static_cast<size_t>(s.experts) * s.hidden;
  const size_t shared_n = static_cast<size_t>(2 * s.shared_inter) * s.hidden;
  void* router = pool.upload(random_halves(router_n, 0.05f, 11), stream);
  void* shared = pool.upload(random_halves(shared_n, 0.05f, 12), stream);
  if (!s.packed) return {router, shared};
  // The packer takes 256 rows of the shared weight per call; the router pack of a repeated call
  // writes the same bytes again.
  void* router_packed = pool.alloc(router_n * 2);
  void* shared_packed = pool.alloc(shared_n * 2);
  for (int row = 0; row < 2 * s.shared_inter; row += 256) {
    const size_t at = static_cast<size_t>(row) * s.hidden * 2;
    REQUIRE_OK(onecat_router_pack_fp16_weights(router, router_packed,
                                               static_cast<const char*>(shared) + at,
                                               static_cast<char*>(shared_packed) + at, stream));
  }
  REQUIRE_OK(onecat_stream_sync(stream));
  return {router_packed, shared_packed};
}

// One stream's input, scratch and kBacklog output sets.
class RouterSide {
 public:
  RouterSide(Pool& pool, const Shape& shape, const Weights& weights, int rows, uint32_t seed,
             void* scratch, OnecatStream stream)
      : shape_(shape), rows_(rows), stream_(stream) {
    slots_ = static_cast<size_t>(rows) * shape.top_k;
    groups_ = std::min(slots_, static_cast<size_t>(shape.experts));
    void* x = pool.upload(random_halves(static_cast<size_t>(rows) * shape.hidden, 0.05f, seed),
                          stream);
    for (OnecatMoeRouterPlanDesc& d : desc_) {
      d = {};
      d.x = x;
      d.rw_packed = weights.router;
      d.sw_packed = weights.shared;
      // The launch of up to 8 rows needs no logits and leaves them out.
      if (!shape.packed || rows > 8) d.router_out = pool.alloc(logits() * 2);
      d.shared_out = pool.alloc(shared() * 2);
      d.weights = static_cast<float*>(pool.alloc(slots_ * 4));
      d.perm = static_cast<int32_t*>(pool.alloc(slots_ * 4));
      d.gids = static_cast<int32_t*>(pool.alloc(groups_ * 4));
      d.goff = static_cast<int32_t*>(pool.alloc((groups_ + 1) * 4));
      d.num_tokens = rows;
      d.num_experts = shape.experts;
      d.hidden_size = shape.hidden;
      d.shared_inter = shape.shared_inter;
      d.top_k = shape.top_k;
      d.scratch = scratch;
      d.scratch_bytes = scratch_bytes(shape);
    }
  }

  static size_t scratch_bytes(const Shape& s) {
    return onecat_moe_router_scratch_bytes(s.experts, s.hidden, s.shared_inter, s.top_k);
  }

  const OnecatMoeRouterPlanDesc& desc() const { return desc_[0]; }

  Side side() {
    return {stream_, [this](int i) { return onecat_moe_router_plan_shared_up(&desc_[i], stream_); },
            [this](int i) { return read(desc_[i]); }, [this](int i) { clear(desc_[i]); }};
  }

 private:
  size_t logits() const { return static_cast<size_t>(rows_) * shape_.experts; }
  size_t shared() const { return static_cast<size_t>(rows_) * shape_.shared_inter; }

  void clear(const OnecatMoeRouterPlanDesc& d) const {
    if (d.router_out != nullptr)
      REQUIRE_OK(onecat_memset_async(d.router_out, 0xff, logits() * 2, stream_));
    REQUIRE_OK(onecat_memset_async(d.shared_out, 0xff, shared() * 2, stream_));
    for (void* p : {static_cast<void*>(d.weights), static_cast<void*>(d.perm)})
      REQUIRE_OK(onecat_memset_async(p, 0xff, slots_ * 4, stream_));
    REQUIRE_OK(onecat_memset_async(d.gids, 0xff, groups_ * 4, stream_));
    REQUIRE_OK(onecat_memset_async(d.goff, 0xff, (groups_ + 1) * 4, stream_));
  }

  // The slots inside one expert group are placed with atomics, in no defined order: they are
  // compared sorted. Everything else is compared as it is.
  std::vector<uint8_t> read(const OnecatMoeRouterPlanDesc& d) const {
    auto perm = download<int32_t>(d.perm, slots_, stream_);
    const auto goff = download<int32_t>(d.goff, groups_ + 1, stream_);
    const auto slots = static_cast<int32_t>(slots_);
    for (size_t g = 0; g < groups_; ++g) {
      if (0 <= goff[g] && goff[g] < goff[g + 1] && goff[g + 1] <= slots)
        std::sort(perm.begin() + goff[g], perm.begin() + goff[g + 1]);
    }
    std::vector<uint8_t> out;
    append_bytes(out, perm);
    append_bytes(out, goff);
    append_bytes(out, download<int32_t>(d.gids, groups_, stream_));
    append_bytes(out, download<float>(d.weights, slots_, stream_));
    append_bytes(out, download<uint16_t>(d.shared_out, shared(), stream_));
    if (d.router_out != nullptr)
      append_bytes(out, download<uint16_t>(d.router_out, logits(), stream_));
    return out;
  }

  Shape shape_;
  int rows_;
  size_t slots_, groups_;
  OnecatStream stream_;
  OnecatMoeRouterPlanDesc desc_[kBacklog];
};

void check_streams(OnecatSession session, OnecatStream first, OnecatStream second,
                   const Shape& shape, int rows_a, int rows_b, int rounds) {
  Pool pool(session);
  const Weights weights = make_weights(pool, shape, first);
  const size_t bytes = RouterSide::scratch_bytes(shape);
  EXPECT((bytes > 0) == shape.packed, "%zu scratch bytes for %d experts", bytes, shape.experts);
  void* own_a = bytes > 0 ? pool.zeroed(bytes, first) : nullptr;
  void* own_b = bytes > 0 ? pool.zeroed(bytes, second) : nullptr;
  RouterSide a(pool, shape, weights, rows_a, 21, own_a, first);
  RouterSide b(pool, shape, weights, rows_b, 22, own_b, second);
  const WrongCalls own = count_wrong_calls(a.side(), b.side(), rounds);
  EXPECT(own.a == 0 && own.b == 0, "own scratch: %d and %d wrong calls", own.a, own.b);
  std::printf("[router] E %d I %d rows %d + %d: own scratch %d and %d wrong calls of %d", shape.experts,
              shape.shared_inter, rows_a, rows_b, own.a, own.b, rounds * kBacklog);
  if (bytes > 0) {
    void* common = pool.zeroed(bytes, first);
    REQUIRE_OK(onecat_stream_sync(first));
    RouterSide shared_a(pool, shape, weights, rows_a, 21, common, first);
    RouterSide shared_b(pool, shape, weights, rows_b, 22, common, second);
    const WrongCalls wrong = count_wrong_calls(shared_a.side(), shared_b.side(), rounds);
    std::printf(", one scratch for both %d and %d (sensitivity)", wrong.a, wrong.b);
  }
  std::printf("\n");
}

void check_arguments(OnecatSession session, OnecatStream stream) {
  const Shape packed{256, 2048, 128, 8, true};
  Pool pool(session);
  const Weights weights = make_weights(pool, packed, stream);
  const size_t bytes = RouterSide::scratch_bytes(packed);
  EXPECT(onecat_moe_router_scratch_bytes(0, 0, 0, 0) == bytes,
         "the size query does not apply the descriptor defaults");
  void* scratch = pool.zeroed(bytes, stream);
  for (int rows : {1, 8, 9, 16, 17}) {
    RouterSide side(pool, packed, weights, rows, 31, scratch, stream);
    OnecatMoeRouterPlanDesc d = side.desc();
    const bool needed = rows <= 16;
    const OnecatStatus want = needed ? ONECAT_ERR_INVALID_ARG : ONECAT_OK;
    d.scratch = nullptr;
    EXPECT(onecat_moe_router_plan_shared_up(&d, stream) == want, "null scratch, %d rows", rows);
    d.scratch = scratch;
    d.scratch_bytes = bytes - 1;
    EXPECT(onecat_moe_router_plan_shared_up(&d, stream) == want, "short scratch, %d rows", rows);
    d.scratch_bytes = bytes;
    EXPECT(onecat_moe_router_plan_shared_up(&d, stream) == ONECAT_OK, "full scratch, %d rows", rows);
    REQUIRE_OK(onecat_stream_sync(stream));
  }
}

}  // namespace

int main() {
  return run("test_moe_router_streams", [](OnecatSession session, OnecatStream first,
                                           OnecatStream second) {
    const Shape packed_128{256, 2048, 128, 8, true};
    const Shape packed_256{256, 2048, 256, 8, true};
    const Shape packed_512{256, 2048, 512, 8, true};
    const Shape generic{512, 2560, 160, 10, false};
    constexpr int kRounds = 40;
    for (const Shape& shape : {packed_128, packed_256, packed_512}) {
      check_streams(session, first, second, shape, 8, 8, kRounds);
      check_streams(session, first, second, shape, 16, 16, kRounds);
    }
    check_streams(session, first, second, packed_128, 1, 5, kRounds);
    check_streams(session, first, second, packed_128, 9, 13, kRounds);
    check_streams(session, first, second, packed_128, 8, 16, kRounds);
    check_streams(session, first, second, generic, 8, 8, kRounds);
    check_streams(session, first, second, generic, 16, 24, kRounds);
    check_arguments(session, first);
  });
}
