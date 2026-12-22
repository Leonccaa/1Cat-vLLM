// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Active host KV device operators, end to end on one GPU for every DCP owner.
//
// Each step runs bind, prepare, a synthetic KV writer, writeback and resolve in
// stream order, then compares bytes with a host model of every token row:
//   - the write slots, and the 16 rows of K, V and scales behind each read
//   entry;
//   - RAM pages: a row is unchanged or current, and current once handed over;
//   - pages of the other path, layer or window, and guards around every buffer.
// RAM is a real mapped arena. Overwriting it tells a hot hit from a reload.
// Exit 77 when no GPU is visible.
#include "tests/hostkv_active_rig.cuh"

namespace {

using namespace hostkv_test;

constexpr int kSkip = 77;
struct Owner {
  int dcp, rank;
};
constexpr Owner kOwners[] = {{1, 0}, {2, 0}, {2, 1}};

uint64_t counter(Rig& k, int i) {
  uint64_t value;
  CHECK_CU(cudaMemcpy(&value, k.stats[kMain] + i, sizeof(value),
                      cudaMemcpyDeviceToHost));
  return value;
}

void test_pin_and_fill(Rig& k) {
  g_scene = "pin shared hits once and advance past protected slots";
  // Lay out six shared pages at the start of the hot range, then two victims.
  Seq pages[kDecode + 2];
  for (int i = 0; i < kDecode; ++i)
    k.run(k.grow(kMain, kTarget, {{&pages[i], kPage}}));
  for (int i = kDecode; i < kDecode + 2; ++i)
    k.restore(pages[i], kPage, kTarget, false);
  auto before = counter(k, 1);
  for (int i = 0; i < 7; ++i) {
    std::vector<Turn> turns;
    for (int j = 0; j < kDecode - 2; ++j) turns.push_back({&pages[j], 3});
    turns.push_back({&pages[kDecode + i % 2], 1});
    k.run(reading(kMain, kTarget, turns));
  }
  REQUIRE(counter(k, 1) == before + 2, "rotating victims were reloaded");
}

void test_write_before_read(Rig& k) {
  g_scene = "cold tail on prepare is not a complete hit";
  Seq tail, many;
  k.restore(tail, 5, kTarget, false);
  k.run(k.grow(kMain, kTarget, {{&tail, 1}}));
  REQUIRE(counter(k, 10) == 1 && counter(k, 9) == 0,
          "cold continuation classified as all hot");
  k.run(k.grow(kMain, kTarget, {{&tail, 1}}));
  REQUIRE(counter(k, 10) == 1 && counter(k, 9) == 1,
          "hot continuation not counted");
  // The same private tail has writers on either side of the CTA boundary.
  k.run(k.grow(kMain, kTarget, {{&many, 127}, {&tail, 2}}));
  k.drain(kMain, kTarget, 0, k.boundary_now);
}

void test_read_limit(Rig& k) {
  g_scene = "one-CTA reads, their neighbors and repeated hits";
  for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
    Seq s;
    k.restore(s, 30 * kPage, kTarget, true);
    // Cold sparse selection, cold dense remainder (including the read
    // window), and another sparse pass over the same logical pages.
    for (bool sparse : {true, false, true}) {
      auto st = reading(kMain, kTarget, {{&s, rows}}, sparse);
      st.pad = false;
      k.run(st);
    }
    k.drop(s);
  }
}

void test_row_limit(Rig& k) {
  g_scene = "rows around the one-CTA limit";
  for (int rows : {kOneBlockRows - 1, kOneBlockRows, kOneBlockRows + 1}) {
    Seq cold, hot, many;
    k.restore(cold, 5, kTarget, false);
    k.run(k.grow(kMain, kTarget, {{&hot, 3}}));
    // A tail from RAM, a hit and new pages. Two padding rows complete the step.
    Step st =
        k.grow(kMain, kTarget, {{&cold, 1}, {&hot, 1}, {&many, rows - 4}});
    k.run(st);
    k.run(k.grow(kMain, kTarget, {{&cold, 1}, {&hot, 1}, {&many, 1}}));
    k.drain(kMain, kTarget, 0, k.boundary_now);
    for (Seq* s : {&cold, &hot, &many}) k.drop(*s);
  }
}

void test_full_slots(Rig& k) {
  g_scene = "a new page leaves the slots of the batch's hits alone";
  std::vector<Seq> tails(k.hot_total);
  std::vector<Turn> turns;
  for (Seq& s : tails) turns.push_back({&s, 3});
  Step st = k.grow(kMain, kTarget, turns);
  st.hot = st.delay = true;
  k.run(st);
  // Every slot holds a dirty tail. Only the absent sequence may lose its own.
  for (int i = 0; i < 3; ++i) {
    Seq fresh;
    turns.clear();
    for (int j = 0; j < k.hot_total; ++j)
      if (j != i) turns.push_back({&tails[j], 2});
    turns.push_back({&fresh, 5});
    st = k.grow(kMain, kTarget, turns);
    st.hot = true;
    k.run(st);
    k.run(reading(kMain, kTarget, {{&tails[i], 1}}));
    k.drop(fresh);
  }
  k.drain(kMain, kTarget, 0, k.boundary_now);
}

void test_hot_pool(Rig& k) {
  g_scene = "first writes";
  Seq high, low;
  Step st = k.grow(kMain, kTarget, {{&high, 37}}, true);
  const Step more = k.grow(kMain, kTarget, {{&low, 19}});
  st.turns.push_back(more.turns[0]);
  st.hot = st.delay = true;
  k.run(st);

  g_scene = "hits with RAM overwritten";
  k.set_corrupt(high, kTarget, true);
  k.set_corrupt(low, kTarget, true);
  k.run(reading(kMain, kTarget, {{&high, 1}, {&low, 1}}));
  k.set_corrupt(high, kTarget, false);
  k.set_corrupt(low, kTarget, false);

  g_scene = "tail continued, drafted, rejected and rewritten";
  st = k.grow(kMain, kTarget, {{&high, 25}, {&low, 1}},
              true);  // 62 rows, 14 in the tail
  st.hot = st.delay = true;
  k.run(st);
  k.run(k.grow(kMain, kTarget, {{&high, 6}}, true));  // 14 -> 20
  k.rollback(high, 63);  // 15, the next block is allocated again
  k.run(reading(kMain, kTarget, {{&high, 1}}));
  k.run(k.grow(kMain, kTarget, {{&high, 6}}, true));  // 21
  k.rollback(high, 66);
  k.run(k.grow(kMain, kTarget, {{&high, 1}}, true));

  g_scene = "misses filled from RAM, then hit";
  Seq cold;
  k.restore(cold, 90, kTarget, false);
  k.run(reading(kMain, kTarget, {{&cold, 2}}, true));
  k.set_corrupt(cold, kTarget, true);
  k.run(reading(kMain, kTarget, {{&cold, 2}}, true));
  k.set_corrupt(cold, kTarget, false);

  g_scene = "same block, new generation";
  const auto refill = [&](Seq& s, int lp) {
    k.renew(s.blocks[lp]);
    for (int pos = lp * kPage; pos < std::min(s.len, (lp + 1) * kPage); ++pos)
      k.rows[kTarget][s.blocks[lp]][pos % kPage] = k.rng() | 1u;
    k.write_ram(kTarget, s.blocks[lp]);
  };
  refill(cold, 1);
  k.run(reading(kMain, kTarget, {{&cold, 1}}));
  // The unsent tail of `low` dies with its allocation. Its old page now belongs
  // to a clean hot block and must survive eviction and drain.
  std::swap(k.page_of[low.blocks[1]], k.page_of[cold.blocks[2]]);
  refill(low, 1);
  refill(cold, 2);
  k.run(reading(kMain, kTarget, {{&cold, 1}, {&low, 1}}));
  k.drain(kMain, kTarget, 0, k.boundary_now);

  g_scene = "prefill larger than the hot area";
  Seq lengthy;
  k.run(k.grow(kMain, kTarget, {{&high, 2}},
               true));  // a dirty tail under pressure
  k.run(k.grow(kMain, kTarget, {{&lengthy, 325}}));
  k.run(reading(kMain, kTarget, {{&lengthy, 3}}, true));
  st = k.grow(kMain, kTarget, {{&lengthy, 4}, {&high, 3}});
  st.sparse = true;
  k.run(st);
  k.run(reading(kMain, kTarget, {{&high, 1}, {&low, 1}, {&cold, 40}}));
  k.drain(kMain, kTarget, 0, k.boundary_now);
  k.drop(lengthy);

  g_scene = "lending slots that hold dirty tails";
  std::vector<Seq> tails(k.hot_total);
  std::vector<Turn> turns;
  for (Seq& s : tails) turns.push_back({&s, 7});
  st = k.grow(kMain, kTarget, turns);
  st.hot = st.delay = true;
  k.run(st);
  k.lend(kLane);
  Seq lane;  // shares two finished pages of `high`
  lane.blocks.assign(high.blocks.begin(), high.blocks.begin() + 2);
  lane.len = 2 * kPage;
  for (Turn& t : turns) t.rows = 1;
  const std::vector<Turn> four(turns.begin(), turns.begin() + 4);
  k.run_both(k.grow(kMain, kTarget, four),
             flushed(k.grow(kLane, kTarget, {{&lane, 40}})));
  k.run_both(k.grow(kMain, kTarget, turns),
             flushed(k.grow(kLane, kTarget, {{&lane, 45}})));
  st = k.grow(kLane, kTarget, {{&lane, 9}});
  st.sparse = true;
  k.run_both(reading(kMain, kTarget, turns), st);

  g_scene = "slots returned to Main";
  k.lend(kMain);
  k.run(reading(kMain, kTarget, {{&lane, 1}, {&high, 1}}));
  k.run(reading(kMain, kTarget, turns));
  turns.push_back({&lane, 5});
  k.run(k.grow(kMain, kTarget, turns));
  k.drain(kMain, kTarget, 0, k.boundary_now);
}

void test_tail_handoff(Rig& k) {
  g_scene = "one tail written by both paths";
  Seq s;
  k.run(flushed(k.grow(kMain, kTarget, {{&s, 5}})));
  k.run(flushed(k.grow(kLane, kTarget, {{&s, 5}})));
  k.run(reading(kMain, kTarget, {{&s, 1}}));  // Main's copy has five rows only
  k.run(flushed(k.grow(kLane, kTarget, {{&s, 4}})));
  k.run(k.grow(kMain, kTarget, {{&s, 1}}));
  Seq late;  // Main loads a partial page, the Lane completes it
  k.run(flushed(k.grow(kLane, kTarget, {{&late, 5}})));
  k.run(reading(kMain, kTarget, {{&late, 1}}));
  k.run(flushed(k.grow(kLane, kTarget, {{&late, 4}})));
  k.run(reading(kMain, kTarget, {{&late, 1}}));
  k.run(k.grow(kMain, kTarget, {{&late, 2}}));

  g_scene = "rejected rows of a tail that moved on";
  Seq drafted;
  k.run(k.grow(kMain, kTarget, {{&drafted, 8}}));
  k.run(k.grow(kMain, kTarget, {{&drafted, 4}}));
  k.rollback(drafted, 8);
  k.run(flushed(
      k.grow(kMain, kTarget, {{&drafted, 1}})));  // nine rows left, not twelve
  k.run(flushed(k.grow(kLane, kTarget, {{&drafted, 5}})));
  k.run(reading(kMain, kTarget, {{&drafted, 1}}));
  k.drain(kMain, kTarget, 0, k.boundary_now);
}

void test_lane_without_slots(Rig& k) {
  g_scene = "Lane with a window only";
  Seq lane, main;
  k.run(k.grow(kMain, kTarget, {{&main, 100}}));
  k.run_both(k.grow(kMain, kTarget, {{&main, 9}}),
             flushed(k.grow(kLane, kTarget, {{&lane, 50}})));
  Step st = k.grow(kLane, kTarget, {{&lane, 53}});  // the tail outlives staging
  st.sparse = true;
  k.run_both(k.grow(kMain, kTarget, {{&main, 9}}), st);
  k.run(k.grow(kMain, kTarget, {{&main, 1}}));
  k.run(flushed(k.grow(kLane, kTarget, {{&lane, 3}})));
  st = flushed(k.grow(kLane, kTarget, {{&lane, 28}}));
  st.sparse = true;
  k.run(st);
  k.run(k.grow(kMain, kTarget, {{&lane, 2}}));
  k.drain(kMain, kTarget, 0, k.boundary_now);
}

void test_lane_mtp(Rig& k) {
  g_scene = "Lane writes the draft layer";
  Seq s;
  for (int rows : {21, 5, 14, 40}) {
    Step st = flushed(k.grow(kLane, kMtp, {{&s, rows}}));
    st.stage_only = true;
    st.read = false;
    k.run(st);
  }
  k.run(reading(kMain, kMtp, {{&s, 1}}));
  g_scene = "Main drafts after the Lane";
  k.run(k.grow(kMain, kMtp, {{&s, 6}}));
  k.rollback(s, 82);
  k.run(k.grow(kMain, kMtp, {{&s, 3}}));
  k.drain(kMain, kMtp, 0, kDecode);
}

void test_private_pages(Rig& k) {
  g_scene = "private decode crossing a page and rolling back";
  for (int layer : {kTarget, kMtp}) {
    Seq s;
    const auto before = counter(k, 3);
    const auto decode = [&](int n) {
      Step st = k.grow(kMain, layer, {{&s, n}});
      st.retain = st.delay = st.hot = true;
      k.run(st);
    };
    decode(14);
    decode(2);
    k.rollback(s, 15);
    decode(1);
    REQUIRE(counter(k, 3) == before, "wrote a private page before drain");
    if (layer == kTarget) {
      k.drain(kMain, layer, 0, k.boundary_now);
      REQUIRE(counter(k, 3) == before + k.stride, "wrong drained byte count");
    } else {
      // The draft runs without telemetry. Check the reloaded bytes below.
      // Fill every draft slot with a read miss, forcing the dirty victim out.
      std::vector<Seq> other(kDecode);
      std::vector<Turn> turns;
      for (Seq& cold : other) {
        k.restore(cold, kPage, layer, false);
        turns.push_back({&cold, 1});
      }
      k.run(reading(kMain, layer, turns));
      for (Seq& cold : other) k.drop(cold);
    }
    k.run(reading(kMain, layer, {{&s, 1}}));
    k.drop(s);
  }
}

void test_draft_pins(Rig& k) {
  g_scene = "draft crosses a page with the cursor at its previous tail";
  Seq seq;
  auto write = [&](int n, bool more) {
    Step st = k.grow(kMain, kMtp, {{&seq, n}});
    st.retain = st.delay = st.hot = true;
    st.more_draft = more;
    k.run(st);
  };
  write(14, false);
  // Fill the remaining slots, leaving the first one next in line.
  std::vector<Seq> peers(kDecode - 1);
  for (auto& peer : peers) {
    k.restore(peer, kPage, kMtp, false);
    k.run(reading(kMain, kMtp, {{&peer, 1}}));
  }
  const auto at = k.ram_at(kMtp, k.page_of[seq.blocks.front()]);
  const std::vector<uint8_t> before(k.arena + at, k.arena + at + k.stride);
  write(1, false);
  write(1, true);
  write(1, true);
  REQUIRE(std::memcmp(k.arena + at, before.data(), k.stride) == 0,
          "a draft step evicted the previous unverified page");
  k.rollback(seq, 15);
  k.bind();
  k.trim_tail(seq);
  write(1, false);
  for (auto& peer : peers) k.drop(peer);
  k.drop(seq);
}

void test_trim_before_eviction(Rig& k) {
  g_scene = "private tail evicted between rejection and reuse";
  // Advance the cursor so lending alone can displace the target.
  std::vector<Seq> warm(kDecode);
  if (k.hot_total > kDecode) {
    for (Seq& seq : warm) k.run(k.grow(kMain, kTarget, {{&seq, kPage}}));
  }
  for (int layer : {kTarget, kMtp}) {
    Seq seq;
    for (int n : {14, 6}) {
      Step st = k.grow(kMain, layer, {{&seq, n}});
      st.retain = st.delay = st.hot = true;
      k.run(st);
    }
    k.rollback(seq, 15);
    k.bind();
    const int b = seq.blocks[0];
    const auto at = k.ram_at(layer, k.page_of[b]);
    std::vector<uint8_t> before(k.arena + at, k.arena + at + k.stride);
    Seq stale = seq;
    stale.len = 7;
    k.trim_tail(stale, false);
    k.trim_tail(seq);
    const auto bytes = counter(k, 3);
    if (layer == kTarget && k.hot_total > kDecode) {
      REQUIRE(k.slot_of[layer][b] >= kDecode, "missed the loan range");
      k.lend(kLane);
    } else {
      k.drain(kMain, layer, 0, kDecode);
    }
    if (layer == kTarget)
      REQUIRE(counter(k, 3) == bytes + 15 * k.stride / kPage,
              "wrong write length after rejection");
    for (int j = 0; j < 4; ++j) {
      size_t row = k.span_bytes[j] / kPage;
      size_t off = k.span_at[j] + 15 * row;
      REQUIRE(!row || std::memcmp(k.arena + at + off, before.data() + off,
                                  row) == 0,
              "rejected row reached RAM");
    }
    k.run(k.grow(kMain, layer, {{&seq, 6}}));
    k.drop(seq);
  }
}

void test_graph(Rig& k) {
  g_scene = "graph replay";
  Seq s;
  k.restore(s, 130, kTarget, true);
  OnecatGraphCache cache = nullptr;
  CHECK_OC(onecat_graph_cache_create(k.sess, &cache));
  // 0 fills from RAM, 1 and 2 hit and cross a page, 3 misses once, 4 hits.
  for (int replay = 0; replay < 5; ++replay) {
    if (replay == 3) {
      k.set_corrupt(s, kTarget, false);
      k.renew(s.blocks[2]);
      for (uint32_t& seed : k.rows[kTarget][s.blocks[2]]) seed = k.rng() | 1u;
      k.write_ram(kTarget, s.blocks[2]);
    }
    // Every selection holds pages 0 and 2, which then come from their slots.
    if (replay == 1 || replay == 4)
      for (int lp : {0, 2}) {
        const Seq page{{s.blocks[lp]}, kPage};
        k.set_corrupt(page, kTarget, true);
      }
    Step st = k.grow(kMain, kTarget, {{&s, 5}}, true);
    st.retain = st.sparse = true;
    k.upload(st);
    if (replay == 0) {
      CHECK_OC(onecat_graph_begin_capture(cache, k.stream[kMain]));
      k.launch(st);
      CHECK_OC(onecat_graph_end_capture(cache, 1, k.stream[kMain]));
    }
    CHECK_OC(onecat_graph_launch(cache, 1, k.stream[kMain]));
    k.finish({&st});
  }
  onecat_graph_cache_destroy(cache);
  k.set_corrupt(s, kTarget, false);
  k.drain(kMain, kTarget, 0, k.boundary_now);
}

// Random turns, rollbacks, reallocations, page swaps, handovers and lending.
void test_random(Rig& k, int steps) {
  g_scene = "random steps";
  const auto roll = [&](int n) { return static_cast<int>(k.rng() % n); };
  std::vector<Seq> pool(3);
  const auto hand_over = [&](Seq& s, int path) {
    if (s.path == path) return;
    bool owes = false;
    for (int b : s.blocks)
      owes |= k.owned(b) && k.dirty[kTarget][b] == 1 + s.path;
    if (owes) {
      const auto [first, end] = k.partition(s.path, kTarget);
      k.drain(s.path, kTarget, first, end);
    }
    s.path = path;
    s.floor = s.len;
  };
  const auto next = [&](Seq& s, int path) {
    if (s.len > 110 || roll(9) == 0) k.drop(s);
    if (roll(3) == 0) {
      const int a = k.free_block(true, false), b = k.free_block(true, true);
      std::swap(k.page_of[a], k.page_of[b]);
      k.forget(a);
      k.forget(b);
    }
    hand_over(s, path);
    if (s.len > s.floor && roll(3) == 0)
      k.rollback(s, std::max(s.floor, s.len - 1 - roll(6)));
    return Turn{&s, 1 + roll(roll(2) ? 34 : 4)};
  };
  for (int i = 0; i < steps; ++i) {
    if (roll(5) == 0) k.lend(k.boundary_now == k.hot_total ? kLane : kMain);
    std::vector<Turn> turns;
    for (size_t s = 1; s < pool.size(); ++s)
      if (s == 1 || roll(2)) turns.push_back(next(pool[s], kMain));
    const Turn solo = next(pool[0], roll(3) ? kLane : kMain);
    if (pool[0].path == kMain) turns.push_back(solo);
    Step a = k.grow(kMain, kTarget, turns, roll(2));
    a.flush = roll(3) == 0;
    a.sparse = roll(2);
    if (pool[0].path == kMain) {
      k.run(a);
    } else {
      Step b = k.grow(kLane, kTarget, {solo}, roll(2));
      b.flush = k.boundary_now == k.hot_total || roll(2);
      b.sparse = roll(2);
      k.run_both(a, b);
    }
    if (roll(4) == 0) k.run(reading(kMain, kTarget, {{&pool[1], 1}}));
  }
  for (int path : {kMain, kLane}) {
    const auto [first, end] = k.partition(path, kTarget);
    if (first < end) k.drain(path, kTarget, first, end);
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
    std::printf("SKIP test_hostkv_active: no CUDA device available\n");
    return kSkip;
  }
  OnecatSession sess = nullptr;
  OnecatStream lane = nullptr;
  CHECK_OC(onecat_session_create(0, &sess));
  CHECK_OC(onecat_stream_create(sess, 0, &lane));
  uint32_t seed = 1;
  for (const Codec& codec : kCodecs) {
    for (const Owner& o : kOwners) {
      // Small batches are prepared in one CTA. Padding sends the same steps
      // through the kernels for large ones.
      for (int c = 0; c < 4; ++c) {
        const int extra = c % 2 ? 0 : kExtra;
        const int min_rows = c < 2 ? 0 : kOneBlockRows + 1;
        std::snprintf(g_case, sizeof(g_case), "%s DCP%d rank %d E=%d%s",
                      codec.name, o.dcp, o.rank, extra,
                      min_rows ? " padded" : "");
        // Every scene starts from zeroed directories.
        const auto scene = [&](auto&& body) {
          Rig k(sess, lane, codec, o.dcp, o.rank, extra, seed++);
          k.min_rows = min_rows;
          body(k);
          k.check_guards();
        };
        if (extra) scene(test_hot_pool);
        if (!extra) scene(test_pin_and_fill);
        scene(test_write_before_read);
        if (!min_rows) {
          scene(test_row_limit);
          scene(test_read_limit);
        }
        scene(test_full_slots);
        scene(test_tail_handoff);
        if (!extra) scene(test_lane_without_slots);
        scene(test_lane_mtp);
        scene(test_private_pages);
        scene(test_draft_pins);
        scene(test_trim_before_eviction);
        scene(test_graph);
        scene([](Rig& k) { test_random(k, 40); });
        std::printf("[ok] %s\n", g_case);
      }
    }
  }
  onecat_stream_destroy(lane);
  onecat_session_destroy(sess);
  std::printf("ALL test_hostkv_active CHECKS PASSED\n");
  return 0;
}
