// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 host-mapped all-reduce on the copy engines (onecat_comm_set_copy_path).
// Pure C++20 consuming ONLY the pure C ABI headers (onecat/*.h).
//
// Registered with ONECAT_DISABLE_NVLINK=1 (CMakeLists.txt), so the two ranks form a host-mapped group
// on any machine with two GPUs; without a second GPU the test skips (exit code 77).
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kRanks = 2;
// Just above 2 MiB, with a size that is no multiple of the 16-byte chunk rounding:
// 2 MiB + 6 B in FP16, 2 MiB + 4 B in FP32.
constexpr size_t kFp16Count = (2u * 1024u * 1024u + 6u) / 2u;
constexpr size_t kFp32Count = (2u * 1024u * 1024u + 4u) / 4u;

int g_failures = 0;

#define EXPECT(cond, msg)                                                       \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (last_error='%s')\n", __FILE__,    \
                   __LINE__, (msg), onecat_last_error());                       \
      ++g_failures;                                                             \
      return false;                                                             \
    }                                                                           \
  } while (0)

#define EXPECT_OK(expr) EXPECT((expr) == ONECAT_OK, #expr " failed")

size_t elem_bytes(OnecatDtype dtype) { return dtype == ONECAT_DTYPE_FP16 ? 2u : 4u; }

// Value k/64 for the integer k in [-1000, 1000] derived from rank, round and element: the sum of two
// ranks is exact in FP16 and FP32, so the FP64 reference must match bit for bit.
float value_of(int32_t rank, int round, size_t i) {
  const uint32_t h = static_cast<uint32_t>(i) * 2654435761u +
                     static_cast<uint32_t>(rank) * 40503u +
                     static_cast<uint32_t>(round) * 9973u;
  return static_cast<float>(static_cast<int32_t>(h % 2001u) - 1000) / 64.0f;
}

// IEEE-754 binary16 of a value that is exactly representable (zero or a normal number).
uint16_t half_of(float f) {
  if (f == 0.0f) return 0;
  int e = 0;
  const float m = std::frexp(std::fabs(f), &e);  // m in [0.5, 1)
  const uint16_t sign = f < 0.0f ? 0x8000u : 0u;
  const uint16_t exp = static_cast<uint16_t>(e - 1 + 15);
  const uint16_t mant = static_cast<uint16_t>((m * 2.0f - 1.0f) * 1024.0f);
  return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

float float_of(uint16_t h) {
  const uint32_t exp = (h >> 10) & 0x1Fu;
  if (exp == 0) return 0.0f;
  const float mag = std::ldexp(1.0f + static_cast<float>(h & 0x3FFu) / 1024.0f,
                               static_cast<int>(exp) - 15);
  return (h & 0x8000u) ? -mag : mag;
}

struct Group {
  OnecatSession sess[kRanks] = {};
  OnecatComm comm[kRanks] = {};
  OnecatStream compute[kRanks] = {};

  bool create() {
    for (int32_t r = 0; r < kRanks; ++r) {
      EXPECT_OK(onecat_session_create(r, &sess[r]));
      compute[r] = onecat_session_compute_stream(sess[r]);
    }
    EXPECT_OK(onecat_comm_create_local_p2p(sess, kRanks, comm));
    return true;
  }
  void destroy() {
    for (int32_t r = 0; r < kRanks; ++r) onecat_comm_destroy(comm[r]);
    for (int32_t r = 0; r < kRanks; ++r) onecat_session_destroy(sess[r]);
  }
  bool set_copy_path(bool enabled) {
    for (int32_t r = 0; r < kRanks; ++r) EXPECT_OK(onecat_comm_set_copy_path(comm[r], enabled));
    return true;
  }
};

// Runs `fn(rank)` on one thread per rank: the copy path meets the ranks on the host.
bool run_ranks(auto&& fn) {
  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  for (int32_t r = 0; r < kRanks; ++r) {
    threads.emplace_back([&, r]() {
      if (!fn(r)) ok.store(false);
    });
  }
  for (auto& t : threads) t.join();
  return ok.load();
}

// run_ranks for calls where one rank fails alone: a rank that still waits after `seconds` would
// wait for ever and cannot be joined, so the whole test fails at once.
bool run_ranks_within(int seconds, auto&& fn) {
  std::atomic<bool> done{false};
  std::thread watchdog([&]() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!done.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!done.load()) {
      std::fprintf(stderr, "[FAIL] a rank still waits after %d s\n", seconds);
      std::_Exit(1);
    }
  });
  const bool ok = run_ranks(fn);
  done.store(true);
  watchdog.join();
  return ok;
}

struct RankBuf {
  void* dev = nullptr;
  OnecatDtype dtype = ONECAT_DTYPE_FP16;
  size_t count = 0;
  size_t bytes() const { return count * elem_bytes(dtype); }
};

bool alloc_bufs(const Group& g, RankBuf (&bufs)[kRanks], OnecatDtype dtype, size_t count) {
  for (int32_t r = 0; r < kRanks; ++r) {
    bufs[r].dtype = dtype;
    bufs[r].count = count;
    EXPECT_OK(onecat_vram_alloc(g.sess[r], bufs[r].bytes(), &bufs[r].dev));
  }
  return true;
}

void free_bufs(const Group& g, RankBuf (&bufs)[kRanks]) {
  for (int32_t r = 0; r < kRanks; ++r) onecat_vram_free(g.sess[r], bufs[r].dev);
}

bool upload(const RankBuf& b, const std::vector<uint8_t>& host, OnecatStream stream) {
  EXPECT_OK(onecat_memcpy_h2d_async(b.dev, host.data(), b.bytes(), stream));
  EXPECT_OK(onecat_stream_sync(stream));
  return true;
}

bool download(const RankBuf& b, std::vector<uint8_t>& host, OnecatStream stream) {
  host.resize(b.bytes());
  EXPECT_OK(onecat_memcpy_d2h_async(host.data(), b.dev, b.bytes(), stream));
  EXPECT_OK(onecat_stream_sync(stream));
  return true;
}

// The exact values of `round` for rank `r`.
std::vector<uint8_t> exact_values(int32_t r, const RankBuf& b, int round) {
  std::vector<uint8_t> host(b.bytes());
  for (size_t i = 0; i < b.count; ++i) {
    const float v = value_of(r, round, i);
    if (b.dtype == ONECAT_DTYPE_FP16) {
      const uint16_t h = half_of(v);
      std::memcpy(host.data() + i * 2, &h, 2);
    } else {
      std::memcpy(host.data() + i * 4, &v, 4);
    }
  }
  return host;
}

bool fill(int32_t r, const RankBuf& b, int round, OnecatStream stream) {
  return upload(b, exact_values(r, b, round), stream);
}

// Compares the buffer of rank `r` with the FP64 sum of all ranks' values of `round`.
bool matches_reference(int32_t r, const RankBuf& b, int round, OnecatStream stream,
                       const char* what) {
  std::vector<uint8_t> host;
  if (!download(b, host, stream)) return false;
  for (size_t i = 0; i < b.count; ++i) {
    double ref = 0.0;
    for (int32_t p = 0; p < kRanks; ++p) ref += static_cast<double>(value_of(p, round, i));
    double got = 0.0;
    if (b.dtype == ONECAT_DTYPE_FP16) {
      uint16_t h = 0;
      std::memcpy(&h, host.data() + i * 2, 2);
      got = static_cast<double>(float_of(h));
    } else {
      float f = 0.0f;
      std::memcpy(&f, host.data() + i * 4, 4);
      got = static_cast<double>(f);
    }
    if (got != ref) {
      std::fprintf(stderr, "[FAIL] %s: rank %d element %zu: got %.9g expected %.9g\n", what, r, i,
                   got, ref);
      ++g_failures;
      return false;
    }
  }
  return true;
}

enum class Inputs { kRandom, kNonFinite, kNegativeZeros };

// Random bit patterns. kRandom: every finite value (both zeros, subnormals, the largest values
// whose sum overflows to infinity). kNonFinite: every pattern, and in each group of 16 elements one
// signed infinity and one NaN with a random payload besides.
std::vector<uint8_t> random_bits(OnecatDtype dtype, size_t count, Inputs kind, uint32_t seed) {
  std::mt19937 rng(seed);
  const bool finite_only = kind == Inputs::kRandom;
  const bool fp16 = dtype == ONECAT_DTYPE_FP16;
  const uint32_t sign = fp16 ? 0x8000u : 0x80000000u;
  const uint32_t exp_all_ones = fp16 ? 0x7C00u : 0x7F800000u;
  std::vector<uint8_t> host(count * elem_bytes(dtype));
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits = 0;
    do {
      bits = fp16 ? (rng() & 0xFFFFu) : static_cast<uint32_t>(rng());
    } while (finite_only && (bits & exp_all_ones) == exp_all_ones);
    // Every 16th element is a signed zero, so sums of two negative zeros occur.
    if ((i & 15u) == 0u) bits &= sign;
    if (!finite_only && (i & 15u) == 1u) bits = (bits & sign) | exp_all_ones;
    if (!finite_only && (i & 15u) == 2u) bits |= exp_all_ones | 1u;
    std::memcpy(host.data() + i * elem_bytes(dtype), &bits, elem_bytes(dtype));
  }
  return host;
}

// Every element a negative zero: the one input whose sum depends on where the kernels start it
// (-0 from rank 0's value, +0 from +0.0f).
std::vector<uint8_t> negative_zeros(OnecatDtype dtype, size_t count) {
  std::vector<uint8_t> host(count * elem_bytes(dtype), 0);
  for (size_t i = 0; i < count; ++i) host[(i + 1) * elem_bytes(dtype) - 1] = 0x80u;
  return host;
}

// Whether the copy path takes an in-place all-reduce of `bufs`: it refuses the default stream on
// every rank, the kernels run on it.
bool copy_path_takes(const Group& g, RankBuf (&bufs)[kRanks], bool& takes) {
  std::atomic<int> refused{0};
  std::atomic<int> ran{0};
  EXPECT(run_ranks([&](int32_t r) {
           const OnecatStatus st = onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev,
                                                          bufs[r].count, bufs[r].dtype, nullptr);
           if (st == ONECAT_ERR_UNSUPPORTED &&
               std::string(onecat_last_error()).find("default stream") != std::string::npos) {
             refused.fetch_add(1);
           } else if (st == ONECAT_OK && onecat_session_sync(g.sess[r]) == ONECAT_OK) {
             ran.fetch_add(1);
           }
           return true;
         }),
         "routing probe failed");
  EXPECT(refused.load() == kRanks || ran.load() == kRanks, "the ranks disagree about the route");
  takes = refused.load() == kRanks;
  return true;
}

// The copy path gives the bytes of the kernels for the same inputs, in place, with the buffers
// `offset` bytes past a 16-byte boundary (0: the vectorised kernel bodies; else the scalar ones).
bool test_same_bytes_as_kernels(OnecatDtype dtype, size_t count, size_t offset, Inputs kind,
                                const char* name) {
  Group g;
  if (!g.create()) return false;
  RankBuf alloc[kRanks];
  EXPECT(alloc_bufs(g, alloc, dtype, count + 16u / elem_bytes(dtype)), "allocation failed");
  RankBuf bufs[kRanks];
  std::vector<uint8_t> inputs[kRanks];
  for (int32_t r = 0; r < kRanks; ++r) {
    bufs[r] = {static_cast<uint8_t*>(alloc[r].dev) + offset, dtype, count};
    inputs[r] = kind == Inputs::kNegativeZeros
                    ? negative_zeros(dtype, count)
                    : random_bits(dtype, count, kind,
                                  1234u + static_cast<uint32_t>(r) * 77u +
                                      static_cast<uint32_t>(count + offset));
  }
  std::vector<uint8_t> out[2][kRanks];
  for (const bool copy : {false, true}) {
    if (!g.set_copy_path(copy)) return false;
    bool takes = false;
    if (!copy_path_takes(g, bufs, takes)) return false;
    EXPECT(takes == copy, "the copy path must take this all-reduce exactly while it is on");
    EXPECT(run_ranks([&](int32_t r) {
             return upload(bufs[r], inputs[r], g.compute[r]) &&
                    onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev, count, dtype,
                                           g.compute[r]) == ONECAT_OK &&
                    download(bufs[r], out[copy ? 1 : 0][r], g.compute[r]);
           }),
           "all-reduce failed");
  }
  size_t differing = 0;
  for (int32_t r = 0; r < kRanks; ++r) {
    for (size_t i = 0; i < out[0][r].size(); ++i) differing += out[0][r][i] != out[1][r][i];
  }
  EXPECT(out[0][0] == out[0][1], "the kernels gave the ranks different bytes");
  if (differing != 0) {
    std::fprintf(stderr, "[FAIL] %s: %zu bytes differ between kernels and copy path\n", name,
                 differing);
    // The first elements that differ, as bit patterns: both inputs, kernels, copy path.
    const size_t eb = elem_bytes(dtype);
    int shown = 0;
    for (size_t i = 0; i < count && shown < 4; ++i) {
      if (std::memcmp(out[0][0].data() + i * eb, out[1][0].data() + i * eb, eb) == 0) continue;
      uint32_t v[4] = {};
      std::memcpy(&v[0], inputs[0].data() + i * eb, eb);
      std::memcpy(&v[1], inputs[1].data() + i * eb, eb);
      std::memcpy(&v[2], out[0][0].data() + i * eb, eb);
      std::memcpy(&v[3], out[1][0].data() + i * eb, eb);
      std::fprintf(stderr, "  element %zu: in %08x + %08x, kernels %08x, copy path %08x\n", i,
                   v[0], v[1], v[2], v[3]);
      ++shown;
    }
    ++g_failures;
    return false;
  }
  free_bufs(g, alloc);
  g.destroy();
  std::printf("  [ok] %s: copy path and kernels give the same bytes\n", name);
  return true;
}

// The copy path takes the all-reduces from 1 MiB on (kCopyPathMinBytes of the library), in FP16
// and FP32 alike, and leaves the one element smaller call to the kernels.
bool test_route_starts_at_one_mib() {
  constexpr size_t kMinBytes = 1u << 20;
  Group g;
  if (!g.create() || !g.set_copy_path(true)) return false;
  for (const OnecatDtype dtype : {ONECAT_DTYPE_FP16, ONECAT_DTYPE_FP32}) {
    const size_t at_min = kMinBytes / elem_bytes(dtype);
    for (const size_t count : {at_min - 1u, at_min}) {
      RankBuf bufs[kRanks];
      EXPECT(alloc_bufs(g, bufs, dtype, count), "allocation failed");
      bool takes = false;
      if (!copy_path_takes(g, bufs, takes)) return false;
      EXPECT(takes == (count == at_min), "the copy path must start at 1 MiB");
      free_bufs(g, bufs);
    }
  }
  g.destroy();
  std::printf("  [ok] the copy path starts at 1 MiB (FP16, FP32)\n");
  return true;
}

// In-place all-reduces of sizes that are no multiple of 8 elements, on two issuing streams per
// rank that alternate, each with fresh data: the copy path keeps a slot per issuing stream.
bool test_odd_sizes_and_alternating_streams(OnecatDtype dtype, size_t count, const char* name) {
  Group g;
  if (!g.create() || !g.set_copy_path(true)) return false;
  OnecatStream second[kRanks] = {};
  RankBuf bufs[kRanks];
  EXPECT(alloc_bufs(g, bufs, dtype, count), "allocation failed");
  for (int32_t r = 0; r < kRanks; ++r) EXPECT_OK(onecat_stream_create(g.sess[r], 0, &second[r]));
  constexpr int kRounds = 8;
  for (int round = 0; round < kRounds; ++round) {
    const bool use_second = (round % 2) == 1;
    EXPECT(run_ranks([&](int32_t r) {
             const OnecatStream s = use_second ? second[r] : g.compute[r];
             return fill(r, bufs[r], round, s) &&
                    onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev, count, dtype, s) ==
                        ONECAT_OK &&
                    matches_reference(r, bufs[r], round, s, name);
           }),
           "alternating-stream all-reduce does not match the FP64 reference");
  }
  free_bufs(g, bufs);
  for (int32_t r = 0; r < kRanks; ++r) onecat_stream_destroy(second[r]);
  g.destroy();
  std::printf("  [ok] %s: %d in-place rounds on two alternating streams\n", name, kRounds);
  return true;
}

// Switching back to the kernels gives the same result as the copy path.
bool test_switch_off_returns_to_kernels() {
  Group g;
  if (!g.create()) return false;
  RankBuf bufs[kRanks];
  EXPECT(alloc_bufs(g, bufs, ONECAT_DTYPE_FP16, kFp16Count), "allocation failed");
  for (const bool copy : {false, true, false}) {
    if (!g.set_copy_path(copy)) return false;
    EXPECT(run_ranks([&](int32_t r) {
             return fill(r, bufs[r], 3, g.compute[r]) &&
                    onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev, kFp16Count,
                                           ONECAT_DTYPE_FP16, g.compute[r]) == ONECAT_OK &&
                    matches_reference(r, bufs[r], 3, g.compute[r], copy ? "copy" : "kernels");
           }),
           "result differs after switching the copy path");
  }
  free_bufs(g, bufs);
  g.destroy();
  std::printf("  [ok] kernels, copy path and kernels again give the reference\n");
  return true;
}

// A graph capture keeps the kernels even with the copy path on, and replays correctly.
bool test_capture_stays_on_kernels() {
  Group g;
  if (!g.create() || !g.set_copy_path(true)) return false;
  RankBuf bufs[kRanks];
  EXPECT(alloc_bufs(g, bufs, ONECAT_DTYPE_FP16, kFp16Count), "allocation failed");
  OnecatGraphCache cache[kRanks] = {};
  EXPECT(run_ranks([&](int32_t r) {
           if (onecat_graph_cache_create(g.sess[r], &cache[r]) != ONECAT_OK) return false;
           if (onecat_graph_begin_capture(cache[r], g.compute[r]) != ONECAT_OK) return false;
           const OnecatStatus st = onecat_comm_all_reduce(
               g.comm[r], bufs[r].dev, bufs[r].dev, kFp16Count, ONECAT_DTYPE_FP16, g.compute[r]);
           const OnecatStatus end = onecat_graph_end_capture(cache[r], 1u, g.compute[r]);
           return st == ONECAT_OK && end == ONECAT_OK;
         }),
         "all-reduce failed inside a graph capture");
  EXPECT(run_ranks([&](int32_t r) {
           return fill(r, bufs[r], 5, g.compute[r]) &&
                  onecat_graph_launch(cache[r], 1u, g.compute[r]) == ONECAT_OK &&
                  matches_reference(r, bufs[r], 5, g.compute[r], "graph replay");
         }),
         "graph replay does not match the FP64 reference");
  for (int32_t r = 0; r < kRanks; ++r) onecat_graph_cache_destroy(cache[r]);
  free_bufs(g, bufs);
  g.destroy();
  std::printf("  [ok] capture stays on the kernels and replays correctly\n");
  return true;
}

// One all-reduce per rank on the given streams; counts the ranks that returned `want` with a last
// error containing `needle`.
int count_status(const Group& g, RankBuf (&bufs)[kRanks], const OnecatStream (&streams)[kRanks],
                 OnecatStatus want, const char* needle) {
  std::atomic<int> hits{0};
  (void)run_ranks([&](int32_t r) {
    const OnecatStatus st = onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev,
                                                   bufs[r].count, bufs[r].dtype, streams[r]);
    if (st == want && std::string(onecat_last_error()).find(needle) != std::string::npos) {
      hits.fetch_add(1);
    }
    if (st == ONECAT_OK) (void)onecat_stream_sync(streams[r]);
    return true;
  });
  return hits.load();
}

// A rank can issue from four distinct streams for the life of the group; the fifth is refused on
// every rank and the group stays usable. A failure of one rank alone reaches every rank of the
// call (none waits for ever). The default stream is refused; length zero needs no stream.
bool test_stream_slots_and_failures() {
  Group g;
  if (!g.create() || !g.set_copy_path(true)) return false;
  RankBuf bufs[kRanks];
  EXPECT(alloc_bufs(g, bufs, ONECAT_DTYPE_FP16, kFp16Count), "allocation failed");
  for (int round = 0; round < 12; ++round) {
    EXPECT(count_status(g, bufs, g.compute, ONECAT_OK, "") == kRanks,
           "twelve calls on one stable stream must all succeed");
  }
  OnecatStream extra[3][kRanks] = {};
  for (int s = 0; s < 3; ++s) {
    for (int32_t r = 0; r < kRanks; ++r) EXPECT_OK(onecat_stream_create(g.sess[r], 0, &extra[s][r]));
    EXPECT(count_status(g, bufs, extra[s], ONECAT_OK, "") == kRanks,
           "the second to fourth distinct stream must be accepted");
  }
  OnecatStream fifth[kRanks] = {};
  for (int32_t r = 0; r < kRanks; ++r) EXPECT_OK(onecat_stream_create(g.sess[r], 0, &fifth[r]));
  EXPECT(count_status(g, bufs, fifth, ONECAT_ERR_UNSUPPORTED, "issuing streams") == kRanks,
         "the fifth distinct stream must be refused on every rank");
  EXPECT(count_status(g, bufs, g.compute, ONECAT_OK, "") == kRanks,
         "a refused call must leave the group usable");
  // Only rank 1 takes a fifth stream: rank 1 fails, rank 0 must learn it instead of waiting.
  const OnecatStream one_bad[kRanks] = {g.compute[0], fifth[1]};
  std::atomic<int> own{0};
  std::atomic<int> peer{0};
  (void)run_ranks([&](int32_t r) {
    const OnecatStatus st = onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev,
                                                   kFp16Count, ONECAT_DTYPE_FP16, one_bad[r]);
    const std::string err = onecat_last_error();
    if (r == 1 && st == ONECAT_ERR_UNSUPPORTED && err.find("issuing streams") != std::string::npos) {
      own.fetch_add(1);
    }
    if (r == 0 && st == ONECAT_ERR_COMM && err.find("rank 1 of the group failed") != std::string::npos) {
      peer.fetch_add(1);
    }
    return true;
  });
  EXPECT(own.load() == 1 && peer.load() == 1,
         "a failure of rank 1 alone must reach rank 0 as an error");
  EXPECT(count_status(g, bufs, g.compute, ONECAT_OK, "") == kRanks,
         "the group must stay usable after a refused call of one rank");
  const OnecatStream none[kRanks] = {nullptr, nullptr};
  EXPECT(count_status(g, bufs, none, ONECAT_ERR_UNSUPPORTED, "default stream") == kRanks,
         "the default stream must be refused on every rank");
  for (int32_t r = 0; r < kRanks; ++r) {
    EXPECT_OK(onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev, 0, ONECAT_DTYPE_FP16,
                                     nullptr));
  }
  EXPECT(onecat_comm_set_copy_path(nullptr, true) == ONECAT_ERR_INVALID_ARG,
         "NULL comm must be INVALID_ARG");
  for (int32_t r = 0; r < kRanks; ++r) {
    for (auto& s : extra) onecat_stream_destroy(s[r]);
    onecat_stream_destroy(fifth[r]);
  }
  free_bufs(g, bufs);
  g.destroy();
  std::printf("  [ok] four stream slots, fifth stream and one-rank failure reach every rank\n");
  return true;
}

// Verifies transport query reports PCIE_HOST_MAPPED and copy path is enabled by default.
bool test_default_enabled_and_transport() {
  Group g;
  if (!g.create()) return false;
  for (int32_t r = 0; r < kRanks; ++r) {
    EXPECT(onecat_comm_transport(g.comm[r]) == ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
           "ONECAT_DISABLE_NVLINK=1 local P2P group must report PCIE_HOST_MAPPED");
    EXPECT(!onecat_comm_has_nvlink_p2p(g.comm[r]), "host-mapped comm must report has_nvlink_p2p=false");
  }
  RankBuf bufs[kRanks];
  EXPECT(alloc_bufs(g, bufs, ONECAT_DTYPE_FP16, kFp16Count), "allocation failed");
  bool takes = false;
  if (!copy_path_takes(g, bufs, takes)) return false;
  EXPECT(takes, "host-mapped PCIe copy path must be enabled by default");
  free_bufs(g, bufs);
  g.destroy();
  std::printf("  [ok] PCIE_HOST_MAPPED transport reported and copy path enabled by default\n");
  return true;
}

// Host-reduce ring path allocates 0 B GPU VRAM even for large tensors (64 MiB), matching FP64 ref.
bool test_zero_vram_staging_large_tensor() {
  Group g;
  if (!g.create()) return false;
  constexpr size_t kLargeCount = (32u * 1024u * 1024u);  // 64 MiB FP16
  RankBuf bufs[kRanks];
  EXPECT(alloc_bufs(g, bufs, ONECAT_DTYPE_FP16, kLargeCount), "allocation failed");
  size_t free_before[kRanks] = {};
  for (int32_t r = 0; r < kRanks; ++r) {
    OnecatDeviceInfo info = {};
    EXPECT_OK(onecat_device_query(r, &info));
    free_before[r] = info.free_vram_bytes;
  }
  EXPECT(run_ranks([&](int32_t r) {
           return fill(r, bufs[r], 7, g.compute[r]) &&
                  onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev, kLargeCount,
                                         ONECAT_DTYPE_FP16, g.compute[r]) == ONECAT_OK &&
                  matches_reference(r, bufs[r], 7, g.compute[r], "64 MiB zero-VRAM copy");
         }),
         "64 MiB host-reduce all-reduce failed");
  for (int32_t r = 0; r < kRanks; ++r) {
    OnecatDeviceInfo info = {};
    EXPECT_OK(onecat_device_query(r, &info));
    // Allow minor driver-internal event/stream metadata (< 4 MiB), never W * 64 MiB = 128 MiB.
    EXPECT(free_before[r] <= info.free_vram_bytes + (4u << 20),
           "host-reduce copy path must not allocate tensor-sized GPU VRAM staging");
  }
  free_bufs(g, bufs);
  g.destroy();
  std::printf("  [ok] 64 MiB host-reduce all-reduce uses 0 B tensor VRAM staging\n");
  return true;
}

// When >= 4 GPUs are available, validates TP4 host-reduce bit-exact parity (random, Inf/NaN, -0),
// TP4 shared-host-RAM fused AR+Residual+RMSNorm across M in {1, 5, 16, 20, 32, 64, 128} (eager +
// CUDA Graph), and TP4 fenced 1-RTT top1x_argmax_split.
bool test_tp4_host_copy_fused_norm_and_top1x(int32_t dev_count) {
  if (dev_count < 4) {
    std::printf("  [skip] TP4 PCIe tests need 4 GPUs (found %d)\n", dev_count);
    return true;
  }
  constexpr int32_t W = 4;
  OnecatSession sess[W] = {};
  OnecatComm comm[W] = {};
  OnecatStream stream[W] = {};
  for (int32_t r = 0; r < W; ++r) {
    EXPECT_OK(onecat_session_create(r, &sess[r]));
    stream[r] = onecat_session_compute_stream(sess[r]);
  }
  EXPECT_OK(onecat_comm_create_local_p2p(sess, W, comm));
  auto run4 = [&](auto&& fn) -> bool {
    std::atomic<bool> ok{true};
    std::vector<std::thread> ths;
    for (int32_t r = 0; r < W; ++r) {
      ths.emplace_back([&, r]() {
        if (!fn(r)) ok.store(false);
      });
    }
    for (auto& t : ths) t.join();
    return ok.load();
  };

  // 1. TP4 bit-exact parity: copy path vs SM RS+AG kernel on FP16 + FP32 (random, Inf/NaN, -0).
  struct Case {
    OnecatDtype dt;
    size_t cnt;
    size_t off;
    Inputs kind;
    const char* label;
  };
  const Case cases[] = {
      {ONECAT_DTYPE_FP16, 2097157u, 0u, Inputs::kRandom, "TP4 FP16 4 MiB + 10 B random"},
      {ONECAT_DTYPE_FP16, 2097157u, 2u, Inputs::kRandom, "TP4 FP16 4 MiB unaligned"},
      {ONECAT_DTYPE_FP16, 524293u, 0u, Inputs::kNonFinite, "TP4 FP16 1 MiB Inf/NaN"},
      {ONECAT_DTYPE_FP16, 524293u, 0u, Inputs::kNegativeZeros, "TP4 FP16 1 MiB -0"},
      {ONECAT_DTYPE_FP32, 1048579u, 0u, Inputs::kRandom, "TP4 FP32 4 MiB + 12 B random"},
      {ONECAT_DTYPE_FP32, 262147u, 0u, Inputs::kNonFinite, "TP4 FP32 1 MiB Inf/NaN"},
  };
  for (const auto& tc : cases) {
    const size_t eb = elem_bytes(tc.dt);
    void* raw[W] = {};
    void* ptr[W] = {};
    std::vector<uint8_t> in[W];
    std::vector<uint8_t> out[2][W];
    for (int32_t r = 0; r < W; ++r) {
      EXPECT_OK(onecat_vram_alloc(sess[r], (tc.cnt + 16u / eb) * eb, &raw[r]));
      ptr[r] = static_cast<uint8_t*>(raw[r]) + tc.off;
      in[r] = (tc.kind == Inputs::kNegativeZeros)
                  ? negative_zeros(tc.dt, tc.cnt)
                  : random_bits(tc.dt, tc.cnt, tc.kind, 777u + static_cast<uint32_t>(r) * 97u);
    }
    for (const bool copy : {false, true}) {
      for (int32_t r = 0; r < W; ++r) EXPECT_OK(onecat_comm_set_copy_path(comm[r], copy));
      EXPECT(run4([&](int32_t r) {
               const size_t nbytes = tc.cnt * eb;
               out[copy ? 1 : 0][r].resize(nbytes);
               return onecat_memcpy_h2d_async(ptr[r], in[r].data(), nbytes, stream[r]) ==
                          ONECAT_OK &&
                      onecat_comm_all_reduce(comm[r], ptr[r], ptr[r], tc.cnt, tc.dt, stream[r]) ==
                          ONECAT_OK &&
                      onecat_memcpy_d2h_async(out[copy ? 1 : 0][r].data(), ptr[r], nbytes,
                                              stream[r]) == ONECAT_OK &&
                      onecat_stream_sync(stream[r]) == ONECAT_OK;
             }),
             tc.label);
    }
    for (int32_t r = 0; r < W; ++r) {
      EXPECT(out[0][r] == out[1][r], tc.label);
      EXPECT(out[1][r] == out[1][0], tc.label);
      onecat_vram_free(sess[r], raw[r]);
    }
  }
  for (int32_t r = 0; r < W; ++r) EXPECT_OK(onecat_comm_set_copy_path(comm[r], true));

  // 2. TP4 PCIe fused AR+Residual+RMSNorm across M in {1, 5, 16, 20, 32, 64, 128} (eager + Graph).
  constexpr int32_t kHidden = 5120;
  constexpr int32_t kMaxTok = 128;
  constexpr float kEps = 1e-6f;
  void* d_hid[W] = {};
  void* d_res[W] = {};
  void* d_w[W] = {};
  for (int32_t r = 0; r < W; ++r) {
    EXPECT_OK(onecat_vram_alloc(sess[r], static_cast<size_t>(kMaxTok) * kHidden * 2u, &d_hid[r]));
    EXPECT_OK(onecat_vram_alloc(sess[r], static_cast<size_t>(kMaxTok) * kHidden * 2u, &d_res[r]));
    EXPECT_OK(onecat_vram_alloc(sess[r], static_cast<size_t>(kHidden) * 2u, &d_w[r]));
  }
  std::vector<uint16_t> h_w(kHidden);
  for (int i = 0; i < kHidden; ++i) h_w[i] = half_of(0.5f + static_cast<float>(i % 7) * 0.125f);
  for (const int32_t m : {1, 5, 16, 20, 32, 64, 128}) {
    const size_t n = static_cast<size_t>(m) * kHidden;
    std::vector<uint16_t> h_in[W];
    std::vector<uint16_t> h_res(n);
    for (size_t i = 0; i < n; ++i) h_res[i] = half_of(static_cast<float>((i % 9) - 4) * 0.25f);
    for (int32_t r = 0; r < W; ++r) {
      h_in[r].resize(n);
      for (size_t i = 0; i < n; ++i) {
        h_in[r][i] = half_of(static_cast<float>(((i + r * 3) % 11) - 5) * 0.125f);
      }
    }
    std::vector<uint16_t> got_h[W], got_r[W];
    // Test M=20 inside CUDA Graph replay as well (verifies Shared-Host-RAM RS+Norm+AG capture!).
    const bool use_graph = (m == 20 || m == 64);
    OnecatGraphCache gc[W] = {};
    if (use_graph) {
      EXPECT(run4([&](int32_t r) {
               OnecatCommRmsNormDesc desc{d_hid[r], d_res[r], d_w[r], nullptr, m, kHidden, kEps,
                                          false, false};
               return onecat_graph_cache_create(sess[r], &gc[r]) == ONECAT_OK &&
                      onecat_graph_begin_capture(gc[r], stream[r]) == ONECAT_OK &&
                      onecat_comm_all_reduce_rms_norm_fp16(comm[r], &desc, stream[r]) ==
                          ONECAT_OK &&
                      onecat_graph_end_capture(gc[r], 1u, stream[r]) == ONECAT_OK;
             }),
             "TP4 PCIe fused AR+RMSNorm graph capture");
    }
    EXPECT(run4([&](int32_t r) {
             got_h[r].resize(n);
             got_r[r].resize(n);
             OnecatCommRmsNormDesc desc{d_hid[r], d_res[r], d_w[r], nullptr, m, kHidden, kEps,
                                        false, false};
             bool ok = onecat_memcpy_h2d_async(d_w[r], h_w.data(), kHidden * 2u, stream[r]) ==
                           ONECAT_OK &&
                       onecat_memcpy_h2d_async(d_hid[r], h_in[r].data(), n * 2u, stream[r]) ==
                           ONECAT_OK &&
                       onecat_memcpy_h2d_async(d_res[r], h_res.data(), n * 2u, stream[r]) ==
                           ONECAT_OK;
             if (ok) {
               ok = use_graph
                        ? (onecat_graph_launch(gc[r], 1u, stream[r]) == ONECAT_OK)
                        : (onecat_comm_all_reduce_rms_norm_fp16(comm[r], &desc, stream[r]) ==
                           ONECAT_OK);
             }
             return ok &&
                    onecat_memcpy_d2h_async(got_h[r].data(), d_hid[r], n * 2u, stream[r]) ==
                        ONECAT_OK &&
                    onecat_memcpy_d2h_async(got_r[r].data(), d_res[r], n * 2u, stream[r]) ==
                        ONECAT_OK &&
                    onecat_stream_sync(stream[r]) == ONECAT_OK;
           }),
           "TP4 PCIe fused AR+RMSNorm execution");
    if (use_graph) {
      for (int32_t r = 0; r < W; ++r) onecat_graph_cache_destroy(gc[r]);
    }
    // All 4 ranks must be bit-for-bit identical in BOTH hidden_inout and residual_inout!
    for (int32_t r = 1; r < W; ++r) {
      EXPECT(got_h[r] == got_h[0], "TP4 PCIe fused AR+RMSNorm hidden rank mismatch");
      EXPECT(got_r[r] == got_r[0], "TP4 PCIe fused AR+RMSNorm residual rank mismatch");
    }
    // Verify numerical accuracy against FP64 reference.
    for (int32_t tok = 0; tok < m; ++tok) {
      double ssq = 0.0;
      std::vector<double> ref_res(kHidden);
      for (int d = 0; d < kHidden; ++d) {
        const size_t idx = static_cast<size_t>(tok) * kHidden + d;
        double sum = 0.0;
        for (int32_t r = 0; r < W; ++r) sum += static_cast<double>(float_of(h_in[r][idx]));
        ref_res[d] = sum + static_cast<double>(float_of(h_res[idx]));
        const double got_rv = static_cast<double>(float_of(got_r[0][idx]));
        EXPECT(std::fabs(got_rv - ref_res[d]) < 1e-2, "TP4 PCIe residual mismatch vs FP64");
        ssq += ref_res[d] * ref_res[d];
      }
      const double inv_rms = 1.0 / std::sqrt(ssq / static_cast<double>(kHidden) + kEps);
      for (int d = 0; d < kHidden; ++d) {
        const size_t idx = static_cast<size_t>(tok) * kHidden + d;
        const double ref_h = ref_res[d] * inv_rms * static_cast<double>(float_of(h_w[d]));
        const double got_hv = static_cast<double>(float_of(got_h[0][idx]));
        EXPECT(std::fabs(got_hv - ref_h) < 2e-2, "TP4 PCIe normed hidden mismatch vs FP64");
      }
    }
  }
  for (int32_t r = 0; r < W; ++r) {
    onecat_vram_free(sess[r], d_hid[r]);
    onecat_vram_free(sess[r], d_res[r]);
    onecat_vram_free(sess[r], d_w[r]);
  }

  // 3. TP4 PCIe fenced 1-RTT top1x_argmax_split (including exact value ties -> lowest ID wins).
  constexpr int32_t kRows = 64;
  void* d_vals[W] = {};
  void* d_ids[W] = {};
  void* d_out[W] = {};
  std::vector<float> h_vals[W];
  std::vector<int32_t> h_ids[W];
  std::vector<int32_t> ref_ids(kRows);
  for (int32_t r = 0; r < W; ++r) {
    EXPECT_OK(onecat_vram_alloc(sess[r], kRows * sizeof(float), &d_vals[r]));
    EXPECT_OK(onecat_vram_alloc(sess[r], kRows * sizeof(int32_t), &d_ids[r]));
    EXPECT_OK(onecat_vram_alloc(sess[r], kRows * sizeof(int32_t), &d_out[r]));
    h_vals[r].resize(kRows);
    h_ids[r].resize(kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      h_vals[r][i] = (i % 7 == 0) ? 3.5f : static_cast<float>(((i * 13 + r * 5) % 29) - 10);
      h_ids[r][i] = r * 1000 + i;
    }
  }
  for (int32_t i = 0; i < kRows; ++i) {
    float bv = h_vals[0][i];
    int32_t bi = h_ids[0][i];
    for (int32_t r = 1; r < W; ++r) {
      if (h_vals[r][i] > bv || (h_vals[r][i] == bv && h_ids[r][i] < bi)) {
        bv = h_vals[r][i];
        bi = h_ids[r][i];
      }
    }
    ref_ids[i] = bi;
  }
  std::vector<int32_t> got_ids[W];
  EXPECT(run4([&](int32_t r) {
           got_ids[r].resize(kRows);
           return onecat_memcpy_h2d_async(d_vals[r], h_vals[r].data(), kRows * sizeof(float),
                                          stream[r]) == ONECAT_OK &&
                  onecat_memcpy_h2d_async(d_ids[r], h_ids[r].data(), kRows * sizeof(int32_t),
                                          stream[r]) == ONECAT_OK &&
                  onecat_comm_top1x_argmax_split(
                      comm[r], static_cast<const float*>(d_vals[r]),
                      static_cast<const int32_t*>(d_ids[r]), static_cast<int32_t*>(d_out[r]),
                      kRows, stream[r]) == ONECAT_OK &&
                  onecat_memcpy_d2h_async(got_ids[r].data(), d_out[r], kRows * sizeof(int32_t),
                                          stream[r]) == ONECAT_OK &&
                  onecat_stream_sync(stream[r]) == ONECAT_OK;
         }),
         "TP4 PCIe top1x_argmax_split failed");
  for (int32_t r = 0; r < W; ++r) {
    EXPECT(got_ids[r] == ref_ids, "TP4 PCIe top1x_argmax_split mismatch vs reference");
    onecat_vram_free(sess[r], d_vals[r]);
    onecat_vram_free(sess[r], d_ids[r]);
    onecat_vram_free(sess[r], d_out[r]);
  }

  for (int32_t r = 0; r < W; ++r) onecat_comm_destroy(comm[r]);
  for (int32_t r = 0; r < W; ++r) onecat_session_destroy(sess[r]);
  std::printf("  [ok] TP4 PCIe host-reduce parity + fused AR+RMSNorm (M=1..128 + Graph) + top1x_split\n");
  return true;
}

// The host and staging buffers of a slot grow with the largest call so far, behind the first
// rendezvous. Four calls of changing size are issued back to back on one stream without a host
// wait in between, so the growing calls find the copies of the call before them still queued.
bool test_changing_sizes_back_to_back() {
  const size_t counts[] = {kFp16Count, 3u * 1024u * 1024u / 2u, kFp16Count, 5u * 1024u * 1024u / 2u};
  constexpr int kCalls = 4;
  constexpr int kPasses = 4;
  for (int pass = 0; pass < kPasses; ++pass) {
    Group g;
    if (!g.create() || !g.set_copy_path(true)) return false;
    RankBuf bufs[kCalls][kRanks];
    for (int k = 0; k < kCalls; ++k) {
      EXPECT(alloc_bufs(g, bufs[k], ONECAT_DTYPE_FP16, counts[k]), "allocation failed");
    }
    EXPECT(run_ranks([&](int32_t r) {
             for (int k = 0; k < kCalls; ++k) {
               if (!fill(r, bufs[k][r], 20 + k, g.compute[r])) return false;
             }
             for (int k = 0; k < kCalls; ++k) {
               if (onecat_comm_all_reduce(g.comm[r], bufs[k][r].dev, bufs[k][r].dev, counts[k],
                                          ONECAT_DTYPE_FP16, g.compute[r]) != ONECAT_OK) {
                 return false;
               }
             }
             for (int k = 0; k < kCalls; ++k) {
               if (!matches_reference(r, bufs[k][r], 20 + k, g.compute[r], "changing sizes")) {
                 return false;
               }
             }
             return true;
           }),
           "calls of changing size do not match the FP64 reference");
    for (int k = 0; k < kCalls; ++k) free_bufs(g, bufs[k]);
    g.destroy();
  }
  std::printf("  [ok] 2 MiB + 6 B, 3 MiB, 2 MiB + 6 B, 5 MiB back to back, %d fresh groups\n", kPasses);
  return true;
}

// Two groups on the same devices on the copy path at once: first one thread per rank issues the
// two groups alternately, then one thread per rank and group issues concurrently.
bool test_two_groups() {
  Group a;
  Group b;
  if (!a.create() || !b.create() || !a.set_copy_path(true) || !b.set_copy_path(true)) return false;
  RankBuf bufs_a[kRanks];
  RankBuf bufs_b[kRanks];
  EXPECT(alloc_bufs(a, bufs_a, ONECAT_DTYPE_FP16, kFp16Count), "allocation failed");
  EXPECT(alloc_bufs(b, bufs_b, ONECAT_DTYPE_FP32, kFp32Count), "allocation failed");
  constexpr int kRounds = 6;
  for (int round = 0; round < kRounds; ++round) {
    EXPECT(run_ranks([&](int32_t r) {
             return fill(r, bufs_a[r], 40 + round, a.compute[r]) &&
                    fill(r, bufs_b[r], 60 + round, b.compute[r]) &&
                    onecat_comm_all_reduce(a.comm[r], bufs_a[r].dev, bufs_a[r].dev, kFp16Count,
                                           ONECAT_DTYPE_FP16, a.compute[r]) == ONECAT_OK &&
                    onecat_comm_all_reduce(b.comm[r], bufs_b[r].dev, bufs_b[r].dev, kFp32Count,
                                           ONECAT_DTYPE_FP32, b.compute[r]) == ONECAT_OK &&
                    matches_reference(r, bufs_a[r], 40 + round, a.compute[r], "group A") &&
                    matches_reference(r, bufs_b[r], 60 + round, b.compute[r], "group B");
           }),
           "two groups issued from one thread per rank do not match the FP64 reference");
  }
  for (int round = 0; round < kRounds; ++round) {
    std::atomic<bool> ok_a{true};
    std::atomic<bool> ok_b{true};
    std::thread group_a([&]() {
      ok_a = run_ranks([&](int32_t r) {
        return fill(r, bufs_a[r], 80 + round, a.compute[r]) &&
               onecat_comm_all_reduce(a.comm[r], bufs_a[r].dev, bufs_a[r].dev, kFp16Count,
                                      ONECAT_DTYPE_FP16, a.compute[r]) == ONECAT_OK &&
               matches_reference(r, bufs_a[r], 80 + round, a.compute[r], "group A concurrent");
      });
    });
    std::thread group_b([&]() {
      ok_b = run_ranks([&](int32_t r) {
        return fill(r, bufs_b[r], 100 + round, b.compute[r]) &&
               onecat_comm_all_reduce(b.comm[r], bufs_b[r].dev, bufs_b[r].dev, kFp32Count,
                                      ONECAT_DTYPE_FP32, b.compute[r]) == ONECAT_OK &&
               matches_reference(r, bufs_b[r], 100 + round, b.compute[r], "group B concurrent");
      });
    });
    group_a.join();
    group_b.join();
    EXPECT(ok_a.load() && ok_b.load(), "two groups issued concurrently do not match the reference");
  }
  free_bufs(a, bufs_a);
  free_bufs(b, bufs_b);
  b.destroy();
  a.destroy();
  std::printf("  [ok] two groups on the copy path, alternating and concurrent, %d rounds each\n",
              kRounds);
  return true;
}

// Only rank 0 issues on the default stream: it is refused at the first rendezvous, so rank 1
// returns an error instead of waiting for ever, and the group goes on.
bool test_default_stream_on_one_rank() {
  Group g;
  if (!g.create() || !g.set_copy_path(true)) return false;
  RankBuf bufs[kRanks];
  EXPECT(alloc_bufs(g, bufs, ONECAT_DTYPE_FP16, kFp16Count), "allocation failed");
  const OnecatStream one_default[kRanks] = {nullptr, g.compute[1]};
  std::atomic<int> own{0};
  std::atomic<int> peer{0};
  (void)run_ranks_within(60, [&](int32_t r) {
    const OnecatStatus st = onecat_comm_all_reduce(g.comm[r], bufs[r].dev, bufs[r].dev,
                                                   kFp16Count, ONECAT_DTYPE_FP16, one_default[r]);
    const std::string err = onecat_last_error();
    if (r == 0 && st == ONECAT_ERR_UNSUPPORTED && err.find("default stream") != std::string::npos) {
      own.fetch_add(1);
    }
    if (r == 1 && st == ONECAT_ERR_COMM && err.find("rank 0 of the group failed") != std::string::npos) {
      peer.fetch_add(1);
    }
    return true;
  });
  EXPECT(own.load() == 1 && peer.load() == 1,
         "the default stream on rank 0 alone must reach rank 1 as an error");
  EXPECT(count_status(g, bufs, g.compute, ONECAT_OK, "") == kRanks,
         "the group must stay usable after the default stream on one rank");
  free_bufs(g, bufs);
  g.destroy();
  std::printf("  [ok] the default stream on one rank reaches the other rank as an error\n");
  return true;
}

// A single-GPU communicator has no copy path and says so.
bool test_single_gpu_refuses() {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  EXPECT_OK(onecat_session_create(0, &sess));
  EXPECT_OK(onecat_comm_create_local_p2p(&sess, 1, &comm));
  EXPECT(onecat_comm_set_copy_path(comm, true) == ONECAT_ERR_UNSUPPORTED &&
             std::string(onecat_last_error()).find("host-mapped") != std::string::npos,
         "a single-GPU communicator must refuse the copy path");
  onecat_comm_destroy(comm);
  onecat_session_destroy(sess);
  std::printf("  [ok] a single-GPU communicator refuses the copy path\n");
  return true;
}

// Verifies transport-agnostic `onecat_comm_all_reduce_begin` / `end` across
// NVLink Peer-DMA and Host-Mapped CommWorker (2-in-flight FIFO pipelining,
// single-chunk + >21.3 MiB multi-chunk, odd tails, and exact bit parity vs sync).
bool test_tp4_async_begin_end(int32_t dev_count) {
  const int32_t W = (dev_count >= 4) ? 4 : 2;
  OnecatSession sess[4] = {};
  OnecatComm comm[4] = {};
  OnecatStream stream[4] = {};
  for (int32_t r = 0; r < W; ++r) {
    EXPECT_OK(onecat_session_create(r, &sess[r]));
    stream[r] = onecat_session_compute_stream(sess[r]);
  }
  EXPECT_OK(onecat_comm_create_local_p2p(sess, W, comm));

  // Case 1: 2-in-flight FIFO pipelined FP16 (2048x5120 = 20 MiB Part A + Part B)
  // Case 2: Multi-chunk >21.3 MiB (12,582,917 FP16 elems = 24 MiB + 10 B odd tail)
  // Case 3: FP32 4 MiB + 12 B odd tail
  struct Case {
    OnecatDtype dtype;
    size_t count;
    const char* label;
  };
  const Case cases[] = {
      {ONECAT_DTYPE_FP16, 2048u * 5120u, "FP16 20 MiB (2-in-flight)"},
      {ONECAT_DTYPE_FP16, 12u * 1024u * 1024u + 5u, "FP16 24 MiB + 10 B multi-chunk"},
      {ONECAT_DTYPE_FP32, 1024u * 1024u + 3u, "FP32 4 MiB + 12 B"},
  };
  bool all_ok = true;
  for (const Case& tc : cases) {
    const size_t elem_b = (tc.dtype == ONECAT_DTYPE_FP16) ? 2u : 4u;
    const size_t bytes = tc.count * elem_b;
    void* d_a[4] = {};
    void* d_b[4] = {};
    void* d_ref_a[4] = {};
    void* d_ref_b[4] = {};
    std::vector<uint8_t> h_in_a[4], h_in_b[4], h_got_a[4], h_got_b[4], h_ref_a[4], h_ref_b[4];
    for (int32_t r = 0; r < W; ++r) {
      EXPECT_OK(onecat_vram_alloc(sess[r], bytes, &d_a[r]));
      EXPECT_OK(onecat_vram_alloc(sess[r], bytes, &d_b[r]));
      EXPECT_OK(onecat_vram_alloc(sess[r], bytes, &d_ref_a[r]));
      EXPECT_OK(onecat_vram_alloc(sess[r], bytes, &d_ref_b[r]));
      h_in_a[r].resize(bytes);
      h_in_b[r].resize(bytes);
      h_got_a[r].resize(bytes);
      h_got_b[r].resize(bytes);
      h_ref_a[r].resize(bytes);
      h_ref_b[r].resize(bytes);
      std::mt19937 rng(static_cast<uint32_t>(1001 + r * 37 + tc.count));
      auto fill_buf = [&](std::vector<uint8_t>& buf) {
        if (tc.dtype == ONECAT_DTYPE_FP16) {
          auto* p = reinterpret_cast<uint16_t*>(buf.data());
          for (size_t i = 0; i < tc.count; ++i) {
            const uint32_t u = rng();
            const uint32_t exp = 1u + ((u >> 11) % 20u);
            p[i] = static_cast<uint16_t>(((u >> 31) << 15) | (exp << 10) | (u & 0x3FFu));
          }
          if (tc.count >= 16) {
            // Sprinkle -0.0 in vectorized prefix and tail.
            for (size_t i = 0; i < 8; ++i) p[i] = 0x8000u;
            for (size_t i = tc.count - 5; i < tc.count; ++i) p[i] = 0x8000u;
          }
        } else {
          auto* p = reinterpret_cast<float*>(buf.data());
          for (size_t i = 0; i < tc.count; ++i) {
            p[i] = static_cast<float>(static_cast<int32_t>(rng() & 255u) - 128) * 0.125f;
          }
        }
      };
      fill_buf(h_in_a[r]);
      fill_buf(h_in_b[r]);
      EXPECT_OK(onecat_memcpy_h2d_async(d_a[r], h_in_a[r].data(), bytes, stream[r]));
      EXPECT_OK(onecat_memcpy_h2d_async(d_b[r], h_in_b[r].data(), bytes, stream[r]));
      EXPECT_OK(onecat_memcpy_h2d_async(d_ref_a[r], h_in_a[r].data(), bytes, stream[r]));
      EXPECT_OK(onecat_memcpy_h2d_async(d_ref_b[r], h_in_b[r].data(), bytes, stream[r]));
      EXPECT_OK(onecat_stream_sync(stream[r]));
    }

    // Reference sync AllReduce on both halves.
    std::atomic<bool> ref_ok{true};
    {
      std::vector<std::thread> ts;
      for (int32_t r = 0; r < W; ++r) {
        ts.emplace_back([&, r]() {
          if (onecat_comm_all_reduce(comm[r], d_ref_a[r], d_ref_a[r], tc.count, tc.dtype,
                                     stream[r]) != ONECAT_OK ||
              onecat_comm_all_reduce(comm[r], d_ref_b[r], d_ref_b[r], tc.count, tc.dtype,
                                     stream[r]) != ONECAT_OK ||
              onecat_stream_sync(stream[r]) != ONECAT_OK) {
            ref_ok = false;
          }
        });
      }
      for (auto& t : ts) t.join();
    }
    EXPECT(ref_ok.load(), "sync reference failed for async test");

    // 2-in-flight async begin(A), begin(B), end(A), end(B) — twice back-to-back to test slot reuse.
    std::atomic<bool> async_ok{true};
    {
      std::vector<std::thread> ts;
      for (int32_t r = 0; r < W; ++r) {
        ts.emplace_back([&, r]() {
          uint64_t tok_a = 0, tok_b = 0;
          if (onecat_comm_all_reduce_begin(comm[r], d_a[r], d_a[r], tc.count, tc.dtype,
                                           stream[r], &tok_a) != ONECAT_OK ||
              tok_a == 0 ||
              onecat_comm_all_reduce_begin(comm[r], d_b[r], d_b[r], tc.count, tc.dtype,
                                           stream[r], &tok_b) != ONECAT_OK ||
              tok_b == 0 ||
              onecat_comm_all_reduce_end(comm[r], tok_a, stream[r]) != ONECAT_OK ||
              onecat_comm_all_reduce_end(comm[r], tok_b, stream[r]) != ONECAT_OK ||
              onecat_stream_sync(stream[r]) != ONECAT_OK) {
            async_ok = false;
          }
        });
      }
      for (auto& t : ts) t.join();
    }
    EXPECT(async_ok.load(), "async begin/end failed");

    for (int32_t r = 0; r < W; ++r) {
      EXPECT_OK(onecat_memcpy_d2h_async(h_got_a[r].data(), d_a[r], bytes, stream[r]));
      EXPECT_OK(onecat_memcpy_d2h_async(h_got_b[r].data(), d_b[r], bytes, stream[r]));
      EXPECT_OK(onecat_memcpy_d2h_async(h_ref_a[r].data(), d_ref_a[r], bytes, stream[r]));
      EXPECT_OK(onecat_memcpy_d2h_async(h_ref_b[r].data(), d_ref_b[r], bytes, stream[r]));
      EXPECT_OK(onecat_stream_sync(stream[r]));
      if (std::memcmp(h_got_a[r].data(), h_ref_a[r].data(), bytes) != 0 ||
          std::memcmp(h_got_b[r].data(), h_ref_b[r].data(), bytes) != 0) {
        all_ok = false;
        std::fprintf(stderr, "  [FAIL] async bit mismatch on rank %d for %s\n", r, tc.label);
        EXPECT(false, "async bit mismatch vs sync all_reduce");
      }
      (void)onecat_vram_free(sess[r], d_a[r]);
      (void)onecat_vram_free(sess[r], d_b[r]);
      (void)onecat_vram_free(sess[r], d_ref_a[r]);
      (void)onecat_vram_free(sess[r], d_ref_b[r]);
    }
  }
  for (int32_t r = 0; r < W; ++r) {
    onecat_comm_destroy(comm[r]);
    onecat_session_destroy(sess[r]);
  }
  if (all_ok) {
    std::printf("  [ok] TP%d async begin/end (2-in-flight + multi-chunk + -0.0 bit-exact)\n", W);
  }
  return all_ok;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM 2.0.0 L1 host-mapped copy-path all-reduce ===\n");
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count < kRanks) {
    std::printf("[SKIP] needs %d CUDA devices, found %d\n", kRanks, dev_count);
    return 77;
  }
  bool ok = true;
  ok = ok && test_default_enabled_and_transport();
  ok = ok && test_route_starts_at_one_mib();
  // Random bit patterns: whole vector bodies, several 16 MiB kernel chunks, scalar tails.
  constexpr Inputs kRand = Inputs::kRandom;
  constexpr Inputs kNegZero = Inputs::kNegativeZeros;
  constexpr auto kF16 = ONECAT_DTYPE_FP16;
  constexpr auto kF32 = ONECAT_DTYPE_FP32;
  ok = ok && test_same_bytes_as_kernels(kF16, 4194312u, 0u, kRand, "FP16 8 MiB + 16 B");
  ok = ok && test_same_bytes_as_kernels(kF16, 10485765u, 0u, kRand, "FP16 20 MiB + 10 B");
  ok = ok && test_same_bytes_as_kernels(kF32, 3145731u, 0u, kRand, "FP32 12 MiB + 12 B");
  ok = ok && test_same_bytes_as_kernels(kF16, 524293u, 0u, kRand, "FP16 1 MiB + 10 B");
  ok = ok && test_same_bytes_as_kernels(kF32, 262147u, 0u, kRand, "FP32 1 MiB + 12 B");
  ok = ok && test_same_bytes_as_kernels(kF16, 524293u, 2u, kRand, "FP16 1 MiB + 10 B, unaligned");
  ok = ok && test_same_bytes_as_kernels(kF32, 262147u, 4u, kRand, "FP32 1 MiB + 12 B, unaligned");
  ok = ok && test_same_bytes_as_kernels(kF16, 10485765u, 2u, kRand, "FP16 20 MiB + 10 B, unaligned");
  // Infinities and NaNs with random payloads, aligned and unaligned.
  constexpr Inputs kNonFin = Inputs::kNonFinite;
  ok = ok && test_same_bytes_as_kernels(kF16, 4194312u, 0u, kNonFin, "Inf/NaN FP16 8 MiB + 16 B");
  ok = ok && test_same_bytes_as_kernels(kF16, 524293u, 2u, kNonFin, "Inf/NaN FP16 1 MiB, unaligned");
  ok = ok && test_same_bytes_as_kernels(kF32, 3145731u, 0u, kNonFin, "Inf/NaN FP32 12 MiB + 12 B");
  ok = ok && test_same_bytes_as_kernels(kF32, 262147u, 4u, kNonFin, "Inf/NaN FP32 1 MiB, unaligned");
  // Only negative zeros, in every body: vectorised and tail (5 FP16 / 3 FP32 elements), aligned
  // and unaligned, one and two kernel chunks.
  ok = ok && test_same_bytes_as_kernels(kF16, 524293u, 0u, kNegZero, "-0 FP16 1 MiB + 10 B");
  ok = ok && test_same_bytes_as_kernels(kF16, 524293u, 2u, kNegZero, "-0 FP16 1 MiB, unaligned");
  ok = ok && test_same_bytes_as_kernels(kF32, 262147u, 0u, kNegZero, "-0 FP32 1 MiB + 12 B");
  ok = ok && test_same_bytes_as_kernels(kF32, 262147u, 4u, kNegZero, "-0 FP32 1 MiB, unaligned");
  ok = ok && test_same_bytes_as_kernels(kF16, 10485765u, 0u, kNegZero, "-0 FP16 20 MiB + 10 B");
  ok = ok && test_same_bytes_as_kernels(kF32, 5242883u, 4u, kNegZero, "-0 FP32 20 MiB + 12 B, unaligned");
  ok = ok && test_odd_sizes_and_alternating_streams(ONECAT_DTYPE_FP16, kFp16Count, "FP16 2 MiB + 6 B");
  ok = ok && test_odd_sizes_and_alternating_streams(ONECAT_DTYPE_FP32, kFp32Count, "FP32 2 MiB + 4 B");
  ok = ok && test_switch_off_returns_to_kernels();
  ok = ok && test_capture_stays_on_kernels();
  ok = ok && test_stream_slots_and_failures();
  ok = ok && test_default_stream_on_one_rank();
  ok = ok && test_zero_vram_staging_large_tensor();
  ok = ok && test_changing_sizes_back_to_back();
  ok = ok && test_two_groups();
  ok = ok && test_single_gpu_refuses();
  ok = ok && test_tp4_host_copy_fused_norm_and_top1x(dev_count);
  ok = ok && test_tp4_async_begin_end(dev_count);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL COPY-PATH ALL-REDUCE TESTS PASSED ===\n");
  return 0;
}
