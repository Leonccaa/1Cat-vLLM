// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Runs one operator on two streams of one card at the same time and compares every call bit for
// bit with the same call run alone. Shared by the MoE tests that check caller-owned scratch.
#pragma once

#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace two_stream_check {

inline int g_failures = 0;

#define EXPECT(cond, ...)                                         \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++two_stream_check::g_failures;                             \
    }                                                             \
  } while (0)

// A failed runtime call leaves nothing to compare: report it and stop.
#define REQUIRE_OK(expr)                                                               \
  do {                                                                                 \
    if ((expr) != ONECAT_OK) {                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: %s: %s\n", __FILE__, __LINE__, #expr,        \
                   onecat_last_error());                                               \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

// Device memory of a session, freed with the pool.
class Pool {
 public:
  explicit Pool(OnecatSession session) : session_(session) {}
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  ~Pool() {
    for (void* p : blocks_) onecat_vram_free(session_, p);
  }
  void* alloc(size_t bytes) {
    void* p = nullptr;
    REQUIRE_OK(onecat_vram_alloc(session_, bytes, &p));
    blocks_.push_back(p);
    return p;
  }
  void* zeroed(size_t bytes, OnecatStream stream) {
    void* p = alloc(bytes);
    REQUIRE_OK(onecat_memset_async(p, 0, bytes, stream));
    return p;
  }
  template <typename T>
  T* upload(const std::vector<T>& host, OnecatStream stream) {
    T* p = static_cast<T*>(alloc(host.size() * sizeof(T)));
    REQUIRE_OK(onecat_memcpy_h2d_async(p, host.data(), host.size() * sizeof(T), stream));
    REQUIRE_OK(onecat_stream_sync(stream));
    return p;
  }

 private:
  OnecatSession session_;
  std::vector<void*> blocks_;
};

template <typename T>
std::vector<T> download(const void* device, size_t count, OnecatStream stream) {
  std::vector<T> host(count);
  REQUIRE_OK(onecat_memcpy_d2h_async(host.data(), device, count * sizeof(T), stream));
  REQUIRE_OK(onecat_stream_sync(stream));
  return host;
}

// FP16 bits of a value (truncated; subnormals become zero).
inline uint16_t half_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 112;
  if (exponent <= 0) return static_cast<uint16_t>(sign);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) |
                               ((bits >> 13) & 0x3ffu));
}

inline std::vector<uint16_t> random_halves(size_t count, float sigma, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, sigma);
  std::vector<uint16_t> values(count);
  for (uint16_t& v : values) v = half_bits(dist(rng));
  return values;
}

// Random bytes in [low, high].
inline std::vector<uint8_t> random_bytes(size_t count, int low, int high, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> values(count);
  const uint32_t span = static_cast<uint32_t>(high - low + 1);
  for (uint8_t& v : values) v = static_cast<uint8_t>(low + static_cast<int>(rng() % span));
  return values;
}

constexpr int kBacklog = 16;  // calls queued on each stream before either is read

// One side of the check: `launch(i)` runs the operator into output set i (0 to kBacklog - 1),
// `read(i)` returns that set as comparable bytes, `clear(i)` overwrites it.
struct Side {
  OnecatStream stream;
  std::function<OnecatStatus(int)> launch;
  std::function<std::vector<uint8_t>(int)> read;
  std::function<void(int)> clear;
};

struct WrongCalls {
  int a = 0, b = 0;
};

// Calls that differ from the same call run alone, over `rounds` rounds of kBacklog calls a stream.
inline WrongCalls count_wrong_calls(const Side& a, const Side& b, int rounds) {
  const auto alone = [](const Side& side) {
    side.clear(0);
    const std::vector<uint8_t> cleared = side.read(0);
    REQUIRE_OK(side.launch(0));
    REQUIRE_OK(onecat_stream_sync(side.stream));
    std::vector<uint8_t> result = side.read(0);
    EXPECT(result != cleared, "a call run alone wrote no result");
    return result;
  };
  const std::vector<uint8_t> want_a = alone(a), want_b = alone(b);
  WrongCalls wrong;
  for (int round = 0; round < rounds; ++round) {
    for (int i = 0; i < kBacklog; ++i) {
      a.clear(i);
      b.clear(i);
    }
    for (int i = 0; i < kBacklog; ++i) {
      REQUIRE_OK(a.launch(i));
      REQUIRE_OK(b.launch(i));
    }
    REQUIRE_OK(onecat_stream_sync(a.stream));
    REQUIRE_OK(onecat_stream_sync(b.stream));
    for (int i = 0; i < kBacklog; ++i) {
      wrong.a += a.read(i) != want_a;
      wrong.b += b.read(i) != want_b;
    }
  }
  return wrong;
}

template <typename T>
void append_bytes(std::vector<uint8_t>& out, const std::vector<T>& values) {
  const auto* begin = reinterpret_cast<const uint8_t*>(values.data());
  out.insert(out.end(), begin, begin + values.size() * sizeof(T));
}

// Session with a second stream; the body runs with both. Returns the exit code of the test.
inline int run(const char* name,
               const std::function<void(OnecatSession, OnecatStream, OnecatStream)>& body) {
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping %s.\n", name);
    return 0;
  }
  OnecatSession session = nullptr;
  REQUIRE_OK(onecat_session_create(0, &session));
  OnecatStream second = nullptr;
  REQUIRE_OK(onecat_stream_create(session, 0, &second));
  body(session, onecat_session_compute_stream(session), second);
  onecat_stream_destroy(second);
  onecat_session_destroy(session);
  std::printf("%s: %s (%d failures)\n", name, g_failures == 0 ? "PASS" : "FAIL", g_failures);
  return g_failures == 0 ? 0 : 1;
}

}  // namespace two_stream_check
