// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// The one-shot and the fused AllReduce kernels take this rank's share from the
// source buffer and only the peer shares from the staging buffers. Every output
// is checked bit for bit against a CPU sum in the kernels' own order (FP16 and
// FP32, aligned and unaligned, vector tail, separate and in place, fused with
// and without residual). The normalised output of the fused kernel is checked
// with a tolerance and must be equal on every rank. A digest of all outputs is
// printed, so that two builds of the library can be compared byte for byte.
// Uses all visible cards, at most 4.
//
// Registered with ONECAT_DISABLE_NVLINK=1 (CMakeLists.txt): in a group with
// direct peer access the aligned calls take the LL kernels instead. Run without
// it on cards with peer access, the test fails; with fewer than two cards it
// skips (exit code 77).

#include <onecat/comm.h>
#include <onecat/runtime.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
int g_cases = 0;
uint64_t g_digest = 0xcbf29ce484222325ull;

void digest(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < bytes; ++i) {
    g_digest = (g_digest ^ p[i]) * 0x100000001b3ull;
  }
}

#define REQUIRE(expr)                                                          \
  do {                                                                         \
    if ((expr) != ONECAT_OK) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d %s: %s\n", __FILE__, __LINE__, #expr, \
                   onecat_last_error());                                       \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    const float v = std::ldexp(static_cast<float>(mant), -24);
    return (h & 0x8000u) != 0 ? -v : v;
  }
  return std::bit_cast<float>(sign | ((exp == 31 ? 255u : exp + 112u) << 23) |
                              (mant << 13));
}

// Round to nearest even, as __float2half_rn does (finite inputs only).
uint16_t float_to_half(float f) {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const float a = std::fabs(f);
  if (a >= 65520.0f) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (a < std::ldexp(1.0f, -14)) {
    return static_cast<uint16_t>(
        sign | static_cast<uint32_t>(std::nearbyint(std::ldexp(a, 24))));
  }
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  const uint32_t rounded = abs_bits + 0x0FFFu + ((abs_bits >> 13) & 1u);
  return static_cast<uint16_t>(sign | ((rounded >> 13) - (112u << 10)));
}

// Deterministic values with a wide spread of exponents, so that another
// summation order shows up.
float sample(uint32_t rank, uint32_t i, int exp_spread) {
  uint32_t x = (i * 2654435761u) ^ ((rank + 1u) * 40503u);
  x ^= x >> 13;
  x *= 1274126177u;
  x ^= x >> 16;
  const float m = 1.0f + static_cast<float>(x & 0x3FFFFFu) / 4194304.0f;
  const int e =
      static_cast<int>((x >> 23) % static_cast<uint32_t>(exp_spread)) -
      exp_spread / 2;
  return std::ldexp((x & 0x400000u) != 0 ? -m : m, e);
}

// Sum of the ranks' values in the order of the kernels: pairwise (0+2)+(1+3) on
// the vectorised path of four ranks, rank order everywhere else.
float reference_sum(const std::vector<float>& v, bool vectorised) {
  if (vectorised && v.size() == 4) {
    return (v[0] + v[2]) + (v[1] + v[3]);
  }
  float acc = 0.0f;
  for (float x : v) {
    acc += x;
  }
  return acc;
}

struct Group {
  int world = 0;
  std::vector<OnecatSession> sessions;
  std::vector<OnecatComm> comms;
  std::vector<OnecatStream> streams;

  template <typename Fn>
  void on_all_ranks(Fn&& fn) {
    std::vector<std::thread> threads;
    for (int r = 0; r < world; ++r) {
      threads.emplace_back([&, r] { fn(r); });
    }
    for (auto& t : threads) {
      t.join();
    }
  }

  std::vector<void*> alloc(size_t bytes) const {
    std::vector<void*> out(static_cast<size_t>(world), nullptr);
    for (int r = 0; r < world; ++r) {
      REQUIRE(onecat_vram_alloc(sessions[r], bytes, &out[r]));
    }
    return out;
  }

  void release(std::vector<void*>& buffers) const {
    for (int r = 0; r < world; ++r) {
      onecat_vram_free(sessions[r], buffers[r]);
    }
  }

  void upload(void* dst, const void* src, size_t bytes, int r) const {
    REQUIRE(onecat_memcpy_h2d_async(dst, src, bytes, streams[r]));
    REQUIRE(onecat_stream_sync(streams[r]));
  }

  void download(void* dst, const void* src, size_t bytes, int r) const {
    REQUIRE(onecat_memcpy_d2h_async(dst, src, bytes, streams[r]));
    REQUIRE(onecat_stream_sync(streams[r]));
  }
};

void report(bool ok, const char* kernel, const char* shape, size_t mismatches) {
  ++g_cases;
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] %s %s: %zu mismatches\n", kernel, shape,
                 mismatches);
  }
}

// T is the storage type: uint16_t (FP16) or uint32_t (FP32 bits). `offset`
// elements of padding make both pointers unaligned, which selects the scalar
// kernels.
template <typename T>
void check_all_reduce(Group& g, size_t count, size_t offset, bool in_place) {
  constexpr bool kHalf = sizeof(T) == 2;
  const size_t bytes = count * sizeof(T);
  const size_t lane = kHalf ? 8 : 4;
  std::vector<std::vector<T>> input(static_cast<size_t>(g.world),
                                    std::vector<T>(count));
  for (int r = 0; r < g.world; ++r) {
    for (size_t i = 0; i < count; ++i) {
      const float v = sample(static_cast<uint32_t>(r), static_cast<uint32_t>(i),
                             kHalf ? 16 : 30);
      if constexpr (kHalf) {
        input[r][i] = float_to_half(v);
      } else {
        input[r][i] = std::bit_cast<uint32_t>(v);
      }
    }
  }
  std::vector<T> expected(count);
  std::vector<float> shares(static_cast<size_t>(g.world));
  for (size_t i = 0; i < count; ++i) {
    for (int r = 0; r < g.world; ++r) {
      if constexpr (kHalf) {
        shares[r] = half_to_float(input[r][i]);
      } else {
        shares[r] = std::bit_cast<float>(input[r][i]);
      }
    }
    const float sum =
        reference_sum(shares, offset == 0 && i < count / lane * lane);
    if constexpr (kHalf) {
      expected[i] = float_to_half(sum);
    } else {
      expected[i] = std::bit_cast<uint32_t>(sum);
    }
  }

  auto src = g.alloc(bytes + offset * sizeof(T));
  auto dst = g.alloc(bytes + offset * sizeof(T));
  for (int r = 0; r < g.world; ++r) {
    g.upload(static_cast<T*>(src[r]) + offset, input[r].data(), bytes, r);
  }
  g.on_all_ranks([&](int r) {
    T* from = static_cast<T*>(src[r]) + offset;
    T* to = in_place ? from : static_cast<T*>(dst[r]) + offset;
    REQUIRE(onecat_comm_all_reduce(
        g.comms[r], from, to, count,
        kHalf ? ONECAT_DTYPE_FP16 : ONECAT_DTYPE_FP32, g.streams[r]));
    REQUIRE(onecat_stream_sync(g.streams[r]));
  });
  size_t mismatches = 0;
  std::vector<T> got(count);
  for (int r = 0; r < g.world; ++r) {
    T* to = static_cast<T*>(in_place ? src[r] : dst[r]) + offset;
    g.download(got.data(), to, bytes, r);
    digest(got.data(), bytes);
    for (size_t i = 0; i < count; ++i) {
      mismatches += got[i] != expected[i] ? 1 : 0;
    }
    if (!in_place) {  // the source must survive a call with separate buffers
      g.download(got.data(), static_cast<T*>(src[r]) + offset, bytes, r);
      for (size_t i = 0; i < count; ++i) {
        mismatches += got[i] != input[r][i] ? 1 : 0;
      }
    }
  }
  char shape[96];
  std::snprintf(shape, sizeof(shape), "count=%zu offset=%zu %s", count, offset,
                in_place ? "in place" : "separate");
  report(mismatches == 0, kHalf ? "all_reduce fp16" : "all_reduce fp32", shape,
         mismatches);
  g.release(src);
  g.release(dst);
}

void check_fused(Group& g, int rows, int hidden, size_t offset, bool residual) {
  const size_t count = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
  const size_t bytes = count * sizeof(uint16_t);
  const size_t padded = bytes + offset * sizeof(uint16_t);
  const bool vectorised = offset == 0 && hidden % 8 == 0;
  constexpr float kEps = 1e-6f;

  std::vector<std::vector<uint16_t>> input(static_cast<size_t>(g.world),
                                           std::vector<uint16_t>(count));
  std::vector<uint16_t> res(count);
  std::vector<uint16_t> weight(static_cast<size_t>(hidden));
  for (size_t i = 0; i < count; ++i) {
    res[i] = float_to_half(sample(17u, static_cast<uint32_t>(i), 8));
    for (int r = 0; r < g.world; ++r) {
      input[r][i] = float_to_half(
          sample(static_cast<uint32_t>(r), static_cast<uint32_t>(i), 8));
    }
  }
  for (int d = 0; d < hidden; ++d) {
    weight[d] =
        float_to_half(1.0f + 0.125f * sample(23u, static_cast<uint32_t>(d), 4));
  }
  std::vector<uint16_t> expected(count);
  std::vector<float> shares(static_cast<size_t>(g.world));
  for (size_t i = 0; i < count; ++i) {
    for (int r = 0; r < g.world; ++r) {
      shares[r] = half_to_float(input[r][i]);
    }
    float sum = reference_sum(shares, vectorised);
    if (residual) {
      sum += half_to_float(res[i]);
    }
    expected[i] = float_to_half(sum);
  }

  auto d_hidden = g.alloc(padded);
  auto d_res = g.alloc(padded);
  auto d_weight =
      g.alloc(static_cast<size_t>(hidden) * sizeof(uint16_t) + offset * 2);
  for (int r = 0; r < g.world; ++r) {
    g.upload(static_cast<uint16_t*>(d_hidden[r]) + offset, input[r].data(),
             bytes, r);
    g.upload(static_cast<uint16_t*>(d_res[r]) + offset, res.data(), bytes, r);
    g.upload(static_cast<uint16_t*>(d_weight[r]) + offset, weight.data(),
             static_cast<size_t>(hidden) * sizeof(uint16_t), r);
  }
  g.on_all_ranks([&](int r) {
    OnecatCommRmsNormDesc desc{};
    desc.hidden_inout = static_cast<uint16_t*>(d_hidden[r]) + offset;
    desc.residual_inout =
        residual ? static_cast<uint16_t*>(d_res[r]) + offset : nullptr;
    desc.norm_weight = static_cast<uint16_t*>(d_weight[r]) + offset;
    desc.num_tokens = rows;
    desc.hidden_size = hidden;
    desc.eps = kEps;
    REQUIRE(
        onecat_comm_all_reduce_rms_norm_fp16(g.comms[r], &desc, g.streams[r]));
    REQUIRE(onecat_stream_sync(g.streams[r]));
  });

  size_t mismatches = 0;
  std::vector<uint16_t> first(count);
  std::vector<uint16_t> got(count);
  for (int r = 0; r < g.world; ++r) {
    g.download(got.data(), static_cast<uint16_t*>(d_hidden[r]) + offset, bytes,
               r);
    digest(got.data(), bytes);
    if (r == 0) {
      first = got;
      for (int t = 0; t < rows; ++t) {
        const size_t base =
            static_cast<size_t>(t) * static_cast<size_t>(hidden);
        double sum_sq = 0.0;
        for (int d = 0; d < hidden; ++d) {
          const double x = half_to_float(expected[base + d]);
          sum_sq += x * x;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / hidden + kEps);
        for (int d = 0; d < hidden; ++d) {
          const double want = half_to_float(expected[base + d]) * inv_rms *
                              half_to_float(weight[d]);
          const double have = half_to_float(got[base + d]);
          mismatches +=
              std::fabs(have - want) > 2e-3 * std::fabs(want) + 1e-5 ? 1 : 0;
        }
      }
    } else {
      for (size_t i = 0; i < count; ++i) {
        mismatches += got[i] != first[i] ? 1 : 0;
      }
    }
    if (residual) {
      g.download(got.data(), static_cast<uint16_t*>(d_res[r]) + offset, bytes,
                 r);
      digest(got.data(), bytes);
      for (size_t i = 0; i < count; ++i) {
        mismatches += got[i] != expected[i] ? 1 : 0;
      }
    }
  }
  char shape[96];
  std::snprintf(shape, sizeof(shape),
                "rows=%d hidden=%d offset=%zu residual=%d", rows, hidden,
                offset, residual ? 1 : 0);
  report(mismatches == 0, "all_reduce_rms_norm fp16", shape, mismatches);
  g.release(d_hidden);
  g.release(d_res);
  g.release(d_weight);
}

// Whether the library may form a group with direct peer access from the first
// `world` cards (the environment rule is the runtime's).
bool direct_peer_access_possible(int world) {
  const char* off = std::getenv("ONECAT_DISABLE_NVLINK");
  if (off != nullptr && off[0] != '\0' && off[0] != '0') {
    return false;
  }
  for (int i = 0; i < world; ++i) {
    for (int j = 0; j < world; ++j) {
      int can_access = 0;
      if (i != j &&
          cudaDeviceCanAccessPeer(&can_access, i, j) == cudaSuccess &&
          can_access != 0) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

int main() {
  int32_t cards = 0;
  REQUIRE(onecat_device_count(&cards));
  if (cards < 2) {
    std::printf("[SKIP] needs at least two cards\n");
    return 77;
  }
  Group g;
  g.world = std::min<int32_t>(cards, 4);
  if (direct_peer_access_possible(g.world)) {
    std::fprintf(stderr,
                 "[FAIL] the cards have direct peer access: run with "
                 "ONECAT_DISABLE_NVLINK=1\n");
    return 1;
  }
  g.sessions.resize(g.world);
  g.comms.resize(g.world);
  g.streams.resize(g.world);
  for (int r = 0; r < g.world; ++r) {
    REQUIRE(onecat_session_create(r, &g.sessions[r]));
    g.streams[r] = onecat_session_comm_stream(g.sessions[r]);
  }
  REQUIRE(
      onecat_comm_create_local_p2p(g.sessions.data(), g.world, g.comms.data()));

  // 5 and 8 * n + 5: a vector tail; 98304: 16 decode rows of 6144.
  for (size_t count : {size_t{5}, size_t{4096}, size_t{20485}, size_t{98304}}) {
    for (size_t offset : {size_t{0}, size_t{1}}) {
      for (bool in_place : {false, true}) {
        check_all_reduce<uint16_t>(g, count, offset, in_place);
        check_all_reduce<uint32_t>(g, count, offset, in_place);
      }
    }
  }
  for (int rows : {1, 5, 16}) {
    for (int hidden : {2048, 5120, 4093}) {
      for (size_t offset : {size_t{0}, size_t{1}}) {
        for (bool residual : {false, true}) {
          check_fused(g, rows, hidden, offset, residual);
        }
      }
    }
  }

  std::printf("world=%d cases=%d failed=%d digest=%016llx\n", g.world, g_cases,
              g_failures, static_cast<unsigned long long>(g_digest));
  return g_failures == 0 ? 0 : 1;
}
