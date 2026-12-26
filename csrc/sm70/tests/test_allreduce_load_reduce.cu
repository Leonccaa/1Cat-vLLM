// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// p2p_load_reduce_{fp16,fp32}_v4 for 2, 3, 4 and 8 ranks on one card: the
// staging slot of the own rank is poisoned, so a result is only right if the
// own share comes from the argument, and every sum is checked bit for bit
// against the CPU sum in the helper's order. Covers the world sizes a group on
// the test machine cannot form. Needs one card; without one it skips (exit code
// 77).

#include "comm/nvlink_comm_common.cuh"

#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kVectors = 1024;
constexpr int kRanks = 8;
constexpr uint32_t kPoisonF32 =
    0x7F7FFFFFu;  // FLT_MAX; as FP16 lanes: 0xFFFF (NaN), 0x7F7F (NaN)

struct StagePtrs {
  void* rank[kRanks];
};

template <int WORLD_SIZE>
__global__ void load_reduce_fp16(StagePtrs stage, const uint4* own, float* out,
                                 int self, int world_size) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  float a[8];
  onecat::comm::p2p_load_reduce_fp16_v4<WORLD_SIZE>(
      stage.rank, i, self, world_size, own[i], a[0], a[1], a[2], a[3], a[4],
      a[5], a[6], a[7]);
  for (int lane = 0; lane < 8; ++lane) {
    out[i * 8 + lane] = a[lane];
  }
}

template <int WORLD_SIZE>
__global__ void load_reduce_fp32(StagePtrs stage, const uint4* own, float* out,
                                 int self, int world_size) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  float a[4];
  onecat::comm::p2p_load_reduce_fp32_v4<WORLD_SIZE>(
      stage.rank, i, self, world_size, own[i], a[0], a[1], a[2], a[3]);
  for (int lane = 0; lane < 4; ++lane) {
    out[i * 4 + lane] = a[lane];
  }
}

#define REQUIRE(expr)                                                          \
  do {                                                                         \
    const cudaError_t err_ = (expr);                                           \
    if (err_ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d %s: %s\n", __FILE__, __LINE__, #expr, \
                   cudaGetErrorString(err_));                                  \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// Deterministic values with a wide spread of exponents, so that another
// summation order shows up.
float sample(uint32_t rank, uint32_t i, int exp_spread) {
  uint32_t x = (i * 2654435761u) ^ ((rank + 1u) * 40503u);
  x ^= x >> 13;
  x *= 1274126177u;
  x ^= x >> 16;
  const float m = 1.0f + static_cast<float>(x & 0x3FFu) / 1024.0f;
  const int e =
      static_cast<int>((x >> 23) % static_cast<uint32_t>(exp_spread)) -
      exp_spread / 2;
  return std::ldexp((x & 0x400000u) != 0 ? -m : m, e);
}

uint16_t exact_half(float f) {  // for values with at most 10 mantissa bits and
                                // a normal exponent
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  return static_cast<uint16_t>(((bits >> 16) & 0x8000u) |
                               ((((bits >> 23) & 0xFFu) - 112u) << 10) |
                               ((bits >> 13) & 0x3FFu));
}

// Order of the helpers: rank order for 2 ranks and for the generic branch; 4
// and 8 ranks sum in pairs, rotated so that rank `self` comes first.
float expected_sum(const std::vector<float>& v, int self, bool generic) {
  const int w = static_cast<int>(v.size());
  auto at = [&](int k) { return v[static_cast<size_t>((self + k) % w)]; };
  if (!generic && w == 2) {
    return at(0) + at(1);
  }
  if (!generic && w == 4) {
    return (at(0) + at(2)) + (at(1) + at(3));
  }
  if (!generic && w == 8) {
    return ((at(0) + at(4)) + (at(2) + at(6))) +
           ((at(1) + at(5)) + (at(3) + at(7)));
  }
  float acc = 0.0f;
  for (float x : v) {
    acc += x;
  }
  return acc;
}

template <int WORLD_SIZE>
int check(int world, bool half) {
  const int lanes = half ? 8 : 4;
  std::vector<std::vector<float>> value(
      static_cast<size_t>(world),
      std::vector<float>(static_cast<size_t>(kVectors * lanes)));
  std::vector<uint4*> device(static_cast<size_t>(world));
  std::vector<uint4> host(kVectors);
  uint4* poison = nullptr;
  float* d_out = nullptr;
  for (int r = 0; r < world; ++r) {
    for (int i = 0; i < kVectors * lanes; ++i) {
      value[r][i] = sample(static_cast<uint32_t>(r), static_cast<uint32_t>(i),
                           half ? 16 : 30);
    }
    auto* words = reinterpret_cast<uint32_t*>(host.data());
    auto* halves = reinterpret_cast<uint16_t*>(host.data());
    for (int i = 0; i < kVectors * lanes; ++i) {
      if (half) {
        halves[i] = exact_half(value[r][i]);
      } else {
        words[i] = std::bit_cast<uint32_t>(value[r][i]);
      }
    }
    REQUIRE(cudaMalloc(&device[r], kVectors * sizeof(uint4)));
    REQUIRE(cudaMemcpy(device[r], host.data(), kVectors * sizeof(uint4),
                       cudaMemcpyHostToDevice));
  }
  for (uint4& v : host) {
    v = make_uint4(kPoisonF32, kPoisonF32, kPoisonF32, kPoisonF32);
  }
  REQUIRE(cudaMalloc(&poison, kVectors * sizeof(uint4)));
  REQUIRE(cudaMemcpy(poison, host.data(), kVectors * sizeof(uint4),
                     cudaMemcpyHostToDevice));
  REQUIRE(cudaMalloc(&d_out,
                     static_cast<size_t>(kVectors * lanes) * sizeof(float)));

  size_t mismatches = 0;
  std::vector<float> out(static_cast<size_t>(kVectors * lanes));
  std::vector<float> shares(static_cast<size_t>(world));
  for (int self = 0; self < world; ++self) {
    StagePtrs stage{};
    for (int r = 0; r < world; ++r) {
      stage.rank[r] = r == self ? poison : device[r];
    }
    if (half) {
      load_reduce_fp16<WORLD_SIZE>
          <<<kVectors / 256, 256>>>(stage, device[self], d_out, self, world);
    } else {
      load_reduce_fp32<WORLD_SIZE>
          <<<kVectors / 256, 256>>>(stage, device[self], d_out, self, world);
    }
    REQUIRE(cudaGetLastError());
    REQUIRE(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
    for (int i = 0; i < kVectors * lanes; ++i) {
      for (int r = 0; r < world; ++r) {
        shares[r] = value[r][i];
      }
      const float want = expected_sum(shares, self, WORLD_SIZE == 0);
      mismatches +=
          std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(want) ? 1
                                                                           : 0;
    }
  }
  for (int r = 0; r < world; ++r) {
    REQUIRE(cudaFree(device[r]));
  }
  REQUIRE(cudaFree(poison));
  REQUIRE(cudaFree(d_out));
  std::printf("%s load_reduce %s world=%d%s: %zu mismatches\n",
              mismatches == 0 ? "[PASS]" : "[FAIL]", half ? "fp16" : "fp32",
              world, WORLD_SIZE == 0 ? " (generic)" : "", mismatches);
  return mismatches == 0 ? 0 : 1;
}

}  // namespace

int main() {
  int cards = 0;
  if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
    std::printf("[SKIP] needs a card\n");
    return 77;
  }
  int failed = 0;
  for (bool half : {true, false}) {
    failed += check<2>(2, half);
    failed += check<0>(3, half);
    failed += check<4>(4, half);
    failed += check<8>(8, half);
  }
  std::printf("cases=8 failed=%d\n", failed);
  return failed == 0 ? 0 : 1;
}
