// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_gemm_fp16_stack against FP64:
//   - every value is right, for the weights Flash-Next and Qwen4 stack, alone
//     and together, and for some with odd ends, for 17 to 256 rows;
//   - every shape the blocks can have gives them;
//   - nothing is written outside the outputs, and nothing is read past the end
//     of the input or a weight (they end where their mapping ends);
//   - a NaN stays in its row;
//   - calls it does not take are refused.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using half = __half;

int g_failures = 0;

#define CHECK(cond, ...)                                            \
  do {                                                              \
    if (!(cond)) {                                                  \
      if (g_failures < 20) {                                        \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                          \
        std::fprintf(stderr, "\n");                                 \
      }                                                             \
      ++g_failures;                                                 \
    }                                                               \
  } while (0)

constexpr size_t kGuard = 64;  // elements before and after the output
constexpr unsigned char kFill = 0x5a;
constexpr uint16_t kFill16 = 0x5a5a;
constexpr int kMost = 256;  // rows

struct Case {
  std::vector<int> widths;  // of the outputs
  int k;
  bool all_shapes = false;
};

// The exact sums over K and the sums of the magnitudes.
__global__ void exact_sums(const half* a, const half* w, double2* out, int m,
                           int n, int k) {
  const size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= static_cast<size_t>(m) * n) return;
  const half* x = a + id / n * k;
  const half* y = w + id % n * k;
  double sum = 0.0;
  double size = 0.0;
  for (int i = 0; i < k; ++i) {
    const double v = static_cast<double>(__half2float(x[i])) *
                     static_cast<double>(__half2float(y[i]));
    sum += v;
    size += fabs(v);
  }
  out[id] = make_double2(sum, size);
}

class Gpu {
 public:
  explicit Gpu(cudaStream_t s) : stream_(s) {}
  ~Gpu() {
    for (void* p : held_) cudaFree(p);
  }
  // Memory whose last byte is the last one of its mapping: a read past the end
  // is a fault. The allocation behind it is given back.
  char* at_the_end(size_t bytes) {
    constexpr size_t kPage = size_t(2) << 20;
    const size_t whole = (bytes + kPage - 1) / kPage * kPage;
    void* p = nullptr;
    void* behind = nullptr;
    CHECK(cudaMalloc(&p, whole) == cudaSuccess, "cudaMalloc %zu", whole);
    if (cudaMalloc(&behind, kPage) == cudaSuccess) cudaFree(behind);
    held_.push_back(p);
    return static_cast<char*>(p) + (whole - bytes);
  }
  char* get(size_t bytes) {
    void* p = nullptr;
    CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "cudaMalloc %zu", bytes);
    held_.push_back(p);
    return static_cast<char*>(p);
  }
  void put(void* dst, const void* src, size_t bytes) {
    cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(nullptr);
  }
  template <typename T>
  std::vector<T> back(const void* src, size_t n) {
    std::vector<T> v(n);
    cudaStreamSynchronize(stream_);
    cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
  }

 private:
  cudaStream_t stream_;
  std::vector<void*> held_;
};

struct Weight {
  int n;  // outputs
  char* at;
  char* out;
  std::vector<double2> exact;  // [kMost, n]
};

// What an FP16 rounding of `v` may add to the error of its sum.
double slack(double2 v) {
  return v.y * 4e-7 + std::fabs(v.x) * 4.9e-4 + 3e-8;  // half an FP16 step
}

std::string name_of(const Case& c, int m) {
  std::string s;
  for (size_t i = 0; i < c.widths.size(); ++i) {
    s += (s.empty() ? "" : "+") + std::to_string(c.widths[i]);
  }
  return s + " x " + std::to_string(c.k) + ", " + std::to_string(m) + " rows";
}

void run(const Case& c, OnecatStream st, std::mt19937_64& rng) {
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  Gpu gpu(cs);
  const int k = c.k;
  std::normal_distribution<float> normal;
  std::vector<half> a(static_cast<size_t>(kMost) * k);
  for (auto& v : a) v = __float2half_rn(normal(rng));
  char* const a_end = gpu.at_the_end(a.size() * 2) + a.size() * 2;
  gpu.put(a_end - a.size() * 2, a.data(), a.size() * 2);

  const float unit = 1.0f / std::sqrt(static_cast<float>(k));
  std::vector<Weight> weights;
  for (size_t i = 0; i < c.widths.size(); ++i) {
    const int n = c.widths[i];
    std::vector<half> w(static_cast<size_t>(n) * k);
    for (auto& v : w) v = __float2half_rn(normal(rng) * unit);
    const size_t cells = static_cast<size_t>(kMost) * n;
    Weight x{n,
             gpu.at_the_end(w.size() * 2),
             gpu.get((static_cast<size_t>(kMost) * n + 2 * kGuard) * 2),
             {}};
    gpu.put(x.at, w.data(), w.size() * 2);
    auto* const d_exact =
        reinterpret_cast<double2*>(gpu.get(cells * sizeof(double2)));
    exact_sums<<<static_cast<int>((cells + 255) / 256), 256, 0, cs>>>(
        reinterpret_cast<const half*>(a_end - a.size() * 2),
        reinterpret_cast<const half*>(x.at), d_exact, kMost, n, k);
    CHECK(cudaGetLastError() == cudaSuccess, "reference kernel");
    x.exact = gpu.back<double2>(d_exact, cells);
    weights.push_back(std::move(x));
  }

  int passes = 0;
  auto check = [&](int m, int shape) {
    std::string name = name_of(c, m);
    if (shape >= 0) name += ", shape " + std::to_string(shape);
    const size_t a_bytes = static_cast<size_t>(m) * k * 2;
    gpu.put(a_end - a_bytes, a.data(), a_bytes);
    OnecatGemmFp16StackDesc d{};
    d.a = a_end - a_bytes;
    for (size_t i = 0; i < weights.size(); ++i) {
      const Weight& w = weights[i];
      d.weights[i] = w.at;
      d.weight_rows[i] = w.n;
      d.outputs[i] = w.out + kGuard * 2;
      cudaMemsetAsync(w.out, kFill,
                      (static_cast<size_t>(kMost) * w.n + 2 * kGuard) * 2, cs);
    }
    d.num_weights = static_cast<int32_t>(weights.size());
    d.m = m;
    d.k = k;
    d.shape = shape;
    CHECK(onecat_gemm_fp16_stack(&d, st) == ONECAT_OK, "%s: %s", name.c_str(),
          onecat_last_error());
    CHECK(cudaStreamSynchronize(cs) == cudaSuccess, "%s: the kernel failed",
          name.c_str());
    ++passes;
    for (const Weight& w : weights) {
      const auto got = gpu.back<uint16_t>(
          w.out, static_cast<size_t>(kMost) * w.n + 2 * kGuard);
      const auto clean = [](uint16_t v) { return v == kFill16; };
      const size_t cells = static_cast<size_t>(m) * w.n;
      CHECK(std::all_of(got.begin(), got.begin() + kGuard, clean) &&
                std::all_of(got.begin() + kGuard + cells, got.end(), clean),
            "%s: written outside the output of width %d", name.c_str(), w.n);
      size_t wrong = 0;
      double worst = 0.0;
      for (size_t i = 0; i < cells; ++i) {
        half h;
        std::memcpy(&h, &got[kGuard + i], 2);
        const double e =
            std::fabs(__half2float(h) - w.exact[i].x) / slack(w.exact[i]);
        wrong += !(e <= 1.0);
        worst = std::max(worst, e);
      }
      CHECK(wrong == 0,
            "%s: %zu of %zu values of width %d are wrong, the worst by %.1f "
            "times what is allowed",
            name.c_str(), wrong, cells, w.n, worst);
    }
  };
  for (int m : {17,  18,  23,  24,  25,  31,  32,  33,  34,  40,  47, 48,  49,
                56,  57,  64,  65,  72,  79,  80,  81,  95,  96,  97, 111, 112,
                127, 128, 129, 144, 160, 176, 192, 193, 224, 255, 256}) {
    check(m, -1);
  }
  if (c.all_shapes) {
    for (int m : {17, 33, 64, 120}) {
      for (int tiles = 1; tiles <= 5; ++tiles) {
        for (int pairs : {1, 3, 4, 8}) {
          for (int parts : {1, 2, 3, 5, 8}) {
            check(m, tiles * 10000 + pairs * 100 + parts);
          }
        }
      }
    }
  }
  std::printf("%s and more: %d passes\n", name_of(c, 33).c_str(), passes);
}

// A NaN in one row reaches all outputs of that row and no other row's.
void nan_stays_in_its_row(OnecatStream st) {
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  Gpu gpu(cs);
  constexpr int kN = 2048, kK = 2048;
  std::vector<half> w(static_cast<size_t>(kN) * kK, __float2half_rn(0.02f));
  char* const d_w = gpu.get(w.size() * 2);
  gpu.put(d_w, w.data(), w.size() * 2);
  for (int m : {48, 96, 192}) {
    const int row = m - 5;
    std::vector<half> a(static_cast<size_t>(m) * kK, __float2half_rn(0.5f));
    a[static_cast<size_t>(row) * kK + 777] = __float2half_rn(std::nanf(""));
    char* const d_a = gpu.get(a.size() * 2);
    gpu.put(d_a, a.data(), a.size() * 2);
    char* const d_out = gpu.get(static_cast<size_t>(m) * kN * 2);
    OnecatGemmFp16StackDesc d{};
    d.a = d_a;
    d.weights[0] = d_w;
    d.outputs[0] = d_out;
    d.weight_rows[0] = kN;
    d.num_weights = 1;
    d.m = m;
    d.k = kK;
    d.shape = -1;
    CHECK(onecat_gemm_fp16_stack(&d, st) == ONECAT_OK, "%s",
          onecat_last_error());
    const auto got = gpu.back<half>(d_out, static_cast<size_t>(m) * kN);
    size_t wrong = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      wrong += std::isnan(__half2float(got[i])) != (int(i / kN) == row);
    }
    CHECK(wrong == 0, "%d rows: %zu values are NaN in the wrong place", m,
          wrong);
  }
}

// What the caller falls back on: refused, with nothing written.
void refuses(OnecatStream st) {
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  Gpu gpu(cs);
  constexpr int kN = 64, kK = 128;
  char* const in = gpu.get(static_cast<size_t>(kMost) * kK * 2);
  char* const out = gpu.get(static_cast<size_t>(kMost) * kN * 2);
  const auto with = [&](auto change) {
    OnecatGemmFp16StackDesc d{};
    d.a = in;
    d.weights[0] = in;
    d.outputs[0] = out;
    d.weight_rows[0] = kN;
    d.num_weights = 1;
    d.m = 32;
    d.k = kK;
    d.shape = -1;
    change(d);
    return onecat_gemm_fp16_stack(&d, st);
  };
  CHECK(with([](auto& d) { d.m = 16; }) == ONECAT_ERR_UNSUPPORTED, "16 rows");
  CHECK(with([](auto& d) { d.m = 257; }) == ONECAT_ERR_UNSUPPORTED, "257 rows");
  CHECK(with([](auto& d) { d.k = 96; }) == ONECAT_ERR_UNSUPPORTED,
        "half a window of columns");
  CHECK(with([](auto& d) { d.num_weights = 6; }) == ONECAT_ERR_UNSUPPORTED,
        "six weights");
  CHECK(with([](auto& d) { d.num_weights = 0; }) == ONECAT_ERR_UNSUPPORTED,
        "no weight");
  CHECK(with([](auto& d) { d.weights[0] = nullptr; }) == ONECAT_ERR_INVALID_ARG,
        "a null weight");
  CHECK(with([](auto& d) { d.a = static_cast<const char*>(d.a) + 2; }) ==
            ONECAT_ERR_INVALID_ARG,
        "an input off 16 bytes");
  CHECK(with([](auto&) {}) == ONECAT_OK, "%s", onecat_last_error());
  CHECK(cudaStreamSynchronize(cs) == cudaSuccess, "the kernel failed");
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "no session: %s\n", onecat_last_error());
    return 1;
  }
  const OnecatStream st = onecat_session_compute_stream(sess);
  std::mt19937_64 rng(20261227);
  const Case cases[] = {
      // Flash-Next: recurrent layers, sparse attention, output projection
      {{2560, 1536, 24}, 2560, true},
      {{1536, 1536, 256, 256, 640}, 2560},
      {{2560}, 1536},
      {{320}, 10240},
      // Qwen4: the same
      {{2048, 1024, 16}, 2048},
      {{1024, 1024, 256, 256, 640}, 2048},
      {{2048}, 1024},
      {{256}, 8192},
      // odd ends
      {{1000}, 1088, true},
      {{200, 8, 72}, 704},
      {{2056}, 2112},
  };
  for (const Case& c : cases) run(c, st, rng);
  nan_stays_in_its_row(st);
  refuses(st);
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "%d checks failed\n", g_failures);
    return 1;
  }
  std::printf("all values are right\n");
  return 0;
}
