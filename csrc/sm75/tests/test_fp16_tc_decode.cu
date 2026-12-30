// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_gemm_fp16 on the tensor cores of fp16_tc_sm75.cu, against an FP64 host product. Cases
// cover every kernel of that file and both sides of its dispatch, the guard words behind the
// output, and that the bits of a row depend on the row count only where they did before: between
// 4 and 5 rows from N = 256 with K % 64 == 0, and between 8 and 9 rows. Equal rows of one call have
// equal bits.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"

namespace {

int g_failures = 0;
int g_cases = 0;

void require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL setup: %s\n", what);
    std::exit(1);
  }
}

constexpr size_t kGuard = 64;  // output elements behind the result that must stay untouched
constexpr uint8_t kPattern = 0xA5;

struct Buffer {
  void* dev = nullptr;
  explicit Buffer(size_t bytes) { require(cudaMalloc(&dev, bytes) == cudaSuccess, "cudaMalloc"); }
  ~Buffer() { (void)cudaFree(dev); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

struct Case {
  int n;
  int k;
  bool out_fp32;
  float alpha;
};

std::vector<half> random_half(size_t count, uint32_t seed, float scale) {
  std::vector<half> v(count);
  uint32_t s = seed;
  for (size_t i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    v[i] = __float2half_rn((static_cast<float>(s >> 8) / 8388608.0f - 1.0f) * scale);
  }
  return v;
}

// Operands of one shape on the device, and the FP64 products of the first `rows` rows.
struct Shape {
  static constexpr int kRows = 16;
  std::vector<half> x, w;
  std::vector<double> ref, mag;
  Buffer dx, dw;
  // equal_rows: every row of x is a copy of the first one.
  Shape(int n, int k, bool equal_rows = false)
      : x(random_half(static_cast<size_t>(kRows) * k + 8, 4242u + k, 0.5f)),
        w(random_half(static_cast<size_t>(n) * k, 9157u + n, 0.05f)),
        ref(static_cast<size_t>(kRows) * n),
        mag(static_cast<size_t>(kRows) * n),
        dx(x.size() * sizeof(half)),
        dw(w.size() * sizeof(half)) {
    if (equal_rows) {
      for (int r = 1; r < kRows; ++r) std::copy_n(x.begin(), k, x.begin() + static_cast<size_t>(r) * k);
    }
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < n; ++c) {
        double sum = 0.0, abs_sum = 0.0;
        for (int i = 0; i < k; ++i) {
          const double p = static_cast<double>(__half2float(x[static_cast<size_t>(r) * k + i])) *
                           __half2float(w[static_cast<size_t>(c) * k + i]);
          sum += p;
          abs_sum += std::fabs(p);
        }
        ref[static_cast<size_t>(r) * n + c] = sum;
        mag[static_cast<size_t>(r) * n + c] = abs_sum;
      }
    }
    require(cudaMemcpy(dx.dev, x.data(), x.size() * sizeof(half), cudaMemcpyHostToDevice) ==
                cudaSuccess,
            "copy x");
    require(cudaMemcpy(dw.dev, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice) ==
                cudaSuccess,
            "copy w");
  }
};

// Runs M = m and returns the raw output bytes (without the guard); checks values and guard.
std::vector<uint8_t> run(OnecatSession sess, OnecatStream stream, const Shape& s, const Case& c,
                         int m) {
  const size_t width = c.out_fp32 ? sizeof(float) : sizeof(half);
  const size_t count = static_cast<size_t>(m) * c.n;
  const size_t bytes = (count + kGuard) * width;
  Buffer out(bytes);
  require(cudaMemset(out.dev, kPattern, bytes) == cudaSuccess && cudaDeviceSynchronize() ==
              cudaSuccess,
          "memset");
  OnecatGemmFp16Desc d{};
  d.a = s.dx.dev;
  d.b = s.dw.dev;
  d.c = out.dev;
  d.m = m;
  d.n = c.n;
  d.k = c.k;
  d.alpha = c.alpha;
  d.beta = 0.0f;
  d.out_fp32 = c.out_fp32;
  d.accumulate_fp32 = true;
  const OnecatStatus status = onecat_gemm_fp16(sess, &d, stream);
  if (status != ONECAT_OK) {
    std::fprintf(stderr, "m=%d n=%d k=%d: %s\n", m, c.n, c.k, onecat_last_error());
    std::exit(1);
  }
  require(onecat_session_sync(sess) == ONECAT_OK && cudaDeviceSynchronize() == cudaSuccess,
          "sync");
  std::vector<uint8_t> host(bytes);
  require(cudaMemcpy(host.data(), out.dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy out");

  ++g_cases;
  int bad = 0;
  double worst = 0.0;
  for (size_t i = 0; i < count; ++i) {
    double got;
    double rounding;
    const double want = c.alpha * s.ref[i];
    if (c.out_fp32) {
      float v;
      std::memcpy(&v, &host[i * width], width);
      got = v;
      rounding = std::fabs(want) * 6e-8;
    } else {
      half v;
      std::memcpy(&v, &host[i * width], width);
      got = __half2float(v);
      rounding = std::fabs(want) * 4.9e-4 + 3e-8;
    }
    // FP32 accumulation of k products, plus the rounding of the output format.
    const double tol = rounding + std::fabs(c.alpha) * s.mag[i] * 4e-6;
    const double err = std::fabs(got - want);
    if (!(err <= tol)) {
      ++bad;
      worst = std::fmax(worst, err - tol);
    }
  }
  int guard_bad = 0;
  for (size_t i = count * width; i < bytes; ++i) guard_bad += host[i] != kPattern;
  if (bad != 0 || guard_bad != 0) {
    ++g_failures;
    std::fprintf(stderr, "FAIL m=%d n=%d k=%d fp32=%d: %d wrong values (excess %g), %d guard\n", m,
                 c.n, c.k, c.out_fp32 ? 1 : 0, bad, worst, guard_bad);
  }
  host.resize(count * width);
  return host;
}

// Every row count of `first`..`last`: every value right, and every row the bits it has at `last`.
void same_bits(OnecatSession sess, OnecatStream stream, const Shape& s, const Case& c, int first,
               int last) {
  const std::vector<uint8_t> full = run(sess, stream, s, c, last);
  for (int m = first; m < last; ++m) {
    const std::vector<uint8_t> part = run(sess, stream, s, c, m);
    if (std::memcmp(part.data(), full.data(), part.size()) != 0) {
      ++g_failures;
      std::fprintf(stderr, "FAIL m=%d n=%d k=%d fp32=%d: rows differ from those of M=%d\n", m, c.n,
                   c.k, c.out_fp32 ? 1 : 0, last);
    }
  }
}

// The row ranges of a shape that must agree bit for bit: 1..8, split at 5 unless the tensor cores
// take every row count (or the shape is below the N at which the other kernels change), and 9..16.
void rows_case(OnecatSession sess, OnecatStream stream, const Case& c, bool one_range) {
  const Shape s(c.n, c.k);
  if (one_range) {
    same_bits(sess, stream, s, c, 1, 8);
  } else {
    same_bits(sess, stream, s, c, 1, 4);
    same_bits(sess, stream, s, c, 5, 8);
  }
  same_bits(sess, stream, s, c, 9, Shape::kRows);
}

// A token has the same bits in whatever row of a call it stands (a verify step puts at row j what a
// decode step of one row has at row 0).
void equal_rows_case(OnecatSession sess, OnecatStream stream, const Case& c) {
  const Shape s(c.n, c.k, true);
  constexpr int m = 8;
  const std::vector<uint8_t> out = run(sess, stream, s, c, m);
  const size_t row = out.size() / m;
  for (int r = 1; r < m; ++r) {
    if (std::memcmp(out.data(), out.data() + static_cast<size_t>(r) * row, row) != 0) {
      ++g_failures;
      std::fprintf(stderr, "FAIL n=%d k=%d: row %d differs from row 0\n", c.n, c.k, r);
    }
  }
}

// A shape the tensor cores serve, with an operand that is not 16-byte aligned: they must leave it
// to the other kernels, which either compute it or refuse it. A vector load from such an address
// would fault and leave the device unusable.
void unaligned_operands(OnecatSession sess, OnecatStream stream) {
  const Case c{512, 1024, false, 1.0f};
  const Shape s(c.n, c.k);
  constexpr int m = 4;
  const size_t count = static_cast<size_t>(m) * c.n;
  Buffer shifted_x((s.x.size() + 1) * sizeof(half));
  Buffer shifted_w((s.w.size() + 1) * sizeof(half));
  require(cudaMemcpy(static_cast<half*>(shifted_x.dev) + 1, s.x.data(), s.x.size() * sizeof(half),
                     cudaMemcpyHostToDevice) == cudaSuccess,
          "copy shifted x");
  require(cudaMemcpy(static_cast<half*>(shifted_w.dev) + 1, s.w.data(), s.w.size() * sizeof(half),
                     cudaMemcpyHostToDevice) == cudaSuccess,
          "copy shifted w");
  Buffer out(count * sizeof(half));
  for (int variant = 0; variant < 2; ++variant) {
    OnecatGemmFp16Desc d{};
    d.a = variant == 0 ? static_cast<const half*>(shifted_x.dev) + 1 : s.dx.dev;
    d.b = variant == 1 ? static_cast<const half*>(shifted_w.dev) + 1 : s.dw.dev;
    d.c = out.dev;
    d.m = m;
    d.n = c.n;
    d.k = c.k;
    d.alpha = 1.0f;
    d.accumulate_fp32 = true;
    const OnecatStatus status = onecat_gemm_fp16(sess, &d, stream);
    ++g_cases;
    if (onecat_session_sync(sess) != ONECAT_OK || cudaDeviceSynchronize() != cudaSuccess) {
      ++g_failures;
      std::fprintf(stderr, "FAIL unaligned operand %d: device fault\n", variant);
      return;
    }
    if (status != ONECAT_OK) continue;  // refused by the kernels behind the tensor cores
    std::vector<half> host(count);
    require(cudaMemcpy(host.data(), out.dev, count * sizeof(half), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "copy out");
    int bad = 0;
    for (size_t i = 0; i < count; ++i) {
      const double want = s.ref[i];
      const double tol = std::fabs(want) * 4.9e-4 + s.mag[i] * 4e-6 + 3e-8;
      bad += !(std::fabs(__half2float(host[i]) - want) <= tol);
    }
    if (bad != 0) {
      ++g_failures;
      std::fprintf(stderr, "FAIL unaligned operand %d: %d wrong values\n", variant, bad);
    }
  }
}

// The descriptors the tensor cores do not take on a shape they serve otherwise: beta and a bias
// must reach a kernel that honours them.
void other_descriptors(OnecatSession sess, OnecatStream stream) {
  const Case c{512, 1024, false, 1.0f};
  const Shape s(c.n, c.k);
  constexpr int m = 4;
  const size_t count = static_cast<size_t>(m) * c.n;
  Buffer out(count * sizeof(half));
  Buffer bias(static_cast<size_t>(c.n) * sizeof(half));
  const std::vector<half> one(count, __float2half_rn(1.0f));
  require(cudaMemcpy(bias.dev, one.data(), static_cast<size_t>(c.n) * sizeof(half),
                     cudaMemcpyHostToDevice) == cudaSuccess,
          "copy bias");
  for (int variant = 0; variant < 2; ++variant) {
    require(cudaMemcpy(out.dev, one.data(), count * sizeof(half), cudaMemcpyHostToDevice) ==
                cudaSuccess,
            "prefill");
    OnecatGemmFp16Desc d{};
    d.a = s.dx.dev;
    d.b = s.dw.dev;
    d.c = out.dev;
    d.bias = variant == 1 ? bias.dev : nullptr;
    d.m = m;
    d.n = c.n;
    d.k = c.k;
    d.alpha = 1.0f;
    d.beta = variant == 0 ? 0.5f : 0.0f;
    d.accumulate_fp32 = true;
    if (onecat_gemm_fp16(sess, &d, stream) != ONECAT_OK) {
      std::fprintf(stderr, "variant %d: %s\n", variant, onecat_last_error());
      std::exit(1);
    }
    require(onecat_session_sync(sess) == ONECAT_OK && cudaDeviceSynchronize() == cudaSuccess,
            "sync");
    std::vector<half> host(count);
    require(cudaMemcpy(host.data(), out.dev, count * sizeof(half), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "copy out");
    const double added = variant == 0 ? 0.5 : 1.0;
    int bad = 0;
    for (size_t i = 0; i < count; ++i) {
      const double want = s.ref[i] + added;
      const double tol = std::fabs(want) * 4.9e-4 + s.mag[i] * 4e-6 + 3e-8;
      bad += !(std::fabs(__half2float(host[i]) - want) <= tol);
    }
    ++g_cases;
    if (bad != 0) {
      ++g_failures;
      std::fprintf(stderr, "FAIL %s: %d wrong values\n",
                   variant == 0 ? "beta" : "bias", bad);
    }
  }
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  require(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  OnecatStream stream = nullptr;
  require(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");

  // Every kernel of the file and both sides of its bounds. 72 SMs; on other SM counts some cases
  // take another kernel and are checked the same way. `one_range`: the bits of a row are the same
  // from one to eight rows.
  const struct {
    Case c;
    bool one_range;
  } cases[] = {
      // unsplit: 4, 8 and 16 warps
      {{288, 512, false, 0.5f}, true},
      {{288, 512, true, 1.0f}, true},
      {{296, 576, false, 1.0f}, true},  // last tile not filled
      {{288, 1024, true, 1.0f}, true},
      {{512, 512, false, 1.0f}, true},
      {{520, 1088, false, 1.0f}, true},
      {{1024, 1280, true, 2.0f}, true},
      {{1024, 2048, false, 1.0f}, true},
      // from five rows only
      {{288, 4096, true, 1.0f}, false},  // GLM's indexer router
      {{1024, 576, true, 1.0f}, false},
      {{1024, 960, false, 1.0f}, false},
      {{4096, 1024, true, 1.0f}, false},
      {{8192, 1536, false, 1.0f}, false},
      // band: 145 to 288 tiles, K 1536..4096; GLM's wq_b is 4096 x 1536
      {{4096, 1536, false, 1.0f}, false},
      {{4096, 1600, false, 1.0f}, false},
      {{4096, 2048, false, 0.25f}, false},
      {{2336, 1792, false, 1.0f}, false},
      {{3456, 1600, false, 1.0f}, false},
      {{3072, 3840, false, 1.0f}, false},
      {{4608, 3840, false, 1.0f}, false},
      // left to the other kernels
      {{32, 4096, true, 1.0f}, true},  // GLM's indexer weights
      {{128, 4096, false, 1.0f}, true},  // GLM's indexer k and gate
      {{128, 4096, true, 1.0f}, true},
      {{200, 4096, false, 1.0f}, true},
      {{128, 512, false, 1.0f}, true},
      {{200, 512, false, 1.0f}, true},
      {{64, 1536, false, 1.0f}, true},
      {{128, 1024, false, 1.0f}, true},
      {{248, 4096, false, 1.0f}, true},
      {{288, 4160, false, 1.0f}, false},
      {{512, 448, false, 1.0f}, false},
      {{8224, 1024, false, 1.0f}, false},
      {{512, 1032, false, 1.0f}, true},  // K no multiple of 64: main's GEMV at every row count
  };
  for (const auto& t : cases) rows_case(sess, stream, t.c, t.one_range);

  equal_rows_case(sess, stream, {288, 512, false, 1.0f});    // unsplit, few tiles
  equal_rows_case(sess, stream, {1024, 2048, false, 1.0f});  // unsplit, more tiles
  equal_rows_case(sess, stream, {4096, 1536, false, 1.0f});  // band
  unaligned_operands(sess, stream);
  other_descriptors(sess, stream);

  std::printf("test_fp16_tc_decode: %d calls, %d failures\n", g_cases, g_failures);
  onecat_session_destroy(sess);
  return g_failures == 0 ? 0 : 1;
}
