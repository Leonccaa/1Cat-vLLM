// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The gate of a hyper-connection is silu(down(x) / hc_count). Long passes take
// a GEMM and onecat_silu_scale_fp16, passes of up to 8 rows (and the packed
// weights) one fused kernel. Both are held to the same FP64 reference, so a
// token's gate does not depend on how many rows its pass has.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int kHc = 4, kCols = 4 * 2048, kRank = 256, kRows = 24;

#define OK(x)                                                 \
  do {                                                        \
    if (cudaError_t e = (x); e != cudaSuccess) {              \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(e));                    \
      std::_Exit(2);                                          \
    }                                                         \
  } while (0)
#define ST(x)                                                 \
  do {                                                        \
    if ((x) != ONECAT_OK) {                                   \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   onecat_last_error());                      \
      std::_Exit(2);                                          \
    }                                                         \
  } while (0)

double silu(double x) { return x / (1.0 + std::exp(-x)); }

half* upload(const std::vector<half>& v) {
  void* p = nullptr;
  OK(cudaMalloc(&p, v.size() * sizeof(half)));
  OK(cudaMemcpy(p, v.data(), v.size() * sizeof(half), cudaMemcpyHostToDevice));
  // The copy may still be on its way when cudaMemcpy returns, and the kernels
  // run on another stream.
  OK(cudaDeviceSynchronize());
  return static_cast<half*>(p);
}

std::vector<half> download(const half* p, size_t n) {
  std::vector<half> v(n);
  OK(cudaMemcpy(v.data(), p, n * sizeof(half), cudaMemcpyDeviceToHost));
  return v;
}

double worst(const std::vector<half>& got, const std::vector<double>& want) {
  double w = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = std::fabs(__half2float(got[i]) - want[i]);
    w = std::isfinite(d) ? std::max(w, d) : INFINITY;
  }
  return w;
}

int check(const char* name, double error, double limit) {
  const bool ok = error <= limit;
  std::printf("%s %-34s worst error %.2e, limit %.0e\n", ok ? "ok  " : "FAIL",
              name, error, limit);
  return ok ? 0 : 1;
}

}  // namespace

int main() {
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < 1) {
    std::puts("SKIPPED: needs a GPU");
    return 0;
  }
  OnecatSession sess = nullptr;
  ST(onecat_session_create(0, &sess));
  const OnecatStream stream = onecat_session_compute_stream(sess);
  OK(cudaSetDevice(0));
  int failures = 0;

  // The scale alone, over the range a gate logit takes. The odd length also
  // reaches the elements behind the last whole vector.
  {
    constexpr int kN = 4099;
    std::vector<half> x(kN);
    std::vector<double> want(kN);
    for (int i = 0; i < kN; ++i) {
      x[i] = __float2half(-16.0f + 32.0f * i / (kN - 1));
      want[i] = silu(static_cast<double>(__half2float(x[i])) / kHc);
    }
    half* d = upload(x);
    ST(onecat_silu_scale_fp16(d, d, kN, 1.0f / kHc, stream));
    ST(onecat_stream_sync(stream));
    failures += check("silu_scale", worst(download(d, kN), want), 3e-3);
    OK(cudaFree(d));
  }

  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<half> x(size_t{kRows} * kCols), w(size_t{kRank} * kCols);
  for (half& v : x) v = __float2half(normal(rng));
  for (half& v : w) v = __float2half(0.03f * normal(rng));  // logits near +-8
  std::vector<double> want(size_t{kRows} * kRank);
  for (int r = 0; r < kRows; ++r) {
    for (int n = 0; n < kRank; ++n) {
      double s = 0.0;
      for (int k = 0; k < kCols; ++k) {
        s += static_cast<double>(__half2float(x[size_t(r) * kCols + k])) *
             static_cast<double>(__half2float(w[size_t(n) * kCols + k]));
      }
      want[size_t(r) * kRank + n] = silu(s / kHc);
    }
  }
  half* dx = upload(x);
  half* dw = upload(w);
  half* out = upload(std::vector<half>(size_t{kRows} * kRank));
  for (int m : {1, 4, 8, 9, 16, kRows}) {
    const std::vector<double> rows(want.begin(), want.begin() + size_t(m) * kRank);
    char name[64];
    ST(onecat_hc_down_silu_inj(dx, dw, nullptr, out, nullptr, m, stream));
    ST(onecat_stream_sync(stream));
    std::snprintf(name, sizeof(name), "fused kernel, %d rows", m);
    failures += check(name, worst(download(out, rows.size()), rows), 1e-2);

    OnecatGemmFp16Desc gemm = {};
    gemm.a = dx;
    gemm.b = dw;
    gemm.c = out;
    gemm.m = m;
    gemm.n = kRank;
    gemm.k = kCols;
    gemm.alpha = 1.0f;
    gemm.accumulate_fp32 = true;
    ST(onecat_gemm_fp16(sess, &gemm, stream));
    ST(onecat_silu_scale_fp16(out, out, int64_t{m} * kRank, 1.0f / kHc, stream));
    ST(onecat_stream_sync(stream));
    std::snprintf(name, sizeof(name), "GEMM and silu_scale, %d rows", m);
    failures += check(name, worst(download(out, rows.size()), rows), 1e-2);
  }
  std::printf("%d failures\n", failures);
  return failures == 0 ? 0 : 1;
}
