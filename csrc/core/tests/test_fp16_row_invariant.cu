// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_gemm_fp16 with OnecatGemmFp16Desc::row_invariant (SM70/SM75 real
// silicon): a row has the same bytes alone and as any row of a longer call, so
// that a decode step and the rows of a verify step agree.
//
//   T1  the FP16 projections of GLM-5.3-Flash (whole and under two-way tensor
//       parallelism) and N around the two route bounds, FP16 and FP32 output:
//       every row alone against the same row in calls of 2 to 8, 9, 16, 17 and
//       24 rows, at another position, and recorded into a graph; each single
//       row against an f64 reference
//   T2  one route: on the tensor cores, and on Volta everywhere, a call of 1 to
//       8 rows records one kernel with the same CTA shape
//   T3  what the field cannot serve fails: K off 64, an operand off 16 bytes,
//       beta, bias
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT(cond, ...)                                         \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define MUST(expr)                                                      \
  do {                                                                  \
    if (!(expr)) {                                                      \
      std::fprintf(stderr, "[FAIL] %s:%d: %s ('%s')\n", __FILE__,       \
                   __LINE__, #expr, onecat_last_error());               \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

// Rows one activation buffer holds: the longest call plus the offset of the
// position check.
constexpr int kRows = 27;
constexpr int kOffset = 3;
constexpr int kCalls[] = {2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24};

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  cudaStream_t cu = nullptr;
};

struct Shape {
  int n, k;
};

// GLM-5.3-Flash: indexer and KDA projections; then N at the bound of the Volta
// route (64) and of the Turing route (256), and the shortest K a call may have.
constexpr Shape kShapes[] = {
    {32, 4096},   {128, 4096}, {288, 4096}, {320, 4096}, {4096, 128},
    {8192, 128},  {4096, 1536}, {64, 1024}, {65, 1024},  {255, 512},
    {256, 512},   {33, 64},    {48, 960},
};

struct Buffers {
  Shape s;
  std::vector<__half> a, w;
  half* d_a = nullptr;
  half* d_w = nullptr;
  char* d_c = nullptr;
};

void fill(std::vector<__half>& v, float sigma, uint64_t seed) {
  uint64_t x = 0x9E3779B97F4A7C15ull ^ seed;
  for (auto& t : v) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    const float unit =
        static_cast<float>(static_cast<int32_t>(x >> 32)) / 2147483648.0f;
    t = __float2half_rn(sigma * unit);
  }
}

Buffers make_buffers(Shape s) {
  Buffers b;
  b.s = s;
  b.a.resize(static_cast<size_t>(kRows) * s.k);
  b.w.resize(static_cast<size_t>(s.n) * s.k);
  fill(b.a, 2.0f, 11u + s.n);
  fill(b.w, 0.05f, 23u + s.k);
  MUST(cudaMalloc(&b.d_a, b.a.size() * 2) == cudaSuccess);
  MUST(cudaMalloc(&b.d_w, b.w.size() * 2) == cudaSuccess);
  MUST(cudaMalloc(&b.d_c, static_cast<size_t>(kRows) * s.n * 4) == cudaSuccess);
  MUST(cudaMemcpy(b.d_a, b.a.data(), b.a.size() * 2, cudaMemcpyHostToDevice) ==
       cudaSuccess);
  MUST(cudaMemcpy(b.d_w, b.w.data(), b.w.size() * 2, cudaMemcpyHostToDevice) ==
       cudaSuccess);
  // The copies above run on the default stream, the kernels on a non-blocking
  // one: it may not start before they have landed.
  MUST(cudaDeviceSynchronize() == cudaSuccess);
  return b;
}

void free_buffers(Buffers& b) {
  cudaFree(b.d_a);
  cudaFree(b.d_w);
  cudaFree(b.d_c);
}

OnecatGemmFp16Desc make_desc(const Buffers& b, int first, int m, bool fp32) {
  OnecatGemmFp16Desc d{};
  d.a = b.d_a + static_cast<size_t>(first) * b.s.k;
  d.b = b.d_w;
  d.c = b.d_c;
  d.m = m;
  d.n = b.s.n;
  d.k = b.s.k;
  d.alpha = 1.0f;
  d.out_fp32 = fp32;
  d.accumulate_fp32 = true;
  d.row_invariant = true;
  return d;
}

// The output of rows [first, first + m), directly or out of a captured graph.
std::vector<char> run(const Ctx& c, const Buffers& b, int first, int m,
                      bool fp32, bool graph) {
  const size_t bytes = static_cast<size_t>(m) * b.s.n * (fp32 ? 4 : 2);
  const OnecatGemmFp16Desc d = make_desc(b, first, m, fp32);
  MUST(cudaMemsetAsync(b.d_c, 0xFF, bytes, c.cu) == cudaSuccess);
  if (graph) {
    MUST(cudaStreamSynchronize(c.cu) == cudaSuccess);
    MUST(cudaStreamBeginCapture(c.cu, cudaStreamCaptureModeRelaxed) ==
         cudaSuccess);
    const OnecatStatus st = onecat_gemm_fp16(c.sess, &d, c.stream);
    cudaGraph_t g = nullptr;
    MUST(cudaStreamEndCapture(c.cu, &g) == cudaSuccess);
    MUST(st == ONECAT_OK);
    cudaGraphExec_t exec = nullptr;
    MUST(cudaGraphInstantiate(&exec, g, 0) == cudaSuccess);
    MUST(cudaGraphLaunch(exec, c.cu) == cudaSuccess);
    MUST(cudaStreamSynchronize(c.cu) == cudaSuccess);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(g);
  } else {
    MUST(onecat_gemm_fp16(c.sess, &d, c.stream) == ONECAT_OK);
  }
  std::vector<char> out(bytes);
  MUST(cudaStreamSynchronize(c.cu) == cudaSuccess);
  MUST(cudaMemcpy(out.data(), b.d_c, bytes, cudaMemcpyDeviceToHost) ==
       cudaSuccess);
  return out;
}

double value(const char* p, bool fp32) {
  if (fp32) {
    float f;
    std::memcpy(&f, p, 4);
    return f;
  }
  __half h;
  std::memcpy(&h, p, 2);
  return __half2float(h);
}

// Single rows against the f64 sum: an FP32 accumulation, rounded once to FP16.
void check_reference(const Buffers& b, const std::vector<char>& single,
                     bool fp32) {
  const size_t elem = fp32 ? 4 : 2;
  double worst = 0.0;
  for (int r = 0; r < 2; ++r) {
    for (int col = 0; col < b.s.n; col += 1 + b.s.n / 64) {
      double ref = 0.0, magnitude = 0.0;
      for (int p = 0; p < b.s.k; ++p) {
        const double term =
            double(__half2float(b.a[static_cast<size_t>(r) * b.s.k + p])) *
            double(__half2float(b.w[static_cast<size_t>(col) * b.s.k + p]));
        ref += term;
        magnitude += std::fabs(term);
      }
      const double got = value(
          single.data() + (static_cast<size_t>(r) * b.s.n + col) * elem, fp32);
      // FP32 summation bound, plus half an FP16 ulp of the result.
      const double bound = 2.0 * (magnitude * b.s.k * 0x1p-24 +
                                  (fp32 ? 0.0 : std::fabs(ref) * 0x1p-11));
      const double ratio = std::fabs(got - ref) / (bound + 1e-30);
      if (!(ratio <= worst)) worst = ratio;
    }
  }
  EXPECT(worst <= 1.0, "N=%d K=%d fp32=%d: %.2f of the error bound", b.s.n,
         b.s.k, fp32, worst);
}

void test_rows(const Ctx& c, Shape s, bool fp32) {
  Buffers b = make_buffers(s);
  const size_t row = static_cast<size_t>(s.n) * (fp32 ? 4 : 2);
  std::vector<char> single;
  for (int r = 0; r < kRows; ++r) {
    const auto one = run(c, b, r, 1, fp32, false);
    single.insert(single.end(), one.begin(), one.end());
  }
  check_reference(b, single, fp32);
  size_t differing = 0, compared = 0;
  const auto compare = [&](const std::vector<char>& out, int first, int m) {
    for (int i = 0; i < m; ++i) {
      differing += std::memcmp(out.data() + i * row,
                               single.data() + (first + i) * row, row) != 0;
    }
    compared += m;
  };
  for (const int m : kCalls) {
    compare(run(c, b, 0, m, fp32, false), 0, m);
    compare(run(c, b, kOffset, m, fp32, false), kOffset, m);
  }
  for (const int m : {1, 5, 17}) {
    compare(run(c, b, kOffset, m, fp32, true), kOffset, m);
  }
  EXPECT(differing == 0,
         "N=%d K=%d fp32=%d: %zu of %zu rows depend on the call", s.n, s.k,
         fp32, differing, compared);
  std::printf("[%s] N=%5d K=%5d %s: %zu rows as alone\n",
              differing == 0 ? " OK " : "FAIL", s.n, s.k,
              fp32 ? "FP32" : "FP16", compared);
  free_buffers(b);
}

// The kernel and CTA shape a call of m rows records.
cudaKernelNodeParams recorded_kernel(const Ctx& c, const Buffers& b, int m) {
  const OnecatGemmFp16Desc d = make_desc(b, 0, m, false);
  MUST(cudaStreamSynchronize(c.cu) == cudaSuccess);
  MUST(cudaStreamBeginCapture(c.cu, cudaStreamCaptureModeRelaxed) ==
       cudaSuccess);
  const OnecatStatus st = onecat_gemm_fp16(c.sess, &d, c.stream);
  cudaGraph_t g = nullptr;
  MUST(cudaStreamEndCapture(c.cu, &g) == cudaSuccess);
  MUST(st == ONECAT_OK);
  size_t count = 0;
  MUST(cudaGraphGetNodes(g, nullptr, &count) == cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(count);
  MUST(cudaGraphGetNodes(g, nodes.data(), &count) == cudaSuccess);
  MUST(count == 1);
  cudaKernelNodeParams params{};
  MUST(cudaGraphKernelNodeGetParams(nodes[0], &params) == cudaSuccess);
  cudaGraphDestroy(g);
  return params;
}

void test_one_route(const Ctx& c, Shape s) {
  Buffers b = make_buffers(s);
  const auto one = recorded_kernel(c, b, 1);
  for (int m = 2; m <= 8; ++m) {
    const auto many = recorded_kernel(c, b, m);
    EXPECT(many.func == one.func && many.blockDim.x == one.blockDim.x &&
               many.gridDim.x == one.gridDim.x,
           "N=%d K=%d: M=%d takes another kernel or CTA shape than M=1", s.n,
           s.k, m);
  }
  free_buffers(b);
}

void test_refused(const Ctx& c) {
  Buffers b = make_buffers({128, 128});
  const OnecatGemmFp16Desc base = make_desc(b, 0, 1, false);
  const auto refused = [&](OnecatGemmFp16Desc d, const char* what) {
    const OnecatStatus st = onecat_gemm_fp16(c.sess, &d, c.stream);
    EXPECT(st == ONECAT_ERR_UNSUPPORTED, "%s: status %d", what,
           static_cast<int>(st));
  };
  OnecatGemmFp16Desc d = base;
  d.k = 96;
  refused(d, "K off 64");
  d = base;
  d.a = static_cast<const char*>(base.a) + 8;
  refused(d, "activations off 16 bytes");
  d = base;
  d.b = static_cast<const char*>(base.b) + 8;
  refused(d, "weight off 16 bytes");
  d = base;
  d.beta = 1.0f;
  refused(d, "beta");
  d = base;
  d.bias = base.b;
  refused(d, "bias");
  MUST(cudaStreamSynchronize(c.cu) == cudaSuccess);
  free_buffers(b);
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  MUST(onecat_device_query(0, &info) == ONECAT_OK);
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major,
              info.sm_minor);
  Ctx c;
  MUST(onecat_session_create(0, &c.sess) == ONECAT_OK);
  c.stream = onecat_session_compute_stream(c.sess);
  c.cu = onecat::detail::unwrap_stream(c.stream);

  for (const Shape s : kShapes) {
    test_rows(c, s, false);
    test_rows(c, s, true);
    // Below N = 256 Turing takes its CUDA-core GEMV, one template per row
    // bucket with the same order of summation: T1 covers it.
    if (info.sm_minor != 5 || s.n >= 256) test_one_route(c, s);
  }
  test_refused(c);
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp16_row_invariant: %d failure(s)\n",
                 g_failures);
    return 1;
  }
  std::printf("test_fp16_row_invariant: all passed\n");
  return 0;
}
