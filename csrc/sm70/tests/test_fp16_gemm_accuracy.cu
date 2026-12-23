// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — accuracy of onecat_gemm_fp16 against a double precision host reference
// (SM70/SM75 real silicon).
//
// The FP16 projections of the models (routers, compressors, KDA / indexer gates, shared experts,
// the small linear layers of the dense blocks, the vision towers) at decode / verify rows (M <= 8)
// and at prefill rows, with FP16 output and, as a control, FP32 output. A call must stay within
// the rounding of its output type: half an FP16 ulp of every result (plus a floor relative to the
// RMS of the result), twice that as the margin for the FP32 accumulation over K products.
// cublasGemmEx picks split-K for narrow N and long K whose partial sums are reduced in the FP16
// output type (CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE); on the V100 such a call is 15 to 47 times
// over this bound (the twelve failing cases of the unfixed library: N = 320, K = 4096 / 4104, with
// and without accumulation, and N = 288, K = 1536, each at M = 5, 7, 8).
// A row must also have the same bits whatever the number of rows of its call (M >= 9): the prefix
// cache joins the chunks of one prompt with the chunks of another one.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define MUST_OK(expr)                                                                  \
  do {                                                                                 \
    const OnecatStatus _st = (expr);                                                   \
    if (_st != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", __FILE__,       \
                   __LINE__, #expr, static_cast<int>(_st), onecat_last_error());       \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  void* ptr = nullptr;
  DevBuf(OnecatSession sess, size_t bytes) : sess_(sess) {
    MUST_OK(onecat_vram_alloc(sess, bytes, &ptr));
  }
  ~DevBuf() { onecat_vram_free(sess_, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

 private:
  OnecatSession sess_;
};

template <typename T>
void upload(const Ctx& c, void* dst, const std::vector<T>& src) {
  MUST_OK(onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

template <typename T>
std::vector<T> download(const Ctx& c, const void* src, size_t count) {
  std::vector<T> out(count);
  MUST_OK(onecat_memcpy_d2h_async(out.data(), src, count * sizeof(T), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  return out;
}

struct Shape {
  const char* name;
  int n, k;
  bool out_fp32;
  float alpha;
  float beta;  // 1: the output accumulates onto a random FP16 matrix already in C
};

// Shapes of the callers of onecat_gemm_fp16 (model configs): GLM-5.3 KDA gate branches and DSA
// indexer, DeepSeek-V4 router and compressor, Qwen4 router / b+a / shared expert, Qwen3.8-27B
// b+a, a dense layer, a vision tower. "ragged K" is the KDA shape with a K that is no multiple of
// the 32 / 64 of the decode kernels.
const Shape kShapes[] = {
    {"glm router", 288, 4096, true, 1.0f, 0.0f},
    {"flash hc down", 320, 10240, false, 1.0f, 0.0f},
    {"qwen4 hc down", 256, 8192, false, 1.0f, 0.0f},
    {"glm kda bfg_a", 320, 4096, false, 1.0f, 0.0f},
    {"glm kda bfg_a ragged K", 320, 4104, false, 1.0f, 0.0f},
    {"narrow N, K 1536", 288, 1536, false, 1.0f, 0.0f},
    {"glm indexer wk", 128, 4096, false, 1.0f, 0.0f},
    {"glm indexer wq_b", 4096, 1536, false, 1.0f, 0.0f},
    {"dsv4 router", 256, 4096, true, 1.0f, 0.0f},
    {"dsv4 compressor", 512, 4096, false, 1.0f, 0.0f},
    {"dsv4 compressor wide", 512, 5120, false, 1.0f, 0.0f},
    {"qwen4 router", 256, 2048, true, 1.0f, 0.0f},
    {"qwen4 b+a", 64, 2048, false, 1.0f, 0.0f},
    {"qwen4 shared down", 2048, 512, false, 0.5f, 0.0f},
    {"27b b+a", 96, 5120, false, 1.0f, 0.0f},
    {"dense small", 2048, 2048, false, 1.0f, 0.0f},
    {"vit mlp up", 4304, 1152, false, 1.0f, 0.0f},
    {"kda bfg_a accumulate", 320, 4096, false, 1.0f, 1.0f},
    {"dsv4 compressor accumulate", 512, 5120, false, 1.0f, 1.0f},
};

constexpr int kRows[] = {2, 5, 7, 8, 9, 16, 64, 512};

// The reference of a call costs M * N * K double products; large calls are checked on every
// `stride`-th column.
constexpr double kReferenceProducts = 2e8;
// FP32 accumulation over K products on top of the half-ulp rounding of the output.
constexpr double kAccumulationMargin = 2.0;

void check_shape(const Ctx& c, const Shape& s, int m, std::mt19937_64& rng) {
  const size_t weights = static_cast<size_t>(s.n) * s.k;
  const size_t inputs = static_cast<size_t>(m) * s.k;
  const size_t outputs = static_cast<size_t>(m) * s.n;
  std::normal_distribution<float> w_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(s.k)));
  std::normal_distribution<float> x_dist(0.0f, 1.0f);
  std::vector<__half> w(weights), x(inputs);
  for (auto& v : w) v = __float2half_rn(w_dist(rng));
  for (auto& v : x) v = __float2half_rn(x_dist(rng));

  DevBuf d_w(c.sess, weights * sizeof(__half));
  DevBuf d_x(c.sess, inputs * sizeof(__half));
  DevBuf d_out(c.sess, outputs * (s.out_fp32 ? sizeof(float) : sizeof(__half)));
  upload(c, d_w.ptr, w);
  upload(c, d_x.ptr, x);
  std::vector<__half> c0(outputs);
  if (s.beta != 0.0f) {
    for (auto& v : c0) v = __float2half_rn(x_dist(rng));
    upload(c, d_out.ptr, c0);
  }

  OnecatGemmFp16Desc desc{};
  desc.a = d_x.ptr;
  desc.b = d_w.ptr;
  desc.c = d_out.ptr;
  desc.m = m;
  desc.n = s.n;
  desc.k = s.k;
  desc.alpha = s.alpha;
  desc.beta = s.beta;
  desc.out_fp32 = s.out_fp32;
  desc.accumulate_fp32 = true;
  MUST_OK(onecat_gemm_fp16(c.sess, &desc, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));

  std::vector<float> wf(weights), xf(inputs);
  for (size_t i = 0; i < weights; ++i) wf[i] = __half2float(w[i]);
  for (size_t i = 0; i < inputs; ++i) xf[i] = __half2float(x[i]);
  const int stride =
      std::max(1, static_cast<int>(static_cast<double>(outputs) * s.k / kReferenceProducts));

  std::vector<float> got32;
  std::vector<__half> got16;
  if (s.out_fp32) {
    got32 = download<float>(c, d_out.ptr, outputs);
  } else {
    got16 = download<__half>(c, d_out.ptr, outputs);
  }
  std::vector<double> ref(outputs, 0.0);
  double sum_squares = 0.0;
  size_t checked = 0;
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < s.n; col += stride) {
      double acc = 0.0;
      for (int p = 0; p < s.k; ++p) {
        acc += static_cast<double>(wf[static_cast<size_t>(col) * s.k + p]) *
               xf[static_cast<size_t>(row) * s.k + p];
      }
      acc *= s.alpha;
      if (s.beta != 0.0f) {
        acc += static_cast<double>(s.beta) * __half2float(c0[static_cast<size_t>(row) * s.n + col]);
      }
      ref[static_cast<size_t>(row) * s.n + col] = acc;
      sum_squares += acc * acc;
      ++checked;
    }
  }
  const double rms = std::sqrt(sum_squares / static_cast<double>(checked));

  double worst = 0.0;
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < s.n; col += stride) {
      const size_t i = static_cast<size_t>(row) * s.n + col;
      const double value = s.out_fp32 ? got32[i] : __half2float(got16[i]);
      const double bound = s.out_fp32
                               ? 2e-6 * rms * std::sqrt(static_cast<double>(s.k)) / 8.0
                               : 4.9e-4 * std::fabs(ref[i]) + 1e-5 * rms;
      const double error = std::fabs(value - ref[i]);
      // A NaN (an element the call never wrote) counts as an unbounded error.
      worst = std::isnan(error) ? HUGE_VAL : std::max(worst, error / bound);
    }
  }
  const bool ok = worst <= kAccumulationMargin;
  std::printf("%-24s M=%-3d N=%-5d K=%-5d %s  worst error %6.2f of the rounding bound%s\n", s.name,
              m, s.n, s.k, s.out_fp32 ? "f32" : "f16", worst, ok ? "" : "  FAIL");
  if (!ok) ++g_failures;
}

struct RowShape {
  const char* name;
  int n, k;
};

// The prefill projections of Flash-Next and Qwen4: hyper-connection down (narrow N, long K, split
// into partial sums), the GDN projections and the shared expert.
const RowShape kRowShapes[] = {
    {"flash hc down", 320, 10240},   {"qwen4 hc down", 256, 8192},
    {"narrow N, K 8192", 512, 8192}, {"glm kda bfg_a", 320, 4096},
    {"flash gdn in", 2560, 2560},    {"flash shared up", 320, 2560},
    {"qwen4 gdn gate", 1024, 2048},
};

// One call of kRowsMax rows against calls of the same rows in parts.
constexpr int kRowsMax = 8192;
constexpr int kRowParts[] = {9, 16, 33, 64, 150, 200, 512, 600, 1024, 2048, 4096, 5000};

void check_rows(const Ctx& c, const RowShape& s, std::mt19937_64& rng) {
  const size_t weights = static_cast<size_t>(s.n) * s.k;
  const size_t inputs = static_cast<size_t>(kRowsMax) * s.k;
  const size_t outputs = static_cast<size_t>(kRowsMax) * s.n;
  std::normal_distribution<float> dist(0.0f, 1.0f);
  // A table of random values is enough: 84M inputs from the generator take seconds per shape.
  std::vector<__half> pool(1 << 20);
  for (auto& v : pool) v = __float2half_rn(dist(rng));
  std::vector<__half> w(weights), x(inputs);
  const float scale = 1.0f / std::sqrt(static_cast<float>(s.k));
  for (size_t i = 0; i < weights; ++i) {
    w[i] = __float2half_rn(scale * __half2float(pool[(i * 7 + i / 911) & ((1 << 20) - 1)]));
  }
  for (size_t i = 0; i < inputs; ++i) x[i] = pool[(i * 5 + i / 1021) & ((1 << 20) - 1)];

  DevBuf d_w(c.sess, weights * sizeof(__half));
  DevBuf d_x(c.sess, inputs * sizeof(__half));
  DevBuf d_out(c.sess, outputs * sizeof(__half));
  upload(c, d_w.ptr, w);
  upload(c, d_x.ptr, x);

  const auto run = [&](int first, int m) {
    OnecatGemmFp16Desc desc{};
    desc.a = static_cast<const __half*>(d_x.ptr) + static_cast<size_t>(first) * s.k;
    desc.b = d_w.ptr;
    desc.c = d_out.ptr;
    desc.m = m;
    desc.n = s.n;
    desc.k = s.k;
    desc.alpha = 1.0f;
    desc.beta = 0.0f;
    desc.out_fp32 = false;
    desc.accumulate_fp32 = true;
    MUST_OK(onecat_gemm_fp16(c.sess, &desc, c.stream));
    return download<__half>(c, d_out.ptr, static_cast<size_t>(m) * s.n);
  };
  const std::vector<__half> whole = run(0, kRowsMax);
  int different = 0;
  for (const int m : kRowParts) {
    for (const int first : {0, 1000, kRowsMax - m}) {
      if (first + m > kRowsMax) continue;
      const std::vector<__half> part = run(first, m);
      if (std::memcmp(part.data(), whole.data() + static_cast<size_t>(first) * s.n,
                      part.size() * sizeof(__half)) != 0) {
        ++different;
        std::printf("  %s: rows %d..%d in a call of %d differ from the call of %d\n", s.name,
                    first, first + m - 1, m, kRowsMax);
      }
    }
  }
  std::printf("%-24s N=%-5d K=%-5d rows are the same in every call%s\n", s.name, s.n, s.k,
              different == 0 ? "" : "  FAIL");
  if (different != 0) ++g_failures;
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  Ctx c;
  MUST_OK(onecat_session_create(0, &c.sess));
  c.stream = onecat_session_compute_stream(c.sess);
  std::mt19937_64 rng(0x5EED);
  for (const Shape& s : kShapes) {
    for (const int m : kRows) check_shape(c, s, m, rng);
  }
  for (const RowShape& s : kRowShapes) check_rows(c, s, rng);
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp16_gemm_accuracy: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp16_gemm_accuracy: PASS\n");
  return 0;
}
