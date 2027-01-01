// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// onecat_gemm_fp16_rows (decode over row-major FP16 weights) against a CPU FP64 reference: every
// kernel shape and token count, weights in pieces below or beside each other, split and FP32 outputs,
// a second input, Clamped-ReLU^2, padded row strides, and nothing written outside the outputs.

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
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    ++g_checks;                                                   \
    if (!(cond)) {                                                \
      if (g_failures < 20) {                                      \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                        \
        std::fprintf(stderr, "\n");                               \
      }                                                           \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

constexpr int kGuard = 64;            // elements before and after every output
constexpr int kTokens = 128;          // the most of a pass here; test_fp16_rows_verify goes on to 256
constexpr unsigned char kFill = 0x5a;

struct Case {
  const char* name;
  std::vector<int> rows;   // weight pieces, one below the other
  int k0, k1;              // columns; k1 > 0: a second weight beside the first
  std::vector<int> outs;   // how the rows are cut
  int fp32_mask;
  int split_a;             // rows from here on read the second input
  float clamp;
  int pad, pad1;           // extra elements between input rows
};

class Gpu {
 public:
  explicit Gpu(cudaStream_t s) : stream_(s) {}
  ~Gpu() { for (void* p : held_) cudaFree(p); }
  char* put(const void* src, size_t bytes) {
    void* p = nullptr;
    CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "cudaMalloc %zu", bytes);
    held_.push_back(p);
    if (src != nullptr) {
      cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream_);
    } else {
      cudaMemsetAsync(p, kFill, bytes, stream_);
    }
    cudaStreamSynchronize(stream_);
    return static_cast<char*>(p);
  }

 private:
  cudaStream_t stream_;
  std::vector<void*> held_;
};

double relu2(double x, float limit) {
  const double v = __half2float(__float2half_rn(static_cast<float>(x)));
  if (v <= 0.0) return 0.0;
  const double c = limit > 0.0f ? limit * std::tanh(v / limit) : v;
  const double r = __half2float(__float2half_rn(static_cast<float>(c)));
  return r * r;
}

void run(const Case& c, OnecatStream st, std::mt19937& rng) {
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  Gpu gpu(cs);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto random = [&](size_t n, float scale) {
    std::vector<half> v(n);
    for (auto& x : v) x = __float2half_rn(nd(rng) * scale);
    return v;
  };
  int n = 0;
  for (int r : c.rows) n += r;
  const int k = c.k0 + c.k1;
  const bool two = c.k1 > 0 || c.split_a > 0;
  const int cols1 = c.k1 > 0 ? c.k1 : c.k0;
  const int lda = c.k0 + c.pad, lda1 = cols1 + c.pad1;
  std::vector<half> a = random(size_t(kTokens) * lda, 1.0f), a1 = random(size_t(kTokens) * lda1, 1.0f);
  std::vector<std::vector<half>> w;
  for (int r : c.rows) w.push_back(random(size_t(r) * c.k0, 0.05f));
  const std::vector<half> beside = c.k1 > 0 ? random(size_t(n) * c.k1, 0.05f) : std::vector<half>();

  // FP64 reference and, per value, the sum of magnitudes that bounds the FP32 rounding error.
  std::vector<double> want(size_t(kTokens) * n), size(size_t(kTokens) * n);
  auto floats = [](const std::vector<half>& v) {
    std::vector<float> f(v.size());
    std::transform(v.begin(), v.end(), f.begin(), [](half h) { return __half2float(h); });
    return f;
  };
  const std::vector<float> fa = floats(a), fa1 = floats(a1), fbeside = floats(beside);
  std::vector<std::vector<float>> fw;
  for (const auto& v : w) fw.push_back(floats(v));
  auto dot = [&](const float* x, const float* y, int len, double& sum, double& mag) {
    for (int i = 0; i < len; ++i) {
      const double p = double(x[i]) * double(y[i]);
      sum += p;
      mag += std::abs(p);
    }
  };
  for (int t = 0; t < kTokens; ++t) {
    int row = 0;
    for (size_t s = 0; s < w.size(); ++s) {
      for (int r = 0; r < c.rows[s]; ++r, ++row) {
        const bool other = c.split_a > 0 && row >= c.split_a;
        const float* x = other ? &fa1[size_t(t) * lda1] : &fa[size_t(t) * lda];
        double sum = 0, mag = 0;
        dot(x, &fw[s][size_t(r) * c.k0], c.k0, sum, mag);
        if (c.k1 > 0) dot(&fa1[size_t(t) * lda1], &fbeside[size_t(row) * c.k1], c.k1, sum, mag);
        want[size_t(t) * n + row] = sum;
        size[size_t(t) * n + row] = mag;
      }
    }
  }

  OnecatGemmFp16RowsDesc d{};
  d.a = gpu.put(a.data(), a.size() * 2);
  d.a1 = two ? gpu.put(a1.data(), a1.size() * 2) : nullptr;
  for (size_t s = 0; s < w.size(); ++s) {
    d.weights[s] = gpu.put(w[s].data(), w[s].size() * 2);
    d.weight_rows[s] = c.rows[s];
  }
  d.weight1 = c.k1 > 0 ? gpu.put(beside.data(), beside.size() * 2) : nullptr;
  d.k = k;
  d.k0 = c.k1 > 0 ? c.k0 : 0;
  d.split_a = c.split_a;
  d.a_row_stride = c.pad > 0 ? lda : 0;
  d.a1_row_stride = c.pad1 > 0 ? lda1 : 0;
  d.out_fp32 = c.fp32_mask;
  d.clamp_limit = c.clamp;
  d.num_outs = static_cast<int>(c.outs.size());

  std::vector<char*> outs;
  std::vector<size_t> bytes;
  for (size_t o = 0; o < c.outs.size(); ++o) {
    const size_t elem = (c.fp32_mask >> o) & 1 ? 4 : 2;
    bytes.push_back((size_t(kTokens) * c.outs[o] + 2 * kGuard) * elem);
    outs.push_back(gpu.put(nullptr, bytes.back()));
    d.outputs[o] = outs[o] + kGuard * elem;
    d.n_list[o] = c.outs[o];
  }

  for (int m : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 57, 64, 65, 96, 128}) {
    d.m = m;
    // Above 16 tokens a shape is tiles of tokens * 10000 + pairs of row groups * 100 + warps a pair.
    const std::vector<int> shapes = m <= 16 ? std::vector<int>{-1, 0, 1, 2, 3} : std::vector<int>{-1, 10104, 10801, 20203};
    for (int shape : shapes) {
      d.shape = shape;
      for (size_t o = 0; o < outs.size(); ++o) cudaMemsetAsync(outs[o], kFill, bytes[o], cs);
      CHECK(onecat_gemm_fp16_rows(&d, st) == ONECAT_OK, "%s m=%d shape=%d: %s", c.name, m, shape, onecat_last_error());
      int begin = 0;
      for (size_t o = 0; o < outs.size(); ++o) {
        const bool fp32 = (c.fp32_mask >> o) & 1;
        const size_t elem = fp32 ? 4 : 2;
        std::vector<unsigned char> got(bytes[o]);
        cudaMemcpyAsync(got.data(), outs[o], bytes[o], cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        const size_t first = kGuard * elem, last = first + size_t(m) * c.outs[o] * elem;
        const bool clean = std::all_of(got.begin(), got.begin() + first, [](unsigned char b) { return b == kFill; }) &&
                           std::all_of(got.begin() + last, got.end(), [](unsigned char b) { return b == kFill; });
        CHECK(clean, "%s m=%d shape=%d: output %zu was written outside", c.name, m, shape, o);
        for (int t = 0; t < m; ++t) {
          for (int i = 0; i < c.outs[o]; ++i) {
            const int row = begin + i;
            const size_t at = size_t(t) * n + row;
            double value = want[at], allowed = size[at] * 4e-7 + 1e-7;
            if (!fp32 && c.clamp != 0.0f && row >= c.split_a) {
              // The value is rounded to FP16 before the activation: a tie can fall either way.
              const double lo = relu2(value - allowed, c.clamp), hi = relu2(value + allowed, c.clamp);
              value = 0.5 * (lo + hi);
              allowed = 0.5 * (hi - lo) + 1e-7;
            }
            double g;
            if (fp32) {
              float f;
              std::memcpy(&f, &got[first + (size_t(t) * c.outs[o] + i) * 4], 4);
              g = f;
            } else {
              half h;
              std::memcpy(&h, &got[first + (size_t(t) * c.outs[o] + i) * 2], 2);
              g = __half2float(h);
              allowed += std::abs(value) * 4.9e-4 + 3e-8;  // half an FP16 step
            }
            CHECK(std::abs(g - value) <= allowed, "%s m=%d shape=%d token %d row %d: %.9g, expected %.9g (+- %.2g)",
                  c.name, m, shape, t, row, g, value, allowed);
          }
        }
        begin += c.outs[o];
      }
    }
  }
  std::printf("%-34s ok\n", c.name);
}

// A NaN in one token reaches all of that token's outputs, through the activation too, and no other token's.
void nan_stays_in_its_token(OnecatStream st) {
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  Gpu gpu(cs);
  constexpr int kN = 32, kK = 128, kM = 9;
  std::vector<half> a(kM * kK, __float2half_rn(0.5f)), w(kN * kK, __float2half_rn(0.25f));
  a[4 * kK + 77] = __float2half_rn(std::nanf(""));
  OnecatGemmFp16RowsDesc d{};
  d.a = gpu.put(a.data(), a.size() * 2);
  d.weights[0] = gpu.put(w.data(), w.size() * 2);
  char* out = gpu.put(nullptr, kM * kN * 2);
  d.outputs[0] = out;
  d.weight_rows[0] = d.n_list[0] = kN;
  d.num_outs = 1;
  d.m = kM;
  d.k = kK;
  d.clamp_limit = 32.0f;
  for (int shape = -1; shape < 4; ++shape) {
    d.shape = shape;
    CHECK(onecat_gemm_fp16_rows(&d, st) == ONECAT_OK, "%s", onecat_last_error());
    std::vector<half> got(kM * kN);
    cudaMemcpyAsync(got.data(), out, got.size() * 2, cudaMemcpyDeviceToHost, cs);
    cudaStreamSynchronize(cs);
    for (int t = 0; t < kM; ++t) {
      for (int i = 0; i < kN; ++i) {
        const bool is_nan = std::isnan(__half2float(got[t * kN + i]));
        CHECK(is_nan == (t == 4), "shape %d token %d row %d", shape, t, i);
      }
    }
  }
}

void refuses(OnecatStream st) {
  Gpu gpu(onecat::detail::unwrap_stream(st));
  char* mem = gpu.put(nullptr, 1 << 20);
  OnecatGemmFp16RowsDesc good{};
  good.a = mem;
  good.weights[0] = mem + (1 << 18);
  good.outputs[0] = mem + (1 << 19);
  good.weight_rows[0] = good.n_list[0] = 32;
  good.num_outs = 1;
  good.m = 4;
  good.k = 128;
  good.shape = -1;
  CHECK(onecat_gemm_fp16_rows(&good, st) == ONECAT_OK, "%s", onecat_last_error());
  auto bad = [&](const char* what, auto&& change) {
    OnecatGemmFp16RowsDesc d = good;
    change(d);
    CHECK(onecat_gemm_fp16_rows(&d, st) == ONECAT_ERR_INVALID_ARG, "%s must be refused", what);
  };
  bad("257 tokens", [](auto& d) { d.m = 257; });
  bad("a negative token count", [](auto& d) { d.m = -1; });
  bad("96 columns", [](auto& d) { d.k = 96; });
  bad("no input", [](auto& d) { d.a = nullptr; });
  bad("an input off by one element", [&](auto& d) { d.a = mem + 2; });
  bad("no weight", [](auto& d) { d.weights[0] = nullptr; });
  bad("no output", [](auto& d) { d.outputs[0] = nullptr; });
  bad("outputs that do not cover the rows", [](auto& d) { d.n_list[0] = 16; });
  bad("a short input row", [](auto& d) { d.a_row_stride = 64; });
  bad("a short row of the second input", [&](auto& d) { d.a1 = mem; d.split_a = 16; d.a1_row_stride = 64; });
  bad("a second input without its first row", [&](auto& d) { d.a1 = mem; });
  bad("a split inside a row group", [&](auto& d) { d.a1 = mem; d.split_a = 4; });
  bad("a piece that ends inside a row group", [&](auto& d) {
    d.weight_rows[0] = 28;
    d.weights[1] = mem;
    d.weight_rows[1] = 4;
  });
  bad("a weight beside without an input", [&](auto& d) { d.weight1 = mem; d.k0 = 64; });
  bad("a weight beside with a k0 of 32", [&](auto& d) { d.weight1 = mem; d.a1 = mem; d.k0 = 32; });
  bad("a clamp on an FP32 output", [](auto& d) { d.out_fp32 = 1; d.clamp_limit = 1.0f; });
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "no session: %s\n", onecat_last_error());
    return 1;
  }
  cudaSetDevice(0);
  const OnecatStream st = onecat_session_compute_stream(sess);
  std::mt19937 rng(20261221);
  const Case cases[] = {
      {"one matrix", {256}, 384, 0, {256}, 0, 0, 0.0f, 0, 0},
      {"one window", {16}, 64, 0, {16}, 0, 0, 0.0f, 0, 0},
      {"fewer windows than warps", {40}, 192, 0, {40}, 0, 0, 0.0f, 0, 0},
      {"rows that end inside a group", {148}, 576, 0, {100, 32, 12, 4}, 0, 0, 0.0f, 0, 0},
      {"indexer beside the attention", {192, 36}, 3072, 0, {128, 64, 32, 4}, 0, 0, 0.0f, 0, 0},
      {"router, latent and shared expert", {48, 32, 64}, 1088, 0, {48, 32, 64}, 0b010, 80, 32.0f, 0, 0},
      {"the same with padded inputs", {48, 32, 64}, 1088, 0, {48, 32, 64}, 0b010, 80, 32.0f, 64, 8},
      {"unclamped ReLU^2", {64}, 512, 0, {64}, 0, 0, -1.0f, 0, 0},
      {"second input alone", {32, 32}, 256, 0, {64}, 0, 32, 0.0f, 0, 0},
      {"two matrices side by side", {160}, 1024, 192, {160}, 0, 0, 0.0f, 0, 576},
      {"side by side, small", {24}, 64, 64, {24}, 0, 0, 0.0f, 0, 0},
      {"five outputs, two of them FP32", {96}, 320, 0, {16, 16, 32, 8, 24}, 0b10010, 0, 0.0f, 8, 0},
  };
  for (const Case& c : cases) run(c, st, rng);
  nan_stays_in_its_token(st);
  refuses(st);
  onecat_session_destroy(sess);
  std::printf("%s: %d checks, %d failed\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
