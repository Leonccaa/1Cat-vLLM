// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The 4-bit LM head for 1 to 130 rows, with and without the exact second look:
//   - with it, the word of every row is the best one of an FP64 product with
//   the FP16 weights, of equal
//     words the first, and its score is that product in FP16;
//   - without it, no word is better by the 4-bit weights than the one that is
//   given, and none of the same
//     score comes before it;
//   - padding words are never given, and nothing is written behind the last
//   row.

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

constexpr int kThreads = 512, kMostRows = 130;

// A row's scores in FP64: the best word of the FP16 weights, and of the packed
// ones as the first look has them (a number is its code times the scale of 64
// numbers, rounded to FP16). `asked` gives a word whose packed score is wanted
// too.
__global__ void exact_kernel(const half* w, const uint32_t* codes,
                             const half* scales, const half* x, double* best,
                             int* id, double* packed_best, int* packed_id,
                             double* packed_asked, const int* asked, int n,
                             int k, int valid) {
  const int row = blockIdx.x, tid = threadIdx.x;
  double b = -1e300, pb = -1e300, pa = 0.0;
  int bi = 1 << 30, pi = 1 << 30;
  for (int c = tid; c < valid; c += blockDim.x) {
    const int tile = c >> 5, in = c & 31,
              lane = ((in >> 3) << 2) + (in & 3) + ((in & 4) << 2);
    double s = 0.0, p = 0.0;
    for (int i = 0; i < k; ++i) {
      const double v = __half2float(x[static_cast<size_t>(row) * k + i]);
      s += v * __half2float(w[static_cast<size_t>(c) * k + i]);
      const uint32_t word = codes
          [((static_cast<size_t>(tile) * (k >> 5) + (i >> 5)) * 32 + lane) * 4 +
           ((i & 31) >> 3)];
      const int j = i & 7,
                code = static_cast<int>(
                           (word >> (((j & 6) << 1) + ((j & 1) << 4))) & 15u) -
                       8;
      p += v * __half2float(__hmul(
                   __float2half(static_cast<float>(code)),
                   scales[static_cast<size_t>(i >> 6) * n + tile * 32 + in]));
    }
    if (s > b || (s == b && c < bi)) {
      b = s;
      bi = c;
    }
    if (p > pb) {
      pb = p;
      pi = c;
    }
    if (c == asked[row]) pa = p;
  }
  best[row * kThreads + tid] = b;
  id[row * kThreads + tid] = bi;
  packed_best[row * kThreads + tid] = pb;
  packed_id[row * kThreads + tid] = pi;
  packed_asked[row * kThreads + tid] = pa;
}

template <typename V>
std::vector<V> host_of(const void* p, size_t n) {
  std::vector<V> v(n);
  OK(cudaMemcpy(v.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost));
  return v;
}

struct Shape {
  int n, k, pad;
};

void run(const Shape& s, OnecatStream st) {
  const int n = s.n, k = s.k, valid = n - s.pad;
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  std::mt19937 rng(n + k);
  std::normal_distribution<float> nd;
  std::vector<float> pool(1 << 20);
  for (auto& v : pool) v = nd(rng);
  std::vector<half> w(static_cast<size_t>(n) * k),
      x(static_cast<size_t>(kMostRows) * k);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] =
        __float2half(pool[(i * 2654435761u >> 7) & (pool.size() - 1)] * 0.02f);
  // Pairs of equal words: in one tile, in tiles of one block and of two, and of
  // one place.
  std::vector<int> firsts;
  auto twin = [&](int a, int b) {
    std::copy_n(&w[static_cast<size_t>(a) * k], k,
                &w[static_cast<size_t>(b) * k]);
    firsts.push_back(a);
  };
  twin(5, 9);
  twin(32 * 3 + 1, 32 * 83 + 30);
  twin(32 * 7 + 31, 32 * 8);
  twin(32 * 2 + 12, 32 * 322 + 12);
  twin(32 * 240 + 3, 32 * 243 + 2);
  for (int r = 0; r < kMostRows; ++r) {
    // Noise, a word that stands out, one of the pairs, or one of the last
    // words, padding among them.
    const int kind = r % 5;
    const int like = kind == 1   ? static_cast<int>(rng() % valid)
                     : kind == 2 ? firsts[r / 5 % firsts.size()]
                     : kind == 3
                         ? n - 1 - static_cast<int>(rng() % (2 * s.pad + 40))
                         : static_cast<int>(rng() % valid);
    const float much = kind == 0 ? 0.0f : kind == 4 ? 3.0f : 14.0f;
    for (int i = 0; i < k; ++i)
      x[static_cast<size_t>(r) * k + i] = __float2half(
          nd(rng) + much * __half2float(w[static_cast<size_t>(like) * k + i]));
  }
  half *dw, *dx;
  void *codes, *scales;
  float* ov;
  int *oi, *id, *pi, *asked;
  double *best, *pb, *pa;
  OK(cudaMalloc(&dw, w.size() * 2));
  OK(cudaMalloc(&dx, x.size() * 2));
  OK(cudaMalloc(&codes, static_cast<size_t>(n) * k / 2));
  OK(cudaMalloc(&scales, static_cast<size_t>(n) * (k / 64) * 2));
  OK(cudaMalloc(&ov, (kMostRows + 8) * 4));
  OK(cudaMalloc(&oi, (kMostRows + 8) * 4));
  OK(cudaMalloc(&asked, kMostRows * 4));
  OK(cudaMalloc(&id, kMostRows * kThreads * 4));
  OK(cudaMalloc(&pi, kMostRows * kThreads * 4));
  OK(cudaMalloc(&best, kMostRows * kThreads * 8));
  OK(cudaMalloc(&pb, kMostRows * kThreads * 8));
  OK(cudaMalloc(&pa, kMostRows * kThreads * 8));
  OK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
  OK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  OK(cudaDeviceSynchronize());
  ST(onecat_int4_qpn4_quant_pack_fp16(dw, codes, scales, n, k, st));

  std::vector<int> want(kMostRows), packed_want(kMostRows);
  std::vector<double> most(kMostRows), packed_most(kMostRows);
  auto exact = [&](const std::vector<int>& ask, std::vector<double>* of_asked) {
    OK(cudaMemcpy(asked, ask.data(), ask.size() * 4, cudaMemcpyHostToDevice));
    OK(cudaDeviceSynchronize());
    exact_kernel<<<static_cast<unsigned>(kMostRows), kThreads, 0, cs>>>(
        dw, static_cast<const uint32_t*>(codes),
        static_cast<const half*>(scales), dx, best, id, pb, pi, pa, asked, n, k,
        valid);
    OK(cudaGetLastError());
    OK(cudaDeviceSynchronize());
    const auto hb = host_of<double>(best, kMostRows * kThreads),
               hp = host_of<double>(pb, kMostRows * kThreads),
               ha = host_of<double>(pa, kMostRows * kThreads);
    const auto hi = host_of<int>(id, kMostRows * kThreads),
               hq = host_of<int>(pi, kMostRows * kThreads);
    for (int r = 0; r < kMostRows; ++r) {
      most[r] = packed_most[r] = -1e300;
      double sum = 0.0;
      for (int t = 0; t < kThreads; ++t) {
        const int at = r * kThreads + t;
        if (hb[at] > most[r] || (hb[at] == most[r] && hi[at] < want[r])) {
          most[r] = hb[at];
          want[r] = hi[at];
        }
        if (hp[at] > packed_most[r] ||
            (hp[at] == packed_most[r] && hq[at] < packed_want[r])) {
          packed_most[r] = hp[at];
          packed_want[r] = hq[at];
        }
        sum += ha[at];
      }
      if (of_asked != nullptr) (*of_asked)[r] = sum;
    }
  };
  exact(std::vector<int>(kMostRows, 0), nullptr);

  for (int m : {1,  8,  9,  10, 15, 16, 17, 23, 24, 25, 31, 32, 33,
                40, 41, 47, 48, 49, 55, 56, 57, 63, 64, 65, 80, 130}) {
    for (bool exactly : {true, false}) {
      // (The FP64 product that judges the packed words takes its time.)
      if (!exactly && m != 1 && m != 9 && m != 16 && m != 23 && m != 32 &&
          m != 40 && m != 47 && m != 56 && m != 64 && m != 130)
        continue;
      OK(cudaMemsetAsync(ov, 0x55, (kMostRows + 8) * 4, cs));
      OK(cudaMemsetAsync(oi, 0x55, (kMostRows + 8) * 4, cs));
      OnecatLmHeadQpnDesc d{};
      d.input = dx;
      d.codes = codes;
      d.scales_f16 = scales;
      d.fp16_weight = exactly ? dw : nullptr;
      d.out_vals = ov;
      d.out_ids = oi;
      d.m = m;
      d.n = n;
      d.k = k;
      d.vocab_offset = 100;
      d.unpadded_vocab_size = 100 + valid;
      ST(exactly ? onecat_lm_head_int4_qpn4_certify_fp16_sm70(&d, st)
                 : onecat_lm_head_int4_qpn4_argmax_sm70(&d, st));
      ST(onecat_stream_sync(st));
      const auto got = host_of<int>(oi, kMostRows + 8);
      const auto val = host_of<float>(ov, kMostRows + 8);
      std::vector<int> ask(kMostRows, 0);
      for (int r = 0; r < m; ++r) {
        CHECK(got[r] >= 100 && got[r] < 100 + valid,
              "%d x %d, %d rows, row %d: word %d", n, k, m, r, got[r] - 100);
        ask[r] = std::clamp(got[r] - 100, 0, valid - 1);
        if (!exactly) continue;
        CHECK(got[r] - 100 == want[r],
              "%d x %d, %d rows, row %d: word %d instead of %d", n, k, m, r,
              got[r] - 100, want[r]);
        // The score comes in FP16.
        CHECK(std::fabs(val[r] - most[r]) <= std::fabs(most[r]) / 2048.0 + 1e-4,
              "%d x %d, %d rows, row %d: score %.7g instead of %.7g", n, k, m,
              r, val[r], most[r]);
      }
      for (int r = m; r < kMostRows + 8; ++r)
        CHECK(got[r] == 0x55555555, "%d x %d, %d rows: row %d was written", n,
              k, m, r);
      if (exactly) continue;
      std::vector<double> score(kMostRows);
      exact(ask, &score);
      for (int r = 0; r < m; ++r) {
        CHECK(score[r] >=
                  packed_most[r] - 2e-5 * (std::fabs(packed_most[r]) + 10.0),
              "%d x %d, %d rows, row %d: word %d has %.7g, the best one %.7g",
              n, k, m, r, ask[r], score[r], packed_most[r]);
        CHECK(score[r] != packed_most[r] || ask[r] == packed_want[r],
              "%d x %d, %d rows, row %d: word %d, but word %d before it has "
              "the same score",
              n, k, m, r, ask[r], packed_want[r]);
      }
    }
  }
  OK(cudaDeviceSynchronize());
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx), codes, scales,
                  static_cast<void*>(ov), static_cast<void*>(oi),
                  static_cast<void*>(asked), static_cast<void*>(id),
                  static_cast<void*>(pi), static_cast<void*>(best),
                  static_cast<void*>(pb), static_cast<void*>(pa)})
    OK(cudaFree(p));
  std::printf("%s %d words x %d\n", g_failures ? "FAIL" : "ok  ", n, k);
  std::fflush(stdout);
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  ST(onecat_session_create(0, &sess));
  const OnecatStream st = onecat_session_compute_stream(sess);
  // The heads of Qwen4, Flash-Next, Mistral 5 Nano and Glimmer for one GPU of
  // four, and the smallest one.
  for (const Shape& s :
       {Shape{62080, 2048, 77}, Shape{62080, 2560, 1}, Shape{65536, 3072, 0},
        Shape{50528, 6656, 16}, Shape{12288, 1024, 33}})
    run(s, st);
  onecat_session_destroy(sess);
  if (g_failures) {
    std::fprintf(stderr, "%d checks failed\n", g_failures);
    return 1;
  }
  std::puts("ALL PASSED");
  return 0;
}
