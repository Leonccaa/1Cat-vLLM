// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The best token after a low-rank correction of the logits (onecat_spec_markov_vocab_argmax) against FP64
// on the host, for several ranks, row strides, a cut vocabulary and a softcap. With --bench, times.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

OnecatStream st;
int fails = 0;

#define OK(x)                                                                           \
  do {                                                                                  \
    if (cudaError_t e = (x); e != cudaSuccess) {                                        \
      std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__);       \
      std::exit(2);                                                                     \
    }                                                                                   \
  } while (0)
#define ST(x)                                                                           \
  do {                                                                                  \
    if ((x) != ONECAT_OK) {                                                             \
      std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__);              \
      std::exit(2);                                                                     \
    }                                                                                   \
  } while (0)

// The call under test runs on a stream of its own, so every copy waits for the device.
template <class T>
T* up(const std::vector<T>& v) {
  T* p = nullptr;
  OK(cudaMalloc(&p, v.size() * sizeof(T)));
  OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  OK(cudaDeviceSynchronize());
  return p;
}

template <class T>
std::vector<T> down(const T* p, size_t n) {
  std::vector<T> v(n);
  OK(cudaDeviceSynchronize());
  OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

std::vector<float> noise(size_t n, float scale, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}

std::vector<half> halves(const std::vector<float>& v) {
  std::vector<half> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
  return h;
}

void run(int seqs, int rank, bool base_fp32, float softcap, bool bench) {
  constexpr int kVocab = 30208, kValid = 30001, kFirst = 60416, kStride = 2 * kVocab;
  const auto base = noise(size_t(seqs) * kStride, 2.0f, 1);
  const auto base16 = halves(base);
  const auto w = halves(noise(size_t(kVocab) * rank, 0.08f, 2));
  const auto lat = halves(noise(size_t(seqs) * rank, 1.0f, 3));
  const auto bias = noise(kVocab, 0.3f, 4);
  constexpr size_t kRoom = 1 << 20;
  OnecatSpecRnnMarkovDesc d{};
  std::vector<void*> held;
  const auto keep = [&](auto* p) { held.push_back(p); return p; };
  if (base_fp32) d.base_logits = keep(up(base)); else d.base_logits = keep(up(base16));
  d.latent_out_fp16 = keep(up(lat));
  d.fold_weight_fp16 = keep(up(w));
  d.fold_bias_fp32 = keep(up(bias));
  d.out_max_vals = keep(up(std::vector<float>(seqs)));
  d.out_max_ids = keep(up(std::vector<int32_t>(seqs)));
  d.workspace = keep(up(std::vector<char>(kRoom)));
  d.workspace_bytes = kRoom;
  d.num_seqs = seqs;
  d.rank_dim = rank;
  d.local_vocab_size = kVocab;
  d.vocab_offset = kFirst;
  d.unpadded_vocab_size = kFirst + kValid;
  d.base_row_stride = kStride;
  d.base_logits_fp32 = base_fp32;
  d.softcap = softcap;
  ST(onecat_spec_markov_vocab_argmax(&d, st));
  const auto vals = down(d.out_max_vals, seqs);
  const auto ids = down(d.out_max_ids, seqs);
  double off = 0;
  int wrong = 0;
  for (int s = 0; s < seqs; ++s) {
    double best = -1e30, taken = -1e30;
    for (int v = 0; v < kValid; ++v) {
      const size_t at = size_t(s) * kStride + v;
      double sum = (base_fp32 ? base[at] : __half2float(base16[at])) + double(bias[v]);
      for (int r = 0; r < rank; ++r) {
        sum += double(__half2float(w[size_t(v) * rank + r])) *
               __half2float(lat[size_t(s) * rank + r]);
      }
      if (softcap > 0) sum = std::tanh(sum / softcap) * softcap;
      best = std::max(best, sum);
      if (kFirst + v == ids[s]) taken = sum;
    }
    off = std::max(off, std::fabs(best - vals[s]));
    // Under a softcap the best ones can be closer than FP32 tells apart.
    wrong += best - taken > 1e-5;
  }
  const bool good = off < 1e-4 && wrong == 0;
  fails += !good;
  std::printf("%s %d sequences, rank %d, %s logits, softcap %g: value off by %.1e, %d wrong\n",
              good ? "ok  " : "FAIL", seqs, rank, base_fp32 ? "FP32" : "FP16", softcap, off, wrong);
  if (bench) {
    const cudaStream_t cs = onecat::detail::unwrap_stream(st);
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) ST(onecat_spec_markov_vocab_argmax(&d, st));
    OK(cudaEventRecord(a, cs));
    for (int i = 0; i < 200; ++i) ST(onecat_spec_markov_vocab_argmax(&d, st));
    OK(cudaEventRecord(b, cs));
    OK(cudaEventSynchronize(b));
    float ms = 0;
    OK(cudaEventElapsedTime(&ms, a, b));
    std::printf("time %d sequences, rank %d: %.1f us\n", seqs, rank, ms * 1e3 / 200);
  }
  for (void* p : held) OK(cudaFree(p));
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess;
  ST(onecat_session_create(0, &sess));
  ST(onecat_stream_create(sess, 0, &st));
  OK(cudaSetDevice(0));
  const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
  for (int seqs : {1, 3, 8}) {
    for (int rank : {128, 256}) run(seqs, rank, false, 0.0f, bench);
    run(seqs, 24, true, 0.0f, false);
    run(seqs, 256, false, 30.0f, false);
  }
  std::puts(fails ? "FAILED" : "PASSED");
  return fails != 0;
}
