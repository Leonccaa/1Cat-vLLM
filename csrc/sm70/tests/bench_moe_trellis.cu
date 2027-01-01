// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — SM70 trellis LatentMoE per-layer microbenchmark.
// Synthetic zero weights with real shapes: H=768, I_loc=1024/rank, E=512, top_k=10.

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {

constexpr int kH = 768;
constexpr int kI = 1024;
constexpr int kE = 512;
constexpr int kTopK = 10;
constexpr int kRates = 5;
constexpr int kSgBits[kRates] = {64, 72, 80, 88, 96};
constexpr int kSgWords[kRates] = {2, 3, 3, 3, 3};

int w1_words_for(int rate) { return (kH * kSgBits[rate] / 32) >> 5; }
int w2_words_for(int rate) { return (kI * kSgBits[rate] / 32 + 11 + 31) / 32; }

float bench_once(OnecatMoeMxfp4LatentDesc* d, int iters) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int i = 0; i < 2; ++i) {
    if (onecat_moe_mxfp4_qpn_latent_forward(d, 0) != ONECAT_OK) {
      std::fprintf(stderr, "forward failed: %s\n", onecat_last_error());
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      return -1.0f;
    }
  }
  cudaDeviceSynchronize();
  cudaEventRecord(a);
  for (int i = 0; i < iters; ++i) {
    if (onecat_moe_mxfp4_qpn_latent_forward(d, 0) != ONECAT_OK) break;
  }
  cudaEventRecord(b);
  cudaEventSynchronize(b);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ms / iters;
}

}  // namespace

int main() {
  const int max_w1_words = w1_words_for(kRates - 1);
  const int max_w2_words = w2_words_for(kRates - 1);
  const size_t w1c = (size_t)kE * kI * max_w1_words * 4;
  const size_t w1s = (size_t)kE * kI * 2;
  const size_t w2c = (size_t)kE * kH * max_w2_words * 4;
  const size_t w2s = (size_t)kE * kH * 2;
  constexpr int kMaxM = 1024;
  const int max_slots = kMaxM * kTopK;

  void *d_w1c, *d_w1s, *d_w2c, *d_w2s, *d_lut, *d_ws, *d_ids, *d_w, *d_x, *d_out;
  cudaMalloc(&d_w1c, w1c);
  cudaMalloc(&d_w1s, w1s);
  cudaMalloc(&d_w2c, w2c);
  cudaMalloc(&d_w2s, w2s);
  cudaMalloc(&d_lut, 8 * 4096 * 2);
  cudaMalloc(&d_ws, 256 << 20);
  cudaMalloc(&d_ids, max_slots * 4);
  cudaMalloc(&d_w, max_slots * 4);
  cudaMalloc(&d_x, (size_t)kMaxM * kH * 2);
  cudaMalloc(&d_out, (size_t)kMaxM * kH * 2);
  cudaMemset(d_w1c, 0, w1c);
  cudaMemset(d_w1s, 0, w1s);
  cudaMemset(d_w2c, 0, w2c);
  cudaMemset(d_w2s, 0, w2s);
  cudaMemset(d_lut, 0, 8 * 4096 * 2);
  cudaMemset(d_x, 0, (size_t)kMaxM * kH * 2);

  std::vector<int> ids(max_slots);
  std::vector<float> ws(max_slots, 0.1f);
  for (int i = 0; i < max_slots; ++i) ids[i] = i % kE;
  cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_w, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice);

  std::printf("SM70 trellis LatentMoE microbench: H=%d I_loc=%d E=%d top_k=%d (1 rank, 28 MoE layers)\n",
              kH, kI, kE, kTopK);
  std::printf("rate   sg   decode_ms/layer  prefill92_ms/layer  prefill1024_ms/layer  prefill1024_tok/s\n");
  for (int rate = 0; rate < kRates; ++rate) {
    OnecatMoeMxfp4LatentDesc d{};
    d.hidden_states = d_x;
    d.w1_qcodes = d_w1c;
    d.w1_qscales = d_w1s;
    d.w2_qcodes = d_w2c;
    d.w2_qscales = d_w2s;
    d.expert_ids = static_cast<const int32_t*>(d_ids);
    d.expert_weights = static_cast<const float*>(d_w);
    d.output = d_out;
    d.workspace = d_ws;
    d.workspace_bytes = 256 << 20;
    d.num_experts = kE;
    d.top_k = kTopK;
    d.hidden_size = kH;
    d.intermediate_size = kI;
    d.clamp_limit = 16.0f;
    d.scale_mode = 2;
    d.trellis_codebooks = d_lut;
    d.trellis_rate_id = rate;
    d.trellis_words_per_sg = kSgWords[rate];
    d.trellis_phase = 0;

    d.num_tokens = 1;
    const float dec = bench_once(&d, 10);
    d.num_tokens = 92;
    const float pre = bench_once(&d, 2);
    d.num_tokens = 1024;
    const float pre1k = bench_once(&d, 2);
    const float tok_s = 1024.0f / (pre1k * 28.0f / 1000.0f);
    std::printf("%d      %d   %8.3f          %8.3f            %8.3f              %8.1f\n",
                rate, kSgBits[rate], dec, pre, pre1k, tok_s);
  }
  return 0;
}
