// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 one-row FP8-QPN8 decode with K shared by 4, 8 or 16 warps:
// the choice by SM count, CTA count and K, and every choice against an FP64
// host reference on the device under test.

#include "kernels/gemm/fp8_qpn8_m1_split_sm75.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

#define CHECK_OK(expr)                                                  \
  do {                                                                  \
    OnecatStatus _st = (expr);                                          \
    if (_st != ONECAT_OK) {                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,     \
                   __LINE__, #expr, int(_st), onecat_last_error());     \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

#define CHECK_CUDA(expr)                                            \
  do {                                                              \
    cudaError_t _e = (expr);                                        \
    if (_e != cudaSuccess) {                                        \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__, \
                   __LINE__, #expr, cudaGetErrorString(_e));        \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

namespace {

int g_failed = 0;
int g_checked = 0;
std::mt19937 g_rng(20261228u);

void expect_warps(int sm_count, int ctas, int k, int want) {
  const int got = onecat::sm75::fp8_qpn8_m1_warps(sm_count, ctas, k);
  ++g_checked;
  if (got != want) {
    ++g_failed;
    std::printf("  [FAIL] warps(sm=%d, ctas=%d, k=%d) = %d, expected %d\n",
                sm_count, ctas, k, got, want);
  }
}

template <typename T>
T* upload(const std::vector<T>& host) {
  T* p = nullptr;
  CHECK_CUDA(cudaMalloc(&p, host.size() * sizeof(T)));
  CHECK_CUDA(cudaMemcpy(p, host.data(), host.size() * sizeof(T),
                        cudaMemcpyHostToDevice));
  return p;
}

float e4m3_value(uint8_t b) {
  const int e = (b >> 3) & 0xF;
  const int m = b & 0x7;
  const float v = (e == 0) ? (m * std::ldexp(1.0f, -9))
                           : ((1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
  return (b & 0x80) ? -v : v;
}

enum class Entry { kGemm, kBias, kFuseSilu, kPush2, kPush4 };

// Scale block along N. Fused SiLU takes the one-row kernel only when half of N
// is a multiple of it.
constexpr int kBlockN = 128;

// One projection of n_out outputs at one row. The relative L2 error of the FP16
// output against the FP64 reference stays at the level of the half2 sums.
void check(OnecatSession sess, Entry entry, int n_out, int k, int block_k) {
  const int n = entry == Entry::kFuseSilu ? 2 * n_out : n_out;
  const int push_world = entry == Entry::kPush2   ? 2
                         : entry == Entry::kPush4 ? 4
                                                  : 0;
  std::uniform_int_distribution<int> mant(0, 7), exp(3, 7), sign(0, 1);
  std::uniform_real_distribution<float> sc(0.5f, 1.5f), act(-1.0f, 1.0f);
  std::vector<uint8_t> codes(static_cast<size_t>(n) * k);
  for (auto& b : codes) {
    b = static_cast<uint8_t>((sign(g_rng) << 7) | (exp(g_rng) << 3) |
                             mant(g_rng));
  }
  const int k_blocks = (k + block_k - 1) / block_k;
  std::vector<float> scales(static_cast<size_t>((n + kBlockN - 1) / kBlockN) *
                            k_blocks);
  for (auto& s : scales) s = sc(g_rng);
  std::vector<half> x(k), bias(n_out);
  for (auto& v : x) v = __float2half(act(g_rng));
  for (auto& v : bias) v = __float2half(act(g_rng));

  std::vector<double> full(n);
  for (int c = 0; c < n; ++c) {
    double s = 0.0;
    for (int j = 0; j < k; ++j) {
      s += static_cast<double>(
               e4m3_value(codes[static_cast<size_t>(c) * k + j])) *
           scales[static_cast<size_t>(c / kBlockN) * k_blocks + j / block_k] *
           __half2float(x[j]);
    }
    full[c] = s;
  }
  std::vector<double> ref(n_out);
  for (int c = 0; c < n_out; ++c) {
    ref[c] = full[c];
    if (entry == Entry::kBias) ref[c] += __half2float(bias[c]);
    if (entry == Entry::kFuseSilu) {
      ref[c] = full[c] / (1.0 + std::exp(-full[c])) * full[n_out + c];
    }
  }

  uint8_t* d_raw = upload(codes);
  uint8_t* d_codes = nullptr;
  CHECK_CUDA(cudaMalloc(&d_codes, codes.size()));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_raw, d_codes, 1, n, k,
                                       OnecatStream{nullptr}));
  float* d_scales = upload(scales);
  half* d_x = upload(x);
  half* d_bias = upload(bias);
  half* d_out = upload(std::vector<half>(n_out, __float2half(NAN)));
  std::vector<float> ws(1u << 22);
  float* d_ws = upload(ws);
  if (entry == Entry::kGemm || entry == Entry::kBias) {
    OnecatGemmFp8Desc d{};
    d.input = d_x;
    d.weight_codes = d_codes;
    d.weight_scales = d_scales;
    d.bias = entry == Entry::kBias ? d_bias : nullptr;
    d.output = d_out;
    d.workspace = d_ws;
    d.workspace_bytes = ws.size() * sizeof(float);
    d.m = 1;
    d.n = n;
    d.k = k;
    d.block_n = kBlockN;
    d.block_k = block_k;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    CHECK_OK(onecat_gemm_fp8(sess, &d, OnecatStream{nullptr}));
  } else {
    const void* w_codes[1] = {d_codes};
    const void* w_scales[1] = {d_scales};
    void* outputs[1] = {d_out};
    const int32_t w_n[1] = {n};
    const int32_t out_n[1] = {n_out};
    OnecatDenseLinearExDesc d{};
    d.a_fp16 = d_x;
    d.w_codes = w_codes;
    d.w_scales = w_scales;
    d.outputs = outputs;
    d.w_n_list = w_n;
    d.out_n_list = out_n;
    // The fused kernel needs no workspace and the route through a separate SiLU
    // fails without one: a SiLU run without it took the fused kernel.
    d.workspace = push_world == 0 ? nullptr : d_ws;
    d.workspace_bytes = push_world == 0 ? 0 : ws.size() * sizeof(float);
    d.num_weights = 1;
    d.num_outs = 1;
    d.m = 1;
    d.k = k;
    d.block_n = kBlockN;
    d.block_k = block_k;
    d.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    d.fuse_silu_mul = push_world == 0;
    // The peer mailboxes of a direct push: two slots per peer and the
    // generation.
    std::vector<half*> slots;
    uint32_t* d_gen = upload(std::vector<uint32_t>(1, 0u));
    if (push_world != 0) {
      const int peers = push_world - 1;
      for (int i = 0; i < 2 * peers; ++i) {
        slots.push_back(upload(std::vector<half>(n, __float2half(NAN))));
      }
      d.push_world_size = push_world;
      d.slot0_peer0 = slots[0];
      d.slot1_peer0 = slots[1];
      if (peers == 3) {
        d.slot0_peer1 = slots[2];
        d.slot1_peer1 = slots[3];
        d.slot0_peer2 = slots[4];
        d.slot1_peer2 = slots[5];
      }
      d.push_gen = d_gen;
    }
    CHECK_OK(onecat_dense_linear_ex(sess, &d, OnecatStream{nullptr}));
    if (push_world != 0) {
      // Generation 0 writes slot 1 of every peer: the output, the sentinel
      // pattern escaped.
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<uint16_t> local(n), sent(n);
      CHECK_CUDA(cudaMemcpy(local.data(), d_out, n * sizeof(half),
                            cudaMemcpyDeviceToHost));
      for (uint16_t& v : local) v = v == 0x7F7Fu ? 0x7E00u : v;
      for (size_t i = 1; i < slots.size(); i += 2) {
        CHECK_CUDA(cudaMemcpy(sent.data(), slots[i], n * sizeof(half),
                              cudaMemcpyDeviceToHost));
        ++g_checked;
        if (sent != local) {
          ++g_failed;
          std::printf("  [FAIL] push%d peer %zu n=%d k=%d: mailbox differs\n",
                      push_world, i / 2, n, k);
        }
      }
    }
    for (half* slot : slots) CHECK_CUDA(cudaFree(slot));
    CHECK_CUDA(cudaFree(d_gen));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<half> got(n_out);
  CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half),
                        cudaMemcpyDeviceToHost));
  double error = 0.0, norm = 0.0;
  for (int c = 0; c < n_out; ++c) {
    const double diff = __half2float(got[c]) - ref[c];
    error += diff * diff;
    norm += ref[c] * ref[c];
  }
  const double rel = std::sqrt(error / norm);
  ++g_checked;
  if (!(rel <= 2e-3)) ++g_failed;
  static const char* const names[] = {"gemm", "bias", "silu", "push2", "push4"};
  std::printf("  [%s] %s n_out=%d k=%d block_k=%d: relative L2 %.2e\n",
              rel <= 2e-3 ? "OK" : "FAIL", names[static_cast<int>(entry)],
              n_out, k, block_k, rel);
  CHECK_CUDA(cudaFree(d_raw));
  CHECK_CUDA(cudaFree(d_codes));
  CHECK_CUDA(cudaFree(d_scales));
  CHECK_CUDA(cudaFree(d_x));
  CHECK_CUDA(cudaFree(d_bias));
  CHECK_CUDA(cudaFree(d_out));
  CHECK_CUDA(cudaFree(d_ws));
}

}  // namespace

int main() {
  // 16 warps up to one CTA per SM, 8 up to two, else 4; with 8 or 16 warps
  // two K tiles per warp.
  for (int sm : {34, 72}) {
    expect_warps(sm, 1, 5120, 16);
    expect_warps(sm, sm, 5120, 16);
    expect_warps(sm, sm + 1, 5120, 8);
    expect_warps(sm, 2 * sm, 5120, 8);
    expect_warps(sm, 2 * sm + 1, 5120, 4);
    expect_warps(sm, 8 * sm, 5120, 4);       // one full wave
    expect_warps(sm, 8 * sm + 1, 5120, 8);   // short last wave
    expect_warps(sm, 11 * sm, 5120, 8);      // its longest
    expect_warps(sm, 11 * sm + 1, 5120, 4);
    expect_warps(sm, 16 * sm + 1, 2048, 8);  // after two full waves
    expect_warps(sm, 16 * sm + 1, 1984, 4);  // short K for two full waves
    expect_warps(sm, 56 * sm + 1, 2048, 8);  // after seven
    expect_warps(sm, 8 * sm + 1, 1536, 8);
    expect_warps(sm, 8 * sm + 1, 1472, 4);   // short K
    expect_warps(sm, sm, 2048, 16);  // 32 K tiles
    expect_warps(sm, sm, 1984, 8);
    expect_warps(sm, sm, 1024, 8);
    expect_warps(sm, sm, 960, 4);
    expect_warps(sm, sm, 64, 4);
  }

  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  const int sm = prop.multiProcessorCount;
  // CTAs on both sides of every boundary of this device.
  for (int ctas : {4, sm, sm + 1, 2 * sm, 2 * sm + 1, 8 * sm + 8}) {
    for (int k : {1024, 4096}) {
      check(sess, Entry::kGemm, 8 * ctas, k, 128);
    }
    check(sess, Entry::kGemm, 8 * ctas, 4096, 64);
    check(sess, Entry::kBias, 8 * ctas, 4096, 128);
    check(sess, Entry::kPush2, 8 * ctas, 4096, 128);
    check(sess, Entry::kPush4, 8 * ctas, 4096, 128);
  }
  // The short last wave at the shortest K that splits it.
  for (int k : {1536, 1984}) {
    check(sess, Entry::kGemm, 8 * (8 * sm + 8), k, 128);
  }
  // Fused SiLU takes this kernel for half_n in multiples of kBlockN, so for
  // CTA counts in multiples of kBlockN / 8: one and two CTAs per SM, more, and
  // the short last wave.
  constexpr int kStep = kBlockN / 8;
  std::set<int> silu_warps;
  for (int ctas : {sm / kStep * kStep, (sm / kStep + 1) * kStep,
                   2 * sm / kStep * kStep, (2 * sm / kStep + 1) * kStep,
                   (8 * sm / kStep + 1) * kStep}) {
    if (ctas == 0) continue;  // fewer SMs than the step
    silu_warps.insert(onecat::sm75::fp8_qpn8_m1_warps(sm, ctas, 4096));
    for (int block_k : {128, 64}) {
      check(sess, Entry::kFuseSilu, 8 * ctas, 4096, block_k);
    }
  }
  const std::set<int> all_warps =
      sm >= kStep ? std::set<int>{4, 8, 16} : std::set<int>{4, 8};
  ++g_checked;
  if (silu_warps != all_warps) {
    ++g_failed;
    std::printf("  [FAIL] the fused SiLU shapes miss a warp count\n");
  }
  onecat_session_destroy(sess);
  std::printf("test_fp8_gemv_m1_split: %d checks, %d failed\n", g_checked,
              g_failed);
  return g_failed == 0 ? 0 : 1;
}
