// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM86 Native Kernel Numerical Parity & Bandwidth Roofline CTest.

#include "onecat/ops_attention.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

#define CHECK_OK(expr)                                                    \
  do {                                                                    \
    OnecatStatus _st = (expr);                                            \
    if (_st != ONECAT_OK) {                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,       \
                   __LINE__, #expr, int(_st), onecat_last_error()); \
      std::exit(1);                                                       \
    }                                                                     \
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

static uint8_t f32_to_fp8_e4m3(float x) {
  // Exact simple encoder for small test values (powers/halves in [-8, 8])
  if (x == 0.0f) return 0;
  uint8_t s = (x < 0.0f) ? 0x80u : 0u;
  float ax = std::fabs(x);
  int exp = 0;
  float m = std::frexp(ax, &exp);  // ax = m * 2^exp, m in [0.5, 1)
  int e_bias = (exp - 1) + 7;
  if (e_bias <= 0) return 0;
  if (e_bias > 14) e_bias = 14;
  int mant = static_cast<int>(std::round((m * 2.0f - 1.0f) * 8.0f));
  if (mant >= 8) {
    mant = 0;
    e_bias++;
  }
  return static_cast<uint8_t>(s | ((e_bias & 0xF) << 3) | (mant & 0x7));
}

static float fp8_e4m3_ref(uint8_t b) {
  int s = (b >> 7) & 1;
  int e = (b >> 3) & 0xF;
  int m = b & 0x7;
  float val = (e == 0) ? (m * std::ldexp(1.0f, -9))
                       : ((1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
  return s ? -val : val;
}

static void test_backend_info() {
  OnecatBackendInfo bi{};
  CHECK_OK(onecat_query_backend_info(&bi));
  if (bi.min_sm != 86 || bi.max_sm != 86 ||
      std::strcmp(bi.arch_name, "sm86") != 0 ||
      (bi.caps_mask & ONECAT_CAP_BF16_NATIVE) == 0) {
    std::fprintf(stderr, "Unexpected backend info: arch=%s sm=%d..%d caps=%llu\n",
                 bi.arch_name, bi.min_sm, bi.max_sm,
                 static_cast<unsigned long long>(bi.caps_mask));
    std::exit(1);
  }
  std::printf("[PASS] backend_info: arch=%s lib=%s abi=%u\n", bi.arch_name,
              bi.backend_lib, bi.abi_version);
}

static void test_fp8_gemm_and_roofline(OnecatSession sess, OnecatStream stream) {
  // 1. Numerical parity on M=8, N=256, K=512
  const int M = 8, N = 256, K = 512;
  const int bn = 128, bk = 128;
  std::vector<__half> h_a(M * K);
  std::vector<uint8_t> h_w(N * K);
  std::vector<float> h_s((N / bn) * (K / bk));
  for (int i = 0; i < M * K; ++i)
    h_a[i] = __float2half(((i * 37 % 19) - 9) * 0.05f);
  for (int i = 0; i < N * K; ++i)
    h_w[i] = f32_to_fp8_e4m3((((i * 13 % 11) - 5) * 0.25f));
  for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = 0.5f + 0.1f * (i % 5);

  std::vector<float> ref(M * N, 0.0f);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        float sc = h_s[(n / bn) * (K / bk) + (k / bk)];
        acc += __half2float(h_a[m * K + k]) * fp8_e4m3_ref(h_w[n * K + k]) * sc;
      }
      ref[m * N + n] = acc;
    }

  void *d_a, *d_wraw, *d_wqpn, *d_s, *d_out, *d_ws;
  CHECK_CUDA(cudaMalloc(&d_a, M * K * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_wraw, N * K));
  CHECK_CUDA(cudaMalloc(&d_wqpn, N * K));
  CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, M * N * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_ws, 16 * 1024 * 1024));
  CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_wraw, h_w.data(), N * K, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));

  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_wraw, d_wqpn, 1, N, K, stream));
  OnecatGemmFp8Desc gd{};
  gd.input = d_a;
  gd.weight_codes = d_wqpn;
  gd.weight_scales = d_s;
  gd.output = d_out;
  gd.workspace = d_ws;
  gd.workspace_bytes = 16 * 1024 * 1024;
  gd.m = M;
  gd.n = N;
  gd.k = K;
  gd.block_n = bn;
  gd.block_k = bk;
  gd.layout = ONECAT_LAYOUT_FP8_QPN8;
  CHECK_OK(onecat_gemm_fp8(sess, &gd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> h_out(M * N);
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int i = 0; i < M * N; ++i) {
    max_err = std::fmax(max_err, std::fabs(__half2float(h_out[i]) - ref[i]));
  }
  if (max_err > 5e-2f) {
    std::fprintf(stderr, "FP8 QPN8 parity FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] fp8_qpn8 M=%d N=%d K=%d max_err=%.5f\n", M, N, K, max_err);

  // 2. Bandwidth roofline microbench: M=1, N=17408, K=5120 (89 MB weight)
  const int BN = 17408, BK = 5120;
  void *ba, *bw, *bs, *bo;
  CHECK_CUDA(cudaMalloc(&ba, BK * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&bw, size_t(BN) * BK));
  CHECK_CUDA(cudaMalloc(&bs, size_t(BN / 128) * (BK / 128) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&bo, BN * sizeof(__half)));
  CHECK_CUDA(cudaMemset(ba, 0, BK * sizeof(__half)));
  CHECK_CUDA(cudaMemset(bw, 0, size_t(BN) * BK));
  CHECK_CUDA(cudaMemset(bs, 0, size_t(BN / 128) * (BK / 128) * sizeof(float)));
  OnecatGemmFp8Desc bd{};
  bd.input = ba;
  bd.weight_codes = bw;
  bd.weight_scales = bs;
  bd.output = bo;
  bd.workspace = d_ws;
  bd.workspace_bytes = 16 * 1024 * 1024;
  bd.m = 1;
  bd.n = BN;
  bd.k = BK;
  bd.block_n = 128;
  bd.block_k = 128;
  bd.layout = ONECAT_LAYOUT_FP8_QPN8;
  for (int i = 0; i < 10; ++i) CHECK_OK(onecat_gemm_fp8(sess, &bd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) CHECK_OK(onecat_gemm_fp8(sess, &bd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  double gb_s = (double(BN) * BK * 100.0) / (ms * 1e6);
  std::printf("[BENCH] FP8 QPN8 M=1 (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 936 GB/s)\n",
              ms / 100.0f, gb_s, 100.0 * gb_s / 936.0);

  
  cudaFree(ba); cudaFree(bw); cudaFree(bs); cudaFree(bo);
  cudaFree(d_a); cudaFree(d_wraw); cudaFree(d_wqpn); cudaFree(d_s); cudaFree(d_out); cudaFree(d_ws);
}

static void test_nvfp4_and_roofline(OnecatSession sess, OnecatStream stream) {
  // 1. Parity M=8, N=256, K=512
  const int M = 8, N = 256, K = 512;
  std::vector<__half> h_a(M * K);
  std::vector<uint8_t> h_c(N * (K / 2));
  std::vector<uint8_t> h_s(N * (K / 16));
  for (int i = 0; i < M * K; ++i) h_a[i] = __float2half(((i * 17 % 11) - 5) * 0.1f);
  for (size_t i = 0; i < h_c.size(); ++i) h_c[i] = static_cast<uint8_t>(((i * 7) & 0xF) | (((i * 11) & 0xF) << 4));
  for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = f32_to_fp8_e4m3(0.5f + 0.25f * (i % 4));

  void *d_a, *d_craw, *d_sraw, *d_cqpn, *d_sqpn, *d_fp16, *d_out, *d_ref, *d_ws;
  CHECK_CUDA(cudaMalloc(&d_a, M * K * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_craw, h_c.size()));
  CHECK_CUDA(cudaMalloc(&d_sraw, h_s.size()));
  CHECK_CUDA(cudaMalloc(&d_cqpn, h_c.size()));
  CHECK_CUDA(cudaMalloc(&d_sqpn, h_s.size()));
  CHECK_CUDA(cudaMalloc(&d_fp16, N * K * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_out, M * N * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_ref, M * N * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_ws, 16 * 1024 * 1024));
  CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_craw, h_c.data(), h_c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sraw, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));

  CHECK_OK(onecat_repack_nvfp4_to_qpn2(sess, d_craw, d_sraw, d_cqpn, d_sqpn, N, K, stream));
  OnecatDequantNvfp4Desc dq{};
  dq.weight_codes = d_cqpn;
  dq.weight_scales = d_sqpn;
  dq.out_fp16 = d_fp16;
  dq.global_scale = 0.25f;
  dq.n = N;
  dq.k = K;
  dq.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  CHECK_OK(onecat_dequant_nvfp4_to_fp16(sess, &dq, stream));

  OnecatGemmFp16Desc fg{};
  fg.a = d_a; fg.b = d_fp16; fg.c = d_ref; fg.m = M; fg.n = N; fg.k = K;
  fg.alpha = 1.0f; fg.beta = 0.0f; fg.accumulate_fp32 = true;
  CHECK_OK(onecat_gemm_fp16(sess, &fg, stream));

  OnecatNvfp4Qpn2ExDesc nd{};
  nd.a_fp16 = d_a; nd.w_codes = d_cqpn; nd.w_scales = d_sqpn;
  nd.global_scale = 0.25f; nd.out_fp16 = d_out;
  nd.workspace = d_ws; nd.workspace_bytes = 16 * 1024 * 1024;
  nd.m = M; nd.n = N; nd.k = K; nd.fuse_silu_mul = false;
  CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &nd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> ho(M * N), hr(M * N);
  CHECK_CUDA(cudaMemcpy(ho.data(), d_out, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(hr.data(), d_ref, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int i = 0; i < M * N; ++i)
    max_err = std::fmax(max_err, std::fabs(__half2float(ho[i]) - __half2float(hr[i])));
  if (max_err > 5e-2f) {
    std::fprintf(stderr, "NVFP4 QPN2 parity FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] nvfp4_qpn2 M=%d N=%d K=%d max_err=%.5f\n", M, N, K, max_err);

  // 2. Bandwidth roofline: M=1, N=17408, K=5120 (50.1 MB weight+scales)
  const int BN = 17408, BK = 5120;
  void *ba, *bc, *bs, *bo;
  const size_t cbytes = size_t(BN) * (BK / 2);
  const size_t sbytes = size_t(BN) * (BK / 16);
  CHECK_CUDA(cudaMalloc(&ba, BK * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&bc, cbytes));
  CHECK_CUDA(cudaMalloc(&bs, sbytes));
  CHECK_CUDA(cudaMalloc(&bo, BN * sizeof(__half)));
  CHECK_CUDA(cudaMemset(ba, 0, BK * sizeof(__half)));
  CHECK_CUDA(cudaMemset(bc, 0, cbytes));
  CHECK_CUDA(cudaMemset(bs, 0, sbytes));
  OnecatNvfp4Qpn2ExDesc bnd{};
  bnd.a_fp16 = ba; bnd.w_codes = bc; bnd.w_scales = bs;
  bnd.global_scale = 1.0f; bnd.out_fp16 = bo;
  bnd.workspace = d_ws; bnd.workspace_bytes = 16 * 1024 * 1024;
  bnd.m = 1; bnd.n = BN; bnd.k = BK;
  for (int i = 0; i < 10; ++i) CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &bnd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &bnd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  double gb_s = (double(cbytes + sbytes) * 100.0) / (ms * 1e6);
  std::printf("[BENCH] NVFP4 QPN2 M=1 (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 936 GB/s)\n",
              ms / 100.0f, gb_s, 100.0 * gb_s / 936.0);

  
  cudaFree(ba); cudaFree(bc); cudaFree(bs); cudaFree(bo);
  cudaFree(d_a); cudaFree(d_craw); cudaFree(d_sraw); cudaFree(d_cqpn);
  cudaFree(d_sqpn); cudaFree(d_fp16); cudaFree(d_out); cudaFree(d_ref); cudaFree(d_ws);
}

static void test_paged_attn(OnecatSession sess, OnecatStream stream) {
  // Verify FlashAttention-2 m16n8k16 Prefill (q_len=32, D=256) vs CPU reference
  const int S = 1, Q = 32, Hq = 4, Hkv = 2, D = 256, BS = 16, NB = 4;
  std::vector<__half> hq(Q * Hq * D), hk(NB * BS * Hkv * D), hv(NB * BS * Hkv * D);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(((i * 19 % 13) - 6) * 0.1f);
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = __float2half(((i * 23 % 11) - 5) * 0.1f);
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = __float2half(((i * 29 % 17) - 8) * 0.1f);
  std::vector<int32_t> bt = {0, 1, 2, 3}, sl = {32}, qsl = {0, 32};

  void *dq, *dk, *dv, *dout, *dws;
  int32_t *dbt, *dsl, *dqsl;
  CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
  CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
  CHECK_CUDA(cudaMalloc(&dout, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dws, 4 * 1024 * 1024));
  CHECK_CUDA(cudaMalloc(&dbt, bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&dsl, sl.size() * 4));
  CHECK_CUDA(cudaMalloc(&dqsl, qsl.size() * 4));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dbt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsl, sl.data(), sl.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqsl, qsl.data(), qsl.size() * 4, cudaMemcpyHostToDevice));

  const float scale = 1.0f / std::sqrt(float(D));
  OnecatPagedAttnDesc ad{};
  ad.q = dq; ad.k_cache = dk; ad.v_cache = dv;
  ad.block_table = dbt; ad.seq_lens = dsl; ad.query_start_loc = dqsl;
  ad.output = dout; ad.workspace = dws; ad.workspace_bytes = 4 * 1024 * 1024;
  ad.num_seqs = S; ad.num_tokens = Q; ad.max_q_len = Q; ad.max_kv_len = Q;
  ad.max_blocks_per_seq = NB; ad.num_q_heads = Hq; ad.num_kv_heads = Hkv;
  ad.head_dim = D; ad.block_size = BS; ad.softmax_scale = scale;
  ad.kv_codec = ONECAT_KV_FP16; ad.is_causal = true;
  CHECK_OK(onecat_paged_attention(sess, &ad, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> ho(hq.size());
  CHECK_CUDA(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int t = 0; t < Q; ++t) {
    for (int h = 0; h < Hq; ++h) {
      int kvh = h / (Hq / Hkv);
      std::vector<float> sc(t + 1);
      float mx = -1e30f;
      for (int p = 0; p <= t; ++p) {
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
          dot += __half2float(hq[(t * Hq + h) * D + d]) *
                 __half2float(hk[(p * Hkv + kvh) * D + d]);
        }
        sc[p] = dot * scale;
        mx = std::fmax(mx, sc[p]);
      }
      float sm = 0.0f;
      for (int p = 0; p <= t; ++p) { sc[p] = std::exp(sc[p] - mx); sm += sc[p]; }
      for (int d = 0; d < D; ++d) {
        float ref = 0.0f;
        for (int p = 0; p <= t; ++p) {
          ref += (sc[p] / sm) * __half2float(hv[(p * Hkv + kvh) * D + d]);
        }
        max_err = std::fmax(max_err, std::fabs(__half2float(ho[(t * Hq + h) * D + d]) - ref));
      }
    }
  }
  if (max_err > 1e-2f) {
    std::fprintf(stderr, "PagedAttn Flash Prefill D256 FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] paged_attn flash_prefill m16n8k16 D=256 Q=32 max_err=%.5f\n", max_err);

  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dws);
  cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl);
}

static void test_gqa_splitk_decode_parity_and_roofline(OnecatSession sess,
                                                       OnecatStream stream) {
  constexpr int BS = 16;
  auto check_case = [&](bool is_qsa, int D, int Hq, int Hkv, int kv_len,
                        int swa, int max_dense) {
    const int NB = (kv_len + BS - 1) / BS;
    const int M = 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<__half> hq(M * Hq * D), hg(M * Hq * D);
    std::vector<__half> hk(NB * BS * Hkv * D), hv(NB * BS * Hkv * D);
    for (size_t i = 0; i < hq.size(); ++i) {
      hq[i] = __float2half(0.25f * std::sin(static_cast<float>(i) * 0.013f));
      hg[i] = __float2half(0.4f * std::cos(static_cast<float>(i) * 0.017f));
    }
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = __float2half(0.25f * std::cos(static_cast<float>(i) * 0.011f));
      hv[i] = __float2half(0.25f * std::sin(static_cast<float>(i) * 0.019f));
    }
    std::vector<int32_t> hbt(NB);
    for (int i = 0; i < NB; ++i) hbt[i] = NB - 1 - i;
    int32_t hsl[1] = {kv_len};
    int32_t hqsl_m5[2] = {0, M};
    int32_t hqsl_m1[2] = {0, 1};
    std::vector<int32_t> ht2s(M, 0), hpos(M);
    for (int t = 0; t < M; ++t) hpos[t] = kv_len - M + t;

    __half *dq = nullptr, *dg = nullptr, *dk = nullptr, *dv = nullptr;
    __half *dout5 = nullptr, *dout1 = nullptr;
    void* dws = nullptr;
    int32_t *dbt = nullptr, *dsl = nullptr, *dqsl5 = nullptr, *dqsl1 = nullptr;
    int32_t *dt2s = nullptr, *dpos = nullptr;
    const size_t ws_bytes = 32 * 1024 * 1024;
    CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&dg, hg.size() * 2));
    CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
    CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout5, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout1, Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
    CHECK_CUDA(cudaMalloc(&dbt, NB * 4));
    CHECK_CUDA(cudaMalloc(&dsl, 4));
    CHECK_CUDA(cudaMalloc(&dqsl5, 8));
    CHECK_CUDA(cudaMalloc(&dqsl1, 8));
    CHECK_CUDA(cudaMalloc(&dt2s, M * 4));
    CHECK_CUDA(cudaMalloc(&dpos, M * 4));
    CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dbt, hbt.data(), NB * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsl, hsl, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl5, hqsl_m5, 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl1, hqsl_m1, 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dt2s, ht2s.data(), M * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dpos, hpos.data(), M * 4, cudaMemcpyHostToDevice));

    if (is_qsa) {
      OnecatQsaDenseDecodeDesc d5{};
      d5.q = dq; d5.k_cache = dk; d5.v_cache = dv; d5.block_table = dbt;
      d5.token_to_seq = dt2s; d5.seq_lens = dsl; d5.query_positions = dpos;
      d5.q_gate = dg; d5.output = dout5; d5.workspace = dws;
      d5.workspace_bytes = ws_bytes; d5.num_seqs = 1; d5.num_tokens = M;
      d5.max_blocks_per_seq = NB; d5.num_q_heads = Hq; d5.num_kv_heads = Hkv;
      d5.block_size = BS; d5.softmax_scale = scale; d5.max_dense_kv_len = max_dense;
      CHECK_OK(onecat_qsa_dense_decode_g4_m8_fp16(&d5, stream));
      OnecatQsaDenseDecodeDesc d1 = d5;
      d1.q = dq + (M - 1) * Hq * D; d1.q_gate = dg + (M - 1) * Hq * D;
      d1.output = dout1; d1.num_tokens = 1; d1.query_positions = dpos + (M - 1);
      CHECK_OK(onecat_qsa_dense_decode_g4_m8_fp16(&d1, stream));
    } else {
      OnecatPagedAttnDesc d5{};
      d5.q = dq; d5.k_cache = dk; d5.v_cache = dv; d5.block_table = dbt;
      d5.seq_lens = dsl; d5.query_start_loc = dqsl5; d5.output = dout5;
      d5.workspace = dws; d5.workspace_bytes = ws_bytes; d5.num_seqs = 1;
      d5.num_tokens = M; d5.max_q_len = M; d5.max_kv_len = 262144;
      d5.max_blocks_per_seq = NB; d5.num_q_heads = Hq; d5.num_kv_heads = Hkv;
      d5.head_dim = D; d5.block_size = BS; d5.sliding_window = swa;
      d5.softmax_scale = scale; d5.kv_codec = ONECAT_KV_FP16; d5.is_causal = true;
      CHECK_OK(onecat_paged_attention_gated_fp16(sess, &d5, dg, stream));
      OnecatPagedAttnDesc d1 = d5;
      d1.q = dq + (M - 1) * Hq * D; d1.output = dout1; d1.num_tokens = 1;
      d1.max_q_len = 1; d1.query_start_loc = dqsl1;
      CHECK_OK(onecat_paged_attention_gated_fp16(sess, &d1, dg + (M - 1) * Hq * D, stream));
    }
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<__half> ho5(hq.size()), ho1(Hq * D);
    CHECK_CUDA(cudaMemcpy(ho5.data(), dout5, ho5.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho1.data(), dout1, ho1.size() * 2, cudaMemcpyDeviceToHost));
    int bit_diffs = 0;
    for (int i = 0; i < Hq * D; ++i) {
      uint16_t a, b;
      std::memcpy(&a, &ho5[(M - 1) * Hq * D + i], 2);
      std::memcpy(&b, &ho1[i], 2);
      if (a != b) ++bit_diffs;
    }
    float max_err = 0.0f;
    const int t = M - 1;
    const int k_start = (swa > 0 && kv_len > swa) ? (kv_len - swa) : 0;
    for (int h = 0; h < Hq; ++h) {
      const int kvh = h / (Hq / Hkv);
      std::vector<float> sc(kv_len - k_start);
      float mx = -1e30f;
      for (int p = k_start; p < kv_len; ++p) {
        const int blk = hbt[p / BS], boff = p % BS;
        const size_t base = ((static_cast<size_t>(blk) * BS + boff) * Hkv + kvh) * D;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
          dot += __half2float(hq[(t * Hq + h) * D + d]) * __half2float(hk[base + d]);
        }
        sc[p - k_start] = dot * scale;
        mx = std::fmax(mx, sc[p - k_start]);
      }
      float sm = 0.0f;
      for (float& x : sc) { x = std::exp(x - mx); sm += x; }
      for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (int p = k_start; p < kv_len; ++p) {
          const int blk = hbt[p / BS], boff = p % BS;
          const size_t base = ((static_cast<size_t>(blk) * BS + boff) * Hkv + kvh) * D;
          acc += (sc[p - k_start] / sm) * __half2float(hv[base + d]);
        }
        const float gval = __half2float(hg[(t * Hq + h) * D + d]);
        const float ref = acc / (1.0f + std::exp(-gval));
        max_err = std::fmax(max_err, std::fabs(__half2float(ho1[h * D + d]) - ref));
      }
    }
    if (bit_diffs != 0 || max_err > 2e-3f) {
      std::fprintf(stderr, "GQA SplitK FAIL (qsa=%d D=%d G=%d kv=%d swa=%d): bit_diffs=%d max_err=%f\n",
                   is_qsa ? 1 : 0, D, Hq / Hkv, kv_len, swa, bit_diffs, max_err);
      std::exit(1);
    }
    std::printf("[PASS] gqa_splitk_decode qsa=%d D=%d Hq=%d Hkv=%d kv=%d swa=%d bit_diffs=0 max_err=%.5f\n",
                is_qsa ? 1 : 0, D, Hq, Hkv, kv_len, swa, max_err);
    cudaFree(dq); cudaFree(dg); cudaFree(dk); cudaFree(dv);
    cudaFree(dout5); cudaFree(dout1); cudaFree(dws);
    cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl5); cudaFree(dqsl1);
    cudaFree(dt2s); cudaFree(dpos);
  };
  check_case(true, 256, 8, 1, 64, 0, 0);
  check_case(true, 256, 8, 1, 257, 0, 0);
  check_case(true, 256, 8, 1, 2049, 0, 0);
  check_case(false, 256, 12, 2, 2049, 0, 0);
  check_case(false, 128, 16, 1, 2049, 512, 0);
  check_case(false, 128, 16, 1, 4097, 0, 0);

  // 2. 256K Roofline Bandwidth Benchmark (Qwen3.5 D256 G8, Qwen3.8 D256 G6, Muse D128 G16)
  auto bench_256k = [&](bool is_qsa, const char* tag, int D, int Hq, int Hkv) {
    constexpr int KV = 262144;
    const int NB = KV / BS;
    const size_t kv_bytes = static_cast<size_t>(KV) * Hkv * D * 2;
    const size_t ws_bytes = 32 * 1024 * 1024;
    __half *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    void* dws = nullptr;
    int32_t *dbt = nullptr, *dsl = nullptr, *dqsl = nullptr, *dt2s = nullptr, *dpos = nullptr;
    CHECK_CUDA(cudaMalloc(&dq, Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&dk, kv_bytes));
    CHECK_CUDA(cudaMalloc(&dv, kv_bytes));
    CHECK_CUDA(cudaMalloc(&dout, Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
    CHECK_CUDA(cudaMalloc(&dbt, NB * 4));
    CHECK_CUDA(cudaMalloc(&dsl, 4));
    CHECK_CUDA(cudaMalloc(&dqsl, 8));
    CHECK_CUDA(cudaMalloc(&dt2s, 4));
    CHECK_CUDA(cudaMalloc(&dpos, 4));
    CHECK_CUDA(cudaMemset(dq, 0, Hq * D * 2));
    CHECK_CUDA(cudaMemset(dk, 0, kv_bytes));
    CHECK_CUDA(cudaMemset(dv, 0, kv_bytes));
    std::vector<int32_t> hbt(NB);
    for (int i = 0; i < NB; ++i) hbt[i] = i;
    int32_t hsl[1] = {KV}, hqsl[2] = {0, 1}, ht2s[1] = {0}, hpos[1] = {KV - 1};
    CHECK_CUDA(cudaMemcpy(dbt, hbt.data(), NB * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsl, hsl, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl, hqsl, 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dt2s, ht2s, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dpos, hpos, 4, cudaMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto run_once = [&]() {
      if (is_qsa) {
        OnecatQsaDenseDecodeDesc d{};
        d.q = dq; d.k_cache = dk; d.v_cache = dv; d.block_table = dbt;
        d.token_to_seq = dt2s; d.seq_lens = dsl; d.query_positions = dpos;
        d.output = dout; d.workspace = dws; d.workspace_bytes = ws_bytes;
        d.num_seqs = 1; d.num_tokens = 1; d.max_blocks_per_seq = NB;
        d.num_q_heads = Hq; d.num_kv_heads = Hkv; d.block_size = BS;
        d.softmax_scale = scale; d.max_dense_kv_len = 0;
        CHECK_OK(onecat_qsa_dense_decode_g4_m8_fp16(&d, stream));
      } else {
        OnecatPagedAttnDesc d{};
        d.q = dq; d.k_cache = dk; d.v_cache = dv; d.block_table = dbt;
        d.seq_lens = dsl; d.query_start_loc = dqsl; d.output = dout;
        d.workspace = dws; d.workspace_bytes = ws_bytes; d.num_seqs = 1;
        d.num_tokens = 1; d.max_q_len = 1; d.max_kv_len = KV;
        d.max_blocks_per_seq = NB; d.num_q_heads = Hq; d.num_kv_heads = Hkv;
        d.head_dim = D; d.block_size = BS; d.sliding_window = 0;
        d.softmax_scale = scale; d.kv_codec = ONECAT_KV_FP16; d.is_causal = true;
        CHECK_OK(onecat_paged_attention(sess, &d, stream));
      }
    };
    for (int i = 0; i < 3; ++i) run_once();
    CHECK_OK(onecat_stream_sync(stream));
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 10;
    for (int i = 0; i < ITERS; ++i) run_once();
    CHECK_OK(onecat_stream_sync(stream));
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    double gbps = (2.0 * static_cast<double>(kv_bytes) / 1e9) / (ms * 1e-3);
    std::printf("[ROOFLINE] 256K %s (D=%d Hq=%d Hkv=%d): %.3f ms/layer (%.1f GB/s = %.1f%% of 936)\n",
                tag, D, Hq, Hkv, ms, gbps, gbps / 9.36);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dws);
    cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl); cudaFree(dt2s); cudaFree(dpos);
  };
  bench_256k(true, "Qwen3.5-QSA-Dense", 256, 8, 1);
  bench_256k(false, "Qwen3.8-Paged", 256, 12, 2);
  bench_256k(false, "Muse30B-Paged", 128, 16, 1);
}



static void test_fa2_v9_prefill_parity(OnecatSession sess, OnecatStream stream) {
  constexpr int BS = 16;
  auto check_case = [&](int D, int Hq, int Hkv, int Q, int past, int swa) {
    const int KV = past + Q;
    const int NB = (KV + BS - 1) / BS;
    const int G = Hq / Hkv;
    const size_t q_elems = static_cast<size_t>(Q) * Hq * D;
    const size_t kv_elems = static_cast<size_t>(NB) * BS * Hkv * D;
    const size_t ws_bytes = 32 * 1024 * 1024;
    std::vector<__half> hq(q_elems), hk(kv_elems), hv(kv_elems), ho(q_elems);
    for (size_t i = 0; i < q_elems; ++i)
      hq[i] = __float2half(0.08f * std::sin(static_cast<float>(i * 7 % 101)));
    for (size_t i = 0; i < kv_elems; ++i) {
      hk[i] = __float2half(0.08f * std::cos(static_cast<float>(i * 11 % 97)));
      hv[i] = __float2half(0.08f * std::sin(static_cast<float>(i * 13 % 89)));
    }
    std::vector<int32_t> hbt(NB);
    for (int i = 0; i < NB; ++i) hbt[i] = (i * 7 + 3) % NB;
    // Ensure permutation (gcd(7, NB) might not be 1 -> use simple reversal + swap).
    for (int i = 0; i < NB; ++i) hbt[i] = NB - 1 - i;
    int32_t hsl[1] = {KV}, hqsl[2] = {0, Q};

    __half *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    void* dws = nullptr;
    int32_t *dbt = nullptr, *dsl = nullptr, *dqsl = nullptr;
    CHECK_CUDA(cudaMalloc(&dq, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&dk, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&dv, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&dout, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
    CHECK_CUDA(cudaMalloc(&dbt, NB * 4));
    CHECK_CUDA(cudaMalloc(&dsl, 4));
    CHECK_CUDA(cudaMalloc(&dqsl, 8));
    CHECK_CUDA(cudaMemcpy(dq, hq.data(), q_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dk, hk.data(), kv_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dv, hv.data(), kv_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dbt, hbt.data(), NB * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsl, hsl, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl, hqsl, 8, cudaMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    OnecatPagedAttnDesc d{};
    d.q = dq; d.k_cache = dk; d.v_cache = dv; d.block_table = dbt;
    d.seq_lens = dsl; d.query_start_loc = dqsl; d.output = dout;
    d.workspace = dws; d.workspace_bytes = ws_bytes;
    d.num_seqs = 1; d.num_tokens = Q; d.max_q_len = Q; d.max_kv_len = KV;
    d.max_blocks_per_seq = NB; d.num_q_heads = Hq; d.num_kv_heads = Hkv;
    d.head_dim = D; d.block_size = BS; d.sliding_window = swa;
    d.softmax_scale = scale; d.kv_codec = ONECAT_KV_FP16; d.is_causal = true;
    CHECK_OK(onecat_paged_attention(sess, &d, stream));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_CUDA(cudaMemcpy(ho.data(), dout, q_elems * 2, cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    const int probe_rows[] = {0, 1, 15, 63, 127, 128, Q - 2, Q - 1};
    for (int qr : probe_rows) {
      if (qr < 0 || qr >= Q) continue;
      const int qpos = past + qr;
      const int k_start = (swa > 0 && qpos + 1 > swa) ? (qpos + 1 - swa) : 0;
      const int k_end = qpos + 1;
      for (int h = 0; h < Hq; h += std::max(1, Hq / 4)) {
        const int kvh = h / G;
        std::vector<float> sc(k_end - k_start);
        float mx = -1e30f;
        for (int p = k_start; p < k_end; ++p) {
          const int blk = hbt[p / BS], boff = p % BS;
          const size_t base = ((static_cast<size_t>(blk) * BS + boff) * Hkv + kvh) * D;
          float dot = 0.0f;
          for (int dd = 0; dd < D; ++dd)
            dot += __half2float(hq[(static_cast<size_t>(qr) * Hq + h) * D + dd]) *
                   __half2float(hk[base + dd]);
          dot *= scale;
          sc[p - k_start] = dot;
          mx = std::fmax(mx, dot);
        }
        float sm = 0.0f;
        for (float& v : sc) { v = std::exp(v - mx); sm += v; }
        for (int dd = 0; dd < D; ++dd) {
          float acc = 0.0f;
          for (int p = k_start; p < k_end; ++p) {
            const int blk = hbt[p / BS], boff = p % BS;
            const size_t base = ((static_cast<size_t>(blk) * BS + boff) * Hkv + kvh) * D;
            acc += (sc[p - k_start] / sm) * __half2float(hv[base + dd]);
          }
          const float got = __half2float(ho[(static_cast<size_t>(qr) * Hq + h) * D + dd]);
          max_err = std::fmax(max_err, std::fabs(got - acc));
        }
      }
    }
    if (max_err > 1.5e-3f) {
      std::fprintf(stderr, "FA2 v9 Prefill FAIL (D=%d Hq=%d Hkv=%d Q=%d past=%d swa=%d): max_err=%f\n",
                   D, Hq, Hkv, Q, past, swa, max_err);
      std::exit(1);
    }
    std::printf("[PASS] fa2_v9_prefill D=%d Hq=%d Hkv=%d Q=%d past=%d swa=%d max_err=%.5f\n",
                D, Hq, Hkv, Q, past, swa, max_err);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dws);
    cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl);
  };
  check_case(128, 16, 1, 256, 0, 0);
  check_case(128, 16, 1, 256, 2048, 512);
  check_case(256, 8, 1, 256, 4096, 0);
  check_case(256, 12, 2, 256, 8192, 0);
}

static void test_qsa_sparse_decode_splitk_parity(OnecatSession sess, OnecatStream stream) {
  constexpr int BS = 16, D = 256, Hq = 8, Hkv = 1, KV = 8192, TOPK = 256;
  constexpr int NB = KV / BS;
  constexpr int M5 = 5;
  const size_t q5_elems = static_cast<size_t>(M5) * Hq * D;
  const size_t kv_elems = static_cast<size_t>(NB) * BS * Hkv * D;
  const size_t ws_bytes = 32 * 1024 * 1024;
  std::vector<__half> hq(q5_elems), hg(q5_elems), hk(kv_elems), hv(kv_elems);
  for (size_t i = 0; i < q5_elems; ++i) {
    hq[i] = __float2half(0.11f * std::sin(static_cast<float>(i * 3 % 83)));
    hg[i] = __float2half(0.25f * std::cos(static_cast<float>(i * 5 % 71)));
  }
  for (size_t i = 0; i < kv_elems; ++i) {
    hk[i] = __float2half(0.09f * std::cos(static_cast<float>(i * 7 % 97)));
    hv[i] = __float2half(0.09f * std::sin(static_cast<float>(i * 11 % 89)));
  }
  std::vector<int32_t> hbt(NB);
  for (int i = 0; i < NB; ++i) hbt[i] = NB - 1 - i;
  std::vector<int32_t> htopk(static_cast<size_t>(M5) * TOPK, -1);
  for (int m = 0; m < M5; ++m) {
    for (int k = 0; k < TOPK - 4; ++k) {
      // Pick distinct logical pages spread across [0, NB-1], including final boundary page.
      htopk[static_cast<size_t>(m) * TOPK + k] = (k == 0) ? (NB - 1) : ((k * 2) % (NB - 1));
    }
  }
  int32_t hsl[1] = {KV};
  int32_t ht2s[M5] = {0, 0, 0, 0, 0};
  int32_t hpos[M5] = {KV - 5, KV - 4, KV - 3, KV - 2, KV - 1};

  __half *dq = nullptr, *dg = nullptr, *dk = nullptr, *dv = nullptr, *do5 = nullptr, *do1 = nullptr;
  void* dws = nullptr;
  int32_t *dbt = nullptr, *dtopk = nullptr, *dt2s = nullptr, *dsl = nullptr, *dpos = nullptr;
  CHECK_CUDA(cudaMalloc(&dq, q5_elems * 2));
  CHECK_CUDA(cudaMalloc(&dg, q5_elems * 2));
  CHECK_CUDA(cudaMalloc(&dk, kv_elems * 2));
  CHECK_CUDA(cudaMalloc(&dv, kv_elems * 2));
  CHECK_CUDA(cudaMalloc(&do5, q5_elems * 2));
  CHECK_CUDA(cudaMalloc(&do1, static_cast<size_t>(Hq) * D * 2));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMalloc(&dbt, NB * 4));
  CHECK_CUDA(cudaMalloc(&dtopk, static_cast<size_t>(M5) * TOPK * 4));
  CHECK_CUDA(cudaMalloc(&dt2s, M5 * 4));
  CHECK_CUDA(cudaMalloc(&dsl, 4));
  CHECK_CUDA(cudaMalloc(&dpos, M5 * 4));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), q5_elems * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dg, hg.data(), q5_elems * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, hk.data(), kv_elems * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dv, hv.data(), kv_elems * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dbt, hbt.data(), NB * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dtopk, htopk.data(), static_cast<size_t>(M5) * TOPK * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dt2s, ht2s, M5 * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsl, hsl, 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dpos, hpos, M5 * 4, cudaMemcpyHostToDevice));

  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  OnecatQsaSparseAttnDesc d5{};
  d5.q = dq; d5.k_cache = dk; d5.v_cache = dv; d5.block_table = dbt;
  d5.topk_pages = dtopk; d5.token_to_seq = dt2s; d5.seq_lens = dsl;
  d5.query_positions = dpos; d5.output = do5; d5.workspace = dws;
  d5.workspace_bytes = ws_bytes; d5.num_seqs = 1; d5.num_tokens = M5;
  d5.topk_num_pages = TOPK; d5.max_blocks_per_seq = NB;
  d5.num_q_heads = Hq; d5.num_kv_heads = Hkv; d5.head_dim = D;
  d5.block_size = BS; d5.softmax_scale = scale; d5.kv_codec = ONECAT_KV_FP16;
  CHECK_OK(onecat_qsa_sparse_decode_gated(sess, &d5, dg, 1024, stream));

  OnecatQsaSparseAttnDesc d1 = d5;
  d1.num_tokens = 1;
  d1.output = do1;
  CHECK_OK(onecat_qsa_sparse_decode_gated(sess, &d1, dg, 1024, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> ho5(q5_elems), ho1(static_cast<size_t>(Hq) * D);
  CHECK_CUDA(cudaMemcpy(ho5.data(), do5, q5_elems * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(ho1.data(), do1, static_cast<size_t>(Hq) * D * 2, cudaMemcpyDeviceToHost));

  int bit_diffs = 0;
  for (int i = 0; i < Hq * D; ++i) {
    if (__half_as_ushort(ho5[i]) != __half_as_ushort(ho1[i])) ++bit_diffs;
  }

  float max_err = 0.0f;
  const int qpos = hpos[0];
  for (int h = 0; h < Hq; ++h) {
    std::vector<float> sc;
    std::vector<int> pos_list;
    float mx = -1e30f;
    for (int k = 0; k < TOPK; ++k) {
      const int lp = htopk[k];
      if (lp < 0 || lp >= NB) continue;
      const int blk = hbt[lp];
      for (int boff = 0; boff < BS; ++boff) {
        const int p = lp * BS + boff;
        if (p > qpos) continue;
        const size_t base = ((static_cast<size_t>(blk) * BS + boff) * Hkv) * D;
        float dot = 0.0f;
        for (int dd = 0; dd < D; ++dd)
          dot += __half2float(hq[h * D + dd]) * __half2float(hk[base + dd]);
        dot *= scale;
        sc.push_back(dot);
        pos_list.push_back(blk * BS + boff);
        mx = std::fmax(mx, dot);
      }
    }
    float sm = 0.0f;
    for (float& v : sc) { v = std::exp(v - mx); sm += v; }
    for (int dd = 0; dd < D; ++dd) {
      float acc = 0.0f;
      for (size_t j = 0; j < sc.size(); ++j) {
        const size_t base = static_cast<size_t>(pos_list[j]) * Hkv * D;
        acc += (sc[j] / sm) * __half2float(hv[base + dd]);
      }
      const float gval = __half2float(hg[h * D + dd]);
      const float ref = acc / (1.0f + std::exp(-gval));
      max_err = std::fmax(max_err, std::fabs(__half2float(ho1[h * D + dd]) - ref));
    }
  }
  if (bit_diffs != 0 || max_err > 2e-3f) {
    std::fprintf(stderr, "QSA Sparse SplitK FAIL: bit_diffs=%d max_err=%f\n", bit_diffs, max_err);
    std::exit(1);
  }
  std::printf("[PASS] qsa_sparse_decode_splitk D=%d Hq=%d Hkv=%d kv=%d topk=%d bit_diffs=0 max_err=%.5f\n",
              D, Hq, Hkv, KV, TOPK, max_err);
  cudaFree(dq); cudaFree(dg); cudaFree(dk); cudaFree(dv); cudaFree(do5); cudaFree(do1);
  cudaFree(dws); cudaFree(dbt); cudaFree(dtopk); cudaFree(dt2s); cudaFree(dsl); cudaFree(dpos);
}

int main() {
  test_backend_info();
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  test_fp8_gemm_and_roofline(sess, stream);
  test_nvfp4_and_roofline(sess, stream);
  test_paged_attn(sess, stream);
  test_gqa_splitk_decode_parity_and_roofline(sess, stream);
  test_fa2_v9_prefill_parity(sess, stream);
  test_qsa_sparse_decode_splitk_parity(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("[ALL SM86 KERNEL PARITY & ROOFLINE TESTS PASSED]\n");
  return 0;
}
