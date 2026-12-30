// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM80 Native Kernel Numerical Parity & Bandwidth Roofline CTest.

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
  if (bi.min_sm != 80 || bi.max_sm != 80 ||
      std::strcmp(bi.arch_name, "sm80") != 0 ||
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
  std::printf("[BENCH] FP8 QPN8 M=1 (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 2039 GB/s)\n",
              ms / 100.0f, gb_s, 100.0 * gb_s / 2039.0);

  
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

  // 1b. Cooperative single-pass NVFP4 TC parity for M=16, 20, 32, 40, 64 (standard + fused SiLU)
  for (int MT : {16, 20, 32, 40, 64}) {
    std::vector<__half> ha_m(MT * K);
    for (int i = 0; i < MT * K; ++i) ha_m[i] = __float2half(((i * 19 % 13) - 6) * 0.08f);
    void *dam, *dom, *drm, *doms;
    CHECK_CUDA(cudaMalloc(&dam, MT * K * 2));
    CHECK_CUDA(cudaMalloc(&dom, MT * N * 2));
    CHECK_CUDA(cudaMalloc(&drm, MT * N * 2));
    CHECK_CUDA(cudaMalloc(&doms, MT * (N / 2) * 2));
    CHECK_CUDA(cudaMemcpy(dam, ha_m.data(), MT * K * 2, cudaMemcpyHostToDevice));
    OnecatGemmFp16Desc fgm{dam, d_fp16, nullptr, drm, MT, N, K, 1.0f, 0.0f, false, true};
    CHECK_OK(onecat_gemm_fp16(sess, &fgm, stream));
    OnecatNvfp4Qpn2ExDesc ndm = nd;
    ndm.a_fp16 = dam; ndm.out_fp16 = dom; ndm.m = MT; ndm.n = N; ndm.fuse_silu_mul = false;
    CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &ndm, stream));
    OnecatNvfp4Qpn2ExDesc nds = ndm;
    nds.out_fp16 = doms; nds.fuse_silu_mul = true;
    CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &nds, stream));
    CHECK_OK(onecat_stream_sync(stream));
    std::vector<__half> hom(MT * N), hrm(MT * N), homs(MT * (N / 2));
    CHECK_CUDA(cudaMemcpy(hom.data(), dom, MT * N * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hrm.data(), drm, MT * N * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(homs.data(), doms, MT * (N / 2) * 2, cudaMemcpyDeviceToHost));
    float err_std = 0.0f, err_silu = 0.0f;
    for (int i = 0; i < MT * N; ++i)
      err_std = std::fmax(err_std, std::fabs(__half2float(hom[i]) - __half2float(hrm[i])));
    for (int r = 0; r < MT; ++r) {
      for (int c = 0; c < N / 2; ++c) {
        float g = __half2float(hrm[r * N + c]);
        float u = __half2float(hrm[r * N + N / 2 + c]);
        float ref_s = (g / (1.0f + std::exp(-g))) * u;
        err_silu = std::fmax(err_silu, std::fabs(__half2float(homs[r * (N / 2) + c]) - ref_s));
      }
    }
    if (err_std > 5e-2f || err_silu > 8e-2f) {
      std::fprintf(stderr, "NVFP4 coop TC M=%d FAIL: err_std=%f err_silu=%f\n", MT, err_std, err_silu);
      std::exit(1);
    }
    std::printf("[PASS] nvfp4_qpn2_coop M=%d std_err=%.5f silu_err=%.5f\n", MT, err_std, err_silu);
    cudaFree(dam); cudaFree(dom); cudaFree(drm); cudaFree(doms);
  }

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
  std::printf("[BENCH] NVFP4 QPN2 M=1 (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 2039 GB/s)\n",
              ms / 100.0f, gb_s, 100.0 * gb_s / 2039.0);

  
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
    std::printf("[ROOFLINE] 256K %s (D=%d Hq=%d Hkv=%d): %.3f ms/layer (%.1f GB/s = %.1f%% of 2039)\n",
                tag, D, Hq, Hkv, ms, gbps, 100.0 * gbps / 2039.0);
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

static float e2m1_ref(uint32_t nib) {
  static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (nib & 8u) ? -kLut[nib & 7u] : kLut[nib & 7u];
}

static float gelu_tanh_ref(float x) {
  return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static void test_gqa_splitk_d512_parity(OnecatSession sess, OnecatStream stream) {
  const int Hq = 16, Hkv = 2, D = 512, BS = 16, KV = 256, NB = KV / BS, M5 = 5;
  std::vector<__half> hq(M5 * Hq * D), hk(KV * Hkv * D), hv(KV * Hkv * D);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(((i * 17 % 13) - 6) * 0.05f);
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = __float2half(((i * 19 % 11) - 5) * 0.05f);
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = __float2half(((i * 23 % 15) - 7) * 0.05f);
  std::vector<int32_t> hbt(NB);
  for (int i = 0; i < NB; ++i) hbt[i] = i;
  int32_t hsl1[1] = {KV}, hqsl1[2] = {0, 1};
  int32_t hqsl5[2] = {0, M5};

  void *dq, *dk, *dv, *do1, *do5, *dws;
  int32_t *dbt, *dsl, *dqsl1, *dqsl5;
  const size_t ws_bytes = 32u * 1024u * 1024u;
  CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
  CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
  CHECK_CUDA(cudaMalloc(&do1, Hq * D * 2));
  CHECK_CUDA(cudaMalloc(&do5, M5 * Hq * D * 2));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMalloc(&dbt, NB * 4));
  CHECK_CUDA(cudaMalloc(&dsl, 4));
  CHECK_CUDA(cudaMalloc(&dqsl1, 8));
  CHECK_CUDA(cudaMalloc(&dqsl5, 8));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dbt, hbt.data(), NB * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsl, hsl1, 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqsl1, hqsl1, 8, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqsl5, hqsl5, 8, cudaMemcpyHostToDevice));

  // Compare last token (kv_span == KV) in M=5 vs M=1 (identical Q row placed at slot 4 for M=5)
  CHECK_CUDA(cudaMemcpy(static_cast<__half*>(dq) + 4 * Hq * D, hq.data(), Hq * D * 2,
                        cudaMemcpyHostToDevice));
  const float scale = 1.0f;
  OnecatPagedAttnDesc d1{};
  d1.q = dq; d1.k_cache = dk; d1.v_cache = dv; d1.block_table = dbt;
  d1.seq_lens = dsl; d1.query_start_loc = dqsl1; d1.output = do1;
  d1.workspace = dws; d1.workspace_bytes = ws_bytes;
  d1.num_seqs = 1; d1.num_tokens = 1; d1.max_q_len = 1; d1.max_kv_len = KV;
  d1.max_blocks_per_seq = NB; d1.num_q_heads = Hq; d1.num_kv_heads = Hkv;
  d1.head_dim = D; d1.block_size = BS; d1.softmax_scale = scale;
  d1.kv_codec = ONECAT_KV_FP16; d1.is_causal = true;
  CHECK_OK(onecat_paged_attention(sess, &d1, stream));

  OnecatPagedAttnDesc d5 = d1;
  d5.num_tokens = M5; d5.max_q_len = M5; d5.query_start_loc = dqsl5; d5.output = do5;
  CHECK_OK(onecat_paged_attention(sess, &d5, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> ho1(Hq * D), ho5(M5 * Hq * D);
  CHECK_CUDA(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(ho5.data(), do5, ho5.size() * 2, cudaMemcpyDeviceToHost));

  int bit_diffs = 0;
  for (int i = 0; i < Hq * D; ++i) {
    if (__half_as_ushort(ho1[i]) != __half_as_ushort(ho5[4 * Hq * D + i])) ++bit_diffs;
  }
  float max_err = 0.0f;
  for (int h = 0; h < Hq; ++h) {
    int kvh = h / (Hq / Hkv);
    std::vector<float> sc(KV);
    float mx = -1e30f;
    for (int p = 0; p < KV; ++p) {
      float dot = 0.0f;
      for (int d = 0; d < D; ++d)
        dot += __half2float(hq[h * D + d]) * __half2float(hk[(p * Hkv + kvh) * D + d]);
      sc[p] = dot * scale;
      mx = std::fmax(mx, sc[p]);
    }
    float sm = 0.0f;
    for (int p = 0; p < KV; ++p) { sc[p] = std::exp(sc[p] - mx); sm += sc[p]; }
    for (int d = 0; d < D; ++d) {
      float acc = 0.0f;
      for (int p = 0; p < KV; ++p)
        acc += (sc[p] / sm) * __half2float(hv[(p * Hkv + kvh) * D + d]);
      max_err = std::fmax(max_err, std::fabs(__half2float(ho1[h * D + d]) - acc));
    }
  }
  if (bit_diffs != 0 || max_err > 5e-3f) {
    std::fprintf(stderr, "GQA SplitK D=512 FAIL: bit_diffs=%d max_err=%f\n", bit_diffs, max_err);
    std::exit(1);
  }
  std::printf("[PASS] gqa_splitk_tc D=512 Hq=%d Hkv=%d kv=%d bit_diffs=0 max_err=%.5f\n",
              Hq, Hkv, KV, max_err);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do1); cudaFree(do5);
  cudaFree(dws); cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl1); cudaFree(dqsl5);
}

static void test_moe_nvfp4_softcap_and_geglu_parity(OnecatSession sess, OnecatStream stream) {
  const int E = 8, K = 2, H = 128, I = 128;
  const size_t ws_bytes = 32u * 1024u * 1024u;
  void* d_ws = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));

  // 1. Test onecat_moe_nvfp4_softcap_forward (M=1 decode & M=32 grouped TC prefill)
  std::vector<uint8_t> w13_c(E * 2 * I * (H / 2)), w13_s(E * 2 * I * (H / 16));
  std::vector<uint8_t> w2_c(E * H * (I / 2)), w2_s(E * H * (I / 16));
  for (size_t i = 0; i < w13_c.size(); ++i)
    w13_c[i] = static_cast<uint8_t>(((i * 5 + 1) & 0xF) | (((i * 7 + 3) & 0xF) << 4));
  for (size_t i = 0; i < w13_s.size(); ++i) w13_s[i] = f32_to_fp8_e4m3(0.5f + 0.25f * (i % 4));
  for (size_t i = 0; i < w2_c.size(); ++i)
    w2_c[i] = static_cast<uint8_t>(((i * 3 + 2) & 0xF) | (((i * 9 + 1) & 0xF) << 4));
  for (size_t i = 0; i < w2_s.size(); ++i) w2_s[i] = f32_to_fp8_e4m3(0.5f + 0.25f * (i % 3));
  std::vector<float> pes(E);
  for (int e = 0; e < E; ++e) pes[e] = 0.8f + 0.05f * e;

  void *dw13c, *dw13s, *dw2c, *dw2s, *dq13c, *dq13s, *dq2c, *dq2s;
  float* dpes;
  CHECK_CUDA(cudaMalloc(&dw13c, w13_c.size()));
  CHECK_CUDA(cudaMalloc(&dw13s, w13_s.size()));
  CHECK_CUDA(cudaMalloc(&dw2c, w2_c.size()));
  CHECK_CUDA(cudaMalloc(&dw2s, w2_s.size()));
  CHECK_CUDA(cudaMalloc(&dq13c, w13_c.size()));
  CHECK_CUDA(cudaMalloc(&dq13s, w13_s.size()));
  CHECK_CUDA(cudaMalloc(&dq2c, w2_c.size()));
  CHECK_CUDA(cudaMalloc(&dq2s, w2_s.size()));
  CHECK_CUDA(cudaMalloc(&dpes, E * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dw13c, w13_c.data(), w13_c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw13s, w13_s.data(), w13_s.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw2c, w2_c.data(), w2_c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw2s, w2_s.data(), w2_s.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dpes, pes.data(), E * sizeof(float), cudaMemcpyHostToDevice));

  OnecatMoeNvfp4PrepackDesc pp13{dw13c, dw13s, dq13c, dq13s, E, 2 * I, H, false, true};
  OnecatMoeNvfp4PrepackDesc pp2{dw2c, dw2s, dq2c, dq2s, E, H, I, false, false};
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&pp13, stream));
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&pp2, stream));

  for (int M : {1, 8, 32}) {
    std::vector<__half> hx(M * H);
    std::vector<int32_t> hids(M * K);
    std::vector<float> hwts(M * K);
    for (int i = 0; i < M * H; ++i) hx[i] = __float2half(((i * 11 % 13) - 6) * 0.05f);
    for (int t = 0; t < M; ++t) {
      hids[t * K + 0] = (t * 3) % E;
      hids[t * K + 1] = (t * 3 + 2) % E;
      hwts[t * K + 0] = 0.6f;
      hwts[t * K + 1] = 0.4f;
    }
    void *dx, *dout_sc, *dout_gg;
    int32_t* dids;
    float* dwts;
    CHECK_CUDA(cudaMalloc(&dx, M * H * 2));
    CHECK_CUDA(cudaMalloc(&dout_sc, M * H * 2));
    CHECK_CUDA(cudaMalloc(&dout_gg, M * H * 2));
    CHECK_CUDA(cudaMalloc(&dids, M * K * 4));
    CHECK_CUDA(cudaMalloc(&dwts, M * K * 4));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), M * H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dids, hids.data(), M * K * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dwts, hwts.data(), M * K * 4, cudaMemcpyHostToDevice));

    const float gsc = 0.05f;
    const float cap = 10.0f;
    OnecatMoeNvfp4SoftcapDesc scd{};
    scd.hidden_states = dx; scd.w13_codes = dw13c; scd.w13_scales = dw13s;
    scd.w13_global_scale_host = gsc; scd.w2_codes = dw2c; scd.w2_scales = dw2s;
    scd.w2_global_scale_host = gsc; scd.expert_ids = dids; scd.expert_weights = dwts;
    scd.output = dout_sc; scd.workspace = d_ws; scd.workspace_bytes = ws_bytes;
    scd.num_tokens = M; scd.num_experts = E; scd.top_k = K;
    scd.hidden_size = H; scd.intermediate_size = I;
    scd.gate_softcap = cap; scd.up_softcap = cap; scd.layout = ONECAT_LAYOUT_NVFP4_RAW;
    CHECK_OK(onecat_moe_nvfp4_softcap_forward(sess, &scd, stream));

    OnecatMoeNvfp4GroupedDesc ggd{};
    ggd.hidden_states = dx; ggd.w13_codes = dq13c; ggd.w13_scales = dq13s;
    ggd.w13_global_scale_host = gsc; ggd.w2_codes = dq2c; ggd.w2_scales = dq2s;
    ggd.w2_global_scale_host = gsc; ggd.expert_ids = dids; ggd.expert_weights = dwts;
    ggd.output = dout_gg; ggd.workspace = d_ws; ggd.workspace_bytes = ws_bytes;
    ggd.num_tokens = M; ggd.num_experts = E; ggd.top_k = K;
    ggd.hidden_size = H; ggd.intermediate_size = I;
    ggd.layout = ONECAT_LAYOUT_NVFP4_QPN2; ggd.per_expert_scale = dpes;
    ggd.activation = ONECAT_MOE_ACT_GEGLU;
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &ggd, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<__half> hsc(M * H), hgg(M * H);
    CHECK_CUDA(cudaMemcpy(hsc.data(), dout_sc, M * H * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hgg.data(), dout_gg, M * H * 2, cudaMemcpyDeviceToHost));

    float max_err_sc = 0.0f, max_err_gg = 0.0f;
    for (int t = 0; t < M; ++t) {
      std::vector<float> ref_sc(H, 0.0f), ref_gg(H, 0.0f);
      for (int ki = 0; ki < K; ++ki) {
        int e = hids[t * K + ki];
        float wt = hwts[t * K + ki];
        std::vector<float> mid_sc(I), mid_gg(I);
        for (int i = 0; i < I; ++i) {
          float g = 0.0f, u = 0.0f;
          for (int k = 0; k < H; ++k) {
            float xv = __half2float(hx[t * H + k]);
            size_t gr = (size_t(e) * 2 * I + i);
            size_t ur = (size_t(e) * 2 * I + I + i);
            uint8_t gb = w13_c[gr * (H / 2) + (k / 2)];
            uint8_t ub = w13_c[ur * (H / 2) + (k / 2)];
            float gw = e2m1_ref((k & 1) ? (gb >> 4) : (gb & 0xF)) *
                       fp8_e4m3_ref(w13_s[gr * (H / 16) + (k / 16)]) * gsc;
            float uw = e2m1_ref((k & 1) ? (ub >> 4) : (ub & 0xF)) *
                       fp8_e4m3_ref(w13_s[ur * (H / 16) + (k / 16)]) * gsc;
            g += xv * gw;
            u += xv * uw;
          }
          float gc = cap * std::tanh(g / cap);
          float uc = cap * std::tanh(u / cap);
          mid_sc[i] = gc * (1.0f / (1.0f + std::exp(-g))) * uc;
          mid_gg[i] = gelu_tanh_ref(g) * u;
        }
        for (int h = 0; h < H; ++h) {
          float s_sc = 0.0f, s_gg = 0.0f;
          size_t wr = size_t(e) * H + h;
          for (int i = 0; i < I; ++i) {
            uint8_t wb = w2_c[wr * (I / 2) + (i / 2)];
            float wv = e2m1_ref((i & 1) ? (wb >> 4) : (wb & 0xF)) *
                       fp8_e4m3_ref(w2_s[wr * (I / 16) + (i / 16)]) * gsc;
            s_sc += mid_sc[i] * wv;
            s_gg += mid_gg[i] * wv;
          }
          ref_sc[h] += wt * s_sc;
          ref_gg[h] += wt * pes[e] * s_gg;
        }
      }
      for (int h = 0; h < H; ++h) {
        max_err_sc = std::fmax(max_err_sc, std::fabs(__half2float(hsc[t * H + h]) - ref_sc[h]));
        max_err_gg = std::fmax(max_err_gg, std::fabs(__half2float(hgg[t * H + h]) - ref_gg[h]));
      }
    }
    if (max_err_sc > 3e-2f || max_err_gg > 3e-2f) {
      std::fprintf(stderr, "MoE NVFP4 M=%d FAIL: softcap_err=%f geglu_err=%f\n",
                   M, max_err_sc, max_err_gg);
      std::exit(1);
    }
    std::printf("[PASS] moe_nvfp4_softcap & grouped_geglu M=%d softcap_err=%.5f geglu_err=%.5f\n",
                M, max_err_sc, max_err_gg);
    cudaFree(dx); cudaFree(dout_sc); cudaFree(dout_gg); cudaFree(dids); cudaFree(dwts);
  }

  // 2. Test onecat_moe_fp16_geglu_forward (M=1 decode & M=32 grouped cp.async TC prefill)
  std::vector<__half> hw13(E * 2 * I * H), hw2(E * H * I);
  for (size_t i = 0; i < hw13.size(); ++i) hw13[i] = __float2half(((i * 13 % 11) - 5) * 0.04f);
  for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = __float2half(((i * 17 % 13) - 6) * 0.04f);
  void *dfw13, *dfw2;
  CHECK_CUDA(cudaMalloc(&dfw13, hw13.size() * 2));
  CHECK_CUDA(cudaMalloc(&dfw2, hw2.size() * 2));
  CHECK_CUDA(cudaMemcpy(dfw13, hw13.data(), hw13.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dfw2, hw2.data(), hw2.size() * 2, cudaMemcpyHostToDevice));

  for (int M : {1, 32}) {
    std::vector<__half> hx(M * H);
    std::vector<int32_t> hids(M * K);
    std::vector<float> hwts(M * K);
    for (int i = 0; i < M * H; ++i) hx[i] = __float2half(((i * 7 % 9) - 4) * 0.08f);
    for (int t = 0; t < M; ++t) {
      hids[t * K + 0] = (t * 5) % E;
      hids[t * K + 1] = (t * 5 + 3) % E;
      hwts[t * K + 0] = 0.7f;
      hwts[t * K + 1] = 0.3f;
    }
    void *dx, *dout;
    int32_t* dids;
    float* dwts;
    CHECK_CUDA(cudaMalloc(&dx, M * H * 2));
    CHECK_CUDA(cudaMalloc(&dout, M * H * 2));
    CHECK_CUDA(cudaMalloc(&dids, M * K * 4));
    CHECK_CUDA(cudaMalloc(&dwts, M * K * 4));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), M * H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dids, hids.data(), M * K * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dwts, hwts.data(), M * K * 4, cudaMemcpyHostToDevice));

    OnecatMoeDenseDesc dd{};
    dd.hidden_states = dx; dd.w13_weight = dfw13; dd.w2_weight = dfw2;
    dd.expert_ids = dids; dd.expert_weights = dwts; dd.output = dout;
    dd.workspace = d_ws; dd.workspace_bytes = ws_bytes;
    dd.num_tokens = M; dd.num_experts = E; dd.top_k = K;
    dd.hidden_size = H; dd.intermediate_size = I;
    dd.weight_dtype = ONECAT_DTYPE_FP16; dd.out_fp32 = false;
    CHECK_OK(onecat_moe_fp16_geglu_forward(sess, &dd, dpes, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<__half> ho(M * H);
    CHECK_CUDA(cudaMemcpy(ho.data(), dout, M * H * 2, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int t = 0; t < M; ++t) {
      std::vector<float> ref(H, 0.0f);
      for (int ki = 0; ki < K; ++ki) {
        int e = hids[t * K + ki];
        float wt = hwts[t * K + ki] * pes[e];
        std::vector<float> mid(I);
        for (int i = 0; i < I; ++i) {
          float g = 0.0f, u = 0.0f;
          for (int k = 0; k < H; ++k) {
            float xv = __half2float(hx[t * H + k]);
            g += xv * __half2float(hw13[(size_t(e) * 2 * I + i) * H + k]);
            u += xv * __half2float(hw13[(size_t(e) * 2 * I + I + i) * H + k]);
          }
          mid[i] = gelu_tanh_ref(g) * u;
        }
        for (int h = 0; h < H; ++h) {
          float s = 0.0f;
          for (int i = 0; i < I; ++i)
            s += mid[i] * __half2float(hw2[(size_t(e) * H + h) * I + i]);
          ref[h] += wt * s;
        }
      }
      for (int h = 0; h < H; ++h)
        max_err = std::fmax(max_err, std::fabs(__half2float(ho[t * H + h]) - ref[h]));
    }
    if (max_err > 2e-2f) {
      std::fprintf(stderr, "MoE FP16 GeGLU M=%d FAIL: max_err=%f\n", M, max_err);
      std::exit(1);
    }
    std::printf("[PASS] moe_fp16_geglu M=%d max_err=%.5f\n", M, max_err);
    cudaFree(dx); cudaFree(dout); cudaFree(dids); cudaFree(dwts);
  }
  cudaFree(dfw13); cudaFree(dfw2);
  cudaFree(dw13c); cudaFree(dw13s); cudaFree(dw2c); cudaFree(dw2s);
  cudaFree(dq13c); cudaFree(dq13s); cudaFree(dq2c); cudaFree(dq2s);
  cudaFree(dpes); cudaFree(d_ws);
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
  test_gqa_splitk_d512_parity(sess, stream);
  test_moe_nvfp4_softcap_and_geglu_parity(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("[ALL SM80 KERNEL PARITY & ROOFLINE TESTS PASSED]\n");
  return 0;
}
