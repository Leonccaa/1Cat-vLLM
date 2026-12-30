// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 Turing Native Kernel Parity, NV2 P2P & Bandwidth Roofline CTest.

#include "onecat/comm.h"
#include "onecat/ops_attention.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static constexpr double kRtx2080TiPeakGbps = 616.0;

static uint8_t f32_to_fp8_e4m3(float x) {
  if (x == 0.0f) return 0;
  uint8_t s = (x < 0.0f) ? 0x80u : 0u;
  float ax = std::fabs(x);
  int exp = 0;
  float m = std::frexp(ax, &exp);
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
  if (bi.min_sm != 75 || bi.max_sm != 75 ||
      std::strcmp(bi.arch_name, "sm75") != 0 ||
      (bi.caps_mask & ONECAT_CAP_WMMA_FP16) == 0 ||
      (bi.caps_mask & ONECAT_CAP_NVLINK_P2P_LL) == 0 ||
      (bi.caps_mask & ONECAT_CAP_BF16_NATIVE) != 0) {
    std::fprintf(stderr, "Unexpected backend info: arch=%s sm=%u..%u caps=0x%x\n",
                 bi.arch_name, bi.min_sm, bi.max_sm, bi.caps_mask);
    std::exit(1);
  }
  std::printf("[PASS] backend_info: arch=%s lib=%s abi=%u caps=0x%x\n",
              bi.arch_name, bi.backend_lib, bi.abi_version, bi.caps_mask);
}

static void test_fp16_m8_parity(OnecatSession sess, OnecatStream stream) {
  const int M = 8, N = 320, K = 4096;
  std::vector<__half> ha(M * K), hb(N * K);
  for (int i = 0; i < M * K; ++i) ha[i] = __float2half(((i * 19 % 17) - 8) * 0.03f);
  for (int i = 0; i < N * K; ++i) hb[i] = __float2half(((i * 23 % 13) - 6) * 0.03f);

  std::vector<float> ref(M * N, 0.0f);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k)
        acc += double(__half2float(ha[m * K + k])) * double(__half2float(hb[n * K + k]));
      ref[m * N + n] = static_cast<float>(acc);
    }

  void *da, *db, *dc;
  CHECK_CUDA(cudaMalloc(&da, ha.size() * 2));
  CHECK_CUDA(cudaMalloc(&db, hb.size() * 2));
  CHECK_CUDA(cudaMalloc(&dc, M * N * 2));
  CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));

  OnecatGemmFp16Desc gd{};
  gd.a = da; gd.b = db; gd.c = dc;
  gd.m = M; gd.n = N; gd.k = K;
  gd.alpha = 1.0f; gd.beta = 0.0f;
  gd.accumulate_fp32 = false;  // Verify Turing M<=8 still maintains FP32-grade accuracy
  CHECK_OK(onecat_gemm_fp16(sess, &gd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> hc(M * N);
  CHECK_CUDA(cudaMemcpy(hc.data(), dc, hc.size() * 2, cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int i = 0; i < M * N; ++i)
    max_err = std::fmax(max_err, std::fabs(__half2float(hc[i]) - ref[i]));
  if (max_err > 5e-2f) {
    std::fprintf(stderr, "FP16 M=8 Turing parity FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] fp16_decode_m8 M=%d N=%d K=%d max_err=%.5f\n", M, N, K, max_err);
  cudaFree(da); cudaFree(db); cudaFree(dc);
}

static void test_fp8_gemm_and_roofline(OnecatSession sess, OnecatStream stream) {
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
  gd.input = d_a; gd.weight_codes = d_wqpn; gd.weight_scales = d_s;
  gd.output = d_out; gd.workspace = d_ws; gd.workspace_bytes = 16 * 1024 * 1024;
  gd.m = M; gd.n = N; gd.k = K; gd.block_n = bn; gd.block_k = bk;
  gd.layout = ONECAT_LAYOUT_FP8_QPN8;
  CHECK_OK(onecat_gemm_fp8(sess, &gd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> h_out(M * N);
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int i = 0; i < M * N; ++i)
    max_err = std::fmax(max_err, std::fabs(__half2float(h_out[i]) - ref[i]));
  if (max_err > 5e-2f) {
    std::fprintf(stderr, "FP8 QPN8 parity FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] fp8_qpn8 M=%d N=%d K=%d max_err=%.5f\n", M, N, K, max_err);

  const int BN = 17408, BK = 5120;
  void *ba, *bw, *bs, *bo;
  CHECK_CUDA(cudaMalloc(&ba, 8 * BK * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&bw, size_t(BN) * BK));
  CHECK_CUDA(cudaMalloc(&bs, size_t(BN / 128) * (BK / 128) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&bo, 8 * BN * sizeof(__half)));
  CHECK_CUDA(cudaMemset(ba, 0, 8 * BK * sizeof(__half)));
  CHECK_CUDA(cudaMemset(bw, 0, size_t(BN) * BK));
  CHECK_CUDA(cudaMemset(bs, 0, size_t(BN / 128) * (BK / 128) * sizeof(float)));
  for (int bm : {1, 8}) {
    OnecatGemmFp8Desc bd{};
    bd.input = ba; bd.weight_codes = bw; bd.weight_scales = bs; bd.output = bo;
    bd.workspace = d_ws; bd.workspace_bytes = 16 * 1024 * 1024;
    bd.m = bm; bd.n = BN; bd.k = BK; bd.block_n = 128; bd.block_k = 128;
    bd.layout = ONECAT_LAYOUT_FP8_QPN8;
    for (int i = 0; i < 10; ++i) CHECK_OK(onecat_gemm_fp8(sess, &bd, stream));
    CHECK_OK(onecat_stream_sync(stream));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) CHECK_OK(onecat_gemm_fp8(sess, &bd, stream));
    CHECK_OK(onecat_stream_sync(stream));
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    double gb_s = (double(BN) * BK * 100.0) / (ms * 1e6);
    std::printf("[ROOFLINE] FP8 QPN8 M=%d (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 616)\n",
                bm, ms / 100.0, gb_s, 100.0 * gb_s / kRtx2080TiPeakGbps);
  }
  cudaFree(ba); cudaFree(bw); cudaFree(bs); cudaFree(bo);
  cudaFree(d_a); cudaFree(d_wraw); cudaFree(d_wqpn); cudaFree(d_s); cudaFree(d_out); cudaFree(d_ws);
}

static void test_nvfp4_and_roofline(OnecatSession sess, OnecatStream stream) {
  const int M = 8, N = 256, K = 512;
  std::vector<__half> h_a(M * K);
  std::vector<uint8_t> h_c(N * (K / 2));
  std::vector<uint8_t> h_s(N * (K / 16));
  for (int i = 0; i < M * K; ++i) h_a[i] = __float2half(((i * 17 % 11) - 5) * 0.1f);
  for (size_t i = 0; i < h_c.size(); ++i)
    h_c[i] = static_cast<uint8_t>(((i * 7) & 0xF) | (((i * 11) & 0xF) << 4));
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
  dq.weight_codes = d_cqpn; dq.weight_scales = d_sqpn; dq.out_fp16 = d_fp16;
  dq.global_scale = 0.25f; dq.n = N; dq.k = K; dq.layout = ONECAT_LAYOUT_NVFP4_QPN2;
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

  const int BN = 17408, BK = 5120;
  void *ba, *bc, *bs, *bo;
  const size_t cbytes = size_t(BN) * (BK / 2);
  const size_t sbytes = size_t(BN) * (BK / 16);
  CHECK_CUDA(cudaMalloc(&ba, 8 * BK * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&bc, cbytes));
  CHECK_CUDA(cudaMalloc(&bs, sbytes));
  CHECK_CUDA(cudaMalloc(&bo, 8 * BN * sizeof(__half)));
  CHECK_CUDA(cudaMemset(ba, 0, 8 * BK * sizeof(__half)));
  CHECK_CUDA(cudaMemset(bc, 0, cbytes));
  CHECK_CUDA(cudaMemset(bs, 0, sbytes));
  for (int bm : {1, 8}) {
    OnecatNvfp4Qpn2ExDesc bnd{};
    bnd.a_fp16 = ba; bnd.w_codes = bc; bnd.w_scales = bs;
    bnd.global_scale = 1.0f; bnd.out_fp16 = bo;
    bnd.workspace = d_ws; bnd.workspace_bytes = 16 * 1024 * 1024;
    bnd.m = bm; bnd.n = BN; bnd.k = BK;
    for (int i = 0; i < 10; ++i) CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &bnd, stream));
    CHECK_OK(onecat_stream_sync(stream));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &bnd, stream));
    CHECK_OK(onecat_stream_sync(stream));
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    double gb_s = (double(cbytes + sbytes) * 100.0) / (ms * 1e6);
    std::printf("[ROOFLINE] NVFP4 QPN2 M=%d (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 616)\n",
                bm, ms / 100.0, gb_s, 100.0 * gb_s / kRtx2080TiPeakGbps);
  }
  cudaFree(ba); cudaFree(bc); cudaFree(bs); cudaFree(bo);
  cudaFree(d_a); cudaFree(d_craw); cudaFree(d_sraw); cudaFree(d_cqpn);
  cudaFree(d_sqpn); cudaFree(d_fp16); cudaFree(d_out); cudaFree(d_ref); cudaFree(d_ws);
}

static void test_wna16_awq_qpn_and_roofline(OnecatSession sess,
                                            OnecatStream stream) {
  const int M = 5, N = 256, K = 512, GS = 128, NG = K / GS;
  std::vector<__half> ha(M * K), hsc(N * NG);
  std::vector<uint8_t> hqw(N * (K / 2)), hqz(N * ((NG + 1) / 2));
  for (int i = 0; i < M * K; ++i)
    ha[i] = __float2half(((i * 19 % 17) - 8) * 0.05f);
  for (size_t i = 0; i < hqw.size(); ++i)
    hqw[i] = static_cast<uint8_t>(((i * 7) & 0xFu) | (((i * 11) & 0xFu) << 4));
  for (size_t i = 0; i < hsc.size(); ++i)
    hsc[i] = __float2half(0.05f + 0.01f * (i % 7));
  for (size_t i = 0; i < hqz.size(); ++i)
    hqz[i] = static_cast<uint8_t>(((5 + (i % 6)) & 0xFu) | (((6 + (i % 5)) & 0xFu) << 4));

  std::vector<float> ref(M * N, 0.0f);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        const uint8_t b = hqw[n * (K / 2) + (k / 2)];
        const int q = (k & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
        const int g = k / GS;
        const uint8_t zb = hqz[n * ((NG + 1) / 2) + (g / 2)];
        const int z = (g & 1) ? ((zb >> 4) & 0xF) : (zb & 0xF);
        const double w = (double(q) - double(z)) * double(__half2float(hsc[n * NG + g]));
        acc += double(__half2float(ha[m * K + k])) * w;
      }
      ref[m * N + n] = static_cast<float>(acc);
    }

  void *da, *dqw_raw, *dsc_raw, *dqz_raw, *dqw_qpn, *dsc_qpn, *dqz_qpn, *dout, *dws;
  CHECK_CUDA(cudaMalloc(&da, ha.size() * 2));
  CHECK_CUDA(cudaMalloc(&dqw_raw, hqw.size()));
  CHECK_CUDA(cudaMalloc(&dsc_raw, hsc.size() * 2));
  CHECK_CUDA(cudaMalloc(&dqz_raw, hqz.size()));
  CHECK_CUDA(cudaMalloc(&dqw_qpn, hqw.size()));
  CHECK_CUDA(cudaMalloc(&dsc_qpn, hsc.size() * 2));
  CHECK_CUDA(cudaMalloc(&dqz_qpn, hqz.size()));
  CHECK_CUDA(cudaMalloc(&dout, M * N * 2));
  CHECK_CUDA(cudaMalloc(&dws, 16 * 1024 * 1024));
  CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqw_raw, hqw.data(), hqw.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsc_raw, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqz_raw, hqz.data(), hqz.size(), cudaMemcpyHostToDevice));

  CHECK_OK(onecat_repack_wna16_to_qpn(sess, dqw_raw, dsc_raw, dqz_raw,
                                      dqw_qpn, dsc_qpn, dqz_qpn, N, K, 4, GS,
                                      true, false, stream));
  for (int tm : {1, 5}) {
    OnecatGemmWna16Desc wd{};
    wd.input = da; wd.qweight = dqw_qpn; wd.scales = dsc_qpn; wd.qzeros = dqz_qpn;
    wd.output = dout; wd.workspace = dws; wd.workspace_bytes = 16 * 1024 * 1024;
    wd.m = tm; wd.n = N; wd.k = K; wd.bits = 4; wd.group_size = GS;
    wd.has_zero_point = true; wd.zeros_are_fp16 = false;
    wd.layout = ONECAT_LAYOUT_AWQ_QPN;
    CHECK_OK(onecat_gemm_wna16(sess, &wd, stream));
    CHECK_OK(onecat_stream_sync(stream));
    std::vector<__half> ho(tm * N);
    CHECK_CUDA(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int i = 0; i < tm * N; ++i)
      max_err = std::fmax(max_err, std::fabs(__half2float(ho[i]) - ref[i]));
    if (max_err > 5e-2f) {
      std::fprintf(stderr, "WNA16 AWQ_QPN M=%d parity FAIL: max_err=%f\n", tm, max_err);
      std::exit(1);
    }
    std::printf("[PASS] wna16_awq_qpn M=%d N=%d K=%d max_err=%.5f\n", tm, N, K, max_err);
  }

  const int BN = 17408, BK = 5120, BNG = BK / 128;
  void *ba, *bw, *bs, *bz, *bo;
  const size_t wbytes = size_t(BN) * (BK / 2);
  const size_t sbytes = size_t(BN) * BNG * 2;
  const size_t zbytes = size_t(BN) * ((BNG + 1) / 2);
  CHECK_CUDA(cudaMalloc(&ba, 8 * BK * 2));
  CHECK_CUDA(cudaMalloc(&bw, wbytes));
  CHECK_CUDA(cudaMalloc(&bs, sbytes));
  CHECK_CUDA(cudaMalloc(&bz, zbytes));
  CHECK_CUDA(cudaMalloc(&bo, 8 * BN * 2));
  CHECK_CUDA(cudaMemset(ba, 0, 8 * BK * 2));
  CHECK_CUDA(cudaMemset(bw, 0, wbytes));
  CHECK_CUDA(cudaMemset(bs, 0, sbytes));
  CHECK_CUDA(cudaMemset(bz, 0, zbytes));
  for (int bm : {1, 5, 8}) {
    OnecatGemmWna16Desc wd{};
    wd.input = ba; wd.qweight = bw; wd.scales = bs; wd.qzeros = bz;
    wd.output = bo; wd.workspace = dws; wd.workspace_bytes = 16 * 1024 * 1024;
    wd.m = bm; wd.n = BN; wd.k = BK; wd.bits = 4; wd.group_size = 128;
    wd.has_zero_point = true; wd.zeros_are_fp16 = false;
    wd.layout = ONECAT_LAYOUT_AWQ_QPN;
    for (int i = 0; i < 10; ++i) CHECK_OK(onecat_gemm_wna16(sess, &wd, stream));
    CHECK_OK(onecat_stream_sync(stream));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) CHECK_OK(onecat_gemm_wna16(sess, &wd, stream));
    CHECK_OK(onecat_stream_sync(stream));
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    double gb_s = (double(wbytes + sbytes + zbytes) * 100.0) / (ms * 1e6);
    std::printf("[ROOFLINE] WNA16 AWQ_QPN M=%d (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 616)\n",
                bm, ms / 100.0, gb_s, 100.0 * gb_s / kRtx2080TiPeakGbps);
  }
  cudaFree(ba); cudaFree(bw); cudaFree(bs); cudaFree(bz); cudaFree(bo);
  cudaFree(da); cudaFree(dqw_raw); cudaFree(dsc_raw); cudaFree(dqz_raw);
  cudaFree(dqw_qpn); cudaFree(dsc_qpn); cudaFree(dqz_qpn); cudaFree(dout); cudaFree(dws);
}

static void test_paged_attn_and_prefill(OnecatSession sess, OnecatStream stream) {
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
    const int probe_rows[] = {0, 1, 15, 63, 127, Q - 2, Q - 1};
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
    if (max_err > 2e-3f) {
      std::fprintf(stderr, "FA2 SM75 Prefill FAIL (D=%d Hq=%d Hkv=%d Q=%d past=%d swa=%d): max_err=%f\n",
                   D, Hq, Hkv, Q, past, swa, max_err);
      std::exit(1);
    }
    std::printf("[PASS] fa2_sm75_prefill D=%d Hq=%d Hkv=%d Q=%d past=%d swa=%d max_err=%.5f\n",
                D, Hq, Hkv, Q, past, swa, max_err);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dws);
    cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl);
  };
  check_case(128, 16, 1, 256, 0, 0);
  check_case(128, 16, 1, 256, 2048, 512);
  check_case(256, 8, 1, 256, 4096, 0);
  check_case(256, 12, 2, 256, 4096, 0);
}

static void test_gqa_splitk_decode_and_roofline(OnecatSession sess,
                                                OnecatStream stream) {
  constexpr int BS = 16;
  auto check_case = [&](bool is_qsa, int D, int Hq, int Hkv, int kv_len,
                        int swa) {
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
    int32_t hsl[1] = {kv_len}, hqsl5[2] = {0, M}, hqsl1[2] = {0, 1};
    std::vector<int32_t> ht2s(M, 0), hpos(M);
    for (int t = 0; t < M; ++t) hpos[t] = kv_len - M + t;

    __half *dq, *dg, *dk, *dv, *dout5, *dout1;
    void* dws;
    int32_t *dbt, *dsl, *dqsl5, *dqsl1, *dt2s, *dpos;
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
    CHECK_CUDA(cudaMemcpy(dqsl5, hqsl5, 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl1, hqsl1, 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dt2s, ht2s.data(), M * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dpos, hpos.data(), M * 4, cudaMemcpyHostToDevice));

    if (is_qsa) {
      OnecatQsaDenseDecodeDesc d5{};
      d5.q = dq; d5.k_cache = dk; d5.v_cache = dv; d5.block_table = dbt;
      d5.token_to_seq = dt2s; d5.seq_lens = dsl; d5.query_positions = dpos;
      d5.q_gate = dg; d5.output = dout5; d5.workspace = dws;
      d5.workspace_bytes = ws_bytes; d5.num_seqs = 1; d5.num_tokens = M;
      d5.max_blocks_per_seq = NB; d5.num_q_heads = Hq; d5.num_kv_heads = Hkv;
      d5.block_size = BS; d5.softmax_scale = scale; d5.max_dense_kv_len = 0;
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
      if (__half_as_ushort(ho5[(M - 1) * Hq * D + i]) != __half_as_ushort(ho1[i]))
        ++bit_diffs;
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
        for (int d = 0; d < D; ++d)
          dot += __half2float(hq[(t * Hq + h) * D + d]) * __half2float(hk[base + d]);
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
      std::fprintf(stderr, "GQA SplitK SM75 FAIL (qsa=%d D=%d kv=%d): bit_diffs=%d max_err=%f\n",
                   is_qsa ? 1 : 0, D, kv_len, bit_diffs, max_err);
      std::exit(1);
    }
    std::printf("[PASS] gqa_splitk_sm75 qsa=%d D=%d Hq=%d Hkv=%d kv=%d swa=%d bit_diffs=0 max_err=%.5f\n",
                is_qsa ? 1 : 0, D, Hq, Hkv, kv_len, swa, max_err);
    cudaFree(dq); cudaFree(dg); cudaFree(dk); cudaFree(dv);
    cudaFree(dout5); cudaFree(dout1); cudaFree(dws);
    cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl5); cudaFree(dqsl1);
    cudaFree(dt2s); cudaFree(dpos);
  };
  check_case(true, 256, 8, 1, 257, 0);
  check_case(true, 256, 8, 1, 2049, 0);
  check_case(false, 256, 12, 2, 2049, 0);
  check_case(false, 128, 16, 1, 2049, 512);

  // 256K GDDR6 roofline benchmark
  auto bench_256k = [&](bool is_qsa, const char* tag, int D, int Hq, int Hkv) {
    constexpr int KV = 262144;
    const int NB = KV / BS;
    const size_t kv_bytes = static_cast<size_t>(KV) * Hkv * D * 2;
    const size_t ws_bytes = 32 * 1024 * 1024;
    __half *dq, *dk, *dv, *dout;
    void* dws;
    int32_t *dbt, *dsl, *dqsl, *dt2s, *dpos;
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
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count() / ITERS;
    double gbps = (2.0 * static_cast<double>(kv_bytes) / 1e9) / (ms * 1e-3);
    std::printf("[ROOFLINE] 256K %s (D=%d Hq=%d Hkv=%d): %.3f ms/layer (%.1f GB/s = %.1f%% of 616)\n",
                tag, D, Hq, Hkv, ms, gbps, 100.0 * gbps / kRtx2080TiPeakGbps);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dws);
    cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl); cudaFree(dt2s); cudaFree(dpos);
  };
  bench_256k(true, "Qwen3.5-QSA-Dense", 256, 8, 1);
  bench_256k(false, "Qwen3.8-Paged", 256, 12, 2);
  bench_256k(false, "Muse30B-Paged", 128, 16, 1);
}

int main() {
  test_backend_info();
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  test_fp16_m8_parity(sess, stream);
  test_fp8_gemm_and_roofline(sess, stream);
  test_nvfp4_and_roofline(sess, stream);
  test_wna16_awq_qpn_and_roofline(sess, stream);
  test_paged_attn_and_prefill(sess, stream);
  test_gqa_splitk_decode_and_roofline(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("[ALL SM75 KERNEL PARITY & ROOFLINE TESTS PASSED]\n");
  return 0;
}
