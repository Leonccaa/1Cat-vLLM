// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 Dual-GPU NVLink NV2 P2P Collective, Large-K FP8 & Vision TC Parity CTest.

#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_vision.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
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

// Verify Turing FP8 prefill accuracy for K > 6144 (where FP16 accumulation would overflow/drift).
static void test_fp8_large_k_prefill(OnecatSession sess, OnecatStream stream) {
  const int M = 64, N = 256, K = 8192;
  const int bn = 128, bk = 128;
  std::vector<__half> ha(M * K);
  std::vector<uint8_t> hw(N * K);
  std::vector<float> hs((N / bn) * (K / bk));
  for (int i = 0; i < M * K; ++i)
    ha[i] = __float2half(((i * 29 % 17) - 8) * 0.02f);
  for (int i = 0; i < N * K; ++i)
    hw[i] = f32_to_fp8_e4m3((((i * 19 % 11) - 5) * 0.125f));
  for (size_t i = 0; i < hs.size(); ++i) hs[i] = 0.6f + 0.05f * (i % 7);

  void *da, *dwraw, *dwqpn, *ds, *dout, *dws;
  CHECK_CUDA(cudaMalloc(&da, ha.size() * 2));
  CHECK_CUDA(cudaMalloc(&dwraw, hw.size()));
  CHECK_CUDA(cudaMalloc(&dwqpn, hw.size()));
  CHECK_CUDA(cudaMalloc(&ds, hs.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dout, M * N * 2));
  CHECK_CUDA(cudaMalloc(&dws, 32 * 1024 * 1024));
  CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dwraw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(ds, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));

  CHECK_OK(onecat_moe_fp8_qpn8_prepack(dwraw, dwqpn, 1, N, K, stream));
  OnecatGemmFp8Desc gd{};
  gd.input = da; gd.weight_codes = dwqpn; gd.weight_scales = ds;
  gd.output = dout; gd.workspace = dws; gd.workspace_bytes = 32 * 1024 * 1024;
  gd.m = M; gd.n = N; gd.k = K; gd.block_n = bn; gd.block_k = bk;
  gd.layout = ONECAT_LAYOUT_FP8_QPN8;
  CHECK_OK(onecat_gemm_fp8(sess, &gd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> ho(M * N);
  CHECK_CUDA(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int m = 0; m < M; m += 7) {
    for (int n = 0; n < N; n += 11) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        double sc = hs[(n / bn) * (K / bk) + (k / bk)];
        acc += double(__half2float(ha[m * K + k])) * double(fp8_e4m3_ref(hw[n * K + k])) * sc;
      }
      max_err = std::fmax(max_err, std::fabs(__half2float(ho[m * N + n]) - float(acc)));
    }
  }
  if (max_err > 5e-2f) {
    std::fprintf(stderr, "FP8 large-K prefill FAIL (K=%d): max_err=%f\n", K, max_err);
    std::exit(1);
  }
  std::printf("[PASS] fp8_large_k_prefill M=%d N=%d K=%d max_err=%.5f\n", M, N, K, max_err);
  cudaFree(da); cudaFree(dwraw); cudaFree(dwqpn); cudaFree(ds); cudaFree(dout); cudaFree(dws);
}

// Verify Vision TC varlen SDPA (D=64) matches exact FP32 vision SDPA.
static void test_vision_tc_sdpa(OnecatStream stream) {
  const int H = 16, D = 64;
  const int cu[3] = {0, 67, 196};
  const int T = cu[2];
  const size_t elems = static_cast<size_t>(T) * H * D;
  std::vector<__half> hq(elems), hk(elems), hv(elems);
  for (size_t i = 0; i < elems; ++i) {
    hq[i] = __float2half(0.15f * std::sin(static_cast<float>(i * 7 % 83)));
    hk[i] = __float2half(0.15f * std::cos(static_cast<float>(i * 11 % 79)));
    hv[i] = __float2half(0.15f * std::sin(static_cast<float>(i * 13 % 73)));
  }
  __half *dq, *dk, *dv, *do_ref, *do_tc;
  int32_t* dcu;
  CHECK_CUDA(cudaMalloc(&dq, elems * 2));
  CHECK_CUDA(cudaMalloc(&dk, elems * 2));
  CHECK_CUDA(cudaMalloc(&dv, elems * 2));
  CHECK_CUDA(cudaMalloc(&do_ref, elems * 2));
  CHECK_CUDA(cudaMalloc(&do_tc, elems * 2));
  CHECK_CUDA(cudaMalloc(&dcu, sizeof(cu)));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), elems * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, hk.data(), elems * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dv, hv.data(), elems * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dcu, cu, sizeof(cu), cudaMemcpyHostToDevice));

  OnecatVisionSdpaDesc desc{};
  desc.q = dq; desc.k = dk; desc.v = dv; desc.cu_seqlens = dcu;
  desc.total_tokens = T; desc.num_images = 2; desc.num_heads = H; desc.head_dim = D;
  desc.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
  desc.output = do_ref;
  CHECK_OK(onecat_vision_varlen_sdpa_fp16(&desc, stream));
  desc.output = do_tc;
  CHECK_OK(onecat_vision_varlen_sdpa_tc_fp16(&desc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> hr(elems), ht(elems);
  CHECK_CUDA(cudaMemcpy(hr.data(), do_ref, elems * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(ht.data(), do_tc, elems * 2, cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (size_t i = 0; i < elems; ++i)
    max_err = std::fmax(max_err, std::fabs(__half2float(hr[i]) - __half2float(ht[i])));
  if (max_err > 5e-3f) {
    std::fprintf(stderr, "Vision TC SDPA SM75 FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] vision_varlen_sdpa_tc_fp16 T=%d H=%d D=%d max_err=%.5f\n", T, H, D, max_err);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc); cudaFree(dcu);
}

// Verify Dual-GPU NVLink NV2 P2P AllReduce parity & latency/bandwidth roofline.
static void test_nv2_tp2_allreduce() {
  int ndev = 0;
  CHECK_CUDA(cudaGetDeviceCount(&ndev));
  if (ndev < 2) {
    std::printf("[SKIP] nv2_tp2_allreduce (only %d GPU detected)\n", ndev);
    return;
  }
  OnecatSession sess[2] = {};
  OnecatStream stream[2] = {};
  OnecatComm comm[2] = {};
  for (int r = 0; r < 2; ++r) {
    CHECK_OK(onecat_session_create(r, &sess[r]));
    CHECK_OK(onecat_stream_create(sess[r], 0, &stream[r]));
  }
  CHECK_OK(onecat_comm_create_local_p2p(sess, 2, comm));
  const bool has_nvlink = onecat_comm_has_nvlink_p2p(comm[0]);
  std::printf("[INFO] TP2 comm ready: has_nvlink_p2p=%d\n", has_nvlink ? 1 : 0);

  // Parity test on decode-sized [1, 5120] and prefill-sized [1024, 5120] buffers
  for (size_t count : {size_t(5120), size_t(4096 * 8), size_t(1024 * 5120)}) {
    __half* send_d[2] = {};
    __half* recv_d[2] = {};
    std::vector<__half> h0(count), h1(count);
    for (size_t i = 0; i < count; ++i) {
      h0[i] = __float2half(0.25f * float((i % 7) - 3));
      h1[i] = __float2half(0.5f * float((i % 5) - 2));
    }
    for (int r = 0; r < 2; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      CHECK_CUDA(cudaMalloc(&send_d[r], count * 2));
      CHECK_CUDA(cudaMalloc(&recv_d[r], count * 2));
      CHECK_CUDA(cudaMemcpy(send_d[r], r == 0 ? h0.data() : h1.data(), count * 2,
                            cudaMemcpyHostToDevice));
    }
    std::thread th[2];
    for (int r = 0; r < 2; ++r) {
      th[r] = std::thread([&, r]() {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_OK(onecat_comm_all_reduce(comm[r], send_d[r], recv_d[r], count,
                                        ONECAT_DTYPE_FP16, stream[r]));
        CHECK_OK(onecat_stream_sync(stream[r]));
      });
    }
    th[0].join(); th[1].join();

    for (int r = 0; r < 2; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      std::vector<__half> got(count);
      CHECK_CUDA(cudaMemcpy(got.data(), recv_d[r], count * 2, cudaMemcpyDeviceToHost));
      float max_err = 0.0f;
      for (size_t i = 0; i < count; i += (count > 65536 ? 17 : 1)) {
        float ref = __half2float(h0[i]) + __half2float(h1[i]);
        max_err = std::fmax(max_err, std::fabs(__half2float(got[i]) - ref));
      }
      if (max_err > 1e-2f) {
        std::fprintf(stderr, "NV2 TP2 AllReduce FAIL (rank=%d count=%zu): max_err=%f\n",
                     r, count, max_err);
        std::exit(1);
      }
    }

    // Latency / bandwidth benchmark (100 iters)
    auto run_bench = [&](int iters) {
      std::thread bt[2];
      for (int r = 0; r < 2; ++r) {
        bt[r] = std::thread([&, r]() {
          CHECK_CUDA(cudaSetDevice(r));
          for (int i = 0; i < iters; ++i) {
            CHECK_OK(onecat_comm_all_reduce(comm[r], send_d[r], recv_d[r], count,
                                            ONECAT_DTYPE_FP16, stream[r]));
          }
          CHECK_OK(onecat_stream_sync(stream[r]));
        });
      }
      bt[0].join(); bt[1].join();
    };
    run_bench(10);
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 100;
    run_bench(ITERS);
    double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count() / ITERS;
    double bytes = double(count) * 2.0;
    double gbps = (bytes / 1e9) / (us * 1e-6);
    std::printf("[ROOFLINE] TP2 NV2 AllReduce %zu FP16 (%.1f KiB): %.2f us/call (eff %.2f GB/s)\n",
                count, bytes / 1024.0, us, gbps);

    for (int r = 0; r < 2; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      cudaFree(send_d[r]);
      cudaFree(recv_d[r]);
    }
  }
  for (int r = 0; r < 2; ++r) {
    onecat_comm_destroy(comm[r]);
    onecat_stream_destroy(stream[r]);
    onecat_session_destroy(sess[r]);
  }
}

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  test_fp8_large_k_prefill(sess, stream);
  test_vision_tc_sdpa(stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  test_nv2_tp2_allreduce();
  std::printf("[ALL SM75 EXTENDED & NV2 TP2 TESTS PASSED]\n");
  return 0;
}
