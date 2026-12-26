// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — SM70 Per-Channel FP8-QPN8 CTest (decode, batch, tiled,
// prefill cuBLASLt NN, fused GDN QKVZ+BA, MultiOut QKV+Gate, fused SiLU-Mul).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

namespace {

#define CHECK_OK(expr)                                                       \
  do {                                                                       \
    OnecatStatus _st = (expr);                                               \
    if (_st != ONECAT_OK) {                                                  \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,          \
                   __LINE__, #expr, int(_st), onecat_last_error());          \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

#define CHECK_CUDA(expr)                                                     \
  do {                                                                       \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                   cudaGetErrorString(_e));                                  \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

float fp8_e4m3_to_f32_host(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t man = b & 0x7u;
  if (exp == 0xFu && man == 0x7u) return 0.0f;
  float v = 0.0f;
  if (exp == 0u) {
    v = std::ldexp(static_cast<float>(man), -9);
  } else {
    v = std::ldexp(1.0f + static_cast<float>(man) / 8.0f,
                   static_cast<int>(exp) - 7);
  }
  return sign ? -v : v;
}

uint8_t rand_fp8(std::mt19937& rng) {
  // Keep valid E4M3 codes excluding NaN (0x7F/0xFF), covering normal & subnormal.
  static constexpr uint8_t kTable[] = {
      0x00, 0x04, 0x18, 0x20, 0x28, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0x48,
      0x84, 0x98, 0xA0, 0xA8, 0xB0, 0xB4, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8};
  return kTable[rng() % (sizeof(kTable) / sizeof(kTable[0]))];
}

struct PerChannelWeights {
  int n, k;
  std::vector<uint8_t> raw;
  std::vector<float> scales;
  void* d_qpn8 = nullptr;
  void* d_scales = nullptr;

  void init(int n_, int k_, bool tiny_scales, std::mt19937& rng,
            OnecatStream stream) {
    n = n_;
    k = k_;
    raw.resize(static_cast<size_t>(n) * k);
    scales.resize(n);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = rand_fp8(rng);
    std::uniform_real_distribution<float> dist(tiny_scales ? 1e-5f : 5e-4f,
                                               tiny_scales ? 2e-4f : 5e-3f);
    for (int r = 0; r < n; ++r) scales[r] = dist(rng);

    void* d_raw = nullptr;
    CHECK_CUDA(cudaMalloc(&d_raw, raw.size()));
    CHECK_CUDA(cudaMalloc(&d_qpn8, raw.size()));
    CHECK_CUDA(cudaMalloc(&d_scales, static_cast<size_t>(n) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scales, scales.data(),
                          static_cast<size_t>(n) * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_raw, d_qpn8, 1, n, k, stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaFree(d_raw));
  }

  void destroy() {
    if (d_qpn8) cudaFree(d_qpn8);
    if (d_scales) cudaFree(d_scales);
    d_qpn8 = nullptr;
    d_scales = nullptr;
  }
};

std::vector<__half> make_input(int m, int k, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<__half> out(static_cast<size_t>(m) * k);
  for (auto& h : out) h = __float2half(dist(rng));
  return out;
}

double ref_dot(const std::vector<__half>& a, int row, const PerChannelWeights& w,
               int col) {
  double acc = 0.0;
  const __half* ar = a.data() + static_cast<size_t>(row) * w.k;
  const uint8_t* wr = w.raw.data() + static_cast<size_t>(col) * w.k;
  for (int j = 0; j < w.k; ++j) {
    acc += static_cast<double>(__half2float(ar[j])) *
           static_cast<double>(fp8_e4m3_to_f32_host(wr[j]));
  }
  return acc * static_cast<double>(w.scales[col]);
}

void verify_subset(const char* tag, const std::vector<__half>& got,
                   const std::vector<__half>& a, const PerChannelWeights& w,
                   int m, int col_off, int ld_out, const std::vector<__half>* bias,
                   double tol_abs, double tol_rel) {
  double max_abs = 0.0;
  double max_rel = 0.0;
  const int step_r = (m > 16) ? (m / 11) : 1;
  const int step_c = (w.n > 64) ? (w.n / 37) : 1;
  for (int r = 0; r < m; r += step_r) {
    for (int c = 0; c < w.n; c += step_c) {
      double ref = ref_dot(a, r, w, c);
      if (bias) ref += static_cast<double>(__half2float((*bias)[c]));
      const float g = __half2float(got[static_cast<size_t>(r) * ld_out + col_off + c]);
      if (!std::isfinite(g)) {
        std::fprintf(stderr, "FAIL %s: non-finite at (%d,%d)\n", tag, r, c);
        std::exit(1);
      }
      const double err = std::fabs(static_cast<double>(g) - ref);
      const double rel = err / std::max(1e-4, std::fabs(ref));
      max_abs = std::max(max_abs, err);
      max_rel = std::max(max_rel, rel);
    }
  }
  if (max_abs > tol_abs && max_rel > tol_rel) {
    std::fprintf(stderr,
                 "FAIL %s (M=%d N=%d K=%d): max_abs=%.6f max_rel=%.6f\n", tag,
                 m, w.n, w.k, max_abs, max_rel);
    std::exit(1);
  }
  std::printf("PASS %-36s M=%-3d N=%-5d K=%-5d max_abs=%.5f max_rel=%.5f\n",
              tag, m, w.n, w.k, max_abs, max_rel);
}

void test_gemm_fp8_cases(OnecatSession sess, OnecatStream stream, void* d_ws,
                         size_t ws_bytes, std::mt19937& rng) {
  struct Case {
    const char* name;
    int n, k;
    bool tiny;
  };
  const Case cases[] = {
      {"per_ch_qpn8 o_proj_tp4", 5120, 1536, false},
      {"per_ch_qpn8 down_proj_tp4", 5120, 4352, false},
      {"per_ch_qpn8 qkvz_tp4", 4096, 5120, false},
      {"per_ch_qpn8 tiny_scales", 1024, 1536, true},
  };
  const int ms[] = {1, 5, 8, 16, 20, 32, 48, 64, 80, 128, 300};
  for (const auto& cs : cases) {
    PerChannelWeights w;
    w.init(cs.n, cs.k, cs.tiny, rng, stream);
    std::vector<__half> h_bias(cs.n);
    for (int i = 0; i < cs.n; ++i) h_bias[i] = __float2half(0.05f * ((i % 7) - 3));
    void* d_bias = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bias, static_cast<size_t>(cs.n) * sizeof(__half)));
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(),
                          static_cast<size_t>(cs.n) * sizeof(__half),
                          cudaMemcpyHostToDevice));
    for (int m : ms) {
      auto h_a = make_input(m, cs.k, rng);
      void *d_a = nullptr, *d_out = nullptr;
      CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(m) * cs.n * sizeof(__half)));
      CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half),
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaDeviceSynchronize());
      OnecatGemmFp8Desc d{};
      d.input = d_a;
      d.weight_codes = w.d_qpn8;
      d.weight_scales = w.d_scales;
      d.output = d_out;
      d.workspace = d_ws;
      d.workspace_bytes = ws_bytes;
      d.m = m;
      d.n = cs.n;
      d.k = cs.k;
      d.block_n = 1;
      d.block_k = cs.k;
      d.layout = ONECAT_LAYOUT_FP8_QPN8;
      CHECK_OK(onecat_gemm_fp8(sess, &d, stream));
      CHECK_OK(onecat_session_sync(sess));
      std::vector<__half> h_out(static_cast<size_t>(m) * cs.n);
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost));
      verify_subset(cs.name, h_out, h_a, w, m, 0, cs.n, nullptr, 2e-2, 2e-2);

      // Also exercise bias fallback (`fp8_qpn8_hmma_sm70_kernel`) on small M.
      if (!cs.tiny && (m == 1 || m == 8 || m == 16)) {
        d.bias = d_bias;
        CHECK_OK(onecat_gemm_fp8(sess, &d, stream));
        CHECK_OK(onecat_session_sync(sess));
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half),
                              cudaMemcpyDeviceToHost));
        verify_subset("per_ch_qpn8_bias", h_out, h_a, w, m, 0, cs.n, &h_bias,
                      2e-2, 2e-2);
      }
      CHECK_CUDA(cudaFree(d_a));
      CHECK_CUDA(cudaFree(d_out));
    }
    CHECK_CUDA(cudaFree(d_bias));
    w.destroy();
  }
}

void test_dense_ex_fused_cases(OnecatSession sess, OnecatStream stream,
                               void* d_ws, size_t ws_bytes, std::mt19937& rng) {
  // 1. Fused GDN QKVZ + FP16 BA single-wave (N=4096, n_ba=24, K=5120)
  {
    PerChannelWeights w;
    w.init(4096, 5120, false, rng, stream);
    const int n_ba = 24;
    auto h_ba_w = make_input(n_ba, 5120, rng);
    void* d_ba_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ba_w, h_ba_w.size() * sizeof(__half)));
    CHECK_CUDA(cudaMemcpy(d_ba_w, h_ba_w.data(), h_ba_w.size() * sizeof(__half),
                          cudaMemcpyHostToDevice));
    for (int m : {1, 5, 8, 16, 20, 32, 64, 80, 128}) {
      auto h_a = make_input(m, 5120, rng);
      void *d_a = nullptr, *d_out = nullptr, *d_ba = nullptr;
      CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(m) * 4096 * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_ba, static_cast<size_t>(m) * n_ba * sizeof(__half)));
      CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half),
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaDeviceSynchronize());
      const void* wc[1] = {w.d_qpn8};
      const void* ws_p[1] = {w.d_scales};
      const void* wz[1] = {nullptr};
      float gs[1] = {1.0f};
      void* outs[1] = {d_out};
      int32_t wn[1] = {4096};
      int32_t on[1] = {4096};
      OnecatDenseLinearExDesc ex{};
      ex.a_fp16 = d_a;
      ex.w_codes = wc;
      ex.w_scales = ws_p;
      ex.w_zeros = wz;
      ex.global_scales = gs;
      ex.outputs = outs;
      ex.w_n_list = wn;
      ex.out_n_list = on;
      ex.workspace = d_ws;
      ex.workspace_bytes = ws_bytes;
      ex.num_weights = 1;
      ex.num_outs = 1;
      ex.m = m;
      ex.k = 5120;
      ex.block_n = 1;
      ex.block_k = 5120;
      ex.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      ex.layout = ONECAT_LAYOUT_FP8_QPN8;
      ex.ba_fp16_weight = d_ba_w;
      ex.out_ba = d_ba;
      ex.n_ba = n_ba;
      CHECK_OK(onecat_dense_linear_ex(sess, &ex, stream));
      CHECK_OK(onecat_session_sync(sess));
      std::vector<__half> h_out(static_cast<size_t>(m) * 4096);
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost));
      verify_subset("dense_ex_gdn_qkvz_ba", h_out, h_a, w, m, 0, 4096, nullptr,
                    2e-2, 2e-2);
      CHECK_CUDA(cudaFree(d_a));
      CHECK_CUDA(cudaFree(d_out));
      CHECK_CUDA(cudaFree(d_ba));
    }
    CHECK_CUDA(cudaFree(d_ba_w));
    w.destroy();
  }

  // 2. Full-Attn 4-way MultiOut (q=1536, gate=1536, k=256, v=256, K=5120)
  {
    PerChannelWeights w;
    w.init(3584, 5120, false, rng, stream);
    for (int m : {1, 5, 8, 16, 20, 32, 64, 80, 128}) {
      auto h_a = make_input(m, 5120, rng);
      void *d_a = nullptr, *d_q = nullptr, *d_g = nullptr, *d_k = nullptr,
           *d_v = nullptr;
      CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(m) * 1536 * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_g, static_cast<size_t>(m) * 1536 * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_k, static_cast<size_t>(m) * 256 * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_v, static_cast<size_t>(m) * 256 * sizeof(__half)));
      CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half),
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaDeviceSynchronize());
      const void* wc[1] = {w.d_qpn8};
      const void* ws_p[1] = {w.d_scales};
      const void* wz[1] = {nullptr};
      float gs[1] = {1.0f};
      void* outs[4] = {d_q, d_g, d_k, d_v};
      int32_t wn[1] = {3584};
      int32_t on[4] = {1536, 1536, 256, 256};
      OnecatDenseLinearExDesc ex{};
      ex.a_fp16 = d_a;
      ex.w_codes = wc;
      ex.w_scales = ws_p;
      ex.w_zeros = wz;
      ex.global_scales = gs;
      ex.outputs = outs;
      ex.w_n_list = wn;
      ex.out_n_list = on;
      ex.workspace = d_ws;
      ex.workspace_bytes = ws_bytes;
      ex.num_weights = 1;
      ex.num_outs = 4;
      ex.m = m;
      ex.k = 5120;
      ex.block_n = 1;
      ex.block_k = 5120;
      ex.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      ex.layout = ONECAT_LAYOUT_FP8_QPN8;
      CHECK_OK(onecat_dense_linear_ex(sess, &ex, stream));
      CHECK_OK(onecat_session_sync(sess));
      std::vector<__half> h_v(static_cast<size_t>(m) * 256);
      CHECK_CUDA(cudaMemcpy(h_v.data(), d_v, h_v.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost));
      double max_abs = 0.0;
      for (int r = 0; r < m; r += std::max(1, m / 5)) {
        for (int c = 0; c < 256; c += 17) {
          const double ref = ref_dot(h_a, r, w, 3328 + c);
          const double got = __half2float(h_v[static_cast<size_t>(r) * 256 + c]);
          max_abs = std::max(max_abs, std::fabs(got - ref));
        }
      }
      if (max_abs > 2e-2) {
        std::fprintf(stderr, "FAIL dense_ex_multiout4 M=%d max_abs=%.5f\n", m,
                     max_abs);
        std::exit(1);
      }
      std::printf("PASS %-36s M=%-3d N=3584  K=5120  max_abs=%.5f\n",
                  "dense_ex_full_attn_split4", m, max_abs);
      CHECK_CUDA(cudaFree(d_a));
      CHECK_CUDA(cudaFree(d_q));
      CHECK_CUDA(cudaFree(d_g));
      CHECK_CUDA(cudaFree(d_k));
      CHECK_CUDA(cudaFree(d_v));
    }
    w.destroy();
  }

  // 3. Fused MLP gate_up + SiLU-Mul (layers 56..63 TP4: N_w=8704 -> N_out=4352, K=5120)
  {
    PerChannelWeights w;
    w.init(8704, 5120, false, rng, stream);
    for (int m : {1, 5, 8, 16, 20, 32, 64, 80, 128}) {
      auto h_a = make_input(m, 5120, rng);
      void *d_a = nullptr, *d_out = nullptr;
      CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(m) * 4352 * sizeof(__half)));
      CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half),
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaDeviceSynchronize());
      const void* wc[1] = {w.d_qpn8};
      const void* ws_p[1] = {w.d_scales};
      const void* wz[1] = {nullptr};
      float gs[1] = {1.0f};
      void* outs[1] = {d_out};
      int32_t wn[1] = {8704};
      int32_t on[1] = {4352};
      OnecatDenseLinearExDesc ex{};
      ex.a_fp16 = d_a;
      ex.w_codes = wc;
      ex.w_scales = ws_p;
      ex.w_zeros = wz;
      ex.global_scales = gs;
      ex.outputs = outs;
      ex.w_n_list = wn;
      ex.out_n_list = on;
      ex.workspace = d_ws;
      ex.workspace_bytes = ws_bytes;
      ex.num_weights = 1;
      ex.num_outs = 1;
      ex.m = m;
      ex.k = 5120;
      ex.block_n = 1;
      ex.block_k = 5120;
      ex.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      ex.layout = ONECAT_LAYOUT_FP8_QPN8;
      ex.fuse_silu_mul = true;
      CHECK_OK(onecat_dense_linear_ex(sess, &ex, stream));
      CHECK_OK(onecat_session_sync(sess));
      std::vector<__half> h_out(static_cast<size_t>(m) * 4352);
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost));
      double max_abs = 0.0;
      for (int r = 0; r < m; r += std::max(1, m / 5)) {
        for (int c = 0; c < 4352; c += 137) {
          const double g = ref_dot(h_a, r, w, c);
          const double u = ref_dot(h_a, r, w, 4352 + c);
          const double ref = (g / (1.0 + std::exp(-g))) * u;
          const double got = __half2float(h_out[static_cast<size_t>(r) * 4352 + c]);
          max_abs = std::max(max_abs, std::fabs(got - ref));
        }
      }
      if (max_abs > 3e-2) {
        std::fprintf(stderr, "FAIL dense_ex_silu_mul M=%d max_abs=%.5f\n", m,
                     max_abs);
        std::exit(1);
      }
      std::printf("PASS %-36s M=%-3d N=4352  K=5120  max_abs=%.5f\n",
                  "dense_ex_mlp_silu_mul", m, max_abs);
      CHECK_CUDA(cudaFree(d_a));
      CHECK_CUDA(cudaFree(d_out));
    }
    w.destroy();
  }

  // 4. Per-Channel FP8 DirectPush TP4 (out_proj N=5120, K=1536 & down_proj K=4352)
  for (int k_dp : {1536, 4352}) {
    PerChannelWeights w;
    w.init(5120, k_dp, false, rng, stream);
    uint32_t* d_gen = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gen, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_gen, 0, sizeof(uint32_t)));
    for (int m : {20, 32, 64, 80, 128}) {
      auto h_a = make_input(m, k_dp, rng);
      const size_t out_bytes = static_cast<size_t>(m) * 5120 * sizeof(__half);
      void *d_a = nullptr, *d_out = nullptr;
      void *s0[3] = {}, *s1[3] = {};
      CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_out, out_bytes));
      for (int p = 0; p < 3; ++p) {
        CHECK_CUDA(cudaMalloc(&s0[p], out_bytes));
        CHECK_CUDA(cudaMalloc(&s1[p], out_bytes));
        CHECK_CUDA(cudaMemset(s1[p], 0, out_bytes));
      }
      CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half),
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      const void* wc[1] = {w.d_qpn8};
      const void* ws_p[1] = {w.d_scales};
      const void* wz[1] = {nullptr};
      float gs[1] = {1.0f};
      void* outs[1] = {d_out};
      int32_t wn[1] = {5120};
      int32_t on[1] = {5120};
      OnecatDenseLinearExDesc ex{};
      ex.a_fp16 = d_a;
      ex.w_codes = wc;
      ex.w_scales = ws_p;
      ex.w_zeros = wz;
      ex.global_scales = gs;
      ex.outputs = outs;
      ex.w_n_list = wn;
      ex.out_n_list = on;
      ex.workspace = d_ws;
      ex.workspace_bytes = ws_bytes;
      ex.num_weights = 1;
      ex.num_outs = 1;
      ex.m = m;
      ex.k = k_dp;
      ex.block_n = 1;
      ex.block_k = k_dp;
      ex.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      ex.layout = ONECAT_LAYOUT_FP8_QPN8;
      ex.push_world_size = 4;
      ex.push_gen = d_gen;
      ex.slot0_peer0 = s0[0];
      ex.slot0_peer1 = s0[1];
      ex.slot0_peer2 = s0[2];
      ex.slot1_peer0 = s1[0];
      ex.slot1_peer1 = s1[1];
      ex.slot1_peer2 = s1[2];
      CHECK_OK(onecat_dense_linear_ex(sess, &ex, stream));
      CHECK_OK(onecat_session_sync(sess));
      std::vector<__half> h_out(static_cast<size_t>(m) * 5120);
      std::vector<__half> h_p(static_cast<size_t>(m) * 5120);
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
      verify_subset("dense_ex_fp8_rows_dp4", h_out, h_a, w, m, 0, 5120, nullptr,
                    2e-2, 2e-2);
      for (int p = 0; p < 3; ++p) {
        CHECK_CUDA(cudaMemcpy(h_p.data(), s1[p], out_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_out.data(), h_p.data(), out_bytes) != 0) {
          std::fprintf(stderr, "FAIL fp8_rows_dp4 peer %d mismatch M=%d K=%d\n",
                       p, m, k_dp);
          std::exit(1);
        }
      }
      CHECK_CUDA(cudaFree(d_a));
      CHECK_CUDA(cudaFree(d_out));
      for (int p = 0; p < 3; ++p) {
        CHECK_CUDA(cudaFree(s0[p]));
        CHECK_CUDA(cudaFree(s1[p]));
      }
    }
    CHECK_CUDA(cudaFree(d_gen));
    w.destroy();
  }

  // 5. INT8-QPN8 row-streamed DFlash2 shapes (m8_qkv split3, m8_o alpha=1/256, m8_fc K=25600)
  {
    struct Int8Case {
      const char* name;
      int n, k, num_outs;
      int32_t ns[3];
      float alpha;
    };
    const Int8Case icases[] = {
        {"int8_rows_m8_qkv", 1536, 5120, 3, {1024, 256, 256}, 1.0f},
        {"int8_rows_m8_o", 5120, 1024, 1, {5120, 0, 0}, 1.0f / 256.0f},
        {"int8_rows_m8_gate_up", 8704, 5120, 1, {8704, 0, 0}, 1.0f},
        {"int8_rows_m8_fc", 5120, 25600, 1, {5120, 0, 0}, 1.0f},
    };
    for (const auto& cs : icases) {
      auto h_w = make_input(cs.n, cs.k, rng);
      void *d_w = nullptr, *d_codes = nullptr, *d_sc = nullptr;
      CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_codes, static_cast<size_t>(cs.n) * cs.k));
      CHECK_CUDA(cudaMalloc(
          &d_sc, static_cast<size_t>(cs.k / 128) * cs.n * sizeof(__half)));
      CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__half),
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      const void* srcs[1] = {d_w};
      int32_t sn[1] = {cs.n};
      CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(srcs, sn, 1, d_codes, d_sc,
                                                cs.k, stream));
      CHECK_OK(onecat_session_sync(sess));
      for (int m : {20, 32, 64, 128}) {
        auto h_a = make_input(m, cs.k, rng);
        void *d_a = nullptr, *d_ref = nullptr;
        void* d_outs[3] = {};
        CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_ref, static_cast<size_t>(m) * cs.n * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int o = 0; o < cs.num_outs; ++o) {
          CHECK_CUDA(cudaMalloc(
              &d_outs[o], static_cast<size_t>(m) * cs.ns[o] * sizeof(__half)));
        }
        OnecatGemmFp16Desc ref_d{};
        ref_d.a = d_a;
        ref_d.b = d_w;
        ref_d.c = d_ref;
        ref_d.m = m;
        ref_d.n = cs.n;
        ref_d.k = cs.k;
        ref_d.alpha = cs.alpha;
        ref_d.accumulate_fp32 = true;
        CHECK_OK(onecat_gemm_fp16(sess, &ref_d, stream));
        OnecatGemmInt8Qpn8Desc qd{};
        qd.a = d_a;
        qd.codes = d_codes;
        qd.scales_f16 = d_sc;
        qd.outputs = d_outs;
        qd.n_list = cs.ns;
        qd.num_outs = cs.num_outs;
        qd.m = m;
        qd.k = cs.k;
        qd.alpha = cs.alpha;
        CHECK_OK(onecat_gemm_int8_qpn8_sm70(&qd, stream));
        CHECK_OK(onecat_session_sync(sess));
        std::vector<__half> h_ref(static_cast<size_t>(m) * cs.n);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(__half),
                              cudaMemcpyDeviceToHost));
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        int col_off = 0;
        for (int o = 0; o < cs.num_outs; ++o) {
          std::vector<__half> h_o(static_cast<size_t>(m) * cs.ns[o]);
          CHECK_CUDA(cudaMemcpy(h_o.data(), d_outs[o], h_o.size() * sizeof(__half),
                                cudaMemcpyDeviceToHost));
          for (int r = 0; r < m; r += std::max(1, m / 8)) {
            for (int c = 0; c < cs.ns[o]; c += 7) {
              const double rf = __half2float(h_ref[static_cast<size_t>(r) * cs.n + col_off + c]);
              const double gt = __half2float(h_o[static_cast<size_t>(r) * cs.ns[o] + c]);
              sum_sq_err += (gt - rf) * (gt - rf);
              sum_sq_ref += rf * rf;
            }
          }
          col_off += cs.ns[o];
          CHECK_CUDA(cudaFree(d_outs[o]));
        }
        const double rel_l2 = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
        if (rel_l2 > 1.5e-2) {
          std::fprintf(stderr, "FAIL %s M=%d rel_l2=%.5f\n", cs.name, m, rel_l2);
          std::exit(1);
        }
        std::printf("PASS %-36s M=%-3d N=%-5d K=%-5d rel_l2=%.5f\n", cs.name, m,
                    cs.n, cs.k, rel_l2);
        CHECK_CUDA(cudaFree(d_a));
        CHECK_CUDA(cudaFree(d_ref));
      }
      CHECK_CUDA(cudaFree(d_w));
      CHECK_CUDA(cudaFree(d_codes));
      CHECK_CUDA(cudaFree(d_sc));
    }
  }
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major,
              info.sm_minor);
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = onecat_session_compute_stream(sess);

  const size_t ws_bytes = 96ull * 1024 * 1024;
  void* d_ws = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));
  std::mt19937 rng(20261225);

  test_gemm_fp8_cases(sess, stream, d_ws, ws_bytes, rng);
  test_dense_ex_fused_cases(sess, stream, d_ws, ws_bytes, rng);

  CHECK_CUDA(cudaFree(d_ws));
  onecat_session_destroy(sess);
  std::printf("test_fp8_per_channel_qpn8: ALL PASSED\n");
  return 0;
}
