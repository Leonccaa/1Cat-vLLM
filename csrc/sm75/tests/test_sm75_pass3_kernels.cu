// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Deterministic SM75 Pass #2/#3 Kernel Parity CTest:
//   1. WNA16 MoE Prefill TC (AWQ_QPN SwiGLU & ROW_MAJOR GeGLU, interior & tail)
//   2. Softcapped NVFP4 MoE (M=1 decode + M=37/64 grouped TC via weak Core-Hook)
//   3. Grouped NVFP4 MoE Prefill (QPN2 + shared expert + uint4 reduce)
//   4. Hyper-Connections Prefill (4-tok inj_proj, BM64/BN64 down_silu_inj, up_mix)
//   5. D=512 k_eq_v=true Paged Attention (GQA-8x FA2 prefill & Split-K decode)
//   6. D=128 Relative-Bias Paged Attention (SMEM s_rel prefill & Split-K decode)
//   7. Core Single-Pass Register-Cached Loop/Stack Norm (blend, pair, attn_res)

#include "onecat/ops_attention.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

namespace {

static constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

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

static float silu_ref(float x) { return x / (1.0f + std::exp(-x)); }

static float gelu_tanh_ref(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * x *
         (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

static float softcap_swiglu_ref(float g, float u, float gc, float uc) {
  float gf = (gc > 0.0f) ? (gc * std::tanh(g / gc)) : g;
  float uf = (uc > 0.0f) ? (uc * std::tanh(u / uc)) : u;
  float sig = 1.0f / (1.0f + std::exp(-g));  // Uncapped g inside sigmoid!
  return gf * sig * uf;
}

static void assert_close_f16(const char* name, const std::vector<__half>& got,
                             const std::vector<float>& ref, float tol) {
  float max_err = 0.0f;
  size_t worst = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    float g = __half2float(got[i]);
    if (!std::isfinite(g)) {
      std::fprintf(stderr, "FAIL %s: non-finite output at idx %zu\n", name, i);
      std::exit(1);
    }
    float err = std::fabs(g - ref[i]);
    if (err > max_err) {
      max_err = err;
      worst = i;
    }
  }
  if (max_err > tol) {
    std::fprintf(stderr,
                 "FAIL %s: max_err=%.5f > tol=%.5f (idx=%zu got=%.5f ref=%.5f)\n",
                 name, max_err, tol, worst, __half2float(got[worst]),
                 ref[worst]);
    std::exit(1);
  }
  std::printf("[PASS] %-42s max_err=%.5f (tol=%.4f)\n", name, max_err, tol);
}

// ============================================================================
// 1. WNA16 MoE Prefill TC (ROW_MAJOR GeGLU + AWQ_QPN SwiGLU, M=37 tail & 64)
// ============================================================================
static void run_moe_wna16_case(OnecatSession sess, OnecatStream stream, int M,
                               bool use_qpn, bool use_geglu) {
  const int E = 4, K = 2, H = 128, I = 64, GS = 64;
  const int ng13 = H / GS, ng2 = I / GS;

  std::vector<__half> hx(M * H);
  for (int i = 0; i < M * H; ++i)
    hx[i] = __float2half(((i * 13 % 19) - 9) * 0.04f);

  std::vector<uint8_t> hw13_raw(E * 2 * I * (H / 2)), hw2_raw(E * H * (I / 2));
  std::vector<__half> hs13_raw(E * 2 * I * ng13), hs2_raw(E * H * ng2);
  std::vector<__half> hz13_raw(E * 2 * I * ng13), hz2_raw(E * H * ng2);
  for (size_t i = 0; i < hw13_raw.size(); ++i) {
    uint8_t lo = static_cast<uint8_t>((i * 7 + 3) & 15);
    uint8_t hi = static_cast<uint8_t>((i * 11 + 5) & 15);
    hw13_raw[i] = static_cast<uint8_t>(lo | (hi << 4));
  }
  for (size_t i = 0; i < hw2_raw.size(); ++i) {
    uint8_t lo = static_cast<uint8_t>((i * 5 + 1) & 15);
    uint8_t hi = static_cast<uint8_t>((i * 9 + 7) & 15);
    hw2_raw[i] = static_cast<uint8_t>(lo | (hi << 4));
  }
  for (size_t i = 0; i < hs13_raw.size(); ++i) {
    hs13_raw[i] = __float2half(0.02f + 0.01f * (i % 5));
    hz13_raw[i] = __float2half(static_cast<float>(6 + (i % 4)));
  }
  for (size_t i = 0; i < hs2_raw.size(); ++i) {
    hs2_raw[i] = __float2half(0.02f + 0.01f * (i % 4));
    hz2_raw[i] = __float2half(static_cast<float>(7 + (i % 3)));
  }

  std::vector<int32_t> hids(M * K);
  std::vector<float> hwts(M * K), hps(E);
  for (int e = 0; e < E; ++e) hps[e] = 0.8f + 0.1f * e;
  for (int t = 0; t < M; ++t) {
    hids[t * K + 0] = (t * 3) % E;
    hids[t * K + 1] = (t * 3 + 1) % E;
    hwts[t * K + 0] = 0.6f;
    hwts[t * K + 1] = 0.4f;
  }

  // CPU FP64 reference.
  std::vector<float> ref(M * H, 0.0f);
  for (int t = 0; t < M; ++t) {
    for (int ki = 0; ki < K; ++ki) {
      int e = hids[t * K + ki];
      float wt = hwts[t * K + ki] * (use_geglu ? hps[e] : 1.0f);
      std::vector<float> inter(I, 0.0f);
      for (int c = 0; c < I; ++c) {
        double dg = 0.0, du = 0.0;
        for (int k = 0; k < H; ++k) {
          float xv = __half2float(hx[t * H + k]);
          int g = k / GS;
          int row_g = e * 2 * I + c;
          int row_u = e * 2 * I + I + c;
          uint8_t bg = hw13_raw[row_g * (H / 2) + (k / 2)];
          uint8_t bu = hw13_raw[row_u * (H / 2) + (k / 2)];
          float qg = static_cast<float>((k & 1) ? (bg >> 4) : (bg & 15));
          float qu = static_cast<float>((k & 1) ? (bu >> 4) : (bu & 15));
          float wg = (qg - __half2float(hz13_raw[row_g * ng13 + g])) *
                     __half2float(hs13_raw[row_g * ng13 + g]);
          float wu = (qu - __half2float(hz13_raw[row_u * ng13 + g])) *
                     __half2float(hs13_raw[row_u * ng13 + g]);
          dg += double(xv) * double(wg);
          du += double(xv) * double(wu);
        }
        float a = use_geglu ? (gelu_tanh_ref(float(dg)) * float(du))
                            : (silu_ref(float(dg)) * float(du));
        inter[c] = __half2float(__float2half_rn(a));
      }
      for (int h = 0; h < H; ++h) {
        double d2 = 0.0;
        int row = e * H + h;
        for (int c = 0; c < I; ++c) {
          int g = c / GS;
          uint8_t b = hw2_raw[row * (I / 2) + (c / 2)];
          float q = static_cast<float>((c & 1) ? (b >> 4) : (b & 15));
          float w = (q - __half2float(hz2_raw[row * ng2 + g])) *
                    __half2float(hs2_raw[row * ng2 + g]);
          d2 += double(inter[c]) * double(w);
        }
        ref[t * H + h] += float(d2) * wt;
      }
    }
  }

  void *dx, *dw13, *ds13, *dz13, *dw2, *ds2, *dz2, *dout, *dws;
  void *dw13_q = nullptr, *ds13_q = nullptr, *dz13_q = nullptr;
  void *dw2_q = nullptr, *ds2_q = nullptr, *dz2_q = nullptr;
  int32_t* dids;
  float *dwts, *dps;
  const size_t ws_bytes = 8 * 1024 * 1024;
  CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
  CHECK_CUDA(cudaMalloc(&dw13, hw13_raw.size()));
  CHECK_CUDA(cudaMalloc(&ds13, hs13_raw.size() * 2));
  CHECK_CUDA(cudaMalloc(&dz13, hz13_raw.size() * 2));
  CHECK_CUDA(cudaMalloc(&dw2, hw2_raw.size()));
  CHECK_CUDA(cudaMalloc(&ds2, hs2_raw.size() * 2));
  CHECK_CUDA(cudaMalloc(&dz2, hz2_raw.size() * 2));
  CHECK_CUDA(cudaMalloc(&dids, hids.size() * 4));
  CHECK_CUDA(cudaMalloc(&dwts, hwts.size() * 4));
  CHECK_CUDA(cudaMalloc(&dps, hps.size() * 4));
  CHECK_CUDA(cudaMalloc(&dout, M * H * 2));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));

  CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw13, hw13_raw.data(), hw13_raw.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(ds13, hs13_raw.data(), hs13_raw.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dz13, hz13_raw.data(), hz13_raw.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw2, hw2_raw.data(), hw2_raw.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(ds2, hs2_raw.data(), hs2_raw.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dz2, hz2_raw.data(), hz2_raw.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dwts, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dps, hps.data(), hps.size() * 4, cudaMemcpyHostToDevice));

  const void *w13_p = dw13, *s13_p = ds13, *z13_p = dz13;
  const void *w2_p = dw2, *s2_p = ds2, *z2_p = dz2;
  if (use_qpn) {
    CHECK_CUDA(cudaMalloc(&dw13_q, hw13_raw.size()));
    CHECK_CUDA(cudaMalloc(&ds13_q, hs13_raw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dz13_q, hz13_raw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dw2_q, hw2_raw.size()));
    CHECK_CUDA(cudaMalloc(&ds2_q, hs2_raw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dz2_q, hz2_raw.size() * 2));
    for (int e = 0; e < E; ++e) {
      CHECK_OK(onecat_repack_wna16_to_qpn(
          sess,
          static_cast<const uint8_t*>(dw13) + size_t(e) * 2 * I * (H / 2),
          static_cast<const __half*>(ds13) + size_t(e) * 2 * I * ng13,
          static_cast<const __half*>(dz13) + size_t(e) * 2 * I * ng13,
          static_cast<uint8_t*>(dw13_q) + size_t(e) * 2 * I * (H / 2),
          static_cast<__half*>(ds13_q) + size_t(e) * 2 * I * ng13,
          static_cast<__half*>(dz13_q) + size_t(e) * 2 * I * ng13, 2 * I, H, 4,
          GS, true, true, stream));
      CHECK_OK(onecat_repack_wna16_to_qpn(
          sess,
          static_cast<const uint8_t*>(dw2) + size_t(e) * H * (I / 2),
          static_cast<const __half*>(ds2) + size_t(e) * H * ng2,
          static_cast<const __half*>(dz2) + size_t(e) * H * ng2,
          static_cast<uint8_t*>(dw2_q) + size_t(e) * H * (I / 2),
          static_cast<__half*>(ds2_q) + size_t(e) * H * ng2,
          static_cast<__half*>(dz2_q) + size_t(e) * H * ng2, H, I, 4, GS, true,
          true, stream));
    }
    w13_p = dw13_q; s13_p = ds13_q; z13_p = dz13_q;
    w2_p = dw2_q; s2_p = ds2_q; z2_p = dz2_q;
  }

  OnecatMoeWna16Desc md{};
  md.hidden_states = dx;
  md.w13_qweight = w13_p; md.w13_scales = s13_p; md.w13_qzeros = z13_p;
  md.w2_qweight = w2_p; md.w2_scales = s2_p; md.w2_qzeros = z2_p;
  md.expert_ids = dids; md.expert_weights = dwts;
  md.output = dout; md.workspace = dws; md.workspace_bytes = ws_bytes;
  md.num_tokens = M; md.num_experts = E; md.top_k = K;
  md.hidden_size = H; md.intermediate_size = I;
  md.bits = 4; md.group_size = GS;
  md.has_zero_point = true; md.zeros_are_fp16 = true;
  md.layout = use_qpn ? ONECAT_LAYOUT_AWQ_QPN : ONECAT_LAYOUT_ROW_MAJOR;
  md.per_expert_scale = use_geglu ? dps : nullptr;
  md.activation = use_geglu ? ONECAT_MOE_ACT_GEGLU : ONECAT_MOE_ACT_SWIGLU;

  CHECK_OK(onecat_moe_wna16_forward(sess, &md, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> got(M * H);
  CHECK_CUDA(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
  char label[96];
  std::snprintf(label, sizeof(label), "moe_wna16_pf(M=%d,%s,%s)", M,
                use_qpn ? "QPN" : "ROW", use_geglu ? "GeGLU" : "SwiGLU");
  assert_close_f16(label, got, ref, 3e-2f);

  cudaFree(dx); cudaFree(dw13); cudaFree(ds13); cudaFree(dz13);
  cudaFree(dw2); cudaFree(ds2); cudaFree(dz2); cudaFree(dids);
  cudaFree(dwts); cudaFree(dps); cudaFree(dout); cudaFree(dws);
  if (use_qpn) {
    cudaFree(dw13_q); cudaFree(ds13_q); cudaFree(dz13_q);
    cudaFree(dw2_q); cudaFree(ds2_q); cudaFree(dz2_q);
  }
}

// ============================================================================
// 2. Softcapped NVFP4 MoE (M=1 decode & M=37/64 grouped TC via weak Core-Hook)
// ============================================================================
static void run_moe_softcap_case(OnecatSession sess, OnecatStream stream,
                                 int M) {
  const int E = 4, K = 2, H = 128, I = 64;
  const float gc = 3.0f, uc = 3.0f, gs13 = 0.25f, gs2 = 0.25f;

  std::vector<__half> hx(M * H);
  for (int i = 0; i < M * H; ++i)
    hx[i] = __float2half(((i * 11 % 17) - 8) * 0.08f);
  std::vector<uint8_t> wc13(E * 2 * I * (H / 2)), ws13(E * 2 * I * (H / 16));
  std::vector<uint8_t> wc2(E * H * (I / 2)), ws2(E * H * (I / 16));
  for (size_t i = 0; i < wc13.size(); ++i)
    wc13[i] = static_cast<uint8_t>(((i * 7 + 1) & 15) | (((i * 13 + 3) & 15) << 4));
  for (size_t i = 0; i < wc2.size(); ++i)
    wc2[i] = static_cast<uint8_t>(((i * 5 + 2) & 15) | (((i * 11 + 6) & 15) << 4));
  for (size_t i = 0; i < ws13.size(); ++i)
    ws13[i] = f32_to_fp8_e4m3(0.25f + 0.125f * (i % 4));
  for (size_t i = 0; i < ws2.size(); ++i)
    ws2[i] = f32_to_fp8_e4m3(0.25f + 0.125f * (i % 3));

  std::vector<int32_t> hids(M * K);
  std::vector<float> hwts(M * K);
  for (int t = 0; t < M; ++t) {
    hids[t * K + 0] = (t * 5) % E;
    hids[t * K + 1] = (t * 5 + 2) % E;
    hwts[t * K + 0] = 0.55f;
    hwts[t * K + 1] = 0.45f;
  }

  std::vector<float> ref(M * H, 0.0f);
  for (int t = 0; t < M; ++t) {
    for (int ki = 0; ki < K; ++ki) {
      int e = hids[t * K + ki];
      float wt = hwts[t * K + ki];
      std::vector<float> inter(I, 0.0f);
      for (int c = 0; c < I; ++c) {
        double dg = 0.0, du = 0.0;
        int rg = e * 2 * I + c, ru = e * 2 * I + I + c;
        for (int k = 0; k < H; ++k) {
          float xv = __half2float(hx[t * H + k]);
          uint8_t bg = wc13[rg * (H / 2) + (k / 2)];
          uint8_t bu = wc13[ru * (H / 2) + (k / 2)];
          float wg = kE2M1Lut[(k & 1) ? (bg >> 4) : (bg & 15)] *
                     fp8_e4m3_ref(ws13[rg * (H / 16) + (k / 16)]) * gs13;
          float wu = kE2M1Lut[(k & 1) ? (bu >> 4) : (bu & 15)] *
                     fp8_e4m3_ref(ws13[ru * (H / 16) + (k / 16)]) * gs13;
          dg += double(xv) * double(wg);
          du += double(xv) * double(wu);
        }
        inter[c] = __half2float(__float2half_rn(
            softcap_swiglu_ref(float(dg), float(du), gc, uc)));
      }
      for (int h = 0; h < H; ++h) {
        double d2 = 0.0;
        int r2 = e * H + h;
        for (int c = 0; c < I; ++c) {
          uint8_t b = wc2[r2 * (I / 2) + (c / 2)];
          float w = kE2M1Lut[(c & 1) ? (b >> 4) : (b & 15)] *
                    fp8_e4m3_ref(ws2[r2 * (I / 16) + (c / 16)]) * gs2;
          d2 += double(inter[c]) * double(w);
        }
        ref[t * H + h] += float(d2) * wt;
      }
    }
  }

  void *dx, *dc13, *ds13, *dc2, *ds2, *dout, *dws;
  int32_t* dids;
  float* dwts;
  const size_t ws_bytes = 8 * 1024 * 1024;
  CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
  CHECK_CUDA(cudaMalloc(&dc13, wc13.size()));
  CHECK_CUDA(cudaMalloc(&ds13, ws13.size()));
  CHECK_CUDA(cudaMalloc(&dc2, wc2.size()));
  CHECK_CUDA(cudaMalloc(&ds2, ws2.size()));
  CHECK_CUDA(cudaMalloc(&dids, hids.size() * 4));
  CHECK_CUDA(cudaMalloc(&dwts, hwts.size() * 4));
  CHECK_CUDA(cudaMalloc(&dout, M * H * 2));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dc13, wc13.data(), wc13.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(ds13, ws13.data(), ws13.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dc2, wc2.data(), wc2.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(ds2, ws2.data(), ws2.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dwts, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));

  OnecatMoeNvfp4SoftcapDesc sd{};
  sd.hidden_states = dx;
  sd.w13_codes = dc13; sd.w13_scales = ds13; sd.w13_global_scale_host = gs13;
  sd.w2_codes = dc2; sd.w2_scales = ds2; sd.w2_global_scale_host = gs2;
  sd.expert_ids = dids; sd.expert_weights = dwts;
  sd.output = dout; sd.workspace = dws; sd.workspace_bytes = ws_bytes;
  sd.num_tokens = M; sd.num_experts = E; sd.top_k = K;
  sd.hidden_size = H; sd.intermediate_size = I;
  sd.gate_softcap = gc; sd.up_softcap = uc;
  sd.layout = ONECAT_LAYOUT_NVFP4_RAW;

  CHECK_OK(onecat_moe_nvfp4_softcap_forward(sess, &sd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> got(M * H);
  CHECK_CUDA(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
  char label[96];
  std::snprintf(label, sizeof(label), "moe_nvfp4_softcap(M=%d)", M);
  assert_close_f16(label, got, ref, 3e-2f);

  cudaFree(dx); cudaFree(dc13); cudaFree(ds13); cudaFree(dc2); cudaFree(ds2);
  cudaFree(dids); cudaFree(dwts); cudaFree(dout); cudaFree(dws);
}

// ============================================================================
// 3. Grouped NVFP4 MoE Prefill (QPN2 + Shared Expert + uint4 Reduce)
// ============================================================================
static void test_moe_nvfp4_grouped_qpn2(OnecatSession sess,
                                        OnecatStream stream) {
  const int M = 37, E = 4, K = 2, H = 128, I = 64;
  const float gs = 0.25f;

  std::vector<__half> hx(M * H), hsh(M * H), hsg(M);
  for (int i = 0; i < M * H; ++i) {
    hx[i] = __float2half(((i * 7 % 15) - 7) * 0.05f);
    hsh[i] = __float2half(((i * 13 % 11) - 5) * 0.04f);
  }
  for (int t = 0; t < M; ++t) hsg[t] = __float2half((t % 7 - 3) * 0.4f);

  std::vector<uint8_t> wc13(E * 2 * I * (H / 2)), ws13(E * 2 * I * (H / 16));
  std::vector<uint8_t> wc2(E * H * (I / 2)), ws2(E * H * (I / 16));
  for (size_t i = 0; i < wc13.size(); ++i)
    wc13[i] = static_cast<uint8_t>(((i * 3 + 2) & 15) | (((i * 9 + 1) & 15) << 4));
  for (size_t i = 0; i < wc2.size(); ++i)
    wc2[i] = static_cast<uint8_t>(((i * 7 + 4) & 15) | (((i * 5 + 3) & 15) << 4));
  for (size_t i = 0; i < ws13.size(); ++i)
    ws13[i] = f32_to_fp8_e4m3(0.25f + 0.125f * (i % 3));
  for (size_t i = 0; i < ws2.size(); ++i)
    ws2[i] = f32_to_fp8_e4m3(0.25f + 0.125f * (i % 4));

  std::vector<int32_t> hids(M * K);
  std::vector<float> hwts(M * K);
  for (int t = 0; t < M; ++t) {
    hids[t * K + 0] = t % E;
    hids[t * K + 1] = (t + 2) % E;
    hwts[t * K + 0] = 0.65f;
    hwts[t * K + 1] = 0.35f;
  }

  std::vector<float> ref(M * H, 0.0f);
  for (int t = 0; t < M; ++t) {
    float sg = 1.0f / (1.0f + std::exp(-__half2float(hsg[t])));
    for (int h = 0; h < H; ++h) ref[t * H + h] = __half2float(hsh[t * H + h]) * sg;
    for (int ki = 0; ki < K; ++ki) {
      int e = hids[t * K + ki];
      float wt = hwts[t * K + ki];
      std::vector<float> inter(I, 0.0f);
      for (int c = 0; c < I; ++c) {
        double dg = 0.0, du = 0.0;
        int rg = e * 2 * I + c, ru = e * 2 * I + I + c;
        for (int k = 0; k < H; ++k) {
          float xv = __half2float(hx[t * H + k]);
          uint8_t bg = wc13[rg * (H / 2) + (k / 2)];
          uint8_t bu = wc13[ru * (H / 2) + (k / 2)];
          float wg = kE2M1Lut[(k & 1) ? (bg >> 4) : (bg & 15)] *
                     fp8_e4m3_ref(ws13[rg * (H / 16) + (k / 16)]) * gs;
          float wu = kE2M1Lut[(k & 1) ? (bu >> 4) : (bu & 15)] *
                     fp8_e4m3_ref(ws13[ru * (H / 16) + (k / 16)]) * gs;
          dg += double(xv) * double(wg);
          du += double(xv) * double(wu);
        }
        inter[c] = __half2float(__float2half_rn(silu_ref(float(dg)) * float(du)));
      }
      for (int h = 0; h < H; ++h) {
        double d2 = 0.0;
        int r2 = e * H + h;
        for (int c = 0; c < I; ++c) {
          uint8_t b = wc2[r2 * (I / 2) + (c / 2)];
          float w = kE2M1Lut[(c & 1) ? (b >> 4) : (b & 15)] *
                    fp8_e4m3_ref(ws2[r2 * (I / 16) + (c / 16)]) * gs;
          d2 += double(inter[c]) * double(w);
        }
        ref[t * H + h] += float(d2) * wt;
      }
    }
  }

  void *dx, *dsh, *dsg, *dc13, *ds13, *dc2, *ds2, *qc13, *qs13, *qc2, *qs2;
  void *dout, *dws;
  int32_t* dids;
  float* dwts;
  const size_t ws_bytes = 8 * 1024 * 1024;
  CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
  CHECK_CUDA(cudaMalloc(&dsh, hsh.size() * 2));
  CHECK_CUDA(cudaMalloc(&dsg, hsg.size() * 2));
  CHECK_CUDA(cudaMalloc(&dc13, wc13.size()));
  CHECK_CUDA(cudaMalloc(&ds13, ws13.size()));
  CHECK_CUDA(cudaMalloc(&dc2, wc2.size()));
  CHECK_CUDA(cudaMalloc(&ds2, ws2.size()));
  CHECK_CUDA(cudaMalloc(&qc13, wc13.size()));
  CHECK_CUDA(cudaMalloc(&qs13, ws13.size()));
  CHECK_CUDA(cudaMalloc(&qc2, wc2.size()));
  CHECK_CUDA(cudaMalloc(&qs2, ws2.size()));
  CHECK_CUDA(cudaMalloc(&dids, hids.size() * 4));
  CHECK_CUDA(cudaMalloc(&dwts, hwts.size() * 4));
  CHECK_CUDA(cudaMalloc(&dout, M * H * 2));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsg, hsg.data(), hsg.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dc13, wc13.data(), wc13.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(ds13, ws13.data(), ws13.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dc2, wc2.data(), wc2.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(ds2, ws2.data(), ws2.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dwts, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));

  for (int e = 0; e < E; ++e) {
    CHECK_OK(onecat_repack_nvfp4_to_qpn2(
        sess,
        static_cast<const uint8_t*>(dc13) + size_t(e) * 2 * I * (H / 2),
        static_cast<const uint8_t*>(ds13) + size_t(e) * 2 * I * (H / 16),
        static_cast<uint8_t*>(qc13) + size_t(e) * 2 * I * (H / 2),
        static_cast<uint8_t*>(qs13) + size_t(e) * 2 * I * (H / 16), 2 * I, H,
        stream));
    CHECK_OK(onecat_repack_nvfp4_to_qpn2(
        sess,
        static_cast<const uint8_t*>(dc2) + size_t(e) * H * (I / 2),
        static_cast<const uint8_t*>(ds2) + size_t(e) * H * (I / 16),
        static_cast<uint8_t*>(qc2) + size_t(e) * H * (I / 2),
        static_cast<uint8_t*>(qs2) + size_t(e) * H * (I / 16), H, I, stream));
  }

  OnecatMoeNvfp4GroupedDesc gd{};
  gd.hidden_states = dx;
  gd.w13_codes = qc13; gd.w13_scales = qs13; gd.w13_global_scale_host = gs;
  gd.w2_codes = qc2; gd.w2_scales = qs2; gd.w2_global_scale_host = gs;
  gd.expert_ids = dids; gd.expert_weights = dwts;
  gd.shared_out = dsh; gd.shared_gate_logits = dsg;
  gd.output = dout; gd.workspace = dws; gd.workspace_bytes = ws_bytes;
  gd.num_tokens = M; gd.num_experts = E; gd.top_k = K;
  gd.hidden_size = H; gd.intermediate_size = I;
  gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  gd.activation = ONECAT_MOE_ACT_SWIGLU;

  CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> got(M * H);
  CHECK_CUDA(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
  assert_close_f16("moe_nvfp4_grouped_qpn2(M=37,shared,u4)", got, ref, 3e-2f);

  cudaFree(dx); cudaFree(dsh); cudaFree(dsg);
  cudaFree(dc13); cudaFree(ds13); cudaFree(dc2); cudaFree(ds2);
  cudaFree(qc13); cudaFree(qs13); cudaFree(qc2); cudaFree(qs2);
  cudaFree(dids); cudaFree(dwts); cudaFree(dout); cudaFree(dws);
}

// ============================================================================
// 4. Hyper-Connections Prefill (BM64/BN64 down_silu_inj, up_mix, 4-tok inj)
// ============================================================================
static void test_hc_prefill_parity(OnecatStream stream) {
  const int M = 37, HC = 4, H = 2048, K = HC * H, R = 256;
  std::vector<__half> hx(M * K), hwd(R * K), hwi(HC * K), hwu(K * R), hnw(K);
  for (int i = 0; i < M * K; ++i)
    hx[i] = __float2half(((i * 17 % 19) - 9) * 0.015f);
  for (int i = 0; i < R * K; ++i)
    hwd[i] = __float2half(((i * 7 % 13) - 6) * 0.012f);
  for (int i = 0; i < HC * K; ++i)
    hwi[i] = __float2half(((i * 11 % 15) - 7) * 0.01f);
  for (int i = 0; i < K * R; ++i)
    hwu[i] = __float2half(((i * 5 % 17) - 8) * 0.015f);
  for (int i = 0; i < K; ++i)
    hnw[i] = __float2half(0.9f + 0.02f * (i % 7));

  void *dx, *dwd, *dwi, *dwu, *dnw, *dlora, *dinj, *dout, *dnorm, *dinj2;
  CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
  CHECK_CUDA(cudaMalloc(&dwd, hwd.size() * 2));
  CHECK_CUDA(cudaMalloc(&dwi, hwi.size() * 2));
  CHECK_CUDA(cudaMalloc(&dwu, hwu.size() * 2));
  CHECK_CUDA(cudaMalloc(&dnw, hnw.size() * 2));
  CHECK_CUDA(cudaMalloc(&dlora, M * R * 2));
  CHECK_CUDA(cudaMalloc(&dinj, M * HC * 2));
  CHECK_CUDA(cudaMalloc(&dout, M * H * 2));
  CHECK_CUDA(cudaMalloc(&dnorm, M * K * 2));
  CHECK_CUDA(cudaMalloc(&dinj2, M * HC * 2));

  CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dwd, hwd.data(), hwd.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dwi, hwi.data(), hwi.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dwu, hwu.data(), hwu.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));

  // Verify prefill (M=37) matches M=1 decode token-by-token (exact parity!).
  CHECK_OK(onecat_hc_down_silu_inj(dx, dwd, dwi, dlora, dinj, M, stream));
  CHECK_OK(onecat_hc_up_mix(dlora, dwu, dx, dout, M, stream));
  OnecatHcNormDesc nd{};
  nd.x = dx; nd.weight = dnw; nd.w_inj = dwi;
  nd.output = dnorm; nd.out_inj = dinj2;
  nd.num_tokens = M; nd.hc_count = HC; nd.hidden_size = H;
  nd.eps = 1e-6f; nd.per_branch_weight = true;
  CHECK_OK(onecat_hc_rms_norm_inj_fp16(&nd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> got_lora(M * R), got_inj(M * HC), got_out(M * H), got_inj2(M * HC);
  CHECK_CUDA(cudaMemcpy(got_lora.data(), dlora, got_lora.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_inj.data(), dinj, got_inj.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_out.data(), dout, got_out.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_inj2.data(), dinj2, got_inj2.size() * 2, cudaMemcpyDeviceToHost));

  void *ref_l, *ref_i, *ref_o, *ref_n, *ref_i2;
  CHECK_CUDA(cudaMalloc(&ref_l, R * 2));
  CHECK_CUDA(cudaMalloc(&ref_i, HC * 2));
  CHECK_CUDA(cudaMalloc(&ref_o, H * 2));
  CHECK_CUDA(cudaMalloc(&ref_n, K * 2));
  CHECK_CUDA(cudaMalloc(&ref_i2, HC * 2));

  std::vector<float> ref_lora_f(M * R), ref_inj_f(M * HC), ref_out_f(M * H), ref_inj2_f(M * HC);
  for (int t = 0; t < M; ++t) {
    const __half* x_t = static_cast<const __half*>(dx) + size_t(t) * K;
    CHECK_OK(onecat_hc_down_silu_inj(x_t, dwd, dwi, ref_l, ref_i, 1, stream));
    CHECK_OK(onecat_hc_up_mix(ref_l, dwu, x_t, ref_o, 1, stream));
    OnecatHcNormDesc nd1 = nd;
    nd1.x = x_t; nd1.output = ref_n; nd1.out_inj = ref_i2; nd1.num_tokens = 1;
    CHECK_OK(onecat_hc_rms_norm_inj_fp16(&nd1, stream));
    CHECK_OK(onecat_stream_sync(stream));
    std::vector<__half> tl(R), ti(HC), to(H), ti2(HC);
    CHECK_CUDA(cudaMemcpy(tl.data(), ref_l, R * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ti.data(), ref_i, HC * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(to.data(), ref_o, H * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ti2.data(), ref_i2, HC * 2, cudaMemcpyDeviceToHost));
    for (int j = 0; j < R; ++j) ref_lora_f[t * R + j] = __half2float(tl[j]);
    for (int j = 0; j < HC; ++j) ref_inj_f[t * HC + j] = __half2float(ti[j]);
    for (int j = 0; j < H; ++j) ref_out_f[t * H + j] = __half2float(to[j]);
    for (int j = 0; j < HC; ++j) ref_inj2_f[t * HC + j] = __half2float(ti2[j]);
  }
  assert_close_f16("hc_down_silu_inj_prefill(M=37 vs M=1)", got_lora, ref_lora_f, 1e-2f);
  assert_close_f16("hc_down_inj_prefill(M=37 vs M=1)", got_inj, ref_inj_f, 1e-2f);
  assert_close_f16("hc_up_mix_prefill(M=37 vs M=1)", got_out, ref_out_f, 1.5e-2f);
  assert_close_f16("hc_inj_proj_hc4_prefill(M=37 vs M=1)", got_inj2, ref_inj2_f, 1e-2f);

  cudaFree(dx); cudaFree(dwd); cudaFree(dwi); cudaFree(dwu); cudaFree(dnw);
  cudaFree(dlora); cudaFree(dinj); cudaFree(dout); cudaFree(dnorm); cudaFree(dinj2);
  cudaFree(ref_l); cudaFree(ref_i); cudaFree(ref_o); cudaFree(ref_n); cudaFree(ref_i2);
}

// ============================================================================
// 5. D=512 k_eq_v=true Paged Attention (GQA-8x Prefill & Split-K Decode)
// ============================================================================
static void test_d512_k_eq_v_attention(OnecatSession sess, OnecatStream stream) {
  const int D = 512, HQ = 8, HKV = 1, BS = 16, KV_LEN = 48, NBLK = KV_LEN / BS;
  const float scale = 1.0f / std::sqrt(float(D));

  std::vector<__half> hk(NBLK * BS * HKV * D);
  for (int i = 0; i < static_cast<int>(hk.size()); ++i)
    hk[i] = __float2half(((i * 13 % 19) - 9) * 0.04f);
  std::vector<__half> hq(KV_LEN * HQ * D);
  for (int i = 0; i < static_cast<int>(hq.size()); ++i)
    hq[i] = __float2half(((i * 7 % 17) - 8) * 0.04f);

  // CPU FP64 causal reference for full prefill (q_len = KV_LEN) with V == K.
  std::vector<float> ref_pf(KV_LEN * HQ * D, 0.0f);
  for (int t = 0; t < KV_LEN; ++t) {
    for (int h = 0; h < HQ; ++h) {
      std::vector<double> sc(t + 1);
      double mx = -1e30;
      for (int s = 0; s <= t; ++s) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d)
          dot += double(__half2float(hq[(t * HQ + h) * D + d])) *
                 double(__half2float(hk[s * D + d]));
        sc[s] = dot * scale;
        mx = std::max(mx, sc[s]);
      }
      double sum = 0.0;
      for (int s = 0; s <= t; ++s) {
        sc[s] = std::exp(sc[s] - mx);
        sum += sc[s];
      }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int s = 0; s <= t; ++s)
          acc += (sc[s] / sum) * double(__half2float(hk[s * D + d]));
        ref_pf[(t * HQ + h) * D + d] = float(acc);
      }
    }
  }

  void *dq, *dk, *dout, *dws;
  int32_t *dbt, *dsl, *dqsl;
  const size_t ws_bytes = 8 * 1024 * 1024;
  CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
  CHECK_CUDA(cudaMalloc(&dout, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMalloc(&dbt, NBLK * 4));
  CHECK_CUDA(cudaMalloc(&dsl, 4));
  CHECK_CUDA(cudaMalloc(&dqsl, 8));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
  std::vector<int32_t> bt = {0, 1, 2};
  int32_t sl = KV_LEN;
  int32_t qsl_pf[2] = {0, KV_LEN};
  CHECK_CUDA(cudaMemcpy(dbt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsl, &sl, 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqsl, qsl_pf, 8, cudaMemcpyHostToDevice));

  // (a) Prefill FA2 D=512 with k_eq_v (v_cache == k_cache).
  OnecatPagedAttnDesc pd{};
  pd.q = dq; pd.k_cache = dk; pd.v_cache = dk;
  pd.block_table = dbt; pd.seq_lens = dsl; pd.query_start_loc = dqsl;
  pd.output = dout; pd.workspace = dws; pd.workspace_bytes = ws_bytes;
  pd.num_seqs = 1; pd.num_tokens = KV_LEN; pd.max_q_len = KV_LEN;
  pd.max_kv_len = KV_LEN; pd.max_blocks_per_seq = NBLK;
  pd.num_q_heads = HQ; pd.num_kv_heads = HKV; pd.head_dim = D;
  pd.block_size = BS; pd.softmax_scale = scale;
  pd.kv_codec = ONECAT_KV_FP16; pd.is_causal = true;

  CHECK_OK(onecat_paged_attention(sess, &pd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  std::vector<__half> got_pf(hq.size());
  CHECK_CUDA(cudaMemcpy(got_pf.data(), dout, got_pf.size() * 2, cudaMemcpyDeviceToHost));
  assert_close_f16("paged_attn_d512_k_eq_v_prefill(48,GQA8)", got_pf, ref_pf, 5e-3f);

  // (b) Decode Split-K D=512 with k_eq_v (last token attends to all 48 KV).
  int32_t qsl_dec[2] = {0, 1};
  CHECK_CUDA(cudaMemcpy(dqsl, qsl_dec, 8, cudaMemcpyHostToDevice));
  pd.q = static_cast<const __half*>(dq) + size_t(KV_LEN - 1) * HQ * D;
  pd.num_tokens = 1; pd.max_q_len = 1;
  CHECK_OK(onecat_paged_attention(sess, &pd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  std::vector<__half> got_dec(HQ * D);
  CHECK_CUDA(cudaMemcpy(got_dec.data(), dout, got_dec.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<float> ref_dec(ref_pf.begin() + size_t(KV_LEN - 1) * HQ * D, ref_pf.end());
  assert_close_f16("paged_attn_d512_k_eq_v_decode(1/48,GQA8)", got_dec, ref_dec, 5e-3f);

  cudaFree(dq); cudaFree(dk); cudaFree(dout); cudaFree(dws);
  cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl);
}

// ============================================================================
// 6. D=128 Relative-Bias Paged Attention (SMEM s_rel Prefill & Split-K Decode)
// ============================================================================
static void test_rel_paged_attn_d128(OnecatSession sess, OnecatStream stream) {
  const int D = 128, DREL = 16, REXT = 64, HQ = 4, HKV = 2, BS = 16;
  const int KV_LEN = 48, NBLK = KV_LEN / BS, SWA = 32;
  const float scale = 1.0f / std::sqrt(float(D));

  std::vector<__half> hq(KV_LEN * HQ * D), hr(KV_LEN * HQ * DREL);
  std::vector<__half> hproj(DREL * REXT), hk(KV_LEN * HKV * D), hv(KV_LEN * HKV * D);
  std::vector<__half> hgate(KV_LEN * HQ * D), hsinks(KV_LEN * HQ);
  for (int i = 0; i < static_cast<int>(hq.size()); ++i) {
    hq[i] = __float2half(((i * 7 % 17) - 8) * 0.05f);
    hgate[i] = __float2half(((i * 5 % 13) - 6) * 0.1f);
  }
  for (int i = 0; i < static_cast<int>(hr.size()); ++i)
    hr[i] = __float2half(((i * 11 % 15) - 7) * 0.08f);
  for (int i = 0; i < static_cast<int>(hproj.size()); ++i)
    hproj[i] = __float2half(((i * 13 % 11) - 5) * 0.06f);
  for (int i = 0; i < static_cast<int>(hk.size()); ++i) {
    hk[i] = __float2half(((i * 9 % 19) - 9) * 0.05f);
    hv[i] = __float2half(((i * 3 % 15) - 7) * 0.05f);
  }
  for (int i = 0; i < static_cast<int>(hsinks.size()); ++i)
    hsinks[i] = __float2half(-0.5f + 0.1f * (i % 5));

  // CPU FP64 reference (causal + SWA + relative bias + sink + sigmoid gate).
  std::vector<float> ref_pf(KV_LEN * HQ * D, 0.0f);
  for (int t = 0; t < KV_LEN; ++t) {
    int k_start = std::max(0, t - SWA + 1);
    for (int h = 0; h < HQ; ++h) {
      int kvh = h / (HQ / HKV);
      std::vector<double> sc(t - k_start + 1);
      double mx = double(__half2float(hsinks[t * HQ + h]));
      for (int s = k_start; s <= t; ++s) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d)
          dot += double(__half2float(hq[(t * HQ + h) * D + d])) *
                 double(__half2float(hk[(s * HKV + kvh) * D + d]));
        int dist = std::min(t - s, REXT - 1);
        double rel = 0.0;
        for (int dr = 0; dr < DREL; ++dr)
          rel += double(__half2float(hr[(t * HQ + h) * DREL + dr])) *
                 double(__half2float(hproj[dr * REXT + dist]));
        sc[s - k_start] = dot * scale + rel;
        mx = std::max(mx, sc[s - k_start]);
      }
      double sum = std::exp(double(__half2float(hsinks[t * HQ + h])) - mx);
      for (int s = k_start; s <= t; ++s) {
        sc[s - k_start] = std::exp(sc[s - k_start] - mx);
        sum += sc[s - k_start];
      }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int s = k_start; s <= t; ++s)
          acc += (sc[s - k_start] / sum) *
                 double(__half2float(hv[(s * HKV + kvh) * D + d]));
        double g = 1.0 / (1.0 + std::exp(-double(__half2float(hgate[(t * HQ + h) * D + d]))));
        ref_pf[(t * HQ + h) * D + d] = float(acc * g);
      }
    }
  }

  void *dq, *dr, *dproj, *dk, *dv, *dgate, *dsinks, *dout, *dws;
  int32_t *dbt, *dsl, *dqsl;
  const size_t ws_bytes = 8 * 1024 * 1024;
  CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dr, hr.size() * 2));
  CHECK_CUDA(cudaMalloc(&dproj, hproj.size() * 2));
  CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
  CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
  CHECK_CUDA(cudaMalloc(&dgate, hgate.size() * 2));
  CHECK_CUDA(cudaMalloc(&dsinks, hsinks.size() * 2));
  CHECK_CUDA(cudaMalloc(&dout, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMalloc(&dbt, NBLK * 4));
  CHECK_CUDA(cudaMalloc(&dsl, 4));
  CHECK_CUDA(cudaMalloc(&dqsl, 8));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dr, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dproj, hproj.data(), hproj.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dgate, hgate.data(), hgate.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, cudaMemcpyHostToDevice));
  std::vector<int32_t> bt = {0, 1, 2};
  int32_t sl = KV_LEN, qsl_pf[2] = {0, KV_LEN};
  CHECK_CUDA(cudaMemcpy(dbt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsl, &sl, 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqsl, qsl_pf, 8, cudaMemcpyHostToDevice));

  OnecatRelPagedAttnDesc rd{};
  rd.q = dq; rd.r = dr; rd.rel_logits_proj = dproj;
  rd.k_cache = dk; rd.v_cache = dv;
  rd.block_table = dbt; rd.seq_lens = dsl; rd.query_start_loc = dqsl;
  rd.gate = dgate; rd.sinks = dsinks;
  rd.output = dout; rd.workspace = dws; rd.workspace_bytes = ws_bytes;
  rd.num_seqs = 1; rd.num_tokens = KV_LEN; rd.max_q_len = KV_LEN;
  rd.max_kv_len = KV_LEN; rd.max_blocks_per_seq = NBLK;
  rd.num_q_heads = HQ; rd.num_kv_heads = HKV; rd.head_dim = D;
  rd.d_rel = DREL; rd.rel_extent = REXT; rd.block_size = BS;
  rd.sliding_window = SWA; rd.softmax_scale = scale;
  rd.kv_codec = ONECAT_KV_FP16;

  CHECK_OK(onecat_rel_paged_attention(sess, &rd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  std::vector<__half> got_pf(hq.size());
  CHECK_CUDA(cudaMemcpy(got_pf.data(), dout, got_pf.size() * 2, cudaMemcpyDeviceToHost));
  assert_close_f16("rel_paged_attn_d128_prefill(48,SWA32)", got_pf, ref_pf, 5e-3f);

  int32_t qsl_dec[2] = {0, 1};
  CHECK_CUDA(cudaMemcpy(dqsl, qsl_dec, 8, cudaMemcpyHostToDevice));
  rd.q = static_cast<const __half*>(dq) + size_t(KV_LEN - 1) * HQ * D;
  rd.r = static_cast<const __half*>(dr) + size_t(KV_LEN - 1) * HQ * DREL;
  rd.gate = static_cast<const __half*>(dgate) + size_t(KV_LEN - 1) * HQ * D;
  rd.sinks = static_cast<const __half*>(dsinks) + size_t(KV_LEN - 1) * HQ;
  rd.num_tokens = 1; rd.max_q_len = 1;
  CHECK_OK(onecat_rel_paged_attention(sess, &rd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  std::vector<__half> got_dec(HQ * D);
  CHECK_CUDA(cudaMemcpy(got_dec.data(), dout, got_dec.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<float> ref_dec(ref_pf.begin() + size_t(KV_LEN - 1) * HQ * D, ref_pf.end());
  assert_close_f16("rel_paged_attn_d128_decode(1/48,SWA32)", got_dec, ref_dec, 5e-3f);

  cudaFree(dq); cudaFree(dr); cudaFree(dproj); cudaFree(dk); cudaFree(dv);
  cudaFree(dgate); cudaFree(dsinks); cudaFree(dout); cudaFree(dws);
  cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl);
}

// ============================================================================
// 7. Single-Pass Register-Cached Loop/Stack Norm (H=2304, S=2, T=16)
// ============================================================================
static void test_sconv_attn_res_reg_cache(OnecatStream stream) {
  const int S = 2, T = 16, H = 2304, NSTACK = 3, NQ = 2;
  const float eps = 1e-6f;

  std::vector<float> hdest(S * T * H), hmsg(S * T * H), hgf(S * T * 2 * H);
  std::vector<__half> hnw(S * H), hstack(NSTACK * T * H), hlast(T * H), hadd(T * H);
  std::vector<float> hq(NQ * H);
  for (int i = 0; i < static_cast<int>(hdest.size()); ++i) {
    hdest[i] = ((i * 7 % 23) - 11) * 0.11f;
    hmsg[i] = ((i * 11 % 19) - 9) * 0.13f;
  }
  for (int i = 0; i < static_cast<int>(hgf.size()); ++i) hgf[i] = ((i * 5 % 17) - 8) * 0.15f;
  for (int i = 0; i < static_cast<int>(hnw.size()); ++i) hnw[i] = __float2half(0.8f + 0.05f * (i % 9));
  for (int i = 0; i < static_cast<int>(hstack.size()); ++i) hstack[i] = __float2half(((i * 13 % 19) - 9) * 0.07f);
  for (int i = 0; i < static_cast<int>(hlast.size()); ++i) {
    hlast[i] = __float2half(((i * 17 % 15) - 7) * 0.07f);
    hadd[i] = __float2half(((i * 3 % 11) - 5) * 0.05f);
  }
  for (int i = 0; i < static_cast<int>(hq.size()); ++i) hq[i] = ((i * 19 % 13) - 6) * 0.02f;

  // CPU references.
  std::vector<float> ref_blend(S * T * H), ref_pair(S * T * 2 * H);
  for (int s = 0; s < S; ++s) {
    for (int t = 0; t < T; ++t) {
      int row = s * T + t;
      double sum_sq = 0.0, d_sq = 0.0, m_sq = 0.0;
      std::vector<float> x(H);
      for (int d = 0; d < H; ++d) {
        float g = std::tanh(hgf[row * 2 * H + d]);
        float f = std::tanh(hgf[row * 2 * H + H + d]);
        x[d] = (1.0f - f) * hdest[row * H + d] + g * hmsg[row * H + d];
        sum_sq += double(x[d]) * double(x[d]);
        d_sq += double(hdest[row * H + d]) * double(hdest[row * H + d]);
        m_sq += double(hmsg[row * H + d]) * double(hmsg[row * H + d]);
      }
      float rstd = 1.0f / std::sqrt(float(sum_sq / H) + eps);
      float dr = 1.0f / std::sqrt(float(d_sq / H) + eps);
      float mr = 1.0f / std::sqrt(float(m_sq / H) + eps);
      for (int d = 0; d < H; ++d) {
        ref_blend[row * H + d] = (x[d] * rstd) * __half2float(hnw[s * H + d]);
        ref_pair[row * 2 * H + d] = hdest[row * H + d] * dr;
        ref_pair[row * 2 * H + H + d] = hmsg[row * H + d] * mr;
      }
    }
  }

  std::vector<float> ref_ar(NQ * T * H);
  for (int q = 0; q < NQ; ++q) {
    for (int t = 0; t < T; ++t) {
      std::vector<double> logits(NSTACK + 1, 0.0);
      double mx = -1e30;
      for (int n = 0; n <= NSTACK; ++n) {
        double sq = 0.0;
        for (int d = 0; d < H; ++d) {
          double v = (n < NSTACK)
                         ? double(__half2float(hstack[(n * T + t) * H + d]))
                         : (double(__half2float(hlast[t * H + d])) +
                            double(__half2float(hadd[t * H + d])));
          sq += v * v;
        }
        double rstd = 1.0 / std::sqrt(sq / H + eps);
        double dot = 0.0;
        for (int d = 0; d < H; ++d) {
          double v = (n < NSTACK)
                         ? double(__half2float(hstack[(n * T + t) * H + d]))
                         : (double(__half2float(hlast[t * H + d])) +
                            double(__half2float(hadd[t * H + d])));
          dot += double(hq[q * H + d]) * (v * rstd);
        }
        logits[n] = dot;
        mx = std::max(mx, dot);
      }
      double sum = 0.0;
      for (int n = 0; n <= NSTACK; ++n) {
        logits[n] = std::exp(logits[n] - mx);
        sum += logits[n];
      }
      std::vector<double> acc(H, 0.0);
      double osq = 0.0;
      for (int d = 0; d < H; ++d) {
        double a = 0.0;
        for (int n = 0; n < NSTACK; ++n)
          a += (logits[n] / sum) * double(__half2float(hstack[(n * T + t) * H + d]));
        a += (logits[NSTACK] / sum) *
             (double(__half2float(hlast[t * H + d])) + double(__half2float(hadd[t * H + d])));
        acc[d] = a;
        osq += a * a;
      }
      double orstd = 1.0 / std::sqrt(osq / H + eps);
      for (int d = 0; d < H; ++d)
        ref_ar[(q * T + t) * H + d] =
            float(acc[d] * orstd * double(__half2float(hnw[q * H + d])));
    }
  }

  float *ddest, *dmsg, *dgf, *dq;
  void *dnw, *dstack, *dlast, *dadd, *dbl, *dpr, *dar;
  CHECK_CUDA(cudaMalloc(&ddest, hdest.size() * 4));
  CHECK_CUDA(cudaMalloc(&dmsg, hmsg.size() * 4));
  CHECK_CUDA(cudaMalloc(&dgf, hgf.size() * 4));
  CHECK_CUDA(cudaMalloc(&dq, hq.size() * 4));
  CHECK_CUDA(cudaMalloc(&dnw, hnw.size() * 2));
  CHECK_CUDA(cudaMalloc(&dstack, hstack.size() * 2));
  CHECK_CUDA(cudaMalloc(&dlast, hlast.size() * 2));
  CHECK_CUDA(cudaMalloc(&dadd, hadd.size() * 2));
  CHECK_CUDA(cudaMalloc(&dbl, ref_blend.size() * 2));
  CHECK_CUDA(cudaMalloc(&dpr, ref_pair.size() * 2));
  CHECK_CUDA(cudaMalloc(&dar, ref_ar.size() * 2));
  CHECK_CUDA(cudaMemcpy(ddest, hdest.data(), hdest.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dmsg, hmsg.data(), hmsg.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dgf, hgf.data(), hgf.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dstack, hstack.data(), hstack.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dlast, hlast.data(), hlast.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dadd, hadd.data(), hadd.size() * 2, cudaMemcpyHostToDevice));

  OnecatLoopControllerDesc ld{};
  ld.dest_fp32 = ddest; ld.msg_fp32 = dmsg; ld.gain_forget_fp32 = dgf;
  ld.norm_weight = dnw; ld.output_fp16 = dbl;
  ld.num_streams = S; ld.num_dest_streams = S; ld.num_norm_streams = S;
  ld.num_tokens = T; ld.hidden_size = H; ld.eps = eps; ld.norm_eps = eps;
  CHECK_OK(onecat_loop_controller_blend_norm(&ld, stream));

  ld.output_fp16 = dpr;
  CHECK_OK(onecat_loop_controller_pair_norm(&ld, stream));

  OnecatAttnResStackDesc ad{};
  ad.stack = dstack; ad.last = dlast; ad.addend = dadd;
  ad.queries_fp32 = dq; ad.norm_weight = dnw; ad.output = dar;
  ad.num_tokens = T; ad.num_stack = NSTACK; ad.num_queries = NQ;
  ad.hidden_size = H; ad.stack_stride_tokens = T;
  ad.eps = eps; ad.norm_eps = eps; ad.normalize_values = false;
  CHECK_OK(onecat_attn_res_stack_mix(&ad, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> gbl(ref_blend.size()), gpr(ref_pair.size()), gar(ref_ar.size());
  CHECK_CUDA(cudaMemcpy(gbl.data(), dbl, gbl.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(gpr.data(), dpr, gpr.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(gar.data(), dar, gar.size() * 2, cudaMemcpyDeviceToHost));

  assert_close_f16("loop_ctrl_blend_norm_reg(H=2304)", gbl, ref_blend, 2e-3f);
  assert_close_f16("loop_ctrl_pair_norm_reg(H=2304)", gpr, ref_pair, 2e-3f);
  assert_close_f16("attn_res_stack_mix_reg(H=2304)", gar, ref_ar, 2e-3f);

  cudaFree(ddest); cudaFree(dmsg); cudaFree(dgf); cudaFree(dq);
  cudaFree(dnw); cudaFree(dstack); cudaFree(dlast); cudaFree(dadd);
  cudaFree(dbl); cudaFree(dpr); cudaFree(dar);
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));

  run_moe_wna16_case(sess, stream, 37, false, true);   // Gemma-4 ROW_MAJOR GeGLU tail
  run_moe_wna16_case(sess, stream, 64, true, false);   // Qwen3.6 AWQ_QPN SwiGLU
  run_moe_softcap_case(sess, stream, 1);               // Inkling-2 vectorized decode
  run_moe_softcap_case(sess, stream, 37);              // Inkling-2 grouped TC tail
  run_moe_softcap_case(sess, stream, 64);              // Inkling-2 grouped TC interior
  test_moe_nvfp4_grouped_qpn2(sess, stream);           // Qwen4 QPN2 + shared + u4 reduce
  test_hc_prefill_parity(stream);                      // Qwen4 HC prefill parity
  test_d512_k_eq_v_attention(sess, stream);            // Gemma-4 D=512 k_eq_v FA2+SplitK
  test_rel_paged_attn_d128(sess, stream);              // Inkling-2 D=128 rel-attn SMEM+SplitK
  test_sconv_attn_res_reg_cache(stream);               // Core single-pass reg-cached norms

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("ALL SM75 PASS #2/#3 KERNEL PARITY TESTS PASSED.\n");
  return 0;
}
