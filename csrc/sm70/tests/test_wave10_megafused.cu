// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Real-Silicon SM70 Precision, CUDA-Graph Replay & Latency
// Suite for Wave-10 Mega-Fused Kernels:
//   1. onecat_moe_shared_gu_router_plan_sqrtsp_m8 (E=384,K=6 and E=128,K=3)
//   2. onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32 (W13 KS=4 + inline W2 sh_dn)
//      + onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32 (M=12,24)
//   3. onecat_dense_fp8_qpn8_chain2_m8 (wo_a -> wo_b, SplitK2 & SplitK1)
//   4. onecat_dense_linear_ex_rmsnorm(K=5120) + onecat_spec_ctx_prep_ring_multi_fp16
//   5. onecat_dense_fp8_qpn8_qkv_chain_m8 (wq_a+wkv -> q_norm -> wq_b[+idx])
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_CU(expr)                                                     \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                         \
      ++g_failures;                                                        \
      return false;                                                        \
    }                                                                      \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  inline uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
  }
  inline float uniform(float lo, float hi) {
    const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

// Deterministic valid FP8 E4M3FN byte (avoid NaN 0x7F/0xFF and extreme values).
inline uint8_t rand_fp8_byte(XorShift64& rng) {
  const uint64_t r = rng.next();
  const uint8_t sign = static_cast<uint8_t>((r & 1u) << 7);
  const uint8_t exp = static_cast<uint8_t>(3u + ((r >> 1) % 7u));  // exp 3..9
  const uint8_t man = static_cast<uint8_t>((r >> 8) & 7u);
  return static_cast<uint8_t>(sign | (exp << 3) | man);
}

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  bool alloc(size_t n) {
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = n;
    if (n == 0) return true;
    return cudaMalloc(&ptr, n) == cudaSuccess;
  }
};

float max_abs_diff_fp16(const std::vector<half>& a, const std::vector<half>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float fa = __half2float(a[i]);
    const float fb = __half2float(b[i]);
    if (!std::isfinite(fa) || !std::isfinite(fb)) return 1e9f;
    m = std::max(m, std::fabs(fa - fb));
  }
  return m;
}

float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

// The test fills and clears device buffers with cudaMemcpy / cudaMemset on the legacy
// default stream; a memset or a pageable upload can return before the device has executed it.
// The session compute stream is non-blocking and does not wait for the default stream, so a
// kernel launched on it can run before such a write lands: it reads stale input or has its
// output overwritten. Called before every library call that follows default-stream writes.
cudaError_t drain_default_stream() { return cudaDeviceSynchronize(); }

// ============================================================================
// Test 1: Balanced Shared_GU(SK=2) + Router(SK=5) + Fused TopK/Plan/ShSwiGLU
// ============================================================================
bool test_shared_gu_router_case(OnecatSession sess, OnecatStream stream, int E,
                                int K, int I_sh, int block_n, int block_k,
                                const std::vector<int>& m_list,
                                bool run_bench) {
  constexpr int H = 5120;
  constexpr int max_m = 8;
  constexpr float swiglu_limit = 10.0f;
  constexpr float routed_scale = 1.5f;
  XorShift64 rng(0x1001ull + static_cast<uint64_t>(E) * 17u);

  const int gu_n = 2 * I_sh;
  const int gu_nb = gu_n / block_n;
  const int gu_kb = H / block_k;

  std::vector<uint8_t> h_gu_raw(static_cast<size_t>(gu_n) * H);
  std::vector<float> h_gu_sc(static_cast<size_t>(gu_nb) * gu_kb);
  std::vector<half> h_rw(static_cast<size_t>(E) * H);
  std::vector<float> h_rb(static_cast<size_t>(E));
  for (auto& v : h_gu_raw) v = rand_fp8_byte(rng);
  for (auto& v : h_gu_sc) v = rng.uniform(0.004f, 0.012f);
  for (auto& v : h_rw) v = __float2half_rn(rng.uniform(-0.08f, 0.08f));
  for (auto& v : h_rb) v = rng.uniform(-0.15f, 0.15f);

  DevBuf d_x, d_gu_raw, d_gu_qpn, d_gu_sc, d_rw, d_rb, d_ws_rt, d_ws_sh, d_ws_lin;
  DevBuf d_gu_out_ref, d_mid_ref, d_mid_got;
  DevBuf d_ids_ref, d_w_ref, d_perm_ref, d_gids_ref, d_goff_ref;
  DevBuf d_ids_got, d_w_got, d_perm_got, d_gids_got, d_goff_got;
  CHECK_COND(d_x.alloc(static_cast<size_t>(max_m) * H * 2), "alloc d_x");
  CHECK_COND(d_gu_raw.alloc(h_gu_raw.size()), "alloc d_gu_raw");
  CHECK_COND(d_gu_qpn.alloc(h_gu_raw.size()), "alloc d_gu_qpn");
  CHECK_COND(d_gu_sc.alloc(h_gu_sc.size() * 4), "alloc d_gu_sc");
  CHECK_COND(d_rw.alloc(h_rw.size() * 2), "alloc d_rw");
  CHECK_COND(d_rb.alloc(h_rb.size() * 4), "alloc d_rb");
  CHECK_COND(d_ws_rt.alloc(static_cast<size_t>(max_m) * 5 * E * 4), "alloc ws_rt");
  CHECK_COND(d_ws_sh.alloc(4u * static_cast<size_t>(max_m) * gu_n * 4), "alloc ws_sh");
  CHECK_COND(d_ws_lin.alloc(4u * 1024u * 1024u), "alloc ws_lin");
  CHECK_COND(d_gu_out_ref.alloc(static_cast<size_t>(max_m) * gu_n * 2), "alloc gu_out");
  CHECK_COND(d_mid_ref.alloc(static_cast<size_t>(max_m) * I_sh * 2), "alloc mid_ref");
  CHECK_COND(d_mid_got.alloc(static_cast<size_t>(max_m) * I_sh * 2), "alloc mid_got");
  const size_t max_s = static_cast<size_t>(max_m) * K;
  CHECK_COND(d_ids_ref.alloc(max_s * 4) && d_w_ref.alloc(max_s * 4) &&
                 d_perm_ref.alloc(max_s * 4) && d_gids_ref.alloc(max_s * 4) &&
                 d_goff_ref.alloc((max_s + 1) * 4),
             "alloc ref route");
  CHECK_COND(d_ids_got.alloc(max_s * 4) && d_w_got.alloc(max_s * 4) &&
                 d_perm_got.alloc(max_s * 4) && d_gids_got.alloc(max_s * 4) &&
                 d_goff_got.alloc((max_s + 1) * 4),
             "alloc got route");

  CHECK_CU(cudaMemcpy(d_gu_raw.ptr, h_gu_raw.data(), h_gu_raw.size(),
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_gu_sc.ptr, h_gu_sc.data(), h_gu_sc.size() * 4,
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_rw.ptr, h_rw.data(), h_rw.size() * 2,
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_rb.ptr, h_rb.data(), h_rb.size() * 4,
                      cudaMemcpyHostToDevice));
  CHECK_CU(drain_default_stream());
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_gu_raw.ptr, d_gu_qpn.ptr, 1, gu_n, H,
                                       stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int m : m_list) {
    const size_t s_cnt = static_cast<size_t>(m) * K;
    const size_t ng_max = std::min<size_t>(s_cnt, static_cast<size_t>(E));
    std::vector<half> h_x(static_cast<size_t>(m) * H);
    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_CU(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * 2,
                        cudaMemcpyHostToDevice));

    const void* gu_w[1] = {d_gu_qpn.ptr};
    const void* gu_s[1] = {d_gu_sc.ptr};
    void* gu_o[1] = {d_gu_out_ref.ptr};
    const int32_t gu_n_arr[1] = {gu_n};
    OnecatDenseLinearExDesc gu_desc{};
    gu_desc.a_fp16 = d_x.ptr;
    gu_desc.w_codes = gu_w;
    gu_desc.w_scales = gu_s;
    gu_desc.outputs = gu_o;
    gu_desc.w_n_list = gu_n_arr;
    gu_desc.out_n_list = gu_n_arr;
    gu_desc.workspace = d_ws_lin.ptr;
    gu_desc.workspace_bytes = d_ws_lin.bytes;
    gu_desc.num_weights = 1;
    gu_desc.num_outs = 1;
    gu_desc.m = m;
    gu_desc.k = H;
    gu_desc.block_n = block_n;
    gu_desc.block_k = block_k;
    gu_desc.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    gu_desc.layout = ONECAT_LAYOUT_FP8_QPN8;

    OnecatMoeRouterSqrtSpDesc rt_ref{};
    rt_ref.x_fp16 = d_x.ptr;
    rt_ref.w_fp16 = d_rw.ptr;
    rt_ref.bias_fp32 = static_cast<const float*>(d_rb.ptr);
    rt_ref.ws_scores_fp32 = static_cast<float*>(d_ws_rt.ptr);
    rt_ref.out_ids = static_cast<int32_t*>(d_ids_ref.ptr);
    rt_ref.out_weights = static_cast<float*>(d_w_ref.ptr);
    rt_ref.num_tokens = m;
    rt_ref.num_experts = E;
    rt_ref.hidden_size = H;
    rt_ref.top_k = K;
    rt_ref.routed_scaling_factor = routed_scale;
    rt_ref.norm_topk_prob = true;

    auto run_ref = [&]() -> bool {
      CHECK_OK(onecat_dense_linear_ex(sess, &gu_desc, stream));
      CHECK_OK(onecat_silu_and_mul_fp16(d_gu_out_ref.ptr, d_mid_ref.ptr, m,
                                        I_sh, swiglu_limit, stream));
      CHECK_OK(onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
          &rt_ref, static_cast<int32_t*>(d_perm_ref.ptr),
          static_cast<int32_t*>(d_gids_ref.ptr),
          static_cast<int32_t*>(d_goff_ref.ptr), stream));
      return true;
    };

    OnecatMoeRouterSqrtSpDesc rt_got = rt_ref;
    rt_got.out_ids = static_cast<int32_t*>(d_ids_got.ptr);
    rt_got.out_weights = static_cast<float*>(d_w_got.ptr);

    auto run_fused = [&]() -> bool {
      CHECK_OK(onecat_moe_shared_gu_router_plan_sqrtsp_m8(
          sess, &rt_got, d_gu_qpn.ptr, static_cast<const float*>(d_gu_sc.ptr),
          d_mid_got.ptr, static_cast<float*>(d_ws_sh.ptr), d_ws_sh.bytes, I_sh,
          block_n, block_k, swiglu_limit, static_cast<int32_t*>(d_perm_got.ptr),
          static_cast<int32_t*>(d_gids_got.ptr),
          static_cast<int32_t*>(d_goff_got.ptr), stream));
      return true;
    };

    CHECK_CU(drain_default_stream());
    if (!run_fused()) return false;
    CHECK_OK(onecat_stream_sync(stream));

    OnecatGraphCache gc = nullptr;
    CHECK_OK(onecat_graph_cache_create(sess, &gc));
    CHECK_OK(onecat_graph_begin_capture(gc, stream));
    if (!run_fused()) return false;
    CHECK_OK(onecat_graph_end_capture(gc, 1u, stream));

    for (int rep = 0; rep < 9; ++rep) {
      CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    }
    CHECK_OK(onecat_stream_sync(stream));

    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, h_x.data(), h_x.size() * 2,
                                     stream));
    CHECK_OK(onecat_stream_sync(stream));
    if (!run_ref()) return false;
    CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<half> mid_ref(static_cast<size_t>(m) * I_sh),
        mid_got(static_cast<size_t>(m) * I_sh);
    std::vector<int32_t> ids_ref(s_cnt), ids_got(s_cnt), perm_ref(s_cnt),
        perm_got(s_cnt), gids_ref(ng_max), gids_got(ng_max),
        goff_ref(ng_max + 1), goff_got(ng_max + 1);
    std::vector<float> w_ref(s_cnt), w_got(s_cnt);
    CHECK_CU(cudaMemcpy(mid_ref.data(), d_mid_ref.ptr, mid_ref.size() * 2,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(mid_got.data(), d_mid_got.ptr, mid_got.size() * 2,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(ids_ref.data(), d_ids_ref.ptr, s_cnt * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(ids_got.data(), d_ids_got.ptr, s_cnt * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(w_ref.data(), d_w_ref.ptr, s_cnt * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(w_got.data(), d_w_got.ptr, s_cnt * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(perm_ref.data(), d_perm_ref.ptr, s_cnt * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(perm_got.data(), d_perm_got.ptr, s_cnt * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(gids_ref.data(), d_gids_ref.ptr, ng_max * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(gids_got.data(), d_gids_got.ptr, ng_max * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(goff_ref.data(), d_goff_ref.ptr, (ng_max + 1) * 4,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(goff_got.data(), d_goff_got.ptr, (ng_max + 1) * 4,
                        cudaMemcpyDeviceToHost));

    const float mid_err = max_abs_diff_fp16(mid_ref, mid_got);
    const float w_err = max_abs_diff_f32(w_ref, w_got);
    int id_mm = 0, plan_mm = 0;
    for (size_t i = 0; i < s_cnt; ++i) {
      if (ids_ref[i] != ids_got[i]) ++id_mm;
      if (perm_ref[i] != perm_got[i]) ++plan_mm;
    }
    for (size_t i = 0; i < ng_max; ++i) {
      if (gids_ref[i] != gids_got[i]) ++plan_mm;
    }
    for (size_t i = 0; i <= ng_max; ++i) {
      if (goff_ref[i] != goff_got[i]) ++plan_mm;
    }

    std::printf(
        "[T1 shgu+router E=%d K=%d I=%d M=%d] mid_max_err=%.6f w_err=%.2e "
        "id_mm=%d plan_mm=%d\n",
        E, K, I_sh, m, mid_err, w_err, id_mm, plan_mm);
    CHECK_COND(mid_err < 2e-3f, "shared_mid_fp16 err < 2e-3");
    CHECK_COND(w_err < 1e-4f, "router weight err < 1e-4");
    CHECK_COND(id_mm == 0, "router expert_ids exact match");
    CHECK_COND(plan_mm == 0, "route plan perm/gids/goff exact match");

    if (run_bench && m == 6) {
      OnecatEvent e0 = nullptr, e1 = nullptr;
      CHECK_OK(onecat_event_create(sess, true, &e0));
      CHECK_OK(onecat_event_create(sess, true, &e1));
      constexpr int iters = 200;
      for (int i = 0; i < 20; ++i) run_ref();
      CHECK_OK(onecat_event_record(e0, stream));
      for (int i = 0; i < iters; ++i) run_ref();
      CHECK_OK(onecat_event_record(e1, stream));
      CHECK_OK(onecat_event_sync(e1));
      float us_ref = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_ref));

      for (int i = 0; i < 20; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e0, stream));
      for (int i = 0; i < iters; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e1, stream));
      CHECK_OK(onecat_event_sync(e1));
      float us_fus = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_fus));
      std::printf(
          "  [BENCH T1 M=6 E=%d] unfused=%.2f us vs balanced=%.2f us "
          "(save=%.2f us/L, %.2f ms/40L)\n",
          E, us_ref / iters, us_fus / iters, (us_ref - us_fus) / iters,
          (us_ref - us_fus) * 40.0f / (iters * 1000.0f));
      onecat_event_destroy(e0);
      onecat_event_destroy(e1);
    }
    onecat_graph_cache_destroy(gc);
  }
  return true;
}

// ============================================================================
// Test 2: Wave-10b Pure W13(KS=4) + W2 Inline FP8-QPN8 Shared Down (M<=8)
//         AND Planned SG4 W13(KS=5) Fallback (M=12,24)
// ============================================================================
bool test_moe_fused_shared_w13_ks4(OnecatSession sess, OnecatStream stream) {
  constexpr int E = 64;
  constexpr int K = 6;
  constexpr int H = 5120;
  constexpr int I = 288;
  constexpr int max_m = 24;
  constexpr int bn = 32;
  constexpr int bk = 32;
  constexpr float swiglu_limit = 10.0f;
  XorShift64 rng(0x2002ull);

  const size_t w13_c_bytes = static_cast<size_t>(E) * (2 * I) * (H / 2);
  const size_t w13_s_bytes = static_cast<size_t>(E) * (2 * I) * (H / 32);
  const size_t w2_c_bytes = static_cast<size_t>(E) * H * (I / 2);
  const size_t w2_s_bytes = static_cast<size_t>(E) * H * (I / 32);
  const size_t dn_c_bytes = static_cast<size_t>(H) * I;
  const size_t dn_s_elems = static_cast<size_t>(H / bn) * (I / bk);

  std::vector<uint8_t> h_w13c(w13_c_bytes), h_w13s(w13_s_bytes);
  std::vector<uint8_t> h_w2c(w2_c_bytes), h_w2s(w2_s_bytes);
  std::vector<uint8_t> h_dnc(dn_c_bytes);
  std::vector<float> h_dns(dn_s_elems);
  for (auto& v : h_w13c) v = static_cast<uint8_t>(rng.next());
  for (auto& v : h_w13s) v = static_cast<uint8_t>(118u + (rng.next() % 7u));
  for (auto& v : h_w2c) v = static_cast<uint8_t>(rng.next());
  for (auto& v : h_w2s) v = static_cast<uint8_t>(118u + (rng.next() % 7u));
  for (auto& v : h_dnc) v = rand_fp8_byte(rng);
  for (auto& v : h_dns) v = rng.uniform(0.008f, 0.025f);

  DevBuf d_w13c, d_w13s, d_w13g, d_w2c, d_w2s, d_w2g, d_pre_ws;
  DevBuf d_dn_raw, d_dn_qpn, d_dn_sc, d_sh_mid, d_ws_lin;
  DevBuf d_x, d_sh, d_ids, d_w, d_perm, d_gids, d_goff;
  DevBuf d_out_ref, d_out_got, d_w2_part, d_ws;
  CHECK_COND(d_w13c.alloc(w13_c_bytes) && d_w13s.alloc(w13_s_bytes) &&
                 d_w13g.alloc(E * 4) && d_w2c.alloc(w2_c_bytes) &&
                 d_w2s.alloc(w2_s_bytes) && d_w2g.alloc(E * 4) &&
                 d_dn_raw.alloc(dn_c_bytes) && d_dn_qpn.alloc(dn_c_bytes) &&
                 d_dn_sc.alloc(dn_s_elems * 4) &&
                 d_sh_mid.alloc(static_cast<size_t>(max_m) * I * 2) &&
                 d_ws_lin.alloc(4u * 1024u * 1024u),
             "alloc moe weights");
  CHECK_COND(d_pre_ws.alloc(std::max(w13_c_bytes, w2_c_bytes) / E + 1024u * 1024u),
             "alloc prepack ws");
  CHECK_COND(d_x.alloc(static_cast<size_t>(max_m) * H * 2) &&
                 d_sh.alloc(static_cast<size_t>(max_m) * H * 2) &&
                 d_ids.alloc(max_m * K * 4) && d_w.alloc(max_m * K * 4) &&
                 d_perm.alloc(max_m * K * 4) && d_gids.alloc(max_m * K * 4) &&
                 d_goff.alloc((max_m * K + 1) * 4) &&
                 d_out_ref.alloc(static_cast<size_t>(max_m) * H * 4) &&
                 d_out_got.alloc(static_cast<size_t>(max_m) * H * 4) &&
                 d_w2_part.alloc(static_cast<size_t>(4) * max_m * H * 4) &&
                 d_ws.alloc(8u * 1024u * 1024u),
             "alloc moe scratch");

  CHECK_CU(cudaMemcpy(d_w13c.ptr, h_w13c.data(), w13_c_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w13s.ptr, h_w13s.data(), w13_s_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w2c.ptr, h_w2c.data(), w2_c_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w2s.ptr, h_w2s.data(), w2_s_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_dn_raw.ptr, h_dnc.data(), dn_c_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_dn_sc.ptr, h_dns.data(), dn_s_elems * 4, cudaMemcpyHostToDevice));

  OnecatMoeMxfp4PrepackDesc p13{};
  p13.codes_inout = d_w13c.ptr;
  p13.scales_inout = d_w13s.ptr;
  p13.gscales_out = static_cast<float*>(d_w13g.ptr);
  p13.workspace = d_pre_ws.ptr;
  p13.workspace_bytes = d_pre_ws.bytes;
  p13.num_experts = E;
  p13.n_rows = 2 * I;
  p13.k_cols = H;
  CHECK_CU(drain_default_stream());
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p13, stream));

  OnecatMoeMxfp4PrepackDesc p2 = p13;
  p2.codes_inout = d_w2c.ptr;
  p2.scales_inout = d_w2s.ptr;
  p2.gscales_out = static_cast<float*>(d_w2g.ptr);
  p2.n_rows = H;
  p2.k_cols = I;
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p2, stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_dn_raw.ptr, d_dn_qpn.ptr, 1, H, I, stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int m : {1, 5, 6, 8, 12, 24}) {
    const int S = m * K;
    const int ng_max = std::min(S, E);
    std::vector<half> h_x(static_cast<size_t>(m) * H);
    std::vector<half> h_sh_mid(static_cast<size_t>(m) * I);
    std::vector<int32_t> h_ids(S);
    std::vector<float> h_w(S);
    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.7f, 0.7f));
    for (auto& v : h_sh_mid) v = __float2half_rn(rng.uniform(-0.7f, 0.7f));
    for (int t = 0; t < m; ++t) {
      int base = static_cast<int>(rng.next() % E);
      for (int kk = 0; kk < K; ++kk) {
        h_ids[t * K + kk] = (base + kk * 7) % E;
        h_w[t * K + kk] = 0.25f;
      }
    }
    std::vector<std::vector<int32_t>> buckets(E);
    for (int s = 0; s < S; ++s) buckets[h_ids[s]].push_back(s);
    std::vector<int32_t> h_perm, h_gids(ng_max, 0), h_goff(ng_max + 1, S);
    int gidx = 0;
    for (int e = 0; e < E; ++e) {
      if (buckets[e].empty()) continue;
      h_gids[gidx] = e;
      h_goff[gidx] = static_cast<int32_t>(h_perm.size());
      for (int s : buckets[e]) h_perm.push_back(s);
      ++gidx;
    }
    for (int g = gidx; g <= ng_max; ++g) h_goff[g] = S;

    CHECK_CU(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_sh_mid.ptr, h_sh_mid.data(), h_sh_mid.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_ids.ptr, h_ids.data(), S * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_w.ptr, h_w.data(), S * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_perm.ptr, h_perm.data(), S * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_gids.ptr, h_gids.data(), ng_max * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_goff.ptr, h_goff.data(), (ng_max + 1) * 4, cudaMemcpyHostToDevice));
    CHECK_CU(drain_default_stream());

    // Compute reference d_sh = shared_down(d_sh_mid) via dense_linear_ex.
    const void* dn_w[1] = {d_dn_qpn.ptr};
    const void* dn_s[1] = {d_dn_sc.ptr};
    void* dn_o[1] = {d_sh.ptr};
    const int32_t dn_n[1] = {H};
    OnecatDenseLinearExDesc dn_desc{};
    dn_desc.a_fp16 = d_sh_mid.ptr;
    dn_desc.w_codes = dn_w;
    dn_desc.w_scales = dn_s;
    dn_desc.outputs = dn_o;
    dn_desc.w_n_list = dn_n;
    dn_desc.out_n_list = dn_n;
    dn_desc.workspace = d_ws_lin.ptr;
    dn_desc.workspace_bytes = d_ws_lin.bytes;
    dn_desc.num_weights = 1;
    dn_desc.num_outs = 1;
    dn_desc.m = m;
    dn_desc.k = I;
    dn_desc.block_n = bn;
    dn_desc.block_k = bk;
    dn_desc.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    dn_desc.layout = ONECAT_LAYOUT_FP8_QPN8;

    OnecatMoeMxfp4ForwardDesc ref_d{};
    ref_d.hidden_states = d_x.ptr;
    ref_d.w13_qcodes = d_w13c.ptr;
    ref_d.w13_qscales = d_w13s.ptr;
    ref_d.w13_gscales = static_cast<const float*>(d_w13g.ptr);
    ref_d.w2_qcodes = d_w2c.ptr;
    ref_d.w2_qscales = d_w2s.ptr;
    ref_d.w2_gscales = static_cast<const float*>(d_w2g.ptr);
    ref_d.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
    ref_d.expert_weights = static_cast<const float*>(d_w.ptr);
    ref_d.shared_out_fp16 = d_sh.ptr;
    ref_d.output_fp32 = static_cast<float*>(d_out_ref.ptr);
    ref_d.workspace = d_ws.ptr;
    ref_d.workspace_bytes = d_ws.bytes;
    ref_d.num_tokens = m;
    ref_d.num_experts = E;
    ref_d.top_k = K;
    ref_d.hidden_size = H;
    ref_d.intermediate_size = I;
    ref_d.swiglu_limit = swiglu_limit;

    OnecatMoeMxfp4ForwardDesc got_d = ref_d;
    got_d.output_fp32 = static_cast<float*>(d_out_got.ptr);

    const bool test_fused_sh = (m <= 8);
    if (test_fused_sh) {
      got_d.shared_out_fp16 = nullptr;
      auto run_dir = [&]() -> bool {
        CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
            sess, &got_d, static_cast<const int32_t*>(d_perm.ptr),
            static_cast<const int32_t*>(d_gids.ptr),
            static_cast<const int32_t*>(d_goff.ptr), d_dn_qpn.ptr,
            static_cast<const float*>(d_dn_sc.ptr), d_sh_mid.ptr, bn, bk,
            nullptr, stream));
        return true;
      };
      auto run_sg4 = [&]() -> bool {
        CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
            sess, &got_d, static_cast<const int32_t*>(d_perm.ptr),
            static_cast<const int32_t*>(d_gids.ptr),
            static_cast<const int32_t*>(d_goff.ptr), d_dn_qpn.ptr,
            static_cast<const float*>(d_dn_sc.ptr), d_sh_mid.ptr, bn, bk,
            static_cast<float*>(d_w2_part.ptr), stream));
        return true;
      };
      if (!run_dir() || !run_sg4()) return false;
      CHECK_OK(onecat_stream_sync(stream));

      OnecatGraphCache gc = nullptr;
      CHECK_OK(onecat_graph_cache_create(sess, &gc));
      CHECK_OK(onecat_graph_begin_capture(gc, stream));
      if (!run_dir()) return false;
      CHECK_OK(onecat_graph_end_capture(gc, 1u, stream));
      CHECK_OK(onecat_graph_begin_capture(gc, stream));
      if (!run_sg4()) return false;
      CHECK_OK(onecat_graph_end_capture(gc, 2u, stream));

      for (int rep = 0; rep < 9; ++rep) {
        CHECK_OK(onecat_graph_launch(gc, 1u, stream));
        CHECK_OK(onecat_graph_launch(gc, 2u, stream));
      }
      CHECK_OK(onecat_stream_sync(stream));

      for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.7f, 0.7f));
      for (auto& v : h_sh_mid) v = __float2half_rn(rng.uniform(-0.7f, 0.7f));
      CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, h_x.data(), h_x.size() * 2, stream));
      CHECK_OK(onecat_memcpy_h2d_async(d_sh_mid.ptr, h_sh_mid.data(), h_sh_mid.size() * 2, stream));
      CHECK_OK(onecat_stream_sync(stream));
      CHECK_OK(onecat_dense_linear_ex(sess, &dn_desc, stream));
      CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &ref_d, stream));
      CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_graph_launch(gc, 2u, stream));
      CHECK_OK(onecat_stream_sync(stream));

      std::vector<float> out_ref(static_cast<size_t>(m) * H),
          out_dir(static_cast<size_t>(m) * H),
          h_part(static_cast<size_t>(4) * m * H);
      CHECK_CU(cudaMemcpy(out_ref.data(), d_out_ref.ptr, out_ref.size() * 4,
                          cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(out_dir.data(), d_out_got.ptr, out_dir.size() * 4,
                          cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(h_part.data(), d_w2_part.ptr, h_part.size() * 4,
                          cudaMemcpyDeviceToHost));
      std::vector<float> sg_sum(static_cast<size_t>(m) * H, 0.0f);
      for (size_t i = 0; i < sg_sum.size(); ++i) {
        float s = 0.0f;
        for (int g = 0; g < 4; ++g) s += h_part[static_cast<size_t>(g) * m * H + i];
        sg_sum[i] = s;
      }
      const float dir_err = max_abs_diff_f32(out_ref, out_dir);
      const float sg_err = max_abs_diff_f32(out_ref, sg_sum);
      const float dir_vs_sg4 = max_abs_diff_f32(out_dir, sg_sum);
      std::printf(
          "[T2 W13-KS4+inline-shdn M=%d] dir_vs_fp16ref=%.2e sg4_vs_fp16ref=%.2e "
          "dir_vs_sg4=%.2e\n",
          m, dir_err, sg_err, dir_vs_sg4);
      CHECK_COND(dir_vs_sg4 < 2e-4f, "fused-shared direct vs sg4 err < 2e-4");
      CHECK_COND(dir_err < 5e-3f, "fused-shared direct_out err < 5e-3");
      CHECK_COND(sg_err < 5e-3f, "fused-shared sg4 err < 5e-3");
      onecat_graph_cache_destroy(gc);
    } else {
      CHECK_OK(onecat_dense_linear_ex(sess, &dn_desc, stream));
      CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &ref_d, stream));
      CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
          sess, &got_d, static_cast<const int32_t*>(d_perm.ptr),
          static_cast<const int32_t*>(d_gids.ptr),
          static_cast<const int32_t*>(d_goff.ptr),
          static_cast<float*>(d_w2_part.ptr), stream));
      CHECK_OK(onecat_stream_sync(stream));
      std::vector<float> out_ref(static_cast<size_t>(m) * H),
          h_part(static_cast<size_t>(4) * m * H);
      std::vector<half> h_sh(static_cast<size_t>(m) * H);
      CHECK_CU(cudaMemcpy(out_ref.data(), d_out_ref.ptr, out_ref.size() * 4,
                          cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(h_part.data(), d_w2_part.ptr, h_part.size() * 4,
                          cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(h_sh.data(), d_sh.ptr, h_sh.size() * 2,
                          cudaMemcpyDeviceToHost));
      std::vector<float> sg_sum(static_cast<size_t>(m) * H, 0.0f);
      for (size_t i = 0; i < sg_sum.size(); ++i) {
        float s = __half2float(h_sh[i]);
        for (int g = 0; g < 4; ++g) s += h_part[static_cast<size_t>(g) * m * H + i];
        sg_sum[i] = s;
      }
      const float sg_err = max_abs_diff_f32(out_ref, sg_sum);
      std::printf("[T2 planned-KS5 SG4-part M=%d] max_abs_err=%.2e\n", m, sg_err);
      CHECK_COND(sg_err < 1e-3f, "planned-KS5 SG4-part err < 1e-3");
    }
  }
  return true;
}

// ============================================================================
// Test 3: Fused FP8-QPN8 2-Stage Chain (`wo_a -> wo_b`, M <= 8)
// ============================================================================
bool test_fp8_chain2_case(OnecatSession sess, OnecatStream stream, int K1,
                          int N1, int N2, int block_n, int block_k,
                          bool run_bench) {
  constexpr int max_m = 8;
  XorShift64 rng(0x3003ull + static_cast<uint64_t>(N1));

  const int w1_nb = N1 / block_n;
  const int w1_kb = K1 / block_k;
  const int w2_nb = N2 / block_n;
  const int w2_kb = N1 / block_k;

  std::vector<uint8_t> h_w1(static_cast<size_t>(N1) * K1);
  std::vector<float> h_s1(static_cast<size_t>(w1_nb) * w1_kb);
  std::vector<uint8_t> h_w2(static_cast<size_t>(N2) * N1);
  std::vector<float> h_s2(static_cast<size_t>(w2_nb) * w2_kb);
  for (auto& v : h_w1) v = rand_fp8_byte(rng);
  for (auto& v : h_s1) v = rng.uniform(0.004f, 0.012f);
  for (auto& v : h_w2) v = rand_fp8_byte(rng);
  for (auto& v : h_s2) v = rng.uniform(0.008f, 0.020f);

  DevBuf d_a, d_w1r, d_w1q, d_s1, d_w2r, d_w2q, d_s2;
  DevBuf d_mid_ref, d_out_ref, d_mid_got, d_out_got, d_ws;
  CHECK_COND(d_a.alloc(static_cast<size_t>(max_m) * K1 * 2) &&
                 d_w1r.alloc(h_w1.size()) && d_w1q.alloc(h_w1.size()) &&
                 d_s1.alloc(h_s1.size() * 4) && d_w2r.alloc(h_w2.size()) &&
                 d_w2q.alloc(h_w2.size()) && d_s2.alloc(h_s2.size() * 4) &&
                 d_mid_ref.alloc(static_cast<size_t>(max_m) * N1 * 2) &&
                 d_out_ref.alloc(static_cast<size_t>(max_m) * N2 * 2) &&
                 d_mid_got.alloc(static_cast<size_t>(max_m) * N1 * 2) &&
                 d_out_got.alloc(static_cast<size_t>(max_m) * N2 * 2) &&
                 d_ws.alloc(4u * 1024u * 1024u),
             "alloc chain2");

  CHECK_CU(cudaMemcpy(d_w1r.ptr, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_s1.ptr, h_s1.data(), h_s1.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w2r.ptr, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_s2.ptr, h_s2.data(), h_s2.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(drain_default_stream());
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w1r.ptr, d_w1q.ptr, 1, N1, K1, stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w2r.ptr, d_w2q.ptr, 1, N2, N1, stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int m : {1, 6, 8}) {
    std::vector<half> h_a(static_cast<size_t>(m) * K1);
    for (auto& v : h_a) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_CU(cudaMemcpy(d_a.ptr, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));

    const void* w1p[1] = {d_w1q.ptr};
    const void* s1p[1] = {d_s1.ptr};
    void* o1p[1] = {d_mid_ref.ptr};
    const int32_t n1a[1] = {N1};
    OnecatDenseLinearExDesc d1{};
    d1.a_fp16 = d_a.ptr;
    d1.w_codes = w1p;
    d1.w_scales = s1p;
    d1.outputs = o1p;
    d1.w_n_list = n1a;
    d1.out_n_list = n1a;
    d1.workspace = d_ws.ptr;
    d1.workspace_bytes = d_ws.bytes;
    d1.num_weights = 1;
    d1.num_outs = 1;
    d1.m = m;
    d1.k = K1;
    d1.block_n = block_n;
    d1.block_k = block_k;
    d1.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    d1.layout = ONECAT_LAYOUT_FP8_QPN8;

    const void* w2p[1] = {d_w2q.ptr};
    const void* s2p[1] = {d_s2.ptr};
    void* o2p[1] = {d_out_ref.ptr};
    const int32_t n2a[1] = {N2};
    OnecatDenseLinearExDesc d2 = d1;
    d2.a_fp16 = d_mid_ref.ptr;
    d2.w_codes = w2p;
    d2.w_scales = s2p;
    d2.outputs = o2p;
    d2.w_n_list = n2a;
    d2.out_n_list = n2a;
    d2.k = N1;

    auto run_ref = [&]() -> bool {
      CHECK_OK(onecat_dense_linear_ex(sess, &d1, stream));
      CHECK_OK(onecat_dense_linear_ex(sess, &d2, stream));
      return true;
    };
    auto run_fused = [&]() -> bool {
      CHECK_OK(onecat_dense_fp8_qpn8_chain2_m8(
          sess, d_a.ptr, d_w1q.ptr, static_cast<const float*>(d_s1.ptr),
          d_w2q.ptr, static_cast<const float*>(d_s2.ptr), d_mid_got.ptr,
          d_out_got.ptr, static_cast<float*>(d_ws.ptr), d_ws.bytes, m, K1, N1,
          N2, block_n, block_k, stream));
      return true;
    };

    CHECK_CU(drain_default_stream());
    if (!run_fused()) return false;
    CHECK_OK(onecat_stream_sync(stream));

    OnecatGraphCache gc = nullptr;
    CHECK_OK(onecat_graph_cache_create(sess, &gc));
    CHECK_OK(onecat_graph_begin_capture(gc, stream));
    if (!run_fused()) return false;
    CHECK_OK(onecat_graph_end_capture(gc, 1u, stream));

    for (int rep = 0; rep < 9; ++rep) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    for (auto& v : h_a) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_OK(onecat_memcpy_h2d_async(d_a.ptr, h_a.data(), h_a.size() * 2,
                                     stream));
    CHECK_OK(onecat_stream_sync(stream));
    if (!run_ref()) return false;
    CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<half> m_ref(static_cast<size_t>(m) * N1),
        m_got(static_cast<size_t>(m) * N1),
        o_ref(static_cast<size_t>(m) * N2), o_got(static_cast<size_t>(m) * N2);
    CHECK_CU(cudaMemcpy(m_ref.data(), d_mid_ref.ptr, m_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(m_got.data(), d_mid_got.ptr, m_got.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(o_ref.data(), d_out_ref.ptr, o_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(o_got.data(), d_out_got.ptr, o_got.size() * 2, cudaMemcpyDeviceToHost));

    const float merr = max_abs_diff_fp16(m_ref, m_got);
    const float oerr = max_abs_diff_fp16(o_ref, o_got);
    std::printf("[T3 chain2 K1=%d N1=%d N2=%d M=%d] mid_err=%.6f out_err=%.6f\n",
                K1, N1, N2, m, merr, oerr);
    CHECK_COND(merr < 2e-3f, "chain2 mid_fp16 err < 2e-3");
    CHECK_COND(oerr < 2e-3f, "chain2 out_fp16 err < 2e-3");

    if (run_bench && m == 6) {
      OnecatEvent e0 = nullptr, e1 = nullptr;
      CHECK_OK(onecat_event_create(sess, true, &e0));
      CHECK_OK(onecat_event_create(sess, true, &e1));
      constexpr int iters = 200;
      for (int i = 0; i < 20; ++i) run_ref();
      CHECK_OK(onecat_event_record(e0, stream));
      for (int i = 0; i < iters; ++i) run_ref();
      CHECK_OK(onecat_event_record(e1, stream));
      CHECK_OK(onecat_event_sync(e1));
      float us_ref = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_ref));

      for (int i = 0; i < 20; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e0, stream));
      for (int i = 0; i < iters; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e1, stream));
      CHECK_OK(onecat_event_sync(e1));
      float us_fus = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_fus));
      std::printf(
          "  [BENCH T3 M=6 %d->%d->%d] unfused=%.2f us vs chain2=%.2f us "
          "(save=%.2f us/L, %.2f ms/40L)\n",
          K1, N1, N2, us_ref / iters, us_fus / iters, (us_ref - us_fus) / iters,
          (us_ref - us_fus) * 40.0f / (iters * 1000.0f));
      onecat_event_destroy(e0);
      onecat_event_destroy(e1);
    }
    onecat_graph_cache_destroy(gc);
  }
  return true;
}

// ============================================================================
// Test 4: DSpark5 Fused RMSNorm(K=5120)+3wkv + 3-Layer Ctx Ring Prep
// ============================================================================
bool test_dspark_ctx_3l(OnecatSession sess, OnecatStream stream) {
  constexpr int K = 5120;
  constexpr int D = 512;
  constexpr int max_m = 8;
  constexpr int ring_len = 256;
  constexpr int num_slots = 4;
  constexpr int max_pos = 1024;
  constexpr int block_n = 32;
  constexpr int block_k = 32;
  constexpr float eps = 1e-6f;
  XorShift64 rng(0x4004ull);

  std::vector<half> h_x(static_cast<size_t>(max_m) * K);
  std::vector<half> h_nw(K);
  std::vector<float> h_cs(static_cast<size_t>(max_pos) * 64);
  for (auto& v : h_x) v = __float2half_rn(rng.uniform(-1.0f, 1.0f));
  for (auto& v : h_nw) v = __float2half_rn(rng.uniform(0.6f, 1.4f));
  for (int p = 0; p < max_pos; ++p) {
    for (int j = 0; j < 32; ++j) {
      const double ang = static_cast<double>(p) * std::pow(10000.0, -2.0 * j / 64.0);
      h_cs[p * 64 + j] = static_cast<float>(std::cos(ang));
      h_cs[p * 64 + 32 + j] = static_cast<float>(std::sin(ang));
    }
  }

  DevBuf d_x, d_x_norm, d_nw, d_cs, d_slots, d_pos, d_ws;
  DevBuf d_wr[3], d_wq[3], d_wscl[3], d_kvn[3];
  DevBuf d_kv_ref[3], d_kv_got[3], d_ring_ref[3], d_ring_got[3];
  CHECK_COND(d_x.alloc(h_x.size() * 2) && d_x_norm.alloc(h_x.size() * 2) &&
                 d_nw.alloc(h_nw.size() * 2) && d_cs.alloc(h_cs.size() * 4) &&
                 d_slots.alloc(max_m * 4) && d_pos.alloc(max_m * 4) &&
                 d_ws.alloc(4u * 1024u * 1024u),
             "alloc dspark base");
  CHECK_CU(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_nw.ptr, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_cs.ptr, h_cs.data(), h_cs.size() * 4, cudaMemcpyHostToDevice));

  const size_t ring_elems = static_cast<size_t>(num_slots) * ring_len * D;
  for (int li = 0; li < 3; ++li) {
    std::vector<uint8_t> hw(static_cast<size_t>(D) * K);
    std::vector<float> hs(static_cast<size_t>(D / block_n) * (K / block_k));
    std::vector<half> hkvn(D);
    for (auto& v : hw) v = rand_fp8_byte(rng);
    for (auto& v : hs) v = rng.uniform(0.005f, 0.015f);
    for (auto& v : hkvn) v = __float2half_rn(rng.uniform(0.7f, 1.3f));
    CHECK_COND(d_wr[li].alloc(hw.size()) && d_wq[li].alloc(hw.size()) &&
                   d_wscl[li].alloc(hs.size() * 4) &&
                   d_kvn[li].alloc(hkvn.size() * 2) &&
                   d_kv_ref[li].alloc(static_cast<size_t>(max_m) * D * 2) &&
                   d_kv_got[li].alloc(static_cast<size_t>(max_m) * D * 2) &&
                   d_ring_ref[li].alloc(ring_elems * 2) &&
                   d_ring_got[li].alloc(ring_elems * 2),
               "alloc dspark layer");
    CHECK_CU(cudaMemcpy(d_wr[li].ptr, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_wscl[li].ptr, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_kvn[li].ptr, hkvn.data(), hkvn.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CU(drain_default_stream());
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_wr[li].ptr, d_wq[li].ptr, 1, D, K, stream));
  }
  CHECK_OK(onecat_stream_sync(stream));

  const int m = 6;
  std::vector<int32_t> h_slots = {0, 1, 2, -1, 3, 1};
  std::vector<int32_t> h_pos = {17, 255, 512, 99, 777, 256};
  CHECK_CU(cudaMemcpy(d_slots.ptr, h_slots.data(), m * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_pos.ptr, h_pos.data(), m * 4, cudaMemcpyHostToDevice));
  for (int li = 0; li < 3; ++li) {
    CHECK_CU(cudaMemset(d_ring_ref[li].ptr, 0, ring_elems * 2));
    CHECK_CU(cudaMemset(d_ring_got[li].ptr, 0, ring_elems * 2));
  }

  // Reference: rms_norm + 3wkv + 3x spec_ctx_prep_ring_fp16
  const void* w_ptrs[3] = {d_wq[0].ptr, d_wq[1].ptr, d_wq[2].ptr};
  const void* s_ptrs[3] = {d_wscl[0].ptr, d_wscl[1].ptr, d_wscl[2].ptr};
  void* o_ref_ptrs[3] = {d_kv_ref[0].ptr, d_kv_ref[1].ptr, d_kv_ref[2].ptr};
  void* o_got_ptrs[3] = {d_kv_got[0].ptr, d_kv_got[1].ptr, d_kv_got[2].ptr};
  const int32_t n_list[3] = {D, D, D};

  OnecatRmsNormDesc nd{};
  nd.input = d_x.ptr;
  nd.weight = d_nw.ptr;
  nd.output = d_x_norm.ptr;
  nd.num_tokens = m;
  nd.hidden_size = K;
  nd.eps = eps;

  OnecatDenseLinearExDesc wkv_ref{};
  wkv_ref.a_fp16 = d_x_norm.ptr;
  wkv_ref.w_codes = w_ptrs;
  wkv_ref.w_scales = s_ptrs;
  wkv_ref.outputs = o_ref_ptrs;
  wkv_ref.w_n_list = n_list;
  wkv_ref.out_n_list = n_list;
  wkv_ref.workspace = d_ws.ptr;
  wkv_ref.workspace_bytes = d_ws.bytes;
  wkv_ref.num_weights = 3;
  wkv_ref.num_outs = 3;
  wkv_ref.m = m;
  wkv_ref.k = K;
  wkv_ref.block_n = block_n;
  wkv_ref.block_k = block_k;
  wkv_ref.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
  wkv_ref.layout = ONECAT_LAYOUT_FP8_QPN8;

  OnecatDenseLinearExDesc wkv_got = wkv_ref;
  wkv_got.a_fp16 = d_x.ptr;
  wkv_got.outputs = o_got_ptrs;

  const void* kv_raw_3l[3] = {d_kv_got[0].ptr, d_kv_got[1].ptr, d_kv_got[2].ptr};
  const void* kv_nw_3l[3] = {d_kvn[0].ptr, d_kvn[1].ptr, d_kvn[2].ptr};
  void* ring_3l[3] = {d_ring_got[0].ptr, d_ring_got[1].ptr, d_ring_got[2].ptr};

  auto run_ref = [&]() -> bool {
    CHECK_OK(onecat_rms_norm_fp16(&nd, stream));
    CHECK_OK(onecat_dense_linear_ex(sess, &wkv_ref, stream));
    for (int li = 0; li < 3; ++li) {
      OnecatSpecDraftPrepDesc pd{};
      pd.kv_raw_fp16 = d_kv_ref[li].ptr;
      pd.kv_norm_w_fp16 = d_kvn[li].ptr;
      pd.out_kv_fp16 = d_ring_ref[li].ptr;
      pd.cos_sin_cache = static_cast<const float*>(d_cs.ptr);
      pd.state_slots = static_cast<const int32_t*>(d_slots.ptr);
      pd.positions = static_cast<const int32_t*>(d_pos.ptr);
      pd.count = m;
      pd.head_dim = D;
      pd.ring_len = ring_len;
      pd.max_position = max_pos;
      pd.norm_eps = eps;
      CHECK_OK(onecat_spec_ctx_prep_ring_fp16(&pd, stream));
    }
    return true;
  };
  auto run_fused = [&]() -> bool {
    CHECK_OK(onecat_dense_linear_ex_rmsnorm(sess, &wkv_got, d_nw.ptr, eps, stream));
    CHECK_OK(onecat_spec_ctx_prep_ring_multi_fp16(
        kv_raw_3l, kv_nw_3l, ring_3l, static_cast<const float*>(d_cs.ptr),
        static_cast<const int32_t*>(d_slots.ptr),
        static_cast<const int32_t*>(d_pos.ptr), m, ring_len, max_pos, eps,
        stream));
    return true;
  };

  CHECK_CU(drain_default_stream());
  if (!run_ref() || !run_fused()) return false;
  CHECK_OK(onecat_stream_sync(stream));

  for (int li = 0; li < 3; ++li) {
    std::vector<half> kvr(static_cast<size_t>(m) * D), kvg(static_cast<size_t>(m) * D);
    std::vector<half> rr(ring_elems), rg(ring_elems);
    CHECK_CU(cudaMemcpy(kvr.data(), d_kv_ref[li].ptr, kvr.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(kvg.data(), d_kv_got[li].ptr, kvg.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(rr.data(), d_ring_ref[li].ptr, rr.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(rg.data(), d_ring_got[li].ptr, rg.size() * 2, cudaMemcpyDeviceToHost));
    const float kerr = max_abs_diff_fp16(kvr, kvg);
    const float rerr = max_abs_diff_fp16(rr, rg);
    std::printf("[T4 dspark-ctx L%d M=%d] kv_err=%.6f ring_err=%.6f\n", li, m,
                kerr, rerr);
    CHECK_COND(kerr < 3e-3f, "dspark rmsnorm+3wkv err < 3e-3");
    CHECK_COND(rerr < 5e-2f, "dspark ctx ring QDQ err bounded");
  }

  // Also verify bit-exactness of spec_ctx_prep_ring_3l_fp16 given identical kv_raw!
  const void* same_kv[3] = {d_kv_ref[0].ptr, d_kv_ref[1].ptr, d_kv_ref[2].ptr};
  for (int li = 0; li < 3; ++li) {
    CHECK_CU(cudaMemset(d_ring_got[li].ptr, 0, ring_elems * 2));
  }
  CHECK_CU(drain_default_stream());
  CHECK_OK(onecat_spec_ctx_prep_ring_multi_fp16(
      same_kv, kv_nw_3l, ring_3l, static_cast<const float*>(d_cs.ptr),
      static_cast<const int32_t*>(d_slots.ptr),
      static_cast<const int32_t*>(d_pos.ptr), m, ring_len, max_pos, eps,
      stream));
  CHECK_OK(onecat_stream_sync(stream));
  for (int li = 0; li < 3; ++li) {
    std::vector<half> rr(ring_elems), rg(ring_elems);
    CHECK_CU(cudaMemcpy(rr.data(), d_ring_ref[li].ptr, rr.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(rg.data(), d_ring_got[li].ptr, rg.size() * 2, cudaMemcpyDeviceToHost));
    const float berr = max_abs_diff_fp16(rr, rg);
    std::printf("[T4 ctx3l bit-exact L%d] diff=%.6f\n", li, berr);
    CHECK_COND(berr == 0.0f, "spec_ctx_prep_ring_3l_fp16 must be bit-exact!");
  }

  OnecatEvent e0 = nullptr, e1 = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &e0));
  CHECK_OK(onecat_event_create(sess, true, &e1));
  constexpr int iters = 200;
  for (int i = 0; i < 20; ++i) run_ref();
  CHECK_OK(onecat_event_record(e0, stream));
  for (int i = 0; i < iters; ++i) run_ref();
  CHECK_OK(onecat_event_record(e1, stream));
  CHECK_OK(onecat_event_sync(e1));
  float us_ref = 0.0f;
  CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_ref));

  for (int i = 0; i < 20; ++i) run_fused();
  CHECK_OK(onecat_event_record(e0, stream));
  for (int i = 0; i < iters; ++i) run_fused();
  CHECK_OK(onecat_event_record(e1, stream));
  CHECK_OK(onecat_event_sync(e1));
  float us_fus = 0.0f;
  CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_fus));
  std::printf(
      "  [BENCH T4 M=6 dspark ctx_commit] unfused=%.2f us vs fused=%.2f us "
      "(save=%.2f us)\n",
      us_ref / iters, us_fus / iters, (us_ref - us_fus) / iters);
  onecat_event_destroy(e0);
  onecat_event_destroy(e1);
  return true;
}

// ============================================================================
// Test 5: Wave-10b Single-Kernel QKV Chain (wq_a+wkv -> q_norm -> wq_b[+idx])
// ============================================================================
bool test_fp8_qkv_chain(OnecatSession sess, OnecatStream stream, bool has_idx) {
  constexpr int H = 5120;
  constexpr int QL = 1280;
  constexpr int KVL = 512;
  constexpr int QO = 4096;
  constexpr int IDXO = 1024;
  constexpr int max_m = 8;
  constexpr int bn = 32;
  constexpr int bk = 32;
  constexpr float eps = 1e-6f;
  XorShift64 rng(0x5005ull + (has_idx ? 99u : 0u));

  auto make_w = [&](int n, int k, std::vector<uint8_t>& c,
                    std::vector<float>& s) {
    c.resize(static_cast<size_t>(n) * k);
    s.resize(static_cast<size_t>(n / bn) * (k / bk));
    for (auto& v : c) v = rand_fp8_byte(rng);
    for (auto& v : s) v = rng.uniform(0.004f, 0.014f);
  };
  std::vector<uint8_t> h_qa, h_kv, h_qb, h_ix;
  std::vector<float> s_qa, s_kv, s_qb, s_ix;
  make_w(QL, H, h_qa, s_qa);
  make_w(KVL, H, h_kv, s_kv);
  make_w(QO, QL, h_qb, s_qb);
  make_w(IDXO, QL, h_ix, s_ix);
  std::vector<half> h_qn(QL);
  for (auto& v : h_qn) v = __float2half_rn(rng.uniform(0.6f, 1.4f));

  DevBuf d_x, d_qn, d_ws;
  DevBuf d_qar, d_qaq, d_qas, d_kvr, d_kvq, d_kvs;
  DevBuf d_qbr, d_qbq, d_qbs, d_ixr, d_ixq, d_ixs;
  DevBuf d_ql_r, d_kvl_r, d_qo_r, d_ixo_r, d_ql_g, d_kvl_g, d_qo_g, d_ixo_g;
  CHECK_COND(d_x.alloc(max_m * H * 2) && d_qn.alloc(QL * 2) &&
                 d_ws.alloc(4u * 1024u * 1024u) && d_qar.alloc(h_qa.size()) &&
                 d_qaq.alloc(h_qa.size()) && d_qas.alloc(s_qa.size() * 4) &&
                 d_kvr.alloc(h_kv.size()) && d_kvq.alloc(h_kv.size()) &&
                 d_kvs.alloc(s_kv.size() * 4) && d_qbr.alloc(h_qb.size()) &&
                 d_qbq.alloc(h_qb.size()) && d_qbs.alloc(s_qb.size() * 4) &&
                 d_ixr.alloc(h_ix.size()) && d_ixq.alloc(h_ix.size()) &&
                 d_ixs.alloc(s_ix.size() * 4) &&
                 d_ql_r.alloc(max_m * QL * 2) &&
                 d_kvl_r.alloc(max_m * KVL * 2) &&
                 d_qo_r.alloc(max_m * QO * 2) &&
                 d_ixo_r.alloc(max_m * IDXO * 2) &&
                 d_ql_g.alloc(max_m * QL * 2) &&
                 d_kvl_g.alloc(max_m * KVL * 2) &&
                 d_qo_g.alloc(max_m * QO * 2) &&
                 d_ixo_g.alloc(max_m * IDXO * 2),
             "alloc qkv chain");

  CHECK_CU(cudaMemcpy(d_qn.ptr, h_qn.data(), h_qn.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_qar.ptr, h_qa.data(), h_qa.size(), cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_qas.ptr, s_qa.data(), s_qa.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_kvr.ptr, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_kvs.ptr, s_kv.data(), s_kv.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_qbr.ptr, h_qb.data(), h_qb.size(), cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_qbs.ptr, s_qb.data(), s_qb.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_ixr.ptr, h_ix.data(), h_ix.size(), cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_ixs.ptr, s_ix.data(), s_ix.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(drain_default_stream());
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_qar.ptr, d_qaq.ptr, 1, QL, H, stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_kvr.ptr, d_kvq.ptr, 1, KVL, H, stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_qbr.ptr, d_qbq.ptr, 1, QO, QL, stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_ixr.ptr, d_ixq.ptr, 1, IDXO, QL, stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int m : {1, 6, 8}) {
    std::vector<half> h_x(static_cast<size_t>(m) * H);
    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_CU(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CU(drain_default_stream());

    const void* p1_w[2] = {d_qaq.ptr, d_kvq.ptr};
    const void* p1_s[2] = {d_qas.ptr, d_kvs.ptr};
    void* p1_o[2] = {d_ql_r.ptr, d_kvl_r.ptr};
    const int32_t p1_n[2] = {QL, KVL};
    OnecatDenseLinearExDesc d1{};
    d1.a_fp16 = d_x.ptr;
    d1.w_codes = p1_w;
    d1.w_scales = p1_s;
    d1.outputs = p1_o;
    d1.w_n_list = p1_n;
    d1.out_n_list = p1_n;
    d1.workspace = d_ws.ptr;
    d1.workspace_bytes = d_ws.bytes;
    d1.num_weights = 2;
    d1.num_outs = 2;
    d1.m = m;
    d1.k = H;
    d1.block_n = bn;
    d1.block_k = bk;
    d1.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    d1.layout = ONECAT_LAYOUT_FP8_QPN8;

    const void* p2_w[2] = {d_qbq.ptr, d_ixq.ptr};
    const void* p2_s[2] = {d_qbs.ptr, d_ixs.ptr};
    void* p2_o[2] = {d_qo_r.ptr, d_ixo_r.ptr};
    const int32_t p2_n[2] = {QO, IDXO};
    OnecatDenseLinearExDesc d2 = d1;
    d2.a_fp16 = d_ql_r.ptr;
    d2.w_codes = p2_w;
    d2.w_scales = p2_s;
    d2.outputs = p2_o;
    d2.w_n_list = p2_n;
    d2.out_n_list = p2_n;
    d2.num_weights = has_idx ? 2 : 1;
    d2.num_outs = has_idx ? 2 : 1;
    d2.k = QL;

    auto run_ref = [&]() -> bool {
      CHECK_OK(onecat_dense_linear_ex(sess, &d1, stream));
      CHECK_OK(onecat_dense_linear_ex_rmsnorm(sess, &d2, d_qn.ptr, eps, stream));
      return true;
    };
    auto run_fused = [&]() -> OnecatStatus {
      return onecat_dense_fp8_qpn8_qkv_chain_m8(
          sess, d_x.ptr, d_qaq.ptr, static_cast<const float*>(d_qas.ptr),
          d_kvq.ptr, static_cast<const float*>(d_kvs.ptr), d_qn.ptr, d_qbq.ptr,
          static_cast<const float*>(d_qbs.ptr), has_idx ? d_ixq.ptr : nullptr,
          has_idx ? static_cast<const float*>(d_ixs.ptr) : nullptr, d_ql_g.ptr,
          d_kvl_g.ptr, d_qo_g.ptr, has_idx ? d_ixo_g.ptr : nullptr,
          static_cast<float*>(d_ws.ptr), d_ws.bytes, m, bn, bk, eps, stream);
    };

    {
      OnecatStatus _qkv_st = run_fused();
      if (_qkv_st != ONECAT_OK) {
        const char* _qkv_err = onecat_last_error();
        // The fused qkv_chain kernel needs all 224 CTAs co-resident for its
        // grid barrier. On a device that cannot host them (e.g. 72-SM Volta at
        // 3 CTAs/SM = 216 < 224) it correctly returns ONECAT_ERR_UNSUPPORTED
        // to avoid a deadlock, and production (deepseek_v41/mla_proj.rs) falls
        // back to the reference path. SKIP -- but ONLY for the residency
        // rejection; a different UNSUPPORTED reason (e.g. "unsupported shape")
        // must still fail so real geometry bugs are not masked.
        if (_qkv_st == ONECAT_ERR_UNSUPPORTED && _qkv_err != nullptr &&
            strstr(_qkv_err, "insufficient resident CTAs") != nullptr) {
          std::printf(
              "[SKIP] test_fp8_qkv_chain(has_idx=%d): %s -- device cannot "
              "co-reside the 224-CTA grid barrier; production falls back to "
              "the reference path\n",
              (int)has_idx, _qkv_err);
          return true;
        }
        std::fprintf(stderr,
                     "[FAIL] %s:%d: onecat_dense_fp8_qpn8_qkv_chain_m8 -> "
                     "status=%d err='%s'\n",
                     __FILE__, __LINE__, static_cast<int>(_qkv_st),
                     _qkv_err != nullptr ? _qkv_err : "");
        ++g_failures;
        return false;
      }
    }
    CHECK_OK(onecat_stream_sync(stream));
    OnecatGraphCache gc = nullptr;
    CHECK_OK(onecat_graph_cache_create(sess, &gc));
    CHECK_OK(onecat_graph_begin_capture(gc, stream));
    CHECK_OK(run_fused());
    CHECK_OK(onecat_graph_end_capture(gc, 1u, stream));
    for (int rep = 0; rep < 9; ++rep) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, h_x.data(), h_x.size() * 2, stream));
    CHECK_OK(onecat_stream_sync(stream));
    if (!run_ref()) return false;
    CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<half> qlr(m * QL), qlg(m * QL), kvr(m * KVL), kvg(m * KVL),
        qor(m * QO), qog(m * QO);
    CHECK_CU(cudaMemcpy(qlr.data(), d_ql_r.ptr, qlr.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(qlg.data(), d_ql_g.ptr, qlg.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(kvr.data(), d_kvl_r.ptr, kvr.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(kvg.data(), d_kvl_g.ptr, kvg.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(qor.data(), d_qo_r.ptr, qor.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(qog.data(), d_qo_g.ptr, qog.size() * 2, cudaMemcpyDeviceToHost));
    const float ql_e = max_abs_diff_fp16(qlr, qlg);
    const float kv_e = max_abs_diff_fp16(kvr, kvg);
    const float qo_e = max_abs_diff_fp16(qor, qog);
    float ix_e = 0.0f;
    if (has_idx) {
      std::vector<half> ixr(m * IDXO), ixg(m * IDXO);
      CHECK_CU(cudaMemcpy(ixr.data(), d_ixo_r.ptr, ixr.size() * 2, cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(ixg.data(), d_ixo_g.ptr, ixg.size() * 2, cudaMemcpyDeviceToHost));
      ix_e = max_abs_diff_fp16(ixr, ixg);
    }
    std::printf(
        "[T5 qkv_chain idx=%d M=%d] ql_err=%.6f kv_err=%.6f qo_err=%.6f "
        "idx_err=%.6f\n",
        has_idx ? 1 : 0, m, ql_e, kv_e, qo_e, ix_e);
    CHECK_COND(ql_e < 2e-3f && kv_e < 2e-3f && qo_e < 3e-3f && ix_e < 3e-3f,
               "qkv_chain precision check");
    onecat_graph_cache_destroy(gc);
  }
  return true;
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU available for test_wave10_megafused\n");
    return 0;
  }
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  std::printf("=== test_wave10_megafused on %s (SM%d%d, %d SMs) ===\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  bool ok = true;
  ok &= test_shared_gu_router_case(sess, stream, 384, 6, 288, 32, 32,
                                   {1, 5, 6, 8}, true);
  ok &= test_shared_gu_router_case(sess, stream, 128, 3, 288, 32, 32,
                                   {1, 5, 6}, true);
  ok &= test_moe_fused_shared_w13_ks4(sess, stream);
  ok &= test_fp8_chain2_case(sess, stream, 4096, 512, 5120, 32, 32, true);
  ok &= test_fp8_chain2_case(sess, stream, 4096, 1024, 5120, 32, 32, false);
  ok &= test_dspark_ctx_3l(sess, stream);
  ok &= test_fp8_qkv_chain(sess, stream, false);
  ok &= test_fp8_qkv_chain(sess, stream, true);

  onecat_session_destroy(sess);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "=== test_wave10_megafused FAILED (%d failures) ===\n",
                 g_failures);
    return 1;
  }
  std::printf("=== test_wave10_megafused ALL PASSED ===\n");
  return 0;
}
