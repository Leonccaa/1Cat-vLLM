// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Real-Silicon SM70 Test Suite for:
//   1. TP8 Dual-Island Bridge8 Collectives (W=8) + Native I=288 MXFP4 MoE + H=8 MLA
//   2. Bit-Exact blk_max-Pruned Top-512 at 512K & 1M Context (262K local + overflow)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_set>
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

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

inline half f32_to_h(float x) { return __float2half_rn(x); }
inline double h_to_f64(half h) { return static_cast<double>(__half2float(h)); }

// The test fills and clears device buffers with cudaMemcpy / cudaMemset on the legacy
// default stream; a memset or a pageable upload can return before the device has executed it.
// The session compute stream is non-blocking and does not wait for the default stream, so a
// kernel launched on it can run before such a write lands: it reads stale input or has its
// output overwritten. Called before every library call that follows default-stream writes.
cudaError_t drain_default_stream() { return cudaDeviceSynchronize(); }

// Fast deterministic PRNG for filling large (~1.8 GB) 384-expert MXFP4 buffers.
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
};

struct ErrorMetrics {
  double max_abs = 0.0;
  double rms_err = 0.0;
  double cosine = 1.0;
  int nan_count = 0;
};

ErrorMetrics compare_f64(const std::vector<double>& ref,
                         const std::vector<double>& got) {
  ErrorMetrics em{};
  double dot = 0.0, nr = 0.0, ng = 0.0, sq_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++em.nan_count;
      continue;
    }
    const double d = std::abs(ref[i] - got[i]);
    if (d > em.max_abs) em.max_abs = d;
    sq_err += d * d;
    dot += ref[i] * got[i];
    nr += ref[i] * ref[i];
    ng += got[i] * got[i];
  }
  em.rms_err = std::sqrt(sq_err / std::max<size_t>(ref.size(), 1u));
  if (em.max_abs == 0.0 && em.nan_count == 0) {
    em.cosine = 1.0;
  } else {
    const double denom = std::sqrt(nr) * std::sqrt(ng);
    em.cosine = (denom > 1e-18) ? (dot / denom)
                                : ((nr == 0.0 && ng == 0.0) ? 1.0 : 0.0);
  }
  return em;
}

bool check_metrics(const char* name, const ErrorMetrics& em, double max_abs_tol,
                   double min_cos) {
  const bool ok = (em.nan_count == 0) && (em.max_abs <= max_abs_tol) &&
                  (em.cosine >= min_cos);
  std::printf("[%s] %-46s max_abs=%.6f rms=%.6f cos=%.7f nans=%d\n",
              ok ? "PASS" : "FAIL", name, em.max_abs, em.rms_err, em.cosine,
              em.nan_count);
  if (!ok) {
    ++g_failures;
  }
  return ok;
}

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;

  DevBuf() = default;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s), bytes(nbytes) {
    if (nbytes > 0) {
      OnecatStatus st = onecat_vram_alloc(sess, nbytes, &ptr);
      if (st != ONECAT_OK) {
        std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                     onecat_last_error());
        std::exit(2);
      }
    }
  }
  ~DevBuf() {
    if (ptr != nullptr && sess != nullptr) {
      onecat_vram_free(sess, ptr);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
OnecatStatus copy_h2d(void* dst, const std::vector<T>& src, OnecatStream s) {
  if (src.empty()) return ONECAT_OK;
  return onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), s);
}

template <typename T>
OnecatStatus copy_d2h(std::vector<T>& dst, const void* src, OnecatStream s) {
  if (dst.empty()) return ONECAT_OK;
  OnecatStatus st =
      onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
  if (st != ONECAT_OK) return st;
  return onecat_stream_sync(s);
}

// ============================================================================
// Test 6: TP8/PP2 Dual-Island Bridge (W=8), Native I=288 MoE/FP8 & H=8 MLA
// ============================================================================
bool test_tp8_dual_island_and_i288_suite(int32_t dev_count) {
  std::printf(
      "\n=== Test 6: TP8 Dual-Island Bridge + I=288 MoE/FP8 + LocalH=8 MLA ===\n");
  // 6a. Single-GPU I=288 MXFP4_QPN MoE + K=288 FP8_QPN8 + H=8 DSpark5 HMMA.
  {
    OnecatSession sess = nullptr;
    CHECK_OK(onecat_session_create(0, &sess));
    OnecatStream stream = onecat_session_compute_stream(sess);
    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev0));
    CHECK_OK(onecat_event_create(sess, true, &ev1));

    // 6a-1: Native I=288 MXFP4_QPN MoE (E=384, K=6, H=5120, I=288).
    constexpr int E = 384, K = 6, H = 5120, I = 288;
    const size_t w13c_bytes = static_cast<size_t>(E) * (2 * I) * (H / 2);
    const size_t w13s_bytes = static_cast<size_t>(E) * (2 * I) * (H / 32);
    const size_t w2c_bytes = static_cast<size_t>(E) * H * (I / 2);
    const size_t w2s_bytes = static_cast<size_t>(E) * H * (I / 32);
    std::vector<uint8_t> w13_c(w13c_bytes), w13_s(w13s_bytes),
        w2_c(w2c_bytes), w2_s(w2s_bytes);
    XorShift64 xr(8841288ull);
    for (size_t i = 0; i < w13_c.size(); ++i)
      w13_c[i] = static_cast<uint8_t>(xr.next() & 0xFFu);
    for (size_t i = 0; i < w13_s.size(); ++i)
      w13_s[i] = static_cast<uint8_t>(119u + (xr.next() & 3u));
    for (size_t i = 0; i < w2_c.size(); ++i)
      w2_c[i] = static_cast<uint8_t>(xr.next() & 0xFFu);
    for (size_t i = 0; i < w2_s.size(); ++i)
      w2_s[i] = static_cast<uint8_t>(119u + (xr.next() & 3u));

    DevBuf d_w13c(sess, w13c_bytes), d_w13s(sess, w13s_bytes);
    DevBuf d_w2c(sess, w2c_bytes), d_w2s(sess, w2s_bytes);
    DevBuf d_w13q(sess, w13c_bytes), d_w13qs(sess, w13s_bytes);
    DevBuf d_w2q(sess, w2c_bytes), d_w2qs(sess, w2s_bytes);
    DevBuf d_w13gs(sess, static_cast<size_t>(E) * sizeof(float));
    DevBuf d_w2gs(sess, static_cast<size_t>(E) * sizeof(float));
    DevBuf d_ws(sess, 64u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_w13c.ptr, w13_c, stream));
    CHECK_OK(copy_h2d(d_w13s.ptr, w13_s, stream));
    CHECK_OK(copy_h2d(d_w2c.ptr, w2_c, stream));
    CHECK_OK(copy_h2d(d_w2s.ptr, w2_s, stream));
    CHECK_OK(copy_h2d(d_w13q.ptr, w13_c, stream));
    CHECK_OK(copy_h2d(d_w13qs.ptr, w13_s, stream));
    CHECK_OK(copy_h2d(d_w2q.ptr, w2_c, stream));
    CHECK_OK(copy_h2d(d_w2qs.ptr, w2_s, stream));
    {
      OnecatMoeMxfp4PrepackDesc pd13{};
      pd13.codes_inout = d_w13q.ptr;
      pd13.scales_inout = d_w13qs.ptr;
      pd13.gscales_out = static_cast<float*>(d_w13gs.ptr);
      pd13.workspace = d_ws.ptr;
      pd13.workspace_bytes = d_ws.bytes;
      pd13.num_experts = E;
      pd13.n_rows = 2 * I;
      pd13.k_cols = H;
      CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd13, stream));
      OnecatMoeMxfp4PrepackDesc pd2{};
      pd2.codes_inout = d_w2q.ptr;
      pd2.scales_inout = d_w2qs.ptr;
      pd2.gscales_out = static_cast<float*>(d_w2gs.ptr);
      pd2.workspace = d_ws.ptr;
      pd2.workspace_bytes = d_ws.bytes;
      pd2.num_experts = E;
      pd2.n_rows = H;
      pd2.k_cols = I;
      CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd2, stream));
    }

    std::mt19937 rng(8801);
    std::uniform_real_distribution<float> ad(-0.5f, 0.5f);
    for (int m : {1, 6, 12, 24, 48, 64}) {
      std::vector<half> h_x(static_cast<size_t>(m) * H);
      for (auto& v : h_x) v = f32_to_h(ad(rng));
      std::vector<int32_t> h_ids(static_cast<size_t>(m) * K);
      std::vector<float> h_wts(static_cast<size_t>(m) * K);
      for (int t = 0; t < m; ++t) {
        for (int k = 0; k < K; ++k) {
          h_ids[static_cast<size_t>(t) * K + k] = (t * 7 + k * 53) % E;
          h_wts[static_cast<size_t>(t) * K + k] = 0.2f + 0.05f * k;
        }
      }
      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_ids(sess, h_ids.size() * sizeof(int32_t));
      DevBuf d_wts(sess, h_wts.size() * sizeof(float));
      DevBuf d_ref(sess, static_cast<size_t>(m) * H * sizeof(half));
      DevBuf d_qpn(sess, static_cast<size_t>(m) * H * sizeof(float));
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_ids.ptr, h_ids, stream));
      CHECK_OK(copy_h2d(d_wts.ptr, h_wts, stream));

      OnecatMoeFusedDesc md{};
      md.hidden_states = d_x.ptr;
      md.w13_codes = d_w13c.ptr;
      md.w13_scales = d_w13s.ptr;
      md.w2_codes = d_w2c.ptr;
      md.w2_scales = d_w2s.ptr;
      md.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
      md.expert_weights = static_cast<const float*>(d_wts.ptr);
      md.output = d_ref.ptr;
      md.workspace = d_ws.ptr;
      md.workspace_bytes = d_ws.bytes;
      md.num_tokens = m;
      md.num_experts = E;
      md.top_k = K;
      md.hidden_size = H;
      md.intermediate_size = I;
      md.swiglu_limit = 7.0f;
      md.layout = ONECAT_LAYOUT_MXFP4_V41;
      md.block_n = 1;
      md.block_k = 32;
      CHECK_OK(onecat_moe_fused_forward(sess, &md, stream));

      OnecatMoeMxfp4ForwardDesc qd{};
      qd.hidden_states = d_x.ptr;
      qd.w13_qcodes = d_w13q.ptr;
      qd.w13_qscales = d_w13qs.ptr;
      qd.w13_gscales = static_cast<const float*>(d_w13gs.ptr);
      qd.w2_qcodes = d_w2q.ptr;
      qd.w2_qscales = d_w2qs.ptr;
      qd.w2_gscales = static_cast<const float*>(d_w2gs.ptr);
      qd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
      qd.expert_weights = static_cast<const float*>(d_wts.ptr);
      qd.output_fp32 = static_cast<float*>(d_qpn.ptr);
      qd.workspace = d_ws.ptr;
      qd.workspace_bytes = d_ws.bytes;
      qd.num_tokens = m;
      qd.num_experts = E;
      qd.top_k = K;
      qd.hidden_size = H;
      qd.intermediate_size = I;
      qd.swiglu_limit = 7.0f;
      CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &qd, stream));

      std::vector<half> href(static_cast<size_t>(m) * H);
      std::vector<float> hqpn(static_cast<size_t>(m) * H);
      CHECK_OK(copy_d2h(href, d_ref.ptr, stream));
      CHECK_OK(copy_d2h(hqpn, d_qpn.ptr, stream));
      std::vector<double> r64(href.size()), g64(hqpn.size());
      for (size_t i = 0; i < href.size(); ++i) {
        r64[i] = h_to_f64(href[i]);
        g64[i] = static_cast<double>(hqpn[i]);
      }
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "tp8_moe MXFP4_QPN I=288 M=%d", m);
      CHECK_COND(check_metrics(lbl, compare_f64(r64, g64), 5e-2, 0.9999),
                 "I=288 MXFP4_QPN parity");

      for (int it = 0; it < 5; ++it)
        CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &qd, stream));
      const int kIt = (m <= 6) ? 50 : 20;
      CHECK_OK(onecat_event_record(ev0, stream));
      for (int it = 0; it < kIt; ++it)
        CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &qd, stream));
      CHECK_OK(onecat_event_record(ev1, stream));
      CHECK_OK(onecat_event_sync(ev1));
      float tot_us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &tot_us));
      std::printf("[PERF] tp8_mxfp4_qpn M=%2d (E=384,K=6,H=5120,I=288): %6.1f us\n",
                  m, tot_us / kIt);

      if (m == 6 || m == 12 || m == 24) {
        // Verify router_gemv_topk_plan + moe_mxfp4_qpn_forward_sg4_planned parity!
        std::vector<half> h_rw(static_cast<size_t>(E) * H);
        std::vector<float> h_rb(E);
        for (size_t i = 0; i < h_rw.size(); ++i)
          h_rw[i] = f32_to_h(0.05f * std::sin(static_cast<float>(i % 997) * 0.03f));
        for (int e = 0; e < E; ++e) h_rb[e] = 0.01f * ((e % 17) - 8);
        DevBuf d_rw(sess, h_rw.size() * 2), d_rb(sess, E * 4), d_rws(sess, m * 5 * E * 4);
        DevBuf d_ids_p(sess, m * K * 4), d_wts_p(sess, m * K * 4);
        DevBuf d_perm(sess, 1024), d_gids(sess, 1024), d_goff(sess, 2048);
        DevBuf d_w2p(sess, 4 * m * H * 4);
        CHECK_OK(copy_h2d(d_rw.ptr, h_rw, stream));
        CHECK_OK(copy_h2d(d_rb.ptr, h_rb, stream));
        OnecatMoeRouterSqrtSpDesc rd{};
        rd.x_fp16 = d_x.ptr; rd.w_fp16 = d_rw.ptr;
        rd.bias_fp32 = static_cast<const float*>(d_rb.ptr);
        rd.ws_scores_fp32 = static_cast<float*>(d_rws.ptr);
        rd.out_ids = static_cast<int32_t*>(d_ids.ptr);
        rd.out_weights = static_cast<float*>(d_wts.ptr);
        rd.num_tokens = m; rd.num_experts = E; rd.hidden_size = H; rd.top_k = K;
        rd.routed_scaling_factor = 1.0f; rd.norm_topk_prob = true;
        CHECK_OK(onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(&rd, stream));
        CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &qd, stream));
        rd.out_ids = static_cast<int32_t*>(d_ids_p.ptr);
        rd.out_weights = static_cast<float*>(d_wts_p.ptr);
        CHECK_OK(onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
            &rd, static_cast<int32_t*>(d_perm.ptr),
            static_cast<int32_t*>(d_gids.ptr), static_cast<int32_t*>(d_goff.ptr), stream));
        OnecatMoeMxfp4ForwardDesc qp = qd;
        qp.expert_ids = static_cast<const int32_t*>(d_ids_p.ptr);
        qp.expert_weights = static_cast<const float*>(d_wts_p.ptr);
        CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
            sess, &qp, static_cast<const int32_t*>(d_perm.ptr),
            static_cast<const int32_t*>(d_gids.ptr),
            static_cast<const int32_t*>(d_goff.ptr),
            static_cast<float*>(d_w2p.ptr), stream));
        std::vector<int32_t> hi0(m * K), hi1(m * K);
        std::vector<float> hw0(m * K), hw1(m * K), hq0(m * H), hwp(4 * m * H);
        CHECK_OK(copy_d2h(hi0, d_ids.ptr, stream));
        CHECK_OK(copy_d2h(hi1, d_ids_p.ptr, stream));
        CHECK_OK(copy_d2h(hw0, d_wts.ptr, stream));
        CHECK_OK(copy_d2h(hw1, d_wts_p.ptr, stream));
        CHECK_OK(copy_d2h(hq0, d_qpn.ptr, stream));
        CHECK_OK(copy_d2h(hwp, d_w2p.ptr, stream));
        double max_w = 0.0, max_o = 0.0;
        for (size_t i = 0; i < hi0.size(); ++i) {
          CHECK_COND(hi0[i] == hi1[i], "router_plan exact id match");
          max_w = std::max(max_w, std::abs(static_cast<double>(hw0[i]) - hw1[i]));
        }
        for (int i = 0; i < m * H; ++i) {
          const double s = ((static_cast<double>(hwp[i]) + hwp[m * H + i]) +
                            hwp[2 * m * H + i]) + hwp[3 * m * H + i];
          max_o = std::max(max_o, std::abs(s - hq0[i]));
        }
        CHECK_COND(max_w <= 1e-6 && max_o <= 1e-4, "moe_sg4_planned exact parity");
        for (int it = 0; it < 5; ++it) {
          onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
              &rd, static_cast<int32_t*>(d_perm.ptr),
              static_cast<int32_t*>(d_gids.ptr), static_cast<int32_t*>(d_goff.ptr), stream);
          onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
              sess, &qp, static_cast<const int32_t*>(d_perm.ptr),
              static_cast<const int32_t*>(d_gids.ptr),
              static_cast<const int32_t*>(d_goff.ptr),
              static_cast<float*>(d_w2p.ptr), stream);
        }
        CHECK_OK(onecat_event_record(ev0, stream));
        for (int it = 0; it < 50; ++it)
          onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
              &rd, static_cast<int32_t*>(d_perm.ptr),
              static_cast<int32_t*>(d_gids.ptr), static_cast<int32_t*>(d_goff.ptr), stream);
        CHECK_OK(onecat_event_record(ev1, stream));
        CHECK_OK(onecat_event_sync(ev1));
        float rtr_us = 0.0f, sg4_us = 0.0f;
        CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &rtr_us));
        CHECK_OK(onecat_event_record(ev0, stream));
        for (int it = 0; it < 50; ++it)
          onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
              sess, &qp, static_cast<const int32_t*>(d_perm.ptr),
              static_cast<const int32_t*>(d_gids.ptr),
              static_cast<const int32_t*>(d_goff.ptr),
              static_cast<float*>(d_w2p.ptr), stream);
        CHECK_OK(onecat_event_record(ev1, stream));
        CHECK_OK(onecat_event_sync(ev1));
        CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &sg4_us));
        std::printf("[PASS] router_plan + moe_sg4_planned M=%2d: max_w=%.2e max_o=%.2e | router=%5.1f us moe_sg4=%5.1f us\n",
                    m, max_w, max_o, rtr_us / 50.0f, sg4_us / 50.0f);
        // Verify direct-output route_zb + shared fold mode (w2_part_out == nullptr).
        DevBuf d_dir(sess, m * H * 4), d_shf(sess, m * H * 2);
        std::vector<half> h_shf(m * H);
        for (int i = 0; i < m * H; ++i)
          h_shf[i] = f32_to_h(0.05f * std::cos(0.017f * i + m));
        CHECK_OK(copy_h2d(d_shf.ptr, h_shf, stream));
        OnecatMoeMxfp4ForwardDesc qdir = qp;
        qdir.output_fp32 = static_cast<float*>(d_dir.ptr);
        qdir.shared_out_fp16 = d_shf.ptr;
        CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
            sess, &qdir, static_cast<const int32_t*>(d_perm.ptr),
            static_cast<const int32_t*>(d_gids.ptr),
            static_cast<const int32_t*>(d_goff.ptr), nullptr, stream));
        std::vector<float> hdir(m * H);
        CHECK_OK(copy_d2h(hdir, d_dir.ptr, stream));
        double max_dir = 0.0;
        for (int i = 0; i < m * H; ++i) {
          const double ref = static_cast<double>(hq0[i]) + h_to_f64(h_shf[i]);
          max_dir = std::max(max_dir, std::abs(static_cast<double>(hdir[i]) - ref));
        }
        CHECK_COND(max_dir <= 1e-4, "moe_route_zb_planned direct+shared parity");
        for (int it = 0; it < 5; ++it)
          onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
              sess, &qdir, static_cast<const int32_t*>(d_perm.ptr),
              static_cast<const int32_t*>(d_gids.ptr),
              static_cast<const int32_t*>(d_goff.ptr), nullptr, stream);
        CHECK_OK(onecat_event_record(ev0, stream));
        for (int it = 0; it < 50; ++it)
          onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
              sess, &qdir, static_cast<const int32_t*>(d_perm.ptr),
              static_cast<const int32_t*>(d_gids.ptr),
              static_cast<const int32_t*>(d_goff.ptr), nullptr, stream);
        CHECK_OK(onecat_event_record(ev1, stream));
        CHECK_OK(onecat_event_sync(ev1));
        float dir_us = 0.0f;
        CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &dir_us));
        std::printf("[PASS] moe_route_zb_planned direct+shared M=%2d: max_err=%.2e | moe_dir=%5.1f us\n",
                    m, max_dir, dir_us / 50.0f);
      }
    }

    // 6a-2: K=288 FP8_QPN8 Dense Linear (shared_experts.down_proj 5120x288).
    {
      constexpr int N = 5120, K288 = 288;
      std::vector<uint8_t> h_w(static_cast<size_t>(N) * K288);
      for (size_t i = 0; i < h_w.size(); ++i)
        h_w[i] = static_cast<uint8_t>((i * 29 + 7) & 0x7Eu);
      std::vector<float> h_s(static_cast<size_t>(N / 32) * (K288 / 32), 0.015625f);
      DevBuf d_wraw(sess, h_w.size()), d_wqpn(sess, h_w.size());
      DevBuf d_sc(sess, h_s.size() * sizeof(float));
      CHECK_OK(copy_h2d(d_wraw.ptr, h_w, stream));
      CHECK_OK(copy_h2d(d_sc.ptr, h_s, stream));
      CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_wraw.ptr, d_wqpn.ptr, 1, N, K288,
                                           stream));
      for (int m : {1, 6, 36, 48, 64}) {
        std::vector<half> h_a(static_cast<size_t>(m) * K288);
        for (size_t i = 0; i < h_a.size(); ++i)
          h_a[i] = f32_to_h(((int)((i * 13 + m) % 23) - 11) * 0.05f);
        DevBuf d_a(sess, h_a.size() * sizeof(half));
        DevBuf d_or(sess, static_cast<size_t>(m) * N * sizeof(half));
        DevBuf d_oq(sess, static_cast<size_t>(m) * N * sizeof(half));
        CHECK_OK(copy_h2d(d_a.ptr, h_a, stream));

        OnecatGemmFp8Desc fd{};
        fd.input = d_a.ptr;
        fd.weight_codes = d_wraw.ptr;
        fd.weight_scales = d_sc.ptr;
        fd.output = d_or.ptr;
        fd.workspace = d_ws.ptr;
        fd.workspace_bytes = d_ws.bytes;
        fd.m = m;
        fd.n = N;
        fd.k = K288;
        fd.block_n = 32;
        fd.block_k = 32;
        fd.layout = ONECAT_LAYOUT_FP8_BLOCK32;
        CHECK_OK(onecat_gemm_fp8(sess, &fd, stream));

        fd.weight_codes = d_wqpn.ptr;
        fd.output = d_oq.ptr;
        fd.layout = ONECAT_LAYOUT_FP8_QPN8;
        CHECK_OK(onecat_gemm_fp8(sess, &fd, stream));

        std::vector<half> hr(static_cast<size_t>(m) * N),
            hq(static_cast<size_t>(m) * N);
        CHECK_OK(copy_d2h(hr, d_or.ptr, stream));
        CHECK_OK(copy_d2h(hq, d_oq.ptr, stream));
        std::vector<double> r64(hr.size()), g64(hq.size());
        for (size_t i = 0; i < hr.size(); ++i) {
          r64[i] = h_to_f64(hr[i]);
          g64[i] = h_to_f64(hq[i]);
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "tp8_fp8_qpn8 N=5120 K=288 M=%d", m);
        CHECK_COND(check_metrics(lbl, compare_f64(r64, g64), 2e-2, 0.9999),
                   "K=288 FP8_QPN8 parity");
      }
    }

    // 6a-3: DSpark5 H=8 HMMA884 Draft Attention vs CPU FP64 reference.
    {
      constexpr int B = 1, BS = 6, H8 = 8, D = 512, RL = 256;
      std::vector<half> h_q(BS * H8 * D), h_ring(RL * D), h_qkv(BS * D);
      std::vector<float> h_sink(H8, 0.1f), h_cs(512 * 64, 0.0f);
      for (int p = 0; p < 512; ++p)
        for (int i = 0; i < 32; ++i) {
          h_cs[p * 64 + i] = std::cos(0.01f * (p + i));
          h_cs[p * 64 + 32 + i] = std::sin(0.01f * (p + i));
        }
      for (size_t i = 0; i < h_q.size(); ++i)
        h_q[i] = f32_to_h(((int)((i * 11) % 19) - 9) * 0.04f);
      for (size_t i = 0; i < h_ring.size(); ++i)
        h_ring[i] = f32_to_h(((int)((i * 7) % 17) - 8) * 0.04f);
      for (size_t i = 0; i < h_qkv.size(); ++i)
        h_qkv[i] = f32_to_h(((int)((i * 13) % 15) - 7) * 0.04f);
      std::vector<int32_t> h_slots{0}, h_anc{200};
      DevBuf d_q(sess, h_q.size() * 2), d_ring(sess, h_ring.size() * 2),
          d_qkv(sess, h_qkv.size() * 2), d_sl(sess, 4), d_an(sess, 4),
          d_sk(sess, H8 * 4), d_cs(sess, h_cs.size() * 4),
          d_out(sess, h_q.size() * 2);
      CHECK_OK(copy_h2d(d_q.ptr, h_q, stream));
      CHECK_OK(copy_h2d(d_ring.ptr, h_ring, stream));
      CHECK_OK(copy_h2d(d_qkv.ptr, h_qkv, stream));
      CHECK_OK(copy_h2d(d_sl.ptr, h_slots, stream));
      CHECK_OK(copy_h2d(d_an.ptr, h_anc, stream));
      CHECK_OK(copy_h2d(d_sk.ptr, h_sink, stream));
      CHECK_OK(copy_h2d(d_cs.ptr, h_cs, stream));

      OnecatSpecDraftAttnDesc dd{};
      dd.q_fp16 = d_q.ptr;
      dd.ring_fp16 = d_ring.ptr;
      dd.query_kv_fp16 = d_qkv.ptr;
      dd.state_slots = static_cast<const int32_t*>(d_sl.ptr);
      dd.anchor_positions = static_cast<const int32_t*>(d_an.ptr);
      dd.attn_sink_fp32 = static_cast<const float*>(d_sk.ptr);
      dd.cos_sin_cache = static_cast<const float*>(d_cs.ptr);
      dd.out_fp16 = d_out.ptr;
      dd.num_seqs = B;
      dd.block_size = BS;
      dd.ring_len = RL;
      dd.num_q_heads = H8;
      dd.head_dim = D;
      dd.max_position = 512;
      dd.softmax_scale = 1.0f / std::sqrt(512.0f);
      CHECK_OK(onecat_spec_draft_attn_invrope_fp16(sess, &dd, stream));
      std::vector<half> h_got(h_q.size());
      CHECK_OK(copy_d2h(h_got, d_out.ptr, stream));
      // CPU FP64 check on tok 0, all 8 heads.
      std::vector<double> ref(H8 * D, 0.0), got(H8 * D, 0.0);
      for (int h = 0; h < H8; ++h) {
        double mval = h_sink[h], lval = 1.0;
        std::vector<double> acc(D, 0.0);
        for (int key = 0; key < 128 + BS; ++key) {
          const half* kp = (key < 128) ? &h_ring[((200 - 128 + key) % RL) * D]
                                       : &h_qkv[(key - 128) * D];
          double dot = 0.0;
          for (int d = 0; d < D; ++d)
            dot += h_to_f64(h_q[h * D + d]) * h_to_f64(kp[d]);
          const double sc = dot * dd.softmax_scale;
          const double mn = std::max(mval, sc);
          const double a = std::exp(mval - mn), w = std::exp(sc - mn);
          lval = lval * a + w;
          mval = mn;
          for (int d = 0; d < D; ++d) acc[d] = acc[d] * a + w * h_to_f64(kp[d]);
        }
        for (int d = 0; d < D; ++d) acc[d] /= lval;
        for (int i = 0; i < 32; ++i) {
          const double a = h_to_f64(f32_to_h(static_cast<float>(acc[448 + 2 * i])));
          const double b = h_to_f64(f32_to_h(static_cast<float>(acc[448 + 2 * i + 1])));
          const double c = h_cs[200 * 64 + i], s = -h_cs[200 * 64 + 32 + i];
          acc[448 + 2 * i] = a * c - b * s;
          acc[448 + 2 * i + 1] = a * s + b * c;
        }
        for (int d = 0; d < D; ++d) {
          ref[h * D + d] = acc[d];
          got[h * D + d] = h_to_f64(h_got[h * D + d]);
        }
      }
      CHECK_COND(
          check_metrics("tp8_dspark_draft_attn H=8 HMMA",
                        compare_f64(ref, got), 5e-3, 0.9999),
          "DSpark5 H=8 HMMA parity");
    }

    // 6a-4: Fused RMSNorm + FP8-QPN8 Multi-Out (K=1280, N=[4096, 1024], M=6).
    {
      constexpr int M = 6, K = 1280, N0 = 4096, N1 = 1024, BN = 32, BK = 32;
      std::vector<half> hx(M * K), hnw(K);
      std::vector<uint8_t> hc0(N0 * K), hc1(N1 * K);
      std::vector<float> hs0((N0 / BN) * (K / BK), 0.02f), hs1((N1 / BN) * (K / BK), 0.02f);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_h(0.2f * std::sin(0.03f * i));
      for (int i = 0; i < K; ++i) hnw[i] = f32_to_h(0.95f + 0.01f * (i % 9));
      for (size_t i = 0; i < hc0.size(); ++i) hc0[i] = static_cast<uint8_t>((i * 17) & 0x77);
      for (size_t i = 0; i < hc1.size(); ++i) hc1[i] = static_cast<uint8_t>((i * 23) & 0x77);
      DevBuf dx(sess, M * K * 2), dxn(sess, M * K * 2), dnw(sess, K * 2);
      DevBuf dc0(sess, hc0.size()), ds0(sess, hs0.size() * 4);
      DevBuf dc1(sess, hc1.size()), ds1(sess, hs1.size() * 4);
      DevBuf do0_r(sess, M * N0 * 2), do1_r(sess, M * N1 * 2);
      DevBuf do0_f(sess, M * N0 * 2), do1_f(sess, M * N1 * 2);
      DevBuf dws(sess, 8u * 1024u * 1024u);
      CHECK_OK(copy_h2d(dx.ptr, hx, stream));
      CHECK_OK(copy_h2d(dnw.ptr, hnw, stream));
      CHECK_OK(copy_h2d(dc0.ptr, hc0, stream));
      CHECK_OK(copy_h2d(ds0.ptr, hs0, stream));
      CHECK_OK(copy_h2d(dc1.ptr, hc1, stream));
      CHECK_OK(copy_h2d(ds1.ptr, hs1, stream));
      OnecatRmsNormDesc rn{};
      rn.input = dx.ptr; rn.weight = dnw.ptr; rn.output = dxn.ptr;
      rn.num_tokens = M; rn.hidden_size = K; rn.eps = 1e-6f;
      const void* wc[2] = {dc0.ptr, dc1.ptr};
      const void* ws[2] = {ds0.ptr, ds1.ptr};
      int32_t wn[2] = {N0, N1};
      void* outs_r[2] = {do0_r.ptr, do1_r.ptr};
      void* outs_f[2] = {do0_f.ptr, do1_f.ptr};
      OnecatDenseLinearExDesc dl_r{};
      dl_r.a_fp16 = dxn.ptr; dl_r.w_codes = wc; dl_r.w_scales = ws;
      dl_r.outputs = outs_r; dl_r.w_n_list = wn; dl_r.out_n_list = wn;
      dl_r.workspace = dws.ptr; dl_r.workspace_bytes = dws.bytes;
      dl_r.num_weights = 2; dl_r.num_outs = 2; dl_r.m = M; dl_r.k = K;
      dl_r.block_n = BN; dl_r.block_k = BK;
      dl_r.weight_dtype = ONECAT_DTYPE_FP8_E4M3; dl_r.layout = ONECAT_LAYOUT_FP8_QPN8;
      OnecatDenseLinearExDesc dl_f = dl_r;
      dl_f.a_fp16 = dx.ptr; dl_f.outputs = outs_f;
      CHECK_OK(onecat_rms_norm_fp16(&rn, stream));
      CHECK_OK(onecat_dense_linear_ex(sess, &dl_r, stream));
      CHECK_OK(onecat_dense_linear_ex_rmsnorm(sess, &dl_f, dnw.ptr, 1e-6f, stream));
      std::vector<half> hr0(M * N0), hf0(M * N0), hr1(M * N1), hf1(M * N1);
      CHECK_OK(copy_d2h(hr0, do0_r.ptr, stream));
      CHECK_OK(copy_d2h(hf0, do0_f.ptr, stream));
      CHECK_OK(copy_d2h(hr1, do1_r.ptr, stream));
      CHECK_OK(copy_d2h(hf1, do1_f.ptr, stream));
      double md = 0.0;
      for (size_t i = 0; i < hr0.size(); ++i) md = std::max(md, std::abs(h_to_f64(hr0[i]) - h_to_f64(hf0[i])));
      for (size_t i = 0; i < hr1.size(); ++i) md = std::max(md, std::abs(h_to_f64(hr1[i]) - h_to_f64(hf1[i])));
      for (int it = 0; it < 20; ++it) onecat_dense_linear_ex_rmsnorm(sess, &dl_f, dnw.ptr, 1e-6f, stream);
      onecat_event_record(ev0, stream);
      for (int it = 0; it < 200; ++it) onecat_dense_linear_ex_rmsnorm(sess, &dl_f, dnw.ptr, 1e-6f, stream);
      onecat_event_record(ev1, stream);
      onecat_stream_sync(stream);
      float tus = 0.0f;
      onecat_event_elapsed_us(ev0, ev1, &tus);
      std::printf("[PERF] dense_linear_ex_rmsnorm K=1280 N=[4096,1024] M=6: %5.1f us | max_diff=%.2e\n",
                  tus / 200.0f, md);
      CHECK_COND(md <= 1e-3, "dense_linear_ex_rmsnorm parity");
    }

    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
    onecat_session_destroy(sess);
  }

  // 6b. 4-GPU Intra-Island LocalH=8 Direct-P2P MLA (M=6 SplitK + M=16 Non-SplitK).
  if (dev_count >= 4) {
    constexpr int W4 = 4, H8 = 8, D = 512, TOPK = 256;
    OnecatSession sess4[W4] = {};
    OnecatComm comm4[W4] = {};
    OnecatStream st4[W4] = {};
    for (int r = 0; r < W4; ++r) {
      CHECK_OK(onecat_session_create(r, &sess4[r]));
      st4[r] = onecat_session_compute_stream(sess4[r]);
    }
    CHECK_OK(onecat_comm_create_local_p2p(sess4, W4, comm4));
    for (int M : {6, 12, 24}) {
      const size_t q_bytes = static_cast<size_t>(M) * H8 * D * sizeof(__half);
      const size_t lse_bytes = static_cast<size_t>(M) * H8 * sizeof(float);
      const size_t slot = (q_bytes + lse_bytes + 255u) & ~size_t(255u);
      __half *dq[W4], *dqag[W4], *dwin[W4];
      uint8_t *dos[W4], *dor[W4], *dop[W4];
      int8_t* dc[W4];
      float* dsc[W4];
      void* dws[W4];
      int32_t *dbt[W4], *dt2s[W4], *dqsl[W4], *dss[W4], *dpos[W4], *dtk[W4];
      for (int r = 0; r < W4; ++r) {
        cudaSetDevice(r);
        cudaMalloc(&dq[r], q_bytes);
        cudaMalloc(&dqag[r], q_bytes * W4);
        cudaMalloc(&dos[r], slot * W4);
        cudaMalloc(&dor[r], slot * W4);
        cudaMalloc(&dop[r], slot * W4);
        cudaMalloc(&dwin[r], 256 * D * sizeof(__half));
        cudaMalloc(&dc[r], 1024 * D);
        cudaMalloc(&dsc[r], 1024 * 8 * sizeof(float));
        cudaMalloc(&dws[r], 8u * 1024u * 1024u);
        cudaMalloc(&dbt[r], 256 * 4);
        cudaMalloc(&dt2s[r], M * 4);
        cudaMalloc(&dqsl[r], 8);
        cudaMalloc(&dss[r], 4);
        cudaMalloc(&dpos[r], M * 4);
        cudaMalloc(&dtk[r], M * TOPK * 4);
        std::vector<__half> hq(M * H8 * D), hw(256 * D);
        std::vector<int8_t> hc(1024 * D);
        std::vector<float> hs(1024 * 8, 0.01f);
        for (size_t i = 0; i < hq.size(); ++i)
          hq[i] = __float2half_rn(((int)((i * 17 + r * 31) % 23) - 11) * 0.05f);
        for (size_t i = 0; i < hw.size(); ++i)
          hw[i] = __float2half_rn(((int)((i * 13 + r * 7) % 19) - 9) * 0.04f);
        for (size_t i = 0; i < hc.size(); ++i)
          hc[i] = static_cast<int8_t>(((i * 29 + r * 11) % 201) - 100);
        std::vector<int32_t> hbt(256), ht2s(M, 0), hqsl{0, M}, hss{0}, hpos(M),
            htk(M * TOPK);
        std::iota(hbt.begin(), hbt.end(), 0);
        for (int i = 0; i < M; ++i) hpos[i] = 2048 + i;
        for (int t = 0; t < M; ++t)
          for (int k = 0; k < TOPK; ++k) htk[t * TOPK + k] = (t + k * 7) % 2048;
        cudaMemcpy(dq[r], hq.data(), q_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dwin[r], hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dc[r], hc.data(), hc.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsc[r], hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dbt[r], hbt.data(), hbt.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dt2s[r], ht2s.data(), ht2s.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dqsl[r], hqsl.data(), 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dss[r], hss.data(), 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dpos[r], hpos.data(), M * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtk[r], htk.data(), htk.size() * 4, cudaMemcpyHostToDevice);
        CHECK_COND(drain_default_stream() == cudaSuccess, "drain default stream");
      }
      std::atomic<int> ef{0};
      float mo[W4] = {}, ml[W4] = {};
      std::vector<std::thread> th;
      for (int r = 0; r < W4; ++r) {
        th.emplace_back([&, r]() {
          cudaSetDevice(r);
          OnecatMlaDcpInt8AttnDesc d{};
          d.q_fp16 = dqag[r];
          d.win_ring_fp16 = dwin[r];
          d.comp_cache_i8 = dc[r];
          d.comp_scales_fp32 = dsc[r];
          d.block_table = dbt[r];
          d.token_to_seq = dt2s[r];
          d.query_start_loc = dqsl[r];
          d.state_slots = dss[r];
          d.positions = dpos[r];
          d.topk_indices = dtk[r];
          d.out_local_fp16 = dos[r];
          d.lse_local_fp32 = reinterpret_cast<float*>(dos[r] + q_bytes);
          d.workspace = dws[r];
          d.workspace_bytes = 8u * 1024u * 1024u;
          d.peer_stride_bytes = static_cast<int64_t>(slot);
          d.num_tokens = M;
          d.local_q_heads = H8;
          d.head_dim = D;
          d.max_blocks_per_seq = 256;
          d.block_size = 16;
          d.ratio = 1;
          d.window_size = 128;
          d.win_ring_len = 256;
          d.topk = TOPK;
          d.dcp_size = W4;
          d.dcp_rank = r;
          d.virtual_dummy_block = 999999;
          d.phys_dummy_block = 999999;
          d.softmax_scale = 1.0f / std::sqrt(512.0f);
          if (onecat_comm_all_gather(comm4[r], dq[r], dqag[r], M * H8 * D,
                                     ONECAT_DTYPE_FP16, st4[r]) != ONECAT_OK ||
              onecat_attn_mla_dcp_int8(sess4[r], &d, st4[r]) != ONECAT_OK ||
              onecat_comm_all_to_all(comm4[r], dos[r], dor[r], slot,
                                     ONECAT_DTYPE_UINT8, st4[r]) != ONECAT_OK) {
            ef.store(1);
            return;
          }
          d.q_fp16 = dq[r];
          d.out_local_fp16 = dop[r];
          d.lse_local_fp32 = reinterpret_cast<float*>(dop[r] + q_bytes);
          if (onecat_attn_mla_dcp_int8_p2p(sess4[r], comm4[r], &d, st4[r]) !=
                  ONECAT_OK ||
              onecat_stream_sync(st4[r]) != ONECAT_OK) {
            ef.store(2);
            return;
          }
          std::vector<uint8_t> hr(slot * W4), hp(slot * W4);
          cudaMemcpy(hr.data(), dor[r], slot * W4, cudaMemcpyDeviceToHost);
          cudaMemcpy(hp.data(), dop[r], slot * W4, cudaMemcpyDeviceToHost);
          for (int s = 0; s < W4; ++s) {
            const auto* orf = reinterpret_cast<const __half*>(hr.data() + s * slot);
            const auto* op2 = reinterpret_cast<const __half*>(hp.data() + s * slot);
            for (int i = 0; i < M * H8 * D; ++i)
              mo[r] = std::max(mo[r], std::abs(__half2float(orf[i]) - __half2float(op2[i])));
            const auto* lrf = reinterpret_cast<const float*>(hr.data() + s * slot + q_bytes);
            const auto* lp2 = reinterpret_cast<const float*>(hp.data() + s * slot + q_bytes);
            for (int i = 0; i < M * H8; ++i)
              ml[r] = std::max(ml[r], std::abs(lrf[i] - lp2[i]));
          }
          if (M == 6 || M == 12 || M == 24) {
            OnecatEvent e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr;
            if (r == 0) {
              onecat_event_create(sess4[0], true, &e0);
              onecat_event_create(sess4[0], true, &e1);
              onecat_event_create(sess4[0], true, &e2);
              onecat_event_create(sess4[0], true, &e3);
            }
            OnecatMlaDcpInt8AttnDesc dn = d;
            dn.q_fp16 = dqag[r];
            dn.out_local_fp16 = dos[r];
            dn.lse_local_fp32 = reinterpret_cast<float*>(dos[r] + q_bytes);
            constexpr int kIt = 100;
            for (int it = 0; it < 10; ++it) {
              onecat_comm_all_gather(comm4[r], dq[r], dqag[r], M * H8 * D, ONECAT_DTYPE_FP16, st4[r]);
              onecat_attn_mla_dcp_int8(sess4[r], &dn, st4[r]);
              onecat_comm_all_to_all(comm4[r], dos[r], dor[r], slot, ONECAT_DTYPE_UINT8, st4[r]);
            }
            if (r == 0) onecat_event_record(e0, st4[0]);
            for (int it = 0; it < kIt; ++it) {
              onecat_comm_all_gather(comm4[r], dq[r], dqag[r], M * H8 * D, ONECAT_DTYPE_FP16, st4[r]);
              onecat_attn_mla_dcp_int8(sess4[r], &dn, st4[r]);
              onecat_comm_all_to_all(comm4[r], dos[r], dor[r], slot, ONECAT_DTYPE_UINT8, st4[r]);
            }
            if (r == 0) onecat_event_record(e1, st4[0]);
            for (int it = 0; it < 10; ++it)
              onecat_attn_mla_dcp_int8_p2p(sess4[r], comm4[r], &d, st4[r]);
            if (r == 0) onecat_event_record(e2, st4[0]);
            for (int it = 0; it < kIt; ++it)
              onecat_attn_mla_dcp_int8_p2p(sess4[r], comm4[r], &d, st4[r]);
            if (r == 0) onecat_event_record(e3, st4[0]);
            onecat_stream_sync(st4[r]);
            if (r == 0) {
              float t_non = 0.0f, t_p2p = 0.0f;
              onecat_event_elapsed_us(e0, e1, &t_non);
              onecat_event_elapsed_us(e2, e3, &t_p2p);
              std::printf("[PERF] 4-GPU MLA LocalH=8 M=%2d: non_p2p=%5.1f us vs direct_p2p=%5.1f us\n",
                          M, t_non / kIt, t_p2p / kIt);
              onecat_event_destroy(e0);
              onecat_event_destroy(e1);
              onecat_event_destroy(e2);
              onecat_event_destroy(e3);
            }

            // Wave-3 LL-Fused RingPrep+Q_AG + Cached PreCompact + SplitK+LL_Combine+InvRoPE!
            __half *dq_a = nullptr, *dq_b = nullptr, *dkv = nullptr, *dkvn = nullptr;
            __half *dwin_b = nullptr, *dout_r = nullptr, *dout_f = nullptr, *dout_f2 = nullptr;
            float *dcs = nullptr, *dsink = nullptr;
            void* dpre_c = nullptr;
            cudaMalloc(&dq_a, q_bytes); cudaMalloc(&dq_b, q_bytes);
            cudaMalloc(&dkv, M * D * 2); cudaMalloc(&dkvn, D * 2);
            cudaMalloc(&dwin_b, static_cast<size_t>(256) * D * sizeof(__half));
            cudaMalloc(&dout_r, q_bytes); cudaMalloc(&dout_f, q_bytes); cudaMalloc(&dout_f2, q_bytes);
            cudaMalloc(&dcs, 512 * 64 * 4); cudaMalloc(&dsink, H8 * 4);
            cudaMalloc(&dpre_c, M * 2080);
            cudaMemcpy(dq_a, dq[r], q_bytes, cudaMemcpyDeviceToDevice);
            cudaMemcpy(dq_b, dq[r], q_bytes, cudaMemcpyDeviceToDevice);
            cudaMemcpy(dwin_b, dwin[r], static_cast<size_t>(256) * D * sizeof(__half), cudaMemcpyDeviceToDevice);
            std::vector<__half> hkv(M * D), hkvn(D);
            std::vector<float> hcs(512 * 64), hsink(H8, -2.5f);
            for (int i = 0; i < M * D; ++i) hkv[i] = __float2half(0.2f * std::sin(0.07f * i + r));
            for (int i = 0; i < D; ++i) hkvn[i] = __float2half(0.9f + 0.01f * (i % 13));
            for (int p = 0; p < 512; ++p)
              for (int j = 0; j < 32; ++j) {
                const float th = 0.01f * p * (j + 1);
                hcs[p * 64 + j] = std::cos(th);
                hcs[p * 64 + 32 + j] = std::sin(th);
              }
            cudaMemcpy(dkv, hkv.data(), M * D * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dkvn, hkvn.data(), D * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dcs, hcs.data(), hcs.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsink, hsink.data(), H8 * 4, cudaMemcpyHostToDevice);
            drain_default_stream();

            OnecatMlaRingPrepDesc rp_ref{};
            rp_ref.q_inout = dq_a; rp_ref.kv_raw_fp16 = dkv; rp_ref.kv_norm_w_fp16 = dkvn;
            rp_ref.win_ring_fp16 = dwin[r]; rp_ref.cos_sin_cache = dcs;
            rp_ref.token_to_seq = dt2s[r]; rp_ref.state_slots = dss[r]; rp_ref.positions = dpos[r];
            rp_ref.num_tokens = M; rp_ref.num_q_heads = H8; rp_ref.head_dim = D;
            rp_ref.win_ring_len = 256; rp_ref.max_position = 512; rp_ref.norm_eps = 1e-6f;
            rp_ref.direct_ring_write = 1;
            OnecatMlaRingPrepDesc rp_fus = rp_ref;
            rp_fus.q_inout = dq_b; rp_fus.win_ring_fp16 = dwin_b;

            OnecatMlaDcpCombineDesc cb_ref{};
            cb_ref.out_partials_fp16 = dop[r];
            cb_ref.lse_partials_fp32 = reinterpret_cast<const float*>(dop[r] + q_bytes);
            cb_ref.attn_sink_fp32 = dsink; cb_ref.cos_sin_cache = dcs; cb_ref.positions = dpos[r];
            cb_ref.out_fp16 = dout_r; cb_ref.peer_stride_bytes = static_cast<int64_t>(slot);
            cb_ref.num_tokens = M; cb_ref.num_q_heads = H8; cb_ref.head_dim = D;
            cb_ref.num_shards = 4; cb_ref.max_position = 512; cb_ref.out_group_stride_tokens = M;

            // Ref: ring_prep + dcp_int8_p2p(on rotated dq_a -> all_gather -> dcp_int8 -> a2a -> combine)
            OnecatMlaDcpInt8AttnDesc da_ref = dn;
            da_ref.q_fp16 = dqag[r];
            if (onecat_attn_mla_ring_prep_fp16(&rp_ref, st4[r]) != ONECAT_OK ||
                onecat_comm_all_gather(comm4[r], dq_a, dqag[r], M * H8 * D, ONECAT_DTYPE_FP16, st4[r]) != ONECAT_OK ||
                onecat_attn_mla_dcp_int8(sess4[r], &da_ref, st4[r]) != ONECAT_OK ||
                onecat_comm_all_to_all(comm4[r], dos[r], dop[r], slot, ONECAT_DTYPE_UINT8, st4[r]) != ONECAT_OK ||
                onecat_attn_mla_dcp_combine_invrope(&cb_ref, st4[r]) != ONECAT_OK) {
              ef.store(3);
            }
            // Fused: ring_prep_dcp_ag + dcp_int8_ll_fused (reuse=0 and reuse=1)
            OnecatMlaDcpInt8AttnDesc da_fus = d;
            da_fus.q_fp16 = dqag[r]; da_fus.win_ring_fp16 = dwin_b;
            OnecatMlaDcpCombineDesc cb_fus = cb_ref;
            cb_fus.out_fp16 = dout_f;
            OnecatMlaDcpCombineDesc cb_fus2 = cb_ref;
            cb_fus2.out_fp16 = dout_f2;
            if (ef.load() == 0 &&
                (onecat_attn_mla_ring_prep_dcp_ag_fp16(comm4[r], &rp_fus, dqag[r], st4[r]) != ONECAT_OK ||
                 onecat_attn_mla_dcp_int8_ll_fused(sess4[r], comm4[r], &da_fus, &cb_fus, dpre_c, 0, st4[r]) != ONECAT_OK ||
                 onecat_attn_mla_dcp_int8_ll_fused(sess4[r], comm4[r], &da_fus, &cb_fus2, dpre_c, 1, st4[r]) != ONECAT_OK ||
                 onecat_stream_sync(st4[r]) != ONECAT_OK)) {
              ef.store(4);
            }
            if (ef.load() == 0) {
              std::vector<__half> hr0(M * H8 * D), hf0(M * H8 * D), hf1(M * H8 * D);
              cudaMemcpy(hr0.data(), dout_r, q_bytes, cudaMemcpyDeviceToHost);
              cudaMemcpy(hf0.data(), dout_f, q_bytes, cudaMemcpyDeviceToHost);
              cudaMemcpy(hf1.data(), dout_f2, q_bytes, cudaMemcpyDeviceToHost);
              float m0 = 0.0f, m1 = 0.0f;
              for (int i = 0; i < M * H8 * D; ++i) {
                m0 = std::max(m0, std::abs(__half2float(hr0[i]) - __half2float(hf0[i])));
                m1 = std::max(m1, std::abs(__half2float(hf0[i]) - __half2float(hf1[i])));
              }
              if (m0 > 3e-3f || m1 > 1e-6f) ef.store(5);
              OnecatEvent f0 = nullptr, f1 = nullptr;
              if (r == 0) { onecat_event_create(sess4[0], true, &f0); onecat_event_create(sess4[0], true, &f1); }
              for (int it = 0; it < 10; ++it) {
                onecat_attn_mla_ring_prep_dcp_ag_fp16(comm4[r], &rp_fus, dqag[r], st4[r]);
                onecat_attn_mla_dcp_int8_ll_fused(sess4[r], comm4[r], &da_fus, &cb_fus, dpre_c, 1, st4[r]);
              }
              if (r == 0) onecat_event_record(f0, st4[0]);
              for (int it = 0; it < kIt; ++it) {
                onecat_attn_mla_ring_prep_dcp_ag_fp16(comm4[r], &rp_fus, dqag[r], st4[r]);
                onecat_attn_mla_dcp_int8_ll_fused(sess4[r], comm4[r], &da_fus, &cb_fus, dpre_c, 1, st4[r]);
              }
              if (r == 0) onecat_event_record(f1, st4[0]);
              onecat_stream_sync(st4[r]);
              if (r == 0) {
                float tf = 0.0f;
                onecat_event_elapsed_us(f0, f1, &tf);
                std::printf("[PERF] 4-GPU MLA LL-Fused (ring+QAG+attn+combine) M=%2d: %5.1f us | max_diff=%.2e reuse_diff=%.2e\n",
                            M, tf / kIt, m0, m1);
                onecat_event_destroy(f0); onecat_event_destroy(f1);
              }

              // Wave-4 Indexer LL Fusion: rope_qw_dcp_ag + ll_all_gather_u64!
              const int IH = 8, ID = 128, HH = 5120, U64N = M * 512;
              __half *diq_r = nullptr, *diq_f = nullptr, *dix = nullptr, *diwp = nullptr;
              __half *diqag_r = nullptr, *diqag_f = nullptr;
              float *diw_r = nullptr, *diwag_r = nullptr, *diwag_f = nullptr;
              uint64_t *du_in = nullptr, *du_r = nullptr, *du_f = nullptr;
              cudaMalloc(&diq_r, M * IH * ID * 2); cudaMalloc(&diq_f, M * IH * ID * 2);
              cudaMalloc(&dix, M * HH * 2); cudaMalloc(&diwp, IH * HH * 2);
              cudaMalloc(&diqag_r, 4 * M * IH * ID * 2); cudaMalloc(&diqag_f, 4 * M * IH * ID * 2);
              cudaMalloc(&diw_r, M * IH * 4); cudaMalloc(&diwag_r, 4 * M * IH * 4); cudaMalloc(&diwag_f, 4 * M * IH * 4);
              cudaMalloc(&du_in, U64N * 8); cudaMalloc(&du_r, 4 * U64N * 8); cudaMalloc(&du_f, 4 * U64N * 8);
              std::vector<__half> hiq(M * IH * ID), hix(M * HH), hiwp(IH * HH);
              std::vector<uint64_t> hu(U64N);
              for (int i = 0; i < M * IH * ID; ++i) hiq[i] = __float2half(0.2f * std::sin(0.05f * i + r));
              for (int i = 0; i < M * HH; ++i) hix[i] = __float2half(0.15f * std::cos(0.02f * i));
              for (int i = 0; i < IH * HH; ++i) hiwp[i] = __float2half(0.08f * std::sin(0.03f * i + r * 0.7f));
              for (int i = 0; i < U64N; ++i) hu[i] = (static_cast<uint64_t>((i * 13 + r * 7) & 0xFFFF) << 32) | static_cast<uint32_t>(i * 3 + r);
              cudaMemcpy(diq_r, hiq.data(), hiq.size() * 2, cudaMemcpyHostToDevice);
              cudaMemcpy(diq_f, hiq.data(), hiq.size() * 2, cudaMemcpyHostToDevice);
              cudaMemcpy(dix, hix.data(), hix.size() * 2, cudaMemcpyHostToDevice);
              cudaMemcpy(diwp, hiwp.data(), hiwp.size() * 2, cudaMemcpyHostToDevice);
              cudaMemcpy(du_in, hu.data(), U64N * 8, cudaMemcpyHostToDevice);
              drain_default_stream();
              OnecatRopeTailDesc rt{};
              rt.x_inout = diq_r; rt.cos_sin_cache = dcs; rt.positions = dpos[r];
              rt.num_tokens = M; rt.num_heads = IH; rt.head_dim = ID; rt.max_position = 512;
              OnecatGemmFp16Desc wp{};
              wp.a = dix; wp.b = diwp; wp.c = diw_r; wp.m = M; wp.n = IH; wp.k = HH;
              wp.alpha = 1.0f / 64.0f; wp.out_fp32 = true; wp.accumulate_fp32 = true;
              if (onecat_rope_apply_tail64_fp16(&rt, st4[r]) != ONECAT_OK ||
                  onecat_gemm_fp16(sess4[r], &wp, st4[r]) != ONECAT_OK ||
                  onecat_comm_all_gather(comm4[r], diq_r, diqag_r, M * IH * ID, ONECAT_DTYPE_FP16, st4[r]) != ONECAT_OK ||
                  onecat_comm_all_gather(comm4[r], diw_r, diwag_r, M * IH, ONECAT_DTYPE_FP32, st4[r]) != ONECAT_OK ||
                  onecat_comm_all_gather(comm4[r], du_in, du_r, U64N * 8, ONECAT_DTYPE_UINT8, st4[r]) != ONECAT_OK ||
                  onecat_attn_mla_idx_rope_qw_dcp_ag(comm4[r], diq_f, dix, diwp, dcs, dpos[r], diqag_f, diwag_f, M, 512, 1.0f / 64.0f, st4[r]) != ONECAT_OK ||
                  onecat_attn_mla_dcp_ll_all_gather_u64(comm4[r], du_in, du_f, U64N, st4[r]) != ONECAT_OK ||
                  onecat_stream_sync(st4[r]) != ONECAT_OK) {
                ef.store(6);
              } else {
                std::vector<__half> hqr(4 * M * IH * ID), hqf(4 * M * IH * ID);
                std::vector<float> hwr(4 * M * IH), hwf(4 * M * IH);
                std::vector<uint64_t> hur(4 * U64N), huf(4 * U64N);
                cudaMemcpy(hqr.data(), diqag_r, hqr.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(hqf.data(), diqag_f, hqf.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(hwr.data(), diwag_r, hwr.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hwf.data(), diwag_f, hwf.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hur.data(), du_r, hur.size() * 8, cudaMemcpyDeviceToHost);
                cudaMemcpy(huf.data(), du_f, huf.size() * 8, cudaMemcpyDeviceToHost);
                float mq = 0.0f, mw = 0.0f;
                int ubad = 0;
                for (size_t i = 0; i < hqr.size(); ++i) mq = std::max(mq, std::abs(__half2float(hqr[i]) - __half2float(hqf[i])));
                for (size_t i = 0; i < hwr.size(); ++i) mw = std::max(mw, std::abs(hwr[i] - hwf[i]));
                for (size_t i = 0; i < hur.size(); ++i) if (hur[i] != huf[i]) ++ubad;
                if (mq > 1e-3f || mw > 2e-3f || ubad > 0) ef.store(7);
                OnecatEvent i0 = nullptr, i1 = nullptr;
                if (r == 0) { onecat_event_create(sess4[0], true, &i0); onecat_event_create(sess4[0], true, &i1); }
                for (int it = 0; it < 10; ++it) {
                  onecat_attn_mla_idx_rope_qw_dcp_ag(comm4[r], diq_f, dix, diwp, dcs, dpos[r], diqag_f, diwag_f, M, 512, 1.0f / 64.0f, st4[r]);
                  onecat_attn_mla_dcp_ll_all_gather_u64(comm4[r], du_in, du_f, U64N, st4[r]);
                }
                if (r == 0) onecat_event_record(i0, st4[0]);
                for (int it = 0; it < kIt; ++it) {
                  onecat_attn_mla_idx_rope_qw_dcp_ag(comm4[r], diq_f, dix, diwp, dcs, dpos[r], diqag_f, diwag_f, M, 512, 1.0f / 64.0f, st4[r]);
                  onecat_attn_mla_dcp_ll_all_gather_u64(comm4[r], du_in, du_f, U64N, st4[r]);
                }
                if (r == 0) onecat_event_record(i1, st4[0]);
                onecat_stream_sync(st4[r]);
                if (r == 0) {
                  float ti = 0.0f;
                  onecat_event_elapsed_us(i0, i1, &ti);
                  std::printf("[PERF] 4-GPU MLA Indexer LL (rope+wproj+QW_AG+u64_AG) M=%2d: %5.1f us | mq=%.2e mw=%.2e ubad=%d\n",
                              M, ti / kIt, mq, mw, ubad);
                  onecat_event_destroy(i0); onecat_event_destroy(i1);
                }
              }
              cudaFree(diq_r); cudaFree(diq_f); cudaFree(dix); cudaFree(diwp);
              cudaFree(diqag_r); cudaFree(diqag_f); cudaFree(diw_r); cudaFree(diwag_r); cudaFree(diwag_f);
              cudaFree(du_in); cudaFree(du_r); cudaFree(du_f);
            }
            cudaFree(dq_a); cudaFree(dq_b); cudaFree(dkv); cudaFree(dkvn);
            cudaFree(dwin_b); cudaFree(dout_r); cudaFree(dout_f); cudaFree(dout_f2);
            cudaFree(dcs); cudaFree(dsink); cudaFree(dpre_c);
          }
        });
      }
      for (auto& t : th) t.join();
      for (int r = 0; r < W4; ++r) {
        cudaSetDevice(r);
        cudaFree(dq[r]); cudaFree(dqag[r]); cudaFree(dos[r]); cudaFree(dor[r]);
        cudaFree(dop[r]); cudaFree(dwin[r]); cudaFree(dc[r]); cudaFree(dsc[r]);
        cudaFree(dws[r]); cudaFree(dbt[r]); cudaFree(dt2s[r]); cudaFree(dqsl[r]);
        cudaFree(dss[r]); cudaFree(dpos[r]); cudaFree(dtk[r]);
      }
      float go = 0.0f, gl = 0.0f;
      for (int r = 0; r < W4; ++r) {
        go = std::max(go, mo[r]);
        gl = std::max(gl, ml[r]);
      }
      std::printf("[PASS] 4-GPU Direct-P2P MLA LocalH=8 M=%2d: max_o=%.6f max_lse=%.6f (ef=%d)\n",
                  M, go, gl, ef.load());
      CHECK_COND(ef.load() == 0 && go <= 2e-3f && gl <= 2e-3f,
                 "LocalH=8 Direct-P2P MLA parity");
    }
    for (int r = 0; r < W4; ++r) {
      onecat_comm_destroy(comm4[r]);
      onecat_session_destroy(sess4[r]);
    }
  }

  // 6c. 8-GPU Dual-Island Bridge Collectives (AR, Broadcast, AG, Top1x, Fused LL AR+mHC).
  if (dev_count >= 8) {
    constexpr int W8 = 8;
    OnecatSession sess8[W8] = {};
    OnecatComm comm8[W8] = {};
    OnecatStream st8[W8] = {};
    for (int r = 0; r < W8; ++r) {
      CHECK_OK(onecat_session_create(r, &sess8[r]));
      st8[r] = onecat_session_compute_stream(sess8[r]);
    }
    CHECK_OK(onecat_comm_create_local_p2p(sess8, W8, comm8));
    CHECK_COND(onecat_comm_has_nvlink_p2p(comm8[0]),
               "8-GPU dual-island bridge reports NVLink P2P");
    auto run8 = [&](auto&& fn) -> bool {
      std::atomic<bool> ok{true};
      std::vector<std::thread> ts;
      for (int r = 0; r < W8; ++r)
        ts.emplace_back([&, r]() { if (!fn(r)) ok.store(false); });
      for (auto& t : ts) t.join();
      return ok.load();
    };

    // 6c-1: AllReduce FP16 & FP32 at M=1, M=6 (DSpark5 verify), M=64 (RS-AG).
    for (int dtype_i = 0; dtype_i < 2; ++dtype_i) {
      const OnecatDtype dt = (dtype_i == 0) ? ONECAT_DTYPE_FP16 : ONECAT_DTYPE_FP32;
      const size_t eb = (dtype_i == 0) ? 2u : 4u;
      for (int M : {1, 6, 64}) {
        const size_t cnt = static_cast<size_t>(M) * 5120u;
        void *din[W8] = {}, *dout[W8] = {};
        std::vector<double> ref(cnt, 0.0);
        for (int r = 0; r < W8; ++r) {
          CHECK_OK(onecat_vram_alloc(sess8[r], cnt * eb, &din[r]));
          CHECK_OK(onecat_vram_alloc(sess8[r], cnt * eb, &dout[r]));
          if (dtype_i == 0) {
            std::vector<half> hv(cnt);
            for (size_t i = 0; i < cnt; ++i) {
              hv[i] = f32_to_h(0.15f * std::sin(static_cast<float>(i % 509) * 0.02f + r * 0.7f));
              ref[i] += h_to_f64(hv[i]);
            }
            CHECK_OK(copy_h2d(din[r], hv, st8[r]));
          } else {
            std::vector<float> hv(cnt);
            for (size_t i = 0; i < cnt; ++i) {
              hv[i] = 0.15f * std::sin(static_cast<float>(i % 509) * 0.02f + r * 0.7f);
              ref[i] += hv[i];
            }
            CHECK_OK(copy_h2d(din[r], hv, st8[r]));
          }
          CHECK_OK(onecat_stream_sync(st8[r]));
        }
        CHECK_COND(run8([&](int r) {
          return onecat_comm_all_reduce(comm8[r], din[r], dout[r], cnt, dt, st8[r]) == ONECAT_OK &&
                 onecat_stream_sync(st8[r]) == ONECAT_OK;
        }), "8-GPU bridge AllReduce succeeded");
        double werr = 0.0;
        for (int r = 0; r < W8; ++r) {
          if (dtype_i == 0) {
            std::vector<half> ho(cnt);
            CHECK_OK(copy_d2h(ho, dout[r], st8[r]));
            for (size_t i = 0; i < cnt; ++i) werr = std::max(werr, std::abs(h_to_f64(ho[i]) - ref[i]));
          } else {
            std::vector<float> ho(cnt);
            CHECK_OK(copy_d2h(ho, dout[r], st8[r]));
            for (size_t i = 0; i < cnt; ++i) werr = std::max(werr, std::abs(ho[i] - ref[i]));
          }
        }
        CHECK_COND(werr <= 5e-3, "8-GPU bridge AllReduce numerical parity");
        OnecatEvent ev0 = nullptr, ev1 = nullptr;
        CHECK_OK(onecat_event_create(sess8[0], true, &ev0));
        CHECK_OK(onecat_event_create(sess8[0], true, &ev1));
        constexpr int kWarm = 10, kIt = 100;
        CHECK_COND(run8([&](int r) {
          for (int it = 0; it < kWarm; ++it) {
            if (onecat_comm_all_reduce(comm8[r], din[r], dout[r], cnt, dt, st8[r]) != ONECAT_OK) return false;
          }
          if (r == 0 && onecat_event_record(ev0, st8[0]) != ONECAT_OK) return false;
          for (int it = 0; it < kIt; ++it) {
            if (onecat_comm_all_reduce(comm8[r], din[r], dout[r], cnt, dt, st8[r]) != ONECAT_OK) return false;
          }
          if (r == 0 && onecat_event_record(ev1, st8[0]) != ONECAT_OK) return false;
          return onecat_stream_sync(st8[r]) == ONECAT_OK;
        }), "8-GPU bridge AllReduce bench succeeded");
        float tot_us = 0.0f;
        CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &tot_us));
        onecat_event_destroy(ev0);
        onecat_event_destroy(ev1);
        std::printf("[PERF] bridge8_all_reduce %s M=%2d (%4zu KiB): %6.1f us | max_err=%.2e\n",
                    dtype_i == 0 ? "FP16" : "FP32", M, (cnt * eb) / 1024, tot_us / kIt, werr);
        for (int r = 0; r < W8; ++r) {
          onecat_vram_free(sess8[r], din[r]);
          onecat_vram_free(sess8[r], dout[r]);
        }
      }
    }

    // 6c-2: 8-GPU Fused LL AR + mHC Transition + W2-SG4 + FinalOnly (M=6, M=24)!
    for (int M : {6, 24}) {
      constexpr int H = 5120;
      void *db_out[W8] = {}, *dh_ref[W8] = {}, *dh_fus[W8] = {};
      void *dpre[W8] = {}, *dpost[W8] = {}, *dcomb[W8] = {};
      void *dnw[W8] = {}, *dco_ref[W8] = {}, *dco_fus[W8] = {};
      void *dcbuf[W8] = {}, *dinv[W8] = {}, *dfn[W8] = {};
      void *dsc[W8] = {}, *dbase[W8] = {}, *dopre[W8] = {}, *dopost[W8] = {};
      void *docomb[W8] = {}, *dws[W8] = {}, *dar_ref[W8] = {};
      std::vector<float> h_hid(M * 4 * H), h_pre(M * 4, 0.25f),
          h_post(M * 4, 0.5f), h_comb(M * 16, 0.25f), h_sc{0.1f, 0.1f, 0.1f},
          h_base(24, 0.05f);
      std::vector<half> h_nw(H, f32_to_h(1.0f)), h_fn(24 * 4 * H);
      for (size_t i = 0; i < h_hid.size(); ++i)
        h_hid[i] = 0.2f * std::sin(static_cast<float>(i % 311) * 0.03f);
      for (size_t i = 0; i < h_fn.size(); ++i)
        h_fn[i] = f32_to_h(0.01f * std::cos(static_cast<float>(i % 251) * 0.02f));
      for (int r = 0; r < W8; ++r) {
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 4, &db_out[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 4, &dar_ref[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * H * 4, &dh_ref[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * H * 4, &dh_fus[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * 4, &dpre[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * 4, &dpost[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 16 * 4, &dcomb[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], H * 2, &dnw[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 2, &dco_ref[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 2, &dco_fus[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 4, &dcbuf[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4, &dinv[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], 24 * 4 * H * 2, &dfn[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], 12, &dsc[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], 96, &dbase[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * 4, &dopre[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * 4, &dopost[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 16 * 4, &docomb[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 80 * 26 * 4, &dws[r]));
        std::vector<float> hb(M * H);
        for (size_t i = 0; i < hb.size(); ++i)
          hb[i] = 0.1f * std::sin(static_cast<float>(i % 419) * 0.017f + r * 0.5f);
        CHECK_OK(copy_h2d(db_out[r], hb, st8[r]));
        CHECK_OK(copy_h2d(dh_ref[r], h_hid, st8[r]));
        CHECK_OK(copy_h2d(dh_fus[r], h_hid, st8[r]));
        CHECK_OK(copy_h2d(dpre[r], h_pre, st8[r]));
        CHECK_OK(copy_h2d(dpost[r], h_post, st8[r]));
        CHECK_OK(copy_h2d(dcomb[r], h_comb, st8[r]));
        CHECK_OK(copy_h2d(dnw[r], h_nw, st8[r]));
        CHECK_OK(copy_h2d(dfn[r], h_fn, st8[r]));
        CHECK_OK(copy_h2d(dsc[r], h_sc, st8[r]));
        CHECK_OK(copy_h2d(dbase[r], h_base, st8[r]));
        CHECK_OK(onecat_stream_sync(st8[r]));
      }
      auto make_desc = [&](int r, void* bo, void* hid, void* co) {
        OnecatHcTransitionDesc td{};
        td.prev_block_out = bo;
        td.hidden_inout_fp32 = static_cast<float*>(hid);
        td.prev_post_fp32 = static_cast<const float*>(dpost[r]);
        td.prev_comb_fp32 = static_cast<const float*>(dcomb[r]);
        td.collapse_pre_fp32 = static_cast<const float*>(dpre[r]);
        td.collapse_norm_w_fp16 = dnw[r];
        td.collapse_out_fp16 = co;
        td.collapse_cbuf_fp32 = static_cast<float*>(dcbuf[r]);
        td.collapse_inv_rms_fp32 = static_cast<float*>(dinv[r]);
        td.next_fn_weight_fp16 = dfn[r];
        td.next_scale_fp32 = static_cast<const float*>(dsc[r]);
        td.next_base_fp32 = static_cast<const float*>(dbase[r]);
        td.out_pre_fp32 = static_cast<float*>(dopre[r]);
        td.out_post_fp32 = static_cast<float*>(dopost[r]);
        td.out_comb_fp32 = static_cast<float*>(docomb[r]);
        td.ws_mixes_fp32 = static_cast<float*>(dws[r]);
        td.num_tokens = M;
        td.hidden_size = H;
        td.prev_block_out_fp32 = true;
        td.norm_eps = 1e-6f;
        td.hc_eps = 1e-6f;
        td.sinkhorn_iters = 20;
        return td;
      };
      // Preload hook first.
      CHECK_COND(run8([&](int r) {
        OnecatHcTransitionDesc td{};
        td.num_tokens = 0;
        return onecat_comm_ll_ar_mhc_transition_fp32(comm8[r], &td, st8[r]) == ONECAT_OK;
      }), "bridge8 ll_ar_mhc preload");
      // Reference: bridge8 AR + hc_transition; Test: fused ll_ar_mhc_transition!
      CHECK_COND(run8([&](int r) {
        auto tdr = make_desc(r, dar_ref[r], dh_ref[r], dco_ref[r]);
        auto tdf = make_desc(r, db_out[r], dh_fus[r], dco_fus[r]);
        return onecat_comm_all_reduce(comm8[r], db_out[r], dar_ref[r], M * H,
                                      ONECAT_DTYPE_FP32, st8[r]) == ONECAT_OK &&
               onecat_hc_transition_fp32(&tdr, st8[r]) == ONECAT_OK &&
               onecat_comm_ll_ar_mhc_transition_fp32(comm8[r], &tdf, st8[r]) == ONECAT_OK &&
               onecat_stream_sync(st8[r]) == ONECAT_OK;
      }), "bridge8 ll_ar_mhc_transition succeeded");
      double max_co = 0.0, max_h = 0.0;
      for (int r = 0; r < W8; ++r) {
        std::vector<half> cr(M * H), cf(M * H);
        std::vector<float> hr(M * 4 * H), hf(M * 4 * H);
        CHECK_OK(copy_d2h(cr, dco_ref[r], st8[r]));
        CHECK_OK(copy_d2h(cf, dco_fus[r], st8[r]));
        CHECK_OK(copy_d2h(hr, dh_ref[r], st8[r]));
        CHECK_OK(copy_d2h(hf, dh_fus[r], st8[r]));
        for (size_t i = 0; i < cr.size(); ++i)
          max_co = std::max(max_co, std::abs(h_to_f64(cr[i]) - h_to_f64(cf[i])));
        for (size_t i = 0; i < hr.size(); ++i)
          max_h = std::max(max_h, std::abs(static_cast<double>(hr[i]) - hf[i]));
      }
      CHECK_COND(max_co <= 2e-3 && max_h <= 1e-4,
                 "bridge8 ll_ar_mhc_transition numerical parity");
      // Bench fused ll_ar_mhc at M=6 on GPU events (zero pthread_create noise).
      OnecatEvent ev0 = nullptr, ev1 = nullptr;
      CHECK_OK(onecat_event_create(sess8[0], true, &ev0));
      CHECK_OK(onecat_event_create(sess8[0], true, &ev1));
      constexpr int kWarm = 10, kIt = 100;
      CHECK_COND(run8([&](int r) {
        auto tdf = make_desc(r, db_out[r], dh_fus[r], dco_fus[r]);
        for (int it = 0; it < kWarm; ++it) {
          if (onecat_comm_ll_ar_mhc_transition_fp32(comm8[r], &tdf, st8[r]) != ONECAT_OK) return false;
        }
        if (r == 0 && onecat_event_record(ev0, st8[0]) != ONECAT_OK) return false;
        for (int it = 0; it < kIt; ++it) {
          if (onecat_comm_ll_ar_mhc_transition_fp32(comm8[r], &tdf, st8[r]) != ONECAT_OK) return false;
        }
        if (r == 0 && onecat_event_record(ev1, st8[0]) != ONECAT_OK) return false;
        return onecat_stream_sync(st8[r]) == ONECAT_OK;
      }), "bridge8 ll_ar_mhc bench succeeded");
      float tot_us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &tot_us));
      onecat_event_destroy(ev0);
      onecat_event_destroy(ev1);
      std::printf("[PERF] bridge8_ll_ar_mhc_transition FP32 M=%2d: %6.1f us | max_co=%.2e max_h=%.2e\n",
                  M, tot_us / kIt, max_co, max_h);
      // Verify fused W2-SG4 + Shared Fold + LL_AR + mHC + Sinkhorn 1-kernel parity!
      void *dw2p[W8] = {}, *dsh[W8] = {}, *dh_w2[W8] = {}, *dco_w2[W8] = {};
      for (int r = 0; r < W8; ++r) {
        CHECK_OK(onecat_vram_alloc(sess8[r], 4 * M * H * 4, &dw2p[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 2, &dsh[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * H * 4, &dh_w2[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 2, &dco_w2[r]));
        std::vector<float> h_bo(M * H), h_w2(4 * M * H);
        std::vector<half> h_sh(M * H);
        CHECK_OK(copy_d2h(h_bo, db_out[r], st8[r]));
        for (int i = 0; i < M * H; ++i) {
          const half shv = f32_to_h(0.05f * std::sin(0.013f * i + r));
          h_sh[i] = shv;
          const float rem = h_bo[i] - static_cast<float>(h_to_f64(shv));
          h_w2[0 * M * H + i] = rem * 0.25f;
          h_w2[1 * M * H + i] = rem * 0.30f;
          h_w2[2 * M * H + i] = rem * 0.20f;
          h_w2[3 * M * H + i] = rem * 0.25f;
        }
        CHECK_OK(copy_h2d(dw2p[r], h_w2, st8[r]));
        CHECK_OK(copy_h2d(dsh[r], h_sh, st8[r]));
        CHECK_OK(copy_h2d(dh_w2[r], h_hid, st8[r]));
        CHECK_OK(onecat_stream_sync(st8[r]));
      }
      CHECK_COND(run8([&](int r) {
        auto td = make_desc(r, nullptr, dh_w2[r], dco_w2[r]);
        return onecat_comm_ll_ar_mhc_w2_sg4_transition_fp32(
                   comm8[r], &td, static_cast<const float*>(dw2p[r]), dsh[r], st8[r]) == ONECAT_OK &&
               onecat_stream_sync(st8[r]) == ONECAT_OK;
      }), "bridge8 ll_ar_mhc_w2_sg4_transition succeeded");
      double max_co_w2 = 0.0, max_h_w2 = 0.0;
      for (int r = 0; r < W8; ++r) {
        std::vector<half> cr(M * H), cw(M * H);
        std::vector<float> hr(M * 4 * H), hw(M * 4 * H);
        CHECK_OK(copy_d2h(cr, dco_ref[r], st8[r]));
        CHECK_OK(copy_d2h(cw, dco_w2[r], st8[r]));
        CHECK_OK(copy_d2h(hr, dh_ref[r], st8[r]));
        CHECK_OK(copy_d2h(hw, dh_w2[r], st8[r]));
        for (size_t i = 0; i < cr.size(); ++i)
          max_co_w2 = std::max(max_co_w2, std::abs(h_to_f64(cr[i]) - h_to_f64(cw[i])));
        for (size_t i = 0; i < hr.size(); ++i)
          max_h_w2 = std::max(max_h_w2, std::abs(static_cast<double>(hr[i]) - hw[i]));
        onecat_vram_free(sess8[r], dh_w2[r]); onecat_vram_free(sess8[r], dco_w2[r]);
      }
      CHECK_COND(max_co_w2 <= 2e-3 && max_h_w2 <= 1e-4,
                 "bridge8 ll_ar_mhc_w2_sg4 parity");
      std::printf("[PASS] bridge8_ll_ar_mhc_w2_sg4 M=%2d: max_co=%.2e max_h=%.2e\n",
                  M, max_co_w2, max_h_w2);
      // Verify FinalOnly (next_fn_weight_fp16 == nullptr) parity for Stage-1 L39 / DSpark5 L2!
      void *dh_fin[W8] = {}, *dco_fin[W8] = {};
      for (int r = 0; r < W8; ++r) {
        CHECK_OK(onecat_vram_alloc(sess8[r], M * 4 * H * 4, &dh_fin[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], M * H * 2, &dco_fin[r]));
        CHECK_OK(copy_h2d(dh_fin[r], h_hid, st8[r]));
        CHECK_OK(onecat_stream_sync(st8[r]));
      }
      CHECK_COND(run8([&](int r) {
        auto td = make_desc(r, nullptr, dh_fin[r], dco_fin[r]);
        td.next_fn_weight_fp16 = nullptr;
        td.next_scale_fp32 = nullptr;
        td.next_base_fp32 = nullptr;
        td.out_pre_fp32 = nullptr;
        td.out_post_fp32 = nullptr;
        td.out_comb_fp32 = nullptr;
        td.collapse_cbuf_fp32 = nullptr;
        td.collapse_inv_rms_fp32 = nullptr;
        td.sinkhorn_iters = 0;
        return onecat_comm_ll_ar_mhc_w2_sg4_transition_fp32(
                   comm8[r], &td, static_cast<const float*>(dw2p[r]), dsh[r], st8[r]) == ONECAT_OK &&
               onecat_stream_sync(st8[r]) == ONECAT_OK;
      }), "bridge8 ll_ar_mhc_w2_sg4 FinalOnly succeeded");
      double max_co_fin = 0.0, max_h_fin = 0.0;
      for (int r = 0; r < W8; ++r) {
        std::vector<half> cr(M * H), cf(M * H);
        std::vector<float> hr(M * 4 * H), hf(M * 4 * H);
        CHECK_OK(copy_d2h(cr, dco_ref[r], st8[r]));
        CHECK_OK(copy_d2h(cf, dco_fin[r], st8[r]));
        CHECK_OK(copy_d2h(hr, dh_ref[r], st8[r]));
        CHECK_OK(copy_d2h(hf, dh_fin[r], st8[r]));
        for (size_t i = 0; i < cr.size(); ++i)
          max_co_fin = std::max(max_co_fin, std::abs(h_to_f64(cr[i]) - h_to_f64(cf[i])));
        for (size_t i = 0; i < hr.size(); ++i)
          max_h_fin = std::max(max_h_fin, std::abs(static_cast<double>(hr[i]) - hf[i]));
        onecat_vram_free(sess8[r], dh_fin[r]); onecat_vram_free(sess8[r], dco_fin[r]);
        onecat_vram_free(sess8[r], dw2p[r]); onecat_vram_free(sess8[r], dsh[r]);
      }
      CHECK_COND(max_co_fin <= 2e-3 && max_h_fin <= 1e-4,
                 "bridge8 ll_ar_mhc_w2_sg4 FinalOnly parity");
      std::printf("[PASS] bridge8_ll_ar_mhc_w2_sg4_FinalOnly M=%2d: max_co=%.2e max_h=%.2e\n",
                  M, max_co_fin, max_h_fin);
      for (int r = 0; r < W8; ++r) {
        onecat_vram_free(sess8[r], db_out[r]); onecat_vram_free(sess8[r], dar_ref[r]);
        onecat_vram_free(sess8[r], dh_ref[r]); onecat_vram_free(sess8[r], dh_fus[r]);
        onecat_vram_free(sess8[r], dpre[r]); onecat_vram_free(sess8[r], dpost[r]);
        onecat_vram_free(sess8[r], dcomb[r]); onecat_vram_free(sess8[r], dnw[r]);
        onecat_vram_free(sess8[r], dco_ref[r]); onecat_vram_free(sess8[r], dco_fus[r]);
        onecat_vram_free(sess8[r], dcbuf[r]); onecat_vram_free(sess8[r], dinv[r]);
        onecat_vram_free(sess8[r], dfn[r]); onecat_vram_free(sess8[r], dsc[r]);
        onecat_vram_free(sess8[r], dbase[r]); onecat_vram_free(sess8[r], dopre[r]);
        onecat_vram_free(sess8[r], dopost[r]); onecat_vram_free(sess8[r], docomb[r]);
        onecat_vram_free(sess8[r], dws[r]);
      }
    }

    // 6c-3: 8-GPU P2P-LL Top1x Argmax (both onecat_comm_top1x_argmax and onecat_p2p_ll_top1x).
    {
      constexpr int B = 4;
      void* ll_h[W8] = {};
      void *dpk[W8] = {}, *dout[W8] = {};
      int32_t expected[B] = {};
      for (int b = 0; b < B; ++b) expected[b] = (b * 3 + 5) % W8 * 1000 + b;
      CHECK_COND(run8([&](int r) {
        return onecat_p2p_ll_init(comm8[r], &ll_h[r]) == ONECAT_OK;
      }), "bridge8 p2p_ll_init succeeded");
      for (int r = 0; r < W8; ++r) {
        CHECK_OK(onecat_vram_alloc(sess8[r], B * 8, &dpk[r]));
        CHECK_OK(onecat_vram_alloc(sess8[r], B * 4, &dout[r]));
        std::vector<uint32_t> hpk(B * 2);
        for (int b = 0; b < B; ++b) {
          const int win_r = (b * 3 + 5) % W8;
          const float v = (r == win_r) ? (10.0f + b) : (1.0f + 0.1f * r);
          const int32_t id = r * 1000 + b;
          std::memcpy(&hpk[b * 2 + 0], &v, 4);
          std::memcpy(&hpk[b * 2 + 1], &id, 4);
        }
        CHECK_OK(copy_h2d(dpk[r], hpk, st8[r]));
        CHECK_OK(onecat_stream_sync(st8[r]));
      }
      CHECK_COND(run8([&](int r) {
        return onecat_p2p_ll_top1x(ll_h[r], dpk[r], nullptr,
                                   static_cast<int32_t*>(dout[r]), nullptr, B,
                                   st8[r]) == ONECAT_OK &&
               onecat_stream_sync(st8[r]) == ONECAT_OK;
      }), "bridge8 p2p_ll_top1x succeeded");
      for (int r = 0; r < W8; ++r) {
        std::vector<int32_t> ho(B);
        CHECK_OK(copy_d2h(ho, dout[r], st8[r]));
        for (int b = 0; b < B; ++b) {
          CHECK_COND(ho[b] == expected[b], "bridge8 p2p_ll_top1x exact argmax");
        }
      }
      CHECK_COND(run8([&](int r) {
        return onecat_comm_top1x_argmax(comm8[r], dpk[r],
                                        static_cast<int32_t*>(dout[r]), B,
                                        st8[r]) == ONECAT_OK &&
               onecat_stream_sync(st8[r]) == ONECAT_OK;
      }), "bridge8 comm_top1x_argmax succeeded");
      OnecatEvent tev0 = nullptr, tev1 = nullptr;
      CHECK_OK(onecat_event_create(sess8[0], true, &tev0));
      CHECK_OK(onecat_event_create(sess8[0], true, &tev1));
      constexpr int kTIt = 200;
      CHECK_COND(run8([&](int r) {
        for (int it = 0; it < 10; ++it)
          if (onecat_p2p_ll_top1x(ll_h[r], dpk[r], nullptr, static_cast<int32_t*>(dout[r]), nullptr, B, st8[r]) != ONECAT_OK) return false;
        if (r == 0 && onecat_event_record(tev0, st8[0]) != ONECAT_OK) return false;
        for (int it = 0; it < kTIt; ++it)
          if (onecat_p2p_ll_top1x(ll_h[r], dpk[r], nullptr, static_cast<int32_t*>(dout[r]), nullptr, B, st8[r]) != ONECAT_OK) return false;
        if (r == 0 && onecat_event_record(tev1, st8[0]) != ONECAT_OK) return false;
        return onecat_stream_sync(st8[r]) == ONECAT_OK;
      }), "bridge8 p2p_ll_top1x bench");
      float tus = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(tev0, tev1, &tus));
      onecat_event_destroy(tev0);
      onecat_event_destroy(tev1);
      for (int r = 0; r < W8; ++r) {
        std::vector<int32_t> ho(B);
        CHECK_OK(copy_d2h(ho, dout[r], st8[r]));
        for (int b = 0; b < B; ++b) {
          CHECK_COND(ho[b] == expected[b], "bridge8 comm_top1x_argmax exact argmax");
        }
        onecat_p2p_ll_release(ll_h[r]);
        onecat_vram_free(sess8[r], dpk[r]);
        onecat_vram_free(sess8[r], dout[r]);
      }
      std::printf("[PERF] bridge8_p2p_ll_top1x (8 GPUs, B=%d): %5.1f us (exact)\n", B, tus / kTIt);
    }

    for (int r = 0; r < W8; ++r) {
      onecat_comm_destroy(comm8[r]);
      onecat_session_destroy(sess8[r]);
    }
  }
  return true;
}

bool test_mla_topk_pruned_512k(OnecatSession sess, OnecatStream stream) {
  // Verify 100% bit-exact parity of blk_max-pruned Top-512 at 512K (131,072
  // local scores/rank, 16,384 blocks) for BOTH random scores & all-ties fallback,
  // plus benchmark pruned vs unpruned latency at M=6 and M=24!
  constexpr int kRows = 24;
  constexpr int kStride = 131072;
  constexpr int kBlkStride = kStride / 8;
  constexpr int kPageComp = 16;
  constexpr int kOwnedBlks = kStride / kPageComp;
  constexpr int kTopk = 512;

  std::vector<half> h_sc(static_cast<size_t>(kRows) * kStride);
  std::vector<half> h_bm(static_cast<size_t>(kRows) * kBlkStride);
  std::mt19937 rng(20261218);
  std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
  for (int r = 0; r < kRows; ++r) {
    const bool all_ties = (r == kRows - 1);
    for (int b = 0; b < kBlkStride; ++b) {
      float mx = -INFINITY;
      for (int j = 0; j < 8; ++j) {
        const float v = all_ties ? 3.25f : dist(rng);
        const half hv = f32_to_h(v);
        h_sc[static_cast<size_t>(r) * kStride + b * 8 + j] = hv;
        mx = std::max(mx, static_cast<float>(h_to_f64(hv)));
      }
      h_bm[static_cast<size_t>(r) * kBlkStride + b] = f32_to_h(mx);
    }
  }
  std::vector<int32_t> h_t2s(kRows, 0), h_pos(kRows, kStride * 4 - 1);
  std::vector<int32_t> h_olb(kOwnedBlks), h_ocnt(1, kOwnedBlks);
  for (int i = 0; i < kOwnedBlks; ++i) h_olb[i] = i * 4;

  DevBuf d_sc(sess, h_sc.size() * 2), d_bm(sess, h_bm.size() * 2);
  DevBuf d_t2s(sess, h_t2s.size() * 4), d_pos(sess, h_pos.size() * 4);
  DevBuf d_olb(sess, h_olb.size() * 4), d_ocnt(sess, 4);
  DevBuf d_ref(sess, static_cast<size_t>(kRows) * kTopk * 8);
  DevBuf d_prn(sess, static_cast<size_t>(kRows) * kTopk * 8);
  CHECK_OK(copy_h2d(d_sc.ptr, h_sc, stream));
  CHECK_OK(copy_h2d(d_bm.ptr, h_bm, stream));
  CHECK_OK(copy_h2d(d_t2s.ptr, h_t2s, stream));
  CHECK_OK(copy_h2d(d_pos.ptr, h_pos, stream));
  CHECK_OK(copy_h2d(d_olb.ptr, h_olb, stream));
  CHECK_OK(copy_h2d(d_ocnt.ptr, h_ocnt, stream));

  OnecatMlaTopkLocalDesc td{};
  td.scores_fp16 = d_sc.ptr;
  td.token_to_seq = static_cast<const int32_t*>(d_t2s.ptr);
  td.positions = static_cast<const int32_t*>(d_pos.ptr);
  td.owned_lb = static_cast<const int32_t*>(d_olb.ptr);
  td.owned_counts = static_cast<const int32_t*>(d_ocnt.ptr);
  td.out_pairs_u64 = static_cast<uint64_t*>(d_ref.ptr);
  td.num_rows = kRows;
  td.score_stride = kStride;
  td.max_owned_blocks = kOwnedBlks;
  td.page_size_comp = kPageComp;
  td.ratio = 1;
  td.elem_group_size = 1;
  td.topk = kTopk;
  CHECK_OK(onecat_attn_mla_index_topk_local(&td, stream));

  OnecatMlaTopkLocalDesc tp = td;
  tp.out_pairs_u64 = static_cast<uint64_t*>(d_prn.ptr);
  CHECK_OK(onecat_attn_mla_index_topk_local_pruned(&tp, d_bm.ptr, kBlkStride,
                                                   stream));

  std::vector<uint64_t> href(static_cast<size_t>(kRows) * kTopk);
  std::vector<uint64_t> hprn(static_cast<size_t>(kRows) * kTopk);
  CHECK_OK(copy_d2h(href, d_ref.ptr, stream));
  CHECK_OK(copy_d2h(hprn, d_prn.ptr, stream));
  for (int r = 0; r < kRows; ++r) {
    std::vector<uint32_t> k0(kTopk), k1(kTopk);
    for (int i = 0; i < kTopk; ++i) {
      k0[i] = static_cast<uint32_t>(href[r * kTopk + i] >> 32);
      k1[i] = static_cast<uint32_t>(hprn[r * kTopk + i] >> 32);
    }
    std::sort(k0.begin(), k0.end(), std::greater<uint32_t>());
    std::sort(k1.begin(), k1.end(), std::greater<uint32_t>());
    CHECK_COND(k0 == k1, "512K blk_max-pruned Top-512 exact key multiset");
    // For non-tie rows, verify strictly-above-pivot IDs match 100% exactly!
    if (r < kRows - 1) {
      const uint32_t piv = k0.back();
      std::vector<uint64_t> gt0, gt1;
      for (int i = 0; i < kTopk; ++i) {
        if ((href[r * kTopk + i] >> 32) > piv) gt0.push_back(href[r * kTopk + i]);
        if ((hprn[r * kTopk + i] >> 32) > piv) gt1.push_back(hprn[r * kTopk + i]);
      }
      std::sort(gt0.begin(), gt0.end());
      std::sort(gt1.begin(), gt1.end());
      CHECK_COND(gt0 == gt1, "512K blk_max-pruned Top-512 exact >pivot IDs");
    }
  }
  OnecatEvent e0 = nullptr, e1 = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &e0));
  CHECK_OK(onecat_event_create(sess, true, &e1));
  for (int m : {6, 24}) {
    td.num_rows = m;
    tp.num_rows = m;
    for (int it = 0; it < 5; ++it) {
      onecat_attn_mla_index_topk_local(&td, stream);
      onecat_attn_mla_index_topk_local_pruned(&tp, d_bm.ptr, kBlkStride, stream);
    }
    float us_ref = 0.0f, us_prn = 0.0f;
    CHECK_OK(onecat_event_record(e0, stream));
    for (int it = 0; it < 50; ++it) onecat_attn_mla_index_topk_local(&td, stream);
    CHECK_OK(onecat_event_record(e1, stream));
    CHECK_OK(onecat_event_sync(e1));
    CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_ref));
    CHECK_OK(onecat_event_record(e0, stream));
    for (int it = 0; it < 50; ++it)
      onecat_attn_mla_index_topk_local_pruned(&tp, d_bm.ptr, kBlkStride, stream);
    CHECK_OK(onecat_event_record(e1, stream));
    CHECK_OK(onecat_event_sync(e1));
    CHECK_OK(onecat_event_elapsed_us(e0, e1, &us_prn));
    std::printf(
        "[PERF] 512K L20 Top-512 (131K local) M=%2d: unpruned=%5.1f us vs "
        "blk_max_pruned=%5.1f us (%.2fx)\n",
        m, us_ref / 50.0f, us_prn / 50.0f, us_ref / std::max(us_prn, 0.1f));
  }
  onecat_event_destroy(e0);
  onecat_event_destroy(e1);

  // Also verify 1M-cap stride (score_stride=328,704, blk_max_stride=41,088 > 32,768)
  // for BOTH exact 1M pruned path (n_local=262,144 -> 32,768 blks) AND skewed
  // overflow fallback (n_local=270,336 > 262,144 -> in-kernel exact streaming).
  for (int n_local_1m : {262144, 270336}) {
    constexpr int kR1 = 6;
    constexpr int kS1 = 328704;
    constexpr int kB1 = kS1 / 8;  // 41,088
    const int owned1 = n_local_1m / kPageComp;
    std::vector<half> sc1(static_cast<size_t>(kR1) * kS1, f32_to_h(-INFINITY));
    std::vector<half> bm1(static_cast<size_t>(kR1) * kB1, f32_to_h(-INFINITY));
    for (int r = 0; r < kR1; ++r) {
      const bool ties = (r == kR1 - 1);
      for (int b = 0; b < n_local_1m / 8; ++b) {
        float mx = -INFINITY;
        for (int j = 0; j < 8; ++j) {
          const half hv = f32_to_h(ties ? 2.5f : dist(rng));
          sc1[static_cast<size_t>(r) * kS1 + b * 8 + j] = hv;
          mx = std::max(mx, static_cast<float>(h_to_f64(hv)));
        }
        bm1[static_cast<size_t>(r) * kB1 + b] = f32_to_h(mx);
      }
    }
    std::vector<int32_t> t2s1(kR1, 0), pos1(kR1, n_local_1m * 4 - 1);
    std::vector<int32_t> olb1(owned1), ocnt1(1, owned1);
    for (int i = 0; i < owned1; ++i) olb1[i] = i * 4;

    DevBuf dsc1(sess, sc1.size() * 2), dbm1(sess, bm1.size() * 2);
    DevBuf dt2s1(sess, kR1 * 4), dpos1(sess, kR1 * 4);
    DevBuf dolb1(sess, olb1.size() * 4), docnt1(sess, 4);
    DevBuf dref1(sess, static_cast<size_t>(kR1) * kTopk * 8);
    DevBuf dprn1(sess, static_cast<size_t>(kR1) * kTopk * 8);
    CHECK_OK(copy_h2d(dsc1.ptr, sc1, stream));
    CHECK_OK(copy_h2d(dbm1.ptr, bm1, stream));
    CHECK_OK(copy_h2d(dt2s1.ptr, t2s1, stream));
    CHECK_OK(copy_h2d(dpos1.ptr, pos1, stream));
    CHECK_OK(copy_h2d(dolb1.ptr, olb1, stream));
    CHECK_OK(copy_h2d(docnt1.ptr, ocnt1, stream));

    OnecatMlaTopkLocalDesc td1{};
    td1.scores_fp16 = dsc1.ptr;
    td1.token_to_seq = static_cast<const int32_t*>(dt2s1.ptr);
    td1.positions = static_cast<const int32_t*>(dpos1.ptr);
    td1.owned_lb = static_cast<const int32_t*>(dolb1.ptr);
    td1.owned_counts = static_cast<const int32_t*>(docnt1.ptr);
    td1.out_pairs_u64 = static_cast<uint64_t*>(dref1.ptr);
    td1.num_rows = kR1;
    td1.score_stride = kS1;
    td1.max_owned_blocks = owned1;
    td1.page_size_comp = kPageComp;
    td1.ratio = 1;
    td1.elem_group_size = 1;
    td1.topk = kTopk;
    CHECK_OK(onecat_attn_mla_index_topk_local(&td1, stream));
    OnecatMlaTopkLocalDesc tp1 = td1;
    tp1.out_pairs_u64 = static_cast<uint64_t*>(dprn1.ptr);
    CHECK_OK(onecat_attn_mla_index_topk_local_pruned(&tp1, dbm1.ptr, kB1,
                                                     stream));
    std::vector<uint64_t> r1(kR1 * kTopk), p1(kR1 * kTopk);
    CHECK_OK(copy_d2h(r1, dref1.ptr, stream));
    CHECK_OK(copy_d2h(p1, dprn1.ptr, stream));
    for (int r = 0; r < kR1; ++r) {
      std::vector<uint32_t> k0(kTopk), k1(kTopk);
      for (int i = 0; i < kTopk; ++i) {
        k0[i] = static_cast<uint32_t>(r1[r * kTopk + i] >> 32);
        k1[i] = static_cast<uint32_t>(p1[r * kTopk + i] >> 32);
      }
      std::sort(k0.begin(), k0.end(), std::greater<uint32_t>());
      std::sort(k1.begin(), k1.end(), std::greater<uint32_t>());
      CHECK_COND(k0 == k1, "1M blk_max-pruned Top-512 exact key multiset");
      if (r < kR1 - 1) {
        const uint32_t piv = k0.back();
        std::vector<uint64_t> gt0, gt1;
        for (int i = 0; i < kTopk; ++i) {
          if ((r1[r * kTopk + i] >> 32) > piv) gt0.push_back(r1[r * kTopk + i]);
          if ((p1[r * kTopk + i] >> 32) > piv) gt1.push_back(p1[r * kTopk + i]);
        }
        std::sort(gt0.begin(), gt0.end());
        std::sort(gt1.begin(), gt1.end());
        CHECK_COND(gt0 == gt1, "1M blk_max-pruned Top-512 exact >pivot IDs");
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA devices available for test_tp8_bridge8_pruned\n");
    return 1;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  test_mla_topk_pruned_512k(sess, stream);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);

  test_tp8_dual_island_and_i288_suite(dev_count);

  if (g_failures == 0) {
    std::printf("\n[ALL PASSED] test_tp8_bridge8_pruned (0 failures)\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAILED] test_tp8_bridge8_pruned (%d failures)\n",
               g_failures);
  return 1;
}
