// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Real-Silicon SM70 1-GPU & 8-GPU Precision, CUDA-Graph
// Replay & Latency Suite for Wave-10c TP8-Sharded & Coalesced Kernels:
//   T1 (1-GPU): onecat_dense_fp8_qpn8_chain2_m8 (32-col coalesced wo_a->wo_b)
//   T2 (1-GPU): onecat_spec_draft_attn_invrope_fp16 (40-CTA split-head H=8)
//   T3 (1-GPU): onecat_spec_markov_multi_step_bf16 (__ldcs + prefetch B=1)
//   T4 (8-GPU): onecat_dense_fp8_qpn8_qkv_chain_sharded_m8 (idx=0/1, M=1,6,8)
//   T5 (8-GPU): onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8 (E=384/128)
//   T6 (8-GPU): onecat_dense_fp8_qpn8_sharded_ag_m8 (main_proj 5120x15360)
//   T7 (8-GPU): onecat_dense_fp16_compressor_sharded_m8 (fused ratio-2 compressor)
//   T8 (8-GPU): onecat_comm_ll_ar_mhc_transition_fp32 M=6 vs M=10 benchmark
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_failures{0};

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      g_failures.fetch_add(1);                                         \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_CU(expr)                                                     \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                         \
      g_failures.fetch_add(1);                                             \
      return false;                                                        \
    }                                                                      \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      g_failures.fetch_add(1);                                               \
      return false;                                                          \
    }                                                                        \
  } while (0)

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed)
      : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  inline uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
  }
  inline float uniform(float lo, float hi) {
    const double u =
        static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

inline uint8_t rand_fp8_byte(XorShift64& rng) {
  const uint64_t r = rng.next();
  const uint8_t sign = static_cast<uint8_t>((r & 1u) << 7);
  const uint8_t exp = static_cast<uint8_t>(3u + ((r >> 1) % 7u));
  const uint8_t man = static_cast<uint8_t>((r >> 8) & 7u);
  return static_cast<uint8_t>(sign | (exp << 3) | man);
}

// The test fills and clears device buffers with cudaMemcpy / cudaMemset on the legacy
// default stream; a memset or a pageable upload can return before the device has executed it.
// The session compute stream is non-blocking and does not wait for the default stream, so a
// kernel launched on it can run before such a write lands: it reads stale input or has its
// output overwritten. Called before every library call that follows default-stream writes.
cudaError_t drain_default_stream() { return cudaDeviceSynchronize(); }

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
    bytes = n;
    return cudaMalloc(&ptr, n ? n : 16) == cudaSuccess;
  }
  bool zero() { return cudaMemset(ptr, 0, bytes ? bytes : 16) == cudaSuccess; }
};

struct SpinBarrier {
  int total;
  std::mutex mu;
  std::condition_variable cv;
  int arrived = 0;
  int gen = 0;
  explicit SpinBarrier(int n) : total(n) {}
  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    const int g = gen;
    if (++arrived == total) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&]() { return gen != g; });
    }
  }
};

float max_abs_diff_fp16(const std::vector<half>& a,
                        const std::vector<half>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(__half2float(a[i]) - __half2float(b[i])));
  }
  return m;
}

float max_abs_diff_f32(const std::vector<float>& a,
                       const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

// ============================================================================
// T1 (1-GPU): 32-Col Coalesced wo_a -> wo_b Chain (M=1,6,8 + 10x Graph Replay)
// ============================================================================
bool test_t1_wo_ab_coal32(OnecatSession sess, OnecatStream stream) {
  constexpr int K1 = 4096;
  constexpr int N1 = 512;
  constexpr int N2 = 5120;
  constexpr int BN = 128;
  constexpr int BK = 128;
  XorShift64 rng(0x10C1ull);

  std::vector<uint8_t> h_w1(static_cast<size_t>(N1) * K1);
  std::vector<uint8_t> h_w2(static_cast<size_t>(N2) * N1);
  std::vector<float> h_s1(static_cast<size_t>(N1 / BN) * (K1 / BK));
  std::vector<float> h_s2(static_cast<size_t>(N2 / BN) * (N1 / BK));
  for (auto& v : h_w1) v = rand_fp8_byte(rng);
  for (auto& v : h_w2) v = rand_fp8_byte(rng);
  for (auto& v : h_s1) v = rng.uniform(0.01f, 0.03f);
  for (auto& v : h_s2) v = rng.uniform(0.01f, 0.03f);

  DevBuf d_w1_raw, d_w1_qpn, d_s1, d_w2_raw, d_w2_qpn, d_s2;
  DevBuf d_x, d_mid_ref, d_out_ref, d_mid_got, d_out_got, d_ws;
  CHECK_COND(d_w1_raw.alloc(h_w1.size()) && d_w1_qpn.alloc(h_w1.size()) &&
                 d_s1.alloc(h_s1.size() * 4) && d_w2_raw.alloc(h_w2.size()) &&
                 d_w2_qpn.alloc(h_w2.size()) && d_s2.alloc(h_s2.size() * 4) &&
                 d_x.alloc(8u * K1 * 2) && d_mid_ref.alloc(8u * N1 * 2) &&
                 d_out_ref.alloc(8u * N2 * 2) &&
                 d_mid_got.alloc(8u * N1 * 2) &&
                 d_out_got.alloc(8u * N2 * 2) &&
                 d_ws.alloc(8u * 1024u * 1024u),
             "T1 alloc");
  CHECK_CU(cudaMemcpy(d_w1_raw.ptr, h_w1.data(), h_w1.size(),
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_s1.ptr, h_s1.data(), h_s1.size() * 4,
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w2_raw.ptr, h_w2.data(), h_w2.size(),
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_s2.ptr, h_s2.data(), h_s2.size() * 4,
                      cudaMemcpyHostToDevice));
  CHECK_CU(drain_default_stream());
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w1_raw.ptr, d_w1_qpn.ptr, 1, N1, K1,
                                       stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w2_raw.ptr, d_w2_qpn.ptr, 1, N2, N1,
                                       stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int m : {1, 6, 8}) {
    std::vector<half> h_x(static_cast<size_t>(m) * K1);
    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_CU(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * 2,
                        cudaMemcpyHostToDevice));

    auto run_ref = [&]() -> bool {
      const void* c1[1] = {d_w1_qpn.ptr};
      const void* s1[1] = {d_s1.ptr};
      const int32_t n1[1] = {N1};
      void* o1[1] = {d_mid_ref.ptr};
      OnecatDenseLinearExDesc l1{};
      l1.a_fp16 = d_x.ptr;
      l1.w_codes = c1;
      l1.w_scales = s1;
      l1.w_n_list = n1;
      l1.out_n_list = n1;
      l1.outputs = o1;
      l1.workspace = d_ws.ptr;
      l1.workspace_bytes = d_ws.bytes;
      l1.m = m;
      l1.k = K1;
      l1.num_weights = 1;
      l1.num_outs = 1;
      l1.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      l1.layout = ONECAT_LAYOUT_FP8_QPN8;
      l1.block_n = BN;
      l1.block_k = BK;
      CHECK_OK(onecat_dense_linear_ex(sess, &l1, stream));

      const void* c2[1] = {d_w2_qpn.ptr};
      const void* s2[1] = {d_s2.ptr};
      const int32_t n2[1] = {N2};
      void* o2[1] = {d_out_ref.ptr};
      OnecatDenseLinearExDesc l2 = l1;
      l2.a_fp16 = d_mid_ref.ptr;
      l2.w_codes = c2;
      l2.w_scales = s2;
      l2.w_n_list = n2;
      l2.out_n_list = n2;
      l2.outputs = o2;
      l2.k = N1;
      CHECK_OK(onecat_dense_linear_ex(sess, &l2, stream));
      return true;
    };

    auto run_got = [&]() -> bool {
      CHECK_OK(onecat_dense_fp8_qpn8_chain2_m8(
          sess, d_x.ptr, d_w1_qpn.ptr, static_cast<const float*>(d_s1.ptr),
          d_w2_qpn.ptr, static_cast<const float*>(d_s2.ptr), d_mid_got.ptr,
          d_out_got.ptr, static_cast<float*>(d_ws.ptr), d_ws.bytes, m, K1, N1,
          N2, BN, BK, stream));
      return true;
    };

    CHECK_CU(drain_default_stream());
    if (!run_got()) return false;
    CHECK_OK(onecat_stream_sync(stream));
    OnecatGraphCache gc = nullptr;
    CHECK_OK(onecat_graph_cache_create(sess, &gc));
    CHECK_OK(onecat_graph_begin_capture(gc, stream));
    if (!run_got()) return false;
    CHECK_OK(onecat_graph_end_capture(gc, 1u, stream));
    for (int r = 0; r < 9; ++r) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, h_x.data(), h_x.size() * 2, stream));
    CHECK_OK(onecat_stream_sync(stream));
    if (!run_ref()) return false;
    CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<half> o_ref(static_cast<size_t>(m) * N2);
    std::vector<half> o_got(static_cast<size_t>(m) * N2);
    CHECK_CU(cudaMemcpy(o_ref.data(), d_out_ref.ptr, o_ref.size() * 2,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(o_got.data(), d_out_got.ptr, o_got.size() * 2,
                        cudaMemcpyDeviceToHost));
    const float err = max_abs_diff_fp16(o_ref, o_got);
    std::printf("[T1 wo_a->wo_b coal32 M=%d] max_err=%.2e\n", m, err);
    CHECK_COND(err < 2e-2f, "T1 wo_a->wo_b coal32 parity");

    if (m == 6) {
      OnecatEvent e0 = nullptr, e1 = nullptr;
      CHECK_OK(onecat_event_create(sess, true, &e0));
      CHECK_OK(onecat_event_create(sess, true, &e1));
      for (int i = 0; i < 20; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e0, stream));
      for (int i = 0; i < 200; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e1, stream));
      CHECK_OK(onecat_event_sync(e1));
      float us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(e0, e1, &us));
      std::printf("  [BENCH T1 wo_a->wo_b coal32 M=6] %.2f us/L\n", us / 200.0f);
      onecat_event_destroy(e0);
      onecat_event_destroy(e1);
    }
    onecat_graph_cache_destroy(gc);
  }
  return true;
}

// ============================================================================
// T2 (1-GPU): 40-CTA Split-Head DSpark5 Draft Attention (B=1,2 M=5 H=8 D=512)
// ============================================================================
bool test_t2_dspark_draft_attn(OnecatSession sess, OnecatStream stream) {
  constexpr int H = 8;
  constexpr int D = 512;
  constexpr int RING = 256;
  constexpr int BLK = 5;
  constexpr int MAX_POS = 1024;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  XorShift64 rng(0x10C2ull);

  std::vector<float> h_cs(static_cast<size_t>(MAX_POS) * 64);
  for (int p = 0; p < MAX_POS; ++p) {
    for (int i = 0; i < 32; ++i) {
      const float ang = static_cast<float>(p) * std::pow(10000.0f, -2.0f * i / 64.0f);
      h_cs[static_cast<size_t>(p) * 64 + i] = std::cos(ang);
      h_cs[static_cast<size_t>(p) * 64 + 32 + i] = std::sin(ang);
    }
  }
  std::vector<float> h_sink(H);
  for (auto& v : h_sink) v = rng.uniform(-1.5f, 1.5f);

  DevBuf d_cs, d_sink, d_ring, d_q, d_qkv, d_slots, d_anc, d_out;
  CHECK_COND(d_cs.alloc(h_cs.size() * 4) && d_sink.alloc(H * 4) &&
                 d_ring.alloc(3u * RING * D * 2) &&
                 d_q.alloc(3u * BLK * H * D * 2) &&
                 d_qkv.alloc(3u * BLK * D * 2) && d_slots.alloc(16) &&
                 d_anc.alloc(16) && d_out.alloc(3u * BLK * H * D * 2),
             "T2 alloc");
  CHECK_CU(cudaMemcpy(d_cs.ptr, h_cs.data(), h_cs.size() * 4,
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_sink.ptr, h_sink.data(), H * 4, cudaMemcpyHostToDevice));

  std::vector<half> h_ring(3u * RING * D);
  for (auto& v : h_ring) v = __float2half_rn(rng.uniform(-0.6f, 0.6f));
  CHECK_CU(cudaMemcpy(d_ring.ptr, h_ring.data(), h_ring.size() * 2,
                      cudaMemcpyHostToDevice));

  for (int B : {1, 2}) {
    const int tot = B * BLK;
    std::vector<half> h_q(static_cast<size_t>(tot) * H * D);
    std::vector<half> h_qkv(static_cast<size_t>(tot) * D);
    for (auto& v : h_q) v = __float2half_rn(rng.uniform(-0.7f, 0.7f));
    for (auto& v : h_qkv) v = __float2half_rn(rng.uniform(-0.7f, 0.7f));
    std::vector<int32_t> h_slots(B), h_anc(B);
    for (int s = 0; s < B; ++s) {
      h_slots[s] = s;
      h_anc[s] = 300 + s * 37;
    }
    CHECK_CU(cudaMemcpy(d_q.ptr, h_q.data(), h_q.size() * 2,
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_qkv.ptr, h_qkv.data(), h_qkv.size() * 2,
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_slots.ptr, h_slots.data(), B * 4,
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_anc.ptr, h_anc.data(), B * 4, cudaMemcpyHostToDevice));

    OnecatSpecDraftAttnDesc desc{};
    desc.q_fp16 = d_q.ptr;
    desc.ring_fp16 = d_ring.ptr;
    desc.query_kv_fp16 = d_qkv.ptr;
    desc.state_slots = static_cast<const int32_t*>(d_slots.ptr);
    desc.anchor_positions = static_cast<const int32_t*>(d_anc.ptr);
    desc.attn_sink_fp32 = static_cast<const float*>(d_sink.ptr);
    desc.cos_sin_cache = static_cast<const float*>(d_cs.ptr);
    desc.out_fp16 = d_out.ptr;
    desc.num_seqs = B;
    desc.block_size = BLK;
    desc.ring_len = RING;
    desc.num_q_heads = H;
    desc.head_dim = D;
    desc.max_position = MAX_POS;
    desc.softmax_scale = scale;

    CHECK_CU(drain_default_stream());
    CHECK_OK(onecat_spec_draft_attn_invrope_fp16(sess, &desc, stream));
    CHECK_OK(onecat_stream_sync(stream));
    OnecatGraphCache gc = nullptr;
    CHECK_OK(onecat_graph_cache_create(sess, &gc));
    CHECK_OK(onecat_graph_begin_capture(gc, stream));
    CHECK_OK(onecat_spec_draft_attn_invrope_fp16(sess, &desc, stream));
    CHECK_OK(onecat_graph_end_capture(gc, 1u, stream));
    for (int r = 0; r < 9; ++r) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    for (auto& v : h_q) v = __float2half_rn(rng.uniform(-0.7f, 0.7f));
    CHECK_OK(onecat_memcpy_h2d_async(d_q.ptr, h_q.data(), h_q.size() * 2, stream));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_OK(onecat_graph_launch(gc, 1u, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<half> h_got(static_cast<size_t>(tot) * H * D);
    CHECK_CU(cudaMemcpy(h_got.data(), d_out.ptr, h_got.size() * 2,
                        cudaMemcpyDeviceToHost));

    // Exact FP64 CPU reference.
    float max_err = 0.0f;
    for (int tok = 0; tok < tot; ++tok) {
      const int seq = tok / BLK;
      const int q_pos = h_anc[seq] + (tok % BLK);
      for (int h = 0; h < H; ++h) {
        const half* qp = &h_q[(static_cast<size_t>(tok) * H + h) * D];
        std::vector<double> scores(128 + BLK);
        double mg = h_sink[h];
        for (int key = 0; key < 128 + BLK; ++key) {
          const half* kp =
              (key < 128)
                  ? &h_ring[(static_cast<size_t>(h_slots[seq]) * RING +
                             ((h_anc[seq] - 128 + key) % RING)) *
                            D]
                  : &h_qkv[(static_cast<size_t>(seq) * BLK + (key - 128)) * D];
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(__half2float(qp[d])) *
                   static_cast<double>(__half2float(kp[d]));
          }
          scores[key] = dot * scale;
          mg = std::max(mg, scores[key]);
        }
        double denom = std::exp(static_cast<double>(h_sink[h]) - mg);
        std::vector<double> out(D, 0.0);
        for (int key = 0; key < 128 + BLK; ++key) {
          const double w = std::exp(scores[key] - mg);
          denom += w;
          const half* kp =
              (key < 128)
                  ? &h_ring[(static_cast<size_t>(h_slots[seq]) * RING +
                             ((h_anc[seq] - 128 + key) % RING)) *
                            D]
                  : &h_qkv[(static_cast<size_t>(seq) * BLK + (key - 128)) * D];
          for (int d = 0; d < D; ++d) {
            out[d] += w * static_cast<double>(__half2float(kp[d]));
          }
        }
        std::vector<float> of(D);
        for (int d = 0; d < D; ++d) of[d] = static_cast<float>(out[d] / denom);
        const int rp = std::min(std::max(q_pos, 0), MAX_POS - 1);
        for (int pair = 0; pair < 32; ++pair) {
          const float cv = h_cs[static_cast<size_t>(rp) * 64 + pair];
          const float sv = -h_cs[static_cast<size_t>(rp) * 64 + 32 + pair];
          const float a = __half2float(__float2half_rn(of[448 + pair * 2]));
          const float b = __half2float(__float2half_rn(of[448 + pair * 2 + 1]));
          of[448 + pair * 2] = a * cv - b * sv;
          of[448 + pair * 2 + 1] = a * sv + b * cv;
        }
        const half* gp = &h_got[(static_cast<size_t>(tok) * H + h) * D];
        for (int d = 0; d < D; ++d) {
          max_err = std::max(max_err, std::fabs(of[d] - __half2float(gp[d])));
        }
      }
    }
    std::printf("[T2 DraftAttn split-head B=%d H=8] max_err=%.2e\n", B, max_err);
    CHECK_COND(max_err < 2e-3f, "T2 draft attn parity");

    if (B == 1) {
      OnecatEvent e0 = nullptr, e1 = nullptr;
      CHECK_OK(onecat_event_create(sess, true, &e0));
      CHECK_OK(onecat_event_create(sess, true, &e1));
      for (int i = 0; i < 20; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e0, stream));
      for (int i = 0; i < 200; ++i) CHECK_OK(onecat_graph_launch(gc, 1u, stream));
      CHECK_OK(onecat_event_record(e1, stream));
      CHECK_OK(onecat_event_sync(e1));
      float us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(e0, e1, &us));
      std::printf("  [BENCH T2 DraftAttn split-head B=1] %.2f us/L\n",
                  us / 200.0f);
      onecat_event_destroy(e0);
      onecat_event_destroy(e1);
    }
    onecat_graph_cache_destroy(gc);
  }
  return true;
}

// ============================================================================
// T3 (1-GPU): 5-Step Markov __ldcs + Prefetch (B=1, local_v=20480, rank=256)
// ============================================================================
bool test_t3_markov_5step(OnecatSession sess, OnecatStream stream) {
  constexpr int LV = 20480;
  constexpr int RD = 256;
  constexpr int BLK = 5;
  XorShift64 rng(0x10C3ull);

  std::vector<half> h_base(static_cast<size_t>(BLK) * LV);
  std::vector<half> h_emb(static_cast<size_t>(LV) * RD);
  std::vector<__nv_bfloat16> h_head(static_cast<size_t>(LV) * RD);
  for (auto& v : h_base) v = __float2half_rn(rng.uniform(-2.0f, 2.0f));
  for (auto& v : h_emb) v = __float2half_rn(rng.uniform(-0.25f, 0.25f));
  for (auto& v : h_head) v = __float2bfloat16(rng.uniform(-0.25f, 0.25f));

  const int32_t anchor_tok = 777;
  DevBuf d_base, d_emb, d_head, d_prev, d_out, d_ws;
  CHECK_COND(d_base.alloc(h_base.size() * 2) &&
                 d_emb.alloc(h_emb.size() * 2) &&
                 d_head.alloc(h_head.size() * 2) && d_prev.alloc(16) &&
                 d_out.alloc(BLK * 4) && d_ws.alloc(16u * 1024u) && d_ws.zero(),
             "T3 alloc");
  CHECK_CU(cudaMemcpy(d_base.ptr, h_base.data(), h_base.size() * 2,
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_emb.ptr, h_emb.data(), h_emb.size() * 2,
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_head.ptr, h_head.data(), h_head.size() * 2,
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_prev.ptr, &anchor_tok, 4, cudaMemcpyHostToDevice));

  OnecatSpecMarkovDesc md{};
  md.base_logits_fp16 = d_base.ptr;
  md.markov_embed_fp16 = d_emb.ptr;
  md.markov_head_bf16 = d_head.ptr;
  md.prev_or_anchor_tokens = static_cast<const int32_t*>(d_prev.ptr);
  md.prev_tokens_inout = static_cast<int32_t*>(d_prev.ptr);
  md.draft_out = static_cast<int32_t*>(d_out.ptr);
  md.workspace = d_ws.ptr;
  md.workspace_bytes = d_ws.bytes;
  md.num_seqs = 1;
  md.tp_size = 1;
  md.block_size = BLK;
  md.local_vocab = LV;
  md.full_vocab = LV;
  md.vocab_start = 0;
  md.rank_dim = RD;

  CHECK_CU(drain_default_stream());
  CHECK_OK(onecat_spec_markov_multi_step_bf16(&md, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<int32_t> got_toks(BLK);
  CHECK_CU(cudaMemcpy(got_toks.data(), d_out.ptr, BLK * 4,
                      cudaMemcpyDeviceToHost));

  int32_t prev = anchor_tok;
  for (int st = 0; st < BLK; ++st) {
    float best_v = -INFINITY;
    int32_t best_id = 0;
    const half* ep = &h_emb[static_cast<size_t>(prev) * RD];
    for (int v = 0; v < LV; ++v) {
      float acc = __half2float(h_base[static_cast<size_t>(st) * LV + v]);
      const __nv_bfloat16* hp = &h_head[static_cast<size_t>(v) * RD];
      for (int d = 0; d < RD; ++d) {
        acc += __half2float(ep[d]) * __bfloat162float(hp[d]);
      }
      if (acc > best_v) {
        best_v = acc;
        best_id = v;
      }
    }
    CHECK_COND(got_toks[st] == best_id, "T3 markov 5-step exact argmax");
    prev = best_id;
  }

  OnecatEvent e0 = nullptr, e1 = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &e0));
  CHECK_OK(onecat_event_create(sess, true, &e1));
  for (int i = 0; i < 10; ++i) {
    CHECK_CU(cudaMemcpyAsync(d_prev.ptr, &anchor_tok, 4, cudaMemcpyHostToDevice,
                             nullptr));
    CHECK_OK(onecat_spec_markov_multi_step_bf16(&md, stream));
  }
  CHECK_OK(onecat_stream_sync(stream));
  CHECK_OK(onecat_event_record(e0, stream));
  for (int i = 0; i < 100; ++i) {
    CHECK_OK(onecat_spec_markov_multi_step_bf16(&md, stream));
  }
  CHECK_OK(onecat_event_record(e1, stream));
  CHECK_OK(onecat_event_sync(e1));
  float us = 0.0f;
  CHECK_OK(onecat_event_elapsed_us(e0, e1, &us));
  std::printf("[T3 Markov 5-step B=1 LV=20480] exact=PASS bench=%.2f us\n",
              us / 100.0f);
  onecat_event_destroy(e0);
  onecat_event_destroy(e1);
  return true;
}

// ============================================================================
// 8-GPU Real-Silicon Suite (T4..T8)
// ============================================================================
bool run_8gpu_suite() {
  constexpr int TP = 8;
  OnecatSession sess[TP]{};
  OnecatStream stream[TP]{};
  OnecatComm comm[TP]{};
  for (int r = 0; r < TP; ++r) {
    CHECK_OK(onecat_session_create(r, &sess[r]));
    stream[r] = onecat_session_compute_stream(sess[r]);
  }
  CHECK_OK(onecat_comm_create_local_p2p(sess, TP, comm));
  for (int r = 0; r < TP; ++r) {
    CHECK_COND(onecat_comm_has_nvlink_p2p(comm[r]), "8-GPU NVLink P2P enabled");
  }

  // Preload all TP8 kernels on all 8 GPUs before lockstep execution.
  for (int r = 0; r < TP; ++r) {
    CHECK_OK(onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
        sess[r], comm[r], nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, 0, 128, 128, 1e-20f, stream[r]));
    OnecatMoeRouterSqrtSpDesc rt0{};
    rt0.num_tokens = 0;
    CHECK_OK(onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
        sess[r], comm[r], &rt0, nullptr, nullptr, nullptr, nullptr, 0, 288,
        128, 128, 10.0f, nullptr, nullptr, nullptr, stream[r]));
    OnecatHcTransitionDesc hc0{};
    hc0.num_tokens = 0;
    CHECK_OK(onecat_comm_ll_ar_mhc_transition_fp32(comm[r], &hc0, stream[r]));
    CHECK_OK(onecat_stream_sync(stream[r]));
  }

  // Shared deterministic host inputs for T4, T5, T6, T7.
  XorShift64 rng(0x8888ull);
  constexpr int BN = 128;
  constexpr int BK = 128;

  // --- T4: TP8 QKV Chain (with & without idx, M=1,6,8) ---
  {
    std::vector<uint8_t> h_wqa(1280u * 5120u), h_wkv(512u * 5120u),
        h_wqb(4096u * 1280u), h_idx(1024u * 1280u);
    std::vector<float> h_sqa((1280u / BN) * (5120u / BK)),
        h_skv((512u / BN) * (5120u / BK)),
        h_sqb((4096u / BN) * (1280u / BK)),
        h_sidx((1024u / BN) * (1280u / BK));
    std::vector<half> h_qnw(1280), h_x(8u * 5120u), h_x2(8u * 5120u);
    for (auto& v : h_wqa) v = rand_fp8_byte(rng);
    for (auto& v : h_wkv) v = rand_fp8_byte(rng);
    for (auto& v : h_wqb) v = rand_fp8_byte(rng);
    for (auto& v : h_idx) v = rand_fp8_byte(rng);
    for (auto& v : h_sqa) v = rng.uniform(0.01f, 0.03f);
    for (auto& v : h_skv) v = rng.uniform(0.01f, 0.03f);
    for (auto& v : h_sqb) v = rng.uniform(0.01f, 0.03f);
    for (auto& v : h_sidx) v = rng.uniform(0.01f, 0.03f);
    for (auto& v : h_qnw) v = __float2half_rn(rng.uniform(0.5f, 1.5f));
    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    for (auto& v : h_x2) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));

    SpinBarrier bar(TP);
    std::atomic<bool> ok{true};
    std::thread th[TP];
    for (int r = 0; r < TP; ++r) {
      th[r] = std::thread([&, r]() {
        if (cudaSetDevice(r) != cudaSuccess) { ok = false; return; }
        DevBuf dwqa_r, dwqa, dsqa, dwkv_r, dwkv, dskv, dwqb_r, dwqb, dsqb,
            didx_r, didx, dsidx, dqnw, dx, dql_ref, dkvl_ref, dq_ref, di_ref,
            dql, dkvl, dq, di, dws;
        bool alloc_ok =
            dwqa_r.alloc(h_wqa.size()) && dwqa.alloc(h_wqa.size()) &&
            dsqa.alloc(h_sqa.size() * 4) && dwkv_r.alloc(h_wkv.size()) &&
            dwkv.alloc(h_wkv.size()) && dskv.alloc(h_skv.size() * 4) &&
            dwqb_r.alloc(h_wqb.size()) && dwqb.alloc(h_wqb.size()) &&
            dsqb.alloc(h_sqb.size() * 4) && didx_r.alloc(h_idx.size()) &&
            didx.alloc(h_idx.size()) && dsidx.alloc(h_sidx.size() * 4) &&
            dqnw.alloc(1280 * 2) && dx.alloc(8u * 5120 * 2) &&
            dql_ref.alloc(8u * 1280 * 2) && dkvl_ref.alloc(8u * 512 * 2) &&
            dq_ref.alloc(8u * 4096 * 2) && di_ref.alloc(8u * 1024 * 2) &&
            dql.alloc(8u * 1280 * 2) && dkvl.alloc(8u * 512 * 2) &&
            dq.alloc(8u * 4096 * 2) && di.alloc(8u * 1024 * 2) &&
            dws.alloc(8u * 1024u * 1024u);
        if (!alloc_ok) { ok = false; return; }
        cudaMemcpy(dwqa_r.ptr, h_wqa.data(), h_wqa.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsqa.ptr, h_sqa.data(), h_sqa.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwkv_r.ptr, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dskv.ptr, h_skv.data(), h_skv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwqb_r.ptr, h_wqb.data(), h_wqb.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsqb.ptr, h_sqb.data(), h_sqb.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(didx_r.ptr, h_idx.data(), h_idx.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsidx.ptr, h_sidx.data(), h_sidx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dqnw.ptr, h_qnw.data(), 1280 * 2, cudaMemcpyHostToDevice);
        drain_default_stream();
        onecat_moe_fp8_qpn8_prepack(dwqa_r.ptr, dwqa.ptr, 1, 1280, 5120, stream[r]);
        onecat_moe_fp8_qpn8_prepack(dwkv_r.ptr, dwkv.ptr, 1, 512, 5120, stream[r]);
        onecat_moe_fp8_qpn8_prepack(dwqb_r.ptr, dwqb.ptr, 1, 4096, 1280, stream[r]);
        onecat_moe_fp8_qpn8_prepack(didx_r.ptr, didx.ptr, 1, 1024, 1280, stream[r]);
        onecat_stream_sync(stream[r]);

        for (int has_idx : {0, 1}) {
          for (int m : {1, 6, 8}) {
            cudaMemcpy(dx.ptr, h_x.data(), static_cast<size_t>(m) * 5120 * 2,
                       cudaMemcpyHostToDevice);
            drain_default_stream();
            bar.wait();
            auto run_tp8 = [&]() -> OnecatStatus {
              return onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
                  sess[r], comm[r], dx.ptr, dwqa.ptr,
                  static_cast<const float*>(dsqa.ptr), dwkv.ptr,
                  static_cast<const float*>(dskv.ptr), dqnw.ptr, dwqb.ptr,
                  static_cast<const float*>(dsqb.ptr),
                  has_idx ? didx.ptr : nullptr,
                  has_idx ? static_cast<const float*>(dsidx.ptr) : nullptr,
                  dql.ptr, dkvl.ptr, dq.ptr, has_idx ? di.ptr : nullptr,
                  static_cast<float*>(dws.ptr), dws.bytes, m, BN, BK, 1e-20f,
                  stream[r]);
            };
            if (run_tp8() != ONECAT_OK) { ok = false; return; }
            onecat_stream_sync(stream[r]);
            bar.wait();

            OnecatGraphCache gc = nullptr;
            onecat_graph_cache_create(sess[r], &gc);
            onecat_graph_begin_capture(gc, stream[r]);
            run_tp8();
            onecat_graph_end_capture(gc, 1u, stream[r]);
            bar.wait();
            for (int rep = 0; rep < 9; ++rep) {
              onecat_graph_launch(gc, 1u, stream[r]);
            }
            onecat_stream_sync(stream[r]);
            bar.wait();

            // Mutate input and replay!
            onecat_memcpy_h2d_async(dx.ptr, h_x2.data(),
                                    static_cast<size_t>(m) * 5120 * 2,
                                    stream[r]);
            onecat_stream_sync(stream[r]);
            onecat_dense_fp8_qpn8_qkv_chain_m8(
                sess[r], dx.ptr, dwqa.ptr, static_cast<const float*>(dsqa.ptr),
                dwkv.ptr, static_cast<const float*>(dskv.ptr), dqnw.ptr,
                dwqb.ptr, static_cast<const float*>(dsqb.ptr),
                has_idx ? didx.ptr : nullptr,
                has_idx ? static_cast<const float*>(dsidx.ptr) : nullptr,
                dql_ref.ptr, dkvl_ref.ptr, dq_ref.ptr,
                has_idx ? di_ref.ptr : nullptr, static_cast<float*>(dws.ptr),
                dws.bytes, m, BN, BK, 1e-20f, stream[r]);
            onecat_stream_sync(stream[r]);
            bar.wait();
            onecat_graph_launch(gc, 1u, stream[r]);
            onecat_stream_sync(stream[r]);

            std::vector<half> qr(m * 4096), qg(m * 4096), kr(m * 512),
                kg(m * 512), ir(m * 1024), ig(m * 1024);
            cudaMemcpy(qr.data(), dq_ref.ptr, qr.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(qg.data(), dq.ptr, qg.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(kr.data(), dkvl_ref.ptr, kr.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(kg.data(), dkvl.ptr, kg.size() * 2, cudaMemcpyDeviceToHost);
            float e_q = max_abs_diff_fp16(qr, qg);
            float e_kv = max_abs_diff_fp16(kr, kg);
            float e_i = 0.0f;
            if (has_idx) {
              cudaMemcpy(ir.data(), di_ref.ptr, ir.size() * 2, cudaMemcpyDeviceToHost);
              cudaMemcpy(ig.data(), di.ptr, ig.size() * 2, cudaMemcpyDeviceToHost);
              e_i = max_abs_diff_fp16(ir, ig);
            }
            if (e_q >= 2e-2f || e_kv >= 5e-3f || e_i >= 2e-2f) {
              int bad_row = -1, bad_col = -1;
              float vr = 0.0f, vg = 0.0f;
              for (int rr = 0; rr < m && bad_row < 0; ++rr) {
                for (int cc = 0; cc < 512; ++cc) {
                  float a = __half2float(kr[rr * 512 + cc]);
                  float b = __half2float(kg[rr * 512 + cc]);
                  if (std::fabs(a - b) > 0.05f) {
                    bad_row = rr;
                    bad_col = cc;
                    vr = a;
                    vg = b;
                    break;
                  }
                }
              }
              std::fprintf(
                  stderr,
                  "[FAIL T4 r=%d idx=%d M=%d] eq=%.2e ekv=%.2e ei=%.2e "
                  "first_kv=(row=%d col=%d src_rk=%d ref=%.4f got=%.4f)\n",
                  r, has_idx, m, e_q, e_kv, e_i, bad_row, bad_col,
                  (bad_col >= 0 ? bad_col / 64 : -1), vr, vg);
              ok = false;
            }
            if (r == 0) {
              std::printf("[T4 QKV TP8 idx=%d M=%d] q_err=%.2e kv_err=%.2e idx_err=%.2e\n",
                          has_idx, m, e_q, e_kv, e_i);
            }
            if (m == 6) {
              bar.wait();
              OnecatEvent e0 = nullptr, e1 = nullptr;
              onecat_event_create(sess[r], true, &e0);
              onecat_event_create(sess[r], true, &e1);
              for (int i = 0; i < 20; ++i) onecat_graph_launch(gc, 1u, stream[r]);
              onecat_stream_sync(stream[r]);
              bar.wait();
              onecat_event_record(e0, stream[r]);
              for (int i = 0; i < 200; ++i) onecat_graph_launch(gc, 1u, stream[r]);
              onecat_event_record(e1, stream[r]);
              onecat_event_sync(e1);
              float us_tp8 = 0.0f;
              onecat_event_elapsed_us(e0, e1, &us_tp8);
              if (r == 0) {
                OnecatGraphCache gc_ref = nullptr;
                onecat_graph_cache_create(sess[0], &gc_ref);
                onecat_graph_begin_capture(gc_ref, stream[0]);
                onecat_dense_fp8_qpn8_qkv_chain_m8(
                    sess[0], dx.ptr, dwqa.ptr,
                    static_cast<const float*>(dsqa.ptr), dwkv.ptr,
                    static_cast<const float*>(dskv.ptr), dqnw.ptr, dwqb.ptr,
                    static_cast<const float*>(dsqb.ptr),
                    has_idx ? didx.ptr : nullptr,
                    has_idx ? static_cast<const float*>(dsidx.ptr) : nullptr,
                    dql_ref.ptr, dkvl_ref.ptr, dq_ref.ptr,
                    has_idx ? di_ref.ptr : nullptr, static_cast<float*>(dws.ptr),
                    dws.bytes, m, BN, BK, 1e-20f, stream[0]);
                onecat_graph_end_capture(gc_ref, 1u, stream[0]);
                for (int i = 0; i < 20; ++i) onecat_graph_launch(gc_ref, 1u, stream[0]);
                onecat_event_record(e0, stream[0]);
                for (int i = 0; i < 200; ++i) onecat_graph_launch(gc_ref, 1u, stream[0]);
                onecat_event_record(e1, stream[0]);
                onecat_event_sync(e1);
                float us_ref = 0.0f;
                onecat_event_elapsed_us(e0, e1, &us_ref);
                onecat_graph_cache_destroy(gc_ref);
                std::printf("  [BENCH T4 QKV idx=%d M=6] ref=%.2f us vs tp8=%.2f us (save=%.2f us/L)\n",
                            has_idx, us_ref / 200.0f, us_tp8 / 200.0f,
                            (us_ref - us_tp8) / 200.0f);
              }
              onecat_event_destroy(e0);
              onecat_event_destroy(e1);
            }
            onecat_graph_cache_destroy(gc);
            bar.wait();
          }
        }
      });
    }
    for (int r = 0; r < TP; ++r) th[r].join();
    CHECK_COND(ok.load(), "T4 QKV TP8 suite passed");
  }

  // --- T5: TP8 ShGU + Router + TopK + RoutePlan (E=384,K=6 and E=128,K=3) ---
  {
    constexpr int I_SH = 288;
    constexpr int H = 5120;
    for (int cfg = 0; cfg < 2; ++cfg) {
      const int E = (cfg == 0) ? 384 : 128;
      const int K = (cfg == 0) ? 6 : 3;
      std::vector<uint8_t> h_gu(static_cast<size_t>(2 * I_SH) * H);
      std::vector<float> h_sgu(((2 * I_SH + BN - 1) / BN) * (H / BK));
      std::vector<half> h_rw(static_cast<size_t>(E) * H);
      std::vector<float> h_bias(E);
      std::vector<half> h_x(8u * H), h_x2(8u * H);
      for (auto& v : h_gu) v = rand_fp8_byte(rng);
      for (auto& v : h_sgu) v = rng.uniform(0.01f, 0.03f);
      for (auto& v : h_rw) v = __float2half_rn(rng.uniform(-0.3f, 0.3f));
      for (auto& v : h_bias) v = rng.uniform(-0.15f, 0.15f);
      for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));
      for (auto& v : h_x2) v = __float2half_rn(rng.uniform(-0.8f, 0.8f));

      SpinBarrier bar(TP);
      std::atomic<bool> ok{true};
      std::thread th[TP];
      for (int r = 0; r < TP; ++r) {
        th[r] = std::thread([&, r]() {
          if (cudaSetDevice(r) != cudaSuccess) { ok = false; return; }
          DevBuf dgu_r, dgu, dsgu, drw, dbias, dx, dws_sc, dws_sh;
          DevBuf dm_ref, dm_got, di_ref, di_got, dw_ref, dw_got;
          DevBuf dp_ref, dp_got, dg_ref, dg_got, do_ref, do_got;
          const size_t s_cnt = 8u * K;
          bool alloc_ok =
              dgu_r.alloc(h_gu.size()) && dgu.alloc(h_gu.size()) &&
              dsgu.alloc(h_sgu.size() * 4) && drw.alloc(h_rw.size() * 2) &&
              dbias.alloc(E * 4) && dx.alloc(8u * H * 2) &&
              dws_sc.alloc(4u * 1024u * 1024u) &&
              dws_sh.alloc(4u * 1024u * 1024u) &&
              dm_ref.alloc(8u * I_SH * 2) && dm_got.alloc(8u * I_SH * 2) &&
              di_ref.alloc(s_cnt * 4) && di_got.alloc(s_cnt * 4) &&
              dw_ref.alloc(s_cnt * 4) && dw_got.alloc(s_cnt * 4) &&
              dp_ref.alloc(s_cnt * 4) && dp_got.alloc(s_cnt * 4) &&
              dg_ref.alloc(s_cnt * 4) && dg_got.alloc(s_cnt * 4) &&
              do_ref.alloc((s_cnt + 1) * 4) && do_got.alloc((s_cnt + 1) * 4);
          if (!alloc_ok) { ok = false; return; }
          cudaMemcpy(dgu_r.ptr, h_gu.data(), h_gu.size(), cudaMemcpyHostToDevice);
          cudaMemcpy(dsgu.ptr, h_sgu.data(), h_sgu.size() * 4, cudaMemcpyHostToDevice);
          cudaMemcpy(drw.ptr, h_rw.data(), h_rw.size() * 2, cudaMemcpyHostToDevice);
          cudaMemcpy(dbias.ptr, h_bias.data(), E * 4, cudaMemcpyHostToDevice);
          drain_default_stream();
          onecat_moe_fp8_qpn8_prepack(dgu_r.ptr, dgu.ptr, 1, 2 * I_SH, H, stream[r]);
          onecat_stream_sync(stream[r]);

          for (int m : {1, 5, 6, 8}) {
            cudaMemcpy(dx.ptr, h_x.data(), static_cast<size_t>(m) * H * 2,
                       cudaMemcpyHostToDevice);
            drain_default_stream();
            OnecatMoeRouterSqrtSpDesc rt_ref{};
            rt_ref.x_fp16 = dx.ptr;
            rt_ref.w_fp16 = drw.ptr;
            rt_ref.bias_fp32 = static_cast<const float*>(dbias.ptr);
            rt_ref.ws_scores_fp32 = static_cast<float*>(dws_sc.ptr);
            rt_ref.out_ids = static_cast<int32_t*>(di_ref.ptr);
            rt_ref.out_weights = static_cast<float*>(dw_ref.ptr);
            rt_ref.num_tokens = m;
            rt_ref.hidden_size = H;
            rt_ref.num_experts = E;
            rt_ref.top_k = K;
            rt_ref.routed_scaling_factor = 1.5f;
            rt_ref.norm_topk_prob = true;

            OnecatMoeRouterSqrtSpDesc rt_got = rt_ref;
            rt_got.out_ids = static_cast<int32_t*>(di_got.ptr);
            rt_got.out_weights = static_cast<float*>(dw_got.ptr);

            auto run_tp8 = [&]() -> OnecatStatus {
              return onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
                  sess[r], comm[r], &rt_got, dgu.ptr,
                  static_cast<const float*>(dsgu.ptr), dm_got.ptr,
                  static_cast<float*>(dws_sh.ptr), dws_sh.bytes, I_SH, BN, BK,
                  10.0f, static_cast<int32_t*>(dp_got.ptr),
                  static_cast<int32_t*>(dg_got.ptr),
                  static_cast<int32_t*>(do_got.ptr), stream[r]);
            };
            bar.wait();
            if (run_tp8() != ONECAT_OK) { ok = false; return; }
            onecat_stream_sync(stream[r]);
            bar.wait();

            OnecatGraphCache gc = nullptr;
            onecat_graph_cache_create(sess[r], &gc);
            onecat_graph_begin_capture(gc, stream[r]);
            run_tp8();
            onecat_graph_end_capture(gc, 1u, stream[r]);
            bar.wait();
            for (int rep = 0; rep < 9; ++rep) onecat_graph_launch(gc, 1u, stream[r]);
            onecat_stream_sync(stream[r]);
            bar.wait();

            onecat_memcpy_h2d_async(dx.ptr, h_x2.data(),
                                    static_cast<size_t>(m) * H * 2, stream[r]);
            onecat_stream_sync(stream[r]);
            onecat_moe_shared_gu_router_plan_sqrtsp_m8(
                sess[r], &rt_ref, dgu.ptr, static_cast<const float*>(dsgu.ptr),
                dm_ref.ptr, static_cast<float*>(dws_sh.ptr), dws_sh.bytes, I_SH,
                BN, BK, 10.0f, static_cast<int32_t*>(dp_ref.ptr),
                static_cast<int32_t*>(dg_ref.ptr),
                static_cast<int32_t*>(do_ref.ptr), stream[r]);
            onecat_stream_sync(stream[r]);
            bar.wait();
            onecat_graph_launch(gc, 1u, stream[r]);
            onecat_stream_sync(stream[r]);

            const size_t sc = static_cast<size_t>(m) * K;
            std::vector<half> mr(m * I_SH), mg(m * I_SH);
            std::vector<int32_t> ir(sc), ig(sc), pr(sc), pg(sc), gr(sc), gg(sc),
                orv(sc + 1), ogv(sc + 1);
            std::vector<float> wr(sc), wg(sc);
            cudaMemcpy(mr.data(), dm_ref.ptr, mr.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(mg.data(), dm_got.ptr, mg.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ir.data(), di_ref.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ig.data(), di_got.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(wr.data(), dw_ref.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(wg.data(), dw_got.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(pr.data(), dp_ref.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(pg.data(), dp_got.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gr.data(), dg_ref.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gg.data(), dg_got.ptr, sc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(orv.data(), do_ref.ptr, (sc + 1) * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ogv.data(), do_got.ptr, (sc + 1) * 4, cudaMemcpyDeviceToHost);

            const float em = max_abs_diff_fp16(mr, mg);
            const float ew = max_abs_diff_f32(wr, wg);
            int id_mm = 0, pl_mm = 0;
            for (size_t i = 0; i < sc; ++i) {
              if (ir[i] != ig[i]) ++id_mm;
              if (pr[i] != pg[i] || gr[i] != gg[i]) ++pl_mm;
            }
            for (size_t i = 0; i <= sc; ++i) {
              if (orv[i] != ogv[i]) ++pl_mm;
            }
            if (em >= 2e-3f || ew >= 1e-4f || id_mm != 0 || pl_mm != 0) {
              std::fprintf(stderr,
                           "[FAIL T5 r=%d E=%d M=%d] em=%.2e ew=%.2e id_mm=%d pl_mm=%d\n",
                           r, E, m, em, ew, id_mm, pl_mm);
              ok = false;
            }
            if (r == 0) {
              std::printf("[T5 ShGU+Router TP8 E=%d K=%d M=%d] mid=%.2e w=%.2e id_mm=%d pl_mm=%d\n",
                          E, K, m, em, ew, id_mm, pl_mm);
            }
            if ((cfg == 0 && m == 6) || (cfg == 1 && m == 5)) {
              bar.wait();
              OnecatEvent e0 = nullptr, e1 = nullptr;
              onecat_event_create(sess[r], true, &e0);
              onecat_event_create(sess[r], true, &e1);
              for (int i = 0; i < 20; ++i) onecat_graph_launch(gc, 1u, stream[r]);
              onecat_stream_sync(stream[r]);
              bar.wait();
              onecat_event_record(e0, stream[r]);
              for (int i = 0; i < 200; ++i) onecat_graph_launch(gc, 1u, stream[r]);
              onecat_event_record(e1, stream[r]);
              onecat_event_sync(e1);
              float us_tp8 = 0.0f;
              onecat_event_elapsed_us(e0, e1, &us_tp8);
              if (r == 0) {
                OnecatGraphCache gc_ref = nullptr;
                onecat_graph_cache_create(sess[0], &gc_ref);
                onecat_graph_begin_capture(gc_ref, stream[0]);
                onecat_moe_shared_gu_router_plan_sqrtsp_m8(
                    sess[0], &rt_ref, dgu.ptr,
                    static_cast<const float*>(dsgu.ptr), dm_ref.ptr,
                    static_cast<float*>(dws_sh.ptr), dws_sh.bytes, I_SH, BN, BK,
                    10.0f, static_cast<int32_t*>(dp_ref.ptr),
                    static_cast<int32_t*>(dg_ref.ptr),
                    static_cast<int32_t*>(do_ref.ptr), stream[0]);
                onecat_graph_end_capture(gc_ref, 1u, stream[0]);
                for (int i = 0; i < 20; ++i) onecat_graph_launch(gc_ref, 1u, stream[0]);
                onecat_event_record(e0, stream[0]);
                for (int i = 0; i < 200; ++i) onecat_graph_launch(gc_ref, 1u, stream[0]);
                onecat_event_record(e1, stream[0]);
                onecat_event_sync(e1);
                float us_ref = 0.0f;
                onecat_event_elapsed_us(e0, e1, &us_ref);
                onecat_graph_cache_destroy(gc_ref);
                std::printf("  [BENCH T5 ShGU+Router E=%d M=%d] ref=%.2f us vs tp8=%.2f us (save=%.2f us/L)\n",
                            E, m, us_ref / 200.0f, us_tp8 / 200.0f,
                            (us_ref - us_tp8) / 200.0f);
              }
              onecat_event_destroy(e0);
              onecat_event_destroy(e1);
            }
            onecat_graph_cache_destroy(gc);
            bar.wait();
          }
        });
      }
      for (int r = 0; r < TP; ++r) th[r].join();
      CHECK_COND(ok.load(), "T5 ShGU+Router TP8 suite passed");
    }
  }

  // --- T6: TP8 main_proj (N=5120, K=15360, M=1,6,8) ---
  {
    constexpr int N = 5120;
    constexpr int K = 15360;
    std::vector<uint8_t> h_w(static_cast<size_t>(N) * K);
    std::vector<float> h_s(static_cast<size_t>(N / BN) * (K / BK));
    std::vector<half> h_a(8u * K), h_a2(8u * K);
    for (auto& v : h_w) v = rand_fp8_byte(rng);
    for (auto& v : h_s) v = rng.uniform(0.008f, 0.02f);
    for (auto& v : h_a) v = __float2half_rn(rng.uniform(-0.6f, 0.6f));
    for (auto& v : h_a2) v = __float2half_rn(rng.uniform(-0.6f, 0.6f));

    SpinBarrier bar(TP);
    std::atomic<bool> ok{true};
    std::thread th[TP];
    for (int r = 0; r < TP; ++r) {
      th[r] = std::thread([&, r]() {
        if (cudaSetDevice(r) != cudaSuccess) { ok = false; return; }
        DevBuf dw_r, dw, ds, da, do_ref, do_got, dws;
        if (!dw_r.alloc(h_w.size()) || !dw.alloc(h_w.size()) ||
            !ds.alloc(h_s.size() * 4) || !da.alloc(8u * K * 2) ||
            !do_ref.alloc(8u * N * 2) || !do_got.alloc(8u * N * 2) ||
            !dws.alloc(8u * 1024u * 1024u)) {
          ok = false;
          return;
        }
        cudaMemcpy(dw_r.ptr, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(ds.ptr, h_s.data(), h_s.size() * 4, cudaMemcpyHostToDevice);
        drain_default_stream();
        onecat_moe_fp8_qpn8_prepack(dw_r.ptr, dw.ptr, 1, N, K, stream[r]);
        onecat_stream_sync(stream[r]);

        for (int m : {1, 6, 8}) {
          cudaMemcpy(da.ptr, h_a.data(), static_cast<size_t>(m) * K * 2,
                     cudaMemcpyHostToDevice);
          drain_default_stream();
          auto run_tp8 = [&]() -> OnecatStatus {
            return onecat_dense_fp8_qpn8_sharded_ag_m8(
                sess[r], comm[r], da.ptr, dw.ptr,
                static_cast<const float*>(ds.ptr), do_got.ptr,
                static_cast<float*>(dws.ptr), dws.bytes, m, N, K, BN, BK,
                stream[r]);
          };
          bar.wait();
          if (run_tp8() != ONECAT_OK) { ok = false; return; }
          onecat_stream_sync(stream[r]);
          bar.wait();
          OnecatGraphCache gc = nullptr;
          onecat_graph_cache_create(sess[r], &gc);
          onecat_graph_begin_capture(gc, stream[r]);
          run_tp8();
          onecat_graph_end_capture(gc, 1u, stream[r]);
          bar.wait();
          for (int rep = 0; rep < 9; ++rep) onecat_graph_launch(gc, 1u, stream[r]);
          onecat_stream_sync(stream[r]);
          bar.wait();

          onecat_memcpy_h2d_async(da.ptr, h_a2.data(),
                                  static_cast<size_t>(m) * K * 2, stream[r]);
          onecat_stream_sync(stream[r]);
          const void* wc[1] = {dw.ptr};
          const void* ws[1] = {ds.ptr};
          const int32_t wn[1] = {N};
          void* wo[1] = {do_ref.ptr};
          OnecatDenseLinearExDesc ld{};
          ld.a_fp16 = da.ptr;
          ld.w_codes = wc;
          ld.w_scales = ws;
          ld.w_n_list = wn;
          ld.out_n_list = wn;
          ld.outputs = wo;
          ld.workspace = dws.ptr;
          ld.workspace_bytes = dws.bytes;
          ld.m = m;
          ld.k = K;
          ld.num_weights = 1;
          ld.num_outs = 1;
          ld.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
          ld.layout = ONECAT_LAYOUT_FP8_QPN8;
          ld.block_n = BN;
          ld.block_k = BK;
          onecat_dense_linear_ex(sess[r], &ld, stream[r]);
          onecat_stream_sync(stream[r]);
          bar.wait();
          onecat_graph_launch(gc, 1u, stream[r]);
          onecat_stream_sync(stream[r]);

          std::vector<half> oref(m * N), ogot(m * N);
          cudaMemcpy(oref.data(), do_ref.ptr, oref.size() * 2, cudaMemcpyDeviceToHost);
          cudaMemcpy(ogot.data(), do_got.ptr, ogot.size() * 2, cudaMemcpyDeviceToHost);
          const float err = max_abs_diff_fp16(oref, ogot);
          if (err >= 2e-2f) {
            std::fprintf(stderr, "[FAIL T6 r=%d M=%d] err=%.2e\n", r, m, err);
            ok = false;
          }
          if (r == 0) {
            std::printf("[T6 main_proj TP8 M=%d] max_err=%.2e\n", m, err);
          }
          if (m == 6) {
            bar.wait();
            OnecatEvent e0 = nullptr, e1 = nullptr;
            onecat_event_create(sess[r], true, &e0);
            onecat_event_create(sess[r], true, &e1);
            for (int i = 0; i < 20; ++i) onecat_graph_launch(gc, 1u, stream[r]);
            onecat_stream_sync(stream[r]);
            bar.wait();
            onecat_event_record(e0, stream[r]);
            for (int i = 0; i < 100; ++i) onecat_graph_launch(gc, 1u, stream[r]);
            onecat_event_record(e1, stream[r]);
            onecat_event_sync(e1);
            float us_tp8 = 0.0f;
            onecat_event_elapsed_us(e0, e1, &us_tp8);
            if (r == 0) {
              for (int i = 0; i < 10; ++i) onecat_dense_linear_ex(sess[0], &ld, stream[0]);
              onecat_event_record(e0, stream[0]);
              for (int i = 0; i < 100; ++i) onecat_dense_linear_ex(sess[0], &ld, stream[0]);
              onecat_event_record(e1, stream[0]);
              onecat_event_sync(e1);
              float us_ref = 0.0f;
              onecat_event_elapsed_us(e0, e1, &us_ref);
              std::printf("  [BENCH T6 main_proj M=6] ref=%.2f us vs tp8=%.2f us (save=%.2f us)\n",
                          us_ref / 100.0f, us_tp8 / 100.0f,
                          (us_ref - us_tp8) / 100.0f);
            }
            onecat_event_destroy(e0);
            onecat_event_destroy(e1);
          }
          onecat_graph_cache_destroy(gc);
          bar.wait();
        }
      });
    }
    for (int r = 0; r < TP; ++r) th[r].join();
    CHECK_COND(ok.load(), "T6 main_proj TP8 suite passed");
  }

  // --- T7: TP8 Fused FP16 Compressor (wkv+wgate 512x5120 -> FP32, M=1,6,8) ---
  {
    std::vector<half> h_wkv(512u * 5120u), h_wg(512u * 5120u),
        h_x(8u * 5120u), h_x2(8u * 5120u);
    for (auto& v : h_wkv) v = __float2half_rn(rng.uniform(-0.3f, 0.3f));
    for (auto& v : h_wg) v = __float2half_rn(rng.uniform(-0.3f, 0.3f));
    for (auto& v : h_x) v = __float2half_rn(rng.uniform(-0.6f, 0.6f));
    for (auto& v : h_x2) v = __float2half_rn(rng.uniform(-0.6f, 0.6f));

    SpinBarrier bar(TP);
    std::atomic<bool> ok{true};
    std::thread th[TP];
    for (int r = 0; r < TP; ++r) {
      th[r] = std::thread([&, r]() {
        if (cudaSetDevice(r) != cudaSuccess) { ok = false; return; }
        DevBuf dwkv, dwg, dx, dkv_g, dsc_g, dws;
        if (!dwkv.alloc(h_wkv.size() * 2) || !dwg.alloc(h_wg.size() * 2) ||
            !dx.alloc(8u * 5120 * 2) || !dkv_g.alloc(8u * 512 * 4) ||
            !dsc_g.alloc(8u * 512 * 4) || !dws.alloc(2u * 1024u * 1024u)) {
          ok = false;
          return;
        }
        cudaMemcpy(dwkv.ptr, h_wkv.data(), h_wkv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dwg.ptr, h_wg.data(), h_wg.size() * 2, cudaMemcpyHostToDevice);
        for (int m : {1, 6, 8}) {
          cudaMemcpy(dx.ptr, h_x.data(), static_cast<size_t>(m) * 5120 * 2,
                     cudaMemcpyHostToDevice);
          drain_default_stream();
          bar.wait();
          if (onecat_dense_fp16_compressor_sharded_m8(
                  sess[r], comm[r], dx.ptr, dwkv.ptr, dwg.ptr,
                  static_cast<float*>(dkv_g.ptr),
                  static_cast<float*>(dsc_g.ptr), static_cast<float*>(dws.ptr),
                  dws.bytes, m, stream[r]) != ONECAT_OK) {
            ok = false;
            return;
          }
          onecat_stream_sync(stream[r]);
          bar.wait();

          OnecatGraphCache gc = nullptr;
          onecat_graph_cache_create(sess[r], &gc);
          onecat_graph_begin_capture(gc, stream[r]);
          onecat_dense_fp16_compressor_sharded_m8(
              sess[r], comm[r], dx.ptr, dwkv.ptr, dwg.ptr,
              static_cast<float*>(dkv_g.ptr), static_cast<float*>(dsc_g.ptr),
              static_cast<float*>(dws.ptr), dws.bytes, m, stream[r]);
          onecat_graph_end_capture(gc, 1u, stream[r]);
          bar.wait();
          for (int rep = 0; rep < 9; ++rep) onecat_graph_launch(gc, 1u, stream[r]);
          onecat_stream_sync(stream[r]);
          bar.wait();

          onecat_memcpy_h2d_async(dx.ptr, h_x2.data(),
                                  static_cast<size_t>(m) * 5120 * 2, stream[r]);
          onecat_stream_sync(stream[r]);
          bar.wait();
          onecat_graph_launch(gc, 1u, stream[r]);
          onecat_stream_sync(stream[r]);

          std::vector<float> kvg(m * 512), scg(m * 512);
          cudaMemcpy(kvg.data(), dkv_g.ptr, kvg.size() * 4, cudaMemcpyDeviceToHost);
          cudaMemcpy(scg.data(), dsc_g.ptr, scg.size() * 4, cudaMemcpyDeviceToHost);
          float e_kv = 0.0f, e_sc = 0.0f;
          for (int row = 0; row < m; ++row) {
            for (int col = 0; col < 512; ++col) {
              double sk = 0.0, sg = 0.0;
              for (int k = 0; k < 5120; ++k) {
                const double xv = __half2float(h_x2[static_cast<size_t>(row) * 5120 + k]);
                sk += xv * __half2float(h_wkv[static_cast<size_t>(col) * 5120 + k]);
                sg += xv * __half2float(h_wg[static_cast<size_t>(col) * 5120 + k]);
              }
              e_kv = std::max(e_kv, static_cast<float>(std::fabs(sk - kvg[row * 512 + col])));
              e_sc = std::max(e_sc, static_cast<float>(std::fabs(sg - scg[row * 512 + col])));
            }
          }
          if (e_kv >= 5e-3f || e_sc >= 5e-3f) {
            std::fprintf(stderr, "[FAIL T7 r=%d M=%d] ekv=%.2e esc=%.2e\n",
                         r, m, e_kv, e_sc);
            ok = false;
          }
          if (r == 0) {
            std::printf("[T7 Compressor TP8 M=%d] kv_err=%.2e sc_err=%.2e\n",
                        m, e_kv, e_sc);
          }
          if (m == 6) {
            bar.wait();
            OnecatEvent e0 = nullptr, e1 = nullptr;
            onecat_event_create(sess[r], true, &e0);
            onecat_event_create(sess[r], true, &e1);
            for (int i = 0; i < 20; ++i) onecat_graph_launch(gc, 1u, stream[r]);
            onecat_stream_sync(stream[r]);
            bar.wait();
            onecat_event_record(e0, stream[r]);
            for (int i = 0; i < 200; ++i) onecat_graph_launch(gc, 1u, stream[r]);
            onecat_event_record(e1, stream[r]);
            onecat_event_sync(e1);
            float us_tp8 = 0.0f;
            onecat_event_elapsed_us(e0, e1, &us_tp8);
            if (r == 0) {
              std::printf("  [BENCH T7 Compressor TP8 M=6] %.2f us/L\n",
                          us_tp8 / 200.0f);
            }
            onecat_event_destroy(e0);
            onecat_event_destroy(e1);
          }
          onecat_graph_cache_destroy(gc);
          bar.wait();
        }
      });
    }
    for (int r = 0; r < TP; ++r) th[r].join();
    CHECK_COND(ok.load(), "T7 Compressor TP8 suite passed");
  }

  // --- T8: 8-GPU AR+mHC Latency Bench (M=6 2-hop vs M=10 Owner3Hop) ---
  {
    constexpr int H = 5120;
    SpinBarrier bar(TP);
    std::thread th[TP];
    for (int r = 0; r < TP; ++r) {
      th[r] = std::thread([&, r]() {
        cudaSetDevice(r);
        DevBuf d_in32, d_in16, d_hid, d_pp, d_pc, d_cp, d_nw, d_co, d_cb, d_ir,
            d_fn, d_ns, d_nb, d_op, d_opo, d_oc, d_ws;
        d_in32.alloc(16u * H * 4); d_in32.zero();
        d_in16.alloc(16u * H * 2); d_in16.zero();
        d_hid.alloc(16u * 4u * H * 4); d_hid.zero();
        d_pp.alloc(16u * 4 * 4); d_pp.zero();
        d_pc.alloc(16u * 16 * 4); d_pc.zero();
        d_cp.alloc(16u * 4 * 4); d_cp.zero();
        d_nw.alloc(H * 2); d_nw.zero();
        d_co.alloc(16u * H * 2); d_co.zero();
        d_cb.alloc(16u * H * 4); d_cb.zero();
        d_ir.alloc(16u * 4); d_ir.zero();
        d_fn.alloc(24u * 4 * H * 2); d_fn.zero();
        d_ns.alloc(24 * 4); d_ns.zero();
        d_nb.alloc(24 * 4); d_nb.zero();
        d_op.alloc(16u * 4 * 4); d_op.zero();
        d_opo.alloc(16u * 4 * 4); d_opo.zero();
        d_oc.alloc(16u * 16 * 4); d_oc.zero();
        d_ws.alloc(2u * 1024u * 1024u); d_ws.zero();
        drain_default_stream();

        for (bool is_fp32 : {false, true}) {
          for (int m : {6, 10}) {
            OnecatHcTransitionDesc hd{};
            hd.prev_block_out = is_fp32 ? d_in32.ptr : d_in16.ptr;
            hd.hidden_inout_fp32 = static_cast<float*>(d_hid.ptr);
            hd.prev_post_fp32 = static_cast<const float*>(d_pp.ptr);
            hd.prev_comb_fp32 = static_cast<const float*>(d_pc.ptr);
            hd.collapse_pre_fp32 = static_cast<const float*>(d_cp.ptr);
            hd.collapse_norm_w_fp16 = d_nw.ptr;
            hd.collapse_out_fp16 = d_co.ptr;
            hd.collapse_cbuf_fp32 = static_cast<float*>(d_cb.ptr);
            hd.collapse_inv_rms_fp32 = static_cast<float*>(d_ir.ptr);
            hd.next_fn_weight_fp16 = d_fn.ptr;
            hd.next_scale_fp32 = static_cast<const float*>(d_ns.ptr);
            hd.next_base_fp32 = static_cast<const float*>(d_nb.ptr);
            hd.out_pre_fp32 = static_cast<float*>(d_op.ptr);
            hd.out_post_fp32 = static_cast<float*>(d_opo.ptr);
            hd.out_comb_fp32 = static_cast<float*>(d_oc.ptr);
            hd.ws_mixes_fp32 = static_cast<float*>(d_ws.ptr);
            hd.num_tokens = m;
            hd.hidden_size = H;
            hd.prev_block_out_fp32 = is_fp32;
            hd.norm_eps = 1e-20f;
            hd.hc_eps = 1e-6f;
            hd.sinkhorn_iters = 20;

            bar.wait();
            onecat_comm_ll_ar_mhc_transition_fp32(comm[r], &hd, stream[r]);
            onecat_stream_sync(stream[r]);
            bar.wait();

            OnecatGraphCache gc = nullptr;
            onecat_graph_cache_create(sess[r], &gc);
            onecat_graph_begin_capture(gc, stream[r]);
            onecat_comm_ll_ar_mhc_transition_fp32(comm[r], &hd, stream[r]);
            onecat_graph_end_capture(gc, 1u, stream[r]);
            bar.wait();

            OnecatEvent e0 = nullptr, e1 = nullptr;
            onecat_event_create(sess[r], true, &e0);
            onecat_event_create(sess[r], true, &e1);
            for (int i = 0; i < 20; ++i) onecat_graph_launch(gc, 1u, stream[r]);
            onecat_stream_sync(stream[r]);
            bar.wait();
            onecat_event_record(e0, stream[r]);
            for (int i = 0; i < 200; ++i) onecat_graph_launch(gc, 1u, stream[r]);
            onecat_event_record(e1, stream[r]);
            onecat_event_sync(e1);
            float us = 0.0f;
            onecat_event_elapsed_us(e0, e1, &us);
            if (r == 0) {
              std::printf("[BENCH T8 LL-AR+mHC %s M=%d (%s)] %.2f us/L\n",
                          is_fp32 ? "FP32" : "FP16", m,
                          (m >= 10) ? "Owner3Hop" : "2-hop", us / 200.0f);
            }
            onecat_event_destroy(e0);
            onecat_event_destroy(e1);
            onecat_graph_cache_destroy(gc);
            bar.wait();
          }
        }
      });
    }
    for (int r = 0; r < TP; ++r) th[r].join();
  }

  for (int r = 0; r < TP; ++r) {
    onecat_comm_destroy(comm[r]);
    onecat_session_destroy(sess[r]);
  }
  return g_failures.load() == 0;
}

}  // namespace

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
    std::printf("[SKIP] No CUDA GPU available.\n");
    return 0;
  }
  std::printf("=== Wave-10c TP8-Sharded & Coalesced Suite (ndev=%d) ===\n", ndev);

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create session on GPU 0\n");
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  bool ok = true;
  ok = test_t1_wo_ab_coal32(sess, stream) && ok;
  ok = test_t2_dspark_draft_attn(sess, stream) && ok;
  ok = test_t3_markov_5step(sess, stream) && ok;

  onecat_session_destroy(sess);

  if (ndev >= 8) {
    ok = run_8gpu_suite() && ok;
  } else {
    std::printf("[SKIP] 8-GPU tests T4..T8 require >=8 GPUs (found %d)\n", ndev);
  }

  if (!ok || g_failures.load() > 0) {
    std::fprintf(stderr, "=== Wave-10c Suite FAILED (%d failures) ===\n",
                 g_failures.load());
    return 1;
  }
  std::printf("=== Wave-10c Suite ALL PASSED ===\n");
  return 0;
}
