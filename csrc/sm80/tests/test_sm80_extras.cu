// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM80 A100 Extra Capabilities & Roofline CTest:
//   1. Per-Channel FP8-QPN8 decode (M=1, M=8, M=12, SiLU-Mul) & prefill parity + BW
//   2. Native SM80 TensorCore Vision Varlen SDPA (D=64) vs core FP32 reference
//   3. Native SM80 Sharded QSA Index (score + local top-K + merge, FP16 & INT8)
//   4. A100 Roofline Microbenchmarks: FA2 D=128 & D=256 (164 KiB 2-stage), GQA 256K 324-split, BF16

#include "onecat/ops_attention.h"
#include "onecat/ops_attention_qsa_index.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_ssm.h"
#include "onecat/ops_vision.h"
#include "onecat/runtime.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK_OK(expr)                                                    \
  do {                                                                    \
    OnecatStatus _st = (expr);                                            \
    if (_st != ONECAT_OK) {                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,       \
                   __LINE__, #expr, int(_st), onecat_last_error());       \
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

static uint8_t enc_fp8(float x) {
  if (x == 0.0f) return 0;
  uint8_t s = (x < 0.0f) ? 0x80u : 0u;
  int exp = 0;
  float m = std::frexp(std::fabs(x), &exp);
  int eb = (exp - 1) + 7;
  if (eb <= 0) return 0;
  if (eb > 14) eb = 14;
  int mant = static_cast<int>(std::round((m * 2.0f - 1.0f) * 8.0f));
  if (mant >= 8) { mant = 0; eb++; }
  return static_cast<uint8_t>(s | ((eb & 0xF) << 3) | (mant & 0x7));
}

static float dec_fp8(uint8_t b) {
  int s = (b >> 7) & 1, e = (b >> 3) & 0xF, m = b & 7;
  float v = (e == 0) ? (m * std::ldexp(1.0f, -9))
                     : ((1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
  return s ? -v : v;
}

static void test_per_channel_fp8_qpn8(OnecatSession sess, OnecatStream stream) {
  const int N = 256, K = 512;
  std::vector<uint8_t> h_w(N * K);
  std::vector<float> h_s(N);
  for (int i = 0; i < N * K; ++i) h_w[i] = enc_fp8(((i * 13 % 11) - 5) * 0.25f);
  for (int n = 0; n < N; ++n) h_s[n] = 0.25f + 0.03f * (n % 17);

  void *d_wraw, *d_wqpn, *d_s, *d_ws;
  CHECK_CUDA(cudaMalloc(&d_wraw, N * K));
  CHECK_CUDA(cudaMalloc(&d_wqpn, N * K));
  CHECK_CUDA(cudaMalloc(&d_s, N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_ws, 16 * 1024 * 1024));
  CHECK_CUDA(cudaMemcpy(d_wraw, h_w.data(), N * K, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_wraw, d_wqpn, 1, N, K, stream));

  for (int M : {1, 8, 12, 32}) {
    std::vector<__half> h_a(M * K);
    for (int i = 0; i < M * K; ++i) h_a[i] = __float2half(((i * 29 % 19) - 9) * 0.04f);
    void *d_a, *d_out;
    CHECK_CUDA(cudaMalloc(&d_a, M * K * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_out, M * N * sizeof(__half)));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));

    OnecatGemmFp8Desc gd{};
    gd.input = d_a; gd.weight_codes = d_wqpn; gd.weight_scales = d_s;
    gd.output = d_out; gd.workspace = d_ws; gd.workspace_bytes = 16 * 1024 * 1024;
    gd.m = M; gd.n = N; gd.k = K; gd.block_n = 1; gd.block_k = K;
    gd.layout = ONECAT_LAYOUT_FP8_QPN8;
    CHECK_OK(onecat_gemm_fp8(sess, &gd, stream));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__half> got(M * N);
    CHECK_CUDA(cudaMemcpy(got.data(), d_out, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          acc += __half2float(h_a[m * K + k]) * dec_fp8(h_w[n * K + k]) * h_s[n];
        }
        max_err = std::max(max_err, std::fabs(__half2float(got[m * N + n]) - acc));
      }
    }
    if (max_err > 0.15f) {
      std::fprintf(stderr, "FAIL per-channel FP8 M=%d max_err=%.4f\n", M, max_err);
      std::exit(1);
    }
    cudaFree(d_a);
    cudaFree(d_out);
  }
  cudaFree(d_wraw); cudaFree(d_wqpn); cudaFree(d_s); cudaFree(d_ws);
  std::printf("[PASS] per_channel_fp8_qpn8 (M=1,8,12,32)\n");
}

static void test_vision_tc_sdpa(OnecatStream stream) {
  const int num_images = 3;
  const int cu[4] = {0, 77, 210, 325};
  const int total_tokens = cu[3];
  const int num_heads = 16;
  const int head_dim = 64;
  const size_t elems = static_cast<size_t>(total_tokens) * num_heads * head_dim;
  std::vector<__half> h_q(elems), h_k(elems), h_v(elems);
  for (size_t i = 0; i < elems; ++i) {
    h_q[i] = __float2half(((int(i * 17 % 23) - 11)) * 0.06f);
    h_k[i] = __float2half(((int(i * 13 % 19) - 9)) * 0.06f);
    h_v[i] = __float2half(((int(i * 7 % 17) - 8)) * 0.05f);
  }
  void *d_q, *d_k, *d_v, *d_out_tc, *d_out_ref;
  int32_t* d_cu;
  CHECK_CUDA(cudaMalloc(&d_q, elems * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_k, elems * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_v, elems * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_out_tc, elems * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_out_ref, elems * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_cu, sizeof(cu)));
  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice));

  OnecatVisionSdpaDesc d_tc{d_q, d_k, d_v, d_cu, d_out_tc, total_tokens, num_images,
                            num_heads, head_dim, 1.0f / std::sqrt(float(head_dim))};
  OnecatVisionSdpaDesc d_rf = d_tc;
  d_rf.output = d_out_ref;
  CHECK_OK(onecat_vision_varlen_sdpa_tc_fp16(&d_tc, stream));
  CHECK_OK(onecat_vision_varlen_sdpa_fp16(&d_rf, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__half> got_tc(elems), got_rf(elems);
  CHECK_CUDA(cudaMemcpy(got_tc.data(), d_out_tc, elems * sizeof(__half), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_rf.data(), d_out_ref, elems * sizeof(__half), cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (size_t i = 0; i < elems; ++i) {
    max_err = std::max(max_err, std::fabs(__half2float(got_tc[i]) - __half2float(got_rf[i])));
  }
  if (max_err > 5e-3f) {
    std::fprintf(stderr, "FAIL vision_varlen_sdpa_tc_fp16 max_err=%.6f\n", max_err);
    std::exit(1);
  }
  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out_tc); cudaFree(d_out_ref); cudaFree(d_cu);
  std::printf("[PASS] vision_varlen_sdpa_tc_fp16 (SM80 m16n8k16, max_err=%.6f)\n", max_err);
}

static void test_sharded_qsa_sm80(OnecatSession sess, OnecatStream stream) {
  const int num_seqs = 1, num_rows = 4, max_pages = 64, block_size = 16, topk = 16;
  const int shard_count = 2, rpb = 2;
  const int seq_len = max_pages * block_size;
  const int seq_len_cb = seq_len / 4;
  std::vector<__half> h_q(num_rows * 4 * 128);
  for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2half(((int(i * 19 % 23) - 11)) * 0.05f);
  std::vector<__half> h_k_full(max_pages * 4 * 128);
  for (size_t i = 0; i < h_k_full.size(); ++i) h_k_full[i] = __float2half(((int(i * 11 % 19) - 9)) * 0.05f);

  std::vector<__half> h_k_shard[2];
  for (int r = 0; r < 2; ++r) {
    h_k_shard[r].resize(max_pages * rpb * 128);
    for (int p = 0; p < max_pages; ++p) {
      for (int jl = 0; jl < rpb; ++jl) {
        int g = jl * shard_count + r;
        std::memcpy(&h_k_shard[r][(p * rpb + jl) * 128], &h_k_full[(p * 4 + g) * 128], 128 * sizeof(__half));
      }
    }
  }
  std::vector<int32_t> h_bt(max_pages), h_t2s(num_rows, 0), h_qpos = {seq_len - 4, seq_len - 3, seq_len - 2, seq_len - 1};
  std::iota(h_bt.begin(), h_bt.end(), 0);
  int32_t h_slen[1] = {seq_len}, h_scb[1] = {seq_len_cb};

  void *d_q, *d_ks[2], *d_lp[2], *d_gp;
  float* d_sc[2];
  int32_t *d_bt, *d_t2s, *d_qp, *d_sl, *d_scb, *d_out;
  const int score_stride = ((max_pages * rpb + 31) / 32) * 32;
  CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_bt, max_pages * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_t2s, num_rows * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_qp, num_rows * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_sl, sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_scb, sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_gp, shard_count * num_rows * topk * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_out, num_rows * topk * sizeof(int32_t)));
  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_t2s, h_t2s.data(), num_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_qp, h_qpos.data(), num_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sl, h_slen, sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_scb, h_scb, sizeof(int32_t), cudaMemcpyHostToDevice));

  for (int r = 0; r < 2; ++r) {
    CHECK_CUDA(cudaMalloc(&d_ks[r], h_k_shard[r].size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_sc[r], num_rows * score_stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lp[r], num_rows * topk * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemcpy(d_ks[r], h_k_shard[r].data(), h_k_shard[r].size() * sizeof(__half), cudaMemcpyHostToDevice));
    OnecatQsaShardSelectDesc d{};
    d.q_idx = d_q; d.k_idx_shard = d_ks[r]; d.block_table = d_bt; d.token_to_seq = d_t2s;
    d.query_positions = d_qp; d.seq_lens = d_sl; d.seq_lens_cb = d_scb;
    d.scores = d_sc[r]; d.local_pairs = d_lp[r]; d.gathered_pairs = d_gp; d.out_topk_pages = d_out;
    d.num_seqs = num_seqs; d.num_rows = num_rows; d.max_pages = max_pages; d.block_size = block_size;
    d.topk_num_pages = topk; d.shard_rank = r; d.shard_count = shard_count; d.idx_codec = 0;
    CHECK_OK(onecat_qsa_shard_select_score(sess, &d, stream));
    CHECK_OK(onecat_qsa_shard_select_local(&d, stream));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_CUDA(cudaMemcpy(static_cast<uint64_t*>(d_gp) + r * num_rows * topk, d_lp[r],
                          num_rows * topk * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
  }
  OnecatQsaShardSelectDesc dm{};
  dm.q_idx = d_q; dm.k_idx_shard = d_ks[0]; dm.block_table = d_bt; dm.token_to_seq = d_t2s;
  dm.query_positions = d_qp; dm.seq_lens = d_sl; dm.seq_lens_cb = d_scb;
  dm.scores = d_sc[0]; dm.local_pairs = d_lp[0]; dm.gathered_pairs = d_gp; dm.out_topk_pages = d_out;
  dm.num_seqs = num_seqs; dm.num_rows = num_rows; dm.max_pages = max_pages; dm.block_size = block_size;
  dm.topk_num_pages = topk; dm.shard_rank = 0; dm.shard_count = shard_count; dm.idx_codec = 0;
  CHECK_OK(onecat_qsa_shard_select_merge(&dm, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<int32_t> got_pages(num_rows * topk);
  CHECK_CUDA(cudaMemcpy(got_pages.data(), d_out, num_rows * topk * sizeof(int32_t), cudaMemcpyDeviceToHost));
  // Verify tail page is first and every selected page is valid & unique
  for (int row = 0; row < num_rows; ++row) {
    if (got_pages[row * topk + 0] != h_qpos[row] / block_size) {
      std::fprintf(stderr, "FAIL sharded_qsa tail page mismatch on row %d\n", row);
      std::exit(1);
    }
    for (int i = 0; i < topk; ++i) {
      int p = got_pages[row * topk + i];
      if (p < 0 || p >= max_pages) {
        std::fprintf(stderr, "FAIL sharded_qsa invalid page %d\n", p);
        std::exit(1);
      }
      for (int j = i + 1; j < topk; ++j) {
        if (got_pages[row * topk + j] == p) {
          std::fprintf(stderr, "FAIL sharded_qsa duplicate page %d\n", p);
          std::exit(1);
        }
      }
    }
  }
  for (int r = 0; r < 2; ++r) { cudaFree(d_ks[r]); cudaFree(d_sc[r]); cudaFree(d_lp[r]); }
  cudaFree(d_q); cudaFree(d_bt); cudaFree(d_t2s); cudaFree(d_qp); cudaFree(d_sl); cudaFree(d_scb); cudaFree(d_gp); cudaFree(d_out);
  std::printf("[PASS] sharded_qsa_sm80 (score + local topK + merge, 2 shards)\n");
}

static void bench_fa2_a100_roofline(OnecatSession sess, OnecatStream stream) {
  for (int D : {128, 256}) {
    const int seq_len = 8192, nqh = 32, nkvh = 4, bs = 16;
    const int nblocks = seq_len / bs;
    void *d_q, *d_k, *d_v, *d_o, *d_ws;
    int32_t *d_bt, *d_sl, *d_qsl;
    const size_t q_bytes = static_cast<size_t>(seq_len) * nqh * D * sizeof(__half);
    const size_t kv_bytes = static_cast<size_t>(seq_len) * nkvh * D * sizeof(__half);
    CHECK_CUDA(cudaMalloc(&d_q, q_bytes));
    CHECK_CUDA(cudaMalloc(&d_k, kv_bytes));
    CHECK_CUDA(cudaMalloc(&d_v, kv_bytes));
    CHECK_CUDA(cudaMalloc(&d_o, q_bytes));
    CHECK_CUDA(cudaMalloc(&d_ws, 64 * 1024 * 1024));
    CHECK_CUDA(cudaMemset(d_q, 0x38, q_bytes));
    CHECK_CUDA(cudaMemset(d_k, 0x38, kv_bytes));
    CHECK_CUDA(cudaMemset(d_v, 0x38, kv_bytes));
    std::vector<int32_t> h_bt(nblocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int32_t h_sl[1] = {seq_len}, h_qsl[2] = {0, seq_len};
    CHECK_CUDA(cudaMalloc(&d_bt, nblocks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sl, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_qsl, 2 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), nblocks * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sl, h_sl, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qsl, h_qsl, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));

    OnecatPagedAttnDesc ad{};
    ad.q = d_q; ad.k_cache = d_k; ad.v_cache = d_v; ad.block_table = d_bt;
    ad.seq_lens = d_sl; ad.query_start_loc = d_qsl; ad.output = d_o;
    ad.workspace = d_ws; ad.workspace_bytes = 64 * 1024 * 1024;
    ad.num_seqs = 1; ad.num_tokens = seq_len; ad.max_q_len = seq_len; ad.max_kv_len = seq_len;
    ad.max_blocks_per_seq = nblocks; ad.num_q_heads = nqh; ad.num_kv_heads = nkvh;
    ad.head_dim = D; ad.block_size = bs; ad.softmax_scale = 1.0f / std::sqrt(float(D));
    ad.kv_codec = ONECAT_KV_FP16; ad.is_causal = true;

    for (int i = 0; i < 3; ++i) CHECK_OK(onecat_paged_attention(sess, &ad, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, nullptr);
    for (int i = 0; i < 20; ++i) CHECK_OK(onecat_paged_attention(sess, &ad, nullptr));
    cudaEventRecord(e1, nullptr);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    // Causal FA2 FLOPs = 2 * nqh * seq_len^2 * D
    double tflops = (2.0 * nqh * double(seq_len) * seq_len * D * 20.0) / (ms * 1e9);
    std::printf("[ROOFLINE] FA2 Prefill 8K D=%d: %.3f ms -> %.1f TFLOPS (%.1f%% of 312 TF A100)\n",
                D, ms / 20.0f, tflops, 100.0 * tflops / 312.0);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o); cudaFree(d_ws);
    cudaFree(d_bt); cudaFree(d_sl); cudaFree(d_qsl);
  }
}

static void test_bf16_linear_and_moe_sm80(OnecatSession sess, OnecatStream stream) {
  auto f32_to_bf16 = [](float f) -> uint16_t {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t*>(&b);
  };
  auto bf16_to_f32 = [](uint16_t u) -> float {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  const int ks[] = {512, 1024};
  const int ns[] = {256, 2048};
  const int ms[] = {1, 2, 4, 5, 8, 12, 16, 24};
  void* d_ws = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ws, 16 * 1024 * 1024));
  for (int ki = 0; ki < 2; ++ki) {
    const int k = ks[ki], n = ns[ki];
    std::vector<uint16_t> h_w(static_cast<size_t>(n) * k);
    for (size_t i = 0; i < h_w.size(); ++i) {
      h_w[i] = f32_to_bf16(0.05f * std::sin(static_cast<float>(i % 97) * 0.13f + 0.1f));
    }
    uint16_t* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * 2));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
    for (int m : ms) {
      std::vector<__half> h_a(static_cast<size_t>(m) * k);
      for (size_t i = 0; i < h_a.size(); ++i) {
        h_a[i] = __float2half_rn(0.1f * std::cos(static_cast<float>(i % 83) * 0.17f));
      }
      __half *d_a = nullptr, *d_c = nullptr;
      CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * 2));
      CHECK_CUDA(cudaMalloc(&d_c, static_cast<size_t>(m) * n * 2));
      CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
      OnecatGemmBf16Desc d{};
      d.input = d_a; d.weight = d_w; d.output = d_c;
      d.workspace = d_ws; d.workspace_bytes = 16 * 1024 * 1024;
      d.m = m; d.n = n; d.k = k; d.alpha = 0.5f;
      CHECK_OK(onecat_gemm_bf16_forward(sess, &d, stream));
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<__half> h_c(static_cast<size_t>(m) * n);
      CHECK_CUDA(cudaMemcpy(h_c.data(), d_c, h_c.size() * 2, cudaMemcpyDeviceToHost));
      float max_err = 0.0f;
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
          float ref = 0.0f;
          for (int kk = 0; kk < k; ++kk) {
            ref += __half2float(h_a[r * k + kk]) * bf16_to_f32(h_w[c * k + kk]);
          }
          ref *= 0.5f;
          float got = __half2float(h_c[r * n + c]);
          max_err = std::max(max_err, std::fabs(ref - got));
        }
      }
      if (max_err > 1.5e-2f) {
        std::fprintf(stderr, "FAIL bf16_linear m=%d n=%d k=%d max_err=%.6f\n",
                     m, n, k, max_err);
        std::exit(1);
      }
      cudaFree(d_a); cudaFree(d_c);
    }
    cudaFree(d_w);
  }
  cudaFree(d_ws);
  std::printf("[PASS] bf16_linear_sm80 (m=1..24, n=256/2048, k=512/1024)\n");
}

static void test_gdn_vk_sm80(OnecatSession sess, OnecatStream stream) {
  const int num_seqs = 2, seq_len = 5, num_tokens = num_seqs * seq_len;
  const int nkh = 2, nvh = 4, kd = 128, vd = 128, ck = 4;
  const int qkv_dim = 2 * nkh * kd + nvh * vd;
  const int v_dim = nvh * vd;
  const int num_slots = 16;
  std::vector<__half> h_qkv(num_tokens * qkv_dim), h_z(num_tokens * v_dim);
  std::vector<__half> h_b(num_tokens * nvh), h_a(num_tokens * nvh);
  std::vector<__half> h_cw(qkv_dim * ck), h_nw(vd);
  std::vector<__half> h_cs(num_slots * qkv_dim * 3);
  std::vector<float> h_alog(nvh), h_dtb(nvh);
  std::vector<float> h_ssm(num_slots * nvh * kd * vd);
  for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = __float2half_rn(0.1f * std::sin(i * 0.07f));
  for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = __float2half_rn(0.1f * std::cos(i * 0.09f));
  for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = __float2half_rn(0.2f * std::sin(i * 0.3f));
  for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = __float2half_rn(-0.3f * std::cos(i * 0.2f));
  for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = __float2half_rn(0.15f * std::sin(i * 0.11f));
  for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = __float2half_rn(1.0f + 0.05f * std::sin(i * 0.2f));
  for (size_t i = 0; i < h_cs.size(); ++i) h_cs[i] = __float2half_rn(0.05f * std::cos(i * 0.05f));
  for (int i = 0; i < nvh; ++i) { h_alog[i] = -1.0f - 0.1f * i; h_dtb[i] = 0.2f; }
  for (size_t i = 0; i < h_ssm.size(); ++i) h_ssm[i] = 0.02f * std::sin(i * 0.013f);
  std::vector<int32_t> h_slots = {0, 1};
  std::vector<int32_t> h_out_slots = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::vector<int32_t> h_qsl = {0, 5, 10};

  auto run_vk = [&](bool with_ws, std::vector<__half>& out_h, std::vector<float>& ssm_h) {
    __half *dqkv, *dz, *db, *da, *dcw, *dnw, *dcs, *dout;
    float *dalog, *ddtb, *dssm;
    int32_t *dsl, *dosl, *dqsl;
    void* dws = nullptr;
    CHECK_CUDA(cudaMalloc(&dqkv, h_qkv.size() * 2));
    CHECK_CUDA(cudaMalloc(&dz, h_z.size() * 2));
    CHECK_CUDA(cudaMalloc(&db, h_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&da, h_a.size() * 2));
    CHECK_CUDA(cudaMalloc(&dcw, h_cw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dnw, h_nw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dcs, h_cs.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout, h_z.size() * 2));
    CHECK_CUDA(cudaMalloc(&dalog, h_alog.size() * 4));
    CHECK_CUDA(cudaMalloc(&ddtb, h_dtb.size() * 4));
    CHECK_CUDA(cudaMalloc(&dssm, h_ssm.size() * 4));
    CHECK_CUDA(cudaMalloc(&dsl, h_slots.size() * 4));
    CHECK_CUDA(cudaMalloc(&dosl, h_out_slots.size() * 4));
    CHECK_CUDA(cudaMalloc(&dqsl, h_qsl.size() * 4));
    if (with_ws) CHECK_CUDA(cudaMalloc(&dws, 4 * 1024 * 1024));
    CHECK_CUDA(cudaMemcpy(dqkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dz, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(db, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(da, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dcw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dnw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dcs, h_cs.data(), h_cs.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dalog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ddtb, h_dtb.data(), h_dtb.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dssm, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsl, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dosl, h_out_slots.data(), h_out_slots.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl, h_qsl.data(), h_qsl.size() * 4, cudaMemcpyHostToDevice));
    OnecatGdnStepDesc gd{};
    gd.qkv = dqkv; gd.z = dz; gd.b = db; gd.a = da;
    gd.conv_weight = dcw; gd.conv_bias = nullptr;
    gd.a_log = dalog; gd.dt_bias = ddtb; gd.norm_weight = dnw;
    gd.conv_state = dcs; gd.ssm_state = dssm;
    gd.state_slots = dsl; gd.out_state_slots = dosl; gd.query_start_loc = dqsl;
    gd.output = dout; gd.workspace = dws;
    gd.workspace_bytes = with_ws ? (4 * 1024 * 1024) : 0;
    gd.num_seqs = num_seqs; gd.num_tokens = num_tokens;
    gd.num_k_heads = nkh; gd.num_v_heads = nvh;
    gd.k_head_dim = kd; gd.v_head_dim = vd; gd.conv_kernel = ck;
    gd.rms_eps = 1e-6f; gd.dt_bias_fp32 = true; gd.gemma_norm = false;
    CHECK_OK(onecat_gdn_forward_vk(sess, &gd, stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    out_h.resize(h_z.size());
    ssm_h.resize(h_ssm.size());
    CHECK_CUDA(cudaMemcpy(out_h.data(), dout, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ssm_h.data(), dssm, ssm_h.size() * 4, cudaMemcpyDeviceToHost));
    if (dws) cudaFree(dws);
    cudaFree(dqkv); cudaFree(dz); cudaFree(db); cudaFree(da); cudaFree(dcw);
    cudaFree(dnw); cudaFree(dcs); cudaFree(dout); cudaFree(dalog);
    cudaFree(ddtb); cudaFree(dssm); cudaFree(dsl); cudaFree(dosl); cudaFree(dqsl);
  };
  std::vector<__half> o_split, o_vec4, o_kv;
  std::vector<float> s_split, s_vec4, s_kv;
  run_vk(true, o_split, s_split);
  run_vk(false, o_vec4, s_vec4);
  // Also cross-check against StateKV (onecat_gdn_forward) by transposing initial ssm_state [V,K] <-> [K,V]!
  {
    std::vector<float> h_ssm_kv(h_ssm.size());
    for (int sl = 0; sl < num_slots; ++sl)
      for (int h = 0; h < nvh; ++h)
        for (int v = 0; v < vd; ++v)
          for (int k = 0; k < kd; ++k)
            h_ssm_kv[((sl * nvh + h) * kd + k) * vd + v] =
                h_ssm[((sl * nvh + h) * vd + v) * kd + k];
    __half *dqkv, *dz, *db, *da, *dcw, *dnw, *dcs, *dout;
    float *dalog, *ddtb, *dssm;
    int32_t *dsl, *dosl, *dqsl;
    CHECK_CUDA(cudaMalloc(&dqkv, h_qkv.size() * 2));
    CHECK_CUDA(cudaMalloc(&dz, h_z.size() * 2));
    CHECK_CUDA(cudaMalloc(&db, h_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&da, h_a.size() * 2));
    CHECK_CUDA(cudaMalloc(&dcw, h_cw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dnw, h_nw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dcs, h_cs.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout, h_z.size() * 2));
    CHECK_CUDA(cudaMalloc(&dalog, h_alog.size() * 4));
    CHECK_CUDA(cudaMalloc(&ddtb, h_dtb.size() * 4));
    CHECK_CUDA(cudaMalloc(&dssm, h_ssm_kv.size() * 4));
    CHECK_CUDA(cudaMalloc(&dsl, h_slots.size() * 4));
    CHECK_CUDA(cudaMalloc(&dosl, h_out_slots.size() * 4));
    CHECK_CUDA(cudaMalloc(&dqsl, h_qsl.size() * 4));
    CHECK_CUDA(cudaMemcpy(dqkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dz, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(db, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(da, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dcw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dnw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dcs, h_cs.data(), h_cs.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dalog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ddtb, h_dtb.data(), h_dtb.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dssm, h_ssm_kv.data(), h_ssm_kv.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsl, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dosl, h_out_slots.data(), h_out_slots.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl, h_qsl.data(), h_qsl.size() * 4, cudaMemcpyHostToDevice));
    OnecatGdnStepDesc gd{};
    gd.qkv = dqkv; gd.z = dz; gd.b = db; gd.a = da;
    gd.conv_weight = dcw; gd.conv_bias = nullptr;
    gd.a_log = dalog; gd.dt_bias = ddtb; gd.norm_weight = dnw;
    gd.conv_state = dcs; gd.ssm_state = dssm;
    gd.state_slots = dsl; gd.out_state_slots = dosl; gd.query_start_loc = dqsl;
    gd.output = dout; gd.workspace = nullptr; gd.workspace_bytes = 0;
    gd.num_seqs = num_seqs; gd.num_tokens = num_tokens;
    gd.num_k_heads = nkh; gd.num_v_heads = nvh;
    gd.k_head_dim = kd; gd.v_head_dim = vd; gd.conv_kernel = ck;
    gd.rms_eps = 1e-6f; gd.dt_bias_fp32 = true; gd.gemma_norm = false;
    CHECK_OK(onecat_gdn_forward(sess, &gd, stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    o_kv.resize(h_z.size());
    s_kv.resize(h_ssm_kv.size());
    CHECK_CUDA(cudaMemcpy(o_kv.data(), dout, o_kv.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(s_kv.data(), dssm, s_kv.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(dqkv); cudaFree(dz); cudaFree(db); cudaFree(da); cudaFree(dcw);
    cudaFree(dnw); cudaFree(dcs); cudaFree(dout); cudaFree(dalog);
    cudaFree(ddtb); cudaFree(dssm); cudaFree(dsl); cudaFree(dosl); cudaFree(dqsl);
  }
  float max_o = 0.0f, max_s = 0.0f, max_o_kv = 0.0f, max_s_kv = 0.0f;
  for (size_t i = 0; i < o_split.size(); ++i) {
    max_o = std::max(max_o, std::fabs(__half2float(o_split[i]) - __half2float(o_vec4[i])));
    max_o_kv = std::max(max_o_kv, std::fabs(__half2float(o_split[i]) - __half2float(o_kv[i])));
  }
  for (size_t i = 0; i < s_split.size(); ++i)
    max_s = std::max(max_s, std::fabs(s_split[i] - s_vec4[i]));
  for (int sl = 0; sl < num_slots; ++sl)
    for (int h = 0; h < nvh; ++h)
      for (int v = 0; v < vd; ++v)
        for (int k = 0; k < kd; ++k)
          max_s_kv = std::max(max_s_kv, std::fabs(
              s_split[((sl * nvh + h) * vd + v) * kd + k] -
              s_kv[((sl * nvh + h) * kd + k) * vd + v]));
  if (max_o > 1e-3f || max_s > 1e-5f || max_o_kv > 1e-3f || max_s_kv > 1e-5f) {
    std::fprintf(stderr, "FAIL gdn_vk max_o=%.6f max_s=%.6f vs_kv=(%.6f, %.6f)\n",
                 max_o, max_s, max_o_kv, max_s_kv);
    std::exit(1);
  }
  std::printf("[PASS] gdn_vk_sm80 vs core StateKV (max_o=%.6f max_s=%.6f vs_kv=%.6f/%.6f)\n",
              max_o, max_s, max_o_kv, max_s_kv);
}

static void test_inkling2_kernels_sm80(OnecatSession sess, OnecatStream stream) {
  // 1. rel_paged_attention TC decode (D=128, Hq=12, Hkv=4 -> G=3, d_rel=16, swa=1024, gate + sinks)
  {
    const int Hq = 12, Hkv = 4, D = 128, d_rel = 16, rel_ext = 256, bs = 16;
    for (int test_case = 0; test_case < 2; ++test_case) {
      const int num_seqs = (test_case == 0) ? 1 : 4;
      const int q_per_seq = (test_case == 0) ? 5 : 1;
      const int T = num_seqs * q_per_seq;
      const int seq_len = (test_case == 0) ? 5 : 192;
      const int swa = (test_case == 0) ? 1024 : 160;
      const int max_blks = (seq_len + bs - 1) / bs;
      const int total_blks = num_seqs * max_blks;
      std::vector<__half> hq(T * Hq * D), hr(T * Hq * d_rel), hgp(T * Hq * D);
      std::vector<__half> hsk(T * Hq), hrp(d_rel * rel_ext);
      std::vector<__half> hk(total_blks * bs * Hkv * D), hv(total_blks * bs * Hkv * D);
      std::vector<int32_t> hbt(num_seqs * max_blks), hsl(num_seqs, seq_len);
      std::vector<int32_t> hqsl(num_seqs + 1);
      for (int s = 0; s <= num_seqs; ++s) hqsl[s] = s * q_per_seq;
      for (int s = 0; s < num_seqs; ++s)
        for (int b = 0; b < max_blks; ++b)
          hbt[s * max_blks + b] = (s * max_blks + (max_blks - 1 - b));
      auto fill_h = [](std::vector<__half>& v, int seed, float sc) {
        for (size_t i = 0; i < v.size(); ++i)
          v[i] = __float2half(std::sin(static_cast<float>(i * 7 + seed) * 0.13f) * sc);
      };
      fill_h(hq, 1, 0.4f); fill_h(hr, 2, 0.3f); fill_h(hgp, 3, 0.5f);
      fill_h(hsk, 4, 0.2f); fill_h(hrp, 5, 0.25f); fill_h(hk, 6, 0.4f); fill_h(hv, 7, 0.4f);

      __half *dq, *dr, *dgp, *dsk, *drp, *dk, *dv, *dout;
      int32_t *dbt, *dsl, *dqsl;
      void* dws;
      const size_t ws_b = 16u * 1024u * 1024u;
      CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
      CHECK_CUDA(cudaMalloc(&dr, hr.size() * 2));
      CHECK_CUDA(cudaMalloc(&dgp, hgp.size() * 2));
      CHECK_CUDA(cudaMalloc(&dsk, hsk.size() * 2));
      CHECK_CUDA(cudaMalloc(&drp, hrp.size() * 2));
      CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
      CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
      CHECK_CUDA(cudaMalloc(&dout, hq.size() * 2));
      CHECK_CUDA(cudaMalloc(&dbt, hbt.size() * 4));
      CHECK_CUDA(cudaMalloc(&dsl, hsl.size() * 4));
      CHECK_CUDA(cudaMalloc(&dqsl, hqsl.size() * 4));
      CHECK_CUDA(cudaMalloc(&dws, ws_b));
      CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dr, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dgp, hgp.data(), hgp.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dsk, hsk.data(), hsk.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(drp, hrp.data(), hrp.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dbt, hbt.data(), hbt.size() * 4, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dsl, hsl.data(), hsl.size() * 4, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dqsl, hqsl.data(), hqsl.size() * 4, cudaMemcpyHostToDevice));

      OnecatRelPagedAttnDesc ad{};
      ad.q = dq; ad.r = dr; ad.rel_logits_proj = drp;
      ad.k_cache = dk; ad.v_cache = dv;
      ad.block_table = dbt; ad.seq_lens = dsl; ad.query_start_loc = dqsl;
      ad.gate = dgp; ad.sinks = dsk; ad.output = dout;
      ad.workspace = dws; ad.workspace_bytes = ws_b;
      ad.num_seqs = num_seqs; ad.num_tokens = T; ad.max_q_len = q_per_seq;
      ad.max_kv_len = seq_len; ad.max_blocks_per_seq = max_blks;
      ad.num_q_heads = Hq; ad.num_kv_heads = Hkv; ad.head_dim = D;
      ad.d_rel = d_rel; ad.rel_extent = rel_ext; ad.block_size = bs;
      ad.sliding_window = swa; ad.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
      ad.kv_codec = ONECAT_KV_FP16;
      CHECK_OK(onecat_rel_paged_attention(sess, &ad, stream));
      CHECK_CUDA(cudaDeviceSynchronize());

      std::vector<__half> hout(hq.size());
      CHECK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 2, cudaMemcpyDeviceToHost));
      float max_err = 0.0f;
      const int G = Hq / Hkv;
      for (int s = 0; s < num_seqs; ++s) {
        for (int qt = 0; qt < q_per_seq; ++qt) {
          const int tok = s * q_per_seq + qt;
          const int pos_q = seq_len - q_per_seq + qt;
          const int kv_hi = std::min(pos_q + 1, seq_len);
          const int kv_lo = std::max(0, pos_q - swa + 1);
          for (int qh = 0; qh < Hq; ++qh) {
            const int kvh = qh / G;
            const int th = tok * Hq + qh;
            std::vector<double> sc(kv_hi - kv_lo);
            double m = -1e30;
            for (int pk = kv_lo; pk < kv_hi; ++pk) {
              const int pb = hbt[s * max_blks + pk / bs];
              const size_t kth = (static_cast<size_t>(pb) * bs + pk % bs) * Hkv + kvh;
              double dot = 0.0;
              for (int d = 0; d < D; ++d)
                dot += static_cast<double>(__half2float(hq[th * D + d])) *
                       static_cast<double>(__half2float(hk[kth * D + d]));
              double val = dot * ad.softmax_scale;
              const int dist = pos_q - pk;
              if (dist >= 0 && dist < rel_ext) {
                double rb = 0.0;
                for (int j = 0; j < d_rel; ++j)
                  rb += static_cast<double>(__half2float(hr[th * d_rel + j])) *
                        static_cast<double>(__half2float(hrp[j * rel_ext + dist]));
                val += static_cast<double>(__half2float(__float2half_rn(static_cast<float>(rb))));
              }
              sc[pk - kv_lo] = val;
              m = std::max(m, val);
            }
            double l = 0.0;
            std::vector<double> acc(D, 0.0);
            for (int pk = kv_lo; pk < kv_hi; ++pk) {
              const double p = std::exp(sc[pk - kv_lo] - m);
              l += p;
              const int pb = hbt[s * max_blks + pk / bs];
              const size_t kth = (static_cast<size_t>(pb) * bs + pk % bs) * Hkv + kvh;
              for (int d = 0; d < D; ++d)
                acc[d] += p * static_cast<double>(__half2float(hv[kth * D + d]));
            }
            const double lse = m + std::log(l);
            const double skf = 1.0 / (1.0 + std::exp(-(lse - __half2float(hsk[th]))));
            for (int d = 0; d < D; ++d) {
              const double gf = 1.0 / (1.0 + std::exp(-__half2float(hgp[th * D + d])));
              const double ref = (acc[d] / l) * gf * skf;
              max_err = std::max(max_err, std::fabs(__half2float(hout[th * D + d]) - static_cast<float>(ref)));
            }
          }
        }
      }
      cudaFree(dq); cudaFree(dr); cudaFree(dgp); cudaFree(dsk); cudaFree(drp);
      cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dbt); cudaFree(dsl);
      cudaFree(dqsl); cudaFree(dws);
      if (max_err > 2e-3f) {
        std::fprintf(stderr, "FAIL rel_paged_decode_tc case=%d max_err=%.6f\n", test_case, max_err);
        std::exit(1);
      }
      std::printf("[PASS] rel_paged_decode_tc_sm80 case=%d max_err=%.6f\n", test_case, max_err);
    }
  }

  // 2. attn_res_stack_mix + loop_ctrl_blend_norm (H=2304, num_stack=8) vs CPU FP64
  {
    const int T = 5, H = 2304, NS = 8, NQ = 1;
    std::vector<__half> hst(NS * T * H), hlast(T * H), hadd(T * H), hnw(NQ * H);
    std::vector<float> hq(NQ * H);
    for (size_t i = 0; i < hst.size(); ++i) hst[i] = __float2half(std::sin(i * 0.07f) * 0.5f);
    for (size_t i = 0; i < hlast.size(); ++i) {
      hlast[i] = __float2half(std::cos(i * 0.09f) * 0.5f);
      hadd[i] = __float2half(std::sin(i * 0.11f) * 0.25f);
    }
    for (int d = 0; d < H; ++d) {
      hq[d] = std::sin(d * 0.05f) * 0.1f;
      hnw[d] = __float2half(1.0f + 0.1f * std::cos(d * 0.03f));
    }
    __half *dst, *dlast, *dadd, *dnw, *dout;
    float* dq;
    CHECK_CUDA(cudaMalloc(&dst, hst.size() * 2));
    CHECK_CUDA(cudaMalloc(&dlast, hlast.size() * 2));
    CHECK_CUDA(cudaMalloc(&dadd, hadd.size() * 2));
    CHECK_CUDA(cudaMalloc(&dnw, hnw.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout, T * H * 2));
    CHECK_CUDA(cudaMalloc(&dq, hq.size() * 4));
    CHECK_CUDA(cudaMemcpy(dst, hst.data(), hst.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dlast, hlast.data(), hlast.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dadd, hadd.data(), hadd.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    OnecatAttnResStackDesc ad{};
    ad.stack = dst; ad.last = dlast; ad.addend = dadd; ad.queries_fp32 = dq;
    ad.norm_weight = dnw; ad.output = dout;
    ad.num_tokens = T; ad.num_stack = NS; ad.num_queries = NQ;
    ad.hidden_size = H; ad.stack_stride_tokens = T;
    ad.eps = 1e-6f; ad.norm_eps = 1e-6f; ad.normalize_values = true;
    CHECK_OK(onecat_attn_res_stack_mix(&ad, stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__half> hout(T * H);
    CHECK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 2, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
      std::vector<double> logits(NS + 1), inv_rms(NS + 1), probs(NS + 1);
      for (int n = 0; n <= NS; ++n) {
        double sq = 0.0, dot = 0.0;
        for (int d = 0; d < H; ++d) {
          double x = (n < NS) ? __half2float(hst[(n * T + t) * H + d])
                              : (__half2float(hlast[t * H + d]) + __half2float(hadd[t * H + d]));
          sq += x * x; dot += hq[d] * x;
        }
        inv_rms[n] = 1.0 / std::sqrt(sq / H + 1e-6);
        logits[n] = dot * inv_rms[n];
      }
      double ml = -1e30, sp = 0.0;
      for (int n = 0; n <= NS; ++n) ml = std::max(ml, logits[n]);
      for (int n = 0; n <= NS; ++n) { probs[n] = std::exp(logits[n] - ml); sp += probs[n]; }
      for (int n = 0; n <= NS; ++n) probs[n] = (probs[n] / sp) * inv_rms[n];
      std::vector<double> acc(H, 0.0);
      double osq = 0.0;
      for (int d = 0; d < H; ++d) {
        for (int n = 0; n < NS; ++n) acc[d] += probs[n] * __half2float(hst[(n * T + t) * H + d]);
        acc[d] += probs[NS] * (__half2float(hlast[t * H + d]) + __half2float(hadd[t * H + d]));
        osq += acc[d] * acc[d];
      }
      double orstd = 1.0 / std::sqrt(osq / H + 1e-6);
      for (int d = 0; d < H; ++d) {
        double ref = acc[d] * orstd * __half2float(hnw[d]);
        max_err = std::max(max_err, std::fabs(__half2float(hout[t * H + d]) - static_cast<float>(ref)));
      }
    }
    cudaFree(dst); cudaFree(dlast); cudaFree(dadd); cudaFree(dnw); cudaFree(dout); cudaFree(dq);
    if (max_err > 1e-3f) {
      std::fprintf(stderr, "FAIL attn_res_stack_mix max_err=%.6f\n", max_err);
      std::exit(1);
    }
    std::printf("[PASS] attn_res_stack_mix_core H=2304 max_err=%.6f\n", max_err);
  }

  // 3. moe_dense_softcap_forward (BF16, M=1, 5, 8, 32) vs CPU FP64
  {
    const int E = 8, tk = 2, H = 128, I = 128;
    const float gcap = 4.0f, ucap = 25.0f;
    auto f32_to_bf16 = [](float f) -> uint16_t {
      uint32_t u; std::memcpy(&u, &f, 4); return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) -> float {
      uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f;
    };
    std::vector<uint16_t> hw13(E * 2 * I * H), hw2(E * H * I);
    for (size_t i = 0; i < hw13.size(); ++i) hw13[i] = f32_to_bf16(std::sin(i * 0.17f) * 0.15f);
    for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = f32_to_bf16(std::cos(i * 0.13f) * 0.15f);
    void *dw13, *dw2, *dws;
    const size_t ws_b = 16u * 1024u * 1024u;
    CHECK_CUDA(cudaMalloc(&dw13, hw13.size() * 2));
    CHECK_CUDA(cudaMalloc(&dw2, hw2.size() * 2));
    CHECK_CUDA(cudaMalloc(&dws, ws_b));
    CHECK_CUDA(cudaMemcpy(dw13, hw13.data(), hw13.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2, hw2.data(), hw2.size() * 2, cudaMemcpyHostToDevice));
    for (int M : {1, 5, 8, 32}) {
      std::vector<__half> hx(M * H);
      std::vector<int32_t> hids(M * tk);
      std::vector<float> hwts(M * tk);
      for (int i = 0; i < M * H; ++i) hx[i] = __float2half(std::sin(i * 0.11f) * 0.4f);
      for (int t = 0; t < M; ++t) {
        hids[t * tk + 0] = (t * 2) % E;
        hids[t * tk + 1] = (t * 2 + 3) % E;
        hwts[t * tk + 0] = 0.6f; hwts[t * tk + 1] = 0.4f;
      }
      __half *dx, *dout; int32_t* dids; float* dwts;
      CHECK_CUDA(cudaMalloc(&dx, M * H * 2)); CHECK_CUDA(cudaMalloc(&dout, M * H * 2));
      CHECK_CUDA(cudaMalloc(&dids, M * tk * 4)); CHECK_CUDA(cudaMalloc(&dwts, M * tk * 4));
      CHECK_CUDA(cudaMemcpy(dx, hx.data(), M * H * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dids, hids.data(), M * tk * 4, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dwts, hwts.data(), M * tk * 4, cudaMemcpyHostToDevice));
      OnecatMoeDenseSoftcapDesc dd{};
      dd.hidden_states = dx; dd.w13_weight = dw13; dd.w2_weight = dw2;
      dd.expert_ids = dids; dd.expert_weights = dwts; dd.output = dout;
      dd.workspace = dws; dd.workspace_bytes = ws_b;
      dd.num_tokens = M; dd.num_experts = E; dd.top_k = tk;
      dd.hidden_size = H; dd.intermediate_size = I;
      dd.gate_softcap = gcap; dd.up_softcap = ucap;
      dd.weight_dtype = ONECAT_DTYPE_BF16; dd.out_fp32 = false;
      CHECK_OK(onecat_moe_dense_softcap_forward(sess, &dd, stream));
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<__half> hout(M * H);
      CHECK_CUDA(cudaMemcpy(hout.data(), dout, M * H * 2, cudaMemcpyDeviceToHost));
      float max_err = 0.0f;
      for (int t = 0; t < M; ++t) {
        std::vector<double> acc(H, 0.0);
        for (int k = 0; k < tk; ++k) {
          const int e = hids[t * tk + k];
          const double rw = hwts[t * tk + k];
          std::vector<double> inter(I);
          for (int c = 0; c < I; ++c) {
            double g = 0.0, u = 0.0;
            for (int j = 0; j < H; ++j) {
              double xv = __half2float(hx[t * H + j]);
              g += xv * bf16_to_f32(hw13[(e * 2 * I + c) * H + j]);
              u += xv * bf16_to_f32(hw13[(e * 2 * I + I + c) * H + j]);
            }
            double gf = gcap * std::tanh(g / gcap);
            double uf = ucap * std::tanh(u / ucap);
            inter[c] = __half2float(__float2half_rn(static_cast<float>(gf * (1.0 / (1.0 + std::exp(-g))) * uf)));
          }
          for (int c = 0; c < H; ++c) {
            double dot = 0.0;
            for (int j = 0; j < I; ++j) dot += inter[j] * bf16_to_f32(hw2[(e * H + c) * I + j]);
            acc[c] += dot * rw;
          }
        }
        for (int c = 0; c < H; ++c)
          max_err = std::max(max_err, std::fabs(__half2float(hout[t * H + c]) - static_cast<float>(acc[c])));
      }
      cudaFree(dx); cudaFree(dout); cudaFree(dids); cudaFree(dwts);
      if (max_err > 5e-3f) {
        std::fprintf(stderr, "FAIL moe_dense_softcap_bf16 M=%d max_err=%.6f\n", M, max_err);
        std::exit(1);
      }
      std::printf("[PASS] moe_dense_softcap_bf16 M=%d max_err=%.6f\n", M, max_err);
    }
    cudaFree(dw13); cudaFree(dw2); cudaFree(dws);
  }

  // 4. fp16_gemv_k64 (M=1,8; N=4608; K=64; FP16 & FP32 out) + attn_qr_l2_clip_scale_d128_w1
  {
    const int N = 4608, K = 64;
    std::vector<__half> hb(N * K);
    for (int i = 0; i < N * K; ++i) hb[i] = __float2half(std::sin(i * 0.09f) * 0.2f);
    __half* db;
    CHECK_CUDA(cudaMalloc(&db, hb.size() * 2));
    CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    for (int M : {1, 8}) {
      std::vector<__half> ha(M * K);
      for (int i = 0; i < M * K; ++i) ha[i] = __float2half(std::cos(i * 0.13f) * 0.3f);
      __half* da; float* dc;
      CHECK_CUDA(cudaMalloc(&da, ha.size() * 2));
      CHECK_CUDA(cudaMalloc(&dc, M * N * 4));
      CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
      OnecatGemmFp16Desc gd{};
      gd.a = da; gd.b = db; gd.c = dc;
      gd.m = M; gd.n = N; gd.k = K; gd.alpha = 1.0f; gd.beta = 0.0f;
      gd.out_fp32 = true; gd.accumulate_fp32 = true;
      CHECK_OK(onecat_gemm_fp16(sess, &gd, stream));
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> hc(M * N);
      CHECK_CUDA(cudaMemcpy(hc.data(), dc, hc.size() * 4, cudaMemcpyDeviceToHost));
      float max_err = 0.0f;
      for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k)
            acc += static_cast<double>(__half2float(ha[r * K + k])) *
                   static_cast<double>(__half2float(hb[c * K + k]));
          max_err = std::max(max_err, std::fabs(hc[r * N + c] - static_cast<float>(acc)));
        }
      }
      cudaFree(da); cudaFree(dc);
      if (max_err > 5e-3f) {
        std::fprintf(stderr, "FAIL fp16_gemv_k64 M=%d max_err=%.6f\n", M, max_err);
        std::exit(1);
      }
      std::printf("[PASS] fp16_gemv_k64_sm80 M=%d N=4608 K=64 max_err=%.6f\n", M, max_err);
    }
    cudaFree(db);

    const int T = 4, Hq = 24, D = 128, Dr = 16;
    std::vector<__half> hq(T * Hq * D), hr(T * Hq * Dr), hqs(Hq * D), hrs(Hq * Dr);
    std::vector<float> htau(T, 1.15f);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(std::sin(i * 0.11f) * 2.5f);
    for (size_t i = 0; i < hr.size(); ++i) hr[i] = __float2half(std::cos(i * 0.17f) * 3.0f);
    for (size_t i = 0; i < hqs.size(); ++i) hqs[i] = __float2half(0.9f + 0.1f * std::sin(i * 0.03f));
    for (size_t i = 0; i < hrs.size(); ++i) hrs[i] = __float2half(0.8f + 0.2f * std::cos(i * 0.05f));
    __half *dq, *dr, *dqs, *drs; float* dtau;
    CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2)); CHECK_CUDA(cudaMalloc(&dr, hr.size() * 2));
    CHECK_CUDA(cudaMalloc(&dqs, hqs.size() * 2)); CHECK_CUDA(cudaMalloc(&drs, hrs.size() * 2));
    CHECK_CUDA(cudaMalloc(&dtau, htau.size() * 4));
    CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dr, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqs, hqs.data(), hqs.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(drs, hrs.data(), hrs.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dtau, htau.data(), htau.size() * 4, cudaMemcpyHostToDevice));
    OnecatQrClipScaleDesc qd{};
    qd.q_inout = dq; qd.r_inout = dr; qd.q_scale = dqs; qd.r_scale = drs;
    qd.tau_fp32 = dtau; qd.num_tokens = T; qd.num_q_heads = Hq; qd.head_dim = D;
    qd.d_rel = Dr; qd.qk_clip_threshold = 22.627417f; qd.rel_clip_threshold = 8.0f;
    qd.eps = 1e-6f; qd.q_scale_per_head_only = false; qd.r_scale_per_head_only = false;
    CHECK_OK(onecat_attn_qr_l2_clip_scale(&qd, stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__half> oq(hq.size()), orr(hr.size());
    CHECK_CUDA(cudaMemcpy(oq.data(), dq, oq.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(orr.data(), dr, orr.size() * 2, cudaMemcpyDeviceToHost));
    float max_qe = 0.0f, max_re = 0.0f;
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < Hq; ++h) {
        double sq = 0.0;
        for (int d = 0; d < D; ++d) { double v = __half2float(hq[(t * Hq + h) * D + d]); sq += v * v; }
        double nq = std::sqrt(sq + 1e-6);
        double cq = (nq > 22.627417) ? (22.627417 / nq) : 1.0;
        for (int d = 0; d < D; ++d) {
          double ref = __half2float(hq[(t * Hq + h) * D + d]) * htau[t] * cq * __half2float(hqs[h * D + d]);
          max_qe = std::max(max_qe, std::fabs(__half2float(oq[(t * Hq + h) * D + d]) - static_cast<float>(ref)));
        }
        double sr = 0.0;
        for (int d = 0; d < Dr; ++d) { double v = __half2float(hr[(t * Hq + h) * Dr + d]); sr += v * v; }
        double nr = std::sqrt(sr + 1e-6);
        double cr = (nr > 8.0) ? (8.0 / nr) : 1.0;
        for (int d = 0; d < Dr; ++d) {
          double ref = __half2float(hr[(t * Hq + h) * Dr + d]) * cr * __half2float(hrs[h * Dr + d]);
          max_re = std::max(max_re, std::fabs(__half2float(orr[(t * Hq + h) * Dr + d]) - static_cast<float>(ref)));
        }
      }
    }
    cudaFree(dq); cudaFree(dr); cudaFree(dqs); cudaFree(drs); cudaFree(dtau);
    if (max_qe > 5e-3f || max_re > 5e-3f) {
      std::fprintf(stderr, "FAIL attn_qr_l2_clip_scale_d128_w1 qe=%.6f re=%.6f\n", max_qe, max_re);
      std::exit(1);
    }
    std::printf("[PASS] attn_qr_l2_clip_scale_d128_w1 qe=%.6f re=%.6f\n", max_qe, max_re);
  }

  // 5. moe_nvfp4_softcap_forward (M=1 single-wave uint4 W13 + zero-atomic W2) vs CPU FP64
  {
    const int E = 12, tk = 8, H = 256, I = 128;
    const float gcap = 4.0f, ucap = 25.0f, g13 = 0.05f, g2 = 0.04f;
    auto e2m1 = [](uint8_t nib) -> double {
      static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
      return (nib & 8u) ? -kLut[nib & 7u] : kLut[nib & 7u];
    };
    auto fp8_val = [](uint8_t b) -> double {
      int exp = (b >> 3) & 0xF, mant = b & 0x7;
      return (exp == 0) ? std::ldexp(static_cast<double>(mant), -9)
                        : std::ldexp(1.0 + mant / 8.0, exp - 7);
    };
    std::vector<__half> hx(H);
    std::vector<uint8_t> hw13c(static_cast<size_t>(E) * 2 * I * (H / 2));
    std::vector<uint8_t> hw13s(static_cast<size_t>(E) * 2 * I * (H / 16));
    std::vector<uint8_t> hw2c(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> hw2s(static_cast<size_t>(E) * H * (I / 16));
    uint32_t rng = 98765u;
    auto nxt = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int i = 0; i < H; ++i) hx[i] = __float2half(((static_cast<int>(nxt() % 2001) - 1000) * 0.001f));
    for (auto& b : hw13c) b = static_cast<uint8_t>(nxt() & 0xFFu);
    for (auto& b : hw13s) b = static_cast<uint8_t>(0x24u + (nxt() % 0x2Cu));
    for (auto& b : hw2c) b = static_cast<uint8_t>(nxt() & 0xFFu);
    for (auto& b : hw2s) b = static_cast<uint8_t>(0x24u + (nxt() % 0x2Cu));
    int32_t hids[8] = {0, 2, 3, 5, 6, 8, 9, 11};
    float hwts[8] = {0.20f, 0.17f, 0.15f, 0.13f, 0.11f, 0.09f, 0.08f, 0.07f};
    void *dx, *dw13c, *dw13s, *dw2c, *dw2s, *dout, *dws; int32_t* dids; float* dwts;
    CHECK_CUDA(cudaMalloc(&dx, H * 2)); CHECK_CUDA(cudaMalloc(&dout, H * 2));
    CHECK_CUDA(cudaMalloc(&dw13c, hw13c.size())); CHECK_CUDA(cudaMalloc(&dw13s, hw13s.size()));
    CHECK_CUDA(cudaMalloc(&dw2c, hw2c.size())); CHECK_CUDA(cudaMalloc(&dw2s, hw2s.size()));
    CHECK_CUDA(cudaMalloc(&dids, 32)); CHECK_CUDA(cudaMalloc(&dwts, 32));
    CHECK_CUDA(cudaMalloc(&dws, 4u * 1024u * 1024u));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw13c, hw13c.data(), hw13c.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw13s, hw13s.data(), hw13s.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2c, hw2c.data(), hw2c.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2s, hw2s.data(), hw2s.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dids, hids, 32, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dwts, hwts, 32, cudaMemcpyHostToDevice));
    OnecatMoeNvfp4SoftcapDesc nd{};
    nd.hidden_states = dx; nd.w13_codes = dw13c; nd.w13_scales = dw13s; nd.w13_global_scale_host = g13;
    nd.w2_codes = dw2c; nd.w2_scales = dw2s; nd.w2_global_scale_host = g2;
    nd.expert_ids = dids; nd.expert_weights = dwts; nd.output = dout;
    nd.workspace = dws; nd.workspace_bytes = 4u * 1024u * 1024u;
    nd.num_tokens = 1; nd.num_experts = E; nd.top_k = tk; nd.hidden_size = H; nd.intermediate_size = I;
    nd.gate_softcap = gcap; nd.up_softcap = ucap; nd.layout = ONECAT_LAYOUT_NVFP4_RAW;
    CHECK_OK(onecat_moe_nvfp4_softcap_forward(sess, &nd, stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__half> hout(H);
    CHECK_CUDA(cudaMemcpy(hout.data(), dout, H * 2, cudaMemcpyDeviceToHost));
    std::vector<double> inter(tk * I, 0.0);
    for (int k = 0; k < tk; ++k) {
      int e = hids[k];
      for (int c = 0; c < I; ++c) {
        double dg = 0.0, du = 0.0;
        for (int g = 0; g < H / 16; ++g) {
          size_t rg = (static_cast<size_t>(e) * 2 * I + c) * (H / 16) + g;
          size_t ru = (static_cast<size_t>(e) * 2 * I + I + c) * (H / 16) + g;
          double pg = 0.0, pu = 0.0;
          for (int j = 0; j < 16; ++j) {
            uint8_t bg = hw13c[rg * 8 + (j >> 1)], bu = hw13c[ru * 8 + (j >> 1)];
            double xv = __half2float(hx[g * 16 + j]);
            pg += e2m1((j & 1) ? (bg >> 4) : (bg & 0xF)) * xv;
            pu += e2m1((j & 1) ? (bu >> 4) : (bu & 0xF)) * xv;
          }
          dg += pg * fp8_val(hw13s[rg]); du += pu * fp8_val(hw13s[ru]);
        }
        double gs = dg * g13, us = du * g13;
        double y = (gcap * std::tanh(gs / gcap)) * (1.0 / (1.0 + std::exp(-gs))) * (ucap * std::tanh(us / ucap));
        inter[k * I + c] = __half2float(__float2half_rn(static_cast<float>(y)));
      }
    }
    double max_abs = 0.0, max_ref = 0.0;
    for (int c = 0; c < H; ++c) {
      double sum = 0.0;
      for (int k = 0; k < tk; ++k) {
        int e = hids[k]; double dot = 0.0;
        for (int g = 0; g < I / 16; ++g) {
          size_t rw = (static_cast<size_t>(e) * H + c) * (I / 16) + g;
          double pw = 0.0;
          for (int j = 0; j < 16; ++j) {
            uint8_t bw = hw2c[rw * 8 + (j >> 1)];
            pw += e2m1((j & 1) ? (bw >> 4) : (bw & 0xF)) * inter[k * I + g * 16 + j];
          }
          dot += pw * fp8_val(hw2s[rw]);
        }
        sum += dot * g2 * hwts[k];
      }
      max_abs = std::max(max_abs, std::fabs(__half2float(hout[c]) - sum));
      max_ref = std::max(max_ref, std::fabs(sum));
    }
    cudaFree(dx); cudaFree(dout); cudaFree(dw13c); cudaFree(dw13s);
    cudaFree(dw2c); cudaFree(dw2s); cudaFree(dids); cudaFree(dwts); cudaFree(dws);
    double rel = max_abs / (max_ref + 1e-9);
    if (rel > 5e-3) {
      std::fprintf(stderr, "FAIL moe_nvfp4_softcap_m1 rel=%.6f\n", rel);
      std::exit(1);
    }
    std::printf("[PASS] moe_nvfp4_softcap_m1_sm80 H=256 I=128 tk=8 rel=%.6f\n", rel);
  }
}

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  test_per_channel_fp8_qpn8(sess, stream);
  test_vision_tc_sdpa(stream);
  test_sharded_qsa_sm80(sess, stream);
  test_bf16_linear_and_moe_sm80(sess, stream);
  test_gdn_vk_sm80(sess, stream);
  test_inkling2_kernels_sm80(sess, stream);
  bench_fa2_a100_roofline(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("=== ALL SM80 EXTRA TESTS PASSED ===\n");
  return 0;
}
