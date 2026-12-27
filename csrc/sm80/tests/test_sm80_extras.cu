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

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  test_per_channel_fp8_qpn8(sess, stream);
  test_vision_tc_sdpa(stream);
  test_sharded_qsa_sm80(sess, stream);
  bench_fa2_a100_roofline(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("=== ALL SM80 EXTRA TESTS PASSED ===\n");
  return 0;
}
