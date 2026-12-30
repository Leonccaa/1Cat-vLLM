// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — CTest numerical parity suite for:
//   1) DampGate entry/exit (H=6144)
//   2) Indexer Head-64 Interleaved RoPE + 128-pt Hadamard + INT8 DCP write
//   3) 576-Dim Absorbed MLA Two-Bank Sparse + SWA-128 DCP Attention
//   4) Strided-Batched FP16 GEMM (16 heads, M=6, strided output)
//   5) MXFP4 QPN MoE (H=6144, I=512, E=32, top_k=8) for M=1, 6, 32

#include "onecat/ops.h"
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

namespace {

#define CHECK_OK(expr)                                                  \
  do {                                                                  \
    OnecatStatus _st = (expr);                                          \
    if (_st != ONECAT_OK) {                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,     \
                   __LINE__, #expr, static_cast<int>(_st),              \
                   onecat_last_error());                                \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

#define CHECK_CUDA(expr)                                                \
  do {                                                                  \
    cudaError_t _ce = (expr);                                           \
    if (_ce != cudaSuccess) {                                           \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(_ce));                            \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

float det_val(int idx, float scale = 0.25f) {
  uint32_t h = static_cast<uint32_t>(idx) * 2654435761u ^ 0x9E3779B9u;
  h ^= h >> 16;
  return (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

void cpu_hadamard_128(std::vector<float>& v) {
  for (int stride = 1; stride < 128; stride <<= 1) {
    for (int base = 0; base < 128; base += stride * 2) {
      for (int i = 0; i < stride; ++i) {
        const float l = v[base + i];
        const float r = v[base + i + stride];
        v[base + i] = l + r;
        v[base + i + stride] = l - r;
      }
    }
  }
  const float inv = 1.0f / std::sqrt(128.0f);
  for (float& x : v) x *= inv;
}

void test_damp_gate(OnecatStream stream) {
  const int M = 6, H = 6144;
  const float eps = 1e-5f;
  std::vector<half> h_x(M * H), h_z(M * H), h_xe(M * H), h_out(M * H);
  std::vector<float> h_w(H), h_b(1), h_beta(M);
  for (int i = 0; i < M * H; ++i) {
    h_x[i] = __float2half(det_val(i + 17, 1.2f));
    h_z[i] = __float2half(det_val(i + 99991, 1.2f));
  }
  for (int i = 0; i < H; ++i) h_w[i] = det_val(i + 555, 0.05f);
  h_b[0] = -0.35f;

  void *dx = nullptr, *dz = nullptr, *dxe = nullptr, *dout = nullptr;
  float *dw = nullptr, *db = nullptr, *dbeta = nullptr;
  CHECK_CUDA(cudaMalloc(&dx, M * H * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&dz, M * H * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&dxe, M * H * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&dout, M * H * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&dw, H * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&db, sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dbeta, M * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dx, h_x.data(), M * H * sizeof(half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dz, h_z.data(), M * H * sizeof(half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw, h_w.data(), H * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(db, h_b.data(), sizeof(float), cudaMemcpyHostToDevice));

  OnecatDampGateDesc d_ent{};
  d_ent.x_in = dx;
  d_ent.x_entry = dxe;
  d_ent.gate_w_fp32 = dw;
  d_ent.gate_b_fp32 = db;
  d_ent.beta_fp32 = dbeta;
  d_ent.num_tokens = M;
  d_ent.hidden_size = H;
  d_ent.eps = eps;
  CHECK_OK(onecat_norm_damp_gate_entry_fp16(&d_ent, stream));

  OnecatDampGateDesc d_ext{};
  d_ext.x_in = dz;
  d_ext.x_entry = dxe;
  d_ext.beta_fp32 = dbeta;
  d_ext.out_fp16 = dout;
  d_ext.num_tokens = M;
  d_ext.hidden_size = H;
  CHECK_OK(onecat_norm_damp_gate_exit_fp16(&d_ext, stream));
  CHECK_OK(onecat_stream_sync(stream));

  CHECK_CUDA(cudaMemcpy(h_beta.data(), dbeta, M * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_xe.data(), dxe, M * H * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_out.data(), dout, M * H * sizeof(half), cudaMemcpyDeviceToHost));

  float max_beta_err = 0.0f, max_out_err = 0.0f;
  for (int t = 0; t < M; ++t) {
    double sq = 0.0, dot = 0.0;
    for (int i = 0; i < H; ++i) {
      const double xv = static_cast<double>(__half2float(h_x[t * H + i]));
      sq += xv * xv;
      dot += xv * static_cast<double>(h_w[i]);
    }
    const double inv_rms = 1.0 / std::sqrt(sq / H + eps);
    const double ref_beta = 1.0 / (1.0 + std::exp(-(dot * inv_rms + h_b[0])));
    max_beta_err = std::max(max_beta_err, std::fabs(h_beta[t] - static_cast<float>(ref_beta)));
    for (int i = 0; i < H; ++i) {
      const float xe = __half2float(h_x[t * H + i]);
      const float z = __half2float(h_z[t * H + i]);
      const float ref = xe + static_cast<float>(ref_beta) * (z - xe);
      max_out_err = std::max(max_out_err, std::fabs(__half2float(h_out[t * H + i]) - ref));
    }
  }
  if (max_beta_err > 1e-4f || max_out_err > 2e-3f) {
    std::fprintf(stderr, "DampGate err: beta=%g out=%g\n", max_beta_err, max_out_err);
    std::exit(1);
  }
  std::printf("[PASS] damp_gate (H=6144, M=6): max_beta_err=%.2e, max_out_err=%.2e\n",
              max_beta_err, max_out_err);
  cudaFree(dx); cudaFree(dz); cudaFree(dxe); cudaFree(dout);
  cudaFree(dw); cudaFree(db); cudaFree(dbeta);
}

void test_hadamard_indexer_prep(OnecatStream stream) {
  const int M = 4, H = 32, max_pos = 64, bs = 16;
  std::vector<half> h_q(M * H * 128), h_k(M * 128), h_kw(128), h_kb(128), h_w(M * H);
  std::vector<float> h_cs(max_pos * 64);
  for (int i = 0; i < M * H * 128; ++i) h_q[i] = __float2half(det_val(i + 1, 0.8f));
  for (int i = 0; i < M * 128; ++i) h_k[i] = __float2half(det_val(i + 777, 0.8f));
  for (int i = 0; i < 128; ++i) {
    h_kw[i] = __float2half(1.0f + det_val(i + 10, 0.1f));
    h_kb[i] = __float2half(det_val(i + 200, 0.05f));
  }
  for (int i = 0; i < M * H; ++i) h_w[i] = __float2half(det_val(i + 333, 1.0f));
  for (int p = 0; p < max_pos; ++p) {
    for (int d = 0; d < 32; ++d) {
      const float freq = 1.0f / std::pow(8000000.0f, static_cast<float>(2 * d) / 64.0f);
      h_cs[p * 64 + d] = std::cos(p * freq);
      h_cs[p * 64 + 32 + d] = std::sin(p * freq);
    }
  }
  std::vector<int32_t> h_bt = {0, 1, 2, 3};
  std::vector<int32_t> h_t2s(M, 0), h_pos = {0, 1, 2, 3};

  void *dq = nullptr, *dk = nullptr, *dkw = nullptr, *dkb = nullptr, *dw = nullptr;
  int8_t* d_kc = nullptr;
  float *d_ks = nullptr, *d_qw = nullptr, *d_cs = nullptr;
  int32_t *d_bt = nullptr, *d_t2s = nullptr, *d_pos = nullptr;
  CHECK_CUDA(cudaMalloc(&dq, h_q.size() * 2));
  CHECK_CUDA(cudaMalloc(&dk, h_k.size() * 2));
  CHECK_CUDA(cudaMalloc(&dkw, 128 * 2));
  CHECK_CUDA(cudaMalloc(&dkb, 128 * 2));
  CHECK_CUDA(cudaMalloc(&dw, h_w.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_kc, 4 * bs * 128));
  CHECK_CUDA(cudaMalloc(&d_ks, 4 * bs * 2 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_qw, M * H * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_cs, h_cs.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_bt, h_bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_t2s, M * 4));
  CHECK_CUDA(cudaMalloc(&d_pos, M * 4));
  CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dkw, h_kw.data(), 128 * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dkb, h_kb.data(), 128 * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_cs, h_cs.data(), h_cs.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_t2s, h_t2s.data(), M * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice));

  OnecatMlaIdxHadamardPrepDesc desc{};
  desc.q_inout_fp16 = dq;
  desc.k_raw_fp16 = dk;
  desc.k_norm_weight_fp16 = dkw;
  desc.k_norm_bias_fp16 = dkb;
  desc.weights_raw_fp16 = dw;
  desc.k_cache_i8 = d_kc;
  desc.k_scales_fp32 = d_ks;
  desc.q_weights_out_fp32 = d_qw;
  desc.cos_sin_cache = d_cs;
  desc.block_table = d_bt;
  desc.token_to_seq = d_t2s;
  desc.positions = d_pos;
  desc.num_tokens = M;
  desc.idx_heads = H;
  desc.max_position = max_pos;
  desc.max_blocks_per_seq = 4;
  desc.block_size = bs;
  desc.dcp_size = 1;
  desc.dcp_rank = 0;
  desc.norm_eps = 1e-6f;
  desc.weights_scale = 1.0f / 64.0f;
  CHECK_OK(onecat_attn_mla_idx_prep_hadamard_fp16(&desc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<half> got_q(h_q.size());
  std::vector<int8_t> got_kc(4 * bs * 128);
  std::vector<float> got_ks(4 * bs * 2), got_qw(M * H);
  CHECK_CUDA(cudaMemcpy(got_q.data(), dq, h_q.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_kc.data(), d_kc, got_kc.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_ks.data(), d_ks, got_ks.size() * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_qw.data(), d_qw, got_qw.size() * 4, cudaMemcpyDeviceToHost));

  float max_q_err = 0.0f, max_k_err = 0.0f;
  for (int t = 0; t < M; ++t) {
    const int p = h_pos[t];
    for (int hd = 0; hd < H; ++hd) {
      std::vector<float> ref(128);
      const half* src = &h_q[(t * H + hd) * 128];
      for (int l = 0; l < 32; ++l) {
        const float a = __half2float(src[2 * l]), b = __half2float(src[2 * l + 1]);
        const float c = h_cs[p * 64 + l], s = h_cs[p * 64 + 32 + l];
        ref[l] = __half2float(__float2half(a * c - b * s));
        ref[32 + l] = __half2float(__float2half(b * c + a * s));
        ref[64 + l] = __half2float(src[64 + l]);
        ref[96 + l] = __half2float(src[96 + l]);
      }
      cpu_hadamard_128(ref);
      for (int d = 0; d < 128; ++d) {
        max_q_err = std::max(max_q_err, std::fabs(__half2float(got_q[(t * H + hd) * 128 + d]) - ref[d]));
      }
    }
    // K check: LayerNorm -> RoPE -> Hadamard -> INT8 dequant
    std::vector<float> kv(128);
    float mean = 0.0f;
    for (int d = 0; d < 128; ++d) { kv[d] = __half2float(h_k[t * 128 + d]); mean += kv[d]; }
    mean /= 128.0f;
    float var = 0.0f;
    for (int d = 0; d < 128; ++d) var += (kv[d] - mean) * (kv[d] - mean);
    const float rstd = 1.0f / std::sqrt(var / 128.0f + 1e-6f);
    std::vector<float> kn(128), kr(128);
    for (int d = 0; d < 128; ++d) {
      kn[d] = __half2float(__float2half((kv[d] - mean) * rstd * __half2float(h_kw[d]) + __half2float(h_kb[d])));
    }
    for (int l = 0; l < 32; ++l) {
      const float c = h_cs[p * 64 + l], s = h_cs[p * 64 + 32 + l];
      kr[l] = __half2float(__float2half(kn[2 * l] * c - kn[2 * l + 1] * s));
      kr[32 + l] = __half2float(__float2half(kn[2 * l + 1] * c + kn[2 * l] * s));
      kr[64 + l] = kn[64 + l];
      kr[96 + l] = kn[96 + l];
    }
    cpu_hadamard_128(kr);
    for (int d = 0; d < 128; ++d) {
      const float got = static_cast<float>(got_kc[t * 128 + d]) * got_ks[t * 2 + (d >> 6)];
      max_k_err = std::max(max_k_err, std::fabs(got - kr[d]));
    }
  }
  if (max_q_err > 5e-3f || max_k_err > 3e-2f) {
    std::fprintf(stderr, "Hadamard prep err: q=%g k=%g\n", max_q_err, max_k_err);
    std::exit(1);
  }
  std::printf("[PASS] mla_idx_prep_hadamard (H=32, D=128): max_q_err=%.2e, max_k_i8_err=%.2e\n",
              max_q_err, max_k_err);
  cudaFree(dq); cudaFree(dk); cudaFree(dkw); cudaFree(dkb); cudaFree(dw);
  cudaFree(d_kc); cudaFree(d_ks); cudaFree(d_qw); cudaFree(d_cs);
  cudaFree(d_bt); cudaFree(d_t2s); cudaFree(d_pos);
}

void test_latent576_two_bank(OnecatSession sess, OnecatStream stream) {
  const int M = 2, H = 16, kv_len = 48, bs = 16, topk = 32, win_sz = 16, ring_len = 144;
  const float scale = 0.0625f;
  std::vector<half> h_q(M * H * 576), h_ring(ring_len * 576), h_krope(kv_len * 64);
  std::vector<int8_t> h_ci8(kv_len * 512);
  std::vector<float> h_csc(kv_len * 8);
  for (int i = 0; i < M * H * 576; ++i) h_q[i] = __float2half(det_val(i + 101, 0.35f));
  for (int p = 0; p < kv_len; ++p) {
    for (int g = 0; g < 8; ++g) {
      h_csc[p * 8 + g] = 0.004f + 0.001f * (g & 3);
      for (int c = 0; c < 64; ++c) {
        h_ci8[p * 512 + g * 64 + c] = static_cast<int8_t>(((p * 37 + g * 13 + c * 7) % 199) - 99);
      }
    }
    for (int c = 0; c < 64; ++c) h_krope[p * 64 + c] = __float2half(det_val(p * 64 + c + 500, 0.35f));
    for (int c = 0; c < 576; ++c) {
      h_ring[(p % ring_len) * 576 + c] = __float2half(det_val(p * 576 + c + 9000, 0.35f));
    }
  }
  std::vector<int32_t> h_bt = {0, 1, 2}, h_t2s = {0, 0}, h_qsl = {0, 2}, h_slots = {0};
  std::vector<int32_t> h_pos = {kv_len - 2, kv_len - 1};
  std::vector<int32_t> h_topk(M * topk);
  for (int t = 0; t < M; ++t) {
    for (int k = 0; k < topk; ++k) h_topk[t * topk + k] = (kv_len - topk + k);
  }

  void *dq = nullptr, *dring = nullptr, *dkr = nullptr, *dout = nullptr, *dws = nullptr;
  int8_t* dci8 = nullptr;
  float *dcsc = nullptr, *dlse = nullptr;
  int32_t *dbt = nullptr, *dt2s = nullptr, *dqsl = nullptr, *dsl = nullptr, *dpos = nullptr, *dtk = nullptr;
  CHECK_CUDA(cudaMalloc(&dq, h_q.size() * 2));
  CHECK_CUDA(cudaMalloc(&dring, h_ring.size() * 2));
  CHECK_CUDA(cudaMalloc(&dci8, h_ci8.size()));
  CHECK_CUDA(cudaMalloc(&dcsc, h_csc.size() * 4));
  CHECK_CUDA(cudaMalloc(&dkr, h_krope.size() * 2));
  CHECK_CUDA(cudaMalloc(&dout, M * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&dlse, M * H * 4));
  CHECK_CUDA(cudaMalloc(&dws, 4 * 1024 * 1024));
  CHECK_CUDA(cudaMalloc(&dbt, 12));
  CHECK_CUDA(cudaMalloc(&dt2s, 8));
  CHECK_CUDA(cudaMalloc(&dqsl, 8));
  CHECK_CUDA(cudaMalloc(&dsl, 4));
  CHECK_CUDA(cudaMalloc(&dpos, 8));
  CHECK_CUDA(cudaMalloc(&dtk, h_topk.size() * 4));
  CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dring, h_ring.data(), h_ring.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dci8, h_ci8.data(), h_ci8.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dcsc, h_csc.data(), h_csc.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dkr, h_krope.data(), h_krope.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dbt, h_bt.data(), 12, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dt2s, h_t2s.data(), 8, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqsl, h_qsl.data(), 8, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsl, h_slots.data(), 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dpos, h_pos.data(), 8, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dtk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));

  OnecatMlaDcpLatent576AttnDesc desc{};
  desc.q_fp16 = dq;
  desc.win_ring_fp16 = dring;
  desc.c_kv_cache_i8 = dci8;
  desc.c_kv_scales_fp32 = dcsc;
  desc.k_rope_cache_fp16 = dkr;
  desc.block_table = dbt;
  desc.token_to_seq = dt2s;
  desc.query_start_loc = dqsl;
  desc.state_slots = dsl;
  desc.positions = dpos;
  desc.topk_indices = dtk;
  desc.out_local_fp16 = dout;
  desc.lse_local_fp32 = dlse;
  desc.workspace = dws;
  desc.workspace_bytes = 4 * 1024 * 1024;
  desc.peer_stride_bytes = 0;
  desc.num_tokens = M;
  desc.local_q_heads = H;
  desc.max_blocks_per_seq = 3;
  desc.block_size = bs;
  desc.window_size = win_sz;
  desc.win_ring_len = ring_len;
  desc.topk = topk;
  desc.dcp_size = 1;
  desc.dcp_rank = 0;
  desc.softmax_scale = scale;
  CHECK_OK(onecat_attn_mla_dcp_latent576(sess, &desc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<half> got_o(M * H * 512);
  CHECK_CUDA(cudaMemcpy(got_o.data(), dout, got_o.size() * 2, cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  for (int t = 0; t < M; ++t) {
    const int pos = h_pos[t];
    const int wstart = std::max(0, pos - win_sz + 1);
    for (int hd = 0; hd < H; ++hd) {
      std::vector<double> scores;
      std::vector<std::vector<double>> vals;
      // Window bank
      for (int wp = wstart; wp <= pos; ++wp) {
        double dot = 0.0;
        std::vector<double> v(512);
        for (int c = 0; c < 512; ++c) {
          const double kv = __half2float(h_ring[(wp % ring_len) * 576 + c]);
          v[c] = kv;
          dot += __half2float(h_q[(t * H + hd) * 576 + c]) * kv;
        }
        for (int c = 0; c < 64; ++c) {
          dot += __half2float(h_q[(t * H + hd) * 576 + 512 + c]) *
                 __half2float(h_ring[(wp % ring_len) * 576 + 512 + c]);
        }
        scores.push_back(dot * scale);
        vals.push_back(std::move(v));
      }
      // Prefix sparse bank (no dedup!)
      for (int k = 0; k < topk; ++k) {
        const int tk = h_topk[t * topk + k];
        if (tk < 0 || tk > pos) continue;
        double dot = 0.0;
        std::vector<double> v(512);
        for (int c = 0; c < 512; ++c) {
          const double kv = static_cast<double>(h_ci8[tk * 512 + c]) * h_csc[tk * 8 + (c >> 6)];
          v[c] = kv;
          dot += __half2float(h_q[(t * H + hd) * 576 + c]) * kv;
        }
        for (int c = 0; c < 64; ++c) {
          dot += __half2float(h_q[(t * H + hd) * 576 + 512 + c]) *
                 __half2float(h_krope[tk * 64 + c]);
        }
        scores.push_back(dot * scale);
        vals.push_back(std::move(v));
      }
      double mx = -1e30;
      for (double s : scores) mx = std::max(mx, s);
      double sum_e = 0.0;
      std::vector<double> out(512, 0.0);
      for (size_t i = 0; i < scores.size(); ++i) {
        const double e = std::exp(scores[i] - mx);
        sum_e += e;
        for (int c = 0; c < 512; ++c) out[c] += e * vals[i][c];
      }
      for (int c = 0; c < 512; ++c) {
        const float ref = static_cast<float>(out[c] / sum_e);
        const float got = __half2float(got_o[(t * H + hd) * 512 + c]);
        max_err = std::max(max_err, std::fabs(got - ref));
      }
    }
  }
  if (max_err > 5e-3f) {
    std::fprintf(stderr, "Latent576 two-bank err: %g\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] mla_dcp_latent576 two-bank (D=576->512, Split-K): max_err=%.2e\n", max_err);
  cudaFree(dq); cudaFree(dring); cudaFree(dci8); cudaFree(dcsc); cudaFree(dkr);
  cudaFree(dout); cudaFree(dlse); cudaFree(dws);
  cudaFree(dbt); cudaFree(dt2s); cudaFree(dqsl); cudaFree(dsl); cudaFree(dpos); cudaFree(dtk);
}

void test_mxfp4_h6144_i512(OnecatSession sess, OnecatStream stream) {
  const int E = 16, H = 6144, I = 512, topk = 8;
  const float lut[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, 0, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  std::vector<uint8_t> w13c(static_cast<size_t>(E) * 2 * I * (H / 2));
  std::vector<uint8_t> w13s(static_cast<size_t>(E) * 2 * I * (H / 32), 125u);
  std::vector<uint8_t> w2c(static_cast<size_t>(E) * H * (I / 2));
  std::vector<uint8_t> w2s(static_cast<size_t>(E) * H * (I / 32), 125u);
  for (size_t i = 0; i < w13c.size(); ++i) {
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ 0x12345678u;
    w13c[i] = static_cast<uint8_t>((h >> 16) & 0xFFu);
  }
  for (size_t i = 0; i < w2c.size(); ++i) {
    uint32_t h = static_cast<uint32_t>(i) * 2246822519u ^ 0x87654321u;
    w2c[i] = static_cast<uint8_t>((h >> 16) & 0xFFu);
  }

  void *dw13c = nullptr, *dw13s = nullptr, *dw2c = nullptr, *dw2s = nullptr, *dws = nullptr;
  float *dg13 = nullptr, *dg2 = nullptr;
  const size_t ws_bytes = 64u * 1024u * 1024u;
  CHECK_CUDA(cudaMalloc(&dw13c, w13c.size()));
  CHECK_CUDA(cudaMalloc(&dw13s, w13s.size()));
  CHECK_CUDA(cudaMalloc(&dw2c, w2c.size()));
  CHECK_CUDA(cudaMalloc(&dw2s, w2s.size()));
  CHECK_CUDA(cudaMalloc(&dg13, E * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dg2, E * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMemcpy(dw13c, w13c.data(), w13c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw13s, w13s.data(), w13s.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw2c, w2c.data(), w2c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice));

  OnecatMoeMxfp4PrepackDesc p13{dw13c, dw13s, dg13, dws, ws_bytes, E, 2 * I, H};
  OnecatMoeMxfp4PrepackDesc p2{dw2c, dw2s, dg2, dws, ws_bytes, E, H, I};
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p13, stream));
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p2, stream));

  for (int M : {1, 6, 32}) {
    std::vector<half> hx(M * H);
    std::vector<int32_t> hids(M * topk);
    std::vector<float> hws(M * topk);
    for (int i = 0; i < M * H; ++i) hx[i] = __float2half(det_val(i + M * 13, 0.1f));
    for (int t = 0; t < M; ++t) {
      for (int k = 0; k < topk; ++k) {
        hids[t * topk + k] = (t * 3 + k * 2) % E;
        hws[t * topk + k] = 2.5f / topk;
      }
    }
    void* dx = nullptr;
    int32_t* dids = nullptr;
    float *dweights = nullptr, *dout = nullptr;
    CHECK_CUDA(cudaMalloc(&dx, M * H * 2));
    CHECK_CUDA(cudaMalloc(&dids, M * topk * 4));
    CHECK_CUDA(cudaMalloc(&dweights, M * topk * 4));
    CHECK_CUDA(cudaMalloc(&dout, M * H * 4));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), M * H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dids, hids.data(), M * topk * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dweights, hws.data(), M * topk * 4, cudaMemcpyHostToDevice));

    OnecatMoeMxfp4ForwardDesc fdesc{};
    fdesc.hidden_states = dx;
    fdesc.w13_qcodes = dw13c;
    fdesc.w13_qscales = dw13s;
    fdesc.w13_gscales = dg13;
    fdesc.w2_qcodes = dw2c;
    fdesc.w2_qscales = dw2s;
    fdesc.w2_gscales = dg2;
    fdesc.expert_ids = dids;
    fdesc.expert_weights = dweights;
    fdesc.output_fp32 = dout;
    fdesc.workspace = dws;
    fdesc.workspace_bytes = ws_bytes;
    fdesc.num_tokens = M;
    fdesc.num_experts = E;
    fdesc.top_k = topk;
    fdesc.hidden_size = H;
    fdesc.intermediate_size = I;
    fdesc.swiglu_limit = 0.0f;
    CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &fdesc, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<float> got(M * H);
    CHECK_CUDA(cudaMemcpy(got.data(), dout, M * H * 4, cudaMemcpyDeviceToHost));
    // Verify token 0 against exact CPU FP32 reference.
    std::vector<double> ref(H, 0.0);
    const double sc = 0.25;  // E8M0=125 -> 2^(125-127) = 0.25
    for (int k = 0; k < topk; ++k) {
      const int e = hids[k];
      std::vector<float> act(I);
      for (int r = 0; r < I; ++r) {
        double g = 0.0, u = 0.0;
        const uint8_t* gp = &w13c[(static_cast<size_t>(e) * 2 * I + r) * (H / 2)];
        const uint8_t* up = &w13c[(static_cast<size_t>(e) * 2 * I + I + r) * (H / 2)];
        for (int c = 0; c < H; c += 2) {
          const double x0 = __half2float(hx[c]), x1 = __half2float(hx[c + 1]);
          const uint8_t bg = gp[c >> 1], bu = up[c >> 1];
          g += x0 * lut[bg & 0xF] * sc + x1 * lut[bg >> 4] * sc;
          u += x0 * lut[bu & 0xF] * sc + x1 * lut[bu >> 4] * sc;
        }
        const float gf = __half2float(__float2half(static_cast<float>(g)));
        const float uf = __half2float(__float2half(static_cast<float>(u)));
        act[r] = __half2float(__float2half((gf / (1.0f + std::exp(-gf))) * uf * hws[k]));
      }
      for (int r = 0; r < H; ++r) {
        double acc = 0.0;
        const uint8_t* dp = &w2c[(static_cast<size_t>(e) * H + r) * (I / 2)];
        for (int c = 0; c < I; c += 2) {
          const uint8_t bd = dp[c >> 1];
          acc += act[c] * lut[bd & 0xF] * sc + act[c + 1] * lut[bd >> 4] * sc;
        }
        ref[r] += acc;
      }
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int c = 0; c < H; ++c) {
      dot += ref[c] * got[c];
      na += ref[c] * ref[c];
      nb += static_cast<double>(got[c]) * got[c];
    }
    const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    if (cos_sim < 0.9999) {
      std::fprintf(stderr,
                   "MXFP4 H=6144 I=512 M=%d cos=%.6f na=%.6e nb=%.6e ref0=%.4f got0=%.4f ref1=%.4f got1=%.4f\n",
                   M, cos_sim, na, nb, ref[0], got[0], ref[1], got[1]);
      std::exit(1);
    }
    std::printf("[PASS] moe_mxfp4_qpn (H=6144, I=512, topk=8, M=%d): cos=%.6f\n", M, cos_sim);
    cudaFree(dx); cudaFree(dids); cudaFree(dweights); cudaFree(dout);
  }
  cudaFree(dw13c); cudaFree(dw13s); cudaFree(dw2c); cudaFree(dw2s);
  cudaFree(dg13); cudaFree(dg2); cudaFree(dws);
}

void test_latent576_prefill_h64(OnecatSession sess, OnecatStream stream) {
  struct PfCase {
    const char* name;
    int M;
    int kv_len;
    int window_size;
    bool use_kv_cur;
    bool edge_mode;
    int dcp_rank;
  };
  const PfCase cases[] = {
      {"M32_win0_edge", 32, 4096, 0, false, true, 0},
      {"M64_win128_cur_edge", 64, 4096, 128, true, true, 2},
      {"M64_win128_ring", 64, 4096, 128, false, false, 1},
      {"M256_win128_cur", 256, 4096, 128, true, false, 3},
  };
  for (const auto& tc : cases) {
    const int M = tc.M;
    const int H = 16;
    const int dcp = 4;
    const int bs = 16;
    const int topk = 2048;
    const int ring_len = 144;
    const int vblocks = (tc.kv_len + bs - 1) / bs;
    const int pblocks = (vblocks + dcp - 1) / dcp + 4;
    const int vdummy = 999999;
    const int pdummy = pblocks - 1;
    const int tok_off = tc.edge_mode ? 17 : 0;
    const int total_step = M + 32;

    const size_t q_elems = static_cast<size_t>(dcp) * M * H * 576;
    const size_t ci8_elems = static_cast<size_t>(pblocks) * bs * 512;
    const size_t csc_elems = static_cast<size_t>(pblocks) * bs * 8;
    const size_t kr_elems = static_cast<size_t>(pblocks) * bs * 64;
    const size_t ring_elems = static_cast<size_t>(2) * ring_len * 576;
    const size_t kvcur_elems = static_cast<size_t>(total_step) * 576;

    std::vector<half> h_q(q_elems);
    std::vector<half> h_kr(kr_elems);
    std::vector<half> h_ring(ring_elems);
    std::vector<half> h_kvcur(kvcur_elems);
    std::vector<int8_t> h_ci8(ci8_elems);
    std::vector<float> h_csc(csc_elems);
    for (size_t i = 0; i < q_elems; ++i) {
      h_q[i] = __float2half(det_val(static_cast<int>(i) + 11, 0.35f));
    }
    for (size_t i = 0; i < ci8_elems; ++i) {
      h_ci8[i] = static_cast<int8_t>(((i * 37 + 13) % 199) - 99);
    }
    for (size_t i = 0; i < csc_elems; ++i) {
      h_csc[i] =
          (i % 17 == 0) ? 5e-5f : (0.003f + 0.001f * static_cast<float>(i & 7));
    }
    for (size_t i = 0; i < kr_elems; ++i) {
      h_kr[i] = __float2half(det_val(static_cast<int>(i) + 777, 0.35f));
    }
    for (size_t i = 0; i < ring_elems; ++i) {
      h_ring[i] = __float2half(det_val(static_cast<int>(i) + 5555, 0.35f));
    }
    for (size_t i = 0; i < kvcur_elems; ++i) {
      h_kvcur[i] = __float2half(det_val(static_cast<int>(i) + 9999, 0.35f));
    }

    std::vector<int32_t> h_bt(vblocks);
    for (int b = 0; b < vblocks; ++b) {
      h_bt[b] = (tc.edge_mode && b == 3) ? vdummy : b;
    }
    const int num_seqs = tc.edge_mode ? 9 : 1;
    std::vector<int32_t> h_bt_all(static_cast<size_t>(num_seqs) * vblocks);
    for (int s = 0; s < num_seqs; ++s) {
      std::memcpy(h_bt_all.data() + static_cast<size_t>(s) * vblocks,
                  h_bt.data(), h_bt.size() * sizeof(int32_t));
    }
    std::vector<int32_t> h_t2s(M, 0);
    std::vector<int32_t> h_qsl(num_seqs + 1, tok_off);
    std::vector<int32_t> h_slots(num_seqs, 0);
    std::vector<int32_t> h_pos(total_step, 0);
    const int base_pos = std::max(0, tc.kv_len - M);
    if (tc.edge_mode) {
      const int sp[8] = {0, 5, 63, 127, 128, 511, 2047, 0};
      for (int s = 0; s < 8; ++s) {
        h_t2s[s] = s;
        h_qsl[s] = tok_off + s;
        h_slots[s] = s & 1;
        h_pos[tok_off + s] = sp[s];
      }
      h_qsl[8] = tok_off + 8;
      h_qsl[9] = tok_off + M;
      h_slots[8] = 1;
      for (int t = 8; t < M; ++t) {
        h_t2s[t] = 8;
        h_pos[tok_off + t] = std::min(tc.kv_len - 1, base_pos + (t - 8));
      }
    } else {
      h_qsl[0] = tok_off;
      h_qsl[1] = tok_off + M;
      for (int t = 0; t < M; ++t) h_pos[tok_off + t] = base_pos + t;
    }

    std::vector<int32_t> h_topk(static_cast<size_t>(M) * topk, -1);
    for (int t = 0; t < M; ++t) {
      const int p = h_pos[tok_off + t];
      if (tc.edge_mode && t == 7) continue;  // Exercises tot_k == 0 when win==0.
      const int avail = p + 1;
      uint32_t rng = 0x1234567u ^ static_cast<uint32_t>(t * 2654435761u);
      for (int k = 0; k < topk; ++k) {
        if (tc.edge_mode && (k % 13 == 0)) {
          h_topk[static_cast<size_t>(t) * topk + k] = -1;
        } else if (tc.edge_mode && (k % 19 == 0) && avail > 50) {
          h_topk[static_cast<size_t>(t) * topk + k] = 48;  // Duplicate + dummy.
        } else if (avail <= topk) {
          h_topk[static_cast<size_t>(t) * topk + k] = (k < avail) ? k : -1;
        } else {
          rng = rng * 1664525u + 1013904223u;
          h_topk[static_cast<size_t>(t) * topk + k] =
              (k < 256) ? (avail - 256 + k)
                        : static_cast<int>((rng >> 1) %
                                           static_cast<uint32_t>(avail));
        }
      }
    }

    const size_t o_bytes =
        ((static_cast<size_t>(M) * H * 512 * 2 + 255u) & ~size_t(255u));
    const size_t lse_bytes =
        ((static_cast<size_t>(M) * H * 4 + 255u) & ~size_t(255u));
    const int64_t peer_stride = static_cast<int64_t>(o_bytes + lse_bytes);
    const size_t total_out_bytes = static_cast<size_t>(dcp) * peer_stride;

    const size_t o1_bytes =
        ((static_cast<size_t>(1) * H * 512 * 2 + 255u) & ~size_t(255u));
    const size_t lse1_bytes =
        ((static_cast<size_t>(1) * H * 4 + 255u) & ~size_t(255u));
    const int64_t peer_stride_1 = static_cast<int64_t>(o1_bytes + lse1_bytes);
    const size_t total_out1_bytes = static_cast<size_t>(dcp) * peer_stride_1;

    void *dq = nullptr, *dci8 = nullptr, *dcsc = nullptr, *dkr = nullptr;
    void *dring = nullptr, *dkvcur = nullptr, *dout = nullptr, *dws = nullptr;
    void *dq1 = nullptr, *dout1 = nullptr;
    int32_t *dbt = nullptr, *dt2s = nullptr, *dqsl = nullptr;
    int32_t *dsl = nullptr, *dpos = nullptr, *dtk = nullptr;
    CHECK_CUDA(cudaMalloc(&dq, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&dci8, ci8_elems));
    CHECK_CUDA(cudaMalloc(&dcsc, csc_elems * 4));
    CHECK_CUDA(cudaMalloc(&dkr, kr_elems * 2));
    CHECK_CUDA(cudaMalloc(&dring, ring_elems * 2));
    CHECK_CUDA(cudaMalloc(&dkvcur, kvcur_elems * 2));
    CHECK_CUDA(cudaMalloc(&dout, total_out_bytes));
    CHECK_CUDA(cudaMalloc(&dws, 4 * 1024 * 1024));
    CHECK_CUDA(cudaMalloc(&dq1, static_cast<size_t>(dcp) * H * 576 * 2));
    CHECK_CUDA(cudaMalloc(&dout1, total_out1_bytes));
    CHECK_CUDA(cudaMalloc(&dbt, h_bt_all.size() * 4));
    CHECK_CUDA(cudaMalloc(&dt2s, h_t2s.size() * 4));
    CHECK_CUDA(cudaMalloc(&dqsl, h_qsl.size() * 4));
    CHECK_CUDA(cudaMalloc(&dsl, h_slots.size() * 4));
    CHECK_CUDA(cudaMalloc(&dpos, h_pos.size() * 4));
    CHECK_CUDA(cudaMalloc(&dtk, h_topk.size() * 4));

    CHECK_CUDA(cudaMemcpy(dq, h_q.data(), q_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dci8, h_ci8.data(), ci8_elems, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dcsc, h_csc.data(), csc_elems * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dkr, h_kr.data(), kr_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dring, h_ring.data(), ring_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dkvcur, h_kvcur.data(), kvcur_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dbt, h_bt_all.data(), h_bt_all.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dt2s, h_t2s.data(), h_t2s.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dqsl, h_qsl.data(), h_qsl.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsl, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dpos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dtk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));

    OnecatMlaDcpLatent576AttnDesc desc{};
    desc.q_fp16 = dq;
    desc.win_ring_fp16 = (tc.window_size > 0) ? dring : nullptr;
    desc.kv_cur_fp16 = (tc.window_size > 0 && tc.use_kv_cur) ? dkvcur : nullptr;
    desc.c_kv_cache_i8 = dci8;
    desc.c_kv_scales_fp32 = static_cast<const float*>(dcsc);
    desc.k_rope_cache_fp16 = dkr;
    desc.block_table = dbt;
    desc.token_to_seq = dt2s;
    desc.query_start_loc = dqsl;
    desc.state_slots = (tc.window_size > 0) ? dsl : nullptr;
    desc.positions = dpos;
    desc.topk_indices = dtk;
    desc.out_local_fp16 = dout;
    desc.lse_local_fp32 =
        reinterpret_cast<float*>(static_cast<uint8_t*>(dout) + o_bytes);
    desc.workspace = dws;
    desc.workspace_bytes = 4 * 1024 * 1024;
    desc.peer_stride_bytes = peer_stride;
    desc.num_tokens = M;
    desc.token_offset = tok_off;
    desc.local_q_heads = H;
    desc.max_blocks_per_seq = vblocks;
    desc.block_size = bs;
    desc.window_size = tc.window_size;
    desc.win_ring_len = ring_len;
    desc.topk = topk;
    desc.dcp_size = dcp;
    desc.dcp_rank = tc.dcp_rank;
    desc.virtual_dummy_block = vdummy;
    desc.phys_dummy_block = pdummy;
    desc.softmax_scale = 0.0625f;

    CHECK_CUDA(cudaMemset(dout, 0xA5, total_out_bytes));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_OK(onecat_attn_mla_dcp_latent576(sess, &desc, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<uint8_t> got(total_out_bytes);
    CHECK_CUDA(
        cudaMemcpy(got.data(), dout, total_out_bytes, cudaMemcpyDeviceToHost));

    // Compare against the untouched M=1 baseline path for sampled/all tokens.
    std::vector<int> check_toks;
    if (M <= 64) {
      for (int t = 0; t < M; ++t) check_toks.push_back(t);
    } else {
      for (int t : {0, 1, 15, 63, 127, 191, 255}) check_toks.push_back(t);
    }
    float max_o = 0.0f;
    float max_l = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int nans = 0;
    std::vector<half> h_q1(static_cast<size_t>(dcp) * H * 576);
    std::vector<uint8_t> ref1(total_out1_bytes);
    for (int t : check_toks) {
      for (int g = 0; g < dcp; ++g) {
        std::memcpy(
            h_q1.data() + static_cast<size_t>(g) * H * 576,
            h_q.data() + (static_cast<size_t>(g) * M + t) * H * 576,
            static_cast<size_t>(H) * 576 * sizeof(half));
      }
      CHECK_CUDA(cudaMemcpy(dq1, h_q1.data(), h_q1.size() * sizeof(half),
                            cudaMemcpyHostToDevice));
      OnecatMlaDcpLatent576AttnDesc rdesc = desc;
      rdesc.q_fp16 = dq1;
      rdesc.token_to_seq = dt2s + t;
      rdesc.topk_indices = dtk + static_cast<size_t>(t) * topk;
      rdesc.out_local_fp16 = dout1;
      rdesc.lse_local_fp32 =
          reinterpret_cast<float*>(static_cast<uint8_t*>(dout1) + o1_bytes);
      rdesc.peer_stride_bytes = peer_stride_1;
      rdesc.num_tokens = 1;
      rdesc.token_offset = tok_off + t;
      CHECK_CUDA(cudaMemset(dout1, 0x5A, total_out1_bytes));
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_OK(onecat_attn_mla_dcp_latent576(sess, &rdesc, stream));
      CHECK_OK(onecat_stream_sync(stream));
      CHECK_CUDA(cudaMemcpy(ref1.data(), dout1, total_out1_bytes,
                            cudaMemcpyDeviceToHost));
      for (int g = 0; g < dcp; ++g) {
        const half* ro =
            reinterpret_cast<const half*>(ref1.data() + g * peer_stride_1);
        const half* go = reinterpret_cast<const half*>(
            got.data() + g * peer_stride) +
            static_cast<size_t>(t) * H * 512;
        const float* rl = reinterpret_cast<const float*>(
            ref1.data() + g * peer_stride_1 + o1_bytes);
        const float* gl = reinterpret_cast<const float*>(
            got.data() + g * peer_stride + o_bytes) +
            static_cast<size_t>(t) * H;
        for (int i = 0; i < H * 512; ++i) {
          const float a = __half2float(ro[i]);
          const float b = __half2float(go[i]);
          if (!std::isfinite(b)) {
            ++nans;
            continue;
          }
          max_o = std::max(max_o, std::fabs(a - b));
          dot += static_cast<double>(a) * b;
          na += static_cast<double>(a) * a;
          nb += static_cast<double>(b) * b;
        }
        for (int h = 0; h < H; ++h) {
          const float a = rl[h];
          const float b = gl[h];
          if (!std::isfinite(b)) {
            ++nans;
            continue;
          }
          if (a > -1e20f || b > -1e20f) {
            max_l = std::max(max_l, std::fabs(a - b));
          } else if (std::fabs(a - b) > 1.0f) {
            max_l = std::max(max_l, std::fabs(a - b));
          }
        }
      }
    }
    const double cos_sim =
        (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    if (nans > 0 || max_o >= 2e-3f || max_l >= 2e-3f || cos_sim <= 0.99999) {
      std::fprintf(stderr,
                   "Latent576 prefill H64 FAIL (%s): max_o=%.3e max_l=%.3e "
                   "cos=%.8f nans=%d\n",
                   tc.name, max_o, max_l, cos_sim, nans);
      std::exit(1);
    }
    std::printf(
        "[PASS] mla_dcp_latent576_prefill_h64 (%s): max_o=%.2e max_l=%.2e "
        "cos=%.6f\n",
        tc.name, max_o, max_l, cos_sim);

    cudaFree(dq);
    cudaFree(dci8);
    cudaFree(dcsc);
    cudaFree(dkr);
    cudaFree(dring);
    cudaFree(dkvcur);
    cudaFree(dout);
    cudaFree(dws);
    cudaFree(dq1);
    cudaFree(dout1);
    cudaFree(dbt);
    cudaFree(dt2s);
    cudaFree(dqsl);
    cudaFree(dsl);
    cudaFree(dpos);
    cudaFree(dtk);
  }
}

void test_mxfp4_qpngu_bm16_parity(OnecatSession sess, OnecatStream stream) {
  const int E = 32, H = 6144, I = 512, topk = 8, M_PAD = 65;
  const float lut[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6,
                         0, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  std::vector<uint8_t> w13c(static_cast<size_t>(E) * 2 * I * (H / 2));
  std::vector<uint8_t> w13s(static_cast<size_t>(E) * 2 * I * (H / 32));
  std::vector<uint8_t> w2c(static_cast<size_t>(E) * H * (I / 2));
  std::vector<uint8_t> w2s(static_cast<size_t>(E) * H * (I / 32));
  for (size_t i = 0; i < w13c.size(); ++i) {
    const uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ 0x13579BDFu;
    w13c[i] = static_cast<uint8_t>((h >> 16) & 0xFFu);
  }
  for (size_t i = 0; i < w13s.size(); ++i) {
    w13s[i] = static_cast<uint8_t>(122u + ((i * 7u + 3u) % 3u));
  }
  for (size_t i = 0; i < w2c.size(); ++i) {
    const uint32_t h = static_cast<uint32_t>(i) * 2246822519u ^ 0x2468ACE0u;
    w2c[i] = static_cast<uint8_t>((h >> 16) & 0xFFu);
  }
  for (size_t i = 0; i < w2s.size(); ++i) {
    w2s[i] = static_cast<uint8_t>(122u + ((i * 5u + 1u) % 3u));
  }

  void *dw13c = nullptr, *dw13s = nullptr, *dw2c = nullptr, *dw2s = nullptr;
  void *dws = nullptr, *dx = nullptr, *dsh = nullptr;
  float *dg13 = nullptr, *dg2 = nullptr, *dweights = nullptr;
  float *dout = nullptr, *dout_ref = nullptr;
  int32_t* dids = nullptr;
  const size_t ws_bytes = 64u * 1024u * 1024u;
  CHECK_CUDA(cudaMalloc(&dw13c, w13c.size()));
  CHECK_CUDA(cudaMalloc(&dw13s, w13s.size()));
  CHECK_CUDA(cudaMalloc(&dw2c, w2c.size()));
  CHECK_CUDA(cudaMalloc(&dw2s, w2s.size()));
  CHECK_CUDA(cudaMalloc(&dg13, static_cast<size_t>(E) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dg2, static_cast<size_t>(E) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dws, ws_bytes));
  CHECK_CUDA(cudaMalloc(&dx, static_cast<size_t>(M_PAD) * H * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&dsh, static_cast<size_t>(M_PAD) * H * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&dids, static_cast<size_t>(M_PAD) * topk * 4));
  CHECK_CUDA(cudaMalloc(&dweights, static_cast<size_t>(M_PAD) * topk * 4));
  CHECK_CUDA(cudaMalloc(&dout, static_cast<size_t>(M_PAD) * H * 4));
  CHECK_CUDA(cudaMalloc(&dout_ref, static_cast<size_t>(M_PAD) * H * 4));

  CHECK_CUDA(cudaMemcpy(dw13c, w13c.data(), w13c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw13s, w13s.data(), w13s.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw2c, w2c.data(), w2c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice));

  OnecatMoeMxfp4PrepackDesc p13{dw13c, dw13s, dg13, dws, ws_bytes, E, 2 * I, H};
  OnecatMoeMxfp4PrepackDesc p2{dw2c, dw2s, dg2, dws, ws_bytes, E, H, I};
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p13, stream));
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p2, stream));
  OnecatMoeMxfp4QpnGuRepackDesc rdesc{dw13c, dw13s, dws, ws_bytes, E, I, H};
  CHECK_OK(onecat_moe_mxfp4_qpngu_repack(&rdesc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  struct QpnGuCase {
    int M;
    bool use_shared;
    float swiglu_limit;
    bool force_nslice;
  };
  const QpnGuCase cases[] = {
      {17, false, 0.0f, false},
      {24, true, 0.0f, false},
      {32, true, 0.0f, false},
      {48, false, 0.5f, true},
      {64, true, 0.0f, false},
  };

  for (const auto& tc : cases) {
    const int M = tc.M;
    std::vector<half> hx(static_cast<size_t>(M_PAD) * H);
    std::vector<half> hsh(static_cast<size_t>(M_PAD) * H);
    std::vector<int32_t> hids(static_cast<size_t>(M_PAD) * topk);
    std::vector<float> hws(static_cast<size_t>(M_PAD) * topk);
    for (size_t i = 0; i < hx.size(); ++i) {
      hx[i] = __float2half(det_val(static_cast<int>(i) + M * 97, 0.03f));
      hsh[i] = __float2half(det_val(static_cast<int>(i) + M * 211 + 7, 0.1f));
    }
    // Skewed routing: expert 0 gets M_e = min(M, 25) > 16 (25 for M>=32),
    // expert 1 gets 17 ([16,1]), expert 2 gets 16, expert 3 gets 8, experts
    // 28..31 stay empty (M_e = 0).
    for (int t = 0; t < M_PAD; ++t) {
      const int hot0 = std::min(M, 25);
      hids[t * topk + 0] = (t < hot0) ? 0 : (4 + ((t * 5 + 0) % 24));
      hids[t * topk + 1] = (t < std::min(M, 17)) ? 1 : (4 + ((t * 5 + 1) % 24));
      hids[t * topk + 2] = (t < std::min(M, 16)) ? 2 : (4 + ((t * 5 + 2) % 24));
      hids[t * topk + 3] = (t < std::min(M, 8)) ? 3 : (4 + ((t * 5 + 3) % 24));
      for (int k = 4; k < topk; ++k) {
        hids[t * topk + k] = 4 + ((t * 5 + k) % 24);
      }
      float wsum = 0.0f;
      for (int k = 0; k < topk; ++k) {
        hws[t * topk + k] = 0.15f + 0.04f * static_cast<float>((t + k) % topk);
        wsum += hws[t * topk + k];
      }
      for (int k = 0; k < topk; ++k) hws[t * topk + k] *= (2.5f / wsum);
    }

    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dsh, hsh.data(), hsh.size() * sizeof(half),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dids, hids.data(), hids.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dweights, hws.data(), hws.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    OnecatMoeMxfp4QpnGuForwardDesc fdesc{};
    fdesc.w13_qcodes_qpngu = dw13c;
    fdesc.w13_qscales_qpngu = dw13s;
    fdesc.w13_gscales = dg13;
    fdesc.w2_qcodes_qpn = dw2c;
    fdesc.w2_qscales_qpn = dw2s;
    fdesc.w2_gscales = dg2;
    fdesc.hidden_fp16 = dx;
    fdesc.expert_ids = dids;
    fdesc.expert_weights = dweights;
    fdesc.shared_out_fp16 = tc.use_shared ? dsh : nullptr;
    fdesc.moe_out_f32 = dout;
    fdesc.workspace = dws;
    fdesc.workspace_bytes = tc.force_nslice ? (2u * 1024u * 1024u) : ws_bytes;
    fdesc.num_tokens = M;
    fdesc.num_experts = E;
    fdesc.top_k = topk;
    fdesc.hidden_size = H;
    fdesc.intermediate_size = I;
    fdesc.swiglu_limit = tc.swiglu_limit;

    CHECK_CUDA(cudaMemset(dout, 0x7F, static_cast<size_t>(M) * H * 4));
    CHECK_OK(onecat_moe_mxfp4_qpngu_forward_f32(sess, &fdesc, stream));

    OnecatMoeMxfp4QpnGuForwardDesc r64 = fdesc;
    r64.moe_out_f32 = dout_ref;
    r64.workspace_bytes = ws_bytes;
    r64.num_tokens = M_PAD;
    CHECK_CUDA(cudaMemset(dout_ref, 0x7F, static_cast<size_t>(M_PAD) * H * 4));
    CHECK_OK(onecat_moe_mxfp4_qpngu_forward_f32(sess, &r64, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<float> got(static_cast<size_t>(M) * H);
    std::vector<float> ref64(static_cast<size_t>(M) * H);
    CHECK_CUDA(cudaMemcpy(got.data(), dout, got.size() * 4,
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref64.data(), dout_ref, ref64.size() * 4,
                          cudaMemcpyDeviceToHost));

    float max_bm64_err = 0.0f;
    int non_finite = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      if (!std::isfinite(got[i]) || !std::isfinite(ref64[i])) {
        ++non_finite;
        continue;
      }
      max_bm64_err = std::max(max_bm64_err, std::fabs(got[i] - ref64[i]));
    }

    // Verify token 0, hot-expert 2nd-tile token 16, and tail token M-1 vs CPU.
    float max_cpu_err = 0.0f;
    for (int t : {0, 16, M - 1}) {
      std::vector<double> ref(H, 0.0);
      if (tc.use_shared) {
        for (int c = 0; c < H; ++c) {
          ref[c] = static_cast<double>(__half2float(hsh[static_cast<size_t>(t) * H + c]));
        }
      }
      for (int k = 0; k < topk; ++k) {
        const int e = hids[t * topk + k];
        const float prob = hws[t * topk + k];
        std::vector<float> act(I);
        for (int r = 0; r < I; ++r) {
          double g = 0.0, u = 0.0;
          const size_t gr = static_cast<size_t>(e) * 2 * I + r;
          const size_t ur = static_cast<size_t>(e) * 2 * I + I + r;
          const uint8_t* gp = &w13c[gr * (H / 2)];
          const uint8_t* up = &w13c[ur * (H / 2)];
          const uint8_t* gs = &w13s[gr * (H / 32)];
          const uint8_t* us = &w13s[ur * (H / 32)];
          for (int blk = 0; blk < H / 32; ++blk) {
            const double scg = std::ldexp(1.0, static_cast<int>(gs[blk]) - 127);
            const double scu = std::ldexp(1.0, static_cast<int>(us[blk]) - 127);
            for (int j = 0; j < 32; j += 2) {
              const int c = blk * 32 + j;
              const double x0 = __half2float(hx[static_cast<size_t>(t) * H + c]);
              const double x1 =
                  __half2float(hx[static_cast<size_t>(t) * H + c + 1]);
              const uint8_t bg = gp[c >> 1], bu = up[c >> 1];
              g += (x0 * lut[bg & 0xF] + x1 * lut[bg >> 4]) * scg;
              u += (x0 * lut[bu & 0xF] + x1 * lut[bu >> 4]) * scu;
            }
          }
          float gf = __half2float(__float2half(static_cast<float>(g)));
          float uf = __half2float(__float2half(static_cast<float>(u)));
          if (tc.swiglu_limit > 0.0f) {
            gf = std::min(gf, tc.swiglu_limit);
            uf = std::min(std::max(uf, -tc.swiglu_limit), tc.swiglu_limit);
          }
          act[r] = __half2float(
              __float2half((gf / (1.0f + std::exp(-gf))) * uf * prob));
        }
        for (int r = 0; r < H; ++r) {
          double acc = 0.0;
          const size_t dr = static_cast<size_t>(e) * H + r;
          const uint8_t* dp = &w2c[dr * (I / 2)];
          const uint8_t* ds = &w2s[dr * (I / 32)];
          for (int blk = 0; blk < I / 32; ++blk) {
            const double scd = std::ldexp(1.0, static_cast<int>(ds[blk]) - 127);
            for (int j = 0; j < 32; j += 2) {
              const int c = blk * 32 + j;
              const uint8_t bd = dp[c >> 1];
              acc += (act[c] * lut[bd & 0xF] + act[c + 1] * lut[bd >> 4]) * scd;
            }
          }
          ref[r] += acc;
        }
      }
      for (int c = 0; c < H; ++c) {
        max_cpu_err = std::max(
            max_cpu_err,
            std::fabs(got[static_cast<size_t>(t) * H + c] -
                      static_cast<float>(ref[c])));
      }
    }

    if (non_finite > 0 || max_bm64_err > 1e-3f || max_cpu_err > 1e-3f) {
      std::fprintf(
          stderr,
          "QPN_GU BM16 FAIL (M=%d, hot=%d, sh=%d, lim=%.1f, nsl=%d): "
          "bm64_err=%.3e cpu_err=%.3e non_finite=%d\n",
          M, std::min(M, 25), tc.use_shared ? 1 : 0, tc.swiglu_limit,
          tc.force_nslice ? 1 : 0, max_bm64_err, max_cpu_err, non_finite);
      std::exit(1);
    }
    std::printf(
        "[PASS] moe_mxfp4_qpngu BM16 parity (M=%d, hot_Me=%d, sh=%d, "
        "nslice=%d): bm64_err=%.2e, cpu_err=%.2e\n",
        M, std::min(M, 25), tc.use_shared ? 1 : 0, tc.force_nslice ? 1 : 0,
        max_bm64_err, max_cpu_err);
  }

  cudaFree(dw13c); cudaFree(dw13s); cudaFree(dw2c); cudaFree(dw2s);
  cudaFree(dg13); cudaFree(dg2); cudaFree(dws); cudaFree(dx);
  cudaFree(dsh); cudaFree(dids); cudaFree(dweights);
  cudaFree(dout); cudaFree(dout_ref);
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  test_damp_gate(stream);
  test_hadamard_indexer_prep(stream);
  test_latent576_two_bank(sess, stream);
  test_latent576_prefill_h64(sess, stream);
  test_mxfp4_h6144_i512(sess, stream);
  test_mxfp4_qpngu_bm16_parity(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
