// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Phase 4C: Asymmetric K8V4 KV Codec (arch-neutral, SM70/SM86).
// K: INT8 group-64 + FP16 scales. V: packed NVFP4 E2M1 group-16 + FP8 E4M3 scales.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python / getenv. Pure C ABI.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                  \
  do {                                                                    \
    cudaError_t _e = (expr);                                              \
    if (_e != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(_e));                               \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

#define CHECK_OC(expr)                                                    \
  do {                                                                    \
    OnecatStatus _s = (expr);                                             \
    if (_s != ONECAT_OK) {                                                \
      std::fprintf(stderr, "Onecat error %s:%d: status=%d msg=%s\n",      \
                   __FILE__, __LINE__, static_cast<int>(_s),              \
                   onecat_last_error());                                  \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

namespace {

constexpr int32_t kD = 128;
constexpr int32_t kHq = 16;
constexpr int32_t kHkv = 1;
constexpr int32_t kBlockSize = 16;
constexpr int32_t kPrefill = 256;
constexpr int32_t kNumBlocks = 17;  // prefill: 16 blocks + decode block 16
constexpr float kEps = 1e-6f;
const double kScale = 1.0 / std::sqrt(static_cast<double>(kD));
constexpr double kCosMin = 0.99;
// E2M1 largest half-step is 1.0/6.0 of group max_abs (= 0.25 for [-1.5, 1.5]),
// realized at causal pos=0 where attention weight is 1.0, plus FP16 rounding.
constexpr double kMaxAbs = 0.26;

void sync() { CHECK_CUDA(cudaDeviceSynchronize()); }

void h2d(void* dst, const void* src, size_t bytes) {
  CHECK_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void d2h(void* dst, const void* src, size_t bytes) {
  CHECK_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

// Weightless RMSNorm (d_ones) in FP64: x * rsqrt(mean(x^2) + eps).
void rmsnorm_head(const __half* src, double* dst, int32_t d) {
  double sq = 0.0;
  for (int32_t i = 0; i < d; ++i) {
    const double x = static_cast<double>(__half2float(src[i]));
    sq += x * x;
  }
  const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(d) + kEps);
  for (int32_t i = 0; i < d; ++i) {
    dst[i] = static_cast<double>(__half2float(src[i])) * rstd;
  }
}

double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Compare device attention output (queries are token indices == positions,
// causal) against a CPU FP32/double reference built from normed Q/K and
// raw V. `gated` applies out *= sigmoid(gate) per element.
void check_attention(const char* name, const std::vector<double>& qn,
                     const std::vector<double>& kn,
                     const std::vector<double>& va,
                     const std::vector<__half>& gate_all,
                     const std::vector<int32_t>& queries, bool gated,
                     const std::vector<__half>& actual) {
  std::vector<double> ref;
  ref.reserve(queries.size() * static_cast<size_t>(kHq) * kD);
  for (int32_t qi : queries) {
    for (int32_t h = 0; h < kHq; ++h) {
      std::vector<double> scores;
      scores.reserve(static_cast<size_t>(qi) + 1);
      for (int32_t kv = 0; kv <= qi; ++kv) {
        double dot = 0.0;
        const double* q = &qn[(static_cast<size_t>(qi) * kHq + h) * kD];
        const double* k = &kn[static_cast<size_t>(kv) * kD];
        for (int32_t d = 0; d < kD; ++d) dot += q[d] * k[d];
        scores.push_back(kScale * dot);
      }
      double m = scores[0];
      for (double s : scores) m = std::max(m, s);
      double sum = 0.0;
      std::vector<double> p(scores.size());
      for (size_t i = 0; i < scores.size(); ++i) {
        p[i] = std::exp(scores[i] - m);
        sum += p[i];
      }
      std::vector<double> acc(static_cast<size_t>(kD), 0.0);
      for (size_t i = 0; i < p.size(); ++i) {
        const double w = p[i] / sum;
        const double* v = &va[i * static_cast<size_t>(kD)];
        for (int32_t d = 0; d < kD; ++d) acc[d] += w * v[d];
      }
      for (int32_t d = 0; d < kD; ++d) {
        double out = acc[d];
        if (gated) {
          const __half g =
              gate_all[(static_cast<size_t>(qi) * kHq + h) * kD + d];
          out *= sigmoid_d(static_cast<double>(__half2float(g)));
        }
        ref.push_back(out);
      }
    }
  }
  if (ref.size() != actual.size()) {
    std::fprintf(stderr, "[FAIL] %s: size %zu != %zu\n", name, ref.size(),
                 actual.size());
    std::exit(1);
  }
  double dot = 0.0, na = 0.0, nb = 0.0, worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double a = static_cast<double>(__half2float(actual[i]));
    const double b = ref[i];
    if (!std::isfinite(a) || !std::isfinite(b)) {
      std::fprintf(stderr, "[FAIL] %s: non-finite at %zu (got %g ref %g)\n",
                   name, i, a, b);
      std::exit(1);
    }
    dot += a * b;
    na += a * a;
    nb += b * b;
    worst = std::max(worst, std::abs(a - b));
  }
  const double cos = (na > 0.0 && nb > 0.0)
                         ? dot / (std::sqrt(na) * std::sqrt(nb))
                         : 0.0;
  if (cos < kCosMin || worst > kMaxAbs) {
    std::fprintf(stderr,
                 "[FAIL] %s: cos=%.6f (< %.2f) max_abs=%.4f (> %.2f)\n",
                 name, cos, kCosMin, worst, kMaxAbs);
    std::exit(1);
  }
  std::printf("[PASS] %s: cos=%.6f max_abs=%.4f (n=%zu)\n", name, cos, worst,
              ref.size());
}

OnecatQkNormRopeKvDesc make_write_desc(void* q, void* k, const void* v,
                                       const void* ones, void* k_cache,
                                       void* v_cache, void* k_scales,
                                       void* v_scales,
                                       const int32_t* positions,
                                       const int32_t* slots,
                                       int32_t num_tokens) {
  OnecatQkNormRopeKvDesc d{};
  d.q = q;
  d.k = k;
  d.v = v;
  d.q_norm_w = ones;
  d.k_norm_w = ones;
  d.cos_sin_cache = nullptr;
  d.positions = positions;
  d.slot_mapping = slots;
  d.k_cache = k_cache;
  d.v_cache = v_cache;
  d.k_scales = k_scales;
  d.v_scales = v_scales;
  d.num_tokens = num_tokens;
  d.num_q_heads = kHq;
  d.num_kv_heads = kHkv;
  d.head_dim = kD;
  d.rotary_dim = 0;  // NoPE global layer
  d.block_size = kBlockSize;
  d.rms_eps = kEps;
  d.gemma_norm = false;
  d.neox_style = false;
  d.kv_codec = ONECAT_KV_K8V4;
  return d;
}

OnecatPagedAttnDesc make_attn_desc(const void* q, const void* k_cache,
                                   const void* v_cache,
                                   const void* k_scales,
                                   const void* v_scales,
                                   const int32_t* block_table,
                                   const int32_t* seq_lens,
                                   const int32_t* query_start_loc,
                                   void* output, int32_t num_tokens,
                                   int32_t max_kv_len,
                                   int32_t max_blocks_per_seq) {
  OnecatPagedAttnDesc d{};
  d.q = q;
  d.k_cache = k_cache;
  d.v_cache = v_cache;
  d.k_scales = k_scales;
  d.v_scales = v_scales;
  d.block_table = block_table;
  d.seq_lens = seq_lens;
  d.query_start_loc = query_start_loc;
  d.output = output;
  d.workspace = nullptr;
  d.workspace_bytes = 0;
  d.num_seqs = 1;
  d.num_tokens = num_tokens;
  d.max_q_len = num_tokens;
  d.max_kv_len = max_kv_len;
  d.max_blocks_per_seq = max_blocks_per_seq;
  d.num_q_heads = kHq;
  d.num_kv_heads = kHkv;
  d.head_dim = kD;
  d.block_size = kBlockSize;
  d.sliding_window = 0;
  d.softmax_scale = static_cast<float>(kScale);
  d.kv_codec = ONECAT_KV_K8V4;
  d.is_causal = true;
  return d;
}

// Test 1: K8V4 write -> paged attention round-trip (prefill + decode).
void test_roundtrip(OnecatSession sess, OnecatStream stream) {
  std::printf("[RUN ] test_roundtrip K8V4 D=%d Hq=%d Hkv=%d B=%d\n", kD, kHq,
              kHkv, kBlockSize);
  const int32_t total = kPrefill + 1;  // 65 tokens incl. decode

  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<__half> h_q(static_cast<size_t>(total) * kHq * kD);
  std::vector<__half> h_k(static_cast<size_t>(total) * kHkv * kD);
  std::vector<__half> h_v(static_cast<size_t>(total) * kHkv * kD);
  std::vector<__half> h_gate(static_cast<size_t>(total) * kHq * kD);
  for (auto& x : h_q) x = __float2half(dist(rng));
  for (auto& x : h_k) x = __float2half(dist(rng));
  for (auto& x : h_v) x = __float2half(dist(rng));
  for (auto& x : h_gate) x = __float2half(dist(rng));

  // CPU FP32 reference inputs (normed Q/K, raw V).
  std::vector<double> qn(static_cast<size_t>(total) * kHq * kD);
  std::vector<double> kn(static_cast<size_t>(total) * kD);
  std::vector<double> va(static_cast<size_t>(total) * kD);
  for (int32_t t = 0; t < total; ++t) {
    for (int32_t h = 0; h < kHq; ++h) {
      rmsnorm_head(&h_q[(static_cast<size_t>(t) * kHq + h) * kD],
                   &qn[(static_cast<size_t>(t) * kHq + h) * kD], kD);
    }
    rmsnorm_head(&h_k[static_cast<size_t>(t) * kD], &kn[static_cast<size_t>(t) * kD], kD);
    for (int32_t d = 0; d < kD; ++d) {
      va[static_cast<size_t>(t) * kD + d] =
          static_cast<double>(__half2float(h_v[static_cast<size_t>(t) * kD + d]));
    }
  }

  const size_t k_cache_bytes = static_cast<size_t>(kNumBlocks) * kBlockSize * kHkv * kD;
  const size_t v_cache_bytes = static_cast<size_t>(kNumBlocks) * kBlockSize * kHkv * (kD / 2);
  const size_t k_scales_bytes = static_cast<size_t>(kNumBlocks) * kBlockSize * kHkv * (kD / 64) * sizeof(__half);
  const size_t v_scales_bytes = static_cast<size_t>(kNumBlocks) * kBlockSize * kHkv * (kD / 16);
  void *d_k_cache = nullptr, *d_v_cache = nullptr, *d_k_scales = nullptr,
       *d_v_scales = nullptr, *d_ones = nullptr;
  CHECK_CUDA(cudaMalloc(&d_k_cache, k_cache_bytes));
  CHECK_CUDA(cudaMalloc(&d_v_cache, v_cache_bytes));
  CHECK_CUDA(cudaMalloc(&d_k_scales, k_scales_bytes));
  CHECK_CUDA(cudaMalloc(&d_v_scales, v_scales_bytes));
  CHECK_CUDA(cudaMalloc(&d_ones, static_cast<size_t>(kD) * sizeof(__half)));
  CHECK_CUDA(cudaMemset(d_k_cache, 0, k_cache_bytes));
  CHECK_CUDA(cudaMemset(d_v_cache, 0, v_cache_bytes));
  CHECK_CUDA(cudaMemset(d_k_scales, 0, k_scales_bytes));
  CHECK_CUDA(cudaMemset(d_v_scales, 0, v_scales_bytes));
  std::vector<__half> h_ones(static_cast<size_t>(kD), __float2half(1.0f));
  h2d(d_ones, h_ones.data(), h_ones.size() * sizeof(__half));

  auto alloc_half = [](size_t n) {
    void* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, n * sizeof(__half)));
    return p;
  };
  auto alloc_i32 = [](size_t n) {
    void* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, n * sizeof(int32_t)));
    return p;
  };

  // ---- Prefill: q_len=64, slots 0..63 (blocks 0..3) ----
  void* d_q = alloc_half(static_cast<size_t>(kPrefill) * kHq * kD);
  void* d_k = alloc_half(static_cast<size_t>(kPrefill) * kHkv * kD);
  void* d_v = alloc_half(static_cast<size_t>(kPrefill) * kHkv * kD);
  void* d_gate = alloc_half(static_cast<size_t>(kPrefill) * kHq * kD);
  void* d_out = alloc_half(static_cast<size_t>(kPrefill) * kHq * kD);
  h2d(d_q, h_q.data(), static_cast<size_t>(kPrefill) * kHq * kD * sizeof(__half));
  h2d(d_k, h_k.data(), static_cast<size_t>(kPrefill) * kHkv * kD * sizeof(__half));
  h2d(d_v, h_v.data(), static_cast<size_t>(kPrefill) * kHkv * kD * sizeof(__half));
  h2d(d_gate, h_gate.data(), static_cast<size_t>(kPrefill) * kHq * kD * sizeof(__half));
  std::vector<int32_t> h_pos(static_cast<size_t>(kPrefill));
  std::vector<int32_t> h_slots(static_cast<size_t>(kPrefill));
  for (int32_t i = 0; i < kPrefill; ++i) {
    h_pos[i] = i;
    h_slots[i] = i;
  }
  void* d_pos = alloc_i32(kPrefill);
  void* d_slots = alloc_i32(kPrefill);
  h2d(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t));
  h2d(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t));
  sync();
  OnecatQkNormRopeKvDesc wd = make_write_desc(
      d_q, d_k, d_v, d_ones, d_k_cache, d_v_cache, d_k_scales, d_v_scales,
      static_cast<const int32_t*>(d_pos),
      static_cast<const int32_t*>(d_slots), kPrefill);
  CHECK_OC(onecat_qk_norm_rope_kv_write(&wd, stream));
  sync();

  constexpr int32_t kPreBlocks = kPrefill / kBlockSize;
  std::vector<int32_t> bt_pre(kPreBlocks);
  for (int32_t i = 0; i < kPreBlocks; ++i) bt_pre[i] = i;
  const int32_t seq_pre[] = {kPrefill};
  const int32_t qsl_pre[] = {0, kPrefill};
  void* d_bt = alloc_i32(kPreBlocks);
  void* d_seq = alloc_i32(1);
  void* d_qsl = alloc_i32(2);
  h2d(d_bt, bt_pre.data(), bt_pre.size() * sizeof(int32_t));
  h2d(d_seq, seq_pre, sizeof(seq_pre));
  h2d(d_qsl, qsl_pre, sizeof(qsl_pre));
  constexpr size_t kWsBytes = 8u * 1024u * 1024u;
  void* d_ws = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ws, kWsBytes));
  OnecatPagedAttnDesc ad = make_attn_desc(
      d_q, d_k_cache, d_v_cache, d_k_scales, d_v_scales,
      static_cast<const int32_t*>(d_bt), static_cast<const int32_t*>(d_seq),
      static_cast<const int32_t*>(d_qsl), d_out, kPrefill, kPrefill, kPreBlocks);
  std::vector<int32_t> queries_pre;
  for (int32_t i = 0; i < kPrefill; ++i) queries_pre.push_back(i);
  std::vector<__half> h_out(static_cast<size_t>(kPrefill) * kHq * kD);
  CHECK_OC(onecat_paged_attention_gated_fp16(sess, &ad, nullptr, stream));
  sync();
  d2h(h_out.data(), d_out, h_out.size() * sizeof(__half));
  check_attention("prefill ungated unsplit", qn, kn, va, h_gate, queries_pre,
                  false, h_out);
  ad.workspace = d_ws;
  ad.workspace_bytes = kWsBytes;
  CHECK_OC(onecat_paged_attention_gated_fp16(sess, &ad, nullptr, stream));
  sync();
  d2h(h_out.data(), d_out, h_out.size() * sizeof(__half));
  check_attention("prefill ungated split_kv", qn, kn, va, h_gate, queries_pre,
                  false, h_out);
  CHECK_OC(onecat_paged_attention_gated_fp16(sess, &ad, d_gate, stream));
  sync();
  d2h(h_out.data(), d_out, h_out.size() * sizeof(__half));
  check_attention("prefill gated split_kv", qn, kn, va, h_gate, queries_pre,
                  true, h_out);

  // ---- Decode: 1 token at pos=64, slot 64 (block 4, crosses boundary) ----
  void* d_q2 = alloc_half(static_cast<size_t>(kHq) * kD);
  void* d_k2 = alloc_half(static_cast<size_t>(kHkv) * kD);
  void* d_v2 = alloc_half(static_cast<size_t>(kHkv) * kD);
  void* d_gate2 = alloc_half(static_cast<size_t>(kHq) * kD);
  void* d_out2 = alloc_half(static_cast<size_t>(kHq) * kD);
  const size_t dec_off = static_cast<size_t>(kPrefill) * kHq * kD;
  const size_t dec_kv_off = static_cast<size_t>(kPrefill) * kHkv * kD;
  h2d(d_q2, h_q.data() + dec_off, static_cast<size_t>(kHq) * kD * sizeof(__half));
  h2d(d_k2, h_k.data() + dec_kv_off, static_cast<size_t>(kHkv) * kD * sizeof(__half));
  h2d(d_v2, h_v.data() + dec_kv_off, static_cast<size_t>(kHkv) * kD * sizeof(__half));
  h2d(d_gate2, h_gate.data() + dec_off, static_cast<size_t>(kHq) * kD * sizeof(__half));
  const int32_t pos_dec[] = {kPrefill};
  const int32_t slot_dec[] = {kPrefill};
  void* d_pos2 = alloc_i32(1);
  void* d_slots2 = alloc_i32(1);
  h2d(d_pos2, pos_dec, sizeof(pos_dec));
  h2d(d_slots2, slot_dec, sizeof(slot_dec));
  sync();
  OnecatQkNormRopeKvDesc wd2 = make_write_desc(
      d_q2, d_k2, d_v2, d_ones, d_k_cache, d_v_cache, d_k_scales, d_v_scales,
      static_cast<const int32_t*>(d_pos2),
      static_cast<const int32_t*>(d_slots2), 1);
  CHECK_OC(onecat_qk_norm_rope_kv_write(&wd2, stream));
  sync();

  std::vector<int32_t> bt_dec(kNumBlocks);
  for (int32_t i = 0; i < kNumBlocks; ++i) bt_dec[i] = i;
  const int32_t seq_dec[] = {kPrefill + 1};
  const int32_t qsl_dec[] = {0, 1};
  void* d_bt2 = alloc_i32(kNumBlocks);
  void* d_seq2 = alloc_i32(1);
  void* d_qsl2 = alloc_i32(2);
  h2d(d_bt2, bt_dec.data(), bt_dec.size() * sizeof(int32_t));
  h2d(d_seq2, seq_dec, sizeof(seq_dec));
  h2d(d_qsl2, qsl_dec, sizeof(qsl_dec));
  OnecatPagedAttnDesc ad2 = make_attn_desc(
      d_q2, d_k_cache, d_v_cache, d_k_scales, d_v_scales,
      static_cast<const int32_t*>(d_bt2), static_cast<const int32_t*>(d_seq2),
      static_cast<const int32_t*>(d_qsl2), d_out2, 1, kPrefill + 1, kNumBlocks);
  std::vector<__half> h_out2(static_cast<size_t>(kHq) * kD);
  CHECK_OC(onecat_paged_attention_gated_fp16(sess, &ad2, nullptr, stream));
  sync();
  d2h(h_out2.data(), d_out2, h_out2.size() * sizeof(__half));
  check_attention("decode ungated", qn, kn, va, h_gate, {kPrefill}, false,
                  h_out2);
  CHECK_OC(onecat_paged_attention_gated_fp16(sess, &ad2, d_gate2, stream));
  sync();
  d2h(h_out2.data(), d_out2, h_out2.size() * sizeof(__half));
  check_attention("decode gated", qn, kn, va, h_gate, {kPrefill}, true,
                  h_out2);

  for (void* p : {d_q, d_k, d_v, d_gate, d_out, d_q2, d_k2, d_v2, d_gate2,
                  d_out2, d_pos, d_slots, d_pos2, d_slots2, d_bt, d_seq,
                  d_qsl, d_bt2, d_seq2, d_qsl2, d_ws, d_k_cache, d_v_cache,
                  d_k_scales, d_v_scales, d_ones}) {
    cudaFree(p);
  }
}

// Test 2: asymmetric tiered pack/unpack round-trip (K8V4 planes).
void test_tiered_pack(OnecatStream stream) {
  std::printf("[RUN ] test_tiered_pack K8V4 asymmetric\n");
  constexpr int32_t kLayers = 2;
  constexpr int32_t kTotalBlocks = 4;
  constexpr int32_t kBatch = 2;
  constexpr int32_t kData = 2048, kVData = 1024, kScale = 64, kVScale = 128;
  const int32_t ids_host[kBatch] = {3, 1};

  std::vector<void*> k_ptrs(kLayers), v_ptrs(kLayers), ks_ptrs(kLayers),
      vs_ptrs(kLayers);
  std::vector<std::vector<uint8_t>> ref_k(kLayers), ref_v(kLayers),
      ref_ks(kLayers), ref_vs(kLayers);
  for (int32_t l = 0; l < kLayers; ++l) {
    auto fill = [&](std::vector<uint8_t>& ref, size_t bytes, uint32_t mul,
                    uint32_t seed) {
      ref.resize(bytes);
      for (size_t i = 0; i < bytes; ++i) {
        ref[i] = static_cast<uint8_t>(
            (i * mul + static_cast<size_t>(l) * 31 + seed) & 0xFF);
      }
    };
    fill(ref_k[l], static_cast<size_t>(kTotalBlocks) * kData, 13, 7);
    fill(ref_v[l], static_cast<size_t>(kTotalBlocks) * kVData, 17, 3);
    fill(ref_ks[l], static_cast<size_t>(kTotalBlocks) * kScale, 7, 11);
    fill(ref_vs[l], static_cast<size_t>(kTotalBlocks) * kVScale, 11, 5);
    CHECK_CUDA(cudaMalloc(&k_ptrs[l], ref_k[l].size()));
    CHECK_CUDA(cudaMalloc(&v_ptrs[l], ref_v[l].size()));
    CHECK_CUDA(cudaMalloc(&ks_ptrs[l], ref_ks[l].size()));
    CHECK_CUDA(cudaMalloc(&vs_ptrs[l], ref_vs[l].size()));
    h2d(k_ptrs[l], ref_k[l].data(), ref_k[l].size());
    h2d(v_ptrs[l], ref_v[l].data(), ref_v[l].size());
    h2d(ks_ptrs[l], ref_ks[l].data(), ref_ks[l].size());
    h2d(vs_ptrs[l], ref_vs[l].data(), ref_vs[l].size());
  }

  void *d_k_ptrs = nullptr, *d_v_ptrs = nullptr, *d_ks_ptrs = nullptr,
       *d_vs_ptrs = nullptr, *d_ids = nullptr, *d_stage = nullptr;
  CHECK_CUDA(cudaMalloc(&d_k_ptrs, kLayers * sizeof(void*)));
  CHECK_CUDA(cudaMalloc(&d_v_ptrs, kLayers * sizeof(void*)));
  CHECK_CUDA(cudaMalloc(&d_ks_ptrs, kLayers * sizeof(void*)));
  CHECK_CUDA(cudaMalloc(&d_vs_ptrs, kLayers * sizeof(void*)));
  CHECK_CUDA(cudaMalloc(&d_ids, kBatch * sizeof(int32_t)));
  h2d(d_k_ptrs, k_ptrs.data(), kLayers * sizeof(void*));
  h2d(d_v_ptrs, v_ptrs.data(), kLayers * sizeof(void*));
  h2d(d_ks_ptrs, ks_ptrs.data(), kLayers * sizeof(void*));
  h2d(d_vs_ptrs, vs_ptrs.data(), kLayers * sizeof(void*));
  h2d(d_ids, ids_host, kBatch * sizeof(int32_t));
  const int32_t layer_stride = kData + kVData + kScale + kVScale;
  const size_t block_stride = static_cast<size_t>(kLayers) * layer_stride;
  CHECK_CUDA(cudaMalloc(&d_stage, static_cast<size_t>(kBatch) * block_stride));
  CHECK_CUDA(cudaMemset(d_stage, 0, static_cast<size_t>(kBatch) * block_stride));

  OnecatTieredKvPackDesc desc{};
  desc.layer_k_ptrs = static_cast<void* const*>(d_k_ptrs);
  desc.layer_v_ptrs = static_cast<void* const*>(d_v_ptrs);
  desc.layer_ks_ptrs = static_cast<void* const*>(d_ks_ptrs);
  desc.layer_vs_ptrs = static_cast<void* const*>(d_vs_ptrs);
  desc.phys_block_ids = static_cast<const int32_t*>(d_ids);
  desc.packed_staging = d_stage;
  desc.num_blocks = kBatch;
  desc.num_layers = kLayers;
  desc.data_bytes_per_block = kData;
  desc.scale_bytes_per_block = kScale;
  desc.v_data_bytes_per_block = kVData;
  desc.v_scale_bytes_per_block = kVScale;
  desc.pack_to_staging = 1;
  sync();
  CHECK_OC(onecat_tiered_kv_pack_blocks(&desc, stream));
  sync();

  for (int32_t l = 0; l < kLayers; ++l) {
    CHECK_CUDA(cudaMemset(k_ptrs[l], 0, ref_k[l].size()));
    CHECK_CUDA(cudaMemset(v_ptrs[l], 0, ref_v[l].size()));
    CHECK_CUDA(cudaMemset(ks_ptrs[l], 0, ref_ks[l].size()));
    CHECK_CUDA(cudaMemset(vs_ptrs[l], 0, ref_vs[l].size()));
  }
  desc.pack_to_staging = 0;
  sync();
  CHECK_OC(onecat_tiered_kv_pack_blocks(&desc, stream));
  sync();

  for (int32_t l = 0; l < kLayers; ++l) {
    std::vector<uint8_t> got_k(ref_k[l].size()), got_v(ref_v[l].size()),
        got_ks(ref_ks[l].size()), got_vs(ref_vs[l].size());
    d2h(got_k.data(), k_ptrs[l], got_k.size());
    d2h(got_v.data(), v_ptrs[l], got_v.size());
    d2h(got_ks.data(), ks_ptrs[l], got_ks.size());
    d2h(got_vs.data(), vs_ptrs[l], got_vs.size());
    for (int32_t b = 0; b < kBatch; ++b) {
      const int32_t pb = ids_host[b];
      const size_t ok = static_cast<size_t>(pb) * kData;
      const size_t ov = static_cast<size_t>(pb) * kVData;
      const size_t osk = static_cast<size_t>(pb) * kScale;
      const size_t ovs = static_cast<size_t>(pb) * kVScale;
      if (std::memcmp(got_k.data() + ok, ref_k[l].data() + ok, kData) != 0 ||
          std::memcmp(got_v.data() + ov, ref_v[l].data() + ov, kVData) != 0 ||
          std::memcmp(got_ks.data() + osk, ref_ks[l].data() + osk, kScale) != 0 ||
          std::memcmp(got_vs.data() + ovs, ref_vs[l].data() + ovs, kVScale) != 0) {
        std::fprintf(stderr, "[FAIL] tiered pack layer=%d block=%d plane mismatch\n",
                     l, pb);
        std::exit(1);
      }
    }
    // Untouched blocks 0 and 2 must stay zero.
    const std::vector<uint8_t> zeros(kData, 0);
    for (int32_t pb : {0, 2}) {
      const size_t ok = static_cast<size_t>(pb) * kData;
      const size_t ov = static_cast<size_t>(pb) * kVData;
      const size_t osk = static_cast<size_t>(pb) * kScale;
      const size_t ovs = static_cast<size_t>(pb) * kVScale;
      if (std::memcmp(got_k.data() + ok, zeros.data(), kData) != 0 ||
          std::memcmp(got_v.data() + ov, zeros.data(), kVData) != 0 ||
          std::memcmp(got_ks.data() + osk, zeros.data(), kScale) != 0 ||
          std::memcmp(got_vs.data() + ovs, zeros.data(), kVScale) != 0) {
        std::fprintf(stderr, "[FAIL] tiered pack layer=%d block=%d not zero\n",
                     l, pb);
        std::exit(1);
      }
    }
  }
  for (int32_t l = 0; l < kLayers; ++l) {
    cudaFree(k_ptrs[l]);
    cudaFree(v_ptrs[l]);
    cudaFree(ks_ptrs[l]);
    cudaFree(vs_ptrs[l]);
  }
  cudaFree(d_k_ptrs);
  cudaFree(d_v_ptrs);
  cudaFree(d_ks_ptrs);
  cudaFree(d_vs_ptrs);
  cudaFree(d_ids);
  cudaFree(d_stage);
  std::printf("[PASS] test_tiered_pack: bit-exact K/V/Ks/Vs for blocks [3,1]\n");
}

// Test 3: head_dim=96 (not multiple of 64) must be rejected by the write.
void test_head_dim_guard(OnecatStream stream) {
  std::printf("[RUN ] test_head_dim_guard head_dim=96\n");
  constexpr int32_t d = 96;
  void *q = nullptr, *k = nullptr, *v = nullptr, *kc = nullptr, *vc = nullptr,
       *ks = nullptr, *vs = nullptr, *slots = nullptr;
  CHECK_CUDA(cudaMalloc(&q, static_cast<size_t>(d) * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&k, static_cast<size_t>(d) * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&v, static_cast<size_t>(d) * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&kc, static_cast<size_t>(kBlockSize) * d));
  CHECK_CUDA(cudaMalloc(&vc, static_cast<size_t>(kBlockSize) * d));
  CHECK_CUDA(cudaMalloc(&ks, static_cast<size_t>(kBlockSize) * 2 * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&vs, static_cast<size_t>(kBlockSize) * 8));
  CHECK_CUDA(cudaMalloc(&slots, sizeof(int32_t)));
  const int32_t slot = 0;
  h2d(slots, &slot, sizeof(int32_t));
  OnecatQkNormRopeKvDesc desc{};
  desc.q = q;
  desc.k = k;
  desc.v = v;
  desc.q_norm_w = nullptr;
  desc.k_norm_w = nullptr;
  desc.cos_sin_cache = nullptr;
  desc.positions = nullptr;
  desc.slot_mapping = static_cast<const int32_t*>(slots);
  desc.k_cache = kc;
  desc.v_cache = vc;
  desc.k_scales = ks;
  desc.v_scales = vs;
  desc.num_tokens = 1;
  desc.num_q_heads = 1;
  desc.num_kv_heads = 1;
  desc.head_dim = d;
  desc.rotary_dim = 0;
  desc.block_size = kBlockSize;
  desc.rms_eps = kEps;
  desc.gemma_norm = false;
  desc.neox_style = false;
  desc.kv_codec = ONECAT_KV_K8V4;
  const OnecatStatus st = onecat_qk_norm_rope_kv_write(&desc, stream);
  if (st != ONECAT_ERR_UNSUPPORTED) {
    std::fprintf(stderr, "[FAIL] head_dim=96: status=%d, expected %d\n",
                 static_cast<int>(st), static_cast<int>(ONECAT_ERR_UNSUPPORTED));
    std::exit(1);
  }
  for (void* p : {q, k, v, kc, vc, ks, vs, slots}) cudaFree(p);
  std::printf("[PASS] test_head_dim_guard: ONECAT_ERR_UNSUPPORTED\n");
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("SKIP test_k8v4: no CUDA device available\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  CHECK_OC(onecat_session_create(0, &sess));
  OnecatStream stream = onecat_session_compute_stream(sess);

  test_roundtrip(sess, stream);
  test_tiered_pack(stream);
  test_head_dim_guard(stream);

  onecat_session_destroy(sess);
  std::printf("ALL test_k8v4 CHECKS PASSED\n");
  return 0;
}
