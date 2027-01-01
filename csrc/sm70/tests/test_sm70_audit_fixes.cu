// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.x — Standalone SM70 Regression CTest for PR Track 4 audit fixes:
//   - P0-11b: misaligned ONECAT_KV_TQ4_NC rejected (zero OOB overwrite)
//   - P1-18:  subnormal FP32 (1e-35f + 0.0f) in PP4 scaled-FP16 packing (0 NaNs)
//   - P2-10a: extreme row_bias in v41_engram_decode_rows_fp16 (finite, 0 NaN/-Inf)
//   - P2-10c: misaligned pointers in onecat_norm_f32_to_f16 (exact scalar fallback)
//   - P1-17:  Rank-0 qNaN in onecat_p2p_ll_top1x (TP4 NVLink)
//   - P0-10:  rotating-root onecat_comm_broadcast LL ring buffer (TP4 NVLink)
//   - P0-9:   H=6144 rows=96 co-residency chunking in ar_conv_rmsnorm (TP4 NVLink)

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                      \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (last_error='%s')\n", __FILE__,  \
                   __LINE__, (msg), onecat_last_error());                     \
      ++g_failures;                                                           \
      return false;                                                           \
    }                                                                         \
  } while (0)

#define CHECK_OK(expr) CHECK((expr) == ONECAT_OK, #expr)

__global__ void delay_cycles_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

uint16_t half_to_bits(__half h) {
  uint16_t b = 0;
  std::memcpy(&b, &h, sizeof(b));
  return b;
}

bool half_bits_finite(uint16_t b) { return (b & 0x7C00u) != 0x7C00u; }

// ---- 1. P0-11b: Misaligned ONECAT_KV_TQ4_NC must return UNSUPPORTED (0 OOB) ----
bool test_tq4_misaligned_rejected(OnecatSession sess, OnecatStream stream) {
  constexpr size_t kSrcElems = 256 + 16;
  constexpr size_t kCacheBytes = 512;
  void *d_k_src = nullptr, *d_v_src = nullptr, *d_k_cache = nullptr;
  void *d_v_cache = nullptr, *d_k_sc = nullptr, *d_v_sc = nullptr;
  void *d_bt = nullptr, *d_t2s = nullptr, *d_pos = nullptr;
  CHECK_OK(onecat_vram_alloc(sess, kSrcElems * sizeof(__half), &d_k_src));
  CHECK_OK(onecat_vram_alloc(sess, kSrcElems * sizeof(__half), &d_v_src));
  CHECK_OK(onecat_vram_alloc(sess, kCacheBytes, &d_k_cache));
  CHECK_OK(onecat_vram_alloc(sess, kCacheBytes, &d_v_cache));
  CHECK_OK(onecat_vram_alloc(sess, 32 * sizeof(float), &d_k_sc));
  CHECK_OK(onecat_vram_alloc(sess, 32 * sizeof(float), &d_v_sc));
  CHECK_OK(onecat_vram_alloc(sess, sizeof(int32_t), &d_bt));
  CHECK_OK(onecat_vram_alloc(sess, sizeof(int32_t), &d_t2s));
  CHECK_OK(onecat_vram_alloc(sess, sizeof(int32_t), &d_pos));

  std::vector<__half> h_src(kSrcElems);
  for (size_t i = 0; i < kSrcElems; ++i) {
    h_src[i] = __float2half_rn(static_cast<float>(static_cast<int>(i % 19) - 9) * 0.25f);
  }
  const int32_t zero_i32 = 0;
  CHECK_OK(onecat_memcpy_h2d_async(d_k_src, h_src.data(), kSrcElems * sizeof(__half), stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_v_src, h_src.data(), kSrcElems * sizeof(__half), stream));
  CHECK_OK(onecat_memset_async(d_k_cache, 0xA5, kCacheBytes, stream));
  CHECK_OK(onecat_memset_async(d_v_cache, 0xA5, kCacheBytes, stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_bt, &zero_i32, sizeof(int32_t), stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_t2s, &zero_i32, sizeof(int32_t), stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_pos, &zero_i32, sizeof(int32_t), stream));
  CHECK_OK(onecat_stream_sync(stream));

  OnecatDcpMqaKvWriteDesc base{
      d_k_src, d_v_src, d_k_cache, d_v_cache,
      static_cast<float*>(d_k_sc), static_cast<float*>(d_v_sc),
      static_cast<const int32_t*>(d_bt), static_cast<const int32_t*>(d_t2s),
      static_cast<const int32_t*>(d_pos),
      /*num_tokens=*/1, /*k_row_stride=*/256, /*v_row_stride=*/256,
      /*num_kv_heads=*/1, /*head_dim=*/256, /*max_blocks_per_seq=*/1,
      /*block_size=*/16, /*dcp_size=*/1, /*dcp_rank=*/0,
      /*virtual_dummy_block=*/0, /*phys_dummy_block=*/0,
      ONECAT_KV_TQ4_NC, /*fp8_amax_floor=*/0.0f};

  for (int which = 0; which < 4; ++which) {
    OnecatDcpMqaKvWriteDesc d = base;
    if (which == 0) d.k_src_fp16 = static_cast<const __half*>(d_k_src) + 1;
    if (which == 1) d.v_src_fp16 = static_cast<const __half*>(d_v_src) + 1;
    if (which == 2) d.k_cache = static_cast<uint8_t*>(d_k_cache) + 4;
    if (which == 3) d.v_cache = static_cast<uint8_t*>(d_v_cache) + 4;
    CHECK(onecat_dcp_mqa_kv_write(&d, stream) == ONECAT_ERR_UNSUPPORTED,
          "misaligned TQ4 pointer must return ONECAT_ERR_UNSUPPORTED");
  }

  std::vector<uint8_t> hk(kCacheBytes), hv(kCacheBytes);
  CHECK_OK(onecat_memcpy_d2h_async(hk.data(), d_k_cache, kCacheBytes, stream));
  CHECK_OK(onecat_memcpy_d2h_async(hv.data(), d_v_cache, kCacheBytes, stream));
  CHECK_OK(onecat_stream_sync(stream));
  for (size_t i = 0; i < kCacheBytes; ++i) {
    CHECK(hk[i] == 0xA5 && hv[i] == 0xA5, "rejected TQ4 call must not overwrite cache");
  }

  CHECK_OK(onecat_dcp_mqa_kv_write(&base, stream));
  CHECK_OK(onecat_memcpy_d2h_async(hk.data(), d_k_cache, kCacheBytes, stream));
  CHECK_OK(onecat_memcpy_d2h_async(hv.data(), d_v_cache, kCacheBytes, stream));
  CHECK_OK(onecat_stream_sync(stream));
  for (size_t i = 128; i < kCacheBytes; ++i) {
    CHECK(hk[i] == 0xA5 && hv[i] == 0xA5, "aligned TQ4 must not overwrite past 128B/head");
  }

  for (void* p : {d_k_src, d_v_src, d_k_cache, d_v_cache, d_k_sc, d_v_sc, d_bt, d_t2s, d_pos}) {
    onecat_vram_free(sess, p);
  }
  std::puts("PASS: test_tq4_misaligned_rejected");
  return true;
}

// ---- 2. P1-18: Subnormal FP32 (1e-35f + 0.0f) in PP4 scaled-FP16 packing ----
bool test_pp4_pack_subnormal_no_nan(OnecatSession sess, OnecatStream stream) {
  for (int32_t cols : {256, 5120}) {
    constexpr int32_t kRows = 3;
    const size_t n = static_cast<size_t>(kRows) * static_cast<size_t>(cols);
    std::vector<float> h_in(n, 0.0f);
    h_in[0] = 1e-35f;
    h_in[cols] = -1e-35f;
    h_in[cols + 1] = 1e-36f;
    h_in[2 * cols] = -2.5f;
    h_in[2 * cols + 3] = 4.0f;

    void *d_in = nullptr, *d_fp16 = nullptr, *d_sc = nullptr;
    CHECK_OK(onecat_vram_alloc(sess, n * sizeof(float), &d_in));
    CHECK_OK(onecat_vram_alloc(sess, n * sizeof(__half), &d_fp16));
    CHECK_OK(onecat_vram_alloc(sess, kRows * sizeof(float), &d_sc));
    CHECK_OK(onecat_memcpy_h2d_async(d_in, h_in.data(), n * sizeof(float), stream));
    CHECK_OK(onecat_tensor_pack_fp32_to_fp16_scaled(
        static_cast<const float*>(d_in), d_fp16, static_cast<float*>(d_sc), kRows, cols, stream));

    std::vector<uint16_t> h_out(n);
    std::vector<float> h_sc(kRows);
    CHECK_OK(onecat_memcpy_d2h_async(h_out.data(), d_fp16, n * sizeof(uint16_t), stream));
    CHECK_OK(onecat_memcpy_d2h_async(h_sc.data(), d_sc, kRows * sizeof(float), stream));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK(h_sc[0] == 0.0f && h_sc[1] == 0.0f && std::isfinite(h_sc[2]) && h_sc[2] > 0.0f,
          "subnormal pack rows must flush scale to 0 without affecting normal rows");
    for (size_t i = 0; i < n; ++i) {
      CHECK(half_bits_finite(h_out[i]), "packed FP16 must contain zero NaNs/Infs");
    }
    for (size_t i = 0; i < static_cast<size_t>(2 * cols); ++i) {
      CHECK((h_out[i] & 0x7FFFu) == 0u, "subnormal packed row must be zero");
    }
    onecat_vram_free(sess, d_in);
    onecat_vram_free(sess, d_fp16);
    onecat_vram_free(sess, d_sc);
  }

  for (int32_t H : {256, 5120}) {
    const size_t h4 = static_cast<size_t>(4) * static_cast<size_t>(H);
    std::vector<float> h_hid(h4, 0.0f), h_blk(static_cast<size_t>(H), 0.0f);
    h_hid[0] = 1e-35f;
    h_hid[H + 1] = -1e-35f;
    h_hid[2 * H + 2] = 1e-36f;
    h_hid[3 * H + 3] = 2.0f;
    const float h_post[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float h_comb[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    void *d_hid = nullptr, *d_blk = nullptr, *d_post = nullptr, *d_comb = nullptr;
    void *d_dst = nullptr, *d_sc = nullptr;
    CHECK_OK(onecat_vram_alloc(sess, h4 * sizeof(float), &d_hid));
    CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(H) * sizeof(float), &d_blk));
    CHECK_OK(onecat_vram_alloc(sess, sizeof(h_post), &d_post));
    CHECK_OK(onecat_vram_alloc(sess, sizeof(h_comb), &d_comb));
    CHECK_OK(onecat_vram_alloc(sess, h4 * sizeof(__half), &d_dst));
    CHECK_OK(onecat_vram_alloc(sess, 4 * sizeof(float), &d_sc));
    CHECK_OK(onecat_memcpy_h2d_async(d_hid, h_hid.data(), h4 * sizeof(float), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_blk, h_blk.data(), static_cast<size_t>(H) * sizeof(float), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_post, h_post, sizeof(h_post), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_comb, h_comb, sizeof(h_comb), stream));

    OnecatHcCollapseExpandDesc d{};
    d.block_out = d_blk;
    d.hidden_fp32 = static_cast<const float*>(d_hid);
    d.post_fp32 = static_cast<const float*>(d_post);
    d.comb_fp32 = static_cast<const float*>(d_comb);
    d.num_tokens = 1;
    d.hidden_size = H;
    d.block_out_fp32 = true;
    CHECK_OK(onecat_hc_expand_pack_fp16_scaled(&d, d_dst, static_cast<float*>(d_sc), stream));

    std::vector<uint16_t> h_out(h4);
    float h_sc[4] = {};
    CHECK_OK(onecat_memcpy_d2h_async(h_out.data(), d_dst, h4 * sizeof(uint16_t), stream));
    CHECK_OK(onecat_memcpy_d2h_async(h_sc, d_sc, sizeof(h_sc), stream));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK(h_sc[0] == 0.0f && h_sc[1] == 0.0f && h_sc[2] == 0.0f &&
              std::isfinite(h_sc[3]) && h_sc[3] > 0.0f,
          "mHC expand_pack subnormal streams must flush to 0 without NaN");
    for (size_t i = 0; i < h4; ++i) {
      CHECK(half_bits_finite(h_out[i]), "mHC expand_pack FP16 must be finite");
    }
    for (void* p : {d_hid, d_blk, d_post, d_comb, d_dst, d_sc}) onecat_vram_free(sess, p);
  }
  std::puts("PASS: test_pp4_pack_subnormal_no_nan");
  return true;
}

// ---- 3. P2-10c: Misaligned pointers in onecat_norm_f32_to_f16 ----
bool test_f32_to_f16_misaligned(OnecatSession sess, OnecatStream stream) {
  constexpr int64_t kCap = 1040;
  std::vector<float> h_src(kCap);
  for (int64_t i = 0; i < kCap; ++i) h_src[i] = static_cast<float>(i - 512) * 0.125f;
  void *d_src = nullptr, *d_dst = nullptr;
  CHECK_OK(onecat_vram_alloc(sess, kCap * sizeof(float), &d_src));
  CHECK_OK(onecat_vram_alloc(sess, kCap * sizeof(__half), &d_dst));
  CHECK_OK(onecat_memcpy_h2d_async(d_src, h_src.data(), kCap * sizeof(float), stream));

  std::vector<uint16_t> h_dst(kCap);
  for (int s_off : {0, 1, 2, 3}) {
    for (int d_off : {0, 1, 2, 3}) {
      for (int64_t numel : {int64_t{1}, int64_t{3}, int64_t{7}, int64_t{1024}, int64_t{1027}}) {
        CHECK_OK(onecat_memset_async(d_dst, 0xCC, kCap * sizeof(__half), stream));
        CHECK_OK(onecat_norm_f32_to_f16(
            static_cast<const float*>(d_src) + s_off,
            static_cast<__half*>(d_dst) + d_off, numel, stream));
        CHECK_OK(onecat_memcpy_d2h_async(h_dst.data(), d_dst, kCap * sizeof(__half), stream));
        CHECK_OK(onecat_stream_sync(stream));
        for (int64_t i = 0; i < numel; ++i) {
          CHECK(h_dst[d_off + i] == half_to_bits(__float2half_rn(h_src[s_off + i])),
                "onecat_norm_f32_to_f16 misaligned output mismatch");
        }
      }
    }
  }
  onecat_vram_free(sess, d_src);
  onecat_vram_free(sess, d_dst);
  std::puts("PASS: test_f32_to_f16_misaligned");
  return true;
}

// ---- 4. P2-10a: Extreme row_bias in onecat_ngram_embed_decode_rows_fp16 ----
bool test_engram_decode_extreme_row_bias(OnecatSession sess, OnecatStream stream) {
  std::vector<uint8_t> h_raw(264, 0u);
  const uint8_t codes[8] = {0x00, 0x01, 0x07, 0x08, 0x40, 0x7F, 0x80, 0xFF};
  for (int i = 0; i < 256; ++i) h_raw[i] = codes[i & 7];
  const uint8_t exps[8] = {0, 1, 127, 200, 250, 254, 255, 0};
  for (int g = 0; g < 8; ++g) h_raw[256 + g] = exps[g];

  void *d_raw = nullptr, *d_out = nullptr;
  CHECK_OK(onecat_vram_alloc(sess, 264, &d_raw));
  CHECK_OK(onecat_vram_alloc(sess, 256 * sizeof(__half), &d_out));
  std::vector<uint16_t> h_out(256);

  CHECK_OK(onecat_memcpy_h2d_async(d_raw, h_raw.data(), 264, stream));
  for (int32_t bias : {-1000, -1}) {
    CHECK_OK(onecat_ngram_embed_decode_rows_fp16(
        static_cast<const uint8_t*>(d_raw), d_out, 1, bias, stream));
    CHECK_OK(onecat_memcpy_d2h_async(h_out.data(), d_out, 256 * sizeof(uint16_t), stream));
    CHECK_OK(onecat_stream_sync(stream));
    for (int i = 0; i < 256; ++i) {
      const int32_t exp_u = static_cast<int32_t>(exps[i >> 5]) + bias;
      if (exp_u <= 0) {
        CHECK(half_bits_finite(h_out[i]) && (h_out[i] & 0x7FFFu) == 0u,
              "exp_u <= 0 must decode to finite 0.0f");
      } else {
        CHECK((h_out[i] & 0x7FFFu) <= 0x7C00u, "must not produce NaN");
      }
    }
  }

  std::vector<uint8_t> h_zero(264, 0u);
  for (int g = 0; g < 8; ++g) h_zero[256 + g] = exps[g];
  CHECK_OK(onecat_memcpy_h2d_async(d_raw, h_zero.data(), 264, stream));
  for (int32_t bias : {255, 500}) {
    CHECK_OK(onecat_ngram_embed_decode_rows_fp16(
        static_cast<const uint8_t*>(d_raw), d_out, 1, bias, stream));
    CHECK_OK(onecat_memcpy_d2h_async(h_out.data(), d_out, 256 * sizeof(uint16_t), stream));
    CHECK_OK(onecat_stream_sync(stream));
    for (int i = 0; i < 256; ++i) {
      CHECK(half_bits_finite(h_out[i]) && (h_out[i] & 0x7FFFu) == 0u,
            "extreme positive row_bias with zero code must produce finite 0.0f");
    }
  }

  onecat_vram_free(sess, d_raw);
  onecat_vram_free(sess, d_out);
  std::puts("PASS: test_engram_decode_extreme_row_bias");
  return true;
}

// ---- 5. P1-17: Rank-0 qNaN in onecat_p2p_ll_top1x (TP4 NVLink) ----
bool test_tp4_top1x_rank0_qnan(OnecatSession sess[4], OnecatComm comms[4]) {
  constexpr int32_t kRows = 6;
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float ninf = -std::numeric_limits<float>::infinity();
  const float vals[4][kRows] = {
      {qnan, qnan, ninf, qnan, 1.5f, -3.0f},
      {-5.0f, qnan, qnan, qnan, 1.5f, -2.0f},
      {-2.0f, qnan, ninf, qnan, 1.0f, -2.0f},
      {-10.0f, -100.0f, ninf, qnan, 1.5f, -4.0f},
  };
  const int32_t ids[4][kRows] = {
      {100, 200, 300, 400, 50, 60},
      {101, 201, 301, 401, 40, 61},
      {102, 202, 299, 402, 30, 59},
      {103, 203, 305, 403, 45, 62},
  };
  const int32_t expected[kRows] = {102, 203, 299, 400, 40, 59};

  std::mutex err_mu;
  bool ok = true;
  std::thread th[4];
  for (int r = 0; r < 4; ++r) {
    th[r] = std::thread([&, r] {
      if (cudaSetDevice(r) != cudaSuccess) {
        std::lock_guard<std::mutex> lk(err_mu);
        ok = false;
        return;
      }
      OnecatStream st = onecat_session_compute_stream(sess[r]);
      void* ll = nullptr;
      if (onecat_p2p_ll_init(comms[r], &ll) != ONECAT_OK) {
        std::lock_guard<std::mutex> lk(err_mu);
        ok = false;
        return;
      }
      void *d_v = nullptr, *d_i = nullptr, *d_o = nullptr;
      onecat_vram_alloc(sess[r], kRows * sizeof(float), &d_v);
      onecat_vram_alloc(sess[r], kRows * sizeof(int32_t), &d_i);
      onecat_vram_alloc(sess[r], kRows * sizeof(int32_t), &d_o);
      onecat_memcpy_h2d_async(d_v, vals[r], kRows * sizeof(float), st);
      onecat_memcpy_h2d_async(d_i, ids[r], kRows * sizeof(int32_t), st);
      if (onecat_p2p_ll_top1x(ll, d_v, static_cast<const int32_t*>(d_i),
                              static_cast<int32_t*>(d_o), nullptr, kRows, st) != ONECAT_OK) {
        std::lock_guard<std::mutex> lk(err_mu);
        ok = false;
      }
      int32_t h_o[kRows] = {};
      onecat_memcpy_d2h_async(h_o, d_o, sizeof(h_o), st);
      onecat_stream_sync(st);
      for (int i = 0; i < kRows; ++i) {
        if (h_o[i] != expected[i]) {
          std::lock_guard<std::mutex> lk(err_mu);
          std::fprintf(stderr, "[FAIL] top1x r=%d row=%d: got %d exp %d\n", r, i, h_o[i], expected[i]);
          ok = false;
        }
      }
      onecat_vram_free(sess[r], d_v);
      onecat_vram_free(sess[r], d_i);
      onecat_vram_free(sess[r], d_o);
      onecat_p2p_ll_release(ll);
    });
  }
  for (auto& t : th) t.join();
  CHECK(ok, "test_tp4_top1x_rank0_qnan failed");
  std::puts("PASS: test_tp4_top1x_rank0_qnan");
  return true;
}

// ---- 6. P0-10: Rotating-root p2p_broadcast_ll ring-buffer causality (TP4 NVLink) ----
bool test_tp4_broadcast_ll_rotating_root(OnecatSession sess[4], OnecatComm comms[4]) {
  constexpr size_t kMaxBytes = 1024u * 1024u;
  const size_t kSizes[4] = {8u, 4096u, 262144u, kMaxBytes};
  constexpr int kRounds = 64;
  std::mutex err_mu;
  bool ok = true;
  std::thread th[4];
  for (int r = 0; r < 4; ++r) {
    th[r] = std::thread([&, r] {
      if (cudaSetDevice(r) != cudaSuccess) {
        std::lock_guard<std::mutex> lk(err_mu);
        ok = false;
        return;
      }
      OnecatStream st = onecat_session_comm_stream(sess[r]);
      cudaStream_t cs = onecat::detail::unwrap_stream(st);
      void* d_buf = nullptr;
      onecat_vram_alloc(sess[r], kMaxBytes, &d_buf);
      std::vector<uint64_t> h_buf(kMaxBytes / sizeof(uint64_t));
      for (int rd = 0; rd < kRounds; ++rd) {
        const int root = rd & 3;
        const size_t nb = kSizes[(rd >> 2) & 3];
        const size_t nw = nb / sizeof(uint64_t);
        if (r == root) {
          for (size_t i = 0; i < nw; ++i) {
            h_buf[i] = (static_cast<uint64_t>(rd + 1) << 32) ^ (static_cast<uint64_t>(root) << 24) ^ i;
          }
          onecat_memcpy_h2d_async(d_buf, h_buf.data(), nb, st);
        } else {
          onecat_memset_async(d_buf, 0x5A, nb, st);
          if (r == ((root + 2) & 3)) delay_cycles_kernel<<<1, 1, 0, cs>>>(80000LL);
        }
        if (onecat_comm_broadcast(comms[r], d_buf, nb, root, st) != ONECAT_OK) {
          std::lock_guard<std::mutex> lk(err_mu);
          ok = false;
          break;
        }
        onecat_memcpy_d2h_async(h_buf.data(), d_buf, nb, st);
        onecat_stream_sync(st);
        for (size_t i = 0; i < nw; ++i) {
          const uint64_t exp = (static_cast<uint64_t>(rd + 1) << 32) ^ (static_cast<uint64_t>(root) << 24) ^ i;
          if (h_buf[i] != exp) {
            std::lock_guard<std::mutex> lk(err_mu);
            std::fprintf(stderr, "[FAIL] bcast_ll rd=%d root=%d r=%d nb=%zu idx=%zu\n", rd, root, r, nb, i);
            ok = false;
            break;
          }
        }
      }
      onecat_vram_free(sess[r], d_buf);
    });
  }
  for (auto& t : th) t.join();
  CHECK(ok, "test_tp4_broadcast_ll_rotating_root failed");
  std::puts("PASS: test_tp4_broadcast_ll_rotating_root");
  return true;
}

// ---- 7. P0-9: H=6144 rows=96 co-residency chunking in ar_conv_rmsnorm (TP4 NVLink) ----
bool test_tp4_dflash_ar_conv_h6144_rows96(OnecatSession sess[4], OnecatComm comms[4]) {
  constexpr int32_t kH = 6144, kRows = 96, kBlock = 16, kGroups = kH / 16;
  constexpr size_t kN = static_cast<size_t>(kRows) * kH;
  std::vector<uint16_t> out_all[4];
  std::vector<uint32_t> res_all[4];
  std::mutex err_mu;
  bool ok = true;
  std::thread th[4];
  for (int r = 0; r < 4; ++r) {
    th[r] = std::thread([&, r] {
      if (cudaSetDevice(r) != cudaSuccess) {
        std::lock_guard<std::mutex> lk(err_mu);
        ok = false;
        return;
      }
      OnecatStream st = onecat_session_compute_stream(sess[r]);
      void* ll = nullptr;
      if (onecat_p2p_ll_init(comms[r], &ll) != ONECAT_OK) {
        std::lock_guard<std::mutex> lk(err_mu);
        ok = false;
        return;
      }
      void *d_part = nullptr, *d_delta = nullptr, *d_base = nullptr;
      void *d_res = nullptr, *d_norm = nullptr, *d_out = nullptr, *d_ores = nullptr;
      onecat_vram_alloc(sess[r], kN * sizeof(__half), &d_part);
      onecat_vram_alloc(sess[r], static_cast<size_t>(kRows) * 2 * kGroups * sizeof(__half), &d_delta);
      onecat_vram_alloc(sess[r], static_cast<size_t>(2) * kH * sizeof(__half), &d_base);
      onecat_vram_alloc(sess[r], kN * sizeof(float), &d_res);
      onecat_vram_alloc(sess[r], kH * sizeof(__half), &d_norm);
      onecat_vram_alloc(sess[r], kN * sizeof(__half), &d_out);
      onecat_vram_alloc(sess[r], kN * sizeof(float), &d_ores);

      std::mt19937 rng(42u + static_cast<uint32_t>(r)), shared_rng(777u);
      std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
      std::vector<__half> h_part(kN), h_delta(static_cast<size_t>(kRows) * 2 * kGroups);
      std::vector<__half> h_base(static_cast<size_t>(2) * kH), h_norm(kH);
      std::vector<float> h_res(kN);
      for (auto& x : h_part) x = __float2half_rn(ud(rng));
      for (auto& x : h_delta) x = __float2half_rn(ud(shared_rng));
      for (auto& x : h_base) x = __float2half_rn(0.5f + ud(shared_rng));
      for (auto& x : h_norm) x = __float2half_rn(1.0f + ud(shared_rng));
      for (auto& x : h_res) x = 4.0f * ud(shared_rng);
      onecat_memcpy_h2d_async(d_part, h_part.data(), kN * sizeof(__half), st);
      onecat_memcpy_h2d_async(d_delta, h_delta.data(), h_delta.size() * sizeof(__half), st);
      onecat_memcpy_h2d_async(d_base, h_base.data(), h_base.size() * sizeof(__half), st);
      onecat_memcpy_h2d_async(d_norm, h_norm.data(), h_norm.size() * sizeof(__half), st);
      onecat_memcpy_h2d_async(d_res, h_res.data(), kN * sizeof(float), st);

      auto make_desc = [&](int32_t first, int32_t rows) {
        return OnecatP2pArConvRmsNormDesc{
            static_cast<const __half*>(d_part) + static_cast<size_t>(first) * kH,
            static_cast<const __half*>(d_delta) + static_cast<size_t>(first) * 2 * kGroups,
            d_base,
            static_cast<const float*>(d_res) + static_cast<size_t>(first) * kH,
            d_norm, nullptr,
            static_cast<__half*>(d_out) + static_cast<size_t>(first) * kH,
            static_cast<float*>(d_ores) + static_cast<size_t>(first) * kH,
            rows, kH, kBlock, 2 * kGroups, kGroups, 256.0f, 1e-6f};
      };

      OnecatP2pArConvRmsNormDesc d96 = make_desc(0, kRows);
      if (onecat_p2p_ll_ar_conv_rmsnorm(ll, &d96, st) != ONECAT_OK) {
        std::lock_guard<std::mutex> lk(err_mu);
        ok = false;
      }
      out_all[r].resize(kN);
      res_all[r].resize(kN);
      onecat_memcpy_d2h_async(out_all[r].data(), d_out, kN * sizeof(uint16_t), st);
      onecat_memcpy_d2h_async(res_all[r].data(), d_ores, kN * sizeof(uint32_t), st);
      onecat_stream_sync(st);

      for (int32_t first = 0; first < kRows; first += kBlock) {
        OnecatP2pArConvRmsNormDesc d16 = make_desc(first, kBlock);
        if (onecat_p2p_ll_ar_conv_rmsnorm(ll, &d16, st) != ONECAT_OK) {
          std::lock_guard<std::mutex> lk(err_mu);
          ok = false;
        }
      }
      std::vector<uint16_t> ref_out(kN);
      std::vector<uint32_t> ref_res(kN);
      onecat_memcpy_d2h_async(ref_out.data(), d_out, kN * sizeof(uint16_t), st);
      onecat_memcpy_d2h_async(ref_res.data(), d_ores, kN * sizeof(uint32_t), st);
      onecat_stream_sync(st);

      onecat_session_set_exec_sm_cap(sess[r], 4);
      const OnecatStatus cap_st = onecat_p2p_ll_ar_conv_rmsnorm(ll, &d96, st);
      onecat_session_set_exec_sm_cap(sess[r], 0);
      if (cap_st != ONECAT_ERR_UNSUPPORTED ||
          std::memcmp(out_all[r].data(), ref_out.data(), kN * sizeof(uint16_t)) != 0 ||
          std::memcmp(res_all[r].data(), ref_res.data(), kN * sizeof(uint32_t)) != 0) {
        std::lock_guard<std::mutex> lk(err_mu);
        std::fprintf(stderr, "[FAIL] dflash H=6144 rows=96 r=%d cap_st=%d\n", r, static_cast<int>(cap_st));
        ok = false;
      }
      for (void* p : {d_part, d_delta, d_base, d_res, d_norm, d_out, d_ores}) onecat_vram_free(sess[r], p);
      onecat_p2p_ll_release(ll);
    });
  }
  for (auto& t : th) t.join();
  for (int r = 1; r < 4 && ok; ++r) {
    CHECK(out_all[r] == out_all[0] && res_all[r] == res_all[0],
          "dflash H=6144 rows=96 must be bit-identical across all 4 GPUs");
  }
  CHECK(ok, "test_tp4_dflash_ar_conv_h6144_rows96 failed");
  std::puts("PASS: test_tp4_dflash_ar_conv_h6144_rows96");
  return true;
}

}  // namespace

int main() {
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < 1) {
    std::puts("SKIPPED: no CUDA device");
    return 0;
  }

  OnecatSession sess0 = nullptr;
  if (onecat_session_create(0, &sess0) != ONECAT_OK) {
    std::fprintf(stderr, "session_create(0) failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st0 = onecat_session_compute_stream(sess0);
  (void)test_tq4_misaligned_rejected(sess0, st0);
  (void)test_pp4_pack_subnormal_no_nan(sess0, st0);
  (void)test_f32_to_f16_misaligned(sess0, st0);
  (void)test_engram_decode_extreme_row_bias(sess0, st0);

  if (gpus >= 4) {
    OnecatSession sess[4] = {sess0, nullptr, nullptr, nullptr};
    OnecatComm comms[4] = {};
    bool init_ok = true;
    for (int r = 1; r < 4; ++r) {
      if (onecat_session_create(r, &sess[r]) != ONECAT_OK) init_ok = false;
    }
    const bool comm_ok =
        init_ok && onecat_comm_create_local_p2p(sess, 4, comms) == ONECAT_OK;
    if (comm_ok && onecat_comm_has_nvlink_p2p(comms[0])) {
      (void)test_tp4_top1x_rank0_qnan(sess, comms);
      (void)test_tp4_broadcast_ll_rotating_root(sess, comms);
      (void)test_tp4_dflash_ar_conv_h6144_rows96(sess, comms);
    } else {
      std::puts("SKIPPED TP4 NVLink subtests: requires 4 NVLink GPUs");
    }
    for (int r = 0; r < 4; ++r) {
      if (comms[r]) onecat_comm_destroy(comms[r]);
    }
    for (int r = 1; r < 4; ++r) {
      if (sess[r]) onecat_session_destroy(sess[r]);
    }
  } else {
    std::puts("SKIPPED TP4 NVLink subtests: fewer than 4 GPUs");
  }
  onecat_session_destroy(sess0);

  if (g_failures > 0) {
    std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::puts("ALL SM70 AUDIT REGRESSION TESTS PASSED");
  return 0;
}
