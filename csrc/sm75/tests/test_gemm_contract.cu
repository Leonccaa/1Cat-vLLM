// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 GEMM contract test against an FP64 host reference: the
// FP8-QPN8 q/kv chain and the two-group form of the two-step chain.
// Usage: test_gemm_contract [qkv|chain2]   (no argument: all)

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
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

int g_failed = 0;
int g_checked = 0;
std::mt19937 g_rng(20261227u);

// Device buffer with a guard zone behind it that no kernel may touch.
template <typename T>
struct Dev {
  static constexpr size_t kGuard = 4096;
  T* ptr = nullptr;
  size_t count = 0;

  explicit Dev(size_t n) : count(n) {
    CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T) + kGuard));
    CHECK_CUDA(cudaMemset(ptr, 0xA5, n * sizeof(T) + kGuard));
  }
  explicit Dev(const std::vector<T>& host) : Dev(host.size()) {
    CHECK_CUDA(cudaMemcpy(ptr, host.data(), count * sizeof(T),
                          cudaMemcpyHostToDevice));
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { cudaFree(ptr); }

  std::vector<T> host() const {
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<T> out(count);
    CHECK_CUDA(cudaMemcpy(out.data(), ptr, count * sizeof(T),
                          cudaMemcpyDeviceToHost));
    return out;
  }
  bool guard_intact() const {
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> tail(kGuard);
    CHECK_CUDA(cudaMemcpy(tail.data(),
                          reinterpret_cast<const uint8_t*>(ptr) +
                              count * sizeof(T),
                          kGuard, cudaMemcpyDeviceToHost));
    return std::all_of(tail.begin(), tail.end(),
                       [](uint8_t b) { return b == 0xA5; });
  }
};

void report(const std::string& name, bool ok, const std::string& detail) {
  ++g_checked;
  if (!ok) {
    ++g_failed;
    std::printf("  [FAIL] %s %s\n", name.c_str(), detail.c_str());
  }
}

// Relative L2 error of an FP16 output against the FP64 reference.
void expect_close(const std::string& name, const std::vector<half>& got,
                  const std::vector<double>& ref, double limit) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(__half2float(got[i])) - ref[i];
    err += d * d;
    norm += ref[i] * ref[i];
  }
  const double rel = std::sqrt(err / (norm + 1e-30));
  report(name, rel < limit, "rel_l2=" + std::to_string(rel));
}

std::vector<half> random_half(size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<half> v(n);
  for (auto& x : v) x = __float2half(dist(g_rng));
  return v;
}

// ---- FP8 ------------------------------------------------------------------

constexpr int kBlockN = 128;
constexpr int kBlockK = 128;

float e4m3_value(uint8_t b) {
  const int e = (b >> 3) & 0xF;
  const int m = b & 0x7;
  const float v = (e == 0) ? (m * std::ldexp(1.0f, -9))
                           : ((1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
  return (b & 0x80) ? -v : v;
}

// One FP8-QPN8 weight [n, k]: the host keeps the decoded values, the device the
// prepacked codes and the block scales.
struct Fp8Weight {
  int n, k;
  std::vector<float> value;
  Dev<uint8_t> codes;
  Dev<float> scales;

  Fp8Weight(int n_, int k_)
      : n(n_),
        k(k_),
        value(static_cast<size_t>(n_) * k_),
        codes(static_cast<size_t>(n_) * k_),
        scales(static_cast<size_t>((n_ + kBlockN - 1) / kBlockN) *
               ((k_ + kBlockK - 1) / kBlockK)) {
    std::uniform_int_distribution<int> mant(0, 7), exp(3, 7), sign(0, 1);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    std::vector<uint8_t> raw(value.size());
    for (auto& b : raw) {
      b = static_cast<uint8_t>((sign(g_rng) << 7) | (exp(g_rng) << 3) |
                               mant(g_rng));
    }
    std::vector<float> s(scales.count);
    for (auto& x : s) x = sc(g_rng);
    const int k_blocks = (k + kBlockK - 1) / kBlockK;
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < k; ++c) {
        const size_t i = static_cast<size_t>(r) * k + c;
        value[i] = e4m3_value(raw[i]) *
                   s[static_cast<size_t>(r / kBlockN) * k_blocks + c / kBlockK];
      }
    }
    CHECK_CUDA(cudaMemcpy(scales.ptr, s.data(), s.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    Dev<uint8_t> raw_dev(raw);
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(raw_dev.ptr, codes.ptr, 1, n, k,
                                         OnecatStream{nullptr}));
    CHECK_CUDA(cudaDeviceSynchronize());
  }
};

// out[r, c] = sum_j x[r, j] * w[row0 + c, j] for c < n_cols.
void ref_gemm(const half* x, int m, const Fp8Weight& w, int row0, int n_cols,
              double* out, int stride) {
  std::vector<float> xf(static_cast<size_t>(m) * w.k);
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = __half2float(x[i]);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n_cols; ++c) {
      const float* wr = &w.value[static_cast<size_t>(row0 + c) * w.k];
      const float* xr = &xf[static_cast<size_t>(r) * w.k];
      double s = 0.0;
      for (int j = 0; j < w.k; ++j) s += static_cast<double>(xr[j]) * wr[j];
      out[static_cast<size_t>(r) * stride + c] = s;
    }
  }
}

std::vector<double> ref_gemm(const std::vector<half>& x, int m,
                             const Fp8Weight& w) {
  std::vector<double> out(static_cast<size_t>(m) * w.n);
  ref_gemm(x.data(), m, w, 0, w.n, out.data(), w.n);
  return out;
}

// ---- q/kv chain -----------------------------------------------------------

void test_qkv(OnecatSession sess) {
  constexpr int kHidden = 5120, kQ = 1280, kKv = 512, kQOut = 4096,
                kIdx = 1024;
  constexpr float kEps = 1e-6f;
  Fp8Weight wqa(kQ, kHidden), wkv(kKv, kHidden), wqb(kQOut, kQ),
      idx(kIdx, kQ);
  const std::vector<half> norm_w = random_half(kQ, 0.5f, 1.5f);
  Dev<half> d_norm(norm_w);
  Dev<float> ws(8u * 1024u * 1024u);
  const size_t ws_bytes = ws.count * sizeof(float);

  for (int m : {1, 2, 5, 8}) {
    for (bool with_idx : {true, false}) {
      const std::string tag = "qkv m=" + std::to_string(m) +
                              (with_idx ? " idx" : " no-idx") + " ";
      const std::vector<half> x =
          random_half(static_cast<size_t>(m) * kHidden, -1.0f, 1.0f);
      Dev<half> d_x(x), q(static_cast<size_t>(m) * kQ),
          kv(static_cast<size_t>(m) * kKv),
          qo(static_cast<size_t>(m) * kQOut),
          io(static_cast<size_t>(m) * kIdx);
      CHECK_OK(onecat_dense_fp8_qpn8_qkv_chain_m8(
          sess, d_x.ptr, wqa.codes.ptr, wqa.scales.ptr, wkv.codes.ptr,
          wkv.scales.ptr, d_norm.ptr, wqb.codes.ptr, wqb.scales.ptr,
          with_idx ? idx.codes.ptr : nullptr,
          with_idx ? idx.scales.ptr : nullptr, q.ptr, kv.ptr, qo.ptr,
          with_idx ? io.ptr : nullptr, ws.ptr, ws_bytes, m, kBlockN, kBlockK,
          kEps, OnecatStream{nullptr}));
      const std::vector<half> q_got = q.host();
      expect_close(tag + "q_lat", q_got, ref_gemm(x, m, wqa), 5e-3);
      expect_close(tag + "kv_lat", kv.host(), ref_gemm(x, m, wkv), 5e-3);
      std::vector<half> qn(q_got.size());
      for (int r = 0; r < m; ++r) {
        double sq = 0.0;
        for (int c = 0; c < kQ; ++c) {
          const double v = __half2float(q_got[static_cast<size_t>(r) * kQ + c]);
          sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / kQ + kEps);
        for (int c = 0; c < kQ; ++c) {
          const size_t i = static_cast<size_t>(r) * kQ + c;
          qn[i] = __float2half(static_cast<float>(
              __half2float(q_got[i]) * inv * __half2float(norm_w[c])));
        }
      }
      expect_close(tag + "q_out", qo.host(), ref_gemm(qn, m, wqb), 5e-3);
      if (with_idx) {
        expect_close(tag + "idx_out", io.host(), ref_gemm(qn, m, idx), 5e-3);
      }
      report(tag + "guards",
             q.guard_intact() && kv.guard_intact() && qo.guard_intact() &&
                 io.guard_intact() && ws.guard_intact(),
             "write behind a buffer");
    }
  }
  // Shapes the entry point does not serve.
  Dev<half> d_x(9u * kHidden), q(9u * kQ), kv(9u * kKv), qo(9u * kQOut);
  const auto call = [&](int m, size_t bytes, const void* x,
                        int block_n = kBlockN, int block_k = kBlockK) {
    return onecat_dense_fp8_qpn8_qkv_chain_m8(
        sess, x, wqa.codes.ptr, wqa.scales.ptr, wkv.codes.ptr, wkv.scales.ptr,
        d_norm.ptr, wqb.codes.ptr, wqb.scales.ptr, nullptr, nullptr, q.ptr,
        kv.ptr, qo.ptr, nullptr, ws.ptr, bytes, m, block_n, block_k, kEps,
        OnecatStream{nullptr});
  };
  report("qkv m=9", call(9, ws_bytes, d_x.ptr) == ONECAT_ERR_UNSUPPORTED,
         "not refused");
  report("qkv small workspace",
         call(8, 64, d_x.ptr) == ONECAT_ERR_UNSUPPORTED, "not refused");
  report("qkv null x", call(1, ws_bytes, nullptr) == ONECAT_ERR_INVALID_ARG,
         "not refused");
  const std::pair<int, int> bad_blocks[] = {
      {0, kBlockK}, {48, kBlockK}, {kBlockN, 0}, {kBlockN, 8}};
  for (const auto& [block_n, block_k] : bad_blocks) {
    report("qkv block " + std::to_string(block_n) + "x" +
               std::to_string(block_k),
           call(1, ws_bytes, d_x.ptr, block_n, block_k) ==
               ONECAT_ERR_UNSUPPORTED,
           "not refused");
  }
}

// ---- two-step chain -------------------------------------------------------

OnecatStatus gemm_fp8(OnecatSession sess, const half* a,
                      const uint8_t* codes, const float* scales, half* out,
                      float* ws, size_t ws_bytes, int m, int n, int k) {
  OnecatGemmFp8Desc d{};
  d.input = a;
  d.weight_codes = codes;
  d.weight_scales = scales;
  d.output = out;
  d.workspace = ws;
  d.workspace_bytes = ws_bytes;
  d.m = m;
  d.n = n;
  d.k = k;
  d.block_n = kBlockN;
  d.block_k = kBlockK;
  d.layout = ONECAT_LAYOUT_FP8_QPN8;
  return onecat_gemm_fp8(sess, &d, OnecatStream{nullptr});
}

void test_chain2(OnecatSession sess) {
  Dev<float> ws(4u * 1024u * 1024u);
  const size_t ws_bytes = ws.count * sizeof(float);
  constexpr int kN2 = 256;
  // Two-group wo_a: n1 = 2 x 1024 rows, group g reads A[g][m, 4096].
  {
    constexpr int kN1 = 2048, kK1 = 4096;
    Fp8Weight w1(kN1, kK1), w2(kN2, kN1);
    for (int m : {1, 8, 12, 24}) {
      const std::string tag = "chain2 two-group m=" + std::to_string(m) + " ";
      const std::vector<half> a =
          random_half(2u * static_cast<size_t>(m) * kK1, -1.0f, 1.0f);
      std::vector<double> mid_ref(static_cast<size_t>(m) * kN1);
      for (int g = 0; g < 2; ++g) {
        ref_gemm(a.data() + static_cast<size_t>(g) * m * kK1, m, w1, g * 1024,
                 1024, mid_ref.data() + g * 1024, kN1);
      }
      std::vector<half> mid_h(mid_ref.size());
      for (size_t i = 0; i < mid_h.size(); ++i) {
        mid_h[i] = __float2half(static_cast<float>(mid_ref[i]));
      }
      const std::vector<double> out_ref = ref_gemm(mid_h, m, w2);
      Dev<half> d_a(a), mid(mid_ref.size()), out(out_ref.size());
      const OnecatStatus st = onecat_dense_fp8_qpn8_chain2_m8(
          sess, d_a.ptr, w1.codes.ptr, w1.scales.ptr, w2.codes.ptr,
          w2.scales.ptr, mid.ptr, out.ptr, ws.ptr, ws_bytes, m, kK1, kN1, kN2,
          kBlockN, kBlockK, OnecatStream{nullptr});
      if (st == ONECAT_OK) {
        expect_close(tag + "out", out.host(), out_ref, 5e-3);
        continue;
      }
      const std::vector<half> untouched = out.host();
      report(tag + "refusal",
             st == ONECAT_ERR_UNSUPPORTED &&
                 std::all_of(untouched.begin(), untouched.end(),
                             [](half h) { return __half_as_ushort(h) == 0xA5A5; }),
             "status " + std::to_string(st) + " or output written");
      // The caller's way after a refusal: one GEMM per group, then concat.
      std::vector<half> cat(mid_ref.size());
      for (int g = 0; g < 2; ++g) {
        Dev<half> part(static_cast<size_t>(m) * 1024);
        CHECK_OK(gemm_fp8(sess, d_a.ptr + static_cast<size_t>(g) * m * kK1,
                          w1.codes.ptr + static_cast<size_t>(g) * 1024 * kK1,
                          w1.scales.ptr +
                              static_cast<size_t>(g) * (1024 / kBlockN) *
                                  (kK1 / kBlockK),
                          part.ptr, ws.ptr, ws_bytes, m, 1024, kK1));
        const std::vector<half> p = part.host();
        for (int r = 0; r < m; ++r) {
          std::copy_n(p.begin() + static_cast<size_t>(r) * 1024, 1024,
                      cat.begin() + static_cast<size_t>(r) * kN1 + g * 1024);
        }
      }
      Dev<half> d_cat(cat);
      CHECK_OK(gemm_fp8(sess, d_cat.ptr, w2.codes.ptr, w2.scales.ptr, out.ptr,
                        ws.ptr, ws_bytes, m, kN2, kN1));
      expect_close(tag + "caller fallback", out.host(), out_ref, 5e-3);
    }
  }
  // Plain chain (one group): stays served.
  {
    constexpr int kN1 = 1024, kK1 = 4096;
    Fp8Weight w1(kN1, kK1), w2(kN2, kN1);
    for (int m : {1, 8}) {
      const std::string tag = "chain2 plain m=" + std::to_string(m) + " ";
      const std::vector<half> a =
          random_half(static_cast<size_t>(m) * kK1, -1.0f, 1.0f);
      Dev<half> d_a(a), mid(static_cast<size_t>(m) * kN1),
          out(static_cast<size_t>(m) * kN2);
      CHECK_OK(onecat_dense_fp8_qpn8_chain2_m8(
          sess, d_a.ptr, w1.codes.ptr, w1.scales.ptr, w2.codes.ptr,
          w2.scales.ptr, mid.ptr, out.ptr, ws.ptr, ws_bytes, m, kK1, kN1, kN2,
          kBlockN, kBlockK, OnecatStream{nullptr}));
      const std::vector<half> mid_got = mid.host();
      expect_close(tag + "mid", mid_got, ref_gemm(a, m, w1), 5e-3);
      expect_close(tag + "out", out.host(), ref_gemm(mid_got, m, w2), 5e-3);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string part = argc > 1 ? argv[1] : "";
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  if (part.empty() || part == "qkv") test_qkv(sess);
  if (part.empty() || part == "chain2") test_chain2(sess);
  onecat_session_destroy(sess);
  std::printf("test_gemm_contract %s: %d checks, %d failed\n", part.c_str(),
              g_checked, g_failed);
  return g_failed == 0 && g_checked > 0 ? 0 : 1;
}
