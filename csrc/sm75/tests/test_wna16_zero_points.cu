// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 WNA16 contract test against an FP64 host reference: no zero
// point, packed integer zero points and FP16 zero points with and without a
// fraction through the dequantisation and every GEMM route.

#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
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

// ---- WNA16 ----------------------------------------------------------------

// kPacked: integer zero points as bytes (zeros_are_fp16 = false); at 4 bit two
// groups share a byte, the odd group in the high nibble. The others are FP16.
enum class Zero { kNone, kInteger, kFraction, kMixed, kPacked };

void test_wna16_case(OnecatSession sess, int bits, int n, int k, int group,
                     Zero zero, bool fuse_silu) {
  const int eff = group <= 0 ? k : group;
  const int ng = k / eff;
  const int n_out = fuse_silu ? n / 2 : n;
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<uint8_t> qw(static_cast<size_t>(n) * k * bits / 8);
  for (auto& b : qw) b = static_cast<uint8_t>(byte(g_rng));
  const std::vector<half> scales =
      random_half(static_cast<size_t>(n) * ng, 0.01f, 0.05f);
  // Fractions away from .0, so rounding a zero point shows.
  std::uniform_int_distribution<int> whole(2, bits == 4 ? 13 : 250);
  std::uniform_real_distribution<float> frac(0.2f, 0.8f);
  std::vector<half> zeros(scales.size());
  for (size_t i = 0; i < zeros.size(); ++i) {
    half& z = zeros[i];
    float v = static_cast<float>(whole(g_rng));
    // kMixed: integer and fractional zero points inside one warp's columns.
    if (zero == Zero::kFraction || (zero == Zero::kMixed && i % 7 == 3)) {
      v += frac(g_rng);
    }
    z = __float2half(v);
  }
  const int packed_cols = bits == 4 ? (ng + 1) / 2 : ng;
  std::vector<uint8_t> packed(static_cast<size_t>(n) * packed_cols, 0);
  for (int r = 0; r < n; ++r) {
    for (int g = 0; g < ng; ++g) {
      const int zp = static_cast<int>(
          __half2float(zeros[static_cast<size_t>(r) * ng + g]));
      uint8_t& b = packed[static_cast<size_t>(r) * packed_cols +
                          (bits == 4 ? g / 2 : g)];
      b = static_cast<uint8_t>(bits == 4 ? b | (zp << ((g & 1) * 4)) : zp);
    }
  }
  std::vector<double> w(static_cast<size_t>(n) * k);
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < k; ++c) {
      const size_t i = static_cast<size_t>(r) * k + c;
      const int q = bits == 4 ? (qw[i / 2] >> ((c & 1) * 4)) & 0xF : qw[i];
      const size_t s = static_cast<size_t>(r) * ng + c / eff;
      const double zp = zero == Zero::kNone
                            ? (bits == 4 ? 8.0 : 128.0)
                            : static_cast<double>(__half2float(zeros[s]));
      w[i] = __half2float(scales[s]) * (q - zp);
    }
  }
  const bool has_zero = zero != Zero::kNone;
  const bool fp16_zero = has_zero && zero != Zero::kPacked;
  Dev<uint8_t> d_qw(qw), qpn_w(qw.size()), d_pz(packed), qpn_pz(packed.size());
  Dev<half> d_sc(scales), d_zp(zeros), qpn_sc(scales.size()),
      qpn_zp(zeros.size());
  const void* src_zp = nullptr;
  void* dst_zp = nullptr;
  if (fp16_zero) {
    src_zp = d_zp.ptr;
    dst_zp = qpn_zp.ptr;
  } else if (has_zero) {
    src_zp = d_pz.ptr;
    dst_zp = qpn_pz.ptr;
  }
  CHECK_OK(onecat_repack_wna16_to_qpn(sess, d_qw.ptr, d_sc.ptr, src_zp,
                                      qpn_w.ptr, qpn_sc.ptr, dst_zp, n, k, bits,
                                      group, has_zero, fp16_zero,
                                      OnecatStream{nullptr}));

  const std::string base = "wna16 w" + std::to_string(bits) + " n=" +
                           std::to_string(n) + " k=" + std::to_string(k) +
                           " group=" + std::to_string(group) + " zero=" +
                           std::to_string(static_cast<int>(zero)) +
                           (fuse_silu ? " silu" : "");
  Dev<half> ws(4u * 1024u * 1024u);
  for (bool qpn : {false, true}) {
    const void* weight = qpn ? qpn_w.ptr : d_qw.ptr;
    const void* scale = qpn ? qpn_sc.ptr : d_sc.ptr;
    const void* zp = qpn ? dst_zp : src_zp;
    const std::string tag = base + (qpn ? " qpn" : " row");

    Dev<half> dq(w.size());
    OnecatDequantWna16Desc qd{};
    qd.qweight = weight;
    qd.scales = scale;
    qd.qzeros = zp;
    qd.out_fp16 = dq.ptr;
    qd.n = n;
    qd.k = k;
    qd.bits = bits;
    qd.group_size = group;
    qd.has_zero_point = has_zero;
    qd.zeros_are_fp16 = fp16_zero;
    qd.layout = qpn ? ONECAT_LAYOUT_AWQ_QPN : ONECAT_LAYOUT_ROW_MAJOR;
    CHECK_OK(onecat_dequant_wna16_to_fp16(sess, &qd, OnecatStream{nullptr}));
    expect_close(tag + " dequant", dq.host(), w, 2e-3);

    // M = 40 runs twice: with a workspace (dequant + GEMM) and without.
    for (int variant = 0; variant < 6; ++variant) {
      const int ms[6] = {1, 3, 8, 16, 40, 40};
      const int m = ms[variant];
      const std::vector<half> x =
          random_half(static_cast<size_t>(m) * k, -1.0f, 1.0f);
      std::vector<double> full(static_cast<size_t>(m) * n);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
          double s = 0.0;
          for (int j = 0; j < k; ++j) {
            s += w[static_cast<size_t>(c) * k + j] *
                 __half2float(x[static_cast<size_t>(r) * k + j]);
          }
          full[static_cast<size_t>(r) * n + c] = s;
        }
      }
      std::vector<double> ref(static_cast<size_t>(m) * n_out);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n_out; ++c) {
          const double g = full[static_cast<size_t>(r) * n + c];
          ref[static_cast<size_t>(r) * n_out + c] =
              fuse_silu ? g / (1.0 + std::exp(-g)) *
                              full[static_cast<size_t>(r) * n + n_out + c]
                        : g;
        }
      }
      Dev<half> d_x(x), out(ref.size());
      OnecatGemmWna16Desc gd{};
      gd.input = d_x.ptr;
      gd.qweight = weight;
      gd.scales = scale;
      gd.qzeros = zp;
      gd.output = out.ptr;
      gd.workspace = variant == 4 ? ws.ptr : nullptr;
      gd.workspace_bytes = variant == 4 ? ws.count * sizeof(half) : 0;
      gd.m = m;
      gd.n = n;
      gd.k = k;
      gd.bits = bits;
      gd.group_size = group;
      gd.has_zero_point = has_zero;
      gd.zeros_are_fp16 = fp16_zero;
      gd.fuse_silu_mul = fuse_silu;
      gd.layout = qd.layout;
      CHECK_OK(onecat_gemm_wna16(sess, &gd, OnecatStream{nullptr}));
      const std::string name = tag + " m=" + std::to_string(m) +
                               (variant == 4 ? " ws" : "");
      expect_close(name, out.host(), ref, 3e-3);
      report(name + " guard", out.guard_intact(), "write behind the output");
    }
  }
}

void test_wna16(OnecatSession sess) {
  for (Zero zero : {Zero::kFraction, Zero::kMixed, Zero::kInteger, Zero::kNone,
                    Zero::kPacked}) {
    for (int group : {32, 128, -1}) {
      // 72 columns: two full tiles of 32 and a tail of 8.
      test_wna16_case(sess, 4, 72, 256, group, zero, false);
      test_wna16_case(sess, 4, 144, 256, group, zero, true);
    }
    // 8 groups: with 16 chunks per group, and with 12, which is not a
    // multiple of the eight chunks the unrolled loop takes per iteration.
    test_wna16_case(sess, 4, 72, 1024, 128, zero, false);
    test_wna16_case(sess, 4, 144, 1024, 128, zero, true);
    test_wna16_case(sess, 4, 72, 768, 96, zero, false);
    // 2 to 7 groups: fewer than the warps of the one-row kernel, whose chunk
    // runs then cross group borders, with 16 and with 4 chunks per group.
    for (int k : {384, 896}) {
      test_wna16_case(sess, 4, 72, k, 128, zero, false);
      test_wna16_case(sess, 4, 144, k, 128, zero, true);
    }
    test_wna16_case(sess, 4, 72, 224, 32, zero, false);
    // One and two large groups: the unrolled loop with fewer groups than warps,
    // with chunks left over after its eight per iteration.
    test_wna16_case(sess, 4, 72, 1152, 576, zero, false);
    test_wna16_case(sess, 4, 72, 1152, -1, zero, false);
    test_wna16_case(sess, 8, 72, 256, 128, zero, false);
    test_wna16_case(sess, 8, 72, 1024, 128, zero, false);
    test_wna16_case(sess, 8, 144, 1024, 128, zero, true);
  }
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  test_wna16(sess);
  onecat_session_destroy(sess);
  std::printf("test_wna16_zero_points: %d checks, %d failed\n", g_checked,
              g_failed);
  return g_failed == 0 && g_checked > 0 ? 0 : 1;
}
