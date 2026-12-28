// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Card test of the two dense FP8 tensor-core paths of the SM75 library against
// an FP64 host reference, through the public entries:
//   1. row-major weights, 2..16 tokens: onecat_gemm_fp8 (block tensor cores),
//      with scale blocks of 32 to 256 and K with and without a whole 128; the
//      other entries that pass such weights on (grouped2, dense_linear_ex);
//      and the same bytes of a row at different token counts
//   2. QPN8 weights, 17..256 tokens: onecat_gemm_fp8, grouped2 and
//      onecat_dense_linear_ex with one to five outputs or fused SiLU-Mul, with
//      and without a split-K workspace (m16n8k8 tile); the FP16 BA tail and the
//      DirectPush copy behind the tile, into local buffers
// Both paths also run with scale blocks of other row counts (block_n) than 128.
// Both sides of the selection bounds are covered. Witnesses that the new path
// ran, one per selection point: bytes that differ from main's path (row-major
// weights, onecat_gemm_fp8 with QPN8 weights) and calls without a workspace
// that only the tile serves (several outputs, fused).

#include "kernels/gemm/fp8_block_tc_sm75.h"
#include "kernels/gemm/fp8_qpn8_tile_sm75.h"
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

namespace tile = onecat::sm75::gemm_detail;

int g_cases = 0;
int g_failed = 0;

double e4m3(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  const double v = e == 0 ? std::ldexp(m / 8.0, -6)
                          : std::ldexp(1.0 + m / 8.0, e - 7);
  return s ? -v : v;
}

struct Device {
  void* ptr = nullptr;
  size_t bytes = 0;
  explicit Device(size_t n) : bytes(n) { CHECK_CUDA(cudaMalloc(&ptr, n + 16)); }
  Device(const void* src, size_t n) : Device(n) {
    CHECK_CUDA(cudaMemcpy(ptr, src, n, cudaMemcpyHostToDevice));
    // A copy from pageable memory may still be in flight here, and the
    // library's stream does not wait for it.
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
};

// Random activations, weight codes and block scales of one GEMM with `n` weight
// rows, and the FP64 product (m x n). The first rows of the activations, the
// codes and the scales are the same at every `m`.
struct Problem {
  int m, n, k, bn, bk;
  std::vector<half> x;
  std::vector<uint8_t> w;
  std::vector<float> s;
  std::vector<double> y;

  Problem(int m_, int n_, int k_, int bn_, int bk_, unsigned salt = 0)
      : m(m_), n(n_), k(k_), bn(bn_), bk(bk_) {
    const unsigned seed = static_cast<unsigned>(n * 31 + k + bk) + salt;
    std::mt19937 rng(seed), rng_x(seed + 1);
    std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
    std::uniform_real_distribution<float> us(0.5f / 64, 1.5f / 64);
    x.resize(static_cast<size_t>(m) * k);
    for (half& v : x) v = __float2half(ux(rng_x));
    w.resize(static_cast<size_t>(n) * k);
    for (uint8_t& b : w) {
      b = static_cast<uint8_t>(rng());
      if ((b & 0x7f) > 0x47) b = static_cast<uint8_t>(b & 0xbf);
    }
    const int cols = (k + bk - 1) / bk;
    s.resize(static_cast<size_t>((n + bn - 1) / bn) * cols);
    for (float& v : s) v = us(rng);
    y.assign(static_cast<size_t>(m) * n, 0.0);
    std::vector<double> row(k);
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) xf[i] = __half2float(x[i]);
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < k; ++i) {
        row[i] = e4m3(w[static_cast<size_t>(j) * k + i]) *
                 s[static_cast<size_t>(j / bn) * cols + i / bk];
      }
      for (int t = 0; t < m; ++t) {
        const float* a = xf.data() + static_cast<size_t>(t) * k;
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += row[i] * a[i];
        y[static_cast<size_t>(t) * n + j] = sum;
      }
    }
  }
};

// Largest deviation of the FP16 output from `ref`, relative to the RMS of
// `ref`, plus the FP16 rounding of the value itself.
std::vector<half> expect(const char* what, const Problem& p, const void* out,
                         const std::vector<double>& ref) {
  std::vector<half> got(ref.size());
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(got.data(), out, got.size() * sizeof(half),
                        cudaMemcpyDeviceToHost));
  double sq = 0.0;
  for (const double v : ref) sq += v * v;
  const double rms = std::sqrt(sq / ref.size()) + 1e-30;
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double v = __half2float(got[i]);
    const double d = (std::fabs(v - ref[i]) - std::fabs(ref[i]) / 1024) / rms;
    worst = std::max(worst, std::isfinite(v) ? d : 1e30);
  }
  ++g_cases;
  if (!(worst <= 4e-3)) {
    ++g_failed;
    std::printf("FAIL %s M=%d N=%d K=%d bn=%d bk=%d: %.3e\n", what, p.m, p.n,
                p.k, p.bn, p.bk, worst);
  }
  return got;
}

// `code_offset` moves the codes off their 16-byte boundary, which keeps the
// call on the CUDA-core GEMV. Returns the output.
std::vector<half> block_case(OnecatSession sess, OnecatStream stream, int m,
                             int n, int k, int bk, bool with_bias,
                             int bn = 128, size_t code_offset = 0) {
  const Problem p(m, n, k, bn, bk);
  Device x(p.x.data(), p.x.size() * sizeof(half));
  Device w(p.w.size() + code_offset);
  auto* codes = static_cast<uint8_t*>(w.ptr) + code_offset;
  CHECK_CUDA(cudaMemcpy(codes, p.w.data(), p.w.size(), cudaMemcpyHostToDevice));
  Device s(p.s.data(), p.s.size() * sizeof(float));
  std::vector<half> bias(n);
  std::vector<double> ref = p.y;
  for (int j = 0; j < n; ++j) bias[j] = __float2half(0.25f * ((j % 5) - 2));
  if (with_bias) {
    for (size_t i = 0; i < ref.size(); ++i) {
      ref[i] += __half2float(bias[i % n]);
    }
  }
  Device b(bias.data(), bias.size() * sizeof(half));
  Device out(ref.size() * sizeof(half));
  CHECK_CUDA(cudaMemset(out.ptr, 0x7e, out.bytes));
  OnecatGemmFp8Desc d{};
  d.input = x.ptr;
  d.weight_codes = codes;
  d.weight_scales = static_cast<const float*>(s.ptr);
  d.bias = with_bias ? b.ptr : nullptr;
  d.output = out.ptr;
  d.m = m;
  d.n = n;
  d.k = k;
  d.block_n = bn;
  d.block_k = bk;
  d.layout = ONECAT_LAYOUT_FP8_BLOCK32;
  CHECK_OK(onecat_gemm_fp8(sess, &d, stream));
  return expect(with_bias ? "block+bias" : "block", p, out.ptr, ref);
}

// The first rows of `many` (rows of `n` values) hold the bytes of `few`.
void expect_same_rows(const char* what, int m, int n,
                      const std::vector<half>& few,
                      const std::vector<half>& many) {
  ++g_cases;
  if (few.size() > many.size() ||
      std::memcmp(few.data(), many.data(), few.size() * sizeof(half)) != 0) {
    ++g_failed;
    std::printf("FAIL rows %s: M=%d N=%d differs from the larger count\n", what,
                m, n);
  }
}

// onecat_gemm_fp8_grouped2_sm70: two weights of n rows each, each with its own
// activations; the output columns of group g start at g * n.
std::vector<half> grouped_case(OnecatSession sess, OnecatStream stream, int m,
                               int n, int k, int bk) {
  const Problem p0(m, n, k, 128, bk), p1(m, n, k, 128, bk, 7919);
  std::vector<half> x = p0.x;
  std::vector<uint8_t> w = p0.w;
  std::vector<float> sc = p0.s;
  x.insert(x.end(), p1.x.begin(), p1.x.end());
  w.insert(w.end(), p1.w.begin(), p1.w.end());
  sc.insert(sc.end(), p1.s.begin(), p1.s.end());
  std::vector<double> ref(static_cast<size_t>(m) * 2 * n);
  for (int t = 0; t < m; ++t) {
    for (int j = 0; j < n; ++j) {
      const size_t at = static_cast<size_t>(t) * n + j;
      ref[static_cast<size_t>(t) * 2 * n + j] = p0.y[at];
      ref[static_cast<size_t>(t) * 2 * n + n + j] = p1.y[at];
    }
  }
  Device dx(x.data(), x.size() * sizeof(half));
  Device dw(w.data(), w.size());
  Device ds(sc.data(), sc.size() * sizeof(float));
  Device ws(size_t{64} << 20);
  Device out(ref.size() * sizeof(half));
  CHECK_CUDA(cudaMemset(out.ptr, 0x7e, out.bytes));
  OnecatGemmFp8Desc d{};
  d.input = dx.ptr;
  d.weight_codes = static_cast<const uint8_t*>(dw.ptr);
  d.weight_scales = static_cast<const float*>(ds.ptr);
  d.output = out.ptr;
  d.workspace = ws.ptr;
  d.workspace_bytes = ws.bytes;
  d.m = m;
  d.n = 2 * n;
  d.k = k;
  d.block_n = 128;
  d.block_k = bk;
  d.layout = ONECAT_LAYOUT_FP8_BLOCK32;
  CHECK_OK(onecat_gemm_fp8_grouped2_sm70(sess, &d, stream));
  return expect("grouped2", p0, out.ptr, ref);  // p0 names the shape
}

// onecat_dense_linear_ex with row-major weights: one output, several outputs
// or (fused: one width, 2 * width weight rows) SiLU-Mul. `code_offset` as in
// block_case. Returns the outputs, one after the other.
std::vector<half> linear_case(OnecatSession sess, OnecatStream stream, int m,
                              const std::vector<int32_t>& widths, int k, int bk,
                              bool fused, size_t code_offset = 0) {
  int total = 0;
  for (const int32_t v : widths) total += v;
  const int n = fused ? 2 * total : total;
  const Problem p(m, n, k, 128, bk);
  Device x(p.x.data(), p.x.size() * sizeof(half));
  Device w(p.w.size() + code_offset);
  auto* codes_ptr = static_cast<uint8_t*>(w.ptr) + code_offset;
  CHECK_CUDA(
      cudaMemcpy(codes_ptr, p.w.data(), p.w.size(), cudaMemcpyHostToDevice));
  Device s(p.s.data(), p.s.size() * sizeof(float));
  Device ws(size_t{64} << 20);
  std::vector<std::vector<double>> ref;
  int begin = 0;
  for (const int32_t width : widths) {
    std::vector<double> r(static_cast<size_t>(m) * width);
    for (int t = 0; t < m; ++t) {
      for (int j = 0; j < width; ++j) {
        const size_t at = static_cast<size_t>(t) * n + begin + j;
        r[static_cast<size_t>(t) * width + j] =
            fused ? p.y[at] / (1.0 + std::exp(-p.y[at])) * p.y[at + total]
                  : p.y[at];
      }
    }
    ref.push_back(std::move(r));
    begin += width;
  }
  std::vector<void*> outs;
  for (const auto& r : ref) {
    void* ptr = nullptr;
    CHECK_CUDA(cudaMalloc(&ptr, r.size() * sizeof(half)));
    CHECK_CUDA(cudaMemset(ptr, 0x7e, r.size() * sizeof(half)));
    outs.push_back(ptr);
  }
  const void* codes[1] = {codes_ptr};
  const void* scales[1] = {s.ptr};
  const int32_t w_n[1] = {n};
  OnecatDenseLinearExDesc d{};
  d.a_fp16 = static_cast<half*>(x.ptr);
  d.w_codes = codes;
  d.w_scales = scales;
  d.outputs = outs.data();
  d.w_n_list = w_n;
  d.out_n_list = widths.data();
  d.workspace = ws.ptr;
  d.workspace_bytes = ws.bytes;
  d.num_weights = 1;
  d.num_outs = static_cast<int32_t>(widths.size());
  d.m = m;
  d.k = k;
  d.block_n = 128;
  d.block_k = bk;
  d.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
  d.layout = ONECAT_LAYOUT_FP8_BLOCK32;
  d.fuse_silu_mul = fused;
  CHECK_OK(onecat_dense_linear_ex(sess, &d, stream));
  std::vector<half> all;
  for (size_t i = 0; i < ref.size(); ++i) {
    const std::vector<half> got =
        expect(fused ? "linear fused" : "linear", p, outs[i], ref[i]);
    all.insert(all.end(), got.begin(), got.end());
    cudaFree(outs[i]);
  }
  return all;
}

// How a QPN8 case calls the library.
struct Call {
  size_t ws_bytes = size_t{64} << 20;
  bool gemm_fp8 = false;    // onecat_gemm_fp8 instead of dense_linear_ex
  bool with_bias = false;   // gemm_fp8 only
  bool zero_bias = false;   // gemm_fp8 only: a bias of zeros, main's path
  int bn = 128;             // weight rows of one scale
  bool tail = false;        // dense_linear_ex only: BA tail and DirectPush
};

// widths: the output columns; fused: one width, weight rows = 2 * width.
// Returns the outputs, one after the other.
std::vector<half> qpn_case(OnecatSession sess, OnecatStream stream, int m,
                           const std::vector<int32_t>& widths, int k, int bk,
                           bool fused, Call call = {}) {
  int total = 0;
  for (const int32_t v : widths) total += v;
  const int n = fused ? 2 * total : total;
  const Problem p(m, n, k, call.bn, bk);
  Device x(p.x.data(), p.x.size() * sizeof(half));
  auto* input = static_cast<half*>(x.ptr);
  Device raw(p.w.data(), p.w.size());
  Device packed(p.w.size());
  Device s(p.s.data(), p.s.size() * sizeof(float));
  Device ws(std::max<size_t>(call.ws_bytes, 16));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(raw.ptr, packed.ptr, 1, n, k, stream));
  std::vector<half> bias(total);
  for (int j = 0; j < total; ++j) bias[j] = __float2half(0.25f * ((j % 5) - 2));
  Device b(bias.data(), bias.size() * sizeof(half));
  const std::vector<half> zeros(total, __float2half(0.0f));
  Device z(zeros.data(), zeros.size() * sizeof(half));
  std::vector<std::vector<double>> ref;
  int begin = 0;
  for (const int32_t width : widths) {
    std::vector<double> r(static_cast<size_t>(m) * width);
    for (int t = 0; t < m; ++t) {
      for (int j = 0; j < width; ++j) {
        const size_t at = static_cast<size_t>(t) * n + begin + j;
        double v = fused ? p.y[at] / (1.0 + std::exp(-p.y[at])) * p.y[at + total]
                         : p.y[at];
        if (call.with_bias) v += __half2float(bias[begin + j]);
        r[static_cast<size_t>(t) * width + j] = v;
      }
    }
    ref.push_back(std::move(r));
    begin += width;
  }
  std::vector<void*> outs;
  for (const auto& r : ref) {
    void* ptr = nullptr;
    CHECK_CUDA(cudaMalloc(&ptr, r.size() * sizeof(half)));
    CHECK_CUDA(cudaMemset(ptr, 0x7e, r.size() * sizeof(half)));
    outs.push_back(ptr);
  }
  if (call.gemm_fp8) {
    OnecatGemmFp8Desc d{};
    d.input = input;
    d.weight_codes = static_cast<const uint8_t*>(packed.ptr);
    d.weight_scales = static_cast<const float*>(s.ptr);
    d.bias = call.with_bias ? b.ptr : (call.zero_bias ? z.ptr : nullptr);
    d.output = outs[0];
    d.workspace = call.ws_bytes != 0 ? ws.ptr : nullptr;
    d.workspace_bytes = call.ws_bytes;
    d.m = m;
    d.n = n;
    d.k = k;
    d.block_n = call.bn;
    d.block_k = bk;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    CHECK_OK(onecat_gemm_fp8(sess, &d, stream));
  } else {
    const void* codes[1] = {packed.ptr};
    const void* scales[1] = {s.ptr};
    const int32_t w_n[1] = {n};
    OnecatDenseLinearExDesc d{};
    d.a_fp16 = input;
    d.w_codes = codes;
    d.w_scales = scales;
    d.outputs = outs.data();
    d.w_n_list = w_n;
    d.out_n_list = widths.data();
    d.workspace = call.ws_bytes != 0 ? ws.ptr : nullptr;
    d.workspace_bytes = call.ws_bytes;
    d.num_weights = 1;
    d.num_outs = static_cast<int32_t>(widths.size());
    d.m = m;
    d.k = k;
    d.block_n = call.bn;
    d.block_k = bk;
    d.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    d.fuse_silu_mul = fused;
    // The tail reads the same activations; the push goes to local buffers
    // that stand for the peer's two slots (generation 0: slot 1 is written).
    constexpr int kTailRows = 64;
    const Problem tail(m, kTailRows, k, 128, bk);
    std::vector<half> tail_w(static_cast<size_t>(kTailRows) * k);
    std::vector<double> tail_ref(static_cast<size_t>(m) * kTailRows, 0.0);
    for (size_t i = 0; i < tail_w.size(); ++i) {
      tail_w[i] = __float2half((static_cast<int>(tail.w[i]) - 128) / 8192.0f);
    }
    for (int t = 0; t < m; ++t) {
      for (int j = 0; j < kTailRows; ++j) {
        for (int i = 0; i < k; ++i) {
          tail_ref[static_cast<size_t>(t) * kTailRows + j] +=
              static_cast<double>(__half2float(tail_w[j * k + i])) *
              __half2float(p.x[static_cast<size_t>(t) * k + i]);
        }
      }
    }
    Device dw(tail_w.data(), tail_w.size() * sizeof(half));
    Device out_ba(tail_ref.size() * sizeof(half));
    const size_t push_bytes =
        static_cast<size_t>(m) * widths[0] * sizeof(half);
    Device slot0(push_bytes), slot1(push_bytes);
    const uint32_t gen = 0;
    Device push_gen(&gen, sizeof(gen));
    if (call.tail) {
      CHECK_CUDA(cudaMemset(slot1.ptr, 0, push_bytes));
      d.ba_fp16_weight = dw.ptr;
      d.out_ba = out_ba.ptr;
      d.n_ba = kTailRows;
      d.slot0_peer0 = slot0.ptr;
      d.slot1_peer0 = slot1.ptr;
      d.push_gen = static_cast<const uint32_t*>(push_gen.ptr);
      d.push_world_size = 2;
    }
    CHECK_OK(onecat_dense_linear_ex(sess, &d, stream));
    if (call.tail) {
      expect("tail", p, out_ba.ptr, tail_ref);
      std::vector<half> local(static_cast<size_t>(m) * widths[0]);
      std::vector<half> pushed(local.size());
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(local.data(), outs[0], push_bytes,
                            cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(pushed.data(), slot1.ptr, push_bytes,
                            cudaMemcpyDeviceToHost));
      expect_same_rows("push", m, widths[0], local, pushed);
    }
  }
  std::vector<half> all;
  for (size_t i = 0; i < ref.size(); ++i) {
    const std::vector<half> got =
        expect(fused ? "qpn fused" : (widths.size() > 1 ? "qpn split outputs"
                                                        : "qpn"),
               p, outs[i], ref[i]);
    all.insert(all.end(), got.begin(), got.end());
    cudaFree(outs[i]);
  }
  return all;
}

// onecat_gemm_fp8_grouped2_sm70 with QPN8 weights: as grouped_case, each
// group packed on its own. Returns the columns of group 0.
std::vector<half> qpn_grouped_case(OnecatSession sess, OnecatStream stream,
                                   int m, int n, int k) {
  const Problem p0(m, n, k, 128, 128), p1(m, n, k, 128, 128, 7919);
  std::vector<half> x = p0.x;
  std::vector<float> sc = p0.s;
  x.insert(x.end(), p1.x.begin(), p1.x.end());
  sc.insert(sc.end(), p1.s.begin(), p1.s.end());
  Device raw0(p0.w.data(), p0.w.size()), raw1(p1.w.data(), p1.w.size());
  Device packed(p0.w.size() + p1.w.size());
  auto* codes = static_cast<uint8_t*>(packed.ptr);
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(raw0.ptr, codes, 1, n, k, stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(raw1.ptr, codes + p0.w.size(), 1, n, k,
                                       stream));
  std::vector<double> ref(static_cast<size_t>(m) * 2 * n);
  for (int t = 0; t < m; ++t) {
    for (int j = 0; j < n; ++j) {
      const size_t at = static_cast<size_t>(t) * n + j;
      ref[static_cast<size_t>(t) * 2 * n + j] = p0.y[at];
      ref[static_cast<size_t>(t) * 2 * n + n + j] = p1.y[at];
    }
  }
  Device dx(x.data(), x.size() * sizeof(half));
  Device ds(sc.data(), sc.size() * sizeof(float));
  Device ws(size_t{64} << 20);
  Device out(ref.size() * sizeof(half));
  CHECK_CUDA(cudaMemset(out.ptr, 0x7e, out.bytes));
  OnecatGemmFp8Desc d{};
  d.input = dx.ptr;
  d.weight_codes = codes;
  d.weight_scales = static_cast<const float*>(ds.ptr);
  d.output = out.ptr;
  d.workspace = ws.ptr;
  d.workspace_bytes = ws.bytes;
  d.m = m;
  d.n = 2 * n;
  d.k = k;
  d.block_n = 128;
  d.block_k = 128;
  d.layout = ONECAT_LAYOUT_FP8_QPN8;
  CHECK_OK(onecat_gemm_fp8_grouped2_sm70(sess, &d, stream));
  const std::vector<half> all = expect("grouped2 qpn", p0, out.ptr, ref);
  std::vector<half> first;
  for (int t = 0; t < m; ++t) {
    first.insert(first.end(), all.begin() + static_cast<size_t>(t) * 2 * n,
                 all.begin() + static_cast<size_t>(t) * 2 * n + n);
  }
  return first;
}

// The tensor-core paths sum in another order than the paths they replace, so
// equal bytes mean that they did not run.
void expect_other_bytes(const char* what, const std::vector<half>& tile_out,
                        const std::vector<half>& main_out) {
  ++g_cases;
  if (tile_out.size() == main_out.size() &&
      std::memcmp(tile_out.data(), main_out.data(),
                  tile_out.size() * sizeof(half)) == 0) {
    ++g_failed;
    std::printf("FAIL witness %s: the bytes of main's path\n", what);
  }
}

void check(bool ok, const char* what) {
  ++g_cases;
  if (!ok) {
    ++g_failed;
    std::printf("FAIL rule: %s\n", what);
  }
}

void rule_cases() {
  alignas(16) static unsigned char aligned[32];
  tile::Fp8TileArgs a{};
  a.input = reinterpret_cast<const half*>(aligned);
  a.codes = aligned;
  a.num_outs = 1;
  a.outputs[0] = reinterpret_cast<half*>(aligned);
  a.outputs[1] = reinterpret_cast<half*>(aligned);
  a.widths[0] = 4096;
  a.m = 64;
  a.n_out = 4096;
  a.k = 4096;
  a.block_n = 128;
  a.block_k = 128;
  a.workspace = aligned;
  a.workspace_bytes = size_t{1} << 30;
  const auto takes = [&](auto change) {
    tile::Fp8TileArgs b = a;
    change(b);
    return tile::fp8_qpn8_tile_takes(b, 72);
  };
  check(tile::fp8_qpn8_tile_takes(a, 72), "base");
  check(!takes([](auto& b) { b.m = 16; }), "m 16");
  check(takes([](auto& b) { b.m = 17; }), "m 17");
  check(takes([](auto& b) { b.m = 192; }), "three rows at long k");
  check(!takes([](auto& b) { b.m = 193; }), "four rows below their k");
  check(takes([](auto& b) {
          b.m = 193;
          b.k = 4608;
        }),
        "four rows at their k");
  check(!takes([](auto& b) {
          b.m = 256;
          b.k = 4544;
        }),
        "m 256 below the four-row k");
  check(takes([](auto& b) {
          b.m = 256;
          b.k = 4608;
        }),
        "m 256");
  check(!takes([](auto& b) {
          b.m = 257;
          b.k = 8192;
        }),
        "m 257");
  check(takes([](auto& b) { b.k = 1024; }), "k at the first");
  check(!takes([](auto& b) { b.k = 960; }), "k below the first");
  check(!takes([](auto& b) { b.k = 2080; }), "k not 64");
  check(takes([](auto& b) {
          b.m = 112;
          b.k = 1024;
        }),
        "plain up to 112 tokens at the first k");
  check(!takes([](auto& b) {
          b.m = 113;
          b.k = 1024;
        }),
        "plain above 112 tokens at the first k");
  check(takes([](auto& b) {
          b.m = 128;
          b.k = 1088;
        }),
        "plain full rows at their k");
  check(tile::fp8_qpn8_tile_serves(128, 4096, true, 1024),
        "fused full rows at the first k");
  check(!takes([](auto& b) {
          b.m = 129;
          b.k = 4032;
        }),
        "long k from 129 tokens");
  const auto plain = [](auto& b, int n) { b.n_out = b.widths[0] = n; };
  check(!takes([&](auto& b) { plain(b, 2552); }), "narrow plain");
  check(takes([&](auto& b) { plain(b, 2560); }), "plain at the first n");
  check(tile::fp8_qpn8_tile_serves(64, 256, true, 4096), "fused first n");
  check(!tile::fp8_qpn8_tile_serves(64, 248, true, 4096), "fused narrow");
  check(tile::fp8_qpn8_tile_serves(64, 4096, true, 1024), "fused short k");
  check(!tile::fp8_qpn8_tile_serves(64, 4096, true, 960), "fused below k");
  check(!tile::fp8_qpn8_tile_serves(129, 4096, true, 4032),
        "fused long k from 129 tokens");
  check(!takes([](auto& b) { b.block_k = 32; }), "block_k below a step");
  check(!takes([&](auto& b) { plain(b, 4100); }), "n not 8");
  check(!takes([](auto& b) { b.input += 4; }), "input alignment");
  check(!takes([](auto& b) {
          b.codes = static_cast<const unsigned char*>(b.codes) + 8;
        }),
        "code alignment");
  check(!takes([](auto& b) { b.block_n = 4; }), "block_n below 8");
  check(!takes([](auto& b) { b.block_n = 12; }), "block_n not 8");
  const auto two = [](auto& b, int w0, int w1) {
    b.num_outs = 2;
    b.widths[0] = w0;
    b.widths[1] = w1;
  };
  check(takes([&](auto& b) { two(b, 2048, 2048); }), "two outputs");
  check(!takes([&](auto& b) { two(b, 4092, 4); }), "width not 8");
  check(!takes([&](auto& b) { two(b, 2048, 2040); }), "widths below n");
  check(!takes([&](auto& b) { two(b, 2048, 2056); }), "widths above n");
  check(!takes([&](auto& b) {
          two(b, 2048, 2048);
          b.outputs[1] = nullptr;
        }),
        "null output");
  auto* const off_by_one = reinterpret_cast<half*>(aligned) + 1;
  check(!takes([&](auto& b) {
          two(b, 2048, 2048);
          b.outputs[0] = off_by_one;
        }),
        "first output 2 bytes off");
  check(!takes([&](auto& b) {
          two(b, 2048, 2048);
          b.outputs[1] = off_by_one;
        }),
        "later output 2 bytes off");
  // A split-K count needs a workspace for its partial sums.
  const auto split = tile::fp8_qpn8_tile_split(64, 20, false, 8192, 72);
  check(split > 1, "narrow GEMM splits K");
  check(!takes([&](auto& b) {
          plain(b, 2560);
          b.k = 8192;
          b.workspace_bytes = 0;
        }),
        "split without workspace");
  check(tile::fp8_qpn8_tile_split(17, 144, false, 1024, 72) == 1,
        "plain GEMM in one slice");
  check(tile::fp8_qpn8_tile_split(17, 144, true, 4096, 72) == 1,
        "fused GEMM in one slice");
  check(tile::fp8_block_kb_shift(1024, 128) == 2, "block shift");
  check(tile::fp8_block_kb_shift(1024, 16) == -1, "block below a group");
  check(tile::fp8_block_takes(2, 16, 2560, 128), "block first k");
  check(!tile::fp8_block_takes(2, 16, 2432, 128), "block below the first k");
  check(!tile::fp8_block_takes(8, 4096, 4096, 128), "page rows, one group");
  check(tile::fp8_block_takes(9, 4096, 4096, 128), "page rows, two groups");
  check(tile::fp8_block_takes(8, 3584, 4096, 128), "rows below the band");
  check(!tile::fp8_block_takes(8, 3600, 4096, 128), "first row of the band");
  check(!tile::fp8_block_takes(8, 6128, 4096, 128), "last row of the band");
  check(tile::fp8_block_takes(8, 6144, 4096, 128), "rows above the band");
  check(tile::fp8_block_takes(8, 4096, 4224, 128), "beside the page k");
  check(tile::fp8_block_takes(8, 4096, 4096, 64), "page k on GEMV weights");
  check(tile::fp8_block_takes(2, 16, 64, 32), "GEMV first k");
  check(!tile::fp8_block_takes(2, 16, 48, 32), "GEMV below the first k");
  check(tile::fp8_block_takes(2, 16, 144, 128), "k not 128");
  check(tile::fp8_block_takes(2, 16, 2048, 32), "32 blocks below 2560");
  check(!tile::fp8_block_takes(2, 16, 2568, 128), "k not 16");
  check(!tile::fp8_block_takes(2, 16, 2560, 16), "block of 16");
  check(!tile::fp8_block_takes(2, 16, 2560, 48), "block not a power of two");
  check(!tile::fp8_block_takes(2, 16, 960, 1000), "block_k no multiple of 16");
}

}  // namespace

int main() {
  rule_cases();
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));

  // 1. Block tensor cores. Where the BN = 16 kernel reads the weights: from
  // K = 2560, and at K = 4096 with up to 8 tokens outside a band of rows.
  // 2288 / 2304 rows: 143 / 144 tiles, around two per SM of 72; M 8 / 9: one
  // and two token groups.
  for (const int m : {2, 3, 8, 9, 16}) {
    for (const int n : {16, 272, 1024, 2288, 2304}) {
      block_case(sess, stream, m, n, 2560, 128, false);
    }
    block_case(sess, stream, m, 1040, 2432, 128, false);
    block_case(sess, stream, m, 272, 4096, 128, false);
    block_case(sess, stream, m, 4096, 4096, 128, false);
    block_case(sess, stream, m, 1040, 4224, 128, true);
    block_case(sess, stream, m, 1040, 4224, 256, false);
    block_case(sess, stream, m, 1040, 2688, 2688, false);
    // Scale blocks of 32 (narrow loads), K with and without a whole 128 or a
    // whole 32, and the shortest K on either side of the bound.
    for (const int k : {48, 64, 144, 1040, 2064, 6144}) {
      block_case(sess, stream, m, 272, k, 32, false);
    }
    block_case(sess, stream, m, 2320, 6144, 32, false);
    block_case(sess, stream, m, 1040, 2080, 32, true);
    // Scale blocks of 64 and 256 (wide loads) with a K tail.
    block_case(sess, stream, m, 272, 176, 64, false);
    block_case(sess, stream, m, 1040, 2624, 64, false);
    block_case(sess, stream, m, 1040, 4096, 64, false);
    block_case(sess, stream, m, 272, 2624, 256, true);
  }
  // Scale rows of other row counts than 128, narrow and wide loads.
  for (const int m : {2, 9, 16}) {
    block_case(sess, stream, m, 272, 1040, 32, false, 16);
    block_case(sess, stream, m, 1040, 2560, 128, false, 32);
    block_case(sess, stream, m, 1040, 2624, 64, true, 64);
  }
  // The new kernel runs: with codes 8 bytes behind a 16-byte boundary the same
  // weights run on the GEMV.
  expect_other_bytes("block",
                     block_case(sess, stream, 8, 1040, 2064, 32, false),
                     block_case(sess, stream, 8, 1040, 2064, 32, false, 128, 8));

  // The other entries with row-major weights: grouped2, and dense_linear_ex
  // with one output, several (through the workspace) and fused SiLU-Mul, which
  // with scale blocks of 32 goes through the workspace too.
  for (const int m : {2, 9, 16}) {
    grouped_case(sess, stream, m, 272, 2688, 128);
    grouped_case(sess, stream, m, 272, 1040, 32);
    linear_case(sess, stream, m, {272}, 2688, 128, false);
    linear_case(sess, stream, m, {256, 16}, 2064, 32, false);
    linear_case(sess, stream, m, {272}, 2064, 32, true);
  }
  expect_other_bytes("linear",
                     linear_case(sess, stream, 8, {272}, 2064, 32, false),
                     linear_case(sess, stream, 8, {272}, 2064, 32, false, 8));

  // A row has the same bytes at every count from 2 to 16 tokens (one and two
  // token groups, one and more CTAs along the tokens).
  struct Weight {
    int n, k, bk;
  };
  for (const Weight c : {Weight{272, 1040, 32}, Weight{1040, 2688, 128},
                         Weight{1040, 4096, 64}, Weight{2304, 2560, 128}}) {
    const std::vector<half> all =
        block_case(sess, stream, 16, c.n, c.k, c.bk, false);
    for (const int m : {2, 3, 8, 9, 15}) {
      expect_same_rows("block", m, c.n, block_case(sess, stream, m, c.n, c.k, c.bk, false), all);
    }
  }
  // At K = 4096 and in the band of rows left to the BN = 16 kernel up to 8
  // tokens, the counts on one side of 8 agree with each other.
  for (const int top : {8, 16}) {
    const std::vector<half> all =
        block_case(sess, stream, top, 4096, 4096, 128, false);
    for (const int m : {top == 8 ? 2 : 9, top - 1}) {
      expect_same_rows("page rows", m, 4096,
                       block_case(sess, stream, m, 4096, 4096, 128, false),
                       all);
    }
  }
  // A block_k of at least K that is no multiple of 16 keeps 1 token on the
  // GEMV kernel of 2 to 16 tokens: those rows stay the same.
  {
    const std::vector<half> all =
        block_case(sess, stream, 8, 272, 960, 1000, false);
    for (const int m : {1, 2}) {
      expect_same_rows("block_k 1000", m, 272,
                       block_case(sess, stream, m, 272, 960, 1000, false), all);
    }
  }

  // 2. QPN8 tile and its neighbours, on both sides of the token, width and K
  // bounds.
  for (const int m : {16, 17, 32, 33, 64, 65, 128}) {
    qpn_case(sess, stream, m, {2560}, 1024, 128, false);
    qpn_case(sess, stream, m, {2048, 384, 192}, 1088, 128, false);
  }
  for (const int m : {17, 64, 129, 192, 193, 256, 257}) {
    const int k = m > 192 ? 4608 : 4096;
    qpn_case(sess, stream, m, {264}, k, 128, true);
    qpn_case(sess, stream, m, {2560, 8, 32, 24}, k, 256, false);
  }
  qpn_case(sess, stream, 65, {2552}, 1024, 128, false);
  qpn_case(sess, stream, 65, {4808}, 4096, 4096, true);
  qpn_case(sess, stream, 65, {2048, 1024}, 1024, 128, false);
  qpn_case(sess, stream, 65, {2048, 512, 512, 256, 256}, 1024, 128, false);
  // Fused below K = 4096.
  for (const int m : {17, 64, 128}) {
    qpn_case(sess, stream, m, {2560}, 1024, 128, true);
    qpn_case(sess, stream, m, {1280}, 4032, 128, true);
  }
  for (const int m : {17, 80, 200}) {
    // Few column CTAs with long K: split-K with and without the workspace.
    qpn_case(sess, stream, m, {2560}, 8192, 128, false);
    qpn_case(sess, stream, m, {2560}, 8192, 128, false, {0});
    qpn_case(sess, stream, m, {256}, 8192, 128, true);
  }
  qpn_case(sess, stream, 17, {10240}, 1024, 128, false);
  // As many column CTAs as two per SM of 72: one slice, so the tile kernel
  // itself writes the outputs (plain and fused).
  qpn_case(sess, stream, 17, {18432}, 1024, 128, false);
  qpn_case(sess, stream, 17, {9216}, 4096, 128, true);
  // Without a workspace only the tile serves several outputs or a fused GEMM
  // (main's paths put the whole product there first).
  qpn_case(sess, stream, 17, {6144, 6144, 6144}, 1024, 128, false, {0});
  qpn_case(sess, stream, 17, {9216}, 4096, 128, true, {0});
  qpn_case(sess, stream, 17, {9216}, 1024, 128, true, {0});

  // onecat_gemm_fp8 with QPN8 weights; a bias stays on main's path, and with
  // a bias of zeros that path gives its bytes without the bias.
  const size_t ws = size_t{64} << 20;
  qpn_case(sess, stream, 64, {2560}, 1024, 128, false, {ws, true, true});
  expect_other_bytes(
      "gemm_fp8",
      qpn_case(sess, stream, 64, {2560}, 1024, 128, false, {ws, true}),
      qpn_case(sess, stream, 64, {2560}, 1024, 128, false,
               {ws, true, false, true}));

  // The tile with scale rows of other row counts than 128.
  for (const int bn : {8, 64}) {
    for (const int m : {17, 65}) {
      qpn_case(sess, stream, m, {2560}, 1024, 128, false,
               {ws, true, false, false, bn});
      qpn_case(sess, stream, m, {2048, 384, 192}, 1088, 128, false,
               {ws, false, false, false, bn});
      qpn_case(sess, stream, m, {264}, 4096, 128, true,
               {ws, false, false, false, bn});
    }
  }
  // grouped2 with QPN8 weights reaches the tile for each group.
  for (const int m : {17, 65}) {
    expect_other_bytes(
        "grouped2 qpn", qpn_grouped_case(sess, stream, m, 2560, 1024),
        qpn_case(sess, stream, m, {2560}, 1024, 128, false,
                 {ws, true, false, true}));
  }
  // Behind the tile: the FP16 BA tail and the DirectPush copy of output 0.
  for (const int m : {17, 65}) {
    qpn_case(sess, stream, m, {2048, 384, 192}, 1088, 128, false,
             {ws, false, false, false, 128, true});
  }

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s: %d cases, %d failed\n", g_failed == 0 ? "PASS" : "FAIL",
              g_cases, g_failed);
  return g_failed == 0 ? 0 : 1;
}
