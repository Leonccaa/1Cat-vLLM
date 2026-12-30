// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_gemm_int8_qpn8_sm70 of the SM75 backend against a host reference,
// across the row counts, K, N, output splits and input and output alignments
// at which the dispatcher changes kernels.
//
// Exact cases: the activations are multiples of 1/8 and the scales 1 or 3 times
// a power of two, so every product and every partial sum is exact in FP32 and
// every scaled weight is exact in FP16. Each output must equal the FP16
// rounding of the FP64 reference bit for bit, whatever the summation order.
//
// Rounding cases: Gaussian activations and arbitrary FP16 scales, so the sums
// round. The reference is the FP64 sum of weight times activation, where the
// weight is code times scale as the kernel forms it: exact up to 8 rows,
// rounded to FP16 above. With T the sum of the magnitudes of the terms (times
// alpha), a term passes through at most `adds` FP32 additions, each off by less
// than one ulp whatever its rounding mode, so the FP32 result is within
// adds * 2^-23 * T of the reference. The store to FP16 adds half an ulp,
// 2^-11 of the result (2^-25 below the normal range).

#include "onecat/ops_gemm.h"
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

#define CHECK_OK(expr)                                              \
  do {                                                              \
    OnecatStatus _st = (expr);                                      \
    if (_st != ONECAT_OK) {                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__, \
                   __LINE__, #expr, int(_st), onecat_last_error()); \
      std::exit(1);                                                 \
    }                                                               \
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

constexpr uint16_t kSentinel = 0x7b00;  // 57344, far from every result
constexpr int kGuard = 64;              // halfs before and after an output

uint16_t bits(float v) { return __half_as_ushort(__float2half_rn(v)); }

struct Device {
  void* p = nullptr;
  explicit Device(size_t bytes) { CHECK_CUDA(cudaMalloc(&p, bytes)); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  void upload(const void* src, size_t bytes, size_t offset = 0) {
    CHECK_CUDA(cudaMemcpy(static_cast<char*>(p) + offset, src, bytes,
                          cudaMemcpyHostToDevice));
  }
  template <typename T>
  std::vector<T> download(size_t count) const {
    std::vector<T> host(count);
    CHECK_CUDA(
        cudaMemcpy(host.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
};

// Byte of (column, k) in the pre-pack: [N/32][K/16][32 columns][16 k].
size_t code_index(int col, int k_index, int k) {
  return ((static_cast<size_t>(col >> 5) * (k >> 4) + (k_index >> 4)) * 32 +
          (col & 31)) *
             16 +
         (k_index & 15);
}

struct Weights {
  int n, k;
  std::vector<int8_t> codes;
  std::vector<uint16_t> scales;  // [K/128][N]
  Device d_codes, d_scales;

  Weights(int n_, int k_, bool rounding, std::mt19937& rng)
      : n(n_),
        k(k_),
        codes(static_cast<size_t>(n_) * k_),
        scales(static_cast<size_t>(k_ / 128) * n_),
        d_codes(static_cast<size_t>(n_) * k_),
        d_scales(static_cast<size_t>(k_ / 128) * n_ * 2) {
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_int_distribution<int> power(-3, 0);
    std::uniform_real_distribution<float> any(0.001f, 0.01f);
    for (int8_t& c : codes) c = static_cast<int8_t>(code(rng));
    for (uint16_t& s : scales) {
      s = bits(rounding ? any(rng)
                        : std::ldexp(rng() % 2 ? 1.0f : 3.0f, power(rng)));
    }
    d_codes.upload(codes.data(), codes.size());
    d_scales.upload(scales.data(), scales.size() * 2);
  }

  double scale(int kb, int col) const {
    return __half2float(
        __ushort_as_half(scales[static_cast<size_t>(kb) * n + col]));
  }
};

struct Case {
  int m, k;
  std::vector<int> outs;
  float alpha;
  int a_offset;        // bytes past a 16-byte boundary
  int out_offset = 0;  // halfs the last output lies past an 8-byte boundary
  bool rounding = false;
};

// Largest error of a rounding case as a fraction of its bound, up to 8 rows
// and above.
double worst_of_bound[2] = {0.0, 0.0};

int run_case(const Case& c, OnecatStream stream) {
  int n = 0;
  for (int width : c.outs) n += width;
  std::mt19937 rng(static_cast<unsigned>(c.m * 7919 + c.k * 31 + n));
  const Weights w(n, c.k, c.rounding, rng);

  std::vector<uint16_t> a(static_cast<size_t>(c.m) * c.k);
  std::vector<double> a_value(a.size());
  std::uniform_int_distribution<int> eighth(-8, 8);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = bits(c.rounding ? gauss(rng) : eighth(rng) / 8.0f);
    a_value[i] = __half2float(__ushort_as_half(a[i]));
  }
  Device d_a(a.size() * 2 + 16);
  d_a.upload(a.data(), a.size() * 2, static_cast<size_t>(c.a_offset));

  // Every output has one row more than M, between two guards.
  std::vector<Device*> d_out;
  std::vector<void*> outputs;
  std::vector<int32_t> widths;
  std::vector<size_t> leads;
  for (size_t o = 0; o < c.outs.size(); ++o) {
    const int width = c.outs[o];
    const size_t lead =
        kGuard + (o + 1 == c.outs.size() ? c.out_offset : 0);
    const size_t count = static_cast<size_t>(c.m + 1) * width + lead + kGuard;
    d_out.push_back(new Device(count * 2));
    const std::vector<uint16_t> fill(count, kSentinel);
    d_out.back()->upload(fill.data(), count * 2);
    outputs.push_back(static_cast<uint16_t*>(d_out.back()->p) + lead);
    widths.push_back(width);
    leads.push_back(lead);
  }

  OnecatGemmInt8Qpn8Desc desc{};
  desc.a = static_cast<char*>(d_a.p) + c.a_offset;
  desc.codes = w.d_codes.p;
  desc.scales_f16 = w.d_scales.p;
  desc.outputs = outputs.data();
  desc.n_list = widths.data();
  desc.num_outs = static_cast<int32_t>(c.outs.size());
  desc.m = c.m;
  desc.k = c.k;
  desc.alpha = c.alpha;
  // A pageable upload may still be in flight when cudaMemcpy returns, and the
  // stream under test does not wait for it.
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_OK(onecat_gemm_int8_qpn8_sm70(&desc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  // Activations by K position, so the rows of one column sum side by side.
  std::vector<double> x(a.size());
  for (int row = 0; row < c.m; ++row) {
    for (int i = 0; i < c.k; ++i) {
      x[static_cast<size_t>(i) * c.m + row] =
          a_value[static_cast<size_t>(row) * c.k + i];
    }
  }
  // FP32 additions a term passes through at most: the products of one warp's
  // accumulator (64 K up to 8 rows, with one more addition per 64-K step; a
  // quarter of K or less above), then the warps' parts and alpha.
  const int adds = c.m <= 8 ? 64 + c.k / 64 + 9 : c.k / 4 + 9;

  int bad = 0;
  int col0 = 0;
  std::vector<double> weight(c.k), sum(c.m), magnitude(c.m);
  for (size_t o = 0; o < c.outs.size(); ++o) {
    const int width = c.outs[o];
    const size_t lead = leads[o];
    const size_t count = static_cast<size_t>(c.m + 1) * width + lead + kGuard;
    const std::vector<uint16_t> got = d_out[o]->download<uint16_t>(count);
    for (size_t i = 0; i < lead; ++i) bad += got[i] != kSentinel;
    for (size_t i = 0; i < kGuard; ++i) bad += got[count - 1 - i] != kSentinel;
    for (int col = 0; col < width; ++col) {
      bad += got[lead + static_cast<size_t>(c.m) * width + col] != kSentinel;
    }
    for (int col = 0; col < width; ++col) {
      for (int i = 0; i < c.k; ++i) {
        const double v = w.codes[code_index(col0 + col, i, c.k)] *
                         w.scale(i / 128, col0 + col);
        weight[i] =
            c.m <= 8
                ? v
                : __half2float(__float2half_rn(static_cast<float>(v)));
      }
      std::fill(sum.begin(), sum.end(), 0.0);
      std::fill(magnitude.begin(), magnitude.end(), 0.0);
      for (int i = 0; i < c.k; ++i) {
        const double* xi = x.data() + static_cast<size_t>(i) * c.m;
        for (int row = 0; row < c.m; ++row) {
          sum[row] += weight[i] * xi[row];
          magnitude[row] += std::fabs(weight[i] * xi[row]);
        }
      }
      for (int row = 0; row < c.m; ++row) {
        const double ref = sum[row] * c.alpha;
        const uint16_t want = bits(static_cast<float>(ref));
        const uint16_t have =
            got[lead + static_cast<size_t>(row) * width + col];
        bool wrong;
        if (c.rounding) {
          const double fp32 =
              adds * std::ldexp(magnitude[row] * c.alpha, -23);
          const double bound = fp32 +
                               std::ldexp(std::fabs(ref) + fp32, -11) +
                               std::ldexp(1.0, -25);
          const double part =
              std::fabs(__half2float(__ushort_as_half(have)) - ref) / bound;
          double& worst = worst_of_bound[c.m > 8];
          worst = std::max(worst, part);
          wrong = !(part <= 1.0);
        } else {
          // +0 and -0 are the same result.
          wrong = have != want && ((have | want) & 0x7fff) != 0;
        }
        if (wrong && bad == 0) {
          std::fprintf(stderr, "  row %d col %d: got %g, want %g\n", row,
                       col0 + col, __half2float(__ushort_as_half(have)),
                       __half2float(__ushort_as_half(want)));
        }
        bad += wrong;
      }
    }
    col0 += width;
  }
  for (Device* d : d_out) delete d;
  if (bad != 0) {
    std::fprintf(stderr,
                 "FAIL m=%d k=%d n=%d outs=%zu alpha=%g offsets=%d,%d%s: "
                 "%d values\n",
                 c.m, c.k, n, c.outs.size(), c.alpha, c.a_offset, c.out_offset,
                 c.rounding ? " rounding" : "", bad);
  }
  return bad != 0;
}

// onecat_int8_qpn8_quant_pack_fp16 lays the codes out as code_index says.
int packer_case(OnecatStream stream) {
  constexpr int kN = 96, kK = 384;
  std::mt19937 rng(5);
  std::uniform_int_distribution<int> code(-127, 127);
  std::vector<uint16_t> src(static_cast<size_t>(kN) * kK);
  std::vector<int> expected(src.size());
  // Each row is its codes times 1/8 with 127 present, so the packer's scale is
  // 1/8 and its codes are the ones drawn here.
  for (int row = 0; row < kN; ++row) {
    for (int i = 0; i < kK; ++i) {
      int q = (i % 128 == row % 128) ? 127 : code(rng);
      expected[static_cast<size_t>(row) * kK + i] = q;
      src[static_cast<size_t>(row) * kK + i] = bits(q / 8.0f);
    }
  }
  Device d_src(src.size() * 2), d_codes(src.size());
  Device d_scales(kN * kK / 128 * 2);
  d_src.upload(src.data(), src.size() * 2);
  const void* srcs[] = {d_src.p};
  const int32_t rows[] = {kN};
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(srcs, rows, 1, d_codes.p,
                                            d_scales.p, kK, stream));
  CHECK_OK(onecat_stream_sync(stream));
  const std::vector<int8_t> codes = d_codes.download<int8_t>(src.size());
  const std::vector<uint16_t> scales =
      d_scales.download<uint16_t>(kN * kK / 128);
  int bad = 0;
  for (int col = 0; col < kN; ++col) {
    for (int i = 0; i < kK; ++i) {
      bad += codes[code_index(col, i, kK)] !=
             expected[static_cast<size_t>(col) * kK + i];
    }
  }
  for (uint16_t s : scales) bad += s != bits(0.125f);
  if (bad != 0) std::fprintf(stderr, "FAIL packer layout: %d values\n", bad);
  return bad != 0;
}

}  // namespace

int main() {
  OnecatSession session = nullptr;
  CHECK_OK(onecat_session_create(0, &session));
  CHECK_CUDA(cudaSetDevice(0));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(session, 0, &stream));

  std::vector<Case> cases;
  // Row counts on both sides of every bound, one and several outputs.
  for (int m : {1, 2, 3, 5, 7, 8, 9, 14, 16, 17, 21, 24, 25, 32, 33, 40, 41, 48,
                49, 56, 57, 64, 65}) {
    cases.push_back({m, 2048, {2048, 512, 512}, 1.0f, 0});
    cases.push_back({m, 1024, {4096}, 0.5f, 0});
  }
  // K: from one block to the longest, around the warp rule's K 2048 and the
  // rows' way (two tiles a CTA up to K 1024 or 12288).
  for (int k : {128, 256, 384, 1920, 2048, 4096, 6144, 12416}) {
    for (int m : {1, 8, 17, 48}) {
      cases.push_back({m, k, {1024}, 1.0f, 0});
      cases.push_back({m, k, {4608}, 1.0f, 0});
    }
  }
  // K below and at the rows' 1024; one row at its widest N. Wider single rows
  // go to the backend's one-row kernel, which accumulates in FP16 and is not
  // exact.
  for (int k : {896, 1024}) cases.push_back({24, k, {2304}, 1.0f, 0});
  cases.push_back({1, 2048, {5760}, 1.0f, 0});
  cases.push_back({4, 20480, {4096}, 1.0f, 0});
  cases.push_back({21, 20480, {4096}, 1.0f, 0});
  // N: one tile, below and at the rows' 1024 columns, one, two and three tiles
  // a CTA of the rows, and grids beyond two, five and eight CTAs per SM.
  for (int n : {32, 992, 1024, 1056, 2304, 2336, 4640, 6912, 12288}) {
    for (int m : {2, 17, 33, 64}) {
      cases.push_back({m, 2048, {n}, 1.0f, 0});
    }
  }
  cases.push_back({21, 1024, {2304}, 1.0f, 0});
  cases.push_back({48, 12416, {2304}, 1.0f, 0});
  cases.push_back({64, 2048, {4640}, 1.0f, 0});
  // Five outputs; outputs that split a 32-column tile.
  for (int m : {3, 24}) {
    cases.push_back({m, 2048, {1024, 256, 64, 32, 672}, 1.0f, 0});
    cases.push_back({m, 2048, {1008, 1040}, 1.0f, 0});
  }
  // The row kernel's other CTA shapes: one tile a CTA with 25 to 32 and 49 to
  // 56 rows; three tiles with 25 to 32 and 41 to 56; two tiles past K 12288.
  for (int m : {32, 56}) cases.push_back({m, 2048, {2048}, 1.0f, 0});
  for (int m : {32, 48, 56}) cases.push_back({m, 2048, {6912}, 1.0f, 0});
  for (int m : {40, 56, 64}) cases.push_back({m, 12416, {4608}, 1.0f, 0});
  // Activations off a 16-byte boundary; an output off an 8-byte one.
  for (int m : {1, 6, 24}) cases.push_back({m, 2048, {2048}, 1.0f, 8});
  for (int offset : {1, 2}) {
    for (int m : {6, 24, 48}) {
      cases.push_back({m, 2048, {1024, 1024}, 1.0f, 0, offset});
    }
  }
  // Sums that round, on both new kernels.
  for (int k : {256, 2048, 4096, 12416}) {
    for (int m : {1, 5, 8, 17, 40, 64}) {
      if (m >= 17 && k < 1024) continue;
      cases.push_back({m, k, {1024}, 0.7f, 0, 0, true});
    }
  }
  for (int m : {4, 24}) {
    cases.push_back({m, 20480, {1024}, 1.0f, 0, 0, true});
    cases.push_back({m, 2048, {4608, 2304}, 1.0f, 0, 0, true});
  }

  int failed = packer_case(stream);
  for (const Case& c : cases) failed += run_case(c, stream);

  onecat_stream_destroy(stream);
  onecat_session_destroy(session);
  std::printf(
      "rounding cases: largest error %.4f of the bound up to 8 rows, "
      "%.4f above\n",
      worst_of_bound[0], worst_of_bound[1]);
  std::printf("test_gemm_int8_qpn8_sm75: %zu of %zu cases passed\n",
              cases.size() + 1 - failed, cases.size() + 1);
  return failed == 0 ? 0 : 1;
}
