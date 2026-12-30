// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The fused b/a projection of onecat_gemm_int8_qpn8_sm70 and
// onecat_gemm_int4_qpn4_sm70 on the SM75 backend:
// [b | a] = alpha * a @ ba_weight^T in FP16. The quantized weights are zero;
// only b_out and a_out are read.
//
// Every output must equal, bit for bit, a host computation that adds in the
// kernel's order: 32 partial sums over every 32nd element of K with a fused
// multiply-add each, added pairwise at distance 16, 8, 4, 2 and 1, times alpha,
// rounded to FP16. A row must also have the same bits whatever the number of
// rows in the call.

#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
constexpr size_t kGuard = 64;           // halfs before and after an output
constexpr int kWeightColumns = 32;      // N of the quantized weights
constexpr int kLanes = 32;

struct Device {
  void* p = nullptr;
  explicit Device(size_t bytes) {
    CHECK_CUDA(cudaMalloc(&p, bytes));
    CHECK_CUDA(cudaMemset(p, 0, bytes));
  }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  half* halfs() const { return static_cast<half*>(p); }
};

struct Case {
  int m, ba_n, k;
  bool split;         // a_out set: columns [0, ba_n/2) to b_out, rest to a_out
  float alpha;
  int a_offset;       // halfs added to the activation pointer
  int weight_offset;  // halfs added to ba_weight
  int out_offset;     // halfs added to b_out and a_out
  bool int4;
  bool no_b_out;
};

struct Input {
  std::vector<half> a, w;  // [m, k] and [ba_n, k]
};

// b_out and a_out with their guards, as the call left them.
struct Output {
  std::vector<uint16_t> part[2];
};

int failures = 0;
int cases = 0;

Input gaussian(int m, int ba_n, int k) {
  std::mt19937 rng(m * 1009 + ba_n * 31 + k);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  Input in;
  in.a.resize(static_cast<size_t>(m) * k);
  in.w.resize(static_cast<size_t>(ba_n) * k);
  for (auto& x : in.a) x = __float2half_rn(gauss(rng));
  for (auto& x : in.w) x = __float2half_rn(0.05f * gauss(rng));
  return in;
}

size_t width_of(const Case& c) { return c.split ? c.ba_n / 2 : c.ba_n; }

Output launch(OnecatStream stream, const Case& c, const Input& in) {
  Device da((in.a.size() + 8) * 2), dw((in.w.size() + 8) * 2);
  CHECK_CUDA(cudaMemcpy(da.halfs() + c.a_offset, in.a.data(), in.a.size() * 2,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dw.halfs() + c.weight_offset, in.w.data(),
                        in.w.size() * 2, cudaMemcpyHostToDevice));
  Device codes(static_cast<size_t>(kWeightColumns) * c.k);
  Device scales(static_cast<size_t>(kWeightColumns) * (c.k / 64) * 2);
  Device product(static_cast<size_t>(c.m) * kWeightColumns * 2);

  const size_t count = static_cast<size_t>(c.m) * width_of(c) + 2 * kGuard;
  const std::vector<uint16_t> fill(count, kSentinel);
  Device db((count + 8) * 2), da_out((count + 8) * 2);
  for (Device* d : {&db, &da_out})
    CHECK_CUDA(cudaMemcpy(d->halfs() + c.out_offset, fill.data(), count * 2,
                          cudaMemcpyHostToDevice));

  void* outputs[1] = {product.p};
  const int32_t n_list[1] = {kWeightColumns};
  OnecatGemmInt8Qpn8Desc desc{};
  desc.a = da.halfs() + c.a_offset;
  desc.codes = codes.p;
  desc.scales_f16 = scales.p;
  desc.outputs = outputs;
  desc.n_list = n_list;
  desc.num_outs = 1;
  desc.ba_weight = dw.halfs() + c.weight_offset;
  desc.b_out = c.no_b_out ? nullptr : db.halfs() + c.out_offset + kGuard;
  desc.a_out = c.split ? da_out.halfs() + c.out_offset + kGuard : nullptr;
  desc.ba_n = c.ba_n;
  desc.m = c.m;
  desc.k = c.k;
  desc.alpha = c.alpha;
  CHECK_OK(c.int4 ? onecat_gemm_int4_qpn4_sm70(&desc, stream)
                  : onecat_gemm_int8_qpn8_sm70(&desc, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  Output out;
  Device* buffers[2] = {&db, &da_out};
  for (int part = 0; part < 2; ++part) {
    out.part[part].resize(count);
    CHECK_CUDA(cudaMemcpy(out.part[part].data(),
                          buffers[part]->halfs() + c.out_offset, count * 2,
                          cudaMemcpyDeviceToHost));
  }
  return out;
}

// One output value, added in the kernel's order.
uint16_t expected(const half* a_row, const half* w_row, int k, float alpha) {
  float lane[kLanes];
  for (int l = 0; l < kLanes; ++l) {
    float acc = 0.0f;
    for (int i = l; i < k; i += kLanes)
      acc = std::fma(__half2float(a_row[i]), __half2float(w_row[i]), acc);
    lane[l] = acc;
  }
  for (int distance = kLanes / 2; distance > 0; distance >>= 1)
    for (int l = 0; l < distance; ++l) lane[l] += lane[l + distance];
  return __half_as_ushort(__float2half_rn(lane[0] * alpha));
}

void report(const Case& c, const char* what, size_t bad) {
  ++failures;
  std::printf(
      "FAIL %s m=%d ba_n=%d k=%d split=%d alpha=%g a+%d w+%d out+%d%s%s: %zu "
      "wrong\n",
      what, c.m, c.ba_n, c.k, int(c.split), c.alpha, c.a_offset,
      c.weight_offset, c.out_offset, c.int4 ? " int4" : "",
      c.no_b_out ? " no b_out" : "", bad);
}

void against_host(OnecatStream stream, const Case& c) {
  ++cases;
  const Input in = gaussian(c.m, c.ba_n, c.k);
  const Output got = launch(stream, c, in);
  const size_t width = width_of(c);
  const size_t out_count = static_cast<size_t>(c.m) * width;
  size_t bad = 0;
  for (int part = 0; part < 2; ++part) {
    // An output that is not asked for stays untouched.
    const bool written = part == 0 ? !c.no_b_out : c.split;
    for (size_t i = 0; i < got.part[part].size(); ++i) {
      uint16_t want = kSentinel;
      if (written && i >= kGuard && i < kGuard + out_count) {
        const size_t row = (i - kGuard) / width;
        const size_t col = (i - kGuard) % width + part * width;
        want = expected(&in.a[row * c.k], &in.w[col * c.k], c.k, c.alpha);
      }
      bad += got.part[part][i] != want;
    }
  }
  if (bad != 0) report(c, "host", bad);
}

// The first rows of one input, called with several row counts: each row keeps
// the bits it has among 32 rows.
void same_row_at_any_count(OnecatStream stream, Case c) {
  const Input all = gaussian(32, c.ba_n, c.k);
  c.m = 32;
  const Output among_all = launch(stream, c, all);
  const size_t width = width_of(c);
  for (const int m : {1, 2, 8, 9, 17}) {
    ++cases;
    c.m = m;
    Input first = all;
    first.a.resize(static_cast<size_t>(m) * c.k);
    const Output got = launch(stream, c, first);
    size_t bad = 0;
    for (int part = 0; part < (c.split ? 2 : 1); ++part)
      for (size_t i = kGuard; i < kGuard + m * width; ++i)
        bad += got.part[part][i] != among_all.part[part][i];
    if (bad != 0) report(c, "row count", bad);
  }
}

// An odd ba_n cannot be split into b_out and a_out of one width.
void odd_split_is_refused(OnecatStream stream) {
  ++cases;
  Device a(128 * 2), w(3 * 128 * 2), codes(kWeightColumns * 128),
      scales(kWeightColumns * 2 * 2), product(kWeightColumns * 2), b(64),
      out(64);
  void* outputs[1] = {product.p};
  const int32_t n_list[1] = {kWeightColumns};
  OnecatGemmInt8Qpn8Desc desc{};
  desc.a = a.p;
  desc.codes = codes.p;
  desc.scales_f16 = scales.p;
  desc.outputs = outputs;
  desc.n_list = n_list;
  desc.num_outs = 1;
  desc.ba_weight = w.p;
  desc.b_out = b.p;
  desc.a_out = out.p;
  desc.ba_n = 3;
  desc.m = 1;
  desc.k = 128;
  desc.alpha = 1.0f;
  if (onecat_gemm_int8_qpn8_sm70(&desc, stream) != ONECAT_ERR_INVALID_ARG) {
    ++failures;
    std::printf("FAIL odd ba_n with a_out was accepted\n");
  }
}

}  // namespace

int main() {
  OnecatSession session = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &session));
  CHECK_OK(onecat_stream_create(session, 0, &stream));

  // {m, ba_n, k, split, alpha, a+, w+, out+, int4, no b_out}
  for (const int m : {1, 2, 5, 8, 9, 16, 17, 32, 65}) {
    for (const int ba_n : {16, 32, 64}) {
      against_host(stream, {m, ba_n, 2048, true, 1.0f, 0, 0, 0, false, false});
    }
  }
  // Widths that do not fill the last block of four columns.
  for (const int ba_n : {2, 18, 34, 66, 80}) {
    against_host(stream, {7, ba_n, 2048, true, 1.0f, 0, 0, 0, false, false});
    against_host(stream, {19, ba_n, 2048, false, 0.5f, 0, 0, 0, false, false});
  }
  // 256 columns per output and more.
  for (const int m : {4, 5, 8, 9, 16, 17}) {
    for (const int ba_n : {255, 256, 512, 1025}) {
      against_host(stream, {m, ba_n, 2048, false, 1.0f, 0, 0, 0, false, false});
    }
    against_host(stream, {m, 1024, 2048, true, 1.0f, 0, 0, 0, false, false});
  }
  for (const int k : {128, 1536, 2560}) {
    for (const int m : {3, 32}) {
      against_host(stream, {m, 32, k, true, 1.0f, 0, 0, 0, false, false});
      against_host(stream, {m, 7, k, false, 1.0f, 0, 0, 0, false, false});
    }
  }
  // Pointers that are only aligned to the element.
  for (const int m : {1, 8, 17}) {
    against_host(stream, {m, 32, 2048, true, 1.0f, 2, 0, 0, false, false});
    against_host(stream, {m, 32, 2048, true, 1.0f, 0, 3, 0, false, false});
    against_host(stream, {m, 32, 2048, true, 1.0f, 0, 0, 1, false, false});
    against_host(stream, {m, 512, 2048, false, 0.5f, 2, 1, 3, false, false});
  }
  against_host(stream, {9, 32, 2048, true, 0.5f, 0, 0, 0, false, false});
  against_host(stream, {9, 32, 2048, true, 1.0f, 0, 0, 0, false, true});
  // The INT4 entry point shares the projection.
  for (const int m : {1, 9, 17}) {
    against_host(stream, {m, 32, 2048, true, 1.0f, 0, 0, 0, true, false});
    against_host(stream, {m, 512, 2048, false, 0.5f, 0, 0, 0, true, false});
  }
  for (const int ba_n : {16, 64, 512, 1024}) {
    same_row_at_any_count(stream,
                          {0, ba_n, 2048, true, 1.0f, 0, 0, 0, false, false});
  }
  same_row_at_any_count(stream,
                        {0, 32, 2048, true, 1.0f, 0, 0, 0, true, false});
  odd_split_is_refused(stream);

  std::printf("%d of %d cases pass\n", cases - failures, cases);
  onecat_stream_destroy(stream);
  onecat_session_destroy(session);
  return failures == 0 ? 0 : 1;
}
