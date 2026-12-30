// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — the direct (M <= 16, or no workspace) path of
// onecat_gemm_fp8 for row-major FP8 E4M3 weights with FP32 block scales,
// against a double precision host reference (SM70/SM75 real silicon).
//
//  1. The selection rule of the tensor-core route (fp8_dense_tc.h) as a pure
//     function: what it serves, and that neither the route nor the warps that
//     fix the summation order depend on M.
//  2. Accuracy: shapes of the FP8 projections of the models (128 x 128 and
//     32 x 32 blocks, per-row and per-tensor scales) at decode / verify rows.
//     A call must stay within the rounding of its FP16 output, the bound of
//     test_fp16_gemm_accuracy: half an FP16 ulp of every result plus a floor
//     relative to the RMS of the result, twice that as the margin for the FP32
//     accumulation over K products.
//  3. Edges: N and K off the 8 / 16 / 128 raster, scale blocks that end inside
//     a tile, a single K block or chunk, a half-filled last K block, operands
//     and K the tensor cores do not read
//     (the call keeps the CUDA-core GEMV), a bias, and that a call writes its
//     M x N outputs and nothing behind them. Every call states the route it
//     expects, and the rule must give that route for the call as it is passed.
//  4. Row invariance: a row gives the same bytes at every M >= 2 and at every
//     position of the call (verify rows against decode rows, prefix cache).
//  5. The route is taken: a large call the rule serves must not give the bytes
//     of the CUDA-core GEMV (the two sum the K products in different orders).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "kernels/gemm/fp8_dense_tc.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using onecat::sm70::fp8_detail::fp8_tc_decode_served;
using onecat::sm70::fp8_detail::fp8_tc_kb_shift;
using onecat::sm70::fp8_detail::fp8_tc_sizes_served;
using onecat::sm70::fp8_detail::Fp8TcShape;
using onecat::sm70::fp8_detail::kFp8TcMaxTokens;
using onecat::sm70::fp8_detail::select_fp8_tc_shape;

int g_failures = 0;

#define MUST_OK(expr)                                                      \
  do {                                                                     \
    const OnecatStatus _st = (expr);                                       \
    if (_st != ONECAT_OK) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n",     \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),       \
                   onecat_last_error());                                   \
      std::exit(2);                                                        \
    }                                                                      \
  } while (0)

// ---- 1. The selection rule ------------------------------------------------

// Served (M, K, block_k): M >= 2, K in whole 16-K chunks, a scale grid of
// power-of-two K blocks from 32 on or of one column.
static_assert(fp8_tc_sizes_served(2, 2048, 128));
static_assert(fp8_tc_sizes_served(8, 4304, 128));
static_assert(fp8_tc_sizes_served(8, 16, 128));
static_assert(fp8_tc_sizes_served(8, 48, 32));
static_assert(fp8_tc_sizes_served(16, 2048, 32));
static_assert(fp8_tc_sizes_served(8, 96, 96));
static_assert(fp8_tc_sizes_served(8, 32, 32));
static_assert(fp8_tc_sizes_served(40, 4096, 4096));
static_assert(fp8_tc_sizes_served(5, 160, 64));
// A scale column wider than K (the block size a caller passes by default).
static_assert(fp8_tc_sizes_served(5, 96, 128));
// Not served: one token, K off the 16 raster, K blocks the kernel cannot index.
static_assert(!fp8_tc_sizes_served(1, 2048, 128));
static_assert(!fp8_tc_sizes_served(8, 2040, 128));
static_assert(!fp8_tc_sizes_served(8, 24, 128));
static_assert(!fp8_tc_sizes_served(8, 2048, 16));
static_assert(!fp8_tc_sizes_served(8, 2048, 48));
static_assert(!fp8_tc_sizes_served(8, 2048, 96));
// The rows a launch can address, to the last one.
static_assert(fp8_tc_sizes_served(kFp8TcMaxTokens, 64, 64));
static_assert(!fp8_tc_sizes_served(kFp8TcMaxTokens + 1, 64, 64));
static_assert(fp8_tc_kb_shift(2048, 32) == 0);
static_assert(fp8_tc_kb_shift(2048, 128) == 2);
static_assert(fp8_tc_kb_shift(2048, 1024) == 5);
static_assert(fp8_tc_kb_shift(2048, 2048) == 30);
static_assert(fp8_tc_kb_shift(2048, 100) == -1);

constexpr bool same_shape(Fp8TcShape a, int warps, int row_tiles,
                          int token_groups) {
  return a.warps == warps && a.row_tiles == row_tiles &&
         a.token_groups == token_groups;
}
// 80 SMs: a grid below two 8-row tiles per SM (N < 1273) splits K over 8
// warps; two token groups from M = 9; two row tiles when the halved grid still
// holds two CTAs per SM (N >= 2545).
static_assert(same_shape(select_fp8_tc_shape(2, 1272, 80), 8, 1, 1));
static_assert(same_shape(select_fp8_tc_shape(2, 1273, 80), 4, 1, 1));
static_assert(same_shape(select_fp8_tc_shape(8, 10240, 80), 4, 1, 1));
static_assert(same_shape(select_fp8_tc_shape(9, 1024, 80), 8, 1, 2));
static_assert(same_shape(select_fp8_tc_shape(9, 2544, 80), 4, 1, 2));
static_assert(same_shape(select_fp8_tc_shape(9, 2545, 80), 4, 2, 2));
static_assert(same_shape(select_fp8_tc_shape(16, 10240, 80), 4, 2, 2));
// 72 SMs move the bounds with the device.
static_assert(same_shape(select_fp8_tc_shape(2, 1144, 72), 8, 1, 1));
static_assert(same_shape(select_fp8_tc_shape(2, 1145, 72), 4, 1, 1));
static_assert(same_shape(select_fp8_tc_shape(9, 2288, 72), 4, 1, 2));
static_assert(same_shape(select_fp8_tc_shape(9, 2289, 72), 4, 2, 2));

// The launches have no kernel of 8 warps and two row tiles: no N gives that
// shape (N up to well beyond both bounds of the device).
constexpr bool eight_warps_never_hold_two_row_tiles(int sm_count) {
  for (int n = 1; n <= 64 * sm_count; ++n) {
    for (int m = 8; m <= 9; ++m) {
      const Fp8TcShape shape = select_fp8_tc_shape(m, n, sm_count);
      if (shape.warps == 8 && shape.row_tiles == 2) return false;
    }
  }
  return true;
}
static_assert(eight_warps_never_hold_two_row_tiles(72));
static_assert(eight_warps_never_hold_two_row_tiles(80));

// Neither the route nor the warps depend on M: rows of calls with different M
// take the same kernel arithmetic.
void check_rule_m_independent() {
  const int ns[] = {1, 8, 100, 640, 1272, 1273, 2544, 2545, 10240, 151936};
  const int ks[] = {16, 24, 32, 48, 96, 128, 2040, 2048, 4304, 6144};
  const int blocks[] = {16, 32, 48, 128, 1 << 20};
  const int sms[] = {72, 80};
  int checked = 0;
  for (const int k : ks) {
    for (const int block_k : blocks) {
      const bool served = fp8_tc_sizes_served(2, k, block_k);
      for (int m = 3; m <= 64; ++m) {
        if (fp8_tc_sizes_served(m, k, block_k) != served) {
          std::printf("[FAIL] route depends on M: K=%d block_k=%d M=%d\n", k,
                      block_k, m);
          ++g_failures;
        }
        ++checked;
      }
    }
  }
  for (const int n : ns) {
    for (const int sm_count : sms) {
      const int warps = select_fp8_tc_shape(2, n, sm_count).warps;
      for (int m = 3; m <= 64; ++m) {
        if (select_fp8_tc_shape(m, n, sm_count).warps != warps) {
          std::printf("[FAIL] warps depend on M: N=%d SMs=%d M=%d\n", n,
                      sm_count, m);
          ++g_failures;
        }
        ++checked;
      }
    }
  }
  std::printf("selection rule: route and warps independent of M (%d checks)\n",
              checked);
}

// ---- Device helpers ---------------------------------------------------------

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  void* ptr = nullptr;
  DevBuf(OnecatSession sess, size_t bytes) : sess_(sess) {
    MUST_OK(onecat_vram_alloc(sess, bytes, &ptr));
  }
  ~DevBuf() { onecat_vram_free(sess_, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

 private:
  OnecatSession sess_;
};

template <typename T>
void upload(const Ctx& c, void* dst, const std::vector<T>& src) {
  MUST_OK(onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T),
                                  c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

template <typename T>
std::vector<T> download(const Ctx& c, const void* src, size_t count) {
  std::vector<T> out(count);
  MUST_OK(onecat_memcpy_d2h_async(out.data(), src, count * sizeof(T),
                                  c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  return out;
}

void* at_offset(void* base, size_t bytes) {
  return static_cast<uint8_t*>(base) + bytes;
}

// ---- Host model of the weights ---------------------------------------------

// E4M3FN: sign, 4 exponent bits (bias 7), 3 mantissa bits; no infinities.
double e4m3_value(uint8_t code) {
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  const double magnitude =
      exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                    : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
  return (code & 0x80) != 0 ? -magnitude : magnitude;
}

struct Shape {
  const char* name;
  int n, k;
  int block_n, block_k;  // weight rows / K one FP32 scale covers
  bool bias;
  // The route of a call of two rows or more with 16-byte aligned operands.
  bool tensor_cores;
  OnecatQuantLayout layout = ONECAT_LAYOUT_FP8_BLOCK32;
};

// The route a call of the shape must take as it is passed.
bool expects_tensor_cores(const Shape& s, int m, size_t codes_offset,
                          size_t input_offset) {
  return s.tensor_cores && m >= 2 && codes_offset % 16 == 0 &&
         input_offset % 16 == 0;
}

struct Weights {
  std::vector<uint8_t> codes;  // [N, K]
  std::vector<float> scales;   // [ceil(N / block_n), ceil(K / block_k)]
  std::vector<__half> bias;    // [N] or empty
  int scale_cols = 0;
};

Weights make_weights(const Shape& s, std::mt19937_64& rng) {
  Weights w;
  w.codes.resize(static_cast<size_t>(s.n) * s.k);
  for (auto& code : w.codes) {
    // Every finite code; 0x7F / 0xFF are the NaNs of E4M3FN.
    do {
      code = static_cast<uint8_t>(rng());
    } while ((code & 0x7F) == 0x7F);
  }
  w.scale_cols = (s.k + s.block_k - 1) / s.block_k;
  const int scale_rows = (s.n + s.block_n - 1) / s.block_n;
  // Scales of blocks differ by up to 64x; the products of a row have an RMS
  // near one.
  std::uniform_real_distribution<float> mantissa(0.5f, 1.0f);
  std::uniform_int_distribution<int> exponent(-3, 3);
  const float level = 1.0f / (150.0f * std::sqrt(static_cast<float>(s.k)));
  w.scales.resize(static_cast<size_t>(scale_rows) * w.scale_cols);
  for (auto& scale : w.scales) {
    scale = std::ldexp(mantissa(rng) * level, exponent(rng));
  }
  if (s.bias) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    w.bias.resize(s.n);
    for (auto& b : w.bias) b = __float2half_rn(dist(rng));
  }
  return w;
}

struct DeviceWeights {
  DevBuf codes, scales, bias;
  DeviceWeights(const Ctx& c, const Weights& w, size_t codes_offset)
      : codes(c.sess, w.codes.size() + codes_offset),
        scales(c.sess, w.scales.size() * sizeof(float)),
        bias(c.sess, std::max<size_t>(w.bias.size(), 1) * sizeof(__half)) {
    upload(c, at_offset(codes.ptr, codes_offset), w.codes);
    upload(c, scales.ptr, w.scales);
    if (!w.bias.empty()) upload(c, bias.ptr, w.bias);
  }
};

// Elements behind the M x N outputs a call must leave alone.
constexpr size_t kGuardElems = 64;
constexpr uint16_t kGuardBits = 0x3A5C;
constexpr uint16_t kUnwrittenBits = 0x7FFF;  // an FP16 NaN

// One call of onecat_gemm_fp8 without a workspace (the direct path at every
// M); returns the M x N outputs and counts a failure when the call writes
// behind them, or when the rule gives the call another route than its shape
// states. `codes_offset` / `input_offset`: bytes the operand starts behind a
// 16-byte boundary.
std::vector<__half> run_call(const Ctx& c, const Shape& s, const Weights& w,
                             const DeviceWeights& dw, size_t codes_offset,
                             const std::vector<__half>& x, int m,
                             size_t input_offset) {
  const size_t outputs = static_cast<size_t>(m) * s.n;
  DevBuf d_x(c.sess, x.size() * sizeof(__half) + input_offset);
  DevBuf d_out(c.sess, (outputs + kGuardElems) * sizeof(__half));
  upload(c, at_offset(d_x.ptr, input_offset), x);
  std::vector<uint16_t> init(outputs + kGuardElems, kUnwrittenBits);
  std::fill(init.begin() + static_cast<std::ptrdiff_t>(outputs), init.end(),
            kGuardBits);
  upload(c, d_out.ptr, init);

  OnecatGemmFp8Desc desc{};
  desc.input = at_offset(d_x.ptr, input_offset);
  desc.weight_codes = at_offset(dw.codes.ptr, codes_offset);
  desc.weight_scales = dw.scales.ptr;
  desc.bias = w.bias.empty() ? nullptr : dw.bias.ptr;
  desc.output = d_out.ptr;
  desc.m = m;
  desc.n = s.n;
  desc.k = s.k;
  desc.block_n = s.block_n;
  desc.block_k = s.block_k;
  desc.layout = s.layout;
  const bool expected = expects_tensor_cores(s, m, codes_offset, input_offset);
  if (fp8_tc_decode_served(&desc, s.block_k) != expected) {
    std::printf("[FAIL] %s M=%d: the rule gives %s, the shape states %s\n",
                s.name, m, expected ? "the GEMV" : "the tensor cores",
                expected ? "the tensor cores" : "the GEMV");
    ++g_failures;
  }
  MUST_OK(onecat_gemm_fp8(c.sess, &desc, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));

  const std::vector<uint16_t> raw =
      download<uint16_t>(c, d_out.ptr, outputs + kGuardElems);
  for (size_t i = outputs; i < raw.size(); ++i) {
    if (raw[i] != kGuardBits) {
      std::printf("[FAIL] %s M=%d: wrote behind the output (element +%zu)\n",
                  s.name, m, i - outputs);
      ++g_failures;
      break;
    }
  }
  std::vector<__half> out(outputs);
  std::memcpy(out.data(), raw.data(), outputs * sizeof(__half));
  return out;
}

std::vector<__half> random_rows(int rows, int k, std::mt19937_64& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<__half> x(static_cast<size_t>(rows) * k);
  for (auto& v : x) v = __float2half_rn(dist(rng));
  return x;
}

// ---- 2. / 3. Accuracy -------------------------------------------------------

// The reference of a call costs M * N * K double products; large calls are
// checked on every `stride`-th column, for an even stride on every
// (stride + 1)-th as well (an odd step meets every row of the 8- and 16-row
// tiles of the kernels), and on the first and last 16 columns (the tiles the
// kernels clamp).
constexpr double kReferenceProducts = 4e7;
constexpr int kEdgeColumns = 16;
// FP32 accumulation over K products on top of the half-ulp rounding of the
// output.
constexpr double kAccumulationMargin = 2.0;

int g_accuracy_calls = 0;
int g_accuracy_calls_tensor_cores = 0;

void check_accuracy(const Ctx& c, const Shape& s, int m, size_t codes_offset,
                    size_t input_offset, std::mt19937_64& rng) {
  const bool tensor_cores =
      expects_tensor_cores(s, m, codes_offset, input_offset);
  ++g_accuracy_calls;
  if (tensor_cores) ++g_accuracy_calls_tensor_cores;
  const Weights w = make_weights(s, rng);
  const DeviceWeights dw(c, w, codes_offset);
  const std::vector<__half> x = random_rows(m, s.k, rng);
  const std::vector<__half> got =
      run_call(c, s, w, dw, codes_offset, x, m, input_offset);

  double lut[256];
  for (int code = 0; code < 256; ++code) {
    lut[code] = e4m3_value(static_cast<uint8_t>(code));
  }
  std::vector<double> xd(x.size());
  for (size_t i = 0; i < x.size(); ++i) xd[i] = __half2float(x[i]);
  const int stride = std::max(
      1, static_cast<int>(static_cast<double>(m) * s.n * s.k /
                          kReferenceProducts));
  const int odd_stride = stride | 1;
  std::vector<int> columns;
  for (int col = 0; col < s.n; ++col) {
    if (col % stride == 0 || col % odd_stride == 0 || col < kEdgeColumns ||
        col >= s.n - kEdgeColumns) {
      columns.push_back(col);
    }
  }
  std::vector<double> scaled(s.k);
  std::vector<double> ref(columns.size() * m);
  double sum_squares = 0.0;
  for (size_t ci = 0; ci < columns.size(); ++ci) {
    const int col = columns[ci];
    const float* scale_row =
        w.scales.data() + static_cast<size_t>(col / s.block_n) * w.scale_cols;
    for (int p = 0; p < s.k; ++p) {
      scaled[p] = static_cast<double>(scale_row[p / s.block_k]) *
                  lut[w.codes[static_cast<size_t>(col) * s.k + p]];
    }
    for (int row = 0; row < m; ++row) {
      double acc = 0.0;
      const double* xr = xd.data() + static_cast<size_t>(row) * s.k;
      for (int p = 0; p < s.k; ++p) acc += scaled[p] * xr[p];
      if (!w.bias.empty()) acc += __half2float(w.bias[col]);
      ref[ci * m + row] = acc;
      sum_squares += acc * acc;
    }
  }
  const double rms = std::sqrt(sum_squares / static_cast<double>(ref.size()));

  double worst = 0.0;
  for (size_t ci = 0; ci < columns.size(); ++ci) {
    for (int row = 0; row < m; ++row) {
      const double value =
          __half2float(got[static_cast<size_t>(row) * s.n + columns[ci]]);
      const double reference = ref[ci * m + row];
      const double bound = 4.9e-4 * std::fabs(reference) + 1e-5 * rms;
      const double error = std::fabs(value - reference);
      // A NaN (an element the call never wrote) counts as an unbounded error.
      worst = std::isnan(error) ? HUGE_VAL : std::max(worst, error / bound);
    }
  }
  const bool ok = worst <= kAccumulationMargin;
  std::printf("%-26s M=%-3d N=%-6d K=%-5d blocks %dx%d%s%s%s %s  worst error "
              "%5.2f of the rounding bound%s\n",
              s.name, m, s.n, s.k, s.block_n, s.block_k, s.bias ? " bias" : "",
              codes_offset != 0 ? " codes+" : "",
              input_offset != 0 ? " input+" : "",
              tensor_cores ? "tensor cores" : "GEMV", worst,
              ok ? "" : "  FAIL");
  if (!ok) ++g_failures;
}

// FP8 projections with FP32 block scales as the packs of the models hold them
// (128 x 128 blocks; 32 x 32 blocks; one scale per output row; one scale per
// tensor), at the sizes of their dense layers, and shapes off every raster of
// the kernels.
const Shape kShapes[] = {
    {"attn 2048, 128x128", 2048, 2048, 128, 128, false, true},
    {"attn 2560, 128x128", 2560, 2560, 128, 128, false, true},
    {"mlp up 10240x2560", 10240, 2560, 128, 128, false, true},
    {"mlp down 2560x10240", 2560, 10240, 128, 128, false, true},
    {"projector 2560x1152", 2560, 1152, 128, 128, true, true},
    {"shared down 2048x512", 2048, 512, 128, 128, false, true},
    {"engram wkv 32x32", 1024, 6144, 32, 32, false, true},
    {"attn 5120, per row", 5120, 5120, 1, 5120, false, true},
    {"mlp down, per row", 4096, 14336, 1, 14336, false, true},
    {"attn 4096, per tensor", 4096, 4096, 4096, 4096, false, true},
    {"vit mlp 4304x1152", 4304, 1152, 128, 128, true, true},
    {"narrow 320x4096", 320, 4096, 128, 128, false, true},
    {"head slice 32768x2048", 32768, 2048, 128, 128, false, true},
    // Edges.
    {"N 1001 (ragged tile)", 1001, 1536, 128, 128, false, true},
    {"N 1001, block_n 100", 1001, 1536, 100, 128, true, true},
    {"N 2550 (two row tiles)", 2550, 1024, 128, 128, false, true},
    {"N 7, one K block", 7, 32, 128, 32, false, true},
    {"N 100, K 96", 100, 96, 32, 32, false, true},
    {"K 160 (odd block count)", 640, 160, 128, 32, false, true},
    {"K 224, block_k 64", 640, 224, 128, 64, false, true},
    {"K 96 below block_k", 512, 96, 128, 128, false, true},
    {"K 4128 (K tail)", 320, 4128, 128, 128, true, true},
    {"vit mlp down, K 4304", 1152, 4304, 128, 128, false, true},
    {"K 48 (half block), 32x32", 100, 48, 32, 32, false, true},
    {"K 16 (one chunk)", 64, 16, 128, 128, true, true},
    {"K 8192, block_k 2048", 256, 8192, 64, 2048, false, true},
    // K or scale blocks the tensor cores do not read: the CUDA-core GEMV.
    {"K 2040 (GEMV)", 2048, 2040, 128, 128, false, false},
    {"K 100 (GEMV)", 640, 100, 128, 128, true, false},
    {"block_k 16 (GEMV)", 640, 512, 128, 16, false, false},
    {"block_k 48 (GEMV)", 640, 480, 128, 48, false, false},
    // The other row-major layout of onecat_gemm_fp8 with FP32 block scales.
    {"mlp 4096x2048, ROW_MAJOR", 4096, 2048, 128, 128, true, true,
     ONECAT_LAYOUT_ROW_MAJOR},
};

// One row keeps the GEMV at every shape.
constexpr int kRows[] = {1, 2, 3, 5, 8, 9, 13, 16};
// Calls beyond the 16 rows of the decode path reach it when they pass no
// workspace.
constexpr int kRowsNoWorkspace[] = {17, 40};

// ---- 4. Row invariance ------------------------------------------------------

constexpr int kBaseRows = 16;
constexpr int kInvarianceRows[] = {2, 3, 4, 5, 8, 9, 13, 16, 17, 40};

void check_row_invariance(const Ctx& c, const Shape& s, std::mt19937_64& rng) {
  const Weights w = make_weights(s, rng);
  const DeviceWeights dw(c, w, 0);
  const std::vector<__half> base = random_rows(kBaseRows, s.k, rng);
  const std::vector<__half> expected =
      run_call(c, s, w, dw, 0, base, kBaseRows, 0);
  int calls = 0;
  int rows_checked = 0;
  int rows_differ = 0;
  for (const int m : kInvarianceRows) {
    // Two placements per M: the base rows from two offsets with two strides,
    // so every base row meets several positions and neighbours.
    for (const int variant : {0, 1}) {
      std::vector<int> pick(m);
      std::vector<__half> x(static_cast<size_t>(m) * s.k);
      for (int i = 0; i < m; ++i) {
        pick[i] = (variant == 0 ? 3 + 5 * i : 14 + 11 * i) % kBaseRows;
        std::memcpy(x.data() + static_cast<size_t>(i) * s.k,
                    base.data() + static_cast<size_t>(pick[i]) * s.k,
                    static_cast<size_t>(s.k) * sizeof(__half));
      }
      const std::vector<__half> got = run_call(c, s, w, dw, 0, x, m, 0);
      ++calls;
      for (int i = 0; i < m; ++i) {
        ++rows_checked;
        if (std::memcmp(got.data() + static_cast<size_t>(i) * s.n,
                        expected.data() + static_cast<size_t>(pick[i]) * s.n,
                        static_cast<size_t>(s.n) * sizeof(__half)) != 0) {
          ++rows_differ;
        }
      }
    }
  }
  const bool ok = rows_differ == 0;
  std::printf("%-26s N=%-6d K=%-5d row invariance over %d calls: %d of %d "
              "rows differ%s\n",
              s.name, s.n, s.k, calls, rows_differ, rows_checked,
              ok ? "" : "  FAIL");
  if (!ok) ++g_failures;
}

// ---- 5. The route is taken --------------------------------------------------

#if !defined(ONECAT_TARGET_SM75)  // the Turing library keeps the GEMV
// The tensor cores sum the K products of an output in another order than the
// CUDA-core GEMV, so among the outputs of a large call some round to another
// FP16 value. A call the rule serves is repeated with the codes 8 bytes behind
// a 16-byte boundary, which the tensor cores refuse and the vectorised GEMV
// reads as it would read the aligned codes: the same bytes from both calls
// mean the first one ran on the GEMV as well.
constexpr int kWitnessRows = 16;
// Outputs of a witness call: the two orders round about one output in a few
// thousand apart, so a call of this size holds several of them.
constexpr int kWitnessOutputs = 30000;

bool is_route_witness(const Shape& s) {
  return s.tensor_cores && s.n * kWitnessRows >= kWitnessOutputs;
}

void check_route_taken(const Ctx& c, const Shape& s, std::mt19937_64& rng) {
  constexpr size_t kGemvCodesOffset = 8;
  const Weights w = make_weights(s, rng);
  const std::vector<__half> x = random_rows(kWitnessRows, s.k, rng);
  std::vector<__half> tensor_cores;
  std::vector<__half> gemv;
  {
    const DeviceWeights dw(c, w, 0);
    tensor_cores = run_call(c, s, w, dw, 0, x, kWitnessRows, 0);
  }
  {
    const DeviceWeights dw(c, w, kGemvCodesOffset);
    gemv = run_call(c, s, w, dw, kGemvCodesOffset, x, kWitnessRows, 0);
  }
  size_t differ = 0;
  for (size_t i = 0; i < gemv.size(); ++i) {
    if (std::memcmp(&tensor_cores[i], &gemv[i], sizeof(__half)) != 0) ++differ;
  }
  const bool ok = differ != 0;
  std::printf("%-26s N=%-6d K=%-5d route: %zu of %zu outputs differ from the "
              "GEMV%s\n",
              s.name, s.n, s.k, differ, gemv.size(), ok ? "" : "  FAIL");
  if (!ok) ++g_failures;
}
#endif  // !ONECAT_TARGET_SM75

}  // namespace


static void check_qpn8_per_channel(const Ctx& c, std::mt19937_64& rng) {
  double lut[256];
  for (int code = 0; code < 256; ++code) lut[code] = e4m3_value(static_cast<uint8_t>(code));
  const struct {
    const char* name;
    int n, k;
  } qshapes[] = {
      {"glm54 o_proj 6144x4096", 6144, 4096},
      {"glm54 shared_down 6144x1536", 6144, 1536},
      {"glm54 idx wq_b 4096x1536", 4096, 1536},
  };
  const int rows[] = {1, 4, 6, 8, 12, 16, 24, 64};
  DevBuf d_ws(c.sess, 64 * 1024 * 1024);
  for (const auto& qs : qshapes) {
    Shape s{qs.name, qs.n, qs.k, 1, qs.k, false, true, ONECAT_LAYOUT_FP8_BLOCK32};
    Weights w = make_weights(s, rng);
    // Keep 7-bit mantissa scales so prefill FP16 dequant (4-bit e4m3 * 7-bit scale = 11-bit FP16)
    // is exact (same contract as test_fp8_block_prefill_accuracy.cu).
    for (float& sc : w.scales) {
      int exp = 0;
      float man = std::frexp(sc, &exp);
      sc = std::ldexp(std::round(man * 128.0f) / 128.0f, exp);
    }
    DevBuf d_raw(c.sess, w.codes.size());
    DevBuf d_qpn8(c.sess, w.codes.size());
    DevBuf d_scales(c.sess, w.scales.size() * sizeof(float));
    upload(c, d_raw.ptr, w.codes);
    upload(c, d_scales.ptr, w.scales);
    MUST_OK(onecat_moe_fp8_qpn8_prepack(d_raw.ptr, d_qpn8.ptr, 1, qs.n, qs.k, c.stream));
    for (int m : rows) {
      std::vector<__half> x = random_rows(m, qs.k, rng);
      DevBuf d_x(c.sess, x.size() * sizeof(__half));
      DevBuf d_out(c.sess, static_cast<size_t>(m) * qs.n * sizeof(__half));
      upload(c, d_x.ptr, x);
      OnecatGemmFp8Desc desc{};
      desc.input = d_x.ptr;
      desc.weight_codes = d_qpn8.ptr;
      desc.weight_scales = d_scales.ptr;
      desc.output = d_out.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = 64 * 1024 * 1024;
      desc.m = m;
      desc.n = qs.n;
      desc.k = qs.k;
      desc.block_n = 1;
      desc.block_k = qs.k;
      desc.layout = ONECAT_LAYOUT_FP8_QPN8;
      MUST_OK(onecat_gemm_fp8(c.sess, &desc, c.stream));
      MUST_OK(onecat_stream_sync(c.stream));
      std::vector<__half> got = download<__half>(c, d_out.ptr, static_cast<size_t>(m) * qs.n);
      std::vector<double> xd(x.size());
      for (size_t i = 0; i < x.size(); ++i) xd[i] = __half2float(x[i]);
      std::vector<int> cols;
      const int stride = std::max(1, qs.n / 64);
      for (int col = 0; col < qs.n; ++col) {
        if (col % stride == 0 || col < 8 || col >= qs.n - 8) cols.push_back(col);
      }
      std::vector<double> ref(cols.size() * m);
      double sum_sq = 0.0;
      for (size_t ci = 0; ci < cols.size(); ++ci) {
        const int col = cols[ci];
        const double sc = static_cast<double>(w.scales[col]);
        for (int row = 0; row < m; ++row) {
          double acc = 0.0;
          const double* xr = xd.data() + static_cast<size_t>(row) * qs.k;
          const uint8_t* wr = w.codes.data() + static_cast<size_t>(col) * qs.k;
          for (int p = 0; p < qs.k; ++p) acc += lut[wr[p]] * xr[p];
          acc *= sc;
          ref[ci * m + row] = acc;
          sum_sq += acc * acc;
        }
      }
      const double rms = std::sqrt(sum_sq / static_cast<double>(ref.size()));
      double worst = 0.0;
      for (size_t ci = 0; ci < cols.size(); ++ci) {
        for (int row = 0; row < m; ++row) {
          const double gv = __half2float(got[static_cast<size_t>(row) * qs.n + cols[ci]]);
          const double rv = ref[ci * m + row];
          const double bound = 4.9e-4 * std::fabs(rv) + 1e-5 * rms;
          const double err = std::fabs(gv - rv);
          worst = std::isnan(err) ? HUGE_VAL : std::max(worst, err / bound);
        }
      }
      ++g_accuracy_calls;
      ++g_accuracy_calls_tensor_cores;
      if (worst > kAccumulationMargin) {
        std::printf("[FAIL] qpn8 per-ch %s M=%d worst=%.2f > %.2f\n",
                    qs.name, m, worst, kAccumulationMargin);
        ++g_failures;
      }
    }
  }
}

int main() {
  check_rule_m_independent();

  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d, %d SMs)\n", info.name, info.sm_major,
              info.sm_minor, info.sm_count);
  Ctx c;
  MUST_OK(onecat_session_create(0, &c.sess));
  c.stream = onecat_session_compute_stream(c.sess);
  std::mt19937_64 rng(0xF8D5EED);

  for (const Shape& s : kShapes) {
    for (const int m : kRows) check_accuracy(c, s, m, 0, 0, rng);
  }
  for (const Shape& s : {kShapes[0], kShapes[2], kShapes[7], kShapes[13]}) {
    for (const int m : kRowsNoWorkspace) check_accuracy(c, s, m, 0, 0, rng);
  }
  // Operands the tensor cores cannot load as 16-byte vectors: codes 8 bytes
  // behind a 16-byte boundary (the vectorised GEMV), codes 1 byte behind it and
  // an input 2 bytes behind it (the scalar GEMV).
  for (const Shape& s : {kShapes[0], kShapes[6], kShapes[13]}) {
    for (const int m : {2, 8, 16}) {
      check_accuracy(c, s, m, 8, 0, rng);
      check_accuracy(c, s, m, 1, 0, rng);
      check_accuracy(c, s, m, 0, 2, rng);
    }
  }
  int invariance_shapes = 0;
  int invariance_shapes_tensor_cores = 0;
  for (const Shape& s : kShapes) {
    // The reference call of 16 rows and 20 calls per shape; the widest shapes
    // are covered by their narrower siblings.
    if (static_cast<double>(s.n) * s.k > 3e7) continue;
    check_row_invariance(c, s, rng);
    ++invariance_shapes;
    if (s.tensor_cores) ++invariance_shapes_tensor_cores;
  }
  int route_witnesses = 0;
#if !defined(ONECAT_TARGET_SM75)
  for (const Shape& s : kShapes) {
    if (!is_route_witness(s)) continue;
    check_route_taken(c, s, rng);
    ++route_witnesses;
  }
#endif

  check_qpn8_per_channel(c, rng);
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  std::printf("%d accuracy calls (%d on the tensor cores), row invariance of "
              "%d shapes (%d on the tensor cores), %d route witnesses\n",
              g_accuracy_calls, g_accuracy_calls_tensor_cores,
              invariance_shapes, invariance_shapes_tensor_cores,
              route_witnesses);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp8_dense_decode: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp8_dense_decode: PASS\n");
  return 0;
}
