// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — accuracy of the prefill path of onecat_gemm_fp8 for blockwise FP8 weights
// against a double precision host reference (SM70/SM75 real silicon).
//
// A blockwise FP8 weight (E4M3 codes, FP32 block scales, layout FP8_BLOCK32) at prefill rows
// (M > 16) with a workspace is dequantised to FP16 chunk by chunk and multiplied by cuBLAS with
// FP32 accumulation. The call must stay within the rounding of its FP16 output: half an FP16
// ulp of every result plus a floor relative to the RMS of the result, twice that as the margin
// for the FP32 accumulation over K products (the bound of test_fp16_gemm_accuracy). Plain
// cublasGemmEx picks split-K for a narrow chunk and a long K whose partial sums are reduced in
// the FP16 output type, which is far over this bound. The shapes are dense projections of FP8
// block checkpoints (a 5120-wide model with a 17408-wide MLP, the DeepSeek-V4 engram
// projection); the workspace holds the whole weight or 32 MiB, so that the path runs as one
// chunk and as several. Two more shapes have an N and a K that are no multiples of 8 and an N
// below 8 with a K below 64: such a call must not fall back to cublasGemmEx.
//
// The path picks its algorithm once per row bucket (`kRowPairs`): two row counts of a bucket,
// in both orders, must run and stay within the bound.
//
// The block scales have seven significant bits, so every dequantised weight (four significant
// bits of the code times the scale) is exact in FP16, up to 2^-25 for the few below the normal
// range, and the reference needs no model of the dequantisation.
//
// `test_fp8_block_prefill_accuracy bench` prints the time of one call per case instead.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define MUST_OK(expr)                                                                  \
  do {                                                                                 \
    const OnecatStatus _st = (expr);                                                   \
    if (_st != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", __FILE__,       \
                   __LINE__, #expr, static_cast<int>(_st), onecat_last_error());       \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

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
  MUST_OK(onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

struct Shape {
  const char* name;
  int n, k;
  int block;  // square scale block
};

const Shape kShapes[] = {
    {"mlp down 5120x17408", 5120, 17408, 128},
    {"mlp gate 17408x5120", 17408, 5120, 128},
    {"attn proj 5120x5120", 5120, 5120, 128},
    {"dsv4 engram wkv", 6400, 6144, 32},
    {"narrow N, ragged K", 2048, 4104, 128},
    {"ragged 2044x4100", 2044, 4100, 128},
    {"tiny 6x48", 6, 48, 16},
};

constexpr int kRows[] = {17, 64, 256, 1024};
constexpr size_t kChunkedWorkspace = 32u << 20;

// Two row counts of one row bucket of the path (two buckets per octave: 769..1024, 1025..1536),
// run with the 32 MiB workspace before every other case of the shape. The algorithm of a bucket
// is chosen by its first call and kept. The FP32 partial sums of a split-K take
// parts x M x N x 4 bytes of the 32 MiB cuBLAS workspace of the session, so a split that fits
// the first row count must still fit a larger one that comes later: on the V100 three parts of
// the 2904 column chunk of the MLP gate fit 800 rows and not 1000, on Turing four parts of the
// 2560 column chunk of the attention projection fit 800 rows and not 1024.
struct RowPair {
  const Shape* shape;
  int first, second;
};

const RowPair kRowPairs[] = {
    {&kShapes[1], 800, 1000},
    {&kShapes[1], 1500, 1100},
    {&kShapes[2], 800, 1024},
    {&kShapes[2], 1500, 1100},
};

// The reference of a case costs M * N * K double products; large cases are checked on every
// `stride`-th column.
constexpr double kReferenceProducts = 2e8;
// FP32 accumulation over K products on top of the half-ulp rounding of the output.
constexpr double kAccumulationMargin = 2.0;

// E4M3: sign, four exponent bits (bias 7), three mantissa bits; 0x7F / 0xFF are NaN.
double e4m3_value(uint8_t code) {
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  const double magnitude = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                                         : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
  return (code & 0x80) != 0 ? -magnitude : magnitude;
}

// Nearest finite E4M3 code of `value` (|value| <= 448).
uint8_t e4m3_nearest(double value) {
  static const std::vector<double> table = [] {
    std::vector<double> t(0x7F);
    for (int code = 0; code < 0x7F; ++code) t[code] = e4m3_value(static_cast<uint8_t>(code));
    return t;
  }();
  const double magnitude = std::fabs(value);
  const auto hi = std::lower_bound(table.begin(), table.end(), magnitude);
  size_t code = static_cast<size_t>(hi - table.begin());
  if (code == table.size()) {
    code = table.size() - 1;
  } else if (code > 0 && magnitude - table[code - 1] < table[code] - magnitude) {
    --code;
  }
  return static_cast<uint8_t>(code | (value < 0.0 ? 0x80 : 0x00));
}

// The smallest value of seven significant bits that is not below `value` (> 0).
float seven_bit_ceil(double value) {
  int exponent = 0;
  const double mantissa = std::frexp(value, &exponent);  // [0.5, 1)
  return static_cast<float>(std::ldexp(std::ceil(mantissa * 128.0) / 128.0, exponent));
}

struct Weight {
  std::vector<uint8_t> codes;   // [N, K]
  std::vector<float> scales;    // [ceil(N / block), ceil(K / block)]
  std::vector<float> values;    // [N, K] code * scale, exact in FP16
};

Weight make_weight(const Shape& s, std::mt19937_64& rng) {
  const int blocks_n = (s.n + s.block - 1) / s.block;
  const int blocks_k = (s.k + s.block - 1) / s.block;
  Weight w;
  w.codes.resize(static_cast<size_t>(s.n) * s.k);
  w.scales.assign(static_cast<size_t>(blocks_n) * blocks_k, 0.0f);
  w.values.resize(w.codes.size());
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (auto& v : w.values) v = dist(rng);
  for (int row = 0; row < s.n; ++row) {
    for (int col = 0; col < s.k; ++col) {
      float& peak = w.scales[static_cast<size_t>(row / s.block) * blocks_k + col / s.block];
      peak = std::max(peak, std::fabs(w.values[static_cast<size_t>(row) * s.k + col]));
    }
  }
  for (auto& scale : w.scales) scale = seven_bit_ceil(static_cast<double>(scale) / 448.0);
  for (int row = 0; row < s.n; ++row) {
    for (int col = 0; col < s.k; ++col) {
      const size_t i = static_cast<size_t>(row) * s.k + col;
      const double scale = w.scales[static_cast<size_t>(row / s.block) * blocks_k + col / s.block];
      w.codes[i] = e4m3_nearest(w.values[i] / scale);
      w.values[i] = static_cast<float>(e4m3_value(w.codes[i]) * scale);
    }
  }
  return w;
}

struct Case {
  const Shape* shape;
  int m;
  const void* input;
  const void* codes;
  const void* scales;
  void* output;
  void* workspace;
  size_t workspace_bytes;
};

void run(const Ctx& c, const Case& call) {
  OnecatGemmFp8Desc desc{};
  desc.input = call.input;
  desc.weight_codes = call.codes;
  desc.weight_scales = call.scales;
  desc.output = call.output;
  desc.workspace = call.workspace;
  desc.workspace_bytes = call.workspace_bytes;
  desc.m = call.m;
  desc.n = call.shape->n;
  desc.k = call.shape->k;
  desc.block_n = call.shape->block;
  desc.block_k = call.shape->block;
  desc.layout = ONECAT_LAYOUT_FP8_BLOCK32;
  MUST_OK(onecat_gemm_fp8(c.sess, &desc, c.stream));
}

// The input of one row count on the device, its output buffer and, with `reference`, the FP64
// result of every `stride`-th column.
struct Rows {
  int m;
  int stride = 1;
  double rms = 0.0;
  std::vector<double> ref;
  DevBuf x;
  DevBuf out;

  Rows(const Ctx& c, const Shape& s, const Weight& w, int rows, bool reference,
       std::mt19937_64& rng)
      : m(rows),
        x(c.sess, static_cast<size_t>(rows) * s.k * sizeof(__half)),
        out(c.sess, static_cast<size_t>(rows) * s.n * sizeof(__half)) {
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(s.k)));
    std::vector<__half> host(static_cast<size_t>(m) * s.k);
    for (auto& v : host) v = __float2half_rn(dist(rng));
    upload(c, x.ptr, host);
    if (!reference) return;
    const size_t outputs = static_cast<size_t>(m) * s.n;
    stride =
        std::max(1, static_cast<int>(static_cast<double>(outputs) * s.k / kReferenceProducts));
    ref.assign(outputs, 0.0);
    double sum_squares = 0.0;
    size_t checked = 0;
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < s.n; col += stride) {
        double acc = 0.0;
        for (int p = 0; p < s.k; ++p) {
          acc += static_cast<double>(w.values[static_cast<size_t>(col) * s.k + p]) *
                 __half2float(host[static_cast<size_t>(row) * s.k + p]);
        }
        ref[static_cast<size_t>(row) * s.n + col] = acc;
        sum_squares += acc * acc;
        ++checked;
      }
    }
    rms = std::sqrt(sum_squares / static_cast<double>(checked));
  }
};

void check(const Ctx& c, const Case& call, const char* chunks, const Rows& rows) {
  const Shape& s = *call.shape;
  const size_t outputs = static_cast<size_t>(call.m) * s.n;
  // A column the call does not write must not pass as the result of an earlier case.
  MUST_OK(onecat_memset_async(call.output, 0xFF, outputs * sizeof(__half), c.stream));
  run(c, call);
  std::vector<__half> got(outputs);
  MUST_OK(onecat_memcpy_d2h_async(got.data(), call.output, outputs * sizeof(__half), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  double worst = 0.0;
  for (int row = 0; row < call.m; ++row) {
    for (int col = 0; col < s.n; col += rows.stride) {
      const size_t i = static_cast<size_t>(row) * s.n + col;
      const double bound = 4.9e-4 * std::fabs(rows.ref[i]) + 1e-5 * rows.rms;
      const double error = std::fabs(static_cast<double>(__half2float(got[i])) - rows.ref[i]);
      // A NaN (an element the call never wrote) counts as an unbounded error.
      worst = std::isnan(error) ? HUGE_VAL : std::max(worst, error / bound);
    }
  }
  const bool ok = worst <= kAccumulationMargin;
  std::printf("%-20s M=%-4d N=%-5d K=%-5d %-6s worst error %6.2f of the rounding bound%s\n",
              s.name, call.m, s.n, s.k, chunks, worst, ok ? "" : "  FAIL");
  if (!ok) ++g_failures;
}

void bench(const Ctx& c, const Case& call, const char* chunks) {
  for (int i = 0; i < 3; ++i) run(c, call);
  MUST_OK(onecat_stream_sync(c.stream));
  int calls = 0;
  const auto start = std::chrono::steady_clock::now();
  double seconds = 0.0;
  do {
    for (int i = 0; i < 4; ++i) run(c, call);
    MUST_OK(onecat_stream_sync(c.stream));
    calls += 4;
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  } while (seconds < 0.4);
  std::printf("BENCH %-20s M=%-4d N=%-5d K=%-5d %-6s %9.3f ms\n", call.shape->name, call.m,
              call.shape->n, call.shape->k, chunks, 1e3 * seconds / calls);
}

void run_shape(const Ctx& c, const Shape& s, bool timing, std::mt19937_64& rng,
               std::mt19937_64& pair_rng) {
  const Weight w = make_weight(s, rng);
  // The chunks of the path are multiples of 8 columns: one chunk for the whole weight needs
  // room for N rounded up to that.
  const size_t whole = static_cast<size_t>((s.n + 7) / 8 * 8) * s.k * sizeof(__half);
  const size_t chunked = std::min(whole, kChunkedWorkspace);
  DevBuf d_codes(c.sess, w.codes.size());
  DevBuf d_scales(c.sess, w.scales.size() * sizeof(float));
  DevBuf d_ws(c.sess, whole);
  upload(c, d_codes.ptr, w.codes);
  upload(c, d_scales.ptr, w.scales);
  const auto call = [&](const Rows& rows, size_t workspace_bytes) {
    return Case{&s,           rows.m,       rows.x.ptr, d_codes.ptr,
                d_scales.ptr, rows.out.ptr, d_ws.ptr,   workspace_bytes};
  };
  if (!timing) {
    for (const RowPair& pair : kRowPairs) {
      if (pair.shape != &s) continue;
      const Rows first(c, s, w, pair.first, true, pair_rng);
      check(c, call(first, chunked), "32M #1", first);
      const Rows second(c, s, w, pair.second, true, pair_rng);
      check(c, call(second, chunked), "32M #2", second);
    }
  }
  for (const int m : kRows) {
    const Rows rows(c, s, w, m, !timing, rng);
    if (timing) {
      bench(c, call(rows, whole), "whole");
      bench(c, call(rows, chunked), "32MiB");
      continue;
    }
    check(c, call(rows, whole), "whole", rows);
    check(c, call(rows, chunked), "32MiB", rows);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::strcmp(argv[1], "bench") == 0;
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  Ctx c;
  MUST_OK(onecat_session_create(0, &c.sess));
  c.stream = onecat_session_compute_stream(c.sess);
  std::mt19937_64 rng(0x5EED);
  std::mt19937_64 pair_rng(0x5EED + 1);
  for (const Shape& s : kShapes) run_shape(c, s, timing, rng, pair_rng);
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp8_block_prefill_accuracy: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp8_block_prefill_accuracy: %s\n", timing ? "bench done" : "PASS");
  return 0;
}
