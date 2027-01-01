// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// MXFP8 byte-scale GEMM tests (SM70/SM75 real silicon).
//
// `ONECAT_LAYOUT_FP8_MX32` keeps the E8M0 scale of every 1 x 32 block as one
// exponent byte (scale = 2^(e - 127)). The independent reference is an f64 sum
// on the host. Where `ONECAT_LAYOUT_FP8_BLOCK32` with block 1 x 32 reads the
// same scales as FP32 through the same kernels (Volta, up to 16 rows or without
// a prefill workspace, and where both dequantise for cuBLAS), the two layouts
// must also give identical FP16 output bytes. One source for both libraries.
//
//   T1  every E8M0 value 0..255 (2^-127 subnormal, 2^127, NaN) at one row, at
//       verify rows and at M = 64; and once more with codes and rows chosen per
//       value, so that the exact result of every byte is checked in FP16 (a
//       finite value, zero, an infinity or a NaN) on both architectures
//   T2  the MXFP8 shapes of GLM-5.3-Flash (lm_head, fused q/k/v and o
//       projections, dense MLP; whole and under two-way tensor parallelism) at
//       decode, verify and prefill row counts, with and without bias, on the
//       direct and the dequant + cuBLAS path, plus a misaligned weight pointer
//       (scalar kernels)
//   T3  edges of the tensor-core GEMM: N off its 8- and 16-row tiles, K off its
//       128-K step, one block of K, scales off their word boundary; nothing
//       written behind the output, nothing used from behind the scales, and an
//       input off a 16-byte boundary
//   T4  a row has the same bytes at every M from 1 to 48 on the direct path,
//       the MXFP8 weights of GLM-5.3-Flash included;
//       the weights the tensor-core GEMM serves take it: their output differs
//       somewhere from that of the CUDA-core GEMV, which sums in its own order
//   T5  more than 16 rows with a prefill workspace, up to kDirectMaxRows: the
//       bytes of the call without one, the tensor cores; and both sides of
//       every bound of that route (N, K, M, alignment), a misaligned input
//       included (cuBLAS refuses it)
//   T6  argument checks (block shape, k % 32, the chained entries, the fused
//       MoE entry)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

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
#include <string>
#include <vector>

namespace {

// Rows of a decode step: up to here every call runs on the direct path.
constexpr int kDecodeMaxRows = 16;
// Rows up to which a call with a prefill workspace can stay on the direct path.
constexpr int kDirectMaxRows = 48;

int g_failures = 0;

#define EXPECT(cond, ...)                                         \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define MUST_OK(expr)                                                  \
  do {                                                                 \
    const OnecatStatus _st = (expr);                                   \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

constexpr int kBlockK = 32;

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  int sm_count = 0;  // of the device of the session
  bool turing = false;
};

// The documented rule of the direct path: Volta takes every weight to the
// tensor cores, Turing those of K >= 2048 or of more than two 16-row tiles per
// SM.
bool tensor_cores_serve(const Ctx& c, int n, int k) {
  return !c.turing || k >= 2048 || (n + 15) / 16 > 2 * c.sm_count;
}

// The documented rule of 17 to kDirectMaxRows rows with a prefill workspace and
// aligned pointers: the call stays on the direct path where the tensor cores
// take it and are faster than cuBLAS (whole 128-K steps among other things),
// else it goes through cuBLAS. An input off a 16-byte boundary, which cuBLAS
// refuses, stays on the direct path too.
bool direct_past_decode(const Ctx& c, int n, int k) {
  const int any_outputs_max_k = c.turing ? 2048 : 4096;
  return tensor_cores_serve(c, n, k) && k % 128 == 0 &&
         (k <= any_outputs_max_k || n >= 128);
}

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s), bytes(nbytes) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                   onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(DevBuf&& o) noexcept : sess(o.sess), ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      if (ptr != nullptr) onecat_vram_free(sess, ptr);
      sess = o.sess;
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
    }
    return *this;
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
void upload(const Ctx& c, DevBuf& dst, const std::vector<T>& src) {
  MUST_OK(onecat_memcpy_h2d_async(dst.ptr, src.data(), src.size() * sizeof(T),
                                  c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

template <typename T>
std::vector<T> download(const Ctx& c, const DevBuf& src, size_t count) {
  std::vector<T> out(count);
  MUST_OK(onecat_memcpy_d2h_async(out.data(), src.ptr, count * sizeof(T),
                                  c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  return out;
}

template <typename T>
DevBuf make_dev(const Ctx& c, const std::vector<T>& v) {
  DevBuf b(c.sess, v.size() * sizeof(T));
  upload(c, b, v);
  return b;
}

// ---------------------------------------------------------------------------
// Host references
// ---------------------------------------------------------------------------

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  float uniform() {
    return static_cast<float>(next() >> 40) / 8388608.0f - 1.0f;
  }
};

// Exact E8M0 -> FP32 as the packer wrote it before the byte format:
// 2^(e - 127), the subnormal 2^-127 for e == 0, NaN for e == 255.
float e8m0_to_f32_host(uint8_t e) {
  const uint32_t bits =
      (e == 255) ? 0x7FC00000u
                 : (e == 0 ? (1u << 22) : (static_cast<uint32_t>(e) << 23));
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

double e4m3_to_f64(uint8_t b) {
  const double sign = (b & 0x80) ? -1.0 : 1.0;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 7;
  return sign * (exp == 0 ? man / 8.0 * std::ldexp(1.0, -6)
                          : (1.0 + man / 8.0) * std::ldexp(1.0, exp - 7));
}

// E4M3FN codes without the NaN encodings 0x7F / 0xFF.
void fill_codes(std::vector<uint8_t>& codes, uint64_t seed) {
  Rng rng{seed};
  size_t i = 0;
  for (; i + 8 <= codes.size(); i += 8) {
    const uint64_t r = rng.next();
    std::memcpy(&codes[i], &r, 8);
  }
  for (; i < codes.size(); ++i) codes[i] = static_cast<uint8_t>(rng.next());
  for (auto& b : codes) {
    if ((b & 0x7F) == 0x7F) b ^= 0x01;
  }
}

// Realistic window around 2^-15 .. 2^-7 plus the edge exponents at fixed
// positions.
void fill_scales(std::vector<uint8_t>& scales, uint64_t seed) {
  Rng rng{seed};
  for (auto& e : scales) e = static_cast<uint8_t>(112 + rng.next() % 9);
  constexpr uint8_t kEdges[] = {0, 1, 2, 127, 253, 254, 255};
  for (size_t i = 0; i < std::size(kEdges) && i * 97 + 5 < scales.size(); ++i) {
    scales[i * 97 + 5] = kEdges[i];
  }
}

// ---------------------------------------------------------------------------
// One GEMM through both scale layouts
// ---------------------------------------------------------------------------

struct Weight {
  int n = 0, k = 0;
  std::vector<uint8_t> codes, e8m0;
  std::vector<float> fp32;
  DevBuf d_codes, d_e8m0, d_fp32;
};

// Bytes behind the scales of a weight, all of them a NaN as a byte scale
// (exponent 255) and as an FP32 scale: a kernel that used a scale from behind
// its grid would turn the output into NaN.
constexpr size_t kScaleGuardBytes = 4096;

// `scale_pad` shifts the scales inside their allocation by that many of them,
// to misalign the pointer on purpose: bytes of the byte scales, floats of the
// FP32 scales.
void upload_scales(const Ctx& c, Weight& w, size_t scale_pad) {
  std::vector<uint8_t> bytes(scale_pad + w.e8m0.size() + kScaleGuardBytes, 255);
  std::copy(w.e8m0.begin(), w.e8m0.end(), bytes.begin() + scale_pad);
  w.d_e8m0 = make_dev(c, bytes);
  std::vector<float> floats(
      scale_pad + w.fp32.size() + kScaleGuardBytes / sizeof(float),
      e8m0_to_f32_host(255));
  std::copy(w.fp32.begin(), w.fp32.end(), floats.begin() + scale_pad);
  w.d_fp32 = make_dev(c, floats);
}

Weight make_weight(const Ctx& c, int n, int k, uint64_t seed,
                   size_t code_pad = 0, size_t scale_pad = 0) {
  Weight w;
  w.n = n;
  w.k = k;
  w.codes.resize(static_cast<size_t>(n) * k);
  w.e8m0.resize(static_cast<size_t>(n) * (k / kBlockK));
  fill_codes(w.codes, seed);
  fill_scales(w.e8m0, seed + 1);
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i)
    w.fp32[i] = e8m0_to_f32_host(w.e8m0[i]);
  // `code_pad` shifts the codes inside the allocation to misalign the pointer
  // on purpose.
  std::vector<uint8_t> padded(code_pad + w.codes.size() + 16, 0);
  std::copy(w.codes.begin(), w.codes.end(), padded.begin() + code_pad);
  w.d_codes = make_dev(c, padded);
  upload_scales(c, w, scale_pad);
  return w;
}

struct GemmArgs {
  int m = 1;
  const DevBuf* input = nullptr;
  const DevBuf* bias = nullptr;
  DevBuf* workspace =
      nullptr;  // nullptr: no prefill workspace (direct kernel only)
  size_t code_pad = 0;
  size_t scale_pad = 0;
  size_t input_pad = 0;  // FP16 elements the input starts into its buffer
};

OnecatStatus run_gemm(const Ctx& c, const Weight& w, bool byte_scales,
                      const GemmArgs& a, DevBuf& out) {
  OnecatGemmFp8Desc d{};
  d.input = static_cast<const __half*>(a.input->ptr) + a.input_pad;
  d.weight_codes = static_cast<const uint8_t*>(w.d_codes.ptr) + a.code_pad;
  d.weight_scales =
      byte_scales ? static_cast<const uint8_t*>(w.d_e8m0.ptr) + a.scale_pad
                  : static_cast<const void*>(
                        static_cast<const float*>(w.d_fp32.ptr) + a.scale_pad);
  d.bias = (a.bias != nullptr) ? a.bias->ptr : nullptr;
  d.output = out.ptr;
  d.workspace = (a.workspace != nullptr) ? a.workspace->ptr : nullptr;
  d.workspace_bytes = (a.workspace != nullptr) ? a.workspace->bytes : 0;
  d.m = a.m;
  d.n = w.n;
  d.k = w.k;
  d.block_n = 1;
  d.block_k = kBlockK;
  d.layout = byte_scales ? ONECAT_LAYOUT_FP8_MX32 : ONECAT_LAYOUT_FP8_BLOCK32;
  return onecat_gemm_fp8(c.sess, &d, c.stream);
}

std::vector<__half> random_half(size_t count, uint64_t seed) {
  Rng rng{seed};
  std::vector<__half> v(count);
  for (auto& h : v) h = __float2half_rn(rng.uniform());
  return v;
}

// FP16 values behind an output that a call must leave alone.
constexpr size_t kGuard = 64;
constexpr uint16_t kGuardBits = 0x5A5A;

// Runs one layout and returns its M x N output after checking the guard.
std::vector<__half> run_guarded(const Ctx& c, const Weight& w, bool byte_scales,
                                const GemmArgs& a, const char* label) {
  const size_t count = static_cast<size_t>(a.m) * w.n;
  DevBuf d_out = make_dev(c, std::vector<uint16_t>(count + kGuard, kGuardBits));
  MUST_OK(run_gemm(c, w, byte_scales, a, d_out));
  MUST_OK(onecat_stream_sync(c.stream));
  auto out = download<__half>(c, d_out, count + kGuard);
  const std::vector<uint16_t> guard(kGuard, kGuardBits);
  EXPECT(std::memcmp(&out[count], guard.data(), kGuard * sizeof(__half)) == 0,
         "%s: %s scales write behind the output", label,
         byte_scales ? "byte" : "FP32");
  out.resize(count);
  return out;
}

// Whether both layouts run the same kernels for this call: on Volta the direct
// path of up to kDecodeMaxRows rows or without a workspace, and dequantise +
// cuBLAS wherever both take it.
bool same_kernels(const Ctx& c, const Weight& w, const GemmArgs& a) {
  if (c.turing) return false;
  // One row of byte scales takes the tensor cores where codes and input allow;
  // with FP32 scales it stays on the CUDA-core GEMV.
  if (a.m == 1 && a.code_pad % 16 == 0 && a.input_pad % 8 == 0) return false;
  if (a.m <= kDecodeMaxRows || a.workspace == nullptr || a.m > kDirectMaxRows)
    return true;
  return a.input_pad % 8 == 0 &&
         (a.code_pad % 16 != 0 || a.scale_pad % 4 != 0 ||
          !direct_past_decode(c, w.n, w.k));
}

// Byte-for-byte equality of the two layouts where they share the kernels;
// returns the byte-scale output.
std::vector<__half> check_equal(const Ctx& c, const Weight& w,
                                const GemmArgs& a, const char* label) {
  const size_t count = static_cast<size_t>(a.m) * w.n;
  const auto byte = run_guarded(c, w, true, a, label);
  if (!same_kernels(c, w, a)) return byte;
  const auto fp32 = run_guarded(c, w, false, a, label);
  size_t diff = 0;
  for (size_t i = 0; i < count; ++i) {
    uint16_t x, y;
    std::memcpy(&x, &fp32[i], 2);
    std::memcpy(&y, &byte[i], 2);
    diff += (x != y);
  }
  EXPECT(diff == 0,
         "%s: %zu of %zu outputs differ between FP32 and byte scales", label,
         diff, count);
  std::printf("[%s] %-46s %zu outputs byte-identical\n",
              diff == 0 ? " OK " : "FAIL", label, count);
  return byte;
}

// Both paths accumulate in FP32 and round to FP16 at the end: the decode
// kernels multiply the E4M3 code, its power-of-two scale and the FP16 input in
// FP32, the prefill path dequantises the weight to FP16 (exact for a scale of
// 2^-15 or more) and calls cuBLAS with FP32 compute type. So an output may
// differ from the f64 reference by half an FP16 ulp of the result (2^-11 =
// 4.9e-4 relative) plus the FP32 accumulation error, which is what remains of
// a sum that cancels and is small against the rms of the outputs (about
// sqrt(K) * 2^-24 of it, 7e-6 for K = 12288; the floor is 1e-5). The factor 2
// is the margin for the accumulation order and for the second rounding when a
// bias is added, as in test_fp16_gemm_accuracy.
constexpr double kAccumulationMargin = 2.0;
constexpr double kHalfUlpFp16 = 4.9e-4;
constexpr double kAccumulationFloor = 1e-5;

// Sampled columns of the byte-scale output against an f64 reference.
void check_reference(const Weight& w, int m, const std::vector<__half>& input,
                     const std::vector<__half>* bias,
                     const std::vector<__half>& out, const char* label) {
  std::vector<int> cols;
  for (int j = 0; j < std::min(w.n, 48); ++j) cols.push_back(j);
  for (int j = std::max(0, w.n - 48); j < w.n; ++j) cols.push_back(j);
  Rng rng{99};
  for (int i = 0; i < 96; ++i)
    cols.push_back(static_cast<int>(rng.next() % w.n));
  // Results at an edge scale (NaN, 2^127) are not comparable in FP16; they are
  // covered by the byte comparisons.
  const auto comparable = [](double v) {
    return std::isfinite(v) && std::fabs(v) <= 6.0e4;
  };
  double sum_squares = 0.0;
  size_t compared = 0;
  std::vector<double> ref(static_cast<size_t>(m) * cols.size());
  for (int r = 0; r < m; ++r) {
    for (size_t ci = 0; ci < cols.size(); ++ci) {
      const int j = cols[ci];
      double acc = 0.0;
      for (int p = 0; p < w.k; ++p) {
        const double e =
            w.e8m0[static_cast<size_t>(j) * (w.k / kBlockK) + p / kBlockK];
        const double scale =
            (e == 255) ? NAN : std::ldexp(1.0, static_cast<int>(e) - 127);
        acc += static_cast<double>(
                   __half2float(input[static_cast<size_t>(r) * w.k + p])) *
               e4m3_to_f64(w.codes[static_cast<size_t>(j) * w.k + p]) * scale;
      }
      if (bias != nullptr) acc += static_cast<double>(__half2float((*bias)[j]));
      ref[static_cast<size_t>(r) * cols.size() + ci] = acc;
      if (comparable(acc)) {
        sum_squares += acc * acc;
        ++compared;
      }
    }
  }
  const double rms =
      compared == 0 ? 0.0
                    : std::sqrt(sum_squares / static_cast<double>(compared));
  size_t bad = 0;
  double worst = 0.0;
  for (int r = 0; r < m; ++r) {
    for (size_t ci = 0; ci < cols.size(); ++ci) {
      const double want = ref[static_cast<size_t>(r) * cols.size() + ci];
      if (!comparable(want)) continue;
      const double got = static_cast<double>(
          __half2float(out[static_cast<size_t>(r) * w.n + cols[ci]]));
      const double bound =
          kAccumulationMargin *
          (kHalfUlpFp16 * std::fabs(want) + kAccumulationFloor * rms);
      const double error = std::fabs(got - want);
      // A NaN where the reference is finite counts as an unbounded error.
      const double ratio = std::isnan(error) ? HUGE_VAL : error / bound;
      worst = std::max(worst, ratio);
      if (!(ratio <= 1.0)) ++bad;
    }
  }
  EXPECT(compared > 0, "%s: no comparable output sampled", label);
  EXPECT(bad == 0,
         "%s: %zu sampled outputs off the f64 reference (worst %.2f of the "
         "bound, rms %.3e)",
         label, bad, worst, rms);
  std::printf(
      "[%s] %-46s %zu outputs vs f64, worst %.2f of the bound (%zu at an edge "
      "scale skipped)\n",
      bad == 0 ? " OK " : "FAIL", label, compared, worst,
      ref.size() - compared);
}

// ---------------------------------------------------------------------------
// T1: every E8M0 value
// ---------------------------------------------------------------------------

void test_all_exponents(const Ctx& c) {
  // 256 16-row tiles: a weight the tensor-core GEMM serves on Turing too, so
  // each value meets all 16 rows of a tile.
  constexpr int kN = 4096, kK = 64;
  Weight w;
  w.n = kN;
  w.k = kK;
  w.codes.resize(static_cast<size_t>(kN) * kK);
  fill_codes(w.codes, 5);
  w.e8m0.resize(static_cast<size_t>(kN) * (kK / kBlockK));
  for (int j = 0; j < kN; ++j) {
    const int e = (j + j / 256) % 256;
    w.e8m0[static_cast<size_t>(j) * 2] = static_cast<uint8_t>(e);
    w.e8m0[static_cast<size_t>(j) * 2 + 1] = static_cast<uint8_t>(255 - e);
  }
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i)
    w.fp32[i] = e8m0_to_f32_host(w.e8m0[i]);
  w.d_codes = make_dev(c, w.codes);
  upload_scales(c, w, 0);
  DevBuf ws(c.sess, 8u << 20);
  for (int m : {1, 2, 8, 16, 64}) {
    const auto input = random_half(static_cast<size_t>(m) * kK, 17 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.workspace = (m > 16) ? &ws : nullptr;
    const std::string label = "all 256 exponents M=" + std::to_string(m);
    const auto out = check_equal(c, w, a, label.c_str());
    if (m <= kDirectMaxRows) {
      check_reference(w, m, input, nullptr, out, label.c_str());
    }
  }
}

// Every E8M0 value with a result that says whether the byte was read: all codes
// of a column are the same power of two and all entries of a row the same, so
// every output is the exact value K * code * x * 2^(e - 127), and the code is
// chosen by the byte so that some row brings that value into FP16 (e from 74 to
// 169). Outside this window the exact value rounds to zero or infinity.
void test_exponent_values(const Ctx& c) {
  constexpr int kN = 4096, kK = 64;
  constexpr int kRowExponents[] = {-24, -16, -8, 0, 8, 15};
  constexpr int kRowCount = static_cast<int>(std::size(kRowExponents));
  Weight w;
  w.n = kN;
  w.k = kK;
  w.codes.resize(static_cast<size_t>(kN) * kK);
  w.e8m0.resize(static_cast<size_t>(kN) * (kK / kBlockK));
  std::vector<int> code_exponent(kN);
  for (int j = 0; j < kN; ++j) {
    const int e = j % 256;
    code_exponent[j] = std::min(8, std::max(-9, 121 - e));
    // E4M3 of 2^t: the subnormal mantissa bits below 2^-6.
    const int t = code_exponent[j];
    const uint8_t code =
        static_cast<uint8_t>(t >= -6 ? (t + 7) << 3 : 1 << (t + 9));
    std::fill_n(w.codes.begin() + static_cast<size_t>(j) * kK, kK, code);
    w.e8m0[static_cast<size_t>(j) * 2] = static_cast<uint8_t>(e);
    w.e8m0[static_cast<size_t>(j) * 2 + 1] = static_cast<uint8_t>(e);
  }
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i)
    w.fp32[i] = e8m0_to_f32_host(w.e8m0[i]);
  w.d_codes = make_dev(c, w.codes);
  upload_scales(c, w, 0);

  std::vector<__half> input;
  for (const int t : kRowExponents) {
    input.insert(input.end(), kK, __float2half_rn(std::ldexp(1.0f, t)));
  }
  DevBuf d_all = make_dev(c, input);
  std::vector<char> finite(256, 0);
  // All rows in one call (tensor cores), then every row alone (GEMV).
  for (const int rows : {kRowCount, 1}) {
    size_t bad = 0;
    for (int first = 0; first < kRowCount; first += rows) {
      DevBuf d_one = make_dev(
          c, std::vector<__half>(
                 input.begin() + static_cast<size_t>(first) * kK,
                 input.begin() + static_cast<size_t>(first + rows) * kK));
      GemmArgs a;
      a.m = rows;
      a.input = (rows == kRowCount) ? &d_all : &d_one;
      const auto out = run_guarded(c, w, true, a, "exponent values");
      for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < kN; ++j) {
          const int e = j % 256;
          const float got = __half2float(out[static_cast<size_t>(r) * kN + j]);
          if (e == 255) {
            bad += !std::isnan(got);
            continue;
          }
          // K = 2^6; byte 0 is the subnormal 2^-127, the power e - 127 too.
          const int power =
              6 + code_exponent[j] + kRowExponents[first + r] + e - 127;
          const float want =
              __half2float(__double2half(std::ldexp(1.0, power)));
          bad += !(got == want);
          if (std::isfinite(want) && want != 0.0f) finite[e] = 1;
        }
      }
    }
    EXPECT(bad == 0, "exponent values, %d rows per call: %zu outputs wrong",
           rows, bad);
    std::printf("[%s] %-46s %d outputs exact, %d rows per call\n",
                bad == 0 ? " OK " : "FAIL", "all 256 exponent bytes",
                kRowCount * kN, rows);
  }
  int shown = 0;
  for (int e = 0; e < 255; ++e) shown += finite[e];
  EXPECT(shown == 169 - 74 + 1, "%d exponent bytes gave a finite result",
         shown);
  std::printf("[ OK ] %-46s %d of 255 bytes with a finite nonzero result\n",
              "exponent window", shown);
}

// ---------------------------------------------------------------------------
// T2: GLM-5.3-Flash shapes
// ---------------------------------------------------------------------------

struct Shape {
  const char* name;
  int n, k;
};

void test_glm_shapes(const Ctx& c) {
  // lm_head [154880, 4096]; KDA in_proj_qkv [3 * 8192, 4096], o_proj [4096,
  // 8192]; dense MLP gate_up [2 * 12288, 4096], down [4096, 12288]; the halves
  // of the KDA pair under two-way tensor parallelism.
  const Shape shapes[] = {
      {"lm_head", 154880, 4096},         {"kda_qkv", 3 * 8192, 4096},
      {"kda_qkv half", 3 * 4096, 4096},  {"kda_o", 4096, 8192},
      {"kda_o half", 4096, 4096},        {"mlp_gate_up", 24576, 4096},
      {"mlp_down", 4096, 12288},         {"mlp_down half", 4096, 6144},
      {"lm_head half", 154880 / 2, 4096}};
  DevBuf ws(c.sess, 64u << 20);
  uint64_t seed = 1000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto bias = random_half(s.n, seed + 3);
    DevBuf d_bias = make_dev(c, bias);
    for (int m : {1, 2, 4, 7, 8, 9, 16, 17, 21, 32, kDirectMaxRows,
                  kDirectMaxRows + 1, 256}) {
      const auto input =
          random_half(static_cast<size_t>(m) * s.k, seed + 11 + m);
      DevBuf d_in = make_dev(c, input);
      for (int with_ws = 0; with_ws < 2; ++with_ws) {
        if (m > 16 && !with_ws && s.n > 30000)
          continue;  // direct M>16 is slow, one shape suffices
        for (int with_bias = 0; with_bias < 2; ++with_bias) {
          GemmArgs a;
          a.m = m;
          a.input = &d_in;
          a.bias = with_bias ? &d_bias : nullptr;
          a.workspace = with_ws ? &ws : nullptr;
          const std::string label =
              std::string(s.name) + " M=" + std::to_string(m) +
              (with_ws ? " ws" : " direct") + (with_bias ? " bias" : "");
          const auto out = check_equal(c, w, a, label.c_str());
          const bool direct_case = with_ws == 0 && with_bias == 1 &&
                                   (m == 1 || m == 2 || m == 7 || m == 16);
          const bool workspace_case =
              with_ws == 1 && with_bias == 0 &&
              (m == 17 || m == 21 || m == 32 || m == kDirectMaxRows ||
               m == kDirectMaxRows + 1 || m == 256);
          if (direct_case || workspace_case) {
            check_reference(w, m, input, with_bias ? &bias : nullptr, out,
                            label.c_str());
          }
        }
      }
    }
  }
  // Prefill chunks of the KDA pair under two-way tensor parallelism.
  {
    const Weight chunk = make_weight(c, 4096, 4096, seed += 7);
    for (int m : {512, 1024, 2048}) {
      const auto input =
          random_half(static_cast<size_t>(m) * chunk.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      a.workspace = &ws;
      const std::string label = "prefill chunk M=" + std::to_string(m);
      const auto out = check_equal(c, chunk, a, label.c_str());
      check_reference(chunk, m, input, nullptr, out, label.c_str());
    }
  }
  // Misaligned weight pointer: the scalar GEMV and scalar dequant kernels.
  const Weight w = make_weight(c, 4096, 4096, 77, /*code_pad=*/1);
  for (int m : {1, 7, 64}) {
    const auto input = random_half(static_cast<size_t>(m) * w.k, 31 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.code_pad = 1;
    a.workspace = (m > 16) ? &ws : nullptr;
    const std::string label = "misaligned codes M=" + std::to_string(m);
    const auto out = check_equal(c, w, a, label.c_str());
    check_reference(w, m, input, nullptr, out, label.c_str());
  }
}

// ---------------------------------------------------------------------------
// T3: edges of the tensor-core GEMM
// ---------------------------------------------------------------------------

void test_edges(const Ctx& c) {
  // On Turing the GEMM serves N from 2305 (72 SMs) at every K, and small N from
  // K 2048 on; on Volta every size.
  const Shape shapes[] = {{"one output", 1, 2048},
                          {"N 7", 7, 4096},
                          {"N 17, K off the step", 17, 4000},
                          {"N 1001, K off the step", 1001, 4128},
                          {"one K block", 2311, 32},
                          {"half a K step", 2311, 64},
                          {"K 96", 2311, 96},
                          {"one K step", 4097, 128},
                          {"K 1056", 2320, 1056},
                          {"full waves of 80 SMs", 5113, 2048},
                          {"full waves, K off the step", 5113, 2080}};
  uint64_t seed = 9000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto bias = random_half(s.n, seed + 3);
    DevBuf d_bias = make_dev(c, bias);
    for (int m : {2, 3, 8, 9, 15, 16, 17}) {
      const auto input =
          random_half(static_cast<size_t>(m) * s.k, seed + 11 + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      a.bias = (m & 1) ? &d_bias : nullptr;
      const std::string label = std::string(s.name) + " M=" + std::to_string(m);
      const auto out = check_equal(c, w, a, label.c_str());
      check_reference(w, m, input, (m & 1) ? &bias : nullptr, out,
                      label.c_str());
    }
  }
  // Whole K steps whose four scales of a row do not share an aligned word
  // (byte scales) or 16-byte vector (FP32 scales).
  for (size_t pad = 1; pad < 4; ++pad) {
    const Weight w = make_weight(c, 2320, 2048, seed += 7, 0, pad);
    for (int m : {2, 16}) {
      const auto input = random_half(static_cast<size_t>(m) * w.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      a.scale_pad = pad;
      const std::string label = "scales " + std::to_string(pad) +
                                " off a word M=" + std::to_string(m);
      const auto out = check_equal(c, w, a, label.c_str());
      check_reference(w, m, input, nullptr, out, label.c_str());
    }
  }
  // An input off a 16-byte boundary: the CUDA-core GEMV.
  constexpr size_t kInputPad = 4;
  const Weight w = make_weight(c, 4096, 2048, seed += 7);
  for (int m : {2, 9, 16}) {
    const auto input = random_half(static_cast<size_t>(m) * w.k, seed + m);
    std::vector<__half> shifted(kInputPad, __float2half_rn(0.0f));
    shifted.insert(shifted.end(), input.begin(), input.end());
    DevBuf d_in = make_dev(c, shifted);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.input_pad = kInputPad;
    const std::string label = "input off 16 bytes M=" + std::to_string(m);
    const auto out = check_equal(c, w, a, label.c_str());
    check_reference(w, m, input, nullptr, out, label.c_str());
  }
}

// ---------------------------------------------------------------------------
// T4: a row does not depend on the rows it is called with
// ---------------------------------------------------------------------------

// The rows of an M = 48 call without a workspace against calls of the first M
// rows for every M from 1 to 47, all rows of each, and of the last M rows for
// every M up to 15. Where the call of 17 to 48 rows with a workspace stays on
// the direct path, it must give the same bytes too. The CUDA-core GEMV sums the
// K products in another order than the tensor-core GEMM: where the latter
// serves the weight, some outputs of the M = 16 call differ from the same call
// on the GEMV, and nowhere else.
void test_row_invariance(const Ctx& c) {
  constexpr int kRows = 16;
  constexpr size_t kGemvCodesPad = 8;
  const Shape shapes[] = {{"kda_qkv half", 3 * 4096, 4096},
                          {"kda_o half", 4096, 4096},
                          {"kda_o quarter", 2048, 4096},
                          {"full waves of 80 SMs", 5113, 2048},
                          {"N 1001, K off the step", 1001, 4128},
                          // 73 and 128 tiles of 16 rows: between one and two
                          // per SM of 72, on the tensor cores from K 2048 on.
                          {"N 1153, one tile past 72 SMs", 1153, 2048},
                          {"N 2048, K 2048", 2048, 2048},
                          {"N 2048, K 1920 (below K 2048)", 2048, 1920},
                          {"GLM kda_qkv, dense gate_up", 24576, 4096},
                          {"GLM kda_o whole", 4096, 8192},
                          {"GLM dense down_proj", 4096, 12288},
                          {"GLM lm_head half", 77440, 4096},
                          {"GLM lm_head", 154880, 4096}};
  DevBuf ws(c.sess, 64u << 20);
  uint64_t seed = 7000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto input =
        random_half(static_cast<size_t>(kDirectMaxRows) * s.k, seed + 11);
    DevBuf d_all = make_dev(c, input);
    GemmArgs a;
    a.m = kDirectMaxRows;
    a.input = &d_all;
    const auto most = run_guarded(c, w, true, a, s.name);
    size_t diff = 0, compared = 0;
    const auto compare = [&](const std::vector<__half>& part, int first) {
      const __half* want = &most[static_cast<size_t>(first) * s.n];
      for (size_t i = 0; i < part.size(); ++i) {
        diff += std::memcmp(&part[i], &want[i], sizeof(__half)) != 0;
      }
      compared += part.size();
    };
    for (int m = 1; m < kDirectMaxRows; ++m) {
      a.m = m;
      a.input = &d_all;
      compare(run_guarded(c, w, true, a, s.name), 0);
      if (m > kDecodeMaxRows && direct_past_decode(c, s.n, s.k)) {
        a.workspace = &ws;
        compare(run_guarded(c, w, true, a, s.name), 0);
        a.workspace = nullptr;
      }
      if (m < kRows) {
        const int first = kRows - m;
        DevBuf d_in =
            make_dev(c, std::vector<__half>(
                            input.begin() + static_cast<size_t>(first) * s.k,
                            input.begin() + static_cast<size_t>(kRows) * s.k));
        a.input = &d_in;
        compare(run_guarded(c, w, true, a, s.name), first);
      }
    }
    EXPECT(diff == 0, "%s: %zu of %zu outputs depend on the call", s.name, diff,
           compared);
    std::printf("[%s] %-46s %zu outputs the same at M = 1..48\n",
                diff == 0 ? " OK " : "FAIL", s.name, compared);
    a.m = kRows;
    a.input = &d_all;
    const auto all = run_guarded(c, w, true, a, s.name);

    // The same call on codes 8 bytes behind a 16-byte boundary, which the
    // tensor cores refuse and the vectorised GEMV reads as the aligned codes.
    const Weight behind = make_weight(c, s.n, s.k, seed, kGemvCodesPad);
    a.code_pad = kGemvCodesPad;
    const auto gemv = run_guarded(c, behind, true, a, s.name);
    size_t other_order = 0;
    for (size_t i = 0; i < all.size(); ++i) {
      other_order += std::memcmp(&gemv[i], &all[i], sizeof(__half)) != 0;
    }
    const bool tensor_cores = tensor_cores_serve(c, s.n, s.k);
    const bool routed = tensor_cores == (other_order != 0);
    EXPECT(routed, "%s: the rule gives %s, %zu outputs differ from the GEMV",
           s.name, tensor_cores ? "the tensor cores" : "the GEMV", other_order);
    std::printf("[%s] %-46s %s: %zu of %zu outputs differ from the GEMV\n",
                routed ? " OK " : "FAIL", s.name,
                tensor_cores ? "tensor cores" : "GEMV", other_order,
                all.size());
  }
}

// ---------------------------------------------------------------------------
// T5: the tensor cores past 16 rows
// ---------------------------------------------------------------------------

void test_direct_rows(const Ctx& c) {
  // The MXFP8 head of GLM-5.3-Flash under two-way tensor parallelism, its
  // smallest dense projection of that step and a projection of the MLP's size.
  const Shape shapes[] = {
      {"lm_head half", 77440, 4096},
      {"few outputs", 320, 4096},
      {"mlp_gate_up", 24576, 4096},
  };
  DevBuf ws(c.sess, 64u << 20);
  uint64_t seed = 9000;
  for (const Shape& s : shapes) {
    EXPECT(tensor_cores_serve(c, s.n, s.k), "%s: not on the tensor cores",
           s.name);
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto bias = random_half(s.n, seed + 3);
    DevBuf d_bias = make_dev(c, bias);
    for (const int m : {17, 18, 21, 31, 32, 33, 40, kDirectMaxRows}) {
      const auto input =
          random_half(static_cast<size_t>(m) * s.k, seed + 11 + m);
      DevBuf d_in = make_dev(c, input);
      for (int with_bias = 0; with_bias < 2; ++with_bias) {
        GemmArgs a;
        a.m = m;
        a.input = &d_in;
        a.bias = with_bias ? &d_bias : nullptr;
        a.workspace = &ws;
        const std::string label = std::string(s.name) +
                                  " direct M=" + std::to_string(m) +
                                  (with_bias ? " bias" : "");
        const auto out = check_equal(c, w, a, label.c_str());
        if (m == 21 || m == 33) {
          check_reference(w, m, input, with_bias ? &bias : nullptr, out,
                          label.c_str());
        }
        a.workspace = nullptr;
        const auto direct = run_guarded(c, w, true, a, label.c_str());
        size_t diff = 0;
        for (size_t i = 0; i < out.size(); ++i) {
          diff += std::memcmp(&out[i], &direct[i], sizeof(__half)) != 0;
        }
        EXPECT(diff == 0, "%s: %zu outputs differ from the tensor cores",
               label.c_str(), diff);
        std::printf(
            "[%s] %-46s %zu of %zu outputs differ from the tensor "
            "cores\n",
            diff == 0 ? " OK " : "FAIL", label.c_str(), diff, out.size());
      }
    }
  }
}

// Both sides of every bound of the route of a call with a prefill workspace.
// On the direct path such a call gives the bytes of the call without one; the
// cuBLAS path sums in another order, so its bytes differ somewhere.
void test_route_bounds(const Ctx& c) {
  struct Case {
    const char* name;
    int n, k, m;
    size_t input_pad = 0, code_pad = 0, scale_pad = 0;
  };
  // N 2304 is two 16-row tiles per SM of 72: below K 2048 the last weight of
  // the CUDA-core GEMV on Turing.
  const Case cases[] = {{"16 rows, few outputs, long K", 127, 8192, 16},
                        {"17 rows, few outputs, long K", 127, 8192, 17},
                        {"N 1024, K 96", 1024, 96, 33},
                        {"N 1024, K 128", 1024, 128, 33},
                        {"N 4096, K off the step", 4096, 2080, 17},
                        {"N 127, K 2048", 127, 2048, 17},
                        {"N 127, K 2176", 127, 2176, 17},
                        {"N 127, K 4096", 127, 4096, 17},
                        {"N 127, K 4224", 127, 4224, 17},
                        {"N 128, K 4224", 128, 4224, 17},
                        {"N 128, K 2176", 128, 2176, 48},
                        {"N 2304, K 1920", 2304, 1920, 17},
                        {"N 2305, K 1920", 2305, 1920, 17},
                        {"48 rows", 4096, 4096, 48},
                        {"49 rows", 4096, 4096, 49},
                        {"codes off 16 bytes, 17 rows", 4096, 4096, 17, 0, 8},
                        {"scales off a word, 17 rows", 4096, 4096, 17, 0, 0, 1},
                        {"input off 16 bytes, 17 rows", 4096, 4096, 17, 1},
                        {"input off 16 bytes, 48 rows", 127, 8192, 48, 1}};
  DevBuf ws(c.sess, 64u << 20);
  uint64_t seed = 11000;
  for (const Case& s : cases) {
    const Weight w =
        make_weight(c, s.n, s.k, seed += 7, s.code_pad, s.scale_pad);
    const auto input =
        random_half(static_cast<size_t>(s.m) * s.k + s.input_pad, seed + 11);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = s.m;
    a.input = &d_in;
    a.input_pad = s.input_pad;
    a.code_pad = s.code_pad;
    a.scale_pad = s.scale_pad;
    const auto without = run_guarded(c, w, true, a, s.name);
    a.workspace = &ws;
    const auto with = run_guarded(c, w, true, a, s.name);
    size_t diff = 0;
    for (size_t i = 0; i < with.size(); ++i) {
      diff += std::memcmp(&with[i], &without[i], sizeof(__half)) != 0;
    }
    // input_pad counts FP16 elements, the other two bytes.
    const bool direct =
        s.m <= kDecodeMaxRows ||
        (s.m <= kDirectMaxRows &&
         (s.input_pad % 8 != 0 ||
          (s.code_pad % 16 == 0 && s.scale_pad % 4 == 0 &&
           direct_past_decode(c, s.n, s.k))));
    const bool routed = direct == (diff == 0);
    EXPECT(routed, "%s: the rule gives %s, %zu of %zu outputs differ", s.name,
           direct ? "the direct path" : "cuBLAS", diff, with.size());
    std::printf(
        "[%s] %-46s %s: %zu of %zu outputs differ from the direct path\n",
        routed ? " OK " : "FAIL", s.name, direct ? "direct" : "cuBLAS", diff,
        with.size());
    check_reference(
        w, s.m, std::vector<__half>(input.begin() + s.input_pad, input.end()),
        nullptr, with, s.name);
  }
}

// ---------------------------------------------------------------------------
// T6: argument checks
// ---------------------------------------------------------------------------

void test_arguments(const Ctx& c) {
  const Weight w = make_weight(c, 64, 64, 3);
  const auto input = random_half(64, 4);
  DevBuf d_in = make_dev(c, input);
  DevBuf out(c.sess, 64 * sizeof(__half));
  OnecatGemmFp8Desc d{};
  d.input = d_in.ptr;
  d.weight_codes = w.d_codes.ptr;
  d.weight_scales = w.d_e8m0.ptr;
  d.output = out.ptr;
  d.m = 1;
  d.n = 64;
  d.k = 64;
  d.block_n = 1;
  d.block_k = kBlockK;
  d.layout = ONECAT_LAYOUT_FP8_MX32;
  EXPECT(onecat_gemm_fp8(c.sess, &d, c.stream) == ONECAT_OK,
         "valid MX32 call rejected");
  onecat_stream_sync(c.stream);
  for (int variant = 0; variant < 3; ++variant) {
    OnecatGemmFp8Desc bad = d;
    if (variant == 0) bad.block_n = 32;
    if (variant == 1) bad.block_k = 128;
    if (variant == 2) bad.k = 48;
    EXPECT(onecat_gemm_fp8(c.sess, &bad, c.stream) == ONECAT_ERR_INVALID_ARG,
           "invalid MX32 call %d accepted", variant);
  }
  // The split and fused paths cut and read FP32 scales: they refuse MX32.
  OnecatGemmFp8Desc grouped = d;
  grouped.m = 2;
  EXPECT(onecat_gemm_fp8_grouped2_sm70(c.sess, &grouped, c.stream) ==
             ONECAT_ERR_UNSUPPORTED,
         "grouped2 accepted MX32");
  const void* codes[1] = {w.d_codes.ptr};
  const void* scales[1] = {w.d_e8m0.ptr};
  void* outputs[2] = {out.ptr, out.ptr};
  const int32_t w_n[1] = {64};
  const int32_t out_n[2] = {32, 32};
  for (int fused = 0; fused < 2; ++fused) {
    OnecatDenseLinearExDesc ex{};
    ex.a_fp16 = d_in.ptr;
    ex.w_codes = codes;
    ex.w_scales = scales;
    ex.outputs = outputs;
    ex.w_n_list = w_n;
    ex.out_n_list = out_n;
    ex.m = 1;
    ex.k = 64;
    ex.num_weights = 1;
    ex.num_outs = fused ? 1 : 2;
    ex.fuse_silu_mul = fused != 0;
    ex.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    ex.layout = ONECAT_LAYOUT_FP8_MX32;
    ex.block_n = 1;
    ex.block_k = kBlockK;
    EXPECT(
        onecat_dense_linear_ex(c.sess, &ex, c.stream) == ONECAT_ERR_UNSUPPORTED,
        "dense_linear_ex (%s) accepted MX32", fused ? "fused" : "split");
  }
  // The fused MoE entry reads FP32 scales: it refuses MX32 before it reads
  // any weight.
  const int32_t expert_ids[1] = {0};
  const float expert_weights[1] = {1.0f};
  DevBuf d_ids = make_dev(
      c, std::vector<int32_t>(std::begin(expert_ids), std::end(expert_ids)));
  DevBuf d_weights = make_dev(c, std::vector<float>(std::begin(expert_weights),
                                                    std::end(expert_weights)));
  DevBuf moe_ws(c.sess, 64 * 1024);
  OnecatMoeFusedDesc moe{};
  moe.hidden_states = d_in.ptr;
  moe.w13_codes = w.d_codes.ptr;
  moe.w13_scales = w.d_e8m0.ptr;
  moe.w2_codes = w.d_codes.ptr;
  moe.w2_scales = w.d_e8m0.ptr;
  moe.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
  moe.expert_weights = static_cast<const float*>(d_weights.ptr);
  moe.output = out.ptr;
  moe.workspace = moe_ws.ptr;
  moe.workspace_bytes = moe_ws.bytes;
  moe.num_tokens = 1;
  moe.num_experts = 1;
  moe.top_k = 1;
  moe.hidden_size = 64;
  moe.intermediate_size = 64;
  moe.layout = ONECAT_LAYOUT_FP8_MX32;
  moe.block_n = 1;
  moe.block_k = kBlockK;
  moe.activation = ONECAT_MOE_ACT_SWIGLU;
  EXPECT(onecat_moe_fused_forward(c.sess, &moe, c.stream) ==
             ONECAT_ERR_UNSUPPORTED,
         "fused MoE accepted MX32");
  std::printf("[ OK ] argument checks\n");
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major,
              info.sm_minor);
  Ctx c;
  if (onecat_session_create(0, &c.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  c.stream = onecat_session_compute_stream(c.sess);
  c.sm_count = info.sm_count;
  c.turing = info.sm_major == 7 && info.sm_minor == 5;

  test_all_exponents(c);
  test_exponent_values(c);
  test_glm_shapes(c);
  test_edges(c);
  test_row_invariance(c);
  test_direct_rows(c);
  test_route_bounds(c);
  test_arguments(c);
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp8_mx32: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp8_mx32: all passed\n");
  return 0;
}
