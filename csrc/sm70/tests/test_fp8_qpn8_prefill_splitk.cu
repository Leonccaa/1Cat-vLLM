// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Prefill GEMM of onecat_gemm_fp8 and onecat_gemm_fp8_grouped2_sm70 for FP8-QPN8 weights: which
// shapes split K on a Volta card, and the accuracy of every one of them against a double
// precision host reference.
//
// tiles = ceil(N / 64) * ceil(M / 64). On a V100 (80 SMs) a shape of at most 9 tiles and K >= 1024,
// or at most 40 tiles, K >= 5120 and N > 64, splits K into eight parts on 64x64 tiles; the
// planner's cost model picks the plan of every other shape, with two to four parts at most. From 80 tiles on
// nothing may split: callers run two such GEMMs on two streams there, and the partial sums of both
// would lie in the one cuBLAS workspace of the session. The cases sit on both sides of each bound,
// with the workspace aligned, off a 16-byte boundary, and too small for the whole weight, also
// where rounding it up costs a block of columns. Rows of calls whose M lies in the same block of
// 64 must be byte for byte the same. Weight codes off a 16-byte boundary are refused on the prefill
// path before anything is launched. The algorithm that really ran is read from the cuBLASLt log of
// the process; the expected values are for 80 SMs and are only checked on such a Volta card, the
// results are checked everywhere.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python.

#include "onecat/ops.h"
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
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

constexpr int kBlockN = 128;

struct Case {
  const char* name;
  int n;
  int k;
  int block_k;
  int m;
  size_t ws_offset;  // bytes the workspace starts past a 16-byte boundary
  int ws_columns;    // columns of the weight the workspace holds; 0 = all of them
  int parts;         // split-K of every GEMM of the call on 80 SMs
  int tile_n;        // columns of the output a tile covers on 80 SMs; 0 = not fixed here
  int gemms = 1;     // cuBLASLt calls, one per chunk of columns; 0 = direct kernel
  bool ws_exact = false;  // no spare bytes: rounding the workspace up comes off its size
};

constexpr Case kCases[] = {
    {"k-1024", 64, 1024, 128, 576, 0, 0, 8, 64},
    {"k-960", 64, 960, 64, 576, 0, 0, 1, 0},
    {"tiles-9", 192, 2048, 128, 192, 0, 0, 8, 64},
    {"tiles-10", 320, 2048, 128, 128, 0, 0, 4, 64},
    {"tiles-40", 512, 5120, 128, 320, 0, 0, 8, 64},
    {"tiles-40-k-5056", 512, 5056, 64, 320, 0, 0, 4, 64},
    {"one-tile-column", 64, 8192, 128, 2560, 0, 0, 4, 64},
    {"two-tile-columns", 128, 8192, 128, 1280, 0, 0, 8, 64},
    {"tiles-42", 448, 5120, 128, 384, 0, 0, 4, 128},
    {"rows-64-bias-path", 512, 4096, 128, 64, 0, 0, 8, 64},
    {"rows-300", 576, 5120, 128, 300, 0, 0, 3, 64},
    {"one-pass-wide", 4096, 4096, 128, 512, 0, 0, 1, 0},
    {"ws-off-8", 512, 8192, 128, 300, 8, 0, 8, 64},
    {"ws-off-4-wide", 4096, 1024, 128, 512, 4, 0, 1, 0},
    {"chunks-of-512", 2048, 5120, 128, 320, 0, 512, 8, 64, 4},
    {"chunks-off-8", 2048, 5120, 128, 320, 8, 512, 8, 64, 4},
    {"ws-exact-off-8", 512, 8192, 128, 512, 8, 0, 8, 64, 2, true},
    {"ws-32-cols-off-8", 32, 4096, 128, 512, 8, 0, 0, 0, 0, true},
};

double e4m3_value(uint8_t code) {
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  const double magnitude = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                                         : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
  return (code & 0x80) != 0 ? -magnitude : magnitude;
}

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

// Split-K and tile of every cublasLtMatmul the log gained since `from`.
struct Gemm {
  int parts;  // the log names no split for one pass
  int tile_n;
};

std::vector<Gemm> logged_gemms(const char* log, std::streamoff& from) {
  std::ifstream in(log);
  in.seekg(from);
  std::vector<Gemm> gemms;
  std::string line;
  while (std::getline(in, line)) {
    if (line.find("[Trace][cublasLtMatmul]") != std::string::npos) {
      const size_t split = line.find("numSplitsK=");
      const size_t tile = line.find("MATMUL_TILE_");
      gemms.push_back(
          {split == std::string::npos ? 1 : std::atoi(line.c_str() + split + 11),
           tile == std::string::npos ? 0 : std::atoi(line.c_str() + tile + 12)});
    }
    if (in.tellg() >= 0) from = in.tellg();
  }
  return gemms;
}

// A random weight and `rows` rows of activations; run() multiplies the first m of them.
class Weight {
 public:
  Weight(OnecatSession sess, const Case& t, int rows, std::mt19937_64& rng)
      : codes(static_cast<size_t>(t.n) * t.k),
        scales(static_cast<size_t>((t.n + kBlockN - 1) / kBlockN) *
               ((t.k + t.block_k - 1) / t.block_k)),
        x(static_cast<size_t>(rows) * t.k),
        sess_(sess),
        stream_(onecat_session_compute_stream(sess)),
        t_(t),
        ws_bytes_(static_cast<size_t>(t.ws_columns != 0 ? t.ws_columns : t.n) * t.k *
                      sizeof(__half) +
                  (t.ws_offset != 0 && !t.ws_exact ? 16 : 0)),
        d_codes_(sess, codes.size()),
        d_scales_(sess, scales.size() * 4),
        d_x_(sess, x.size() * 2),
        d_out_(sess, static_cast<size_t>(rows) * t.n * 2),
        d_ws_(sess, ws_bytes_ + 16),
        d_bias_(sess, static_cast<size_t>(t.n) * 2) {
    for (auto& c : codes) {
      c = static_cast<uint8_t>(rng());
      if ((c & 0x7F) > 0x47) c &= 0xBF;  // magnitudes up to 3.75
    }
    // Seven significant bits: code times scale is exact in FP16.
    for (auto& s : scales) s = static_cast<float>(64 + rng() % 64) / 4096.0f;
    std::normal_distribution<float> dist(0.0f, 0.5f);
    for (auto& v : x) v = __float2half_rn(dist(rng));
    DevBuf d_raw(sess, codes.size());
    MUST_OK(onecat_memcpy_h2d_async(d_raw.ptr, codes.data(), codes.size(), stream_));
    MUST_OK(onecat_memcpy_h2d_async(d_scales_.ptr, scales.data(), scales.size() * 4, stream_));
    MUST_OK(onecat_memcpy_h2d_async(d_x_.ptr, x.data(), x.size() * 2, stream_));
    MUST_OK(onecat_memset_async(d_bias_.ptr, 0, static_cast<size_t>(t.n) * 2, stream_));
    MUST_OK(onecat_moe_fp8_qpn8_prepack(d_raw.ptr, d_codes_.ptr, 1, t.n, t.k, stream_));
    MUST_OK(onecat_stream_sync(stream_));
  }

  OnecatGemmFp8Desc desc_for(int m) {
    OnecatGemmFp8Desc desc{};
    desc.input = d_x_.ptr;
    desc.weight_codes = d_codes_.ptr;
    desc.weight_scales = static_cast<decltype(desc.weight_scales)>(d_scales_.ptr);
    desc.output = d_out_.ptr;
    // Up to 256 rows only a bias keeps the call on the prefill path.
    if (m <= 256) desc.bias = static_cast<decltype(desc.bias)>(d_bias_.ptr);
    desc.workspace = static_cast<char*>(d_ws_.ptr) + t_.ws_offset;
    desc.workspace_bytes = ws_bytes_;
    desc.m = m;
    desc.n = t_.n;
    desc.k = t_.k;
    desc.block_n = kBlockN;
    desc.block_k = t_.block_k;
    desc.layout = ONECAT_LAYOUT_FP8_QPN8;
    return desc;
  }

  // False if the call failed; it is reported then.
  bool run(int m, std::vector<__half>& got) {
    got.resize(static_cast<size_t>(m) * t_.n);
    MUST_OK(onecat_memset_async(d_out_.ptr, 0xFF, got.size() * 2, stream_));
    const OnecatGemmFp8Desc desc = desc_for(m);
    const OnecatStatus status = onecat_gemm_fp8(sess_, &desc, stream_);
    if (status != ONECAT_OK) {
      std::printf("%-18s FAIL status %d: %s\n", t_.name, static_cast<int>(status),
                  onecat_last_error());
      ++g_failures;
      return false;
    }
    MUST_OK(onecat_memcpy_d2h_async(got.data(), d_out_.ptr, got.size() * 2, stream_));
    MUST_OK(onecat_stream_sync(stream_));
    return true;
  }

  // A call with the codes 8 bytes off a 16-byte boundary must fail as an invalid argument
  // and leave the output untouched.
  bool refuses_unaligned_codes() {
    std::vector<__half> got(static_cast<size_t>(t_.m) * t_.n);
    MUST_OK(onecat_memset_async(d_out_.ptr, 0xFF, got.size() * 2, stream_));
    OnecatGemmFp8Desc desc = desc_for(t_.m);
    desc.weight_codes = static_cast<const char*>(d_codes_.ptr) + 8;
    const OnecatStatus status = onecat_gemm_fp8(sess_, &desc, stream_);
    const std::string message = status == ONECAT_OK ? "" : onecat_last_error();
    MUST_OK(onecat_memcpy_d2h_async(got.data(), d_out_.ptr, got.size() * 2, stream_));
    MUST_OK(onecat_stream_sync(stream_));
    const std::vector<uint8_t> untouched(got.size() * 2, 0xFF);
    return status == ONECAT_ERR_INVALID_ARG && message.find("16-byte") != std::string::npos &&
           std::memcmp(got.data(), untouched.data(), untouched.size()) == 0;
  }

  std::vector<uint8_t> codes;
  std::vector<float> scales;
  std::vector<__half> x;

 private:
  OnecatSession sess_;
  OnecatStream stream_;
  Case t_;
  size_t ws_bytes_;
  DevBuf d_codes_, d_scales_, d_x_, d_out_, d_ws_, d_bias_;
};

// The algorithm depends on M only through ceil(M / 64): every row of a call is byte for byte
// the same row of a longer call whose M lies in the same block of 64.
void check_rows(OnecatSession sess, const Case& t, int longer, std::mt19937_64& rng) {
  Weight w(sess, t, longer, rng);
  std::vector<__half> a, b;
  if (!w.run(t.m, a) || !w.run(longer, b)) return;
  const bool ok = std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) == 0;
  std::printf("%-18s N=%-5d K=%-5d rows of M=%d in M=%d %s\n", t.name, t.n, t.k, t.m, longer,
              ok ? "identical" : "differ  FAIL");
  if (!ok) ++g_failures;
}

void run_case(OnecatSession sess, const Case& t, bool check_gemms, const char* log,
              std::streamoff& log_at, std::mt19937_64& rng) {
  Weight w(sess, t, t.m, rng);
  std::vector<__half> got;
  logged_gemms(log, log_at);  // what a failed case before this one left
  if (!w.run(t.m, got)) return;
  const std::vector<uint8_t>& codes = w.codes;
  const std::vector<float>& scales = w.scales;
  const std::vector<__half>& x = w.x;
  const int blocks_k = (t.k + t.block_k - 1) / t.block_k;

  // Four rows and every column, in FP64.
  const int rows[] = {0, 1, t.m / 2, t.m - 1};
  std::vector<double> ref;
  double sum_squares = 0.0;
  for (const int row : rows) {
    for (int col = 0; col < t.n; ++col) {
      double acc = 0.0;
      for (int p = 0; p < t.k; ++p) {
        const size_t i = static_cast<size_t>(col) * t.k + p;
        const double w = e4m3_value(codes[i]) *
                         scales[static_cast<size_t>(col / kBlockN) * blocks_k + p / t.block_k];
        acc += w * __half2float(x[static_cast<size_t>(row) * t.k + p]);
      }
      ref.push_back(acc);
      sum_squares += acc * acc;
    }
  }
  const double rms = std::sqrt(sum_squares / static_cast<double>(ref.size()));
  double worst = 0.0;
  size_t at = 0;
  for (const int row : rows) {
    for (int col = 0; col < t.n; ++col, ++at) {
      // Half an FP16 ulp of the result plus a floor relative to the RMS, twice that as margin.
      const double bound = 2.0 * (4.9e-4 * std::fabs(ref[at]) + 1e-5 * rms);
      const double error = std::fabs(
          static_cast<double>(__half2float(got[static_cast<size_t>(row) * t.n + col])) - ref[at]);
      worst = std::isnan(error) ? HUGE_VAL : std::max(worst, error / bound);
    }
  }
  const std::vector<Gemm> gemms = logged_gemms(log, log_at);
  bool gemms_ok = true;
  if (check_gemms) {
    gemms_ok = gemms.size() == static_cast<size_t>(t.gemms) && std::all_of(gemms.begin(), gemms.end(), [&](const Gemm& g) {
      return g.parts == t.parts && (t.tile_n == 0 || g.tile_n == t.tile_n);
    });
  }
  const bool ok = worst <= 1.0 && gemms_ok;
  std::printf("%-18s N=%-5d K=%-5d M=%-5d parts/tile", t.name, t.n, t.k, t.m);
  for (const Gemm& g : gemms) std::printf(" %d/%d", g.parts, g.tile_n);
  std::printf(" (expected %d x %d/%d), worst error %.2f of the bound%s\n", t.gemms, t.parts,
              t.tile_n, worst, ok ? "" : "  FAIL");
  if (!ok) ++g_failures;
}

// No shape of 80 or more tiles splits K. The row counts are the first and the last with 80 tiles
// (the next multiple where 80 has none) and twice as many.
void check_no_split_from_80_tiles(OnecatSession sess, const char* log, std::streamoff& log_at) {
  OnecatStream stream = onecat_session_compute_stream(sess);
  int calls = 0, split = 0;
  logged_gemms(log, log_at);
  for (const int n : {64, 128, 192, 256, 512, 1024, 2048, 4096}) {
    const int tiles_n = n / 64;
    const int m_80 = (80 + tiles_n - 1) / tiles_n * 64;
    for (const int k : {1024, 2048, 4096, 5120, 8192, 16384}) {
      const size_t rows = static_cast<size_t>(2 * m_80);
      const size_t weight = static_cast<size_t>(n) * k;
      DevBuf x(sess, rows * k * 2), codes(sess, weight), ws(sess, weight * 2);
      DevBuf scales(sess, static_cast<size_t>((n + 127) / 128) * (k / 128) * 4);
      DevBuf out(sess, rows * n * 2), bias(sess, static_cast<size_t>(n) * 2);
      MUST_OK(onecat_memset_async(x.ptr, 0, rows * k * 2, stream));
      MUST_OK(onecat_memset_async(codes.ptr, 0, weight, stream));
      MUST_OK(onecat_memset_async(scales.ptr, 0, static_cast<size_t>((n + 127) / 128) * (k / 128) * 4, stream));
      MUST_OK(onecat_memset_async(bias.ptr, 0, static_cast<size_t>(n) * 2, stream));
      OnecatGemmFp8Desc desc{};
      desc.input = x.ptr;
      desc.weight_codes = codes.ptr;
      desc.weight_scales = static_cast<decltype(desc.weight_scales)>(scales.ptr);
      desc.output = out.ptr;
      desc.bias = static_cast<decltype(desc.bias)>(bias.ptr);  // keeps M <= 256 on the prefill path
      desc.workspace = ws.ptr;
      desc.workspace_bytes = weight * 2;
      desc.n = n;
      desc.k = k;
      desc.block_n = kBlockN;
      desc.block_k = 128;
      desc.layout = ONECAT_LAYOUT_FP8_QPN8;
      for (const int m : {m_80 - 63, m_80, 2 * m_80}) {
        desc.m = m;
        MUST_OK(onecat_gemm_fp8(sess, &desc, stream));
        MUST_OK(onecat_stream_sync(stream));
        for (const Gemm& g : logged_gemms(log, log_at)) {
          ++calls;
          if (g.parts == 1) continue;
          ++split;
          std::printf("N=%d K=%d M=%d splits K into %d parts\n", n, k, m, g.parts);
        }
      }
    }
  }
  const bool ok = split == 0 && calls == 8 * 6 * 3;
  std::printf("%-18s %d GEMMs of 80 or more tiles, %d split%s\n", "tiles-80", calls, split, ok ? "" : "  FAIL");
  if (!ok) ++g_failures;
}

// The two-group entry with its workspace off a 16-byte boundary gives the bytes of two single
// calls on an aligned one, it takes two chunks per group where rounding the workspace up costs the
// last columns, and it refuses codes off that boundary.
void check_grouped2(OnecatSession sess, int half_n, int k, int m, bool check_gemms, const char* log,
                    std::streamoff& log_at, std::mt19937_64& rng) {
  OnecatStream stream = onecat_session_compute_stream(sess);
  const size_t group = static_cast<size_t>(half_n) * k, outs = static_cast<size_t>(m) * half_n;
  const size_t group_scales = static_cast<size_t>(half_n / kBlockN) * (k / 128);
  std::vector<uint8_t> codes(2 * group);
  for (auto& c : codes) {
    c = static_cast<uint8_t>(rng());
    if ((c & 0x7F) > 0x47) c &= 0xBF;
  }
  std::vector<float> scales(2 * group_scales);
  for (auto& s : scales) s = static_cast<float>(64 + rng() % 64) / 4096.0f;
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<__half> x(static_cast<size_t>(2 * m) * k);
  for (auto& v : x) v = __float2half_rn(dist(rng));
  DevBuf d_raw(sess, codes.size()), d_codes(sess, codes.size() + 16), d_scales(sess, scales.size() * 4);
  DevBuf d_x(sess, x.size() * 2), d_ws(sess, group * 2 + 32), d_out(sess, 2 * outs * 2);
  MUST_OK(onecat_memcpy_h2d_async(d_raw.ptr, codes.data(), codes.size(), stream));
  MUST_OK(onecat_memcpy_h2d_async(d_scales.ptr, scales.data(), scales.size() * 4, stream));
  MUST_OK(onecat_memcpy_h2d_async(d_x.ptr, x.data(), x.size() * 2, stream));
  MUST_OK(onecat_moe_fp8_qpn8_prepack(d_raw.ptr, d_codes.ptr, 2, half_n, k, stream));
  OnecatGemmFp8Desc desc{};
  desc.output = d_out.ptr;
  desc.workspace = d_ws.ptr;
  desc.workspace_bytes = group * 2 + 16;
  desc.m = m;
  desc.n = half_n;
  desc.k = k;
  desc.block_n = kBlockN;
  desc.block_k = 128;
  desc.layout = ONECAT_LAYOUT_FP8_QPN8;
  std::vector<__half> single[2] = {std::vector<__half>(outs), std::vector<__half>(outs)};
  for (int g = 0; g < 2; ++g) {
    desc.input = static_cast<const __half*>(d_x.ptr) + static_cast<size_t>(g) * m * k;
    desc.weight_codes = static_cast<const uint8_t*>(d_codes.ptr) + g * group;
    desc.weight_scales = static_cast<decltype(desc.weight_scales)>(
        static_cast<void*>(static_cast<float*>(d_scales.ptr) + g * group_scales));
    MUST_OK(onecat_gemm_fp8(sess, &desc, stream));
    MUST_OK(onecat_memcpy_d2h_async(single[g].data(), d_out.ptr, outs * 2, stream));
    MUST_OK(onecat_stream_sync(stream));
  }
  desc.input = d_x.ptr;
  desc.weight_codes = d_codes.ptr;
  desc.weight_scales = static_cast<decltype(desc.weight_scales)>(d_scales.ptr);
  desc.n = 2 * half_n;
  desc.workspace = static_cast<char*>(d_ws.ptr) + 8;
  MUST_OK(onecat_memset_async(d_out.ptr, 0xFF, 2 * outs * 2, stream));
  const OnecatStatus status = onecat_gemm_fp8_grouped2_sm70(sess, &desc, stream);
  std::vector<__half> both(2 * outs);
  MUST_OK(onecat_memcpy_d2h_async(both.data(), d_out.ptr, both.size() * 2, stream));
  MUST_OK(onecat_stream_sync(stream));
  bool same = status == ONECAT_OK;
  for (int row = 0; same && row < m; ++row) {
    for (int g = 0; g < 2; ++g) {
      same = same && std::memcmp(both.data() + static_cast<size_t>(row) * 2 * half_n + g * half_n,
                                 single[g].data() + static_cast<size_t>(row) * half_n,
                                 static_cast<size_t>(half_n) * 2) == 0;
    }
  }
  desc.workspace_bytes = group * 2;
  logged_gemms(log, log_at);
  MUST_OK(onecat_gemm_fp8_grouped2_sm70(sess, &desc, stream));
  MUST_OK(onecat_stream_sync(stream));
  const size_t chunks = logged_gemms(log, log_at).size();
  const bool cut = !check_gemms || chunks == 4;
  desc.weight_codes = static_cast<const char*>(d_codes.ptr) + 8;
  const bool refused = onecat_gemm_fp8_grouped2_sm70(sess, &desc, stream) == ONECAT_ERR_INVALID_ARG;
  MUST_OK(onecat_stream_sync(stream));
  std::printf("%-18s N=2x%d K=%d M=%d, workspace 8 bytes off: %s; no spare bytes: %zu GEMMs%s; codes 8 bytes off: %s\n",
              "grouped2", half_n, k, m, same ? "identical to two calls" : "differs or fails  FAIL", chunks,
              cut ? "" : "  FAIL", refused ? "refused" : "not refused  FAIL");
  if (!same || !cut || !refused) ++g_failures;
}

}  // namespace

int main() {
  // cuBLASLt reads these when it is first used.
  char log[] = "/tmp/onecat_cublaslt_XXXXXX";
  const int fd = mkstemp(log);
  if (fd < 0 || setenv("CUBLASLT_LOG_LEVEL", "5", 1) != 0 ||
      setenv("CUBLASLT_LOG_FILE", log, 1) != 0) {
    std::fprintf(stderr, "cannot set up the cuBLASLt log\n");
    return 1;
  }
  close(fd);
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  const bool check_gemms = info.sm_major == 7 && info.sm_minor == 0 && info.sm_count == 80;
  std::printf("Device 0: %s (SM%d%d, %d SMs)%s\n", info.name, info.sm_major, info.sm_minor,
              info.sm_count, check_gemms ? "" : ": splits and tiles are not checked");
  OnecatSession sess = nullptr;
  MUST_OK(onecat_session_create(0, &sess));
  std::mt19937_64 rng(0x5EED);
  std::streamoff log_at = 0;
  for (const Case& t : kCases) run_case(sess, t, check_gemms, log, log_at, rng);
  if (check_gemms) check_no_split_from_80_tiles(sess, log, log_at);
  check_rows(sess, {"rows-1-8", 512, 5120, 128, 1, 0, 0, 0, 0}, 8, rng);  // direct kernel
  check_rows(sess, {"rows-17-64", 512, 5120, 128, 17, 0, 0, 0, 0}, 64, rng);
  check_rows(sess, {"rows-257-320", 512, 5120, 128, 257, 0, 0, 0, 0}, 320, rng);
  check_rows(sess, {"rows-chunked", 2048, 5120, 128, 257, 8, 512, 0, 0}, 320, rng);
  check_grouped2(sess, 512, 5120, 320, check_gemms, log, log_at, rng);
  {
    const Case t{"codes-off-8", 512, 4096, 128, 512, 0, 0, 0, 0};
    Weight w(sess, t, t.m, rng);
    const bool ok = w.refuses_unaligned_codes();
    std::printf("%-18s weight codes 8 bytes off a 16-byte boundary %s\n", t.name,
                ok ? "refused" : "not refused  FAIL");
    if (!ok) ++g_failures;
  }
  MUST_OK(onecat_session_sync(sess));
  onecat_session_destroy(sess);
  std::remove(log);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp8_qpn8_prefill_splitk: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp8_qpn8_prefill_splitk: PASS (%zu cases)\n",
              sizeof(kCases) / sizeof(kCases[0]));
  return 0;
}
