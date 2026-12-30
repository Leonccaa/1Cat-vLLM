// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Load-time repack of the six-bit scale planes (`scale_format` 1 of
// onecat_moe_nvfp4_qpn_prepack): raw card-independent planes in, card layouts out.
//
// The expected bytes are built on the CPU from the FP8 scale rows (s6_host_planes.hpp,
// the layouts of kernels/moe/skinny_moe_nvfp4_s6.cuh that the decode kernels read
// bit-identically to the raster) and compared with memcmp; the codes must equal those
// of the same repack with scale_format 0. Also: calls the planes cannot take are
// rejected with ONECAT_ERR_INVALID_ARG before any byte of the destination changes.

#include "kernels/common/sm70_common.cuh"
#include "kernels/moe/skinny_moe_nvfp4_s6.cuh"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "s6_host_planes.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace s6_host;

int g_failures = 0;

#define CHECK_OK(expr)                                                       \
  do {                                                                       \
    OnecatStatus _st = (expr);                                               \
    if (_st != ONECAT_OK) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n",       \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),         \
                   onecat_last_error());                                     \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes, onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

// A failed copy is a failed test: every `false` / empty result below has been counted.
bool upload(void* dst, const std::vector<uint8_t>& src, OnecatStream s) {
  const OnecatStatus st = onecat_memcpy_h2d_async(dst, src.data(), src.size(), s);
  if (st != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] upload of %zu bytes -> status=%d err='%s'\n", src.size(),
                 static_cast<int>(st), onecat_last_error());
    ++g_failures;
  }
  return st == ONECAT_OK;
}

std::vector<uint8_t> download(const void* src, size_t bytes, OnecatStream s) {
  std::vector<uint8_t> out(bytes);
  OnecatStatus st = onecat_memcpy_d2h_async(out.data(), src, bytes, s);
  if (st == ONECAT_OK) st = onecat_stream_sync(s);
  if (st != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] download of %zu bytes -> status=%d err='%s'\n", bytes,
                 static_cast<int>(st), onecat_last_error());
    ++g_failures;
    out.clear();
  }
  return out;
}

void report(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++g_failures;
}

enum class Target { kVec4W13, kVec4W2 };

struct Case {
  const char* name;
  Target target;
  int E, N, K;  // N = rows of the tensor (W13: 2 * I), K = k_cols
};

OnecatMoeNvfp4PrepackDesc make_desc(const Case& c, const void* codes, const void* scales,
                                    void* dst_codes, void* dst_scales, int32_t format) {
  const bool w13 = c.target == Target::kVec4W13;
  OnecatMoeNvfp4PrepackDesc d{};
  d.raw_codes = codes;
  d.raw_scales = scales;
  d.dst_qcodes = dst_codes;
  d.dst_qscales = dst_scales;
  d.num_experts = c.E;
  d.n_rows = c.N;
  d.k_cols = c.K;
  d.vec4_interleaved = true;
  d.is_w13 = w13;
  d.scale_format = format;
  return d;
}

// Rows in the lane order of the W2 VEC4 raster: row tile*32+lane holds raw row
// tile*32+qpn2_col_from_lane(lane).
std::vector<uint8_t> w2_rows_in_lane_order(const std::vector<uint8_t>& raw, int E, int N,
                                           int G) {
  std::vector<uint8_t> out(raw.size());
  for (int e = 0; e < E; ++e)
    for (int row = 0; row < N; ++row) {
      const int src = (row & ~31) + onecat::sm70::qpn2_col_from_lane(row & 31);
      std::memcpy(out.data() + (static_cast<size_t>(e) * N + row) * G,
                  raw.data() + (static_cast<size_t>(e) * N + src) * G, G);
    }
  return out;
}

std::vector<uint8_t> expected_planes(const Case& c, const std::vector<uint8_t>& fp8, int G) {
  if (c.target == Target::kVec4W13) return build_w13_planes(fp8, c.E, c.N / 2, G);
  return build_w2_planes(w2_rows_in_lane_order(fp8, c.E, c.N, G), c.E, c.N, G);
}

bool run_case(OnecatSession sess, OnecatStream stream, const Case& c, uint64_t seed) {
  const int G = c.K / 16;
  Rng rng(seed);
  const size_t code_bytes = static_cast<size_t>(c.E) * c.N * (c.K / 2);
  const size_t fp8_bytes = static_cast<size_t>(c.E) * c.N * G;
  std::vector<uint8_t> codes(code_bytes);
  for (size_t i = 0; i + 8 <= codes.size(); i += 8) {
    const uint64_t v = rng.next();
    std::memcpy(codes.data() + i, &v, 8);
  }
  const std::vector<uint8_t> fp8 = make_scales(c.E, c.N, G, rng);
  const std::vector<uint8_t> raw = encode_raw_planes(fp8, c.E, c.N, G);
  const size_t plane_bytes = raw.size();

  DevBuf d_codes(sess, code_bytes), d_fp8(sess, fp8_bytes), d_raw(sess, plane_bytes);
  DevBuf ref_codes(sess, code_bytes), ref_scales(sess, fp8_bytes);
  DevBuf out_codes(sess, code_bytes), out_planes(sess, plane_bytes);
  if (!upload(d_codes.ptr, codes, stream) || !upload(d_fp8.ptr, fp8, stream) ||
      !upload(d_raw.ptr, raw, stream))
    return false;

  OnecatMoeNvfp4PrepackDesc fp8_desc =
      make_desc(c, d_codes.ptr, d_fp8.ptr, ref_codes.ptr, ref_scales.ptr, ONECAT_NVFP4_SCALES_FP8);
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&fp8_desc, stream));
  OnecatMoeNvfp4PrepackDesc s6_desc = make_desc(
      c, d_codes.ptr, d_raw.ptr, out_codes.ptr, out_planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES);
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&s6_desc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  char label[160];
  const std::vector<uint8_t> want = expected_planes(c, fp8, G);
  std::snprintf(label, sizeof label, "%s: %zu plane bytes equal the host layout", c.name,
                plane_bytes);
  report(want.size() == plane_bytes &&
             download(out_planes.ptr, plane_bytes, stream) == want,
         label);
  std::snprintf(label, sizeof label, "%s: codes equal the scale_format 0 repack", c.name);
  report(download(out_codes.ptr, code_bytes, stream) ==
             download(ref_codes.ptr, code_bytes, stream),
         label);

  // Sensitivity: one flipped raw bit must change the planes.
  std::vector<uint8_t> flipped = raw;
  flipped[plane_bytes / 2] ^= 1u;
  if (!upload(d_raw.ptr, flipped, stream)) return false;
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&s6_desc, stream));
  CHECK_OK(onecat_stream_sync(stream));
  std::snprintf(label, sizeof label, "%s: a flipped raw bit changes the planes", c.name);
  report(download(out_planes.ptr, plane_bytes, stream) != want, label);
  return true;
}

// A rejected call returns INVALID_ARG naming the problem and leaves the destination alone.
void expect_rejected(OnecatSession sess, OnecatStream stream, const char* what,
                     OnecatMoeNvfp4PrepackDesc d, const char* needle) {
  const size_t bytes = 1u << 20;
  DevBuf dst_codes(sess, bytes), dst_scales(sess, bytes);
  std::vector<uint8_t> sentinel(bytes, 0xA5);
  upload(dst_codes.ptr, sentinel, stream);
  upload(dst_scales.ptr, sentinel, stream);
  d.dst_qcodes = dst_codes.ptr;
  d.dst_qscales = dst_scales.ptr;
  const OnecatStatus st = onecat_moe_nvfp4_qpn_prepack(&d, stream);
  onecat_stream_sync(stream);
  const bool named = std::strstr(onecat_last_error(), needle) != nullptr;
  const bool untouched = download(dst_codes.ptr, bytes, stream) == sentinel &&
                         download(dst_scales.ptr, bytes, stream) == sentinel;
  report(st == ONECAT_ERR_INVALID_ARG && named && untouched, what);
}

void check_rejections(OnecatSession sess, OnecatStream stream) {
  DevBuf codes(sess, 1u << 20), scales(sess, 1u << 20);
  const Case w13{"", Target::kVec4W13, 2, 2048, 1024};
  const Case w2{"", Target::kVec4W2, 2, 1024, 256};
  const int32_t s6 = ONECAT_NVFP4_SCALES_S6_PLANES;
  OnecatMoeNvfp4PrepackDesc d = make_desc(w13, codes.ptr, scales.ptr, nullptr, nullptr, s6);
  d.scale_format = 2;
  expect_rejected(sess, stream, "unknown scale_format 2", d, "scale_format");
  d.scale_format = -1;
  expect_rejected(sess, stream, "negative scale_format", d, "scale_format");
  d = make_desc(w13, codes.ptr, scales.ptr, nullptr, nullptr, s6);
  d.k_cols = 1088;  // H % 1024 != 0: no decode kernel reads these planes
  expect_rejected(sess, stream, "W13 with H % 1024 != 0", d, "scale_format 1");
  d = make_desc(w2, codes.ptr, scales.ptr, nullptr, nullptr, s6);
  d.k_cols = 128;  // I % 256 != 0
  expect_rejected(sess, stream, "W2 with I % 256 != 0", d, "scale_format 1");
  d = make_desc(w13, codes.ptr, scales.ptr, nullptr, nullptr, s6);
  d.vec4_interleaved = false;
  expect_rejected(sess, stream, "plain QPN2 layout", d, "scale_format 1");
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) return 1;
  std::printf("Device 0: %s (sm_%d%d)\n", info.name, info.sm_major, info.sm_minor);
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  // GLM-5.3 shapes (H 4096, I 2048, G 256 / 128) and a smaller one.
  std::vector<Case> cases = {
      {"VEC4 W13 GLM", Target::kVec4W13, 3, 4096, 4096},
      {"VEC4 W2 GLM", Target::kVec4W2, 3, 4096, 2048},
      {"VEC4 W13 H1024", Target::kVec4W13, 5, 512, 1024},
      {"VEC4 W2 I256", Target::kVec4W2, 5, 1024, 256},
  };
  uint64_t seed = 1;
  for (const Case& c : cases) run_case(sess, stream, c, seed++);
  check_rejections(sess, stream);
  onecat_session_destroy(sess);
  std::printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
