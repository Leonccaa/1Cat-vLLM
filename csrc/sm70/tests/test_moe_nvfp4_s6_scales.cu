// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Six-bit scale planes (`scale_format` 1) of the V100 NVFP4 W13 and W2 decode
// kernels against the same kernels on the FP8 raster (`scale_format` 0): the
// intermediate buffer `inter_slots` (W13) and the layer `output` (W2) must be
// BYTE-identical, because the planes rebuild exactly the FP8 bytes the raster
// holds. The planes are built here on the CPU from the raster in the card layouts
// documented in kernels/moe/skinny_moe_nvfp4_s6.cuh (the prepack op that writes the same
// bytes from the codec layout is checked by test_moe_nvfp4_s6_prepack).
//
// Also checks that every call that cannot read planes rejects them with
// ONECAT_ERR_INVALID_ARG, and that the comparison is sensitive (a corrupted
// plane word changes the output).
//
//   test_moe_nvfp4_s6_scales           byte comparison + rejection checks (CTest)
//

#include "kernels/common/sm70_common.cuh"
#include "kernels/moe/skinny_moe_nvfp4_s6.cuh"
#include "s6_host_planes.hpp"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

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
  size_t bytes = 0;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s), bytes(nbytes) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                   onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
OnecatStatus upload(void* dst, const std::vector<T>& src, OnecatStream s) {
  return onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), s);
}

template <typename T>
OnecatStatus download(std::vector<T>& dst, const void* src, OnecatStream s) {
  OnecatStatus st =
      onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
  return st != ONECAT_OK ? st : onecat_stream_sync(s);
}

using namespace s6_host;

// FP8 raster of the W2 VEC4 kernel: u16 `[E][H/32 tiles][G/2][32 lanes]`, group
// 2gp in the low byte, 2gp+1 in the high byte. `rows` = `[E][H][G]` scale bytes,
// row = tile * 32 + lane.
std::vector<uint16_t> build_w2_raster(const std::vector<uint8_t>& rows, int E, int H,
                                      int G) {
  const int tiles = H / 32, G2 = G / 2;
  std::vector<uint16_t> out(static_cast<size_t>(E) * tiles * G2 * 32);
  for (int e = 0; e < E; ++e)
    for (int t = 0; t < tiles; ++t)
      for (int gp = 0; gp < G2; ++gp)
        for (int lane = 0; lane < 32; ++lane) {
          const uint8_t* row =
              rows.data() + (static_cast<size_t>(e) * H + t * 32 + lane) * G;
          out[((static_cast<size_t>(e) * tiles + t) * G2 + gp) * 32 + lane] =
              static_cast<uint16_t>(row[2 * gp] | (row[2 * gp + 1] << 8));
        }
  return out;
}

struct Shape {
  int E, H, I;
};

// Weights of one shape on the device: VEC4 codes, FP8 raster and plane scales.
struct Weights {
  Shape sh;
  int G;
  DevBuf codes, fp8, planes, gscales, x;
  std::vector<uint8_t> raw_scales;
  std::vector<uint8_t> plane_bytes;
  std::vector<half> x_host;
  Weights(OnecatSession sess, const Shape& s, size_t plane_size, int max_tokens)
      : sh(s),
        G(s.H / 16),
        codes(sess, static_cast<size_t>(s.E) * 2 * s.I * (s.H / 2)),
        fp8(sess, static_cast<size_t>(s.E) * 2 * s.I * (s.H / 16)),
        planes(sess, plane_size),
        gscales(sess, static_cast<size_t>(s.E) * sizeof(float)),
        x(sess, static_cast<size_t>(max_tokens) * s.H * sizeof(half)) {}
};

bool setup_weights(OnecatSession sess, OnecatStream stream, Weights& w,
                   uint64_t seed, int max_tokens) {
  const Shape& s = w.sh;
  Rng rng(seed);
  std::vector<uint8_t> raw_codes(static_cast<size_t>(s.E) * 2 * s.I * (s.H / 2));
  for (size_t i = 0; i + 8 <= raw_codes.size(); i += 8) {
    const uint64_t v = rng.next();
    std::memcpy(raw_codes.data() + i, &v, 8);
  }
  w.raw_scales = make_scales(s.E, 2 * s.I, w.G, rng);
  w.plane_bytes = build_w13_planes(w.raw_scales, s.E, s.I, w.G);
  const std::vector<float> gs = make_global_scales(s.E, kGlobalScaleW13, rng);
  w.x_host.resize(static_cast<size_t>(max_tokens) * s.H);
  for (auto& v : w.x_host)
    v = __float2half(static_cast<float>(static_cast<int>(rng.next() % 2001u) - 1000) *
                     0.001f);

  DevBuf d_raw_codes(sess, raw_codes.size()), d_raw_scales(sess, w.raw_scales.size());
  CHECK_OK(upload(d_raw_codes.ptr, raw_codes, stream));
  CHECK_OK(upload(d_raw_scales.ptr, w.raw_scales, stream));
  CHECK_OK(upload(w.planes.ptr, w.plane_bytes, stream));
  CHECK_OK(upload(w.gscales.ptr, gs, stream));
  CHECK_OK(upload(w.x.ptr, w.x_host, stream));
  OnecatMoeNvfp4PrepackDesc p13{d_raw_codes.ptr, d_raw_scales.ptr, w.codes.ptr,
                                w.fp8.ptr,       s.E,              2 * s.I,
                                s.H,             true,             true};
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p13, stream));
  CHECK_OK(onecat_stream_sync(stream));
  return true;
}

struct RoutingDev {
  DevBuf perm, gids, goff, inter;
  RoutingDev(OnecatSession sess, const Routing& r, int I)
      : perm(sess, r.perm.size() * 4),
        gids(sess, r.gids.size() * 4),
        goff(sess, r.goff.size() * 4),
        inter(sess, static_cast<size_t>(r.slots) * I * sizeof(half)) {}
};

OnecatMoeSkinnyNvfp4W13Desc make_desc(const Weights& w, const Routing& r,
                                      const RoutingDev& rd, int M,
                                      const void* scales, int32_t scale_format) {
  OnecatMoeSkinnyNvfp4W13Desc d{};
  d.x = w.x.ptr;
  d.w13_qcodes = w.codes.ptr;
  d.w13_qscales = scales;
  d.w13_gscales = static_cast<const float*>(w.gscales.ptr);
  d.w13_global_scale_host = 1.0f;
  d.perm = static_cast<const int32_t*>(rd.perm.ptr);
  d.gids = static_cast<const int32_t*>(rd.gids.ptr);
  d.goff = static_cast<const int32_t*>(rd.goff.ptr);
  d.inter_slots = rd.inter.ptr;
  d.num_tokens = M;
  d.num_experts = w.sh.E;
  d.hidden_size = w.sh.H;
  d.inter_size = w.sh.I;
  d.top_k = kTopK;
  d.swiglu_limit = 0.0f;
  d.vec4_interleaved = true;
  d.scale_format = scale_format;
  (void)r;
  return d;
}

bool upload_routing(const Routing& r, RoutingDev& rd, OnecatStream stream) {
  CHECK_OK(upload(rd.perm.ptr, r.perm, stream));
  CHECK_OK(upload(rd.gids.ptr, r.gids, stream));
  CHECK_OK(upload(rd.goff.ptr, r.goff, stream));
  return true;
}

bool run_w13(OnecatStream stream, const OnecatMoeSkinnyNvfp4W13Desc& d,
             std::vector<half>& out) {
  CHECK_OK(onecat_moe_skinny_nvfp4_w13_swiglu(&d, stream));
  CHECK_OK(download(out, d.inter_slots, stream));
  return true;
}

bool expect_rejected(OnecatStatus st, const char* what, const char* named = "scale_format") {
  const bool ok = st == ONECAT_ERR_INVALID_ARG &&
                  std::strstr(onecat_last_error(), named) != nullptr;
  std::printf("[%s] rejected: %s (status %d, '%s')\n", ok ? "PASS" : "FAIL", what,
              static_cast<int>(st), onecat_last_error());
  if (!ok) ++g_failures;
  return ok;
}

bool compare_shape(OnecatSession sess, OnecatStream stream, const Shape& sh,
                   const std::vector<int>& token_counts, uint64_t seed) {
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  const int max_tokens = *std::max_element(token_counts.begin(), token_counts.end());
  const size_t plane_size = static_cast<size_t>(sh.E) * (sh.I / 32) *
                            s6_w13_tile_bytes(sh.H / 16);
  // The planes take a quarter fewer bytes than the raster: 64 + 48 * G bytes per
  // 64-row tile against 64 * G.
  const size_t raster_size = static_cast<size_t>(sh.E) * sh.I * 2 * (sh.H / 16);
  if (plane_size >= raster_size) {
    std::printf("[FAIL] planes (%zu B) not smaller than the raster (%zu B)\n",
                plane_size, raster_size);
    ++g_failures;
    return false;
  }
  std::printf("shape E=%d H=%d I=%d: raster %zu B, planes %zu B per layer\n", sh.E,
              sh.H, sh.I, raster_size, plane_size);
  Weights w(sess, sh, plane_size, max_tokens);
  if (!setup_weights(sess, stream, w, seed, max_tokens)) return false;

  for (int M : token_counts) {
    Rng rng(seed + 1000u + static_cast<uint64_t>(M));
    const Routing r = make_routing(M, sh.E, rng);
    RoutingDev rd(sess, r, sh.I);
    if (!upload_routing(r, rd, stream)) return false;
    std::vector<half> ref(static_cast<size_t>(r.slots) * sh.I),
        got(ref.size());
    CHECK_OK(onecat_memset_async(rd.inter.ptr, 0x7F, rd.inter.bytes, stream));
    if (!run_w13(stream, make_desc(w, r, rd, M, w.fp8.ptr, ONECAT_NVFP4_SCALES_FP8),
                 ref))
      return false;
    CHECK_OK(onecat_memset_async(rd.inter.ptr, 0x7F, rd.inter.bytes, stream));
    if (!run_w13(stream,
                 make_desc(w, r, rd, M, w.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES),
                 got))
      return false;
    const bool same =
        std::memcmp(ref.data(), got.data(), ref.size() * sizeof(half)) == 0;
    const size_t nonzero = count_informative(ref);
    std::printf("[%s] w13 planes == raster, M=%d slots=%d groups=%zu finite nonzero=%zu/%zu\n",
                same ? "PASS" : "FAIL", M, r.slots, r.perm.empty() ? 0 : r.gids.size(),
                nonzero, ref.size());
    if (!same || nonzero * 2 < ref.size()) ++g_failures;

    if (M == 8) {
      // Sensitivity: corrupt one plane word of an active expert and the output must move.
      const int e = r.gids[0];
      const size_t tile_bytes = s6_w13_tile_bytes(sh.H / 16);
      const size_t victim = static_cast<size_t>(e) * (sh.I / 32) * tile_bytes + 64 + 5 * 4;
      std::vector<uint8_t> bad = w.plane_bytes;
      bad[victim] ^= 0x0F;
      DevBuf d_bad(sess, plane_size);
      CHECK_OK(upload(d_bad.ptr, bad, stream));
      std::vector<half> broken(ref.size());
      if (!run_w13(stream,
                   make_desc(w, r, rd, M, d_bad.ptr, ONECAT_NVFP4_SCALES_S6_PLANES),
                   broken))
        return false;
      const bool differs =
          std::memcmp(ref.data(), broken.data(), ref.size() * sizeof(half)) != 0;
      std::printf("[%s] corrupted plane word changes the output\n",
                  differs ? "PASS" : "FAIL");
      if (!differs) ++g_failures;
    }
  }
  return true;
}

// W2 weights of one shape on the device: random VEC4 codes, FP8 raster, planes.
struct W2Weights {
  Shape sh;
  int G;
  DevBuf codes, raster, planes, gscales, topk;
  std::vector<uint8_t> plane_bytes;
  std::vector<float> topk_host;
  W2Weights(OnecatSession sess, const Shape& s, int max_tokens)
      : sh(s),
        G(s.I / 16),
        codes(sess, static_cast<size_t>(s.E) * s.H * (s.I / 2)),
        raster(sess, static_cast<size_t>(s.E) * s.H * (s.I / 16)),
        planes(sess, static_cast<size_t>(s.E) * (s.H / 32) *
                         onecat::sm70::nvfp4_moe_detail::s6_w2_tile_bytes(s.I / 16)),
        gscales(sess, static_cast<size_t>(s.E) * sizeof(float)),
        topk(sess, static_cast<size_t>(max_tokens) * kTopK * sizeof(float)) {}
};

bool setup_w2_weights(OnecatStream stream, W2Weights& w, uint64_t seed, int max_tokens) {
  const Shape& s = w.sh;
  Rng rng(seed);
  std::vector<uint8_t> codes(static_cast<size_t>(s.E) * s.H * (s.I / 2));
  for (size_t i = 0; i + 8 <= codes.size(); i += 8) {
    const uint64_t v = rng.next();
    std::memcpy(codes.data() + i, &v, 8);
  }
  const std::vector<uint8_t> rows = make_scales(s.E, s.H, w.G, rng);
  const std::vector<uint16_t> raster = build_w2_raster(rows, s.E, s.H, w.G);
  w.plane_bytes = build_w2_planes(rows, s.E, s.H, w.G);
  const std::vector<float> gs = make_global_scales(s.E, kGlobalScaleW2, rng);
  w.topk_host.resize(static_cast<size_t>(max_tokens) * kTopK);
  for (auto& v : w.topk_host)
    v = 0.05f + 0.001f * static_cast<float>(rng.next() % 200u);
  CHECK_OK(upload(w.codes.ptr, codes, stream));
  CHECK_OK(upload(w.raster.ptr, raster, stream));
  CHECK_OK(upload(w.planes.ptr, w.plane_bytes, stream));
  CHECK_OK(upload(w.gscales.ptr, gs, stream));
  CHECK_OK(upload(w.topk.ptr, w.topk_host, stream));
  CHECK_OK(onecat_stream_sync(stream));
  return true;
}

// Workspace of the W2 workspace kernel for `slots` slots and `H` columns.
size_t w2_workspace_bytes(int slots, int H, int M) {
  return (static_cast<size_t>(slots) * H + static_cast<size_t>(M) * H) * sizeof(half) +
         4096;
}

OnecatMoeSkinnyNvfp4W2Desc make_w2_desc(const W2Weights& w, const RoutingDev& rd,
                                        const DevBuf& out, const DevBuf& ws, int M,
                                        const void* scales, int32_t scale_format) {
  OnecatMoeSkinnyNvfp4W2Desc d{};
  d.inter_slots = rd.inter.ptr;
  d.w2_qcodes = w.codes.ptr;
  d.w2_qscales = scales;
  d.w2_gscales = static_cast<const float*>(w.gscales.ptr);
  d.w2_global_scale_host = 1.0f;
  d.topk_weights = static_cast<const float*>(w.topk.ptr);
  d.perm = static_cast<const int32_t*>(rd.perm.ptr);
  d.gids = static_cast<const int32_t*>(rd.gids.ptr);
  d.goff = static_cast<const int32_t*>(rd.goff.ptr);
  d.output = out.ptr;
  d.workspace = ws.ptr;
  d.workspace_bytes = ws.bytes;
  d.num_tokens = M;
  d.hidden_size = w.sh.H;
  d.inter_size = w.sh.I;
  d.top_k = kTopK;
  d.num_experts = w.sh.E;
  d.vec4_packed = true;
  d.scale_format = scale_format;
  return d;
}

bool run_w2(OnecatStream stream, const OnecatMoeSkinnyNvfp4W2Desc& d, size_t out_elems,
            std::vector<half>& out) {
  CHECK_OK(onecat_memset_async(d.output, 0x7F, out_elems * sizeof(half), stream));
  CHECK_OK(onecat_moe_skinny_nvfp4_w2(&d, stream));
  out.resize(out_elems);
  CHECK_OK(download(out, d.output, stream));
  return true;
}

bool compare_w2_shape(OnecatSession sess, OnecatStream stream, const Shape& sh,
                      const std::vector<int>& token_counts, uint64_t seed) {
  using onecat::sm70::nvfp4_moe_detail::s6_w2_tile_bytes;
  const int max_tokens = *std::max_element(token_counts.begin(), token_counts.end());
  W2Weights w(sess, sh, max_tokens);
  const size_t raster_size = static_cast<size_t>(sh.E) * sh.H * (sh.I / 16);
  std::printf("w2 shape E=%d H=%d I=%d: raster %zu B, planes %zu B (%zu B per expert)\n",
              sh.E, sh.H, sh.I, raster_size, w.planes.bytes, w.planes.bytes / sh.E);
  if (w.planes.bytes >= raster_size) {
    std::printf("[FAIL] planes not smaller than the raster\n");
    ++g_failures;
    return false;
  }
  if (!setup_w2_weights(stream, w, seed, max_tokens)) return false;
  for (int M : token_counts) {
    Rng rng(seed + 2000u + static_cast<uint64_t>(M));
    const Routing r = make_routing(M, sh.E, rng);
    RoutingDev rd(sess, r, sh.I);
    if (!upload_routing(r, rd, stream)) return false;
    std::vector<half> inter(static_cast<size_t>(r.slots) * sh.I);
    for (auto& v : inter)
      v = __float2half(static_cast<float>(static_cast<int>(rng.next() % 2001u) - 1000) *
                       0.001f);
    CHECK_OK(upload(rd.inter.ptr, inter, stream));
    DevBuf ws(sess, w2_workspace_bytes(r.slots, sh.H, M));
    DevBuf out(sess, static_cast<size_t>(M) * sh.H * sizeof(half));
    const size_t elems = static_cast<size_t>(M) * sh.H;
    std::vector<half> ref, got;
    if (!run_w2(stream, make_w2_desc(w, rd, out, ws, M, w.raster.ptr, ONECAT_NVFP4_SCALES_FP8),
                elems, ref))
      return false;
    if (!run_w2(stream,
                make_w2_desc(w, rd, out, ws, M, w.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES),
                elems, got))
      return false;
    const bool same = std::memcmp(ref.data(), got.data(), elems * sizeof(half)) == 0;
    const size_t nonzero = count_informative(ref);
    std::printf("[%s] w2 planes == raster, M=%d slots=%d finite nonzero=%zu/%zu\n",
                same ? "PASS" : "FAIL", M, r.slots, nonzero, elems);
    if (!same) {
      size_t diff = 0, first = elems;
      for (size_t i = 0; i < elems; ++i)
        if (std::bit_cast<uint16_t>(ref[i]) != std::bit_cast<uint16_t>(got[i])) {
          ++diff;
          if (first == elems) first = i;
        }
      std::printf("      %zu of %zu differ, first at %zu (token %zu col %zu): %04x vs %04x\n",
                  diff, elems, first, first / sh.H, first % sh.H,
                  std::bit_cast<uint16_t>(ref[first]), std::bit_cast<uint16_t>(got[first]));
    }
    if (!same || nonzero * 2 < elems) ++g_failures;

    if (M == 8) {
      // Sensitivity: corrupt one plane word of an active expert and the output must move.
      const int e = r.gids[0];
      const size_t victim =
          static_cast<size_t>(e) * (sh.H / 32) * s6_w2_tile_bytes(w.G) + 32 + 7 * 4;
      std::vector<uint8_t> bad = w.plane_bytes;
      bad[victim] ^= 0x0F;
      DevBuf d_bad(sess, w.planes.bytes);
      CHECK_OK(upload(d_bad.ptr, bad, stream));
      std::vector<half> broken;
      if (!run_w2(stream,
                  make_w2_desc(w, rd, out, ws, M, d_bad.ptr, ONECAT_NVFP4_SCALES_S6_PLANES),
                  elems, broken))
        return false;
      const bool differs =
          std::memcmp(ref.data(), broken.data(), elems * sizeof(half)) != 0;
      std::printf("[%s] corrupted w2 plane word changes the output\n",
                  differs ? "PASS" : "FAIL");
      if (!differs) ++g_failures;
    }
  }
  return true;
}

// Every W2 call that cannot read planes rejects them: the fused M <= 8 kernel
// (I = 128), a zero workspace, QPN2 weights and an I that is no whole chunk.
void expect_w2_rejections(const OnecatMoeSkinnyNvfp4W2Desc& base, OnecatStream stream) {
  OnecatMoeSkinnyNvfp4W2Desc bad = base;
  bad.scale_format = 7;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream), "w2 unknown scale_format 7");
  bad = base;
  bad.workspace = nullptr;
  bad.workspace_bytes = 0;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream),
                  "w2 planes without workspace (generic kernel)");
  bad = base;
  bad.vec4_packed = false;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream), "w2 planes without VEC4");
  // The size is only a descriptor field: the entry rejects before any access.
  bad = base;
  bad.num_experts = 100000;  // 100000 * 397 312 B = 39.7 GB > 2^32 words
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream),
                  "w2 planes with a layer beyond the 32-bit word index");
  bad = base;
  bad.num_experts = 0;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream),
                  "w2 planes without num_experts");
  bad = base;
  bad.inter_size = 2080;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream),
                  "w2 planes with I 2080 (no whole chunks)");
  bad = base;
  bad.hidden_size = 2048;
  bad.inter_size = 128;
  bad.num_tokens = 1;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream),
                  "w2 planes on the fused M<=8 kernel (H 2048, I 128, K 8)");
  bad = base;
  bad.hidden_size = 2560;
  bad.inter_size = 160;
  bad.top_k = 10;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&bad, stream),
                  "w2 planes on the fused M<=8 kernel (H 2560, I 160, K 10)");
}

// Every call that cannot read planes rejects them.
bool check_rejections(OnecatSession sess, OnecatStream stream) {
  const Shape sh{16, 4096, 2048};
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  Weights w(sess, sh,
            static_cast<size_t>(sh.E) * (sh.I / 32) * s6_w13_tile_bytes(sh.H / 16), 8);
  Rng rng(5);
  const Routing r = make_routing(1, sh.E, rng);
  RoutingDev rd(sess, r, sh.I);
  OnecatMoeSkinnyNvfp4W13Desc d =
      make_desc(w, r, rd, 1, w.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES);
  d.vec4_interleaved = true;

  OnecatMoeSkinnyNvfp4W13Desc bad = d;
  bad.scale_format = 7;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 unknown scale_format 7");
  bad = d;
  bad.hidden_size = 2560;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 planes with H 2560 (no whole chunks per warp)");
  bad = d;
  bad.num_tokens = 513;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 planes with M 513 (prefill kernel)");
  bad = d;
  bad.vec4_interleaved = false;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 planes without VEC4");

  OnecatMoeSkinnyNvfp4W2Desc w2{};
  w2.inter_slots = rd.inter.ptr;
  w2.w2_qcodes = w.codes.ptr;
  w2.w2_qscales = w.planes.ptr;
  w2.topk_weights = static_cast<const float*>(w.gscales.ptr);
  w2.perm = static_cast<const int32_t*>(rd.perm.ptr);
  w2.gids = static_cast<const int32_t*>(rd.gids.ptr);
  w2.goff = static_cast<const int32_t*>(rd.goff.ptr);
  w2.output = w.x.ptr;
  w2.num_tokens = 1;
  w2.hidden_size = sh.H;
  w2.inter_size = sh.I;
  w2.top_k = kTopK;
  w2.num_experts = sh.E;
  w2.vec4_packed = true;
  w2.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  w2.workspace = rd.inter.ptr;
  w2.workspace_bytes = rd.inter.bytes;
  expect_w2_rejections(w2, stream);

  OnecatMoeNvfp4GroupedDesc gd{};
  gd.hidden_states = w.x.ptr;
  gd.w13_codes = w.codes.ptr;
  gd.w13_scales = w.planes.ptr;
  gd.w2_codes = w.codes.ptr;
  gd.w2_scales = w.planes.ptr;
  gd.expert_ids = static_cast<const int32_t*>(rd.perm.ptr);
  gd.expert_weights = static_cast<const float*>(w.gscales.ptr);
  gd.output = w.x.ptr;
  gd.workspace = rd.inter.ptr;
  gd.workspace_bytes = rd.inter.bytes;
  gd.num_tokens = 1;
  gd.num_experts = sh.E;
  gd.top_k = kTopK;
  gd.hidden_size = sh.H;
  // Planes need I % 256 == 0 (the GLM shape is compared in compare_grouped).
  gd.intermediate_size = 128;
  gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  gd.vec4_interleaved = true;
  gd.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  expect_rejected(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream),
                  "grouped planes with I % 256 != 0");
  gd.layout = ONECAT_LAYOUT_NVFP4_RAW;
  gd.intermediate_size = sh.I;
  expect_rejected(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream),
                  "grouped planes on the RAW layout");
  {
    // The prefill launcher is an entry of its own: planes without VEC4 (which
    // the grouped forward rejects first) must not reach a kernel that reads a
    // raster, and the all-N W13 kernel (I = 128 / 160) has no plane reader.
    // A workspace that fits the prefill: the old code ran the raster kernels on it.
    DevBuf prefill_ws(sess, size_t{256} << 20);
    gd.workspace = prefill_ws.ptr;
    gd.workspace_bytes = prefill_ws.bytes;
    gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    gd.intermediate_size = sh.I;
    gd.vec4_interleaved = false;
    expect_rejected(onecat::sm70::nvfp4_moe_detail::launch_moe_nvfp4_prefill(&gd, 0, nullptr),
                    "prefill planes without VEC4");
    gd.vec4_interleaved = true;
    gd.intermediate_size = 128;
    expect_rejected(onecat::sm70::nvfp4_moe_detail::launch_moe_nvfp4_prefill(&gd, 0, nullptr),
                    "prefill planes with I 128 (all-N W13 kernel)");
  }
  return true;
}

// Grouped forward (skinny path for small M, prefill kernels above 512 tokens) on the
// planes against the same call on the FP8 rasters: output byte-identical.
bool compare_grouped(OnecatSession sess, OnecatStream stream, const Shape& sh,
                     const std::vector<int>& token_counts, uint64_t seed) {
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  const int max_tokens = *std::max_element(token_counts.begin(), token_counts.end());
  Weights w13(sess, sh, static_cast<size_t>(sh.E) * (sh.I / 32) * s6_w13_tile_bytes(sh.H / 16),
              max_tokens);
  if (!setup_weights(sess, stream, w13, seed, max_tokens)) return false;
  W2Weights w2(sess, {sh.E, sh.H, sh.I}, max_tokens);
  if (!setup_w2_weights(stream, w2, seed + 1, max_tokens)) return false;
  DevBuf workspace(sess, size_t{384} << 20), ids(sess, static_cast<size_t>(max_tokens) * kTopK * 4);
  DevBuf out_fp8(sess, static_cast<size_t>(max_tokens) * sh.H * sizeof(half)),
      out_s6(sess, out_fp8.bytes);
  for (int M : token_counts) {
    Rng rng(seed + 2000u + static_cast<uint64_t>(M));
    const Routing r = make_routing(M, sh.E, rng);
    std::vector<int32_t> expert_ids(static_cast<size_t>(r.slots));
    for (size_t k = 0; k < r.gids.size(); ++k)
      for (int i = r.goff[k]; i < r.goff[k + 1]; ++i) expert_ids[r.perm[i]] = r.gids[k];
    CHECK_OK(upload(ids.ptr, expert_ids, stream));
    auto launch = [&](const void* s13, const void* s2, int32_t format, DevBuf& out) {
      OnecatMoeNvfp4GroupedDesc gd{};
      gd.hidden_states = w13.x.ptr;
      gd.w13_codes = w13.codes.ptr;
      gd.w13_scales = s13;
      gd.w13_gscales = static_cast<const float*>(w13.gscales.ptr);
      gd.w13_global_scale_host = 1.0f;
      gd.w2_codes = w2.codes.ptr;
      gd.w2_scales = s2;
      gd.w2_gscales = static_cast<const float*>(w2.gscales.ptr);
      gd.w2_global_scale_host = 1.0f;
      gd.expert_ids = static_cast<const int32_t*>(ids.ptr);
      gd.expert_weights = static_cast<const float*>(w2.topk.ptr);
      gd.output = out.ptr;
      gd.workspace = workspace.ptr;
      gd.workspace_bytes = workspace.bytes;
      gd.num_tokens = M;
      gd.num_experts = sh.E;
      gd.top_k = kTopK;
      gd.hidden_size = sh.H;
      gd.intermediate_size = sh.I;
      gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
      gd.vec4_interleaved = true;
      gd.activation = ONECAT_MOE_ACT_SWIGLU;
      gd.scale_format = format;
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
      return true;
    };
    auto run = [&](const void* s13, const void* s2, int32_t format, DevBuf& out,
                   std::vector<half>& host) {
      CHECK_OK(onecat_memset_async(out.ptr, 0x7F, out.bytes, stream));
      if (!launch(s13, s2, format, out)) return false;
      host.resize(static_cast<size_t>(M) * sh.H);
      CHECK_OK(download(host, out.ptr, stream));
      return true;
    };
    std::vector<half> ref, got;
    if (!run(w13.fp8.ptr, w2.raster.ptr, ONECAT_NVFP4_SCALES_FP8, out_fp8, ref) ||
        !run(w13.planes.ptr, w2.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES, out_s6, got))
      return false;
    const bool same = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(half)) == 0;
    const size_t nonzero = count_informative(ref);
    std::printf("[%s] grouped planes == raster, M=%d (%s path) finite nonzero=%zu/%zu\n",
                same ? "PASS" : "FAIL", M, M <= 512 ? "skinny" : "prefill", nonzero,
                ref.size());
    if (!same || nonzero * 2 < ref.size()) ++g_failures;
  }
  return true;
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
  // GLM shape (K_ITERS 0 instance), then a Qwen4-like shape (FP8: K_ITERS 8
  // instance; planes always take the runtime-K one).
  compare_shape(sess, stream, {288, 4096, 2048}, {1, 2, 8, 9, 64, 512}, 11);
  compare_shape(sess, stream, {64, 2048, 512}, {1, 8, 9, 64, 512}, 22);
  compare_w2_shape(sess, stream, {288, 4096, 2048}, {1, 2, 8, 9, 64, 512}, 33);
  compare_w2_shape(sess, stream, {64, 2048, 512}, {1, 8, 9, 64, 512}, 44);
  compare_grouped(sess, stream, {288, 4096, 2048}, {64, 512, 513, 1100, 2048}, 55);
  compare_grouped(sess, stream, {64, 2048, 512}, {64, 700}, 66);
  check_rejections(sess, stream);
  onecat_session_destroy(sess);
  std::printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
