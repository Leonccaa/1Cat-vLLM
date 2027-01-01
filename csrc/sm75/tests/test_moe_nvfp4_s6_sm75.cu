// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Six-bit scale planes (`scale_format` 1) of the Turing NVFP4 expert kernels
// against the same kernels on the FP8 raster (`scale_format` 0), through the
// public API only:
//   * the repack of the raw planes (the card planes, decoded on the CPU in the
//     layout of kernels/moe/moe_fp4_scales_sm75.cuh, give the raster bytes of
//     the FP8 repack and take as many bytes as the raw planes),
//   * the grouped forward from 1 to 4096 tokens (direct kernels, 16-row tiles,
//     64-row tiles, chunked workspace): the output is byte-identical,
//   * the expert-grouped decode kernels (5 to 7 tokens, large experts): groups
//     of one and of several rows, the shared expert, selections outside the
//     experts and the activation variants are byte-identical; the same call
//     served by the direct kernels (smaller workspace) reads the planes too,
//   * the skinny W13 and W2 refuse the planes (they read the FP8 raster only),
//   * a corrupted plane word changes the output (the comparison sees the
//     planes), for the decode kernels also a flipped spare bit of the fourth
//     quad in a later chunk,
//   * calls that cannot read planes are refused.

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include "kernels/moe/moe_group_decode_sm75_grid.h"
#include "tests/nvfp4_s6_test_data.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_OK(expr)                                                \
  do {                                                                \
    if ((expr) != ONECAT_OK) {                                        \
      std::fprintf(stderr, "FAIL line %d: %s: %s\n", __LINE__, #expr, \
                   onecat_last_error());                              \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)
#define CHECK_CUDA(expr)                                           \
  do {                                                             \
    if ((expr) != cudaSuccess) {                                   \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
      std::exit(1);                                                \
    }                                                              \
  } while (0)

namespace {

using s6_host::count_informative;
using s6_host::encode_raw_planes;
using s6_host::kTopK;
using s6_host::make_global_scales;
using s6_host::make_routing;
using s6_host::make_scales;
using s6_host::Rng;
using s6_host::Routing;

int g_failures = 0;
int g_checks = 0;

void report(bool ok, const char* what, const char* shape, int m) {
  ++g_checks;
  if (!ok) ++g_failures;
  if (m < 0)
    std::printf("[%s] %s %s\n", ok ? "PASS" : "FAIL", shape, what);
  else
    std::printf("[%s] %s %s M=%d\n", ok ? "PASS" : "FAIL", shape, what, m);
}

// Device buffer. The host copies go through the default stream and are followed
// by a device sync, so the library's streams see them.
struct Dev {
  void* ptr = nullptr;
  size_t bytes = 0;
  explicit Dev(size_t n) : bytes(n) {
    CHECK_CUDA(cudaMalloc(&ptr, n));
    fill(0);
  }
  ~Dev() { cudaFree(ptr); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void fill(int byte) {
    CHECK_CUDA(cudaMemset(ptr, byte, bytes));
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  template <class T>
  void up(const std::vector<T>& v) {
    CHECK_CUDA(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  template <class T>
  std::vector<T> down(size_t count) const {
    std::vector<T> v(count);
    CHECK_CUDA(
        cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

struct Shape {
  const char* name;
  int e, h, inter;
};

size_t tile_bytes(int groups) { return 32 + static_cast<size_t>(groups) * 24; }

// Card planes [E][N/32 tiles] -> FP8 raster [E][tile][G][32 lanes], the order
// of the FP8 repack.
std::vector<uint8_t> decode_card_planes(const std::vector<uint8_t>& planes,
                                        int e, int n, int groups) {
  const size_t tiles = static_cast<size_t>(e) * (n / 32);
  std::vector<uint8_t> out(tiles * groups * 32);
  for (size_t t = 0; t < tiles; ++t) {
    const uint8_t* tile = planes.data() + t * tile_bytes(groups);
    for (int g = 0; g < groups; ++g) {
      for (int lane = 0; lane < 32; ++lane) {
        const uint8_t* chunk = tile + 32 + static_cast<size_t>(g / 16) * 384;
        uint32_t words[3];
        for (int j = 0; j < 3; ++j)
          std::memcpy(&words[j], chunk + j * 128 + lane * 4, 4);
        const int in_chunk = g % 16;
        uint32_t delta = 0;
        if (in_chunk < 12) {
          delta = (words[in_chunk / 4] >> (8 * (in_chunk % 4))) & 63u;
        } else {
          for (int j = 0; j < 3; ++j)
            delta |= ((words[j] >> (8 * (in_chunk - 12) + 6)) & 3u) << (2 * j);
        }
        out[(t * groups + g) * 32 + lane] =
            static_cast<uint8_t>(tile[lane] + delta);
      }
    }
  }
  return out;
}

// One expert tensor pair in both scale formats: the FP8 raster and the card
// planes, with the codes of the FP8 repack.
struct Tensor {
  int e, n, k, groups;
  Dev codes, fp8, planes;
  std::vector<uint8_t> plane_host;

  static size_t plane_bytes(int e, int n, int k) {
    return static_cast<size_t>(e) * n * (1 + 3 * (k / 16) / 4);
  }

  Tensor(OnecatStream stream, int e_, int n_, int k_, bool is_w13, Rng& rng,
         const char* shape)
      : e(e_),
        n(n_),
        k(k_),
        groups(k_ / 16),
        codes(static_cast<size_t>(e_) * n_ * k_ / 2),
        fp8(static_cast<size_t>(e_) * n_ * (k_ / 16)),
        planes(plane_bytes(e_, n_, k_)) {
    std::vector<uint8_t> raw_codes(codes.bytes);
    for (size_t i = 0; i + 8 <= raw_codes.size(); i += 8) {
      const uint64_t v = rng.next();
      std::memcpy(raw_codes.data() + i, &v, 8);
    }
    const std::vector<uint8_t> scales = make_scales(e, n, groups, rng);
    const std::vector<uint8_t> raw_planes =
        encode_raw_planes(scales, e, n, groups);
    Dev d_codes(codes.bytes), d_scales(scales.size()),
        d_planes(raw_planes.size()), codes_again(codes.bytes);
    d_codes.up(raw_codes);
    d_scales.up(scales);
    d_planes.up(raw_planes);
    OnecatMoeNvfp4PrepackDesc d{};
    d.raw_codes = d_codes.ptr;
    d.raw_scales = d_scales.ptr;
    d.dst_qcodes = codes.ptr;
    d.dst_qscales = fp8.ptr;
    d.num_experts = e;
    d.n_rows = n;
    d.k_cols = k;
    d.vec4_interleaved = true;  // as the models set it; SM75 has one layout
    d.is_w13 = is_w13;
    d.scale_format = ONECAT_NVFP4_SCALES_FP8;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&d, stream));
    d.raw_scales = d_planes.ptr;
    d.dst_qcodes = codes_again.ptr;
    d.dst_qscales = planes.ptr;
    d.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&d, stream));
    CHECK_OK(onecat_stream_sync(stream));
    plane_host = planes.down<uint8_t>(planes.bytes);
    report(
        planes.bytes == raw_planes.size() && planes.bytes < fp8.bytes &&
            decode_card_planes(plane_host, e, n, groups) ==
                fp8.down<uint8_t>(fp8.bytes) &&
            codes_again.down<uint8_t>(codes.bytes) ==
                codes.down<uint8_t>(codes.bytes),
        is_w13 ? "repack w13 planes == raster" : "repack w2 planes == raster",
        shape, -1);
  }

  // Flips the low nibble of the first group of one lane in every tile of every
  // expert, so whatever experts a call routes to are hit.
  void corrupt(std::vector<uint8_t>& bytes) const {
    for (size_t t = 0; t < static_cast<size_t>(e) * (n / 32); ++t)
      bytes[t * tile_bytes(groups) + 32 + 5 * 4] ^= 0x0F;
  }
  // Flips bit 6 of byte 1 of word 1 of the last chunk in every tile: a spare bit
  // that carries part of the delta of group 13 of that chunk, in its fourth
  // quad.
  void corrupt_spare(std::vector<uint8_t>& bytes) const {
    const size_t word = static_cast<size_t>(groups / 16 - 1) * 3 * 32 + 32 + 5;
    for (size_t t = 0; t < static_cast<size_t>(e) * (n / 32); ++t)
      bytes[t * tile_bytes(groups) + 32 + word * 4 + 1] ^= 0x40;
  }
};

struct Weights {
  Shape sh;
  Tensor w13, w2;
  Dev gs13, gs2;
  Weights(OnecatStream stream, const Shape& s, Rng& rng)
      : sh(s),
        w13(stream, s.e, 2 * s.inter, s.h, true, rng, s.name),
        w2(stream, s.e, s.h, s.inter, false, rng, s.name),
        gs13(s.e * sizeof(float)),
        gs2(s.e * sizeof(float)) {
    gs13.up(make_global_scales(s.e, s6_host::kGlobalScaleW13, rng));
    gs2.up(make_global_scales(s.e, s6_host::kGlobalScaleW2, rng));
  }
};

std::vector<half> random_half(size_t count, Rng& rng) {
  std::vector<half> v(count);
  for (auto& x : v)
    x = __float2half(
        static_cast<float>(static_cast<int>(rng.next() % 2001u) - 1000) *
        0.001f);
  return v;
}

struct Route {
  std::vector<int32_t> ids;
  std::vector<float> wts;
  Route(int m, int e, Rng& rng) : ids(m * kTopK), wts(m * kTopK) {
    std::vector<int> pool(e);
    for (int t = 0; t < m; ++t) {
      for (int i = 0; i < e; ++i) pool[i] = i;
      for (int k = 0; k < kTopK; ++k) {
        const int pick = k + static_cast<int>(rng.next() % (e - k));
        std::swap(pool[k], pool[pick]);
        ids[t * kTopK + k] = pool[k];
        wts[t * kTopK + k] =
            0.05f + 0.001f * static_cast<float>(rng.next() % 200u);
      }
    }
  }
};

struct Grouped {
  OnecatSession sess;
  OnecatStream stream;
  const Weights& w;
  int m;
  Dev x, ids, wts, out, ws;

  Grouped(OnecatSession s, OnecatStream st, const Weights& w_, int m_,
          size_t ws_bytes, Rng& rng)
      : sess(s),
        stream(st),
        w(w_),
        m(m_),
        x(static_cast<size_t>(m_) * w_.sh.h * sizeof(half)),
        ids(static_cast<size_t>(m_) * kTopK * sizeof(int32_t)),
        wts(static_cast<size_t>(m_) * kTopK * sizeof(float)),
        out(static_cast<size_t>(m_) * w_.sh.h * sizeof(half)),
        ws(ws_bytes) {
    x.up(random_half(static_cast<size_t>(m) * w.sh.h, rng));
    const Route route(m, w.sh.e, rng);
    ids.up(route.ids);
    wts.up(route.wts);
  }

  OnecatMoeNvfp4GroupedDesc desc(const void* s13, const void* s2,
                                 int32_t format) {
    OnecatMoeNvfp4GroupedDesc d{};
    d.hidden_states = x.ptr;
    d.w13_codes = w.w13.codes.ptr;
    d.w13_scales = s13;
    d.w13_gscales = static_cast<const float*>(w.gs13.ptr);
    d.w2_codes = w.w2.codes.ptr;
    d.w2_scales = s2;
    d.w2_gscales = static_cast<const float*>(w.gs2.ptr);
    d.expert_ids = static_cast<const int32_t*>(ids.ptr);
    d.expert_weights = static_cast<const float*>(wts.ptr);
    d.output = out.ptr;
    d.workspace = ws.ptr;
    d.workspace_bytes = ws.bytes;
    d.num_tokens = m;
    d.num_experts = w.sh.e;
    d.top_k = kTopK;
    d.hidden_size = w.sh.h;
    d.intermediate_size = w.sh.inter;
    d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    d.vec4_interleaved = true;
    d.activation = ONECAT_MOE_ACT_SWIGLU;
    d.scale_format = format;
    return d;
  }

  std::vector<half> run(OnecatMoeNvfp4GroupedDesc d) {
    out.fill(0x7F);
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &d, stream));
    CHECK_OK(onecat_stream_sync(stream));
    return out.down<half>(static_cast<size_t>(m) * w.sh.h);
  }
};

bool same(const std::vector<half>& a, const std::vector<half>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(half)) == 0;
}

// Scratch that holds `m` tokens on the tile path (plan, the W13 rows and the W2
// rows of every routed slot), which is more than any other path needs.
size_t workspace_bytes(const Shape& s, int m) {
  const size_t plan = static_cast<size_t>(s.e) * 64u + 8192u;
  const size_t per_token =
      static_cast<size_t>(kTopK) * (2u * s.inter + 2u * s.h + 16u);
  return plan + per_token * static_cast<size_t>(m);
}

bool decode_path(const Shape& s, int m) {
  return onecat::sm75::moe_detail::decode_takes(m, kTopK, s.e, s.h, s.inter);
}

void expect_refused(OnecatStatus st, const char* what) {
  const bool ok = st == ONECAT_ERR_INVALID_ARG &&
                  std::strstr(onecat_last_error(), "scale_format") != nullptr;
  report(ok, what, "refused:", -1);
}

// The token counts of the grouped decode kernels with a workspace that only
// holds the W13 rows: the direct kernels serve the call and read the planes.
void direct_fallback_case(OnecatSession sess, OnecatStream stream,
                          const Weights& w, int m, Rng& rng) {
  const Shape& s = w.sh;
  Grouped call(sess, stream, w, m,
               static_cast<size_t>(m) * kTopK * s.inter * sizeof(half), rng);
  const std::vector<half> ref = call.run(
      call.desc(w.w13.fp8.ptr, w.w2.fp8.ptr, ONECAT_NVFP4_SCALES_FP8));
  const std::vector<half> got = call.run(call.desc(
      w.w13.planes.ptr, w.w2.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES));
  report(same(ref, got) && count_informative(ref) * 2 > ref.size(),
         "direct kernels at decode token counts", s.name, m);
}

// How the decode case routes: every token on its own experts, all tokens on the
// same eight (groups of one row per token), or with two selections outside the
// experts.
enum class Routes { kSpread, kHot, kStray };

// The expert-grouped decode kernels at `m` tokens; `features` adds GeGLU,
// per_expert_scale and the gated shared expert.
void decode_case(OnecatSession sess, OnecatStream stream, const Weights& w,
                 int m, Routes routes, bool features, Rng& rng) {
  const Shape& s = w.sh;
  Grouped call(sess, stream, w, m, workspace_bytes(s, m), rng);
  if (routes != Routes::kSpread) {
    std::vector<int32_t> ids = call.ids.down<int32_t>(
        static_cast<size_t>(m) * kTopK);
    if (routes == Routes::kHot) {
      for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<int32_t>(i % kTopK);
    } else {
      ids[0] = -1;
      ids[kTopK + 1] = s.e;
    }
    call.ids.up(ids);
  }
  Dev per_expert(s.e * sizeof(float));
  per_expert.up(make_global_scales(s.e, 0.5f, rng));
  Dev shared(static_cast<size_t>(m) * s.h * sizeof(half));
  shared.up(random_half(static_cast<size_t>(m) * s.h, rng));
  Dev gate(static_cast<size_t>(m) * sizeof(half));
  gate.up(random_half(static_cast<size_t>(m), rng));
  auto shaped = [&](const void* s13, const void* s2, int32_t format) {
    OnecatMoeNvfp4GroupedDesc d = call.desc(s13, s2, format);
    if (features) {
      d.activation = ONECAT_MOE_ACT_GEGLU;
      d.per_expert_scale = static_cast<const float*>(per_expert.ptr);
      d.shared_out = shared.ptr;
      d.shared_gate_logits = gate.ptr;
    }
    return d;
  };
  const char* what =
      routes == Routes::kHot
          ? (features ? "decode hot experts, geglu, shared"
                      : "decode hot experts")
          : routes == Routes::kStray ? "decode ids out of range" : "decode";
  const std::vector<half> ref =
      call.run(shaped(w.w13.fp8.ptr, w.w2.fp8.ptr, ONECAT_NVFP4_SCALES_FP8));
  const std::vector<half> got = call.run(
      shaped(w.w13.planes.ptr, w.w2.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES));
  report(same(ref, got) && count_informative(ref) * 2 > ref.size(), what,
         s.name, m);
  if (routes != Routes::kSpread) return;
  for (int half_index = 0; half_index < 2; ++half_index) {
    const Tensor& t = half_index == 0 ? w.w13 : w.w2;
    for (const bool spare : {false, true}) {
      std::vector<uint8_t> bad = t.plane_host;
      if (spare)
        t.corrupt_spare(bad);
      else
        t.corrupt(bad);
      Dev d_bad(t.planes.bytes);
      d_bad.up(bad);
      const std::vector<half> broken =
          call.run(shaped(half_index == 0 ? d_bad.ptr : w.w13.planes.ptr,
                          half_index == 0 ? w.w2.planes.ptr : d_bad.ptr,
                          ONECAT_NVFP4_SCALES_S6_PLANES));
      const char* flipped =
          half_index == 0
              ? (spare ? "decode: flipped w13 spare bit changes the output"
                       : "decode: corrupted w13 plane word changes the output")
              : (spare ? "decode: flipped w2 spare bit changes the output"
                       : "decode: corrupted w2 plane word changes the output");
      report(!same(ref, broken), flipped, s.name, m);
    }
  }
}

// `variant` 0: SwiGLU without clamp; 1: GeGLU with per_expert_scale;
// 2: SwiGLU under the clamp with a workspace for about a third of the tokens.
void grouped_case(OnecatSession sess, OnecatStream stream, const Weights& w,
                  int m, int variant, bool sensitivity, Rng& rng) {
  const Shape& s = w.sh;
  const size_t ws_bytes =
      workspace_bytes(s, variant == 2 ? std::max(8, m / 3) : m);
  Grouped call(sess, stream, w, m, ws_bytes, rng);
  Dev per_expert(s.e * sizeof(float));
  per_expert.up(make_global_scales(s.e, 0.5f, rng));
  Dev shared(static_cast<size_t>(m) * s.h * sizeof(half));
  shared.up(random_half(static_cast<size_t>(m) * s.h, rng));
  Dev gate(static_cast<size_t>(m) * sizeof(half));
  gate.up(random_half(static_cast<size_t>(m), rng));
  auto shaped = [&](const void* s13, const void* s2, int32_t format) {
    OnecatMoeNvfp4GroupedDesc d = call.desc(s13, s2, format);
    if (variant == 1) {
      d.activation = ONECAT_MOE_ACT_GEGLU;
      d.per_expert_scale = static_cast<const float*>(per_expert.ptr);
      d.shared_out = shared.ptr;
      d.shared_gate_logits = gate.ptr;
    }
    if (variant == 2) d.swiglu_limit = 0.02f;
    return d;
  };
  const std::vector<half> ref =
      call.run(shaped(w.w13.fp8.ptr, w.w2.fp8.ptr, ONECAT_NVFP4_SCALES_FP8));
  const std::vector<half> got = call.run(
      shaped(w.w13.planes.ptr, w.w2.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES));
  const char* what = variant == 0   ? "grouped swiglu"
                     : variant == 1 ? "grouped geglu, shared"
                                    : "grouped clamp chunked";
  report(same(ref, got) && count_informative(ref) * 2 > ref.size(), what,
         s.name, m);
  if (!sensitivity) return;
  for (int half_index = 0; half_index < 2; ++half_index) {
    const Tensor& t = half_index == 0 ? w.w13 : w.w2;
    std::vector<uint8_t> bad = t.plane_host;
    t.corrupt(bad);
    Dev d_bad(t.planes.bytes);
    d_bad.up(bad);
    const std::vector<half> broken =
        call.run(shaped(half_index == 0 ? d_bad.ptr : w.w13.planes.ptr,
                        half_index == 0 ? w.w2.planes.ptr : d_bad.ptr,
                        ONECAT_NVFP4_SCALES_S6_PLANES));
    report(!same(ref, broken),
           half_index == 0 ? "corrupted w13 plane word changes the output"
                           : "corrupted w2 plane word changes the output",
           s.name, m);
  }
}

// Planes need QPN2 weights and K sizes that are multiples of 256.
void rejections(OnecatSession sess, OnecatStream stream) {
  Dev a(1 << 20), b(1 << 20), c(1 << 20), d(1 << 20);
  OnecatMoeNvfp4PrepackDesc p{};
  p.raw_codes = a.ptr;
  p.raw_scales = b.ptr;
  p.dst_qcodes = c.ptr;
  p.dst_qscales = d.ptr;
  p.num_experts = 1;
  p.n_rows = 64;
  p.k_cols = 128;
  p.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  expect_refused(onecat_moe_nvfp4_qpn_prepack(&p, stream), "repack k_cols 128");
  p.k_cols = 256;
  p.scale_format = 2;
  expect_refused(onecat_moe_nvfp4_qpn_prepack(&p, stream), "repack format 2");

  OnecatMoeNvfp4GroupedDesc g{};
  g.hidden_states = a.ptr;
  g.w13_codes = a.ptr;
  g.w13_scales = b.ptr;
  g.w2_codes = a.ptr;
  g.w2_scales = b.ptr;
  g.expert_ids = static_cast<const int32_t*>(c.ptr);
  g.expert_weights = static_cast<const float*>(c.ptr);
  g.output = d.ptr;
  g.workspace = d.ptr;
  g.workspace_bytes = d.bytes;
  g.num_tokens = 1;
  g.num_experts = 8;
  g.top_k = kTopK;
  g.hidden_size = 256;
  g.intermediate_size = 256;
  g.layout = ONECAT_LAYOUT_NVFP4_RAW;
  g.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  expect_refused(onecat_moe_nvfp4_grouped_forward(sess, &g, stream),
                 "grouped RAW weights");
  g.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  g.hidden_size = 128;
  expect_refused(onecat_moe_nvfp4_grouped_forward(sess, &g, stream),
                 "grouped hidden_size 128");
  g.hidden_size = 256;
  g.intermediate_size = 128;
  expect_refused(onecat_moe_nvfp4_grouped_forward(sess, &g, stream),
                 "grouped intermediate_size 128");
  g.intermediate_size = 256;
  g.scale_format = 2;
  expect_refused(onecat_moe_nvfp4_grouped_forward(sess, &g, stream),
                 "grouped format 2");

  OnecatMoeSkinnyNvfp4W13Desc s13{};
  s13.x = a.ptr;
  s13.w13_qcodes = a.ptr;
  s13.w13_qscales = b.ptr;
  s13.perm = s13.gids = s13.goff = static_cast<const int32_t*>(c.ptr);
  s13.inter_slots = d.ptr;
  s13.num_tokens = 1;
  s13.num_experts = 8;
  s13.top_k = kTopK;
  s13.hidden_size = 256;
  s13.inter_size = 256;
  // The skinny entries read the FP8 raster only, whatever the K size.
  s13.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  expect_refused(onecat_moe_skinny_nvfp4_w13_swiglu(&s13, stream),
                 "skinny w13 planes");
  s13.scale_format = 2;
  expect_refused(onecat_moe_skinny_nvfp4_w13_swiglu(&s13, stream),
                 "skinny w13 format 2");
  OnecatMoeSkinnyNvfp4W2Desc s2{};
  s2.inter_slots = a.ptr;
  s2.w2_qcodes = a.ptr;
  s2.w2_qscales = b.ptr;
  s2.topk_weights = static_cast<const float*>(c.ptr);
  s2.perm = s2.gids = s2.goff = static_cast<const int32_t*>(c.ptr);
  s2.output = d.ptr;
  s2.num_tokens = 1;
  s2.num_experts = 8;
  s2.top_k = kTopK;
  s2.hidden_size = 256;
  s2.inter_size = 256;
  s2.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  expect_refused(onecat_moe_skinny_nvfp4_w2(&s2, stream), "skinny w2 planes");
  s2.scale_format = 2;
  expect_refused(onecat_moe_skinny_nvfp4_w2(&s2, stream), "skinny w2 format 2");
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(0, &info));
  std::printf("Device 0: %s (sm_%d%d)\n", info.name, info.sm_major,
              info.sm_minor);
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = onecat_session_compute_stream(sess);

  // Token counts around every change of the path: direct kernels below 8,
  // 16-row tiles from 8, 64-row tiles from 24 rows per expert (M >= 3 E).
  const std::vector<int> counts = {
      1,  2,  3,  4,  5,   7,   8,   9,   15,  16,   17,   31,   63,  64,
      65, 95, 96, 97, 255, 512, 863, 864, 865, 1024, 2048, 4095, 4096};
  struct Case {
    Shape sh;
    bool full;  // every token count, else the path representatives
  };
  const Case cases[] = {
      // GLM-5.3-Flash on two cards (TP2) and on one: H 4096, expert width
      // 1024 / 2048; its expert count at a small width for the 16-row tiles.
      {{"E32 H4096 I1024", 32, 4096, 1024}, true},
      {{"E288 H256 I256", 288, 256, 256}, true},
      {{"E32 H4096 I2048", 32, 4096, 2048}, false},
      // Three chunks of 16 groups, H a multiple of 256 but not of 1024.
      {{"E16 H768 I512", 16, 768, 512}, false},
      {{"E288 H4096 I1024", 288, 4096, 1024}, false},
      {{"E288 H4096 I2048", 288, 4096, 2048}, false},
      // Shapes of the expert-grouped decode kernels: hidden x intermediate at
      // their lower limit with H of three chunks, I of three and more chunks,
      // and as many experts as five tokens have slots.
      {{"E64 H2048 I1024", 64, 2048, 1024}, false},
      {{"E64 H768 I2560", 64, 768, 2560}, false},
      {{"E40 H4096 I512", 40, 4096, 512}, false},
      // Two expert groups per CTA in W13 (288 < I / 32 x groups < 432 items on
      // 72 SMs) and a single chunk of 16 groups in W2.
      {{"E40 H8192 I256", 40, 8192, 256}, false},
  };
  Rng rng(20261227);
  for (const Case& c : cases) {
    const Weights w(stream, c.sh, rng);
    const std::vector<int> ms =
        c.full ? counts : std::vector<int>{1, 7, 8, 64, 513, 1024};
    for (int m : ms) {
      const bool sens = m == 1 || m == 16 || m == 1024;
      grouped_case(sess, stream, w, m, 0, sens, rng);
    }
    grouped_case(sess, stream, w, 7, 1, false, rng);
    grouped_case(sess, stream, w, 512, 1, false, rng);
    grouped_case(sess, stream, w, 1024, 1, false, rng);
    grouped_case(sess, stream, w, 1024, 2, false, rng);
    for (int m : {5, 6, 7}) {
      if (!decode_path(c.sh, m)) continue;
      decode_case(sess, stream, w, m, Routes::kSpread, false, rng);
      decode_case(sess, stream, w, m, Routes::kHot, false, rng);
      decode_case(sess, stream, w, m, Routes::kHot, true, rng);
      decode_case(sess, stream, w, m, Routes::kStray, false, rng);
      direct_fallback_case(sess, stream, w, m, rng);
    }
  }
  rejections(sess, stream);

  onecat_session_destroy(sess);
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
