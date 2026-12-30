// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The expert-grouped NVFP4 MoE decode path (QPN2) behind
// onecat_moe_nvfp4_grouped_forward and onecat_moe_skinny_nvfp4_w13_swiglu / _w2,
// checked against an FP64 host reference computed from the RAW weights: both
// sides of every dispatch limit, the launch shapes of both kernels, expert
// groups longer than one token block, the activations, NaN under the clamp,
// the scales and the shared expert. The limits themselves are pinned as host
// values.

#include "kernels/moe/moe_group_decode_sm75_grid.h"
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
#include <vector>

#define CHECK_OK(expr)                                                  \
  do {                                                                  \
    if ((expr) != ONECAT_OK) {                                          \
      std::fprintf(stderr, "FAIL line %d: %s: %s\n", __LINE__, #expr,   \
                   onecat_last_error());                                \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)
#define CHECK_CUDA(expr)                                                \
  do {                                                                  \
    if ((expr) != cudaSuccess) {                                        \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);      \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

namespace {

constexpr double kE2M1[16] = {0,  0.5,  1,  1.5,  2,  3,  4,  6,
                              -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};

double e4m3(uint8_t b) {
  const int exp = (b >> 3) & 15, man = b & 7;
  const double mag = exp == 0 ? man * std::ldexp(1.0, -9)
                              : (1.0 + man / 8.0) * std::ldexp(1.0, exp - 7);
  return (b & 0x80) ? -mag : mag;
}

uint32_t mix(uint64_t i) {
  uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  return static_cast<uint32_t>(x >> 32);
}

double uniform(uint64_t i) { return mix(i) / 2147483648.0 - 1.0; }  // [-1, 1)

double to_half(double v) {
  return __half2float(__float2half(static_cast<float>(v)));
}

// Which W13 half is NaN for token 1: its weights in column 0 are zero and the
// token's input there is +inf, while the other half is +inf.
enum class NanIn { kNone, kGate, kUp };

struct Case {
  const char* name;
  int m, h, inter, experts, top_k;
  OnecatMoeActivation activation = ONECAT_MOE_ACT_SWIGLU;
  float limit = 0.0f;
  bool per_expert_gscales = true;
  bool per_expert_scale = false;
  bool shared = false;
  bool hot_experts = false;  // every token picks experts 0 .. top_k - 1
  NanIn nan = NanIn::kNone;
  int shared_offset = 0;  // halves the shared output is moved by
  bool stray_ids = false;  // two selections with ids outside [0, experts)
};

// Device copy that is freed with the test case.
struct Buffers {
  std::vector<void*> ptrs;
  ~Buffers() {
    for (void* p : ptrs) cudaFree(p);
  }
  void* alloc(size_t bytes) {
    void* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, bytes));
    CHECK_CUDA(cudaMemset(p, 0xFF, bytes));
    // The library's stream does not wait for the default stream.
    CHECK_CUDA(cudaDeviceSynchronize());
    ptrs.push_back(p);
    return p;
  }
  template <class T>
  void* upload(const std::vector<T>& v) {
    void* p = alloc(v.size() * sizeof(T));
    CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());
    return p;
  }
};

// RAW weights of all experts, [experts, rows, cols].
struct Weights {
  std::vector<uint8_t> codes, scales;
  Weights(int experts, int rows, int cols, uint64_t seed)
      : codes(static_cast<size_t>(experts) * rows * cols / 2),
        scales(static_cast<size_t>(experts) * rows * cols / 16) {
    for (size_t i = 0; i < codes.size(); ++i)
      codes[i] = static_cast<uint8_t>(mix(seed + i));
    // Positive E4M3 0x30..0x3F: 0.5 .. 1.875.
    for (size_t i = 0; i < scales.size(); ++i)
      scales[i] = static_cast<uint8_t>(0x30 | (mix(seed + 7777777 + i) & 15));
  }
  std::vector<double> matrix(int e, int rows, int cols, double gscale) const {
    const size_t base = static_cast<size_t>(e) * rows;
    std::vector<double> w(static_cast<size_t>(rows) * cols);
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
      for (int c = 0; c < cols; ++c) {
        const uint8_t byte = codes[(base + r) * (cols / 2) + c / 2];
        const uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 15);
        w[r * cols + c] = kE2M1[nib] *
                          e4m3(scales[(base + r) * (cols / 16) + c / 16]) *
                          gscale;
      }
    }
    return w;
  }
};

double activation(const Case& c, double g, double u) {
  if (c.activation == ONECAT_MOE_ACT_GEGLU) {
    const double inner = std::sqrt(2.0 / M_PI) * (g + 0.044715 * g * g * g);
    return 0.5 * g * (1.0 + std::tanh(inner)) * u;
  }
  if (c.limit > 0.0f) {
    g = std::min<double>(g, c.limit);
    u = std::min<double>(std::max<double>(u, -c.limit), c.limit);
  }
  return g / (1.0 + std::exp(-g)) * u;
}

enum class Entry { kGrouped, kSkinny };

const char* entry_name(Entry e) {
  return e == Entry::kGrouped ? "grouped" : "skinny";
}

// The route plan a caller of the skinny entry points hands in.
struct Plan {
  std::vector<int32_t> perm, gids, goff;
  int groups;  // capacity: min(slots, experts)
};

Plan make_plan(const std::vector<int32_t>& ids, int experts) {
  const int slots = static_cast<int>(ids.size());
  Plan p;
  p.groups = std::min(slots, experts);
  p.gids.assign(p.groups, 0);
  p.goff.assign(p.groups + 1, slots);
  int group = 0;
  for (int e = 0; e < experts; ++e) {
    const int begin = static_cast<int>(p.perm.size());
    for (int s = 0; s < slots; ++s)
      if (ids[s] == e) p.perm.push_back(s);
    if (static_cast<int>(p.perm.size()) == begin) continue;
    p.gids[group] = e;
    p.goff[group++] = begin;
  }
  return p;
}

// Which entry calls of a run carry the VEC4 flag of their descriptor.
enum class Vec4 { kOff, kGrouped, kW13, kW2 };

// Output bits of a run: the activations of the skinny W13 and the output.
struct Bits {
  std::vector<half> inter, out;
};

Bits run_case(OnecatSession sess, OnecatStream stream, const Case& c,
              Entry entry, Vec4 vec4 = Vec4::kOff, int out_shift = 0,
              bool tight_workspace = false) {
  Bits bits;
  const int slots = c.m * c.top_k;
  Weights w13(c.experts, 2 * c.inter, c.h, 1000);
  const Weights w2(c.experts, c.h, c.inter, 2000);

  std::vector<half> x(static_cast<size_t>(c.m) * c.h);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = __float2half(static_cast<float>(uniform(3000 + i) * 0.1));
  if (c.nan != NanIn::kNone) {
    x[static_cast<size_t>(c.h)] = __float2half(INFINITY);
    for (int e = 0; e < c.experts; ++e) {
      for (int r = 0; r < 2 * c.inter; ++r) {
        const bool zero = (r < c.inter) == (c.nan == NanIn::kGate);
        uint8_t& byte = w13.codes[(static_cast<size_t>(e) * 2 * c.inter + r) *
                                  (c.h / 2)];
        byte = static_cast<uint8_t>((byte & 0xF0) | (zero ? 0 : 2));  // 0, 1.0
      }
    }
  }
  // The shared expert: a finished output (grouped) or its activations and
  // weights (skinny).
  std::vector<half> shared(x.size()), gate_logits(c.m);
  std::vector<half> act(static_cast<size_t>(c.m) * c.inter);
  std::vector<half> down(static_cast<size_t>(c.h) * c.inter), gate_w(c.h);
  for (size_t i = 0; i < shared.size(); ++i)
    shared[i] = __float2half(static_cast<float>(uniform(4000 + i)));
  for (size_t i = 0; i < gate_logits.size(); ++i)
    gate_logits[i] = __float2half(static_cast<float>(uniform(5000 + i)));
  for (size_t i = 0; i < act.size(); ++i)
    act[i] = __float2half(static_cast<float>(uniform(8000 + i)));
  for (size_t i = 0; i < down.size(); ++i)
    down[i] = __float2half(static_cast<float>(uniform(9000 + i) * 0.05));
  for (size_t i = 0; i < gate_w.size(); ++i)
    gate_w[i] = __float2half(static_cast<float>(uniform(9500 + i) * 0.5));

  std::vector<int32_t> ids(slots);
  std::vector<float> wts(slots), gs13(c.experts), gs2(c.experts),
      pes(c.experts);
  for (int t = 0; t < c.m; ++t) {
    // top_k distinct experts, spread over the whole range.
    const int first =
        c.hot_experts ? 0 : static_cast<int>(mix(6000 + t) % c.experts);
    const int stride = c.hot_experts ? 1 : std::max(1, c.experts / c.top_k);
    for (int k = 0; k < c.top_k; ++k) {
      ids[t * c.top_k + k] = (first + k * stride) % c.experts;
      wts[t * c.top_k + k] = static_cast<float>(1.0 / (k + 2));
    }
  }
  if (c.stray_ids) {  // the reference leaves them out
    ids[0] = -1;
    ids[c.top_k + 1] = c.experts;
  }
  for (int e = 0; e < c.experts; ++e) {
    gs13[e] = c.per_expert_gscales ? 0.1f + 0.01f * (e % 5) : 0.12f;
    gs2[e] = c.per_expert_gscales ? 0.09f + 0.02f * (e % 3) : 0.11f;
    pes[e] = c.per_expert_scale ? 0.5f + 0.25f * (e % 4) : 1.0f;
  }

  // FP64 reference. The activation is stored as FP16, and so is every
  // expert's output before the weighted sum.
  std::vector<double> ref(x.size(), 0.0), mag(x.size(), 0.0);
  for (int e = 0; e < c.experts; ++e) {
    std::vector<double> a, b;
    for (int s = 0; s < slots; ++s) {
      if (ids[s] != e) continue;
      if (a.empty()) {
        a = w13.matrix(e, 2 * c.inter, c.h, gs13[e]);
        b = w2.matrix(e, c.h, c.inter, gs2[e]);
      }
      const half* row = &x[static_cast<size_t>(s / c.top_k) * c.h];
      std::vector<double> xd(c.h), y_act(c.inter);
      for (int k = 0; k < c.h; ++k) xd[k] = __half2float(row[k]);
      for (int i = 0; i < c.inter; ++i) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < c.h; ++k) {
          g += a[static_cast<size_t>(i) * c.h + k] * xd[k];
          u += a[static_cast<size_t>(c.inter + i) * c.h + k] * xd[k];
        }
        y_act[i] = to_half(activation(c, g, u));
      }
      const double weight =
          wts[s] * (entry == Entry::kGrouped ? pes[e] : 1.0f);
      const size_t out = static_cast<size_t>(s / c.top_k) * c.h;
      for (int o = 0; o < c.h; ++o) {
        double y = 0.0, terms = 0.0;
        for (int i = 0; i < c.inter; ++i) {
          const double term = b[static_cast<size_t>(o) * c.inter + i] * y_act[i];
          y += term;
          terms += std::fabs(term);
        }
        ref[out + o] += to_half(y) * weight;
        mag[out + o] += terms * weight;
      }
    }
  }
  if (c.shared) {
    for (int t = 0; t < c.m; ++t) {
      double logit = __half2float(gate_logits[t]);
      if (entry == Entry::kSkinny) {
        logit = 0.0;
        for (int k = 0; k < c.h; ++k)
          logit += static_cast<double>(__half2float(gate_w[k])) *
                   __half2float(x[static_cast<size_t>(t) * c.h + k]);
      }
      const double sg = 1.0 / (1.0 + std::exp(-logit));
      for (int o = 0; o < c.h; ++o) {
        const size_t i = static_cast<size_t>(t) * c.h + o;
        double y = __half2float(shared[i]), terms = std::fabs(y);
        if (entry == Entry::kSkinny) {
          y = terms = 0.0;
          for (int k = 0; k < c.inter; ++k) {
            const double term =
                static_cast<double>(__half2float(
                    down[static_cast<size_t>(o) * c.inter + k])) *
                __half2float(act[static_cast<size_t>(t) * c.inter + k]);
            y += term;
            terms += std::fabs(term);
          }
        }
        ref[i] += y * sg;
        mag[i] += terms * sg;
      }
    }
  }

  Buffers buf;
  void* d_x = buf.upload(x);
  void* codes13 = buf.upload(w13.codes);
  void* scales13 = buf.upload(w13.scales);
  void* codes2 = buf.upload(w2.codes);
  void* scales2 = buf.upload(w2.scales);
  auto pack = [&](void*& codes, void*& scales, size_t n_codes, size_t n_scales,
                  int rows, int cols, bool is_w13) {
    OnecatMoeNvfp4PrepackDesc p{};
    p.raw_codes = codes;
    p.raw_scales = scales;
    p.dst_qcodes = buf.alloc(n_codes);
    p.dst_qscales = buf.alloc(n_scales);
    p.num_experts = c.experts;
    p.n_rows = rows;
    p.k_cols = cols;
    p.is_w13 = is_w13;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p, stream));
    codes = p.dst_qcodes;
    scales = p.dst_qscales;
  };
  pack(codes13, scales13, w13.codes.size(), w13.scales.size(), 2 * c.inter,
       c.h, true);
  pack(codes2, scales2, w2.codes.size(), w2.scales.size(), c.h, c.inter,
       false);

  const float* d_gs13 =
      c.per_expert_gscales
          ? static_cast<const float*>(buf.upload(gs13))
          : nullptr;
  const float* d_gs2 = c.per_expert_gscales
                           ? static_cast<const float*>(buf.upload(gs2))
                           : nullptr;
  // `out_shift` halves off the 16-byte boundary: the grouped entry then leaves
  // the call to its other path.
  void* d_out = static_cast<half*>(
                    buf.alloc((x.size() + out_shift) * sizeof(half))) +
                out_shift;
  const size_t ws_bytes =
      static_cast<size_t>(c.experts) * 64 +
      static_cast<size_t>(slots) * (2u * c.inter + 2u * c.h + 16u) + 65536;
  void* d_ws = buf.alloc(ws_bytes);

  if (entry == Entry::kGrouped) {
    OnecatMoeNvfp4GroupedDesc d{};
    d.hidden_states = d_x;
    d.w13_codes = codes13;
    d.w13_scales = scales13;
    d.w13_gscales = d_gs13;
    d.w13_global_scale_host = gs13[0];
    d.w2_codes = codes2;
    d.w2_scales = scales2;
    d.w2_gscales = d_gs2;
    d.w2_global_scale_host = gs2[0];
    if (c.per_expert_scale)
      d.per_expert_scale = static_cast<const float*>(buf.upload(pes));
    d.expert_ids = static_cast<const int32_t*>(buf.upload(ids));
    d.expert_weights = static_cast<const float*>(buf.upload(wts));
    if (c.shared) {
      d.shared_out = buf.upload(shared);
      d.shared_gate_logits = buf.upload(gate_logits);
    }
    d.output = d_out;
    d.workspace = d_ws;
    // Tight: what main's path needs for all tokens at once, too little for the
    // expert-grouped one.
    d.workspace_bytes = tight_workspace
                            ? static_cast<size_t>(slots) * c.inter * sizeof(half)
                            : ws_bytes;
    d.num_tokens = c.m;
    d.num_experts = c.experts;
    d.top_k = c.top_k;
    d.hidden_size = c.h;
    d.intermediate_size = c.inter;
    d.swiglu_limit = c.limit;
    d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    d.activation = c.activation;
    d.vec4_interleaved = vec4 == Vec4::kGrouped;
    if (c.shared && c.shared_offset != 0) {
      std::vector<half> moved(c.shared_offset, __float2half(0.0f));
      moved.insert(moved.end(), shared.begin(), shared.end());
      d.shared_out = static_cast<half*>(buf.upload(moved)) + c.shared_offset;
    }
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &d, stream));
  } else {
    const Plan plan = make_plan(ids, c.experts);
    const auto* perm = static_cast<const int32_t*>(buf.upload(plan.perm));
    const auto* gids = static_cast<const int32_t*>(buf.upload(plan.gids));
    const auto* goff = static_cast<const int32_t*>(buf.upload(plan.goff));
    void* d_inter = buf.alloc(static_cast<size_t>(slots) * c.inter * 2);
    OnecatMoeSkinnyNvfp4W13Desc a{};
    a.x = d_x;
    a.w13_qcodes = codes13;
    a.w13_qscales = scales13;
    a.w13_gscales = d_gs13;
    a.w13_global_scale_host = gs13[0];
    a.perm = perm;
    a.gids = gids;
    a.goff = goff;
    a.inter_slots = d_inter;
    a.swiglu_limit = c.limit;
    a.num_tokens = c.m;
    a.num_experts = plan.groups;
    a.hidden_size = c.h;
    a.inter_size = c.inter;
    a.top_k = c.top_k;
    a.vec4_interleaved = vec4 == Vec4::kW13;
    CHECK_OK(onecat_moe_skinny_nvfp4_w13_swiglu(&a, stream));
    CHECK_OK(onecat_stream_sync(stream));
    bits.inter.resize(static_cast<size_t>(slots) * c.inter);
    CHECK_CUDA(cudaMemcpy(bits.inter.data(), d_inter,
                          bits.inter.size() * sizeof(half),
                          cudaMemcpyDeviceToHost));
    OnecatMoeSkinnyNvfp4W2Desc b{};
    b.inter_slots = d_inter;
    b.w2_qcodes = codes2;
    b.w2_qscales = scales2;
    b.w2_gscales = d_gs2;
    b.w2_global_scale_host = gs2[0];
    b.topk_weights = static_cast<const float*>(buf.upload(wts));
    b.perm = perm;
    b.gids = gids;
    b.goff = goff;
    if (c.shared) {
      b.hidden_x = d_x;
      b.shared_act = buf.upload(act);
      b.shared_down_w = buf.upload(down);
      b.shared_gate_w = buf.upload(gate_w);
    }
    b.output = d_out;
    b.workspace = d_ws;
    b.workspace_bytes = ws_bytes;
    b.num_tokens = c.m;
    b.hidden_size = c.h;
    b.inter_size = c.inter;
    b.top_k = c.top_k;
    b.num_experts = plan.groups;
    b.vec4_packed = vec4 == Vec4::kW2;
    CHECK_OK(onecat_moe_skinny_nvfp4_w2(&b, stream));
  }
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<half> got(x.size());
  CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half),
                        cudaMemcpyDeviceToHost));

  double worst = 0.0;
  size_t nans = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = __half2float(got[i]);
    if (std::isnan(ref[i])) {
      ++nans;
      if (std::isnan(g)) continue;
    }
    // Rounding of the FP16 output, plus 2^-10 of the summed |W2 * activation|:
    // an activation may round to the neighbouring FP16 value (FP32 vs FP64
    // accumulation), and cancellation makes that large against the result.
    const double bound = std::ldexp(std::fabs(ref[i]), -10) +
                         std::ldexp(mag[i], -10) + 1e-4;
    const double err = std::fabs(g - ref[i]) / bound;
    if (std::isnan(ref[i]) || !std::isfinite(g) || err > 1.0) {
      std::fprintf(stderr, "FAIL %s %s: idx %zu got %.6f ref %.6f bound %.6f\n",
                   c.name, entry_name(entry), i, g, ref[i], bound);
      std::exit(1);
    }
    worst = std::max(worst, err);
  }
  if ((nans != 0) != (c.nan != NanIn::kNone)) {
    std::fprintf(stderr, "FAIL %s: %zu NaN values in the reference\n", c.name,
                 nans);
    std::exit(1);
  }
  std::printf(
      "[PASS] %-28s %-7s M=%-3d K=%-2d E=%-4d H=%-4d I=%-4d err/bound %.3f\n",
      c.name, entry_name(entry), c.m, c.top_k, c.experts, c.h, c.inter, worst);
  bits.out = got;
  return bits;
}

// The expert-grouped paths take a call whether its VEC4 flag is set or not. The
// kernels of the other path round differently, so bit-identical results show
// that a flagged call runs the same kernels as the unflagged one.
void check_vec4(OnecatSession sess, OnecatStream stream, const Case& few,
                const Case& many) {
  auto same = [](const char* name, const std::vector<half>& a,
                 const std::vector<half>& b, const char* what) {
    if (a.size() != b.size() ||
        std::memcmp(a.data(), b.data(), a.size() * sizeof(half)) != 0) {
      std::fprintf(stderr, "FAIL %s: the VEC4 flag changes the %s bits\n", name,
                   what);
      std::exit(1);
    }
    std::printf("[PASS] %-28s VEC4 flag, %s bit-identical\n", name, what);
  };
  same(few.name, run_case(sess, stream, few, Entry::kGrouped).out,
       run_case(sess, stream, few, Entry::kGrouped, Vec4::kGrouped).out,
       "grouped output");
  const Bits skinny = run_case(sess, stream, many, Entry::kSkinny);
  same(many.name, skinny.inter,
       run_case(sess, stream, many, Entry::kSkinny, Vec4::kW13).inter,
       "skinny W13");
  same(many.name, skinny.out,
       run_case(sess, stream, many, Entry::kSkinny, Vec4::kW2).out,
       "skinny W2");
}

// Which calls of the grouped forward run which kernels, seen in the bits. A
// call whose output is off the 16-byte boundary or whose workspace is too small
// for the expert-grouped layout takes main's kernels. From 8 tokens on an
// aligned call has to give the same bytes (main's kernels, so a prefill chunk of
// any size computes a token the same way), and so does every token count among
// the same first tokens. 5 to 7 tokens run the new kernels, which round
// differently, and compute a token the same way among themselves.
void check_token_counts(OnecatSession sess, OnecatStream stream) {
  auto run = [&](int m, int shift, bool tight_workspace = false) {
    // Large experts: 5 tokens up are taken by size as well.
    const Case c{"token counts", m, 2048, 960, 128, 8};
    return run_case(sess, stream, c, Entry::kGrouped, Vec4::kOff, shift,
                    tight_workspace)
        .out;
  };
  auto fail = [](const char* what, int m) {
    std::fprintf(stderr, "FAIL token counts: %s at M=%d\n", what, m);
    std::exit(1);
  };
  auto first_rows_equal = [](const std::vector<half>& a,
                             const std::vector<half>& b) {
    return std::memcmp(a.data(), b.data(),
                       std::min(a.size(), b.size()) * sizeof(half)) == 0;
  };
  std::vector<half> at8;
  for (const int m : {8, 9, 16}) {
    const std::vector<half> out = run(m, 0);
    if (!first_rows_equal(out, run(m, 2))) fail("not main's kernels", m);
    if (m == 8) at8 = out;
    if (!first_rows_equal(at8, out)) fail("rows differ from M=8", m);
  }
  std::vector<half> at5;
  for (const int m : {5, 6, 7}) {
    const std::vector<half> out = run(m, 0);
    if (first_rows_equal(out, run(m, 2))) fail("not the new kernels", m);
    if (m == 5) at5 = out;
    if (!first_rows_equal(at5, out)) fail("rows differ from M=5", m);
    if (!first_rows_equal(run(m, 0, true), run(m, 2)))
      fail("a tight workspace does not give main's kernels", m);
  }
  std::printf("[PASS] token counts: 8, 9, 16 are main's bytes, 5 to 7 agree\n");
}

// The dispatch limits and launch shapes as values: the card cases above give
// the same result on both sides of a limit.
void check_rules() {
  namespace md = onecat::sm75::moe_detail;
  auto expect = [](bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL rule: %s\n", what);
      std::exit(1);
    }
  };
  expect(!md::decode_takes(4, 8, 288, 4096, 1024), "4 tokens are not taken");
  expect(md::decode_takes(5, 8, 288, 4096, 1024), "5 tokens");
  expect(md::decode_takes(7, 8, 288, 2048, 960), "7 tokens, 15 * 2^17");
  expect(!md::decode_takes(7, 8, 288, 2048, 928), "7 tokens, small expert");
  expect(!md::decode_takes(8, 8, 288, 4096, 1024), "8 tokens");
  expect(!md::decode_takes(16, 8, 288, 4096, 1024), "16 tokens");
  expect(md::decode_takes(5, 8, 40, 2048, 960), "slots == experts");
  expect(!md::decode_takes(5, 8, 39, 2048, 960), "more slots than experts");
  expect(!md::decode_takes(5, 8, 288, 2064, 960), "hidden not 32-aligned");
  expect(!md::decode_takes(5, 8, 288, 2048, 976), "inter not 32-aligned");
  expect(!md::decode_takes(5, 8, 288, 20480, 96), "inter below 128");
  expect(md::decode_takes(5, 8, 288, 16384, 128), "inter 128");
  expect(!md::skinny_decode_takes(15, 8, 288, 2048, 128), "skinny, 15 tokens");
  expect(md::skinny_decode_takes(16, 8, 288, 2048, 128), "skinny, 16 tokens");
  expect(md::skinny_decode_takes(64, 8, 512, 2048, 128), "skinny, 64 tokens");
  expect(!md::skinny_decode_takes(65, 2, 512, 2048, 128), "skinny, 65 tokens");
  expect(md::skinny_decode_takes(16, 8, 128, 2048, 128), "skinny, slots full");
  expect(!md::skinny_decode_takes(16, 8, 127, 2048, 128), "skinny, over");
  expect(md::skinny_decode_takes(16, 8, 256, 2048, 224), "skinny, small");
  expect(!md::skinny_decode_takes(16, 8, 256, 2048, 256), "skinny, 2^19");
  expect(!md::skinny_decode_takes(16, 8, 256, 144, 64), "skinny, hidden");
  expect(!md::skinny_decode_takes(16, 8, 256, 128, 48), "skinny, inter");
  // RTX 8000: 72 SMs.
  const md::GroupDecodeDims pair{5, 2, 10, 2048, 960};
  expect(md::decode_w13_launch(pair, 72).items_per_cta == 2, "W13 pairs");
  const md::GroupDecodeDims strip{5, 6, 30, 2048, 960};
  expect(md::decode_w2_launch(strip, 16, 72).items_per_cta == 2, "W2 pairs");
  const md::GroupDecodeDims wave{16, 8, 72, 128, 128};
  expect(md::decode_w13_launch(wave, 72).ctas_per_sm == 4, "one narrow wave");
  const md::GroupDecodeDims wide{16, 8, 128, 128, 256};
  expect(md::decode_w13_launch(wide, 72).ctas_per_sm == 3, "wide W13");
  std::printf("[PASS] dispatch rules\n");
}

}  // namespace

int main() {
  check_rules();
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));

  constexpr auto kSwi = ONECAT_MOE_ACT_SWIGLU;
  constexpr auto kGel = ONECAT_MOE_ACT_GEGLU;
  const Case cases[] = {
      // name              M    H    I    E  K
      // Grouped: 5 to 7 tokens with large experts.
      {"below 5 tokens", 4, 2048, 960, 64, 8},
      {"5 tokens", 5, 2048, 960, 64, 8},
      {"7 tokens", 7, 2048, 960, 64, 8},
      {"8 tokens", 8, 2048, 960, 64, 8},
      {"7 tokens, small expert", 7, 2048, 928, 64, 8},
      {"slots == experts, 5", 5, 2048, 960, 40, 8},
      {"one slot too many, 5", 5, 2048, 960, 39, 8},
      {"two W13 items per CTA", 5, 2048, 960, 64, 2},
      {"two W2 items per CTA", 5, 2048, 960, 64, 6},
      {"strip remainder", 6, 2016, 992, 64, 3},
      {"GLM hidden", 5, 4096, 480, 64, 4},
      {"many experts", 5, 2048, 960, 600, 8},
      {"top_k 10", 5, 2048, 960, 64, 10},
      {"host gscale", 6, 2048, 960, 64, 4, kSwi, 0.0f, false},
      {"swiglu clamp", 6, 2048, 960, 64, 4, kSwi, 0.3f},
      {"geglu, expert scales", 5, 2048, 960, 64, 4, kGel, 0.3f, true, true},
      {"shared expert", 5, 2048, 960, 64, 4, kSwi, 0.0f, true, false, true},
      {"shared, 7 tokens", 7, 2048, 960, 64, 3, kSwi, 0.0f, true, false, true},
      // Not 16-byte aligned: the grouped entry leaves it to its other path.
      {"shared at 4 bytes", 5, 2048, 960, 64, 4, kSwi, 0.0f, true, false, true,
       false, NanIn::kNone, 2},
      {"ids out of range", 5, 2048, 960, 64, 4, kSwi, 0.0f, true, false, false,
       false, NanIn::kNone, 0, true},
      {"ids out of range, scales", 5, 2048, 960, 64, 4, kSwi, 0.0f, true, true,
       false, false, NanIn::kNone, 0, true},
      {"NaN in gate, clamped", 5, 2048, 960, 64, 4, kSwi, 0.3f, true, false, false, false, NanIn::kGate},
      {"NaN in up, clamped", 5, 2048, 960, 64, 4, kSwi, 0.3f, true, false, false, false, NanIn::kUp},
      // Skinny: 16 to 64 tokens with small experts.
      {"15 tokens", 15, 128, 64, 128, 8},
      {"slots == experts", 16, 128, 64, 128, 8},
      {"one slot too many", 16, 128, 64, 127, 8},
      {"wide W13", 16, 128, 256, 128, 8},
      {"groups of two blocks", 16, 160, 96, 32, 2, kSwi, 0.0f, true, false, false, true},
      {"groups of 8, 8 and 1", 17, 128, 64, 34, 2, kSwi, 0.0f, true, false, false, true},
      {"32 tokens, long groups", 32, 128, 64, 64, 2, kSwi, 0.0f, true, false, false, true},
      {"64 tokens", 64, 160, 96, 128, 2},
      {"2^19 weights", 16, 2048, 256, 128, 8},
      {"clamp, 16 tokens", 16, 192, 128, 128, 8, kSwi, 0.3f},
      {"host gscale, 16 tokens", 16, 192, 128, 64, 4, kSwi, 0.0f, false},
      {"expert scales, 16", 16, 192, 128, 64, 4, kSwi, 0.0f, true, true},
      {"shared, 16 tokens", 16, 160, 96, 64, 3, kSwi, 0.0f, true, false, true},
      {"strip rest, 17 tokens", 17, 160, 96, 64, 3},
      {"one tile", 16, 32, 32, 32, 2},
      {"NaN, 16 tokens", 16, 192, 128, 64, 4, kSwi, 0.3f, true, false, false, false, NanIn::kGate},
  };
  int passed = 0;
  for (const Case& c : cases) {
    for (const Entry entry : {Entry::kGrouped, Entry::kSkinny}) {
      // The skinny entries have no GeGLU and take the plan of their caller.
      if (entry == Entry::kSkinny && (c.activation == kGel || c.stray_ids))
        continue;
      run_case(sess, stream, c, entry);
      ++passed;
    }
  }
  check_token_counts(sess, stream);
  // The second call of each pair: one skinny shape per W13 instance.
  check_vec4(sess, stream, {"5 tokens", 5, 2048, 960, 64, 8},
             {"slots == experts", 16, 128, 64, 128, 8});
  check_vec4(sess, stream, {"two W13 items per CTA", 5, 2048, 960, 64, 2},
             {"wide W13", 16, 128, 256, 128, 8});
  std::printf("ALL PASSED (%d cases)\n", passed);

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
