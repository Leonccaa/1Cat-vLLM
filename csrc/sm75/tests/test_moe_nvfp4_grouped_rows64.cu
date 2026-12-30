// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_moe_nvfp4_grouped_forward on the tensor core path (M >= 8), checked
// against an FP64 host reference computed from the RAW weights: both weight
// layouts (QPN2 takes the 64-row kernels from 24 rows per expert on, and below
// that once their W13 and W2 grids both have two CTAs per SM), tile fillings
// around the 64-row tile and both dispatch limits, column counts that
// end inside a 64-wide K stage or a 256-wide W2 output strip, the activations,
// NaN in gate or up under the clamp, the scales (also negative, subnormal and
// zero ones) and the chunked workspace.
// The same rows must also come out byte for byte whatever the prefill chunk
// size, on both sides of the dispatch limits.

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

// Rows per expert from which QPN2 takes the 64-row kernels.
constexpr int kRows64Limit = 24;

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
  OnecatMoeActivation activation;
  float limit;
  bool per_expert_gscales;
  bool per_expert_scale;
  bool shared;
  bool one_expert;    // every slot routed to expert 0 (and 1, ...): full tiles
  int chunk_tokens;   // 0 = the whole batch fits the workspace
  NanIn nan = NanIn::kNone;
  bool signed_scales = false;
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
  Weights(int experts, int rows, int cols, uint64_t seed,
          bool signed_scales = false)
      : codes(static_cast<size_t>(experts) * rows * cols / 2),
        scales(static_cast<size_t>(experts) * rows * cols / 16) {
    for (size_t i = 0; i < codes.size(); ++i)
      codes[i] = static_cast<uint8_t>(mix(seed + i));
    // Positive E4M3 0x30..0x3F: 0.5 .. 1.875. Signed: both signs, the even ones
    // with every magnitude below 2 (also subnormals and zero), the odd ones with
    // magnitudes below 2^-5 or 2 .. 7.5.
    for (size_t i = 0; i < scales.size(); ++i) {
      const uint32_t v = mix(seed + 7777777 + i);
      const uint32_t mask = (i & 1) ? 0xCF : 0xBF;
      scales[i] = static_cast<uint8_t>(signed_scales ? v & mask
                                                     : 0x30 | (v & 15));
    }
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

// Replaces the RAW codes and scales by the library's QPN2 layout.
void prepack_qpn2(Buffers& buf, OnecatStream stream, void*& codes,
                  void*& scales, size_t n_codes, size_t n_scales, int experts,
                  int rows, int cols, bool is_w13) {
  OnecatMoeNvfp4PrepackDesc p{};
  p.raw_codes = codes;
  p.raw_scales = scales;
  p.dst_qcodes = buf.alloc(n_codes);
  p.dst_qscales = buf.alloc(n_scales);
  p.num_experts = experts;
  p.n_rows = rows;
  p.k_cols = cols;
  p.is_w13 = is_w13;
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p, stream));
  codes = p.dst_qcodes;
  scales = p.dst_qscales;
}

void run_case(OnecatSession sess, OnecatStream stream, const Case& c,
              OnecatQuantLayout layout) {
  const int slots = c.m * c.top_k;
  Weights w13(c.experts, 2 * c.inter, c.h, 1000, c.signed_scales);
  const Weights w2(c.experts, c.h, c.inter, 2000, c.signed_scales);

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
  std::vector<half> shared(x.size()), gate(c.m);
  for (size_t i = 0; i < shared.size(); ++i)
    shared[i] = __float2half(static_cast<float>(uniform(4000 + i)));
  for (size_t i = 0; i < gate.size(); ++i)
    gate[i] = __float2half(static_cast<float>(uniform(5000 + i)));

  std::vector<int32_t> ids(slots);
  std::vector<float> wts(slots), gs13(c.experts), gs2(c.experts),
      pes(c.experts);
  for (int t = 0; t < c.m; ++t) {
    const int first = c.one_expert ? 0 : static_cast<int>(mix(6000 + t) % c.experts);
    for (int k = 0; k < c.top_k; ++k) {
      ids[t * c.top_k + k] = (first + k) % c.experts;
      wts[t * c.top_k + k] = static_cast<float>(1.0 / (k + 2));
    }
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
      std::vector<double> xd(c.h), act(c.inter);
      for (int k = 0; k < c.h; ++k) xd[k] = __half2float(row[k]);
      for (int i = 0; i < c.inter; ++i) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < c.h; ++k) {
          g += a[static_cast<size_t>(i) * c.h + k] * xd[k];
          u += a[static_cast<size_t>(c.inter + i) * c.h + k] * xd[k];
        }
        act[i] = to_half(activation(c, g, u));
      }
      const size_t out = static_cast<size_t>(s / c.top_k) * c.h;
      for (int o = 0; o < c.h; ++o) {
        double y = 0.0, terms = 0.0;
        for (int i = 0; i < c.inter; ++i) {
          const double term = b[static_cast<size_t>(o) * c.inter + i] * act[i];
          y += term;
          terms += std::fabs(term);
        }
        ref[out + o] += to_half(y) * wts[s] * pes[e];
        mag[out + o] += terms * wts[s] * pes[e];
      }
    }
  }
  if (c.shared) {
    for (int t = 0; t < c.m; ++t) {
      const double sg = 1.0 / (1.0 + std::exp(-__half2float(gate[t])));
      for (int o = 0; o < c.h; ++o) {
        const size_t i = static_cast<size_t>(t) * c.h + o;
        const double add = __half2float(shared[i]) * sg;
        ref[i] += add;
        mag[i] += std::fabs(add);
      }
    }
  }

  Buffers buf;
  void* d_x = buf.upload(x);
  void* codes13 = buf.upload(w13.codes);
  void* scales13 = buf.upload(w13.scales);
  void* codes2 = buf.upload(w2.codes);
  void* scales2 = buf.upload(w2.scales);
  if (layout == ONECAT_LAYOUT_NVFP4_QPN2) {
    prepack_qpn2(buf, stream, codes13, scales13, w13.codes.size(),
                 w13.scales.size(), c.experts, 2 * c.inter, c.h, true);
    prepack_qpn2(buf, stream, codes2, scales2, w2.codes.size(),
                 w2.scales.size(), c.experts, c.h, c.inter, false);
  }

  const size_t meta = static_cast<size_t>(c.experts) * 64 + 16384;
  const size_t per_token =
      static_cast<size_t>(c.top_k) * (2u * c.inter + 2u * c.h + 16u);
  const int ws_tokens = c.chunk_tokens > 0 ? c.chunk_tokens : c.m;

  OnecatMoeNvfp4GroupedDesc d{};
  d.hidden_states = d_x;
  d.w13_codes = codes13;
  d.w13_scales = scales13;
  d.w13_global_scale_host = gs13[0];
  d.w2_codes = codes2;
  d.w2_scales = scales2;
  d.w2_global_scale_host = gs2[0];
  if (c.per_expert_gscales) {
    d.w13_gscales = static_cast<const float*>(buf.upload(gs13));
    d.w2_gscales = static_cast<const float*>(buf.upload(gs2));
  }
  if (c.per_expert_scale)
    d.per_expert_scale = static_cast<const float*>(buf.upload(pes));
  d.expert_ids = static_cast<const int32_t*>(buf.upload(ids));
  d.expert_weights = static_cast<const float*>(buf.upload(wts));
  if (c.shared) {
    d.shared_out = buf.upload(shared);
    d.shared_gate_logits = buf.upload(gate);
  }
  d.output = buf.alloc(x.size() * sizeof(half));
  d.workspace_bytes = meta + per_token * ws_tokens + 8192;
  d.workspace = buf.alloc(d.workspace_bytes);
  d.num_tokens = c.m;
  d.num_experts = c.experts;
  d.top_k = c.top_k;
  d.hidden_size = c.h;
  d.intermediate_size = c.inter;
  d.swiglu_limit = c.limit;
  d.layout = layout;
  d.activation = c.activation;
  CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &d, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<half> got(x.size());
  CHECK_CUDA(cudaMemcpy(got.data(), d.output, got.size() * sizeof(half),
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
    const double bound = std::ldexp(std::fabs(ref[i]), -11) +
                         std::ldexp(mag[i], -10) + 1e-4;
    const double err = std::fabs(g - ref[i]) / bound;
    if (std::isnan(ref[i]) || !std::isfinite(g) || err > 1.0) {
      std::fprintf(stderr, "FAIL %s %s: idx %zu got %.6f ref %.6f bound %.6f\n",
                   c.name,
                   layout == ONECAT_LAYOUT_NVFP4_RAW ? "RAW" : "QPN2", i, g,
                   ref[i], bound);
      std::exit(1);
    }
    worst = std::max(worst, err);
  }
  if ((nans != 0) != (c.nan != NanIn::kNone)) {
    std::fprintf(stderr, "FAIL %s: %zu NaN values in the reference\n", c.name,
                 nans);
    std::exit(1);
  }
  std::printf("[PASS] %-28s %-4s M=%-4d H=%-4d I=%-4d max err/bound %.3f\n",
              c.name, layout == ONECAT_LAYOUT_NVFP4_RAW ? "RAW" : "QPN2", c.m,
              c.h, c.inter, worst);
}

// The prefill chunk sizes of the model runner. Every one of them must give the
// first rows of the largest one byte for byte.
constexpr int kChunkSizes[] = {4096, 16, 112, 512, 1024, 2032};

bool run_chunk_sizes(OnecatSession sess, OnecatStream stream, int h, int inter,
                     int experts, bool signed_scales = false) {
  constexpr int kTopK = 8;
  const int rows = kChunkSizes[0];
  Weights w13(experts, 2 * inter, h, 1000, signed_scales);
  Weights w2(experts, h, inter, 2000, signed_scales);

  std::vector<half> x(static_cast<size_t>(rows) * h);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = __float2half(static_cast<float>(uniform(3000 + i) * 0.1));
  std::vector<int32_t> ids(static_cast<size_t>(rows) * kTopK);
  std::vector<float> wts(ids.size());
  for (int t = 0; t < rows; ++t) {
    const int first = static_cast<int>(mix(6000 + t) % experts);
    for (int k = 0; k < kTopK; ++k) {
      ids[t * kTopK + k] = (first + k) % experts;
      wts[t * kTopK + k] = static_cast<float>(1.0 / (k + 2));
    }
  }

  Buffers buf;
  void* codes13 = buf.upload(w13.codes);
  void* scales13 = buf.upload(w13.scales);
  void* codes2 = buf.upload(w2.codes);
  void* scales2 = buf.upload(w2.scales);
  prepack_qpn2(buf, stream, codes13, scales13, w13.codes.size(),
               w13.scales.size(), experts, 2 * inter, h, true);
  prepack_qpn2(buf, stream, codes2, scales2, w2.codes.size(), w2.scales.size(),
               experts, h, inter, false);

  const size_t meta = static_cast<size_t>(experts) * 64 + 16384;
  const size_t per_token =
      static_cast<size_t>(kTopK) * (2u * inter + 2u * h + 16u);

  OnecatMoeNvfp4GroupedDesc d{};
  d.hidden_states = buf.upload(x);
  d.w13_codes = codes13;
  d.w13_scales = scales13;
  d.w13_global_scale_host = 0.12f;
  d.w2_codes = codes2;
  d.w2_scales = scales2;
  d.w2_global_scale_host = 0.11f;
  d.expert_ids = static_cast<const int32_t*>(buf.upload(ids));
  d.expert_weights = static_cast<const float*>(buf.upload(wts));
  d.output = buf.alloc(x.size() * sizeof(half));
  d.workspace_bytes = meta + per_token * rows + 8192;
  d.workspace = buf.alloc(d.workspace_bytes);
  d.num_experts = experts;
  d.top_k = kTopK;
  d.hidden_size = h;
  d.intermediate_size = inter;
  d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  d.activation = ONECAT_MOE_ACT_SWIGLU;

  bool equal = true;
  std::vector<half> largest(x.size());
  for (const int m : kChunkSizes) {
    d.num_tokens = m;
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &d, stream));
    CHECK_OK(onecat_stream_sync(stream));
    std::vector<half> got(static_cast<size_t>(m) * h);
    CHECK_CUDA(cudaMemcpy(got.data(), d.output, got.size() * sizeof(half),
                          cudaMemcpyDeviceToHost));
    if (m == rows) {
      largest = got;
      continue;
    }
    size_t differing = 0;
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      if (std::memcmp(&got[i], &largest[i], sizeof(half)) == 0) continue;
      ++differing;
      worst = std::max<double>(
          worst, std::fabs(__half2float(got[i]) - __half2float(largest[i])));
    }
    std::printf("[%s] chunk of %-4d E=%-3d H=%-4d I=%-4d %zu of %zu values "
                "differ from the chunk of %d, max %.3g\n",
                differing == 0 ? "PASS" : "FAIL", m, experts, h, inter,
                differing, got.size(), rows, worst);
    equal = equal && differing == 0;
  }
  return equal;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));

  constexpr auto kSwi = ONECAT_MOE_ACT_SWIGLU;
  constexpr auto kGel = ONECAT_MOE_ACT_GEGLU;
  const Case cases[] = {
      // name                 M    H    I   E  K  act  limit gsc   pes    shared one  chunk
      {"below the limit", 4 * kRows64Limit - 1, 128, 64, 4, 1, kSwi, 0.0f, true, false, false, false, 0},
      {"at the limit",    4 * kRows64Limit,     128, 64, 4, 1, kSwi, 0.0f, true, false, false, false, 0},
      {"host gscale",          96,  128,  64, 4, 2, kSwi, 0.0f, false, false, false, false, 0},
      {"tile of 36 rows",      36,  128,  64, 1, 1, kSwi, 0.0f, true,  false, false, true,  0},
      {"tile of 49 rows",      49,  128,  64, 1, 1, kSwi, 0.0f, true,  false, false, true,  0},
      {"tile of 63 rows",     63,  128,  64, 1, 1, kSwi, 0.0f, true,  false, false, true,  0},
      {"tile of 64 rows",     64,  128,  64, 1, 1, kSwi, 0.0f, true,  false, false, true,  0},
      {"tile of 65 rows",     65,  128,  64, 1, 1, kSwi, 0.0f, true,  false, false, true,  0},
      {"skewed, many tiles", 200,  128,  64, 6, 2, kSwi, 0.0f, true,  false, false, true,  0},
      {"K and strip remainder",96, 160,  96, 5, 3, kSwi, 0.0f, true,  true,  true,  false, 0},
      {"K and strip 32",      96,   32,  32, 3, 2, kSwi, 0.0f, true,  false, false, false, 0},
      {"wide inter",          96,  256, 544, 2, 1, kSwi, 0.0f, true,  false, false, false, 0},
      {"GLM hidden",          64, 4096,  64, 3, 2, kSwi, 0.0f, true,  false, false, false, 0},
      {"second strip of 32",  96,  288,  64, 4, 2, kSwi, 0.0f, true,  false, false, false, 0},
      {"swiglu clamp",        96,  192, 128, 4, 2, kSwi, 0.3f, true,  false, false, false, 0},
      {"geglu",               96,  192, 128, 4, 2, kGel, 0.3f, true,  true,  false, false, 0},
      {"shared gate",         96,  192, 128, 4, 2, kSwi, 0.0f, true,  false, true,  false, 0},
      {"chunked workspace",  158,  192, 128, 4, 2, kSwi, 0.0f, true,  true,  true,  false, 64},
      {"many experts",       512,  128,  64, 40, 8, kSwi, 0.0f, true, false, false, false, 0},
      // The library takes 30 tokens more than asked for per chunk here, so
      // the chunks are one above the limit and a remainder of 20 below it.
      {"chunk and remainder", 4 * kRows64Limit + 50, 192, 128, 4, 1, kSwi, 0.0f, true, false, false, false, 4 * kRows64Limit},
      {"NaN in gate, clamped", 200, 192, 128, 4, 2, kSwi, 0.3f, true, false, false, false, 0, NanIn::kGate},
      {"NaN in up, clamped",   200, 192, 128, 4, 2, kSwi, 0.3f, true, false, false, false, 0, NanIn::kUp},
      {"signed scales",        96, 192, 128, 4, 2, kSwi, 0.0f, true, false, false, false, 0, NanIn::kNone, true},
  };
  int passed = 0;
  for (const Case& c : cases) {
    for (const OnecatQuantLayout layout :
         {ONECAT_LAYOUT_NVFP4_RAW, ONECAT_LAYOUT_NVFP4_QPN2}) {
      run_case(sess, stream, c, layout);
      ++passed;
    }
  }
  // Below 24 rows per expert: with H = 512 and I = 256 both 64-row kernels have
  // two CTAs per tile and an SM runs two at a time, so `sms` tiles are the
  // fewest that fill the GPU. The experts get 22 rows on average, so their tiles
  // end in different 16-row blocks. I = 224 ends inside a CTA and stays on the
  // 16-row kernels at any count.
  int device = 0, sms = 0;
  CHECK_CUDA(cudaGetDevice(&device));
  CHECK_CUDA(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const int below = 64 * (sms - 1);
  const int experts = 64 * sms / 22;
  const Case cta_cases[] = {
      // name                        M           H    I    E        K  act  limit gsc   pes    shared one  chunk
      {"below the CTA bound",        below,      512, 256, experts, 1, kSwi, 0.0f, true, false, false, false, 0},
      {"at the CTA bound",           below + 1,  512, 256, experts, 1, kSwi, 0.0f, true, false, false, false, 0},
      {"at the CTA bound, geglu",    below + 1,  512, 256, experts, 1, kGel, 0.3f, true, false, false, false, 0},
      {"last tile of 50 rows",       below + 50, 512, 256, experts, 1, kSwi, 0.0f, true, false, false, true,  0},
      {"partial W13 CTA",            below + 1,  512, 224, experts, 1, kSwi, 0.0f, true, false, false, false, 0},
  };
  for (const Case& c : cta_cases) {
    run_case(sess, stream, c, ONECAT_LAYOUT_NVFP4_QPN2);
    ++passed;
  }
  bool equal = run_chunk_sizes(sess, stream, 2048, 1536, 256);
  equal = run_chunk_sizes(sess, stream, 4096, 2048, 288) && equal;
  equal = run_chunk_sizes(sess, stream, 4096, 1024, 288) && equal;
  // K stages and output strips that end early, signed and small scales.
  equal = run_chunk_sizes(sess, stream, 160, 96, 64, true) && equal;
  if (!equal) {
    std::fprintf(stderr, "FAIL: rows depend on the prefill chunk size\n");
    return 1;
  }
  std::printf("ALL PASSED (%d cases)\n", passed);

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
