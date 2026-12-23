// SPDX-License-Identifier: Apache-2.0
// 1CatRT — mHC mixes and collapse of one block (SM70/SM75 real silicon).
//
//   T1  onecat_hc_mixes_collapse_norm_fp16 against onecat_hc_mixes_fp32 followed by
//       onecat_hc_collapse_norm_fp16: pre, post, comb and the collapsed FP16 rows bit for bit, for
//       1 to 130 tokens and hidden sizes that take every branch of the collapse (float4 loads or
//       scalar, collapsed row cached in shared memory or recomputed) and the three mixes paths
//       (projection with one or with four columns per CTA, tensor cores).
//   T2  both paths against a double precision host reference, which also pins the column each
//       projection CTA writes.
//   T3  40 tokens at once (four columns per projection CTA) against the same tokens one by one
//       (one column per CTA): bit for bit.
//   T4  argument checks of the fused entry.
//   T5  the rule that picks the projection kernel (mla_mhc_mixes_dispatch.hpp) against the
//       measurement it is fitted to, that an architecture without a measurement keeps one column
//       per CTA, the per-device plan a launch reads against the rule, and that T1 runs every
//       mixes path of this device.
//   T6  the per-device cache the rule reads SM count and capability from (mla_common.cuh): every
//       visible device against onecat_device_query, on the first and on the cached call, and a
//       device that does not exist is refused before and after another device is cached.
// STRICT HYGIENE: no Torch, no getenv.

#include "kernels/attention/mla_common.cuh"
#include "kernels/attention/mla_mhc_mixes_dispatch.hpp"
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

using onecat::mla_detail::kV41DeviceCapsSlots;
using onecat::mla_detail::v41_device_caps_cached;
using onecat::mla_detail::V41DeviceCaps;
using onecat::sm70::kMhcProjPlanTokens;
using onecat::sm70::kMhcWmmaMinTokens;
using onecat::sm70::mhc_mixes_on_wmma;
using onecat::sm70::mhc_proj_plan;
using onecat::sm70::mhc_proj_planned;
using onecat::sm70::mhc_proj_wide;
using onecat::sm70::mhc_proj_wide_measured;
using onecat::sm70::MhcProjDevice;
using onecat::sm70::MhcProjPlanned;

constexpr int kStreams = 4;
constexpr int kMixCols = 24;  // pre (4) | post (4) | comb (4 x 4)
constexpr int kScales = 3;    // one scale for pre, post and comb each
constexpr int kSinkhornIters = 20;

#define REQUIRE_OK(expr)                                                                   \
  do {                                                                                     \
    const OnecatStatus st_ = (expr);                                                       \
    if (st_ != ONECAT_OK) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__, __LINE__, #expr,   \
                   static_cast<int>(st_), onecat_last_error());                            \
      return false;                                                                        \
    }                                                                                      \
  } while (0)

struct Dev {
  OnecatSession sess;
  void* ptr = nullptr;
  Dev(OnecatSession s, size_t bytes) : sess(s) {
    if (onecat_vram_alloc(sess, bytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed\n", bytes);
      std::exit(2);
    }
  }
  ~Dev() { onecat_vram_free(sess, ptr); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
};

template <typename T>
void upload(Dev& dev, const std::vector<T>& host, OnecatStream stream) {
  onecat_memcpy_h2d_async(dev.ptr, host.data(), host.size() * sizeof(T), stream);
  onecat_stream_sync(stream);
}

template <typename T>
std::vector<T> download(const Dev& dev, size_t count, OnecatStream stream) {
  std::vector<T> host(count);
  onecat_memcpy_d2h_async(host.data(), dev.ptr, count * sizeof(T), stream);
  onecat_stream_sync(stream);
  return host;
}

// Inputs of one mHC block for `tokens` tokens of `hidden` values per stream.
struct Block {
  int tokens, hidden;
  float norm_eps, hc_eps;
  std::vector<float> streams;  // [tokens, 4, hidden]
  std::vector<__half> fn;      // [24, 4 * hidden]
  std::vector<float> scale;    // [3]
  std::vector<float> base;     // [24]
  std::vector<__half> norm_w;  // [hidden]

  Block(std::mt19937& rng, int tokens_, int hidden_, float norm_eps_, float hc_eps_)
      : tokens(tokens_), hidden(hidden_), norm_eps(norm_eps_), hc_eps(hc_eps_) {
    const size_t k = static_cast<size_t>(kStreams) * hidden;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    streams.resize(static_cast<size_t>(tokens) * k);
    for (auto& v : streams) v = gauss(rng);
    // Rows of `fn` scaled so that the mixes are of order one.
    const float fn_std = 1.0f / std::sqrt(static_cast<float>(k));
    fn.resize(static_cast<size_t>(kMixCols) * k);
    for (auto& v : fn) v = __float2half_rn(gauss(rng) * fn_std);
    scale = {0.7f, 1.3f, 0.9f};
    base.resize(kMixCols);
    for (auto& v : base) v = 0.5f * gauss(rng);
    norm_w.resize(hidden);
    for (auto& v : norm_w) v = __float2half_rn(1.0f + 0.25f * gauss(rng));
  }

  // Tokens [first, first + count) of the block with the same weights.
  Block slice(int first, int count) const {
    Block part = *this;
    part.tokens = count;
    const size_t k = static_cast<size_t>(kStreams) * hidden;
    part.streams.assign(streams.begin() + first * k, streams.begin() + (first + count) * k);
    return part;
  }
};

struct Result {
  std::vector<float> pre, post, comb;
  std::vector<__half> out;
};

// Device copies of a block and the buffers one path writes.
struct DeviceBlock {
  Dev streams, fn, scale, base, norm_w, mixes, pre, post, comb, out;
  DeviceBlock(OnecatSession sess, const Block& b, OnecatStream stream)
      : streams(sess, b.streams.size() * 4),
        fn(sess, b.fn.size() * 2),
        scale(sess, kScales * 4),
        base(sess, kMixCols * 4),
        norm_w(sess, b.norm_w.size() * 2),
        mixes(sess, static_cast<size_t>(b.tokens) * kMixCols * 4),
        pre(sess, static_cast<size_t>(b.tokens) * kStreams * 4),
        post(sess, static_cast<size_t>(b.tokens) * kStreams * 4),
        comb(sess, static_cast<size_t>(b.tokens) * kStreams * kStreams * 4),
        out(sess, static_cast<size_t>(b.tokens) * b.hidden * 2) {
    upload(streams, b.streams, stream);
    upload(fn, b.fn, stream);
    upload(scale, b.scale, stream);
    upload(base, b.base, stream);
    upload(norm_w, b.norm_w, stream);
  }

  // Overwrites every output and the mixes workspace with `fill`, so that a path that skips a
  // write cannot pass.
  void poison(const Block& b, float fill, OnecatStream stream) {
    const size_t t = static_cast<size_t>(b.tokens);
    upload(mixes, std::vector<float>(t * kMixCols, fill), stream);
    upload(pre, std::vector<float>(t * kStreams, fill), stream);
    upload(post, std::vector<float>(t * kStreams, fill), stream);
    upload(comb, std::vector<float>(t * kStreams * kStreams, fill), stream);
    upload(out, std::vector<__half>(t * b.hidden, __float2half_rn(fill)), stream);
  }

  OnecatHcMixesDesc mixes_desc(const Block& b) const {
    OnecatHcMixesDesc d{};
    d.hidden_fp32 = static_cast<const float*>(streams.ptr);
    d.fn_weight_fp16 = fn.ptr;
    d.scale_fp32 = static_cast<const float*>(scale.ptr);
    d.base_fp32 = static_cast<const float*>(base.ptr);
    d.out_pre_fp32 = static_cast<float*>(pre.ptr);
    d.out_post_fp32 = static_cast<float*>(post.ptr);
    d.out_comb_fp32 = static_cast<float*>(comb.ptr);
    d.ws_mixes_fp32 = static_cast<float*>(mixes.ptr);
    d.num_tokens = b.tokens;
    d.hidden_size = b.hidden;
    d.norm_eps = b.norm_eps;
    d.hc_eps = b.hc_eps;
    d.sinkhorn_iters = kSinkhornIters;
    return d;
  }

  Result read(const Block& b, OnecatStream stream) const {
    const size_t t = static_cast<size_t>(b.tokens);
    return {download<float>(pre, t * kStreams, stream),
            download<float>(post, t * kStreams, stream),
            download<float>(comb, t * kStreams * kStreams, stream),
            download<__half>(out, t * b.hidden, stream)};
  }
};

bool run_sequence(DeviceBlock& dev, const Block& b, OnecatStream stream, Result* result) {
  dev.poison(b, 3.0f, stream);
  const OnecatHcMixesDesc mixes = dev.mixes_desc(b);
  REQUIRE_OK(onecat_hc_mixes_fp32(&mixes, stream));
  OnecatHcCollapseExpandDesc collapse{};
  collapse.hidden_fp32 = mixes.hidden_fp32;
  collapse.pre_fp32 = mixes.out_pre_fp32;
  collapse.norm_w_fp16 = dev.norm_w.ptr;
  collapse.out_fp16 = dev.out.ptr;
  collapse.num_tokens = b.tokens;
  collapse.hidden_size = b.hidden;
  collapse.eps = b.norm_eps;
  REQUIRE_OK(onecat_hc_collapse_norm_fp16(&collapse, stream));
  *result = dev.read(b, stream);
  return true;
}

bool run_fused(DeviceBlock& dev, const Block& b, OnecatStream stream, Result* result) {
  dev.poison(b, -5.0f, stream);
  const OnecatHcMixesDesc mixes = dev.mixes_desc(b);
  REQUIRE_OK(onecat_hc_mixes_collapse_norm_fp16(&mixes, dev.norm_w.ptr, dev.out.ptr, stream));
  *result = dev.read(b, stream);
  return true;
}

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// Double precision reference of the block.
struct Reference {
  std::vector<double> pre, post, comb, out;
};

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

Reference reference(const Block& b) {
  const size_t h = static_cast<size_t>(b.hidden), k = kStreams * h;
  const double eps = b.hc_eps;
  Reference ref;
  for (int t = 0; t < b.tokens; ++t) {
    const float* x = &b.streams[static_cast<size_t>(t) * k];
    double sq = 0.0;
    for (size_t i = 0; i < k; ++i) sq += static_cast<double>(x[i]) * x[i];
    const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(k) + b.norm_eps);
    double mix[kMixCols];
    for (int c = 0; c < kMixCols; ++c) {
      const __half* w = &b.fn[static_cast<size_t>(c) * k];
      double dot = 0.0;
      for (size_t i = 0; i < k; ++i) dot += static_cast<double>(x[i]) * __half2float(w[i]);
      mix[c] = dot * inv_rms;
    }
    double pre[kStreams];
    for (int s = 0; s < kStreams; ++s) {
      pre[s] = sigmoid(mix[s] * b.scale[0] + b.base[s]) + eps;
      ref.pre.push_back(pre[s]);
    }
    for (int s = 0; s < kStreams; ++s)
      ref.post.push_back(2.0 * sigmoid(mix[4 + s] * b.scale[1] + b.base[4 + s]));
    // comb[r][c]: softmax over the columns of a row plus eps, then alternating column and row
    // normalisations, the first of them over the columns.
    double m[kStreams][kStreams];
    for (int r = 0; r < kStreams; ++r) {
      double peak = -INFINITY, sum = 0.0;
      for (int c = 0; c < kStreams; ++c) {
        m[r][c] = mix[8 + 4 * r + c] * b.scale[2] + b.base[8 + 4 * r + c];
        peak = std::max(peak, m[r][c]);
      }
      for (int c = 0; c < kStreams; ++c) sum += (m[r][c] = std::exp(m[r][c] - peak));
      for (int c = 0; c < kStreams; ++c) m[r][c] = m[r][c] / sum + eps;
    }
    const auto norm_cols = [&]() {
      for (int c = 0; c < kStreams; ++c) {
        double sum = 0.0;
        for (int r = 0; r < kStreams; ++r) sum += m[r][c];
        for (int r = 0; r < kStreams; ++r) m[r][c] /= sum + eps;
      }
    };
    norm_cols();
    for (int it = 1; it < kSinkhornIters; ++it) {
      for (int r = 0; r < kStreams; ++r) {
        double sum = 0.0;
        for (int c = 0; c < kStreams; ++c) sum += m[r][c];
        for (int c = 0; c < kStreams; ++c) m[r][c] /= sum + eps;
      }
      norm_cols();
    }
    for (int r = 0; r < kStreams; ++r)
      for (int c = 0; c < kStreams; ++c) ref.comb.push_back(m[r][c]);
    std::vector<double> row(h);
    double row_sq = 0.0;
    for (size_t d = 0; d < h; ++d) {
      double v = 0.0;
      for (int s = 0; s < kStreams; ++s) v += pre[s] * x[s * h + d];
      row[d] = v;
      row_sq += v * v;
    }
    const double row_inv = 1.0 / std::sqrt(row_sq / static_cast<double>(h) + b.norm_eps);
    for (size_t d = 0; d < h; ++d) ref.out.push_back(row[d] * row_inv * __half2float(b.norm_w[d]));
  }
  return ref;
}

double max_abs_diff(const std::vector<float>& got, const std::vector<double>& want) {
  double worst = got.size() == want.size() ? 0.0 : INFINITY;
  for (size_t i = 0; i < got.size() && i < want.size(); ++i)
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
  return worst;
}

double rel_rms(const std::vector<__half>& got, const std::vector<double>& want) {
  if (got.size() != want.size()) return INFINITY;
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double diff = static_cast<double>(__half2float(got[i])) - want[i];
    err += diff * diff;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(err / norm) : INFINITY;
}

struct Case {
  int hidden;
  float norm_eps, hc_eps;
};

// 4096 and 5120: float4 loads, cached row, the tensor-core mixes from 128 tokens on. 1028: float4
// loads without the tensor-core mixes. 1027: scalar loads. 8196: the row is recomputed in the
// second pass instead of cached. The large eps values make a path that drops one visible.
constexpr Case kCases[] = {{4096, 1e-6f, 1e-6f}, {5120, 1e-6f, 1e-6f}, {4096, 0.25f, 0.125f},
                           {1028, 1e-6f, 1e-6f}, {1027, 0.25f, 0.125f}, {8196, 1e-6f, 1e-6f}};
// 4, 5 and 6 tokens: on both sides of the switch from one column per projection CTA to four on
// 72 and on 80 SMs. 8 and 16 tokens: one column per CTA on a Volta device of 80 SMs.
constexpr int kTokenCounts[] = {1, 2, 4, 5, 6, 8, 16, 33, 64, 127, 128, 130};

bool test_fused_equals_sequence(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(11);
  int compared = 0;
  for (const Case c : kCases) {
    for (const int tokens : kTokenCounts) {
      const Block block(rng, tokens, c.hidden, c.norm_eps, c.hc_eps);
      DeviceBlock dev(sess, block, stream);
      Result sequence, fused;
      if (!run_sequence(dev, block, stream, &sequence) || !run_fused(dev, block, stream, &fused))
        return false;
      const bool pre = same_bits(sequence.pre, fused.pre);
      const bool post = same_bits(sequence.post, fused.post);
      const bool comb = same_bits(sequence.comb, fused.comb);
      const bool out = same_bits(sequence.out, fused.out);
      if (!(pre && post && comb && out)) {
        std::fprintf(stderr,
                     "[FAIL] hidden %d eps %g hc_eps %g tokens %d: fused differs from the sequence "
                     "(pre %d post %d comb %d out %d equal)\n",
                     c.hidden, c.norm_eps, c.hc_eps, tokens, pre, post, comb, out);
        return false;
      }
      ++compared;
    }
  }
  std::printf("fused == sequence bit for bit: %d shapes\n", compared);
  return true;
}

bool check_reference(const char* path, const Block& b, const Result& got, const Reference& want) {
  const double pre = max_abs_diff(got.pre, want.pre), post = max_abs_diff(got.post, want.post),
               comb = max_abs_diff(got.comb, want.comb), out = rel_rms(got.out, want.out);
  std::printf("%s hidden %d tokens %d: max |pre| %.2e |post| %.2e |comb| %.2e, out rel RMS %.2e\n",
              path, b.hidden, b.tokens, pre, post, comb, out);
  // FP32 dot products over 4 * hidden values against double; the rows are rounded to FP16.
  if (!(pre < 2e-5 && post < 2e-5 && comb < 2e-5 && out < 5e-4)) {
    std::fprintf(stderr, "[FAIL] %s hidden %d tokens %d misses the host reference\n", path,
                 b.hidden, b.tokens);
    return false;
  }
  return true;
}

bool test_reference(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(12);
  struct Shape {
    int tokens, hidden;
    float hc_eps;
  };
  for (const Shape sh : {Shape{7, 4096, 1e-6f}, Shape{3, 1027, 0.125f}, Shape{70, 5120, 1e-6f}}) {
    const Block block(rng, sh.tokens, sh.hidden, 1e-6f, sh.hc_eps);
    DeviceBlock dev(sess, block, stream);
    const Reference want = reference(block);
    Result sequence, fused;
    if (!run_sequence(dev, block, stream, &sequence) || !run_fused(dev, block, stream, &fused))
      return false;
    if (!check_reference("sequence", block, sequence, want) ||
        !check_reference("fused", block, fused, want))
      return false;
  }
  return true;
}

template <typename T>
void append(std::vector<T>* to, const std::vector<T>& from) {
  to->insert(to->end(), from.begin(), from.end());
}

// A token's results do not depend on the batch it is in: 40 tokens at once (four columns per
// projection CTA on a device of fewer than 192 SMs) against the same tokens one by one (one
// column per CTA on a device of 16 or more SMs).
bool test_batch_split(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(14);
  for (const int hidden : {4096, 1027}) {
    const Block block(rng, 40, hidden, 1e-6f, 1e-6f);
    DeviceBlock dev(sess, block, stream);
    Result sequence, fused, parts;
    if (!run_sequence(dev, block, stream, &sequence) || !run_fused(dev, block, stream, &fused))
      return false;
    for (int first = 0; first < block.tokens; ++first) {
      const Block part = block.slice(first, 1);
      DeviceBlock part_dev(sess, part, stream);
      Result got;
      if (!run_sequence(part_dev, part, stream, &got)) return false;
      append(&parts.pre, got.pre);
      append(&parts.post, got.post);
      append(&parts.comb, got.comb);
      append(&parts.out, got.out);
    }
    for (const Result* whole : {&sequence, &fused}) {
      if (!(same_bits(whole->pre, parts.pre) && same_bits(whole->post, parts.post) &&
            same_bits(whole->comb, parts.comb) && same_bits(whole->out, parts.out))) {
        std::fprintf(stderr,
                     "[FAIL] hidden %d: 40 tokens at once differ from the tokens one by one (%s)\n",
                     hidden, whole == &sequence ? "sequence" : "fused");
        return false;
      }
    }
  }
  return true;
}

bool expect_status(const char* what, OnecatStatus got, OnecatStatus want) {
  if (got != want) {
    std::fprintf(stderr, "[FAIL] %s: status %d, expected %d\n", what, static_cast<int>(got),
                 static_cast<int>(want));
    return false;
  }
  return true;
}

bool test_arguments(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(13);
  const Block block(rng, 2, 1028, 1e-6f, 1e-6f);
  DeviceBlock dev(sess, block, stream);
  const OnecatHcMixesDesc good = dev.mixes_desc(block);
  bool ok = expect_status(
      "null desc", onecat_hc_mixes_collapse_norm_fp16(nullptr, dev.norm_w.ptr, dev.out.ptr, stream),
      ONECAT_ERR_INVALID_ARG);
  ok &= expect_status("null norm weight",
                      onecat_hc_mixes_collapse_norm_fp16(&good, nullptr, dev.out.ptr, stream),
                      ONECAT_ERR_INVALID_ARG);
  ok &= expect_status("null output",
                      onecat_hc_mixes_collapse_norm_fp16(&good, dev.norm_w.ptr, nullptr, stream),
                      ONECAT_ERR_INVALID_ARG);
  OnecatHcMixesDesc bad = good;
  bad.sinkhorn_iters = 0;
  ok &= expect_status("no Sinkhorn iteration",
                      onecat_hc_mixes_collapse_norm_fp16(&bad, dev.norm_w.ptr, dev.out.ptr, stream),
                      ONECAT_ERR_INVALID_ARG);
  bad = good;
  bad.ws_mixes_fp32 = nullptr;
  ok &= expect_status("null mixes workspace",
                      onecat_hc_mixes_collapse_norm_fp16(&bad, dev.norm_w.ptr, dev.out.ptr, stream),
                      ONECAT_ERR_INVALID_ARG);
  // No token: nothing is launched and nothing is written.
  dev.poison(block, 9.0f, stream);
  bad = good;
  bad.num_tokens = 0;
  ok &= expect_status("no token",
                      onecat_hc_mixes_collapse_norm_fp16(&bad, dev.norm_w.ptr, dev.out.ptr, stream),
                      ONECAT_OK);
  const Result untouched = dev.read(block, stream);
  for (const float v : untouched.pre) ok &= (v == 9.0f);
  for (const __half v : untouched.out) ok &= (__half2float(v) == 9.0f);
  if (!ok) std::fprintf(stderr, "[FAIL] argument checks of the fused entry\n");
  return ok;
}

// A device the rule is fitted to and the token counts from 1 to kMeasuredMaxTokens at which the
// measurement picks one column per projection CTA on it (four columns at every other count).
struct MeasuredDevice {
  const char* name;
  MhcProjDevice device;
  std::vector<int> one_column;
};
constexpr int kMeasuredMaxTokens = 24;

// The plan a launch reads in place of the rule: filled in, the answer of the rule at every token
// count it holds, and beyond them the rule is asked on a measured architecture and nowhere else.
bool plan_follows_rule(const MhcProjDevice& device) {
  const uint64_t plan = mhc_proj_plan(device);
  for (int tokens = 1; tokens <= 2 * kMhcWmmaMinTokens; ++tokens) {
    const bool wide = mhc_proj_wide(tokens, device);
    MhcProjPlanned due = wide ? MhcProjPlanned::kWide : MhcProjPlanned::kNarrow;
    if (tokens >= kMhcProjPlanTokens && mhc_proj_wide_measured(device)) {
      due = MhcProjPlanned::kAskRule;
    }
    if (plan == 0u || mhc_proj_planned(plan, tokens) != due) {
      std::fprintf(stderr,
                   "[FAIL] projection plan %016llx, %d SMs, capability %d.%d, %d tokens: the plan "
                   "says %d, due is %d (0 one column, 1 four columns, 2 ask the rule)\n",
                   static_cast<unsigned long long>(plan), device.sm_count,
                   device.capability_major, device.capability_minor, tokens,
                   static_cast<int>(mhc_proj_planned(plan, tokens)), static_cast<int>(due));
      return false;
    }
  }
  return true;
}

bool test_projection_rule() {
  const MeasuredDevice measured[] = {
      {"80 SMs, capability 7.0", {80, 7, 0}, {1, 2, 3, 4, 5, 8, 10, 16}},
      {"72 SMs, capability 7.5", {72, 7, 5}, {1, 2, 3, 4}}};
  for (const MeasuredDevice& m : measured) {
    for (int tokens = 1; tokens <= kMeasuredMaxTokens; ++tokens) {
      const bool one_column =
          std::find(m.one_column.begin(), m.one_column.end(), tokens) != m.one_column.end();
      if (mhc_proj_wide(tokens, m.device) == one_column) {
        std::fprintf(stderr,
                     "[FAIL] projection rule, %s, %d tokens: the rule picks %s per CTA, the "
                     "measurement %s\n",
                     m.name, tokens, one_column ? "four columns" : "one column",
                     one_column ? "one column" : "four columns");
        return false;
      }
    }
  }
  // An architecture without a measurement keeps the existing kernel at every token count, also with
  // the SM count of a measured device.
  const MhcProjDevice unmeasured[] = {{108, 8, 0}, {82, 8, 6}, {80, 7, 2}, {72, 6, 1}};
  for (const MhcProjDevice& device : unmeasured) {
    for (int tokens = 1; tokens < kMhcWmmaMinTokens; ++tokens) {
      if (mhc_proj_wide(tokens, device)) {
        std::fprintf(stderr,
                     "[FAIL] projection rule, %d SMs, capability %d.%d, %d tokens: the rule picks "
                     "four columns per CTA on an architecture without a measurement\n",
                     device.sm_count, device.capability_major, device.capability_minor, tokens);
        return false;
      }
    }
  }
  // SM counts no such card has: the rule keeps one column per CTA at token counts beyond the plan.
  const MhcProjDevice beyond_plan[] = {{400, 7, 0}, {2048, 7, 5}};
  bool ok = true;
  for (const MeasuredDevice& m : measured) ok &= plan_follows_rule(m.device);
  for (const MhcProjDevice& device : unmeasured) ok &= plan_follows_rule(device);
  for (const MhcProjDevice& device : beyond_plan) ok &= plan_follows_rule(device);
  if (!ok) return false;
  std::printf("projection rule == measurement: 2 devices x %d token counts; one column per CTA "
              "on 4 other architectures; plan == rule on 8 devices x %d token counts\n",
              kMeasuredMaxTokens, 2 * kMhcWmmaMinTokens);
  return true;
}

// T1 has to compare every mixes path of the device of the session, whatever its SM count.
bool test_all_paths_run(int32_t device_id) {
  OnecatDeviceInfo info{};
  REQUIRE_OK(onecat_device_query(device_id, &info));
  const MhcProjDevice device{info.sm_count, info.sm_major, info.sm_minor};
  int tensor_cores = 0, one_column = 0, four_columns = 0;
  for (const Case c : kCases) {
    for (const int tokens : kTokenCounts) {
      if (mhc_mixes_on_wmma(tokens, c.hidden)) {
        ++tensor_cores;
      } else if (mhc_proj_wide(tokens, device)) {
        ++four_columns;
      } else {
        ++one_column;
      }
    }
  }
  std::printf("device %d: %d SMs, capability %d.%d: the shapes of T1 run %d on the tensor-core "
              "mixes, %d on the projection with one column per CTA and %d with four\n",
              device_id, info.sm_count, info.sm_major, info.sm_minor, tensor_cores, one_column,
              four_columns);
  // The four-column kernel runs on the measured architectures only.
  const bool four_columns_due = mhc_proj_wide_measured(device);
  if (tensor_cores == 0 || one_column == 0 || (four_columns > 0) != four_columns_due) {
    std::fprintf(stderr, "[FAIL] T1 does not run the mixes paths of this device\n");
    return false;
  }
  return true;
}

// The cache must not answer for a device it was not asked about: the first id past the visible
// devices is refused while its table is empty and again once every visible device is cached.
bool absent_device_refused(int32_t absent, const char* when) {
  V41DeviceCaps caps{};
  if (v41_device_caps_cached(absent, &caps) == ONECAT_OK) {
    std::fprintf(stderr,
                 "[FAIL] device caps cache, %s: device %d does not exist and is served %d SMs, "
                 "capability %d.%d\n",
                 when, absent, caps.sm_count, caps.capability_major, caps.capability_minor);
    return false;
  }
  return true;
}

bool test_device_caps_cache() {
  int32_t count = 0;
  REQUIRE_OK(onecat_device_count(&count));
  if (count >= kV41DeviceCapsSlots) {
    std::fprintf(stderr, "[FAIL] device caps cache: %d devices leave no absent id in its table\n",
                 count);
    return false;
  }
  if (!absent_device_refused(count, "empty")) return false;
  for (const char* pass : {"first call", "cached call"}) {
    for (int32_t d = 0; d < count; ++d) {
      OnecatDeviceInfo info{};
      REQUIRE_OK(onecat_device_query(d, &info));
      V41DeviceCaps caps{};
      REQUIRE_OK(v41_device_caps_cached(d, &caps));
      if (caps.sm_count != info.sm_count || caps.capability_major != info.sm_major ||
          caps.capability_minor != info.sm_minor) {
        std::fprintf(stderr,
                     "[FAIL] device caps cache, %s, device %d: %d SMs, capability %d.%d, the "
                     "device has %d SMs, capability %d.%d\n",
                     pass, d, caps.sm_count, caps.capability_major, caps.capability_minor,
                     info.sm_count, info.sm_major, info.sm_minor);
        return false;
      }
    }
  }
  if (!absent_device_refused(count, "filled")) return false;
  std::printf("device caps cache == device query: %d device(s), first and cached call; device %d "
              "refused\n",
              count, count);
  return true;
}

}  // namespace

int main() {
  constexpr int32_t kDevice = 0;
  OnecatSession sess = nullptr;
  if (onecat_session_create(kDevice, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  const OnecatStream stream = onecat_session_compute_stream(sess);
  const bool ok = test_projection_rule() && test_device_caps_cache() &&
                  test_all_paths_run(kDevice) && test_fused_equals_sequence(sess, stream) &&
                  test_reference(sess, stream) &&
                  test_batch_split(sess, stream) && test_arguments(sess, stream);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_mhc_mixes_collapse\n" : "[FAIL] test_mhc_mixes_collapse\n");
  return ok ? 0 : 1;
}
