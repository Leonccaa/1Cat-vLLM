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
//   T7  onecat_hc_transition_fp32 prefill SMEM-collapse path (H=5120, M=128/129/131, FP32 & FP16
//       prev_block_out, plus in-place aliased out_pre/out_post/out_comb) against FP64 reference.
//   T8  onecat_hc_unpack_mixes_collapse_norm_fp16 (Stage-Entry fusion: M=1,7,64,257,4096 at H=5120
//       + generic H=1028 + aliased pre + zero/subnormal/large rows) bit-exact hidden vs unpack &
//       < 1e-6 FP32 mHC vs FP64 reference.
//   T9  onecat_hc_expand_pack_fp16_scaled (Stage-Exit fusion: M=1,7,64,257,4096 at H=5120 +
//       generic H=1028, FP32 & FP16 block_out, zero/subnormal/large rows) bit-exact (0 mismatches)
//       on dst_fp16 & dst_scales vs expand + pack, with hidden_fp32 untouched.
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

// T7: Prefill SMEM-collapse mHC transition (H=5120, M>=128) including odd-token tail
// (active1 == false), both FP32 & FP16 prev_block_out, and in-place aliasing of
// prev_post/out_post, prev_comb/out_comb, and collapse_pre/out_pre.
bool test_transition_prefill(OnecatSession sess, OnecatStream stream) {
  struct TrCase {
    int tokens;
    bool block_out_fp32;
    bool alias_inplace;
  };
  constexpr TrCase kTrCases[] = {
      {128, true, false},
      {129, false, false},
      {131, true, true},
  };
  constexpr int kH = 5120;
  constexpr size_t kK = static_cast<size_t>(kStreams) * kH;
  constexpr float kNormEps = 1e-6f;
  constexpr float kHcEps = 1e-6f;
  std::mt19937 rng(77);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  const float fn_std = 1.0f / std::sqrt(static_cast<float>(kK));
  std::vector<__half> fn(static_cast<size_t>(kMixCols) * kK);
  for (auto& v : fn) v = __float2half_rn(gauss(rng) * fn_std);
  std::vector<float> scale = {0.7f, 1.3f, 0.9f};
  std::vector<float> base(kMixCols);
  for (auto& v : base) v = 0.5f * gauss(rng);
  std::vector<__half> norm_w(kH);
  for (auto& v : norm_w) v = __float2half_rn(1.0f + 0.25f * gauss(rng));

  Dev d_fn(sess, fn.size() * 2);
  Dev d_scale(sess, scale.size() * 4);
  Dev d_base(sess, base.size() * 4);
  Dev d_norm_w(sess, norm_w.size() * 2);
  upload(d_fn, fn, stream);
  upload(d_scale, scale, stream);
  upload(d_base, base, stream);
  upload(d_norm_w, norm_w, stream);

  for (const TrCase tc : kTrCases) {
    const int M = tc.tokens;
    std::vector<float> hidden(static_cast<size_t>(M) * kK);
    for (auto& v : hidden) v = gauss(rng);
    std::vector<float> prev_out_f32(static_cast<size_t>(M) * kH);
    std::vector<__half> prev_out_f16(static_cast<size_t>(M) * kH);
    for (size_t i = 0; i < prev_out_f32.size(); ++i) {
      const float g = gauss(rng);
      prev_out_f16[i] = __float2half_rn(g);
      prev_out_f32[i] = tc.block_out_fp32 ? g : __half2float(prev_out_f16[i]);
    }
    std::vector<float> prev_post(static_cast<size_t>(M) * kStreams);
    std::vector<float> prev_comb(static_cast<size_t>(M) * kStreams * kStreams);
    std::vector<float> cpre(static_cast<size_t>(M) * kStreams);
    for (auto& v : prev_post) v = 0.5f + 0.2f * gauss(rng);
    for (auto& v : prev_comb) v = 0.25f + 0.1f * gauss(rng);
    for (auto& v : cpre) v = 0.25f + 0.1f * gauss(rng);

    // Exact FP64 host reference for expand -> collapse -> mixes + Sinkhorn.
    std::vector<double> ref_hidden(hidden.size());
    std::vector<double> ref_col(static_cast<size_t>(M) * kH);
    std::vector<double> ref_pre, ref_post, ref_comb;
    ref_pre.reserve(static_cast<size_t>(M) * kStreams);
    ref_post.reserve(static_cast<size_t>(M) * kStreams);
    ref_comb.reserve(static_cast<size_t>(M) * kStreams * kStreams);
    for (int t = 0; t < M; ++t) {
      const float* x_in = &hidden[static_cast<size_t>(t) * kK];
      const float* y_in = &prev_out_f32[static_cast<size_t>(t) * kH];
      const float* p_in = &prev_post[static_cast<size_t>(t) * kStreams];
      const float* c_in = &prev_comb[static_cast<size_t>(t) * kStreams * kStreams];
      const float* cp_in = &cpre[static_cast<size_t>(t) * kStreams];
      double* x_out = &ref_hidden[static_cast<size_t>(t) * kK];
      double xsq = 0.0, csq = 0.0;
      std::vector<double> cv(kH, 0.0);
      for (int d = 0; d < kH; ++d) {
        const double y = y_in[d];
        double r[4] = {x_in[0 * kH + d], x_in[1 * kH + d], x_in[2 * kH + d], x_in[3 * kH + d]};
        double csum_d = 0.0;
        for (int s = 0; s < kStreams; ++s) {
          const double nx = p_in[s] * y + c_in[0 * 4 + s] * r[0] + c_in[1 * 4 + s] * r[1] +
                            c_in[2 * 4 + s] * r[2] + c_in[3 * 4 + s] * r[3];
          x_out[s * kH + d] = nx;
          xsq += nx * nx;
          csum_d += cp_in[s] * nx;
        }
        cv[d] = csum_d;
        csq += csum_d * csum_d;
      }
      const double inv_c = 1.0 / std::sqrt(csq / static_cast<double>(kH) + kNormEps);
      for (int d = 0; d < kH; ++d) {
        ref_col[static_cast<size_t>(t) * kH + d] = cv[d] * inv_c * __half2float(norm_w[d]);
      }
      const double inv_rms = 1.0 / std::sqrt(xsq / static_cast<double>(kK) + kNormEps);
      double mix[kMixCols];
      for (int c = 0; c < kMixCols; ++c) {
        const __half* w = &fn[static_cast<size_t>(c) * kK];
        double dot = 0.0;
        for (size_t i = 0; i < kK; ++i) dot += x_out[i] * __half2float(w[i]);
        mix[c] = dot * inv_rms;
      }
      for (int s = 0; s < kStreams; ++s) {
        ref_pre.push_back(sigmoid(mix[s] * scale[0] + base[s]) + kHcEps);
      }
      for (int s = 0; s < kStreams; ++s) {
        ref_post.push_back(2.0 * sigmoid(mix[4 + s] * scale[1] + base[4 + s]));
      }
      double m[kStreams][kStreams];
      for (int r = 0; r < kStreams; ++r) {
        double peak = -INFINITY, sum = 0.0;
        for (int c = 0; c < kStreams; ++c) {
          m[r][c] = mix[8 + 4 * r + c] * scale[2] + base[8 + 4 * r + c];
          peak = std::max(peak, m[r][c]);
        }
        for (int c = 0; c < kStreams; ++c) sum += (m[r][c] = std::exp(m[r][c] - peak));
        for (int c = 0; c < kStreams; ++c) m[r][c] = m[r][c] / sum + kHcEps;
      }
      const auto norm_cols = [&]() {
        for (int c = 0; c < kStreams; ++c) {
          double sum = 0.0;
          for (int r = 0; r < kStreams; ++r) sum += m[r][c];
          for (int r = 0; r < kStreams; ++r) m[r][c] /= sum + kHcEps;
        }
      };
      norm_cols();
      for (int it = 1; it < kSinkhornIters; ++it) {
        for (int r = 0; r < kStreams; ++r) {
          double sum = 0.0;
          for (int c = 0; c < kStreams; ++c) sum += m[r][c];
          for (int c = 0; c < kStreams; ++c) m[r][c] /= sum + kHcEps;
        }
        norm_cols();
      }
      for (int r = 0; r < kStreams; ++r)
        for (int c = 0; c < kStreams; ++c) ref_comb.push_back(m[r][c]);
    }

    Dev d_hidden(sess, hidden.size() * 4);
    Dev d_prev(sess, tc.block_out_fp32 ? prev_out_f32.size() * 4 : prev_out_f16.size() * 2);
    Dev d_post(sess, prev_post.size() * 4);
    Dev d_comb(sess, prev_comb.size() * 4);
    Dev d_cpre(sess, cpre.size() * 4);
    Dev d_col(sess, static_cast<size_t>(M) * kH * 2);
    Dev d_cbuf(sess, static_cast<size_t>(M) * kH * 4);
    Dev d_inv(sess, static_cast<size_t>(M) * 4);
    Dev d_ws(sess, static_cast<size_t>(M) * 26 * 5 * 4);
    Dev d_opre(sess, prev_post.size() * 4);
    Dev d_opost(sess, prev_post.size() * 4);
    Dev d_ocomb(sess, prev_comb.size() * 4);

    upload(d_hidden, hidden, stream);
    if (tc.block_out_fp32) {
      upload(d_prev, prev_out_f32, stream);
    } else {
      upload(d_prev, prev_out_f16, stream);
    }
    upload(d_post, prev_post, stream);
    upload(d_comb, prev_comb, stream);
    upload(d_cpre, cpre, stream);

    OnecatHcTransitionDesc td{};
    td.prev_block_out = d_prev.ptr;
    td.hidden_inout_fp32 = static_cast<float*>(d_hidden.ptr);
    td.prev_post_fp32 = static_cast<const float*>(d_post.ptr);
    td.prev_comb_fp32 = static_cast<const float*>(d_comb.ptr);
    td.collapse_pre_fp32 = static_cast<const float*>(d_cpre.ptr);
    td.collapse_norm_w_fp16 = d_norm_w.ptr;
    td.collapse_out_fp16 = d_col.ptr;
    td.collapse_cbuf_fp32 = static_cast<float*>(d_cbuf.ptr);
    td.collapse_inv_rms_fp32 = static_cast<float*>(d_inv.ptr);
    td.next_fn_weight_fp16 = d_fn.ptr;
    td.next_scale_fp32 = static_cast<const float*>(d_scale.ptr);
    td.next_base_fp32 = static_cast<const float*>(d_base.ptr);
    td.out_pre_fp32 = static_cast<float*>(tc.alias_inplace ? d_cpre.ptr : d_opre.ptr);
    td.out_post_fp32 = static_cast<float*>(tc.alias_inplace ? d_post.ptr : d_opost.ptr);
    td.out_comb_fp32 = static_cast<float*>(tc.alias_inplace ? d_comb.ptr : d_ocomb.ptr);
    td.ws_mixes_fp32 = static_cast<float*>(d_ws.ptr);
    td.num_tokens = M;
    td.hidden_size = kH;
    td.prev_block_out_fp32 = tc.block_out_fp32;
    td.norm_eps = kNormEps;
    td.hc_eps = kHcEps;
    td.sinkhorn_iters = kSinkhornIters;
    REQUIRE_OK(onecat_hc_transition_fp32(&td, stream));

    const auto got_h = download<float>(d_hidden, hidden.size(), stream);
    const auto got_col = download<__half>(d_col, static_cast<size_t>(M) * kH, stream);
    const auto got_pre =
        download<float>(tc.alias_inplace ? d_cpre : d_opre, prev_post.size(), stream);
    const auto got_post =
        download<float>(tc.alias_inplace ? d_post : d_opost, prev_post.size(), stream);
    const auto got_comb =
        download<float>(tc.alias_inplace ? d_comb : d_ocomb, prev_comb.size(), stream);

    const double err_h = max_abs_diff(got_h, ref_hidden);
    const double err_pre = max_abs_diff(got_pre, ref_pre);
    const double err_post = max_abs_diff(got_post, ref_post);
    const double err_comb = max_abs_diff(got_comb, ref_comb);
    const double err_col = rel_rms(got_col, ref_col);
    std::printf(
        "transition prefill M=%d f32=%d alias=%d: max |h| %.2e |pre| %.2e |post| %.2e |comb| %.2e, "
        "col rel RMS %.2e\n",
        M, tc.block_out_fp32 ? 1 : 0, tc.alias_inplace ? 1 : 0, err_h, err_pre, err_post,
        err_comb, err_col);
    if (!(err_h < 2e-5 && err_pre < 2e-5 && err_post < 2e-5 && err_comb < 2e-5 &&
          err_col < 5e-4)) {
      std::fprintf(stderr,
                   "[FAIL] transition prefill M=%d f32=%d alias=%d misses FP64 reference\n",
                   M, tc.block_out_fp32 ? 1 : 0, tc.alias_inplace ? 1 : 0);
      return false;
    }
  }
  return true;
}

// T8: Stage-Entry fused unpack + mixes + collapse-RMSNorm across M=1,7,64,257,4096 (H=5120)
// and generic fallback H=1028, including zero/subnormal/large scales and in-place pre aliasing.
bool test_pp_stage_entry_fused(OnecatSession sess, OnecatStream stream) {
  struct EntryCase {
    int tokens;
    int hidden;
    bool alias_pre;
  };
  constexpr EntryCase kEntryCases[] = {
      {1, 5120, false},    {7, 5120, true},     {64, 5120, false},
      {257, 5120, true},   {4096, 5120, false}, {7, 1028, false},
  };
  constexpr float kNormEps = 1e-6f;
  constexpr float kHcEps = 1e-6f;
  std::mt19937 rng(88);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  for (const EntryCase ec : kEntryCases) {
    const int M = ec.tokens;
    const int H = ec.hidden;
    const size_t K = static_cast<size_t>(kStreams) * H;
    const float fn_std = 1.0f / std::sqrt(static_cast<float>(K));

    std::vector<__half> src_fp16(static_cast<size_t>(M) * K);
    std::vector<float> src_scales(static_cast<size_t>(M) * kStreams);
    std::vector<float> cpre(static_cast<size_t>(M) * kStreams);
    std::vector<__half> norm_w(H);
    std::vector<__half> fn(static_cast<size_t>(kMixCols) * K);
    std::vector<float> scale = {0.7f, 1.3f, 0.9f};
    std::vector<float> base(kMixCols);

    for (auto& v : src_fp16) v = __float2half_rn(gauss(rng) * 100.0f);
    for (auto& v : src_scales) v = 0.01f + 0.05f * std::fabs(gauss(rng));
    // Edge rows: zero scale, tiny subnormal scale, large scale.
    src_scales[0] = 0.0f;
    if (M >= 1) {
      src_scales[1] = 1e-38f;
      src_scales[2] = 1e4f;
    }
    for (auto& v : cpre) v = 0.25f + 0.1f * gauss(rng);
    for (auto& v : norm_w) v = __float2half_rn(1.0f + 0.25f * gauss(rng));
    for (auto& v : fn) v = __float2half_rn(gauss(rng) * fn_std);
    for (auto& v : base) v = 0.5f * gauss(rng);

    Dev d_src(sess, src_fp16.size() * 2);
    Dev d_sc(sess, src_scales.size() * 4);
    Dev d_cpre(sess, cpre.size() * 4);
    Dev d_nw(sess, norm_w.size() * 2);
    Dev d_fn(sess, fn.size() * 2);
    Dev d_scale(sess, scale.size() * 4);
    Dev d_base(sess, base.size() * 4);
    Dev d_h_ref(sess, static_cast<size_t>(M) * K * 4);
    Dev d_h_f(sess, static_cast<size_t>(M) * K * 4);
    Dev d_col_ref(sess, static_cast<size_t>(M) * H * 2);
    Dev d_col_f(sess, static_cast<size_t>(M) * H * 2);
    Dev d_opre(sess, static_cast<size_t>(M) * kStreams * 4);
    Dev d_opost(sess, static_cast<size_t>(M) * kStreams * 4);
    Dev d_ocomb(sess, static_cast<size_t>(M) * kStreams * kStreams * 4);
    Dev d_ws(sess, static_cast<size_t>(M) * kMixCols * 4);

    upload(d_src, src_fp16, stream);
    upload(d_sc, src_scales, stream);
    upload(d_cpre, cpre, stream);
    upload(d_nw, norm_w, stream);
    upload(d_fn, fn, stream);
    upload(d_scale, scale, stream);
    upload(d_base, base, stream);

    // Unfused reference: unpack -> collapse_norm (exact hidden + collapse parity).
    REQUIRE_OK(onecat_tensor_unpack_fp16_scaled_to_fp32(
        d_src.ptr, static_cast<const float*>(d_sc.ptr), static_cast<float*>(d_h_ref.ptr),
        M * kStreams, H, stream));
    OnecatHcCollapseExpandDesc col_ref{};
    col_ref.hidden_fp32 = static_cast<const float*>(d_h_ref.ptr);
    col_ref.pre_fp32 = static_cast<const float*>(d_cpre.ptr);
    col_ref.norm_w_fp16 = d_nw.ptr;
    col_ref.out_fp16 = d_col_ref.ptr;
    col_ref.num_tokens = M;
    col_ref.hidden_size = H;
    col_ref.eps = kNormEps;
    REQUIRE_OK(onecat_hc_collapse_norm_fp16(&col_ref, stream));

    // Fused Stage-Entry call.
    OnecatHcTransitionDesc td{};
    td.hidden_inout_fp32 = static_cast<float*>(d_h_f.ptr);
    td.collapse_pre_fp32 = static_cast<const float*>(d_cpre.ptr);
    td.collapse_norm_w_fp16 = d_nw.ptr;
    td.collapse_out_fp16 = d_col_f.ptr;
    td.next_fn_weight_fp16 = d_fn.ptr;
    td.next_scale_fp32 = static_cast<const float*>(d_scale.ptr);
    td.next_base_fp32 = static_cast<const float*>(d_base.ptr);
    td.out_pre_fp32 = static_cast<float*>(ec.alias_pre ? d_cpre.ptr : d_opre.ptr);
    td.out_post_fp32 = static_cast<float*>(d_opost.ptr);
    td.out_comb_fp32 = static_cast<float*>(d_ocomb.ptr);
    td.ws_mixes_fp32 = static_cast<float*>(d_ws.ptr);
    td.num_tokens = M;
    td.hidden_size = H;
    td.norm_eps = kNormEps;
    td.hc_eps = kHcEps;
    td.sinkhorn_iters = kSinkhornIters;
    REQUIRE_OK(onecat_hc_unpack_mixes_collapse_norm_fp16(
        d_src.ptr, static_cast<const float*>(d_sc.ptr), &td, stream));

    const auto h_ref = download<float>(d_h_ref, static_cast<size_t>(M) * K, stream);
    const auto h_got = download<float>(d_h_f, static_cast<size_t>(M) * K, stream);
    if (!same_bits(h_ref, h_got)) {
      std::fprintf(stderr, "[FAIL] T8 stage-entry M=%d H=%d: hidden_fp32 not bit-exact vs unpack\n",
                   M, H);
      return false;
    }

    const auto col_r = download<__half>(d_col_ref, static_cast<size_t>(M) * H, stream);
    const auto col_g = download<__half>(d_col_f, static_cast<size_t>(M) * H, stream);
    int max_col_ulp = 0;
    for (size_t i = 0; i < col_r.size(); ++i) {
      uint16_t a, b;
      std::memcpy(&a, &col_r[i], 2);
      std::memcpy(&b, &col_g[i], 2);
      max_col_ulp = std::max(max_col_ulp, std::abs(static_cast<int>(a) - static_cast<int>(b)));
    }

    const auto pre_g =
        download<float>(ec.alias_pre ? d_cpre : d_opre, static_cast<size_t>(M) * kStreams, stream);
    const auto post_g = download<float>(d_opost, static_cast<size_t>(M) * kStreams, stream);
    const auto comb_g =
        download<float>(d_ocomb, static_cast<size_t>(M) * kStreams * kStreams, stream);

    // Check FP64 host reference on representative tokens (all tokens when M <= 64, sampled when larger).
    std::vector<int> check_toks;
    if (M <= 64) {
      for (int t = 0; t < M; ++t) check_toks.push_back(t);
    } else {
      for (int t : {0, 1, 2, 3, 7, 63, 64, M / 2, M - 4, M - 1}) {
        if (t >= 0 && t < M) check_toks.push_back(t);
      }
    }
    double max_pre = 0.0, max_post = 0.0, max_comb = 0.0;
    for (int t : check_toks) {
      const float* x = &h_ref[static_cast<size_t>(t) * K];
      double xsq = 0.0;
      for (size_t i = 0; i < K; ++i) xsq += static_cast<double>(x[i]) * x[i];
      const double inv_rms = 1.0 / std::sqrt(xsq / static_cast<double>(K) + kNormEps);
      double mix[kMixCols];
      for (int c = 0; c < kMixCols; ++c) {
        const __half* w = &fn[static_cast<size_t>(c) * K];
        double dot = 0.0;
        for (size_t i = 0; i < K; ++i) dot += static_cast<double>(x[i]) * __half2float(w[i]);
        mix[c] = dot * inv_rms;
      }
      for (int s = 0; s < kStreams; ++s) {
        max_pre = std::max(
            max_pre, std::fabs(pre_g[t * kStreams + s] -
                               (sigmoid(mix[s] * scale[0] + base[s]) + kHcEps)));
        max_post = std::max(
            max_post, std::fabs(post_g[t * kStreams + s] -
                                2.0 * sigmoid(mix[4 + s] * scale[1] + base[4 + s])));
      }
      double m[kStreams][kStreams];
      for (int r = 0; r < kStreams; ++r) {
        double pk = -INFINITY, sm = 0.0;
        for (int c = 0; c < kStreams; ++c) {
          m[r][c] = mix[8 + 4 * r + c] * scale[2] + base[8 + 4 * r + c];
          pk = std::max(pk, m[r][c]);
        }
        for (int c = 0; c < kStreams; ++c) sm += (m[r][c] = std::exp(m[r][c] - pk));
        for (int c = 0; c < kStreams; ++c) m[r][c] = m[r][c] / sm + kHcEps;
      }
      const auto norm_cols = [&]() {
        for (int c = 0; c < kStreams; ++c) {
          double sm = 0.0;
          for (int r = 0; r < kStreams; ++r) sm += m[r][c];
          for (int r = 0; r < kStreams; ++r) m[r][c] /= sm + kHcEps;
        }
      };
      norm_cols();
      for (int it = 1; it < kSinkhornIters; ++it) {
        for (int r = 0; r < kStreams; ++r) {
          double sm = 0.0;
          for (int c = 0; c < kStreams; ++c) sm += m[r][c];
          for (int c = 0; c < kStreams; ++c) m[r][c] /= sm + kHcEps;
        }
        norm_cols();
      }
      for (int r = 0; r < kStreams; ++r)
        for (int c = 0; c < kStreams; ++c)
          max_comb = std::max(max_comb, std::fabs(comb_g[t * 16 + r * 4 + c] - m[r][c]));
    }
    std::printf(
        "T8 stage-entry M=%d H=%d alias=%d: hidden bit-exact, col_max_ulp=%d, "
        "max_err pre=%.2e post=%.2e comb=%.2e\n",
        M, H, ec.alias_pre ? 1 : 0, max_col_ulp, max_pre, max_post, max_comb);
    if (!(max_pre < 1e-6 && max_post < 1e-6 && max_comb < 1e-6 && max_col_ulp <= 1)) {
      std::fprintf(stderr, "[FAIL] T8 stage-entry M=%d H=%d exceeds tolerance\n", M, H);
      return false;
    }
  }
  // Argument checks.
  bool ok = expect_status("T8 null desc",
                          onecat_hc_unpack_mixes_collapse_norm_fp16(nullptr, nullptr, nullptr, stream),
                          ONECAT_ERR_INVALID_ARG);
  OnecatHcTransitionDesc empty{};
  empty.num_tokens = 0;
  ok &= expect_status("T8 zero tokens",
                      onecat_hc_unpack_mixes_collapse_norm_fp16(nullptr, nullptr, &empty, stream),
                      ONECAT_OK);
  return ok;
}

// T9: Stage-Exit fused expand + scaled FP16 pack across M=1,7,64,257,4096 (H=5120) and generic
// H=1028, both FP32 & FP16 block_out, zero/subnormal/large rows: bit-exact (0 mismatches) on
// dst_fp16 and dst_scales, and read-only hidden_fp32 untouched.
bool test_pp_stage_exit_fused(OnecatSession sess, OnecatStream stream) {
  struct ExitCase {
    int tokens;
    int hidden;
    bool block_out_fp32;
  };
  constexpr ExitCase kExitCases[] = {
      {1, 5120, true},    {7, 5120, false},  {64, 5120, true},
      {257, 5120, true},  {4096, 5120, true}, {7, 1028, true},
      {7, 1028, false},
  };
  std::mt19937 rng(99);
  std::normal_distribution<float> gauss(0.0f, 3.0f);

  for (const ExitCase ec : kExitCases) {
    const int M = ec.tokens;
    const int H = ec.hidden;
    const size_t K = static_cast<size_t>(kStreams) * H;

    std::vector<float> hidden(static_cast<size_t>(M) * K);
    std::vector<float> blk_f32(static_cast<size_t>(M) * H);
    std::vector<__half> blk_f16(static_cast<size_t>(M) * H);
    std::vector<float> post(static_cast<size_t>(M) * kStreams);
    std::vector<float> comb(static_cast<size_t>(M) * kStreams * kStreams);

    for (auto& v : hidden) v = gauss(rng);
    for (size_t i = 0; i < blk_f32.size(); ++i) {
      const float g = gauss(rng);
      blk_f32[i] = g;
      blk_f16[i] = __float2half_rn(g);
    }
    for (auto& v : post) v = 0.5f + 0.2f * gauss(rng);
    for (auto& v : comb) v = 0.25f + 0.1f * gauss(rng);

    // Edge rows on token 0: stream 0 all-zero output, stream 1 subnormal, stream 2 large (+/-).
    for (int d = 0; d < H; ++d) {
      hidden[0 * H + d] = 0.0f;
      hidden[1 * H + d] = 1e-38f;
      hidden[2 * H + d] = (d & 1) ? 1e20f : -1e20f;
    }
    post[0] = 0.0f;
    comb[0] = comb[4] = comb[8] = comb[12] = 0.0f;

    Dev d_h_ref(sess, hidden.size() * 4);
    Dev d_h_ro(sess, hidden.size() * 4);
    Dev d_blk(sess, ec.block_out_fp32 ? blk_f32.size() * 4 : blk_f16.size() * 2);
    Dev d_post(sess, post.size() * 4);
    Dev d_comb(sess, comb.size() * 4);
    Dev d_p_ref(sess, static_cast<size_t>(M) * K * 2);
    Dev d_s_ref(sess, static_cast<size_t>(M) * kStreams * 4);
    Dev d_p_f(sess, static_cast<size_t>(M) * K * 2);
    Dev d_s_f(sess, static_cast<size_t>(M) * kStreams * 4);

    upload(d_h_ref, hidden, stream);
    upload(d_h_ro, hidden, stream);
    if (ec.block_out_fp32) {
      upload(d_blk, blk_f32, stream);
    } else {
      upload(d_blk, blk_f16, stream);
    }
    upload(d_post, post, stream);
    upload(d_comb, comb, stream);

    // Unfused reference: expand in-place -> pack_fp32_to_fp16_scaled.
    OnecatHcCollapseExpandDesc exp_desc{};
    exp_desc.block_out = d_blk.ptr;
    exp_desc.hidden_inout_fp32 = static_cast<float*>(d_h_ref.ptr);
    exp_desc.post_fp32 = static_cast<const float*>(d_post.ptr);
    exp_desc.comb_fp32 = static_cast<const float*>(d_comb.ptr);
    exp_desc.num_tokens = M;
    exp_desc.hidden_size = H;
    exp_desc.block_out_fp32 = ec.block_out_fp32;
    REQUIRE_OK(onecat_hc_expand_fp32(&exp_desc, stream));
    REQUIRE_OK(onecat_tensor_pack_fp32_to_fp16_scaled(
        static_cast<const float*>(d_h_ref.ptr), d_p_ref.ptr, static_cast<float*>(d_s_ref.ptr),
        M * kStreams, H, stream));

    // Fused Stage-Exit call (read-only hidden_fp32).
    OnecatHcCollapseExpandDesc fused_desc{};
    fused_desc.block_out = d_blk.ptr;
    fused_desc.hidden_fp32 = static_cast<const float*>(d_h_ro.ptr);
    fused_desc.post_fp32 = static_cast<const float*>(d_post.ptr);
    fused_desc.comb_fp32 = static_cast<const float*>(d_comb.ptr);
    fused_desc.num_tokens = M;
    fused_desc.hidden_size = H;
    fused_desc.block_out_fp32 = ec.block_out_fp32;
    REQUIRE_OK(onecat_hc_expand_pack_fp16_scaled(&fused_desc, d_p_f.ptr,
                                                 static_cast<float*>(d_s_f.ptr), stream));

    const auto p_ref = download<uint16_t>(d_p_ref, static_cast<size_t>(M) * K, stream);
    const auto p_got = download<uint16_t>(d_p_f, static_cast<size_t>(M) * K, stream);
    const auto s_ref = download<uint32_t>(d_s_ref, static_cast<size_t>(M) * kStreams, stream);
    const auto s_got = download<uint32_t>(d_s_f, static_cast<size_t>(M) * kStreams, stream);
    const auto h_after = download<float>(d_h_ro, hidden.size(), stream);

    const bool p_ok = same_bits(p_ref, p_got);
    const bool s_ok = same_bits(s_ref, s_got);
    const bool h_untouched = same_bits(hidden, h_after);
    std::printf(
        "T9 stage-exit M=%d H=%d f32=%d: fp16_bit_exact=%d scale_bit_exact=%d hidden_ro=%d\n", M, H,
        ec.block_out_fp32 ? 1 : 0, p_ok ? 1 : 0, s_ok ? 1 : 0, h_untouched ? 1 : 0);
    if (!(p_ok && s_ok && h_untouched)) {
      std::fprintf(stderr, "[FAIL] T9 stage-exit M=%d H=%d f32=%d bit mismatch\n", M, H,
                   ec.block_out_fp32 ? 1 : 0);
      return false;
    }
  }
  bool ok = expect_status("T9 null desc",
                          onecat_hc_expand_pack_fp16_scaled(nullptr, nullptr, nullptr, stream),
                          ONECAT_ERR_INVALID_ARG);
  OnecatHcCollapseExpandDesc empty{};
  empty.num_tokens = 0;
  ok &= expect_status("T9 zero tokens",
                      onecat_hc_expand_pack_fp16_scaled(&empty, nullptr, nullptr, stream),
                      ONECAT_OK);
  return ok;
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
                  test_batch_split(sess, stream) && test_arguments(sess, stream) &&
                  test_transition_prefill(sess, stream) &&
                  test_pp_stage_entry_fused(sess, stream) &&
                  test_pp_stage_exit_fused(sess, stream);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_mhc_mixes_collapse\n" : "[FAIL] test_mhc_mixes_collapse\n");
  return ok ? 0 : 1;
}
