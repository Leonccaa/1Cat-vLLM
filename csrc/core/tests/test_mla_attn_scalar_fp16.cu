// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Standalone test of the scalar FP16 path of `onecat_attn_mla_fp16`
// (8 query heads, head_dim 512: 8 heads share one 4-key tile, split-K combine) against a CPU
// attention over the same window and compressed rows, with the attention sink.
// STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int kDim = 512;
constexpr int kHeads = 8;
constexpr int kBlock = 16;
constexpr int kRatio = 2;
constexpr int kCompBlock = kBlock / kRatio;
constexpr int kMaxBlocks = 40;
constexpr float kScale = 1.0f / 16.0f;

#define REQUIRE_OK(expr)                                                      \
  do {                                                                        \
    const OnecatStatus st_ = (expr);                                          \
    if (st_ != ONECAT_OK) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__,        \
                   __LINE__, #expr, static_cast<int>(st_),                    \
                   onecat_last_error());                                      \
      return false;                                                           \
    }                                                                         \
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
}

template <typename T>
std::vector<T> download(const Dev& dev, size_t count, OnecatStream stream) {
  std::vector<T> host(count);
  onecat_memcpy_d2h_async(host.data(), dev.ptr, count * sizeof(T), stream);
  onecat_stream_sync(stream);
  return host;
}

// Tokens at positions first_pos..first_pos + num_tokens - 1 of one sequence; each token sees the
// last `window` positions and `topk` compressed entries (some of them -1 or in the future).
bool run(OnecatSession sess, int first_pos, int num_tokens, int window, int topk) {
  const OnecatStream stream = onecat_session_compute_stream(sess);
  std::mt19937 rng(77u + static_cast<unsigned>(first_pos * 31 + window));
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  const int seq_len = first_pos + num_tokens;

  std::vector<int32_t> table(kMaxBlocks);
  for (int b = 0; b < kMaxBlocks; ++b) table[b] = kMaxBlocks - 1 - b;
  const auto win_row = [&](int pos) { return table[pos / kBlock] * kBlock + pos % kBlock; };
  const auto comp_row = [&](int entry) {
    return table[entry / kCompBlock] * kCompBlock + entry % kCompBlock;
  };

  std::vector<__half> win_cache(static_cast<size_t>(kMaxBlocks) * kBlock * kDim),
      comp_cache(static_cast<size_t>(kMaxBlocks) * kCompBlock * kDim);
  for (auto& v : win_cache) v = __float2half_rn(gauss(rng));
  for (auto& v : comp_cache) v = __float2half_rn(gauss(rng));

  std::vector<int32_t> tok_seq(num_tokens, 0), tok_pos(num_tokens),
      topk_idx(static_cast<size_t>(num_tokens) * topk, -1);
  for (int t = 0; t < num_tokens; ++t) {
    const int pos = first_pos + t;
    tok_pos[t] = pos;
    const int limit = (pos + 1) / kRatio;
    std::vector<int32_t> list(limit);
    for (int i = 0; i < limit; ++i) list[i] = i;
    std::shuffle(list.begin(), list.end(), rng);
    list.resize(std::min<size_t>(list.size(), topk - 3));
    for (int32_t extra : {-1, limit, limit + 3}) list.push_back(extra);
    std::copy(list.begin(), list.end(), topk_idx.begin() + static_cast<size_t>(t) * topk);
  }
  std::vector<__half> q(static_cast<size_t>(num_tokens) * kHeads * kDim);
  for (auto& v : q) v = __float2half_rn(2.0f * gauss(rng));
  std::vector<float> sink(kHeads);
  for (auto& v : sink) v = 0.5f * gauss(rng);

  // CPU: softmax over [sink, window rows, visible compressed rows]; K == V.
  std::vector<float> want(q.size(), 0.0f);
  for (int t = 0; t < num_tokens; ++t) {
    const int pos = tok_pos[t];
    std::vector<const __half*> keys;
    for (int p = std::max(0, pos - window + 1); p <= pos; ++p)
      keys.push_back(&win_cache[static_cast<size_t>(win_row(p)) * kDim]);
    for (int i = 0; i < topk; ++i) {
      const int e = topk_idx[static_cast<size_t>(t) * topk + i];
      if (e >= 0 && e < (pos + 1) / kRatio)
        keys.push_back(&comp_cache[static_cast<size_t>(comp_row(e)) * kDim]);
    }
    for (int h = 0; h < kHeads; ++h) {
      const __half* qh = &q[(static_cast<size_t>(t) * kHeads + h) * kDim];
      std::vector<float> score(keys.size());
      float peak = sink[h];
      for (size_t i = 0; i < keys.size(); ++i) {
        float dot = 0.0f;
        for (int d = 0; d < kDim; ++d) dot += __half2float(qh[d]) * __half2float(keys[i][d]);
        score[i] = dot * kScale;
        peak = std::max(peak, score[i]);
      }
      float norm = std::exp(sink[h] - peak);
      for (auto& s : score) norm += (s = std::exp(s - peak));
      float* dst = &want[(static_cast<size_t>(t) * kHeads + h) * kDim];
      for (size_t i = 0; i < keys.size(); ++i)
        for (int d = 0; d < kDim; ++d) dst[d] += score[i] / norm * __half2float(keys[i][d]);
    }
  }

  Dev d_q(sess, q.size() * 2), d_win(sess, win_cache.size() * 2),
      d_comp(sess, comp_cache.size() * 2), d_table(sess, table.size() * 4),
      d_seq(sess, tok_seq.size() * 4), d_pos(sess, tok_pos.size() * 4),
      d_topk(sess, topk_idx.size() * 4), d_sink(sess, sink.size() * 4),
      d_out(sess, q.size() * 2), d_ws(sess, 16u << 20);
  upload(d_q, q, stream);
  upload(d_win, win_cache, stream);
  upload(d_comp, comp_cache, stream);
  upload(d_table, table, stream);
  upload(d_seq, tok_seq, stream);
  upload(d_pos, tok_pos, stream);
  upload(d_topk, topk_idx, stream);
  upload(d_sink, sink, stream);

  OnecatMlaAttnDesc desc{};
  desc.q_fp16 = d_q.ptr;
  desc.win_cache_fp16 = d_win.ptr;
  desc.comp_cache_fp16 = d_comp.ptr;
  desc.block_table = static_cast<const int32_t*>(d_table.ptr);
  desc.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  desc.positions = static_cast<const int32_t*>(d_pos.ptr);
  desc.topk_indices = static_cast<const int32_t*>(d_topk.ptr);
  desc.attn_sink_fp32 = static_cast<const float*>(d_sink.ptr);
  desc.out_fp16 = d_out.ptr;
  desc.workspace = d_ws.ptr;
  desc.workspace_bytes = 16u << 20;
  desc.num_tokens = num_tokens;
  desc.num_q_heads = kHeads;
  desc.head_dim = kDim;
  desc.max_blocks_per_seq = kMaxBlocks;
  desc.block_size = kBlock;
  desc.ratio = kRatio;
  desc.window_size = window;
  desc.topk = topk;
  desc.softmax_scale = kScale;
  REQUIRE_OK(onecat_attn_mla_fp16(sess, &desc, stream));
  const auto out = download<__half>(d_out, q.size(), stream);

  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < out.size(); ++i) {
    const double diff = __half2float(out[i]) - want[i];
    err += diff * diff;
    norm += static_cast<double>(want[i]) * want[i];
  }
  const double rel = std::sqrt(err / norm);
  std::printf("pos %d..%d window %d topk %d: scalar FP16 attention vs CPU %.2e\n", first_pos,
              seq_len - 1, window, topk, rel);
  if (!(rel < 2e-3)) {
    std::fprintf(stderr, "[FAIL] error above limit (2e-3)\n");
    return false;
  }
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  // Window not yet full, window full with a mid-sequence token, and a long window + list that
  // gives the split-K combine several partitions.
  const bool ok = run(sess, 0, 20, 32, 16) && run(sess, 90, 3, 32, 16) &&
                  run(sess, 400, 1, 128, 128) && run(sess, 300, 12, 128, 96);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_mla_attn_scalar_fp16\n" : "[FAIL] test_mla_attn_scalar_fp16\n");
  return ok ? 0 : 1;
}
