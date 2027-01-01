// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Standalone test of `onecat_attn_mla_latent_int8` (latent
// attention over the per-64-group INT8 cache) against a CPU attention in FP64 over
// the dequantised rows it reads and against the scalar kernel, run token by token.
// Scenes: 8 to 96 heads, top-k list with -1 and future positions, shuffled
// physical blocks, decode and prefill, one list and one longer than a compaction
// segment, lists shorter than the split has parts. A masked scene holds the
// cases the kernels must skip: several sequences, a token with a negative
// sequence or position, a list without a valid entry, entries in unmapped
// blocks (-1 in the block table) and beyond the table width.
// What the entry runs is pinned by bytes: for up to 8 tokens the split-K tensor-core
// launch with the part count of this test's own statement of the rule (heads, SM
// count, workspace), for more tokens and without room for two parts the launcher
// without split, and the scalar kernel for q or the cache off the 16-byte grid. A
// token's row has the same bytes whether it is computed alone or with up to 7 others,
// and a list too short for two parts has the bytes of the kernel without split. The entry
// captured into a graph gives them on every launch, and two streams do not disturb
// each other. On
// the Volta library both kernels without split (one and two head groups per CTA) run
// as well: which of them the launcher picks depends on the SM count and on the number
// of tokens, so their bytes must be the same.
// STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/attention/mla_attn_scalar.cuh"
#include "kernels/attention/mla_latent_int8_tc.cuh"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kLatent = 512;
constexpr int kGroups = kLatent / 64;
constexpr int kBlock = 16;
constexpr float kScale = 1.0f / 16.0f;
// Relative RMS error against the CPU attention over the rows the cache holds (FP16 level), per
// scene and per token.
constexpr double kCpuLimit = 2e-3;
constexpr double kScalarLimit = 5e-4;
constexpr uint16_t kPoison = 0x7e7e;  // an FP16 NaN: an element no kernel wrote stays one
// A workspace left from another use: every slot reads as a valid partial result (maximum, sum and
// output about 1.0), so a slot the split kernel does not write changes the row, and the low byte
// is no count of finished parts, so a count taken as it is found does too.
constexpr uint32_t kStalePartial = 0x3f8000ffu;
constexpr size_t kWorkspaceBytes = 64u << 20;
// The entry's rule, stated here on its own: up to 8 tokens the key lists are cut into parts, whose
// number does not depend on the number of tokens and shrinks to what the workspace holds for 8.
constexpr int kSplitTokens = 8;
constexpr int kMaxParts = 8;
// The most parts for `heads` heads, 8 at most. The Turing kernel runs two CTAs per SM and keeps the
// grid of an 8-token call (one CTA per 16 heads and part) within them, but takes 6 parts at least;
// the Volta kernel runs one, keeps that of a 4-token call within them and takes 5 parts at least.
int wanted_parts(int heads, int sm_count) {
#if defined(ONECAT_TARGET_SM75)
  return std::max(6, std::min(kMaxParts, 2 * sm_count / (8 * ((heads + 15) / 16))));
#else
  return std::max(5, std::min(kMaxParts, sm_count / (4 * ((heads + 15) / 16))));
#endif
}
// Bytes of the workspace of `parts` parts and `heads` heads for 8 tokens, by groups of 16 heads:
// softmax maximum, sum and 512 floats per head and part, one 8-byte word per token and group.
size_t split_bytes(int heads, int parts) {
  const size_t groups = static_cast<size_t>(kSplitTokens) * ((heads + 15) / 16);
  return groups * (static_cast<size_t>(parts) * 16 * (kLatent + 2) * sizeof(float) + 8);
}
// Whether a list of `chunks` chunks of 16 visible positions is cut: some number of parts with 8
// chunks each or more must make a call of 8 tokens faster, whose CTAs (one per 16 heads and part) are
// as long as their share of the list and 8 chunks. Volta runs one per SM and then the next; on Turing
// two or more on an SM take 3/4 of their number.
bool list_is_cut(int heads, int chunks, int sm_count, int max_parts = kMaxParts) {
  const auto waves = [&](int parts) {
    const double per_sm = std::ceil(double(kSplitTokens * ((heads + 15) / 16) * parts) / sm_count);
#if defined(ONECAT_TARGET_SM75)
    return std::max(1.0, 0.75 * per_sm);
#else
    return per_sm;
#endif
  };
  const int steps = chunks / 8 * 8;  // the rule looks at whole parts of 8 chunks
  for (int parts = 2; parts <= std::min(max_parts, chunks / 8); ++parts) {
    if (waves(parts) * (double(steps) / parts + 8) < waves(1) * (steps + 8) - 1e-9) return true;
  }
  return false;
}
int expected_parts(int tokens, int heads, int sm_count, size_t workspace_bytes) {
  if (tokens > kSplitTokens) return 1;
  int parts = wanted_parts(heads, sm_count);
  while (parts > 1 && split_bytes(heads, parts) > workspace_bytes) --parts;
  return list_is_cut(heads, 128, sm_count, parts) ? parts : 1;  // 128 chunks: as long as it gets
}
constexpr size_t kOffGrid = 8;  // bytes off the 16-byte grid of the tensor-core loads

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

template <typename T>
std::vector<T> download_at(const void* device, size_t count, OnecatStream stream) {
  std::vector<T> host(count);
  onecat_memcpy_d2h_async(host.data(), device, count * sizeof(T), stream);
  onecat_stream_sync(stream);
  return host;
}

float half_round(float x) { return __half2float(__float2half_rn(x)); }

// Relative RMS error; 0 when both are zero (a token that attends to nothing).
double rel_rms(const float* got, const float* want, size_t count) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double d = got[i] - want[i];
    err += d * d;
    norm += static_cast<double>(want[i]) * want[i];
  }
  return norm > 0.0 ? std::sqrt(err / norm) : (err > 0.0 ? INFINITY : 0.0);
}

std::vector<float> halves(const std::vector<__half>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(v[i]);
  return out;
}

// Sequences with their block tables and the tokens of one launch. `tok_seq` and `tok_pos` may be
// negative; a table entry of -1 is an unmapped block; positions past `max_blocks` blocks are not
// stored (the kernels skip them as well).
struct Scene {
  std::string name;
  int heads;
  int max_blocks;
  int topk;
  std::vector<int> seq_len;
  std::vector<int32_t> table;  // [seqs, max_blocks]
  std::vector<int32_t> tok_seq, tok_pos;
  std::vector<int32_t> topk_list;  // [tokens, topk]

  int tokens() const { return static_cast<int>(tok_seq.size()); }
  int seqs() const { return static_cast<int>(seq_len.size()); }
  // Cache row of position `pos` of sequence `seq`, or -1 when the kernels cannot reach it.
  int row_of(int seq, int pos) const {
    const int block = pos / kBlock;
    if (seq < 0 || pos < 0 || block >= max_blocks) return -1;
    const int phys = table[static_cast<size_t>(seq) * max_blocks + block];
    return phys < 0 ? -1 : phys * kBlock + pos % kBlock;
  }
  // Whether a token's list is cut into more than one part.
  bool cut(int sm_count) const {
    for (int t = 0; t < tokens(); ++t) {
      if (tok_seq[t] < 0 || tok_pos[t] < 0) continue;
      if (list_is_cut(heads, (std::min(topk, tok_pos[t] + 1) + 15) / 16, sm_count)) return true;
    }
    return false;
  }
  // The positions a token reads: list entries that are visible, mapped and in range.
  std::vector<int> visible(int t) const {
    std::vector<int> out;
    if (tok_seq[t] < 0 || tok_pos[t] < 0) return out;
    for (int i = 0; i < topk; ++i) {
      const int k = topk_list[static_cast<size_t>(t) * topk + i];
      if (k >= 0 && k <= tok_pos[t] && row_of(tok_seq[t], k) >= 0) out.push_back(k);
    }
    return out;
  }
};

// Scrambled positions 0..pos (at most topk - 4), then -1 and positions in the future.
std::vector<int32_t> scrambled_list(int pos, int topk, std::mt19937& rng) {
  std::vector<int32_t> list(pos + 1);
  for (int i = 0; i <= pos; ++i) list[i] = i;
  std::shuffle(list.begin(), list.end(), rng);
  list.resize(std::min<size_t>(list.size(), topk - 4));
  for (int32_t extra : {-1, pos + 1, pos + 5, -1}) list.push_back(extra);
  return list;
}

void set_list(Scene& s, int t, std::vector<int32_t> list) {
  list.resize(s.topk, -1);
  std::copy(list.begin(), list.end(),
            s.topk_list.begin() + static_cast<size_t>(t) * s.topk);
}

void add_token(Scene& s, int seq, int pos, const std::vector<int32_t>& list) {
  s.tok_seq.push_back(seq);
  s.tok_pos.push_back(pos);
  s.topk_list.resize(s.topk_list.size() + s.topk, -1);
  set_list(s, s.tokens() - 1, list);
}

// Logical block b of sequence s lives in physical block (s + 1) * max_blocks - 1 - b.
std::vector<int32_t> reversed_table(int seqs, int max_blocks) {
  std::vector<int32_t> table(static_cast<size_t>(seqs) * max_blocks);
  for (int s = 0; s < seqs; ++s)
    for (int b = 0; b < max_blocks; ++b)
      table[static_cast<size_t>(s) * max_blocks + b] = (s + 1) * max_blocks - 1 - b;
  return table;
}

// One sequence; the tokens are its last `num_tokens` positions.
Scene single_sequence(int seq_len, int max_blocks, int topk, int heads, int num_tokens,
                      std::mt19937& rng) {
  Scene s{"single sequence", heads, max_blocks, topk, {seq_len},
          reversed_table(1, max_blocks), {}, {}, {}};
  for (int t = 0; t < num_tokens; ++t) {
    const int pos = seq_len - num_tokens + t;
    add_token(s, 0, pos, scrambled_list(pos, topk, rng));
  }
  return s;
}

// Three sequences and the cases a kernel must skip. The table is 20 blocks wide (320 rows):
// sequences 0 and 2 reach beyond it, block 7 of sequence 0 and blocks 3 and 4 (positions
// 48..79) of sequence 1 are unmapped.
Scene masked(int heads, std::mt19937& rng) {
  constexpr int kWidth = 20, kTopk = 600;
  Scene s{"masked", heads, kWidth, kTopk, {400, 300, 500},
          reversed_table(3, kWidth), {}, {}, {}};
  s.table[0 * kWidth + 7] = -1;
  s.table[1 * kWidth + 3] = -1;
  s.table[1 * kWidth + 4] = -1;
  const auto range = [](int first, int last) {
    std::vector<int32_t> list;
    for (int i = first; i <= last; ++i) list.push_back(i);
    return list;
  };
  add_token(s, 0, 399, scrambled_list(399, kTopk, rng));  // reaches past the table, a hole
  add_token(s, 1, 299, scrambled_list(299, kTopk, rng));  // two unmapped blocks
  add_token(s, 2, 499, scrambled_list(499, kTopk, rng));  // reaches past the table
  add_token(s, 1, 40, scrambled_list(40, kTopk, rng));    // nothing skipped
  add_token(s, -1, 100, scrambled_list(100, kTopk, rng));  // no sequence: zero output
  add_token(s, 0, -1, range(0, 30));                       // no position: zero output
  add_token(s, 1, 120, {});                                // list without an entry
  add_token(s, 1, 80, range(48, 79));                      // every entry in an unmapped block
  add_token(s, 0, 0, {0});                                 // one key
  add_token(s, 2, 330, range(320, 330));                   // every entry past the table
  add_token(s, 2, 200, {5, 5, 5, 7, 200, 200, 9, 7});      // repeated entries
  add_token(s, 2, 40, scrambled_list(40, kTopk, rng));
  std::vector<int32_t> last_only(kTopk, -1);
  last_only.back() = 30;
  add_token(s, 2, 40, last_only);                         // only the last entry of the list
  std::vector<int32_t> behind = range(0, 200);
  behind.resize(kTopk, -1);
  behind.back() = 250;
  add_token(s, 2, 300, behind);                           // two parts, one entry far behind
  add_token(s, 2, 310, {});                                // two parts, both without an entry
  return s;
}

// One sequence, eight tokens whose lists differ: all short (one part) but the last two, which are
// cut. A CTA that stops at the parts of one token alone would leave those without their parts.
Scene uneven(int heads, std::mt19937& rng) {
  constexpr int kWidth = 94, kTopk = 1100;
  Scene s{"uneven", heads, kWidth, kTopk, {1500}, reversed_table(1, kWidth), {}, {}, {}};
  for (const int pos : {10, 40, 90, 120, 160, 200, 900, 1499}) {
    add_token(s, 0, pos, scrambled_list(std::min(pos, kTopk - 4), kTopk, rng));
  }
  return s;
}

// Largest relative error of one token, over the tokens that have visible keys; `zero_ok` is set
// when every token without one is exactly zero.
struct TokenErrors {
  double worst = 0.0;
  bool zero_ok = true;
};

TokenErrors token_errors(const Scene& s, const std::vector<float>& got,
                         const std::vector<float>& want) {
  TokenErrors out;
  const size_t width = static_cast<size_t>(s.heads) * kLatent;
  for (int t = 0; t < s.tokens(); ++t) {
    const float* g = &got[t * width];
    const float* w = &want[t * width];
    if (s.visible(t).empty()) {
      for (size_t i = 0; i < width; ++i) out.zero_ok = out.zero_ok && g[i] == 0.0f;
    } else {
      out.worst = std::max(out.worst, rel_rms(g, w, width));
    }
  }
  return out;
}

// How one arm of a scene runs the attention: the entry, or the tensor-core launcher of the library
// (with `parts` > 1 its split-K launch) and, on Volta, the kernel with one or two
// head groups per CTA.
struct Arm {
  const char* name;
  bool entry;
  int head_groups;  // 0: the launcher's choice
  int parts;        // 1: no split
};

std::vector<Arm> arms_for(int parts) {
  std::vector<Arm> arms = {{"entry", true, 0, 1}, {"tensor-core launcher", false, 0, 1}};
#if !defined(ONECAT_TARGET_SM75)
  arms.push_back({"volta 1 group", false, 1, 1});
  arms.push_back({"volta 2 groups", false, 2, 1});
#endif
  if (parts > 1) arms.push_back({"split launcher", false, 0, parts});
  return arms;
}

// Launches the kernel of `arm` on the stream.
OnecatStatus launch_arm(const Arm& arm, OnecatSession sess, const OnecatMlaLatentInt8Desc& desc,
                        OnecatStream stream) {
  if (arm.entry) return onecat_attn_mla_latent_int8(sess, &desc, stream);
  const onecat::mla_detail::MlaLatentTcArgs args = onecat::mla_detail::make_latent_tc_args(desc);
  const int device = onecat_session_device_id(sess);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (arm.parts == 1) {
#if !defined(ONECAT_TARGET_SM75)
    if (arm.head_groups != 0) {
      return onecat::mla_detail::mla_latent_int8_tc_launch_groups(args, arm.head_groups, device,
                                                                  cu_stream);
    }
#endif
    return onecat::mla_detail::mla_latent_int8_tc_launch(args, device, cu_stream);
  }
  return onecat::mla_detail::mla_latent_int8_tc_split_launch(
      args,
      onecat::mla_detail::tc_partials(desc.workspace, desc.num_tokens, desc.num_q_heads, arm.parts),
      device, cu_stream);
}

// The `count` tokens of `desc` from token `first` on, as a call of their own.
OnecatMlaLatentInt8Desc token_window(const OnecatMlaLatentInt8Desc& desc, int first, int count) {
  OnecatMlaLatentInt8Desc out = desc;
  const size_t row = static_cast<size_t>(first) * desc.num_q_heads * kLatent;
  out.q_fp16 = static_cast<const __half*>(desc.q_fp16) + row;
  out.out_fp16 = static_cast<__half*>(desc.out_fp16) + row;
  out.token_to_seq = desc.token_to_seq + first;
  out.positions = desc.positions + first;
  out.topk_indices = desc.topk_indices + static_cast<size_t>(first) * desc.topk;
  out.num_tokens = count;
  return out;
}

bool run(OnecatSession sess, int sm_count, const Scene& scene) {
  const OnecatStream stream = onecat_session_compute_stream(sess);
  const int heads = scene.heads, num_tokens = scene.tokens();
  std::mt19937 rng(1234u + static_cast<unsigned>(num_tokens));
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  // Source rows: Gaussian, every fourth 64-group with one x20 outlier. The rows the kernels can
  // reach are written to the cache, in one call.
  std::vector<std::vector<__half>> source(scene.seqs());
  std::vector<int32_t> write_seq, write_pos;
  std::vector<__half> written;
  const int rows = scene.seqs() * scene.max_blocks * kBlock;
  for (int seq = 0; seq < scene.seqs(); ++seq) {
    source[seq].resize(static_cast<size_t>(scene.seq_len[seq]) * kLatent);
    for (auto& v : source[seq]) v = __float2half_rn(gauss(rng));
    for (int g = 0; g < scene.seq_len[seq] * kGroups; g += 4) {
      __half& v = source[seq][static_cast<size_t>(g) * 64 + rng() % 64];
      v = __float2half_rn(20.0f * __half2float(v));
    }
    for (int pos = 0; pos < scene.seq_len[seq]; ++pos) {
      const int row = scene.row_of(seq, pos);
      if (row < 0) continue;
      const __half* src = &source[seq][static_cast<size_t>(pos) * kLatent];
      write_seq.push_back(seq);
      write_pos.push_back(pos);
      written.insert(written.end(), src, src + kLatent);
    }
  }
  const int num_written = static_cast<int>(write_pos.size());
  // One row of mapped entries (block 0) on each side of the table: a kernel that reads the row of
  // sequence -1 or of a sequence past the end, or an entry past the table width, finds valid rows
  // there instead of unmapped ones, so its output differs from the empty result.
  std::vector<int32_t> padded_table(scene.max_blocks, 0);
  padded_table.insert(padded_table.end(), scene.table.begin(), scene.table.end());
  padded_table.insert(padded_table.end(), scene.max_blocks, 0);
  // The INT8 cache and its scales sit between guard rows, and every row nobody wrote holds a valid
  // nonzero code with scale 1: a kernel that reads an unmapped row, or the row of a negative block,
  // gets data that changes its output instead of zeros that would hide the mistake.
  constexpr int kGuardRows = 2 * kBlock;
  const size_t cache_rows = static_cast<size_t>(rows) + 2 * kGuardRows;
  Dev d_src(sess, written.size() * 2), d_i8_all(sess, cache_rows * kLatent),
      d_scales_all(sess, cache_rows * kGroups * 4),
      d_table(sess, padded_table.size() * 4),
      d_wseq(sess, num_written * 4), d_wpos(sess, num_written * 4);
  const int32_t* const table_ptr = static_cast<const int32_t*>(d_table.ptr) + scene.max_blocks;
  upload(d_i8_all, std::vector<int8_t>(cache_rows * kLatent, 0x37), stream);
  upload(d_scales_all, std::vector<float>(cache_rows * kGroups, 1.0f), stream);
  void* const i8_base = static_cast<int8_t*>(d_i8_all.ptr) + kGuardRows * kLatent;
  void* const scales_base = static_cast<float*>(d_scales_all.ptr) + kGuardRows * kGroups;
  upload(d_src, written, stream);
  upload(d_table, padded_table, stream);
  upload(d_wseq, write_seq, stream);
  upload(d_wpos, write_pos, stream);
  OnecatPagedLatentInt8WriteDesc write{};
  write.src_fp16 = d_src.ptr;
  write.kv_cache_i8 = i8_base;
  write.kv_scales_fp32 = static_cast<float*>(scales_base);
  write.block_table = table_ptr;
  write.token_to_seq = static_cast<const int32_t*>(d_wseq.ptr);
  write.positions = static_cast<const int32_t*>(d_wpos.ptr);
  write.num_tokens = num_written;
  write.max_blocks_per_seq = scene.max_blocks;
  write.block_size = kBlock;
  write.ratio = 1;
  write.dim = kLatent;
  write.dcp_size = 1;
  write.virtual_dummy_block = -1;
  write.phys_dummy_block = -1;
  REQUIRE_OK(onecat_attn_paged_latent_write_int8(&write, stream));

  // The rows the kernel reads: INT8 code times scale, rounded to FP16.
  const auto codes = download_at<int8_t>(i8_base, static_cast<size_t>(rows) * kLatent, stream);
  const auto scales = download_at<float>(scales_base, static_cast<size_t>(rows) * kGroups, stream);
  const auto dequantised = [&](int seq, int pos, int d) {
    const size_t row = static_cast<size_t>(scene.row_of(seq, pos));
    return half_round(static_cast<float>(codes[row * kLatent + d]) *
                      scales[row * kGroups + d / 64]);
  };

  std::vector<__half> q(static_cast<size_t>(num_tokens) * heads * kLatent);
  for (auto& v : q) v = __float2half_rn(2.0f * gauss(rng));

  // CPU attention over the dequantised rows each token reads.
  std::vector<float> want(q.size(), 0.0f);
  for (int t = 0; t < num_tokens; ++t) {
    const std::vector<int> visible = scene.visible(t);
    for (int h = 0; h < heads && !visible.empty(); ++h) {
      std::vector<double> score(visible.size());
      double peak = -1e300;
      for (size_t i = 0; i < visible.size(); ++i) {
        double dot = 0.0;
        for (int d = 0; d < kLatent; ++d)
          dot += __half2float(q[(static_cast<size_t>(t) * heads + h) * kLatent + d]) *
                 dequantised(scene.tok_seq[t], visible[i], d);
        score[i] = dot * kScale;
        peak = std::max(peak, score[i]);
      }
      double norm = 0.0;
      for (auto& s : score) norm += (s = std::exp(s - peak));
      std::vector<double> row(kLatent, 0.0);
      for (size_t i = 0; i < visible.size(); ++i)
        for (int d = 0; d < kLatent; ++d)
          row[d] += score[i] / norm * dequantised(scene.tok_seq[t], visible[i], d);
      float* dst = &want[(static_cast<size_t>(t) * heads + h) * kLatent];
      for (int d = 0; d < kLatent; ++d) dst[d] = static_cast<float>(row[d]);
    }
  }

  Dev d_q(sess, q.size() * 2), d_q_off(sess, q.size() * 2 + kOffGrid),
      d_seq(sess, scene.tok_seq.size() * 4),
      d_pos(sess, scene.tok_pos.size() * 4), d_topk(sess, scene.topk_list.size() * 4),
      d_out(sess, q.size() * 2), d_ws(sess, kWorkspaceBytes);
  upload(d_q, q, stream);
  void* const q_off = static_cast<uint8_t*>(d_q_off.ptr) + kOffGrid;
  onecat_memcpy_h2d_async(q_off, q.data(), q.size() * 2, stream);
  upload(d_seq, scene.tok_seq, stream);
  upload(d_pos, scene.tok_pos, stream);
  upload(d_topk, scene.topk_list, stream);
  const std::vector<uint16_t> poison(q.size(), kPoison);
  const std::vector<uint32_t> stale(kWorkspaceBytes / sizeof(uint32_t), kStalePartial);
  const auto clear_out = [&] {
    upload(d_out, poison, stream);
    upload(d_ws, stale, stream);
  };

  OnecatMlaLatentInt8Desc desc{};
  desc.q_fp16 = d_q.ptr;
  desc.comp_cache_i8 = i8_base;
  desc.comp_scales_fp32 = static_cast<const float*>(scales_base);
  desc.block_table = table_ptr;
  desc.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  desc.positions = static_cast<const int32_t*>(d_pos.ptr);
  desc.topk_indices = static_cast<const int32_t*>(d_topk.ptr);
  desc.out_fp16 = d_out.ptr;
  desc.workspace = d_ws.ptr;
  desc.workspace_bytes = kWorkspaceBytes;
  desc.num_tokens = num_tokens;
  desc.num_q_heads = heads;
  desc.head_dim = kLatent;
  desc.max_blocks_per_seq = scene.max_blocks;
  desc.block_size = kBlock;
  desc.topk = scene.topk;
  desc.softmax_scale = kScale;

  // The scalar kernel: one call per token with q off the 16-byte grid, which keeps the entry on
  // it, and without split-K workspace.
  OnecatMlaLatentInt8Desc one = desc;
  one.workspace = nullptr;
  one.workspace_bytes = 0;
  one.num_tokens = 1;
  clear_out();
  for (int t = 0; t < num_tokens; ++t) {
    const size_t row = static_cast<size_t>(t) * heads * kLatent;
    one.q_fp16 = static_cast<const __half*>(q_off) + row;
    one.out_fp16 = static_cast<__half*>(d_out.ptr) + row;
    one.token_to_seq = desc.token_to_seq + t;
    one.positions = desc.positions + t;
    one.topk_indices = desc.topk_indices + static_cast<size_t>(t) * scene.topk;
    REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &one, stream));
  }
  const std::vector<__half> scalar_raw = download<__half>(d_out, q.size(), stream);
  const std::vector<float> got_scalar = halves(scalar_raw);
  const TokenErrors scalar = token_errors(scene, got_scalar, want);
  if (!(scalar.worst < kCpuLimit) || !scalar.zero_ok) {
    std::fprintf(stderr, "[FAIL] %s: scalar kernel worst token %.2e (limit %.0e), "
                         "empty tokens zero: %d\n",
                 scene.name.c_str(), scalar.worst, kCpuLimit, scalar.zero_ok);
    return false;
  }

  REQUIRE_OK(onecat_session_bind_thread(sess));
  const int parts = expected_parts(num_tokens, heads, sm_count, kWorkspaceBytes);
  const size_t out_bytes = q.size() * sizeof(__half);
  const auto output = [&](const Arm& arm,
                          const OnecatMlaLatentInt8Desc& call) -> std::vector<__half> {
    clear_out();
    if (launch_arm(arm, sess, call, stream) != ONECAT_OK) {
      std::fprintf(stderr, "[FAIL] %s: %s: '%s'\n", scene.name.c_str(), arm.name,
                   onecat_last_error());
      std::exit(1);
    }
    return download<__half>(d_out, q.size(), stream);
  };
  const auto same = [&](const std::vector<__half>& a, const std::vector<__half>& b) {
    return std::memcmp(a.data(), b.data(), out_bytes) == 0;
  };

  // The entry captured into a graph before any direct call, and the graph launched several times
  // over what the launch before it left in the workspace: the bytes of the direct call every time.
  constexpr int kReplays = 4;
  std::vector<std::vector<__half>> replays;
  {
    OnecatGraphCache cache = nullptr;
    REQUIRE_OK(onecat_graph_cache_create(sess, &cache));
    clear_out();
    onecat_stream_sync(stream);
    REQUIRE_OK(onecat_graph_begin_capture(cache, stream));
    REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &desc, stream));
    REQUIRE_OK(onecat_graph_end_capture(cache, 1, stream));
    for (int i = 0; i < kReplays; ++i) {
      upload(d_out, poison, stream);
      REQUIRE_OK(onecat_graph_launch(cache, 1, stream));
      replays.push_back(download<__half>(d_out, q.size(), stream));
    }
    onecat_graph_cache_destroy(cache);
  }

  std::vector<__half> entry_raw, launcher_raw, split_raw;
  for (const Arm& arm : arms_for(parts)) {
    const std::vector<__half> raw = output(arm, desc);
    if (arm.entry) entry_raw = raw;
    if (!arm.entry && arm.head_groups == 0) (arm.parts == 1 ? launcher_raw : split_raw) = raw;
    // The head groups of a CTA do not change a byte.
    if (arm.head_groups != 0 && !same(raw, launcher_raw)) {
      std::fprintf(stderr, "[FAIL] %s, T=%d, %s: other bytes than the launcher\n",
                   scene.name.c_str(), num_tokens, arm.name);
      return false;
    }
    const auto got = halves(raw);
    const TokenErrors cpu = token_errors(scene, got, want);
    const double aggregate = rel_rms(got.data(), want.data(), got.size());
    const double vs_scalar = rel_rms(got.data(), got_scalar.data(), got.size());
    std::printf("%s, top-k %d, %d heads, T=%d, %s (parts %d): vs CPU on read rows %.2e (worst "
                "token %.2e), vs scalar per token %.2e\n",
                scene.name.c_str(), scene.topk, heads, num_tokens, arm.name,
                arm.entry ? parts : arm.parts, aggregate, cpu.worst, vs_scalar);
    if (!(aggregate < kCpuLimit) || !(cpu.worst < kCpuLimit) || !cpu.zero_ok ||
        !(vs_scalar < kScalarLimit)) {
      std::fprintf(stderr,
                   "[FAIL] %s, T=%d, %s: limits vs CPU %.0e, vs scalar %.0e "
                   "(empty tokens must be exactly zero: %d)\n",
                   scene.name.c_str(), num_tokens, arm.name, kCpuLimit, kScalarLimit,
                   cpu.zero_ok);
      return false;
    }
  }

  for (int i = 0; i < kReplays; ++i) {
    if (!same(replays[i], entry_raw)) {
      std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d: launch %d of the captured entry gives other "
                           "bytes than the direct call\n",
                   scene.name.c_str(), heads, num_tokens, i);
      return false;
    }
  }

  // Two streams of the device at once, each with its own output and workspace.
  {
    OnecatStream second = nullptr;
    REQUIRE_OK(onecat_stream_create(sess, 0, &second));
    Dev d_out2(sess, q.size() * 2), d_ws2(sess, kWorkspaceBytes);
    OnecatMlaLatentInt8Desc other = desc;
    other.out_fp16 = d_out2.ptr;
    other.workspace = d_ws2.ptr;
    clear_out();
    upload(d_out2, poison, second);
    upload(d_ws2, stale, second);
    onecat_stream_sync(stream);
    onecat_stream_sync(second);
    for (int i = 0; i < 16; ++i) {
      REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &desc, stream));
      REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &other, second));
    }
    const bool equal = same(download<__half>(d_out, q.size(), stream), entry_raw) &&
                       same(download<__half>(d_out2, q.size(), second), entry_raw);
    onecat_stream_destroy(second);
    if (!equal) {
      std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d: other bytes with a second stream at work\n",
                   scene.name.c_str(), heads, num_tokens);
      return false;
    }
  }

  // Which kernel the entry runs. The kernels sum in a different order, so their FP16 rows differ.
  if (same(launcher_raw, scalar_raw)) {
    std::fprintf(stderr, "[FAIL] %s, T=%d: the two kernels cannot be told apart by their bytes\n",
                 scene.name.c_str(), num_tokens);
    return false;
  }
  // Cut lists sum in another order than the kernel without split; lists of one part do not.
  if (parts > 1 && same(split_raw, launcher_raw) == scene.cut(sm_count)) {
    std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d: the split launch must %s the bytes of the "
                         "kernel without split\n",
                 scene.name.c_str(), heads, num_tokens, scene.cut(sm_count) ? "differ from" : "give");
    return false;
  }
  if (!same(entry_raw, parts > 1 ? split_raw : launcher_raw)) {
    std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d on %d SMs: the entry does not run the %s "
                         "launcher (parts %d)\n",
                 scene.name.c_str(), heads, num_tokens, sm_count, parts > 1 ? "split" : "tensor-core",
                 parts);
    return false;
  }

  // A row's bytes do not depend on the other tokens of the call: every token alone against the
  // calls of 2 to 8 tokens at the start and at the end of the batch.
  if (num_tokens >= kSplitTokens) {
    const Arm entry{"entry", true, 0, 1};
    const size_t row = static_cast<size_t>(heads) * kLatent;
    std::vector<__half> single(q.size());
    for (int t = 0; t < num_tokens; ++t) {
      const auto raw = output(entry, token_window(desc, t, 1));
      std::memcpy(&single[t * row], &raw[t * row], row * sizeof(__half));
    }
    const TokenErrors alone = token_errors(scene, halves(single), want);
    if (!(alone.worst < kCpuLimit) || !alone.zero_ok) {
      std::fprintf(stderr, "[FAIL] %s, %d heads: tokens alone: worst %.2e vs CPU (limit %.0e), empty "
                           "tokens zero: %d\n",
                   scene.name.c_str(), heads, alone.worst, kCpuLimit, alone.zero_ok);
      return false;
    }
    for (int count = 2; count <= kSplitTokens; ++count) {
      for (int first : {0, num_tokens - count}) {
        const auto raw = output(entry, token_window(desc, first, count));
        for (int t = first; t < first + count; ++t) {
          if (std::memcmp(&raw[t * row], &single[t * row], row * sizeof(__half)) != 0) {
            std::fprintf(stderr, "[FAIL] %s, %d heads: the row of token %d in a call of %d tokens "
                                 "differs from the token alone\n",
                         scene.name.c_str(), heads, t, count);
            return false;
          }
        }
      }
    }
    std::printf("%s, %d heads: rows of 2 to 8 token calls equal the single-token rows\n",
                scene.name.c_str(), heads);

    // The workspace bounds the parts by what 8 tokens need, whatever the call's token count: one
    // byte short of `wanted` parts gives one part less, short of two parts no split.
    const int wanted = wanted_parts(heads, sm_count);
    std::vector<size_t> sizes;
    for (const int p : {wanted, 2}) {
      if (p > 1) sizes.insert(sizes.end(), {split_bytes(heads, p), split_bytes(heads, p) - 1});
    }
    for (const size_t bytes : sizes) {
      OnecatMlaLatentInt8Desc small = token_window(desc, 0, 1);
      small.workspace_bytes = bytes;
      const int held = expected_parts(1, heads, sm_count, bytes);
      const Arm reference{held > 1 ? "split launcher" : "tensor-core launcher", false, 0, held};
      const auto want_raw = output(reference, small);
      const auto raw = output(entry, small);
      if (std::memcmp(raw.data(), want_raw.data(), row * sizeof(__half)) != 0) {
        std::fprintf(stderr, "[FAIL] %s, %d heads: with a workspace of %zu bytes the entry does "
                             "not run %d parts\n",
                     scene.name.c_str(), heads, bytes, held);
        return false;
      }
    }
  }

  // A workspace off the 16-byte grid of the partial results is not used.
  OnecatMlaLatentInt8Desc shifted_ws = desc;
  shifted_ws.workspace = static_cast<uint8_t*>(d_ws.ptr) + kOffGrid;
  shifted_ws.workspace_bytes = kWorkspaceBytes - kOffGrid;
  if (!same(output({"entry", true, 0, 1}, shifted_ws), launcher_raw)) {
    std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d: with a workspace off the 16-byte grid the entry "
                         "must run the tensor-core kernel without split\n",
                 scene.name.c_str(), heads, num_tokens);
    return false;
  }

  // Without a workspace there is no split.
  OnecatMlaLatentInt8Desc bare = desc;
  bare.workspace = nullptr;
  bare.workspace_bytes = 0;
  if (!same(output({"entry", true, 0, 1}, bare), launcher_raw)) {
    std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d: without a workspace the entry must run the "
                         "tensor-core kernel without split\n",
                 scene.name.c_str(), heads, num_tokens);
    return false;
  }

  // Cache rows or q off the 16-byte grid (copies shifted by 8 bytes): the tensor-core kernels
  // load them in 16-byte vectors, so the entry stays on the scalar kernel. More than 8 tokens
  // run it without split-K, which gives the bytes of the token-by-token reference; fewer
  // tokens give bytes that differ from the tensor-core ones and stay within the limit.
  const size_t cache_bytes = cache_rows * kLatent;
  Dev d_i8_off(sess, cache_bytes + kOffGrid);
  int8_t* const i8_off = static_cast<int8_t*>(d_i8_off.ptr) + kOffGrid;
  const auto all_codes = download_at<int8_t>(d_i8_all.ptr, cache_bytes, stream);
  onecat_memcpy_h2d_async(i8_off, all_codes.data(), cache_bytes, stream);
  struct Shifted {
    const char* name;
    const void* q;
    const void* cache;
  };
  const Shifted shifted[] = {{"cache", d_q.ptr, i8_off + kGuardRows * kLatent},
                             {"q", q_off, i8_base}};
  for (const Shifted& sh : shifted) {
    OnecatMlaLatentInt8Desc off = desc;
    off.q_fp16 = sh.q;
    off.comp_cache_i8 = sh.cache;
    const std::vector<__half> raw = output({"entry", true, 0, 1}, off);
    const bool is_launcher = same(raw, launcher_raw) || (parts > 1 && same(raw, split_raw));
    const bool is_scalar = same(raw, scalar_raw);
    const auto got = halves(raw);
    const double vs_scalar = rel_rms(got.data(), got_scalar.data(), got.size());
    std::printf("%s, T=%d, %s 8 bytes off the 16-byte grid: vs scalar per token %.2e, "
                "scalar bytes %d, tensor-core bytes %d\n",
                scene.name.c_str(), num_tokens, sh.name, vs_scalar, is_scalar, is_launcher);
    if (is_launcher || !(vs_scalar < kScalarLimit) || (num_tokens > kSplitTokens && !is_scalar)) {
      std::fprintf(stderr, "[FAIL] %s, T=%d: with %s off the 16-byte grid the entry must run "
                           "the scalar kernel\n",
                   scene.name.c_str(), num_tokens, sh.name);
      return false;
    }
  }

  desc.head_dim = 256;
  if (onecat_attn_mla_latent_int8(sess, &desc, stream) != ONECAT_ERR_INVALID_ARG) {
    std::fprintf(stderr, "[FAIL] head_dim 256 must be rejected\n");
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
  std::mt19937 rng(20261218u);
  const auto short_list = [&](int heads, int tokens) {
    return single_sequence(200, 13, 220, heads, tokens, rng);
  };
  const auto long_list = [&](int heads, int tokens) {  // three compaction segments
    return single_sequence(1500, 94, 1100, heads, tokens, rng);
  };
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                             onecat_session_device_id(sess)) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] the device does not report its SM count\n");
    return 1;
  }
  // Lists on both sides of the shortest one that is cut (16 chunks).
  const auto edge_list = [&](int heads, int tokens) {
    return single_sequence(244, 16, 300, heads, tokens, rng);
  };
  // 256 positions or a few less: the Volta kernel cuts them for 64 heads and leaves them whole for 96,
  // where two parts would take a call of 8 tokens a second wave.
  const auto middle_list = [&](int heads, int tokens) {
    return single_sequence(256, 16, 300, heads, tokens, rng);
  };
  // Lists shorter than the split has parts: parts without a key.
  const auto tiny_list = [&](int heads, int tokens) {
    return single_sequence(tokens + 6, 4, 40, heads, tokens, rng);
  };
  bool ok = run(sess, sm_count, short_list(64, 1)) && run(sess, sm_count, short_list(64, 2)) &&
            run(sess, sm_count, short_list(64, 4)) && run(sess, sm_count, short_list(8, 8)) &&
            run(sess, sm_count, short_list(8, 9)) && run(sess, sm_count, short_list(64, 40)) &&
            run(sess, sm_count, short_list(12, 40)) && run(sess, sm_count, long_list(64, 24)) &&
            run(sess, sm_count, long_list(12, 17)) && run(sess, sm_count, masked(64, rng)) &&
            run(sess, sm_count, masked(12, rng)) && run(sess, sm_count, long_list(64, 8)) &&
            run(sess, sm_count, long_list(32, 9)) && run(sess, sm_count, long_list(96, 8)) &&
            run(sess, sm_count, middle_list(96, 8)) && run(sess, sm_count, middle_list(64, 8)) &&
            run(sess, sm_count, tiny_list(32, 1)) && run(sess, sm_count, tiny_list(32, 8)) &&
            run(sess, sm_count, edge_list(32, 9)) && run(sess, sm_count, edge_list(64, 8)) &&
            run(sess, sm_count, uneven(96, rng)) && run(sess, sm_count, uneven(64, rng)) &&
            run(sess, sm_count, long_list(128, 8));
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_mla_latent_int8\n" : "[FAIL] test_mla_latent_int8\n");
  return ok ? 0 : 1;
}
