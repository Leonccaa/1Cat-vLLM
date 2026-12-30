// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Standalone test of `onecat_attn_mla_latent_int8` (latent
// attention over the per-64-group INT8 cache) against a CPU attention over the
// dequantised rows it reads and against the scalar kernel, run token by token.
// Scenes: 64 and 12 heads, top-k list with -1 and future positions, shuffled
// physical blocks, decode (split-K) and prefill (tensor-core kernels), one
// list and one longer than a compaction segment. A masked scene holds the
// cases the kernels must skip: several sequences, a token with a negative
// sequence or position, a list without a valid entry, entries in unmapped
// blocks (-1 in the block table) and beyond the table width.
// Every scene also runs the tensor-core launcher directly, which pins the
// kernel the entry picks: the scalar kernel while its split-K launch is small
// for the device (scenes on both sides of the two bounds, from the device's SM
// count), the launcher's beyond it, for more than 8 tokens and without a
// workspace, and the scalar kernel again for q or the cache off the 16-byte
// grid. On the Volta library it runs both of its kernels (one and two head
// groups per CTA) as well: which of them the launcher picks depends on the SM
// count.
// STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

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
// The entry's rule, stated here on its own: the scalar kernel splits the key lists of up to 8
// tokens, 8 heads per CTA, into 8 parts (16 for one and two tokens) and runs while
// tokens * ceil(heads / 8) * parts is at most the SM count (three times the SM count with 16).
constexpr int kSplitTokens = 8;
constexpr int kScalarHeads = 8;
constexpr int scalar_parts(int tokens) { return tokens <= 2 ? 16 : 8; }
constexpr int scalar_ctas_per_sm(int tokens) { return tokens <= 2 ? 3 : 1; }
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

// How one arm of a scene runs the attention: the entry, the tensor-core launcher of the library
// (the kernel the entry hands a batch to) or a Volta kernel with one or two head groups per CTA.
constexpr int kEntry = -1;
constexpr int kLauncher = 0;
struct Arm {
  const char* name;
  int head_groups;  // kEntry, kLauncher or the head groups per CTA of the Volta kernel
};
#if defined(ONECAT_TARGET_SM75)
constexpr Arm kArms[] = {{"entry", kEntry}, {"tensor-core launcher", kLauncher}};
#else
constexpr Arm kArms[] = {{"entry", kEntry},
                         {"tensor-core launcher", kLauncher},
                         {"volta 1 group", 1},
                         {"volta 2 groups", 2}};
#endif

// Launches the kernel of `arm` on the stream.
OnecatStatus launch_arm(const Arm& arm, OnecatSession sess, const OnecatMlaLatentInt8Desc& desc,
                        OnecatStream stream) {
  if (arm.head_groups == kEntry) return onecat_attn_mla_latent_int8(sess, &desc, stream);
  const onecat::mla_detail::MlaLatentTcArgs args = onecat::mla_detail::make_latent_tc_args(desc);
  const int device = onecat_session_device_id(sess);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
#if !defined(ONECAT_TARGET_SM75)
  if (arm.head_groups != kLauncher) {
    return onecat::mla_detail::mla_latent_int8_tc_launch_groups(args, arm.head_groups, device,
                                                                cu_stream);
  }
#endif
  return onecat::mla_detail::mla_latent_int8_tc_launch(args, device, cu_stream);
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
      std::vector<float> score(visible.size());
      float peak = -1e30f;
      for (size_t i = 0; i < visible.size(); ++i) {
        float dot = 0.0f;
        for (int d = 0; d < kLatent; ++d)
          dot += __half2float(q[(static_cast<size_t>(t) * heads + h) * kLatent + d]) *
                 dequantised(scene.tok_seq[t], visible[i], d);
        score[i] = dot * kScale;
        peak = std::max(peak, score[i]);
      }
      float norm = 0.0f;
      for (auto& s : score) norm += (s = std::exp(s - peak));
      float* dst = &want[(static_cast<size_t>(t) * heads + h) * kLatent];
      for (size_t i = 0; i < visible.size(); ++i)
        for (int d = 0; d < kLatent; ++d)
          dst[d] += score[i] / norm * dequantised(scene.tok_seq[t], visible[i], d);
    }
  }

  Dev d_q(sess, q.size() * 2), d_q_off(sess, q.size() * 2 + kOffGrid),
      d_seq(sess, scene.tok_seq.size() * 4),
      d_pos(sess, scene.tok_pos.size() * 4), d_topk(sess, scene.topk_list.size() * 4),
      d_out(sess, q.size() * 2), d_ws(sess, 16u << 20);
  upload(d_q, q, stream);
  void* const q_off = static_cast<uint8_t*>(d_q_off.ptr) + kOffGrid;
  onecat_memcpy_h2d_async(q_off, q.data(), q.size() * 2, stream);
  upload(d_seq, scene.tok_seq, stream);
  upload(d_pos, scene.tok_pos, stream);
  upload(d_topk, scene.topk_list, stream);
  const std::vector<uint16_t> poison(q.size(), kPoison);
  const auto clear_out = [&] { upload(d_out, poison, stream); };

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
  desc.workspace_bytes = 16u << 20;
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
  std::vector<__half> entry_raw, launcher_raw;
  for (const Arm& arm : kArms) {
    clear_out();
    REQUIRE_OK(launch_arm(arm, sess, desc, stream));
    const std::vector<__half> raw = download<__half>(d_out, q.size(), stream);
    if (arm.head_groups == kEntry) entry_raw = raw;
    if (arm.head_groups == kLauncher) launcher_raw = raw;
    const auto got = halves(raw);
    const TokenErrors cpu = token_errors(scene, got, want);
    const double aggregate = rel_rms(got.data(), want.data(), got.size());
    const double vs_scalar = rel_rms(got.data(), got_scalar.data(), got.size());
    std::printf("%s, top-k %d, %d heads, T=%d, %s: vs CPU on read rows %.2e (worst token %.2e), "
                "vs scalar per token %.2e\n",
                scene.name.c_str(), scene.topk, heads, num_tokens, arm.name, aggregate,
                cpu.worst, vs_scalar);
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

  // Which kernel the entry runs. The two kernels sum in a different order, so their FP16 rows
  // differ: the launcher's bytes are the tensor-core kernel, anything else the scalar one.
  const size_t out_bytes = q.size() * sizeof(__half);
  if (std::memcmp(launcher_raw.data(), scalar_raw.data(), out_bytes) == 0) {
    std::fprintf(stderr, "[FAIL] %s, T=%d: the two kernels cannot be told apart by their bytes\n",
                 scene.name.c_str(), num_tokens);
    return false;
  }
  const bool scalar_expected =
      num_tokens <= kSplitTokens &&
      num_tokens * ((heads + kScalarHeads - 1) / kScalarHeads) * scalar_parts(num_tokens) <=
          scalar_ctas_per_sm(num_tokens) * sm_count;
  const bool entry_is_launcher =
      std::memcmp(entry_raw.data(), launcher_raw.data(), out_bytes) == 0;
  std::printf("%s, %d heads, T=%d on %d SMs: the entry runs the %s kernel\n", scene.name.c_str(),
              heads, num_tokens, sm_count, entry_is_launcher ? "tensor-core" : "scalar");
  if (entry_is_launcher == scalar_expected) {
    std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d on %d SMs: the entry %s the tensor-core "
                         "kernel\n",
                 scene.name.c_str(), heads, num_tokens, sm_count,
                 entry_is_launcher ? "ran" : "did not run");
    return false;
  }

  if (scalar_expected) {
    // Without a workspace the scalar kernel cannot split: the tensor-core kernel runs.
    OnecatMlaLatentInt8Desc bare = desc;
    bare.workspace = nullptr;
    bare.workspace_bytes = 0;
    clear_out();
    REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &bare, stream));
    const std::vector<__half> raw = download<__half>(d_out, q.size(), stream);
    if (std::memcmp(raw.data(), launcher_raw.data(), out_bytes) != 0) {
      std::fprintf(stderr, "[FAIL] %s, %d heads, T=%d: without a workspace the entry must run "
                           "the tensor-core kernel\n",
                   scene.name.c_str(), heads, num_tokens);
      return false;
    }
  } else {
    // Cache rows or q off the 16-byte grid (copies shifted by 8 bytes): the tensor-core kernels
    // load them in 16-byte vectors, so the entry stays on the scalar kernel. More than 8 tokens
    // run it without split-K, which gives the bytes of the token-by-token reference; fewer
    // tokens give bytes that differ from the launcher's and stay within the limit.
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
    for (const Shifted& s : shifted) {
      OnecatMlaLatentInt8Desc off = desc;
      off.q_fp16 = s.q;
      off.comp_cache_i8 = s.cache;
      clear_out();
      REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &off, stream));
      const std::vector<__half> raw = download<__half>(d_out, q.size(), stream);
      const bool is_launcher = std::memcmp(raw.data(), launcher_raw.data(), out_bytes) == 0;
      const bool is_scalar = std::memcmp(raw.data(), scalar_raw.data(), out_bytes) == 0;
      const auto got = halves(raw);
      const double vs_scalar = rel_rms(got.data(), got_scalar.data(), got.size());
      std::printf("%s, T=%d, %s 8 bytes off the 16-byte grid: vs scalar per token %.2e, "
                  "scalar bytes %d, launcher bytes %d\n",
                  scene.name.c_str(), num_tokens, s.name, vs_scalar, is_scalar, is_launcher);
      if (is_launcher || !(vs_scalar < kScalarLimit) ||
          (num_tokens > kSplitTokens && !is_scalar)) {
        std::fprintf(stderr, "[FAIL] %s, T=%d: with %s off the 16-byte grid the entry must run "
                             "the scalar kernel\n",
                     scene.name.c_str(), num_tokens, s.name);
        return false;
      }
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
  // The most heads whose split-K launch of `tokens` tokens the entry leaves to the scalar kernel
  // on this device; 8 more heads are the first launch beyond it.
  const auto edge_heads = [&](int tokens) {
    return kScalarHeads *
           (scalar_ctas_per_sm(tokens) * sm_count / (scalar_parts(tokens) * tokens));
  };
  bool ok = run(sess, sm_count, short_list(64, 1)) && run(sess, sm_count, short_list(64, 2)) &&
            run(sess, sm_count, short_list(64, 4)) && run(sess, sm_count, short_list(8, 8)) &&
            run(sess, sm_count, short_list(8, 9)) && run(sess, sm_count, short_list(64, 40)) &&
            run(sess, sm_count, short_list(12, 40)) && run(sess, sm_count, long_list(64, 24)) &&
            run(sess, sm_count, long_list(12, 17)) && run(sess, sm_count, masked(64, rng)) &&
            run(sess, sm_count, masked(12, rng));
  for (int tokens : {1, 2, 3}) {
    if (edge_heads(tokens) == 0) continue;  // fewer SMs than one head group's parts
    ok = ok && run(sess, sm_count, short_list(edge_heads(tokens), tokens)) &&
         run(sess, sm_count, short_list(edge_heads(tokens) + kScalarHeads, tokens));
  }
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_mla_latent_int8\n" : "[FAIL] test_mla_latent_int8\n");
  return ok ? 0 : 1;
}
