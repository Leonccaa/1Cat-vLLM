// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — INT8 KV tests for MLA models (SM70 real silicon).
//
//   S1  onecat_attn_paged_latent_write_int8 for the MLA shapes (dim 512 / ratio 1
//       latent, dim 128 / ratio 4 indexer pool): int8 values and scales bit-equal
//       to a CPU reference, block/pool boundaries, mixed physical blocks, rewrites.
//   S4  Indexer pool in INT8 (32 heads, dim 128, page 4, ratio 4):
//       onecat_attn_mla_index_score_int8_dcp Mode A + FP16 top-k against today's
//       FP16-pool FP32 scorer, plus the V1 encoding (e4m3 with a power-of-two scale
//       per 64) as the quality yardstick for the top-2048 pool selection.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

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
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT(cond, ...)                                       \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                        \
      std::fprintf(stderr, "\n");                               \
      ++g_failures;                                             \
    }                                                           \
  } while (0)

#define MUST_OK(expr)                                                      \
  do {                                                                     \
    const OnecatStatus _st = (expr);                                       \
    if (_st != ONECAT_OK) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n",     \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),       \
                   onecat_last_error());                                   \
      ++g_failures;                                                        \
      return;                                                              \
    }                                                                      \
  } while (0)

constexpr int kPoolDim = 128;
constexpr int kLatentDim = 512;
constexpr int kBlockSize = 16;
constexpr int kPoolRatio = 4;
constexpr int kPageComp = kBlockSize / kPoolRatio;
constexpr int kHeads = 32;
constexpr int kTopk = 2048;

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s), bytes(nbytes) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes, onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(DevBuf&& o) noexcept : sess(o.sess), ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
void upload(const Ctx& c, DevBuf& dst, const std::vector<T>& src) {
  if (onecat_memcpy_h2d_async(dst.ptr, src.data(), src.size() * sizeof(T), c.stream) != ONECAT_OK ||
      onecat_stream_sync(c.stream) != ONECAT_OK) {
    std::fprintf(stderr, "h2d failed: %s\n", onecat_last_error());
    std::exit(2);
  }
}

template <typename T>
std::vector<T> download(const Ctx& c, const DevBuf& src, size_t count) {
  std::vector<T> out(count);
  if (onecat_memcpy_d2h_async(out.data(), src.ptr, count * sizeof(T), c.stream) != ONECAT_OK ||
      onecat_stream_sync(c.stream) != ONECAT_OK) {
    std::fprintf(stderr, "d2h failed: %s\n", onecat_last_error());
    std::exit(2);
  }
  return out;
}

template <typename T>
DevBuf make_dev(const Ctx& c, const std::vector<T>& v) {
  DevBuf b(c.sess, v.size() * sizeof(T));
  upload(c, b, v);
  return b;
}

// ---------------------------------------------------------------------------
// CPU references
// ---------------------------------------------------------------------------

// Same float expressions as mla_paged_latent_write_int8_kernel (mla_dcp_int8.cu).
void encode_int8_group(const float* x, int8_t* q, float* scale) {
  float amax = 0.0f;
  for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(x[i]));
  *scale = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
  const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  for (int i = 0; i < 64; ++i) {
    const int v = static_cast<int>(std::nearbyintf(x[i] * inv));
    q[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
  }
}

// V1 encoding (fp8_kv.py): e4m3fn, scale = 2^ceil(log2(max(amax, 1e-4) / 448)).
struct E4m3Table {
  std::vector<float> value;  // codes 0..126 (127 is NaN), ascending
  E4m3Table() {
    for (int c = 0; c < 127; ++c) {
      const int e = c >> 3, m = c & 7;
      value.push_back(e == 0 ? m * std::ldexp(1.0f, -9)
                             : (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
    }
  }
  float round(float x) const {  // round to nearest even code
    const float ax = std::min(std::fabs(x), 448.0f);
    const size_t hi = std::lower_bound(value.begin(), value.end(), ax) - value.begin();
    if (hi == 0) return std::copysign(0.0f, x);
    const size_t lo = hi - 1;
    const float dl = ax - value[lo], dh = value[hi] - ax;
    const size_t pick = (dl < dh) ? lo : ((dh < dl) ? hi : ((lo & 1) == 0 ? lo : hi));
    return std::copysign(value[pick], x);
  }
};

void roundtrip_e4m3_group(const E4m3Table& t, const float* x, float* out) {
  float amax = 0.0f;
  for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(x[i]));
  amax = std::max(amax, 1.0e-4f);
  const float scale = std::exp2(std::ceil(std::log2(amax / 448.0f)));
  for (int i = 0; i < 64; ++i) {
    const float q = std::max(-448.0f, std::min(448.0f, x[i] / scale));
    out[i] = t.round(q) * scale;
  }
}

// ---------------------------------------------------------------------------
// S1: INT8 write kernel
// ---------------------------------------------------------------------------

struct WriteCase {
  int dim, ratio, num_seqs, max_blocks, phys_blocks;
  std::vector<int32_t> block_table, token_seq, token_pos;
  std::vector<__half> src;
};

std::vector<__half> random_rows(std::mt19937_64& rng, int rows, int dim) {
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<__half> v(static_cast<size_t>(rows) * dim);
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < dim / 64; ++g) {
      // Group magnitude spans 4 decades; one group in 11 is exactly zero (scale branch).
      const float mag = std::pow(10.0f, static_cast<float>((r * 7 + g * 3) % 9) - 4.0f);
      const bool zero = ((r + g) % 11) == 0;
      for (int i = 0; i < 64; ++i)
        v[static_cast<size_t>(r) * dim + g * 64 + i] = __float2half_rn(zero ? 0.0f : gauss(rng) * mag);
    }
  return v;
}

bool token_written(const WriteCase& w, int t, int block_size, int64_t* dst_row) {
  const int pos = w.token_pos[t], seq = w.token_seq[t];
  if (pos < 0 || (pos + 1) % w.ratio != 0 || seq < 0) return false;
  const int lb = pos / block_size;
  if (lb >= w.max_blocks) return false;
  const int vb = w.block_table[static_cast<size_t>(seq) * w.max_blocks + lb];
  if (vb < 0) return false;
  *dst_row = static_cast<int64_t>(vb) * (block_size / w.ratio) + (pos % block_size) / w.ratio;
  return true;
}

void test_write_kernel(const Ctx& c, int dim, int ratio) {
  std::mt19937_64 rng(1000u + dim + ratio);
  WriteCase w{dim, ratio, 3, 8, 40, {}, {}, {}, {}};
  const int lens[3] = {100, 57, 128};
  std::vector<int32_t> perm(w.phys_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);  // mixed, non-monotonic physical blocks
  w.block_table.assign(static_cast<size_t>(w.num_seqs) * w.max_blocks, -1);
  int next = 0;
  for (int s = 0; s < w.num_seqs; ++s)
    for (int lb = 0; lb < (lens[s] + kBlockSize - 1) / kBlockSize; ++lb)
      w.block_table[static_cast<size_t>(s) * w.max_blocks + lb] = perm[next++];
  for (int s = 0; s < w.num_seqs; ++s)
    for (int p = 0; p < lens[s]; ++p) {
      w.token_seq.push_back(s);
      w.token_pos.push_back(p);
    }
  // Tokens the kernel must skip: pos < 0, seq < 0, block index beyond the table,
  // and a block that is -1 (seq 1 has 4 blocks; pos 70 is in logical block 4).
  const int skipped[4][2] = {{0, -1}, {-1, 7}, {0, w.max_blocks * kBlockSize + 3}, {1, 70 + (ratio - 1) - 70 % ratio}};
  for (const auto& sk : skipped) {
    w.token_seq.push_back(sk[0]);
    w.token_pos.push_back(sk[1]);
  }
  const int n = static_cast<int>(w.token_pos.size());
  w.src = random_rows(rng, n, dim);

  const size_t rows = static_cast<size_t>(w.phys_blocks) * (kBlockSize / ratio);
  const int groups = dim / 64;
  std::vector<int8_t> exp_q(rows * dim, 0x5A);
  std::vector<float> exp_s(rows * groups, 12345.0f);
  DevBuf d_q(c.sess, exp_q.size()), d_s(c.sess, exp_s.size() * 4);
  upload(c, d_q, exp_q);
  upload(c, d_s, exp_s);  // sentinels: a row the kernel must not touch stays 0x5A / 12345
  DevBuf d_bt = make_dev(c, w.block_table), d_seq = make_dev(c, w.token_seq), d_pos = make_dev(c, w.token_pos);
  DevBuf d_src(c.sess, w.src.size() * 2);
  OnecatPagedLatentInt8WriteDesc desc{};
  desc.src_fp16 = d_src.ptr;
  desc.kv_cache_i8 = d_q.ptr;
  desc.kv_scales_fp32 = static_cast<float*>(d_s.ptr);
  desc.block_table = static_cast<const int32_t*>(d_bt.ptr);
  desc.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  desc.positions = static_cast<const int32_t*>(d_pos.ptr);
  desc.num_tokens = n;
  desc.max_blocks_per_seq = w.max_blocks;
  desc.block_size = kBlockSize;
  desc.ratio = ratio;
  desc.dim = dim;
  desc.dcp_size = 1;
  desc.dcp_rank = 0;
  desc.virtual_dummy_block = -1;
  desc.phys_dummy_block = -1;

  auto apply_cpu = [&](int first_token) {
    for (int t = first_token; t < n; ++t) {
      int64_t row = 0;
      if (!token_written(w, t, kBlockSize, &row)) continue;
      for (int g = 0; g < groups; ++g) {
        float x[64];
        for (int i = 0; i < 64; ++i) x[i] = __half2float(w.src[static_cast<size_t>(t) * dim + g * 64 + i]);
        encode_int8_group(x, &exp_q[row * dim + g * 64], &exp_s[row * groups + g]);
      }
    }
  };
  auto compare = [&](const char* phase) {
    const auto got_q = download<int8_t>(c, d_q, exp_q.size());
    const auto got_s = download<float>(c, d_s, exp_s.size());
    EXPECT(std::memcmp(got_q.data(), exp_q.data(), exp_q.size()) == 0, "write dim %d ratio %d %s: int8 values differ", dim, ratio, phase);
    EXPECT(std::memcmp(got_s.data(), exp_s.data(), exp_s.size() * 4) == 0, "write dim %d ratio %d %s: scales differ", dim, ratio, phase);
  };

  upload(c, d_src, w.src);
  MUST_OK(onecat_attn_paged_latent_write_int8(&desc, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  apply_cpu(0);
  compare("first write");

  // Second launch: the same positions of seq 1 from pos 20 on get new data; every
  // other row keeps its first value.
  const auto fresh = random_rows(rng, n, dim);
  for (int t = 0; t < n; ++t)
    if (w.token_seq[t] == 1 && w.token_pos[t] >= 20)
      std::memcpy(&w.src[static_cast<size_t>(t) * dim], &fresh[static_cast<size_t>(t) * dim], dim * 2);
  std::vector<int32_t> seq2 = w.token_seq;
  for (int t = 0; t < n; ++t)
    if (!(w.token_seq[t] == 1 && w.token_pos[t] >= 20)) seq2[t] = -1;  // not rewritten
  upload(c, d_src, w.src);
  upload(c, d_seq, seq2);
  MUST_OK(onecat_attn_paged_latent_write_int8(&desc, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  const std::vector<int32_t> seq_all = w.token_seq;
  w.token_seq = seq2;
  apply_cpu(0);
  w.token_seq = seq_all;
  compare("rewrite");
  std::printf("[S1] write int8 dim %d ratio %d: bit-equal (first write + rewrite)\n", dim, ratio);
}

void test_ratio_gates(const Ctx& c) {
  // Unsupported ratios stay rejected; ratio 4 Mode B (needs page % 8, no test) too.
  DevBuf dummy(c.sess, 4096);
  OnecatPagedLatentInt8WriteDesc wd{};
  wd.src_fp16 = wd.kv_cache_i8 = dummy.ptr;
  wd.kv_scales_fp32 = static_cast<float*>(dummy.ptr);
  wd.block_table = wd.token_to_seq = wd.positions = static_cast<const int32_t*>(dummy.ptr);
  wd.num_tokens = 1;
  wd.max_blocks_per_seq = 1;
  wd.block_size = 16;
  wd.dim = 128;
  wd.dcp_size = 1;
  wd.ratio = 8;
  EXPECT(onecat_attn_paged_latent_write_int8(&wd, c.stream) == ONECAT_ERR_INVALID_ARG, "write ratio 8 must be rejected");
  wd.ratio = 3;
  EXPECT(onecat_attn_paged_latent_write_int8(&wd, c.stream) == ONECAT_ERR_INVALID_ARG, "write ratio 3 must be rejected");

  OnecatMlaIndexInt8Desc id{};
  id.q_idx_fp16 = id.k_idx_cache_i8 = id.out_scores_fp16 = dummy.ptr;
  id.k_idx_scales_fp32 = id.q_weights_fp32 = static_cast<const float*>(dummy.ptr);
  id.block_table = id.token_to_seq = id.positions = id.cand_blocks = static_cast<const int32_t*>(dummy.ptr);
  id.num_rows = 1;
  id.score_stride = 8;
  id.idx_heads = 32;
  id.page_size_comp = 8;
  id.max_blocks_per_seq = 1;
  id.num_cand_blocks = 1;
  id.dcp_size = 1;
  id.ratio = 4;
  EXPECT(onecat_attn_mla_index_score_int8_dcp(c.sess, &id, c.stream) == ONECAT_ERR_INVALID_ARG, "score int8 Mode B ratio 4 must be rejected");
  id.cand_blocks = nullptr;
  id.ratio = 8;
  EXPECT(onecat_attn_mla_index_score_int8_dcp(c.sess, &id, c.stream) == ONECAT_ERR_INVALID_ARG, "score int8 ratio 8 must be rejected");

  OnecatMlaTopkCausalDesc td{};
  td.scores = dummy.ptr;
  td.positions = static_cast<const int32_t*>(dummy.ptr);
  td.out_topk_i32 = static_cast<int32_t*>(dummy.ptr);
  td.num_rows = 1;
  td.max_comp_len = 8;
  td.max_pages_cap = 8;
  td.topk = 4;
  td.ratio = 8;
  EXPECT(onecat_attn_mla_index_topk_causal_fp16(&td, c.stream) == ONECAT_ERR_INVALID_ARG, "topk fp16 ratio 8 must be rejected");
  std::printf("[S1/S4] ratio gates: unsupported ratios and Mode B ratio 4 rejected\n");
}

// ---------------------------------------------------------------------------
// S4: indexer pool selection
// ---------------------------------------------------------------------------

struct Rows {
  std::vector<int32_t> seq, pos;
  void add(int s, int p) {
    seq.push_back(s);
    pos.push_back(p);
  }
  int size() const { return static_cast<int>(pos.size()); }
};

// Pool keys: N(0,1); 5 % of the 64-groups carry two channels scaled by 10 (outlier
// channels). Rounded to FP16, i.e. what today's FP16 pool stores.
std::vector<__half> make_pool_keys(std::mt19937_64& rng, int pools) {
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::uniform_real_distribution<float> unif(0.0f, 1.0f);
  std::vector<__half> keys(static_cast<size_t>(pools) * kPoolDim);
  for (int p = 0; p < pools; ++p)
    for (int g = 0; g < 2; ++g) {
      float x[64];
      for (float& v : x) v = gauss(rng);
      if (unif(rng) < 0.05f) {
        x[rng() % 64] *= 10.0f;
        x[rng() % 64] *= 10.0f;
      }
      for (int i = 0; i < 64; ++i) keys[static_cast<size_t>(p) * kPoolDim + g * 64 + i] = __float2half_rn(x[i]);
    }
  return keys;
}

struct Overlap {
  double mean = 1.0, min = 1.0;
  int rows = 0, exact_rows = 0;
  bool exact_ok = true, valid = true;
};

// Fraction of the reference selection also chosen by `cand`, per row. Rows whose
// visible pool count is <= topk must match the reference list exactly.
Overlap compare_topk(const std::vector<int32_t>& ref, const std::vector<int32_t>& cand,
                     const std::vector<int>& visible) {
  Overlap o;
  o.rows = static_cast<int>(visible.size());
  double sum = 0.0;
  for (int r = 0; r < o.rows; ++r) {
    const int32_t* a = &ref[static_cast<size_t>(r) * kTopk];
    const int32_t* b = &cand[static_cast<size_t>(r) * kTopk];
    if (visible[r] <= kTopk) {
      ++o.exact_rows;
      if (std::memcmp(a, b, kTopk * 4) != 0) o.exact_ok = false;
    }
    std::vector<int32_t> sa, sb;
    for (int i = 0; i < kTopk; ++i) {
      if (a[i] >= 0) sa.push_back(a[i]);
      if (b[i] >= 0) sb.push_back(b[i]);
      if (b[i] >= visible[r]) o.valid = false;
    }
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    if (std::adjacent_find(sb.begin(), sb.end()) != sb.end() || sa.size() != sb.size()) o.valid = false;
    std::vector<int32_t> common;
    std::set_intersection(sa.begin(), sa.end(), sb.begin(), sb.end(), std::back_inserter(common));
    const double frac = sa.empty() ? 1.0 : static_cast<double>(common.size()) / sa.size();
    sum += frac;
    o.min = std::min(o.min, frac);
  }
  o.mean = sum / std::max(1, o.rows);
  return o;
}

struct IndexCase {
  Ctx c;
  std::vector<int> lens;  // tokens per sequence, multiples of kBlockSize
  Rows rows;
  int block_size = kBlockSize, page_comp = kPageComp;
  int max_blocks = 0, phys_blocks = 0, max_pools = 0;
  std::vector<int32_t> block_table;
  std::vector<int> visible;
  DevBuf *bt = nullptr, *row_seq = nullptr, *row_pos = nullptr, *q = nullptr, *w = nullptr;
  std::vector<__half> pool_fp16;  // [phys_rows, 128], original FP16 keys by physical row
};

float rel_rms(const std::vector<float>& ref, const std::vector<float>& cand, const std::vector<int>& visible, int stride) {
  double num = 0.0, den = 0.0;
  for (size_t r = 0; r < visible.size(); ++r)
    for (int col = 0; col < visible[r]; ++col) {
      const double a = ref[r * stride + col], b = cand[r * stride + col];
      num += (b - a) * (b - a);
      den += a * a;
    }
  return static_cast<float>(std::sqrt(num / std::max(den, 1e-30)));
}

// One full selection pipeline on a given pool cache. Returns top-k lists; scores
// optionally copied back (FP32).
struct Pipelines {
  const IndexCase& k;
  explicit Pipelines(const IndexCase& kk) : k(kk) {}

  OnecatStatus fp32_scores(DevBuf& cache, DevBuf& out) const {
    OnecatMlaIndexPartialDesc d{};
    d.q_idx_fp16 = k.q->ptr;
    d.k_idx_cache_fp16 = cache.ptr;
    d.q_weights_fp32 = static_cast<const float*>(k.w->ptr);
    d.block_table = static_cast<const int32_t*>(k.bt->ptr);
    d.token_to_seq = static_cast<const int32_t*>(k.row_seq->ptr);
    d.positions = static_cast<const int32_t*>(k.row_pos->ptr);
    d.out_scores = out.ptr;
    d.num_rows = k.rows.size();
    d.idx_heads = kHeads;
    d.page_size_comp = k.page_comp;
    d.max_blocks_per_seq = k.max_blocks;
    d.ratio = kPoolRatio;
    d.max_comp_len = k.max_pools;
    return onecat_attn_mla_index_score_partial(k.c.sess, &d, k.c.stream);
  }
  OnecatStatus topk(const void* scores, DevBuf& out, bool fp16) const {
    OnecatMlaTopkCausalDesc d{};
    d.scores = scores;
    d.positions = static_cast<const int32_t*>(k.row_pos->ptr);
    d.out_topk_i32 = static_cast<int32_t*>(out.ptr);
    d.num_rows = k.rows.size();
    d.ratio = kPoolRatio;
    d.max_comp_len = k.max_pools;
    d.max_pages_cap = k.max_blocks * k.page_comp;
    d.topk = kTopk;
    return fp16 ? onecat_attn_mla_index_topk_causal_fp16(&d, k.c.stream) : onecat_attn_mla_index_topk_causal(&d, k.c.stream);
  }
  OnecatStatus int8_scores(DevBuf& cache, DevBuf& scales, DevBuf& out, DevBuf& owned_lb, DevBuf& owned_counts, bool reuse_owned) const {
    OnecatMlaIndexInt8Desc d{};
    d.q_idx_fp16 = k.q->ptr;
    d.k_idx_cache_i8 = cache.ptr;
    d.k_idx_scales_fp32 = static_cast<const float*>(scales.ptr);
    d.q_weights_fp32 = static_cast<const float*>(k.w->ptr);
    d.block_table = static_cast<const int32_t*>(k.bt->ptr);
    d.token_to_seq = static_cast<const int32_t*>(k.row_seq->ptr);
    d.positions = static_cast<const int32_t*>(k.row_pos->ptr);
    d.out_scores_fp16 = out.ptr;
    d.out_owned_lb = static_cast<int32_t*>(owned_lb.ptr);
    d.out_owned_counts = static_cast<int32_t*>(owned_counts.ptr);
    d.num_seqs = static_cast<int32_t>(k.lens.size());
    d.num_rows = k.rows.size();
    d.idx_heads = kHeads;
    d.page_size_comp = k.page_comp;
    d.max_blocks_per_seq = k.max_blocks;
    d.max_owned_blocks = k.max_blocks;
    d.ratio = kPoolRatio;
    d.max_comp_len = k.max_pools;
    d.score_stride = k.max_pools;
    d.dcp_size = 1;
    d.virtual_dummy_block = -1;
    d.phys_dummy_block = -1;
    d.q_is_ag_layout = reuse_owned ? 0x10 : 0;
    return onecat_attn_mla_index_score_int8_dcp(k.c.sess, &d, k.c.stream);
  }
};

// Builds the case buffers and caches (FP16 reference written by the real FP16 write
// kernel, INT8 by the INT8 write kernel under test) and runs every variant.
void index_case(const Ctx& c, const char* name, const std::vector<int>& lens, const Rows& rows, uint64_t seed,
                int block_size = kBlockSize) {
  std::mt19937_64 rng(seed);
  IndexCase k;
  k.c = c;
  k.lens = lens;
  k.rows = rows;
  k.block_size = block_size;
  k.page_comp = block_size / kPoolRatio;
  const int num_seqs = static_cast<int>(lens.size());
  k.max_blocks = *std::max_element(lens.begin(), lens.end()) / k.block_size;
  k.max_pools = k.max_blocks * k.page_comp;
  int total_blocks = 0;
  for (int l : lens) total_blocks += l / k.block_size;
  k.phys_blocks = total_blocks + 7;
  std::vector<int32_t> perm(k.phys_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  k.block_table.assign(static_cast<size_t>(num_seqs) * k.max_blocks, -1);
  int next = 0;
  for (int s = 0; s < num_seqs; ++s)
    for (int lb = 0; lb < lens[s] / k.block_size; ++lb) k.block_table[static_cast<size_t>(s) * k.max_blocks + lb] = perm[next++];
  for (int r = 0; r < rows.size(); ++r) k.visible.push_back(std::min((rows.pos[r] + 1) / kPoolRatio, k.max_pools));

  // Pool keys per sequence -> source tokens (pool p lives on token 4p+3, all other
  // tokens carry large garbage that must never reach the cache) and the CPU caches.
  const size_t phys_rows = static_cast<size_t>(k.phys_blocks) * k.page_comp;
  k.pool_fp16.assign(phys_rows * kPoolDim, __float2half_rn(0.0f));
  std::vector<__half> src;
  std::vector<int32_t> tok_seq, tok_pos;
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  for (int s = 0; s < num_seqs; ++s) {
    const auto keys = make_pool_keys(rng, lens[s] / kPoolRatio);
    for (int p = 0; p < lens[s]; ++p) {
      tok_seq.push_back(s);
      tok_pos.push_back(p);
      const bool is_pool = (p + 1) % kPoolRatio == 0;
      const size_t base = src.size();
      src.resize(base + kPoolDim);
      for (int i = 0; i < kPoolDim; ++i)
        src[base + i] = is_pool ? keys[static_cast<size_t>(p / kPoolRatio) * kPoolDim + i] : __float2half_rn(gauss(rng) * 50.0f);
      if (is_pool) {
        const int pool = p / kPoolRatio;
        const size_t row = static_cast<size_t>(k.block_table[static_cast<size_t>(s) * k.max_blocks + pool / k.page_comp]) * k.page_comp + pool % k.page_comp;
        std::memcpy(&k.pool_fp16[row * kPoolDim], &keys[static_cast<size_t>(pool) * kPoolDim], kPoolDim * 2);
      }
    }
  }
  // Queries / weights (N(0,1) heads, weights uniform in [0.05, 0.5]).
  std::vector<__half> q(static_cast<size_t>(rows.size()) * kHeads * kPoolDim);
  for (auto& v : q) v = __float2half_rn(gauss(rng));
  std::uniform_real_distribution<float> uw(0.05f, 0.5f);
  std::vector<float> wts(static_cast<size_t>(rows.size()) * kHeads);
  for (auto& v : wts) v = uw(rng);

  DevBuf bt = make_dev(c, k.block_table), rseq = make_dev(c, rows.seq), rpos = make_dev(c, rows.pos), qd = make_dev(c, q), wd = make_dev(c, wts);
  k.bt = &bt;
  k.row_seq = &rseq;
  k.row_pos = &rpos;
  k.q = &qd;
  k.w = &wd;

  // Write the caches through the real kernels.
  const int total_tokens = static_cast<int>(tok_pos.size());
  DevBuf d_src = make_dev(c, src), d_tseq = make_dev(c, tok_seq), d_tpos = make_dev(c, tok_pos);
  DevBuf cache_ref(c.sess, phys_rows * kPoolDim * 2);
  DevBuf cache_i8(c.sess, phys_rows * kPoolDim), scales_i8(c.sess, phys_rows * 2 * 4);
  // Unused physical blocks must read back as zero for the layout comparisons below.
  MUST_OK(onecat_memset_async(cache_ref.ptr, 0, cache_ref.bytes, c.stream));
  MUST_OK(onecat_memset_async(cache_i8.ptr, 0, cache_i8.bytes, c.stream));
  MUST_OK(onecat_memset_async(scales_i8.ptr, 0, scales_i8.bytes, c.stream));
  {
    OnecatPagedLatentWriteDesc wr{};
    wr.src_fp16 = d_src.ptr;
    wr.kv_cache_fp16 = cache_ref.ptr;
    wr.block_table = static_cast<const int32_t*>(bt.ptr);
    wr.token_to_seq = static_cast<const int32_t*>(d_tseq.ptr);
    wr.positions = static_cast<const int32_t*>(d_tpos.ptr);
    wr.num_tokens = total_tokens;
    wr.max_blocks_per_seq = k.max_blocks;
    wr.block_size = k.block_size;
    wr.ratio = kPoolRatio;
    wr.dim = kPoolDim;
    MUST_OK(onecat_attn_paged_latent_write_fp16(&wr, c.stream));
    OnecatPagedLatentInt8WriteDesc wi{};
    wi.src_fp16 = d_src.ptr;
    wi.kv_cache_i8 = cache_i8.ptr;
    wi.kv_scales_fp32 = static_cast<float*>(scales_i8.ptr);
    wi.block_table = wr.block_table;
    wi.token_to_seq = wr.token_to_seq;
    wi.positions = wr.positions;
    wi.num_tokens = total_tokens;
    wi.max_blocks_per_seq = k.max_blocks;
    wi.block_size = k.block_size;
    wi.ratio = kPoolRatio;
    wi.dim = kPoolDim;
    wi.dcp_size = 1;
    wi.virtual_dummy_block = -1;
    wi.phys_dummy_block = -1;
    MUST_OK(onecat_attn_paged_latent_write_int8(&wi, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
  }
  const auto got_ref = download<__half>(c, cache_ref, phys_rows * kPoolDim);
  EXPECT(std::memcmp(got_ref.data(), k.pool_fp16.data(), got_ref.size() * 2) == 0, "%s: FP16 reference cache differs from CPU layout", name);

  // CPU encodings of the same pool keys (INT8 bit-check, INT8-decoded and e4m3-decoded caches).
  E4m3Table e4;
  std::vector<int8_t> cpu_q(phys_rows * kPoolDim);
  std::vector<float> cpu_s(phys_rows * 2);
  std::vector<__half> dec_i8(phys_rows * kPoolDim), dec_e4(phys_rows * kPoolDim);
  for (size_t row = 0; row < phys_rows; ++row)
    for (int g = 0; g < 2; ++g) {
      float x[64], y[64];
      for (int i = 0; i < 64; ++i) x[i] = __half2float(k.pool_fp16[row * kPoolDim + g * 64 + i]);
      encode_int8_group(x, &cpu_q[row * kPoolDim + g * 64], &cpu_s[row * 2 + g]);
      for (int i = 0; i < 64; ++i) dec_i8[row * kPoolDim + g * 64 + i] = __float2half_rn(cpu_q[row * kPoolDim + g * 64 + i] * cpu_s[row * 2 + g]);
      roundtrip_e4m3_group(e4, x, y);
      for (int i = 0; i < 64; ++i) dec_e4[row * kPoolDim + g * 64 + i] = __float2half_rn(y[i]);
    }
  {
    // Rows of unused physical blocks stay zero in the device cache and zero-keys encode
    // to q 0 / scale 1 on the CPU, so only compare rows that hold a pool.
    const auto gq = download<int8_t>(c, cache_i8, cpu_q.size());
    const auto gs = download<float>(c, scales_i8, cpu_s.size());
    size_t bad = 0;
    for (size_t row = 0; row < phys_rows; ++row) {
      bool used = false;
      for (int i = 0; i < kPoolDim && !used; ++i) used = (__half2float(k.pool_fp16[row * kPoolDim + i]) != 0.0f);
      if (!used) continue;
      if (std::memcmp(&gq[row * kPoolDim], &cpu_q[row * kPoolDim], kPoolDim) != 0 || std::memcmp(&gs[row * 2], &cpu_s[row * 2], 8) != 0) ++bad;
    }
    EXPECT(bad == 0, "%s: %zu pool rows of the INT8 cache differ from the CPU encoding", name, bad);
  }
  DevBuf cache_dec_i8 = make_dev(c, dec_i8), cache_dec_e4 = make_dev(c, dec_e4);

  const int nr = rows.size();
  const size_t score_elems = static_cast<size_t>(nr) * k.max_pools;
  DevBuf scores_ref(c.sess, score_elems * 4), scores_var(c.sess, score_elems * 4), scores_h16(c.sess, score_elems * 2), scores_i8(c.sess, score_elems * 2);
  DevBuf tk_ref(c.sess, static_cast<size_t>(nr) * kTopk * 4), tk_var(c.sess, static_cast<size_t>(nr) * kTopk * 4);
  DevBuf owned_lb(c.sess, static_cast<size_t>(num_seqs) * k.max_blocks * 4), owned_cnt(c.sess, static_cast<size_t>(num_seqs) * 4);
  Pipelines pl(k);

  // Reference: FP16 pool, FP32 scorer, FP32 top-k (the FP16 pool path).
  MUST_OK(pl.fp32_scores(cache_ref, scores_ref));
  MUST_OK(pl.topk(scores_ref.ptr, tk_ref, false));
  MUST_OK(onecat_stream_sync(c.stream));
  const auto ref_topk = download<int32_t>(c, tk_ref, static_cast<size_t>(nr) * kTopk);
  const auto ref_scores = download<float>(c, scores_ref, score_elems);

  auto run_fp32_variant = [&](DevBuf& cache, Overlap* ov, float* rms) {
    if (pl.fp32_scores(cache, scores_var) != ONECAT_OK || pl.topk(scores_var.ptr, tk_var, false) != ONECAT_OK || onecat_stream_sync(c.stream) != ONECAT_OK) {
      std::fprintf(stderr, "[FAIL] %s: fp32 variant failed: %s\n", name, onecat_last_error());
      ++g_failures;
      return;
    }
    *ov = compare_topk(ref_topk, download<int32_t>(c, tk_var, static_cast<size_t>(nr) * kTopk), k.visible);
    *rms = rel_rms(ref_scores, download<float>(c, scores_var, score_elems), k.visible, k.max_pools);
  };
  Overlap ov_dec, ov_e4;
  float rms_dec = 0, rms_e4 = 0;
  run_fp32_variant(cache_dec_i8, &ov_dec, &rms_dec);
  run_fp32_variant(cache_dec_e4, &ov_e4, &rms_e4);

  // Diagnostic: today's FP32 scores rounded to FP16, FP16 top-k (isolates the score precision).
  std::vector<__half> ref_h(score_elems);
  for (size_t i = 0; i < score_elems; ++i) ref_h[i] = __float2half_rn(ref_scores[i]);
  upload(c, scores_h16, ref_h);
  MUST_OK(pl.topk(scores_h16.ptr, tk_var, true));
  MUST_OK(onecat_stream_sync(c.stream));
  const Overlap ov_f16 = compare_topk(ref_topk, download<int32_t>(c, tk_var, static_cast<size_t>(nr) * kTopk), k.visible);

  // Candidate: INT8 pool, Mode A FP16 scores, FP16 top-k.
  MUST_OK(pl.int8_scores(cache_i8, scales_i8, scores_i8, owned_lb, owned_cnt, false));
  MUST_OK(pl.topk(scores_i8.ptr, tk_var, true));
  MUST_OK(onecat_stream_sync(c.stream));
  const Overlap ov_i8 = compare_topk(ref_topk, download<int32_t>(c, tk_var, static_cast<size_t>(nr) * kTopk), k.visible);
  const auto i8_h = download<__half>(c, scores_i8, score_elems);
  std::vector<float> i8_f(score_elems);
  size_t nonfinite = 0;
  for (size_t i = 0; i < score_elems; ++i) i8_f[i] = __half2float(i8_h[i]);
  for (int r = 0; r < nr; ++r)
    for (int col = 0; col < k.visible[r]; ++col) nonfinite += !std::isfinite(i8_f[static_cast<size_t>(r) * k.max_pools + col]);
  const float rms_i8 = rel_rms(ref_scores, i8_f, k.visible, k.max_pools);
  // With one sequence the columns past a row's visible pools must be masked; top-k clips
  // them itself, so only the score buffer shows a kernel that derives the visibility wrongly.
  // Multi-sequence decode leaves the columns behind a shorter sequence's tiles untouched.
  size_t unmasked = 0;
  for (int r = 0; num_seqs == 1 && r < nr; ++r)
    for (int col = k.visible[r]; col < k.max_pools; ++col) unmasked += !(i8_f[static_cast<size_t>(r) * k.max_pools + col] == -INFINITY);

  // Mode A with the compaction reused (flag 0x10) must give the same scores.
  MUST_OK(pl.int8_scores(cache_i8, scales_i8, scores_i8, owned_lb, owned_cnt, true));
  MUST_OK(onecat_stream_sync(c.stream));
  const auto i8_h2 = download<__half>(c, scores_i8, score_elems);
  size_t reuse_diff = 0;
  for (int r = 0; r < nr; ++r)
    for (int col = 0; col < k.visible[r]; ++col) reuse_diff += (std::memcmp(&i8_h[static_cast<size_t>(r) * k.max_pools + col], &i8_h2[static_cast<size_t>(r) * k.max_pools + col], 2) != 0);

  EXPECT(nonfinite == 0, "%s: %zu non-finite INT8 scores in visible columns", name, nonfinite);
  EXPECT(reuse_diff == 0, "%s: reused-compaction scores differ in %zu entries", name, reuse_diff);
  EXPECT(unmasked == 0, "%s: %zu INT8 scores past the visible pools are not -inf", name, unmasked);
  EXPECT(ov_i8.valid && ov_dec.valid && ov_e4.valid && ov_f16.valid, "%s: invalid selection (index >= visible, duplicate, or count mismatch)", name);
  EXPECT(ov_i8.exact_ok, "%s: INT8 selection differs from the reference although visible <= %d", name, kTopk);
  EXPECT(rms_i8 < 1e-2f, "%s: INT8 score rms %.3e >= 1e-2", name, rms_i8);
  EXPECT(ov_i8.mean >= ov_e4.mean, "%s: INT8 overlap %.5f < e4m3 overlap %.5f", name, ov_i8.mean, ov_e4.mean);
  std::printf("[S4] %-26s rows %4d vis[%d..%d] exact-rows %4d (%s) | score rel-rms: int8 %.2e (dequant-only %.2e) e4m3 %.2e\n", name, nr,
              *std::min_element(k.visible.begin(), k.visible.end()), *std::max_element(k.visible.begin(), k.visible.end()), ov_i8.exact_rows,
              ov_i8.exact_ok ? "exact" : "DIFF", rms_i8, rms_dec, rms_e4);
  std::printf("       overlap mean/min: int8-ModeA+fp16topk %.5f/%.4f | int8 dequant fp32 %.5f/%.4f | e4m3 fp32 %.5f/%.4f | fp32->fp16 scores only %.5f/%.4f\n",
              ov_i8.mean, ov_i8.min, ov_dec.mean, ov_dec.min, ov_e4.mean, ov_e4.min, ov_f16.mean, ov_f16.min);
}

Rows rows_decode(int len, int n) {
  Rows r;
  for (int i = 0; i < n; ++i) r.add(0, len - n + i);
  return r;
}
Rows rows_prefill_tail(int len, int chunk) {
  Rows r;
  for (int i = 0; i < chunk; ++i) r.add(0, len - chunk + i);
  return r;
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  Ctx c;
  if (onecat_session_create(0, &c.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  c.stream = onecat_session_compute_stream(c.sess);

  test_write_kernel(c, kLatentDim, 1);
  test_write_kernel(c, kPoolDim, kPoolRatio);
  test_write_kernel(c, kPoolDim, 2);
  test_ratio_gates(c);
  // Multi-sequence decode (one row per sequence, different lengths, shared physical pool).
  Rows multi;
  multi.add(0, 6000 - 1);
  multi.add(1, 20000 - 1);
  multi.add(2, 3008 - 1);
  index_case(c, "multi-seq decode", {6000, 20000, 3008}, multi, 11);
  // Short context: every row sees <= 2048 pools -> selection must equal the reference exactly.
  index_case(c, "4k decode", {4096}, rows_decode(4096, 4), 21);
  index_case(c, "4k prefill 1024", {4096}, rows_prefill_tail(4096, 1024), 22);
  // Pages of 16 pools (block 64): one sequence with more than 64 rows takes the
  // batched prefill kernel, which gets the ratio as a shift.
  index_case(c, "4k prefill page16", {4096}, rows_prefill_tail(4096, 1024), 24, 64);
  // The visible count crosses 2048 inside this chunk (pos 7176..8199 -> 1794..2050).
  index_case(c, "8.2k prefill 1024", {8208}, rows_prefill_tail(8200, 1024), 23);
  for (int len : {32768, 131072, 480000}) {
    const std::string tag = (len == 480000) ? "480k" : std::to_string(len / 1024) + "k";
    const std::string d = tag + " decode", p = tag + " prefill 1024";
    index_case(c, d.c_str(), {len}, rows_decode(len, 4), 31 + len);
    index_case(c, p.c_str(), {len}, rows_prefill_tail(len, 1024), 32 + len);
  }
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_glm_kv_int8: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_glm_kv_int8: PASS\n");
  return 0;
}
