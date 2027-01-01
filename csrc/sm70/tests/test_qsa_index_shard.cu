// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — TP-sharded QSA index contract suite (single GPU, TP ranks
// simulated). (1) Rows written with idx_codec 0 or 1 must equal the rows of
// the replicated FP16 index, or a CPU quantization of them, byte for byte on
// the rank that owns each group. (2) Page selection (score, local top-K,
// host-side AllGather, merge) must return identical pages on every rank, for
// TP 1/2/4 and for both codecs holding the same values, pin the tail first,
// keep the dense short-row contract, leave gated rows untouched and match a
// CPU page-score oracle. Splitting the batch must not change a score bit. The
// native full-index path must choose the same pages except at near-ties. Rows
// have up to 10,000 pages. (3) An index that the ranks have put together again
// (embedding lookup, all-gather, a table for the scorer) must give the native
// path's pages.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Pure C++20 / CUDA.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, ...)                                            \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
      std::fprintf(stderr, __VA_ARGS__);                                 \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error()); \
      ++g_failures;                                                      \
      return false;                                                      \
    }                                                                    \
  } while (0)

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: %s returned %d (last_error='%s')\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),           \
                   onecat_last_error());                                       \
      ++g_failures;                                                            \
      return false;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDA(expr)                                                   \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                         \
      ++g_failures;                                                        \
      return false;                                                        \
    }                                                                      \
  } while (0)

constexpr int kDim = 128;
constexpr int kInt8Row = kDim + 4;
constexpr int kFp16Row = kDim * 2;
constexpr int kGroups = 4;
constexpr int kBlock = 16;

struct Rng {
  uint64_t s;
  uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<uint32_t>(s >> 11);
  }
  float uni(float lo, float hi) {
    return lo +
           (hi - lo) * static_cast<float>(next() & 0xffffffu) / 16777216.0f;
  }
  int below(int n) {
    return static_cast<int>(next() % static_cast<uint32_t>(n));
  }
};

// Device buffer freed on scope exit.
struct Dev {
  void* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t bytes) : n(bytes) {
    if (cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
  }
  ~Dev() {
    if (p) cudaFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  template <typename T>
  T* as() const {
    return static_cast<T*>(p);
  }
};

template <typename T>
bool upload(Dev& d, const std::vector<T>& h) {
  return d.p && cudaMemcpy(d.p, h.data(), h.size() * sizeof(T),
                           cudaMemcpyHostToDevice) == cudaSuccess;
}

template <typename T>
bool download(std::vector<T>& h, const Dev& d) {
  return cudaMemcpy(h.data(), d.p, h.size() * sizeof(T),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

// CPU reference of the device codec: s = amax / 127 (1 for zero rows), codes
// = round-half-even(x / s) clamped to +-127, scale appended as FP32.
void quantize_row(const __half* x, uint8_t* out) {
  float amax = 0.0f;
  for (int i = 0; i < kDim; ++i)
    amax = std::max(amax, std::fabs(__half2float(x[i])));
  const float s = (amax == 0.0f) ? 1.0f : amax / 127.0f;
  for (int i = 0; i < kDim; ++i) {
    float c = std::nearbyint(__half2float(x[i]) / s);
    c = std::min(127.0f, std::max(-127.0f, c));
    out[i] = static_cast<uint8_t>(static_cast<int8_t>(c));
  }
  std::memcpy(out + kDim, &s, sizeof(float));
}

// ---------------------------------------------------------------------------
// (1) Pre-index INT8 shard writes vs FP16 rows.
// ---------------------------------------------------------------------------
bool run_pre_index(OnecatStream st, int num_tokens, bool write_ring, int codec,
                   int rank, int count, const std::vector<__half>& qk,
                   const std::vector<__half>& ring, std::vector<uint8_t>& out,
                   size_t out_bytes, Dev& d_qk, Dev& d_qn, Dev& d_kn, Dev& d_cs,
                   Dev& d_pos, Dev& d_qsl, Dev& d_bt, Dev& d_slots,
                   int num_seqs, int max_pages, size_t ring_elems) {
  Dev d_ring(ring_elems * sizeof(__half));
  Dev d_out(out_bytes);
  Dev d_q(static_cast<size_t>(num_tokens) * 4 * kDim * sizeof(__half));
  CHECK_TRUE(d_ring.p && d_out.p && d_q.p, "alloc");
  CHECK_TRUE(upload(d_ring, ring), "ring upload");
  CHECK_TRUE(upload(d_qk, qk), "qk upload");
  // Fixture uploads run on the default stream. Finish them before the
  // nonblocking model stream reads the inputs or writes into the sentinel.
  CHECK_CUDA(cudaMemset(d_out.p, 0xAB, out_bytes));
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  OnecatQsaPreIndexDesc desc{};
  desc.qk_raw = d_qk.p;
  desc.q_norm_w = d_qn.p;
  desc.k_norm_w = d_kn.p;
  desc.cos_sin_cache = d_cs.p;
  desc.positions = d_pos.as<int32_t>();
  desc.query_start_loc = d_qsl.as<int32_t>();
  desc.block_table = d_bt.as<int32_t>();
  desc.state_slots = d_slots.as<int32_t>();
  desc.out_state_slots = nullptr;  // In-place ring update.
  desc.raw_k_ring = d_ring.p;
  desc.k_idx_cache = d_out.p;
  desc.q_idx_out = d_q.p;
  desc.num_seqs = num_seqs;
  desc.num_tokens = num_tokens;
  desc.idx_heads = 4;
  desc.idx_dim = kDim;
  desc.rotary_dim = 64;
  desc.page_size_idx = kGroups;
  desc.max_pages = max_pages;
  desc.rms_eps = 1e-6f;
  desc.compute_q = true;
  desc.write_ring = write_ring;
  desc.idx_codec = codec;
  desc.idx_shard_rank = rank;
  desc.idx_shard_count = count;
  CHECK_OK(onecat_attn_qsa_pre_index_fp16(&desc, st));
  CHECK_OK(onecat_stream_sync(st));
  out.assign(out_bytes, 0);
  CHECK_TRUE(download(out, d_out), "out download");
  return true;
}

bool test_pre_index_codec(OnecatStream st, int num_tokens, bool write_ring) {
  std::printf("[RUN ] pre_index shard rows (tokens=%d, ring=%d)\n", num_tokens,
              write_ring ? 1 : 0);
  Rng rng{0x1234567ull + static_cast<uint64_t>(num_tokens)};
  const int num_seqs = 2;
  const int max_pages = 64;
  const int num_blocks = num_seqs * max_pages + 3;
  const int max_pos = max_pages * kBlock + 8;
  // Tokens split across two sequences; chunks start mid-group so the ring
  // supplies the earlier tokens of the first completed group.
  // The fused decode kernel has a <= 8-token fast path and a serial path.
  const int t0 = write_ring ? 6 : num_tokens / 2, t1 = num_tokens - t0;
  const int start0 = 101, start1 = 6;
  std::vector<int32_t> pos(num_tokens), qsl = {0, t0, num_tokens};
  for (int i = 0; i < t0; ++i) pos[i] = start0 + i;
  for (int i = 0; i < t1; ++i) pos[t0 + i] = start1 + i;
  std::vector<int32_t> bt(num_seqs * max_pages);
  std::vector<int32_t> perm(num_blocks);
  for (int i = 0; i < num_blocks; ++i) perm[i] = i;
  for (int i = num_blocks - 1; i > 0; --i)
    std::swap(perm[i], perm[rng.below(i + 1)]);
  for (size_t i = 0; i < bt.size(); ++i) bt[i] = perm[i];
  std::vector<int32_t> slots = {1, 3};
  const size_t ring_elems = 4ull * ONECAT_QSA_RING_SLOT_BYTES / 2;
  std::vector<__half> qk(static_cast<size_t>(num_tokens) * 5 * kDim);
  for (auto& v : qk) v = __float2half(rng.uni(-3.0f, 3.0f));
  // One all-zero K row exercises the s = 1 rule.
  for (int i = 0; i < kDim; ++i)
    qk[static_cast<size_t>(3) * 5 * kDim + 4 * kDim + i] = __float2half(0.0f);
  std::vector<__half> ring(ring_elems);
  for (auto& v : ring) v = __float2half(rng.uni(-2.0f, 2.0f));
  std::vector<__half> qn(kDim), kn(kDim);
  for (auto& v : qn) v = __float2half(rng.uni(0.5f, 1.5f));
  for (auto& v : kn) v = __float2half(rng.uni(0.5f, 1.5f));
  std::vector<float> cs(static_cast<size_t>(max_pos) * 64);
  for (int p = 0; p < max_pos; ++p)
    for (int i = 0; i < 32; ++i) {
      const double a = p / std::pow(10000.0, i / 32.0);
      cs[p * 64 + i] = static_cast<float>(std::cos(a));
      cs[p * 64 + 32 + i] = static_cast<float>(std::sin(a));
    }

  Dev d_qk(qk.size() * sizeof(__half)), d_qn(kDim * 2), d_kn(kDim * 2);
  Dev d_cs(cs.size() * 4), d_pos(pos.size() * 4), d_qsl(qsl.size() * 4);
  Dev d_bt(bt.size() * 4), d_slots(slots.size() * 4);
  CHECK_TRUE(upload(d_qn, qn) && upload(d_kn, kn) && upload(d_cs, cs) &&
                 upload(d_pos, pos) && upload(d_qsl, qsl) && upload(d_bt, bt) &&
                 upload(d_slots, slots),
             "input upload");

  const size_t fp16_bytes =
      static_cast<size_t>(num_blocks) * kGroups * kDim * 2;
  std::vector<uint8_t> ref;
  if (!run_pre_index(st, num_tokens, write_ring, 0, 0, 0, qk, ring, ref,
                     fp16_bytes, d_qk, d_qn, d_kn, d_cs, d_pos, d_qsl, d_bt,
                     d_slots, num_seqs, max_pages, ring_elems))
    return false;
  const __half* ref_rows = reinterpret_cast<const __half*>(ref.data());
  int written = 0;
  for (int codec : {0, 1}) {
    const size_t row_bytes = codec == 0 ? kFp16Row : kInt8Row;
    for (int count : {1, 2, 4}) {
      const int rpb = kGroups / count;
      const size_t shard_bytes =
          static_cast<size_t>(num_blocks) * rpb * row_bytes;
      for (int rank = 0; rank < count; ++rank) {
        std::vector<uint8_t> got;
        if (!run_pre_index(st, num_tokens, write_ring, codec, rank, count, qk,
                           ring, got, shard_bytes, d_qk, d_qn, d_kn, d_cs,
                           d_pos, d_qsl, d_bt, d_slots, num_seqs, max_pages,
                           ring_elems))
          return false;
        for (int b = 0; b < num_blocks; ++b)
          for (int j = rank; j < kGroups; j += count) {
            const size_t ref_row = static_cast<size_t>(b) * kGroups + j;
            const uint8_t* fp = ref.data() + ref_row * kFp16Row;
            const bool has = std::any_of(fp, fp + kFp16Row,
                                         [](uint8_t v) { return v != 0xAB; });
            const uint8_t* row =
                got.data() +
                (static_cast<size_t>(b) * rpb + j / count) * row_bytes;
            std::vector<uint8_t> want(row_bytes, 0xAB);
            if (has && codec == 0) std::memcpy(want.data(), fp, row_bytes);
            if (has && codec == 1)
              quantize_row(ref_rows + ref_row * kDim, want.data());
            CHECK_TRUE(std::memcmp(want.data(), row, row_bytes) == 0,
                       "codec %d count %d rank %d row b=%d j=%d (written %d)",
                       codec, count, rank, b, j, has ? 1 : 0);
            if (has && count == 4 && codec == 1) ++written;
          }
      }
    }
  }
  CHECK_TRUE(written > 0, "no index rows were written");
  std::printf("[PASS] pre_index shard rows (%d rows)\n", written);
  return true;
}

// ---------------------------------------------------------------------------
// (2) Sharded page selection.
// ---------------------------------------------------------------------------
// FP16 rows holding exactly the values the INT8 rows decode to, so both codecs
// must score and select alike.
std::vector<uint8_t> dequant_rows(const std::vector<uint8_t>& idx8) {
  const size_t n = idx8.size() / kInt8Row;
  std::vector<uint8_t> out(n * kFp16Row);
  for (size_t r = 0; r < n; ++r) {
    const uint8_t* in = idx8.data() + r * kInt8Row;
    float s;
    std::memcpy(&s, in + kDim, sizeof(float));
    for (int i = 0; i < kDim; ++i) {
      const __half v =
          __float2half_rn(static_cast<float>(static_cast<int8_t>(in[i])) * s);
      std::memcpy(out.data() + r * kFp16Row + i * 2, &v, 2);
    }
  }
  return out;
}

struct SelCase {
  int num_seqs = 0;
  int max_pages = 0;
  int topk = 0;
  int num_blocks = 0;
  std::vector<int32_t> seq_lens, seq_lens_cb, bt, t2s, qpos;
  std::vector<__half> q;            // [rows, 4, 128]
  std::vector<uint8_t> global_idx;  // [num_blocks, 4, 132]
  std::vector<uint8_t> global_f16;  // [num_blocks, 4, 256], same values
};

SelCase make_case(Rng& rng) {
  SelCase c;
  c.num_seqs = 4;
  c.max_pages = 10000;
  c.topk = 129;
  c.seq_lens = {10000 * kBlock - 5, 100 * kBlock + 3, 700 * kBlock + 2,
                900 * kBlock};
  for (int s : c.seq_lens) c.seq_lens_cb.push_back(s / 4);
  int pages_total = 0;
  for (int s : c.seq_lens) pages_total += (s + kBlock - 1) / kBlock;
  c.num_blocks = pages_total + 7;
  std::vector<int32_t> perm(c.num_blocks);
  for (int i = 0; i < c.num_blocks; ++i) perm[i] = i;
  for (int i = c.num_blocks - 1; i > 0; --i)
    std::swap(perm[i], perm[rng.below(i + 1)]);
  c.bt.assign(static_cast<size_t>(c.num_seqs) * c.max_pages, -1);
  int next = 0;
  for (int s = 0; s < c.num_seqs; ++s)
    for (int p = 0; p < (c.seq_lens[s] + kBlock - 1) / kBlock; ++p)
      c.bt[static_cast<size_t>(s) * c.max_pages + p] = perm[next++];
  // 8 homogeneous rows (HMMA tiles), then mixed rows, an early-position row,
  // a padded row, seq 2 (all pages tie) and seq 3 (all pages nearly tie).
  for (int i = 0; i < 8; ++i) {
    c.t2s.push_back(0);
    c.qpos.push_back(c.seq_lens[0] - 8 + i);
  }
  c.t2s.insert(c.t2s.end(), {1, 1, 0, 2, 2, -1, 0, 2, 3, 3});
  c.qpos.insert(c.qpos.end(),
                {c.seq_lens[1] - 2, c.seq_lens[1] - 1, 9000, c.seq_lens[2] - 1,
                 c.seq_lens[2] - 3, 0, c.seq_lens[0] - 1, c.seq_lens[2] + 40,
                 c.seq_lens[3] - 1, 9002});
  c.q.resize(c.t2s.size() * 4 * kDim);
  for (auto& v : c.q) v = __float2half(rng.uni(-1.0f, 1.0f));
  c.global_idx.resize(static_cast<size_t>(c.num_blocks) * kGroups * kInt8Row);
  for (int b = 0; b < c.num_blocks; ++b)
    for (int j = 0; j < kGroups; ++j) {
      uint8_t* row = c.global_idx.data() +
                     (static_cast<size_t>(b) * kGroups + j) * kInt8Row;
      for (int i = 0; i < kDim; ++i)
        row[i] =
            static_cast<uint8_t>(static_cast<int8_t>(rng.below(255) - 127));
      const float s = rng.uni(0.002f, 0.02f);
      std::memcpy(row + kDim, &s, 4);
    }
  // Seq 2: one shared row everywhere, so every page ties on every rank. Seq 3
  // holds the same codes with scales that differ by up to 0.1%.
  std::vector<uint8_t> tie(kInt8Row);
  for (int i = 0; i < kDim; ++i)
    tie[i] = static_cast<uint8_t>(static_cast<int8_t>(rng.below(255) - 127));
  for (int seq : {2, 3})
    for (int p = 0; p < c.max_pages; ++p) {
      const int b = c.bt[static_cast<size_t>(seq) * c.max_pages + p];
      if (b < 0) continue;
      for (int j = 0; j < kGroups; ++j) {
        const float ts = (seq == 2) ? 0.01f : rng.uni(0.009995f, 0.010005f);
        std::memcpy(tie.data() + kDim, &ts, 4);
        std::memcpy(c.global_idx.data() +
                        (static_cast<size_t>(b) * kGroups + j) * kInt8Row,
                    tie.data(), kInt8Row);
      }
    }
  c.global_f16 = dequant_rows(c.global_idx);
  return c;
}

float cpu_group_score(const SelCase& c, int row, int block, int j) {
  const uint8_t* k = c.global_idx.data() +
                     (static_cast<size_t>(block) * kGroups + j) * kInt8Row;
  float s;
  std::memcpy(&s, k + kDim, 4);
  double total = 0.0;
  for (int h = 0; h < 4; ++h) {
    double d = 0.0;
    for (int i = 0; i < kDim; ++i) {
      const float kv = __half2float(
          __float2half_rn(static_cast<float>(static_cast<int8_t>(k[i])) * s));
      d += static_cast<double>(__half2float(
               c.q[(static_cast<size_t>(row) * 4 + h) * kDim + i])) *
           kv;
    }
    total += std::max(d, 0.0);
  }
  return static_cast<float>(total);
}

struct SelInputs {
  Dev q, bt, t2s, pos, sl, cb;
  explicit SelInputs(const SelCase& c)
      : q(c.q.size() * 2),
        bt(c.bt.size() * 4),
        t2s(c.t2s.size() * 4),
        pos(c.qpos.size() * 4),
        sl(c.seq_lens.size() * 4),
        cb(c.seq_lens_cb.size() * 4) {}
  bool put(const SelCase& c) {
    return upload(q, c.q) && upload(bt, c.bt) && upload(t2s, c.t2s) &&
           upload(pos, c.qpos) && upload(sl, c.seq_lens) &&
           upload(cb, c.seq_lens_cb);
  }
};

struct Selection {
  std::vector<int32_t> pages;              // [rows, topk]
  std::vector<std::vector<float>> scores;  // per rank, 0 where unwritten
};

// Runs every rank of a TP-count simulation on consecutive row chunks. Returns
// the pages after checking that all ranks agree.
bool run_select(OnecatSession sess, OnecatStream st, const SelCase& c,
                SelInputs& in, int codec, int count, int gate,
                const std::vector<int>& chunks, Selection& res) {
  const std::vector<uint8_t>& index = codec == 0 ? c.global_f16 : c.global_idx;
  const size_t row_bytes = codec == 0 ? kFp16Row : kInt8Row;
  const size_t rows = c.t2s.size(), topk = c.topk;
  const int rpb = kGroups / count;
  const size_t stride = static_cast<size_t>(c.max_pages * rpb + 31) / 32 * 32;
  std::vector<std::unique_ptr<Dev>> shard, scores;
  for (int r = 0; r < count; ++r) {
    std::vector<uint8_t> host(static_cast<size_t>(c.num_blocks) * rpb *
                              row_bytes);
    for (int b = 0; b < c.num_blocks; ++b)
      for (int j = r; j < kGroups; j += count)
        std::memcpy(
            host.data() +
                (static_cast<size_t>(b) * rpb + j / count) * row_bytes,
            index.data() + (static_cast<size_t>(b) * kGroups + j) * row_bytes,
            row_bytes);
    shard.push_back(std::make_unique<Dev>(host.size()));
    scores.push_back(std::make_unique<Dev>(rows * stride * 4));
    CHECK_TRUE(upload(*shard[r], host) && scores[r]->p, "shard upload");
    CHECK_CUDA(cudaMemset(scores[r]->p, 0, scores[r]->n));
    CHECK_CUDA(cudaStreamSynchronize(nullptr));
  }
  Dev d_local(rows * topk * 8), d_gathered(rows * topk * 8 * count),
      d_out(rows * topk * 4);
  CHECK_TRUE(d_local.p && d_gathered.p && d_out.p, "select alloc");
  res.pages.clear();
  size_t off = 0;
  for (int n : chunks) {
    // As in the model: offset every row-indexed pointer, reset row ids.
    const size_t pairs = n * topk;
    OnecatQsaShardSelectDesc d{};
    d.q_idx = in.q.as<__half>() + off * 4 * kDim;
    d.block_table = in.bt.as<int32_t>();
    d.token_to_seq = in.t2s.as<int32_t>() + off;
    d.query_positions = in.pos.as<int32_t>() + off;
    d.seq_lens = in.sl.as<int32_t>();
    d.seq_lens_cb = in.cb.as<int32_t>();
    d.local_pairs = d_local.p;
    d.gathered_pairs = d_gathered.p;
    d.out_topk_pages = d_out.as<int32_t>();
    d.num_seqs = c.num_seqs;
    d.num_rows = n;
    d.max_pages = c.max_pages;
    d.block_size = kBlock;
    d.topk_num_pages = c.topk;
    d.min_sparse_kv_len = gate;
    d.shard_count = count;
    d.idx_codec = codec;
    std::vector<uint64_t> local(pairs), gathered;
    for (int r = 0; r < count; ++r) {
      d.k_idx_shard = shard[r]->p;
      d.scores = scores[r]->as<float>() + off * stride;
      d.shard_rank = r;
      CHECK_CUDA(cudaMemset(d_local.p, 0, d_local.n));
      CHECK_CUDA(cudaStreamSynchronize(nullptr));
      CHECK_OK(onecat_qsa_shard_select_score(sess, &d, st));
      CHECK_OK(onecat_qsa_shard_select_local(&d, st));
      CHECK_OK(onecat_stream_sync(st));
      CHECK_TRUE(download(local, d_local), "local pairs");
      for (size_t i = 0; i + 1 < pairs; ++i)
        CHECK_TRUE(
            (i + 1) % topk == 0 || local[i] > local[i + 1] || local[i + 1] == 0,
            "TP%d rank %d row %zu: pair %zu is not above the next", count, r,
            i / topk, i % topk);
      gathered.insert(gathered.end(), local.begin(), local.end());
    }
    CHECK_TRUE(upload(d_gathered, gathered), "gathered upload");
    std::vector<int32_t> first;
    for (int r = 0; r < count; ++r) {
      d.shard_rank = r;
      std::vector<int32_t> got(pairs, 0x7777);
      CHECK_TRUE(upload(d_out, got), "sentinel upload");
      CHECK_CUDA(cudaStreamSynchronize(nullptr));
      CHECK_OK(onecat_qsa_shard_select_merge(&d, st));
      CHECK_OK(onecat_stream_sync(st));
      CHECK_TRUE(download(got, d_out), "pages download");
      if (r == 0) first = got;
      CHECK_TRUE(got == first, "TP%d: rank %d pages differ from rank 0", count,
                 r);
    }
    res.pages.insert(res.pages.end(), first.begin(), first.end());
    off += n;
  }
  res.scores.assign(count, std::vector<float>(rows * stride));
  for (int r = 0; r < count; ++r)
    CHECK_TRUE(download(res.scores[r], *scores[r]), "scores download");
  return true;
}

// The native full-index scorer and top-K on the same FP16 rows, or on `whole`, whose
// row for group g of page p of a sequence `table` names.
bool run_native(OnecatSession sess, OnecatStream st, const SelCase& c,
                SelInputs& in, std::vector<int32_t>& out,
                const Dev* whole = nullptr, const Dev* table = nullptr) {
  const size_t rows = c.t2s.size();
  Dev idx(c.global_f16.size()), scores(rows * c.max_pages * kGroups * 4),
      pages(rows * c.topk * 4);
  CHECK_TRUE(upload(idx, c.global_f16) && scores.p && pages.p, "native upload");
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  OnecatQsaScorerDesc sd{};
  sd.q_idx = in.q.p;
  sd.k_idx_cache = whole ? whole->p : idx.p;
  sd.block_table = whole ? table->as<int32_t>() : in.bt.as<int32_t>();
  sd.token_to_seq = in.t2s.as<int32_t>();
  sd.seq_lens = in.cb.as<int32_t>();
  sd.out_scores = scores.as<float>();
  sd.num_rows = static_cast<int32_t>(rows);
  sd.idx_heads = 4;
  sd.idx_dim = kDim;
  sd.page_size = whole ? 1 : kGroups;
  sd.max_pages = whole ? c.max_pages * kGroups : c.max_pages;
  CHECK_OK(onecat_qsa_index_score_gated(sess, &sd, 0, st));
  OnecatQsaTopkPagesDesc td{};
  td.scores = scores.as<float>();
  td.token_to_seq = sd.token_to_seq;
  td.query_positions = in.pos.as<int32_t>();
  td.seq_lens = in.sl.as<int32_t>();
  td.out_topk_pages = pages.as<int32_t>();
  td.num_seqs = c.num_seqs;
  td.num_tokens = sd.num_rows;
  td.max_pages = c.max_pages;
  td.page_size_idx = kGroups;
  td.block_size = kBlock;
  td.topk_num_pages = c.topk;
  CHECK_OK(onecat_attn_qsa_scores_to_topk_pages(&td, st));
  CHECK_OK(onecat_stream_sync(st));
  out.resize(rows * c.topk);
  CHECK_TRUE(download(out, pages), "native pages");
  return true;
}

bool check_row(const SelCase& c, int row, const std::vector<int32_t>& out,
               const std::vector<int32_t>& native, int gate) {
  const int T = c.topk;
  const int32_t* o = out.data() + static_cast<size_t>(row) * T;
  const int32_t* full = native.data() + static_cast<size_t>(row) * T;
  const int seq = c.t2s[row];
  const int slen = (seq >= 0) ? c.seq_lens[seq] : 0;
  if (gate > 0 && slen <= gate) {
    for (int i = 0; i < T; ++i)
      CHECK_TRUE(o[i] == 0x7777, "gated row %d written", row);
    return true;
  }
  const int qp = c.qpos[row];
  const int eff = std::min(qp + 1, slen);
  const int nvp =
      std::min(eff > 0 ? (eff + kBlock - 1) / kBlock : 0, c.max_pages);
  const int tail = qp / kBlock;
  const int causal = eff > 0 ? eff / 4 : 0;
  if (nvp <= T) {
    for (int i = 0; i < T; ++i)
      CHECK_TRUE(o[i] == (i < nvp ? i : -1), "row %d dense slot %d = %d", row,
                 i, o[i]);
    CHECK_TRUE(
        std::multiset<int>(o, o + T) == std::multiset<int>(full, full + T),
        "row %d dense set differs from the native path", row);
    return true;
  }
  const bool has_tail = tail >= 0 && tail < nvp;
  if (has_tail)
    CHECK_TRUE(o[0] == tail, "row %d tail %d not first (%d)", row, tail, o[0]);
  std::vector<float> page(nvp, -INFINITY);
  for (int p = 0; p < nvp; ++p) {
    const int b = c.bt[static_cast<size_t>(seq) * c.max_pages + p];
    for (int j = 0; j < kGroups; ++j)
      if (p * kGroups + j < causal)
        page[p] = std::max(page[p], cpu_group_score(c, row, b, j));
  }
  std::set<int> chosen;
  float min_in = INFINITY, max_score = 0.0f;
  for (int i = 0; i < T; ++i) {
    CHECK_TRUE(o[i] >= 0 && o[i] < nvp, "row %d slot %d page %d", row, i, o[i]);
    CHECK_TRUE(chosen.insert(o[i]).second, "row %d duplicate page %d", row,
               o[i]);
    if (o[i] != tail) min_in = std::min(min_in, page[o[i]]);
  }
  float max_out = -INFINITY;
  for (int p = 0; p < nvp; ++p) {
    max_score = std::max(max_score, std::fabs(page[p]));
    if (p != tail && !chosen.count(p)) max_out = std::max(max_out, page[p]);
  }
  CHECK_TRUE(min_in >= max_out - 1e-3f * (1.0f + max_score),
             "row %d selection margin: in %.6f < out %.6f", row, min_in,
             max_out);
  // Same rows, other scorer and merge: only near-ties may be swapped.
  const std::set<int> native_set(full, full + T);
  CHECK_TRUE(native_set.size() == static_cast<size_t>(T) &&
                 (!has_tail || native_set.count(tail)),
             "row %d native pages: duplicates or no tail", row);
  for (int p : native_set)
    CHECK_TRUE(
        p >= 0 && p < nvp &&
            (chosen.count(p) || page[p] <= min_in + 1e-4f * (1.0f + max_score)),
        "row %d: native page %d missing beyond a near-tie", row, p);
  if (seq == 2) {
    // All pages tie: lowest non-tail pages in ascending order after the tail.
    int want = 0, i = has_tail ? 1 : 0;
    for (; i < T; ++i, ++want) {
      if (want == tail) ++want;
      CHECK_TRUE(o[i] == want, "row %d tie slot %d = %d, want %d", row, i, o[i],
                 want);
    }
  }
  return true;
}

// The merge alone, on lists that the scorer hardly ever gives: many pages in
// several lists, with other keys or the same, pages whose numbers differ by
// 2048, short and empty lists, a tail page and pages past the end among them.
bool test_merge_lists(OnecatStream st) {
  std::printf("[RUN ] merge of the shards' lists\n");
  Rng rng{0xabcdef01ull};
  int checked = 0;
  for (int count : {1, 2, 4})
    for (int topk : {1, 17, 129, 256})
      for (int span : {300, 5000, 65536}) {  // pages the lists are drawn from
        const int rows = 7, max_pages = 65536;
        std::vector<int32_t> lens = {max_pages * kBlock - 5, 3000 * kBlock},
                             t2s, qpos;
        std::vector<uint64_t> lists(static_cast<size_t>(count) * rows * topk,
                                    0);
        std::vector<int32_t> want(static_cast<size_t>(rows) * topk, -1);
        for (int row = 0; row < rows; ++row) {
          const int seq = row % 2, visible = (lens[seq] + kBlock - 1) / kBlock;
          t2s.push_back(seq);
          qpos.push_back(lens[seq] - 1 - rng.below(kBlock * 40));
          const int nvp = std::min(visible, (qpos[row] + kBlock) / kBlock);
          const int tail = qpos[row] / kBlock;
          const int stride = row == 3 ? 2048 : 1;  // pages of few hash slots
          std::vector<uint32_t> best(max_pages, 0);
          for (int r = 0; r < count; ++r) {
            const int n =
                row == 5 ? 0 : (row == 6 ? rng.below(topk + 1) : topk);
            std::set<int> pages;
            for (int tries = 0;
                 static_cast<int>(pages.size()) < n && tries < 8 * n + 64;
                 ++tries) {
              const int64_t p = static_cast<int64_t>(rng.below(span)) * stride;
              pages.insert(
                  static_cast<int>(rng.below(40) == 0 ? tail : p % max_pages));
            }
            std::vector<uint64_t> list;
            for (int p : pages) {
              const uint32_t key =
                  0x80000001u + (row == 2 ? rng.below(3) : rng.below(1 << 24));
              list.push_back(static_cast<uint64_t>(key) << 32 |
                             static_cast<uint32_t>(~p));
              if (p != tail && p < nvp) best[p] = std::max(best[p], key);
            }
            std::sort(list.rbegin(), list.rend());
            std::copy(
                list.begin(), list.end(),
                lists.begin() + (static_cast<size_t>(r) * rows + row) * topk);
          }
          std::vector<uint64_t> all;
          for (int p = 0; p < max_pages; ++p)
            if (best[p] != 0)
              all.push_back(static_cast<uint64_t>(best[p]) << 32 |
                            static_cast<uint32_t>(~p));
          std::sort(all.rbegin(), all.rend());
          int32_t* w = want.data() + static_cast<size_t>(row) * topk;
          if (nvp <= topk) {
            for (int i = 0; i < topk; ++i) w[i] = i < nvp ? i : -1;
            continue;
          }
          const int lead = tail < nvp ? 1 : 0;
          if (lead == 1) w[0] = tail;
          for (int i = lead;
               i < topk && i - lead < static_cast<int>(all.size()); ++i)
            w[i] = static_cast<int32_t>(~static_cast<uint32_t>(all[i - lead]));
        }
        Dev d_lists(lists.size() * 8), d_out(want.size() * 4), d_t2s(rows * 4),
            d_pos(rows * 4), d_len(8);
        std::vector<int32_t> got(want.size(), 0x7777);
        CHECK_TRUE(upload(d_lists, lists) && upload(d_out, got) &&
                       upload(d_t2s, t2s) && upload(d_pos, qpos) &&
                       upload(d_len, lens),
                   "merge upload");
        CHECK_CUDA(cudaStreamSynchronize(nullptr));
        OnecatQsaShardSelectDesc d{};
        d.token_to_seq = d_t2s.as<int32_t>();
        d.query_positions = d_pos.as<int32_t>();
        d.seq_lens = d_len.as<int32_t>();
        d.gathered_pairs = d_lists.p;
        d.out_topk_pages = d_out.as<int32_t>();
        d.num_seqs = 2;
        d.num_rows = rows;
        d.max_pages = max_pages;
        d.block_size = kBlock;
        d.topk_num_pages = topk;
        d.shard_count = count;
        CHECK_OK(onecat_qsa_shard_select_merge(&d, st));
        CHECK_OK(onecat_stream_sync(st));
        CHECK_TRUE(download(got, d_out), "merge download");
        for (size_t i = 0; i < want.size(); ++i)
          CHECK_TRUE(got[i] == want[i],
                     "TP%d top %d of %d pages, row %zu slot %zu: %d, want %d",
                     count, topk, span, i / topk, i % topk, got[i], want[i]);
        checked += rows;
      }
  std::printf("[PASS] merge of the shards' lists (%d rows)\n", checked);
  return true;
}

// A rank's own list from scores made for it, against a full sort. Each row is a
// pattern of its own.
bool test_local_lists(OnecatStream st) {
  std::printf("[RUN ] a rank's list of its best pages\n");
  Rng rng{0x13572468ull};
  const int rows = 7;
  int checked = 0;
  for (int count : {1, 2, 4})
    for (int topk : {1, 17, 129, 256})
      for (int pages : {300, 1024, 1025, 1100, 3000, 10240, 33000}) {
        const int rpb = kGroups / count, rank = rng.below(count);
        const int stride = (pages * rpb + 31) / 32 * 32;
        const std::vector<int32_t> lens = {pages * kBlock - 3}, t2s(rows, 0);
        std::vector<int32_t> qpos(rows);
        std::vector<float> scores(static_cast<size_t>(rows) * stride, -1.0f);
        std::vector<uint64_t> want(static_cast<size_t>(rows) * topk, 0),
            got(want.size(), ~0ull);
        for (int row = 0; row < rows; ++row) {
          qpos[row] = lens[0] - 1 - (row % 3) * 5;
          const int visible = (qpos[row] + kBlock) / kBlock,
                    tail = qpos[row] / kBlock;
          const int groups = (qpos[row] + 1) / (kBlock / kGroups);
          std::vector<uint64_t> all;
          for (int p = 0; p < pages; ++p) {
            float best = 0.0f;
            bool any = false;
            for (int j = 0; j < rpb; ++j) {
              float v = rng.uni(0.0f, 50.0f);
              if (row == 1) v = 7.0f;  // all alike
              if (row == 2)
                v = static_cast<float>(rng.below(3));  // three scores
              if (row == 3)
                v = 5.0f + rng.below(900) * 4.8e-7f;  // alike in the upper bits
              // As few pages above a bound as a bound for every 32 of 512 pages
              // allows.
              if (row == 4)
                v = (p < 512 && p % 32 < 8 ? 60.0f : 0.0f) +
                    rng.uni(0.0f, 10.0f);
              if (row == 5) v = static_cast<float>(p) * 0.01f;
              if (row == 6) v = static_cast<float>(pages - p) * 0.01f;
              scores[static_cast<size_t>(row) * stride + p * rpb + j] = v;
              if (p * kGroups + j * count + rank >= groups) continue;
              best = any ? std::max(best, v) : v;
              any = true;
            }
            if (!any || p == tail || p >= visible) continue;
            uint32_t bits;
            std::memcpy(&bits, &best, 4);
            bits |= 0x80000000u;  // the order of floats that are not negative
            all.push_back(static_cast<uint64_t>(bits) << 32 |
                          static_cast<uint32_t>(~p));
          }
          std::sort(all.rbegin(), all.rend());
          std::copy_n(all.begin(), std::min<size_t>(topk, all.size()),
                      want.begin() + static_cast<size_t>(row) * topk);
        }
        Dev d_scores(scores.size() * 4), d_out(got.size() * 8), d_t2s(rows * 4),
            d_pos(rows * 4), d_len(4);
        CHECK_TRUE(upload(d_scores, scores) && upload(d_out, got) &&
                       upload(d_t2s, t2s) && upload(d_pos, qpos) &&
                       upload(d_len, lens),
                   "local upload");
        CHECK_CUDA(cudaStreamSynchronize(nullptr));
        OnecatQsaShardSelectDesc d{};
        d.token_to_seq = d_t2s.as<int32_t>();
        d.query_positions = d_pos.as<int32_t>();
        d.seq_lens = d_len.as<int32_t>();
        d.scores = d_scores.as<float>();
        d.local_pairs = d_out.p;
        d.num_seqs = 1;
        d.num_rows = rows;
        d.max_pages = pages;
        d.block_size = kBlock;
        d.topk_num_pages = topk;
        d.shard_rank = rank;
        d.shard_count = count;
        CHECK_OK(onecat_qsa_shard_select_local(&d, st));
        CHECK_OK(onecat_stream_sync(st));
        CHECK_TRUE(download(got, d_out), "local download");
        for (size_t i = 0; i < want.size(); ++i)
          CHECK_TRUE(got[i] == want[i],
                     "TP%d top %d of %d pages, row %zu slot %zu: %016llx, want "
                     "%016llx",
                     count, topk, pages, i / topk, i % topk,
                     static_cast<unsigned long long>(got[i]),
                     static_cast<unsigned long long>(want[i]));
        checked += rows;
      }
  std::printf("[PASS] a rank's list of its best pages (%d rows)\n", checked);
  return true;
}

bool test_shard_select(OnecatSession sess, OnecatStream st) {
  std::printf("[RUN ] sharded page selection TP1/TP2/TP4\n");
  Rng rng{0xfeedbeefull};
  const SelCase c = make_case(rng);
  SelInputs in(c);
  CHECK_TRUE(in.put(c), "select upload");
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  std::vector<int32_t> native;
  if (!run_native(sess, st, c, in, native)) return false;
  const int rows = static_cast<int>(c.t2s.size());
  for (int gate : {0, 2048}) {
    std::vector<int32_t> ref;
    for (int count : {1, 2, 4}) {
      std::vector<std::vector<float>> scores;
      for (int codec : {0, 1})
        // The split moves rows 5 to 7 from a one-sequence tile to a mixed one.
        for (const std::vector<int>& chunks :
             {std::vector<int>{rows}, std::vector<int>{5, rows - 5}}) {
          Selection got;
          if (!run_select(sess, st, c, in, codec, count, gate, chunks, got))
            return false;
          if (ref.empty()) ref = got.pages;
          if (scores.empty()) scores = got.scores;
          CHECK_TRUE(got.pages == ref,
                     "gate %d codec %d TP%d chunks %zu: pages differ", gate,
                     codec, count, chunks.size());
          for (int r = 0; r < count; ++r)
            CHECK_TRUE(
                std::memcmp(got.scores[r].data(), scores[r].data(),
                            scores[r].size() * 4) == 0,
                "gate %d codec %d TP%d rank %d chunks %zu: scores differ", gate,
                codec, count, r, chunks.size());
        }
    }
    for (int row = 0; row < rows; ++row)
      if (!check_row(c, row, ref, native, gate)) return false;
  }
  OnecatQsaShardSelectDesc bad{};
  bad.num_rows = 1;
  bad.shard_count = 3;
  bad.topk_num_pages = 4;
  CHECK_TRUE(onecat_qsa_shard_select_local(&bad, st) != ONECAT_OK,
             "shard_count 3 must be rejected");
  bad.shard_count = 2;
  bad.idx_codec = 2;
  CHECK_TRUE(onecat_qsa_shard_select_local(&bad, st) != ONECAT_OK,
             "idx_codec 2 must be rejected");
  std::printf("[PASS] sharded page selection TP1/TP2/TP4\n");
  return true;
}

// What a prompt pass does on a sharded index: every rank looks its rows of the
// passes' pages up in the order of the block table, the parts are gathered one
// behind the other, and the native path runs on them.
bool test_whole_index(OnecatSession sess, OnecatStream st) {
  std::printf("[RUN ] an index put together from its shards\n");
  Rng rng{0x1234567ull};
  const SelCase c = make_case(rng);
  SelInputs in(c);
  CHECK_TRUE(in.put(c), "select upload");
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  std::vector<int32_t> want, got;
  if (!run_native(sess, st, c, in, want)) return false;
  const size_t pages = c.bt.size(), part = pages + 777;
  for (int count : {2, 4}) {
    const size_t rpb = kGroups / count, part_bytes = part * rpb * kFp16Row;
    Dev whole(part_bytes * count);
    CHECK_TRUE(whole.p, "whole alloc");
    for (int r = 0; r < count; ++r) {
      std::vector<uint8_t> host(static_cast<size_t>(c.num_blocks) * rpb *
                                kFp16Row);
      for (int b = 0; b < c.num_blocks; ++b)
        for (int j = r; j < kGroups; j += count)
          std::memcpy(
              host.data() + (static_cast<size_t>(b) * rpb + j / count) * kFp16Row,
              c.global_f16.data() +
                  (static_cast<size_t>(b) * kGroups + j) * kFp16Row,
              kFp16Row);
      Dev shard(host.size());
      CHECK_TRUE(upload(shard, host), "shard upload");
      CHECK_CUDA(cudaStreamSynchronize(nullptr));
      CHECK_OK(onecat_embedding_lookup_fp16(
          in.bt.as<int32_t>(), shard.p, whole.as<uint8_t>() + r * part_bytes,
          static_cast<int32_t>(pages), static_cast<int32_t>(kDim * rpb),
          INT32_MAX, st));
      CHECK_OK(onecat_stream_sync(st));
    }
    std::vector<int32_t> rows;
    for (size_t i = 0; i < pages; ++i)
      for (int g = 0; g < kGroups; ++g)
        rows.push_back(static_cast<int32_t>((g % count) * part * rpb + i * rpb +
                                            g / count));
    Dev table(rows.size() * 4);
    CHECK_TRUE(upload(table, rows), "table upload");
    CHECK_CUDA(cudaStreamSynchronize(nullptr));
    if (!run_native(sess, st, c, in, got, &whole, &table)) return false;
    // The native path lists a row's pages as its warps come to them.
    for (size_t row = 0; row < c.t2s.size(); ++row)
      for (auto* v : {&want, &got})
        std::sort(v->begin() + row * c.topk, v->begin() + (row + 1) * c.topk);
    CHECK_TRUE(got == want, "TP%d: pages differ from the native path", count);
  }
  std::printf("[PASS] an index put together from its shards\n");
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM SM70 Sharded QSA Index Suite ===\n");
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf(
        "[SKIP] No CUDA GPU detected; skipping test_qsa_index_shard.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  bool ok = test_pre_index_codec(st, 40, true);
  ok = ok && test_pre_index_codec(st, 150, false);
  ok = test_local_lists(st) && ok;
  ok = test_merge_lists(st) && ok;
  ok = test_shard_select(sess, st) && ok;
  ok = test_whole_index(sess, st) && ok;
  onecat_stream_sync(st);
  onecat_session_destroy(sess);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL SHARDED QSA INDEX TESTS PASSED ===\n");
  return 0;
}
