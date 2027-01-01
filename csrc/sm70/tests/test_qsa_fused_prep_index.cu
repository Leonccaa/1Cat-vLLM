// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Index rows of the fused d256 QK-norm/RoPE/KV-write kernel
// (single GPU, TP ranks simulated). For either codec each rank must store
// exactly its groups (g % count == rank): the FP16 rows of the replicated
// index byte for byte, or their INT8 encoding. Every other row stays
// untouched, and Q/K/V, the KV cache, the ring and q_idx do not change.
// Sequences cover all four group offsets, a page crossing inside one chunk,
// ring-supplied groups, a group that starts at position 0 and an inactive
// slot. Rotary positions of their own turn Q and K and nothing else.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers.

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

constexpr int kDim = 128;
constexpr int kRowBytes = kDim + 4;
constexpr int kGroups = 4;
constexpr int kBlock = 16;
constexpr int kHeadDim = 256;
constexpr int kQHeads = 2;
constexpr int kKvHeads = 1;
constexpr int kIdxHeads = 4;
constexpr int kMaxPages = 8;

struct Rng {
  uint64_t s;
  float uni(float lo, float hi) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return lo +
           (hi - lo) * static_cast<float>((s >> 11) & 0xffffffu) / 16777216.0f;
  }
};

// Device buffer freed on scope exit. The compute stream is non-blocking, so
// every legacy-stream copy or memset is followed by a device sync.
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
  bool put(const std::vector<T>& h) {
    return p && h.size() * sizeof(T) <= n &&
           cudaMemcpy(p, h.data(), h.size() * sizeof(T),
                      cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess;
  }
  bool fill(int byte) {
    return p && cudaMemset(p, byte, n) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess;
  }
  std::vector<uint8_t> get() const {
    std::vector<uint8_t> h(n);
    if (cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost) != cudaSuccess)
      h.clear();
    return h;
  }
};

void quantize_row(const __half* x, uint8_t* out) {
  float amax = 0.0f;
  for (int i = 0; i < kDim; ++i)
    amax = std::max(amax, std::fabs(__half2float(x[i])));
  const float s = (amax == 0.0f) ? 1.0f : amax / 127.0f;
  for (int i = 0; i < kDim; ++i) {
    const float c = std::min(
        127.0f, std::max(-127.0f, std::nearbyint(__half2float(x[i]) / s)));
    out[i] = static_cast<uint8_t>(static_cast<int8_t>(c));
  }
  std::memcpy(out + kDim, &s, sizeof(float));
}

struct Inputs {
  int num_seqs = 0, num_tokens = 0, num_blocks = 0;
  std::vector<int32_t> pos, qsl, bt, slots, slot_map;
  std::vector<int32_t> rope;  // empty: the kernel gets no rotary positions
  std::vector<__half> q, k, v, qk, ring, qn, kn, iqn, ikn;
  std::vector<float> cs;
};

Inputs make_inputs() {
  Inputs in;
  Rng rng{0x5eed1234ull};
  // {first position, tokens, ring slot}. Completed groups land on offsets
  // 3,0 (page crossing) | 1 | 2 | 3 | 0 (from position 0) | 1,2 | none.
  const int seqs[][3] = {{13, 8, 0}, {37, 5, 1},  {58, 3, 2}, {63, 1, 3},
                         {0, 4, 4},  {100, 8, 5}, {40, 6, -1}};
  in.num_seqs = static_cast<int>(sizeof(seqs) / sizeof(seqs[0]));
  in.num_blocks = in.num_seqs * kMaxPages + 2;
  std::vector<int32_t> perm(in.num_blocks);
  for (int i = 0; i < in.num_blocks; ++i)
    perm[i] = (i * 37 + 11) % in.num_blocks;
  in.bt.resize(static_cast<size_t>(in.num_seqs) * kMaxPages);
  for (size_t i = 0; i < in.bt.size(); ++i) in.bt[i] = perm[i];
  in.qsl.push_back(0);
  for (int s = 0; s < in.num_seqs; ++s) {
    for (int t = 0; t < seqs[s][1]; ++t) {
      const int p = seqs[s][0] + t;
      in.pos.push_back(p);
      in.slot_map.push_back(in.bt[s * kMaxPages + p / kBlock] * kBlock +
                            p % kBlock);
    }
    in.qsl.push_back(static_cast<int32_t>(in.pos.size()));
    in.slots.push_back(seqs[s][2]);
  }
  in.num_tokens = static_cast<int>(in.pos.size());
  auto randv = [&](std::vector<__half>& v, size_t n, float lo, float hi) {
    v.resize(n);
    for (auto& x : v) x = __float2half(rng.uni(lo, hi));
  };
  const size_t t = in.num_tokens;
  randv(in.q, t * kQHeads * kHeadDim, -2.0f, 2.0f);
  randv(in.k, t * kKvHeads * kHeadDim, -2.0f, 2.0f);
  randv(in.v, t * kKvHeads * kHeadDim, -2.0f, 2.0f);
  randv(in.qk, t * (kIdxHeads + 1) * kDim, -3.0f, 3.0f);
  randv(in.ring, 6ull * ONECAT_QSA_RING_SLOT_BYTES / 2, -2.0f, 2.0f);
  randv(in.qn, kHeadDim, 0.5f, 1.5f);
  randv(in.kn, kHeadDim, 0.5f, 1.5f);
  randv(in.iqn, kDim, 0.5f, 1.5f);
  randv(in.ikn, kDim, 0.5f, 1.5f);
  const int max_pos = kMaxPages * kBlock;
  in.cs.resize(static_cast<size_t>(max_pos) * 64);
  for (int p = 0; p < max_pos; ++p)
    for (int i = 0; i < 32; ++i) {
      const double a = p / std::pow(10000.0, i / 32.0);
      in.cs[p * 64 + i] = static_cast<float>(std::cos(a));
      in.cs[p * 64 + 32 + i] = static_cast<float>(std::sin(a));
    }
  return in;
}

struct Outputs {
  std::vector<uint8_t> idx, q, k, k_cache, v_cache, q_idx, ring;
};

bool run(OnecatStream st, const Inputs& in, int codec, int rank, int count,
         size_t idx_bytes, Outputs& out, bool expect_reject = false) {
  const size_t cache_elems =
      static_cast<size_t>(in.num_blocks) * kBlock * kKvHeads * kHeadDim;
  Dev q(in.q.size() * 2), k(in.k.size() * 2), v(in.v.size() * 2);
  Dev qk(in.qk.size() * 2), ring(in.ring.size() * 2), qn(kHeadDim * 2);
  Dev kn(kHeadDim * 2), iqn(kDim * 2), ikn(kDim * 2), cs(in.cs.size() * 4);
  Dev pos(in.pos.size() * 4), qsl(in.qsl.size() * 4), bt(in.bt.size() * 4);
  Dev slots(in.slots.size() * 4), smap(in.slot_map.size() * 4);
  Dev rope(in.pos.size() * 4);
  Dev kc(cache_elems * 2), vc(cache_elems * 2), idx(idx_bytes);
  Dev qidx(static_cast<size_t>(in.num_tokens) * kIdxHeads * kDim * 2);
  CHECK_TRUE(q.put(in.q) && k.put(in.k) && v.put(in.v) && qk.put(in.qk) &&
                 ring.put(in.ring) && qn.put(in.qn) && kn.put(in.kn) &&
                 iqn.put(in.iqn) && ikn.put(in.ikn) && cs.put(in.cs) &&
                 pos.put(in.pos) && qsl.put(in.qsl) && bt.put(in.bt) &&
                 slots.put(in.slots) && smap.put(in.slot_map) && kc.fill(0) &&
                 vc.fill(0) && idx.fill(0xAB) && qidx.fill(0) &&
                 rope.put(in.rope),
             "upload");
  OnecatQsaFusedPrepDesc d{};
  d.q = q.p;
  d.k = k.p;
  d.v = v.p;
  d.q_norm_w = qn.p;
  d.k_norm_w = kn.p;
  d.cos_sin_cache = cs.p;
  d.positions = static_cast<const int32_t*>(pos.p);
  d.slot_mapping = static_cast<const int32_t*>(smap.p);
  d.k_cache = kc.p;
  d.v_cache = vc.p;
  d.qk_raw = qk.p;
  d.idx_q_norm_w = iqn.p;
  d.idx_k_norm_w = ikn.p;
  d.query_start_loc = static_cast<const int32_t*>(qsl.p);
  d.block_table = static_cast<const int32_t*>(bt.p);
  d.state_slots = static_cast<const int32_t*>(slots.p);
  d.out_state_slots = nullptr;
  d.raw_k_ring = ring.p;
  d.k_idx_cache = idx.p;
  d.q_idx_out = qidx.p;
  d.num_seqs = in.num_seqs;
  d.num_tokens = in.num_tokens;
  d.num_q_heads = kQHeads;
  d.num_kv_heads = kKvHeads;
  d.idx_heads = kIdxHeads;
  d.page_size_idx = kGroups;
  d.max_pages = kMaxPages;
  d.rms_eps = 1e-6f;
  d.gemma_norm = false;
  d.mrope_section[0] = d.mrope_section[1] = 11;
  d.mrope_section[2] = 10;
  d.compute_q = true;
  d.idx_codec = codec;
  d.idx_shard_rank = rank;
  d.idx_shard_count = count;
  if (!in.rope.empty()) d.rope_positions = static_cast<const int32_t*>(rope.p);
  const OnecatStatus s =
      onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(&d, st);
  if (expect_reject) {
    CHECK_TRUE(s == ONECAT_ERR_INVALID_ARG,
               "codec %d rank %d count %d accepted", codec, rank, count);
    return true;
  }
  CHECK_TRUE(s == ONECAT_OK, "fused prep codec %d rank %d count %d -> %d",
             codec, rank, count, static_cast<int>(s));
  CHECK_TRUE(onecat_stream_sync(st) == ONECAT_OK, "stream sync");
  out.idx = idx.get();
  out.q = q.get();
  out.k = k.get();
  out.k_cache = kc.get();
  out.v_cache = vc.get();
  out.q_idx = qidx.get();
  out.ring = ring.get();
  CHECK_TRUE(!out.idx.empty() && !out.ring.empty(), "download");
  return true;
}

bool test_fused_prep_index(OnecatStream st) {
  std::printf("[RUN ] fused d256 prep index rows by codec and shard\n");
  const Inputs in = make_inputs();
  Outputs ref;
  const size_t fp16_bytes =
      static_cast<size_t>(in.num_blocks) * kGroups * kDim * 2;
  if (!run(st, in, 0, 0, 0, fp16_bytes, ref)) return false;
  // Rows the FP16 run wrote, as (block, group).
  std::vector<std::pair<int, int>> written;
  for (int b = 0; b < in.num_blocks; ++b)
    for (int j = 0; j < kGroups; ++j) {
      const uint8_t* r =
          ref.idx.data() + (static_cast<size_t>(b) * kGroups + j) * kDim * 2;
      if (std::any_of(r, r + kDim * 2, [](uint8_t x) { return x != 0xAB; }))
        written.emplace_back(b, j);
    }
  CHECK_TRUE(written.size() == 8, "expected 8 completed groups, got %zu",
             written.size());
  int offsets = 0;
  for (const auto& w : written) offsets |= 1 << w.second;
  CHECK_TRUE(offsets == 0xF, "group offsets covered: 0x%x", offsets);

  // Invalid shard geometry is rejected before any launch.
  Outputs unused;
  for (int codec : {0, 1}) {
    if (!run(st, in, codec, 0, 3, 64, unused, true) ||
        !run(st, in, codec, 2, 2, 64, unused, true) ||
        !run(st, in, codec, 1, 0, 64, unused, true) ||
        !run(st, in, codec, 0, -1, 64, unused, true))
      return false;
  }
  if (!run(st, in, 2, 0, 2, 64, unused, true)) return false;

  for (int codec : {0, 1}) {
    const size_t row_bytes = codec == 0 ? kDim * 2 : kRowBytes;
    // Count 0 is one shard, like count 1.
    for (int count : {0, 1, 2, 4}) {
      const int shards = std::max(count, 1);
      const int rpb = kGroups / shards;
      const size_t bytes = static_cast<size_t>(in.num_blocks) * rpb * row_bytes;
      for (int rank = 0; rank < shards; ++rank) {
        Outputs got;
        if (!run(st, in, codec, rank, count, bytes, got)) return false;
        CHECK_TRUE(got.q == ref.q && got.k == ref.k &&
                       got.k_cache == ref.k_cache &&
                       got.v_cache == ref.v_cache && got.q_idx == ref.q_idx &&
                       got.ring == ref.ring,
                   "codec %d count %d rank %d: non-index outputs changed",
                   codec, count, rank);
        std::vector<uint8_t> want(bytes, 0xAB);
        for (const auto& w : written) {
          if (w.second % shards != rank) continue;
          const uint8_t* src =
              ref.idx.data() +
              (static_cast<size_t>(w.first) * kGroups + w.second) * kDim * 2;
          uint8_t* dst = want.data() + (static_cast<size_t>(w.first) * rpb +
                                        w.second / shards) *
                                           row_bytes;
          if (codec == 0) {
            std::memcpy(dst, src, row_bytes);
          } else {
            quantize_row(reinterpret_cast<const __half*>(src), dst);
          }
        }
        for (size_t i = 0; i < bytes; ++i)
          CHECK_TRUE(got.idx[i] == want[i],
                     "codec %d count %d rank %d byte %zu (row %zu): %u != %u",
                     codec, count, rank, i, i / row_bytes, got.idx[i], want[i]);
      }
    }
  }
  std::printf("[PASS] fused d256 prep index rows (%zu groups)\n",
              written.size());
  return true;
}

// The raw K rows of the ring, without each slot's group entry.
std::vector<uint8_t> ring_rows(const Outputs& o) {
  std::vector<uint8_t> rows;
  for (size_t at = 0; at < o.ring.size(); at += ONECAT_QSA_RING_SLOT_BYTES)
    rows.insert(rows.end(), o.ring.begin() + at,
                o.ring.begin() + at + 4 * kDim * 2);
  return rows;
}

// Behind a picture a token's place in the rotary tables is not its place in the
// KV cache. Q, K and the index's Q must come out as if every position were the
// rotary one, the KV cache slots and V as if there were no rotary positions.
// The index's compressed keys are checked in test_qsa_index_rope.
bool test_rope_positions(OnecatStream st) {
  std::printf("[RUN ] fused d256 prep with rotary positions of their own\n");
  const Inputs in = make_inputs();
  const size_t bytes = static_cast<size_t>(in.num_blocks) * kGroups * kDim * 2;
  Inputs turned = in, both = in, same = in;
  for (int s = 0; s < in.num_seqs; ++s)
    for (int t = in.qsl[s]; t < in.qsl[s + 1]; ++t)
      turned.pos[t] = (s % 2 != 0) ? in.pos[t] / 2 : in.pos[t] + 3 * s + 1;
  both.rope = turned.pos;
  same.rope = in.pos;
  Outputs plain, want, got, twice;
  if (!run(st, in, 0, 0, 0, bytes, plain) ||
      !run(st, turned, 0, 0, 0, bytes, want) ||
      !run(st, both, 0, 0, 0, bytes, got) ||
      !run(st, same, 0, 0, 0, bytes, twice))
    return false;
  CHECK_TRUE(want.q != plain.q && want.k != plain.k && want.idx != plain.idx,
             "the two sets of positions give the same results");
  CHECK_TRUE(got.q == want.q && got.k == want.k && got.k_cache == want.k_cache,
             "Q and K did not turn by the rotary positions");
  CHECK_TRUE(got.q_idx == want.q_idx && got.idx != plain.idx,
             "the index did not turn by the rotary positions");
  CHECK_TRUE(got.v_cache == plain.v_cache && ring_rows(got) == ring_rows(plain),
             "rotary positions reached the raw K ring or V");
  CHECK_TRUE(twice.q == plain.q && twice.k == plain.k &&
                 twice.k_cache == plain.k_cache && twice.idx == plain.idx &&
                 twice.q_idx == plain.q_idx && ring_rows(twice) == ring_rows(plain),
             "equal rotary positions changed a result");
  std::printf("[PASS] fused d256 prep with rotary positions of their own\n");
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM SM70 Fused Prep Sharded Index Suite ===\n");
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf(
        "[SKIP] No CUDA GPU detected; skipping test_qsa_fused_prep_index.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  const bool ok = test_fused_prep_index(st) && test_rope_positions(st);
  onecat_stream_sync(st);
  onecat_session_destroy(sess);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL FUSED PREP SHARDED INDEX TESTS PASSED ===\n");
  return 0;
}
