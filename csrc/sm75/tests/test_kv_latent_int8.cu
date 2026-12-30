// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — contract test of the DCP-sharded INT8 latent cache (SM75):
// `onecat_attn_paged_latent_write_int8`, `onecat_kv_block_copy_bytes` and the INT8 attention
// `onecat_attn_mla_dcp_int8` over the window ring and the compressed cache.
//
// A rank holds whole virtual blocks: vb % dcp_size == dcp_rank, physical block vb / dcp_size; the
// dummy block is mapped on every rank. Host references:
//   writer: every byte of the cache and the scales, ratios 1 and 2, dim 512 and 128, dcp 1, 2, 4
//           and 8, the first and last row of a block, unmapped and dummy blocks, padding rows;
//   copy:   every byte of the cache, pairs of one rank, of two ranks, with -1 and the dummy block;
//   attn:   the partials of all ranks, merged by their LSE, against one softmax over the window keys
//           and the top-k keys; each rank's cache holds only its own blocks. Decode steps read the
//           window from the ring, prefill steps read the positions of the step from kv_normed.
//   args:   invalid ratio, dcp_size and dcp_rank are refused.
// An argument restricts the run to one of these groups.
// STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops_attention_mla.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define MUST(expr)                                                                          \
  do {                                                                                      \
    if ((expr) != 0) {                                                                      \
      std::fprintf(stderr, "[FAIL] %s:%d: %s: %s\n", __FILE__, __LINE__, #expr,             \
                   onecat_last_error());                                                    \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

void report(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) ++g_failures;
}

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(const std::vector<T>& h) : n(h.size()) {
    MUST(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)));
    MUST(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  std::vector<T> read() const {
    std::vector<T> h(n);
    MUST(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

constexpr int kPage = 16;          // block_size in tokens
constexpr int kBlocks = 16;        // max_blocks_per_seq
constexpr int kVirtual = 64;       // virtual blocks; the dummy block is kVirtual
constexpr int kSeqs = 3;
constexpr uint8_t kPoisonByte = 0x55;

// Physical block of `vb` on `rank`, -1 if the rank does not hold it (the contract).
int phys_block(int vb, int dcp, int rank) {
  if (vb < 0) return -1;
  if (vb == kVirtual) return kVirtual / dcp;
  return vb % dcp == rank ? vb / dcp : -1;
}

// Distinct virtual blocks per sequence, one unmapped entry and one dummy entry.
std::vector<int32_t> block_table(std::mt19937& rng, bool hole_and_dummy) {
  std::vector<int32_t> ids(kVirtual);
  for (int i = 0; i < kVirtual; ++i) ids[i] = i;
  std::shuffle(ids.begin(), ids.end(), rng);
  std::vector<int32_t> table(ids.begin(), ids.begin() + kSeqs * kBlocks);
  if (hole_and_dummy) {
    table[kBlocks + 1] = -1;
    table[2 * kBlocks + 2] = kVirtual;
  }
  return table;
}

std::vector<__half> random_half(std::mt19937& rng, size_t n, float sigma) {
  std::normal_distribution<float> gauss(0.0f, sigma);
  std::vector<__half> v(n);
  for (auto& x : v) x = __float2half_rn(gauss(rng));
  return v;
}

// ---- writer -------------------------------------------------------------------------------

void run_writer(OnecatStream stream) {
  for (int dim : {512, 128}) {
    for (int ratio : {1, 2}) {
      for (int dcp : {1, 2, 4, 8}) {
        for (int rank = 0; rank < dcp; ++rank) {
          std::mt19937 rng(dim + 7 * ratio);
          std::vector<int32_t> table = block_table(rng, true);
          // Every position of three sequences, a padding row and a row without a sequence.
          std::vector<int32_t> seq, pos;
          for (int s = 0; s < kSeqs; ++s) {
            for (int p = 0; p < kBlocks * kPage; ++p) {
              seq.push_back(s);
              pos.push_back(p);
            }
          }
          seq.insert(seq.end(), {0, -1});
          pos.insert(pos.end(), {-1, 3});
          const int n = static_cast<int>(seq.size());
          std::vector<__half> src = random_half(rng, static_cast<size_t>(n) * dim, 1.0f);
          std::fill(src.begin(), src.begin() + 64, __float2half_rn(0.0f));  // an all-zero group

          const int comp_bs = kPage / ratio, groups = dim / 64;
          const size_t rows = static_cast<size_t>(kVirtual + 2) * comp_bs;
          std::vector<int8_t> want_codes(rows * dim, static_cast<int8_t>(kPoisonByte));
          std::vector<float> want_scales(rows * groups);
          std::memset(want_scales.data(), kPoisonByte, want_scales.size() * sizeof(float));
          Dev<int8_t> d_codes(want_codes);
          Dev<float> d_scales(want_scales);
          for (int t = 0; t < n; ++t) {
            if (seq[t] < 0 || pos[t] < 0 || (pos[t] + 1) % ratio != 0) continue;
            const int pb = phys_block(table[seq[t] * kBlocks + pos[t] / kPage], dcp, rank);
            if (pb < 0) continue;
            const size_t row = static_cast<size_t>(pb) * comp_bs + (pos[t] % kPage) / ratio;
            for (int g = 0; g < groups; ++g) {
              const __half* in = &src[static_cast<size_t>(t) * dim + g * 64];
              float amax = 0.0f;
              for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(__half2float(in[i])));
              const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
              want_scales[row * groups + g] = scale;
              for (int i = 0; i < 64; ++i) {
                const long q = std::lrintf(__half2float(in[i]) / scale);
                want_codes[row * dim + g * 64 + i] =
                    static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
              }
            }
          }

          Dev<__half> d_src(src);
          Dev<int32_t> d_table(table), d_seq(seq), d_pos(pos);
          OnecatPagedLatentInt8WriteDesc d{};
          d.src_fp16 = d_src.p;
          d.kv_cache_i8 = d_codes.p;
          d.kv_scales_fp32 = d_scales.p;
          d.block_table = d_table.p;
          d.token_to_seq = d_seq.p;
          d.positions = d_pos.p;
          d.num_tokens = n;
          d.max_blocks_per_seq = kBlocks;
          d.block_size = kPage;
          d.ratio = ratio;
          d.dim = dim;
          d.dcp_size = dcp;
          d.dcp_rank = rank;
          d.virtual_dummy_block = kVirtual;
          d.phys_dummy_block = kVirtual / dcp;
          MUST(onecat_attn_paged_latent_write_int8(&d, stream));
          MUST(onecat_stream_sync(stream));
          const std::vector<int8_t> codes = d_codes.read();
          const std::vector<float> scales = d_scales.read();
          size_t bad_codes = 0, bad_scales = 0;
          for (size_t i = 0; i < codes.size(); ++i) bad_codes += codes[i] != want_codes[i];
          for (size_t i = 0; i < scales.size(); ++i) {
            bad_scales += std::memcmp(&scales[i], &want_scales[i], sizeof(float)) != 0;
          }
          char what[160];
          std::snprintf(what, sizeof(what),
                        "writer dim %d ratio %d dcp %d/%d: %zu codes and %zu scales differ", dim,
                        ratio, dcp, rank, bad_codes, bad_scales);
          report(bad_codes == 0 && bad_scales == 0, what);
        }
      }
    }
  }
}

// ---- block copy ---------------------------------------------------------------------------

void run_copy(OnecatStream stream) {
  for (int bytes : {1040, 133}) {
    for (int dcp : {1, 2, 4, 8}) {
      for (int rank = 0; rank < dcp; ++rank) {
        std::mt19937 rng(bytes);
        std::vector<uint8_t> want(static_cast<size_t>(kVirtual + 2) * bytes);
        for (auto& b : want) b = static_cast<uint8_t>(rng());
        Dev<uint8_t> d_cache(want);
        // Two calls: the dummy block is read by the first and written by the second.
        const std::vector<std::vector<int32_t>> srcs = {
            {0, 1, 2, 3, 4, 5, 6, 7, 17, -1, 19, 20, kVirtual}, {21}};
        const std::vector<std::vector<int32_t>> dsts = {
            {8, 9, 10, 11, 12, 13, 14, 15, 26, 27, -1, 20, 28}, {kVirtual}};
        for (size_t call = 0; call < srcs.size(); ++call) {
          const int pairs = static_cast<int>(srcs[call].size());
          const std::vector<uint8_t> before = want;
          for (int i = 0; i < pairs; ++i) {
            const int s = phys_block(srcs[call][i], dcp, rank);
            const int t = phys_block(dsts[call][i], dcp, rank);
            if (s < 0 || t < 0 || s == t) continue;
            std::memcpy(&want[static_cast<size_t>(t) * bytes],
                        &before[static_cast<size_t>(s) * bytes], bytes);
          }
          Dev<int32_t> d_src(srcs[call]), d_dst(dsts[call]);
          MUST(onecat_kv_block_copy_bytes(d_cache.p, d_src.p, d_dst.p, pairs, bytes, dcp, rank,
                                          kVirtual, kVirtual / dcp, stream));
          MUST(onecat_stream_sync(stream));
        }
        const std::vector<uint8_t> got = d_cache.read();
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
        char what[128];
        std::snprintf(what, sizeof(what), "copy %d bytes dcp %d/%d: %zu bytes differ", bytes, dcp,
                      rank, bad);
        report(bad == 0, what);
      }
    }
  }
}

// ---- INT8 attention -----------------------------------------------------------------------

constexpr int kDim = 512, kWindow = 128, kRing = 144, kHeads = 4, kTopk = 64;

void run_attn_case(OnecatSession sess, OnecatStream stream, int ratio, int dcp, bool prefill) {
  std::mt19937 rng(1000 * ratio + 10 * dcp + prefill);
  const bool dummy = dcp == 1;  // a dummy block is held by every rank, so only one rank may read it
  std::vector<int32_t> table = block_table(rng, false);
  if (dummy) table[2 * kBlocks + 2] = kVirtual;
  table[kBlocks + 1] = -1;
  const int comp_bs = kPage / ratio;

  // The rows of the step: a chunk of three sequences (prefill) or one token each plus a padding row.
  const std::vector<int> first = {0, 100, 40}, count = prefill ? std::vector<int>{40, 40, 40}
                                                               : std::vector<int>{1, 1, 1};
  const std::vector<int> start = prefill ? std::vector<int>{3, 130, 60} : std::vector<int>{3, 255, 140};
  std::vector<int32_t> seq_of, positions, qsl = {0};
  for (int s = 0; s < kSeqs; ++s) {
    for (int i = 0; i < count[s]; ++i) {
      seq_of.push_back(s);
      positions.push_back(prefill ? first[s] + i : start[s]);
    }
    qsl.push_back(static_cast<int32_t>(seq_of.size()));
  }
  if (!prefill) {
    seq_of.push_back(-1);
    positions.push_back(0);
  }
  const int total = static_cast<int>(seq_of.size());
  const int offset = prefill ? 30 : 0;  // the attended rows are a slice of the step
  const int n = total - offset;
  const std::vector<int32_t> t2s(seq_of.begin() + offset, seq_of.end());

  const std::vector<int32_t> slots = {2, 0, 1};
  std::vector<__half> ring = random_half(rng, static_cast<size_t>(kSeqs) * kRing * kDim, 0.3f);
  std::vector<__half> cur = random_half(rng, static_cast<size_t>(total) * kDim, 0.3f);
  std::vector<__half> q = random_half(rng, static_cast<size_t>(dcp) * n * kHeads * kDim, 0.3f);

  // Compressed cache by virtual block: the value every rank has to see for (block, row).
  const size_t vrows = static_cast<size_t>(kVirtual + 1) * comp_bs;
  std::vector<int8_t> codes(vrows * kDim);
  std::vector<float> scales(vrows * 8);
  for (auto& v : codes) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  for (auto& v : scales) v = 0.004f + 0.00002f * static_cast<float>(rng() % 200);

  std::vector<int32_t> topk(static_cast<size_t>(n) * kTopk, -1);
  for (int t = 0; t < n; ++t) {
    if (t2s[t] < 0) continue;
    const int visible = (positions[offset + t] + 1) / ratio;
    std::vector<int32_t> ids(visible);
    for (int i = 0; i < visible; ++i) ids[i] = i;
    std::shuffle(ids.begin(), ids.end(), rng);
    // Keep the first and last row of the first two blocks in the list.
    int w = 0;
    for (int edge : {0, comp_bs - 1, comp_bs, 2 * comp_bs - 1, visible - 1}) {
      if (edge >= 0 && edge < visible) topk[static_cast<size_t>(t) * kTopk + w++] = edge;
    }
    for (int i = 0; i < visible && w < kTopk - 4; ++i) {
      const auto begin = topk.begin() + static_cast<size_t>(t) * kTopk;
      if (std::find(begin, begin + w, ids[i]) == begin + w) begin[w++] = ids[i];
    }
  }

  const float softmax_scale = 0.3f;
  const size_t cells = static_cast<size_t>(dcp) * n * kHeads;
  std::vector<double> sum_w(cells, 0.0), max_s(cells, -1e300), acc(cells * kDim, 0.0);
  std::vector<float> lse_dev_all(cells * dcp);
  std::vector<__half> out_dev_all(cells * dcp * kDim);

  Dev<__half> d_q(q), d_ring(ring), d_cur(cur);
  Dev<int32_t> d_table(table), d_t2s(t2s), d_qsl(qsl), d_slots(slots), d_pos(positions),
      d_topk(topk);
  for (int rank = 0; rank < dcp; ++rank) {
    // The rank's cache: its own blocks, everything else filled with other values.
    const size_t prows = static_cast<size_t>(kVirtual + 2) * comp_bs;
    std::vector<int8_t> local(prows * kDim);
    std::vector<float> local_sc(prows * 8, 0.01f);
    for (auto& v : local) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (int vb = 0; vb <= kVirtual; ++vb) {
      const int pb = phys_block(vb, dcp, rank);
      if (pb < 0) continue;
      std::memcpy(&local[static_cast<size_t>(pb) * comp_bs * kDim],
                  &codes[static_cast<size_t>(vb) * comp_bs * kDim],
                  static_cast<size_t>(comp_bs) * kDim);
      std::memcpy(&local_sc[static_cast<size_t>(pb) * comp_bs * 8],
                  &scales[static_cast<size_t>(vb) * comp_bs * 8],
                  static_cast<size_t>(comp_bs) * 8 * sizeof(float));
    }
    Dev<int8_t> d_comp(local);
    Dev<float> d_comp_sc(local_sc);
    Dev<__half> d_out(std::vector<__half>(cells * kDim, __float2half_rn(77.0f)));
    Dev<float> d_lse(std::vector<float>(cells, 77.0f));
    OnecatMlaDcpInt8AttnDesc d{};
    d.q_fp16 = d_q.p;
    d.win_ring_fp16 = d_ring.p;
    d.kv_normed_fp16 = prefill ? d_cur.p : nullptr;
    d.comp_cache_i8 = d_comp.p;
    d.comp_scales_fp32 = d_comp_sc.p;
    d.block_table = d_table.p;
    d.token_to_seq = d_t2s.p;
    d.query_start_loc = d_qsl.p;
    d.state_slots = d_slots.p;
    d.positions = d_pos.p;
    d.topk_indices = d_topk.p;
    d.out_local_fp16 = d_out.p;
    d.lse_local_fp32 = d_lse.p;
    d.num_tokens = n;
    d.token_offset = offset;
    d.local_q_heads = kHeads;
    d.head_dim = kDim;
    d.max_blocks_per_seq = kBlocks;
    d.block_size = kPage;
    d.ratio = ratio;
    d.window_size = kWindow;
    d.win_ring_len = kRing;
    d.topk = kTopk;
    d.dcp_size = dcp;
    d.dcp_rank = rank;
    d.virtual_dummy_block = kVirtual;
    d.phys_dummy_block = kVirtual / dcp;
    d.softmax_scale = softmax_scale;
    MUST(onecat_attn_mla_dcp_int8(sess, &d, stream));
    MUST(onecat_stream_sync(stream));
    const std::vector<__half> out = d_out.read();
    const std::vector<float> lse = d_lse.read();
    std::copy(out.begin(), out.end(), out_dev_all.begin() + rank * cells * kDim);
    std::copy(lse.begin(), lse.end(), lse_dev_all.begin() + rank * cells);
  }

  int bad = 0, checked = 0;
  double worst = 0.0;
  for (int sub = 0; sub < dcp; ++sub) {
    for (int t = 0; t < n; ++t) {
      for (int h = 0; h < kHeads; ++h) {
        const size_t cell = (static_cast<size_t>(sub) * n + t) * kHeads + h;
        const __half* qv = &q[cell * kDim];
        std::vector<std::vector<float>> keys;
        const int s = t2s[t];
        if (s >= 0) {
          const int pos = positions[offset + t];
          const int first_pos = prefill ? positions[qsl[s]] : 0x7FFFFFFF;
          for (int p = std::max(0, pos - kWindow + 1); p <= pos; ++p) {
            const __half* k = p >= first_pos
                                  ? &cur[static_cast<size_t>(qsl[s] + p - first_pos) * kDim]
                                  : &ring[(static_cast<size_t>(slots[s]) * kRing + p % kRing) * kDim];
            keys.emplace_back(kDim);
            for (int i = 0; i < kDim; ++i) keys.back()[i] = __half2float(k[i]);
          }
          for (int i = 0; i < kTopk; ++i) {
            const int id = topk[static_cast<size_t>(t) * kTopk + i];
            if (id < 0) continue;
            const int vb = table[s * kBlocks + id / comp_bs];
            if (vb < 0) continue;
            const size_t row = static_cast<size_t>(vb) * comp_bs + id % comp_bs;
            keys.emplace_back(kDim);
            for (int d = 0; d < kDim; ++d) {
              keys.back()[d] = codes[row * kDim + d] * scales[row * 8 + d / 64];
            }
          }
        }
        std::vector<double> score(keys.size());
        double top = -1e300;
        for (size_t k = 0; k < keys.size(); ++k) {
          double dot = 0.0;
          for (int d = 0; d < kDim; ++d) dot += double(__half2float(qv[d])) * keys[k][d];
          score[k] = dot * softmax_scale;
          top = std::max(top, score[k]);
        }
        double total = 0.0;
        std::vector<double> ref(kDim, 0.0);
        for (size_t k = 0; k < keys.size(); ++k) {
          const double w = std::exp(score[k] - top);
          total += w;
          for (int d = 0; d < kDim; ++d) ref[d] += w * keys[k][d];
        }

        // Merge the partials of all ranks for this query.
        // NaN would drop out of the maxima below: count it as a failure of its own.
        bool finite = true;
        for (int r = 0; r < dcp; ++r) {
          finite &= !std::isnan(lse_dev_all[r * cells + cell]);
          for (int d = 0; d < kDim; ++d) {
            finite &= std::isfinite(__half2float(out_dev_all[(r * cells + cell) * kDim + d]));
          }
        }
        double m = -1e300;
        for (int r = 0; r < dcp; ++r) m = std::max<double>(m, lse_dev_all[r * cells + cell]);
        double got_total = 0.0;
        std::vector<double> got(kDim, 0.0);
        for (int r = 0; r < dcp; ++r) {
          const double l = lse_dev_all[r * cells + cell];
          if (!(l > -5e29)) continue;
          const double w = std::exp(l - m);
          got_total += w;
          for (int d = 0; d < kDim; ++d) {
            got[d] += w * __half2float(out_dev_all[(r * cells + cell) * kDim + d]);
          }
        }
        ++checked;
        if (!finite) {
          ++bad;
          continue;
        }
        if (keys.empty()) {
          bad += got_total != 0.0;
          continue;
        }
        double scale = 0.0, err = 0.0;
        for (int d = 0; d < kDim; ++d) scale = std::max(scale, std::fabs(ref[d] / total));
        for (int d = 0; d < kDim; ++d) {
          err = std::max(err, got_total > 0.0 ? std::fabs(got[d] / got_total - ref[d] / total) : scale);
        }
        const double lse_err =
            got_total > 0.0 ? std::fabs((m + std::log(got_total)) - (top + std::log(total))) : 1e9;
        const double rel = err / scale;
        worst = std::max(worst, rel);
        bad += !(rel <= 3e-3 && lse_err <= 3e-3);
      }
    }
  }
  char what[160];
  std::snprintf(what, sizeof(what),
                "attn ratio %d dcp %d %s: %d of %d queries differ (worst relative %.2g)", ratio, dcp,
                prefill ? "prefill" : "decode", bad, checked, worst);
  report(bad == 0, what);
}

void run_attn(OnecatSession sess, OnecatStream stream) {
  for (int ratio : {1, 2}) {
    for (int dcp : {1, 2, 4, 8}) {
      for (bool prefill : {false, true}) run_attn_case(sess, stream, ratio, dcp, prefill);
    }
  }
}

// ---- invalid arguments --------------------------------------------------------------------

void run_args(OnecatSession sess, OnecatStream stream) {
  Dev<uint8_t> d_mem(std::vector<uint8_t>(1 << 16, 0));
  Dev<int32_t> d_int(std::vector<int32_t>(64, 0));
  OnecatPagedLatentInt8WriteDesc w{};
  w.src_fp16 = d_mem.p;
  w.kv_cache_i8 = d_mem.p;
  w.kv_scales_fp32 = reinterpret_cast<float*>(d_mem.p);
  w.block_table = w.token_to_seq = w.positions = d_int.p;
  w.num_tokens = 1;
  w.max_blocks_per_seq = 1;
  w.block_size = kPage;
  w.ratio = 1;
  w.dim = 64;
  w.dcp_size = 1;
  auto refused = [&](const char* what, OnecatStatus st) {
    MUST(onecat_stream_sync(stream));
    report(st == ONECAT_ERR_INVALID_ARG, what);
  };
  auto bad = w;
  bad.ratio = 3;
  refused("writer refuses ratio 3", onecat_attn_paged_latent_write_int8(&bad, stream));
  bad = w;
  bad.dcp_size = 3;
  refused("writer refuses dcp_size 3", onecat_attn_paged_latent_write_int8(&bad, stream));
  bad = w;
  bad.dcp_size = 2;
  bad.dcp_rank = 2;
  refused("writer refuses dcp_rank 2 of 2", onecat_attn_paged_latent_write_int8(&bad, stream));
  refused("copy refuses dcp_size 3",
          onecat_kv_block_copy_bytes(d_mem.p, d_int.p, d_int.p, 1, 16, 3, 0, -1, -1, stream));
  refused("copy refuses dcp_rank -1",
          onecat_kv_block_copy_bytes(d_mem.p, d_int.p, d_int.p, 1, 16, 2, -1, -1, -1, stream));
  OnecatMlaDcpInt8AttnDesc a{};
  a.q_fp16 = a.win_ring_fp16 = d_mem.p;
  a.token_to_seq = a.query_start_loc = a.state_slots = a.positions = d_int.p;
  a.out_local_fp16 = d_mem.p;
  a.lse_local_fp32 = reinterpret_cast<float*>(d_mem.p);
  a.num_tokens = a.local_q_heads = 1;
  a.head_dim = kDim;
  a.block_size = kPage;
  a.window_size = 1;
  a.win_ring_len = 1;
  a.dcp_size = 3;
  refused("attention refuses dcp_size 3", onecat_attn_mla_dcp_int8(sess, &a, stream));
}

}  // namespace

int main(int argc, char** argv) {
  const char* only = argc > 1 ? argv[1] : "";
  auto wanted = [&](const char* name) { return only[0] == 0 || std::strcmp(name, only) == 0; };
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  OnecatSession sess = nullptr;
  MUST(onecat_session_create(0, &sess));
  const OnecatStream stream = onecat_session_compute_stream(sess);
  if (wanted("writer")) run_writer(stream);
  if (wanted("copy")) run_copy(stream);
  if (wanted("attn")) run_attn(sess, stream);
  if (wanted("args")) run_args(sess, stream);
  std::printf("%s: %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
  return g_failures == 0 ? 0 : 1;
}
