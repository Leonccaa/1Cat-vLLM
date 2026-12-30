// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// DCP paged LSE: rank r owns the virtual blocks with (block & (dcp - 1)) == r
// and stores each as a full block at local index block >> log2(dcp). Every rank
// attends every sub-rank's queries over its own blocks, and over the dummy block
// every rank holds at phys_dummy_block. Host reference in FP64.

#include "onecat/ops_attention.h"

#include "contract_test.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

using namespace contract_test;

namespace {

constexpr int kBlock = 16;
constexpr int kMaxBlocks = 8;
constexpr int kVirtBlocks = 24;
constexpr int kDummyBlock = kVirtBlocks;  // virtual block id of the dummy block
constexpr int kQHeads = 4;
constexpr int kKvHeads = 2;
constexpr int kDim = 64;
constexpr int kSeqs = 2;
constexpr int kTopk = 3;

// With `dummy` the first page of every sequence is the dummy block.
bool run_case(const Session& s, int dcp, bool sparse, OnecatKvCodec codec,
              int len0, int len1, bool dummy) {
  Rng rng{uint64_t(dcp * 100 + len0 * 7 + len1 + (sparse ? 1 : 0) +
                   int(codec) * 1000 + (dummy ? 10000 : 0))};
  const int lens[kSeqs] = {len0, len1};
  const int qlens[kSeqs] = {std::min(3, len0), std::min(2, len1)};
  const std::vector<int32_t> seq_lens(lens, lens + kSeqs);
  const std::vector<int32_t> q_start = {0, qlens[0], qlens[0] + qlens[1]};
  const int tokens = q_start[kSeqs];

  // Virtual blocks in a shuffled order, so ownership is not the page parity.
  std::vector<int32_t> virt(kVirtBlocks);
  for (int i = 0; i < kVirtBlocks; ++i) virt[i] = i;
  for (int i = kVirtBlocks - 1; i > 0; --i) std::swap(virt[i], virt[rng.next(0, i)]);
  std::vector<int32_t> table(kSeqs * kMaxBlocks, -1);
  for (int q = 0, next = 0; q < kSeqs; ++q)
    for (int p = 0; p * kBlock < lens[q]; ++p)
      table[q * kMaxBlocks + p] = dummy && p == 0 ? kDummyBlock : virt[next++];

  // Virtual cache as integers (INT8 range), scaled by 1/32.
  const size_t slots = size_t(kVirtBlocks + 1) * kBlock * kKvHeads;
  std::vector<int> kv_k(slots * kDim), kv_v(slots * kDim);
  for (auto& x : kv_k) x = rng.next(-32, 32);
  for (auto& x : kv_v) x = rng.next(-32, 32);

  std::vector<half> q(size_t(dcp) * tokens * kQHeads * kDim);
  for (auto& x : q) x = __float2half(rng.next(-16, 16) / 32.0f);
  std::vector<int32_t> topk(size_t(tokens) * kTopk, -1);
  std::vector<int32_t> positions(tokens);
  for (int sq = 0; sq < kSeqs; ++sq)
    for (int t = q_start[sq]; t < q_start[sq + 1]; ++t) {
      positions[t] = lens[sq] - qlens[sq] + (t - q_start[sq]);
      const int pages = (lens[sq] + kBlock - 1) / kBlock;
      for (int i = 0; i < std::min(kTopk, pages); ++i)
        topk[size_t(t) * kTopk + i] = (rng.next(0, pages - 1) + i) % pages;
    }
  const float softmax_scale = 0.25f;
  bool ok = true;

  for (int rank = 0; rank < dcp; ++rank) {
    const int shift = dcp == 2 ? 1 : 2;
    // The dummy block leaves one unused block behind the sharded ones, so that
    // its local index is not virtual block >> log2(dcp).
    const int phys_dummy = kVirtBlocks / dcp + 1;
    const size_t phys = size_t(phys_dummy + 1) * kBlock * kKvHeads;
    const int elem = codec == ONECAT_KV_FP16 ? 2 : 1;
    std::vector<uint8_t> kc(phys * kDim * elem), vc(phys * kDim * elem);
    std::vector<float> scales(phys, 1.0f / 32.0f);
    for (int vb = 0; vb <= kDummyBlock; ++vb) {
      if (vb != kDummyBlock && (vb & (dcp - 1)) != rank) continue;
      for (int e = 0; e < kBlock * kKvHeads * kDim; ++e) {
        const size_t src = size_t(vb) * kBlock * kKvHeads * kDim + e;
        const int local = vb == kDummyBlock ? phys_dummy : vb >> shift;
        const size_t dst = size_t(local) * kBlock * kKvHeads * kDim + e;
        if (codec == ONECAT_KV_FP16) {
          reinterpret_cast<half*>(kc.data())[dst] = __float2half(kv_k[src] / 32.0f);
          reinterpret_cast<half*>(vc.data())[dst] = __float2half(kv_v[src] / 32.0f);
        } else {
          kc[dst] = uint8_t(int8_t(kv_k[src]));
          vc[dst] = uint8_t(int8_t(kv_v[src]));
        }
      }
    }
    DeviceArray<half> d_q(q), out(q.size(), 0xff);
    DeviceArray<float> lse(size_t(dcp) * tokens * kQHeads, 0xff);
    DeviceArray<uint8_t> d_k(kc), d_v(vc);
    DeviceArray<float> d_sc(scales);
    DeviceArray<int32_t> d_bt(table), d_len(seq_lens), d_qs(q_start),
        d_topk(topk), d_pos(positions);
    OnecatDcpPagedLseDesc desc{};
    desc.q = d_q.p;
    desc.k_cache = d_k.p;
    desc.v_cache = d_v.p;
    desc.k_scales = codec == ONECAT_KV_FP16 ? nullptr : d_sc.p;
    desc.v_scales = codec == ONECAT_KV_FP16 ? nullptr : d_sc.p;
    desc.block_table = d_bt.p;
    desc.topk_pages = sparse ? d_topk.p : nullptr;
    desc.seq_lens = d_len.p;
    desc.query_start_loc = d_qs.p;
    desc.query_positions = sparse ? d_pos.p : nullptr;
    desc.out_local = out.p;
    desc.lse_local = lse.p;
    desc.num_seqs = kSeqs;
    desc.num_tokens = tokens;
    desc.max_blocks_per_seq = kMaxBlocks;
    desc.topk_num_pages = sparse ? kTopk : 0;
    desc.dcp_size = dcp;
    desc.dcp_rank = rank;
    if (dummy) {
      desc.virtual_dummy_block = kDummyBlock;
      desc.phys_dummy_block = phys_dummy;
    }
    desc.local_q_heads = kQHeads;
    desc.num_kv_heads = kKvHeads;
    desc.head_dim = kDim;
    desc.block_size = kBlock;
    desc.softmax_scale = softmax_scale;
    desc.kv_codec = codec;
    desc.is_causal = true;
    REQUIRE_OK(onecat_attn_dcp_paged_lse(s.sess, &desc, s.stream));
    s.sync();
    const auto got = out.host();
    const auto got_lse = lse.host();

    float worst = 0.0f, worst_lse = 0.0f;
    for (int sub = 0; sub < dcp; ++sub)
      for (int sq = 0; sq < kSeqs; ++sq)
        for (int t = q_start[sq]; t < q_start[sq + 1]; ++t)
          for (int h = 0; h < kQHeads; ++h) {
            const size_t row = (size_t(sub) * tokens + t) * kQHeads + h;
            const int end = positions[t] + 1;
            std::vector<int> pages;
            if (sparse) {
              for (int i = 0; i < kTopk; ++i)
                if (topk[size_t(t) * kTopk + i] >= 0)
                  pages.push_back(topk[size_t(t) * kTopk + i]);
            } else {
              for (int p = 0; p * kBlock < end; ++p) pages.push_back(p);
            }
            std::vector<double> sc;
            std::vector<size_t> where;
            for (int p : pages) {
              const int vb = table[sq * kMaxBlocks + p];
              if (vb != kDummyBlock && (vb & (dcp - 1)) != rank) continue;
              for (int off = 0; off < kBlock && p * kBlock + off < end; ++off) {
                const size_t at =
                    ((size_t(vb) * kBlock + off) * kKvHeads + h / 2) * kDim;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d)
                  dot += double(__half2float(q[row * kDim + d])) * kv_k[at + d] / 32.0;
                sc.push_back(dot * softmax_scale);
                where.push_back(at);
              }
            }
            double mx = -1e30, z = 0.0;
            for (double x : sc) mx = std::max(mx, x);
            for (double x : sc) z += std::exp(x - mx);
            for (int d = 0; d < kDim; ++d) {
              double acc = 0.0;
              for (size_t i = 0; i < sc.size(); ++i)
                acc += std::exp(sc[i] - mx) / z * kv_v[where[i] + d] / 32.0;
              const float diff = std::fabs(__half2float(got[row * kDim + d]) - float(acc));
              if (!(diff <= worst)) worst = diff;
            }
            const float want = sc.empty() ? -1e30f : float(mx + std::log(z));
            const float diff = std::fabs(got_lse[row] - want);
            if (!(diff <= worst_lse)) worst_lse = diff;
          }
    if (!(worst <= 4e-3f && worst_lse <= 2e-3f)) {
      std::fprintf(stderr,
                   "dcp=%d rank=%d sparse=%d codec=%d len=%d,%d dummy=%d: out %g lse %g\n",
                   dcp, rank, int(sparse), int(codec), len0, len1, int(dummy),
                   worst, worst_lse);
      ok = false;
    }
  }
  return ok;
}

}  // namespace

int main() {
  Session s;
  int fails = 0, cases = 0;
  for (int dcp : {2, 4})
    for (bool sparse : {false, true})
      for (OnecatKvCodec codec : {ONECAT_KV_FP16, ONECAT_KV_INT8_PER_TOKEN_HEAD})
        for (const auto& len : {std::pair<int, int>{128, 77}, std::pair<int, int>{16, 1},
                                std::pair<int, int>{49, 112}})
          for (bool dummy : {false, true}) {
            ++cases;
            if (!run_case(s, dcp, sparse, codec, len.first, len.second, dummy))
              ++fails;
          }
  std::printf("dcp paged lse: %d of %d cases passed\n", cases - fails, cases);
  return fails ? 1 : 0;
}
