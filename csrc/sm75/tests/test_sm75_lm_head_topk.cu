// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// LM-head Top-K over quantised weights: all of the best K columns are returned,
// also when they share one 32-column tile. Weights are integers with scale 1 and
// inputs are small integers, so every score is exact and ties go to the lower id.

#include "onecat/ops_gemm.h"

#include "contract_test.hpp"

#include <algorithm>
#include <numeric>

using namespace contract_test;

namespace {

constexpr int kVocab = 320;
constexpr int kDim = 256;

// bits 8: QPN8 (scale per 128 inputs), bits 4: QPN4 (scale per 64 inputs).
// `best` columns starting at column 64 score highest, all others far below.
bool run_case(const Session& s, int bits, int m, int top_k, int best,
              bool certify) {
  const int qmax = bits == 8 ? 127 : 7;
  const int group = bits == 8 ? 128 : 64;
  Rng rng{uint64_t(bits * 100000 + m * 1000 + top_k * 10 + best)};
  std::vector<half> w(size_t(kVocab) * kDim);
  std::vector<int> wi(w.size());
  for (int n = 0; n < kVocab; ++n)
    for (int d = 0; d < kDim; ++d) {
      const bool hot = n >= 64 && n < 64 + best;
      // Position 0 of every group pins the scale to 1.
      int v = d % group == 0 ? (hot ? qmax : -qmax)
                             : (hot ? rng.next(1, 3) : rng.next(-3, 0));
      wi[size_t(n) * kDim + d] = v;
      w[size_t(n) * kDim + d] = __float2half(float(v));
    }
  std::vector<half> x(size_t(m) * kDim);
  std::vector<int> xi(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    xi[i] = rng.next(0, 2);
    x[i] = __float2half(float(xi[i]));
  }

  DeviceArray<half> d_w(w), d_x(x);
  DeviceArray<uint8_t> codes(size_t(kVocab) * kDim * bits / 8);
  DeviceArray<half> scales(size_t(kDim / group) * kVocab);
  if (bits == 8) {
    const void* srcs[1] = {d_w.p};
    const int32_t ns[1] = {kVocab};
    REQUIRE_OK(onecat_int8_qpn8_quant_pack_fp16(srcs, ns, 1, codes.p, scales.p,
                                               kDim, s.stream));
  } else {
    REQUIRE_OK(onecat_int4_qpn4_quant_pack_fp16(d_w.p, codes.p, scales.p,
                                               kVocab, kDim, s.stream));
  }
  DeviceArray<float> vals(size_t(m) * top_k, 0xff);
  DeviceArray<int32_t> ids(size_t(m) * top_k, 0xff);
  OnecatLmHeadQpnDesc desc{};
  desc.input = d_x.p;
  desc.codes = codes.p;
  desc.scales_f16 = scales.p;
  desc.fp16_weight = certify ? d_w.p : nullptr;
  desc.out_vals = vals.p;
  desc.out_ids = ids.p;
  desc.m = m;
  desc.n = kVocab;
  desc.k = kDim;
  REQUIRE_OK(bits == 8
                 ? onecat_lm_head_int8_qpn8_topk_sm70(&desc, top_k, s.stream)
                 : onecat_lm_head_int4_qpn4_topk_sm70(&desc, top_k, s.stream));
  s.sync();

  const auto got_v = vals.host();
  const auto got_i = ids.host();
  int wrong = 0;
  for (int row = 0; row < m; ++row) {
    std::vector<long> score(kVocab, 0);
    for (int n = 0; n < kVocab; ++n)
      for (int d = 0; d < kDim; ++d)
        score[n] += long(wi[size_t(n) * kDim + d]) * xi[size_t(row) * kDim + d];
    std::vector<int> order(kVocab);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return score[a] != score[b] ? score[a] > score[b] : a < b;
    });
    for (int r = 0; r < top_k; ++r) {
      const size_t o = size_t(row) * top_k + r;
      if (got_i[o] != order[r] || got_v[o] != float(score[order[r]])) ++wrong;
    }
  }
  if (wrong)
    std::fprintf(stderr, "qpn%d m=%d top_k=%d best=%d certify=%d: %d wrong\n",
                 bits, m, top_k, best, int(certify), wrong);
  return wrong == 0;
}

}  // namespace

int main() {
  Session s;
  int fails = 0, cases = 0;
  for (int bits : {8, 4})
    for (int m : {1, 8, 11})
      for (int top_k : {1, 4, 5, 16, 32})
        for (int best : {5, 32, 40})
          for (bool certify : {false, true}) {
            ++cases;
            if (!run_case(s, bits, m, top_k, best, certify)) ++fails;
          }
  std::printf("lm-head top-k: %d of %d cases passed\n", cases - fails, cases);
  return fails ? 1 : 0;
}
