// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Multi-step Markov drafting without P2P, with the descriptor the DSpark
// drafters pass: no pair buffer, a 16 KiB workspace, block_size steps.
// Integer weights make every score exact; ties go to the lower token id.

#include "onecat/ops_spec_decode.h"

#include "contract_test.hpp"

#include <algorithm>
#include <cstring>

using namespace contract_test;

namespace {

bool run_case(const Session& s, int seqs, int steps, int local_vocab,
              int vocab_start, int full_vocab, int rank_dim) {
  Rng rng{uint64_t(seqs * 7919 + local_vocab + rank_dim)};
  std::vector<half> embed(size_t(full_vocab) * rank_dim);
  std::vector<int> ei(embed.size());
  for (size_t i = 0; i < embed.size(); ++i)
    embed[i] = __float2half(float(ei[i] = rng.next(-2, 2)));
  std::vector<uint16_t> head(size_t(local_vocab) * rank_dim);
  std::vector<int> hi(head.size());
  for (size_t i = 0; i < head.size(); ++i) {
    const float f = float(hi[i] = rng.next(-2, 2));
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    head[i] = uint16_t(bits >> 16);  // small integers: exact BF16
  }
  std::vector<half> logits(size_t(seqs) * steps * local_vocab);
  std::vector<int> li(logits.size());
  for (size_t i = 0; i < logits.size(); ++i)
    logits[i] = __float2half(float(li[i] = rng.next(-20, 20)));
  std::vector<int32_t> anchors(seqs);
  for (int r = 0; r < seqs; ++r) anchors[r] = rng.next(0, full_vocab - 1);
  if (seqs > 2) {
    anchors[1] = -1;
    anchors[2] = full_vocab + 5;
  }

  DeviceArray<half> d_logits(logits), d_embed(embed);
  DeviceArray<uint16_t> d_head(head);
  DeviceArray<int32_t> d_anchor(anchors), draft(size_t(seqs) * steps, 0xff);
  DeviceArray<uint8_t> ws(16 * 1024, 0xa5);
  OnecatSpecMarkovDesc desc{};
  desc.base_logits_fp16 = d_logits.p;
  desc.markov_embed_fp16 = d_embed.p;
  desc.markov_head_bf16 = d_head.p;
  desc.prev_or_anchor_tokens = d_anchor.p;
  desc.draft_out = draft.p;
  desc.workspace = ws.p;
  desc.workspace_bytes = ws.n;
  desc.num_seqs = seqs;
  desc.block_size = steps;
  desc.local_vocab = local_vocab;
  desc.full_vocab = full_vocab;
  desc.vocab_start = vocab_start;
  desc.rank_dim = rank_dim == 256 ? 0 : rank_dim;  // 0 selects 256
  const OnecatStatus st = onecat_spec_markov_multi_step_bf16(&desc, s.stream);
  if (st != ONECAT_OK) {
    std::fprintf(stderr, "seqs=%d vocab=%d rank=%d: status %d (%s)\n", seqs,
                 local_vocab, rank_dim, int(st), onecat_last_error());
    return false;
  }
  s.sync();

  const auto got = draft.host();
  int wrong = 0;
  for (int r = 0; r < seqs; ++r) {
    int tok = anchors[r];
    for (int step = 0; step < steps; ++step) {
      if (tok < 0 || tok >= full_vocab) tok = 0;
      long best = 0;
      int best_id = -1;
      for (int v = 0; v < local_vocab; ++v) {
        long score = li[(size_t(r) * steps + step) * local_vocab + v];
        for (int d = 0; d < rank_dim; ++d)
          score += long(ei[size_t(tok) * rank_dim + d]) *
                   hi[size_t(v) * rank_dim + d];
        if (best_id < 0 || score > best) {
          best = score;
          best_id = vocab_start + v;
        }
      }
      if (got[size_t(r) * steps + step] != best_id) ++wrong;
      tok = best_id;
    }
  }
  if (d_anchor.host() != anchors) ++wrong;
  if (wrong)
    std::fprintf(stderr, "seqs=%d vocab=%d rank=%d: %d wrong\n", seqs,
                 local_vocab, rank_dim, wrong);
  return wrong == 0;
}

// Arguments the kernel cannot serve are refused.
int refused(const Session& s) {
  DeviceArray<uint8_t> buf(16 * 1024);
  OnecatSpecMarkovDesc desc{};
  desc.base_logits_fp16 = buf.p;
  desc.markov_embed_fp16 = buf.p;
  desc.markov_head_bf16 = buf.p;
  desc.prev_or_anchor_tokens = reinterpret_cast<int32_t*>(buf.p);
  desc.draft_out = reinterpret_cast<int32_t*>(buf.p);
  desc.workspace = buf.p;
  desc.workspace_bytes = buf.n;
  desc.num_seqs = 1;
  desc.block_size = 1;
  desc.local_vocab = 8;
  desc.full_vocab = 8;
  int ok = 0;
  OnecatSpecMarkovDesc bad = desc;
  bad.workspace_bytes = 1024;
  ok += onecat_spec_markov_multi_step_bf16(&bad, s.stream) ==
        ONECAT_ERR_INVALID_ARG;
  bad = desc;
  bad.num_seqs = 17;
  ok += onecat_spec_markov_multi_step_bf16(&bad, s.stream) ==
        ONECAT_ERR_INVALID_ARG;
  bad = desc;
  bad.draft_out = nullptr;
  ok += onecat_spec_markov_multi_step_bf16(&bad, s.stream) ==
        ONECAT_ERR_INVALID_ARG;
  return ok;
}

}  // namespace

int main() {
  Session s;
  int fails = 0, cases = 0;
  const auto tally = [&](bool ok) {
    ++cases;
    if (!ok) ++fails;
  };
  for (int seqs : {1, 2, 5, 16}) {
    tally(run_case(s, seqs, 5, 5003, 0, 5003, 256));
    tally(run_case(s, seqs, 5, 2048, 4096, 8192, 256));
    tally(run_case(s, seqs, 3, 37, 0, 37, 64));
    tally(run_case(s, seqs, 4, 1200, 1000, 1500, 100));
  }
  const int bad = refused(s);
  std::printf("markov multi-step: %d of %d cases passed, %d of 3 refused\n",
              cases - fails, cases, bad);
  return (fails || bad != 3) ? 1 : 0;
}
