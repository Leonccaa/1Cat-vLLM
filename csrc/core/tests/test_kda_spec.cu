// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — KDA speculative verify with replay: `onecat_sconv_forward` and
// `onecat_kda_recurrent_forward` with `replay_inputs` (GLM-5.3-Flash shapes, no checkpoint).
//
// A verify step must leave the convolution history and the delta-rule state of a slot as if the
// slot had only seen the accepted tokens. The oracle is the plain kernels of the same library, one
// accepted token per step (the plain kernels are judged against FP64 models in
// test_kda_recurrent and test_qwen4_v41_inkling). Per scenario (two sequences on slots 0 and 2,
// slot 1 untouched, random weights, inputs and states):
//   * every verify step: the outputs of the kept tokens are the oracle's bits, and the state of
//     both slots is still the committed one (a verify writes nothing but its recordings);
//   * the step after a verify replays the accepted tokens: the state then is the oracle's bits;
//   * a flush (a step without tokens) applies the pending replay, and a verify after a flush starts
//     from the flushed state (the two recording sides alternate across the flush);
//   * mutation: the same scenario with one token too few replayed must differ from the oracle, so
//     a kernel that replays too little cannot pass.
// Plus the descriptor contract (missing rows, kernel_size != 4, misaligned weights, zero capacity)
// and the recording sizes the Rust planner reserves.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

namespace {

// GLM-5.3-Flash: 64 heads on a stage of one rank, 32 per rank on a stage of two. main() runs every check for both.
constexpr int kHeadCounts[] = {64, 32};
int kHeads = 0, kInner = 0, kChannels = 0, kBetaStride = 0;
constexpr int kDim = 128;
constexpr int kCapacity = 7;
constexpr int kSlots = 3;
constexpr int kSeqs = 2;
constexpr int kSeqSlots[kSeqs] = {0, 2};  // slot 1 never runs
constexpr int kRounds = 3;
constexpr int kFlushAfterRound = 1;  // the flush between two verify steps
constexpr float kLowerBound = -5.0f;

int g_failures = 0;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define CUDA_OK(expr)                                                      \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                         \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    CUDA_OK(cudaMalloc(&p, (count ? count : 1) * sizeof(T)));
    CUDA_OK(cudaMemset(p, 0, (count ? count : 1) * sizeof(T)));
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
    if (n) CUDA_OK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { cudaFree(p); }
  std::vector<T> get() const {
    std::vector<T> h(n);
    if (n) CUDA_OK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

std::vector<__half> random_halves(std::mt19937& rng, size_t count, float amplitude) {
  std::uniform_real_distribution<float> u(-amplitude, amplitude);
  std::vector<__half> v(count);
  for (auto& x : v) x = __float2half(u(rng));
  return v;
}

// The inputs of one token: the projection before the convolution, the raw gate and the beta row.
struct Token {
  std::vector<__half> qkv, g_raw, beta;
};

Token random_token(std::mt19937& rng) {
  return {random_halves(rng, kChannels, 3.0f), random_halves(rng, kInner, 4.0f),
          random_halves(rng, kBetaStride, 3.0f)};
}

struct Weights {
  Dev<__half> conv;
  Dev<float> a_log;
  Dev<float> dt_bias;
  explicit Weights(std::mt19937& rng)
      : conv(random_halves(rng, static_cast<size_t>(kChannels) * 4, 1.0f)),
        a_log([&] {
          std::uniform_real_distribution<float> u(-0.5f, 1.5f);
          std::vector<float> v(kHeads);
          for (auto& x : v) x = u(rng);
          return v;
        }()),
        dt_bias([&] {
          std::uniform_real_distribution<float> u(0.0f, 1.0f);
          std::vector<float> v(kInner);
          for (auto& x : v) x = u(rng);
          return v;
        }()) {}
};

struct Initial {
  std::vector<__half> conv;  // [kSlots, kChannels, 3]
  std::vector<float> ssm;    // [kSlots, kHeads, kDim, kDim]
};

Initial random_initial(std::mt19937& rng) {
  Initial init;
  init.conv = random_halves(rng, static_cast<size_t>(kSlots) * kChannels * 3, 3.0f);
  std::uniform_real_distribution<float> u(-0.2f, 0.2f);
  init.ssm.resize(static_cast<size_t>(kSlots) * kHeads * kDim * kDim);
  for (auto& x : init.ssm) x = u(rng);
  return init;
}

// Replay rows of one step, per sequence of the step.
struct Rows {
  std::vector<int32_t> lens, sides;
};

struct Seq {
  int slot;
  std::vector<Token> tokens;
};

struct StepOut {
  std::vector<std::vector<__half>> conv;  // per token, kChannels
  std::vector<std::vector<float>> out;    // per token, kInner
};

// Convolution history and delta-rule state of all slots, with the recordings of a verify run.
struct Run {
  Dev<__half> conv_state;
  Dev<float> ssm_state;
  std::unique_ptr<Dev<uint8_t>> conv_record, kda_record;

  Run(const Initial& init, bool verify) : conv_state(init.conv), ssm_state(init.ssm) {
    if (verify) {
      conv_record = std::make_unique<Dev<uint8_t>>(
          kSlots * onecat_sconv_replay_slot_bytes(kChannels, kCapacity));
      kda_record = std::make_unique<Dev<uint8_t>>(
          kSlots * onecat_kda_replay_slot_bytes(kHeads, kCapacity));
    }
  }

  // One step of `seqs` through the convolution and the delta rule. `rows` makes it a verify step
  // (a flush if no sequence has tokens).
  StepOut step(OnecatSession sess, const Weights& w, const std::vector<Seq>& seqs,
               const Rows* rows) const {
    OnecatStream stream = onecat_session_compute_stream(sess);
    std::vector<__half> qkv, g_raw, beta;
    std::vector<int32_t> slots, offsets{0};
    for (const Seq& s : seqs) {
      slots.push_back(s.slot);
      for (const Token& t : s.tokens) {
        qkv.insert(qkv.end(), t.qkv.begin(), t.qkv.end());
        g_raw.insert(g_raw.end(), t.g_raw.begin(), t.g_raw.end());
        beta.insert(beta.end(), t.beta.begin(), t.beta.end());
      }
      offsets.push_back(offsets.back() + static_cast<int32_t>(s.tokens.size()));
    }
    const int num_tokens = offsets.back();
    const Dev<__half> d_qkv(qkv), d_g(g_raw), d_beta(beta);
    const Dev<int32_t> d_slots(slots), d_offsets(offsets);
    const Dev<__half> d_conv_out(static_cast<size_t>(num_tokens) * kChannels);
    const Dev<float> d_out(static_cast<size_t>(num_tokens) * kInner);
    std::unique_ptr<Dev<int32_t>> d_lens, d_sides;
    if (rows != nullptr) {
      d_lens = std::make_unique<Dev<int32_t>>(rows->lens);
      d_sides = std::make_unique<Dev<int32_t>>(rows->sides);
    }
    const bool has_tokens = num_tokens > 0;

    OnecatSconvStepDesc sd{};
    sd.input = has_tokens ? d_qkv.p : nullptr;
    sd.weight = w.conv.p;
    sd.conv_state = conv_state.p;
    sd.state_slots = d_slots.p;
    sd.query_start_loc = d_offsets.p;
    sd.output = has_tokens ? d_conv_out.p : nullptr;
    sd.replay_inputs = rows != nullptr ? conv_record->p : nullptr;
    sd.replay_lens = rows != nullptr ? d_lens->p : nullptr;
    sd.num_seqs = static_cast<int32_t>(seqs.size());
    sd.num_tokens = num_tokens;
    sd.channels = kChannels;
    sd.kernel_size = 4;
    sd.replay_capacity = rows != nullptr ? kCapacity : 0;
    sd.apply_silu = true;
    CHECK(onecat_sconv_forward(sess, &sd, stream) == ONECAT_OK, "sconv: %s", onecat_last_error());

    OnecatKdaRecurrentDesc kd{};
    kd.qkv = has_tokens ? d_conv_out.p : nullptr;
    kd.g_raw = has_tokens ? d_g.p : nullptr;
    kd.beta_raw = has_tokens ? d_beta.p : nullptr;
    kd.a_log = w.a_log.p;
    kd.dt_bias = w.dt_bias.p;
    kd.ssm_state = ssm_state.p;
    kd.state_slots = d_slots.p;
    kd.query_start_loc = d_offsets.p;
    kd.output = has_tokens ? d_out.p : nullptr;
    kd.replay_inputs = rows != nullptr ? kda_record->p : nullptr;
    kd.replay_lens = rows != nullptr ? d_lens->p : nullptr;
    kd.replay_sides = rows != nullptr ? d_sides->p : nullptr;
    kd.num_seqs = static_cast<int32_t>(seqs.size());
    kd.num_tokens = num_tokens;
    kd.num_heads = kHeads;
    kd.head_dim = kDim;
    kd.qkv_row_stride = kChannels;
    kd.beta_row_stride = kBetaStride;
    kd.replay_capacity = rows != nullptr ? kCapacity : 0;
    kd.lower_bound = kLowerBound;
    kd.scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    CHECK(onecat_kda_recurrent_forward(&kd, stream) == ONECAT_OK, "kda: %s", onecat_last_error());
    CHECK(onecat_stream_sync(stream) == ONECAT_OK, "stream sync: %s", onecat_last_error());

    StepOut result;
    const std::vector<__half> conv = d_conv_out.get();
    const std::vector<float> out = d_out.get();
    for (int t = 0; t < num_tokens; ++t) {
      result.conv.emplace_back(conv.begin() + static_cast<size_t>(t) * kChannels,
                               conv.begin() + static_cast<size_t>(t + 1) * kChannels);
      result.out.emplace_back(out.begin() + static_cast<size_t>(t) * kInner,
                              out.begin() + static_cast<size_t>(t + 1) * kInner);
    }
    return result;
  }
};

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

bool same_state(const Run& a, const Run& b) {
  return same_bits(a.conv_state.get(), b.conv_state.get()) &&
         same_bits(a.ssm_state.get(), b.ssm_state.get());
}

// What the host keeps per state slot between steps, reduced to the part the kernels see.
struct SlotTracker {
  int32_t pending = 0;  // accepted tokens the next step replays
  int32_t side = 0;     // the side holding them
};

struct Cell {
  int verify[kSeqs];  // tokens each sequence verifies per round
  int accept[kSeqs];  // accept index: accept + 1 tokens stay, -1: none of them
};

enum class Mutation {
  kNone,
  kOneTokenShort,      // one accepted token fewer is replayed
  kOneDespiteNothing,  // a slot whose verify kept no token is told to replay one
};

// Runs one scenario and returns the number of checks that differ from the oracle. With `report`
// each difference is a test failure; the mutated scenario counts them instead.
int run_scenario(OnecatSession sess, const Weights& w, std::mt19937& rng, const Cell& cell,
                 Mutation mutation, bool report) {
  int mismatches = 0;
  auto expect = [&](bool equal, const char* what, int round) {
    if (equal) return;
    ++mismatches;
    if (report) {
      CHECK(false, "verify {%d,%d} accept {%d,%d}, round %d: %s", cell.verify[0], cell.verify[1],
            cell.accept[0], cell.accept[1], round, what);
    }
  };
  const Initial init = random_initial(rng);
  const Run spec(init, true);
  const Run oracle(init, false);
  SlotTracker tracker[kSlots];
  bool kept_nothing[kSlots] = {};  // the last verify of the slot kept no token
  // The replay length of `slot` the step is given; `pending` is what the host promised.
  auto replay_len = [&](int slot) {
    int32_t len = tracker[slot].pending;
    if (mutation == Mutation::kOneTokenShort && len > 0) --len;
    if (mutation == Mutation::kOneDespiteNothing && kept_nothing[slot]) len = 1;
    return len;
  };

  for (int round = 0; round < kRounds; ++round) {
    std::vector<Seq> seqs;
    Rows rows;
    for (int s = 0; s < kSeqs; ++s) {
      Seq seq{kSeqSlots[s], {}};
      for (int i = 0; i < cell.verify[s]; ++i) seq.tokens.push_back(random_token(rng));
      SlotTracker& slot = tracker[seq.slot];
      rows.lens.push_back(replay_len(seq.slot));
      rows.sides.push_back(slot.side);
      slot.pending = 0;
      slot.side ^= 1;
      kept_nothing[seq.slot] = false;
      seqs.push_back(std::move(seq));
    }
    const StepOut got = spec.step(sess, w, seqs, &rows);
    // A verify writes no state: the slots stand where the replay of the last commit left them.
    expect(same_state(spec, oracle), "state after the verify step", round);

    int first = 0;
    for (int s = 0; s < kSeqs; ++s) {
      for (int i = 0; i <= cell.accept[s]; ++i) {
        const StepOut want = oracle.step(sess, w, {{seqs[s].slot, {seqs[s].tokens[i]}}}, nullptr);
        expect(same_bits(got.conv[first + i], want.conv[0]), "convolution output", round);
        expect(same_bits(got.out[first + i], want.out[0]), "delta-rule output", round);
      }
      first += cell.verify[s];
      tracker[seqs[s].slot].pending = cell.accept[s] + 1;
      kept_nothing[seqs[s].slot] = cell.accept[s] < 0;
    }

    if (round == kFlushAfterRound) {
      // A step without a verify applies the pending replay first.
      std::vector<Seq> none;
      Rows flush;
      for (int s = 0; s < kSeqs; ++s) {
        none.push_back({kSeqSlots[s], {}});
        SlotTracker& slot = tracker[kSeqSlots[s]];
        flush.lens.push_back(replay_len(kSeqSlots[s]));
        flush.sides.push_back(slot.side);
        slot.pending = 0;
      }
      spec.step(sess, w, none, &flush);
      expect(same_state(spec, oracle), "state after the flush between two verify steps", round);
    }
  }

  std::vector<Seq> none;
  Rows flush;
  for (int s = 0; s < kSeqs; ++s) {
    none.push_back({kSeqSlots[s], {}});
    flush.lens.push_back(replay_len(kSeqSlots[s]));
    flush.sides.push_back(tracker[kSeqSlots[s]].side);
  }
  spec.step(sess, w, none, &flush);
  expect(same_state(spec, oracle), "state after the final flush", kRounds);
  // Slot 1 never ran: its convolution history and matrices are still the initial bits.
  const std::vector<__half> conv = spec.conv_state.get();
  const std::vector<float> ssm = spec.ssm_state.get();
  const size_t conv_slot = static_cast<size_t>(kChannels) * 3;
  const size_t ssm_slot = static_cast<size_t>(kHeads) * kDim * kDim;
  expect(std::memcmp(conv.data() + conv_slot, init.conv.data() + conv_slot,
                     conv_slot * sizeof(__half)) == 0 &&
             std::memcmp(ssm.data() + ssm_slot, init.ssm.data() + ssm_slot,
                         ssm_slot * sizeof(float)) == 0,
         "slot 1 changed", kRounds);
  return mismatches;
}

void test_verify_replay_matches_accepted_tokens(OnecatSession sess) {
  std::mt19937 rng(0x5eed0007);
  const Weights w(rng);
  const Cell cells[] = {
      {{7, 4}, {2, 3}},  // a verify at the capacity, partial acceptance
      {{7, 7}, {6, 0}},  // everything kept; only the anchor kept
      {{5, 1}, {4, 0}},  // a single-token verify
      {{3, 6}, {0, 5}},  // only the anchor; all but one
      {{1, 2}, {0, 1}},  // the shortest verify steps
  };
  for (const Cell& cell : cells) {
    CHECK(run_scenario(sess, w, rng, cell, Mutation::kNone, true) == 0,
          "scenario differs from the oracle");
  }
  std::printf("[ok] verify replay matches a run of the accepted tokens (%zu cells x %d rounds)\n",
              sizeof(cells) / sizeof(cells[0]), kRounds);
}

// The mutation the scenario must catch: one accepted token fewer replayed than the host promised.
void test_mutation_is_caught(OnecatSession sess) {
  std::mt19937 rng(0x0bad5eed);
  const Weights w(rng);
  const Cell cells[] = {{{7, 4}, {2, 3}}, {{5, 7}, {0, 6}}, {{3, 3}, {2, 2}}};
  for (const Cell& cell : cells) {
    CHECK(run_scenario(sess, w, rng, cell, Mutation::kOneTokenShort, false) > 0,
          "replaying one token too few was not detected (verify {%d,%d}, accept {%d,%d})",
          cell.verify[0], cell.verify[1], cell.accept[0], cell.accept[1]);
  }
  std::printf("[ok] one token too few replayed is detected\n");
}

// A verify of which no token is accepted: the next step is given a replay length of 0 and must leave
// the convolution history and the delta-rule state where they were, also for a sequence next to one
// that does keep tokens. Replaying a token all the same must be seen.
void test_verify_with_nothing_accepted(OnecatSession sess) {
  std::mt19937 rng(0x5eed0000);
  const Weights w(rng);
  const Cell cells[] = {
      {{7, 4}, {-1, -1}},  // neither sequence keeps a token
      {{5, 6}, {-1, 3}},   // the first keeps none, the second some
      {{3, 2}, {2, -1}},   // the other way round
      {{1, 7}, {-1, 6}},   // a single rejected token next to a full verify
  };
  for (const Cell& cell : cells) {
    CHECK(run_scenario(sess, w, rng, cell, Mutation::kNone, true) == 0,
          "scenario with nothing accepted differs from the oracle");
    CHECK(run_scenario(sess, w, rng, cell, Mutation::kOneDespiteNothing, false) > 0,
          "one token replayed despite nothing accepted was not detected (verify {%d,%d}, accept {%d,%d})",
          cell.verify[0], cell.verify[1], cell.accept[0], cell.accept[1]);
  }
  std::printf("[ok] a verify with nothing accepted leaves the state (%zu cells x %d rounds)\n",
              sizeof(cells) / sizeof(cells[0]), kRounds);
}

void test_descriptor_contract(OnecatSession sess) {
  OnecatStream stream = onecat_session_compute_stream(sess);
  std::mt19937 rng(0xc0de);
  const Weights w(rng);
  const Initial init = random_initial(rng);
  const Run run(init, true);
  const Dev<int32_t> slots(std::vector<int32_t>{0}), offsets(std::vector<int32_t>{0, 0});
  const Dev<int32_t> rows(std::vector<int32_t>{0});

  OnecatSconvStepDesc sd{};
  sd.weight = w.conv.p;
  sd.conv_state = run.conv_state.p;
  sd.state_slots = slots.p;
  sd.query_start_loc = offsets.p;
  sd.replay_inputs = run.conv_record->p;
  sd.replay_lens = rows.p;
  sd.num_seqs = 1;
  sd.channels = kChannels;
  sd.kernel_size = 4;
  sd.replay_capacity = kCapacity;
  sd.apply_silu = true;
  CHECK(onecat_sconv_forward(sess, &sd, stream) == ONECAT_OK, "sconv flush of nothing: %s",
        onecat_last_error());
  OnecatSconvStepDesc bad = sd;
  bad.replay_lens = nullptr;
  CHECK(onecat_sconv_forward(sess, &bad, stream) == ONECAT_ERR_INVALID_ARG, "sconv without lens");
  bad = sd;
  bad.replay_capacity = 0;
  CHECK(onecat_sconv_forward(sess, &bad, stream) == ONECAT_ERR_INVALID_ARG, "sconv capacity 0");
  bad = sd;
  bad.replay_inputs = run.conv_record->p + 1;  // odd address
  CHECK(onecat_sconv_forward(sess, &bad, stream) == ONECAT_ERR_INVALID_ARG,
        "sconv misaligned replay inputs");
  bad = sd;
  bad.replay_lens = reinterpret_cast<const int32_t*>(reinterpret_cast<const char*>(rows.p) + sizeof(__half));
  CHECK(onecat_sconv_forward(sess, &bad, stream) == ONECAT_ERR_INVALID_ARG, "sconv misaligned lens");
  bad = sd;
  bad.kernel_size = 3;
  CHECK(onecat_sconv_forward(sess, &bad, stream) == ONECAT_ERR_INVALID_ARG, "sconv kernel 3");
  bad = sd;
  bad.weight = reinterpret_cast<const char*>(w.conv.p) + sizeof(__half);  // 2-byte aligned only
  CHECK(onecat_sconv_forward(sess, &bad, stream) == ONECAT_ERR_INVALID_ARG,
        "sconv misaligned weights");

  OnecatKdaRecurrentDesc kd{};
  kd.a_log = w.a_log.p;
  kd.dt_bias = w.dt_bias.p;
  kd.ssm_state = run.ssm_state.p;
  kd.state_slots = slots.p;
  kd.query_start_loc = offsets.p;
  kd.replay_inputs = run.kda_record->p;
  kd.replay_lens = rows.p;
  kd.replay_sides = rows.p;
  kd.num_seqs = 1;
  kd.num_heads = kHeads;
  kd.head_dim = kDim;
  kd.qkv_row_stride = kChannels;
  kd.beta_row_stride = kBetaStride;
  kd.replay_capacity = kCapacity;
  kd.lower_bound = kLowerBound;
  kd.scale = 1.0f;
  CHECK(onecat_kda_recurrent_forward(&kd, stream) == ONECAT_OK, "kda flush of nothing: %s",
        onecat_last_error());
  OnecatKdaRecurrentDesc kbad = kd;
  kbad.replay_lens = nullptr;
  CHECK(onecat_kda_recurrent_forward(&kbad, stream) == ONECAT_ERR_INVALID_ARG, "kda without lens");
  kbad = kd;
  kbad.replay_sides = nullptr;
  CHECK(onecat_kda_recurrent_forward(&kbad, stream) == ONECAT_ERR_INVALID_ARG,
        "kda without sides");
  kbad = kd;
  kbad.replay_capacity = 0;
  CHECK(onecat_kda_recurrent_forward(&kbad, stream) == ONECAT_ERR_INVALID_ARG, "kda capacity 0");
  kbad = kd;
  kbad.replay_inputs = run.kda_record->p + sizeof(__half);  // 2-byte aligned only
  CHECK(onecat_kda_recurrent_forward(&kbad, stream) == ONECAT_ERR_INVALID_ARG,
        "kda misaligned replay inputs");
  const auto* odd_rows =
      reinterpret_cast<const int32_t*>(reinterpret_cast<const char*>(rows.p) + sizeof(__half));
  kbad = kd;
  kbad.replay_lens = odd_rows;
  CHECK(onecat_kda_recurrent_forward(&kbad, stream) == ONECAT_ERR_INVALID_ARG,
        "kda misaligned lens");
  kbad = kd;
  kbad.replay_sides = odd_rows;
  CHECK(onecat_kda_recurrent_forward(&kbad, stream) == ONECAT_ERR_INVALID_ARG,
        "kda misaligned sides");
  kbad = kd;
  kbad.num_tokens = 1;  // tokens without their buffers
  CHECK(onecat_kda_recurrent_forward(&kbad, stream) == ONECAT_ERR_INVALID_ARG,
        "kda tokens without buffers");
  CHECK(onecat_stream_sync(stream) == ONECAT_OK, "stream sync: %s", onecat_last_error());
  std::printf("[ok] descriptor contract\n");
}

// The sizes the Rust planner reserves per layer and slot, derived by hand from
// the layouts: KDA two sides of k | g | beta (padded to 8) plus one copy of v, convolution inputs,
// each rounded to 256 bytes.
void test_slot_bytes() {
  const size_t token = 2 * kInner + kHeads;  // beta padded to 8: 64 and 32 already are
  CHECK(onecat_kda_replay_slot_bytes(kHeads, kCapacity) ==
            (((2 * kCapacity * token + kCapacity * kInner) * 2 + 255) / 256) * 256,
        "KDA slot bytes %zu", onecat_kda_replay_slot_bytes(kHeads, kCapacity));
  CHECK(onecat_sconv_replay_slot_bytes(kChannels, kCapacity) ==
            static_cast<size_t>(kCapacity) * kChannels * 2,
        "convolution slot bytes %zu", onecat_sconv_replay_slot_bytes(kChannels, kCapacity));
  CHECK(onecat_kda_replay_slot_bytes(kHeads, kCapacity) % 256 == 0 &&
            onecat_sconv_replay_slot_bytes(kChannels, kCapacity) % 256 == 0,
        "slots must start 256-byte aligned");
  // A beta row that is not a multiple of 8 is padded: 12 heads -> 16.
  CHECK(onecat_kda_replay_slot_bytes(12, 3) ==
            (((2 * 3 * (2 * 12 * kDim + 16) + 3 * 12 * kDim) * 2 + 255) / 256) * 256,
        "padded beta row");
  CHECK(onecat_kda_replay_slot_bytes(0, 3) == 0 && onecat_kda_replay_slot_bytes(4, 0) == 0 &&
            onecat_sconv_replay_slot_bytes(0, 3) == 0 && onecat_sconv_replay_slot_bytes(4, -1) == 0,
        "non-positive arguments");
  std::printf("[ok] recording sizes\n");
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_kda_spec.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  for (const int heads : kHeadCounts) {
    kHeads = heads;
    kInner = heads * kDim;
    kChannels = 3 * kInner;
    kBetaStride = heads + 2 * kDim;  // one row: beta | f_a | g_a
    std::printf("[heads] %d\n", heads);
    test_slot_bytes();
    test_descriptor_contract(sess);
    test_verify_replay_matches_accepted_tokens(sess);
    test_mutation_is_caught(sess);
    test_verify_with_nothing_accepted(sess);
  }
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_kda_spec: %d failed checks\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_kda_spec\n");
  return 0;
}
