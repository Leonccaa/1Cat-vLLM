// SPDX-License-Identifier: Apache-2.0
// Contributed by Peuqui. License header updated by 1CatAI. See NOTICE.
// Launch-time device validation: the once-per-device kernel attribute helper reports a failed call
// (without leaving its error behind) and retries it, the SM-count queries return the count of the
// device they are asked for and fail for a device that cannot be queried instead of guessing a
// count, and the Markov multi-step launcher, which sizes its grid from the SM count, still picks the
// argmax. With two visible cards of different SM counts (for example a V100 and an RTX 8000) the
// per-device checks tell a query of the right device from one that always asks device 0.

#include "comm/nvlink_comm_common.cuh"
#include "kernels/attention/prefill_d256_splits.h"
#include "kernels/common/func_attr_once.hpp"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                    \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (0)

constexpr int kNoSuchDevice = 999;

__global__ void probe_kernel(int* out) { *out = 1; }

int carveout_of_probe_kernel() {
  cudaFuncAttributes attrs{};
  if (cudaFuncGetAttributes(&attrs, probe_kernel) != cudaSuccess) {
    return -1;
  }
  return attrs.preferredShmemCarveout;
}

// The status of a failed attempt carries the failure; the runtime's last error must not, or the
// launch check that follows a retried, successful attempt would report the old failure again.
void test_carveout_failure_leaves_no_cuda_error(int device) {
  onecat::sm70::FuncAttrOnce once;
  // A function that is no kernel makes cudaFuncSetAttribute fail.
  const OnecatStatus failed =
      once.ensure_carveout(reinterpret_cast<const void*>(&carveout_of_probe_kernel), device, 50,
                           "test_launch_validation(bad kernel)");
  CHECK(failed != ONECAT_OK, "a failing cudaFuncSetAttribute must be reported");
  CHECK(cudaGetLastError() == cudaSuccess,
        "a failed attempt must not leave its CUDA error as the last error");
}

void test_carveout_retry_after_a_failed_attempt(int device) {
  onecat::sm70::FuncAttrOnce once;
  const void* real_kernel = reinterpret_cast<const void*>(probe_kernel);
  CHECK(once.ensure_carveout(reinterpret_cast<const void*>(&carveout_of_probe_kernel), device, 50,
                             "test_launch_validation(bad kernel)") != ONECAT_OK,
        "a failing cudaFuncSetAttribute must be reported");
  // The failure must not mark the device as done: the same instance applies the attribute next.
  // No error is cleared in between: a launcher retries and then checks its launch.
  CHECK(once.ensure_carveout(real_kernel, device, 50, "test_launch_validation") == ONECAT_OK,
        "the attribute is applied after a failed attempt");
  CHECK(cudaGetLastError() == cudaSuccess,
        "a retried attempt must not carry the old failure to the next error check");
  int* d_out = nullptr;
  CHECK(cudaMalloc(&d_out, sizeof(int)) == cudaSuccess, "cudaMalloc");
  probe_kernel<<<1, 1>>>(d_out);
  CHECK(cudaGetLastError() == cudaSuccess, "the launch after a retried attempt");
  CHECK(cudaDeviceSynchronize() == cudaSuccess, "probe kernel");
  cudaFree(d_out);
  CHECK(carveout_of_probe_kernel() == 50, "the carveout was not applied after the failed attempt");
  // Once applied, the device is done: a later call changes nothing.
  CHECK(cudaFuncSetAttribute(probe_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 25) ==
            cudaSuccess,
        "reset the carveout");
  CHECK(once.ensure_carveout(real_kernel, device, 50, "test_launch_validation") == ONECAT_OK,
        "second call");
  CHECK(carveout_of_probe_kernel() == 25, "the attribute is applied only once per device");
}

// One block of this kernel asks for more dynamic shared memory than a kernel gets by default
// (48 KiB) and less than every supported architecture offers (64 KiB on Turing).
constexpr int kLargeSmemBytes = 56 * 1024;

__global__ void large_smem_kernel(int* out) {
  extern __shared__ int smem[];
  const int last = kLargeSmemBytes / static_cast<int>(sizeof(int)) - 1;
  smem[last] = 7;
  *out = smem[last];
}

// Without the raised limit the launch is refused; with it the kernel runs. A helper that set another
// attribute than the dynamic shared memory limit would leave the second launch refused as well.
void test_dynamic_smem_limit_is_raised(int device) {
  int* d_out = nullptr;
  CHECK(cudaMalloc(&d_out, sizeof(int)) == cudaSuccess, "cudaMalloc");
  CHECK(cudaMemset(d_out, 0, sizeof(int)) == cudaSuccess, "cudaMemset");
  large_smem_kernel<<<1, 1, kLargeSmemBytes>>>(d_out);
  CHECK(cudaGetLastError() != cudaSuccess,
        "a launch above the default dynamic shared memory limit must be refused");
  onecat::sm70::FuncAttrOnce once;
  CHECK(once.ensure_dynamic_smem(reinterpret_cast<const void*>(large_smem_kernel), device,
                                 kLargeSmemBytes,
                                 "test_launch_validation(dynamic smem)") == ONECAT_OK,
        "raising the dynamic shared memory limit");
  large_smem_kernel<<<1, 1, kLargeSmemBytes>>>(d_out);
  CHECK(cudaGetLastError() == cudaSuccess, "the launch after the limit was raised");
  CHECK(cudaDeviceSynchronize() == cudaSuccess, "large_smem_kernel");
  int value = 0;
  CHECK(cudaMemcpy(&value, d_out, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess,
        "cudaMemcpy");
  CHECK(value == 7, "large_smem_kernel wrote its result");
  cudaFree(d_out);
}

// Every visible device is asked for itself; the expected value is the runtime's own attribute of
// that device. A query that always asks device 0, or returns a fixed count, passes only on rigs
// whose cards all have the same SM count, so the values are printed for the log.
void test_sm_count_matches_each_device(int device_count) {
  for (int device = 0; device < device_count; ++device) {
    int attr = 0;
    CHECK(cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, device) == cudaSuccess,
          "device attribute");
    int32_t sms = 0;
    CHECK(onecat::detail::device_sm_count(device, &sms) == ONECAT_OK, "device_sm_count");
    int32_t stream_sms = 0;
    CHECK(onecat::comm::query_stream_sm_count(device, nullptr, &stream_sms) == ONECAT_OK,
          "query_stream_sm_count");
    std::printf("device %d: %d SMs (attribute), device_sm_count %d, query_stream_sm_count %d\n",
                device, attr, sms, stream_sms);
    CHECK(sms == attr, "device_sm_count must equal the SM count of the device it is asked for");
    CHECK(stream_sms == attr,
          "a stream without a Green Context sees the whole device it is asked for");
  }
}

void test_sm_count_of_an_unknown_device_fails() {
  int32_t sms = -7;
  CHECK(onecat::detail::device_sm_count(kNoSuchDevice, &sms) != ONECAT_OK,
        "device_sm_count must fail for a device that does not exist");
  CHECK(sms == -7, "a failed device_sm_count leaves the output untouched");
  CHECK(cudaGetLastError() == cudaSuccess, "a failed device_sm_count must not leave a CUDA error");
  int32_t stream_sms = -7;
  CHECK(onecat::comm::query_stream_sm_count(kNoSuchDevice, nullptr, &stream_sms) != ONECAT_OK,
        "query_stream_sm_count must fail for a device that does not exist");
  CHECK(stream_sms == -7, "a failed query_stream_sm_count leaves the output untouched");
  CHECK(cudaGetLastError() == cudaSuccess,
        "a failed query_stream_sm_count must not leave a CUDA error");
}


// The split count of the v37 head_dim 256 paged prefill is the one whose grid is
// done first. The arguments are q_len, kv_len, gqa_ratio, is_causal, max_splits
// and the SM count of the stream.
void test_v37_prefill_splits_follow_the_grid_schedule() {
  using onecat::paged_attn_detail::v37_prefill_splits;
  // 48 row blocks fit the SMs at once, but each causal one reads other keys:
  // two splits leave no SM with the whole length.
  CHECK(v37_prefill_splits(1024, 2048, 6, true, 2, 80) == 2, "a part-filled grid is split");
  CHECK(v37_prefill_splits(768, 2048, 8, true, 2, 80) == 2, "unequal causal CTAs are split");
  CHECK(v37_prefill_splits(768, 2048, 8, false, 2, 80) == 1, "equal CTAs that fit are not");
  // The grid starts at the last row block, split by split.
  CHECK(v37_prefill_splits(1024, 2048, 8, true, 2, 80) == 2, "long row blocks start first");
  CHECK(v37_prefill_splits(4096, 8192, 8, true, 3, 80) == 2, "the first split starts first");
  // Each CTA costs more than the keys it reads, and each split is combined.
  CHECK(v37_prefill_splits(1600, 153600, 6, true, 8, 80) == 1, "CTA overhead counts");
  CHECK(v37_prefill_splits(1280, 8192, 8, true, 8, 80) == 1, "the combine pass counts");
  // 64 KV tiles in 7 splits are 10 each, not 9.
  CHECK(v37_prefill_splits(256, 8192, 6, true, 8, 80) == 7, "a split rounds its tiles up");
  CHECK(v37_prefill_splits(256, 8192, 6, false, 8, 80) == 7, "equal CTAs fill idle SMs");
  // The last token of a causal row block reads one key more than those before it.
  CHECK(v37_prefill_splits(1604, 8193, 6, true, 8, 80) == 2, "a key past a tile counts");
  // Row blocks are grouped by the tiles they read, each group ends at its last block.
  CHECK(v37_prefill_splits(768, 16384, 6, true, 8, 80) == 7, "groups of equal row blocks");
  // The same query on other SM counts: 72 SMs take no split, 80 SMs take three.
  CHECK(v37_prefill_splits(1136, 4096, 8, true, 8, 80) == 3, "split for 80 SMs");
  CHECK(v37_prefill_splits(1136, 4096, 8, true, 8, 72) == 1, "split for 72 SMs");
  // 6 and 7 splits cost the same here.
  CHECK(v37_prefill_splits(4000, 31274, 8, false, 8, 80) == 6, "the smallest of equal costs");
}

// The launcher's variant remembers the last answer. Each step of the walk changes one argument or
// none, so an argument missing from the comparison returns the answer of the step before.
void test_v37_prefill_splits_of_launch_equals_the_function() {
  using onecat::paged_attn_detail::v37_prefill_splits;
  using onecat::paged_attn_detail::v37_prefill_splits_of_launch;
  const int32_t values[6][4] = {{256, 1024, 1136, 4096}, {4096, 8192, 8193, 153600},
                                {4, 6, 8, 12},           {0, 1, 0, 1},
                                {2, 3, 4, 8},            {16, 48, 72, 80}};
  std::mt19937 rng(11);
  int32_t x[6];
  for (int i = 0; i < 6; ++i) x[i] = values[i][0];
  int changed_by[6] = {};  // steps on which the argument changed the split count
  int wrong = 0;
  int32_t before = 0;
  for (int step = 0; step < 20000; ++step) {
    const uint32_t field = rng() % 7u;  // 6: the same shape again
    if (field < 6u) x[field] = values[field][rng() % 4u];
    const int32_t want = v37_prefill_splits(x[0], x[1], x[2], x[3] != 0, x[4], x[5]);
    if (v37_prefill_splits_of_launch(x[0], x[1], x[2], x[3] != 0, x[4], x[5]) != want) ++wrong;
    if (field < 6u && step > 0 && want != before) ++changed_by[field];
    before = want;
  }
  CHECK(wrong == 0, "the remembered split count is that of the shape asked for");
  for (const int changes : changed_by) CHECK(changes > 0, "every argument matters in the walk");
}

uint16_t bf16_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float bf16_to_float(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// onecat_spec_markov_multi_step_bf16 sizes its grid from the SM count of the stream's device. For
// every kernel variant (1, 2, 4, 8 and the generic 9..16 sequences) each drafted token must be the
// argmax of base logit + Markov score; the reference is rebuilt on the host from the token the
// launcher itself chose one step earlier, and a pick within a small margin of the best score is
// accepted (the HMMA variants round the BF16 head to FP16). The hash of the drafts is printed so a
// run against another library build can be compared byte for byte.
void test_markov_multi_step(OnecatSession session) {
  constexpr int32_t kBlock = 5, kVocab = 8192, kRank = 256;
  constexpr double kMargin = 0.03;
  OnecatStream stream = onecat_session_compute_stream(session);
  std::mt19937 rng(41);
  std::normal_distribution<float> logit_dist(0.0f, 2.0f), embed_dist(0.0f, 0.5f), head_dist(0.0f, 0.05f);
  std::vector<__half> embed(static_cast<size_t>(kVocab) * kRank);
  std::vector<uint16_t> head(static_cast<size_t>(kVocab) * kRank);
  for (auto& value : embed) value = __float2half_rn(embed_dist(rng));
  for (auto& value : head) value = bf16_bits(head_dist(rng));
  void *d_embed = nullptr, *d_head = nullptr;
  CHECK(cudaMalloc(&d_embed, embed.size() * sizeof(__half)) == cudaSuccess, "cudaMalloc embed");
  CHECK(cudaMalloc(&d_head, head.size() * sizeof(uint16_t)) == cudaSuccess, "cudaMalloc head");
  cudaMemcpy(d_embed, embed.data(), embed.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_head, head.data(), head.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

  for (const int32_t num_seqs : {1, 2, 3, 4, 8, 9, 16}) {
    std::vector<__half> logits(static_cast<size_t>(num_seqs) * kBlock * kVocab);
    for (auto& value : logits) value = __float2half_rn(logit_dist(rng));
    std::vector<int32_t> anchors(num_seqs);
    for (auto& token : anchors) token = static_cast<int32_t>(rng() % kVocab);
    const std::vector<int32_t> unset(static_cast<size_t>(num_seqs) * kBlock, -1);
    __half* d_logits = nullptr;
    int32_t *d_anchors = nullptr, *d_draft = nullptr, *d_prev = nullptr;
    void* d_workspace = nullptr;
    constexpr size_t kWorkspaceBytes = 64 * 1024;
    CHECK(cudaMalloc(&d_logits, logits.size() * sizeof(__half)) == cudaSuccess, "cudaMalloc logits");
    CHECK(cudaMalloc(&d_anchors, num_seqs * sizeof(int32_t)) == cudaSuccess, "cudaMalloc anchors");
    CHECK(cudaMalloc(&d_draft, unset.size() * sizeof(int32_t)) == cudaSuccess, "cudaMalloc draft");
    CHECK(cudaMalloc(&d_prev, num_seqs * sizeof(int32_t)) == cudaSuccess, "cudaMalloc prev");
    CHECK(cudaMalloc(&d_workspace, kWorkspaceBytes) == cudaSuccess, "cudaMalloc workspace");
    cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_anchors, anchors.data(), num_seqs * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_draft, unset.data(), unset.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_prev, 0, num_seqs * sizeof(int32_t));
    cudaMemset(d_workspace, 0, kWorkspaceBytes);

    OnecatSpecMarkovDesc desc{};
    desc.base_logits_fp16 = d_logits;
    desc.markov_embed_fp16 = d_embed;
    desc.markov_head_bf16 = d_head;
    desc.prev_or_anchor_tokens = d_anchors;
    desc.prev_tokens_inout = d_prev;
    desc.draft_out = d_draft;
    desc.workspace = d_workspace;
    desc.workspace_bytes = kWorkspaceBytes;
    desc.num_seqs = num_seqs;
    desc.tp_size = 1;
    desc.block_size = kBlock;
    desc.local_vocab = kVocab;
    desc.full_vocab = kVocab;
    desc.vocab_start = 0;
    desc.rank_dim = kRank;
    // The uploads and memsets above run on the default stream and may still be in flight; the
    // non-blocking session stream does not wait for them.
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize");
    const OnecatStatus status = onecat_spec_markov_multi_step_bf16(&desc, stream);
    CHECK(status == ONECAT_OK, "onecat_spec_markov_multi_step_bf16");
    CHECK(onecat_stream_sync(stream) == ONECAT_OK, "markov stream sync");
    std::vector<int32_t> draft(unset.size());
    cudaMemcpy(draft.data(), d_draft, draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

    int exact = 0, total = 0;
    uint64_t hash = 1469598103934665603ull;
    for (int32_t seq = 0; seq < num_seqs; ++seq) {
      int32_t previous = anchors[seq];
      for (int32_t step = 0; step < kBlock; ++step) {
        const int32_t chosen = draft[static_cast<size_t>(seq) * kBlock + step];
        hash = (hash ^ static_cast<uint32_t>(chosen)) * 1099511628211ull;
        double best = -1e30, chosen_score = -1e30;
        int32_t best_token = -1;
        const __half* row_logits = logits.data() + (static_cast<size_t>(seq) * kBlock + step) * kVocab;
        for (int32_t token = 0; token < kVocab; ++token) {
          double dot = 0.0;
          for (int32_t k = 0; k < kRank; ++k) {
            dot += static_cast<double>(__half2float(embed[static_cast<size_t>(previous) * kRank + k])) *
                   bf16_to_float(head[static_cast<size_t>(token) * kRank + k]);
          }
          const double score = static_cast<double>(__half2float(row_logits[token])) + dot;
          if (score > best) {
            best = score;
            best_token = token;
          }
          if (token == chosen) chosen_score = score;
        }
        ++total;
        exact += chosen == best_token;
        CHECK(chosen >= 0 && chosen < kVocab && chosen_score >= best - kMargin,
              "a drafted token must be the argmax of logit + Markov score");
        previous = (chosen >= 0 && chosen < kVocab) ? chosen : 0;
      }
    }
    std::printf("markov num_seqs=%2d: %d of %d drafts equal the host argmax, drafts fnv1a=%016llx\n",
                num_seqs, exact, total, static_cast<unsigned long long>(hash));
    cudaFree(d_logits);
    cudaFree(d_anchors);
    cudaFree(d_draft);
    cudaFree(d_prev);
    cudaFree(d_workspace);
  }
  cudaFree(d_embed);
  cudaFree(d_head);
}

}  // namespace

int main() {
  test_v37_prefill_splits_follow_the_grid_schedule();
  test_v37_prefill_splits_of_launch_equals_the_function();
  int32_t device_count = 0;
  if (onecat_device_count(&device_count) != ONECAT_OK || device_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_launch_validation.\n");
    return g_failures == 0 ? 0 : 1;
  }
  // The session lives on device 1 when there is one, so that "the device of the stream" and
  // "device 0" are different devices on a rig with several visible cards.
  const int32_t session_device = device_count > 1 ? 1 : 0;
  OnecatSession session = nullptr;
  if (onecat_session_create(session_device, &session) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n", onecat_last_error());
    return 1;
  }
  const int device = onecat_session_device_id(session);
  CHECK(device == session_device, "the session is on the requested device");
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaSetDevice(%d)\n", device);
    return 1;
  }
  test_carveout_failure_leaves_no_cuda_error(device);
  test_carveout_retry_after_a_failed_attempt(device);
  test_dynamic_smem_limit_is_raised(device);
  test_sm_count_matches_each_device(device_count);
  {
    int attr = 0;
    int32_t session_stream_sms = 0;
    CHECK(cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, device) == cudaSuccess,
          "device attribute");
    CHECK(onecat::comm::query_stream_sm_count(
              device, onecat::detail::unwrap_stream(onecat_session_compute_stream(session)),
              &session_stream_sms) == ONECAT_OK,
          "query_stream_sm_count on the session stream");
    CHECK(session_stream_sms == attr, "the session stream sees the whole SM count of its device");

    // Verify exec_sm_cap clamping, reset, and fail-closed invalid arguments.
    OnecatStream comp = onecat_session_compute_stream(session);
    CHECK(onecat_session_set_exec_sm_cap(session, -1) == ONECAT_ERR_INVALID_ARG,
          "negative exec_sm_cap must fail closed");
    CHECK(onecat_session_set_exec_sm_cap(nullptr, 28) == ONECAT_ERR_INVALID_ARG,
          "null session exec_sm_cap must fail closed");
    const int32_t cap = (attr > 28) ? 28 : (attr / 2);
    CHECK(onecat_session_set_exec_sm_cap(session, cap) == ONECAT_OK,
          "set valid exec_sm_cap");
    int32_t capped_sms = -1;
    CHECK(onecat::comm::query_onecat_stream_sm_count(device, comp, &capped_sms) == ONECAT_OK,
          "query_onecat_stream_sm_count with cap");
    CHECK(capped_sms == cap, "query_onecat_stream_sm_count must clamp to exec_sm_cap");
    // Cap larger than device SM count must not inflate above hardware SM count.
    CHECK(onecat_session_set_exec_sm_cap(session, attr + 64) == ONECAT_OK,
          "set exec_sm_cap above device SMs");
    int32_t high_cap_sms = -1;
    CHECK(onecat::comm::query_onecat_stream_sm_count(device, comp, &high_cap_sms) == ONECAT_OK,
          "query_onecat_stream_sm_count with cap > attr");
    CHECK(high_cap_sms == attr, "cap > attr must not exceed hardware SM count");
    // Reset to 0 restores full-device SM count.
    CHECK(onecat_session_set_exec_sm_cap(session, 0) == ONECAT_OK,
          "reset exec_sm_cap to 0");
    int32_t uncapped_sms = -1;
    CHECK(onecat::comm::query_onecat_stream_sm_count(device, comp, &uncapped_sms) == ONECAT_OK,
          "query_onecat_stream_sm_count after reset");
    CHECK(uncapped_sms == attr, "reset exec_sm_cap restores full device SMs");
    // Unknown device must fail closed (never fall back to 64).
    int32_t bad_dev_sms = -99;
    CHECK(onecat::comm::query_onecat_stream_sm_count(9999, comp, &bad_dev_sms) != ONECAT_OK,
          "query_onecat_stream_sm_count on unknown device must fail closed");
    CHECK(bad_dev_sms == -99, "failed query_onecat_stream_sm_count must not clobber out_sms");

    // Regression for #2232: querying stream SM count during CUDA Graph capture
    // must never invoke cuStreamGetGreenCtx or invalidate capture on Driver 550.
    cudaStream_t cu_comp = onecat::detail::unwrap_stream(comp);
    CHECK(cudaStreamBeginCapture(cu_comp, cudaStreamCaptureModeRelaxed) == cudaSuccess,
          "begin capture for stream SM count check");
    int32_t cap_query_sms = -1;
    CHECK(onecat::comm::query_onecat_stream_sm_count(device, comp, &cap_query_sms) == ONECAT_OK,
          "query_onecat_stream_sm_count during capture");
    CHECK(cap_query_sms == attr, "onecat stream SM count during capture matches device SMs");
    int32_t raw_cap_sms = -1;
    CHECK(onecat::comm::query_stream_sm_count(device, cu_comp, &raw_cap_sms) == ONECAT_OK,
          "query_stream_sm_count during capture");
    CHECK(raw_cap_sms == attr, "warmed raw stream SM count during capture matches device SMs");
    cudaGraph_t cap_graph = nullptr;
    CHECK(cudaStreamEndCapture(cu_comp, &cap_graph) == cudaSuccess && cap_graph != nullptr,
          "end capture must remain valid after SM count queries (#2232)");
    if (cap_graph != nullptr) {
      (void)cudaGraphDestroy(cap_graph);
    }
  }
  test_sm_count_of_an_unknown_device_fails();
  test_markov_multi_step(session);
  onecat_session_destroy(session);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_launch_validation: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_launch_validation: PASS\n");
  return 0;
}
