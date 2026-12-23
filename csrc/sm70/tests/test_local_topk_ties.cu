// SPDX-License-Identifier: Apache-2.0
// onecat_local_topk_fp16 against the exact CPU reference, on logits full of ties: the Top-K set and
// its order (value descending, then index ascending), k_eff below K for rows with few finite
// logits, NaN / +-inf / +-0, the exact local logsumexp (T = 1), the probe value, and the packed rows
// repeating the separate outputs bit for bit. Vocabulary sizes cover the vectorised and the
// scalar load path (155 883 is not a multiple of 8), the K values production uses (40, 64), and
// ranks that end inside a run of equal logits (coarse, equal), and "crowd<N>" rows whose cut byte
// holds N candidates, N on both sides of the 512 the fast path keeps in shared memory. The local
// logsumexp is also compared bit for bit against a float sum in the summation order of the kernel
// (thread, warp butterfly, warp order), so a change of that order fails here and not only in the
// byte-exact comparison against another library (bench_local_topk battery).

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "local_topk_reference.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using namespace local_topk_ref;

int g_failures = 0;

#define MUST(cond, ...)                                           \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, " (%s)\n", onecat_last_error());       \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

// The terms of the logsumexp and its last step, compiled by the same compiler as the kernel so that
// expf, logf and the contraction of the final multiply-add are the ones the kernel uses.
__global__ void sumexp_terms(const __half* row, int n, float max_val, float inv_t, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = expf((__half2float(row[i]) - max_val) * inv_t);
}

__global__ void lse_last_step(float max_val, float inv_t, float total, float* out) {
  *out = max_val * inv_t + logf(fmaxf(total, 1e-38f));
}

template <typename T>
class DevVec {
 public:
  DevVec(OnecatSession sess, size_t count) : sess_(sess), count_(count) {
    MUST(onecat_vram_alloc(sess, count * sizeof(T), &ptr_) == ONECAT_OK, "alloc %zu", count);
  }
  ~DevVec() { onecat_vram_free(sess_, ptr_); }
  DevVec(const DevVec&) = delete;
  DevVec& operator=(const DevVec&) = delete;
  T* get() const { return static_cast<T*>(ptr_); }
  void upload(const std::vector<T>& v) const {
    MUST(cudaMemcpy(ptr_, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess,
         "upload");
    // A copy from pageable memory returns once the data is staged; the DMA may still be running
    // while the call under test launches on the non-blocking session stream.
    MUST(cudaDeviceSynchronize() == cudaSuccess, "upload sync");
  }
  std::vector<T> download() const {
    std::vector<T> v(count_);
    MUST(cudaMemcpy(v.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess,
         "download");
    return v;
  }

 private:
  OnecatSession sess_;
  size_t count_;
  void* ptr_ = nullptr;
};

// Bit-exact check of the local logsumexp of every row with a finite maximum (T = 1). Returns the
// number of rows that differ.
int check_sum_order(OnecatSession sess, const TopkCase& c, const TopkOutputs& o,
                    const DevVec<uint16_t>& d_logits) {
  int bad = 0;
  DevVec<float> d_terms(sess, c.vocab), d_lse(sess, 1);
  const auto* logits = reinterpret_cast<const __half*>(d_logits.get());
  for (int r = 0; r < c.rows; ++r) {
    const uint16_t* row = c.logits.data() + static_cast<size_t>(r) * c.vocab;
    uint16_t max_key = 0;
    float max_val = 0.0f;
    for (int i = 0; i < c.vocab; ++i) {
      const uint16_t key = ordered_key(row[i]);
      if (key > 0x03FF && key >= max_key) {
        max_key = key;
        max_val = from_half_bits(row[i]) == 0.0f ? 0.0f : from_half_bits(row[i]);
      }
    }
    if (max_key <= 0x03FF || !std::isfinite(max_val)) continue;  // lse is +-inf there
    const float inv_t = 1.0f;
    const int threads = 256;
    sumexp_terms<<<(c.vocab + threads - 1) / threads, threads>>>(
        logits + static_cast<size_t>(r) * c.vocab, c.vocab, max_val, inv_t, d_terms.get());
    std::vector<float> terms = d_terms.download();
    for (int i = 0; i < c.vocab; ++i) {
      if (ordered_key(row[i]) <= 0x03FF) terms[i] = 0.0f;  // NaN and -inf do not count
    }
    const bool aligned16 = ((static_cast<size_t>(r) * c.vocab * 2) & 15u) == 0;
    const float total = kernel_order_sum(terms.data(), c.vocab, aligned16);
    lse_last_step<<<1, 1>>>(max_val, inv_t, total, d_lse.get());
    const float want = d_lse.download()[0];
    if (std::memcmp(&want, &o.lse[r], 4) != 0) {
      std::fprintf(stderr, "  row %d lse bits differ from the summation order of the kernel: %.9g want %.9g\n",
                   r, o.lse[r], want);
      ++bad;
    }
  }
  return bad;
}

void run_case(OnecatSession sess, OnecatStream stream, const std::string& dist, int vocab,
              int rows, int top_k) {
  TopkCase c{rows, vocab, top_k, make_logits(dist, rows, vocab, top_k), {}};
  Rng rng{0xC0FFEEull ^ static_cast<uint64_t>(vocab)};
  for (int r = 0; r < rows; ++r) c.probe_ids.push_back(static_cast<int32_t>(rng.next() % vocab));
  const size_t rk = static_cast<size_t>(rows) * top_k;
  const size_t packed_words = static_cast<size_t>(rows) * (2 * top_k + 2);
  DevVec<uint16_t> d_logits(sess, c.logits.size());
  DevVec<float> d_temps(sess, rows), d_vals(sess, rk), d_lse(sess, rows), d_probe(sess, rows);
  DevVec<int32_t> d_ids(sess, rk), d_probe_ids(sess, rows);
  DevVec<uint32_t> d_packed(sess, packed_words);
  d_logits.upload(c.logits);
  d_probe_ids.upload(c.probe_ids);
  d_temps.upload(std::vector<float>(rows, 1.0f));

  OnecatLocalTopkDesc t{};
  t.logits = d_logits.get();
  t.temperatures = d_temps.get();
  t.probe_token_ids = d_probe_ids.get();
  t.out_topk_vals = d_vals.get();
  t.out_topk_ids = d_ids.get();
  t.out_local_lse = d_lse.get();
  t.out_probe_vals = d_probe.get();
  t.out_packed = d_packed.get();
  t.num_rows = rows;
  t.local_vocab_size = vocab;
  t.vocab_offset = 0;
  t.k = top_k;
  t.rows_per_seq = 1;
  MUST(onecat_local_topk_fp16(&t, stream) == ONECAT_OK, "launch");
  MUST(onecat_stream_sync(stream) == ONECAT_OK, "sync");

  TopkOutputs o{d_vals.download(), d_lse.download(), d_probe.download(), d_ids.download(),
                d_packed.download()};
  const int ref_bad = check_reference(c, o);
  const int packed_bad = packed_mismatches(o, rows, top_k);
  const int order_bad = check_sum_order(sess, c, o, d_logits);
  if (ref_bad != 0 || packed_bad != 0 || order_bad != 0) {
    std::fprintf(stderr,
                 "[FAIL] %s vocab %d rows %d k %d: %d reference, %d packed, %d summation-order "
                 "mismatches\n",
                 dist.c_str(), vocab, rows, top_k, ref_bad, packed_bad, order_bad);
    ++g_failures;
  }
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  MUST(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  MUST(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");
  int cases = 0;
  for (const char* dist : {"gauss", "coarse", "equal", "special", "few"}) {
    for (int vocab : {154880, 154883, 1000, 33}) {
      for (int top_k : {1, 16, 40, 64}) {
        run_case(sess, stream, dist, vocab, 3, top_k);
        ++cases;
      }
    }
  }
  // The cut byte holds N candidates: 500 and 512 stay in shared memory (fast path), 513 to 650
  // take the slow path with the low-byte histogram. N just above 512 is where a raised fast-path
  // threshold would drop candidates.
  for (const char* dist : {"crowd500", "crowd512", "crowd513", "crowd560", "crowd612", "crowd613",
                           "crowd650"}) {
    for (int top_k : {40, 64}) {
      run_case(sess, stream, dist, 154880, 3, top_k);
      ++cases;
    }
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_local_topk_ties: %d of %d cases\n", g_failures, cases);
    return 1;
  }
  std::printf("[PASS] test_local_topk_ties (%d cases)\n", cases);
  return 0;
}
