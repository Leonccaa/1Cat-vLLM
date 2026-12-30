// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_spec_paged_gqa_fp16 on sm_75 against a FP64 reference: every
// key-loading path, window and mask form of the context-attention kernel, calls
// on either side of each bound that hands a call to the other kernel, and the
// split-K arrival counters of the caller.

#include "onecat/ops_attention.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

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

#define CUDA_OK(expr)                                                     \
  do {                                                                    \
    cudaError_t _e = (expr);                                              \
    if (_e != cudaSuccess) {                                              \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                        \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

#define ONECAT_OK_OR_EXIT(expr)                                                \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

constexpr int kHeadDim = 128;
constexpr int kBlockSize = 16;
constexpr int kQueryRows = 8;

template <typename T>
T* device_alloc(size_t count) {
  void* p = nullptr;
  CUDA_OK(cudaMalloc(&p, count * sizeof(T)));
  return static_cast<T*>(p);
}

template <typename T>
std::vector<T> download(const T* dev, size_t count) {
  std::vector<T> host(count);
  CUDA_OK(
      cudaMemcpy(host.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

struct AttnShape {
  const char* name;
  int num_seqs, num_q_heads, num_kv_heads, kv_len;
  int block_size = kBlockSize;
  int sliding_window = 0;  // 0: none
  bool causal = true;
  int short_seq = -1;  // index of a sequence with short_len keys, -1: none
  int short_len = 0;
  int unmapped_page = -1;  // page without a block in every sequence, -1: none
};

// Host copies are kept for the FP64 reference.
struct AttnBuffers {
  AttnShape shape{};
  int max_blocks = 0;
  std::vector<half> hq, hk, hv;
  std::vector<int32_t> table, lens;
  half* q = nullptr;
  half* k = nullptr;
  half* v = nullptr;
  int32_t* block_table = nullptr;
  int32_t* seq_lens = nullptr;
  half* out = nullptr;  // `slots` launches
  size_t out_halves = 0;
  void* workspace = nullptr;
  size_t workspace_bytes = 64u << 20;
  uint32_t* counters = nullptr;
  int counter_slots = 0;
};

AttnBuffers make_attention(const AttnShape& s, int slots, uint32_t seed) {
  AttnBuffers b;
  b.shape = s;
  b.max_blocks = (s.kv_len + s.block_size - 1) / s.block_size;
  const int num_blocks = s.num_seqs * b.max_blocks;
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  const size_t q_halves =
      static_cast<size_t>(s.num_seqs) * kQueryRows * s.num_q_heads * kHeadDim;
  const size_t kv_halves = static_cast<size_t>(num_blocks) * s.block_size *
                           s.num_kv_heads * kHeadDim;
  b.hq.resize(q_halves);
  b.hk.resize(kv_halves);
  b.hv.resize(kv_halves);
  for (half& x : b.hq) x = __float2half(dist(rng));
  for (half& x : b.hk) x = __float2half(dist(rng));
  for (half& x : b.hv) x = __float2half(dist(rng));
  std::vector<int32_t> perm(num_blocks);
  for (int i = 0; i < num_blocks; ++i) perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  b.table = perm;
  b.lens.resize(s.num_seqs);
  for (int i = 0; i < s.num_seqs; ++i) {
    b.lens[i] = (i == s.short_seq)
                    ? s.short_len
                    : s.kv_len - (37 * i) % (s.kv_len - kQueryRows);
    if (s.unmapped_page >= 0) b.table[i * b.max_blocks + s.unmapped_page] = -1;
  }
  b.q = device_alloc<half>(q_halves);
  b.k = device_alloc<half>(kv_halves);
  b.v = device_alloc<half>(kv_halves);
  CUDA_OK(cudaMemcpy(b.q, b.hq.data(), q_halves * 2, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.k, b.hk.data(), kv_halves * 2, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.v, b.hv.data(), kv_halves * 2, cudaMemcpyHostToDevice));
  b.block_table = device_alloc<int32_t>(b.table.size());
  b.seq_lens = device_alloc<int32_t>(b.lens.size());
  CUDA_OK(cudaMemcpy(b.block_table, b.table.data(), b.table.size() * 4,
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.seq_lens, b.lens.data(), b.lens.size() * 4,
                     cudaMemcpyHostToDevice));
  b.out_halves = q_halves;
  b.out = device_alloc<half>(q_halves * slots);
  b.workspace = device_alloc<uint8_t>(b.workspace_bytes);
  b.counter_slots = s.num_seqs * s.num_q_heads;
  b.counters = device_alloc<uint32_t>(b.counter_slots);
  CUDA_OK(cudaMemset(b.counters, 0, static_cast<size_t>(b.counter_slots) * 4));
  // The op streams do not order themselves after the legacy default stream the
  // uploads use.
  CUDA_OK(cudaDeviceSynchronize());
  return b;
}

void free_attention(AttnBuffers& b) {
  CUDA_OK(cudaFree(b.q));
  CUDA_OK(cudaFree(b.k));
  CUDA_OK(cudaFree(b.v));
  CUDA_OK(cudaFree(b.block_table));
  CUDA_OK(cudaFree(b.seq_lens));
  CUDA_OK(cudaFree(b.out));
  CUDA_OK(cudaFree(b.workspace));
  CUDA_OK(cudaFree(b.counters));
}

OnecatStatus run_attention(const AttnBuffers& b, int slot, uint32_t* counters,
                           int counter_slots, OnecatStream stream) {
  OnecatSpecPagedGqaDesc d{};
  d.q = b.q;
  d.k_cache = b.k;
  d.v_cache = b.v;
  d.block_table = b.block_table;
  d.seq_lens = b.seq_lens;
  d.output = b.out + static_cast<size_t>(slot) * b.out_halves;
  d.workspace = b.workspace;
  d.workspace_bytes = b.workspace_bytes;
  d.split_counters = counters;
  d.split_counter_slots = counter_slots;
  d.num_seqs = b.shape.num_seqs;
  d.max_blocks_per_seq = b.max_blocks;
  d.num_q_heads = b.shape.num_q_heads;
  d.num_kv_heads = b.shape.num_kv_heads;
  d.block_size = b.shape.block_size;
  d.sliding_window = b.shape.sliding_window;
  d.softmax_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  d.is_causal = b.shape.causal;
  return onecat_spec_paged_gqa_fp16(&d, stream);
}

OnecatStatus run_attention(const AttnBuffers& b, int slot,
                           OnecatStream stream) {
  return run_attention(b, slot, b.counters, b.counter_slots, stream);
}

// Fills the workspace with NaN before a launch: a merge that starts before
// every split of its own launch has written its partials then reads NaN instead
// of the equal partials of the launch before, so a counter shared with a
// concurrent launch shows in the output.
void poison_workspace(const AttnBuffers& b, OnecatStream stream) {
  ONECAT_OK_OR_EXIT(
      onecat_memset_async(b.workspace, 0xff, b.workspace_bytes, stream));
}

std::vector<uint16_t> attention_bits(const AttnBuffers& b, int slot) {
  std::vector<uint16_t> bits(b.out_halves);
  CUDA_OK(cudaMemcpy(bits.data(),
                     b.out + static_cast<size_t>(slot) * b.out_halves,
                     b.out_halves * 2, cudaMemcpyDeviceToHost));
  return bits;
}

size_t count_differences(const std::vector<uint16_t>& a,
                         const std::vector<uint16_t>& b) {
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += (a[i] != b[i]);
  return bad;
}

size_t nonzero_counters(const AttnBuffers& b) {
  size_t nonzero = 0;
  for (const uint32_t c : download(b.counters, b.counter_slots))
    nonzero += (c != 0);
  return nonzero;
}

// Attention of the last kQueryRows positions of every sequence (query row r
// at position max(len - kQueryRows, 0) + r) over the keys its mask admits:
// from qp - (sliding_window - 1) on with a window, up to qp when causal. A
// sequence without keys gives zero rows; a key of an unmapped page counts as a
// zero K and V row.
struct RefStats {
  double cosine = 0.0;
  double max_abs_err = 0.0;
};

RefStats compare_with_reference(const AttnBuffers& b, int slot) {
  const AttnShape& s = b.shape;
  const int bs = s.block_size;
  const std::vector<half> got =
      download(b.out + static_cast<size_t>(slot) * b.out_halves, b.out_halves);
  const int group = s.num_q_heads / s.num_kv_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  double dot = 0.0, n_ref = 0.0, n_got = 0.0, max_err = 0.0;
  std::vector<double> logits;
  for (int seq = 0; seq < s.num_seqs; ++seq) {
    const int len = b.lens[seq];
    for (int row = 0; row < kQueryRows; ++row) {
      const int qp = std::max(len - kQueryRows, 0) + row;
      const int lo =
          (s.sliding_window > 0) ? std::max(0, qp - (s.sliding_window - 1)) : 0;
      const int hi = s.causal ? std::min(len - 1, qp) : len - 1;
      const int keys = std::max(hi - lo + 1, 0);
      for (int qh = 0; qh < s.num_q_heads; ++qh) {
        const int kvh = qh / group;
        const size_t q_off =
            ((static_cast<size_t>(seq) * kQueryRows + row) * s.num_q_heads +
             qh) *
            kHeadDim;
        logits.assign(keys, 0.0);
        double mx = -1e300;
        for (int i = 0; i < keys; ++i) {
          const int key = lo + i;
          const int blk =
              b.table[static_cast<size_t>(seq) * b.max_blocks + key / bs];
          const size_t k_off =
              ((static_cast<size_t>(blk) * bs + key % bs) * s.num_kv_heads +
               kvh) *
              kHeadDim;
          double acc = 0.0;
          for (int d = 0; blk >= 0 && d < kHeadDim; ++d) {
            acc += static_cast<double>(__half2float(b.hq[q_off + d])) *
                   static_cast<double>(__half2float(b.hk[k_off + d]));
          }
          logits[i] = acc * scale;
          mx = std::max(mx, logits[i]);
        }
        double den = 0.0;
        for (double& x : logits) {
          x = std::exp(x - mx);
          den += x;
        }
        for (int d = 0; d < kHeadDim; ++d) {
          double ref = 0.0;
          for (int i = 0; i < keys; ++i) {
            const int key = lo + i;
            const int blk =
                b.table[static_cast<size_t>(seq) * b.max_blocks + key / bs];
            const size_t v_off =
                ((static_cast<size_t>(blk) * bs + key % bs) * s.num_kv_heads +
                 kvh) *
                kHeadDim;
            if (blk >= 0) {
              ref += logits[i] / den *
                     static_cast<double>(__half2float(b.hv[v_off + d]));
            }
          }
          const double g = static_cast<double>(__half2float(got[q_off + d]));
          dot += ref * g;
          n_ref += ref * ref;
          n_got += g * g;
          max_err = std::max(max_err, std::fabs(ref - g));
        }
      }
    }
  }
  return {dot / std::sqrt(n_ref * n_got), max_err};
}

// One call per shape against the FP64 reference, with output and workspace
// poisoned (NaN halves) beforehand so every output half must be written; the
// split counters must be zero again afterwards.
template <size_t N>
void check_shapes_against_reference(const char* tag,
                                    const AttnShape (&shapes)[N], uint32_t seed,
                                    OnecatStream stream) {
  for (const AttnShape& s : shapes) {
    AttnBuffers b = make_attention(s, 1, seed);
    ONECAT_OK_OR_EXIT(
        onecat_memset_async(b.out, 0xff, b.out_halves * sizeof(half), stream));
    poison_workspace(b, stream);
    const OnecatStatus st = run_attention(b, 0, stream);
    CHECK(st == ONECAT_OK, "%s: status %d '%s'", s.name, static_cast<int>(st),
          onecat_last_error());
    ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
    if (st == ONECAT_OK) {
      const RefStats r = compare_with_reference(b, 0);
      CHECK(r.cosine > 0.9999 && r.max_abs_err < 1e-2,
            "%s: cos %.7f, max abs err %.3e", s.name, r.cosine, r.max_abs_err);
      std::printf("[%s] %-40s cos %.7f, max abs err %.3e\n", tag, s.name,
                  r.cosine, r.max_abs_err);
      CHECK(nonzero_counters(b) == 0, "%s: split counters not restored to zero",
            s.name);
    }
    free_attention(b);
  }
}

void test_many_head_groups(OnecatStream stream) {
  // More head groups than three CTAs per SM: every one runs with one split.
  const AttnShape shapes[] = {
      {"h1: 2 seqs x 640 heads (1280 groups)", 2, 640, 160, 120},
  };
  check_shapes_against_reference("limit", shapes, 31u, stream);
}

void test_two_streams(OnecatSession sess, OnecatStream stream) {
  // Every shape splits the KV range over several CTAs per head group, so the
  // arrival counters decide the merge.
  const AttnShape shapes[] = {
      {"h1: 1 seq x 32 heads, 2000 keys", 1, 32, 8, 2000},
      {"h1: 2 seqs x 16 heads, 1500 keys", 2, 16, 4, 1500},
  };
  constexpr int kBursts = 6;
  constexpr int kLaunches = 40;
  OnecatStream other = nullptr;
  ONECAT_OK_OR_EXIT(onecat_stream_create(sess, 0, &other));
  for (const AttnShape& s : shapes) {
    AttnBuffers a = make_attention(s, kLaunches, 21u);
    AttnBuffers b = make_attention(s, kLaunches, 22u);
    CHECK(run_attention(a, 0, stream) == ONECAT_OK, "solo a: %s",
          onecat_last_error());
    CHECK(run_attention(b, 0, stream) == ONECAT_OK, "solo b: %s",
          onecat_last_error());
    ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
    const std::vector<uint16_t> solo_a = attention_bits(a, 0);
    const std::vector<uint16_t> solo_b = attention_bits(b, 0);
    CHECK(count_differences(solo_a, solo_b) != 0,
          "the two data sets must differ");
    size_t bad_own = 0;
    for (int burst = 0; burst < kBursts; ++burst) {
      for (int i = 0; i < kLaunches; ++i) {
        poison_workspace(a, stream);
        poison_workspace(b, other);
        CHECK(run_attention(a, i, stream) == ONECAT_OK, "a %d: %s", i,
              onecat_last_error());
        CHECK(run_attention(b, i, other) == ONECAT_OK, "b %d: %s", i,
              onecat_last_error());
      }
      ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
      ONECAT_OK_OR_EXIT(onecat_stream_sync(other));
      for (int i = 0; i < kLaunches; ++i) {
        bad_own += count_differences(attention_bits(a, i), solo_a);
        bad_own += count_differences(attention_bits(b, i), solo_b);
      }
    }
    CHECK(bad_own == 0, "%s: %zu halves differ from the solo runs", s.name,
          bad_own);
    const size_t left = nonzero_counters(a) + nonzero_counters(b);
    CHECK(left == 0, "%s: %zu split counters not restored to zero", s.name,
          left);
    // Sensitivity: both streams on the counters of stream a (what a global
    // array amounts to).
    size_t bad_shared = 0;
    for (int burst = 0; burst < kBursts; ++burst) {
      for (int i = 0; i < kLaunches; ++i) {
        poison_workspace(a, stream);
        poison_workspace(b, other);
        CHECK(run_attention(a, i, stream) == ONECAT_OK, "a %d: %s", i,
              onecat_last_error());
        CHECK(run_attention(b, i, a.counters, a.counter_slots, other) ==
                  ONECAT_OK,
              "b %d: %s", i, onecat_last_error());
      }
      ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
      ONECAT_OK_OR_EXIT(onecat_stream_sync(other));
      for (int i = 0; i < kLaunches; ++i) {
        bad_shared += count_differences(attention_bits(a, i), solo_a);
        bad_shared += count_differences(attention_bits(b, i), solo_b);
      }
      // A shared array can be left non-zero; clear it so the next burst starts
      // clean.
      CUDA_OK(
          cudaMemset(a.counters, 0, static_cast<size_t>(a.counter_slots) * 4));
      CUDA_OK(cudaDeviceSynchronize());
    }
    std::printf(
        "[streams] %-36s own counters: %zu differing halves; shared counters "
        "(sensitivity of the check): %zu differing halves\n",
        s.name, bad_own, bad_shared);
    free_attention(a);
    free_attention(b);
  }
  onecat_stream_destroy(other);
}

void test_kernel_paths(OnecatStream stream) {
  // Page size 16 or more (one page per 16-key tile) and 8 (shift and mask),
  // sliding windows whose first key is not tile-aligned and sequences with no,
  // one or seven keys (rows with one to seven keys).
  const AttnShape shapes[] = {
      {"h1: page 16, many splits", 2, 32, 8, 2000},
      {"h1: page 8", 2, 32, 8, 1000, 8},
      {"h1: page 32, window 1000", 2, 32, 8, 3000, 32, 1000},
      {"h1: window 300, non-causal", 1, 16, 4, 2000, 16, 300, false},
      {"h1: 33 splits, window 2048", 1, 4, 1, 3000, 16, 2048},
      {"h1: one split", 1, 8, 2, 20},
      {"h1: empty sequence", 2, 16, 4, 700, 16, 0, true, 1},
      {"h1: a sequence of 1 key", 2, 16, 4, 700, 16, 0, true, 1, 1},
      {"h1: a sequence of 7 keys", 2, 16, 4, 700, 16, 0, true, 1, 7},
      {"h1: page 16, unmapped page", 2, 16, 4, 700, 16, 0, true, -1, 0, 3},
      {"h1: page 8, unmapped page", 2, 16, 4, 700, 8, 0, true, -1, 0, 5},
  };
  check_shapes_against_reference("paths", shapes, 41u, stream);
}

void test_launch_edges(OnecatStream stream) {
  // Both sides of each bound between the two kernels of this op.
  const AttnShape shapes[] = {
      {"span 2048", 1, 32, 8, 2048},
      {"span 2064", 1, 32, 8, 2064},
      {"window 2048 over 4000 keys", 2, 32, 8, 4000, 16, 2048},
      {"window 2049 over 4000 keys", 2, 32, 8, 4000, 16, 2049},
      {"3 seqs", 3, 32, 8, 300},
      {"8 seqs", 8, 32, 8, 200},
      {"one kv head for 4 query heads", 1, 4, 1, 100},
      {"16 query heads per kv head", 1, 64, 4, 300},
      {"page 12", 2, 16, 4, 700, 12, 300},
      {"16 query, 8 kv heads", 2, 16, 8, 700},
      {"12 query, 2 kv heads", 2, 12, 2, 700},
  };
  check_shapes_against_reference("edges", shapes, 43u, stream);
}

void test_contracts(OnecatStream stream) {
  AttnBuffers b = make_attention({"contract", 2, 32, 8, 512}, 1, 5u);
  CHECK(run_attention(b, 0, stream) == ONECAT_OK, "valid call: %s",
        onecat_last_error());
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
  CHECK(run_attention(b, 0, nullptr, b.counter_slots, stream) ==
            ONECAT_ERR_INVALID_ARG,
        "missing counters must be rejected");
  CHECK(run_attention(b, 0, b.counters, b.counter_slots - 1, stream) ==
            ONECAT_ERR_INVALID_ARG,
        "fewer counters than num_seqs * num_q_heads must be rejected");
  CHECK(run_attention(b, 0, stream) == ONECAT_OK, "valid call again: %s",
        onecat_last_error());
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
  free_attention(b);
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf(
        "[SKIP] No CUDA GPU detected; skipping "
        "test_dflash2_attn_sm75.\n");
    return 0;
  }
  CUDA_OK(cudaSetDevice(0));
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create failed: %s\n",
                 onecat_last_error());
    return 1;
  }
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  std::printf("[device] %s sm_%d%d\n", prop.name, prop.major, prop.minor);
  OnecatStream stream = onecat_session_compute_stream(sess);
  test_many_head_groups(stream);
  test_two_streams(sess, stream);
  test_kernel_paths(stream);
  test_launch_edges(stream);
  test_contracts(stream);
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr,
                 "[FAIL] test_dflash2_attn_sm75: %d failed checks\n",
                 g_failures);
    return 1;
  }
  std::printf("[PASS] test_dflash2_attn_sm75\n");
  return 0;
}
