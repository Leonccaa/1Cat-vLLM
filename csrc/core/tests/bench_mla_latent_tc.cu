// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Measurement (no correctness gate): latent MLA attention over the INT8
// cache, the entry (split-K tensor-core kernel up to 8 tokens) against the
// scalar kernel (`mla_attn_scalar.cuh`, with its split-K path) and against the
// tensor-core kernel without split (`mla_latent_int8_tc*`), on the shapes of an
// MLA with latent 512 and top-k width 2051. Top-k lists follow the indexer:
// every visible position below 2048, beyond that 512 random pools of 4 tokens
// plus the tail after the last complete pool (independent per token: no L2 reuse
// between neighbouring tokens, the pessimistic case).
// Times: CUDA graph per kernel, three rounds a b b a, ms per call. Tables: batches of
// 64 heads; 1 to 8 tokens for 8 to 96 heads and lists from 100 keys on (the entry
// against both kernels without its split); the scalar kernel without its split-K
// (no workspace, or more tokens than it splits); on Volta one against two head groups per CTA
// around the grid size of one wave.
//
// Usage: bench_mla_latent_tc <device>                   all tables
//        bench_mla_latent_tc <device> quick            16 shapes, 32 and 64 heads
//        bench_mla_latent_tc <device> T context heads  one call of the entry
//                                                       (for ncu)

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/attention/mla_attn_scalar.cuh"
#include "kernels/attention/mla_latent_int8_tc.cuh"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kDim = 512;
constexpr int kBlock = 16;
constexpr int kTopk = 2051;
constexpr int kPool = 4;
constexpr int kIndexTopk = 2048;
constexpr float kScale = 0.0625f;
constexpr size_t kWorkspaceBytes = 64u << 20;

#define CHECK_CU(expr)                                                        \
  do {                                                                        \
    const cudaError_t e_ = (expr);                                            \
    if (e_ != cudaSuccess) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d %s: %s\n", __FILE__, __LINE__, #expr, \
                   cudaGetErrorString(e_));                                   \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

#define CHECK_OK(expr)                                                        \
  do {                                                                        \
    const OnecatStatus st_ = (expr);                                          \
    if (st_ != ONECAT_OK) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(st_), onecat_last_error());        \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

template <typename T>
T* to_device(const std::vector<T>& host) {
  T* dev = nullptr;
  CHECK_CU(cudaMalloc(&dev, host.size() * sizeof(T)));
  CHECK_CU(cudaMemcpy(dev, host.data(), host.size() * sizeof(T),
                      cudaMemcpyHostToDevice));
  return dev;
}

// The indexer's row for a token at `pos`: visible positions, or 512 pools of
// four plus the tail after the last complete pool; -1 fills the width.
void topk_row(std::mt19937& rng, int pos, int32_t* row) {
  int n = 0;
  if (pos + 1 <= kIndexTopk) {
    for (int p = 0; p <= pos; ++p) row[n++] = p;
  } else {
    const int pools = (pos + 1) / kPool;
    std::vector<int> pick;
    std::vector<char> taken(pools, 0);
    std::uniform_int_distribution<int> any(0, pools - 1);
    while (static_cast<int>(pick.size()) < kIndexTopk / kPool) {
      const int p = any(rng);
      if (!taken[p]) {
        taken[p] = 1;
        pick.push_back(p);
      }
    }
    for (int p : pick)
      for (int i = 0; i < kPool; ++i) row[n++] = p * kPool + i;
    for (int p = pools * kPool; p <= pos; ++p) row[n++] = p;
  }
  for (; n < kTopk; ++n) row[n] = -1;
}

struct Case {
  int tokens;
  int context;
  int heads;
  int seqs;
  OnecatMlaLatentInt8Desc desc{};
  void* workspace = nullptr;
};

Case make_case(int tokens, int context, int heads, std::mt19937& rng) {
  Case c;
  c.tokens = tokens;
  c.context = context;
  c.heads = heads;
  c.seqs = std::max(1, tokens / context);
  const int per_seq = tokens / c.seqs;
  const int max_blocks = (context + kBlock - 1) / kBlock;
  const size_t rows = static_cast<size_t>(c.seqs) * max_blocks * kBlock;

  std::uniform_int_distribution<int> code(-127, 127);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<int8_t> cache(rows * kDim);
  for (auto& v : cache) v = static_cast<int8_t>(code(rng));
  std::vector<float> scales(rows * (kDim / 64));
  for (auto& v : scales) v = 0.01f + 0.01f * std::fabs(gauss(rng));
  // Logical block b of sequence s lives in physical block (s + 1) * mb - 1 - b.
  std::vector<int32_t> table(static_cast<size_t>(c.seqs) * max_blocks);
  for (int s = 0; s < c.seqs; ++s)
    for (int b = 0; b < max_blocks; ++b)
      table[static_cast<size_t>(s) * max_blocks + b] = (s + 1) * max_blocks - 1 - b;
  std::vector<int32_t> seq(tokens), pos(tokens),
      topk(static_cast<size_t>(tokens) * kTopk);
  for (int t = 0; t < tokens; ++t) {
    seq[t] = t / per_seq;
    pos[t] = context - per_seq + t % per_seq;
    topk_row(rng, pos[t], topk.data() + static_cast<size_t>(t) * kTopk);
  }
  std::vector<__half> q(static_cast<size_t>(tokens) * heads * kDim);
  for (auto& v : q) v = __float2half_rn(gauss(rng));

  OnecatMlaLatentInt8Desc& d = c.desc;
  d.q_fp16 = to_device(q);
  d.comp_cache_i8 = to_device(cache);
  d.comp_scales_fp32 = to_device(scales);
  d.block_table = to_device(table);
  d.token_to_seq = to_device(seq);
  d.positions = to_device(pos);
  d.topk_indices = to_device(topk);
  CHECK_CU(cudaMalloc(&d.out_fp16, q.size() * sizeof(__half)));
  CHECK_CU(cudaMalloc(&c.workspace, kWorkspaceBytes));
  d.workspace = c.workspace;
  d.workspace_bytes = kWorkspaceBytes;
  d.num_tokens = tokens;
  d.num_q_heads = heads;
  d.head_dim = kDim;
  d.max_blocks_per_seq = max_blocks;
  d.block_size = kBlock;
  d.topk = kTopk;
  d.softmax_scale = kScale;
  return c;
}

void free_case(Case& c) {
  const OnecatMlaLatentInt8Desc& d = c.desc;
  const void* const buffers[] = {d.q_fp16,      d.comp_cache_i8, d.comp_scales_fp32,
                                 d.block_table, d.token_to_seq,  d.positions,
                                 d.topk_indices, d.out_fp16,     c.workspace};
  for (const void* p : buffers) CHECK_CU(cudaFree(const_cast<void*>(p)));
}

// The scalar kernel; without the workspace it cannot split a token's key list.
OnecatStatus run_scalar(const Case& c, cudaStream_t stream, bool with_workspace) {
  const OnecatMlaLatentInt8Desc& d = c.desc;
  const ScalarAttnLaunch launch{static_cast<const __half*>(d.q_fp16), nullptr,
                                d.comp_cache_i8, d.comp_scales_fp32,
                                d.block_table, d.token_to_seq, d.positions,
                                d.topk_indices, nullptr,
                                static_cast<__half*>(d.out_fp16),
                                with_workspace ? d.workspace : nullptr,
                                d.workspace_bytes, d.num_tokens, d.num_q_heads,
                                d.max_blocks_per_seq, d.block_size, 1, 0, d.topk,
                                d.softmax_scale};
  return v41_mla_scalar_launch<true>(launch, stream);
}

OnecatStatus run_tc(const Case& c, cudaStream_t stream, int device) {
  return onecat::mla_detail::mla_latent_int8_tc_launch(
      onecat::mla_detail::make_latent_tc_args(c.desc), device, stream);
}

// Graph of `calls` launches; mean ms per call over `replays` replays.
template <typename Launch>
float time_graph(cudaStream_t stream, int calls, int replays, Launch launch) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK_CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < calls; ++i) CHECK_OK(launch());
  CHECK_CU(cudaStreamEndCapture(stream, &graph));
  CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
  CHECK_CU(cudaGraphLaunch(exec, stream));  // warm-up
  cudaEvent_t start, end;
  CHECK_CU(cudaEventCreate(&start));
  CHECK_CU(cudaEventCreate(&end));
  CHECK_CU(cudaEventRecord(start, stream));
  for (int r = 0; r < replays; ++r) CHECK_CU(cudaGraphLaunch(exec, stream));
  CHECK_CU(cudaEventRecord(end, stream));
  CHECK_CU(cudaEventSynchronize(end));
  float ms = 0.0f;
  CHECK_CU(cudaEventElapsedTime(&ms, start, end));
  CHECK_CU(cudaEventDestroy(start));
  CHECK_CU(cudaEventDestroy(end));
  CHECK_CU(cudaGraphExecDestroy(exec));
  CHECK_CU(cudaGraphDestroy(graph));
  return ms / static_cast<float>(calls * replays);
}

std::vector<float> read_out(const Case& c, cudaStream_t stream) {
  std::vector<__half> h(static_cast<size_t>(c.tokens) * c.heads * kDim);
  CHECK_CU(cudaStreamSynchronize(stream));
  CHECK_CU(cudaMemcpy(h.data(), c.desc.out_fp16, h.size() * sizeof(__half),
                      cudaMemcpyDeviceToHost));
  std::vector<float> f(h.size());
  for (size_t i = 0; i < h.size(); ++i) f[i] = __half2float(h[i]);
  return f;
}

double rel_rms(const std::vector<float>& got, const std::vector<float>& want) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    err += (got[i] - want[i]) * double(got[i] - want[i]);
    norm += want[i] * double(want[i]);
  }
  return std::sqrt(err / norm);
}

// One row: kernel `a` against kernel `b` on one case, rounds a b b a.
template <typename LaunchA, typename LaunchB>
void measure(int tokens, int context, int heads, cudaStream_t stream, std::mt19937& rng,
             const char* name_a, LaunchA run_a, const char* name_b, LaunchB run_b) {
  Case c = make_case(tokens, context, heads, rng);
  CHECK_OK(run_a(c));
  const auto a_out = read_out(c, stream);
  CHECK_OK(run_b(c));
  const double diff = rel_rms(read_out(c, stream), a_out);
  const int calls = std::max(1, 1024 / tokens);
  const int replays = 3;
  const auto time_a = [&] {
    return time_graph(stream, calls, replays, [&] { return run_a(c); });
  };
  const auto time_b = [&] {
    return time_graph(stream, calls, replays, [&] { return run_b(c); });
  };
  std::vector<float> a_ms, b_ms;
  for (int round = 0; round < 3; ++round) {
    a_ms.push_back(time_a());
    b_ms.push_back(time_b());
    b_ms.push_back(time_b());
    a_ms.push_back(time_a());
  }
  std::printf("H=%2d T=%5d ctx=%6d | %s ms:", heads, tokens, context, name_a);
  for (float v : a_ms) std::printf(" %8.4f", v);
  std::printf(" | %s ms:", name_b);
  for (float v : b_ms) std::printf(" %8.4f", v);
  std::sort(a_ms.begin(), a_ms.end());
  std::sort(b_ms.begin(), b_ms.end());
  std::printf(" | median %s %8.4f %s %8.4f x%.3f | rel diff %.2e\n", name_a, a_ms[3],
              name_b, b_ms[3], a_ms[3] / b_ms[3], diff);
  std::fflush(stdout);
  free_case(c);
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc == 3 && std::string(argv[2]) == "quick";
  if (argc != 2 && argc != 5 && !quick) {
    std::fprintf(stderr, "usage: %s <device> [quick | T context heads]\n", argv[0]);
    return 2;
  }
  const int device = std::atoi(argv[1]);
  CHECK_CU(cudaSetDevice(device));
  OnecatSession session = nullptr;
  CHECK_OK(onecat_session_create(device, &session));
  const OnecatStream entry_stream = onecat_session_compute_stream(session);
  const cudaStream_t stream = onecat::detail::unwrap_stream(entry_stream);
#if defined(ONECAT_TARGET_SM75)
  const char* const kernel = "sm75";
#else
  const char* const kernel = "sm70";
#endif
  cudaDeviceProp prop;
  CHECK_CU(cudaGetDeviceProperties(&prop, device));
  std::mt19937 rng(20261218u);
  const auto scalar = [&](const Case& c) { return run_scalar(c, stream, true); };
  const auto unsplit = [&](const Case& c) { return run_scalar(c, stream, false); };
  const auto tc = [&](const Case& c) { return run_tc(c, stream, device); };
  const auto entry = [&](const Case& c) {
    return onecat_attn_mla_latent_int8(session, &c.desc, entry_stream);
  };
  if (argc == 5) {
    Case c = make_case(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), rng);
    CHECK_OK(entry(c));
    CHECK_CU(cudaStreamSynchronize(stream));
    free_case(c);
    onecat_session_destroy(session);
    return 0;
  }
  std::printf("device %d: %s, %d SMs (%s kernel), top-k %d\n", device, prop.name,
              prop.multiProcessorCount, kernel, kTopk);
  if (quick) {
    // The shapes of GLM-5.3-Flash: 64 heads, 32 per rank at TP 2.
    std::printf("== quick: decode and batches, context 32768\n");
    for (int heads : {32, 64}) {
      for (int tokens : {1, 2, 3, 4, 8, 16, 256, 1024}) {
        measure(tokens, 32768, heads, stream, rng, "scalar", scalar, "entry", entry);
      }
    }
    onecat_session_destroy(session);
    return 0;
  }
  std::printf("== batches, 64 heads\n");
  for (int context : {2048, 32768, 131072}) {
    for (int tokens : {16, 32, 64, 256, 1024, 4096}) {
      measure(tokens, context, 64, stream, rng, "scalar", scalar, "tc", tc);
    }
  }
  std::printf("== 1 to 8 tokens: the entry against the kernels without its split\n");
  for (int heads : {8, 16, 24, 32, 48, 64, 96}) {
    for (int context : {100, 512, 2048, 32768, 131072}) {
      for (int tokens = 1; tokens <= onecat::mla_detail::kTcSplitMaxTokens; ++tokens) {
        measure(tokens, context, heads, stream, rng, "scalar", scalar, "entry", entry);
        measure(tokens, context, heads, stream, rng, "tc", tc, "entry", entry);
      }
    }
  }
  std::printf("== the scalar kernel without split-K: no workspace (1 to 8 tokens), "
              "9 to 16 tokens\n");
  for (int heads : {8, 16, 32, 64}) {
    for (int context : {2048, 32768, 131072}) {
      for (int tokens : {1, 2, 4, 8}) {
        measure(tokens, context, heads, stream, rng, "scalar", unsplit, "tc", tc);
      }
      for (int tokens : {9, 12, 16}) {
        measure(tokens, context, heads, stream, rng, "scalar", scalar, "tc", tc);
      }
    }
  }
#if !defined(ONECAT_TARGET_SM75)
  // The grid of one head group per CTA is tokens * ceil(heads / 16) CTAs.
  std::printf("== Volta: one against two head groups per CTA\n");
  const auto groups = [&](int n) {
    return [&, n](const Case& c) {
      return onecat::mla_detail::mla_latent_int8_tc_launch_groups(
          onecat::mla_detail::make_latent_tc_args(c.desc), n, device, stream);
    };
  };
  for (int context : {2048, 32768}) {
    for (int tokens : {2, 4, 8, 12, 16, 18, 19, 20, 21, 22, 24, 32, 40}) {
      measure(tokens, context, 64, stream, rng, "one", groups(1), "two", groups(2));
    }
    for (int tokens : {4, 8, 16, 24, 32, 36, 38, 39, 40, 41, 42, 48, 64, 80}) {
      measure(tokens, context, 32, stream, rng, "one", groups(1), "two", groups(2));
    }
  }
#endif
  onecat_session_destroy(session);
  return 0;
}
