// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — route plan of the skinny NVFP4 MoE (SM70/SM75 real silicon).
//
// `moe_nvfp4_compact_plan_kernel` (one CTA, parallel over the experts) against the plan the
// library built before it (one thread walks all experts; copied below as the reference), for the
// route shapes of the models that configure the skinny NVFP4 path (Qwen4-35B-A3B: 256 experts,
// top-8; DeepSeek-V4.1: 384 experts, top-6 and 128 experts, top-3; GLM-5.3: 288 experts, top-8),
// uniform, skewed onto a few hot experts, and with ids outside the expert range. The group ids, the group offsets and the
// cursors must be identical; inside one group the selections are placed in the order of an atomic
// cursor, so their positions are compared sorted. The two-window layout of the grouped forward
// (first half of the groups at index 0, the rest from the middle of the capacity on) is compared
// against the same serial plan moved by the host, down to two windows with one group and with none.
// `test_skinny_moe_plan --bench` prints
// microseconds per call of both plans (CUDA graph of 100 calls).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/moe/skinny_moe_nvfp4_plan.cuh"

namespace {

#define CHECK_CU(expr)                                                                \
  do {                                                                                \
    const cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                          \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                   cudaGetErrorString(_e));                                           \
      std::exit(2);                                                                   \
    }                                                                                 \
  } while (0)

// The plan of the previous library, verbatim: thread 0 walks the experts.
__global__ __launch_bounds__(256, 2) void serial_plan_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S,
    int E, int max_groups) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < E; e += 256) counts[e] = 0;
  __syncthreads();
  for (int i = tid; i < S; i += 256) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
  }
  __syncthreads();
  if (tid == 0) {
    int grp = 0, off = 0;
    for (int e = 0; e < E; ++e) {
      const int c = counts[e];
      if (c > 0 && grp < max_groups) {
        gids[grp] = e;
        goff[grp] = off;
        counts[e] = off;
        off += c;
        ++grp;
      } else {
        counts[e] = -1;
      }
    }
    for (int g = grp; g <= max_groups; ++g) {
      goff[g] = off;
      if (g < max_groups) gids[g] = 0;
    }
  }
  __syncthreads();
  for (int i = tid; i < S; i += 256) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E && counts[e] >= 0) perm[atomicAdd(counts + e, 1)] = i;
  }
}

struct Case {
  const char* model;
  int tokens, experts, top_k;
  // "uniform", "skewed" (a few hot experts), "invalid" (some ids outside 0..E), "same" (every
  // selection the same expert), "none" (every id outside 0..E)
  const char* pattern;
};

const Case kCases[] = {
    {"qwen4", 1, 256, 8, "uniform"},    {"qwen4", 2, 256, 8, "uniform"},
    {"qwen4", 5, 256, 8, "uniform"},    {"qwen4", 8, 256, 8, "uniform"},
    {"qwen4", 64, 256, 8, "uniform"},   {"qwen4", 512, 256, 8, "uniform"},
    {"qwen4", 7, 256, 8, "skewed"},     {"qwen4", 7, 256, 8, "invalid"},
    {"dsv4.1", 1, 384, 6, "uniform"},   {"dsv4.1", 4, 384, 6, "uniform"},
    {"dsv4.1", 7, 384, 6, "uniform"},   {"dsv4.1", 64, 384, 6, "uniform"},
    {"dsv4.1", 7, 128, 3, "uniform"},   {"dsv4.1", 512, 128, 3, "skewed"},
    {"glm5.3", 7, 288, 8, "uniform"},   {"glm5.3", 8, 288, 8, "skewed"},
    {"odd", 7, 64, 8, "uniform"},       {"odd", 7, 600, 8, "uniform"},
    {"odd", 33, 1100, 4, "skewed"},     {"odd", 3, 31, 8, "skewed"},
    {"odd", 1, 31, 1, "uniform"},  // a capacity of one group: one window
    {"odd", 2, 31, 1, "same"},     // two windows, one group: the second window is empty
    {"odd", 4, 31, 2, "none"},     // two windows, no group
};

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
};

struct Plan {
  int32_t *counts = nullptr, *perm = nullptr, *gids = nullptr, *goff = nullptr;
  Plan(int S, int E, int max_groups) {
    CHECK_CU(cudaMalloc(&counts, E * sizeof(int32_t)));
    CHECK_CU(cudaMalloc(&perm, S * sizeof(int32_t)));
    CHECK_CU(cudaMalloc(&gids, max_groups * sizeof(int32_t)));
    CHECK_CU(cudaMalloc(&goff, (max_groups + 1) * sizeof(int32_t)));
    // A recognisable pattern: a plan that leaves an element unwritten must differ from the other.
    CHECK_CU(cudaMemset(counts, 0x55, E * sizeof(int32_t)));
    CHECK_CU(cudaMemset(perm, 0x55, S * sizeof(int32_t)));
    CHECK_CU(cudaMemset(gids, 0x55, max_groups * sizeof(int32_t)));
    CHECK_CU(cudaMemset(goff, 0x55, (max_groups + 1) * sizeof(int32_t)));
  }
  ~Plan() {
    cudaFree(counts);
    cudaFree(perm);
    cudaFree(gids);
    cudaFree(goff);
  }
};

// Counts, group ids and offsets as they are, the positions of every group sorted.
std::vector<int32_t> read_plan(const Plan& p, int S, int E, int max_groups) {
  std::vector<int32_t> perm(S), gids(max_groups), goff(max_groups + 1), counts(E);
  CHECK_CU(cudaMemcpy(perm.data(), p.perm, S * 4, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(gids.data(), p.gids, max_groups * 4, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(goff.data(), p.goff, (max_groups + 1) * 4, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(counts.data(), p.counts, E * 4, cudaMemcpyDeviceToHost));
  for (int g = 0; g < max_groups; ++g) {
    if (goff[g + 1] > goff[g] && goff[g + 1] <= S) {
      std::sort(perm.begin() + goff[g], perm.begin() + goff[g + 1]);
    }
  }
  std::vector<int32_t> all;
  for (const auto* v : {&perm, &gids, &goff, &counts}) all.insert(all.end(), v->begin(), v->end());
  return all;
}

// The plan `all` (read_plan layout) laid out as two windows: the first ceil(n / 2) groups stay at
// index 0, the others move to index `split_at` on, the groups between them are empty (offset =
// where the second window starts, the total when the second window is empty) and the tail ends at
// the total.
std::vector<int32_t> split_windows(const std::vector<int32_t>& all, int S, int E, int max_groups,
                                   int split_at) {
  std::vector<int32_t> out = all;
  const auto gids = out.begin() + S;
  const auto goff = gids + max_groups;
  const auto counts = goff + (max_groups + 1);
  int n = 0;
  for (int e = 0; e < E; ++e) n += counts[e] >= 0;
  const int first = (n + 1) / 2;
  const int total = all[S + max_groups + n];
  const std::vector<int32_t> ids(all.begin() + S, all.begin() + S + n);
  const std::vector<int32_t> offsets(all.begin() + S + max_groups,
                                     all.begin() + S + max_groups + n);
  for (int g = first; g < max_groups; ++g) gids[g] = 0;
  const int second_begin = first < n ? offsets[first] : total;
  for (int g = first; g <= max_groups; ++g) goff[g] = g <= split_at ? second_begin : total;
  for (int i = first; i < n; ++i) {
    gids[split_at + i - first] = ids[i];
    goff[split_at + i - first] = offsets[i];
  }
  return out;
}

template <class Launch>
float microseconds(cudaStream_t stream, const Launch& launch) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK_CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < 100; ++i) launch(stream);
  CHECK_CU(cudaStreamEndCapture(stream, &graph));
  CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
  cudaEvent_t begin, end;
  CHECK_CU(cudaEventCreate(&begin));
  CHECK_CU(cudaEventCreate(&end));
  for (int i = 0; i < 5; ++i) CHECK_CU(cudaGraphLaunch(exec, stream));
  CHECK_CU(cudaStreamSynchronize(stream));
  std::vector<float> runs;
  for (int r = 0; r < 7; ++r) {
    CHECK_CU(cudaEventRecord(begin, stream));
    for (int i = 0; i < 10; ++i) CHECK_CU(cudaGraphLaunch(exec, stream));
    CHECK_CU(cudaEventRecord(end, stream));
    CHECK_CU(cudaStreamSynchronize(stream));
    float ms = 0;
    CHECK_CU(cudaEventElapsedTime(&ms, begin, end));
    runs.push_back(ms * 1000.0f / (10 * 100));  // us per call: 10 launches of 100 calls
  }
  std::sort(runs.begin(), runs.end());
  CHECK_CU(cudaGraphExecDestroy(exec));
  CHECK_CU(cudaGraphDestroy(graph));
  return runs[runs.size() / 2];
}

bool run_case(cudaStream_t stream, const Case& c, bool bench) {
  const int S = c.tokens * c.top_k;
  const int E = c.experts;
  const int max_groups = std::min(E, S);
  Rng rng{0xA5A5ull * (1 + static_cast<uint64_t>(S)) + static_cast<uint64_t>(E)};
  std::vector<int32_t> ids(S);
  const bool skewed = std::strcmp(c.pattern, "skewed") == 0;
  const bool invalid = std::strcmp(c.pattern, "invalid") == 0;
  const bool same = std::strcmp(c.pattern, "same") == 0;
  const bool none = std::strcmp(c.pattern, "none") == 0;
  for (int i = 0; i < S; ++i) {
    int32_t e = static_cast<int32_t>(rng.next() % static_cast<uint64_t>(E));
    if (skewed && (rng.next() & 1)) e = e % 5;
    if (invalid && (rng.next() % 5) == 0) e = (rng.next() & 1) ? -1 : E + 3;
    if (same) e = 7;
    if (none) e = (i & 1) ? -1 : E + 3;
    ids[i] = e;
  }
  int32_t* d_ids = nullptr;
  CHECK_CU(cudaMalloc(&d_ids, S * sizeof(int32_t)));
  CHECK_CU(cudaMemcpy(d_ids, ids.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice));
  Plan serial(S, E, max_groups), parallel(S, E, max_groups), windows(S, E, max_groups);
  const auto run_serial = [&](cudaStream_t s) {
    serial_plan_kernel<<<1, 256, 0, s>>>(d_ids, serial.counts, serial.perm, serial.gids,
                                         serial.goff, S, E, max_groups);
  };
  // Without a split the plan is the plan of the serial kernel.
  const auto run_parallel = [&](cudaStream_t s) {
    onecat::sm70::skinny_moe_detail::moe_nvfp4_compact_plan_kernel<0><<<
        1, onecat::sm70::skinny_moe_detail::kPlanThreads, 0, s>>>(
        d_ids, parallel.counts, parallel.perm, parallel.gids, parallel.goff, S, E, max_groups,
        onecat::sm70::skinny_moe_detail::PlanLayout::kOneWindow);
  };
  // The split plan: every plan is laid out as two windows (one group: the second window is empty).
  // Where the second window starts is worked out here, not read from the kernel's header.
  const int split_at = (max_groups + 1) / 2;
  run_serial(stream);
  run_parallel(stream);
  onecat::sm70::skinny_moe_detail::moe_nvfp4_compact_plan_kernel<0><<<
      1, onecat::sm70::skinny_moe_detail::kPlanThreads, 0, stream>>>(
      d_ids, windows.counts, windows.perm, windows.gids, windows.goff, S, E, max_groups,
      onecat::sm70::skinny_moe_detail::PlanLayout::kTwoWindows);
  CHECK_CU(cudaStreamSynchronize(stream));
  const std::vector<int32_t> reference = read_plan(serial, S, E, max_groups);
  const bool unsplit_ok = reference == read_plan(parallel, S, E, max_groups);
  const bool split_ok = split_windows(reference, S, E, max_groups, split_at) ==
                        read_plan(windows, S, E, max_groups);
  const bool ok = unsplit_ok && split_ok;
  if (bench) {
    std::printf("%-7s %-8s M=%-3d E=%-4d top-%d  serial %6.2f us  parallel %6.2f us  %s\n",
                c.model, c.pattern, c.tokens, E, c.top_k, microseconds(stream, run_serial),
                microseconds(stream, run_parallel), ok ? "identical" : "DIFFERENT");
  } else {
    std::printf("%-7s %-8s M=%-3d E=%-4d top-%d  %s\n", c.model, c.pattern, c.tokens, E, c.top_k,
                ok ? "identical to the serial plan" : "DIFFERENT from the serial plan");
  }
  CHECK_CU(cudaFree(d_ids));
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  cudaDeviceProp prop{};
  CHECK_CU(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device 0: %s (SM%d%d)\n", prop.name, prop.major, prop.minor);
  cudaStream_t stream;
  CHECK_CU(cudaStreamCreate(&stream));
  int failures = 0;
  for (const Case& c : kCases) failures += run_case(stream, c, bench) ? 0 : 1;
  if (failures != 0) {
    std::fprintf(stderr, "test_skinny_moe_plan: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_skinny_moe_plan: PASS\n");
  return 0;
}
