// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — FP16 decode GEMM of 2..8 tokens (SM70 real silicon): check and benchmark.
//
// onecat_gemm_fp16 over the FP16 projections of the models (Qwen4-35B-A3B, DeepSeek-V4.1,
// GLM-5.3, Qwen3.8-27B, a dense layer) at M = 2..8 rows: every call is judged against a double
// precision host reference (half an FP16 ulp of every result for FP16 output, the FP32
// accumulation for FP32 output), and timed as a CUDA graph of calls over rotating copies of the
// weights (the weight stream, not the L2, is what the decode GEMM costs).
//
//   bench_fp16_dense_tc [device] check   the error against FP64 of every call; exit code 1 on a miss
//   bench_fp16_dense_tc [device] bench   the same, and microseconds per call
//
// The route of a call is the library's, so running the binary with another build of the library in
// the loader path (LD_LIBRARY_PATH) times that build's route for the same calls.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CU(expr)                                                         \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,      \
                   #expr, cudaGetErrorString(_e));                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

constexpr int kRounds = 6;
constexpr int kReplays = 15;
constexpr int kCallsPerGraph = 84;
// The reference of a call costs M * N * K double products; large calls are checked on every
// `stride`-th column.
constexpr double kReferenceProducts = 2e8;
// FP32 accumulation over K products on top of the half-ulp rounding of the output.
constexpr double kAccumulationMargin = 2.0;

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  // Uniform in [-1, 1).
  float uniform() { return static_cast<float>(next() >> 40) / 8388608.0f - 1.0f; }
};

template <class T>
T* device_copy(const std::vector<T>& host) {
  T* d = nullptr;
  CHECK_CU(cudaMalloc(&d, host.size() * sizeof(T)));
  CHECK_CU(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  // A copy from pageable memory returns once the data is staged; the DMA into `d` may still be
  // running while the call under test launches on its own stream.
  CHECK_CU(cudaDeviceSynchronize());
  return d;
}

// One call of the library; `slot` picks the weight copy.
using Enqueue = std::function<void(cudaStream_t, int slot)>;

struct Case {
  std::string name;
  int slots = 1;
  Enqueue enqueue;
  std::function<std::string()> verify;  // reads the output of slot 0; empty text = in bound
  std::function<void()> clear_output;
  bool in_bound = true;
};

cudaGraphExec_t capture(cudaStream_t s, const Enqueue& e, int slots) {
  CHECK_CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < kCallsPerGraph; ++i) e(s, i % slots);
  cudaGraph_t graph = nullptr;
  CHECK_CU(cudaStreamEndCapture(s, &graph));
  cudaGraphExec_t exec = nullptr;
  CHECK_CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CHECK_CU(cudaGraphDestroy(graph));
  return exec;
}

double replay_us(cudaStream_t s, cudaGraphExec_t exec) {
  cudaEvent_t a, b;
  CHECK_CU(cudaEventCreate(&a));
  CHECK_CU(cudaEventCreate(&b));
  CHECK_CU(cudaEventRecord(a, s));
  CHECK_CU(cudaGraphLaunch(exec, s));
  CHECK_CU(cudaEventRecord(b, s));
  CHECK_CU(cudaEventSynchronize(b));
  float ms = 0;
  CHECK_CU(cudaEventElapsedTime(&ms, a, b));
  CHECK_CU(cudaEventDestroy(a));
  CHECK_CU(cudaEventDestroy(b));
  return 1000.0 * ms / kCallsPerGraph;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Median per-call time.
double time_call(cudaStream_t s, const Case& c) {
  cudaGraphExec_t exec = capture(s, c.enqueue, c.slots);
  replay_us(s, exec);
  std::vector<double> rounds;
  for (int round = 0; round < kRounds; ++round) {
    std::vector<double> reps;
    for (int r = 0; r < kReplays; ++r) reps.push_back(replay_us(s, exec));
    rounds.push_back(median(reps));
  }
  CHECK_CU(cudaGraphExecDestroy(exec));
  return median(rounds);
}

struct Shape {
  const char* name;
  int n, k;
  bool out_fp32;
  float alpha;
  // The descriptor's accumulate_fp32: the callers set it; its default (false) must not cost
  // accuracy either (the old cuBLAS route then accumulated in FP16).
  bool accumulate_fp32 = true;
};

// Shapes of the callers of onecat_gemm_fp16 (model configs): Qwen4-35B-A3B (hidden 2048, 256
// experts, 32 value heads) router, gated-delta b+a and shared expert down projection;
// DeepSeek-V4.1 (hidden 4096) router and compressor; GLM-5.3 KDA gate branches and DSA indexer;
// Qwen3.8-27B b+a; plain dense layers that bound where the route may be used.
const Shape kShapes[] = {
    {"qwen4 router", 256, 2048, true, 1.0f},
    {"qwen4 b+a", 64, 2048, false, 1.0f},
    {"qwen4 shared down", 2048, 512, false, 0.5f},
    {"dsv4.1 router", 256, 4096, true, 1.0f},
    {"dsv4.1 compressor", 512, 4096, false, 1.0f},
    {"dsv4.1 compressor wide", 512, 5120, false, 1.0f},
    {"glm router", 288, 4096, true, 1.0f},
    {"glm kda bfg_a", 320, 4096, false, 1.0f},
    {"glm kda f_b/g_b", 8192, 128, false, 1.0f},
    {"glm indexer wq_b", 4096, 2048, false, 1.0f},
    {"glm indexer wk/gate", 128, 4096, false, 1.0f},
    {"27b b+a", 96, 5120, false, 1.0f},
    {"dense small", 2048, 2048, false, 1.0f},
    {"dense mlp", 11008, 4096, false, 1.0f},
    {"narrow N 288, K 1536", 288, 1536, false, 1.0f},
    {"N 1001 (not a multiple of 8), K 1536", 1001, 1536, false, 1.0f},
    {"glm kda bfg_a, accumulate_fp32 off", 320, 4096, false, 1.0f, false},
    {"dsv4.1 router, accumulate_fp32 off", 256, 4096, true, 1.0f, false},
};

constexpr int kRows[] = {2, 3, 4, 5, 6, 7, 8};

Case build_case(OnecatSession session, OnecatStream stream, const Shape& sh, int m) {
  const size_t weight_elems = static_cast<size_t>(sh.n) * sh.k;
  // The weights of a shape are shared by its cases: one host copy and the rotating device copies.
  struct ShapeWeights {
    std::vector<__half> host;
    std::vector<__half*> device;
  };
  static std::map<std::pair<int, int>, ShapeWeights> weights_of_shape;
  ShapeWeights& shared = weights_of_shape[{sh.n, sh.k}];
  const int slots = std::max<int>(2, static_cast<int>(40'000'000 / (weight_elems * 2) + 1));
  if (shared.host.empty()) {
    Rng weight_rng{0xFEEDull * (static_cast<uint64_t>(sh.n) + 3) + static_cast<uint64_t>(sh.k) * 7};
    const float w_amp = 1.7f / std::sqrt(static_cast<float>(sh.k));
    shared.host.resize(weight_elems);
    for (auto& v : shared.host) v = __float2half(w_amp * weight_rng.uniform());
    for (int i = 0; i < slots; ++i) shared.device.push_back(device_copy(shared.host));
  }
  const std::vector<__half>& w = shared.host;
  const std::vector<__half*>& d_w = shared.device;
  Rng rng{0xBEEFull * (static_cast<uint64_t>(sh.k) + 5) + static_cast<uint64_t>(m)};
  std::vector<__half> x(static_cast<size_t>(m) * sh.k);
  for (auto& v : x) v = __float2half(rng.uniform());
  auto* d_x = device_copy(x);
  const size_t out_elems = static_cast<size_t>(m) * sh.n;
  const size_t out_bytes = out_elems * (sh.out_fp32 ? sizeof(float) : sizeof(__half));
  void* d_out = nullptr;
  CHECK_CU(cudaMalloc(&d_out, out_bytes));

  Case c;
  c.name = std::string(sh.name) + " M=" + std::to_string(m) + " N=" + std::to_string(sh.n) +
           " K=" + std::to_string(sh.k) + (sh.out_fp32 ? " f32" : "");
  c.slots = slots;
  const bool out_fp32 = sh.out_fp32;
  c.enqueue = [=, &d_w](cudaStream_t, int slot) {
    OnecatGemmFp16Desc d{};
    d.a = d_x;
    d.b = d_w[slot];
    d.c = d_out;
    d.m = m;
    d.n = sh.n;
    d.k = sh.k;
    d.alpha = sh.alpha;
    d.beta = 0.0f;
    d.out_fp32 = out_fp32;
    d.accumulate_fp32 = sh.accumulate_fp32;
    CHECK_OK(onecat_gemm_fp16(session, &d, stream));
  };
  c.clear_output = [=] {
    CHECK_CU(cudaMemset(d_out, 0xFF, out_bytes));
    // A memset on the default stream may still be pending when the call under test launches on
    // its own non-blocking stream; it could then overwrite the result.
    CHECK_CU(cudaDeviceSynchronize());
  };
  c.verify = [=, &w, x = std::move(x)]() -> std::string {
    std::vector<uint8_t> out(out_bytes);
    CHECK_CU(cudaMemcpy(out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
    const int stride =
        std::max(1, static_cast<int>(static_cast<double>(out_elems) * sh.k / kReferenceProducts));
    std::vector<double> ref(out_elems, 0.0);
    double sum_squares = 0;
    size_t checked = 0;
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < sh.n; col += stride) {
        double acc = 0;
        for (int p = 0; p < sh.k; ++p) {
          acc += static_cast<double>(__half2float(w[static_cast<size_t>(col) * sh.k + p])) *
                 __half2float(x[static_cast<size_t>(row) * sh.k + p]);
        }
        const size_t at = static_cast<size_t>(row) * sh.n + col;
        ref[at] = acc * sh.alpha;
        sum_squares += ref[at] * ref[at];
        ++checked;
      }
    }
    const double rms = std::sqrt(sum_squares / static_cast<double>(checked));
    double worst = 0;
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < sh.n; col += stride) {
        const size_t i = static_cast<size_t>(row) * sh.n + col;
        const double got = out_fp32 ? reinterpret_cast<const float*>(out.data())[i]
                                    : __half2float(reinterpret_cast<const __half*>(out.data())[i]);
        // FP16 output: half an ulp (2^-11 relative) of the result; FP32 output: the FP32
        // accumulation of K products.
        const double bound = out_fp32 ? 2e-6 * rms * std::sqrt(static_cast<double>(sh.k)) / 8.0
                                      : 4.9e-4 * std::fabs(ref[i]) + 1e-5 * rms;
        const double error = std::fabs(got - ref[i]);
        // An element the call never wrote (NaN) counts as an unbounded error.
        worst = std::isnan(error) ? HUGE_VAL : std::max(worst, error / bound);
      }
    }
    char text[96];
    std::snprintf(text, sizeof text, "worst error %6.2f of the bound against FP64%s", worst,
                  worst <= kAccumulationMargin ? "" : "  FAILED");
    return text;
  };
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const bool bench = argc > 2 && std::strcmp(argv[2], "bench") == 0;
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  std::printf("Device %d: %s (sm_%d%d); %s; us per call, lower is better\n", device, info.name,
              info.sm_major, info.sm_minor, bench ? "bench" : "check");
  CHECK_CU(cudaSetDevice(device));
  OnecatSession session = nullptr;
  CHECK_OK(onecat_session_create(device, &session));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(session, 0, &stream));
  // The library enqueues on its own stream; the graphs capture that one.
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  bool ok = true;
  for (const Shape& sh : kShapes) {
    for (const int m : kRows) {
      const Case c = build_case(session, stream, sh, m);
      c.clear_output();
      c.enqueue(cu, 0);
      CHECK_CU(cudaDeviceSynchronize());
      const std::string verdict = c.verify();
      ok &= verdict.find("FAILED") == std::string::npos;
      if (bench) {
        std::printf("%-44s %8.2f us  %s\n", c.name.c_str(), time_call(cu, c), verdict.c_str());
      } else {
        std::printf("%-44s %s\n", c.name.c_str(), verdict.c_str());
      }
      std::fflush(stdout);
    }
  }
  std::printf(ok ? "RESULT ok\n" : "RESULT FAILED\n");
  return ok ? 0 : 1;
}
