// SPDX-License-Identifier: Apache-2.0
// Benchmark and bit comparison of the DFlash2 SwiGLU (onecat_spec_silu_mul_sm70). Arms per shape:
//   old      the previous general kernel with one CTA per row, unchanged in
//            dflash2_silu_reference.cuh (the bit reference and the speed to beat),
//   chunked  the two-launch chunk path, forced,
//   new      the library entry, which picks the variant for the shape and the device.
// Per shape and arm: differing output bits and row-scale bits against old, then 5 rounds in which
// every arm runs once (one CUDA graph of 100 launches each, mean per launch), median of the rounds.
//
// Usage: bench_dflash2_silu_mul [device index]                  the shape list below
//        bench_dflash2_silu_mul [device index] sweep            every variant on a rows x n_cols grid
//        bench_dflash2_silu_mul [device index] sweep-unaligned  the same with unaligned buffers
//                                (the measurement behind the thresholds in dflash2_silu_dispatch.hpp)

#include "dflash2_silu_reference.cuh"
#include "kernels/norm_quant/dflash2_silu_dispatch.hpp"
#include "onecat/ops_norm_quant.h"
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
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK_CU(expr)                                                         \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,      \
                   #expr, cudaGetErrorString(_e));                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

using onecat::sm70::SiluMulVariant;
using onecat::sm70::silu_variant_name;

constexpr int kLaunches = 100;
constexpr int kRounds = 5;

// One implementation under test: the reference, the library entry, or one forced variant.
struct Arm {
  enum Kind { kOld, kAuto, kForced } kind;
  SiluMulVariant variant;  // kForced only
};

struct Shape {
  const char* name;
  int rows, n_cols;
  int misalign_halves;  // 0: aligned buffers (vec8 path where n_cols <= 2048)
};

struct Buffers {
  const half* gate_up;
  half* out;
  float* scales;
  void* scratch;
  size_t scratch_bytes;
};

OnecatStatus launch(const Arm& arm, const Shape& s, const Buffers& b, OnecatStream stream) {
  switch (arm.kind) {
    case Arm::kOld:
      return dflash2_silu_reference::launch(b.gate_up, b.out, b.scales, s.rows, s.n_cols, 32.0f,
                                            stream);
    case Arm::kAuto:
      return onecat_spec_silu_mul_sm70(b.gate_up, b.out, b.scales, b.scratch, b.scratch_bytes,
                                       s.rows, s.n_cols, 32.0f, stream);
    case Arm::kForced:
      return onecat::sm70::dflash2_silu_mul_launch(arm.variant, b.gate_up, b.out, b.scales,
                                                   b.scratch, s.rows, s.n_cols, 32.0f, stream);
  }
  return ONECAT_ERR_INVALID_ARG;
}

double graph_time_us(const Arm& arm, const Shape& s, const Buffers& b, OnecatStream stream,
                     cudaStream_t cu_stream) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK_CU(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < kLaunches; ++i) {
    if (launch(arm, s, b, stream) != ONECAT_OK) {
      std::fprintf(stderr, "[FAIL] silu_mul %s: %s\n", s.name, onecat_last_error());
      std::exit(1);
    }
  }
  CHECK_CU(cudaStreamEndCapture(cu_stream, &graph));
  CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
  CHECK_CU(cudaGraphLaunch(exec, cu_stream));  // warm-up
  CHECK_CU(cudaStreamSynchronize(cu_stream));
  cudaEvent_t e0, e1;
  CHECK_CU(cudaEventCreate(&e0));
  CHECK_CU(cudaEventCreate(&e1));
  CHECK_CU(cudaEventRecord(e0, cu_stream));
  CHECK_CU(cudaGraphLaunch(exec, cu_stream));
  CHECK_CU(cudaEventRecord(e1, cu_stream));
  CHECK_CU(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CHECK_CU(cudaEventElapsedTime(&ms, e0, e1));
  CHECK_CU(cudaEventDestroy(e0));
  CHECK_CU(cudaEventDestroy(e1));
  CHECK_CU(cudaGraphExecDestroy(exec));
  CHECK_CU(cudaGraphDestroy(graph));
  return ms * 1000.0 / kLaunches;
}

// Input, one output and scale buffer per arm, and the scratch of one shape.
struct ShapeData {
  Shape shape;
  half* d_in = nullptr;
  half* in_ptr = nullptr;
  size_t out_halves = 0;
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
  std::vector<half*> outs;
  std::vector<float*> scales;

  ShapeData(const Shape& s, int arms, std::mt19937& rng) : shape(s) {
    std::normal_distribution<float> dist(0.0f, 0.6f);
    const size_t gu_halves = static_cast<size_t>(s.rows) * 2 * s.n_cols;
    std::vector<half> h(gu_halves);
    for (size_t i = 0; i < gu_halves; ++i) {
      float v = dist(rng);
      if (i % 977 == 0) v *= 40.0f;  // outliers: row scale > 1
      h[i] = __float2half(v);
    }
    CHECK_CU(cudaMalloc(&d_in, (gu_halves + 8) * sizeof(half)));
    in_ptr = d_in + s.misalign_halves;
    CHECK_CU(cudaMemcpy(in_ptr, h.data(), gu_halves * sizeof(half), cudaMemcpyHostToDevice));
    out_halves = static_cast<size_t>(s.rows) * s.n_cols;
    for (int a = 0; a < arms; ++a) {
      half* o = nullptr;
      float* sc = nullptr;
      CHECK_CU(cudaMalloc(&o, out_halves * sizeof(half)));
      CHECK_CU(cudaMalloc(&sc, s.rows * sizeof(float)));
      outs.push_back(o);
      scales.push_back(sc);
    }
    scratch_bytes = onecat_spec_silu_mul_scratch_bytes(s.rows, s.n_cols);
    CHECK_CU(cudaMalloc(&scratch, scratch_bytes));
    // The uploads run on the legacy default stream; the benchmark stream does not wait for it.
    CHECK_CU(cudaDeviceSynchronize());
  }
  ~ShapeData() {
    CHECK_CU(cudaFree(d_in));
    for (half* o : outs) CHECK_CU(cudaFree(o));
    for (float* sc : scales) CHECK_CU(cudaFree(sc));
    CHECK_CU(cudaFree(scratch));
  }
  Buffers buffers(int arm) const {
    return Buffers{in_ptr, outs[arm], scales[arm], scratch, scratch_bytes};
  }
  // Differing bits of arm `arm` (output halves + row scales) against arm 0, the reference.
  int bits_against_reference(int arm) const {
    std::vector<uint16_t> o_ref(out_halves), o(out_halves);
    std::vector<float> s_ref(shape.rows), sc(shape.rows);
    CHECK_CU(cudaMemcpy(o_ref.data(), outs[0], out_halves * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(o.data(), outs[arm], out_halves * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(s_ref.data(), scales[0], shape.rows * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(sc.data(), scales[arm], shape.rows * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (size_t i = 0; i < out_halves; ++i) bad += (o_ref[i] != o[i]);
    for (int r = 0; r < shape.rows; ++r) bad += (std::memcmp(&s_ref[r], &sc[r], 4) != 0);
    return bad;
  }
};

// Median per arm over kRounds rounds in which every arm runs once; also fills the output of every
// arm (the first, untimed launch of graph_time_us) for the bit comparison.
std::vector<double> time_arms(const std::vector<Arm>& arms, const ShapeData& d,
                              OnecatStream stream, cudaStream_t cu_stream) {
  std::vector<std::vector<double>> t(arms.size());
  for (size_t a = 0; a < arms.size(); ++a) {
    graph_time_us(arms[a], d.shape, d.buffers(static_cast<int>(a)), stream, cu_stream);
  }
  for (int r = 0; r < kRounds; ++r) {
    for (size_t a = 0; a < arms.size(); ++a) {
      t[a].push_back(
          graph_time_us(arms[a], d.shape, d.buffers(static_cast<int>(a)), stream, cu_stream));
    }
  }
  std::vector<double> median;
  for (auto& v : t) {
    std::sort(v.begin(), v.end());
    median.push_back(v[kRounds / 2]);
  }
  return median;
}

constexpr Shape kShapes[] = {
    {"12288 cols 7 rows", 7, 12288, 0},
    {"12288 cols 8 rows", 8, 12288, 0},
    {"12288 cols 16 rows", 16, 12288, 0},
    {"12288 cols 64 rows", 64, 12288, 0},
    {"12288 cols 256 rows", 256, 12288, 0},
    {"4096 unaligned 8 rows", 8, 4096, 1},
    {"2000 unaligned 8 rows", 8, 2000, 1},
    {"Qwen 512 vec8 8 rows", 8, 512, 0},
    {"Qwen 2048 vec8 16 rows", 16, 2048, 0},
    // Beyond the former limits of the global scratch (1024 rows, 16384 columns); 40000 columns
    // are 40 chunks, more than one warp of the row reduction, and wider than shared memory holds.
    {"17408 cols 24 rows", 24, 17408, 0},
    {"40000 cols 8 rows", 8, 40000, 0},
    {"4096 cols 2048 rows", 2048, 4096, 0},
};

int run_shape_list(OnecatStream stream, cudaStream_t cu_stream, int sm_count) {
  std::mt19937 rng(20261218);
  const std::vector<Arm> arms = {{Arm::kOld, SiluMulVariant::kVec8},
                                 {Arm::kForced, SiluMulVariant::kChunked},
                                 {Arm::kAuto, SiluMulVariant::kVec8}};
  int mismatches_total = 0;
  std::printf("%-26s %-16s | %-8s %-8s | %-9s %-9s %-9s | %-9s %-9s\n", "shape", "variant",
              "bits chk", "bits new", "old us", "chunk us", "new us", "new/old", "new/chunk");
  for (const Shape& s : kShapes) {
    ShapeData d(s, static_cast<int>(arms.size()), rng);
    const std::vector<double> us = time_arms(arms, d, stream, cu_stream);
    const int bad_chunk = d.bits_against_reference(1);
    const int bad_new = d.bits_against_reference(2);
    mismatches_total += bad_chunk + bad_new;
    const bool aligned = onecat::sm70::silu_vec8_aligned(d.in_ptr, d.outs[2], s.n_cols);
    const SiluMulVariant picked =
        onecat::sm70::select_silu_mul_variant(s.rows, s.n_cols, sm_count, aligned);
    std::printf("%-26s %-16s | %-8d %-8d | %-9.2f %-9.2f %-9.2f | %+7.1f %% %+7.1f %%\n", s.name,
                silu_variant_name(picked), bad_chunk, bad_new, us[0], us[1], us[2],
                (us[2] / us[0] - 1.0) * 100.0, (us[2] / us[1] - 1.0) * 100.0);
  }
  std::printf("%s\n", mismatches_total == 0 ? "OK|bit-identical" : "FAIL|differing bits");
  return mismatches_total == 0 ? 0 : 1;
}

// `unaligned`: the buffers start one half past a 16 byte boundary (no vec8 variants).
int run_sweep(OnecatStream stream, cudaStream_t cu_stream, int sm_count, bool unaligned) {
  std::mt19937 rng(20261218);
  const SiluMulVariant all[] = {SiluMulVariant::kRowSharedVec8, SiluMulVariant::kRowReread,
                                SiluMulVariant::kChunked};
  const std::vector<int> cols_list = unaligned
                                         ? std::vector<int>{2056, 3000, 4096, 8192, 12288, 16384, 40000}
                                         : std::vector<int>{2056, 4096, 8192, 12288, 16384, 24544, 40000};
  const int rows_list[] = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048};
  int mismatches_total = 0;
  double worst_vs_old = -1e9, worst_vs_best = 0.0;
  std::printf("SM count %d, %s buffers. Times in us per launch (less is better), x = rows / SM count.\n",
              sm_count, unaligned ? "unaligned" : "aligned");
  std::printf("%-6s %-6s %-5s | %-8s", "cols", "rows", "x", "old");
  for (const SiluMulVariant v : all) std::printf(" %-16s", silu_variant_name(v));
  std::printf(" | %-16s %-16s %-8s %-8s\n", "best", "auto", "auto/old", "auto/best");
  for (const int n_cols : cols_list) {
    for (const int rows : rows_list) {
      const Shape s{"sweep", rows, n_cols, unaligned ? 1 : 0};
      // arms: old, the forced variants that can run the shape, auto.
      std::vector<Arm> arms = {{Arm::kOld, SiluMulVariant::kVec8}};
      for (const SiluMulVariant v : all) {
        if (onecat::sm70::silu_variant_applies(v, n_cols, !unaligned)) arms.push_back({Arm::kForced, v});
      }
      arms.push_back({Arm::kAuto, SiluMulVariant::kVec8});
      ShapeData d(s, static_cast<int>(arms.size()), rng);
      const std::vector<double> us = time_arms(arms, d, stream, cu_stream);
      for (size_t a = 1; a < arms.size(); ++a) mismatches_total += d.bits_against_reference(a);
      std::printf("%-6d %-6d %-5.2f | %-8.2f", n_cols, rows,
                  static_cast<double>(rows) / sm_count, us[0]);
      double best_us = 1e30;
      SiluMulVariant best = SiluMulVariant::kChunked;
      size_t next = 1;
      for (const SiluMulVariant v : all) {
        if (next + 1 < arms.size() && arms[next].variant == v) {
          std::printf(" %-10.2f", us[next]);
          if (us[next] < best_us) {
            best_us = us[next];
            best = v;
          }
          ++next;
        } else {
          std::printf(" %-16s", "-");
        }
      }
      const double auto_us = us.back();
      const SiluMulVariant picked = onecat::sm70::select_silu_mul_variant(
          rows, n_cols, sm_count, onecat::sm70::silu_vec8_aligned(d.in_ptr, d.outs[0], n_cols));
      const double vs_old = (auto_us / us[0] - 1.0) * 100.0;
      const double vs_best = (auto_us / best_us - 1.0) * 100.0;
      worst_vs_old = std::max(worst_vs_old, vs_old);
      worst_vs_best = std::max(worst_vs_best, vs_best);
      std::printf(" | %-16s %-16s %+7.1f%% %+7.1f%%\n", silu_variant_name(best), silu_variant_name(picked),
                  vs_old, vs_best);
    }
  }
  std::printf("worst auto vs old %+.1f %%, worst auto vs best variant %+.1f %%\n", worst_vs_old,
              worst_vs_best);
  std::printf("%s\n", mismatches_total == 0 ? "OK|bit-identical" : "FAIL|differing bits");
  return mismatches_total == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const std::string mode = argc > 2 ? argv[2] : "";

  int32_t device_count = 0;
  if (onecat_device_count(&device_count) != ONECAT_OK || device_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping bench_dflash2_silu_mul.\n");
    return 0;
  }
  OnecatDeviceInfo info{};
  if (onecat_device_query(device, &info) != ONECAT_OK) return 2;
  std::printf("Device %d: %s (sm_%d%d)\n", device, info.name, info.sm_major, info.sm_minor);
  CHECK_CU(cudaSetDevice(device));
  int32_t sm_count = 0;
  if (onecat::detail::device_sm_count(device, &sm_count) != ONECAT_OK) return 2;
  OnecatSession sess = nullptr;
  if (onecat_session_create(device, &sess) != ONECAT_OK) return 2;
  OnecatStream stream = nullptr;
  if (onecat_stream_create(sess, 0, &stream) != ONECAT_OK) return 2;
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (mode == "sweep" || mode == "sweep-unaligned") {
    return run_sweep(stream, cu_stream, sm_count, mode == "sweep-unaligned");
  }
  return run_shape_list(stream, cu_stream, sm_count);
}
