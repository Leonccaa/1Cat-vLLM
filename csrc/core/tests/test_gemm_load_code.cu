// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// After onecat_gemm_fp16_load_code no FP16 product waits for another GPU any
// more. One GPU runs a kernel that spins, as in an exchange whose peer has not
// come yet, and the other one goes through a grid of shapes. With
// CUDA_MODULE_LOADING=EAGER, as in the engine, a product that makes cuBLAS load
// code comes back only when the spinning kernel has ended. With an argument the
// code is not loaded first (then the test fails). Needs two GPUs.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

#define OK(x)                                                 \
  do {                                                        \
    if (cudaError_t e = (x); e != cudaSuccess) {              \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(e));                    \
      std::_Exit(2);                                          \
    }                                                         \
  } while (0)
#define ST(x)                                                 \
  do {                                                        \
    if ((x) != ONECAT_OK) {                                   \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   onecat_last_error());                      \
      std::_Exit(2);                                          \
    }                                                         \
  } while (0)

double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Ends by itself after about four seconds.
__global__ void spin_kernel(const volatile int* go) {
  const long long t = clock64();
  while (*go == 0 && clock64() - t < 6000000000LL) {
  }
}

}  // namespace

int main(int argc, char**) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  int gpus = 0;
  OK(cudaGetDeviceCount(&gpus));
  if (gpus < 2) {
    std::puts("SKIPPED: needs two GPUs");
    return 0;
  }
  OnecatSession sess[2] = {};
  for (int r = 0; r < 2; ++r) ST(onecat_session_create(r, &sess[r]));
  const OnecatStream here = onecat_session_compute_stream(sess[0]);
  const cudaStream_t there =
      onecat::detail::unwrap_stream(onecat_session_compute_stream(sess[1]));
  constexpr size_t kIn = size_t{128} << 20, kOut = size_t{128} << 20;
  void *in = nullptr, *out = nullptr;
  ST(onecat_vram_alloc(sess[0], kIn, &in));
  ST(onecat_vram_alloc(sess[0], kOut, &out));
  OK(cudaSetDevice(0));
  OK(cudaMemset(in, 0, kIn));
  if (argc < 2) {
    const auto t = Clock::now();
    ST(onecat_gemm_fp16_load_code(sess[0], here));
    std::printf("     the code was loaded in %.0f ms\n", ms_since(t));
  }
  int* go = nullptr;
  OK(cudaHostAlloc(&go, sizeof(int),
                   cudaHostAllocMapped | cudaHostAllocPortable));
  *go = 0;
  OK(cudaSetDevice(1));
  spin_kernel<<<1, 1, 0, there>>>(go);
  OK(cudaGetLastError());
  OK(cudaSetDevice(0));

  int calls = 0, failures = 0;
  double longest = 0.0;
  const auto began = Clock::now();
  // The output of a product and the precision of its sums.
  enum class Form { kFp32Out, kFp16Out, kFp16Sums };
  const auto product = [&](int m, int n, int k, Form form) {
    OnecatGemmFp16Desc d{};
    d.a = in;
    d.b = in;
    d.c = out;
    d.m = m;
    d.n = n;
    d.k = k;
    d.alpha = 1.0f;
    d.accumulate_fp32 = form != Form::kFp16Sums;
    d.out_fp32 = form == Form::kFp32Out;
    // The queue holds 1,021 calls: the next one waits for this GPU's own work,
    // not for the other one.
    if (++calls % 200 == 0) ST(onecat_stream_sync(here));
    const auto t = Clock::now();
    ST(onecat_gemm_fp16(sess[0], &d, here));
    const double took = ms_since(t);
    longest = took > longest ? took : longest;
    if (took > 300.0) {
      constexpr const char* kNames[] = {" to FP32", "", " with FP16 sums"};
      std::fprintf(stderr, "[FAIL] %d x %d x %d%s came back after %.0f ms\n", m,
                   n, k, kNames[static_cast<int>(form)], took);
      ++failures;
    }
  };
  // Shapes like those of the models with an FP32 output (two have a smaller k
  // to fit the buffers), ahead of the grid, which does not have them: {m, n, k}.
  constexpr int kModelShapes[][3] = {{4096, 512, 5120}, {100, 512, 5120},
                                     {70000, 1, 512},   {9, 129280, 256},
                                     {9, 768, 4096},    {100, 4096, 16}};
  for (const auto& s : kModelShapes)
    product(s[0], s[1], s[2], Form::kFp32Out);
  // The weight projection of the GLM indexer asks for FP16 sums: {m, n, k}.
  constexpr int kFp16SumShapes[][3] = {
      {4096, 32, 6144}, {100, 32, 6144}, {17, 32, 6144}, {9, 32, 6144}};
  for (const auto& s : kFp16SumShapes)
    product(s[0], s[1], s[2], Form::kFp16Sums);
  for (int kind = 0; kind < 12 * 3; ++kind) {
    constexpr int kWidths[] = {2048, 4096, 64,   128,  320,  640,
                               1024, 1280, 2560, 5120, 6656, 10240};
    const int k = kWidths[kind / 3];
    const Form form = static_cast<Form>(kind % 3);
    for (int n :
         {256, 2048, 8, 16, 32, 64, 128, 320, 640, 1024, 2560, 5120, 8192}) {
      for (int m : {4096, 9, 16, 17, 33, 65, 100, 200, 513, 1025, 3000}) {
        const size_t rows = static_cast<size_t>(m),
                     cols = static_cast<size_t>(n);
        if (rows * k * 2 > kIn || cols * k * 2 > kIn || rows * n * 4 > kOut)
          continue;
        product(m, n, k, form);
      }
    }
  }
  const double whole = ms_since(began);
  const bool still = cudaStreamQuery(there) == cudaErrorNotReady;
  *const_cast<volatile int*>(go) = 1;
  OK(cudaStreamSynchronize(there));
  if (failures == 0 && !still) {
    std::fprintf(stderr,
                 "[FAIL] the other GPU did not spin until the end (%.0f ms)\n",
                 whole);
    ++failures;
  }
  ST(onecat_stream_sync(here));
  OK(cudaFreeHost(go));
  onecat_vram_free(sess[0], in);
  onecat_vram_free(sess[0], out);
  for (int r = 0; r < 2; ++r) onecat_session_destroy(sess[r]);
  std::printf(
      "%s %d products in %.0f ms beside a GPU that spins, the longest call "
      "%.1f ms\n",
      failures ? "FAIL" : "ok  ", calls, whole, longest);
  std::puts(failures ? "FAILED" : "ALL PASSED");
  return failures ? 1 : 0;
}
