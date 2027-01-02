// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_copy_spans_async: two arenas hold random bytes, and after a call every
// byte of both is what copying span by span leaves, inside the spans and beside
// them. Spans of many sizes, some not in whole 16-byte words or beginning
// beside one, more of them than one launch takes, launched directly and
// replayed from a graph. With a number as argument it also prints how long the
// saved window of a model with 44 window layers takes both ways.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {

#define REQUIRE(cond, ...)                                      \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("[FAIL] line %d: ", __LINE__);                \
      std::printf(__VA_ARGS__);                                 \
      std::printf(" (last_error='%s')\n", onecat_last_error()); \
      return false;                                             \
    }                                                           \
  } while (0)

struct Spans {
  std::vector<size_t> src, dst, bytes;
};

// Spans one after the other in both arenas, with gaps between them; the target
// runs backwards, so that no span lands where its neighbour does.
Spans lay_out(const std::vector<size_t>& sizes, size_t* arena) {
  Spans s;
  size_t at = 64;
  for (size_t i = 0; i < sizes.size(); ++i) {
    s.src.push_back(at + (i % 11 == 7 ? 8 : 0));  // beside a word
    s.bytes.push_back(sizes[i]);
    at += (sizes[i] + 8 + 15) / 16 * 16 + 16 * (i % 5);
  }
  *arena = at + 64;
  for (size_t i = 0; i < sizes.size(); ++i) {
    const size_t whole = (sizes[i] + 15) / 16 * 16;
    s.dst.push_back((*arena - s.src[i] - whole) / 16 * 16);
  }
  return s;
}

bool same(const char* name, const std::vector<char>& want, const char* dev) {
  std::vector<char> got(want.size());
  REQUIRE(cudaMemcpy(got.data(), dev, got.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess,
          "download");
  size_t at = 0;
  while (at < got.size() && got[at] == want[at]) ++at;
  REQUIRE(at == got.size(), "byte %zu of %zu of the %s is wrong", at,
          got.size(), name);
  return true;
}

bool run(OnecatStream stream, const std::vector<size_t>& sizes, bool recorded) {
  size_t size = 0;
  const Spans s = lay_out(sizes, &size);
  std::mt19937_64 rng(size);
  std::vector<char> from(size), to(size);
  for (size_t b = 0; b + 8 <= size; b += 8) {
    const uint64_t v = rng(), w = rng();
    std::memcpy(&from[b], &v, 8);
    std::memcpy(&to[b], &w, 8);
  }
  char *dfrom = nullptr, *dto = nullptr;
  REQUIRE(cudaMalloc(&dfrom, size) == cudaSuccess &&
              cudaMalloc(&dto, size) == cudaSuccess,
          "no memory");
  REQUIRE(cudaMemcpy(dfrom, from.data(), size, cudaMemcpyHostToDevice) ==
                  cudaSuccess &&
              cudaMemcpy(dto, to.data(), size, cudaMemcpyHostToDevice) ==
                  cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess,  // The last piece too.
          "upload");
  std::vector<const void*> src;
  std::vector<void*> dst;
  for (size_t i = 0; i < sizes.size(); ++i) {
    src.push_back(dfrom + s.src[i]);
    dst.push_back(dto + s.dst[i]);
  }
  const auto call = [&] {
    return onecat_copy_spans_async(dst.data(), src.data(), s.bytes.data(),
                                   static_cast<int32_t>(src.size()), stream);
  };
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  if (recorded) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    REQUIRE(
        cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal) == cudaSuccess,
        "capture");
    REQUIRE(call() == ONECAT_OK, "recording");
    REQUIRE(cudaStreamEndCapture(cs, &graph) == cudaSuccess, "end of capture");
    REQUIRE(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "graph");
    REQUIRE(cudaGraphLaunch(exec, cs) == cudaSuccess, "replay");
    REQUIRE(cudaStreamSynchronize(cs) == cudaSuccess, "replay");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  } else {
    REQUIRE(call() == ONECAT_OK, "the call");
    REQUIRE(cudaStreamSynchronize(cs) == cudaSuccess, "the copy");
  }
  for (size_t i = 0; i < sizes.size(); ++i) {
    std::memcpy(&to[s.dst[i]], &from[s.src[i]], sizes[i]);
  }
  const bool ok = same("source", from, dfrom) && same("target", to, dto);
  cudaFree(dfrom);
  cudaFree(dto);
  return ok;
}

// 88 spans of 294912 bytes and 88 of 9216, as a window of 2,048 tokens in INT8.
bool time_window(OnecatStream stream) {
  constexpr int kSpans = 176;
  constexpr size_t kRoom = 294912;
  char *a = nullptr, *b = nullptr;
  REQUIRE(cudaMalloc(&a, kSpans * kRoom) == cudaSuccess &&
              cudaMalloc(&b, kSpans * kRoom) == cudaSuccess,
          "no memory");
  std::vector<const void*> src;
  std::vector<void*> dst;
  std::vector<size_t> bytes;
  for (int i = 0; i < kSpans; ++i) {
    src.push_back(a + i * kRoom);
    dst.push_back(b + i * kRoom);
    bytes.push_back(i % 2 ? 9216 : kRoom);
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  for (int way = 0; way < 2; ++way) {
    double best_call = 1e9, best_all = 1e9;
    for (int rep = 0; rep < 50; ++rep) {
      REQUIRE(cudaStreamSynchronize(cs) == cudaSuccess, "before");
      const auto t0 = std::chrono::steady_clock::now();
      if (way == 0) {
        for (int i = 0; i < kSpans; ++i) {
          REQUIRE(onecat_memcpy_d2d_async(dst[i], src[i], bytes[i], stream) ==
                      ONECAT_OK,
                  "a copy");
        }
      } else {
        REQUIRE(onecat_copy_spans_async(dst.data(), src.data(), bytes.data(),
                                        kSpans, stream) == ONECAT_OK,
                "the call");
      }
      const auto t1 = std::chrono::steady_clock::now();
      REQUIRE(cudaStreamSynchronize(cs) == cudaSuccess, "after");
      const auto t2 = std::chrono::steady_clock::now();
      const auto us = [](auto d) {
        return std::chrono::duration<double, std::micro>(d).count();
      };
      best_call = std::min(best_call, us(t1 - t0));
      best_all = std::min(best_all, us(t2 - t0));
    }
    std::printf("%s: %.0f us to launch, %.0f us until done\n",
                way ? "one call     " : "span by span ", best_call, best_all);
  }
  cudaFree(a);
  cudaFree(b);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::printf("no GPU: %s\n", onecat_last_error());
    return 77;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  // Sizes around a word, around a piece of 32 KiB, none at all.
  const std::vector<size_t> few = {16, 48,   32768,  32784, 32752,   1000,
                                   0,  4096, 262144, 24,    1048576, 16};
  std::vector<size_t> many;
  for (int i = 0; i < 500; ++i) many.push_back(16 * (1 + i * 37 % 4500));
  bool ok = true;
  for (bool recorded : {false, true}) {
    ok &= run(stream, few, recorded);
    ok &= run(stream, many, recorded);
  }
  // Nothing to do, and what it does not take.
  ok &= onecat_copy_spans_async(nullptr, nullptr, nullptr, 0, stream) ==
        ONECAT_OK;
  void* none[1] = {nullptr};
  const void* from[1] = {nullptr};
  const size_t bytes[1] = {16};
  if (onecat_copy_spans_async(none, from, bytes, 1, stream) !=
          ONECAT_ERR_INVALID_ARG ||
      onecat_copy_spans_async(none, nullptr, bytes, 1, stream) !=
          ONECAT_ERR_INVALID_ARG) {
    std::printf("[FAIL] a call without an address went through\n");
    ok = false;
  }
  if (argc > 1) ok &= time_window(stream);
  std::printf("%s\n", ok ? "[PASS] every span is where it belongs"
                         : "[FAIL] test_copy_spans");
  onecat_session_destroy(sess);
  return ok ? 0 : 1;
}
