// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Benchmark: all-reduce of a host-mapped pair on the SM kernels (A) and on the
// copy path (B), arms in the order A B B A per size in one process.
// Usage: bench_copy_allreduce fp16|fp32 [iterations] [bytes...]; run with ONECAT_DISABLE_NVLINK=1
// on a pair that has peer access, so the group is host-mapped. Time per call: from a host
// rendezvous of the rank threads to the end of the stream synchronisation, the slower rank, median
// over the calls (microseconds, less is better).
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kRanks = 2;
constexpr int kWarmup = 5;

bool ok(OnecatStatus st, const char* what) {
  if (st == ONECAT_OK) return true;
  std::fprintf(stderr, "%s failed: %s\n", what, onecat_last_error());
  return false;
}

// Median over `iterations` calls of the slower rank, in microseconds; negative on failure.
double run_arm(OnecatComm (&comm)[kRanks], OnecatStream (&stream)[kRanks], void* (&buf)[kRanks],
               size_t count, OnecatDtype dtype, bool copy_path, int iterations) {
  for (int32_t r = 0; r < kRanks; ++r) {
    if (!ok(onecat_comm_set_copy_path(comm[r], copy_path), "onecat_comm_set_copy_path")) return -1;
  }
  std::vector<double> rank_us[kRanks];
  std::barrier sync(kRanks);
  bool failed = false;
  std::vector<std::thread> threads;
  for (int32_t r = 0; r < kRanks; ++r) {
    threads.emplace_back([&, r]() {
      for (int it = 0; it < kWarmup + iterations; ++it) {
        sync.arrive_and_wait();
        const auto t0 = std::chrono::steady_clock::now();
        const bool good =
            ok(onecat_comm_all_reduce(comm[r], buf[r], buf[r], count, dtype, stream[r]),
               "onecat_comm_all_reduce") &&
            ok(onecat_stream_sync(stream[r]), "onecat_stream_sync");
        const auto t1 = std::chrono::steady_clock::now();
        if (!good) failed = true;
        if (it >= kWarmup) {
          rank_us[r].push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
      }
    });
  }
  for (auto& t : threads) t.join();
  if (failed) return -1;
  std::vector<double> slower(static_cast<size_t>(iterations));
  for (size_t i = 0; i < slower.size(); ++i) slower[i] = std::max(rank_us[0][i], rank_us[1][i]);
  std::sort(slower.begin(), slower.end());
  return slower[slower.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || (std::strcmp(argv[1], "fp16") != 0 && std::strcmp(argv[1], "fp32") != 0)) {
    std::fprintf(stderr, "usage: %s fp16|fp32 [iterations] [bytes...]\n", argv[0]);
    return 2;
  }
  const bool fp16 = std::strcmp(argv[1], "fp16") == 0;
  const OnecatDtype dtype = fp16 ? ONECAT_DTYPE_FP16 : ONECAT_DTYPE_FP32;
  const size_t elem = fp16 ? 2u : 4u;
  const int iterations = argc > 2 ? std::atoi(argv[2]) : 30;
  std::vector<size_t> sizes;
  for (int i = 3; i < argc; ++i) sizes.push_back(static_cast<size_t>(std::strtoull(argv[i], nullptr, 10)));
  if (sizes.empty()) {
    sizes = {4096u, 65536u, 262144u, 1048576u, 2097152u, 4194304u, 8388608u,
             16777216u, 20971520u, 33554432u, 67108864u};
  }
  int32_t dev_count = 0;
  if (!ok(onecat_device_count(&dev_count), "onecat_device_count") || dev_count < kRanks) return 1;
  OnecatSession sess[kRanks] = {};
  OnecatComm comm[kRanks] = {};
  OnecatStream stream[kRanks] = {};
  void* buf[kRanks] = {};
  const size_t max_bytes = *std::max_element(sizes.begin(), sizes.end());
  for (int32_t r = 0; r < kRanks; ++r) {
    OnecatDeviceInfo info = {};
    if (!ok(onecat_device_query(r, &info), "onecat_device_query") ||
        !ok(onecat_session_create(r, &sess[r]), "onecat_session_create") ||
        !ok(onecat_vram_alloc(sess[r], max_bytes, &buf[r]), "onecat_vram_alloc") ||
        !ok(onecat_memset_async(buf[r], 0, max_bytes, onecat_session_compute_stream(sess[r])),
            "onecat_memset_async")) {
      return 1;
    }
    stream[r] = onecat_session_compute_stream(sess[r]);
    std::printf("rank %d: device %d %s sm_%d%d\n", r, r, info.name, info.sm_major, info.sm_minor);
  }
  if (!ok(onecat_comm_create_local_p2p(sess, kRanks, comm), "onecat_comm_create_local_p2p")) return 1;
  std::printf("iterations %d per arm, %d warm-up, %s, time per call in us (less is better)\n",
              iterations, kWarmup, fp16 ? "FP16" : "FP32");
  std::printf("%10s %10s %10s %10s %10s %10s %10s %8s\n", "bytes", "A1 kern", "B1 copy", "B2 copy",
              "A2 kern", "A mean", "B mean", "B/A");
  for (const size_t bytes : sizes) {
    const size_t count = bytes / elem;
    const double a1 = run_arm(comm, stream, buf, count, dtype, false, iterations);
    const double b1 = run_arm(comm, stream, buf, count, dtype, true, iterations);
    const double b2 = run_arm(comm, stream, buf, count, dtype, true, iterations);
    const double a2 = run_arm(comm, stream, buf, count, dtype, false, iterations);
    if (a1 < 0 || b1 < 0 || b2 < 0 || a2 < 0) return 1;
    const double a = (a1 + a2) / 2.0;
    const double b = (b1 + b2) / 2.0;
    std::printf("%10zu %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %8.3f\n", bytes, a1, b1, b2, a2, a,
                b, b / a);
    std::fflush(stdout);
  }
  for (int32_t r = 0; r < kRanks; ++r) onecat_comm_destroy(comm[r]);
  for (int32_t r = 0; r < kRanks; ++r) {
    onecat_vram_free(sess[r], buf[r]);
    onecat_session_destroy(sess[r]);
  }
  return 0;
}
