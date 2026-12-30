// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 8-GPU NVSwitch TP=8 direct-out bulk RS-AG and MoE route-sum AR test

#include "onecat/comm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA err %d (%s) at %s:%d\n", int(e), cudaGetErrorString(e), __FILE__, __LINE__); std::exit(1); } } while (0)
#define CHECK_OC(x) do { OnecatStatus s = (x); if (s != ONECAT_OK) { std::fprintf(stderr, "Onecat err %d at %s:%d\n", int(s), __FILE__, __LINE__); std::exit(1); } } while (0)

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 8) {
    std::printf("SKIP: need 8 GPUs, have %d\n", ndev);
    return 77;
  }
  OnecatSession sess[8];
  OnecatStream st[8];
  for (int r = 0; r < 8; ++r) {
    CHECK_OC(onecat_session_create(r, &sess[r]));
    st[r] = onecat_session_comm_stream(sess[r]);
  }
  OnecatComm comm[8];
  CHECK_OC(onecat_comm_create_local_p2p(sess, 8, comm));
  if (onecat_comm_transport(comm[0]) != ONECAT_COMM_TRANSPORT_NVLINK_MESH) {
    std::printf("SKIP: TP8 direct-out NVSwitch test requires NVLINK_MESH transport (got %d)\n",
                int(onecat_comm_transport(comm[0])));
    for (int r = 0; r < 8; ++r) {
      onecat_comm_destroy(comm[r]);
      onecat_session_destroy(sess[r]);
    }
    return 77;
  }

  // 1. Test TP8 Bulk FP32 AllReduce (M=2048, H=5120 -> 10,485,760 floats = 40 MiB)
  {
    const size_t N = 2048u * 5120u;
    std::vector<float> h_in[8];
    void* d_in[8];
    void* d_out[8];
    for (int r = 0; r < 8; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      h_in[r].resize(N);
      for (size_t i = 0; i < N; ++i) {
        h_in[r][i] = float(((int((i * 131u + r * 17u) % 251u)) - 125)) * 0.03125f;
      }
      CHECK_OC(onecat_vram_alloc(sess[r], N * sizeof(float), &d_in[r]));
      CHECK_OC(onecat_vram_alloc(sess[r], N * sizeof(float), &d_out[r]));
      CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), N * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemset(d_out[r], 0, N * sizeof(float)));
      CHECK_CUDA(cudaDeviceSynchronize());
    }
    auto run_ar = [&]() {
      std::thread th[8];
      for (int r = 0; r < 8; ++r) {
        th[r] = std::thread([&, r]() {
          CHECK_CUDA(cudaSetDevice(r));
          CHECK_OC(onecat_comm_all_reduce(comm[r], d_in[r], d_out[r], N, ONECAT_DTYPE_FP32, st[r]));
          CHECK_OC(onecat_stream_sync(st[r]));
        });
      }
      for (int r = 0; r < 8; ++r) th[r].join();
    };
    run_ar(); // warmup + verify
    std::vector<float> h_out(N);
    size_t mismatches = 0;
    for (int r = 0; r < 8; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out[r], N * sizeof(float), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < N; i += 97) {
        float ref = 0.0f;
        for (int p = 0; p < 8; ++p) ref += h_in[p][i];
        uint32_t a, b;
        std::memcpy(&a, &h_out[i], 4);
        std::memcpy(&b, &ref, 4);
        if (a != b) ++mismatches;
      }
    }
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    const int iters = 10;
    CHECK_CUDA(cudaEventRecord(e0, 0));
    for (int it = 0; it < iters; ++it) run_ar();
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(e1, 0));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    std::printf("[PASS=%d] TP8 Bulk FP32 AR (40 MiB): mismatches=%zu avg=%.3f ms\n",
                mismatches == 0 ? 1 : 0, mismatches, ms / iters);
    if (mismatches != 0) return 1;
    for (int r = 0; r < 8; ++r) {
      onecat_vram_free(sess[r], d_in[r]);
      onecat_vram_free(sess[r], d_out[r]);
    }
  }

  // 2. Test TP8 MoE Route-Sum FP32 AllReduce (including masked -1 inv_perm,
  //    inv_perm == nullptr, shared == nullptr, uneven M, and top_k != 6)
  auto run_moe_case = [&](const char* label, int32_t M, int32_t H, int32_t K,
                          bool use_inv_perm, bool mask_neg1, bool use_shared,
                          int bench_iters) -> int {
    std::vector<__half> h_down[8], h_sh[8];
    std::vector<int32_t> h_inv;
    if (use_inv_perm) {
      h_inv.resize(size_t(M) * K);
      for (int32_t i = 0; i < M * K; ++i) h_inv[i] = (i * 7 + 3) % (M * K);
      if (mask_neg1) {
        for (int32_t t = 0; t < M; ++t) {
          for (int32_t k = 0; k < K; ++k) {
            if (t == 0 || (t == M - 1 && (k & 1) == 0) || ((t + k) % 7 == 0)) {
              h_inv[size_t(t) * K + k] = -1;
            }
          }
        }
      }
    }
    void* d_down[8] = {};
    void* d_sh[8] = {};
    void* d_inv[8] = {};
    void* d_out[8] = {};
    for (int r = 0; r < 8; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      h_down[r].resize(size_t(M) * K * H);
      for (size_t i = 0; i < h_down[r].size(); ++i)
        h_down[r][i] = __float2half(float(((int((i * 29u + r * 13u) % 63u)) - 31)) * 0.0625f);
      CHECK_OC(onecat_vram_alloc(sess[r], h_down[r].size() * 2, &d_down[r]));
      CHECK_CUDA(cudaMemcpy(d_down[r], h_down[r].data(), h_down[r].size() * 2, cudaMemcpyHostToDevice));
      if (use_shared) {
        h_sh[r].resize(size_t(M) * H);
        for (size_t i = 0; i < h_sh[r].size(); ++i)
          h_sh[r][i] = __float2half(float(((int((i * 19u + r * 7u) % 63u)) - 31)) * 0.0625f);
        CHECK_OC(onecat_vram_alloc(sess[r], h_sh[r].size() * 2, &d_sh[r]));
        CHECK_CUDA(cudaMemcpy(d_sh[r], h_sh[r].data(), h_sh[r].size() * 2, cudaMemcpyHostToDevice));
      }
      if (use_inv_perm) {
        CHECK_OC(onecat_vram_alloc(sess[r], h_inv.size() * 4, &d_inv[r]));
        CHECK_CUDA(cudaMemcpy(d_inv[r], h_inv.data(), h_inv.size() * 4, cudaMemcpyHostToDevice));
      }
      CHECK_OC(onecat_vram_alloc(sess[r], size_t(M) * H * 4, &d_out[r]));
      CHECK_CUDA(cudaMemset(d_out[r], 0x5A, size_t(M) * H * 4));
      CHECK_CUDA(cudaDeviceSynchronize());
    }
    auto run_moe = [&]() {
      std::thread th[8];
      for (int r = 0; r < 8; ++r) {
        th[r] = std::thread([&, r]() {
          CHECK_CUDA(cudaSetDevice(r));
          CHECK_OC(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm[r], d_down[r],
              use_inv_perm ? static_cast<const int32_t*>(d_inv[r]) : nullptr,
              use_shared ? d_sh[r] : nullptr, static_cast<float*>(d_out[r]), M,
              H, K, st[r]));
          CHECK_OC(onecat_stream_sync(st[r]));
        });
      }
      for (int r = 0; r < 8; ++r) th[r].join();
    };
    run_moe();
    std::vector<float> h_out(size_t(M) * H);
    size_t mismatches = 0;
    const int32_t t_step = (M > 64) ? 17 : 1;
    for (int r = 0; r < 8; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out[r], size_t(M) * H * 4, cudaMemcpyDeviceToHost));
      auto check_tok = [&](int32_t t) {
        for (int32_t c = 0; c < H; c += 131) {
          float ref = 0.0f;
          for (int p = 0; p < 8; ++p) {
            float loc = 0.0f;
            for (int k = 0; k < K; ++k) {
              int32_t sid = use_inv_perm ? h_inv[size_t(t) * K + k]
                                         : (t * K + k);
              if (sid >= 0) {
                loc += __half2float(h_down[p][size_t(sid) * H + c]);
              }
            }
            if (use_shared) {
              loc += __half2float(h_sh[p][size_t(t) * H + c]);
            }
            ref += loc;
          }
          uint32_t a, b;
          std::memcpy(&a, &h_out[size_t(t) * H + c], 4);
          std::memcpy(&b, &ref, 4);
          if (a != b) ++mismatches;
        }
      };
      for (int32_t t = 0; t < M; t += t_step) check_tok(t);
      if (M > 1) check_tok(M - 1);
    }
    float avg_ms = 0.0f;
    if (bench_iters > 0) {
      cudaEvent_t e0, e1;
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaEventCreate(&e0));
      CHECK_CUDA(cudaEventCreate(&e1));
      CHECK_CUDA(cudaEventRecord(e0, 0));
      for (int it = 0; it < bench_iters; ++it) run_moe();
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaEventRecord(e1, 0));
      CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0;
      CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      avg_ms = ms / bench_iters;
      CHECK_CUDA(cudaEventDestroy(e0));
      CHECK_CUDA(cudaEventDestroy(e1));
    }
    std::printf("[PASS=%d] %s (M=%d H=%d K=%d inv=%d neg1=%d sh=%d): mismatches=%zu avg=%.3f ms\n",
                mismatches == 0 ? 1 : 0, label, M, H, K, use_inv_perm ? 1 : 0,
                mask_neg1 ? 1 : 0, use_shared ? 1 : 0, mismatches, avg_ms);
    for (int r = 0; r < 8; ++r) {
      onecat_vram_free(sess[r], d_down[r]);
      if (use_shared) onecat_vram_free(sess[r], d_sh[r]);
      if (use_inv_perm) onecat_vram_free(sess[r], d_inv[r]);
      onecat_vram_free(sess[r], d_out[r]);
    }
    return mismatches == 0 ? 0 : 1;
  };

  if (run_moe_case("TP8 MoE Route-Sum FP32 AR", 2048, 5120, 6, true, false, true, 10) != 0) return 1;
  if (run_moe_case("TP8 MoE masked -1 K=6 uneven M", 2053, 5120, 6, true, true, true, 0) != 0) return 1;
  if (run_moe_case("TP8 MoE null inv_perm & null shared K=6", 515, 5120, 6, false, false, false, 0) != 0) return 1;
  if (run_moe_case("TP8 MoE masked -1 K=4 uneven M", 517, 5120, 4, true, true, true, 0) != 0) return 1;
  if (run_moe_case("TP8 MoE null inv_perm & null shared K=8", 259, 5120, 8, false, false, false, 0) != 0) return 1;

  for (int r = 0; r < 8; ++r) {
    onecat_comm_destroy(comm[r]);
    onecat_session_destroy(sess[r]);
  }
  return 0;
}
