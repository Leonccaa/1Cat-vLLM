// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Bit-exact verification for `onecat_comm_p2p_moe_route_sum_allreduce_fp32`:
//   1. API validation & ONECAT_ERR_UNSUPPORTED fallback checks (single-GPU,
//      TP2, bad alignment, odd hidden_size).
//   2. TP4 full-mesh NVLink bit-for-bit FP32 equality against standalone
//      moe_qpn_route_sum_fp32 accumulation + `onecat_comm_all_reduce(..., FP32)`
//      across DeepSeek-V4.1-Flash prefill (M=4096, H=5120, top_k=6), uneven M
//      (M=4097, 1025, 1, 3), masked inv_perm (-1), null inv_perm / null shared,
//      and generic top_k != 6 (top_k=3, 8).
//   3. Multi-round late-rank skew stress, CUDA Graph capture/replay, and
//      cross-kernel `local_gen` interleaving with standard FP16/FP32 AllReduce.
//
// Needs 4 GPUs with full-mesh NVLink for the TP4 suite; exits 77 if unavailable
// after running validation checks.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

namespace {

#define REQUIRE(cond, fmt, ...)                                         \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "[FAIL] %s:%d: " fmt " (last_error='%s')\n", \
                   __FILE__, __LINE__ __VA_OPT__(, ) __VA_ARGS__,       \
                   onecat_last_error());                                \
      return false;                                                     \
    }                                                                   \
  } while (0)
#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK, "%s", #expr)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess, "%s", #expr)

struct TestCase {
  const char* name;
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t top_k;
  bool use_inv_perm;
  bool has_neg_slots;
  bool use_shared;
};

constexpr TestCase kCases[] = {
    {"dsv41_m4096_h5120_k6", 4096, 5120, 6, true, false, true},
    {"uneven_m4097_h5120_k6_neg", 4097, 5120, 6, true, true, true},
    {"two_chunk_m1025_null_inv_shared", 1025, 5120, 6, false, false, false},
    {"single_tok_m1_h5120_k6", 1, 5120, 6, true, false, true},
    {"tiny_m3_h20_k6_nonvec8", 3, 20, 6, true, true, true},
    {"generic_m515_h1024_k3_neg", 515, 1024, 3, true, true, true},
    {"generic_m127_h768_k8_null_inv", 127, 768, 8, false, false, true},
};

constexpr int32_t kMaxTokens = 4097;
constexpr int32_t kMaxHidden = 5120;
constexpr int32_t kMaxTopK = 8;
constexpr size_t kMaxDownElems =
    static_cast<size_t>(kMaxTokens) * 6u * kMaxHidden;
constexpr size_t kMaxOutElems = static_cast<size_t>(kMaxTokens) * kMaxHidden;

__device__ __half gen_half(size_t idx, int rank, int salt) {
  const uint32_t x =
      static_cast<uint32_t>((idx * 2654435761u) ^ (static_cast<uint32_t>(rank + 1) * 2246822519u) ^
                            (static_cast<uint32_t>(salt + 7) * 3266489917u));
  const int32_t iv = static_cast<int32_t>(x & 0x3FFu) - 512;
  return __float2half_rn(static_cast<float>(iv) * 0.0078125f);
}

__global__ void fill_half_kernel(__half* dst, size_t n, int rank, int salt) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += step) {
    dst[i] = gen_half(i, rank, salt);
  }
}

// Reference local FP32 route-sum matching moe_qpn_route_sum_fp32_kernel's exact
// accumulation order: 0.0f + u0 + u1 + ... + u_{top_k-1} + (shared ? sh : 0).
__global__ void ref_route_sum_fp32_kernel(const __half* __restrict__ down_slots,
                                          const int32_t* __restrict__ inv_perm,
                                          const __half* __restrict__ shared,
                                          float* __restrict__ out_f32,
                                          int32_t num_tokens,
                                          int32_t hidden_size, int32_t top_k) {
  const size_t total =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const int32_t tok = static_cast<int32_t>(idx / static_cast<size_t>(hidden_size));
    const int32_t col = static_cast<int32_t>(idx - static_cast<size_t>(tok) *
                                                       static_cast<size_t>(hidden_size));
    const size_t base_slot = static_cast<size_t>(tok) * static_cast<size_t>(top_k);
    float acc = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t row = (inv_perm != nullptr)
                              ? inv_perm[base_slot + k]
                              : static_cast<int32_t>(base_slot + k);
      if (row >= 0) {
        acc += __half2float(
            down_slots[static_cast<size_t>(row) * static_cast<size_t>(hidden_size) +
                       col]);
      } else if (top_k == 6) {
        acc += 0.0f;
      }
    }
    if (shared != nullptr) {
      acc += __half2float(shared[idx]);
    }
    out_f32[idx] = acc;
  }
}

__global__ void bitwise_compare_f32_kernel(const float* __restrict__ got,
                                           const float* __restrict__ ref,
                                           size_t n, uint32_t* __restrict__ bad) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += step) {
    if (__float_as_uint(got[i]) != __float_as_uint(ref[i])) {
      atomicAdd(&bad[0], 1u);
      atomicMin(&bad[1], static_cast<uint32_t>(i));
    }
  }
}

__global__ void late_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

bool check_api_validation(int gpus) {
  if (gpus < 1) return true;
  OnecatSession sess = nullptr;
  OnecatComm comm1 = nullptr;
  void* d_down = nullptr;
  void* d_out = nullptr;
  REQUIRE_OK(onecat_session_create(0, &sess));
  OnecatStream st = onecat_session_comm_stream(sess);
  REQUIRE_OK(onecat_comm_create_local_p2p(&sess, 1, &comm1));
  REQUIRE_OK(onecat_vram_alloc(sess, 4096, &d_down));
  REQUIRE_OK(onecat_vram_alloc(sess, 4096, &d_out));

  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              nullptr, d_down, nullptr, nullptr, static_cast<float*>(d_out), 4,
              128, 6, st) == ONECAT_ERR_INVALID_ARG,
          "expected INVALID_ARG for null comm");
  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm1, d_down, nullptr, nullptr, static_cast<float*>(d_out), -1,
              128, 6, st) == ONECAT_ERR_INVALID_ARG,
          "expected INVALID_ARG for num_tokens < 0");
  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm1, d_down, nullptr, nullptr, static_cast<float*>(d_out), 4, 0,
              6, st) == ONECAT_ERR_INVALID_ARG,
          "expected INVALID_ARG for hidden_size <= 0");
  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm1, d_down, nullptr, nullptr, static_cast<float*>(d_out), 4,
              128, 0, st) == ONECAT_ERR_INVALID_ARG,
          "expected INVALID_ARG for top_k <= 0");
  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm1, nullptr, nullptr, nullptr, nullptr, 0, 128, 6, st) ==
              ONECAT_OK,
          "expected OK for num_tokens == 0");
  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm1, nullptr, nullptr, nullptr, static_cast<float*>(d_out), 4,
              128, 6, st) == ONECAT_ERR_INVALID_ARG,
          "expected INVALID_ARG for null down_slots_fp16");
  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm1, d_down, nullptr, nullptr, nullptr, 4, 128, 6, st) ==
              ONECAT_ERR_INVALID_ARG,
          "expected INVALID_ARG for null out_fp32");
  REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
              comm1, d_down, nullptr, nullptr, static_cast<float*>(d_out), 4,
              128, 6, st) == ONECAT_ERR_UNSUPPORTED,
          "expected UNSUPPORTED for world_size == 1");

  onecat_vram_free(sess, d_out);
  onecat_vram_free(sess, d_down);
  onecat_comm_destroy(comm1);
  onecat_session_destroy(sess);

  if (gpus >= 2) {
    OnecatSession s2[2] = {};
    OnecatComm c2[2] = {};
    void* dd = nullptr;
    void* dout = nullptr;
    for (int r = 0; r < 2; ++r) REQUIRE_OK(onecat_session_create(r, &s2[r]));
    REQUIRE_OK(onecat_comm_create_local_p2p(s2, 2, c2));
    REQUIRE_OK(onecat_vram_alloc(s2[0], 4096, &dd));
    REQUIRE_OK(onecat_vram_alloc(s2[0], 4096, &dout));
    REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
                c2[0], dd, nullptr, nullptr, static_cast<float*>(dout), 4, 128,
                6, onecat_session_comm_stream(s2[0])) == ONECAT_ERR_UNSUPPORTED,
            "expected UNSUPPORTED for world_size == 2");
    onecat_vram_free(s2[0], dout);
    onecat_vram_free(s2[0], dd);
    for (int r = 0; r < 2; ++r) {
      onecat_comm_destroy(c2[r]);
      onecat_session_destroy(s2[r]);
    }
  }
  std::printf("  [PASS] API validation & fallback contract\n");
  return true;
}

struct RankCtx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache gcache = nullptr;
  void* down = nullptr;
  void* inv_perm = nullptr;
  void* shared = nullptr;
  void* fused_out = nullptr;
  void* ref_local = nullptr;
  void* ref_out = nullptr;
  void* bad = nullptr;
};

class Tp4Group {
 public:
  bool init() {
    OnecatSession sessions[4] = {};
    for (int r = 0; r < 4; ++r) {
      RankCtx& k = ranks_[r];
      REQUIRE_OK(onecat_session_create(r, &k.sess));
      sessions[r] = k.sess;
      k.stream = onecat_session_comm_stream(k.sess);
      REQUIRE(k.stream != nullptr, "rank %d null stream", r);
      REQUIRE_OK(onecat_graph_cache_create(k.sess, &k.gcache));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxDownElems * sizeof(__half), &k.down));
      REQUIRE_OK(onecat_vram_alloc(
          k.sess, static_cast<size_t>(kMaxTokens) * kMaxTopK * sizeof(int32_t),
          &k.inv_perm));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxOutElems * sizeof(__half), &k.shared));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxOutElems * sizeof(float), &k.fused_out));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxOutElems * sizeof(float), &k.ref_local));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxOutElems * sizeof(float), &k.ref_out));
      REQUIRE_OK(onecat_vram_alloc(k.sess, 16, &k.bad));
    }
    OnecatComm comms[4] = {};
    REQUIRE_OK(onecat_comm_create_local_p2p(sessions, 4, comms));
    for (int r = 0; r < 4; ++r) ranks_[r].comm = comms[r];
    return true;
  }

  ~Tp4Group() {
    for (RankCtx& k : ranks_) {
      if (k.gcache) onecat_graph_cache_destroy(k.gcache);
      if (k.comm) onecat_comm_destroy(k.comm);
      for (void* p :
           {k.down, k.inv_perm, k.shared, k.fused_out, k.ref_local, k.ref_out, k.bad}) {
        if (p) onecat_vram_free(k.sess, p);
      }
      if (k.sess) onecat_session_destroy(k.sess);
    }
  }

  bool has_nvlink() const { return onecat_comm_has_nvlink_p2p(ranks_[0].comm); }

  bool run_tp4_unsupported_checks() {
    RankCtx& k = ranks_[0];
    REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
                k.comm, k.down, nullptr, nullptr, static_cast<float*>(k.fused_out),
                16, 5122, 6, k.stream) == ONECAT_ERR_UNSUPPORTED,
            "expected UNSUPPORTED for hidden_size %% 4 != 0");
    auto* misaligned_down = static_cast<const uint8_t*>(k.down) + 4;
    REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
                k.comm, misaligned_down, nullptr, nullptr,
                static_cast<float*>(k.fused_out), 16, 5120, 6, k.stream) ==
                ONECAT_ERR_UNSUPPORTED,
            "expected UNSUPPORTED for 4B-aligned down_slots_fp16");
    auto* misaligned_out = static_cast<float*>(k.fused_out) + 1;
    REQUIRE(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
                k.comm, k.down, nullptr, nullptr, misaligned_out, 16, 5120, 6,
                k.stream) == ONECAT_ERR_UNSUPPORTED,
            "expected UNSUPPORTED for 4B-aligned out_fp32");
    std::printf("  [PASS] TP4 alignment & shape guard checks\n");
    return true;
  }

  bool run_case(const TestCase& tc, int rounds, bool skew, bool use_graph) {
    const int32_t S = tc.num_tokens * tc.top_k;
    std::vector<std::vector<int32_t>> h_inv(4);
    for (int r = 0; r < 4; ++r) {
      h_inv[r].resize(static_cast<size_t>(S));
      std::mt19937 rng(static_cast<uint32_t>(1009 * (r + 1) + tc.num_tokens * 17 +
                                             tc.hidden_size + tc.top_k));
      for (int32_t i = 0; i < S; ++i) h_inv[r][i] = i;
      std::shuffle(h_inv[r].begin(), h_inv[r].end(), rng);
      if (tc.has_neg_slots) {
        for (int32_t i = 0; i < S; i += 7) h_inv[r][i] = -1;
      }
    }

    std::atomic<int> done{0}, failed{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < 4; ++r) {
      threads.emplace_back([&, r]() {
        failed += !run_rank(r, tc, h_inv[r], rounds, skew, use_graph);
        ++done;
      });
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(90);
    while (done.load() < 4) {
      if (std::chrono::steady_clock::now() > deadline) {
        std::fprintf(stderr, "[FAIL] timeout in case %s\n", tc.name);
        std::_Exit(1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (auto& t : threads) t.join();
    if (failed.load() == 0) {
      std::printf("  [PASS] %s (M=%d H=%d K=%d rounds=%d skew=%d graph=%d)\n",
                  tc.name, tc.num_tokens, tc.hidden_size, tc.top_k, rounds,
                  static_cast<int>(skew), static_cast<int>(use_graph));
    }
    return failed.load() == 0;
  }

 private:
  bool run_rank(int r, const TestCase& tc, const std::vector<int32_t>& h_inv,
                int rounds, bool skew, bool use_graph) {
    RankCtx& k = ranks_[r];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(r));
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    const size_t down_elems = static_cast<size_t>(tc.num_tokens) *
                              static_cast<size_t>(tc.top_k) *
                              static_cast<size_t>(tc.hidden_size);
    const size_t out_elems = static_cast<size_t>(tc.num_tokens) *
                             static_cast<size_t>(tc.hidden_size);
    const int32_t* d_inv =
        tc.use_inv_perm ? static_cast<const int32_t*>(k.inv_perm) : nullptr;
    const void* d_sh = tc.use_shared ? k.shared : nullptr;
    auto* bad = static_cast<uint32_t*>(k.bad);

    if (tc.use_inv_perm) {
      REQUIRE_OK(onecat_memcpy_h2d_async(
          k.inv_perm, h_inv.data(), h_inv.size() * sizeof(int32_t), k.stream));
    }

    const uint64_t graph_key = 0x51500000ull + static_cast<uint64_t>(tc.num_tokens);
    if (use_graph) {
      REQUIRE_OK(onecat_graph_begin_capture(k.gcache, k.stream));
      REQUIRE_OK(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
          k.comm, k.down, d_inv, d_sh, static_cast<float*>(k.fused_out),
          tc.num_tokens, tc.hidden_size, tc.top_k, k.stream));
      REQUIRE_OK(onecat_graph_end_capture(k.gcache, graph_key, k.stream));
    }

    std::mt19937 skew_rng(static_cast<uint32_t>(tc.num_tokens * 31 + tc.hidden_size));
    for (int round = 0; round < rounds; ++round) {
      const int late_rank = static_cast<int>(skew_rng() & 3u);
      const long long delay = static_cast<long long>(skew_rng() % 300000u);
      fill_half_kernel<<<256, 256, 0, cs>>>(static_cast<__half*>(k.down),
                                            down_elems, r, round * 13 + 1);
      if (tc.use_shared) {
        fill_half_kernel<<<256, 256, 0, cs>>>(static_cast<__half*>(k.shared),
                                              out_elems, r, round * 13 + 5);
      }
      REQUIRE_CUDA(cudaMemsetAsync(k.fused_out, 0xA5, out_elems * sizeof(float), cs));
      REQUIRE_CUDA(cudaMemsetAsync(k.ref_out, 0x5A, out_elems * sizeof(float), cs));
      REQUIRE_CUDA(cudaMemsetAsync(bad, 0, 4, cs));
      REQUIRE_CUDA(cudaMemsetAsync(bad + 1, 0xFF, 4, cs));

      // Reference: standalone route_sum_fp32 + standard FP32 AllReduce.
      ref_route_sum_fp32_kernel<<<256, 256, 0, cs>>>(
          static_cast<const __half*>(k.down), d_inv,
          static_cast<const __half*>(d_sh), static_cast<float*>(k.ref_local),
          tc.num_tokens, tc.hidden_size, tc.top_k);
      REQUIRE_OK(onecat_comm_all_reduce(k.comm, k.ref_local, k.ref_out,
                                        out_elems, ONECAT_DTYPE_FP32, k.stream));

      if (skew && r == late_rank) {
        late_kernel<<<1, 1, 0, cs>>>(delay);
      }
      if (use_graph) {
        REQUIRE_OK(onecat_graph_launch(k.gcache, graph_key, k.stream));
      } else {
        REQUIRE_OK(onecat_comm_p2p_moe_route_sum_allreduce_fp32(
            k.comm, k.down, d_inv, d_sh, static_cast<float*>(k.fused_out),
            tc.num_tokens, tc.hidden_size, tc.top_k, k.stream));
      }

      bitwise_compare_f32_kernel<<<256, 256, 0, cs>>>(
          static_cast<const float*>(k.fused_out),
          static_cast<const float*>(k.ref_out), out_elems, bad);
      REQUIRE_OK(onecat_stream_sync(k.stream));

      uint32_t h_bad[2] = {};
      REQUIRE_CUDA(cudaMemcpy(h_bad, bad, 8, cudaMemcpyDeviceToHost));
      if (h_bad[0] != 0u) {
        float got_v = 0.0f, ref_v = 0.0f;
        const size_t idx = h_bad[1];
        REQUIRE_CUDA(cudaMemcpy(&got_v, static_cast<const float*>(k.fused_out) + idx,
                                sizeof(float), cudaMemcpyDeviceToHost));
        REQUIRE_CUDA(cudaMemcpy(&ref_v, static_cast<const float*>(k.ref_out) + idx,
                                sizeof(float), cudaMemcpyDeviceToHost));
        uint32_t got_bits = 0u, ref_bits = 0u;
        std::memcpy(&got_bits, &got_v, sizeof(uint32_t));
        std::memcpy(&ref_bits, &ref_v, sizeof(uint32_t));
        REQUIRE(false,
                "case %s rank %d round %d: %u bitwise mismatches (first idx=%zu "
                "got=%.8f [0x%08x] ref=%.8f [0x%08x])",
                tc.name, r, round, h_bad[0], idx, got_v, got_bits, ref_v,
                ref_bits);
      }

      // Interleave standard FP16 AllReduce on same comm to verify shared
      // `local_gen` / `stage_in` / `stage_out` / barrier lockstep.
      if (tc.use_shared) {
        REQUIRE_OK(onecat_comm_all_reduce(k.comm, k.shared, k.shared, out_elems,
                                          ONECAT_DTYPE_FP16, k.stream));
      }
    }
    REQUIRE_OK(onecat_stream_sync(k.stream));
    return true;
  }

  RankCtx ranks_[4];
};

}  // namespace

int main() {
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess) gpus = 0;
  if (!check_api_validation(gpus)) return 1;
  if (gpus < 4) {
    std::printf("Need 4 GPUs with full-mesh NVLink for TP4 test (found %d), skipped\n",
                gpus);
    return 77;
  }
  Tp4Group group;
  if (!group.init()) return 1;
  if (!group.has_nvlink()) {
    std::printf("TP4 group lacks full-mesh NVLink P2P, skipped\n");
    return 77;
  }
  bool ok = group.run_tp4_unsupported_checks();
  for (const TestCase& tc : kCases) {
    ok = group.run_case(tc, /*rounds=*/2, /*skew=*/false, /*use_graph=*/false) && ok;
  }
  // Multi-round late-rank skew stress (catches double-buffer / barrier races).
  const TestCase skew_tc{"skew_stress_m1027_h5120_k6", 1027, 5120, 6, true, true, true};
  ok = group.run_case(skew_tc, /*rounds=*/8, /*skew=*/true, /*use_graph=*/false) && ok;
  // CUDA Graph capture & multi-replay check.
  const TestCase graph_tc{"graph_replay_m1024_h5120_k6", 1024, 5120, 6, true, false, true};
  ok = group.run_case(graph_tc, /*rounds=*/4, /*skew=*/false, /*use_graph=*/true) && ok;
  std::printf("%s\n", ok ? "[PASS] test_comm_moe_route_sum_allreduce"
                         : "[FAIL] test_comm_moe_route_sum_allreduce");
  return ok ? 0 : 1;
}
