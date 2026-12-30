// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Expert selection and route plan of the latent MoE (moe_latent_router.cuh) against a sort on the CPU:
// ties, equal logits, few high logits, NaN, with and without biases, 1 to 64 tokens.
#include "kernels/moe/moe_latent_router.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace onecat::sm70::moe_detail {

__global__ void latent_router_keys_kernel(const float* logits, const float* biases, uint64_t* keys,
                                          int M, int E) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < M * E; i += gridDim.x * blockDim.x) {
    keys[i] = router_pack_key(logits + static_cast<size_t>(i / E) * E, biases, biases != nullptr,
                              i % E, E);
  }
}

}  // namespace onecat::sm70::moe_detail

namespace {

using namespace onecat::sm70::moe_detail;

int g_failures = 0;

void must(cudaError_t err, int line) {
  if (err == cudaSuccess) return;
  std::fprintf(stderr, "[FAIL] line %d: %s\n", line, cudaGetErrorString(err));
  std::exit(1);
}
#define CUDA_OK(x) must((x), __LINE__)

void expect(bool ok, const char* what, int kind, int M, int E, int k) {
  if (ok) return;
  if (g_failures++ < 10) {
    std::fprintf(stderr, "[FAIL] %s: kind %d, M %d, E %d, top_k %d\n", what, kind, M, E, k);
  }
}

template <typename T>
struct Dev {
  T* ptr = nullptr;
  explicit Dev(size_t n) { CUDA_OK(cudaMalloc(&ptr, n * sizeof(T))); }
  ~Dev() { (void)cudaFree(ptr); }
  void put(const std::vector<T>& v) const {
    CUDA_OK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> get(size_t n) const {
    std::vector<T> v(n);
    CUDA_OK(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

std::vector<float> make_logits(std::mt19937& rng, int kind, size_t n) {
  std::normal_distribution<float> normal(-3.0f, 1.5f);
  std::vector<float> v(n);
  for (float& x : v) {
    x = normal(rng);
    if (kind == 1) x = std::round(x);                    // many ties
    if (kind == 2) x = (rng() % 40 != 0) ? -20.0f : 1.0f;  // a few equal high ones
    if (kind == 3) x = 0.0f;                             // all equal
    if (kind == 4 && rng() % 200 == 0) x = NAN;
  }
  return v;
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_latent_router.\n");
    return 0;
  }
  constexpr int kMaxM = 64, kMaxE = 512, kMaxS = 640;
  Dev<float> logits(kMaxM * kMaxE), biases(kMaxE), weights(kMaxS);
  Dev<int32_t> ids(kMaxS), perm(kMaxS), gids(kMaxS + 1), goff(kMaxS + 1);
  Dev<uint64_t> keys(kMaxM * kMaxE);
  std::mt19937 rng(3);
  int cases = 0;
  for (int c = 0; c < 1200; ++c) {
    const int kind = c % 5;
    const int E = std::vector<int>{512, 500, 128, 20}[(c / 5) % 4];
    const int k = std::vector<int>{10, 6, 16, 1}[(c / 20) % 4];
    const bool small = c % 2 == 0;
    const int max_m = small ? std::min(6, 64 / k) : std::min(kMaxM, kMaxS / k);
    const int M = 1 + static_cast<int>(rng() % max_m), S = M * k;
    const int groups_max = small ? S : std::min(S, E);
    const bool has_bias = c % 3 != 0;
    const std::vector<float> l = make_logits(rng, kind, static_cast<size_t>(M) * E);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::vector<float> b(E);
    for (float& x : b) x = normal(rng);
    logits.put(l);
    biases.put(b);
    const float* bias_ptr = has_bias ? biases.ptr : nullptr;
    latent_router_keys_kernel<<<64, 256>>>(logits.ptr, bias_ptr, keys.ptr, M, E);
    constexpr float kScale = 1.25f;
    if (small) {
      moe_latent_sigmoid_topk_plan_kernel<<<1, static_cast<unsigned>(M * 32)>>>(
          logits.ptr, bias_ptr, ids.ptr, weights.ptr, perm.ptr, gids.ptr, goff.ptr, M, E, k,
          groups_max, kScale);
    } else {
      moe_latent_sigmoid_topk_plan_mid_kernel<<<1, 512>>>(
          logits.ptr, bias_ptr, ids.ptr, weights.ptr, perm.ptr, gids.ptr, goff.ptr, M, E, k,
          groups_max, kScale);
    }
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    const auto got_ids = ids.get(S);
    const auto got_w = weights.get(S);
    const auto key = keys.get(static_cast<size_t>(M) * E);
    bool ids_ok = true, weights_ok = true;
    for (int t = 0; t < M; ++t) {
      std::vector<uint64_t> row(key.begin() + t * E, key.begin() + (t + 1) * E);
      std::partial_sort(row.begin(), row.begin() + k, row.end(), std::greater<>());
      double sum = 0.0;
      std::vector<double> score(k);
      for (int i = 0; i < k; ++i) {
        const auto e = static_cast<int32_t>(~static_cast<uint32_t>(row[i]));
        ids_ok &= got_ids[t * k + i] == e;
        score[i] = 1.0 / (1.0 + std::exp(-static_cast<double>(l[static_cast<size_t>(t) * E + e])));
        sum += score[i];
      }
      for (int i = 0; i < k; ++i) {
        const double want = sum > 0.0 ? score[i] / sum * kScale : 0.0;
        weights_ok &= std::fabs(got_w[t * k + i] - want) <= 2e-6 * kScale;
      }
    }
    expect(ids_ok, "expert ids", kind, M, E, k);
    expect(weights_ok, "expert weights", kind, M, E, k);

    // The plan: every slot once, and in the group of its expert.
    const auto p = perm.get(S), g = gids.get(groups_max), o = goff.get(groups_max + 1);
    std::vector<int> seen(S, 0), used(E, 0);
    bool plan_ok = o[0] == 0 && o[groups_max] == S;
    for (int i = 0; i < groups_max && plan_ok; ++i) {
      plan_ok = o[i] <= o[i + 1] && o[i + 1] <= S;
      if (!plan_ok || o[i] == o[i + 1]) continue;
      plan_ok = g[i] >= 0 && g[i] < E && used[g[i]]++ == 0;
      for (int j = o[i]; j < o[i + 1] && plan_ok; ++j) {
        plan_ok = p[j] >= 0 && p[j] < S && seen[p[j]]++ == 0 && got_ids[p[j]] == g[i];
      }
    }
    expect(plan_ok, "route plan", kind, M, E, k);
    ++cases;
  }
  std::printf("test_latent_router: %s (%d cases, %d failures)\n", g_failures == 0 ? "PASS" : "FAIL",
              cases, g_failures);
  return g_failures == 0 ? 0 : 1;
}
