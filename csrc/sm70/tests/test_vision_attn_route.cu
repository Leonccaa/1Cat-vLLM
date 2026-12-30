// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Which Volta kernel `onecat_vision_varlen_sdpa_tc_fp16` runs, on both sides of each limit of
// `flash_is_faster` (vision_attn_tc.cu). The two HMMA.884 kernels round differently, so the output is
// bit for bit that of `onecat_vision_varlen_sdpa_fp16` exactly when the flash kernel ran. Both ops
// are also held to the CUDA-core kernel, which buffers 8 bytes off the 16-byte alignment select.
//
// Usage: test_vision_attn_route   (CUDA_VISIBLE_DEVICES selects a Volta card)

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int32_t kHeadDim = 64;
constexpr size_t kRefOffset = 4;  // halves
constexpr double kRelL2Limit = 2e-3;

struct Case {
  std::string label;
  int32_t num_heads;
  std::vector<int32_t> img_lens;
  bool flash;
};

#define CHECK_DEV(expr)                                                          \
  do {                                                                           \
    if ((expr) != cudaSuccess) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);     \
      return false;                                                              \
    }                                                                            \
  } while (0)

struct DevHalf {
  half* ptr = nullptr;
  explicit DevHalf(size_t n) {
    if (cudaMalloc(&ptr, n * sizeof(half)) != cudaSuccess) ptr = nullptr;
  }
  ~DevHalf() { cudaFree(ptr); }
  DevHalf(const DevHalf&) = delete;
  DevHalf& operator=(const DevHalf&) = delete;
};

bool run_case(OnecatStream st, const Case& c, std::mt19937& rng) {
  std::vector<int32_t> cu(1, 0);
  for (int32_t n : c.img_lens) cu.push_back(cu.back() + n);
  const size_t elems = static_cast<size_t>(cu.back()) * c.num_heads * kHeadDim;
  const size_t bytes = elems * sizeof(half);

  std::normal_distribution<float> nd(0.0f, 1.0f);
  DevHalf q(elems), k(elems), v(elems), tc(elems), fp32(elems);
  DevHalf rq(elems + kRefOffset), rk(elems + kRefOffset), rv(elems + kRefOffset),
      ref(elems + kRefOffset);
  int32_t* dcu = nullptr;
  CHECK_DEV(cudaMalloc(&dcu, cu.size() * sizeof(int32_t)));
  CHECK_DEV(cudaMemcpy(dcu, cu.data(), cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  std::vector<half> host(elems);
  const std::pair<DevHalf*, DevHalf*> inputs[] = {{&q, &rq}, {&k, &rk}, {&v, &rv}};
  for (const auto& [dst, shifted] : inputs) {
    for (auto& x : host) x = __float2half_rn(nd(rng));
    CHECK_DEV(cudaMemcpy(dst->ptr, host.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_DEV(cudaMemcpy(shifted->ptr + kRefOffset, host.data(), bytes, cudaMemcpyHostToDevice));
  }
  // A copy from pageable memory may still be in flight when cudaMemcpy returns, and the kernels run
  // on another stream.
  CHECK_DEV(cudaDeviceSynchronize());

  OnecatVisionSdpaDesc desc{};
  desc.q = q.ptr;
  desc.k = k.ptr;
  desc.v = v.ptr;
  desc.cu_seqlens = dcu;
  desc.output = tc.ptr;
  desc.total_tokens = cu.back();
  desc.num_images = static_cast<int32_t>(c.img_lens.size());
  desc.num_heads = c.num_heads;
  desc.head_dim = kHeadDim;
  desc.softmax_scale = 0.125f;
  OnecatVisionSdpaDesc fp32_desc = desc;
  fp32_desc.output = fp32.ptr;
  OnecatVisionSdpaDesc ref_desc = desc;
  ref_desc.q = rq.ptr + kRefOffset;
  ref_desc.k = rk.ptr + kRefOffset;
  ref_desc.v = rv.ptr + kRefOffset;
  ref_desc.output = ref.ptr + kRefOffset;
  if (onecat_vision_varlen_sdpa_tc_fp16(&desc, st) != ONECAT_OK ||
      onecat_vision_varlen_sdpa_fp16(&fp32_desc, st) != ONECAT_OK ||
      onecat_vision_varlen_sdpa_fp16(&ref_desc, st) != ONECAT_OK ||
      onecat_stream_sync(st) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] %s: %s\n", c.label.c_str(), onecat_last_error());
    cudaFree(dcu);
    return false;
  }
  cudaFree(dcu);
  std::vector<half> h_tc(elems), h_fp32(elems), h_ref(elems);
  CHECK_DEV(cudaMemcpy(h_tc.data(), tc.ptr, bytes, cudaMemcpyDeviceToHost));
  CHECK_DEV(cudaMemcpy(h_fp32.data(), fp32.ptr, bytes, cudaMemcpyDeviceToHost));
  CHECK_DEV(cudaMemcpy(h_ref.data(), ref.ptr + kRefOffset, bytes, cudaMemcpyDeviceToHost));

  double sq_ref = 0.0, sq_tc = 0.0, sq_fp32 = 0.0;
  for (size_t i = 0; i < elems; ++i) {
    const double r = static_cast<float>(h_ref[i]);
    const double a = static_cast<float>(h_tc[i]) - r;
    const double b = static_cast<float>(h_fp32[i]) - r;
    sq_ref += r * r;
    sq_tc += a * a;
    sq_fp32 += b * b;
  }
  const double err_tc = std::sqrt(sq_tc / sq_ref), err_fp32 = std::sqrt(sq_fp32 / sq_ref);
  const bool flash = std::memcmp(h_tc.data(), h_fp32.data(), bytes) == 0;
  // Not `err > limit`: a NaN must fail.
  const bool ok = flash == c.flash && err_tc <= kRelL2Limit && err_fp32 <= kRelL2Limit;
  std::printf("[%s] %-44s ran %s, expected %s, rel_l2 tc %.2e fp32 %.2e\n", ok ? "PASS" : "FAIL",
              c.label.c_str(), flash ? "flash" : "tile ", c.flash ? "flash" : "tile ", err_tc,
              err_fp32);
  return ok;
}

}  // namespace

int main() {
  int num_sms = 0;
  if (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
    std::fprintf(stderr, "No CUDA device available for test_vision_attn_route.\n");
    return 1;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  // CTAs a head: the flash kernel launches one per 128 tokens, the tile kernel one per 64 tokens and
  // runs two on an SM. The head counts put each shape on a limit (80 SMs: 16, 27, 26, 32, 23, 10, 9).
  const int32_t s = num_sms;
  const std::vector<Case> cases = {
      {"one image of 191", 16, {191}, false},
      {"one image of 192", 16, {192}, true},
      {"one image of 192, one head", 1, {192}, true},
      {"one image, flash CTAs = SMs", s / 5, {640}, true},
      {"one image, flash in two rounds, tiles in one", s / 3 + 1, {320}, false},
      {"one image, a head less: flash in one round", s / 3, {320}, true},
      {"one image, tile CTAs = 2 x SMs", 2 * s / 5, {320}, false},
      {"one image, tiles in two rounds", (2 * s + 1) / 7, {448}, true},
      {"two images, mean 511.5", 16, {512, 511}, false},
      {"two images, mean 512", 16, {512, 512}, true},
      {"two images, one empty, mean 512", 16, {1024, 0}, true},
      {"two images, flash CTAs = SMs", s / 8, {512, 512}, false},
      {"two images, flash CTAs = SMs + 1", (s + 1) / 9, {513, 513}, true},
      {"16 images of 64", 16, std::vector<int32_t>(16, 64), false},
  };
  std::mt19937 rng(20261227);
  bool ok = true;
  for (const Case& c : cases) ok &= run_case(st, c, rng);
  onecat_session_destroy(sess);
  if (!ok) {
    std::fprintf(stderr, "test_vision_attn_route FAILED.\n");
    return 1;
  }
  std::printf("=== test_vision_attn_route PASSED ===\n");
  return 0;
}
