// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tensor-core varlen vision attention (`onecat_vision_varlen_sdpa_tc_fp16`, D = 64) against the FP32
// CUDA-core reference kernel `onecat_vision_varlen_sdpa_fp16` (and, for the small shapes, an FP64 CPU
// reference). Shapes: 1 patch, tile edges (63/65/...), unaligned images with an empty one and trailing
// tokens, 14 600 and 32 000 patches (one image and several, lengths not divisible by the 32-key and
// 64-row tiles), 24 to 256 small images in one call (many images in one 64-row tile, empty ones, a tail),
// and many small images with buffers 16 bytes off. The public op runs the kernel of the library (Volta
// HMMA.884 in lib1cat_sm70.so, Turing m16n8k8 in lib1cat_sm75.so); run the test against each library on a
// card of its architecture. lib1cat_sm75.so has two kernels for D = 64, chosen by the alignment of q, k, v
// and output (128 bytes); the last case checks which one runs.
//
// Error limit (FP16 frame): the tensor-core kernels round P to FP16 before the PV product and the output
// to FP16, the reference rounds the output only. Worst case per element, with |P error| <= 2^-11 per
// probability: |dO| <= 2^-11 * (max|v| + 2 max|O_ref|) (P rounding + both output roundings); FP32
// accumulation, exp2.approx and the order of summation are four orders of magnitude below. The test
// allows twice that bound and, for the whole tensor, a relative L2 error of 2e-3 (expected ~4e-4).
//
// Usage: test_vision_attn_tc [name filter]   (CUDA_VISIBLE_DEVICES selects the card)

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
#include <vector>

namespace {


constexpr int32_t kHeadDim = 64;
constexpr size_t kRefOffset = 4;  // halves the reference buffers are shifted by
constexpr double kHalfEps = 1.0 / 2048.0;  // 2^-11
constexpr double kRelL2Limit = 2e-3;
constexpr double kMinCosine = 0.99999;
constexpr uint8_t kSentinelByte = 0x55;
int g_failures = 0;

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

template <typename T>
struct DevBuf {
  OnecatSession sess = nullptr;
  T* ptr = nullptr;
  size_t count = 0;

  DevBuf(OnecatSession s, size_t n) : sess(s), count(n) {
    void* raw = nullptr;
    if (n > 0 && onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK) {
      ptr = static_cast<T*>(raw);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  bool upload(const std::vector<T>& host, OnecatStream st) {
    return onecat_memcpy_h2d_async(ptr, host.data(), host.size() * sizeof(T),
                                   st) == ONECAT_OK;
  }
  bool download(std::vector<T>& host, OnecatStream st) const {
    host.resize(count);
    return onecat_memcpy_d2h_async(host.data(), ptr, count * sizeof(T), st) ==
               ONECAT_OK &&
           onecat_stream_sync(st) == ONECAT_OK;
  }
};

// Median over `reps` launches of `fn` replayed from a CUDA graph (captured once, `warmup` replays
// first), in microseconds. `ok` is cleared when a graph or event call fails.
template <typename Fn>
float time_graph_us(OnecatSession sess, OnecatStream st, uint64_t key, int warmup, int reps,
                    bool& ok, Fn&& fn) {
  OnecatGraphCache cache = nullptr;
  OnecatEvent ev0 = nullptr, ev1 = nullptr;
  ok &= onecat_graph_cache_create(sess, &cache) == ONECAT_OK &&
        onecat_graph_begin_capture(cache, st) == ONECAT_OK;
  fn();
  ok &= onecat_graph_end_capture(cache, key, st) == ONECAT_OK &&
        onecat_event_create(sess, true, &ev0) == ONECAT_OK &&
        onecat_event_create(sess, true, &ev1) == ONECAT_OK;
  for (int i = 0; i < warmup; ++i) ok &= onecat_graph_launch(cache, key, st) == ONECAT_OK;
  ok &= onecat_stream_sync(st) == ONECAT_OK;
  std::vector<float> us;
  for (int i = 0; i < reps; ++i) {
    float t = 0.0f;
    onecat_event_record(ev0, st);
    ok &= onecat_graph_launch(cache, key, st) == ONECAT_OK;
    onecat_event_record(ev1, st);
    ok &= onecat_event_sync(ev1) == ONECAT_OK &&
          onecat_event_elapsed_us(ev0, ev1, &t) == ONECAT_OK;
    us.push_back(t);
  }
  onecat_event_destroy(ev0);
  onecat_event_destroy(ev1);
  onecat_graph_cache_destroy(cache);
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

struct Case {
  const char* label;
  int32_t num_heads;
  std::vector<int32_t> img_lens;
  int32_t trailing_tokens;  // tokens behind the last image: must stay untouched
  float q_scale;            // > 1: sharper softmax
  bool cpu_reference;       // else the FP32 GPU kernel is the reference
  int timing_reps;  // graph launches per timing
  size_t offset = 0;  // halves q, k, v and the output of both tested ops start behind their allocation
};

// `count` image lengths that repeat `lens`.
std::vector<int32_t> cycled(const std::vector<int32_t>& lens, size_t count) {
  std::vector<int32_t> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = lens[i % lens.size()];
  return out;
}

struct Errors {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  double cosine = 1.0;
  double limit = 0.0;
  int nan_count = 0;
};

Errors compare(const std::vector<double>& ref, const std::vector<half>& got,
               size_t valid_elems, double max_abs_v) {
  Errors e;
  double sq_err = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < valid_elems; ++i) {
    const double x = static_cast<double>(__half2float(got[i]));
    if (!std::isfinite(x)) {
      ++e.nan_count;
      continue;
    }
    const double d = std::abs(ref[i] - x);
    e.max_abs = std::max(e.max_abs, d);
    max_ref = std::max(max_ref, std::abs(ref[i]));
    sq_err += d * d;
    sq_ref += ref[i] * ref[i];
    sq_got += x * x;
    dot += ref[i] * x;
  }
  e.rel_l2 = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err);
  const double denom = std::sqrt(sq_ref) * std::sqrt(sq_got);
  e.cosine = (denom > 0.0) ? dot / denom : (sq_err == 0.0 ? 1.0 : 0.0);
  e.limit = 2.0 * kHalfEps * (max_abs_v + 2.0 * max_ref);
  return e;
}

bool within_limits(const char* what, const Case& c, const Errors& e) {
  if (e.nan_count != 0 || e.rel_l2 > kRelL2Limit || e.cosine < kMinCosine ||
      e.max_abs > e.limit) {
    std::fprintf(stderr,
                 "[FAIL] %s %s: rel_l2=%.3e (lim %.1e) cos=%.8f (min %.5f) "
                 "max_abs=%.3e (lim %.3e) nans=%d\n",
                 c.label, what, e.rel_l2, kRelL2Limit, e.cosine, kMinCosine,
                 e.max_abs, e.limit, e.nan_count);
    ++g_failures;
    return false;
  }
  return true;
}

// Bidirectional per-image attention in FP64 on the host.
std::vector<double> cpu_reference(const std::vector<half>& q,
                                  const std::vector<half>& k,
                                  const std::vector<half>& v,
                                  const std::vector<int32_t>& cu,
                                  int32_t num_heads, float scale) {
  std::vector<double> ref(q.size(), 0.0);
  auto at = [&](const std::vector<half>& x, int32_t tok, int32_t h, int32_t d) {
    return static_cast<double>(__half2float(
        x[(static_cast<size_t>(tok) * num_heads + h) * kHeadDim + d]));
  };
  for (size_t img = 0; img + 1 < cu.size(); ++img) {
    const int32_t s0 = cu[img], len = cu[img + 1] - cu[img];
    std::vector<double> p(std::max(len, 1));
    for (int32_t h = 0; h < num_heads; ++h) {
      for (int32_t qi = 0; qi < len; ++qi) {
        double max_s = -1e300;
        for (int32_t ki = 0; ki < len; ++ki) {
          double dot = 0.0;
          for (int32_t d = 0; d < kHeadDim; ++d) {
            dot += at(q, s0 + qi, h, d) * at(k, s0 + ki, h, d);
          }
          p[ki] = dot * static_cast<double>(scale);
          max_s = std::max(max_s, p[ki]);
        }
        double sum = 0.0;
        for (int32_t ki = 0; ki < len; ++ki) {
          p[ki] = std::exp(p[ki] - max_s);
          sum += p[ki];
        }
        for (int32_t d = 0; d < kHeadDim; ++d) {
          double acc = 0.0;
          for (int32_t ki = 0; ki < len; ++ki) acc += p[ki] * at(v, s0 + ki, h, d);
          ref[(static_cast<size_t>(s0 + qi) * num_heads + h) * kHeadDim + d] =
              acc / sum;
        }
      }
    }
  }
  return ref;
}

bool run_case(OnecatSession sess, OnecatStream st, const Case& c,
              std::mt19937& rng) {
  std::vector<int32_t> cu(c.img_lens.size() + 1, 0);
  for (size_t i = 0; i < c.img_lens.size(); ++i) cu[i + 1] = cu[i] + c.img_lens[i];
  const int32_t total_tokens = cu.back() + c.trailing_tokens;
  const size_t elems = static_cast<size_t>(total_tokens) * c.num_heads * kHeadDim;
  const size_t valid_elems =
      static_cast<size_t>(cu.back()) * c.num_heads * kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<half> h_q(elems), h_k(elems), h_v(elems);
  for (auto& x : h_q) x = __float2half_rn(nd(rng) * c.q_scale);
  for (auto& x : h_k) x = __float2half_rn(nd(rng));
  double max_abs_v = 0.0;
  for (auto& x : h_v) {
    x = __float2half_rn(nd(rng));
    max_abs_v = std::max(max_abs_v, std::abs(static_cast<double>(__half2float(x))));
  }

  const size_t padded = elems + c.offset;
  DevBuf<half> d_q(sess, padded), d_k(sess, padded), d_v(sess, padded);
  DevBuf<half> d_out(sess, padded), d_fp32(sess, padded), d_ref(sess, elems + kRefOffset);
  DevBuf<int32_t> d_cu(sess, cu.size());
  CHECK_COND(d_q.ptr && d_k.ptr && d_v.ptr && d_out.ptr && d_fp32.ptr && d_ref.ptr && d_cu.ptr,
             "device allocation");
  auto shifted = [](const std::vector<half>& h, size_t halves) {
    std::vector<half> out(halves, __float2half_rn(0.0f));
    out.insert(out.end(), h.begin(), h.end());
    return out;
  };
  CHECK_COND(d_q.upload(shifted(h_q, c.offset), st) && d_k.upload(shifted(h_k, c.offset), st) &&
                 d_v.upload(shifted(h_v, c.offset), st) && d_cu.upload(cu, st),
             "upload");

  OnecatVisionSdpaDesc desc{};
  desc.q = d_q.ptr + c.offset;
  desc.k = d_k.ptr + c.offset;
  desc.v = d_v.ptr + c.offset;
  desc.cu_seqlens = d_cu.ptr;
  desc.output = d_out.ptr + c.offset;
  desc.total_tokens = total_tokens;
  desc.num_images = static_cast<int32_t>(c.img_lens.size());
  desc.num_heads = c.num_heads;
  desc.head_dim = kHeadDim;
  desc.softmax_scale = scale;

  // Reference: FP32 CUDA-core kernel, or FP64 on the host for the small shapes. The FP32 op hands a
  // 16-byte aligned descriptor of images with 64 tokens or more on average to the flash kernel of the library,
  // which on Turing is the kernel under test: the reference gets buffers 8 bytes off, which only the
  // CUDA-core kernel accepts. The aligned descriptor is what the FP32 op is timed with.
  DevBuf<half> d_ref_q(sess, elems + kRefOffset), d_ref_k(sess, elems + kRefOffset),
      d_ref_v(sess, elems + kRefOffset);
  CHECK_COND(d_ref_q.ptr && d_ref_k.ptr && d_ref_v.ptr, "device allocation");
  CHECK_COND(d_ref_q.upload(shifted(h_q, kRefOffset), st) &&
                 d_ref_k.upload(shifted(h_k, kRefOffset), st) &&
                 d_ref_v.upload(shifted(h_v, kRefOffset), st),
             "upload");
  OnecatVisionSdpaDesc ref_desc = desc;
  ref_desc.q = d_ref_q.ptr + kRefOffset;
  ref_desc.k = d_ref_k.ptr + kRefOffset;
  ref_desc.v = d_ref_v.ptr + kRefOffset;
  ref_desc.output = d_ref.ptr + kRefOffset;
  CHECK_OK(onecat_memset_async(d_ref.ptr, kSentinelByte, (elems + kRefOffset) * sizeof(half), st));
  auto launch_ref = [&]() { return onecat_vision_varlen_sdpa_fp16(&ref_desc, st); };
  CHECK_OK(launch_ref());
  std::vector<half> h_ref_half;
  CHECK_COND(d_ref.download(h_ref_half, st), "download reference");
  h_ref_half.erase(h_ref_half.begin(), h_ref_half.begin() + kRefOffset);
  OnecatVisionSdpaDesc fp32_desc = desc;
  fp32_desc.output = d_fp32.ptr + c.offset;
  CHECK_OK(onecat_memset_async(d_fp32.ptr, kSentinelByte, padded * sizeof(half), st));
  auto launch_fp32 = [&]() { return onecat_vision_varlen_sdpa_fp16(&fp32_desc, st); };
  std::vector<double> ref(valid_elems);
  if (c.cpu_reference) {
    ref = cpu_reference(h_q, h_k, h_v, cu, c.num_heads, scale);
    ref.resize(valid_elems);
    // The FP32 kernel is the reference of the large shapes: hold it to the FP64 result first.
    if (!within_limits("FP32 kernel against FP64", c,
                       compare(ref, h_ref_half, valid_elems, max_abs_v))) {
      return false;
    }
    CHECK_OK(launch_fp32());
    std::vector<half> h_fp32;
    CHECK_COND(d_fp32.download(h_fp32, st), "download aligned FP32 output");
    h_fp32.erase(h_fp32.begin(), h_fp32.begin() + c.offset);
    if (!within_limits("aligned FP32 op against FP64", c,
                       compare(ref, h_fp32, valid_elems, max_abs_v))) {
      return false;
    }
  } else {
    for (size_t i = 0; i < valid_elems; ++i) ref[i] = __half2float(h_ref_half[i]);
  }

  CHECK_OK(onecat_memset_async(d_out.ptr, kSentinelByte, padded * sizeof(half), st));
  auto launch = [&]() { return onecat_vision_varlen_sdpa_tc_fp16(&desc, st); };
  CHECK_OK(launch());
  std::vector<half> h_got;
  CHECK_COND(d_out.download(h_got, st), "download output");
  // Elements before an offset output must stay untouched.
  for (size_t i = 0; i < c.offset; ++i) {
    uint16_t bits;
    std::memcpy(&bits, &h_got[i], sizeof(bits));
    CHECK_COND(bits == (kSentinelByte * 0x0101u), "elements before the output were written");
  }
  h_got.erase(h_got.begin(), h_got.begin() + c.offset);
  if (!within_limits("tensor-core kernel", c,
                     compare(ref, h_got, valid_elems, max_abs_v))) {
    return false;
  }
  // Tokens behind the last image must stay untouched.
  for (size_t i = valid_elems; i < elems; ++i) {
    uint16_t bits;
    std::memcpy(&bits, &h_got[i], sizeof(bits));
    CHECK_COND(bits == (kSentinelByte * 0x0101u), "trailing tokens were written");
  }
  const Errors e = compare(ref, h_got, valid_elems, max_abs_v);
  // Timing: both ops from CUDA graphs, FP32, tensor-core, FP32, tensor-core
  // (A/B/A/B), each a median over timing_reps launches.
  bool timed = true;
  float ref_us[2], us[2];
  for (int round = 0; round < 2; ++round) {
    ref_us[round] = time_graph_us(sess, st, 1, 2, c.timing_reps, timed, launch_fp32);
    us[round] = time_graph_us(sess, st, 2, 2, c.timing_reps, timed, launch);
  }
  CHECK_COND(timed, "timing");
  double flops = 0.0;
  for (int32_t len : c.img_lens) {
    flops += 4.0 * c.num_heads * static_cast<double>(len) * len * kHeadDim;
  }
  const double us_mean = 0.5 * (us[0] + us[1]), ref_mean = 0.5 * (ref_us[0] + ref_us[1]);
  std::printf(
      "[PASS] %-34s rel_l2=%.2e max_abs=%.2e (lim %.2e) cos=%.7f | "
      "tensor-core %10.1f %10.1f us (%6.2f TFLOPS) | FP32 kernel %10.1f %10.1f us (%.2fx)\n",
      c.label, e.rel_l2, e.max_abs, e.limit, e.cosine, us[0], us[1],
      flops / 1e12 / (us_mean * 1e-6), ref_us[0], ref_us[1], ref_mean / us_mean);
  return true;
}

// lib1cat_sm75.so only: which of its two D = 64 kernels ran shows in a query row whose scores are all NaN
// (one NaN in its q). The kernel for 128-byte aligned buffers gives NaN there, the other one zeros. Every
// buffer is probed on its own, and all four together on both sides of the boundary.
bool check_sm75_kernel_selection(OnecatSession sess, OnecatStream st) {
  struct Probe {
    const char* label;
    size_t q, k, v, out;  // bytes behind the allocation (the allocator aligns to 256 bytes)
    bool aligned_kernel;
  };
  const std::vector<Probe> probes = {
      {"all at 0", 0, 0, 0, 0, true},          {"all at 128", 128, 128, 128, 128, true},
      {"all at 16", 16, 16, 16, 16, false},    {"all at 32", 32, 32, 32, 32, false},
      {"all at 64", 64, 64, 64, 64, false},    {"q at 64", 64, 0, 0, 0, false},
      {"k at 64", 0, 64, 0, 0, false},         {"v at 64", 0, 0, 64, 0, false},
      {"output at 64", 0, 0, 0, 64, false},
  };
  constexpr size_t kSpare = 128;  // halves
  const std::vector<int32_t> cu = {0, 8, 16, 24, 32};
  const size_t elems = static_cast<size_t>(cu.back()) * kHeadDim;
  DevBuf<half> d_q(sess, elems + kSpare), d_k(sess, elems + kSpare), d_v(sess, elems + kSpare),
      d_out(sess, elems + kSpare);
  DevBuf<int32_t> d_cu(sess, cu.size());
  CHECK_COND(d_q.ptr && d_k.ptr && d_v.ptr && d_out.ptr && d_cu.ptr, "device allocation");
  CHECK_COND(reinterpret_cast<uintptr_t>(d_q.ptr) % 256 == 0 &&
                 reinterpret_cast<uintptr_t>(d_k.ptr) % 256 == 0 &&
                 reinterpret_cast<uintptr_t>(d_v.ptr) % 256 == 0 &&
                 reinterpret_cast<uintptr_t>(d_out.ptr) % 256 == 0,
             "allocation is not 256-byte aligned");
  CHECK_COND(d_cu.upload(cu, st), "upload");
  const std::vector<half> ones(elems, __float2half_rn(1.0f));
  std::vector<half> q = ones;
  q[0] = __float2half_rn(std::nanf(""));
  for (const Probe& p : probes) {
    CHECK_OK(onecat_memcpy_h2d_async(d_q.ptr + p.q / 2, q.data(), elems * sizeof(half), st));
    CHECK_OK(onecat_memcpy_h2d_async(d_k.ptr + p.k / 2, ones.data(), elems * sizeof(half), st));
    CHECK_OK(onecat_memcpy_h2d_async(d_v.ptr + p.v / 2, ones.data(), elems * sizeof(half), st));
    OnecatVisionSdpaDesc desc{};
    desc.q = d_q.ptr + p.q / 2;
    desc.k = d_k.ptr + p.k / 2;
    desc.v = d_v.ptr + p.v / 2;
    desc.cu_seqlens = d_cu.ptr;
    desc.output = d_out.ptr + p.out / 2;
    desc.total_tokens = cu.back();
    desc.num_images = static_cast<int32_t>(cu.size()) - 1;
    desc.num_heads = 1;
    desc.head_dim = kHeadDim;
    CHECK_OK(onecat_vision_varlen_sdpa_tc_fp16(&desc, st));
    std::vector<half> out;
    CHECK_COND(d_out.download(out, st), "download output");
    for (int d = 0; d < kHeadDim; ++d) {
      const float x = __half2float(out[p.out / 2 + d]);
      if (p.aligned_kernel ? !std::isnan(x) : x != 0.0f) {
        std::fprintf(stderr, "[FAIL] kernel selection, %s: element %d of the NaN row is %g\n",
                     p.label, d, x);
        ++g_failures;
        return false;
      }
    }
  }
  std::printf("[PASS] kernel selection (%zu alignments)\n", probes.size());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string filter = (argc > 1) ? argv[1] : "";
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "No CUDA device available for test_vision_attn_tc.\n");
    return 1;
  }
  std::printf("=== vision varlen SDPA (tensor cores, D=64) on %s (SM %d.%d) ===\n",
              info.name, info.sm_major, info.sm_minor);
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create OnecatSession: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  const std::vector<Case> cases = {
      {"1 patch", 16, {1}, 0, 1.0f, true, 31},
      {"2 patches", 16, {2}, 0, 1.0f, true, 31},
      {"4 patches", 16, {4}, 0, 1.0f, true, 31},
      {"8 patches", 16, {8}, 0, 1.0f, true, 31},
      {"16 patches", 16, {16}, 0, 1.0f, true, 31},
      {"32 patches", 16, {32}, 0, 1.0f, true, 31},
      {"tile edges 63/65/31/97/128/33", 16, {63, 65, 31, 97, 128, 33}, 0, 1.0f, true, 31},
      {"unaligned, empty image, tail", 16, {5, 13, 0, 37, 105, 1, 64, 200}, 7, 1.0f, true, 31},
      {"sharp softmax (q x4)", 16, {96, 31, 257}, 0, 4.0f, true, 31},
      {"one image of 1024, tail", 16, {1024}, 7, 1.0f, true, 31},
      {"two images and an empty one, tail", 16, {700, 0, 900}, 7, 1.0f, true, 31},
      {"14600 patches", 4, {14600}, 0, 1.0f, false, 9},
      {"32000 patches", 2, {32000}, 0, 1.0f, false, 5},
      {"32000 patches, 3 images", 2, {14600, 9999, 7401}, 0, 1.0f, false, 5},
      {"32000 patches, 30001 + 1999", 2, {30001, 1999}, 0, 1.0f, false, 5},
      {"80 images of 16", 16, cycled({16}, 80), 0, 1.0f, true, 31},
      {"256 images of 4", 4, cycled({4}, 256), 0, 1.0f, true, 31},
      {"24 images of 64", 12, cycled({64}, 24), 0, 1.0f, true, 31},
      {"200 images of 0 to 21, tail", 4, cycled({1, 0, 9, 3, 0, 0, 21, 2, 5}, 200), 9, 1.0f, true, 31},
      {"50 images of 17 to 100, tail", 8, cycled({17, 100, 33, 64, 48}, 50), 70, 1.0f, true, 31},
      {"176 images of 64, 16 bytes off", 20, cycled({64}, 176), 7, 1.0f, false, 9, 8},
  };
  std::mt19937 rng(20261219);
  bool ok = true;
  for (const Case& c : cases) {
    if (!filter.empty() && std::string(c.label).find(filter) == std::string::npos) {
      continue;
    }
    ok &= run_case(sess, st, c, rng);
  }
  if (info.sm_major == 7 && info.sm_minor == 5 &&
      (filter.empty() || std::string("kernel selection").find(filter) != std::string::npos)) {
    ok &= check_sm75_kernel_selection(sess, st);
  }
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "test_vision_attn_tc FAILED with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("=== test_vision_attn_tc PASSED ===\n");
  return 0;
}
