// SPDX-License-Identifier: Apache-2.0
// Which kernels compute the mixes of an mHC block (`mla_mhc.cu`): the tensor-core kernel for
// prefill batches, below it the projection with one CTA per mixes column or with one CTA for four
// columns. The single place that knows the two rules. Plain C++ (no CUDA), so the test checks the
// functions the library calls. The two projection kernels write the same bits; their rule picks
// the faster of two equivalent implementations and is not a fallback.
#pragma once

#include <cstdint>
#include <limits>

namespace onecat::sm70 {

// Fewest tokens of a prefill batch: from here on the mixes run on the tensor-core kernel.
constexpr int32_t kMhcWmmaMinTokens = 128;
// Columns of the tensor-core kernel's tile; it walks the hidden size in whole tiles.
constexpr int32_t kMhcWmmaTileCols = 64;

// Whether the mixes of `num_tokens` tokens run on the tensor-core kernel (prefill batches)
// instead of the projection kernel followed by Sinkhorn.
constexpr bool mhc_mixes_on_wmma(int32_t num_tokens, int32_t hidden_size) {
  return num_tokens >= kMhcWmmaMinTokens && hidden_size % kMhcWmmaTileCols == 0;
}

// Mixes columns of one mHC block: [pre (4) | post (4) | comb (16)].
constexpr int kMhcMixCols = 24;
// Columns of a wide projection CTA. It reads the stream row of its token (the larger operand: four
// FP32 streams against one FP16 row of `fn`) once for all of them.
constexpr int kMhcProjWideCols = 4;

// The device a projection is launched on.
struct MhcProjDevice {
  int32_t sm_count;
  int32_t capability_major;
  int32_t capability_minor;
};

// The rule is fitted to a measurement of every token count from 1 to 24 at hidden sizes 2560,
// 4096 and 5120 on a V100 (80 SMs, capability 7.0) and a Quadro RTX 8000 (72 SMs, 7.5): the two
// kernels alternating in one process, the calls of a graph rotating over sixteen copies of the
// stream rows. No other SM count has been measured, and on any other architecture the projection
// keeps the kernel it had before the wide CTA existed.
constexpr int32_t kMhcVoltaCapabilityMajor = 7;
constexpr int32_t kMhcVoltaCapabilityMinor = 0;
constexpr int32_t kMhcTuringCapabilityMajor = 7;
constexpr int32_t kMhcTuringCapabilityMinor = 5;

constexpr bool mhc_proj_on_volta(const MhcProjDevice& device) {
  return device.capability_major == kMhcVoltaCapabilityMajor &&
         device.capability_minor == kMhcVoltaCapabilityMinor;
}

constexpr bool mhc_proj_on_turing(const MhcProjDevice& device) {
  return device.capability_major == kMhcTuringCapabilityMajor &&
         device.capability_minor == kMhcTuringCapabilityMinor;
}

// Whether the wide CTA has been measured on the architecture of `device`.
constexpr bool mhc_proj_wide_measured(const MhcProjDevice& device) {
  return mhc_proj_on_volta(device) || mhc_proj_on_turing(device);
}

// On both, one CTA per column is the faster kernel while its grid of kMhcMixCols CTAs per token is
// at most this many half CTAs per SM of the device, that is 1.5: every CTA then gets an SM nearly
// to itself, and the wide CTA only adds its longer loop. Beyond that the wide CTA wins by reading
// the stream row once for four columns. Measured: on 80 SMs one column per CTA is 3 to 18 % faster
// up to 5 tokens; on 72 SMs it is 2 to 17 % faster up to 3 tokens and within 1.3 % of the wide
// CTA at 4.
constexpr int64_t kMhcProjNarrowMaxHalfCtasPerSm = 3;

// Volta only, measured and not explained: where the token count divides the SM count, one CTA per
// column does not slow down with the tokens as it does at the counts around it (hidden 4096:
// 23.87 us at 7 tokens, 21.00 at 8, 25.24 at 9, 21.70 at 10, 27.59 at 11; 29.25 at 15, 24.09 at
// 16, 33.35 at 17) and stays the faster kernel while its grid is at most this many CTAs per SM.
// On 80 SMs these are 8, 10 and 16 tokens: one column per CTA is 2 to 5 % faster there at hidden
// 4096 and 5120 and within 2 % of the wide CTA at 2560; at 20 tokens the wide CTA is 18 to 23 %
// faster, and 3 to 34 % at every other count from 6 on. The 72 SMs of Turing show no such dips:
// the wide CTA is 3 to 35 % faster at every count from 5 on.
constexpr int64_t kMhcProjVoltaDividingMaxCtasPerSm = 5;

// Whether the projection of `num_tokens` (at least one) tokens runs on the wide CTA on `device`.
constexpr bool mhc_proj_wide(int32_t num_tokens, const MhcProjDevice& device) {
  if (!mhc_proj_wide_measured(device)) return false;
  const int64_t ctas = int64_t{num_tokens} * kMhcMixCols;
  if (2 * ctas <= kMhcProjNarrowMaxHalfCtasPerSm * device.sm_count) return false;
  const bool dividing = device.sm_count % num_tokens == 0 &&
                        ctas <= kMhcProjVoltaDividingMaxCtasPerSm * device.sm_count;
  return !(mhc_proj_on_volta(device) && dividing);
}

// The measured switches of the first rule: 5 | 6 tokens on 80 SMs, 4 | 5 on 72.
static_assert(!mhc_proj_wide(5, MhcProjDevice{80, 7, 0}) &&
              mhc_proj_wide(6, MhcProjDevice{80, 7, 0}));
static_assert(!mhc_proj_wide(4, MhcProjDevice{72, 7, 5}) &&
              mhc_proj_wide(5, MhcProjDevice{72, 7, 5}));

// The rule divides, and a launch should neither divide nor ask for the device on every call. So
// a launch path keeps the answers of the rule as one word per device, its plan: bit t for t
// tokens below kMhcProjPlanTokens, bit 0 for a plan that is filled in, the top bit for an
// architecture the wide CTA has been measured on.
constexpr int32_t kMhcProjPlanTokens = std::numeric_limits<uint64_t>::digits - 1;
constexpr uint64_t kMhcProjPlanFilled = uint64_t{1};
constexpr uint64_t kMhcProjPlanMeasured = uint64_t{1} << kMhcProjPlanTokens;

constexpr uint64_t mhc_proj_plan(const MhcProjDevice& device) {
  uint64_t plan = kMhcProjPlanFilled;
  if (mhc_proj_wide_measured(device)) plan |= kMhcProjPlanMeasured;
  for (int32_t tokens = 1; tokens < kMhcProjPlanTokens; ++tokens) {
    if (mhc_proj_wide(tokens, device)) plan |= uint64_t{1} << tokens;
  }
  return plan;
}

// What the plan of a device says about `num_tokens` (at least one) tokens. From
// kMhcProjPlanTokens on it knows the answer only where no token count runs on the wide CTA.
enum class MhcProjPlanned { kNarrow, kWide, kAskRule };

constexpr MhcProjPlanned mhc_proj_planned(uint64_t plan, int32_t num_tokens) {
  if (num_tokens < kMhcProjPlanTokens) {
    return (plan >> num_tokens & 1u) != 0u ? MhcProjPlanned::kWide : MhcProjPlanned::kNarrow;
  }
  return (plan & kMhcProjPlanMeasured) != 0u ? MhcProjPlanned::kAskRule : MhcProjPlanned::kNarrow;
}

}  // namespace onecat::sm70
