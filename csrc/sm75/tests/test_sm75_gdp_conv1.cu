// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GDP with conv_kernel = 1 keeps no convolution history: conv_state has no
// elements and is passed as NULL. Longer kernels still require it.

#include "onecat/ops_ssm.h"

#include "contract_test.hpp"

#include <cmath>

using namespace contract_test;

namespace {

constexpr int kKHeads = 2, kVHeads = 2, kKDim = 64, kVDim = 16, kRank = 1;
constexpr int kOut = kVHeads * kVDim;
constexpr int kConvDim = kKHeads * kKDim * (1 + kRank) + kOut * kRank;

struct Run {
  std::vector<uint16_t> scratch, output;
  OnecatStatus status;
};

Run run(const Session& s, int tokens, int conv_kernel, bool with_state,
        const std::vector<half>& qkv, const std::vector<half>& weight,
        const std::vector<half>& bias) {
  Rng rng{uint64_t(tokens)};
  const auto halves = [&](size_t n) {
    std::vector<half> v(n);
    for (auto& x : v) x = __float2half(rng.next(-16, 16) / 16.0f);
    return v;
  };
  DeviceArray<half> d_qkv(qkv), d_weight(weight), d_bias(bias),
      gate(halves(size_t(tokens) * kOut)), decay(halves(size_t(tokens) * kVHeads)),
      beta(halves(size_t(tokens) * kVHeads * kRank)), norm(halves(kOut)),
      scratch(size_t(tokens) * kConvDim), out(size_t(tokens) * kOut),
      state(size_t(kConvDim) * 4);
  DeviceArray<float> a_log(std::vector<float>(kVHeads, 0.1f)),
      ssm(size_t(kVHeads) * kVDim * kKDim), o_f32(size_t(tokens) * kOut);
  DeviceArray<int32_t> slots(std::vector<int32_t>{0}),
      starts(std::vector<int32_t>{0, tokens});
  OnecatGdpStepDesc desc{};
  desc.qkv_raw = d_qkv.p;
  desc.gate_z = gate.p;
  desc.decay_raw = decay.p;
  desc.beta_raw = beta.p;
  desc.conv_weight = d_weight.p;
  desc.conv_bias = d_bias.p;
  desc.a_log = a_log.p;
  desc.o_norm_weight = norm.p;
  desc.conv_state = with_state ? state.p : nullptr;
  desc.ssm_state = ssm.p;
  desc.state_slots = slots.p;
  desc.query_start_loc = starts.p;
  desc.qkv_conv_scratch = scratch.p;
  desc.o_f32_scratch = o_f32.p;
  desc.output = out.p;
  desc.num_seqs = 1;
  desc.num_tokens = tokens;
  desc.num_k_heads = kKHeads;
  desc.num_v_heads = kVHeads;
  desc.k_head_dim = kKDim;
  desc.v_head_dim = kVDim;
  desc.householder_rank = kRank;
  desc.conv_kernel = conv_kernel;
  desc.per_channel_norm_weight = true;
  Run r;
  r.status = onecat_gdp_forward(s.sess, &desc, s.stream);
  s.sync();
  const auto bits = [](const std::vector<half>& v) {
    std::vector<uint16_t> u(v.size());
    for (size_t i = 0; i < v.size(); ++i) u[i] = __half_as_ushort(v[i]);
    return u;
  };
  r.scratch = bits(scratch.host());
  r.output = bits(out.host());
  return r;
}

}  // namespace

int main() {
  Session s;
  int fails = 0, cases = 0;
  for (int tokens : {1, 7, 96}) {
    Rng rng{uint64_t(tokens * 31)};
    std::vector<half> qkv(size_t(tokens) * kConvDim), weight(kConvDim),
        bias(kConvDim);
    for (auto& x : qkv) x = __float2half(rng.next(-64, 64) / 32.0f);
    for (auto& x : weight) x = __float2half(rng.next(-32, 32) / 32.0f);
    for (auto& x : bias) x = __float2half(rng.next(-32, 32) / 64.0f);
    ++cases;
    const Run none = run(s, tokens, 1, false, qkv, weight, bias);
    const Run some = run(s, tokens, 1, true, qkv, weight, bias);
    bool ok = none.status == ONECAT_OK && some.status == ONECAT_OK &&
              none.output == some.output && none.scratch == some.scratch;
    float worst = 0.0f;
    for (size_t i = 0; ok && i < qkv.size(); ++i) {
      const int c = int(i % kConvDim);
      const double x = double(__half2float(qkv[i])) * __half2float(weight[c]) +
                       __half2float(bias[c]);
      half got;
      *reinterpret_cast<uint16_t*>(&got) = none.scratch[i];
      const float d =
          std::fabs(__half2float(got) - float(x / (1.0 + std::exp(-x))));
      if (!(d <= worst)) worst = d;
    }
    ok = ok && worst <= 2e-3f;
    if (!ok) {
      std::fprintf(stderr, "tokens=%d: status %d/%d, conv max_err %g\n", tokens,
                   int(none.status), int(some.status), worst);
      ++fails;
    }
  }
  const int tokens = 4;
  std::vector<half> qkv(size_t(tokens) * kConvDim), weight(size_t(kConvDim) * 2),
      bias(kConvDim);
  ++cases;
  if (run(s, tokens, 2, false, qkv, weight, bias).status !=
      ONECAT_ERR_INVALID_ARG) {
    std::fprintf(stderr, "conv_kernel=2 without conv_state was accepted\n");
    ++fails;
  }
  std::printf("gdp conv_kernel=1: %d of %d cases passed\n", cases - fails,
              cases);
  return fails ? 1 : 0;
}
