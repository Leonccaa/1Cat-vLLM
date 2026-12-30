// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Standalone test of `onecat_kda_recurrent_forward` and
// `onecat_kda_gated_rmsnorm` against a CPU reference of the delta rule with a
// decay per key channel. Two sequences run through three calls (prefill of 20
// and 3 tokens, one decode token each, then 3 and 2 tokens), in state slots 2
// and 0 of a pool of 4 (slot 1 stays untouched, a negative slot is skipped), so
// the state has to carry across calls. STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

// Limit of the relative RMS error against the CPU reference.
constexpr double kMaxRelRms = 1e-4;
constexpr int kHeads = 6;
constexpr int kDim = 128;
constexpr int kSlots = 4;
constexpr float kLowerBound = -5.0f;
constexpr float kScale = 0.08838834764831845f;  // 128^-0.5
constexpr float kEps = 1e-6f;

#define REQUIRE_OK(expr)                                                      \
  do {                                                                        \
    const OnecatStatus st_ = (expr);                                          \
    if (st_ != ONECAT_OK) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__,        \
                   __LINE__, #expr, static_cast<int>(st_),                    \
                   onecat_last_error());                                      \
      return false;                                                           \
    }                                                                         \
  } while (0)

struct Dev {
  OnecatSession sess;
  void* ptr = nullptr;
  Dev(OnecatSession s, size_t bytes) : sess(s) {
    if (onecat_vram_alloc(sess, bytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed\n", bytes);
      std::exit(2);
    }
  }
  ~Dev() { onecat_vram_free(sess, ptr); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
};

template <typename T>
void upload(Dev& dev, const std::vector<T>& host, OnecatStream stream) {
  onecat_memcpy_h2d_async(dev.ptr, host.data(), host.size() * sizeof(T), stream);
}

template <typename T>
std::vector<T> download(const Dev& dev, size_t count, OnecatStream stream) {
  std::vector<T> host(count);
  onecat_memcpy_d2h_async(host.data(), dev.ptr, count * sizeof(T), stream);
  onecat_stream_sync(stream);
  return host;
}

float half_round(float x) { return __half2float(__float2half_rn(x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

double rel_rms(const std::vector<float>& got, const std::vector<float>& want) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - want[i];
    err += d * d;
    norm += static_cast<double>(want[i]) * want[i];
  }
  return std::sqrt(err / norm);
}

std::vector<__half> to_half(const std::vector<float>& v) {
  std::vector<__half> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __float2half_rn(v[i]);
  return out;
}

// One call: every sequence has `lens[s]` new tokens.
struct Call {
  std::vector<int> lens;
};

bool run(OnecatSession sess) {
  const OnecatStream stream = onecat_session_compute_stream(sess);
  std::mt19937 rng(77u);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  const int slot_of_seq[2] = {2, 0};

  std::vector<float> a_log(kHeads), dt_bias(kHeads * kDim);
  for (float& v : a_log) v = 0.3f * gauss(rng);
  for (float& v : dt_bias) v = 0.5f * gauss(rng);
  Dev d_a_log(sess, a_log.size() * 4), d_dt_bias(sess, dt_bias.size() * 4);
  upload(d_a_log, a_log, stream);
  upload(d_dt_bias, dt_bias, stream);

  const size_t state_floats = static_cast<size_t>(kHeads) * kDim * kDim;
  std::vector<float> state_init(state_floats * kSlots, 0.0f);
  Dev d_state(sess, state_init.size() * 4);
  upload(d_state, state_init, stream);
  // CPU states of the two sequences, [heads][V][K].
  std::vector<float> cpu_state[2] = {std::vector<float>(state_floats, 0.0f),
                                     std::vector<float>(state_floats, 0.0f)};

  const std::vector<Call> calls = {{{20, 3}}, {{1, 1}}, {{3, 2}}};
  for (size_t c = 0; c < calls.size(); ++c) {
    std::vector<int32_t> qsl = {0}, slots = {slot_of_seq[0], slot_of_seq[1]};
    for (int len : calls[c].lens) qsl.push_back(qsl.back() + len);
    const int num_tokens = qsl.back();
    // Rows are padded: the q|k|v rows and the beta rows have a stride beyond the width used.
    const int qkv_stride = 3 * kHeads * kDim + 16;
    const int beta_stride = kHeads + 2;
    std::vector<float> qkv(static_cast<size_t>(num_tokens) * qkv_stride, 0.0f),
        g_raw(static_cast<size_t>(num_tokens) * kHeads * kDim),
        beta_raw(static_cast<size_t>(num_tokens) * beta_stride, 0.0f);
    for (int t = 0; t < num_tokens; ++t) {
      for (int i = 0; i < 3 * kHeads * kDim; ++i)
        qkv[static_cast<size_t>(t) * qkv_stride + i] = half_round(gauss(rng));
      for (int i = 0; i < kHeads * kDim; ++i)
        g_raw[static_cast<size_t>(t) * kHeads * kDim + i] = half_round(gauss(rng));
      for (int h = 0; h < kHeads; ++h)
        beta_raw[static_cast<size_t>(t) * beta_stride + h] = half_round(gauss(rng));
    }
    Dev d_qkv(sess, qkv.size() * 2), d_g(sess, g_raw.size() * 2),
        d_beta(sess, beta_raw.size() * 2), d_qsl(sess, qsl.size() * 4),
        d_slots(sess, slots.size() * 4),
        d_out(sess, static_cast<size_t>(num_tokens) * kHeads * kDim * 4);
    upload(d_qkv, to_half(qkv), stream);
    upload(d_g, to_half(g_raw), stream);
    upload(d_beta, to_half(beta_raw), stream);
    upload(d_qsl, qsl, stream);
    upload(d_slots, slots, stream);

    OnecatKdaRecurrentDesc desc{};
    desc.qkv = d_qkv.ptr;
    desc.g_raw = d_g.ptr;
    desc.beta_raw = d_beta.ptr;
    desc.a_log = d_a_log.ptr;
    desc.dt_bias = d_dt_bias.ptr;
    desc.ssm_state = d_state.ptr;
    desc.state_slots = static_cast<const int32_t*>(d_slots.ptr);
    desc.query_start_loc = static_cast<const int32_t*>(d_qsl.ptr);
    desc.output = d_out.ptr;
    desc.num_seqs = 2;
    desc.num_tokens = num_tokens;
    desc.num_heads = kHeads;
    desc.head_dim = kDim;
    desc.qkv_row_stride = qkv_stride;
    desc.beta_row_stride = beta_stride;
    desc.lower_bound = kLowerBound;
    desc.scale = kScale;
    REQUIRE_OK(onecat_kda_recurrent_forward(&desc, stream));
    const auto got = download<float>(d_out, static_cast<size_t>(num_tokens) * kHeads * kDim, stream);

    // The first token of a sequence meets a zero state, so the recurrence collapses to a closed form
    // that shares no code with the loop below: o[v] = beta * v[v] * (q_hat . k_hat) in double.
    if (c == 0) {
      std::vector<float> first_got, first_want;
      for (int s = 0; s < 2; ++s) {
        const size_t t = static_cast<size_t>(qsl[s]);
        for (int h = 0; h < kHeads; ++h) {
          const float* row = &qkv[t * qkv_stride];
          double qq = 0.0, kk = 0.0, qk = 0.0;
          for (int i = 0; i < kDim; ++i) {
            const double qi = row[h * kDim + i], ki = row[(kHeads + h) * kDim + i];
            qq += qi * qi;
            kk += ki * ki;
            qk += qi * ki;
          }
          const double dot = kScale * qk / (std::sqrt(qq + kEps) * std::sqrt(kk + kEps));
          const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(beta_raw[t * beta_stride + h])));
          for (int i = 0; i < kDim; ++i) {
            first_want.push_back(static_cast<float>(beta * row[(2 * kHeads + h) * kDim + i] * dot));
            first_got.push_back(got[(t * kHeads + h) * kDim + i]);
          }
        }
      }
      const double first_err = rel_rms(first_got, first_want);
      std::printf("first tokens against the closed form: rel RMS %.2e\n", first_err);
      if (!(first_err < kMaxRelRms)) {
        std::fprintf(stderr, "[FAIL] first tokens differ from the closed form\n");
        return false;
      }
    }

    std::vector<float> want(got.size());
    for (int s = 0; s < 2; ++s) {
      for (int t = qsl[s]; t < qsl[s + 1]; ++t) {
        for (int h = 0; h < kHeads; ++h) {
          const float* row = &qkv[static_cast<size_t>(t) * qkv_stride];
          std::vector<float> q(row + h * kDim, row + (h + 1) * kDim),
              k(row + (kHeads + h) * kDim, row + (kHeads + h + 1) * kDim),
              v(row + (2 * kHeads + h) * kDim, row + (2 * kHeads + h + 1) * kDim);
          float qn = 0.0f, kn = 0.0f;
          for (int i = 0; i < kDim; ++i) {
            qn += q[i] * q[i];
            kn += k[i] * k[i];
          }
          qn = 1.0f / std::sqrt(qn + kEps);
          kn = 1.0f / std::sqrt(kn + kEps);
          for (int i = 0; i < kDim; ++i) {
            q[i] *= qn * kScale;
            k[i] *= kn;
          }
          const float beta = sigmoid(beta_raw[static_cast<size_t>(t) * beta_stride + h]);
          float* state = &cpu_state[s][static_cast<size_t>(h) * kDim * kDim];
          std::vector<float> decay(kDim);
          for (int i = 0; i < kDim; ++i) {
            const float x = std::exp(a_log[h]) *
                            (g_raw[(static_cast<size_t>(t) * kHeads + h) * kDim + i] +
                             dt_bias[h * kDim + i]);
            decay[i] = std::exp(kLowerBound * sigmoid(x));
          }
          for (int vi = 0; vi < kDim; ++vi) {
            float* srow = state + static_cast<size_t>(vi) * kDim;
            float hk = 0.0f;
            for (int ki = 0; ki < kDim; ++ki) {
              srow[ki] *= decay[ki];
              hk += srow[ki] * k[ki];
            }
            const float vnew = beta * (v[vi] - hk);
            float o = 0.0f;
            for (int ki = 0; ki < kDim; ++ki) {
              srow[ki] += vnew * k[ki];
              o += srow[ki] * q[ki];
            }
            want[(static_cast<size_t>(t) * kHeads + h) * kDim + vi] = o;
          }
        }
      }
    }
    const double err = rel_rms(got, want);
    std::printf("call %zu (%d tokens): output rel RMS %.2e\n", c, num_tokens, err);
    if (!(err < kMaxRelRms)) {
      std::fprintf(stderr, "[FAIL] call %zu: output error above %.0e\n", c, kMaxRelRms);
      return false;
    }
  }

  // The slots of the sequences hold the CPU state, the other slots stay zero.
  const auto pool = download<float>(d_state, state_init.size(), stream);
  for (int slot = 0; slot < kSlots; ++slot) {
    const std::vector<float> got(pool.begin() + slot * state_floats,
                                 pool.begin() + (slot + 1) * state_floats);
    if (slot == slot_of_seq[0] || slot == slot_of_seq[1]) {
      const int s = slot == slot_of_seq[0] ? 0 : 1;
      const double err = rel_rms(got, cpu_state[s]);
      std::printf("slot %d: state rel RMS %.2e\n", slot, err);
      if (!(err < kMaxRelRms)) {
        std::fprintf(stderr, "[FAIL] slot %d: state error above %.0e\n", slot, kMaxRelRms);
        return false;
      }
    } else if (std::any_of(got.begin(), got.end(), [](float x) { return x != 0.0f; })) {
      std::fprintf(stderr, "[FAIL] slot %d must stay untouched\n", slot);
      return false;
    }
  }

  // A negative slot skips its sequence: output and state untouched.
  {
    const std::vector<int32_t> qsl = {0, 1}, slots = {-1};
    std::vector<float> qkv(3 * kHeads * kDim, 1.0f), g(kHeads * kDim, 0.0f), beta(kHeads, 0.0f);
    Dev d_qkv(sess, qkv.size() * 2), d_g(sess, g.size() * 2), d_beta(sess, beta.size() * 2),
        d_qsl(sess, 8), d_slots(sess, 4), d_out(sess, static_cast<size_t>(kHeads) * kDim * 4);
    upload(d_qkv, to_half(qkv), stream);
    upload(d_g, to_half(g), stream);
    upload(d_beta, to_half(beta), stream);
    upload(d_qsl, qsl, stream);
    upload(d_slots, slots, stream);
    const std::vector<uint32_t> poison(static_cast<size_t>(kHeads) * kDim, 0x7F7F7F7Fu);
    upload(d_out, poison, stream);
    OnecatKdaRecurrentDesc desc{};
    desc.qkv = d_qkv.ptr;
    desc.g_raw = d_g.ptr;
    desc.beta_raw = d_beta.ptr;
    desc.a_log = d_a_log.ptr;
    desc.dt_bias = d_dt_bias.ptr;
    desc.ssm_state = d_state.ptr;
    desc.state_slots = static_cast<const int32_t*>(d_slots.ptr);
    desc.query_start_loc = static_cast<const int32_t*>(d_qsl.ptr);
    desc.output = d_out.ptr;
    desc.num_seqs = 1;
    desc.num_tokens = 1;
    desc.num_heads = kHeads;
    desc.head_dim = kDim;
    desc.qkv_row_stride = 3 * kHeads * kDim;
    desc.beta_row_stride = kHeads;
    desc.lower_bound = kLowerBound;
    desc.scale = kScale;
    REQUIRE_OK(onecat_kda_recurrent_forward(&desc, stream));
    onecat_stream_sync(stream);
    const auto after = download<float>(d_state, state_init.size(), stream);
    if (after != pool) {
      std::fprintf(stderr, "[FAIL] a negative slot must leave the state pool untouched\n");
      return false;
    }
    if (download<uint32_t>(d_out, poison.size(), stream) != poison) {
      std::fprintf(stderr, "[FAIL] a negative slot must leave the output untouched\n");
      return false;
    }
    desc.head_dim = 64;
    if (onecat_kda_recurrent_forward(&desc, stream) != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "[FAIL] head_dim 64 must be rejected\n");
      return false;
    }
    desc.head_dim = kDim;
    // The kernel loads 8-byte groups: a stride off a multiple of 4 elements and a
    // pointer off its alignment are rejected, not read misaligned.
    desc.qkv_row_stride = 3 * kHeads * kDim + 2;
    if (onecat_kda_recurrent_forward(&desc, stream) != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "[FAIL] a qkv row stride off a multiple of 4 must be rejected\n");
      return false;
    }
    desc.qkv_row_stride = 3 * kHeads * kDim;
    desc.qkv = static_cast<const char*>(d_qkv.ptr) + 2;
    if (onecat_kda_recurrent_forward(&desc, stream) != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "[FAIL] a misaligned qkv pointer must be rejected\n");
      return false;
    }
    desc.qkv = d_qkv.ptr;
    desc.ssm_state = static_cast<char*>(d_state.ptr) + 8;
    if (onecat_kda_recurrent_forward(&desc, stream) != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "[FAIL] a misaligned ssm_state pointer must be rejected\n");
      return false;
    }
    desc.ssm_state = d_state.ptr;
    // Every other buffer is rejected when it is off the alignment of its element type.
    const auto rejected = [&](const char* name) {
      const bool ok = onecat_kda_recurrent_forward(&desc, stream) == ONECAT_ERR_INVALID_ARG;
      if (!ok) std::fprintf(stderr, "[FAIL] a misaligned %s pointer must be rejected\n", name);
      return ok;
    };
    desc.g_raw = static_cast<const char*>(d_g.ptr) + 2;
    if (!rejected("g_raw")) return false;
    desc.g_raw = d_g.ptr;
    desc.beta_raw = static_cast<const char*>(d_beta.ptr) + 1;
    if (!rejected("beta_raw")) return false;
    desc.beta_raw = d_beta.ptr;
    desc.a_log = static_cast<const char*>(d_a_log.ptr) + 2;
    if (!rejected("a_log")) return false;
    desc.a_log = d_a_log.ptr;
    desc.dt_bias = static_cast<const char*>(d_dt_bias.ptr) + 2;
    if (!rejected("dt_bias")) return false;
    desc.dt_bias = d_dt_bias.ptr;
    desc.state_slots = reinterpret_cast<const int32_t*>(static_cast<const char*>(d_slots.ptr) + 2);
    if (!rejected("state_slots")) return false;
    desc.state_slots = static_cast<const int32_t*>(d_slots.ptr);
    desc.query_start_loc = reinterpret_cast<const int32_t*>(static_cast<const char*>(d_qsl.ptr) + 2);
    if (!rejected("query_start_loc")) return false;
    desc.query_start_loc = static_cast<const int32_t*>(d_qsl.ptr);
    desc.output = static_cast<char*>(d_out.ptr) + 2;
    if (!rejected("output")) return false;
    desc.output = d_out.ptr;
    // The aligned call still runs after all the rejections.
    REQUIRE_OK(onecat_kda_recurrent_forward(&desc, stream));
  }

  // Gated RMSNorm: out = rms_norm(x) * weight * sigmoid(gate) per row of 128.
  constexpr int kRows = 37;
  // Three more rows complete the last block of 8.
  constexpr size_t kGuardValues = 3 * kDim;
  std::vector<float> x(static_cast<size_t>(kRows) * kDim), gate(x.size()), weight(kDim);
  for (float& v : x) v = 2.0f * gauss(rng);
  for (float& v : gate) v = half_round(gauss(rng));
  for (float& v : weight) v = half_round(1.0f + 0.2f * gauss(rng));
  Dev d_x(sess, x.size() * 4), d_gate(sess, gate.size() * 2), d_w(sess, weight.size() * 2),
      d_o(sess, (x.size() + kGuardValues) * 2);
  const std::vector<uint16_t> guard(x.size() + kGuardValues, 0x7F7Fu);
  upload(d_o, guard, stream);
  upload(d_x, x, stream);
  upload(d_gate, to_half(gate), stream);
  upload(d_w, to_half(weight), stream);
  if (onecat_kda_gated_rmsnorm(static_cast<const char*>(d_x.ptr) + 4, d_gate.ptr, d_w.ptr,
                               d_o.ptr, kRows, 1e-5f, stream) != ONECAT_ERR_INVALID_ARG) {
    std::fprintf(stderr, "[FAIL] a misaligned rmsnorm input must be rejected\n");
    return false;
  }
  if (onecat_kda_gated_rmsnorm(d_x.ptr, static_cast<const char*>(d_gate.ptr) + 2, d_w.ptr,
                               d_o.ptr, kRows, 1e-5f, stream) != ONECAT_ERR_INVALID_ARG) {
    std::fprintf(stderr, "[FAIL] a misaligned rmsnorm gate must be rejected\n");
    return false;
  }
  if (onecat_kda_gated_rmsnorm(d_x.ptr, d_gate.ptr, static_cast<const char*>(d_w.ptr) + 2,
                               d_o.ptr, kRows, 1e-5f, stream) != ONECAT_ERR_INVALID_ARG) {
    std::fprintf(stderr, "[FAIL] a misaligned rmsnorm weight must be rejected\n");
    return false;
  }
  if (onecat_kda_gated_rmsnorm(d_x.ptr, d_gate.ptr, d_w.ptr, static_cast<char*>(d_o.ptr) + 2,
                               kRows, 1e-5f, stream) != ONECAT_ERR_INVALID_ARG) {
    std::fprintf(stderr, "[FAIL] a misaligned rmsnorm output must be rejected\n");
    return false;
  }
  REQUIRE_OK(onecat_kda_gated_rmsnorm(d_x.ptr, d_gate.ptr, d_w.ptr, d_o.ptr, kRows, 1e-5f, stream));
  const auto out_h = download<__half>(d_o, x.size(), stream);
  const auto out_bits = download<uint16_t>(d_o, x.size() + kGuardValues, stream);
  if (!std::equal(out_bits.begin() + x.size(), out_bits.end(), guard.begin() + x.size())) {
    std::fprintf(stderr, "[FAIL] gated rmsnorm wrote behind num_rows\n");
    return false;
  }
  std::vector<float> got(x.size()), want(x.size());
  for (int r = 0; r < kRows; ++r) {
    float ss = 0.0f;
    for (int i = 0; i < kDim; ++i) ss += x[r * kDim + i] * x[r * kDim + i];
    const float inv = 1.0f / std::sqrt(ss / kDim + 1e-5f);
    for (int i = 0; i < kDim; ++i) {
      const size_t at = static_cast<size_t>(r) * kDim + i;
      want[at] = x[at] * inv * weight[i] * sigmoid(gate[at]);
      got[at] = __half2float(out_h[at]);
    }
  }
  const double norm_err = rel_rms(got, want);
  std::printf("gated rmsnorm: rel RMS %.2e\n", norm_err);
  if (!(norm_err < 2e-3)) {
    std::fprintf(stderr, "[FAIL] gated rmsnorm error above 2e-3\n");
    return false;
  }
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  const bool ok = run(sess);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_kda_recurrent\n" : "[FAIL] test_kda_recurrent\n");
  return ok ? 0 : 1;
}
