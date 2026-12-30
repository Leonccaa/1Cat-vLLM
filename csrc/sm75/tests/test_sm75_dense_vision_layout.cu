// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Dense vision SDPA: q/k/v are [B, H, S, D], the output is [B, S, H, D].
// Host reference in FP32/FP64.

#include "onecat/ops_vision.h"

#include "contract_test.hpp"

#include <algorithm>
#include <cmath>

namespace onecat::vision_detail {
// Internal entry: head widths the public descriptor does not take (256, generic).
OnecatStatus launch_dense_flash_sdpa(const __half* q, const __half* k,
                                     const __half* v, __half* out,
                                     int32_t batch, int32_t seq, int32_t heads,
                                     int32_t dim, bool causal, int32_t cur_dev,
                                     cudaStream_t cu);
}  // namespace onecat::vision_detail

using namespace contract_test;

namespace {

// q/k/v: [B, H, S, D]; returns [B, S, H, D].
std::vector<float> reference(const std::vector<float>& q,
                             const std::vector<float>& k,
                             const std::vector<float>& v, int batch, int seq,
                             int heads, int dim, bool causal) {
  std::vector<float> out(size_t(batch) * seq * heads * dim);
  const double scale = 1.0 / std::sqrt(double(dim));
  for (int b = 0; b < batch; ++b)
    for (int h = 0; h < heads; ++h) {
      const size_t base = (size_t(b) * heads + h) * seq * dim;
      for (int t = 0; t < seq; ++t) {
        const int end = causal ? t + 1 : seq;
        std::vector<double> sc(end);
        double mx = -1e30, z = 0.0;
        for (int c = 0; c < end; ++c) {
          double dot = 0.0;
          for (int d = 0; d < dim; ++d)
            dot += double(q[base + size_t(t) * dim + d]) *
                   double(k[base + size_t(c) * dim + d]);
          sc[c] = dot * scale;
          mx = std::max(mx, sc[c]);
        }
        for (int c = 0; c < end; ++c) z += (sc[c] = std::exp(sc[c] - mx));
        for (int d = 0; d < dim; ++d) {
          double acc = 0.0;
          for (int c = 0; c < end; ++c)
            acc += sc[c] / z * double(v[base + size_t(c) * dim + d]);
          out[((size_t(b) * seq + t) * heads + h) * dim + d] = float(acc);
        }
      }
    }
  return out;
}

bool compare(const std::vector<half>& got, const std::vector<float>& want,
             const char* what, int batch, int seq, int heads, int dim,
             bool causal) {
  float worst = 0.0f;
  for (size_t i = 0; i < want.size(); ++i) {
    const float d = std::fabs(__half2float(got[i]) - want[i]);
    if (!(d <= worst)) worst = d;
  }
  if (worst <= 4e-3f) return true;
  std::fprintf(stderr, "%s B=%d S=%d H=%d D=%d causal=%d: max_err=%g\n", what,
               batch, seq, heads, dim, int(causal), worst);
  return false;
}

// Public descriptor: rows of (heads + 2 * kv) vectors, RMS-normalised q and k.
bool public_case(const Session& s, int batch, int seq, int heads, int kv,
                 int dim, bool causal) {
  Rng rng{uint64_t(batch * 1000003 + seq * 101 + heads * 7 + kv + dim)};
  const int vecs = heads + 2 * kv;
  std::vector<half> in(size_t(batch) * seq * vecs * dim);
  for (auto& x : in) x = __float2half(rng.next(-64, 64) / 64.0f);
  const size_t bhsd = size_t(batch) * heads * seq * dim;
  std::vector<float> q(bhsd), k(bhsd), v(bhsd);
  for (int b = 0; b < batch; ++b)
    for (int t = 0; t < seq; ++t)
      for (int h = 0; h < heads; ++h) {
        const size_t row = (size_t(b) * seq + t) * vecs;
        const int ki = heads + h / (heads / kv);
        const size_t dst = (size_t(b) * heads + h) * seq * dim + size_t(t) * dim;
        for (int p = 0; p < 2; ++p) {
          const size_t src = (row + (p ? ki : h)) * dim;
          double ss = 0.0;
          for (int d = 0; d < dim; ++d) {
            const double x = __half2float(in[src + d]);
            ss += x * x;
          }
          const float inv = 1.0f / std::sqrt(float(ss / dim) + 1e-5f);
          for (int d = 0; d < dim; ++d)
            (p ? k : q)[dst + d] = __half2float(
                __float2half_rn(__half2float(in[src + d]) * inv));
        }
        for (int d = 0; d < dim; ++d)
          v[dst + d] = __half2float(in[(row + ki + kv) * dim + d]);
      }

  DeviceArray<half> d_in(in), qkv(3 * bhsd), out(bhsd, 0xff);
  REQUIRE_OK(onecat_vision_dense_sdpa(
      s.sess, d_in.p, nullptr, nullptr, nullptr, qkv.p, nullptr, out.p, batch,
      seq, heads, kv, dim, 0, 1e-5f, false, causal, s.stream));
  s.sync();
  return compare(out.host(), reference(q, k, v, batch, seq, heads, dim, causal),
                 "public", batch, seq, heads, dim, causal);
}

bool internal_case(const Session& s, int batch, int seq, int heads, int dim,
                   bool causal) {
  Rng rng{uint64_t(seq * 131 + heads * 17 + dim)};
  const size_t n = size_t(batch) * heads * seq * dim;
  std::vector<float> q(n), k(n), v(n);
  std::vector<half> hq(n), hk(n), hv(n);
  for (size_t i = 0; i < n; ++i) {
    hq[i] = __float2half(q[i] = rng.next(-8, 8) / 16.0f);
    hk[i] = __float2half(k[i] = rng.next(-8, 8) / 16.0f);
    hv[i] = __float2half(v[i] = rng.next(-64, 64) / 64.0f);
  }
  DeviceArray<half> d_q(hq), d_k(hk), d_v(hv), out(n, 0xff);
  REQUIRE_OK(onecat::vision_detail::launch_dense_flash_sdpa(
      d_q.p, d_k.p, d_v.p, out.p, batch, seq, heads, dim, causal, 0,
      reinterpret_cast<cudaStream_t>(0)));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  return compare(out.host(), reference(q, k, v, batch, seq, heads, dim, causal),
                 "internal", batch, seq, heads, dim, causal);
}

}  // namespace

int main() {
  Session s;
  int fails = 0, cases = 0;
  const auto tally = [&](bool ok) {
    ++cases;
    if (!ok) ++fails;
  };
  for (int dim : {64, 128})
    for (bool causal : {false, true}) {
      tally(public_case(s, 1, 19, 4, 4, dim, causal));
      tally(public_case(s, 3, 33, 4, 2, dim, causal));
      tally(public_case(s, 2, 16, 1, 1, dim, causal));
      tally(public_case(s, 1, 70, 6, 6, dim, causal));
    }
  for (int dim : {256, 96})
    for (bool causal : {false, true})
      tally(internal_case(s, 2, 21, 3, dim, causal));
  std::printf("dense vision layout: %d of %d cases passed\n", cases - fails,
              cases);
  return fails ? 1 : 0;
}
