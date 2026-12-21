// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "onecat/comm.h"
#include "onecat/ops_vision.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
constexpr int kDim = 128, kHeads = 2, kPitch = 136;
constexpr int kRow = kHeads * kDim;
struct Fixture {
  int8_t codes[8 * 256];
  float scales[8];
  half x[3 * kPitch * kRow], qkv[3 * kPitch * kRow];
  half scores[kHeads * kPitch * kPitch], out[kPitch * kRow];
  half gamma[257], mod[9 * 257];
};

float det_val(int idx) {
  uint32_t h = static_cast<uint32_t>(idx) * 2654435761u;
  h ^= h >> 16;
  return (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
}

void cpu_dense_sdpa_ref(const std::vector<half>& input,
                        const std::vector<half>& qw,
                        const std::vector<half>& kw,
                        const std::vector<float>& rope, int batch, int seq,
                        int heads, int kv, int dim, int pairs, float eps,
                        bool interleaved, bool causal,
                        std::vector<float>& out_ref) {
  std::vector<float> q(size_t(batch) * heads * seq * dim);
  std::vector<float> k(size_t(batch) * heads * seq * dim);
  std::vector<float> v(size_t(batch) * heads * seq * dim);
  for (int b = 0; b < batch; ++b) {
    for (int t = 0; t < seq; ++t) {
      const int row = (b * seq + t) * (heads + 2 * kv);
      for (int h = 0; h < heads; ++h) {
        const int qi = interleaved ? h * 3 : h;
        const int ki = interleaved ? qi + 1 : heads + h / (heads / kv);
        const int vi = interleaved ? qi + 2 : ki + kv;
        const size_t dst_off =
            (size_t(b) * heads + h) * seq * dim + size_t(t) * dim;
        for (int d = 0; d < dim; ++d) {
          v[dst_off + d] = __half2float(input[(row + vi) * dim + d]);
        }
        for (int p = 0; p < 2; ++p) {
          const int si = p ? ki : qi;
          const auto& w = p ? kw : qw;
          auto& dst = p ? k : q;
          double ss = 0.0;
          for (int d = 0; d < dim; ++d) {
            double x = __half2float(input[(row + si) * dim + d]);
            ss += x * x;
          }
          float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
          std::vector<float> tmp(dim);
          for (int d = 0; d < dim; ++d) {
            float x = __half2float(input[(row + si) * dim + d]);
            float ww = w.empty() ? 1.0f : __half2float(w[d]);
            tmp[d] = x * ww;
          }
          for (int d = 0; d < dim; ++d) {
            float a = tmp[d];
            if (d < pairs * 2) {
              bool lo = d < pairs;
              int other = lo ? (d + pairs) : (d - pairs);
              int pidx = lo ? d : (d - pairs);
              float c = rope[2 * (t * pairs + pidx)];
              float s = rope[2 * (t * pairs + pidx) + 1];
              a = a * c + (lo ? -tmp[other] : tmp[other]) * s;
            }
            dst[dst_off + d] = __half2float(__float2half_rn(a * inv));
          }
        }
      }
    }
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
  out_ref.assign(size_t(batch) * seq * heads * dim, 0.0f);
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      const size_t bh_off = (size_t(b) * heads + h) * seq * dim;
      for (int qt = 0; qt < seq; ++qt) {
        const int end = causal ? (qt + 1) : seq;
        std::vector<float> sc(end);
        float mx = -1e30f;
        for (int kt = 0; kt < end; ++kt) {
          double dot = 0.0;
          for (int d = 0; d < dim; ++d) {
            dot += double(q[bh_off + qt * dim + d]) *
                   double(k[bh_off + kt * dim + d]);
          }
          sc[kt] = static_cast<float>(dot) * scale;
          mx = std::max(mx, sc[kt]);
        }
        double z = 0.0;
        for (int kt = 0; kt < end; ++kt) {
          sc[kt] = std::exp(sc[kt] - mx);
          z += sc[kt];
        }
        const size_t out_off = ((size_t(b) * seq + qt) * heads + h) * dim;
        for (int d = 0; d < dim; ++d) {
          double acc = 0.0;
          for (int kt = 0; kt < end; ++kt) {
            acc += (sc[kt] / z) * double(v[bh_off + kt * dim + d]);
          }
          out_ref[out_off + d] = static_cast<float>(acc);
        }
      }
    }
  }
}

bool check_sdpa_case(OnecatSession session, OnecatStream stream, int batch,
                     int seq, int heads, int kv, int dim, int pairs,
                     bool interleaved, bool causal, bool null_scores) {
  const size_t in_n = size_t(batch) * seq * (heads + 2 * kv) * dim;
  const size_t qkv_n = 3 * size_t(batch) * heads * seq * dim;
  const size_t out_n = size_t(batch) * seq * heads * dim;
  std::vector<half> h_in(in_n);
  for (size_t i = 0; i < in_n; ++i)
    h_in[i] = __float2half_rn(det_val(static_cast<int>(i) + 17));
  std::vector<half> h_qw, h_kw;
  if (!interleaved) {
    h_qw.resize(dim);
    h_kw.resize(dim);
    for (int d = 0; d < dim; ++d) {
      h_qw[d] = __float2half_rn(0.8f + 0.4f * det_val(d + 101));
      h_kw[d] = __float2half_rn(0.8f + 0.4f * det_val(d + 211));
    }
  }
  std::vector<float> h_rope;
  if (pairs > 0) {
    h_rope.resize(size_t(seq) * pairs * 2);
    for (int t = 0; t < seq; ++t) {
      for (int p = 0; p < pairs; ++p) {
        float ang = 0.03f * t * (p + 1);
        h_rope[2 * (t * pairs + p)] = std::cos(ang);
        h_rope[2 * (t * pairs + p) + 1] = std::sin(ang);
      }
    }
  }

  half *d_in = nullptr, *d_qw = nullptr, *d_kw = nullptr, *d_qkv = nullptr,
       *d_out = nullptr;
  float* d_rope = nullptr;
  if (cudaMalloc(&d_in, in_n * 2) != cudaSuccess ||
      cudaMalloc(&d_qkv, qkv_n * 2) != cudaSuccess ||
      cudaMalloc(&d_out, out_n * 2) != cudaSuccess)
    return false;
  cudaMemcpy(d_in, h_in.data(), in_n * 2, cudaMemcpyHostToDevice);
  if (!h_qw.empty()) {
    cudaMalloc(&d_qw, dim * 2);
    cudaMalloc(&d_kw, dim * 2);
    cudaMemcpy(d_qw, h_qw.data(), dim * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kw, h_kw.data(), dim * 2, cudaMemcpyHostToDevice);
  }
  if (!h_rope.empty()) {
    cudaMalloc(&d_rope, h_rope.size() * 4);
    cudaMemcpy(d_rope, h_rope.data(), h_rope.size() * 4,
               cudaMemcpyHostToDevice);
  }
  half* d_scores = nullptr;
  if (!null_scores) {
    cudaMalloc(&d_scores,
               size_t(batch) * heads * seq * ((seq + 7) & ~7) * sizeof(half));
  }
  OnecatStatus st = onecat_vision_dense_sdpa(
      session, d_in, d_qw, d_kw, d_rope, d_qkv, d_scores, d_out, batch, seq,
      heads, kv, dim, pairs, 1e-5f, interleaved, causal, stream);
  if (st != ONECAT_OK || onecat_stream_sync(stream) != ONECAT_OK) {
    std::fprintf(stderr, "sdpa launch/sync failed (st=%d)\n", int(st));
    return false;
  }
  std::vector<half> h_out(out_n);
  cudaMemcpy(h_out.data(), d_out, out_n * 2, cudaMemcpyDeviceToHost);

  std::vector<float> ref;
  cpu_dense_sdpa_ref(h_in, h_qw, h_kw, h_rope, batch, seq, heads, kv, dim,
                     pairs, 1e-5f, interleaved, causal, ref);
  float max_err = 0.0f;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < out_n; ++i) {
    float g = __half2float(h_out[i]);
    float r = ref[i];
    max_err = std::max(max_err, std::abs(g - r));
    dot += double(g) * double(r);
    na += double(g) * double(g);
    nb += double(r) * double(r);
  }
  double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);

  cudaFree(d_in);
  cudaFree(d_qkv);
  cudaFree(d_out);
  if (d_qw) cudaFree(d_qw);
  if (d_kw) cudaFree(d_kw);
  if (d_rope) cudaFree(d_rope);
  if (d_scores) cudaFree(d_scores);

  if (!(max_err < 2e-3f && cos_sim > 0.99999)) {
    std::fprintf(stderr,
                 "sdpa parity FAIL (B=%d S=%d H=%d KV=%d D=%d P=%d inter=%d "
                 "causal=%d): max_err=%.6f cos=%.8f\n",
                 batch, seq, heads, kv, dim, pairs, int(interleaved),
                 int(causal), max_err, cos_sim);
    return false;
  }
  return true;
}

}  // namespace

#define CHECK(expr)                                                  \
  do {                                                               \
    if (!(expr)) {                                                   \
      std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
      return 1;                                                      \
    }                                                                \
  } while (0)

int main() {
  OnecatSession session = nullptr;
  CHECK(onecat_session_create(0, &session) == ONECAT_OK);
  const auto stream = onecat_session_compute_stream(session);
  Fixture* f = nullptr;
  CHECK(cudaMallocManaged(&f, sizeof(Fixture)) == cudaSuccess);

  // A constant group is invariant under the normalized H4 tensor product.
  // Run the vectorized size first so the scalar case cannot reuse its output.
  for (int rows : {8, 3}) {
    std::fill_n(f->codes, rows * 256, int8_t(rows));
    for (int r = 0; r < rows; ++r) f->scales[r] = float(r + 1);
    CHECK(onecat_convrot_i8_unpack(f->codes, f->scales, f->out, rows, 256,
                                   stream) == ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);
    for (int i = 0; i < rows * 256; ++i)
      CHECK(__half2float(f->out[i]) == rows * (i / 256 + 1));
  }

  // Test both scalar (width=257) and vectorized vec8 (width=5376) segment ops.
  for (int w : {257, 5376}) {
    std::vector<half> hx(3 * w, __float2half(1.f));
    std::vector<half> hgamma(w, __float2half(1.f));
    std::vector<half> hmod(9 * w, __float2half(0.f));
    std::fill_n(hmod.data() + 2 * w, w, __float2half(-1.f));
    std::fill_n(hmod.data() + 6 * w, 3 * w, __float2half(1.f));
    half *dx = nullptr, *dg = nullptr, *dm = nullptr, *dy = nullptr;
    CHECK(cudaMalloc(&dx, hx.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dg, hgamma.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dm, hmod.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dy, hx.size() * 2) == cudaSuccess);
    CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dg, hgamma.data(), hgamma.size() * 2,
                     cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dm, hmod.data(), hmod.size() * 2,
                     cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(onecat_vision_segment_rms(dx, dg, dm, dy, 3, w, 1, 1e-5f, stream) ==
          ONECAT_OK);
    CHECK(onecat_vision_segment_add(dy, dx, dm + 2 * w, 3, w, 1, stream) ==
          ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);
    std::vector<half> hout(3 * w);
    CHECK(cudaMemcpy(hout.data(), dy, hout.size() * 2,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < 3 * w; ++i)
      CHECK(__half2float(hout[i]) == (i < w ? 4.f : 0.f));
    cudaFree(dx);
    cudaFree(dg);
    cudaFree(dm);
    cudaFree(dy);
  }

  // Zero Q and K yield uniform attention. Only the last V is nonzero.
  for (int seq : {128, 131}) {
    std::fill_n(f->x, 3 * seq * kRow, __float2half(0.f));
    for (int i = 0; i < kRow; ++i)
      f->x[(3 * seq - 1) * kRow + i] =
          __float2half(float(seq * (1 + i / kDim)));
    for (auto fn :
         {onecat_vision_dense_sdpa, onecat_vision_dense_sdpa_padded}) {
      std::fill_n(f->out, seq * kRow, __float2half(-1.f));
      CHECK(fn(session, f->x, nullptr, nullptr, nullptr, f->qkv, f->scores,
               f->out, 1, seq, kHeads, kHeads, kDim, 0, 1e-5f, false, false,
               stream) == ONECAT_OK);
      CHECK(onecat_stream_sync(stream) == ONECAT_OK);
      for (int i = 0; i < seq * kRow; ++i)
        CHECK(std::abs(__half2float(f->out[i]) - (1 + i % kRow / kDim)) <
              0.002f);
    }
  }

  // Full numerical parity against FP64 CPU reference for SM70 FlashAttention-2:
  // 1) DiT bidirectional D=128, odd seq=131, RoPE pairs=48, QK-norm, null scores
  CHECK(check_sdpa_case(session, stream, 1, 131, 4, 4, 128, 48, false, false,
                        true));
  // 2) Text causal GQA D=128, seq=97, RoPE pairs=64, QK-norm, null scores
  CHECK(check_sdpa_case(session, stream, 1, 97, 8, 2, 128, 64, false, true,
                        true));
  // 3) VAE bidirectional interleaved D=64, batch=2, seq=261, RoPE pairs=16
  CHECK(check_sdpa_case(session, stream, 2, 261, 4, 4, 64, 16, true, false,
                        true));
  // 4) Short seq < BN (seq=19), causal & non-causal
  CHECK(check_sdpa_case(session, stream, 1, 19, 2, 2, 128, 48, false, false,
                        true));
  CHECK(check_sdpa_case(session, stream, 1, 19, 2, 2, 128, 64, false, true,
                        true));

  // 5) Fused segment_add_rms single-GPU (both vec8 width=5376 and scalar 257)
  for (int w : {257, 5376}) {
    constexpr int rows = 5;
    constexpr int prefix = 2;
    std::vector<half> h_res(rows * w), h_upd(rows * w), h_gate(7 * w),
        h_gamma(w), h_mod(8 * w);
    for (int i = 0; i < rows * w; ++i) {
      h_res[i] = __float2half_rn(det_val(i + 3));
      h_upd[i] = __float2half_rn(det_val(i + 97));
    }
    for (int i = 0; i < 7 * w; ++i)
      h_gate[i] = __float2half_rn(0.5f + 0.3f * det_val(i + 31));
    for (int i = 0; i < w; ++i)
      h_gamma[i] = __float2half_rn(0.8f + 0.4f * det_val(i + 53));
    for (int i = 0; i < 8 * w; ++i)
      h_mod[i] = __float2half_rn(0.2f * det_val(i + 71));

    half *d_res = nullptr, *d_upd = nullptr, *d_gate = nullptr,
         *d_gamma = nullptr, *d_mod = nullptr;
    CHECK(cudaMalloc(&d_res, h_res.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&d_upd, h_upd.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&d_gate, h_gate.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&d_gamma, h_gamma.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&d_mod, h_mod.size() * 2) == cudaSuccess);
    cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 2,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_mod, h_mod.data(), h_mod.size() * 2, cudaMemcpyHostToDevice);

    OnecatCommSegmentRmsDesc desc{};
    desc.hidden_inout = d_upd;
    desc.residual_inout = d_res;
    desc.gate = d_gate;
    desc.norm_weight = d_gamma;
    desc.modulation = d_mod;
    desc.num_tokens = rows;
    desc.hidden_size = w;
    desc.prefix = prefix;
    desc.eps = 1e-5f;
    desc.sp_residual = false;
    CHECK(onecat_comm_all_reduce_segment_rms_fp16(nullptr, &desc, stream) ==
          ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);

    std::vector<half> got_res(rows * w), got_norm(rows * w);
    cudaMemcpy(got_res.data(), d_res, got_res.size() * 2,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(got_norm.data(), d_upd, got_norm.size() * 2,
               cudaMemcpyDeviceToHost);

    for (int r = 0; r < rows; ++r) {
      double sq = 0.0;
      std::vector<float> r_ref(w);
      const int g_off = (r < prefix) ? (6 * w) : 0;
      for (int c = 0; c < w; ++c) {
        float v = __half2float(h_res[r * w + c]) +
                  __half2float(h_gate[g_off + c]) *
                      __half2float(h_upd[r * w + c]);
        float hv = __half2float(__float2half_rn(v));
        r_ref[c] = hv;
        sq += double(hv) * double(hv);
        CHECK(std::abs(__half2float(got_res[r * w + c]) - hv) <= 1e-3f);
      }
      float inv = 1.0f / std::sqrt(static_cast<float>(sq / w) + 1e-5f);
      for (int c = 0; c < w; ++c) {
        float y = r_ref[c] * inv * __half2float(h_gamma[c]);
        y = y * (1.0f + __half2float(h_mod[g_off + w + c])) +
            __half2float(h_mod[g_off + c]);
        CHECK(std::abs(__half2float(got_norm[r * w + c]) - y) <= 2e-3f);
      }
    }
    cudaFree(d_res);
    cudaFree(d_upd);
    cudaFree(d_gate);
    cudaFree(d_gamma);
    cudaFree(d_mod);
  }

  // 6) Multi-GPU NVLink SP path vs PCIe/non-SP fallback parity (when >= 2 GPUs)
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count >= 2) {
    const int W = (dev_count >= 4) ? 4 : 2;
    std::vector<OnecatSession> sessions(W, nullptr);
    std::vector<OnecatComm> comms(W, nullptr);
    for (int r = 0; r < W; ++r)
      CHECK(onecat_session_create(r, &sessions[r]) == ONECAT_OK);
    CHECK(onecat_comm_create_local_p2p(sessions.data(), W, comms.data()) ==
          ONECAT_OK);

    // Odd row count not divisible by W (tests tail shard bounds cleanly).
    constexpr int rows = 131;
    constexpr int w = 5376;
    constexpr int prefix = 19;
    std::vector<half> h_res0(rows * w), h_gate(7 * w), h_gamma(w),
        h_mod(8 * w);
    std::vector<std::vector<half>> h_part1(W, std::vector<half>(rows * w));
    std::vector<std::vector<half>> h_part2(W, std::vector<half>(rows * w));
    for (int i = 0; i < rows * w; ++i) {
      h_res0[i] = __float2half_rn(det_val(i + 5));
      for (int r = 0; r < W; ++r) {
        h_part1[r][i] = __float2half_rn(det_val(i * (r + 1) + 13) * 0.25f);
        h_part2[r][i] = __float2half_rn(det_val(i * (r + 2) + 41) * 0.25f);
      }
    }
    for (int i = 0; i < 7 * w; ++i)
      h_gate[i] = __float2half_rn(0.4f + 0.2f * det_val(i + 7));
    for (int i = 0; i < w; ++i)
      h_gamma[i] = __float2half_rn(0.9f + 0.2f * det_val(i + 11));
    for (int i = 0; i < 8 * w; ++i)
      h_mod[i] = __float2half_rn(0.15f * det_val(i + 23));

    auto run_mode = [&](bool sp_mode, std::vector<half>& out_norm1,
                        std::vector<half>& out_res2) {
      std::vector<half*> d_res(W), d_hid(W), d_p2(W), d_gate(W), d_gam(W),
          d_mod(W);
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(r);
        cudaMalloc(&d_res[r], rows * w * 2);
        cudaMalloc(&d_hid[r], rows * w * 2);
        cudaMalloc(&d_p2[r], rows * w * 2);
        cudaMalloc(&d_gate[r], h_gate.size() * 2);
        cudaMalloc(&d_gam[r], h_gamma.size() * 2);
        cudaMalloc(&d_mod[r], h_mod.size() * 2);
        cudaMemcpy(d_res[r], h_res0.data(), rows * w * 2,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_hid[r], h_part1[r].data(), rows * w * 2,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2[r], h_part2[r].data(), rows * w * 2,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_gate[r], h_gate.data(), h_gate.size() * 2,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_gam[r], h_gamma.data(), h_gamma.size() * 2,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_mod[r], h_mod.data(), h_mod.size() * 2,
                   cudaMemcpyHostToDevice);
      }
      // Step 1: Fused AR + add + norm (SP when sp_mode, fallback when !sp_mode)
      {
        std::vector<std::thread> ths;
        for (int r = 0; r < W; ++r) {
          ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            OnecatCommSegmentRmsDesc d{};
            d.hidden_inout = d_hid[r];
            d.residual_inout = d_res[r];
            d.gate = d_gate[r];
            d.norm_weight = d_gam[r];
            d.modulation = d_mod[r];
            d.num_tokens = rows;
            d.hidden_size = w;
            d.prefix = prefix;
            d.eps = 1e-5f;
            d.sp_residual = sp_mode;
            auto st = onecat_comm_all_reduce_segment_rms_fp16(
                comms[r], &d, onecat_session_compute_stream(sessions[r]));
            if (st != ONECAT_OK) std::abort();
            onecat_stream_sync(onecat_session_compute_stream(sessions[r]));
          });
        }
        for (auto& t : ths) t.join();
      }
      out_norm1.resize(rows * w);
      cudaSetDevice(W - 1);
      cudaMemcpy(out_norm1.data(), d_hid[W - 1], rows * w * 2,
                 cudaMemcpyDeviceToHost);

      // Step 2: Finalize AR + add (norm_weight == NULL -> full replicated res)
      {
        std::vector<std::thread> ths;
        for (int r = 0; r < W; ++r) {
          ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            OnecatCommSegmentRmsDesc d{};
            d.hidden_inout = d_p2[r];
            d.residual_inout = d_res[r];
            d.gate = d_gate[r];
            d.norm_weight = nullptr;
            d.modulation = nullptr;
            d.num_tokens = rows;
            d.hidden_size = w;
            d.prefix = prefix;
            d.eps = 1e-5f;
            d.sp_residual = sp_mode;
            auto st = onecat_comm_all_reduce_segment_rms_fp16(
                comms[r], &d, onecat_session_compute_stream(sessions[r]));
            if (st != ONECAT_OK) std::abort();
            onecat_stream_sync(onecat_session_compute_stream(sessions[r]));
          });
        }
        for (auto& t : ths) t.join();
      }
      out_res2.resize(rows * w);
      cudaSetDevice(W - 1);
      cudaMemcpy(out_res2.data(), d_res[W - 1], rows * w * 2,
                 cudaMemcpyDeviceToHost);
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(r);
        cudaFree(d_res[r]);
        cudaFree(d_hid[r]);
        cudaFree(d_p2[r]);
        cudaFree(d_gate[r]);
        cudaFree(d_gam[r]);
        cudaFree(d_mod[r]);
      }
    };

    std::vector<half> sp_norm1, sp_res2, fb_norm1, fb_res2;
    run_mode(true, sp_norm1, sp_res2);
    run_mode(false, fb_norm1, fb_res2);
    for (int i = 0; i < rows * w; ++i) {
      CHECK(std::abs(__half2float(sp_norm1[i]) - __half2float(fb_norm1[i])) <=
            2e-3f);
      CHECK(std::abs(__half2float(sp_res2[i]) - __half2float(fb_res2[i])) <=
            2e-3f);
    }
    for (int r = 0; r < W; ++r) {
      onecat_comm_destroy(comms[r]);
      onecat_session_destroy(sessions[r]);
    }
    cudaSetDevice(0);
  }

  CHECK(cudaFree(f) == cudaSuccess);
  onecat_session_destroy(session);
  return 0;
}
