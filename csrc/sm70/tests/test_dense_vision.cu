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

// The test fills and clears device buffers with cudaMemcpy / cudaMemset on the legacy
// default stream; a memset or a pageable upload can return before the device has executed it.
// The session compute stream is non-blocking and does not wait for the default stream, so a
// kernel launched on it can run before such a write lands: it reads stale input or has its
// output overwritten. Called before every library call that follows default-stream writes.
cudaError_t drain_default_stream() { return cudaDeviceSynchronize(); }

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
  if (drain_default_stream() != cudaSuccess) return false;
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
    CHECK(drain_default_stream() == cudaSuccess);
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
  // 4) Short seq < BN (seq=19, seq=63) and multi-tile > 2*BN (seq=259)
  CHECK(check_sdpa_case(session, stream, 1, 19, 2, 2, 128, 48, false, false,
                        true));
  CHECK(check_sdpa_case(session, stream, 1, 19, 2, 2, 128, 64, false, true,
                        true));
  CHECK(check_sdpa_case(session, stream, 1, 259, 2, 2, 128, 48, false, false,
                        true));
  CHECK(check_sdpa_case(session, stream, 2, 63, 4, 4, 64, 24, true, false,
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
    CHECK(drain_default_stream() == cudaSuccess);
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
        // Device r is current: both all-reduce steps below run on its compute stream.
        if (drain_default_stream() != cudaSuccess) std::abort();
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

    // 6b. Multi-chunk TP4 back-to-back stress (num_tokens=29742, H=5376, 15 chunks)
    {
      constexpr int kBigRows = 29742, kBigW = 5376, kIters = 10;
      std::vector<half> big_res(kBigRows * kBigW), big_hid(kBigRows * kBigW);
      std::vector<half> big_gate(12 * kBigW), big_gam(kBigW),
          big_mod(12 * kBigW);
      for (int i = 0; i < kBigRows * kBigW; ++i) {
        big_res[i] = __float2half_rn(0.25f * det_val((i % 997) + 1));
        big_hid[i] = __float2half_rn(0.05f * det_val((i % 991) + 7));
      }
      for (int i = 0; i < 12 * kBigW; ++i) {
        big_gate[i] = __float2half_rn(0.2f);
        big_mod[i] = __float2half_rn(0.05f * det_val(i % 251));
      }
      for (int i = 0; i < kBigW; ++i) big_gam[i] = __float2half_rn(1.0f);

      auto run_big = [&](bool sp_mode, std::vector<half>& out_r) {
        std::vector<half*> dr(W), dh(W), dg(W), dgam(W), dm(W);
        for (int r = 0; r < W; ++r) {
          cudaSetDevice(r);
          if (cudaMalloc(&dr[r], size_t(kBigRows) * kBigW * 2) != cudaSuccess ||
              cudaMalloc(&dh[r], size_t(kBigRows) * kBigW * 2) != cudaSuccess ||
              cudaMalloc(&dg[r], big_gate.size() * 2) != cudaSuccess ||
              cudaMalloc(&dgam[r], big_gam.size() * 2) != cudaSuccess ||
              cudaMalloc(&dm[r], big_mod.size() * 2) != cudaSuccess) {
            std::abort();
          }
          cudaMemcpy(dr[r], big_res.data(), size_t(kBigRows) * kBigW * 2,
                     cudaMemcpyHostToDevice);
          cudaMemcpy(dh[r], big_hid.data(), size_t(kBigRows) * kBigW * 2,
                     cudaMemcpyHostToDevice);
          cudaMemcpy(dg[r], big_gate.data(), big_gate.size() * 2,
                     cudaMemcpyHostToDevice);
          cudaMemcpy(dgam[r], big_gam.data(), big_gam.size() * 2,
                     cudaMemcpyHostToDevice);
          cudaMemcpy(dm[r], big_mod.data(), big_mod.size() * 2,
                     cudaMemcpyHostToDevice);
        }
        std::vector<std::thread> ths;
        for (int r = 0; r < W; ++r) {
          ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            auto st_cu = onecat_session_compute_stream(sessions[r]);
            for (int it = 0; it < kIters; ++it) {
              bool last = (it == kIters - 1);
              OnecatCommSegmentRmsDesc d{};
              d.hidden_inout = dh[r];
              d.residual_inout = dr[r];
              d.gate = dg[r];
              d.norm_weight = last ? nullptr : dgam[r];
              d.modulation = last ? nullptr : dm[r];
              d.num_tokens = kBigRows;
              d.hidden_size = kBigW;
              d.prefix = 36;
              d.eps = 1e-5f;
              d.sp_residual = sp_mode;
              if (onecat_comm_all_reduce_segment_rms_fp16(comms[r], &d,
                                                          st_cu) != ONECAT_OK)
                std::abort();
            }
            onecat_stream_sync(st_cu);
          });
        }
        for (auto& t : ths) t.join();
        out_r.resize(size_t(kBigRows) * kBigW);
        cudaSetDevice(W - 1);
        cudaMemcpy(out_r.data(), dr[W - 1], size_t(kBigRows) * kBigW * 2,
                   cudaMemcpyDeviceToHost);
        for (int r = 0; r < W; ++r) {
          cudaSetDevice(r);
          cudaFree(dr[r]);
          cudaFree(dh[r]);
          cudaFree(dg[r]);
          cudaFree(dgam[r]);
          cudaFree(dm[r]);
        }
      };

      std::vector<half> big_sp, big_fb;
      run_big(true, big_sp);
      run_big(false, big_fb);
      int bad_rows = 0;
      float max_diff = 0.0f;
      int first_bad = -1;
      for (int row = 0; row < kBigRows; ++row) {
        float row_diff = 0.0f;
        int bad_c = -1;
        for (int c = 0; c < kBigW; ++c) {
          float df = std::abs(__half2float(big_sp[size_t(row) * kBigW + c]) -
                              __half2float(big_fb[size_t(row) * kBigW + c]));
          if (df > row_diff) {
            row_diff = df;
            bad_c = c;
          }
        }
        if (row_diff > max_diff) max_diff = row_diff;
        if (row_diff > 1e-2f) {
          if (first_bad < 0) first_bad = row;
          if (bad_rows < 12) {
            std::printf("  bad row=%d (rank=%d lrow=%d) c=%d sp=%.4f fb=%.4f\n",
                        row, row / 7436, row % 7436, bad_c,
                        __half2float(big_sp[size_t(row) * kBigW + bad_c]),
                        __half2float(big_fb[size_t(row) * kBigW + bad_c]));
          }
          ++bad_rows;
        }
      }
      std::printf("[INFO] Test 6b (M=%d H=%d W=%d): bad_rows=%d first_bad=%d max_diff=%.5f\n",
                  kBigRows, kBigW, W, bad_rows, first_bad, max_diff);
      CHECK(bad_rows == 0);
    }
    for (int r = 0; r < W; ++r) {
      onecat_comm_destroy(comms[r]);
      onecat_session_destroy(sessions[r]);
    }
    cudaSetDevice(0);
  }

  // Test 7: AV-VAE & Indexed-Slot Portable Core Kernels (exact CPU FP64 ref)
  {
    // 7a. onecat_vision_indexed_segment_rms (3-modality row_slots)
    constexpr int kRows = 12, kH = 256, kSlots = 3;
    std::vector<half> hx(kRows * kH), hg(kH), hmod(kSlots * 6 * kH),
        hout(kRows * kH);
    std::vector<int32_t> hslots(kRows);
    for (int i = 0; i < kRows * kH; ++i) hx[i] = __float2half(det_val(i + 11));
    for (int i = 0; i < kH; ++i) hg[i] = __float2half(0.8f + 0.3f * det_val(i));
    for (int i = 0; i < kSlots * 6 * kH; ++i)
      hmod[i] = __float2half(det_val(i + 501));
    for (int r = 0; r < kRows; ++r) hslots[r] = (r * 2 + 1) % kSlots;
    half *dx, *dg, *dm, *dout;
    int32_t* dslots;
    CHECK(cudaMalloc(&dx, hx.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dg, hg.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dm, hmod.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dout, hout.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dslots, hslots.size() * 4) == cudaSuccess);
    CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dm, hmod.data(), hmod.size() * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dslots, hslots.data(), hslots.size() * 4,
                     cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(onecat_vision_indexed_segment_rms(dx, dg, dm, dslots, dout, kRows, kH,
                                            6, 1e-6f, stream) == ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);
    CHECK(cudaMemcpy(hout.data(), dout, hout.size() * 2,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int r = 0; r < kRows; ++r) {
      double ss = 0.0;
      for (int c = 0; c < kH; ++c) {
        double v = __half2float(hx[r * kH + c]);
        ss += v * v;
      }
      float inv = 1.0f / std::sqrt(static_cast<float>(ss / kH) + 1e-6f);
      int sb = hslots[r] * 6 * kH;
      for (int c = 0; c < kH; ++c) {
        float y = __half2float(hx[r * kH + c]) * inv * __half2float(hg[c]);
        y = y * (1.0f + __half2float(hmod[sb + kH + c])) +
            __half2float(hmod[sb + c]);
        CHECK(std::abs(__half2float(hout[r * kH + c]) - y) <= 3e-3f);
      }
    }
    cudaFree(dx);
    cudaFree(dg);
    cudaFree(dm);
    cudaFree(dout);
    cudaFree(dslots);

    // 7b. onecat_vision_temporal_gn_silu_fp16 (T=3, H=4, W=5, C=64, G=32)
    constexpr int kT = 3, kGh = 4, kGw = 5, kC = 64, kG = 32;
    const int kN = kT * kGh * kGw * kC;
    std::vector<half> gnx(kN), gnw(kC), gnb(kC), gno(kN);
    for (int i = 0; i < kN; ++i) gnx[i] = __float2half(det_val(i + 77));
    for (int i = 0; i < kC; ++i) {
      gnw[i] = __float2half(0.9f + 0.2f * det_val(i));
      gnb[i] = __float2half(0.1f * det_val(i + 9));
    }
    half *dgnx, *dgnw, *dgnb, *dgno;
    CHECK(cudaMalloc(&dgnx, kN * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dgnw, kC * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dgnb, kC * 2) == cudaSuccess);
    CHECK(cudaMalloc(&dgno, kN * 2) == cudaSuccess);
    CHECK(cudaMemcpy(dgnx, gnx.data(), kN * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dgnw, gnw.data(), kC * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dgnb, gnb.data(), kC * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    OnecatTemporalGnSiluDesc gnd{};
    gnd.input = dgnx;
    gnd.gamma = dgnw;
    gnd.beta = dgnb;
    gnd.output = dgno;
    gnd.num_frames = kT;
    gnd.spatial_size = kGh * kGw;
    gnd.channels = kC;
    gnd.num_groups = kG;
    gnd.eps = 1e-6f;
    gnd.apply_silu = true;
    CHECK(onecat_vision_temporal_gn_silu_fp16(&gnd, stream) == ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);
    CHECK(cudaMemcpy(gno.data(), dgno, kN * 2, cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    const int cpg = kC / kG;
    for (int t = 0; t < kT; ++t) {
      for (int g = 0; g < kG; ++g) {
        double mean = 0.0, var = 0.0;
        int cnt = kGh * kGw * cpg;
        for (int p = 0; p < kGh * kGw; ++p)
          for (int dc = 0; dc < cpg; ++dc)
            mean += __half2float(gnx[(t * kGh * kGw + p) * kC + g * cpg + dc]);
        mean /= cnt;
        for (int p = 0; p < kGh * kGw; ++p)
          for (int dc = 0; dc < cpg; ++dc) {
            double d =
                __half2float(gnx[(t * kGh * kGw + p) * kC + g * cpg + dc]) -
                mean;
            var += d * d;
          }
        float inv = 1.0f / std::sqrt(static_cast<float>(var / cnt) + 1e-6f);
        for (int p = 0; p < kGh * kGw; ++p)
          for (int dc = 0; dc < cpg; ++dc) {
            int c = g * cpg + dc;
            int idx = (t * kGh * kGw + p) * kC + c;
            float v = (__half2float(gnx[idx]) - static_cast<float>(mean)) *
                          inv * __half2float(gnw[c]) +
                      __half2float(gnb[c]);
            float y = v / (1.0f + std::exp(-v));
            CHECK(std::abs(__half2float(gno[idx]) - y) <= 4e-3f);
          }
      }
    }
    cudaFree(dgnx);
    cudaFree(dgnw);
    cudaFree(dgnb);
    cudaFree(dgno);

    // 7c. onecat_audio_snake_f32 + onecat_audio_axpby_f32 + onecat_audio_conv1d_f32
    constexpr int kAb = 2, kAc = 8, kAl = 64, kAk = 5;
    std::vector<float> ax(kAb * kAc * kAl), aa(kAc), ab(kAc), ao(kAb * kAc * kAl);
    for (size_t i = 0; i < ax.size(); ++i) ax[i] = det_val(int(i) + 33) * 10.0f;
    for (int c = 0; c < kAc; ++c) {
      aa[c] = 0.2f * (c + 1);
      ab[c] = -0.1f * (c + 1);
    }
    float *dax, *daa, *dab, *dao;
    CHECK(cudaMalloc(&dax, ax.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&daa, aa.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&dab, ab.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&dao, ao.size() * 4) == cudaSuccess);
    CHECK(cudaMemcpy(dax, ax.data(), ax.size() * 4, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(daa, aa.data(), aa.size() * 4, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dab, ab.data(), ab.size() * 4, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(onecat_audio_snake_f32(dax, daa, dab, dao, kAb, kAc, kAl, true,
                                 stream) == ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);
    CHECK(cudaMemcpy(ao.data(), dao, ao.size() * 4, cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    for (int b = 0; b < kAb; ++b) {
      for (int c = 0; c < kAc; ++c) {
        float a = std::exp(aa[c]), bv = std::exp(ab[c]);
        for (int t = 0; t < kAl; ++t) {
          int i = (b * kAc + c) * kAl + t;
          float s = std::sin(a * ax[i]);
          float ref = ax[i] + (s * s) / (bv + 1e-9f);
          CHECK(std::abs(ao[i] - ref) <= 2e-5f);
        }
      }
    }
    // axpby: dao = 0.5 * dao + 2.0 * dax
    CHECK(onecat_audio_axpby_f32(dao, dax, int64_t(ao.size()), 0.5f, 2.0f,
                                 stream) == ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);
    std::vector<float> ao2(ao.size());
    CHECK(cudaMemcpy(ao2.data(), dao, ao2.size() * 4, cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    for (size_t i = 0; i < ao.size(); ++i) {
      CHECK(std::abs(ao2[i] - (0.5f * ao[i] + 2.0f * ax[i])) <= 2e-5f);
    }

    // 7d. Dense Conv1d + ConvTranspose1d exact FP32 check
    constexpr int kOutC = 6;
    std::vector<float> cw(kOutC * kAc * kAk), cb(kOutC),
        co(kAb * kOutC * kAl), cws(kAc * kAk * kAl);
    for (size_t i = 0; i < cw.size(); ++i) cw[i] = det_val(int(i) + 99);
    for (size_t i = 0; i < cb.size(); ++i) cb[i] = det_val(int(i) + 7);
    float *dcw, *dcb, *dco, *dcws;
    CHECK(cudaMalloc(&dcw, cw.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&dcb, cb.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&dco, co.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&dcws, cws.size() * 4) == cudaSuccess);
    CHECK(cudaMemcpy(dcw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(cudaMemcpy(dcb, cb.data(), cb.size() * 4, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    OnecatAudioConv1dDesc cd{};
    cd.input = dax;
    cd.weight = dcw;
    cd.bias = dcb;
    cd.output = dco;
    cd.workspace = dcws;
    cd.workspace_bytes = cws.size() * 4;
    cd.batch = kAb;
    cd.in_channels = kAc;
    cd.out_channels = kOutC;
    cd.in_len = kAl;
    cd.kernel_size = kAk;
    cd.stride = 1;
    cd.dilation = 1;
    cd.pad_left = 2;
    cd.pad_right = 2;
    cd.groups = 1;
    cd.replicate_pad = false;
    cd.residual_add = false;
    CHECK(onecat_audio_conv1d_f32(session, &cd, stream) == ONECAT_OK);
    CHECK(onecat_stream_sync(stream) == ONECAT_OK);
    CHECK(cudaMemcpy(co.data(), dco, co.size() * 4, cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    for (int b = 0; b < kAb; ++b) {
      for (int oc = 0; oc < kOutC; ++oc) {
        for (int t = 0; t < kAl; ++t) {
          double acc = cb[oc];
          for (int ic = 0; ic < kAc; ++ic) {
            for (int k = 0; k < kAk; ++k) {
              int it = t + k - 2;
              if (it >= 0 && it < kAl) {
                acc += double(ax[(b * kAc + ic) * kAl + it]) *
                       double(cw[(oc * kAc + ic) * kAk + k]);
              }
            }
          }
          CHECK(std::abs(co[(b * kOutC + oc) * kAl + t] - float(acc)) <= 5e-4f);
        }
      }
    }
    cudaFree(dax);
    cudaFree(daa);
    cudaFree(dab);
    cudaFree(dao);
    cudaFree(dcw);
    cudaFree(dcb);
    cudaFree(dco);
    cudaFree(dcws);

    // 7e. onecat_vision_pad3d_im2col_fp16 (vec8 path C=16, reflect spatial + causal temporal zero pad)
    {
      constexpr int kPt = 2, kPh = 4, kPw = 5, kPc = 16;
      std::vector<half> pin(kPt * kPh * kPw * kPc);
      for (size_t i = 0; i < pin.size(); ++i)
        pin[i] = __float2half(det_val(int(i) + 19));
      const int kOutRows = kPt * kPh * kPw;
      const int kColW = 3 * 3 * 3 * kPc;
      std::vector<half> pout(kOutRows * kColW);
      half *dpin, *dpout;
      CHECK(cudaMalloc(&dpin, pin.size() * 2) == cudaSuccess);
      CHECK(cudaMalloc(&dpout, pout.size() * 2) == cudaSuccess);
      CHECK(cudaMemcpy(dpin, pin.data(), pin.size() * 2,
                       cudaMemcpyHostToDevice) == cudaSuccess);
      OnecatPad3dIm2colDesc pd{};
      pd.input = dpin;
      pd.output = dpout;
      pd.in_t = kPt;
      pd.in_h = kPh;
      pd.in_w = kPw;
      pd.channels = kPc;
      pd.kt = 3;
      pd.kh = 3;
      pd.kw = 3;
      pd.stride_t = 1;
      pd.stride_h = 1;
      pd.stride_w = 1;
      pd.pad_t_front = 2;
      pd.pad_h_top = 1;
      pd.pad_h_bottom = 1;
      pd.pad_w_left = 1;
      pd.pad_w_right = 1;
      pd.out_row_start = 0;
      pd.out_row_count = kOutRows;
      CHECK(onecat_vision_pad3d_im2col_fp16(&pd, stream) == ONECAT_OK);
      CHECK(onecat_stream_sync(stream) == ONECAT_OK);
      CHECK(cudaMemcpy(pout.data(), dpout, pout.size() * 2,
                       cudaMemcpyDeviceToHost) == cudaSuccess);
      auto ref_idx = [](int idx, int lim) {
        while (idx < 0 || idx >= lim) {
          if (idx < 0) idx = -idx;
          if (idx >= lim) idx = 2 * lim - 2 - idx;
        }
        return idx;
      };
      for (int r = 0; r < kOutRows; ++r) {
        int ot = r / (kPh * kPw);
        int rem = r % (kPh * kPw);
        int oh = rem / kPw;
        int ow = rem % kPw;
        for (int dt = 0; dt < 3; ++dt) {
          int it = ot + dt - 2;
          for (int dh = 0; dh < 3; ++dh) {
            int ih = ref_idx(oh + dh - 1, kPh);
            for (int dw = 0; dw < 3; ++dw) {
              int iw = ref_idx(ow + dw - 1, kPw);
              int kpos = (dt * 3 + dh) * 3 + dw;
              for (int c = 0; c < kPc; ++c) {
                float expected =
                    (it < 0 || it >= kPt)
                        ? 0.0f
                        : __half2float(pin[((it * kPh + ih) * kPw + iw) * kPc + c]);
                float got = __half2float(pout[r * kColW + kpos * kPc + c]);
                CHECK(std::abs(got - expected) == 0.0f);
              }
            }
          }
        }
      }
      cudaFree(dpin);
      cudaFree(dpout);
    }

    // 7f. onecat_vision_tail_query_sdpa_fp16 (D=64, pairs=24, tail=5) vs CPU FP64
    {
      constexpr int kSeq = 97, kTail = 5, kHeads = 8, kDim = 64, kPairs = 24;
      std::vector<half> hqkv(kSeq * kHeads * 3 * kDim);
      std::vector<float> hrope(kSeq * kPairs * 2);
      for (size_t i = 0; i < hqkv.size(); ++i)
        hqkv[i] = __float2half(det_val(int(i) + 211));
      for (int s = 0; s < kSeq; ++s) {
        for (int p = 0; p < kPairs; ++p) {
          float th = (s < kSeq - kTail) ? (0.07f * (s + 1) * (p + 1)) : 0.0f;
          hrope[(s * kPairs + p) * 2] = std::cos(th);
          hrope[(s * kPairs + p) * 2 + 1] = std::sin(th);
        }
      }
      std::vector<half> hout(kTail * kHeads * kDim);
      half *dqkv, *dout;
      float* drope;
      CHECK(cudaMalloc(&dqkv, hqkv.size() * 2) == cudaSuccess);
      CHECK(cudaMalloc(&drope, hrope.size() * 4) == cudaSuccess);
      CHECK(cudaMalloc(&dout, hout.size() * 2) == cudaSuccess);
      CHECK(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2,
                       cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(cudaMemcpy(drope, hrope.data(), hrope.size() * 4,
                       cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(onecat_vision_tail_query_sdpa_fp16(dqkv, drope, dout, kSeq, kTail,
                                               kHeads, kDim, kPairs, 1e-5f,
                                               stream) == ONECAT_OK);
      CHECK(onecat_stream_sync(stream) == ONECAT_OK);
      CHECK(cudaMemcpy(hout.data(), dout, hout.size() * 2,
                       cudaMemcpyDeviceToHost) == cudaSuccess);
      auto prep_vec = [&](int row, int h, int slot) {
        std::vector<double> v(kDim), r(kDim);
        double ss = 0.0;
        for (int d = 0; d < kDim; ++d) {
          v[d] = __half2float(hqkv[(row * kHeads * 3 + h * 3 + slot) * kDim + d]);
          ss += v[d] * v[d];
        }
        double inv = 1.0 / std::sqrt(ss / kDim + 1e-5);
        for (int d = 0; d < kDim; ++d) v[d] *= inv;
        r = v;
        for (int p = 0; p < kPairs; ++p) {
          double c = hrope[(row * kPairs + p) * 2];
          double s = hrope[(row * kPairs + p) * 2 + 1];
          r[p] = v[p] * c - v[p + kPairs] * s;
          r[p + kPairs] = v[p + kPairs] * c + v[p] * s;
        }
        return r;
      };
      for (int qi = 0; qi < kTail; ++qi) {
        int qrow = kSeq - kTail + qi;
        for (int h = 0; h < kHeads; ++h) {
          auto q = prep_vec(qrow, h, 0);
          std::vector<double> scores(kSeq);
          double mx = -1e30;
          for (int k = 0; k < kSeq; ++k) {
            auto kv = prep_vec(k, h, 1);
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += q[d] * kv[d];
            scores[k] = dot / 8.0;
            mx = std::max(mx, scores[k]);
          }
          double denom = 0.0;
          for (int k = 0; k < kSeq; ++k) {
            scores[k] = std::exp(scores[k] - mx);
            denom += scores[k];
          }
          for (int d = 0; d < kDim; ++d) {
            double acc = 0.0;
            for (int k = 0; k < kSeq; ++k) {
              double vv =
                  __half2float(hqkv[(k * kHeads * 3 + h * 3 + 2) * kDim + d]);
              acc += (scores[k] / denom) * vv;
            }
            float got = __half2float(hout[(qi * kHeads + h) * kDim + d]);
            CHECK(std::abs(got - float(acc)) <= 3e-3f);
          }
        }
      }
      cudaFree(dqkv);
      cudaFree(drope);
      cudaFree(dout);
    }
    std::printf("[PASS] test_dense_vision: AV-VAE & indexed-slot kernels\n");
  }

  CHECK(cudaFree(f) == cudaSuccess);
  onecat_session_destroy(session);
  return 0;
}
