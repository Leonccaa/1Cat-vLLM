// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Real-Silicon SM70 1-GPU & 4-GPU Precision, CUDA-Graph
// Replay & Latency Suite for Wave-10b/10c TP4 Kernels:
//   T1 (1-GPU): onecat_dense_fp8_qpn8_chain2_m8 (2-group wo_a->wo_b, M=1,6,12,24)
//   T2 (1-GPU): onecat_spec_draft_attn_invrope_fp16 (split-head H=16, B=1,2)
//   T3 (4-GPU): onecat_dense_fp8_qpn8_qkv_chain_sharded_m8 (TP4, idx=0/1, M=1,6,8,12,16)
//   T4 (4-GPU): onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8 (TP4, E=384/128, I=576)
//   T5 (4-GPU): onecat_dense_fp8_qpn8_sharded_ag_m8 (TP4, main_proj 5120x15360, M=1,6,12,16)
//   T6 (4-GPU): onecat_dense_fp16_compressor_sharded_m8 (TP4, M=1,6,12,16)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

namespace {

std::atomic<int> g_failures{0};

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      g_failures.fetch_add(1);                                         \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_CU(expr)                                                     \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                         \
      g_failures.fetch_add(1);                                             \
      return false;                                                        \
    }                                                                      \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      g_failures.fetch_add(1);                                               \
      return false;                                                          \
    }                                                                        \
  } while (0)

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed)
      : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  inline uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
  }
  inline float uniform(float lo, float hi) {
    const double u =
        static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  bool alloc(size_t n) {
    bytes = (n == 0) ? 256u : n;
    return cudaMalloc(&ptr, bytes) == cudaSuccess;
  }
  bool upload(const void* h, size_t n) {
    return cudaMemcpy(ptr, h, n, cudaMemcpyHostToDevice) == cudaSuccess;
  }
  bool download(void* h, size_t n) const {
    return cudaMemcpy(h, ptr, n, cudaMemcpyDeviceToHost) == cudaSuccess;
  }
};

class SpinBarrier {
 public:
  explicit SpinBarrier(int n) : n_(n) {}
  void wait() {
    std::unique_lock<std::mutex> lk(mu_);
    const int g = gen_;
    if (++cnt_ == n_) {
      cnt_ = 0;
      ++gen_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&]() { return gen_ != g; });
    }
  }

 private:
  int n_;
  int cnt_ = 0;
  int gen_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
};

inline uint8_t rand_fp8_byte(XorShift64& rng) {
  const uint64_t r = rng.next();
  const uint8_t sign = static_cast<uint8_t>((r & 1u) << 7);
  const uint8_t exp = static_cast<uint8_t>(3u + ((r >> 1) % 7u));
  const uint8_t man = static_cast<uint8_t>((r >> 8) & 7u);
  return static_cast<uint8_t>(sign | (exp << 3) | man);
}

inline float fp8_e4m3_to_f32(uint8_t b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int exp = (b >> 3) & 0xFu;
  const int man = b & 0x7u;
  if (exp == 0) return sign * std::ldexp(static_cast<float>(man) / 8.0f, -6);
  return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

void make_fp8_weight(XorShift64& rng, int n, int k, int bn, int bk,
                     std::vector<uint8_t>& codes, std::vector<float>& scales) {
  codes.resize(static_cast<size_t>(n) * k);
  for (auto& c : codes) c = rand_fp8_byte(rng);
  const int n_nb = (n + bn - 1) / bn;
  const int n_kb = (k + bk - 1) / bk;
  scales.resize(static_cast<size_t>(n_nb) * n_kb);
  for (auto& s : scales) s = rng.uniform(0.01f, 0.05f);
}

bool upload_and_prepack_fp8(const std::vector<uint8_t>& h_codes,
                            const std::vector<float>& h_scales, int n, int k,
                            DevBuf& d_qpn, DevBuf& d_sc, OnecatStream stream) {
  DevBuf d_rm;
  CHECK_COND(d_rm.alloc(h_codes.size()) && d_rm.upload(h_codes.data(), h_codes.size()),
             "upload raw fp8");
  CHECK_COND(d_qpn.alloc(h_codes.size()), "alloc qpn8");
  CHECK_COND(d_sc.alloc(h_scales.size() * sizeof(float)) &&
                 d_sc.upload(h_scales.data(), h_scales.size() * sizeof(float)),
             "upload scales");
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_rm.ptr, d_qpn.ptr, 1, n, k, stream));
  CHECK_OK(onecat_stream_sync(stream));
  return true;
}

void cpu_fp8_gemm(const std::vector<half>& a, const std::vector<uint8_t>& c,
                  const std::vector<float>& sc, int m, int n, int k, int bn,
                  int bk, std::vector<half>& out) {
  const int n_kb = (k + bk - 1) / bk;
  out.resize(static_cast<size_t>(m) * n);
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      const int nb = col / bn;
      double acc = 0.0;
      for (int j = 0; j < k; ++j) {
        const float w =
            fp8_e4m3_to_f32(c[static_cast<size_t>(col) * k + j]) *
            sc[static_cast<size_t>(nb) * n_kb + (j / bk)];
        acc += static_cast<double>(__half2float(a[static_cast<size_t>(row) * k + j])) *
               static_cast<double>(w);
      }
      out[static_cast<size_t>(row) * n + col] =
          __float2half_rn(static_cast<float>(acc));
    }
  }
}

bool test_t1_wo_ab_2grp(OnecatSession sess, OnecatStream stream) {
  constexpr int K1 = 4096, N1 = 2048, N2 = 5120, BN = 32, BK = 32;
  XorShift64 rng(0x104101ull);
  std::vector<uint8_t> c1, c2;
  std::vector<float> s1, s2;
  make_fp8_weight(rng, N1, K1, BN, BK, c1, s1);
  make_fp8_weight(rng, N2, N1, BN, BK, c2, s2);
  DevBuf dw1, ds1, dw2, ds2, da, dmid, dout, dws;
  CHECK_COND(upload_and_prepack_fp8(c1, s1, N1, K1, dw1, ds1, stream), "w1");
  CHECK_COND(upload_and_prepack_fp8(c2, s2, N2, N1, dw2, ds2, stream), "w2");
  CHECK_COND(da.alloc(2u * 24u * K1 * 2) && dmid.alloc(24u * N1 * 2) &&
                 dout.alloc(24u * N2 * 2) && dws.alloc(4u * 1024u * 1024u),
             "alloc T1");

  for (int m : {1, 6, 12, 24}) {
    std::vector<half> ha(static_cast<size_t>(2 * m) * K1);
    for (auto& v : ha) v = __float2half_rn(rng.uniform(-0.5f, 0.5f));
    CHECK_OK(onecat_memcpy_h2d_async(da.ptr, ha.data(), ha.size() * 2, stream));
    CHECK_OK(onecat_dense_fp8_qpn8_chain2_m8(
        sess, da.ptr, dw1.ptr, static_cast<const float*>(ds1.ptr), dw2.ptr,
        static_cast<const float*>(ds2.ptr), dmid.ptr, dout.ptr,
        static_cast<float*>(dws.ptr), dws.bytes, m, K1, N1, N2, BN, BK, stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<half> hmid(static_cast<size_t>(m) * N1),
        hout(static_cast<size_t>(m) * N2);
    CHECK_COND(dmid.download(hmid.data(), hmid.size() * 2) &&
                   dout.download(hout.data(), hout.size() * 2),
               "dl T1");

    // Reference: group 0 = ha[0..m*K1) * w1[0..1024), group 1 = ha[m*K1..2m*K1) * w1[1024..2048).
    std::vector<half> rmid(static_cast<size_t>(m) * N1);
    for (int g = 0; g < 2; ++g) {
      std::vector<half> ag(ha.begin() + static_cast<ptrdiff_t>(g * m * K1),
                           ha.begin() + static_cast<ptrdiff_t>((g + 1) * m * K1));
      std::vector<uint8_t> cg(c1.begin() + static_cast<ptrdiff_t>(g * 1024 * K1),
                              c1.begin() + static_cast<ptrdiff_t>((g + 1) * 1024 * K1));
      std::vector<float> sg(s1.begin() + static_cast<ptrdiff_t>(g * 32 * (K1 / BK)),
                            s1.begin() + static_cast<ptrdiff_t>((g + 1) * 32 * (K1 / BK)));
      std::vector<half> mg;
      cpu_fp8_gemm(ag, cg, sg, m, 1024, K1, BN, BK, mg);
      for (int r = 0; r < m; ++r) {
        std::memcpy(&rmid[static_cast<size_t>(r) * N1 + g * 1024],
                    &mg[static_cast<size_t>(r) * 1024], 1024 * sizeof(half));
      }
    }
    std::vector<half> rout;
    cpu_fp8_gemm(rmid, c2, s2, m, N2, N1, BN, BK, rout);
    float emid = 0.0f, eout = 0.0f;
    int bad_r = -1, bad_c = -1;
    float bad_g = 0.0f, bad_ref = 0.0f;
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < N1; ++c) {
        const float gv = __half2float(hmid[static_cast<size_t>(r) * N1 + c]);
        const float rv = __half2float(rmid[static_cast<size_t>(r) * N1 + c]);
        const float d = std::fabs(gv - rv);
        if (d > emid) {
          emid = d;
          bad_r = r;
          bad_c = c;
          bad_g = gv;
          bad_ref = rv;
        }
      }
    }
    for (size_t i = 0; i < rout.size(); ++i)
      eout = std::max(eout, std::fabs(__half2float(hout[i]) - __half2float(rout[i])));
    std::printf("[T1 TP4 wo_ab 2grp M=%2d] mid_err=%.2e (r=%d c=%d got=%.4f ref=%.4f) out_err=%.2e\n",
                m, emid, bad_r, bad_c, bad_g, bad_ref, eout);
    CHECK_COND(emid < 5e-3f && eout < 2e-2f, "T1 accuracy");
  }
  return true;
}

bool test_t2_draft_attn_h16(OnecatSession sess, OnecatStream stream) {
  constexpr int H = 16, D = 512, B = 2, BLK = 5, RING = 144, MAX_POS = 512;
  XorShift64 rng(0x104202ull);
  const int T = B * BLK;
  std::vector<half> hq(T * H * D), hring(4 * RING * D), hqkv(T * D);
  for (auto& v : hq) v = __float2half_rn(rng.uniform(-0.4f, 0.4f));
  for (auto& v : hring) v = __float2half_rn(rng.uniform(-0.4f, 0.4f));
  for (auto& v : hqkv) v = __float2half_rn(rng.uniform(-0.4f, 0.4f));
  std::vector<float> hsink(H), hcs(MAX_POS * 64);
  for (auto& v : hsink) v = rng.uniform(-1.0f, 1.0f);
  for (int p = 0; p < MAX_POS; ++p) {
    for (int i = 0; i < 32; ++i) {
      const float ang = static_cast<float>(p) * std::pow(10000.0f, -2.0f * i / 64.0f);
      hcs[p * 64 + i] = std::cos(ang);
      hcs[p * 64 + 32 + i] = std::sin(ang);
    }
  }
  std::vector<int32_t> hslots = {0, 2}, hanch = {150, 40};
  DevBuf dq, dring, dqkv, dslots, danch, dsink, dcs, dout_fast, dout_ref;
  CHECK_COND(dq.alloc(hq.size() * 2) && dq.upload(hq.data(), hq.size() * 2) &&
                 dring.alloc(hring.size() * 2) && dring.upload(hring.data(), hring.size() * 2) &&
                 dqkv.alloc(hqkv.size() * 2) && dqkv.upload(hqkv.data(), hqkv.size() * 2) &&
                 dslots.alloc(8) && dslots.upload(hslots.data(), 8) &&
                 danch.alloc(8) && danch.upload(hanch.data(), 8) &&
                 dsink.alloc(H * 4) && dsink.upload(hsink.data(), H * 4) &&
                 dcs.alloc(hcs.size() * 4) && dcs.upload(hcs.data(), hcs.size() * 4) &&
                 dout_fast.alloc(T * H * D * 2) && dout_ref.alloc(T * H * D * 2),
             "alloc T2");
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  OnecatSpecDraftAttnDesc desc{};
  desc.q_fp16 = dq.ptr;
  desc.ring_fp16 = dring.ptr;
  desc.query_kv_fp16 = dqkv.ptr;
  desc.state_slots = static_cast<const int32_t*>(dslots.ptr);
  desc.anchor_positions = static_cast<const int32_t*>(danch.ptr);
  desc.attn_sink_fp32 = static_cast<const float*>(dsink.ptr);
  desc.cos_sin_cache = static_cast<const float*>(dcs.ptr);
  desc.out_fp16 = dout_fast.ptr;
  desc.num_seqs = B;
  desc.block_size = BLK;
  desc.ring_len = RING;
  desc.num_q_heads = H;
  desc.head_dim = D;
  desc.max_position = MAX_POS;
  desc.softmax_scale = scale;
  CHECK_OK(onecat_spec_draft_attn_invrope_fp16(sess, &desc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<half> hfast(T * H * D);
  CHECK_COND(dout_fast.download(hfast.data(), hfast.size() * 2), "dl T2");
  // Compare against CPU FP32 reference in exact 2-group-major [2, T, 8, D] layout.
  float max_err = 0.0f;
  for (int tok = 0; tok < T; ++tok) {
    const int seq = tok / BLK;
    const int q_off = tok % BLK;
    const int slot = hslots[seq];
    const int anch = hanch[seq];
    const int q_pos = anch + q_off;
    for (int h = 0; h < H; ++h) {
      double m_v = hsink[h], l_v = 1.0;
      std::vector<double> acc(D, 0.0);
      for (int key = 0; key < 128 + BLK; ++key) {
        const half* kp = nullptr;
        if (key < 128) {
          const int at = anch - 128 + key;
          if (at >= 0) kp = &hring[(slot * RING + (at % RING)) * D];
        } else {
          kp = &hqkv[(seq * BLK + (key - 128)) * D];
        }
        if (!kp) continue;
        double dot = 0.0;
        for (int d = 0; d < D; ++d)
          dot += __half2float(hq[(tok * H + h) * D + d]) * __half2float(kp[d]);
        const double sc = dot * scale;
        const double mn = std::max(m_v, sc);
        const double al = std::exp(m_v - mn);
        const double w = std::exp(sc - mn);
        l_v = l_v * al + w;
        m_v = mn;
        for (int d = 0; d < D; ++d) acc[d] = acc[d] * al + w * __half2float(kp[d]);
      }
      for (int d = 0; d < D; ++d) acc[d] /= l_v;
      for (int i = 0; i < 32; ++i) {
        const int br = D - 64 + i * 2;
        const double a = __half2float(__float2half_rn(static_cast<float>(acc[br])));
        const double b = __half2float(__float2half_rn(static_cast<float>(acc[br + 1])));
        const double cv = hcs[q_pos * 64 + i];
        const double sv = -hcs[q_pos * 64 + 32 + i];
        acc[br] = a * cv - b * sv;
        acc[br + 1] = a * sv + b * cv;
      }
      const size_t row = (static_cast<size_t>(h >> 3) * T + tok) * 8u + (h & 7);
      for (int d = 0; d < D; ++d) {
        max_err = std::max(
            max_err, std::fabs(__half2float(hfast[row * D + d]) - static_cast<float>(acc[d])));
      }
    }
  }
  std::printf("[T2 DSpark5 DraftAttn H=16 B=%d] max_err=%.2e\n", B, max_err);
  CHECK_COND(max_err < 3e-3f, "T2 accuracy");
  return true;
}

bool test_tp4_suite() {
  int ngpu = 0;
  CHECK_CU(cudaGetDeviceCount(&ngpu));
  if (ngpu < 4) {
    std::printf("[SKIP] TP4 suite requires 4 GPUs (found %d)\n", ngpu);
    return true;
  }
  constexpr int TP = 4;
  OnecatSession sess[TP]{};
  OnecatStream stream[TP]{};
  OnecatComm comm[TP]{};
  for (int r = 0; r < TP; ++r) {
    CHECK_OK(onecat_session_create(r, &sess[r]));
    CHECK_OK(onecat_stream_create(sess[r], 0, &stream[r]));
  }
  CHECK_OK(onecat_comm_create_local_p2p(sess, TP, comm));
  if (!onecat_comm_has_nvlink_p2p(comm[0])) {
    std::printf("[SKIP] TP4 suite requires full-mesh NVLink P2P\n");
    for (int r = 0; r < TP; ++r) {
      onecat_comm_destroy(comm[r]);
      onecat_stream_destroy(stream[r]);
      onecat_session_destroy(sess[r]);
    }
    return true;
  }

  // Preload TP4 sharded modules before CUDA Graph capture.
  for (int r = 0; r < TP; ++r) {
    CHECK_OK(onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
        sess[r], comm[r], nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, 0, 32, 32, 1e-6f, stream[r]));
    OnecatMoeRouterSqrtSpDesc z{};
    z.num_tokens = 0;
    CHECK_OK(onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
        sess[r], comm[r], &z, nullptr, nullptr, nullptr, nullptr, 0, 576, 32,
        32, 10.0f, nullptr, nullptr, nullptr, stream[r]));
  }

  // --- T3: 4-GPU TP4 Sharded QKV Chain (M=1,6,8,12,16, idx=0/1, wqb=8192) ---
  {
    constexpr int H = 5120, QL = 1280, KVL = 512, WQB_N = 8192, IDX_N = 1024;
    XorShift64 rng(0x104303ull);
    std::vector<uint8_t> cwqa, cwkv, cwqb, cidx;
    std::vector<float> swqa, swkv, swqb, sidx;
    make_fp8_weight(rng, QL, H, 32, 32, cwqa, swqa);
    make_fp8_weight(rng, KVL, H, 32, 32, cwkv, swkv);
    make_fp8_weight(rng, WQB_N, QL, 32, 32, cwqb, swqb);
    make_fp8_weight(rng, IDX_N, QL, 32, 32, cidx, sidx);
    std::vector<half> hnw(QL);
    for (auto& v : hnw) v = __float2half_rn(rng.uniform(0.5f, 1.5f));
    std::vector<half> hx(16u * H);
    for (auto& v : hx) v = __float2half_rn(rng.uniform(-0.3f, 0.3f));

    std::atomic<bool> ok{true};
    SpinBarrier bar(TP);
    std::thread th[TP];
    for (int r = 0; r < TP; ++r) {
      th[r] = std::thread([&, r]() {
        cudaSetDevice(r);
        DevBuf dwqa, dswqa, dwkv, dswkv, dwqb, dswqb, didx, dsidx, dnw, dx,
            dql, dkvl, dqo, dio, dws;
        if (!upload_and_prepack_fp8(cwqa, swqa, QL, H, dwqa, dswqa, stream[r]) ||
            !upload_and_prepack_fp8(cwkv, swkv, KVL, H, dwkv, dswkv, stream[r]) ||
            !upload_and_prepack_fp8(cwqb, swqb, WQB_N, QL, dwqb, dswqb, stream[r]) ||
            !upload_and_prepack_fp8(cidx, sidx, IDX_N, QL, didx, dsidx, stream[r]) ||
            !dnw.alloc(QL * 2) || !dnw.upload(hnw.data(), QL * 2) ||
            !dx.alloc(16u * H * 2) || !dx.upload(hx.data(), hx.size() * 2) ||
            !dql.alloc(16u * QL * 2) || !dkvl.alloc(16u * KVL * 2) ||
            !dqo.alloc(16u * WQB_N * 2) || !dio.alloc(16u * IDX_N * 2) ||
            !dws.alloc(4u * 1024u * 1024u)) {
          ok = false;
          return;
        }
        bar.wait();
        for (int m : {1, 6, 8, 12, 16}) {
          OnecatGraphCache gc = nullptr;
          onecat_graph_cache_create(sess[r], &gc);
          onecat_graph_begin_capture(gc, stream[r]);
          if (onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
                  sess[r], comm[r], dx.ptr, dwqa.ptr,
                  static_cast<const float*>(dswqa.ptr), dwkv.ptr,
                  static_cast<const float*>(dswkv.ptr), dnw.ptr, dwqb.ptr,
                  static_cast<const float*>(dswqb.ptr), didx.ptr,
                  static_cast<const float*>(dsidx.ptr), dql.ptr, dkvl.ptr,
                  dqo.ptr, dio.ptr, static_cast<float*>(dws.ptr), dws.bytes, m,
                  32, 32, 1e-6f, stream[r]) != ONECAT_OK) {
            ok = false;
          }
          onecat_graph_end_capture(gc, 1u, stream[r]);
          bar.wait();
          for (int rep = 0; rep < 6; ++rep) onecat_graph_launch(gc, 1u, stream[r]);
          onecat_stream_sync(stream[r]);
          bar.wait();

          if (r == 0) {
            std::vector<half> gql(m * QL), gkv(m * KVL), gqo(m * WQB_N), gio(m * IDX_N);
            dql.download(gql.data(), gql.size() * 2);
            dkvl.download(gkv.data(), gkv.size() * 2);
            dqo.download(gqo.data(), gqo.size() * 2);
            dio.download(gio.data(), gio.size() * 2);
            std::vector<half> xm(hx.begin(), hx.begin() + static_cast<ptrdiff_t>(m * H));
            std::vector<half> rql, rkv, rqn(m * QL), rqo, rio;
            cpu_fp8_gemm(xm, cwqa, swqa, m, QL, H, 32, 32, rql);
            cpu_fp8_gemm(xm, cwkv, swkv, m, KVL, H, 32, 32, rkv);
            for (int row = 0; row < m; ++row) {
              double sq = 0.0;
              for (int j = 0; j < QL; ++j) {
                double v = __half2float(rql[row * QL + j]);
                sq += v * v;
              }
              double ir = 1.0 / std::sqrt(sq / QL + 1e-6);
              for (int j = 0; j < QL; ++j) {
                rqn[row * QL + j] = __float2half_rn(static_cast<float>(
                    __half2float(rql[row * QL + j]) * ir * __half2float(hnw[j])));
              }
            }
            cpu_fp8_gemm(rqn, cwqb, swqb, m, WQB_N, QL, 32, 32, rqo);
            cpu_fp8_gemm(rqn, cidx, sidx, m, IDX_N, QL, 32, 32, rio);
            float eql = 0.0f, ekv = 0.0f, eqo = 0.0f, eio = 0.0f;
            for (size_t i = 0; i < rql.size(); ++i)
              eql = std::max(eql, std::fabs(__half2float(gql[i]) - __half2float(rql[i])));
            for (size_t i = 0; i < rkv.size(); ++i)
              ekv = std::max(ekv, std::fabs(__half2float(gkv[i]) - __half2float(rkv[i])));
            for (size_t i = 0; i < rqo.size(); ++i)
              eqo = std::max(eqo, std::fabs(__half2float(gqo[i]) - __half2float(rqo[i])));
            for (size_t i = 0; i < rio.size(); ++i)
              eio = std::max(eio, std::fabs(__half2float(gio[i]) - __half2float(rio[i])));
            std::printf("[T3 QKV TP4 M=%2d] ql=%.2e kv=%.2e qo=%.2e idx=%.2e\n",
                        m, eql, ekv, eqo, eio);
            if (eql > 5e-3f || ekv > 5e-3f || eqo > 2e-2f || eio > 2e-2f) ok = false;
          }
          onecat_graph_cache_destroy(gc);
          bar.wait();
        }
      });
    }
    for (int r = 0; r < TP; ++r) th[r].join();
    CHECK_COND(ok.load(), "T3 QKV TP4 passed");
  }

  // --- T4: 4-GPU TP4 Sharded Shared_GU + Router TopK (E=384/128, I=576, M=1..16) ---
  {
    constexpr int H = 5120, I = 576;
    XorShift64 rng(0x104404ull);
    std::vector<uint8_t> cgu;
    std::vector<float> sgu;
    make_fp8_weight(rng, 2 * I, H, 32, 32, cgu, sgu);
    std::vector<half> hx(16u * H);
    for (auto& v : hx) v = __float2half_rn(rng.uniform(-0.3f, 0.3f));

    for (auto [E, K] : std::vector<std::pair<int, int>>{{384, 6}, {128, 3}}) {
      std::vector<half> hrw(static_cast<size_t>(E) * H);
      std::vector<float> hbias(E);
      for (auto& v : hrw) v = __float2half_rn(rng.uniform(-0.2f, 0.2f));
      for (auto& v : hbias) v = rng.uniform(-0.05f, 0.05f);

      std::atomic<bool> ok{true};
      SpinBarrier bar(TP);
      std::thread th[TP];
      for (int r = 0; r < TP; ++r) {
        th[r] = std::thread([&, r]() {
          cudaSetDevice(r);
          DevBuf dgu, dsgu, dx, drw, dbias, dws_rt, dids, dwts, dmid, dws_sh,
              dperm, dgids, dgoff;
          if (!upload_and_prepack_fp8(cgu, sgu, 2 * I, H, dgu, dsgu, stream[r]) ||
              !dx.alloc(16u * H * 2) || !dx.upload(hx.data(), hx.size() * 2) ||
              !drw.alloc(hrw.size() * 2) || !drw.upload(hrw.data(), hrw.size() * 2) ||
              !dbias.alloc(E * 4) || !dbias.upload(hbias.data(), E * 4) ||
              !dws_rt.alloc(16u * 10u * E * 4) || !dids.alloc(128 * 4) ||
              !dwts.alloc(128 * 4) || !dmid.alloc(16u * I * 2) ||
              !dws_sh.alloc(4u * 1024u * 1024u) || !dperm.alloc(128 * 4) ||
              !dgids.alloc(128 * 4) || !dgoff.alloc(129 * 4)) {
            ok = false;
            return;
          }
          bar.wait();
          for (int m : {1, 6, 8, 10, 12, 16}) {
            OnecatMoeRouterSqrtSpDesc rd{};
            rd.x_fp16 = dx.ptr;
            rd.w_fp16 = drw.ptr;
            rd.bias_fp32 = static_cast<const float*>(dbias.ptr);
            rd.ws_scores_fp32 = static_cast<float*>(dws_rt.ptr);
            rd.out_ids = static_cast<int32_t*>(dids.ptr);
            rd.out_weights = static_cast<float*>(dwts.ptr);
            rd.num_tokens = m;
            rd.num_experts = E;
            rd.hidden_size = H;
            rd.top_k = K;
            rd.routed_scaling_factor = 1.5f;
            rd.norm_topk_prob = true;
            if (onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
                    sess[r], comm[r], &rd, dgu.ptr,
                    static_cast<const float*>(dsgu.ptr), dmid.ptr,
                    static_cast<float*>(dws_sh.ptr), dws_sh.bytes, I, 32, 32,
                    10.0f, static_cast<int32_t*>(dperm.ptr),
                    static_cast<int32_t*>(dgids.ptr),
                    static_cast<int32_t*>(dgoff.ptr), stream[r]) != ONECAT_OK) {
              ok = false;
            }
            onecat_stream_sync(stream[r]);
            bar.wait();

            if (r == 0) {
              const int S = m * K;
              std::vector<int32_t> id_a(S), perm_a(S), gids_a(S), goff_a(S + 1);
              std::vector<float> wt_a(S);
              std::vector<half> md_a(static_cast<size_t>(m) * I);
              dids.download(id_a.data(), S * 4);
              dwts.download(wt_a.data(), S * 4);
              dmid.download(md_a.data(), md_a.size() * 2);
              dperm.download(perm_a.data(), S * 4);
              dgids.download(gids_a.data(), S * 4);
              dgoff.download(goff_a.data(), (S + 1) * 4);

              // Verify RoutePlan invariants for all M=1..16!
              std::vector<int> seen(S, 0);
              int plan_bad = 0;
              if (goff_a[0] != 0 || goff_a[S] != S) ++plan_bad;
              for (int g = 0; g < S; ++g) {
                for (int p = goff_a[g]; p < goff_a[g + 1]; ++p) {
                  const int sl = perm_a[p];
                  if (sl < 0 || sl >= S || id_a[sl] != gids_a[g]) ++plan_bad;
                  else ++seen[sl];
                }
              }
              for (int sl = 0; sl < S; ++sl) if (seen[sl] != 1) ++plan_bad;

              // Reference: Wave-10b balanced (M<=8) or exact CPU FP32 (M>8).
              std::vector<int32_t> id_b(S);
              std::vector<float> wt_b(S);
              std::vector<half> md_b(static_cast<size_t>(m) * I);
              if (m <= 8) {
                DevBuf dids_ref, dwts_ref, dmid_ref;
                dids_ref.alloc(128 * 4);
                dwts_ref.alloc(128 * 4);
                dmid_ref.alloc(16u * I * 2);
                OnecatMoeRouterSqrtSpDesc rd2 = rd;
                rd2.out_ids = static_cast<int32_t*>(dids_ref.ptr);
                rd2.out_weights = static_cast<float*>(dwts_ref.ptr);
                if (onecat_moe_shared_gu_router_plan_sqrtsp_m8(
                        sess[0], &rd2, dgu.ptr,
                        static_cast<const float*>(dsgu.ptr), dmid_ref.ptr,
                        static_cast<float*>(dws_sh.ptr), dws_sh.bytes, I, 32, 32,
                        10.0f, nullptr, nullptr, nullptr, stream[0]) != ONECAT_OK) {
                  ok = false;
                }
                onecat_stream_sync(stream[0]);
                dids_ref.download(id_b.data(), S * 4);
                dwts_ref.download(wt_b.data(), S * 4);
                dmid_ref.download(md_b.data(), md_b.size() * 2);
              } else {
                std::vector<half> xm(hx.begin(), hx.begin() + static_cast<ptrdiff_t>(m * H));
                std::vector<half> rgu;
                cpu_fp8_gemm(xm, cgu, sgu, m, 2 * I, H, 32, 32, rgu);
                for (int row = 0; row < m; ++row) {
                  for (int c = 0; c < I; ++c) {
                    float g = std::min(__half2float(rgu[static_cast<size_t>(row) * 2 * I + c]), 10.0f);
                    float u = std::clamp(__half2float(rgu[static_cast<size_t>(row) * 2 * I + I + c]), -10.0f, 10.0f);
                    md_b[static_cast<size_t>(row) * I + c] =
                        __float2half_rn((g / (1.0f + std::exp(-g))) * u);
                  }
                  std::vector<std::tuple<float, int, float>> cand(E);
                  for (int e = 0; e < E; ++e) {
                    double dot = 0.0;
                    for (int j = 0; j < H; ++j)
                      dot += __half2float(xm[static_cast<size_t>(row) * H + j]) *
                             __half2float(hrw[static_cast<size_t>(e) * H + j]);
                    const float x = static_cast<float>(dot);
                    const float sp = (x > 20.0f) ? x : ((x < -20.0f) ? std::exp(x) : std::log(1.0f + std::exp(x)));
                    const float sv = std::sqrt(std::max(sp, 0.0f));
                    cand[e] = {sv + hbias[e], -e, sv};
                  }
                  std::sort(cand.begin(), cand.end(), std::greater<>());
                  float sw = 0.0f;
                  for (int kk = 0; kk < K; ++kk) sw += std::get<2>(cand[kk]);
                  for (int kk = 0; kk < K; ++kk) {
                    id_b[row * K + kk] = -std::get<1>(cand[kk]);
                    wt_b[row * K + kk] = std::get<2>(cand[kk]) * (1.5f / (sw + 1e-20f));
                  }
                }
              }
              int id_mm = 0;
              float wt_err = 0.0f, md_err = 0.0f;
              for (int i = 0; i < S; ++i) {
                if (id_a[i] != id_b[i]) ++id_mm;
                wt_err = std::max(wt_err, std::fabs(wt_a[i] - wt_b[i]));
              }
              for (size_t i = 0; i < md_a.size(); ++i)
                md_err = std::max(md_err, std::fabs(__half2float(md_a[i]) - __half2float(md_b[i])));
              std::printf("[T4 Router+ShGU TP4 E=%d K=%d M=%2d] id_mm=%d plan_bad=%d wt_err=%.2e mid_err=%.2e\n",
                          E, K, m, id_mm, plan_bad, wt_err, md_err);
              if (id_mm != 0 || plan_bad != 0 || wt_err > 5e-4f || md_err > 4e-3f) ok = false;
            }
            bar.wait();
          }
        });
      }
      for (int r = 0; r < TP; ++r) th[r].join();
      CHECK_COND(ok.load(), "T4 Router+ShGU TP4 passed");
    }
  }

  // --- T5 & T6: 4-GPU TP4 main_proj (5120x15360) & Compressor (M=1,6,12,16) ---
  {
    XorShift64 rng(0x104505ull);
    constexpr int N = 5120, K = 15360;
    std::vector<uint8_t> cmp;
    std::vector<float> smp;
    make_fp8_weight(rng, N, K, 32, 32, cmp, smp);
    std::vector<half> ha(16u * K);
    for (auto& v : ha) v = __float2half_rn(rng.uniform(-0.2f, 0.2f));
    std::vector<half> hwkv(512u * 5120), hwg(512u * 5120), hx(16u * 5120);
    for (auto& v : hwkv) v = __float2half_rn(rng.uniform(-0.2f, 0.2f));
    for (auto& v : hwg) v = __float2half_rn(rng.uniform(-0.2f, 0.2f));
    for (auto& v : hx) v = __float2half_rn(rng.uniform(-0.2f, 0.2f));

    std::atomic<bool> ok{true};
    SpinBarrier bar(TP);
    std::thread th[TP];
    for (int r = 0; r < TP; ++r) {
      th[r] = std::thread([&, r]() {
        cudaSetDevice(r);
        DevBuf dmp, dsmp, da, dout, dws, dwkv, dwg, dx, dkv, dsc;
        if (!upload_and_prepack_fp8(cmp, smp, N, K, dmp, dsmp, stream[r]) ||
            !da.alloc(ha.size() * 2) || !da.upload(ha.data(), ha.size() * 2) ||
            !dout.alloc(16u * N * 2) || !dws.alloc(4u * 1024u * 1024u) ||
            !dwkv.alloc(hwkv.size() * 2) || !dwkv.upload(hwkv.data(), hwkv.size() * 2) ||
            !dwg.alloc(hwg.size() * 2) || !dwg.upload(hwg.data(), hwg.size() * 2) ||
            !dx.alloc(hx.size() * 2) || !dx.upload(hx.data(), hx.size() * 2) ||
            !dkv.alloc(16u * 512 * 4) || !dsc.alloc(16u * 512 * 4)) {
          ok = false;
          return;
        }
        bar.wait();
        for (int m : {1, 6, 12, 16}) {
          if (onecat_dense_fp8_qpn8_sharded_ag_m8(
                  sess[r], comm[r], da.ptr, dmp.ptr,
                  static_cast<const float*>(dsmp.ptr), dout.ptr,
                  static_cast<float*>(dws.ptr), dws.bytes, m, N, K, 32, 32,
                  stream[r]) != ONECAT_OK) {
            ok = false;
          }
          if (onecat_dense_fp16_compressor_sharded_m8(
                  sess[r], comm[r], dx.ptr, dwkv.ptr, dwg.ptr,
                  static_cast<float*>(dkv.ptr), static_cast<float*>(dsc.ptr),
                  static_cast<float*>(dws.ptr), dws.bytes, m, stream[r]) !=
              ONECAT_OK) {
            ok = false;
          }
          onecat_stream_sync(stream[r]);
          bar.wait();

          if (r == 0) {
            std::vector<half> gout(m * N);
            std::vector<float> gkv(m * 512), gsc(m * 512);
            dout.download(gout.data(), gout.size() * 2);
            dkv.download(gkv.data(), gkv.size() * 4);
            dsc.download(gsc.data(), gsc.size() * 4);
            // Spot-check 64 cols of main_proj & all 512 cols of compressor.
            float emp = 0.0f, ekv = 0.0f, esc = 0.0f;
            for (int row = 0; row < m; ++row) {
              for (int col = 0; col < N; col += 80) {
                double acc = 0.0;
                const int nb = col / 32;
                for (int j = 0; j < K; ++j) {
                  const float w =
                      fp8_e4m3_to_f32(cmp[static_cast<size_t>(col) * K + j]) *
                      smp[static_cast<size_t>(nb) * (K / 32) + (j / 32)];
                  acc += __half2float(ha[static_cast<size_t>(row) * K + j]) * w;
                }
                emp = std::max(emp, std::fabs(__half2float(gout[row * N + col]) -
                                              static_cast<float>(acc)));
              }
              for (int col = 0; col < 512; ++col) {
                double sk = 0.0, sg = 0.0;
                for (int j = 0; j < 5120; ++j) {
                  const double xv = __half2float(hx[static_cast<size_t>(row) * 5120 + j]);
                  sk += xv * __half2float(hwkv[static_cast<size_t>(col) * 5120 + j]);
                  sg += xv * __half2float(hwg[static_cast<size_t>(col) * 5120 + j]);
                }
                ekv = std::max(ekv, static_cast<float>(std::fabs(sk - gkv[row * 512 + col])));
                esc = std::max(esc, static_cast<float>(std::fabs(sg - gsc[row * 512 + col])));
              }
            }
            std::printf("[T5/T6 MP+Comp TP4 M=%2d] mp=%.2e kv=%.2e sc=%.2e\n",
                        m, emp, ekv, esc);
            if (emp > 1e-2f || ekv > 5e-3f || esc > 5e-3f) ok = false;
          }
          bar.wait();
        }
      });
    }
    for (int r = 0; r < TP; ++r) th[r].join();
    CHECK_COND(ok.load(), "T5/T6 TP4 passed");
  }

  // --- T7: 4-GPU Super-Fused DCP4 LL Attention H=16 (M=1,6,8,10,12,16, grp2=1, Graph) ---
  {
    constexpr int H = 16, D = 512, RING = 144, BS = 64, RATIO = 2, COMP_BS = 32;
    constexpr int TOPK = 512, MAX_BLK = 64, MAX_POS = 4096, NPHYS = 16;
    XorShift64 rng(0x104707ull);
    std::vector<half> hq_all[TP];
    for (int r = 0; r < TP; ++r) {
      hq_all[r].resize(16u * H * D);
      for (auto& v : hq_all[r]) v = __float2half_rn(rng.uniform(-0.35f, 0.35f));
    }
    std::vector<half> hkv_raw(16u * D), hkvnw(D), hring(4u * RING * D);
    for (auto& v : hkv_raw) v = __float2half_rn(rng.uniform(-0.35f, 0.35f));
    for (auto& v : hkvnw) v = __float2half_rn(rng.uniform(0.7f, 1.3f));
    for (auto& v : hring) v = __float2half_rn(rng.uniform(-0.35f, 0.35f));
    std::vector<int8_t> hcomp_i8[TP];
    std::vector<float> hcomp_sc[TP];
    for (int r = 0; r < TP; ++r) {
      hcomp_i8[r].resize(static_cast<size_t>(NPHYS * COMP_BS) * D);
      hcomp_sc[r].resize(static_cast<size_t>(NPHYS * COMP_BS) * 8);
      for (auto& v : hcomp_i8[r]) v = static_cast<int8_t>((rng.next() % 121u) - 60);
      for (auto& v : hcomp_sc[r]) v = rng.uniform(0.002f, 0.008f);
    }
    std::vector<float> hsink[TP], hcs(MAX_POS * 64);
    for (int r = 0; r < TP; ++r) {
      hsink[r].resize(H);
      for (auto& v : hsink[r]) v = rng.uniform(-1.0f, 1.0f);
    }
    for (int p = 0; p < MAX_POS; ++p) {
      for (int i = 0; i < 32; ++i) {
        const float ang = static_cast<float>(p) * std::pow(10000.0f, -2.0f * i / 64.0f);
        hcs[p * 64 + i] = std::cos(ang);
        hcs[p * 64 + 32 + i] = std::sin(ang);
      }
    }
    std::vector<int32_t> hbt(4 * MAX_BLK, 0);
    for (int s = 0; s < 4; ++s)
      for (int b = 0; b < 32; ++b) hbt[s * MAX_BLK + b] = (s * 4 + b) % (NPHYS * 4);
    std::vector<int32_t> hslots = {0, 1, 2, 3};
    std::vector<int32_t> htopk(16 * TOPK, -1);
    for (int t = 0; t < 16; ++t)
      for (int k = 0; k < 256; ++k) htopk[t * TOPK + k] = k;

    std::atomic<bool> ok{true};
    SpinBarrier bar(TP);
    std::thread th[TP];
    for (int r = 0; r < TP; ++r) {
      th[r] = std::thread([&, r]() {
        cudaSetDevice(r);
        // Warmup LL fused modules before capture.
        OnecatMlaRingPrepDesc zr{};
        zr.num_tokens = 0;
        onecat_attn_mla_ring_prep_dcp_ag_fp16(comm[r], &zr, nullptr, stream[r]);
        OnecatMlaDcpInt8AttnDesc za{};
        OnecatMlaDcpCombineDesc zc{};
        za.num_tokens = 0;
        onecat_attn_mla_dcp_int8_ll_fused(sess[r], comm[r], &za, &zc, nullptr, 0, stream[r]);

        DevBuf dq_ll, dq_ref, dq_ag_ll, dq_ag_ref, dkv, dkvnw, dring_ll, dring_ref,
            dci8, dcsc, dbt, dt2s, dqsl, dslots, dpos, dtopk, dsink, dcs,
            dout_ll, dout_ref, dpre, dsend, drecv, dws;
        const size_t o_lse_slot = ((16u * H * D * 2 + 16u * H * 4) + 15u) & ~size_t(15u);
        if (!dq_ll.alloc(16u * H * D * 2) || !dq_ref.alloc(16u * H * D * 2) ||
            !dq_ag_ll.alloc(4u * 16u * H * D * 2) || !dq_ag_ref.alloc(4u * 16u * H * D * 2) ||
            !dkv.alloc(hkv_raw.size() * 2) || !dkv.upload(hkv_raw.data(), hkv_raw.size() * 2) ||
            !dkvnw.alloc(D * 2) || !dkvnw.upload(hkvnw.data(), D * 2) ||
            !dring_ll.alloc(hring.size() * 2) || !dring_ref.alloc(hring.size() * 2) ||
            !dci8.alloc(hcomp_i8[r].size()) || !dci8.upload(hcomp_i8[r].data(), hcomp_i8[r].size()) ||
            !dcsc.alloc(hcomp_sc[r].size() * 4) || !dcsc.upload(hcomp_sc[r].data(), hcomp_sc[r].size() * 4) ||
            !dbt.alloc(hbt.size() * 4) || !dbt.upload(hbt.data(), hbt.size() * 4) ||
            !dt2s.alloc(16 * 4) || !dqsl.alloc(5 * 4) ||
            !dslots.alloc(16) || !dslots.upload(hslots.data(), 16) ||
            !dpos.alloc(16 * 4) || !dtopk.alloc(htopk.size() * 4) ||
            !dtopk.upload(htopk.data(), htopk.size() * 4) ||
            !dsink.alloc(H * 4) || !dsink.upload(hsink[r].data(), H * 4) ||
            !dcs.alloc(hcs.size() * 4) || !dcs.upload(hcs.data(), hcs.size() * 4) ||
            !dout_ll.alloc(16u * H * D * 2) || !dout_ref.alloc(16u * H * D * 2) ||
            !dpre.alloc(16u * 2080u) || !dsend.alloc(4u * o_lse_slot) ||
            !drecv.alloc(4u * o_lse_slot) || !dws.alloc(16u * 1024u * 1024u)) {
          ok = false;
          return;
        }
        bar.wait();
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int m : {1, 6, 8, 10, 12, 16}) {
          std::vector<int32_t> ht2s(m), hpos(m), hqsl(5, 0);
          const int nseq = (m <= 6) ? 1 : ((m <= 10) ? 2 : 4);
          const int per = (m + nseq - 1) / nseq;
          for (int t = 0; t < m; ++t) {
            const int s = std::min(t / per, nseq - 1);
            ht2s[t] = s;
            hpos[t] = 1024 + s * 64 + (t - s * per);
          }
          for (int s = 0; s < 4; ++s) hqsl[s + 1] = std::min(m, (s + 1) * per);
          onecat_memcpy_h2d_async(dt2s.ptr, ht2s.data(), m * 4, stream[r]);
          onecat_memcpy_h2d_async(dpos.ptr, hpos.data(), m * 4, stream[r]);
          onecat_memcpy_h2d_async(dqsl.ptr, hqsl.data(), 20, stream[r]);
          onecat_memcpy_h2d_async(dq_ll.ptr, hq_all[r].data(), static_cast<size_t>(m) * H * D * 2, stream[r]);
          onecat_memcpy_h2d_async(dq_ref.ptr, hq_all[r].data(), static_cast<size_t>(m) * H * D * 2, stream[r]);
          onecat_memcpy_h2d_async(dring_ll.ptr, hring.data(), hring.size() * 2, stream[r]);
          onecat_memcpy_h2d_async(dring_ref.ptr, hring.data(), hring.size() * 2, stream[r]);
          onecat_stream_sync(stream[r]);
          bar.wait();

          // 1. Reference unfused DCP4 path.
          OnecatMlaRingPrepDesc rp_ref{};
          rp_ref.q_inout = dq_ref.ptr;
          rp_ref.kv_raw_fp16 = dkv.ptr;
          rp_ref.kv_norm_w_fp16 = dkvnw.ptr;
          rp_ref.win_ring_fp16 = dring_ref.ptr;
          rp_ref.cos_sin_cache = static_cast<const float*>(dcs.ptr);
          rp_ref.token_to_seq = static_cast<const int32_t*>(dt2s.ptr);
          rp_ref.state_slots = static_cast<const int32_t*>(dslots.ptr);
          rp_ref.positions = static_cast<const int32_t*>(dpos.ptr);
          rp_ref.num_tokens = m;
          rp_ref.num_q_heads = H;
          rp_ref.head_dim = D;
          rp_ref.win_ring_len = RING;
          rp_ref.max_position = MAX_POS;
          rp_ref.norm_eps = 1e-6f;
          rp_ref.direct_ring_write = 1;
          onecat_attn_mla_ring_prep_fp16(&rp_ref, stream[r]);
          onecat_comm_all_gather(comm[r], dq_ref.ptr, dq_ag_ref.ptr,
                                 static_cast<size_t>(m) * H * D,
                                 ONECAT_DTYPE_FP16, stream[r]);
          const size_t o_sl = static_cast<size_t>(m) * H * D * 2;
          const size_t slot_b = ((o_sl + static_cast<size_t>(m) * H * 4) + 15u) & ~size_t(15u);
          OnecatMlaDcpInt8AttnDesc ad_ref{};
          ad_ref.q_fp16 = dq_ag_ref.ptr;
          ad_ref.win_ring_fp16 = dring_ref.ptr;
          ad_ref.comp_cache_i8 = dci8.ptr;
          ad_ref.comp_scales_fp32 = static_cast<const float*>(dcsc.ptr);
          ad_ref.block_table = static_cast<const int32_t*>(dbt.ptr);
          ad_ref.token_to_seq = static_cast<const int32_t*>(dt2s.ptr);
          ad_ref.query_start_loc = static_cast<const int32_t*>(dqsl.ptr);
          ad_ref.state_slots = static_cast<const int32_t*>(dslots.ptr);
          ad_ref.positions = static_cast<const int32_t*>(dpos.ptr);
          ad_ref.topk_indices = static_cast<const int32_t*>(dtopk.ptr);
          ad_ref.out_local_fp16 = dsend.ptr;
          ad_ref.lse_local_fp32 = reinterpret_cast<float*>(static_cast<uint8_t*>(dsend.ptr) + o_sl);
          ad_ref.workspace = dws.ptr;
          ad_ref.workspace_bytes = dws.bytes;
          ad_ref.peer_stride_bytes = static_cast<int64_t>(slot_b);
          ad_ref.num_tokens = m;
          ad_ref.local_q_heads = H;
          ad_ref.head_dim = D;
          ad_ref.max_blocks_per_seq = MAX_BLK;
          ad_ref.block_size = BS;
          ad_ref.ratio = RATIO;
          ad_ref.window_size = 128;
          ad_ref.win_ring_len = RING;
          ad_ref.topk = TOPK;
          ad_ref.dcp_size = 4;
          ad_ref.dcp_rank = r;
          ad_ref.virtual_dummy_block = -1;
          ad_ref.phys_dummy_block = -1;
          ad_ref.softmax_scale = sm_scale;
          if (onecat_attn_mla_dcp_int8(sess[r], &ad_ref, stream[r]) != ONECAT_OK) ok = false;
          onecat_comm_all_to_all(comm[r], dsend.ptr, drecv.ptr, slot_b, ONECAT_DTYPE_UINT8, stream[r]);
          OnecatMlaDcpCombineDesc cd_ref{};
          cd_ref.out_partials_fp16 = drecv.ptr;
          cd_ref.lse_partials_fp32 = reinterpret_cast<const float*>(static_cast<const uint8_t*>(drecv.ptr) + o_sl);
          cd_ref.attn_sink_fp32 = static_cast<const float*>(dsink.ptr);
          cd_ref.cos_sin_cache = static_cast<const float*>(dcs.ptr);
          cd_ref.positions = static_cast<const int32_t*>(dpos.ptr);
          cd_ref.out_fp16 = dout_ref.ptr;
          cd_ref.peer_stride_bytes = static_cast<int64_t>(slot_b);
          cd_ref.num_tokens = m;
          cd_ref.num_q_heads = H;
          cd_ref.head_dim = D;
          cd_ref.num_shards = 4;
          cd_ref.max_position = MAX_POS;
          cd_ref.group2_layout = 1;
          cd_ref.out_group_stride_tokens = m;
          if (onecat_attn_mla_dcp_combine_invrope(&cd_ref, stream[r]) != ONECAT_OK) ok = false;
          onecat_stream_sync(stream[r]);
          bar.wait();

          // 2. Super-fused LL DCP4 H=16 path captured in CUDA Graph (test reuse_pre=0 & 1!).
          OnecatMlaRingPrepDesc rp_ll = rp_ref;
          rp_ll.q_inout = dq_ll.ptr;
          rp_ll.win_ring_fp16 = dring_ll.ptr;
          OnecatMlaDcpInt8AttnDesc ad_ll = ad_ref;
          ad_ll.q_fp16 = dq_ag_ll.ptr;
          ad_ll.win_ring_fp16 = dring_ll.ptr;
          ad_ll.out_local_fp16 = nullptr;
          ad_ll.lse_local_fp32 = nullptr;
          OnecatMlaDcpCombineDesc cd_ll = cd_ref;
          cd_ll.out_partials_fp16 = nullptr;
          cd_ll.lse_partials_fp32 = nullptr;
          cd_ll.out_fp16 = dout_ll.ptr;

          OnecatGraphCache gc = nullptr;
          onecat_graph_cache_create(sess[r], &gc);
          onecat_graph_begin_capture(gc, stream[r]);
          if (onecat_attn_mla_ring_prep_dcp_ag_fp16(comm[r], &rp_ll, dq_ag_ll.ptr, stream[r]) != ONECAT_OK ||
              onecat_attn_mla_dcp_int8_ll_fused(sess[r], comm[r], &ad_ll, &cd_ll, dpre.ptr, 0, stream[r]) != ONECAT_OK ||
              onecat_attn_mla_dcp_int8_ll_fused(sess[r], comm[r], &ad_ll, &cd_ll, dpre.ptr, 1, stream[r]) != ONECAT_OK) {
            ok = false;
          }
          onecat_graph_end_capture(gc, 1u, stream[r]);
          bar.wait();
          for (int rep = 0; rep < 4; ++rep) onecat_graph_launch(gc, 1u, stream[r]);
          onecat_stream_sync(stream[r]);
          bar.wait();

          std::vector<half> gll(static_cast<size_t>(m) * H * D), gref(static_cast<size_t>(m) * H * D);
          dout_ll.download(gll.data(), gll.size() * 2);
          dout_ref.download(gref.data(), gref.size() * 2);
          std::vector<half> qag_a(4u * static_cast<size_t>(m) * H * D), qag_b(4u * static_cast<size_t>(m) * H * D);
          dq_ag_ll.download(qag_a.data(), qag_a.size() * 2);
          dq_ag_ref.download(qag_b.data(), qag_b.size() * 2);
          float qerr = 0.0f, merr = 0.0f;
          size_t bad_i = 0;
          for (size_t i = 0; i < qag_a.size(); ++i)
            qerr = std::max(qerr, std::fabs(__half2float(qag_a[i]) - __half2float(qag_b[i])));
          for (size_t i = 0; i < gll.size(); ++i) {
            const float d = std::fabs(__half2float(gll[i]) - __half2float(gref[i]));
            if (d > merr) { merr = d; bad_i = i; }
          }
          if (r == 0) {
            std::printf("[T7 DCP4 LL-Fused Attn H=16 M=%2d grp2=1] qag_err=%.2e max_err=%.2e (idx=%zu got=%.5f ref=%.5f)\n",
                        m, qerr, merr, bad_i, __half2float(gll[bad_i]), __half2float(gref[bad_i]));
          }
          if (merr > 3e-3f) ok = false;
          onecat_graph_cache_destroy(gc);
          bar.wait();
        }
      });
    }
    for (int r = 0; r < TP; ++r) th[r].join();
    CHECK_COND(ok.load(), "T7 DCP4 LL-Fused Attn H=16 passed");
  }

  for (int r = 0; r < TP; ++r) {
    onecat_comm_destroy(comm[r]);
    onecat_stream_destroy(stream[r]);
    onecat_session_destroy(sess[r]);
  }
  return true;
}

bool test_t8_moe_m16_i576(OnecatSession sess, OnecatStream stream) {
  constexpr int H = 5120, I = 576, E = 384, K = 6;
  XorShift64 rng(0x104808ull);
  std::vector<uint8_t> w13c(static_cast<size_t>(E) * 2 * I * (H / 2)),
      w13s(static_cast<size_t>(E) * 2 * I * (H / 32));
  std::vector<uint8_t> w2c(static_cast<size_t>(E) * H * (I / 2)),
      w2s(static_cast<size_t>(E) * H * (I / 32));
  std::vector<float> w13g(E), w2g(E);
  for (auto& v : w13c) v = static_cast<uint8_t>(rng.next() & 0xFFu);
  for (auto& v : w13s) v = static_cast<uint8_t>(116u + (rng.next() % 8u));
  for (auto& v : w2c) v = static_cast<uint8_t>(rng.next() & 0xFFu);
  for (auto& v : w2s) v = static_cast<uint8_t>(116u + (rng.next() % 8u));
  for (auto& v : w13g) v = rng.uniform(0.01f, 0.03f);
  for (auto& v : w2g) v = rng.uniform(0.01f, 0.03f);

  std::vector<uint8_t> cdn;
  std::vector<float> sdn;
  make_fp8_weight(rng, H, I, 32, 32, cdn, sdn);
  std::vector<half> hx(16u * H), hmid(16u * I);
  for (auto& v : hx) v = __float2half_rn(rng.uniform(-0.3f, 0.3f));
  for (auto& v : hmid) v = __float2half_rn(rng.uniform(-0.3f, 0.3f));

  DevBuf dw13c, dw13s, dw13g, dw2c, dw2s, dw2g, dpre_ws;
  DevBuf ddn, dsdn, dx, dmid, dids, dwts, dperm, dgids, dgoff, dsh_out, dref, dout_dir, dpart, dws;
  const size_t pre_ws_bytes = std::max(w13c.size() / E, w2c.size() / E) + 1024u * 1024u;
  CHECK_COND(dw13c.alloc(w13c.size()) && dw13c.upload(w13c.data(), w13c.size()) &&
                 dw13s.alloc(w13s.size()) && dw13s.upload(w13s.data(), w13s.size()) &&
                 dw13g.alloc(E * 4) &&
                 dw2c.alloc(w2c.size()) && dw2c.upload(w2c.data(), w2c.size()) &&
                 dw2s.alloc(w2s.size()) && dw2s.upload(w2s.data(), w2s.size()) &&
                 dw2g.alloc(E * 4) && dpre_ws.alloc(pre_ws_bytes) &&
                 upload_and_prepack_fp8(cdn, sdn, H, I, ddn, dsdn, stream) &&
                 dx.alloc(hx.size() * 2) && dx.upload(hx.data(), hx.size() * 2) &&
                 dmid.alloc(hmid.size() * 2) && dmid.upload(hmid.data(), hmid.size() * 2) &&
                 dids.alloc(128 * 4) && dwts.alloc(128 * 4) && dperm.alloc(128 * 4) &&
                 dgids.alloc(128 * 4) && dgoff.alloc(129 * 4) &&
                 dsh_out.alloc(16u * H * 2) && dref.alloc(16u * H * 4) &&
                 dout_dir.alloc(16u * H * 4) && dpart.alloc(4u * 16u * H * 4) &&
                 dws.alloc(8u * 1024u * 1024u),
             "alloc T8");
  OnecatMoeMxfp4PrepackDesc p13{};
  p13.codes_inout = dw13c.ptr;
  p13.scales_inout = dw13s.ptr;
  p13.gscales_out = static_cast<float*>(dw13g.ptr);
  p13.workspace = dpre_ws.ptr;
  p13.workspace_bytes = dpre_ws.bytes;
  p13.num_experts = E;
  p13.n_rows = 2 * I;
  p13.k_cols = H;
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p13, stream));
  OnecatMoeMxfp4PrepackDesc p2 = p13;
  p2.codes_inout = dw2c.ptr;
  p2.scales_inout = dw2s.ptr;
  p2.gscales_out = static_cast<float*>(dw2g.ptr);
  p2.n_rows = H;
  p2.k_cols = I;
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p2, stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int m : {6, 10, 12, 16}) {
    const int S = m * K;
    std::vector<int32_t> hids(S), hperm(S), hgids(S, 0), hgoff(S + 1, 0);
    std::vector<float> hwts(S);
    for (int t = 0; t < m; ++t) {
      for (int k = 0; k < K; ++k) {
        hids[t * K + k] = static_cast<int32_t>((t * 17 + k * 53) % E);
        hwts[t * K + k] = rng.uniform(0.1f, 0.4f);
      }
    }
    int ng = 0, pos = 0;
    for (int i = 0; i < S; ++i) {
      bool seen = false;
      for (int j = 0; j < i; ++j) if (hids[j] == hids[i]) { seen = true; break; }
      if (seen) continue;
      hgids[ng] = hids[i];
      hgoff[ng] = pos;
      for (int j = i; j < S; ++j) if (hids[j] == hids[i]) hperm[pos++] = j;
      ++ng;
    }
    for (int g = ng; g <= S; ++g) hgoff[g] = pos;
    CHECK_OK(onecat_memcpy_h2d_async(dids.ptr, hids.data(), S * 4, stream));
    CHECK_OK(onecat_memcpy_h2d_async(dwts.ptr, hwts.data(), S * 4, stream));
    CHECK_OK(onecat_memcpy_h2d_async(dperm.ptr, hperm.data(), S * 4, stream));
    CHECK_OK(onecat_memcpy_h2d_async(dgids.ptr, hgids.data(), S * 4, stream));
    CHECK_OK(onecat_memcpy_h2d_async(dgoff.ptr, hgoff.data(), (S + 1) * 4, stream));

    // Reference: exact CPU FP8 shared_down + planned MXFP4 MoE direct_out.
    std::vector<half> hmid_m(hmid.begin(), hmid.begin() + static_cast<ptrdiff_t>(m * I));
    std::vector<half> hsh_ref;
    cpu_fp8_gemm(hmid_m, cdn, sdn, m, H, I, 32, 32, hsh_ref);
    CHECK_OK(onecat_memcpy_h2d_async(dsh_out.ptr, hsh_ref.data(), hsh_ref.size() * 2, stream));
    OnecatMoeMxfp4ForwardDesc md{};
    md.hidden_states = dx.ptr;
    md.w13_qcodes = dw13c.ptr;
    md.w13_qscales = dw13s.ptr;
    md.w13_gscales = static_cast<const float*>(dw13g.ptr);
    md.w2_qcodes = dw2c.ptr;
    md.w2_qscales = dw2s.ptr;
    md.w2_gscales = static_cast<const float*>(dw2g.ptr);
    md.expert_ids = static_cast<const int32_t*>(dids.ptr);
    md.expert_weights = static_cast<const float*>(dwts.ptr);
    md.shared_out_fp16 = dsh_out.ptr;
    md.output_fp32 = static_cast<float*>(dref.ptr);
    md.workspace = dws.ptr;
    md.workspace_bytes = dws.bytes;
    md.num_tokens = m;
    md.num_experts = E;
    md.top_k = K;
    md.hidden_size = H;
    md.intermediate_size = I;
    md.swiglu_limit = 10.0f;
    CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
        sess, &md, static_cast<const int32_t*>(dperm.ptr),
        static_cast<const int32_t*>(dgids.ptr),
        static_cast<const int32_t*>(dgoff.ptr), nullptr, stream));

    // Test 1: fused_shared direct_out.
    OnecatMoeMxfp4ForwardDesc md_dir = md;
    md_dir.shared_out_fp16 = nullptr;
    md_dir.output_fp32 = static_cast<float*>(dout_dir.ptr);
    CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
        sess, &md_dir, static_cast<const int32_t*>(dperm.ptr),
        static_cast<const int32_t*>(dgids.ptr),
        static_cast<const int32_t*>(dgoff.ptr), ddn.ptr,
        static_cast<const float*>(dsdn.ptr), dmid.ptr, 32, 32, nullptr, stream));

    // Test 2: fused_shared SG=4 deferred w2_part_out_fp32!
    OnecatMoeMxfp4ForwardDesc md_sg = md;
    md_sg.shared_out_fp16 = nullptr;
    md_sg.output_fp32 = nullptr;
    CHECK_OK(onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
        sess, &md_sg, static_cast<const int32_t*>(dperm.ptr),
        static_cast<const int32_t*>(dgids.ptr),
        static_cast<const int32_t*>(dgoff.ptr), ddn.ptr,
        static_cast<const float*>(dsdn.ptr), dmid.ptr, 32, 32,
        static_cast<float*>(dpart.ptr), stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<float> href(static_cast<size_t>(m) * H),
        hdir(static_cast<size_t>(m) * H), hpart(4u * static_cast<size_t>(m) * H);
    CHECK_COND(dref.download(href.data(), href.size() * 4) &&
                   dout_dir.download(hdir.data(), hdir.size() * 4) &&
                   dpart.download(hpart.data(), hpart.size() * 4),
               "dl T8");
    float e_dir = 0.0f, e_sg = 0.0f, e_ds = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < href.size(); ++i) {
      max_ref = std::max(max_ref, std::fabs(href[i]));
      e_dir = std::max(e_dir, std::fabs(hdir[i] - href[i]));
      const float s = hpart[i] + hpart[href.size() + i] +
                      hpart[2 * href.size() + i] + hpart[3 * href.size() + i];
      e_sg = std::max(e_sg, std::fabs(s - href[i]));
      e_ds = std::max(e_ds, std::fabs(hdir[i] - s));
    }
    std::printf("[T8 FusedMoE I=576 M=%2d] max_ref=%.3f dir_err=%.2e sg4_err=%.2e dir_vs_sg4=%.2e\n",
                m, max_ref, e_dir, e_sg, e_ds);
    CHECK_COND(e_dir < 5e-3f && e_sg < 5e-3f && e_ds < 5e-4f, "T8 accuracy");
  }
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK ||
      onecat_stream_create(sess, 0, &stream) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to init device 0\n");
    return 1;
  }
  bool ok = true;
  ok &= test_t1_wo_ab_2grp(sess, stream);
  ok &= test_t2_draft_attn_h16(sess, stream);
  ok &= test_t8_moe_m16_i576(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  ok &= test_tp4_suite();
  if (!ok || g_failures.load() != 0) {
    std::fprintf(stderr, "=== test_wave10_tp4_sharded FAILED (%d) ===\n",
                 g_failures.load());
    return 1;
  }
  std::printf("=== test_wave10_tp4_sharded ALL PASSED ===\n");
  return 0;
}
