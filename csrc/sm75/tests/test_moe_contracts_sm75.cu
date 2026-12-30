// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 MoE ABI contracts against FP64 host references.
//   test_moe_contracts_sm75 [glm] [layout] [sg4]     (no argument: all groups)

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_OK(expr)                                                  \
  do {                                                                  \
    OnecatStatus _st = (expr);                                          \
    if (_st != ONECAT_OK) {                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,     \
                   __LINE__, #expr, int(_st), onecat_last_error());     \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

#define CHECK_CUDA(expr)                                            \
  do {                                                              \
    cudaError_t _e = (expr);                                        \
    if (_e != cudaSuccess) {                                        \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__, \
                   __LINE__, #expr, cudaGetErrorString(_e));        \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

namespace {

int g_failed = 0;
int g_passed = 0;
std::mt19937 g_rng(20261227u);
OnecatSession g_sess = nullptr;
OnecatStream g_stream = nullptr;

void report(const char* name, bool ok, const char* detail) {
  std::printf("[%s] %s %s\n", ok ? "ok" : "FAIL", name, detail);
  (ok ? g_passed : g_failed) += 1;
}

void sync() { CHECK_OK(onecat_stream_sync(g_stream)); }

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) { put(h); }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void put(const std::vector<T>& h) {
    sync();
    CHECK_CUDA(cudaMemcpy(p, h.data(), h.size() * sizeof(T),
                          cudaMemcpyHostToDevice));
    // A pageable upload may return before the DMA has landed, and the kernels
    // under test run on their own stream.
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  std::vector<T> get() {
    sync();
    std::vector<T> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

int rand_int(int lo, int hi) {
  return std::uniform_int_distribution<int>(lo, hi)(g_rng);
}

std::vector<half> random_half(size_t n, float sigma) {
  std::normal_distribution<float> d(0.0f, sigma);
  std::vector<half> v(n);
  for (auto& x : v) x = __float2half(d(g_rng));
  return v;
}

double fp8(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const double v = e == 0 ? std::ldexp(m / 8.0, -6)
                          : std::ldexp(1.0 + m / 8.0, e - 7);
  return (b & 0x80) ? -v : v;
}

// Random FP8 E4M3 bytes without the two NaN encodings.
std::vector<uint8_t> random_fp8(size_t n) {
  std::vector<uint8_t> v(n);
  for (auto& b : v) {
    b = static_cast<uint8_t>(rand_int(0, 255));
    if ((b & 0x7F) == 0x7F) b = 0x3C;
  }
  return v;
}

double e2m1(int nibble) {
  static const double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  return (nibble & 8) ? -kMag[nibble & 7] : kMag[nibble & 7];
}

// Raw MXFP4 expert pack [E, N, K]: low nibble first, one UE8M0 byte per 32.
struct Mxfp4 {
  int E, N, K;
  std::vector<uint8_t> codes, scales;
  Mxfp4(int e, int n, int k)
      : E(e), N(n), K(k), codes(size_t(e) * n * (k / 2)),
        scales(size_t(e) * n * (k / 32)) {
    for (auto& c : codes) c = static_cast<uint8_t>(rand_int(0, 255));
    for (auto& s : scales) s = static_cast<uint8_t>(rand_int(121, 123));
  }
  double at(int e, int n, int k) const {
    const size_t row = size_t(e) * N + n;
    const uint8_t c = codes[row * (K / 2) + k / 2];
    const uint8_t s = scales[row * (K / 32) + k / 32];
    return e2m1((k & 1) ? (c >> 4) : (c & 15)) * std::ldexp(1.0, int(s) - 127);
  }
};

// Device copy of a pack after the backend's in-place QPN prepack.
struct Prepacked {
  Dev<uint8_t> codes, scales;
  Dev<float> gscales;
  Prepacked(const Mxfp4& w)
      : codes(w.codes), scales(w.scales), gscales(size_t(w.E)) {
    Dev<uint8_t> ws(size_t(w.N) * w.K);
    OnecatMoeMxfp4PrepackDesc d{};
    d.codes_inout = codes.p;
    d.scales_inout = scales.p;
    d.gscales_out = gscales.p;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_experts = w.E;
    d.n_rows = w.N;
    d.k_cols = w.K;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(g_sess, &d, g_stream));
    sync();
  }
};

// FP8 QPN8 [N, K] through the backend's prepack, FP32 scales per block.
struct SharedFp8 {
  int N, K, bn, bk;
  std::vector<uint8_t> raw;
  std::vector<float> scales;
  Dev<uint8_t> d_codes;
  Dev<float> d_scales;
  static std::vector<float> make_scales(int n, int k, int bn, int bk) {
    std::vector<float> s(size_t((n + bn - 1) / bn) * ((k + bk - 1) / bk));
    for (auto& v : s) v = std::ldexp(float(rand_int(8, 32)), -13);
    return s;
  }
  SharedFp8(int n, int k, int block_n, int block_k)
      : N(n), K(k), bn(block_n), bk(block_k), raw(random_fp8(size_t(n) * k)),
        scales(make_scales(n, k, block_n, block_k)), d_codes(size_t(n) * k),
        d_scales(scales) {
    Dev<uint8_t> src(raw);
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(src.p, d_codes.p, 1, N, K, g_stream));
    sync();
  }
  double at(int n, int k) const {
    return fp8(raw[size_t(n) * K + k]) *
           scales[size_t(n / bn) * ((K + bk - 1) / bk) + k / bk];
  }
};

struct Ref {
  std::vector<double> val, mag;
  explicit Ref(size_t n) : val(n, 0.0), mag(n, 0.0) {}
  void add(size_t i, double term) {
    val[i] += term;
    mag[i] += std::fabs(term);
  }
};

// Activations are stored as FP16 inside the kernels, hence a bound relative to
// the sum of the absolute terms.
void compare(const char* name, const std::vector<float>& got, const Ref& ref) {
  double worst = 0.0;
  size_t at = 0;
  for (size_t i = 0; i < ref.val.size(); ++i) {
    const double err =
        std::fabs(double(got[i]) - ref.val[i]) / (2e-3 * ref.mag[i] + 1e-5);
    if (!(err <= worst)) {
      worst = std::isfinite(double(got[i])) ? err : 1e30;
      at = i;
    }
  }
  char msg[128];
  std::snprintf(msg, sizeof(msg), "err/bound=%.3g (i=%zu got=%g ref=%g)", worst,
                at, double(got[at]), ref.val[at]);
  report(name, worst <= 1.0, msg);
}

double silu_swiglu(double g, double u, double limit) {
  if (limit > 0.0) {
    g = std::min(g, limit);
    u = std::max(-limit, std::min(u, limit));
  }
  return g / (1.0 + std::exp(-g)) * u;
}

// Routed MXFP4 experts in FP64: out[m][h] += sum_k wt * (silu(W1 x) W3 x) W2.
void routed_ref(Ref* ref, const std::vector<half>& x, const Mxfp4& w13,
                const Mxfp4& w2, const std::vector<int32_t>& ids,
                const std::vector<float>& wts, int M, int top_k, double limit) {
  const int H = w2.N, I = w2.K;
  std::vector<double> act(I);
  std::vector<double> xv(H);
  // Decode each expert once.
  std::vector<std::vector<float>> d13(w13.E), d2(w2.E);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < H; ++k) xv[k] = __half2float(x[size_t(m) * H + k]);
    for (int ki = 0; ki < top_k; ++ki) {
      const int e = ids[size_t(m) * top_k + ki];
      const float wt = wts[size_t(m) * top_k + ki];
      if (d13[e].empty()) {
        d13[e].resize(size_t(2 * I) * H);
        d2[e].resize(size_t(H) * I);
        for (int n = 0; n < 2 * I; ++n)
          for (int k = 0; k < H; ++k)
            d13[e][size_t(n) * H + k] = float(w13.at(e, n, k));
        for (int n = 0; n < H; ++n)
          for (int k = 0; k < I; ++k)
            d2[e][size_t(n) * I + k] = float(w2.at(e, n, k));
      }
      for (int i = 0; i < I; ++i) {
        const float* wg = &d13[e][size_t(i) * H];
        const float* wu = &d13[e][size_t(i + I) * H];
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          g += wg[k] * xv[k];
          u += wu[k] * xv[k];
        }
        act[i] = silu_swiglu(g, u, limit);
      }
      for (int h = 0; h < H; ++h) {
        const float* w = &d2[e][size_t(h) * I];
        double s = 0.0, a = 0.0;
        for (int i = 0; i < I; ++i) {
          s += act[i] * w[i];
          a += std::fabs(act[i] * w[i]);
        }
        ref->val[size_t(m) * H + h] += wt * s;
        ref->mag[size_t(m) * H + h] += std::fabs(wt) * a;
      }
    }
  }
}

struct Route {
  std::vector<int32_t> ids;
  std::vector<float> wts;
  Route(int M, int top_k, int E) : ids(size_t(M) * top_k), wts(ids.size()) {
    std::vector<int32_t> all(E);
    for (int e = 0; e < E; ++e) all[e] = e;
    for (int m = 0; m < M; ++m) {
      std::shuffle(all.begin(), all.end(), g_rng);
      for (int k = 0; k < top_k; ++k) {
        ids[size_t(m) * top_k + k] = all[k];
        wts[size_t(m) * top_k + k] = rand_int(1, 16) / 32.0f;
      }
    }
  }
};

// ---------------------------------------------------------------------------
// GLM loader and decode path on SM75 (QPN experts, FP32 accumulator).
// ---------------------------------------------------------------------------
void group_glm() {
  // The accumulator epilogue: odd sizes and unaligned pointers, source zeroed.
  for (int numel : {1, 3, 255, 4097, 6144 * 5 + 2}) {
    for (int off : {0, 1}) {
      std::vector<float> src(size_t(numel) + 2 + off);
      for (auto& v : src) v = float(rand_int(-100000, 100000)) / 97.0f;
      Dev<float> d_src(src);
      Dev<half> d_dst(std::vector<half>(src.size(), __float2half(-7.0f)));
      const OnecatStatus st = onecat_moe_f32_to_f16_zero(
          d_src.p + off, d_dst.p + off, numel, g_stream);
      const auto got = d_dst.get();
      const auto left = d_src.get();
      bool ok = st == ONECAT_OK;
      for (size_t i = 0; ok && i < src.size(); ++i) {
        const bool in = i >= size_t(off) && i < size_t(off) + numel;
        const half want = in ? __float2half(src[i]) : __float2half(-7.0f);
        ok = __half2float(got[i]) == __half2float(want) &&
             left[i] == (in ? 0.0f : src[i]);
      }
      char name[64];
      std::snprintf(name, sizeof(name), "f32_to_f16_zero n=%d off=%d", numel,
                    off);
      report(name, ok, st == ONECAT_OK ? "" : onecat_last_error());
    }
  }

  const int H = 6144, I = 512, E = 6, top_k = 3;
  Mxfp4 w13(E, 2 * I, H), w2(E, H, I);
  Prepacked p13(w13), p2(w2);

  // The loader keeps the QPN layout when the backend refuses the GU repacks,
  // so the refusal must leave the prepacked bytes alone.
  {
    const auto before = p13.codes.get();
    Dev<uint8_t> ws(size_t(2 * I) * H);
    OnecatMoeMxfp4QpnGuRepackDesc d{};
    d.qcodes = p13.codes.p;
    d.qscales = p13.scales.p;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_experts = E;
    d.intermediate_size = I;
    d.hidden_size = H;
    const OnecatStatus st = onecat_moe_mxfp4_qpngu_repack(&d, g_stream);
    report("mxfp4_qpngu_repack refused, codes unchanged",
           st == ONECAT_ERR_UNSUPPORTED && p13.codes.get() == before, "");
  }

  for (int M : {1, 4, 17}) {
    const std::vector<half> x = random_half(size_t(M) * H, 0.5f);
    const std::vector<half> shared = random_half(size_t(M) * H, 0.5f);
    const Route route(M, top_k, E);
    Dev<half> d_x(x), d_sh(shared), d_out16(size_t(M) * H);
    Dev<int32_t> d_ids(route.ids);
    Dev<float> d_wts(route.wts);
    Dev<float> d_acc(std::vector<float>(size_t(M) * H, 0.0f));
    Dev<uint8_t> d_ws(size_t(M) * top_k * I * 2);
    OnecatMoeMxfp4ForwardDesc d{};
    d.hidden_states = d_x.p;
    d.w13_qcodes = p13.codes.p;
    d.w13_qscales = p13.scales.p;
    d.w13_gscales = p13.gscales.p;
    d.w2_qcodes = p2.codes.p;
    d.w2_qscales = p2.scales.p;
    d.w2_gscales = p2.gscales.p;
    d.expert_ids = d_ids.p;
    d.expert_weights = d_wts.p;
    d.shared_out_fp16 = d_sh.p;
    d.output_fp32 = d_acc.p;
    d.workspace = d_ws.p;
    d.workspace_bytes = d_ws.n;
    d.num_tokens = M;
    d.num_experts = E;
    d.top_k = top_k;
    d.hidden_size = H;
    d.intermediate_size = I;
    d.swiglu_limit = 0.0f;
    CHECK_OK(onecat_moe_mxfp4_qpn_forward_overlap_fp32(g_sess, &d, g_stream));
    const OnecatStatus st = onecat_moe_f32_to_f16_zero(
        d_acc.p, d_out16.p, M * H, g_stream);
    char name[96];
    std::snprintf(name, sizeof(name), "glm moe M=%d fp16 epilogue", M);
    if (st != ONECAT_OK) {
      report(name, false, onecat_last_error());
      continue;
    }
    Ref ref(size_t(M) * H);
    routed_ref(&ref, x, w13, w2, route.ids, route.wts, M, top_k, 0.0);
    for (size_t i = 0; i < ref.val.size(); ++i)
      ref.add(i, __half2float(shared[i]));
    std::vector<float> got;
    for (half h : d_out16.get()) got.push_back(__half2float(h));
    compare(name, got, ref);
  }
}

// ---------------------------------------------------------------------------
// moe_fused_forward: only FP8 packings may reach the FP8 kernels.
// ---------------------------------------------------------------------------
void group_layout() {
  const int H = 256, I = 128, E = 4, M = 3, top_k = 2;
  const std::vector<half> x = random_half(size_t(M) * H, 0.5f);
  const Route route(M, top_k, E);
  const std::vector<uint8_t> c13 = random_fp8(size_t(E) * 2 * I * H);
  const std::vector<uint8_t> c2 = random_fp8(size_t(E) * H * I);
  Dev<half> d_x(x);
  Dev<int32_t> d_ids(route.ids);
  Dev<float> d_wts(route.wts);
  Dev<uint8_t> d_ws(size_t(M) * top_k * I * 2);

  auto run = [&](OnecatQuantLayout layout, int block, bool fp32,
                 const uint8_t* w13, const float* s13, const uint8_t* w2,
                 const float* s2, void* out) {
    OnecatMoeFusedDesc d{};
    d.hidden_states = d_x.p;
    d.w13_codes = w13;
    d.w13_scales = s13;
    d.w2_codes = w2;
    d.w2_scales = s2;
    d.expert_ids = d_ids.p;
    d.expert_weights = d_wts.p;
    d.output = out;
    d.workspace = d_ws.p;
    d.workspace_bytes = d_ws.n;
    d.num_tokens = M;
    d.num_experts = E;
    d.top_k = top_k;
    d.hidden_size = H;
    d.intermediate_size = I;
    d.layout = layout;
    d.block_n = block;
    d.block_k = block;
    return fp32 ? onecat_moe_fused_forward_fp32(g_sess, &d, g_stream)
                : onecat_moe_fused_forward(g_sess, &d, g_stream);
  };

  Dev<uint8_t> d_c13(c13), d_c2(c2);
  Dev<float> d_s(std::vector<float>(size_t(E) * 2 * I * H / (32 * 32), 0.01f));
  const std::pair<OnecatQuantLayout, const char*> kForeign[] = {
      {ONECAT_LAYOUT_NVFP4_RAW, "NVFP4_RAW"},
      {ONECAT_LAYOUT_NVFP4_QPN2, "NVFP4_QPN2"},
      {ONECAT_LAYOUT_NVFP4_TURBOMIND, "NVFP4_TURBOMIND"},
      {ONECAT_LAYOUT_MXFP4_V41, "MXFP4_V41"},
      {ONECAT_LAYOUT_AWQ_QPN, "AWQ_QPN"},
      {ONECAT_LAYOUT_MARLIN, "MARLIN"},
      {ONECAT_LAYOUT_GGUF_NATIVE, "GGUF_NATIVE"}};
  for (const auto& f : kForeign) {
    for (bool fp32 : {false, true}) {
      const std::vector<float> canary(size_t(M) * H, 123.5f);
      Dev<float> d_out(canary);
      const OnecatStatus st = run(f.first, 32, fp32, d_c13.p, d_s.p, d_c2.p,
                                  d_s.p, d_out.p);
      char name[96];
      std::snprintf(name, sizeof(name), "fused %s fp32=%d refused", f.second,
                    int(fp32));
      report(name, st == ONECAT_ERR_UNSUPPORTED && d_out.get() == canary, "");
    }
  }

  // The FP8 packings keep computing.
  const int block = 128;
  const std::pair<OnecatQuantLayout, const char*> kFp8[] = {
      {ONECAT_LAYOUT_ROW_MAJOR, "ROW_MAJOR"},
      {ONECAT_LAYOUT_FP8_BLOCK32, "FP8_BLOCK32"},
      {ONECAT_LAYOUT_FP8_QPN8, "FP8_QPN8"}};
  const size_t sn13 = (2 * I + block - 1) / block, sk13 = H / block;
  const size_t sn2 = H / block, sk2 = (I + block - 1) / block;
  std::vector<float> s13(E * sn13 * sk13), s2(E * sn2 * sk2);
  for (auto& v : s13) v = std::ldexp(float(rand_int(8, 32)), -13);
  for (auto& v : s2) v = std::ldexp(float(rand_int(8, 32)), -13);
  Ref ref(size_t(M) * H);
  for (int m = 0; m < M; ++m) {
    for (int ki = 0; ki < top_k; ++ki) {
      const int e = route.ids[m * top_k + ki];
      const double wt = route.wts[m * top_k + ki];
      std::vector<double> act(I);
      for (int i = 0; i < I; ++i) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          const double xv = __half2float(x[size_t(m) * H + k]);
          g += xv * fp8(c13[(size_t(e) * 2 * I + i) * H + k]) *
               s13[(e * sn13 + i / block) * sk13 + k / block];
          u += xv * fp8(c13[(size_t(e) * 2 * I + i + I) * H + k]) *
               s13[(e * sn13 + (i + I) / block) * sk13 + k / block];
        }
        act[i] = silu_swiglu(g, u, 0.0);
      }
      for (int h = 0; h < H; ++h) {
        for (int i = 0; i < I; ++i) {
          ref.add(size_t(m) * H + h,
                  wt * act[i] * fp8(c2[(size_t(e) * H + h) * I + i]) *
                      s2[(e * sn2 + h / block) * sk2 + i / block]);
        }
      }
    }
  }
  Dev<float> d_s13(s13), d_s2(s2);
  Dev<uint8_t> d_q13(c13.size()), d_q2(c2.size());
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_c13.p, d_q13.p, E, 2 * I, H, g_stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_c2.p, d_q2.p, E, H, I, g_stream));
  sync();
  for (const auto& f : kFp8) {
    const bool q = f.first == ONECAT_LAYOUT_FP8_QPN8;
    Dev<float> d_out(size_t(M) * H);
    const OnecatStatus st =
        run(f.first, block, true, q ? d_q13.p : d_c13.p, d_s13.p,
            q ? d_q2.p : d_c2.p, d_s2.p, d_out.p);
    char name[96];
    std::snprintf(name, sizeof(name), "fused %s value", f.second);
    if (st != ONECAT_OK) {
      report(name, false, onecat_last_error());
      continue;
    }
    compare(name, d_out.get(), ref);
  }
}

// ---------------------------------------------------------------------------
// sg4 entry points: partial mode [4, M, H] and direct mode.
// ---------------------------------------------------------------------------
void group_sg4() {
  const int H = 5120, E = 8, top_k = 6;
  struct Shape {
    int I, M, bk;
  };
  // I=576: TP4, I=288: TP8. bk 0 stands for one scale per output row.
  const Shape shapes[] = {{576, 1, 32},  {576, 8, 32}, {576, 24, 32},
                          {576, 4, 16},  {576, 4, 0},  {288, 1, 32},
                          {288, 8, 32}};
  for (const Shape& s : shapes) {
    const int I = s.I, M = s.M;
    const int bn = s.bk ? 32 : 1, bk = s.bk ? s.bk : I;
    Mxfp4 w13(E, 2 * I, H), w2(E, H, I);
    Prepacked p13(w13), p2(w2);
    SharedFp8 dn(H, I, bn, bk);
    const std::vector<half> x = random_half(size_t(M) * H, 0.5f);
    const std::vector<half> mid = random_half(size_t(M) * I, 0.5f);
    const std::vector<half> shared = random_half(size_t(M) * H, 0.5f);
    const Route route(M, top_k, E);
    Dev<half> d_x(x), d_mid(mid), d_sh(shared);
    Dev<int32_t> d_ids(route.ids);
    Dev<float> d_wts(route.wts);
    Dev<uint8_t> d_ws(size_t(M) * top_k * I * 2);
    Dev<int32_t> d_plan(size_t(M) * top_k + E + 1);

    Ref routed(size_t(M) * H);
    routed_ref(&routed, x, w13, w2, route.ids, route.wts, M, top_k, 10.0);
    Ref with_shared_dn = routed;
    for (int m = 0; m < M; ++m)
      for (int h = 0; h < H; ++h)
        for (int i = 0; i < I; ++i)
          with_shared_dn.add(size_t(m) * H + h,
                             __half2float(mid[size_t(m) * I + i]) * dn.at(h, i));
    Ref with_shared_out = routed;
    for (size_t i = 0; i < with_shared_out.val.size(); ++i)
      with_shared_out.add(i, __half2float(shared[i]));

    const size_t part = size_t(M) * H;
    for (bool fused : {false, true}) {
      for (bool parts : {true, false}) {
        const std::vector<float> canary(part, 321.25f);
        Dev<float> d_out(canary);
        // Four parts, NaN-filled, plus a guard behind them.
        std::vector<float> init(4 * part + 64, NAN);
        std::fill(init.end() - 64, init.end(), 77.0f);
        Dev<float> d_part(init);
        OnecatMoeMxfp4ForwardDesc d{};
        d.hidden_states = d_x.p;
        d.w13_qcodes = p13.codes.p;
        d.w13_qscales = p13.scales.p;
        d.w13_gscales = p13.gscales.p;
        d.w2_qcodes = p2.codes.p;
        d.w2_qscales = p2.scales.p;
        d.w2_gscales = p2.gscales.p;
        d.expert_ids = d_ids.p;
        d.expert_weights = d_wts.p;
        // The planned call hands over the shared output it wants added by the
        // caller (partial mode) or by the kernel (direct mode).
        d.shared_out_fp16 = fused ? nullptr : d_sh.p;
        d.output_fp32 = d_out.p;
        d.workspace = d_ws.p;
        d.workspace_bytes = d_ws.n;
        d.num_tokens = M;
        d.num_experts = E;
        d.top_k = top_k;
        d.hidden_size = H;
        d.intermediate_size = I;
        d.swiglu_limit = 10.0f;
        const int32_t* perm = d_plan.p;
        float* w2_part = parts ? d_part.p : nullptr;
        const OnecatStatus st =
            fused ? onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
                        g_sess, &d, perm, perm, perm, dn.d_codes.p,
                        dn.d_scales.p, d_mid.p, bn, bk, w2_part, g_stream)
                  : onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
                        g_sess, &d, perm, perm, perm, w2_part, g_stream);
        char name[96];
        std::snprintf(name, sizeof(name), "sg4 %s %s I=%d M=%d bk=%d",
                      fused ? "fused_shared" : "planned",
                      parts ? "parts" : "direct", I, M, bk);
        if (st != ONECAT_OK) {
          report(name, false, onecat_last_error());
          continue;
        }
        if (!parts) {
          compare(name, d_out.get(),
                  fused ? with_shared_dn : with_shared_out);
          continue;
        }
        const auto p = d_part.get();
        std::vector<float> folded(part);
        for (size_t i = 0; i < part; ++i)
          folded[i] = ((p[i] + p[part + i]) + p[2 * part + i]) + p[3 * part + i];
        compare(name, folded, fused ? with_shared_dn : routed);
        bool clean = d_out.get() == canary;
        for (size_t i = 4 * part; i < p.size(); ++i) clean &= p[i] == 77.0f;
        std::strncat(name, " bounds", sizeof(name) - std::strlen(name) - 1);
        report(name, clean, "output untouched, nothing past the parts");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CHECK_OK(onecat_session_create(0, &g_sess));
  CHECK_OK(onecat_stream_create(g_sess, 0, &g_stream));
  auto want = [&](const char* group) {
    if (argc < 2) return true;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], group) == 0) return true;
    return false;
  };
  if (want("glm")) group_glm();
  if (want("layout")) group_layout();
  if (want("sg4")) group_sg4();
  std::printf("passed=%d failed=%d\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
