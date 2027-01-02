// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// NVFP4 (QPN2) weights times the rows of a verify pass or of a short prompt,
// through onecat_dense_linear_ex, against FP64:
//   - every value is right, whatever the number of rows;
//   - where one kernel serves a range of row counts, a row has the same bits
//     for all of them, and for each count at any place among the others;
//   - the K16 twin of a gated output holds the same bits;
//   - nothing is written outside the outputs, and nothing is read past the end
//     of the inputs (they end where their mapping ends).

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "kernels/common/core_common.cuh"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using half = __half;

int g_failures = 0;

#define CHECK(cond, ...)                                            \
  do {                                                              \
    if (!(cond)) {                                                  \
      if (g_failures < 20) {                                        \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                          \
        std::fprintf(stderr, "\n");                                 \
      }                                                             \
      ++g_failures;                                                 \
    }                                                               \
  } while (0)

constexpr size_t kGuard = 64;  // elements before and after every output
constexpr unsigned char kFill = 0x5a;
constexpr uint16_t kFill16 = 0x5a5a;

struct Shape {
  const char* name;
  std::vector<int> outs;  // widths
  int k;
  bool gated;
  int same_from, same_to;  // row counts that give a row the same bits, if any
};

// The exact sums over K and the sums of the magnitudes. The weights are decoded
// here without the kernels' helpers: a nibble is an E2M1 value, nibble p of a
// word holds input 2 * (p % 4) + p / 4 of its eight, and a group of 16 inputs
// has one E4M3 scale.
__global__ void exact_sums(const uint2* codes, const uint8_t* scales,
                           const half* a, double2* out, int m, int n, int k) {
  const size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= static_cast<size_t>(m) * n) return;
  const int row = static_cast<int>(id / n);
  const int col = static_cast<int>(id % n);
  const int lane = onecat::sm70::qpn2_lane_from_col(col % 32);
  const int groups = k / 16;
  double sum = 0.0;
  double size = 0.0;
  for (int g = 0; g < groups; ++g) {
    const size_t at = (static_cast<size_t>(col / 32) * groups + g) * 32 + lane;
    const uint2 word = codes[at];
    const int s = scales[at];
    const int e = (s >> 3) & 15;
    const double scale =
        e == 0 ? (s & 7) / 512.0 : ldexp(1.0 + (s & 7) / 8.0, e - 7);
    for (int p = 0; p < 16; ++p) {
      const uint32_t nibble =
          ((p < 8 ? word.x : word.y) >> (4 * (p % 8))) & 15u;
      const int code = nibble & 7;
      const double size_w =
          code < 4 ? 0.5 * code : (code < 6 ? code - 2.0 : 2.0 * code - 8.0);
      const double w = (nibble & 8u ? -1.0 : 1.0) * size_w * scale;
      const int input = g * 16 + (p / 8) * 8 + 2 * (p % 4) + (p % 8) / 4;
      const double v =
          w * __half2float(a[static_cast<size_t>(row) * k + input]);
      sum += v;
      size += fabs(v);
    }
  }
  out[id] = make_double2(sum, size);
}

class Gpu {
 public:
  explicit Gpu(cudaStream_t s) : stream_(s) {}
  ~Gpu() {
    for (void* p : held_) cudaFree(p);
  }
  // Memory whose last byte is the last one of its mapping: a read past the end
  // is a fault. The allocation behind it is given back.
  char* at_the_end(size_t bytes) {
    constexpr size_t kPage = size_t(2) << 20;
    const size_t whole = (bytes + kPage - 1) / kPage * kPage;
    void* p = nullptr;
    void* behind = nullptr;
    CHECK(cudaMalloc(&p, whole) == cudaSuccess, "cudaMalloc %zu", whole);
    if (cudaMalloc(&behind, kPage) == cudaSuccess) cudaFree(behind);
    held_.push_back(p);
    return static_cast<char*>(p) + (whole - bytes);
  }
  char* get(size_t bytes) {
    void* p = nullptr;
    CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "cudaMalloc %zu", bytes);
    held_.push_back(p);
    return static_cast<char*>(p);
  }
  void put(void* dst, const void* src, size_t bytes) {
    cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(nullptr);
  }
  void fill(void* dst, size_t bytes) {
    cudaMemsetAsync(dst, kFill, bytes, stream_);
  }
  template <typename T>
  std::vector<T> back(const void* src, size_t n) {
    std::vector<T> v(n);
    cudaStreamSynchronize(stream_);
    cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
  }

 private:
  cudaStream_t stream_;
  std::vector<void*> held_;
};

void run(const Shape& shape, OnecatSession sess, std::mt19937_64& rng) {
  const OnecatStream st = onecat_session_compute_stream(sess);
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  Gpu gpu(cs);
  int n_out = 0;
  for (int n : shape.outs) n_out += n;
  const int n = shape.gated ? 2 * n_out : n_out;
  const int k = shape.k;
  // Without a gate these reach all ten blocks of nvfp4_tiles_sm70.cu.
  const std::vector<int> rows = {
      9,   10,  15,  16,  17,  24,  25,  31,  32,  33,  40,  41,  47,
      48,  55,  56,  57,  64,  65,  72,  88,  96,  100, 112, 113, 128,
      130, 139, 160, 192, 200, 256, 320, 384, 448, 511, 512};
  const int most = rows.back();

  const size_t words = static_cast<size_t>(n / 32) * (k / 16) * 32;
  std::vector<uint64_t> code(words);
  std::vector<uint8_t> scale(words);
  for (auto& c : code) c = rng();
  for (auto& s : scale) s = static_cast<uint8_t>(0x20 + rng() % 0x18);
  std::normal_distribution<float> normal;
  std::vector<half> a(static_cast<size_t>(most) * k);
  for (auto& v : a) v = __float2half_rn(normal(rng));
  const float global_scale = 1.6f / std::sqrt(static_cast<float>(k));

  char* const d_code = gpu.at_the_end(words * 8);
  char* const d_scale = gpu.at_the_end(words);
  gpu.put(d_code, code.data(), words * 8);
  gpu.put(d_scale, scale.data(), words);
  const size_t a_bytes = a.size() * sizeof(half);
  char* const a_end = gpu.at_the_end(a_bytes) + a_bytes;

  // Exact values of all rows.
  gpu.put(a_end - a_bytes, a.data(), a_bytes);
  auto* const d_exact = reinterpret_cast<double2*>(
      gpu.get(static_cast<size_t>(most) * n * sizeof(double2)));
  exact_sums<<<static_cast<int>((static_cast<size_t>(most) * n + 255) / 256),
               256, 0, cs>>>(reinterpret_cast<const uint2*>(d_code),
                             reinterpret_cast<const uint8_t*>(d_scale),
                             reinterpret_cast<const half*>(a_end - a_bytes),
                             d_exact, most, n, k);
  CHECK(cudaGetLastError() == cudaSuccess, "reference kernel");
  const auto exact = gpu.back<double2>(d_exact, static_cast<size_t>(most) * n);
  std::vector<double> want(static_cast<size_t>(most) * n_out);
  std::vector<double> allowed(want.size());
  for (int r = 0; r < most; ++r) {
    for (int c = 0; c < n_out; ++c) {
      const double2 x = exact[static_cast<size_t>(r) * n + c];
      double v = x.x * global_scale;
      double e = x.y * global_scale * 4.8e-7 + std::fabs(v) * 2e-7;
      if (shape.gated) {
        const double2 y = exact[static_cast<size_t>(r) * n + n_out + c];
        const double up = y.x * global_scale;
        const double up_e = y.y * global_scale * 4.8e-7 + std::fabs(up) * 2e-7;
        const double silu = v / (1.0 + std::exp(-v));
        e = 1.1 * e * std::fabs(up) + std::fabs(silu) * up_e;
        v = silu * up;
        e += std::fabs(v) * 1e-6;
      }
      const size_t i = static_cast<size_t>(r) * n_out + c;
      want[i] = v;
      allowed[i] = e + std::fabs(v) * 4.9e-4 + 3e-8;  // half an FP16 step
    }
  }

  std::vector<char*> d_out;
  std::vector<void*> outputs;
  for (int width : shape.outs) {
    d_out.push_back(
        gpu.get((static_cast<size_t>(most) * width + 2 * kGuard) * 2));
    outputs.push_back(d_out.back() + kGuard * 2);
  }
  char* const d_k16 =
      shape.gated
          ? gpu.get((static_cast<size_t>(most) * n_out + 2 * kGuard) * 2)
          : nullptr;
  const size_t ws_bytes = static_cast<size_t>(most) * std::max(n, k) * 16;
  char* const ws = gpu.get(ws_bytes);

  auto multiply = [&](int m, const std::vector<half>& input) {
    gpu.put(a_end - static_cast<size_t>(m) * k * 2, input.data(),
            static_cast<size_t>(m) * k * 2);
    const void* code_list[1] = {d_code};
    const void* scale_list[1] = {d_scale};
    const int32_t w_n[1] = {n};
    OnecatDenseLinearExDesc d{};
    d.a_fp16 = a_end - static_cast<size_t>(m) * k * 2;
    d.w_codes = code_list;
    d.w_scales = scale_list;
    d.global_scales = &global_scale;
    d.outputs = outputs.data();
    d.out_k16 = d_k16 != nullptr ? d_k16 + kGuard * 2 : nullptr;
    d.w_n_list = w_n;
    d.out_n_list = shape.outs.data();
    d.workspace = ws;
    d.workspace_bytes = ws_bytes;
    d.num_weights = 1;
    d.num_outs = static_cast<int32_t>(shape.outs.size());
    d.m = m;
    d.k = k;
    d.weight_dtype = ONECAT_DTYPE_NVFP4_E2M1;
    d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    d.fuse_silu_mul = shape.gated;
    for (size_t o = 0; o < d_out.size(); ++o) {
      gpu.fill(d_out[o],
               (static_cast<size_t>(most) * shape.outs[o] + 2 * kGuard) * 2);
    }
    if (d_k16 != nullptr) {
      gpu.fill(d_k16, (static_cast<size_t>(most) * n_out + 2 * kGuard) * 2);
    }
    const OnecatStatus status = onecat_dense_linear_ex(sess, &d, st);
    CHECK(status == ONECAT_OK, "%s, %d rows: %s", shape.name, m,
          onecat_last_error());
    CHECK(cudaStreamSynchronize(cs) == cudaSuccess,
          "%s, %d rows: the kernel failed", shape.name, m);

    // All outputs side by side; what lies around them must be untouched.
    std::vector<uint16_t> got(static_cast<size_t>(m) * n_out);
    int col = 0;
    for (size_t o = 0; o < d_out.size(); ++o) {
      const int width = shape.outs[o];
      const auto raw = gpu.back<uint16_t>(
          d_out[o], static_cast<size_t>(most) * width + 2 * kGuard);
      const size_t end = kGuard + static_cast<size_t>(m) * width;
      const auto clean = [](uint16_t v) { return v == kFill16; };
      CHECK(std::all_of(raw.begin(), raw.begin() + kGuard, clean) &&
                std::all_of(raw.begin() + end, raw.end(), clean),
            "%s, %d rows: written outside output %zu", shape.name, m, o);
      for (int r = 0; r < m; ++r) {
        std::memcpy(&got[static_cast<size_t>(r) * n_out + col],
                    &raw[kGuard + static_cast<size_t>(r) * width], width * 2);
      }
      col += width;
    }
    if (d_k16 != nullptr && m >= 9) {
      const auto raw = gpu.back<uint16_t>(
          d_k16, static_cast<size_t>(most) * n_out + 2 * kGuard);
      const size_t end = kGuard + static_cast<size_t>(m) * n_out;
      size_t wrong = 0;
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n_out; ++c) {
          const size_t at =
              (static_cast<size_t>(c / 16) * m + r) * 16 + c % 16 + kGuard;
          wrong += raw[at] != got[static_cast<size_t>(r) * n_out + c];
        }
      }
      const auto clean = [](uint16_t v) { return v == kFill16; };
      CHECK(wrong == 0, "%s, %d rows: %zu values of the K16 twin differ",
            shape.name, m, wrong);
      CHECK(std::all_of(raw.begin(), raw.begin() + kGuard, clean) &&
                std::all_of(raw.begin() + end, raw.end(), clean),
            "%s, %d rows: written outside the K16 twin", shape.name, m);
    }
    return got;
  };

  const std::vector<uint16_t> same =
      shape.same_to > 0 ? multiply(shape.same_to, a) : std::vector<uint16_t>();
  for (int m : rows) {
    const std::vector<uint16_t> got = multiply(m, a);
    size_t wrong = 0;
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      half h;
      std::memcpy(&h, &got[i], 2);
      const double e = std::fabs(__half2float(h) - want[i]) / allowed[i];
      wrong += !(e <= 1.0);
      worst = std::max(worst, e);
    }
    CHECK(wrong == 0,
          "%s, %d rows: %zu of %zu values are wrong, the worst by %.1f times "
          "what is allowed",
          shape.name, m, wrong, got.size(), worst);
    if (m >= shape.same_from && m <= shape.same_to) {
      size_t other = 0;
      for (size_t i = 0; i < got.size(); ++i) other += got[i] != same[i];
      CHECK(other == 0,
            "%s: %zu of %zu values depend on the number of rows (%d or %d)",
            shape.name, other, got.size(), m, shape.same_to);
    }
  }

  // The same rows in the opposite order.
  for (int m : {47, 64, 139, 200}) {
    std::vector<half> turned(static_cast<size_t>(m) * k);
    for (int r = 0; r < m; ++r) {
      std::memcpy(&turned[static_cast<size_t>(r) * k],
                  &a[static_cast<size_t>(m - 1 - r) * k],
                  static_cast<size_t>(k) * 2);
    }
    const std::vector<uint16_t> one_way = multiply(m, a);
    const std::vector<uint16_t> got = multiply(m, turned);
    size_t other = 0;
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n_out; ++c) {
        other += got[static_cast<size_t>(m - 1 - r) * n_out + c] !=
                 one_way[static_cast<size_t>(r) * n_out + c];
      }
    }
    CHECK(other == 0,
          "%s, %d rows: %zu values depend on the place of their row",
          shape.name, m, other);
  }
  std::printf("%-46s %zu row counts\n", shape.name, rows.size());
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "no session: %s\n", onecat_last_error());
    return 1;
  }
  std::mt19937_64 rng(20261224);
  const Shape shapes[] = {
      {"gate and up", {4992}, 6656, true, 17, 512},
      {"gate and up, odd tiles, half a chunk", {4960}, 3456, true, 17, 512},
      {"down projection", {6656}, 4992, false, 0, 0},
      {"output projection of the attention", {6656}, 1024, false, 0, 0},
      {"query, gate, key and value",
       {1024, 1024, 128, 128},
       6656,
       false,
       17,
       24},
      {"one tile", {32}, 1920, false, 0, 0},
      {"39 tiles", {1248}, 2560, false, 0, 0},
      {"76 tiles, a chunk and an eighth", {1024, 1408}, 1152, false, 17, 24},
      {"104 tiles", {3328}, 6656, false, 0, 0},
      {"160 column tiles", {5120}, 4352, false, 0, 0},
  };
  for (const Shape& s : shapes) run(s, sess, rng);
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "%d checks failed\n", g_failures);
    return 1;
  }
  std::printf("all values are right\n");
  return 0;
}
