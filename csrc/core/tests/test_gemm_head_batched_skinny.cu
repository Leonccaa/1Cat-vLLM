// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — skinny head-batched FP16 GEMM (SM70/SM75 real silicon).
//
// onecat_gemm_fp16_head_batched serves a few rows of a product in the range of the library's
// tensor-core kernel with that kernel and every other call with cuBLAS. The test holds the
// expected side of every product as a literal of the architecture and launches the kernel itself
// for the kernel's bytes: a served product returns them, another one does not. A cuBLAS result of
// the same product (x two bytes off its alignment, one of the other calls) shows that the kernel's
// bytes are not what cuBLAS returns; cuBLAS's own bytes can move with the alignment of x, so they
// are no reference for a product left to cuBLAS.
//   T1  every row count up to 18 and 40 for three shapes: the result against a double precision
//       host reference and against cuBLAS, the kernel's bytes on the expected side only, nothing
//       written behind the last row.
//   T2  the edges of the range (heads, k, n, CTA count, weight volume, the tile) at the first
//       and the last served row count: the kernel's bytes on the expected side only.
//   T3  w off the alignment: not the kernel's bytes. out off the alignment: the kernel's bytes.
//   T4  no row: nothing is written.
// STRICT HYGIENE: no Torch, no getenv.

#include "kernels/gemm/fp16_head_batched.cuh"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using onecat::head_batched::kSkinny;

constexpr size_t kGuard = 4096;       // poisoned FP16 values behind every output
constexpr uint16_t kPoison = 0x7e00;  // a NaN no product of the test yields
constexpr size_t kOff = 1;            // FP16 values an operand is moved off its alignment

#define REQUIRE_OK(expr)                                                                   \
  do {                                                                                     \
    const OnecatStatus st_ = (expr);                                                       \
    if (st_ != ONECAT_OK) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__, __LINE__, #expr,   \
                   static_cast<int>(st_), onecat_last_error());                            \
      return false;                                                                        \
    }                                                                                      \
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
  // The buffer from FP16 value `values` on.
  void* at(size_t values) const { return static_cast<char*>(ptr) + values * sizeof(uint16_t); }
};

void upload(void* dst, const std::vector<uint16_t>& host, OnecatStream stream) {
  onecat_memcpy_h2d_async(dst, host.data(), host.size() * sizeof(uint16_t), stream);
  onecat_stream_sync(stream);
}

std::vector<uint16_t> download(const void* src, size_t count, OnecatStream stream) {
  std::vector<uint16_t> host(count);
  onecat_memcpy_d2h_async(host.data(), src, count * sizeof(uint16_t), stream);
  onecat_stream_sync(stream);
  return host;
}

uint16_t half_bits(float v) {
  const __half h = __float2half_rn(v);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

double half_value(uint16_t bits) {
  __half h;
  std::memcpy(&h, &bits, sizeof(bits));
  return static_cast<double>(__half2float(h));
}

std::vector<uint16_t> random_halves(std::mt19937& rng, size_t count, float sigma) {
  std::normal_distribution<float> gauss(0.0f, sigma);
  std::vector<uint16_t> v(count);
  for (auto& bits : v) bits = half_bits(gauss(rng));
  return v;
}

struct Shape {
  int heads, k, n;
};

// The kernel can compute the product at all (its mma rows and its tile), in its range or not.
bool kernel_fits(Shape s, int m) {
  return m <= kSkinny.max_rows && s.n % kSkinny.n_multiple == 0 && s.k % kSkinny.k_multiple == 0;
}

// What the entry must do, as literals of the architecture: the first and the last row count it
// sends to the kernel, and for the edges of the range a shape just inside and one just outside
// (at those two row counts).
struct Edge {
  Shape shape;
  bool served;
  const char* what;
};
constexpr int kFirstRow = 2;
constexpr Edge kTuringEdges[] = {
    {{4, 1024, 256}, true, "4 heads"},          {{3, 1024, 512}, false, "below 4 heads"},
    {{128, 160, 256}, true, "128 heads"},       {{129, 160, 256}, false, "above 128 heads"},
    {{64, 512, 512}, true, "2^24 weights"},     {{65, 512, 512}, false, "above 2^24 weights"},
    {{48, 160, 320}, true, "n on the tile"},    {{48, 160, 288}, false, "n off the tile"},
    {{48, 160, 192}, false, "n below 256"},     {{16, 160, 576}, false, "n above 512"},
    {{48, 160, 256}, true, "k on the tile"},    {{48, 176, 256}, false, "k off the tile"},
    {{48, 128, 256}, false, "k below 160"},      {{16, 1056, 256}, false, "k above 1024"},
};
constexpr Edge kVoltaEdges[] = {
    {{64, 128, 256}, true, "64 CTAs"},          {{63, 128, 256}, false, "63 CTAs"},
    {{128, 128, 256}, true, "128 heads"},       {{129, 128, 256}, false, "above 128 heads"},
    {{128, 1024, 256}, true, "2^25 weights"},   {{128, 1024, 512}, false, "above 2^25 weights"},
    {{64, 136, 256}, true, "k on the tile"},    {{64, 132, 256}, false, "k off the tile"},
    {{64, 120, 256}, false, "k below 128"},     {{64, 1032, 256}, false, "k above 1024"},
    {{64, 128, 320}, false, "n off the tile"},  {{64, 128, 768}, false, "n above 512"},
};

// What the loaded library must do: the last row it sends to its kernel and its edges.
struct Expected {
  int last_row;
  const Edge* edges;
  size_t num_edges;
};
Expected expected;

// The two absorbed projections of an MLA with 64 heads (256 -> 512 and 512 -> 256) and a smaller
// product; all three are in the range of both kernels from kFirstRow to the last row of the library.
constexpr Shape kShapes[] = {{64, 256, 512}, {64, 512, 256}, {96, 160, 256}};

// One product on the device: x and w once aligned and once kOff values off, two outputs.
struct Product {
  Shape shape;
  int rows;
  std::vector<uint16_t> x, w;
  Dev dx, dx_off, dw, dw_off, out_a, out_b;
  size_t out_values() const { return static_cast<size_t>(rows) * shape.heads * shape.n; }

  Product(OnecatSession sess, OnecatStream stream, std::mt19937& rng, Shape s, int m)
      : shape(s),
        rows(m),
        x(random_halves(rng, static_cast<size_t>(m) * s.heads * s.k, 1.0f)),
        w(random_halves(rng, static_cast<size_t>(s.heads) * s.k * s.n,
                        1.0f / std::sqrt(static_cast<float>(s.k)))),
        dx(sess, x.size() * 2),
        dx_off(sess, (x.size() + kOff) * 2),
        dw(sess, w.size() * 2),
        dw_off(sess, (w.size() + kOff) * 2),
        out_a(sess, (out_values() + kGuard + kOff) * 2),
        out_b(sess, (out_values() + kGuard + kOff) * 2) {
    upload(dx.ptr, x, stream);
    upload(dx_off.at(kOff), x, stream);
    upload(dw.ptr, w, stream);
    upload(dw_off.at(kOff), w, stream);
  }

  // The kernel of the library on the aligned operands, launched without the entry: the bytes a
  // served call returns.
  bool run_kernel(OnecatStream stream, const Dev& out, std::vector<uint16_t>* result) const {
    upload(out.ptr, std::vector<uint16_t>(out_values() + kGuard + kOff, kPoison), stream);
    REQUIRE_OK(onecat::head_batched::launch_skinny(
        static_cast<const __half*>(dx.ptr), static_cast<const __half*>(dw.ptr),
        static_cast<__half*>(out.ptr), rows, shape.heads, shape.k, shape.n,
        onecat::detail::unwrap_stream(stream)));
    *result = download(out.ptr, out_values() + kGuard, stream);
    return true;
  }

  // Runs one product through the entry into `out` (from value `out_off` on) and returns it with
  // its guard.
  bool run(OnecatSession sess, OnecatStream stream, const void* x_ptr, const void* w_ptr,
           const Dev& out, size_t out_off, std::vector<uint16_t>* result) const {
    upload(out.ptr, std::vector<uint16_t>(out_values() + kGuard + kOff, kPoison), stream);
    OnecatGemmFp16HeadBatchedDesc d{};
    d.x = x_ptr;
    d.w = w_ptr;
    d.out = out.at(out_off);
    d.m = rows;
    d.heads = shape.heads;
    d.k = shape.k;
    d.n = shape.n;
    REQUIRE_OK(onecat_gemm_fp16_head_batched(sess, &d, stream));
    *result = download(out.at(out_off), out_values() + kGuard, stream);
    return true;
  }

  // The product in double precision, [rows, heads, n].
  std::vector<double> reference() const {
    std::vector<double> ref(out_values(), 0.0);
    for (int h = 0; h < shape.heads; ++h) {
      const uint16_t* wh = &w[static_cast<size_t>(h) * shape.k * shape.n];
      for (int t = 0; t < rows; ++t) {
        double* dst = &ref[(static_cast<size_t>(t) * shape.heads + h) * shape.n];
        const uint16_t* xv = &x[(static_cast<size_t>(t) * shape.heads + h) * shape.k];
        for (int i = 0; i < shape.k; ++i) {
          const double xi = half_value(xv[i]);
          for (int j = 0; j < shape.n; ++j) {
            dst[j] += xi * half_value(wh[static_cast<size_t>(i) * shape.n + j]);
          }
        }
      }
    }
    return ref;
  }
};

double rel_rms(const std::vector<uint16_t>& got, const std::vector<double>& want) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double diff = half_value(got[i]) - want[i];
    err += diff * diff;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(err / norm) : INFINITY;
}

bool guard_intact(const std::vector<uint16_t>& got, size_t values) {
  for (size_t i = values; i < got.size(); ++i) {
    if (got[i] != kPoison) return false;
  }
  return true;
}

// Products per expected side, and how many of them the bytes can tell from the other side (the
// kernel can compute the product and its bytes are not those of the cuBLAS call).
struct Tally {
  int kernel = 0, kernel_told_apart = 0, cublas = 0, cublas_told_apart = 0;
};

// One product through the entry: against the host reference, and the kernel's bytes if and only
// if `served`. A product left to cuBLAS may return the kernel's bytes only where cuBLAS returns
// them as well (then the bytes tell nothing; the tally bounds how often that happens).
bool check_product(OnecatSession sess, OnecatStream stream, std::mt19937& rng, Shape s, int m,
                   bool served, Tally* tally) {
  const Product p(sess, stream, rng, s, m);
  const bool with_kernel = kernel_fits(s, m);
  if (served && !with_kernel) {
    std::fprintf(stderr, "[FAIL] heads %d k %d n %d m %d: expected on a kernel that cannot run it\n",
                 s.heads, s.k, s.n, m);
    return false;
  }
  std::vector<uint16_t> got, cublas, kernel;
  if (!p.run(sess, stream, p.dx.ptr, p.dw.ptr, p.out_a, 0, &got) ||
      !p.run(sess, stream, p.dx_off.at(kOff), p.dw.ptr, p.out_b, 0, &cublas) ||
      (with_kernel && !p.run_kernel(stream, p.out_b, &kernel))) {
    return false;
  }
  const size_t values = p.out_values();
  const std::vector<double> ref = p.reference();
  const double err = rel_rms(got, ref), err_cublas = rel_rms(cublas, ref);
  const bool told_apart = with_kernel && kernel != cublas;
  std::printf("heads %3d k %4d n %3d m %2d %s: rel RMS %.3e (cuBLAS %.3e)%s\n", s.heads, s.k, s.n,
              m, served ? "kernel" : "cuBLAS", err, err_cublas,
              with_kernel && !told_apart ? ", kernel and cuBLAS bytes equal" : "");
  // One rounding to FP16 of an FP32 sum: 2^-11 relative per value at most, and no worse than
  // cuBLAS beyond the other summation order.
  bool ok = err < 4e-4 && err <= 1.25 * err_cublas + 1e-6 && err_cublas < 4e-4;
  ok &= guard_intact(got, values) && guard_intact(cublas, values);
  const bool kernel_bytes = with_kernel && got == kernel;
  ok &= served ? kernel_bytes : !(kernel_bytes && told_apart);
  if (!ok) {
    std::fprintf(stderr, "[FAIL] heads %d k %d n %d m %d (%s expected)\n", s.heads, s.k, s.n, m,
                 served ? "kernel" : "cuBLAS");
    return false;
  }
  if (served) {
    ++tally->kernel;
    tally->kernel_told_apart += told_apart;
  } else {
    ++tally->cublas;
    tally->cublas_told_apart += told_apart;
  }
  return true;
}

bool test_rows(OnecatSession sess, OnecatStream stream, Tally* tally) {
  std::mt19937 rng(21);
  for (const Shape s : kShapes) {
    for (int m = 1; m <= 40; ++m) {
      if (m > 18 && m < 40) continue;
      if (!check_product(sess, stream, rng, s, m, m >= kFirstRow && m <= expected.last_row, tally)) {
        return false;
      }
    }
  }
  return true;
}

bool test_edges(OnecatSession sess, OnecatStream stream, Tally* tally) {
  std::mt19937 rng(24);
  for (size_t i = 0; i < expected.num_edges; ++i) {
    const Edge& e = expected.edges[i];
    for (const int m : {kFirstRow, expected.last_row}) {
      if (!check_product(sess, stream, rng, e.shape, m, e.served, tally)) {
        std::fprintf(stderr, "[FAIL] edge: %s\n", e.what);
        return false;
      }
    }
  }
  return true;
}

bool test_alignment(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(22);
  for (const int m : {kFirstRow, expected.last_row}) {
    const Product p(sess, stream, rng, kShapes[0], m);
    std::vector<uint16_t> kernel, cublas, w_off, out_off;
    if (!p.run_kernel(stream, p.out_a, &kernel) ||
        !p.run(sess, stream, p.dx_off.at(kOff), p.dw.ptr, p.out_a, 0, &cublas) ||
        !p.run(sess, stream, p.dx.ptr, p.dw_off.at(kOff), p.out_b, 0, &w_off) ||
        !p.run(sess, stream, p.dx.ptr, p.dw.ptr, p.out_b, kOff, &out_off)) {
      return false;
    }
    if (kernel == cublas) {
      std::fprintf(stderr, "[FAIL] m %d: the product does not tell the kernel from cuBLAS\n", m);
      return false;
    }
    if (w_off == kernel) {
      std::fprintf(stderr, "[FAIL] m %d: w off the alignment ran the kernel\n", m);
      return false;
    }
    // The kernel stores value by value: the output needs no alignment.
    if (out_off != kernel) {
      std::fprintf(stderr, "[FAIL] m %d: out off the alignment is not the kernel's result\n", m);
      return false;
    }
  }
  return true;
}

bool test_no_row(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(23);
  Product p(sess, stream, rng, kShapes[0], 1);
  p.rows = 0;
  std::vector<uint16_t> got;
  if (!p.run(sess, stream, p.dx.ptr, p.dw.ptr, p.out_a, 0, &got)) return false;
  if (!guard_intact(got, 0)) {
    std::fprintf(stderr, "[FAIL] a product without rows wrote to the output\n");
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
  const OnecatStream stream = onecat_session_compute_stream(sess);
  OnecatBackendInfo info{};
  if (onecat_query_backend_info(&info) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_query_backend_info failed: %s\n", onecat_last_error());
    return 1;
  }
  expected = info.min_sm == 75u
                 ? Expected{16, kTuringEdges, sizeof(kTuringEdges) / sizeof(Edge)}
                 : Expected{8, kVoltaEdges, sizeof(kVoltaEdges) / sizeof(Edge)};
  std::printf("kernel: up to %d rows, n %% %d == 0, k %% %d == 0; expected on it: %d to %d rows\n",
              kSkinny.max_rows, kSkinny.n_multiple, kSkinny.k_multiple, kFirstRow, expected.last_row);
  Tally tally;
  bool ok = test_rows(sess, stream, &tally) && test_edges(sess, stream, &tally) &&
            test_alignment(sess, stream) && test_no_row(sess, stream);
  // A product of the kernel can be the cuBLAS bytes; most are not, which is what shows a call
  // that went to the wrong side.
  std::printf("products on the kernel: %d (%d told from cuBLAS by their bytes), on cuBLAS: %d "
              "(%d told from the kernel)\n",
              tally.kernel, tally.kernel_told_apart, tally.cublas, tally.cublas_told_apart);
  if (ok && !(2 * tally.kernel_told_apart > tally.kernel && tally.cublas_told_apart > 0)) {
    std::fprintf(stderr, "[FAIL] the products do not tell the kernel from cuBLAS\n");
    ok = false;
  }
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_gemm_head_batched_skinny\n" : "[FAIL] test_gemm_head_batched_skinny\n");
  return ok ? 0 : 1;
}
