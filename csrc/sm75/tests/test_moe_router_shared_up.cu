// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_moe_router_plan_shared_up: router logits, shared-expert gate/up and the
// route plan against a CPU FP64 reference, over row counts that do and do not
// divide the 8 and 16 row tiles, ties, non-finite rows and untouched memory
// behind the last row; and how far the logits lie off their exact values on
// average, in last places of the FP32 sum. `test_moe_router_shared_up <file>` also writes every
// output to <file>, so that two card kinds can be compared.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_failures = 0;
FILE* g_dump = nullptr;

#define CHECK_OK(expr)                                                   \
  do {                                                                   \
    const OnecatStatus st_ = (expr);                                     \
    if (st_ != ONECAT_OK) {                                              \
      std::printf("[FAIL] %s:%d status=%d %s\n", __FILE__, __LINE__,     \
                  static_cast<int>(st_), onecat_last_error());           \
      ++g_failures;                                                      \
      return;                                                            \
    }                                                                    \
  } while (0)

struct Shape {
  const char* name;
  int experts, hidden, inter, top_k;
  std::vector<int> rows;
};

struct DevBuf {
  OnecatSession sess;
  void* ptr = nullptr;
  size_t bytes;
  DevBuf(OnecatSession s, size_t n) : sess(s), bytes(n) {
    if (onecat_vram_alloc(sess, n, &ptr) != ONECAT_OK) {
      std::printf("[FAIL] vram_alloc(%zu): %s\n", n, onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
};

constexpr uint8_t kPoison = 0xA5;

template <typename T>
std::vector<T> download(const DevBuf& buf, size_t count, OnecatStream s) {
  std::vector<T> out(count);
  if (onecat_memcpy_d2h_async(out.data(), buf.ptr, count * sizeof(T), s) !=
          ONECAT_OK ||
      onecat_stream_sync(s) != ONECAT_OK) {
    std::printf("[FAIL] download: %s\n", onecat_last_error());
    ++g_failures;
  }
  return out;
}

template <typename T>
bool untouched(const std::vector<T>& v, size_t from) {
  const auto* p = reinterpret_cast<const uint8_t*>(v.data());
  for (size_t i = from * sizeof(T); i < v.size() * sizeof(T); ++i) {
    if (p[i] != kPoison) return false;
  }
  return true;
}

template <typename T>
void dump(const std::vector<T>& v, size_t count) {
  if (g_dump != nullptr) std::fwrite(v.data(), sizeof(T), count, g_dump);
}

uint16_t bits(half h) { return __half_as_ushort(h); }

// The order of the top-k kernels: larger logit first, -0 equals +0, ties by the
// smaller expert id.
uint32_t order_key(half h, int id) {
  uint32_t b = bits(h);
  if ((b & 0x7fffu) == 0u) b = 0u;
  const uint32_t ordered = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
  return (ordered << 16) | static_cast<uint32_t>(0xffff - id);
}

struct Reference {
  std::vector<double> value, magnitude;  // sum x*w and sum |x*w| per output
};

// Rows whose selected experts are not the top-k of the FP64 logits. The kernels rank their own FP16
// logits, so near ties can select differently; this is reported, the plan itself is checked against
// the kernel's logits.
int rows_off_reference(const Reference& router, int m, const Shape& sh,
                       const std::vector<int32_t>& perm, const std::vector<int32_t>& gids,
                       const std::vector<int32_t>& goff) {
  const int slots = m * sh.top_k;
  const int groups = std::min(slots, sh.experts);
  std::vector<int> expert_of(slots, -1);
  for (int g = 0; g < groups; ++g) {
    for (int p = std::max(goff[g], 0); p < std::min(goff[g + 1], slots); ++p) {
      if (perm[p] >= 0 && perm[p] < slots) expert_of[perm[p]] = gids[g];
    }
  }
  int off = 0;
  for (int t = 0; t < m; ++t) {
    const double* row = router.value.data() + static_cast<size_t>(t) * sh.experts;
    bool finite = true;
    for (int e = 0; e < sh.experts; ++e) finite = finite && std::isfinite(row[e]);
    if (!finite) continue;
    std::vector<int> want(sh.experts);
    std::iota(want.begin(), want.end(), 0);
    std::partial_sort(want.begin(), want.begin() + sh.top_k, want.end(), [&](int a, int b) {
      return row[a] != row[b] ? row[a] > row[b] : a < b;
    });
    want.resize(sh.top_k);
    std::vector<int> got(expert_of.begin() + t * sh.top_k, expert_of.begin() + (t + 1) * sh.top_k);
    std::sort(want.begin(), want.end());
    std::sort(got.begin(), got.end());
    if (want != got) ++off;
  }
  return off;
}

// Outputs [rows, cols] of x [rows, hidden] times w [cols, hidden].
Reference project(const std::vector<half>& x, const std::vector<half>& w,
                  int rows, int cols, int hidden) {
  Reference r;
  r.value.assign(static_cast<size_t>(rows) * cols, 0.0);
  r.magnitude = r.value;
  std::vector<float> wf(w.size()), xf(x.size());
  for (size_t i = 0; i < w.size(); ++i) wf[i] = __half2float(w[i]);
  for (size_t i = 0; i < x.size(); ++i) xf[i] = __half2float(x[i]);
  for (int t = 0; t < rows; ++t) {
    for (int c = 0; c < cols; ++c) {
      double acc = 0.0, mag = 0.0;
      for (int d = 0; d < hidden; ++d) {
        const double p =
            static_cast<double>(xf[static_cast<size_t>(t) * hidden + d]) *
            wf[static_cast<size_t>(c) * hidden + d];
        acc += p;
        mag += std::fabs(p);
      }
      r.value[static_cast<size_t>(t) * cols + c] = acc;
      r.magnitude[static_cast<size_t>(t) * cols + c] = mag;
    }
  }
  return r;
}

// Error allowed for one FP16-rounded FP32 dot product.
double dot_bound(double value, double magnitude) {
  return std::fabs(value) / 2048.0 + magnitude * 1e-5 + 6e-8;
}

// Compares one output against the reference; an infinite reference asks for the
// same infinity, a NaN for a NaN.
bool close_enough(double got, double want, double bound) {
  if (std::isnan(want)) return std::isnan(got);
  if (std::isinf(want)) return got == want;
  return std::fabs(got - want) <= bound;
}

void check_plan(const char* tag, const std::vector<half>& logits, int m,
                const Shape& sh, const std::vector<float>& weights,
                const std::vector<int32_t>& perm,
                const std::vector<int32_t>& gids,
                const std::vector<int32_t>& goff) {
  const int slots = m * sh.top_k;
  const int groups = std::min(slots, sh.experts);
  std::vector<int> expert_of(slots, -1);
  bool ok = goff[0] == 0 && goff[groups] == slots;
  int previous = -1;
  for (int g = 0; ok && g < groups; ++g) {
    ok = goff[g] <= goff[g + 1];
    if (!ok || goff[g] == goff[g + 1]) continue;
    ok = gids[g] > previous && gids[g] < sh.experts;
    previous = gids[g];
    for (int p = goff[g]; ok && p < goff[g + 1]; ++p) {
      const int slot = perm[p];
      ok = slot >= 0 && slot < slots && expert_of[slot] < 0;
      if (ok) expert_of[slot] = gids[g];
    }
  }
  if (!ok) {
    std::printf("[FAIL] %s: route plan is not a CSR over the %d slots\n", tag,
                slots);
    ++g_failures;
    return;
  }
  int bad_ids = 0, bad_weights = 0, first_bad_row = -1;
  for (int t = 0; t < m; ++t) {
    const half* row = logits.data() + static_cast<size_t>(t) * sh.experts;
    bool invalid = false, finite_max = false;
    for (int e = 0; e < sh.experts; ++e) {
      const uint16_t b = bits(row[e]);
      invalid |= (b & 0x7fffu) > 0x7c00u || b == 0x7c00u;
      finite_max |= b != 0xfc00u;
    }
    std::vector<int> order(sh.experts);
    std::iota(order.begin(), order.end(), 0);
    const bool row_invalid = invalid || !finite_max;
    if (!row_invalid) {
      std::partial_sort(order.begin(), order.begin() + sh.top_k, order.end(),
                        [&](int a, int b) {
                          return order_key(row[a], a) > order_key(row[b], b);
                        });
    }
    double den = 0.0;
    for (int k = 0; k < sh.top_k; ++k) {
      if (!row_invalid) {
        den += std::exp(__half2float(row[order[k]]) -
                        __half2float(row[order[0]]));
      }
    }
    for (int k = 0; k < sh.top_k; ++k) {
      const size_t slot = static_cast<size_t>(t) * sh.top_k + k;
      if (expert_of[slot] != order[k]) {
        ++bad_ids;
        if (first_bad_row < 0) first_bad_row = t;
      }
      const double want =
          row_invalid ? 0.0
                      : std::exp(__half2float(row[order[k]]) -
                                 __half2float(row[order[0]])) /
                            den;
      if (!(std::fabs(weights[slot] - want) <= 1e-4)) ++bad_weights;
    }
  }
  if (bad_ids != 0 || bad_weights != 0) {
    std::printf(
        "[FAIL] %s: %d experts and %d weights differ from the top-k (first row "
        "%d)\n",
        tag, bad_ids, bad_weights, first_bad_row);
    ++g_failures;
  }
}

// Uploads router and shared gate/up weights in the order the kernels read.
bool upload_weights(OnecatSession sess, OnecatStream stream, const Shape& sh, const std::vector<half>& rw,
                    const std::vector<half>& sw, const DevBuf& d_rw, const DevBuf& d_sw) {
  const DevBuf rw_raw(sess, d_rw.bytes), sw_raw(sess, d_sw.bytes);
  bool ok = onecat_memcpy_h2d_async(rw_raw.ptr, rw.data(), rw_raw.bytes, stream) == ONECAT_OK &&
            onecat_memcpy_h2d_async(sw_raw.ptr, sw.data(), sw_raw.bytes, stream) == ONECAT_OK;
  // The pack call takes 256 rows of shared gate/up weights at a time.
  constexpr size_t kChunkBytes = size_t{256} * 2048 * 2;
  for (size_t off = 0; ok && off < d_sw.bytes; off += kChunkBytes) {
    ok = onecat_router_pack_fp16_weights(rw_raw.ptr, d_rw.ptr, static_cast<char*>(sw_raw.ptr) + off,
                                         static_cast<char*>(d_sw.ptr) + off, stream) == ONECAT_OK;
  }
  ok = ok && onecat_stream_sync(stream) == ONECAT_OK;
  if (!ok) {
    std::printf("[FAIL] %s: weight upload: %s\n", sh.name, onecat_last_error());
    ++g_failures;
  }
  return ok;
}

void run_shape(OnecatSession sess, OnecatStream stream, const Shape& sh,
               uint32_t seed) {
  const int max_m = *std::max_element(sh.rows.begin(), sh.rows.end());
  const int H = sh.hidden, E = sh.experts, I = sh.inter, K = sh.top_k;
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.05f);
  auto fill = [&](std::vector<half>& v) {
    for (auto& h : v) h = __float2half_rn(dist(rng));
  };
  std::vector<half> x(static_cast<size_t>(max_m) * H);
  std::vector<half> rw(static_cast<size_t>(E) * H);
  std::vector<half> sw(static_cast<size_t>(2 * I) * H);
  fill(x);
  fill(rw);
  fill(sw);
  // Ties: three experts share one row of weights. Row 0 is all zero, so every
  // expert ties there; rows 3, 5 and 6 (and 17) are not finite: the infinity of row 3
  // enters the sums early, that of row 6 last.
  for (int e : {E / 3, E - 1}) {
    std::copy_n(rw.begin() + H * 1, H, rw.begin() + static_cast<size_t>(H) * e);
  }
  for (int d = 0; d < H; ++d) {
    x[d] = __float2half_rn(0.0f);
    if (max_m > 2) x[static_cast<size_t>(2) * H + d] = rw[H + d];
  }
  if (max_m > 6) {
    x[static_cast<size_t>(3) * H] =
        __float2half_rn(std::numeric_limits<float>::infinity());
    x[static_cast<size_t>(5) * H + H / 2] =
        __float2half_rn(std::numeric_limits<float>::quiet_NaN());
    x[static_cast<size_t>(6) * H + H - 1] =
        __float2half_rn(std::numeric_limits<float>::infinity());
  }
  if (max_m > 17) {
    x[static_cast<size_t>(17) * H] =
        __float2half_rn(-std::numeric_limits<float>::infinity());
  }
  const Reference router = project(x, rw, max_m, E, H);
  const Reference shared = project(x, sw, max_m, 2 * I, H);

  DevBuf d_x(sess, x.size() * 2), d_rw(sess, rw.size() * 2),
      d_sw(sess, sw.size() * 2);
  CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, x.data(), d_x.bytes, stream));
  if (!upload_weights(sess, stream, sh, rw, sw, d_rw, d_sw)) return;
  // The launches of up to 16 rows meet in this caller-owned memory; zero once, the kernels leave it
  // zero.
  const size_t scratch_bytes =
      onecat_moe_router_scratch_bytes(E, H, I, K);
  DevBuf d_scratch(sess, scratch_bytes == 0 ? 16 : scratch_bytes);
  CHECK_OK(onecat_memset_async(d_scratch.ptr, 0, d_scratch.bytes, stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int m : sh.rows) {
    const bool may_omit = m <= 8;
    for (int omit = 0; omit <= (may_omit ? 1 : 0); ++omit) {
      char tag[96];
      std::snprintf(tag, sizeof(tag), "%s M=%d%s", sh.name, m,
                    omit ? " (no router_out)" : "");
      const int failures_before = g_failures;
      const size_t slots = static_cast<size_t>(m) * K;
      const size_t groups = std::min<size_t>(slots, E);
      // One row or entry more than needed, to see writes behind the end.
      DevBuf d_rout(sess, static_cast<size_t>(m + 1) * E * 2),
          d_sout(sess, static_cast<size_t>(m + 1) * I * 2),
          d_w(sess, (slots + K) * 4), d_perm(sess, (slots + K) * 4),
          d_gids(sess, (groups + 1) * 4), d_goff(sess, (groups + 2) * 4);
      for (DevBuf* b : {&d_rout, &d_sout, &d_w, &d_perm, &d_gids, &d_goff}) {
        CHECK_OK(onecat_memset_async(b->ptr, kPoison, b->bytes, stream));
      }
      OnecatMoeRouterPlanDesc desc{};
      desc.x = d_x.ptr;
      desc.rw_packed = d_rw.ptr;
      desc.sw_packed = d_sw.ptr;
      desc.router_out = omit ? nullptr : d_rout.ptr;
      desc.shared_out = d_sout.ptr;
      desc.weights = static_cast<float*>(d_w.ptr);
      desc.perm = static_cast<int32_t*>(d_perm.ptr);
      desc.gids = static_cast<int32_t*>(d_gids.ptr);
      desc.goff = static_cast<int32_t*>(d_goff.ptr);
      desc.num_tokens = m;
      desc.num_experts = E;
      desc.hidden_size = H;
      desc.shared_inter = I;
      desc.top_k = K;
      desc.scratch = scratch_bytes == 0 ? nullptr : d_scratch.ptr;
      desc.scratch_bytes = scratch_bytes;
      CHECK_OK(onecat_moe_router_plan_shared_up(&desc, stream));

      const auto rout = download<half>(d_rout, d_rout.bytes / 2, stream);
      const auto sout = download<half>(d_sout, d_sout.bytes / 2, stream);
      const auto weights = download<float>(d_w, slots + K, stream);
      const auto perm = download<int32_t>(d_perm, slots + K, stream);
      const auto gids = download<int32_t>(d_gids, groups + 1, stream);
      const auto goff = download<int32_t>(d_goff, groups + 2, stream);

      if (!untouched(sout, static_cast<size_t>(m) * I) ||
          !untouched(weights, slots) || !untouched(perm, slots) ||
          !untouched(gids, groups) || !untouched(goff, groups + 1) ||
          !untouched(rout, omit ? 0 : static_cast<size_t>(m) * E)) {
        std::printf("[FAIL] %s: wrote behind the end\n", tag);
        ++g_failures;
      }
      int bad_shared = 0;
      for (int t = 0; t < m; ++t) {
        for (int c = 0; c < I; ++c) {
          const size_t gi = static_cast<size_t>(t) * 2 * I + c;
          const double g = shared.value[gi], u = shared.value[gi + I];
          const double silu = g / (1.0 + std::exp(-g));
          const double eg = dot_bound(g, shared.magnitude[gi]);
          const double eu = dot_bound(u, shared.magnitude[gi + I]);
          const double want = silu * u;
          const double bound = 1.2 * eg * std::fabs(u) +
                               std::fabs(silu) * eu + std::fabs(want) / 1024.0 +
                               1e-6;
          if (!close_enough(__half2float(sout[static_cast<size_t>(t) * I + c]),
                            want, bound)) {
            ++bad_shared;
          }
        }
      }
      int bad_router = 0;
      // Without router_out the plan is checked against the logits of the run
      // with it, which the loop made just before.
      static std::vector<half> kept_logits;
      if (!omit) {
        kept_logits.assign(rout.begin(),
                           rout.begin() + static_cast<size_t>(m) * E);
        for (size_t i = 0; i < kept_logits.size(); ++i) {
          if (!close_enough(__half2float(kept_logits[i]), router.value[i],
                            dot_bound(router.value[i], router.magnitude[i]))) {
            ++bad_router;
          }
        }
      }
      if (bad_shared != 0 || bad_router != 0) {
        std::printf("[FAIL] %s: %d shared_out and %d router_out values off\n",
                    tag, bad_shared, bad_router);
        ++g_failures;
      }
      check_plan(tag, kept_logits, m, sh, weights, perm, gids, goff);
      const int off_reference = rows_off_reference(router, m, sh, perm, gids, goff);
      if (off_reference != 0) {
        std::printf("[INFO] %s: %d rows select other experts than the FP64 logits\n", tag,
                    off_reference);
      }
      if (g_failures == failures_before) std::printf("[PASS] %s\n", tag);

      if (g_dump != nullptr) {
        char head[128] = {};
        std::snprintf(head, sizeof(head), "%s|%d|%d|%d|%d|%d|%d|", sh.name, m,
                      omit, E, I, K, static_cast<int>(groups));
        std::fwrite(head, 1, sizeof(head), g_dump);
        dump(kept_logits, static_cast<size_t>(m) * E);
        dump(sout, static_cast<size_t>(m) * I);
        dump(weights, slots);
        // The route planner fills a group with atomics, so the order inside a
        // group is not defined: dump it sorted.
        std::vector<int32_t> sorted(perm.begin(), perm.begin() + slots);
        for (size_t g = 0; g < groups; ++g) {
          if (goff[g] >= 0 && goff[g] <= goff[g + 1] &&
              goff[g + 1] <= static_cast<int32_t>(slots)) {
            std::sort(sorted.begin() + goff[g], sorted.begin() + goff[g + 1]);
          }
        }
        dump(sorted, slots);
        dump(gids, groups);
        dump(goff, groups + 1);
      }
    }
  }
}

// How far the logits lie off their exact values on average, in last places of the FP32 sum. The
// products have both signs and the sum ends three standard deviations above zero, as the logits of selected
// experts do. It is 512.25, the boundary between the FP16
// values 512 and 512.5. A group of kSteps experts has the same weights but for three, which put expert j
// of the group j - kSteps / 2 last places off that boundary: the first expert that rounds up tells by how
// many places the kernel's sum is low (negative: high). The mean over the groups has to stay within
// max_mean.
void run_bias(OnecatSession sess, OnecatStream stream, const Shape& sh) {
  constexpr int kSteps = 32;
  constexpr double kPlace = 1.0 / 16384;  // last place of an FP32 value in [512, 1024)
  constexpr double max_mean = 0.75;
  const int E = sh.experts, H = sh.hidden, I = sh.inter, K = sh.top_k;
  const int max_m = *std::max_element(sh.rows.begin(), sh.rows.end());
  std::vector<half> x(static_cast<size_t>(max_m) * H), rw(static_cast<size_t>(E) * H);
  const std::vector<half> sw(static_cast<size_t>(2 * I) * H, __float2half_rn(0.0f));
  std::mt19937 rng(static_cast<uint32_t>(E + H));
  std::normal_distribution<double> dist;
  // Multiples of 2^-14, so that every product is a multiple of 2^-28.
  const auto on_grid = [](double v) { return __float2half_rn(static_cast<float>(std::nearbyint(v * 16384) / 16384)); };
  const double deviation = 512.25 / 3 / std::sqrt(H);
  // The three weights that take up the rest reach below 2^-28 with these values of x.
  constexpr int kRest = 3;
  constexpr float kRestScale[kRest] = {1.0f, 1.0f / 256, 1.0f / 16384};
  for (int k = 0; k < H; ++k) x[k] = k < kRest ? __float2half_rn(kRestScale[k]) : on_grid(dist(rng));
  for (int t = 1; t < max_m; ++t) std::copy_n(x.begin(), H, x.begin() + static_cast<size_t>(t) * H);
  double x_squared = 0.0;
  for (int k = kRest; k < H; ++k) x_squared += std::pow(__half2float(x[k]), 2);
  std::vector<half> group(H);
  for (int e = 0; e < E; ++e) {
    if (e % kSteps == 0) {
      std::vector<double> noise(H);
      for (auto& v : noise) v = deviation * dist(rng);
      double sum = 0.0;
      for (int k = kRest; k < H; ++k) sum += __half2float(x[k]) * noise[k];
      for (int k = kRest; k < H; ++k) group[k] = on_grid(noise[k] + (512.25 - sum) / x_squared * __half2float(x[k]));
    }
    // Each of them takes what the ones before it leave.
    double rest = 512.25 + (e % kSteps - kSteps / 2) * kPlace;
    for (int k = kRest; k < H; ++k) {
      rest -= static_cast<double>(__half2float(x[k])) * __half2float(group[k]);
    }
    for (int k = 0; k < kRest; ++k) {
      group[k] = __float2half_rn(static_cast<float>(rest / kRestScale[k]));
      rest -= static_cast<double>(kRestScale[k]) * __half2float(group[k]);
    }
    if (rest != 0.0) {
      std::printf("[FAIL] bias %s: expert %d misses its sum by %g\n", sh.name, e, rest);
      ++g_failures;
      return;
    }
    std::copy(group.begin(), group.end(), rw.begin() + static_cast<size_t>(e) * H);
  }
  const size_t slots = static_cast<size_t>(max_m) * K;
  const size_t scratch_bytes = onecat_moe_router_scratch_bytes(E, H, I, K);
  DevBuf d_x(sess, x.size() * 2), d_rw(sess, rw.size() * 2), d_sw(sess, sw.size() * 2),
      d_rout(sess, static_cast<size_t>(max_m) * E * 2), d_sout(sess, static_cast<size_t>(max_m) * I * 2),
      d_w(sess, slots * 4), d_perm(sess, slots * 4), d_gids(sess, (E + 1) * 4), d_goff(sess, (E + 2) * 4),
      d_scratch(sess, std::max<size_t>(scratch_bytes, 16));
  CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, x.data(), d_x.bytes, stream));
  if (!upload_weights(sess, stream, sh, rw, sw, d_rw, d_sw)) return;
  CHECK_OK(onecat_memset_async(d_scratch.ptr, 0, d_scratch.bytes, stream));
  for (int m : sh.rows) {
    OnecatMoeRouterPlanDesc desc{};
    desc.x = d_x.ptr;
    desc.rw_packed = d_rw.ptr;
    desc.sw_packed = d_sw.ptr;
    desc.router_out = d_rout.ptr;
    desc.shared_out = d_sout.ptr;
    desc.weights = static_cast<float*>(d_w.ptr);
    desc.perm = static_cast<int32_t*>(d_perm.ptr);
    desc.gids = static_cast<int32_t*>(d_gids.ptr);
    desc.goff = static_cast<int32_t*>(d_goff.ptr);
    desc.num_tokens = m;
    desc.num_experts = E;
    desc.hidden_size = H;
    desc.shared_inter = I;
    desc.top_k = K;
    desc.scratch = scratch_bytes == 0 ? nullptr : d_scratch.ptr;
    desc.scratch_bytes = scratch_bytes;
    CHECK_OK(onecat_moe_router_plan_shared_up(&desc, stream));
    const auto logits = download<half>(d_rout, static_cast<size_t>(m) * E, stream);
    double sum = 0.0;
    int least = kSteps, most = -kSteps, groups = 0;
    for (size_t base = 0; base < logits.size(); base += kSteps, ++groups) {
      int low = 0;
      while (low < kSteps && __half2float(logits[base + low]) <= 512.0f) ++low;
      // The boundary itself is a tie and rounds to the even neighbour 512: an exact sum gives 0 here.
      const int loss = low - 1 - kSteps / 2;
      sum += loss;
      least = std::min(least, loss);
      most = std::max(most, loss);
    }
    const double average = sum / groups;
    const bool ok = std::fabs(average) <= max_mean;
    std::printf("[%s] bias %s M=%d: %+.2f last places low on average (%+d to %+d, %d groups)\n",
                ok ? "PASS" : "FAIL", sh.name, m, average, least, most, groups);
    if (!ok) ++g_failures;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {
    g_dump = std::fopen(argv[1], "wb");
    if (g_dump == nullptr) {
      std::printf("[FAIL] cannot write %s\n", argv[1]);
      return 1;
    }
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::printf("[FAIL] session: %s\n", onecat_last_error());
    return 1;
  }
  const OnecatStream stream = onecat_session_compute_stream(sess);

  const std::vector<int> packed_rows = {
      1,  2,  3,  4,  5,  6,  7,  8,   9,   10,  11,  12,  13,  14,  15,  16, 17,
      24, 31, 32, 33, 47, 48, 49, 63,  64,  65,  127, 128, 255, 256, 511, 512};
  run_shape(sess, stream,
            {"packed128", 256, 2048, 128, 8, packed_rows}, 11);
  run_shape(sess, stream,
            {"packed256", 256, 2048, 256, 8, packed_rows}, 12);
  run_shape(sess, stream,
            {"packed512", 256, 2048, 512, 8, packed_rows}, 13);
  // Above 512 rows the entry point builds the plan from the ids of these kernels.
  run_shape(sess, stream, {"packed128long", 256, 2048, 128, 8, {513, 640, 1000, 2048}}, 17);
  run_shape(sess, stream, {"packed512long", 256, 2048, 512, 8, {520, 1024}}, 18);

  run_bias(sess, stream, {"packed128", 256, 2048, 128, 8, {8, 16, 64}});

  onecat_session_destroy(sess);
  if (g_dump != nullptr) std::fclose(g_dump);
  if (g_failures > 0) {
    std::printf("=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL ROUTER / SHARED-UP TESTS PASSED ===\n");
  return 0;
}
