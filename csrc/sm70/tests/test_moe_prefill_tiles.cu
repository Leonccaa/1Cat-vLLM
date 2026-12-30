// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Prefill MoE tile planner, numerical parity, 0-ULP L2-cached vs streaming
// bit-exact verification, and M=4096 microbenchmark suite for SM70 NVFP4 &
// MXFP4 QPN (single-launch pure BM=64 BK=128).
//
// The prompt path of onecat_moe_nvfp4_grouped_forward cuts the rows of every
// expert into tiles of up to 96 rows. The blocks of the W13 kernel go to the
// SMs in the order of the tiles, and a block reads the weights of its expert.
// A long tile at the end keeps the other SMs waiting. Where the W13 weights of
// an expert are larger than half of L2, its tiles must also be neighbors to
// find them there. This test reads the tile list that a call leaves in its
// workspace and checks on both sides of that border that
//   - every row of every expert is in exactly one tile,
//   - with large weights, the tiles of an expert with more than one stand one
//     behind the other, in the order of its rows, before all experts with one
//     tile, and
//   - of all other tiles, those of three bands of 32 rows come before those of
//     two, and these before those of one.
// The experts get 0 to 193 rows, on both sides of every border, and there are
// fewer, as many and more of them than the plan kernel has threads.

#include "tests/moe_nvfp4_fixture.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace moe_fixture;

namespace {

constexpr int kTileRows = 96, kBandRows = 32;

size_t align256(size_t n) { return (n + 255) & ~size_t{255}; }

template <typename T>
std::vector<T> read_back(const uint8_t* p, size_t n) {
  std::vector<T> v(n);
  CHECK_CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

__global__ void fill_mxfp4_scales_kernel(uint8_t* p, size_t n, uint32_t seed) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    p[i] = static_cast<uint8_t>(
        119u + (mix64(i ^ (static_cast<uint64_t>(seed) << 32)) & 3u));
  }
}

void fill_mxfp4_scales(void* p, size_t n) {
  fill_mxfp4_scales_kernel<<<4096, 256>>>(static_cast<uint8_t*>(p), n, g_seed++);
  CHECK_CU(cudaGetLastError());
}

int check_tiles(OnecatSession sess, OnecatStream stream, int E, int H, int I,
                bool keep_together) {
  const int rows_of[] = {0, 1, 32, 33, 64, 65, 96, 97, 192, 193};
  std::vector<int> count(E);
  std::vector<int32_t> ids;
  for (int e = 0; e < E; ++e) {
    count[e] = rows_of[(e * 7) % 10];
    ids.insert(ids.end(), count[e], e);
  }
  std::shuffle(ids.begin(), ids.end(), std::mt19937(E));
  const int M = static_cast<int>(ids.size());

  const size_t w13 = size_t(E) * 2 * I * H / 2, w2 = w13 / 2;
  DevBuf c13(sess, w13), s13(sess, w13 / 8), c2(sess, w2), s2(sess, w2 / 8);
  DevBuf x(sess, size_t(M) * H * 2), out(sess, size_t(M) * H * 2);
  DevBuf weights(sess, size_t(M) * 4), d_ids(sess, size_t(M) * 4);
  fill_bytes(c13.ptr, w13);
  fill_scale_bytes(s13.ptr, w13 / 8);
  fill_bytes(c2.ptr, w2);
  fill_scale_bytes(s2.ptr, w2 / 8);
  fill_uniform<half>(x.ptr, size_t(M) * H, -1.0f, 1.0f);
  fill_uniform<float>(weights.ptr, M, 0.1f, 1.0f);
  CHECK_CU(cudaMemcpy(d_ids.ptr, ids.data(), ids.size() * 4,
                      cudaMemcpyHostToDevice));

  // As launch_moe_nvfp4_prefill lays out its workspace.
  const size_t max_tiles = (M + kTileRows - 1) / kTileRows + E;
  const size_t tiles_at = 2 * align256(size_t(E) * 4) +
                          align256(size_t(E + 1) * 4) +
                          2 * align256(size_t(M) * 4);
  const size_t tiles_b = align256(max_tiles * 4);
  DevBuf ws(sess, tiles_at + 3 * tiles_b + 256 +
                      align256(size_t(M) * I * 2) + size_t(M) * H * 2);
  fill_device(ws.ptr, 0xFF, ws.bytes);

  OnecatMoeNvfp4GroupedDesc d{};
  d.hidden_states = x.ptr;
  d.w13_codes = c13.ptr;
  d.w13_scales = s13.ptr;
  d.w13_global_scale_host = 0.01f;
  d.w2_codes = c2.ptr;
  d.w2_scales = s2.ptr;
  d.w2_global_scale_host = 0.01f;
  d.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
  d.expert_weights = static_cast<const float*>(weights.ptr);
  d.output = out.ptr;
  d.workspace = ws.ptr;
  d.workspace_bytes = ws.bytes;
  d.num_tokens = M;
  d.num_experts = E;
  d.top_k = 1;
  d.hidden_size = H;
  d.intermediate_size = I;
  d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  d.vec4_interleaved = true;
  CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &d, stream));
  CHECK_OK(onecat_stream_sync(stream));

  const uint8_t* at = static_cast<const uint8_t*>(ws.ptr) + tiles_at;
  const auto expert = read_back<int32_t>(at, max_tiles);
  const auto start = read_back<int32_t>(at + tiles_b, max_tiles);
  const auto rows = read_back<int32_t>(at + 2 * tiles_b, max_tiles);
  const int tiles = read_back<int32_t>(at + 3 * tiles_b, 1)[0];

  std::vector<int> offset(E + 1);
  int expected = 0;
  for (int e = 0; e < E; ++e) {
    offset[e + 1] = offset[e] + count[e];
    expected += (count[e] + kTileRows - 1) / kTileRows;
  }
  int wrong = 0, apart = 0, late = 0;
  std::vector<int> seen(M);
  for (int t = 0; t < std::min<int>(tiles, max_tiles); ++t) {
    const int e = expert[t], first = start[t];
    if (e < 0 || e >= E || first < offset[e] || first >= offset[e + 1] ||
        (first - offset[e]) % kTileRows != 0 ||
        rows[t] != std::min(kTileRows, offset[e + 1] - first)) {
      ++wrong;
      continue;
    }
    for (int r = 0; r < rows[t]; ++r) ++seen[first + r];
    const bool split = keep_together && count[e] > kTileRows;
    apart +=
        split && first != offset[e] &&
        (t == 0 || expert[t - 1] != e || start[t - 1] != first - kTileRows);
    if (t == 0) continue;
    const int prev = expert[t - 1];
    if (prev < 0 || prev >= E) continue;  // counted as wrong
    const bool prev_split = keep_together && count[prev] > kTileRows;
    late += (split && !prev_split) ||
            (!split && !prev_split &&
             (rows[t] - 1) / kBandRows > (rows[t - 1] - 1) / kBandRows);
  }
  const int not_once =
      M - static_cast<int>(std::count(seen.begin(), seen.end(), 1));
  const bool ok = tiles == expected && !wrong && !not_once && !apart && !late;
  std::printf(
      "[%s] H=%d I=%d, %d experts, %d rows: %d of %d tiles, %d wrong, "
      "%d rows not in one tile, %d tiles apart from their expert, "
      "%d out of order\n",
      ok ? "PASS" : "FAIL", H, I, E, M, tiles, expected, wrong, not_once, apart,
      late);
  return ok ? 0 : 1;
}

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed)
      : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
  }
};

float e2m1_lut(uint8_t nib) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                    2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

float e8m0_to_f32(uint8_t b) {
  return (b == 0u) ? std::ldexp(1.0f, -128)
                   : std::ldexp(1.0f, static_cast<int>(b) - 127);
}

// CPU reference matching the exact QPN MXFP4 contract:
// FP16-rounded Gate/Up -> clipped SwiGLU * prob -> FP16 act -> FP16 W2 -> FP32 sum.
void qpn_cpu_ref_token(int tok, int H, int I, int top_k, float swiglu_limit,
                       const std::vector<half>& h_x,
                       const std::vector<uint8_t>& w13_c,
                       const std::vector<uint8_t>& w13_s,
                       const std::vector<uint8_t>& w2_c,
                       const std::vector<uint8_t>& w2_s,
                       const std::vector<int32_t>& h_ids,
                       const std::vector<float>& h_wts,
                       const std::vector<half>* h_shared,
                       std::vector<float>& out_row) {
  out_row.assign(static_cast<size_t>(H), 0.0f);
  std::vector<float> x_f(static_cast<size_t>(H));
  for (int h = 0; h < H; ++h) {
    x_f[h] = __half2float(h_x[static_cast<size_t>(tok) * H + h]);
  }
  std::vector<float> act_f(static_cast<size_t>(I));

  for (int k = 0; k < top_k; ++k) {
    const int e = h_ids[static_cast<size_t>(tok) * top_k + k];
    const float p = h_wts[static_cast<size_t>(tok) * top_k + k];
    const size_t w13_e_c = static_cast<size_t>(e) * (2 * I) * (H / 2);
    const size_t w13_e_s = static_cast<size_t>(e) * (2 * I) * (H / 32);
    const size_t w2_e_c = static_cast<size_t>(e) * H * (I / 2);
    const size_t w2_e_s = static_cast<size_t>(e) * H * (I / 32);

    for (int i = 0; i < I; ++i) {
      double g_acc = 0.0;
      double u_acc = 0.0;
      const uint8_t* gc =
          w13_c.data() + w13_e_c + static_cast<size_t>(i) * (H / 2);
      const uint8_t* gs =
          w13_s.data() + w13_e_s + static_cast<size_t>(i) * (H / 32);
      const uint8_t* uc =
          w13_c.data() + w13_e_c + static_cast<size_t>(I + i) * (H / 2);
      const uint8_t* us =
          w13_s.data() + w13_e_s + static_cast<size_t>(I + i) * (H / 32);
      for (int blk = 0; blk < H / 32; ++blk) {
        const float gsc = e8m0_to_f32(gs[blk]);
        const float usc = e8m0_to_f32(us[blk]);
        double gb = 0.0;
        double ub = 0.0;
        const int h0 = blk * 32;
        const int b0 = blk * 16;
        for (int j = 0; j < 16; ++j) {
          const uint8_t gb_byte = gc[b0 + j];
          const uint8_t ub_byte = uc[b0 + j];
          const float x0 = x_f[h0 + 2 * j];
          const float x1 = x_f[h0 + 2 * j + 1];
          gb += static_cast<double>(e2m1_lut(gb_byte & 0xFu)) * x0 +
                static_cast<double>(e2m1_lut(gb_byte >> 4)) * x1;
          ub += static_cast<double>(e2m1_lut(ub_byte & 0xFu)) * x0 +
                static_cast<double>(e2m1_lut(ub_byte >> 4)) * x1;
        }
        g_acc += gb * static_cast<double>(gsc);
        u_acc += ub * static_cast<double>(usc);
      }
      float g = __half2float(__float2half_rn(static_cast<float>(g_acc)));
      float u = __half2float(__float2half_rn(static_cast<float>(u_acc)));
      if (swiglu_limit > 0.0f) {
        g = std::min(g, swiglu_limit);
        u = std::min(std::max(u, -swiglu_limit), swiglu_limit);
      }
      const float val = (g / (1.0f + std::exp(-g))) * u * p;
      act_f[i] = __half2float(__float2half_rn(val));
    }

    for (int h = 0; h < H; ++h) {
      double acc = 0.0;
      const uint8_t* wc =
          w2_c.data() + w2_e_c + static_cast<size_t>(h) * (I / 2);
      const uint8_t* ws =
          w2_s.data() + w2_e_s + static_cast<size_t>(h) * (I / 32);
      for (int blk = 0; blk < I / 32; ++blk) {
        const float sc = e8m0_to_f32(ws[blk]);
        double bsum = 0.0;
        const int i0 = blk * 32;
        const int b0 = blk * 16;
        for (int j = 0; j < 16; ++j) {
          const uint8_t byte = wc[b0 + j];
          bsum +=
              static_cast<double>(e2m1_lut(byte & 0xFu)) * act_f[i0 + 2 * j] +
              static_cast<double>(e2m1_lut(byte >> 4)) *
                  act_f[i0 + 2 * j + 1];
        }
        acc += bsum * static_cast<double>(sc);
      }
      out_row[h] += __half2float(__float2half_rn(static_cast<float>(acc)));
    }
  }

  if (h_shared != nullptr) {
    for (int h = 0; h < H; ++h) {
      out_row[h] += __half2float((*h_shared)[static_cast<size_t>(tok) * H + h]);
    }
  }
}

enum class QpnRoutingMode { kMixed, kAllHeavy, kAllLight, kUniform, kZipf };

void generate_zipf_routing(std::vector<int32_t>& h_ids, int M, int E, int top_k,
                           double alpha, uint64_t seed) {
  std::vector<double> cdf(static_cast<size_t>(E));
  double sum = 0.0;
  for (int e = 0; e < E; ++e) {
    sum += 1.0 / std::pow(static_cast<double>(e + 1), alpha);
    cdf[static_cast<size_t>(e)] = sum;
  }
  for (double& v : cdf) v /= sum;

  XorShift64 xr(seed);
  h_ids.resize(static_cast<size_t>(M) * top_k);
  for (int t = 0; t < M; ++t) {
    for (int k = 0; k < top_k; ++k) {
      int chosen = 0;
      for (int attempt = 0; attempt < 64; ++attempt) {
        const double u =
            static_cast<double>(xr.next() >> 11) * (1.0 / 9007199254740992.0);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        chosen = static_cast<int>(
            std::min<ptrdiff_t>(it - cdf.begin(), E - 1));
        bool dup = false;
        for (int j = 0; j < k; ++j) {
          if (h_ids[static_cast<size_t>(t) * top_k + j] == chosen) {
            dup = true;
            break;
          }
        }
        if (!dup) break;
        chosen = (chosen + 1) % E;
      }
      // Guarantee distinct experts per token.
      while (true) {
        bool dup = false;
        for (int j = 0; j < k; ++j) {
          if (h_ids[static_cast<size_t>(t) * top_k + j] == chosen) {
            dup = true;
            break;
          }
        }
        if (!dup) break;
        chosen = (chosen + 1) % E;
      }
      h_ids[static_cast<size_t>(t) * top_k + k] = chosen;
    }
  }
}

void generate_uniform_routing(std::vector<int32_t>& h_ids, int M, int E,
                              int top_k, uint64_t seed) {
  XorShift64 xr(seed);
  h_ids.resize(static_cast<size_t>(M) * top_k);
  for (int t = 0; t < M; ++t) {
    for (int k = 0; k < top_k; ++k) {
      int chosen = static_cast<int>(xr.next() % static_cast<uint64_t>(E));
      while (true) {
        bool dup = false;
        for (int j = 0; j < k; ++j) {
          if (h_ids[static_cast<size_t>(t) * top_k + j] == chosen) {
            dup = true;
            break;
          }
        }
        if (!dup) break;
        chosen = (chosen + 1) % E;
      }
      h_ids[static_cast<size_t>(t) * top_k + k] = chosen;
    }
  }
}

int verify_qpn_sorted64_ws(const uint8_t* ws_dev, int S, int E, int I,
                           const std::vector<int32_t>& h_ids,
                           int* out_tile_cnt, int* out_multi_tiles,
                           int* out_single_tiles) {
  const int ngroups_max = std::min(S, E);
  const int max_tiles = std::max(1, ngroups_max + (S - ngroups_max) / 64);
  const size_t act_bytes = align256(static_cast<size_t>(S) * I * sizeof(half));
  const size_t counts_bytes =
      align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t gids_bytes =
      align256(static_cast<size_t>(ngroups_max) * sizeof(int32_t));
  const size_t goff_bytes =
      align256(static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t));
  const size_t perm_bytes =
      align256(static_cast<size_t>(S) * sizeof(int32_t));
  const size_t tg_bytes =
      align256(static_cast<size_t>(max_tiles) * sizeof(int32_t));

  size_t off = act_bytes + 2u * counts_bytes;
  const auto gids = read_back<int32_t>(ws_dev + off, ngroups_max);
  off += gids_bytes;
  const auto goff = read_back<int32_t>(ws_dev + off, ngroups_max + 1);
  off += goff_bytes + 2u * perm_bytes;
  const auto tile_grp = read_back<int32_t>(ws_dev + off, max_tiles);
  off += tg_bytes;
  const auto tile_base = read_back<int32_t>(ws_dev + off, max_tiles);
  off += tg_bytes;
  const auto tile_cnt_v = read_back<int32_t>(ws_dev + off, 1);

  const int tile_cnt = tile_cnt_v[0];
  *out_tile_cnt = tile_cnt;

  std::vector<int> exp_counts(E, 0);
  for (int32_t e : h_ids) ++exp_counts[e];
  int exp_tiles = 0;
  int exp_multi = 0;
  int exp_single = 0;
  for (int e = 0; e < E; ++e) {
    const int c = exp_counts[e];
    if (c <= 0) continue;
    const int nt = (c + 63) / 64;
    exp_tiles += nt;
    if (c > 64) {
      exp_multi += nt;
    } else {
      exp_single += nt;
    }
  }
  *out_multi_tiles = exp_multi;
  *out_single_tiles = exp_single;

  auto band_of = [](int cnt) -> int {
    if (cnt > 192) return 0;
    if (cnt > 128) return 1;
    if (cnt > 96) return 2;
    if (cnt > 64) return 3;
    if (cnt > 48) return 4;
    if (cnt > 32) return 5;
    if (cnt > 16) return 6;
    return 7;
  };

  int wrong = 0;
  int out_of_order = 0;
  int non_contig = 0;
  std::vector<int> seen(S, 0);
  std::vector<uint8_t> grp_done(static_cast<size_t>(ngroups_max), 0u);
  if (tile_cnt != exp_tiles || tile_cnt > max_tiles) {
    ++wrong;
  }

  // Verify 8-band descending order by expert total row count AND strict
  // expert-contiguity (every expert's tiles appear back-to-back with bases
  // 0, 64, 128, ..., (nt-1)*64).
  int prev_band = 0;
  int prev_g = -1;
  int run_len = 0;
  int prev_nt = 0;
  for (int t = 0; t < std::min(tile_cnt, max_tiles); ++t) {
    const int g = tile_grp[t];
    const int base = tile_base[t];
    if (g < 0 || g >= ngroups_max || (base % 64) != 0) {
      ++wrong;
      continue;
    }
    const int beg = goff[g];
    const int end = goff[g + 1];
    const int cnt = end - beg;
    const int rows = std::min(64, cnt - base);
    if (gids[g] < 0 || gids[g] >= E || cnt <= 0 || rows <= 0 || rows > 64 ||
        beg + base + rows > S) {
      ++wrong;
      continue;
    }
    const int band = band_of(cnt);
    if (band < prev_band) ++out_of_order;
    prev_band = band;

    if (g != prev_g) {
      if (prev_g >= 0) {
        if (run_len != prev_nt) ++non_contig;
        grp_done[prev_g] = 1u;
      }
      if (grp_done[g] != 0u || base != 0) ++non_contig;
      prev_g = g;
      prev_nt = (cnt + 63) / 64;
      run_len = 1;
    } else {
      if (base != run_len * 64) ++non_contig;
      ++run_len;
    }
    for (int r = 0; r < rows; ++r) ++seen[beg + base + r];
  }
  if (prev_g >= 0 && run_len != prev_nt) ++non_contig;

  const int not_once =
      S - static_cast<int>(std::count(seen.begin(), seen.end(), 1));
  return (wrong == 0 && out_of_order == 0 && non_contig == 0 && not_once == 0)
             ? 0
             : 1;
}

int check_qpn_bm64_prefill(OnecatSession sess, OnecatStream stream,
                           const char* label, int M, int E, int top_k, int H,
                           int I, float swiglu_limit, bool use_shared,
                           size_t sliced_ws_bytes, uint64_t seed,
                           QpnRoutingMode mode = QpnRoutingMode::kMixed) {
  const int S = M * top_k;
  XorShift64 xr(seed);

  const size_t w13c_bytes = static_cast<size_t>(E) * (2 * I) * (H / 2);
  const size_t w13s_bytes = static_cast<size_t>(E) * (2 * I) * (H / 32);
  const size_t w2c_bytes = static_cast<size_t>(E) * H * (I / 2);
  const size_t w2s_bytes = static_cast<size_t>(E) * H * (I / 32);
  std::vector<uint8_t> w13_c(w13c_bytes), w13_s(w13s_bytes);
  std::vector<uint8_t> w2_c(w2c_bytes), w2_s(w2s_bytes);
  for (auto& b : w13_c) b = static_cast<uint8_t>(xr.next() & 0xFFu);
  for (auto& b : w13_s) b = static_cast<uint8_t>(119u + (xr.next() & 3u));
  for (auto& b : w2_c) b = static_cast<uint8_t>(xr.next() & 0xFFu);
  for (auto& b : w2_s) b = static_cast<uint8_t>(119u + (xr.next() & 3u));

  // Build expert routing covering every light band (1..16, 17..32, 33..48,
  // 49..64), heavy band (65..80, 81..96, 97..112, 113..128), and multi-tile
  // experts (129..260), or uniform / skewed Zipf / all-heavy / all-light.
  static constexpr int kTierRows[] = {
      0,   1,   8,   16,  17,  32,  33,  48,  49,  64,  65,  80,
      81,  96,  97,  112, 113, 127, 128, 129, 192, 193, 224, 225,
      250, 256, 260, 5,   9,   15,  24,  25,  31,  40,  41,  56,
      57,  63,  72,  88,  95,  104, 120};
  std::vector<int32_t> h_ids;
  h_ids.reserve(static_cast<size_t>(S));
  int n_tiers = 0;
  if (mode == QpnRoutingMode::kUniform) {
    generate_uniform_routing(h_ids, M, E, top_k, seed);
    n_tiers = std::min(E, 16);
  } else if (mode == QpnRoutingMode::kZipf) {
    generate_zipf_routing(h_ids, M, E, top_k, 1.0, seed);
    n_tiers = std::min(E, 16);
  } else if (mode == QpnRoutingMode::kAllHeavy) {
    static constexpr int kHeavyOnly[] = {65,  80,  81,  96,  97,  112,
                                         113, 127, 128, 193, 224, 250,
                                         256, 128, 128, 128};
    n_tiers = std::min(
        E, static_cast<int>(sizeof(kHeavyOnly) / sizeof(kHeavyOnly[0])));
    int assigned = 0;
    for (int e = 0; e < n_tiers && assigned < S; ++e) {
      const int cnt = std::min(kHeavyOnly[e], S - assigned);
      h_ids.insert(h_ids.end(), cnt, e);
      assigned += cnt;
    }
    while (assigned < S) {
      h_ids.push_back(n_tiers - 1);
      ++assigned;
    }
    std::shuffle(h_ids.begin(), h_ids.end(),
                 std::mt19937(static_cast<uint32_t>(seed)));
  } else if (mode == QpnRoutingMode::kAllLight) {
    static constexpr int kLightOnly[] = {1, 8, 16, 17, 32, 33, 48, 49, 64};
    int assigned = 0;
    int e = 0;
    for (; e < 9 && e < E && assigned < S; ++e) {
      const int cnt = std::min(kLightOnly[e], S - assigned);
      h_ids.insert(h_ids.end(), cnt, e);
      assigned += cnt;
    }
    for (; e < E && assigned < S; ++e) {
      const int cnt = std::min(64, S - assigned);
      h_ids.insert(h_ids.end(), cnt, e);
      assigned += cnt;
    }
    n_tiers = e;
    std::shuffle(h_ids.begin(), h_ids.end(),
                 std::mt19937(static_cast<uint32_t>(seed)));
  } else {
    int assigned = 0;
    n_tiers = std::min(E - 1,
                       static_cast<int>(sizeof(kTierRows) / sizeof(kTierRows[0])));
    for (int e = 0; e < n_tiers && assigned < S; ++e) {
      const int cnt = std::min(kTierRows[e], S - assigned);
      h_ids.insert(h_ids.end(), cnt, e);
      assigned += cnt;
    }
    const int rem_e = std::max(1, E - n_tiers);
    for (int idx = 0; assigned < S; ++idx, ++assigned) {
      h_ids.push_back(n_tiers + (idx % rem_e));
    }
    std::shuffle(h_ids.begin(), h_ids.end(),
                 std::mt19937(static_cast<uint32_t>(seed)));
  }

  std::vector<half> h_x(static_cast<size_t>(M) * H);
  for (int t = 0; t < M; ++t) {
    const float amp = (t == 0 && swiglu_limit > 0.0f) ? 2.5f : 0.5f;
    for (int h = 0; h < H; ++h) {
      const float u =
          static_cast<float>(xr.next() >> 40) * (1.0f / 16777216.0f);
      h_x[static_cast<size_t>(t) * H + h] =
          __float2half_rn((2.0f * u - 1.0f) * amp);
    }
  }
  std::vector<float> h_wts(static_cast<size_t>(S));
  for (int i = 0; i < S; ++i) {
    const float u = static_cast<float>(xr.next() >> 40) * (1.0f / 16777216.0f);
    h_wts[i] = 0.1f + 0.3f * u;
  }
  std::vector<half> h_shared;
  if (use_shared) {
    h_shared.resize(static_cast<size_t>(M) * H);
    for (auto& v : h_shared) {
      const float u =
          static_cast<float>(xr.next() >> 40) * (1.0f / 16777216.0f);
      v = __float2half_rn((2.0f * u - 1.0f) * 0.5f);
    }
  }

  DevBuf d_w13c(sess, w13c_bytes), d_w13s(sess, w13s_bytes);
  DevBuf d_w2c(sess, w2c_bytes), d_w2s(sess, w2s_bytes);
  DevBuf d_w13gs(sess, static_cast<size_t>(E) * sizeof(float));
  DevBuf d_w2gs(sess, static_cast<size_t>(E) * sizeof(float));
  DevBuf d_x(sess, h_x.size() * sizeof(half));
  DevBuf d_ids(sess, h_ids.size() * sizeof(int32_t));
  DevBuf d_wts(sess, h_wts.size() * sizeof(float));
  DevBuf d_shared(sess, use_shared ? h_shared.size() * sizeof(half) : 256u);
  DevBuf d_out_full(sess, static_cast<size_t>(M) * H * sizeof(float));
  DevBuf d_out_sliced(sess, static_cast<size_t>(M) * H * sizeof(float));

  const size_t full_ws_bytes =
      align256(static_cast<size_t>(S) * (I + H) * sizeof(half)) +
      align256(static_cast<size_t>(S) * 16u) +
      align256(static_cast<size_t>(E) * 32u) + 1024u * 1024u;
  const size_t prepack_min =
      align256(static_cast<size_t>(E) * sizeof(int32_t)) +
      align256(static_cast<size_t>(2 * I) * (H / 2)) +
      align256(static_cast<size_t>(2 * I) * (H / 32)) + 1024u * 1024u;
  const size_t ws_alloc = std::max(full_ws_bytes, prepack_min);
  DevBuf d_ws(sess, ws_alloc);

  CHECK_CU(cudaMemcpy(d_w13c.ptr, w13_c.data(), w13c_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w13s.ptr, w13_s.data(), w13s_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w2c.ptr, w2_c.data(), w2c_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_w2s.ptr, w2_s.data(), w2s_bytes, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * sizeof(half),
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_ids.ptr, h_ids.data(), h_ids.size() * sizeof(int32_t),
                      cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_wts.ptr, h_wts.data(), h_wts.size() * sizeof(float),
                      cudaMemcpyHostToDevice));
  if (use_shared) {
    CHECK_CU(cudaMemcpy(d_shared.ptr, h_shared.data(),
                        h_shared.size() * sizeof(half), cudaMemcpyHostToDevice));
  }
  CHECK_CU(cudaDeviceSynchronize());

  OnecatMoeMxfp4PrepackDesc pd13{};
  pd13.codes_inout = d_w13c.ptr;
  pd13.scales_inout = d_w13s.ptr;
  pd13.gscales_out = static_cast<float*>(d_w13gs.ptr);
  pd13.workspace = d_ws.ptr;
  pd13.workspace_bytes = d_ws.bytes;
  pd13.num_experts = E;
  pd13.n_rows = 2 * I;
  pd13.k_cols = H;
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd13, stream));

  OnecatMoeMxfp4PrepackDesc pd2{};
  pd2.codes_inout = d_w2c.ptr;
  pd2.scales_inout = d_w2s.ptr;
  pd2.gscales_out = static_cast<float*>(d_w2gs.ptr);
  pd2.workspace = d_ws.ptr;
  pd2.workspace_bytes = d_ws.bytes;
  pd2.num_experts = E;
  pd2.n_rows = H;
  pd2.k_cols = I;
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd2, stream));

  fill_device(d_out_full.ptr, 0xFF, d_out_full.bytes);
  fill_device(d_out_sliced.ptr, 0xFF, d_out_sliced.bytes);

  OnecatMoeMxfp4ForwardDesc fd{};
  fd.hidden_states = d_x.ptr;
  fd.w13_qcodes = d_w13c.ptr;
  fd.w13_qscales = d_w13s.ptr;
  fd.w13_gscales = static_cast<const float*>(d_w13gs.ptr);
  fd.w2_qcodes = d_w2c.ptr;
  fd.w2_qscales = d_w2s.ptr;
  fd.w2_gscales = static_cast<const float*>(d_w2gs.ptr);
  fd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
  fd.expert_weights = static_cast<const float*>(d_wts.ptr);
  fd.shared_out_fp16 = use_shared ? d_shared.ptr : nullptr;
  fd.output_fp32 = static_cast<float*>(d_out_full.ptr);
  fd.workspace = d_ws.ptr;
  fd.workspace_bytes = full_ws_bytes;
  fd.num_tokens = M;
  fd.num_experts = E;
  fd.top_k = top_k;
  fd.hidden_size = H;
  fd.intermediate_size = I;
  fd.swiglu_limit = swiglu_limit;
  CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &fd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  int tile_cnt = -1;
  int multi_tiles = -1;
  int single_tiles = -1;
  const int plan_err = verify_qpn_sorted64_ws(
      static_cast<const uint8_t*>(d_ws.ptr), S, E, I, h_ids, &tile_cnt,
      &multi_tiles, &single_tiles);

  // Second run with tighter workspace to force W2 N-slicing on the same inputs.
  fill_device(d_ws.ptr, 0xFF, sliced_ws_bytes);
  fd.output_fp32 = static_cast<float*>(d_out_sliced.ptr);
  fd.workspace_bytes = sliced_ws_bytes;
  CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &fd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  const size_t n_out = static_cast<size_t>(M) * H;
  std::vector<float> out_full(n_out), out_sliced(n_out);
  CHECK_CU(cudaMemcpy(out_full.data(), d_out_full.ptr, n_out * sizeof(float),
                      cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(out_sliced.data(), d_out_sliced.ptr,
                      n_out * sizeof(float), cudaMemcpyDeviceToHost));

  size_t non_finite = 0;
  float max_slice_diff = 0.0f;
  for (size_t i = 0; i < n_out; ++i) {
    if (!std::isfinite(out_full[i]) || !std::isfinite(out_sliced[i])) {
      ++non_finite;
    } else {
      max_slice_diff =
          std::max(max_slice_diff, std::fabs(out_full[i] - out_sliced[i]));
    }
  }

  std::vector<int> sample_toks;
  auto add_tok = [&](int t) {
    if (t >= 0 && t < M &&
        std::find(sample_toks.begin(), sample_toks.end(), t) ==
            sample_toks.end()) {
      sample_toks.push_back(t);
    }
  };
  add_tok(0);
  add_tok(M - 1);
  for (int target_e : {1, 2, 5, 9, 10, 13, 17, 18, 19, 24, 25}) {
    if (target_e >= n_tiers) continue;
    for (int s = 0; s < S; ++s) {
      if (h_ids[s] == target_e) {
        add_tok(s / top_k);
        break;
      }
    }
  }
  for (int i = 0;
       i < 16 && static_cast<int>(sample_toks.size()) < std::min(M, 32); ++i) {
    add_tok((i * (M - 1)) / 15);
  }

  float max_abs_err = 0.0f;
  float max_ref_abs = 0.0f;
  double dot = 0.0, norm_r = 0.0, norm_g = 0.0;
  std::vector<float> ref_row;
  for (int tok : sample_toks) {
    qpn_cpu_ref_token(tok, H, I, top_k, swiglu_limit, h_x, w13_c, w13_s, w2_c,
                      w2_s, h_ids, h_wts, use_shared ? &h_shared : nullptr,
                      ref_row);
    for (int h = 0; h < H; ++h) {
      const float r = ref_row[h];
      const float g = out_full[static_cast<size_t>(tok) * H + h];
      max_abs_err = std::max(max_abs_err, std::fabs(r - g));
      max_ref_abs = std::max(max_ref_abs, std::fabs(r));
      dot += static_cast<double>(r) * static_cast<double>(g);
      norm_r += static_cast<double>(r) * static_cast<double>(r);
      norm_g += static_cast<double>(g) * static_cast<double>(g);
    }
  }
  const double cos_sim =
      (norm_r > 0.0 && norm_g > 0.0) ? (dot / std::sqrt(norm_r * norm_g)) : 0.0;
  const float err_tol = std::max(5e-2f, 5e-3f * max_ref_abs);
  const bool tier_ok =
      (mode == QpnRoutingMode::kAllHeavy)   ? (multi_tiles > 0 && single_tiles == 0)
      : (mode == QpnRoutingMode::kAllLight) ? (multi_tiles == 0 && single_tiles > 0)
      : (mode == QpnRoutingMode::kUniform)  ? (tile_cnt > 0)
                                            : (multi_tiles > 0 && single_tiles > 0);
  const bool ok = (plan_err == 0) && tier_ok && (non_finite == 0) &&
                  (max_slice_diff == 0.0f) && (max_abs_err < err_tol) &&
                  (cos_sim > 0.9999);
  std::printf(
      "[%s] qpn_s64 %s (M=%d E=%d K=%d H=%d I=%d lim=%.1f sh=%d "
      "tiles=%d[L2=%d,cs=%d] plan_ok=%d): non_finite=%zu slice_diff=%.6g "
      "max_abs_err=%.6g (tol=%.6g) cos=%.7f\n",
      ok ? "PASS" : "FAIL", label, M, E, top_k, H, I, swiglu_limit,
      use_shared ? 1 : 0, tile_cnt, multi_tiles, single_tiles,
      plan_err == 0 ? 1 : 0, non_finite, max_slice_diff, max_abs_err, err_tol,
      cos_sim);
  return ok ? 0 : 1;
}

// Strict 0-ULP bit-exact check: compares multi-tile L2-cached (cache_w=true,
// __ldg) + single-tile mixed routing across rows in {1, 8, 32, 64, 65, 72, 80,
// 88, 96, 104, 112, 120, 127, 128, 129, 250} against an identical-weights
// all-single-tile streaming run (every >64-row expert split into <=64-row
// clones -> cache_w=false, __ldcs). Every output element must match with 0
// mismatched IEEE-754 bits!
int check_qpn_cache_w_vs_stream_bitexact(OnecatSession sess,
                                         OnecatStream stream, const char* label,
                                         int H, int I, float swiglu_limit,
                                         uint64_t seed) {
  static constexpr int kExpRows[] = {65,  72,  80,  88,  96,  104, 112, 120,
                                     127, 128, 129, 250, 1,   8,   32,  64};
  constexpr int E_orig = static_cast<int>(sizeof(kExpRows) / sizeof(kExpRows[0]));
  constexpr int top_k = 6;

  int S = 0;
  for (int r : kExpRows) S += r;  // 1476 = 246 * 6
  const int M = S / top_k;

  std::vector<int32_t> ids_dual;
  ids_dual.reserve(static_cast<size_t>(S));
  for (int e = 0; e < E_orig; ++e) {
    ids_dual.insert(ids_dual.end(), kExpRows[e], e);
  }
  std::shuffle(ids_dual.begin(), ids_dual.end(),
               std::mt19937(static_cast<uint32_t>(seed)));

  // Split every >64-row expert into <=64-row clones with identical weights.
  std::vector<int> clone_start(E_orig), clone_cnt(E_orig);
  int E_light = 0;
  for (int e = 0; e < E_orig; ++e) {
    clone_start[e] = E_light;
    clone_cnt[e] = std::max(1, (kExpRows[e] + 63) / 64);
    E_light += clone_cnt[e];
  }
  std::vector<int> seen_e(E_orig, 0);
  std::vector<int32_t> ids_light(static_cast<size_t>(S));
  for (int s = 0; s < S; ++s) {
    const int e = ids_dual[s];
    const int c_idx = seen_e[e]++ / 64;
    ids_light[s] = clone_start[e] + c_idx;
  }

  XorShift64 xr(seed ^ 0xB17E4AC7ull);
  const size_t e_w13c = static_cast<size_t>(2 * I) * (H / 2);
  const size_t e_w13s = static_cast<size_t>(2 * I) * (H / 32);
  const size_t e_w2c = static_cast<size_t>(H) * (I / 2);
  const size_t e_w2s = static_cast<size_t>(H) * (I / 32);

  std::vector<uint8_t> w13c_dual(E_orig * e_w13c), w13s_dual(E_orig * e_w13s);
  std::vector<uint8_t> w2c_dual(E_orig * e_w2c), w2s_dual(E_orig * e_w2s);
  for (auto& b : w13c_dual) b = static_cast<uint8_t>(xr.next() & 0xFFu);
  for (auto& b : w13s_dual) b = static_cast<uint8_t>(119u + (xr.next() & 3u));
  for (auto& b : w2c_dual) b = static_cast<uint8_t>(xr.next() & 0xFFu);
  for (auto& b : w2s_dual) b = static_cast<uint8_t>(119u + (xr.next() & 3u));

  std::vector<uint8_t> w13c_light(E_light * e_w13c),
      w13s_light(E_light * e_w13s);
  std::vector<uint8_t> w2c_light(E_light * e_w2c), w2s_light(E_light * e_w2s);
  for (int e = 0; e < E_orig; ++e) {
    for (int c = 0; c < clone_cnt[e]; ++c) {
      const int dst_e = clone_start[e] + c;
      std::memcpy(w13c_light.data() + dst_e * e_w13c,
                  w13c_dual.data() + e * e_w13c, e_w13c);
      std::memcpy(w13s_light.data() + dst_e * e_w13s,
                  w13s_dual.data() + e * e_w13s, e_w13s);
      std::memcpy(w2c_light.data() + dst_e * e_w2c,
                  w2c_dual.data() + e * e_w2c, e_w2c);
      std::memcpy(w2s_light.data() + dst_e * e_w2s,
                  w2s_dual.data() + e * e_w2s, e_w2s);
    }
  }

  std::vector<half> h_x(static_cast<size_t>(M) * H);
  std::vector<half> h_sh(static_cast<size_t>(M) * H);
  for (size_t i = 0; i < h_x.size(); ++i) {
    const float u = static_cast<float>(xr.next() >> 40) * (1.0f / 16777216.0f);
    h_x[i] = __float2half_rn((2.0f * u - 1.0f) * 0.5f);
  }
  for (size_t i = 0; i < h_sh.size(); ++i) {
    const float u = static_cast<float>(xr.next() >> 40) * (1.0f / 16777216.0f);
    h_sh[i] = __float2half_rn((2.0f * u - 1.0f) * 0.25f);
  }
  std::vector<float> h_wts(static_cast<size_t>(S));
  for (int i = 0; i < S; ++i) {
    const float u = static_cast<float>(xr.next() >> 40) * (1.0f / 16777216.0f);
    h_wts[i] = 0.1f + 0.3f * u;
  }

  auto run_once = [&](int E_cur, const std::vector<uint8_t>& w13c,
                      const std::vector<uint8_t>& w13s,
                      const std::vector<uint8_t>& w2c,
                      const std::vector<uint8_t>& w2s,
                      const std::vector<int32_t>& ids,
                      std::vector<float>& out_host, int* t_cnt, int* m_cnt,
                      int* s_cnt) {
    DevBuf d_w13c(sess, w13c.size()), d_w13s(sess, w13s.size());
    DevBuf d_w2c(sess, w2c.size()), d_w2s(sess, w2s.size());
    DevBuf d_w13gs(sess, static_cast<size_t>(E_cur) * sizeof(float));
    DevBuf d_w2gs(sess, static_cast<size_t>(E_cur) * sizeof(float));
    DevBuf d_x(sess, h_x.size() * sizeof(half));
    DevBuf d_sh(sess, h_sh.size() * sizeof(half));
    DevBuf d_ids(sess, ids.size() * sizeof(int32_t));
    DevBuf d_wts(sess, h_wts.size() * sizeof(float));
    DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(float));

    const size_t ws_bytes =
        align256(static_cast<size_t>(S) * (I + H) * sizeof(half)) +
        align256(static_cast<size_t>(S) * 16u) +
        align256(static_cast<size_t>(E_cur) * 32u) + 4u * 1024u * 1024u;
    DevBuf d_ws(sess, ws_bytes);

    CHECK_CU(cudaMemcpy(d_w13c.ptr, w13c.data(), w13c.size(), cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_w13s.ptr, w13s.data(), w13s.size(), cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_w2c.ptr, w2c.data(), w2c.size(), cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_w2s.ptr, w2s.data(), w2s.size(), cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * sizeof(half),
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_sh.ptr, h_sh.data(), h_sh.size() * sizeof(half),
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_ids.ptr, ids.data(), ids.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_wts.ptr, h_wts.data(), h_wts.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

    OnecatMoeMxfp4PrepackDesc pd13{};
    pd13.codes_inout = d_w13c.ptr;
    pd13.scales_inout = d_w13s.ptr;
    pd13.gscales_out = static_cast<float*>(d_w13gs.ptr);
    pd13.workspace = d_ws.ptr;
    pd13.workspace_bytes = d_ws.bytes;
    pd13.num_experts = E_cur;
    pd13.n_rows = 2 * I;
    pd13.k_cols = H;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd13, stream));

    OnecatMoeMxfp4PrepackDesc pd2{};
    pd2.codes_inout = d_w2c.ptr;
    pd2.scales_inout = d_w2s.ptr;
    pd2.gscales_out = static_cast<float*>(d_w2gs.ptr);
    pd2.workspace = d_ws.ptr;
    pd2.workspace_bytes = d_ws.bytes;
    pd2.num_experts = E_cur;
    pd2.n_rows = H;
    pd2.k_cols = I;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd2, stream));

    fill_device(d_out.ptr, 0xFF, d_out.bytes);
    OnecatMoeMxfp4ForwardDesc fd{};
    fd.hidden_states = d_x.ptr;
    fd.w13_qcodes = d_w13c.ptr;
    fd.w13_qscales = d_w13s.ptr;
    fd.w13_gscales = static_cast<const float*>(d_w13gs.ptr);
    fd.w2_qcodes = d_w2c.ptr;
    fd.w2_qscales = d_w2s.ptr;
    fd.w2_gscales = static_cast<const float*>(d_w2gs.ptr);
    fd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
    fd.expert_weights = static_cast<const float*>(d_wts.ptr);
    fd.shared_out_fp16 = d_sh.ptr;
    fd.output_fp32 = static_cast<float*>(d_out.ptr);
    fd.workspace = d_ws.ptr;
    fd.workspace_bytes = ws_bytes;
    fd.num_tokens = M;
    fd.num_experts = E_cur;
    fd.top_k = top_k;
    fd.hidden_size = H;
    fd.intermediate_size = I;
    fd.swiglu_limit = swiglu_limit;
    CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &fd, stream));
    CHECK_OK(onecat_stream_sync(stream));

    const int perr = verify_qpn_sorted64_ws(
        static_cast<const uint8_t*>(d_ws.ptr), S, E_cur, I, ids, t_cnt, m_cnt,
        s_cnt);
    out_host.resize(static_cast<size_t>(M) * H);
    CHECK_CU(cudaMemcpy(out_host.data(), d_out.ptr,
                        out_host.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
    return perr;
  };

  std::vector<float> out_mixed, out_stream;
  int t_mix = -1, m_mix = -1, s_mix = -1;
  int t_str = -1, m_str = -1, s_str = -1;
  const int p1 = run_once(E_orig, w13c_dual, w13s_dual, w2c_dual, w2s_dual,
                          ids_dual, out_mixed, &t_mix, &m_mix, &s_mix);
  const int p2 = run_once(E_light, w13c_light, w13s_light, w2c_light, w2s_light,
                          ids_light, out_stream, &t_str, &m_str, &s_str);

  size_t bit_mismatches = 0;
  size_t non_finite = 0;
  float max_diff = 0.0f;
  for (size_t i = 0; i < out_mixed.size(); ++i) {
    if (!std::isfinite(out_mixed[i]) || !std::isfinite(out_stream[i])) {
      ++non_finite;
      continue;
    }
    uint32_t b0 = 0, b1 = 0;
    std::memcpy(&b0, &out_mixed[i], sizeof(uint32_t));
    std::memcpy(&b1, &out_stream[i], sizeof(uint32_t));
    if (b0 != b1) {
      ++bit_mismatches;
      max_diff = std::max(max_diff, std::fabs(out_mixed[i] - out_stream[i]));
    }
  }

  const bool ok = (p1 == 0) && (p2 == 0) && (m_mix > 0) && (s_mix > 0) &&
                  (m_str == 0) && (s_str > 0) && (t_mix == t_str) &&
                  (non_finite == 0) && (bit_mismatches == 0);
  std::printf(
      "[%s] qpn_bitexact %s (M=%d H=%d I=%d mix=%d[L2=%d,cs=%d] "
      "ref=%d[L2=%d,cs=%d]): bit_mismatches=%zu max_diff=%.6g "
      "non_finite=%zu\n",
      ok ? "PASS" : "FAIL", label, M, H, I, t_mix, m_mix, s_mix, t_str, m_str,
      s_str, bit_mismatches, max_diff, non_finite);
  return ok ? 0 : 1;
}

// Microbenchmark for DeepSeek-V4.1-Flash exact prefill MoE dimensions:
// M=4096, E=384, top_k=6, H=5120, I=576 (both uniform and skewed Zipf).
int bench_qpn_prefill_4k(OnecatSession sess, OnecatStream stream) {
  constexpr int M = 4096;
  constexpr int E = 384;
  constexpr int top_k = 6;
  constexpr int S = M * top_k;
  constexpr int H = 5120;
  constexpr int I = 576;
  constexpr float swiglu_limit = 10.0f;

  const size_t w13c_bytes = static_cast<size_t>(E) * (2 * I) * (H / 2);
  const size_t w13s_bytes = static_cast<size_t>(E) * (2 * I) * (H / 32);
  const size_t w2c_bytes = static_cast<size_t>(E) * H * (I / 2);
  const size_t w2s_bytes = static_cast<size_t>(E) * H * (I / 32);
  const size_t ws_bytes =
      align256(static_cast<size_t>(S) * (I + H) * sizeof(half)) +
      align256(static_cast<size_t>(S) * 16u) +
      align256(static_cast<size_t>(E) * 32u) + 8u * 1024u * 1024u;

  DevBuf d_w13c(sess, w13c_bytes), d_w13s(sess, w13s_bytes);
  DevBuf d_w2c(sess, w2c_bytes), d_w2s(sess, w2s_bytes);
  DevBuf d_w13gs(sess, static_cast<size_t>(E) * sizeof(float));
  DevBuf d_w2gs(sess, static_cast<size_t>(E) * sizeof(float));
  DevBuf d_x(sess, static_cast<size_t>(M) * H * sizeof(half));
  DevBuf d_sh(sess, static_cast<size_t>(M) * H * sizeof(half));
  DevBuf d_ids(sess, static_cast<size_t>(S) * sizeof(int32_t));
  DevBuf d_wts(sess, static_cast<size_t>(S) * sizeof(float));
  DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(float));
  DevBuf d_ws(sess, ws_bytes);

  fill_bytes(d_w13c.ptr, w13c_bytes);
  fill_mxfp4_scales(d_w13s.ptr, w13s_bytes);
  fill_bytes(d_w2c.ptr, w2c_bytes);
  fill_mxfp4_scales(d_w2s.ptr, w2s_bytes);
  fill_uniform<half>(d_x.ptr, static_cast<size_t>(M) * H, -0.5f, 0.5f);
  fill_uniform<half>(d_sh.ptr, static_cast<size_t>(M) * H, -0.25f, 0.25f);
  fill_uniform<float>(d_wts.ptr, static_cast<size_t>(S), 0.1f, 0.4f);
  CHECK_CU(cudaDeviceSynchronize());

  OnecatMoeMxfp4PrepackDesc pd13{};
  pd13.codes_inout = d_w13c.ptr;
  pd13.scales_inout = d_w13s.ptr;
  pd13.gscales_out = static_cast<float*>(d_w13gs.ptr);
  pd13.workspace = d_ws.ptr;
  pd13.workspace_bytes = d_ws.bytes;
  pd13.num_experts = E;
  pd13.n_rows = 2 * I;
  pd13.k_cols = H;
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd13, stream));

  OnecatMoeMxfp4PrepackDesc pd2{};
  pd2.codes_inout = d_w2c.ptr;
  pd2.scales_inout = d_w2s.ptr;
  pd2.gscales_out = static_cast<float*>(d_w2gs.ptr);
  pd2.workspace = d_ws.ptr;
  pd2.workspace_bytes = d_ws.bytes;
  pd2.num_experts = E;
  pd2.n_rows = H;
  pd2.k_cols = I;
  CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pd2, stream));
  CHECK_OK(onecat_stream_sync(stream));

  OnecatMoeMxfp4ForwardDesc fd{};
  fd.hidden_states = d_x.ptr;
  fd.w13_qcodes = d_w13c.ptr;
  fd.w13_qscales = d_w13s.ptr;
  fd.w13_gscales = static_cast<const float*>(d_w13gs.ptr);
  fd.w2_qcodes = d_w2c.ptr;
  fd.w2_qscales = d_w2s.ptr;
  fd.w2_gscales = static_cast<const float*>(d_w2gs.ptr);
  fd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
  fd.expert_weights = static_cast<const float*>(d_wts.ptr);
  fd.shared_out_fp16 = d_sh.ptr;
  fd.output_fp32 = static_cast<float*>(d_out.ptr);
  fd.workspace = d_ws.ptr;
  fd.workspace_bytes = ws_bytes;
  fd.num_tokens = M;
  fd.num_experts = E;
  fd.top_k = top_k;
  fd.hidden_size = H;
  fd.intermediate_size = I;
  fd.swiglu_limit = swiglu_limit;

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  CHECK_CU(cudaEventCreate(&ev0));
  CHECK_CU(cudaEventCreate(&ev1));

  int failures = 0;
  for (int dist = 0; dist < 2; ++dist) {
    const char* name = (dist == 0) ? "uniform" : "skewed_zipf";
    std::vector<int32_t> h_ids;
    if (dist == 0) {
      generate_uniform_routing(h_ids, M, E, top_k, 0x40960001ull);
    } else {
      generate_zipf_routing(h_ids, M, E, top_k, 1.0, 0x40960002ull);
    }
    CHECK_CU(cudaMemcpy(d_ids.ptr, h_ids.data(),
                        h_ids.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaDeviceSynchronize());

    for (int w = 0; w < 3; ++w) {
      CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &fd, stream));
    }
    CHECK_OK(onecat_stream_sync(stream));

    int t_cnt = -1, m_cnt = -1, s_cnt = -1;
    const int plan_err = verify_qpn_sorted64_ws(
        static_cast<const uint8_t*>(d_ws.ptr), S, E, I, h_ids, &t_cnt, &m_cnt,
        &s_cnt);
    if (plan_err != 0) ++failures;

    constexpr int kIters = 10;
    CHECK_CU(cudaEventRecord(ev0));
    CHECK_CU(cudaEventSynchronize(ev0));
    for (int it = 0; it < kIters; ++it) {
      CHECK_OK(onecat_moe_mxfp4_qpn_forward_fp32(sess, &fd, stream));
    }
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_CU(cudaEventRecord(ev1));
    CHECK_CU(cudaEventSynchronize(ev1));

    float total_ms = 0.0f;
    CHECK_CU(cudaEventElapsedTime(&total_ms, ev0, ev1));
    const double avg_ms = static_cast<double>(total_ms) / kIters;
    const double flops_1l =
        6.0 * static_cast<double>(S) * static_cast<double>(H) *
        static_cast<double>(I);
    const double tflops = flops_1l / (avg_ms * 1e9);
    std::printf(
        "[BENCH] qpn_prefill %-11s (M=%d E=%d K=%d H=%d I=%d "
        "tiles=%d[L2=%d,cs=%d] plan_ok=%d): 1L=%.3f ms  11L=%.2f ms  "
        "eff=%.1f TFLOP/s\n",
        name, M, E, top_k, H, I, t_cnt, m_cnt, s_cnt, plan_err == 0 ? 1 : 0,
        avg_ms, 11.0 * avg_ms, tflops);
  }

  CHECK_CU(cudaEventDestroy(ev0));
  CHECK_CU(cudaEventDestroy(ev1));
  return failures;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  int failures = 0;
  for (int experts : {100, 256, 300, 513}) {
    failures += check_tiles(sess, stream, experts, 256, 128, false);
  }
  // The widest expert of hidden size 4096 that still fits into half of L2, and
  // the next wider one.
  int l2_bytes = 0;
  CHECK_CU(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0));
  constexpr int kHidden = 4096, kStep = 128;
  const int fits = l2_bytes / 2 / kHidden / kStep * kStep;
  for (int experts : {100, 300}) {
    failures += check_tiles(sess, stream, experts, kHidden, fits, false);
    failures += check_tiles(sess, stream, experts, kHidden, fits + kStep, true);
  }
  // DSv4.1-Flash exact H/I/top_k/swiglu_limit (H%128==0, I%128==64) + mixed
  // multi-tile (>64) & single-tile (<=64) + shared + N-slice.
  failures += check_qpn_bm64_prefill(
      sess, stream, "dsv41_h5120_i576", 1024, 64, 6, 5120, 576, 10.0f, true,
      24u * 1024u * 1024u, 0xD5415120ull);
  // Uniform & skewed Zipf (E=384 multi-pass sorted64 planner) on I=576.
  failures += check_qpn_bm64_prefill(
      sess, stream, "uniform_e120_i576", 1280, 120, 6, 512, 576, 10.0f, true,
      14u * 1024u * 1024u, 0x12057601ull, QpnRoutingMode::kUniform);
  failures += check_qpn_bm64_prefill(
      sess, stream, "zipf_e384_i576", 1280, 384, 6, 512, 576, 10.0f, true,
      14u * 1024u * 1024u, 0x38457602ull, QpnRoutingMode::kZipf);
  // Multi-pass E=384 (>256 threads) sorted64 planner + numerical parity.
  failures += check_qpn_bm64_prefill(
      sess, stream, "sorted64_e384_multipass", 1280, 384, 6, 512, 128, 10.0f,
      true, 7u * 1024u * 1024u, 0x3841280ull);
  // Edge cases: all-multi-tile (cache_w=true) and all-single-tile (cache_w=false).
  failures += check_qpn_bm64_prefill(
      sess, stream, "sorted64_all_multi", 384, 16, 6, 512, 128, 10.0f, false,
      2200u * 1024u, 0xA114E47ull, QpnRoutingMode::kAllHeavy);
  failures += check_qpn_bm64_prefill(
      sess, stream, "sorted64_all_single", 256, 32, 6, 512, 128, 10.0f, false,
      1536u * 1024u, 0xA111167ull, QpnRoutingMode::kAllLight);
  // Non-96-multiple I=512 & non-256-multiple H=640 with N-slice tail.
  failures += check_qpn_bm64_prefill(
      sess, stream, "tail_h640_i512", 256, 16, 6, 640, 512, 10.0f, false,
      3u * 1024u * 1024u, 0x5120640ull);
  // W13 H%128==64 tail (H=320) + W2 I%128==32 tail (I=288), generic top_k=4.
  failures += check_qpn_bm64_prefill(
      sess, stream, "ktail_h320_i288", 256, 16, 4, 320, 288, 0.0f, false,
      1152u * 1024u, 0x2880320ull);
  // Combined W13 H%128==64 (H=192) + W2 I%128==96 (64+32 tails, I=224).
  failures += check_qpn_bm64_prefill(
      sess, stream, "ktail_h192_i224", 256, 16, 6, 192, 224, 10.0f, true,
      1536u * 1024u, 0x1920224ull);
  // Zero main BK=128 iterations (n_k128==0) in both W13 (H=64) and W2 (I=96).
  failures += check_qpn_bm64_prefill(
      sess, stream, "smallk_h64_i96", 256, 16, 6, 64, 96, 10.0f, false,
      640u * 1024u, 0x0640096ull);
  // Strict 0-ULP bit-exact parity: L2-cached multi-tile vs streaming
  // single-tile across all AMB tiers & K-tails (I%128==64, ==32, ==96).
  failures += check_qpn_cache_w_vs_stream_bitexact(
      sess, stream, "dsv41_h5120_i576", 5120, 576, 10.0f, 0xBE512057ull);
  failures += check_qpn_cache_w_vs_stream_bitexact(
      sess, stream, "ktail_h640_i288", 640, 288, 10.0f, 0xBE640288ull);
  failures += check_qpn_cache_w_vs_stream_bitexact(
      sess, stream, "ktail_h320_i224", 320, 224, 10.0f, 0xBE320224ull);
  // M=4096, E=384, top_k=6, H=5120, I=576 microbenchmark (uniform & Zipf).
  failures += bench_qpn_prefill_4k(sess, stream);

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
