// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The prompt path of onecat_moe_nvfp4_grouped_forward cuts the rows of every
// expert into tiles of up to 96 rows, one block of the W13 kernel each. The
// blocks go to the SMs in the order of the tiles, so the long tiles must come
// first: a long one at the end keeps the others waiting. This test reads the
// tile list that a call leaves in its workspace and checks that
//   - every row of every expert is in exactly one tile, and
//   - tiles of three bands of 32 rows come before those of two, and these
//     before those of one.
// The experts get 0 to 193 rows, on both sides of every border, and there are
// fewer, as many and more of them than the plan kernel has threads.

#include "moe_nvfp4_fixture.cuh"

#include <algorithm>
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

int check_tiles(OnecatSession sess, OnecatStream stream, int E) {
  constexpr int H = 256, I = 128;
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
  int wrong = 0, late = 0;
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
    late += t > 0 && (rows[t] - 1) / kBandRows > (rows[t - 1] - 1) / kBandRows;
  }
  const int not_once =
      M - static_cast<int>(std::count(seen.begin(), seen.end(), 1));
  const bool ok = tiles == expected && !wrong && !not_once && !late;
  std::printf("[%s] %d experts, %d rows: %d of %d tiles, %d wrong, %d rows not "
              "in one tile, %d tiles after a shorter one\n",
              ok ? "PASS" : "FAIL", E, M, tiles, expected, wrong, not_once,
              late);
  return ok ? 0 : 1;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  int failures = 0;
  for (int experts : {100, 256, 300, 513}) {
    failures += check_tiles(sess, stream, experts);
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
