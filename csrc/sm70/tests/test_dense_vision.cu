// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "onecat/ops_vision.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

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

  // One prefix row uses the second set of shift, scale and gate coefficients.
  // A 257-wide row also exercises a partial block.
  constexpr int w = 257;
  std::fill_n(f->x, 3 * w, __float2half(1.f));
  std::fill_n(f->gamma, w, __float2half(1.f));
  std::fill_n(f->mod, 9 * w, __float2half(0.f));
  std::fill_n(f->mod + 2 * w, w, __float2half(-1.f));
  std::fill_n(f->mod + 6 * w, 3 * w, __float2half(1.f));
  CHECK(onecat_vision_segment_rms(f->x, f->gamma, f->mod, f->out, 3, w, 1,
                                  1e-5f, stream) == ONECAT_OK);
  CHECK(onecat_vision_segment_add(f->out, f->x, f->mod + 2 * w, 3, w, 1,
                                  stream) == ONECAT_OK);
  CHECK(onecat_stream_sync(stream) == ONECAT_OK);
  for (int i = 0; i < 3 * w; ++i)
    CHECK(__half2float(f->out[i]) == (i < w ? 4.f : 0.f));

  // Zero Q and K yield uniform attention. Only the last V is nonzero.
  // Padding must neither dilute the mean nor drop that last value.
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

  CHECK(cudaFree(f) == cudaSuccess);
  onecat_session_destroy(session);
  return 0;
}
