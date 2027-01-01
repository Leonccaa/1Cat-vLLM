// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Host references of the six-bit scale planes shared by the NVFP4 scale-plane tests:
// test data of realistic spread and the card layouts of
// kernels/moe/skinny_moe_nvfp4_s6.cuh built on the CPU from FP8 scale rows.
#pragma once

#include "kernels/common/sm70_common.cuh"
#include "kernels/moe/skinny_moe_nvfp4_s6.cuh"
#include "tests/nvfp4_s6_test_data.hpp"

namespace s6_host {

// Card layout of the W13 VEC4 decode planes, see skinny_moe_nvfp4_s6.cuh.
inline std::vector<uint8_t> build_w13_planes(const std::vector<uint8_t>& raw, int E,
                                      int I, int G) {
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  const int tiles = I / 32, chunks = G / 8;
  const size_t tile_bytes = s6_w13_tile_bytes(G);
  std::vector<uint8_t> out(static_cast<size_t>(E) * tiles * tile_bytes, 0);
  auto raw_row = [&](int e, int row) {
    return raw.data() + (static_cast<size_t>(e) * 2 * I + row) * G;
  };
  for (int e = 0; e < E; ++e) {
    for (int t = 0; t < tiles; ++t) {
      uint8_t* tile = out.data() + (static_cast<size_t>(e) * tiles + t) * tile_bytes;
      uint32_t* words = reinterpret_cast<uint32_t*>(tile + 64);
      for (int lane = 0; lane < 32; ++lane) {
        const int row = t * 32 + onecat::sm70::qpn2_col_from_lane(lane);
        const uint8_t* gate = raw_row(e, row);
        const uint8_t* up = raw_row(e, I + row);
        const uint8_t gate_base = *std::min_element(gate, gate + G);
        const uint8_t up_base = *std::min_element(up, up + G);
        tile[2 * lane] = gate_base;
        tile[2 * lane + 1] = up_base;
        for (int c = 0; c < chunks; ++c) {
          uint32_t l0 = 0, l1 = 0, h = 0;
          for (int j = 0; j < 8; ++j) {
            const uint32_t dg = gate[c * 8 + j] - gate_base;
            const uint32_t du = up[c * 8 + j] - up_base;
            uint32_t& l = (j < 4) ? l0 : l1;
            l |= (dg & 15u) << (4 * (j & 3)) | (du & 15u) << (4 * (j & 3) + 16);
            h |= (dg >> 4) << (2 * j) | (du >> 4) << (2 * j + 16);
          }
          words[(c * 3 + 0) * 32 + lane] = l0;
          words[(c * 3 + 1) * 32 + lane] = l1;
          words[(c * 3 + 2) * 32 + lane] = h;
        }
      }
    }
  }
  return out;
}

// Card layout of the W2 VEC4 decode planes, see skinny_moe_nvfp4_s6.cuh.
inline std::vector<uint8_t> build_w2_planes(const std::vector<uint8_t>& rows, int E, int H,
                                     int G) {
  using onecat::sm70::nvfp4_moe_detail::s6_w2_tile_bytes;
  const int tiles = H / 32, chunks = G / 16;
  const size_t tile_bytes = s6_w2_tile_bytes(G);
  std::vector<uint8_t> out(static_cast<size_t>(E) * tiles * tile_bytes, 0);
  for (int e = 0; e < E; ++e) {
    for (int t = 0; t < tiles; ++t) {
      uint8_t* tile = out.data() + (static_cast<size_t>(e) * tiles + t) * tile_bytes;
      uint32_t* words = reinterpret_cast<uint32_t*>(tile + 32);
      for (int lane = 0; lane < 32; ++lane) {
        const uint8_t* row =
            rows.data() + (static_cast<size_t>(e) * H + t * 32 + lane) * G;
        const uint8_t base = *std::min_element(row, row + G);
        tile[lane] = base;
        for (int c = 0; c < chunks; ++c) {
          uint32_t l0 = 0, l1 = 0, h = 0;
          for (int k = 0; k < 8; ++k) {
            const uint32_t da = row[c * 16 + 2 * k] - base;
            const uint32_t db = row[c * 16 + 2 * k + 1] - base;
            uint32_t& l = (k < 4) ? l0 : l1;
            l |= (da & 15u) << (4 * (k & 3)) | (db & 15u) << (4 * (k & 3) + 16);
            h |= (da >> 4) << (2 * k) | (db >> 4) << (2 * k + 16);
          }
          words[(c * 3 + 0) * 32 + lane] = l0;
          words[(c * 3 + 1) * 32 + lane] = l1;
          words[(c * 3 + 2) * 32 + lane] = h;
        }
      }
    }
  }
  return out;
}

}  // namespace s6_host
