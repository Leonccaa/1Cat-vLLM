// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// First look of the 4-bit (QPN4) LM head for 9 to 64 rows (SM70), included in
// fp8_lm_head.cu.
//
// The head has to be read from memory once however many rows there are, and
// that is what up to four tiles of 8 rows wait for; with more of them the
// products do. So a block takes all rows, and the words of the head go by:
//   - A block has four tiles of 32 words at a time. Four warps share a tile, or
//   two of them when there
//     are so many rows that reading the states from shared memory would hold up
//     the products, and each takes every fourth piece of 32 inputs. A weight is
//     unpacked once and multiplied with all rows.
//   - Weights are on their way for two or four pieces before they are used,
//   from one pass over the
//     inputs into the next.
//   - The states lie in a ring of two chunks of 256 inputs in shared memory.
//   While a chunk is multiplied
//     every warp brings in its rows of the next one, one after another.
//   - A pass ends with the sums of the warps in shared memory, where the used
//   chunk was. A lane adds up
//     those of a row and of one of the block's four tiles, word by word, and
//     keeps the best four words of the row and of all tiles that come at this
//     place. So a warp searches 32 lists at once.
// 80 blocks fill the 320 places of the older kernels, so the second look stays
// as it is.

constexpr int kRowsBlocks = 80;  // one an SM
constexpr int kRowsTiles = 4;    // of a block at a time
constexpr int kRowsShare = 4;    // warps of a tile
constexpr int kRowsPieces = 32;  // of 8 inputs, a chunk
static_assert(kRowsBlocks * kRowsTiles == kQpn8LmGridX);

template <int RT, bool kTop2>
struct RowsShape {
  static constexpr int kRows = RT * 8, kKept = kTop2 ? 4 : 1;
  static constexpr int T = RT <= 5 ? 1 : 2;  // tiles of a warp
  static constexpr int kWarps = kRowsTiles / T * kRowsShare;
  static constexpr int kSteps =
      8 / kRowsShare;  // pieces of 32 inputs, a warp and chunk
  static constexpr int kAhead =
      RT == 3 || RT == 4 ? 4 : 2;  // of them between load and use
  // Row tiles that are searched at once, and the warps that share the 32 words
  // of one of them. Each has lists of its own.
  static constexpr int kRound = RT < 4 ? RT : RT == 4 ? 4 : 3;
  static constexpr int kParts = RT == 2 ? 8 : RT <= 5 ? 4 : 2;
  static constexpr int kChunkVecs = kRowsPieces * kRows;
  struct Smem {
    uint4 chunk[2]
               [kChunkVecs];  // the second one and what follows: also the sums
    static constexpr int kSums = kRound * kRowsShare * 32 * 32,
                         kIn = kChunkVecs * 4;
    float more[kSums > kIn ? kSums - kIn : 1];
    float v[kParts][kKept][kRowsTiles][kRows];
    int32_t id[kParts][kKept][kRowsTiles][kRows];
  };
  static_assert(kRound * kParts <= kWarps && sizeof(Smem) <= 96 * 1024 + 16);
};

template <int RT, bool kTop2>
__global__ __launch_bounds__(
    RowsShape<RT, kTop2>::kWarps * 32,
    1) void lm_head_int4_rows_stage1_kernel(const uint4* __restrict__ codes,
                                            const half* __restrict__ group_scales,
                                            const uint4* __restrict__ input,
                                            int n, int valid_n, int m, int k,
                                            int vocab_offset) {
  using Shape = RowsShape<RT, kTop2>;
  constexpr int kRows = Shape::kRows, kAhead = Shape::kAhead,
                kSteps = Shape::kSteps;
  constexpr int kRound = Shape::kRound, kParts = Shape::kParts,
                kKept = Shape::kKept;
  constexpr int S = kRowsShare, T = Shape::T, kWarps = Shape::kWarps;
  constexpr int kLoads =
      (kRows + kWarps - 1) / kWarps;  // rows that a warp brings in
  constexpr float kNone = -3.402823466e+38f;
  constexpr int32_t kNoId = 0x7fffffff;
  extern __shared__ __align__(16) char s_all[];
  auto& smem = *reinterpret_cast<typename Shape::Smem*>(s_all);
  float* const sums = reinterpret_cast<float*>(smem.chunk[1]);

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31,
            warp = tid >> 5;
  const int s = warp % S, unit = warp / S * T;
  const int tiles = n >> 5, vecs = k >> 3, chunks = k >> 8,
            steps = chunks * kSteps;
  // Lanes hold rows (of a row tile) and columns (of a word tile) in this order.
  const int j8 = (lane & 3) + ((lane & 16) >> 2);
  const int col = ((lane >> 2) & 3) * 8 + j8;

  for (int e = tid; e < kParts * kKept * kRowsTiles * kRows; e += kWarps * 32) {
    smem.v[0][0][0][e] = kNone;
    smem.id[0][0][0][e] = kNoId;
  }

  // States in shared memory: [piece][row], the low bits of the row swizzled by
  // the piece, so that neither the store of a row nor the load of a column hits
  // a bank twice. Rows that are not there repeat the last.
  auto row_of = [&](int i) {
    const int r = warp + i * kWarps;
    return i == kLoads - 1 && r >= kRows ? r - kRows : r;
  };
  auto states = [&](int i, int chunk) {
    return __ldg(input + static_cast<size_t>(min(row_of(i), m - 1)) * vecs +
                 chunk * kRowsPieces + lane);
  };
  auto keep = [&](int i, int slot, uint4 v) {
    const int r = row_of(i);
    smem.chunk[slot][lane * kRows + (r & ~7) + ((r ^ lane) & 7)] = v;
  };
  {
    uint4 now[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) now[i] = states(i, 0);
#pragma unroll
    for (int i = 0; i < kLoads; ++i) keep(i, 0, now[i]);
  }

  uint4 q[kAhead][T];
  half sc[kAhead][T];
  int tile = static_cast<int>(blockIdx.x) + kRowsBlocks * unit;
  // Weights of a piece of 32 inputs, counted from the start of this pass; past
  // its end, those of the next.
  auto fetch = [&](int slot, int step) {
    int first_tile = tile;
    if (step >= steps) {
      step -= steps;
      first_tile += kQpn8LmGridX;
    }
    if (first_tile >= tiles) return;
    const int piece = step * S + s;
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int own = min(first_tile + t * kRowsBlocks,
                          tiles - 1);  // past the end: anything
      q[slot][t] = __ldcs(
          codes + (static_cast<size_t>(own) * (k >> 5) + piece) * 32 + lane);
      sc[slot][t] = __ldcs(group_scales + static_cast<size_t>(piece >> 1) * n +
                           own * 32 + col);
    }
  };
#pragma unroll
  for (int p = 0; p < kAhead; ++p) fetch(p, p);
  __syncthreads();

  // There is an even number of chunks, so chunk c is in half c & 1 of the ring
  // in every pass, and at the end of a pass the first one lies ready for the
  // next.
#pragma unroll 1
  for (; tile - kRowsBlocks * unit < tiles; tile += kQpn8LmGridX) {
    const bool real = tile < tiles;
    MmaAcc8 acc[T][RT];
#pragma unroll
    for (int g = 0; g < T * RT; ++g) acc[g / RT][g % RT].zero();
    constexpr int kChunks =
        kAhead > kSteps ? kAhead / kSteps : 1;  // of an iteration
#pragma unroll 1
    for (int c0 = 0; c0 < chunks; c0 += kChunks) {
#pragma unroll
      for (int in = 0; in < kChunks; ++in) {
        const int c = c0 + in;
        // Rows of the next chunk: one is on its way while a few of the chunk's
        // 8 words are multiplied.
        const int then = c + 1 < chunks ? c + 1 : 0;
        uint4 come;
        auto bring = [&](int word) {
          constexpr int kEvery = 8 / kLoads;
          const int i = word / kEvery;
          if (word % kEvery != 0 || i > kLoads) return;
          if (i > 0) keep(i - 1, then & 1, come);
          if (i < kLoads) come = states(i, then);
        };
        const uint4* const at = smem.chunk[c & 1];
        if (real) {
#pragma unroll
          for (int p = 0; p < kSteps; ++p) {
            const int slot = (in * kSteps + p) % kAhead;
            uint32_t word[T][4];
            half2 by[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
              word[t][0] = q[slot][t].x;
              word[t][1] = q[slot][t].y;
              word[t][2] = q[slot][t].z;
              word[t][3] = q[slot][t].w;
              by[t] = __halves2half2(sc[slot][t], sc[slot][t]);
            }
            fetch(slot, c * kSteps + p + kAhead);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint32_t b[T][4];
#pragma unroll
              for (int t = 0; t < T; ++t) {
                half2 w[4];
                int4x8_to_half2x4_fast(word[t][j], w);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                  w[i] = __hmul2(w[i], by[t]);
                  b[t][i] = *reinterpret_cast<const uint32_t*>(&w[i]);
                }
              }
              bring(p * 4 + j);
              const int piece = (p * S + s) * 4 + j;
              const uint4* const from = at + piece * kRows + (j8 ^ (piece & 7));
              constexpr int kGroup = RT == 8             ? 1
                                     : RT == 5 && !kTop2 ? 3
                                     : RT > 4
                                         ? 2
                                         : RT;  // row tiles loaded at a time
#pragma unroll
              for (int g0 = 0; g0 < RT; g0 += kGroup) {
                uint4 v[kGroup];
#pragma unroll
                for (int g = 0; g < kGroup; ++g) {
                  if (g0 + g < RT) v[g] = from[(g0 + g) * 8];
                }
#pragma unroll
                for (int g = 0; g < kGroup; ++g) {
#pragma unroll
                  for (int t = 0; t < T; ++t) {
                    if (g0 + g < RT)
                      acc[t][g0 + g].mma(v[g].x, v[g].y, b[t][0], b[t][1]);
                  }
                }
#pragma unroll
                for (int g = 0; g < kGroup; ++g) {
#pragma unroll
                  for (int t = 0; t < T; ++t) {
                    if (g0 + g < RT)
                      acc[t][g0 + g].mma(v[g].z, v[g].w, b[t][2], b[t][3]);
                  }
                }
              }
            }
          }
        } else {
#pragma unroll
          for (int word = 0; word < 8; ++word) bring(word);
        }
        bring(8);
        __syncthreads();
      }
    }

    // Sums in shared memory: [row tile of the round][share][word][tile, row],
    // the last one turned by the word, so that the lanes of a store and those
    // of a load are in 32 different banks.
#pragma unroll
    for (int g0 = 0; g0 < RT; g0 += kRound) {
      if (g0 > 0) __syncthreads();
      if (real) {
        const int row = ((lane & 16) >> 2) + (lane & 1),
                  word = ((lane >> 2) & 3) * 8 + (lane & 2);
#pragma unroll
        for (int gt = 0; gt < kRound * T; ++gt) {
          const int g = gt / T, t = gt % T;
          if (g0 + g >= RT) break;
          float* const to = sums + (g * S + s) * 1024 + word * 32;
          const int turn = (unit + t) * 8 + row + word;
          const MmaAcc8& a = acc[t][g0 + g];
          to[turn & 31] = a.v0;
          to[32 + ((turn + 1) & 31)] = a.v1;
          to[(turn + 2) & 31] = a.v2;
          to[32 + ((turn + 3) & 31)] = a.v3;
          to[128 + ((turn + 4) & 31)] = a.v4;
          to[160 + ((turn + 5) & 31)] = a.v5;
          to[128 + ((turn + 6) & 31)] = a.v6;
          to[160 + ((turn + 7) & 31)] = a.v7;
        }
      }
      __syncthreads();
      const int g = warp / kParts, part = warp % kParts,
                row = (g0 + g) * 8 + (lane & 7);
      if (g < kRound && g0 + g < RT) {
        constexpr int kWords = 32 / kParts;
        const int at = lane >> 3;  // the lane's tile
        const int first = (tile + kRowsBlocks * (at - unit)) * 32;
        const bool there = first < n && row < m;
        float bv[kKept];
        int32_t bi[kKept];
#pragma unroll
        for (int b = 0; b < kKept; ++b) {
          bv[b] = smem.v[part][b][at][row];
          bi[b] = smem.id[part][b][at][row];
        }
        const float* const from = sums + g * S * 1024;
#pragma unroll 1
        for (int w0 = part * kWords; w0 < (part + 1) * kWords; w0 += 4) {
          float sum[4];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const float* const p =
                from + (w0 + w) * 32 + ((lane + w0 + w) & 31);
            sum[w] = (p[0] + p[1024]) + (p[2048] + p[3072]);
          }
          // Words come in rising order: of equal ones the first stays ahead.
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const int word = first + w0 + w;
            float v = there && word < valid_n ? sum[w] : kNone;
            int32_t id = vocab_offset + word;
#pragma unroll
            for (int b = 0; b < kKept; ++b) {
              const bool up = v > bv[b];
              const float down_v = up ? bv[b] : v;
              const int32_t down_id = up ? bi[b] : id;
              bv[b] = up ? v : bv[b];
              bi[b] = up ? id : bi[b];
              v = down_v;
              id = down_id;
            }
          }
        }
#pragma unroll
        for (int b = 0; b < kKept; ++b) {
          smem.v[part][b][at][row] = bv[b];
          smem.id[part][b][at][row] = bi[b];
        }
      }
    }
    __syncthreads();
  }

  for (int e = tid; e < kRowsTiles * kRows; e += kWarps * 32) {
    const int u = e / kRows, row = e % kRows;
    const int place = static_cast<int>(blockIdx.x) + kRowsBlocks * u;
    if (row >= m) continue;
    float bv[4];
    int32_t bi[4];
#pragma unroll
    for (int b = 0; b < kKept; ++b) {
      bv[b] = smem.v[0][b][u][row];
      bi[b] = smem.id[0][b][u][row];
    }
#pragma unroll
    for (int part = 1; part < kParts; ++part) {
#pragma unroll
      for (int b = 0; b < kKept; ++b) {
        const float v = smem.v[part][b][u][row];
        const int32_t id = smem.id[part][b][u][row];
        if constexpr (kTop2) {
          lm_insert_top4(v, id, bv[0], bi[0], bv[1], bi[1], bv[2], bi[2], bv[3],
                         bi[3]);
        } else if (v > bv[0] || (v == bv[0] && id < bi[0])) {
          bv[0] = v;
          bi[0] = id;
        }
      }
    }
    g_qpn8_lm_part_val[place][row] = bv[0];
    g_qpn8_lm_part_id[place][row] = bi[0];
    if constexpr (kTop2) {
      g_qpn8_lm_part_val2[place][row] = bv[1];
      g_qpn8_lm_part_id2[place][row] = bi[1];
      g_qpn4_lm_part_val3[place][row] = bv[2];
      g_qpn4_lm_part_id3[place][row] = bi[2];
      g_qpn4_lm_part_val4[place][row] = bv[3];
      g_qpn4_lm_part_id4[place][row] = bi[3];
    }
  }
}

inline bool rows_stage1_takes(int m, int n, int k, const half* input) {
  return m >= 9 && m <= 64 && (k % 512) == 0 && k >= 1024 && (n % 32) == 0 &&
         n >= 32 * kQpn8LmGridX &&
         (reinterpret_cast<uintptr_t>(input) & 15u) == 0u;
}

template <int RT, bool kTop2>
OnecatStatus launch_rows_stage1_of(const uint8_t* codes, const half* scales,
                                   const half* input, int n, int valid_n, int m,
                                   int k, int vocab_offset,
                                   cudaStream_t stream) {
  constexpr auto kernel = lm_head_int4_rows_stage1_kernel<RT, kTop2>;
  constexpr size_t kSmem = sizeof(typename RowsShape<RT, kTop2>::Smem);
  // The driver gives a block more than 48 KB of shared memory once the kernel
  // says so, on each GPU.
  static std::atomic<uint32_t> told{0u};
  int device = -1;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess &&
      (device >= 32 ||
       !((told.load(std::memory_order_relaxed) >> device) & 1u))) {
    err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (err == cudaSuccess && device < 32)
      told.fetch_or(1u << device, std::memory_order_relaxed);
  }
  if (err != cudaSuccess)
    return onecat::detail::check_cuda(err, "launch_rows_stage1");
  kernel<<<kRowsBlocks, RowsShape<RT, kTop2>::kWarps * 32, kSmem, stream>>>(
      reinterpret_cast<const uint4*>(codes), scales,
      reinterpret_cast<const uint4*>(input), n, valid_n, m, k, vocab_offset);
  return check_kernel_launch("lm_head_int4_rows_stage1_kernel");
}

template <bool kTop2>
OnecatStatus launch_rows_stage1(const uint8_t* codes, const half* scales,
                                const half* input, int n, int valid_n, int m,
                                int k, int vocab_offset, cudaStream_t stream) {
  constexpr OnecatStatus (*kLaunch[])(const uint8_t*, const half*, const half*,
                                      int, int, int, int, int, cudaStream_t) = {
      launch_rows_stage1_of<2, kTop2>, launch_rows_stage1_of<3, kTop2>,
      launch_rows_stage1_of<4, kTop2>, launch_rows_stage1_of<5, kTop2>,
      launch_rows_stage1_of<6, kTop2>, launch_rows_stage1_of<7, kTop2>,
      launch_rows_stage1_of<8, kTop2>};
  return kLaunch[((m + 7) >> 3) - 2](codes, scales, input, n, valid_n, m, k,
                                     vocab_offset, stream);
}
