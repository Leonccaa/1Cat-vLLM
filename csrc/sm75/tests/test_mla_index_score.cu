// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — contract test of `onecat_attn_mla_index_score_int8_dcp` (SM75).
//
// Runs the entry point on the device it finds and compares every cell of the score buffer (and of
// `out_blk_max_fp16`) with a host reference of the contract:
//   * Mode A and Mode B, 32, 8 and 4 heads, ratios 1 and 2, flat, all-gathered and packed Q/W
//     layouts, DCP sharding (owned blocks, physical = virtual >> shift), the dummy block, several
//     sequences, rows with a negative sequence or position, decode steps of 1 to 4 rows of one
//     sequence, more rows than the grid has CTA rows, score_stride that is not a multiple of the
//     128-column tile or of 8, Mode B pages that are not a power of two and more candidates per
//     CTA than one compaction pass takes, INT8 code -128 and negative scales, an unmapped block
//     table entry;
//   * Mode A writes the owned logical blocks of every sequence into `out_owned_lb` and
//     `out_owned_counts`;
//   * invalid descriptors are refused;
//   * cells the kernel must not write keep their poison, cells nothing is visible in hold -inf,
//     visible cells agree with the reference within FP16 rounding plus the FP32 accumulation error
//     (the reference sums in double over the same FP16 key values);
//   * `out_blk_max_fp16` is the max of its 8 cells, +inf for the newest 8-key block of a row;
//   * Mode A with the owned-block lists of an earlier pass (flag 0x10) gives the same bits.
// An argument restricts the run to the case of exactly that name ("args" for the invalid
// descriptors, "grid" for the decode grid, "dequant" for the code conversion, "writer" for the key cache
// layout).
// STRICT HYGIENE: no Torch, no getenv.

#include "mla_index_score_ref.hpp"

#include "kernels/common/sm75_mma.cuh"

#include <cstring>
#include <numeric>
#include <random>
#include <string>

namespace {

using mla_ref::kDim;

int g_failures = 0;

#define EXPECT(cond, ...)                                          \
  do {                                                             \
    if (!(cond)) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);  \
      std::fprintf(stderr, __VA_ARGS__);                           \
      std::fprintf(stderr, "\n");                                  \
      ++g_failures;                                                \
    }                                                              \
  } while (0)

#define MUST_OK(expr)                                                                  \
  do {                                                                                 \
    const OnecatStatus st_ = (expr);                                                   \
    if (st_ != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__, __LINE__, #expr, \
                   static_cast<int>(st_), onecat_last_error());                        \
      ++g_failures;                                                                    \
      return;                                                                          \
    }                                                                                  \
  } while (0)

constexpr uint16_t kPoison = 0x7E7E;
constexpr uint16_t kNegInf = 0xFC00;

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  DevBuf() = default;
  DevBuf(OnecatSession s, size_t bytes) : sess(s) {
    if (onecat_vram_alloc(sess, std::max<size_t>(bytes, 16), &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", bytes, onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(DevBuf&& o) noexcept : sess(o.sess), ptr(o.ptr) { o.ptr = nullptr; }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
DevBuf upload(const Ctx& c, const std::vector<T>& v) {
  DevBuf b(c.sess, v.size() * sizeof(T));
  if (onecat_memcpy_h2d_async(b.ptr, v.data(), v.size() * sizeof(T), c.stream) != ONECAT_OK ||
      onecat_stream_sync(c.stream) != ONECAT_OK) {
    std::fprintf(stderr, "h2d failed: %s\n", onecat_last_error());
    std::exit(2);
  }
  return b;
}

template <typename T>
std::vector<T> download(const Ctx& c, const DevBuf& b, size_t count) {
  std::vector<T> out(count);
  if (onecat_memcpy_d2h_async(out.data(), b.ptr, count * sizeof(T), c.stream) != ONECAT_OK ||
      onecat_stream_sync(c.stream) != ONECAT_OK) {
    std::fprintf(stderr, "d2h failed: %s\n", onecat_last_error());
    std::exit(2);
  }
  return out;
}

struct Spec {
  const char* name;
  bool mode_b;
  int heads, ratio, page, dcp_size, dcp_rank, q_layout;  // q_layout: 0 flat, 1 all-gathered, 2 packed
  bool emit_bm;
  std::vector<int> lens;  // tokens per sequence, multiples of page * ratio
  int stride_delta;       // Mode A: score_stride = max_pools + delta; Mode B: num_cand * 8 + delta
  int num_cand;           // Mode B candidate blocks per row
  int decode_rows;        // > 0: only the last `decode_rows` positions of sequence 0 (a decode step)
  bool dummy;             // one table entry is the dummy block (mapped to physical block 0)
  uint64_t seed;
  bool hole = false;  // the second block of sequence 0 is unmapped (-1)
};

enum class Kind : uint8_t { kUntouched, kNegInf, kScore };

struct Cell {
  Kind kind = Kind::kUntouched;
  int gcol = -1;  // compressed key of a scored cell
  float ref = 0.0f;
  float mag = 0.0f;
};

struct Problem {
  Spec spec;
  int block_size, max_blocks, max_pools, score_stride, num_rows, shift, mask;
  int virtual_dummy = -1, phys_dummy = -1;
  std::vector<int32_t> block_table, row_seq, row_pos, cand;
  std::vector<int8_t> codes;
  std::vector<float> scales;
  std::vector<__half> q;   // canonical [row][head][128]
  std::vector<float> w;    // canonical [row][head]
  std::vector<float> key;  // dequantised [phys_row][128]
  std::vector<std::vector<int>> owned;  // per sequence: owned logical blocks in order
  int vis(int r) const {
    return (row_seq[r] >= 0 && row_pos[r] >= 0) ? (row_pos[r] + 1) / spec.ratio : 0;
  }
  // Physical block a rank reads for logical block `lb`, -1 when another rank owns it.
  int phys_block(int seq, int lb) const {
    const int vb = block_table[static_cast<size_t>(seq) * max_blocks + lb];
    if (vb < 0) return -1;
    if (vb == virtual_dummy) return phys_dummy;
    return ((vb & mask) == spec.dcp_rank) ? (vb >> shift) : -1;
  }
};

Problem make_problem(const Spec& spec) {
  std::mt19937_64 rng(spec.seed);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  Problem p;
  p.spec = spec;
  p.block_size = spec.page * spec.ratio;
  const int num_seqs = static_cast<int>(spec.lens.size());
  p.shift = 0;
  while ((1 << p.shift) < spec.dcp_size) ++p.shift;
  p.mask = spec.dcp_size - 1;
  std::vector<int> nb;
  int total_blocks = 0;
  p.max_blocks = 0;
  for (int len : spec.lens) {
    nb.push_back(len / p.block_size);
    total_blocks += nb.back();
    p.max_blocks = std::max(p.max_blocks, nb.back());
  }
  p.max_pools = p.max_blocks * spec.page;
  p.score_stride = spec.mode_b ? spec.num_cand * 8 + spec.stride_delta : p.max_pools + spec.stride_delta;

  // Virtual block ids: a permutation; a rank owns the ones with (id & mask) == rank.
  std::vector<int32_t> ids(total_blocks + 5);
  std::iota(ids.begin(), ids.end(), 0);
  std::shuffle(ids.begin(), ids.end(), rng);
  p.block_table.assign(static_cast<size_t>(num_seqs) * p.max_blocks, -1);
  int next = 0, max_id = 0;
  for (int s = 0; s < num_seqs; ++s) {
    for (int lb = 0; lb < nb[s]; ++lb) {
      const int vb = ids[next++];
      p.block_table[static_cast<size_t>(s) * p.max_blocks + lb] = vb;
      max_id = std::max(max_id, vb);
    }
  }
  if (spec.dummy) {
    // The last block of sequence 0 is the dummy: Mode A never owns it, Mode B reads physical
    // block 0 for it on every rank.
    p.virtual_dummy = total_blocks + 5;
    p.phys_dummy = 0;
    p.block_table[static_cast<size_t>(nb[0] - 1)] = p.virtual_dummy;
  }
  if (spec.hole) p.block_table[1] = -1;
  p.owned.assign(num_seqs, {});
  for (int s = 0; s < num_seqs; ++s) {
    for (int lb = 0; lb < nb[s]; ++lb) {
      const int vb = p.block_table[static_cast<size_t>(s) * p.max_blocks + lb];
      if (vb >= 0 && vb != p.virtual_dummy && (vb & p.mask) == spec.dcp_rank) p.owned[s].push_back(lb);
    }
  }

  // Keys of every physical row: INT8 codes over the whole range (also -128) with per-64 scales;
  // one group in 30 has a scale below the range the fast dequantisation covers, one in 8 a
  // negative scale.
  const size_t phys_rows = static_cast<size_t>((max_id >> p.shift) + 1) * spec.page;
  p.codes.resize(phys_rows * kDim);
  p.scales.resize(phys_rows * 2);
  std::uniform_int_distribution<int> code_dist(-128, 127);
  std::uniform_real_distribution<float> log_scale(-3.0f, -1.3f);
  for (auto& c : p.codes) c = static_cast<int8_t>(code_dist(rng));
  for (size_t i = 0; i < p.scales.size(); ++i) {
    const float magnitude = (rng() % 30 == 0) ? 2e-5f : std::pow(10.0f, log_scale(rng));
    p.scales[i] = (rng() % 8 == 0) ? -magnitude : magnitude;
  }
  p.key.resize(phys_rows * kDim);
  for (size_t r = 0; r < phys_rows; ++r) {
    mla_ref::dequant_row(&p.codes[r * kDim], &p.scales[r * 2], &p.key[r * kDim]);
  }

  // Rows: the tail of every sequence, a few random and early positions, rows that must not
  // count (negative sequence / position), padded to a multiple of 4.
  auto add = [&](int s, int pos) {
    p.row_seq.push_back(s);
    p.row_pos.push_back(pos);
  };
  if (spec.decode_rows > 0) {
    for (int i = 0; i < spec.decode_rows; ++i) add(0, spec.lens[0] - spec.decode_rows + i);
  } else {
    for (int s = 0; s < num_seqs; ++s) {
      const int len = spec.lens[s];
      add(s, 0);
      add(s, len / 2);
      for (int i = 0; i < 6; ++i) add(s, len - 6 + i);
      for (int i = 0; i < 3; ++i) add(s, static_cast<int>(rng() % len));
    }
    add(-1, 5);
    add(-1, spec.lens[0] - 1);
    add(0, -1);
    add(num_seqs - 1, spec.lens.back() - 1);
    add(0, spec.lens[0] / 3);
    while (p.row_seq.size() % 4 != 0) add(-1, 0);
  }
  p.num_rows = static_cast<int>(p.row_seq.size());

  p.q.resize(static_cast<size_t>(p.num_rows) * spec.heads * kDim);
  for (auto& v : p.q) v = __float2half_rn(gauss(rng));
  p.w.resize(static_cast<size_t>(p.num_rows) * spec.heads);
  for (auto& v : p.w) v = 0.1f * gauss(rng);

  if (spec.mode_b) {
    p.cand.assign(static_cast<size_t>(p.num_rows) * spec.num_cand, -1);
    const int blocks8 = p.max_pools / 8;
    for (int r = 0; r < p.num_rows; ++r) {
      const int visible_blocks = std::max(1, p.vis(r) / 8);
      for (int i = 0; i < spec.num_cand; ++i) {
        const uint64_t pick = rng() % 10;
        const int cb = (pick < 6) ? static_cast<int>(rng() % visible_blocks)
                                  : ((pick < 8) ? static_cast<int>(rng() % blocks8) : -1);
        p.cand[static_cast<size_t>(r) * spec.num_cand + i] = cb;
      }
    }
  }
  return p;
}

// The Q and W buffers in the layout of the descriptor. Layout 2 is one buffer holding, per rank
// block, the Q rows followed by the weights.
struct QwBuffers {
  std::vector<__half> q_halves;
  std::vector<float> w_floats;
  bool shared = false;  // layout 2: one allocation, W behind Q
};

QwBuffers pack_qw(const Problem& p) {
  const Spec& s = p.spec;
  QwBuffers out;
  const int local_h = s.q_layout == 0 ? s.heads : s.heads / s.dcp_size;
  const int ranks = s.q_layout == 0 ? 1 : s.dcp_size;
  const size_t rows_local = static_cast<size_t>(p.num_rows) * local_h;
  auto canonical_q = [&](int row, int h) { return &p.q[(static_cast<size_t>(row) * s.heads + h) * kDim]; };
  auto canonical_w = [&](int row, int h) { return p.w[static_cast<size_t>(row) * s.heads + h]; };
  if (s.q_layout == 2) {
    out.shared = true;
    out.q_halves.assign(ranks * rows_local * (kDim + 2), __float2half_rn(0.0f));
    auto* wf = reinterpret_cast<float*>(out.q_halves.data());
    for (int rg = 0; rg < ranks; ++rg) {
      for (int row = 0; row < p.num_rows; ++row) {
        for (int lh = 0; lh < local_h; ++lh) {
          const int h = rg * local_h + lh;
          std::memcpy(&out.q_halves[rg * rows_local * (kDim + 2) + (static_cast<size_t>(row) * local_h + lh) * kDim],
                      canonical_q(row, h), kDim * sizeof(__half));
          wf[rg * rows_local * (kDim / 2 + 1) + rows_local * (kDim / 2) + static_cast<size_t>(row) * local_h + lh] =
              canonical_w(row, h);
        }
      }
    }
    return out;
  }
  out.q_halves.resize(ranks * rows_local * kDim);
  out.w_floats.resize(ranks * rows_local);
  for (int rg = 0; rg < ranks; ++rg) {
    for (int row = 0; row < p.num_rows; ++row) {
      for (int lh = 0; lh < local_h; ++lh) {
        const int h = rg * local_h + lh;
        std::memcpy(&out.q_halves[(rg * rows_local + static_cast<size_t>(row) * local_h + lh) * kDim],
                    canonical_q(row, h), kDim * sizeof(__half));
        out.w_floats[rg * rows_local + static_cast<size_t>(row) * local_h + lh] = canonical_w(row, h);
      }
    }
  }
  return out;
}

// Q of one row as floats [heads][128].
std::vector<float> row_q_floats(const Problem& p, int row) {
  const size_t count = static_cast<size_t>(p.spec.heads) * kDim;
  std::vector<float> qf(count);
  for (size_t i = 0; i < count; ++i) qf[i] = __half2float(p.q[static_cast<size_t>(row) * count + i]);
  return qf;
}

void score_cell(const Problem& p, const std::vector<float>& qf, int row, int phys_row, Cell* cell) {
  double mag = 0.0;
  const double v = mla_ref::score_key(qf.data(), &p.w[static_cast<size_t>(row) * p.spec.heads], p.spec.heads,
                                      &p.key[static_cast<size_t>(phys_row) * kDim], &mag);
  cell->kind = Kind::kScore;
  cell->ref = static_cast<float>(v);
  cell->mag = static_cast<float>(mag);
}

// Expected state of every cell of the score buffer, Mode A.
std::vector<Cell> expect_mode_a(const Problem& p) {
  const Spec& s = p.spec;
  std::vector<Cell> cells(static_cast<size_t>(p.num_rows) * p.score_stride);
  mla_ref::parallel_for(p.num_rows, 12, [&](int r) {
    const int seq = p.row_seq[r], vis = p.vis(r);
    const int ocnt = seq >= 0 ? static_cast<int>(p.owned[seq].size()) : 0;
    const int total_local = std::min(ocnt * s.page, p.score_stride);
    const std::vector<float> qf = row_q_floats(p, r);
    for (int c = 0; c < p.score_stride; ++c) {
      Cell& cell = cells[static_cast<size_t>(r) * p.score_stride + c];
      const int col0 = (c / 128) * 128;
      const int next_valid = std::max(0, std::min(128, total_local - col0));
      if (next_valid <= 0) continue;  // stays untouched
      cell.kind = Kind::kNegInf;
      if (c - col0 >= next_valid) continue;
      const int lb = p.owned[seq][c / s.page];
      const int gcol = lb * s.page + c % s.page;
      if (gcol >= vis) continue;
      score_cell(p, qf, r, p.phys_block(seq, lb) * s.page + c % s.page, &cell);
      cell.gcol = gcol;
    }
  });
  return cells;
}

// Mode B: candidate slot i of a row owns the columns 8 i .. 8 i + 7; the buffer is filled with
// -inf first.
std::vector<Cell> expect_mode_b(const Problem& p) {
  const Spec& s = p.spec;
  std::vector<Cell> cells(static_cast<size_t>(p.num_rows) * p.score_stride);
  mla_ref::parallel_for(p.num_rows, 12, [&](int r) {
    const int seq = p.row_seq[r], vis = p.vis(r);
    const std::vector<float> qf = row_q_floats(p, r);
    for (int i = 0; i < s.num_cand; ++i) {
      for (int off = 0; off < 8; ++off) {
        const int col = i * 8 + off;
        if (col >= p.score_stride) continue;
        Cell& cell = cells[static_cast<size_t>(r) * p.score_stride + col];
        cell.kind = Kind::kNegInf;
        const int cb = p.cand[static_cast<size_t>(r) * s.num_cand + i];
        if (seq < 0 || vis <= 0 || cb < 0 || cb * 8 >= vis) continue;
        const int pb = p.phys_block(seq, (cb * 8) / s.page);
        if (pb < 0) continue;
        const int gcol = cb * 8 + off;
        if (gcol >= vis) continue;
        score_cell(p, qf, r, pb * s.page + gcol % s.page, &cell);
        cell.gcol = gcol;
      }
    }
  });
  return cells;
}

double half_ulp(double v) {
  int exponent = 0;
  std::frexp(std::fabs(v), &exponent);
  return std::ldexp(1.0, std::max(exponent - 11, -24));
}

// Compares a score buffer with the expected cells; returns the number of mismatches and counts
// the exact-reference cells.
size_t compare_scores(const char* name, const Problem& p, const std::vector<Cell>& cells,
                      const std::vector<uint16_t>& got, double* worst_rel) {
  size_t bad = 0, scored = 0;
  *worst_rel = 0.0;
  for (int r = 0; r < p.num_rows; ++r) {
    for (int c = 0; c < p.score_stride; ++c) {
      const size_t at = static_cast<size_t>(r) * p.score_stride + c;
      const Cell& cell = cells[at];
      const uint16_t bits = got[at];
      bool ok = true;
      if (cell.kind == Kind::kUntouched) {
        ok = (bits == kPoison);
      } else if (cell.kind == Kind::kNegInf) {
        ok = (bits == kNegInf);
      } else {
        ++scored;
        __half h;
        std::memcpy(&h, &bits, 2);
        const double dev = __half2float(h);
        // FP16 rounding of the result plus the FP32 accumulation error of 128 products per head.
        const double tol = 0.51 * half_ulp(cell.ref) + 3e-7 * cell.mag + 1e-7;
        ok = std::isfinite(dev) && std::fabs(dev - cell.ref) <= tol;
        *worst_rel = std::max(*worst_rel, std::fabs(dev - cell.ref) / std::max<double>(cell.mag, 1e-30));
      }
      if (!ok && ++bad <= 5) {
        std::fprintf(stderr, "  %s: row %d col %d kind %d dev bits 0x%04x ref %.6g mag %.6g\n", name, r, c,
                     static_cast<int>(cell.kind), bits, cell.ref, cell.mag);
      }
    }
  }
  EXPECT(scored > 0, "%s: no visible cell scored, the case tests nothing", name);
  return bad;
}

// Expected out_blk_max_fp16 from the device scores: the max of the 8 cells of a block (cells past
// the stride count as -inf) where the 128-column tile was touched, +inf where a scored cell holds
// a key of the row's newest 8-key block; the poison elsewhere.
size_t compare_blk_max(const char* name, const Problem& p, const std::vector<Cell>& cells,
                       const std::vector<uint16_t>& scores, const std::vector<uint16_t>& got) {
  const int blocks = p.score_stride >> 3;
  size_t bad = 0;
  for (int r = 0; r < p.num_rows; ++r) {
    const int newest = (p.vis(r) - 1) >> 3;
    for (int b = 0; b < blocks; ++b) {
      const int col0 = (b * 8 / 128) * 128;
      const bool touched = cells[static_cast<size_t>(r) * p.score_stride + col0].kind != Kind::kUntouched;
      uint16_t want = kPoison;
      if (touched) {
        float best = -INFINITY;
        bool pinned = false;
        for (int k = 0; k < 8; ++k) {
          const int c = b * 8 + k;
          if (c >= p.score_stride) continue;
          const Cell& cell = cells[static_cast<size_t>(r) * p.score_stride + c];
          pinned = pinned || (cell.kind == Kind::kScore && (cell.gcol >> 3) == newest);
          __half h;
          std::memcpy(&h, &scores[static_cast<size_t>(r) * p.score_stride + c], 2);
          best = std::max(best, __half2float(h));
        }
        const __half hb = pinned                 ? __ushort_as_half(0x7C00u)
                          : std::isfinite(best) ? __float2half_rn(best)
                                                : __ushort_as_half(kNegInf);
        std::memcpy(&want, &hb, 2);
      }
      const uint16_t have = got[static_cast<size_t>(r) * blocks + b];
      if (have != want && ++bad <= 5) {
        std::fprintf(stderr, "  %s blk_max: row %d block %d have 0x%04x want 0x%04x\n", name, r, b, have, want);
      }
    }
  }
  return bad;
}

void run_spec(const Ctx& c, const Spec& spec) {
  const Problem p = make_problem(spec);
  const QwBuffers qw = pack_qw(p);
  DevBuf d_q = upload(c, qw.q_halves);
  DevBuf d_w = qw.shared ? DevBuf() : upload(c, qw.w_floats);
  DevBuf d_codes = upload(c, p.codes), d_scales = upload(c, p.scales);
  std::vector<int32_t> guarded(p.block_table.begin(), p.block_table.begin() + p.max_blocks);
  guarded.insert(guarded.end(), p.block_table.begin(), p.block_table.end());
  DevBuf d_bt = upload(c, guarded), d_seq = upload(c, p.row_seq), d_pos = upload(c, p.row_pos);
  DevBuf d_cand = spec.mode_b ? upload(c, p.cand) : DevBuf();
  const size_t cells = static_cast<size_t>(p.num_rows) * p.score_stride;
  const size_t blk_cells = static_cast<size_t>(p.num_rows) * (p.score_stride >> 3);
  const std::vector<uint16_t> poison(cells, kPoison), blk_poison(blk_cells, kPoison);
  DevBuf d_out = upload(c, poison), d_bm = upload(c, blk_poison);
  DevBuf d_lb(c.sess, std::max<size_t>(1, spec.lens.size() * p.max_blocks) * 4);
  DevBuf d_cnt(c.sess, spec.lens.size() * 4);
  const std::vector<int32_t> lb_poison(spec.lens.size() * p.max_blocks, -7), cnt_poison(spec.lens.size(), -7);
  MUST_OK(onecat_memcpy_h2d_async(d_lb.ptr, lb_poison.data(), lb_poison.size() * 4, c.stream));
  MUST_OK(onecat_memcpy_h2d_async(d_cnt.ptr, cnt_poison.data(), cnt_poison.size() * 4, c.stream));

  OnecatMlaIndexInt8Desc d{};
  d.q_idx_fp16 = d_q.ptr;
  d.k_idx_cache_i8 = d_codes.ptr;
  d.k_idx_scales_fp32 = static_cast<const float*>(d_scales.ptr);
  d.q_weights_fp32 = qw.shared ? static_cast<const float*>(d_q.ptr) : static_cast<const float*>(d_w.ptr);
  d.block_table = static_cast<const int32_t*>(d_bt.ptr) + p.max_blocks;
  d.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  d.positions = static_cast<const int32_t*>(d_pos.ptr);
  d.cand_blocks = spec.mode_b ? static_cast<const int32_t*>(d_cand.ptr) : nullptr;
  d.out_scores_fp16 = d_out.ptr;
  d.out_blk_max_fp16 = spec.emit_bm ? d_bm.ptr : nullptr;
  d.out_owned_lb = spec.mode_b ? nullptr : static_cast<int32_t*>(d_lb.ptr);
  d.out_owned_counts = spec.mode_b ? nullptr : static_cast<int32_t*>(d_cnt.ptr);
  d.num_seqs = static_cast<int32_t>(spec.lens.size());
  d.num_rows = p.num_rows;
  d.idx_heads = spec.heads;
  d.page_size_comp = spec.page;
  d.max_blocks_per_seq = p.max_blocks;
  d.max_owned_blocks = p.max_blocks;
  d.ratio = spec.ratio;
  d.max_comp_len = p.max_pools;
  d.score_stride = p.score_stride;
  d.num_cand_blocks = spec.mode_b ? spec.num_cand : 0;
  d.dcp_size = spec.dcp_size;
  d.dcp_rank = spec.dcp_rank;
  d.virtual_dummy_block = p.virtual_dummy;
  d.phys_dummy_block = p.phys_dummy;
  d.q_is_ag_layout = spec.q_layout;
  MUST_OK(onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));

  const std::vector<Cell> expected = spec.mode_b ? expect_mode_b(p) : expect_mode_a(p);
  const std::vector<uint16_t> got = download<uint16_t>(c, d_out, cells);
  double worst = 0.0;
  const size_t bad = compare_scores(spec.name, p, expected, got, &worst);
  EXPECT(bad == 0, "%s: %zu cells differ from the reference", spec.name, bad);
  size_t bm_bad = 0;
  if (spec.emit_bm) {
    bm_bad = compare_blk_max(spec.name, p, expected, got, download<uint16_t>(c, d_bm, blk_cells));
    EXPECT(bm_bad == 0, "%s: %zu out_blk_max cells differ", spec.name, bm_bad);
  }

  size_t lists_bad = 0;
  if (!spec.mode_b) {
    const std::vector<int32_t> lb = download<int32_t>(c, d_lb, lb_poison.size());
    const std::vector<int32_t> cnt = download<int32_t>(c, d_cnt, cnt_poison.size());
    for (size_t s = 0; s < spec.lens.size(); ++s) {
      const std::vector<int>& want = p.owned[s];
      lists_bad += cnt[s] != static_cast<int32_t>(want.size());
      for (size_t i = 0; i < want.size(); ++i) lists_bad += lb[s * p.max_blocks + i] != want[i];
    }
    EXPECT(lists_bad == 0, "%s: %zu entries of out_owned_lb / out_owned_counts differ", spec.name, lists_bad);
  }

  // Mode A with the owned-block lists of the first pass: same bits.
  size_t reuse_bad = 0;
  if (!spec.mode_b) {
    MUST_OK(onecat_memcpy_h2d_async(d_out.ptr, poison.data(), cells * 2, c.stream));
    d.q_is_ag_layout = spec.q_layout | 0x10;
    MUST_OK(onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
    reuse_bad = std::memcmp(got.data(), download<uint16_t>(c, d_out, cells).data(), cells * 2) != 0;
    EXPECT(reuse_bad == 0, "%s: reused owned-block lists change the scores", spec.name);
    const std::vector<int32_t> no_blocks(spec.lens.size(), 0);
    MUST_OK(onecat_memcpy_h2d_async(d_cnt.ptr, no_blocks.data(), no_blocks.size() * 4, c.stream));
    MUST_OK(onecat_memcpy_h2d_async(d_out.ptr, poison.data(), cells * 2, c.stream));
    MUST_OK(onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
    const bool kept = download<uint16_t>(c, d_out, cells) == poison;
    EXPECT(kept, "%s: flag 0x10 rebuilds the owned-block lists", spec.name);
    reuse_bad += !kept;
  }
  std::printf("[%s] %-34s rows %3d stride %5d | cells off %zu, blk_max off %zu, lists off %zu, reuse %s"
              " | worst |err|/mag %.2e\n",
              (bad == 0 && bm_bad == 0 && lists_bad == 0 && reuse_bad == 0) ? "ok" : "FAIL", spec.name, p.num_rows,
              p.score_stride, bad, bm_bad, lists_bad, reuse_bad == 0 ? "same" : "DIFF", worst);
}

// The grid of the Mode A scorer follows the row count: up to 64 rows (decode) one CTA column per
// 128-key tile (512 above 656 tiles), above 64 rows at most 640 columns. A row does not depend on
// the other rows, so the first `rows` rows of a 65-row batch must hold the same bytes whatever the
// grid. Checks 1, 2 and 64 rows against the 65-row run of one sequence (32 heads, ratio 1, 16-key
// pages, rows the tail of the sequence).
void run_decode_grid(const Ctx& c, int len) {
  constexpr int kHeads = 32, kRatio = 1, kPage = 16, kMaxRows = 65;
  constexpr int kBlockSize = kPage * kRatio;
  const int blocks = len / kBlockSize;
  const int max_pools = blocks * kPage;
  const int stride = (max_pools + 7) / 8 * 8;
  std::mt19937_64 rng(static_cast<uint64_t>(len));
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<int32_t> block_table(blocks);
  std::iota(block_table.begin(), block_table.end(), 0);
  std::shuffle(block_table.begin(), block_table.end(), rng);
  const size_t phys_rows = static_cast<size_t>(blocks) * kPage;
  std::vector<int8_t> codes(phys_rows * kDim);
  std::vector<float> scales(phys_rows * 2);
  std::uniform_int_distribution<int> code_dist(-127, 127);
  std::uniform_real_distribution<float> log_scale(-3.0f, -1.3f);
  for (auto& v : codes) v = static_cast<int8_t>(code_dist(rng));
  for (auto& v : scales) v = std::pow(10.0f, log_scale(rng));
  std::vector<__half> q(static_cast<size_t>(kMaxRows) * kHeads * kDim);
  for (auto& v : q) v = __float2half_rn(gauss(rng));
  std::vector<float> w(static_cast<size_t>(kMaxRows) * kHeads);
  for (auto& v : w) v = 0.1f * gauss(rng);
  std::vector<int32_t> row_seq(kMaxRows, 0), row_pos(kMaxRows);
  for (int r = 0; r < kMaxRows; ++r) row_pos[r] = len - kMaxRows + r;

  DevBuf d_q = upload(c, q), d_w = upload(c, w), d_codes = upload(c, codes);
  DevBuf d_scales = upload(c, scales), d_bt = upload(c, block_table);
  DevBuf d_seq = upload(c, row_seq), d_pos = upload(c, row_pos);
  DevBuf d_lb(c.sess, static_cast<size_t>(blocks) * 4), d_cnt(c.sess, 4);
  std::vector<uint16_t> reference;
  for (const int rows : {kMaxRows, 64, 2, 1}) {
    const size_t cells = static_cast<size_t>(rows) * stride;
    DevBuf d_out = upload(c, std::vector<uint16_t>(cells, kPoison));
    OnecatMlaIndexInt8Desc d{};
    d.q_idx_fp16 = d_q.ptr;
    d.k_idx_cache_i8 = d_codes.ptr;
    d.k_idx_scales_fp32 = static_cast<const float*>(d_scales.ptr);
    d.q_weights_fp32 = static_cast<const float*>(d_w.ptr);
    d.block_table = static_cast<const int32_t*>(d_bt.ptr);
    d.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
    d.positions = static_cast<const int32_t*>(d_pos.ptr);
    d.out_scores_fp16 = d_out.ptr;
    d.out_owned_lb = static_cast<int32_t*>(d_lb.ptr);
    d.out_owned_counts = static_cast<int32_t*>(d_cnt.ptr);
    d.num_seqs = 1;
    d.num_rows = rows;
    d.idx_heads = kHeads;
    d.page_size_comp = kPage;
    d.max_blocks_per_seq = blocks;
    d.max_owned_blocks = blocks;
    d.ratio = kRatio;
    d.max_comp_len = max_pools;
    d.score_stride = stride;
    d.dcp_size = 1;
    d.virtual_dummy_block = -1;
    d.phys_dummy_block = -1;
    MUST_OK(onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
    const std::vector<uint16_t> got = download<uint16_t>(c, d_out, cells);
    if (rows == kMaxRows) reference = got;
    const bool same = std::memcmp(got.data(), reference.data(), cells * 2) == 0;
    EXPECT(same, "decode grid: %d rows at %d tokens differ from the first rows of the 65-row run",
           rows, len);
    std::printf("[%s] decode grid %2d rows, context %6d tokens, stride %6d: %s the 65-row run\n",
                same ? "ok" : "FAIL", rows, len, stride, same ? "bytes equal to" : "DIFFER from");
  }
}

// Every descriptor below is out of the contract and has to be refused before anything launches.
void run_invalid_args(const Ctx& c) {
  constexpr int kBlocks = 4, kPage = 16, kKeys = kBlocks * kPage;
  DevBuf d_q = upload(c, std::vector<__half>(32 * kDim, __float2half_rn(1.0f)));
  DevBuf d_w = upload(c, std::vector<float>(32, 1.0f));
  DevBuf d_codes = upload(c, std::vector<int8_t>(kKeys * kDim, 1));
  DevBuf d_scales = upload(c, std::vector<float>(kKeys * 2, 0.01f));
  DevBuf d_bt = upload(c, std::vector<int32_t>{0, 1, 2, 3});
  DevBuf d_seq = upload(c, std::vector<int32_t>{0}), d_pos = upload(c, std::vector<int32_t>{kKeys - 1});
  DevBuf d_out = upload(c, std::vector<uint16_t>(kKeys, kPoison));
  DevBuf d_lb(c.sess, kBlocks * 4), d_cnt(c.sess, 4);
  OnecatMlaIndexInt8Desc base{};
  base.q_idx_fp16 = d_q.ptr;
  base.k_idx_cache_i8 = d_codes.ptr;
  base.k_idx_scales_fp32 = static_cast<const float*>(d_scales.ptr);
  base.q_weights_fp32 = static_cast<const float*>(d_w.ptr);
  base.block_table = static_cast<const int32_t*>(d_bt.ptr);
  base.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  base.positions = static_cast<const int32_t*>(d_pos.ptr);
  base.out_scores_fp16 = d_out.ptr;
  base.out_owned_lb = static_cast<int32_t*>(d_lb.ptr);
  base.out_owned_counts = static_cast<int32_t*>(d_cnt.ptr);
  base.num_seqs = 1;
  base.num_rows = 1;
  base.idx_heads = 32;
  base.page_size_comp = kPage;
  base.max_blocks_per_seq = kBlocks;
  base.max_owned_blocks = kBlocks;
  base.ratio = 1;
  base.max_comp_len = kKeys;
  base.score_stride = kKeys;
  base.dcp_size = 1;
  base.virtual_dummy_block = -1;
  base.phys_dummy_block = -1;

  int refused = 0, total = 0;
  auto reject = [&](const char* what, const OnecatMlaIndexInt8Desc* d) {
    ++total;
    const OnecatStatus st = onecat_attn_mla_index_score_int8_dcp(c.sess, d, c.stream);
    EXPECT(st == ONECAT_ERR_INVALID_ARG, "invalid args: %s returns %d", what, static_cast<int>(st));
    refused += st == ONECAT_ERR_INVALID_ARG;
  };
  reject("null descriptor", nullptr);
  OnecatMlaIndexInt8Desc d = base;
  d.idx_heads = 16;
  reject("16 heads", &d);
  d = base;
  d.ratio = 3;
  reject("ratio 3", &d);
  d = base;
  d.dcp_size = 3;
  reject("dcp_size 3", &d);
  d = base;
  d.dcp_rank = 1;
  reject("dcp_rank out of range", &d);
  d = base;
  d.out_owned_lb = nullptr;
  reject("Mode A without out_owned_lb", &d);
  MUST_OK(onecat_stream_sync(c.stream));
  std::printf("[%s] invalid args: %d of %d refused\n", refused == total ? "ok" : "FAIL", refused, total);
}

// The kernel dequantises with `int8x4_to_h2x2` of sm75_mma.cuh. The PRMT sequence below is the
// other known route to the same FP16 values; both have to give the exact code for every byte.
__global__ void dequant_all_codes_kernel(uint32_t* out) {
  const uint32_t c = threadIdx.x;
  const uint32_t q4 = c | (((c + 64u) & 255u) << 8) | (((c + 128u) & 255u) << 16) | (((c + 192u) & 255u) << 24);
  uint32_t a0, a1;
  onecat::sm75::int8x4_to_h2x2(q4, a0, a1);
  const uint32_t u = q4 ^ 0x80808080u, exp1024 = 0x64006400u;
  uint32_t p0, p1;
  asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u), "r"(exp1024));
  const half2 bias = __half2half2(__ushort_as_half(0xE480u));
  const half2 b0 = __hadd2(*reinterpret_cast<const half2*>(&p0), bias);
  const half2 b1 = __hadd2(*reinterpret_cast<const half2*>(&p1), bias);
  out[4 * c + 0] = a0;
  out[4 * c + 1] = a1;
  out[4 * c + 2] = *reinterpret_cast<const uint32_t*>(&b0);
  out[4 * c + 3] = *reinterpret_cast<const uint32_t*>(&b1);
}

void run_writer_layout(const Ctx& c) {
  constexpr int kBlocks = 4, kPage = 16, kTokens = kBlocks * kPage;
  const std::vector<int32_t> table = {2, 0, 3, 1};
  std::mt19937_64 rng(91);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<__half> src(static_cast<size_t>(kTokens) * kDim);
  for (auto& v : src) v = __float2half_rn(gauss(rng));
  std::vector<int32_t> positions(kTokens);
  std::iota(positions.begin(), positions.end(), 0);
  DevBuf d_src = upload(c, src), d_bt = upload(c, table), d_pos = upload(c, positions);
  DevBuf d_seq = upload(c, std::vector<int32_t>(kTokens, 0));
  DevBuf d_codes(c.sess, static_cast<size_t>(kTokens) * kDim), d_scales(c.sess, kTokens * 2 * sizeof(float));
  OnecatPagedLatentInt8WriteDesc d{};
  d.src_fp16 = d_src.ptr;
  d.kv_cache_i8 = d_codes.ptr;
  d.kv_scales_fp32 = static_cast<float*>(d_scales.ptr);
  d.block_table = static_cast<const int32_t*>(d_bt.ptr);
  d.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  d.positions = static_cast<const int32_t*>(d_pos.ptr);
  d.num_tokens = kTokens;
  d.max_blocks_per_seq = kBlocks;
  d.block_size = kPage;
  d.ratio = 1;
  d.dim = kDim;
  d.dcp_size = 1;
  d.virtual_dummy_block = -1;
  d.phys_dummy_block = -1;
  MUST_OK(onecat_attn_paged_latent_write_int8(&d, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  const std::vector<int8_t> codes = download<int8_t>(c, d_codes, static_cast<size_t>(kTokens) * kDim);
  const std::vector<float> scales = download<float>(c, d_scales, kTokens * 2);
  int bad = 0;
  for (int pos = 0; pos < kTokens; ++pos) {
    const size_t row = static_cast<size_t>(table[pos / kPage]) * kPage + pos % kPage;
    for (int i = 0; i < kDim; ++i) {
      const float scale = scales[row * 2 + (i >> 6)];
      const float want = __half2float(src[static_cast<size_t>(pos) * kDim + i]);
      bad += !(std::fabs(codes[row * kDim + i] * scale - want) <= 0.501f * scale);
    }
  }
  EXPECT(bad == 0, "writer layout: %d of %d values are not where the scorer reads them", bad, kTokens * kDim);
  std::printf("[%s] writer layout ratio 1 dcp 1: %d values, %d off\n", bad == 0 ? "ok" : "FAIL", kTokens * kDim,
              bad);
}

void run_dequant(const Ctx& c) {
  DevBuf d_out(c.sess, 256 * 4 * sizeof(uint32_t));
  dequant_all_codes_kernel<<<1, 256>>>(static_cast<uint32_t*>(d_out.ptr));
  EXPECT(cudaDeviceSynchronize() == cudaSuccess, "dequant kernel failed");
  const std::vector<uint32_t> got = download<uint32_t>(c, d_out, 256 * 4);
  int bad = 0, checked = 0;
  for (int code = 0; code < 256; ++code) {
    for (int pos = 0; pos < 4; ++pos) {
      const int8_t value = static_cast<int8_t>((code + 64 * pos) & 255);
      const __half h = __float2half_rn(static_cast<float>(value));
      uint16_t want;
      std::memcpy(&want, &h, 2);
      for (int variant = 0; variant < 2; ++variant) {
        const uint16_t have = static_cast<uint16_t>(got[4 * code + 2 * variant + pos / 2] >> (16 * (pos & 1)));
        ++checked;
        // -0 cannot occur: code 0 has to give +0 in both variants.
        bad += have != want;
      }
    }
  }
  EXPECT(bad == 0, "dequant: %d of %d values differ from the INT8 code", bad, checked);
  std::printf("[%s] dequant: %d values (256 codes x 4 byte positions x 2 variants), %d off\n",
              bad == 0 ? "ok" : "FAIL", checked, bad);
}

}  // namespace

int main(int argc, char** argv) {
  const char* only = argc > 1 ? argv[1] : "";
  auto wanted = [&](const char* name) { return only[0] == 0 || std::strcmp(name, only) == 0; };
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  Ctx c;
  if (onecat_session_create(0, &c.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  c.stream = onecat_session_compute_stream(c.sess);

  // name, mode_b, heads, ratio, page, dcp_size, dcp_rank, q_layout, emit_bm, lens, stride_delta,
  // num_cand, decode_rows, dummy, seed
  const std::vector<Spec> specs = {
      // 32 heads, ratios 1 and 2, pages of 16 and 8 keys; tails not a multiple of 128 or 8.
      {"A 32h r1 p16", false, 32, 1, 16, 1, 0, 0, false, {6000, 3008, 20000}, 0, 0, 0, false, 1},
      {"A 32h r1 p16 stride-3", false, 32, 1, 16, 1, 0, 0, false, {6000, 3008, 20000}, -3, 0, 0, false, 2},
      {"A 32h r2 p8 blk_max", false, 32, 2, 8, 1, 0, 0, true, {6000, 3008, 20000}, 0, 0, 0, false, 3},
      {"A 32h r1 p16 decode 2 blk_max", false, 32, 1, 16, 1, 0, 0, true, {20000}, 0, 0, 2, false, 15},
      {"A 8h r2 p8", false, 8, 2, 8, 1, 0, 0, false, {5008, 12000}, 0, 0, 0, false, 4},
      {"A 8h r2 p8 blk_max stride+5", false, 8, 2, 8, 1, 0, 0, true, {5008, 12000}, 5, 0, 0, false, 5},
      {"A 8h r2 p16 blk_max", false, 8, 2, 16, 1, 0, 0, true, {6016, 3008}, 0, 0, 0, false, 16},
      {"A 8h r1 p12 blk_max", false, 8, 1, 12, 1, 0, 0, true, {6000, 3000}, 0, 0, 0, false, 17},
      {"A 32h r1 p16 dcp4/2 gathered", false, 32, 1, 16, 4, 2, 1, true, {9008, 4000}, 0, 0, 0, false, 6},
      {"A 8h r1 p8 dcp8/5 gathered", false, 8, 1, 8, 8, 5, 1, false, {7000, 3000, 8000}, 0, 0, 0, false, 7},
      {"A 32h r2 p8 dcp2/1 packed", false, 32, 2, 8, 2, 1, 2, true, {6000, 9008}, 0, 0, 0, false, 8},
      {"A 8h r2 p8 dcp2/0 packed", false, 8, 2, 8, 2, 0, 2, false, {6000, 9008}, 0, 0, 0, false, 9},
      {"A 8h r1 p8 dcp2/0 dummy blk_max", false, 8, 1, 8, 2, 0, 0, true, {7000, 3000}, 0, 0, 0, true, 18},
      // 4 heads, flat, all-gathered and packed Q/W.
      {"A 4h r1 p16 blk_max", false, 4, 1, 16, 1, 0, 0, true, {9008, 4000, 12000}, 0, 0, 0, false, 19},
      {"A 4h r1 p16 decode 1 blk_max", false, 4, 1, 16, 1, 0, 0, true, {12000}, 0, 0, 1, false, 20},
      {"A 4h r1 p16 decode 2", false, 4, 1, 16, 1, 0, 0, false, {12000}, 0, 0, 2, false, 21},
      {"A 4h r1 p16 decode 3 blk_max", false, 4, 1, 16, 1, 0, 0, true, {12000}, 0, 0, 3, false, 22},
      {"A 4h r1 p16 decode 4 stride+5", false, 4, 1, 16, 1, 0, 0, false, {12000}, 5, 0, 4, false, 23},
      {"A 4h r2 p8 dcp2/1 gathered blk_max", false, 4, 2, 8, 2, 1, 1, true, {6000, 9008}, 0, 0, 0, false, 24},
      {"A 4h r1 p16 dcp4/3 packed", false, 4, 1, 16, 4, 3, 2, false, {9008, 4000}, 0, 0, 0, false, 25},
      // An unmapped block table entry: nobody owns it, Mode B leaves its columns at -inf.
      {"A 32h r1 p16 unmapped block", false, 32, 1, 16, 1, 0, 0, false, {6000, 3008}, 0, 0, 0, false, 40, true},
      {"B 32h r1 p16 unmapped block", true, 32, 1, 16, 1, 0, 0, false, {8000, 3008}, 0, 300, 0, false, 41, true},
      // Mode B: 8-token candidate blocks, page a multiple of 8, ratios 1 and 2.
      {"B 32h r2 p16", true, 32, 2, 16, 1, 0, 0, false, {8000, 3008}, 0, 300, 0, false, 11},
      {"B 8h r1 p8", true, 8, 1, 8, 1, 0, 0, false, {4000, 9000}, 0, 100, 0, false, 12},
      {"B 32h r1 p16 dcp4/3 gathered", true, 32, 1, 16, 4, 3, 1, false, {9008, 5008}, 3, 513, 0, false, 13},
      {"B 8h r2 p8 dcp2/1 packed", true, 8, 2, 8, 2, 1, 2, false, {8000, 6000}, 0, 64, 0, false, 14},
      {"B 8h r1 p8 dcp2/1 dummy", true, 8, 1, 8, 2, 1, 0, false, {7000, 3000}, 0, 200, 0, true, 26},
      {"B 4h r1 p16", true, 4, 1, 16, 1, 0, 0, false, {8000, 3008}, 0, 300, 0, false, 27},
      {"B 4h r2 p8 dcp2/0 gathered", true, 4, 2, 8, 2, 0, 1, false, {8000, 6000}, 0, 100, 0, false, 28},
      // A page that is not a power of two; 2048 candidates over 70 rows (4 CTA columns, so a CTA
      // compacts its 512 candidates in two passes of 256).
      {"B 8h r1 p24 dcp2/1", true, 8, 1, 24, 2, 1, 0, false, {7200, 3000}, 0, 200, 0, false, 36},
      {"B 8h r2 p8 dcp2/0 2048 cand", true, 8, 2, 8, 2, 0, 0, false,
       {16000, 9008, 12000, 5008, 20000, 3008}, 0, 2048, 0, false, 37},
      // More rows than the 65535 CTA rows of the grid: the CTAs loop over the rows.
      {"B 4h r1 p16 65540 rows", true, 4, 1, 16, 1, 0, 0, false, {65600}, 0, 1, 65540, false, 29},
  };
  if (wanted("dequant")) run_dequant(c);
  if (wanted("writer")) run_writer_layout(c);
  if (wanted("args")) run_invalid_args(c);
  for (const Spec& spec : specs) {
    if (wanted(spec.name)) run_spec(c, spec);
  }

  // Contexts of 2k, 62k, 168k, 283k and 480k tokens (480k: more than 656 tiles).
  for (const int k_tokens : {2, 62, 168, 283, 480}) {
    if (wanted("grid")) run_decode_grid(c, k_tokens * 1024);
  }

  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_mla_index_score: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_mla_index_score: PASS\n");
  return 0;
}
