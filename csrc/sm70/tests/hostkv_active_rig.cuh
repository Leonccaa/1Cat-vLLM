// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Fixture of test_hostkv_active.cu: buffers and descriptors of one DCP owner, a
// host model of every token row, and the comparison of GPU and RAM bytes.
//
// Conventions taken from HostKvPoolLayout and KvReadRequest (onecat-models):
// write slot = page * 16 + row, or row-packed in staging; read entry =
// page * dcp_size + dcp_rank; drain takes slots of the layer, like boundary.
#pragma once

#include "onecat/ops_attention_hostkv.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>

#define REQUIRE(cond, ...)          \
  do {                              \
    if (!(cond)) fail(__VA_ARGS__); \
  } while (0)
#define CHECK_CU(expr)                                       \
  do {                                                       \
    const cudaError_t e_ = (expr);                           \
    REQUIRE(e_ == cudaSuccess, "line %d: CUDA %s", __LINE__, \
            cudaGetErrorString(e_));                         \
  } while (0)
#define CHECK_OC(expr)                                              \
  do {                                                              \
    const OnecatStatus s_ = (expr);                                 \
    REQUIRE(s_ == ONECAT_OK, "line %d: status %d %s", __LINE__, s_, \
            onecat_last_error());                                   \
  } while (0)

namespace hostkv_test {

constexpr int kPage = 16;
constexpr int kBlocks =
    61;  // odd: the dummy number 61 looks like a block of DCP2 rank 1
constexpr int kStride = 40;  // W
constexpr int kDecode = 8;   // D
constexpr int kExtra = 4;    // E
constexpr int kTopk = 6;
constexpr int kHostPages = 64;
constexpr int kMaxSeqs = 16;
constexpr int kMaxRows[2] = {384, 144};
// Largest batch hostkv.cu prepares in one CTA.
constexpr int kOneBlockRows = 128;
constexpr int kGuard = 256;
constexpr uint8_t kGuardByte = 0xA5, kPoison = 0x5A;
enum Path { kMain, kLane };
enum Layer { kTarget, kMtp, kLayers };

inline char g_case[96] = "setup";
inline const char* g_scene = "";

[[noreturn]] inline void fail(const char* fmt, ...) {
  std::fprintf(stderr, "[FAIL] %s, %s: ", g_case, g_scene);
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "\n");
  std::exit(1);
}

struct Codec {
  const char* name;
  int data, scale;  // bytes of 16 rows of K (or V), and of its scales
};
constexpr Codec kCodecs[] = {{"FP16", 8192, 0},
                             {"INT8", 4096, 64},
                             {"FP8", 4096, 64},
                             {"TQ4-NC", 2048, 64}};

// Word `w` of a row in span 0..3 (K, V, K scale, V scale).
__host__ __device__ inline uint32_t payload_word(uint32_t seed, int span,
                                                 int w) {
  uint32_t x = seed ^ (static_cast<uint32_t>(span + 1) * 0x9E3779B9u) ^
               (static_cast<uint32_t>(w) * 0x85EBCA6Bu);
  x = (x ^ (x >> 16)) * 0x7FEB352Du;
  x = (x ^ (x >> 15)) * 0x846CA68Bu;
  return x ^ (x >> 16);
}

struct WriterArgs {
  uint8_t* base[4];
  int row_words[4];
  const int32_t* slots;
  const uint32_t* seeds;
  int32_t* seen;  // the slots this writer used
  int total_slots;
};

// Stands in for the native KV writer: one CTA per row, negative slots skipped.
__global__ __launch_bounds__(128) void write_rows(WriterArgs a) {
  const int row = blockIdx.x;
  const int slot = a.slots[row];
  if (threadIdx.x == 0) a.seen[row] = slot;
  if (slot < 0 || slot >= a.total_slots) return;
  for (int s = 0; s < 4; ++s) {
    uint32_t* out = reinterpret_cast<uint32_t*>(a.base[s]) +
                    static_cast<size_t>(slot) * a.row_words[s];
    for (int w = threadIdx.x; w < a.row_words[s]; w += blockDim.x)
      out[w] = payload_word(a.seeds[row], s, w);
  }
}

struct Seq {
  std::vector<int> blocks;
  int len = 0;
  int path = kMain;
  int floor = 0;  // rows below it were handed over and are never rewritten
};

struct Turn {
  Seq* seq;
  int rows;  // query rows, the last ones of the sequence
};

struct Step {
  int path = kMain;
  int layer = kTarget;
  std::vector<Turn> turns;
  bool write = false, read = true, sparse = false;
  bool flush = false, retain = false, stage_only = false;
  bool more_draft = false;
  bool hot = false;    // every written page has a slot
  bool delay = false;  // unfinished pages do not reach RAM yet
  bool pad = true;
  // Filled by upload().
  int seqs = 0, rows = 0;
  std::vector<int32_t> slots, seeds, table, topk, lens, starts, positions,
      owners;
};

struct Rig {
  const Codec codec;
  const int dcp, rank, extra;
  const int hot_total, local_blocks;
  const size_t stride;  // of a RAM page
  int hot_base[kLayers], main_window, lane_window, staging[2], total_pages;
  int boundary_now;
  int min_rows = 0;  // steps are padded with unmapped rows up to this many
  OnecatStream stream[2];
  OnecatSession sess;

  struct Alloc {
    uint8_t* base;
    size_t bytes;
  };
  std::vector<Alloc> allocs;
  uint8_t* pool[4] = {};
  size_t span_bytes[4], span_at[4];
  uint8_t *arena = nullptr, *arena_dev = nullptr;
  OnecatHostKvBinding *changes = nullptr, *bindings[2];
  int32_t *boundary, *mtp_boundary, *scratch[2], *page_map[2][kLayers];
  void* tags[kLayers];
  uint32_t* state[2][kLayers];
  uint64_t* stats[2];
  struct Inputs {
    int32_t *slots, *phys, *seen, *seeds, *table, *read_table, *topk, *lens,
        *starts, *positions, *owners;
  } in[2];

  // Host model.
  uint32_t rows[kLayers][kBlocks][kPage] =
      {};                               // payload seed, 0 = no valid row
  int dirty[kLayers][kBlocks] = {};     // 1 + path that still owes RAM a tail
  int slot_of[kLayers][kBlocks];        // hot slot of the last write, or -1
  bool corrupt[kLayers][kBlocks] = {};  // RAM was overwritten on purpose
  int page_of[kBlocks];
  uint64_t gen[kBlocks] = {};
  bool bound[kBlocks] = {}, used[kBlocks] = {};
  std::set<int> pending;
  std::vector<uint8_t> pool_now[4], pool_prev[4], ram_prev;
  std::mt19937 rng;

  Rig(OnecatSession session, OnecatStream lane_stream, const Codec& c,
      int dcp_size, int dcp_rank, int extra_slots, uint32_t seed)
      : codec(c),
        dcp(dcp_size),
        rank(dcp_rank),
        extra(extra_slots),
        hot_total(kDecode + extra_slots),
        local_blocks((kBlocks + dcp_size - 1) / dcp_size),
        stride(2 * static_cast<size_t>(c.data + c.scale)),
        boundary_now(hot_total),
        stream{onecat_session_compute_stream(session), lane_stream},
        sess(session),
        rng(seed) {
    // Three foreign pages, then the regions of HostKvPoolLayout. A dummy page
    // follows each hot area and window, a foreign page ends the pool.
    hot_base[kTarget] = 3;
    hot_base[kMtp] = hot_base[kTarget] + hot_total + 1;
    main_window = hot_base[kMtp] + kDecode + 1;
    lane_window = main_window + kStride + 1;
    staging[kMain] = lane_window + kStride + 1;
    staging[kLane] = staging[kMain] + kMaxRows[kMain] / kPage;
    total_pages = staging[kLane] + kMaxRows[kLane] / kPage + 1;
    for (int s = 0; s < 4; ++s) {
      span_bytes[s] = s < 2 ? codec.data : codec.scale;
      span_at[s] =
          s < 2 ? s * codec.data : 2 * codec.data + (s - 2) * codec.scale;
      const size_t bytes = span_bytes[s] * total_pages;
      if (!bytes) continue;
      pool[s] = dev<uint8_t>(bytes);
      pool_prev[s].assign(bytes, kPoison);
      pool_now[s].resize(bytes);
      CHECK_CU(cudaMemset(pool[s], kPoison, bytes));
    }
    ram_prev.assign(stride * (kLayers * kHostPages + 2), kPoison);
    void* p = nullptr;
    CHECK_CU(cudaHostAlloc(&p, ram_prev.size(),
                           cudaHostAllocMapped | cudaHostAllocPortable));
    arena = static_cast<uint8_t*>(p);
    std::memset(arena, kPoison, ram_prev.size());
    CHECK_CU(cudaHostGetDevicePointer(&p, arena, 0));
    arena_dev = static_cast<uint8_t*>(p);
    CHECK_CU(cudaHostAlloc(&p, kBlocks * sizeof(OnecatHostKvBinding),
                           cudaHostAllocMapped));
    changes = static_cast<OnecatHostKvBinding*>(p);
    boundary = dev<int32_t>(2);
    mtp_boundary = boundary + 1;
    const int mtp_slots = kDecode;
    CHECK_CU(cudaMemcpy(mtp_boundary, &mtp_slots, sizeof(int),
                        cudaMemcpyHostToDevice));
    auto* base = dev<uint8_t>(16 * (hot_total + kDecode));
    tags[kTarget] = base;
    tags[kMtp] = base + 16 * hot_total;
    for (int path : {kMain, kLane}) {
      bindings[path] = dev<OnecatHostKvBinding>(local_blocks);
      scratch[path] = dev<int32_t>(2 * local_blocks + kStride);
      stats[path] = dev<uint64_t>(12);
      auto* map = dev<int32_t>(kLayers * local_blocks);
      for (int l = 0; l < kLayers; ++l) {
        page_map[path][l] = map + l * local_blocks;
        state[path][l] = dev<uint32_t>(8);
      }
      const int n = kMaxRows[path], t = kMaxSeqs * kStride;
      Inputs& d = in[path];
      for (int32_t** row_array :
           {&d.slots, &d.phys, &d.seen, &d.seeds, &d.positions, &d.owners})
        *row_array = dev<int32_t>(n);
      d.topk = dev<int32_t>(n * kTopk);
      d.table = dev<int32_t>(t);
      d.read_table = dev<int32_t>(t);
      d.lens = dev<int32_t>(kMaxSeqs);
      d.starts = dev<int32_t>(kMaxSeqs + 1);
    }
    std::fill(&slot_of[0][0], &slot_of[0][0] + kLayers * kBlocks, -1);
    // Rank-local RAM pages in scrambled order. Page 0 belongs to local block 2.
    for (int b = 0; b < kBlocks; ++b)
      page_of[b] = (b / dcp * 27 + 10) % kHostPages;
    move_boundary(hot_total);
  }

  ~Rig() {
    for (const Alloc& a : allocs) cudaFree(a.base);
    cudaFreeHost(arena);
    cudaFreeHost(changes);
  }
  Rig(const Rig&) = delete;
  Rig& operator=(const Rig&) = delete;

  // Zeroed device array between two guards.
  template <typename T>
  T* dev(size_t count) {
    const size_t bytes = count * sizeof(T);
    void* p = nullptr;
    CHECK_CU(cudaMalloc(&p, bytes + 2 * kGuard));
    uint8_t* base = static_cast<uint8_t*>(p);
    CHECK_CU(cudaMemset(base, kGuardByte, bytes + 2 * kGuard));
    CHECK_CU(cudaMemset(base + kGuard, 0, bytes));
    allocs.push_back({base, bytes});
    return reinterpret_cast<T*>(base + kGuard);
  }

  void check_guards() {
    uint8_t edge[kGuard];
    for (size_t i = 0; i < allocs.size(); ++i) {
      for (size_t at : {size_t{0}, kGuard + allocs[i].bytes}) {
        CHECK_CU(cudaMemcpy(edge, allocs[i].base + at, kGuard,
                            cudaMemcpyDeviceToHost));
        for (uint8_t b : edge)
          REQUIRE(b == kGuardByte, "write outside device buffer %zu", i);
      }
    }
  }

  void sync() {
    CHECK_OC(onecat_stream_sync(stream[kMain]));
    CHECK_OC(onecat_stream_sync(stream[kLane]));
  }

  void move_boundary(int slots) {
    sync();
    boundary_now = slots;
    CHECK_CU(cudaMemcpy(boundary, &slots, sizeof(int), cudaMemcpyHostToDevice));
  }

  // ---- Host model ----
  bool owned(int block) const { return block % dcp == rank; }
  int slots_of(int layer) const { return layer == kMtp ? kDecode : hot_total; }
  // Hot slots [first, second) of a path.
  std::pair<int, int> partition(int path, int layer) const {
    const int split = layer == kMtp ? kDecode : boundary_now;
    return path == kMain ? std::make_pair(0, split)
                         : std::make_pair(split, slots_of(layer));
  }
  int dummy_page(int path, int layer) const {
    return path == kLane ? lane_window + kStride
                         : hot_base[layer] + slots_of(layer);
  }
  int window(int path) const {
    return path == kMain ? main_window : lane_window;
  }
  bool in_hot(int page, int path, int layer) const {
    const auto [first, end] = partition(path, layer);
    return page >= hot_base[layer] + first && page < hot_base[layer] + end;
  }
  bool in_window(int page, int path) const {
    return page >= window(path) && page < window(path) + kStride;
  }
  size_t ram_at(int layer, int page) const {
    return stride * (1 + layer * kHostPages + page);
  }

  bool row_is(const uint8_t* page_span, int span, int row,
              uint32_t seed) const {
    const int words = static_cast<int>(span_bytes[span] / kPage / 4);
    const uint8_t* p = page_span + static_cast<size_t>(row) * words * 4;
    for (int w = 0; w < words; ++w) {
      const uint32_t want = payload_word(seed, span, w);
      if (std::memcmp(p + w * 4, &want, 4) != 0) return false;
    }
    return true;
  }

  int free_block(bool mine, bool high) const {
    for (int i = 0; i < kBlocks; ++i) {
      const int b = high ? kBlocks - 1 - i : i;
      if (!used[b] && owned(b) == mine) return b;
    }
    fail("test ran out of blocks");
  }

  // A new allocation of `b`: old rows are dead, its binding must be refreshed.
  void renew(int b) {
    used[b] = bound[b] = true;
    gen[b] +=
        b % 2 ? 1 : 1ull << 32;  // half of them differ in the high word only
    pending.insert(b);
    for (int l = 0; l < kLayers; ++l) {
      std::fill(rows[l][b], rows[l][b] + kPage, 0u);
      dirty[l][b] = 0;
      slot_of[l][b] = -1;
      corrupt[l][b] = false;
    }
  }

  void forget(int b) {
    renew(b);  // no reader left; the native pool would renew at the next use
    used[b] = false;
  }

  void rollback(Seq& s, int len) {
    s.len = len;
    while (static_cast<int>(s.blocks.size()) > (len + kPage - 1) / kPage) {
      forget(s.blocks.back());
      s.blocks.pop_back();
    }
    if (len % kPage)
      for (auto& layer : rows)
        std::fill(layer[s.blocks.back()] + len % kPage,
                  layer[s.blocks.back()] + kPage, 0u);
  }

  void drop(Seq& s) {
    rollback(s, 0);
    s = Seq{};
  }

  // Extends `s` by rows with fresh contents. With DCP2 one page in four is the
  // peer's, so this rank carries an above-average share.
  void extend(Seq& s, int n, int layer, bool high) {
    for (int i = 0; i < n; ++i, ++s.len) {
      const size_t lp = s.len / kPage;
      if (lp == s.blocks.size()) {
        s.blocks.push_back(free_block(dcp == 1 || lp % 4 != 3, high));
        renew(s.blocks.back());
      }
      rows[layer][s.blocks[lp]][s.len % kPage] = rng() | 1u;
    }
  }

  void write_ram(int layer, int block) {
    if (!owned(block)) return;
    const size_t at = ram_at(layer, page_of[block]);
    for (int r = 0; r < kPage; ++r) {
      const uint32_t seed = rows[layer][block][r];
      if (!seed) continue;
      for (int s = 0; s < 4; ++s) {
        const int words = static_cast<int>(span_bytes[s] / kPage / 4);
        for (int w = 0; w < words; ++w) {
          const uint32_t v = payload_word(seed, s, w);
          std::memcpy(arena + at + span_at[s] + (r * words + w) * 4, &v, 4);
        }
      }
    }
    corrupt[layer][block] = false;
    std::memcpy(&ram_prev[at], arena + at, stride);
  }

  // Fills RAM like a finished prefix restore.
  void restore(Seq& s, int n, int layer, bool high) {
    extend(s, n, layer, high);
    for (int b : s.blocks) write_ram(layer, b);
  }

  // Overwrites the RAM copy of the finished pages, or puts it back.
  void set_corrupt(const Seq& s, int layer, bool on) {
    for (int lp = 0; lp < s.len / kPage; ++lp) {
      const int b = s.blocks[lp];
      if (!owned(b)) continue;
      if (!on) {
        write_ram(layer, b);
        continue;
      }
      const size_t at = ram_at(layer, page_of[b]);
      std::memset(arena + at, kPoison, stride);
      std::memset(&ram_prev[at], kPoison, stride);
      corrupt[layer][b] = true;
    }
  }

  // ---- Device calls ----
  void trim_tail(const Seq& s, bool current = true) {
    sync();
    int b = s.blocks.back();
    changes[0] = {b, -(s.len % kPage), gen[b] + (current ? 0 : 1)};
    void* d = nullptr;
    CHECK_CU(cudaHostGetDevicePointer(&d, changes, 0));
    auto first = layer_desc(kMain, kTarget);
    CHECK_OC(onecat_hostkv_trim(static_cast<const OnecatHostKvBinding*>(d), 1,
                                &first, 1, 1, stream[kMain]));
    sync();
  }

  // Scatters pending bindings, peer entries included, into both paths' tables.
  void bind() {
    sync();
    int n = 0;
    for (auto it = pending.rbegin(); it != pending.rend(); ++it)
      changes[n++] = {*it,
                      owned(*it) ? page_of[*it] : kHostPages - 1 - *it / dcp,
                      gen[*it]};
    void* d = nullptr;
    CHECK_CU(cudaHostGetDevicePointer(&d, changes, 0));
    const auto* list = static_cast<const OnecatHostKvBinding*>(d);
    for (int path : {kMain, kLane})
      CHECK_OC(onecat_hostkv_bind(list, n, bindings[path], kBlocks, dcp, rank,
                                  stream[path]));
    sync();
    pending.clear();
    std::vector<OnecatHostKvBinding> got(local_blocks);
    for (int path : {kMain, kLane}) {
      CHECK_CU(cudaMemcpy(got.data(), bindings[path],
                          got.size() * sizeof(got[0]), cudaMemcpyDeviceToHost));
      for (int b = rank; b < kBlocks; b += dcp) {
        const OnecatHostKvBinding& g = got[b / dcp];
        REQUIRE(!bound[b] || (g.block == b && g.page == page_of[b] &&
                              g.generation == gen[b]),
                "path %d binding of block %d: block %d page %d", path, b,
                g.block, g.page);
      }
    }
  }

  OnecatHostKvLayerDesc layer_desc(int path, int layer) const {
    OnecatHostKvLayerDesc d{};
    d.k = pool[0];
    d.v = pool[1];
    d.k_scale = pool[2];
    d.v_scale = pool[3];
    d.ram = arena_dev + ram_at(layer, 0);
    d.bindings = bindings[path];
    d.tags = tags[layer];
    d.page_map = page_map[path][layer];
    d.state = state[path][layer];
    d.stats = layer == kTarget ? stats[path] : nullptr;
    d.boundary = layer == kMtp ? mtp_boundary : boundary;
    d.scratch = scratch[path];
    d.data_bytes = codec.data;
    d.scale_bytes = codec.scale;
    d.blocks = kBlocks;
    d.local_blocks = local_blocks;
    d.host_pages = kHostPages;
    d.dcp_size = dcp;
    d.dcp_rank = rank;
    d.lane = path;
    d.hot_base = hot_base[layer];
    d.hot_count = slots_of(layer);
    d.window_base = window(path);
    d.window_count = kStride;
    d.staging_base = staging[path];
    d.dummy = dummy_page(path, layer);
    return d;
  }

  void upload(Step& st) {
    if (!pending.empty()) bind();
    st.seqs = static_cast<int>(st.turns.size()) + (st.pad ? 2 : 0);
    REQUIRE(st.seqs <= kMaxSeqs, "test step has too many sequences");
    st.table.assign(st.seqs * kStride, kBlocks);
    st.starts = {0};
    for (auto* v :
         {&st.slots, &st.seeds, &st.topk, &st.lens, &st.positions, &st.owners})
      v->clear();
    const auto add_row = [&](int seq, int pos, int slot, uint32_t seed) {
      st.slots.push_back(slot);
      st.seeds.push_back(static_cast<int32_t>(seed));
      st.positions.push_back(pos);
      st.owners.push_back(seq);
      const int n = pos / kPage + 1;
      // Selection skips short rows, whose entries may hold anything.
      const int stale[kTopk] = {n, INT_MAX, kStride, -7, n + 1, kStride - 1};
      const int chosen[kTopk] = {n - 1, 0, 2, -1, n - 3, n - 4};
      const int* entries = n > kTopk ? chosen : stale;
      st.topk.insert(st.topk.end(), entries, entries + kTopk);
    };
    for (size_t t = 0; t < st.turns.size(); ++t) {
      const Seq& s = *st.turns[t].seq;
      std::copy(s.blocks.begin(), s.blocks.end(),
                st.table.begin() + t * kStride);
      st.lens.push_back(s.len);
      for (int pos = s.len - st.turns[t].rows; pos < s.len; ++pos) {
        const int b = s.blocks[pos / kPage];
        add_row(static_cast<int>(t), pos, b * kPage + pos % kPage,
                rows[st.layer][b][pos % kPage]);
      }
      st.starts.push_back(static_cast<int32_t>(st.slots.size()));
    }
    // Two graph padding sequences: one writes the dummy block, one nothing.
    for (int slot : {kBlocks * kPage, -1}) {
      if (!st.pad) break;
      add_row(static_cast<int>(st.lens.size()), 0, slot, rng() | 1u);
      while (slot < 0 && static_cast<int>(st.slots.size()) < min_rows)
        add_row(static_cast<int>(st.lens.size()), 0, slot, rng() | 1u);
      st.lens.push_back(1);
      st.starts.push_back(static_cast<int32_t>(st.slots.size()));
    }
    st.rows = static_cast<int>(st.slots.size());
    REQUIRE(st.rows <= kMaxRows[st.path], "test step has too many rows");
    const Inputs& d = in[st.path];
    const auto put = [](int32_t* dst, const std::vector<int32_t>& src) {
      CHECK_CU(cudaMemcpy(dst, src.data(), src.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    };
    put(d.slots, st.slots);
    put(d.seeds, st.seeds);
    put(d.table, st.table);
    put(d.topk, st.topk);
    put(d.lens, st.lens);
    put(d.starts, st.starts);
    put(d.positions, st.positions);
    put(d.owners, st.owners);
    const std::vector<int32_t> junk(std::max(st.rows, st.seqs * kStride),
                                    INT_MIN);
    CHECK_CU(cudaMemcpy(d.phys, junk.data(), st.rows * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d.read_table, junk.data(),
                        st.table.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
  }

  // Only enqueues work, so it can run inside graph capture.
  void launch(const Step& st) {
    const Inputs& d = in[st.path];
    const OnecatHostKvLayerDesc layer = layer_desc(st.path, st.layer);
    if (st.write) {
      int mode = st.retain ? ONECAT_HOSTKV_WRITE_RETAIN : int(st.flush);
      if (st.more_draft) mode = ONECAT_HOSTKV_WRITE_CONTINUE;
      const OnecatHostKvWriteDesc w{d.slots, d.phys, st.rows, mode,
                                    st.stage_only};
      CHECK_OC(onecat_hostkv_prepare(&layer, &w, stream[st.path]));
      WriterArgs a{};
      for (int s = 0; s < 4; ++s) {
        a.base[s] = pool[s];
        a.row_words[s] = static_cast<int>(span_bytes[s] / kPage / 4);
      }
      a.slots = d.phys;
      a.seeds = reinterpret_cast<const uint32_t*>(d.seeds);
      a.seen = d.seen;
      a.total_slots = total_pages * kPage;
      const cudaStream_t cu = onecat::detail::unwrap_stream(stream[st.path]);
      write_rows<<<st.rows, 128, 0, cu>>>(a);
      CHECK_CU(cudaGetLastError());
      CHECK_OC(onecat_hostkv_writeback(&layer, &w, stream[st.path]));
    }
    if (st.read) {
      OnecatHostKvReadDesc r{};
      r.block_table = d.table;
      r.topk_pages = st.sparse ? d.topk : nullptr;
      r.seq_lens = d.lens;
      r.query_start = d.starts;
      r.query_positions = d.positions;
      r.token_to_seq = d.owners;
      r.read_table = d.read_table;
      r.seqs = st.seqs;
      r.rows = st.rows;
      for (const Turn& t : st.turns) r.max_q = std::max(r.max_q, t.rows);
      r.stride = kStride;
      r.topk = st.sparse ? kTopk : 0;
      r.read_only = !st.write;
      CHECK_OC(onecat_hostkv_resolve(&layer, &r, stream[st.path]));
    }
  }

  // ---- Checks ----
  void check_writes(const Step& st) {
    std::vector<int32_t> seen(st.rows), phys(st.rows);
    const size_t bytes = st.rows * sizeof(int32_t);
    CHECK_CU(cudaMemcpy(seen.data(), in[st.path].seen, bytes,
                        cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(phys.data(), in[st.path].phys, bytes,
                        cudaMemcpyDeviceToHost));
    std::set<int> taken;
    std::map<int, int> page_block, block_page;
    std::map<int, int> last_row;  // of each written block
    for (int i = 0; i < st.rows; ++i) {
      const int slot = seen[i], logical = st.slots[i];
      REQUIRE(slot == phys[i], "row %d: slot %d became %d by write-back", i,
              slot, phys[i]);
      const int block = logical < 0 ? -1 : logical / kPage,
                row = logical % kPage;
      if (block == kBlocks) {
        REQUIRE(slot < 0 || slot / kPage == dummy_page(st.path, st.layer),
                "dummy row at %d", slot);
        continue;
      }
      if (block < 0 || !owned(block)) {
        REQUIRE(slot < 0, "row %d: skipped slot %d mapped to %d", i, logical,
                slot);
        continue;
      }
      const int page = slot / kPage;
      const int stage = slot - staging[st.path] * kPage;
      const bool hot = slot >= 0 && in_hot(page, st.path, st.layer);
      // Spill pages are assembled in their final read window.
      const bool unpacked = hot || (slot >= 0 && in_window(page, st.path));
      REQUIRE(st.stage_only ? (stage >= 0 && stage < st.rows) : unpacked,
              "row %d of block %d: bad slot %d", row, block, slot);
      REQUIRE(!(hot && st.stage_only) && (hot || !st.hot),
              "block %d is in the wrong area", block);
      REQUIRE(taken.insert(slot).second, "slot %d is used twice", slot);
      if (unpacked) {
        REQUIRE(slot % kPage == row, "row %d of block %d is at slot %d", row,
                block, slot);
        REQUIRE(page_block.emplace(page, block).first->second == block &&
                    block_page.emplace(block, page).first->second == page,
                "block %d shares or splits page %d", block, page);
      }
      last_row[block] = row;
      slot_of[st.layer][block] = hot ? page - hot_base[st.layer] : -1;
    }
    for (const auto& [block, row] : last_row) {
      const bool handed_over = st.flush || (!st.retain && row == kPage - 1);
      dirty[st.layer][block] = handed_over ? 0 : 1 + st.path;
      if (handed_over || !st.delay) continue;
      const size_t at = ram_at(st.layer, page_of[block]);
      REQUIRE(std::memcmp(arena + at, &ram_prev[at], stride) == 0,
              "tail of block %d left early", block);
    }
  }

  void check_reads(const Step& st) {
    std::vector<int32_t> table(st.table.size());
    CHECK_CU(cudaMemcpy(table.data(), in[st.path].read_table,
                        table.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));
    std::map<int, int> visited;  // table index -> visible tokens
    for (int i = 0; i < st.rows; ++i) {
      const int seq = st.owners[i];
      const int visible = std::min(st.positions[i] + 1, st.lens[seq]);
      const int n = (visible + kPage - 1) / kPage;
      const bool dense = !st.sparse || n <= kTopk;
      for (int j = 0; j < (dense ? n : kTopk); ++j) {
        const int lp = dense ? j : st.topk[i * kTopk + j];
        if (lp < 0) continue;
        int& v = visited[seq * kStride + lp];
        v = std::max(v, visible);
      }
    }
    for (const auto& [index, visible] : visited) {
      const int block = st.table[index], lp = index % kStride,
                entry = table[index];
      if (block == kBlocks) {
        REQUIRE(entry == dummy_page(st.path, st.layer) * dcp + rank,
                "dummy entry is %d", entry);
        continue;
      }
      const bool mine = entry >= 0 && entry % dcp == rank;
      if (!owned(block)) {
        REQUIRE(!mine, "peer block %d has entry %d", block, entry);
        continue;
      }
      const int page = entry / dcp;
      REQUIRE(
          mine && (in_hot(page, st.path, st.layer) || in_window(page, st.path)),
          "block %d has entry %d", block, entry);
      for (int r = 0; r < std::min(kPage, visible - lp * kPage); ++r) {
        const uint32_t seed = rows[st.layer][block][r];
        REQUIRE(seed, "test reads row %d of block %d before writing it", r,
                block);
        for (int s = 0; s < 4; ++s)
          REQUIRE(!pool[s] ||
                      row_is(&pool_now[s][page * span_bytes[s]], s, r, seed),
                  "read page %d of block %d: wrong row %d in span %d", page,
                  block, r, s);
      }
    }
  }

  // Compares all RAM: unbound pages stay, bound rows are old or current, and
  // current when no tail is owed.
  void check_ram() {
    std::vector<int> block_of(kHostPages, -1);
    for (int b = rank; b < kBlocks; b += dcp)
      if (bound[b]) block_of[page_of[b]] = b;
    REQUIRE(std::memcmp(arena, ram_prev.data(), stride) == 0 &&
                std::memcmp(arena + ram_prev.size() - stride,
                            &ram_prev[ram_prev.size() - stride], stride) == 0,
            "write outside the RAM arena");
    for (int l = 0; l < kLayers; ++l) {
      for (int page = 0; page < kHostPages; ++page) {
        const size_t at = ram_at(l, page);
        const int b = block_of[page];
        const bool same = std::memcmp(arena + at, &ram_prev[at], stride) == 0;
        REQUIRE(b >= 0 || same, "layer %d RAM page %d has no owner but changed",
                l, page);
        for (int r = 0; b >= 0 && r < kPage; ++r) {
          const uint32_t seed = rows[l][b][r];
          const bool must = !dirty[l][b] && !corrupt[l][b];
          if (!seed || (same && !must)) continue;
          for (int s = 0; s < 4; ++s) {
            if (!span_bytes[s]) continue;
            const size_t bytes = span_bytes[s] / kPage,
                         off = at + span_at[s] + r * bytes;
            const bool kept =
                std::memcmp(arena + off, &ram_prev[off], bytes) == 0;
            REQUIRE(
                (kept && !must) || row_is(arena + at + span_at[s], s, r, seed),
                "layer %d RAM page %d of block %d: wrong row %d in span %d", l,
                page, b, r, s);
          }
        }
      }
    }
    std::memcpy(ram_prev.data(), arena, ram_prev.size());
  }

  // `touched` holds the (path, layer) pairs allowed to change their GPU pages.
  void check_pool(const std::vector<std::pair<int, int>>& touched) {
    for (int s = 0; s < 4; ++s) {
      if (!pool[s]) continue;
      CHECK_CU(cudaMemcpy(pool_now[s].data(), pool[s], pool_now[s].size(),
                          cudaMemcpyDeviceToHost));
      for (int page = 0; page < total_pages; ++page) {
        bool allowed = false;
        for (const auto& [path, layer] : touched) {
          const int stage = page - staging[path];
          allowed |= in_hot(page, path, layer) || in_window(page, path) ||
                     page == dummy_page(path, layer) ||
                     (stage >= 0 && stage < kMaxRows[path] / kPage);
        }
        const size_t at = page * span_bytes[s];
        REQUIRE(allowed || std::memcmp(&pool_now[s][at], &pool_prev[s][at],
                                       span_bytes[s]) == 0,
                "GPU page %d of another area changed in span %d", page, s);
      }
      pool_prev[s] = pool_now[s];
    }
  }

  void finish(const std::vector<const Step*>& steps) {
    sync();
    std::vector<std::pair<int, int>> touched;
    for (const Step* st : steps) touched.emplace_back(st->path, st->layer);
    check_pool(touched);
    for (const Step* st : steps) {
      if (st->write) check_writes(*st);
      if (st->read) check_reads(*st);
    }
    check_ram();
  }

  void run(Step st) {
    upload(st);
    launch(st);
    finish({&st});
  }

  // Both paths in flight at once, on their own streams.
  void run_both(Step a, Step b) {
    upload(a);
    upload(b);
    launch(a);
    launch(b);
    finish({&a, &b});
  }

  // Slots [first, end) of the layer owe RAM nothing afterwards.
  void drain(int path, int layer, int first, int end) {
    const OnecatHostKvLayerDesc d = layer_desc(path, layer);
    CHECK_OC(onecat_hostkv_drain(&d, first, end, stream[path]));
    sync();
    const bool all = std::make_pair(first, end) == partition(path, layer);
    for (int b = 0; b < kBlocks; ++b) {
      const int slot = slot_of[layer][b];
      if (dirty[layer][b] == 1 + path && (all || (slot >= first && slot < end)))
        dirty[layer][b] = 0;
    }
    check_pool({{path, layer}});
    check_ram();
  }

  // Moves the borrowed slots [D, S) to `path`, after their owner drained them.
  void lend(int path) {
    const int to = path == kLane ? kDecode : hot_total;
    if (to == boundary_now) return;
    drain(1 - path, kTarget, kDecode, hot_total);
    move_boundary(to);
  }

  Step grow(int path, int layer, std::vector<Turn> turns, bool high = false) {
    Step st;
    st.path = path;
    st.layer = layer;
    st.write = true;
    for (const Turn& t : turns) extend(*t.seq, t.rows, layer, high);
    st.turns = std::move(turns);
    return st;
  }
};

inline Step reading(int path, int layer, std::vector<Turn> turns,
                    bool sparse = false) {
  Step st;
  st.path = path;
  st.layer = layer;
  st.turns = std::move(turns);
  st.sparse = sparse;
  return st;
}

inline Step flushed(Step st) {
  st.flush = true;
  return st;
}

}  // namespace hostkv_test
