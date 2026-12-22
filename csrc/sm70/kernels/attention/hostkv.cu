// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// QSA supplies logical pages. Both attention and the KV writer see page
// numbers in one fixed allocation, including the per-stream read windows.
#include "onecat/ops_attention_hostkv.h"
#include "paged_attn_common.cuh"

#include <cuda/atomic>

namespace {
using Layer = OnecatHostKvLayerDesc;
using Write = OnecatHostKvWriteDesc;
using Read = OnecatHostKvReadDesc;
using Binding = OnecatHostKvBinding;
using onecat::sm70::check_kernel_launch;
constexpr int kPage = 16;
constexpr int kWarp = 32;
constexpr unsigned kMask = 0xffffffffu;

// A handed-off tail is still readable by this invocation. The other path
// may extend it before the next invocation without changing its block ID.
// The low five bits hold 0 for clean, 1..16 for dirty rows, or this marker.
constexpr unsigned kHandedOff = kPage + 1;
__device__ __forceinline__ unsigned extent(int end, int mode) {
  if (mode == ONECAT_HOSTKV_WRITE_RETAIN ||
      mode == ONECAT_HOSTKV_WRITE_CONTINUE)
    return end;
  if (end == kPage) return 0;
  return mode == ONECAT_HOSTKV_WRITE_HANDOFF ? kHandedOff : unsigned(end);
}
struct Tag {
  uint64_t generation;
  int local;
  // Low 5 bits count private rows that must be preserved on displacement.
  unsigned mark;
};
static_assert(sizeof(Tag) == 16);
enum Word { kEpoch, kCursor, kWindow, kMisses, kPinned, kImported };
enum Counter {
  kHits,
  kLoads,
  kLoadedBytes,
  kWrittenBytes,
  kEvictions,
  kWriteHits,
  kWindowPages,
  kWindowPeak,
  kReadCalls,
  kHitCalls,
  kTailLoads,
  kStagedRows
};

__device__ __forceinline__ void count(const Layer& l, int idx, uint64_t n = 1) {
  if (l.stats && n)
    atomicAdd(reinterpret_cast<unsigned long long*>(l.stats + idx), n);
}

__device__ __forceinline__ int owner(const Layer& l, int b) {
  return b & (l.dcp_size - 1);
}
__device__ __forceinline__ int local_id(const Layer& l, int b) {
  return b >> (l.dcp_size - 1);
}
__device__ __forceinline__ int encoded(const Layer& l, int page) {
  return page * l.dcp_size + l.dcp_rank;
}
__device__ __forceinline__ int split(const Layer& l) {
  return min(*l.boundary, l.hot_count);
}
__device__ __forceinline__ Tag& tag(const Layer& l, int slot) {
  return static_cast<Tag*>(l.tags)[slot];
}
// Different CTAs can pin the same read page or extend a tail. Only the
// mark changes within that pass. Identity changes after the barrier.
using Stamp = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
__device__ __forceinline__ int slot_for(const Layer& l, int id,
                                        unsigned& stamp) {
  int s = l.page_map[id] - 1;
  int b = split(l);
  if (s < (l.lane ? b : 0) || s >= (l.lane ? l.hot_count : b)) return -1;
  Tag& t = tag(l, s);
  if (t.local != id || !t.generation ||
      t.generation != l.bindings[id].generation)
    return -1;
  stamp = Stamp(t.mark).load(cuda::memory_order_relaxed);
  if ((stamp & 31u) == kHandedOff && (stamp & ~31u) != l.state[kEpoch])
    return -1;
  return s;
}

// A temporary mapping is usable only if it was produced in this very
// invocation. No need to clear the full forward map between layers.
__device__ __forceinline__ int window_for(const Layer& l, int id) {
  int i = -1 - l.page_map[id];
  if (i < 0 || i >= static_cast<int>(l.state[kWindow])) return -1;
  return l.scratch[2 * l.local_blocks + i] == id ? l.window_base + i : -1;
}

__device__ __forceinline__ int take_window(const Layer& l, int id) {
  int i = static_cast<int>(atomicAdd(l.state + kWindow, 1u));
  if (i >= l.window_count) {
    __trap();
  }
  l.scratch[2 * l.local_blocks + i] = id;
  l.page_map[id] = -1 - i;
  count(l, kWindowPages);
  if (l.stats)
    atomicMax(reinterpret_cast<unsigned long long*>(l.stats + kWindowPeak),
              static_cast<unsigned long long>(i + 1));
  return l.window_base + i;
}

__global__ void apply_bindings(const Binding* changes, int n, Binding* dst,
                               int blocks, int dcp, int rank) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Binding update = changes[i];
  if (unsigned(update.block) < unsigned(blocks) &&
      (update.block & (dcp - 1)) == rank)
    dst[update.block >> (dcp - 1)] = update;
}

// One warp per shortened block. A stale forward map can point into the
// Lane's partition or to a slot that has since been reassigned.
__global__ void trim_tails(const Binding* trims, Layer first, int main_layers,
                           int layers) {
  Binding c = trims[blockIdx.x];
  if (unsigned(c.block) >= unsigned(first.blocks) ||
      owner(first, c.block) != first.dcp_rank || c.page >= 0 ||
      c.page <= -kPage)
    return;
  int id = local_id(first, c.block);
  if (!c.generation || first.bindings[id].generation != c.generation) return;
  unsigned rows = unsigned(-c.page);
  for (int i = threadIdx.x; i < layers; i += kWarp) {
    int slot = first.page_map[size_t(i) * first.local_blocks + id] - 1;
    int slots = first.boundary[i >= main_layers];
    if (unsigned(slot) >= unsigned(slots)) continue;
    int base = i < main_layers
                   ? i * first.hot_count
                   : main_layers * first.hot_count + (i - main_layers) * slots;
    Tag& t = tag(first, base + slot);
    if (t.local != id || t.generation != c.generation) continue;
    unsigned dirty = t.mark & 31u;
    if (dirty > rows && dirty <= kPage) t.mark = (t.mark & ~31u) | rows;
  }
}

__device__ __forceinline__ void open_epoch(unsigned* state, bool extend) {
  // The low bits are reserved for the dirty extent. An old stamp equal
  // after wrap can at worst force use of the temporary window.
  // The full draft fits in D = batch * (K + 1) * top-k. A step
  // crossing a page must not evict the previous, unverified tail.
  if (!extend) {
    state[kEpoch] = (state[kEpoch] + 32u) ? state[kEpoch] + 32u : 32u;
    state[kPinned] = 0;
  }
  state[kWindow] = 0;
  state[kMisses] = 0;
  state[kImported] = 0;
}

__global__ void begin_layer(unsigned* state, bool extend) {
  open_epoch(state, extend);
}

// Copy a prefix of a page, including independent per-row scales. Using
// the native storage bytes here keeps codecs and rounding out of the cache.
template <bool Store>
__device__ __forceinline__ void transfer(const Layer& l, int page, int pb,
                                         int rows, int lane, int width) {
  if (unsigned(pb) >= unsigned(l.host_pages)) __trap();
  const int d = l.data_bytes, s = l.scale_bytes;
  char* p = static_cast<char*>(l.ram) + int64_t(pb) * (2 * (d + s));
  auto* k =
      reinterpret_cast<uint4*>(static_cast<char*>(l.k) + int64_t(page) * d);
  auto* v =
      reinterpret_cast<uint4*>(static_cast<char*>(l.v) + int64_t(page) * d);
  auto* hk = reinterpret_cast<uint4*>(p);
  auto* hv = reinterpret_cast<uint4*>(p + d);
  for (int j = lane; j < rows * (d / 256); j += width) {
    if constexpr (Store) {
      hk[j] = k[j];
      hv[j] = v[j];
    } else {
      uint4 a = hk[j], b = hv[j];
      k[j] = a;
      v[j] = b;
    }
  }
  if (s && lane < rows) {
    const int64_t i = int64_t(page) * kPage + lane;
    auto* ks = static_cast<uint32_t*>(l.k_scale);
    auto* vs = static_cast<uint32_t*>(l.v_scale);
    auto* hks = reinterpret_cast<uint32_t*>(p + 2 * d);
    auto* hvs = reinterpret_cast<uint32_t*>(p + 2 * d + s);
    if constexpr (Store) {
      hks[lane] = ks[i];
      hvs[lane] = vs[i];
    } else {
      ks[i] = hks[lane];
      vs[i] = hvs[lane];
    }
  }
  if (lane == 0) {
    count(l, Store ? kWrittenBytes : kLoadedBytes, 2 * (d + s) / kPage * rows);
    if (!Store) count(l, rows == kPage ? kLoads : kTailLoads);
  }
}

// Claim only after every hit has been pinned. A claimant owns the mark
// before looking at the old owner. The forward map is just a hint, so
// displaced entries do not require a second, racing invalidation.
__device__ __forceinline__ int claim(const Layer& l, unsigned dirty) {
  int first = l.lane ? split(l) : 0;
  int cap = (l.lane ? l.hot_count : split(l)) - first;
  // A long prefill can miss on many more pages than the entire hot range.
  // Once every position is spoken for, go straight to the read window.
  if (!cap || atomicAdd(l.state + kPinned, 1u) >= unsigned(cap)) return -1;
  unsigned epoch = l.state[kEpoch];
  for (int j = 0; j < cap; ++j) {
    // Skip this pin for the next claimant too.
    int s = first + int(atomicAdd(l.state + kCursor, 1u) % unsigned(cap));
    auto* ptr = &tag(l, s).mark;
    unsigned old = atomicAdd(ptr, 0u);
    if ((old & ~31u) != epoch && atomicCAS(ptr, old, epoch | dirty) == old)
      return (s << 5) | int(old & 31u);
  }
  return -1;
}

// One warp per incoming page. Its former occupant is kept until any
// remaining dirty rows have reached the *old* binding. A recycled native
// block has no such obligation.
__device__ __forceinline__ int place_page(const Layer& l, int id, int rows,
                                          int dirty, int lane) {
  int ticket = lane == 0 ? claim(l, dirty) : -1;
  ticket = __shfl_sync(kMask, ticket, 0);
  int page;
  if (ticket < 0) {
    page = lane == 0 ? take_window(l, id) : 0;
    page = __shfl_sync(kMask, page, 0);
  } else {
    int slot = ticket >> 5;
    page = l.hot_base + slot;
    Tag& old = tag(l, slot);
    int keep = ticket & 31;
    int pb = -1;
    if (!lane && keep && keep <= kPage && old.generation &&
        old.generation == l.bindings[old.local].generation)
      pb = l.bindings[old.local].page;
    pb = __shfl_sync(kMask, pb, 0);
    if (pb >= 0) {
      transfer<true>(l, page, pb, keep, lane, kWarp);
      __syncwarp();
    }
    if (!lane) {
      if (old.generation) count(l, kEvictions);
      old.generation = l.bindings[id].generation;
      old.local = id;
      l.page_map[id] = slot + 1;
    }
  }
  if (rows) transfer<false>(l, page, l.bindings[id].page, rows, lane, kWarp);
  return page;
}

constexpr int kNeedsPage = -2;

__device__ __forceinline__ bool starts_run(Write w, int r, int v) {
  return r == 0 || (v & 15) == 0 || w.logical_slots[r - 1] != v - 1;
}

__device__ __forceinline__ int run_rows(Write w, int r, int v) {
  int n = 1, lim = min(w.rows - r, kPage - (v & 15));
  while (n < lim && w.logical_slots[r + n] == v + n) ++n;
  return n;
}

// Native writer slots are consecutive within a page. All readers of
// mutable tails are on this path. Neither speculative length nor this
// mark publishes a page to the prefix cache.
__device__ __forceinline__ void mark_row(const Layer& l, const Write& w,
                                         int r) {
  int v = w.logical_slots[r];
  int b = v >> 4;
  if (v < 0 || b == l.blocks || owner(l, b) != l.dcp_rank) {
    w.physical_slots[r] = -1;
    return;
  }
  if (b >= l.blocks) __trap();
  if (!l.bindings[local_id(l, b)].generation) __trap();
  if (w.stage_only) {
    w.physical_slots[r] = l.staging_base * kPage + r;
    count(l, kStagedRows);
    return;
  }
  unsigned stamp;
  int s = slot_for(l, local_id(l, b), stamp);
  int row = v & 15;
  w.physical_slots[r] = s < 0 ? kNeedsPage : (l.hot_base + s) * kPage + row;
  if (s < 0 || !starts_run(w, r, v)) return;
  int end = row + run_rows(w, r, v);
  Stamp(tag(l, s).mark)
      .store(l.state[kEpoch] | extent(end, w.writeback),
             cuda::memory_order_relaxed);
  if ((stamp & ~31u) != l.state[kEpoch]) atomicAdd(l.state + kPinned, 1u);
  count(l, kWriteHits);
}

__global__ void mark_writes(Layer l, Write w) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < w.rows) mark_row(l, w, r);
}

// Called by a whole warp.
__device__ __forceinline__ void allocate_run(const Layer& l, const Write& w,
                                             int r, int lane) {
  int v = w.logical_slots[r];
  if (v < 0 || !starts_run(w, r, v) || w.physical_slots[r] != kNeedsPage)
    return;
  int n = run_rows(w, r, v);
  int row = v & 15;
  int dirty = extent(row + n, w.writeback);
  if (!lane && row && l.stats) atomicExch(l.state + kImported, 1u);
  int page = place_page(l, local_id(l, v >> 4), row, dirty, lane);
  if (lane < n) w.physical_slots[r + lane] = page * kPage + row + lane;
}

__global__ void allocate_writes(Layer l, Write w) {
  int r = (blockDim.x * blockIdx.x + threadIdx.x) / kWarp;
  if (r < w.rows) allocate_run(l, w, r, threadIdx.x & 31);
}

// The three passes above for a decode batch, in one CTA: launching them costs
// more than their work. A barrier replaces each kernel boundary, so that no
// slot is claimed before every hit of the batch holds its pin.
constexpr int kOneBlockRows = 128;
constexpr int kOneBlockThreads = 256;

__global__ void prepare_small(Layer l, Write w) {
  const int t = threadIdx.x;
  if (!t) open_epoch(l.state, w.writeback == ONECAT_HOSTKV_WRITE_CONTINUE);
  __syncthreads();
  if (t < w.rows) mark_row(l, w, t);
  if (w.stage_only) return;
  __syncthreads();
  for (int r = t / kWarp; r < w.rows; r += kOneBlockThreads / kWarp) {
    allocate_run(l, w, r, t & 31);
  }
}

// A draft-only Lane chunk writes packed rows. These do not need to be
// assembled into attention pages and never borrow Main's draft slots.
__device__ __forceinline__ void store_staged(const Layer& l, int src, int pb,
                                             int row, int n, int lane) {
  int d = l.data_bytes, s = l.scale_bytes;
  if (unsigned(pb) >= unsigned(l.host_pages)) __trap();
  char* p = static_cast<char*>(l.ram) + int64_t(pb) * 2 * (d + s);
  int vecs = d / 256;
  for (int i = lane; i < n * vecs; i += kWarp) {
    int64_t j = int64_t(src) * vecs + i;
    reinterpret_cast<uint4*>(p)[row * vecs + i] = static_cast<uint4*>(l.k)[j];
    reinterpret_cast<uint4*>(p + d)[row * vecs + i] =
        static_cast<uint4*>(l.v)[j];
  }
  if (s && lane < n) {
    reinterpret_cast<uint32_t*>(p + 2 * d)[row + lane] =
        static_cast<uint32_t*>(l.k_scale)[src + lane];
    reinterpret_cast<uint32_t*>(p + 2 * d + s)[row + lane] =
        static_cast<uint32_t*>(l.v_scale)[src + lane];
  }
  if (!lane) count(l, kWrittenBytes, n * 2 * (d + s) / kPage);
}

// Independent of the read scratch: the writer's slots and bindings remain
// pinned until the transfer stream rejoins this segment. A decode page can
// stay private across steps, but never in a temporary window.
__global__ void write_back(Layer l, Write w) {
  int r = (blockDim.x * blockIdx.x + threadIdx.x) / kWarp;
  int lane = threadIdx.x & 31;
  if (r >= w.rows) return;
  int src = w.physical_slots[r], v = w.logical_slots[r];
  if (src < 0 || !starts_run(w, r, v)) return;
  int n = run_rows(w, r, v), row = v & 15;
  int pb = l.bindings[local_id(l, v >> 4)].page;
  if (w.stage_only) {
    store_staged(l, src, pb, row, n, lane);
    return;
  }
  int page = src >> 4;
  if (page >= l.window_base || w.writeback == ONECAT_HOSTKV_WRITE_HANDOFF ||
      (w.writeback == ONECAT_HOSTKV_WRITE_FULL && row + n == kPage))
    transfer<true>(l, page, pb, row + n, lane, kWarp);
}

// The caller has drained previous users of this partition. Preserve dirty
// rows before moving the boundary and invalidate only these tags.
__global__ void drain(Layer l, int first, int end) {
  int slot = first + blockIdx.x;
  if (slot >= end) return;
  Tag& t = tag(l, slot);
  int rows = t.mark & 31;
  if (rows && rows <= kPage && t.generation &&
      t.generation == l.bindings[t.local].generation)
    transfer<true>(l, l.hot_base + slot, l.bindings[t.local].page, rows,
                   threadIdx.x, blockDim.x);
  __syncthreads();
  if (!threadIdx.x) t = {};
}

// Visit sparse selections, or the entire causal prefix of a row that
// bypassed selection. In particular, a short gated row can still contain
// top-k output from a different graph replay.
template <bool Remap>
__device__ __forceinline__ void visit_row(const Layer& l, const Read& r,
                                          int row, int first, int width) {
  int seq = r.token_to_seq ? r.token_to_seq[row]
                           : find_seq_for_token(row, r.query_start, r.seqs);
  if (unsigned(seq) >= unsigned(r.seqs)) return;
  int len = r.seq_lens[seq];
  int pos = r.query_positions ? r.query_positions[row]
                              : len - (r.query_start[seq + 1] - row);
  int pages = (min(pos + 1, len) + 15) >> 4;
  if (pages <= 0) return;
  bool sparse = r.topk_pages && pages > r.topk;
  int n = sparse ? r.topk : pages;
  int hits = 0;
  for (int p = first; p < n; p += width) {
    int col = sparse ? r.topk_pages[int64_t(row) * r.topk + p] : p;
    if (unsigned(col) >= unsigned(pages) || col >= r.stride) continue;
    int64_t offset = int64_t(seq) * r.stride + col;
    int b = r.block_table[offset];
    int* out = r.read_table + offset;
    if (b == l.blocks) {
      if (!Remap) atomicExch(out, encoded(l, l.dummy));
      continue;
    }
    if (b < 0 || owner(l, b) != l.dcp_rank) {
      if (!Remap) atomicExch(out, -1);
      continue;
    }
    if (b >= l.blocks) __trap();
    int id = local_id(l, b);
    if (Remap) {
      int loc = l.page_map[id];
      atomicExch(out, encoded(l, loc > 0 ? l.hot_base + loc - 1
                                         : l.window_base - 1 - loc));
      continue;
    }
    unsigned stamp;
    int slot = slot_for(l, id, stamp);
    if (slot >= 0) {
      // All duplicate users set the same pin. Preserve the tail extent.
      Tag& t = tag(l, slot);
      unsigned e = l.state[kEpoch];
      if ((stamp & ~31u) != e &&
          (Stamp(t.mark).exchange(e | (stamp & 31u),
                                  cuda::memory_order_relaxed) &
           ~31u) != e)
        atomicAdd(l.state + kPinned, 1u);
      atomicExch(out, encoded(l, l.hot_base + slot));
      ++hits;
      continue;
    }
    int window = window_for(l, id);
    if (window >= 0) {
      atomicExch(out, encoded(l, window));
      continue;
    }
    if (atomicExch(l.scratch + id, 1) == 0) {
      if (!l.bindings[id].generation) __trap();
      unsigned i = atomicAdd(l.state + kMisses, 1u);
      if (i >= unsigned(l.local_blocks)) __trap();
      // A partial read-only miss has no exclusive writer on this path.
      bool partial = (len & 15) && col == (len >> 4);
      l.scratch[l.local_blocks + i] = partial ? ~id : id;
    }
  }
  if (!Remap && l.stats) {
    for (int i = 16; i; i >>= 1) hits += __shfl_down_sync(kMask, hits, i);
    if (!(threadIdx.x & 31)) count(l, kHits, hits);
  }
}

template <bool Remap>
__global__ void read_rows(Layer l, Read r) {
  if (Remap && !l.state[kMisses]) return;
  visit_row<Remap>(l, r, blockIdx.x, threadIdx.x, blockDim.x);
}

// The complete hit set is now pinned. Only cold pages enter this pass.
// Work is bounded by unique local pages, independent of duplicate requests.
__device__ __forceinline__ void fill_pages(const Layer& l) {
  int n = int(l.state[kMisses]);
  if (l.stats && !blockIdx.x && !threadIdx.x) {
    count(l, kReadCalls);
    if (!n && !l.state[kImported]) count(l, kHitCalls);
  }
  int lane = threadIdx.x & 31;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp; i < n;
       i += gridDim.x * blockDim.x / kWarp) {
    int miss = l.scratch[l.local_blocks + i];
    int id = miss < 0 ? ~miss : miss;
    place_page(l, id, kPage, miss < 0 ? kHandedOff : 0, lane);
    if (!lane) l.scratch[id] = 0;
  }
}

__global__ void fill_reads(Layer l) { fill_pages(l); }

// Give single-token decode enough warps for a page-in too. Every row has
// a whole number of warps, including the reduction for the hit counters.
__host__ __device__ constexpr int read_width(int rows) {
  return rows == 1 ? 512 : 128;
}

// A small query group fits in one CTA. All rows complete the pin pass before
// any slot can be reused. Only a group with misses needs the last barrier.
__global__ void resolve_small(Layer l, Read r) {
  int width = read_width(r.rows);
  int row = threadIdx.x / width;
  int first = threadIdx.x % width;
  visit_row<false>(l, r, row, first, width);
  __syncthreads();
  fill_pages(l);
  if (!l.state[kMisses]) return;
  __syncthreads();
  visit_row<true>(l, r, row, first, width);
}

bool valid(const Layer* l) {
  return l && l->k && l->v && l->ram && l->bindings && l->tags && l->page_map &&
         l->state && l->boundary && l->scratch && l->blocks > 0 &&
         l->host_pages > 0 && (l->dcp_size == 1 || l->dcp_size == 2) &&
         unsigned(l->dcp_rank) < unsigned(l->dcp_size) &&
         l->local_blocks >=
             (l->blocks + l->dcp_size - 1 - l->dcp_rank) / l->dcp_size &&
         l->hot_count > 0 && l->window_count > 0 &&
         (l->data_bytes == 8192 || l->data_bytes == 4096 ||
          l->data_bytes == 2048) &&
         (l->scale_bytes == 0 ||
          (l->scale_bytes == 64 && l->k_scale && l->v_scale));
}

bool valid_write(const Write* w) {
  return w && w->rows > 0 && w->physical_slots && w->logical_slots &&
         unsigned(w->writeback) <= ONECAT_HOSTKV_WRITE_CONTINUE;
}

OnecatStatus invalid(const char* reason) {
  onecat::detail::set_last_error(reason);
  return ONECAT_ERR_INVALID_ARG;
}

template <typename F>
OnecatStatus launch(OnecatStream stream, const char* name, F run) {
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess)
    return onecat::detail::check_cuda(guard.err, name);
  run(onecat::detail::unwrap_stream(stream));
  return check_kernel_launch(name);
}
}  // namespace

extern "C" {
OnecatStatus onecat_hostkv_bind(const Binding* changes, int32_t n, Binding* dst,
                                int32_t blocks, int32_t dcp, int32_t rank,
                                OnecatStream stream) {
  if (n == 0) return ONECAT_OK;
  if (n < 0 || !changes || !dst || blocks <= 0 || (dcp != 1 && dcp != 2) ||
      unsigned(rank) >= unsigned(dcp))
    return invalid("hostkv_bind: invalid binding span");
  return launch(stream, "hostkv_bind", [&](cudaStream_t s) {
    apply_bindings<<<(n + 255) / 256, 256, 0, s>>>(changes, n, dst, blocks, dcp,
                                                   rank);
  });
}

OnecatStatus onecat_hostkv_trim(const Binding* trims, int32_t n,
                                const Layer* first, int32_t main_layers,
                                int32_t mtp_layers, OnecatStream stream) {
  if (!n) return ONECAT_OK;
  if (n < 0 || !trims || !valid(first) || first->lane || main_layers <= 0 ||
      mtp_layers < 0)
    return invalid("hostkv_trim: invalid Main tail span");
  return launch(stream, "hostkv_trim", [&](cudaStream_t s) {
    trim_tails<<<n, kWarp, 0, s>>>(trims, *first, main_layers,
                                   main_layers + mtp_layers);
  });
}

OnecatStatus onecat_hostkv_prepare(const Layer* l, const Write* w,
                                   OnecatStream stream) {
  if (!valid(l) || !valid_write(w))
    return invalid("hostkv_prepare: invalid layer or slots");
  return launch(stream, "hostkv_prepare", [&](cudaStream_t s) {
    if (w->rows <= kOneBlockRows) {
      prepare_small<<<1, kOneBlockThreads, 0, s>>>(*l, *w);
      return;
    }
    begin_layer<<<1, 1, 0, s>>>(l->state,
                                w->writeback == ONECAT_HOSTKV_WRITE_CONTINUE);
    mark_writes<<<(w->rows + 127) / 128, 128, 0, s>>>(*l, *w);
    if (!w->stage_only)
      allocate_writes<<<(w->rows + 7) / 8, 256, 0, s>>>(*l, *w);
  });
}

OnecatStatus onecat_hostkv_writeback(const Layer* l, const Write* w,
                                     OnecatStream stream) {
  if (!valid(l) || !valid_write(w))
    return invalid("hostkv_writeback: invalid layer or slots");
  return launch(stream, "hostkv_writeback", [&](cudaStream_t s) {
    write_back<<<(w->rows + 7) / 8, 256, 0, s>>>(*l, *w);
  });
}

OnecatStatus onecat_hostkv_resolve(const Layer* l, const Read* r,
                                   OnecatStream stream) {
  if (!valid(l) || !r || r->rows <= 0 || r->seqs <= 0 || !r->seq_lens ||
      !r->block_table || !r->read_table || r->stride <= 0 ||
      (!r->query_start && (!r->token_to_seq || !r->query_positions)) ||
      (r->topk_pages && r->topk <= 0))
    return invalid("hostkv_resolve: invalid layer or read shape");
  return launch(stream, "hostkv_resolve", [&](cudaStream_t s) {
    if (r->read_only) begin_layer<<<1, 1, 0, s>>>(l->state, false);
    if (r->rows <= 4) {
      int width = read_width(r->rows);
      resolve_small<<<1, r->rows * width, 0, s>>>(*l, *r);
      return;
    }
    int tiles = r->topk_pages ? (r->topk + 31) / 32 : 16;
    int fill = std::min(320, (r->rows * tiles + 7) / 8);
    read_rows<false><<<r->rows, 160, 0, s>>>(*l, *r);
    fill_reads<<<fill, 256, 0, s>>>(*l);
    read_rows<true><<<r->rows, 160, 0, s>>>(*l, *r);
  });
}

OnecatStatus onecat_hostkv_drain(const Layer* l, int32_t first, int32_t end,
                                 OnecatStream stream) {
  if (!valid(l) || first < 0 || end < first || end > l->hot_count)
    return invalid("hostkv_drain: invalid slot range");
  if (first == end) return ONECAT_OK;
  return launch(stream, "hostkv_drain", [&](cudaStream_t s) {
    drain<<<end - first, 256, 0, s>>>(*l, first, end);
  });
}
}  // extern "C"
