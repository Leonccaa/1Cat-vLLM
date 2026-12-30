// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L0 paged VRAM: device memory built from physical pieces with the CUDA
// virtual memory API, so a finished allocation can still hand back pieces (dead tensors in the
// middle of a weight arena) or read them from another GPU (tensors every rank holds the same).
// Addresses never change. The caller says where pieces must begin: mapping one for four GPUs takes the
// driver about as long whatever its size. The driver API is loaded with dlopen, as in sm_partition.cpp.
#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include "runtime/internal.hpp"

namespace {

constexpr size_t kPage = 2ull << 20;       // a piece is a multiple of this
constexpr size_t kMaxPiece = 128ull << 20;

struct VmmApi {
  bool ok = false;
  decltype(&cuDeviceGetAttribute) attribute = nullptr;
  decltype(&cuMemAddressReserve) reserve = nullptr;
  decltype(&cuMemAddressFree) unreserve = nullptr;
  decltype(&cuMemCreate) create = nullptr;
  decltype(&cuMemRelease) release = nullptr;
  decltype(&cuMemMap) map = nullptr;
  decltype(&cuMemUnmap) unmap = nullptr;
  decltype(&cuMemSetAccess) set_access = nullptr;
};

template <typename Fn>
bool load(void* lib, const char* name, Fn& fn) noexcept {
  fn = reinterpret_cast<Fn>(dlsym(lib, name));
  return fn != nullptr;
}

const VmmApi& api() {
  static const VmmApi a = [] {
    VmmApi v;
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    v.ok = lib != nullptr &&
           load(lib, "cuDeviceGetAttribute", v.attribute) &&
           load(lib, "cuMemAddressReserve", v.reserve) &&
           load(lib, "cuMemAddressFree", v.unreserve) &&
           load(lib, "cuMemCreate", v.create) &&
           load(lib, "cuMemRelease", v.release) &&
           load(lib, "cuMemMap", v.map) && load(lib, "cuMemUnmap", v.unmap) &&
           load(lib, "cuMemSetAccess", v.set_access);
    return v;
  }();
  return a;
}

// Physical memory of one piece; lives until the last address range that maps it lets go.
struct Phys {
  CUmemGenericAllocationHandle handle = 0;
  ~Phys() {
    if (handle != 0) {
      (void)api().release(handle);
    }
  }
};

struct Piece {
  size_t begin = 0;  // offset in the range
  size_t bytes = 0;
  std::shared_ptr<Phys> phys;  // null: nothing mapped there
};

struct PagedRange {
  int device = -1;
  size_t bytes = 0;
  std::vector<CUmemAccessDesc> access;
  std::vector<Piece> pieces;
};

std::mutex g_mu;
std::map<uintptr_t, PagedRange> g_ranges;  // by base address

OnecatStatus check_cu(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) {
    return ONECAT_OK;
  }
  onecat::detail::set_last_error("%s failed (CUDA driver error %d)", what,
                                 static_cast<int>(r));
  return r == CUDA_ERROR_OUT_OF_MEMORY ? ONECAT_ERR_OOM : ONECAT_ERR_CUDA;
}

// Maps `phys` as piece `p`; nobody may touch it before allow_access.
OnecatStatus map_piece(Piece& p, uintptr_t base, std::shared_ptr<Phys> phys) {
  const OnecatStatus st =
      check_cu(api().map(base + p.begin, p.bytes, 0, phys->handle, 0), "cuMemMap");
  if (st == ONECAT_OK) {
    p.phys = std::move(phys);
  }
  return st;
}

OnecatStatus allow_access(PagedRange& range, uintptr_t va, size_t bytes) {
  return check_cu(
      api().set_access(va, bytes, range.access.data(), range.access.size()),
      "cuMemSetAccess");
}

OnecatStatus unmap_piece(Piece& p, uintptr_t base) {
  if (!p.phys) {
    return ONECAT_OK;
  }
  const OnecatStatus st =
      check_cu(api().unmap(base + p.begin, p.bytes), "cuMemUnmap");
  if (st == ONECAT_OK) {
    p.phys.reset();
  }
  return st;
}

void destroy(uintptr_t base, PagedRange& range) {
  for (Piece& p : range.pieces) {
    (void)unmap_piece(p, base);
  }
  (void)api().unreserve(base, range.bytes);
}

std::map<uintptr_t, PagedRange>::iterator find_range(uintptr_t p) {
  auto it = g_ranges.upper_bound(p);
  if (it == g_ranges.begin()) {
    return g_ranges.end();
  }
  --it;
  return p < it->first + it->second.bytes ? it : g_ranges.end();
}

// Indices [first, last) of the pieces wholly inside [lo, hi) of the range.
std::pair<size_t, size_t> pieces_inside(const PagedRange& range, size_t lo, size_t hi) {
  const auto& all = range.pieces;
  const auto first = std::partition_point(all.begin(), all.end(), [&](const Piece& p) { return p.begin < lo; });
  const auto last = std::partition_point(first, all.end(), [&](const Piece& p) { return p.begin + p.bytes <= hi; });
  return {static_cast<size_t>(first - all.begin()), static_cast<size_t>(last - all.begin())};
}

}  // namespace

namespace onecat::detail {

bool free_paged_vram(void* ptr) {
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  int device = 0;
  {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_ranges.find(base);
    if (it == g_ranges.end()) {
      return false;
    }
    device = it->second.device;
  }
  {
    // cudaFree waits for the kernels that still use the memory, cuMemUnmap does not
    // promise it. Not under the lock: such a kernel may wait for a rank that frees too.
    ScopedDevice sd(device);
    (void)cudaDeviceSynchronize();
  }
  std::lock_guard<std::mutex> lock(g_mu);
  const auto it = g_ranges.find(base);
  if (it != g_ranges.end()) {
    destroy(it->first, it->second);
    g_ranges.erase(it);
  }
  return true;
}

}  // namespace onecat::detail

extern "C" {

OnecatStatus onecat_vram_alloc_paged(OnecatSession sess, size_t nbytes,
                                     const size_t* cuts, int32_t num_cuts,
                                     void** out_ptr) {
  if (!sess || !out_ptr || nbytes == 0 || num_cuts < 0 || (num_cuts > 0 && !cuts)) {
    onecat::detail::set_last_error("onecat_vram_alloc_paged: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  const int dev = onecat::detail::unwrap_device(sess);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  int supported = 0;
  if (!api().ok ||
      api().attribute(&supported,
                      CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                      dev) != CUDA_SUCCESS ||
      supported == 0) {
    onecat::detail::set_last_error(
        "onecat_vram_alloc_paged: no virtual memory API on device %d", dev);
    return ONECAT_ERR_UNSUPPORTED;
  }
  PagedRange range;
  range.device = dev;
  int devices = 0;
  ONECAT_CUDA_CHECK(cudaGetDeviceCount(&devices));
  for (int d = 0; d < devices; ++d) {
    int peer = d == dev;
    if (!peer) {
      ONECAT_CUDA_CHECK(cudaDeviceCanAccessPeer(&peer, d, dev));
    }
    if (peer != 0) {
      CUmemAccessDesc desc{};
      desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      desc.location.id = d;
      desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      range.access.push_back(desc);
    }
  }
  range.bytes = (nbytes + kPage - 1) / kPage * kPage;
  size_t at = 0;
  for (int32_t c = 0; c <= num_cuts; ++c) {
    const size_t cut = c < num_cuts ? cuts[c] : range.bytes;
    if (cut % kPage != 0 || cut < at || cut > range.bytes) {
      onecat::detail::set_last_error("onecat_vram_alloc_paged: cut %d at %zu", static_cast<int>(c), cut);
      return ONECAT_ERR_INVALID_ARG;
    }
    for (; at < cut; at += range.pieces.back().bytes) {
      Piece p;
      p.begin = at;
      p.bytes = std::min(cut - at, kMaxPiece);
      range.pieces.push_back(std::move(p));
    }
  }
  CUdeviceptr base = 0;
  OnecatStatus st = check_cu(api().reserve(&base, range.bytes, 0, 0, 0),
                             "cuMemAddressReserve");
  if (st != ONECAT_OK) {
    return st;
  }
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  for (Piece& p : range.pieces) {
    auto phys = std::make_shared<Phys>();
    st = check_cu(api().create(&phys->handle, p.bytes, &prop, 0), "cuMemCreate");
    if (st == ONECAT_OK) {
      st = map_piece(p, base, std::move(phys));
    }
    if (st != ONECAT_OK) {
      break;
    }
  }
  if (st == ONECAT_OK) {
    st = allow_access(range, base, range.bytes);
  }
  if (st != ONECAT_OK) {
    destroy(base, range);
    return st;
  }
  std::lock_guard<std::mutex> lock(g_mu);
  g_ranges.emplace(base, std::move(range));
  *out_ptr = reinterpret_cast<void*>(base);
  return ONECAT_OK;
}

OnecatStatus onecat_vram_release_pages(void* ptr, size_t nbytes,
                                       size_t* out_released) {
  if (!ptr || !out_released) {
    onecat::detail::set_last_error("onecat_vram_release_pages: NULL pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_released = 0;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard<std::mutex> lock(g_mu);
  auto it = find_range(lo);
  if (it == g_ranges.end()) {
    return ONECAT_OK;  // not paged: nothing can be handed back
  }
  auto& [base, range] = *it;
  const auto [first, last] = pieces_inside(range, lo - base, lo - base + nbytes);
  for (size_t i = first; i < last; ++i) {
    Piece& p = range.pieces[i];
    const size_t held = p.phys ? p.bytes : 0;
    const OnecatStatus st = unmap_piece(p, base);
    if (st != ONECAT_OK) {
      return st;
    }
    *out_released += held;
  }
  return ONECAT_OK;
}

OnecatStatus onecat_vram_share_pages(void* const* bases, int32_t world,
                                     int32_t rank, size_t offset, size_t nbytes,
                                     size_t* out_released) {
  if (!bases || !out_released || world <= 0 || rank < 0 || rank >= world) {
    onecat::detail::set_last_error("onecat_vram_share_pages: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_released = 0;
  std::lock_guard<std::mutex> lock(g_mu);
  std::vector<PagedRange*> ranges;
  for (int32_t r = 0; r < world; ++r) {
    auto it = g_ranges.find(reinterpret_cast<uintptr_t>(bases[r]));
    if (it == g_ranges.end() || it->second.bytes < offset + nbytes) {
      return ONECAT_OK;  // a rank without paged memory: everybody keeps a copy
    }
    ranges.push_back(&it->second);
  }
  PagedRange& mine = *ranges[rank];
  // Whoever reads this rank's range must reach every owner's memory, or the mapping would fail.
  for (const PagedRange* r : ranges) {
    for (const CUmemAccessDesc& reader : mine.access) {
      const auto same = [&](const CUmemAccessDesc& d) { return d.location.id == reader.location.id; };
      if (std::none_of(r->access.begin(), r->access.end(), same)) {
        return ONECAT_OK;
      }
    }
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(bases[rank]);
  const auto inside = pieces_inside(mine, offset, offset + nbytes);
  const size_t first = inside.first;
  // As many pieces for each owner; a rank whose memory is cut in another way shares nothing.
  const size_t count = (inside.second - first) / world * world;
  for (const PagedRange* r : ranges) {
    const auto other = pieces_inside(*r, offset, offset + nbytes);
    bool same = other == inside;
    for (size_t i = first; same && i < inside.second; ++i) {
      same = r->pieces[i].begin == mine.pieces[i].begin && r->pieces[i].bytes == mine.pieces[i].bytes;
    }
    if (!same) {
      return ONECAT_OK;
    }
  }
  for (size_t i = first; i < first + count; ++i) {
    const int32_t owner = static_cast<int32_t>((i - first) % world);
    std::shared_ptr<Phys> phys = ranges[owner]->pieces[i].phys;
    if (owner == rank || !phys) {
      continue;
    }
    Piece& p = mine.pieces[i];
    OnecatStatus st = unmap_piece(p, base);
    if (st == ONECAT_OK) {
      st = map_piece(p, base, std::move(phys));
    }
    if (st == ONECAT_OK) {
      st = allow_access(mine, base + p.begin, p.bytes);
    }
    if (st != ONECAT_OK) {
      return st;
    }
    *out_released += p.bytes;
  }
  return ONECAT_OK;
}

}  // extern "C"
