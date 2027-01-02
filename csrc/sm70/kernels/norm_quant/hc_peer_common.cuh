// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The peer pool of the row-sharded HyperConnection: hc_prefill_peer.cu makes it,
// hc_peer_exchange.cu uses it too.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

struct OnecatHcPeerPoolImpl {
  int32_t device_id;
  int32_t rank;
  int32_t max_rows;
  int32_t hidden_size;
  int64_t bank_elems;
  void* local_alloc;
  uintptr_t rs_ptrs[4];
  uintptr_t ag_ptrs[4];
  uintptr_t rs_sync_ptrs[4];
  uintptr_t ag_sync_ptrs[4];
  uint32_t* rs_ep_ptr;
  uint32_t* ag_ep_ptr;
  uint32_t* bar_ptr;  // hc_peer_exchange.cu: blocks that have come, and how
                      // many had when its last launch ended
  uint64_t rs_epoch;
  uint64_t ag_epoch;
  int32_t least_sms;  // SMs of the smallest of the four cards
};

namespace onecat {
namespace sm70 {

struct HcPeerPtrs4 {
  uintptr_t p0;
  uintptr_t p1;
  uintptr_t p2;
  uintptr_t p3;
};

__device__ __forceinline__ uintptr_t hc_peer_sel(const HcPeerPtrs4& s,
                                                 int idx) {
  return (idx == 0) ? s.p0 : ((idx == 1) ? s.p1 : ((idx == 2) ? s.p2 : s.p3));
}

__device__ __forceinline__ void hc_p2p_st_u32(unsigned* addr, unsigned val) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(addr), "r"(val)
               : "memory");
}

__device__ __forceinline__ unsigned hc_p2p_ld_u32(const unsigned* addr) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(addr)
               : "memory");
  return v;
}

// Once per device, before the first onecat_hc_prefill_peer_exchange.
void hc_peer_exchange_init();

}  // namespace sm70
}  // namespace onecat
