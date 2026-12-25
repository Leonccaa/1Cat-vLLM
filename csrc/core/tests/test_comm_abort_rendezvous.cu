// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// `onecat_comm_abort` must wake a rank that waits at the host rendezvous of the copy path: that rank
// runs no kernel that could read the abort word. Needs no card: the group is built by hand and the
// rendezvous is host code.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

#include "comm/nvlink_comm_common.cuh"

int main() {
  using onecat::comm::P2PGroup;
  auto group = std::make_shared<P2PGroup>();
  uint32_t abort_word = 0;
  group->abort_word = &abort_word;

  OnecatCommImpl failing;
  failing.backend = onecat::comm::CommBackend::LOCAL_P2P;
  failing.rank = 1;
  failing.world_size = 2;
  failing.p2p_group = group;

  auto& barrier = group->copy_path.barrier;
  std::promise<int32_t> agreed;
  std::future<int32_t> result = agreed.get_future();
  std::thread waiter([&] { agreed.set_value(barrier.arrive_and_agree(2, 0, true)); });
  // The waiter counts itself under the mutex and releases it only inside the wait.
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(barrier.mu);
      if (barrier.arrived == 1) break;
    }
    std::this_thread::yield();
  }

  const OnecatStatus status = onecat_comm_abort(&failing);
  const bool woken = result.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  if (!woken) barrier.abort(failing.rank);  // release the thread so that the test can end
  waiter.join();
  const int32_t rank = result.get();
  group->abort_word = nullptr;  // not from cudaHostAlloc: the group must not free it

  if (status != ONECAT_OK || !woken || rank != 1 || abort_word != 1u) {
    std::fprintf(stderr, "[FAIL] status=%d woken=%d agreed_rank=%d abort_word=%u\n",
                 static_cast<int>(status), static_cast<int>(woken), rank, abort_word);
    return 1;
  }
  std::printf("[PASS] onecat_comm_abort wakes the rank waiting at the copy-path rendezvous\n");
  return 0;
}
