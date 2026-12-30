// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Many rounds of the exchanges that wait for each other with flags
// (p2p_block_barrier, p2p_pair_barrier, or the last block's word in the sandwich
// step), each round with other values than the ones before. If a flag reached a
// peer before the data it stands for, that peer would take values of an earlier
// round. What a round has to give comes from the same exchange
// after three rounds with the same values, when every buffer on the way holds
// them already.
//
// Usage: test_exchange_rounds [--tp 2|4] [--rounds N]
// Exit 77 when fewer than two GPUs are visible.
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kSkip = 77;
// A buffer between two ranks serves every second round, so the values in it are
// never the round's own.
constexpr int kPatterns = 5;
constexpr int kSyncEvery = 64;

enum class Kind {
  kSum,
  kNorm,
  kSegment,
  kWide,
  kSandwich,
  kPair,
  kAllToAll,
  kBroadcast
};

struct Case {
  const char* name;
  Kind kind;
  int rows;
  int hidden;
  int offset;  // elements by which the buffer misses the 16 byte grid
};

constexpr Case kCases[] = {
    {"AllReduce, one shot", Kind::kSum, 32, 2048, 1},
    {"AllReduce, in chunks", Kind::kSum, 1024, 2048, 0},
    {"AllReduce, in chunks, unaligned", Kind::kSum, 160, 2048, 1},
    {"norm", Kind::kNorm, 72, 2048, 0},
    {"norm", Kind::kNorm, 512, 2048, 0},
    {"norm of 5,120", Kind::kNorm, 72, 5120, 0},
    {"norm of 5,120", Kind::kNorm, 512, 5120, 0},
    {"segment norm", Kind::kSegment, 72, 3072, 0},
    {"segment norm", Kind::kSegment, 512, 3072, 0},
    {"wide residual", Kind::kWide, 72, 3072, 0},
    {"wide residual", Kind::kWide, 512, 3072, 0},
    {"sandwich norm", Kind::kSandwich, 72, 3072, 0},
    {"sandwich norm", Kind::kSandwich, 512, 3072, 0},
    {"pair exchange, one turn", Kind::kPair, 512, 1024, 0},
    {"pair exchange, eight turns", Kind::kPair, 4096, 1024, 0},
    {"all-to-all", Kind::kAllToAll, 2048, 1024, 0},
    {"broadcast", Kind::kBroadcast, 2048, 1024, 0},
};
constexpr int kStreams = 3;  // of the wide residual
constexpr size_t kMaxElems = size_t{512} * 5120 * 6 + 8;

std::atomic<int> g_failures{0};

#define REQUIRE(cond, ...)                                               \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
      std::fprintf(stderr, __VA_ARGS__);                                 \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error()); \
      ++g_failures;                                                      \
      return false;                                                      \
    }                                                                    \
  } while (0)
#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK, "%s", #expr)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess, "%s", #expr)

inline uint32_t mix(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

// Small whole numbers, so that sums do not depend on their order.
__global__ void fill_kernel(__half* dst, size_t count, int rank, int pattern) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const int v =
        static_cast<int>((i * 7u + i / 2048u * 3u + pattern * 37u + rank * 5u) %
                         61u) -
        30;
    dst[i] = __float2half(static_cast<float>(v));
  }
}

__global__ void count_wrong_kernel(const __half* got, const __half* want,
                                   size_t count, uint32_t* wrong) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t mine = 0u;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    mine += (__half_as_ushort(got[i]) != __half_as_ushort(want[i])) ? 1u : 0u;
  }
  if (mine != 0u) atomicAdd(wrong, mine);
}

// Makes one rank arrive later than the others.
__global__ void wait_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

struct Rank {
  int id = 0;
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  __half* work = nullptr;
  __half* start[kPatterns] = {};
  __half* want[kPatterns] = {};
  __half* weight = nullptr;
  float* logits = nullptr;
  uint32_t* wrong = nullptr;
};

class Group {
 public:
  Group(int world, int rounds) : W_(world), rounds_(rounds), ranks_(world) {}

  bool init() {
    std::vector<OnecatSession> sessions(W_);
    const size_t bytes = kMaxElems * sizeof(__half);
    for (int r = 0; r < W_; ++r) {
      Rank& k = ranks_[r];
      k.id = r;
      REQUIRE_OK(onecat_session_create(r, &k.sess));
      sessions[r] = k.sess;
      k.stream = onecat_session_comm_stream(k.sess);
      REQUIRE_CUDA(cudaSetDevice(r));
      REQUIRE_OK(alloc(k, &k.work, bytes));
      for (int p = 0; p < kPatterns; ++p) {
        REQUIRE_OK(alloc(k, &k.start[p], bytes));
        REQUIRE_OK(alloc(k, &k.want[p], bytes));
        fill_kernel<<<256, 256>>>(k.start[p], kMaxElems, r, p);
      }
      REQUIRE_OK(alloc(k, &k.weight, 8192 * sizeof(__half)));
      REQUIRE_OK(alloc(k, &k.logits, kStreams * sizeof(float)));
      REQUIRE_OK(
          alloc(k, &k.wrong, static_cast<size_t>(rounds_) * sizeof(uint32_t)));
      const std::vector<__half> ones(8192, __float2half(1.0f));
      const std::vector<float> even(kStreams, 0.25f);
      REQUIRE_CUDA(cudaMemcpy(k.weight, ones.data(), 8192 * sizeof(__half),
                              cudaMemcpyHostToDevice));
      REQUIRE_CUDA(cudaMemcpy(k.logits, even.data(), kStreams * sizeof(float),
                              cudaMemcpyHostToDevice));
      REQUIRE_CUDA(cudaDeviceSynchronize());
    }
    std::vector<OnecatComm> comms(W_, nullptr);
    REQUIRE_OK(onecat_comm_create_local_p2p(sessions.data(), W_, comms.data()));
    for (int r = 0; r < W_; ++r) ranks_[r].comm = comms[r];
    std::printf("TP%d: nvlink=%d\n", W_, onecat_comm_has_nvlink_p2p(comms[0]));
    return true;
  }

  ~Group() {
    for (Rank& k : ranks_) {
      if (k.comm) onecat_comm_destroy(k.comm);
      if (k.sess) {
        std::vector<void*> all = {k.work, k.weight, k.logits, k.wrong};
        all.insert(all.end(), k.start, k.start + kPatterns);
        all.insert(all.end(), k.want, k.want + kPatterns);
        for (void* p : all) {
          if (p) onecat_vram_free(k.sess, p);
        }
        onecat_session_destroy(k.sess);
      }
    }
  }

  bool run_case(const Case& c) {
    std::atomic<bool> ok{true};
    not_here_.store(false);
    std::vector<std::thread> threads;
    for (int r = 0; r < W_; ++r) {
      threads.emplace_back([&, r] {
        if (!rank_loop(r, c)) ok.store(false);
      });
    }
    for (auto& t : threads) t.join();
    const char* said = not_here_.load() ? "need NVLink"
                       : ok.load()      ? "ok"
                                        : "WRONG";
    std::printf("  TP%d %-32s %5d rows: %d rounds %s\n", W_, c.name, c.rows,
                rounds_, said);
    std::fflush(stdout);
    return ok.load();
  }

 private:
  template <typename T>
  OnecatStatus alloc(Rank& k, T** out, size_t bytes) {
    void* p = nullptr;
    const OnecatStatus st = onecat_vram_alloc(k.sess, bytes, &p);
    *out = static_cast<T*>(p);
    return st;
  }

  static size_t elems(const Case& c) {
    const size_t one =
        static_cast<size_t>(c.rows) * static_cast<size_t>(c.hidden);
    switch (c.kind) {
      case Kind::kSum:
      case Kind::kBroadcast:
        return one;
      case Kind::kWide:
        return one * (1 + kStreams + 2);
      default:
        return one * 2;
    }
  }

  OnecatStatus exchange(Rank& k, const Case& c) {
    const size_t one =
        static_cast<size_t>(c.rows) * static_cast<size_t>(c.hidden);
    __half* const a = k.work + c.offset;
    __half* const b = a + one;
    switch (c.kind) {
      case Kind::kSum:
        return onecat_comm_all_reduce(k.comm, a, a, one, ONECAT_DTYPE_FP16,
                                      k.stream);
      case Kind::kNorm: {
        OnecatCommRmsNormDesc d{};
        d.hidden_inout = a;
        d.residual_inout = b;
        d.norm_weight = k.weight;
        d.num_tokens = c.rows;
        d.hidden_size = c.hidden;
        d.eps = 1e-5f;
        return onecat_comm_prefill_push_rs_rms_norm_ag_fp16(k.comm, &d,
                                                            k.stream);
      }
      case Kind::kSegment: {
        OnecatCommSegmentRmsDesc d{};
        d.hidden_inout = a;
        d.residual_inout = b;
        d.norm_weight = k.weight;
        d.num_tokens = c.rows;
        d.hidden_size = c.hidden;
        d.eps = 1e-5f;
        d.sp_residual = true;
        return onecat_comm_all_reduce_segment_rms_fp16(k.comm, &d, k.stream);
      }
      case Kind::kWide: {
        OnecatCommWideResDesc d{};
        d.update_partial = a;
        d.streams_in = b;
        d.streams_out = b;
        d.write_logit = k.logits;
        d.retention_logit = k.logits;
        d.read_logit1 = k.logits;
        d.norm_weight1 = k.weight;
        d.out1 = b + kStreams * one;
        d.read_logit2 = k.logits;
        d.norm_weight2 = k.weight;
        d.out2 = b + (kStreams + 1) * one;
        d.num_tokens = c.rows;
        d.num_streams = kStreams;
        d.hidden_size = c.hidden;
        d.max_forget = 0.9f;
        d.eps1 = 1e-5f;
        d.eps2 = 1e-5f;
        return onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(k.comm, &d,
                                                                    k.stream);
      }
      case Kind::kPair:
        return onecat_comm_pair_exchange(k.comm, a, b, nullptr,
                                         one * sizeof(__half), k.id ^ 1,
                                         k.stream);
      case Kind::kAllToAll:
        return onecat_comm_all_to_all(k.comm, a, b, one / W_,
                                      ONECAT_DTYPE_FP16, k.stream);
      case Kind::kBroadcast:
        return onecat_comm_broadcast(k.comm, a, one * sizeof(__half), 0,
                                     k.stream);
      default: {
        OnecatCommSandwichNormDesc d{};
        d.hidden_inout = a;
        d.residual_inout = b;
        d.post_norm_weight = k.weight;
        d.next_norm_weight = k.weight;
        d.num_tokens = c.rows;
        d.hidden_size = c.hidden;
        d.post_eps = 1e-5f;
        d.next_eps = 1e-5f;
        return onecat_comm_prefill_sandwich_norm_fp16(k.comm, &d, k.stream);
      }
    }
  }

  bool rank_loop(int r, const Case& c) {
    Rank& k = ranks_[r];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(r));
    const size_t count = elems(c);
    const size_t bytes = count * sizeof(__half);
    const int blocks =
        static_cast<int>(std::min<size_t>(320, (count + 255) / 256));
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    for (int p = 0; p < kPatterns; ++p) {
      for (int i = 0; i < 4; ++i) {
        REQUIRE_OK(onecat_memcpy_d2d_async(k.work + c.offset, k.start[p], bytes,
                                           k.stream));
        const OnecatStatus st = exchange(k, c);
        if (st == ONECAT_ERR_UNSUPPORTED && p == 0 && i == 0) {
          not_here_.store(true);
          return true;
        }
        REQUIRE_OK(st);
      }
      REQUIRE_OK(onecat_memcpy_d2d_async(k.want[p], k.work + c.offset, bytes,
                                         k.stream));
    }
    REQUIRE_OK(
        onecat_memset_async(k.wrong, 0, rounds_ * sizeof(uint32_t), k.stream));
    // Values of another round have to be seen: at least a third of the numbers
    // differ.
    count_wrong_kernel<<<blocks, 256, 0, cs>>>(k.want[0], k.want[kPatterns - 2],
                                               count, k.wrong);
    uint32_t apart = 0u;
    REQUIRE_OK(
        onecat_memcpy_d2h_async(&apart, k.wrong, sizeof(uint32_t), k.stream));
    REQUIRE_OK(onecat_memset_async(k.wrong, 0, sizeof(uint32_t), k.stream));
    REQUIRE_OK(onecat_stream_sync(k.stream));
    REQUIRE(apart > count / 3,
            "%s: only %u of %zu numbers differ between two rounds", c.name,
            apart, count);

    for (int n = 0; n < rounds_; ++n) {
      const int p = n % kPatterns;
      REQUIRE_OK(onecat_memcpy_d2d_async(k.work + c.offset, k.start[p], bytes,
                                         k.stream));
      const uint32_t h =
          mix(static_cast<uint32_t>(n) * 31u + static_cast<uint32_t>(r));
      if ((h & 3u) == 0u) wait_kernel<<<1, 1, 0, cs>>>((h >> 8) % 30000u);
      REQUIRE_OK(exchange(k, c));
      count_wrong_kernel<<<blocks, 256, 0, cs>>>(k.work + c.offset, k.want[p],
                                                 count, k.wrong + n);
      REQUIRE_CUDA(cudaGetLastError());
      if (n % kSyncEvery == kSyncEvery - 1)
        REQUIRE_OK(onecat_stream_sync(k.stream));
    }
    std::vector<uint32_t> wrong(rounds_);
    REQUIRE_OK(onecat_stream_sync(k.stream));
    REQUIRE_CUDA(cudaMemcpy(wrong.data(), k.wrong,
                            wrong.size() * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
    int bad = 0, first = -1;
    for (int n = 0; n < rounds_; ++n) {
      if (wrong[n] == 0u) continue;
      if (first < 0) first = n;
      ++bad;
    }
    REQUIRE(bad == 0,
            "TP%d rank %d %s, %d rows: %d of %d rounds wrong, the first is "
            "round %d with %u of %zu numbers",
            W_, r, c.name, c.rows, bad, rounds_, first, wrong[first], count);
    return true;
  }

  int W_;
  int rounds_;
  std::vector<Rank> ranks_;
  std::atomic<bool> not_here_{false};
};

}  // namespace

int main(int argc, char** argv) {
  int only_tp = 0;
  int rounds = 400;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--tp") only_tp = std::atoi(argv[i + 1]);
    if (a == "--rounds") rounds = std::max(1, std::atoi(argv[i + 1]));
  }
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < 2) {
    std::printf("[SKIP] need >= 2 GPUs (found %d)\n", devices);
    return kSkip;
  }
  for (int W : {2, 4}) {
    if ((only_tp != 0 && only_tp != W) || devices < W) continue;
    Group g(W, rounds);
    if (!g.init()) break;
    for (const Case& c : kCases) (void)g.run_case(c);
  }
  if (g_failures.load() != 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures.load());
    return 1;
  }
  std::printf("=== exchange rounds PASSED ===\n");
  return 0;
}
