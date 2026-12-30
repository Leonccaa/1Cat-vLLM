// SPDX-License-Identifier: Apache-2.0
// LOCAL_P2P AllGather stress for TP2/TP4 with the sparse-index candidate
// shape: each row holds 129 64-bit candidates (1032 B) sent as INT32.
//
// Row counts cover the 1-RTT LL path (1/8/96/254 rows), the 16 B aligned
// oneshot path (256 rows) and the unaligned oneshot path whose odd source
// slices land 8 B off a 16 B boundary (255/935/1557 rows), and at TP4 the
// direct path of slices from 1 MiB on (1040 rows). Every burst issues
// several back-to-back AllGathers, alternating eager launches and CUDA graph
// replays, while a spin kernel on a side stream shares the SMs so CTAs and
// warps of one collective progress unevenly. Each 64-bit word encodes
// (round, source rank, index), so stale staging data or bytes taken from
// another CTA's unpublished range are reported with the round they came from.
// A wedged collective (two LL tags in one CTA) fails via the timeout.
// TP4 reuses the same communicators for DCP2's 2048 B Q exchange (with
// self copy) and 2064 B output+LSE exchange (no self copy), twice per burst.
// At last every rank takes its receive buffers in an order of its own, as after
// one rank's buffer has moved: a rank must not write where a peer's was before.
// The same with the sum and the broadcast of large buffers in place.
//
// Usage: test_comm_allgather_stress [--tp 2|4] [--bursts N] [--timeout-s S]
// Exit 77 when fewer than two GPUs are visible.
#include "onecat/comm.h"
#include "onecat/runtime.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kSkip = 77;
constexpr size_t kCandidates = 129;
constexpr size_t kRowBytes = kCandidates * sizeof(uint64_t);
constexpr int kRows[] = {1, 8, 96, 254, 255, 256, 935, 1040, 1557};
constexpr int kDirectRows = 1040;
constexpr int kMaxRows = 1557;
constexpr size_t kInPlace = 655360;  // FP32 numbers; from 524288 on direct
constexpr int kRing = 4;          // back-to-back calls per burst
constexpr int kPairExchange = 0;  // case/graph key outside the AllGather rows

size_t slice_bytes(int rows, int ring) {
  if (rows == kPairExchange) return (ring & 1) == 0 ? 2048u : 2064u;
  return static_cast<size_t>(rows) * kRowBytes;
}

int recv_slices(int rows, int ring, int world) {
  // PairExchange writes the peer payload, followed by self when requested.
  return rows == kPairExchange ? ((ring & 1) == 0 ? 2 : 1) : world;
}

const char* op_name(int rows) {
  return rows == kPairExchange ? "PairExchange" : "AllGather";
}

struct Options {
  int only_tp = 0;
  int bursts = 32;
  int timeout_s = 30;
};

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

__host__ __device__ inline uint32_t mix(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

// Occupies four 256-thread CTAs per SM (<= 32 registers each, so two
// 64-register comm CTAs always fit beside them) until the comm stream writes
// `epoch` or a later one after the burst. A random eighth of the CTAs leave
// early so slots free up unevenly. The cap bounds the spin if a burst wedges.
__global__ __launch_bounds__(256, 8) void sm_contention_kernel(
    const volatile uint32_t* release, uint32_t epoch, uint32_t seed) {
  __shared__ volatile uint32_t s_stop;
  const uint32_t h = mix(blockIdx.x ^ seed);
  const long long cap = ((h & 7u) == 0u)
                            ? 2000LL * static_cast<long long>(1u + (h >> 27))
                            : (1LL << 32);
  if (threadIdx.x == 0) s_stop = 0u;
  __syncthreads();
  const long long t0 = clock64();
  while (s_stop == 0u) {
    if (threadIdx.x == 0 &&
        (static_cast<int32_t>(*release - epoch) >= 0 || clock64() - t0 > cap)) {
      s_stop = 1u;
    }
  }
}

inline uint64_t word(uint32_t round, int src, size_t idx) {
  return (static_cast<uint64_t>(round) << 32) |
         (static_cast<uint64_t>(src) << 24) | static_cast<uint64_t>(idx);
}

const char* path_name(size_t slice_bytes, int world) {
  if ((slice_bytes & 7u) == 0u && (slice_bytes >> 3) <= 32768u) return "LL";
  if (world == 4 && (slice_bytes & 15u) == 0u && slice_bytes >= (1u << 20)) {
    return "direct";
  }
  if ((slice_bytes & 15u) == 0u) return "oneshot-a16";
  return "oneshot-unaligned";
}

struct Rank {
  int dev = 0;
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache graph = nullptr;
  OnecatEvent done = nullptr;
  cudaStream_t side = nullptr;
  int sms = 80;
  void* send[kRing] = {};
  void* recv[kRing] = {};
  uint32_t* release = nullptr;  // device word ending the contention kernel
  uint32_t* h_epoch = nullptr;  // pinned source for `release`
  uint64_t* h_send = nullptr;   // kRing x max slice
  uint8_t* h_recv = nullptr;    // kRing x W x max slice
};

class Group {
 public:
  Group(int world, const Options& opt) : W_(world), opt_(opt), ranks_(world) {}

  bool init() {
    std::vector<OnecatSession> sessions(W_);
    for (int r = 0; r < W_; ++r) {
      Rank& k = ranks_[r];
      k.dev = r;
      REQUIRE_OK(onecat_session_create(r, &k.sess));
      sessions[r] = k.sess;
      k.stream = onecat_session_comm_stream(k.sess);
      REQUIRE(k.stream != nullptr, "rank %d has no comm stream", r);
      REQUIRE_OK(onecat_graph_cache_create(k.sess, &k.graph));
      REQUIRE_OK(onecat_event_create(k.sess, false, &k.done));
      REQUIRE_CUDA(cudaSetDevice(r));
      REQUIRE_CUDA(cudaStreamCreateWithFlags(&k.side, cudaStreamNonBlocking));
      REQUIRE_CUDA(
          cudaDeviceGetAttribute(&k.sms, cudaDevAttrMultiProcessorCount, r));
      for (int i = 0; i < kRing; ++i) {
        REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxRows * kRowBytes, &k.send[i]));
        REQUIRE_OK(
            onecat_vram_alloc(k.sess, W_ * kMaxRows * kRowBytes, &k.recv[i]));
      }
      void* rel = nullptr;
      void* he = nullptr;
      void* hs = nullptr;
      void* hr = nullptr;
      REQUIRE_OK(onecat_vram_alloc(k.sess, sizeof(uint32_t), &rel));
      REQUIRE_OK(onecat_memset_async(rel, 0, sizeof(uint32_t), k.stream));
      REQUIRE_OK(onecat_stream_sync(k.stream));
      REQUIRE_OK(onecat_pinned_alloc(&he, sizeof(uint32_t)));
      REQUIRE_OK(onecat_pinned_alloc(&hs, kRing * kMaxRows * kRowBytes));
      REQUIRE_OK(onecat_pinned_alloc(&hr, kRing * W_ * kMaxRows * kRowBytes));
      k.release = static_cast<uint32_t*>(rel);
      k.h_epoch = static_cast<uint32_t*>(he);
      k.h_send = static_cast<uint64_t*>(hs);
      k.h_recv = static_cast<uint8_t*>(hr);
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
      if (k.side) {
        (void)cudaSetDevice(k.dev);
        (void)cudaStreamDestroy(k.side);
      }
      for (int i = 0; i < kRing; ++i) {
        if (k.send[i]) onecat_vram_free(k.sess, k.send[i]);
        if (k.recv[i]) onecat_vram_free(k.sess, k.recv[i]);
      }
      if (k.release) onecat_vram_free(k.sess, k.release);
      if (k.h_epoch) (void)onecat_pinned_free(k.h_epoch);
      if (k.h_send) (void)onecat_pinned_free(k.h_send);
      if (k.h_recv) (void)onecat_pinned_free(k.h_recv);
      if (k.done) onecat_event_destroy(k.done);
      if (k.graph) onecat_graph_cache_destroy(k.graph);
      if (k.sess) onecat_session_destroy(k.sess);
    }
  }

  bool run_case(int rows) {
    int bursts = (rows == 1) ? opt_.bursts * 8 : opt_.bursts;
    if (rows == kPairExchange) {
      if (bursts < 2) bursts = 2;  // Exercise both eager and graph replay.
      std::printf(
          "  TP%d PairExchange 2048/2064 B peer=rank^1 bursts=%d x %d\n", W_,
          bursts, kRing);
    } else {
      const size_t slice = slice_bytes(rows, 0);
      std::printf("  TP%d rows=%4d slice=%7zu B path=%-17s bursts=%d x %d\n",
                  W_, rows, slice, path_name(slice, W_), bursts, kRing);
    }
    std::fflush(stdout);
    // Rounds stay unique across cases so stale data is attributable.
    const uint32_t base = next_round_;
    next_round_ += static_cast<uint32_t>(bursts) * kRing;
    return on_all_ranks([&](int r) { return rank_loop(r, rows, bursts, base); });
  }

  bool run_own_order(int rows) {
    std::printf("  TP%d rows=%4d slice=%7zu B path=%-17s own buffer order\n",
                W_, rows, slice_bytes(rows, 0),
                path_name(slice_bytes(rows, 0), W_));
    std::fflush(stdout);
    const uint32_t base = next_round_;
    next_round_ += 2 * kRing;
    return on_all_ranks([&](int r) { return own_order(r, rows, base); });
  }

  bool run_own_order_in_place(bool sum) {
    std::printf("  TP%d %s of %zu B in place, own buffer order\n", W_,
                sum ? "sum" : "broadcast", kInPlace * 4);
    std::fflush(stdout);
    return on_all_ranks([&](int r) { return own_order_in_place(r, sum); });
  }

 private:
  template <class F>
  bool on_all_ranks(F f) {
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int r = 0; r < W_; ++r) {
      threads.emplace_back([&, r] {
        if (!f(r)) ok.store(false);
      });
    }
    for (auto& t : threads) t.join();
    return ok.load();
  }

  // One AllGather a call. In the first calls all ranks take the same buffer,
  // then rank r the one r places further on.
  bool own_order(int r, int rows, uint32_t base) {
    Rank& k = ranks_[r];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(k.dev));
    const size_t slice = slice_bytes(rows, 0);
    bool ok = true;
    for (int c = 0; c < 2 * kRing; ++c) {
      const int i = c < kRing ? c : (c + r) % kRing;
      const uint32_t round = base + static_cast<uint32_t>(c);
      uint64_t* hs = k.h_send + static_cast<size_t>(i) * kMaxRows * kCandidates;
      for (size_t j = 0; j < slice / sizeof(uint64_t); ++j) {
        hs[j] = word(round, r, j);
      }
      REQUIRE_OK(onecat_memcpy_h2d_async(k.send[i], hs, slice, k.stream));
      REQUIRE_OK(onecat_memset_async(k.recv[i], 0xEE, W_ * slice, k.stream));
      REQUIRE_OK(onecat_comm_all_gather(k.comm, k.send[i], k.recv[i],
                                        slice / sizeof(int32_t),
                                        ONECAT_DTYPE_INT32, k.stream));
      REQUIRE_OK(onecat_memcpy_d2h_async(
          k.h_recv + static_cast<size_t>(i) * W_ * kMaxRows * kRowBytes,
          k.recv[i], W_ * slice, k.stream));
      REQUIRE_OK(onecat_event_record(k.done, k.stream));
      if (!wait_done(k, rows, c, false)) return false;
      ok = verify(k, r, rows, c, i, false, round) && ok;
    }
    return ok;
  }

  // A sum of FP32 numbers, or a broadcast from the last rank, in place in
  // buffers that every rank takes in an order of its own.
  bool own_order_in_place(int r, bool sum) {
    Rank& k = ranks_[r];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(k.dev));
    auto* hs = reinterpret_cast<float*>(k.h_send);
    const auto* hr = reinterpret_cast<const float*>(k.h_recv);
    // Small whole numbers: their sums are exact.
    const auto value = [](int src, int c, size_t j) {
      return static_cast<float>((src + 1) * 1000 + c * 100 +
                                static_cast<int>(j % 97));
    };
    for (int c = 0; c < 2 * kRing; ++c) {
      void* buf = k.recv[c < kRing ? c : (c + r) % kRing];
      for (size_t j = 0; j < kInPlace; ++j) hs[j] = value(r, c, j);
      REQUIRE_OK(onecat_memcpy_h2d_async(buf, hs, kInPlace * 4, k.stream));
      if (sum) {
        REQUIRE_OK(onecat_comm_all_reduce(k.comm, buf, buf, kInPlace,
                                          ONECAT_DTYPE_FP32, k.stream));
      } else {
        REQUIRE_OK(
            onecat_comm_broadcast(k.comm, buf, kInPlace * 4, W_ - 1, k.stream));
      }
      REQUIRE_OK(
          onecat_memcpy_d2h_async(k.h_recv, buf, kInPlace * 4, k.stream));
      REQUIRE_OK(onecat_event_record(k.done, k.stream));
      if (!wait_done(k, kDirectRows, c, false)) return false;
      size_t bad = 0;
      for (size_t j = 0; j < kInPlace; ++j) {
        float want = value(W_ - 1, c, j);
        for (int p = 0; sum && p < W_ - 1; ++p) want += value(p, c, j);
        bad += hr[j] != want;
      }
      REQUIRE(bad == 0, "TP%d rank %d %s call %d: %zu of %zu numbers wrong", W_,
              r, sum ? "sum" : "broadcast", c, bad, kInPlace);
    }
    return true;
  }

  bool launch_burst(Rank& k, int r, int rows) {
    for (int i = 0; i < kRing; ++i) {
      const size_t slice = slice_bytes(rows, i);
      if (rows == kPairExchange) {
        auto* recv = static_cast<uint8_t*>(k.recv[i]);
        void* self_dst = recv_slices(rows, i, W_) == 2 ? recv + slice : nullptr;
        REQUIRE_OK(onecat_comm_pair_exchange(k.comm, k.send[i], recv, self_dst,
                                             slice, r ^ 1, k.stream));
      } else {
        REQUIRE_OK(onecat_comm_all_gather(k.comm, k.send[i], k.recv[i],
                                          slice / sizeof(int32_t),
                                          ONECAT_DTYPE_INT32, k.stream));
      }
    }
    return true;
  }

  bool rank_loop(int r, int rows, int bursts, uint32_t base) {
    Rank& k = ranks_[r];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(k.dev));
    const uint64_t key = static_cast<uint64_t>(rows);
    // Capture runs no work, so ranks may capture independently.
    REQUIRE_OK(onecat_graph_begin_capture(k.graph, k.stream));
    const bool captured = launch_burst(k, r, rows);
    REQUIRE_OK(onecat_graph_end_capture(k.graph, key, k.stream));
    REQUIRE(captured, "%s graph capture, first slice=%zu B", op_name(rows),
            slice_bytes(rows, 0));

    for (int b = 0; b < bursts; ++b) {
      const bool graph = (b & 1) != 0;
      const uint32_t round0 = base + static_cast<uint32_t>(b) * kRing;
      const uint32_t epoch = round0 + 1u;  // nonzero, unique per burst
      const uint32_t h = mix(round0 * 31u + static_cast<uint32_t>(r));
      // For PairExchange load only one side of each pair, swapping sides
      // every eager/graph cycle.
      const bool contend =
          rows == kPairExchange ? ((r ^ (b / 2)) & 1) == 0 : (h & 3u) != 0u;
      if (contend) {
        sm_contention_kernel<<<k.sms * 4, 256, 0, k.side>>>(k.release, epoch,
                                                            h);
        REQUIRE_CUDA(cudaGetLastError());
      }
      for (int i = 0; i < kRing; ++i) {
        const size_t slice = slice_bytes(rows, i);
        uint64_t* hs =
            k.h_send + static_cast<size_t>(i) * kMaxRows * kCandidates;
        for (size_t j = 0; j < slice / sizeof(uint64_t); ++j) {
          hs[j] = word(round0 + i, r, j);
        }
        REQUIRE_OK(onecat_memcpy_h2d_async(k.send[i], hs, slice, k.stream));
        REQUIRE_OK(onecat_memset_async(
            k.recv[i], 0xEE, recv_slices(rows, i, W_) * slice, k.stream));
      }
      if (graph) {
        REQUIRE_OK(onecat_graph_launch(k.graph, key, k.stream));
      } else if (!launch_burst(k, r, rows)) {
        return false;
      }
      *k.h_epoch = epoch;
      REQUIRE_OK(onecat_memcpy_h2d_async(k.release, k.h_epoch, sizeof(uint32_t),
                                         k.stream));
      for (int i = 0; i < kRing; ++i) {
        REQUIRE_OK(onecat_memcpy_d2h_async(
            k.h_recv + static_cast<size_t>(i) * W_ * kMaxRows * kRowBytes,
            k.recv[i], recv_slices(rows, i, W_) * slice_bytes(rows, i),
            k.stream));
      }
      REQUIRE_OK(onecat_event_record(k.done, k.stream));
      if (!wait_done(k, rows, b, graph)) return false;
      for (int i = 0; i < kRing; ++i) {
        if (!verify(k, r, rows, b, i, graph, round0 + i)) return false;
      }
    }
    REQUIRE_CUDA(cudaStreamSynchronize(k.side));
    return true;
  }

  bool wait_done(Rank& k, int rows, int burst, bool graph) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(opt_.timeout_s);
    for (;;) {
      bool ready = false;
      REQUIRE_OK(onecat_event_query(k.done, &ready));
      if (ready) return true;
      if (std::chrono::steady_clock::now() > deadline) {
        // A spinning collective cannot be cancelled; report and exit.
        std::fprintf(stderr,
                     "[FAIL] TP%d rank %d %s first slice=%zu B burst=%d %s: "
                     "did not finish within %d s (stuck LL tag or barrier)\n",
                     W_, k.dev, op_name(rows), slice_bytes(rows, 0), burst,
                     graph ? "graph" : "eager", opt_.timeout_s);
        std::fflush(stderr);
        std::_Exit(1);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  bool verify(const Rank& k, int r, int rows, int burst, int ring, bool graph,
              uint32_t round) {
    const size_t slice = slice_bytes(rows, ring);
    const uint8_t* base =
        k.h_recv + static_cast<size_t>(ring) * W_ * kMaxRows * kRowBytes;
    for (int p = 0; p < recv_slices(rows, ring, W_); ++p) {
      const int src = rows == kPairExchange ? (p == 0 ? (r ^ 1) : r) : p;
      const uint8_t* got = base + static_cast<size_t>(p) * slice;
      size_t bad = 0, first = 0;
      uint64_t first_word = 0;
      for (size_t j = 0; j < slice / sizeof(uint64_t); ++j) {
        const uint64_t want = word(round, src, j);
        uint64_t have = 0;
        std::memcpy(&have, got + j * 8u, 8u);
        if (have == want) continue;
        for (int b = 0; b < 8; ++b) {
          if (((have ^ want) >> (8 * b)) & 0xFFu) {
            if (bad == 0) {
              first = j * 8u + static_cast<size_t>(b);
              first_word = have;
            }
            ++bad;
          }
        }
      }
      REQUIRE(bad == 0,
              "TP%d rank %d %s slice=%zu B burst=%d ring=%d %s src=%d: %zu "
              "bad bytes, first at slice byte %zu (word %zu) = 0x%016llx, "
              "expected round %u -> found round %u src %u idx %u",
              W_, r, op_name(rows), slice, burst, ring,
              graph ? "graph" : "eager", src, bad, first, first / 8u,
              static_cast<unsigned long long>(first_word), round,
              static_cast<unsigned>(first_word >> 32),
              static_cast<unsigned>((first_word >> 24) & 0xFFu),
              static_cast<unsigned>(first_word & 0xFFFFFFu));
    }
    return true;
  }

  int W_;
  Options opt_;
  std::vector<Rank> ranks_;
  uint32_t next_round_ = 1;
};

bool run_tp(int W, const Options& opt) {
  Group g(W, opt);
  if (!g.init()) return false;
  for (int rows : kRows) {
    if (!g.run_case(rows)) return false;
  }
  bool ok = g.run_own_order(kDirectRows);
  ok = g.run_own_order_in_place(true) && ok;
  ok = g.run_own_order_in_place(false) && ok;
  if (!ok) return false;
  std::printf("[PASS] TP%d LOCAL_P2P AllGather stress\n", W);
  if (W == 4) {
    if (!g.run_case(kPairExchange)) return false;
    std::printf("[PASS] TP4 LOCAL_P2P PairExchange stress\n");
  }
  return true;
}

bool parse(int argc, char** argv, Options* opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) return false;
    const int v = std::atoi(argv[++i]);
    if (a == "--tp" && (v == 2 || v == 4)) {
      opt->only_tp = v;
    } else if (a == "--bursts" && v > 0) {
      opt->bursts = v;
    } else if (a == "--timeout-s" && v > 0) {
      opt->timeout_s = v;
    } else {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!parse(argc, argv, &opt)) {
    std::fprintf(stderr, "usage: %s [--tp 2|4] [--bursts N] [--timeout-s S]\n",
                 argv[0]);
    return 2;
  }
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < 2) {
    std::printf("[SKIP] need >= 2 GPUs (found %d)\n", devices);
    return kSkip;
  }
  bool ran = false;
  for (int W : {2, 4}) {
    if ((opt.only_tp != 0 && opt.only_tp != W) || devices < W) continue;
    ran = true;
    if (!run_tp(W, opt)) break;
  }
  if (!ran) {
    std::printf("[SKIP] requested TP%d needs %d GPUs (found %d)\n", opt.only_tp,
                opt.only_tp, devices);
    return kSkip;
  }
  if (g_failures.load() != 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures.load());
    return 1;
  }
  std::printf("=== LOCAL_P2P communication stress PASSED ===\n");
  return 0;
}
