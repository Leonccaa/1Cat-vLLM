// SPDX-License-Identifier: Apache-2.0
// Timing and exactness of onecat_local_topk_fp16 (not a CTest): local Top-K, exact local
// logsumexp, probe, packed rows.
//
// Usage:
//   bench_local_topk topk <device> <vocab> <rows> <top_k> <dist> [reps=20]
//                          [--dump <file> | --compare <file>]
//   bench_local_topk battery <device> (--dump <dir> | --compare <dir>)   every case in one process
// dist: gauss (top logits ~ 16 .. 24), coarse (quarter-step logits, ties at rank K), equal (every
// logit identical), special (gauss with NaN, +-inf, +-0 sprinkled in), few (fewer finite logits than K).
//
// Timing: one CUDA graph of `reps` back-to-back launches, median over 15 replays, reported per
// launch in us. topk --dump writes every
// output of the call (vals, ids, lse, probe, packed) byte for byte; --compare checks the current
// outputs against such a file (produced by another build of the library) bit by bit, and checks
// the Top-K sets, the order and the logsumexp against a CPU reference in any case.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "local_topk_reference.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace local_topk_ref;

#define CHECK_OK(expr)                                                                 \
  do {                                                                                 \
    OnecatStatus _st = (expr);                                                         \
    if (_st != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, #expr, \
                   static_cast<int>(_st), onecat_last_error());                       \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

#define CHECK_CU(expr)                                                              \
  do {                                                                              \
    cudaError_t _e = (expr);                                                        \
    if (_e != cudaSuccess) {                                                        \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__, #expr, \
                   cudaGetErrorString(_e));                                         \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)


struct Device {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  std::vector<void*> live;
  void* alloc(size_t bytes) {
    void* p = nullptr;
    CHECK_OK(onecat_vram_alloc(sess, bytes, &p));
    live.push_back(p);
    return p;
  }
  void free_all() {
    for (void* p : live) onecat_vram_free(sess, p);
    live.clear();
  }
};

// Frees the buffers of one case when the case ends, whichever way it returns.
struct CaseBuffers {
  Device& dev;
  ~CaseBuffers() { dev.free_all(); }
};

Device open_device(int device) {
  Device d;
  CHECK_CU(cudaSetDevice(device));
  CHECK_OK(onecat_session_create(device, &d.sess));
  CHECK_OK(onecat_stream_create(d.sess, 0, &d.stream));
  return d;
}

// Median over replays of a graph holding `reps` launches of `launch`, per launch in us.
template <typename Launch>
double time_graph_us(Device& dev, int reps, Launch launch) {
  launch();
  CHECK_OK(onecat_stream_sync(dev.stream));
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(dev.sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, dev.stream));
  for (int i = 0; i < reps; ++i) launch();
  CHECK_OK(onecat_graph_end_capture(cache, 1, dev.stream));
  for (int w = 0; w < 3; ++w) CHECK_OK(onecat_graph_launch(cache, 1, dev.stream));
  OnecatEvent a = nullptr, b = nullptr;
  CHECK_OK(onecat_event_create(dev.sess, true, &a));
  CHECK_OK(onecat_event_create(dev.sess, true, &b));
  std::vector<double> us;
  for (int i = 0; i < 15; ++i) {
    CHECK_OK(onecat_event_record(a, dev.stream));
    CHECK_OK(onecat_graph_launch(cache, 1, dev.stream));
    CHECK_OK(onecat_event_record(b, dev.stream));
    CHECK_OK(onecat_event_sync(b));
    float t = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(a, b, &t));
    us.push_back(t / reps);
  }
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}


template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void write_vec(FILE* f, const void* p, size_t bytes) {
  const uint64_t n = bytes;
  std::fwrite(&n, 8, 1, f);
  std::fwrite(p, 1, bytes, f);
}

template <typename T>
std::vector<T> read_vec(FILE* f) {
  uint64_t n = 0;
  if (std::fread(&n, 8, 1, f) != 1) std::exit(3);
  std::vector<T> v(n / sizeof(T));
  if (std::fread(v.data(), 1, n, f) != n) std::exit(3);
  return v;
}

int run_topk(Device& dev, int device, int vocab, int rows, int top_k, const std::string& dist,
             int reps, const std::string& dump_path, const std::string& compare_path) {
  TopkCase c{rows, vocab, top_k, make_logits(dist, rows, vocab, top_k), {}};
  Rng rng{0xC0FFEEull};
  for (int r = 0; r < rows; ++r) c.probe_ids.push_back(static_cast<int32_t>(rng.next() % vocab));
  CaseBuffers buffers{dev};
  const int pack_stride = 2 * top_k + 2;
  const size_t rk = static_cast<size_t>(rows) * top_k;
  void* d_logits = dev.alloc(c.logits.size() * 2);
  void* d_vals = dev.alloc(rk * 4);
  void* d_ids = dev.alloc(rk * 4);
  void* d_lse = dev.alloc(rows * 4);
  void* d_probe = dev.alloc(rows * 4);
  void* d_packed = dev.alloc(static_cast<size_t>(rows) * pack_stride * 4);
  void* d_probe_ids = dev.alloc(rows * 4);
  void* d_temps = dev.alloc(rows * 4);
  std::vector<float> temps(rows);
  for (int r = 0; r < rows; ++r) temps[r] = (r % 3 == 0) ? 1.0f : (r % 3 == 1 ? 0.7f : 0.0f);
  CHECK_CU(cudaMemcpy(d_logits, c.logits.data(), c.logits.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_probe_ids, c.probe_ids.data(), rows * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_temps, temps.data(), rows * 4, cudaMemcpyHostToDevice));
  // A copy from pageable memory returns once the data is staged; the DMA may still be running
  // while the call under test launches on its own non-blocking stream.
  CHECK_CU(cudaDeviceSynchronize());
  const auto launch = [&]() {
    OnecatLocalTopkDesc t{};
    t.logits = d_logits;
    t.temperatures = static_cast<const float*>(d_temps);
    t.probe_token_ids = static_cast<const int32_t*>(d_probe_ids);
    t.out_topk_vals = static_cast<float*>(d_vals);
    t.out_topk_ids = static_cast<int32_t*>(d_ids);
    t.out_local_lse = static_cast<float*>(d_lse);
    t.out_probe_vals = static_cast<float*>(d_probe);
    t.out_packed = static_cast<uint32_t*>(d_packed);
    t.num_rows = rows;
    t.local_vocab_size = vocab;
    t.vocab_offset = 0;
    t.k = top_k;
    t.rows_per_seq = 1;
    CHECK_OK(onecat_local_topk_fp16(&t, dev.stream));
  };
  launch();
  CHECK_OK(onecat_stream_sync(dev.stream));
  TopkOutputs o;
  o.vals.resize(rk);
  o.ids.resize(rk);
  o.lse.resize(rows);
  o.probe.resize(rows);
  o.packed.resize(static_cast<size_t>(rows) * pack_stride);
  CHECK_CU(cudaMemcpy(o.vals.data(), d_vals, rk * 4, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(o.ids.data(), d_ids, rk * 4, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(o.lse.data(), d_lse, rows * 4, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(o.probe.data(), d_probe, rows * 4, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaMemcpy(o.packed.data(), d_packed, o.packed.size() * 4, cudaMemcpyDeviceToHost));

  // The kernel takes the temperature into the logsumexp; the CPU reference checks T = 1 rows only.
  TopkCase ref_case = c;
  int failures = 0;
  {
    std::vector<int> t1_rows;
    for (int r = 0; r < rows; ++r) {
      if (temps[r] == 1.0f) t1_rows.push_back(r);
    }
    TopkCase t1{static_cast<int>(t1_rows.size()), vocab, top_k, {}, {}};
    TopkOutputs t1o;
    for (int r : t1_rows) {
      t1.logits.insert(t1.logits.end(), c.logits.begin() + static_cast<size_t>(r) * vocab,
                       c.logits.begin() + static_cast<size_t>(r + 1) * vocab);
      t1.probe_ids.push_back(c.probe_ids[r]);
      t1o.vals.insert(t1o.vals.end(), o.vals.begin() + r * top_k, o.vals.begin() + (r + 1) * top_k);
      t1o.ids.insert(t1o.ids.end(), o.ids.begin() + r * top_k, o.ids.begin() + (r + 1) * top_k);
      t1o.lse.push_back(o.lse[r]);
      t1o.probe.push_back(o.probe[r]);
    }
    failures = check_reference(t1, t1o);
  }
  std::printf("topk dev %d vocab %d rows %d k %d %s: CPU reference %s (%d failures)\n", device, vocab,
              rows, top_k, dist.c_str(), failures == 0 ? "ok" : "FAILED", failures);
  // packed must repeat vals, ids, lse, probe bit for bit
  const int packed_bad = packed_mismatches(o, rows, top_k);
  if (packed_bad != 0) {
    std::printf("  packed rows differ from the separate outputs in %d words\n", packed_bad);
    failures += packed_bad;
  }
  if (!dump_path.empty()) {
    FILE* f = std::fopen(dump_path.c_str(), "wb");
    if (f == nullptr) return 4;
    write_vec(f, o.vals.data(), o.vals.size() * 4);
    write_vec(f, o.ids.data(), o.ids.size() * 4);
    write_vec(f, o.lse.data(), o.lse.size() * 4);
    write_vec(f, o.probe.data(), o.probe.size() * 4);
    write_vec(f, o.packed.data(), o.packed.size() * 4);
    std::fclose(f);
    std::printf("  dumped %s\n", dump_path.c_str());
  }
  if (!compare_path.empty()) {
    FILE* f = std::fopen(compare_path.c_str(), "rb");
    if (f == nullptr) return 4;
    TopkOutputs old;
    old.vals = read_vec<float>(f);
    old.ids = read_vec<int32_t>(f);
    old.lse = read_vec<float>(f);
    old.probe = read_vec<float>(f);
    old.packed = read_vec<uint32_t>(f);
    std::fclose(f);
    const bool same = same_bytes(o.vals, old.vals) && same_bytes(o.ids, old.ids) &&
                      same_bytes(o.lse, old.lse) && same_bytes(o.probe, old.probe) &&
                      same_bytes(o.packed, old.packed);
    std::printf("  bit-identical to %s: %s\n", compare_path.c_str(), same ? "yes" : "NO");
    if (!same) failures += 1;
  }
  if (reps > 0) {
    const double us = time_graph_us(dev, reps, launch);
    std::printf("  %.1f us per launch\n", us);
  }
  return failures == 0 ? 0 : 1;
}

// Every distribution, vocabulary size (aligned, unaligned, small), row count and K, one process.
int run_battery(int device, const std::string& dir, bool dump) {
  Device dev = open_device(device);
  int failures = 0, cases = 0;
  for (const char* dist : {"gauss", "coarse", "equal", "special", "few"}) {
    for (int vocab : {154880, 154883, 77440, 1000, 33}) {
      for (int rows : {1, 7, 16}) {
        for (int k : {1, 16, 40, 64}) {
          const std::string file = dir + "/" + dist + "-" + std::to_string(vocab) + "-" +
                                   std::to_string(rows) + "-" + std::to_string(k) + ".bin";
          failures += run_topk(dev, device, vocab, rows, k, dist, 0, dump ? file : "",
                               dump ? "" : file) != 0;
          ++cases;
        }
      }
    }
  }
  std::printf("battery: %d cases, %d failed\n", cases, failures);
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const auto usage = []() {
    std::fprintf(stderr,
                 "usage: bench_local_topk topk <device> <vocab> <rows> <top_k> <dist> [reps] [--dump f | "
                 "--compare f]\n"
                 "       bench_local_topk battery <device> (--dump dir | --compare dir)\n");
    return 2;
  };
  if (argc < 3) return usage();
  const std::string mode = argv[1];
  std::vector<std::string> pos;
  std::string dump, compare;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dump" && i + 1 < argc) {
      dump = argv[++i];
    } else if (a == "--compare" && i + 1 < argc) {
      compare = argv[++i];
    } else {
      pos.push_back(a);
    }
  }
  const auto arg = [&](size_t i, int fallback) {
    return i < pos.size() ? std::atoi(pos[i].c_str()) : fallback;
  };
  if (mode == "topk" && pos.size() >= 5) {
    Device dev = open_device(arg(0, 0));
    return run_topk(dev, arg(0, 0), arg(1, 0), arg(2, 0), arg(3, 0), pos[4], arg(5, 20), dump,
                    compare);
  }
  if (mode == "battery" && pos.size() >= 1 && (!dump.empty() || !compare.empty())) {
    return run_battery(arg(0, 0), dump.empty() ? compare : dump, !dump.empty());
  }
  return usage();
}
