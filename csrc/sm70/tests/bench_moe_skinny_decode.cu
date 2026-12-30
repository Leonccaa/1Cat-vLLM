// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Measurement (not a correctness test): the single-pass skinny NVFP4 MoE decode
// path (compact plan, W13 + SwiGLU, W2 + reduce, shared add) with the
// GLM-5.3-Flash shapes, on one card, at 1 .. 512 token rows (the decode range of
// the path), with the FP8 scale raster.
//
// Why a separate tool: the decode kernels read a new expert per routed slot, so
// their time depends on the number of DISTINCT experts of a call, not on the
// row count. The tool replays real routings (`--routes`), draws random ones or
// lets every token pick the same experts (`--shared`, the least number of
// groups a call can have), times every call as a CUDA graph and prints the
// distinct experts and the weight bytes it reads, so the result can be put
// against the DRAM roof. `--eager` launches each call once without a graph (for
// ncu); `--dump` writes the outputs for a byte-wise A/B between two builds.
//
// `--ab` measures the two-halves route of the grouped forward inside one
// process: every call is captured on the copy stream of the session, which has
// no fork/join resources and so runs the groups on one stream (A), and on a
// stream that has them (B); the two graphs are timed in the order A B B A and
// their outputs compared byte for byte. The line of a row count says whether
// the split rule of this build splits the call.
//
// Weights are reproducible random bytes in the packed format (the time does not
// depend on the values); the outputs are only compared against another build of
// the same tool or, with `--ab`, between the two streams. A compared output
// that is mostly NaN or zero ends the tool with an error.
//
// Usage: bench_moe_skinny_decode [--routes file] [--shared] [--rows R[,R...]]
//                                [--calls N] [--reps n] [--eager] [--ab]
//                                [--per-call] [--dump file] [--shape H I E K]
//                                [--device N]
// Routes file: one call per line, `<rows> <id>,<id>,...` (rows * K ids,
// token-major).

#include "tests/moe_nvfp4_fixture.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "kernels/moe/skinny_moe_nvfp4_split.cuh"

namespace {

using namespace moe_fixture;
using namespace onecat::sm70::nvfp4_moe_detail;

struct Shape {
  int hidden = 4096;  // GLM-5.3-Flash config.json
  int inter = 2048;
  int experts = 288;
  int top_k = 8;
};
constexpr size_t kWorkspaceBytes = 512ull << 20;

struct Call {
  int rows;
  std::vector<int32_t> ids;  // rows * K, token-major
};

std::vector<Call> read_routes(const char* path, const Shape& s, int rows,
                              int max_calls) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path);
    std::exit(2);
  }
  std::vector<Call> calls;
  std::string line;
  while (std::getline(in, line) && static_cast<int>(calls.size()) < max_calls) {
    std::istringstream ls(line);
    int r = 0;
    std::string ids;
    if (!(ls >> r >> ids) || r != rows) continue;
    Call c{r, {}};
    std::stringstream is(ids);
    std::string tok;
    while (std::getline(is, tok, ',')) c.ids.push_back(std::atoi(tok.c_str()));
    if (static_cast<int>(c.ids.size()) != rows * s.top_k) {
      std::fprintf(stderr, "route line with %zu ids for %d rows (K=%d)\n",
                   c.ids.size(), rows, s.top_k);
      std::exit(2);
    }
    calls.push_back(std::move(c));
  }
  return calls;
}

// Reproducible random routing: K distinct experts per token.
std::vector<Call> random_routes(const Shape& s, int rows, int n_calls) {
  std::mt19937 rng(12345u + static_cast<uint32_t>(rows));
  std::vector<Call> calls;
  std::vector<int> pool(s.experts);
  for (int i = 0; i < n_calls; ++i) {
    Call c{rows, {}};
    for (int t = 0; t < rows; ++t) {
      std::iota(pool.begin(), pool.end(), 0);
      for (int k = 0; k < s.top_k; ++k) {
        std::swap(pool[k], pool[k + rng() % (s.experts - k)]);
        c.ids.push_back(pool[k]);
      }
    }
    calls.push_back(std::move(c));
  }
  return calls;
}

// Every token of a call picks the same K experts (spread over the expert
// range, another set per call): K groups, each with all rows.
std::vector<Call> shared_routes(const Shape& s, int rows, int n_calls) {
  std::vector<Call> calls;
  for (int i = 0; i < n_calls; ++i) {
    Call c{rows, {}};
    for (int t = 0; t < rows; ++t)
      for (int k = 0; k < s.top_k; ++k)
        c.ids.push_back((i + k * (s.experts / s.top_k)) % s.experts);
    calls.push_back(std::move(c));
  }
  return calls;
}

std::vector<int> parse_rows(const std::string& list) {
  std::vector<int> rows;
  std::stringstream in(list);
  std::string tok;
  while (std::getline(in, tok, ',')) rows.push_back(std::atoi(tok.c_str()));
  return rows;
}

// One call captured as a CUDA graph on `stream`.
struct CapturedCall {
  OnecatStream stream;
  OnecatGraphCache cache = nullptr;
  template <typename Fn>
  CapturedCall(OnecatSession sess, OnecatStream on, Fn&& launch) : stream(on) {
    launch(stream);  // first launch outside the graph (function attributes)
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_OK(onecat_graph_cache_create(sess, &cache));
    CHECK_OK(onecat_graph_begin_capture(cache, stream));
    launch(stream);
    CHECK_OK(onecat_graph_end_capture(cache, 1, stream));
    for (int i = 0; i < 10; ++i)
      CHECK_OK(onecat_graph_launch(cache, 1, stream));
    CHECK_OK(onecat_stream_sync(stream));
  }
  ~CapturedCall() { onecat_graph_cache_destroy(cache); }
  CapturedCall(const CapturedCall&) = delete;
  CapturedCall& operator=(const CapturedCall&) = delete;
};

// Median of `reps` single graph launches, microseconds.
double median_launch_us(const CapturedCall& call, int reps, OnecatEvent a,
                        OnecatEvent b) {
  std::vector<double> us;
  for (int i = 0; i < reps; ++i) {
    CHECK_OK(onecat_event_record(a, call.stream));
    CHECK_OK(onecat_graph_launch(call.cache, 1, call.stream));
    CHECK_OK(onecat_event_record(b, call.stream));
    CHECK_OK(onecat_event_sync(b));
    float t = 0;
    CHECK_OK(onecat_event_elapsed_us(a, b, &t));
    us.push_back(t);
  }
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

std::vector<uint16_t> read_fp16(const void* device, size_t n) {
  std::vector<uint16_t> host(n);
  CHECK_CU(cudaMemcpy(host.data(), device, n * 2, cudaMemcpyDeviceToHost));
  return host;
}

// The output of a call that is compared byte for byte, here or between two
// builds. Ends the tool when the comparison could not find a difference.
std::vector<uint16_t> read_comparable_output(const void* device, size_t n,
                                             int rows, size_t call) {
  std::vector<uint16_t> host = read_fp16(device, n);
  if (!output_is_comparable(host.data(), n)) {
    std::fprintf(stderr,
                 "rows %d call %zu: %zu of %zu output values are finite and "
                 "non-zero, too few to compare the output byte for byte\n",
                 rows, call, count_finite_nonzero(host.data(), n), n);
    std::exit(1);
  }
  return host;
}

}  // namespace

int main(int argc, char** argv) {
  const char* routes_path = nullptr;
  const char* dump_path = nullptr;
  Shape s;
  std::vector<int> row_counts = {7};
  int n_calls = 21, reps = 50, device = 0;
  bool eager = false, ab = false, per_call = false, shared = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--routes" && i + 1 < argc) routes_path = argv[++i];
    else if (a == "--rows" && i + 1 < argc) row_counts = parse_rows(argv[++i]);
    else if (a == "--calls" && i + 1 < argc) n_calls = std::atoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
    else if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
    else if (a == "--eager") eager = true;
    else if (a == "--ab") ab = true;
    else if (a == "--per-call") per_call = true;
    else if (a == "--shared") shared = true;
    else if (a == "--shape" && i + 4 < argc) {
      s.hidden = std::atoi(argv[++i]);
      s.inter = std::atoi(argv[++i]);
      s.experts = std::atoi(argv[++i]);
      s.top_k = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (ab && (eager || dump_path != nullptr)) {
    std::fprintf(stderr, "--ab times graphs and compares its two streams: "
                         "not with --eager or --dump\n");
    return 2;
  }
  if (shared && routes_path != nullptr) {
    std::fprintf(stderr, "--shared and --routes both set the routing\n");
    return 2;
  }
  int max_rows = 0;
  for (int rows : row_counts) {
    if (rows < 1 || rows > 512) {
      std::fprintf(stderr, "rows %d outside the decode range 1 .. 512\n", rows);
      return 2;
    }
    max_rows = std::max(max_rows, rows);
  }
  if (dump_path != nullptr && row_counts.size() != 1) {
    std::fprintf(stderr, "--dump writes the outputs of one row count\n");
    return 2;
  }

  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(device, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  if (info.sm_major != 7 || info.sm_minor != 0) {
    std::fprintf(stderr, "Volta only: this tool feeds the QPN2 / VEC4 layout (sm_%d%d)\n",
                 info.sm_major, info.sm_minor);
    return 2;
  }

  int status = 0;
  {  // the buffers go before the session they were allocated from
    // Per-expert bytes: codes H*2I/2 and I*H/2, one FP8 scale per 16 weights.
    const size_t w13_codes = static_cast<size_t>(s.experts) * 2 * s.inter * s.hidden / 2;
    const size_t w13_scales = static_cast<size_t>(s.experts) * 2 * s.inter * s.hidden / 16;
    const size_t w2_codes = static_cast<size_t>(s.experts) * s.hidden * s.inter / 2;
    const size_t w2_scales = static_cast<size_t>(s.experts) * s.hidden * s.inter / 16;
    DevBuf d_w13(sess, w13_codes), d_s13(sess, w13_scales);
    DevBuf d_w2(sess, w2_codes), d_s2(sess, w2_scales);
    DevBuf d_gs13(sess, s.experts * 4), d_gs2(sess, s.experts * 4);
    DevBuf d_ws(sess, kWorkspaceBytes);
    fill_bytes(d_w13.ptr, w13_codes);
    fill_scale_bytes(d_s13.ptr, w13_scales);
    fill_bytes(d_w2.ptr, w2_codes);
    fill_scale_bytes(d_s2.ptr, w2_scales);
    fill_uniform<float>(d_gs13.ptr, s.experts, 0.02f, 0.15f);
    fill_uniform<float>(d_gs2.ptr, s.experts, 0.02f, 0.15f);

    const size_t x_max = static_cast<size_t>(max_rows) * s.hidden;
    const size_t slots_max = static_cast<size_t>(max_rows) * s.top_k;
    DevBuf d_x(sess, x_max * 2), d_shared(sess, x_max * 2), d_out(sess, x_max * 2);
    DevBuf d_ids(sess, slots_max * 4), d_wts(sess, slots_max * 4);
    fill_uniform<__half>(d_x.ptr, x_max, -1.0f, 1.0f);
    fill_uniform<__half>(d_shared.ptr, x_max, -0.1f, 0.1f);
    fill_uniform<float>(d_wts.ptr, slots_max, 0.1f, 1.0f);
    CHECK_CU(cudaDeviceSynchronize());

    OnecatMoeNvfp4GroupedDesc gd{};
    gd.hidden_states = d_x.ptr;
    gd.w13_codes = d_w13.ptr;
    gd.w13_scales = d_s13.ptr;
    gd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
    gd.w13_global_scale_host = 1.0f;
    gd.w2_codes = d_w2.ptr;
    gd.w2_scales = d_s2.ptr;
    gd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
    gd.w2_global_scale_host = 1.0f;
    gd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
    gd.expert_weights = static_cast<const float*>(d_wts.ptr);
    gd.shared_out = d_shared.ptr;
    gd.output = d_out.ptr;
    gd.workspace = d_ws.ptr;
    gd.workspace_bytes = d_ws.bytes;
    gd.num_experts = s.experts;
    gd.top_k = s.top_k;
    gd.hidden_size = s.hidden;
    gd.intermediate_size = s.inter;
    gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    gd.vec4_interleaved = true;
    const auto launch = [&](OnecatStream on) {
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, on));
    };

    // Bytes one expert costs: codes plus one FP8 scale per 16 weights.
    const double w13_codes_bytes = static_cast<double>(2 * s.inter) * s.hidden / 2;
    const double w2_codes_bytes = static_cast<double>(s.hidden) * s.inter / 2;
    const double expert_mb =
        (w13_codes_bytes + w2_codes_bytes) * (1.0 + 1.0 / 8) / 1e6;

    OnecatEvent ev_a = nullptr, ev_b = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev_a));
    CHECK_OK(onecat_event_create(sess, true, &ev_b));
    // The copy stream of a session has no fork/join resources: the unsplit
    // route of the same call.
    OnecatStream plain_stream = onecat_session_copy_stream(sess);
    std::vector<uint16_t> dumped;
    for (int rows : row_counts) {
      const std::vector<Call> calls =
          routes_path ? read_routes(routes_path, s, rows, n_calls)
                      : (shared ? shared_routes(s, rows, n_calls)
                                : random_routes(s, rows, n_calls));
      if (calls.empty()) {
        std::fprintf(stderr, "no calls with %d rows\n", rows);
        status = 2;
        break;
      }
      gd.num_tokens = rows;
      const size_t x_n = static_cast<size_t>(rows) * s.hidden;
      const size_t ids_bytes = static_cast<size_t>(rows) * s.top_k * 4;
      const double n = static_cast<double>(calls.size());

      if (ab) {
        // The rule as the library asks it for the stream that can branch.
        const int slots = rows * s.top_k;
        const int max_groups = std::min(slots, s.experts);
        const DecodeWorkspaceLayout layout =
            decode_workspace_layout(slots, s.experts, max_groups, s.inter);
        const bool splits = decide_group_split(
            GroupSplitQuery{true, rows, s.hidden, s.inter, s.top_k, max_groups, true,
                            d_ws.bytes - layout.w2},
            info.sm_count);
        double sum[4] = {0, 0, 0, 0}, sum_distinct = 0;  // A, B, B, A
        size_t different = 0, finite = 0, values = 0;
        for (size_t i = 0; i < calls.size(); ++i) {
          CHECK_OK(onecat_memcpy_h2d_async(d_ids.ptr, calls[i].ids.data(), ids_bytes, stream));
          CHECK_OK(onecat_stream_sync(stream));
          const std::set<int> distinct(calls[i].ids.begin(), calls[i].ids.end());
          const CapturedCall plain(sess, plain_stream, launch);
          const std::vector<uint16_t> out_plain =
              read_comparable_output(d_out.ptr, x_n, rows, i);
          // NaN in FP16: an output the second graph leaves unwritten differs
          fill_device(d_out.ptr, 0xFF, x_n * 2);
          const CapturedCall branching(sess, stream, launch);
          const std::vector<uint16_t> out_branching = read_fp16(d_out.ptr, x_n);
          different += out_plain != out_branching;
          finite += count_finite_nonzero(out_plain.data(), x_n);
          values += x_n;
          const double us[4] = {median_launch_us(plain, reps, ev_a, ev_b),
                                median_launch_us(branching, reps, ev_a, ev_b),
                                median_launch_us(branching, reps, ev_a, ev_b),
                                median_launch_us(plain, reps, ev_a, ev_b)};
          for (int j = 0; j < 4; ++j) sum[j] += us[j];
          sum_distinct += static_cast<double>(distinct.size());
          if (per_call)
            std::printf("  call %zu distinct %zu: A %.1f %.1f | B %.1f %.1f | B/A %+.1f %%\n",
                        i, distinct.size(), us[0], us[3], us[1], us[2],
                        ((us[1] + us[2]) / (us[0] + us[3]) - 1.0) * 100.0);
        }
        std::printf("ab shape %d/%d/%d/%d %s rows %d calls %zu distinct %.1f: A %.1f %.1f | "
                    "B %.1f %.1f | B/A %+.1f %% | split %s | bytes %s (finite %zu of %zu)\n",
                    s.hidden, s.inter, s.experts, s.top_k,
                    routes_path ? "replay" : (shared ? "shared" : "random"), rows,
                    calls.size(), sum_distinct / n, sum[0] / n, sum[3] / n, sum[1] / n,
                    sum[2] / n, ((sum[1] + sum[2]) / (sum[0] + sum[3]) - 1.0) * 100.0,
                    splits ? "yes" : "no", different == 0 ? "identical" : "DIFFERENT",
                    finite, values);
        std::fflush(stdout);
        if (different != 0) status = 1;
        continue;
      }

      double sum_us = 0, sum_distinct = 0;
      std::printf("rows %d, %zu calls, %s\n", rows, calls.size(),
                  eager ? "eager" : "CUDA graph, median of reps");
      std::printf("  call distinct_experts time_us weight_MB GBps\n");
      for (size_t i = 0; i < calls.size(); ++i) {
        CHECK_OK(onecat_memcpy_h2d_async(d_ids.ptr, calls[i].ids.data(), ids_bytes, stream));
        CHECK_OK(onecat_stream_sync(stream));
        const std::set<int> distinct(calls[i].ids.begin(), calls[i].ids.end());
        double us = 0;
        if (eager) {
          launch(stream);
          CHECK_OK(onecat_stream_sync(stream));
        } else {
          const CapturedCall call(sess, stream, launch);
          us = median_launch_us(call, reps, ev_a, ev_b);
        }
        const double mb = distinct.size() * expert_mb;
        std::printf("  %4zu %3zu %9.1f %8.1f %7.1f\n", i, distinct.size(), us, mb,
                    us > 0 ? mb * 1e-3 / (us * 1e-6) : 0.0);
        sum_us += us;
        sum_distinct += static_cast<double>(distinct.size());
        if (dump_path != nullptr) {
          const std::vector<uint16_t> host =
              read_comparable_output(d_out.ptr, x_n, rows, i);
          dumped.insert(dumped.end(), host.begin(), host.end());
        }
      }
      const double mean_mb = sum_distinct / n * expert_mb;
      std::printf("MEAN distinct %.1f time_us %.1f weight_MB %.1f GBps %.1f\n",
                  sum_distinct / n, sum_us / n, mean_mb,
                  sum_us > 0 ? mean_mb * 1e-3 / (sum_us / n * 1e-6) : 0.0);
    }
    onecat_event_destroy(ev_a);
    onecat_event_destroy(ev_b);
    if (dump_path != nullptr && status == 0) {
      FILE* f = std::fopen(dump_path, "wb");
      if (f == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", dump_path);
        status = 2;
      } else {
        std::fwrite(dumped.data(), 2, dumped.size(), f);
        std::printf("dump: %zu of %zu output values are finite and non-zero\n",
                    count_finite_nonzero(dumped.data(), dumped.size()), dumped.size());
        std::fclose(f);
      }
    }
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return status;
}
