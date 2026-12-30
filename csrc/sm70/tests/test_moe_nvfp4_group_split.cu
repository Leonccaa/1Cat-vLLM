// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The decode path of onecat_moe_nvfp4_grouped_forward runs the routed expert
// groups as two halves on two streams when one W13 launch needs more than one
// wave of blocks. This test checks that the split is taken where it is meant to
// be and only there, that it is joined, and that it changes nothing.
//
// Split taken and joined: the call is captured into a CUDA graph (raw capture
// on the stream, so the graph can be read back) and the graph is inspected. A
// call on a stream with fork/join resources must give a graph with one root
// (the plan kernel), one sink (the last kernel), at least one node with two
// successors (the fork), at least one with two predecessors (the join) and two
// kernels more than the same call on a stream without those resources, which
// stays one chain. A missing fork or join, or a split that is never taken,
// changes that shape. A call that is launched directly stays on its stream: the
// plan it leaves has one window.
//
// Where the split is expected is derived here, not read from the rule: the
// measured bands (2 to 8 rows for H 3072 and more when the plan can hold 16
// groups; from 144 rows for H 3072 and more and from 224 rows below, when the
// plan can hold 32 groups), the
// least number of groups of a call (top_k: the experts of one token are
// distinct) against the groups one wave of the W13 launch holds (SMs x
// resident blocks / blocks of one group, from the launch bounds and the grid
// of the kernels), and the routes that never split by design (the fused M8 W2
// route, a workspace of several W2 strips). The shapes cover all of them: the
// library rule must agree with this expectation, the graph must have the
// expected shape, and the plan the library leaves in its workspace has the
// layout two windows (or one) imply.
//
// Split changes nothing: the output of the split call is byte-identical to the
// output of the direct one and of the call on the stream without branch
// resources. The whole workspace and the output are filled with 0xFF (NaN in
// FP16) before every run, so a stage that reads a partial before its producer
// ran shows up as NaN instead of as the value an earlier run left there. Six
// routings per row count: three random ones, one where every token picks the
// same experts, and two with ids outside the expert range that leave one group
// (the second half is empty) and none.
//
// The second stream of a stream has the priority of that stream. The compiled
// W13 kernels must be resident as often per SM as the wave model counts. The
// rule is
// also asked at the edges of its bands, for a device with few SMs, for few
// groups and for top_k 1; the route condition is asked for the fused M8 route,
// several strips and a stream that cannot branch; and the W2 launcher must
// reject a single stage (kernel only, reduce only) on every route but the
// single-strip workspace route without a shared expert.
//
// Weights are reproducible random bytes in the packed (QPN2, VEC4) format; the
// outputs are only compared against each other. The same binary runs on Volta
// and Turing.

#include "tests/moe_nvfp4_fixture.cuh"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <vector>

#include "kernels/moe/skinny_moe_nvfp4_split.cuh"
#include "runtime/internal.hpp"

using namespace moe_fixture;
using namespace onecat::sm70::nvfp4_moe_detail;

namespace {

constexpr int kMaxRows = 512;
constexpr size_t kWorkspace = 64ull << 20;

struct Shape {
  const char* name;
  int hidden, inter, experts, top_k;
  // 0: the workspace holds the whole W2 workspace; otherwise it holds the plan
  // arrays and this many 32-column tiles of the W2 stage, which makes several
  // strips.
  int strip_tiles;
  bool fused_m8_shape;  // H 2048, I 128, top-8: the fused W2 route up to 8 rows
  std::vector<int> rows;
};

// I of 1024 makes a wave hold few groups, so every row count of A and F is
// above one wave: A (H 512) splits from 224 rows on, F (H 3072: long blocks)
// at 2 to 8 rows and from 144 rows on. B has a wave of 5 groups at 256 rows
// and less from there; C is the fused M8 shape of the flagship model, with a
// wave of 10 groups up to 256 rows and 5 above; D shares A's wave but has a
// workspace of several W2 strips; E has another top_k and expert count.
const std::vector<Shape>& shapes() {
  static const std::vector<Shape> all = {
      {"A H512 I1024 E128 top8",
       512,
       1024,
       128,
       8,
       0,
       false,
       {1,  2,   3,   4,   5,   7,   8,   9,   12,  16,  17,  24,  32,
        48, 64,  128, 129, 144, 192, 223, 224, 256, 384, 448, 511, 512}},
      {"B H512 I256 E128 top8",
       512,
       256,
       128,
       8,
       0,
       false,
       {2, 4, 8, 12, 16, 144, 256, 300, 448}},
      {"C H2048 I128 E128 top8 (fused M8)",
       2048,
       128,
       128,
       8,
       0,
       true,
       {1, 2, 4, 8, 16, 144, 256, 448}},
      {"D H512 I1024 E128 top8 (3 W2 tiles)",
       512,
       1024,
       128,
       8,
       3,
       false,
       {2, 4, 8, 16, 144, 256}},
      {"E H1024 I512 E64 top6",
       1024,
       512,
       64,
       6,
       0,
       false,
       {3, 16, 144, 300, 511}},
      {"F H3072 I1024 E48 top8",
       3072,
       1024,
       48,
       8,
       0,
       false,
       {1, 2, 3, 8, 9, 16, 17, 128, 143, 144, 223, 300, 512}},
  };
  return all;
}

// Distinct experts per token, as a router picks them.
std::vector<int32_t> random_routes(const Shape& s, int rows, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int> pool(s.experts);
  std::vector<int32_t> ids;
  for (int t = 0; t < rows; ++t) {
    std::iota(pool.begin(), pool.end(), 0);
    for (int k = 0; k < s.top_k; ++k) {
      std::swap(pool[k], pool[k + rng() % (s.experts - k)]);
      ids.push_back(pool[k]);
    }
  }
  return ids;
}

// Every token picks the same experts: the least number of groups a call can
// have (top_k).
std::vector<int32_t> shared_routes(const Shape& s, int rows) {
  std::vector<int32_t> ids;
  for (int t = 0; t < rows; ++t)
    for (int k = 0; k < s.top_k; ++k) ids.push_back(3 + 5 * k);
  return ids;
}

// Routings that leave a half without a group. An id outside the expert range
// (below or above) selects no expert; with `one_group` the first selection of
// every token is the same expert, so the call has one group and its second
// half none, otherwise the call has no group at all.
std::vector<int32_t> sparse_routes(const Shape& s, int rows, bool one_group) {
  std::vector<int32_t> ids;
  for (int t = 0; t < rows; ++t)
    for (int k = 0; k < s.top_k; ++k)
      ids.push_back(k == 0 && one_group ? 3
                                        : (((t + k) & 1) ? -1 : s.experts + 3));
  return ids;
}

struct PlanArrays {
  std::vector<int32_t> gids, goff;
  bool operator==(const PlanArrays& o) const {
    return gids == o.gids && goff == o.goff;
  }
};

// The plan the grouped forward builds for `ids`: the routed experts become
// groups in increasing expert id; with a second half (at < max_groups) the
// first ceil(n / 2) stay at index 0 and the others start at `at` (the groups
// between are empty and end where the second window starts). Ids outside the
// expert range belong to no group.
PlanArrays expected_plan(const std::vector<int32_t>& ids, int experts,
                         int max_groups, int at) {
  std::vector<int32_t> count(experts, 0);
  for (int32_t e : ids)
    if (e >= 0 && e < experts) ++count[e];
  std::vector<int32_t> groups, offsets;
  int32_t total = 0;
  for (int e = 0; e < experts; ++e) {
    if (count[e] == 0) continue;
    groups.push_back(e);
    offsets.push_back(total);
    total += count[e];
  }
  const int n = static_cast<int>(groups.size());
  const bool windows = at < max_groups;
  const int first = windows ? (n + 1) / 2 : n;
  PlanArrays plan;
  plan.gids.assign(max_groups, 0);
  plan.goff.assign(max_groups + 1, total);
  for (int i = 0; i < first; ++i) {
    plan.gids[i] = groups[i];
    plan.goff[i] = offsets[i];
  }
  if (windows) {
    for (int g = first; g <= at; ++g)
      plan.goff[g] = first < n ? offsets[first] : total;
    for (int i = first; i < n; ++i) {
      plan.gids[at + i - first] = groups[i];
      plan.goff[at + i - first] = offsets[i];
    }
  }
  return plan;
}

// Groups one wave of the W13 decode launch holds: the kernel is compiled for 3
// resident blocks per SM up to 8 rows and 2 above, a group runs I / 32 blocks
// times 2^z (z grows with the rows: 0 up to 16, 1 up to 64, 2 up to 256, 3
// above).
int groups_per_wave(int rows, int inter, int sm_count) {
  const int resident = rows <= 8 ? 3 : 2;
  const int z = rows <= 16 ? 0 : (rows <= 64 ? 1 : (rows <= 256 ? 2 : 3));
  return sm_count * resident / ((inter / 32) << z);
}

// The wave model counts on the resident blocks the launch bounds of the W13
// kernels name. The bounds are a minimum: a kernel that compiled to fewer
// registers would be resident more often and a wave would hold more groups
// than the rule assumes. Every kernel of the dispatch must be resident exactly
// 3 times (one pass) and 2 times (row reuse) on the card of this run.
int check_resident_blocks(int device) {
  struct Pass {
    const char* what;
    bool one_row_pass;
    int resident;
  };
  const Pass passes[] = {{"one pass of up to 8 rows", true, 3},
                         {"row reuse above 8 rows", false, 2}};
  int failures = 0;
  for (const Pass& p : passes) {
    W13ResidentBlocks blocks{};
    CHECK_OK(w13_vec4_resident_blocks(device, p.one_row_pass, &blocks));
    if (blocks.least != p.resident || blocks.most != p.resident) {
      ++failures;
      std::printf(
          "FAIL resident blocks, W13 %s: %d to %d per SM over the kernels of "
          "the dispatch (the wave model counts on %d)\n",
          p.what, blocks.least, blocks.most, p.resident);
    }
  }
  if (failures == 0)
    std::printf(
        "resident blocks of the W13 kernels per SM: 3 (one pass) and 2 (row "
        "reuse), as the wave model counts\n");
  return failures;
}

// Whether the call is expected to run as two halves.
bool split_expected(const Shape& s, int rows, int sm_count) {
  const int max_groups = std::min(rows * s.top_k, s.experts);
  const bool long_block = s.hidden >= 3072;
  const bool low_band =
      long_block && rows >= 2 && rows <= 8 && max_groups >= 16;
  const bool wide = rows >= (long_block ? 144 : 224) && max_groups >= 32;
  const bool never = s.strip_tiles > 0 || (s.fused_m8_shape && rows <= 8);
  const int least_groups = std::min(s.top_k, max_groups);
  return (low_band || wide) && !never && least_groups >= 2 &&
         least_groups > groups_per_wave(rows, s.inter, sm_count);
}

// The rule where no call of this test gets on the card it runs on: the edges
// of the bands, a wave that holds the least groups of a call, a device with
// few SMs, few groups, and top_k 1, where a call may have one group only.
// `split` is worked out by hand. Groups a wave holds at up to 8 rows: I 256 on
// 80 SMs 80 x 3 / 8 = 30, on 16 SMs 16 x 3 / 8 = 6; I 1024 80 x 3 / 32 = 7; I
// 2048 80 x 3 / 64 = 3. From 144 rows on a wave of I 1024 holds one group or
// none.
int check_rule_cases() {
  struct RuleCase {
    Shape shape;
    int rows, sm_count;
    bool split;
  };
  const Shape long_block{
      "H3072 I1024 E128 top8", 3072, 1024, 128, 8, 0, false, {}};
  const Shape short_block{
      "H2816 I1024 E128 top8", 2816, 1024, 128, 8, 0, false, {}};
  const Shape long_narrow{
      "H3072 I256 E128 top8", 3072, 256, 128, 8, 0, false, {}};
  const RuleCase cases[] = {
      {long_block, 1, 80, false},
      {{"H3072 I1024 E128 top16", 3072, 1024, 128, 16, 0, false, {}},
       1,
       80,
       false},
      {long_block, 2, 80, true},
      {long_block, 8, 80, true},
      {long_block, 9, 80, false},
      {long_block, 143, 80, false},
      {long_block, 144, 80, true},
      {short_block, 4, 80, false},
      {short_block, 223, 80, false},
      {short_block, 224, 80, true},
      {long_narrow, 4, 80, false},
      {long_narrow, 4, 16, true},
      {{"H3072 I2048 E8 top4", 3072, 2048, 8, 4, 0, false, {}}, 4, 80, false},
      {{"H3072 I2048 E16 top4", 3072, 2048, 16, 4, 0, false, {}}, 4, 80, true},
      {{"H512 I1024 E16 top8", 512, 1024, 16, 8, 0, false, {}}, 300, 80, false},
      {{"H512 I1024 E32 top8", 512, 1024, 32, 8, 0, false, {}}, 300, 80, true},
      {{"H512 I1024 top1", 512, 1024, 128, 1, 0, false, {}}, 300, 80, false},
      {{"H512 I1024 top2", 512, 1024, 128, 2, 0, false, {}}, 300, 80, true},
  };
  int failures = 0;
  for (const RuleCase& c : cases) {
    const Shape& s = c.shape;
    const int slots = c.rows * s.top_k;
    const int max_groups = std::min(slots, s.experts);
    const DecodeWorkspaceLayout layout =
        decode_workspace_layout(slots, s.experts, max_groups, s.inter);
    const bool rule_split = decide_group_split(
        GroupSplitQuery{true, c.rows, s.hidden, s.inter, s.top_k, max_groups,
                        true, kWorkspace - layout.w2},
        c.sm_count);
    if (rule_split != c.split ||
        split_expected(s, c.rows, c.sm_count) != c.split) {
      ++failures;
      std::printf(
          "FAIL rule %s rows %d on %d SMs: the rule says %s (expected %s), "
          "the derivation of this test %s\n",
          s.name, c.rows, c.sm_count, rule_split ? "two halves" : "one chain",
          c.split ? "two halves" : "one chain",
          split_expected(s, c.rows, c.sm_count) == c.split ? "agrees"
                                                           : "DISAGREES");
    }
  }
  if (failures == 0)
    std::printf(
        "rule at the band edges, on a device with few SMs, for few groups and "
        "for top_k 1: as expected (%zu cases)\n",
        std::size(cases));
  return failures;
}

// The route condition of the rule, asked directly: the pay-off bands keep the
// fused M8 shapes (H below 3072) out of the low band, so no call of the rule
// reaches the fused exclusion; it still has to hold on its own.
int check_route_cases() {
  struct RouteCase {
    const char* what;
    bool can_branch, vec4;
    int rows, hidden, inter, top_k;
    size_t w2_workspace_bytes;
    bool route;
  };
  constexpr size_t kFull = 32u << 20;  // holds the whole W2 workspace
  constexpr size_t kThreeTiles = 3u * 2048u;  // 32 slots x 32 columns x FP16
  const RouteCase cases[] = {
      {"H2048 I128 top8, 8 rows (fused M8)", true, true, 8, 2048, 128, 8, kFull,
       false},
      {"H2048 I128 top8, 9 rows", true, true, 9, 2048, 128, 8, kFull, true},
      {"H2560 I160 top10, 8 rows (fused M8)", true, true, 8, 2560, 160, 10,
       kFull, false},
      {"H2560 I160 top10, 9 rows", true, true, 9, 2560, 160, 10, kFull, true},
      {"H512 I1024 top8, 4 rows", true, true, 4, 512, 1024, 8, kFull, true},
      {"H512 I1024 top8, 4 rows, several W2 strips", true, true, 4, 512, 1024,
       8, kThreeTiles, false},
      {"H512 I1024 top8, 4 rows, stream cannot branch", false, true, 4, 512,
       1024, 8, kFull, false},
      {"H512 I1024 top8, 4 rows, weights not VEC4", true, false, 4, 512, 1024,
       8, kFull, false},
  };
  int failures = 0;
  for (const RouteCase& c : cases) {
    const bool route = split_route_exists(
        GroupSplitQuery{c.can_branch, c.rows, c.hidden, c.inter, c.top_k,
                        c.rows * c.top_k, c.vec4, c.w2_workspace_bytes});
    if (route != c.route) {
      ++failures;
      std::printf("FAIL route %s: the rule says %s\n", c.what,
                  route ? "two halves can run" : "no route for two halves");
    }
  }
  if (failures == 0)
    std::printf(
        "route for two halves: not on the fused M8 route, with several W2 "
        "strips, without branch resources or VEC4 weights (%zu cases)\n",
        std::size(cases));
  return failures;
}

// A single W2 stage (kernel only or reduce only) exists for the single-strip
// workspace route without a shared expert alone. The launcher must reject it
// for the fused M8 route, for a workspace of several strips and for a
// descriptor with a shared expert (whose blocks every kernel stage would run
// again), not run another route in its place. The buffers are zeros (no
// selection in any group): only the status counts.
int check_w2_stage_routes(OnecatSession sess, OnecatStream stream) {
  struct StageCase {
    const char* what;
    int hidden, inter, top_k, rows;
    size_t workspace_bytes;
    bool shared_expert;
    W2Stage stage;
    OnecatStatus expected;
  };
  constexpr size_t kFull = 1u << 20;  // holds the whole W2 workspace
  constexpr size_t kThreeTiles = 3u * 2048u;  // 32 slots x 32 columns x FP16
  const StageCase cases[] = {
      {"fused M8 route, kernel and reduce", 2048, 128, 8, 4, kFull, false,
       W2Stage::kKernelAndReduce, ONECAT_OK},
      {"fused M8 route, kernel only", 2048, 128, 8, 4, kFull, false,
       W2Stage::kKernelOnly, ONECAT_ERR_INVALID_ARG},
      {"fused M8 route, reduce only", 2048, 128, 8, 4, kFull, false,
       W2Stage::kReduceOnly, ONECAT_ERR_INVALID_ARG},
      {"several W2 strips, kernel only", 512, 1024, 8, 4, kThreeTiles, false,
       W2Stage::kKernelOnly, ONECAT_ERR_INVALID_ARG},
      {"several W2 strips, reduce only", 512, 1024, 8, 4, kThreeTiles, false,
       W2Stage::kReduceOnly, ONECAT_ERR_INVALID_ARG},
      {"single strip, kernel only", 512, 1024, 8, 4, kFull, false,
       W2Stage::kKernelOnly, ONECAT_OK},
      {"single strip, reduce only", 512, 1024, 8, 4, kFull, false,
       W2Stage::kReduceOnly, ONECAT_OK},
      {"single strip with a shared expert, kernel and reduce", 512, 1024, 8, 4,
       kFull, true, W2Stage::kKernelAndReduce, ONECAT_OK},
      {"single strip with a shared expert, kernel only", 512, 1024, 8, 4, kFull,
       true, W2Stage::kKernelOnly, ONECAT_ERR_INVALID_ARG},
      {"single strip with a shared expert, reduce only", 512, 1024, 8, 4, kFull,
       true, W2Stage::kReduceOnly, ONECAT_ERR_INVALID_ARG},
  };
  constexpr size_t kZeros = 4u << 20;
  DevBuf zeros(sess, kZeros), out(sess, kFull), workspace(sess, kFull);
  fill_device(zeros.ptr, 0, kZeros);
  fill_device(workspace.ptr, 0, kFull);
  // Arrival counters for the fused M8 route.
  DevBuf counters(sess, onecat_moe_skinny_w2_counter_bytes(2048, 128, 8));
  fill_device(counters.ptr, 0, counters.bytes);
  int failures = 0;
  for (const StageCase& c : cases) {
    OnecatMoeSkinnyNvfp4W2Desc w2{};
    w2.inter_slots = zeros.ptr;
    w2.w2_qcodes = zeros.ptr;
    w2.w2_qscales = zeros.ptr;
    w2.w2_gscales = static_cast<const float*>(zeros.ptr);
    w2.topk_weights = static_cast<const float*>(zeros.ptr);
    w2.perm = static_cast<const int32_t*>(zeros.ptr);
    w2.gids = static_cast<const int32_t*>(zeros.ptr);
    w2.goff = static_cast<const int32_t*>(zeros.ptr);
    if (c.shared_expert) {
      w2.shared_act = zeros.ptr;
      w2.shared_down_w = zeros.ptr;
    }
    w2.output = out.ptr;
    w2.workspace = workspace.ptr;
    w2.workspace_bytes = c.workspace_bytes;
    w2.num_tokens = c.rows;
    w2.hidden_size = c.hidden;
    w2.inter_size = c.inter;
    w2.top_k = c.top_k;
    w2.num_experts = c.top_k;
    w2.vec4_packed = true;
    w2.tile_counters = counters.ptr;
    w2.tile_counter_bytes = counters.bytes;
    const OnecatStatus st =
        launch_skinny_nvfp4_w2_ex(&w2, nullptr, stream, c.stage);
    CHECK_OK(onecat_stream_sync(stream));
    if (st != c.expected) {
      ++failures;
      std::printf("FAIL W2 stage, %s: status %d (expected %d)\n", c.what,
                  static_cast<int>(st), static_cast<int>(c.expected));
    }
  }
  if (failures == 0)
    std::printf(
        "W2 stages: a single stage runs on the single-strip workspace route "
        "and is rejected on the fused M8 route, with several strips and with a "
        "shared expert (%zu cases)\n",
        std::size(cases));
  return failures;
}

// Shape of a captured graph: kernel nodes, nodes without predecessor (roots) or
// successor (sinks), nodes with two or more successors (forks) or predecessors
// (joins).
struct GraphShape {
  int kernels = 0, roots = 0, sinks = 0, forks = 0, joins = 0;
};

GraphShape graph_shape(cudaGraph_t graph) {
  size_t node_count = 0, edge_count = 0;
  CHECK_CU(cudaGraphGetNodes(graph, nullptr, &node_count));
  std::vector<cudaGraphNode_t> nodes(node_count);
  CHECK_CU(cudaGraphGetNodes(graph, nodes.data(), &node_count));
  CHECK_CU(cudaGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  std::vector<cudaGraphNode_t> from(edge_count), to(edge_count);
  if (edge_count != 0)
    CHECK_CU(cudaGraphGetEdges(graph, from.data(), to.data(), &edge_count));
  std::map<cudaGraphNode_t, int> predecessors, successors;
  for (size_t i = 0; i < edge_count; ++i) {
    ++successors[from[i]];
    ++predecessors[to[i]];
  }
  GraphShape shape;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CHECK_CU(cudaGraphNodeGetType(node, &type));
    shape.kernels += type == cudaGraphNodeTypeKernel;
    shape.roots += predecessors[node] == 0;
    shape.sinks += successors[node] == 0;
    shape.forks += successors[node] >= 2;
    shape.joins += predecessors[node] >= 2;
  }
  return shape;
}

int stream_priority(cudaStream_t stream) {
  int priority = 0;
  CHECK_CU(cudaStreamGetPriority(stream, &priority));
  return priority;
}

// The second stream of a stream runs at the priority of that stream.
int check_branch_priorities(OnecatSession sess, OnecatStream plain_default) {
  int failures = 0;
  OnecatStream high = nullptr;
  CHECK_OK(onecat_stream_create(sess, 1, &high));
  const int high_priority = stream_priority(high->stream);
  if (high_priority == stream_priority(plain_default->stream)) {
    std::printf("FAIL: the high-priority stream has the default priority\n");
    return 1;
  }
  const OnecatStream streams[] = {high, plain_default,
                                  onecat_session_compute_stream(sess)};
  const char* names[] = {"high-priority stream", "default stream",
                         "compute stream"};
  for (int i = 0; i < 3; ++i) {
    const int own = stream_priority(streams[i]->stream);
    const int branch = stream_priority(streams[i]->branch_stream);
    if (own != branch) {
      ++failures;
      std::printf("FAIL: %s has priority %d, its second stream %d\n", names[i],
                  own, branch);
    }
  }
  onecat_stream_destroy(high);
  if (failures == 0)
    std::printf("second stream: priority of its stream (high %d, default %d)\n",
                high_priority, stream_priority(plain_default->stream));
  return failures;
}

// Runs every row count of one shape; returns the number of failing checks.
int run_shape(const Shape& s, OnecatSession sess, OnecatStream stream,
              OnecatStream graph_stream, OnecatStream plain_stream,
              int sm_count) {
  using onecat::sm70::skinny_moe_detail::align256;
  int failures = 0;
  const size_t w13_codes =
      static_cast<size_t>(s.experts) * 2 * s.inter * s.hidden / 2;
  const size_t w13_scales =
      static_cast<size_t>(s.experts) * 2 * s.inter * s.hidden / 16;
  const size_t w2_codes =
      static_cast<size_t>(s.experts) * s.hidden * s.inter / 2;
  const size_t w2_scales =
      static_cast<size_t>(s.experts) * s.hidden * s.inter / 16;
  DevBuf d_w13(sess, w13_codes), d_s13(sess, w13_scales);
  DevBuf d_w2(sess, w2_codes), d_s2(sess, w2_scales);
  DevBuf d_gs13(sess, s.experts * 4), d_gs2(sess, s.experts * 4);
  DevBuf d_ws(sess, kWorkspace);
  fill_bytes(d_w13.ptr, w13_codes);
  fill_scale_bytes(d_s13.ptr, w13_scales);
  fill_bytes(d_w2.ptr, w2_codes);
  fill_scale_bytes(d_s2.ptr, w2_scales);
  fill_uniform<float>(d_gs13.ptr, s.experts, 0.02f, 0.15f);
  fill_uniform<float>(d_gs2.ptr, s.experts, 0.02f, 0.15f);

  const size_t x_max = static_cast<size_t>(kMaxRows) * s.hidden;
  DevBuf d_x(sess, x_max * 2), d_shared(sess, x_max * 2),
      d_out(sess, x_max * 2);
  DevBuf d_ids(sess, static_cast<size_t>(kMaxRows) * s.top_k * 4);
  DevBuf d_wts(sess, static_cast<size_t>(kMaxRows) * s.top_k * 4);
  fill_uniform<__half>(d_x.ptr, x_max, -1.0f, 1.0f);
  fill_uniform<__half>(d_shared.ptr, x_max, -0.1f, 0.1f);
  fill_uniform<float>(d_wts.ptr, static_cast<size_t>(kMaxRows) * s.top_k, 0.1f,
                      1.0f);
  CHECK_CU(cudaDeviceSynchronize());

  for (int rows : s.rows) {
    const int slots = rows * s.top_k;
    const int max_groups = std::min(slots, s.experts);
    const DecodeWorkspaceLayout layout =
        decode_workspace_layout(slots, s.experts, max_groups, s.inter);
    const size_t workspace_bytes =
        s.strip_tiles == 0
            ? kWorkspace
            : layout.w2 +
                  s.strip_tiles * align256(static_cast<size_t>(slots) * 64);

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
    gd.workspace_bytes = workspace_bytes;
    gd.num_tokens = rows;
    gd.num_experts = s.experts;
    gd.top_k = s.top_k;
    gd.hidden_size = s.hidden;
    gd.intermediate_size = s.inter;
    gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    gd.vec4_interleaved = true;
    const size_t out_bytes = static_cast<size_t>(rows) * s.hidden * 2;

    // The rule as the library sees it, on a stream that can branch.
    const bool rule_split = decide_group_split(
        GroupSplitQuery{true, rows, s.hidden, s.inter, s.top_k, max_groups,
                        true, workspace_bytes - layout.w2},
        sm_count);
    const bool expect_split = split_expected(s, rows, sm_count);
    // first index of the second window, worked out here as the plan kernel
    // and the forward must agree on it
    const int expected_at = expect_split ? (max_groups + 1) / 2 : max_groups;

    // A selection with an id outside the expert range belongs to no group, so
    // no stage writes its partial and the reduce sums what the workspace held:
    // zeros for the routings with such ids (the output then stays finite and
    // comparable), NaN for all others.
    int workspace_fill = 0xFF;
    const auto poison = [&] {
      fill_device(d_ws.ptr, workspace_fill, kWorkspace);
      fill_device(d_out.ptr, 0xFF, out_bytes);
    };
    // The fused M8 route keeps its arrival counters in front of the plan.
    const char* const plan_base =
        static_cast<const char*>(d_ws.ptr) +
        (w2_uses_fused_m8(rows, s.hidden, s.inter, s.top_k)
             ? onecat_moe_skinny_w2_counter_bytes(s.hidden, s.inter, s.top_k)
             : 0);
    const auto read_plan = [&] {
      PlanArrays p;
      p.gids.resize(max_groups);
      p.goff.resize(max_groups + 1);
      CHECK_CU(cudaMemcpy(p.gids.data(), plan_base + layout.gids,
                          max_groups * 4, cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(p.goff.data(), plan_base + layout.goff,
                          (max_groups + 1) * 4, cudaMemcpyDeviceToHost));
      return p;
    };
    const auto read_out = [&] {
      std::vector<uint8_t> out(out_bytes);
      CHECK_CU(
          cudaMemcpy(out.data(), d_out.ptr, out_bytes, cudaMemcpyDeviceToHost));
      return out;
    };
    const auto run_eager = [&](OnecatStream on, PlanArrays* plan) {
      poison();
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, on));
      CHECK_OK(onecat_stream_sync(on));
      *plan = read_plan();
      return read_out();
    };
    // Captures the call on `on` into a graph, then launches an instance of it
    // after the poison.
    const auto run_graph = [&](OnecatStream on, GraphShape* shape,
                               PlanArrays* plan) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CHECK_CU(
          cudaStreamBeginCapture(on->stream, cudaStreamCaptureModeThreadLocal));
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, on));
      CHECK_CU(cudaStreamEndCapture(on->stream, &graph));
      *shape = graph_shape(graph);
      CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
      poison();
      CHECK_CU(cudaGraphLaunch(exec, on->stream));
      CHECK_OK(onecat_stream_sync(on));
      *plan = read_plan();
      std::vector<uint8_t> out = read_out();
      CHECK_CU(cudaGraphExecDestroy(exec));
      CHECK_CU(cudaGraphDestroy(graph));
      return out;
    };

    const int failures_before = failures;
    for (uint32_t trial = 0; trial < 6; ++trial) {
      // trials 0 to 2: random routings; trial 3: every token the same experts;
      // trial 4: one group (the second half has none); trial 5: no group
      const std::vector<int32_t> ids =
          trial < 3    ? random_routes(s, rows, 1000 * rows + trial)
          : trial == 3 ? shared_routes(s, rows)
                       : sparse_routes(s, rows, trial == 4);
      workspace_fill = trial < 4 ? 0xFF : 0x00;
      CHECK_OK(onecat_memcpy_h2d_async(d_ids.ptr, ids.data(), ids.size() * 4,
                                       stream));
      CHECK_OK(onecat_stream_sync(stream));

      const PlanArrays plan_split =
          expected_plan(ids, s.experts, max_groups, expected_at);
      const PlanArrays plan_plain =
          expected_plan(ids, s.experts, max_groups, max_groups);

      PlanArrays plain_plan, eager_plan, plain_graph_plan, graph_plan;
      GraphShape plain_shape, split_shape;
      const std::vector<uint8_t> plain_out =
          run_eager(plain_stream, &plain_plan);
      const std::vector<uint8_t> eager_out = run_eager(stream, &eager_plan);
      const std::vector<uint8_t> plain_graph_out =
          run_graph(plain_stream, &plain_shape, &plain_graph_plan);
      const std::vector<uint8_t> graph_out =
          run_graph(graph_stream, &split_shape, &graph_plan);

      // outputs of NaN or zeros would compare equal for any bug
      std::vector<uint16_t> halves(out_bytes / 2);
      std::memcpy(halves.data(), plain_out.data(), out_bytes);
      if (!output_is_comparable(halves.data(), halves.size())) {
        std::printf(
            "FAIL %s rows %d trial %u: reference output is mostly NaN or "
            "zero\n",
            s.name, rows, trial);
        return failures + 1;
      }
      // a workspace of several strips has more kernels than the five of one
      const bool route_ok = s.strip_tiles == 0 || plain_shape.kernels > 5;
      const bool plain_shape_ok =
          plain_shape.kernels > 0 && plain_shape.roots == 1 &&
          plain_shape.sinks == 1 && plain_shape.forks == 0 &&
          plain_shape.joins == 0;
      const bool split_shape_ok =
          expect_split ? (split_shape.kernels == plain_shape.kernels + 2 &&
                          split_shape.roots == 1 && split_shape.sinks == 1 &&
                          split_shape.forks >= 1 && split_shape.joins >= 1)
                       : (split_shape.kernels == plain_shape.kernels &&
                          split_shape.forks == 0 && split_shape.joins == 0);
      const bool plans_ok =
          plain_plan == plan_plain && plain_graph_plan == plan_plain &&
          eager_plan == plan_plain && graph_plan == plan_split;
      const bool outputs_ok = plain_out == eager_out &&
                              plain_out == graph_out &&
                              plain_out == plain_graph_out;
      if (rule_split != expect_split || !route_ok || !plain_shape_ok ||
          !split_shape_ok || !plans_ok || !outputs_ok) {
        ++failures;
        std::printf(
            "FAIL %s rows %d trial %u: the rule says %s (expected %s, second "
            "half from group %d of %d), plain graph %s (%d kernels), split "
            "graph %s (%d kernels, %d roots, %d sinks, %d forks, %d joins), "
            "plans %s, outputs %s\n",
            s.name, rows, trial, rule_split ? "two halves" : "one chain",
            expect_split ? "two halves" : "one chain", expected_at, max_groups,
            plain_shape_ok && route_ok ? "is as expected"
                                       : "IS NOT AS EXPECTED",
            plain_shape.kernels,
            split_shape_ok ? "as expected" : "NOT AS EXPECTED",
            split_shape.kernels, split_shape.roots, split_shape.sinks,
            split_shape.forks, split_shape.joins,
            plans_ok ? "as expected" : "WRONG",
            outputs_ok ? "byte-identical" : "DIFFERENT");
      }
    }
    if (failures == failures_before) {
      if (expect_split) {
        std::printf(
            "%-36s rows %3d: split taken and joined (second half from group "
            "%d of %d), 3 random routings, 1 shared, 1 with one group and 1 "
            "with none byte-identical to the unsplit call\n",
            s.name, rows, expected_at, max_groups);
      } else {
        std::printf(
            "%-36s rows %3d: no split, 3 random routings, 1 shared, 1 with one "
            "group and 1 with none byte-identical, one chain\n",
            s.name, rows);
      }
    }
  }
  return failures;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr, graph_stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  CHECK_OK(onecat_stream_create(sess, 0, &graph_stream));
  // The copy stream of a session has no fork/join resources: the same call on
  // it is the unsplit reference (same kernels, one stream).
  OnecatStream plain_stream = onecat_session_copy_stream(sess);
  const int device = onecat_session_device_id(sess);
  int sm_count = 0;
  CHECK_CU(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                  device));

  int failures = check_branch_priorities(sess, stream);
  failures += check_resident_blocks(device);
  failures += check_rule_cases();
  failures += check_route_cases();
  failures += check_w2_stage_routes(sess, stream);
  for (const Shape& s : shapes())
    failures +=
        run_shape(s, sess, stream, graph_stream, plain_stream, sm_count);

  onecat_stream_destroy(graph_stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
