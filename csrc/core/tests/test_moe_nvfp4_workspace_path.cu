// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_moe_nvfp4_grouped_workspace_bytes and the route of the grouped forward. A workspace that
// is too small for the single-pass kernels, or for their W2 in one strip, is no error: the call
// takes other kernels and sums in another order. So the call with exactly the bytes the library
// names must launch the SAME kernels as the call with a large workspace, and write the same bytes.
//
// The kernels are read from the captured graph of the call (their names, from the driver). Shape of
// the GLM-5.3-Flash experts (288, top-8, H 4096, I 1024 of one of two ranks, shared output, SwiGLU
// limit 10), on both sides of the last row count of the single pass of each architecture and of
// 24 rows per expert (864 tokens), from where SM75 takes its kernels over 64-row tiles. Built for
// SM70 and SM75. Weights are reproducible random bytes in the packed format of the library (QPN2
// with VEC4).

#include "moe_nvfp4_fixture.cuh"

#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "runtime/internal.hpp"

using namespace moe_fixture;

namespace {

constexpr int kExperts = 288, kTopK = 8, kHidden = 4096, kInter = 1024;
constexpr int kRows[] = {1, 3, 4, 5, 6, 7, 8, 21, 360, 512, 513, 863, 864, 1024};
constexpr int kMaxRows = 1024;
// Most rows the grouped forward runs in one pass: SM75 tiles from 8 tokens on, SM70 above 512.
// The kernels of this row count and of the next one differ; both are in kRows.
constexpr int kSm75LastSinglePassRows = 7;
constexpr int kSm70LastSinglePassRows = 512;
constexpr size_t kLargeWorkspace = 256ull << 20;

struct Call {
  std::vector<std::string> kernels;  // names, sorted
  std::vector<uint8_t> output;
};

// Records the call into a graph, launches it and returns what it ran and wrote.
Call record(OnecatSession sess, OnecatStream stream, const OnecatMoeNvfp4GroupedDesc& gd) {
  const size_t out_bytes = static_cast<size_t>(gd.num_tokens) * kHidden * sizeof(__half);
  fill_device(gd.workspace, 0xFF, kLargeWorkspace);
  fill_device(gd.output, 0xFF, out_bytes);

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CHECK_CU(cudaStreamBeginCapture(stream->stream, cudaStreamCaptureModeThreadLocal));
  const OnecatStatus status = onecat_moe_nvfp4_grouped_forward(sess, &gd, stream);
  CHECK_CU(cudaStreamEndCapture(stream->stream, &graph));
  CHECK_OK(status);

  size_t node_count = 0;
  CHECK_CU(cudaGraphGetNodes(graph, nullptr, &node_count));
  std::vector<cudaGraphNode_t> nodes(node_count);
  CHECK_CU(cudaGraphGetNodes(graph, nodes.data(), &node_count));
  Call call;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CHECK_CU(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    CUDA_KERNEL_NODE_PARAMS params{};
    const char* name = nullptr;
    if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &params) != CUDA_SUCCESS ||
        cuFuncGetName(&name, params.func) != CUDA_SUCCESS) {
      std::fprintf(stderr, "[FAIL] the name of a kernel node cannot be read\n");
      std::exit(1);
    }
    call.kernels.emplace_back(name);
  }
  std::sort(call.kernels.begin(), call.kernels.end());

  CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
  CHECK_CU(cudaGraphLaunch(exec, stream->stream));
  CHECK_CU(cudaStreamSynchronize(stream->stream));
  call.output.resize(out_bytes);
  CHECK_CU(cudaMemcpy(call.output.data(), gd.output, out_bytes, cudaMemcpyDeviceToHost));
  CHECK_CU(cudaGraphExecDestroy(exec));
  CHECK_CU(cudaGraphDestroy(graph));
  return call;
}

void print_kernels(const char* what, const Call& call) {
  std::printf("  %s: %zu kernels\n", what, call.kernels.size());
  for (const std::string& name : call.kernels) std::printf("    %s\n", name.c_str());
}

// The size for a step has to serve every shorter one. With 40 experts and top-8 the SM75 decode
// kernels, which need the most per token, take 5 tokens and no longer 6.
bool never_shrinks(int experts, int hidden, int inter) {
  size_t before = 0;
  for (int rows = 1; rows <= kMaxRows; ++rows) {
    const size_t bytes =
        onecat_moe_nvfp4_grouped_workspace_bytes(rows, experts, kTopK, hidden, inter);
    if (bytes < before) {
      std::printf("[FAIL] E %d H %d I %d: %zu B named for %d rows, %zu B for %d\n", experts, hidden,
                  inter, bytes, rows, before, rows - 1);
      return false;
    }
    before = bytes;
  }
  std::printf("[PASS] E %d H %d I %d: the named size never shrinks\n", experts, hidden, inter);
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  int failures = 0;
  cudaDeviceProp prop{};
  CHECK_CU(cudaGetDeviceProperties(&prop, 0));
  const int last_single_pass_rows =
      prop.major == 7 && prop.minor == 5 ? kSm75LastSinglePassRows : kSm70LastSinglePassRows;
  std::vector<std::string> kernels_single_pass, kernels_past_it;
  if (onecat_moe_nvfp4_grouped_workspace_bytes(0, kExperts, kTopK, kHidden, kInter) != 0) {
    std::printf("[FAIL] a zero argument names a workspace\n");
    ++failures;
  }
  if (!never_shrinks(kExperts, kHidden, kInter)) ++failures;
  if (!never_shrinks(40, 4096, 512)) ++failures;
  if (!never_shrinks(kExperts, 8192, 256)) ++failures;
  {
    constexpr size_t kW13Weights = static_cast<size_t>(kExperts) * 2 * kInter * kHidden;
    constexpr size_t kW2Weights = static_cast<size_t>(kExperts) * kHidden * kInter;
    DevBuf w13(sess, kW13Weights / 2), s13(sess, kW13Weights / 16);
    DevBuf w2(sess, kW2Weights / 2), s2(sess, kW2Weights / 16);
    DevBuf x(sess, static_cast<size_t>(kMaxRows) * kHidden * sizeof(__half));
    DevBuf shared(sess, x.bytes), out(sess, x.bytes);
    DevBuf gate(sess, kMaxRows * sizeof(__half));
    DevBuf ids(sess, kMaxRows * kTopK * sizeof(int32_t));
    DevBuf weights(sess, kMaxRows * kTopK * sizeof(float));
    DevBuf workspace(sess, kLargeWorkspace);
    fill_bytes(w13.ptr, w13.bytes);
    fill_scale_bytes(s13.ptr, s13.bytes);
    fill_bytes(w2.ptr, w2.bytes);
    fill_scale_bytes(s2.ptr, s2.bytes);
    fill_uniform<__half>(x.ptr, static_cast<size_t>(kMaxRows) * kHidden, -1.0f, 1.0f);
    fill_uniform<__half>(shared.ptr, static_cast<size_t>(kMaxRows) * kHidden, -1.0f, 1.0f);
    fill_uniform<__half>(gate.ptr, kMaxRows, -2.0f, 2.0f);
    fill_uniform<float>(weights.ptr, kMaxRows * kTopK, 0.05f, 0.25f);

    std::vector<int32_t> routing(kMaxRows * kTopK), experts(kExperts);
    std::iota(experts.begin(), experts.end(), 0);
    std::mt19937 rng(20261226);
    for (int t = 0; t < kMaxRows; ++t) {
      std::shuffle(experts.begin(), experts.end(), rng);
      std::copy_n(experts.begin(), kTopK, routing.begin() + t * kTopK);
    }
    CHECK_CU(cudaMemcpy(ids.ptr, routing.data(), ids.bytes, cudaMemcpyHostToDevice));
    CHECK_CU(cudaStreamSynchronize(nullptr));

    for (int rows : kRows) {
      OnecatMoeNvfp4GroupedDesc gd{};
      gd.hidden_states = x.ptr;
      gd.w13_codes = w13.ptr;
      gd.w13_scales = s13.ptr;
      gd.w13_global_scale_host = 1.0f;
      gd.w2_codes = w2.ptr;
      gd.w2_scales = s2.ptr;
      gd.w2_global_scale_host = 1.0f;
      gd.expert_ids = static_cast<const int32_t*>(ids.ptr);
      gd.expert_weights = static_cast<const float*>(weights.ptr);
      gd.shared_out = shared.ptr;
      gd.shared_gate_logits = gate.ptr;
      gd.output = out.ptr;
      gd.workspace = workspace.ptr;
      gd.num_tokens = rows;
      gd.num_experts = kExperts;
      gd.top_k = kTopK;
      gd.hidden_size = kHidden;
      gd.intermediate_size = kInter;
      gd.swiglu_limit = 10.0f;
      gd.activation = ONECAT_MOE_ACT_SWIGLU;
      gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
      gd.vec4_interleaved = true;

      const size_t named = onecat_moe_nvfp4_grouped_workspace_bytes(rows, kExperts, kTopK, kHidden,
                                                                    kInter);
      gd.workspace_bytes = kLargeWorkspace;
      const Call large = record(sess, stream, gd);
      gd.workspace_bytes = named;
      const Call sized = record(sess, stream, gd);
      if (rows == last_single_pass_rows) kernels_single_pass = large.kernels;
      if (rows == last_single_pass_rows + 1) kernels_past_it = large.kernels;

      const bool route = named <= kLargeWorkspace && !large.kernels.empty() &&
                         sized.kernels == large.kernels;
      const bool bytes = sized.output == large.output;
      const bool comparable = output_is_comparable(
          reinterpret_cast<const uint16_t*>(large.output.data()), large.output.size() / 2);
      const bool ok = route && bytes && comparable;
      std::printf("[%s] rows %3d, %zu B named: kernels %zu against %zu with %zu B (%s), output %s%s\n",
                  ok ? "PASS" : "FAIL", rows, named, sized.kernels.size(), large.kernels.size(),
                  kLargeWorkspace, route ? "same" : "DIFFERENT",
                  bytes ? "byte-identical" : "DIFFERENT",
                  comparable ? "" : ", not comparable");
      if (!ok) {
        ++failures;
        print_kernels("named bytes", sized);
        print_kernels("large workspace", large);
      }
    }
  }
  const bool border = !kernels_single_pass.empty() && !kernels_past_it.empty() &&
                      kernels_single_pass != kernels_past_it;
  std::printf("[%s] the kernels of %d and of %d rows differ\n", border ? "PASS" : "FAIL",
              last_single_pass_rows, last_single_pass_rows + 1);
  if (!border) ++failures;
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
