// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 4-GPU LocalH=8 DCP=4 MLA prefill parity and perf test

#include <chrono>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include "onecat/runtime.h"
#include "onecat/comm.h"
#include "onecat/ops_attention_mla.h"

#define CK(x) do { \
  auto _e = (x); \
  if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %d at line %d: %s\n", (int)_e, __LINE__, cudaGetErrorString(_e)); \
    exit(1); \
  } \
} while (0)

#define OCK(x) do { \
  auto _s = (x); \
  if (_s != ONECAT_OK) { \
    fprintf(stderr, "Onecat error %d at line %d: %s\n", (int)_s, __LINE__, onecat_last_error()); \
    exit(1); \
  } \
} while (0)

static void run_case(int M, int ratio, int base_pos, const int devs[4],
                     OnecatSession sess[4], OnecatComm comms[4],
                     OnecatStream streams[4], void* d_q_own[4],
                     void* d_out_lse_p2p[4]) {
  constexpr int DCP = 4;
  constexpr int H = 8;
  constexpr int D = 512;
  constexpr int WIN = 128;
  constexpr int RING = 144;
  constexpr int BS = 16;
  constexpr int TOPK = 512;
  constexpr int PHYS_BLOCKS = 256;
  constexpr int MAX_BLOCKS_PER_SEQ = 256;
  const int comp_bs = (ratio == 2) ? 8 : ((ratio == 1) ? 16 : 1);

  const size_t q_elems = (size_t)DCP * M * H * D;
  const size_t out_slot_elems = (size_t)M * H * D;
  const size_t lse_slot_elems = (size_t)M * H;
  const int64_t peer_stride_bytes =
      ((int64_t)(out_slot_elems * sizeof(uint16_t) + lse_slot_elems * sizeof(float) + 255) / 256) * 256;

  // Deterministic host data
  std::vector<uint16_t> h_q(q_elems);
  std::vector<uint16_t> h_kv(M * D);
  std::vector<uint16_t> h_ring(RING * D);
  std::vector<int8_t> h_comp((size_t)PHYS_BLOCKS * comp_bs * D);
  std::vector<float> h_scales((size_t)PHYS_BLOCKS * comp_bs * 8);
  std::vector<int32_t> h_bt(MAX_BLOCKS_PER_SEQ);
  std::vector<int32_t> h_t2s(M, 0);
  std::vector<int32_t> h_qsl = {0, M};
  std::vector<int32_t> h_slots = {0};
  std::vector<int32_t> h_pos(M);
  std::vector<int32_t> h_topk((size_t)M * TOPK);

  auto lcg = [](uint32_t& s) -> float {
    s = s * 1664525u + 1013904223u;
    return ((int32_t)(s >> 16) - 32768) / 32768.0f;
  };
  uint32_t seed = 42u + M * 7u + ratio * 13u + base_pos * 19u;
  for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __half_as_ushort(__float2half(lcg(seed) * 0.25f));
  for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = __half_as_ushort(__float2half(lcg(seed) * 0.25f));
  for (size_t i = 0; i < h_ring.size(); ++i) h_ring[i] = __half_as_ushort(__float2half(lcg(seed) * 0.25f));
  for (size_t i = 0; i < h_comp.size(); ++i) h_comp[i] = (int8_t)((int)(lcg(seed) * 60.0f));
  for (size_t i = 0; i < h_scales.size(); ++i) h_scales[i] = 0.01f + fabsf(lcg(seed)) * 0.02f;
  for (int i = 0; i < MAX_BLOCKS_PER_SEQ; ++i) h_bt[i] = i;
  for (int i = 0; i < M; ++i) h_pos[i] = base_pos + i;
  for (int t = 0; t < M; ++t) {
    int max_comp = (ratio > 0) ? ((base_pos + t) / ratio) : 0;
    for (int k = 0; k < TOPK; ++k) {
      if (max_comp <= 0) {
        h_topk[(size_t)t * TOPK + k] = -1;
      } else {
        int idx = (k * 3 + t) % max_comp;
        h_topk[(size_t)t * TOPK + k] = (idx < PHYS_BLOCKS * comp_bs) ? idx : -1;
      }
    }
  }

  void *d_q[4], *d_kv[4], *d_ring[4], *d_comp[4], *d_sc[4], *d_bt[4], *d_t2s[4], *d_qsl[4], *d_slots[4], *d_pos[4], *d_topk[4];
  void *d_out_p2p[4], *d_lse_p2p[4], *d_out_ref[4], *d_lse_ref[4], *d_ws[4];
  const size_t ws_bytes = 64u * 1024u * 1024u;

  for (int r = 0; r < 4; ++r) {
    CK(cudaSetDevice(devs[r]));
    CK(cudaMalloc(&d_q[r], q_elems * 2));
    CK(cudaMalloc(&d_kv[r], h_kv.size() * 2));
    CK(cudaMalloc(&d_ring[r], h_ring.size() * 2));
    CK(cudaMalloc(&d_comp[r], h_comp.size()));
    CK(cudaMalloc(&d_sc[r], h_scales.size() * 4));
    CK(cudaMalloc(&d_bt[r], h_bt.size() * 4));
    CK(cudaMalloc(&d_t2s[r], h_t2s.size() * 4));
    CK(cudaMalloc(&d_qsl[r], h_qsl.size() * 4));
    CK(cudaMalloc(&d_slots[r], h_slots.size() * 4));
    CK(cudaMalloc(&d_pos[r], h_pos.size() * 4));
    CK(cudaMalloc(&d_topk[r], h_topk.size() * 4));
    d_out_p2p[r] = d_out_lse_p2p[r];
    d_lse_p2p[r] = static_cast<uint8_t*>(d_out_lse_p2p[r]) + (size_t)DCP * peer_stride_bytes;
    CK(cudaMalloc(&d_out_ref[r], (size_t)DCP * peer_stride_bytes));
    CK(cudaMalloc(&d_lse_ref[r], (size_t)DCP * peer_stride_bytes));
    CK(cudaMalloc(&d_ws[r], ws_bytes));

    CK(cudaMemcpy(d_q[r], h_q.data(), q_elems * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q_own[r], h_q.data() + (size_t)r * out_slot_elems, out_slot_elems * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kv[r], h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ring[r], h_ring.data(), h_ring.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_comp[r], h_comp.data(), h_comp.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc[r], h_scales.data(), h_scales.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bt[r], h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_t2s[r], h_t2s.data(), h_t2s.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qsl[r], h_qsl.data(), h_qsl.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slots[r], h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos[r], h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_topk[r], h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));
    // Poison output/LSE buffers so uninitialized peer slots (e.g. g2/g3 on early return) fail parity.
    CK(cudaMemset(d_out_p2p[r], 0x5A, (size_t)DCP * peer_stride_bytes));
    CK(cudaMemset(d_lse_p2p[r], 0x5A, (size_t)DCP * peer_stride_bytes));
    CK(cudaMemset(d_out_ref[r], 0xA5, (size_t)DCP * peer_stride_bytes));
    CK(cudaMemset(d_lse_ref[r], 0xA5, (size_t)DCP * peer_stride_bytes));
  }

  auto make_desc = [&](int r, void* q_p, void* out_p, void* lse_p) {
    OnecatMlaDcpInt8AttnDesc d{};
    d.q_fp16 = q_p;
    d.win_ring_fp16 = d_ring[r];
    d.kv_normed_fp16 = d_kv[r];
    d.comp_cache_i8 = (ratio > 0) ? d_comp[r] : nullptr;
    d.comp_scales_fp32 = (ratio > 0) ? (const float*)d_sc[r] : nullptr;
    d.block_table = (const int32_t*)d_bt[r];
    d.token_to_seq = (const int32_t*)d_t2s[r];
    d.query_start_loc = (const int32_t*)d_qsl[r];
    d.state_slots = (const int32_t*)d_slots[r];
    d.positions = (const int32_t*)d_pos[r];
    d.topk_indices = (ratio > 0) ? (const int32_t*)d_topk[r] : nullptr;
    d.out_local_fp16 = out_p;
    d.lse_local_fp32 = (float*)lse_p;
    d.workspace = d_ws[r];
    d.workspace_bytes = ws_bytes;
    d.peer_stride_bytes = peer_stride_bytes;
    d.num_tokens = M;
    d.token_offset = 0;
    d.local_q_heads = H;
    d.head_dim = D;
    d.max_blocks_per_seq = MAX_BLOCKS_PER_SEQ;
    d.block_size = BS;
    d.ratio = ratio;
    d.window_size = WIN;
    d.win_ring_len = RING;
    d.topk = (ratio > 0) ? TOPK : 0;
    d.dcp_size = DCP;
    d.dcp_rank = r;
    d.virtual_dummy_block = -1;
    d.phys_dummy_block = -1;
    d.softmax_scale = 1.0f / sqrtf((float)D);
    return d;
  };

  // 1. Run local reference (onecat_attn_mla_dcp_int8) on each rank
  double ref_ms = 0.0;
  for (int r = 0; r < 4; ++r) {
    CK(cudaSetDevice(devs[r]));
    auto d = make_desc(r, d_q[r], d_out_ref[r], d_lse_ref[r]);
    OCK(onecat_attn_mla_dcp_int8(sess[r], &d, streams[r]));
    OCK(onecat_stream_sync(streams[r]));
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 10; ++it) OCK(onecat_attn_mla_dcp_int8(sess[r], &d, streams[r]));
    OCK(onecat_stream_sync(streams[r]));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (r == 0) ref_ms = ms / 10.0;
  }

  // 2. Run P2P Push-Ring / 2-CTA (onecat_attn_mla_dcp_int8_p2p) across 4 GPUs in parallel
  double p2p_ms = 0.0;
  auto run_p2p = [&](int iters) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ths;
    for (int r = 0; r < 4; ++r) {
      ths.emplace_back([&, r]() {
        CK(cudaSetDevice(devs[r]));
        auto d = make_desc(r, d_q_own[r], d_out_p2p[r], d_lse_p2p[r]);
        for (int it = 0; it < iters; ++it) {
          OCK(onecat_attn_mla_dcp_int8_p2p(sess[r], comms[r], &d, streams[r]));
        }
        OCK(onecat_stream_sync(streams[r]));
      });
    }
    for (auto& th : ths) th.join();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (iters > 1) p2p_ms = ms / iters;
  };
  run_p2p(1); // warmup
  run_p2p(10); // timed

  // 3. Compare: in P2P, rank `src` writes its output for `q_owner` into `d_out_p2p[q_owner] + src * peer_stride`
  //    In local ref, rank `src` wrote its output for `q_owner` into `d_out_ref[src] + q_owner * peer_stride`.
  std::vector<uint16_t> h_ref_o(out_slot_elems), h_p2p_o(out_slot_elems);
  std::vector<float> h_ref_l(lse_slot_elems), h_p2p_l(lse_slot_elems);
  double max_o_diff = 0.0, max_l_diff = 0.0;
  int o_gt_1e2 = 0;
  for (int src = 0; src < 4; ++src) {
    for (int qo = 0; qo < 4; ++qo) {
      CK(cudaSetDevice(devs[src]));
      CK(cudaMemcpy(h_ref_o.data(), (uint8_t*)d_out_ref[src] + (size_t)qo * peer_stride_bytes,
                    out_slot_elems * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_ref_l.data(), (uint8_t*)d_lse_ref[src] + (size_t)qo * peer_stride_bytes,
                    lse_slot_elems * 4, cudaMemcpyDeviceToHost));
      CK(cudaSetDevice(devs[qo]));
      CK(cudaMemcpy(h_p2p_o.data(), (uint8_t*)d_out_p2p[qo] + (size_t)src * peer_stride_bytes,
                    out_slot_elems * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_p2p_l.data(), (uint8_t*)d_lse_p2p[qo] + (size_t)src * peer_stride_bytes,
                    lse_slot_elems * 4, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < out_slot_elems; ++i) {
        double a = __half2float(__ushort_as_half(h_ref_o[i]));
        double b = __half2float(__ushort_as_half(h_p2p_o[i]));
        double d = fabs(a - b);
        if (d > max_o_diff) max_o_diff = d;
        if (d > 1e-2) ++o_gt_1e2;
      }
      for (size_t i = 0; i < lse_slot_elems; ++i) {
        double d = fabs((double)h_ref_l[i] - (double)h_p2p_l[i]);
        if (d > max_l_diff) max_l_diff = d;
      }
    }
  }

  printf("PR1 LocalH=8 DCP=4 M=%4d ratio=%d base_pos=%4d: max_out_diff=%.6f (gt1e-2=%d) max_lse_diff=%.6f | ref_fused32=%.3f ms vs p2p_h8=%.3f ms (%.2fx)\n",
         M, ratio, base_pos, max_o_diff, o_gt_1e2, max_l_diff, ref_ms, p2p_ms, ref_ms / p2p_ms);

  for (int r = 0; r < 4; ++r) {
    CK(cudaSetDevice(devs[r]));
    cudaFree(d_q[r]); cudaFree(d_kv[r]); cudaFree(d_ring[r]); cudaFree(d_comp[r]);
    cudaFree(d_sc[r]); cudaFree(d_bt[r]); cudaFree(d_t2s[r]); cudaFree(d_qsl[r]);
    cudaFree(d_slots[r]); cudaFree(d_pos[r]); cudaFree(d_topk[r]);
    cudaFree(d_out_ref[r]); cudaFree(d_lse_ref[r]); cudaFree(d_ws[r]);
  }
  if (max_o_diff > 5e-3 || max_l_diff > 5e-3) {
    fprintf(stderr, "FAIL: diff exceeded tolerance!\n");
    exit(2);
  }
}

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 4) {
    printf("SKIP: need >= 4 GPUs (found %d)\n", ndev);
    return 77;
  }
  const int devs[4] = {0, 1, 2, 3}; // via CUDA_VISIBLE_DEVICES=8,9,10,11
  OnecatSession sess[4]{};
  OnecatStream streams[4]{};
  OnecatComm comms[4]{};
  for (int r = 0; r < 4; ++r) {
    CK(cudaSetDevice(devs[r]));
    OCK(onecat_session_create(devs[r], &sess[r]));
    streams[r] = onecat_session_comm_stream(sess[r]);
  }
  OCK(onecat_comm_create_local_p2p(sess, 4, comms));

  // Pre-allocate persistent P2P Q and contiguous (out + lse) buffers sized for MAX_M=2048
  // so p2p_exchange_3ptrs_cached never observes freed/reused addresses with mismatched peer offsets.
  constexpr size_t kMaxM = 2048;
  constexpr size_t kMaxOutSlotElems = kMaxM * 8u * 512u;
  constexpr size_t kMaxLseSlotElems = kMaxM * 8u;
  constexpr size_t kMaxPeerStrideBytes =
      ((kMaxOutSlotElems * sizeof(uint16_t) + kMaxLseSlotElems * sizeof(float) + 255u) / 256u) * 256u;
  void *d_q_own[4] = {}, *d_out_lse_p2p[4] = {};
  for (int r = 0; r < 4; ++r) {
    CK(cudaSetDevice(devs[r]));
    CK(cudaMalloc(&d_q_own[r], kMaxOutSlotElems * sizeof(uint16_t)));
    CK(cudaMalloc(&d_out_lse_p2p[r], 2u * 4u * kMaxPeerStrideBytes));
  }

  // Cold-prefill (base_pos = 0) exercises the s_lwin + s_lcomp == 0 early-return path
  // for pos < 48 across both 2-CTA (M=128) and persistent Push-Ring (M=256).
  run_case(128, 0, 0, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  run_case(128, 2, 0, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  run_case(256, 0, 0, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  run_case(256, 2, 0, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  run_case(128, 2, 2048, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  run_case(512, 2, 2048, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  run_case(2048, 2, 2048, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  run_case(2048, 0, 2048, devs, sess, comms, streams, d_q_own, d_out_lse_p2p);
  for (int r = 0; r < 4; ++r) {
    CK(cudaSetDevice(devs[r]));
    cudaFree(d_q_own[r]);
    cudaFree(d_out_lse_p2p[r]);
  }
  printf("ALL PR1 LocalH=8 DCP=4 TESTS PASSED!\n");
  return 0;
}
