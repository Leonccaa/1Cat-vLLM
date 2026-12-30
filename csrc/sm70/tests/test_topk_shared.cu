// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// onecat_attn_mla_index_topk_shared against local top-k and merge, four ranks simulated on one GPU:
// every rank must list its own part of the merged selection, once, from the front, and nothing else.
// The order may differ: the merge has a shortcut that files entries at the cut under those above it.
// Then the token-sparse attention over that list against the merged one. With --bench, the times.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>
static int fails = 0;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::printf("cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T) + 64)); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> T* room(size_t n) { T* p; OK(cudaMalloc(&p, n * sizeof(T) + 64)); OK(cudaMemset(p, 0x5a, n * sizeof(T))); return p; }

void run(int rows, int ctx, int topk, int page, int seqs, int levels, bool holes, OnecatStream st, bool timing, bool attention = false) {
  constexpr int R = 4;
  std::mt19937 rng(rows * 7 + ctx + levels);
  const int blocks = (ctx + page - 1) / page, own = (blocks + R - 1) / R, stride = (own * page + 7) & ~7;
  std::vector<int> t2s(rows), pos(rows);
  for (int i = 0; i < rows; ++i) { t2s[i] = (rng() % 40 == 0 && holes) ? -1 : int(i * seqs / rows); pos[i] = holes ? int(rng() % ctx) : ctx - 1 - (rows - 1 - i); }
  int *d_t2s = up(t2s), *d_pos = up(pos);
  __half* d_s[R]; int *d_lb[R], *d_cnt[R];
  std::uniform_int_distribution<int> lv(0, levels - 1); std::normal_distribution<float> nd(0.f, 3.f);
  for (int r = 0; r < R; ++r) {
    std::vector<int> lb(size_t(seqs) * own, 0), cnt(seqs, 0);
    for (int q = 0; q < seqs; ++q) for (int b = r; b < blocks; b += R) lb[size_t(q) * own + cnt[q]++] = b;
    std::vector<unsigned short> s(size_t(rows) * stride);
    for (auto& x : s) { float f = levels > 0 ? (lv(rng) - levels / 2) * 0.25f : nd(rng); x = __half_as_ushort(__float2half(f)); if (holes && rng() % 50 == 0) x = 0xFC00; }
    d_lb[r] = up(lb); d_cnt[r] = up(cnt); d_s[r] = reinterpret_cast<__half*>(up(s));
  }
  auto* pairs = room<uint64_t>(size_t(R) * rows * topk); auto* merged = room<int>(size_t(rows) * topk);
  auto* h1 = room<uint16_t>(size_t(R) * rows * 256); auto* h2 = room<uint16_t>(size_t(R) * rows * 256);
  uint32_t* meta[R]; int* out[R];
  for (int r = 0; r < R; ++r) { meta[r] = room<uint32_t>(size_t(rows) * 4); out[r] = room<int>(size_t(rows) * topk); }
  cudaStream_t cs = onecat::detail::unwrap_stream(st);
  auto local = [&](int r) {
    OnecatMlaTopkLocalDesc d{}; d.scores_fp16 = d_s[r]; d.token_to_seq = d_t2s; d.positions = d_pos; d.owned_lb = d_lb[r]; d.owned_counts = d_cnt[r];
    d.out_pairs_u64 = pairs + size_t(r) * rows * topk; d.num_rows = rows; d.score_stride = stride; d.max_owned_blocks = own; d.page_size_comp = page; d.ratio = 1; d.elem_group_size = 1; d.topk = topk;
    if (onecat_attn_mla_index_topk_local(&d, st) != ONECAT_OK) { std::puts("local failed"); std::exit(2); } };
  auto merge = [&] { OnecatMlaTopkMergeDesc m{}; m.gathered_pairs_u64 = pairs; m.out_topk_i32 = merged; m.num_rows = rows; m.dcp_size = R; m.topk = topk; m.sort_ascending = 0;
    if (onecat_attn_mla_index_topk_merge(&m, st) != ONECAT_OK) { std::puts("merge failed"); std::exit(2); } };
  auto stage = [&](int k, int r) {
    OnecatMlaTopkLocalDesc d{}; d.scores_fp16 = d_s[r]; d.token_to_seq = d_t2s; d.positions = d_pos; d.owned_lb = d_lb[r]; d.owned_counts = d_cnt[r];
    d.out_topk_i32 = out[r]; d.num_rows = rows; d.score_stride = stride; d.max_owned_blocks = own; d.page_size_comp = page; d.ratio = 1; d.elem_group_size = 1; d.topk = topk;
    if (onecat_attn_mla_index_topk_shared(&d, k, R, r, k == 3 ? h2 : h1, (k == 1 ? h1 : h2) + size_t(r) * rows * 256, meta[r], st) != ONECAT_OK) { std::printf("stage %d failed: %s\n", k, onecat_last_error()); std::exit(2); } };
  auto k1 = [&](int r) { stage(1, r); }; auto k2 = [&](int r) { stage(2, r); }; auto k3 = [&](int r) { stage(3, r); };
  for (int r = 0; r < R; ++r) local(r);
  merge();
  for (int r = 0; r < R; ++r) k1(r);
  for (int r = 0; r < R; ++r) k2(r);
  for (int r = 0; r < R; ++r) k3(r);
  OK(cudaStreamSynchronize(cs)); OK(cudaGetLastError());
  std::vector<int> want(size_t(rows) * topk), got(want.size()); OK(cudaMemcpy(want.data(), merged, want.size() * 4, cudaMemcpyDeviceToHost));
  long bad = 0, taken = 0, reordered = 0;
  for (int r = 0; r < R; ++r) {
    OK(cudaMemcpy(got.data(), out[r], got.size() * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < rows; ++i) {
      std::vector<int> w; for (int j = 0; j < topk; ++j) { int g = want[size_t(i) * topk + j]; if (g >= 0 && (g / page) % R == r) w.push_back(g); }
      auto* g0 = &got[size_t(i) * topk]; long moved = 0; for (size_t j = 0; j < w.size(); ++j) moved += g0[j] != w[j]; reordered += moved != 0;
      std::sort(w.begin(), w.end()); std::sort(g0, g0 + w.size());
      for (int j = 0; j < topk; ++j) { int e = j < int(w.size()) ? w[j] : -2; if (got[size_t(i) * topk + j] != e) { if (bad++ == 0) std::printf("  rank %d row %d slot %d of %zu: got %d want %d\n", r, i, j, w.size(), got[size_t(i) * topk + j], e); } }
      taken += w.size();
    }
  }
  fails += bad != 0;
  std::printf("%s rows %d ctx %d k %d page %d seqs %d levels %d holes %d: %ld entries, %ld wrong, %ld of %d lists in another order\n", bad ? "FAIL" : "ok  ", rows, ctx, topk, page, seqs, levels, holes, taken, bad, reordered, rows * R);
  if (attention && page == 64) {  // Same tokens, another order of summation: equal up to FP16 rounding.
    constexpr int D = 256, H = 4;
    std::vector<unsigned short> kv(size_t(own) * page * D), q(size_t(R) * rows * H * D);
    for (auto& x : kv) x = __half_as_ushort(__float2half(nd(rng) * 0.3f));
    for (auto& x : q) x = __half_as_ushort(__float2half(nd(rng) * 0.3f));
    std::vector<int> bt(size_t(seqs) * blocks), sl(seqs, ctx);
    for (int q0 = 0; q0 < seqs; ++q0) for (int b = 0; b < blocks; ++b) bt[size_t(q0) * blocks + b] = b;
    auto* d_kv = up(kv); auto* d_q = up(q); auto* d_bt = up(bt); auto* d_sl = up(sl);
    const size_t vals = size_t(rows) * H * D, stride_b = vals * 2 + size_t(rows) * H * 4;
    auto* a = room<unsigned char>(stride_b * R); auto* b = room<unsigned char>(stride_b * R);
    double worst = 0, us_m = 0, us_c = 0; float worst_lse = 0;
    for (int r = 0; r < R; ++r) {
      auto attend = [&](const int* list, unsigned char* o) {
        OnecatDcpTokenSparseMqaDesc d{}; d.q = d_q; d.k_cache = d_kv; d.v_cache = d_kv; d.block_table = d_bt; d.topk_tokens = list; d.token_to_seq = d_t2s; d.seq_lens = d_sl; d.query_positions = d_pos;
        d.out_local = o; d.lse_local = reinterpret_cast<float*>(o + vals * 2); d.peer_stride_bytes = int64_t(stride_b); d.num_seqs = seqs; d.num_tokens = rows; d.max_q_len = 0; d.top_k = topk; d.topk_stride = topk;
        d.max_blocks_per_seq = blocks; d.num_q_heads = H; d.num_kv_heads = 1; d.head_dim = D; d.block_size = page; d.dcp_size = R; d.dcp_rank = r; d.virtual_dummy_block = -1; d.phys_dummy_block = -1; d.q_is_ag_layout = 1; d.softmax_scale = 1.f / 16; d.kv_codec = ONECAT_KV_FP16;
        cudaEvent_t e0, e1; OK(cudaEventCreate(&e0)); OK(cudaEventCreate(&e1)); OK(cudaEventRecord(e0, cs));
        if (onecat_attn_dcp_token_sparse_mqa(&d, st) != ONECAT_OK) { std::printf("attention failed: %s\n", onecat_last_error()); std::exit(2); }
        OK(cudaEventRecord(e1, cs)); OK(cudaEventSynchronize(e1)); float ms; OK(cudaEventElapsedTime(&ms, e0, e1)); cudaEventDestroy(e0); cudaEventDestroy(e1); return ms * 1e3; };
      attend(merged, a); us_m += attend(merged, a); us_c += attend(out[r], b);
      std::vector<unsigned char> x(stride_b * R), y(x.size()); OK(cudaMemcpy(x.data(), a, x.size(), cudaMemcpyDeviceToHost)); OK(cudaMemcpy(y.data(), b, y.size(), cudaMemcpyDeviceToHost));
      for (int g = 0; g < R; ++g) {
        const auto* p = reinterpret_cast<const __half*>(x.data() + g * stride_b); const auto* w = reinterpret_cast<const __half*>(y.data() + g * stride_b);
        double e = 0, n = 0; for (size_t i = 0; i < vals; ++i) { const double u = __half2float(p[i]), v = __half2float(w[i]); e += (u - v) * (u - v); n += u * u; }
        worst = std::max(worst, std::sqrt(e / std::max(n, 1e-30)));
        const auto* lp = reinterpret_cast<const float*>(x.data() + g * stride_b + vals * 2); const auto* lw = reinterpret_cast<const float*>(y.data() + g * stride_b + vals * 2);
        for (int i = 0; i < rows * H; ++i) if (!(lp[i] < -1e30f && lw[i] < -1e30f)) worst_lse = std::max(worst_lse, std::fabs(lp[i] - lw[i]));
      }
    }
    const bool close = worst < 2e-3 && worst_lse < 2e-3f; fails += !close;
    std::printf("%s attention: off by %.2e rms, LSE %.1e; us merged list %.0f, own list %.0f\n", close ? "ok  " : "FAIL", worst, worst_lse, us_m / R, us_c / R);
    for (void* p : {(void*)d_kv, (void*)d_q, (void*)d_bt, (void*)d_sl, (void*)a, (void*)b}) cudaFree(p);
  }
  if (timing) {
    auto us = [&](auto f) { OK(cudaStreamSynchronize(cs)); cudaEvent_t a, b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); for (int i = 0; i < 20; ++i) f(); OK(cudaEventRecord(a, cs)); for (int i = 0; i < 200; ++i) f(); OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b)); float ms; OK(cudaEventElapsedTime(&ms, a, b)); return ms * 5.f; };
    std::printf("     us: local %.1f merge %.1f | hist1 %.1f hist2 %.1f emit %.1f\n", us([&] { local(1); }), us([&] { merge(); }), us([&] { k1(1); }), us([&] { k2(1); }), us([&] { k3(1); }));
  }
  for (int r = 0; r < R; ++r) { cudaFree(d_s[r]); cudaFree(d_lb[r]); cudaFree(d_cnt[r]); cudaFree(meta[r]); cudaFree(out[r]); }
  cudaFree(pairs); cudaFree(merged); cudaFree(h1); cudaFree(h2); cudaFree(d_t2s); cudaFree(d_pos);
}
int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  OnecatSession se = nullptr; if (onecat_session_create(0, &se) != ONECAT_OK) { std::puts("no session"); return 2; } OnecatStream st = onecat_session_compute_stream(se);
  for (int lv : {0, 1, 3, 40, 2000}) for (bool h : {false, true}) { run(256, 16384, 2048, 64, 1, lv, h, st, false); run(97, 5000, 2048, 64, 3, lv, h, st, false); run(200, 1500, 2048, 64, 2, lv, h, st, false); run(130, 9000, 512, 32, 4, lv, h, st, false); run(128, 70000, 2048, 64, 2, lv, h, st, false); }
  run(256, 8192, 2048, 64, 1, 0, false, st, bench, true); run(256, 3000, 2048, 64, 2, 0, true, st, bench, true); run(256, 1200, 2048, 64, 1, 0, false, st, bench, true);
  if (bench) { run(1024, 32768, 2048, 64, 1, 0, false, st, true, true); run(256, 32768, 2048, 64, 1, 0, false, st, true); run(256, 131072, 2048, 64, 1, 0, false, st, true); run(64, 524288, 2048, 64, 1, 0, false, st, true); }
  std::printf("%s\n", fails ? "FAILED" : "PASSED"); return fails != 0;
}
