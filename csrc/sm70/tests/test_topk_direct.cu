// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// onecat_attn_mla_index_topk_direct on four GPUs against a top-k worked out on the host: every rank
// lists its own part of the global selection, each token once, spread evenly over the list.
// Then the token-sparse attention over that list against the merged one. With --bench, the times
// beside local top-k, all-gather and merge.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/comm.h"
#include "runtime/internal.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
namespace {
constexpr int R = 4;
int fails = 0;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::_Exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::_Exit(2); } } while (0)
template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T) + 64)); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> T* room(size_t n) { T* p; OK(cudaMalloc(&p, n * sizeof(T) + 64)); OK(cudaMemset(p, 0x5a, n * sizeof(T))); return p; }
OnecatSession sess[R]; OnecatStream st[R]; OnecatComm comm[R];

unsigned order(unsigned short raw) { return raw == 0xFC00 || (raw & 0x7FFF) > 0x7C00 ? 0u : (raw ^ ((raw & 0x8000) ? 0xFFFF : 0x8000)) & 0xFFFF; }

void run(int rows, int ctx, int topk, int page, int seqs, int levels, bool holes, int bench) {
  std::mt19937 rng(rows * 7 + ctx + levels);
  const int blocks = (ctx + page - 1) / page, own = (blocks + R - 1) / R, stride = (own * page + 7) & ~7;
  std::vector<int> t2s(rows), pos(rows);
  for (int i = 0; i < rows; ++i) { t2s[i] = (rng() % 40 == 0 && holes) ? -1 : int(i * seqs / rows); pos[i] = holes ? int(rng() % ctx) : ctx - 1 - (rows - 1 - i); }
  std::uniform_int_distribution<int> lv(0, std::max(levels - 1, 0)); std::normal_distribution<float> nd(0.f, 3.f);
  std::vector<std::vector<unsigned short>> s(R); std::vector<std::vector<int>> lb(R), cnt(R);
  for (int r = 0; r < R; ++r) {
    lb[r].assign(size_t(seqs) * own, 0); cnt[r].assign(seqs, 0); s[r].resize(size_t(rows) * stride);
    for (int q = 0; q < seqs; ++q) for (int b = r; b < blocks; b += R) lb[r][size_t(q) * own + cnt[r][q]++] = b;
    for (auto& x : s[r]) { x = __half_as_ushort(__float2half(levels > 0 ? (lv(rng) - levels / 2) * 0.25f : nd(rng))); if (holes && rng() % 50 == 0) x = 0xFC00; }
  }
  // Key descending, then rank, then column.
  std::vector<std::vector<int>> want(size_t(R) * rows);
  for (int i = 0; i < rows; ++i) {
    if (t2s[i] < 0) continue;
    std::vector<std::pair<uint64_t, int>> all;
    for (int r = 0; r < R; ++r) for (int c = 0; c < cnt[r][t2s[i]] * page; ++c) {
      const int g = lb[r][size_t(t2s[i]) * own + c / page] * page + c % page; const unsigned k = order(s[r][size_t(i) * stride + c]);
      if (g <= pos[i] && k) all.push_back({(uint64_t(65535 - k) << 34) | (uint64_t(r) << 32) | unsigned(c), g});
    }
    const size_t n = std::min<size_t>(all.size(), topk); std::partial_sort(all.begin(), all.begin() + n, all.end());
    for (size_t j = 0; j < n; ++j) want[size_t((all[j].first >> 32) & 3) * rows + i].push_back(all[j].second);
  }
  std::vector<std::vector<int>> got(R); double us[R][3] = {}, worst[R] = {}; std::atomic<int> ready{0};
  auto rank = [&](int r) {
    OK(cudaSetDevice(r)); cudaStream_t cs = onecat::detail::unwrap_stream(st[r]);
    int *d_t2s = up(t2s), *d_pos = up(pos), *d_lb = up(lb[r]), *d_cnt = up(cnt[r]); auto* d_s = up(s[r]);
    auto* out = room<int>(size_t(rows) * topk); auto* merged = room<int>(size_t(rows) * topk);
    auto* mine = room<uint64_t>(size_t(rows) * topk); auto* pairs = room<uint64_t>(size_t(R) * rows * topk);
    OnecatMlaTopkLocalDesc d{}; d.scores_fp16 = d_s; d.token_to_seq = d_t2s; d.positions = d_pos; d.owned_lb = d_lb; d.owned_counts = d_cnt;
    d.num_rows = rows; d.score_stride = stride; d.max_owned_blocks = own; d.page_size_comp = page; d.ratio = 1; d.elem_group_size = 1; d.topk = topk;
    auto direct = [&] { d.out_topk_i32 = out; d.out_pairs_u64 = nullptr; ST(onecat_attn_mla_index_topk_direct(comm[r], &d, st[r])); };
    auto today = [&] {
      d.out_topk_i32 = nullptr; d.out_pairs_u64 = mine; ST(onecat_attn_mla_index_topk_local(&d, st[r]));
      ST(onecat_comm_all_gather(comm[r], mine, pairs, size_t(rows) * topk * 8, ONECAT_DTYPE_UINT8, st[r]));
      OnecatMlaTopkMergeDesc m{}; m.gathered_pairs_u64 = pairs; m.out_topk_i32 = merged; m.num_rows = rows; m.dcp_size = R; m.topk = topk; m.sort_ascending = 0;
      ST(onecat_attn_mla_index_topk_merge(&m, st[r])); };
    auto line_up = [&] { OK(cudaStreamSynchronize(cs)); const int n = ready.fetch_add(1) + 1, goal = (n + R - 1) / R * R; while (ready.load() < goal) {} };
    for (int i = 0; i < 3; ++i) direct();
    today(); OK(cudaStreamSynchronize(cs));
    got[r].resize(size_t(rows) * topk); OK(cudaMemcpy(got[r].data(), out, got[r].size() * 4, cudaMemcpyDeviceToHost));
    if (page == 64 && topk == 2048) {
      constexpr int D = 256, H = 4; std::mt19937 g2(5 + r); std::normal_distribution<float> n2(0.f, 1.f); std::mt19937 gq(77);
      std::vector<unsigned short> kv(size_t(own) * page * D), q(size_t(R) * rows * H * D);
      for (auto& x : kv) x = __half_as_ushort(__float2half(n2(g2) * 0.9f)); for (auto& x : q) x = __half_as_ushort(__float2half(n2(gq) * 0.9f));
      std::vector<int> bt(size_t(seqs) * blocks), sl(seqs, ctx); for (int a = 0; a < seqs; ++a) for (int b = 0; b < blocks; ++b) bt[size_t(a) * blocks + b] = b;
      auto* d_kv = up(kv); auto* d_q = up(q); auto* d_bt = up(bt); auto* d_sl = up(sl);
      const size_t vals = size_t(rows) * H * D, stride_b = vals * 2 + size_t(rows) * H * 4, ws = size_t(rows) * R * H * 32 * (D + 1) * 4 + 64;
      auto* a = room<unsigned char>(stride_b * R); auto* b = room<unsigned char>(stride_b * R); auto* work = room<float>(ws / 4 + 1);
      auto attend = [&](const int* list, unsigned char* o) {
        OnecatDcpTokenSparseMqaDesc x{}; x.q = d_q; x.k_cache = d_kv; x.v_cache = d_kv; x.block_table = d_bt; x.topk_tokens = list; x.token_to_seq = d_t2s; x.seq_lens = d_sl; x.query_positions = d_pos;
        x.out_local = o; x.lse_local = reinterpret_cast<float*>(o + vals * 2); x.peer_stride_bytes = int64_t(stride_b); x.num_seqs = seqs; x.num_tokens = rows; x.top_k = topk; x.topk_stride = topk;
        x.max_blocks_per_seq = blocks; x.num_q_heads = H; x.num_kv_heads = 1; x.head_dim = D; x.block_size = page; x.dcp_size = R; x.dcp_rank = r; x.virtual_dummy_block = -1; x.phys_dummy_block = -1; x.q_is_ag_layout = 1; x.softmax_scale = 1.f / 16; x.kv_codec = ONECAT_KV_FP16;
        x.workspace = work; x.workspace_bytes = ws;
        cudaEvent_t e0, e1; OK(cudaEventCreate(&e0)); OK(cudaEventCreate(&e1)); OK(cudaEventRecord(e0, cs)); constexpr int N = 20;
        for (int i = 0; i < N; ++i) ST(onecat_attn_dcp_token_sparse_mqa(&x, st[r]));
        OK(cudaEventRecord(e1, cs)); OK(cudaEventSynchronize(e1)); float ms; OK(cudaEventElapsedTime(&ms, e0, e1)); cudaEventDestroy(e0); cudaEventDestroy(e1); return ms * 1e3 / N; };
      attend(merged, a); us[r][0] = attend(merged, a); us[r][1] = attend(out, b);
      std::vector<unsigned char> x(stride_b * R), y(x.size()); OK(cudaMemcpy(x.data(), a, x.size(), cudaMemcpyDeviceToHost)); OK(cudaMemcpy(y.data(), b, y.size(), cudaMemcpyDeviceToHost));
      for (int g = 0; g < R; ++g) {
        const auto* p = reinterpret_cast<const __half*>(x.data() + g * stride_b); const auto* w = reinterpret_cast<const __half*>(y.data() + g * stride_b);
        double e = 0, n = 0; for (size_t i = 0; i < vals; ++i) { const double u = __half2float(p[i]), v = __half2float(w[i]); e += (u - v) * (u - v); n += u * u; }
        worst[r] = std::max(worst[r], std::sqrt(e / std::max(n, 1e-30)));
      }
      for (void* p : {(void*)d_kv, (void*)d_q, (void*)d_bt, (void*)d_sl, (void*)a, (void*)b, (void*)work}) cudaFree(p);
    }
    double t[2] = {};
    if (bench > 0) for (int w = 0; w < 2; ++w) {
      cudaEvent_t a, b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); line_up();
      auto go = [&] { w ? today() : direct(); }; for (int i = 0; i < 20; ++i) go();
      OK(cudaEventRecord(a, cs)); for (int i = 0; i < bench; ++i) go(); OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b)); float ms; OK(cudaEventElapsedTime(&ms, a, b)); t[w] = ms * 1e3 / bench;
    }
    if (r == 0) { static double last[2]; last[0] = t[0]; last[1] = t[1]; us[1][2] = last[0]; us[2][2] = last[1]; }
    line_up();
    for (void* p : {(void*)d_t2s, (void*)d_pos, (void*)d_lb, (void*)d_cnt, (void*)d_s, (void*)out, (void*)merged, (void*)mine, (void*)pairs}) cudaFree(p);
  };
  std::vector<std::thread> th; for (int r = 0; r < R; ++r) th.emplace_back(rank, r); for (auto& x : th) x.join();
  long bad = 0, taken = 0;
  for (int r = 0; r < R; ++r) for (int i = 0; i < rows; ++i) {
    auto& w = want[size_t(r) * rows + i]; const int* g = &got[r][size_t(i) * topk]; std::vector<int> have;
    for (int p = 0; p < topk; ++p) if (g[p] != -1) have.push_back(g[p]);
    for (int c = 0; c < topk; c += topk / 32) { const long n = std::count_if(g + c, g + c + topk / 32, [](int v) { return v != -1; }); bad += n > long(w.size()) / 32 + 1; }
    std::sort(w.begin(), w.end()); std::sort(have.begin(), have.end()); if (w != have && bad++ == 0) std::printf("  rank %d row %d: %zu listed, %zu wanted\n", r, i, have.size(), w.size());
    taken += w.size();
  }
  const double off = *std::max_element(worst, worst + R); bad += off > 2e-3; fails += bad != 0;
  std::printf("%s rows %d ctx %d k %d page %d seqs %d levels %d holes %d: %ld entries, %ld wrong; attention off by %.1e rms", bad ? "FAIL" : "ok  ", rows, ctx, topk, page, seqs, levels, holes, taken, bad, off);
  if (bench) std::printf(" | us: direct %.1f, today %.1f; attention %.1f on the spread list, %.1f on the merged", us[1][2], us[2][2], us[0][1], us[0][0]);
  std::puts(""); std::fflush(stdout);
}
}  // namespace
int main(int argc, char** argv) {
  const int bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0 ? 300 : 0; const bool quick = argc > 2;
  int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess || n < R) { std::puts("SKIPPED: needs four GPUs"); return 0; }
  for (int r = 0; r < R; ++r) { ST(onecat_session_create(r, &sess[r])); st[r] = onecat_session_compute_stream(sess[r]); }
  ST(onecat_comm_create_local_p2p(sess, R, comm)); if (!onecat_comm_has_nvlink_p2p(comm[0])) { std::puts("SKIPPED: no NVLink"); return 0; }
  if (!quick) for (int lv : {0, 1, 3, 40, 2000}) for (bool h : {false, true}) { run(4, 16384, 2048, 64, 1, lv, h, 0); run(1, 5000, 2048, 64, 1, lv, h, 0); run(7, 1500, 2048, 64, 2, lv, h, 0); run(32, 9000, 512, 32, 4, lv, h, 0); run(64, 12000, 2048, 64, 8, lv, h, 0); }
  for (int c : {1500, 8192, 32768, 131072, 524288}) run(4, c, 2048, 64, 1, 0, false, bench);
  run(1, 32768, 2048, 64, 1, 0, false, bench); run(8, 32768, 2048, 64, 1, 0, false, bench); run(16, 32768, 2048, 64, 4, 0, false, bench); run(32, 32768, 2048, 64, 8, 0, false, bench); run(64, 32768, 2048, 64, 8, 0, false, bench);
  std::printf("%s\n", fails ? "FAILED" : "PASSED"); return fails != 0;
}
