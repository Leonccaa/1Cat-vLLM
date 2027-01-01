// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A tree of drafts on one card: which candidates it takes, the verify rows it
// makes, attention in which every row sees its own way only, and the move of the
// cached tokens of the way that was taken. References on the host.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "onecat/ops_attention.h"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond, ...)                          \
  do {                                            \
    ++g_checks;                                   \
    if (!(cond)) {                                \
      if (++g_failed <= 20) {                     \
        std::printf("FAIL %s:%d ", __func__, __LINE__); \
        std::printf(__VA_ARGS__);                 \
        std::printf("\n");                        \
      }                                           \
    }                                             \
  } while (0)
#define OK(call) CHECK((call) == ONECAT_OK, "%s: %s", #call, onecat_last_error())

struct Card {
  OnecatSession s;
  OnecatStream st;
};

struct Dev {
  void* p = nullptr;
  size_t bytes;
  template <typename T>
  Dev(const std::vector<T>& v) : bytes(v.size() * sizeof(T)) {
    cudaMalloc(&p, std::max<size_t>(bytes, 16));
    cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice);
  }
  explicit Dev(size_t n) : bytes(n) {
    cudaMalloc(&p, std::max<size_t>(n, 16));
    cudaMemset(p, 0xAB, n);
  }
  Dev(const Dev&) = delete;
  ~Dev() { cudaFree(p); }
  template <typename T>
  T* as() const { return static_cast<T*>(p); }
  template <typename T>
  std::vector<T> get(const Card& c) const {
    onecat_stream_sync(c.st);
    std::vector<T> v(bytes / sizeof(T));
    cudaMemcpy(v.data(), p, bytes, cudaMemcpyDeviceToHost);
    return v;
  }
};

// ---- Which candidates ------------------------------------------------------

struct Node {
  int level;  // of its children
  int cand;
  int parent;
  double way;
};

// The likeliest `steps` nodes, one after the other, as (tokens in row order, sees).
void tree_on_host(const std::vector<float>& scores, const std::vector<int32_t>& ids, int b, int steps, int c,
                  double scale, std::vector<int32_t>* tok, std::vector<uint32_t>* sees, std::vector<int32_t>* order,
                  std::vector<double>* chances) {
  std::vector<Node> n{{0, 0, -1, 0.0}};
  std::vector<std::vector<bool>> gone{std::vector<bool>(c, false)};
  auto chance = [&](const Node& at, int j) {
    const float* row = &scores[((static_cast<size_t>(b) * steps + at.level) * c + at.cand) * c];
    double most = -1e300, sum = 0.0;
    for (int i = 0; i < c; ++i) most = std::max(most, static_cast<double>(row[i]));
    for (int i = 0; i < c; ++i) sum += std::exp((row[i] - most) / scale);
    return at.way + (row[j] - most) / scale - std::log(sum);
  };
  std::vector<int> first{0};
  while (static_cast<int>(n.size()) <= steps) {
    double best = -1e300;
    int who = 0, what = 0;
    for (size_t i = 0; i < n.size(); ++i) {
      if (n[i].level >= steps) continue;
      for (int j = 0; j < c; ++j) {
        if (gone[i][j]) continue;
        const double v = chance(n[i], j);
        if (v > best) best = v, who = static_cast<int>(i), what = j;
      }
    }
    gone[who][what] = true;
    if (first[who] == 0) first[who] = static_cast<int>(n.size());
    n.push_back({n[who].level + 1, what, who, best});
    gone.emplace_back(c, false);
    first.push_back(0);
  }
  std::vector<int> place(n.size(), -1);
  int row = 0;
  for (int i = 0;; i = first[i]) {
    place[i] = row++;
    if (first[i] == 0) break;
  }
  for (size_t i = 1; i < n.size(); ++i) if (place[i] < 0) place[i] = row++;
  order->clear();
  chances->clear();
  for (size_t i = 1; i < n.size(); ++i) order->push_back(place[i]), chances->push_back(std::exp(n[i].way));
  tok->assign(steps, 0);
  sees->assign(steps + 1, 1u);
  std::vector<uint32_t> own(n.size(), 1u);
  for (size_t i = 1; i < n.size(); ++i) {
    own[i] = own[n[i].parent] | (1u << place[i]);
    (*sees)[place[i]] = own[i];
    (*tok)[place[i] - 1] = ids[(static_cast<size_t>(b) * steps + n[i].level - 1) * c + n[i].cand];
  }
}

void selects(const Card& c, int batch, int steps, int cands, float scale, float spread, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> f(0.0f, spread * scale);
  std::vector<float> scores(static_cast<size_t>(batch) * steps * cands * cands);
  for (auto& x : scores) x = f(rng);
  std::vector<int32_t> ids(static_cast<size_t>(batch) * steps * cands);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(1000 + i);
  Dev ds(scores), di(ids), tok(static_cast<size_t>(batch) * steps * 4), see(static_cast<size_t>(batch) * (steps + 1) * 4),
      ord(tok.bytes), cha(tok.bytes);
  OnecatSpecTreeDesc d{ds.as<float>(), di.as<int32_t>(), tok.as<int32_t>(), see.as<uint32_t>(), ord.as<int32_t>(), cha.as<float>(),
                       batch, steps, cands, scale};
  OK(onecat_spec_selector_tree(&d, c.st));
  const auto go = ord.get<int32_t>(c);
  const auto gc = cha.get<float>(c);
  const auto gt = tok.get<int32_t>(c);
  const auto gs = see.get<uint32_t>(c);
  for (int b = 0; b < batch; ++b) {
    std::vector<int32_t> t;
    std::vector<uint32_t> s;
    std::vector<int32_t> o;
    std::vector<double> w;
    tree_on_host(scores, ids, b, steps, cands, scale, &t, &s, &o, &w);
    CHECK(std::equal(o.begin(), o.end(), go.begin() + b * steps), "order of sequence %d (%d steps, %d candidates)", b, steps, cands);
    for (int i = 0; i < steps; ++i)
      CHECK(std::abs(gc[b * steps + i] - w[i]) <= 2e-5 * w[i] + 1e-12, "chance of node %d of sequence %d: %g, not %g", i, b, gc[b * steps + i], w[i]);
    CHECK(std::equal(t.begin(), t.end(), gt.begin() + b * steps), "tokens of sequence %d (%d steps, %d candidates)", b, steps, cands);
    CHECK(std::equal(s.begin(), s.end(), gs.begin() + b * (steps + 1)), "ways of sequence %d (%d steps, %d candidates)", b, steps, cands);
  }
}

void selects_without_scores(const Card& c) {
  const int steps = 7, cands = 16;
  std::vector<float> scores(steps * cands * cands, std::numeric_limits<float>::quiet_NaN());
  std::vector<int32_t> ids(steps * cands);
  std::iota(ids.begin(), ids.end(), 5);
  Dev ds(scores), di(ids), tok(steps * 4), see((steps + 1) * 4);
  OnecatSpecTreeDesc d{ds.as<float>(), di.as<int32_t>(), tok.as<int32_t>(), see.as<uint32_t>(), nullptr, nullptr, 1, steps, cands, 1.0f};
  OK(onecat_spec_selector_tree(&d, c.st));
  const auto t = tok.get<int32_t>(c);
  const auto s = see.get<uint32_t>(c);
  for (int i = 0; i < steps; ++i) {
    CHECK(t[i] >= 5 && t[i] < 5 + steps * cands, "NaN scores gave token %d", t[i]);
    CHECK((s[i + 1] >> (i + 1)) == 1u && (s[i + 1] & 1u), "NaN scores gave way %x", s[i + 1]);
  }
}

// ---- The verify rows ---------------------------------------------------------

void rows(const Card& c) {
  const int seqs = 5, k = 7, k1 = k + 1;
  std::vector<int32_t> chain(seqs * k), tree(seqs * k), take{1, 0, 1, 1, 0}, tok(seqs * k1, -9), pos(seqs * k1), rope(seqs * k1);
  std::vector<uint32_t> sees(seqs * k1);
  std::mt19937 rng(3);
  for (int i = 0; i < seqs * k; ++i) chain[i] = 100 + i, tree[i] = 900 + i;
  for (int s = 0; s < seqs; ++s) {
    sees[s * k1] = 1u;
    for (int j = 1; j < k1; ++j) sees[s * k1 + j] = sees[s * k1 + rng() % j] | (1u << j);
    for (int j = 0; j < k1; ++j) pos[s * k1 + j] = 50 * s + j, rope[s * k1 + j] = 50 * s + j + 7;
    tok[s * k1] = 40 + s;
  }
  for (int with_rope = 0; with_rope < 2; ++with_rope) {
    Dev a(chain), b(tree), e(sees), f(take), t(tok), p(pos), r(rope), o(static_cast<size_t>(seqs) * k1 * 4);
    OnecatSpecTreeRowsDesc d{a.as<int32_t>(), b.as<int32_t>(), e.as<uint32_t>(), f.as<int32_t>(), t.as<int32_t>(), p.as<int32_t>(),
                             with_rope ? r.as<int32_t>() : nullptr, o.as<uint32_t>(), seqs, k};
    OK(onecat_spec_tree_rows(&d, c.st));
    const auto gt = t.get<int32_t>(c), gp = p.get<int32_t>(c), gr = r.get<int32_t>(c);
    const auto gs = o.get<uint32_t>(c);
    for (int s = 0; s < seqs; ++s)
      for (int j = 0; j < k1; ++j) {
        const int i = s * k1 + j;
        const uint32_t w = take[s] ? sees[i] : (2u << j) - 1u;
        const int place = __builtin_popcount(w) - 1;
        CHECK(gs[i] == w, "row %d of %d sees %x, not %x", j, s, gs[i], w);
        CHECK(gt[i] == (j == 0 ? tok[i] : take[s] ? tree[s * k + j - 1] : chain[s * k + j - 1]), "token of row %d of %d", j, s);
        CHECK(gp[i] == 50 * s + place, "place of row %d of %d is %d", j, s, gp[i]);
        CHECK(gr[i] == 50 * s + 7 + (with_rope ? place : j), "rotary place of row %d of %d is %d", j, s, gr[i]);
      }
  }
}

// ---- Attention ---------------------------------------------------------------

struct Shape {
  int seqs, k1, heads, kv_heads, dim, block, window;
  OnecatKvCodec codec;
  std::vector<int> cached;  // tokens before the round, a sequence
  bool space;               // room for split keys
  bool chain;               // every row behind the one before it
};

double fp8(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const double x = e == 0 ? m / 8.0 * std::pow(2.0, -6) : (1.0 + m / 8.0) * std::pow(2.0, e - 7);
  return b & 128 ? -x : x;
}

void attends(const Card& c, const Shape& h, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> f(-0.7f, 0.7f);
  const int rows = h.seqs * h.k1, D = h.dim;
  std::vector<__half> q(static_cast<size_t>(rows) * h.heads * D), gate(q.size());
  for (auto& x : q) x = __float2half(f(rng));
  for (auto& x : gate) x = __float2half(4.0f * f(rng));
  int longest = 0;
  for (int n : h.cached) longest = std::max(longest, n + h.k1);
  const int per_seq = (longest + h.block - 1) / h.block;
  std::vector<int32_t> perm(per_seq * h.seqs + 2), table, lens, starts{0};
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  table.assign(perm.begin(), perm.begin() + per_seq * h.seqs);
  for (int s = 0; s < h.seqs; ++s) lens.push_back(h.cached[s] + h.k1), starts.push_back((s + 1) * h.k1);
  const size_t slots = perm.size() * h.block * h.kv_heads;
  const bool half = h.codec == ONECAT_KV_FP16;
  std::vector<uint8_t> k(slots * D * (half ? 2 : 1)), v(k.size());
  std::vector<float> ks(slots), vs(slots);
  for (auto* b : {&k, &v})
    for (size_t i = 0; i < slots * D; ++i) {
      if (half) { const __half x = __float2half(f(rng)); std::memcpy(&(*b)[2 * i], &x, 2); }
      else if (h.codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) (*b)[i] = static_cast<uint8_t>(static_cast<int>(rng() % 255u) - 127);
      else (*b)[i] = static_cast<uint8_t>((rng() % 100u) | ((rng() & 1u) << 7));
    }
  for (auto* b : {&ks, &vs}) for (auto& x : *b) x = 0.002f + 0.004f * (rng() % 1000u) / 1000.0f;
  std::vector<uint32_t> sees(rows);
  for (int s = 0; s < h.seqs; ++s) {
    sees[s * h.k1] = 1u;
    for (int j = 1; j < h.k1; ++j) sees[s * h.k1 + j] = sees[s * h.k1 + (h.chain ? j - 1 : rng() % j)] | (1u << j);
  }
  Dev dq(q), dg(gate), dk(k), dv(v), dks(ks), dvs(vs), dt(table), dl(lens), dst(starts), ds(sees), out(q.size() * 2),
      ws(h.space ? size_t{64} << 20 : 16);
  OnecatPagedAttnDesc d{};
  d.q = dq.p; d.k_cache = dk.p; d.v_cache = dv.p;
  d.k_scales = half ? nullptr : dks.p;
  d.v_scales = half ? nullptr : dvs.p;
  d.block_table = dt.as<int32_t>(); d.seq_lens = dl.as<int32_t>(); d.query_start_loc = dst.as<int32_t>();
  d.output = out.p;
  d.workspace = h.space ? ws.p : nullptr;
  d.workspace_bytes = h.space ? ws.bytes : 0;
  d.num_seqs = h.seqs; d.num_tokens = rows; d.max_q_len = h.k1; d.max_kv_len = longest; d.max_blocks_per_seq = per_seq;
  d.num_q_heads = h.heads; d.num_kv_heads = h.kv_heads; d.head_dim = D; d.block_size = h.block; d.sliding_window = h.window;
  d.softmax_scale = 5.0f / std::sqrt(static_cast<float>(D)); d.kv_codec = h.codec; d.is_causal = true;
  OK(onecat_spec_tree_attention(c.s, &d, dg.p, ds.as<uint32_t>(), c.st));
  const auto got = out.get<__half>(c);
  auto at = [&](const std::vector<uint8_t>& b, const std::vector<float>& sc, size_t slot, int i) {
    const size_t e = slot * D + i;
    if (half) { __half x; std::memcpy(&x, &b[2 * e], 2); return static_cast<double>(__half2float(x)); }
    if (h.codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) return static_cast<int8_t>(b[e]) * static_cast<double>(sc[slot]);
    return fp8(b[e]) * static_cast<double>(sc[slot]);
  };
  double worst = 0.0;
  for (int r = 0; r < rows; ++r) {
    const int s = r / h.k1, cached = h.cached[s], place = __builtin_popcount(sees[r]) - 1;
    std::vector<int> reads;
    for (int t = h.window > 0 ? std::max(0, cached + place - h.window + 1) : 0; t < cached; ++t) reads.push_back(t);
    for (int j = 0; j < h.k1; ++j) if (sees[r] >> j & 1u) reads.push_back(cached + j);
    for (int g = 0; g < h.heads; ++g) {
      const size_t row = (static_cast<size_t>(r) * h.heads + g) * D;
      std::vector<double> w(reads.size());
      std::vector<size_t> slot(reads.size());
      double m = -1e300, sum = 0.0;
      for (size_t i = 0; i < reads.size(); ++i) {
        const int t = reads[i];
        slot[i] = (static_cast<size_t>(table[s * per_seq + t / h.block]) * h.block + t % h.block) * h.kv_heads + g / (h.heads / h.kv_heads);
        double dot = 0.0;
        for (int x = 0; x < D; ++x) dot += __half2float(q[row + x]) * at(k, ks, slot[i], x);
        m = std::max(m, w[i] = dot * d.softmax_scale);
      }
      for (auto& x : w) sum += x = std::exp(x - m);
      for (int x = 0; x < D; ++x) {
        double o = 0.0;
        for (size_t i = 0; i < reads.size(); ++i) o += w[i] / sum * at(v, vs, slot[i], x);
        o /= 1.0 + std::exp(-static_cast<double>(__half2float(gate[row + x])));
        const double e = std::abs(o - __half2float(got[row + x]));
        worst = std::isfinite(e) ? std::max(worst, e) : 1e9;
      }
    }
  }
  CHECK(worst < 2.5e-3, "%d sequences of %d rows, %d heads on %d of %d, window %d, codec %d, first %d cached: off by %.2g", h.seqs, h.k1,
        h.heads, h.kv_heads, D, h.window, static_cast<int>(h.codec), h.cached[0], worst);
  if (h.chain) {  // and the same bits as without the words
    Dev plain(q.size() * 2);
    d.output = plain.p;
    OK(onecat_paged_attention_gated_fp16(c.s, &d, dg.p, c.st));
    const auto want = plain.get<__half>(c);
    const bool same_tiles = h.window == 0 || *std::max_element(h.cached.begin(), h.cached.end()) + h.k1 <= h.window;
    CHECK(!same_tiles || std::memcmp(want.data(), got.data(), want.size() * 2) == 0, "a chain written as a tree gives other bits");
  }
}

void refuses(const Card& c) {
  std::vector<uint32_t> w(64, 1u);
  std::vector<int32_t> z(64, 0);
  Dev a(size_t{1} << 20), s(w), t(z);
  OnecatPagedAttnDesc d{};
  d.q = d.k_cache = d.v_cache = a.p;
  d.block_table = d.seq_lens = d.query_start_loc = t.as<int32_t>();
  d.output = a.p;
  d.num_seqs = 1; d.num_tokens = 9; d.max_q_len = 9; d.max_kv_len = 9; d.max_blocks_per_seq = 1;
  d.num_q_heads = 8; d.num_kv_heads = 1; d.head_dim = 128; d.block_size = 16; d.softmax_scale = 1.0f;
  d.kv_codec = ONECAT_KV_FP16; d.is_causal = true;
  auto refused = [&] { return onecat_spec_tree_attention(c.s, &d, nullptr, s.as<uint32_t>(), c.st) == ONECAT_ERR_UNSUPPORTED; };
  CHECK(refused(), "nine rows are not refused");
  d.num_tokens = d.max_q_len = 8;
  d.head_dim = 256;
  CHECK(refused(), "head_dim 256 is not refused");
}

// ---- The move ------------------------------------------------------------------

void moves(const Card& c, int layers, int n, int token_bytes, int scales) {
  std::mt19937 rng(layers + 7 * n + token_bytes);
  const int slots = 96;
  std::vector<int32_t> pairs(4 * n);
  for (int l = 0; l < 2; ++l)
    for (int i = 0; i < n; ++i) {  // ways that overlap: slot 8 s + to takes 8 s + from, from > to
      const int s = i / 7, to = 1 + i % 7;
      pairs[(l * n + i) * 2] = l * 40 + 8 * s + to + 1;
      pairs[(l * n + i) * 2 + 1] = l * 40 + 8 * s + to;
    }
  std::vector<std::vector<uint8_t>> data;
  std::vector<std::vector<float>> sc;
  for (int i = 0; i < 2 * layers; ++i) {
    data.emplace_back(static_cast<size_t>(slots) * token_bytes);
    for (auto& x : data.back()) x = static_cast<uint8_t>(rng());
    sc.emplace_back(static_cast<size_t>(slots) * std::max(scales, 1));
    for (auto& x : sc.back()) x = static_cast<float>(rng() % 100000);
  }
  std::vector<std::unique_ptr<Dev>> dd, dsc;
  std::vector<OnecatKvMoveLayer> l(layers);
  for (int i = 0; i < 2 * layers; ++i) dd.push_back(std::make_unique<Dev>(data[i])), dsc.push_back(std::make_unique<Dev>(sc[i]));
  for (int i = 0; i < layers; ++i)
    l[i] = {dd[2 * i]->p, dd[2 * i + 1]->p, scales ? dsc[2 * i]->as<float>() : nullptr, scales ? dsc[2 * i + 1]->as<float>() : nullptr,
            token_bytes, scales, i % 3 == 1, 0};
  Dev dl(l), dp(pairs);
  OnecatKvMoveDesc d{dl.as<OnecatKvMoveLayer>(), dp.as<int32_t>(), layers, n};
  OK(onecat_kv_move_tokens(&d, c.st));
  for (int i = 0; i < 2 * layers; ++i) {
    auto want = data[i];
    auto ws = sc[i];
    const int32_t* own = &pairs[(l[i / 2].list * n) * 2];
    for (int m = 0; m < n; ++m) {
      std::memcpy(&want[static_cast<size_t>(own[2 * m + 1]) * token_bytes], &data[i][static_cast<size_t>(own[2 * m]) * token_bytes], token_bytes);
      for (int x = 0; x < scales; ++x) ws[own[2 * m + 1] * scales + x] = sc[i][own[2 * m] * scales + x];
    }
    CHECK(dd[i]->get<uint8_t>(c) == want, "%d layers, %d moves, %d bytes: cache %d", layers, n, token_bytes, i);
    CHECK(dsc[i]->get<float>(c) == ws, "%d layers, %d moves, %d bytes: scales %d", layers, n, token_bytes, i);
  }
}

double us_each(const Card& c, int times, const auto& launch) {
  OnecatEvent a = nullptr, b = nullptr;
  onecat_event_create(c.s, true, &a);
  onecat_event_create(c.s, true, &b);
  for (int i = 0; i < 20; ++i) launch();
  onecat_event_record(a, c.st);
  for (int i = 0; i < times; ++i) launch();
  onecat_event_record(b, c.st);
  onecat_event_sync(b);
  float us = 0.0f;
  onecat_event_elapsed_us(a, b, &us);
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  return us / times;
}

void times(const Card& c) {
  const int steps = 7, cands = 16;
  std::mt19937 rng(1);
  std::normal_distribution<float> f(0.0f, 2.0f);
  for (int batch : {1, 4}) {
    std::vector<float> scores(batch * steps * cands * cands);
    for (auto& x : scores) x = f(rng);
    Dev ds(scores), di(std::vector<int32_t>(batch * steps * cands, 1)), tok(batch * steps * 4), see(batch * (steps + 1) * 4);
    OnecatSpecTreeDesc d{ds.as<float>(), di.as<int32_t>(), tok.as<int32_t>(), see.as<uint32_t>(), nullptr, nullptr, batch, steps, cands, 1.0f};
    std::printf("TIME tree of %d sequences %.1f us\n", batch, us_each(c, 200, [&] { onecat_spec_selector_tree(&d, c.st); }));
  }
  std::vector<std::unique_ptr<Dev>> room;
  std::vector<OnecatKvMoveLayer> l(57);
  for (int i = 0; i < 57; ++i) {
    room.push_back(std::make_unique<Dev>(size_t{1} << 20));
    auto* p = room.back()->as<uint8_t>();
    l[i] = {p, p + (1 << 18), reinterpret_cast<float*>(p + (2 << 18)), reinterpret_cast<float*>(p + (3 << 18)), 128, 1, 0, 0};
  }
  Dev dl(l), dp(std::vector<int32_t>(64, 3));
  OnecatKvMoveDesc m{dl.as<OnecatKvMoveLayer>(), dp.as<int32_t>(), 57, 4};
  std::printf("TIME move of 4 tokens in 57 layers %.1f us\n", us_each(c, 200, [&] { onecat_kv_move_tokens(&m, c.st); }));
}

}  // namespace

int main() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
    std::printf("SKIP no card\n");
    return 0;
  }
  Card c{};
  OK(onecat_session_create(0, &c.s));
  OK(onecat_stream_create(c.s, 0, &c.st));
  for (int batch : {1, 3, 9})
    for (int steps : {1, 2, 4, 7, 15})
      for (float scale : {1.0f, 0.196f})
        for (float spread : {0.4f, 2.0f, 6.0f}) selects(c, batch, steps, 16, scale, spread, 11u * batch + steps);
  selects(c, 2, 7, 5, 1.0f, 1.5f, 77);
  selects(c, 2, 7, 32, 1.0f, 1.5f, 78);
  selects_without_scores(c);
  rows(c);
  for (OnecatKvCodec codec : {ONECAT_KV_FP16, ONECAT_KV_INT8_PER_TOKEN_HEAD, ONECAT_KV_FP8_E4M3})
    for (bool chain : {false, true})
      for (bool space : {true, false}) {
        attends(c, {1, 8, 8, 1, 128, 32, 0, codec, {0}, space, chain}, 1);
        attends(c, {1, 8, 8, 1, 128, 32, 0, codec, {777}, space, chain}, 2);
        attends(c, {1, 8, 8, 1, 128, 32, 100, codec, {777}, space, chain}, 3);
        attends(c, {4, 8, 8, 1, 128, 32, 100, codec, {30, 99, 100, 645}, space, chain}, 4);
        attends(c, {4, 5, 8, 2, 128, 16, 0, codec, {1, 31, 32, 645}, space, chain}, 5);
        attends(c, {2, 3, 4, 1, 64, 16, 40, codec, {39, 300}, space, chain}, 6);
        // Two heads on a key: neighbouring rows of a tile are other tokens.
        attends(c, {2, 8, 2, 1, 128, 32, 100, codec, {5, 700}, space, chain}, 7);
      }
  attends(c, {1, 8, 8, 1, 128, 32, 2048, ONECAT_KV_INT8_PER_TOKEN_HEAD, {5000}, true, false}, 9);
  refuses(c);
  moves(c, 57, 7, 128, 1);
  moves(c, 5, 28, 512, 4);
  moves(c, 1, 1, 16, 0);
  moves(c, 90, 3, 256, 0);
  times(c);
  onecat_stream_destroy(c.st);
  onecat_session_destroy(c.s);
  std::printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}
