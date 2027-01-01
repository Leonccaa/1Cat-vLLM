// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Rotary positions of the QSA page index, against a CPU
// computation of the Hugging Face Qwen4 indexer: Q turns by the token's own
// M-RoPE position, a compressed key by that of the first token of its group,
// whether that token came with the same step or an earlier one. Behind a
// picture those positions differ from the KV positions.
//
// Requests with a picture at the start, in the middle, across a group boundary
// and at the end of the prompt are fed in chunks (prompt with [T,H,W], decode
// with one rotary position per token) through every kernel of the index: the
// one-launch kernel with at most 8 and with more tokens per request, the three
// kernels above 64 tokens, and the fused d256 kernel. Each also speculatively,
// going on from an accepted token's ring slot, and across a copied slot. The
// draft's prompt pass (no queries, then its output tokens without a ring
// write) and INT8 and sharded index rows are covered as well.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, ...)                                            \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
      std::fprintf(stderr, __VA_ARGS__);                                 \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error()); \
      ++g_failures;                                                      \
      return false;                                                      \
    }                                                                    \
  } while (0)

constexpr int kDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kQkRow = (kIdxHeads + 1) * kDim;
constexpr int kGroups = 4;  // compressed rows per index page
constexpr int kMaxPages = 32;
constexpr int kMaxRequests = 8;
constexpr int kPositions = 512;
constexpr int kHeadDim = 256;
constexpr int kQHeads = 2;
constexpr int kKvHeads = 1;
constexpr int kSlots = 512;
constexpr size_t kSlotBytes = ONECAT_QSA_RING_SLOT_BYTES;
constexpr float kEps = 1e-6f;

struct Rng {
  uint64_t s;
  float uni(float lo, float hi) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return lo +
           (hi - lo) * static_cast<float>((s >> 11) & 0xffffffu) / 16777216.0f;
  }
};

struct Dev {
  void* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t bytes) : n(bytes) {
    if (cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
  }
  ~Dev() {
    if (p) cudaFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  template <typename T>
  bool put(const std::vector<T>& h) {
    return p && h.size() * sizeof(T) <= n &&
           cudaMemcpy(p, h.data(), h.size() * sizeof(T),
                      cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess;
  }
  bool fill(int byte) {
    return p && cudaMemset(p, byte, n) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess;
  }
  template <typename T>
  std::vector<T> get() const {
    std::vector<T> h(n / sizeof(T));
    if (cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost) != cudaSuccess)
      h.clear();
    return h;
  }
};

// A picture of `height` x `width` merged patches before prompt token `at`.
struct Picture {
  int at, height, width;
};

using Triple = std::array<int32_t, 3>;

struct Request {
  int prompt_len = 0;
  int delta = 0;               // rotary minus KV position behind the pictures
  std::vector<Triple> rotary;  // every token, prompt and generated
  std::vector<__half> qk;      // [len, kQkRow]
};

// Hugging Face get_rope_index: text counts up on all axes; a picture starts at
// the running position, counts rows and columns, and moves it on by its longest
// side.
Request make_request(Rng& rng, int len, int prompt_len,
                     const std::vector<Picture>& pictures) {
  Request r;
  r.prompt_len = prompt_len;
  int next = 0, token = 0;
  size_t picture = 0;
  while (token < prompt_len) {
    if (picture < pictures.size() && pictures[picture].at == token) {
      const Picture& p = pictures[picture++];
      for (int h = 0; h < p.height; ++h)
        for (int w = 0; w < p.width; ++w, ++token)
          r.rotary.push_back({next, next + h, next + w});
      next += std::max(p.height, p.width);
    } else {
      r.rotary.push_back({next, next, next});
      ++next;
      ++token;
    }
  }
  r.delta = next - token;
  for (; token < len; ++token)
    r.rotary.push_back({token + r.delta, token + r.delta, token + r.delta});
  r.qk.resize(static_cast<size_t>(len) * kQkRow);
  for (auto& v : r.qk) v = __float2half(rng.uni(-3.0f, 3.0f));
  return r;
}

struct Model {
  std::vector<__half> q_norm, k_norm;
  std::vector<float> cos_sin;  // [kPositions, 64]
  int section[3] = {11, 11, 10};
  bool interleaved = true;
};

// Which of T, H, W turns rotary frequency i (HF apply_interleaved_mrope).
std::array<int, 32> axis_of(const Model& m) {
  std::array<int, 32> axis{};
  if (m.interleaved) {
    for (int dim = 1; dim <= 2; ++dim)
      for (int i = dim; i < m.section[dim] * 3; i += 3) axis[i] = dim;
  } else {
    int i = 0;
    for (int dim = 0; dim <= 2; ++dim)
      for (int n = 0; n < m.section[dim]; ++n) axis[i++] = dim;
  }
  return axis;
}

// GemmaRMSNorm, then NeoX RoPE on the first 64 dimensions.
std::array<float, kDim> norm_and_turn(const Model& m,
                                      std::array<float, kDim> x,
                                      const std::vector<__half>& weight,
                                      const Triple& at) {
  float squares = 0.0f;
  for (float v : x) squares += v * v;
  const float scale = 1.0f / std::sqrt(squares / kDim + kEps);
  for (int i = 0; i < kDim; ++i)
    x[i] *= scale * (1.0f + __half2float(weight[i]));
  const auto axis = axis_of(m);
  std::array<float, kDim> out = x;
  for (int i = 0; i < 32; ++i) {
    const float c = m.cos_sin[at[axis[i]] * 64 + i];
    const float s = m.cos_sin[at[axis[i]] * 64 + 32 + i];
    out[i] = x[i] * c - x[i + 32] * s;
    out[i + 32] = x[i + 32] * c + x[i] * s;
  }
  return out;
}

struct Tally {
  float worst = 0.0f;
  int rows = 0, bad = 0;
  // `step` is the quantization step of the stored row, 0 for FP16.
  void add(const std::array<float, kDim>& got,
           const std::array<float, kDim>& want, float step = 0.0f) {
    float row = 0.0f;
    for (int i = 0; i < kDim; ++i)
      row = std::max(
          row, std::max(0.0f, std::fabs(got[i] - want[i]) - 0.5f * step) /
                   std::max(1.0f, std::fabs(want[i])));
    worst = std::max(worst, row);
    ++rows;
    if (!(row <= 4e-3f)) ++bad;
  }
  void add(const __half* got, const std::array<float, kDim>& want) {
    std::array<float, kDim> x;
    for (int i = 0; i < kDim; ++i) x[i] = __half2float(got[i]);
    add(x, want);
  }
};

// How the index stores its rows: codec 0 FP16, 1 INT8 with an FP32 scale; a
// shard keeps group g of a page only if g % count == rank, at row g / count.
struct Rows {
  int codec = 0, rank = 0, count = 1;
  // Whether `group` of the request is on this shard, and where.
  bool find(int request, int group, size_t& row) const {
    const int page = request * kMaxPages + group / kGroups;
    const int in_page = group % kGroups;
    row = static_cast<size_t>(page) * (kGroups / count) + in_page / count;
    return in_page % count == rank;
  }
  void check(const std::vector<uint8_t>& index, size_t row,
             const std::array<float, kDim>& want, Tally& keys) const {
    if (codec == 0) {
      keys.add(reinterpret_cast<const __half*>(index.data()) + row * kDim, want);
      return;
    }
    const uint8_t* at = index.data() + row * (kDim + 4);
    float scale = 0.0f;
    std::memcpy(&scale, at + kDim, 4);
    std::array<float, kDim> got;
    for (int i = 0; i < kDim; ++i)
      got[i] = static_cast<float>(static_cast<int8_t>(at[i])) * scale;
    keys.add(got, want, scale);
  }
};

enum class Kernel { kPreIndex, kFused };

struct Plan {
  const char* name;
  std::vector<int> chunks;  // tokens per request and step, cycled
  Kernel decode = Kernel::kPreIndex;
  bool speculative = false;
  bool copy_slot = false;  // move every request to a copy of its slot
  Rows rows = {};
  bool draft = false;  // prompt steps compute no queries
};

struct Harness {
  OnecatStream stream;
  Model model;
  std::vector<Request> requests;
  Dev ring{kSlots * kSlotBytes};
  Dev index{size_t{kMaxRequests} * kMaxPages * kGroups * kDim * 2};
  Dev qn{kDim * 2}, kn{kDim * 2}, cos_sin{kPositions * 64 * 4};

  bool init(uint64_t seed, bool interleaved) {
    Rng rng{seed};
    model.interleaved = interleaved;
    model.q_norm.resize(kDim);
    model.k_norm.resize(kDim);
    for (auto& v : model.q_norm) v = __float2half(rng.uni(-0.5f, 0.5f));
    for (auto& v : model.k_norm) v = __float2half(rng.uni(-0.5f, 0.5f));
    model.cos_sin.resize(kPositions * 64);
    for (int p = 0; p < kPositions; ++p)
      for (int i = 0; i < 32; ++i) {
        const double a = p / std::pow(10000.0, i / 32.0);
        model.cos_sin[p * 64 + i] = static_cast<float>(std::cos(a));
        model.cos_sin[p * 64 + 32 + i] = static_cast<float>(std::sin(a));
      }
    // Picture at the start; in the middle, a group starting before it; a group
    // starting inside it; two pictures; a prompt ending in a picture; text.
    requests = {
        make_request(rng, 150, 61, {{0, 3, 5}}),
        make_request(rng, 150, 70, {{10, 6, 4}}),
        make_request(rng, 150, 57, {{7, 2, 9}}),
        make_request(rng, 150, 101, {{5, 4, 4}, {25, 3, 7}}),
        make_request(rng, 150, 66, {{36, 5, 6}}),
        make_request(rng, 150, 63, {}),
    };
    return requests.size() <= kMaxRequests && ring.fill(0) && index.fill(0) &&
           qn.put(model.q_norm) &&
           kn.put(model.k_norm) && cos_sin.put(model.cos_sin);
  }
};

// One step: the tokens [from[r], from[r] + len[r]) of the requests in `who`.
struct Step {
  std::vector<int> who, from, len;
  bool decode = false;  // one rotary position per token instead of [T,H,W]
  Kernel kernel = Kernel::kPreIndex;
  std::vector<int32_t> slot, out_slot;  // out_slot: per token, or empty
  // false: no rotary positions at all (text).
  bool rotary = true;
  Rows rows = {};
  bool compute_q = true, write_ring = true;
  bool refused = false;  // the kernel call has to fail on the split
};

bool refused_split(OnecatStatus status) {
  CHECK_TRUE(status == ONECAT_ERR_INVALID_ARG &&
                 std::strstr(onecat_last_error(), "mrope_section") != nullptr,
             "split accepted -> %d", static_cast<int>(status));
  return true;
}

bool run_step(Harness& h, const Step& step, Tally& keys, Tally& queries) {
  std::vector<int32_t> pos, rope, mrope, qsl{0}, bt;
  std::vector<__half> qk;
  int n = 0;
  for (size_t s = 0; s < step.who.size(); ++s) {
    const Request& r = h.requests[step.who[s]];
    for (int t = step.from[s]; t < step.from[s] + step.len[s]; ++t, ++n) {
      pos.push_back(t);
      rope.push_back(r.rotary[t][0]);
      mrope.insert(mrope.end(), r.rotary[t].begin(), r.rotary[t].end());
      qk.insert(qk.end(), r.qk.begin() + t * kQkRow,
                r.qk.begin() + (t + 1) * kQkRow);
    }
    qsl.push_back(n);
    for (int p = 0; p < kMaxPages; ++p)
      bt.push_back(step.who[s] * kMaxPages + p);
  }
  const int seqs = static_cast<int>(step.who.size());
  Dev d_pos(n * 4), d_rope(n * 4), d_mrope(n * 12), d_qsl(qsl.size() * 4);
  Dev d_bt(bt.size() * 4), d_slot(seqs * 4), d_out(n * 4);
  Dev d_qk(qk.size() * 2), d_q(static_cast<size_t>(n) * kIdxHeads * kDim * 2);
  CHECK_TRUE(d_pos.put(pos) && d_rope.put(rope) && d_mrope.put(mrope) &&
                 d_qsl.put(qsl) && d_bt.put(bt) && d_slot.put(step.slot) &&
                 d_qk.put(qk) && d_q.fill(0) &&
                 (step.out_slot.empty() || d_out.put(step.out_slot)),
             "upload");
  auto ints = [](const Dev& d) { return static_cast<const int32_t*>(d.p); };
  const int32_t* out_slots = step.out_slot.empty() ? nullptr : ints(d_out);
  OnecatStatus status;
  if (step.kernel == Kernel::kFused) {
    const size_t t = static_cast<size_t>(n);
    Dev q(t * kQHeads * kHeadDim * 2), k(t * kKvHeads * kHeadDim * 2);
    Dev v(t * kKvHeads * kHeadDim * 2), smap(t * 4), kc(16), vc(16);
    CHECK_TRUE(q.fill(0) && k.fill(0) && v.fill(0) && smap.fill(0xFF), "alloc");
    OnecatQsaFusedPrepDesc d{};
    d.q = q.p;
    d.k = k.p;
    d.v = v.p;
    d.cos_sin_cache = h.cos_sin.p;
    d.positions = ints(d_pos);
    d.slot_mapping = ints(smap);
    d.k_cache = kc.p;
    d.v_cache = vc.p;
    d.qk_raw = d_qk.p;
    d.idx_q_norm_w = h.qn.p;
    d.idx_k_norm_w = h.kn.p;
    d.query_start_loc = ints(d_qsl);
    d.block_table = ints(d_bt);
    d.state_slots = ints(d_slot);
    d.out_state_slots = out_slots;
    d.raw_k_ring = h.ring.p;
    d.k_idx_cache = h.index.p;
    d.q_idx_out = d_q.p;
    d.num_seqs = seqs;
    d.num_tokens = n;
    d.num_q_heads = kQHeads;
    d.num_kv_heads = kKvHeads;
    d.idx_heads = kIdxHeads;
    d.page_size_idx = kGroups;
    d.max_pages = kMaxPages;
    d.rms_eps = kEps;
    d.gemma_norm = true;
    d.compute_q = true;
    d.idx_codec = step.rows.codec;
    d.idx_shard_rank = step.rows.rank;
    d.idx_shard_count = step.rows.count;
    d.rope_positions = step.rotary ? ints(d_rope) : nullptr;
    std::copy(h.model.section, h.model.section + 3, d.mrope_section);
    d.interleaved_mrope = h.model.interleaved;
    status = onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(&d, h.stream);
    if (step.refused) return refused_split(status);
    CHECK_TRUE(status == ONECAT_OK && onecat_stream_sync(h.stream) == ONECAT_OK,
               "fused prep -> %d", static_cast<int>(status));
  } else {
    OnecatQsaPreIndexDesc d{};
    d.qk_raw = d_qk.p;
    d.q_norm_w = h.qn.p;
    d.k_norm_w = h.kn.p;
    d.cos_sin_cache = h.cos_sin.p;
    d.positions = ints(d_pos);
    d.query_start_loc = ints(d_qsl);
    d.block_table = ints(d_bt);
    d.state_slots = ints(d_slot);
    d.out_state_slots = out_slots;
    d.raw_k_ring = h.ring.p;
    d.k_idx_cache = h.index.p;
    d.q_idx_out = d_q.p;
    d.num_seqs = seqs;
    d.num_tokens = n;
    d.idx_heads = kIdxHeads;
    d.idx_dim = kDim;
    d.rotary_dim = 64;
    d.page_size_idx = kGroups;
    d.max_pages = kMaxPages;
    d.rms_eps = kEps;
    d.compute_q = step.compute_q;
    d.write_ring = step.write_ring;
    d.idx_codec = step.rows.codec;
    d.idx_shard_rank = step.rows.rank;
    d.idx_shard_count = step.rows.count;
    if (step.rotary) {
      if (step.decode)
        d.rope_positions = ints(d_rope);
      else
        d.mrope_positions = ints(d_mrope);
    }
    std::copy(h.model.section, h.model.section + 3, d.mrope_section);
    d.interleaved_mrope = h.model.interleaved;
    status = onecat_attn_qsa_pre_index_fp16(&d, h.stream);
    if (step.refused) return refused_split(status);
    CHECK_TRUE(status == ONECAT_OK && onecat_stream_sync(h.stream) == ONECAT_OK,
               "pre_index -> %d", static_cast<int>(status));
  }

  const std::vector<__half> q = d_q.get<__half>();
  const std::vector<uint8_t> index = h.index.get<uint8_t>();
  CHECK_TRUE(!q.empty() && !index.empty(), "download");
  int tok = 0;
  for (size_t s = 0; s < step.who.size(); ++s) {
    const Request& r = h.requests[step.who[s]];
    for (int t = step.from[s]; t < step.from[s] + step.len[s]; ++t, ++tok) {
      for (int head = 0; step.compute_q && head < kIdxHeads; ++head) {
        std::array<float, kDim> x;
        for (int i = 0; i < kDim; ++i)
          x[i] = __half2float(r.qk[static_cast<size_t>(t) * kQkRow +
                                   head * kDim + i]);
        queries.add(q.data() + (static_cast<size_t>(tok) * kIdxHeads + head) *
                                   kDim,
                    norm_and_turn(h.model, x, h.model.q_norm, r.rotary[t]));
      }
      if ((t & 3) != 3) continue;
      std::array<float, kDim> mean{};
      for (int g = t - 3; g <= t; ++g)
        for (int i = 0; i < kDim; ++i)
          mean[i] += __half2float(r.qk[static_cast<size_t>(g) * kQkRow +
                                       kIdxHeads * kDim + i]);
      for (float& v : mean) v *= 0.25f;
      size_t row = 0;
      if (step.rows.find(step.who[s], t >> 2, row))
        step.rows.check(
            index, row,
            norm_and_turn(h.model, mean, h.model.k_norm, r.rotary[t - 3]),
            keys);
    }
  }
  CHECK_TRUE(step.compute_q || std::all_of(q.begin(), q.end(),
                                           [](__half v) {
                                             return __half2float(v) == 0.0f;
                                           }),
             "queries written without compute_q");
  return true;
}

// Runs all requests to their end by `plan`.
bool run_plan(OnecatStream stream, const Plan& plan, bool interleaved) {
  Harness h;
  h.stream = stream;
  CHECK_TRUE(h.init(0x7e57ab1eull, interleaved), "init");
  const int reqs = static_cast<int>(h.requests.size());
  std::vector<int> done(reqs, 0), slot(reqs);
  std::vector<int> free_slots;
  for (int s = kSlots - 1; s >= reqs; --s) free_slots.push_back(s);
  for (int r = 0; r < reqs; ++r) slot[r] = r;
  Tally keys, queries;
  Rng rng{0xacce9751ull};
  for (size_t iteration = 0;; ++iteration) {
    // Prompt tokens and generated ones never share a step.
    bool progressed = false;
    for (int decode = 0; decode < 2; ++decode) {
      Step step;
      step.decode = decode != 0;
      step.kernel = decode ? plan.decode : Kernel::kPreIndex;
      step.rows = plan.rows;
      step.compute_q = step.decode || !plan.draft;
      for (int r = 0; r < reqs; ++r) {
        const Request& q = h.requests[r];
        const int len = static_cast<int>(q.rotary.size());
        const bool generating = done[r] >= q.prompt_len;
        if (done[r] >= len || generating != step.decode) continue;
        const int limit = generating ? len : q.prompt_len;
        const int chunk =
            plan.chunks[(iteration + r) % plan.chunks.size()];
        step.who.push_back(r);
        step.from.push_back(done[r]);
        step.len.push_back(std::min(chunk, limit - done[r]));
        step.slot.push_back(slot[r]);
      }
      if (step.who.empty()) continue;
      progressed = true;
      // Speculative: a snapshot after every token, go on from an accepted one.
      std::vector<std::vector<int>> snapshots(step.who.size());
      if (plan.speculative) {
        for (size_t s = 0; s < step.who.size(); ++s)
          for (int t = 0; t < step.len[s]; ++t) {
            CHECK_TRUE(!free_slots.empty(), "out of ring slots");
            snapshots[s].push_back(free_slots.back());
            step.out_slot.push_back(free_slots.back());
            free_slots.pop_back();
          }
      }
      if (!run_step(h, step, keys, queries)) return false;
      for (size_t s = 0; s < step.who.size(); ++s) {
        const int r = step.who[s];
        int accepted = step.len[s];
        if (plan.speculative) {
          accepted = 1 + static_cast<int>(rng.uni(0.0f, 0.999f) * step.len[s]);
          free_slots.insert(free_slots.begin(), slot[r]);
          slot[r] = snapshots[s][accepted - 1];
          for (int t = 0; t < step.len[s]; ++t)
            if (t != accepted - 1)
              free_slots.insert(free_slots.begin(), snapshots[s][t]);
        }
        done[r] += accepted;
      }
      if (plan.copy_slot) {
        for (int r : step.who) {
          const int to = free_slots.back();
          free_slots.pop_back();
          auto* base = static_cast<uint8_t*>(h.ring.p);
          CHECK_TRUE(cudaMemcpy(base + to * kSlotBytes,
                                base + slot[r] * kSlotBytes, kSlotBytes,
                                cudaMemcpyDeviceToDevice) == cudaSuccess &&
                         cudaMemset(base + slot[r] * kSlotBytes, 0,
                                    kSlotBytes) == cudaSuccess &&
                         cudaDeviceSynchronize() == cudaSuccess,
                     "slot copy");
          free_slots.insert(free_slots.begin(), slot[r]);
          slot[r] = to;
        }
      }
    }
    if (!progressed) break;
  }
  std::printf("[%s] %s%s: keys %d/%d, queries %d/%d off, worst %.2g\n",
              keys.bad + queries.bad == 0 ? "PASS" : "FAIL", plan.name,
              interleaved ? "" : " (contiguous sections)", keys.bad, keys.rows,
              queries.bad, queries.rows,
              static_cast<double>(std::max(keys.worst, queries.worst)));
  CHECK_TRUE(keys.rows >= 6 * (37 / plan.rows.count) && keys.bad == 0 &&
                 queries.bad == 0,
             "%s: index differs from the reference", plan.name);
  return true;
}

// Text: rows written with equal rotary positions are the bytes written without.
bool test_text_bytes(OnecatStream stream, const Plan& plan) {
  std::vector<uint8_t> index[3], ring[3];
  for (int variant = 0; variant < 3; ++variant) {
    Harness h;
    h.stream = stream;
    CHECK_TRUE(h.init(0x7e57ab1eull, true), "init");
    const int text = static_cast<int>(h.requests.size()) - 1;
    Tally keys, queries;
    int done = 0;
    for (size_t i = 0; done < 150; ++i) {
      Step step;
      step.who = {text};
      step.from = {done};
      step.len = {std::min(plan.chunks[i % plan.chunks.size()], 150 - done)};
      step.decode = variant == 2;
      step.rotary = variant != 0;
      step.slot = {0};
      if (!run_step(h, step, keys, queries)) return false;
      done += step.len[0];
    }
    CHECK_TRUE(keys.bad == 0 && queries.bad == 0, "text differs: %s",
               plan.name);
    index[variant] = h.index.get<uint8_t>();
    ring[variant] = h.ring.get<uint8_t>();
    // Only rotary steps record the group's KV position; its offset stays zero.
    for (size_t slot = 0; slot < kSlots; ++slot)
      std::fill_n(ring[variant].begin() + slot * kSlotBytes + 4 * kDim * 2 +
                      3 * sizeof(int32_t),
                  sizeof(int32_t), 0);
  }
  CHECK_TRUE(index[1] == index[0] && index[2] == index[0] &&
                 ring[1] == ring[0] && ring[2] == ring[0],
             "equal rotary positions changed bytes: %s", plan.name);
  std::printf("[PASS] text bytes, %s\n", plan.name);
  return true;
}

// A one-row picture leaves no delta: the steps behind it are text ones and do
// not write the ring. A rotary step (a mixed batch, a verify round) that then
// completes a group started by such a step must not take the entry the prompt
// left in the slot.
bool test_delta_zero(OnecatStream stream, const char* name, Kernel kernel,
                     int tokens) {
  Harness h;
  h.stream = stream;
  CHECK_TRUE(h.init(0x7e57ab1eull, true), "init");
  Rng rng{0xde17a0ull};
  h.requests = {make_request(rng, 150, 16, {{5, 1, 9}})};
  CHECK_TRUE(h.requests[0].delta == 0, "picture left a delta");
  Tally keys, queries;
  const int from[3] = {0, 16, 18};
  const int len[3] = {16, 2, tokens};
  for (int i = 0; i < 3; ++i) {
    Step step;
    step.who = {0};
    step.from = {from[i]};
    step.len = {len[i]};
    step.decode = i != 0;
    step.rotary = i != 1;
    step.kernel = i == 2 ? kernel : Kernel::kPreIndex;
    step.slot = {0};
    if (!run_step(h, step, keys, queries)) return false;
  }
  CHECK_TRUE(keys.bad == 0 && queries.bad == 0,
             "%s: keys %d/%d, queries %d/%d off", name, keys.bad, keys.rows,
             queries.bad, queries.rows);
  std::printf("[PASS] no delta behind a picture, %s\n", name);
  return true;
}

// Steps above 64 tokens whose tokens all turn by their KV position, with a ring
// snapshot after every token. The entry a snapshot must hold is that of the
// group its token belongs to, whatever the slots held before.
bool test_text_step_slots(OnecatStream stream) {
  Harness h;
  h.stream = stream;
  CHECK_TRUE(h.init(0x7e57ab1eull, true), "init");
  Rng rng{0x510751ull};
  // Text; a picture that moves the positions behind it; one that does not, with
  // the group 12..15 starting in it.
  h.requests = {make_request(rng, 150, 16, {}),
                make_request(rng, 150, 70, {{10, 6, 4}}),
                make_request(rng, 150, 16, {{5, 1, 9}})};
  CHECK_TRUE(h.requests[1].delta != 0 && h.requests[2].delta == 0, "requests");
  Tally keys, queries;
  auto step = [&](int who, int from, int32_t slot, bool decode,
                  std::vector<int32_t> out) {
    Step s;
    s.who = {who};
    s.from = {from};
    s.len = {static_cast<int>(out.size())};
    s.decode = decode;
    s.slot = {slot};
    s.out_slot = std::move(out);
    return run_step(h, s, keys, queries);
  };
  constexpr int kFirst = 100;
  auto slots = [](int n) {
    std::vector<int32_t> out(n);
    for (int i = 0; i < n; ++i) out[i] = kFirst + i;
    return out;
  };
  // Slot kFirst + 68 keeps the offset of the picture request's group 68..71;
  // then the text request puts its own token 68 there and goes on from it.
  if (!step(1, 68, 1, true, {kFirst + 68})) return false;
  if (!step(0, 0, 0, true, slots(69))) return false;
  if (!step(0, 69, kFirst + 68, true, {10, 11, 12})) return false;
  CHECK_TRUE(keys.bad == 0 && queries.bad == 0,
             "an earlier user's entry outlived a text step: keys %d/%d",
             keys.bad, keys.rows);
  // The prompt ends its first step inside the group that starts in the picture;
  // the next step is all text and is accepted up to its first token only.
  if (!step(2, 0, 2, false, slots(14))) return false;
  if (!step(2, 14, kFirst + 13, true, slots(80))) return false;
  if (!step(2, 15, kFirst, true, {13, 14})) return false;
  CHECK_TRUE(keys.bad == 0 && queries.bad == 0,
             "a text step lost the entry of its first group: keys %d/%d",
             keys.bad, keys.rows);
  std::printf("[PASS] ring entries of text steps\n");
  return true;
}

// The draft's prompt pass: keys and ring of every chunk without queries, then
// the queries of each request's last prompt token in one call without a ring
// write, one token a request and no slot.
bool test_draft_output_tokens(OnecatStream stream, const char* name,
                              int chunk) {
  Harness h;
  h.stream = stream;
  CHECK_TRUE(h.init(0x7e57ab1eull, true), "init");
  const int reqs = static_cast<int>(h.requests.size());
  Tally keys, queries;
  std::vector<int> done(reqs, 0);
  for (;;) {
    Step step;
    step.compute_q = false;
    for (int r = 0; r < reqs; ++r) {
      const int n = std::min(chunk, h.requests[r].prompt_len - done[r]);
      if (n == 0) continue;
      step.who.push_back(r);
      step.from.push_back(done[r]);
      step.len.push_back(n);
      step.slot.push_back(r);
      done[r] += n;
    }
    if (step.who.empty()) break;
    if (!run_step(h, step, keys, queries)) return false;
  }
  const std::vector<uint8_t> index = h.index.get<uint8_t>();
  const std::vector<uint8_t> ring = h.ring.get<uint8_t>();
  Step last;
  last.write_ring = false;
  for (int r = 0; r < reqs; ++r) {
    last.who.push_back(r);
    last.from.push_back(h.requests[r].prompt_len - 1);
    last.len.push_back(1);
    last.slot.push_back(-1);
  }
  if (!run_step(h, last, keys, queries)) return false;
  CHECK_TRUE(keys.bad == 0 && queries.bad == 0 && queries.rows == reqs * 4,
             "%s: keys %d/%d, queries %d/%d off", name, keys.bad, keys.rows,
             queries.bad, queries.rows);
  CHECK_TRUE(h.index.get<uint8_t>() == index && h.ring.get<uint8_t>() == ring,
             "%s: the output tokens wrote the index", name);
  std::printf("[PASS] draft prompt pass and output tokens, %s\n", name);
  return true;
}

// Both entry points take rotary positions only with a split of the 32
// frequencies into three parts that are not negative.
bool test_bad_splits(OnecatStream stream) {
  for (const Kernel kernel : {Kernel::kPreIndex, Kernel::kFused}) {
    for (const std::array<int, 3> split : {std::array<int, 3>{-1, 22, 11},
                                           std::array<int, 3>{11, 11, 11}}) {
      Harness h;
      h.stream = stream;
      CHECK_TRUE(h.init(0x7e57ab1eull, true), "init");
      std::copy(split.begin(), split.end(), h.model.section);
      Step step;
      step.who = {0};
      step.from = {0};
      step.len = {4};
      step.decode = true;
      step.kernel = kernel;
      step.slot = {0};
      step.refused = true;
      Tally keys, queries;
      if (!run_step(h, step, keys, queries)) return false;
    }
  }
  std::printf("[PASS] bad splits refused by both entries\n");
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM QSA Index Rotary Position Suite ===\n");
  OnecatSession session{};
  if (onecat_session_create(0, &session) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] session: %s\n", onecat_last_error());
    return 1;
  }
  const OnecatStream stream = onecat_session_compute_stream(session);

  const std::vector<int> few = {5, 1, 1, 2, 7, 3, 8, 4, 6};  // <= 8 each
  const std::vector<int> mid = {9, 10, 9, 10};               // 9..10, <= 64
  const std::vector<int> many = {23, 17, 30, 19, 27};        // > 64 in total
  const Plan plans[] = {
      {"one launch, <= 8 per request", few},
      {"one launch, <= 8, speculative", few, Kernel::kPreIndex, true},
      {"one launch, <= 8, copied slots", few, Kernel::kPreIndex, false, true},
      {"one launch, > 8 per request", mid},
      {"one launch, > 8, speculative", mid, Kernel::kPreIndex, true},
      {"three kernels", many},
      {"three kernels, speculative", many, Kernel::kPreIndex, true},
      {"three kernels, copied slots", many, Kernel::kPreIndex, false, true},
      {"fused d256 decode", few, Kernel::kFused},
      {"fused d256 decode, speculative", few, Kernel::kFused, true},
  };
  for (const Plan& plan : plans) run_plan(stream, plan, true);
  run_plan(stream, plans[0], false);
  run_plan(stream, plans[5], false);
  test_text_bytes(stream, plans[0]);
  test_text_bytes(stream, plans[3]);
  test_delta_zero(stream, "one launch", Kernel::kPreIndex, 2);
  test_delta_zero(stream, "three kernels", Kernel::kPreIndex, 72);
  test_delta_zero(stream, "fused d256 decode", Kernel::kFused, 2);
  test_text_step_slots(stream);
  test_bad_splits(stream);
  test_draft_output_tokens(stream, "one launch", 9);
  test_draft_output_tokens(stream, "three kernels", 23);
  const Plan stored[] = {
      {"INT8 rows, one launch", few, Kernel::kPreIndex, false, false, {1}},
      {"INT8 rows, three kernels", many, Kernel::kPreIndex, false, false, {1}},
      {"INT8 rows, fused d256 decode", few, Kernel::kFused, false, false, {1}},
      {"FP16 shard 1 of 2", mid, Kernel::kPreIndex, false, false, {0, 1, 2}},
      {"INT8 shard 3 of 4", many, Kernel::kPreIndex, false, false, {1, 3, 4}},
      {"INT8 shard 0 of 2, fused", few, Kernel::kFused, false, false, {1, 0, 2}},
      {"draft, INT8 shard 1 of 2", mid, Kernel::kPreIndex, false, false,
       {1, 1, 2}, true},
  };
  for (const Plan& plan : stored) run_plan(stream, plan, true);

  onecat_session_destroy(session);
  std::printf("=== %s (%d failures) ===\n",
              g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
