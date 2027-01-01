// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing grouped-GQA decode/verify (gqa_grouped_d256_sm75.cu): the shapes it
// serves, every output row against an FP64 host reference, every row of a
// verify step against its own decode step, bit for bit, with lengths on both
// sides of the change of the row block, and replays of a captured call and
// calls on two streams against the direct call.

#include "kernels/attention/gqa_grouped_sm75.h"

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (last_error='%s')\n", __FILE__, \
                   __LINE__, (msg), onecat_last_error());                    \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: %s returned %d (last_error='%s')\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),           \
                   onecat_last_error());                                       \
      ++g_failures;                                                            \
      return false;                                                            \
    }                                                                          \
  } while (0)

template <typename T>
struct DevBuf {
  OnecatSession sess = nullptr;
  T* ptr = nullptr;
  size_t count = 0;

  DevBuf(OnecatSession s, size_t n) : sess(s), count(n) {
    if (n > 0) {
      void* raw = nullptr;
      if (onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK) {
        ptr = static_cast<T*>(raw);
      }
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) {
      onecat_vram_free(sess, ptr);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  bool upload(const std::vector<T>& host, OnecatStream st) {
    if (host.empty()) return true;
    return ptr != nullptr &&
           onecat_memcpy_h2d_async(ptr, host.data(), host.size() * sizeof(T),
                                   st) == ONECAT_OK;
  }

  bool download(std::vector<T>& host, OnecatStream st) const {
    if (count == 0) return true;
    host.resize(count);
    if (onecat_memcpy_d2h_async(host.data(), ptr, count * sizeof(T), st) !=
        ONECAT_OK) {
      return false;
    }
    return onecat_stream_sync(st) == ONECAT_OK;
  }
};

float host_fp8_e4m3fn_to_f32(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  if (e == 15u && m == 7u) return 0.0f;
  double val = 0.0;
  if (e == 0u) {
    val = static_cast<double>(m) * std::ldexp(1.0, -9);
  } else {
    val = (1.0 + static_cast<double>(m) / 8.0) *
          std::ldexp(1.0, static_cast<int>(e) - 7);
  }
  return static_cast<float>(s ? -val : val);
}

struct Shape {
  int32_t q_heads, kv_heads, head_dim;
  std::vector<int32_t> q_lens, kv_lens;
  int32_t window = 0;
  int32_t block_size = 16;
};

struct Run {
  OnecatKvCodec codec = ONECAT_KV_FP16;
  bool gate = false;
  bool causal = true;
  // max_kv_len: the longest sequence of the call, as an eager step passes it,
  // or the capacity of a captured graph.
  bool capacity = false;
  // INT8 / FP8 KV without scale arrays: the scales are 1.
  bool no_scales = false;
  size_t ws_bytes = 256u << 20;
  // One half past an allocation: a 2-byte aligned pointer.
  size_t out_off = 0;
  size_t gate_off = 0;
};

constexpr int32_t kCapacity = 262144;

// Host data and device buffers of one call.
struct Call {
  const Shape& s;
  const Run& r;
  int32_t num_seqs, num_tokens = 0, max_q_len = 0, max_kv_len = 0;
  int32_t max_blocks, total_blocks;
  size_t row;  // elements of one output row of all query heads
  std::vector<int32_t> q_start, table, one_lens, one_start{0, 1};
  std::vector<__half> q, gate;
  std::vector<uint8_t> k_bytes, v_bytes;
  std::vector<float> k_scales, v_scales;
  std::vector<double> k_deq, v_deq;

  Call(const Shape& shape, const Run& run)
      : s(shape),
        r(run),
        num_seqs(static_cast<int32_t>(shape.q_lens.size())),
        row(static_cast<size_t>(shape.q_heads) * shape.head_dim) {
    q_start.assign(num_seqs + 1, 0);
    for (int32_t i = 0; i < num_seqs; ++i) {
      q_start[i + 1] = q_start[i] + s.q_lens[i];
      max_q_len = std::max(max_q_len, s.q_lens[i]);
      max_kv_len = std::max(max_kv_len, s.kv_lens[i]);
    }
    num_tokens = q_start[num_seqs];
    max_blocks = (max_kv_len + s.block_size - 1) / s.block_size;
    total_blocks = num_seqs * max_blocks + 3;

    std::mt19937 rng(4242 + max_q_len * 37 + max_kv_len + s.head_dim * 3 +
                     static_cast<int>(r.codec) * 97);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    std::vector<int32_t> perm(total_blocks);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    table.assign(static_cast<size_t>(num_seqs) * max_blocks, -1);
    int32_t next = 0;
    for (int32_t i = 0; i < num_seqs; ++i) {
      const int32_t blocks = (s.kv_lens[i] + s.block_size - 1) / s.block_size;
      for (int32_t b = 0; b < blocks; ++b) {
        table[static_cast<size_t>(i) * max_blocks + b] = perm[next++];
      }
      // Length of the decode step of each token of this sequence.
      for (int32_t t = 0; t < s.q_lens[i]; ++t) {
        one_lens.push_back(s.kv_lens[i] - s.q_lens[i] + t + 1);
      }
    }

    q.resize(static_cast<size_t>(num_tokens) * row);
    for (auto& x : q) x = __float2half(dist(rng));
    if (r.gate) {
      gate.resize(q.size());
      for (auto& x : gate) x = __float2half(dist(rng) * 2.0f);
    }

    const size_t slots =
        static_cast<size_t>(total_blocks) * s.block_size * s.kv_heads;
    const size_t elems = slots * s.head_dim;
    const size_t width = r.codec == ONECAT_KV_FP16 ? 2u : 1u;
    k_bytes.resize(elems * width);
    v_bytes.resize(elems * width);
    k_deq.resize(elems);
    v_deq.resize(elems);
    if (r.codec == ONECAT_KV_FP16) {
      for (size_t i = 0; i < elems; ++i) {
        const __half k = __float2half(dist(rng));
        const __half v = __float2half(dist(rng));
        std::memcpy(&k_bytes[i * 2], &k, 2);
        std::memcpy(&v_bytes[i * 2], &v, 2);
        k_deq[i] = __half2float(k);
        v_deq[i] = __half2float(v);
      }
      return;
    }
    const bool int8 = r.codec == ONECAT_KV_INT8_PER_TOKEN_HEAD;
    std::uniform_real_distribution<float> sdist(int8 ? 0.004f : 0.002f,
                                                int8 ? 0.016f : 0.01f);
    // Without scale arrays the values must stay small enough for a finite
    // softmax: INT8 -8..8, FP8 up to magnitude 3.5. With them FP8 has the NaN
    // bytes too, which read as zero.
    std::uniform_int_distribution<int> idist(r.no_scales ? -8 : -128,
                                             r.no_scales ? 8 : 127);
    std::uniform_int_distribution<int> bdist(0, r.no_scales ? 70 : 127);
    k_scales.assign(slots, 1.0f);
    v_scales.assign(slots, 1.0f);
    for (size_t slot = 0; slot < slots; ++slot) {
      if (!r.no_scales) {
        k_scales[slot] = sdist(rng);
        v_scales[slot] = sdist(rng);
      }
      for (int32_t d = 0; d < s.head_dim; ++d) {
        const size_t i = slot * s.head_dim + d;
        if (int8) {
          const int8_t k = static_cast<int8_t>(idist(rng));
          const int8_t v = static_cast<int8_t>(idist(rng));
          k_bytes[i] = static_cast<uint8_t>(k);
          v_bytes[i] = static_cast<uint8_t>(v);
          k_deq[i] = static_cast<double>(k) * k_scales[slot];
          v_deq[i] = static_cast<double>(v) * v_scales[slot];
        } else {
          k_bytes[i] = static_cast<uint8_t>(bdist(rng) | ((rng() & 1u) << 7));
          v_bytes[i] = static_cast<uint8_t>(bdist(rng) | ((rng() & 1u) << 7));
          k_deq[i] = static_cast<double>(host_fp8_e4m3fn_to_f32(k_bytes[i])) *
                     k_scales[slot];
          v_deq[i] = static_cast<double>(host_fp8_e4m3fn_to_f32(v_bytes[i])) *
                     v_scales[slot];
        }
      }
    }
  }

  float softmax_scale() const {
    return 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  }

  // The FP64 reference. A query reads the keys up to its own position (all keys
  // of its sequence when not causal), the last `window` of them with a sliding
  // window.
  std::vector<double> reference() const {
    const int32_t group = s.q_heads / s.kv_heads;
    const int32_t dim = s.head_dim;
    std::vector<double> out(static_cast<size_t>(num_tokens) * row, 0.0);
    for (int32_t seq = 0; seq < num_seqs; ++seq) {
      const int32_t q_len = s.q_lens[seq];
      const int32_t kv_len = s.kv_lens[seq];
      for (int32_t qi = 0; qi < q_len; ++qi) {
        const int32_t tok = q_start[seq] + qi;
        const int32_t hi = r.causal ? kv_len - q_len + qi + 1 : kv_len;
        const int32_t lo = (s.window > 0 && hi > s.window) ? hi - s.window : 0;
        for (int32_t qh = 0; qh < s.q_heads; ++qh) {
          const size_t at =
              static_cast<size_t>(tok) * row + static_cast<size_t>(qh) * dim;
          std::vector<double> scores;
          std::vector<size_t> offs;
          double m = -std::numeric_limits<double>::infinity();
          for (int32_t t = lo; t < hi; ++t) {
            const int32_t block =
                table[static_cast<size_t>(seq) * max_blocks + t / s.block_size];
            const size_t off = ((static_cast<size_t>(block) * s.block_size +
                                 t % s.block_size) *
                                    s.kv_heads +
                                qh / group) *
                               dim;
            double dot = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
              dot +=
                  static_cast<double>(__half2float(q[at + d])) * k_deq[off + d];
            }
            const double score = dot * static_cast<double>(softmax_scale());
            m = std::max(m, score);
            scores.push_back(score);
            offs.push_back(off);
          }
          double denom = 0.0;
          for (double& score : scores) {
            score = std::exp(score - m);
            denom += score;
          }
          for (size_t i = 0; i < scores.size(); ++i) {
            const double w = scores[i] / denom;
            for (int32_t d = 0; d < dim; ++d) {
              out[at + d] += w * v_deq[offs[i] + d];
            }
          }
          if (r.gate) {
            for (int32_t d = 0; d < dim; ++d) {
              const double g = static_cast<double>(__half2float(gate[at + d]));
              out[at + d] *= 1.0 / (1.0 + std::exp(-g));
            }
          }
        }
      }
    }
    return out;
  }
};

// The call on the card: the verify step, and the decode step of every token.
struct Device {
  Call& c;
  OnecatSession sess;
  OnecatStream st;
  DevBuf<__half> q, gate, out, one;
  DevBuf<uint8_t> k, v, ws;
  DevBuf<float> ks, vs;
  DevBuf<int32_t> table, lens, start, one_lens, one_start;

  Device(Call& call, OnecatSession session, OnecatStream stream)
      : c(call),
        sess(session),
        st(stream),
        q(session, call.q.size()),
        gate(session,
             call.gate.empty() ? 0 : call.gate.size() + call.r.gate_off),
        out(session, call.q.size() + call.r.out_off),
        one(session, call.row + call.r.out_off),
        k(session, call.k_bytes.size()),
        v(session, call.v_bytes.size()),
        ws(session, call.r.ws_bytes),
        ks(session, call.r.no_scales ? 0 : call.k_scales.size()),
        vs(session, call.r.no_scales ? 0 : call.v_scales.size()),
        table(session, call.table.size()),
        lens(session, call.s.kv_lens.size()),
        start(session, call.q_start.size()),
        one_lens(session, call.one_lens.size()),
        one_start(session, call.one_start.size()) {}

  bool upload() {
    std::vector<__half> shifted(c.r.gate_off, __float2half(0.0f));
    shifted.insert(shifted.end(), c.gate.begin(), c.gate.end());
    bool ok = q.upload(c.q, st) && k.upload(c.k_bytes, st) &&
              v.upload(c.v_bytes, st) && table.upload(c.table, st) &&
              lens.upload(c.s.kv_lens, st) && start.upload(c.q_start, st) &&
              one_lens.upload(c.one_lens, st) &&
              one_start.upload(c.one_start, st);
    if (ok && !c.gate.empty()) ok = gate.upload(shifted, st);
    if (ok && !c.r.no_scales && !c.k_scales.empty()) {
      ok = ks.upload(c.k_scales, st) && vs.upload(c.v_scales, st);
    }
    return ok && onecat_stream_sync(st) == ONECAT_OK;
  }

  OnecatPagedAttnDesc desc() const {
    OnecatPagedAttnDesc d{};
    d.q = q.ptr;
    d.k_cache = k.ptr;
    d.v_cache = v.ptr;
    d.k_scales = ks.ptr;
    d.v_scales = vs.ptr;
    d.block_table = table.ptr;
    d.seq_lens = lens.ptr;
    d.query_start_loc = start.ptr;
    d.output = out.ptr + c.r.out_off;
    d.workspace = ws.ptr;
    d.workspace_bytes = c.r.ws_bytes;
    d.num_seqs = c.num_seqs;
    d.num_tokens = c.num_tokens;
    d.max_q_len = c.max_q_len;
    d.max_kv_len = c.r.capacity ? kCapacity : c.max_kv_len;
    d.max_blocks_per_seq = c.max_blocks;
    d.num_q_heads = c.s.q_heads;
    d.num_kv_heads = c.s.kv_heads;
    d.head_dim = c.s.head_dim;
    d.block_size = c.s.block_size;
    d.sliding_window = c.s.window;
    d.softmax_scale = c.softmax_scale();
    d.kv_codec = c.r.codec;
    d.is_causal = c.r.causal;
    return d;
  }

  bool call(const OnecatPagedAttnDesc& d, int32_t tok) const {
    const size_t bytes = static_cast<size_t>(d.num_tokens) * c.row * 2;
    CHECK_OK(onecat_memset_async(d.output, 0xFF, bytes, st));
    if (c.r.gate) {
      CHECK_OK(onecat_paged_attention_gated_fp16(
          sess, &d, gate.ptr + c.r.gate_off + static_cast<size_t>(tok) * c.row,
          st));
    } else {
      CHECK_OK(onecat_paged_attention(sess, &d, st));
    }
    return true;
  }

  bool verify(std::vector<__half>& host) const {
    if (!call(desc(), 0)) return false;
    CHECK_TRUE(out.download(host, st), "download");
    host.erase(host.begin(), host.begin() + static_cast<long>(c.r.out_off));
    return true;
  }

  // The decode step of token `tok` of sequence `seq`, with max_kv_len as the
  // capacity of a captured graph or as the length of the sequence.
  bool decode(int32_t seq, int32_t tok, bool capacity,
              std::vector<__half>& host) const {
    OnecatPagedAttnDesc d = desc();
    d.q = q.ptr + static_cast<size_t>(tok) * c.row;
    d.output = one.ptr + c.r.out_off;
    d.block_table = table.ptr + static_cast<size_t>(seq) * c.max_blocks;
    d.seq_lens = one_lens.ptr + tok;
    d.query_start_loc = one_start.ptr;
    d.num_seqs = 1;
    d.num_tokens = 1;
    d.max_q_len = 1;
    d.max_kv_len = capacity ? kCapacity : c.one_lens[tok];
    if (!call(d, tok)) return false;
    CHECK_TRUE(one.download(host, st), "download");
    host.erase(host.begin(), host.begin() + static_cast<long>(c.r.out_off));
    return true;
  }
};

// Bound of |output - reference| per element: an absolute part plus the rounding
// of the FP16 partial and output rows, relative to the value. The softmax of a
// few dozen keys is less smooth, which raises the absolute part.
constexpr double kMaxErr = 1.5e-4;
constexpr double kShortKvMaxErr = 3e-4;
constexpr double kRelErr = 1.0 / 1024.0;
// Bound of the RMS error of a call of the grouped kernels relative to the RMS
// of its reference: that of one FP16 rounding of the output (two with a gate),
// which the softmax weights and the split-K partials must not add to.
constexpr double kRmsErr = 2.4e-4;
constexpr double kGateRmsErr = 3.25e-4;

bool run_reference_case(OnecatSession sess, OnecatStream st,
                        const std::string& label, const Shape& shape,
                        const Run& run, double max_err) {
  Call c(shape, run);
  Device dev(c, sess, st);
  CHECK_TRUE(dev.upload(), "upload");
  std::vector<__half> h_out;
  if (!dev.verify(h_out)) return false;
  const std::vector<double> ref = c.reference();
  double dot = 0.0, na = 0.0, nb = 0.0, mad = 0.0, excess = 0.0, sq = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double got = __half2float(h_out[i]);
    dot += got * ref[i];
    na += got * got;
    nb += ref[i] * ref[i];
    const double diff = std::isnan(got) ? 1e30 : std::abs(got - ref[i]);
    mad = std::max(mad, diff);
    sq += diff * diff;
    excess = std::max(excess, diff - kRelErr * std::abs(ref[i]));
  }
  const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
  const double rms_err = std::sqrt(sq / nb);
  std::printf("       %-52s cos=%.6f max_err=%.3e excess=%.3e rms=%.3e\n",
              label.c_str(), cos_sim, mad, excess, rms_err);
  CHECK_TRUE(cos_sim >= 0.9999, "cosine >= 0.9999");
  CHECK_TRUE(excess < max_err, "error within bound");
  const bool grouped = onecat::sm75::attn_detail::gqa_grouped_serves(
      c.num_seqs, shape.head_dim, shape.q_heads / shape.kv_heads, run.codec,
      !run.no_scales, run.causal, shape.window);
  if (grouped) {
    CHECK_TRUE(rms_err < (run.gate ? kGateRmsErr : kRmsErr), "RMS error");
  }
  return true;
}

bool is_zero_row(const __half* row, size_t n) {
  return std::all_of(row, row + n,
                     [](__half x) { return __half2float(x) == 0.0f; });
}

// The rows of a sequence without keys are zero. A comparison of two calls does
// not show that a row was written at all, so the rows of the verify step and of
// the decode steps are compared against 0, each with both kinds of max_kv_len.
// `first` and `second` are the outputs of the two verify calls.
bool empty_rows_zero(const Device& dev, const Call& c, const __half* first,
                     const __half* second, const std::string& label) {
  int bad_rows = 0;
  std::vector<__half> one;
  for (int32_t seq = 0; seq < c.num_seqs; ++seq) {
    if (c.s.kv_lens[seq] != 0) continue;
    for (int32_t tok = c.q_start[seq]; tok < c.q_start[seq + 1]; ++tok) {
      const size_t at = static_cast<size_t>(tok) * c.row;
      bad_rows += !is_zero_row(first + at, c.row);
      bad_rows += !is_zero_row(second + at, c.row);
      for (const bool capacity : {false, true}) {
        if (!dev.decode(seq, tok, capacity, one)) return false;
        bad_rows += !is_zero_row(one.data(), c.row);
      }
    }
  }
  if (bad_rows != 0) {
    std::fprintf(stderr, "[FAIL] bits %s: %d rows without keys not zero\n",
                 label.c_str(), bad_rows);
    ++g_failures;
    return false;
  }
  return true;
}

// Every token of a verify step gets the bits of its own decode step, which runs
// its sequence alone, and the bits of the same verify step with the other
// max_kv_len: a captured graph gives those of an eager step.
bool run_bit_case(OnecatSession sess, OnecatStream st, const std::string& label,
                  const Shape& shape, const Run& run) {
  Call c(shape, run);
  Device dev(c, sess, st);
  CHECK_TRUE(dev.upload(), "upload");
  std::vector<__half> all, one;
  if (!dev.verify(all)) return false;
  OnecatPagedAttnDesc other = dev.desc();
  other.max_kv_len = run.capacity ? c.max_kv_len : kCapacity;
  if (!dev.call(other, 0)) return false;
  CHECK_TRUE(dev.out.download(one, st), "download");
  if (!empty_rows_zero(dev, c, all.data(), one.data() + run.out_off, label)) {
    return false;
  }
  if (std::memcmp(all.data(), one.data() + run.out_off,
                  all.size() * sizeof(__half)) != 0) {
    std::fprintf(stderr, "[FAIL] bits %s: max_kv_len changes them\n",
                 label.c_str());
    ++g_failures;
    return false;
  }
  int bad_rows = 0;
  for (int32_t seq = 0; seq < c.num_seqs; ++seq) {
    for (int32_t tok = c.q_start[seq]; tok < c.q_start[seq + 1]; ++tok) {
      if (!dev.decode(seq, tok, run.capacity, one)) return false;
      if (std::memcmp(all.data() + static_cast<size_t>(tok) * c.row, one.data(),
                      c.row * sizeof(__half)) != 0) {
        ++bad_rows;
      }
    }
  }
  if (bad_rows != 0) {
    std::fprintf(stderr, "[FAIL] bits %s: %d of %d rows differ\n",
                 label.c_str(), bad_rows, c.num_tokens);
    ++g_failures;
    return false;
  }
  return true;
}

// The edges of gqa_grouped_serves().
void check_route() {
  const struct {
    int32_t num_seqs, head_dim, group;
    OnecatKvCodec codec;
    bool has_scales, served;
    bool causal = true;
    int32_t window = 0;
  } edges[] = {
      {1, 64, 4, ONECAT_KV_FP16, false, false},
      {1, 128, 4, ONECAT_KV_FP16, false, false},
      {1, 512, 4, ONECAT_KV_FP16, false, false},
      {1, 256, 5, ONECAT_KV_FP16, false, false},
      {1, 256, 6, ONECAT_KV_FP16, false, true},
      {1, 256, 8, ONECAT_KV_FP16, false, true},
      {1, 256, 9, ONECAT_KV_FP16, false, false},
      {1, 256, 6, ONECAT_KV_INT8_PER_TOKEN_HEAD, true, true},
      {1, 256, 6, ONECAT_KV_INT8_PER_TOKEN_HEAD, false, false},
      {1, 256, 6, ONECAT_KV_FP8_E4M3, true, true},
      {1, 256, 6, ONECAT_KV_FP8_E4M3, false, false},
      {1, 256, 6, ONECAT_KV_TQ4_NC, true, false},
      {8, 256, 6, ONECAT_KV_FP16, false, true},
      {9, 256, 6, ONECAT_KV_FP16, false, false},
      {1, 256, 6, ONECAT_KV_FP16, false, true, false, 0},
      {1, 256, 6, ONECAT_KV_FP16, false, false, true, 1023},
      {1, 256, 6, ONECAT_KV_FP16, false, true, true, 1024},
      {1, 256, 6, ONECAT_KV_FP16, false, false, false, 1024},
  };
  for (const auto& e : edges) {
    const bool served = onecat::sm75::attn_detail::gqa_grouped_serves(
        e.num_seqs, e.head_dim, e.group, e.codec, e.has_scales, e.causal,
        e.window);
    if (served != e.served) {
      std::fprintf(stderr,
                   "[FAIL] route S=%d D=%d G=%d codec=%d scales=%d causal=%d "
                   "window=%d: %d\n",
                   e.num_seqs, e.head_dim, e.group, static_cast<int>(e.codec),
                   e.has_scales ? 1 : 0, e.causal ? 1 : 0, e.window,
                   served ? 1 : 0);
      ++g_failures;
    }
  }
}

const struct {
  OnecatKvCodec codec;
  const char* name;
} kCodecs[] = {{ONECAT_KV_FP16, "FP16"},
               {ONECAT_KV_INT8_PER_TOKEN_HEAD, "INT8"},
               {ONECAT_KV_FP8_E4M3, "FP8"}};

struct Named {
  const char* label;
  Shape shape;
  double max_err = kMaxErr;
};

// Query heads 6 to 8 per KV head on head_dim 256 (one, two, four and six row
// tiles of eight rows), short and long sequences, and neighbours of the route,
// which keep their kernel.
const Named kShapes[] = {
    {"G=6 q=1 (8 rows) kv=4096", {12, 2, 256, {1}, {4096}}},
    {"G=8 q=2 (16 rows) kv=3000", {16, 2, 256, {2}, {3000}}},
    {"G=6 q=5 (32 rows) kv=3000", {24, 4, 256, {5}, {3000}}},
    {"G=6 q=8 (48 rows) kv=3000", {12, 2, 256, {8}, {3000}}},
    {"G=8 q=8 (two 32-row blocks) kv=5000", {16, 2, 256, {8}, {5000}}},
    {"G=6 q=16 (three blocks) kv=1000", {12, 2, 256, {16}, {1000}}},
    {"G=6 q=8 (short) kv=300", {12, 2, 256, {8}, {300}}, kShortKvMaxErr},
    {"G=6 q=8 (short, 4 KV heads) kv=40",
     {24, 4, 256, {8}, {40}},
     kShortKvMaxErr},
    {"G=6 q=8 one KV head kv=2000", {6, 1, 256, {8}, {2000}}},
    {"G=8 q=8 one KV head kv=2000", {8, 1, 256, {8}, {2000}}},
    {"G=6 q=1 window 1100 kv=5000", {12, 2, 256, {1}, {5000}, 1100}},
    {"G=8 q=4 window 1024 kv=1500", {16, 2, 256, {4}, {1500}, 1024}},
    {"G=8 q=4 block 64 window 1100", {16, 2, 256, {4}, {3000}, 1100, 64}},
    {"G=8 q=4 block 48 window 1100", {16, 2, 256, {4}, {3000}, 1100, 48}},
    {"G=8 q=8 four sequences",
     {16, 2, 256, {8, 1, 5, 2}, {100, 4000, 700, 33}},
     kShortKvMaxErr},
    {"G=6 q=8 eight sequences, short and long",
     {12,
      2,
      256,
      {8, 8, 8, 8, 8, 8, 8, 8},
      {64, 4096, 200, 513, 512, 3000, 33, 900}},
     kShortKvMaxErr},
    {"G=6 q=2 kv=40", {12, 2, 256, {2}, {40}}, kShortKvMaxErr},
    {"G=6 q=16 whole prompt (other kernel) kv=16",
     {12, 2, 256, {16}, {16}},
     kShortKvMaxErr},
    {"G=10 q=1 (other kernel) kv=1000", {20, 2, 256, {1}, {1000}}},
    {"G=5 q=1 (other kernel) kv=1000", {10, 2, 256, {1}, {1000}}},
    {"G=7 q=4 (32 rows) kv=2000", {14, 2, 256, {4}, {2000}}},
    {"G=6 q=2 nine sequences (other kernel)",
     {12,
      2,
      256,
      std::vector<int32_t>(9, 2),
      {100, 2000, 700, 49, 1500, 2053, 96, 512, 300}},
     kShortKvMaxErr},
};

// A captured call, replayed, and two calls side by side on two streams give the
// bytes of the direct call, whatever the workspace holds beforehand.
bool run_replay_case(OnecatSession sess, OnecatStream st, OnecatStream st2,
                     const std::string& label, const Shape& first,
                     const Shape& second, OnecatKvCodec codec) {
  Run run;
  run.codec = codec;
  Call ca(first, run), cb(second, run);
  Device a(ca, sess, st), b(cb, sess, st2);
  CHECK_TRUE(a.upload() && b.upload(), "upload");
  std::vector<__half> ref_a, ref_b, got_a, got_b;
  if (!a.verify(ref_a) || !b.verify(ref_b)) return false;
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, st));
  const OnecatPagedAttnDesc da = a.desc(), db = b.desc();
  CHECK_OK(onecat_paged_attention(sess, &da, st));
  CHECK_OK(onecat_graph_end_capture(cache, 1, st));
  int bad = 0;
  for (const int fill : {0x00, 0xFF, 0xA5}) {
    for (int rep = 0; rep < 4; ++rep) {
      if (rep == 0) {
        CHECK_OK(onecat_memset_async(a.ws.ptr, fill, run.ws_bytes, st));
        CHECK_OK(onecat_memset_async(b.ws.ptr, fill, run.ws_bytes, st2));
      }
      CHECK_OK(onecat_memset_async(a.out.ptr, 0xFF, a.out.count * 2, st));
      CHECK_OK(onecat_memset_async(b.out.ptr, 0xFF, b.out.count * 2, st2));
      CHECK_OK(onecat_graph_launch(cache, 1, st));
      CHECK_OK(onecat_paged_attention(sess, &db, st2));
      CHECK_TRUE(a.out.download(got_a, st) && b.out.download(got_b, st2),
                 "download");
      bad += std::memcmp(got_a.data(), ref_a.data(), ref_a.size() * 2) != 0;
      bad += std::memcmp(got_b.data(), ref_b.data(), ref_b.size() * 2) != 0;
    }
  }
  onecat_graph_cache_destroy(cache);
  if (bad != 0) {
    std::fprintf(stderr, "[FAIL] replay %s: %d of 24 outputs differ\n",
                 label.c_str(), bad);
    ++g_failures;
    return false;
  }
  return true;
}

void run_replay_cases(OnecatSession sess, OnecatStream st, int& cases) {
  OnecatStream st2 = nullptr;
  if (onecat_stream_create(sess, 0, &st2) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] second stream\n");
    ++g_failures;
    return;
  }
  const Shape longs{12, 2, 256, {8, 8}, {3000, 2500}};
  const Shape shorts{12, 2, 256, {1, 1, 1, 1}, {64, 500, 200, 33}};
  const Shape mixed{24, 4, 256, {4, 8, 1}, {4096, 100, 600}};
  for (const auto& c : kCodecs) {
    const std::string name(c.name);
    run_replay_case(sess, st, st2, name + " long/short", longs, shorts,
                    c.codec);
    run_replay_case(sess, st, st2, name + " mixed/long", mixed, longs, c.codec);
    cases += 2;
  }
  onecat_stream_destroy(st2);
}

// Every token of a verify step gets the bits of the decode step of the same
// sequences. All sequences have the same number of query tokens.
bool run_step_case(OnecatSession sess, OnecatStream st,
                   const std::string& label, const Shape& shape,
                   const Run& run) {
  Call c(shape, run);
  Device dev(c, sess, st);
  CHECK_TRUE(dev.upload(), "upload");
  std::vector<__half> all, step;
  if (!dev.verify(all)) return false;
  const int32_t q_len = c.max_q_len;
  DevBuf<__half> q_step(sess, static_cast<size_t>(c.num_seqs) * c.row);
  DevBuf<int32_t> lens_step(sess, static_cast<size_t>(c.num_seqs));
  DevBuf<int32_t> start_step(sess, static_cast<size_t>(c.num_seqs) + 1);
  std::vector<int32_t> starts(static_cast<size_t>(c.num_seqs) + 1);
  std::iota(starts.begin(), starts.end(), 0);
  CHECK_TRUE(start_step.upload(starts, st), "upload");
  int bad_rows = 0;
  for (int32_t t = 0; t < q_len; ++t) {
    std::vector<__half> q_host;
    std::vector<int32_t> lens_host;
    for (int32_t seq = 0; seq < c.num_seqs; ++seq) {
      const auto first =
          c.q.begin() + static_cast<long>((c.q_start[seq] + t) * c.row);
      q_host.insert(q_host.end(), first, first + static_cast<long>(c.row));
      lens_host.push_back(c.s.kv_lens[seq] - q_len + t + 1);
    }
    CHECK_TRUE(q_step.upload(q_host, st) && lens_step.upload(lens_host, st),
               "upload");
    OnecatPagedAttnDesc d = dev.desc();
    d.q = q_step.ptr;
    d.seq_lens = lens_step.ptr;
    d.query_start_loc = start_step.ptr;
    d.num_tokens = c.num_seqs;
    d.max_q_len = 1;
    d.max_kv_len = c.max_kv_len - q_len + t + 1;
    if (!dev.call(d, 0)) return false;
    CHECK_TRUE(dev.out.download(step, st), "download");
    for (int32_t seq = 0; seq < c.num_seqs; ++seq) {
      if (std::memcmp(
              all.data() + static_cast<size_t>(c.q_start[seq] + t) * c.row,
              step.data() + c.r.out_off + static_cast<size_t>(seq) * c.row,
              c.row * sizeof(__half)) != 0) {
        ++bad_rows;
      }
    }
  }
  if (bad_rows != 0) {
    std::fprintf(stderr, "[FAIL] step bits %s: %d of %d rows differ\n",
                 label.c_str(), bad_rows, c.num_tokens);
    ++g_failures;
    return false;
  }
  return true;
}

// Both sides of the sequence bound of the grouped kernels.
void run_step_cases(OnecatSession sess, OnecatStream st, int& cases) {
  const struct {
    int32_t q_heads, kv_heads, head_dim;
  } heads[] = {{12, 2, 256}, {24, 4, 256}, {16, 2, 256}};
  for (const auto& h : heads) {
    for (const int32_t seqs : {8, 9}) {
      for (const int32_t q_len : {2, 8}) {
        for (const auto& c : kCodecs) {
          std::vector<int32_t> kv_lens = {100, 2053, 700,  49, 1500,
                                          517, 96,   4097, 300};
          kv_lens.resize(static_cast<size_t>(seqs));
          const Shape shape{h.q_heads, h.kv_heads, h.head_dim,
                            std::vector<int32_t>(seqs, q_len), kv_lens};
          Run run;
          run.codec = c.codec;
          run_step_case(
              sess, st,
              std::string(c.name) + " D=" + std::to_string(h.head_dim) +
                  " S=" + std::to_string(seqs) + " q=" + std::to_string(q_len),
              shape, run);
          ++cases;
        }
      }
    }
  }
}

void run_reference_cases(OnecatSession sess, OnecatStream st, int& cases) {
  for (const auto& c : kCodecs) {
    for (const Named& n : kShapes) {
      for (const bool gate : {false, true}) {
        Run run;
        run.codec = c.codec;
        run.gate = gate;
        const std::string label = std::string(c.name) + " " + n.label +
                                  " D=" + std::to_string(n.shape.head_dim) +
                                  (gate ? " gate" : "");
        run_reference_case(sess, st, label, n.shape, run, n.max_err);
        ++cases;
      }
    }
  }
  {
    const int32_t d = 256;
    const std::string dim = " D=" + std::to_string(d);
    const Shape shape{24, 4, d, {2}, {1500}};
    // Non-causal calls: every row reads the whole sequence.
    for (const auto& c : kCodecs) {
      Run run;
      run.codec = c.codec;
      run.causal = false;
      const Shape all_keys{16, 2, d, {4}, {900}};
      run_reference_case(sess, st, std::string(c.name) + " non-causal" + dim,
                         all_keys, run, kMaxErr);
      ++cases;
    }
    // INT8 / FP8 KV without scales keeps the kernel that reads them as 1.
    for (const auto& c : kCodecs) {
      if (c.codec == ONECAT_KV_FP16) continue;
      Run run;
      run.codec = c.codec;
      run.no_scales = true;
      run_reference_case(sess, st, std::string(c.name) + " no scales" + dim,
                         shape, run, kShortKvMaxErr);
      ++cases;
    }
    // No workspace (one split), a workspace for a few splits only, and output
    // and gate that are only 2-byte aligned.
    for (const size_t ws : {size_t{0}, size_t{1} << 20, size_t{256} << 20}) {
      for (const bool gate : {false, true}) {
        Run run;
        run.gate = gate;
        run.ws_bytes = ws;
        run.out_off = 1;
        run.gate_off = 1;
        run_reference_case(sess, st,
                           "FP16 workspace " + std::to_string(ws >> 20) +
                               " MiB, +2 B" + (gate ? " gate" : "") + dim,
                           shape, run, kMaxErr);
        ++cases;
      }
    }
  }
}

void run_bit_cases(OnecatSession sess, OnecatStream st, int& cases) {
  const struct {
    int32_t q_heads, kv_heads, head_dim;
  } heads[] = {{6, 1, 256},  {8, 1, 256},  {14, 2, 256}, {12, 2, 256},
               {16, 2, 256}, {24, 4, 256}, {32, 4, 256}};
  // KV lengths within a tile, around a tile boundary (32, 64), around the 64th
  // and 80th tile (2048, 2560), and sliding windows that cut the KV.
  const struct {
    std::vector<int32_t> q_lens, kv_lens;
    int32_t window;
  } lengths[] = {
      {{1}, {2}, 0},
      {{7}, {8}, 0},
      {{8}, {32}, 0},
      {{8}, {36}, 0},
      {{8, 3}, {20, 31}, 0},
      {{15}, {16}, 0},
      // An empty sequence: its rows are zero.
      {{1, 1}, {0, 40}, 0},
      {{5}, {33}, 0},
      {{8}, {65}, 0},
      {{8}, {68}, 0},
      {{16}, {100}, 0},
      // Windows that just cut the KV.
      {{8}, {1030}, 1024},
      {{8}, {4096}, 1025},
      {{8}, {517}, 0},
      {{8}, {2049}, 0},
      // Around the change of the row block on a card with 72 SMs (one
      // sequence, 2 KV heads, 48 grouped rows: 12 key tiles): the decode steps
      // of the first call lie on both sides of it, its verify step above.
      {{8}, {388}, 0},
      {{8}, {384}, 0},
      {{8}, {385}, 0},
      {{8, 8, 8, 8}, {100, 384, 385, 4097}, 0},
      {{3, 8, 1, 8}, {100, 5000, 40, 387}, 0},
      // More units than the card has places.
      {std::vector<int32_t>(8, 8), {64, 100, 200, 300, 400, 500, 384, 33}, 0},
      {{5}, {2049}, 0},
      {{8}, {2560}, 0},
      {{8}, {2561}, 0},
      {{2}, {4096}, 2048},
      {{8}, {4096}, 2048},
      {{2}, {4096}, 1024},
      {{8}, {4096}, 1024},
      {{12}, {900}, 0},
      {{16}, {3000}, 0},
      {{1, 8, 5, 3}, {100, 2049, 700, 33}, 0},
      {{8, 8, 8, 8}, {2053, 517, 4097, 65}, 1024},
      // kGqaGroupedMaxSeqs sequences: fewer CTAs than splits, so a CTA
      // computes several of them, also over several tiles each.
      {std::vector<int32_t>(8, 1), {257, 33, 512, 100, 2049, 65, 300, 4097}, 0},
      {std::vector<int32_t>(8, 1), std::vector<int32_t>(8, 2561), 0},
      {std::vector<int32_t>(8, 2),
       {4096, 700, 4096, 33, 1500, 2053, 96, 4096},
       1024},
  };
  int i = 0;
  for (const auto& h : heads) {
    for (const auto& l : lengths) {
      for (const auto& c : kCodecs) {
        const Shape shape{h.q_heads, h.kv_heads, h.head_dim,
                          l.q_lens,  l.kv_lens,  l.window};
        Run run;
        run.codec = c.codec;
        run.capacity = (i & 1) != 0;
        run.gate = (i & 2) != 0;
        ++i;
        const std::string label =
            std::string(c.name) + " D=" + std::to_string(h.head_dim) +
            " H=" + std::to_string(h.q_heads) + "/" +
            std::to_string(h.kv_heads) + " q=" + std::to_string(l.q_lens[0]) +
            " kv=" + std::to_string(l.kv_lens[0]) +
            " window=" + std::to_string(l.window) +
            (run.capacity ? " capacity" : "") + (run.gate ? " gate" : "");
        run_bit_case(sess, st, label, shape, run);
        ++cases;
      }
    }
  }
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream st = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK ||
      onecat_stream_create(sess, 0, &st) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] session: %s\n", onecat_last_error());
    return 1;
  }
  int cases = 0;
  check_route();
  run_bit_cases(sess, st, cases);
  run_step_cases(sess, st, cases);
  run_reference_cases(sess, st, cases);
  run_replay_cases(sess, st, cases);
  onecat_stream_destroy(st);
  onecat_session_destroy(sess);
  std::printf("%s gqa_grouped_sm75: %d cases, %d failed\n",
              g_failures == 0 ? "[PASS]" : "[FAIL]", cases, g_failures);
  return g_failures == 0 ? 0 : 1;
}
