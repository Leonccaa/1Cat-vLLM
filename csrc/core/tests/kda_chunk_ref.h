// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CPU FP64 model of the chunked WY form of KDA (chunk 64), written as plain loops. It is the reference of
// the GPU stages: the prep kernel is compared against chunk_terms(), the recurrence against chunk_apply().
//
// Conventions (the same as the recurrent kernel and the workspace of onecat_kda_chunk_prefill_forward):
//   g     chunk-local inclusive per-channel sum of the gates, in log2 units: G_i[c]
//   q     L2-normalised and multiplied by the query scale; k L2-normalised
//   state S[v][c] (V rows, K columns), decays along c
// Per chunk of `len` <= 64 tokens (tokens past `len` do not exist; the matrices are len x len):
//   A_ij    = beta_i * sum_c k_i[c] k_j[c] 2^(G_i[c]-G_j[c])     i > j, else 0
//   Aqk_ij  =          sum_c q_i[c] k_j[c] 2^(G_i[c]-G_j[c])     i >= j, else 0
//   M       = (I + A)^-1,   A_bar = M diag(beta)
//   K~ = k 2^G,  Q~ = q 2^G,  Kg = k 2^(G_last - G)
//   u = A_bar v,  w = A_bar K~ (so w = M (beta k 2^G), u = M (beta v))
//   v_new = u - w S^T;   o = Q~ S^T + Aqk v_new;   S <- diag(2^G_last) S + Kg^T v_new  (S^T on the V axis)
// FP64 holds 2^G and 2^-G of the whole range of G (>= -462 for a gate floor of -5), so the decay of a pair
// is the product of two exponentials; no masking before the exponent is needed here.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace kda_ref {

constexpr int kChunk = 64;
constexpr int kDim = 128;

struct ChunkOperands {
  int len = 0;
  std::vector<double> q, k, g;  // [len][kDim]
  std::vector<double> beta;     // [len]
};

struct ChunkTerms {
  int len = 0;
  std::vector<double> a, a_abs, aqk, aqk_abs;  // [len][len]; *_abs = sum of |terms| of every dot product
  std::vector<double> m, a_bar;                // [len][len]
  std::vector<double> k_tilde, q_tilde, k_gate;  // [len][kDim]
  std::vector<double> g_last;                    // [kDim]
};

inline ChunkTerms chunk_terms(const ChunkOperands& op) {
  const int n = op.len;
  ChunkTerms t;
  t.len = n;
  t.a.assign(static_cast<size_t>(n) * n, 0.0);
  t.a_abs = t.aqk = t.aqk_abs = t.m = t.a_bar = t.a;
  t.k_tilde.resize(static_cast<size_t>(n) * kDim);
  t.q_tilde = t.k_gate = t.k_tilde;
  t.g_last.assign(op.g.begin() + static_cast<size_t>(n - 1) * kDim, op.g.begin() + static_cast<size_t>(n) * kDim);

  std::vector<double> up(op.g.size()), down(op.g.size());  // 2^G and 2^-G
  for (size_t i = 0; i < op.g.size(); ++i) {
    up[i] = std::exp2(op.g[i]);
    down[i] = std::exp2(-op.g[i]);
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double dot_a = 0, dot_q = 0, abs_a = 0, abs_q = 0;
      for (int c = 0; c < kDim; ++c) {
        const size_t ic = static_cast<size_t>(i) * kDim + c, jc = static_cast<size_t>(j) * kDim + c;
        const double kj_decayed = op.k[jc] * down[jc];
        const double term_a = op.k[ic] * up[ic] * kj_decayed;
        const double term_q = op.q[ic] * up[ic] * kj_decayed;
        dot_a += term_a;
        dot_q += term_q;
        abs_a += std::fabs(term_a);
        abs_q += std::fabs(term_q);
      }
      const size_t at = static_cast<size_t>(i) * n + j;
      if (j < i) {
        t.a[at] = op.beta[i] * dot_a;
        t.a_abs[at] = op.beta[i] * abs_a;
      }
      t.aqk[at] = dot_q;
      t.aqk_abs[at] = abs_q;
    }
  }
  // M = (I + A)^-1 by forward substitution: M[i][c] = delta_ic - sum_{c <= m < i} A[i][m] M[m][c].
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c <= i; ++c) {
      double sum = (i == c) ? 1.0 : 0.0;
      for (int m = c; m < i; ++m) sum -= t.a[static_cast<size_t>(i) * n + m] * t.m[static_cast<size_t>(m) * n + c];
      t.m[static_cast<size_t>(i) * n + c] = sum;
      t.a_bar[static_cast<size_t>(i) * n + c] = sum * op.beta[c];
    }
  }
  const double* last = op.g.data() + static_cast<size_t>(n - 1) * kDim;
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < kDim; ++c) {
      const size_t ic = static_cast<size_t>(i) * kDim + c;
      t.k_tilde[ic] = op.k[ic] * up[ic];
      t.q_tilde[ic] = op.q[ic] * up[ic];
      t.k_gate[ic] = op.k[ic] * std::exp2(last[c] - op.g[ic]);
    }
  }
  return t;
}

// One chunk of one head: `v` is [len][kDim], `state` (kDim (V) x kDim (K), row-major) is updated in place, `out` is
// [len][kDim] (row stride `out_stride`).
inline void chunk_apply(const ChunkTerms& t, const double* v, double* state, double* out,
                        size_t out_stride) {
  const int n = t.len;
  std::vector<double> u(static_cast<size_t>(n) * kDim, 0.0), w(u), v_new(u);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      const double ab = t.a_bar[static_cast<size_t>(i) * n + j];
      for (int c = 0; c < kDim; ++c) {
        u[static_cast<size_t>(i) * kDim + c] += ab * v[static_cast<size_t>(j) * kDim + c];
        w[static_cast<size_t>(i) * kDim + c] += ab * t.k_tilde[static_cast<size_t>(j) * kDim + c];
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < kDim; ++r) {
      double ws = 0;
      for (int c = 0; c < kDim; ++c) ws += w[static_cast<size_t>(i) * kDim + c] * state[static_cast<size_t>(r) * kDim + c];
      v_new[static_cast<size_t>(i) * kDim + r] = u[static_cast<size_t>(i) * kDim + r] - ws;
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < kDim; ++r) {
      double o = 0;
      for (int c = 0; c < kDim; ++c) o += t.q_tilde[static_cast<size_t>(i) * kDim + c] * state[static_cast<size_t>(r) * kDim + c];
      for (int j = 0; j <= i; ++j) o += t.aqk[static_cast<size_t>(i) * n + j] * v_new[static_cast<size_t>(j) * kDim + r];
      out[static_cast<size_t>(i) * out_stride + r] = o;
    }
  }
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      double acc = 0;
      for (int j = 0; j < n; ++j) acc += t.k_gate[static_cast<size_t>(j) * kDim + c] * v_new[static_cast<size_t>(j) * kDim + r];
      double& s = state[static_cast<size_t>(r) * kDim + c];
      s = std::exp2(t.g_last[c]) * s + acc;
    }
  }
}

}  // namespace kda_ref
