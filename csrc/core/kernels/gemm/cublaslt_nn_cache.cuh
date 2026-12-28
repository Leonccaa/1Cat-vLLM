// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Shared Per-Device Cached cuBLASLt(OP_N, OP_N, FP32-accum)
// Prefill GEMM Engine (shared by NVFP4 QPN2 & FP8 QPN8 prefill on SM70/SM86+).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "kernels/common/core_common.cuh"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace onecat::sm70::gemm_detail {

struct LtNnKey {
  int32_t m_lt;
  int32_t n_lt;
  int32_t k_lt;
  int32_t lda;
  int32_t ldb;
  int32_t ldc;
  bool operator==(const LtNnKey& o) const {
    return m_lt == o.m_lt && n_lt == o.n_lt && k_lt == o.k_lt &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }
};

struct LtNnKeyHash {
  size_t operator()(const LtNnKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.m_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.n_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.k_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.lda);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.ldb);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.ldc);
    return h;
  }
};

struct LtNnPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr;
  cublasLtMatrixLayout_t lay_b = nullptr;
  cublasLtMatrixLayout_t lay_c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t req_ws = 0;
  bool has_algo = false;
};

struct LtNnDevState {
  std::mutex mu;
  int cc_version = 0;  // major * 10 + minor (e.g. 70=Volta, 75=Turing, 86=Ampere)
  int sm_count = 0;
  std::unordered_map<LtNnKey, LtNnPlan, LtNnKeyHash> plans;
};

inline LtNnDevState g_lt_nn_devs[16];

// Zero-overhead deterministic SM70 (Volta) s884gemm (algo_id=21/3) wave-time
// tile selector. Never performs runtime cudaEventSynchronize micro-timing
// (zero cold spikes, CUDA Graph capture safe), strictly enforces exact FP32
// reduction (NONE or COMPUTE_TYPE; never INPLACE on FP16 output), and preserves
// split_k == 1 (req_ws == 0) whenever ctas_64x64 >= sm_count for concurrent
// shared_stream safety.
inline void select_sm70_lt_nn_algo(cublasLtHandle_t lt, void* ws,
                                   size_t ws_bytes, int sm_count, int32_t m_lt,
                                   int32_t n_lt, int32_t k_lt, LtNnPlan& plan) {
  const int64_t sms = (sm_count > 0) ? sm_count : 80;

  auto try_check_tile = [&](int algo_id, uint32_t tile_id, int32_t sk,
                            cublasLtMatmulAlgo_t& out_algo,
                            size_t& out_ws) -> bool {
    cublasLtMatmulAlgo_t cand{};
    if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                               CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, algo_id,
                               &cand) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    const uint32_t red_scheme = (sk > 1)
                                    ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                    : CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
            sizeof(red_scheme)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoCheck(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                plan.lay_c, plan.lay_c, &cand, &chk) !=
            CUBLAS_STATUS_SUCCESS ||
        chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_bytes ||
        (chk.workspaceSize > 0 && ws == nullptr)) {
      return false;
    }
    out_algo = cand;
    out_ws = chk.workspaceSize;
    return true;
  };

  // Fast path: whenever 256x128 (tile_id=24) fills >= 1 wave on SM70 with
  // wave_eff >= 0.75 (e.g. all M=4096 DeepSeek-V4.1 projections), pick
  // CUTLASS 256x128 split_k=1 (~90-108 TFLOP/s, req_ws == 0).
  const int64_t ctas_256x128 =
      ((static_cast<int64_t>(m_lt) + 255) / 256) *
      ((static_cast<int64_t>(n_lt) + 127) / 128);
  const int64_t waves_256x128 = (ctas_256x128 + sms - 1) / sms;
  if (m_lt >= 256 && n_lt >= 256 && ctas_256x128 >= sms &&
      static_cast<float>(ctas_256x128) >=
          0.75f * static_cast<float>(waves_256x128 * sms)) {
    cublasLtMatmulAlgo_t fast_algo{};
    size_t fast_ws = 0;
    if (try_check_tile(21, 24u, 1, fast_algo, fast_ws)) {
      plan.algo = fast_algo;
      plan.req_ws = fast_ws;
      plan.has_algo = true;
      return;
    }
  }

  // Tail chunks & partial-wave grids: calibrated Volta occupancy wave-time
  // model (lower is better). Split-K is ONLY enabled when even 64x64
  // under-populates the SMs (preserving req_ws == 0 for shared_stream overlap).
  const int64_t ctas_64x64 =
      ((static_cast<int64_t>(m_lt) + 63) / 64) *
      ((static_cast<int64_t>(n_lt) + 63) / 64);
  const bool allow_splitk =
      (ctas_64x64 < sms) && (k_lt >= 2048) && (ws != nullptr) && (ws_bytes > 0);

  // Short grids: eight parts of K on 64x64 tiles, beyond the two to four parts
  // the model below weighs. They pay where the parts leave SMs idle at one CTA
  // each, and up to two full waves (two CTAs per SM) once a part is long enough
  // (K >= 5120) to outweigh the shared SM and the sum of the parts; a weight of
  // a single tile column (m_lt <= 64) was slower there in some shapes. At most
  // half an SM count of tiles splits here, which keeps the promise above.
  constexpr int32_t kShortGridParts = 8;
  const int64_t split_ctas = ctas_64x64 * kShortGridParts;
  if (k_lt >= 1024 && ws != nullptr &&
      (split_ctas < sms ||
       (split_ctas <= 4 * sms && k_lt >= 5120 && m_lt > 64)) &&
      try_check_tile(21, 15u, kShortGridParts, plan.algo, plan.req_ws)) {
    plan.has_algo = true;
    return;
  }

  struct NnSpec {
    int algo_id;
    uint32_t tile_id;
    int32_t tm;
    int32_t tn;
    int32_t occ;
    float wave_k;
  };
  static constexpr NnSpec kSm70Specs[] = {
      {21, 24u, 256, 128, 1, 2.00f},
      {21, 23u, 128, 256, 1, 2.15f},
      {3,  20u, 128, 128, 1, 1.15f},
      {21, 20u, 128, 128, 1, 1.17f},
      {3,  18u, 128,  64, 2, 1.24f},
      {21, 17u,  64, 128, 2, 1.32f},
      {21, 15u,  64,  64, 2, 0.88f},
  };

  auto est_cost = [&](const NnSpec& sp, int32_t sk) -> float {
    const int64_t gm = (static_cast<int64_t>(m_lt) + sp.tm - 1) / sp.tm;
    const int64_t gn = (static_cast<int64_t>(n_lt) + sp.tn - 1) / sp.tn;
    const int64_t ctas = gm * gn * sk;
    const int64_t per_wave = sms * sp.occ;
    const int64_t waves = (ctas + per_wave - 1) / per_wave;
    const float last_frac =
        static_cast<float>(ctas - (waves - 1) * per_wave) /
        static_cast<float>(per_wave);
    const float eff_waves =
        static_cast<float>(waves - 1) + (0.72f + 0.28f * last_frac);
    const float k_part = static_cast<float>(k_lt) / static_cast<float>(sk);
    // Single-wave 128x128 (1 CTA/SM) at long K >= 4096 stalls vs 2-CTA/SM 128x64.
    const float stall =
        (sp.tile_id == 20u && waves == 1 && k_part >= 4096.0f &&
         ctas >= (sms * 3) / 4)
            ? 1.45f
            : 1.0f;
    const float sk_mul =
        (sk <= 1) ? 1.0f : (1.14f + 0.04f * static_cast<float>(sk - 2));
    return eff_waves * sp.wave_k * k_part * stall * sk_mul;
  };

  cublasLtMatmulAlgo_t best_algo{};
  size_t best_ws = 0;
  float best_cost = 1e30f;
  bool found = false;

  for (const NnSpec& sp : kSm70Specs) {
    const int64_t ctas_sk1 =
        ((static_cast<int64_t>(m_lt) + sp.tm - 1) / sp.tm) *
        ((static_cast<int64_t>(n_lt) + sp.tn - 1) / sp.tn);
    const float c1 = est_cost(sp, 1);
    if (c1 < best_cost) {
      cublasLtMatmulAlgo_t cand{};
      size_t cand_ws = 0;
      if (try_check_tile(sp.algo_id, sp.tile_id, 1, cand, cand_ws)) {
        best_algo = cand;
        best_ws = cand_ws;
        best_cost = c1;
        found = true;
      }
    }
    if (allow_splitk && sp.algo_id == 21 && ctas_sk1 < sms) {
      for (int32_t try_sk : {2, 3, 4}) {
        if ((k_lt / try_sk) < 256) continue;
        const float ck = est_cost(sp, try_sk);
        if (ck >= best_cost) continue;
        cublasLtMatmulAlgo_t cand{};
        size_t cand_ws = 0;
        if (try_check_tile(21, sp.tile_id, try_sk, cand, cand_ws)) {
          best_algo = cand;
          best_ws = cand_ws;
          best_cost = ck;
          found = true;
        }
      }
    }
  }
  if (found) {
    plan.algo = best_algo;
    plan.req_ws = best_ws;
    plan.has_algo = true;
  }
}

inline LtNnPlan build_lt_nn_plan(cublasLtHandle_t lt, void* ws, size_t ws_bytes,
                                 int cc_version, int sm_count, int32_t m_lt,
                                 int32_t n_lt, int32_t k_lt, int32_t lda,
                                 int32_t ldb, int32_t ldc) {
  LtNnPlan plan{};
  cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t op_n = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                 &op_n, sizeof(op_n));
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                 &op_n, sizeof(op_n));
  cublasLtMatrixLayoutCreate(&plan.lay_a, CUDA_R_16F,
                             static_cast<uint64_t>(m_lt),
                             static_cast<uint64_t>(k_lt), lda);
  cublasLtMatrixLayoutCreate(&plan.lay_b, CUDA_R_16F,
                             static_cast<uint64_t>(k_lt),
                             static_cast<uint64_t>(n_lt), ldb);
  cublasLtMatrixLayoutCreate(&plan.lay_c, CUDA_R_16F,
                             static_cast<uint64_t>(m_lt),
                             static_cast<uint64_t>(n_lt), ldc);

  // On Volta SM70 (cc_version == 70), use deterministic wave-aware CUTLASS
  // s884gemm tile selection (exact FP32 reduction only, zero runtime timing).
  // On Turing SM75 (s1688) and Ampere+ (s16816), keep native heuristic path.
  if (cc_version == 70) {
    select_sm70_lt_nn_algo(lt, ws, ws_bytes, sm_count, m_lt, n_lt, k_lt, plan);
  }
  if (!plan.has_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
        sizeof(ws_bytes));
    const uint32_t red_mask =
        CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
        sizeof(red_mask));
    constexpr int kMaxHeur = 64;
    cublasLtMatmulHeuristicResult_t heur[kMaxHeur];
    int n_found = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                       plan.lay_c, plan.lay_c, pref, kMaxHeur,
                                       heur, &n_found) != CUBLAS_STATUS_SUCCESS ||
        n_found <= 0) {
      const uint32_t all_red = CUBLASLT_REDUCTION_SCHEME_MASK;
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &all_red,
          sizeof(all_red));
      n_found = 0;
      cublasLtMatmulAlgoGetHeuristic(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                     plan.lay_c, plan.lay_c, pref, kMaxHeur,
                                     heur, &n_found);
    }
    if (n_found > 0) {
      int best_idx = -1;
      int best_splitk = 1 << 30;
      int alt_idx = -1;
      int alt_splitk = 1 << 30;
      for (int i = 0; i < n_found; ++i) {
        if (heur[i].state != CUBLAS_STATUS_SUCCESS ||
            heur[i].workspaceSize > ws_bytes) {
          continue;
        }
        int algo_id = 0, tile_id = 0, split_k = 1;
        size_t sz = 0;
        cublasLtMatmulAlgoConfigGetAttribute(
            &heur[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
            &sz);
        cublasLtMatmulAlgoConfigGetAttribute(
            &heur[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id,
            sizeof(tile_id), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(
            &heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
            sizeof(split_k), &sz);
        if (cc_version == 70) {
          if (algo_id == 21 && tile_id == 24 && split_k < best_splitk) {
            best_idx = i;
            best_splitk = split_k;
          } else if (algo_id == 21 && tile_id == 20 && split_k < alt_splitk) {
            alt_idx = i;
            alt_splitk = split_k;
          }
        } else {
          // Turing SM75 & Ampere+: prefer top-ranked heuristic with split_k == 1
          // (exact FP32 accumulation, native s1688/s16816 pipeline).
          if (split_k == 1) {
            best_idx = i;
            break;
          }
          if (alt_idx < 0) alt_idx = i;
        }
      }
      if (best_idx < 0) best_idx = alt_idx;
      if (best_idx < 0) {
        for (int i = 0; i < n_found; ++i) {
          if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
              heur[i].workspaceSize <= ws_bytes) {
            best_idx = i;
            break;
          }
        }
      }
      if (best_idx >= 0) {
        plan.algo = heur[best_idx].algo;
        plan.req_ws = heur[best_idx].workspaceSize;
        plan.has_algo = true;
      }
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  return plan;
}

inline void destroy_lt_nn_plan(const LtNnPlan& plan) {
  if (plan.lay_c) cublasLtMatrixLayoutDestroy(plan.lay_c);
  if (plan.lay_b) cublasLtMatrixLayoutDestroy(plan.lay_b);
  if (plan.lay_a) cublasLtMatrixLayoutDestroy(plan.lay_a);
  if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
}

inline OnecatStatus cublaslt_nn_f16_f32acc(
    OnecatSession sess, int dev, int32_t m_lt, int32_t n_lt, int32_t k_lt,
    float alpha, const half* a_ptr, int32_t lda, const half* b_ptr, int32_t ldb,
    half* c_ptr, int32_t ldc, cudaStream_t cu_stream) {
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t raw_ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &raw_ws_bytes);
  if (lt == nullptr) {
    onecat::detail::set_last_error(
        "cublaslt_nn_f16_f32acc: null session cublasLt handle");
    return ONECAT_ERR_CUDA;
  }
  const size_t ws_bytes =
      (ws != nullptr)
          ? std::min<size_t>(raw_ws_bytes, 32ULL * 1024ULL * 1024ULL)
          : 0u;

  auto& st = g_lt_nn_devs[dev & 15];
  LtNnPlan plan{};
  bool cached = false;
  bool transient = false;
  int cc_version = 0;
  int sm_count = 80;
  const LtNnKey key{m_lt, n_lt, k_lt, lda, ldb, ldc};
  {
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.cc_version == 0) {
      int maj = 7, min = 0;
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor,
                                 dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor,
                                 dev) == cudaSuccess) {
        st.cc_version = maj * 10 + min;
      } else {
        st.cc_version = 70;
      }
      int sms = 80;
      if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) ==
              cudaSuccess &&
          sms > 0) {
        st.sm_count = sms;
      } else {
        st.sm_count = 80;
      }
    }
    cc_version = st.cc_version;
    sm_count = st.sm_count;
    auto it = st.plans.find(key);
    if (it != st.plans.end()) {
      plan = it->second;
      cached = true;
    }
  }
  if (!cached) {
    // Build deterministically outside st.mu (zero GPU sync, zero timing).
    LtNnPlan built = build_lt_nn_plan(lt, ws, ws_bytes, cc_version, sm_count,
                                      m_lt, n_lt, k_lt, lda, ldb, ldc);
    LtNnPlan dup{};
    {
      std::lock_guard<std::mutex> lk(st.mu);
      auto it = st.plans.find(key);
      if (it != st.plans.end()) {
        dup = built;
        plan = it->second;
      } else if (st.plans.size() < 512u) {
        st.plans.emplace(key, built);
        plan = built;
      } else {
        plan = built;
        transient = true;
      }
    }
    if (dup.op_desc != nullptr) {
      destroy_lt_nn_plan(dup);
    }
  }

  const bool use_algo =
      plan.has_algo &&
      (plan.req_ws == 0 || (ws != nullptr && plan.req_ws <= ws_bytes));
  const float beta = 0.0f;
  cublasStatus_t status = cublasLtMatmul(
      lt, plan.op_desc, &alpha, a_ptr, plan.lay_a, b_ptr, plan.lay_b, &beta,
      c_ptr, plan.lay_c, c_ptr, plan.lay_c,
      use_algo ? &plan.algo : nullptr, ws, ws_bytes, cu_stream);
  if (status != CUBLAS_STATUS_SUCCESS && use_algo) {
    status = cublasLtMatmul(lt, plan.op_desc, &alpha, a_ptr, plan.lay_a, b_ptr,
                            plan.lay_b, &beta, c_ptr, plan.lay_c, c_ptr,
                            plan.lay_c, nullptr, ws, ws_bytes, cu_stream);
  }
  if (transient) {
    destroy_lt_nn_plan(plan);
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    onecat::detail::set_last_error(
        "cublaslt_nn_f16_f32acc: cublasLtMatmul(NN) failed");
    return ONECAT_ERR_CUDA;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::gemm_detail
