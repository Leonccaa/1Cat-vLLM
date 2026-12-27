// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 FP16 cuBLASLt GEMM with FP32 accumulation (SM70), the prefill and
// large-N engine behind onecat_gemm_fp16 (moved out of fp16_cublas.cu).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "kernels/gemm/fp16_gemm_core.cuh"

#include <cublasLt.h>

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace {

using onecat::sm70::check_cublas;

// The error text names the entry point the call came from (`caller`).
OnecatStatus check_fp16_gemm(cublasStatus_t status, const char* caller,
                             const char* call) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return ONECAT_OK;
  }
  char what[96];
  std::snprintf(what, sizeof(what), "%s %s", caller, call);
  return check_cublas(status, what);
}

// ============================================================================
// Autotuned cuBLASLt FP32-Accumulation GEMM for Large-N FP16 (lm_head M>16 &
// Prefill). Zero Torch, zero getenv, graph-capture safe: autotunes during eager
// warmup before CUDA Graph capture and caches optimal algo by (dev, m_bucket,
// k, n).
// ============================================================================

// Rows up to which a call is a decode / verify step: no row invariance against the prefill
// chunks is promised, so the heuristic's fastest algo within the FP32-partial reduction schemes
// is used (see the cache key and `use_lt` below).
constexpr int kFp16LtDecodeMaxRows = 8;
// Workspace the row-invariant algorithms are picked for.
constexpr size_t kFp16LtInvariantWorkspace = 16ULL * 1024ULL * 1024ULL;

struct Fp16LtAlgoKey {
  int dev;
  int m_bucket;
  int k;
  int n;
  int has_beta;
  int row_invariant;
  int ldc_aligned8;
  bool operator==(const Fp16LtAlgoKey& o) const {
    return dev == o.dev && m_bucket == o.m_bucket && k == o.k && n == o.n &&
           has_beta == o.has_beta && row_invariant == o.row_invariant &&
           ldc_aligned8 == o.ldc_aligned8;
  }
};
struct Fp16LtAlgoKeyHash {
  size_t operator()(const Fp16LtAlgoKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.m_bucket);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.k);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.n);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.has_beta);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.row_invariant);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.ldc_aligned8);
    return h;
  }
};

struct Fp16LtDescKey {
  int dev;
  int m;
  int k;
  int n;
  int ldc;
  bool operator==(const Fp16LtDescKey& o) const {
    return dev == o.dev && m == o.m && k == o.k && n == o.n && ldc == o.ldc;
  }
};
struct Fp16LtDescKeyHash {
  size_t operator()(const Fp16LtDescKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.m);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.k);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.n);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.ldc);
    return h;
  }
};

struct Fp16LtCachedAlgo {
  cublasLtMatmulAlgo_t algo;
  bool valid = false;
};

struct Fp16LtCachedDescs {
  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr;
  cublasLtMatrixLayout_t layB = nullptr;
  cublasLtMatrixLayout_t layC = nullptr;
};

static std::mutex g_fp16_lt_mu;
static std::unordered_map<Fp16LtAlgoKey, Fp16LtCachedAlgo, Fp16LtAlgoKeyHash>
    g_fp16_lt_algo_cache;
static std::unordered_map<Fp16LtDescKey, Fp16LtCachedDescs, Fp16LtDescKeyHash>
    g_fp16_lt_desc_cache;

static void destroy_fp16_lt_descs(Fp16LtCachedDescs& d) {
  if (d.layA) cublasLtMatrixLayoutDestroy(d.layA);
  if (d.layB) cublasLtMatrixLayoutDestroy(d.layB);
  if (d.layC) cublasLtMatrixLayoutDestroy(d.layC);
  if (d.opDesc) cublasLtMatmulDescDestroy(d.opDesc);
  d = Fp16LtCachedDescs{};
}

// `ldc` is the row stride of the row-major output: N for a whole output, the full width when
// the call writes N columns of a wider one.
static bool create_fp16_lt_descs(int m, int k, int n, int ldc,
                                 Fp16LtCachedDescs& d) {
  d = Fp16LtCachedDescs{};
  if (cublasLtMatmulDescCreate(&d.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
      CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t opT = CUBLAS_OP_T;
  cublasOperation_t opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  if (cublasLtMatrixLayoutCreate(&d.layA, CUDA_R_16F, k, n, k) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&d.layB, CUDA_R_16F, k, m, k) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&d.layC, CUDA_R_16F, n, m, ldc) !=
          CUBLAS_STATUS_SUCCESS) {
    destroy_fp16_lt_descs(d);
    return false;
  }
  return true;
}

static bool get_fp16_lt_descs_locked(int dev, int m, int k, int n, int ldc,
                                     Fp16LtCachedDescs& out, bool& transient) {
  const Fp16LtDescKey key{dev, m, k, n, ldc};
  auto it = g_fp16_lt_desc_cache.find(key);
  if (it != g_fp16_lt_desc_cache.end()) {
    out = it->second;
    transient = false;
    return true;
  }
  Fp16LtCachedDescs d{};
  if (!create_fp16_lt_descs(m, k, n, ldc, d)) {
    return false;
  }
  if (g_fp16_lt_desc_cache.size() >= 512) {
    // Never destroy cached descriptors while sibling TP threads may still use
    // them; return caller-owned transient descriptors instead.
    out = d;
    transient = true;
    return true;
  }
  g_fp16_lt_desc_cache[key] = d;
  out = d;
  transient = false;
  return true;
}

struct Fp16LtTransientDescGuard {
  Fp16LtCachedDescs* descs;
  bool active;
  ~Fp16LtTransientDescGuard() {
    if (active && descs != nullptr) {
      destroy_fp16_lt_descs(*descs);
    }
  }
};

struct Fp16LtTileCand {
  int tile_id;
  int stages_id;
};

// Time of a row-invariant call on a V100 (80 SMs) by algorithm and block shape, in microseconds:
//   waves * (wave_k * K' + wave) + blocks / 80 * share_k * K' + read * (N + M) * K / 1e6 + fixed
// with K' = K / split_k, blocks = ceil(N / block_n) * ceil(M / block_m) * split_k and
// waves = ceil(blocks / (80 * per_sm)). Least squares over 1,176 measured sizes (N 64..4096,
// K 512..10240, M 9..4096), mean error 5 to 12%.
struct Fp16LtTileCost {
  int algo_id;
  Fp16LtTileCand tile;
  int block_n;
  int block_m;
  int per_sm;
  float wave_k;
  float wave;
  float share_k;
  float read;
  float fixed;
  bool offer;  // may replace the usual choice; the other rows only estimate that choice
};
constexpr Fp16LtTileCost kV100TileCosts[] = {
    {21, {5, 14}, 16, 16, 4, 0.003681f, 0.1464f, 0.0009693f, 1.457f, 4.028f, true},
    {21, {11, 14}, 32, 32, 1, 0.005663f, 0.0f, 0.0f, 1.781f, 4.732f, false},
    {21, {15, 0}, 64, 64, 2, 0.01169f, 0.4651f, 0.005036f, 3.3f, 1.293f, false},
    {21, {20, 0}, 128, 128, 1, 0.02353f, 1.362f, 0.004629f, 2.721f, 4.975f, false},
    {3, {15, 0}, 64, 64, 2, 0.01169f, 0.0f, 0.005336f, 3.221f, 1.181f, true},
    {3, {20, 7}, 128, 128, 1, 0.02348f, 1.847f, 0.006067f, 1.461f, 3.38f, true},
};
// The estimate has to be this much below that of the usual choice before it replaces it.
constexpr float kV100TileGain = 0.92f;

static bool is_v100(int dev) {
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  return major == 7 && minor == 0;
}

static float v100_tile_us(const Fp16LtTileCost& t, int n, int m, int k,
                          int split_k) {
  const int blocks = ((n + t.block_n - 1) / t.block_n) *
                     ((m + t.block_m - 1) / t.block_m) * split_k;
  const int per_wave = 80 * t.per_sm;
  const int waves = (blocks + per_wave - 1) / per_wave;
  const float part_k = static_cast<float>(k) / static_cast<float>(split_k);
  const float reads = static_cast<float>(n + m) * static_cast<float>(k) * 1e-6f;
  return static_cast<float>(waves) * (t.wave_k * part_k + t.wave) +
         static_cast<float>(blocks) / 80.0f * t.share_k * part_k +
         t.read * reads + t.fixed;
}

// Parts the K products of a row-invariant call are added up in. Partial sums change the rounding,
// so this depends on (N, K) alone and never on M. A narrow N with a long K gives the GPU too few
// blocks: N = 320, K = 10240 (a hyper-connection's down projection) takes 200 us in two parts and
// 134 us in five for 1,024 rows on a V100, and 133 and 68 us for 150 rows.
static int batch_invariant_split_k(int dev, int n, int k, size_t ws_bytes) {
  if (ws_bytes < kFp16LtInvariantWorkspace) {
    return 1;
  }
  if (n >= 192 && n <= 512 && k >= 8192 && is_v100(dev)) {
    return 5;
  }
  return (n >= 256 && n <= 384 && k >= 4096) ? 2 : 1;
}

// Rows of one call whose FP32 partial sums (split_k x M x N) fit the workspace.
static int batch_invariant_max_rows(int split_k, int n, size_t ws_bytes) {
  if (split_k <= 1) {
    return 1 << 30;
  }
  const size_t rows = ws_bytes / (static_cast<size_t>(split_k) * n * sizeof(float));
  return static_cast<int>(rows / 128 * 128);
}

// Selects an M-invariant Volta HMMA884 configuration (`algo_id` 21 or 3) whose K-reduction order
// (`split_k` fixed by `(n, k)`) is identical across all tile shapes (`tile_id` 5/11/15/17/18/20),
// guaranteeing 0-bit-diff row invariance across `M = 9..65536` (eliminating prefix-chunk
// divergence) while preserving peak V100 TensorCore latency at every batch width.
//
// `m` is the upper bound of the row bucket, so the choice is the same for every
// row count of the bucket, on every rank and in every run. The tiles give
// bit-identical results, so the choice only moves speed: for N <= 512 the
// 128x128 tile (20) pays once one wave of it covers at least half of the SMs;
// below that the 64x64 tile (15) is faster (measured on V100, 80 SMs, for
// N 128..512, K 2048..10240, M 512..16384). On a V100 kV100TileCosts then moves
// a call to another shape where that is clearly faster, mostly below 512 rows.
static bool try_init_batch_invariant_lt_algo(
    cublasLtHandle_t lt, const Fp16LtCachedDescs& d, int dev, int n, int m,
    int k, size_t ws_bytes, cublasLtMatmulAlgo_t* out_algo) {
  // Volta SM70 HMMA884 algo_id=21 table is strictly V100-only; on Ampere SM80+
  // let cuBLASLt's native heuristic pick multi-stage cp.async m16n8k16 SASS.
  if (!is_v100(dev)) {
    return false;
  }
  const int want_sk = batch_invariant_split_k(dev, n, k, ws_bytes);
  const uint32_t red_scheme = (want_sk > 1)
                                  ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                  : CUBLASLT_REDUCTION_SCHEME_NONE;

  static constexpr Fp16LtTileCand kSmallM[] = {
      {5, 14}, {11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kMidM[] = {
      {11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kMedM[] = {{15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kLargeM[] = {
      {20, 0}, {18, 0}, {17, 0}, {15, 0}};

  const Fp16LtTileCand* cands = kLargeM;
  int num_cands = 4;
  if (m <= 16) {
    cands = kSmallM;
    num_cands = 5;
  } else if (m <= 64 && n < 16384) {
    cands = kMidM;
    num_cands = 4;
  } else if (m <= 128) {
    cands = kMedM;
    num_cands = 3;
  } else if (n <= 512) {
    int sms = 80;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const long large_ctas =
        static_cast<long>((n + 127) / 128) * ((m + 127) / 128) * want_sk;
    if (2 * large_ctas < sms) {
      cands = kMedM;
      num_cands = 3;
    }
  }

  const auto configure = [&](int algo_id, const Fp16LtTileCand& tile,
                             cublasLtMatmulAlgo_t* algo) -> bool {
    int tile_id = tile.tile_id;
    int stages_id = tile.stages_id;
    int sk = want_sk;
    if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                               CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, algo_id,
                               algo) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(
            algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id)) !=
            CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    if (stages_id > 0) {
      cublasLtMatmulAlgoConfigSetAttribute(
          algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages_id, sizeof(stages_id));
    }
    cublasLtMatmulHeuristicResult_t chk{};
    return cublasLtMatmulAlgoConfigSetAttribute(
               algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) ==
               CUBLAS_STATUS_SUCCESS &&
           cublasLtMatmulAlgoConfigSetAttribute(
               algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
               sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
           cublasLtMatmulAlgoCheck(lt, d.opDesc, d.layA, d.layB, d.layC,
                                   d.layC, algo, &chk) ==
               CUBLAS_STATUS_SUCCESS &&
           chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes;
  };

  int picked = 0;
  while (picked < num_cands && !configure(21, cands[picked], out_algo)) {
    ++picked;
  }
  if (picked == num_cands) {
    return false;
  }
  // From N = 4096 on the usual choice is already the fastest one or close to it. K < 512 and
  // sums in two parts are outside of what the costs were fitted to.
  if (n >= 4096 || k < 512 || want_sk == 2 || !is_v100(dev)) {
    return true;
  }
  float best_us = -1.0f;
  for (const Fp16LtTileCost& t : kV100TileCosts) {
    if (t.algo_id == 21 && t.tile.tile_id == cands[picked].tile_id) {
      best_us = kV100TileGain * v100_tile_us(t, n, m, k, want_sk);
    }
  }
  for (const Fp16LtTileCost& t : kV100TileCosts) {
    const float us = v100_tile_us(t, n, m, k, want_sk);
    cublasLtMatmulAlgo_t cand{};
    if (t.offer && us < best_us && configure(t.algo_id, t.tile, &cand)) {
      *out_algo = cand;
      best_us = us;
    }
  }
  return true;
}

// Upper bound of the row bucket of a call without row invariance: two buckets per octave
// (24, 32, 48, 64, 96, ...), so that the algorithm follows the row count closely and the
// cache stays small for arbitrary prefill row counts.
static int fp16_lt_speed_bucket(int m) {
  int hi = 32;
  while (hi < m && hi < (1 << 30)) hi <<= 1;
  const int mid = hi - hi / 4;
  return (m <= mid) ? mid : hi;
}

// The first algorithm of the unrestricted cuBLASLt heuristic for a call, with its split-K
// partial sums in FP32 instead of the FP16 output type. `bucket` describes the call with
// `m_bucket` rows, the upper bound of its row bucket: the heuristic is asked for that row count
// and every candidate must fit the workspace for it, so the choice holds for every row count of
// the bucket (the FP32 partials take parts x M x N x 4 bytes) and does not depend on which one
// came first. Tile and split stay where cuBLAS accepts them with FP32 partials; otherwise see
// below.
static bool try_init_default_lt_algo_fp32_partials(
    cublasLtHandle_t lt, const Fp16LtCachedDescs& bucket, int m_bucket,
    size_t ws_bytes, cublasLtMatmulAlgo_t* out_algo) {
  cublasLtMatmulHeuristicResult_t first{};
  int found = 0;
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
        sizeof(ws_bytes));
    if (cublasLtMatmulAlgoGetHeuristic(lt, bucket.opDesc, bucket.layA,
                                       bucket.layB, bucket.layC, bucket.layC,
                                       pref, 1, &first, &found) !=
            CUBLAS_STATUS_SUCCESS ||
        first.state != CUBLAS_STATUS_SUCCESS) {
      found = 0;
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  if (found < 1) {
    return false;
  }
  int split_k = 1;
  size_t sz = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&first.algo,
                                       CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                       &split_k, sizeof(split_k), &sz);
  split_k = std::max(split_k, 1);
  // `base` with `sk` parts and FP32 partial sums, when cuBLAS accepts it and it fits.
  const auto fp32_partials = [&](cublasLtMatmulAlgo_t base, int sk) {
    const uint32_t red = (sk > 1) ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                  : CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoConfigSetAttribute(
            &base, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigSetAttribute(
            &base, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoCheck(lt, bucket.opDesc, bucket.layA, bucket.layB,
                                bucket.layC, bucket.layC, &base,
                                &chk) != CUBLAS_STATUS_SUCCESS ||
        chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_bytes) {
      return false;
    }
    *out_algo = base;
    return true;
  };
  if (fp32_partials(first.algo, split_k)) {
    return true;
  }
  // Not every algorithm offers FP32 partials for its split (seen on V100: algo 3 with stages 7
  // at M = 256, N = 2128, K = 6144). The HMMA884 algo (21) takes the same split with the tile
  // cuBLAS picks for the neighbouring shapes: 128x128 (20) above 128 rows, else 11. After
  // that the split of the first algorithm is lowered until its partials fit.
  cublasLtMatmulAlgo_t hmma{};
  const Fp16LtTileCand tile =
      (m_bucket > 128) ? Fp16LtTileCand{20, 0} : Fp16LtTileCand{11, 14};
  int tile_id = tile.tile_id;
  int stages_id = tile.stages_id;
  if (split_k > 1 &&
      cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                             CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21,
                             &hmma) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulAlgoConfigSetAttribute(
          &hmma, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id)) ==
          CUBLAS_STATUS_SUCCESS &&
      (stages_id == 0 ||
       cublasLtMatmulAlgoConfigSetAttribute(
           &hmma, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages_id,
           sizeof(stages_id)) == CUBLAS_STATUS_SUCCESS) &&
      fp32_partials(hmma, split_k)) {
    return true;
  }
  for (int sk = split_k - 1; sk >= 1; --sk) {
    if (fp32_partials(first.algo, sk)) {
      return true;
    }
  }
  return false;
}

// Every algorithm cublasLt runs here has its reduction scheme restricted to NONE / COMPUTE_TYPE
// (FP32 partial sums), by the mask of the heuristic below or set explicitly: when none is left,
// or the chosen one fails, the call fails with an error; it never runs an FP16 split-K
// reduction.
// `*handled` is false when cublasLt is unavailable for a row-invariant call (no handle, no
// descriptors, no preference object): onecat_gemm_fp16 then uses cublasGemmEx. A call without
// row invariance has no such way back, because cublasGemmEx may pick the FP16 reduction again:
// for it an unavailable cublasLt is an error. `caller` names the entry point in error texts.
static OnecatStatus try_fp16_cublaslt_tn(OnecatSession sess, int dev, int n,
                                         int m, int k, int ldc,
                                         bool row_invariant, const char* caller,
                                         float alpha, float beta,
                                         const void* b_ptr, const void* a_ptr,
                                         void* c_ptr, cudaStream_t stream,
                                         bool* handled) {
  *handled = false;
  const auto unavailable = [&](const char* what) -> OnecatStatus {
    if (row_invariant) {
      return ONECAT_OK;
    }
    *handled = true;
    onecat::detail::set_last_error("%s: cublasLt %s", caller, what);
    return ONECAT_ERR_CUDA;
  };
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t raw_ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &raw_ws_bytes);
  if (lt == nullptr) {
    return unavailable("has no handle in this session");
  }
  // The row-invariant algorithms are picked for 16 MiB. A call that follows the choice of cuBLAS
  // gets the whole session workspace, as plain cublasGemmEx does: FP32 partial sums need twice
  // the bytes of the FP16 ones, and a split that does not fit is lowered.
  const size_t ws_bytes =
      row_invariant ? std::min(raw_ws_bytes, kFp16LtInvariantWorkspace)
                    : raw_ws_bytes;

  Fp16LtCachedDescs d{};
  bool transient_descs = false;
  Fp16LtCachedAlgo cached{};
  bool from_cache = false;
  const int has_beta = (beta != 0.0f) ? 1 : 0;
  // Decode rows (M <= 8) keep one cached algo per M: they take the heuristic below, whose
  // pick depends on M, while M >= 9 shares the M-invariant algo of its bucket.
  // A call without row invariance (`row_invariant` false) follows the algorithm cuBLAS picks for
  // its row bucket instead.
  const int m_bucket = !row_invariant              ? fp16_lt_speed_bucket(m)
                       : (m <= kFp16LtDecodeMaxRows) ? m
                       : (m <= 16)  ? 16
                       : (m <= 32)  ? 32
                       : (m <= 64)  ? 64
                       : (m <= 128) ? 128
                       : (m <= 256)  ? 256
                       : (m <= 512)  ? 512
                       : (m <= 1024) ? 1024
                       : (m <= 2048) ? 2048
                       : (m <= 4096) ? 4096
                                     : 8192;
  const int ldc_aligned8 = ((ldc & 7) == 0) ? 1 : 0;
  const Fp16LtAlgoKey algo_key{dev,      m_bucket, k,
                               n,        has_beta, row_invariant ? 1 : 0,
                               ldc_aligned8};
  // Without row invariance the algorithm is chosen for `m_bucket` rows (`bucket_descs`), not
  // for the rows of the call that happens to come first: it is cached per bucket, and what
  // fits the workspace for the upper bound fits every row count below it.
  Fp16LtCachedDescs bucket_descs{};
  bool transient_bucket = false;
  bool have_descs = false;
  bool choose_for_bucket = false;
  {
    std::lock_guard<std::mutex> lk(g_fp16_lt_mu);
    have_descs =
        get_fp16_lt_descs_locked(dev, m, k, n, ldc, d, transient_descs);
    auto it = g_fp16_lt_algo_cache.find(algo_key);
    if (it != g_fp16_lt_algo_cache.end()) {
      cached = it->second;
      from_cache = cached.valid;
    }
    choose_for_bucket = have_descs && !cached.valid && m_bucket != m;
    if (choose_for_bucket) {
      have_descs = get_fp16_lt_descs_locked(dev, m_bucket, k, n, ldc,
                                            bucket_descs, transient_bucket);
    }
  }
  Fp16LtTransientDescGuard desc_guard{&d, transient_descs};
  Fp16LtTransientDescGuard bucket_guard{&bucket_descs, transient_bucket};
  if (!have_descs) {
    return unavailable("cannot create the descriptors of this call");
  }
  const Fp16LtCachedDescs& sel = choose_for_bucket ? bucket_descs : d;

  if (!cached.valid && row_invariant && m > kFp16LtDecodeMaxRows &&
      try_init_batch_invariant_lt_algo(lt, d, dev, n, m_bucket, k, ws_bytes,
                                       &cached.algo)) {
    cached.valid = true;
  }
  if (!cached.valid && !row_invariant &&
      try_init_default_lt_algo_fp32_partials(lt, sel, m_bucket, ws_bytes,
                                             &cached.algo)) {
    cached.valid = true;
  }

  if (!cached.valid) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
      return unavailable("cannot create a preference object");
    }
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
        sizeof(ws_bytes));
    const uint32_t red_mask =
        CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
        sizeof(red_mask));
    constexpr int kMax = 64;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nFound = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, sel.opDesc, sel.layA, sel.layB,
                                       sel.layC, sel.layC, pref, kMax, res,
                                       &nFound) != CUBLAS_STATUS_SUCCESS) {
      nFound = 0;
    }
    cublasLtMatmulPreferenceDestroy(pref);

    if (nFound > 0) {
      // Deterministic SM70 TN tile selection with ZERO runtime
      // cudaEventSynchronize autotuning (safe for concurrent Green Context
      // streams & CUDA Graph capture, zero cold-start stall).
      int picked = -1;
      int best_sk = 1 << 30;
      int picked_alt = -1;
      int best_alt_sk = 1 << 30;
      int first_valid = -1;
      for (int i = 0; i < nFound; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS ||
            res[i].workspaceSize > ws_bytes) {
          continue;
        }
        if (has_beta != 0) {
          uint32_t rscheme = CUBLASLT_REDUCTION_SCHEME_NONE;
          size_t rsz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rscheme,
              sizeof(rscheme), &rsz);
          if (rscheme == CUBLASLT_REDUCTION_SCHEME_INPLACE) {
            continue;
          }
        }
        if (first_valid < 0) first_valid = i;
        if (!row_invariant || !is_v100(dev)) {
          break;  // the first valid entry of the heuristic is taken
        }
        if (m > 128 && n >= 512) {
          int algo_id = 0, tile_id = 0, split_k = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
              &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id,
              sizeof(tile_id), &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
              sizeof(split_k), &sz);
          if (algo_id == 21 && tile_id == 20 && split_k < best_sk) {
            picked = i;
            best_sk = split_k;
          } else if (algo_id == 21 && (tile_id == 19 || tile_id == 18) &&
                     split_k < best_alt_sk) {
            picked_alt = i;
            best_alt_sk = split_k;
          }
        } else if (m >= 256 && n >= 256 && n < 512 && k >= 4096) {
          // Tall-K skinny-N (e.g. HC down M=512..1024, N=256..320, K=8192..10240):
          // split_k=1 under-populates V100's 80 SMs (~24-40 CTAs); prefer split_k in [2, 4].
          int algo_id = 0, split_k = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
              &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
              sizeof(split_k), &sz);
          if (algo_id == 21 && split_k >= 2 && split_k <= 4 &&
              (picked < 0 || split_k > best_sk)) {
            picked = i;
            best_sk = split_k;
          } else if (split_k >= 2 && split_k <= 4 &&
                     (picked_alt < 0 || split_k > best_alt_sk)) {
            picked_alt = i;
            best_alt_sk = split_k;
          }
        }
      }
      if (picked < 0) picked = (picked_alt >= 0) ? picked_alt : first_valid;
      if (picked >= 0) {
        cached.algo = res[picked].algo;
        // If heuristic returned split_k=1 for tall-K skinny-N, promote split_k=4 when supported
        // for the full bucket upper bound `m_bucket` so larger M in the same cache bucket never
        // overflows `ws_bytes`.
        if (row_invariant && m_bucket >= 256 && n >= 256 && n < 512 &&
            k >= 4096 && ws != nullptr &&
            ws_bytes >= static_cast<size_t>(m_bucket) * n * 4u) {
          int cur_sk = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &cached.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &cur_sk,
              sizeof(cur_sk), &sz);
          if (cur_sk < 2) {
            for (int try_sk : {4, 3, 2}) {
              cublasLtMatmulAlgo_t cand = cached.algo;
              uint32_t red_scheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
              cublasLtMatmulHeuristicResult_t chk{};
              if (cublasLtMatmulAlgoConfigSetAttribute(
                      &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &try_sk,
                      sizeof(try_sk)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoConfigSetAttribute(
                      &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
                      sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoCheck(lt, sel.opDesc, sel.layA, sel.layB,
                                          sel.layC, sel.layC, &cand, &chk) ==
                      CUBLAS_STATUS_SUCCESS &&
                  chk.state == CUBLAS_STATUS_SUCCESS &&
                  chk.workspaceSize <= ws_bytes) {
                cached.algo = cand;
                break;
              }
            }
          }
        }
        cached.valid = true;
      }
    }
  }

  *handled = true;
  if (!cached.valid) {
    onecat::detail::set_last_error(
        "%s: cublasLt offers no algorithm with an FP32 reduction scheme for "
        "this call",
        caller);
    return ONECAT_ERR_UNSUPPORTED;
  }

  cublasStatus_t status = cublasLtMatmul(
      lt, d.opDesc, &alpha, b_ptr, d.layA, a_ptr, d.layB, &beta, c_ptr, d.layC,
      c_ptr, d.layC, &cached.algo, ws, ws_bytes, stream);
  if (status == CUBLAS_STATUS_SUCCESS && !from_cache) {
    std::lock_guard<std::mutex> lk(g_fp16_lt_mu);
    if (g_fp16_lt_algo_cache.size() < 512) {
      g_fp16_lt_algo_cache[algo_key] = cached;
    }
  }
  return check_fp16_gemm(status, caller, "cublasLtMatmul");
}

// ============================================================================
// SM70 Prefill FP32-Output cuBLASLt(OP_T, OP_N, FP32-accum) Path
// (e.g. MoE Router 4096x384x5120 & C2 Compressor 4096x512x5120):
// Zero-overhead deterministic SM70 s884gemm (algo_id=21) wave-time selector.
// Because C is CUDA_R_32F and beta == 0, CUBLASLT_REDUCTION_SCHEME_INPLACE
// performs deterministic turnstile semaphore reduction directly in exact FP32
// with <= 4 KiB workspace and zero separate splitKreduce_kernel launch.
// ============================================================================

struct Fp16LtF32Key {
  int dev;
  int m_lt;  // N (router experts / output cols)
  int n_lt;  // M (prefill tokens)
  int k_lt;  // K (hidden dim)
  int ldc;
  bool operator==(const Fp16LtF32Key& o) const {
    return dev == o.dev && m_lt == o.m_lt && n_lt == o.n_lt &&
           k_lt == o.k_lt && ldc == o.ldc;
  }
};

struct Fp16LtF32KeyHash {
  size_t operator()(const Fp16LtF32Key& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.m_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.n_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.k_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.ldc);
    return h;
  }
};

struct Fp16LtF32Plan {
  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr;
  cublasLtMatrixLayout_t layB = nullptr;
  cublasLtMatrixLayout_t layC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t req_ws = 0;
  bool has_algo = false;
};

static std::mutex g_fp16_lt_f32_mu;
static std::unordered_map<Fp16LtF32Key, Fp16LtF32Plan, Fp16LtF32KeyHash>
    g_fp16_lt_f32_cache;

static void destroy_fp16_lt_f32_plan(const Fp16LtF32Plan& p) {
  if (p.layC) cublasLtMatrixLayoutDestroy(p.layC);
  if (p.layB) cublasLtMatrixLayoutDestroy(p.layB);
  if (p.layA) cublasLtMatrixLayoutDestroy(p.layA);
  if (p.opDesc) cublasLtMatmulDescDestroy(p.opDesc);
}

static bool build_fp16_lt_f32_plan(cublasLtHandle_t lt, void* ws,
                                   size_t ws_bytes, int sm_count, int32_t m_lt,
                                   int32_t n_lt, int32_t k_lt, int32_t ldc,
                                   Fp16LtF32Plan& plan) {
  plan = Fp16LtF32Plan{};
  if (cublasLtMatmulDescCreate(&plan.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
      CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  const cublasOperation_t opT = CUBLAS_OP_T;
  const cublasOperation_t opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  if (cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_16F,
                                 static_cast<uint64_t>(k_lt),
                                 static_cast<uint64_t>(m_lt), k_lt) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_16F,
                                 static_cast<uint64_t>(k_lt),
                                 static_cast<uint64_t>(n_lt), k_lt) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_32F,
                                 static_cast<uint64_t>(m_lt),
                                 static_cast<uint64_t>(n_lt), ldc) !=
          CUBLAS_STATUS_SUCCESS) {
    destroy_fp16_lt_f32_plan(plan);
    plan = Fp16LtF32Plan{};
    return false;
  }

  const int64_t sms = (sm_count > 0) ? sm_count : 80;

  auto try_check_tile = [&](uint32_t tile_id, int32_t sk,
                            cublasLtMatmulAlgo_t& out_algo,
                            size_t& out_ws) -> bool {
    const uint32_t schemes[2] = {
        (sk > 1) ? static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE)
                 : static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE),
        static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE),
    };
    const int n_schemes = (sk > 1) ? 2 : 1;
    for (int si = 0; si < n_schemes; ++si) {
      cublasLtMatmulAlgo_t cand{};
      if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                                 CUDA_R_16F, CUDA_R_32F, CUDA_R_32F, 21,
                                 &cand) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
      const uint32_t red_scheme = schemes[si];
      cublasLtMatmulHeuristicResult_t chk{};
      if (cublasLtMatmulAlgoConfigSetAttribute(
              &cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id)) ==
              CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoConfigSetAttribute(
              &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) ==
              CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoConfigSetAttribute(
              &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
              sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoCheck(lt, plan.opDesc, plan.layA, plan.layB,
                                  plan.layC, plan.layC, &cand, &chk) ==
              CUBLAS_STATUS_SUCCESS &&
          chk.state == CUBLAS_STATUS_SUCCESS &&
          chk.workspaceSize <= ws_bytes &&
          (chk.workspaceSize == 0 || ws != nullptr)) {
        out_algo = cand;
        out_ws = chk.workspaceSize;
        return true;
      }
    }
    return false;
  };

  // Calibrated Volta TN FP32-out wave-time model (lower is better).
  // 128x128/256x128/128x256/128x64/64x128 run 1 CTA/SM; 64x64 runs 2 CTAs/SM.
  struct F32TileSpec {
    uint32_t tile_id;
    int32_t tm;
    int32_t tn;
    int32_t occ;
    float wave_k;
  };
  static constexpr F32TileSpec kSpecs[] = {
      {20u, 128, 128, 1, 1.00f},
      {24u, 256, 128, 1, 2.08f},
      {23u, 128, 256, 1, 2.20f},
      {18u, 128,  64, 1, 0.86f},
      {17u,  64, 128, 1, 0.86f},
      {15u,  64,  64, 2, 0.86f},
  };

  const bool allow_splitk =
      (k_lt >= 2048) && (ws != nullptr) && (ws_bytes >= 1024u);
  const float c_elems_m =
      static_cast<float>(static_cast<int64_t>(m_lt) * n_lt) * 1e-6f;

  auto est_cost = [&](const F32TileSpec& t, int32_t sk) -> float {
    const int64_t gm = (static_cast<int64_t>(m_lt) + t.tm - 1) / t.tm;
    const int64_t gn = (static_cast<int64_t>(n_lt) + t.tn - 1) / t.tn;
    const int64_t ctas = gm * gn * sk;
    const int64_t per_wave = sms * t.occ;
    const int64_t waves = (ctas + per_wave - 1) / per_wave;
    const float k_part = static_cast<float>(k_lt) / static_cast<float>(sk);
    float compute = static_cast<float>(waves) * t.wave_k * k_part;
    if (waves == 1 && t.occ == 1 && k_part >= 2048.0f) {
      compute *= 1.38f;
    }
    const float inpl_ovh =
        (sk <= 1) ? 0.0f
                  : (static_cast<float>(sk - 1) * (40.0f + 410.0f * c_elems_m));
    return compute + inpl_ovh + 45.0f * static_cast<float>(waves);
  };

  cublasLtMatmulAlgo_t best_algo{};
  size_t best_ws = 0;
  float best_cost = 1e30f;
  bool found = false;

  for (const F32TileSpec& sp : kSpecs) {
    const float c1 = est_cost(sp, 1);
    if (c1 < best_cost) {
      cublasLtMatmulAlgo_t cand{};
      size_t cand_ws = 0;
      if (try_check_tile(sp.tile_id, 1, cand, cand_ws)) {
        best_algo = cand;
        best_ws = cand_ws;
        best_cost = c1;
        found = true;
      }
    }
    if (allow_splitk) {
      for (int32_t try_sk : {2, 3, 4, 5}) {
        if ((k_lt / try_sk) < 512) continue;
        const float ck = est_cost(sp, try_sk);
        if (ck >= best_cost) continue;
        cublasLtMatmulAlgo_t cand{};
        size_t cand_ws = 0;
        if (try_check_tile(sp.tile_id, try_sk, cand, cand_ws)) {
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
    return true;
  }

  // Fallback to heuristic (exact FP32 reduction: NONE/INPLACE/COMPUTE_TYPE).
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
        sizeof(ws_bytes));
    const uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE |
                              CUBLASLT_REDUCTION_SCHEME_INPLACE |
                              CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
        sizeof(red_mask));
    constexpr int kMaxHeur = 16;
    cublasLtMatmulHeuristicResult_t heur[kMaxHeur];
    int n_found = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, plan.opDesc, plan.layA, plan.layB,
                                       plan.layC, plan.layC, pref, kMaxHeur,
                                       heur, &n_found) ==
        CUBLAS_STATUS_SUCCESS) {
      for (int i = 0; i < n_found; ++i) {
        if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
            heur[i].workspaceSize <= ws_bytes &&
            (heur[i].workspaceSize == 0 || ws != nullptr)) {
          plan.algo = heur[i].algo;
          plan.req_ws = heur[i].workspaceSize;
          plan.has_algo = true;
          break;
        }
      }
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  if (!plan.has_algo) {
    destroy_fp16_lt_f32_plan(plan);
    plan = Fp16LtF32Plan{};
    return false;
  }
  return true;
}

static OnecatStatus try_fp16_cublaslt_tn_f32out(
    OnecatSession sess, int dev, int n, int m, int k, int ldc, float alpha,
    const void* b_ptr, const void* a_ptr, void* c_ptr, cudaStream_t stream,
    bool* handled) {
  *handled = false;
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t raw_ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &raw_ws_bytes);
  if (lt == nullptr) {
    return ONECAT_OK;
  }
  const size_t ws_bytes =
      (ws != nullptr)
          ? std::min<size_t>(raw_ws_bytes, 32ULL * 1024ULL * 1024ULL)
          : 0u;

  const Fp16LtF32Key key{dev, n, m, k, ldc};
  Fp16LtF32Plan plan{};
  bool cached = false;
  bool transient = false;
  {
    std::lock_guard<std::mutex> lk(g_fp16_lt_f32_mu);
    auto it = g_fp16_lt_f32_cache.find(key);
    if (it != g_fp16_lt_f32_cache.end()) {
      plan = it->second;
      cached = true;
    }
  }
  if (!cached) {
    int sm_count = 80;
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                 dev);
    Fp16LtF32Plan built{};
    if (!build_fp16_lt_f32_plan(lt, ws, ws_bytes, sm_count, n, m, k, ldc,
                                built)) {
      return ONECAT_OK;
    }
    Fp16LtF32Plan dup{};
    {
      std::lock_guard<std::mutex> lk(g_fp16_lt_f32_mu);
      auto it = g_fp16_lt_f32_cache.find(key);
      if (it != g_fp16_lt_f32_cache.end()) {
        dup = built;
        plan = it->second;
      } else if (g_fp16_lt_f32_cache.size() < 256u) {
        g_fp16_lt_f32_cache.emplace(key, built);
        plan = built;
      } else {
        plan = built;
        transient = true;
      }
    }
    if (dup.opDesc != nullptr) {
      destroy_fp16_lt_f32_plan(dup);
    }
  }

  const bool use_algo =
      plan.has_algo &&
      (plan.req_ws == 0 || (ws != nullptr && plan.req_ws <= ws_bytes));
  const float beta = 0.0f;
  cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
  if (use_algo) {
    status = cublasLtMatmul(lt, plan.opDesc, &alpha, b_ptr, plan.layA, a_ptr,
                            plan.layB, &beta, c_ptr, plan.layC, c_ptr,
                            plan.layC, &plan.algo, ws, ws_bytes, stream);
  }
  if (transient) {
    destroy_fp16_lt_f32_plan(plan);
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    *handled = true;
  }
  return ONECAT_OK;
}

}  // namespace

// Plain cublasGemmEx picks split-K for a narrow N and a long K whose partial sums are reduced in
// the FP16 output type, although the compute type is FP32. Against FP64 such a call is far over
// the FP16 rounding bound: 15-47x in test_fp16_gemm_accuracy (N = 320, K = 4096..4104 and
// N = 288, K = 1536, M = 5..8), 30-111x for the dequantised FP8 block weights of
// test_fp8_block_prefill_accuracy (M = 17..1024). The Lt path restricts the reduction to NONE /
// COMPUTE_TYPE (FP32 partials).
// A row-invariant call (onecat_gemm_fp16) takes it for beta 0 or 1, N >= 8, K >= 64 and N, K
// multiples of 8, the calls its algorithms are chosen for; its other calls take cublasGemmEx.
// A call without row invariance takes it always, so that no FP16 output of it can meet the FP16
// reduction, whatever its shape. An FP32 output takes cublasGemmEx: it has no FP16 reduction.
OnecatStatus onecat::sm70::fp16_detail::gemm_fp16_tn_fp32acc(
    OnecatSession sess, cublasHandle_t cublas, int dev, int m, int n, int k,
    float alpha, float beta, const void* a, const void* b, void* c, int ldc,
    bool out_fp32, bool row_invariant, const char* caller,
    cudaStream_t cu_stream) {
  if (out_fp32 && m >= 256 && beta == 0.0f && n >= 64 && k >= 256 &&
      (n & 7) == 0 && (k & 7) == 0 && (ldc & 7) == 0 && is_v100(dev)) {
    bool lt_f32_handled = false;
    const OnecatStatus st = try_fp16_cublaslt_tn_f32out(
        sess, dev, n, m, k, ldc, alpha, b, a, c, cu_stream, &lt_f32_handled);
    if (st != ONECAT_OK || lt_f32_handled) {
      return st;
    }
  }
  const bool use_lt =
      !out_fp32 && m >= 1 &&
      (!row_invariant || ((beta == 0.0f || beta == 1.0f) && n >= 8 &&
                          k >= 64 && (n & 7) == 0 && (k & 7) == 0));
  if (use_lt && row_invariant && m > kFp16LtDecodeMaxRows && is_v100(dev)) {
    // Partial sums that do not fit the workspace would need another split, and with it other
    // bits: such a call is made in slices of its rows, none of them as short as a decode step.
    size_t ws_bytes = 0;
    onecat::detail::unwrap_cublas_ws(sess, &ws_bytes);
    ws_bytes = std::min(ws_bytes, kFp16LtInvariantWorkspace);
    const int max_rows = batch_invariant_max_rows(
        batch_invariant_split_k(dev, n, k, ws_bytes), n, ws_bytes);
    if (m > max_rows) {
      const int slices = (m + max_rows - 1) / max_rows;
      const int slice_rows = ((m + slices - 1) / slices + 127) / 128 * 128;
      for (int row = 0; row < m;) {
        int rows = std::min(m - row, slice_rows);
        const int left = m - row - rows;
        if (left > 0 && left <= kFp16LtDecodeMaxRows) {
          rows -= 128;
        }
        const OnecatStatus st = gemm_fp16_tn_fp32acc(
            sess, cublas, dev, rows, n, k, alpha, beta,
            static_cast<const __half*>(a) + static_cast<size_t>(row) * k, b,
            static_cast<__half*>(c) + static_cast<size_t>(row) * ldc, ldc,
            out_fp32, row_invariant, caller, cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
        row += rows;
      }
      return ONECAT_OK;
    }
  }
  if (use_lt) {
    bool lt_handled = false;
    const OnecatStatus st = try_fp16_cublaslt_tn(
        sess, dev, n, m, k, ldc, row_invariant, caller, alpha, beta, b, a, c,
        cu_stream, &lt_handled);
    if (st != ONECAT_OK || lt_handled) {
      return st;
    }
  }
  const cudaDataType_t c_type = out_fp32 ? CUDA_R_32F : CUDA_R_16F;
  cublasStatus_t cb_st = cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b, CUDA_R_16F, k, a,
      CUDA_R_16F, k, &beta, c, c_type, ldc, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
    cb_st =
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b,
                     CUDA_R_16F, k, a, CUDA_R_16F, k, &beta, c, c_type, ldc,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  }
  return check_fp16_gemm(cb_st, caller, "cublasGemmEx(FP32)");
}
