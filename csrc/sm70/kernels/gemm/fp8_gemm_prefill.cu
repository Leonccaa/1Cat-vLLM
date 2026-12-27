// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 FP8 E4M3 Prefill Dequant + cuBLAS Dispatcher (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "kernels/gemm/cublaslt_nn_cache.cuh"
#include "dense_tiled_hmma.cuh"
#include "fp16_gemm_common.cuh"
#include "fp8_gemm_common.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::fp8x8_qpn8_to_half2x4_unscaled;
using onecat::sm70::fp16_detail::gemm_fp16_tn_fp32acc;
using onecat::sm70::qpn8_col_from_lane;
using onecat::sm70::fp8_detail::apply_scale_half2x4;
using onecat::sm70::fp8_detail::launch_fp8_direct_kernel;
using onecat::sm70::gemm_detail::cublaslt_nn_f16_f32acc;
using onecat::sm70::nvfp4_detail::pack_h2_u32;

__device__ __forceinline__ void fp8_store_u4_safe(half* dst, uint4 v,
                                                  bool aligned16) {
  if (aligned16) {
    *reinterpret_cast<uint4*>(dst) = v;
  } else {
    auto* p = reinterpret_cast<uint32_t*>(dst);
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
    p[3] = v.w;
  }
}

// ============================================================================
// 1. Blockwise FP8 E4M3 -> FP16 Row-Slice Dequantizers (Prefill Workspace)
// ============================================================================

__global__ __launch_bounds__(256, 4) void fp8_block_dequant_vec8_slice_kernel(
    const uint8_t* __restrict__ w_codes, const float* __restrict__ w_scales,
    half* __restrict__ out_fp16, int n_offset, int n_count, int k, int block_n,
    int block_k, int num_kb) {
  const int k_vec = k >> 3;
  const uint2* w_u2 = reinterpret_cast<const uint2*>(w_codes);
  uint4* out_u4 = reinterpret_cast<uint4*>(out_fp16);
  const bool bn_128 = (block_n == 128);
  const bool bk_128 = (block_k == 128);
  const int kv = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (kv >= k_vec) return;
  const int kb = bk_128 ? (kv >> 4) : ((kv << 3) / block_k);

  for (int local_row = static_cast<int>(blockIdx.y); local_row < n_count;
       local_row += static_cast<int>(gridDim.y)) {
    const int row = n_offset + local_row;
    const int nb = bn_128 ? (row >> 7) : (row / block_n);
    const float sc =
        __ldg(w_scales + static_cast<size_t>(nb) * num_kb + kb) * 256.0f;

    const uint2 q = __ldcs(w_u2 + static_cast<size_t>(row) * k_vec + kv);
    half2 h01, h23, h45, h67;
    fp8x4_linear_to_half2x2_unscaled(q.x, h01, h23);
    fp8x4_linear_to_half2x2_unscaled(q.y, h45, h67);

    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    const float2 f45 = __half22float2(h45);
    const float2 f67 = __half22float2(h67);

    const half2 o01 = __floats2half2_rn(f01.x * sc, f01.y * sc);
    const half2 o23 = __floats2half2_rn(f23.x * sc, f23.y * sc);
    const half2 o45 = __floats2half2_rn(f45.x * sc, f45.y * sc);
    const half2 o67 = __floats2half2_rn(f67.x * sc, f67.y * sc);

    out_u4[static_cast<size_t>(local_row) * k_vec + kv] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o01),
        *reinterpret_cast<const uint32_t*>(&o23),
        *reinterpret_cast<const uint32_t*>(&o45),
        *reinterpret_cast<const uint32_t*>(&o67));
  }
}

__global__ void fp8_block_dequant_scalar_slice_kernel(
    const uint8_t* __restrict__ w_codes, const float* __restrict__ w_scales,
    half* __restrict__ out_fp16, int n_offset, int n_count, int k, int block_n,
    int block_k, int num_kb) {
  const size_t total = static_cast<size_t>(n_count) * k;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int local_row = static_cast<int>(idx / static_cast<size_t>(k));
    const int col_k =
        static_cast<int>(idx - static_cast<size_t>(local_row) * k);
    const int row = n_offset + local_row;
    const int nb = row / block_n;
    const int kb = col_k / block_k;
    const float sc = __ldg(w_scales + static_cast<size_t>(nb) * num_kb + kb);
    const uint8_t b = w_codes[static_cast<size_t>(row) * k + col_k];
    out_fp16[idx] = __float2half_rn(fp8_e4m3_to_f32(b) * sc);
  }
}

// 0-way bank-conflict 2-phase coalesced QPN8 -> row-major FP16 dequantizer:
//   - Phase 1: 4 warps (128t) load 4 consecutive K-groups (64 K-cols) for one
//     32-row N-tile coalesced (512 B/warp), dequant bit-exact, and store into
//     XOR-swizzled `uint4 smem[32][8]` (`swiz(r) = (r & 3) | ((r & 8) >> 1)`).
//   - Phase 2: 8 contiguous threads per row stream 128-byte coalesced `uint4`
//     cache lines along K to `out_fp16` with zero 64-bit integer division.
__global__ __launch_bounds__(128, 8) void fp8_qpn8_dequant_slice_kernel(
    const uint4* __restrict__ qpn8_codes, const float* __restrict__ w_scales,
    half* __restrict__ out_fp16, int n_offset, int n_count, int k, int block_n,
    int block_k, int num_kb) {
  __shared__ uint4 smem[32][8];

  const int groups_k16 = k >> 4;
  const int local_tile = static_cast<int>(blockIdx.y);
  const int tile = (n_offset >> 5) + local_tile;
  const int group_base = static_cast<int>(blockIdx.x) * 4;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int group = group_base + warp;
  const bool bn_128 = (block_n == 128);
  const bool bk_128 = (block_k == 128);

  if (group < groups_k16) {
    const int r = qpn8_col_from_lane(lane);
    const int row = n_offset + local_tile * 32 + r;
    const int nb = (block_n == 1) ? row : (bn_128 ? (row >> 7) : (row / block_n));
    const int kb =
        (num_kb == 1) ? 0 : (bk_128 ? (group >> 3) : ((group << 4) / block_k));
    const float sc =
        __ldg(w_scales + static_cast<size_t>(nb) * num_kb + kb) * 256.0f;

    const uint4 q16 =
        __ldcs(qpn8_codes +
               (static_cast<size_t>(tile) * groups_k16 + group) * 32 + lane);
    half2 h0, h1, h2, h3, h4, h5, h6, h7;
    fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), h0, h1, h2, h3);
    fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), h4, h5, h6, h7);

    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    const float2 f4 = __half22float2(h4);
    const float2 f5 = __half22float2(h5);
    const float2 f6 = __half22float2(h6);
    const float2 f7 = __half22float2(h7);

    const half2 o0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    const half2 o1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    const half2 o2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    const half2 o3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
    const half2 o4 = __floats2half2_rn(f4.x * sc, f4.y * sc);
    const half2 o5 = __floats2half2_rn(f5.x * sc, f5.y * sc);
    const half2 o6 = __floats2half2_rn(f6.x * sc, f6.y * sc);
    const half2 o7 = __floats2half2_rn(f7.x * sc, f7.y * sc);

    const uint4 v01 = make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                                 *reinterpret_cast<const uint32_t*>(&o1),
                                 *reinterpret_cast<const uint32_t*>(&o2),
                                 *reinterpret_cast<const uint32_t*>(&o3));
    const uint4 v23 = make_uint4(*reinterpret_cast<const uint32_t*>(&o4),
                                 *reinterpret_cast<const uint32_t*>(&o5),
                                 *reinterpret_cast<const uint32_t*>(&o6),
                                 *reinterpret_cast<const uint32_t*>(&o7));
    const int swiz = (r & 3) | ((r & 8) >> 1);
    smem[r][(warp * 2 + 0) ^ swiz] = v01;
    smem[r][(warp * 2 + 1) ^ swiz] = v23;
  }
  __syncthreads();

  const int c_u4 = static_cast<int>(threadIdx.x) & 7;
  const int valid_groups = min(4, groups_k16 - group_base);
  const int valid_u4 = valid_groups * 2;
  if (c_u4 < valid_u4) {
    const int r0 = static_cast<int>(threadIdx.x) >> 3;
    const int r1 = r0 + 16;
    const int swiz0 = (r0 & 3) | ((r0 & 8) >> 1);
    const int swiz1 = (r1 & 3) | ((r1 & 8) >> 1);
    const uint4 val0 = smem[r0][c_u4 ^ swiz0];
    const uint4 val1 = smem[r1][c_u4 ^ swiz1];

    const int row0 = local_tile * 32 + r0;
    const int row1 = local_tile * 32 + r1;
    const int k_col = group_base * 16 + c_u4 * 8;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u);
    if (row0 < n_count) {
      fp8_store_u4_safe(out_fp16 + static_cast<size_t>(row0) * k + k_col, val0,
                        aligned16);
    }
    if (row1 < n_count) {
      fp8_store_u4_safe(out_fp16 + static_cast<size_t>(row1) * k + k_col, val1,
                        aligned16);
    }
  }
}

// Transposed [K, ld_n] FP8-QPN8 -> FP16 dequantizer for Volta cuBLASLt(OP_N,
// OP_N) s884gemm (~108 TFLOPS vs ~70 TFLOPS TN):
//   - 4 N-tiles (128 cols) x 16 K-rows in 4 KiB 0-way XOR-swizzled SMEM
//     (`uint32_t smem_u32[16][64]`, 8 CTAs/SM), kGroupsPerCta (2 or 4)
//     software-pipelined K-groups/CTA.
//   - Division-free block_n/block_k={32,128} indexing, scale + fast_sc/half2
//     hoisting across shared scale blocks, warp-shuffle lane^1 transpose, and
//     coalesced 128-bit STG along N.
template <int kGroupsPerCta>
__global__ __launch_bounds__(128, 8) void fp8_qpn8_dequant_kn_slice_kernel(
    const uint4* __restrict__ qpn8_codes, const float* __restrict__ w_scales,
    half* __restrict__ out_kn, int n_off, int n_count, int ld_n, int k,
    int block_n, int block_k, int num_kb) {
  __shared__ alignas(16) uint32_t smem_u32[16][64];

  const int groups_k16 = k >> 4;
  const int g_start = static_cast<int>(blockIdx.y) * kGroupsPerCta;
  const int n_tiles = n_count >> 5;
  const int local_tile_base = static_cast<int>(blockIdx.x) * 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_tile = local_tile_base + warp;
  const bool tile_ok = (local_tile < n_tiles);
  const int tile = (n_off >> 5) + local_tile;

  const int r = qpn8_col_from_lane(lane);
  const int is_odd = r & 1;
  const int col_pair_swz = (warp * 16 + (r >> 1)) ^ (is_odd << 4);

  const int c_u4 = tid & 15;
  const int r0 = tid >> 4;
  const int c_u4_swz = c_u4 ^ ((r0 & 1) << 2);
  const int local_col = local_tile_base * 32 + c_u4 * 8;
  const bool col_ok = (local_col < n_count);

  const bool bn_32 = (block_n == 32);
  const bool bn_128 = (block_n == 128);
  const bool bk_32 = (block_k == 32);
  const bool bk_128 = (block_k == 128);
  const int row = n_off + local_tile * 32 + r;
  const int nb =
      (block_n == 1)
          ? row
          : (bn_32 ? (row >> 5) : (bn_128 ? (row >> 7) : (row / block_n)));

  const uint4* code_base =
      qpn8_codes + static_cast<size_t>(tile) * groups_k16 * 32u + lane;
  const float* scale_row = w_scales + static_cast<size_t>(nb) * num_kb;
  half* out_cur =
      out_kn + static_cast<size_t>(g_start * 16 + r0) * ld_n + local_col;
  const size_t step_8 = static_cast<size_t>(8) * ld_n;
  const size_t step_16 = static_cast<size_t>(16) * ld_n;

  auto calc_kb = [&](int g) -> int {
    if (num_kb == 1) return 0;
    if (bk_32) return g >> 1;
    if (bk_128) return g >> 3;
    return (g << 4) / block_k;
  };

  uint4 q_cur{};
  int kb_cur = -1;
  float sc_cur = 0.0f;
  half2 sc2_cur = __float2half2_rn(0.0f);
  bool fast_sc_cur = false;
  if (tile_ok && g_start < groups_k16) {
    q_cur = __ldcs(code_base + static_cast<size_t>(g_start) * 32u);
    kb_cur = calc_kb(g_start);
    sc_cur = __ldg(scale_row + kb_cur) * 256.0f;
    const float asc = fabsf(sc_cur);
    fast_sc_cur = (asc >= 0.01f && asc <= 32768.0f);
    sc2_cur = __float2half2_rn(sc_cur);
  }
  const bool same_scale_all = (num_kb == 1) || bk_128;

#pragma unroll
  for (int gi = 0; gi < kGroupsPerCta; ++gi) {
    const int group = g_start + gi;
    if (group >= groups_k16) break;

    uint4 q_nxt{};
    int kb_nxt = kb_cur;
    float sc_nxt = sc_cur;
    bool reload_sc_nxt = false;
    if (gi + 1 < kGroupsPerCta && tile_ok && (group + 1) < groups_k16) {
      q_nxt = __ldcs(code_base + static_cast<size_t>(group + 1) * 32u);
      if (!same_scale_all) {
        if (bk_32) {
          // g_start is a multiple of kGroupsPerCta (2 or 4), so pairs (0,1)
          // and (2,3) always share one 32-col scale block.
          if ((gi & 1) != 0) {
            kb_nxt = kb_cur + 1;
            sc_nxt = __ldg(scale_row + kb_nxt) * 256.0f;
            reload_sc_nxt = true;
          }
        } else {
          kb_nxt = calc_kb(group + 1);
          if (kb_nxt != kb_cur) {
            sc_nxt = __ldg(scale_row + kb_nxt) * 256.0f;
            reload_sc_nxt = true;
          }
        }
      }
    }

    if (tile_ok) {
      auto store_pair = [&](int j, half2 h) {
        const uint32_t u = pack_h2_u32(h);
        const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, u, 1);
        const uint32_t packed = (is_odd == 0) ? __byte_perm(u, peer, 0x5410u)
                                              : __byte_perm(peer, u, 0x7632u);
        smem_u32[is_odd + j * 2][col_pair_swz] = packed;
      };
      half2 w0, w1, w2, w3;
      fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q_cur.x, q_cur.y), w0, w1, w2,
                                     w3);
      apply_scale_half2x4(w0, w1, w2, w3, sc_cur, sc2_cur, fast_sc_cur);
      store_pair(0, w0);
      store_pair(1, w1);
      store_pair(2, w2);
      store_pair(3, w3);

      fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q_cur.z, q_cur.w), w0, w1, w2,
                                     w3);
      apply_scale_half2x4(w0, w1, w2, w3, sc_cur, sc2_cur, fast_sc_cur);
      store_pair(4, w0);
      store_pair(5, w1);
      store_pair(6, w2);
      store_pair(7, w3);
    }
    __syncthreads();

    if (col_ok) {
      const uint4 v0 =
          *reinterpret_cast<const uint4*>(&smem_u32[r0][c_u4_swz * 4]);
      const uint4 v1 =
          *reinterpret_cast<const uint4*>(&smem_u32[r0 + 8][c_u4_swz * 4]);
      *reinterpret_cast<uint4*>(out_cur) = v0;
      *reinterpret_cast<uint4*>(out_cur + step_8) = v1;
      out_cur += step_16;
    }
    if (gi + 1 < kGroupsPerCta) {
      q_cur = q_nxt;
      if (reload_sc_nxt) {
        kb_cur = kb_nxt;
        sc_cur = sc_nxt;
        const float asc = fabsf(sc_cur);
        fast_sc_cur = (asc >= 0.01f && asc <= 32768.0f);
        sc2_cur = __float2half2_rn(sc_cur);
      }
      __syncthreads();
    }
  }
}


__global__ void fp8_add_bias_slice_kernel(half* __restrict__ out,
                                          const half* __restrict__ bias, int m,
                                          int n_total, int n_offset,
                                          int n_count) {
  const size_t total = static_cast<size_t>(m) * n_count;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(n_count));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * n_count);
    const size_t out_idx = static_cast<size_t>(row) * n_total + n_offset + col;
    const float v =
        __half2float(out[out_idx]) + __half2float(__ldg(bias + n_offset + col));
    out[out_idx] = __float2half_rn(v);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp8(OnecatSession sess,
                                        const OnecatGemmFp8Desc* desc,
                                        OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp8: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_fp8: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) {
    return ONECAT_OK;
  }
  if (desc->k == 0 || desc->input == nullptr || desc->weight_codes == nullptr ||
      desc->weight_scales == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8: invalid k or null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->layout != ONECAT_LAYOUT_FP8_BLOCK32 &&
      desc->layout != ONECAT_LAYOUT_FP8_QPN8 &&
      desc->layout != ONECAT_LAYOUT_ROW_MAJOR) {
    onecat::detail::set_last_error("onecat_gemm_fp8: unsupported quant layout");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int block_n = (desc->block_n > 0) ? desc->block_n : 128;
  const int block_k = (desc->block_k > 0) ? desc->block_k : 128;
  const int num_kb = ceil_div(desc->k, block_k);
  const bool is_per_channel = (block_n == 1 && block_k >= desc->k);
  const bool qpn8_scale_ok =
      is_per_channel || ((block_n % 32) == 0 && (block_k % 16) == 0);

  if (desc->layout == ONECAT_LAYOUT_FP8_QPN8) {
    if ((desc->n % 32) != 0 || (desc->k % 16) != 0 || !qpn8_scale_ok) {
      onecat::detail::set_last_error(
          "onecat_gemm_fp8: QPN8 requires n%32==0, k%16==0, and blockwise "
          "(block_n%32==0, block_k%16==0) or per-channel (block_n==1, block_k>=k)");
      return ONECAT_ERR_INVALID_ARG;
    }
  }

  const int target_dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_fp8");
  }
  int dev_id = target_dev;
  if (dev_id < 0) {
    cudaGetDevice(&dev_id);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // SOTA FP8-QPN8 direct HMMA884 fast path (M <= 256, zero dequant-to-HBM!).
  if (desc->layout == ONECAT_LAYOUT_FP8_QPN8 && desc->bias == nullptr &&
      desc->m <= 256 && (desc->n % 32) == 0 &&
      ((desc->k % 64) == 0 || ((desc->k % 32) == 0 && desc->m <= 48)) &&
      qpn8_scale_ok) {
    onecat::sm70::dense_detail::MultiWeightPod mw{};
    mw.codes[0] = desc->weight_codes;
    mw.scales[0] = desc->weight_scales;
    mw.global_scales[0] = 1.0f;
    mw.w_n[0] = desc->n;
    mw.w_end[0] = desc->n;
    mw.num_weights = 1;
    mw.total_n = desc->n;
    mw.block_n = block_n;
    mw.block_k = block_k;
    onecat::sm70::dense_detail::MultiOutPod mo{};
    mo.outs[0] = static_cast<half*>(desc->output);
    mo.out_n[0] = desc->n;
    mo.out_end[0] = desc->n;
    mo.num_outs = 1;
    onecat::sm70::nvfp4_detail::DirectPushMailbox empty_mb{};
    OnecatStatus qst = onecat::sm70::dense_detail::launch_fp8_qpn8_dense(
        static_cast<const half*>(desc->input), nullptr, mw, mo, nullptr,
        nullptr, nullptr, 0, desc->workspace, desc->workspace_bytes, empty_mb,
        0, false, desc->m, desc->n, desc->k, nullptr, cu_stream);
    if (qst != ONECAT_ERR_UNSUPPORTED) {
      return qst;
    }
  }

  // Decode / Small-M fast path (M <= 16, or M <= 24 for per-channel QPN8),
  // or zero-workspace fallback.
  const bool perch_qpn8_direct =
      (desc->layout == ONECAT_LAYOUT_FP8_QPN8 && block_n == 1 && num_kb == 1 &&
       desc->m <= 24);
  if (desc->m <= 16 || perch_qpn8_direct || desc->workspace == nullptr ||
      desc->workspace_bytes == 0) {
    return launch_fp8_direct_kernel(desc, block_n, block_k, num_kb, cu_stream);
  }

  // Prefill fast path (M > 16):
  //   - QPN8 + 16B-aligned workspace: transposed [K, cur] dequant + per-device
  //     cached cuBLASLt(OP_N, OP_N, FP32-accum) (~108 TFLOPS Volta s884gemm,
  //     balanced chunking, zero cold autotune spike).
  //   - Blockwise / unaligned fallback: [cur, K] dequant + the FP32-accumulating
  //     cuBLASLt GEMM shared with onecat_gemm_fp16 (never an FP16 split-K
  //     reduction; no way back to cublasGemmEx, which may pick one). Full
  //     chunks are multiples of 8 columns, so that a weight whose N is one
  //     never gives the GEMM a ragged chunk width.
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const int n_align = (desc->layout == ONECAT_LAYOUT_FP8_QPN8) ? 32 : 8;
  const size_t bytes_per_row = static_cast<size_t>(k) * sizeof(half);
  size_t chunk_n = desc->workspace_bytes / bytes_per_row;
  chunk_n =
      (chunk_n / static_cast<size_t>(n_align)) * static_cast<size_t>(n_align);
  if (chunk_n == 0) {
    return launch_fp8_direct_kernel(desc, block_n, block_k, num_kb, cu_stream);
  }
  if (chunk_n > static_cast<size_t>(n)) {
    chunk_n = static_cast<size_t>(n);
  } else if (chunk_n < static_cast<size_t>(n)) {
    const size_t n_chunks = ceil_div<size_t>(static_cast<size_t>(n), chunk_n);
    const size_t bal = align_up_size(
        ceil_div<size_t>(static_cast<size_t>(n), n_chunks),
        static_cast<size_t>(n_align));
    if (bal <= chunk_n) {
      chunk_n = bal;
    }
  }

  auto* w_buf = static_cast<half*>(desc->workspace);
  auto* out_ptr = static_cast<half*>(desc->output);
  const auto* codes = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* scales = static_cast<const float*>(desc->weight_scales);
  const bool use_lt_nn = (desc->layout == ONECAT_LAYOUT_FP8_QPN8) &&
                         ((reinterpret_cast<uintptr_t>(w_buf) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(codes) & 15u) == 0u);

  cublasHandle_t cublas = nullptr;
  OnecatStatus st = ONECAT_OK;
  if (!use_lt_nn) {
    cublas = onecat::detail::unwrap_cublas(sess);
    st = check_cublas(cublasSetStream(cublas, cu_stream),
                      "onecat_gemm_fp8 cublasSetStream");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  const bool can_vec8 = ((k & 7) == 0) && ((block_k & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(codes) & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(w_buf) & 15u) == 0u);

  for (int n0 = 0; n0 < n; n0 += static_cast<int>(chunk_n)) {
    const int cur = std::min<int>(static_cast<int>(chunk_n), n - n0);
    const int threads = 256;
    if (use_lt_nn) {
      const int groups_k16 = k >> 4;
      const int gx = ceil_div(cur >> 5, 4);
      const int gy4 = ceil_div(groups_k16, 4);
      if (gx * gy4 >= 480) {
        const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy4),
                        1u);
        fp8_qpn8_dequant_kn_slice_kernel<4><<<grid, 128, 0, cu_stream>>>(
            reinterpret_cast<const uint4*>(codes), scales, w_buf, n0, cur, cur,
            k, block_n, block_k, num_kb);
      } else {
        const dim3 grid(static_cast<unsigned>(gx),
                        static_cast<unsigned>(ceil_div(groups_k16, 2)), 1u);
        fp8_qpn8_dequant_kn_slice_kernel<2><<<grid, 128, 0, cu_stream>>>(
            reinterpret_cast<const uint4*>(codes), scales, w_buf, n0, cur, cur,
            k, block_n, block_k, num_kb);
      }
      st = check_kernel_launch("fp8_qpn8_dequant_kn_slice_kernel");
      if (st != ONECAT_OK) {
        return st;
      }
      // Row-major out[:, n0:n0+cur] = input[m, k] @ w_buf[k, cur].
      // Col-major: out^T[cur, m] = w_buf^T[cur, k] * input^T[k, m] (OP_N, OP_N).
      st = cublaslt_nn_f16_f32acc(
          sess, dev_id, cur, m, k, 1.0f, w_buf, cur,
          static_cast<const half*>(desc->input), k, out_ptr + n0, n, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
    } else {
      if (desc->layout == ONECAT_LAYOUT_FP8_QPN8) {
        const int groups_k16 = k >> 4;
        const int n_tiles = ceil_div(cur, 32);
        const dim3 grid(static_cast<unsigned>(ceil_div(groups_k16, 4)),
                        static_cast<unsigned>(n_tiles), 1u);
        fp8_qpn8_dequant_slice_kernel<<<grid, 128, 0, cu_stream>>>(
            reinterpret_cast<const uint4*>(codes), scales, w_buf, n0, cur, k,
            block_n, block_k, num_kb);
        st = check_kernel_launch("fp8_qpn8_dequant_slice_kernel");
      } else if (can_vec8) {
        const int k_vec = k >> 3;
        const dim3 grid(static_cast<unsigned>(ceil_div(k_vec, threads)),
                        static_cast<unsigned>(std::min<int>(cur, 65535)), 1u);
        fp8_block_dequant_vec8_slice_kernel<<<grid, threads, 0, cu_stream>>>(
            codes, scales, w_buf, n0, cur, k, block_n, block_k, num_kb);
        st = check_kernel_launch("fp8_block_dequant_vec8_slice_kernel");
      } else {
        const size_t total = static_cast<size_t>(cur) * k;
        const int blocks = static_cast<int>(
            std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
        fp8_block_dequant_scalar_slice_kernel<<<blocks, threads, 0, cu_stream>>>(
            codes, scales, w_buf, n0, cur, k, block_n, block_k, num_kb);
        st = check_kernel_launch("fp8_block_dequant_scalar_slice_kernel");
      }
      if (st != ONECAT_OK) {
        return st;
      }

      // Row-major out[:, n0:n0+cur] = input[m, k] @ w_buf[cur, k]^T. Plain
      // cublasGemmEx reduced the partial sums of a split-K in FP16 here for a
      // narrow chunk and a long K (test_fp8_block_prefill_accuracy).
      st = gemm_fp16_tn_fp32acc(sess, cublas, dev_id, m, cur, k, 1.0f, 0.0f,
                                desc->input, w_buf, out_ptr + n0, n, false,
                                false, "onecat_gemm_fp8 prefill", cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
    }

    if (desc->bias != nullptr) {
      const size_t total = static_cast<size_t>(m) * cur;
      const int blocks = static_cast<int>(
          std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
      fp8_add_bias_slice_kernel<<<blocks, threads, 0, cu_stream>>>(
          out_ptr, static_cast<const half*>(desc->bias), m, n, n0, cur);
      st = check_kernel_launch("fp8_add_bias_slice_kernel");
      if (st != ONECAT_OK) {
        return st;
      }
    }
  }

  return ONECAT_OK;
}

namespace onecat::sm70::fp8_detail {

// Direct-strided 2-group FP8-QPN8 prefill (`ldc = desc->n`, zero concat2!):
// input is `[2, M, K]` FP16, weights are contiguous `[2, N/2, K]` FP8-QPN8,
// and group `g` writes directly into `output[:, g*half_n .. (g+1)*half_n)`.
OnecatStatus launch_fp8_qpn8_grouped2_prefill_sm70(
    OnecatSession sess, const OnecatGemmFp8Desc* desc, OnecatStream stream) {
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const int half_n = n >> 1;
  const int block_n = (desc->block_n > 0) ? desc->block_n : 128;
  const int block_k = (desc->block_k > 0) ? desc->block_k : 128;
  const int num_kb = ceil_div(k, block_k);
  const bool is_per_channel = (block_n == 1 && block_k >= k);
  if (desc->layout != ONECAT_LAYOUT_FP8_QPN8 || desc->bias != nullptr ||
      (n % 64) != 0 || (k % 16) != 0 ||
      (!is_per_channel &&
       ((block_n % 32) != 0 || (half_n % block_n) != 0 ||
        (block_k % 16) != 0))) {
    onecat::detail::set_last_error(
        "launch_fp8_qpn8_grouped2_prefill_sm70: unsupported layout/alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t bytes_per_row = static_cast<size_t>(k) * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < bytes_per_row * 32u) {
    onecat::detail::set_last_error(
        "launch_fp8_qpn8_grouped2_prefill_sm70: workspace too small");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int target_dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "launch_fp8_qpn8_grouped2_prefill_sm70");
  }
  int dev_id = target_dev;
  if (dev_id < 0) {
    cudaGetDevice(&dev_id);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  size_t chunk_n = (desc->workspace_bytes / bytes_per_row / 32u) * 32u;
  if (chunk_n > static_cast<size_t>(half_n)) {
    chunk_n = static_cast<size_t>(half_n);
  } else if (chunk_n < static_cast<size_t>(half_n)) {
    const size_t n_chunks = ceil_div<size_t>(static_cast<size_t>(half_n), chunk_n);
    const size_t bal = align_up_size(
        ceil_div<size_t>(static_cast<size_t>(half_n), n_chunks), 32u);
    if (bal <= chunk_n) {
      chunk_n = bal;
    }
  }

  auto* w_buf = static_cast<half*>(desc->workspace);
  const auto* in_base = static_cast<const half*>(desc->input);
  auto* out_base = static_cast<half*>(desc->output);
  const auto* codes_base = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* scales_base = static_cast<const float*>(desc->weight_scales);
  const size_t w_grp_bytes = static_cast<size_t>(half_n) * k;
  const size_t s_grp_elems =
      static_cast<size_t>(ceil_div(half_n, block_n)) * num_kb;
  const bool use_lt_nn = ((reinterpret_cast<uintptr_t>(w_buf) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(codes_base) & 15u) == 0u);

  cublasHandle_t cublas = nullptr;
  OnecatStatus st = ONECAT_OK;
  if (!use_lt_nn) {
    cublas = onecat::detail::unwrap_cublas(sess);
    st = check_cublas(cublasSetStream(cublas, cu_stream),
                      "grouped2_prefill cublasSetStream");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  for (int g = 0; g < 2; ++g) {
    const half* in_g = in_base + static_cast<size_t>(g) * m * k;
    const uint8_t* codes_g = codes_base + static_cast<size_t>(g) * w_grp_bytes;
    const float* scales_g = scales_base + static_cast<size_t>(g) * s_grp_elems;
    half* out_g = out_base + static_cast<size_t>(g) * half_n;

    for (int n0 = 0; n0 < half_n; n0 += static_cast<int>(chunk_n)) {
      const int cur = std::min<int>(static_cast<int>(chunk_n), half_n - n0);
      const int groups_k16 = k >> 4;
      if (use_lt_nn) {
        const int gx = ceil_div(cur >> 5, 4);
        const int gy4 = ceil_div(groups_k16, 4);
        if (gx * gy4 >= 480) {
          const dim3 grid(static_cast<unsigned>(gx),
                          static_cast<unsigned>(gy4), 1u);
          fp8_qpn8_dequant_kn_slice_kernel<4><<<grid, 128, 0, cu_stream>>>(
              reinterpret_cast<const uint4*>(codes_g), scales_g, w_buf, n0, cur,
              cur, k, block_n, block_k, num_kb);
        } else {
          const dim3 grid(static_cast<unsigned>(gx),
                          static_cast<unsigned>(ceil_div(groups_k16, 2)), 1u);
          fp8_qpn8_dequant_kn_slice_kernel<2><<<grid, 128, 0, cu_stream>>>(
              reinterpret_cast<const uint4*>(codes_g), scales_g, w_buf, n0, cur,
              cur, k, block_n, block_k, num_kb);
        }
        st = check_kernel_launch("fp8_qpn8_dequant_kn_slice_kernel(grouped2)");
        if (st != ONECAT_OK) {
          return st;
        }
        // Direct-strided store into `out_base[:, g*half_n + n0 : +cur]` (`ldc = n`).
        st = cublaslt_nn_f16_f32acc(sess, dev_id, cur, m, k, 1.0f, w_buf, cur,
                                    in_g, k, out_g + n0, n, cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
      } else {
        const dim3 grid(static_cast<unsigned>(ceil_div(groups_k16, 4)),
                        static_cast<unsigned>(ceil_div(cur, 32)), 1u);
        fp8_qpn8_dequant_slice_kernel<<<grid, 128, 0, cu_stream>>>(
            reinterpret_cast<const uint4*>(codes_g), scales_g, w_buf, n0, cur,
            k, block_n, block_k, num_kb);
        st = check_kernel_launch("fp8_qpn8_dequant_slice_kernel(grouped2)");
        if (st != ONECAT_OK) {
          return st;
        }
        st = gemm_fp16_tn_fp32acc(sess, cublas, dev_id, m, cur, k, 1.0f, 0.0f,
                                  in_g, w_buf, out_g + n0, n, false, false,
                                  "onecat_gemm_fp8_grouped2 prefill",
                                  cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
      }
    }
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::fp8_detail
