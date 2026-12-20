// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 GEMM: Fused In-SMEM RMSNorm + FP8-QPN8 HMMA884 (K=1280,
// M<=8, single-out or multi-out e.g. `q_norm -> wq_b (+ idx.wq_b)`).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.
#pragma once

namespace onecat::sm70::dense_detail {

__device__ __forceinline__ MmaAcc8 fp8_qpn8_m8_kslice_smem(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a_smem_ptr, int g_begin, int g_end,
    int groups_per_kb) {
  MmaAcc8 total;
  total.zero();
  if (g_begin >= g_end) return total;
  MmaAcc8 blk;
  blk.zero();

  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;

  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;

#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) {
      next_q = __ldcs(code_ptr);
      code_ptr += 32;
    }
    const uint4 a01 = *reinterpret_cast<const uint4*>(a_smem_ptr);
    const uint4 a23 = *reinterpret_cast<const uint4*>(a_smem_ptr + 8);
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    blk.mma(a01.x, a01.y, pack_h2_u32(w0), pack_h2_u32(w1));
    blk.mma(a01.z, a01.w, pack_h2_u32(w2), pack_h2_u32(w3));
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    blk.mma(a23.x, a23.y, pack_h2_u32(w0), pack_h2_u32(w1));
    blk.mma(a23.z, a23.w, pack_h2_u32(w2), pack_h2_u32(w3));
    a_smem_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;

    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      acc_fma_scale(total, blk, sc);
      blk.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }
  return total;
}

template <bool MultiOut>
__global__ __launch_bounds__(256, 3) void fp8_qpn8_rmsnorm_k1280_m8_sm70_kernel(
    const half* __restrict__ input, const half* __restrict__ norm_w,
    MultiWeightPod mw, MultiOutPod mo, int32_t n_total, int32_t m,
    float norm_eps) {
  __shared__ union {
    __align__(16) half a[8][1280];
    float partials[8][256];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (warp < m) {
    const uint4* const in_row =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(warp) * 1280);
    const uint4* const nw_u4 = reinterpret_cast<const uint4*>(norm_w);
    uint4 x_reg[5];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const uint4 v = __ldg(in_row + lane + i * 32);
      x_reg[i] = v;
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      sq = fmaf(
          f3.y, f3.y,
          fmaf(f3.x, f3.x,
               fmaf(f2.y, f2.y,
                    fmaf(f2.x, f2.x,
                         fmaf(f1.y, f1.y,
                              fmaf(f1.x, f1.x,
                                   fmaf(f0.y, f0.y, fmaf(f0.x, f0.x, sq))))))));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 1280.0f) + norm_eps);
    uint4* const dst_row = reinterpret_cast<uint4*>(&smem.a[warp][0]);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int idx = lane + i * 32;
      const uint4 v = x_reg[i];
      const uint4 w = __ldg(nw_u4 + idx);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w.x));
      const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w.y));
      const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w.z));
      const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w.w));
      const half2 h0 =
          __floats2half2_rn(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y);
      const half2 h1 =
          __floats2half2_rn(f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y);
      const half2 h2 =
          __floats2half2_rn(f2.x * inv_rms * w2.x, f2.y * inv_rms * w2.y);
      const half2 h3 =
          __floats2half2_rn(f3.x * inv_rms * w3.x, f3.y * inv_rms * w3.y);
      dst_row[idx] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                *reinterpret_cast<const uint32_t*>(&h1),
                                *reinterpret_cast<const uint32_t*>(&h2),
                                *reinterpret_cast<const uint32_t*>(&h3));
    }
  }
  __syncthreads();

  const int out_tile = static_cast<int>(blockIdx.x);
  const int global_col0 = out_tile * 32;
  const ResolvedWeightTile wt = resolve_weight_tile(mw, global_col0);
  if (!wt.valid) return;

  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;
  constexpr int kGroups = 80;
  const int g_begin = warp * 10;
  const int g_end = g_begin + 10;
  const int local_tile = wt.local_row0 >> 5;
  const int bn = (mw.block_n > 0) ? mw.block_n : 128;
  const int bk = (mw.block_k > 0) ? mw.block_k : 128;
  const int groups_per_kb = bk >> 4;
  const int num_kb = (1280 + bk - 1) / bk;
  const int nb = (bn == 128) ? (wt.local_row0 >> 7) : (wt.local_row0 / bn);

  const uint4* const code_ptr =
      reinterpret_cast<const uint4*>(wt.codes) +
      (static_cast<size_t>(local_tile) * kGroups + g_begin) * 32u + lane;
  const float* const scale_row =
      reinterpret_cast<const float*>(wt.scales) +
      static_cast<size_t>(nb) * num_kb;
  const half* const a_ptr = &smem.a[safe_row][g_begin * 16];

  MmaAcc8 total = fp8_qpn8_m8_kslice_smem(code_ptr, scale_row, a_ptr, g_begin,
                                          g_end, groups_per_kb);
  __syncthreads();
  total.store_smem_tile<32>(smem.partials[warp], 0, lane);
  __syncthreads();

  half* dst = mo.outs[0];
  int32_t dst_stride = n_total;
  int32_t dst_col0 = global_col0;
  if constexpr (MultiOut) {
    resolve_out_tile(mo, global_col0, dst, dst_stride, dst_col0);
    if (dst == nullptr) return;
  }
  const int row = tid >> 5;
  if (row < m) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += smem.partials[w][tid];
    dst[static_cast<size_t>(row) * dst_stride + dst_col0 + (tid & 31)] =
        __float2half_rn(sum);
  }
}

// Fused On-The-Fly RMSNorm(K=5120) + FP8-QPN8 HMMA884 (M<=8, TileCols=16):
//   - grid=(total_n/16), 256 thr (8 warps -> 16 sub-warps x 20 K16-groups).
//   - Only 8.2 KiB SMEM (zero 60 KiB activation staging), lmem == 0B!
//   - Eliminates standalone rms_norm_fp16 before DSpark5 ctx_commit 3xWKV
//     while doubling CTA occupancy (48 -> 96 CTAs on V100 80 SMs).
template <bool MultiOut>
__global__ __launch_bounds__(256, 3) void fp8_qpn8_rmsnorm_k5120_m8_sm70_kernel(
    const half* __restrict__ input, const half* __restrict__ norm_w,
    MultiWeightPod mw, MultiOutPod mo, int32_t n_total, int32_t m,
    float norm_eps) {
  constexpr int kK = 5120;
  constexpr int kGroups = kK >> 4;  // 320
  __shared__ float s_inv_rms[8];
  __shared__ float s_partials[16][8 * 16];  // 8,192 B

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (warp < m) {
    const uint4* const in_row =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(warp) * kK);
    float sq = 0.0f;
#pragma unroll 4
    for (int i = 0; i < 20; ++i) {
      const uint4 v = __ldg(in_row + lane + i * 32);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      sq = fmaf(
          f3.y, f3.y,
          fmaf(f3.x, f3.x,
               fmaf(f2.y, f2.y,
                    fmaf(f2.x, f2.x,
                         fmaf(f1.y, f1.y,
                              fmaf(f1.x, f1.x,
                                   fmaf(f0.y, f0.y, fmaf(f0.x, f0.x, sq))))))));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    if (lane == 0) {
      s_inv_rms[warp] = rsqrtf(sq * (1.0f / static_cast<float>(kK)) + norm_eps);
    }
  }
  __syncthreads();

  const int out_tile = static_cast<int>(blockIdx.x);  // 16-col tiles
  const int global_col0 = out_tile * 16;
  const int global_tile_col = global_col0 & ~31;
  const ResolvedWeightTile wt = resolve_weight_tile(mw, global_tile_col);
  if (!wt.valid) return;

  const int qp = (lane >> 2) & 3;
  const int eff_warp = (warp << 1) | (qp >> 1);  // 0..15
  const int mapped_lane =
      (lane & 19) | (((qp & 1) + ((out_tile & 1) << 1)) << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;
  const float inv_rms = s_inv_rms[safe_row];

  const int g_begin = eff_warp * 20;
  const int g_end = g_begin + 20;
  const int local_tile = wt.local_row0 >> 5;
  const int bn = (mw.block_n > 0) ? mw.block_n : 128;
  const int bk = (mw.block_k > 0) ? mw.block_k : 128;
  const int groups_per_kb = bk >> 4;
  const int num_kb = (kK + bk - 1) / bk;
  const int nb = (bn == 128) ? (wt.local_row0 >> 7) : (wt.local_row0 / bn);

  const uint4* code_ptr =
      reinterpret_cast<const uint4*>(wt.codes) +
      (static_cast<size_t>(local_tile) * kGroups + g_begin) * 32u + mapped_lane;
  const float* const scale_row =
      reinterpret_cast<const float*>(wt.scales) +
      static_cast<size_t>(nb) * num_kb;
  const half* a_ptr =
      input + static_cast<size_t>(safe_row) * kK + g_begin * 16;
  const half* nw_ptr = norm_w + g_begin * 16;

  auto scale_u4 = [inv_rms](uint4 xv, uint4 wv) -> uint4 {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    const half2 h0 =
        __floats2half2_rn(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y);
    const half2 h1 =
        __floats2half2_rn(f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y);
    const half2 h2 =
        __floats2half2_rn(f2.x * inv_rms * w2.x, f2.y * inv_rms * w2.y);
    const half2 h3 =
        __floats2half2_rn(f3.x * inv_rms * w3.x, f3.y * inv_rms * w3.y);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
  };

  MmaAcc8 total;
  total.zero();
  MmaAcc8 blk;
  blk.zero();
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;

  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;
#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) {
      next_q = __ldcs(code_ptr);
      code_ptr += 32;
    }
    const uint4 a01 = scale_u4(__ldg(reinterpret_cast<const uint4*>(a_ptr)),
                               __ldg(reinterpret_cast<const uint4*>(nw_ptr)));
    const uint4 a23 =
        scale_u4(__ldg(reinterpret_cast<const uint4*>(a_ptr + 8)),
                 __ldg(reinterpret_cast<const uint4*>(nw_ptr + 8)));
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    blk.mma(a01.x, a01.y, pack_h2_u32(w0), pack_h2_u32(w1));
    blk.mma(a01.z, a01.w, pack_h2_u32(w2), pack_h2_u32(w3));
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    blk.mma(a23.x, a23.y, pack_h2_u32(w0), pack_h2_u32(w1));
    blk.mma(a23.z, a23.w, pack_h2_u32(w2), pack_h2_u32(w3));
    a_ptr += 16;
    nw_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;

    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      acc_fma_scale(total, blk, sc);
      blk.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }

  total.store_smem_tile<16>(s_partials[eff_warp], 0, lane);
  __syncthreads();

  half* dst = mo.outs[0];
  int32_t dst_stride = n_total;
  int32_t dst_col0 = global_col0;
  if constexpr (MultiOut) {
    resolve_out_tile(mo, global_col0, dst, dst_stride, dst_col0);
    if (dst == nullptr) return;
  }
  if (tid < 128) {
    const int row = tid >> 4;
    if (row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) sum += s_partials[w][tid];
      dst[static_cast<size_t>(row) * dst_stride + dst_col0 + (tid & 15)] =
          __float2half_rn(sum);
    }
  }
}

inline OnecatStatus launch_dense_linear_ex_rmsnorm_impl(
    OnecatSession sess, const OnecatDenseLinearExDesc* desc,
    const void* norm_weight_fp16, float norm_eps, OnecatStream stream) {
  if (!desc || !norm_weight_fp16) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex_rmsnorm: null desc or norm_weight");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m <= 0) return ONECAT_OK;
  if (!desc->a_fp16 || !desc->w_codes || !desc->w_scales || !desc->outputs ||
      !desc->w_n_list || !desc->out_n_list || desc->num_weights <= 0 ||
      desc->num_weights > 4 || desc->num_outs <= 0 || desc->num_outs > 4) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex_rmsnorm: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m > 8 || (desc->k != 1280 && desc->k != 5120) ||
      desc->weight_dtype != ONECAT_DTYPE_FP8_E4M3 ||
      desc->layout != ONECAT_LAYOUT_FP8_QPN8 || desc->fuse_silu_mul ||
      desc->block_n <= 0 || (desc->block_n & 31) != 0 || desc->block_k <= 0 ||
      (desc->block_k & 15) != 0 ||
      (((reinterpret_cast<uintptr_t>(desc->a_fp16) |
         reinterpret_cast<uintptr_t>(norm_weight_fp16)) &
        15u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex_rmsnorm: unsupported config");
    return ONECAT_ERR_UNSUPPORTED;
  }
  MultiWeightPod mw{};
  mw.num_weights = desc->num_weights;
  mw.block_n = desc->block_n;
  mw.block_k = desc->block_k;
  int32_t w_acc = 0;
  for (int i = 0; i < desc->num_weights; ++i) {
    if (!desc->w_codes[i] || !desc->w_scales[i] || desc->w_n_list[i] <= 0 ||
        (desc->w_n_list[i] & 31) != 0) {
      onecat::detail::set_last_error(
          "onecat_dense_linear_ex_rmsnorm: invalid weight");
      return ONECAT_ERR_INVALID_ARG;
    }
    mw.codes[i] = desc->w_codes[i];
    mw.scales[i] = desc->w_scales[i];
    mw.w_n[i] = desc->w_n_list[i];
    w_acc += desc->w_n_list[i];
    mw.w_end[i] = w_acc;
  }
  mw.total_n = w_acc;
  MultiOutPod mo{};
  mo.num_outs = desc->num_outs;
  int32_t o_acc = 0;
  for (int i = 0; i < desc->num_outs; ++i) {
    if (!desc->outputs[i] || desc->out_n_list[i] <= 0 ||
        (desc->out_n_list[i] & 31) != 0) {
      onecat::detail::set_last_error(
          "onecat_dense_linear_ex_rmsnorm: invalid output");
      return ONECAT_ERR_INVALID_ARG;
    }
    mo.outs[i] = static_cast<half*>(desc->outputs[i]);
    mo.out_n[i] = desc->out_n_list[i];
    o_acc += desc->out_n_list[i];
    mo.out_end[i] = o_acc;
  }
  if (w_acc != o_acc) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex_rmsnorm: weight/output N mismatch");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_dense_linear_ex_rmsnorm");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->k == 5120) {
    const unsigned gx16 = static_cast<unsigned>(w_acc >> 4);
    if (desc->num_outs > 1) {
      fp8_qpn8_rmsnorm_k5120_m8_sm70_kernel<true><<<gx16, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a_fp16),
          static_cast<const half*>(norm_weight_fp16), mw, mo, w_acc, desc->m,
          norm_eps);
    } else {
      fp8_qpn8_rmsnorm_k5120_m8_sm70_kernel<false><<<gx16, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a_fp16),
          static_cast<const half*>(norm_weight_fp16), mw, mo, w_acc, desc->m,
          norm_eps);
    }
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_dense_linear_ex_rmsnorm(k5120)");
  }
  const unsigned gx = static_cast<unsigned>(w_acc >> 5);
  if (desc->num_outs > 1) {
    fp8_qpn8_rmsnorm_k1280_m8_sm70_kernel<true><<<gx, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->a_fp16),
        static_cast<const half*>(norm_weight_fp16), mw, mo, w_acc, desc->m,
        norm_eps);
  } else {
    fp8_qpn8_rmsnorm_k1280_m8_sm70_kernel<false><<<gx, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->a_fp16),
        static_cast<const half*>(norm_weight_fp16), mw, mo, w_acc, desc->m,
        norm_eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_dense_linear_ex_rmsnorm");
}

}  // namespace onecat::sm70::dense_detail
