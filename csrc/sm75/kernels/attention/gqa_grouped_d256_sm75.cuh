// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Staging, block-table lookup and online softmax of the head_dim 256 grouped
// decode kernel (gqa_grouped_d256_sm75.cu).
#pragma once

#include "kernels/attention/gqa_grouped_common_sm75.cuh"

#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace onecat::sm75::gqa_d256 {

// Slot of a key's K and V scale: the order in which the softmax reads them.
__device__ __forceinline__ int32_t hm_scale_pack_idx(int32_t tok) {
  return (tok & 24) | ((tok & 2) << 1) | ((tok & 4) >> 1) | (tok & 1);
}

// Exact 2-instruction biased-u8 -> FP16x2 conversion (0 ULP error for all
// 256 int8 values in [-128, 127]):
//   u = uint8_t(int8_t(v)) ^ 0x80 == v + 128 in [0, 255]
//   0x6400 | u == IEEE-754 binary16(1024 + u) == 1152.0 + v (exact, ULP = 1.0)
//   __hsub2(biased, 0x64806480u) == (1152.0 + v) - 1152.0 == v (bit-exact).
__device__ __forceinline__ uint32_t
hm_i8_biased_u8x2_to_half2(uint32_t w_biased, uint32_t sel) {
  const uint32_t biased = __byte_perm(w_biased, 0x64646464u, sel);
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// ============================================================================
// 256-thread KV load into registers (FP16 values or INT8 / FP8 bytes)
// ============================================================================

struct HmFp16KvBuf {
  uint4 r0, r1, r2, r3;

  __device__ __forceinline__ void load(const void* base, int64_t row_off,
                                       int32_t ld_sub, bool valid) {
    if (!valid) {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      r2 = make_uint4(0u, 0u, 0u, 0u);
      r3 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const __half* p =
        static_cast<const __half*>(base) + row_off + (ld_sub << 3);
    r0 = __ldcs(reinterpret_cast<const uint4*>(p));
    r1 = __ldcs(reinterpret_cast<const uint4*>(p + 64));
    r2 = __ldcs(reinterpret_cast<const uint4*>(p + 128));
    r3 = __ldcs(reinterpret_cast<const uint4*>(p + 192));
  }
};

template <OnecatKvCodec kCodec>
struct HmByteKvBuf {
  static_assert(kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
                kCodec == ONECAT_KV_FP8_E4M3);
  uint4 r0, r1;

  __device__ __forceinline__ void load(const void* base, int64_t row_off,
                                       int32_t ld_sub, bool valid) {
    if (!valid) {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const uint8_t* p =
        static_cast<const uint8_t*>(base) + row_off + (ld_sub << 4);
    r0 = __ldcs(reinterpret_cast<const uint4*>(p));
    r1 = __ldcs(reinterpret_cast<const uint4*>(p + 128));
  }
};

struct HmScaleSmem {
  alignas(16) float k_scales[2][32];
  alignas(16) float v_scales[2][32];
};

// ============================================================================
// Shared 256-Thread Block-Table Resolver + Deferred Scale Commit
// ============================================================================

template <OnecatKvCodec kCodec, bool kBlk16Aligned, typename SmemT>
__device__ __forceinline__ void hm_resolve_tile_issue(
    SmemT& smem, const int32_t* __restrict__ seq_blocks,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    int32_t max_blocks_per_seq, int32_t num_kv_heads, int32_t kv_head,
    int32_t block_size, int32_t block_size_shift, float softmax_scale,
    int32_t kv_lo, int32_t kv_hi, int32_t tid, int32_t lane, int32_t tile_base,
    int32_t meta_slot, bool store_next_sh, bool& out_valid, int64_t& out_sh,
    float& pend_ks, float& pend_vs, bool& deferred) {
  constexpr bool kHasScales = (kCodec != ONECAT_KV_FP16);
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kKScaleMul = (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 1.0f;
  constexpr float kVScaleMul = (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 128.0f;
  using NextShT = std::remove_reference_t<decltype(smem.next_sh[0])>;

  const int32_t ld_tok = tid >> 3;
  const int32_t ld_sub = tid & 7;

  if (kBlk16Aligned || (block_size_shift == 4 && (tile_base & 15) == 0)) {
    const int32_t lblk0 = tile_base >> 4;
    const int32_t pblk0 =
        ((kBlk16Aligned || lblk0 >= 0) && lblk0 < max_blocks_per_seq)
            ? __ldg(seq_blocks + lblk0)
            : -1;
    const int32_t pblk1 =
        ((kBlk16Aligned || lblk0 + 1 >= 0) && lblk0 + 1 < max_blocks_per_seq)
            ? __ldg(seq_blocks + lblk0 + 1)
            : -1;
    const int32_t pblk_ld = (ld_tok < 16) ? pblk0 : pblk1;
    out_valid = (pblk_ld >= 0) && (tile_base + ld_tok >= kv_lo) &&
                (tile_base + ld_tok < kv_hi);
    out_sh = out_valid ? ((static_cast<int64_t>(pblk_ld) * 16 + (ld_tok & 15)) *
                              num_kv_heads +
                          kv_head)
                       : 0;
    if (tid < 32) {
      const int32_t pblk_t = (tid < 16) ? pblk0 : pblk1;
      const bool v_t = (pblk_t >= 0) && (tile_base + tid >= kv_lo) &&
                       (tile_base + tid < kv_hi);
      const int64_t sh_t =
          v_t ? ((static_cast<int64_t>(pblk_t) * 16 + (tid & 15)) *
                     num_kv_heads +
                 kv_head)
              : 0;
      smem.valid[meta_slot][tid] = v_t ? 1u : 0u;
      if (store_next_sh) smem.next_sh[tid] = static_cast<NextShT>(sh_t);
      if constexpr (kHasScales) {
        pend_ks = v_t ? __ldg(k_scales + sh_t) : 0.0f;
        pend_vs = v_t ? __ldg(v_scales + sh_t) : 0.0f;
      }
      if (tid == 0) {
        smem.tile_ok[meta_slot] =
            (pblk0 >= 0 && pblk1 >= 0 && tile_base >= kv_lo &&
             tile_base + 32 <= kv_hi)
                ? 1u
                : 0u;
      }
    }
    deferred = true;
    return;
  }

  if constexpr (!kBlk16Aligned) {
    if (block_size_shift >= 5 &&
        (tile_base & (block_size - 1)) <= (block_size - 32)) {
      const int32_t lblk = tile_base >> block_size_shift;
      const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                               ? __ldg(seq_blocks + lblk)
                               : -1;
      const int32_t boff0 = tile_base & (block_size - 1);
      const int64_t base_sh =
          (pblk >= 0) ? ((static_cast<int64_t>(pblk) * block_size + boff0) *
                             num_kv_heads +
                         kv_head)
                      : 0;
      out_valid = (pblk >= 0) && (tile_base + ld_tok >= kv_lo) &&
                  (tile_base + ld_tok < kv_hi);
      out_sh = out_valid
                   ? (base_sh + static_cast<int64_t>(ld_tok) * num_kv_heads)
                   : 0;
      if (tid < 32) {
        const bool v_t = (pblk >= 0) && (tile_base + tid >= kv_lo) &&
                         (tile_base + tid < kv_hi);
        const int64_t sh_t =
            v_t ? (base_sh + static_cast<int64_t>(tid) * num_kv_heads) : 0;
        smem.valid[meta_slot][tid] = v_t ? 1u : 0u;
        if (store_next_sh) smem.next_sh[tid] = static_cast<NextShT>(sh_t);
        if constexpr (kHasScales) {
          pend_ks = v_t ? __ldg(k_scales + sh_t) : 0.0f;
          pend_vs = v_t ? __ldg(v_scales + sh_t) : 0.0f;
        }
        if (tid == 0) {
          smem.tile_ok[meta_slot] =
              (pblk >= 0 && tile_base >= kv_lo && tile_base + 32 <= kv_hi) ? 1u
                                                                           : 0u;
        }
      }
      deferred = true;
      return;
    }

    bool v_l = false;
    int64_t sh_l = 0;
    if (ld_sub == 0) {
      const int32_t kv_pos = tile_base + ld_tok;
      if (kv_pos >= kv_lo && kv_pos < kv_hi) {
        int32_t lblk = 0, boff = 0;
        kv_pos_to_block_off(kv_pos, block_size, block_size_shift, lblk, boff);
        const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                                 ? __ldg(seq_blocks + lblk)
                                 : -1;
        if (pblk >= 0) {
          v_l = true;
          sh_l =
              (static_cast<int64_t>(pblk) * block_size + boff) * num_kv_heads +
              kv_head;
        }
      }
      smem.valid[meta_slot][ld_tok] = v_l ? 1u : 0u;
      if (store_next_sh) smem.next_sh[ld_tok] = static_cast<NextShT>(sh_l);
      if constexpr (kHasScales) {
        const int32_t dst_i = hm_scale_pack_idx(ld_tok);
        const float k_sc_factor = softmax_scale * kLog2E * kKScaleMul;
        smem.sc.k_scales[meta_slot][dst_i] =
            v_l ? (__ldg(k_scales + sh_l) * k_sc_factor) : 0.0f;
        smem.sc.v_scales[meta_slot][dst_i] =
            v_l ? (__ldg(v_scales + sh_l) * kVScaleMul) : 0.0f;
      }
      if (tid == 0) smem.tile_ok[meta_slot] = 0u;
    }
    const int32_t src_l = lane & 24;
    out_valid = (__shfl_sync(0xFFFFFFFFu, v_l ? 1 : 0, src_l) != 0);
    const uint32_t lo =
        __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sh_l), src_l);
    const uint32_t hi = __shfl_sync(
        0xFFFFFFFFu, static_cast<uint32_t>(static_cast<uint64_t>(sh_l) >> 32),
        src_l);
    out_sh = static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
    deferred = false;
  }
}

template <OnecatKvCodec kCodec, bool kBlk16Aligned, typename SmemT>
__device__ __forceinline__ void hm_commit_scales(SmemT& smem,
                                                 float softmax_scale,
                                                 int32_t tid, int32_t meta_slot,
                                                 float pend_ks, float pend_vs,
                                                 bool deferred) {
  if constexpr (kCodec != ONECAT_KV_FP16) {
    if ((kBlk16Aligned || deferred) && tid < 32) {
      constexpr float kLog2E = 1.44269504088896340736f;
      constexpr float kKScaleMul =
          (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 1.0f;
      constexpr float kVScaleMul =
          (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 128.0f;
      const int32_t dst_i = hm_scale_pack_idx(tid);
      const float k_sc_factor = softmax_scale * kLog2E * kKScaleMul;
      smem.sc.k_scales[meta_slot][dst_i] = pend_ks * k_sc_factor;
      smem.sc.v_scales[meta_slot][dst_i] = pend_vs * kVScaleMul;
    }
  } else {
    (void)smem;
    (void)softmax_scale;
    (void)tid;
    (void)meta_slot;
    (void)pend_ks;
    (void)pend_vs;
    (void)deferred;
  }
}

template <bool kBlk16Aligned, bool kHasScales>
__device__ __forceinline__ bool hm_softmax_4rows(
    float4 d4, float4 ks, float4 vs, bool tile_interior, bool q_act,
    int32_t kv_tile, int32_t sm_c0, int32_t qlo, int32_t qhi,
    const uint8_t* valid_cur, int32_t sm_sub, float& r_max, float& r_sum,
    __half* p_dst_row, int32_t lo_off, float* row_scale_dst) {
  float s0, s1, s4, s5;
  if (tile_interior) {
    s0 = q_act ? (d4.x * ks.x) : -FLT_MAX;
    s1 = q_act ? (d4.y * ks.y) : -FLT_MAX;
    s4 = q_act ? (d4.z * ks.z) : -FLT_MAX;
    s5 = q_act ? (d4.w * ks.w) : -FLT_MAX;
  } else {
    const int32_t p0 = kv_tile + sm_c0;
    if constexpr (kBlk16Aligned) {
      s0 = (q_act && valid_cur[sm_c0 + 0] != 0u && (p0 + 0 < qhi))
               ? (d4.x * ks.x)
               : -FLT_MAX;
      s1 = (q_act && valid_cur[sm_c0 + 1] != 0u && (p0 + 1 < qhi))
               ? (d4.y * ks.y)
               : -FLT_MAX;
      s4 = (q_act && valid_cur[sm_c0 + 4] != 0u && (p0 + 4 < qhi))
               ? (d4.z * ks.z)
               : -FLT_MAX;
      s5 = (q_act && valid_cur[sm_c0 + 5] != 0u && (p0 + 5 < qhi))
               ? (d4.w * ks.w)
               : -FLT_MAX;
    } else {
      s0 = (q_act && valid_cur[sm_c0 + 0] != 0u && (p0 + 0 >= qlo) &&
            (p0 + 0 < qhi))
               ? (d4.x * ks.x)
               : -FLT_MAX;
      s1 = (q_act && valid_cur[sm_c0 + 1] != 0u && (p0 + 1 >= qlo) &&
            (p0 + 1 < qhi))
               ? (d4.y * ks.y)
               : -FLT_MAX;
      s4 = (q_act && valid_cur[sm_c0 + 4] != 0u && (p0 + 4 >= qlo) &&
            (p0 + 4 < qhi))
               ? (d4.z * ks.z)
               : -FLT_MAX;
      s5 = (q_act && valid_cur[sm_c0 + 5] != 0u && (p0 + 5 >= qlo) &&
            (p0 + 5 < qhi))
               ? (d4.w * ks.w)
               : -FLT_MAX;
    }
  }

  float tmax = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
  tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
  tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
  tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));

  const bool hv = (tmax > -1e30f);
  const float old_max = r_max;
  const float old_sum = r_sum;
  const float new_max = hv ? fmaxf(old_max, tmax) : old_max;
  const float alpha =
      (hv && new_max > old_max) ? fast_exp2(old_max - new_max) : 1.0f;

  const float p0 = hv ? fast_exp2(s0 - new_max) : 0.0f;
  const float p1 = hv ? fast_exp2(s1 - new_max) : 0.0f;
  const float p4 = hv ? fast_exp2(s4 - new_max) : 0.0f;
  const float p5 = hv ? fast_exp2(s5 - new_max) : 0.0f;

  float tsum = (p0 + p1) + (p4 + p5);
  tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
  tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
  tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);

  float w0 = p0, w1 = p1, w4 = p4, w5 = p5;
  half2 h01, h45;
  if constexpr (kHasScales) {
    w0 *= vs.x;
    w1 *= vs.y;
    w4 *= vs.z;
    w5 *= vs.w;
  }
  h01 = __floats2half2_rn(w0, w1);
  h45 = __floats2half2_rn(w4, w5);
  const uint32_t u01 = *reinterpret_cast<const uint32_t*>(&h01);
  const uint32_t u45 = *reinterpret_cast<const uint32_t*>(&h45);
  const uint32_t recv =
      __shfl_xor_sync(0xFFFFFFFFu, (sm_sub & 1) ? u01 : u45, 1);
  const uint2 p_u2 =
      (sm_sub & 1) ? make_uint2(recv, u45) : make_uint2(u01, recv);
  *reinterpret_cast<uint2*>(p_dst_row) = p_u2;
  const float2 f01 = __half22float2(h01), f45 = __half22float2(h45);
  const half2 l01 = __floats2half2_rn(w0 - f01.x, w1 - f01.y);
  const half2 l45 = __floats2half2_rn(w4 - f45.x, w5 - f45.y);
  const uint32_t v01 = *reinterpret_cast<const uint32_t*>(&l01);
  const uint32_t v45 = *reinterpret_cast<const uint32_t*>(&l45);
  const uint32_t lrecv =
      __shfl_xor_sync(0xFFFFFFFFu, (sm_sub & 1) ? v01 : v45, 1);
  *reinterpret_cast<uint2*>(p_dst_row + lo_off) =
      (sm_sub & 1) ? make_uint2(lrecv, v45) : make_uint2(v01, lrecv);

  if (hv) {
    r_sum = fmaf(old_sum, alpha, tsum);
    r_max = new_max;
  }
  if (sm_sub == 0) *row_scale_dst = alpha;
  return __any_sync(0xFFFFFFFFu, ((p_u2.x | p_u2.y) & 0x7FFF7FFFu) != 0u);
}

}  // namespace onecat::sm75::gqa_d256
