// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Marlin-Grade 4-Stage cp.async + Interleaved PRMT
// + Warp-Private ldmatrix.x4 NVFP4 QPN2 TensorCore Engine (M = 2..64):
//   - 4-stage circular cp.async.cg pipeline with running GMEM pointers,
//     pinned SMEM byte addresses, and compile-time 4x stage unroll
//   - Interleaved 2-ks (and Gate/Up) compute schedule: overlaps next dequant
//     with current ldmatrix.x4 & MMA (cuts short_scoreboard & MIO throttle!)
//   - 128-thread (4-warp) CTA layout:
//       * kBN=64 (M<=32): 2 N-tiles x 2 K-halves (4 warps), 2x A reuse!
//       * kBN=32 (M=33..64 or odd N/32): FUSE_SILU splits 2 Gate + 2 Up warps
//         so lmem == 0B even at M=64; non-fused uses 4 K-warps.
//   - Zero-bank-conflict warp-private 1 KiB SMEM transpose -> ldmatrix.x4 ->
//     full 312 TF Ampere mma.m16n8k16.f32.f16.f16.f32
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

static __device__ __forceinline__ void cp_async16_cg_u32(uint32_t dst_smem,
                                                         const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(dst_smem), "l"(gmem_ptr)
               : "memory");
#else
  (void)dst_smem; (void)gmem_ptr;
#endif
}

static __device__ __forceinline__ void cp_async16_cg_zfill_u32(
    uint32_t dst_smem, const void* gmem_ptr, int src_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(dst_smem), "l"(gmem_ptr), "r"(src_size)
               : "memory");
#else
  (void)dst_smem; (void)gmem_ptr; (void)src_size;
#endif
}

static __device__ __forceinline__ void sts_u4_u32(uint32_t smem_addr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "r"(smem_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  (void)smem_addr; (void)v;
#endif
}

static __device__ __forceinline__ uint2 lds_u2_u32(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y)
               : "r"(smem_addr));
  return v;
#else
  (void)smem_addr;
  return make_uint2(0u, 0u);
#endif
}

static __device__ __forceinline__ uint32_t lds_u8_u32(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(smem_addr));
  return v;
#else
  (void)smem_addr;
  return 0u;
#endif
}

static __device__ __forceinline__ uint32_t pin_reg_u32(uint32_t x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("" : "+r"(x));
#endif
  return x;
}

template <int kBM, int kBN, bool FUSE_SILU, bool WRITE_K16 = false,
          bool SPLIT_K = false>
__global__ __launch_bounds__(128, (kBM <= 16) ? 4 : ((kBM <= 32) ? 3 : 2))
void nvfp4_qpn2_marlin_prmt_sm80_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16,
    float* __restrict__ partial, int m_actual, int n_out, int k, int split_k) {
  static_assert(kBM == 8 || kBM == 16 || kBM == 32 || kBM == 48 || kBM == 64);
  static_assert(kBN == 32 || kBN == 64);
  static_assert(!(kBM >= 48 && kBN == 64), "kBM>=48 uses kBN=32");
  constexpr int kTiles32 = kBN / 32;
  constexpr int kMb = (kBM >= 16) ? (kBM / 16) : 1;
  constexpr int kStages = (kBM >= 48) ? 3 : 4;
  constexpr int kPrime = (kStages == 4) ? 2 : 1;
  constexpr bool kSplitGateUpWarps = (kTiles32 == 1) && FUSE_SILU;
  constexpr bool kDualAcc = FUSE_SILU && !kSplitGateUpWarps;

  struct PipeSmem {
    uint4 s_A[kStages][kBM * 8];
    uint4 s_Cg[kStages][kTiles32][4][16];
    uint8_t s_Sg[kStages][kTiles32][4][32];
    uint4 s_Cu[FUSE_SILU ? kStages : 1][FUSE_SILU ? kTiles32 : 1]
              [FUSE_SILU ? 4 : 1][FUSE_SILU ? 16 : 1];
    uint8_t s_Su[FUSE_SILU ? kStages : 1][FUSE_SILU ? kTiles32 : 1]
                [FUSE_SILU ? 4 : 1][FUSE_SILU ? 32 : 1];
    uint4 s_B[4][2][32];  // 4 KiB warp-private transpose buffer
  };
  union SharedBuf {
    PipeSmem p;
    float red[4][8][34];  // Padded to 34 floats for zero bank conflicts
  };
  __shared__ __align__(16) SharedBuf smem;

  const int tile_bn = static_cast<int>(blockIdx.x);
  const int tile32_base = tile_bn * kTiles32;
  const int kz = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  const int groups = k >> 4;
  const int g64_cnt = k >> 6;
  const int g64_per = SPLIT_K ? ((g64_cnt + split_k - 1) / split_k) : g64_cnt;
  const int g64_beg = SPLIT_K ? (kz * g64_per) : 0;
  const int g64_end = SPLIT_K ? min(g64_cnt, g64_beg + g64_per) : g64_cnt;
  const int num_iters = g64_end - g64_beg;
  if (num_iters <= 0) return;

  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* const c_tile0 =
      w_codes + static_cast<size_t>(tile32_base) * tile_stride;
  const uint8_t* const s_tile0 =
      w_scales + static_cast<size_t>(tile32_base) * tile_stride;

  // ---- Precompute & pin ALL loop-invariant SMEM byte addresses ONCE! ----
  const int col_st = qpn2_col_from_lane(lane);
  const int slot_st = col_st ^ ((col_st & 8) >> 1);
  const int ld_kh = (lane >> 3) & 1;
  const int ld_col0 = ((lane >> 4) * 8) + (lane & 7);
  const int ld_col1 = 16 + ld_col0;
  const int ld_slot0 = ld_col0 ^ ((ld_col0 & 8) >> 1);
  const int ld_slot1 = ld_col1 ^ ((ld_col1 & 8) >> 1);
  const uint32_t sb_st0 =
      pin_reg_u32(onecat::sm80::smem_u32_addr(&smem.p.s_B[warp][0][slot_st]));
  const uint32_t b_addr0 =
      pin_reg_u32(onecat::sm80::smem_u32_addr(&smem.p.s_B[warp][ld_kh][ld_slot0]));
  const uint32_t b_addr1 =
      pin_reg_u32(onecat::sm80::smem_u32_addr(&smem.p.s_B[warp][ld_kh][ld_slot1]));

  constexpr uint32_t kStageBytesA = sizeof(smem.p.s_A[0]);
  constexpr uint32_t kStageBytesC = sizeof(smem.p.s_Cg[0]);
  constexpr uint32_t kStageBytesS = sizeof(smem.p.s_Sg[0]);
  constexpr uint32_t kMbBytesA = 16u * 8u * sizeof(uint4);

  const int w_th = (kTiles32 == 2) ? (warp >> 1) : 0;
  const int w_ks0 =
      (kTiles32 == 2 || kSplitGateUpWarps) ? ((warp & 1) * 2) : warp;
  const uint32_t cg_rd0 = pin_reg_u32(
      onecat::sm80::smem_u32_addr(
          (kSplitGateUpWarps && warp >= 2) ? &smem.p.s_Cu[0][0][w_ks0][0]
                                           : &smem.p.s_Cg[0][w_th][w_ks0][0]) +
      static_cast<uint32_t>(lane * 8));
  const uint32_t sg_rd0 = pin_reg_u32(onecat::sm80::smem_u32_addr(
      (kSplitGateUpWarps && warp >= 2) ? &smem.p.s_Su[0][0][w_ks0][lane]
                                       : &smem.p.s_Sg[0][w_th][w_ks0][lane]));
  const uint32_t cu_rd0 =
      kDualAcc
          ? pin_reg_u32(
                onecat::sm80::smem_u32_addr(&smem.p.s_Cu[0][w_th][w_ks0][0]) +
                static_cast<uint32_t>(lane * 8))
          : 0u;
  const uint32_t su_rd0 =
      kDualAcc
          ? pin_reg_u32(
                onecat::sm80::smem_u32_addr(&smem.p.s_Su[0][w_th][w_ks0][lane]))
          : 0u;

  const int ld_r_loc = (kBM == 8) ? (lane & 7) : (lane & 15);
  const int ld_c8_hi = (lane >> 4) & 1;
  const int ld_row_swz = ld_r_loc & 7;
  const uint32_t a_rd0 = pin_reg_u32(onecat::sm80::smem_u32_addr(
      &smem.p.s_A[0][ld_r_loc * 8 + ((w_ks0 * 2 + ld_c8_hi) ^ ld_row_swz)]));
  const uint32_t a_rd1 = pin_reg_u32(onecat::sm80::smem_u32_addr(
      &smem.p.s_A[0]
                 [ld_r_loc * 8 + (((w_ks0 + 1) * 2 + ld_c8_hi) ^ ld_row_swz)]));

  // ---- Precompute running GMEM pointers + SMEM write bases ONCE! ----
  constexpr int kAVecs = kBM * 8;
  constexpr int kAIters = (kAVecs + 127) / 128;
  const half* ga_ptr[kAIters];
  uint32_t sa_wr0[kAIters];
  int a_src_sz[kAIters];
#pragma unroll
  for (int ai = 0; ai < kAIters; ++ai) {
    const int v = tid + ai * 128;
    const int r = v >> 3;
    const int c8 = v & 7;
    const int swz_c8 = c8 ^ (r & 7);
    const bool ok = (v < kAVecs) && (r < m_actual);
    a_src_sz[ai] = ok ? 16 : 0;
    ga_ptr[ai] =
        ok ? (a_fp16 + static_cast<size_t>(r) * k +
              static_cast<size_t>(g64_beg) * 64u + c8 * 8)
           : a_fp16;
    sa_wr0[ai] =
        (v < kAVecs)
            ? pin_reg_u32(
                  onecat::sm80::smem_u32_addr(&smem.p.s_A[0][r * 8 + swz_c8]))
            : 0u;
  }

  const size_t goff0 = static_cast<size_t>(g64_beg) * 128u;
  const uint4* gcg_ptr = nullptr;
  const uint4* gcu_ptr = nullptr;
  const uint4* gsg_ptr = nullptr;
  const uint4* gsu_ptr = nullptr;
  uint32_t scg_wr0 = 0u, scu_wr0 = 0u, ssg_wr0 = 0u, ssu_wr0 = 0u;
  bool do_cg = false, do_sg = false;

  if constexpr (kTiles32 == 2) {
    const int th = tid >> 6;
    const int u = tid & 63;
    do_cg = true;
    gcg_ptr = reinterpret_cast<const uint4*>(
                  c_tile0 + static_cast<size_t>(th) * tile_stride + goff0) +
              u;
    scg_wr0 = pin_reg_u32(
        onecat::sm80::smem_u32_addr(&smem.p.s_Cg[0][th][0][0]) +
        static_cast<uint32_t>(u * 16));
    if constexpr (FUSE_SILU) {
      gcu_ptr = reinterpret_cast<const uint4*>(
                    c_tile0 + up_tile_off +
                    static_cast<size_t>(th) * tile_stride + goff0) +
                u;
      scu_wr0 = pin_reg_u32(
          onecat::sm80::smem_u32_addr(&smem.p.s_Cu[0][th][0][0]) +
          static_cast<uint32_t>(u * 16));
    }
    if (tid < 16) {
      do_sg = true;
      const int sth = tid >> 3;
      const int su = tid & 7;
      gsg_ptr = reinterpret_cast<const uint4*>(
                    s_tile0 + static_cast<size_t>(sth) * tile_stride + goff0) +
                su;
      ssg_wr0 = pin_reg_u32(
          onecat::sm80::smem_u32_addr(&smem.p.s_Sg[0][sth][0][0]) +
          static_cast<uint32_t>(su * 16));
      if constexpr (FUSE_SILU) {
        gsu_ptr = reinterpret_cast<const uint4*>(
                      s_tile0 + up_tile_off +
                      static_cast<size_t>(sth) * tile_stride + goff0) +
                  su;
        ssu_wr0 = pin_reg_u32(
            onecat::sm80::smem_u32_addr(&smem.p.s_Su[0][sth][0][0]) +
            static_cast<uint32_t>(su * 16));
      }
    }
  } else if constexpr (FUSE_SILU) {
    const int is_up = tid >> 6;
    const int u = tid & 63;
    do_cg = true;
    gcg_ptr = reinterpret_cast<const uint4*>(
                  c_tile0 + (is_up ? up_tile_off : 0u) + goff0) +
              u;
    scg_wr0 = pin_reg_u32(
        onecat::sm80::smem_u32_addr(
            is_up ? &smem.p.s_Cu[0][0][0][0] : &smem.p.s_Cg[0][0][0][0]) +
        static_cast<uint32_t>(u * 16));
    if (tid < 16) {
      do_sg = true;
      const int su_up = tid >> 3;
      const int su = tid & 7;
      gsg_ptr = reinterpret_cast<const uint4*>(
                    s_tile0 + (su_up ? up_tile_off : 0u) + goff0) +
                su;
      ssg_wr0 = pin_reg_u32(
          onecat::sm80::smem_u32_addr(
              su_up ? &smem.p.s_Su[0][0][0][0] : &smem.p.s_Sg[0][0][0][0]) +
          static_cast<uint32_t>(su * 16));
    }
  } else {
    if (tid < 64) {
      do_cg = true;
      gcg_ptr = reinterpret_cast<const uint4*>(c_tile0 + goff0) + tid;
      scg_wr0 = pin_reg_u32(
          onecat::sm80::smem_u32_addr(&smem.p.s_Cg[0][0][0][0]) +
          static_cast<uint32_t>(tid * 16));
    } else if (tid < 72) {
      do_sg = true;
      const int su = tid - 64;
      gsg_ptr = reinterpret_cast<const uint4*>(s_tile0 + goff0) + su;
      ssg_wr0 = pin_reg_u32(
          onecat::sm80::smem_u32_addr(&smem.p.s_Sg[0][0][0][0]) +
          static_cast<uint32_t>(su * 16));
    }
  }

  auto issue_next = [&](uint32_t st_a_off, uint32_t st_c_off,
                        uint32_t st_s_off) {
#pragma unroll
    for (int ai = 0; ai < kAIters; ++ai) {
      if (kAVecs >= 128 || tid < kAVecs) {
        cp_async16_cg_zfill_u32(sa_wr0[ai] + st_a_off, ga_ptr[ai],
                                a_src_sz[ai]);
        ga_ptr[ai] += 64;
      }
    }
    if (do_cg) {
      cp_async16_cg_u32(scg_wr0 + st_c_off, gcg_ptr);
      gcg_ptr += 64;
      if constexpr (kTiles32 == 2 && FUSE_SILU) {
        cp_async16_cg_u32(scu_wr0 + st_c_off, gcu_ptr);
        gcu_ptr += 64;
      }
    }
    if (do_sg) {
      cp_async16_cg_u32(ssg_wr0 + st_s_off, gsg_ptr);
      gsg_ptr += 8;
      if constexpr (kTiles32 == 2 && FUSE_SILU) {
        cp_async16_cg_u32(ssu_wr0 + st_s_off, gsu_ptr);
        gsu_ptr += 8;
      }
    }
    onecat::sm80::cp_async_commit();
  };

  constexpr int kAccRegs = (kBM >= 16) ? 4 : 2;
  float acc_g[kMb][4][kAccRegs];
  float acc_u[kDualAcc ? kMb : 1][kDualAcc ? 4 : 1][kDualAcc ? kAccRegs : 1];
#pragma unroll
  for (int mb = 0; mb < kMb; ++mb) {
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
      for (int r = 0; r < kAccRegs; ++r) {
        acc_g[mb][nb][r] = 0.f;
        if constexpr (kDualAcc) acc_u[mb][nb][r] = 0.f;
      }
    }
  }

  auto mma_b = [&](float (&acc)[kMb][4][kAccRegs], const uint4 (&qa)[kMb],
                   uint4 b01, uint4 b23) {
#pragma unroll
    for (int mb = 0; mb < kMb; ++mb) {
      if constexpr (kBM >= 16) {
        onecat::sm80::mma_m16n8k16_f16(acc[mb][0][0], acc[mb][0][1],
                                       acc[mb][0][2], acc[mb][0][3], qa[mb].x,
                                       qa[mb].y, qa[mb].z, qa[mb].w, b01.x,
                                       b01.y);
        onecat::sm80::mma_m16n8k16_f16(acc[mb][1][0], acc[mb][1][1],
                                       acc[mb][1][2], acc[mb][1][3], qa[mb].x,
                                       qa[mb].y, qa[mb].z, qa[mb].w, b01.z,
                                       b01.w);
        onecat::sm80::mma_m16n8k16_f16(acc[mb][2][0], acc[mb][2][1],
                                       acc[mb][2][2], acc[mb][2][3], qa[mb].x,
                                       qa[mb].y, qa[mb].z, qa[mb].w, b23.x,
                                       b23.y);
        onecat::sm80::mma_m16n8k16_f16(acc[mb][3][0], acc[mb][3][1],
                                       acc[mb][3][2], acc[mb][3][3], qa[mb].x,
                                       qa[mb].y, qa[mb].z, qa[mb].w, b23.z,
                                       b23.w);
      } else {
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(acc[mb][0][0], acc[mb][0][1], t2, t3,
                                       qa[mb].x, 0u, qa[mb].z, 0u, b01.x,
                                       b01.y);
        t2 = 0.f;
        t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(acc[mb][1][0], acc[mb][1][1], t2, t3,
                                       qa[mb].x, 0u, qa[mb].z, 0u, b01.z,
                                       b01.w);
        t2 = 0.f;
        t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(acc[mb][2][0], acc[mb][2][1], t2, t3,
                                       qa[mb].x, 0u, qa[mb].z, 0u, b23.x,
                                       b23.y);
        t2 = 0.f;
        t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(acc[mb][3][0], acc[mb][3][1], t2, t3,
                                       qa[mb].x, 0u, qa[mb].z, 0u, b23.z,
                                       b23.w);
      }
    }
  };

  // Interleaved schedule: overlaps dequant(next) with ldmatrix.x4(cur) & MMA!
  auto compute_stage = [&](uint32_t st_a_off, uint32_t st_c_off,
                           uint32_t st_s_off) {
    if constexpr (kDualAcc) {
      // 128T kBN=64 FUSE_SILU: interleave Gate & Up within each ks (reuses qa!)
      auto run_gu = [&](uint32_t a_base, uint32_t c_ks_off, uint32_t s_ks_off) {
        const uint2 qg = lds_u2_u32(cg_rd0 + st_c_off + c_ks_off);
        const uint32_t sg = lds_u8_u32(sg_rd0 + st_s_off + s_ks_off);
        const uint2 qu = lds_u2_u32(cu_rd0 + st_c_off + c_ks_off);
        const uint32_t su = lds_u8_u32(su_rd0 + st_s_off + s_ks_off);

        const uint32_t scg_u = fp8_e4m3_to_h2_pow7_fast(sg);
        const half2 scg = *reinterpret_cast<const half2*>(&scg_u);
        sts_u4_u32(sb_st0, dequant_e2m1x8_qpn2_prmt_u4(qg.x, scg));
        sts_u4_u32(sb_st0 + 512u, dequant_e2m1x8_qpn2_prmt_u4(qg.y, scg));
        uint4 qa[kMb];
#pragma unroll
        for (int mb = 0; mb < kMb; ++mb) {
          qa[mb] = onecat::sm80::ldmatrix_x4<false>(
              a_base + st_a_off + static_cast<uint32_t>(mb) * kMbBytesA);
        }
        __syncwarp();
        const uint4 bg01 = onecat::sm80::ldmatrix_x4<false>(b_addr0);
        const uint4 bg23 = onecat::sm80::ldmatrix_x4<false>(b_addr1);

        // Overlap Up dequant WHILE Gate LDSM is in flight!
        const uint32_t scu_u = fp8_e4m3_to_h2_pow7_fast(su);
        const half2 scu = *reinterpret_cast<const half2*>(&scu_u);
        const uint4 wu_lo = dequant_e2m1x8_qpn2_prmt_u4(qu.x, scu);
        const uint4 wu_hi = dequant_e2m1x8_qpn2_prmt_u4(qu.y, scu);

        sts_u4_u32(sb_st0, wu_lo);
        sts_u4_u32(sb_st0 + 512u, wu_hi);
        mma_b(acc_g, qa, bg01, bg23);

        __syncwarp();
        const uint4 bu01 = onecat::sm80::ldmatrix_x4<false>(b_addr0);
        const uint4 bu23 = onecat::sm80::ldmatrix_x4<false>(b_addr1);
        mma_b(acc_u, qa, bu01, bu23);
      };
      run_gu(a_rd0, 0u, 0u);
      run_gu(a_rd1, 256u, 32u);
    } else if constexpr (kTiles32 == 2 || kSplitGateUpWarps) {
      // Interleave ks0 and ks1 (single weight bank per warp)
      const uint2 q0 = lds_u2_u32(cg_rd0 + st_c_off);
      const uint32_t sb0 = lds_u8_u32(sg_rd0 + st_s_off);
      const uint2 q1 = lds_u2_u32(cg_rd0 + st_c_off + 256u);
      const uint32_t sb1 = lds_u8_u32(sg_rd0 + st_s_off + 32u);

      const uint32_t sc0_u = fp8_e4m3_to_h2_pow7_fast(sb0);
      const half2 sc0 = *reinterpret_cast<const half2*>(&sc0_u);
      sts_u4_u32(sb_st0, dequant_e2m1x8_qpn2_prmt_u4(q0.x, sc0));
      sts_u4_u32(sb_st0 + 512u, dequant_e2m1x8_qpn2_prmt_u4(q0.y, sc0));
      uint4 qa0[kMb];
#pragma unroll
      for (int mb = 0; mb < kMb; ++mb) {
        qa0[mb] = onecat::sm80::ldmatrix_x4<false>(
            a_rd0 + st_a_off + static_cast<uint32_t>(mb) * kMbBytesA);
      }
      __syncwarp();
      const uint4 b0_01 = onecat::sm80::ldmatrix_x4<false>(b_addr0);
      const uint4 b0_23 = onecat::sm80::ldmatrix_x4<false>(b_addr1);

      const uint32_t sc1_u = fp8_e4m3_to_h2_pow7_fast(sb1);
      const half2 sc1 = *reinterpret_cast<const half2*>(&sc1_u);
      const uint4 w1_lo = dequant_e2m1x8_qpn2_prmt_u4(q1.x, sc1);
      const uint4 w1_hi = dequant_e2m1x8_qpn2_prmt_u4(q1.y, sc1);

      sts_u4_u32(sb_st0, w1_lo);
      sts_u4_u32(sb_st0 + 512u, w1_hi);
      mma_b(acc_g, qa0, b0_01, b0_23);

      uint4 qa1[kMb];
#pragma unroll
      for (int mb = 0; mb < kMb; ++mb) {
        qa1[mb] = onecat::sm80::ldmatrix_x4<false>(
            a_rd1 + st_a_off + static_cast<uint32_t>(mb) * kMbBytesA);
      }
      __syncwarp();
      const uint4 b1_01 = onecat::sm80::ldmatrix_x4<false>(b_addr0);
      const uint4 b1_23 = onecat::sm80::ldmatrix_x4<false>(b_addr1);
      mma_b(acc_g, qa1, b1_01, b1_23);
    } else {
      const uint2 q0 = lds_u2_u32(cg_rd0 + st_c_off);
      const uint32_t sb0 = lds_u8_u32(sg_rd0 + st_s_off);
      uint4 qa0[kMb];
#pragma unroll
      for (int mb = 0; mb < kMb; ++mb) {
        qa0[mb] = onecat::sm80::ldmatrix_x4<false>(
            a_rd0 + st_a_off + static_cast<uint32_t>(mb) * kMbBytesA);
      }
      const uint32_t sc0_u = fp8_e4m3_to_h2_pow7_fast(sb0);
      const half2 sc0 = *reinterpret_cast<const half2*>(&sc0_u);
      sts_u4_u32(sb_st0, dequant_e2m1x8_qpn2_prmt_u4(q0.x, sc0));
      sts_u4_u32(sb_st0 + 512u, dequant_e2m1x8_qpn2_prmt_u4(q0.y, sc0));
      __syncwarp();
      mma_b(acc_g, qa0, onecat::sm80::ldmatrix_x4<false>(b_addr0),
            onecat::sm80::ldmatrix_x4<false>(b_addr1));
    }
  };

  issue_next(0u, 0u, 0u);
  if constexpr (kPrime >= 2) {
    if (num_iters > 1) issue_next(kStageBytesA, kStageBytesC, kStageBytesS);
  }

  int iter = 0;
  const int main_end = num_iters - kPrime;
  if constexpr (kStages == 4) {
    for (; iter + 4 <= main_end; iter += 4) {
      issue_next(2u * kStageBytesA, 2u * kStageBytesC, 2u * kStageBytesS);
      onecat::sm80::cp_async_wait<2>();
      __syncthreads();
      compute_stage(0u, 0u, 0u);

      issue_next(3u * kStageBytesA, 3u * kStageBytesC, 3u * kStageBytesS);
      onecat::sm80::cp_async_wait<2>();
      __syncthreads();
      compute_stage(kStageBytesA, kStageBytesC, kStageBytesS);

      issue_next(0u, 0u, 0u);
      onecat::sm80::cp_async_wait<2>();
      __syncthreads();
      compute_stage(2u * kStageBytesA, 2u * kStageBytesC, 2u * kStageBytesS);

      issue_next(kStageBytesA, kStageBytesC, kStageBytesS);
      onecat::sm80::cp_async_wait<2>();
      __syncthreads();
      compute_stage(3u * kStageBytesA, 3u * kStageBytesC, 3u * kStageBytesS);
    }
  } else {
    for (; iter + 3 <= main_end; iter += 3) {
      issue_next(kStageBytesA, kStageBytesC, kStageBytesS);
      onecat::sm80::cp_async_wait<1>();
      __syncthreads();
      compute_stage(0u, 0u, 0u);

      issue_next(2u * kStageBytesA, 2u * kStageBytesC, 2u * kStageBytesS);
      onecat::sm80::cp_async_wait<1>();
      __syncthreads();
      compute_stage(kStageBytesA, kStageBytesC, kStageBytesS);

      issue_next(0u, 0u, 0u);
      onecat::sm80::cp_async_wait<1>();
      __syncthreads();
      compute_stage(2u * kStageBytesA, 2u * kStageBytesC, 2u * kStageBytesS);
    }
  }

  int stage = iter % kStages;
  for (; iter < num_iters; ++iter) {
    if (iter + kPrime < num_iters) {
      const int wr_st = (stage + kPrime) % kStages;
      issue_next(static_cast<uint32_t>(wr_st) * kStageBytesA,
                 static_cast<uint32_t>(wr_st) * kStageBytesC,
                 static_cast<uint32_t>(wr_st) * kStageBytesS);
      if constexpr (kPrime == 2) {
        onecat::sm80::cp_async_wait<2>();
      } else {
        onecat::sm80::cp_async_wait<1>();
      }
    } else if (kPrime == 2 && (iter + 1 < num_iters)) {
      onecat::sm80::cp_async_wait<1>();
    } else {
      onecat::sm80::cp_async_wait<0>();
    }
    __syncthreads();
    compute_stage(static_cast<uint32_t>(stage) * kStageBytesA,
                  static_cast<uint32_t>(stage) * kStageBytesC,
                  static_cast<uint32_t>(stage) * kStageBytesS);
    stage = (stage + 1 == kStages) ? 0 : (stage + 1);
  }

  // Epilogue: 8 rows at a time in padded SMEM union
  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;
  const int n_weight = FUSE_SILU ? (n_out * 2) : n_out;
  const size_t sk_off =
      SPLIT_K ? (static_cast<size_t>(kz) * m_actual * n_weight) : 0u;

  auto flush_8rows = [&]<int SUB>(int mb) {
    const int row_base = mb * 16 + SUB * 8;
    if (row_base >= m_actual) return;
    constexpr int base_idx = SUB * 2;

    if constexpr (kTiles32 == 2) {
      __syncthreads();
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        smem.red[warp][g_id][nb * 8 + 2 * t_id] = acc_g[mb][nb][base_idx];
        smem.red[warp][g_id][nb * 8 + 2 * t_id + 1] =
            acc_g[mb][nb][base_idx + 1];
      }
      __syncthreads();
      const int th_w = warp >> 1;
      const int rl_off = (warp & 1) * 4;
      const int col = (tile32_base + th_w) * 32 + lane;
      float gsum[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        gsum[i] = smem.red[th_w * 2][rl_off + i][lane] +
                  smem.red[th_w * 2 + 1][rl_off + i][lane];
      }
      if constexpr (FUSE_SILU) {
        __syncthreads();
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          smem.red[warp][g_id][nb * 8 + 2 * t_id] = acc_u[mb][nb][base_idx];
          smem.red[warp][g_id][nb * 8 + 2 * t_id + 1] =
              acc_u[mb][nb][base_idx + 1];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int row = row_base + rl_off + i;
          if (row >= m_actual) continue;
          const float usum = smem.red[th_w * 2][rl_off + i][lane] +
                             smem.red[th_w * 2 + 1][rl_off + i][lane];
          if constexpr (SPLIT_K) {
            partial[sk_off + static_cast<size_t>(row) * n_weight + col] =
                gsum[i];
            partial[sk_off + static_cast<size_t>(row) * n_weight + n_out +
                    col] = usum;
          } else {
            const half vh =
                __float2half(silu_f32(gsum[i] * scale128) * (usum * scale128));
            out_fp16[static_cast<size_t>(row) * n_out + col] = vh;
            if constexpr (WRITE_K16) {
              out_k16[k16_half_index(row, col, m_actual)] = vh;
            }
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int row = row_base + rl_off + i;
          if (row >= m_actual) continue;
          if constexpr (SPLIT_K) {
            partial[sk_off + static_cast<size_t>(row) * n_weight + col] =
                gsum[i];
          } else {
            const float bval =
                (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
            const half vh = __float2half(fmaf(gsum[i], scale128, bval));
            out_fp16[static_cast<size_t>(row) * n_out + col] = vh;
            if constexpr (WRITE_K16) {
              out_k16[k16_half_index(row, col, m_actual)] = vh;
            }
          }
        }
      }
    } else {
      __syncthreads();
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        smem.red[warp][g_id][nb * 8 + 2 * t_id] = acc_g[mb][nb][base_idx];
        smem.red[warp][g_id][nb * 8 + 2 * t_id + 1] =
            acc_g[mb][nb][base_idx + 1];
      }
      __syncthreads();
      const int col = tile32_base * 32 + lane;
      for (int rl = warp; rl < 8; rl += 4) {
        const int row = row_base + rl;
        if (row >= m_actual) continue;
        if constexpr (kSplitGateUpWarps) {
          const float gsum = smem.red[0][rl][lane] + smem.red[1][rl][lane];
          const float usum = smem.red[2][rl][lane] + smem.red[3][rl][lane];
          if constexpr (SPLIT_K) {
            partial[sk_off + static_cast<size_t>(row) * n_weight + col] = gsum;
            partial[sk_off + static_cast<size_t>(row) * n_weight + n_out +
                    col] = usum;
          } else {
            const half vh =
                __float2half(silu_f32(gsum * scale128) * (usum * scale128));
            out_fp16[static_cast<size_t>(row) * n_out + col] = vh;
            if constexpr (WRITE_K16) {
              out_k16[k16_half_index(row, col, m_actual)] = vh;
            }
          }
        } else {
          const float sum = smem.red[0][rl][lane] + smem.red[1][rl][lane] +
                            smem.red[2][rl][lane] + smem.red[3][rl][lane];
          if constexpr (SPLIT_K) {
            partial[sk_off + static_cast<size_t>(row) * n_weight + col] = sum;
          } else {
            const float bval =
                (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
            const half vh = __float2half(fmaf(sum, scale128, bval));
            out_fp16[static_cast<size_t>(row) * n_out + col] = vh;
            if constexpr (WRITE_K16) {
              out_k16[k16_half_index(row, col, m_actual)] = vh;
            }
          }
        }
      }
    }
  };

#pragma unroll
  for (int mb = 0; mb < kMb; ++mb) {
    flush_8rows.template operator()<0>(mb);
    if constexpr (kBM >= 16) {
      flush_8rows.template operator()<1>(mb);
    }
  }
}

template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(128, 4) void nvfp4_qpn2_tc16_sm80_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int m_actual,
    int n_out, int k, DirectPushMailbox mb, int push_world) {
  union SmemBuf {
    float red[4][16][32];
    half dp[16 * 32];
  };
  __shared__ SmemBuf smem;
  const int tile = static_cast<int>(blockIdx.x), m0 = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = min(16, m_actual - m0);
  if (m_rem <= 0) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int groups = k >> 4;
  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off = FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base = w_scales + static_cast<size_t>(tile) * tile_stride + lane;
  const bool r0_ok = (g_id < m_rem), r1_ok = ((g_id + 8) < m_rem);
  const half* a_r0 = a_fp16 + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * k;
  const half* a_r1 = a_fp16 + static_cast<size_t>(m0 + (r1_ok ? (g_id + 8) : 0)) * k;

  float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
  float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
  float c2_0 = 0.f, c2_1 = 0.f, c2_2 = 0.f, c2_3 = 0.f;
  float c3_0 = 0.f, c3_1 = 0.f, c3_2 = 0.f, c3_3 = 0.f;
  float u0_0 = 0.f, u0_1 = 0.f, u0_2 = 0.f, u0_3 = 0.f;
  float u1_0 = 0.f, u1_1 = 0.f, u1_2 = 0.f, u1_3 = 0.f;
  float u2_0 = 0.f, u2_1 = 0.f, u2_2 = 0.f, u2_3 = 0.f;
  float u3_0 = 0.f, u3_1 = 0.f, u3_2 = 0.f, u3_3 = 0.f;

  auto run4 = [&](uint2 qv, uint8_t sbv, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                  float& r00, float& r01, float& r02, float& r03,
                  float& r10, float& r11, float& r12, float& r13,
                  float& r20, float& r21, float& r22, float& r23,
                  float& r30, float& r31, float& r32, float& r33) {
    const uint32_t sc_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(sbv));
    auto cb_step = [&](int cb, float& d0, float& d1, float& d2, float& d3) {
      const int sl = qpn2_lane_from_col(cb * 8 + g_id);
      uint32_t b0, b1;
      dequant_qpn2_tid_pair(__shfl_sync(0xffffffffu, qv.x, sl),
                            __shfl_sync(0xffffffffu, qv.y, sl),
                            __shfl_sync(0xffffffffu, sc_u, sl), sh, b0, b1);
      onecat::sm80::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    };
    cb_step(0, r00, r01, r02, r03); cb_step(1, r10, r11, r12, r13);
    cb_step(2, r20, r21, r22, r23); cb_step(3, r30, r31, r32, r33);
  };

  for (int g = warp; g < groups; g += 4) {
    const int k_off = g * 16;
    const size_t goff = static_cast<size_t>(g) * 32u;
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;
    const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id)) : 0u;
    const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id + 8)) : 0u;
    run4(__ldcs(c_base + goff), __ldg(s_base + goff), a0, a1, a2, a3,
         c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, c2_0, c2_1, c2_2, c2_3, c3_0, c3_1, c3_2, c3_3);
    if constexpr (FUSE_SILU) {
      run4(__ldcs(c_base + up_tile_off + goff), __ldg(s_base + up_tile_off + goff), a0, a1, a2, a3,
           u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2, u2_3, u3_0, u3_1, u3_2, u3_3);
    }
  }
  auto scatter16 = [&](float r00, float r01, float r02, float r03, float r10, float r11, float r12, float r13,
                       float r20, float r21, float r22, float r23, float r30, float r31, float r32, float r33) {
    smem.red[warp][g_id][2 * t_id] = r00; smem.red[warp][g_id][2 * t_id + 1] = r01;
    smem.red[warp][g_id + 8][2 * t_id] = r02; smem.red[warp][g_id + 8][2 * t_id + 1] = r03;
    smem.red[warp][g_id][8 + 2 * t_id] = r10; smem.red[warp][g_id][8 + 2 * t_id + 1] = r11;
    smem.red[warp][g_id + 8][8 + 2 * t_id] = r12; smem.red[warp][g_id + 8][8 + 2 * t_id + 1] = r13;
    smem.red[warp][g_id][16 + 2 * t_id] = r20; smem.red[warp][g_id][16 + 2 * t_id + 1] = r21;
    smem.red[warp][g_id + 8][16 + 2 * t_id] = r22; smem.red[warp][g_id + 8][16 + 2 * t_id + 1] = r23;
    smem.red[warp][g_id][24 + 2 * t_id] = r30; smem.red[warp][g_id][24 + 2 * t_id + 1] = r31;
    smem.red[warp][g_id + 8][24 + 2 * t_id] = r32; smem.red[warp][g_id + 8][24 + 2 * t_id + 1] = r33;
  };
  scatter16(c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, c2_0, c2_1, c2_2, c2_3, c3_0, c3_1, c3_2, c3_3);
  __syncthreads();
  const float gs = (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;
  auto red = [&](int r) { return smem.red[0][r][lane] + smem.red[1][r][lane] + smem.red[2][r][lane] + smem.red[3][r][lane]; };
  float g0 = red(warp), g1 = red(warp + 4), g2 = red(warp + 8), g3 = red(warp + 12);
  if constexpr (FUSE_SILU) {
    __syncthreads();
    scatter16(u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2, u2_3, u3_0, u3_1, u3_2, u3_3);
    __syncthreads();
    g0 = silu_f32(g0 * scale128) * (red(warp) * scale128);
    g1 = silu_f32(g1 * scale128) * (red(warp + 4) * scale128);
    g2 = silu_f32(g2 * scale128) * (red(warp + 8) * scale128);
    g3 = silu_f32(g3 * scale128) * (red(warp + 12) * scale128);
  } else {
    const float bv = bias ? __half2float(__ldg(bias + tile * 32 + lane)) : 0.f;
    g0 = g0 * scale128 + bv; g1 = g1 * scale128 + bv; g2 = g2 * scale128 + bv; g3 = g3 * scale128 + bv;
  }
  if constexpr (DIRECT_PUSH) __syncthreads();
  const int col = tile * 32 + lane;
  auto st = [&](int rl, float val) {
    if (rl >= m_rem) return;
    const int mi = m0 + rl;
    const half vh = __float2half(val);
    out_fp16[static_cast<size_t>(mi) * n_out + col] = vh;
    if constexpr (WRITE_K16) out_k16[k16_half_index(mi, col, m_actual)] = vh;
    if constexpr (DIRECT_PUSH) smem.dp[rl * 32 + lane] = vh;
  };
  st(warp, g0); st(warp + 4, g1); st(warp + 8, g2); st(warp + 12, g3);
  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    emit_direct_push_tile32(smem.dp, m_rem, m0, tile, n_out, mb, push_world);
  }
}

template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(256, 4) void nvfp4_qpn2_tc8_w8_sm80_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int m_actual,
    int n_out, int k, DirectPushMailbox mb, int push_world) {
  constexpr int kWarps = 8;
  union SmemBuf {
    float red[kWarps][8][32];
    half dp[8 * 32];
  };
  __shared__ SmemBuf smem;
  const int tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int groups = k >> 4;
  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * tile_stride + lane;
  const bool r0_ok = (g_id < m_actual);
  const half* a_r0 = a_fp16 + static_cast<size_t>(r0_ok ? g_id : 0) * k;

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;
  float u00 = 0.f, u01 = 0.f, u10 = 0.f, u11 = 0.f;
  float u20 = 0.f, u21 = 0.f, u30 = 0.f, u31 = 0.f;

  auto run4 = [&](uint2 qv, uint8_t sbv, uint32_t a0, uint32_t a2,
                  float& r00, float& r01, float& r10, float& r11,
                  float& r20, float& r21, float& r30, float& r31) {
    const uint32_t sc_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(sbv));
    auto cb_step = [&](int cb, float& d0, float& d1) {
      const int sl = qpn2_lane_from_col(cb * 8 + g_id);
      uint32_t b0, b1;
      dequant_qpn2_tid_pair(__shfl_sync(0xffffffffu, qv.x, sl),
                            __shfl_sync(0xffffffffu, qv.y, sl),
                            __shfl_sync(0xffffffffu, sc_u, sl), sh, b0, b1);
      float t2 = 0.f, t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(d0, d1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    };
    cb_step(0, r00, r01); cb_step(1, r10, r11);
    cb_step(2, r20, r21); cb_step(3, r30, r31);
  };

  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sb_cur =
      (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;

  for (int g = warp; g < groups; g += kWarps) {
    const int k_off = g * 16;
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
    const uint32_t a2 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;
    if constexpr (FUSE_SILU) {
      const size_t goff = static_cast<size_t>(g) * 32u;
      const uint2 qu = __ldcs(c_base + up_tile_off + goff);
      const uint8_t su = __ldg(s_base + up_tile_off + goff);
      run4(q_cur, sb_cur, a0, a2, c00, c01, c10, c11, c20, c21, c30, c31);
      const int g_nxt = g + kWarps;
      if (g_nxt < groups) {
        const size_t noff = static_cast<size_t>(g_nxt) * 32u;
        q_cur = __ldcs(c_base + noff);
        sb_cur = __ldg(s_base + noff);
      }
      run4(qu, su, a0, a2, u00, u01, u10, u11, u20, u21, u30, u31);
    } else {
      const int g_nxt = g + kWarps;
      uint2 q_nxt = make_uint2(0u, 0u);
      uint8_t sb_nxt = 0u;
      if (g_nxt < groups) {
        const size_t noff = static_cast<size_t>(g_nxt) * 32u;
        q_nxt = __ldcs(c_base + noff);
        sb_nxt = __ldg(s_base + noff);
      }
      run4(q_cur, sb_cur, a0, a2, c00, c01, c10, c11, c20, c21, c30, c31);
      q_cur = q_nxt;
      sb_cur = sb_nxt;
    }
  }

  auto scatter8 = [&](float r00, float r01, float r10, float r11,
                      float r20, float r21, float r30, float r31) {
    smem.red[warp][g_id][2 * t_id] = r00; smem.red[warp][g_id][2 * t_id + 1] = r01;
    smem.red[warp][g_id][8 + 2 * t_id] = r10; smem.red[warp][g_id][8 + 2 * t_id + 1] = r11;
    smem.red[warp][g_id][16 + 2 * t_id] = r20; smem.red[warp][g_id][16 + 2 * t_id + 1] = r21;
    smem.red[warp][g_id][24 + 2 * t_id] = r30; smem.red[warp][g_id][24 + 2 * t_id + 1] = r31;
  };
  scatter8(c00, c01, c10, c11, c20, c21, c30, c31);
  __syncthreads();
  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;
  float gsum = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) gsum += smem.red[w][warp][lane];
  if constexpr (FUSE_SILU) {
    __syncthreads();
    scatter8(u00, u01, u10, u11, u20, u21, u30, u31);
    __syncthreads();
    float usum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) usum += smem.red[w][warp][lane];
    gsum = silu_f32(gsum * scale128) * (usum * scale128);
  } else {
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + tile * 32 + lane)) : 0.0f;
    gsum = gsum * scale128 + bval;
  }
  if constexpr (DIRECT_PUSH) __syncthreads();
  const int col = tile * 32 + lane;
  if (warp < m_actual) {
    const half vh = __float2half(gsum);
    out_fp16[static_cast<size_t>(warp) * n_out + col] = vh;
    if constexpr (WRITE_K16) out_k16[k16_half_index(warp, col, m_actual)] = vh;
    if constexpr (DIRECT_PUSH) smem.dp[warp * 32 + lane] = vh;
  }
  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    emit_direct_push_tile32(smem.dp, m_actual, 0, tile, n_out, mb, push_world);
  }
}
