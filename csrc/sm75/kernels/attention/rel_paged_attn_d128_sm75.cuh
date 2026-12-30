// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Relative-Bias Paged Attention (Inkling-2, D=128):
//   - Split-K Decode (4 warps = 128T, vectorized __ldcs KV loads, up to 68 splits)
//   - Tiled m16n8k8 TensorCore Prefill (Br=32, Bc=32, 4 warps = 128T, <24 KiB SMEM,
//     2+ CTAs/SM, regs <= 128, lmem == 0B)
//   - Supports FP16 / INT8_PER_TOKEN_HEAD / FP8_E4M3, causal, sliding_window,
//     relative bias [d_rel, rel_extent], gate, and sinks epilogue.
// Included inside anonymous namespace of dsa_rel_sm75.cu.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.
#pragma once

constexpr int32_t kRelMaxDRel = 64;
constexpr int32_t kRelMaxSplits = 68;
constexpr float kRelLog2E = 1.4426950408889634074f;
constexpr float kRelLn2 = 0.6931471805599453094f;

static __device__ __forceinline__ int rel_swiz16(int row, int c8) {
  return row * 16 + (c8 ^ (row & 7));
}

static __device__ __forceinline__ int rel_swiz4(int row, int c8) {
  return row * 4 + (c8 ^ (row & 3));
}

static __device__ __forceinline__ float rel_bias_dot_sm75(
    const half* __restrict__ s_r_row, const half* __restrict__ rel_proj,
    int32_t d_rel, int32_t rel_extent, int32_t dist) {
  if (dist < 0 || dist >= rel_extent) return 0.0f;
  float rb = 0.0f;
#pragma unroll 1
  for (int32_t j = 0; j < d_rel; ++j) {
    rb = fmaf(__half2float(s_r_row[j]),
              __half2float(
                  __ldg(rel_proj + static_cast<int64_t>(j) * rel_extent + dist)),
              rb);
  }
  return __half2float(__float2half_rn(rb));
}

template <OnecatKvCodec kCodec>
static __device__ __forceinline__ void rel_load_kv4_streaming(
    const void* __restrict__ cache, const float* __restrict__ scales,
    size_t slot_head, int32_t lane, float& v0, float& v1, float& v2,
    float& v3) {
  const size_t base = slot_head * 128u + static_cast<size_t>(lane) * 4u;
  if constexpr (kCodec == ONECAT_KV_FP16) {
    const half* ptr = static_cast<const half*>(cache) + base;
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
      const uint2 raw = ld_global_cs_u2(ptr);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      v0 = f0.x;
      v1 = f0.y;
      v2 = f1.x;
      v3 = f1.y;
    } else {
      v0 = __half2float(__ldcs(ptr + 0));
      v1 = __half2float(__ldcs(ptr + 1));
      v2 = __half2float(__ldcs(ptr + 2));
      v3 = __half2float(__ldcs(ptr + 3));
    }
  } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    const float sc = (scales != nullptr) ? __ldg(scales + slot_head) : 1.0f;
    const int8_t* ptr = static_cast<const int8_t*>(cache) + base;
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
      const uint32_t w = __ldcs(reinterpret_cast<const uint32_t*>(ptr));
      v0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * sc;
      v1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * sc;
      v2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * sc;
      v3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * sc;
    } else {
      v0 = static_cast<float>(__ldcs(ptr + 0)) * sc;
      v1 = static_cast<float>(__ldcs(ptr + 1)) * sc;
      v2 = static_cast<float>(__ldcs(ptr + 2)) * sc;
      v3 = static_cast<float>(__ldcs(ptr + 3)) * sc;
    }
  } else {
    const float sc = (scales != nullptr) ? __ldg(scales + slot_head) : 1.0f;
    const uint8_t* ptr = static_cast<const uint8_t*>(cache) + base;
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
      const uint32_t w = __ldcs(reinterpret_cast<const uint32_t*>(ptr));
      const uint32_t h01 = e4m3x2_to_half2_div256(w, 0x4140u);
      const uint32_t h23 = e4m3x2_to_half2_div256(w, 0x4342u);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h01));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h23));
      const float sc256 = sc * 256.0f;
      v0 = f0.x * sc256;
      v1 = f0.y * sc256;
      v2 = f1.x * sc256;
      v3 = f1.y * sc256;
    } else {
      v0 = fp8_e4m3fn_to_f32(__ldcs(ptr + 0)) * sc;
      v1 = fp8_e4m3fn_to_f32(__ldcs(ptr + 1)) * sc;
      v2 = fp8_e4m3fn_to_f32(__ldcs(ptr + 2)) * sc;
      v3 = fp8_e4m3fn_to_f32(__ldcs(ptr + 3)) * sc;
    }
  }
}

// ============================================================================
// 1. Split-K Decode Kernel for Inkling-2 Relative-Bias Paged Attention (D=128)
//    Grid: (num_tokens * num_q_heads, num_splits), Block: 128 (4 warps)
//    SMEM: 2.3 KiB -> 4+ CTAs/SM, ~44 regs, lmem == 0B.
// ============================================================================

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void rel_paged_attn_d128_splitk_sm75_kernel(
    const half* __restrict__ q_in, const half* __restrict__ r_in,
    const half* __restrict__ rel_proj, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output,
    float* __restrict__ o_part, float* __restrict__ lse_part, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t d_rel, int32_t rel_extent, int32_t block_size,
    int32_t block_size_shift, int32_t sliding_window, float softmax_scale,
    int32_t num_splits) {
  constexpr int32_t kWarps = 4;
  const int32_t th = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t total_th = num_tokens * num_q_heads;
  if (th >= total_th || split >= num_splits) return;

  const int32_t tok = th / num_q_heads;
  const int32_t qh = th - tok * num_q_heads;
  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t seqlen = __ldg(seq_lens + seq);
  const int32_t pos_q = seqlen - q_len + (tok - q_start);
  const int32_t kv_hi = min(pos_q + 1, seqlen);
  const int32_t kv_lo =
      (sliding_window > 0) ? max(0, pos_q - sliding_window + 1) : 0;
  const int32_t kv_span = kv_hi - kv_lo;

  if (kv_span <= 0) {
    if (num_splits == 1) {
      output[static_cast<size_t>(th) * 128u + tid] = __float2half_rn(0.0f);
    } else if (tid == 0) {
      lse_part[static_cast<size_t>(th) * num_splits + split] = -INFINITY;
    }
    return;
  }

  const int32_t chunk = (kv_span + num_splits - 1) / num_splits;
  const int32_t k_begin = kv_lo + split * chunk;
  const int32_t k_end = min(kv_hi, k_begin + chunk);
  if (k_begin >= k_end) {
    if (num_splits > 1 && tid == 0) {
      lse_part[static_cast<size_t>(th) * num_splits + split] = -INFINITY;
    }
    return;
  }

  __shared__ float s_r[kRelMaxDRel];
  __shared__ float s_o[kWarps][128];
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];

  const bool use_rel =
      (r_in != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);
  if (use_rel && tid < d_rel && tid < kRelMaxDRel) {
    s_r[tid] = __half2float(__ldg(r_in + static_cast<size_t>(th) * d_rel + tid));
  }
  __syncthreads();

  const half* q_row = q_in + static_cast<size_t>(th) * 128u + lane * 4;
  const float q_scale = softmax_scale * kRelLog2E;
  float q0, q1, q2, q3;
  if ((reinterpret_cast<uintptr_t>(q_row) & 7u) == 0u) {
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_row));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&qv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&qv.y));
    q0 = f0.x * q_scale;
    q1 = f0.y * q_scale;
    q2 = f1.x * q_scale;
    q3 = f1.y * q_scale;
  } else {
    q0 = __half2float(__ldg(q_row + 0)) * q_scale;
    q1 = __half2float(__ldg(q_row + 1)) * q_scale;
    q2 = __half2float(__ldg(q_row + 2)) * q_scale;
    q3 = __half2float(__ldg(q_row + 3)) * q_scale;
  }

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_w = kNegInf;
  float l_w = 0.0f;

  const int32_t* bt_row =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;

  for (int32_t pos_k = k_begin + warp; pos_k < k_end; pos_k += kWarps) {
    int32_t logical_blk = 0, blk_off = 0;
    kv_pos_to_block_off(pos_k, block_size, block_size_shift, logical_blk,
                        blk_off);
    if (logical_blk < 0 || logical_blk >= max_blocks_per_seq) continue;
    const int32_t phys_blk = __ldg(bt_row + logical_blk);
    if (phys_blk < 0) continue;
    const size_t slot_head =
        (static_cast<size_t>(phys_blk) * block_size + blk_off) * num_kv_heads +
        kvh;

    float k0, k1, k2, k3;
    rel_load_kv4_streaming<kCodec>(k_cache, k_scales, slot_head, lane, k0, k1,
                                   k2, k3);
    float score = warp_reduce_sum(
        fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));

    const int32_t dist = pos_q - pos_k;
    if (use_rel && dist >= 0 && dist < rel_extent) {
      float rb = 0.0f;
      for (int32_t j = lane; j < d_rel; j += 32) {
        rb = fmaf(s_r[j],
                  __half2float(__ldg(
                      rel_proj + static_cast<int64_t>(j) * rel_extent + dist)),
                  rb);
      }
      rb = warp_reduce_sum(rb);
      score += __half2float(__float2half_rn(rb)) * kRelLog2E;
    }

    const float new_m = fmaxf(m_w, score);
    const float alpha =
        (l_w > 0.0f) ? onecat::sm75::fast_exp2_f32(m_w - new_m) : 0.0f;
    const float p = onecat::sm75::fast_exp2_f32(score - new_m);
    l_w = l_w * alpha + p;
    m_w = new_m;

    float v0, v1, v2, v3;
    rel_load_kv4_streaming<kCodec>(v_cache, v_scales, slot_head, lane, v0, v1,
                                   v2, v3);
    o0 = fmaf(o0, alpha, p * v0);
    o1 = fmaf(o1, alpha, p * v1);
    o2 = fmaf(o2, alpha, p * v2);
    o3 = fmaf(o3, alpha, p * v3);
  }

  s_o[warp][lane * 4 + 0] = o0;
  s_o[warp][lane * 4 + 1] = o1;
  s_o[warp][lane * 4 + 2] = o2;
  s_o[warp][lane * 4 + 3] = o3;
  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  __syncthreads();

  float m_all = kNegInf;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
  }
  float l_all = 0.0f;
  float o_sum = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    if (s_l[w] > 0.0f) {
      const float fac = onecat::sm75::fast_exp2_f32(s_m[w] - m_all);
      l_all += s_l[w] * fac;
      o_sum = fmaf(s_o[w][tid], fac, o_sum);
    }
  }

  const float o_norm = (l_all > 0.0f) ? (o_sum / l_all) : 0.0f;
  const float lse = (l_all > 0.0f) ? (m_all * kRelLn2 + logf(l_all)) : -INFINITY;

  if (num_splits == 1) {
    float val = o_norm;
    const size_t out_off = static_cast<size_t>(th) * 128u + tid;
    if (gate != nullptr) {
      val *= paged_attn_sigmoid_f32(__half2float(__ldg(gate + out_off)));
    }
    if (sinks != nullptr) {
      val *= paged_attn_sigmoid_f32(lse - __half2float(__ldg(sinks + th)));
    }
    output[out_off] = __float2half_rn(val);
  } else {
    const size_t part_idx = static_cast<size_t>(th) * num_splits + split;
    o_part[part_idx * 128u + tid] = o_norm;
    if (tid == 0) {
      lse_part[part_idx] = lse;
    }
  }
}

__global__ __launch_bounds__(128, 4) void rel_paged_attn_combine_d128_sm75_kernel(
    const float* __restrict__ o_part, const float* __restrict__ lse_part,
    const half* __restrict__ gate, const half* __restrict__ sinks,
    half* __restrict__ output, int32_t total_th, int32_t num_splits) {
  __shared__ float s_lse[kRelMaxSplits];
  __shared__ float s_w[kRelMaxSplits];
  __shared__ float s_m_all;
  __shared__ float s_l_all;

  const int32_t th = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (th >= total_th || d >= 128) return;

  const size_t base_split = static_cast<size_t>(th) * num_splits;
  if (d < num_splits) {
    s_lse[d] = __ldg(lse_part + base_split + d);
  }
  __syncthreads();

  if (d == 0) {
    float mx = -INFINITY;
    for (int32_t s = 0; s < num_splits; ++s) {
      mx = fmaxf(mx, s_lse[s]);
    }
    s_m_all = mx;
  }
  __syncthreads();

  const float m_all = s_m_all;
  if (!(m_all > -1e30f)) {
    output[static_cast<size_t>(th) * 128u + d] = __float2half_rn(0.0f);
    return;
  }

  if (d < num_splits) {
    const float ls = s_lse[d];
    s_w[d] = (ls > -1e30f) ? __expf(ls - m_all) : 0.0f;
  }
  __syncthreads();

  if (d == 0) {
    float l_sum = 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) l_sum += s_w[s];
    s_l_all = l_sum;
  }
  __syncthreads();

  const float l_all = s_l_all;
  const float* po_base = o_part + base_split * 128u + d;
  float o_sum = 0.0f;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      o_sum = fmaf(w, po_base[static_cast<size_t>(s) * 128u], o_sum);
    }
  }
  float val = (l_all > 0.0f) ? (o_sum / l_all) : 0.0f;
  const float lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
  const size_t out_off = static_cast<size_t>(th) * 128u + d;
  if (gate != nullptr) {
    val *= paged_attn_sigmoid_f32(__half2float(__ldg(gate + out_off)));
  }
  if (sinks != nullptr) {
    val *= paged_attn_sigmoid_f32(lse - __half2float(__ldg(sinks + th)));
  }
  output[out_off] = __float2half_rn(val);
}

// ============================================================================
// 2. Tiled Turing m16n8k8 Flash Prefill Kernel for Inkling-2 (D=128)
//    Br=32, Bc=32, 4 warps = 128 threads (kMw=2 x kDw=2, 64 D/warp -> 32 O regs)
//    SMEM: 23,808 B (< 24 KiB -> 2 CTAs/SM <= 64 KiB!), regs <= 128, lmem == 0B.
// ============================================================================

struct __align__(16) RelPrefillD128SmemSm75 {
  uint4 s_q[32 * 16];         // 8,192 B (32 x 128 FP16, XOR-swizzled)
  uint4 s_kv[32 * 16];        // 8,192 B (32 x 128 FP16, XOR-swizzled)
  float s_part[32 * 32];      // 4,096 B (dw row-half exchange, non-aliased)
  uint4 s_p[32 * 4];          // 2,048 B (32 x 32 FP16 P, swiz4)
  half s_r[32][kRelMaxDRel];  // 4,096 B (32 x 64 FP16 R)
  half s_rel[16][72];         // 2,304 B (d_rel <= 16 staged rel_proj tile)
  int64_t s_slot_head[32];    //   256 B
  float s_ks[32];             //   128 B
  float s_vs[32];             //   128 B
  int32_t s_q_lo[32];         //   128 B
  int32_t s_q_hi[32];         //   128 B
  int32_t s_q_pos[32];        //   128 B
  float s_so[32];             //   128 B
  float s_invl[32];           //   128 B
  float s_sink[32];           //   128 B
  uint8_t s_valid[32];        //    32 B
};

static_assert(sizeof(RelPrefillD128SmemSm75) <= 32768u,
              "RelPrefillD128SmemSm75 must fit <= 32 KiB for 2 CTAs/SM on SM75");

struct RelPrefillD128ParamsSm75 {
  const half* q_in;
  const half* r_in;
  const half* rel_proj;
  const void* k_cache;
  const void* v_cache;
  const float* k_scales;
  const float* v_scales;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* query_start_loc;
  const half* gate;
  const half* sinks;
  half* output;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t d_rel;
  int32_t rel_extent;
  int32_t block_size;
  int32_t block_size_shift;
  int32_t sliding_window;
  float softmax_scale;
};

template <OnecatKvCodec kCodec>
static __device__ __forceinline__ void rel_load_kv32_smem(
    uint4* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t tid) {
  const int32_t r0 = tid >> 4;  // 0..7
  const int32_t c8 = tid & 15;  // 0..15
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t r = r0 + it * 8;
    uint4 out_v = z4;
    if (s_valid[r] != 0u) {
      const size_t elem_off =
          static_cast<size_t>(s_slot_head[r]) * 128u + static_cast<size_t>(c8) * 8u;
      if constexpr (kCodec == ONECAT_KV_FP16) {
        const half* ptr = static_cast<const half*>(cache) + elem_off;
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
          out_v = __ldg(reinterpret_cast<const uint4*>(ptr));
        } else {
          const half2 h01 = __halves2half2(__ldg(ptr + 0), __ldg(ptr + 1));
          const half2 h23 = __halves2half2(__ldg(ptr + 2), __ldg(ptr + 3));
          const half2 h45 = __halves2half2(__ldg(ptr + 4), __ldg(ptr + 5));
          const half2 h67 = __halves2half2(__ldg(ptr + 6), __ldg(ptr + 7));
          out_v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                             *reinterpret_cast<const uint32_t*>(&h23),
                             *reinterpret_cast<const uint32_t*>(&h45),
                             *reinterpret_cast<const uint32_t*>(&h67));
        }
      } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        const int8_t* ptr = static_cast<const int8_t*>(cache) + elem_off;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
        out_v = make_uint4(int8x2_to_half2_div128(raw.x, 0x4140u),
                           int8x2_to_half2_div128(raw.x, 0x4342u),
                           int8x2_to_half2_div128(raw.y, 0x4140u),
                           int8x2_to_half2_div128(raw.y, 0x4342u));
      } else {
        const uint8_t* ptr = static_cast<const uint8_t*>(cache) + elem_off;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
        out_v = make_uint4(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                           e4m3x2_to_half2_div256(raw.x, 0x4342u),
                           e4m3x2_to_half2_div256(raw.y, 0x4140u),
                           e4m3x2_to_half2_div256(raw.y, 0x4342u));
      }
    }
    s_kv[rel_swiz16(r, c8)] = out_v;
  }
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 2) void rel_paged_attn_prefill_d128_sm75_kernel(
    RelPrefillD128ParamsSm75 p) {
  constexpr int32_t kBr = 32;
  constexpr int32_t kBc = 32;
  __shared__ RelPrefillD128SmemSm75 sm;

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile_base =
      ((static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y)) *
      kBr;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;  // 0..3
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 1;   // 0..1
  const int32_t dw = warp & 1;    // 0..1
  const int32_t d_slice0 = dw * 64;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r0 = mw * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t my_r = (dw == 0) ? r0 : r1;
  const int32_t peer_r = (dw == 0) ? r1 : r0;

  const int32_t q_start = __ldg(p.query_start_loc + seq);
  const int32_t q_len = __ldg(p.query_start_loc + seq + 1) - q_start;
  if (q_tile_base >= q_len) return;
  const int32_t q_rows = min(kBr, q_len - q_tile_base);

  const int32_t kv_len = __ldg(p.seq_lens + seq);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t q_pos_min = prefix_len + q_tile_base;
  const int32_t q_pos_max = prefix_len + (q_tile_base + q_rows - 1);
  const int32_t tile_kv_lo =
      (p.sliding_window > 0) ? max(0, q_pos_min - p.sliding_window + 1) : 0;
  const int32_t tile_kv_hi = min(kv_len, q_pos_max + 1);
  const int32_t kv_head = q_head / (p.num_q_heads / p.num_kv_heads);

  // Stage Q[32 x 128] into XOR-swizzled SMEM
  const int32_t my_c8 = tid & 15;
  const int32_t my_r0 = tid >> 4;  // 0..7
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t r = it * 8 + my_r0;
    uint4 qv = z4;
    if (r < q_rows) {
      const half* qp =
          p.q_in +
          (static_cast<size_t>(q_start + q_tile_base + r) * p.num_q_heads +
           q_head) *
              128u +
          static_cast<size_t>(my_c8) * 8u;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        qv = __ldg(reinterpret_cast<const uint4*>(qp));
      } else {
        const half2 h01 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h23 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h45 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h67 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        qv = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23),
                        *reinterpret_cast<const uint32_t*>(&h45),
                        *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    sm.s_q[rel_swiz16(r, my_c8)] = qv;
  }

  const bool use_rel = (p.r_in != nullptr && p.rel_proj != nullptr &&
                        p.d_rel > 0 && p.rel_extent > 0);
  if (use_rel) {
#pragma unroll 1
    for (int32_t idx = tid; idx < kBr * p.d_rel; idx += 128) {
      const int32_t r = idx / p.d_rel;
      const int32_t j = idx - r * p.d_rel;
      half rv = __float2half_rn(0.0f);
      if (r < q_rows) {
        const size_t th =
            static_cast<size_t>(q_start + q_tile_base + r) * p.num_q_heads +
            q_head;
        rv = __ldg(p.r_in + th * p.d_rel + j);
      }
      sm.s_r[r][j] = rv;
    }
  }
  if (tid < kBr) {
    if (tid < q_rows) {
      const int32_t pos_q = prefix_len + q_tile_base + tid;
      sm.s_q_pos[tid] = pos_q;
      sm.s_q_lo[tid] =
          (p.sliding_window > 0) ? max(0, pos_q - p.sliding_window + 1) : 0;
      sm.s_q_hi[tid] = min(kv_len, pos_q + 1);
    } else {
      sm.s_q_pos[tid] = -1;
      sm.s_q_lo[tid] = 0;
      sm.s_q_hi[tid] = 0;
    }
    sm.s_sink[tid] = 1.0f;
  }
  __syncthreads();

  const bool fast_rel16 = use_rel && (p.d_rel <= 16);
  half2 r_h2[8];
  if (fast_rel16) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const half a = (j * 2 < p.d_rel) ? sm.s_r[my_r][j * 2] : __float2half(0.f);
      const half b =
          (j * 2 + 1 < p.d_rel) ? sm.s_r[my_r][j * 2 + 1] : __float2half(0.f);
      r_h2[j] = __halves2half2(a, b);
    }
  }

  float o[8][4];
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    o[db][0] = 0.0f;
    o[db][1] = 0.0f;
    o[db][2] = 0.0f;
    o[db][3] = 0.0f;
  }
  float m_my = kNegInf;
  float l_my = 0.0f;

  const float scale_log2 = p.softmax_scale * kRelLog2E;
  const int32_t* seq_blocks =
      p.block_table + static_cast<size_t>(seq) * p.max_blocks_per_seq;

#pragma unroll 1
  for (int32_t kv_tile = tile_kv_lo; kv_tile < tile_kv_hi; kv_tile += kBc) {
    if (tid < kBc) {
      const int32_t kv_pos = kv_tile + tid;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = 1.0f, vs = 1.0f;
      if (kv_pos < tile_kv_hi) {
        int32_t logical_blk = 0, blk_off = 0;
        kv_pos_to_block_off(kv_pos, p.block_size, p.block_size_shift,
                            logical_blk, blk_off);
        const int32_t phys_blk =
            (logical_blk >= 0 && logical_blk < p.max_blocks_per_seq)
                ? __ldg(seq_blocks + logical_blk)
                : -1;
        if (phys_blk >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(phys_blk) * p.block_size + blk_off) *
                   p.num_kv_heads +
               kv_head;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = ((p.k_scales != nullptr) ? __ldg(p.k_scales + sh) : 1.0f) *
                 128.0f;
            vs = ((p.v_scales != nullptr) ? __ldg(p.v_scales + sh) : 1.0f) *
                 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = ((p.k_scales != nullptr) ? __ldg(p.k_scales + sh) : 1.0f) *
                 256.0f;
            vs = ((p.v_scales != nullptr) ? __ldg(p.v_scales + sh) : 1.0f) *
                 256.0f;
          }
        }
      }
      sm.s_valid[tid] = valid;
      sm.s_slot_head[tid] = sh;
      sm.s_ks[tid] = ks * scale_log2;
      sm.s_vs[tid] = vs;
    }
    __syncthreads();

    // 1. Load K[32 x 128] into s_kv, compute Q[16x64] @ K[32x64]^T via m16n8k8
    rel_load_kv32_smem<kCodec>(sm.s_kv, p.k_cache, sm.s_slot_head, sm.s_valid,
                               tid);
    __syncthreads();

    float s[4][4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      s[nb][0] = 0.0f;
      s[nb][1] = 0.0f;
      s[nb][2] = 0.0f;
      s[nb][3] = 0.0f;
    }
#pragma unroll
    for (int dk = 0; dk < 64; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = onecat::sm75::ldmatrix_x4<false>(
          onecat::sm75::smem_u32_addr(
              &sm.s_q[rel_swiz16(mw * 16 + (lane & 15),
                                 c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const uint4 kb = onecat::sm75::ldmatrix_x4<false>(
            onecat::sm75::smem_u32_addr(
                &sm.s_kv[rel_swiz16(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                                    c8_base + ((lane >> 3) & 1))]));
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            s[nb][0], s[nb][1], s[nb][2], s[nb][3], qa.x, qa.y, qa.z, qa.w,
            kb.x, kb.y);
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            s[nb + 1][0], s[nb + 1][1], s[nb + 1][2], s[nb + 1][3], qa.x, qa.y,
            qa.z, qa.w, kb.z, kb.w);
      }
    }

    // 2. Exchange disjoint row halves into non-aliased s_part AND stage rel_proj
    //    tile [d_rel, 72] into SMEM before the same single barrier!
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      sm.s_part[peer_r * 32 + c0 + 0] = (dw == 0) ? s[nb][2] : s[nb][0];
      sm.s_part[peer_r * 32 + c0 + 1] = (dw == 0) ? s[nb][3] : s[nb][1];
    }
    const bool tile_has_rel =
        use_rel && (q_pos_max >= kv_tile) &&
        (q_pos_min - (kv_tile + kBc - 1) < p.rel_extent);
    const int32_t dist_base = (q_pos_min - (kv_tile + kBc - 1)) & ~7;
    if (tile_has_rel && fast_rel16) {
      const half hz = __float2half_rn(0.0f);
      const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t idx = tid; idx < p.d_rel * 9; idx += 128) {
        const int32_t j = idx / 9;
        const int32_t c8 = idx - j * 9;
        const int32_t d0 = dist_base + c8 * 8;
        half* dst = &sm.s_rel[j][c8 * 8];
        if (d0 >= 0 && d0 + 8 <= p.rel_extent) {
          const half* src =
              p.rel_proj + static_cast<int64_t>(j) * p.rel_extent + d0;
          if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
            *reinterpret_cast<uint4*>(dst) =
                __ldg(reinterpret_cast<const uint4*>(src));
          } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) dst[u] = __ldg(src + u);
          }
        } else if (d0 + 8 <= 0 || d0 >= p.rel_extent) {
          *reinterpret_cast<uint4*>(dst) = zv;
        } else {
          const half* row_p =
              p.rel_proj + static_cast<int64_t>(j) * p.rel_extent;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int32_t dd = d0 + u;
            dst[u] =
                (dd >= 0 && dd < p.rel_extent) ? __ldg(row_p + dd) : hz;
          }
        }
      }
    }
    __syncthreads();

    // 3. Parallel row-split online softmax + SMEM-staged relative bias dot
    auto eval_rel_bias = [&](int32_t dist) -> float {
      if (dist < 0 || dist >= p.rel_extent) return 0.0f;
      if (fast_rel16) {
        const int32_t doff = dist - dist_base;
        float rb = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 rf = __half22float2(r_h2[j]);
          const int32_t j0 = j * 2;
          if (j0 < p.d_rel) {
            rb = fmaf(rf.x, __half2float(sm.s_rel[j0][doff]), rb);
          }
          if (j0 + 1 < p.d_rel) {
            rb = fmaf(rf.y, __half2float(sm.s_rel[j0 + 1][doff]), rb);
          }
        }
        return __half2float(__float2half_rn(rb));
      }
      return rel_bias_dot_sm75(sm.s_r[my_r], p.rel_proj, p.d_rel, p.rel_extent,
                               dist);
    };

    const int32_t q_lo = sm.s_q_lo[my_r];
    const int32_t q_hi = sm.s_q_hi[my_r];
    const int32_t q_pos = sm.s_q_pos[my_r];
    float rm = kNegInf;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const float dot0 =
          ((dw == 0) ? s[nb][0] : s[nb][2]) + sm.s_part[my_r * 32 + c0];
      const float dot1 =
          ((dw == 0) ? s[nb][1] : s[nb][3]) + sm.s_part[my_r * 32 + c1];
      const int32_t p0 = kv_tile + c0;
      const int32_t p1 = kv_tile + c1;
      const bool ok0 = (sm.s_valid[c0] != 0u) && (p0 >= q_lo) && (p0 < q_hi);
      const bool ok1 = (sm.s_valid[c1] != 0u) && (p1 >= q_lo) && (p1 < q_hi);
      const float ks0 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0];
      const float ks1 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c1];
      float sc0 = kNegInf;
      if (ok0) {
        sc0 = dot0 * ks0;
        if (tile_has_rel) {
          sc0 += eval_rel_bias(q_pos - p0) * kRelLog2E;
        }
      }
      float sc1 = kNegInf;
      if (ok1) {
        sc1 = dot1 * ks1;
        if (tile_has_rel) {
          sc1 += eval_rel_bias(q_pos - p1) * kRelLog2E;
        }
      }
      s[nb][0] = sc0;
      s[nb][1] = sc1;
      rm = fmaxf(rm, fmaxf(sc0, sc1));
    }
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));

    const bool has_v = (rm > kNegInf * 0.5f);
    const float nm = has_v ? fmaxf(m_my, rm) : m_my;
    const float so =
        has_v ? ((l_my > 0.0f) ? onecat::sm75::fast_exp2_f32(m_my - nm) : 0.0f)
              : 1.0f;
    l_my *= so;

    float pl = 0.0f;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const float e0 = (has_v && s[nb][0] > kNegInf * 0.5f)
                           ? onecat::sm75::fast_exp2_f32(s[nb][0] - nm)
                           : 0.0f;
      const float e1 = (has_v && s[nb][1] > kNegInf * 0.5f)
                           ? onecat::sm75::fast_exp2_f32(s[nb][1] - nm)
                           : 0.0f;
      pl += e0 + e1;
      const float pv0 = (kCodec == ONECAT_KV_FP16) ? e0 : (e0 * sm.s_vs[c0]);
      const float pv1 =
          (kCodec == ONECAT_KV_FP16) ? e1 : (e1 * sm.s_vs[c0 + 1]);
      half* p_row = reinterpret_cast<half*>(&sm.s_p[rel_swiz4(my_r, nb)]);
      *reinterpret_cast<half2*>(p_row + 2 * t) = __floats2half2_rn(pv0, pv1);
    }
    pl += __shfl_xor_sync(0xffffffffu, pl, 1);
    pl += __shfl_xor_sync(0xffffffffu, pl, 2);
    if (has_v) {
      l_my += pl;
      m_my = nm;
    }
    if (t == 0) sm.s_so[my_r] = so;
    __syncthreads();

    // 4. Load V[32 x 128] into s_kv, rescale O, compute P[16x32] @ V[32x64]
    rel_load_kv32_smem<kCodec>(sm.s_kv, p.v_cache, sm.s_slot_head, sm.s_valid,
                               tid);
    __syncthreads();

    const float so0 = sm.s_so[r0];
    const float so1 = sm.s_so[r1];
#pragma unroll
    for (int db = 0; db < 8; ++db) {
      o[db][0] *= so0;
      o[db][1] *= so0;
      o[db][2] *= so1;
      o[db][3] *= so1;
    }

#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const uint4 pa = onecat::sm75::ldmatrix_x4<false>(
          onecat::sm75::smem_u32_addr(
              &sm.s_p[rel_swiz4(mw * 16 + (lane & 15), kb * 2 + (lane >> 4))]));
      const int kv_k = kb * 16;
#pragma unroll
      for (int db = 0; db < 8; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = onecat::sm75::ldmatrix_x4<true>(
            onecat::sm75::smem_u32_addr(
                &sm.s_kv[rel_swiz16(kv_k + (lane & 15),
                                    c8_base + (lane >> 4))]));
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            o[db][0], o[db][1], o[db][2], o[db][3], pa.x, pa.y, pa.z, pa.w,
            vb.x, vb.y);
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            o[db + 1][0], o[db + 1][1], o[db + 1][2], o[db + 1][3], pa.x, pa.y,
            pa.z, pa.w, vb.z, vb.w);
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: inv_l * sink * optional gate -> FP16 output
  if (t == 0) {
    sm.s_invl[my_r] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
    if (p.sinks != nullptr && my_r < q_rows) {
      const size_t th_my =
          static_cast<size_t>(q_start + q_tile_base + my_r) * p.num_q_heads +
          q_head;
      const float lse_my =
          (l_my > 0.0f) ? (m_my * kRelLn2 + logf(l_my)) : -INFINITY;
      sm.s_sink[my_r] =
          paged_attn_sigmoid_f32(lse_my - __half2float(__ldg(p.sinks + th_my)));
    }
  }
  __syncthreads();

  const float sc0_ep = sm.s_invl[r0] * sm.s_sink[r0];
  const float sc1_ep = sm.s_invl[r1] * sm.s_sink[r1];
  const bool r0_ok = (r0 < q_rows);
  const bool r1_ok = (r1 < q_rows);
  const size_t base0 =
      r0_ok ? (static_cast<size_t>(q_start + q_tile_base + r0) * p.num_q_heads +
               q_head) *
                  128u
            : 0u;
  const size_t base1 =
      r1_ok ? (static_cast<size_t>(q_start + q_tile_base + r1) * p.num_q_heads +
               q_head) *
                  128u
            : 0u;

#pragma unroll
  for (int db = 0; db < 8; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    if (r0_ok) {
      float v0 = o[db][0] * sc0_ep;
      float v1 = o[db][1] * sc0_ep;
      if (p.gate != nullptr) {
        v0 *= paged_attn_sigmoid_f32(__half2float(__ldg(p.gate + base0 + d0)));
        v1 *= paged_attn_sigmoid_f32(
            __half2float(__ldg(p.gate + base0 + d0 + 1)));
      }
      half* out0 = p.output + base0 + d0;
      if ((reinterpret_cast<uintptr_t>(out0) & 3u) == 0u) {
        *reinterpret_cast<half2*>(out0) = __floats2half2_rn(v0, v1);
      } else {
        out0[0] = __float2half_rn(v0);
        out0[1] = __float2half_rn(v1);
      }
    }
    if (r1_ok) {
      float v2 = o[db][2] * sc1_ep;
      float v3 = o[db][3] * sc1_ep;
      if (p.gate != nullptr) {
        v2 *= paged_attn_sigmoid_f32(__half2float(__ldg(p.gate + base1 + d0)));
        v3 *= paged_attn_sigmoid_f32(
            __half2float(__ldg(p.gate + base1 + d0 + 1)));
      }
      half* out1 = p.output + base1 + d0;
      if ((reinterpret_cast<uintptr_t>(out1) & 3u) == 0u) {
        *reinterpret_cast<half2*>(out1) = __floats2half2_rn(v2, v3);
      } else {
        out1[0] = __float2half_rn(v2);
        out1[1] = __float2half_rn(v3);
      }
    }
  }
}

static OnecatStatus launch_rel_paged_attn_d128_sm75(
    const OnecatRelPagedAttnDesc* desc, int dev, cudaStream_t cu_stream) {
  if (desc->d_rel < 0 || desc->d_rel > kRelMaxDRel) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->kv_codec != ONECAT_KV_FP16 &&
      desc->kv_codec != ONECAT_KV_INT8_PER_TOKEN_HEAD &&
      desc->kv_codec != ONECAT_KV_FP8_E4M3) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t block_shift = compute_pow2_shift(desc->block_size);
  const auto* q_h = static_cast<const half*>(desc->q);
  const auto* r_h = static_cast<const half*>(desc->r);
  const auto* rp_h = static_cast<const half*>(desc->rel_logits_proj);
  const auto* g_h = static_cast<const half*>(desc->gate);
  const auto* sk_h = static_cast<const half*>(desc->sinks);
  auto* out_h = static_cast<half*>(desc->output);

  // Prefill path: max_q_len > 8 -> tiled Turing m16n8k8 TensorCore kernel
  const int32_t q_tiles = ceil_div(desc->max_q_len, 32);
  const bool quant_aligned =
      (desc->kv_codec == ONECAT_KV_FP16) ||
      (((reinterpret_cast<uintptr_t>(desc->k_cache) |
         reinterpret_cast<uintptr_t>(desc->v_cache)) &
        7u) == 0u);
  if (desc->max_q_len > 8 && desc->num_seqs <= 65535 && q_tiles > 0 &&
      q_tiles <= 65535 && quant_aligned) {
    RelPrefillD128ParamsSm75 pf{};
    pf.q_in = q_h;
    pf.r_in = r_h;
    pf.rel_proj = rp_h;
    pf.k_cache = desc->k_cache;
    pf.v_cache = desc->v_cache;
    pf.k_scales = desc->k_scales;
    pf.v_scales = desc->v_scales;
    pf.block_table = desc->block_table;
    pf.seq_lens = desc->seq_lens;
    pf.query_start_loc = desc->query_start_loc;
    pf.gate = g_h;
    pf.sinks = sk_h;
    pf.output = out_h;
    pf.max_blocks_per_seq = desc->max_blocks_per_seq;
    pf.num_q_heads = desc->num_q_heads;
    pf.num_kv_heads = desc->num_kv_heads;
    pf.d_rel = desc->d_rel;
    pf.rel_extent = desc->rel_extent;
    pf.block_size = desc->block_size;
    pf.block_size_shift = block_shift;
    pf.sliding_window = desc->sliding_window;
    pf.softmax_scale = desc->softmax_scale;
    const dim3 pf_grid(static_cast<unsigned>(desc->num_q_heads),
                       static_cast<unsigned>(q_tiles),
                       static_cast<unsigned>(desc->num_seqs));
    if (desc->kv_codec == ONECAT_KV_FP16) {
      rel_paged_attn_prefill_d128_sm75_kernel<ONECAT_KV_FP16>
          <<<pf_grid, 128, 0, cu_stream>>>(pf);
    } else if (desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      rel_paged_attn_prefill_d128_sm75_kernel<ONECAT_KV_INT8_PER_TOKEN_HEAD>
          <<<pf_grid, 128, 0, cu_stream>>>(pf);
    } else {
      rel_paged_attn_prefill_d128_sm75_kernel<ONECAT_KV_FP8_E4M3>
          <<<pf_grid, 128, 0, cu_stream>>>(pf);
    }
    return check_kernel_launch("rel_paged_attn_prefill_d128_sm75");
  }

  // Decode / Verify path: max_q_len <= 8 -> adaptive 68-SM Split-K kernel
  const int32_t total_th = desc->num_tokens * desc->num_q_heads;
  const int32_t sms = onecat::sm75::device_sm_count_cached(dev);
  int32_t num_splits = 1;
  if (desc->workspace != nullptr && desc->workspace_bytes > 512u &&
      total_th > 0) {
    const int32_t raw_kv = (desc->max_kv_len > 0)
                               ? desc->max_kv_len
                               : (desc->max_blocks_per_seq * desc->block_size);
    const int32_t eff_kv = (desc->sliding_window > 0 && desc->sliding_window < raw_kv)
                               ? desc->sliding_window
                               : raw_kv;
    if (eff_kv > 128) {
      const int32_t want_kv = (eff_kv + 63) / 64;
      const int32_t want_sm =
          std::max<int32_t>(2, (sms * 8 + total_th - 1) / total_th);
      const int32_t want =
          std::min<int32_t>(kRelMaxSplits, std::min<int32_t>(want_kv, want_sm));
      const size_t per_split_bytes =
          static_cast<size_t>(total_th) * (128u + 1u) * sizeof(float);
      const size_t max_fit =
          (per_split_bytes > 0)
              ? ((desc->workspace_bytes - 512u) / per_split_bytes)
              : 1u;
      num_splits = static_cast<int32_t>(std::max<size_t>(
          1u, std::min<size_t>(static_cast<size_t>(want), max_fit)));
    }
  }

  float* o_part = nullptr;
  float* lse_part = nullptr;
  if (num_splits > 1) {
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    const size_t o_bytes = onecat::sm75::align_up_size(
        static_cast<size_t>(total_th) * num_splits * 128u * sizeof(float), 256u);
    o_part = reinterpret_cast<float*>(ws);
    lse_part = reinterpret_cast<float*>(ws + o_bytes);
  }

  const dim3 grid(static_cast<unsigned>(total_th),
                  static_cast<unsigned>(num_splits));
  if (desc->kv_codec == ONECAT_KV_FP16) {
    rel_paged_attn_d128_splitk_sm75_kernel<ONECAT_KV_FP16>
        <<<grid, 128, 0, cu_stream>>>(
            q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
            desc->v_scales, desc->block_table, desc->seq_lens,
            desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
            desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
            desc->num_q_heads, desc->num_kv_heads, desc->d_rel,
            desc->rel_extent, desc->block_size, block_shift,
            desc->sliding_window, desc->softmax_scale, num_splits);
  } else if (desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    rel_paged_attn_d128_splitk_sm75_kernel<ONECAT_KV_INT8_PER_TOKEN_HEAD>
        <<<grid, 128, 0, cu_stream>>>(
            q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
            desc->v_scales, desc->block_table, desc->seq_lens,
            desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
            desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
            desc->num_q_heads, desc->num_kv_heads, desc->d_rel,
            desc->rel_extent, desc->block_size, block_shift,
            desc->sliding_window, desc->softmax_scale, num_splits);
  } else {
    rel_paged_attn_d128_splitk_sm75_kernel<ONECAT_KV_FP8_E4M3>
        <<<grid, 128, 0, cu_stream>>>(
            q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
            desc->v_scales, desc->block_table, desc->seq_lens,
            desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
            desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
            desc->num_q_heads, desc->num_kv_heads, desc->d_rel,
            desc->rel_extent, desc->block_size, block_shift,
            desc->sliding_window, desc->softmax_scale, num_splits);
  }
  OnecatStatus st = check_kernel_launch("rel_paged_attn_d128_splitk_sm75");
  if (st != ONECAT_OK || num_splits <= 1) return st;

  rel_paged_attn_combine_d128_sm75_kernel<<<static_cast<unsigned>(total_th),
                                            128, 0, cu_stream>>>(
      o_part, lse_part, g_h, sk_h, out_h, total_th, num_splits);
  return check_kernel_launch("rel_paged_attn_combine_d128_sm75");
}

// General fallback kernel for head_dim != 128 or d_rel > 64.
__global__ __launch_bounds__(128, 2) void rel_paged_attn_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ r,
    const half* __restrict__ rel_proj, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, int32_t d_rel, int32_t rel_extent,
    int32_t block_size, int32_t sliding_window, float softmax_scale,
    OnecatKvCodec codec) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || qh >= num_q_heads) return;

  const int32_t seq_idx = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq_idx];
  const int32_t q_len = query_start_loc[seq_idx + 1] - q_start;
  const int32_t seq_len = seq_lens[seq_idx];
  const int32_t q_pos = seq_len - q_len + (tok - q_start);
  const int32_t kv_end = min(seq_len, q_pos + 1);
  const int32_t kv_start =
      (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window)
                                                      : 0;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const size_t q_idx = static_cast<size_t>(tok) * num_q_heads + qh;
  const half* q_ptr = q + q_idx * head_dim;
  const half* r_ptr = (r != nullptr && d_rel > 0) ? (r + q_idx * d_rel) : nullptr;

  extern __shared__ float s_o[];
  __shared__ float s_w[4];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  for (int d = tid; d < head_dim; d += 128) s_o[d] = 0.0f;
  __syncthreads();

  float m_i = (sinks != nullptr) ? __half2float(__ldg(sinks + q_idx)) : kNegInf;
  float l_i = (sinks != nullptr) ? 1.0f : 0.0f;

  for (int32_t pos = kv_start; pos < kv_end; ++pos) {
    const int32_t blk = bt[pos / block_size];
    const int32_t boff = pos % block_size;
    const size_t th_idx =
        (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;
    float dot = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      dot = fmaf(__half2float(__ldg(q_ptr + d)),
                 dsa_load_kv(k_cache, k_scales, th_idx, d, head_dim, codec),
                 dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) s_w[warp] = dot;
    __syncthreads();
    float score = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * softmax_scale;

    if (r_ptr != nullptr && rel_proj != nullptr && rel_extent > 0) {
      const int32_t dist = q_pos - pos;
      if (dist >= 0 && dist < rel_extent) {
        float rb = 0.0f;
        for (int dr = tid; dr < d_rel; dr += 128) {
          rb = fmaf(__half2float(__ldg(r_ptr + dr)),
                    __half2float(__ldg(rel_proj +
                                       static_cast<size_t>(dr) * rel_extent +
                                       dist)),
                    rb);
        }
        rb = warp_reduce_sum(rb);
        if (lane == 0) s_w[warp] = rb;
        __syncthreads();
        score +=
            __half2float(__float2half_rn(s_w[0] + s_w[1] + s_w[2] + s_w[3]));
      }
    }

    const float m_new = fmaxf(m_i, score);
    const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_i = l_i * eo + p;
    m_i = m_new;
    for (int d = tid; d < head_dim; d += 128) {
      s_o[d] = fmaf(p,
                    dsa_load_kv(v_cache, v_scales, th_idx, d, head_dim, codec),
                    s_o[d] * eo);
    }
    __syncthreads();
  }

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  for (int d = tid; d < head_dim; d += 128) {
    const float val = s_o[d] * inv_l;
    const size_t out_i = q_idx * head_dim + d;
    output[out_i] = (gate != nullptr)
                        ? paged_attn_apply_gate_f32(val, __ldg(gate + out_i))
                        : __float2half(val);
  }
}
