// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 MoE (Router, NVFP4/FP8/MXFP4 Grouped & Skinny MoE)
// SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 4: MoE (Router, Permute, NVFP4/FP8/MXFP4 Grouped & Skinny MoE)
// ============================================================================

typedef struct OnecatMoeRouterDesc {
  const void* logits;         // [num_tokens, num_experts] FP16 or FP32
  const void* e_score_bias;   // Optional [num_experts] FP32 (DeepSeek noaux_tc)
  int32_t* out_expert_ids;    // [num_tokens, top_k]
  float* out_expert_weights;  // [num_tokens, top_k]
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t scoring_func;  // 0 = softmax, 1 = sigmoid, 2 = sqrtsoftplus
  bool norm_topk_prob;
  float routed_scaling_factor;
  bool logits_fp32;
} OnecatMoeRouterDesc;

OnecatStatus onecat_moe_router_topk(const OnecatMoeRouterDesc* desc,
                                    OnecatStream stream);

typedef struct OnecatMoeFusedDesc {
  const void* hidden_states;  // [num_tokens, hidden_size] FP16
  const void* w13_codes;      // [num_experts, 2*inter, hidden] quantized
  const void* w13_scales;
  const void* w2_codes;  // [num_experts, hidden, inter] quantized
  const void* w2_scales;
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;  // <= 0 disables clamp (DSv4.1 uses 10.0)
  OnecatQuantLayout layout;
  int32_t block_n;
  int32_t block_k;
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
} OnecatMoeFusedDesc;

OnecatStatus onecat_moe_fused_forward(OnecatSession sess,
                                      const OnecatMoeFusedDesc* desc,
                                      OnecatStream stream);

OnecatStatus onecat_moe_fused_forward_fp32(OnecatSession sess,
                                           const OnecatMoeFusedDesc* desc,
                                           OnecatStream stream);

OnecatStatus onecat_moe_fp8_block128_prefill(
    OnecatSession sess, const OnecatMoeFusedDesc* desc, OnecatStream stream);

// ---- Wave-2 MoE: Skinny FP8 QPN8 + Fused Router-Shared-Plan ----
OnecatStatus onecat_moe_fp8_qpn8_prepack(const void* src_qweight,
                                         void* dst_qcodes, int32_t num_experts,
                                         int32_t n, int32_t k,
                                         OnecatStream stream);

OnecatStatus onecat_moe_fp8_prescale_f32_to_f16(const float* src_scale_inv,
                                                void* dst_scale_f16,
                                                int32_t count,
                                                OnecatStream stream);

typedef struct OnecatMoeSkinnyW13Desc {
  const void* x;
  const void* w13_qcodes;
  const void* w13_scales_f16;
  const int32_t* perm;
  const int32_t* gids;
  const int32_t* goff;
  void* inter_slots;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t inter_size;
  int32_t top_k;        // <= 0 defaults to 8
  float swiglu_limit;
} OnecatMoeSkinnyW13Desc;

OnecatStatus onecat_moe_skinny_fp8_w13_silu(
    const OnecatMoeSkinnyW13Desc* desc, OnecatStream stream);

/* Bytes of the arrival counters the W2 of up to 8 rows (onecat_moe_skinny_fp8_w2_fused[_hcx],
 * onecat_moe_skinny_nvfp4_w2) needs for this model shape (0: the shape needs none). That route sums the
 * expert outputs in the launch that computes them: it keeps them in `workspace`, which must hold
 * 8 * (top_k + 1) * hidden_size halves for every num_tokens (without a shared expert 8 * top_k *
 * hidden_size), and the last block to arrive sums a tile. The counters are zero at allocation; every
 * completed launch leaves them at zero, so they need no clearing between calls. The ops keep no global
 * state: every stream or session that can run them concurrently on a card passes its own workspace and
 * counters. */
size_t onecat_moe_skinny_w2_counter_bytes(int32_t hidden_size, int32_t inter_size,
                                          int32_t top_k);

typedef struct OnecatMoeSkinnyW2Desc {
  void* p2p_ll_handle;  // Optional P2P-LL handle for direct-push HCX (NULL disables)
  const void* inter_slots;
  const void* w2_qcodes;
  const void* w2_scales_f16;
  const float* topk_weights;
  const int32_t* perm;
  const int32_t* gids;
  const int32_t* goff;
  const void* hidden_x;
  const void* shared_act;
  const void* shared_down_w;
  const void* shared_gate_w;
  void* output;
  void* workspace;         // W2 scratch, 16-byte aligned (NULL -> fallback; up to 8 rows need it)
  size_t workspace_bytes;  // Size in bytes of `workspace`
  int32_t num_tokens;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t inter_size;   // <= 0 defaults to 128
  int32_t top_k;        // <= 0 defaults to 8 (must be <= 32)
  int32_t num_experts;  // <= 0 defaults to S = num_tokens * top_k
  void* tile_counters;  // onecat_moe_skinny_w2_counter_bytes, zero at allocation
  size_t tile_counter_bytes;
} OnecatMoeSkinnyW2Desc;

OnecatStatus onecat_moe_skinny_fp8_w2_fused(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyPrefillDesc {
  const void* x;
  const void* w13_qcodes;
  const void* w13_scales_f16;
  const void* w2_qcodes;
  const void* w2_scales_f16;
  const int32_t* topk_ids;
  const float* topk_weights;
  const void* shared_out;
  const void* shared_gate_logits;
  void* output;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t inter_size;
  float swiglu_limit;
} OnecatMoeSkinnyPrefillDesc;

OnecatStatus onecat_moe_skinny_fp8_prefill(
    const OnecatMoeSkinnyPrefillDesc* desc, OnecatStream stream);

OnecatStatus onecat_router_pack_fp16_weights(const void* src_rw, void* dst_rw,
                                             const void* src_sw, void* dst_sw,
                                             OnecatStream stream);

/* Bytes of caller scratch onecat_moe_router_plan_shared_up needs for this model shape (0: none), enough
 * for every num_tokens. The scratch is zero at allocation and holds the arrival counter of the
 * launches that end in one merging block; every completed launch leaves the counter at zero, so it needs
 * no clearing between calls. The op keeps no global state: every stream or session that can run it
 * concurrently on a card passes its own scratch. */
size_t onecat_moe_router_scratch_bytes(int32_t num_experts, int32_t hidden_size,
                                       int32_t shared_inter, int32_t top_k);

typedef struct OnecatMoeRouterPlanDesc {
  const void* x;
  const void* rw_packed;
  const void* sw_packed;
  void* router_out;
  void* shared_out;
  float* weights;
  int32_t* perm;
  int32_t* gids;
  int32_t* goff;
  int32_t num_tokens;
  int32_t num_experts;   // <= 0 defaults to 256
  int32_t hidden_size;   // <= 0 defaults to 2048
  int32_t shared_inter;  // <= 0 defaults to 128
  int32_t top_k;         // <= 0 defaults to 8
  void* scratch;         // onecat_moe_router_scratch_bytes, zero at allocation, 16-byte aligned
  size_t scratch_bytes;
} OnecatMoeRouterPlanDesc;

OnecatStatus onecat_moe_router_plan_shared_up(
    const OnecatMoeRouterPlanDesc* desc, OnecatStream stream);

// ---- Wave-3 MoE: HCX-Fused FP8 Skinny W2, Native MXFP4 QPN MoE & Router ----
OnecatStatus onecat_moe_skinny_fp8_w2_fused_hcx(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeMxfp4PrepackDesc {
  void* codes_inout;
  void* scales_inout;
  float* gscales_out;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_experts;
  int32_t n_rows;
  int32_t k_cols;
} OnecatMoeMxfp4PrepackDesc;

OnecatStatus onecat_moe_mxfp4_qpn_prepack(OnecatSession sess,
                                          const OnecatMoeMxfp4PrepackDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatMoeMxfp4ForwardDesc {
  const void* hidden_states;
  const void* w13_qcodes;
  const void* w13_qscales;
  const float* w13_gscales;
  const void* w2_qcodes;
  const void* w2_qscales;
  const float* w2_gscales;
  const int32_t* expert_ids;
  const float* expert_weights;
  const void* shared_out_fp16;
  OnecatEvent shared_done_event;  // Optional event for overlap variant (NULL otherwise)
  float* output_fp32;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;
} OnecatMoeMxfp4ForwardDesc;

OnecatStatus onecat_moe_mxfp4_qpn_forward_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_ar_fp32(
    OnecatSession sess, OnecatComm comm, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    const int32_t* pre_perm, const int32_t* pre_gids, const int32_t* pre_goff,
    float* w2_part_out_fp32, OnecatStream stream);

OnecatStatus onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    const int32_t* pre_perm, const int32_t* pre_gids, const int32_t* pre_goff,
    const void* shared_dn_codes, const float* shared_dn_scales,
    const void* shared_mid_fp16, int32_t shared_block_n, int32_t shared_block_k,
    float* w2_part_out_fp32, OnecatStream stream);

typedef struct OnecatMoeRouterSqrtSpDesc {
  const float* logits_fp32;   // Top-K variant (NULL for GEMV variant)
  const void* x_fp16;         // GEMV variant (NULL for Top-K variant)
  const void* w_fp16;         // GEMV variant (NULL for Top-K variant)
  const float* bias_fp32;
  float* ws_scores_fp32;      // GEMV variant scratch
  int32_t* out_ids;
  float* out_weights;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;        // GEMV variant only
  int32_t top_k;
  float routed_scaling_factor;
  bool norm_topk_prob;
} OnecatMoeRouterSqrtSpDesc;

OnecatStatus onecat_moe_router_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream);

OnecatStatus onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream);

OnecatStatus onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, int32_t* out_perm, int32_t* out_gids,
    int32_t* out_goff, OnecatStream stream);

OnecatStatus onecat_moe_shared_gu_router_plan_sqrtsp_m8(
    OnecatSession sess, const OnecatMoeRouterSqrtSpDesc* router_desc,
    const void* shared_gu_codes, const float* shared_gu_scales,
    void* shared_mid_fp16, float* ws_sh_part_fp32, size_t ws_sh_bytes,
    int32_t shared_inter, int32_t block_n, int32_t block_k, float swiglu_limit,
    int32_t* out_perm, int32_t* out_gids, int32_t* out_goff,
    OnecatStream stream);

OnecatStatus onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
    OnecatSession sess, OnecatComm comm,
    const OnecatMoeRouterSqrtSpDesc* router_desc, const void* shared_gu_codes,
    const float* shared_gu_scales, void* shared_mid_fp16,
    float* ws_sh_part_fp32, size_t ws_sh_bytes, int32_t shared_inter,
    int32_t block_n, int32_t block_k, float swiglu_limit, int32_t* out_perm,
    int32_t* out_gids, int32_t* out_goff, OnecatStream stream);

// ---- Wave-F1 Unified MoE WNA16 (AWQ / GPTQ / W4A16 / W8A16) ----
typedef struct OnecatMoeWna16Desc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_qweight;      // [num_experts, 2*inter, hidden/(8/bits)]
  const void* w13_scales;       // [num_experts, 2*inter, hidden/group_size] FP16
  const void* w13_qzeros;       // Optional
  const void* w2_qweight;       // [num_experts, hidden, inter/(8/bits)]
  const void* w2_scales;        // [num_experts, hidden, inter/group_size] FP16
  const void* w2_qzeros;        // Optional
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  int32_t bits;                 // 4 or 8
  int32_t group_size;           // 32, 64, 128, or -1
  bool has_zero_point;
  bool zeros_are_fp16;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatQuantLayout layout;     // ROW_MAJOR, AWQ_QPN, or MARLIN
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
} OnecatMoeWna16Desc;

OnecatStatus onecat_moe_wna16_forward(OnecatSession sess,
                                      const OnecatMoeWna16Desc* desc,
                                      OnecatStream stream);

// ---- Wave-F1 Full 15-Format Native GGUF MoE (__dp4a + Fused SwiGLU->Q8_1) ----
typedef struct OnecatMoeGgufDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden_blocks] raw GGML
  const void* w2_weight;        // [num_experts, hidden, inter_blocks] raw GGML
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatGgmlType w13_type;      // Supports mixed quant (e.g. w13=IQ3_S, w2=IQ4_XS/Q4_K)
  OnecatGgmlType w2_type;
} OnecatMoeGgufDesc;

OnecatStatus onecat_moe_gguf_forward(OnecatSession sess,
                                     const OnecatMoeGgufDesc* desc,
                                     OnecatStream stream);

// ---- Wave-2.2.1 Native NVFP4 Skinny & Grouped MoE (Decode + Prefill) ----
// Scale format of the NVFP4 expert block scales (`scale_format` field of the
// descriptors below). 0 = FP8 E4M3 raster, one byte per 16 weights (default).
// 1 = six-bit planes in the card order (base + 6-bit delta per row; as many
// bytes per expert as the raw planes, about a quarter fewer than the FP8
// raster; layouts: sm70 kernels/moe/skinny_moe_nvfp4_s6.cuh, sm75
// kernels/moe/moe_fp4_scales_sm75.cuh). A kernel that cannot read a format
// returns ONECAT_ERR_INVALID_ARG.
#define ONECAT_NVFP4_SCALES_FP8 0
#define ONECAT_NVFP4_SCALES_S6_PLANES 1

typedef struct OnecatMoeNvfp4PrepackDesc {
  const void* raw_codes;   // [num_experts, n_rows, k_cols/2] uint8 RAW E2M1
  const void* raw_scales;  // [num_experts, n_rows, k_cols/16] uint8 FP8 E4M3FN
  void* dst_qcodes;        // QPN2 [E, N/32, K/16, 32] uint2 (or VEC4 interleaved)
  void* dst_qscales;       // QPN2 [E, N/32, K/16, 32] uint8 (or VEC4 uint32)
  int32_t num_experts;
  int32_t n_rows;          // Full N (W13: 2 * inter_size; W2: hidden_size)
  int32_t k_cols;
  bool vec4_interleaved;   // true = gate+up VEC4 (W13) or K-pair VEC4 (W2)
  bool is_w13;             // Only used when vec4_interleaved=true
  int32_t scale_format;    // ONECAT_NVFP4_SCALES_*: format of raw_scales AND of
                           // dst_qscales. 0 = FP8 raster; 1 = raw six-bit planes
                           // (crates/onecat-weights/src/scale_planes.rs) in,
                           // card-order planes out (same size per expert as the
                           // raw planes); sm70 needs the VEC4 layout, sm75
                           // writes the QPN2 lane order and needs
                           // k_cols % 256 == 0
} OnecatMoeNvfp4PrepackDesc;

OnecatStatus onecat_moe_nvfp4_qpn_prepack(
    const OnecatMoeNvfp4PrepackDesc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyNvfp4W13Desc {
  const void* x;               // [num_tokens, hidden_size] FP16
  const void* w13_qcodes;      // QPN2 (or VEC4) packed E2M1 codes
  const void* w13_qscales;     // QPN2 (or VEC4) FP8 E4M3FN scales
  const float* w13_gscales;    // Optional [num_experts] FP32 global scales
  float w13_global_scale_host; // Applied when w13_gscales == NULL
  const int32_t* perm;         // [S] sorted slot indices
  const int32_t* gids;         // [max_groups] active expert IDs
  const int32_t* goff;         // [max_groups + 1] CSR group offsets
  void* inter_slots;           // [S, inter_size] FP16 SwiGLU output
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;
  int32_t inter_size;
  int32_t top_k;
  float swiglu_limit;          // <= 0 disables clamp
  bool vec4_interleaved;       // true = VEC4 gate+up interleaved layout
  int32_t scale_format;        // ONECAT_NVFP4_SCALES_* of w13_qscales
} OnecatMoeSkinnyNvfp4W13Desc;

OnecatStatus onecat_moe_skinny_nvfp4_w13_swiglu(
    const OnecatMoeSkinnyNvfp4W13Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyNvfp4W2Desc {
  void* p2p_ll_handle;         // Optional P2P-LL handle for direct-push HCX
  const void* inter_slots;     // [S, inter_size] FP16
  const void* w2_qcodes;       // QPN2 (or VEC4) packed E2M1 codes
  const void* w2_qscales;      // QPN2 (or VEC4) FP8 E4M3FN scales
  const float* w2_gscales;     // Optional [num_experts] FP32 global scales
  float w2_global_scale_host;  // Applied when w2_gscales == NULL
  const float* topk_weights;   // [num_tokens, top_k] FP32 routing weights
  const int32_t* perm;         // [S] sorted slot indices
  const int32_t* gids;         // [max_groups] active expert IDs
  const int32_t* goff;         // [max_groups + 1] CSR group offsets
  const void* hidden_x;        // Optional [num_tokens, hidden_size] FP16
  const void* shared_act;      // Optional [num_tokens, inter_size] FP16
  const void* shared_down_w;   // Optional [hidden_size, inter_size] FP16
  const void* shared_gate_w;   // Optional [hidden_size] FP16
  void* output;                // [num_tokens, hidden_size] FP16
  void* workspace;             // W2 scratch, 16-byte aligned (NULL -> fallback; up to 8 rows need it)
  size_t workspace_bytes;      // Size in bytes of `workspace`
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t inter_size;
  int32_t top_k;
  int32_t num_experts;
  bool vec4_packed;            // true = K-pair VEC4 QPN2 layout
  void* tile_counters;         // onecat_moe_skinny_w2_counter_bytes, zero at allocation
  size_t tile_counter_bytes;
  int32_t scale_format;        // ONECAT_NVFP4_SCALES_* of w2_qscales
} OnecatMoeSkinnyNvfp4W2Desc;

OnecatStatus onecat_moe_skinny_nvfp4_w2(
    const OnecatMoeSkinnyNvfp4W2Desc* desc, OnecatStream stream);

// Workspace bytes with which onecat_moe_nvfp4_grouped_forward of the answering library runs
// `num_tokens` tokens (QPN2 or RAW) as with any larger workspace: same kernels, and no smaller
// chunks or column strips. It does not shrink as num_tokens grows, so the size for the largest
// step serves every shorter one. 0 for an argument that is not positive.
size_t onecat_moe_nvfp4_grouped_workspace_bytes(int32_t num_tokens, int32_t num_experts,
                                                int32_t top_k, int32_t hidden_size,
                                                int32_t intermediate_size);

typedef struct OnecatMoeNvfp4GroupedDesc {
  const void* hidden_states;      // [num_tokens, hidden_size] FP16
  const void* w13_codes;          // [E, ...] RAW or QPN2 (or VEC4) NVFP4 codes
  const void* w13_scales;         // [E, ...] FP8 E4M3FN scales
  const float* w13_gscales;       // Optional [E] FP32 global scales
  float w13_global_scale_host;    // Applied when w13_gscales == NULL
  const void* w2_codes;           // [E, ...] RAW or QPN2 (or VEC4) NVFP4 codes
  const void* w2_scales;          // [E, ...] FP8 E4M3FN scales
  const float* w2_gscales;        // Optional [E] FP32 global scales
  float w2_global_scale_host;     // Applied when w2_gscales == NULL
  const int32_t* expert_ids;      // [num_tokens, top_k]
  const float* expert_weights;    // [num_tokens, top_k]
  const void* shared_out;         // Optional [num_tokens, hidden_size] FP16
  const void* shared_gate_logits; // Optional [num_tokens] FP16 (NULL -> ungated)
  void* output;                   // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;             // <= 0 disables clamp
  OnecatQuantLayout layout;       // NVFP4_RAW or NVFP4_QPN2
  bool vec4_interleaved;          // true = VEC4 QPN2 layout for W13 & W2
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
  int32_t scale_format;           // ONECAT_NVFP4_SCALES_* of w13_scales and w2_scales
} OnecatMoeNvfp4GroupedDesc;

OnecatStatus onecat_moe_nvfp4_grouped_forward(
    OnecatSession sess, const OnecatMoeNvfp4GroupedDesc* desc,
    OnecatStream stream);

// ---- Wave-2.2.1 Dense FP16 / BF16 MoE Forward (Zero BF16 Overflow) ----
typedef struct OnecatMoeDenseDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden] FP16 or BF16
  const void* w2_weight;        // [num_experts, hidden, inter] FP16 or BF16
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16 or FP32
  void* workspace;              // Scratch [num_tokens * top_k * inter * 2] bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatDtype weight_dtype;     // ONECAT_DTYPE_FP16 or ONECAT_DTYPE_BF16
  bool out_fp32;
} OnecatMoeDenseDesc;

OnecatStatus onecat_moe_dense_forward(OnecatSession sess,
                                      const OnecatMoeDenseDesc* desc,
                                      OnecatStream stream);

// ---- Wave-2.2.4 GPU-Resident FP16 GeGLU MoE (CUDA-Graph Capturable) ----
// Optional `per_expert_scale` ([num_experts] FP32 device pointer, NULL = 1.0f).
OnecatStatus onecat_moe_fp16_geglu_forward(OnecatSession sess,
                                           const OnecatMoeDenseDesc* desc,
                                           const float* per_expert_scale,
                                           OnecatStream stream);

// ---- Softcapped SwiGLU MoE (NVFP4 RAW & Dense FP16/BF16) ----
// Exact formula: (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
typedef struct OnecatMoeNvfp4SoftcapDesc {
  const void* hidden_states;      // [num_tokens, hidden_size] FP16
  const void* w13_codes;          // [E, 2*inter, hidden/2] uint8 NVFP4 RAW
  const void* w13_scales;         // [E, 2*inter, hidden/16] FP8 E4M3FN
  const float* w13_gscales;       // Optional [E] FP32 global scales
  float w13_global_scale_host;    // Applied when w13_gscales == NULL
  const void* w2_codes;           // [E, hidden, inter/2] uint8 NVFP4 RAW
  const void* w2_scales;          // [E, hidden, inter/16] FP8 E4M3FN
  const float* w2_gscales;        // Optional [E] FP32 global scales
  float w2_global_scale_host;     // Applied when w2_gscales == NULL
  const int32_t* expert_ids;      // [num_tokens, top_k]
  const float* expert_weights;    // [num_tokens, top_k]
  void* output;                   // [num_tokens, hidden_size] FP16
  void* workspace;                // Scratch >= num_tokens * top_k * inter * 2 bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float gate_softcap;             // <= 0 disables gate tanh softcap
  float up_softcap;               // <= 0 disables up tanh softcap
  OnecatQuantLayout layout;       // ONECAT_LAYOUT_NVFP4_RAW
} OnecatMoeNvfp4SoftcapDesc;

OnecatStatus onecat_moe_nvfp4_softcap_forward(
    OnecatSession sess, const OnecatMoeNvfp4SoftcapDesc* desc,
    OnecatStream stream);

typedef struct OnecatMoeDenseSoftcapDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden] FP16 or BF16
  const void* w2_weight;        // [num_experts, hidden, inter] FP16 or BF16
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16 or FP32
  void* workspace;              // Scratch >= num_tokens * top_k * inter * 2 bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float gate_softcap;           // <= 0 disables gate tanh softcap
  float up_softcap;             // <= 0 disables up tanh softcap
  OnecatDtype weight_dtype;     // ONECAT_DTYPE_FP16 or ONECAT_DTYPE_BF16
  bool out_fp32;
} OnecatMoeDenseSoftcapDesc;

OnecatStatus onecat_moe_dense_softcap_forward(
    OnecatSession sess, const OnecatMoeDenseSoftcapDesc* desc,
    OnecatStream stream);

// ---- Non-Gated 2-Matrix Clamped-ReLU^2 Latent MoE (QPN MXFP4 / NVFP4) ----
// Exact activation: a = max(limit > 0 ? limit * tanh(y / limit) : y, 0)^2.
// Computes out[t] = sum_k expert_weights[t, k] * (W2[e] @ a(W1[e] @ x[t])).
typedef struct OnecatMoeMxfp4LatentDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w1_qcodes;        // QPN [E, I/32, H/16, 32] uint2 (non-gated)
  const void* w1_qscales;       // QPN [E, I/32, H/32 (MXFP4) or H/16 (NVFP4), 32] uint8
  const float* w1_gscales;      // [E] FP32 per-expert global scales (NULL => 1.0f in NVFP4)
  const void* w2_qcodes;        // QPN [E, H/32, I/16, 32] uint2
  const void* w2_qscales;       // QPN [E, H/32, I/32 (MXFP4) or I/16 (NVFP4), 32] uint8
  const float* w2_gscales;      // [E] FP32 per-expert global scales (NULL => 1.0f in NVFP4)
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k] (normalized * routed_scale)
  void* output;                 // [num_tokens, hidden_size] FP16 (or FP32 if out_fp32)
  void* workspace;              // Scratch workspace (CUDA-Graph safe, 0 allocs)
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;          // Latent dim (H % 64 == 0)
  int32_t intermediate_size;    // Per-rank expert intermediate dim (I % 64 == 0)
  float clamp_limit;            // > 0: limit * tanh(x / limit) before ReLU^2; <= 0: ReLU^2
  int32_t scale_mode;           // 0 = MXFP4_E8M0_32, 1 = NVFP4_FP8_16
  bool out_fp32;                // false = FP16 output, true = FP32 output
  bool defer_route_sum;         // Decode (M<=16) only: write FP32 [M*top_k, H] to output, skip sum
  const float* router_logits_fp32;  // Optional [M, E] FP32: fuse sigmoid-bias topk + route plan
  const float* router_biases;       // Optional [E] FP32 score-space biases
  int32_t* out_expert_ids;          // Required [M, top_k] when router_logits_fp32 != NULL
  float* out_expert_weights;        // Required [M, top_k] when router_logits_fp32 != NULL
  float routed_scale;               // Applied when router_logits_fp32 != NULL
  const void* trellis_codebooks;    // scale_mode=2: fp16 [4096] LUT for this layer's rate
  int32_t trellis_rate_id;          // scale_mode=2: 0=rtr2 .. 4=rtr3
  int32_t trellis_words_per_sg;     // scale_mode=2: uint32 words per 32-column group
  int32_t trellis_w2_bit_offset;    // scale_mode=2: TP bit offset into W2 row streams
  const void* trellis_inter_gathered;  // scale_mode=2 phase 2: [tp][S][I_local] FP16 blocks
  int32_t trellis_phase;            // scale_mode=2: 0=full (TP=1), 1=W1 phase, 2=W2 phase
  int32_t trellis_tp_rank;          // scale_mode=2 phase 2: rank slice to emit
  int32_t trellis_tp_size;          // scale_mode=2 phase 2: gathered block count
} OnecatMoeMxfp4LatentDesc;

OnecatStatus onecat_moe_mxfp4_qpn_latent_forward(
    const OnecatMoeMxfp4LatentDesc* desc, OnecatStream stream);

// ---- LookAtMyQuant 32GB Row-Trellis 2..3 bit -> QPN lane prepack ----
typedef struct OnecatMoeTrellisPrepackDesc {
  const void* raw_w1_codes;    // [E, I, words_per_row] int32
  const void* raw_w1_scales;   // [E, I] fp16
  const void* raw_w2_codes;    // [E, H, words_per_row] int32
  const void* raw_w2_scales;   // [E, H] fp16
  void* dst_w1_codes;          // [E, I/32, K/32, 32, W] int32
  void* dst_w1_scales;         // [E, I/32, 32] fp16
  void* dst_w2_codes;          // [E, H/32, I/32, 32, W] int32
  void* dst_w2_scales;         // [E, H/32, 32] fp16
  int32_t num_experts;
  int32_t hidden_size;         // H (latent)
  int32_t intermediate_size;   // I (per-rank)
  int32_t rate_id;             // 0..4
} OnecatMoeTrellisPrepackDesc;

OnecatStatus onecat_moe_trellis_qpn_prepack(
    const OnecatMoeTrellisPrepackDesc* desc, OnecatStream stream);


// ---- Interleaved Gate/Up QPN_GU Repack, Cooperative Router & Fused AtomF32 MoE ----

typedef struct OnecatMoeMxfp4QpnGuRepackDesc {
  void* qcodes;                   // In-place [num_experts, 2*I, K/2] QPN -> QPN_GU
  void* qscales;                  // In-place [num_experts, 2*I, K/32] QPN -> QPN_GU
  void* workspace;                // Scratch >= 1 expert codes + scales
  size_t workspace_bytes;
  int32_t num_experts;
  int32_t intermediate_size;
  int32_t hidden_size;
} OnecatMoeMxfp4QpnGuRepackDesc;

OnecatStatus onecat_moe_mxfp4_qpngu_repack(
    const OnecatMoeMxfp4QpnGuRepackDesc* desc, OnecatStream stream);

typedef struct OnecatMoeFp8Qpn8GuRepackDesc {
  void* qpn8_codes;               // In-place [2*I, K] FP8 QPN8 -> QPN8_GU
  void* workspace;                // Scratch >= 2*I*K bytes
  size_t workspace_bytes;
  int32_t intermediate_size;
  int32_t hidden_size;
} OnecatMoeFp8Qpn8GuRepackDesc;

OnecatStatus onecat_moe_fp8_qpn8gu_repack(
    const OnecatMoeFp8Qpn8GuRepackDesc* desc, OnecatStream stream);

typedef struct OnecatMoeRouterCoopPlanDesc {
  const void* hidden_fp16;        // [num_tokens, hidden_size] FP16
  const void* gate_weight_fp16;   // [num_experts, hidden_size] FP16
  const float* bias_fp32;         // [num_experts] FP32 score-space biases
  float* ws_logits_zeroed;        // Pre-zeroed [num_tokens_max, num_experts] FP32 (self-zeroing)
  uint32_t* ctrl_zeroed;          // Pre-zeroed [4] uint32 control block (self-resetting)
  int32_t* out_ids;               // [num_tokens, top_k]
  float* out_weights;             // [num_tokens, top_k]
  int32_t* out_perm;              // [num_tokens * top_k]
  int32_t* out_gids;              // [num_tokens * top_k]
  int32_t* out_goff;              // [num_tokens * top_k + 1]
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t num_experts;
  int32_t top_k;
  float routed_scale;
} OnecatMoeRouterCoopPlanDesc;

OnecatStatus onecat_moe_router_sigmoid_topk_plan_fp16(
    const OnecatMoeRouterCoopPlanDesc* desc, OnecatStream stream);

typedef struct OnecatMoeMxfp4QpnGuForwardDesc {
  const void* w13_qcodes_qpngu;   // [E, 2*I, K/2] QPN_GU
  const void* w13_qscales_qpngu;  // [E, 2*I, K/32] QPN_GU
  const float* w13_gscales;       // [E] FP32
  const void* w2_qcodes_qpn;      // [E, H, I/2] QPN
  const void* w2_qscales_qpn;     // [E, H, I/32] QPN
  const float* w2_gscales;        // [E] FP32
  const void* hidden_fp16;        // [num_tokens, hidden_size] FP16
  const int32_t* expert_ids;      // [num_tokens, top_k] (used when perm == NULL / M > 16)
  const float* expert_weights;    // [num_tokens, top_k]
  const int32_t* perm;            // Optional pre-planned [S] (decode M <= 16)
  const int32_t* gids;            // Optional pre-planned [S]
  const int32_t* goff;            // Optional pre-planned [S + 1]
  const void* shared_out_fp16;    // Optional [num_tokens, H] FP16 (prefill M > 16)
  float* moe_out_f32;             // [num_tokens, H] FP32 (pre-zeroed for M <= 16 AtomF32)
  void* workspace;                // Scratch workspace
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;
} OnecatMoeMxfp4QpnGuForwardDesc;

OnecatStatus onecat_moe_mxfp4_qpngu_forward_f32(
    OnecatSession sess, const OnecatMoeMxfp4QpnGuForwardDesc* desc,
    OnecatStream stream);

typedef struct OnecatMoeFp8Qpn8GuSharedDesc {
  const void* gu_qpn8gu_codes;    // [2*I, H] FP8 QPN8_GU
  const float* gu_scales;         // [2*I] FP32 per-channel scales
  const void* dn_qpn8_codes;      // [H, I] FP8 QPN8
  const float* dn_scales;         // [H] FP32 per-channel scales
  const void* input_fp16;         // [num_tokens, H] FP16
  float* ws_gu_atom_zeroed;       // Pre-zeroed [M_max, 2*I] FP32 (self-zeroing, M <= 16)
  uint32_t* tile_done_zeroed;     // Pre-zeroed [I/16] uint32 (self-resetting, M <= 16)
  void* mid_fp16;                 // [num_tokens, I] FP16
  float* moe_out_f32;             // [num_tokens, H] FP32 (atomicAdd target for M <= 16)
  void* out_fp16;                 // Optional [num_tokens, H] FP16 (prefill M > 16)
  void* workspace;                // Prefill scratch >= 2*I*H*2 bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t intermediate_size;
} OnecatMoeFp8Qpn8GuSharedDesc;

OnecatStatus onecat_moe_fp8_qpn8gu_shared_atom_f32(
    OnecatSession sess, const OnecatMoeFp8Qpn8GuSharedDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_moe_f32_to_f16_zero(
    float* moe_out_f32, void* out_f16, int32_t numel, OnecatStream stream);

#ifdef __cplusplus
}
#endif
