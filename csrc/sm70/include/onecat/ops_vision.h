// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Vision Tower (ViT Patchify, LayerNorm, GELU, 2D RoPE,
// Varlen Flash SDPA, Spatial Merge, Multimodal Scatter) SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python
// headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 7: Vision Tower (Unlimited Multi-Image Pure-SM70 ViT Pipeline)
// ============================================================================

// Converts packed uint8 RGB patch pixels `[num_patches, patch_dim]`
// (`patch_dim = 3 * pixels_per_patch`, interleaved RGB order) with per-channel
// `(mean, std)` into FP16 normalized patch vectors ready for `onecat_gemm_fp16`
// PatchEmbed.
//   - dst_channel_first == false: output `[num_patches, pixels_per_patch, 3]`
//   - dst_channel_first == true:  output `[num_patches, 3, pixels_per_patch]`
//     (matches PyTorch Conv2d/Conv3d `[out_c, 3, (T,) P, P]` flattened weights)
typedef struct OnecatVisionPatchifyDesc {
  const uint8_t* src_rgb_u8;
  void* dst_fp16;
  int32_t num_patches;
  int32_t patch_dim;
  float mean_r;
  float mean_g;
  float mean_b;
  float std_r;
  float std_g;
  float std_b;
  bool dst_channel_first;
} OnecatVisionPatchifyDesc;

OnecatStatus onecat_vision_normalize_patchify_fp16(
    const OnecatVisionPatchifyDesc* desc, OnecatStream stream);

// Exact FP32-accumulated LayerNorm on `[num_tokens, hidden_size]` FP16:
//   x_eff = input + (residual_in != NULL ? residual_in : 0)
//   if (residual_out != NULL) residual_out = fp16(x_eff)
//   output = fp16((x_eff - mean(x_eff)) * rsqrt(var(x_eff) + eps) * gamma +
//   beta)
typedef struct OnecatVisionLayerNormDesc {
  const void* input;
  const void* residual_in;
  const void* gamma;
  const void* beta;
  void* output;
  void* residual_out;
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
} OnecatVisionLayerNormDesc;

OnecatStatus onecat_vision_layernorm_fp16(const OnecatVisionLayerNormDesc* desc,
                                          OnecatStream stream);

// Fast exact tanh-approx GELU activation on `[numel]` FP16:
//   0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
// Supports both in-place (`input == output`) and out-of-place execution.
OnecatStatus onecat_vision_gelu_fp16(const void* input, void* output,
                                     int64_t numel, OnecatStream stream);

// 2D Rotary Position Embedding for dynamic-resolution multi-image ViTs.
typedef struct OnecatVisionRope2dDesc {
  void* q_inout;
  void* k_inout;
  const float* rotary_pos_cos;
  const float* rotary_pos_sin;
  int32_t total_tokens;
  int32_t num_heads;
  int32_t head_dim;
  bool neox_style;
} OnecatVisionRope2dDesc;

OnecatStatus onecat_vision_rope_2d_fp16(const OnecatVisionRope2dDesc* desc,
                                        OnecatStream stream);

// Variable-length multi-image Flash-style Vision Self-Attention (bidirectional,
// zero attention-matrix materialization, FP32 online softmax).
typedef struct OnecatVisionSdpaDesc {
  const void* q;
  const void* k;
  const void* v;
  const int32_t* cu_seqlens;
  void* output;
  int32_t total_tokens;
  int32_t num_images;
  int32_t num_heads;
  int32_t head_dim;
  float softmax_scale;
} OnecatVisionSdpaDesc;

OnecatStatus onecat_vision_varlen_sdpa_fp16(const OnecatVisionSdpaDesc* desc,
                                            OnecatStream stream);

// Spatial patch merger (`[num_patches, hidden_size]` ->
// `[num_patches / (m * m), m * m * hidden_size]` FP16).
typedef struct OnecatVisionSpatialMergeDesc {
  const void* input;
  void* output;
  const int32_t* grid_hw;
  const int32_t* cu_seqlens;
  int32_t num_images;
  int32_t num_patches;
  int32_t hidden_size;
  int32_t merge_size;
} OnecatVisionSpatialMergeDesc;

OnecatStatus onecat_vision_spatial_merge_fp16(
    const OnecatVisionSpatialMergeDesc* desc, OnecatStream stream);

// Scatters projected vision embeddings `[num_vision_tokens, hidden_size]` FP16
// into `text_embeds_inout` `[num_text_tokens, hidden_size]` FP16 at row indices
// given by `vision_positions [num_vision_tokens]` (out-of-range indices
// skipped).
OnecatStatus onecat_vision_scatter_embed_fp16(
    const void* vision_embeds, const int32_t* vision_positions,
    void* text_embeds_inout, int32_t num_vision_tokens, int32_t num_text_tokens,
    int32_t hidden_size, OnecatStream stream);

// Fused LayerScale + residual add: `residual_inout[t, d] += gamma[d] * x[t, d]`
// (FP32 acc).
OnecatStatus onecat_vision_layerscale_add_fp16(void* residual_inout,
                                               const void* x, const void* gamma,
                                               int32_t num_tokens,
                                               int32_t hidden_size,
                                               OnecatStream stream);

// Recover FP16 rows from regular H4^4 rotations in 256-column groups.
OnecatStatus onecat_convrot_i8_unpack(const void* codes, const float* scales,
                                      void* output, int32_t rows, int32_t width,
                                      OnecatStream stream);

// RMSNorm with optional [shift, scale] and a second set at +6*width for prefix
// rows.
OnecatStatus onecat_vision_segment_rms(const void* x, const void* gamma,
                                       const void* modulation, void* y,
                                       int32_t rows, int32_t width,
                                       int32_t prefix, float eps,
                                       OnecatStream stream);

// Scaled residual add. Prefix rows use the gate at +6*width.
OnecatStatus onecat_vision_segment_add(void* x, const void* update,
                                       const void* gate, int32_t rows,
                                       int32_t width, int32_t prefix,
                                       OnecatStream stream);

// Fused QK normalization and partial split-half RoPE, followed by dense SDPA.
// Scratch in FP16 elements: qkv[3,B,H,S,D], scores[B,H,S,round_up(S,8)].
OnecatStatus onecat_vision_dense_sdpa(
    OnecatSession sess, const void* input, const void* qw, const void* kw,
    const float* rope, void* qkv, void* scores, void* output, int32_t batch,
    int32_t seq, int32_t heads, int32_t kv, int32_t dim, int32_t pairs,
    float eps, bool interleaved, bool causal, OnecatStream stream);

// Single noncausal sequence. P=round_up(S,8). Input and RoPE have S rows.
// FP16 storage: qkv[3,H,P,D], scores[H,P,P], output[P,H,D] (first S valid).
OnecatStatus onecat_vision_dense_sdpa_padded(
    OnecatSession sess, const void* input, const void* qw, const void* kw,
    const float* rope, void* qkv, void* scores, void* output, int32_t batch,
    int32_t seq, int32_t heads, int32_t kv, int32_t dim, int32_t pairs,
    float eps, bool interleaved, bool causal, OnecatStream stream);


// Muse-Glimmer vision tower (FP32 residual stream; see muse_glimmer_vit.cu).
// Normalizes FP32 rows `x [rows, hidden]` (LayerNorm when layer_norm, else RMSNorm). When
// `delta != NULL` it is added first, and written back into `x` when `write_x`. `gamma` / `beta`
// are optional FP16 vectors. Writes FP16 `out_f16` and/or FP32 `out_f32` (may alias `x`).
typedef struct OnecatMgvNormDesc {
  void* x;
  const void* delta;
  const void* gamma;
  const void* beta;
  void* out_f16;
  void* out_f32;
  int32_t rows;
  int32_t hidden;
  float eps;
  bool layer_norm;
  bool write_x;
} OnecatMgvNormDesc;

OnecatStatus onecat_mgv_norm_f32(const OnecatMgvNormDesc* desc, OnecatStream stream);

// `hidden_f32[r, :] += sum_c w4[r, c] * table_f16[idx4[r, c], :]` (bilinear position embedding).
OnecatStatus onecat_mgv_pos_embed_add(void* hidden_f32, const void* table_f16,
                                      const int32_t* idx4, const float* w4, int32_t rows,
                                      int32_t hidden, OnecatStream stream);

// Exact erf GELU on FP16 (in place allowed).
OnecatStatus onecat_mgv_gelu_erf_fp16(const void* input, void* output, int64_t numel,
                                      OnecatStream stream);

// `output[m, d * group + k] = input[src_rows[m * group + k], d]` (FP16, `group` = merge^2).
OnecatStatus onecat_mgv_pixel_shuffle(const void* input, const int32_t* src_rows, void* output,
                                      int32_t merged, int32_t hidden, int32_t group,
                                      OnecatStream stream);

#ifdef __cplusplus
}
#endif
