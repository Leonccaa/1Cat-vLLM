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

// The same attention for query rows `[first_row, first_row + num_rows)` only,
// so that the ranks of a group can share one batch. `k`, `v`, `cu_seqlens` and
// `total_tokens` describe the whole batch; `q` and `output` hold the `num_rows`
// rows asked for. A row comes out with the bits of the whole-batch call.
// ONECAT_ERR_UNSUPPORTED, with nothing launched, without a kernel for it.
OnecatStatus onecat_vision_varlen_sdpa_rows_fp16(
    const OnecatVisionSdpaDesc* desc, int32_t first_row, int32_t num_rows,
    OnecatStream stream);

// Tensor-core variant of `onecat_vision_varlen_sdpa_fp16` (same descriptor and contract; FP32
// accumulation, FP16 probabilities into the PV product): a Volta HMMA.884 kernel in
// lib1cat_sm70.so (the flash kernel of `onecat_vision_varlen_sdpa_fp16` for the image sizes at
// which that one is faster), the Turing m16n8k8 kernel in lib1cat_sm75.so. `head_dim` must be 64
// (ONECAT_ERR_UNSUPPORTED otherwise); `q`, `k`, `v` and
// `output` must be 16-byte aligned (ONECAT_ERR_INVALID_ARG otherwise). Tokens behind
// `cu_seqlens[num_images]` are not written.
// lib1cat_sm86.so has no tensor-core kernel for this entry: it runs the FP32 kernel of
// `onecat_vision_varlen_sdpa_fp16`, with the contract of that kernel.
OnecatStatus onecat_vision_varlen_sdpa_tc_fp16(const OnecatVisionSdpaDesc* desc,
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

// RMSNorm with arbitrary per-row modulation slot table (`row_slots[row] *
// slot_stride_vecs * width`). When `row_slots == NULL`, slot 0 is used.
OnecatStatus onecat_vision_indexed_segment_rms(
    const void* x, const void* gamma, const void* modulation,
    const int32_t* row_slots, void* y, int32_t rows, int32_t width,
    int32_t slot_stride_vecs, float eps, OnecatStream stream);

// Scatter (or accumulate-add when `accumulate == true`) `src[i, :]` into
// `dst[dst_indices[i], :]` (FP16, `num_rows x hidden_size`).
OnecatStatus onecat_vision_scatter_rows_fp16(
    const void* src, const int32_t* dst_indices, void* dst, int32_t num_rows,
    int32_t dst_rows, int32_t hidden_size, bool accumulate,
    OnecatStream stream);

// Per-frame Temporal-Isolated GroupNorm + optional SiLU on NDHWC [T, H*W, C] FP16.
typedef struct OnecatTemporalGnSiluDesc {
  const void* input;   // [num_frames, spatial_size, channels] FP16
  const void* gamma;   // [channels] FP16
  const void* beta;    // [channels] FP16
  void* output;        // [num_frames, spatial_size, channels] FP16
  int32_t num_frames;
  int32_t spatial_size;
  int32_t channels;
  int32_t num_groups;
  float eps;
  bool apply_silu;
} OnecatTemporalGnSiluDesc;

OnecatStatus onecat_vision_temporal_gn_silu_fp16(
    const OnecatTemporalGnSiluDesc* desc, OnecatStream stream);

// Causal-temporal (zero front pad) + reflect-spatial 3D im2col on NDHWC FP16.
// Writes `[out_row_count, kt * kh * kw * channels]` FP16 for output pixels
// `[out_row_start, out_row_start + out_row_count)` in `(ot, oh, ow)` order.
typedef struct OnecatPad3dIm2colDesc {
  const void* input;  // [in_t, in_h, in_w, channels] FP16
  void* output;       // [out_row_count, kt * kh * kw * channels] FP16
  int32_t in_t;
  int32_t in_h;
  int32_t in_w;
  int32_t channels;
  int32_t kt;
  int32_t kh;
  int32_t kw;
  int32_t stride_t;
  int32_t stride_h;
  int32_t stride_w;
  int32_t pad_t_front;
  int32_t pad_h_top;
  int32_t pad_h_bottom;
  int32_t pad_w_left;
  int32_t pad_w_right;
  int32_t out_row_start;
  int32_t out_row_count;
} OnecatPad3dIm2colDesc;

OnecatStatus onecat_vision_pad3d_im2col_fp16(const OnecatPad3dIm2colDesc* desc,
                                             OnecatStream stream);

// Exact FP32 1D Convolution on [batch, in_channels, in_len] -> [batch, out_channels, out_len].
// Supports dense (groups == 1, via cuBLAS SGEMM) and depthwise (groups == in_channels).
typedef struct OnecatAudioConv1dDesc {
  const float* input;     // [batch, in_channels, in_len] FP32
  const float* weight;    // [out_channels, in_channels / groups, kernel_size] FP32
  const float* bias;      // Optional [out_channels] FP32
  float* output;          // [batch, out_channels, out_len] FP32
  float* workspace;       // Scratch for dense im2col (NULL allowed when depthwise or k==1)
  size_t workspace_bytes;
  int32_t batch;
  int32_t in_channels;
  int32_t out_channels;
  int32_t in_len;
  int32_t kernel_size;
  int32_t stride;
  int32_t dilation;
  int32_t pad_left;
  int32_t pad_right;
  int32_t groups;
  bool replicate_pad;
  bool residual_add;
} OnecatAudioConv1dDesc;

OnecatStatus onecat_audio_conv1d_f32(OnecatSession sess,
                                     const OnecatAudioConv1dDesc* desc,
                                     OnecatStream stream);

// Exact FP32 1D Transposed Convolution on [batch, in_channels, in_len] -> [batch, out_channels, out_len].
// Supports dense (groups == 1, via cuBLAS SGEMM + col2im) and depthwise (groups == in_channels)
// with optional replicate pre-padding, asymmetric output cropping, and scalar multiplier.
typedef struct OnecatAudioConvTranspose1dDesc {
  const float* input;     // [batch, in_channels, in_len] FP32
  const float* weight;    // [in_channels, out_channels / groups, kernel_size] FP32
  const float* bias;      // Optional [out_channels] FP32
  float* output;          // [batch, out_channels, out_len] FP32
  float* workspace;       // Scratch for dense GEMM output (NULL when depthwise)
  size_t workspace_bytes;
  int32_t batch;
  int32_t in_channels;
  int32_t out_channels;
  int32_t in_len;
  int32_t kernel_size;
  int32_t stride;
  int32_t pad_left;
  int32_t pad_right;
  int32_t pre_replicate_pad;
  int32_t groups;
  float output_scale;
} OnecatAudioConvTranspose1dDesc;

OnecatStatus onecat_audio_conv_transpose1d_f32(
    OnecatSession sess, const OnecatAudioConvTranspose1dDesc* desc,
    OnecatStream stream);

// Exact FP32 Snake / SnakeBeta activation: x + sin^2(a * x) / (b + 1e-9).
// When `log_scale` is true, a = exp(alpha), b = exp(beta); when `beta == NULL`, b = a.
OnecatStatus onecat_audio_snake_f32(const float* input, const float* alpha,
                                    const float* beta, float* output,
                                    int32_t batch, int32_t channels,
                                    int32_t length, bool log_scale,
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

// Exact FP32 in-place elementwise `y[i] = a * y[i] + b * x[i]` (`x` may be NULL if `b == 0`).
OnecatStatus onecat_audio_axpby_f32(float* y, const float* x, int64_t numel, float a, float b,
                                    OnecatStream stream);

// Trailing-query bidirectional SDPA for interleaved QKV `[seq, heads * 3 * dim]` FP16
// (weightless Q/K RMSNorm + partial split-half RoPE, `dim == 64`): computes exact attention
// ONLY for the last `tail_queries` rows attending over all `seq` keys/values.
OnecatStatus onecat_vision_tail_query_sdpa_fp16(const void* qkv, const float* rope,
                                                void* out_tail, int32_t seq,
                                                int32_t tail_queries, int32_t heads,
                                                int32_t dim, int32_t pairs, float eps,
                                                OnecatStream stream);

// GPU Conv1d (`k=3, stride=2, pad=1`) im2col: `[t_in, channels] -> [t_out, 3*channels]` FP16.
OnecatStatus onecat_vision_conv1d_im2col_s2_fp16(const void* input, void* output, int32_t t_in,
                                                 int32_t t_out, int32_t channels,
                                                 OnecatStream stream);

// Single-query multi-head FP16 decode attention with FP32 online softmax (`head_dim <= 128`):
// `q[H, D], k[seq_kv, H, D], v[seq_kv, H, D] -> out[H, D]`.
OnecatStatus onecat_vision_attn_decode_fp16(const void* q, const void* k, const void* v,
                                            void* output, int32_t seq_kv, int32_t num_heads,
                                            int32_t head_dim, float softmax_scale,
                                            OnecatStream stream);

#ifdef __cplusplus
}
#endif
