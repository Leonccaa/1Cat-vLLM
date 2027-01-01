// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 SSM / GDN (Gated DeltaNet + Causal Conv1D)
// SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 5: SSM / GDN (Gated DeltaNet Linear Attention + Causal Conv1D)
// ============================================================================

typedef struct OnecatGdnStepDesc {
  const void* qkv;          // [num_tokens, qkv_dim] FP16 (post-projection)
  const void* z;            // [num_tokens, v_dim] FP16 (output gate)
  const void* b;            // [num_tokens, num_v_heads] FP16 (beta input)
  const void* a;            // [num_tokens, num_v_heads] FP16 (alpha input)
  const void* conv_weight;  // [qkv_dim, conv_kernel] FP16
  const void* conv_bias;    // Optional [qkv_dim] FP16
  const void* a_log;        // [num_v_heads] FP32
  const void* dt_bias;      // [num_v_heads] FP16 or FP32
  const void* norm_weight;  // [v_head_dim] FP16
  void* conv_state;  // [max_slots, qkv_dim, conv_kernel-1] FP16 (in-place
                     // updated)
  void* ssm_state;   // [max_slots, num_v_heads, k_head_dim, v_head_dim] FP32
                     // (in-place updated)
  const int32_t* state_slots;  // [num_seqs] input slot index per sequence
  const int32_t*
      out_state_slots;  // Optional [num_tokens] per-token output slot for spec
                        // verify (NULL = in-place state_slots)
  const int32_t*
      query_start_loc;  // [num_seqs + 1] token boundaries per sequence
  void* output;         // [num_tokens, v_dim] FP16
  void* workspace;  // Optional scratch for Chunked WY TensorCore prefill (NULL
                    // = sequential)
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t k_head_dim;
  int32_t v_head_dim;
  int32_t conv_kernel;  // Typically 4
  float rms_eps;
  bool dt_bias_fp32;
  bool gemma_norm;
} OnecatGdnStepDesc;

// Complete fused GDN step: CausalConv1D + SiLU + L2-Norm(Q,K) + DeltaRule +
// Gated RMSNorm. 100% AOT CUDA — zero Triton JIT! Handles both prefill
// (multi-token) and decode (1-token).
OnecatStatus onecat_gdn_forward(OnecatSession sess,
                                const OnecatGdnStepDesc* desc,
                                OnecatStream stream);

// Splits combined GDN projection tails [mixed_qkvz, mixed_ba] -> [qkv, z, b, a].
typedef struct OnecatGdnSplitDesc {
  const void* mixed_qkvz;
  const void* mixed_ba;
  void* out_qkv;
  void* out_z;
  void* out_b;
  void* out_a;
  int32_t num_tokens;
  int32_t qkv_dim;
  int32_t z_dim;
  int32_t ba_dim;
} OnecatGdnSplitDesc;

OnecatStatus onecat_gdn_split_qkvz_ba(const OnecatGdnSplitDesc* desc,
                                      OnecatStream stream);

// Causal Short-Conv / Attention-Residual blend.
typedef struct OnecatSconvStepDesc {
  const void* input;           // [num_tokens, channels] FP16
  const void* weight;          // [channels, kernel_size] FP16
  const void* bias;            // Optional [channels] FP16
  void* conv_state;            // [max_slots, channels, kernel_size - 1] FP16
  const int32_t* state_slots;  // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, channels] FP16
  // Speculative verify (kernel_size 4 only; NULL = plain step that advances conv_state):
  // `[max_slots]` slots of `onecat_sconv_replay_slot_bytes` holding the inputs of the last verify.
  // The step first shifts `replay_lens[seq]` of them into conv_state, then convolves its own
  // tokens without touching conv_state and records them for the next step. A step without tokens
  // only replays. Contract: 0 <= replay_lens[seq] <= replay_capacity and at most replay_capacity
  // tokens per sequence; the kernel traps otherwise (a verify cannot report an error from the
  // device, and recording fewer tokens than the caller will replay would lose them silently).
  void* replay_inputs;
  const int32_t* replay_lens;  // [num_seqs], at most replay_capacity
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t channels;
  int32_t kernel_size;
  int32_t replay_capacity;  // tokens a sequence may verify in one step
  bool apply_silu;
} OnecatSconvStepDesc;

OnecatStatus onecat_sconv_forward(OnecatSession sess,
                                  const OnecatSconvStepDesc* desc,
                                  OnecatStream stream);

// Bytes of one slot of OnecatSconvStepDesc::replay_inputs (0 for non-positive arguments).
size_t onecat_sconv_replay_slot_bytes(int32_t channels, int32_t capacity);

OnecatStatus onecat_attn_res_blend_fp16(const void* prev, const void* cur,
                                        const void* alpha, void* out,
                                        int32_t num_tokens, int32_t hidden_size,
                                        OnecatStream stream);

// ---- Wave-2 SSM / GDN: VK-layout forward & 3-in-1 fused speculative verify
// ----
OnecatStatus onecat_gdn_forward_vk(OnecatSession sess,
                                   const OnecatGdnStepDesc* desc,
                                   OnecatStream stream);

typedef struct OnecatGdnVerify3In1Desc {
  const void* qkv_ptr;
  const void* z_ptr;
  const void* b_ptr;
  const void* a_ptr;
  const void* conv_weight;
  const void* conv_bias;
  const void* a_log;
  const void* dt_bias;
  const void* norm_weight;
  void* conv_state;
  void* ssm_state;
  void* rbuf;
  void* conv_hist;
  const int32_t* state_slots;
  const int32_t* query_start_loc;
  const int32_t* replay_lens;
  const int32_t* rmap;
  void* output;
  void* out_k16;
  float* o_f32_scratch;  // Optional [num_tokens, num_v_heads, 128] FP32
                         // workspace for pre-RMSNorm recurrence outputs (when
                         // non-null, avoids FP16 truncation before RMSNorm;
                         // when NULL, falls back to staging in `output`).
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t num_slots;
  int32_t rbuf_nmax;
  int32_t qkv_row_stride;
  int32_t z_row_stride;
  int32_t ba_row_stride;
  float rms_eps;
  bool dt_bias_fp32;
  bool gemma_norm;
} OnecatGdnVerify3In1Desc;

OnecatStatus onecat_gdn_verify_fused_3in1(OnecatSession sess,
                                          const OnecatGdnVerify3In1Desc* desc,
                                          OnecatStream stream);

// ---- Wave-3 SSM / Short-Conv Residual & Dynamic, AttnRes Stack & Loop ----
typedef struct OnecatSconvResidualDesc {
  const void* input;               // [num_tokens, channels] FP16
  const void* weight;              // [channels, kernel_size] FP16 (oldest tap first)
  const void* residual;            // Optional [num_tokens, channels] FP16
  const void* addend;              // Optional [num_tokens, channels] FP16
  void* conv_state;                // [max_slots, channels, kernel_size - 1] FP16
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, channels] FP16
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t channels;
  int32_t kernel_size;
  float output_scale;              // <= 0 defaults to rsqrt(kernel_size + 1)
} OnecatSconvResidualDesc;

OnecatStatus onecat_sconv_residual_forward(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_sconv_residual_verify(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    const int32_t* out_state_slots, OnecatStream stream);

typedef struct OnecatSconvDynamicDesc {
  const void* input;               // [num_tokens, num_heads * head_dim] FP16
  const void* static_weight;       // [kernel_size, num_heads * head_dim] FP16 (newest tap first)
  const void* dyn_weight;          // [num_tokens, num_heads, kernel_size] FP16 (newest tap first)
  void* conv_state;                // [max_slots, num_heads * head_dim, kernel_size - 1] FP16
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, num_heads * head_dim] FP16
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;
  int32_t kernel_size;
  float output_scale;              // <= 0 defaults to rsqrt(2 * kernel_size + 1)
} OnecatSconvDynamicDesc;

OnecatStatus onecat_sconv_dynamic_forward(OnecatSession sess,
                                          const OnecatSconvDynamicDesc* desc,
                                          OnecatStream stream);

OnecatStatus onecat_sconv_dynamic_verify(OnecatSession sess,
                                         const OnecatSconvDynamicDesc* desc,
                                         const int32_t* out_state_slots,
                                         OnecatStream stream);

typedef struct OnecatAttnResStackDesc {
  const void* stack;           // Optional [num_stack, stack_stride_tokens, hidden_size] FP16
  const void* last;            // [num_tokens, hidden_size] FP16
  const void* addend;          // Optional [num_tokens, hidden_size] FP16
  const float* queries_fp32;   // [num_queries, hidden_size] FP32 (pre-scaled by H^-0.5)
  const void* norm_weight;     // Optional [num_queries, hidden_size] FP16 (NULL => FP32 output)
  void* output;                // [num_queries, num_tokens, hidden_size] FP16 or FP32
  int32_t num_tokens;
  int32_t num_stack;
  int32_t num_queries;
  int32_t hidden_size;
  int32_t stack_stride_tokens;
  float eps;
  float norm_eps;
  bool normalize_values;
} OnecatAttnResStackDesc;

OnecatStatus onecat_attn_res_stack_mix(const OnecatAttnResStackDesc* desc,
                                       OnecatStream stream);

typedef struct OnecatLoopControllerDesc {
  const float* dest_fp32;         // [num_dest_streams, num_tokens, hidden_size] FP32
  const float* msg_fp32;          // [num_streams, num_tokens, hidden_size] FP32
  const float* gain_forget_fp32;  // blend_norm only: [num_streams, num_tokens, 2*H] FP32
  const void* norm_weight;        // blend_norm only: [num_norm_streams, hidden_size] FP16
  void* output_fp16;              // pair_norm: [S, T, 2*H]; blend_norm: [S, T, H] FP16
  int32_t num_streams;
  int32_t num_dest_streams;
  int32_t num_norm_streams;
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  float norm_eps;
} OnecatLoopControllerDesc;

OnecatStatus onecat_loop_controller_pair_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream);

OnecatStatus onecat_loop_controller_blend_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream);

// ---- Wave-4 SSM / Gated DeltaProduct (Rank-R Householder Linear Attn) ----
// Exact layout (generalized; zero model/shape hardcoding):
//   q_dim    = num_k_heads * k_head_dim
//   k_dim    = num_k_heads * householder_rank * k_head_dim  (head-major [Hk, R, Dk])
//   v_dim    = num_v_heads * householder_rank * v_head_dim  (head-major [Hv, R, Dv])
//   conv_dim = q_dim + k_dim + v_dim
//   out_dim  = num_v_heads * v_head_dim
typedef struct OnecatGdpStepDesc {
  const void* qkv_raw;          // [num_tokens, conv_dim] FP16 (stride qkv_row_stride)
  const void* gate_z;           // [num_tokens, out_dim] FP16 (stride z_row_stride)
  const void* decay_raw;        // [num_tokens, num_v_heads] FP16 (stride decay_row_stride)
  const void* beta_raw;         // [num_tokens, num_v_heads * R] FP16 [Hv, R] (stride beta_row_stride)
  const void* conv_weight;      // [conv_dim, conv_kernel] FP16 (oldest tap first)
  const void* conv_bias;        // Optional [conv_dim] FP16 (NULL = 0)
  const void* a_log;            // [num_v_heads] FP32
  const void* dt_bias;          // Optional [num_v_heads] FP32 or FP16 (NULL = 0)
  const void* o_norm_weight;    // [out_dim] FP16 if per_channel_norm_weight, else [v_head_dim] FP16
  void* conv_state;             // [max_slots, conv_dim, conv_kernel - 1] FP16
  void* ssm_state;              // [max_slots, num_v_heads, v_head_dim, k_head_dim] FP32 (VK layout)
  const int32_t* state_slots;   // [num_seqs] input slot per sequence (< 0 = skip/padding)
  const int32_t* out_state_slots;  // Optional [num_tokens] per-token snapshot slot (NULL = in-place)
  const int32_t* query_start_loc;  // [num_seqs + 1] token boundaries per sequence
  void* qkv_conv_scratch;       // [num_tokens, conv_dim] FP16 workspace for post-conv1d+SiLU [q,k,v]
  float* o_f32_scratch;         // Optional [num_tokens, out_dim] FP32 pre-norm staging (NULL = stage in output)
  void* output;                 // [num_tokens, out_dim] FP16 (stride out_row_stride)
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t k_head_dim;
  int32_t v_head_dim;
  int32_t householder_rank;     // R >= 1 (fast unrolled path for 1 <= R <= 4)
  int32_t conv_kernel;          // Typically 4
  int32_t qkv_row_stride;       // FP16 elements per row of qkv_raw (0 = conv_dim)
  int32_t z_row_stride;         // FP16 elements per row of gate_z (0 = out_dim)
  int32_t decay_row_stride;     // FP16 elements per row of decay_raw (0 = num_v_heads)
  int32_t beta_row_stride;      // FP16 elements per row of beta_raw (0 = num_v_heads * R)
  int32_t out_row_stride;       // FP16 elements per row of output (0 = out_dim)
  float rms_eps;                // RMSNorm epsilon (<= 0 defaults to 1e-5f)
  float qk_l2_eps;              // Q/K L2-norm epsilon (<= 0 defaults to 1e-6f)
  float decay_lower_bound;      // Min log-decay clamp (finite && < 0 enables clamp; >= 0 disables)
  bool dt_bias_fp32;            // true: dt_bias is FP32; false: FP16
  bool norm_before_gate;        // false: RMSNorm(o * silu(z)) * w; true: RMSNorm(o) * w * silu(z)
  bool per_channel_norm_weight; // true: o_norm_weight is [out_dim]; false: [v_head_dim]
} OnecatGdpStepDesc;

// Fused SM70 AOT Gated DeltaProduct step: CausalConv1D+SiLU + Rank-R
// Householder DeltaRule recurrence (single decay before r=0, single readout
// after r=R-1) + Gated RMSNorm. Supports prefill, decode, and speculative
// verify snapshots via out_state_slots.
OnecatStatus onecat_gdp_forward(OnecatSession sess,
                                const OnecatGdpStepDesc* desc,
                                OnecatStream stream);

// ---- KDA (Kimi Delta Attention): delta rule with a per-channel decay gate ----
// Per head and token: h *= exp(gate[k]); v' = beta * (v - h k); h += v' (x) k; o = h q.
// q and k are L2-normalised, beta = sigmoid(beta_raw),
// gate[k] = lower_bound * sigmoid(exp(a_log) * (g_raw + dt_bias)).
typedef struct OnecatKdaRecurrentDesc {
  const void* qkv;       // [num_tokens, 3 * num_heads * head_dim] FP16 after the short conv: q | k | v
  const void* g_raw;     // [num_tokens, num_heads * head_dim] FP16 raw gate input
  const void* beta_raw;  // [num_tokens, num_heads] FP16 pre-sigmoid beta
  const void* a_log;     // [num_heads] FP32
  const void* dt_bias;   // [num_heads * head_dim] FP32
  void* ssm_state;       // [max_slots, num_heads, head_dim (V), head_dim (K)] FP32, updated in place
  const int32_t* state_slots;      // [num_seqs] (negative slot: sequence skipped)
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;          // [num_tokens, num_heads, head_dim] FP32
  // Speculative verify (NULL = plain step that writes the state back): `[max_slots]` slots of
  // `onecat_kda_replay_slot_bytes` holding the inputs of the last verify in two sides. The step
  // first replays `replay_lens[seq]` tokens from side `replay_sides[seq]` and writes that state
  // back, then runs its own tokens without writing the state and records their inputs into the
  // other side. A step without tokens only replays (qkv, g_raw, beta_raw and output may be NULL).
  // Contract: 0 <= replay_lens[seq] <= replay_capacity and at most replay_capacity tokens per
  // sequence; the kernel traps otherwise (see OnecatSconvStepDesc).
  void* replay_inputs;
  const int32_t* replay_lens;   // [num_seqs], at most replay_capacity
  const int32_t* replay_sides;  // [num_seqs], 0 or 1
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;         // must be 128
  int32_t qkv_row_stride;   // elements between two tokens of `qkv`
  int32_t beta_row_stride;  // elements between two tokens of `beta_raw`
  int32_t replay_capacity;  // tokens a sequence may verify in one step
  // 0: every token of every sequence. ONECAT_KDA_CHUNK_TOKENS: onecat_kda_chunk_prefill_forward ran before
  // on the same step and computed the leading full chunks of every sequence that has at least
  // ONECAT_KDA_CHUNK_MIN_CHUNKS of them; this call computes the tokens after those chunks and every
  // token of the other sequences. Any other value and a verify step with a non-zero value are rejected.
  // When onecat_kda_chunk_count() returns 0 chunks, launch the recurrent kernel with chunk_tokens = 0. With
  // ONECAT_KDA_CHUNK_TOKENS it would skip full chunks that nobody computed.
  int32_t chunk_tokens;
  float lower_bound;        // gate floor, e.g. -5.0
  float scale;              // query scale, head_dim^-0.5
} OnecatKdaRecurrentDesc;

OnecatStatus onecat_kda_recurrent_forward(const OnecatKdaRecurrentDesc* desc,
                                          OnecatStream stream);

// Bytes of one slot of OnecatKdaRecurrentDesc::replay_inputs (0 for non-positive arguments).
size_t onecat_kda_replay_slot_bytes(int32_t num_heads, int32_t capacity);

// out = rms_norm(x) * weight * sigmoid(gate) per row of 128 values (the KDA head size):
// x FP32 [num_rows, 128], gate FP16 [num_rows, 128], weight FP16 [128], out FP16 [num_rows, 128].
OnecatStatus onecat_kda_gated_rmsnorm(const void* x_fp32, const void* gate,
                                      const void* weight, void* out,
                                      int32_t num_rows, float eps,
                                      OnecatStream stream);

// ---- KDA chunked prefill (WY form, chunk 64): same maths as the recurrent kernel ----
// Tokens of one chunk, and the full chunks a sequence needs in a step to take the chunk kernel. The chunk
// kernel computes the full chunks of every sequence that has at least ONECAT_KDA_CHUNK_MIN_CHUNKS of
// them in the step, counted from the first token of the sequence in the step; the tokens after the last
// full chunk, and every token of a shorter sequence, are left to onecat_kda_recurrent_forward with
// `chunk_tokens` set, on the same step after this call. A sequence of a single chunk stays on the
// recurrent kernel because the chunk kernel does not win there: next to many other sequences the round
// trip of its state costs what the chunk saves.
//
// Mixed steps. The recurrent kernel works on the sequences of a step side by side, the chunk kernel and
// the recurrent launch for the rest run one after the other. So a step that also holds a shorter sequence
// is slower on the two launches than on the recurrent kernel alone while its chunked sequences are short.
// onecat_kda_chunk_count() therefore leaves such a step to the recurrent kernel unless its longest
// sequence has at least ONECAT_KDA_CHUNK_MIXED_CHUNKS full chunks (test_kda_chunk --bench times both
// sides of this rule). Without shorter sequences the choice for a sequence is its own: a step that is cut
// at a multiple of 64 tokens of a sequence, with at least ONECAT_KDA_CHUNK_MIN_CHUNKS chunks on either
// side, gives the bits of the uncut step.
//
// When onecat_kda_chunk_count() returns 0 chunks, launch the recurrent kernel with chunk_tokens = 0. With
// ONECAT_KDA_CHUNK_TOKENS it would skip full chunks that nobody computed.
#define ONECAT_KDA_CHUNK_TOKENS 64
#define ONECAT_KDA_CHUNK_MIN_CHUNKS 2
#define ONECAT_KDA_CHUNK_MIXED_CHUNKS 8

// Precision: every operand of the tensor-core products is a pair of two FP16 numbers (x = hi + lo / 2^11,
// 22 bits) and the sums are FP32, so the kernel stays at the FP32 rounding level of the recurrent kernel
// (test_kda_chunk measures both against an FP64 model); the two kernels are not bit-identical. The gate
// floor must lie in [-5.4, 0], the range the chunk kernel is specified and tested for; a lower floor is
// rejected, there is no silent fallback.
//
// The chunks of a call are numbered sequence after sequence and processed in windows of `window_chunks`
// chunks; the workspace holds the operands of one window, and after the call those of the last one. A
// sequence that spans windows passes its state through `ssm_state` in FP32, so the window changes no bit
// of the result: it only trades workspace for a launch pair per window (a window of at least
// num_tokens / 64 chunks is the whole call).
//
// Workspace (bytes, every section starts on a 256-byte boundary, H = num_heads, C = min(window_chunks,
// num_tokens / 64) chunks of a window, T = 64 * C token rows in the order of the chunks). Each of the five
// operand sections is followed by a section of the same shape with the low halves of the pairs:
//   g_cum   FP32 [C, H, 128]  chunk-local inclusive sum per channel of the gates, in log2 units, of the
//                             LAST token of every chunk (the one row the recurrence reads), one entry per
//                             chunk of the window in order, unused entries are left as they were. The gate
//                             cumsum (FP64), beta and the L2-normalised q and k stay in shared memory of
//                             the prep kernel
//   a_bar   FP16 [H, T, 64]   A_bar = (I + A)^-1 diag(beta) per chunk (lower triangle incl. diagonal, else 0),
//                             clamped to the FP16 range; A_ij = beta_i * sum_c k_i[c] k_j[c] 2^(G_i[c]-G_j[c]),
//                             i > j (row = token of a chunk, column = token within the chunk; A is formed in
//                             FP32 in shared memory and not stored)
//   p_mat   FP16 [H, T, 64]   Aqk_ij = sum_c q_i[c] k_j[c] 2^(G_i[c]-G_j[c]), i >= j, else 0, clamped
//   k_tilde FP16 [H, T, 128]  k * 2^G
//   q_tilde FP16 [H, T, 128]  q * 2^G
//   k_gate  FP16 [H, T, 128]  k * 2^(G_last - G), G_last = G of the last token of the chunk
//   sequences int32 [C, 4]    the sequences of the window in order, for the recurrence: sequence, its chunks
//                             [begin, end) that lie in the window (counted in the sequence) and the place of
//                             the first of them in the window; -1 as sequence where the window holds fewer
//                             sequences than the recurrence has rows for it
// onecat_kda_chunk_workspace_bytes() is the single source of this formula. Rows of a sequence with a
// negative slot are not written (as in the recurrent kernel).
//
// The forward runs, per window, one prep kernel (gate, normalisation, intra-chunk matrices, inversion) and
// the tensor-core recurrence over the chunks (on the tensor cores of the library's architecture, with
// 86656 bytes of dynamic shared memory per block in lib1cat_sm70.so and 62080 in lib1cat_sm75.so). `output` receives the FP32 [num_tokens, num_heads, head_dim] rows
// of the chunks it computes (the other rows stay untouched), `ssm_state` of the slots of those sequences
// is updated in place.
//
// The grids are sized on the host, which cannot read `query_start_loc`: the caller, who built that table,
// says how many sequences the kernel takes and how many chunks they have (`num_chunk_seqs`, `num_chunks`,
// from onecat_kda_chunk_count() over its host copy of the table). Both are upper bounds: a block that
// finds no chunk or no sequence leaves, so a bound above the count costs block launches and nothing else,
// while chunks past a bound below the count are not computed. A call with `num_chunks` 0 launches
// nothing, so a caller that counts launches the kernels only where they have work.
//
// `qkv` and `workspace` must be 16-byte aligned and `qkv_row_stride` a multiple of 8 (V is read as 16-byte
// vectors), `dt_bias` 16-byte, `g_raw` and `output` 8-byte aligned (read as float4 and as four halves,
// written as float2).
typedef struct OnecatKdaChunkDesc {
  const void* qkv;       // [num_tokens, 3 * num_heads * head_dim] FP16 after the short conv: q | k | v
  const void* g_raw;     // [num_tokens, num_heads * head_dim] FP16 raw gate input
  const void* beta_raw;  // [num_tokens, num_heads] FP16 pre-sigmoid beta
  const void* a_log;     // [num_heads] FP32
  const void* dt_bias;   // [num_heads * head_dim] FP32
  void* ssm_state;       // [max_slots, num_heads, head_dim (V), head_dim (K)] FP32, updated in place
  const int32_t* state_slots;      // [num_seqs] (negative slot: sequence skipped)
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;          // [num_tokens, num_heads, head_dim] FP32
  void* workspace;       // device scratch, layout above
  size_t workspace_bytes;  // must be >= onecat_kda_chunk_workspace_bytes()
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;         // must be 128
  int32_t qkv_row_stride;   // elements between two tokens of `qkv`
  int32_t beta_row_stride;  // elements between two tokens of `beta_raw`
  int32_t window_chunks;    // chunks of a window, at least 1
  int32_t num_chunk_seqs;   // sequences with at least ONECAT_KDA_CHUNK_MIN_CHUNKS full chunks (not below)
  int32_t num_chunks;       // the full chunks of those sequences in total (not below)
  float lower_bound;        // gate floor, e.g. -5.0; must be >= -5.4
  float scale;              // query scale, head_dim^-0.5
} OnecatKdaChunkDesc;

OnecatStatus onecat_kda_chunk_prefill_forward(const OnecatKdaChunkDesc* desc,
                                              OnecatStream stream);

// What a step hands onecat_kda_chunk_prefill_forward, counted on the host from the caller's copy of
// `query_start_loc` ([num_seqs + 1], not decreasing): the sequences with at least
// ONECAT_KDA_CHUNK_MIN_CHUNKS full chunks and the full chunks of those sequences in total
// (OnecatKdaChunkDesc::num_chunk_seqs and num_chunks), both 0 for a mixed step the recurrent kernel is
// faster on (above). The tokens outside those chunks,
// query_start_loc[num_seqs] - query_start_loc[0] - 64 * num_chunks of them, are the recurrent kernel's.
OnecatStatus onecat_kda_chunk_count(const int32_t* query_start_loc, int32_t num_seqs,
                                    int32_t* num_chunk_seqs, int32_t* num_chunks);

// 1 when the library runs onecat_kda_chunk_prefill_forward, which lib1cat_sm70.so and lib1cat_sm75.so do.
// A library without the chunk kernel (sm80, sm86) returns 0 and its forward answers ONECAT_ERR_UNSUPPORTED;
// its callers compute every token with onecat_kda_recurrent_forward.
int32_t onecat_kda_chunk_prefill_available(void);

// Bytes of `workspace` for a call over `num_tokens` tokens in total (all sequences) in windows of
// `window_chunks` chunks; 0 for non-positive arguments and for a call of fewer than
// ONECAT_KDA_CHUNK_MIN_CHUNKS * 64 tokens, which the forward never launches for.
size_t onecat_kda_chunk_workspace_bytes(int32_t num_tokens, int32_t num_heads, int32_t window_chunks);

// The largest `window_chunks` a workspace of `workspace_bytes` holds; 0 when it holds no chunk or
// `num_heads` is not positive. The inverse of onecat_kda_chunk_workspace_bytes() for a call that is longer
// than the window.
int32_t onecat_kda_chunk_window_chunks(size_t workspace_bytes, int32_t num_heads);

#ifdef __cplusplus
}
#endif
