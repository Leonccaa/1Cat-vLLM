// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`GlmLoop`) runtime types, layer descriptors & PP4 pass modes.

use onecat_ops::{Comm, DeviceBuffer, DevicePtr};

use onecat_weights::LinearWeight;

/// Architectural constants for GLM-5.4 (`GlmLoopForConditionalGeneration`).
pub const GLM_RMS_EPS: f32 = 1e-5;
pub const GLM_ROUTED_SCALING_FACTOR: f32 = 2.5;
pub const GLM_LATENT_DIM: i32 = 512;
pub const GLM_ROPE_DIM: i32 = 64;
pub const GLM_KV_DIM: i32 = 576;
pub const GLM_QK_NOPE_DIM: i32 = 192;
pub const GLM_V_DIM: i32 = 256;
pub const GLM_IDX_HEADS: i32 = 32;
pub const GLM_IDX_DIM: i32 = 128;
pub const GLM_IDX_TOPK: i32 = 2048;
pub const GLM_WIN_RING_LEN: i32 = 144;
pub const GLM_SWA_WINDOW: i32 = 128;
pub const GLM_IDX_WEIGHT_SCALE: f32 = 1.0 / 64.0; // (32 * 128)^-0.5
pub const GLM_DFLASH_AUX_COUNT: usize = 5;
pub const GLM_DCP_CHUNK_ROWS: usize = 512;
pub const GLM_IDX_SCORE_CHUNK_ROWS: usize = 256;
/// Graph key bit distinguishing Pass B (Cycle 1 / Coda) from Pass A (Prelude/Cycle 0) on Stages 1 & 2.
pub const GLM_LOOP_PASS_B_GRAPH_BIT: u64 = 1u64 << 60;

/// Pipeline-parallel stage topology for GLM-5.4 (adds optional `pp_loop_comm` for S2 -> S1 return).
pub struct GlmPipelineConfig {
    pub pp_recv_comm: Option<Comm>,
    pub pp_send_comm: Option<Comm>,
    pub pp_loop_comm: Option<Comm>,
    pub dcp_comm: Option<Comm>,
    pub pp_recv_peer: i32,
    pub pp_send_peer: i32,
    pub pp_loop_peer: i32,
    pub pp_stage: usize,
    pub pp_size: usize,
}

/// Which segment of the looped forward graph a stage executes in one pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmLoopPass {
    /// Single-node PP1: full Prelude -> Cycle 0 -> Cycle 1 -> Coda -> LM Head.
    FullPp1,
    /// Stage 0 (`0..21`): embed -> Prelude layers -> pack `hidden`.
    Stage0,
    /// Stage 1 Pass A (`22..41`): recv S0 -> Prelude `22..25` -> damp_entry(0) -> Cycle 0 `26..41` -> pack `(hidden, x_entry_0, beta_0)`.
    Stage1PassA,
    /// Stage 1 Pass B (`26..41`): recv S2 loop-back -> damp_entry(1) -> Cycle 1 `26..41` -> pack `(hidden, x_entry_1, beta_1)`.
    Stage1PassB,
    /// Stage 2 Pass A (`42..53`): recv S1 -> Cycle 0 `42..53` -> damp_exit(0) -> pack `hidden` for S2->S1 loop-back.
    Stage2PassA,
    /// Stage 2 Pass B (`42..61`): recv S1 -> Cycle 1 `42..53` -> damp_exit(1) -> aux_81 -> Coda `54..61` (aux_87) -> pack `(hidden, aux_81, aux_87)`.
    Stage2PassB,
    /// Stage 3 (`62..77`): recv S2 `(hidden, aux_81, aux_87)` -> Coda `62..77` (aux_93, aux_99, aux_105) -> norm -> LM Head.
    Stage3,
}

pub(super) struct GlmIndexerWeights {
    pub(super) wk: LinearWeight,
    pub(super) wq_b: LinearWeight,
    pub(super) k_norm_w: DevicePtr,
    pub(super) k_norm_b: DevicePtr,
    pub(super) weights_proj: DevicePtr,
}

pub(super) struct GlmDenseMlpWeights {
    pub(super) gate_up: LinearWeight,
    pub(super) down: LinearWeight,
}

pub(super) struct GlmMoeWeights {
    pub(super) gate_w: DevicePtr,
    pub(super) gate_bias_f32: DevicePtr,
    pub(super) shared_gate_up: LinearWeight,
    pub(super) shared_down: LinearWeight,
    pub(super) shared_is_qpn8gu: bool,
    pub(super) w13_qcodes: DevicePtr,
    pub(super) w13_qscales: DevicePtr,
    pub(super) w13_gscales: DeviceBuffer,
    pub(super) w13_is_qpngu: bool,
    pub(super) w2_qcodes: DevicePtr,
    pub(super) w2_qscales: DevicePtr,
    pub(super) w2_gscales: DeviceBuffer,
}

pub(super) enum GlmFfnWeights {
    Dense(GlmDenseMlpWeights),
    Moe(GlmMoeWeights),
}

pub(super) struct GlmDampGate {
    pub(super) weight_f32: DevicePtr,
    pub(super) bias_f32: DevicePtr,
}

pub(super) struct GlmLayer {
    pub(super) global_id: usize,
    pub(super) is_loop: bool,
    /// Index into `c_kv_i8` / `c_kv_scales` / `k_rope_fp16` (1 per local layer).
    pub(super) kv_slot: usize,
    /// Optional index into `k_idx_i8` / `k_idx_scales` (only for local `full` indexer layers).
    pub(super) idx_slot: Option<usize>,
    /// Optional index into Cycle-1 `win_ring_fp16` (only for local loop layers `26..53`).
    pub(super) win_ring_slot: Option<usize>,
    /// Optional index into `d_saved_loop_topk` (only for local loop `full` indexer layers).
    pub(super) loop_topk_slot: Option<usize>,

    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) q_a_proj: LinearWeight,
    pub(super) q_a_layernorm: DevicePtr,
    pub(super) q_b_proj: LinearWeight,
    pub(super) kv_a_proj: LinearWeight,
    /// Optional K-sharded fused `[q_lora_rank + 576, hidden_size / tp_size]` FP8-QPN8 weight
    /// + owned concatenated FP32 per-channel scales (codes live in-place in `q_a_proj`'s arena).
    pub(super) qkv_a_sharded: Option<(LinearWeight, DeviceBuffer)>,
    pub(super) kv_a_layernorm: DevicePtr,
    /// `[local_q_heads, kv_lora (512), qk_nope (192)]` FP16.
    pub(super) w_uk: DevicePtr,
    /// `[local_q_heads, v_dim (256), kv_lora (512)]` FP16.
    pub(super) w_uv: DevicePtr,
    pub(super) o_proj: LinearWeight,
    pub(super) indexer: Option<GlmIndexerWeights>,
    pub(super) ffn: GlmFfnWeights,
}
