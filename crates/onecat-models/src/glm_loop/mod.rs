// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`GlmLoopForConditionalGeneration`) Pure-Rust V2 Runner.
//
// Exact architecture parity with `RadixArk/GLM-5.4-MXFP4-FP8` + `Inferact/GLM-5.4-DFlash2`:
//   - 78 physical layers (0..2 dense, 3..77 MXFP4 256-choose-8 MoE + Per-Channel FP8 shared expert)
//   - Looped execution: Prelude (0..25) -> Loop (26..53 x 2 cycles with DampGate) -> Coda (54..77) = 106L
//   - Absorbed 576-dim MLA (512 latent + 64 interleaved RoPE) with DCP=4 INT8 KV & Cycle-1 SWA-128
//   - 32-head x 128-dim Hadamard DSA Indexer (top-2048, shared across Cycle 0 -> Cycle 1 & 4-layer groups)
//   - PP4 `[25, 16, 17, 20]` with Stage-2 -> Stage-1 Cycle-0 return IB link + Stage-3 DFlash2-5 drafter.

mod dflash2_stage;
mod forward;
mod init;
mod mla;
mod mla_proj;
mod moe;
mod pp_io;
pub mod types;
mod weights;

use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, PinnedBuf, Stream};
use onecat_plan::{AccelerationProfile, GlmLoopConfig};
use onecat_weights::WeightArena;

use crate::blocks::{SharedDFlash2Engine, StepDeviceStaging, UnifiedLmHead, VocabParallelEmbed};
use crate::deepseek_v41::PP_RING_SLOTS;

pub use types::{GLM_LOOP_PASS_B_GRAPH_BIT, GlmLoopPass, GlmPipelineConfig};

use types::{GlmDampGate, GlmLayer};

/// Per-rank GLM-5.4 (`GlmLoop`) execution state for TP4 x PP4 (or single-node PP1).
pub struct GlmLoopRank {
    _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,
    pub(super) dcp_size: usize,
    pub(super) dcp_rank: usize,
    pub(super) pp_stage: usize,
    pub(super) pp_size: usize,
    pub(super) start_layer: usize,
    pub(super) end_layer: usize,
    pub(super) glm_cfg: GlmLoopConfig,
    pub(super) accel: AccelerationProfile,

    pub(super) pp_recv_comm: Option<Comm>,
    pub(super) pp_send_comm: Option<Comm>,
    pub(super) pp_loop_comm: Option<Comm>,
    pub(super) dcp_comm: Option<Comm>,
    pub(super) pp_recv_peer: i32,
    pub(super) pp_send_peer: i32,
    pub(super) pp_loop_peer: i32,
    pub(super) pp_external_io: bool,

    pub(super) vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) q_lora_rank: i32,
    pub(super) local_q_heads: i32,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) dense_inter_local: i32,
    pub(super) moe_inter_local: i32,
    pub(super) shared_inter_local: i32,
    pub(super) block_size: i32,
    pub(super) max_rope_pos: i32,
    pub(super) softmax_scale: f32,

    pub(super) usable_kv_blocks: usize,
    pub(super) dummy_kv_block: i32,
    pub(super) phys_dummy_kv_block: i32,
    pub(super) usable_state_slots: usize,
    pub(super) num_prefix_slots: usize,
    pub(super) prefix_slot_start: i32,
    pub(super) dummy_state_slot: i32,
    pub(super) graph_max_kv_len: i32,
    pub(super) dcp_chunk_rows: usize,
    pub(super) idx_score_stride: usize,
    pub(super) idx_score_chunk_rows: usize,

    pub(super) embed_tokens: DevicePtr,
    pub(super) dflash2_embed_tokens: DevicePtr,
    pub(super) vocab_embed: Option<VocabParallelEmbed>,
    pub(super) dflash2_vocab_embed: Option<VocabParallelEmbed>,
    pub(super) final_norm: DevicePtr,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) step_io: StepDeviceStaging,
    pub(super) step_io_b: Option<StepDeviceStaging>,
    loop_gates: Vec<GlmDampGate>,
    layers: Vec<GlmLayer>,

    // Persistent RoPE & KV/Indexer/Cycle-1 SWA caches
    pub(super) rope_cache: DeviceBuffer,
    pub(super) c_kv_i8: Vec<DeviceBuffer>,
    pub(super) c_kv_scales: Vec<DeviceBuffer>,
    pub(super) k_rope_fp16: Vec<DeviceBuffer>,
    pub(super) k_idx_i8: Vec<DeviceBuffer>,
    pub(super) k_idx_scales: Vec<DeviceBuffer>,
    pub(super) win_ring_fp16: Vec<DeviceBuffer>,
    pub(super) d_saved_loop_topk: Vec<DeviceBuffer>,
    pub(super) d_saved_loop_topk_banks: [Vec<DeviceBuffer>; 2],

    // KV block copy staging (prefix cache fork)
    pub(super) d_kv_copy_src: DeviceBuffer,
    pub(super) d_kv_copy_dst: DeviceBuffer,
    pub(super) h_kv_copy_src: PinnedBuf<i32>,
    pub(super) h_kv_copy_dst: PinnedBuf<i32>,
    /// Pair lists of the DFlash2 context copy: the host may not rewrite the lists above until the
    /// stream has read them.
    pub(super) d_df_copy_src: DeviceBuffer,
    pub(super) d_df_copy_dst: DeviceBuffer,
    pub(super) h_df_copy_src: PinnedBuf<i32>,
    pub(super) h_df_copy_dst: PinnedBuf<i32>,

    // Activation & MLA/Indexer/MoE scratch buffers
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_normed: DeviceBuffer,
    pub(super) d_block_out: DeviceBuffer,
    pub(super) d_x_entry: DeviceBuffer,
    pub(super) d_beta_f32: DeviceBuffer,
    pub(super) d_aux_81: DeviceBuffer,
    pub(super) d_aux_87: DeviceBuffer,

    pub(super) d_q_latent: DeviceBuffer,
    pub(super) d_q_b: DeviceBuffer,
    pub(super) d_q_full: DeviceBuffer,
    pub(super) d_kv_raw: DeviceBuffer,
    pub(super) d_kv_normed: DeviceBuffer,
    pub(super) d_q_ag: DeviceBuffer,
    pub(super) d_o_a2a: DeviceBuffer,
    pub(super) d_o_latent: DeviceBuffer,

    pub(super) d_idx_k: DeviceBuffer,
    pub(super) d_idx_w_fp16: DeviceBuffer,
    pub(super) d_idx_w_fp32: DeviceBuffer,
    pub(super) d_idx_scores: DeviceBuffer,
    pub(super) d_idx_owned_lb: DeviceBuffer,
    pub(super) d_idx_owned_counts: DeviceBuffer,
    pub(super) max_owned_blocks: usize,
    pub(super) d_idx_pairs_local: DeviceBuffer,
    pub(super) d_idx_pairs_ag: DeviceBuffer,
    pub(super) d_idx_topk_coal_scratch: DeviceBuffer,
    pub(super) d_cur_topk: DeviceBuffer,

    // Disjoint-lifetime sub-slice byte offsets inside `d_q_full` (256B aligned, CUDA Graph safe).
    pub(super) dense_mid_off: usize,
    pub(super) shared_mid_off: usize,
    pub(super) shared_out_off: usize,
    pub(super) d_router_ids: DeviceBuffer,
    pub(super) d_router_weights: DeviceBuffer,
    pub(super) d_router_logits: DeviceBuffer,
    pub(super) d_router_ws_zeroed: DeviceBuffer,
    pub(super) d_router_ctrl_zeroed: DeviceBuffer,
    pub(super) d_router_perm: DeviceBuffer,
    pub(super) d_router_gids: DeviceBuffer,
    pub(super) d_router_goff: DeviceBuffer,
    pub(super) d_moe_out_f32: DeviceBuffer,
    pub(super) d_shared_gu_atom_zeroed: DeviceBuffer,
    pub(super) d_shared_tile_done_zeroed: DeviceBuffer,
    pub(super) aux_stream: Stream,
    pub(super) ev_router_done: Event,
    pub(super) ev_shared_done: Event,
    pub(super) d_workspace: DeviceBuffer,

    // Inter-stage PP4 activation & loop-back buffers
    pub(super) d_pp_recv: DeviceBuffer,
    pub(super) d_pp_send: DeviceBuffer,
    pub(super) d_pp_recv_ring: [DeviceBuffer; PP_RING_SLOTS],
    pub(super) d_pp_send_ring: [DeviceBuffer; PP_RING_SLOTS],
    pub(super) d_pp_loop_buf: DeviceBuffer,
    pub(super) d_pp_loop_send_ring: [DeviceBuffer; PP_RING_SLOTS],
    pub(super) d_pp_loop_recv_ring: [DeviceBuffer; PP_RING_SLOTS],

    // Stage-last DFlash2-5 speculative drafter
    pub(super) dflash2: Option<SharedDFlash2Engine>,
    pub(super) dflash2_capture_aux: bool,
    pub(super) dflash2_verify_capture_k: usize,
    pub(super) df_scratch_block_base: i32,
    pub(super) df_graph_buckets: Vec<usize>,
    pub(super) h_df_slots: PinnedBuf<i32>,
}

impl GlmLoopRank {
    /// Prefill DCP4 `O/LSE` peer staging aliased into `d_q_b` (live only in step 5 after `ev_shared_done`).
    #[inline]
    pub(super) fn o_peer_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(&self.d_q_b)
    }

    /// Absorbed V output `[M, H_loc * 256]` aliased into `d_q_b` (written at step 7 after attention).
    #[inline]
    pub(super) fn attn_out_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(&self.d_q_b)
    }

    /// Indexer query `[M, 32 * 128]` aliased into `d_o_latent` (dead before step 5 writes `d_o_latent`).
    #[inline]
    pub(super) fn idx_q_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(&self.d_o_latent)
    }

    /// Dense MLP `gate_up` aliased into `d_q_full[0..]` (FFN runs strictly after MLA + TP sync).
    #[inline]
    pub(super) fn dense_gate_up_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(&self.d_q_full)
    }

    /// Dense MLP `mid` aliased into `d_q_full[dense_mid_off..]` (disjoint from `dense_gate_up`).
    #[inline]
    pub(super) fn dense_mid_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_q_full, self.dense_mid_off)
    }

    /// Shared-expert `gate_up` aliased into `d_q_full[0..]` (FFN runs strictly after MLA + TP sync).
    #[inline]
    pub(super) fn shared_gate_up_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(&self.d_q_full)
    }

    /// Shared-expert `mid` aliased into `d_q_full[shared_mid_off..]`.
    #[inline]
    pub(super) fn shared_mid_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_q_full, self.shared_mid_off)
    }

    /// Shared-expert FP16 prefill output aliased into `d_q_full[shared_out_off..]`.
    #[inline]
    pub(super) fn shared_out_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_q_full, self.shared_out_off)
    }
}
