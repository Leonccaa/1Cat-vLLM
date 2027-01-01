// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`GlmLoop`) rank initialization, KV/SWA pool sizing & DFlash2 setup.

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, Event, PinnedBuf, Session, Stream};
use onecat_plan::{KvCodecKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::{info, warn};

use crate::PP_ASYNC_MAX_TOKENS;
use crate::blocks::{
    DEFAULT_DEFERRED_RUNTIME_BYTES, DFlash2DraftHeadMode, DFlash2HostConfig, PostKvDeferredReserve,
    SharedDFlash2Engine, StepDeviceStaging, StepStagingConfig, VocabParallelEmbed,
    default_graph_headroom_bytes, detect_dflash2_meta, query_live_kv_budget,
};
use crate::deepseek_v41::DSPARK_VERIFY_K;

use super::GlmLoopRank;
use super::types::{
    GLM_DCP_CHUNK_ROWS, GLM_IDX_DIM, GLM_IDX_HEADS, GLM_IDX_SCORE_CHUNK_ROWS, GLM_IDX_TOPK,
    GLM_KV_DIM, GLM_LATENT_DIM, GLM_QK_NOPE_DIM, GLM_ROPE_DIM, GLM_V_DIM, GLM_WIN_RING_LEN,
    GlmPipelineConfig,
};
use super::weights::load_stage_weights;

const MIB: usize = 1024 * 1024;

impl GlmLoopRank {
    /// Initializes a GLM-5.4 (`GlmLoop`) rank for single-node PP1 or multi-node PP4 x TP4.
    pub fn new_with_pp(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
        pp_cfg: Option<GlmPipelineConfig>,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let glm_cfg = model_cfg.glm_loop.clone();
        let tp_size = plan.tp_size().max(1);
        let dcp_size = plan.dcp_size.max(1);
        let dcp_rank = plan.dcp_rank(rank);
        let (
            pp_recv_comm,
            pp_send_comm,
            pp_loop_comm,
            dcp_comm,
            pp_recv_peer,
            pp_send_peer,
            pp_loop_peer,
            pp_stage,
            pp_size,
        ) = if let Some(p) = pp_cfg {
            (
                p.pp_recv_comm,
                p.pp_send_comm,
                p.pp_loop_comm,
                p.dcp_comm,
                p.pp_recv_peer,
                p.pp_send_peer,
                p.pp_loop_peer,
                p.pp_stage,
                p.pp_size.max(1),
            )
        } else {
            (None, None, None, None, 0, 1, 0, 0, 1)
        };

        let hidden_size = model_cfg.hidden_size as i32;
        let vocab_size = model_cfg.vocab_size as i32;
        let q_lora_rank = glm_cfg.q_lora_rank as i32;
        let local_q_heads = (model_cfg.num_attention_heads / tp_size) as i32;
        if local_q_heads <= 0 {
            bail!(
                "GLM-5.4 num_attention_heads={} not divisible by tp_size={tp_size}",
                model_cfg.num_attention_heads
            );
        }
        let num_experts = model_cfg.num_experts as i32;
        let top_k = model_cfg.num_experts_per_tok as i32;
        let dense_inter_local = (model_cfg.intermediate_size / tp_size) as i32;
        let moe_inter_local = (model_cfg.moe_intermediate_size / tp_size) as i32;
        let shared_inter_local = (model_cfg.moe_intermediate_size / tp_size) as i32;
        let block_size = plan.block_size.max(16) as i32;
        let max_rope_pos = plan.max_context.max(131_072) as i32;
        let softmax_scale = 1.0f32 / ((GLM_QK_NOPE_DIM + GLM_ROPE_DIM) as f32).sqrt();

        let max_batch = plan
            .graph_buckets
            .iter()
            .copied()
            .max()
            .unwrap_or(plan.max_concurrency)
            .max(plan.max_concurrency)
            .max(1);
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch * DSPARK_VERIFY_K)
            .max(1024);
        let max_verify_rows = (max_batch * DSPARK_VERIFY_K).max(64);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(block_size as usize).max(64);

        let mut loaded = load_stage_weights(
            sess,
            &arena,
            model_cfg,
            &glm_cfg,
            plan,
            rank,
            max_batch,
            max_step_tokens,
            max_verify_rows,
            stream,
        )?;
        let is_first = !loaded.embed_tokens.is_null();
        let is_last = loaded.lm_head.is_active();
        if is_last {
            loaded.lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }
        let dflash2_meta = if is_last && plan.mtp_steps > 0 {
            detect_dflash2_meta(&arena, stream)?
        } else {
            None
        };

        // Cycle-1 SWA state slots (active + prefix cache snapshots + 1 dummy slot).
        let usable_state_slots = max_batch.max(plan.max_concurrency).max(16);
        let num_prefix_slots = if plan.enable_prefix_cache {
            plan.prefix_state.l1_gpu_slots.clamp(0, 64)
        } else {
            0
        };
        let dummy_state_slot = usable_state_slots as i32;
        let prefix_slot_start = (usable_state_slots + 1) as i32;
        let total_state_slots = usable_state_slots + 1 + num_prefix_slots;

        // RoPE cache: [max_rope_pos, 64] FP32 (first 32 cos, next 32 sin).
        let rope_cache =
            sess.alloc_buffer((max_rope_pos as usize) * (GLM_ROPE_DIM as usize) * 4)?;
        ops_attn::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&rope_cache),
            max_rope_pos,
            GLM_ROPE_DIM,
            model_cfg.rope_theta,
            1.0,
            stream,
        )?;

        // Cycle-1 SWA ring caches for local loop layers only (`[total_slots, 144, 576]` FP16).
        let win_ring_bytes =
            total_state_slots * (GLM_WIN_RING_LEN as usize) * (GLM_KV_DIM as usize) * 2;
        let mut win_ring_fp16 = Vec::with_capacity(loaded.num_win_ring_slots);
        for _ in 0..loaded.num_win_ring_slots {
            win_ring_fp16.push(sess.alloc_zeroed(win_ring_bytes, stream)?);
        }

        // Cycle-0 -> Cycle-1 saved topk indices for local loop `full` indexer layers.
        let topk_buf_bytes = max_step_tokens * (GLM_IDX_TOPK as usize) * 4;
        let mut d_saved_loop_topk = Vec::with_capacity(loaded.num_loop_topk_slots);
        for _ in 0..loaded.num_loop_topk_slots {
            d_saved_loop_topk.push(sess.alloc_buffer(topk_buf_bytes)?);
        }
        // Full-chunk 2-bank loop top-K storage for `STEP_LOOP_OP_INTERLEAVE` prefill on S1/S2
        // (0 B on non-loop stages S0/S3 where `num_loop_topk_slots == 0` and on PP1).
        let bank_topk_bytes = if pp_size > 1 { topk_buf_bytes } else { 0 };
        let mut bank0 = Vec::with_capacity(loaded.num_loop_topk_slots);
        let mut bank1 = Vec::with_capacity(loaded.num_loop_topk_slots);
        for _ in 0..loaded.num_loop_topk_slots {
            bank0.push(sess.alloc_buffer(bank_topk_bytes)?);
            bank1.push(sess.alloc_buffer(bank_topk_bytes)?);
        }
        let d_saved_loop_topk_banks = [bank0, bank1];

        // Shared activation & MLA/Indexer/MoE scratch buffers (loop-only buffers skipped on S0/S3).
        let h_us = hidden_size as usize;
        let has_loop = loaded.num_win_ring_slots > 0;
        let dcp_chunk_rows = max_step_tokens.min(GLM_DCP_CHUNK_ROWS);
        let peer_o_elems = dcp_chunk_rows * (local_q_heads as usize) * (GLM_LATENT_DIM as usize);
        let peer_lse_elems = dcp_chunk_rows * (local_q_heads as usize);
        let peer_slice_bytes =
            (peer_o_elems * 2).next_multiple_of(256) + (peer_lse_elems * 4).next_multiple_of(256);

        let idx_score_stride = (plan.max_context / dcp_size.max(1) + 4096)
            .min(plan.max_context)
            .next_multiple_of(64);
        let idx_score_chunk_rows = max_step_tokens.min(GLM_IDX_SCORE_CHUNK_ROWS);
        let idx_scores_bytes = idx_score_chunk_rows * idx_score_stride * 2;
        let max_owned_blocks = idx_score_stride.div_ceil(block_size as usize).max(64);

        let d_hidden = sess.alloc_buffer(max_step_tokens * h_us * 2)?;
        let d_normed = sess.alloc_buffer(max_step_tokens * h_us * 2)?;
        let d_block_out = sess.alloc_buffer(max_step_tokens * h_us * 2)?;
        let d_x_entry = sess.alloc_buffer(if has_loop {
            max_step_tokens * h_us * 2
        } else {
            0
        })?;
        let d_beta_f32 = sess.alloc_buffer(if has_loop { max_step_tokens * 4 } else { 0 })?;
        let d_aux_81 = sess.alloc_buffer(
            if loaded.start_layer <= 53 && loaded.end_layer > 53 || is_last {
                max_step_tokens * h_us * 2
            } else {
                0
            },
        )?;
        let d_aux_87 = sess.alloc_buffer(
            if (!is_last && loaded.start_layer <= 59 && loaded.end_layer > 59)
                || (is_last && loaded.start_layer > 59)
            {
                max_step_tokens * h_us * 2
            } else {
                0
            },
        )?;

        let has_dense = loaded.start_layer < glm_cfg.first_k_dense_replace;
        let dcp_o_bytes = if dcp_size > 1 {
            dcp_size * peer_slice_bytes
        } else {
            0
        };
        let q_b_bytes = max_step_tokens
            * (local_q_heads as usize)
            * ((GLM_QK_NOPE_DIM + GLM_ROPE_DIM).max(GLM_V_DIM) as usize)
            * 2;
        let q_full_bytes = max_step_tokens * (local_q_heads as usize) * (GLM_KV_DIM as usize) * 2;
        let dense_gu_bytes = if has_dense {
            (max_step_tokens * 2 * (dense_inter_local as usize) * 2).next_multiple_of(256)
        } else {
            0
        };
        let dense_mid_bytes = if has_dense {
            (max_step_tokens * (dense_inter_local as usize) * 2).next_multiple_of(256)
        } else {
            0
        };
        let shared_gu_bytes =
            (max_step_tokens * 2 * (shared_inter_local as usize) * 2).next_multiple_of(256);
        let shared_mid_bytes =
            (max_step_tokens * (shared_inter_local as usize) * 2).next_multiple_of(256);
        let shared_out_bytes = (max_step_tokens * h_us * 2).next_multiple_of(256);
        let dense_mid_off = dense_gu_bytes;
        let shared_mid_off = shared_gu_bytes;
        let shared_out_off = shared_gu_bytes + shared_mid_bytes;

        let d_q_latent = sess.alloc_buffer(max_step_tokens * (q_lora_rank as usize) * 2)?;
        // `d_q_b` aliases `d_o_peer` (step 5 prefill) and `d_attn_out` (steps 7-8) — strictly disjoint.
        let d_q_b = sess.alloc_buffer(q_b_bytes.max(dcp_o_bytes))?;
        // `d_q_full` aliases Dense FFN (`dense_gate_up + dense_mid`) and MoE shared (`gu + mid + out`).
        let d_q_full = sess.alloc_buffer(
            q_full_bytes
                .max(dense_gu_bytes + dense_mid_bytes)
                .max(shared_gu_bytes + shared_mid_bytes + shared_out_bytes),
        )?;
        let d_kv_raw = sess.alloc_buffer(max_step_tokens * (GLM_KV_DIM as usize) * 2)?;
        let d_kv_normed = sess.alloc_buffer(if has_loop {
            max_step_tokens * (GLM_KV_DIM as usize) * 2
        } else {
            0
        })?;
        let d_q_ag = sess.alloc_buffer(if dcp_size > 1 {
            dcp_size * dcp_chunk_rows * (local_q_heads as usize) * (GLM_KV_DIM as usize) * 2
        } else {
            0
        })?;
        let d_o_a2a = sess.alloc_buffer(dcp_o_bytes)?;
        // `d_o_latent` aliases `d_idx_q` (step 4 indexer finishes before step 5 writes `d_o_latent`).
        let o_latent_bytes =
            max_step_tokens * (local_q_heads as usize) * (GLM_LATENT_DIM as usize) * 2;
        let idx_q_bytes = max_step_tokens * (GLM_IDX_HEADS as usize) * (GLM_IDX_DIM as usize) * 2;
        let d_o_latent = sess.alloc_buffer(o_latent_bytes.max(idx_q_bytes))?;

        let d_idx_k = sess.alloc_buffer(max_step_tokens * (GLM_IDX_DIM as usize) * 2)?;
        let d_idx_w_fp16 = sess.alloc_buffer(max_step_tokens * (GLM_IDX_HEADS as usize) * 2)?;
        let d_idx_w_fp32 = sess.alloc_buffer(max_step_tokens * (GLM_IDX_HEADS as usize) * 4)?;
        let d_idx_scores = sess.alloc_buffer(idx_scores_bytes)?;
        let d_idx_owned_lb = sess.alloc_buffer(max_batch * max_owned_blocks * 4)?;
        let d_idx_owned_counts = sess.alloc_buffer(max_batch * 4)?;
        let d_idx_pairs_local =
            sess.alloc_buffer(idx_score_chunk_rows * (GLM_IDX_TOPK as usize) * 8)?;
        let d_idx_pairs_ag = sess.alloc_buffer(if dcp_size > 1 {
            dcp_size * idx_score_chunk_rows * (GLM_IDX_TOPK as usize) * 8
        } else {
            0
        })?;
        let d_idx_topk_coal_scratch = sess.alloc_zeroed(20 * 17_408, stream)?;
        let d_cur_topk = sess.alloc_buffer(topk_buf_bytes)?;

        let d_router_ids = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_router_weights = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_router_logits = sess.alloc_buffer(max_step_tokens * (num_experts as usize) * 4)?;
        let d_router_ws_zeroed =
            sess.alloc_zeroed(16 * (num_experts.max(1) as usize) * 4, stream)?;
        let d_router_ctrl_zeroed = sess.alloc_zeroed(4 * 4, stream)?;
        let d_router_perm = sess.alloc_buffer(16 * (top_k.max(1) as usize) * 4)?;
        let d_router_gids = sess.alloc_buffer(16 * (top_k.max(1) as usize) * 4)?;
        let d_router_goff = sess.alloc_buffer((16 * (top_k.max(1) as usize) + 1) * 4)?;
        // Pre-zeroed FP32 MoE accumulator (kept zeroed between decode steps by self-zeroing epilogues).
        let d_moe_out_f32 = sess.alloc_zeroed(max_step_tokens * h_us * 4, stream)?;
        let d_shared_gu_atom_zeroed =
            sess.alloc_zeroed(16 * 2 * (shared_inter_local.max(1) as usize) * 4, stream)?;
        let d_shared_tile_done_zeroed =
            sess.alloc_zeroed(((shared_inter_local as usize) / 16).max(1) * 4, stream)?;
        let aux_stream = Stream::new(sess, false)?;
        let ev_router_done = Event::new(sess, false)?;
        let ev_shared_done = Event::new(sess, false)?;

        // Main workspace: covers MXFP4 MoE decode/prefill (`>= 128 MiB`) + MLA Split-K scratch.
        let workspace_bytes = 160usize * 1024 * 1024;
        let d_workspace = sess.alloc_buffer(workspace_bytes)?;

        // Exact per-stage PP4 IB buffer sizing (including optional shared-indexer topk payload).
        let topk_bpt = (GLM_IDX_TOPK as usize) * 4;
        let send_bpt = if !is_last && pp_size > 1 {
            let base = match pp_stage {
                0 => h_us * 2,
                1 => h_us * 4 + 4,
                2 => {
                    if loaded.end_layer > 59 {
                        h_us * 6
                    } else {
                        h_us * 4
                    }
                }
                _ => 0,
            };
            let extra = if !glm_cfg.is_full_indexer(loaded.end_layer) {
                topk_bpt
            } else {
                0
            };
            base + extra + 16
        } else {
            0
        };
        let recv_bpt = if !is_first && pp_size > 1 {
            let base = match pp_stage {
                1 => h_us * 2,
                2 => h_us * 4 + 4,
                3 => {
                    if loaded.start_layer > 59 {
                        h_us * 6
                    } else {
                        h_us * 4
                    }
                }
                _ => 0,
            };
            let extra = if !glm_cfg.is_full_indexer(loaded.start_layer) {
                topk_bpt
            } else {
                0
            };
            base + extra + 16
        } else {
            0
        };
        let async_pp_tokens = PP_ASYNC_MAX_TOKENS.min(max_step_tokens);
        let d_pp_recv = sess.alloc_buffer(max_step_tokens * recv_bpt)?;
        let d_pp_send = sess.alloc_buffer(max_step_tokens * send_bpt)?;
        let recv_ring_bytes = async_pp_tokens * recv_bpt;
        let send_ring_bytes = async_pp_tokens * send_bpt;
        let d_pp_recv_ring = [
            sess.alloc_buffer(recv_ring_bytes)?,
            sess.alloc_buffer(recv_ring_bytes)?,
        ];
        let d_pp_send_ring = [
            sess.alloc_buffer(send_ring_bytes)?,
            sess.alloc_buffer(send_ring_bytes)?,
        ];
        let d_pp_loop_buf =
            sess.alloc_buffer(if pp_size > 1 && (pp_stage == 1 || pp_stage == 2) {
                max_step_tokens * h_us * 2
            } else {
                0
            })?;
        let loop_send_ring_bytes = if pp_size > 1 && pp_stage == 2 {
            async_pp_tokens * h_us * 2
        } else {
            0
        };
        let loop_recv_ring_bytes = if pp_size > 1 && pp_stage == 1 {
            async_pp_tokens * h_us * 2
        } else {
            0
        };
        let d_pp_loop_send_ring = [
            sess.alloc_buffer(loop_send_ring_bytes)?,
            sess.alloc_buffer(loop_send_ring_bytes)?,
        ];
        let d_pp_loop_recv_ring = [
            sess.alloc_buffer(loop_recv_ring_bytes)?,
            sess.alloc_buffer(loop_recv_ring_bytes)?,
        ];

        let kv_copy_cap = (max_batch * 2).max(256);
        let d_kv_copy_src = sess.alloc_buffer(kv_copy_cap * 4)?;
        let d_kv_copy_dst = sess.alloc_buffer(kv_copy_cap * 4)?;
        let h_kv_copy_src = PinnedBuf::zeroed(kv_copy_cap)?;
        let h_kv_copy_dst = PinnedBuf::zeroed(kv_copy_cap)?;
        let d_df_copy_src = sess.alloc_buffer(kv_copy_cap * 4)?;
        let d_df_copy_dst = sess.alloc_buffer(kv_copy_cap * 4)?;
        let h_df_copy_src = PinnedBuf::zeroed(kv_copy_cap)?;
        let h_df_copy_dst = PinnedBuf::zeroed(kv_copy_cap)?;

        let step_io_cfg = StepStagingConfig {
            max_step_tokens,
            max_batch,
            max_pad_tokens: max_verify_rows.max(max_batch),
            max_blocks_per_seq_cap,
            dummy_kv_block: 0,
            dummy_state_slot,
            has_slot_mapping: true,
            has_state_slots: true,
            has_token_to_seq: true,
            has_mrope_positions: false,
        };
        let step_io = StepDeviceStaging::alloc(sess, &step_io_cfg, stream)?;
        let step_io_b = if pp_size > 1 && (pp_stage == 1 || pp_stage == 2) {
            Some(StepDeviceStaging::alloc(sess, &step_io_cfg, stream)?)
        } else {
            None
        };

        // All-Fixed-First Phase 1: initialize DFlash2 fixed weights, M8 packs, RoPE, aux taps,
        // and draft scratch BEFORE querying live VRAM for KV caches.
        let df_max_batch = max_batch.clamp(1, 16);
        let mut dflash2 = if let Some(ref df_meta) = dflash2_meta {
            let df_steps = if pp_size > 1 {
                plan.mtp_steps.clamp(1, DSPARK_VERIFY_K - 1)
            } else {
                plan.mtp_steps.clamp(1, df_meta.max_steps())
            };
            let mut eng = SharedDFlash2Engine::init_without_kv(
                sess,
                &arena,
                df_meta,
                DFlash2HostConfig {
                    hidden_size,
                    vocab_size,
                    rms_eps: model_cfg.rms_norm_eps,
                    gemma_rms_norm: false,
                    rope_theta: model_cfg.rope_theta,
                    tp_size,
                    rank,
                    kv_codec: KvCodecKind::Int8PerTokenHead,
                    block_size,
                    total_kv_blocks: 0,
                    max_pos: max_rope_pos as usize,
                    max_step_tokens,
                    max_batch,
                    max_blocks_per_seq_cap,
                    dummy_kv_block: 0,
                    draft_d2h_slots: usable_state_slots,
                    dummy_gdn_slot: dummy_state_slot,
                    phys_dummy_gdn_slot: dummy_state_slot,
                    df_max_batch,
                    df_steps,
                    target_layer_ids: None,
                    mask_token_id: None,
                    draft_head_mode: DFlash2DraftHeadMode::QpnOrCertify,
                },
                stream,
            )?;
            eng.draft_only_graph = true;
            Some(eng)
        } else {
            None
        };
        let h_df_slots = PinnedBuf::filled(
            if dflash2.is_some() {
                max_step_tokens
            } else {
                0
            },
            0,
        )?;

        // Sync after all fixed GPU allocations so `device_free_vram` reflects 100% of physically
        // resident fixed VRAM (weights, LM head QPN, scratch, workspace, PP rings, SWA win_ring,
        // step_io, and DFlash2 Phase-1) before sizing KV caches (#2239 Size-KV-Last).
        ops_mem::stream_sync(stream)?;

        // Per physical block (in bytes) on this rank:
        // - c_kv_i8: bs * 512, c_kv_scales: bs * 8 * 4, k_rope_fp16: bs * 64 * 2 -> bs * 672 B/layer
        // - k_idx_i8: bs * 128, k_idx_scales: bs * 2 * 4 -> bs * 136 B/full-idx-layer
        let bs = block_size as usize;
        let main_bytes_per_phys =
            loaded.layers.len() * bs * (512 + 32 + 128) + loaded.num_idx_slots * bs * (128 + 8);
        // DFlash2 KV is NOT DCP-sharded: every virtual block occupies `df_bpb_per_vblock` on each
        // rank of the last stage, plus `(1 + df_max_batch)` dummy/scratch tail blocks.
        let (df_bpb_per_vblock, df_kv_tail_bytes, df_spec_steps) = match dflash2.as_ref() {
            Some(df) => {
                let bpb = df.shared.paged_kv_bytes_per_block();
                let tail = (1 + df_max_batch)
                    .saturating_mul(bpb)
                    .saturating_add(df.shared.num_layers.saturating_mul(512));
                (bpb, tail, df.shared.steps)
            }
            None => (0, 0, 0),
        };
        let bytes_per_vblock = main_bytes_per_phys
            .div_ceil(dcp_size)
            .max(1)
            .saturating_add(df_bpb_per_vblock);
        let kv_tail_fixed_bytes = main_bytes_per_phys
            .saturating_mul(2)
            .saturating_add(df_kv_tail_bytes);

        let deferred = PostKvDeferredReserve {
            vision_workspace_bytes: 0,
            graph_headroom_bytes: default_graph_headroom_bytes(
                plan.enable_cudagraph,
                df_spec_steps,
            ),
            prefill_lane_bytes: 0,
            deferred_runtime_bytes: if pp_size <= 1 {
                DEFAULT_DEFERRED_RUNTIME_BYTES
            } else if is_last {
                64 * MIB
            } else {
                32 * MIB
            },
            post_kv_fixed_bytes: kv_tail_fixed_bytes,
        };
        let live = query_live_kv_budget(sess, plan, deferred, plan.vram.kv_cache_bytes as usize);
        let max_indexable = (i32::MAX as usize / bs.max(1)).saturating_sub(1 + df_max_batch);
        let raw_usable_vblocks = (live.avail_bytes / bytes_per_vblock).min(max_indexable);
        // Align usable virtual blocks to a multiple of `dcp_size` so DCP shards stay balanced,
        // without clamping downward to a conservative pre-load `plan.vram.num_kv_blocks` estimate.
        let usable_kv_blocks = (raw_usable_vblocks / dcp_size) * dcp_size;
        let min_usable_blocks = (if dflash2.is_some() { 32 } else { 16 }).max(dcp_size * 4);
        if usable_kv_blocks < min_usable_blocks {
            bail!(
                "GLM-5.4 stage {pp_stage}/{pp_size} rank {rank}: insufficient live VRAM for KV cache \
                 ({usable_kv_blocks} usable blocks < minimum {min_usable_blocks}; \
                 free_now_mb={}, target_free_mb={}, deferred_mb={}, avail_kv_mb={}, \
                 bytes_per_vblock={bytes_per_vblock}, gpu_memory_util={:.3}). \
                 Raise --gpu-memory-util (e.g. 0.98), rebalance PP stage layers, or reduce --prefill-chunk.",
                live.free_now_bytes >> 20,
                live.target_free_bytes >> 20,
                live.deferred_bytes >> 20,
                live.avail_bytes >> 20,
                plan.gpu_memory_util
            );
        }
        if rank == 0 && usable_kv_blocks * bs < plan.max_context {
            warn!(
                pp_stage,
                pp_size,
                usable_kv_blocks,
                usable_kv_tokens = usable_kv_blocks * bs,
                max_context = plan.max_context,
                free_now_mb = live.free_now_bytes >> 20,
                target_free_mb = live.target_free_bytes >> 20,
                deferred_mb = live.deferred_bytes >> 20,
                gpu_memory_util = plan.gpu_memory_util,
                "GLM-5.4 live KV capacity is below plan.max_context; raise --gpu-memory-util (e.g. 0.98) or rebalance PP stage layers"
            );
        }
        let dummy_kv_block = usable_kv_blocks as i32;
        let total_vblocks = usable_kv_blocks + 1;
        let phys_blocks = total_vblocks.div_ceil(dcp_size) + 1;
        let phys_dummy_kv_block = (phys_blocks - 1) as i32;
        let graph_max_kv_len = (usable_kv_blocks * bs).min(plan.max_context) as i32;

        let mut c_kv_i8 = Vec::with_capacity(loaded.layers.len());
        let mut c_kv_scales = Vec::with_capacity(loaded.layers.len());
        let mut k_rope_fp16 = Vec::with_capacity(loaded.layers.len());
        for _ in 0..loaded.layers.len() {
            c_kv_i8.push(sess.alloc_zeroed(phys_blocks * bs * (GLM_LATENT_DIM as usize), stream)?);
            c_kv_scales.push(sess.alloc_zeroed(phys_blocks * bs * 8 * 4, stream)?);
            k_rope_fp16
                .push(sess.alloc_zeroed(phys_blocks * bs * (GLM_ROPE_DIM as usize) * 2, stream)?);
        }
        let mut k_idx_i8 = Vec::with_capacity(loaded.num_idx_slots);
        let mut k_idx_scales = Vec::with_capacity(loaded.num_idx_slots);
        for _ in 0..loaded.num_idx_slots {
            k_idx_i8.push(sess.alloc_zeroed(phys_blocks * bs * (GLM_IDX_DIM as usize), stream)?);
            k_idx_scales.push(sess.alloc_zeroed(phys_blocks * bs * 2 * 4, stream)?);
        }

        // Phase 2: attach DFlash2 context KV caches sized to the live-budgeted virtual block count.
        let df_scratch_block_base = total_vblocks as i32;
        if let Some(ref mut df) = dflash2 {
            df.attach_kv_caches(
                sess,
                total_vblocks + df_max_batch,
                dummy_kv_block,
                dummy_state_slot,
                dummy_state_slot,
                max_blocks_per_seq_cap,
                stream,
            )?;
        }

        if rank == 0 {
            info!(
                pp_stage,
                pp_size,
                layers = format!("{}..{}", loaded.start_layer, loaded.end_layer),
                dcp_size,
                max_step_tokens,
                dcp_chunk_rows,
                idx_score_chunk_rows,
                used_live_query = live.used_live_query,
                free_now_mb = live.free_now_bytes >> 20,
                target_free_mb = live.target_free_bytes >> 20,
                deferred_mb = live.deferred_bytes >> 20,
                avail_kv_mb = live.avail_bytes >> 20,
                bytes_per_vblock,
                usable_kv_blocks,
                plan_kv_blocks = plan.vram.num_kv_blocks,
                phys_blocks,
                usable_state_slots,
                num_prefix_slots,
                embed_sharded = loaded
                    .vocab_embed
                    .as_ref()
                    .is_some_and(VocabParallelEmbed::is_sharded),
                dflash2_embed_sharded = loaded
                    .dflash2_vocab_embed
                    .as_ref()
                    .is_some_and(VocabParallelEmbed::is_sharded),
                has_qpn4_lm_head = loaded.lm_head.has_qpn4_certify(),
                has_dflash2 = dflash2.is_some(),
                "initialized GLM-5.4 (GlmLoop) stage rank (All-Fixed-First Size-KV-Last)"
            );
        }
        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            dcp_size,
            dcp_rank,
            pp_stage,
            pp_size,
            start_layer: loaded.start_layer,
            end_layer: loaded.end_layer,
            glm_cfg,
            accel: plan.accel.clone(),
            pp_recv_comm,
            pp_send_comm,
            pp_loop_comm,
            dcp_comm,
            pp_recv_peer,
            pp_send_peer,
            pp_loop_peer,
            pp_external_io: false,
            vocab_size,
            hidden_size,
            q_lora_rank,
            local_q_heads,
            num_experts,
            top_k,
            dense_inter_local,
            moe_inter_local,
            shared_inter_local,
            block_size,
            max_rope_pos,
            softmax_scale,
            usable_kv_blocks,
            dummy_kv_block,
            phys_dummy_kv_block,
            usable_state_slots,
            num_prefix_slots,
            prefix_slot_start,
            dummy_state_slot,
            graph_max_kv_len,
            dcp_chunk_rows,
            idx_score_stride,
            idx_score_chunk_rows,
            embed_tokens: loaded.embed_tokens,
            dflash2_embed_tokens: loaded.dflash2_embed_tokens,
            vocab_embed: loaded.vocab_embed,
            dflash2_vocab_embed: loaded.dflash2_vocab_embed,
            final_norm: loaded.final_norm,
            lm_head: loaded.lm_head,
            step_io,
            step_io_b,
            loop_gates: loaded.loop_gates,
            layers: loaded.layers,
            rope_cache,
            c_kv_i8,
            c_kv_scales,
            k_rope_fp16,
            k_idx_i8,
            k_idx_scales,
            win_ring_fp16,
            d_saved_loop_topk,
            d_saved_loop_topk_banks,
            d_kv_copy_src,
            d_kv_copy_dst,
            h_kv_copy_src,
            h_kv_copy_dst,
            d_df_copy_src,
            d_df_copy_dst,
            h_df_copy_src,
            h_df_copy_dst,
            d_hidden,
            d_normed,
            d_block_out,
            d_x_entry,
            d_beta_f32,
            d_aux_81,
            d_aux_87,
            d_q_latent,
            d_q_b,
            d_q_full,
            d_kv_raw,
            d_kv_normed,
            d_q_ag,
            d_o_a2a,
            d_o_latent,
            d_idx_k,
            d_idx_w_fp16,
            d_idx_w_fp32,
            d_idx_scores,
            d_idx_owned_lb,
            d_idx_owned_counts,
            max_owned_blocks,
            d_idx_pairs_local,
            d_idx_pairs_ag,
            d_idx_topk_coal_scratch,
            d_cur_topk,
            dense_mid_off,
            shared_mid_off,
            shared_out_off,
            d_router_ids,
            d_router_weights,
            d_router_logits,
            d_router_ws_zeroed,
            d_router_ctrl_zeroed,
            d_router_perm,
            d_router_gids,
            d_router_goff,
            d_moe_out_f32,
            d_shared_gu_atom_zeroed,
            d_shared_tile_done_zeroed,
            aux_stream,
            ev_router_done,
            ev_shared_done,
            d_workspace,
            d_pp_recv,
            d_pp_send,
            d_pp_recv_ring,
            d_pp_send_ring,
            d_pp_loop_buf,
            d_pp_loop_send_ring,
            d_pp_loop_recv_ring,
            dflash2,
            dflash2_capture_aux: false,
            dflash2_verify_capture_k: 0,
            df_scratch_block_base,
            df_graph_buckets: Vec::new(),
            h_df_slots,
        })
    }
}
