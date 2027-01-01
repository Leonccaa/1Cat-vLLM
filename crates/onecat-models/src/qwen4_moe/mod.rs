// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Full Production Qwen4-35B-A3B-FP8 + PLE + mHC + QSA + DFlash2 Runner (safe Rust).
//
// Built on shared `blocks::{PagedKvArena, HybridGdnPool, StepDeviceStaging, UnifiedLmHead, VisionBridge, BucketedGraphRunner}`:
//   - 4-stream mHC Hyper-Connections (`hc.rs`) + 1-hop TP4 HCX NVLink P2P
//   - PLE Ngram Embedding with memory-mapped FP8 or GGML rows (`ple.rs`)
//   - 30 GDN linear-attention layers (`gdn.rs`) + 10 QSA sparse-attention layers (`qsa.rs`)
//   - 256-choose-8 FP8 block-128 MoE + gated shared expert (`moe.rs`)
//   - Vocab-parallel `UnifiedLmHead` + QPN4/QPN8 FR-Spec argmax + DFlash2 split verify (`dflash2_*.rs`)

mod buffers;
mod dflash2_capture;
mod dflash2_ctx_kv;
mod dflash2_forward;
mod dflash2_ring;
mod dflash2_round;
mod dflash2_weights;
mod embed;
mod gdn;
mod hc;
mod hc_exchange;
mod hicache;
mod kv_budget;
mod layers;
mod linear;
mod moe;
mod moe_fp8;
mod moe_prepack;
mod mtp_experts;
mod mtp_forward;
mod mtp_round;
mod mtp_sync;
mod mtp_weights;
mod pack;
mod ple;
mod ple_batch;
mod ple_conv;
mod ple_lock;
mod ple_prefetch;
mod prefill_lane;
mod qsa;
mod qsa_prefill;
mod qsa_select;
mod qsa_whole;
mod row_stack;
mod runner;
mod shared;
mod tiered_kv;
mod two_part;
mod types;
mod weights;

use std::sync::{Arc, OnceLock};

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, HcPeerPool, Session};
use onecat_plan::{AccelerationProfile, ModelConfig, QsaIndexLayout, SM70ExecutionPlan};
use onecat_vision::resolve_mrope_config;
use onecat_weights::WeightArena;
use tracing::info;

use self::ple_prefetch::{
    PlePrefetchYieldGuard, decode_ple_rows_parallel, decode_ple_rows_serial, decodes_in_parallel,
    start_ple_prefetch_if_cold,
};
pub use self::ple_prefetch::{
    PleWarmupSnapshot, join_ple_prefetch, ple_warmup_status, start_ple_prefetch_for_pack_dir,
};

use crate::blocks::SplitSavePlan;
use crate::blocks::{
    DcpAttentionState, LmHeadConfig, StepDeviceStaging, StepStagingConfig, TieredKvLaneScratch,
    UnifiedLmHead, VisionBridge, resolve_max_batch, verify_replay_dims_eligible,
};

use self::buffers::alloc_kv_and_gdn_caches;
use self::dflash2_weights::{attach_dflash2_kv_caches, init_dflash2_fixed};
use self::moe_prepack::detect_moe_prepack_workspace_bytes;
use self::mtp_experts::quantize_draft_experts;
use self::mtp_weights::{
    Qwen4MtpState, count_mtp_layers, has_standalone_mtp_weights, init_mtp_state,
};
use self::pack::{pack_hc_and_attn_weights, prepack_moe_nvfp4, prepack_moe_qpn8};
use self::ple::init_ple_state;
use self::shared::{
    Qwen4ExecView, Qwen4Scratch, Qwen4ScratchConfig, Qwen4Shared, resolve_loaded_spec_accel,
};
use self::two_part::{RowWindow, TwoPartStaging};
use self::types::{DFlash2State, PleScratch};
use self::weights::{resolve_embed_and_lm_head, resolve_hc_weights, resolve_target_layers};

/// Per-rank runner for Qwen4-MoE (mHC + PLE + GDN + QSA + 256-expert FP8 MoE + DFlash2).
pub struct Qwen4MoeRank {
    // Drop `tiered_scratch` BEFORE `shared` so `write_behind_stream.sync()` always completes
    // before `TieredKvShared.host_layers` pinned buffers can be freed.
    pub(super) tiered_scratch: Option<TieredKvLaneScratch>,
    striped_history: bool,
    shared: Arc<Qwen4Shared>,
    scratch: Qwen4Scratch,
    pub(super) accel: AccelerationProfile,
    pub(super) dcp: Option<DcpAttentionState>,
    pub(super) step_io: StepDeviceStaging,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) vision: VisionBridge,
    pub(super) hc_peer_pool: OnceLock<Option<HcPeerPool>>,

    ple_scratch: Option<PleScratch>,
    dflash2: Option<DFlash2State>,
    mtp: Option<Qwen4MtpState>,
    pub(super) spec_timer: crate::blocks::SpecGpuTimer,
    pub(super) capture_spec_k: usize,

    // Qwen4-specific step buffers beyond StepDeviceStaging (QSA cblocks + physical GDN slots + VLM RoPE pos)
    pub(super) d_seq_lens_cblocks: DeviceBuffer,
    pub(super) d_gdn_state_slots: DeviceBuffer,
    pub(super) d_rope_positions: DeviceBuffer,
    pub(super) h_rope_positions: Vec<i32>,
    pub(super) has_rope_pos_delta: bool,
    pub(super) h_seq_lens_cblocks: Vec<i32>,
    pub(super) h_pad_seq_lens_cb: Vec<i32>,
    pub(super) h_pad_gdn_state_slots: Vec<i32>,
    pub(super) split: SplitSavePlan,
    two_part: TwoPartStaging,
}

impl Qwen4MoeRank {
    #[inline]
    fn exec_view(&self, sp_hc_graph_safe: bool) -> Qwen4ExecView<'_> {
        Qwen4ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            tiered_scratch: self.tiered_scratch.as_ref(),
            dcp: self.dcp.as_ref(),
            d_block_table: &self.step_io.d_block_table,
            max_step_tokens: self.step_io.max_step_tokens,
            has_active_mrope: self.step_io.has_active_mrope,
            mrope_positions_ptr: self.step_io.mrope_positions_ptr(),
            vision: Some(&self.vision),
            d_embed_local_ids: None,
            hc_peer_pool: &self.hc_peer_pool,
            ple_scratch: self.ple_scratch.as_ref(),
            df_aux_taps: self.dflash2.as_ref().map(|d| d.d_aux_taps.as_slice()),
            allow_verify_gdn_3in1: true,
            sp_hc_graph_safe,
            split: &[],
            window: RowWindow::default(),
        }
    }

    #[inline]
    pub(super) fn max_spec_steps(&self) -> usize {
        self.dflash2
            .as_ref()
            .map(|d| d.shared.steps)
            .or_else(|| self.mtp.as_ref().map(|m| m.shared.steps))
            .unwrap_or(0)
    }

    pub(super) fn max_spec_batch(&self) -> usize {
        self.dflash2
            .as_ref()
            .map(|d| d.shared.max_batch)
            .or_else(|| self.mtp.as_ref().map(|m| m.shared.max_batch))
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn active_capture_k(&self) -> usize {
        let max_k = self.max_spec_steps();
        if max_k == 0 {
            0
        } else {
            self.capture_spec_k.clamp(1, max_k)
        }
    }

    #[inline]
    fn dflash2_ref(&self) -> Result<&DFlash2State> {
        self.dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Qwen4 DFlash2 state not initialized"))
    }

    #[inline]
    fn dflash2_mut(&mut self) -> Result<&mut DFlash2State> {
        self.dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Qwen4 DFlash2 state not initialized"))
    }

    pub fn new(
        sess: &Session,
        mut arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let tp_size = plan.tp_size();
        let hidden_size = model_cfg.hidden_size as i32;
        let vocab_size = model_cfg.vocab_size as i32;
        let inter_local = (model_cfg.intermediate_size / tp_size).max(1) as i32;
        let moe_inter_local = (model_cfg.moe_intermediate_size / tp_size).max(1) as i32;
        let shared_inter_local = (model_cfg.shared_expert_intermediate_size / tp_size) as i32;
        let num_experts = model_cfg.num_experts.max(1) as i32;
        let top_k = model_cfg.num_experts_per_tok.max(1) as i32;

        let local_q_heads = (model_cfg.num_attention_heads / tp_size) as i32;
        let local_kv_heads = (model_cfg.num_key_value_heads / tp_size).max(1) as i32;
        let head_dim = model_cfg.head_dim as i32;
        let rotary_dim = model_cfg.rotary_dim as i32;
        let block_size = plan.block_size as i32;

        let gdn_k_heads_local = (model_cfg.linear_num_key_heads / tp_size) as i32;
        let gdn_v_heads_local = (model_cfg.linear_num_value_heads / tp_size) as i32;
        let gdn_k_head_dim = model_cfg.linear_key_head_dim as i32;
        let gdn_v_head_dim = model_cfg.linear_value_head_dim as i32;
        let gdn_conv_kernel = model_cfg.linear_conv_kernel_dim as i32;

        let use_hc = arena.has("hyper_connection_mixer.hc_norm.weight");
        let mut final_hc = if use_hc {
            Some(resolve_hc_weights(&arena, "hyper_connection_mixer", false)?)
        } else {
            None
        };
        let (hc_count, hc_lowrank, hyper_dim) = if let Some(ref fhc) = final_hc {
            let hdim = fhc.up.out_features();
            let hc = (hdim / hidden_size).max(1);
            let lr = fhc.down.out_features();
            (hc, lr, hdim)
        } else {
            (1, 1, hidden_size)
        };

        let mut embed_lm =
            resolve_embed_and_lm_head(&arena, model_cfg, rank, tp_size, vocab_size, use_hc)?;
        let resolved_layers = resolve_target_layers(&arena, model_cfg, use_hc)?;
        let mut layers = resolved_layers.layers;
        let num_kv_layers = resolved_layers.num_kv_layers;
        let num_gdn_layers = resolved_layers.num_gdn_layers;
        let has_qsa_indexer = resolved_layers.has_qsa_indexer;

        let stream = sess.compute_stream();
        // Main, Mini-PD lane and native MTP all read this table.
        let (yarn_factor, yarn_original) = plan.qwen4_rope.map_or(
            (
                model_cfg.yarn_factor,
                model_cfg.yarn_original_max_position_embeddings,
            ),
            |r| (r.yarn_factor, r.original_max_position_embeddings),
        );
        let max_pos = plan.max_context.max(1024);
        let cos_sin_cache = sess.alloc_buffer(max_pos * (rotary_dim as usize) * 4)?;
        ops_attn::rope_init_fp64_cache_ex(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            rotary_dim,
            model_cfg.rope_theta,
            yarn_factor,
            yarn_original as i32,
            stream,
        )?;

        let qsa_indexer_heads = resolved_layers.qsa_indexer_heads;
        let qsa_indexer_dim = resolved_layers.qsa_indexer_dim;
        let qsa_indexer_budget = 2048i32;
        let qsa_page_size_idx = (block_size / 4).max(1);
        let qsa_topk_num_pages = (qsa_indexer_budget + block_size - 1) / block_size + 1;
        let qsa_index = QsaIndexLayout::new(
            plan.scheduler.qsa_index,
            tp_size,
            rank,
            block_size as usize,
            qsa_indexer_dim.max(0) as usize,
        )?;
        if qsa_index.mode().is_sharded() {
            anyhow::ensure!(
                has_qsa_indexer && qsa_indexer_heads == 4,
                "--qsa-index {} needs a 4-head QSA indexer in the checkpoint",
                qsa_index.mode().as_str()
            );
        }
        let index_dim = qsa_indexer_dim.max(0) as usize;
        let whole_index = qsa_whole::WholeIndex::alloc(sess, &qsa_index, index_dim, stream)?;

        let max_batch = resolve_max_batch(plan);
        let has_dflash2_weights = crate::blocks::dflash2::has_dflash2_weights(&arena);
        let df_meta_early: Option<Vec<i32>> = if has_dflash2_weights && plan.mtp_steps > 0 {
            let (meta_t, meta_ptr) = arena
                .get_opt("dflash2.config_meta")
                .or_else(|| arena.get_opt("dflash2.meta"))
                .ok_or_else(|| anyhow::anyhow!("missing dflash2 config_meta/meta tensor"))?;
            Some(ops_mem::read_device_vec(
                DevicePtr::from_raw(meta_ptr),
                meta_t.shape[0] as usize,
                stream,
            )?)
        } else {
            None
        };
        let df_steps = if let Some(ref meta) = df_meta_early {
            let df_block = meta.get(6).copied().unwrap_or(8).max(2) as usize;
            let max_df_k = (df_block - 1).min(7);
            plan.mtp_steps.min(max_df_k)
        } else {
            0
        };
        let has_mtp_weights = !has_dflash2_weights && has_standalone_mtp_weights(&arena);
        let mtp_steps = if has_mtp_weights && plan.mtp_steps > 0 {
            plan.mtp_steps.min(5)
        } else {
            0
        };
        let mtp_kv_layers = if mtp_steps > 0 {
            count_mtp_layers(&arena)
        } else {
            0
        };
        if mtp_steps > 0 {
            quantize_draft_experts(sess, &mut arena, &layers, stream)?;
        }
        let spec_steps = df_steps.max(mtp_steps);
        let spec_max_batch = if spec_steps > 0 {
            let cap = crate::blocks::dflash2::spec_batch_cap(plan.vram.total_vram_bytes);
            max_batch.clamp(1, cap)
        } else {
            0
        };
        let df_max_batch = if df_steps > 0 { spec_max_batch } else { 0 };
        let lane_extra_gdn_slots = if plan.prefill_lane.enabled {
            plan.prefill_lane.max_concurrent_jobs
        } else {
            0
        };
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(spec_max_batch * (spec_steps + 1))
            .max(256);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let graph_max_kv_len = plan.max_context.min(1_048_576) as i32;
        let spec_rbuf_nmax = spec_max_batch.max(1);
        let gdn_replay_eligible = spec_steps > 0
            && verify_replay_dims_eligible(
                num_gdn_layers,
                gdn_k_head_dim,
                gdn_v_head_dim,
                gdn_conv_kernel,
                gdn_v_heads_local,
                spec_rbuf_nmax,
                spec_steps + 1,
            );
        let (usable_gdn_slots, phys_gdn_slots) = buffers::compute_qwen4_gdn_slots(
            max_batch,
            spec_steps,
            spec_max_batch,
            lane_extra_gdn_slots,
            gdn_replay_eligible,
        );
        embed_lm
            .vocab_embed
            .alloc_scratch(sess, max_step_tokens, stream)?;

        let min_prepack_workspace_bytes = detect_moe_prepack_workspace_bytes(
            &layers,
            num_experts as usize,
            hidden_size as usize,
            moe_inter_local as usize,
        );
        let runtime_ws = ((max_step_tokens * (top_k as usize) * (hidden_size as usize) * 2)
            + 32 * 1024 * 1024)
            .clamp(160 * 1024 * 1024, 320 * 1024 * 1024);
        let workspace_bytes = runtime_ws.max(min_prepack_workspace_bytes);

        // All-Fixed-First: allocate DCP, LM head + QPN, scratch + workspace, MoE prepacks,
        // HC/GDN/Attn M8 packs, VisionBridge, and DFlash2 Phase-1 BEFORE sizing KV/GDN caches!
        let dcp = (plan.dcp_size > 1)
            .then(|| {
                DcpAttentionState::alloc(
                    sess,
                    rank,
                    tp_size,
                    plan.dcp_size,
                    max_step_tokens,
                    local_q_heads,
                    head_dim,
                    stream,
                )
            })
            .transpose()?;
        let max_logit_rows = max_batch.max(spec_max_batch * (spec_steps + 1)).max(1);
        let mut lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local: embed_lm.lm_head_vocab_local,
                vocab_offset: embed_lm.lm_head_vocab_offset,
                sharded: embed_lm.lm_head_sharded,
                max_logit_rows,
                max_full_logit_rows: max_batch.max(1),
                max_last_hidden_rows: max_logit_rows,
                alloc_packed_argmax: matches!(tp_size, 1 | 2 | 4),
                alloc_verify_tokens: 0,
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: embed_lm.lm_head,
            },
            stream,
        )?;
        if df_meta_early.is_some() || mtp_steps > 0 {
            lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }

        let d_seq_lens_cblocks = sess.alloc_zeroed(max_batch * 4, stream)?;
        let d_gdn_state_slots = sess.alloc_zeroed(max_batch * 4, stream)?;
        let split = SplitSavePlan::alloc(sess, max_step_tokens, max_batch, stream)?;
        let two_part = TwoPartStaging::alloc(sess, max_step_tokens, max_batch, stream)?;
        let d_rope_positions = sess.alloc_zeroed(max_step_tokens * 4, stream)?;

        let gdn_sigmoid_output_gate = use_hc;
        let gdn_qkv_dim_local =
            2 * gdn_k_heads_local * gdn_k_head_dim + gdn_v_heads_local * gdn_v_head_dim;
        let gdn_v_dim_local = gdn_v_heads_local * gdn_v_head_dim;
        let mtp_uses_hc = (arena.has("mtp.fc_embedding.weight")
            || arena.has("mtp.fc_embedding.weight_packed")
            || arena.has("mtp.fc_embedding.qweight"))
            && (use_hc
                || arena.has("mtp.layers.0.attn_hyper_connection.hc_norm.weight")
                || arena.has("mtp.hyper_connection_mixer.hc_norm.weight"));
        let moe_decode_slots =
            512usize.max(spec_max_batch * (spec_steps + 1)) * (top_k as usize).max(8);
        let scratch = Qwen4Scratch::alloc(
            sess,
            &Qwen4ScratchConfig {
                hidden_size,
                hc_count,
                hc_lowrank,
                hyper_dim,
                use_hc,
                alloc_residual: !use_hc || (mtp_steps > 0 && !mtp_uses_hc),
                inter_local,
                moe_inter_local,
                shared_inter_local,
                num_experts,
                top_k,
                local_q_heads,
                local_kv_heads,
                head_dim,
                gdn_qkv_dim_local,
                gdn_v_dim_local,
                gdn_v_heads_local: gdn_v_heads_local.max(1),
                has_qsa_indexer,
                qsa_indexer_heads,
                qsa_indexer_dim,
                qsa_topk_num_pages,
                max_tokens: max_step_tokens,
                moe_decode_slots,
                workspace_bytes,
            },
            stream,
        )?;

        let qpn8_moe_layers = prepack_moe_qpn8(
            sess,
            &mut layers,
            &scratch.d_workspace,
            model_cfg,
            hidden_size,
            moe_inter_local,
            shared_inter_local,
            num_experts,
            top_k,
            stream,
        )?;
        let _ = prepack_moe_nvfp4(
            sess,
            &mut layers,
            model_cfg,
            hidden_size,
            moe_inter_local,
            shared_inter_local,
            num_experts,
            top_k,
            stream,
        )?;
        pack_hc_and_attn_weights(
            sess,
            &mut layers,
            &mut final_hc,
            use_hc,
            tp_size,
            plan.nvlink_full_mesh,
            plan.vram.total_vram_bytes,
            rank,
            hidden_size,
            hc_count,
            hc_lowrank,
            stream,
        )?;
        let vision = VisionBridge::from_arena(sess, &arena, hidden_size, stream)?;
        let mut dflash2 = df_meta_early
            .as_ref()
            .map(|meta| {
                init_dflash2_fixed(
                    sess,
                    &arena,
                    model_cfg,
                    meta,
                    rank,
                    tp_size,
                    plan.kv_codec,
                    max_pos,
                    max_step_tokens,
                    max_batch,
                    df_steps,
                    df_max_batch,
                    stream,
                )
            })
            .transpose()?;
        ops_mem::stream_sync(stream)?;

        // Size-KV-Last: measure live free VRAM and allocate KV, GDN, and post-KV dependents.
        let caches = alloc_kv_and_gdn_caches(
            sess,
            &arena,
            plan,
            rank,
            tp_size,
            vocab_size,
            hidden_size,
            top_k,
            block_size,
            local_q_heads,
            local_kv_heads,
            head_dim,
            use_hc,
            num_kv_layers,
            num_gdn_layers,
            has_qsa_indexer,
            &qsa_index,
            qsa_indexer_dim,
            gdn_k_heads_local,
            gdn_v_heads_local,
            gdn_k_head_dim,
            gdn_v_head_dim,
            gdn_conv_kernel,
            max_step_tokens,
            max_batch,
            usable_gdn_slots,
            phys_gdn_slots,
            spec_steps,
            spec_rbuf_nmax,
            df_meta_early.as_deref(),
            mtp_kv_layers,
            mtp_weights::tier_min_hot_pages(
                mtp_kv_layers,
                mtp_steps > 0
                    && plan.host_kv.active_sparse_enabled()
                    && mtp_weights::has_mtp_indexer(&arena)?,
                max_step_tokens,
                block_size as usize,
                spec_max_batch,
                mtp_steps,
                qsa_topk_num_pages as usize,
            ),
            min_prepack_workspace_bytes,
            stream,
        )?;
        let (kv_arena, tiered_kv, total_virtual_blocks, gdn_pool) = (
            caches.kv_arena,
            caches.tiered_kv,
            caches.total_virtual_blocks,
            caches.gdn_pool,
        );
        let tiered_scratch = tiered_kv
            .is_some()
            .then(|| {
                TieredKvLaneScratch::alloc(
                    sess,
                    0,
                    kv_arena.num_layers(),
                    max_step_tokens,
                    max_batch.max(spec_max_batch),
                    max_blocks_per_seq_cap,
                    stream,
                )
            })
            .transpose()?;
        let (ple_shared, ple_scratch) = init_ple_state(
            sess,
            &arena,
            layers.len(),
            rank,
            hidden_size,
            hyper_dim,
            max_step_tokens,
            gdn_pool.total_slots,
            stream,
        )?
        .map_or((None, None), |(sh, sc)| (Some(sh), Some(sc)));

        if let Some(ref mut df) = dflash2 {
            let df_kv_codec = onecat_plan::resolve_dflash2_draft_kv_codec(
                plan.kv_codec,
                caches.df_ring.is_some(),
                tiered_kv.is_some(),
            );
            attach_dflash2_kv_caches(
                df,
                sess,
                rank,
                block_size,
                df_kv_codec,
                total_virtual_blocks + 1,
                caches.df_ring,
                max_step_tokens,
                max_blocks_per_seq_cap,
                kv_arena.dummy_block,
                gdn_pool.dummy_slot,
                gdn_pool.phys_dummy_slot,
                stream,
            )?;
        }
        let mtp = if mtp_steps > 0 {
            Some(init_mtp_state(
                sess,
                &arena,
                model_cfg,
                plan,
                rank,
                tp_size,
                hidden_size,
                hc_count,
                use_hc,
                local_kv_heads,
                head_dim,
                block_size,
                tiered_kv::mtp_kv_codec(plan.kv_codec, plan.dcp_size, tiered_kv.is_some()),
                total_virtual_blocks + 1,
                caches.mtp_tier_config.zip(tiered_kv.as_ref()),
                &qsa_index,
                caches.qsa_ring_slot_bytes,
                gdn_pool.total_slots,
                max_step_tokens,
                spec_max_batch,
                mtp_steps,
                stream,
            )?)
        } else {
            None
        };

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch,
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot: gdn_pool.dummy_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        info!(
            rank,
            layers = layers.len(),
            qpn8_moe_layers,
            use_hc,
            hc_count,
            has_ple = ple_shared.is_some(),
            has_qsa_indexer,
            has_dflash2 = dflash2.is_some(),
            has_vision = vision.has_vision(),
            num_experts,
            top_k,
            usable_kv_blocks = total_virtual_blocks,
            l1_hot_kv_blocks = kv_arena.usable_blocks,
            phys_kv_blocks = kv_arena.phys_total_blocks,
            dcp_size = plan.dcp_size,
            usable_gdn_slots = gdn_pool.usable_slots,
            phys_gdn_slots = gdn_pool.phys_usable_slots,
            prefix_gdn_slots = gdn_pool.prefix_slots,
            "initialized Qwen4MoeRank"
        );

        let (mrope_section, mrope_interleaved) = resolve_mrope_config(
            &format!("{} {}", model_cfg.architecture, model_cfg.model_type),
            rotary_dim as usize,
            model_cfg.mrope_section,
            model_cfg.mrope_interleaved,
        );
        let accel = resolve_loaded_spec_accel(
            plan,
            tp_size,
            layers.len(),
            spec_steps,
            &lm_head,
            dflash2.as_ref(),
            mtp.as_ref(),
        );

        let phys_dummy_gdn_slot = gdn_pool.phys_dummy_slot;
        let capture_spec_k = dflash2
            .as_ref()
            .map(|d| d.shared.steps)
            .or_else(|| mtp.as_ref().map(|m| m.shared.steps))
            .unwrap_or(0);
        let shared = Arc::new(Qwen4Shared {
            _arena: arena,
            rank,
            tp_size,
            dcp_size: plan.dcp_size,
            hidden_size,
            hc_count,
            hc_lowrank,
            hyper_dim,
            use_hc,
            inter_local,
            moe_inter_local,
            shared_inter_local,
            num_experts,
            top_k,
            norm_topk_prob: model_cfg.norm_topk_prob,
            local_q_heads,
            local_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: model_cfg.rope_theta as f32,
            mrope_section,
            mrope_interleaved,
            rms_eps: model_cfg.rms_norm_eps,
            gemma_rms_norm: model_cfg.gemma_rms_norm,
            qsa_indexer_heads,
            qsa_indexer_dim,
            qsa_indexer_budget,
            qsa_page_size_idx,
            qsa_topk_num_pages,
            qsa_index,
            whole_index,
            has_qsa_indexer,
            gdn_sigmoid_output_gate,
            qsa_ring_slot_bytes: caches.qsa_ring_slot_bytes,
            graph_max_kv_len,
            max_blocks_per_seq_cap,
            vocab_embed: embed_lm.vocab_embed,
            final_norm: embed_lm.final_norm,
            final_hc,
            layers,
            cos_sin_cache,
            kv_arena,
            tiered_kv,
            gdn_pool,
            k_idx_caches: caches.k_idx_caches,
            qsa_raw_k_rings: caches.qsa_raw_k_rings,
            ple: ple_shared,
            dflash2: dflash2.as_ref().map(|d| Arc::clone(&d.shared)),
            mtp: mtp.as_ref().map(|m| Arc::clone(&m.shared)),
        });

        Ok(Self {
            striped_history: false,
            shared,
            scratch,
            tiered_scratch,
            accel,
            dcp,
            step_io,
            lm_head,
            vision,
            hc_peer_pool: OnceLock::new(),
            ple_scratch,
            dflash2,
            mtp,
            spec_timer: crate::blocks::SpecGpuTimer::default(),
            capture_spec_k,
            d_seq_lens_cblocks,
            d_gdn_state_slots,
            d_rope_positions,
            h_rope_positions: vec![0; max_step_tokens],
            has_rope_pos_delta: false,
            h_seq_lens_cblocks: vec![0; max_batch],
            h_pad_seq_lens_cb: vec![0; max_batch],
            h_pad_gdn_state_slots: vec![phys_dummy_gdn_slot; max_batch],
            split,
            two_part,
        })
    }
}
