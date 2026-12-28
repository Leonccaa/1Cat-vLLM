// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Production Muse-Glimmer 1.5 Rank Model Runner (NVFP4 & BF16->FP16 + DFlash-2).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

mod budget;
mod dflash2;
mod draft_ring;
mod layers;
mod runner;
mod types;
mod vision;

use std::fs;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{AccelerationProfile, CommAccelPolicy, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{
    MuseGlimmerPackMeta, WeightArena, muse_glimmer_padded_vocab, parse_muse_glimmer_meta,
};
use serde_json::Value;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::dflash2::{
    DFlash2DraftHeadMode, DFlash2DraftRing, DFlash2HostConfig, DFlash2Meta, RopeTableKey,
    SharedDFlash2Engine, SharedDFlash2Rope, detect_dflash2_meta,
};
use crate::blocks::{
    ForwardOutcome, LmHeadConfig, LmHeadWeight, PagedKvArena, StepCancelContext, StepDeviceStaging,
    StepStagingConfig, UnifiedLmHead, resolve_max_batch,
};
use crate::inkling2::swa_ring::SwaRingManager;

use self::layers::forward_backbone;
pub use self::types::muse_glimmer_spec_widths_for_bucket;
use self::types::{MuseGlimmerLayerWeights, MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};

const FP16_ONE_BITS: u16 = 0x3C00;
const DFLASH2_MAX_BATCH_CAP: usize = 32;
const DFLASH2_MAX_STEPS_CAP: usize = 7;

pub struct MuseGlimmerRank {
    shared: Arc<MuseGlimmerShared>,
    scratch: MuseGlimmerScratch,
    accel: AccelerationProfile,
    step_io: StepDeviceStaging,
    lm_head: UnifiedLmHead,
    lm_head_scaled_in_weight: bool,
    dflash2: Option<SharedDFlash2Engine>,
    capture_spec_k: usize,
    has_rope_pos_delta: bool,
    /// Last-window KV of the sliding layers (None: they keep full paged KV like the global ones).
    swa_ring: Option<SwaRingManager>,
    usable_state_slots: usize,
    num_prefix_state_slots: usize,
    /// Snapshots of the drafter's window tail when its KV is in the ring.
    df_tails: Option<self::draft_ring::DraftTails>,
    /// Picture tower and its cache (None: vision off or no sidecar).
    vision: Option<self::vision::MuseGlimmerVisionState>,
}

impl MuseGlimmerRank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let tp = plan.tp_size.max(1);
        let meta = load_or_fallback_meta(&arena, model_cfg, tp, stream)?;

        let vocab_size = meta.vocab_size as i32;
        let unpadded_vocab_size = meta.unpadded_vocab_size as i32;
        let hidden_size = meta.hidden_size as i32;
        let inter_local = (meta.intermediate_size / tp) as i32;
        let local_q_heads = (meta.num_attention_heads / tp) as i32;
        let local_kv_heads = (meta.num_key_value_heads / tp).max(1) as i32;
        let head_dim = meta.head_dim as i32;
        let block_size = plan.block_size.max(1);

        let (_, embed_raw) = arena.get("embed_tokens.weight")?;
        let (_, norm_raw) = arena.get("norm.weight")?;
        let mut layers = Vec::with_capacity(meta.num_hidden_layers);
        for i in 0..meta.num_hidden_layers {
            let p = format!("layers.{i}");
            let is_sliding = meta.layer_is_sliding.get(i).copied().unwrap_or(false);
            let use_rope = meta.layer_use_rope.get(i).copied().unwrap_or(is_sliding);
            layers.push(MuseGlimmerLayerWeights {
                input_layernorm: DevicePtr::from_raw(
                    arena.get(&format!("{p}.input_layernorm.weight"))?.1,
                ),
                post_attention_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.post_attention_layernorm.weight"))?
                        .1,
                ),
                pre_feedforward_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.pre_feedforward_layernorm.weight"))?
                        .1,
                ),
                post_feedforward_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.post_feedforward_layernorm.weight"))?
                        .1,
                ),
                qkvg_proj: LinearWeight::resolve(&arena, &format!("{p}.self_attn.qkvg_proj"))?,
                o_proj: LinearWeight::resolve(&arena, &format!("{p}.self_attn.o_proj"))?,
                mlp_gate_up_proj: LinearWeight::resolve(&arena, &format!("{p}.mlp.gate_up_proj"))?,
                mlp_down_proj: LinearWeight::resolve(&arena, &format!("{p}.mlp.down_proj"))?,
                sliding_window: if is_sliding {
                    meta.sliding_window as i32
                } else {
                    0
                },
                rotary_dim: if use_rope { head_dim } else { 0 },
                kv_layer: i,
                in_swa_ring: false,
            });
        }

        let mut lm_w = LinearWeight::resolve(&arena, "lm_head")?;
        let lm_local = lm_w.out_features();
        let lm_sharded = tp > 1 && lm_local * (tp as i32) == vocab_size;
        let lm_offset = if lm_sharded {
            (rank as i32) * lm_local
        } else {
            0
        };
        let mult = meta.output_multiplier;
        let lm_head_scaled_in_weight = if (mult - 1.0).abs() > 1e-6 && mult > 0.0 {
            match lm_w {
                LinearWeight::Nvfp4 {
                    ref mut global_scale,
                    ..
                } => {
                    *global_scale *= mult;
                    true
                }
                // `pack_muse_glimmer` folds `output_multiplier` into dense FP16 `lm_head.weight`,
                // so target logits need no scaling launch of their own. The DFlash-2 selector reads
                // the same head and follows its scale (`follow_head_scale`).
                LinearWeight::Fp16 { .. } => true,
                _ => false,
            }
        } else {
            false
        };

        // Gate DFlash-2 strictly on `plan.mtp_steps > 0`.
        let df_meta: Option<DFlash2Meta> = if plan.mtp_steps > 0 {
            detect_dflash2_meta(&arena, stream)?
        } else {
            None
        };
        let max_batch = resolve_max_batch(plan);
        let df_steps = df_meta.as_ref().map_or(0, |dm| {
            plan.mtp_steps
                .min(DFLASH2_MAX_STEPS_CAP)
                .clamp(1, dm.max_steps())
        });
        let df_max_batch = if df_steps > 0 {
            plan.max_concurrency.clamp(1, DFLASH2_MAX_BATCH_CAP)
        } else {
            0
        };
        let max_spec_toks = df_max_batch * (df_steps + 1);
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(max_spec_toks)
            .max(256);
        let max_logit_rows = max_batch.max(max_spec_toks).max(64);
        let workspace_bytes = 256 * 1024 * 1024;

        let mut lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size: tp,
                vocab_size,
                hidden_size,
                vocab_local: lm_local,
                vocab_offset: lm_offset,
                sharded: lm_sharded,
                max_logit_rows,
                max_full_logit_rows: max_logit_rows,
                max_last_hidden_rows: max_logit_rows,
                alloc_packed_argmax: true,
                alloc_verify_tokens: 0,
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::Linear(lm_w),
            },
            stream,
        )?
        .with_unpadded_vocab_size(unpadded_vocab_size)
        .with_final_logit_softcapping(
            (meta.final_logit_softcapping > 0.0).then_some(meta.final_logit_softcapping),
        );
        if lm_head.weight.as_fp16_ptr().is_some() {
            lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }

        let scratch = MuseGlimmerScratch::alloc(
            sess,
            max_step_tokens,
            max_logit_rows,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            workspace_bytes,
            stream,
        )?;

        let d_ones_h = sess.alloc_buffer((hidden_size as usize) * 2)?;
        d_ones_h.copy_from_host_slice(&vec![FP16_ONE_BITS; hidden_size as usize], stream)?;
        let d_ones_d = sess.alloc_buffer((head_dim as usize) * 2)?;
        d_ones_d.copy_from_host_slice(&vec![FP16_ONE_BITS; head_dim as usize], stream)?;

        let max_pos = plan
            .max_context
            .max(4096)
            .min(model_cfg.max_position_embeddings.max(4096));
        let cos_sin_cache = Arc::new(sess.alloc_buffer(max_pos * (head_dim as usize) * 4)?);
        ops_attention::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            head_dim,
            meta.rope_theta,
            1.0,
            stream,
        )?;

        // Sliding layers keep only a modulo ring of their last window (+ one prefill chunk) per
        // running sequence, plus prefix-cache snapshots of that tail; the global layers keep
        // the paged pool, which then holds about 52/13 times as many tokens.
        let num_swa_layers = layers.iter().filter(|l| l.sliding_window > 0).count();
        let swa_window = layers
            .iter()
            .map(|l| l.sliding_window.max(0) as usize)
            .max()
            .unwrap_or(0);
        let ring_on = num_swa_layers > 0 && swa_window > 0 && swa_ring_enabled();
        if ring_on {
            let (mut g, mut w) = (0usize, 0usize);
            for l in &mut layers {
                if l.sliding_window > 0 {
                    l.kv_layer = w;
                    l.in_swa_ring = true;
                    w += 1;
                } else {
                    l.kv_layer = g;
                    g += 1;
                }
            }
        }
        let paged_layers = meta.num_hidden_layers - if ring_on { num_swa_layers } else { 0 };
        let df_ring = draft_ring::enabled(ring_on, df_meta.as_ref(), swa_window);

        // All-Fixed-First: load vision sidecar AND DFlash-2 Phase-1 (weights, M8 packs, RoPE,
        // aux taps, draft scratch, candidate selector) BEFORE measuring live VRAM for KV!
        let (vision, vision_scratch, vision_weights) = match vision::MuseGlimmerVisionState::load(
            sess,
            None,
            arena.pack_dir(),
            rank,
            tp,
            stream,
        )? {
            Some((v, scratch_bytes, weight_bytes)) => (Some(v), scratch_bytes, weight_bytes),
            None => (None, 0, 0),
        };
        let mut dflash2 = if let Some(ref dm) = df_meta {
            Some(SharedDFlash2Engine::init_without_kv_with_rope(
                sess,
                &arena,
                dm,
                DFlash2HostConfig {
                    hidden_size,
                    vocab_size,
                    rms_eps: meta.rms_norm_eps,
                    gemma_rms_norm: false,
                    rope_theta: meta.rope_theta,
                    tp_size: tp,
                    rank,
                    kv_codec: plan.kv_codec,
                    block_size: block_size as i32,
                    total_kv_blocks: 0,
                    max_pos,
                    max_step_tokens,
                    max_batch,
                    max_blocks_per_seq_cap: 1,
                    dummy_kv_block: 0,
                    draft_d2h_slots: 0,
                    dummy_gdn_slot: 0,
                    phys_dummy_gdn_slot: 0,
                    df_max_batch,
                    df_steps,
                    target_layer_ids: None,
                    mask_token_id: None,
                    draft_head_mode: DFlash2DraftHeadMode::QpnOrCertify,
                },
                stream,
                Some(SharedDFlash2Rope {
                    buffer: Arc::clone(&cos_sin_cache),
                    key: RopeTableKey::new(
                        sess.device_id(),
                        max_pos,
                        head_dim,
                        meta.rope_theta,
                        1.0,
                    ),
                }),
            )?)
        } else {
            None
        };
        if lm_head_scaled_in_weight
            && let Some(df) = dflash2.as_mut()
            && let Some(selector) = df.candidate_selector.as_mut()
        {
            selector.follow_head_scale(mult);
        }
        ops_mem::stream_sync(stream)?;

        let live_budget = budget::resolve_live_kv_and_swa_budget(
            sess,
            &arena,
            plan,
            rank,
            tp,
            meta.num_hidden_layers,
            num_swa_layers,
            swa_window,
            ring_on,
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            max_batch,
            max_step_tokens,
            max_pos,
            df_meta.as_ref(),
            df_ring,
            df_steps,
            vision_scratch,
            vision_weights,
            env_usize("ONECAT_GLIMMER_PREFIX_SLOTS"),
        )?;
        let total_kv_blocks = live_budget.total_kv_blocks;
        let num_prefix_state_slots = live_budget.num_prefix_state_slots;
        let swa_layout = live_budget.swa_layout;
        let ring_total = live_budget.ring_total;
        let df_tail_blocks = live_budget.df_tail_blocks;
        let df_ring_bytes = live_budget.df_ring_bytes;

        let kv_arena = PagedKvArena::alloc(
            sess,
            paged_layers,
            total_kv_blocks,
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            plan.kv_codec,
            stream,
        )?;

        let max_kv_tokens = kv_arena.usable_blocks * block_size;
        let graph_max_kv_len = max_kv_tokens.min(max_pos).max(block_size) as i32;
        let max_blocks_per_seq_cap = (graph_max_kv_len as usize).div_ceil(block_size).max(1);

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch.max(max_spec_toks),
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot: 0,
                has_slot_mapping: true,
                has_state_slots: false,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        if let Some(ref mut df) = dflash2 {
            df.attach_kv_caches(
                sess,
                if df_ring { ring_total } else { total_kv_blocks },
                kv_arena.dummy_block,
                0,
                0,
                max_blocks_per_seq_cap,
                stream,
            )?;
        }

        let usable_state_slots = match dflash2.as_ref() {
            Some(d) => max_batch + 2 + d.max_batch() * (d.max_steps() + 1),
            None => max_batch,
        };
        let swa_ring = match swa_layout {
            Some(l) => Some(SwaRingManager::alloc(
                sess,
                num_swa_layers,
                l.num_active_rings,
                l.ring_blocks,
                l.tail_blocks,
                swa_window,
                block_size,
                local_kv_heads as usize,
                head_dim as usize,
                plan.kv_codec,
                usable_state_slots + 1 + num_prefix_state_slots,
                usable_state_slots as i32,
                (usable_state_slots + 1) as i32,
                num_prefix_state_slots,
                max_batch.max(df_max_batch),
                max_step_tokens,
                max_blocks_per_seq_cap,
                stream,
            )?),
            None => None,
        };
        let mut df_tails = None;
        if let (true, Some(d), Some(r), Some(dm)) = (
            df_ring,
            dflash2.as_mut(),
            swa_ring.as_ref(),
            df_meta.as_ref(),
        ) {
            d.draft_ring = Some(DFlash2DraftRing {
                block_table: DevicePtr::from_buf(&r.d_block_table),
                ctx_slot_mapping: DevicePtr::from_buf(&r.d_slot_mapping),
            });
            if num_prefix_state_slots > 0 {
                df_tails = Some(draft_ring::DraftTails::alloc(
                    sess,
                    dm,
                    tp,
                    block_size,
                    plan.kv_codec,
                    ring_total,
                    df_tail_blocks,
                    stream,
                )?);
            }
        }

        ops_mem::stream_sync(stream)?;
        let use_direct_push =
            plan.accel.comm.policy == CommAccelPolicy::DirectPushArRmsNorm && tp > 1;
        let softmax_scale = meta.qk_scale_factor / (head_dim as f32).sqrt();
        if rank == 0 {
            info!(
                tp,
                layers = meta.num_hidden_layers,
                hidden_size,
                vocab_size,
                unpadded_vocab_size,
                local_q_heads,
                local_kv_heads,
                nvfp4 = meta.is_nvfp4,
                direct_push = use_direct_push,
                usable_kv_blocks = kv_arena.usable_blocks,
                graph_max_kv_len,
                dflash2_steps = df_steps,
                dflash2_selector = dflash2
                    .as_ref()
                    .is_some_and(|d| d.candidate_selector.is_some()),
                swa_ring = ring_on,
                swa_ring_layers = if ring_on { num_swa_layers } else { 0 },
                swa_rings = swa_layout.map_or(0, |l| l.num_active_rings),
                swa_ring_blocks = swa_layout.map_or(0, |l| l.ring_blocks),
                swa_fixed_mib = swa_layout.map_or(0, |l| l.total_swa_fixed_bytes >> 20),
                prefix_state_slots = num_prefix_state_slots,
                draft_ring = df_ring,
                draft_ring_mib = df_ring_bytes >> 20,
                has_vision = vision.is_some(),
                "initialized MuseGlimmerRank runner"
            );
        }

        let shared = Arc::new(MuseGlimmerShared {
            _arena: arena,
            rank,
            tp_size: tp,
            meta,
            vocab_size,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            softmax_scale,
            embed_tokens: DevicePtr::from_raw(embed_raw),
            final_norm: DevicePtr::from_raw(norm_raw),
            layers,
            cos_sin_cache,
            d_ones_h,
            d_ones_d,
            kv_arena,
            graph_max_kv_len,
            use_direct_push,
        });
        Ok(Self {
            shared,
            scratch,
            accel: plan.accel.clone(),
            step_io,
            lm_head,
            lm_head_scaled_in_weight,
            dflash2,
            capture_spec_k: df_steps,
            has_rope_pos_delta: false,
            swa_ring,
            usable_state_slots,
            num_prefix_state_slots,
            df_tails,
            vision,
        })
    }

    /// Applies `output_multiplier` (for unscaled FP16 `lm_head`), projects logits, and applies
    /// exact `final_logit_softcapping` + unpadded vocabulary tail mask.
    pub(super) fn project_exact_logits(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        run_local_argmax: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_rows <= 0 || (!self.lm_head.is_sharded() && self.shared.rank != 0) {
            return Ok(());
        }
        let mult = self.shared.meta.output_multiplier;
        let scaled_in = if !self.lm_head_scaled_in_weight && (mult - 1.0).abs() > 1e-6 && mult > 0.0
        {
            let h = self.shared.hidden_size;
            let bytes = (num_rows as usize) * (h as usize) * 2;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.scratch.d_lm_scaled),
                lm_input,
                bytes,
                stream,
            )?;
            ops_spec::spec_scale_rows_fp16(
                DeviceMutPtr::from_buf(&self.scratch.d_lm_scaled),
                DevicePtr::from_buf(&self.scratch.d_ones_f32),
                num_rows,
                h,
                1.0 / mult,
                stream,
            )?;
            DevicePtr::from_buf(&self.scratch.d_lm_scaled)
        } else {
            lm_input
        };
        self.lm_head.project_logits_only(
            sess,
            scaled_in,
            num_rows,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            8,
            0,
            stream,
        )?;
        self.finish_exact_logits(num_rows, run_local_argmax, stream)
    }

    /// The part of `project_exact_logits` behind the projection.
    pub(super) fn finish_exact_logits(
        &self,
        num_rows: i32,
        run_local_argmax: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.apply_softcap_mask_and_local_argmax(
            num_rows,
            self.shared.meta.final_logit_softcapping,
            run_local_argmax,
            stream,
        )
    }

    /// Whether `run_verify_greedy_argmax` leaves in `d_logits` what `project_exact_logits` would
    /// project for the same rows.
    pub(super) fn greedy_head_projects_exactly(&self) -> bool {
        let mult = self.shared.meta.output_multiplier;
        let unscaled = !self.lm_head_scaled_in_weight && (mult - 1.0).abs() > 1e-6 && mult > 0.0;
        !unscaled && self.lm_head.qpn4_draft().is_none() && self.lm_head.qpn8_target().is_none()
    }

    #[inline]
    pub(super) fn swa_slot_mapping_ptr(&self) -> DevicePtr {
        self.swa_ring
            .as_ref()
            .map_or(DevicePtr::null(), SwaRingManager::d_slot_mapping_dev_ptr)
    }

    #[inline]
    pub(super) fn swa_block_table_ptr(&self) -> DevicePtr {
        self.swa_ring
            .as_ref()
            .map_or(DevicePtr::null(), |r| DevicePtr::from_buf(&r.d_block_table))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let ptrs = StepPtrs {
            token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            swa_slot_mapping: self.swa_slot_mapping_ptr(),
            swa_block_table: self.swa_block_table_ptr(),
        };
        let completed = forward_backbone(
            sess,
            comm,
            &self.shared,
            &self.scratch,
            self.swa_ring.as_ref().map(|r| &r.arena),
            self.dflash2.as_ref().map(|d| d.shared.as_ref()),
            self.dflash2.as_ref().map(|d| d.d_aux_taps.as_slice()),
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            &ptrs,
            cancel,
            stream,
            self.vision.as_mut(),
        )?;
        if !completed {
            return Ok(ForwardOutcome::Aborted);
        }
        let (lm_in, lm_rows) = self.lm_head.select_lm_input(
            &self.scratch.d_hidden,
            num_seqs,
            num_tokens,
            logit_token_indices,
            logit_token_indices.is_some(),
            stream,
        )?;
        self.project_exact_logits(sess, lm_in, lm_rows, true, stream)?;
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }
}

fn load_or_fallback_meta(
    arena: &WeightArena,
    cfg: &ModelConfig,
    tp: usize,
    stream: OnecatStream,
) -> Result<MuseGlimmerPackMeta> {
    if let Some((desc, ptr)) = arena.get_opt("muse_glimmer.meta_json") {
        let len = desc.shape.first().copied().unwrap_or(0) as usize;
        if len > 0 {
            let bytes = ops_mem::read_device_vec::<u8>(DevicePtr::from_raw(ptr), len, stream)?;
            return parse_muse_glimmer_meta(&bytes);
        }
    }
    let meta_file = arena.pack_dir().join("muse_glimmer_meta.json");
    if meta_file.is_file() {
        return parse_muse_glimmer_meta(&fs::read(meta_file)?);
    }
    let cfg_path = cfg.sources.model_dir.join("config.json");
    let root: Value = if cfg_path.is_file() {
        serde_json::from_slice(&fs::read(cfg_path)?)?
    } else {
        Value::Null
    };
    let text = root.get("text_config").unwrap_or(&root);
    let opt_f = |k: &str, d: f64| text.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let nl = cfg.num_hidden_layers;
    if nl == 0 {
        bail!("Muse-Glimmer num_hidden_layers must be > 0");
    }
    let unpadded = cfg.unpadded_vocab_size.max(1);
    let layer_is_sliding: Vec<bool> = (0..nl).map(|i| (i + 1) % 4 != 0).collect();
    Ok(MuseGlimmerPackMeta {
        model_arch: cfg.architecture.clone(),
        vocab_size: muse_glimmer_padded_vocab(unpadded),
        unpadded_vocab_size: unpadded,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_hidden_layers: nl,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rms_norm_eps: cfg.rms_norm_eps,
        post_norm_eps: opt_f("post_norm_eps", 1e-8),
        qk_scale_factor: opt_f("qk_scale_factor", 1.0),
        output_multiplier: opt_f("output_multiplier", 1.0),
        final_logit_softcapping: opt_f("final_logit_softcapping", 0.0),
        sliding_window: text
            .get("sliding_window")
            .and_then(Value::as_u64)
            .unwrap_or(2048) as usize,
        rope_theta: cfg.rope_theta,
        layer_use_rope: layer_is_sliding.clone(),
        layer_is_sliding,
        lm_head_sharded: tp > 1,
        is_nvfp4: cfg.quant_scheme == onecat_plan::QuantScheme::Nvfp4,
    })
}

/// `ONECAT_GLIMMER_SWA_RING=0` keeps full paged KV for the sliding layers (the previous layout).
fn swa_ring_enabled() -> bool {
    std::env::var("ONECAT_GLIMMER_SWA_RING").map_or(true, |v| v.trim() != "0")
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::muse_glimmer_spec_widths_for_bucket;

    #[test]
    fn bucket_widths_scale_7_4_3_across_concurrency() {
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 1), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 2), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 4), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 8), vec![4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 16), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 32), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 1), vec![4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 16), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(2, 16), vec![2, 1]);
        assert!(muse_glimmer_spec_widths_for_bucket(0, 1).is_empty());
    }

    #[test]
    fn swa_ring_geometry_for_glimmer_fp16_tp4() {
        // 13 global + 39 SWA-2048 layers, 1 local KV head of 128, 4096-token steps,
        // 16 sequences and 16 prefix snapshots.
        let l = onecat_plan::Inkling2CacheLayout::resolve(
            13,
            39,
            0,
            0,
            onecat_plan::KvCodecKind::Fp16,
            16,
            1,
            128,
            2048,
            4096,
            16,
            16,
        );
        assert_eq!(l.ring_blocks, 385);
        assert_eq!(l.tail_blocks, 129);
        assert_eq!(l.num_active_rings, 18);
        assert_eq!(l.main_global_bytes_per_block, 13 * 8192);
        assert_eq!(
            l.total_swa_fixed_bytes,
            39 * ((19 * 385 + 1) + (16 * 129 + 1)) * 8192
        );
    }
}
