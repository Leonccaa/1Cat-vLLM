// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Batch, drafter and memory dimensions of one Qwen4 rank, resolved from its loaded weights.
//!
//! Allocates nothing. The post-load Host KV measurement and `Qwen4MoeRank::new` both start
//! here, so a budget describes exactly the buffers that are allocated later.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatStream};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::blocks::{resolve_max_batch, verify_replay_dims_eligible};

use super::buffers::{
    Qwen4KvBudgetArgs, compute_qwen4_gdn_slots, detect_moe_prepack_workspace_bytes,
    effective_df_kv_codec,
};
use super::mtp_weights::{count_mtp_layers, has_standalone_mtp_weights};
use super::weights::ResolvedLayers;

/// Per-rank bytes of one slot of the dilated PLE convolution.
pub(super) fn ple_conv_slot_bytes(hyper_dim: i32) -> usize {
    hyper_dim as usize * 9 * 2
}

pub(super) struct LoadShape {
    /// Terms of the KV budget. `usable_vram_bytes` is the planned ceiling, not yet limited by
    /// the free memory of the device.
    pub budget: Qwen4KvBudgetArgs,
    /// Native post-KV allocations outside the scratch budget.
    pub native_aux: usize,
    /// `dflash2.config_meta`, when that drafter is enabled.
    pub df_meta: Option<Vec<i32>>,
    pub df_steps: usize,
    pub mtp_steps: usize,
    pub spec_max_batch: usize,
    /// Logical state slots without snapshots and the dummy.
    pub usable_gdn_slots: usize,
}

/// What only the loaded weights can tell.
pub(super) struct LoadedWeights<'a> {
    pub resolved: &'a ResolvedLayers,
    pub arena_bytes: usize,
    pub native_aux: usize,
    pub use_hc: bool,
    /// `dflash2.config_meta` of the drafter in the pack.
    pub df_meta: Option<Vec<i32>>,
    /// Native MTP layers, 0 next to DFlash2 weights.
    pub mtp_layers: usize,
}

impl LoadShape {
    pub(super) fn resolve(
        arena: &WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        resolved: &ResolvedLayers,
        use_hc: bool,
        stream: OnecatStream,
    ) -> Result<Self> {
        let has_dflash2_weights = crate::blocks::dflash2::has_dflash2_weights(arena);
        let df_meta: Option<Vec<i32>> = if has_dflash2_weights && plan.mtp_steps > 0 {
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
        let mtp_layers = if !has_dflash2_weights && has_standalone_mtp_weights(arena) {
            count_mtp_layers(arena)
        } else {
            0
        };
        let aux = super::types::qwen4_extra_post_kv_headroom_bytes(
            plan.max_context,
            df_meta.as_deref(),
            arena,
        );
        Ok(Self::new(
            model_cfg,
            plan,
            LoadedWeights {
                resolved,
                arena_bytes: arena.manifest.arena_bytes as usize,
                native_aux: aux,
                use_hc,
                df_meta,
                mtp_layers,
            },
        ))
    }

    pub(super) fn new(
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        weights: LoadedWeights<'_>,
    ) -> Self {
        let LoadedWeights {
            resolved,
            arena_bytes,
            native_aux,
            use_hc,
            df_meta,
            mtp_layers,
        } = weights;
        let tp_size = plan.tp_size;
        let gdn_k_heads_local = model_cfg.linear_num_key_heads / tp_size;
        let gdn_v_heads_local = model_cfg.linear_num_value_heads / tp_size;

        let max_batch = resolve_max_batch(plan);
        let df_steps = if let Some(ref meta) = df_meta {
            let df_block = meta.get(6).copied().unwrap_or(8).max(2) as usize;
            let max_df_k = (df_block - 1).min(7);
            plan.mtp_steps.min(max_df_k)
        } else {
            0
        };
        let mtp_steps = if mtp_layers > 0 {
            plan.mtp_steps.min(5)
        } else {
            0
        };
        let mtp_kv_layers = if mtp_steps > 0 { mtp_layers } else { 0 };
        let spec_steps = df_steps.max(mtp_steps);
        // Dynamic VRAM-aware speculative batch cap: up to 64 on >=24 GiB GPUs (e.g. 32GB V100),
        // up to 32 on 16 GiB GPUs (fits GDN + KV cleanly without OOM).
        let spec_batch_cap = if plan.vram.total_vram_bytes >= 24 * 1024 * 1024 * 1024 {
            64
        } else {
            32
        };
        let spec_max_batch = if spec_steps > 0 {
            max_batch.clamp(1, spec_batch_cap)
        } else {
            0
        };
        let lane = &plan.prefill_lane;
        let (lane_extra_gdn_slots, prefill_lane_reserve_bytes) = if lane.enabled {
            (lane.max_concurrent_jobs, lane.estimated_vram_reserve_bytes)
        } else {
            (0, 0)
        };
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(spec_max_batch * (spec_steps + 1))
            .max(256);
        let spec_rbuf_nmax = spec_max_batch.max(1);
        let gdn_replay_eligible = spec_steps > 0
            && verify_replay_dims_eligible(
                resolved.num_gdn_layers,
                model_cfg.linear_key_head_dim as i32,
                model_cfg.linear_value_head_dim as i32,
                model_cfg.linear_conv_kernel_dim as i32,
                gdn_v_heads_local as i32,
                spec_rbuf_nmax,
                spec_steps + 1,
            );
        let (usable_gdn_slots, phys_gdn_slots) = compute_qwen4_gdn_slots(
            max_batch,
            spec_steps,
            spec_max_batch,
            lane_extra_gdn_slots,
            gdn_replay_eligible,
        );
        let hidden_size = model_cfg.hidden_size;
        let min_prepack_workspace_bytes = detect_moe_prepack_workspace_bytes(
            &resolved.layers,
            model_cfg.num_experts.max(1),
            hidden_size,
            (model_cfg.moe_intermediate_size / tp_size).max(1),
        );
        let df_kv_per_block = super::types::df_kv_per_block_bytes(
            df_meta.as_deref(),
            plan.block_size,
            tp_size,
            effective_df_kv_codec(plan.kv_codec),
        );
        Self {
            native_aux,
            budget: Qwen4KvBudgetArgs {
                usable_vram_bytes: plan.vram.usable_vram_bytes as usize,
                total_vram_bytes: plan.vram.total_vram_bytes as usize,
                nvlink_full_mesh: plan.nvlink_full_mesh,
                arena_bytes,
                tp_size,
                dcp_size: plan.dcp_size.max(1),
                vocab_size: model_cfg.vocab_size,
                hidden_size,
                local_q_heads: model_cfg.num_attention_heads / tp_size,
                local_kv_heads: (model_cfg.num_key_value_heads / tp_size).max(1),
                head_dim: model_cfg.head_dim,
                block_size: plan.block_size,
                kv_codec: plan.kv_codec,
                top_k: model_cfg.num_experts_per_tok.max(1),
                use_hc,
                num_kv_layers: resolved.num_kv_layers,
                num_gdn_layers: resolved.num_gdn_layers,
                has_qsa_indexer: resolved.has_qsa_indexer,
                qsa_idx_block_bytes: plan.scheduler.qsa_index.block_bytes(
                    tp_size,
                    plan.block_size,
                    resolved.qsa_indexer_dim.max(0) as usize,
                ),
                qsa_indexer_dim: resolved.qsa_indexer_dim as usize,
                gdn_k_heads_local,
                gdn_v_heads_local,
                gdn_k_head_dim: model_cfg.linear_key_head_dim,
                gdn_v_head_dim: model_cfg.linear_value_head_dim,
                gdn_conv_kernel: model_cfg.linear_conv_kernel_dim,
                phys_gdn_slots,
                enable_prefix_cache: plan.enable_prefix_cache,
                max_step_tokens,
                max_batch,
                spec_steps,
                spec_rbuf_nmax,
                df_kv_per_block,
                has_dflash2: df_meta.is_some(),
                mtp_kv_layers,
                min_prepack_workspace_bytes,
                prefill_lane_reserve_bytes,
                prefix_ratio: plan.scheduler.prefix_state_vram_ratio,
                min_kv_tokens_for_ctx: plan.max_context,
            },
            df_meta,
            df_steps,
            mtp_steps,
            spec_max_batch,
            usable_gdn_slots,
        }
    }

    /// Bytes of one raw index-key ring slot, per layer.
    pub(super) fn raw_k_slot_bytes(&self) -> usize {
        4 * self.budget.qsa_indexer_dim * 2
    }
}
