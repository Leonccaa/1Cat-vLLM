// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Qwen3.5 / Qwen3.8 Dense live KV + dynamic GDN prefix pool budgeting (safe Rust).

use onecat_ops::Session;
use onecat_plan::{KvCodecKind, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::VisionBridge;
use crate::blocks::dflash2::DFlash2Meta;
use crate::blocks::kv_budget::{
    DEFAULT_DEFERRED_RUNTIME_BYTES, PostKvDeferredReserve, default_graph_headroom_bytes,
    query_live_kv_budget,
};

/// Computes logical GDN slot count for `Qwen35DenseRank` (`active_base + spec verify scratch`).
#[inline]
pub(super) fn compute_qwen35_logical_gdn_slots(
    max_batch: usize,
    spec_enabled: bool,
    mtp_max_batch: usize,
    mtp_steps: usize,
    lane_extra_slots: usize,
) -> usize {
    let active_base = max_batch + 4 + lane_extra_slots;
    if spec_enabled {
        active_base + mtp_max_batch * (mtp_steps + 1)
    } else {
        active_base
    }
}

/// Computes `(mtp_max_batch, logical_usable_gdn_slots, phys_usable_gdn_slots)` for
/// `Qwen35DenseRank`: logical slots keep full `C=16` speculative candidate headroom while
/// physical GPU `conv_state`/`ssm_state` slots decouple to `max_batch + 4 + lane_extra_slots`
/// whenever 3-in-1 verify replay is eligible (reclaiming 3.0–4.8 GiB/GPU on 27B TP2).
#[inline]
pub(super) fn compute_qwen35_spec_gdn_sizing(
    max_batch: usize,
    spec_enabled: bool,
    mtp_steps: usize,
    replay_eligible: bool,
    lane_extra_slots: usize,
) -> (usize, usize, usize) {
    let mtp_max_batch = if spec_enabled {
        max_batch.clamp(1, 16)
    } else {
        0
    };
    let logical_usable_slots = compute_qwen35_logical_gdn_slots(
        max_batch,
        spec_enabled,
        mtp_max_batch,
        mtp_steps,
        lane_extra_slots,
    );
    let phys_usable_slots = if spec_enabled && replay_eligible {
        (max_batch + 4 + lane_extra_slots).min(logical_usable_slots)
    } else {
        logical_usable_slots
    };
    (mtp_max_batch, logical_usable_slots, phys_usable_slots)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_qwen35_gdn_and_prefix_budget(
    num_gdn_layers: usize,
    k_heads_local: usize,
    v_heads_local: usize,
    k_head_dim: usize,
    v_head_dim: usize,
    conv_kernel: usize,
    phys_usable_gdn_slots: usize,
    mtp_max_batch: usize,
    max_batch: usize,
    enable_prefix_cache: bool,
    plan_kv_cache_bytes: u64,
    plan_gdn_state_bytes: u64,
    prefix_ratio: f32,
    extra_non_gdn_reserved_bytes: usize,
) -> (usize, usize, usize) {
    if num_gdn_layers == 0 {
        return (0, 0, 0);
    }
    let qkv_dim_local = 2 * k_heads_local * k_head_dim + v_heads_local * v_head_dim;
    let conv_slot_bytes = qkv_dim_local * conv_kernel.saturating_sub(1) * 2;
    let ssm_slot_bytes = v_heads_local * k_head_dim * v_head_dim * 4;
    let per_slot_bytes =
        num_gdn_layers.saturating_mul(conv_slot_bytes.saturating_add(ssm_slot_bytes));
    let replay_bytes =
        if mtp_max_batch > 0 && k_head_dim == 128 && v_head_dim == 128 && conv_kernel == 4 {
            let rbuf_layer = 2
                * mtp_max_batch
                * 8
                * (k_heads_local * 128 + v_heads_local * 128 + v_heads_local * 2)
                * 4;
            let chist_layer = 2 * mtp_max_batch * 8 * qkv_dim_local * 2;
            num_gdn_layers * (rbuf_layer + chist_layer)
        } else {
            0
        };
    let base_pool_bytes = (phys_usable_gdn_slots + 1)
        .saturating_mul(per_slot_bytes)
        .saturating_add(replay_bytes);
    let total_kv_and_gdn_avail = (plan_kv_cache_bytes as usize)
        .saturating_add(plan_gdn_state_bytes as usize)
        .saturating_sub(extra_non_gdn_reserved_bytes);
    let free_vram_after_base = total_kv_and_gdn_avail.saturating_sub(base_pool_bytes);
    let (prefix_slots, prefix_budget_bytes) = crate::blocks::gdn_pool::prefix_slots_with_ratio(
        enable_prefix_cache,
        num_gdn_layers,
        conv_slot_bytes,
        ssm_slot_bytes,
        free_vram_after_base,
        max_batch,
        0,
        prefix_ratio,
    );
    let total_gdn_bytes = base_pool_bytes.saturating_add(prefix_budget_bytes);
    let extra_gdn_vram_bytes = total_gdn_bytes.saturating_sub(plan_gdn_state_bytes as usize);
    (extra_gdn_vram_bytes, prefix_slots, prefix_budget_bytes)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn compute_qwen35_kv_blocks_budget(
    plan_kv_cache_bytes: usize,
    plan_num_kv_blocks: usize,
    main_kv_per_block: usize,
    mtp_kv_per_block: usize,
    df_kv_per_block: usize,
    has_dflash2: bool,
    extra_gdn_vram_bytes: usize,
    multitier_graph_headroom: usize,
    weight_delta: usize,
    df_scratch: usize,
    prefill_lane_reserve_bytes: usize,
) -> usize {
    if !has_dflash2 {
        let extra_total = extra_gdn_vram_bytes
            .saturating_add(multitier_graph_headroom)
            .saturating_add(weight_delta)
            .saturating_add(prefill_lane_reserve_bytes);
        if extra_total == 0 {
            return plan_num_kv_blocks;
        }
        let trim = extra_total.div_ceil(mtp_kv_per_block.max(1));
        return plan_num_kv_blocks.saturating_sub(trim);
    }
    let total_per_block = (main_kv_per_block + df_kv_per_block).max(1);
    let extra_reserved = weight_delta
        .saturating_add(df_scratch)
        .saturating_add(multitier_graph_headroom)
        .saturating_add(extra_gdn_vram_bytes)
        .saturating_add(prefill_lane_reserve_bytes);
    let avail_kv_bytes = plan_kv_cache_bytes.saturating_sub(extra_reserved);
    (avail_kv_bytes / total_per_block).min(plan_num_kv_blocks)
}

/// Live post-fixed-allocation KV + GDN prefix budgeter for `Qwen35DenseRank`.
///
/// Called AFTER weights, RoPE, `lm_head` (+ `BoundedW8A8`), `Qwen35Scratch`, in-place FP8
/// prepack, `VisionBridge`, and DFlash2 Phase-1 (`init_without_kv`) are all allocated and synced.
#[allow(clippy::too_many_arguments)]
pub(super) fn budget_live_kv_and_gdn(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    rank: usize,
    tp_size: usize,
    num_kv_layers: usize,
    num_gdn_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    gdn_k_heads_local: usize,
    gdn_v_heads_local: usize,
    gdn_k_head_dim: usize,
    gdn_v_head_dim: usize,
    gdn_conv_kernel: usize,
    phys_usable_gdn_slots: usize,
    max_batch: usize,
    max_step_tokens: usize,
    max_blocks_per_seq_cap: usize,
    mtp_steps: usize,
    mtp_max_batch: usize,
    df_meta: Option<&DFlash2Meta>,
    has_standalone_mtp: bool,
    prefill_lane_reserve_bytes: usize,
    log_budget: bool,
) -> (usize, usize) {
    let main_data =
        (block_size * local_kv_heads * head_dim * plan.kv_codec.bytes_per_elem_x2()) / 2;
    let main_scale = if plan.kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let main_kv_per_block = num_kv_layers * 2 * (main_data + main_scale);
    let (has_df, df_kv_per_block, mtp_or_main_per_block) = match df_meta {
        Some(meta) => (
            true,
            meta.kv_bytes_per_block(tp_size, block_size, plan.kv_codec),
            main_kv_per_block,
        ),
        None => {
            let mtp_b = if !has_standalone_mtp || mtp_max_batch == 0 {
                0
            } else if plan.kv_codec == KvCodecKind::Fp16 {
                2 * (block_size * local_kv_heads * (head_dim + std::mem::size_of::<f32>()))
            } else {
                2 * (main_data + main_scale)
            };
            (false, 0, (main_kv_per_block + mtp_b).max(1))
        }
    };
    let per_block = if has_df {
        (main_kv_per_block + df_kv_per_block).max(1)
    } else {
        mtp_or_main_per_block
    };

    let (conv_slot_bytes, ssm_slot_bytes, base_gdn_phys_bytes) = if num_gdn_layers > 0 {
        let qkv_dim_local =
            2 * gdn_k_heads_local * gdn_k_head_dim + gdn_v_heads_local * gdn_v_head_dim;
        let conv_b = qkv_dim_local * gdn_conv_kernel.saturating_sub(1) * 2;
        let ssm_b = gdn_v_heads_local * gdn_k_head_dim * gdn_v_head_dim * 4;
        let per_slot = num_gdn_layers.saturating_mul(conv_b.saturating_add(ssm_b));
        let replay_b = if mtp_max_batch > 0
            && gdn_k_head_dim == 128
            && gdn_v_head_dim == 128
            && gdn_conv_kernel == 4
        {
            let rbuf_l = 2
                * mtp_max_batch
                * 8
                * (gdn_k_heads_local * 128 + gdn_v_heads_local * 128 + gdn_v_heads_local * 2)
                * 4;
            let chist_l = 2 * mtp_max_batch * 8 * qkv_dim_local * 2;
            num_gdn_layers * (rbuf_l + chist_l)
        } else {
            0
        };
        (
            conv_b,
            ssm_b,
            (phys_usable_gdn_slots + 1)
                .saturating_mul(per_slot)
                .saturating_add(replay_b),
        )
    } else {
        (0, 0, 0)
    };

    let step_io_est =
        (max_step_tokens * 8 + max_batch * (max_blocks_per_seq_cap + 6) * 4 + 4 * 1024 * 1024)
            .next_multiple_of(1024 * 1024);
    let mtp_non_kv_est = if has_standalone_mtp {
        192 * 1024 * 1024
    } else {
        0
    };
    let deferred = PostKvDeferredReserve {
        vision_workspace_bytes: VisionBridge::estimated_post_kv_workspace_bytes(arena),
        graph_headroom_bytes: default_graph_headroom_bytes(plan.enable_cudagraph, mtp_steps),
        prefill_lane_bytes: prefill_lane_reserve_bytes,
        deferred_runtime_bytes: DEFAULT_DEFERRED_RUNTIME_BYTES,
        post_kv_fixed_bytes: base_gdn_phys_bytes
            .saturating_add(step_io_est)
            .saturating_add(mtp_non_kv_est),
    };
    let weight_delta = (arena.manifest.arena_bytes as usize)
        .saturating_sub(plan.vram.estimated_weights_bytes as usize);
    let fallback_plan_avail = (plan.vram.kv_cache_bytes as usize)
        .saturating_add(plan.vram.gdn_state_bytes as usize)
        .saturating_sub(weight_delta)
        .saturating_sub(prefill_lane_reserve_bytes);
    let live = query_live_kv_budget(sess, plan, deferred, fallback_plan_avail);

    let min_kv_bytes = if plan.max_context > 0 && block_size > 0 {
        plan.max_context
            .div_ceil(block_size)
            .saturating_add(1)
            .saturating_mul(per_block)
    } else {
        0
    };
    let (prefix_slots, prefix_budget_bytes) = if num_gdn_layers > 0 {
        crate::blocks::gdn_pool::prefix_slots_with_ratio(
            plan.enable_prefix_cache,
            num_gdn_layers,
            conv_slot_bytes,
            ssm_slot_bytes,
            live.avail_bytes,
            max_batch,
            min_kv_bytes,
            plan.scheduler.prefix_state_vram_ratio,
        )
    } else {
        (0, 0)
    };
    let kv_avail_bytes = live.avail_bytes.saturating_sub(prefix_budget_bytes);
    let max_indexable = (i32::MAX as usize / block_size.max(1)).saturating_sub(1);
    let budgeted = (kv_avail_bytes / per_block).min(max_indexable);
    if log_budget && rank == 0 {
        info!(
            used_live_query = live.used_live_query,
            kv_codec = plan.kv_codec.as_str(),
            mtp_max_batch,
            has_dflash2 = has_df,
            free_now_mb = live.free_now_bytes / (1024 * 1024),
            target_free_mb = live.target_free_bytes / (1024 * 1024),
            deferred_mb = live.deferred_bytes / (1024 * 1024),
            total_kv_blocks = budgeted,
            plan_kv_blocks = plan.vram.num_kv_blocks,
            prefix_gdn_slots = prefix_slots,
            prefill_lane_reserve_mb = prefill_lane_reserve_bytes / (1024 * 1024),
            "budgeted Qwen35Dense live KV cache blocks + dynamic GDN prefix pool"
        );
    }
    (budgeted, prefix_budget_bytes)
}

#[cfg(test)]
#[path = "buffers_tests.rs"]
mod sizing_tests;
