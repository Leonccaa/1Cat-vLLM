// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Live post-fixed-allocation KV + SWA ring + prefix-tail budgeter for Muse-Glimmer 1.5.
//!
//! Invoked AFTER weights, vision sidecar, `lm_head` (+ optional QPN), scratch, RoPE tables, and
//! DFlash-2 Phase-1 (`init_without_kv`) are all allocated and synced on the GPU. Sizes active SWA
//! rings, dynamic prefix state slots, and paged global KV directly from live `free_now` via
//! `blocks::kv_budget::query_live_kv_budget` — eliminating `#2228`'s phantom QPN/DFlash2/graph
//! overestimates and preventing tight-VRAM `0`-slot fallback expansion to 48..128 slots.

use anyhow::Result;
use onecat_ops::Session;
use onecat_plan::{Inkling2CacheLayout, SM70ExecutionPlan, VramBudget};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::dflash2::DFlash2Meta;
use crate::blocks::kv_budget::{
    DEFAULT_DEFERRED_RUNTIME_BYTES, PostKvDeferredReserve, default_graph_headroom_bytes,
    query_live_kv_budget,
};

use super::draft_ring;

pub(super) struct MuseGlimmerLiveBudget {
    pub(super) total_kv_blocks: usize,
    pub(super) num_prefix_state_slots: usize,
    pub(super) swa_layout: Option<Inkling2CacheLayout>,
    pub(super) ring_total: usize,
    pub(super) df_tail_blocks: usize,
    pub(super) df_ring_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_live_kv_and_swa_budget(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    rank: usize,
    tp: usize,
    total_layers: usize,
    num_swa_layers: usize,
    swa_window: usize,
    ring_on: bool,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    max_batch: usize,
    max_step_tokens: usize,
    max_pos: usize,
    df_meta: Option<&DFlash2Meta>,
    df_ring: bool,
    df_steps: usize,
    vision_scratch: usize,
    vision_weights: usize,
    env_prefix_slots: Option<usize>,
) -> Result<MuseGlimmerLiveBudget> {
    let paged_layers = total_layers - if ring_on { num_swa_layers } else { 0 };
    let main_data =
        (block_size * local_kv_heads * head_dim * plan.kv_codec.bytes_per_elem_x2()) / 2;
    let main_scale = if plan.kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let main_per_blk = (paged_layers * 2 * (main_data + main_scale)).max(1);
    let df_per_blk = match df_meta {
        Some(dm) if !df_ring => dm.kv_bytes_per_block(tp, block_size, plan.kv_codec),
        _ => 0,
    };
    let per_blk = main_per_blk + df_per_blk;

    // 1. Measure active-only SWA ring bytes (0 prefix slots) so prefix sizing sees exact free VRAM.
    let active_layout = ring_on.then(|| {
        Inkling2CacheLayout::resolve(
            paged_layers,
            num_swa_layers,
            0,
            0,
            plan.kv_codec,
            block_size,
            local_kv_heads,
            head_dim,
            swa_window,
            max_step_tokens,
            max_batch,
            0,
        )
    });
    let ring_total = active_layout.map_or(0, |l| (l.num_active_rings + 1) * l.ring_blocks + 1);
    let active_swa_bytes = active_layout.map_or(0, |l| l.total_swa_fixed_bytes);
    let active_df_ring_bytes = match df_meta {
        Some(dm) if df_ring => draft_ring::bytes(dm, tp, block_size, plan.kv_codec, ring_total),
        _ => 0,
    };
    let max_bt_est = max_pos.div_ceil(block_size).max(1);
    let step_io_est = (max_step_tokens * 8 + max_batch * (max_bt_est + 6) * 4 + 4 * 1024 * 1024)
        .next_multiple_of(1024 * 1024);

    let deferred = PostKvDeferredReserve {
        vision_workspace_bytes: vision_scratch,
        graph_headroom_bytes: default_graph_headroom_bytes(plan.enable_cudagraph, df_steps),
        prefill_lane_bytes: 0,
        deferred_runtime_bytes: DEFAULT_DEFERRED_RUNTIME_BYTES,
        post_kv_fixed_bytes: active_swa_bytes
            .saturating_add(active_df_ring_bytes)
            .saturating_add(step_io_est),
    };
    let weight_delta = (arena.manifest.arena_bytes as usize)
        .saturating_add(vision_weights)
        .saturating_sub(plan.vram.estimated_weights_bytes as usize);
    let fallback_plan_kv = (plan.vram.kv_cache_bytes as usize).saturating_sub(weight_delta);
    let live = query_live_kv_budget(sess, plan, deferred, fallback_plan_kv);

    // 2. Dynamically size L1 SWA prefix-tail slots from LIVE remaining VRAM after active rings,
    //    protecting the KV context floor so tight VRAM NEVER forces a 48..128-slot explosion (#2228).
    let (num_prefix_state_slots, swa_layout, df_tail_blocks, df_ring_bytes, prefix_fixed_bytes) =
        if let Some(base_l) = active_layout {
            let aux_bpb = Inkling2CacheLayout::bytes_per_block_per_visit(
                block_size,
                local_kv_heads,
                head_dim,
                plan.kv_codec,
            );
            let swa_slot_bytes = num_swa_layers * base_l.tail_blocks * aux_bpb;
            let df_slot_bytes = match df_meta {
                Some(dm) if df_ring => {
                    draft_ring::bytes(dm, tp, block_size, plan.kv_codec, base_l.tail_blocks)
                }
                _ => 0,
            };
            let prefix_slot_bytes = swa_slot_bytes.saturating_add(df_slot_bytes);
            let avail_u64 = live.avail_bytes as u64;
            let min_kv_bytes =
                target_live_min_kv_bytes(plan.max_context, block_size, per_blk, avail_u64);
            let (dyn_slots, _) = onecat_plan::compute_unified_prefix_state_slots(
                plan.enable_prefix_cache,
                prefix_slot_bytes as u64,
                avail_u64,
                max_batch,
                min_kv_bytes,
                plan.scheduler.prefix_state_vram_ratio,
            );
            let slots = if !plan.enable_prefix_cache {
                0
            } else if let Some(explicit) = env_prefix_slots {
                // Clamp explicit override so at least 16 paged global KV blocks always remain.
                let min_floor_bytes = 16usize.saturating_mul(per_blk);
                let max_fit = live
                    .avail_bytes
                    .saturating_sub(min_floor_bytes)
                    .checked_div(prefix_slot_bytes)
                    .unwrap_or(256);
                explicit.clamp(1, 256).min(max_fit)
            } else {
                dyn_slots
            };
            let final_l = Inkling2CacheLayout::resolve(
                paged_layers,
                num_swa_layers,
                0,
                0,
                plan.kv_codec,
                block_size,
                local_kv_heads,
                head_dim,
                swa_window,
                max_step_tokens,
                max_batch,
                slots,
            );
            let tail_blocks = slots * final_l.tail_blocks + 1;
            let total_df_ring = match df_meta {
                Some(dm) if df_ring => {
                    draft_ring::bytes(dm, tp, block_size, plan.kv_codec, ring_total + tail_blocks)
                }
                _ => 0,
            };
            let prefix_swa_extra = final_l
                .total_swa_fixed_bytes
                .saturating_sub(active_swa_bytes);
            let prefix_df_extra = total_df_ring.saturating_sub(active_df_ring_bytes);
            (
                slots,
                Some(final_l),
                tail_blocks,
                total_df_ring,
                prefix_swa_extra.saturating_add(prefix_df_extra),
            )
        } else {
            (0, None, 0, 0, 0)
        };

    let kv_bytes = live.avail_bytes.saturating_sub(prefix_fixed_bytes);
    let max_indexable = (i32::MAX as usize / block_size.max(1)).saturating_sub(1);
    let total_kv_blocks = (kv_bytes / per_blk).min(max_indexable);
    if rank == 0 {
        info!(
            used_live_query = live.used_live_query,
            free_now_mib = live.free_now_bytes >> 20,
            target_free_mib = live.target_free_bytes >> 20,
            deferred_mib = live.deferred_bytes >> 20,
            vision_ws_mib = vision_scratch >> 20,
            prefix_slots = num_prefix_state_slots,
            prefix_fixed_mib = prefix_fixed_bytes >> 20,
            kv_avail_mib = kv_bytes >> 20,
            total_kv_blocks,
            plan_kv_blocks = plan.vram.num_kv_blocks,
            "budgeted Muse-Glimmer live KV cache + SWA ring"
        );
    }
    VramBudget::require_blocks(total_kv_blocks, 2)?;
    Ok(MuseGlimmerLiveBudget {
        total_kv_blocks,
        num_prefix_state_slots,
        swa_layout,
        ring_total,
        df_tail_blocks,
        df_ring_bytes,
    })
}

fn target_live_min_kv_bytes(
    max_context: usize,
    block_size: usize,
    per_blk: usize,
    avail_bytes: u64,
) -> u64 {
    let blk = block_size.max(1);
    let ctx_bytes = |ctx: usize| -> u64 {
        (ctx.div_ceil(blk).saturating_add(1) as u64).saturating_mul(per_blk as u64)
    };
    let native = ctx_bytes(max_context.max(32_768));
    if avail_bytes >= native {
        return native;
    }
    let c128k = ctx_bytes(131_072.min(max_context.max(32_768)));
    if avail_bytes >= c128k {
        return c128k;
    }
    ctx_bytes(32_768).min(avail_bytes)
}
