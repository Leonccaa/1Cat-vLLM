// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! How many paged KV blocks Muse-Glimmer gets once weights, drafter scratch and the ring are reserved.

use anyhow::Result;
use onecat_ops::{Session, device_query};
use onecat_plan::{SM70ExecutionPlan, VramBudget};
use onecat_weights::WeightArena;

use crate::blocks::dflash2::DFlash2Meta;

#[allow(clippy::too_many_arguments)]
pub(super) fn budget_shared_kv_blocks(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    tp: usize,
    num_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    df_meta: Option<&DFlash2Meta>,
    df_in_ring: bool,
    df_max_batch: usize,
    max_step_tokens: usize,
    swa_fixed_bytes: usize,
    extra_weight_bytes: usize,
) -> Result<usize> {
    let main_data =
        (block_size * local_kv_heads * head_dim * plan.kv_codec.bytes_per_elem_x2()) / 2;
    let main_scale = if plan.kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let main_per_blk = (num_layers * 2 * (main_data + main_scale)).max(1);
    let (df_per_blk, df_scratch) = match df_meta {
        Some(dm) => (
            dm.kv_bytes_per_block(tp, block_size, plan.kv_codec),
            dm.estimate_scratch_vram_bytes(tp, df_max_batch, max_step_tokens)
                .saturating_add(dm.rope_table_bytes(plan.max_context.max(4096))),
        ),
        None => (0, 0),
    };
    let per_blk = main_per_blk + if df_in_ring { 0 } else { df_per_blk };
    let free_now = device_query(sess.device_id())
        .map_or(plan.vram.kv_cache_bytes, |q| q.free_vram_bytes) as usize;
    let graph_headroom = if df_meta.is_some() && plan.enable_cudagraph {
        1024 * 1024 * 1024
    } else if plan.enable_cudagraph {
        512 * 1024 * 1024
    } else {
        256 * 1024 * 1024
    };
    let weight_delta = (arena.manifest.arena_bytes as usize)
        .saturating_add(extra_weight_bytes)
        .saturating_sub(plan.vram.estimated_weights_bytes as usize);
    // `plan.vram.kv_cache_bytes` already deducts QPN8/QPN4 LM-head, vision workspace, DFlash2
    // scratch/RoPE, and graph headroom inside `plan.vram.activation_workspace_bytes`; avoid
    // double-subtracting them here while keeping `live_budget` as the hard physical VRAM guard.
    let plan_budget = (plan.vram.kv_cache_bytes as usize)
        .saturating_sub(weight_delta)
        .saturating_sub(swa_fixed_bytes);
    let live_budget = free_now
        .saturating_sub(df_scratch)
        .saturating_sub(graph_headroom)
        .saturating_sub(swa_fixed_bytes);
    let usable_bytes = plan_budget.min(live_budget);
    // The planner counts blocks of every layer; with the SWA ring a block holds the global
    // layers only, so its block count is not a limit here (as for Inkling-2).
    let blocks = if swa_fixed_bytes > 0 {
        usable_bytes / per_blk
    } else {
        (usable_bytes / per_blk).min(plan.vram.num_kv_blocks.max(1))
    };
    VramBudget::require_blocks(blocks, 2)?;
    Ok(blocks)
}
