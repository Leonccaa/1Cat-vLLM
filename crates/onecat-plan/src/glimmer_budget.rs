// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Muse-Glimmer's KV split when its sliding-window layers keep a ring.
//!
//! Three of every four Muse-Glimmer layers (39 of 52) and all of its DFlash-2 drafter's layers use
//! a 2048-token sliding window. With the ring (the default; `ONECAT_GLIMMER_SWA_RING=0` turns it
//! off) they keep a fixed ring per running sequence and only the global layers take paged blocks,
//! so the context a request can reach is counted from the global layers alone.
//!
//! Prefix-state slots are resolved dynamically via [`compute_unified_prefix_state_slots`] rather
//! than hardcoded to 16, scaling smoothly with free VRAM while preserving the KV context floor.

use crate::Inkling2CacheLayout;
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};
use crate::state_pool_budget::compute_unified_prefix_state_slots;
use crate::vram_budget::target_min_kv_bytes;

const WINDOW: usize = 2048;

/// Resolved Muse-Glimmer ring/global KV split with dynamic prefix-state slot budget.
pub(crate) struct GlimmerRingSplit {
    pub(crate) eff_kv_bytes: u64,
    pub(crate) swa_fixed_bytes: u64,
    pub(crate) kv_block_bytes: u64,
    pub(crate) prefix_slots: usize,
}

/// Resolves Muse-Glimmer's active SWA ring + dynamic prefix-tail pool vs paged global KV,
/// or returns `None` when the model is not Muse-Glimmer or its ring is disabled.
pub(crate) fn ring_split(
    model_cfg: &ModelConfig,
    config: &EngineConfig,
    drafter_kv_layers: u64,
    max_chunk: usize,
    kv_cache_bytes: u64,
    prefix_ratio: f32,
) -> Option<GlimmerRingSplit> {
    let ring_on = std::env::var("ONECAT_GLIMMER_SWA_RING").map_or(true, |v| v.trim() != "0");
    if model_cfg.family != ModelFamily::MuseGlimmer || !ring_on {
        return None;
    }
    let layers = model_cfg.num_kv_layers();
    let global = (layers / 4).max(1);
    let swa_main = layers.saturating_sub(global);
    let swa_draft = drafter_kv_layers as usize;
    let local_kv = (model_cfg.num_key_value_heads / config.tp_size.max(1)).max(1);
    let max_batch = config.max_concurrency.clamp(1, 64);

    // 1. Measure active-only SWA ring bytes (0 prefix slots) so prefix sizing sees exact free VRAM.
    let base_layout = Inkling2CacheLayout::resolve(
        global,
        swa_main,
        0,
        swa_draft,
        config.kv_codec,
        config.block_size,
        local_kv,
        model_cfg.head_dim,
        WINDOW,
        max_chunk,
        max_batch,
        0,
    );
    let active_ring_bytes = base_layout.total_swa_fixed_bytes as u64;
    let free_after_rings = kv_cache_bytes.saturating_sub(active_ring_bytes);
    let global_bpb = (base_layout.total_global_bytes_per_block as u64).max(1);
    let min_kv = target_min_kv_bytes(config, model_cfg, global_bpb, free_after_rings);
    let aux_bpb = Inkling2CacheLayout::bytes_per_block_per_visit(
        config.block_size,
        local_kv,
        model_cfg.head_dim,
        config.kv_codec,
    ) as u64;
    let slot_bytes = ((swa_main + swa_draft) as u64)
        .saturating_mul(base_layout.tail_blocks as u64)
        .saturating_mul(aux_bpb);

    let (dyn_slots, _) = compute_unified_prefix_state_slots(
        config.enable_prefix_cache,
        slot_bytes,
        free_after_rings,
        max_batch,
        min_kv,
        prefix_ratio,
    );
    let prefix_slots = if config.enable_prefix_cache {
        std::env::var("ONECAT_GLIMMER_PREFIX_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(dyn_slots, |s| s.clamp(1, 256))
    } else {
        0
    };

    let layout = Inkling2CacheLayout::resolve(
        global,
        swa_main,
        0,
        swa_draft,
        config.kv_codec,
        config.block_size,
        local_kv,
        model_cfg.head_dim,
        WINDOW,
        max_chunk,
        max_batch,
        prefix_slots,
    );
    let fixed = layout.total_swa_fixed_bytes as u64;
    Some(GlimmerRingSplit {
        eff_kv_bytes: kv_cache_bytes.saturating_sub(fixed),
        swa_fixed_bytes: fixed,
        kv_block_bytes: (layout.total_global_bytes_per_block as u64).max(1),
        prefix_slots,
    })
}
