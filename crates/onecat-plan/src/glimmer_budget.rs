// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
//! Muse-Glimmer's KV split when its sliding-window layers keep a ring.
//!
//! Three of every four Muse-Glimmer layers (39 of 52) and all of its DFlash-2 drafter's layers use
//! a 2048-token sliding window. With the ring (the default; `ONECAT_GLIMMER_SWA_RING=0` turns it
//! off) they keep a fixed ring per running sequence and only the global layers take paged blocks,
//! so the context a request can reach is counted from the global layers alone.

use crate::Inkling2CacheLayout;
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};

const WINDOW: usize = 2048;
const PREFIX_SLOTS: usize = 16;

/// `(bytes for paged blocks, fixed ring bytes, bytes per paged block)`, or `None` when the model
/// is not Muse-Glimmer or its ring is off.
pub(crate) fn ring_split(
    model_cfg: &ModelConfig,
    config: &EngineConfig,
    drafter_kv_layers: u64,
    max_chunk: usize,
    kv_cache_bytes: u64,
) -> Option<(u64, u64, u64)> {
    let ring_on = std::env::var("ONECAT_GLIMMER_SWA_RING").map_or(true, |v| v.trim() != "0");
    if model_cfg.family != ModelFamily::MuseGlimmer || !ring_on {
        return None;
    }
    let layers = model_cfg.num_kv_layers();
    let global = (layers / 4).max(1);
    let layout = Inkling2CacheLayout::resolve(
        global,
        layers - global,
        0,
        drafter_kv_layers as usize,
        config.kv_codec,
        config.block_size,
        (model_cfg.num_key_value_heads / config.tp_size.max(1)).max(1),
        model_cfg.head_dim,
        WINDOW,
        max_chunk,
        config.max_concurrency.clamp(1, 64),
        if config.enable_prefix_cache {
            PREFIX_SLOTS
        } else {
            0
        },
    );
    let fixed = layout.total_swa_fixed_bytes as u64;
    Some((
        kv_cache_bytes.saturating_sub(fixed),
        fixed,
        (layout.total_global_bytes_per_block as u64).max(1),
    ))
}
