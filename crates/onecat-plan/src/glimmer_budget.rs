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
use crate::accel::OnecwPackProbe;
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};
use crate::state_pool_budget::compute_unified_prefix_state_slots;
use crate::vram_budget::{MIB, target_min_kv_bytes};

const WINDOW: usize = 2048;

/// Context-proportional RoPE tables and family-specific post-KV allocations (Muse-Glimmer
/// QPN8/QPN4 LM-head + vision workspace + DFlash2 scratch; Gemma 4 dual RoPE tables).
pub(crate) fn family_aux_headroom_bytes(
    model_cfg: &ModelConfig,
    config: &EngineConfig,
    pack_probe: Option<OnecwPackProbe>,
    mtp_steps: usize,
    max_tokens: u64,
    ctx_tokens: usize,
) -> u64 {
    let h_u64 = model_cfg.hidden_size as u64;
    let mut aux = match model_cfg.family {
        ModelFamily::Gemma4 => {
            let gd = model_cfg.head_dim.max(512) as u64;
            (ctx_tokens.max(1024) as u64)
                .saturating_mul((model_cfg.head_dim as u64) + gd)
                .saturating_mul(4)
        }
        ModelFamily::MuseGlimmer => {
            let local_v = (model_cfg.vocab_size as u64).div_ceil(config.tp_size.max(1) as u64);
            // Keep conservative QPN8/QPN4 headroom when no `.1cw` manifest is available;
            // skip it when the manifest proves `lm_head` is quantized (NVFP4/FP8/INT8).
            let fp16_lm_head = pack_probe.is_none_or(|p| p.has_fp16_lm_head);
            let qpn_lm = if !model_cfg.tie_word_embeddings && fp16_lm_head {
                (local_v.saturating_mul(h_u64) * 3) / 2
            } else {
                0
            };
            let vision_extra = if pack_probe.is_some_and(|p| p.has_vision_weights) {
                crate::VISION_WORKSPACE_HEADROOM_BYTES as u64
            } else if pack_probe.is_none()
                && model_cfg.architecture.contains("ConditionalGeneration")
                && crate::vision_switch::vision_switched_on()
            {
                (1024 * MIB) + (crate::VISION_WORKSPACE_HEADROOM_BYTES as u64)
            } else {
                0
            };
            let df_extra = if mtp_steps > 0 {
                let fp16_df = pack_probe.is_none_or(|p| p.has_fp16_dflash2);
                let df_floor = if fp16_df { 512 * MIB } else { 192 * MIB };
                (max_tokens * (h_u64 * 10 + 4096) * 2).max(df_floor)
            } else {
                0
            };
            let target_rope = (ctx_tokens.max(4096) as u64)
                .saturating_mul(model_cfg.head_dim as u64)
                .saturating_mul(4);
            qpn_lm
                .saturating_add(vision_extra)
                .saturating_add(df_extra)
                .saturating_add(target_rope)
        }
        _ => {
            let rdim = model_cfg.rotary_dim.max(64) as u64;
            (ctx_tokens.max(4096) as u64)
                .saturating_mul(rdim)
                .saturating_mul(4)
        }
    };
    if model_cfg.family != ModelFamily::MuseGlimmer
        && pack_probe.is_some_and(|p| p.has_vision_weights)
    {
        aux = aux.saturating_add(crate::VISION_WORKSPACE_HEADROOM_BYTES as u64);
    }
    aux
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue_2228_nvfp4_glimmer_skips_phantom_fp16_lm_head_qpn_charge() {
        let cfg = EngineConfig {
            tp_size: 1,
            mtp_steps: 7,
            ..EngineConfig::default()
        };
        let model = ModelConfig::from_json_value(&serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
            "text_config": {
                "vocab_size": 262144,
                "hidden_size": 5120,
                "intermediate_size": 16384,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "tie_word_embeddings": false
            }
        }))
        .unwrap();
        let nvfp4_probe = OnecwPackProbe {
            has_fp16_lm_head: false,
            has_fp16_dflash2: false,
            has_vision_weights: true,
            ..OnecwPackProbe::default()
        };
        let fp16_probe = OnecwPackProbe {
            has_fp16_lm_head: true,
            has_fp16_dflash2: true,
            ..nvfp4_probe
        };
        let aux_nvfp4 = family_aux_headroom_bytes(&model, &cfg, Some(nvfp4_probe), 7, 4096, 65536);
        let aux_fp16 = family_aux_headroom_bytes(&model, &cfg, Some(fp16_probe), 7, 4096, 65536);
        // NVFP4 lm_head saves ~1.88 GiB phantom QPN8/QPN4 charge vs FP16 lm_head!
        assert!(
            aux_fp16 - aux_nvfp4 >= 1800 * MIB,
            "expected >=1.8 GiB saved on NVFP4 lm_head, got {} MiB",
            (aux_fp16 - aux_nvfp4) / MIB
        );
    }

    /// The drafter allocates no cos/sin table (it reads the target's or computes a step's rows),
    /// so what drafting adds to the headroom does not grow with the context.
    #[test]
    fn a_glimmer_drafter_reserves_no_rope_table_of_its_own() {
        let cfg = EngineConfig::default();
        let model = ModelConfig::from_json_value(&serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {"hidden_size": 5120, "num_hidden_layers": 52, "head_dim": 128}
        }))
        .unwrap();
        let drafting = |ctx: usize| {
            family_aux_headroom_bytes(&model, &cfg, None, 7, 4096, ctx)
                - family_aux_headroom_bytes(&model, &cfg, None, 0, 4096, ctx)
        };
        assert!(drafting(65_536) > 0);
        assert_eq!(drafting(1_048_576), drafting(65_536));
    }
}
