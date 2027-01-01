// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Dynamic Live-VRAM Sub-Batch Budgeting for `VisionBridge`.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{OnecatStream, Session};
use onecat_vision::{VisionTower, VisionTowerConfig, VisionWorkspace};

use super::{ResolvedVisionItem, VisionEmbedCache};
use crate::VisionStepInput;

/// Safety floor kept free during ViT sub-batch scratch allocation so runtime allocator rounding
/// and concurrent scatter/sampler buffers never hit `cudaErrorMemoryAllocation`.
const VIT_SUBBATCH_SAFETY_MARGIN_BYTES: usize = 64 * 1024 * 1024;

/// Computes the largest merged-token sub-batch cap `<= max_merged_cap` whose estimated
/// `VisionWorkspace` footprint fits inside `(live_free_bytes + reusable_scratch_bytes)` minus a
/// safety margin. Returns at least `1` so single-item progress is never blocked by zero-sizing.
pub(super) fn dynamic_vit_subbatch_token_limit(
    cfg: &VisionTowerConfig,
    is_gated_mlp: bool,
    live_free_bytes: usize,
    reusable_scratch_bytes: usize,
    max_merged_cap: usize,
) -> usize {
    let cap = max_merged_cap.max(1);
    let budget = live_free_bytes
        .saturating_add(reusable_scratch_bytes)
        .saturating_sub(VIT_SUBBATCH_SAFETY_MARGIN_BYTES);
    let m2 = (cfg.merge_size * cfg.merge_size).max(1);
    if VisionWorkspace::estimated_vram_bytes_for(cfg, cap.saturating_mul(m2), 1, is_gated_mlp)
        <= budget
    {
        return cap;
    }
    let mut lo = 1usize;
    let mut hi = cap;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let need =
            VisionWorkspace::estimated_vram_bytes_for(cfg, mid.saturating_mul(m2), 1, is_gated_mlp);
        if need <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo.max(1)
}

/// Queries live device free VRAM and resolves the safe sub-batch merged-token cap for `vt`.
pub(super) fn resolve_live_subbatch_limit(
    sess: &Session,
    vt: &VisionTower,
    ws: &VisionWorkspace,
    max_merged_cap: usize,
) -> usize {
    let Ok(free) = onecat_ops::device_free_vram(sess.device_id()) else {
        return max_merged_cap.max(1);
    };
    dynamic_vit_subbatch_token_limit(
        vt.config(),
        vt.is_gated_mlp(),
        (free as usize).saturating_sub(vt.fetch_bytes()),
        ws.encode_scratch_bytes(),
        max_merged_cap,
    )
}

/// Releases stale ViT encode scratch if needed and uploads ordered cached/miss embeddings into
/// `ws.d_vision_embeds` without holding ~500+ MiB of intermediate ViT activations simultaneously.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_resolved_embeds(
    sess: &Session,
    ws: &mut VisionWorkspace,
    embed_cache: &VisionEmbedCache,
    vision_inputs: &[VisionStepInput],
    resolved: &[ResolvedVisionItem],
    miss_host: Option<(&[u16], &[usize])>,
    total_tokens: usize,
    hidden: usize,
    stream: OnecatStream,
) -> Result<()> {
    let needed_bytes = total_tokens.saturating_mul(hidden).saturating_mul(2);
    if ws.encode_scratch_bytes() > 0 && ws.vision_embeds_len() < needed_bytes {
        ws.release_encode_scratch(sess, stream)?;
    }
    ws.ensure_vision_embeds_capacity_on_stream(sess, total_tokens, hidden, stream)?;
    let dst_base = ws.vision_embeds_mut_ptr();
    let mut tok_off = 0usize;
    for item in resolved {
        match *item {
            ResolvedVisionItem::DeviceHit { ptr, tokens } => {
                ops_mem::memcpy_d2d_async(
                    dst_base.elem_add::<u16>(tok_off * hidden),
                    ptr,
                    tokens * hidden * 2,
                    stream,
                )?;
                tok_off += tokens;
            }
            ResolvedVisionItem::HostHit { key, tokens } => {
                let Some(slice) = embed_cache.peek(key) else {
                    bail!("VisionEmbedCache hit entry missing before upload");
                };
                ops_mem::memcpy_h2d_slice_async(
                    dst_base.elem_add::<u16>(tok_off * hidden),
                    slice,
                    stream,
                )?;
                tok_off += tokens;
            }
            ResolvedVisionItem::Precomputed { input_idx, tokens } => {
                let Some(ref embeds) = vision_inputs[input_idx].precomputed_embeds_fp16 else {
                    bail!("precomputed multimodal embeddings missing at index {input_idx}");
                };
                if embeds.len() != tokens.saturating_mul(hidden) {
                    bail!(
                        "precomputed multimodal embeddings len {} != {} * {}",
                        embeds.len(),
                        tokens,
                        hidden
                    );
                }
                ops_mem::memcpy_h2d_slice_async(
                    dst_base.elem_add::<u16>(tok_off * hidden),
                    embeds.as_slice(),
                    stream,
                )?;
                tok_off += tokens;
            }
            ResolvedVisionItem::Miss { miss_idx, tokens } => {
                if let Some((host, offsets)) = miss_host {
                    let start = offsets[miss_idx] * hidden;
                    ops_mem::memcpy_h2d_slice_async(
                        dst_base.elem_add::<u16>(tok_off * hidden),
                        &host[start..start + tokens * hidden],
                        stream,
                    )?;
                }
                tok_off += tokens;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_vl_cfg() -> VisionTowerConfig {
        VisionTowerConfig {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            head_dim: 72,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            projector_hidden_size: 4608,
            text_hidden_size: 2048,
            layer_norm_eps: 1e-6,
            rope_theta: 10000.0,
            neox_rope: true,
            merge_grouped_patches: true,
            dst_channel_first_patches: true,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 256 * 32 * 32,
            max_pixels: 4096 * 32 * 32,
        }
    }

    #[test]
    fn dynamic_subbatch_keeps_full_4096_when_headroom_is_ample_and_shrinks_under_pressure() {
        let cfg = qwen4_vl_cfg();
        let mib = 1024 * 1024usize;
        // 768 MiB free comfortably holds a full 4,096-token non-gated Qwen4-VL encode (~653 MiB).
        assert_eq!(
            dynamic_vit_subbatch_token_limit(&cfg, false, 768 * mib, 0, 4096),
            4096
        );
        // Tight free VRAM (320 MiB) shrinks multi-image sub-batch well below 4,096 while keeping
        // >= 1,280 tokens per pass.
        let tight = dynamic_vit_subbatch_token_limit(&cfg, false, 320 * mib, 0, 4096);
        assert!(
            (1280..2048).contains(&tight),
            "unexpected tight cap {tight}"
        );
        // Gated SwiGLU MLP requires ~1.65x more scratch, so the cap shrinks further.
        let gated = dynamic_vit_subbatch_token_limit(&cfg, true, 768 * mib, 0, 4096);
        assert!(
            (2048..4096).contains(&gated),
            "unexpected gated cap {gated}"
        );
        // Reusable existing scratch counts toward available budget.
        let reused = dynamic_vit_subbatch_token_limit(&cfg, false, 128 * mib, 640 * mib, 4096);
        assert_eq!(reused, 4096);
    }
}
