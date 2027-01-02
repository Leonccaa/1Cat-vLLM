// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Dynamic Live-VRAM Sub-Batch Budgeting for `VisionBridge`.

use onecat_ops::Session;
use onecat_vision::{VisionTower, VisionWorkspace};

/// Safety floor kept free during ViT sub-batch scratch allocation so runtime allocator rounding
/// and concurrent scatter/sampler buffers never hit `cudaErrorMemoryAllocation`.
const VIT_SUBBATCH_SAFETY_MARGIN_BYTES: usize = 64 * 1024 * 1024;

/// Computes the largest merged-token sub-batch cap `<= max_merged_cap` whose encode buffers
/// (`encode_bytes` of the merged tokens) fit inside `(live_free_bytes + reusable_scratch_bytes)`
/// minus a safety margin. Returns at least `1` so single-item progress is never blocked by
/// zero-sizing.
pub(super) fn dynamic_vit_subbatch_token_limit(
    encode_bytes: impl Fn(usize) -> usize,
    live_free_bytes: usize,
    reusable_scratch_bytes: usize,
    max_merged_cap: usize,
) -> usize {
    let cap = max_merged_cap.max(1);
    let budget = live_free_bytes
        .saturating_add(reusable_scratch_bytes)
        .saturating_sub(VIT_SUBBATCH_SAFETY_MARGIN_BYTES);
    if encode_bytes(cap) <= budget {
        return cap;
    }
    let mut lo = 1usize;
    let mut hi = cap;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if encode_bytes(mid) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo.max(1)
}

/// Queries live device free VRAM and resolves the safe sub-batch merged-token cap for `vt`. A
/// workspace on views allocates nothing: its caller sized it for `max_merged_cap`.
pub(super) fn resolve_live_subbatch_limit(
    sess: &Session,
    vt: &VisionTower,
    ws: &VisionWorkspace,
    max_merged_cap: usize,
) -> usize {
    if ws.is_fixed() {
        return max_merged_cap;
    }
    let merge = vt.config().merge_size;
    let patches_per_token = (merge * merge).max(1);
    let Ok(free) = onecat_ops::device_free_vram(sess.device_id()) else {
        return max_merged_cap.max(1);
    };
    dynamic_vit_subbatch_token_limit(
        |merged| {
            vt.encode_buffer_bytes(merged * patches_per_token, 1)
                .total()
        },
        free as usize,
        ws.encode_scratch_bytes(),
        max_merged_cap,
    )
}

#[cfg(test)]
mod tests {
    use onecat_plan::{VisionDequantBytes, VisionWorkspaceDims};
    use onecat_vision::VISION_ROWS_UNCHUNKED;

    use super::*;

    /// Bytes of an encode of `merged` tokens in the Qwen4-VL tower.
    fn qwen4_vl_encode_bytes(gated_blocks: bool) -> impl Fn(usize) -> usize {
        let dims = VisionWorkspaceDims {
            fetched_block_bytes: 0,
            hidden_size: 1152,
            intermediate_size: 4304,
            head_dim: 72,
            patch_dim: 1536,
            merge_size: 2,
            projector_hidden_size: 4608,
            text_hidden_size: 2048,
            rows_per_chunk: VISION_ROWS_UNCHUNKED,
            gated_blocks,
            gated_merger: false,
            has_pos_embed: true,
            qk_norm: false,
            split_slack_rows: 256,
        };
        move |merged| {
            dims.buffer_bytes(merged * 4, 1, 0, VisionDequantBytes::default())
                .total()
        }
    }

    #[test]
    fn dynamic_subbatch_keeps_full_4096_when_headroom_is_ample_and_shrinks_under_pressure() {
        let plain = qwen4_vl_encode_bytes(false);
        let mib = 1024 * 1024usize;
        // 768 MiB free comfortably holds a full 4,096-token non-gated Qwen4-VL encode (~653 MiB).
        assert_eq!(
            dynamic_vit_subbatch_token_limit(&plain, 768 * mib, 0, 4096),
            4096
        );
        // Tight free VRAM (320 MiB) shrinks multi-image sub-batch well below 4,096 while keeping
        // >= 1,280 tokens per pass.
        let tight = dynamic_vit_subbatch_token_limit(&plain, 320 * mib, 0, 4096);
        assert!(
            (1280..2048).contains(&tight),
            "unexpected tight cap {tight}"
        );
        // Gated SwiGLU MLP requires ~1.65x more scratch, so the cap shrinks further.
        let gated =
            dynamic_vit_subbatch_token_limit(qwen4_vl_encode_bytes(true), 768 * mib, 0, 4096);
        assert!(
            (2048..4096).contains(&gated),
            "unexpected gated cap {gated}"
        );
        // Reusable existing scratch counts toward available budget.
        let reused = dynamic_vit_subbatch_token_limit(&plain, 128 * mib, 640 * mib, 4096);
        assert_eq!(reused, 4096);
    }
}
