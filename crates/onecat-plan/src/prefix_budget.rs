// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Shared GPU snapshot sizing for preflight and post-load allocation.
//! Delegates directly to [`crate::state_pool_budget::compute_unified_prefix_state_slots`].
use crate::state_pool_budget::compute_unified_prefix_state_slots;

/// Returns `(slots, bytes per rank)`. Context and KV floors always take priority, while
/// honoring `--prefix-state-vram-ratio` without silently clipping at `free / 4`.
pub fn compute_dynamic_prefix_gdn_slots_plan(
    enable_prefix_cache: bool,
    num_gdn_layers: usize,
    gdn_slot_bytes: u64,
    free_vram_after_base: u64,
    max_batch: usize,
    min_kv_bytes: u64,
    prefix_ratio: f32,
) -> (usize, u64) {
    if num_gdn_layers == 0 {
        return (0, 0);
    }
    compute_unified_prefix_state_slots(
        enable_prefix_cache,
        gdn_slot_bytes,
        free_vram_after_base,
        max_batch,
        min_kv_bytes,
        prefix_ratio,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram_budget::{GIB, MIB};

    #[test]
    fn ratio_limits_warm_promotion_without_relaxing_kv_floor() {
        let budget = |ratio, floor| {
            compute_dynamic_prefix_gdn_slots_plan(true, 32, 32 * MIB, 4 * GIB, 32, floor, ratio)
        };
        assert_eq!(budget(0.05, 0), (6, 192 * MIB));
        assert_eq!(budget(0.50, 0), (32, GIB));
        assert_eq!(budget(0.55, 4 * GIB - 64 * MIB), (2, 64 * MIB));
        assert_eq!(budget(0.05, 4 * GIB), (0, 0));
    }
}
