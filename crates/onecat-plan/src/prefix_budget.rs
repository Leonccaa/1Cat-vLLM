// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
//! Shared GPU snapshot sizing for preflight and post-load allocation.
use crate::vram_budget::{GIB, MIB, TIGHT_POST_BASE_BYTES};

/// Returns (slots, bytes per rank). The configured ratio is an upper bound, including
/// when trying to cover all warm streams. Context and KV floors always take priority.
pub fn compute_dynamic_prefix_gdn_slots_plan(
    enable_prefix_cache: bool,
    num_gdn_layers: usize,
    gdn_slot_bytes: u64,
    free_vram_after_base: u64,
    max_batch: usize,
    min_kv_bytes: u64,
    prefix_ratio: f32,
) -> (usize, u64) {
    if !enable_prefix_cache
        || num_gdn_layers == 0
        || gdn_slot_bytes == 0
        || free_vram_after_base == 0
    {
        return (0, 0);
    }
    const MIN_BUDGET: u64 = 384 * MIB;
    const MAX_BUDGET: u64 = 4 * GIB;
    let kv_safe_cap = free_vram_after_base / 4;
    let ctx_safe_cap = if min_kv_bytes > 0 {
        free_vram_after_base.saturating_sub(min_kv_bytes)
    } else {
        kv_safe_cap
    };
    let ratio_cap = (free_vram_after_base as f64 * f64::from(prefix_ratio)) as u64;
    let hard_cap = kv_safe_cap.min(ctx_safe_cap).min(ratio_cap);
    let base_budget = (free_vram_after_base / 5)
        .clamp(MIN_BUDGET, MAX_BUDGET)
        .min(hard_cap);
    let max_slots = if free_vram_after_base < TIGHT_POST_BASE_BYTES {
        max_batch.saturating_mul(2).clamp(8, 256)
    } else {
        max_batch.saturating_mul(6).clamp(64, 256)
    };
    let base_slots = ((base_budget / gdn_slot_bytes) as usize).min(max_slots);
    let desired_warm = max_batch.saturating_add(2).min(max_slots);
    let max_safe_slots = ((hard_cap / gdn_slot_bytes) as usize).min(max_slots);
    let slots = if base_slots < desired_warm && max_safe_slots > base_slots {
        desired_warm.min(max_safe_slots)
    } else {
        base_slots
    };
    (slots, (slots as u64).saturating_mul(gdn_slot_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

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
