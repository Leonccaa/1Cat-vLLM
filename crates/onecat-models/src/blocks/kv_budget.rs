// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Shared "All-Fixed-First, Size-KV-Last" Live VRAM Budgeter (safe Rust, zero unsafe).
//
// Architectural principle:
//   1. Allocate ALL fixed non-KV GPU buffers first (weights, LM head + QPN, scratch/workspace,
//      weight prepacks, DCP/vision sidecars, drafter non-KV weights & scratch), then `stream_sync`.
//   2. Query actual live `free_now` via `device_free_vram(sess.device_id())`.
//   3. Reserve ONLY:
//        (a) `target_free = total_vram * (1 - gpu_memory_util)` (strict `--gpu-memory-util` floor)
//        (b) `PostKvDeferredReserve` (genuinely unallocated post-KV items: lazy vision workspace,
//            CUDA Graph capture pool, optional Mini-PD lane, sampler/comm warmup, and any tiny
//            post-KV fixed buffers such as `StepDeviceStaging` or active SWA rings).
//   4. Allocate 100% of remaining budget to KV + dynamic prefix state — NEVER clamping downward
//      to a conservative pre-load `plan.vram.num_kv_blocks` estimate, while guaranteeing
//      `peak_used <= total_vram * gpu_memory_util` and zero OOM under multi-process occupancy.

use onecat_ops::{Session, device_free_vram, device_query};
use onecat_plan::SM70ExecutionPlan;

const MIB: usize = 1024 * 1024;

/// Default deferred runtime reserve for post-runner `SamplerBuffers`, `OverlapRankState`,
/// communicator warmup staging, and cuBLASLt runtime workspace headroom.
pub const DEFAULT_DEFERRED_RUNTIME_BYTES: usize = 160 * MIB;

/// Returns the CUDA Graph capture pool reserve in bytes:
/// - `64 MiB` when CUDA Graphs are disabled (`--no-cudagraph`)
/// - `160 MiB` when CUDA Graphs are enabled without speculative multi-tier graphs
/// - `256 MiB` when CUDA Graphs are enabled with speculative Draft/Verify/Sync graphs
#[inline]
pub const fn default_graph_headroom_bytes(enable_cudagraph: bool, spec_steps: usize) -> usize {
    if !enable_cudagraph {
        64 * MIB
    } else if spec_steps > 0 {
        256 * MIB
    } else {
        160 * MIB
    }
}

/// Genuine post-KV GPU allocations that do not yet exist when the free VRAM is measured right before
/// allocating the KV cache arena.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PostKvDeferredReserve {
    /// Lazy first-image vision encoder workspace (0 when vision is off or weights absent).
    pub vision_workspace_bytes: usize,
    /// CUDA Graph capture node/runtime pool headroom (`default_graph_headroom_bytes`).
    pub graph_headroom_bytes: usize,
    /// Optional Same-GPU Mini-PD prefill lane reserve (0 when Mini-PD is disabled).
    pub prefill_lane_bytes: usize,
    /// Post-runner `SamplerBuffers`, `OverlapRankState`, and communicator staging reserve.
    pub deferred_runtime_bytes: usize,
    /// Known runner-owned buffers allocated alongside or after KV (e.g. `StepDeviceStaging`,
    /// active SWA rings, PLE conv state, or standalone MTP non-KV scratch).
    pub post_kv_fixed_bytes: usize,
}

impl PostKvDeferredReserve {
    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.vision_workspace_bytes
            .saturating_add(self.graph_headroom_bytes)
            .saturating_add(self.prefill_lane_bytes)
            .saturating_add(self.deferred_runtime_bytes)
            .saturating_add(self.post_kv_fixed_bytes)
    }
}

/// Result of querying live GPU VRAM for KV + dynamic prefix-state sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveKvBudget {
    /// Available VRAM bytes for KV cache (and any dynamic prefix state carved from this pool).
    pub avail_bytes: usize,
    /// Raw free bytes reported by `device_free_vram` (`0` when falling back to plan).
    pub free_now_bytes: usize,
    /// Target unallocated VRAM floor (`total * (1 - gmu)`).
    pub target_free_bytes: usize,
    /// Sum of `PostKvDeferredReserve` components reserved beyond `target_free_bytes`.
    pub deferred_bytes: usize,
    /// `true` when sized from live `device_free_vram`; `false` when using `fallback_plan_kv_bytes`.
    pub used_live_query: bool,
}

/// Computes the desired unallocated GPU VRAM floor (`total * (1 - gpu_memory_util)`).
/// Falls back to `total.saturating_sub(usable)` when `gpu_memory_util` is unset (`<= 0`) in
/// legacy or synthetic unit-test plans.
#[inline]
pub fn target_free_vram_bytes(
    total_vram_bytes: u64,
    usable_vram_bytes: u64,
    gpu_memory_util: f32,
) -> usize {
    if total_vram_bytes == 0 {
        return 0;
    }
    if gpu_memory_util.is_finite() && (0.1..=0.98).contains(&gpu_memory_util) {
        let target_used = ((total_vram_bytes as f64) * f64::from(gpu_memory_util)) as u64;
        total_vram_bytes.saturating_sub(target_used) as usize
    } else {
        total_vram_bytes.saturating_sub(usable_vram_bytes) as usize
    }
}

/// Pure deterministic live KV budget formula shared by all V2 model runners and unit tests.
///
/// When `free_now_bytes` is `Some(free_now)`:
///   `avail = free_now - target_free(total, usable, gmu) - deferred.total_bytes()`.
///
/// When `free_now_bytes` is `None` (no CUDA device / synthetic test):
///   `avail = fallback_plan_kv_bytes - deferred.post_kv_fixed_bytes`.
pub fn compute_live_kv_budget(
    total_vram_bytes: u64,
    usable_vram_bytes: u64,
    gpu_memory_util: f32,
    free_now_bytes: Option<usize>,
    deferred: PostKvDeferredReserve,
    fallback_plan_kv_bytes: usize,
) -> LiveKvBudget {
    let target_free = target_free_vram_bytes(total_vram_bytes, usable_vram_bytes, gpu_memory_util);
    let deferred_bytes = deferred.total_bytes();
    match free_now_bytes {
        Some(free_now) => LiveKvBudget {
            avail_bytes: free_now
                .saturating_sub(target_free)
                .saturating_sub(deferred_bytes),
            free_now_bytes: free_now,
            target_free_bytes: target_free,
            deferred_bytes,
            used_live_query: true,
        },
        None => LiveKvBudget {
            avail_bytes: fallback_plan_kv_bytes.saturating_sub(deferred.post_kv_fixed_bytes),
            free_now_bytes: 0,
            target_free_bytes: target_free,
            deferred_bytes,
            used_live_query: false,
        },
    }
}

/// Queries live device VRAM and computes the exact
/// available KV + prefix-state budget honoring `plan.gpu_memory_util` and `deferred` reserves.
pub fn query_live_kv_budget(
    sess: &Session,
    plan: &SM70ExecutionPlan,
    deferred: PostKvDeferredReserve,
    fallback_plan_kv_bytes: usize,
) -> LiveKvBudget {
    let device = sess.device_id();
    match device_query(device).and_then(|q| Ok((q, device_free_vram(device)?))) {
        Ok((q, free)) => {
            let total = if q.total_vram_bytes > 0 {
                q.total_vram_bytes
            } else {
                plan.vram.total_vram_bytes
            };
            compute_live_kv_budget(
                total,
                plan.vram.usable_vram_bytes,
                plan.gpu_memory_util,
                Some(free as usize),
                deferred,
                fallback_plan_kv_bytes,
            )
        }
        Err(_) => compute_live_kv_budget(
            plan.vram.total_vram_bytes,
            plan.vram.usable_vram_bytes,
            plan.gpu_memory_util,
            None,
            deferred,
            fallback_plan_kv_bytes,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const GIB_USIZE: usize = 1024 * 1024 * 1024;

    #[test]
    fn live_kv_budget_hits_exact_gmu_ceiling_without_downward_plan_clamp() {
        // 16 GiB ECC-ON V100 (16,150 MiB total), 9.0 GiB already allocated for fixed weights +
        // scratch + prepacks, leaving 7,150 MiB free. Even if pre-load plan underestimated KV at
        // 2.0 GiB, live budget reclaims the full headroom up to `gmu = 0.90`!
        let total = 16_150u64 * (MIB as u64);
        let free_now = 7_150 * MIB;
        let deferred = PostKvDeferredReserve {
            vision_workspace_bytes: 0,
            graph_headroom_bytes: default_graph_headroom_bytes(true, 4),
            prefill_lane_bytes: 0,
            deferred_runtime_bytes: DEFAULT_DEFERRED_RUNTIME_BYTES,
            post_kv_fixed_bytes: 64 * MIB,
        };
        let b = compute_live_kv_budget(
            total,
            13_000u64 * (MIB as u64), // conservative pre-load usable_vram_bytes must NOT trap VRAM
            0.90,
            Some(free_now),
            deferred,
            2 * GIB_USIZE,
        );
        assert!(b.used_live_query);
        // target_free = 16,150 * (1 - 0.90f32) ~= 1,615 MiB (within 1 KiB of f32 rounding);
        // deferred = 256 + 160 + 64 = 480 MiB; avail ~= 5,055 MiB (vs conservative 2,048 MiB!).
        assert!(b.target_free_bytes.abs_diff(1_615 * MIB) < 1024);
        assert_eq!(b.deferred_bytes, 480 * MIB);
        assert!(b.avail_bytes.abs_diff(5_055 * MIB) < 1024);

        // Peak VRAM invariant: fixed + kv + deferred + target_free == total!
        let peak_used = (total as usize - free_now) + b.avail_bytes + b.deferred_bytes;
        assert_eq!(peak_used + b.target_free_bytes, total as usize);
        assert!(peak_used.abs_diff(14_535 * MIB) < 1024);
    }

    #[test]
    fn live_kv_budget_respects_external_occupancy_and_gmu_097() {
        // 32 GiB V100 with 24.5 GiB already used (e.g. Muse-Glimmer TP1 weights + scratch),
        // gmu = 0.92 => target_free = 2.56 GiB, free_now = 7.5 GiB, vision_ws = 600 MiB.
        let total = 32 * GIB;
        let free_now = 7_680 * MIB;
        let deferred = PostKvDeferredReserve {
            vision_workspace_bytes: 600 * MIB,
            graph_headroom_bytes: default_graph_headroom_bytes(true, 7),
            prefill_lane_bytes: 0,
            deferred_runtime_bytes: DEFAULT_DEFERRED_RUNTIME_BYTES,
            post_kv_fixed_bytes: 384 * MIB,
        };
        let b92 = compute_live_kv_budget(total, 0, 0.92, Some(free_now), deferred, 0);
        let b97 = compute_live_kv_budget(total, 0, 0.97, Some(free_now), deferred, 0);
        assert!(
            b92.avail_bytes > 3_500 * MIB,
            "got {} MiB",
            b92.avail_bytes / MIB
        );
        assert!(b97.avail_bytes > b92.avail_bytes + 1_500 * MIB);

        // Without the live measurement: `fallback_plan_kv_bytes - post_kv_fixed`.
        let fb = compute_live_kv_budget(total, 28 * GIB, 0.90, None, deferred, 4 * GIB_USIZE);
        assert!(!fb.used_live_query);
        assert_eq!(fb.avail_bytes, 4 * GIB_USIZE - 384 * MIB);
    }
}
