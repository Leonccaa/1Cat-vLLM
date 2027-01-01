// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Unified Declarative Prefix-State Pool Budgeter (L1 GPU Hot + L2 CPU Warm).
//
// Single source of truth for sizing L1 GPU prefix-state slots and L2 CPU pinned state slabs
// across every stateful model family (GDN, GDP, SConv, DeepSeek-V4.1 C2+ring, SWA rings),
// eliminating per-model hardcoded `16`-slot caps and respecting `--prefix-state-vram-ratio`
// without ever starving the minimum KV floor or host page cache (PLE/mmap).

use std::fs;

use serde::{Deserialize, Serialize};

use crate::config::{EngineConfig, KvCodecKind};
use crate::model_config::{ModelConfig, ModelFamily};
use crate::scheduler_config::{
    DEFAULT_PREFIX_STATE_VRAM_RATIO, MAX_PREFIX_STATE_VRAM_RATIO, MIN_PREFIX_STATE_VRAM_RATIO,
};
use crate::vram_budget::{GIB, MIB, TIGHT_POST_BASE_BYTES, gdn_slot_bytes_per_rank};

/// Threshold separating tiny per-slot states (e.g. DeepSeek-V4.1 ~1.5 MiB/slot) from medium/large
/// recurrent or sliding-window tail states (15–90 MiB/slot).
const SMALL_SLOT_BYTES_THRESHOLD: u64 = 4 * MIB;
/// Maximum L1 GPU prefix slots for small-slot families (DeepSeek-V4.1 2048-slot tier).
pub const MAX_L1_SMALL_STATE_SLOTS: usize = 2048;
/// Maximum L1 GPU prefix slots for medium/large-slot families (long tail handled by L2 Host RAM).
pub const MAX_L1_LARGE_STATE_SLOTS: usize = 256;
/// Maximum L2 CPU warm prefix state slots per rank (pre-bounded chunked HostStateSlab ceiling).
pub const MAX_L2_HOST_STATE_SLOTS: usize = 4096;
/// Minimum L2 slots required before auto-enabling the lazy-pinned State-Only L2 pool.
const MIN_AUTO_L2_STATE_SLOTS: usize = 16;
/// Hard ceiling on total host RAM auto-provisioned for State-Only L2 across all ranks.
const MAX_AUTO_L2_STATE_RAM_BYTES: u64 = 32 * GIB;
/// Minimum GPU budget floor when VRAM permits (512 MiB for medium/large slots).
const MIN_LARGE_L1_BUDGET_BYTES: u64 = 512 * MIB;
/// Maximum GPU budget cap for medium/large slots so long-context KV retains >= 45–75% of VRAM.
const MAX_LARGE_L1_BUDGET_BYTES: u64 = 6 * GIB;
/// Maximum GPU budget cap for small slots (4 GiB covers 2048+ DeepSeek-V4.1 slots).
const MAX_SMALL_L1_BUDGET_BYTES: u64 = 4 * GIB;
/// Host header prepended to serialized SWA-ring prefix slots (`[seq_len: u64, valid_magic: u64]`).
pub const SWA_HOST_META_HEADER_BYTES: u64 = 16;

/// Semantic classification of per-sequence non-KV prefix state maintained by a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixStateKind {
    /// Pure paged attention (e.g. Gemma 4, dense full-attention Llama/Qwen).
    #[default]
    None,
    /// Irreversible compressed recurrent/conv state (GDN, GDP, DeepSeek-V4.1 C2+ring).
    /// True detachment (after L1+L2 eviction) requires FlashStates Unit Eviction.
    Recurrent,
    /// Pure sliding-window tail ring (e.g. Muse-Glimmer SWA-2048).
    /// Losing the tail uses SGLang Tombstone semantics and never destroys Global KV.
    SlidingWindow,
    /// Combines irreversible short-conv/recurrent state with an SWA ring (Inkling-2).
    HybridRecurrentAndSwa,
}

impl PrefixStateKind {
    #[inline]
    pub const fn has_prefix_state(self) -> bool {
        !matches!(self, Self::None)
    }

    /// True when the prefix state is purely a finite sliding-window KV tail (no infinite-horizon
    /// recurrent state), so detaching an expired tail must NOT unit-evict Global KV.
    #[inline]
    pub const fn is_pure_sliding_window(self) -> bool {
        matches!(self, Self::SlidingWindow)
    }
}

/// Declarative L1 GPU + L2 CPU prefix-state budget resolved once in `onecat-plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrefixStateBudget {
    pub kind: PrefixStateKind,
    /// Per-rank GPU bytes for one L1 prefix snapshot slot.
    pub gpu_bytes_per_slot: u64,
    /// Per-rank pinned host bytes for one L2 prefix snapshot slot.
    pub host_bytes_per_slot: u64,
    /// Planned L1 GPU hot prefix state slots.
    pub l1_gpu_slots: usize,
    /// `true` once `SM70ExecutionPlan::resolve` explicitly evaluated `l1_gpu_slots` (so a genuine
    /// tight-VRAM `0` is never mistaken for an unplanned synthetic test struct).
    #[serde(default)]
    pub l1_gpu_slots_resolved: bool,
    /// Planned L2 CPU warm prefix state slots (lazy chunk-pinned in `HostStateSlab`).
    pub l2_host_slots: usize,
    /// Hard byte ceiling per rank for `HostStateSlab` (always `l2_host_slots * host_bytes_per_slot`).
    pub l2_host_bytes_per_rank: u64,
    /// True when L2 state tier was auto-enabled from safe host RAM without explicit `--hicache-gb`.
    pub l2_auto_enabled: bool,
}

impl PrefixStateBudget {
    #[inline]
    pub const fn l2_state_enabled(&self) -> bool {
        self.kind.has_prefix_state()
            && self.l2_host_slots > 0
            && self.l2_host_bytes_per_rank > 0
            && self.host_bytes_per_slot > 0
    }
}

/// Resolves the unified L1 GPU prefix-state slot count and GPU bytes per rank.
///
/// Guarantees:
/// 1. Hard KV floor (`min_kv_bytes`) ALWAYS takes priority over prefix state slots.
/// 2. Honors `--prefix-state-vram-ratio` (`[0.05, 0.55]`) without silently clipping at `free / 4`.
/// 3. Eliminates hardcoded `16`-slot ceilings: targets `max(48, max_batch * 4)` warm slots for
///    medium/large state families and scales up to `2048` slots for tiny-slot families.
pub fn compute_unified_prefix_state_slots(
    enable_prefix_cache: bool,
    slot_bytes: u64,
    free_vram_after_base: u64,
    max_batch: usize,
    min_kv_bytes: u64,
    prefix_ratio: f32,
) -> (usize, u64) {
    if !enable_prefix_cache || slot_bytes == 0 || free_vram_after_base == 0 {
        return (0, 0);
    }
    let eff_ratio = if prefix_ratio.is_finite() {
        prefix_ratio.clamp(MIN_PREFIX_STATE_VRAM_RATIO, MAX_PREFIX_STATE_VRAM_RATIO) as f64
    } else {
        DEFAULT_PREFIX_STATE_VRAM_RATIO as f64
    };
    let is_small = slot_bytes <= SMALL_SLOT_BYTES_THRESHOLD;
    let ratio_cap = (free_vram_after_base as f64 * eff_ratio) as u64;
    // Large/medium state families (> 4 MiB/slot) ALWAYS preserve >= 75% of free VRAM for KV
    // blocks (`kv_safe_cap = free / 4`) because `DEFAULT_PREFIX_STATE_VRAM_RATIO` is `0.50`
    // (calibrated for tiny ~1.5 MiB DeepSeek-V4.1 slots). Explicit lower ratios (`< 0.25`) tighten
    // further via `ratio_cap`, while overflow beyond GPU L1 is served losslessly by CPU L2!
    let kv_safe_cap = if is_small {
        ratio_cap
    } else {
        free_vram_after_base / 4
    };
    let ctx_safe_cap = if min_kv_bytes > 0 {
        free_vram_after_base.saturating_sub(min_kv_bytes)
    } else {
        kv_safe_cap
    };
    let hard_cap = kv_safe_cap.min(ctx_safe_cap).min(ratio_cap);
    if hard_cap < slot_bytes {
        return (0, 0);
    }

    let (max_slots, base_budget, desired_warm) = if is_small {
        let cap_bytes = hard_cap.min(MAX_SMALL_L1_BUDGET_BYTES);
        (
            MAX_L1_SMALL_STATE_SLOTS,
            cap_bytes,
            max_batch
                .saturating_mul(8)
                .clamp(64, MAX_L1_SMALL_STATE_SLOTS),
        )
    } else if free_vram_after_base < TIGHT_POST_BASE_BYTES {
        let max_s = max_batch
            .saturating_mul(2)
            .clamp(8, MAX_L1_LARGE_STATE_SLOTS);
        let target_b = (free_vram_after_base / 5)
            .clamp(384 * MIB, 4 * GIB)
            .min(hard_cap);
        (max_s, target_b, max_batch.saturating_add(2).min(max_s))
    } else {
        let max_s = max_batch
            .saturating_mul(6)
            .clamp(64, MAX_L1_LARGE_STATE_SLOTS);
        let target_b = (free_vram_after_base / 4)
            .clamp(MIN_LARGE_L1_BUDGET_BYTES, MAX_LARGE_L1_BUDGET_BYTES)
            .min(hard_cap);
        (max_s, target_b, max_batch.saturating_add(2).min(max_s))
    };

    let base_slots = ((base_budget / slot_bytes) as usize).min(max_slots);
    let max_safe_slots = ((hard_cap / slot_bytes) as usize).min(max_slots);
    let slots = if base_slots < desired_warm && max_safe_slots > base_slots {
        desired_warm.min(max_safe_slots)
    } else {
        base_slots
    };
    (slots, (slots as u64).saturating_mul(slot_bytes))
}

/// Probes container-aware (cgroup v2), `RLIMIT_MEMLOCK` (`/proc/self/limits`), and host
/// (`/proc/meminfo`) available RAM in bytes, deducting OS headroom and weight/PLE mmap
/// page-cache reserve so pinned L2 slabs never evict PLE tables or fail `cudaHostRegister`.
pub fn probe_safe_host_ram_bytes(estimated_weights_bytes: u64, has_ple_mmap: bool) -> u64 {
    let Some((total_ram, avail_ram)) = read_linux_ram_bounds() else {
        return 0;
    };
    let ram_safe =
        compute_safe_host_ram_bytes(total_ram, avail_ram, estimated_weights_bytes, has_ple_mmap);
    match read_linux_memlock_limit_bytes() {
        // Reserve 25% of finite `RLIMIT_MEMLOCK` for CUDA/NCCL/IB/pinned I/O buffers.
        Some(limit) => ram_safe.min((limit / 4).saturating_mul(3)),
        None => ram_safe,
    }
}

/// Reads the soft `RLIMIT_MEMLOCK` limit (`Max locked memory`) from `/proc/self/limits` in pure
/// safe Rust (zero `unsafe`). Returns `None` when unlimited or unavailable.
pub fn read_linux_memlock_limit_bytes() -> Option<u64> {
    let limits = fs::read_to_string("/proc/self/limits").ok()?;
    parse_memlock_limit_from_proc_limits(&limits)
}

pub(crate) fn parse_memlock_limit_from_proc_limits(proc_limits: &str) -> Option<u64> {
    for line in proc_limits.lines() {
        if let Some(rest) = line.strip_prefix("Max locked memory") {
            let soft = rest.split_whitespace().next()?;
            if soft.eq_ignore_ascii_case("unlimited") {
                return None;
            }
            return soft.parse::<u64>().ok();
        }
    }
    None
}

/// Pure deterministic safe-host-RAM formula shared by live probing and unit tests.
pub fn compute_safe_host_ram_bytes(
    total_ram_bytes: u64,
    avail_ram_bytes: u64,
    estimated_weights_bytes: u64,
    has_ple_mmap: bool,
) -> u64 {
    if avail_ram_bytes == 0 {
        return 0;
    }
    let os_reserve = if total_ram_bytes > 0 {
        (total_ram_bytes / 4).clamp(8 * GIB, 16 * GIB)
    } else {
        (avail_ram_bytes / 3).min(16 * GIB)
    };
    // Qwen4/Gemma4 PLE mmap tables hold ~20 GiB in Linux page cache; protect 24 GiB explicitly.
    let mmap_reserve = if has_ple_mmap {
        24 * GIB
    } else {
        (estimated_weights_bytes / 2).min(16 * GIB)
    };
    avail_ram_bytes.saturating_sub(os_reserve.saturating_add(mmap_reserve))
}

fn read_linux_ram_bounds() -> Option<(u64, u64)> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let mut mem_total = 0u64;
    let mut mem_avail = 0u64;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            mem_total = parse_meminfo_kib(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            mem_avail = parse_meminfo_kib(rest);
        }
    }
    if mem_avail == 0 {
        return None;
    }
    // Clamp by cgroup v2 remaining quota when running inside a memory-limited container.
    if let (Ok(max_s), Ok(cur_s)) = (
        fs::read_to_string("/sys/fs/cgroup/memory.max"),
        fs::read_to_string("/sys/fs/cgroup/memory.current"),
    ) && let (Ok(cg_max), Ok(cg_cur)) =
        (max_s.trim().parse::<u64>(), cur_s.trim().parse::<u64>())
    {
        let cg_avail = cg_max.saturating_sub(cg_cur);
        mem_total = if mem_total == 0 {
            cg_max
        } else {
            mem_total.min(cg_max)
        };
        mem_avail = mem_avail.min(cg_avail);
    }
    Some((mem_total, mem_avail))
}

fn parse_meminfo_kib(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|v| v.parse::<u64>().ok())
        .map_or(0, |kib| kib.saturating_mul(1024))
}

/// Resolves L2 CPU pinned state pool capacity `(l2_slots, l2_bytes_per_rank, auto_enabled)`.
///
/// - When the user passed an explicit `--hicache-gb > 0`: carves a bounded share inside
///   `explicit_prefix_hicache_bytes_per_rank` (35%–50% when full KV HiCache is active, or up
///   to 100% for state-only families like DeepSeek-V4.1), never exceeding the explicit budget.
/// - When `--hicache-gb` was omitted (`explicit == 0`) and `auto_l2_state_pool == true`:
///   provisions a container/PLE-safe lazy-pinned State-Only L2 pool (`<= 16.7%` of safe RAM,
///   capped at 32 GiB total / 4096 slots per rank).
#[allow(clippy::too_many_arguments)]
pub fn resolve_l2_state_pool_budget(
    kind: PrefixStateKind,
    supports_l2_state_offload: bool,
    supports_full_kv_hicache: bool,
    enable_prefix_cache: bool,
    host_bytes_per_slot: u64,
    tp_size: usize,
    explicit_prefix_hicache_bytes_per_rank: u64,
    auto_l2_state_pool: bool,
    safe_host_ram_bytes: u64,
) -> (usize, u64, bool) {
    if !enable_prefix_cache
        || !kind.has_prefix_state()
        || !supports_l2_state_offload
        || host_bytes_per_slot == 0
    {
        return (0, 0, false);
    }
    let tp = tp_size.max(1) as u64;
    let max_bytes_cap = (MAX_L2_HOST_STATE_SLOTS as u64).saturating_mul(host_bytes_per_slot);

    if explicit_prefix_hicache_bytes_per_rank > 0 {
        let target_bytes = if supports_full_kv_hicache {
            // Hybrid GDN/SWA models use Premix HostStateSlab as their primary zero-KV-DMA L2 tier
            // and spill evicted units into L2HostHiCache (#2086); split 50/50 up to the slot cap.
            let half = explicit_prefix_hicache_bytes_per_rank / 2;
            half.min(max_bytes_cap)
        } else {
            explicit_prefix_hicache_bytes_per_rank.min(max_bytes_cap)
        };
        let slots = (target_bytes / host_bytes_per_slot) as usize;
        return (
            slots,
            (slots as u64).saturating_mul(host_bytes_per_slot),
            false,
        );
    }

    if !auto_l2_state_pool || safe_host_ram_bytes == 0 {
        return (0, 0, false);
    }
    let total_cap = (safe_host_ram_bytes / 6).min(MAX_AUTO_L2_STATE_RAM_BYTES);
    let per_rank_cap = (total_cap / tp).min(max_bytes_cap);
    let slots = (per_rank_cap / host_bytes_per_slot) as usize;
    if slots < MIN_AUTO_L2_STATE_SLOTS {
        return (0, 0, false);
    }
    (
        slots,
        (slots as u64).saturating_mul(host_bytes_per_slot),
        true,
    )
}

/// Estimates per-rank GPU and Host bytes for one prefix-state snapshot slot for any model family.
/// Returns `(kind, gpu_slot_bytes, host_slot_bytes)`.
pub fn estimate_prefix_state_slot_bytes(
    model_cfg: &ModelConfig,
    config: &EngineConfig,
    kv_codec: KvCodecKind,
    mtp_kv_layers: u64,
) -> (PrefixStateKind, u64, u64) {
    let kind = model_cfg.prefix_state_kind();
    let tp = config.tp_size().max(1);
    let pp = config.pp_size().max(1);
    match kind {
        PrefixStateKind::None => (PrefixStateKind::None, 0, 0),
        PrefixStateKind::Recurrent => match model_cfg.family {
            ModelFamily::DeepseekV41 => {
                // Local stage layers x (144 * 512 * 2B win ring) + c2_states x (2 * 512 * 4B).
                let local_layers = model_cfg.num_hidden_layers.div_ceil(pp).max(1) as u64;
                let ring_bytes = local_layers.saturating_mul(144 * 512 * 2);
                let c2_bytes = local_layers.saturating_mul(2 * 512 * 4);
                let slot = ring_bytes.saturating_add(c2_bytes);
                (kind, slot, slot)
            }
            ModelFamily::GlmLoop => {
                // Cycle-1 128-token 576-dim FP16 SWA ring per local loop layer (max 16 on Stage 1).
                let max_loop = model_cfg.glm_loop.loop_layers.clamp(1, 16) as u64;
                let slot = max_loop.saturating_mul(144 * 576 * 2);
                (kind, slot, slot)
            }
            ModelFamily::Mistral5 => {
                let slot = crate::mistral5_config::mistral5_gdp_slot_bytes_per_rank(model_cfg, tp);
                (kind, slot, slot)
            }
            _ => {
                let slot = gdn_slot_bytes_per_rank(model_cfg, tp);
                (kind, slot, slot)
            }
        },
        PrefixStateKind::SlidingWindow => {
            // Muse-Glimmer: 39/52 SWA-2048 main layers + optional DFlash2 SWA draft layers.
            let ring_on =
                std::env::var("ONECAT_GLIMMER_SWA_RING").map_or(true, |v| v.trim() != "0");
            if !ring_on {
                return (PrefixStateKind::None, 0, 0);
            }
            let total_layers = model_cfg.num_kv_layers();
            let global = (total_layers / 4).max(1);
            let swa_main = total_layers.saturating_sub(global);
            let swa_draft = mtp_kv_layers as usize;
            let local_kv = (model_cfg.num_key_value_heads / tp).max(1);
            const GLIMMER_SWA_WINDOW: usize = 2048;
            let tail_blocks = crate::Inkling2CacheLayout::compute_tail_blocks(
                GLIMMER_SWA_WINDOW,
                config.block_size,
            );
            let bpb = crate::Inkling2CacheLayout::bytes_per_block_per_visit(
                config.block_size,
                local_kv,
                model_cfg.head_dim,
                kv_codec,
            );
            let gpu_slot = ((swa_main + swa_draft) * tail_blocks * bpb) as u64;
            let host_slot = if gpu_slot > 0 {
                gpu_slot.saturating_add(SWA_HOST_META_HEADER_BYTES)
            } else {
                0
            };
            (kind, gpu_slot, host_slot)
        }
        PrefixStateKind::HybridRecurrentAndSwa => {
            let local_layers = model_cfg.num_kv_layers().div_ceil(pp);
            let global_main = (local_layers / 6).max(1);
            let swa_main = local_layers.saturating_sub(global_main);
            let swa_mtp = (mtp_kv_layers as usize).saturating_sub(1);
            let local_kv = (model_cfg.num_key_value_heads / tp).max(1);
            let window = if mtp_kv_layers > 0 { 1032 } else { 1024 };
            let tail_blocks =
                crate::Inkling2CacheLayout::compute_tail_blocks(window, config.block_size);
            let bpb = crate::Inkling2CacheLayout::bytes_per_block_per_visit(
                config.block_size,
                local_kv,
                model_cfg.head_dim,
                kv_codec,
            );
            let swa_slot = ((swa_main + swa_mtp) * tail_blocks * bpb) as u64;
            // SConv states are tiny (~2–8 MiB/slot) compared to SWA tails; add conservative 4 MiB.
            let sconv_est = 4 * MIB;
            let gpu_slot = swa_slot.saturating_add(sconv_est);
            let host_slot = if gpu_slot > 0 {
                gpu_slot.saturating_add(SWA_HOST_META_HEADER_BYTES)
            } else {
                0
            };
            (kind, gpu_slot, host_slot)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_l1_respects_prefix_ratio_and_never_violates_kv_floor() {
        // Large slots (32 MiB/slot) protect >= 75% KV on 4 GiB free VRAM (32 slots = 1 GiB)
        // even when `DEFAULT_PREFIX_STATE_VRAM_RATIO = 0.50`, while tiny slots (<= 4 MiB) honor
        // the full 50% ratio.
        let (slots, bytes) =
            compute_unified_prefix_state_slots(true, 32 * MIB, 4 * GIB, 32, 0, 0.50);
        assert_eq!(slots, 32);
        assert_eq!(bytes, GIB);

        // Tight 5% ratio strictly limits slots to 6 (192 MiB).
        let (slots_low, bytes_low) =
            compute_unified_prefix_state_slots(true, 32 * MIB, 4 * GIB, 32, 0, 0.05);
        assert_eq!(slots_low, 6);
        assert_eq!(bytes_low, 192 * MIB);

        // Hard KV floor always overrides prefix ratio.
        let (slots_floor, bytes_floor) = compute_unified_prefix_state_slots(
            true,
            32 * MIB,
            4 * GIB,
            32,
            4 * GIB - 64 * MIB,
            0.55,
        );
        assert_eq!(slots_floor, 2);
        assert_eq!(bytes_floor, 64 * MIB);
        assert_eq!(
            compute_unified_prefix_state_slots(true, 32 * MIB, 4 * GIB, 32, 4 * GIB, 0.50),
            (0, 0)
        );
    }

    #[test]
    fn muse_glimmer_and_dsv41_scale_beyond_hardcoded_16_slots() {
        // Muse-Glimmer TP4 (24 GiB free, ~44 MiB/slot, 6 GiB KV floor, C=16): ~139 slots!
        let (glimmer_tp4, _) =
            compute_unified_prefix_state_slots(true, 44 * MIB, 24 * GIB, 16, 6 * GIB, 0.50);
        assert!(
            glimmer_tp4 >= 96,
            "expected >= 96 slots on TP4, got {glimmer_tp4}"
        );

        // Muse-Glimmer TP2 (20 GiB free, ~88 MiB/slot, 6 GiB KV floor, C=16): >= 58 slots!
        let (glimmer_tp2, _) =
            compute_unified_prefix_state_slots(true, 88 * MIB, 20 * GIB, 16, 6 * GIB, 0.50);
        assert!(
            glimmer_tp2 >= 56,
            "expected >= 56 slots on TP2, got {glimmer_tp2}"
        );

        // DeepSeek-V4.1 PP4 (10 GiB free, 1.5 MiB/slot): hits full 2048-slot tier.
        let (dsv41, _) =
            compute_unified_prefix_state_slots(true, 1_536 * 1024, 10 * GIB, 64, 4 * GIB, 0.50);
        assert_eq!(dsv41, MAX_L1_SMALL_STATE_SLOTS);
    }

    #[test]
    fn parse_proc_limits_memlock_handles_numeric_and_unlimited() {
        let unlimited = "Limit                     Soft Limit           Hard Limit           Units\n\
                         Max locked memory         unlimited            unlimited            bytes\n";
        assert_eq!(parse_memlock_limit_from_proc_limits(unlimited), None);

        let tight = "Limit                     Soft Limit           Hard Limit           Units\n\
                     Max locked memory         67108864             67108864             bytes\n";
        assert_eq!(
            parse_memlock_limit_from_proc_limits(tight),
            Some(67_108_864)
        );
    }

    #[test]
    fn auto_l2_state_pool_protects_ple_mmap_and_honors_explicit_disable() {
        // 62 GiB host with PLE (~24 GiB mmap) + 15.5 GiB OS reserve => ~22.5 GiB safe RAM.
        let safe_62g = compute_safe_host_ram_bytes(62 * GIB, 58 * GIB, 18 * GIB, true);
        assert!(
            (16 * GIB..=24 * GIB).contains(&safe_62g),
            "safe_62g={safe_62g}"
        );

        // Auto L2 on 4x V100 with 24 MiB/slot stays conservative (~38 slots/rank = ~3.6 GiB total)
        // and never touches PLE reserve.
        let (auto_slots, auto_bytes, is_auto) = resolve_l2_state_pool_budget(
            PrefixStateKind::Recurrent,
            true,
            true,
            true,
            24 * MIB,
            4,
            0,
            true,
            safe_62g,
        );
        assert!(is_auto);
        assert!(auto_slots >= 32);
        assert!(auto_bytes * 4 <= safe_62g / 6);

        // Explicit disable (`auto_l2_state_pool = false`, `--hicache-gb 0`) turns off L2 completely.
        assert_eq!(
            resolve_l2_state_pool_budget(
                PrefixStateKind::Recurrent,
                true,
                true,
                true,
                24 * MIB,
                4,
                0,
                false,
                safe_62g,
            ),
            (0, 0, false)
        );

        // Tight 32 GiB host with PLE leaves 0 safe RAM -> auto L2 gracefully backs off to 0.
        assert_eq!(
            compute_safe_host_ram_bytes(32 * GIB, 28 * GIB, 18 * GIB, true),
            0
        );
    }

    #[test]
    fn no_stateful_family_is_hardcoded_to_16_slots_and_ratios_protect_kv() {
        // Large/medium slots honor lower ratio overrides (0.10 < 0.25) while preserving >= 75% KV.
        let (slots_10, _) =
            compute_unified_prefix_state_slots(true, 44 * MIB, 16 * GIB, 32, 4 * GIB, 0.10);
        let (slots_25, b25) =
            compute_unified_prefix_state_slots(true, 44 * MIB, 16 * GIB, 32, 4 * GIB, 0.25);
        assert!(
            slots_25 > slots_10,
            "ratio 0.25 ({slots_25}) must exceed 0.10 ({slots_10})"
        );
        assert!(
            16 * GIB - b25 >= 12 * GIB,
            "large slots must retain >= 75% free VRAM for KV"
        );

        // Small slots (<= 4 MiB, DeepSeek-V4.1) honor up to 0.50 without free/4 clipping.
        let (small_25, _) =
            compute_unified_prefix_state_slots(true, 2 * MIB, 4 * GIB, 32, GIB, 0.25);
        let (small_50, _) =
            compute_unified_prefix_state_slots(true, 2 * MIB, 4 * GIB, 32, GIB, 0.50);
        assert!(
            small_50 > small_25,
            "small slots must scale from 0.25 ({small_25}) to 0.50 ({small_50})"
        );

        // Contract: every stateful family with L2 state offload scales strictly past 16 L1 slots
        // on 32GB-class free VRAM and resolves a positive auto L2 slab on 128 GiB host RAM.
        for (name, slot_mb) in [
            ("Qwen35Dense", 38u64),
            ("Qwen4Moe", 16u64),
            ("Mistral5", 28u64),
            ("Inkling2", 32u64),
            ("MuseGlimmer", 44u64),
            ("DeepseekV41", 2u64),
        ] {
            let slot_b = slot_mb * MIB;
            let (l1, _) =
                compute_unified_prefix_state_slots(true, slot_b, 16 * GIB, 16, 4 * GIB, 0.25);
            assert!(l1 > 16, "{name}: expected L1 slots > 16, got {l1}");
            let (l2, l2_b, is_auto) = resolve_l2_state_pool_budget(
                PrefixStateKind::Recurrent,
                true,
                name != "DeepseekV41",
                true,
                slot_b,
                4,
                0,
                true,
                80 * GIB,
            );
            assert!(
                is_auto && l2 >= 64 && l2_b == (l2 as u64) * slot_b,
                "{name}: l2={l2}"
            );
        }
    }
}
