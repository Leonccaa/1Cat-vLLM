// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Multi-DP Partitioned Prefix Directory, TinyLFU Admission, Linear Turn Compaction
// & Cross-DP KV Migration Planner.
//
// Coordinates `dp_size` independent KV block pools under a single lockstep DPxEP engine:
//   - Tracks prefix-block residency across DP groups via a lightweight O(1) bitmask directory
//   - Filters one-shot short prompts via a 4-bit TinyLFU Count-Min sketch so probe bursts never
//     thrash long-context multi-turn agent sessions out of L1
//   - Compacts unbranched linear multi-turn chains in-place (50-turn agent -> 1 resident tip slot)
//   - Ranks eviction victims by `state_cost` (length * frequency / age) and plans idle L1->L2/L3
//     tier-down offloads without stalling active decode steps
//   - Plans intra-node cross-DP KV migrations (`CrossDpKvMigratePlan`) when a hot prefix
//     resides on a congested DP group while a peer DP group has spare capacity.

use std::collections::{HashMap, HashSet};

use crate::unified_radix::PrefixKey;

/// Compact 2-row 4-bit saturating Count-Min sketch (TinyLFU) filtering one-shot short prompts.
#[derive(Debug, Clone)]
struct TinyLfuSketch {
    row0: Vec<u8>,
    row1: Vec<u8>,
    mask: usize,
    observations: u64,
    halve_interval: u64,
}

impl TinyLfuSketch {
    const DEFAULT_WIDTH: usize = 2048;
    const DEFAULT_HALVE_INTERVAL: u64 = 8192;

    fn new() -> Self {
        let width = Self::DEFAULT_WIDTH;
        Self {
            row0: vec![0u8; width],
            row1: vec![0u8; width],
            mask: width - 1,
            observations: 0,
            halve_interval: Self::DEFAULT_HALVE_INTERVAL,
        }
    }

    #[inline]
    fn idx0(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    #[inline]
    fn idx1(&self, hash: u64) -> usize {
        (hash.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_right(19) as usize) & self.mask
    }

    /// Increments the 4-bit saturating sketch for `hash` and returns the new min estimate.
    fn record_and_estimate(&mut self, hash: u64) -> u8 {
        self.observations = self.observations.saturating_add(1);
        if self.observations.is_multiple_of(self.halve_interval) {
            for c in &mut self.row0 {
                *c >>= 1;
            }
            for c in &mut self.row1 {
                *c >>= 1;
            }
        }
        let i0 = self.idx0(hash);
        let i1 = self.idx1(hash);
        self.row0[i0] = self.row0[i0].saturating_add(1).min(15);
        self.row1[i1] = self.row1[i1].saturating_add(1).min(15);
        self.row0[i0].min(self.row1[i1])
    }

    #[inline]
    fn estimate(&self, hash: u64) -> u8 {
        self.row0[self.idx0(hash)].min(self.row1[self.idx1(hash)])
    }
}

/// Metadata tracked per `(dp_rank, tip_hash)` for linear turn compaction, `state_cost`
/// leaf-first eviction, and idle L1->L2/L3 tier-down offload planning.
#[derive(Debug, Clone)]
struct PrefixTipMeta {
    prefix_tokens: usize,
    parent_hash: Option<u64>,
    children: HashSet<u64>,
    pins: u32,
    hits: u32,
    last_tick: u64,
    l2_mirrored: bool,
}

/// Intra-node cross-DP KV migration recommendation emitted by [`DpPrefixDirectory::route`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossDpKvMigratePlan {
    pub src_dp: usize,
    pub dst_dp: usize,
    pub matched_blocks: usize,
    pub prefix_hashes: Vec<u64>,
}

/// DP placement decision for an incoming request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DpRoutingDecision {
    /// Admit directly onto `dp_rank` using its local prefix blocks (`matched_blocks`).
    DirectAdmit {
        dp_rank: usize,
        matched_blocks: usize,
    },
    /// Admit onto `plan.dst_dp` after migrating `plan.matched_blocks` hot KV pages from `plan.src_dp`.
    MigrateAndAdmit(CrossDpKvMigratePlan),
}

impl DpRoutingDecision {
    #[inline]
    pub fn target_dp(&self) -> usize {
        match self {
            Self::DirectAdmit { dp_rank, .. } => *dp_rank,
            Self::MigrateAndAdmit(p) => p.dst_dp,
        }
    }

    #[inline]
    pub fn matched_blocks(&self) -> usize {
        match self {
            Self::DirectAdmit { matched_blocks, .. } => *matched_blocks,
            Self::MigrateAndAdmit(p) => p.matched_blocks,
        }
    }
}

/// Configuration knobs for prefix-aware DP placement, TinyLFU short-prompt filtering,
/// and cross-DP migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DpRoutingPolicy {
    pub dp_size: usize,
    pub block_size: usize,
    pub migrate_enabled: bool,
    pub migrate_min_tokens: usize,
    /// Load skew threshold (`owner_load >= dst_load + skew`) before considering migration.
    pub migrate_load_skew: usize,
    /// Prompts strictly shorter than this threshold must clear TinyLFU before L1 admission.
    pub short_admit_threshold_tokens: usize,
    /// Minimum TinyLFU sightings required to admit a short prompt into L1 (`<= 1` disables filter).
    pub short_admit_min_hits: u8,
}

impl DpRoutingPolicy {
    pub fn new(dp_size: usize, block_size: usize) -> Self {
        Self {
            dp_size: dp_size.max(1),
            block_size: block_size.max(1),
            migrate_enabled: true,
            migrate_min_tokens: 4096,
            migrate_load_skew: 4,
            short_admit_threshold_tokens: block_size.max(1).saturating_mul(2).max(1024),
            short_admit_min_hits: 2,
        }
    }
}

/// Lightweight global directory mapping chained prefix block hashes -> bitmask of DP groups
/// currently holding that block in L1 KV cache (`bit d == 1` => resident on DP `d`), paired
/// with TinyLFU short-prompt filtering, linear turn-chain compaction, and `state_cost` ranking.
#[derive(Debug, Clone)]
pub struct DpPrefixDirectory {
    policy: DpRoutingPolicy,
    /// `block_hash -> dp_bitmask` (supports up to 32 lockstep DP groups).
    residency: HashMap<u64, u32>,
    /// Per-DP resident prefix block counts for telemetry.
    dp_cached_blocks: Vec<usize>,
    /// Per-DP committed prefix tip metadata for turn compaction & `state_cost` eviction.
    dp_tips: Vec<HashMap<u64, PrefixTipMeta>>,
    /// 4-bit TinyLFU admission sketch protecting long agents from 1-shot short probe bursts.
    short_lfu: TinyLfuSketch,
    /// Logical monotonic clock ticked on every route/commit/touch.
    tick: u64,
    /// Telemetry counters.
    total_routes: u64,
    total_migrations_planned: u64,
    tiny_lfu_rejects: u64,
    linear_compactions: u64,
}

impl DpPrefixDirectory {
    pub fn new(policy: DpRoutingPolicy) -> Self {
        let dp_size = policy.dp_size.clamp(1, 32);
        Self {
            policy: DpRoutingPolicy { dp_size, ..policy },
            residency: HashMap::new(),
            dp_cached_blocks: vec![0; dp_size],
            dp_tips: (0..dp_size).map(|_| HashMap::new()).collect(),
            short_lfu: TinyLfuSketch::new(),
            tick: 1,
            total_routes: 0,
            total_migrations_planned: 0,
            tiny_lfu_rejects: 0,
            linear_compactions: 0,
        }
    }

    #[inline]
    pub fn dp_size(&self) -> usize {
        self.policy.dp_size
    }

    #[inline]
    pub fn policy(&self) -> DpRoutingPolicy {
        self.policy
    }

    #[inline]
    pub fn total_routes(&self) -> u64 {
        self.total_routes
    }

    #[inline]
    pub fn total_migrations_planned(&self) -> u64 {
        self.total_migrations_planned
    }

    #[inline]
    pub fn tiny_lfu_rejects(&self) -> u64 {
        self.tiny_lfu_rejects
    }

    #[inline]
    pub fn linear_compactions(&self) -> u64 {
        self.linear_compactions
    }

    #[inline]
    pub fn dp_cached_blocks(&self, dp_rank: usize) -> usize {
        self.dp_cached_blocks.get(dp_rank).copied().unwrap_or(0)
    }

    #[inline]
    pub fn dp_tip_count(&self, dp_rank: usize) -> usize {
        self.dp_tips.get(dp_rank).map_or(0, HashMap::len)
    }

    /// TinyLFU admission filter for L1 prefix slots:
    ///   - Prefixes `>= short_admit_threshold_tokens` are admitted immediately.
    ///   - Shorter prompts must be observed `>= short_admit_min_hits` times before occupying L1,
    ///     stopping 1-shot short probe bursts from evicting active long-context agents.
    pub fn should_admit_l1(&mut self, prefix_hash: u64, prefix_tokens: usize) -> bool {
        if self.policy.short_admit_min_hits <= 1
            || prefix_tokens >= self.policy.short_admit_threshold_tokens
        {
            return true;
        }
        let seen = self.short_lfu.record_and_estimate(prefix_hash);
        if seen >= self.policy.short_admit_min_hits {
            true
        } else {
            self.tiny_lfu_rejects = self.tiny_lfu_rejects.saturating_add(1);
            false
        }
    }

    /// Records a committed prefix tip on `dp_rank` and compacts an unbranched, unpinned linear
    /// parent tip in-place (returning `Some(retired_parent_hash)` when compacted).
    pub fn record_turn_extension(
        &mut self,
        dp_rank: usize,
        parent_hash: Option<u64>,
        child_hash: u64,
        child_tokens: usize,
    ) -> Option<u64> {
        if dp_rank >= self.policy.dp_size {
            return None;
        }
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        let tips = &mut self.dp_tips[dp_rank];

        let valid_parent = parent_hash.filter(|&ph| ph != child_hash && tips.contains_key(&ph));
        if let Some(ph) = valid_parent
            && let Some(parent_meta) = tips.get_mut(&ph)
        {
            parent_meta.children.insert(child_hash);
        }

        let entry = tips.entry(child_hash).or_insert_with(|| PrefixTipMeta {
            prefix_tokens: child_tokens,
            parent_hash: valid_parent,
            children: HashSet::new(),
            pins: 0,
            hits: 0,
            last_tick: now,
            l2_mirrored: false,
        });
        entry.prefix_tokens = entry.prefix_tokens.max(child_tokens);
        entry.hits = entry.hits.saturating_add(1);
        entry.last_tick = now;

        // Compact linear parent iff unpinned and `child_hash` is its sole child (no sibling fork).
        let ph = valid_parent?;
        let can_compact = tips.get(&ph).is_some_and(|p| {
            p.pins == 0 && p.children.len() == 1 && p.children.contains(&child_hash)
        });
        if !can_compact {
            return None;
        }
        let grandparent = tips.remove(&ph).and_then(|p| p.parent_hash);
        if let Some(gp) = grandparent
            && let Some(gp_meta) = tips.get_mut(&gp)
        {
            gp_meta.children.remove(&ph);
            gp_meta.children.insert(child_hash);
        }
        if let Some(child_meta) = tips.get_mut(&child_hash) {
            child_meta.parent_hash = grandparent;
        }
        self.linear_compactions = self.linear_compactions.saturating_add(1);
        Some(ph)
    }

    /// Pins a prefix tip on `dp_rank` while an active sequence depends on it.
    pub fn pin_prefix(&mut self, dp_rank: usize, tip_hash: u64) {
        if let Some(meta) = self
            .dp_tips
            .get_mut(dp_rank)
            .and_then(|m| m.get_mut(&tip_hash))
        {
            meta.pins = meta.pins.saturating_add(1);
            self.tick = self.tick.saturating_add(1);
            meta.last_tick = self.tick;
        }
    }

    /// Releases an active pin on `tip_hash`.
    pub fn unpin_prefix(&mut self, dp_rank: usize, tip_hash: u64) {
        if let Some(meta) = self
            .dp_tips
            .get_mut(dp_rank)
            .and_then(|m| m.get_mut(&tip_hash))
        {
            meta.pins = meta.pins.saturating_sub(1);
        }
    }

    /// Selects the lowest `state_cost` unpinned leaf tip on `dp_rank` for eviction:
    /// `score = prefix_tokens * (1 + hits + lfu_est) / (1 + age_ticks)`.
    /// Long, frequently reused agent prefixes naturally outlive short or stale prefixes.
    pub fn select_state_cost_victim(&self, dp_rank: usize) -> Option<u64> {
        let tips = self.dp_tips.get(dp_rank)?;
        let now = self.tick;
        tips.iter()
            .filter(|(_, m)| m.pins == 0 && m.children.is_empty())
            .min_by(|(h_a, a), (h_b, b)| {
                let h_a = **h_a;
                let h_b = **h_b;
                let score = |h: u64, m: &PrefixTipMeta| -> f64 {
                    let freq = 1.0 + (m.hits as f64) + (self.short_lfu.estimate(h) as f64);
                    let age = 1.0 + (now.saturating_sub(m.last_tick) as f64);
                    (m.prefix_tokens as f64) * freq / age
                };
                score(h_a, a)
                    .total_cmp(&score(h_b, b))
                    .then_with(|| a.last_tick.cmp(&b.last_tick))
                    .then_with(|| h_a.cmp(&h_b))
            })
            .map(|(&h, _)| h)
    }

    /// Plans up to `max_items` highest-value L1 prefix tips on `dp_rank` to asynchronously mirror
    /// down to L2/L3 during idle windows (never blocking active decode).
    pub fn plan_idle_demotes(&self, dp_rank: usize, max_items: usize) -> Vec<u64> {
        if max_items == 0 {
            return Vec::new();
        }
        let Some(tips) = self.dp_tips.get(dp_rank) else {
            return Vec::new();
        };
        let mut cands: Vec<(usize, u64, u64)> = tips
            .iter()
            .filter(|(_, m)| !m.l2_mirrored && m.prefix_tokens >= self.policy.block_size)
            .map(|(&h, m)| (m.prefix_tokens, m.last_tick, h))
            .collect();
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        cands
            .into_iter()
            .take(max_items)
            .map(|(_, _, h)| h)
            .collect()
    }

    /// Marks `tip_hash` on `dp_rank` as mirrored to L2/L3 so idle offloads do not repeat it.
    pub fn mark_l2_mirrored(&mut self, dp_rank: usize, tip_hash: u64) {
        if let Some(meta) = self
            .dp_tips
            .get_mut(dp_rank)
            .and_then(|m| m.get_mut(&tip_hash))
        {
            meta.l2_mirrored = true;
        }
    }

    /// Marks `block_hashes` as resident on `dp_rank`.
    pub fn record_resident(&mut self, dp_rank: usize, block_hashes: &[u64]) {
        if dp_rank >= self.policy.dp_size {
            return;
        }
        let bit = 1u32 << dp_rank;
        for &h in block_hashes {
            let entry = self.residency.entry(h).or_insert(0);
            if (*entry & bit) == 0 {
                *entry |= bit;
                self.dp_cached_blocks[dp_rank] = self.dp_cached_blocks[dp_rank].saturating_add(1);
            }
        }
    }

    /// Removes `block_hashes` from `dp_rank` upon L1 eviction.
    pub fn record_evicted(&mut self, dp_rank: usize, block_hashes: &[u64]) {
        if dp_rank >= self.policy.dp_size {
            return;
        }
        let bit = 1u32 << dp_rank;
        for &h in block_hashes {
            if let Some(mask) = self.residency.get_mut(&h)
                && (*mask & bit) != 0
            {
                *mask &= !bit;
                self.dp_cached_blocks[dp_rank] = self.dp_cached_blocks[dp_rank].saturating_sub(1);
                if *mask == 0 {
                    self.residency.remove(&h);
                }
            }
            if let Some(removed) = self.dp_tips[dp_rank].remove(&h)
                && let Some(ph) = removed.parent_hash
                && let Some(parent) = self.dp_tips[dp_rank].get_mut(&ph)
            {
                parent.children.remove(&h);
            }
        }
    }

    /// Computes contiguous matched prefix block counts for each DP group in O(prefix_blocks).
    pub fn match_blocks_per_dp(&self, key: &PrefixKey) -> Vec<usize> {
        let mut counts = vec![0usize; self.policy.dp_size];
        let mut alive_mask: u32 = if self.policy.dp_size == 32 {
            u32::MAX
        } else {
            (1u32 << self.policy.dp_size) - 1
        };
        for &h in &key.block_hashes {
            let Some(&res_mask) = self.residency.get(&h) else {
                break;
            };
            alive_mask &= res_mask;
            if alive_mask == 0 {
                break;
            }
            let mut m = alive_mask;
            while m != 0 {
                let d = m.trailing_zeros() as usize;
                counts[d] += 1;
                m &= m - 1;
            }
        }
        counts
    }

    /// Estimates best contiguous matched prefix tokens across all DP groups without mutating
    /// telemetry counters (used by LPM + 3-lane HoL waiting-queue classification).
    pub fn estimate_best_match(&self, tokens: &[i32], lora_adapter_hash: u64) -> (usize, u64) {
        let key =
            PrefixKey::from_tokens_for_lora(tokens, self.policy.block_size, lora_adapter_hash);
        if key.block_hashes.is_empty() {
            return (0, 0);
        }
        let hits = self.match_blocks_per_dp(&key);
        let best_blocks = hits.into_iter().max().unwrap_or(0);
        let group_hash = if best_blocks > 0 {
            key.block_hashes[best_blocks - 1]
        } else {
            key.block_hashes[0]
        };
        (
            best_blocks.saturating_mul(self.policy.block_size),
            group_hash,
        )
    }

    /// Selects the optimal DP group for `tokens`, honoring per-DP capacity limits (`dp_loads[d] < dp_cap`)
    /// and emitting a [`CrossDpKvMigratePlan`] when a hot prefix lives on a congested DP group.
    pub fn route(
        &mut self,
        tokens: &[i32],
        lora_adapter_hash: u64,
        dp_loads: &[usize],
        dp_capacity: usize,
    ) -> Option<DpRoutingDecision> {
        let dp_size = self.policy.dp_size;
        if dp_loads.len() < dp_size || dp_capacity == 0 {
            return None;
        }
        self.total_routes = self.total_routes.saturating_add(1);
        self.tick = self.tick.saturating_add(1);

        if dp_size == 1 {
            if dp_loads[0] >= dp_capacity {
                return None;
            }
            let key =
                PrefixKey::from_tokens_for_lora(tokens, self.policy.block_size, lora_adapter_hash);
            let hits = self.match_blocks_per_dp(&key);
            return Some(DpRoutingDecision::DirectAdmit {
                dp_rank: 0,
                matched_blocks: hits[0],
            });
        }

        // Find the least-loaded DP group that still has capacity.
        let least_loaded_dp = (0..dp_size)
            .filter(|&d| dp_loads[d] < dp_capacity)
            .min_by_key(|&d| (dp_loads[d], d))?;

        let key =
            PrefixKey::from_tokens_for_lora(tokens, self.policy.block_size, lora_adapter_hash);
        if key.block_hashes.is_empty() {
            return Some(DpRoutingDecision::DirectAdmit {
                dp_rank: least_loaded_dp,
                matched_blocks: 0,
            });
        }

        let hits = self.match_blocks_per_dp(&key);
        let best_hit_dp = (0..dp_size)
            .max_by(|&a, &b| {
                hits[a]
                    .cmp(&hits[b])
                    .then_with(|| dp_loads[b].cmp(&dp_loads[a]))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(least_loaded_dp);
        let best_hits = hits[best_hit_dp];

        if best_hits == 0 {
            return Some(DpRoutingDecision::DirectAdmit {
                dp_rank: least_loaded_dp,
                matched_blocks: 0,
            });
        }

        let owner_full = dp_loads[best_hit_dp] >= dp_capacity;
        let owner_skewed = dp_loads[best_hit_dp]
            >= dp_loads[least_loaded_dp].saturating_add(self.policy.migrate_load_skew);
        let matched_tokens = best_hits.saturating_mul(self.policy.block_size);

        if (owner_full || owner_skewed)
            && best_hit_dp != least_loaded_dp
            && self.policy.migrate_enabled
            && matched_tokens >= self.policy.migrate_min_tokens
            && hits[least_loaded_dp] < best_hits
        {
            self.total_migrations_planned = self.total_migrations_planned.saturating_add(1);
            return Some(DpRoutingDecision::MigrateAndAdmit(CrossDpKvMigratePlan {
                src_dp: best_hit_dp,
                dst_dp: least_loaded_dp,
                matched_blocks: best_hits,
                prefix_hashes: key.block_hashes[..best_hits].to_vec(),
            }));
        }

        if !owner_full {
            return Some(DpRoutingDecision::DirectAdmit {
                dp_rank: best_hit_dp,
                matched_blocks: best_hits,
            });
        }

        // Fallback when best-hit DP is full and migration is ineligible: pick best available DP.
        let fallback_dp = (0..dp_size)
            .filter(|&d| dp_loads[d] < dp_capacity)
            .max_by(|&a, &b| {
                hits[a]
                    .cmp(&hits[b])
                    .then_with(|| dp_loads[b].cmp(&dp_loads[a]))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(least_loaded_dp);
        Some(DpRoutingDecision::DirectAdmit {
            dp_rank: fallback_dp,
            matched_blocks: hits[fallback_dp],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_to_prefix_owner_and_migrates_when_congested() {
        let mut policy = DpRoutingPolicy::new(2, 512);
        policy.migrate_min_tokens = 1024;
        policy.migrate_load_skew = 4;
        let mut dir = DpPrefixDirectory::new(policy);

        let prompt: Vec<i32> = (0..2048).collect();
        let key = PrefixKey::from_tokens(&prompt, 512);
        assert_eq!(key.block_hashes.len(), 4);
        dir.record_resident(0, &key.block_hashes);
        assert_eq!(dir.dp_cached_blocks(0), 4);
        assert_eq!(dir.dp_cached_blocks(1), 0);

        let d1 = dir.route(&prompt, 0, &[2, 1], 128).unwrap();
        assert_eq!(
            d1,
            DpRoutingDecision::DirectAdmit {
                dp_rank: 0,
                matched_blocks: 4,
            }
        );

        let d2 = dir.route(&prompt, 0, &[10, 1], 128).unwrap();
        match d2 {
            DpRoutingDecision::MigrateAndAdmit(plan) => {
                assert_eq!(plan.src_dp, 0);
                assert_eq!(plan.dst_dp, 1);
                assert_eq!(plan.matched_blocks, 4);
                assert_eq!(plan.prefix_hashes.len(), 4);
            }
            other => panic!("expected MigrateAndAdmit, got {other:?}"),
        }
        assert_eq!(dir.total_migrations_planned(), 1);

        dir.record_evicted(0, &key.block_hashes);
        assert_eq!(dir.dp_cached_blocks(0), 0);
        let d3 = dir.route(&prompt, 0, &[10, 1], 128).unwrap();
        assert_eq!(
            d3,
            DpRoutingDecision::DirectAdmit {
                dp_rank: 1,
                matched_blocks: 0,
            }
        );
    }

    #[test]
    fn tiny_lfu_rejects_one_shot_short_probes_but_admits_long_agents_and_repeats() {
        let policy = DpRoutingPolicy::new(2, 512);
        let mut dir = DpPrefixDirectory::new(policy);

        // 1-shot short probe (< 2048 tokens) must be rejected on first sighting.
        assert!(!dir.should_admit_l1(0xAAAA_0001, 512));
        assert_eq!(dir.tiny_lfu_rejects(), 1);
        // Repeating the same short prompt clears TinyLFU on 2nd sighting.
        assert!(dir.should_admit_l1(0xAAAA_0001, 512));
        // Long agent prompt (>= 2048 tokens) admits immediately on 1st sighting.
        assert!(dir.should_admit_l1(0xBBBB_0001, 90_000));
    }

    #[test]
    fn linear_turn_chain_compacts_50_turns_into_single_tip_and_preserves_forks() {
        let mut dir = DpPrefixDirectory::new(DpRoutingPolicy::new(2, 512));
        let mut parent = None;
        for turn in 1u64..=50 {
            let h = 0x1000 + turn;
            let compacted = dir.record_turn_extension(0, parent, h, (turn as usize) * 512);
            if turn > 1 {
                assert_eq!(compacted, parent);
            }
            parent = Some(h);
        }
        assert_eq!(dir.dp_tip_count(0), 1);
        assert_eq!(dir.linear_compactions(), 49);

        // Pinning or forking prevents compaction of the shared branch point.
        let branch = parent.unwrap();
        dir.pin_prefix(0, branch);
        assert_eq!(
            dir.record_turn_extension(0, Some(branch), 0x2001, 30_000),
            None
        );
        dir.unpin_prefix(0, branch);
        assert_eq!(
            dir.record_turn_extension(0, Some(branch), 0x2002, 30_512),
            None
        );
        assert_eq!(dir.dp_tip_count(0), 3);
    }

    #[test]
    fn state_cost_evicts_cheap_short_leaf_before_hot_90k_agent_and_plans_idle_demotes() {
        let mut dir = DpPrefixDirectory::new(DpRoutingPolicy::new(2, 512));
        dir.record_turn_extension(0, None, 0x9000, 90_000);
        dir.record_turn_extension(0, None, 0x0500, 1_024);
        assert_eq!(dir.select_state_cost_victim(0), Some(0x0500));

        // Idle offload planner prioritizes largest unmirrored tips first.
        let demotes = dir.plan_idle_demotes(0, 1);
        assert_eq!(demotes, vec![0x9000]);
        dir.mark_l2_mirrored(0, 0x9000);
        assert_eq!(dir.plan_idle_demotes(0, 4), vec![0x0500]);
    }

    #[test]
    fn route_tie_breaks_equal_hits_and_loads_to_dp0() {
        let mut dir = DpPrefixDirectory::new(DpRoutingPolicy::new(2, 512));
        let prompt: Vec<i32> = (1..=1024).collect();
        let key = PrefixKey::from_tokens(&prompt, 512);
        dir.record_resident(0, &key.block_hashes);
        dir.record_resident(1, &key.block_hashes);

        let dec = dir.route(&prompt, 0, &[0, 0], 128).expect("route decision");
        assert_eq!(
            dec,
            DpRoutingDecision::DirectAdmit {
                dp_rank: 0,
                matched_blocks: 2,
            }
        );
    }
}
