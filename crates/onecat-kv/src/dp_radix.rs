// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Multi-DP Partitioned Prefix Directory & Cross-DP KV Migration Planner.
//
// Coordinates `dp_size` independent KV block pools under a single lockstep DPxEP engine:
//   - Tracks prefix-block residency across DP groups via a lightweight O(1) bitmask directory
//   - Selects the optimal DP group balancing longest-prefix cache hit against active slot load
//   - Plans intra-node cross-DP KV migrations (`CrossDpKvMigratePlan`) when a hot prefix
//     resides on a congested DP group while a peer DP group has spare capacity.

use std::collections::HashMap;

use crate::unified_radix::PrefixKey;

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

/// Configuration knobs for prefix-aware DP placement and cross-DP migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DpRoutingPolicy {
    pub dp_size: usize,
    pub block_size: usize,
    pub migrate_enabled: bool,
    pub migrate_min_tokens: usize,
    /// Load skew threshold (`owner_load >= dst_load + skew`) before considering migration.
    pub migrate_load_skew: usize,
}

impl DpRoutingPolicy {
    pub fn new(dp_size: usize, block_size: usize) -> Self {
        Self {
            dp_size: dp_size.max(1),
            block_size: block_size.max(1),
            migrate_enabled: true,
            migrate_min_tokens: 4096,
            migrate_load_skew: 4,
        }
    }
}

/// Lightweight global directory mapping chained prefix block hashes -> bitmask of DP groups
/// currently holding that block in L1 KV cache (`bit d == 1` => resident on DP `d`).
#[derive(Debug, Clone)]
pub struct DpPrefixDirectory {
    policy: DpRoutingPolicy,
    /// `block_hash -> dp_bitmask` (supports up to 32 lockstep DP groups).
    residency: HashMap<u64, u32>,
    /// Per-DP resident prefix block counts for telemetry.
    dp_cached_blocks: Vec<usize>,
    /// Telemetry counters.
    total_routes: u64,
    total_migrations_planned: u64,
}

impl DpPrefixDirectory {
    pub fn new(policy: DpRoutingPolicy) -> Self {
        let dp_size = policy.dp_size.clamp(1, 32);
        Self {
            policy: DpRoutingPolicy { dp_size, ..policy },
            residency: HashMap::new(),
            dp_cached_blocks: vec![0; dp_size],
            total_routes: 0,
            total_migrations_planned: 0,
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
    pub fn dp_cached_blocks(&self, dp_rank: usize) -> usize {
        self.dp_cached_blocks.get(dp_rank).copied().unwrap_or(0)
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

        // Balanced load -> direct hit on DP 0.
        let d1 = dir.route(&prompt, 0, &[2, 1], 128).unwrap();
        assert_eq!(
            d1,
            DpRoutingDecision::DirectAdmit {
                dp_rank: 0,
                matched_blocks: 4,
            }
        );

        // Congested DP 0 (load 10 vs 1) -> migrate 4 hot blocks (2048 tokens) to DP 1.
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

        // Evicting DP 0 clears directory entries cleanly.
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
}
