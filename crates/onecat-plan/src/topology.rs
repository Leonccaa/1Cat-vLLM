// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep Attention-DP x Global-EP & L3 NVMe Topology Configuration.

use anyhow::{Result, bail};
use onecat_ops::DeviceInfo;
use serde::{Deserialize, Serialize};

use crate::model_config::{ModelConfig, ModelFamily};
use crate::plan::SM70ExecutionPlan;

impl SM70ExecutionPlan {
    /// Resolves default Decode Context Parallelism (`dcp_size`) for MoE/MLA models whose
    /// `num_key_value_heads < tp_size` (e.g. Qwen4-35B with 2 KV heads on TP=4 -> `dcp_size = 2`;
    /// DeepSeek-V4.1 MLA on TP=4 -> `dcp_size = 4`, TP=8 dual-island -> intra-island `dcp_size = 4`;
    /// Mistral 5 MQA-1 on TP=4 -> `dcp_size = 4`).
    pub fn resolve_default_dcp_size(model_cfg: &ModelConfig, tp_size: usize) -> usize {
        if model_cfg.family == ModelFamily::DeepseekV41
            && tp_size > 1
            && tp_size.is_power_of_two()
            && tp_size <= 8
        {
            return tp_size.min(4);
        }
        if model_cfg.family == ModelFamily::Mistral5
            && model_cfg.num_key_value_heads == 1
            && tp_size > 1
            && tp_size.is_power_of_two()
            && tp_size <= 8
        {
            return tp_size;
        }
        if matches!(
            model_cfg.family,
            ModelFamily::Qwen4Moe | ModelFamily::Mistral5
        ) && model_cfg.num_experts > 0
            && model_cfg.num_key_value_heads > 0
            && model_cfg.num_key_value_heads < tp_size
            && tp_size.is_multiple_of(model_cfg.num_key_value_heads)
        {
            let ratio = tp_size / model_cfg.num_key_value_heads;
            if ratio.is_power_of_two() && ratio <= 8 {
                return ratio;
            }
        }
        1
    }

    /// Returns this rank's DCP shard index (`rank % dcp_size`, or `0` when DCP is disabled).
    #[inline]
    pub fn dcp_rank(&self, rank: usize) -> usize {
        if self.dcp_size > 1 {
            rank % self.dcp_size
        } else {
            0
        }
    }
}

/// Strongly-typed Copy-friendly topology & storage tier policy nested inside
/// [`crate::SchedulerPolicyConfig`] so [`crate::EngineConfig`] stays strictly within `<= 25` fields.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TopologyConfig {
    /// Number of Attention Data-Parallel replica groups coordinated in lockstep (`1` = standard TP).
    #[serde(default = "default_one")]
    pub dp_size: usize,
    /// Number of Expert-Parallel shards spanning all ranks in lockstep (`1` = no EP).
    #[serde(default = "default_one")]
    pub ep_size: usize,
    /// Allow fast intra-node cross-DP KV prefix migration (NVLink / RoCE) on load imbalance.
    #[serde(default = "default_true")]
    pub dp_kv_migrate: bool,
    /// Minimum matched prefix tokens required before migrating KV across DP groups.
    #[serde(default = "default_migrate_min_tokens")]
    pub dp_kv_migrate_min_tokens: usize,
    /// L3 NVMe KV cache capacity in GiB (`0.0` disables L3 tiering).
    #[serde(default)]
    pub l3_nvme_gb: f32,
    /// Enforce pure Prefill / Decode phase separation (disables mixed chunked-prefill steps).
    #[serde(default)]
    pub phase_separated_only: bool,
}

fn default_one() -> usize {
    1
}

fn default_true() -> bool {
    true
}

fn default_migrate_min_tokens() -> usize {
    4096
}

impl Default for TopologyConfig {
    fn default() -> Self {
        Self {
            dp_size: 1,
            ep_size: 1,
            dp_kv_migrate: true,
            dp_kv_migrate_min_tokens: default_migrate_min_tokens(),
            l3_nvme_gb: 0.0,
            phase_separated_only: false,
        }
    }
}

impl TopologyConfig {
    /// Returns `true` when multi-group lockstep DPxEP coordination is enabled (`dp_size > 1`).
    #[inline]
    pub const fn is_lockstep_dp(&self) -> bool {
        self.dp_size > 1
    }

    pub fn validate(&self, tp_size: usize) -> Result<()> {
        if self.dp_size == 0 || self.dp_size > 16 {
            bail!("dp_size must be in 1..=16 (got {})", self.dp_size);
        }
        if self.ep_size == 0 || self.ep_size > 64 {
            bail!("ep_size must be in 1..=64 (got {})", self.ep_size);
        }
        let world = self.dp_size.saturating_mul(tp_size.max(1));
        if self.ep_size > 1 && self.ep_size > world {
            bail!(
                "ep_size ({}) cannot exceed dp_size * tp_size ({} * {} = {})",
                self.ep_size,
                self.dp_size,
                tp_size,
                world
            );
        }
        if !self.l3_nvme_gb.is_finite() || self.l3_nvme_gb < 0.0 {
            bail!(
                "l3_nvme_gb must be finite and non-negative (got {})",
                self.l3_nvme_gb
            );
        }
        Ok(())
    }
}

/// Returns `true` when `selected_hw` forms either a full-mesh NVLink clique or an 8-GPU
/// 2x4 Dual-Island NVLink bridge (`0..4` and `4..8` full-mesh + direct `i <-> i ^ 4` bridges).
pub(crate) fn has_nvlink_p2p_topology(selected_hw: &[&DeviceInfo], selected_ids: &[i32]) -> bool {
    let has_link = |info: &DeviceInfo, peer_id: i32| -> bool {
        peer_id == info.device_id
            || (info.nvlink_peers_mask & 1u32.checked_shl(peer_id as u32).unwrap_or(0)) != 0
    };
    if selected_hw.len() < selected_ids.len() {
        return false;
    }
    if selected_hw
        .iter()
        .all(|info| selected_ids.iter().all(|&p| has_link(info, p)))
    {
        return true;
    }
    selected_ids.len() == 8
        && selected_hw.iter().enumerate().all(|(i, info)| {
            let island = i & !3;
            (0..4).all(|j| has_link(info, selected_ids[island + j]))
                && has_link(info, selected_ids[i ^ 4])
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_defaults_and_validation() {
        let def = TopologyConfig::default();
        assert!(!def.is_lockstep_dp());
        assert!(def.validate(4).is_ok());

        let dp2_ep8 = TopologyConfig {
            dp_size: 2,
            ep_size: 8,
            dp_kv_migrate: true,
            dp_kv_migrate_min_tokens: 4096,
            l3_nvme_gb: 256.0,
            phase_separated_only: true,
        };
        assert!(dp2_ep8.is_lockstep_dp());
        assert!(dp2_ep8.validate(4).is_ok());
        assert!(dp2_ep8.validate(2).is_err());

        let bad_nvme = TopologyConfig {
            l3_nvme_gb: -1.0,
            ..Default::default()
        };
        assert!(bad_nvme.validate(4).is_err());
    }
}
