// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_ops::DeviceInfo;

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
