// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_ops::DeviceInfo;

use crate::lane::{DEFAULT_CHUNK_RESTRICTED, PrefillLanePlan};
use crate::{
    EngineConfig, KvCodecKind, ModelConfig, ModelFamily, QuantScheme, SchedulerPolicyConfig,
    SpecAccelPolicy,
};

#[derive(Clone, Copy)]
pub(crate) struct LanePolicy {
    pub nvlink_full_mesh: bool,
    pub pcie_lane: bool,
    pub compact: bool,
    pub enabled: bool,
}

impl LanePolicy {
    pub(crate) fn for_plan(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        selected_hw: &[&DeviceInfo],
        nvlink_full_mesh: bool,
        dcp_size: usize,
        spec: SpecAccelPolicy,
        scheduler: &SchedulerPolicyConfig,
    ) -> Self {
        // Only budget the tested Flash-Next path. A missing NVLink mesh says
        // nothing about direct PCIe access; both local comms must verify it later.
        let pcie_lane = scheduler.pcie_prefill_lane
            && scheduler.prefill_lane
            && !nvlink_full_mesh
            && config.tp_size == 4
            && config.pp_size == 1
            && dcp_size == 2
            && config.kv_codec == KvCodecKind::Int8PerTokenHead
            && model_cfg.family == ModelFamily::Qwen4Moe
            && model_cfg.quant_scheme == QuantScheme::Nvfp4
            && model_cfg.hidden_size == 2560
            && model_cfg.num_experts == 512
            && !model_cfg.has_dflash2
            && spec == SpecAccelPolicy::MtpAutoregressive
            && selected_hw.iter().all(|gpu| {
                (gpu.sm_major, gpu.sm_minor, gpu.sm_count) == (7, 0, 80)
                    && gpu.total_vram_bytes >= 28 << 30
            });
        Self {
            nvlink_full_mesh,
            pcie_lane,
            enabled: scheduler.prefill_lane,
            compact: scheduler.compact_prefill_lane || pcie_lane,
        }
    }

    /// Resolve eligibility on the original budget first. A compact lane must not
    /// enable a previously disabled path or shrink the restricted tier.
    pub fn resolve(
        self,
        config: &EngineConfig,
        gpu: &DeviceInfo,
        model: &ModelConfig,
        main_chunk: usize,
        free_bytes: u64,
    ) -> PrefillLanePlan {
        let mut cfg = config.clone();
        cfg.prefill_chunk = main_chunk;
        let resolve = |cfg: &EngineConfig| {
            PrefillLanePlan::resolve_for_transport(
                cfg,
                gpu,
                model,
                self.nvlink_full_mesh,
                self.pcie_lane,
                free_bytes,
            )
        };
        let mut plan = resolve(&cfg);
        if !self.enabled {
            if config.pp_size <= 1 {
                plan.disable("--no-prefill-lane: every prompt is prefilled on the main stream");
            }
            return plan;
        }
        let cap = DEFAULT_CHUNK_RESTRICTED.max(plan.chunk_restricted);
        if !self.compact || !plan.enabled || plan.chunk_full <= cap {
            return plan;
        }
        // Reuse the family-specific workspace estimates with only the private cap changed.
        cfg.prefill_chunk = cap;
        let mut compact = resolve(&cfg);
        compact.prefer_main_when_idle = true;
        compact
    }
}
