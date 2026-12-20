// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0

use onecat_ops::DeviceInfo;

use crate::lane::{DEFAULT_CHUNK_RESTRICTED, PrefillLanePlan};
use crate::{EngineConfig, ModelConfig};

#[derive(Clone, Copy)]
pub(crate) struct LanePolicy {
    pub nvlink_full_mesh: bool,
    pub compact: bool,
}

impl LanePolicy {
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
            PrefillLanePlan::resolve_for_plan(cfg, gpu, model, self.nvlink_full_mesh, free_bytes)
        };
        let plan = resolve(&cfg);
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
