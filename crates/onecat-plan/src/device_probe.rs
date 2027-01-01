// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The cards a process probes before it plans, and the context each probe costs.

use anyhow::{Context, Result};
use onecat_ops::DeviceInfo;

use crate::config::EngineConfig;
use crate::plan::SM70ExecutionPlan;

impl SM70ExecutionPlan {
    /// Probes the cards for `resolve`. Static properties come from every card without a CUDA
    /// context; free VRAM is measured (which creates a context) only on the cards of this
    /// process's own pipeline stage, also when the list holds the cards of all stages.
    pub fn probe_devices(config: &EngineConfig) -> Result<Vec<DeviceInfo>> {
        let mut hw = onecat_ops::probe_all_devices()?;
        let own = config.stage_devices();
        for info in hw.iter_mut().filter(|i| own.contains(&i.device_id)) {
            info.measure_free()?;
        }
        Ok(hw)
    }
}

/// The free VRAM of a card, or an error if the probe did not measure it.
pub(crate) fn measured_free_vram(info: &DeviceInfo) -> Result<u64> {
    info.free_vram_bytes.with_context(|| {
        format!(
            "free VRAM of GPU {} was not measured (DeviceInfo::measure_free)",
            info.device_id
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs two visible GPUs"]
    fn only_the_cards_of_the_process_are_measured() -> Result<()> {
        let config = EngineConfig {
            devices: vec![1],
            ..EngineConfig::default()
        };
        let hw = SM70ExecutionPlan::probe_devices(&config)?;
        assert!(hw.len() >= 2, "needs two visible GPUs");
        for info in &hw {
            let measured = info.free_vram_bytes.is_some();
            assert_eq!(measured, info.device_id == 1, "GPU {}", info.device_id);
        }
        Ok(())
    }
}
