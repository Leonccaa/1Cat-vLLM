// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which card of a command decides the backend library of the process.

use onecat_plan::EngineConfig;

use crate::cache_cmd::resolve_auto_tp;
use crate::cli_args::Commands;

impl Commands {
    /// The card whose architecture selects the backend library of this process: the first card
    /// of its own pipeline stage (`plan` without `--pp-stage` plans as stage 0). `None` without
    /// `--devices` and for the commands that take no card list; the loader then takes the first
    /// visible card.
    pub(crate) fn backend_card(&self) -> anyhow::Result<Option<i32>> {
        let (stage, pp_stage, devices, model, pack_dir) = match self {
            Self::Serve {
                stage,
                pp_stage,
                devices,
                model,
                pack_dir,
                ..
            }
            | Self::Bench {
                stage,
                pp_stage,
                devices,
                model,
                pack_dir,
                ..
            } => (stage, *pp_stage, devices, model, pack_dir),
            Self::Plan {
                stage,
                pp_stage,
                devices,
                model,
                pack_dir,
                ..
            } => (stage, pp_stage.unwrap_or(0), devices, model, pack_dir),
            _ => return Ok(None),
        };
        if devices.is_empty() {
            return Ok(None);
        }
        // With a card list the TP size never comes from the loaded library.
        let layout = stage
            .layout_with_tp(|tp| resolve_auto_tp(tp, devices, model, pack_dir.as_deref()))?
            .at_stage(pp_stage)?;
        let own_stage = EngineConfig {
            stage_layout: layout,
            devices: devices.clone(),
            ..EngineConfig::default()
        };
        Ok(own_stage.stage_devices().first().copied())
    }
}
