// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Flags that describe the shape of the run (pipeline stages and their widths).

use clap::Args;
use onecat_plan::StageLayout;

/// The shape of the run: `--tp N --pp M` for M equal stages of N cards, or `--stage-tp 1,2,2` for
/// stages of different widths. Both end in one `StageLayout`, see `StageArgs::layout_with_tp`.
#[derive(Args, Debug, Clone)]
pub(crate) struct StageArgs {
    /// Tensor parallel size of every stage (default: 4 for `pack`, otherwise auto-detected from
    /// .1cw pack, --devices, or the visible GPUs).
    #[arg(long, conflicts_with = "stage_tp")]
    pub(crate) tp: Option<usize>,
    /// Number of pipeline stages.
    #[arg(long, default_value_t = 1, conflicts_with = "stage_tp")]
    pub(crate) pp: usize,
    /// Tensor parallel width of every pipeline stage as a comma list, e.g. `1,2,2`: stage 0 on one
    /// card, stages 1 and 2 on two cards each, taken from --devices in stage order.
    #[arg(long, value_name = "WIDTHS", value_parser = StageLayout::parse)]
    pub(crate) stage_tp: Option<StageLayout>,
}

impl StageArgs {
    /// The layout these flags describe; `uniform_tp` supplies the width of `--tp N --pp M` and
    /// is not asked for when `--stage-tp` names the widths. The one place that turns the two
    /// flag spellings into a layout.
    pub(crate) fn layout_with_tp(
        &self,
        uniform_tp: impl FnOnce(Option<usize>) -> usize,
    ) -> anyhow::Result<StageLayout> {
        match &self.stage_tp {
            Some(layout) => Ok(layout.clone()),
            None => StageLayout::uniform(uniform_tp(self.tp), self.pp),
        }
    }

    /// Whether the run has a single pipeline stage, known from the flags alone.
    pub(crate) fn is_single_stage(&self) -> bool {
        self.stage_tp
            .as_ref()
            .map_or(self.pp == 1, |layout| layout.num_stages() == 1)
    }
}
