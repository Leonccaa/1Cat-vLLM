// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP stage helpers for reaching a stage's optional speculator.

use anyhow::{Result, anyhow};
use onecat_models::{PipelineStage, StageSpeculator};
use onecat_ops::DeviceBuffer;

/// Whether the stage has a loaded draft model.
pub(super) fn has_draft<R: PipelineStage>(runner: &R) -> bool {
    runner.speculator_ref().is_some_and(|s| s.has_draft())
}

/// Whether the stage keeps verify rollback state that must be snapshotted.
pub(super) fn has_verify_rollback_state<R: PipelineStage>(runner: &R) -> bool {
    runner
        .speculator_ref()
        .is_some_and(|s| s.has_verify_rollback_state())
}

/// Largest verify query length per sequence; a stage without speculator verifies one token.
pub(super) fn max_verify_k<R: PipelineStage>(runner: &R) -> usize {
    runner.speculator_ref().map_or(1, |s| s.verify_k())
}

/// In-graph verify token buffer, when the stage has a speculator whose verify graph fuses the argmax.
pub(super) fn verify_tokens_buf<R: PipelineStage>(runner: &R) -> Option<&DeviceBuffer> {
    runner.speculator_ref().and_then(|s| s.verify_tokens_buf())
}

/// Speculator of a step that only exists with speculation (verify, draft); a missing one is a wiring error.
pub(super) fn require_speculator<R: PipelineStage>(
    runner: &mut R,
) -> Result<&mut dyn StageSpeculator> {
    runner
        .speculator()
        .ok_or_else(|| anyhow!("speculative step scheduled on a PP stage without speculator"))
}

/// Disables target feature capture on stages that have a speculator (no-op otherwise).
pub(super) fn clear_draft_aux_capture<R: PipelineStage>(runner: &mut R) {
    if let Some(spec) = runner.speculator() {
        spec.draft_clear_aux_capture();
    }
}
