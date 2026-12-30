// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) built-in MTP3: drafts of a sampled request, drawn on the
// GPU by the shared `blocks::SampledDraft` (pure safe Rust).

use anyhow::Result;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream};

use super::types::Mistral5Rank;

impl Mistral5Rank {
    /// Whether a draft of `eff_b` rows can be drawn on this rank's GPU.
    pub(super) fn can_sample_draft(&self, eff_b: usize) -> bool {
        self.mtp
            .as_ref()
            .is_some_and(|m| m.sampled.fits(&self.lm_head, eff_b))
    }

    /// Draws draft `step` of `eff_b` rows from the head's scores for `lm_input`.
    pub(super) fn run_mtp_lm_head_sample(
        &self,
        comm: Option<&Comm>,
        lm_input: DevicePtr,
        eff_b: usize,
        step: usize,
        out_tok: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        self.mtp_ref()?
            .sampled
            .draw(comm, &self.lm_head, lm_input, eff_b, step, out_tok, stream)
    }
}
