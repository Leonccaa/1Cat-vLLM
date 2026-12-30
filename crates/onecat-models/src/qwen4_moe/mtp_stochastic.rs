// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Standalone Qwen4 / Flash-Next MTP: drafts of a sampled request, drawn on the GPU
// by the shared `blocks::SampledDraft` (zero unsafe).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::super::Qwen4MoeRank;

impl Qwen4MoeRank {
    /// Whether the standalone MTP drafter can draw a draft of `eff_b` rows on this rank's GPU.
    pub(in crate::qwen4_moe) fn can_sample_draft_dmtp(&self, eff_b: usize) -> bool {
        self.dflash2.is_none()
            && self.mtp.as_ref().is_some_and(|m| {
                let head = m.own_lm_head.as_ref().unwrap_or(&self.lm_head);
                m.sampled.fits(head, eff_b)
            })
    }

    /// Draws draft `step` of `eff_b` rows from the draft head's scores for `hidden`.
    pub(super) fn sample_draft_token_dmtp(
        &self,
        comm: Option<&Comm>,
        hidden: DevicePtr,
        eff_b: usize,
        step: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let head = mtp.own_lm_head.as_ref().unwrap_or(&self.lm_head);
        let out = DeviceMutPtr::from_buf(&mtp.d_draft_next_tok);
        mtp.sampled
            .draw(comm, head, hidden, eff_b, step, out, stream)
    }

    /// The head's input for the first draft of a round. The sync before the round left its hidden
    /// state in `d_in_hidden`: one stream, or the hyper-connection streams still to be mixed.
    pub(super) fn first_draft_hidden_dmtp(
        &self,
        sess: &Session,
        eff_b: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let mtp = &self.mtp_ref()?;
        let in_hidden = DevicePtr::from_buf(&mtp.d_in_hidden);
        if !mtp.shared.use_hc {
            return Ok(in_hidden);
        }
        let d_hyper = &self.scratch.d_hyper;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(d_hyper),
            in_hidden,
            eff_b * (mtp.shared.seq_hidden_dim as usize) * 2,
            stream,
        )?;
        let own_mixer = mtp.shared.final_hc.as_ref();
        let Some(mixer) = own_mixer.or(self.shared.final_hc.as_ref()) else {
            return Ok(DevicePtr::from_buf(d_hyper));
        };
        let ws = &self.scratch.d_workspace;
        self.exec_view(false).hc_mix_fast(
            sess,
            mixer,
            eff_b as i32,
            false,
            false,
            false,
            DeviceMutPtr::from_buf(ws),
            ws.len(),
            stream,
        )?;
        Ok(DevicePtr::from_buf(&self.scratch.d_hidden))
    }
}
