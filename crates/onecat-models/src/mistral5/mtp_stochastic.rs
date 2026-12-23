// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Lossless Leviathan Stochastic Draft Sampling (INT8-QPN8 Top-32)
// for Mistral 5 (NemoChonk) Built-in MTP3, delegating to shared `blocks/spec_stochastic`.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatMtpAdvanceDesc, OnecatStream, Session};

use crate::blocks::{
    STOCHASTIC_DRAFT_MAX_ROWS, STOCHASTIC_DRAFT_TOPK, can_run_stochastic_qpn8,
    sample_qpn8_draft_step,
};
use crate::{DraftSamplingSpec, DraftTopKDist};

use super::mtp::MtpStepArgs;
use super::types::Mistral5Rank;

impl Mistral5Rank {
    /// Checks whether INT8-QPN8 Top-32 stochastic drafting can run on this rank.
    #[inline]
    pub(super) fn can_run_stochastic_qpn8_draft(&self, actual_b: usize) -> bool {
        actual_b > 0
            && actual_b <= STOCHASTIC_DRAFT_MAX_ROWS
            && can_run_stochastic_qpn8(&self.lm_head)
    }

    /// Executes stochastic MTP drafting (`step 0..k`) using exact Top-32 QPN8 distributions `q_s`,
    /// populating `step_io.d_token_ids` for the subsequent CUDA-graphed Target Verify Backbone
    /// and storing `DraftTopKDist` on `self.mtp` for exact Leviathan rejection in `onecat-engine`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_draft_steps_stochastic(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        actual_b: usize,
        eff_b: usize,
        k: usize,
        base_max_kv_len: i32,
        max_blocks_per_seq: i32,
        specs: &[DraftSamplingSpec],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        ensure!(
            specs.len() >= actual_b,
            "draft_sampling len {} < actual_b {actual_b}",
            specs.len()
        );
        let row_b = (self.shared.ctx.hidden_size as usize) * 2;
        let ctrl = self.mtp_ctrl_ptrs(eff_b)?;
        {
            let mtp = self.mtp_ref()?;
            ops_spec::mtp_prep_round(&self.prep_round_desc(mtp, &ctrl, eff_b, k), stream)?;
        }

        let total_drafts = actual_b * k;
        let mut dist = DraftTopKDist {
            draft_tokens: vec![0i32; total_drafts],
            ids: vec![-1i32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            probs: vec![0.0f32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            top_k: STOCHASTIC_DRAFT_TOPK,
        };

        // Step 0: sample draft0 ~ q_0 directly from `d_draft_h_in` (seeded from `d_hidden_slots`).
        {
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Mistral5 MTP state not initialized"))?;
            let h_in_ptr = DevicePtr::from_buf(&mtp.d_draft_h_in);
            sample_qpn8_draft_step(
                &mut mtp.stochastic,
                sess,
                comm,
                &self.lm_head,
                h_in_ptr,
                specs,
                actual_b,
                k,
                0,
                None,
                ctrl.d_next_tok,
                &mut dist,
                stream,
            )?;
        }
        {
            let mtp = self.mtp_ref()?;
            let adv0 = OnecatMtpAdvanceDesc {
                meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                mtp_d_draft_next_tok: ctrl.d_next_tok.as_const().as_typed_ptr::<i32>(),
                mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_draft_tokens_in)
                    .as_typed_mut_ptr::<i32>(),
                d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                    .as_typed_mut_ptr::<i32>(),
                mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out).as_typed_mut_ptr::<i32>(),
                mtp_d_positions: ctrl.d_pos.as_typed_mut_ptr::<i32>(),
                mtp_d_slot_mapping: ctrl.d_slot.as_typed_mut_ptr::<i32>(),
                mtp_d_seq_lens: ctrl.d_seq_lens.as_typed_mut_ptr::<i32>(),
                actual_b: actual_b as i32,
                eff_b: eff_b as i32,
                k: k as i32,
                step_s: 0,
            };
            ops_spec::mtp_advance_draft(&adv0, stream)?;
        }

        // Steps 1..k: run 1-layer MTP step -> QPN8 Top-32 sample -> advance draft metadata.
        for step in 1..k {
            let max_kv = base_max_kv_len + (step as i32);
            {
                let mtp = self.mtp_ref()?;
                let step_args = MtpStepArgs {
                    tok: DevicePtr::from_buf(&mtp.d_draft_tokens_in),
                    hid: DevicePtr::from_buf(&mtp.d_draft_h_in),
                    bt: DevicePtr::from_buf(&self.step_io.d_block_table),
                    t2s: ctrl.d_q_start.as_const(),
                    pos: ctrl.d_pos.as_const(),
                    sl: ctrl.d_seq_lens.as_const(),
                    out: DeviceMutPtr::from_buf(&mtp.d_draft_h_out),
                    dims: (eff_b as i32, eff_b as i32, 1, max_kv, max_blocks_per_seq),
                };
                self.forward_mtp_step(sess, comm, &step_args, stream)?;
            }
            {
                let mtp = self
                    .mtp
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("Mistral5 MTP state not initialized"))?;
                let h_out_ptr = DevicePtr::from_buf(&mtp.d_draft_h_out);
                sample_qpn8_draft_step(
                    &mut mtp.stochastic,
                    sess,
                    comm,
                    &self.lm_head,
                    h_out_ptr,
                    specs,
                    actual_b,
                    k,
                    step,
                    None,
                    ctrl.d_next_tok,
                    &mut dist,
                    stream,
                )?;
            }
            let mtp = self.mtp_ref()?;
            let adv = OnecatMtpAdvanceDesc {
                meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                mtp_d_draft_next_tok: ctrl.d_next_tok.as_const().as_typed_ptr::<i32>(),
                mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_draft_tokens_in)
                    .as_typed_mut_ptr::<i32>(),
                d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                    .as_typed_mut_ptr::<i32>(),
                mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out).as_typed_mut_ptr::<i32>(),
                mtp_d_positions: ctrl.d_pos.as_typed_mut_ptr::<i32>(),
                mtp_d_slot_mapping: ctrl.d_slot.as_typed_mut_ptr::<i32>(),
                mtp_d_seq_lens: ctrl.d_seq_lens.as_typed_mut_ptr::<i32>(),
                actual_b: actual_b as i32,
                eff_b: eff_b as i32,
                k: k as i32,
                step_s: step as i32,
            };
            ops_spec::mtp_advance_draft(&adv, stream)?;
            if step + 1 < k {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&mtp.d_draft_h_in),
                    DevicePtr::from_buf(&mtp.d_draft_h_out),
                    eff_b * row_b,
                    stream,
                )?;
            }
        }

        let drafts = dist.draft_tokens.clone();
        self.mtp_mut()?.last_draft_dist = Some(dist);
        Ok(drafts)
    }
}
