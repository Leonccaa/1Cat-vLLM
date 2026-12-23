// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Standalone Qwen4 / Flash-Next MTP Lossless Leviathan Stochastic Drafting.
// Delegates QPN8 Top-32 sampling to shared `blocks/spec_stochastic`. Zero unsafe.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatMtpAdvanceDesc, OnecatMtpPrepRoundDesc, OnecatStream,
    Session,
};

use crate::blocks::{STOCHASTIC_DRAFT_TOPK, sample_qpn8_draft_step};
use crate::{DraftSamplingSpec, DraftTopKDist};

use super::super::Qwen4MoeRank;

impl Qwen4MoeRank {
    /// Executes lossless Leviathan stochastic drafting (`step 0..k`) for standalone Qwen4 /
    /// Flash-Next MTP using shared QPN8 Top-32 sampling, populating `step_io.d_token_ids`,
    /// `mtp.h_round_out`, and `mtp.last_draft_dist`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4_moe) fn run_mtp_draft_steps_stochastic_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        actual_b: usize,
        eff_b: usize,
        k: usize,
        base_max_kv_len: i32,
        max_blocks_per_seq: i32,
        rope_pos_steps: Option<&[Vec<i32>]>,
        specs: &[DraftSamplingSpec],
        stream: OnecatStream,
    ) -> Result<()> {
        let (seq_h_bytes, use_hc) = {
            let mtp = self.mtp_ref()?;
            let dim = mtp.shared.seq_hidden_dim;
            ops_spec::mtp_prep_round(
                &OnecatMtpPrepRoundDesc {
                    meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                    d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                        .as_typed_mut_ptr::<i32>(),
                    d_positions: DeviceMutPtr::from_buf(&self.step_io.d_positions)
                        .as_typed_mut_ptr::<i32>(),
                    d_slot_mapping: DeviceMutPtr::from_buf(&self.step_io.d_slot_mapping)
                        .as_typed_mut_ptr::<i32>(),
                    d_seq_lens: DeviceMutPtr::from_buf(&self.step_io.d_seq_lens)
                        .as_typed_mut_ptr::<i32>(),
                    d_query_start_loc: DeviceMutPtr::from_buf(&self.step_io.d_query_start_loc)
                        .as_typed_mut_ptr::<i32>(),
                    d_state_slots: DeviceMutPtr::from_buf(&self.step_io.d_state_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_out_state_slots: DeviceMutPtr::from_buf(&mtp.d_out_state_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_tokens)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_positions: DeviceMutPtr::from_buf(&mtp.d_positions)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_slot_mapping: DeviceMutPtr::from_buf(&mtp.d_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_query_start_loc: DeviceMutPtr::from_buf(&mtp.d_q_start)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_seq_hidden: mtp.d_seq_hidden.as_ptr(),
                    mtp_d_seq_draft0: DevicePtr::from_buf(&mtp.d_seq_draft0).as_typed_ptr::<i32>(),
                    mtp_d_in_hidden: mtp.d_in_hidden.as_mut_ptr(),
                    actual_b: actual_b as i32,
                    eff_b: eff_b as i32,
                    k: k as i32,
                    hidden_size: dim,
                },
                stream,
            )?;
            ((dim as usize) * 2, mtp.shared.use_hc)
        };

        let total_drafts = actual_b * k;
        let mut dist = DraftTopKDist {
            draft_tokens: vec![0i32; total_drafts],
            ids: vec![-1i32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            probs: vec![0.0f32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            top_k: STOCHASTIC_DRAFT_TOPK,
        };

        // Step 0: obtain `[actual_b, hidden]` LM-head input (collapsing multi-stream HC when active).
        let step0_in = if use_hc {
            let fhc = self
                .mtp_ref()?
                .shared
                .final_hc
                .as_ref()
                .or(self.shared.final_hc.as_ref());
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.scratch.d_hyper),
                DevicePtr::from_buf(&self.mtp_ref()?.d_in_hidden),
                actual_b * seq_h_bytes,
                stream,
            )?;
            if let Some(fhc) = fhc {
                let ws_ptr = DeviceMutPtr::from_buf(&self.scratch.d_workspace);
                let ws_bytes = self.scratch.d_workspace.len();
                self.exec_view(false).hc_mix_fast(
                    sess,
                    fhc,
                    actual_b as i32,
                    false,
                    false,
                    false,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                DevicePtr::from_buf(&self.scratch.d_hidden)
            } else {
                DevicePtr::from_buf(&self.scratch.d_hyper)
            }
        } else {
            DevicePtr::from_buf(&self.mtp_ref()?.d_in_hidden)
        };
        {
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 standalone MTP state not initialized"))?;
            let lm_head = mtp.own_lm_head.as_ref().unwrap_or(&self.lm_head);
            let out_tok = DeviceMutPtr::from_buf(&mtp.d_draft_next_tok);
            sample_qpn8_draft_step(
                &mut mtp.stochastic,
                sess,
                comm,
                lm_head,
                step0_in,
                specs,
                actual_b,
                k,
                0,
                None,
                out_tok,
                &mut dist,
                stream,
            )?;
        }
        {
            let mtp = self.mtp_ref()?;
            ops_spec::mtp_advance_draft(
                &OnecatMtpAdvanceDesc {
                    meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                    mtp_d_draft_next_tok: DevicePtr::from_buf(&mtp.d_draft_next_tok)
                        .as_typed_ptr::<i32>(),
                    mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_tokens)
                        .as_typed_mut_ptr::<i32>(),
                    d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_positions: DeviceMutPtr::from_buf(&mtp.d_positions)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_slot_mapping: DeviceMutPtr::from_buf(&mtp.d_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens)
                        .as_typed_mut_ptr::<i32>(),
                    actual_b: actual_b as i32,
                    eff_b: eff_b as i32,
                    k: k as i32,
                    step_s: 0,
                },
                stream,
            )?;
        }

        for step in 1..k {
            if let Some(steps_rope) = rope_pos_steps
                && let Some(step_rope) = steps_rope.get(step - 1)
            {
                self.d_rope_positions
                    .copy_from_host_slice(step_rope, stream)?;
            }
            let step_off = (step - 1) * eff_b * 4;
            let (
                tok_p,
                in_h_p,
                pos_p,
                rope_pos_p,
                slot_p,
                sl_p,
                slcb_p,
                t2s_p,
                qs_p,
                in_ss,
                out_ss,
            ) = {
                let mtp = self.mtp_ref()?;
                let pos_p = DevicePtr::from_buf(&mtp.d_positions);
                let rope_pos_p = if rope_pos_steps.is_some() {
                    DevicePtr::from_buf(&self.d_rope_positions)
                } else {
                    pos_p
                };
                (
                    DevicePtr::from_buf(&mtp.d_tokens),
                    DevicePtr::from_buf(&mtp.d_in_hidden),
                    pos_p,
                    rope_pos_p,
                    DevicePtr::from_buf(&mtp.d_slots),
                    DevicePtr::from_buf(&mtp.d_seq_lens),
                    DevicePtr::from_buf_offset(&mtp.d_seq_lens_cb, step_off),
                    DevicePtr::from_buf(&mtp.d_tok_to_seq),
                    DevicePtr::from_buf(&mtp.d_q_start),
                    DevicePtr::from_buf_offset(&mtp.d_draft_in_ss, step_off),
                    DevicePtr::from_buf_offset(&mtp.d_draft_out_ss, step_off),
                )
            };
            self.forward_mtp_step_core_ex(
                sess,
                comm,
                step,
                tok_p,
                in_h_p,
                pos_p,
                rope_pos_p,
                slot_p,
                sl_p,
                slcb_p,
                t2s_p,
                qs_p,
                in_ss,
                out_ss,
                eff_b as i32,
                eff_b as i32,
                1,
                base_max_kv_len + (step as i32),
                max_blocks_per_seq,
                stream,
            )?;
            let h_ptr = DevicePtr::from_buf(&self.scratch.d_hidden);
            {
                let mtp = self
                    .mtp
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("Qwen4 standalone MTP state not initialized"))?;
                let lm_head = mtp.own_lm_head.as_ref().unwrap_or(&self.lm_head);
                let out_tok = DeviceMutPtr::from_buf(&mtp.d_draft_next_tok);
                sample_qpn8_draft_step(
                    &mut mtp.stochastic,
                    sess,
                    comm,
                    lm_head,
                    h_ptr,
                    specs,
                    actual_b,
                    k,
                    step,
                    None,
                    out_tok,
                    &mut dist,
                    stream,
                )?;
            }
            let mtp = self.mtp_ref()?;
            ops_spec::mtp_advance_draft(
                &OnecatMtpAdvanceDesc {
                    meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                    mtp_d_draft_next_tok: DevicePtr::from_buf(&mtp.d_draft_next_tok)
                        .as_typed_ptr::<i32>(),
                    mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_tokens)
                        .as_typed_mut_ptr::<i32>(),
                    d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_positions: DeviceMutPtr::from_buf(&mtp.d_positions)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_slot_mapping: DeviceMutPtr::from_buf(&mtp.d_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens)
                        .as_typed_mut_ptr::<i32>(),
                    actual_b: actual_b as i32,
                    eff_b: eff_b as i32,
                    k: k as i32,
                    step_s: step as i32,
                },
                stream,
            )?;
            if step + 1 < k {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&mtp.d_in_hidden),
                    DevicePtr::from_buf(&mtp.d_out_multi),
                    eff_b * seq_h_bytes,
                    stream,
                )?;
            }
        }
        let mtp = self.mtp_mut()?;
        mtp.h_round_out[..total_drafts].copy_from_slice(&dist.draft_tokens[..total_drafts]);
        mtp.last_draft_dist = Some(dist);
        Ok(())
    }
}
