// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::super::rank_worker_init::{ActiveRankState, RankCtx};
use super::super::submit::build_ngram_seed_step;
use super::super::types::StepDispatch;
use anyhow::Result;
use onecat_ops::OnecatStream;
use onecat_plan::SpecAccelPolicy;

pub(super) fn drain_before_lane(
    primary: OnecatStream,
    restricted: Option<&onecat_ops::SmPartition>,
    active: Option<&mut ActiveRankState>,
    slots: &[i32],
) -> Result<super::WorkerResult> {
    onecat_ops::stream_sync(primary)?;
    if let Some(partition) = restricted {
        partition.sync()?;
    }
    if let Some(state) = active {
        state.runner.release_gdn_slots(slots);
    }
    Ok(super::WorkerResult::Synced)
}

pub(super) fn run_mtp_prefill_sync(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    step: &StepDispatch,
    sampled_tokens: &[i32],
    save_after_mtp: bool,
    stream: OnecatStream,
) -> Result<()> {
    if !step.ngram_prefix_seeds.is_empty()
        && st
            .runner
            .accel_profile()
            .is_some_and(|a| a.spec.policy == SpecAccelPolicy::NgramLookup && a.spec.active)
    {
        let seed_step = build_ngram_seed_step(&step.ngram_prefix_seeds);
        if seed_step.num_seqs > 0 {
            st.runner
                .mtp_prefill_sync(&ctx.sess, ctx.comm.as_ref(), &seed_step, &[], stream)?;
        }
    }
    st.runner
        .draft_prefix_sync(&step.input, &step.restore_gdn_copies, true, stream)?;
    st.runner.mtp_prefill_sync(
        &ctx.sess,
        ctx.comm.as_ref(),
        &step.input,
        sampled_tokens,
        stream,
    )?;
    if save_after_mtp {
        st.runner.save_gdn_states(&step.save_gdn_copies, stream)?;
    }
    st.runner
        .draft_prefix_sync(&step.input, &step.save_gdn_copies, false, stream)
}
