// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
pub(super) fn execute_rank_embed_chunk(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    step: &StepInput,
    hicache_evict_ops: &[HiCacheEvictOp],
    tiered: Option<(Vec<(i32, u64)>, bool)>,
    stream: OnecatStream,
) -> Result<WorkerResult> {
    if st.overlap.in_flight_slot.is_some() {
        st.overlap.drain_streams(stream)?;
    }
    execute_state_slab_to_hicache_handoff_lockstep(ctx, st, hicache_evict_ops, stream)?;
    if let Some((dirty, overflow)) = tiered {
        sync_tiered_kv_lockstep(
            ctx,
            st,
            &dirty,
            !hicache_evict_ops.is_empty(),
            overflow,
            stream,
        )?;
    }
    execute_hicache_evicts_lockstep(ctx, st, hicache_evict_ops, stream)?;
    let hidden = st
        .runner
        .embed_step(&ctx.sess, ctx.comm.as_ref(), step, stream)?;
    stream_sync(stream)?;
    Ok(WorkerResult::EmbedHidden(hidden))
}
