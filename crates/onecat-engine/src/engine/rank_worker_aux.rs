// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use std::collections::HashSet;
use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail, ensure};
use onecat_kv::{HiCacheEvictOp, HiCachePrefetchOp, StateL2DemoteOp};
use onecat_models::blocks::{TIERED_OVERFLOW_GRAPH_BIT, step_io};
use onecat_models::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput,
    StepInput, spec_graph_key,
};
use onecat_ops::{OnecatStream, device_free_vram};
use onecat_plan::SpecAccelPolicy;
use tracing::warn;

use super::super::host_state_slab::require_state_slab;
use super::super::rank_worker_init::{
    ActiveRankState, RankCtx, capture_decode_bucket_lockstep, capture_mtp_bucket_lockstep,
};
use super::super::sampler::SpecVerdict;
use super::super::submit::build_ngram_seed_step;
use super::super::types::{MtpRoundDispatch, StepDispatch, WorkerResult};

/// Runs a potentially driver-synchronizing operation (e.g. `cudaMalloc`, `cudaFree`,
/// `cudaMallocHost`, `cudaFreeHost`) in TP lockstep so no rank takes `libcuda`'s process-global
/// write lock while a peer is inside `cuLaunchKernel` waiting on an NVLink collective.
///
/// Both barriers execute unconditionally even when `f` returns `Err`, and a monotonic generation
/// tag broadcasts single-rank failures so peers abort cleanly without hanging at the next barrier.
pub(super) fn run_lockstep_cuda_alloc<T>(
    world_size: usize,
    barrier: &Barrier,
    failed_gen: &AtomicU64,
    gen_counter: &mut u64,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if world_size <= 1 {
        return f();
    }
    *gen_counter = gen_counter.wrapping_add(1).max(1);
    let step_gen = *gen_counter;
    barrier.wait();
    let res = f();
    if res.is_err() {
        failed_gen.store(step_gen, Ordering::Release);
    }
    barrier.wait();
    match res {
        Err(e) => Err(e),
        Ok(_) if failed_gen.load(Ordering::Acquire) == step_gen => {
            bail!("peer rank failed during lockstep CUDA allocation/prepare phase")
        }
        Ok(v) => Ok(v),
    }
}

/// GPU memory that a graph recorded while serving leaves free. Pictures, the sampler and the
/// communicator allocate at their first use too: a failure there ends the engine, while a round
/// without its graph only takes longer.
const FREE_BESIDE_GRAPHS_BYTES: u64 = 128 * 1024 * 1024;

/// Minimum free GPU memory required before lazily recording an extra CUDA Graph bucket.
///
/// Multimodal runners reserve `VISION_WORKSPACE_HEADROOM_BYTES` after KV sizing for lazy
/// `VisionWorkspace` growth (`#1956`). Pure-text traffic must never let lazy CUDA Graph capture
/// cannibalize the unallocated portion of that vision reserve.
#[inline]
pub(super) fn required_free_for_lazy_graph_capture(
    has_vision_tower: bool,
    vision_retained_bytes: usize,
) -> u64 {
    let unallocated_vision = if has_vision_tower {
        (onecat_plan::VISION_WORKSPACE_HEADROOM_BYTES as u64)
            .saturating_sub(vision_retained_bytes as u64)
    } else {
        0
    };
    FREE_BESIDE_GRAPHS_BYTES.saturating_add(unallocated_vision)
}

/// Has every rank the memory for one more graph?
fn all_ranks_can_record(
    ctx: &RankCtx,
    lockstep_gen: &mut u64,
    streams: usize,
    has_vision_tower: bool,
    vision_retained_bytes: usize,
) -> bool {
    let min_free = required_free_for_lazy_graph_capture(has_vision_tower, vision_retained_bytes);
    let room = run_lockstep_cuda_alloc(
        ctx.world_size,
        &ctx.graph_barrier,
        &ctx.lockstep_failed_gen,
        lockstep_gen,
        || {
            let free = device_free_vram(ctx.sess.device_id())?;
            ensure!(
                free >= min_free,
                "only {} MiB of GPU memory are free (need {} MiB including vision reserve)",
                free >> 20,
                min_free >> 20
            );
            Ok(())
        },
    );
    if let Err(e) = &room {
        warn!(rank = ctx.rank, streams, error = %e, "no graph recorded for this number of streams");
    }
    room.is_ok()
}

/// A round whose number of streams has no graph replays the next larger one of its width.
fn recorded_streams(recorded: &HashSet<(usize, usize)>, streams: usize, k: usize) -> usize {
    let fits = |&&(b, width): &&(usize, usize)| width == k && b >= streams;
    let sizes = recorded.iter().filter(fits).map(|&(b, _)| b);
    sizes.min().unwrap_or(streams)
}

pub(super) fn sync_tiered_kv_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    dirty_generations: &[(i32, u64)],
    evicting: bool,
    overflow_active: bool,
    stream: OnecatStream,
) -> Result<()> {
    let entering_overflow = overflow_active && !st.runner.tiered_kv_overflow_active();
    if entering_overflow {
        let runner = st.runner.as_mut();
        run_lockstep_cuda_alloc(
            ctx.world_size,
            &ctx.graph_barrier,
            &ctx.lockstep_failed_gen,
            &mut st.lockstep_gen,
            || runner.sync_tiered_kv_state(&ctx.sess, dirty_generations, overflow_active, stream),
        )
    } else if !dirty_generations.is_empty()
        // Clear old-generation sources before an eviction-only dispatch.
        || (evicting && st.hicache_host.as_ref().is_some_and(|hc| hc.stripes.is_some()))
        || overflow_active != st.runner.tiered_kv_overflow_active()
    {
        st.runner
            .sync_tiered_kv_state(&ctx.sess, dirty_generations, overflow_active, stream)
    } else {
        Ok(())
    }
}

/// Resolves and lazily captures the decode CUDA Graph bucket for either Fast Path (`0`) or
/// Active Sparse Host KV Overflow (`TIERED_OVERFLOW_GRAPH_BIT`). Returns `Some((bucket, key))`.
pub(super) fn resolve_decode_graph_key(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    allow_decode_graph: bool,
    graph_bucket: Option<usize>,
    stream: OnecatStream,
) -> Result<Option<(usize, u64)>> {
    if !allow_decode_graph {
        return Ok(None);
    }
    let Some(bucket) = graph_bucket else {
        return Ok(None);
    };
    let overflow = st.runner.tiered_kv_overflow_active();
    let key_bit = if overflow {
        TIERED_OVERFLOW_GRAPH_BIT
    } else {
        0
    };
    let (captured, failed) = if overflow {
        (
            &mut st.captured_overflow_decode_buckets,
            &mut st.failed_overflow_decode_buckets,
        )
    } else {
        (
            &mut st.captured_decode_buckets,
            &mut st.failed_decode_buckets,
        )
    };
    if ctx.plan.enable_cudagraph
        && !ctx.graph_abort.load(Ordering::Acquire)
        && !captured.contains(&bucket)
        && !failed.contains(&bucket)
    {
        let has_vision = st.runner.has_vision_tower();
        let vis_retained = st.runner.vision_workspace_retained_bytes();
        let ok = all_ranks_can_record(ctx, &mut st.lockstep_gen, bucket, has_vision, vis_retained)
            && capture_decode_bucket_lockstep(
                ctx,
                st.runner.as_mut(),
                &st.graph_cache,
                bucket,
                key_bit,
                false,
                stream,
            )?;
        if ok {
            captured.insert(bucket);
        } else {
            failed.insert(bucket);
        }
    }
    let key = (bucket as u64) | key_bit;
    Ok((captured.contains(&bucket) && st.graph_cache.has(key)).then_some((bucket, key)))
}

/// Resolves and lazily captures the MTP Draft/Verify/Sync CUDA Graph tier for either Fast Path
/// (`0`) or Active Sparse Host KV Overflow (`TIERED_OVERFLOW_GRAPH_BIT`).
pub(super) fn resolve_mtp_graph_bucket(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    bucket: Option<usize>,
    k: usize,
    max_k: usize,
    stream: OnecatStream,
) -> Result<Option<usize>> {
    let k_graph_eligible = (1..=max_k).contains(&k)
        && bucket.map_or_else(
            || st.spec_capture_widths.contains(&k),
            |b| {
                if ctx.plan.spec_dynamic {
                    st.runner.spec_capture_widths_for_bucket(b).contains(&k)
                } else {
                    k == max_k
                }
            },
        );
    let overflow = st.runner.tiered_kv_overflow_active();
    let key_bit = if overflow {
        TIERED_OVERFLOW_GRAPH_BIT
    } else {
        0
    };
    let (captured, failed) = if overflow {
        (
            &mut st.captured_overflow_mtp_tiers,
            &mut st.failed_overflow_mtp_tiers,
        )
    } else {
        (&mut st.captured_mtp_tiers, &mut st.failed_mtp_tiers)
    };
    if k_graph_eligible
        && let Some(b) = bucket
        && ctx.plan.enable_cudagraph
        && !captured.contains(&(b, k))
        && !failed.contains(&(b, k))
    {
        let has_vision = st.runner.has_vision_tower();
        let vis_retained = st.runner.vision_workspace_retained_bytes();
        let ok = all_ranks_can_record(ctx, &mut st.lockstep_gen, b, has_vision, vis_retained)
            && capture_mtp_bucket_lockstep(
                ctx,
                st.runner.as_mut(),
                &st.graph_cache,
                b,
                k,
                max_k,
                key_bit,
                false,
                stream,
            )?;
        if ok {
            captured.insert((b, k));
        } else {
            failed.insert((b, k));
        }
    }
    let replayed = bucket.map(|b| recorded_streams(captured, b, k));
    Ok(replayed.filter(|&b| {
        k_graph_eligible
            && captured.contains(&(b, k))
            && st
                .graph_cache
                .has(spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k) | key_bit)
            && st
                .graph_cache
                .has(spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k) | key_bit)
            && st
                .graph_cache
                .has(spec_graph_key(MTP_SYNC_GRAPH_BASE, b, k, max_k) | key_bit)
    }))
}

pub(super) fn execute_state_slab_to_hicache_handoff_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    evict_ops: &[HiCacheEvictOp],
    stream: OnecatStream,
) -> Result<()> {
    if !evict_ops.iter().any(|op| {
        op.src_state_slab_slot.is_some()
            || (op.is_drop()
                && st
                    .hicache_host
                    .as_ref()
                    .is_some_and(|hc| hc.stripes.is_some()))
    }) {
        return Ok(());
    }
    let (Some(hc), Some(slab)) = (&mut st.hicache_host, &mut st.state_slab) else {
        return Ok(());
    };
    // All ranks decide from the batch, not from their local free list. A single
    // handoff may both free pinned buffers and allocate more than it recycled.
    run_lockstep_cuda_alloc(
        ctx.world_size,
        &ctx.graph_barrier,
        &ctx.lockstep_failed_gen,
        &mut st.lockstep_gen,
        || hc.capture_state_slab_snapshots(slab, evict_ops, stream),
    )
}

pub(super) fn execute_state_l2_demotes_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    demote_ops: &[StateL2DemoteOp],
    stream: OnecatStream,
) -> Result<()> {
    if let Some(ref mut slab) = st.state_slab {
        slab.join_ahead(stream)?;
    }
    run_state_l2_demotes(ctx, st, demote_ops, false, stream)
}

/// Starts the demotions that this step need not wait for, once its promotions are on their way.
pub(super) fn start_state_l2_demotes_ahead_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    demote_ops: &[StateL2DemoteOp],
    stream: OnecatStream,
) -> Result<()> {
    run_state_l2_demotes(ctx, st, demote_ops, true, stream)
}

fn run_state_l2_demotes(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    demote_ops: &[StateL2DemoteOp],
    ahead: bool,
    stream: OnecatStream,
) -> Result<()> {
    let of_kind = |op: &&StateL2DemoteOp| op.ahead == ahead;
    let ops: Vec<_> = demote_ops.iter().filter(of_kind).copied().collect();
    if ops.is_empty() {
        return Ok(());
    }
    let slab = require_state_slab(st.state_slab.as_mut())?;
    let runner = st.runner.as_ref();
    let materialize = slab.needs_materialization(&ops);
    let mut run = || {
        if ahead {
            slab.start_demotes_ahead(runner, &ops, stream)
        } else {
            slab.execute_demotes(runner, &ops, stream)
        }
    };
    if materialize {
        run_lockstep_cuda_alloc(
            ctx.world_size,
            &ctx.graph_barrier,
            &ctx.lockstep_failed_gen,
            &mut st.lockstep_gen,
            run,
        )
    } else {
        run()
    }
}

#[path = "rank_prefix.rs"]
mod rank_prefix;
pub(super) use rank_prefix::execute_prefix_transfers;

/// Runs L1 -> L2 HiCache D2H evictions under a TP lockstep barrier BEFORE `save_state_tails`
/// and `release_gdn_slots` so newly saved window/GDN tails can never overwrite an evicted GPU
/// prefix slot before its snapshot is read into host RAM.
pub(super) fn execute_hicache_evicts_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    evict_ops: &[HiCacheEvictOp],
    stream: OnecatStream,
) -> Result<()> {
    if evict_ops.is_empty() {
        return Ok(());
    }
    let Some(ref mut hc) = st.hicache_host else {
        return Ok(());
    };
    let runner = st.runner.as_ref();
    run_lockstep_cuda_alloc(
        ctx.world_size,
        &ctx.graph_barrier,
        &ctx.lockstep_failed_gen,
        &mut st.lockstep_gen,
        || hc.execute_ops(runner, evict_ops, &[], stream),
    )
}

/// Runs L2 -> L1 HiCache H2D prefetches under a TP lockstep barrier AFTER evictions and tail saves.
fn execute_hicache_prefetches_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    prefetch_ops: &[HiCachePrefetchOp],
    stream: OnecatStream,
) -> Result<()> {
    if prefetch_ops.is_empty() {
        return Ok(());
    }
    let Some(ref mut hc) = st.hicache_host else {
        return Ok(());
    };
    let runner = st.runner.as_ref();
    run_lockstep_cuda_alloc(
        ctx.world_size,
        &ctx.graph_barrier,
        &ctx.lockstep_failed_gen,
        &mut st.lockstep_gen,
        || hc.execute_ops(runner, &[], prefetch_ops, stream),
    )
}

pub(super) fn prepare_step_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    input: &StepInput,
    stream: OnecatStream,
) -> Result<()> {
    let drain_res =
        if ctx.world_size > 1 && !input.is_pure_decode && !input.vision_inputs.is_empty() {
            onecat_ops::stream_sync(stream)
        } else {
            Ok(())
        };
    let runner = st.runner.as_mut();
    run_lockstep_cuda_alloc(
        ctx.world_size,
        &ctx.graph_barrier,
        &ctx.lockstep_failed_gen,
        &mut st.lockstep_gen,
        || {
            drain_res?;
            runner.prepare_step(&ctx.sess, input, stream)
        },
    )
}

/// An embedding pass uses state slots and the staging buffer of the copies to the host.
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
    if let Some(ref mut slab) = st.state_slab {
        slab.finish_ahead()?;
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
    prepare_step_lockstep(ctx, st, step, stream)?;
    let hidden = st
        .runner
        .embed_step(&ctx.sess, ctx.comm.as_ref(), step, stream)?;
    onecat_ops::stream_sync(stream)?;
    Ok(WorkerResult::EmbedHidden(hidden))
}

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
        // The lane may write a slot that the last step only began to copy to the host.
        if let Some(ref mut slab) = state.state_slab {
            slab.finish_ahead()?;
        }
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
    let mut saves = step.save_gdn_copies.clone();
    saves.extend(step.split_saves.iter().map(|&(src, dst, _)| (src, dst)));
    st.runner
        .draft_prefix_sync(&step.input, &saves, false, stream)
}

/// The draft layer's pass over a sampled round if every rank has the verdict, launched while the
/// coordinator still commits the round.
pub(super) fn sync_in_round(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    dispatch: &MtpRoundDispatch,
    ((counts, tokens, _), on_every_rank): &SpecVerdict,
    stream: OnecatStream,
) -> Result<()> {
    if !on_every_rank {
        return Ok(());
    }
    let sync = in_round_sync(&dispatch.round, dispatch.bucket, counts, tokens);
    let comm = ctx.comm.as_ref();
    st.runner
        .launch_mtp_sync_in_round(&ctx.sess, comm, &st.graph_cache, &sync, stream)
}

/// What `Scheduler::commit_mtp_round_*` hands back after this verdict, for a round whose sequences all
/// go on. A sequence that ends here has its slot written once more, as after a greedy round.
fn in_round_sync(
    round: &MtpRoundInput,
    bucket_size: Option<usize>,
    counts: &[i32],
    tokens: &[i32],
) -> MtpSyncInput {
    let k1 = round.mtp_steps as usize + 1;
    let accept_indices: Vec<i32> = counts
        .iter()
        .map(|&c| (c - 1).clamp(0, round.mtp_steps))
        .collect();
    let mut sync_tokens = tokens.to_vec();
    for (row, &j) in sync_tokens.chunks_exact_mut(k1).zip(&accept_indices) {
        row[j as usize + 1..].fill(0);
    }
    MtpSyncInput {
        num_seqs: round.num_seqs,
        mtp_steps: round.mtp_steps,
        sync_tokens,
        accept_indices,
        mtp_seq_slots: round.mtp_seq_slots.clone(),
        bucket_size,
        kept_rows: Vec::new(),
    }
}

pub(super) fn drain_worker_streams(
    stream: OnecatStream,
    restricted: Option<&onecat_ops::SmPartition>,
    active: Option<&mut ActiveRankState>,
) {
    step_io::clear_active_decode_ring();
    if let Some(st) = active {
        let _ = st.overlap.drain_streams(stream);
        if let Some(ref mut slab) = st.state_slab {
            let _ = slab.finish_ahead();
            let _ = slab.sync_stream();
        }
        if let Some(ref hc) = st.hicache_host {
            let _ = hc.sync_stream();
        }
    } else {
        let _ = onecat_ops::stream_sync(stream);
    }
    if let Some(p) = restricted {
        let _ = p.sync();
    }
}

pub(super) fn execute_warm_vision_cache(
    ctx: &RankCtx,
    active: Option<&mut ActiveRankState>,
    inputs: &[onecat_models::VisionStepInput],
    stream: OnecatStream,
) -> Result<super::WorkerResult> {
    if let Some(st) = active {
        st.runner.warm_vision_cache(&ctx.sess, inputs, stream)?;
    }
    Ok(super::WorkerResult::Synced)
}
#[cfg(test)]
mod tests {
    use super::{
        FREE_BESIDE_GRAPHS_BYTES, in_round_sync, recorded_streams,
        required_free_for_lazy_graph_capture, run_lockstep_cuda_alloc,
    };
    use anyhow::bail;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicU64;
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[test]
    fn lazy_graph_capture_preserves_unallocated_vision_headroom() {
        let base = FREE_BESIDE_GRAPHS_BYTES;
        let vis = onecat_plan::VISION_WORKSPACE_HEADROOM_BYTES as u64;
        // Text-only models keep the exact 128 MiB floor.
        assert_eq!(required_free_for_lazy_graph_capture(false, 0), base);
        assert_eq!(required_free_for_lazy_graph_capture(false, 256 << 20), base);
        // Multimodal models protect the entire unallocated vision headroom during text-only runs.
        assert_eq!(required_free_for_lazy_graph_capture(true, 0), base + vis);
        // Already-allocated vision scratch is deducted without double-counting or underflow.
        let half = (vis / 2) as usize;
        assert_eq!(
            required_free_for_lazy_graph_capture(true, half),
            base + vis - half as u64
        );
        assert_eq!(
            required_free_for_lazy_graph_capture(true, (vis * 2) as usize),
            base
        );
    }

    #[test]
    fn a_round_without_a_graph_replays_the_next_larger_one_of_its_width() {
        let recorded = HashSet::from([(4, 3), (8, 3), (6, 1), (16, 3)]);
        assert_eq!(recorded_streams(&recorded, 4, 3), 4);
        assert_eq!(recorded_streams(&recorded, 5, 3), 8);
        assert_eq!(recorded_streams(&recorded, 5, 1), 6);
        // No larger one: the round runs its passes directly, as it would without graphs.
        assert_eq!(recorded_streams(&recorded, 17, 3), 17);
    }

    #[test]
    fn the_in_round_sync_takes_each_sequence_up_to_its_last_accepted_token() {
        let round = onecat_models::MtpRoundInput {
            num_seqs: 3,
            mtp_steps: 2,
            last_accepted_tokens: vec![1, 2, 3],
            base_kv_lens: vec![10, 20, 30],
            verify_slot_mapping: vec![0; 9],
            block_table: Vec::new(),
            max_blocks_per_seq: 0,
            max_kv_len: 40,
            state_slots: vec![0, 1, 2],
            out_state_slots: vec![0; 9],
            mtp_seq_slots: vec![5, 6, 7],
            materialize_logits: true,
            rope_pos_deltas: Vec::new(),
            draft_sampling: Vec::new(),
            plain: false,
        };
        // Stopped at the first draft, at the second, and not at all.
        let tokens = [11, 99, 99, 21, 22, 99, 31, 32, 33];
        let sync = in_round_sync(&round, Some(4), &[1, 2, 3], &tokens);
        assert_eq!(sync.sync_tokens, [11, 0, 0, 21, 22, 0, 31, 32, 33]);
        assert_eq!(sync.accept_indices, [0, 1, 2]);
        assert_eq!(sync.mtp_seq_slots, [5, 6, 7]);
        assert_eq!(
            (sync.num_seqs, sync.mtp_steps, sync.bucket_size),
            (3, 2, Some(4))
        );
    }

    #[test]
    fn lockstep_cuda_alloc_both_ranks_succeed() {
        let barrier = Arc::new(Barrier::new(2));
        let failed_gen = Arc::new(AtomicU64::new(0));
        let handles: Vec<_> = (0..2)
            .map(|rank| {
                let b = Arc::clone(&barrier);
                let fg = Arc::clone(&failed_gen);
                thread::spawn(move || {
                    let mut g = 0u64;
                    let r1 = run_lockstep_cuda_alloc(2, &b, &fg, &mut g, || Ok(rank * 10))?;
                    let r2 = run_lockstep_cuda_alloc(2, &b, &fg, &mut g, || Ok(r1 + 1))?;
                    Ok::<_, anyhow::Error>(r2)
                })
            })
            .collect();
        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().unwrap().unwrap())
            .collect();
        assert_eq!(results, vec![1, 11]);
    }

    #[test]
    fn lockstep_cuda_alloc_single_rank_error_aborts_peer_without_hanging() {
        let barrier = Arc::new(Barrier::new(2));
        let failed_gen = Arc::new(AtomicU64::new(0));
        let handles: Vec<_> = (0..2)
            .map(|rank| {
                let b = Arc::clone(&barrier);
                let fg = Arc::clone(&failed_gen);
                thread::spawn(move || {
                    let mut g = 0u64;
                    let first = run_lockstep_cuda_alloc(2, &b, &fg, &mut g, || {
                        if rank == 1 {
                            bail!("simulated rank 1 cudaFree failure");
                        }
                        Ok(rank)
                    });
                    let second = run_lockstep_cuda_alloc(2, &b, &fg, &mut g, || Ok(rank + 100));
                    (first.err().map(|e| e.to_string()), second.unwrap())
                })
            })
            .collect();
        let out: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(out[0].0.as_deref().unwrap().contains("peer rank failed"));
        assert!(out[1].0.as_deref().unwrap().contains("simulated rank 1"));
        assert_eq!(out[0].1, 100);
        assert_eq!(out[1].1, 101);
    }
}
