// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use std::collections::HashSet;
use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail, ensure};
use onecat_kv::{HiCacheEvictOp, HiCachePrefetchOp, StateL2DemoteOp, StateL2PromoteOp};
use onecat_models::blocks::TIERED_OVERFLOW_GRAPH_BIT;
use onecat_models::{
    HostKvBinding, MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, StepInput,
    spec_graph_key,
};
use onecat_ops::{OnecatStream, device_query};
use onecat_plan::SpecAccelPolicy;
use tracing::warn;

use super::super::rank_worker_init::{
    ActiveRankState, RankCtx, capture_decode_bucket_lockstep, capture_mtp_bucket_lockstep,
};
use super::super::sampler::{execute_sparse_spec_rejection, execute_sparse_spec_rejection_masked};
use super::super::submit::build_ngram_seed_step;
use super::super::types::{EmbedChunkDispatch, MtpRoundDispatch, StepDispatch, WorkerResult};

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

/// Has every rank the memory for one more graph?
fn all_ranks_can_record(ctx: &RankCtx, lockstep_gen: &mut u64, streams: usize) -> bool {
    let room = run_lockstep_cuda_alloc(
        ctx.world_size,
        &ctx.graph_barrier,
        &ctx.lockstep_failed_gen,
        lockstep_gen,
        || {
            let free = device_query(ctx.sess.device_id())?.free_vram_bytes;
            ensure!(
                free >= FREE_BESIDE_GRAPHS_BYTES,
                "only {} MiB of GPU memory are free",
                free >> 20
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
    overflow_active: bool,
    stream: OnecatStream,
) -> Result<()> {
    if ctx.plan.high_capacity.is_some() {
        return Ok(());
    }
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
    let overflow = ctx.plan.high_capacity.is_none() && st.runner.tiered_kv_overflow_active();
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
        let ok = all_ranks_can_record(ctx, &mut st.lockstep_gen, bucket)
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
    let overflow = ctx.plan.high_capacity.is_none() && st.runner.tiered_kv_overflow_active();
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
        let ok = all_ranks_can_record(ctx, &mut st.lockstep_gen, b)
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
) -> Result<()> {
    if !evict_ops.iter().any(|op| op.src_state_slab_slot.is_some()) {
        return Ok(());
    }
    let (Some(hc), Some(slab)) = (&mut st.hicache_host, &st.state_slab) else {
        return Ok(());
    };
    if hc.needs_state_slab_capture_alloc(evict_ops) {
        run_lockstep_cuda_alloc(
            ctx.world_size,
            &ctx.graph_barrier,
            &ctx.lockstep_failed_gen,
            &mut st.lockstep_gen,
            || hc.capture_state_slab_snapshots(slab, evict_ops),
        )
    } else {
        hc.capture_state_slab_snapshots(slab, evict_ops)
    }
}

pub(super) fn execute_state_l2_demotes_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    demote_ops: &[StateL2DemoteOp],
    stream: OnecatStream,
) -> Result<()> {
    if demote_ops.is_empty() {
        return Ok(());
    }
    let Some(ref mut slab) = st.state_slab else {
        return Ok(());
    };
    let runner = st.runner.as_ref();
    if slab.needs_materialization(demote_ops) {
        run_lockstep_cuda_alloc(
            ctx.world_size,
            &ctx.graph_barrier,
            &ctx.lockstep_failed_gen,
            &mut st.lockstep_gen,
            || slab.execute_demotes(runner, demote_ops, stream),
        )
    } else {
        slab.execute_demotes(runner, demote_ops, stream)
    }
}

pub(super) fn execute_state_l2_promotes_lockstep(
    _ctx: &RankCtx,
    st: &mut ActiveRankState,
    promote_ops: &[StateL2PromoteOp],
    stream: OnecatStream,
) -> Result<()> {
    if promote_ops.is_empty() {
        return Ok(());
    }
    let Some(ref mut slab) = st.state_slab else {
        return Ok(());
    };
    let runner = st.runner.as_ref();
    slab.execute_promotes(runner, promote_ops, stream)
}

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
pub(super) fn execute_hicache_prefetches_lockstep(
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
    let runner = st.runner.as_mut();
    run_lockstep_cuda_alloc(
        ctx.world_size,
        &ctx.graph_barrier,
        &ctx.lockstep_failed_gen,
        &mut st.lockstep_gen,
        || runner.prepare_step(&ctx.sess, input, stream),
    )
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
        state.runner.release_gdn_slots(slots);
    }
    Ok(super::WorkerResult::Synced)
}

/// Main is idle on both streams around the switch, so the runner may use either for write-back.
pub(super) fn hostkv_lend(
    primary: OnecatStream,
    restricted: Option<&onecat_ops::SmPartition>,
    active: Option<&mut ActiveRankState>,
    lending: bool,
    changes: &[HostKvBinding],
) -> Result<super::WorkerResult> {
    let Some(state) = active else {
        bail!("Host KV hand-off on a sleeping rank");
    };
    drain_before_lane(primary, restricted, None, &[])?;
    sync_hostkv_bindings(state, changes, primary)?;
    state.runner.hostkv_lend(lending)?;
    drain_before_lane(primary, restricted, None, &[])
}

pub(super) fn sync_hostkv_bindings(
    st: &mut ActiveRankState,
    updates: &[HostKvBinding],
    stream: OnecatStream,
) -> Result<()> {
    if !updates.is_empty() {
        st.runner.hostkv_sync_bindings(updates, stream)?;
    }
    Ok(())
}

pub(super) fn execute_rank_embed_chunk(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    chunk: &EmbedChunkDispatch,
    stream: OnecatStream,
) -> Result<WorkerResult> {
    if st.overlap.in_flight_slot.is_some() {
        st.overlap.drain_streams(stream)?;
    }
    execute_state_slab_to_hicache_handoff_lockstep(ctx, st, &chunk.hicache_evict_ops)?;
    execute_hicache_evicts_lockstep(ctx, st, &chunk.hicache_evict_ops, stream)?;
    sync_hostkv_bindings(st, &chunk.hostkv_bindings, stream)?;
    let hidden = st
        .runner
        .embed_step(&ctx.sess, ctx.comm.as_ref(), &chunk.step, stream)?;
    onecat_ops::stream_sync(stream)?;
    Ok(WorkerResult::EmbedHidden(hidden))
}

pub(super) fn execute_rank_mtp_round(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    dispatch: &MtpRoundDispatch,
    vocab_size: i32,
    rank_gpu_timer: &mut super::super::telemetry::RankGpuTimer,
    stream: OnecatStream,
) -> Result<WorkerResult> {
    if st.overlap.in_flight_slot.is_some() {
        st.overlap.drain_streams(stream)?;
    }
    // Enqueue the old round's sync before the new binding upload (or capture changes
    // the verify metadata). The caller's stream selection drains on a Main stream switch.
    if let Some(ref prev_sync) = dispatch.prev_sync {
        st.runner.execute_mtp_sync(
            &ctx.sess,
            ctx.comm.as_ref(),
            &st.graph_cache,
            prev_sync,
            stream,
        )?;
    }
    execute_state_slab_to_hicache_handoff_lockstep(ctx, st, &dispatch.hicache_evict_ops)?;
    execute_state_l2_demotes_lockstep(ctx, st, &dispatch.state_l2_demote_ops, stream)?;
    sync_tiered_kv_lockstep(
        ctx,
        st,
        &dispatch.dirty_kv_generations,
        dispatch.kv_overflow_active,
        stream,
    )?;
    execute_hicache_evicts_lockstep(ctx, st, &dispatch.hicache_evict_ops, stream)?;
    if !dispatch.tail_saves.is_empty() {
        st.runner.save_state_tails(&dispatch.tail_saves, stream)?;
    }
    if !dispatch.released_gdn_slots.is_empty() {
        st.runner.release_gdn_slots(&dispatch.released_gdn_slots);
    }
    execute_hicache_prefetches_lockstep(ctx, st, &dispatch.hicache_prefetch_ops, stream)?;
    execute_state_l2_promotes_lockstep(ctx, st, &dispatch.state_l2_promote_ops, stream)?;
    sync_hostkv_bindings(st, &dispatch.hostkv_bindings, stream)?;
    let k = dispatch.round.mtp_steps as usize;
    let max_k = st.runner.mtp_steps();
    let effective_bucket = resolve_mtp_graph_bucket(ctx, st, dispatch.bucket, k, max_k, stream)?;
    let want_timing = ctx.rank == 0 && dispatch.record_gpu_timing;
    st.runner.set_spec_gpu_timing(want_timing);
    if want_timing {
        rank_gpu_timer.mark_start(&ctx.sess, stream)?;
    }
    let (drafts, verify) = st.runner.execute_mtp_round(
        &ctx.sess,
        ctx.comm.as_ref(),
        &st.graph_cache,
        &dispatch.round,
        effective_bucket,
        stream,
    )?;
    if dispatch.all_pure_greedy {
        let gpu_timing = super::super::telemetry::finish_rank_spec_timing(
            want_timing,
            st.runner.as_mut(),
            rank_gpu_timer,
            stream,
        );
        return Ok(WorkerResult::MtpRound {
            drafts,
            verify,
            accepted_counts: None,
            logprobs: None,
            gpu_timing,
            sync_launched_in_round: st.runner.mtp_sync_launched_in_round(),
        });
    }
    let draft_dist = st.runner.take_last_draft_dist();
    let (logits, sharded) = (st.runner.logits_ptr(), st.runner.lm_head_is_sharded());
    let (n_seqs, k1) = (dispatch.round.num_seqs, dispatch.round.mtp_steps + 1);
    let (counts, accepted_tokens, logprobs) = if dispatch.token_masks.is_empty() {
        execute_sparse_spec_rejection(
            &ctx.sess,
            ctx.rank,
            ctx.world_size,
            ctx.comm.as_ref(),
            logits,
            sharded,
            &st.sampler_bufs,
            &drafts,
            draft_dist.as_ref(),
            &dispatch.sampling,
            dispatch.penalty_csr.as_deref(),
            n_seqs,
            k1,
            vocab_size,
            &dispatch.seeds,
            stream,
        )?
    } else {
        execute_sparse_spec_rejection_masked(
            &ctx.sess,
            ctx.rank,
            ctx.world_size,
            ctx.comm.as_ref(),
            logits,
            sharded,
            &st.sampler_bufs,
            &drafts,
            draft_dist.as_ref(),
            &dispatch.sampling,
            dispatch.penalty_csr.as_deref(),
            &dispatch.token_masks,
            n_seqs,
            k1,
            vocab_size,
            &dispatch.seeds,
            stream,
        )?
    };
    let gpu_timing = super::super::telemetry::finish_rank_spec_timing(
        want_timing,
        st.runner.as_mut(),
        rank_gpu_timer,
        stream,
    );
    Ok(WorkerResult::MtpRound {
        drafts,
        verify: accepted_tokens,
        accepted_counts: Some(counts),
        logprobs,
        gpu_timing,
        sync_launched_in_round: st.runner.mtp_sync_launched_in_round(),
    })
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
    saves.extend(step.split_save.map(|(src, dst, _)| (src, dst)));
    st.runner
        .draft_prefix_sync(&step.input, &saves, false, stream)
}

#[cfg(test)]
mod tests {
    use super::{recorded_streams, run_lockstep_cuda_alloc};
    use anyhow::bail;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicU64;
    use std::sync::{Arc, Barrier};
    use std::thread;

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
