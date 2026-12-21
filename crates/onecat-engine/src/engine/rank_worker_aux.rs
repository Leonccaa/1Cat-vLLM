// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};
use onecat_kv::{HiCacheEvictOp, HiCachePrefetchOp};
use onecat_models::StepInput;
use onecat_ops::OnecatStream;
use onecat_plan::SpecAccelPolicy;

use super::super::rank_worker_init::{ActiveRankState, RankCtx};
use super::super::submit::build_ngram_seed_step;
use super::super::types::StepDispatch;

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

pub(super) fn execute_hicache_lockstep(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    evict_ops: &[HiCacheEvictOp],
    prefetch_ops: &[HiCachePrefetchOp],
    stream: OnecatStream,
) -> Result<()> {
    if evict_ops.is_empty() && prefetch_ops.is_empty() {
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
        || hc.execute_ops(runner, evict_ops, prefetch_ops, stream),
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

#[cfg(test)]
mod tests {
    use super::run_lockstep_cuda_alloc;
    use anyhow::bail;
    use std::sync::atomic::AtomicU64;
    use std::sync::{Arc, Barrier};
    use std::thread;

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
