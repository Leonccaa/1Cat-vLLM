// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Stage TP Lockstep Helper for Vision / CUDA Alloc Prepare Phases.

use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};
use onecat_models::{DeepseekV41Rank, ModelRunner, StepInput};
use onecat_ops::{OnecatStream, Session, stream_sync};

/// Runs a potentially driver-synchronizing operation (e.g. vision ViT `cudaMalloc`/`cudaFree`
/// and host-pageable transfers) in TP lockstep across all ranks on a PP stage so no rank enters
/// `forward_prepared` (launching GPU-spinning NVLink P2P collectives) while a peer still holds
/// or awaits `libcuda`'s process-global UVA rwlock.
pub(super) fn run_pp_lockstep_cuda_alloc<T>(
    world_size: usize,
    tp_barrier: &Barrier,
    lockstep_failed_gen: &AtomicU64,
    lockstep_gen: &mut u64,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if world_size <= 1 {
        return f();
    }
    *lockstep_gen = lockstep_gen.wrapping_add(1).max(1);
    let step_gen = *lockstep_gen;
    tp_barrier.wait();
    let res = f();
    if res.is_err() {
        lockstep_failed_gen.store(step_gen, Ordering::Release);
    }
    tp_barrier.wait();
    match res {
        Err(e) => Err(e),
        Ok(_) if lockstep_failed_gen.load(Ordering::Acquire) == step_gen => {
            bail!("peer TP rank failed during PP lockstep CUDA prepare phase")
        }
        Ok(v) => Ok(v),
    }
}

/// Calls `runner.prepare_step(...)`, bracketing Stage-0 multimodal eager prefill steps in
/// [`run_pp_lockstep_cuda_alloc`] after draining local GPU streams so zero GPU-spinning NVLink
/// P2P kernels remain in flight while peers perform vision `cudaMalloc`/`cudaFree`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_pp_step_maybe_vision_lockstep(
    rank: usize,
    world_size: usize,
    sess: &Session,
    runner: &mut DeepseekV41Rank,
    input: &StepInput,
    tp_barrier: &Barrier,
    lockstep_failed_gen: &AtomicU64,
    lockstep_gen: &mut u64,
    stream: OnecatStream,
    pp_send_stream: Option<OnecatStream>,
) -> Result<()> {
    let needs_vision_lockstep = world_size > 1
        && runner.is_first_stage()
        && !input.is_pure_decode
        && !input.vision_inputs.is_empty();
    if !needs_vision_lockstep {
        return runner.prepare_step(sess, input, stream);
    }
    let drain_res = (|| -> Result<()> {
        if rank == 0
            && let Some(send_stream) = pp_send_stream
        {
            stream_sync(send_stream)?;
        }
        stream_sync(stream)?;
        Ok(())
    })();
    run_pp_lockstep_cuda_alloc(
        world_size,
        tp_barrier,
        lockstep_failed_gen,
        lockstep_gen,
        || {
            drain_res?;
            runner.prepare_step(sess, input, stream)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::run_pp_lockstep_cuda_alloc;
    use anyhow::bail;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn pp_lockstep_cuda_alloc_holds_fast_ranks_until_all_complete() {
        const WORLD: usize = 8;
        let barrier = Arc::new(Barrier::new(WORLD));
        let failed_gen = Arc::new(AtomicU64::new(0));
        let done_in_phase = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(WORLD);

        for rank in 0..WORLD {
            let b = Arc::clone(&barrier);
            let fg = Arc::clone(&failed_gen);
            let done = Arc::clone(&done_in_phase);
            handles.push(thread::spawn(move || {
                let mut step_gen = 0u64;
                run_pp_lockstep_cuda_alloc(WORLD, &b, &fg, &mut step_gen, || {
                    if rank != 5 {
                        thread::sleep(Duration::from_millis(20));
                    }
                    done.fetch_add(1, Ordering::Release);
                    Ok(())
                })
                .expect("lockstep ok");
                assert_eq!(done.load(Ordering::Acquire), WORLD);
            }));
        }
        for h in handles {
            h.join().expect("worker joined");
        }
    }

    #[test]
    fn pp_lockstep_cuda_alloc_propagates_single_rank_error_without_hanging() {
        const WORLD: usize = 4;
        let barrier = Arc::new(Barrier::new(WORLD));
        let failed_gen = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::with_capacity(WORLD);

        for rank in 0..WORLD {
            let b = Arc::clone(&barrier);
            let fg = Arc::clone(&failed_gen);
            handles.push(thread::spawn(move || {
                let mut step_gen = 0u64;
                let res: anyhow::Result<()> =
                    run_pp_lockstep_cuda_alloc(WORLD, &b, &fg, &mut step_gen, || {
                        if rank == 3 {
                            bail!("simulated rank-3 vision alloc failure");
                        }
                        Ok(())
                    });
                assert!(res.is_err(), "rank {rank} must observe peer failure");
            }));
        }
        for h in handles {
            h.join().expect("worker joined");
        }
    }
}
