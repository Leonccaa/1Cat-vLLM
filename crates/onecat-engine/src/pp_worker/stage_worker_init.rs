// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Stage Rank Initialization, Weight Loading & CUDA Graph Capture.

use std::path::PathBuf;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use onecat_models::{PipelineStage, PipelineStageConfig, StageBuilder};
use onecat_ops::linear::load_gemm_code;
use onecat_ops::{Comm, GraphCache, Session, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, LoadTimings, WeightArena};
use tracing::{info, warn};

use crate::engine::host_state_slab::HostStateSlab;

use super::RankCacheEvictor;
use super::adaptive_verify::{engram_pre_graph_key, verify_capture_shapes, verify_graph_key};
use super::stage_spec_access::{has_draft, max_verify_k, require_speculator};
use super::stage_transport::StageTransport;
use super::stage_worker::{PinnedI32Buf, StageRankInit, StageSamplerBufs};
use super::wire::{StageReadyReport, VERIFY_BATCH_BUCKETS};

/// Resolves a DSpark5 sidecar pack directory, accepting flat (`dir/rank0.1cw`) as well as
/// nested `stage0/` (`dir/stage0/rank0.1cw`) and paired `dsv41_dspark/` layouts (#2016).
pub(super) fn resolve_dspark_candidate(dir: &std::path::Path) -> Option<PathBuf> {
    [
        dir.to_path_buf(),
        dir.join("stage0"),
        dir.join("dsv41_dspark"),
    ]
    .into_iter()
    .find(|cand| cand.join("rank0.1cw").is_file())
}

pub(super) fn locate_dspark_dir(pack_dir: &std::path::Path) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = explicit {
        if let Some(resolved) = resolve_dspark_candidate(&dir) {
            if resolved != dir {
                info!(
                    configured = %dir.display(),
                    resolved = %resolved.display(),
                    "auto-resolved nested DSpark5 sidecar layout"
                );
            }
            return Some(resolved);
        }
        warn!(
            dir = %dir.display(),
            checked_flat = %dir.join("rank0.1cw").display(),
            checked_stage0 = %dir.join("stage0").join("rank0.1cw").display(),
            checked_sidecar = %dir.join("dsv41_dspark").join("rank0.1cw").display(),
            "ONECAT_DSPARK_DIR contains no rank0.1cw (checked root, stage0/, and dsv41_dspark/); \
             pack standalone with `onecat pack --model <dspark_src> --embed-from <main_model> --out <dspark_out> --tp <N>` \
             or point ONECAT_DSPARK_DIR at the packed directory — falling back to relative DSpark paths"
        );
    }
    let mut dirs = vec![pack_dir.join("dspark"), pack_dir.join("dsv41_dspark")];
    if let Some(parent) = pack_dir.parent() {
        dirs.push(parent.join("dspark"));
        dirs.push(parent.join("dsv41_dspark"));
    }
    dirs.into_iter().find_map(|d| resolve_dspark_candidate(&d))
}

/// Clears the abort flag of a stage's init for its next part. A rank that was quick to leave the
/// last part must not take the flag back before the others have read it: they would go on with that
/// part and wait in its barrier for ever.
pub(super) fn reset_graph_abort(graph_abort: &AtomicBool, ranks: &Barrier) {
    ranks.wait();
    graph_abort.store(false, Ordering::Release);
    ranks.wait();
}

/// Loads one rank's weights and builds its stage runner with `build`; returns the runner and the
/// load timings.
#[allow(clippy::too_many_arguments)]
fn load_stage_runner<R: PipelineStage>(
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    world_size: usize,
    build: StageBuilder<R>,
) -> Result<(R, LoadTimings)> {
    let load_opts = LoadOptions {
        loader_threads: config.loader_threads,
        ring_slots: 4,
        chunk_bytes: 16 * 1024 * 1024,
        repack_qpn2: config.repack_qpn2_on_load,
        strict_plan: config.strict_plan,
        releasable: |_| false,
        shareable: |_| false,
    };
    let _evictor = RankCacheEvictor::maybe_start(&config.pack_dir, rank, world_size);
    let arena = WeightArena::load_rank(
        sess,
        tp_comm,
        &config.pack_dir,
        rank,
        world_size,
        &load_opts,
    )?;
    drop(_evictor);
    let timings = arena.timings.clone();

    let stage = PipelineStageConfig {
        dcp_comm,
        pp_stage: config.pp_stage(),
        pp_size: config.pp_size(),
    };
    let runner = build(sess, arena, model_cfg, plan, rank, stage)?;
    Ok((runner, timings))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_rank_init<R: PipelineStage>(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    config: &EngineConfig,
    dspark_dir: Option<&std::path::Path>,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    tp_barrier: &Barrier,
    graph_abort: &AtomicBool,
    build_runner: StageBuilder<R>,
) -> Result<(
    R,
    GraphCache,
    StageSamplerBufs,
    Option<HostStateSlab>,
    StageTransport,
    StageRankInit,
)> {
    let prep_res = (|| -> Result<(R, LoadTimings, StageTransport, onecat_ops::OnecatStream)> {
        sess.bind_thread()?;
        load_gemm_code(sess, sess.compute_stream())?;
        let (mut runner, timings) = load_stage_runner(
            sess,
            tp_comm,
            dcp_comm,
            config,
            model_cfg,
            plan,
            rank,
            world_size,
            build_runner,
        )?;
        // The handover transfer stays outside the stage forward so the forward can run inside CUDA Graphs.
        let transport = StageTransport::new(
            sess,
            &runner,
            pp_send_comm,
            rank,
            world_size,
            config.pp_stage(),
            config.pp_size(),
        )?;

        let stream = sess.compute_stream();
        // Pre-warm NVLink P2P-LL handles, preload fused LL AR+mHC module, & pin Direct-P2P MLA
        // peer pointers in lockstep BEFORE any DSpark or stage graph capture (prevents CUDA 12
        // lazy module loading deadlock under concurrent cross-GPU spin-wait).
        runner.warmup_comm(sess, tp_comm, stream)?;
        if runner.is_last_stage() {
            super::stage_step_spec::preinit_sparse_state_tls(
                sess,
                world_size,
                model_cfg.vocab_size,
            )?;
        }
        Ok((runner, timings, transport, stream))
    })();
    if prep_res.is_err() {
        graph_abort.store(true, Ordering::Release);
        if let Some(c) = tp_comm {
            let _ = onecat_ops::comm::abort(c);
        }
    }
    tp_barrier.wait();
    if graph_abort.load(Ordering::Acquire) {
        return Err(prep_res
            .err()
            .unwrap_or_else(|| anyhow::anyhow!("peer TP rank failed during PP stage init")));
    }
    let (mut runner, timings, transport, stream) = prep_res?;

    let enable_dspark_cfg = config.mtp_steps > 0;
    let dspark_loaded = if let Some(dspark_dir) = dspark_dir
        && let Some(spec) = runner.speculator()
    {
        match spec.load_draft(sess, tp_comm, dspark_dir, config.loader_threads) {
            Ok(loaded) => Ok(loaded),
            Err(e) => {
                graph_abort.store(true, Ordering::Release);
                if let Some(c) = tp_comm {
                    let _ = onecat_ops::comm::abort(c);
                }
                Err(e)
            }
        }
    } else {
        Ok(false)
    };
    // Lockstep barrier across all local TP ranks AFTER every rank finishes `cudaHostAlloc` /
    // `PinnedBuf` allocations inside `load_draft` and BEFORE any rank launches an NVLink P2P
    // spin-wait kernel during `capture_draft_graphs`.
    tp_barrier.wait();
    if graph_abort.load(Ordering::Acquire) {
        return Err(dspark_loaded
            .err()
            .unwrap_or_else(|| anyhow::anyhow!("peer TP rank failed during DSpark5 load")));
    }
    if let (Some(dspark_dir), true) = (dspark_dir, dspark_loaded?) {
        let draft_buckets = require_speculator(&mut runner)?.capture_draft_graphs(
            sess,
            tp_comm,
            &VERIFY_BATCH_BUCKETS,
            Some(tp_barrier),
            stream,
        )?;
        if rank == 0 {
            info!(
                pp_stage = config.pp_stage(),
                dir = %dspark_dir.display(),
                draft_buckets = ?draft_buckets,
                "DSpark5 speculative drafter ready on final PP stage"
            );
        }
    }
    tp_barrier.wait();

    let verify_k_cap = max_verify_k(&runner);
    let sampler_res = (|| -> Result<(GraphCache, StageSamplerBufs)> {
        let graph_cache = GraphCache::new(sess)?;
        let max_batch = plan
            .graph_buckets
            .iter()
            .copied()
            .max()
            .unwrap_or(plan.max_concurrency)
            .max(plan.max_concurrency)
            .max(1);
        let max_out_tokens = (max_batch * verify_k_cap).max(64);
        let sampler_bufs = StageSamplerBufs {
            d_out_tokens: sess.alloc_zeroed(max_out_tokens * 4, stream)?,
            h_out_tokens: PinnedI32Buf::new_zeroed(max_out_tokens)?,
        };
        Ok((graph_cache, sampler_bufs))
    })();
    if sampler_res.is_err() {
        graph_abort.store(true, Ordering::Release);
        if let Some(c) = tp_comm {
            let _ = onecat_ops::comm::abort(c);
        }
    }
    // Lockstep barrier AFTER `PinnedI32Buf::new_zeroed` (`cudaHostAlloc`) and BEFORE
    // launching NVLink P2P spin-wait kernels in main stage graph capture.
    tp_barrier.wait();
    if graph_abort.load(Ordering::Acquire) {
        return Err(sampler_res
            .err()
            .unwrap_or_else(|| anyhow::anyhow!("peer TP rank failed allocating sampler buffers")));
    }
    let (graph_cache, sampler_bufs) = sampler_res?;

    // Capture local stage decode CUDA Graphs in lockstep across local TP4 GPUs.
    let split_layer = runner.graph_split_layer();
    let local_layers = runner.stage_layers().len();
    let t_graph = Instant::now();
    let mut captured_buckets = Vec::new();
    let is_pd_prefill = plan.scheduler.pd_role == onecat_plan::PdRole::Prefill;
    if plan.enable_cudagraph && !is_pd_prefill && !plan.graph_buckets.is_empty() {
        for &bucket in &plan.graph_buckets {
            let dims = runner.prepare_graph_capture(sess, bucket, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = bucket as u64;
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_layer {
                    graph_cache.begin_capture(stream)?;
                    let r1 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        0..split_li,
                        true,
                        false,
                        stream,
                    );
                    let e1 = graph_cache.end_capture(engram_pre_graph_key(gkey), stream);
                    r1?;
                    e1?;
                    graph_cache.begin_capture(stream)?;
                    let r2 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        split_li..local_layers,
                        false,
                        true,
                        stream,
                    );
                    let e2 = graph_cache.end_capture(gkey, stream);
                    r2?;
                    e2?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    let r = runner.forward_prepared(sess, tp_comm, dims, None, stream);
                    let e = graph_cache.end_capture(gkey, stream);
                    r?;
                    e?;
                }
                Ok(())
            })();
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage(),
                    rank,
                    bucket,
                    error = %e,
                    "CUDA Graph capture failed on PP stage; falling back to eager for remaining buckets"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_buckets.push(bucket);
        }
    }

    // Capture DSpark5 verify CUDA Graphs across all Track A Fixed-K (vk=6) and Track B #1690
    // adaptive shapes (`C=1,2,4,8,16`, micro-batch sizes `1,2,4,8`) in lockstep across all stages.
    let mut captured_verify_buckets = Vec::new();
    let mut captured_verify_shapes = Vec::new();
    if plan.enable_cudagraph && !is_pd_prefill && enable_dspark_cfg {
        // Checked once before the lockstep barriers: every rank of the stage fails the same way
        // here, none is left waiting on a barrier that another rank never reaches.
        require_speculator(&mut runner)?;
        reset_graph_abort(graph_abort, tp_barrier);
        for &(vb, vk) in &verify_capture_shapes(config.spec_dynamic) {
            if vb > require_speculator(&mut runner)?.verify_max_batch() {
                continue;
            }
            let dims =
                require_speculator(&mut runner)?.prepare_verify_capture(sess, vb, vk, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = verify_graph_key(vb, vk);
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_layer {
                    graph_cache.begin_capture(stream)?;
                    let r1 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        0..split_li,
                        true,
                        false,
                        stream,
                    );
                    let e1 = graph_cache.end_capture(engram_pre_graph_key(gkey), stream);
                    r1?;
                    e1?;
                    graph_cache.begin_capture(stream)?;
                    let r2 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        split_li..local_layers,
                        false,
                        true,
                        stream,
                    );
                    let e2 = graph_cache.end_capture(gkey, stream);
                    r2?;
                    e2?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    let r = runner.forward_prepared(sess, tp_comm, dims, None, stream);
                    let e = graph_cache.end_capture(gkey, stream);
                    r?;
                    e?;
                }
                Ok(())
            })();
            require_speculator(&mut runner)?.end_verify_capture();
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage(),
                    rank,
                    verify_batch = vb,
                    verify_k = vk,
                    error = %e,
                    "DSpark5 verify CUDA Graph capture failed; using eager verify"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_verify_shapes.push((vb, vk));
            if vk == verify_k_cap {
                captured_verify_buckets.push(vb);
            }
        }
    }
    let graph_s = t_graph.elapsed().as_secs_f64();

    let recv_ring_info = if rank == 0 && !runner.is_first_stage() {
        Some(transport.recv_ring_info(&runner))
    } else {
        None
    };

    let pd_kv_view = if plan.scheduler.pd_role.is_disaggregated() {
        Some(runner.pd_stage_kv_view()?)
    } else {
        None
    };

    // Synchronize all local TP ranks before and after startup L2 slab pre-pinning so no rank
    // starts inference P2P spin-wait kernels while a peer is still inside `cudaHostAlloc`.
    tp_barrier.wait();
    if rank == 0 {
        graph_abort.store(false, Ordering::Release);
    }
    tp_barrier.wait();
    let state_slab_res =
        HostStateSlab::alloc_prepinned(sess, rank, plan, model_cfg, &mut runner, stream);
    if state_slab_res.is_err() {
        graph_abort.store(true, Ordering::Release);
        if let Some(c) = tp_comm {
            let _ = onecat_ops::comm::abort(c);
        }
    }
    tp_barrier.wait();
    if graph_abort.load(Ordering::Acquire) {
        return Err(state_slab_res.err().unwrap_or_else(|| {
            anyhow::anyhow!("peer TP rank failed allocating PP L2 HostStateSlab")
        }));
    }
    let state_slab = state_slab_res?;
    let l2_state_slots = state_slab.as_ref().map_or(0, HostStateSlab::max_slots);

    let report = StageRankInit {
        rank,
        timings,
        graph_s,
        captured_buckets,
        captured_verify_buckets,
        captured_verify_shapes,
        has_dspark: has_draft(&runner),
        has_vision_tower: runner.has_vision_tower(),
        usable_kv_blocks: runner.usable_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_prefix_slots: runner.num_gdn_prefix_slots(),
        l2_state_slots,
        graph_max_kv_len: runner.graph_max_kv_len(),
        recv_ring_info,
        pd_kv_view,
    };
    Ok((
        runner,
        graph_cache,
        sampler_bufs,
        state_slab,
        transport,
        report,
    ))
}

/// Aggregates per-rank [`StageRankInit`] reports into a single stage-level [`StageReadyReport`].
pub(super) fn build_stage_ready_report(
    reports: &[StageRankInit],
    max_concurrency: usize,
    boot_s: f64,
) -> StageReadyReport {
    StageReadyReport {
        usable_kv_blocks: reports
            .iter()
            .map(|r| r.usable_kv_blocks)
            .min()
            .unwrap_or(16),
        usable_gdn_slots: reports
            .iter()
            .map(|r| r.usable_gdn_slots)
            .min()
            .unwrap_or(max_concurrency),
        num_prefix_slots: reports
            .iter()
            .map(|r| r.num_prefix_slots)
            .min()
            .unwrap_or(0),
        l2_state_slots: reports.iter().map(|r| r.l2_state_slots).min().unwrap_or(0),
        graph_max_kv_len: reports
            .iter()
            .map(|r| r.graph_max_kv_len)
            .min()
            .unwrap_or(16384),
        captured_buckets: reports[0].captured_buckets.clone(),
        captured_verify_buckets: reports[0].captured_verify_buckets.clone(),
        captured_verify_shapes: reports[0].captured_verify_shapes.clone(),
        has_dspark: reports.iter().all(|r| r.has_dspark),
        boot_s,
        pread_h2d_s: reports
            .iter()
            .map(|r| r.timings.pread_h2d_s)
            .fold(0.0, f64::max),
        broadcast_s: reports
            .iter()
            .map(|r| r.timings.broadcast_s)
            .fold(0.0, f64::max),
        repack_s: reports
            .iter()
            .map(|r| r.timings.repack_s)
            .fold(0.0, f64::max),
        graph_s: reports.iter().map(|r| r.graph_s).fold(0.0, f64::max),
        total_file_bytes: reports.iter().map(|r| r.timings.file_bytes_read).sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_dspark_candidate;

    #[test]
    fn resolve_dspark_candidate_accepts_flat_stage0_and_sidecar_layouts() {
        let base =
            std::env::temp_dir().join(format!("onecat_dspark_resolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let stage0 = base.join("nested").join("stage0");
        std::fs::create_dir_all(&stage0).expect("mkdir stage0");
        std::fs::write(stage0.join("rank0.1cw"), b"ok").expect("write rank0");
        assert_eq!(
            resolve_dspark_candidate(&base.join("nested")).as_deref(),
            Some(stage0.as_path())
        );

        let sidecar = base.join("paired").join("dsv41_dspark");
        std::fs::create_dir_all(&sidecar).expect("mkdir sidecar");
        std::fs::write(sidecar.join("rank0.1cw"), b"ok").expect("write rank0");
        assert_eq!(
            resolve_dspark_candidate(&base.join("paired")).as_deref(),
            Some(sidecar.as_path())
        );

        let flat = base.join("flat");
        std::fs::create_dir_all(&flat).expect("mkdir flat");
        std::fs::write(flat.join("rank0.1cw"), b"ok").expect("write rank0");
        assert_eq!(
            resolve_dspark_candidate(&flat).as_deref(),
            Some(flat.as_path())
        );

        assert!(resolve_dspark_candidate(&base.join("missing")).is_none());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_rank_that_reads_the_abort_flag_late_still_sees_it() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};
        use std::time::Duration;

        let ranks = Arc::new(Barrier::new(2));
        let failed = Arc::new(AtomicBool::new(true));
        let seen = [0, 1].map(|rank| {
            let (ranks, failed) = (Arc::clone(&ranks), Arc::clone(&failed));
            std::thread::spawn(move || {
                // The second rank is still on its way to the flag when the first one is done.
                if rank == 1 {
                    std::thread::sleep(Duration::from_millis(100));
                }
                let seen = failed.load(Ordering::Acquire);
                super::reset_graph_abort(&failed, &ranks);
                seen
            })
        });
        for rank in seen {
            assert!(
                rank.join().unwrap(),
                "a rank missed the failure of the last part"
            );
        }
        assert!(!failed.load(Ordering::Acquire));
    }
}
