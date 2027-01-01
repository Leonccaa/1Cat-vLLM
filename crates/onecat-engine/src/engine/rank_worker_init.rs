// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Rank Worker Initialization, Barrier-Safe Lockstep Graph Capture & L2 HiCache DMA.

mod rank_worker_warmup;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use anyhow::{Result, bail};
use onecat_models::blocks::GraphBucketPolicy;
use onecat_models::{
    MTP_DRAFT_GRAPH_BASE, MTP_SAMPLED_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE,
    ModelRunner, build_model_runner, spec_graph_key, start_rank_sidecar_prefetch,
    tensors_freed_after_load, tensors_kept_once,
};
use onecat_ops::linear::load_gemm_code;
use onecat_ops::{
    Comm, GraphCache, OnecatStream, Session, device_free_vram, device_query, stream_sync,
};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::{info, warn};

use super::host_kv_slab::{RankHiCacheHost, SharedHostKvRegistry};
use super::host_state_slab::HostStateSlab;
use super::sampler::SamplerBuffers;
use super::types::{OverlapRankState, RankInitReport};

pub(super) const MTP_GRAPH_BUCKETS: [usize; 20] = [
    1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64,
];

/// Persistent per-rank CUDA session, NCCL comm, and synchronization primitives kept across Sleep/Wake.
pub(super) struct RankCtx {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) sess: Session,
    pub(super) comm: Option<Comm>,
    pub(super) config: EngineConfig,
    pub(super) model_cfg: ModelConfig,
    pub(super) plan: SM70ExecutionPlan,
    pub(super) graph_barrier: Arc<Barrier>,
    pub(super) init_failed: Arc<AtomicBool>,
    pub(super) spec_batch_limit: Arc<AtomicUsize>,
    pub(super) graph_abort: Arc<AtomicBool>,
    pub(super) mtp_graph_abort: Arc<AtomicBool>,
    pub(super) lockstep_failed_gen: Arc<AtomicU64>,
    pub(super) shared_host_kv: Arc<SharedHostKvRegistry>,
}

/// Per-rank active GPU resources dropped atomically on `WorkerCmd::Sleep` and rebuilt on `Wake`.
/// Field order ensures `GraphCache`, `OverlapRankState`, and `RankHiCacheHost` drop BEFORE
/// `SamplerBuffers` and `ModelRunner`.
pub(super) struct ActiveRankState {
    pub(super) graph_cache: GraphCache,
    pub(super) overlap: OverlapRankState,
    pub(super) hicache_host: Option<RankHiCacheHost>,
    pub(super) state_slab: Option<HostStateSlab>,
    pub(super) sampler_bufs: SamplerBuffers,
    pub(super) runner: Box<dyn ModelRunner>,
    pub(super) captured_decode_buckets: HashSet<usize>,
    pub(super) failed_decode_buckets: HashSet<usize>,
    pub(super) captured_overflow_decode_buckets: HashSet<usize>,
    pub(super) failed_overflow_decode_buckets: HashSet<usize>,
    pub(super) spec_capture_widths: Vec<usize>,
    pub(super) captured_mtp_tiers: HashSet<(usize, usize)>,
    pub(super) failed_mtp_tiers: HashSet<(usize, usize)>,
    pub(super) captured_overflow_mtp_tiers: HashSet<(usize, usize)>,
    pub(super) failed_overflow_mtp_tiers: HashSet<(usize, usize)>,
    pub(super) lockstep_gen: u64,
    /// Minimum SM count assumed when capturing decode/MTP CUDA Graphs on this rank
    /// (`0` = full-GPU graphs, incompatible with restricted Green Context replay).
    pub(super) captured_sm_floor: i32,
}

/// Returns `true` iff a complementary Green Context partition with `granted_sms`
/// satisfies the SM floor assumed when the rank's decode/MTP graphs were captured.
#[inline]
pub(super) fn validate_restricted_partition_sm_floor(
    captured_sm_floor: i32,
    granted_sms: i32,
) -> bool {
    captured_sm_floor > 0 && granted_sms >= captured_sm_floor
}

/// Validates a complementary Green Context partition against `captured_sm_floor`,
/// returning `Some(mp)` if safe for restricted graph replay or `None` otherwise.
pub(super) fn validate_or_reject_restricted_partition(
    rank: usize,
    captured_sm_floor: i32,
    part: Option<onecat_ops::SmPartition>,
) -> Option<onecat_ops::SmPartition> {
    let mp = part?;
    match mp.info() {
        Ok(info) if validate_restricted_partition_sm_floor(captured_sm_floor, info.granted_sms) => {
            info!(
                rank,
                captured_sm_floor,
                granted_sms = info.granted_sms,
                total_sms = info.total_sms,
                "validated Main Decode complementary Green Context partition against captured graph SM floor"
            );
            Some(mp)
        }
        Ok(info) => {
            let reason = if captured_sm_floor <= 0 {
                "graphs captured without restricted SM floor (ineligible for restricted replay)"
            } else {
                "granted_sms < captured_sm_floor"
            };
            warn!(
                rank,
                captured_sm_floor,
                granted_sms = info.granted_sms,
                total_sms = info.total_sms,
                reason,
                "rejecting restricted replay partition (keeping primary stream)"
            );
            None
        }
        Err(e) => {
            warn!(
                rank,
                captured_sm_floor,
                error = %e,
                "rejecting restricted replay partition: failed to query partition info (keeping primary stream)"
            );
            None
        }
    }
}

/// Resolves the sorted-descending discrete draft widths (`1..=max_k`) eligible for CUDA Graph
/// capture. Track A (`spec_dynamic == false`) captures ONLY `[max_k]`; Track B (`spec_dynamic ==
/// true`) captures every legal width advertised by `ModelRunner::spec_capture_widths()`.
pub(super) fn resolve_spec_capture_widths(
    max_k: usize,
    spec_dynamic: bool,
    runner_widths: Vec<usize>,
) -> Vec<usize> {
    if max_k == 0 {
        return Vec::new();
    }
    if !spec_dynamic {
        return vec![max_k];
    }
    let mut widths: Vec<usize> = runner_widths
        .into_iter()
        .filter(|&k| (1..=max_k).contains(&k))
        .collect();
    if widths.is_empty() {
        widths.push(max_k);
    }
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths.dedup();
    widths
}

pub(super) fn query_used_vram(device_id: i32) -> u64 {
    let total = device_query(device_id).map_or(0, |info| info.total_vram_bytes);
    total.saturating_sub(device_free_vram(device_id).unwrap_or(total))
}

/// Captures one decode bucket `bucket` in TP lockstep (warmup -> barrier -> capture -> barrier).
/// Every rank executes all barrier waits unconditionally even on warmup/capture error.
pub(super) fn capture_decode_bucket_lockstep(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    graph_key_bit: u64,
    strict_fail: bool,
    stream: OnecatStream,
) -> Result<bool> {
    let prep_res = (|| -> Result<onecat_models::GraphCaptureDims> {
        let dims = runner.prepare_graph_capture(&ctx.sess, bucket, stream)?;
        runner.forward_prepared(&ctx.sess, ctx.comm.as_ref(), dims, None, stream)?;
        stream_sync(stream)?;
        Ok(dims)
    })();
    if prep_res.is_err() {
        ctx.graph_abort.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();

    let cap_res = if !ctx.graph_abort.load(Ordering::Acquire)
        && let Ok(dims) = prep_res
    {
        let res = (|| -> Result<()> {
            graph_cache.begin_capture(stream)?;
            let fwd = runner.forward_prepared(&ctx.sess, ctx.comm.as_ref(), dims, None, stream);
            let end = graph_cache.end_capture((bucket as u64) | graph_key_bit, stream);
            fwd?;
            end?;
            Ok(())
        })();
        if res.is_err() {
            ctx.graph_abort.store(true, Ordering::Release);
        }
        res
    } else {
        prep_res.map(|_| ())
    };
    ctx.graph_barrier.wait();

    let aborted = ctx.graph_abort.load(Ordering::Acquire);
    if let Err(e) = cap_res {
        if strict_fail {
            bail!(
                "CUDA Graph capture failed for bucket B={bucket} on rank {}: {e}",
                ctx.rank
            );
        }
        warn!(rank = ctx.rank, bucket, error = %e, "CUDA Graph capture failed; using eager decode");
        return Ok(false);
    }
    if aborted {
        if strict_fail {
            bail!(
                "CUDA Graph capture aborted on peer rank for bucket B={bucket} (rank {})",
                ctx.rank
            );
        }
        return Ok(false);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn capture_mtp_phase(
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    graph_barrier: &Barrier,
    abort: &AtomicBool,
    graph_key: u64,
    stream: OnecatStream,
    prep: impl FnOnce(&mut dyn ModelRunner) -> Result<()>,
    fwd: impl FnOnce(&mut dyn ModelRunner) -> Result<()>,
) -> Result<()> {
    let prep_res = if !abort.load(Ordering::Acquire) {
        let res = prep(runner);
        if res.is_err() {
            abort.store(true, Ordering::Release);
        }
        res
    } else {
        Ok(())
    };
    graph_barrier.wait();

    let cap_res = if !abort.load(Ordering::Acquire) {
        let res = (|| -> Result<()> {
            graph_cache.begin_capture(stream)?;
            let f = fwd(runner);
            let e = graph_cache.end_capture(graph_key, stream);
            f?;
            e?;
            Ok(())
        })();
        if res.is_err() {
            abort.store(true, Ordering::Release);
        }
        res
    } else {
        prep_res
    };
    graph_barrier.wait();
    cap_res
}

/// Captures one MTP Draft + Verify + Sync `(bucket, k)` tier in TP lockstep.
/// Every rank executes all barrier waits unconditionally so an error never deadlocks peers.
#[allow(clippy::too_many_arguments)]
pub(super) fn capture_mtp_bucket_lockstep(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    b: usize,
    k: usize,
    max_k: usize,
    graph_key_bit: u64,
    strict_fail: bool,
    stream: OnecatStream,
) -> Result<bool> {
    let (sess, comm) = (&ctx.sess, ctx.comm.as_ref());
    let (bar, abort) = (&ctx.graph_barrier, &ctx.mtp_graph_abort);
    runner.set_mtp_capture_width(k);
    let draft_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k) | graph_key_bit,
        stream,
        |r| {
            r.prepare_mtp_draft_capture(sess, b, stream)?;
            r.forward_mtp_draft_prepared(sess, comm, b, stream)?;
            Ok(stream_sync(stream)?)
        },
        |r| r.forward_mtp_draft_prepared(sess, comm, b, stream),
    );
    let sampled_res = if runner.has_sampled_mtp_draft(b) {
        capture_mtp_phase(
            runner,
            graph_cache,
            bar,
            abort,
            spec_graph_key(MTP_SAMPLED_DRAFT_GRAPH_BASE, b, k, max_k) | graph_key_bit,
            stream,
            |r| {
                r.prepare_mtp_draft_capture(sess, b, stream)?;
                r.forward_sampled_mtp_draft_prepared(sess, comm, b, stream)?;
                Ok(stream_sync(stream)?)
            },
            |r| r.forward_sampled_mtp_draft_prepared(sess, comm, b, stream),
        )
    } else {
        Ok(())
    };
    let verify_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k) | graph_key_bit,
        stream,
        |r| {
            r.prepare_mtp_verify_capture(sess, b, stream)?;
            r.forward_mtp_verify_prepared(sess, comm, b, stream)?;
            Ok(stream_sync(stream)?)
        },
        |r| r.forward_mtp_verify_prepared(sess, comm, b, stream),
    );
    let sync_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_SYNC_GRAPH_BASE, b, k, max_k) | graph_key_bit,
        stream,
        |r| {
            r.prepare_mtp_sync_capture(sess, b, stream)?;
            r.forward_mtp_sync_prepared(sess, comm, b, stream)?;
            Ok(stream_sync(stream)?)
        },
        |r| r.forward_mtp_sync_prepared(sess, comm, b, stream),
    );
    runner.set_mtp_capture_width(max_k);

    let aborted = ctx.mtp_graph_abort.load(Ordering::Acquire);
    ctx.graph_barrier.wait();
    if ctx.rank == 0 {
        ctx.mtp_graph_abort.store(false, Ordering::Release);
    }
    ctx.graph_barrier.wait();

    if let Err(e) = draft_res.and(sampled_res).and(verify_res).and(sync_res) {
        if strict_fail {
            bail!(
                "MTP CUDA Graph capture failed for B={b} k={k} on rank {}: {e}",
                ctx.rank
            );
        }
        warn!(
            rank = ctx.rank,
            bucket = b,
            k,
            error = %e,
            "MTP CUDA Graph capture failed for tier; skipping tier"
        );
        return Ok(false);
    }
    if aborted {
        if strict_fail {
            bail!(
                "MTP CUDA Graph capture aborted on peer rank for B={b} k={k} (rank {})",
                ctx.rank
            );
        }
        return Ok(false);
    }
    Ok(true)
}

/// Barrier-safe rank initialization & eager CUDA Graph capture shared by boot and `Wake`.
/// If any rank fails during weight load or buffer allocation, it sets `ctx.init_failed` and
/// still participates in the post-init barrier so peer ranks abort cleanly without deadlocking.
pub(super) fn rank_worker_init(ctx: &RankCtx) -> Result<(ActiveRankState, RankInitReport)> {
    let init_res = (|| -> Result<_> {
        ctx.sess.bind_thread()?;
        // After a sleep the group is still the same, but all buffers are new.
        if let Some(ref comm) = ctx.comm {
            onecat_ops::comm::forget_buffers(comm)?;
        }
        load_gemm_code(&ctx.sess, ctx.sess.compute_stream())?;

        // Start optional rank-local sidecar page-cache warm-up BEFORE WeightArena loading
        // so large host sidecar warm-up overlaps 100% with parallel `.1cw` H2D load.
        start_rank_sidecar_prefetch(
            &ctx.model_cfg,
            &ctx.config.pack_dir,
            ctx.rank,
            ctx.plan.host_kv.total_host_ram_bytes,
        );

        let load_opts = LoadOptions {
            loader_threads: ctx.config.loader_threads,
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024,
            repack_qpn2: ctx.config.repack_qpn2_on_load,
            strict_plan: ctx.config.strict_plan,
            releasable: tensors_freed_after_load(&ctx.model_cfg),
            shareable: tensors_kept_once(&ctx.model_cfg),
        };

        let arena = WeightArena::load_rank(
            &ctx.sess,
            ctx.comm.as_ref(),
            &ctx.config.pack_dir,
            ctx.rank,
            ctx.world_size,
            &load_opts,
        )?;
        let timings = arena.timings.clone();

        let mut rank_plan = ctx.plan.clone();
        let free_after_load = device_free_vram(ctx.sess.device_id())?;
        rank_plan.vram = ctx
            .plan
            .vram
            .for_loaded_rank(
                arena.manifest.arena_bytes,
                free_after_load,
                ctx.plan.block_size,
            )
            .with_freed_weights(arena.freed as u64, ctx.plan.block_size);
        let mut runner =
            build_model_runner(&ctx.sess, arena, &ctx.model_cfg, &rank_plan, ctx.rank)?;
        // Different ranks may downsize the draft batch differently. Capture exactly the same
        // set of graphs on every rank or a larger rank can deadlock at its next barrier.
        ctx.spec_batch_limit.fetch_min(
            if runner.has_mtp() {
                runner.mtp_max_batch()
            } else {
                0
            },
            Ordering::AcqRel,
        );
        let graph_cache = GraphCache::new(&ctx.sess)?;

        let stream = ctx.sess.compute_stream();
        let max_batch = ctx
            .plan
            .graph_buckets
            .iter()
            .copied()
            .max()
            .unwrap_or(ctx.plan.max_concurrency)
            .max(ctx.plan.max_concurrency)
            .max(1);
        let max_rows =
            max_batch.max(runner.mtp_max_batch().max(16) * (runner.mtp_steps().max(7) + 1));
        let overlap = OverlapRankState::alloc(&ctx.sess, max_batch, stream)?;
        let hicache_host = RankHiCacheHost::alloc(ctx, runner.as_mut(), stream)?;
        // Agree on prefill splits and checkpoint capacity before graph capture.
        if ctx.plan.host_kv.active_sparse_enabled() {
            ctx.shared_host_kv.register_capacity(
                runner.l1_hot_kv_blocks(),
                runner.usable_kv_blocks(),
                hicache_host.as_ref().map_or(0, |h| h.max_gdn_host_bufs),
            );
        }
        let state_slab = HostStateSlab::alloc(
            &ctx.sess,
            ctx.rank,
            &ctx.plan,
            &ctx.model_cfg,
            runner.as_mut(),
            stream,
            hicache_host
                .as_ref()
                .and_then(|h| h.stripes.as_ref().map(|s| s.pool.clone())),
        )?;
        let sampler_bufs = SamplerBuffers::alloc(
            &ctx.sess,
            ctx.rank,
            ctx.world_size,
            max_batch,
            max_rows,
            ctx.model_cfg.vocab_size,
            stream,
        )?;
        Ok((
            timings,
            runner,
            graph_cache,
            overlap,
            hicache_host,
            state_slab,
            sampler_bufs,
            max_batch,
        ))
    })();

    if init_res.is_err() {
        ctx.init_failed.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();

    if ctx.init_failed.load(Ordering::Acquire) {
        return match init_res {
            Err(e) => Err(e),
            Ok(_) => bail!(
                "peer rank failed during initialization; aborting rank {} cleanly",
                ctx.rank
            ),
        };
    }

    let (
        timings,
        mut runner,
        graph_cache,
        overlap,
        mut hicache_host,
        state_slab,
        sampler_bufs,
        max_batch,
    ) = init_res?;
    // The state slab retains its segment layout even if spill is disabled below.
    let ram_rows = hicache_host.as_ref().map_or(0, RankHiCacheHost::ram_rows);
    let mut usable_kv_blocks = runner.usable_kv_blocks();
    if ctx.plan.host_kv.active_sparse_enabled() {
        let (hot, usable, spill) = ctx
            .shared_host_kv
            .rank_limits(runner.l1_hot_kv_blocks(), usable_kv_blocks);
        runner.limit_tiered_prefill(hot);
        if spill == 0 && runner.gdn_host_bytes_per_slot() > 0 {
            hicache_host = None;
        } else if let Some(hc) = &mut hicache_host {
            hc.max_gdn_host_bufs = spill;
        }
        if usable < usable_kv_blocks {
            warn!(
                rank = ctx.rank,
                usable, "a peer kept GPU-only KV; limiting capacity to hot blocks"
            );
            // Resident-only peers use a different slot layout. Report zero so
            // neither startup nor wake enables a mixed-layout prefix slab.
            hicache_host = None;
            usable_kv_blocks = usable;
        }
    }
    let stream = ctx.sess.compute_stream();
    // When Same-GPU Mini-PD is enabled, captured decode graphs replay on the complementary
    // Green Context (`decode_reserved_sms`). Advertise that SM cap before capture so every
    // cooperative-barrier kernel (QSA CoopMerge, NVLink fused collectives) sizes its grid
    // to stay 100% co-resident and deadlock-free on the complementary partition.
    let exec_sm_cap = if ctx.plan.prefill_lane.enabled {
        ctx.plan.prefill_lane.decode_reserved_sms()
    } else {
        0
    };
    ctx.sess.set_exec_sm_cap(exec_sm_cap)?;
    rank_worker_warmup::warmup(ctx, runner.as_mut(), stream)?;

    // 1. Priority Eager capture ONLY [1, 2, 4] at boot; larger buckets capture lazily on first use.
    let before_graph = query_used_vram(ctx.sess.device_id());
    let t_graph = Instant::now();
    let mut captured_buckets = Vec::new();
    let mut captured_decode_buckets = HashSet::new();
    let mut failed_decode_buckets = HashSet::new();
    let eager_decode = GraphBucketPolicy::priority_eager_with_lazy(max_batch)
        .select_eager_buckets(&ctx.plan.graph_buckets);
    if ctx.plan.enable_cudagraph {
        for bucket in eager_decode {
            let ok = capture_decode_bucket_lockstep(
                ctx,
                runner.as_mut(),
                &graph_cache,
                bucket,
                0,
                ctx.config.strict_plan,
                stream,
            )?;
            if !ok {
                failed_decode_buckets.insert(bucket);
                break;
            }
            captured_buckets.push(bucket);
            captured_decode_buckets.insert(bucket);
        }
    }
    let lazy_buckets = if ctx.plan.enable_cudagraph && !ctx.graph_abort.load(Ordering::Acquire) {
        ctx.plan.graph_buckets.clone()
    } else {
        captured_buckets.clone()
    };

    // 2. Priority Eager multi-K MTP capture for [1, 2, 4] at boot; larger buckets capture lazily.
    let mut mtp_captured_buckets = Vec::new();
    let mut captured_mtp_tiers = HashSet::new();
    let mut failed_mtp_tiers = HashSet::new();
    let mut captured_spec_ks: Vec<(usize, Vec<usize>)> = Vec::new();
    let mtp_max_b = ctx.spec_batch_limit.load(Ordering::Acquire);
    let max_k = runner.mtp_steps();
    let spec_capture_widths = if runner.has_mtp() {
        resolve_spec_capture_widths(max_k, ctx.plan.spec_dynamic, runner.spec_capture_widths())
    } else {
        Vec::new()
    };
    let all_mtp: Vec<usize> = MTP_GRAPH_BUCKETS
        .into_iter()
        .filter(|&b| b <= mtp_max_b)
        .collect();
    let mut mtp_aborted = false;
    let plan_mtp = ctx.plan.enable_cudagraph && runner.has_mtp();
    let replay_mtp = plan_mtp && runner.can_replay_mtp_graphs(ctx.comm.as_ref());
    if plan_mtp && !spec_capture_widths.is_empty() {
        // Keep the scheduler's draft widths even when the runner always executes eagerly.
        let eager_mtp = if replay_mtp {
            GraphBucketPolicy::priority_eager_with_lazy(mtp_max_b).select_eager_buckets(&all_mtp)
        } else {
            Vec::new()
        };
        let widths_for = |r: &dyn ModelRunner, b: usize| {
            let ws = r.spec_capture_widths_for_bucket(b);
            resolve_spec_capture_widths(max_k, ctx.plan.spec_dynamic, ws)
        };
        for &bucket in &eager_mtp {
            let b_widths = widths_for(runner.as_ref(), bucket);
            let primary_k = b_widths.first().copied().unwrap_or(max_k);
            let mut ok_ks = Vec::with_capacity(b_widths.len());
            for &k in &b_widths {
                let ok = capture_mtp_bucket_lockstep(
                    ctx,
                    runner.as_mut(),
                    &graph_cache,
                    bucket,
                    k,
                    max_k,
                    0,
                    ctx.config.strict_plan,
                    stream,
                )?;
                if ok {
                    captured_mtp_tiers.insert((bucket, k));
                    ok_ks.push(k);
                } else {
                    failed_mtp_tiers.insert((bucket, k));
                    if k == primary_k {
                        mtp_aborted = true;
                        break;
                    }
                }
            }
            if mtp_aborted {
                break;
            }
            if !ok_ks.is_empty() {
                if ok_ks.contains(&primary_k) {
                    mtp_captured_buckets.push(bucket);
                }
                captured_spec_ks.push((bucket, ok_ks));
            }
        }
        runner.set_mtp_capture_width(max_k);
        if !mtp_aborted {
            for &bucket in &all_mtp {
                if !eager_mtp.contains(&bucket) {
                    let lazy_ks = widths_for(runner.as_ref(), bucket);
                    if !lazy_ks.is_empty() {
                        captured_spec_ks.push((bucket, lazy_ks));
                    }
                }
            }
        }
    }
    let mtp_lazy_buckets = if replay_mtp && !mtp_aborted {
        all_mtp
    } else {
        mtp_captured_buckets.clone()
    };

    let graph_s = t_graph.elapsed().as_secs_f64();
    let total_vram_bytes = device_query(ctx.sess.device_id())?.total_vram_bytes;
    let free_after_graph = device_free_vram(ctx.sess.device_id())?;
    let used = total_vram_bytes.saturating_sub(free_after_graph);
    info!(
        rank = ctx.rank,
        usable_blocks = runner.usable_kv_blocks(),
        graph_growth_bytes = used.saturating_sub(before_graph),
        free_bytes = free_after_graph,
        spec_batch_limit = mtp_max_b,
        "measured resident capacity after eager graph capture"
    );
    let report = RankInitReport {
        accel: runner.accel_profile().cloned(),
        rank: ctx.rank,
        timings,
        graph_s,
        captured_buckets,
        lazy_buckets,
        mtp_steps: runner.mtp_steps(),
        mtp_max_batch: mtp_max_b,
        mtp_captured_buckets,
        mtp_lazy_buckets,
        captured_spec_ks,
        free_after_capture: free_after_graph,
        usable_kv_blocks,
        l1_hot_kv_blocks: runner.l1_hot_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_gdn_prefix_slots: runner.num_gdn_prefix_slots(),
        gdn_prefix_slot_start: runner.gdn_prefix_slot_start(),
        graph_max_kv_len: runner.graph_max_kv_len(),
        kv_host_bytes_per_block: hicache_host
            .as_ref()
            .and_then(|h| h.stripes.as_ref())
            .map_or_else(|| runner.kv_host_bytes_per_block(), |s| s.charge()),
        ram_rows,
        hicache_snapshot_slots: hicache_host.as_ref().map_or(0, |h| h.max_gdn_host_bufs),
        prefix_hicache_bytes_per_rank: hicache_host.as_ref().map_or(0, |h| h.budget_bytes),
        l2_state_slots: state_slab.as_ref().map_or(0, HostStateSlab::max_slots),
        max_rows_after_saved_state: runner.max_rows_after_saved_state(),
        supports_decode_frontier_checkpoints: runner.supports_decode_frontier_checkpoints(),
        supports_embeddings: runner.supports_embeddings(),
        has_vision_tower: runner.has_vision_tower(),
    };
    let state = ActiveRankState {
        graph_cache,
        overlap,
        hicache_host,
        state_slab,
        sampler_bufs,
        runner,
        captured_decode_buckets,
        failed_decode_buckets,
        captured_overflow_decode_buckets: HashSet::new(),
        failed_overflow_decode_buckets: HashSet::new(),
        spec_capture_widths,
        captured_mtp_tiers,
        failed_mtp_tiers,
        captured_overflow_mtp_tiers: HashSet::new(),
        failed_overflow_mtp_tiers: HashSet::new(),
        lockstep_gen: 0,
        captured_sm_floor: exec_sm_cap,
    };
    Ok((state, report))
}

#[cfg(test)]
mod tests {
    use super::{
        MTP_GRAPH_BUCKETS, resolve_spec_capture_widths, validate_restricted_partition_sm_floor,
    };

    /// A round of 3 streams used to replay the recording for 4, one of 5 that for 6. A place
    /// without a stream costs as much time as one with a stream.
    #[test]
    fn a_round_of_up_to_eight_streams_is_not_padded_and_a_larger_one_by_a_quarter_at_most() {
        for n in 1..=64usize {
            let b = MTP_GRAPH_BUCKETS.into_iter().find(|&b| b >= n).unwrap();
            assert!(
                if n <= 8 { b == n } else { 4 * b <= 5 * n },
                "{n} streams run as {b}"
            );
        }
    }

    #[test]
    fn restricted_partition_replay_enforces_captured_sm_floor() {
        // Full-GPU graphs (floor=0) must never replay on a restricted Green Context.
        assert!(!validate_restricted_partition_sm_floor(0, 28));
        assert!(!validate_restricted_partition_sm_floor(0, 64));
        // Smaller-than-planned partition must be rejected.
        assert!(!validate_restricted_partition_sm_floor(28, 24));
        assert!(!validate_restricted_partition_sm_floor(28, 0));
        // Exact or larger partition is safe for replay.
        assert!(validate_restricted_partition_sm_floor(28, 28));
        assert!(validate_restricted_partition_sm_floor(28, 32));
        assert!(validate_restricted_partition_sm_floor(64, 64));
    }

    #[test]
    fn resolve_spec_capture_widths_respects_track_a_and_sanitizes_track_b() {
        let f = resolve_spec_capture_widths;
        assert!(f(0, true, vec![7, 3, 1]).is_empty());
        assert_eq!(f(7, false, vec![7, 3, 1]), [7]);
        assert_eq!(f(7, true, vec![1, 7, 3, 3, 0, 9]), [7, 3, 1]);
        assert_eq!(f(4, true, vec![]), [4]);
    }
}
