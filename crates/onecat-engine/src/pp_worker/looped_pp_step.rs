// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Looped PP4 Stage Init, CUDA Graph Capture & Step Execution.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use anyhow::Result;
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};
use onecat_models::{
    GraphCaptureDims, LOOPED_PP_PASS_B_GRAPH_BIT, LoopedExecEnv, LoopedPpConfig, LoopedPpPass,
    LoopedPpStage, MTP_DRAFT_GRAPH_BASE, init_looped_pp_stage, spec_graph_key,
    visit_pipeline_stage,
};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DevicePtr, GraphCache, OnecatStream, Session, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, LoadTimings, WeightArena};
use tracing::{info, warn};

use crate::engine::host_state_slab::HostStateSlab;

use super::RankCacheEvictor;
use super::adaptive_verify::{verify_capture_shapes, verify_graph_key};
use super::ib_gate::PpIbSendGateShared;
use super::ib_ring::PpIbRecvShared;
use super::looped_pp_async::LoopedRecvPlanBus;
use super::stage_dispatch::{InitTraitStage, TraitStageStep};
use super::stage_step_pack::filter_output_slot_tokens;
use super::stage_step_spec::{
    preinit_sparse_state_tls, record_output_tokens_tls, run_standard_sample,
};
use super::stage_worker::{
    PinnedI32Buf, StageAsyncState, StageRankInit, StageRankReply, StageSamplerBufs,
};
use super::stage_worker_init::reset_graph_abort;
use super::wire::{PpStepWire, PpWireFrame, StageStepReply};

pub(super) enum PpStageRunner {
    Stage(Box<dyn TraitStageStep>),
    LoopedPp(Box<dyn LoopedPpStage>),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn init_pp_stage_runner(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    pp_loop_comm: Option<Comm>,
    config: &EngineConfig,
    dspark_dir: Option<&std::path::Path>,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    tp_barrier: &Barrier,
    graph_abort: &AtomicBool,
) -> Result<(
    PpStageRunner,
    GraphCache,
    StageSamplerBufs,
    Option<HostStateSlab>,
    StageRankInit,
)> {
    if model_cfg.family.uses_looped_pp() {
        looped_stage_rank_init(
            rank,
            world_size,
            sess,
            tp_comm,
            dcp_comm,
            pp_send_comm,
            pp_loop_comm,
            config,
            model_cfg,
            plan,
            tp_barrier,
            graph_abort,
        )
        .map(|(r, gc, sb, rep)| (PpStageRunner::LoopedPp(r), gc, sb, None, rep))
    } else {
        visit_pipeline_stage(
            model_cfg,
            InitTraitStage {
                rank,
                world_size,
                sess,
                tp_comm,
                dcp_comm,
                pp_send_comm,
                config,
                dspark_dir,
                model_cfg,
                plan,
                tp_barrier,
                graph_abort,
            },
        )?
        .map(|(r, gc, sb, slab, rep)| (PpStageRunner::Stage(r), gc, sb, slab, rep))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_pp_stage_runner_step(
    runner: &mut PpStageRunner,
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    graph_cache: &GraphCache,
    sb: &mut StageSamplerBufs,
    state_slab: &mut Option<HostStateSlab>,
    async_state: &mut StageAsyncState,
    tp_barrier: &Barrier,
    recv_ok: &AtomicBool,
    lockstep_failed_gen: &AtomicU64,
    lockstep_gen: &mut u64,
    step_seq: u64,
    async_recv_gen: Option<u64>,
    ib_recv_shared: Option<&PpIbRecvShared>,
    ib_send_gate: Option<&PpIbSendGateShared>,
    looped_recv_bus: Option<&LoopedRecvPlanBus>,
    frame: &Arc<PpWireFrame>,
    vocab_size: i32,
    stream: OnecatStream,
    raw_send_stream: Option<OnecatStream>,
    raw_loop_stream: Option<OnecatStream>,
) -> Result<StageRankReply> {
    match runner {
        PpStageRunner::Stage(r) => r.execute_step(
            rank,
            world_size,
            sess,
            tp_comm,
            graph_cache,
            sb,
            state_slab,
            async_state,
            tp_barrier,
            recv_ok,
            lockstep_failed_gen,
            lockstep_gen,
            step_seq,
            async_recv_gen,
            ib_recv_shared,
            ib_send_gate,
            frame,
            vocab_size,
            stream,
            raw_send_stream,
        ),
        PpStageRunner::LoopedPp(r) => super::looped_pp_exec::execute_looped_pp_rank_step(
            rank,
            world_size,
            sess,
            tp_comm,
            r.as_mut(),
            graph_cache,
            sb,
            async_state,
            tp_barrier,
            recv_ok,
            step_seq,
            ib_recv_shared,
            looped_recv_bus,
            frame,
            vocab_size,
            stream,
            raw_send_stream,
            raw_loop_stream,
        ),
    }
}

#[inline]
fn stage_passes(pp_stage: usize) -> (LoopedPpPass, Option<LoopedPpPass>) {
    match pp_stage {
        0 => (LoopedPpPass::Stage0, None),
        1 => (LoopedPpPass::Stage1PassA, Some(LoopedPpPass::Stage1PassB)),
        2 => (LoopedPpPass::Stage2PassA, Some(LoopedPpPass::Stage2PassB)),
        _ => (LoopedPpPass::Stage3, None),
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_looped_passes(
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut dyn LoopedPpStage,
    graph_cache: &GraphCache,
    dims: GraphCaptureDims,
    gkey: u64,
    tp_barrier: &Barrier,
    stream: OnecatStream,
) -> Result<()> {
    let env = LoopedExecEnv {
        sess,
        tp_comm,
        stream,
    };
    let (pass_a, pass_b) = stage_passes(runner.stage_info().pp_stage);
    runner.forward_pass(env, pass_a, dims, None)?;
    if let Some(pb) = pass_b {
        runner.forward_pass(env, pb, dims, None)?;
    }
    stream_sync(stream)?;
    tp_barrier.wait();

    graph_cache.begin_capture(stream)?;
    let ra = runner.forward_pass(env, pass_a, dims, None);
    let ea = graph_cache.end_capture(gkey, stream);
    ra?;
    ea?;

    if let Some(pb) = pass_b {
        graph_cache.begin_capture(stream)?;
        let rb = runner.forward_pass(env, pb, dims, None);
        let eb = graph_cache.end_capture(gkey | LOOPED_PP_PASS_B_GRAPH_BIT, stream);
        rb?;
        eb?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn looped_stage_rank_init(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    pp_loop_comm: Option<Comm>,
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    tp_barrier: &Barrier,
    graph_abort: &AtomicBool,
) -> Result<(
    Box<dyn LoopedPpStage>,
    GraphCache,
    StageSamplerBufs,
    StageRankInit,
)> {
    let prep_res = (|| -> Result<(Box<dyn LoopedPpStage>, LoadTimings, OnecatStream)> {
        sess.bind_thread()?;
        onecat_ops::linear::load_gemm_code(sess, sess.compute_stream())?;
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

        let pp_loop_peer = if config.pp_stage() == 2 { 1 } else { 0 };
        let pp_cfg = LoopedPpConfig {
            pp_recv_comm: None,
            pp_send_comm,
            pp_loop_comm,
            dcp_comm,
            pp_recv_peer: 0,
            pp_send_peer: 1,
            pp_loop_peer,
            pp_stage: config.pp_stage(),
            pp_size: config.pp_size(),
        };
        let mut runner = init_looped_pp_stage(sess, arena, model_cfg, plan, rank, Some(pp_cfg))?;

        let stream = sess.compute_stream();
        runner.warmup_comm(sess, tp_comm, stream)?;
        if runner.stage_info().is_last_stage {
            preinit_sparse_state_tls(sess, world_size, model_cfg.vocab_size)?;
        }
        Ok((runner, timings, stream))
    })();
    if prep_res.is_err() {
        graph_abort.store(true, Ordering::Release);
        if let Some(c) = tp_comm {
            let _ = onecat_ops::comm::abort(c);
        }
    }
    tp_barrier.wait();
    if graph_abort.load(Ordering::Acquire) {
        return Err(prep_res.err().unwrap_or_else(|| {
            anyhow::anyhow!("peer TP rank failed during looped PP stage init")
        }));
    }
    let (mut runner, timings, stream) = prep_res?;

    let graph_cache = GraphCache::new(sess)?;
    let max_batch = plan
        .graph_buckets
        .iter()
        .copied()
        .max()
        .unwrap_or(plan.max_concurrency)
        .max(plan.max_concurrency)
        .max(1);
    let max_out_tokens = (max_batch * DSPARK_VERIFY_K).max(64);
    let sampler_bufs = StageSamplerBufs {
        d_out_tokens: sess.alloc_zeroed(max_out_tokens * 4, stream)?,
        h_out_tokens: PinnedI32Buf::new_zeroed(max_out_tokens)?,
    };

    let t_graph = Instant::now();
    let mut captured_buckets = Vec::new();
    let is_pd_prefill = plan.scheduler.pd_role == onecat_plan::PdRole::Prefill;
    if plan.enable_cudagraph && !is_pd_prefill && !plan.graph_buckets.is_empty() {
        for &bucket in &plan.graph_buckets {
            let dims = runner.prepare_graph_capture(sess, bucket, stream)?;
            let cap_res = capture_looped_passes(
                sess,
                tp_comm,
                runner.as_mut(),
                &graph_cache,
                dims,
                bucket as u64,
                tp_barrier,
                stream,
            );
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();
            if let Err(ref e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage(),
                    rank,
                    bucket,
                    error = %e,
                    "looped PP decode CUDA Graph capture failed; falling back to eager"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_buckets.push(bucket);
        }
    }

    let mut captured_verify_buckets = Vec::new();
    let mut captured_verify_shapes = Vec::new();
    if plan.enable_cudagraph && !is_pd_prefill && config.mtp_steps > 0 {
        reset_graph_abort(graph_abort, tp_barrier);
        for &(vb, vk) in &verify_capture_shapes(config.spec_dynamic) {
            if vb > runner.stage_info().max_batch_cap {
                continue;
            }
            let env = LoopedExecEnv {
                sess,
                tp_comm,
                stream,
            };
            let dims = runner.prepare_verify_capture(env, vb, vk)?;
            let gkey = verify_graph_key(vb, vk);
            let cap_res = capture_looped_passes(
                sess,
                tp_comm,
                runner.as_mut(),
                &graph_cache,
                dims,
                gkey,
                tp_barrier,
                stream,
            );
            runner.set_spec_aux_capture(false);
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();
            if let Err(ref e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage(),
                    rank,
                    verify_batch = vb,
                    verify_k = vk,
                    error = %e,
                    "looped PP verify CUDA Graph capture failed; using eager verify"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_verify_shapes.push((vb, vk));
            if vk == DSPARK_VERIFY_K {
                captured_verify_buckets.push(vb);
            }
        }
        // Final stage: capture ALL `vb <= 4` speculative draft shapes across active `dk = 5, 3, 2`
        // FIRST, then `vb > 4` shapes (treating high-vb OOM as non-fatal in strict TP lockstep!).
        if runner.has_mtp() {
            let max_k = runner.mtp_steps();
            let df_capture_shapes = order_spec_draft_capture_shapes(&captured_verify_shapes);
            let mut df_buckets = Vec::new();
            let mut captured_df_shapes: Vec<(usize, usize)> = Vec::new();
            let mut failed_df_min_vk: HashMap<usize, usize> = HashMap::new();
            for &(vb, vk) in &df_capture_shapes {
                let dk = vk.saturating_sub(1).clamp(1, max_k);
                let dkey = spec_graph_key(MTP_DRAFT_GRAPH_BASE, vb, dk, max_k);
                if vb > runner.mtp_max_batch()
                    || failed_df_min_vk
                        .get(&vb)
                        .is_some_and(|&min_vk| vk >= min_vk)
                    || captured_df_shapes.contains(&(vb, dk))
                {
                    continue;
                }
                tp_barrier.wait();
                graph_abort.store(false, Ordering::Release);
                tp_barrier.wait();
                let env = LoopedExecEnv {
                    sess,
                    tp_comm,
                    stream,
                };
                let warm_res = (|| -> Result<()> {
                    runner.prepare_spec_draft_capture(vb, dk, stream)?;
                    runner.forward_spec_draft(env, vb, dk)?;
                    stream_sync(stream)?;
                    Ok(())
                })();
                if warm_res.is_err() {
                    graph_abort.store(true, Ordering::Release);
                }
                tp_barrier.wait();
                let warm_failed = graph_abort.load(Ordering::Acquire);
                let cap_res = if warm_failed {
                    warm_res
                } else {
                    let r = (|| -> Result<()> {
                        graph_cache.begin_capture(stream)?;
                        let fr = runner.forward_spec_draft(env, vb, dk);
                        let er = graph_cache.end_capture(dkey, stream);
                        fr?;
                        er?;
                        Ok(())
                    })();
                    if r.is_err() {
                        graph_abort.store(true, Ordering::Release);
                    }
                    r
                };
                tp_barrier.wait();
                let any_err = graph_abort.load(Ordering::Acquire);
                if let Err(ref e) = cap_res {
                    warn!(
                        pp_stage = config.pp_stage(),
                        rank,
                        vb,
                        dk,
                        error = %e,
                        "looped PP final-stage spec draft CUDA Graph capture failed; using eager"
                    );
                }
                if any_err {
                    if vb > 4 {
                        failed_df_min_vk
                            .entry(vb)
                            .and_modify(|min_vk| *min_vk = (*min_vk).min(vk))
                            .or_insert(vk);
                        if !warm_failed {
                            tp_barrier.wait();
                            graph_abort.store(false, Ordering::Release);
                            tp_barrier.wait();
                            if cap_res.is_ok() {
                                graph_abort.store(true, Ordering::Release);
                            }
                            tp_barrier.wait();
                            if graph_abort.load(Ordering::Acquire) {
                                df_buckets.retain(|&b| b != vb);
                            }
                        }
                        continue;
                    }
                    break;
                }
                captured_df_shapes.push((vb, dk));
                if !df_buckets.contains(&vb) {
                    df_buckets.push(vb);
                }
            }
            runner.set_spec_draft_graph_buckets(df_buckets);
        }
    }
    let graph_s = t_graph.elapsed().as_secs_f64();

    let stage_info = runner.stage_info();
    let recv_ring_info = if rank == 0 && !stage_info.is_first_stage {
        let (ring_ptrs, full_ptr, slot_bytes) = runner.pp_recv_ring_ptrs();
        Some((
            ring_ptrs,
            full_ptr,
            slot_bytes,
            stage_info.recv_bytes_per_token,
        ))
    } else {
        None
    };

    if rank == 0 {
        info!(
            pp_stage = config.pp_stage(),
            has_spec_drafter = runner.has_mtp(),
            buckets = ?captured_buckets,
            verify_shapes = ?captured_verify_shapes,
            graph_s = format!("{graph_s:.3}"),
            "looped PP stage ready"
        );
    }

    let report = StageRankInit {
        rank,
        timings,
        graph_s,
        captured_buckets,
        captured_verify_buckets,
        captured_verify_shapes,
        has_dspark: runner.has_mtp(),
        has_vision_tower: false,
        usable_kv_blocks: runner.usable_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_prefix_slots: runner.num_gdn_prefix_slots(),
        l2_state_slots: 0,
        graph_max_kv_len: runner.graph_max_kv_len(),
        recv_ring_info,
        pd_kv_view: None,
    };
    Ok((runner, graph_cache, sampler_bufs, report))
}

/// Orders final-stage speculative draft capture shapes so ALL `vb <= 4` shapes across active draft
/// lengths (`dk = 5, 3, 2`, i.e. `vk = 6, 4, 3`) capture FIRST, and for `vb > 4` smaller active
/// widths (`(8, 4)`, `(16, 3)`) capture ahead of larger `vk = 5, 6` shapes that may OOM.
fn order_spec_draft_capture_shapes(shapes: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut ordered = shapes.to_vec();
    ordered.sort_by_key(|&(vb, vk)| {
        if vb <= 4 {
            let vk_prio: usize = match vk {
                6 => 0,
                4 => 1,
                3 => 2,
                5 => 3,
                2 => 4,
                _ => 5,
            };
            (0u8, vk_prio, vb, vk)
        } else {
            let vk_prio: usize = match (vb >= 16, vk) {
                (true, 3) | (false, 4) => 0,
                (true, 2) | (false, 3) => 1,
                (true, 4) | (false, 2) => 2,
                (_, 5) => 3,
                (_, 6) => 4,
                _ => 5,
            };
            (1u8, vb, vk_prio, vk)
        }
    });
    ordered
}

/// Finishes Stage-3 non-verify sampling (standard decode or prefill with speculative seed draft).
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_looped_stage3_standard(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    graph_cache: &GraphCache,
    tp_barrier: &Barrier,
    runner: &mut dyn LoopedPpStage,
    sb: &mut StageSamplerBufs,
    async_state: &mut StageAsyncState,
    step: &PpStepWire,
    is_prefill_dspark: bool,
    vocab_size: i32,
    stream: OnecatStream,
) -> Result<StageRankReply> {
    let b = step.input.num_seqs as usize;
    let need_all = is_prefill_dspark && runner.has_mtp();
    let logprobs = if step.is_pure_greedy() && !step.requests_logprobs() && !step.has_penalties() {
        runner.greedy_argmax_prepared(
            tp_comm,
            step.input.num_seqs,
            sb.d_out_tokens.as_mut_ptr().cast::<i32>(),
            stream,
        )?;
        ops_mem::memcpy_d2h_slice_async(
            &mut sb.h_out_tokens.as_mut_slice()[..b],
            DevicePtr::from_buf(&sb.d_out_tokens),
            stream,
        )?;
        stream_sync(stream)?;
        async_state.prep_pending = false;
        Vec::new()
    } else {
        let lps = run_standard_sample(
            rank,
            world_size,
            sess,
            tp_comm,
            tp_barrier,
            runner.as_model_runner_mut(),
            sb,
            step,
            vocab_size,
            need_all,
            stream,
        )?;
        ops_mem::memcpy_d2h_slice_async(
            &mut sb.h_out_tokens.as_mut_slice()[..b],
            DevicePtr::from_buf(&sb.d_out_tokens),
            stream,
        )?;
        stream_sync(stream)?;
        async_state.prep_pending = false;
        lps
    };
    let tokens = sb.h_out_tokens.as_slice()[..b].to_vec();
    if step.has_penalties() {
        let (out_slots, out_tokens) = filter_output_slot_tokens(step, &tokens);
        if !out_slots.is_empty() {
            record_output_tokens_tls(&out_slots, &out_tokens);
        }
    }

    if is_prefill_dspark && runner.has_mtp() {
        let env = LoopedExecEnv {
            sess,
            tp_comm,
            stream,
        };
        let drafts = runner.commit_spec_prefill_and_draft(
            env,
            graph_cache,
            &step.input,
            Some(&tokens),
            DSPARK_BLOCK_SIZE,
        )?;
        if rank != 0 {
            async_state.prep_pending = true;
        }
        Ok(StageRankReply::Ready(if rank == 0 {
            StageStepReply::PrefillDspark {
                tokens,
                drafts,
                logprobs,
            }
        } else {
            StageStepReply::Empty
        }))
    } else {
        Ok(StageRankReply::Ready(if rank == 0 {
            StageStepReply::Standard { tokens, logprobs }
        } else {
            StageStepReply::Empty
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_draft_capture_order_prioritizes_small_vb_active_dk() {
        let raw = vec![
            (1, 6),
            (2, 6),
            (4, 6),
            (5, 6),
            (8, 6),
            (8, 4),
            (16, 6),
            (16, 3),
            (1, 5),
            (2, 4),
            (4, 3),
            (6, 4),
            (8, 3),
        ];
        let ordered = order_spec_draft_capture_shapes(&raw);
        let first_high = ordered
            .iter()
            .position(|&(vb, _)| vb > 4)
            .unwrap_or(ordered.len());
        assert_eq!(first_high, 6);
        assert_eq!(&ordered[..5], &[(1, 6), (2, 6), (4, 6), (2, 4), (4, 3)]);
        assert_eq!(ordered[5], (1, 5));
        assert_eq!(ordered[6], (5, 6));
        let pos = |shape: (usize, usize)| ordered.iter().position(|&s| s == shape);
        assert!(matches!((pos((8, 4)), pos((8, 6))), (Some(a), Some(b)) if a < b));
        assert!(matches!((pos((8, 3)), pos((8, 6))), (Some(a), Some(b)) if a < b));
        assert!(matches!((pos((16, 3)), pos((16, 6))), (Some(a), Some(b)) if a < b));
    }
}
