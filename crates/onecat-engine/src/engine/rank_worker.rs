// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Single-Node GPU Rank Worker Loop, Step/MTP Execution, Embeddings & Sleep/Wake.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc as std_mpsc};

use anyhow::{Context, Result};
use onecat_models::blocks::step_io;
use onecat_models::{ForwardOutcome, StepCancelContext};
use onecat_ops::comm as ops_comm;
use onecat_ops::{Comm, DeviceMutPtr, OnecatStream, Session, SmPartition, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use tracing::{error, info};

use crate::request::TokenLogprobInfo;

use super::history_io;
use super::host_kv_slab::SharedHostKvRegistry;
use super::hostkv_fit::HostKvFitTable;
use super::rank_worker_init::{ActiveRankState, RankCtx, query_used_vram, rank_worker_init};
use super::sampler::sample_standard_step;
use super::types::{OverlapRankState, RankInitReport, StepDispatch, WorkerCmd, WorkerResult};

#[path = "rank_worker_aux.rs"]
mod rank_worker_aux;
use rank_worker_aux::{
    execute_hicache_evicts_lockstep, execute_hicache_prefetches_lockstep, execute_rank_embed_chunk,
    execute_rank_mtp_round, execute_state_l2_demotes_lockstep, execute_state_l2_promotes_lockstep,
    execute_state_slab_to_hicache_handoff_lockstep, prepare_step_lockstep,
    resolve_decode_graph_key, run_mtp_prefill_sync, sync_hostkv_bindings, sync_tiered_kv_lockstep,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn rank_worker_main(
    rank: usize,
    world_size: usize,
    sess: Session,
    comm: Option<Comm>,
    config: EngineConfig,
    model_cfg: ModelConfig,
    plan: SM70ExecutionPlan,
    graph_barrier: Arc<Barrier>,
    init_failed: Arc<AtomicBool>,
    spec_batch_limit: Arc<AtomicUsize>,
    graph_abort: Arc<AtomicBool>,
    mtp_graph_abort: Arc<AtomicBool>,
    lockstep_failed_gen: Arc<AtomicU64>,
    shared_host_kv: Arc<SharedHostKvRegistry>,
    hostkv_fit: Option<Arc<HostKvFitTable>>,
    init_tx: std_mpsc::Sender<Result<RankInitReport>>,
    cmd_rx: std_mpsc::Receiver<WorkerCmd>,
    done_tx: std_mpsc::Sender<Result<WorkerResult>>,
) {
    let ctx = RankCtx {
        rank,
        world_size,
        sess,
        comm,
        config,
        model_cfg,
        plan,
        graph_barrier,
        init_failed,
        spec_batch_limit,
        graph_abort,
        mtp_graph_abort,
        lockstep_failed_gen,
        shared_host_kv,
        hostkv_fit,
    };

    let (mut active, report) = match rank_worker_init(&ctx) {
        Ok((state, rep)) => (Some(state), rep),
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    if init_tx.send(Ok(report)).is_err() {
        return;
    }

    let primary_stream = ctx.sess.compute_stream();
    let mut main_restricted: Option<SmPartition> = None;
    let mut last_restricted = false;
    let mut rank_gpu_timer = super::telemetry::RankGpuTimer::default();
    let vocab_size = ctx.model_cfg.vocab_size as i32;

    let select_stream = |restricted: Option<&SmPartition>,
                         last_r: &mut bool,
                         want_restricted: bool|
     -> OnecatStream {
        let use_r = want_restricted && restricted.is_some();
        if use_r != *last_r {
            let prev = if *last_r {
                restricted.map_or(primary_stream, SmPartition::stream)
            } else {
                primary_stream
            };
            let _ = stream_sync(prev);
            *last_r = use_r;
        }
        if use_r {
            restricted.map_or(primary_stream, SmPartition::stream)
        } else {
            primary_stream
        }
    };

    let mut cmd_pacer = super::single_node_dispatch::WorkerCmdPacer::new(world_size > 1);
    while let Ok(cmd) = cmd_pacer.recv(&cmd_rx) {
        match cmd {
            WorkerCmd::Adapter(update) => {
                let stream = select_stream(main_restricted.as_ref(), &mut last_restricted, false);
                update.apply(
                    &ctx.sess,
                    active
                        .as_mut()
                        .map(|st| st.runner.as_mut() as &mut dyn onecat_models::ModelRunner),
                    stream,
                );
            }
            WorkerCmd::StartHostKv(config, reply) => {
                let result = active
                    .as_mut()
                    .context("host KV runner not loaded")
                    .and_then(|st| history_io::start(st.runner.as_mut(), &ctx.sess, config));
                let _ = reply.send(result);
            }
            WorkerCmd::HostKvTraffic(reply) => {
                let current = last_restricted;
                let stream = select_stream(main_restricted.as_ref(), &mut last_restricted, current);
                let snapshot = active
                    .as_ref()
                    .and_then(|st| st.runner.hostkv_device())
                    .ok_or_else(|| anyhow::anyhow!("host KV device unavailable"))
                    .and_then(|dev| dev.traffic(ctx.rank, stream));
                let _ = reply.send(snapshot);
            }
            WorkerCmd::History(cmd) => {
                // Every switch syncs the other Main stream, so the current one covers both.
                let current = last_restricted;
                let stream = select_stream(main_restricted.as_ref(), &mut last_restricted, current);
                let store = active.as_mut().and_then(|st| st.runner.hostkv_snapshot());
                cmd.run(&ctx.sess, store, stream);
            }
            WorkerCmd::CreatePrefillLane {
                lane_sess,
                max_chunk_tokens,
                reply_tx,
            } => {
                let res = match active.as_ref() {
                    Some(st) => {
                        let lane_stream = lane_sess.compute_stream();
                        st.runner
                            .create_prefill_lane_runner(&lane_sess, max_chunk_tokens, lane_stream)
                            .and_then(|opt| {
                                if opt.is_some() {
                                    stream_sync(lane_stream)?;
                                }
                                Ok(opt)
                            })
                    }
                    None => Err(anyhow::anyhow!("rank {} worker is sleeping", ctx.rank)),
                };
                let _ = reply_tx.send((lane_sess, res));
            }
            WorkerCmd::SetMainRestrictedPartition(part) => {
                if let Some(ref prev) = main_restricted {
                    let _ = prev.sync();
                }
                last_restricted = false;
                let floor = active.as_ref().map_or(0, |st| st.captured_sm_floor);
                main_restricted = super::rank_worker_init::validate_or_reject_restricted_partition(
                    ctx.rank, floor, part,
                );
            }
            WorkerCmd::DrainPrimary(slots) => {
                let res = rank_worker_aux::drain_before_lane(
                    primary_stream,
                    main_restricted.as_ref(),
                    active.as_mut(),
                    &slots,
                );
                if done_tx.send(res).is_err() {
                    break;
                }
            }
            WorkerCmd::HostKvLend(lending, changes) => {
                let res = rank_worker_aux::hostkv_lend(
                    primary_stream,
                    main_restricted.as_ref(),
                    active.as_mut(),
                    lending,
                    &changes,
                );
                if done_tx.send(res).is_err() {
                    break;
                }
            }
            WorkerCmd::SyncTieredKv {
                dirty_generations,
                overflow_active,
            } => {
                let res = (|| -> Result<WorkerResult> {
                    stream_sync(primary_stream)?;
                    if let Some(ref p) = main_restricted {
                        p.sync()?;
                    }
                    if let Some(st) = active.as_mut() {
                        sync_tiered_kv_lockstep(
                            &ctx,
                            st,
                            &dirty_generations,
                            overflow_active,
                            primary_stream,
                        )?;
                        stream_sync(primary_stream)?;
                    }
                    Ok(WorkerResult::Synced)
                })();
                if done_tx.send(res).is_err() {
                    break;
                }
            }
            WorkerCmd::Shutdown => {
                let stream = select_stream(main_restricted.as_ref(), &mut last_restricted, false);
                step_io::clear_active_decode_ring();
                if let Some(st) = active.as_mut() {
                    let _ = st.overlap.drain_streams(stream);
                    if let Some(ref hc) = st.hicache_host {
                        let _ = hc.sync_stream();
                    }
                    history_io::stop(st.runner.as_mut());
                } else {
                    let _ = stream_sync(stream);
                }
                if let Some(ref p) = main_restricted {
                    let _ = p.sync();
                }
                drop(main_restricted);
                break;
            }
            WorkerCmd::Sleep => {
                let stream = select_stream(main_restricted.as_ref(), &mut last_restricted, false);
                let before_used = query_used_vram(ctx.sess.device_id());
                step_io::clear_active_decode_ring();
                if let Some(st) = active.as_mut() {
                    let _ = st.overlap.drain_streams(stream);
                    if let Some(ref hc) = st.hicache_host {
                        let _ = hc.sync_stream();
                    }
                    history_io::stop(st.runner.as_mut());
                }
                if let Some(ref p) = main_restricted {
                    let _ = p.sync();
                }
                let _ = ctx.sess.sync();
                active = None;
                if ctx.rank == 0 {
                    ctx.shared_host_kv.clear();
                }
                let _ = ctx.sess.sync();
                ctx.graph_barrier.wait();
                let remaining_vram_bytes = query_used_vram(ctx.sess.device_id());
                let freed_vram_bytes = before_used.saturating_sub(remaining_vram_bytes);
                info!(
                    rank = ctx.rank,
                    freed_mb = format_args!("{:.1}", freed_vram_bytes as f64 / (1024.0 * 1024.0)),
                    remaining_mb =
                        format_args!("{:.1}", remaining_vram_bytes as f64 / (1024.0 * 1024.0)),
                    "rank worker entered sleep (GPU weights, KV cache & CUDA graphs released)"
                );
                let res = Ok(WorkerResult::Slept {
                    freed_vram_bytes,
                    remaining_vram_bytes,
                });
                if done_tx.send(res).is_err() {
                    break;
                }
            }
            WorkerCmd::Wake => {
                step_io::clear_active_decode_ring();
                active = None;
                if ctx.rank == 0 {
                    ctx.init_failed.store(false, Ordering::Release);
                    ctx.spec_batch_limit.store(usize::MAX, Ordering::Release);
                    ctx.graph_abort.store(false, Ordering::Release);
                    ctx.mtp_graph_abort.store(false, Ordering::Release);
                }
                ctx.graph_barrier.wait();
                let res = rank_worker_init(&ctx).map(|(state, rep)| {
                    if main_restricted.is_some() {
                        main_restricted =
                            super::rank_worker_init::validate_or_reject_restricted_partition(
                                ctx.rank,
                                state.captured_sm_floor,
                                main_restricted.take(),
                            );
                        if main_restricted.is_none() {
                            last_restricted = false;
                        }
                    }
                    active = Some(state);
                    WorkerResult::Woken(Box::new(rep))
                });
                if done_tx.send(res).is_err() {
                    break;
                }
            }
            WorkerCmd::Step(step) => {
                let stream = select_stream(
                    main_restricted.as_ref(),
                    &mut last_restricted,
                    step.use_restricted_stream,
                );
                let res = match active.as_mut() {
                    Some(st) => execute_rank_step(&ctx, st, &step, vocab_size, stream),
                    None => Err(anyhow::anyhow!("rank {} worker is sleeping", ctx.rank)),
                };
                if let Err(ref e) = res {
                    error!(rank = ctx.rank, error = %e, "rank worker step failed");
                }
                if send_worker_res(&ctx, &done_tx, res) {
                    break;
                }
            }
            WorkerCmd::ContinueLookahead {
                next_lookahead,
                batch_size,
            } => {
                let stream = select_stream(main_restricted.as_ref(), &mut last_restricted, false);
                let res = match active.as_mut() {
                    Some(st) => st.overlap.continue_lookahead(
                        (ctx.rank, ctx.world_size, ctx.model_cfg.family, batch_size),
                        ctx.comm.as_ref(),
                        st.runner.as_mut(),
                        &st.graph_cache,
                        &st.captured_decode_buckets,
                        next_lookahead,
                        stream,
                    ),
                    None => Err(anyhow::anyhow!("rank {} worker is sleeping", ctx.rank)),
                };
                if send_worker_res(&ctx, &done_tx, res) {
                    break;
                }
            }
            WorkerCmd::MtpRound(dispatch) => {
                let stream = select_stream(
                    main_restricted.as_ref(),
                    &mut last_restricted,
                    dispatch.use_restricted_stream,
                );
                let res = match active.as_mut() {
                    Some(st) => execute_rank_mtp_round(
                        &ctx,
                        st,
                        &dispatch,
                        vocab_size,
                        &mut rank_gpu_timer,
                        stream,
                    ),
                    None => Err(anyhow::anyhow!("rank {} worker is sleeping", ctx.rank)),
                };
                if let Err(ref e) = res {
                    error!(rank = ctx.rank, error = %e, "rank worker mtp round failed");
                }
                drop(dispatch);
                if send_worker_res(&ctx, &done_tx, res) {
                    break;
                }
            }
            WorkerCmd::MtpSync {
                input: sync_input,
                use_restricted_stream,
            } => {
                let stream = select_stream(
                    main_restricted.as_ref(),
                    &mut last_restricted,
                    use_restricted_stream,
                );
                let res = match active.as_mut() {
                    Some(st) => st
                        .runner
                        .execute_mtp_sync(
                            &ctx.sess,
                            ctx.comm.as_ref(),
                            &st.graph_cache,
                            &sync_input,
                            stream,
                        )
                        .map(|()| WorkerResult::Synced),
                    None => Err(anyhow::anyhow!("rank {} worker is sleeping", ctx.rank)),
                };
                if send_worker_res(&ctx, &done_tx, res) {
                    break;
                }
            }
            WorkerCmd::EmbedChunk(chunk) => {
                let stream = select_stream(main_restricted.as_ref(), &mut last_restricted, false);
                let res = match active.as_mut() {
                    Some(st) => execute_rank_embed_chunk(&ctx, st, &chunk, stream),
                    None => Err(anyhow::anyhow!("rank {} worker is sleeping", ctx.rank)),
                };
                if send_worker_res(&ctx, &done_tx, res) {
                    break;
                }
            }
        }
    }
}

fn send_worker_res(
    ctx: &RankCtx,
    tx: &std_mpsc::Sender<Result<WorkerResult>>,
    res: Result<WorkerResult>,
) -> bool {
    if let (Err(_), Some(c)) = (&res, ctx.comm.as_ref()) {
        let _ = onecat_ops::comm::abort(c);
    }
    tx.send(res).is_err()
}

fn execute_rank_step(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    step: &StepDispatch,
    vocab_size: i32,
    stream: OnecatStream,
) -> Result<WorkerResult> {
    if st.overlap.in_flight_slot.is_some() {
        st.overlap.drain_streams(stream)?;
    }
    execute_state_slab_to_hicache_handoff_lockstep(ctx, st, &step.hicache_evict_ops)?;
    execute_state_l2_demotes_lockstep(ctx, st, &step.state_l2_demote_ops, stream)?;
    sync_tiered_kv_lockstep(
        ctx,
        st,
        &step.dirty_kv_generations,
        step.kv_overflow_active,
        stream,
    )?;
    execute_hicache_evicts_lockstep(ctx, st, &step.hicache_evict_ops, stream)?;
    if !step.tail_saves.is_empty() {
        st.runner.save_state_tails(&step.tail_saves, stream)?;
    }
    if !step.released_gdn_slots.is_empty() {
        st.runner.release_gdn_slots(&step.released_gdn_slots);
    }
    execute_hicache_prefetches_lockstep(ctx, st, &step.hicache_prefetch_ops, stream)?;
    execute_state_l2_promotes_lockstep(ctx, st, &step.state_l2_promote_ops, stream)?;
    if !step.restore_gdn_copies.is_empty() {
        st.runner
            .restore_gdn_states(&step.restore_gdn_copies, stream)?;
    }
    sync_hostkv_bindings(st, &step.hostkv_bindings, stream)?;
    let allow_decode_graph = ctx
        .model_cfg
        .family
        .supports_decode_graph_with_rope_deltas()
        || step.input.rope_pos_deltas.is_empty();

    let replay_graph =
        resolve_decode_graph_key(ctx, st, allow_decode_graph, step.graph_bucket, stream)?;

    let skip_logits = !step.input.is_pure_decode && step.input.logit_token_indices.is_empty();

    match replay_graph {
        Some((bucket, graph_key)) => {
            st.runner
                .prepare_graph_replay(&ctx.sess, &step.input, bucket, stream)?;
            st.graph_cache.launch(graph_key, stream)?;
        }
        None => {
            prepare_step_lockstep(ctx, st, &step.input, stream)?;
            if let Some((src, dst, rows)) = step.split_save {
                st.runner
                    .plan_split_save([src, dst], rows, &step.input, stream)?;
            }
            let caps = ctx.model_cfg.family.capabilities();
            let runner_accepts_empty_logits = ctx.model_cfg.num_gdn_layers() > 0
                || caps.uses_physical_kv_positions
                || caps.supports_pipeline_parallel;
            let fallback_logit_indices: Vec<i32> = if skip_logits && !runner_accepts_empty_logits {
                step.input
                    .query_start_loc
                    .windows(2)
                    .map(|w| w[1].saturating_sub(1).max(0))
                    .collect()
            } else {
                Vec::new()
            };
            let logit_indices = if step.input.is_pure_decode {
                None
            } else if skip_logits && !runner_accepts_empty_logits {
                Some(fallback_logit_indices.as_slice())
            } else {
                Some(step.input.logit_token_indices.as_slice())
            };
            let cancel_ctx = step
                .cancel_gate
                .as_deref()
                .map(|gate| StepCancelContext::new(gate, ctx.rank, &st.overlap.cancel_events));
            match st.runner.forward_prepared_cancelable(
                &ctx.sess,
                ctx.comm.as_ref(),
                step.input.forward_dims(),
                logit_indices,
                cancel_ctx,
                stream,
            )? {
                ForwardOutcome::Completed(_) => {}
                ForwardOutcome::Aborted => {
                    stream_sync(stream)?;
                    return Ok(WorkerResult::Aborted);
                }
            }
        }
    };

    let b = step.input.num_seqs;
    let needs_mtp_prefill_sync = st.runner.has_mtp() && !step.input.is_pure_decode;
    // Like Lane, save native-MTP checkpoints only after prefill updates the draft QSA ring.
    let save_after_mtp = !step.save_gdn_copies.is_empty()
        && needs_mtp_prefill_sync
        && ctx
            .model_cfg
            .family
            .uses_shifted_mtp_prefix(st.runner.accel_profile());
    if !step.save_gdn_copies.is_empty() && !save_after_mtp {
        st.runner.save_gdn_states(&step.save_gdn_copies, stream)?;
    }

    if skip_logits {
        let dummy_tokens = vec![0i32; b as usize];
        if needs_mtp_prefill_sync {
            run_mtp_prefill_sync(ctx, st, step, &dummy_tokens, save_after_mtp, stream)?;
        }
        st.runner.prepare_ahead(&step.input, &step.next_tokens)?;
        stream_sync(stream)?;
        return Ok(WorkerResult::Tokens {
            tokens: if ctx.rank == 0 {
                dummy_tokens
            } else {
                Vec::new()
            },
            logprobs: None,
            lookahead_launched: false,
        });
    }

    if step.all_pure_greedy && step.token_masks.is_empty() && !needs_mtp_prefill_sync {
        let slot0 = st.overlap.active_slot;
        let dst0 = st.overlap.d_out_ring[slot0].as_mut_ptr() as *mut i32;
        st.runner
            .greedy_argmax_prepared(ctx.comm.as_ref(), b, dst0, stream)?;
        if let Some(la) = OverlapRankState::can_lookahead(
            ctx.model_cfg.family,
            &st.graph_cache,
            &st.captured_decode_buckets,
            step.lookahead,
        ) {
            OverlapRankState::broadcast_if_replicated(
                ctx.world_size,
                ctx.comm.as_ref(),
                st.runner.as_ref(),
                &st.overlap.d_out_ring[slot0],
                b,
                stream,
            )?;
            st.overlap
                .kick_async_d2h(slot0, b as usize, ctx.rank, stream)?;
            st.overlap.launch_lookahead(
                (ctx.rank, ctx.world_size, b, la),
                ctx.comm.as_ref(),
                st.runner.as_mut(),
                &st.graph_cache,
                (slot0, slot0 ^ 1),
                stream,
            )?;
            let tokens = st.overlap.wait_and_read(slot0, b as usize, ctx.rank)?;
            return Ok(WorkerResult::Tokens {
                tokens,
                logprobs: None,
                lookahead_launched: true,
            });
        }
        st.overlap
            .kick_async_d2h(slot0, b as usize, ctx.rank, stream)?;
        let tokens = st.overlap.wait_and_read(slot0, b as usize, ctx.rank)?;
        if ctx.rank != 0 {
            stream_sync(stream)?;
        }
        return Ok(WorkerResult::Tokens {
            tokens,
            logprobs: None,
            lookahead_launched: false,
        });
    }

    let mut step_logprobs: Option<Vec<Option<TokenLogprobInfo>>> = None;
    if step.all_pure_greedy && step.token_masks.is_empty() {
        st.runner.greedy_argmax_prepared(
            ctx.comm.as_ref(),
            b,
            st.sampler_bufs.d_out_tokens.as_mut_ptr() as *mut i32,
            stream,
        )?;
        if needs_mtp_prefill_sync {
            OverlapRankState::broadcast_if_replicated(
                ctx.world_size,
                ctx.comm.as_ref(),
                st.runner.as_ref(),
                &st.sampler_bufs.d_out_tokens,
                b,
                stream,
            )?;
        }
    } else {
        step_logprobs = sample_standard_step(
            &ctx.sess,
            ctx.rank,
            ctx.world_size,
            ctx.comm.as_ref(),
            st.runner.as_mut(),
            &st.sampler_bufs,
            &step.sampling,
            step.penalty_csr.as_deref(),
            &step.token_masks,
            &step.seeds,
            vocab_size,
            stream,
        )?;
        if needs_mtp_prefill_sync && ctx.world_size > 1 {
            let comm = ctx
                .comm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
            ops_comm::broadcast(
                comm,
                DeviceMutPtr::from_buf(&st.sampler_bufs.d_out_tokens),
                (b as usize) * 4,
                0,
                stream,
            )?;
        }
    }

    if ctx.rank == 0 || needs_mtp_prefill_sync {
        let mut host_tokens = vec![0i32; b as usize];
        st.sampler_bufs
            .d_out_tokens
            .copy_to_host_slice(&mut host_tokens, stream)?;
        stream_sync(stream)?;
        if needs_mtp_prefill_sync {
            run_mtp_prefill_sync(ctx, st, step, &host_tokens, save_after_mtp, stream)?;
            stream_sync(stream)?;
        }
        if ctx.rank == 0 {
            Ok(WorkerResult::Tokens {
                tokens: host_tokens,
                logprobs: step_logprobs,
                lookahead_launched: false,
            })
        } else {
            Ok(WorkerResult::Tokens {
                tokens: Vec::new(),
                logprobs: None,
                lookahead_launched: false,
            })
        }
    } else {
        stream_sync(stream)?;
        Ok(WorkerResult::Tokens {
            tokens: Vec::new(),
            logprobs: None,
            lookahead_launched: false,
        })
    }
}
