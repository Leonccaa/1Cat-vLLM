// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Looped PP4 Interleaved & Async-IB Step Execution.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier};

use anyhow::{Result, bail};
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;
use onecat_models::{
    LOOPED_PP_PASS_B_GRAPH_BIT, LoopedExecEnv, LoopedPpPass, LoopedPpStage, LoopedSpecVerifyCommit,
};
use onecat_ops::{Comm, GraphCache, OnecatStream, Session, stream_sync};

use super::adaptive_verify::{resolve_step_graph_and_xfer, verify_graph_key};
use super::ib_ring::PpIbRecvShared;
use super::looped_pp_async::{
    LoopedForwardRecvTicket, LoopedRecvPlanBus, LoopedStepRecvPlan, PreparedLoopedStep,
    finish_loop_recv, prefetch_loop_recv_async, prepare_pass_b_alt, recv_forward_via_worker,
    resolve_looped_verify_greedy, resolve_prepared_looped_step, send_forward_async,
    send_loop_async,
};
use super::looped_pp_step::finish_looped_stage3_standard;
use super::stage_step_pack::forward_logit_indices;
use super::stage_step_spec::{
    record_prompt_tokens_tls, reset_sparse_slots_tls, run_verify6_sparse_rejection,
    seed_penalty_slots_tls,
};
use super::stage_worker::{StageAsyncState, StageRankReply, StageSamplerBufs};
use super::wire::{
    PpWireFrame, PrefixControlDelta, STEP_LOOP_OP_BOTH, STEP_LOOP_OP_FLUSH_B,
    STEP_LOOP_OP_INTERLEAVE, STEP_LOOP_OP_MASK, STEP_LOOP_OP_PASS_A_ONLY, StageStepReply,
};
use super::wire_ext::refuse_state_tier;

struct LoopedExecCtx<'a> {
    rank: usize,
    world_size: usize,
    sess: &'a Session,
    tp_comm: Option<&'a Comm>,
    graph_cache: &'a GraphCache,
    tp_barrier: &'a Barrier,
    recv_ok: &'a AtomicBool,
    ib_recv_shared: Option<&'a PpIbRecvShared>,
    vocab_size: i32,
    stream: OnecatStream,
    pp_send_stream: Option<OnecatStream>,
    pp_loop_stream: Option<OnecatStream>,
}

impl<'a> LoopedExecCtx<'a> {
    #[inline]
    fn env(&self) -> LoopedExecEnv<'a> {
        LoopedExecEnv {
            sess: self.sess,
            tp_comm: self.tp_comm,
            stream: self.stream,
        }
    }
}

fn apply_frame_maintenance(
    ctx: &LoopedExecCtx<'_>,
    runner: &mut dyn LoopedPpStage,
    async_state: &mut StageAsyncState,
    frame: &PpWireFrame,
) -> Result<()> {
    refuse_state_tier(&frame.prefix_deltas)?;
    if !frame.prefix_deltas.is_empty() {
        if ctx.rank == 0 {
            async_state
                .radix_replica
                .apply_deltas(&frame.prefix_deltas)?;
        }
        if runner.stage_info().is_last_stage {
            let released: Vec<i32> = frame
                .prefix_deltas
                .iter()
                .filter_map(|d| match *d {
                    PrefixControlDelta::ReleaseSlot { slot } => Some(slot),
                    _ => None,
                })
                .collect();
            if !released.is_empty() {
                reset_sparse_slots_tls(&released);
            }
        }
    }
    if !frame.kv_copy_src.is_empty() {
        if let Some(ref mut la) = async_state.looped_async {
            la.sync_kv_copy_if_pending()?;
        }
        runner.copy_kv_blocks(ctx.env(), &frame.kv_copy_src, &frame.kv_copy_dst)?;
        if let Some(ref mut la) = async_state.looped_async {
            la.record_kv_copy(ctx.stream)?;
        }
    }
    Ok(())
}

fn prepare_looped_frame(
    ctx: &LoopedExecCtx<'_>,
    runner: &mut dyn LoopedPpStage,
    async_state: &mut StageAsyncState,
    frame: &PpWireFrame,
    restore_states: bool,
) -> Result<PreparedLoopedStep> {
    let step = &frame.step;
    let prep = resolve_prepared_looped_step(frame, ctx.graph_cache);
    // Drain prior async GPU compute only before eager pageable H2D (`prepare_step`); CUDA-Graph
    // paths use `StepDeviceStaging`'s own double-buffered pinned host ring with zero CPU stall.
    if async_state.prep_pending && prep.use_graph_key.is_none() {
        stream_sync(ctx.stream)?;
        async_state.prep_pending = false;
    }
    if prep.is_verify {
        match prep.use_graph_key {
            Some((_, vb)) => {
                runner.prepare_verify_replay(ctx.env(), &step.input, vb, prep.verify_k)?;
            }
            None => {
                runner.prepare_step(ctx.sess, &step.input, ctx.stream)?;
                runner.set_spec_aux_capture(true);
            }
        }
    } else {
        match prep.use_graph_key {
            Some((_, bucket)) => {
                runner.prepare_graph_replay(ctx.sess, &step.input, bucket, ctx.stream)?;
            }
            None => {
                runner.prepare_step(ctx.sess, &step.input, ctx.stream)?;
                runner.set_spec_aux_capture(prep.is_prefill_dspark || prep.is_prefill_dspark_ctx);
            }
        }
    }
    if let Some(ref mut la) = async_state.looped_async {
        la.main_step_io_shape = prep.use_graph_key.map(|(_, b)| (b, prep.verify_k));
    }
    if restore_states && !step.restore_state_copies.is_empty() {
        runner.restore_gdn_states(&step.restore_state_copies, ctx.stream)?;
    }
    if !runner.stage_info().is_last_stage && (prep.use_graph_key.is_some() || prep.is_async) {
        async_state.prep_pending = true;
    }
    Ok(prep)
}

fn run_looped_pass(
    ctx: &LoopedExecCtx<'_>,
    runner: &mut dyn LoopedPpStage,
    frame: &PpWireFrame,
    pass: LoopedPpPass,
    gkey: Option<u64>,
    logit_indices: Option<&[i32]>,
) -> Result<()> {
    if let Some(k) = gkey {
        ctx.graph_cache.launch(k, ctx.stream)?;
        Ok(())
    } else {
        let dims = frame.step.input.forward_dims();
        let _ = runner.forward_pass(ctx.env(), pass, dims, logit_indices)?;
        Ok(())
    }
}

struct LoopPassArgs<'a> {
    recv_ticket: Option<LoopedForwardRecvTicket>,
    prefetched_loop: Option<(usize, i32)>,
    frame: &'a PpWireFrame,
    bank: Option<usize>,
    need_prepare: bool,
    eager_loop_sync: bool,
}

impl<'a> LoopPassArgs<'a> {
    fn new(
        recv_ticket: Option<LoopedForwardRecvTicket>,
        prefetched_loop: Option<(usize, i32)>,
        frame: &'a PpWireFrame,
        bank: Option<usize>,
        need_prepare: bool,
        eager_loop_sync: bool,
    ) -> Self {
        Self {
            recv_ticket,
            prefetched_loop,
            frame,
            bank,
            need_prepare,
            eager_loop_sync,
        }
    }
}

fn execute_stage1_or_2_pass_a(
    ctx: &LoopedExecCtx<'_>,
    runner: &mut dyn LoopedPpStage,
    async_state: &mut StageAsyncState,
    args: LoopPassArgs<'_>,
) -> Result<bool> {
    apply_frame_maintenance(ctx, runner, async_state, args.frame)?;
    // Interleaved ops (`args.bank.is_some()`) run Pass B later with `need_prepare = true` and
    // only Cycle-1 Pass B touches `win_ring_fp16`, so defer `restore_gdn_states` to Pass B
    // (strictly after the prior chunk's `save_gdn_states` and Pass B's `prepare_step`).
    let prep = prepare_looped_frame(ctx, runner, async_state, args.frame, args.bank.is_none())?;
    let gkey_a = prep.use_graph_key.map(|(k, _)| k);
    recv_forward_via_worker(
        ctx.rank,
        ctx.tp_comm,
        runner,
        ctx.tp_barrier,
        ctx.recv_ok,
        ctx.ib_recv_shared,
        args.recv_ticket,
        prep.xfer_tokens,
        ctx.stream,
    )?;
    let pp_stage = runner.stage_info().pp_stage;
    let pass = if pp_stage == 1 {
        LoopedPpPass::Stage1PassA
    } else {
        LoopedPpPass::Stage2PassA
    };
    run_looped_pass(ctx, runner, args.frame, pass, gkey_a, None)?;
    let pass_async = prep.is_async && !(args.eager_loop_sync && prep.use_graph_key.is_none());
    let sent_async = if pp_stage == 1 {
        send_forward_async(
            ctx.rank,
            runner,
            async_state,
            prep.xfer_tokens,
            pass_async,
            ctx.stream,
            ctx.pp_send_stream,
        )?
    } else if let Some(ref mut la) = async_state.looped_async {
        send_loop_async(
            ctx.rank,
            runner,
            la,
            prep.xfer_tokens,
            pass_async,
            ctx.stream,
            ctx.pp_loop_stream,
        )?
    } else {
        runner.pp_loop_send_ib_rank0(None, prep.xfer_tokens, ctx.stream)?;
        prep.is_async
    };
    // Save Cycle-0 top-K banks AFTER launching async IB send so the D2D save overlaps with RDMA.
    if let Some(b_slot) = args.bank {
        runner.loop_topk_bank(true, b_slot, prep.xfer_tokens, ctx.stream)?;
    }
    if pp_stage != 1 && async_state.looped_async.is_some() && !pass_async {
        // Drain Cycle-0 S2->S1 loop send across all local TP ranks before eager Pass-B launch.
        ctx.tp_barrier.wait();
    }
    Ok(sent_async)
}

fn execute_stage1_or_2_pass_b(
    ctx: &LoopedExecCtx<'_>,
    runner: &mut dyn LoopedPpStage,
    async_state: &mut StageAsyncState,
    args: LoopPassArgs<'_>,
) -> Result<bool> {
    let prep = if args.need_prepare {
        let resolved = resolve_prepared_looped_step(args.frame, ctx.graph_cache);
        let used_alt = if let Some((_, bucket)) = resolved.use_graph_key
            && let Some(ref mut la) = async_state.looped_async
        {
            prepare_pass_b_alt(
                ctx.sess,
                runner,
                la,
                &args.frame.step.input,
                bucket,
                resolved.verify_k,
                ctx.stream,
            )?
        } else {
            false
        };
        if used_alt {
            if !args.frame.step.restore_state_copies.is_empty() {
                runner.restore_gdn_states(&args.frame.step.restore_state_copies, ctx.stream)?;
            }
            async_state.prep_pending = true;
            resolved
        } else {
            prepare_looped_frame(ctx, runner, async_state, args.frame, true)?
        }
    } else {
        resolve_prepared_looped_step(args.frame, ctx.graph_cache)
    };
    let gkey_b = prep
        .use_graph_key
        .map(|(k, _)| k | LOOPED_PP_PASS_B_GRAPH_BIT);
    if let Some(b_slot) = args.bank {
        runner.loop_topk_bank(false, b_slot, prep.xfer_tokens, ctx.stream)?;
    }
    if runner.stage_info().pp_stage == 1 {
        if let Some(ref mut la) = async_state.looped_async {
            let loop_async =
                prep.is_async && !(args.eager_loop_sync && prep.use_graph_key.is_none());
            finish_loop_recv(
                ctx.rank,
                ctx.tp_comm,
                runner,
                la,
                prep.xfer_tokens,
                loop_async,
                args.prefetched_loop,
                ctx.stream,
                ctx.pp_loop_stream,
            )?;
            if !loop_async {
                ctx.tp_barrier.wait();
            }
        } else {
            let _ = runner.pp_loop_recv_ib_rank0(None, prep.xfer_tokens, ctx.stream)?;
            runner.pp_loop_broadcast_tp(ctx.tp_comm, prep.xfer_tokens, ctx.stream)?;
        }
        run_looped_pass(
            ctx,
            runner,
            args.frame,
            LoopedPpPass::Stage1PassB,
            gkey_b,
            None,
        )?;
    } else {
        recv_forward_via_worker(
            ctx.rank,
            ctx.tp_comm,
            runner,
            ctx.tp_barrier,
            ctx.recv_ok,
            ctx.ib_recv_shared,
            args.recv_ticket,
            prep.xfer_tokens,
            ctx.stream,
        )?;
        run_looped_pass(
            ctx,
            runner,
            args.frame,
            LoopedPpPass::Stage2PassB,
            gkey_b,
            None,
        )?;
    }
    let used_async = send_forward_async(
        ctx.rank,
        runner,
        async_state,
        prep.xfer_tokens,
        prep.is_async,
        ctx.stream,
        ctx.pp_send_stream,
    )?;
    if !args.frame.step.save_state_copies.is_empty() {
        runner.save_gdn_states(&args.frame.step.save_state_copies, ctx.stream)?;
    }
    Ok(used_async)
}

fn execute_stage3_full(
    ctx: &LoopedExecCtx<'_>,
    runner: &mut dyn LoopedPpStage,
    sb: &mut StageSamplerBufs,
    async_state: &mut StageAsyncState,
    recv_ticket: Option<LoopedForwardRecvTicket>,
    frame: &PpWireFrame,
) -> Result<StageRankReply> {
    apply_frame_maintenance(ctx, runner, async_state, frame)?;
    let prep = prepare_looped_frame(ctx, runner, async_state, frame, true)?;
    let step = &frame.step;
    let sanitized_logits = if !prep.is_prefill_dspark_ctx
        && !prep.is_verify
        && !step.input.is_pure_decode
        && prep.use_graph_key.is_none()
        && !step.input.logit_token_indices.is_empty()
    {
        Some(forward_logit_indices(step))
    } else {
        None
    };
    let logit_indices = if prep.is_prefill_dspark_ctx {
        Some(&[][..])
    } else if prep.is_verify || step.input.is_pure_decode || prep.use_graph_key.is_some() {
        None
    } else if let Some(ref indices) = sanitized_logits {
        Some(indices.as_ref())
    } else {
        Some(&[][..])
    };
    let gkey_a = prep.use_graph_key.map(|(k, _)| k);
    recv_forward_via_worker(
        ctx.rank,
        ctx.tp_comm,
        runner,
        ctx.tp_barrier,
        ctx.recv_ok,
        ctx.ib_recv_shared,
        recv_ticket,
        prep.xfer_tokens,
        ctx.stream,
    )?;
    run_looped_pass(
        ctx,
        runner,
        frame,
        LoopedPpPass::Stage3,
        gkey_a,
        logit_indices,
    )?;
    if !step.save_state_copies.is_empty() {
        runner.save_gdn_states(&step.save_state_copies, ctx.stream)?;
    }

    let b = step.input.num_seqs as usize;
    if !step.penalty_history_seeds.is_empty() {
        seed_penalty_slots_tls(
            ctx.sess,
            ctx.world_size,
            &step.penalty_history_seeds,
            ctx.tp_barrier,
            ctx.stream,
        )?;
    } else if !prep.is_verify && !step.input.is_pure_decode && step.has_penalties() {
        record_prompt_tokens_tls(ctx.sess, ctx.world_size, step, ctx.tp_barrier, ctx.stream)?;
    }

    if prep.is_prefill_dspark_ctx {
        let _ = runner.commit_spec_prefill_and_draft(
            ctx.env(),
            ctx.graph_cache,
            &step.input,
            None,
            DSPARK_BLOCK_SIZE,
        )?;
        stream_sync(ctx.stream)?;
        async_state.prep_pending = false;
        return Ok(StageRankReply::Ready(if ctx.rank == 0 {
            StageStepReply::Standard {
                tokens: Vec::new(),
                logprobs: Vec::new(),
            }
        } else {
            StageStepReply::Empty
        }));
    }

    if prep.is_verify {
        let (accepted_counts, accepted_tokens, logprobs, ctx_proj_ready) = if step.is_pure_greedy()
        {
            let (ac, at, ready) = resolve_looped_verify_greedy(
                ctx.sess,
                ctx.tp_comm,
                runner,
                sb,
                async_state,
                step,
                prep.verify_k,
                prep.xfer_tokens,
                ctx.stream,
            )?;
            (ac, at, Vec::new(), ready)
        } else {
            runner.materialize_verify_logits(ctx.env(), (b * prep.verify_k) as i32)?;
            let (ac, at, lp) = run_verify6_sparse_rejection(
                ctx.rank,
                ctx.world_size,
                ctx.sess,
                ctx.tp_comm,
                ctx.tp_barrier,
                runner.as_model_runner(),
                step,
                prep.verify_k,
                ctx.vocab_size,
                ctx.stream,
            )?;
            (ac, at, lp, false)
        };
        let draft_ticket = if runner.has_mtp() {
            let dk = prep.verify_k.saturating_sub(1).clamp(1, DSPARK_BLOCK_SIZE);
            let commit = LoopedSpecVerifyCommit {
                input: &step.input,
                verify_k: prep.verify_k,
                accepted_counts: &accepted_counts,
                accepted_tokens: &accepted_tokens,
                draft_k: dk,
                ctx_proj_ready,
            };
            let ticket =
                runner.commit_spec_ctx_and_enqueue_draft(ctx.env(), ctx.graph_cache, &commit)?;
            // Zero tail `stream_sync` on ALL ranks: mark pending so any subsequent eager step
            // drains `ctx.stream`, while graph steps overlap via `StepDeviceStaging` + `DraftD2hRing`.
            async_state.prep_pending = true;
            ticket
        } else {
            None
        };
        return Ok(if ctx.rank == 0 {
            if let Some(ticket) = draft_ticket {
                StageRankReply::PendingVerifyDspark {
                    accepted_counts,
                    accepted_tokens,
                    logprobs,
                    ticket,
                }
            } else {
                StageRankReply::Ready(StageStepReply::Verify6Dspark {
                    accepted_counts,
                    accepted_tokens,
                    new_drafts: Vec::new(),
                    logprobs,
                })
            }
        } else {
            StageRankReply::Ready(StageStepReply::Empty)
        });
    }

    finish_looped_stage3_standard(
        ctx.rank,
        ctx.world_size,
        ctx.sess,
        ctx.tp_comm,
        ctx.graph_cache,
        ctx.tp_barrier,
        runner,
        sb,
        async_state,
        step,
        prep.is_prefill_dspark,
        ctx.vocab_size,
        ctx.stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_looped_pp_rank_step(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut dyn LoopedPpStage,
    graph_cache: &GraphCache,
    sb: &mut StageSamplerBufs,
    async_state: &mut StageAsyncState,
    tp_barrier: &Barrier,
    recv_ok: &AtomicBool,
    step_seq: u64,
    ib_recv_shared: Option<&PpIbRecvShared>,
    looped_recv_bus: Option<&LoopedRecvPlanBus>,
    frame: &Arc<PpWireFrame>,
    vocab_size: i32,
    stream: OnecatStream,
    pp_send_stream: Option<OnecatStream>,
    pp_loop_stream: Option<OnecatStream>,
) -> Result<StageRankReply> {
    let ctx = LoopedExecCtx {
        rank,
        world_size,
        sess,
        tp_comm,
        graph_cache,
        tp_barrier,
        recv_ok,
        ib_recv_shared,
        vocab_size,
        stream,
        pp_send_stream,
        pp_loop_stream,
    };
    let loop_op = frame.mode & STEP_LOOP_OP_MASK;
    let recv_plan = if let Some(bus) = looped_recv_bus {
        bus.take(step_seq)?
    } else {
        LoopedStepRecvPlan::default()
    };
    let pp_stage = runner.stage_info().pp_stage;
    match pp_stage {
        0 => {
            if loop_op == STEP_LOOP_OP_FLUSH_B {
                return Ok(StageRankReply::Ready(StageStepReply::Empty));
            }
            apply_frame_maintenance(&ctx, runner, async_state, frame)?;
            let prep = prepare_looped_frame(&ctx, runner, async_state, frame, true)?;
            let gkey_a = prep.use_graph_key.map(|(k, _)| k);
            run_looped_pass(&ctx, runner, frame, LoopedPpPass::Stage0, gkey_a, None)?;
            let used_async = send_forward_async(
                ctx.rank,
                runner,
                async_state,
                prep.xfer_tokens,
                prep.is_async,
                ctx.stream,
                ctx.pp_send_stream,
            )?;
            if !frame.step.save_state_copies.is_empty() {
                runner.save_gdn_states(&frame.step.save_state_copies, ctx.stream)?;
            }
            if !used_async {
                stream_sync(ctx.stream)?;
                async_state.prep_pending = false;
            }
            Ok(StageRankReply::Ready(StageStepReply::Empty))
        }
        1 | 2 => {
            let used_async = match loop_op {
                STEP_LOOP_OP_BOTH => {
                    let a = execute_stage1_or_2_pass_a(
                        &ctx,
                        runner,
                        async_state,
                        LoopPassArgs::new(recv_plan.pass_a, None, frame, None, false, true),
                    )?;
                    let b = execute_stage1_or_2_pass_b(
                        &ctx,
                        runner,
                        async_state,
                        LoopPassArgs::new(recv_plan.pass_b, None, frame, None, false, true),
                    )?;
                    a && b
                }
                STEP_LOOP_OP_PASS_A_ONLY => {
                    let bank = async_state.loop_next_bank & 1;
                    async_state.loop_next_bank ^= 1;
                    let a = execute_stage1_or_2_pass_a(
                        &ctx,
                        runner,
                        async_state,
                        LoopPassArgs::new(recv_plan.pass_a, None, frame, Some(bank), false, false),
                    )?;
                    async_state.loop_stash = Some((Arc::clone(frame), bank));
                    a
                }
                STEP_LOOP_OP_INTERLEAVE => {
                    let pref = if pp_stage == 1
                        && let Some((ref prev_frame, _)) = async_state.loop_stash
                        && let Some(ref mut la) = async_state.looped_async
                    {
                        let (_, prev_xfer, prev_async) = resolve_step_graph_and_xfer(
                            prev_frame,
                            |b| graph_cache.has(b as u64),
                            |vb, vk| graph_cache.has(verify_graph_key(vb, vk)),
                        );
                        prefetch_loop_recv_async(
                            rank,
                            runner,
                            la,
                            prev_xfer,
                            prev_async,
                            pp_loop_stream,
                        )?
                    } else {
                        None
                    };
                    let bank = async_state.loop_next_bank & 1;
                    async_state.loop_next_bank ^= 1;
                    let a = execute_stage1_or_2_pass_a(
                        &ctx,
                        runner,
                        async_state,
                        LoopPassArgs::new(recv_plan.pass_a, None, frame, Some(bank), false, false),
                    )?;
                    let (prev_frame, prev_bank) = async_state
                        .loop_stash
                        .replace((Arc::clone(frame), bank))
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "looped PP stage {pp_stage} INTERLEAVE with empty loop_stash"
                            )
                        })?;
                    let b = execute_stage1_or_2_pass_b(
                        &ctx,
                        runner,
                        async_state,
                        LoopPassArgs::new(
                            recv_plan.pass_b,
                            pref,
                            &prev_frame,
                            Some(prev_bank),
                            true,
                            false,
                        ),
                    )?;
                    a && b
                }
                STEP_LOOP_OP_FLUSH_B => {
                    let (prev_frame, prev_bank) =
                        async_state.loop_stash.take().ok_or_else(|| {
                            anyhow::anyhow!(
                                "looped PP stage {pp_stage} FLUSH_B with empty loop_stash"
                            )
                        })?;
                    execute_stage1_or_2_pass_b(
                        &ctx,
                        runner,
                        async_state,
                        LoopPassArgs::new(
                            recv_plan.pass_b,
                            None,
                            &prev_frame,
                            Some(prev_bank),
                            true,
                            false,
                        ),
                    )?
                }
                other => bail!("unsupported looped PP loop_op {other:#x}"),
            };
            if !used_async {
                stream_sync(ctx.stream)?;
                async_state.prep_pending = false;
            }
            Ok(StageRankReply::Ready(StageStepReply::Empty))
        }
        3 => match loop_op {
            STEP_LOOP_OP_BOTH => {
                execute_stage3_full(&ctx, runner, sb, async_state, recv_plan.pass_a, frame)
            }
            STEP_LOOP_OP_PASS_A_ONLY => {
                async_state.loop_stash = Some((Arc::clone(frame), 0));
                Ok(StageRankReply::Ready(StageStepReply::Empty))
            }
            STEP_LOOP_OP_INTERLEAVE => {
                let (prev_frame, _) = async_state
                    .loop_stash
                    .replace((Arc::clone(frame), 0))
                    .ok_or_else(|| {
                        anyhow::anyhow!("looped PP stage 3 INTERLEAVE with empty loop_stash")
                    })?;
                execute_stage3_full(&ctx, runner, sb, async_state, recv_plan.pass_a, &prev_frame)
            }
            STEP_LOOP_OP_FLUSH_B => {
                let (prev_frame, _) = async_state.loop_stash.take().ok_or_else(|| {
                    anyhow::anyhow!("looped PP stage 3 FLUSH_B with empty loop_stash")
                })?;
                execute_stage3_full(&ctx, runner, sb, async_state, recv_plan.pass_a, &prev_frame)
            }
            other => bail!("unsupported looped PP stage 3 loop_op {other:#x}"),
        },
        s => bail!("unsupported looped PP4 stage {s}"),
    }
}
