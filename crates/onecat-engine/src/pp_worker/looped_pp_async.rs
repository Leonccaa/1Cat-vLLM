// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Looped PP4 Async Forward/Loop-IB Planner, Events & Pass-B Staging.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Barrier, Mutex};

use anyhow::{Result, bail};
use onecat_models::PP_RING_SLOTS;
use onecat_models::deepseek_v41::DSPARK_VERIFY_K;
use onecat_models::{LoopedAltIoShape, LoopedExecEnv, LoopedPpStage, StepInput};
use onecat_ops::{Comm, Event, GraphCache, OnecatStream, Session, stream_sync, stream_wait_event};

use super::adaptive_verify::{resolve_step_graph_and_xfer, verify_graph_key};
use super::ib_ring::{PpIbRecvShared, PpIbRecvWorker, PpRingSlotTracker};
use super::wire::{
    PpWireFrame, STEP_LOOP_OP_BOTH, STEP_LOOP_OP_FLUSH_B, STEP_LOOP_OP_INTERLEAVE,
    STEP_LOOP_OP_MASK, STEP_LOOP_OP_PASS_A_ONLY, STEP_MODE_BASE_MASK, STEP_MODE_PREFILL_DSPARK,
    STEP_MODE_PREFILL_DSPARK_CTX_ONLY, STEP_MODE_VERIFY6_DSPARK, StageReadyReport,
};

pub(super) struct PreparedLoopedStep {
    pub(super) is_verify: bool,
    pub(super) is_prefill_dspark: bool,
    pub(super) is_prefill_dspark_ctx: bool,
    pub(super) verify_k: usize,
    pub(super) use_graph_key: Option<(u64, usize)>,
    pub(super) xfer_tokens: i32,
    pub(super) is_async: bool,
}

pub(super) fn resolve_prepared_looped_step(
    frame: &PpWireFrame,
    graph_cache: &GraphCache,
) -> PreparedLoopedStep {
    let base_mode = frame.mode & STEP_MODE_BASE_MASK;
    let is_verify = base_mode == STEP_MODE_VERIFY6_DSPARK;
    let verify_k = if is_verify {
        (frame.step.input.max_q_len as usize).clamp(1, DSPARK_VERIFY_K)
    } else {
        1
    };
    let (use_graph_key, xfer_tokens, is_async) = resolve_step_graph_and_xfer(
        frame,
        |b| graph_cache.has(b as u64),
        |vb, vk| graph_cache.has(verify_graph_key(vb, vk)),
    );
    PreparedLoopedStep {
        is_verify,
        is_prefill_dspark: base_mode == STEP_MODE_PREFILL_DSPARK,
        is_prefill_dspark_ctx: base_mode == STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
        verify_k,
        use_graph_key,
        xfer_tokens,
        is_async,
    }
}

/// One forward IB `ncclRecv` ticket scheduled on `PpIbRecvWorker` for a looped PP4 pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LoopedForwardRecvTicket {
    pub(super) recv_seq: u64,
    pub(super) async_gen: Option<u64>,
    pub(super) xfer_tokens: i32,
}

/// Exact forward IB recv plan (`0, 1, or 2` recvs) posted for one `StageRankCmd::Step`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LoopedStepRecvPlan {
    pub(super) pass_a: Option<LoopedForwardRecvTicket>,
    pub(super) pass_b: Option<LoopedForwardRecvTicket>,
}

/// Broadcast FIFO table matching each `step_seq` posted by `LocalPpStagePool::submit_local_step`
/// to its exact `LoopedStepRecvPlan` across all local TP ranks without altering `StageRankCmd`.
pub(super) struct LoopedRecvPlanBus {
    world_size: usize,
    entries: Mutex<VecDeque<(u64, usize, LoopedStepRecvPlan)>>,
}

impl LoopedRecvPlanBus {
    pub(super) fn new(world_size: usize) -> Self {
        Self {
            world_size: world_size.max(1),
            entries: Mutex::new(VecDeque::with_capacity(8)),
        }
    }

    pub(super) fn push(&self, step_seq: u64, plan: LoopedStepRecvPlan) -> Result<()> {
        let mut q = self
            .entries
            .lock()
            .map_err(|_| anyhow::anyhow!("LoopedRecvPlanBus mutex poisoned"))?;
        q.push_back((step_seq, self.world_size, plan));
        Ok(())
    }

    pub(super) fn take(&self, step_seq: u64) -> Result<LoopedStepRecvPlan> {
        let mut q = self
            .entries
            .lock()
            .map_err(|_| anyhow::anyhow!("LoopedRecvPlanBus mutex poisoned"))?;
        let plan = {
            let entry = q
                .iter_mut()
                .find(|(seq, _, _)| *seq == step_seq)
                .ok_or_else(|| {
                    anyhow::anyhow!("LoopedRecvPlanBus missing recv plan for step_seq={step_seq}")
                })?;
            entry.1 = entry.1.saturating_sub(1);
            entry.2
        };
        while q.front().is_some_and(|(_, rem, _)| *rem == 0) {
            q.pop_front();
        }
        Ok(plan)
    }
}

/// Deterministic TCP-reader-side forward-IB recv planner for looped PP4 Stages 1..3:
/// posts `0`, `1`, or `2` forward `ncclRecv`s per incoming `PpWireFrame` in exact FIFO order.
pub(super) type LoopedPostedRecv = (LoopedForwardRecvTicket, usize);
pub(super) type LoopedPlannedRecvBatch = (
    LoopedStepRecvPlan,
    Option<LoopedPostedRecv>,
    Option<LoopedPostedRecv>,
);

pub(super) struct LoopedRecvPlanner {
    pp_stage: usize,
    recv_bytes_per_tok: usize,
    recv_async_slot_bytes: usize,
    next_recv_seq: u64,
    next_async_gen: u64,
    stashed_xfer: Option<(i32, bool, bool)>,
}

impl LoopedRecvPlanner {
    pub(super) fn new(
        pp_stage: usize,
        recv_bytes_per_tok: usize,
        recv_async_slot_bytes: usize,
    ) -> Self {
        Self {
            pp_stage,
            recv_bytes_per_tok,
            recv_async_slot_bytes,
            next_recv_seq: 0,
            next_async_gen: 0,
            stashed_xfer: None,
        }
    }

    fn alloc_ticket(
        &mut self,
        xfer_tokens: i32,
        is_async: bool,
    ) -> Option<(LoopedForwardRecvTicket, usize)> {
        let nbytes = (xfer_tokens.max(0) as usize) * self.recv_bytes_per_tok;
        if nbytes == 0 {
            return None;
        }
        let recv_seq = self.next_recv_seq;
        self.next_recv_seq = self.next_recv_seq.wrapping_add(1);
        let use_async = is_async && nbytes <= self.recv_async_slot_bytes;
        let async_gen = if use_async {
            let g = self.next_async_gen;
            self.next_async_gen = self.next_async_gen.wrapping_add(1);
            Some(g)
        } else {
            None
        };
        Some((
            LoopedForwardRecvTicket {
                recv_seq,
                async_gen,
                xfer_tokens,
            },
            nbytes,
        ))
    }

    pub(super) fn plan_tickets(
        &mut self,
        loop_op: u8,
        curr_xfer: i32,
        curr_async: bool,
        is_graph: bool,
    ) -> Result<LoopedPlannedRecvBatch> {
        let (a_spec, b_spec) = match (self.pp_stage, loop_op) {
            (1, STEP_LOOP_OP_BOTH) => (Some((curr_xfer, curr_async)), None),
            (1, STEP_LOOP_OP_PASS_A_ONLY) => {
                self.stashed_xfer = Some((curr_xfer, curr_async, is_graph));
                (Some((curr_xfer, curr_async)), None)
            }
            (1, STEP_LOOP_OP_INTERLEAVE) => {
                if self
                    .stashed_xfer
                    .replace((curr_xfer, curr_async, is_graph))
                    .is_none()
                {
                    bail!("looped PP stage 1 recv planner INTERLEAVE with empty stash");
                }
                (Some((curr_xfer, curr_async)), None)
            }
            (1, STEP_LOOP_OP_FLUSH_B) => {
                if self.stashed_xfer.take().is_none() {
                    bail!("looped PP stage 1 recv planner FLUSH_B with empty stash");
                }
                (None, None)
            }
            // Never pre-post Pass B's ncclRecv ahead of Pass A in STEP_LOOP_OP_BOTH: Stage 1
            // cannot emit Pass B until Stage 2 finishes Pass A + loop-sends (~6 ms later), so a
            // pre-posted spinning ncclRecv on GPU 0 both steals SMs from Pass A and can cyclic-
            // deadlock Pass A (cooperative kernels / P2P-LL / NCCL proxy). Deferring Pass B posts
            // it immediately after Pass A completes — ~6 ms ahead of Stage 1's send!
            (2, STEP_LOOP_OP_BOTH) => (Some((curr_xfer, curr_async)), Some((curr_xfer, false))),
            (2, STEP_LOOP_OP_PASS_A_ONLY) => {
                self.stashed_xfer = Some((curr_xfer, curr_async, is_graph));
                (Some((curr_xfer, curr_async)), None)
            }
            (2, STEP_LOOP_OP_INTERLEAVE) => {
                let (prev_xfer, prev_async, prev_is_graph) = self
                    .stashed_xfer
                    .replace((curr_xfer, curr_async, is_graph))
                    .ok_or_else(|| {
                        anyhow::anyhow!("looped PP S2 recv planner INTERLEAVE with empty stash")
                    })?;
                // Eager prefill (`!is_graph`): defer Pass B ncclRecv until after Stage 2 Pass A
                // + loop-send finish so a waiting ncclRecv never spins on GPU 0 SMs during eager
                // Pass A. Captured CUDA-Graph decode (`is_graph`) keeps full async ring overlap.
                (
                    Some((curr_xfer, curr_async)),
                    Some((prev_xfer, prev_async && is_graph && prev_is_graph)),
                )
            }
            (2, STEP_LOOP_OP_FLUSH_B) => {
                let (prev_xfer, prev_async, prev_is_graph) =
                    self.stashed_xfer.take().ok_or_else(|| {
                        anyhow::anyhow!("looped PP stage 2 recv planner FLUSH_B with empty stash")
                    })?;
                // Also defer Pass B on FLUSH_B for eager prefill so a 1-chunk PASS_A_ONLY ->
                // FLUSH_B drain cannot cyclic-deadlock Stage 2 Pass A.
                (None, Some((prev_xfer, prev_async && prev_is_graph)))
            }
            (3, STEP_LOOP_OP_BOTH) => (Some((curr_xfer, curr_async)), None),
            (3, STEP_LOOP_OP_PASS_A_ONLY) => {
                self.stashed_xfer = Some((curr_xfer, curr_async, is_graph));
                (None, None)
            }
            (3, STEP_LOOP_OP_INTERLEAVE) => {
                let (prev_xfer, prev_async, _) = self
                    .stashed_xfer
                    .replace((curr_xfer, curr_async, is_graph))
                    .ok_or_else(|| {
                        anyhow::anyhow!("looped PP S3 recv planner INTERLEAVE with empty stash")
                    })?;
                (Some((prev_xfer, prev_async)), None)
            }
            (3, STEP_LOOP_OP_FLUSH_B) => {
                let (prev_xfer, prev_async, _) = self.stashed_xfer.take().ok_or_else(|| {
                    anyhow::anyhow!("looped PP stage 3 recv planner FLUSH_B with empty stash")
                })?;
                (Some((prev_xfer, prev_async)), None)
            }
            (s, op) => bail!("unsupported looped PP recv planner (stage={s}, loop_op={op:#x})"),
        };
        let post_a = a_spec.and_then(|(x, a)| self.alloc_ticket(x, a));
        let post_b = b_spec.and_then(|(x, a)| self.alloc_ticket(x, a));
        let plan = LoopedStepRecvPlan {
            pass_a: post_a.map(|(t, _)| t),
            pass_b: post_b.map(|(t, _)| t),
        };
        Ok((plan, post_a, post_b))
    }

    pub(super) fn plan_and_post(
        &mut self,
        step_seq: u64,
        frame: &PpWireFrame,
        report: &StageReadyReport,
        recv_w: &PpIbRecvWorker,
        bus: &LoopedRecvPlanBus,
    ) -> Result<()> {
        let loop_op = frame.mode & STEP_LOOP_OP_MASK;
        let (curr_xfer, curr_async, is_graph) = if loop_op == STEP_LOOP_OP_FLUSH_B {
            (0, false, false)
        } else {
            let (graph_key, xfer, is_async) = resolve_step_graph_and_xfer(
                frame,
                |b| report.captured_buckets.contains(&b),
                |vb, vk| report.captured_verify_shapes.contains(&(vb, vk)),
            );
            (xfer, is_async, graph_key.is_some())
        };
        let (plan, post_a, post_b) = self.plan_tickets(loop_op, curr_xfer, curr_async, is_graph)?;
        if let Some((t, nbytes)) = post_a {
            recv_w.post_recv(t.recv_seq, nbytes, t.async_gen, false)?;
        }
        if let Some((t, nbytes)) = post_b {
            recv_w.post_recv(t.recv_seq, nbytes, t.async_gen, false)?;
        }
        bus.push(step_seq, plan)
    }
}

/// Per-rank CUDA events & `[2]` ring state for looped PP async loop-IB & zero-sync `step_io_b`.
pub(super) struct LoopedPpAsyncState {
    pub(super) ev_loop_compute_done: [Event; PP_RING_SLOTS],
    pub(super) ev_loop_send_done: [Event; PP_RING_SLOTS],
    pub(super) ev_loop_recv_done: [Event; PP_RING_SLOTS],
    pub(super) ev_loop_recv_consumed: [Event; PP_RING_SLOTS],
    pub(super) ev_loop_eager: Event,
    pub(super) loop_ring_tracker: PpRingSlotTracker,
    pub(super) ev_kv_copy_done: Event,
    pub(super) kv_copy_pending: bool,
    pub(super) ev_step_io_b_dma_done: Event,
    pub(super) step_io_b_dma_pending: bool,
    pub(super) ev_step_io_b_d2d_done: Event,
    pub(super) step_io_b_d2d_pending: bool,
    pub(super) main_step_io_shape: Option<(usize, usize)>,
}

impl LoopedPpAsyncState {
    pub(super) fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            ev_loop_compute_done: [Event::new(sess, false)?, Event::new(sess, false)?],
            ev_loop_send_done: [Event::new(sess, false)?, Event::new(sess, false)?],
            ev_loop_recv_done: [Event::new(sess, false)?, Event::new(sess, false)?],
            ev_loop_recv_consumed: [Event::new(sess, false)?, Event::new(sess, false)?],
            ev_loop_eager: Event::new(sess, false)?,
            loop_ring_tracker: PpRingSlotTracker::default(),
            ev_kv_copy_done: Event::new(sess, false)?,
            kv_copy_pending: false,
            ev_step_io_b_dma_done: Event::new(sess, false)?,
            step_io_b_dma_pending: false,
            ev_step_io_b_d2d_done: Event::new(sess, false)?,
            step_io_b_d2d_pending: false,
            main_step_io_shape: None,
        })
    }

    pub(super) fn sync_kv_copy_if_pending(&mut self) -> Result<()> {
        if self.kv_copy_pending {
            self.ev_kv_copy_done.sync()?;
            self.kv_copy_pending = false;
        }
        Ok(())
    }

    pub(super) fn record_kv_copy(&mut self, stream: OnecatStream) -> Result<()> {
        self.ev_kv_copy_done.record(stream)?;
        self.kv_copy_pending = true;
        Ok(())
    }
}

/// Consumes one pre-posted forward IB `ncclRecv` from `PpIbRecvWorker` onto `compute_stream`
/// (zero CPU sync on async ring slots) and broadcasts across local TP4 ranks over NVLink.
#[allow(clippy::too_many_arguments)]
pub(super) fn recv_forward_via_worker(
    rank: usize,
    tp_comm: Option<&Comm>,
    runner: &dyn LoopedPpStage,
    tp_barrier: &Barrier,
    recv_ok: &AtomicBool,
    ib_recv_shared: Option<&PpIbRecvShared>,
    ticket: Option<LoopedForwardRecvTicket>,
    fallback_xfer: i32,
    stream: OnecatStream,
) -> Result<()> {
    let info = runner.stage_info();
    if info.is_first_stage {
        return Ok(());
    }
    let Some(t) = ticket else {
        if fallback_xfer <= 0 || info.recv_nbytes(fallback_xfer) == 0 {
            return Ok(());
        }
        runner.pp_recv_ib_rank0(fallback_xfer, stream)?;
        return runner.pp_broadcast_recv_tp(tp_comm, fallback_xfer, stream);
    };
    if rank == 0 {
        let res = (|| -> Result<()> {
            let shared = ib_recv_shared.ok_or_else(|| {
                anyhow::anyhow!("rank 0 missing PpIbRecvShared on looped PP stage")
            })?;
            if let Some(agen) = t.async_gen {
                let slot = (agen as usize) & 1;
                shared.wait_recv_posted(t.recv_seq)?;
                shared.wait_recv_event_on_compute(slot, stream)?;
                runner.pp_stage_recv_slot_to_graph(slot, t.xfer_tokens, stream)?;
                shared.record_consumed_on_compute(slot, agen, stream)?;
            } else {
                stream_sync(stream)?;
                shared.mark_full_buf_free(t.recv_seq);
                shared.wait_recv_posted(t.recv_seq)?;
            }
            Ok(())
        })();
        recv_ok.store(res.is_ok(), Ordering::Release);
        tp_barrier.wait();
        res?;
    } else {
        tp_barrier.wait();
        if !recv_ok.load(Ordering::Acquire) {
            bail!("upstream looped PP IB recv failed on rank 0");
        }
    }
    runner.pp_broadcast_recv_tp(tp_comm, t.xfer_tokens, stream)
}

/// Stages forward activations onto rank 0's double-buffered IB send ring and launches async
/// `ncclSend` on `pp_send_stream` (overlapped with local GPU compute).
pub(super) fn send_forward_async(
    rank: usize,
    runner: &dyn LoopedPpStage,
    async_state: &mut super::stage_worker::StageAsyncState,
    xfer_tokens: i32,
    is_async: bool,
    stream: OnecatStream,
    pp_send_stream: Option<OnecatStream>,
) -> Result<bool> {
    let info = runner.stage_info();
    if rank != 0 || info.is_last_stage || info.send_nbytes(xfer_tokens) == 0 {
        return Ok(is_async);
    }
    if let Some(send_stream) = pp_send_stream {
        if is_async {
            let (slot, wait_prev) = async_state.ring_tracker.next_send_slot();
            if wait_prev {
                stream_wait_event(stream, &async_state.ev_send_done[slot])?;
            }
            if runner.pp_stage_graph_to_send_slot(slot, xfer_tokens, stream)? {
                async_state.ev_compute_done[slot].record(stream)?;
                stream_wait_event(send_stream, &async_state.ev_compute_done[slot])?;
                runner.pp_send_ib_rank0(Some(slot), xfer_tokens, send_stream)?;
                async_state.ev_send_done[slot].record(send_stream)?;
                return Ok(true);
            }
        }
        async_state.ev_compute_done[0].record(stream)?;
        stream_wait_event(send_stream, &async_state.ev_compute_done[0])?;
        runner.pp_send_ib_rank0(None, xfer_tokens, send_stream)?;
        stream_sync(send_stream)?;
        return Ok(false);
    }
    runner.pp_send_ib_rank0(None, xfer_tokens, stream)?;
    Ok(false)
}

/// Stage 2 rank 0 async Cycle-0 loop-back IB send (`d_pp_loop_buf -> d_pp_loop_send_ring[slot]`
/// then `ncclSend` on dedicated `pp_loop_stream`), freeing `compute_stream` for Pass B immediately.
pub(super) fn send_loop_async(
    rank: usize,
    runner: &dyn LoopedPpStage,
    looped_async: &mut LoopedPpAsyncState,
    xfer_tokens: i32,
    is_async: bool,
    stream: OnecatStream,
    pp_loop_stream: Option<OnecatStream>,
) -> Result<bool> {
    let info = runner.stage_info();
    if rank != 0 || info.pp_stage != 2 || info.loop_nbytes(xfer_tokens) == 0 {
        return Ok(is_async);
    }
    if let Some(loop_stream) = pp_loop_stream {
        if is_async && runner.can_async_loop(true, xfer_tokens) {
            let (slot, wait_prev) = looped_async.loop_ring_tracker.next_send_slot();
            if wait_prev {
                stream_wait_event(stream, &looped_async.ev_loop_send_done[slot])?;
            }
            if runner.pp_stage_loop_to_send_slot(slot, xfer_tokens, stream)? {
                looped_async.ev_loop_compute_done[slot].record(stream)?;
                stream_wait_event(loop_stream, &looped_async.ev_loop_compute_done[slot])?;
                runner.pp_loop_send_ib_rank0(Some(slot), xfer_tokens, loop_stream)?;
                looped_async.ev_loop_send_done[slot].record(loop_stream)?;
                return Ok(true);
            }
        }
        looped_async.ev_loop_eager.record(stream)?;
        stream_wait_event(loop_stream, &looped_async.ev_loop_eager)?;
        runner.pp_loop_send_ib_rank0(None, xfer_tokens, loop_stream)?;
        stream_sync(loop_stream)?;
        return Ok(false);
    }
    runner.pp_loop_send_ib_rank0(None, xfer_tokens, stream)?;
    Ok(false)
}

/// Stage 1 rank 0 pre-posts `ncclRecv` for `prev_frame`'s S2->S1 loop-back activation onto
/// `pp_loop_stream` BEFORE `Pass A(curr_frame)` starts, overlapping 100% of S2->S1 IB RTT!
pub(super) fn prefetch_loop_recv_async(
    rank: usize,
    runner: &dyn LoopedPpStage,
    looped_async: &mut LoopedPpAsyncState,
    prev_xfer: i32,
    prev_async: bool,
    pp_loop_stream: Option<OnecatStream>,
) -> Result<Option<(usize, i32)>> {
    if rank != 0 || !prev_async || !runner.can_async_loop(false, prev_xfer) {
        return Ok(None);
    }
    let Some(loop_stream) = pp_loop_stream else {
        return Ok(None);
    };
    let (slot, wait_prev) = looped_async.loop_ring_tracker.next_recv_slot();
    if wait_prev {
        stream_wait_event(loop_stream, &looped_async.ev_loop_recv_consumed[slot])?;
    }
    if runner.pp_loop_recv_ib_rank0(Some(slot), prev_xfer, loop_stream)? {
        looped_async.ev_loop_recv_done[slot].record(loop_stream)?;
        return Ok(Some((slot, prev_xfer)));
    }
    Ok(None)
}

/// Completes Stage 1's S2->S1 loop-back IB recv (either consuming the prefetched async ring slot
/// or issuing `ncclRecv` on `pp_loop_stream`) and broadcasts `d_pp_loop_buf` across local TP4.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_loop_recv(
    rank: usize,
    tp_comm: Option<&Comm>,
    runner: &dyn LoopedPpStage,
    looped_async: &mut LoopedPpAsyncState,
    xfer_tokens: i32,
    is_async: bool,
    prefetched: Option<(usize, i32)>,
    stream: OnecatStream,
    pp_loop_stream: Option<OnecatStream>,
) -> Result<()> {
    let info = runner.stage_info();
    if info.pp_stage != 1 || info.loop_nbytes(xfer_tokens) == 0 {
        return Ok(());
    }
    if rank == 0 {
        if let Some((slot, pref_xfer)) = prefetched {
            stream_wait_event(stream, &looped_async.ev_loop_recv_done[slot])?;
            runner.pp_stage_loop_recv_slot_to_buf(slot, pref_xfer, stream)?;
            looped_async.ev_loop_recv_consumed[slot].record(stream)?;
        } else if let Some(loop_stream) = pp_loop_stream {
            if is_async && runner.can_async_loop(false, xfer_tokens) {
                let (slot, wait_prev) = looped_async.loop_ring_tracker.next_recv_slot();
                if wait_prev {
                    stream_wait_event(loop_stream, &looped_async.ev_loop_recv_consumed[slot])?;
                }
                if runner.pp_loop_recv_ib_rank0(Some(slot), xfer_tokens, loop_stream)? {
                    looped_async.ev_loop_recv_done[slot].record(loop_stream)?;
                    stream_wait_event(stream, &looped_async.ev_loop_recv_done[slot])?;
                    runner.pp_stage_loop_recv_slot_to_buf(slot, xfer_tokens, stream)?;
                    looped_async.ev_loop_recv_consumed[slot].record(stream)?;
                }
            } else {
                looped_async.ev_loop_eager.record(stream)?;
                stream_wait_event(loop_stream, &looped_async.ev_loop_eager)?;
                let _ = runner.pp_loop_recv_ib_rank0(None, xfer_tokens, loop_stream)?;
                stream_sync(loop_stream)?;
            }
        } else {
            let _ = runner.pp_loop_recv_ib_rank0(None, xfer_tokens, stream)?;
        }
    }
    runner.pp_loop_broadcast_tp(tp_comm, xfer_tokens, stream)
}

/// Uploads Pass-B metadata into `runner.step_io_b` on `copy_stream` (overlapped behind `Pass A`
/// on `compute_stream`) and D2D copies `step_io_b -> step_io` (~2 us) with zero `ev_prep_done.sync()`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_pass_b_alt(
    sess: &Session,
    runner: &mut dyn LoopedPpStage,
    looped_async: &mut LoopedPpAsyncState,
    input: &StepInput,
    bucket_batch: usize,
    verify_k: usize,
    stream: OnecatStream,
) -> Result<bool> {
    let copy_stream = sess.copy_stream();
    if copy_stream.is_null() || copy_stream == stream || !runner.stage_info().has_step_io_alt {
        return Ok(false);
    }
    if looped_async.step_io_b_dma_pending {
        looped_async.ev_step_io_b_dma_done.sync()?;
        looped_async.step_io_b_dma_pending = false;
    }
    if looped_async.step_io_b_d2d_pending {
        stream_wait_event(copy_stream, &looped_async.ev_step_io_b_d2d_done)?;
    }
    let vk = verify_k.max(1);
    if !runner.prepare_step_io_alt(input, bucket_batch, vk, copy_stream)? {
        return Ok(false);
    }
    looped_async.ev_step_io_b_dma_done.record(copy_stream)?;
    looped_async.step_io_b_dma_pending = true;
    stream_wait_event(stream, &looped_async.ev_step_io_b_dma_done)?;
    let max_bt = input.max_blocks_per_seq.max(1) as usize;
    let actual_b = input.num_seqs.max(0) as usize;
    let same_shape = looped_async.main_step_io_shape == Some((bucket_batch, vk));
    let shape = LoopedAltIoShape {
        bucket_batch,
        actual_b,
        verify_k: vk,
        max_blocks_per_seq: max_bt,
        same_shape,
    };
    let copied = runner.copy_step_io_alt_to_main(shape, stream)?;
    if copied {
        looped_async.ev_step_io_b_d2d_done.record(stream)?;
        looped_async.step_io_b_d2d_pending = true;
        looped_async.main_step_io_shape = Some((bucket_batch, vk));
    }
    Ok(copied)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_looped_verify_greedy(
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut dyn LoopedPpStage,
    sb: &mut super::stage_worker::StageSamplerBufs,
    async_state: &super::stage_worker::StageAsyncState,
    step: &super::wire::PpStepWire,
    verify_k: usize,
    xfer_tokens: i32,
    stream: OnecatStream,
) -> Result<(Vec<i32>, Vec<i32>, bool)> {
    let b = step.input.num_seqs as usize;
    let total_verify = b * verify_k;
    let has_fused = (xfer_tokens as usize) <= 512
        && runner
            .verify_tokens_buf()
            .is_some_and(|buf| buf.len() >= total_verify * 4);
    if !has_fused {
        runner.greedy_argmax_prepared(
            tp_comm,
            total_verify as i32,
            sb.d_out_tokens.as_mut_ptr().cast::<i32>(),
            stream,
        )?;
    }
    async_state.ev_verify_done.record(stream)?;
    let copy_stream = sess.copy_stream();
    stream_wait_event(copy_stream, &async_state.ev_verify_done)?;
    let mut vtoks = vec![0i32; total_verify];
    let use_pinned = total_verify <= sb.h_out_tokens.len;
    if use_pinned {
        let tok_src_buf = if has_fused {
            runner
                .verify_tokens_buf()
                .ok_or_else(|| anyhow::anyhow!("verify_tokens_buf unavailable"))?
        } else {
            &sb.d_out_tokens
        };
        let dst = &mut sb.h_out_tokens.as_mut_slice()[..total_verify];
        tok_src_buf.copy_to_host_slice(dst, copy_stream)?;
        async_state.ev_vtoks_ready.record(copy_stream)?;
    }
    // Overlap speculative `aux_cat + fc + push_1stage_rms_norm + ctx k/v_proj` on `compute_stream`
    // while `copy_stream` DMAs `vtoks` D2H and CPU computes `accepted_counts`!
    let ctx_proj_ready = if runner.has_mtp() && total_verify > 0 {
        let env = LoopedExecEnv {
            sess,
            tp_comm,
            stream,
        };
        runner.prepare_spec_ctx_proj(env, total_verify as i32)?
    } else {
        false
    };
    if use_pinned {
        async_state.ev_vtoks_ready.sync()?;
        vtoks.copy_from_slice(&sb.h_out_tokens.as_slice()[..total_verify]);
    } else {
        let tok_src_buf = if has_fused {
            runner
                .verify_tokens_buf()
                .ok_or_else(|| anyhow::anyhow!("verify_tokens_buf unavailable"))?
        } else {
            &sb.d_out_tokens
        };
        tok_src_buf.copy_to_host_slice(&mut vtoks, copy_stream)?;
        stream_sync(copy_stream)?;
    }
    let counts: Vec<i32> = (0..b)
        .map(|s| {
            let base = s * verify_k;
            let mut acc = 1usize;
            while acc < verify_k && vtoks[base + acc - 1] == step.input.token_ids[base + acc] {
                acc += 1;
            }
            acc as i32
        })
        .collect();
    let (acc_counts, acc_tokens, _, _, _, _, _) =
        super::wire::pack_verify_accepts(step, &counts, &vtoks, b, verify_k);
    Ok((acc_counts, acc_tokens, ctx_proj_ready))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recv_planner_c2_ping_pong_stages_1_2_3() -> Result<()> {
        fn tk(o: Option<LoopedForwardRecvTicket>) -> Option<(u64, Option<u64>, i32)> {
            o.map(|t| (t.recv_seq, t.async_gen, t.xfer_tokens))
        }
        let slot_cap = 128 * 64;
        let mut p1 = LoopedRecvPlanner::new(1, 32, slot_cap);
        let mut p2 = LoopedRecvPlanner::new(2, 64, slot_cap);
        let mut p3 = LoopedRecvPlanner::new(3, 64, slot_cap);

        // MB0: PASS_A_ONLY (xfer=6) -> S1: 1 recv(6), S2: 1 recv(6), S3: 0 recvs
        let (s1_0, _, _) = p1.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 6, true, true)?;
        let (s2_0, _, _) = p2.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 6, true, true)?;
        let (s3_0, _, _) = p3.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 6, true, true)?;
        assert_eq!(tk(s1_0.pass_a), Some((0, Some(0), 6)));
        assert!(s1_0.pass_b.is_none());
        assert_eq!(tk(s2_0.pass_a), Some((0, Some(0), 6)));
        assert!(s2_0.pass_b.is_none());
        assert!(s3_0.pass_a.is_none() && s3_0.pass_b.is_none());

        // MB1: INTERLEAVE (xfer=12, prev=6) -> S1: 1 recv(12), S2: 2 recvs(12, 6), S3: 1 recv(6)
        let (s1_1, _, _) = p1.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 12, true, true)?;
        let (s2_1, _, _) = p2.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 12, true, true)?;
        let (s3_1, _, _) = p3.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 12, true, true)?;
        assert_eq!(tk(s1_1.pass_a), Some((1, Some(1), 12)));
        assert!(s1_1.pass_b.is_none());
        assert_eq!(tk(s2_1.pass_a), Some((1, Some(1), 12)));
        assert_eq!(tk(s2_1.pass_b), Some((2, Some(2), 6)));
        assert_eq!(tk(s3_1.pass_a), Some((0, Some(0), 6)));

        // FLUSH_B (prev=12) -> S1: 0 recvs, S2: 1 recv(12) in pass_b, S3: 1 recv(12) in pass_a
        let (s1_2, _, _) = p1.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
        let (s2_2, _, _) = p2.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
        let (s3_2, _, _) = p3.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
        assert!(s1_2.pass_a.is_none() && s1_2.pass_b.is_none());
        assert!(s2_2.pass_a.is_none());
        assert_eq!(tk(s2_2.pass_b), Some((3, Some(3), 12)));
        assert_eq!(tk(s3_2.pass_a), Some((1, Some(1), 12)));

        // Small eager prefill BOTH (is_graph=false): Pass A async, Pass B deferred (None).
        let (s2_eager, _, _) = p2.plan_tickets(STEP_LOOP_OP_BOTH, 64, true, false)?;
        assert_eq!(tk(s2_eager.pass_a), Some((4, Some(4), 64)));
        assert_eq!(tk(s2_eager.pass_b), Some((5, None, 64)));

        // Captured CUDA-Graph BOTH (is_graph=true): Pass A async, Pass B deferred (zero SM deadlock).
        let (s2_graph, _, _) = p2.plan_tickets(STEP_LOOP_OP_BOTH, 64, true, true)?;
        assert_eq!(tk(s2_graph.pass_a), Some((6, Some(5), 64)));
        assert_eq!(tk(s2_graph.pass_b), Some((7, None, 64)));

        // Large eager prefill BOTH (xfer=2048, is_async=false) -> async_gen == None, recv_seq advances
        let (s2_3, _, _) = p2.plan_tickets(STEP_LOOP_OP_BOTH, 2048, false, false)?;
        assert_eq!(tk(s2_3.pass_a), Some((8, None, 2048)));
        assert_eq!(tk(s2_3.pass_b), Some((9, None, 2048)));
        Ok(())
    }

    #[test]
    fn recv_plan_bus_drains_after_all_tp_ranks() -> Result<()> {
        let bus = LoopedRecvPlanBus::new(4);
        let p0 = LoopedStepRecvPlan {
            pass_a: Some(LoopedForwardRecvTicket {
                recv_seq: 0,
                async_gen: Some(0),
                xfer_tokens: 6,
            }),
            pass_b: None,
        };
        let p1 = LoopedStepRecvPlan::default();
        bus.push(0, p0)?;
        bus.push(1, p1)?;
        assert_eq!(bus.take(1)?, p1);
        for _ in 0..4 {
            assert_eq!(bus.take(0)?, p0);
        }
        for _ in 0..3 {
            assert_eq!(bus.take(1)?, p1);
        }
        assert!(bus.take(0).is_err());
        Ok(())
    }
}
