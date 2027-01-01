// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Local TP4 PP Stage Worker Pool, Dedicated IB Streams & Async Recv Queue.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Barrier, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::{DSPARK_VERIFY_K, PdStageKvView};
use onecat_models::{DraftTicket, PP_RING_SLOTS};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, Event, ONECAT_NCCL_ID_BYTES, PinnedBuf, Session, Stream,
    stream_sync,
};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadTimings, WeightArena};
use tracing::info;

use crate::request::TokenLogprobInfo;

use super::adaptive_verify::resolve_step_graph_and_xfer;
use super::ib_gate::{
    PpGateInit, PpIbSendGateShared, PpIbSendGateWorker, establish_pp_gate_links,
    should_gate_prefill_ib,
};
use super::ib_ring::{
    PpIbRecvShared, PpIbRecvWorker, PpRingSlotTracker, create_pp_link_comms, create_pp_loop_comm,
};
use super::looped_pp_async::{LoopedPpAsyncState, LoopedRecvPlanBus, LoopedRecvPlanner};
use super::looped_pp_step::{execute_pp_stage_runner_step, init_pp_stage_runner};
use super::pd_xfer::PdStageXferPool;
use super::radix_sync::StageRadixReplica;
use super::stage_cmd_bus::{StageCmdBus, StageRankCmd};
use super::stage_worker_init::{build_stage_ready_report, locate_dspark_dir};
use super::wire::{PpWireFrame, StageReadyReport, StageStepReply};

pub(super) type RecvRingInfo = ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize, usize);

pub(super) struct StageRankInit {
    pub(super) rank: usize,
    pub(super) timings: LoadTimings,
    pub(super) graph_s: f64,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    pub(super) has_dspark: bool,
    pub(super) has_vision_tower: bool,
    pub(super) usable_kv_blocks: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) num_prefix_slots: usize,
    pub(super) l2_state_slots: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) recv_ring_info: Option<RecvRingInfo>,
    pub(super) pd_kv_view: Option<PdStageKvView>,
}

pub(super) struct PinnedI32Buf {
    buf: PinnedBuf<i32>,
    pub(super) len: usize,
}

impl PinnedI32Buf {
    pub(super) fn new_zeroed(len: usize) -> Result<Self> {
        let len = len.max(1);
        Ok(Self {
            buf: PinnedBuf::zeroed(len)?,
            len,
        })
    }

    #[inline]
    #[allow(dead_code)]
    pub(super) fn as_slice(&self) -> &[i32] {
        self.buf.as_slice()
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [i32] {
        self.buf.as_mut_slice()
    }
}

pub(super) struct StageSamplerBufs {
    pub(super) d_out_tokens: DeviceBuffer,
    pub(super) h_out_tokens: PinnedI32Buf,
}

/// Per-rank CUDA event & double-buffered `[2]` ring handoff state:
/// - `pp_recv_stream` (owned by `PpIbRecvWorker`) overlaps IB recv of micro-batch `m+1`
/// - `compute_stream` computes micro-batch `m`
/// - `pp_send_stream` (owned by Rank 0) overlaps IB send of micro-batch `m-1`
/// - Stage 3 overlaps `ctx_commit` on `compute_stream` with `copy_stream` verify-token D2H!
pub(super) struct StageAsyncState {
    pub(super) ev_prep_done: Event,
    pub(super) ev_verify_done: Event,
    pub(super) ev_vtoks_ready: Event,
    pub(super) ev_compute_done: [Event; PP_RING_SLOTS],
    pub(super) ev_send_done: [Event; PP_RING_SLOTS],
    pub(super) ring_tracker: PpRingSlotTracker,
    pub(super) prep_pending: bool,
    pub(super) radix_replica: StageRadixReplica,
    pub(super) loop_stash: Option<(Arc<PpWireFrame>, usize)>,
    pub(super) loop_next_bank: usize,
    pub(super) looped_async: Option<LoopedPpAsyncState>,
}

impl StageAsyncState {
    fn new(sess: &Session, is_looped_pp: bool) -> Result<Self> {
        Ok(Self {
            ev_prep_done: Event::new(sess, false)?,
            ev_verify_done: Event::new(sess, false)?,
            ev_vtoks_ready: Event::new(sess, false)?,
            ev_compute_done: [Event::new(sess, false)?, Event::new(sess, false)?],
            ev_send_done: [Event::new(sess, false)?, Event::new(sess, false)?],
            ring_tracker: PpRingSlotTracker::default(),
            prep_pending: false,
            radix_replica: StageRadixReplica::default(),
            loop_stash: None,
            loop_next_bank: 0,
            looped_async: is_looped_pp
                .then(|| LoopedPpAsyncState::new(sess))
                .transpose()?,
        })
    }
}

/// Per-rank execution result sent to `StageReplyCollector`; Stage 3 Rank 0 returns
/// `PendingVerifyDspark` immediately after enqueueing `copy_stream` D2H so Rank 0 can submit the
/// next micro-batch onto `compute_stream` with zero CPU wait while the reply thread syncs D2H.
pub(super) enum StageRankReply {
    Ready(StageStepReply),
    PendingVerifyDspark {
        accepted_counts: Vec<i32>,
        accepted_tokens: Vec<i32>,
        logprobs: Vec<Option<TokenLogprobInfo>>,
        ticket: DraftTicket,
    },
    PendingVerifyDsparkGreedy {
        verify_k: usize,
        input_token_ids: Vec<i32>,
        ticket: DraftTicket,
    },
}

pub(super) type RankDone = (usize, Result<StageRankReply>);

/// Collects per-step replies across all local TP ranks in strict submission order.
/// On Stages `1..PP-1`, moved to a dedicated reply thread so the TCP reader NEVER stalls on GPUs!
pub(super) struct StageReplyCollector {
    done_rx: std_mpsc::Receiver<RankDone>,
    queued: Vec<VecDeque<StageRankReply>>,
    failed: Option<String>,
}

impl StageReplyCollector {
    pub(super) fn new(done_rx: std_mpsc::Receiver<RankDone>, world_size: usize) -> Self {
        Self {
            done_rx,
            queued: (0..world_size).map(|_| VecDeque::new()).collect(),
            failed: None,
        }
    }

    pub(super) fn collect_next(&mut self) -> Result<StageStepReply> {
        if let Some(first) = &self.failed {
            bail!("the PP stage failed in an earlier step: {first}");
        }
        while self.queued.iter().any(VecDeque::is_empty) {
            let error = match self.done_rx.recv() {
                Ok((rank, Ok(reply))) => {
                    self.queued[rank].push_back(reply);
                    continue;
                }
                Ok((rank, Err(error))) => anyhow::anyhow!("PP stage rank {rank}: {error:#}"),
                Err(_) => anyhow::anyhow!("every PP stage rank worker ended"),
            };
            self.failed = Some(format!("{error:#}"));
            return Err(error);
        }
        let rank0_reply = self.queued[0].pop_front();
        for queue in &mut self.queued[1..] {
            queue.pop_front();
        }
        match rank0_reply {
            Some(StageRankReply::Ready(reply)) => Ok(reply),
            Some(StageRankReply::PendingVerifyDspark {
                accepted_counts,
                accepted_tokens,
                logprobs,
                ticket,
            }) => Ok(StageStepReply::Verify6Dspark {
                accepted_counts,
                accepted_tokens,
                new_drafts: ticket.finish()?,
                logprobs,
            }),
            Some(StageRankReply::PendingVerifyDsparkGreedy {
                verify_k,
                input_token_ids,
                ticket,
            }) => {
                let (vtoks, new_drafts) = ticket.finish_with_vtoks()?;
                let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
                let b = vtoks.len() / vk;
                let mut accepted_counts = Vec::with_capacity(b);
                let mut accepted_tokens = Vec::with_capacity(vtoks.len());
                for s in 0..b {
                    let base = s * vk;
                    let mut acc = 1usize;
                    while acc < vk && vtoks[base + acc - 1] == input_token_ids[base + acc] {
                        acc += 1;
                    }
                    accepted_counts.push(acc as i32);
                    accepted_tokens.extend_from_slice(&vtoks[base..base + acc]);
                }
                Ok(StageStepReply::Verify6Dspark {
                    accepted_counts,
                    accepted_tokens,
                    new_drafts,
                    logprobs: Vec::new(),
                })
            }
            None => Ok(StageStepReply::Empty),
        }
    }
}

fn abort_tp_group(rank: usize, tp_comm: Option<&Comm>) {
    if let Some(comm) = tp_comm
        && let Err(error) = onecat_ops::comm::abort(comm)
    {
        tracing::warn!(rank, error = %error, "could not abort the TP group after a failed step");
    }
}

struct StageRankSpawn {
    rank: usize,
    world_size: usize,
    sess: Session,
    tp_comm: Option<Comm>,
    dcp_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    pp_loop_comm: Option<Comm>,
    pp_send_stream: Option<Stream>,
    pp_loop_stream: Option<Stream>,
    ib_recv_shared: Option<Arc<PpIbRecvShared>>,
    ib_send_gate: Option<Arc<PpIbSendGateShared>>,
    looped_recv_bus: Option<Arc<LoopedRecvPlanBus>>,
    config: EngineConfig,
    dspark_dir: Option<std::path::PathBuf>,
    model_cfg: ModelConfig,
    plan: SM70ExecutionPlan,
    tp_barrier: Arc<Barrier>,
    graph_abort: Arc<AtomicBool>,
    recv_ok: Arc<AtomicBool>,
    lockstep_failed_gen: Arc<AtomicU64>,
    init_tx: std_mpsc::Sender<Result<StageRankInit>>,
    cmd_bus: Arc<StageCmdBus>,
    done_tx: std_mpsc::Sender<RankDone>,
}

pub(super) struct LocalPpStagePool {
    cmd_bus: Arc<StageCmdBus>,
    collector: Option<StageReplyCollector>,
    ib_recv_worker: Option<PpIbRecvWorker>,
    ib_recv_shared: Option<Arc<PpIbRecvShared>>,
    ib_send_gate_worker: Option<PpIbSendGateWorker>,
    ib_send_gate_shared: Option<Arc<PpIbSendGateShared>>,
    looped_recv_planner: Option<LoopedRecvPlanner>,
    looped_recv_bus: Option<Arc<LoopedRecvPlanBus>>,
    pd_xfer_pool: Option<Arc<PdStageXferPool>>,
    recv_bytes_per_tok: usize,
    recv_async_slot_bytes: usize,
    next_step_seq: u64,
    next_async_recv_gen: u64,
    threads: Vec<JoinHandle<()>>,
    pub(super) has_vision_tower: bool,
    pub(super) report: StageReadyReport,
}

impl LocalPpStagePool {
    pub(super) fn start(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
        gate_init: PpGateInit,
        t_boot: Instant,
    ) -> Result<Self> {
        if !model_cfg.family.supports_pipeline_parallel() {
            bail!(
                "multi-node PP worker is not supported for model family {:?}",
                model_cfg.family
            );
        }

        // The plan may list the cards of all stages; this process runs on those of its own.
        let devices = config.stage_devices();
        let world_size = devices.len();
        WeightArena::validate_pack(
            &config.pack_dir,
            world_size,
            config.pp_size(),
            config.pp_stage(),
        )?;
        let dspark_dir = if config.mtp_steps > 0 && config.pp_stage() + 1 == config.pp_size() {
            locate_dspark_dir(&config.pack_dir)
        } else {
            None
        };
        if let Some(dir) = &dspark_dir {
            WeightArena::validate_pack(dir, world_size, 1, 0)?;
        }
        let mut sessions = Vec::with_capacity(world_size);
        for &dev_id in &devices {
            sessions.push(Session::new(dev_id)?);
        }
        let mut tp_comms: Vec<Option<Comm>> = if world_size > 1 {
            Comm::create_local_p2p(&sessions)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            vec![None]
        };
        let mut dcp_comms: Vec<Option<Comm>> = if world_size == 8 && plan.dcp_size == 4 {
            let mut c0 = Comm::create_local_p2p(&sessions[0..4])?;
            c0.append(&mut Comm::create_local_p2p(&sessions[4..8])?);
            c0.into_iter().map(Some).collect()
        } else {
            (0..world_size).map(|_| None).collect()
        };

        let dev0 = sessions[0].device_id();
        info!(
            pp_stage = config.pp_stage(),
            pp_size = config.pp_size(),
            dev = dev0,
            "initializing rank-0 full-duplex IB NCCL PP link communicators"
        );
        let pp_recv_stream = Stream::new(&sessions[0], true)?;
        let pp_send_stream = Stream::new(&sessions[0], true)?;
        let is_looped_pp = model_cfg.family.uses_looped_pp();
        let forward_links = config.pp_size().saturating_sub(1);
        let (pp_recv_comm, pp_send_comm) = create_pp_link_comms(
            &sessions[0],
            config.pp_stage(),
            config.pp_size(),
            &link_uids[..forward_links],
            pp_recv_stream.raw(),
            pp_send_stream.raw(),
        )?;
        let pp_loop_stream = if is_looped_pp
            && config.pp_size() >= 4
            && (config.pp_stage() == 1 || config.pp_stage() == 2)
        {
            Some(Stream::new(&sessions[0], true)?)
        } else {
            None
        };
        let pp_loop_comm = if is_looped_pp && link_uids.len() > forward_links {
            let init_stream = pp_loop_stream
                .as_ref()
                .map_or(pp_send_stream.raw(), Stream::raw);
            create_pp_loop_comm(
                &sessions[0],
                config.pp_stage(),
                config.pp_size(),
                &link_uids[forward_links],
                init_stream,
            )?
        } else {
            None
        };
        let (recv_gate, send_gate_sock) =
            establish_pp_gate_links(config.pp_stage(), config.pp_size(), gate_init)?;
        let boot_s = t_boot.elapsed().as_secs_f64();
        info!(
            pp_stage = config.pp_stage(),
            boot_s = format!("{boot_s:.3}"),
            has_recv = pp_recv_comm.is_some(),
            has_send = pp_send_comm.is_some(),
            has_loop = pp_loop_comm.is_some(),
            has_recv_gate = recv_gate.is_some(),
            has_send_gate = send_gate_sock.is_some(),
            "PP full-duplex IB NCCL link communicators ready"
        );

        let ib_recv_shared = (config.pp_stage() > 0)
            .then(|| PpIbRecvShared::new(&sessions[0]).map(Arc::new))
            .transpose()?;
        let (ib_send_gate_shared, send_gate_rx) = match send_gate_sock.as_ref() {
            Some(sock) => {
                let (s, rx) = PpIbSendGateShared::new(&sessions[0], sock)?;
                (Some(s), Some(rx))
            }
            None => (None, None),
        };
        let looped_recv_bus = (is_looped_pp && config.pp_stage() > 0)
            .then(|| Arc::new(LoopedRecvPlanBus::new(world_size)));

        let mut pp_loop_comms: Vec<Option<Comm>> = (0..world_size).map(|_| None).collect();
        let mut pp_loop_streams: Vec<Option<Stream>> = (0..world_size).map(|_| None).collect();
        if is_looped_pp {
            pp_loop_comms[0] = pp_loop_comm;
            pp_loop_streams[0] = pp_loop_stream;
        }
        let mut pp_send_comms: Vec<Option<Comm>> = (0..world_size).map(|_| None).collect();
        let mut pp_send_streams: Vec<Option<Stream>> = (0..world_size).map(|_| None).collect();
        pp_send_comms[0] = pp_send_comm;
        if config.pp_stage() + 1 < config.pp_size() {
            pp_send_streams[0] = Some(pp_send_stream);
        } else {
            drop(pp_send_stream);
        }

        let tp_barrier = Arc::new(Barrier::new(world_size));
        let graph_abort = Arc::new(AtomicBool::new(false));
        let recv_ok = Arc::new(AtomicBool::new(true));
        let lockstep_failed_gen = Arc::new(AtomicU64::new(0));
        let (init_tx, init_rx) = std_mpsc::channel::<Result<StageRankInit>>();
        let cmd_bus = Arc::new(StageCmdBus::new(world_size));
        let (all_done_tx, done_rx) = std_mpsc::channel::<RankDone>();
        let mut threads = Vec::with_capacity(world_size);

        for rank in 0..world_size {
            let spawn = StageRankSpawn {
                rank,
                world_size,
                sess: sessions.remove(0),
                tp_comm: tp_comms.remove(0),
                dcp_comm: dcp_comms.remove(0),
                pp_send_comm: pp_send_comms.remove(0),
                pp_loop_comm: pp_loop_comms.remove(0),
                pp_send_stream: pp_send_streams.remove(0),
                pp_loop_stream: pp_loop_streams.remove(0),
                ib_recv_shared: ib_recv_shared.clone(),
                ib_send_gate: if rank == 0 {
                    ib_send_gate_shared.clone()
                } else {
                    None
                },
                looped_recv_bus: looped_recv_bus.clone(),
                config: config.clone(),
                dspark_dir: dspark_dir.clone(),
                model_cfg: model_cfg.clone(),
                plan: plan.clone(),
                tp_barrier: Arc::clone(&tp_barrier),
                graph_abort: Arc::clone(&graph_abort),
                recv_ok: Arc::clone(&recv_ok),
                lockstep_failed_gen: Arc::clone(&lockstep_failed_gen),
                init_tx: init_tx.clone(),
                cmd_bus: Arc::clone(&cmd_bus),
                done_tx: all_done_tx.clone(),
            };
            let h = thread::Builder::new()
                .name(format!("onecat-pp{}-r{rank}", config.pp_stage()))
                .spawn(move || stage_rank_worker_main(spawn))
                .with_context(|| format!("failed to spawn PP stage rank {rank} thread"))?;
            threads.push(h);
        }
        drop(init_tx);
        drop(all_done_tx);

        let mut reports = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let rep = match init_rx
                .recv()
                .context("PP stage rank worker closed unexpectedly during init")
            {
                Ok(Ok(rep)) => rep,
                Ok(Err(e)) | Err(e) => {
                    cmd_bus.stop_ranks_of_failed_start(config.pp_stage(), &e, threads);
                    return Err(e);
                }
            };
            reports.push(rep);
        }
        reports.sort_by_key(|r| r.rank);

        let (mut recv_bytes_per_tok, mut recv_async_slot_bytes) = (0usize, 0usize);
        let ib_recv_worker = if config.pp_stage() > 0 {
            let (ring_ptrs, full_ptr, slot_bytes, bpt) = reports[0]
                .recv_ring_info
                .take()
                .ok_or_else(|| anyhow::anyhow!("rank 0 missing PP recv ring info"))?;
            let recv_comm = pp_recv_comm.ok_or_else(|| {
                anyhow::anyhow!("PP stage {} missing pp_recv_comm", config.pp_stage())
            })?;
            let shared = ib_recv_shared.as_ref().ok_or_else(|| {
                anyhow::anyhow!("PP stage {} missing ib_recv_shared", config.pp_stage())
            })?;
            let bind_sess = (dev0 != 0).then(|| Session::new(dev0)).transpose()?;
            recv_bytes_per_tok = bpt;
            recv_async_slot_bytes = slot_bytes;
            Some(PpIbRecvWorker::spawn(
                config.pp_stage(),
                bind_sess,
                recv_comm,
                pp_recv_stream,
                ring_ptrs,
                full_ptr,
                slot_bytes,
                0,
                recv_gate,
                Arc::clone(shared),
            )?)
        } else {
            drop(pp_recv_comm);
            drop(pp_recv_stream);
            None
        };
        let send_gate_parts = (send_gate_sock, ib_send_gate_shared.as_ref(), send_gate_rx);
        let ib_send_gate_worker = match send_gate_parts {
            (Some(sock), Some(shared), Some(rx)) => {
                let bind_sess = (dev0 != 0).then(|| Session::new(dev0)).transpose()?;
                Some(PpIbSendGateWorker::spawn(
                    config.pp_stage(),
                    bind_sess,
                    sock,
                    Arc::clone(shared),
                    rx,
                )?)
            }
            _ => None,
        };
        let looped_recv_planner = (is_looped_pp && config.pp_stage() > 0).then(|| {
            LoopedRecvPlanner::new(config.pp_stage(), recv_bytes_per_tok, recv_async_slot_bytes)
        });

        let pd_xfer_pool = if plan.scheduler.pd_role.is_disaggregated() {
            let mut kv_views = Vec::with_capacity(world_size);
            for r in &mut reports {
                let view = r.pd_kv_view.take().ok_or_else(|| {
                    anyhow::anyhow!(
                        "PP stage {} rank {} missing PdStageKvView",
                        config.pp_stage(),
                        r.rank
                    )
                })?;
                kv_views.push(view);
            }
            Some(PdStageXferPool::spawn(
                config.pp_stage(),
                &devices,
                kv_views,
            )?)
        } else {
            None
        };

        let report = build_stage_ready_report(&reports, plan.max_concurrency, boot_s);

        Ok(Self {
            cmd_bus,
            collector: Some(StageReplyCollector::new(done_rx, world_size)),
            ib_recv_worker,
            ib_recv_shared,
            ib_send_gate_worker,
            ib_send_gate_shared,
            looped_recv_planner,
            looped_recv_bus,
            pd_xfer_pool,
            recv_bytes_per_tok,
            recv_async_slot_bytes,
            next_step_seq: 0,
            next_async_recv_gen: 0,
            threads,
            has_vision_tower: reports.iter().all(|r| r.has_vision_tower),
            report,
        })
    }

    pub(super) fn take_reply_collector(&mut self) -> Result<StageReplyCollector> {
        self.collector
            .take()
            .ok_or_else(|| anyhow::anyhow!("LocalPpStagePool reply collector already taken"))
    }

    pub(super) fn ib_recv_shared(&self) -> Option<Arc<PpIbRecvShared>> {
        self.ib_recv_shared.clone()
    }

    pub(super) fn pd_xfer_pool(&self) -> Option<Arc<PdStageXferPool>> {
        self.pd_xfer_pool.clone()
    }

    pub(super) fn abort_ib_recv(&self, msg: &str) {
        if let Some(ref shared) = self.ib_recv_shared {
            shared.abort(msg);
        }
        if let Some(ref shared) = self.ib_send_gate_shared {
            shared.abort(msg);
        }
    }

    /// Non-blocking submission: immediately posts upstream IB `ncclRecv` onto `PpIbRecvWorker`
    /// (Stages `1..PP-1`) and enqueues the step across all local TP rank threads without blocking.
    pub(super) fn submit_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<u32> {
        let mb_id = frame.micro_batch_id;
        let step_seq = self.next_step_seq;
        self.next_step_seq = self.next_step_seq.wrapping_add(1);
        let async_recv_gen = if let (Some(planner), Some(bus), Some(recv_w)) = (
            &mut self.looped_recv_planner,
            &self.looped_recv_bus,
            &self.ib_recv_worker,
        ) {
            planner.plan_and_post(step_seq, &frame, &self.report, recv_w, bus)?;
            None
        } else if let Some(ref recv_w) = self.ib_recv_worker {
            let (_, xfer_tokens, is_async) = resolve_step_graph_and_xfer(
                &frame,
                |b| self.report.captured_buckets.contains(&b),
                |vb, vk| self.report.captured_verify_shapes.contains(&(vb, vk)),
            );
            let nbytes = (xfer_tokens.max(0) as usize) * self.recv_bytes_per_tok;
            let use_async = is_async && nbytes > 0 && nbytes <= self.recv_async_slot_bytes;
            let agen = if use_async {
                let g = self.next_async_recv_gen;
                self.next_async_recv_gen = self.next_async_recv_gen.wrapping_add(1);
                Some(g)
            } else {
                None
            };
            recv_w.post_recv(step_seq, nbytes, agen, should_gate_prefill_ib(nbytes))?;
            agen
        } else {
            None
        };
        self.cmd_bus.push(StageRankCmd::Step {
            step_seq,
            async_recv_gen,
            frame,
        })?;
        Ok(mb_id)
    }

    pub(super) fn collect_local_step(&mut self) -> Result<StageStepReply> {
        self.collector
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("LocalPpStagePool reply collector already taken"))?
            .collect_next()
    }

    pub(super) fn execute_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<StageStepReply> {
        let _ = self.submit_local_step(frame)?;
        self.collect_local_step()
    }

    pub(super) fn shutdown(&mut self) {
        if let Some(pd_pool) = self.pd_xfer_pool.take() {
            pd_pool.shutdown();
        }
        if let Some(mut recv_w) = self.ib_recv_worker.take() {
            recv_w.shutdown();
        }
        if let Some(mut send_w) = self.ib_send_gate_worker.take() {
            send_w.shutdown();
        }
        self.cmd_bus.shutdown();
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for LocalPpStagePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn stage_rank_worker_main(sp: StageRankSpawn) {
    let init_res = init_pp_stage_runner(
        sp.rank,
        sp.world_size,
        &sp.sess,
        sp.tp_comm.as_ref(),
        sp.dcp_comm,
        sp.pp_send_comm,
        sp.pp_loop_comm,
        &sp.config,
        sp.dspark_dir.as_deref(),
        &sp.model_cfg,
        &sp.plan,
        &sp.tp_barrier,
        &sp.graph_abort,
    );
    let (mut runner, graph_cache, mut sampler_bufs, mut state_slab, report) = match init_res {
        Ok(ok) => ok,
        Err(e) => {
            if let Some(ref shared) = sp.ib_recv_shared {
                shared.abort(&e.to_string());
            }
            let _ = sp.init_tx.send(Err(e));
            return;
        }
    };
    let mut async_state = match StageAsyncState::new(&sp.sess, sp.model_cfg.family.uses_looped_pp())
    {
        Ok(st) => st,
        Err(e) => {
            if let Some(ref shared) = sp.ib_recv_shared {
                shared.abort(&e.to_string());
            }
            let _ = sp.init_tx.send(Err(e));
            return;
        }
    };
    if sp.init_tx.send(Ok(report)).is_err() {
        return;
    }

    let stream = sp.sess.compute_stream();
    let raw_send_stream = sp.pp_send_stream.as_ref().map(Stream::raw);
    let raw_loop_stream = sp.pp_loop_stream.as_ref().map(Stream::raw);
    let vocab_size = sp.model_cfg.vocab_size as i32;
    let mut next_cmd_seq = 0u64;
    let mut lockstep_gen = 0u64;
    while let Some(cmd) = sp.cmd_bus.recv(&mut next_cmd_seq) {
        match cmd {
            StageRankCmd::Shutdown => break,
            StageRankCmd::Step {
                step_seq,
                async_recv_gen,
                frame,
            } => {
                let res = execute_pp_stage_runner_step(
                    &mut runner,
                    sp.rank,
                    sp.world_size,
                    &sp.sess,
                    sp.tp_comm.as_ref(),
                    &graph_cache,
                    &mut sampler_bufs,
                    &mut state_slab,
                    &mut async_state,
                    &sp.tp_barrier,
                    &sp.recv_ok,
                    &sp.lockstep_failed_gen,
                    &mut lockstep_gen,
                    step_seq,
                    async_recv_gen,
                    sp.ib_recv_shared.as_deref(),
                    sp.ib_send_gate.as_deref(),
                    sp.looped_recv_bus.as_deref(),
                    &frame,
                    vocab_size,
                    stream,
                    raw_send_stream,
                    raw_loop_stream,
                );
                if res.is_err() {
                    abort_tp_group(sp.rank, sp.tp_comm.as_ref());
                }
                if sp.done_tx.send((sp.rank, res)).is_err() {
                    break;
                }
            }
        }
    }
    let _ = stream_sync(stream);
    if let Some(s) = raw_send_stream {
        let _ = stream_sync(s);
    }
    if let Some(s) = raw_loop_stream {
        let _ = stream_sync(s);
    }
    drop(sp.pp_send_stream);
    drop(sp.pp_loop_stream);
}

#[cfg(test)]
#[path = "reply_collector_tests.rs"]
mod reply_collector_tests;

#[cfg(test)]
#[path = "sim_pool.rs"]
mod sim_pool;
