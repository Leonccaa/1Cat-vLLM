// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Host KV hot-slot hand-off around Prefill Lane chunks.

use super::*;
use crate::engine::hostkv_lend::HostKvLend;
use crate::engine::hostkv_progress::Progress;
use crate::engine::lane_worker::{LaneAck, LaneCmd};
use onecat_plan::PrefillLanePlan;

const RANKS: usize = 2;

fn lane_cfg() -> (SchedulerRebuildConfig, PrefillLanePlan) {
    let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 << 30, RANKS, true, 8, true);
    plan.chunk_full = 512;
    plan.chunk_restricted = 512;
    let mut cfg = large_prefill_cfg(RANKS);
    cfg.max_concurrency = 8;
    cfg.max_context = 4096;
    cfg.prefill_chunk = 512;
    cfg.prefill_lane = Some(plan.clone());
    (cfg, plan)
}

/// The coordinator side of the pump, with every rank reply scripted by the test.
struct Rig {
    sched: ContinuousScheduler,
    shared: Arc<SharedState>,
    history: Option<Progress>,
    pool: Option<LaneWorkerPool>,
    main_txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    main_cmds: Vec<std_mpsc::Receiver<WorkerCmd>>,
    main_done: Vec<std_mpsc::Sender<Result<WorkerResult>>>,
    main_rxs: Vec<std_mpsc::Receiver<Result<WorkerResult>>>,
    lane_cmds: Vec<std_mpsc::Receiver<LaneCmd>>,
    lane_done: Vec<std_mpsc::Sender<LaneAck>>,
    pending: VecDeque<PendingAck>,
    deferred: Option<(Arc<MtpSyncInput>, bool)>,
    dirty: MainStreamDirty,
    metrics: LoopMetrics,
    outputs: Vec<tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>>,
}

impl Rig {
    fn new(extra_slots: usize) -> Self {
        let (cfg, plan) = lane_cfg();
        let (main_txs, main_cmds) = (0..RANKS).map(|_| std_mpsc::channel()).unzip();
        let (main_done, main_rxs) = (0..RANKS).map(|_| std_mpsc::channel()).unzip();
        let (lane_txs, lane_cmds) = (0..RANKS).map(|_| std_mpsc::channel()).unzip();
        let (lane_done, lane_rxs) = (0..RANKS).map(|_| std_mpsc::channel()).unzip();
        let mut pool = LaneWorkerPool::from_test_channels(plan, lane_txs, lane_rxs, vec![]);
        pool.hostkv_lend = HostKvLend::new(extra_slots);
        Self {
            sched: cfg.build(2048, 64, 0, 65, 0, 0, 0, 0),
            shared: Arc::new(SharedState::new(EngineStats::default())),
            history: None,
            pool: Some(pool),
            main_txs,
            main_cmds,
            main_done,
            main_rxs,
            lane_cmds,
            lane_done,
            pending: VecDeque::new(),
            deferred: None,
            dirty: MainStreamDirty::default(),
            metrics: LoopMetrics::new(),
            outputs: Vec::new(),
        }
    }

    fn submit(&mut self, id: u64) -> CancellationToken {
        let (cancel, rx) = push_cancelable_req(&self.shared, id, vec![id as i32; 2049], 1);
        self.outputs.push(rx);
        drain_incoming_fast(&self.shared, &mut self.sched);
        cancel
    }

    /// Same sequence as `pump_lane!`. `can_drain == false` models a Main step in flight.
    fn pump(&mut self, can_drain: bool) -> bool {
        let mut ctx = LanePumpCtx {
            lane_pool: &mut self.pool,
            scheduler: &mut self.sched,
            metrics: &mut self.metrics,
            shared: &self.shared,
            worker_txs: &self.main_txs,
            worker_done_rxs: &self.main_rxs,
            pending_acks: &mut self.pending,
            deferred_mtp_sync: &mut self.deferred,
            main_dirty: &mut self.dirty,
        };
        let opts = LanePumpOpts {
            allow_admit: true,
            allow_demote: false,
            primary_reserved: false,
            main_has_in_flight: !can_drain,
            can_drain_primary: can_drain,
        };
        poll_completions(
            &mut ctx,
            self.history.as_mut(),
            &PendingControls::default(),
            &lane_cfg().0,
        )
        .is_ok()
            && pump_prefill_lane(&mut ctx, opts)
            && return_when_idle(&mut ctx, can_drain)
    }

    fn main_synced(&self) {
        for tx in &self.main_done {
            tx.send(Ok(WorkerResult::Synced)).unwrap();
        }
    }

    fn lane_acks(&self, acks: [LaneAck; RANKS]) {
        for (tx, ack) in self.lane_done.iter().zip(acks) {
            tx.send(ack).unwrap();
        }
    }

    /// Commands seen by every Main rank since the last call.
    fn main_log(&self) -> Vec<&'static str> {
        let mut logs = self.main_cmds.iter().map(|rx| {
            rx.try_iter()
                .map(|cmd| match cmd {
                    WorkerCmd::HostKvLend(true, _) => "lend",
                    WorkerCmd::HostKvLend(false, _) => "return",
                    WorkerCmd::MtpSync { .. } => "sync",
                    WorkerCmd::DrainPrimary(_) => "drain",
                    _ => "other",
                })
                .collect::<Vec<_>>()
        });
        let first = logs.next().unwrap();
        assert!(logs.all(|l| l == first), "ranks diverged");
        first
    }

    fn lane_log(&self) -> Vec<&'static str> {
        let mut logs = self.lane_cmds.iter().map(|rx| {
            rx.try_iter()
                .map(|cmd| match cmd {
                    LaneCmd::ExecuteChunk { .. } => "chunk",
                    LaneCmd::Quiesce => "quiesce",
                    _ => "other",
                })
                .collect::<Vec<_>>()
        });
        let first = logs.next().unwrap();
        assert!(logs.all(|l| l == first), "lane ranks diverged");
        first
    }

    fn state(&self) -> Option<HostKvLend> {
        self.pool.as_ref().map(|p| p.hostkv_lend)
    }

    /// Lends the slots and leaves one chunk in flight.
    fn lent_with_chunk() -> (Self, CancellationToken) {
        let mut rig = Self::new(8);
        let cancel = rig.submit(1);
        rig.main_synced();
        assert!(rig.pump(true));
        assert_eq!(rig.main_log(), ["lend"]);
        assert_eq!(rig.lane_log(), ["chunk"]);
        assert_eq!(rig.state(), Some(HostKvLend::Lent));
        (rig, cancel)
    }
}

fn enable_history(scheduler: &mut ContinuousScheduler) {
    use onecat_hostkv::{draft::DraftWindow, prefix::Budget};
    scheduler
        .enable_hostkv(
            RANKS,
            Budget {
                pages_per_owner: 2048,
                index_bytes: 16,
                state_bytes: 64,
                prefix_bytes: 16384,
            },
            None,
            DraftWindow { pages: 0 },
            true,
        )
        .unwrap();
}

#[test]
fn lane_checkpoint_reaches_history_in_the_admission_poll() {
    let mut rig = Rig::new(0);
    let (mut cfg, _) = lane_cfg();
    cfg.has_gdn = true;
    cfg.model_family = ModelFamily::Qwen4Moe;
    rig.sched = cfg
        .build(2048, 64, 4, 65, 0, 0, 0, 0)
        .with_hybrid_checkpoint_level(onecat_kv::HybridCheckpointLevel::Minimal)
        .with_hostkv_main_window(Some(2048));
    enable_history(&mut rig.sched);
    rig.history = Progress::start(&rig.sched, &rig.main_txs, &rig.shared);
    let _cancel = rig.submit(1);
    // The first 2,048 prompt tokens arrive as four 512-token chunks.
    for _ in 0..4 {
        assert!(rig.pump(true));
        assert_eq!(rig.lane_log(), ["chunk"]);
        assert!(!rig.history.as_ref().unwrap().in_flight());
        rig.lane_acks([LaneAck::Ok, LaneAck::Ok]);
    }
    // No second poll between consuming the last Lane reply and admitting work.
    // The new checkpoint must already be visible to the RAM wait/save decision.
    assert!(rig.pump(true));
    assert!(rig.history.as_ref().unwrap().in_flight());
}

#[test]
fn lending_after_release_sends_retired_binding_before_draining_dirty_slots() {
    let mut rig = Rig::new(8);
    enable_history(&mut rig.sched);
    let (id, slot, _, _, _) = rig.sched.alloc_temp_embed_seq(7).unwrap();
    let old = rig.sched.hostkv_take_bindings(false).unwrap();
    assert_eq!(old.len(), 1);
    assert_ne!(old[0].generation, 0);
    rig.sched.free_temp_embed_seq(id, slot);
    rig.submit(1);
    rig.main_synced(); // The temporary GDN slot is retired first.
    rig.main_synced(); // Then the KV slots move.
    assert!(rig.pump(true));
    for rx in &rig.main_cmds {
        assert!(matches!(rx.try_recv(), Ok(WorkerCmd::DrainPrimary(_))));
        let WorkerCmd::HostKvLend(true, changes) = rx.try_recv().unwrap() else {
            panic!("expected to transfer slots before dispatching a Lane chunk");
        };
        let fresh = changes.iter().find(|b| b.block == old[0].block).unwrap();
        assert_ne!(fresh.generation, old[0].generation);
    }
    assert_eq!(rig.lane_log(), ["chunk"]);
}

#[test]
fn native_lane_failure_does_not_request_quiesce() {
    let mut rig = Rig::new(0);
    let cancel = rig.submit(1);
    assert!(rig.pump(true));
    assert_eq!(rig.lane_log(), ["chunk"]);
    cancel.cancel();
    rig.lane_acks([LaneAck::Ok, LaneAck::Ok]);
    assert!(rig.pump(true));
    assert!(!rig.sched.has_active_lane_jobs());
    rig.submit(2);
    rig.main_synced();
    assert!(rig.pump(true));
    // The cancelled job's state slot is the only reason to stop Main.
    assert_eq!(rig.main_log(), ["drain"]);
    assert_eq!(rig.lane_log(), ["chunk"]);
    rig.lane_acks([LaneAck::Ok, LaneAck::Err(anyhow::anyhow!("lane fault"))]);
    assert!(rig.pump(true));
    assert!(rig.pool.is_none() && rig.lane_log().is_empty());
    assert!(rig.main_log().is_empty());
}

#[test]
fn even_without_extra_slots_hostkv_requires_proof_that_lane_drained() {
    let mut rig = Rig::new(0);
    rig.sched = rig.sched.with_hostkv_main_window(Some(256));
    let _cancel = rig.submit(1);
    assert!(rig.pump(true));
    assert_eq!(rig.lane_log(), ["chunk"]);
    assert!(rig.main_log().is_empty());

    let fault = || LaneAck::Err(anyhow::anyhow!("lane fault"));
    rig.lane_acks([fault(), LaneAck::Ok]);
    rig.lane_acks([fault(), LaneAck::Ok]);
    assert!(!rig.pump(true));
    assert_eq!(rig.lane_log(), ["quiesce"]);
    assert!(rig.main_log().is_empty());
    assert_eq!(rig.state(), Some(HostKvLend::Failed { drained: false }));
    assert_eq!(rig.sched.waiting_count(), 0);
}

#[test]
fn slots_leave_before_the_first_chunk_and_return_with_main_idle() {
    let (mut rig, cancel) = Rig::lent_with_chunk();
    rig.lane_acks([LaneAck::Ok, LaneAck::Ok]);
    assert!(rig.pump(true));
    assert_eq!(rig.lane_log(), ["chunk"]);
    // A cancelled job keeps the slots until its chunk finishes on every rank.
    cancel.cancel();
    rig.lane_done[0].send(LaneAck::Ok).unwrap();
    assert!(rig.pump(true));
    assert!(rig.main_log().is_empty());
    rig.lane_done[1].send(LaneAck::Ok).unwrap();
    rig.main_synced();
    assert!(rig.pump(true));
    assert_eq!(rig.main_log(), ["return"]);
    assert_eq!(rig.state(), Some(HostKvLend::Home));
    assert!(!rig.sched.has_active_lane_jobs() && !rig.sched.has_work());
    // The next busy period lends again.
    rig.submit(2);
    rig.main_synced();
    rig.main_synced();
    assert!(rig.pump(true));
    assert_eq!(rig.main_log(), ["drain", "lend"]);
}

#[test]
fn both_moves_wait_for_main_and_collect_its_replies_first() {
    let mut rig = Rig::new(8);
    let cancel = rig.submit(1);
    assert!(rig.pump(false));
    assert!(rig.main_log().is_empty() && rig.lane_log().is_empty());
    assert!(rig.sched.has_pending_lane_work());
    // The deferred draft sync goes out ahead of the hand-off.
    let sync = MtpSyncInput {
        num_seqs: 1,
        mtp_steps: 1,
        sync_tokens: vec![1; 2],
        accept_indices: vec![1],
        mtp_seq_slots: vec![0],
        bucket_size: Some(1),
    };
    rig.deferred = Some((Arc::new(sync), true));
    rig.main_synced();
    rig.main_synced();
    assert!(rig.pump(true));
    assert_eq!(rig.main_log(), ["sync", "lend"]);
    assert_eq!(rig.lane_log(), ["chunk"]);

    cancel.cancel();
    rig.lane_acks([LaneAck::Ok, LaneAck::Ok]);
    assert!(rig.pump(false));
    assert!(!rig.sched.has_active_lane_jobs());
    assert!(rig.main_log().is_empty());
    assert_eq!(rig.state(), Some(HostKvLend::Lent));
    rig.pending.push_back(PendingAck::MtpSyncAll);
    rig.main_synced();
    rig.main_synced();
    assert!(rig.pump(true));
    assert_eq!(rig.main_log(), ["return"]);
    assert!(rig.pending.is_empty());
    assert!(rig.main_rxs.iter().all(|rx| rx.try_recv().is_err()));
}

#[test]
fn one_rank_refusing_the_loan_never_starts_the_lane() {
    let mut rig = Rig::new(8);
    rig.submit(1);
    rig.main_done[0]
        .send(Err(anyhow::anyhow!("write-back failed")))
        .unwrap();
    rig.main_done[1].send(Ok(WorkerResult::Synced)).unwrap();
    assert!(!rig.pump(true));
    assert!(rig.lane_log().is_empty());
    assert_eq!(rig.state(), Some(HostKvLend::Home));
    assert!(rig.main_rxs.iter().all(|rx| rx.try_recv().is_err()));
}

#[test]
fn failed_lane_returns_the_slots_once_every_rank_drained() {
    let (mut rig, _cancel) = Rig::lent_with_chunk();
    rig.lane_acks([LaneAck::Err(anyhow::anyhow!("lane fault")), LaneAck::Ok]);
    rig.lane_acks([LaneAck::Ok, LaneAck::Ok]);
    // Main is mid-step, so the stopped Lane keeps the slots for now.
    assert!(rig.pump(false));
    assert_eq!(rig.lane_log(), ["quiesce"]);
    assert_eq!(rig.state(), Some(HostKvLend::Failed { drained: true }));
    assert!(rig.main_log().is_empty());
    assert_eq!(rig.sched.waiting_count(), 1);
    rig.main_synced();
    assert!(rig.pump(true));
    assert_eq!(rig.main_log(), ["return"]);
    assert!(rig.pool.is_none());
    // The request continues on Main.
    assert!(matches!(
        rig.sched.schedule_next(),
        Some(ScheduledWork::Standard(_))
    ));
}

#[test]
fn undrained_lane_failure_stops_the_engine_instead_of_reusing_slots() {
    let (mut rig, _cancel) = Rig::lent_with_chunk();
    let _waiting = rig.submit(2);
    let fault = || LaneAck::Err(anyhow::anyhow!("lane fault"));
    rig.lane_acks([fault(), LaneAck::Ok]);
    rig.lane_acks([fault(), LaneAck::Ok]);
    assert!(!rig.pump(true));
    assert_eq!(rig.state(), Some(HostKvLend::Failed { drained: false }));
    assert!(rig.main_log().is_empty());
    assert_eq!(rig.lane_log(), ["quiesce"]);
}

/// Runs the real coordinator with one short and one long request. The long one is cancelled
/// inside its first Lane chunk, which finishes while Main is about to start a decode chain.
/// The cancelled job's released state slot ends that chain, so the return follows right after.
#[test]
fn decode_chain_does_not_hold_back_the_return() {
    let (mut cfg, plan) = lane_cfg();
    cfg.allow_prefix_reuse_base = false;
    cfg.tp_size = 1;
    let sched = cfg.build(2048, 64, 0, 65, 0, 0, 0, 0);
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let (_short, mut short_out) = push_cancelable_req(&shared, 1, vec![1; 17], 12);
    let (long, _long_out) = push_cancelable_req(&shared, 2, vec![1; 2049], 1);

    let (prefilled_tx, prefilled_rx) = std_mpsc::channel::<()>();
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel();
    let main = thread::spawn(move || {
        let mut log = Vec::new();
        while let Ok(cmd) = cmd_rx.recv() {
            let tokens = |n: i32, lookahead_launched| WorkerResult::Tokens {
                tokens: vec![11; n as usize],
                logprobs: None,
                lookahead_launched,
            };
            let reply = match cmd {
                WorkerCmd::HostKvLend(lending, _) => {
                    log.push(if lending { "lend" } else { "return" });
                    WorkerResult::Synced
                }
                WorkerCmd::Step(step) => {
                    log.push(match (step.input.is_pure_decode, step.lookahead) {
                        (false, _) => "prefill",
                        (true, None) => "decode",
                        (true, Some(_)) => "decode+chain",
                    });
                    tokens(step.input.num_seqs, step.lookahead.is_some())
                }
                WorkerCmd::ContinueLookahead {
                    next_lookahead,
                    batch_size,
                } => {
                    log.push(if next_lookahead.is_some() {
                        "chain"
                    } else {
                        "chain end"
                    });
                    tokens(batch_size, next_lookahead.is_some())
                }
                WorkerCmd::DrainPrimary(_) => WorkerResult::Synced,
                _ => break,
            };
            let prefilled = log.last() == Some(&"prefill");
            if done_tx.send(Ok(reply)).is_err() {
                break;
            }
            if prefilled {
                let _ = prefilled_tx.send(());
            }
        }
        log
    });

    let (lane_tx, lane_rx) = std_mpsc::channel::<LaneCmd>();
    let (ack_tx, ack_rx) = std_mpsc::channel();
    let lane = thread::spawn(move || {
        while let Ok(LaneCmd::ExecuteChunk { .. }) = lane_rx.recv() {
            // Let the coordinator reach the decode dispatch, which waits for this chunk.
            let _ = prefilled_rx.recv();
            thread::sleep(Duration::from_millis(50));
            long.cancel();
            let _ = ack_tx.send(LaneAck::Ok);
        }
    });
    let mut pool =
        LaneWorkerPool::from_test_channels(plan, vec![lane_tx], vec![ack_rx], vec![lane]);
    pool.hostkv_lend = HostKvLend::new(8);

    let coord_shared = Arc::clone(&shared);
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            cfg,
            coord_shared,
            test_tokenizer(),
            vec![cmd_tx],
            vec![done_rx],
            vec![8],
            Vec::new(),
            0,
            4096,
            Some(pool),
        );
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    while !matches!(short_out.try_recv(), Ok(out) if out.finish_reason.is_some()) {
        assert!(Instant::now() < deadline, "short request did not finish");
        thread::sleep(Duration::from_millis(1));
    }
    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    coord.join().unwrap();
    let log = main.join().unwrap();
    assert_eq!(
        log[..5],
        ["lend", "prefill", "decode+chain", "chain end", "return"],
        "{log:?}"
    );
    assert!(log[5..].contains(&"chain"), "{log:?}");
}
