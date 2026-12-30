// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The real coordinator loop with a Prefill Lane in a small block pool. Two simulated ranks
//! answer Main at once. Lane chunks can be held back, rank by rank.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::thread::{self, JoinHandle};

use onecat_plan::{ModelFamily, PrefillLanePlan, SchedulePolicyKind, SchedulerPolicyConfig};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use super::super::lane_worker::{LaneAck, LaneCmd, notify_lane_rank_done};
use super::*;
use crate::engine::EngineStats;
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenOutput,
};

const RANKS: usize = 2;
const BLOCKS: usize = 1024;
const LENGTH: FinishReason = FinishReason::Length;

/// Blocks of the pool that are on the GPU. All of them, or a quarter as in the unified tier.
#[derive(Clone, Copy, Debug)]
enum Hot {
    All,
    Quarter,
}

struct Rig {
    name: String,
    shared: Arc<SharedState>,
    txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    threads: Vec<JoinHandle<()>>,
    /// Main steps and Lane chunks that rank 0 got.
    first: Arc<AtomicUsize>,
    steps: Arc<AtomicUsize>,
    chunks: Arc<AtomicUsize>,
    /// Chunks each rank may answer, unless all may pass.
    passes: Vec<Arc<AtomicUsize>>,
    open: Arc<AtomicBool>,
    clients: Vec<(CancellationToken, UnboundedReceiver<TokenOutput>, usize)>,
}

fn tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

impl Rig {
    fn new(hot: Hot, open: bool) -> Self {
        Self::with_limit(hot, open, 4, SchedulePolicyKind::default())
    }

    fn with_limit(
        hot: Hot,
        open: bool,
        max_concurrency: usize,
        schedule_policy: SchedulePolicyKind,
    ) -> Self {
        let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 << 30, RANKS, true, 8, true);
        plan.min_prompt_tokens = 2048;
        plan.chunk_full = 2048;
        plan.chunk_restricted = 512;
        let cfg = SchedulerRebuildConfig {
            block_size: 16,
            max_concurrency,
            prefill_chunk: 2048,
            max_context: BLOCKS * 16,
            vocab_size: 64,
            hidden_size: 4,
            allow_prefix_reuse_base: false,
            has_gdn: false,
            model_family: ModelFamily::Qwen35Dense,
            hicache_cpu_gb: 0.0,
            spec_dynamic: false,
            configured_mtp_steps: 0,
            uses_ngram_drafter: false,
            tp_size: RANKS,
            dcp_size: 1,
            eos_token_ids: vec![63],
            prefill_lane: Some(plan.clone()),
            scheduler_policy: SchedulerPolicyConfig {
                schedule_policy,
                ..Default::default()
            },
        };
        let hot = match hot {
            Hot::All => BLOCKS,
            Hot::Quarter => BLOCKS / 4,
        };
        let sched = cfg.build_tiered(BLOCKS, hot, 0, 32, 0, 33, 0, 0, 0, 0, 0);
        let count = || Arc::new(AtomicUsize::new(0));
        static RIGS: AtomicUsize = AtomicUsize::new(0);
        let mut rig = Self {
            name: format!("coord-{}", RIGS.fetch_add(1, Ordering::Relaxed)),
            shared: Arc::new(SharedState::new(EngineStats::default())),
            txs: Vec::new(),
            threads: Vec::new(),
            first: count(),
            steps: count(),
            chunks: count(),
            passes: (0..RANKS).map(|_| count()).collect(),
            open: Arc::new(AtomicBool::new(open)),
            clients: Vec::new(),
        };
        let mut done = Vec::new();
        for rank in 0..RANKS {
            let (tx, rx) = std_mpsc::channel();
            let (done_tx, done_rx) = std_mpsc::channel();
            let (steps, first) = (rig.steps.clone(), rig.first.clone());
            rig.threads.push(thread::spawn(move || {
                main_rank(rank, &rx, &done_tx, &steps, &first)
            }));
            rig.txs.push(tx);
            done.push(done_rx);
        }
        let (wake, pending) = (Arc::new(OnceLock::new()), count());
        let (mut lane_txs, mut acks, mut lanes) = (Vec::new(), Vec::new(), Vec::new());
        for rank in 0..RANKS {
            let (tx, rx) = std_mpsc::channel();
            let (ack_tx, ack_rx) = std_mpsc::channel();
            let (wake, pending, open) = (wake.clone(), pending.clone(), rig.open.clone());
            let (pass, chunks) = (rig.passes[rank].clone(), rig.chunks.clone());
            lanes.push(thread::spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    let chunk = match cmd {
                        LaneCmd::Shutdown => break,
                        LaneCmd::ExecuteChunk { .. } => true,
                        _ => false,
                    };
                    if chunk {
                        if rank == 0 {
                            chunks.fetch_add(1, Ordering::AcqRel);
                        }
                        let take = |n: usize| n.checked_sub(1);
                        while !open.load(Ordering::Acquire)
                            && pass
                                .fetch_update(Ordering::AcqRel, Ordering::Acquire, take)
                                .is_err()
                        {
                            thread::sleep(Duration::from_millis(1));
                        }
                    }
                    if ack_tx.send(LaneAck::Ok).is_err() {
                        break;
                    }
                    if chunk {
                        notify_lane_rank_done(&pending, &wake);
                    }
                }
            }));
            lane_txs.push(tx);
            acks.push(ack_rx);
        }
        let pool = LaneWorkerPool::from_test_channels_with_wake(
            plan, lane_txs, acks, lanes, wake, pending,
        );
        let (shared, txs) = (rig.shared.clone(), rig.txs.clone());
        let coordinator = thread::Builder::new()
            .name(rig.name.clone())
            .spawn(move || {
                coordinator_loop(
                    sched,
                    cfg,
                    shared,
                    tokenizer(),
                    txs,
                    done,
                    vec![1, 2, 4],
                    Vec::new(),
                    0,
                    (BLOCKS * 16) as i32,
                    Some(pool),
                );
            });
        rig.threads.insert(0, coordinator.unwrap());
        rig
    }

    /// All prompts reach the coordinator in one wake-up. Returns the index of the first.
    fn ask(&mut self, requests: &[(usize, usize)]) -> usize {
        let first = self.clients.len();
        let mut queue = self.shared.incoming.lock();
        for &(len, max_tokens) in requests {
            let (tx, rx) = unbounded_channel();
            let cancel = CancellationToken::new();
            queue.push(GenerateRequest {
                lora_adapter: None,
                id: self.clients.len() as u64 + 1,
                prompt_tokens: vec![self.clients.len() as i32 + 1; len],
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                cancel: cancel.clone(),
                tx,
            });
            self.clients.push((cancel, rx, 0));
        }
        self.shared.has_incoming.store(true, Ordering::Release);
        self.shared
            .incoming_reqs
            .store(queue.len(), Ordering::Release);
        self.shared.wake.notify_one();
        first
    }

    fn steps(&self) -> usize {
        self.steps.load(Ordering::Acquire)
    }

    fn chunks(&self) -> usize {
        self.chunks.load(Ordering::Acquire)
    }

    // The input queue empties before admission. With Full held, an awake reply
    // in the next iteration confirms that the scheduler has seen these prompts.
    fn wait_for_admission(&self) {
        self.until("input drain", |r| {
            r.shared.incoming_reqs.load(Ordering::Acquire) == 0
        });
        let (reply_tx, rx) = std_mpsc::channel();
        self.shared
            .push_control_cmd(super::super::types::ControlCmd::Wake { reply_tx })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
    }

    fn until(&self, what: &str, mut ok: impl FnMut(&Self) -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !ok(self) {
            let (steps, chunks) = (self.steps(), self.chunks());
            assert!(
                Instant::now() < end,
                "{what}: stopped at {steps} steps, {chunks} chunks"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// The end of a request, if it is there, and checks that as many tokens arrived as it says.
    fn end(&mut self, at: usize) -> Option<(FinishReason, usize, usize)> {
        let (_, rx, got) = &mut self.clients[at];
        while let Ok(o) = rx.try_recv() {
            *got += usize::from(o.token_id >= 0);
            if let Some(reason) = o.finish_reason {
                assert_eq!(*got, o.completion_tokens, "tokens sent and counted");
                return Some((reason, o.prompt_tokens, o.completion_tokens));
            }
        }
        None
    }

    fn wait_end(&mut self, at: usize) -> (FinishReason, usize, usize) {
        let limit = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(end) = self.end(at) {
                return end;
            }
            let (steps, chunks) = (self.steps(), self.chunks());
            assert!(
                Instant::now() < limit,
                "request {at} never ended: {steps} steps, {chunks} chunks"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn finish(mut self) {
        self.open.store(true, Ordering::Release);
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.wake.notify_all();
        self.threads.remove(0).join().unwrap();
        for tx in &self.txs {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        for t in self.threads.drain(..) {
            t.join().unwrap();
        }
    }
}

/// CPU time of a thread, or none where the system does not tell.
fn cpu_ns(thread: &str) -> Option<u64> {
    let tasks = std::fs::read_dir("/proc/self/task").ok()?;
    let named = tasks.flatten().filter(|t| {
        std::fs::read_to_string(t.path().join("comm")).is_ok_and(|c| c.trim() == thread)
    });
    let ran = named.map(|t| std::fs::read_to_string(t.path().join("schedstat")).ok());
    ran.map(|s| s?.split(' ').next()?.parse::<u64>().ok()).sum()
}

/// A short prompt waits for blocks while the only chunk is out: nothing to do but wait for it.
#[test]
fn the_coordinator_sleeps_until_the_chunk_is_back() {
    let mut rig = Rig::new(Hot::All, false);
    rig.ask(&[(7200, 8), (7200, 8), (1984, 8)]);
    rig.until("a chunk", |r| r.chunks() == 1);
    let (wall, before) = (Instant::now(), cpu_ns(&rig.name));
    thread::sleep(Duration::from_millis(400));
    let busy = cpu_ns(&rig.name)
        .zip(before)
        .map(|(now, then)| (now - then) as f64 / wall.elapsed().as_nanos() as f64);
    assert_eq!((rig.steps(), rig.chunks()), (0, 1));
    assert!(busy.is_none_or(|b| b < 0.5), "busy {busy:?}");
    rig.open.store(true, Ordering::Release);
    for (at, len) in [7200, 7200, 1984].into_iter().enumerate() {
        assert_eq!(rig.wait_end(at), (LENGTH, len, 8));
    }
    rig.finish();
}

fn main_rank(
    rank: usize,
    rx: &std_mpsc::Receiver<WorkerCmd>,
    done: &std_mpsc::Sender<Result<WorkerResult>>,
    steps: &AtomicUsize,
    first: &AtomicUsize,
) {
    let mut word = 0;
    while let Ok(cmd) = rx.recv() {
        let reply = match cmd {
            WorkerCmd::Shutdown => break,
            WorkerCmd::DrainPrimary(_) | WorkerCmd::SyncTieredKv { .. } => WorkerResult::Synced,
            WorkerCmd::Step(step) => {
                let mut tokens = Vec::new();
                if rank == 0 {
                    if steps.load(Ordering::Relaxed) == 0 {
                        first.store(step.input.token_ids[0] as usize, Ordering::Release);
                    }
                    steps.fetch_add(1, Ordering::AcqRel);
                    for _ in 0..step.input.num_seqs {
                        // No short period, or the repetition guard ends the request.
                        word += 1;
                        tokens.push(1 + (7 * word + word / 61) % 61);
                    }
                }
                WorkerResult::Tokens {
                    tokens,
                    logprobs: None,
                    lookahead_launched: false,
                }
            }
            _ => continue,
        };
        if done.send(Ok(reply)).is_err() {
            break;
        }
    }
}

/// Two long prompts hold 900 blocks for the Lane and leave 124 to a short one. At 124 blocks it
/// is one short of admission. With most of the pool behind the GPU, no chunk runs beside Main
/// either, so the Lane has to go on alone.
#[test]
fn a_short_prompt_that_does_not_fit_never_stops_the_lane() {
    for hot in [Hot::All, Hot::Quarter] {
        for short in [1968, 1984, 2000] {
            let mut rig = Rig::new(hot, true);
            rig.ask(&[(7200, 8), (7200, 8), (short, 8)]);
            for (at, len) in [7200, 7200, short].into_iter().enumerate() {
                assert_eq!(rig.wait_end(at), (LENGTH, len, 8), "{hot:?} {short}");
            }
            rig.finish();
        }
    }
}

#[test]
fn nor_one_that_comes_while_a_chunk_is_out() {
    for hot in [Hot::All, Hot::Quarter] {
        for short in [1968, 1984, 2000] {
            let mut rig = Rig::new(hot, false);
            rig.ask(&[(7200, 8), (7200, 8)]);
            rig.until("a chunk", |r| r.chunks() == 1);
            rig.ask(&[(short, 8)]);
            thread::sleep(Duration::from_millis(5));
            rig.open.store(true, Ordering::Release);
            for (at, len) in [7200, 7200, short].into_iter().enumerate() {
                assert_eq!(rig.wait_end(at), (LENGTH, len, 8), "{hot:?} {short}");
            }
            rig.finish();
        }
    }
}

#[test]
fn prompts_that_leave_room_all_run() {
    for hot in [Hot::All, Hot::Quarter] {
        let mut rig = Rig::new(hot, true);
        rig.ask(&[(1000, 100), (7200, 8), (3000, 8)]);
        for (at, want) in [(1000, 100), (7200, 8), (3000, 8)].into_iter().enumerate() {
            assert_eq!(rig.wait_end(at), (LENGTH, want.0, want.1), "{hot:?}");
        }
        assert!(rig.chunks() > 0);
        rig.finish();
    }
}

/// Needs both the blocks taken back from the Lane and the Lane that goes on alone: the short
/// prompt comes when the decoder that pushed a Lane job out is about to end.
#[test]
fn a_short_prompt_at_the_end_of_a_long_answer_finds_the_lane_running() {
    for hot in [Hot::All, Hot::Quarter] {
        for short in [1968, 1984, 2000] {
            let mut rig = Rig::new(hot, true);
            rig.ask(&[(1000, 6000)]);
            rig.until("decoding", |r| r.steps() > 1);
            rig.ask(&[(7200, 8), (7200, 8)]);
            rig.until("the last tokens", |r| r.steps() >= 5990);
            rig.ask(&[(short, 8)]);
            assert_eq!(rig.wait_end(0), (LENGTH, 1000, 6000), "{hot:?} {short}");
            for (at, len) in [(1, 7200), (2, 7200), (3, short)] {
                assert_eq!(rig.wait_end(at), (LENGTH, len, 8), "{hot:?} {short}");
            }
            rig.finish();
        }
    }
}

/// Two long prompts take 900 of 1,024 blocks for the Lane. The request that already decodes
/// needs 438 and gets them.
#[test]
fn a_decoder_outlives_lane_jobs_that_hold_the_pool() {
    for hot in [Hot::All, Hot::Quarter] {
        let mut rig = Rig::new(hot, true);
        rig.ask(&[(1000, 6000)]);
        rig.until("decoding", |r| r.steps() > 1);
        rig.ask(&[(7200, 8), (7200, 8)]);
        for (at, want) in [(1000, 6000), (7200, 8), (7200, 8)].into_iter().enumerate() {
            assert_eq!(rig.wait_end(at), (LENGTH, want.0, want.1), "{hot:?}");
        }
        rig.finish();
    }
}

/// The same with one chunk out until the decoder has used up everything else, and longer.
#[test]
fn a_decoder_waits_for_the_last_rank_of_a_chunk() {
    let mut rig = Rig::new(Hot::All, false);
    rig.ask(&[(1000, 12_000)]);
    rig.until("decoding", |r| r.steps() > 1);
    rig.ask(&[(7200, 8), (7200, 8)]);
    let mut last = 0;
    rig.until("the decoder to stop", |r| {
        thread::sleep(Duration::from_millis(50));
        let now = r.steps();
        now > 900 && now == std::mem::replace(&mut last, now)
    });
    // It got the blocks of the job that had not started, but none of the other.
    assert_eq!(1000 + last, (BLOCKS - 450) * 16 + 1);
    assert_eq!(rig.chunks(), 1);
    rig.passes[0].fetch_add(1, Ordering::AcqRel);
    thread::sleep(Duration::from_millis(30));
    assert_eq!(
        (rig.steps(), rig.chunks()),
        (last, 1),
        "one rank is still out"
    );
    assert!(rig.end(0).is_none());
    rig.passes[1].fetch_add(1, Ordering::AcqRel);
    // Every later chunk stays out as well. The decoder must not need one.
    assert_eq!(rig.wait_end(0), (LENGTH, 1000, 12_000));
    rig.open.store(true, Ordering::Release);
    assert_eq!(rig.wait_end(1), (LENGTH, 7200, 8));
    assert_eq!(rig.wait_end(2), (LENGTH, 7200, 8));
    rig.finish();
}

/// The full chunk owns the GPU. Cancelling the second Lane request now makes
/// the short prompt eligible, but a pending Sleep must still time out.
#[test]
fn a_newly_eligible_prompt_does_not_block_sleep_on_a_full_chunk() {
    let mut rig = Rig::new(Hot::Quarter, false);
    rig.ask(&[(7200, 8), (7200, 8), (1984, 8)]);
    rig.until("a chunk", |r| r.chunks() == 1);
    rig.clients[1].0.cancel();
    let (reply_tx, rx) = std_mpsc::channel();
    rig.shared.sleeping.store(true, Ordering::SeqCst);
    rig.shared
        .push_control_cmd(super::super::types::ControlCmd::Sleep {
            drain_timeout: Duration::from_millis(20),
            reply_tx,
        })
        .unwrap();
    let result = rx.recv_timeout(Duration::from_secs(1));
    let before_release = (rig.steps(), rig.chunks());
    rig.open.store(true, Ordering::Release);
    assert_eq!(before_release, (0, 1));
    let error = result
        .expect("Sleep blocked on the full chunk")
        .unwrap_err();
    assert!(error.to_string().contains("sleep timed out"));
    for (at, len) in [(0, 7200), (2, 1984)] {
        assert_eq!(rig.wait_end(at), (LENGTH, len, 8));
    }
    rig.finish();
}

#[test]
fn full_handoff_checks_main_overflow_before_dispatching_another_chunk() {
    let mut rig = Rig::new(Hot::Quarter, false);
    rig.ask(&[(2816, 8)]);
    rig.until("full chunk", |r| r.chunks() == 1);
    rig.ask(&[(1984, 8)]);
    rig.wait_for_admission();
    for permit in &rig.passes {
        permit.store(1, Ordering::Release);
    }
    rig.until("first work", |r| r.steps() > 0 || r.chunks() > 1);
    let first = rig.first.load(Ordering::Acquire);
    rig.open.store(true, Ordering::Release);
    for (i, len) in [2816, 1984].into_iter().enumerate() {
        assert_eq!(rig.wait_end(i), (LENGTH, len, 8));
    }
    rig.finish();
    assert_eq!(first, 2, "Main must run before another prefill chunk");
}

/// FCFS keeps the prompts Main has admitted in their order. By default the prompt with the least left
/// goes first, here the one whose first chunk just came back.
#[test]
fn full_handoff_keeps_the_first_admitted_main_prompt_ahead_of_later_arrivals() {
    for (policy, want) in [(SchedulePolicyKind::Fcfs, 2), (SchedulePolicyKind::Lpm, 1)] {
        let mut rig = Rig::with_limit(Hot::All, false, 8, policy);
        rig.ask(&[(2816, 8)]);
        rig.until("full chunk", |r| r.chunks() == 1);
        rig.ask(&[(2816, 8); 3]);
        rig.wait_for_admission();
        rig.ask(&[(1024, 8); 2]);
        rig.wait_for_admission();
        rig.open.store(true, Ordering::Release);
        for (i, len) in [2816, 2816, 2816, 2816, 1024, 1024].into_iter().enumerate() {
            assert_eq!(rig.wait_end(i), (LENGTH, len, 8));
        }
        let first = rig.first.load(Ordering::Acquire);
        rig.finish();
        assert_eq!(first, want, "{policy:?}");
    }
}
