// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Run the real coordinator with CPU rank mailboxes. The test decides when each
//! rank is done with its forward step or copy, without a device or model.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use onecat_kv::HybridCheckpointLevel;
use onecat_models::{HostKvSnapshotResult, blocks::PoolingStrategy};
use onecat_plan::ModelFamily;

use super::super::history_io::{HistoryCmd, ReplyTo};
use super::super::single_node::coordinator_loop;
use super::super::types::{ControlCmd, EngineStats, SchedulerRebuildConfig, WorkerResult};
use super::*;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::scheduler::HostKvStats;
use crate::tokenizer::TokenizerDecode;

#[path = "hostkv_publish_tests.rs"]
mod publish;

const EOS: i32 = 63;
const PAGE: usize = 16;
const BLOCKS: usize = 64;
const LIMIT: usize = PAGE * BLOCKS;
const LONG: Duration = Duration::from_secs(5);
const QUIET: Duration = Duration::from_millis(30);

struct Tok;

impl TokenizerDecode for Tok {
    fn decode_ids(&self, _: &[u32], _: bool) -> Result<String> {
        Ok(String::new())
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        Some(id.to_string())
    }
}

fn config() -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: PAGE,
        max_concurrency: 2,
        prefill_chunk: LIMIT,
        max_context: LIMIT,
        vocab_size: 64,
        hidden_size: 1,
        allow_prefix_reuse_base: true,
        has_gdn: true,
        model_family: ModelFamily::Qwen4Moe,
        hicache_cpu_gb: 0.0,
        configured_mtp_steps: 0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: 2,
        dcp_size: 1,
        eos_token_ids: vec![EOS],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

fn wake_report(rank: usize) -> RankInitReport {
    RankInitReport {
        history: Some(HistoryConfig {
            segment: None,
            layout: HostKvSnapshotLayout {
                state_bytes: 64,
                draft_window_pages: 0,
                index_layers: 1,
                index_block_bytes_per_layer: 16,
                index_page_bytes: 16,
            },
            host_pages: BLOCKS * 2,
            ram_budget_bytes: 64 << 20,
            kv_page_bytes: 16_640,
            payload: 1 << 20,
            main_window: BLOCKS,
            lane: false,
        }),
        accel: None,
        rank,
        timings: Default::default(),
        graph_s: 0.0,
        captured_buckets: Vec::new(),
        lazy_buckets: Vec::new(),
        mtp_steps: 0,
        mtp_max_batch: 0,
        mtp_captured_buckets: Vec::new(),
        mtp_lazy_buckets: Vec::new(),
        captured_spec_ks: Vec::new(),
        free_after_capture: 0,
        usable_kv_blocks: BLOCKS,
        l1_hot_kv_blocks: BLOCKS,
        usable_gdn_slots: 2,
        num_gdn_prefix_slots: 3,
        gdn_prefix_slot_start: 2,
        graph_max_kv_len: LIMIT as i32,
        kv_host_bytes_per_block: 0,
        gdn_host_bytes_per_slot: 0,
        prefix_hicache_bytes_per_rank: 0,
        l2_state_slots: 0,
        max_rows_after_saved_state: None,
        supports_embeddings: true,
        has_vision_tower: false,
    }
}

fn scheduler() -> ContinuousScheduler {
    scheduler_with_payload(1 << 20)
}

// Force the second save to queue even with a spare copy slot.
fn scheduler_with_payload(payload: usize) -> ContinuousScheduler {
    let mut scheduler = config()
        .build(BLOCKS, 2, 3, 2, 0, 0, 0, 0)
        .with_hybrid_checkpoint_level(HybridCheckpointLevel::Minimal)
        .with_hostkv_main_window(Some(BLOCKS));
    let mut reports = [wake_report(0), wake_report(1)];
    for r in &mut reports {
        r.history.as_mut().unwrap().payload = payload;
    }
    configure(&mut scheduler, &reports, false).unwrap();
    scheduler
}

fn req(
    id: u64,
    token: i32,
    len: usize,
) -> (
    GenerateRequest,
    tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let request = GenerateRequest {
        id,
        prompt_tokens: vec![token; len],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        lora_adapter: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (request, rx)
}

fn seed_save(scheduler: &mut ContinuousScheduler) {
    queue_save(scheduler, 1, 11, LIMIT - PAGE + 1);
}

fn queue_save(scheduler: &mut ContinuousScheduler, id: u64, token: i32, len: usize) {
    let (request, _client) = req(id, token, len);
    scheduler.enqueue(request);
    for _ in 0..BLOCKS {
        let Some(crate::scheduler::ScheduledWork::Standard(step)) = scheduler.schedule_next()
        else {
            panic!("expected a prefill")
        };
        scheduler.hostkv_take_bindings(false).unwrap();
        scheduler.commit_step_fast(&step, &[EOS]);
        if scheduler.running_count() == 0 {
            assert!(scheduler.hostkv_busy());
            return;
        }
    }
    panic!("seed prefill did not finish");
}

fn seed_restore(s: &mut ContinuousScheduler) {
    seed_endpoint(s, LIMIT - PAGE + 1);
}

/// Leave the endpoint of request 1 in RAM only.
fn seed_endpoint(s: &mut ContinuousScheduler, len: usize) {
    queue_save(s, 1, 11, len);
    let save = s.hostkv_next_save().unwrap();
    for rank in 0..2 {
        s.hostkv_rank_complete(save.batch_id, rank, true, true)
            .unwrap();
    }
    let (temp, slot, ..) = s.alloc_temp_embed_seq(LIMIT).unwrap();
    s.free_temp_embed_seq(temp, slot);
}

struct Rig {
    shared: Arc<SharedState>,
    commands: Vec<Receiver<WorkerCmd>>,
    results: Vec<Sender<Result<WorkerResult>>>,
    handle: Option<JoinHandle<()>>,
}

impl Rig {
    fn start(mut scheduler: ContinuousScheduler, shared: Arc<SharedState>) -> Self {
        // Seeding the scheduler never dispatched real work to the fake ranks.
        scheduler.hostkv_set_traffic(None);
        let (workers, commands) = (0..2).map(|_| mpsc::channel()).unzip();
        let (results, replies) = (0..2).map(|_| mpsc::channel()).unzip();
        let coord_shared = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            coordinator_loop(
                scheduler,
                config(),
                coord_shared,
                Arc::new(Tok),
                workers,
                replies,
                Vec::new(),
                Vec::new(),
                0,
                LIMIT as i32,
                None,
            );
        });
        Self {
            shared,
            commands,
            results,
            handle: Some(handle),
        }
    }

    fn push(&self, req: GenerateRequest) {
        self.shared.incoming.lock().push(req);
        self.shared.has_incoming.store(true, Ordering::Release);
        self.shared.wake.notify_all();
    }

    fn command(&self, rank: usize) -> WorkerCmd {
        loop {
            let cmd = self.commands[rank].recv_timeout(LONG).unwrap();
            if !matches!(cmd, WorkerCmd::History(HistoryCmd::Remove(_))) {
                return cmd;
            }
        }
    }

    fn copy(&self, rank: usize, direction: Direction, blocks: usize) -> (u64, ReplyTo) {
        let WorkerCmd::History(HistoryCmd::Submit(batch, reply)) = self.command(rank) else {
            panic!("expected history submit")
        };
        assert_eq!(batch.direction, direction);
        assert_eq!(batch.indices.len(), blocks);
        (batch.batch_id, reply)
    }

    fn step(&self, start: i32, token: i32) {
        for rank in 0..2 {
            let WorkerCmd::Step(step) = self.command(rank) else {
                panic!("expected Step")
            };
            assert_eq!(step.input.positions[0], start);
            self.results[rank]
                .send(Ok(WorkerResult::Tokens {
                    tokens: if rank == 0 { vec![token] } else { Vec::new() },
                    logprobs: None,
                    lookahead_launched: false,
                }))
                .unwrap();
        }
    }

    fn run_embed(&self, len: usize) {
        for rank in 0..2 {
            let WorkerCmd::EmbedChunk(chunk) = self.command(rank) else {
                panic!("expected EmbedChunk")
            };
            assert_eq!(chunk.step.num_tokens, len as i32);
            self.results[rank]
                .send(Ok(WorkerResult::EmbedHidden(
                    (rank == 0).then(|| vec![1.0; len]),
                )))
                .unwrap();
        }
    }

    fn embed(&self, len: usize) -> Receiver<EmbedResult> {
        request_embed(&self.shared, len)
    }

    fn sleep(&self, drain_timeout: Duration) -> Receiver<Result<crate::engine::SleepReport>> {
        request_sleep(&self.shared, drain_timeout)
    }

    fn wake(&self) -> Receiver<Result<crate::engine::WakeReport>> {
        let (reply_tx, rx) = mpsc::channel();
        self.shared
            .push_control_cmd(ControlCmd::Wake { reply_tx })
            .unwrap();
        rx
    }

    fn quiet(&self) {
        let end = Instant::now() + QUIET;
        loop {
            match self.commands[0].recv_timeout(end.saturating_duration_since(Instant::now())) {
                Err(mpsc::RecvTimeoutError::Timeout) => return,
                Ok(WorkerCmd::History(HistoryCmd::Remove(_))) => {}
                Ok(WorkerCmd::History(HistoryCmd::Submit(batch, _))) => {
                    panic!("unexpected {:?}", batch.direction)
                }
                Ok(WorkerCmd::Step(step)) => {
                    panic!("unexpected Step at {}", step.input.positions[0])
                }
                _ => panic!("unexpected rank command or closed mailbox"),
            }
        }
    }
}

impl Rig {
    fn request_shutdown(&self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.wake.notify_all();
    }

    /// The coordinator already turned callers away, but it still owes a rank reply.
    fn assert_draining(&self) {
        let deadline = Instant::now() + LONG;
        while !self.shared.coordinator_exited.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "shutdown was not observed");
            thread::yield_now();
        }
        self.quiet();
        assert!(!self.handle.as_ref().unwrap().is_finished());
    }

    /// Wait for a clean exit with nothing left to send, and return the last published stats.
    fn exited(&mut self) -> HostKvStats {
        let handle = self.handle.take().unwrap();
        let deadline = Instant::now() + LONG;
        while !handle.is_finished() {
            assert!(Instant::now() < deadline, "coordinator did not exit");
            thread::sleep(Duration::from_millis(1));
        }
        handle.join().unwrap();
        for commands in &self.commands {
            for cmd in commands.try_iter() {
                assert!(matches!(cmd, WorkerCmd::History(HistoryCmd::Remove(_))));
            }
        }
        let stats = self.shared.snapshot_stats().hostkv.unwrap();
        // No queue entry, copy, lease or request still holds a block.
        assert_eq!((stats.pending, stats.active_kv_bytes), (0, 0));
        assert_eq!(stats.prefix.errors, 0);
        stats
    }

    fn expect_cancel(&self, batch_id: u64) {
        for rank in 0..2 {
            assert!(matches!(
                self.command(rank),
                WorkerCmd::History(HistoryCmd::Cancel(id)) if id == batch_id
            ));
        }
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.results.clear();
        self.commands.clear();
        self.shared.wake.notify_all();
        if let Some(handle) = self.handle.take() {
            handle.join().unwrap();
        }
    }
}

type EmbedResult = Result<Vec<(Vec<f32>, usize)>>;

fn request_embed(shared: &SharedState, len: usize) -> Receiver<EmbedResult> {
    let (reply_tx, rx) = mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Embed {
            token_seqs: vec![vec![44; len]],
            pooling: PoolingStrategy::LastToken,
            dimensions: None,
            reply_tx,
        })
        .unwrap();
    rx
}

fn request_sleep(
    shared: &SharedState,
    drain_timeout: Duration,
) -> Receiver<Result<crate::engine::SleepReport>> {
    let (reply_tx, rx) = mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Sleep {
            drain_timeout,
            reply_tx,
        })
        .unwrap();
    rx
}

fn done(copy: (u64, ReplyTo), direction: Direction) {
    copy.1.send(HostKvSnapshotResult {
        batch_id: copy.0,
        direction,
        outcome: Outcome::Completed { bytes: 0 },
        timing: Default::default(),
    });
}

fn shared() -> Arc<SharedState> {
    Arc::new(SharedState::new(EngineStats::default()))
}

#[test]
fn idle_embed_waits_only_if_it_cannot_fit_during_save() {
    let mut s = scheduler();
    seed_save(&mut s);
    let rig = Rig::start(s, shared());
    let first = rig.copy(0, Direction::Save, BLOCKS - 1);
    let last = rig.copy(1, Direction::Save, BLOCKS - 1);
    done(first, Direction::Save);

    let fitting = rig.embed(PAGE);
    rig.run_embed(PAGE);
    assert_eq!(fitting.recv_timeout(LONG).unwrap().unwrap()[0].1, PAGE);
    // An embedding dispatch alone invalidates the previous sample. The reply
    // reaches its client before the idle poll needs any answers.
    for rank in 0..2 {
        let WorkerCmd::HostKvTraffic(reply) = rig.command(rank) else {
            panic!("expected a traffic sample")
        };
        reply.send(Ok(Default::default())).unwrap();
    }
    // An impossible request errors without needing the delayed rank.
    let large = rig.embed(LIMIT + 1);
    assert!(
        large
            .recv_timeout(LONG)
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("exceeds")
    );
    let waiting = rig.embed(PAGE + 1);
    rig.quiet();
    assert!(matches!(waiting.try_recv(), Err(mpsc::TryRecvError::Empty)));
    done(last, Direction::Save);
    rig.run_embed(PAGE + 1);
    assert_eq!(waiting.recv_timeout(LONG).unwrap().unwrap()[0].1, PAGE + 1);
}

#[test]
fn idle_embed_waits_for_cancelled_restore_to_release_its_target() {
    let mut s = scheduler();
    seed_restore(&mut s);
    let rig = Rig::start(s, shared());
    let (recall, client) = req(2, 11, LIMIT - PAGE + 1);
    rig.push(recall);
    let first = rig.copy(0, Direction::Restore, BLOCKS - 1);
    let last = rig.copy(1, Direction::Restore, BLOCKS - 1);
    done(first, Direction::Restore);
    drop(client);
    for rank in 0..2 {
        assert!(
            matches!(rig.command(rank), WorkerCmd::History(HistoryCmd::Cancel(id)) if id == last.0)
        );
    }
    let waiting = rig.embed(PAGE + 1);
    rig.quiet();
    assert!(matches!(waiting.try_recv(), Err(mpsc::TryRecvError::Empty)));
    done(last, Direction::Restore);
    rig.run_embed(PAGE + 1);
    assert_eq!(waiting.recv_timeout(LONG).unwrap().unwrap()[0].1, PAGE + 1);
}

#[test]
fn cancelled_restore_holds_blocks_but_unrelated_decode_runs_until_page_boundary() {
    let mut s = scheduler();
    seed_restore(&mut s);
    let rig = Rig::start(s, shared());
    let (recall, client) = req(2, 11, LIMIT - PAGE + 1);
    rig.push(recall);
    let first = rig.copy(0, Direction::Restore, BLOCKS - 1);
    let last = rig.copy(1, Direction::Restore, BLOCKS - 1);
    done(first, Direction::Restore);

    // The decoder uses the last free page. Its first decode still fits; its
    // second decode needs a new page and must wait without reporting Length.
    let (independent, _client) = req(3, 22, PAGE - 1);
    rig.push(independent);
    rig.step(0, 10);
    rig.step(PAGE as i32 - 1, 10);
    drop(client);
    for rank in 0..2 {
        assert!(
            matches!(rig.command(rank), WorkerCmd::History(HistoryCmd::Cancel(id)) if id == last.0)
        );
    }
    let waiting = rig.embed(PAGE + 1);
    assert!(!rig.wake().recv_timeout(LONG).unwrap().unwrap().sleeping);
    rig.quiet();
    assert!(matches!(waiting.try_recv(), Err(mpsc::TryRecvError::Empty)));
    done(last, Direction::Restore);
    rig.run_embed(PAGE + 1);
    assert_eq!(waiting.recv_timeout(LONG).unwrap().unwrap()[0].1, PAGE + 1);
    rig.step(PAGE as i32, EOS);
}

#[test]
fn queued_embed_can_take_space_from_an_unissued_save() {
    let mut s = scheduler();
    seed_save(&mut s);
    let shared = shared();
    let embedded = request_embed(&shared, PAGE + 1);
    let rig = Rig::start(s, shared);
    rig.run_embed(PAGE + 1);
    assert_eq!(embedded.recv_timeout(LONG).unwrap().unwrap()[0].1, PAGE + 1);
}

#[test]
fn queued_sleep_wins_over_first_optional_save() {
    let mut s = scheduler();
    seed_save(&mut s);
    let shared = shared();
    let slept = request_sleep(&shared, LONG);
    let rig = Rig::start(s, shared);
    for rank in 0..2 {
        assert!(matches!(rig.command(rank), WorkerCmd::Sleep));
        rig.results[rank]
            .send(Ok(WorkerResult::Slept {
                freed_vram_bytes: 0,
                remaining_vram_bytes: 0,
            }))
            .unwrap();
    }
    assert!(slept.recv_timeout(LONG).unwrap().unwrap().sleeping);
}

#[test]
fn sleep_drains_issued_save_and_wake_starts_cold() {
    let mut s = scheduler_with_payload(96);
    queue_save(&mut s, 1, 11, 33);
    queue_save(&mut s, 2, 22, 33);
    let rig = Rig::start(s, shared());
    let first = rig.copy(0, Direction::Save, 2);
    let last = rig.copy(1, Direction::Save, 2);
    done(first, Direction::Save);

    // A is issued and B is queued. Wait for the coordinator to observe Sleep
    // before letting A finish, so B would be next if admission were left open.
    let slept = rig.sleep(LONG);
    assert!(!rig.wake().recv_timeout(LONG).unwrap().unwrap().sleeping);
    rig.quiet();
    done(last, Direction::Save);
    for rank in 0..2 {
        assert!(matches!(rig.command(rank), WorkerCmd::Sleep));
        rig.results[rank]
            .send(Ok(WorkerResult::Slept {
                freed_vram_bytes: 0,
                remaining_vram_bytes: 0,
            }))
            .unwrap();
    }
    assert!(slept.recv_timeout(LONG).unwrap().unwrap().sleeping);
    let woke = rig.wake();
    for rank in 0..2 {
        assert!(matches!(rig.command(rank), WorkerCmd::Wake));
        rig.results[rank]
            .send(Ok(WorkerResult::Woken(Box::new(wake_report(rank)))))
            .unwrap();
    }
    assert!(!woke.recv_timeout(LONG).unwrap().unwrap().sleeping);
    let (revisit, _revisit) = req(3, 11, 33);
    rig.push(revisit);
    rig.step(0, EOS);
}

#[test]
fn sleep_timeout_keeps_issued_save_and_resumes_accepting_new_saves() {
    let mut s = scheduler();
    seed_save(&mut s);
    let rig = Rig::start(s, shared());
    let first = rig.copy(0, Direction::Save, BLOCKS - 1);
    let last = rig.copy(1, Direction::Save, BLOCKS - 1);
    done(first, Direction::Save);
    // The worker cannot receive Sleep before the last history reply.
    let timeout = rig.sleep(QUIET).recv_timeout(LONG).unwrap().unwrap_err();
    assert!(timeout.to_string().contains("timed out"));
    done(last, Direction::Save);
    let (new, _client) = req(2, 22, 33);
    rig.push(new);
    rig.step(0, EOS);
    for rank in 0..2 {
        done(rig.copy(rank, Direction::Save, 2), Direction::Save);
    }
}

#[test]
fn delayed_traffic_sample_does_not_block_control_or_generation() {
    let rig = Rig::start(scheduler(), shared());
    let sample = || {
        let WorkerCmd::HostKvTraffic(first) = rig.command(0) else {
            panic!("expected first counter request")
        };
        first.send(Ok(Default::default())).unwrap();
        let WorkerCmd::HostKvTraffic(last) = rig.command(1) else {
            panic!("expected last counter request")
        };
        last
    };
    let embed = || {
        let reply = rig.embed(PAGE);
        rig.run_embed(PAGE);
        assert_eq!(reply.recv_timeout(LONG).unwrap().unwrap()[0].1, PAGE);
    };
    embed();
    let first = sample();
    embed();
    let second = sample();
    let (gen_req, _client) = req(3, 22, PAGE - 1);
    rig.push(gen_req);
    rig.step(0, EOS);
    let third = sample();
    let slept = rig.sleep(LONG);
    for rank in 0..2 {
        assert!(matches!(rig.command(rank), WorkerCmd::Sleep));
        rig.results[rank]
            .send(Ok(WorkerResult::Slept {
                freed_vram_bytes: 0,
                remaining_vram_bytes: 0,
            }))
            .unwrap();
    }
    assert!(slept.recv_timeout(LONG).unwrap().unwrap().sleeping);
    drop((first, second, third));
}

#[test]
fn shutdown_settles_the_issued_save_and_drops_the_queued_one() {
    let mut s = scheduler_with_payload(96);
    queue_save(&mut s, 1, 11, 33);
    queue_save(&mut s, 2, 22, 33);
    let mut rig = Rig::start(s, shared());
    let first = rig.copy(0, Direction::Save, 2);
    let last = rig.copy(1, Direction::Save, 2);
    rig.request_shutdown();
    rig.assert_draining();
    done(first, Direction::Save);
    rig.assert_draining();
    done(last, Direction::Save);

    // The first request finished before the shutdown, so its endpoint is valid.
    let st = rig.exited();
    let copy = st.save.copy;
    assert_eq!((copy.submitted, copy.completed, copy.in_flight), (1, 1, 0));
    assert_eq!((st.save.withdrawn, st.save.queued), (1, 0));
    assert_eq!((st.prefix.saves, st.ram_endpoints), (1, 1));
}

#[test]
fn shutdown_before_the_first_pump_issues_no_copy() {
    let mut s = scheduler();
    seed_endpoint(&mut s, 33);
    queue_save(&mut s, 2, 22, 33);
    let (recall, _client) = req(3, 11, 33);
    s.enqueue(recall);
    let shared = shared();
    shared.shutdown.store(true, Ordering::Release);
    let mut rig = Rig::start(s, shared);
    let st = rig.exited();
    // Only the seed was ever submitted.
    assert_eq!((st.save.copy.submitted, st.save.withdrawn), (1, 1));
    assert_eq!(st.restore.copy.submitted, 0);
}

#[test]
fn shutdown_waits_for_both_directions_and_does_not_publish_the_restore() {
    for restore_last in [false, true] {
        let mut s = scheduler();
        seed_endpoint(&mut s, 33);
        queue_save(&mut s, 2, 22, 33);
        let mut rig = Rig::start(s, shared());
        let saves = [0, 1].map(|rank| rig.copy(rank, Direction::Save, 2));
        let (recall, _client) = req(3, 11, 33);
        rig.push(recall);
        let restores = [0, 1].map(|rank| rig.copy(rank, Direction::Restore, 2));
        rig.request_shutdown();
        rig.expect_cancel(restores[0].0);

        let mut batches = [(saves, Direction::Save), (restores, Direction::Restore)];
        if !restore_last {
            batches.reverse();
        }
        for (copies, direction) in batches {
            for copy in copies {
                rig.assert_draining();
                // The ranks were already done when the cancellation reached them.
                done(copy, direction);
            }
        }
        let st = rig.exited();
        assert_eq!((st.save.copy.completed, st.save.copy.in_flight), (2, 0));
        let copy = st.restore.copy;
        assert_eq!((copy.cancelled, copy.completed, copy.in_flight), (1, 0, 0));
        assert_eq!((st.restore.published, st.restore.waiting_for_use), (0, 0));
    }
}

#[test]
fn shutdown_does_not_publish_the_save_of_an_aborted_request() {
    let mut rig = Rig::start(scheduler(), shared());
    let (request, _client) = req(1, 11, 33);
    rig.push(request);
    rig.step(0, 10);
    let first = rig.copy(0, Direction::Save, 2);
    let last = rig.copy(1, Direction::Save, 2);
    rig.request_shutdown();
    // The first pass saves at row 32 and also consumes the last prompt token.
    rig.step(33, 10);
    rig.expect_cancel(last.0);
    done(first, Direction::Save);
    rig.assert_draining();
    done(last, Direction::Save);
    let st = rig.exited();
    let copy = st.save.copy;
    assert_eq!((copy.cancelled, copy.completed, copy.in_flight), (1, 0, 0));
    assert_eq!((st.prefix.saves, st.ram_endpoints), (0, 0));
}

#[test]
fn shutdown_stops_waiting_if_a_rank_drops_an_issued_copy() {
    let mut s = scheduler();
    seed_save(&mut s);
    let mut rig = Rig::start(s, shared());
    let first = rig.copy(0, Direction::Save, BLOCKS - 1);
    let lost = rig.copy(1, Direction::Save, BLOCKS - 1);
    rig.request_shutdown();
    done(first, Direction::Save);
    rig.assert_draining();
    drop(lost);
    rig.handle.take().unwrap().join().unwrap();
    let st = rig.shared.snapshot_stats().hostkv.unwrap();
    assert_eq!((st.prefix.errors, st.prefix.saves), (1, 0));
}

#[test]
fn shutdown_releases_a_published_restore_that_nobody_took() {
    let mut s = scheduler();
    seed_endpoint(&mut s, 33);
    let (recall, _client) = req(2, 11, 33);
    s.enqueue(recall);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    for rank in 0..2 {
        s.hostkv_rank_complete(restore.batch_id, rank, false, true)
            .unwrap();
    }
    assert_eq!(s.hostkv_stats().unwrap().restore.waiting_for_use, 1);
    let shared = shared();
    shared.shutdown.store(true, Ordering::Release);
    let st = Rig::start(s, shared).exited();
    assert_eq!((st.restore.published, st.restore.waiting_for_use), (1, 0));
}
