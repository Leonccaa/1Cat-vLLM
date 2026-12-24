// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Rank replies through `Progress` into the published engine stats.

use onecat_hostkv::{draft::DraftWindow, prefix::Budget};
use onecat_kv::PagedKvPool;

use super::super::super::hostkv_progress::Progress;
use super::super::super::types::LoopMetrics;
use super::*;
use crate::request::{CancellationToken, SamplingParams};
use crate::scheduler::{ContinuousScheduler, HostKvStats, ScheduledWork};

const EOS: i32 = 63;

struct Rig {
    scheduler: ContinuousScheduler,
    progress: Progress,
    shared: Arc<SharedState>,
    ranks: Vec<mpsc::Receiver<WorkerCmd>>,
    metrics: LoopMetrics,
}

impl Rig {
    fn new() -> Self {
        let pool = PagedKvPool::new(64, 16, true);
        let mut scheduler =
            ContinuousScheduler::new(pool, 16, 8, 4096, 100_000, true, 0, 4, vec![EOS])
                .with_hybrid_prefix_cache(16, 4)
                .with_hostkv_main_window(Some(64));
        let budget = Budget {
            pages_per_owner: 128,
            index_bytes: 32,
            state_bytes: 128,
            prefix_bytes: 1 << 20,
        };
        scheduler
            .enable_hostkv(2, budget, None, DraftWindow { pages: 0 }, false)
            .unwrap();
        let (txs, ranks): (Vec<_>, Vec<_>) = (0..2).map(|_| mpsc::channel()).unzip();
        let shared = shared();
        Self {
            progress: Progress::start(&scheduler, &txs, &shared).unwrap(),
            scheduler,
            shared,
            ranks,
            metrics: LoopMetrics::new(),
        }
    }

    fn run_turn(&mut self, id: u64, token: i32) {
        let (tx, _client) = tokio::sync::mpsc::unbounded_channel();
        self.scheduler.enqueue(GenerateRequest {
            id,
            prompt_tokens: vec![token; 33],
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
        });
        while self.scheduler.running_count() + self.scheduler.waiting_count() > 0 {
            let Some(ScheduledWork::Standard(step)) = self.scheduler.schedule_next() else {
                panic!("expected Main work for request {id}");
            };
            self.scheduler.hostkv_take_bindings(false).unwrap();
            self.scheduler.commit_step_fast(&step, &[EOS]);
        }
    }

    fn pump(&mut self) -> Result<bool> {
        self.progress.pump(&mut self.scheduler, true, None, || true)
    }

    fn published(&mut self) -> HostKvStats {
        self.metrics.publish(&self.shared, &self.scheduler, 0);
        self.shared.snapshot_stats().hostkv.unwrap()
    }

    /// The submitted batches of all ranks, one reply per rank and batch.
    fn taken(&self) -> Vec<(HostKvSnapshotDirection, HostKvSnapshotReply)> {
        let (seen_tx, seen) = mpsc::channel();
        let (replies_tx, replies) = mpsc::channel();
        let mut store = FakeStore {
            seen: seen_tx,
            replies: replies_tx,
        };
        for rank in &self.ranks {
            while let Ok(WorkerCmd::History(cmd)) = rank.try_recv() {
                cmd.apply(Some(&mut store), FakeStore::accept);
            }
        }
        let submits = seen.try_iter().filter_map(|seen| match seen {
            Seen::Submit((_, direction, _, _)) => Some(direction),
            _ => None,
        });
        submits.zip(replies.try_iter()).collect()
    }
}

fn answer(
    batch_id: u64,
    direction: HostKvSnapshotDirection,
    outcome: HostKvSnapshotOutcome,
    dma_bytes: u64,
) -> HostKvSnapshotResult {
    HostKvSnapshotResult {
        batch_id,
        direction,
        outcome,
        timing: HostKvSnapshotTiming {
            dma_bytes,
            ..Default::default()
        },
    }
}

#[test]
fn rank_replies_reach_the_published_stats_without_a_wait() {
    let mut r = Rig::new();
    assert_eq!(r.published().save.copy.submitted, 0);
    r.run_turn(1, 7);
    // Sending is news too: the copy must show up before its first reply.
    assert!(r.pump().unwrap());
    let st = r.published();
    assert_eq!((st.save.copy.in_flight, st.peak_in_flight), (1, 1));
    assert!(!r.pump().unwrap());

    // `bytes` of the outcome repeats what the timing already has.
    for (rank, (direction, reply)) in r.taken().into_iter().enumerate() {
        assert_eq!(direction, Save);
        let bytes = 100 + rank as u64;
        reply(answer(1, Save, Completed { bytes }, bytes));
        assert!(r.pump().unwrap());
        let copy = r.published().save.copy;
        assert_eq!(copy.completed, rank as u64);
        assert_eq!(copy.in_flight, 1 - rank as u64);
    }
    let st = r.published();
    assert_eq!(st.save.copy.copied_bytes, 201);
    assert_eq!((st.prefix.saves, st.prefix.errors), (1, 0));
}

#[test]
fn a_device_error_stays_readable_after_the_engine_gives_up() {
    let mut r = Rig::new();
    r.run_turn(1, 7);
    r.pump().unwrap();
    // Keep the other rank's reply: dropping it would answer for that rank.
    let mut replies = r.taken();
    let (_, reply) = replies.remove(0);
    reply(answer(1, Save, Failed("copy failed".into()), 40));
    assert!(r.pump().is_err());
    let st = r.published();
    assert_eq!((st.prefix.errors, st.prefix.saves), (1, 0));
    // The other rank never answered, so nothing may claim that the batch ended.
    let copy = st.save.copy;
    assert_eq!((copy.in_flight, copy.completed, copy.failed), (1, 0, 0));
    assert_eq!(copy.copied_bytes, 40);
}
