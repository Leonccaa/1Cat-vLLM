// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! What a status reader sees while the coordinator waits for a rank.

use onecat_models::HostKvTraffic;

use super::*;

const PAGE_BYTES: u64 = 16_640;

fn stats(rig: &Rig) -> HostKvStats {
    rig.shared.snapshot_stats().hostkv.unwrap()
}

/// The published stats once `seen` holds. Nothing here may wake or answer the coordinator.
fn published(rig: &Rig, seen: impl Fn(&HostKvStats) -> bool) -> HostKvStats {
    let deadline = Instant::now() + LONG;
    loop {
        // A fake rank can receive its first command before the coordinator publishes.
        let st = rig.shared.snapshot_stats().hostkv;
        if let Some(ready) = st.filter(&seen) {
            return ready;
        }
        assert!(Instant::now() < deadline, "still published: {st:?}");
        thread::sleep(Duration::from_millis(1));
    }
}

/// Finish one rank with a byte count, so that the test can tell when its reply was published.
fn copied(copy: (u64, ReplyTo), direction: Direction, bytes: u64) {
    copy.1.send(HostKvSnapshotResult {
        batch_id: copy.0,
        direction,
        outcome: Outcome::Completed { bytes },
        timing: onecat_models::HostKvSnapshotTiming {
            dma_bytes: bytes,
            ..Default::default()
        },
    });
}

/// One save is copying and has only the reply of rank 1 left. Another one is queued.
fn copying_and_queued(mut s: ContinuousScheduler) -> (Rig, (u64, ReplyTo)) {
    queue_save(&mut s, 2, 22, 33);
    queue_save(&mut s, 3, 33, 33);
    let rig = Rig::start(s, shared());
    let first = rig.copy(0, Direction::Save, 2);
    let last = rig.copy(1, Direction::Save, 2);
    copied(first, Direction::Save, 7);
    let st = published(&rig, |st| st.save.copy.copied_bytes == 7);
    assert_eq!((st.save.queued, st.save.withdrawn, st.pending), (1, 0, 2));
    assert_eq!(st.active_kv_bytes, 4 * PAGE_BYTES);
    (rig, last)
}

#[test]
fn sleep_publishes_the_dropped_queue_before_the_issued_save_is_done() {
    for drain in [LONG, QUIET] {
        let (rig, last) = copying_and_queued(scheduler_with_payload(96));
        let slept = rig.sleep(drain);
        if drain == QUIET {
            let timeout = slept.recv_timeout(LONG).unwrap().unwrap_err();
            assert!(timeout.to_string().contains("timed out"));
        }
        let st = published(&rig, |st| st.save.queued == 0);
        assert_eq!((st.save.withdrawn, st.pending), (1, 1));
        assert_eq!(st.active_kv_bytes, 2 * PAGE_BYTES);
        assert_eq!((st.save.candidates, st.save.copy.completed), (2, 0));
        assert!(slept.try_recv().is_err());
        rig.quiet();
        assert_eq!(stats(&rig), st);

        copied(last, Direction::Save, 7);
        if drain == QUIET {
            let st = published(&rig, |st| st.save.copy.completed == 1);
            assert_eq!((st.save.withdrawn, st.save.candidates), (1, 2));
            assert_eq!((st.pending, st.active_kv_bytes), (0, 0));
        } else {
            assert!(matches!(rig.command(0), WorkerCmd::Sleep));
        }
    }
}

#[test]
fn sleep_publishes_the_dropped_queue_while_a_request_waits_for_its_restore() {
    let mut s = scheduler_with_payload(192);
    seed_endpoint(&mut s, 33);
    let (rig, last) = copying_and_queued(s);
    let (recall, _client) = req(4, 11, 33);
    rig.push(recall);
    let restores = [0, 1].map(|rank| rig.copy(rank, Direction::Restore, 2));
    // The scheduler has work but nothing it can run until a rank replies.
    let slept = rig.sleep(LONG);
    let st = published(&rig, |st| st.save.queued == 0);
    assert_eq!((st.save.withdrawn, st.pending), (1, 2));
    assert_eq!((st.save.copy.in_flight, st.restore.copy.in_flight), (1, 1));
    assert!(slept.try_recv().is_err());
    drop((last, restores));
}

const OLD_READS: Option<u64> = Some(3);

/// Answer the idle sample with 1 and 2 layer reads and wait for the sum.
fn sampled() -> Rig {
    let rig = Rig::start(scheduler(), shared());
    let (request, _client) = req(1, 11, PAGE - 1);
    rig.push(request);
    rig.step(0, EOS);
    answer_sample(&rig, [1, 2]);
    published(&rig, |st| st.layer_reads == OLD_READS);
    rig
}

fn answer_sample(rig: &Rig, reads: [u64; 2]) {
    for (rank, read_calls) in reads.into_iter().enumerate() {
        let WorkerCmd::HostKvTraffic(reply) = rig.command(rank) else {
            panic!("expected a traffic sample")
        };
        let traffic = HostKvTraffic {
            read_calls,
            ..Default::default()
        };
        reply.send(Ok(traffic)).unwrap();
    }
}

fn embed_all(rig: &Rig, lens: &[usize]) -> Receiver<EmbedResult> {
    let (reply_tx, rx) = mpsc::channel();
    let cmd = ControlCmd::Embed {
        token_seqs: lens.iter().map(|&len| vec![44; len]).collect(),
        pooling: PoolingStrategy::LastToken,
        dimensions: None,
        reply_tx,
    };
    rig.shared.push_control_cmd(cmd).unwrap();
    rx
}

#[test]
fn a_dispatched_embedding_hides_the_last_sample_until_the_next_one() {
    let rig = sampled();
    let embedded = embed_all(&rig, &[0, PAGE, PAGE]);
    for _ in 0..2 {
        // Both ranks have the command, and neither has replied.
        for rank in 0..2 {
            assert!(matches!(rig.command(rank), WorkerCmd::EmbedChunk(_)));
        }
        let st = stats(&rig);
        assert_eq!((st.layer_reads, st.page_in_bytes), (None, None));
        for (rank, results) in rig.results.iter().enumerate() {
            let hidden = (rank == 0).then(|| vec![1.0; PAGE]);
            results.send(Ok(WorkerResult::EmbedHidden(hidden))).unwrap();
        }
    }
    // The caller does not wait for the new sample.
    assert_eq!(embedded.recv_timeout(LONG).unwrap().unwrap().len(), 3);
    assert_eq!(stats(&rig).layer_reads, None);
    answer_sample(&rig, [2, 4]);
    let st = published(&rig, |st| st.layer_reads == Some(6));
    assert_eq!((st.pending, st.active_kv_bytes), (0, 0));
}

#[test]
fn an_embedding_that_reaches_no_rank_keeps_the_last_sample() {
    let rig = sampled();
    let empty = embed_all(&rig, &[0]).recv_timeout(LONG).unwrap();
    assert_eq!(empty.unwrap()[0].1, 0);
    let large = embed_all(&rig, &[PAGE, LIMIT + 1]).recv_timeout(LONG);
    assert!(large.unwrap().is_err());
    rig.quiet();
    assert_eq!(stats(&rig).layer_reads, OLD_READS);
}

#[test]
fn an_embedding_publishes_the_queue_that_a_later_sleep_dropped() {
    let mut s = scheduler();
    queue_save(&mut s, 1, 11, 33);
    let shared = shared();
    shared.stats.write().hostkv = s.hostkv_stats();
    let _embedded = request_embed(&shared, PAGE);
    let _slept = request_sleep(&shared, LONG);
    assert_eq!(shared.snapshot_stats().hostkv.unwrap().save.queued, 1);
    let rig = Rig::start(s, shared);
    for rank in 0..2 {
        assert!(matches!(rig.command(rank), WorkerCmd::EmbedChunk(_)));
    }
    let st = stats(&rig);
    assert_eq!((st.save.queued, st.save.withdrawn), (0, 1));
}

#[test]
fn generation_runs_between_embeddings_that_arrive_during_each_other() {
    let rig = sampled();
    let first = rig.embed(PAGE);
    for rank in 0..2 {
        assert!(matches!(rig.command(rank), WorkerCmd::EmbedChunk(_)));
    }
    let (request, _client) = req(2, 12, PAGE - 1);
    rig.push(request);
    let second = rig.embed(PAGE);
    for (rank, worker) in rig.results.iter().enumerate() {
        let hidden = (rank == 0).then(|| vec![1.0; PAGE]);
        worker.send(Ok(WorkerResult::EmbedHidden(hidden))).unwrap();
    }
    first.recv_timeout(LONG).unwrap().unwrap();
    rig.step(0, EOS);
    rig.run_embed(PAGE);
    second.recv_timeout(LONG).unwrap().unwrap();
}

#[test]
fn a_second_save_can_publish_while_the_first_waits_for_a_rank() {
    let mut s = scheduler();
    queue_save(&mut s, 1, 11, 33);
    queue_save(&mut s, 2, 22, 49);
    let mut rig = Rig::start(s, shared());
    let first = rig.copy(0, Direction::Save, 2);
    let last = rig.copy(1, Direction::Save, 2);
    copied(first, Direction::Save, 7);
    let mut last = Some(last);
    if onecat_hostkv::prefix::COPY_DEPTH == 1 {
        let st = published(&rig, |st| st.save.copy.copied_bytes == 7);
        assert_eq!((st.save.queued, st.ram_endpoints), (1, 0));
        copied(last.take().unwrap(), Direction::Save, 8);
    }
    for rank in 0..2 {
        copied(rig.copy(rank, Direction::Save, 3), Direction::Save, 11);
    }
    if let Some(last) = last {
        let st = published(&rig, |st| st.ram_endpoints == 1);
        assert_eq!((st.indexed_blocks, st.pending), (3, 1));
        assert_eq!(st.active_kv_bytes, 2 * PAGE_BYTES);
        copied(last, Direction::Save, 8);
    }
    let st = published(&rig, |st| st.ram_endpoints == 2);
    assert_eq!(
        (st.save.copy.copied_bytes, st.save.copy.peak_batch_bytes),
        (37, 22)
    );
    rig.request_shutdown();
    assert_eq!(rig.exited().pending, 0);
}
