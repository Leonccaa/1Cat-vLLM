// SPDX-License-Identifier: Apache-2.0
// The reply collector of a PP stage: the first error of any rank ends the collection at once,
// whatever the order in which the ranks reply.

use std::sync::mpsc;
use std::time::Duration;

use super::{RankDone, StageRankReply, StageReplyCollector, StageStepReply};

/// The longest a collection may take where the test expects it to return at once.
const AT_ONCE: Duration = Duration::from_secs(5);
/// How long a collection that must still wait is watched.
const STILL_WAITING: Duration = Duration::from_millis(200);

type Collected = (StageReplyCollector, anyhow::Result<StageStepReply>);

fn empty_reply() -> anyhow::Result<StageRankReply> {
    Ok(StageRankReply::Ready(StageStepReply::Empty))
}

/// Runs `collect_next` on a thread, so a collection that waits for ever shows as a timeout.
fn collect_in_thread(collector: StageReplyCollector) -> mpsc::Receiver<Collected> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut collector = collector;
        let result = collector.collect_next();
        let _ = tx.send((collector, result));
    });
    rx
}

#[test]
fn the_error_of_any_rank_ends_the_collection_without_waiting_for_the_ranks_before_it() {
    let (tx, rx) = mpsc::channel::<RankDone>();
    // Rank 0 never replies, as a rank that waits for the failed one at a host barrier.
    tx.send((1, Err(anyhow::anyhow!("rank 1 failed")))).unwrap();
    let (_, reply) = collect_in_thread(StageReplyCollector::new(rx, 2))
        .recv_timeout(AT_ONCE)
        .expect("the error of rank 1 must not wait for rank 0");
    let message = reply.unwrap_err().to_string();
    assert!(
        message.contains("rank 1") && message.contains("rank 1 failed"),
        "{message}"
    );
    drop(tx);
}

#[test]
fn a_step_is_complete_when_every_rank_has_replied_and_a_rank_ahead_keeps_its_next_reply() {
    let (tx, rx) = mpsc::channel::<RankDone>();
    // Rank 1 is a step ahead of rank 0.
    tx.send((1, empty_reply())).unwrap();
    tx.send((1, empty_reply())).unwrap();
    let first = collect_in_thread(StageReplyCollector::new(rx, 2));
    assert!(
        first.recv_timeout(STILL_WAITING).is_err(),
        "the step is not complete before rank 0 has replied"
    );
    tx.send((0, empty_reply())).unwrap();
    let (collector, reply) = first.recv_timeout(AT_ONCE).expect("step 1 is complete");
    assert!(matches!(reply.unwrap(), StageStepReply::Empty));
    // Rank 1's second reply was kept: step 2 needs only rank 0 now.
    tx.send((0, empty_reply())).unwrap();
    let (_, reply) = collect_in_thread(collector)
        .recv_timeout(AT_ONCE)
        .expect("step 2 is complete");
    assert!(matches!(reply.unwrap(), StageStepReply::Empty));
}

#[test]
fn every_collection_after_a_failed_step_fails() {
    let (tx, rx) = mpsc::channel::<RankDone>();
    tx.send((1, Err(anyhow::anyhow!("rank 1 failed")))).unwrap();
    let (collector, reply) = collect_in_thread(StageReplyCollector::new(rx, 2))
        .recv_timeout(AT_ONCE)
        .expect("the failed step");
    assert!(reply.is_err());
    // Rank 0's reply to the failed step arrives late and rank 1 replies to the next step: the two
    // must not be taken for a complete step.
    tx.send((0, empty_reply())).unwrap();
    tx.send((1, empty_reply())).unwrap();
    let (_, reply) = collect_in_thread(collector)
        .recv_timeout(AT_ONCE)
        .expect("a collection after a failed step returns at once");
    let message = reply.unwrap_err().to_string();
    assert!(message.contains("rank 1 failed"), "{message}");
}

#[test]
fn a_collector_whose_rank_workers_are_all_gone_fails() {
    let (tx, rx) = mpsc::channel::<RankDone>();
    drop(tx);
    let (_, reply) = collect_in_thread(StageReplyCollector::new(rx, 2))
        .recv_timeout(AT_ONCE)
        .expect("a closed channel ends the collection");
    assert!(reply.is_err());
}
