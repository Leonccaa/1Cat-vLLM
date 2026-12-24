// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Who may wait for RAM, for how long, and who may go first.

use onecat_hostkv::prefix::{Page, SaveKind};

use super::*;

#[path = "hostkv_recall_full_tests.rs"]
mod full;

type Client = (CancellationToken, UnboundedReceiver<TokenOutput>);

const TURN: usize = 4 * PAGE;

/// A different conversation for each number.
fn prompt(n: usize, tokens: usize) -> Vec<i32> {
    vec![1_000 + n as i32; tokens]
}

/// An endpoint that exists only in RAM, on the given owners.
fn ram_endpoint(s: &mut ContinuousScheduler, tp: usize, tokens: &[i32], owners: &[usize]) {
    ram_key(s, tp, &PrefixKey::from_tokens(tokens, PAGE), owners);
}

fn ram_key(s: &mut ContinuousScheduler, tp: usize, key: &PrefixKey, owners: &[usize]) {
    assert_eq!(key.len(), owners.len());
    let h = history(s);
    // The directory only reads the owner of a source block, so any distinct IDs will do.
    let mut bindings = vec![0; owners.len() * (tp / 2)];
    let mut blocks = Vec::new();
    let mut pages = Vec::new();
    for (i, &owner) in owners.iter().enumerate() {
        let block = i * (tp / 2) + owner;
        let local = h.bind_fresh(owner).unwrap();
        bindings[block] = local;
        blocks.push(block as i32);
        pages.push(Page { owner, local });
    }
    // This synthetic RAM writer must not reuse a native restore slot.
    let kind = (SaveKind::Turn, None);
    let t = h
        .begin_save(key.as_slice(), &blocks, &bindings, i32::MAX, kind)
        .unwrap();
    for rank in 0..tp {
        h.complete(t.batch_id, rank, true);
    }
    for page in pages {
        assert!(h.release(page));
    }
    assert_eq!(h.longest(key.as_slice()), Some(key.len()));
}

fn ram_turn(s: &mut ContinuousScheduler, tp: usize, tokens: &[i32]) {
    let owners: Vec<_> = (0..tokens.len() / PAGE).map(|i| i % (tp / 2)).collect();
    ram_endpoint(s, tp, tokens, &owners);
}

fn sized(tp: usize, blocks: usize, slots: usize, active: usize) -> ContinuousScheduler {
    let mut s = scheduler(tp, blocks, slots, false, false);
    s.max_concurrency = active;
    s.free_gdn_slots.extend(100..100 + active as i32);
    s
}

fn restore(s: &mut ContinuousScheduler) -> HostKvSnapshotBatch {
    s.hostkv_next_restore().unwrap().expect("a restore starts")
}

fn no_restore(s: &mut ContinuousScheduler) {
    assert!(s.hostkv_next_restore().unwrap().is_none());
}

/// First position each request computes, in the order they were scheduled.
#[derive(Default)]
struct Firsts(Vec<(u64, i32)>);

impl Firsts {
    fn get(&self, id: u64) -> Option<i32> {
        self.0.iter().find(|r| r.0 == id).map(|r| r.1)
    }

    /// Run one step. Requests keep decoding unless listed in `finish`.
    fn step(&mut self, s: &mut ContinuousScheduler, finish: &[u64]) -> Option<ScheduledStep> {
        let w = match s.schedule_next()? {
            ScheduledWork::Standard(w) => w,
            _ => panic!("expected a standard step"),
        };
        let mut row = 0;
        let mut tokens = Vec::new();
        for seq in &w.seqs {
            if self.get(seq.seq_id).is_none() {
                self.0.push((seq.seq_id, w.input.positions[row]));
            }
            row += seq.chunk_tokens;
            let last = finish.contains(&seq.seq_id);
            tokens.push(if last { EOS } else { 42 });
        }
        take_bindings(s, false);
        s.commit_step_fast(&w, &tokens);
        Some(w)
    }

    /// Decode rounds can come first. Nobody else may start in between.
    fn until(&mut self, s: &mut ContinuousScheduler, id: u64) -> i32 {
        let started = self.0.len();
        for _ in 0..4 {
            self.step(s, &[]);
            if let Some(first) = self.get(id) {
                assert_eq!(self.0.len(), started + 1);
                return first;
            }
        }
        panic!("request {id} did not start, only {:?}", self.0);
    }
}

fn long_running(s: &mut ContinuousScheduler, id: u64, tokens: Vec<i32>) -> Client {
    let client = enqueue(s, id, tokens, None);
    s.waiting.back_mut().unwrap().req.sampling.max_tokens = 10_000;
    client
}

#[test]
fn another_key_waits_for_its_own_turn_whenever_it_arrives() {
    for tp in [2, 4] {
        for policy in [SchedulePolicy::Fcfs, SchedulePolicy::Lpm] {
            let mut s = sized(tp, 256, 8, 8).with_schedule_policy(policy);
            for n in 1..=4 {
                ram_turn(&mut s, tp, &prompt(n, TURN));
            }
            let mut firsts = Firsts::default();
            let _decoder = long_running(&mut s, 9, prompt(9, 3));
            firsts.step(&mut s, &[]);
            let _a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
            let _b = enqueue(&mut s, 2, prompt(2, TURN + 1), None);
            let a = restore(&mut s);
            let _c = enqueue(&mut s, 3, prompt(3, TURN + 1), None);
            let _cold = enqueue(&mut s, 5, prompt(5, TURN + 1), None);
            for _ in 0..12 {
                no_restore(&mut s);
                assert!(firsts.step(&mut s, &[]).is_some());
            }
            // An unrelated request computes and decodes. The others keep their turn.
            assert_eq!(firsts.0, [(9, 0), (5, 0)]);
            assert!(s.waiting.iter().all(|w| w.wait_steps == 0));

            finish(&mut s, &a, tp);
            let _d = enqueue(&mut s, 4, prompt(4, TURN + 1), None);
            no_restore(&mut s);
            assert!((2..=4).all(|id| s.hostkv_waiting(id)) && !s.hostkv_waiting(1));
            for id in 2..=4 {
                assert_eq!(firsts.until(&mut s, id - 1), TURN as i32);
                let next = restore(&mut s);
                finish(&mut s, &next, tp);
            }
            assert_eq!(firsts.until(&mut s, 4), TURN as i32);
            let stats = s.hostkv_recall_stats();
            assert_eq!((stats.submitted, stats.used), (4, 4));
            assert_eq!(stats.ram_hit_tokens, 4 * TURN as u64);
        }
    }
}

#[test]
fn sixteen_distinct_revisits_all_hit_and_end_up_running_together() {
    // One checkpoint slot is enough. Each request only needs it until its first step.
    for (tp, slots, policy) in [
        (2, 16, SchedulePolicy::Fcfs),
        (4, 16, SchedulePolicy::Lpm),
        (4, 2, SchedulePolicy::Fcfs),
        (2, 1, SchedulePolicy::Lpm),
    ] {
        let mut s = sized(tp, 512, slots, 17).with_schedule_policy(policy);
        for n in 0..16 {
            ram_turn(&mut s, tp, &prompt(n, TURN));
        }
        let mut firsts = Firsts::default();
        let _decoder = long_running(&mut s, 99, prompt(99, 3));
        firsts.step(&mut s, &[]);
        let _clients: Vec<_> = (0..16)
            .map(|n| long_running(&mut s, n as u64, prompt(n, TURN + 1)))
            .collect();
        let (mut current, mut decoded) = (Vec::<HostKvSnapshotBatch>::new(), 0);
        for turn in 0..200 {
            if turn % 3 == 0 {
                for b in current.drain(..).rev() {
                    finish(&mut s, &b, tp);
                }
            }
            let mut offers = [None, None];
            s.hostkv_poll_restore(&mut offers);
            current.extend(offers.into_iter().flatten());
            assert!(current.len() <= onecat_hostkv::prefix::COPY_DEPTH);
            let w = firsts.step(&mut s, &[]).expect("decoder stays runnable");
            decoded += usize::from(w.seqs.iter().any(|q| q.seq_id == 99));
            if s.waiting_count() == 0 && s.running.iter().all(|r| !r.is_prefilling()) {
                break;
            }
        }
        assert_eq!(s.running_count(), 17);
        let hits = (0..16).filter(|&id| firsts.get(id) == Some(TURN as i32));
        assert_eq!(hits.count(), 16, "TP{tp}, {slots} slots, {policy:?}");
        assert!(decoded > 16, "decoded {decoded} steps during the restores");
        let stats = s.hostkv_recall_stats();
        assert_eq!((stats.submitted, stats.published, stats.used), (16, 16, 16));
        assert_eq!(stats.ram_hit_tokens, 16 * TURN as u64);
    }
}

#[test]
fn a_longer_endpoint_is_restored_after_the_shared_one() {
    #[derive(Debug, PartialEq)]
    enum Cancel {
        No,
        InFlight,
        Published,
    }
    for cancel in [Cancel::No, Cancel::InFlight, Cancel::Published] {
        let mut s = sized(4, 256, 8, 8);
        let mut long = prompt(1, TURN);
        ram_turn(&mut s, 4, &long);
        long.extend(prompt(2, TURN));
        ram_turn(&mut s, 4, &long);
        long.push(7);
        let mut firsts = Firsts::default();
        let _decoder = long_running(&mut s, 9, prompt(9, 3));
        firsts.step(&mut s, &[]);

        let a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
        let _b = enqueue(&mut s, 2, long, None);
        let shared = restore(&mut s);
        assert_eq!(shared.indices.len(), 4);
        no_restore(&mut s);
        if cancel == Cancel::InFlight {
            a.0.cancel();
            firsts.step(&mut s, &[]);
            // The longer request is not a taker, so nothing keeps this copy.
            assert!(s.hostkv_restore_cancelled(shared.batch_id));
            (0..4).for_each(|rank| {
                vote(&mut s, &shared, rank, true);
            });
        } else {
            finish(&mut s, &shared, 4);
            if cancel == Cancel::Published {
                a.0.cancel();
            }
        }
        no_restore_unless(&mut s, cancel != Cancel::No, |s, b| {
            let copied = if cancel == Cancel::InFlight { 8 } else { 4 };
            assert_eq!(b.indices.len(), copied, "{cancel:?}");
            finish(s, &b, 4);
        });
        if cancel == Cancel::No {
            assert_eq!(firsts.until(&mut s, 1), TURN as i32);
            let rest = restore(&mut s);
            assert_eq!(
                rest.indices.len(),
                4,
                "only the part past the shared prefix"
            );
            finish(&mut s, &rest, 4);
        }
        assert_eq!(firsts.until(&mut s, 2), 2 * TURN as i32, "{cancel:?}");
        assert_eq!(s.hostkv_recall_stats().submitted, 2);
    }
}

fn no_restore_unless(
    s: &mut ContinuousScheduler,
    expected: bool,
    then: impl FnOnce(&mut ContinuousScheduler, HostKvSnapshotBatch),
) {
    let b = s.hostkv_next_restore().unwrap();
    assert_eq!(b.is_some(), expected);
    if let Some(b) = b {
        then(s, b);
    }
}

#[test]
fn the_owner_keeps_a_shorter_restore_when_its_longer_endpoint_cannot_fit() {
    // The longer endpoint has 40 pages on one owner, which has only 32 native blocks.
    let mut s = sized(4, 64, 4, 8);
    let mut long = prompt(1, TURN);
    ram_turn(&mut s, 4, &long);
    long.extend(prompt(2, 36 * PAGE));
    ram_endpoint(&mut s, 4, &long, &[0; 40]);
    long.push(7);
    let _a = enqueue(&mut s, 1, long.clone(), None);
    let b = restore(&mut s);
    assert_eq!(b.indices.len(), 4);
    no_restore(&mut s);
    s.evict_cancelled();
    assert!(!s.hostkv_restore_cancelled(b.batch_id));
    finish(&mut s, &b, 4);
    no_restore(&mut s);
    let mut firsts = Firsts::default();
    firsts.step(&mut s, &[1]);
    assert_eq!(firsts.0, [(1, TURN as i32)]);
    assert_eq!(s.hostkv_recall_stats().submitted, 1);
}

#[test]
fn a_reconnect_after_cancellation_gets_a_restore_of_its_own() {
    for active in [1, 8] {
        let mut s = sized(4, 128, 2, active);
        ram_turn(&mut s, 4, &prompt(1, TURN));
        let a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
        let old = restore(&mut s);
        a.0.cancel();
        s.evict_cancelled();
        assert!(s.hostkv_restore_cancelled(old.batch_id));

        let _c = enqueue(&mut s, 2, prompt(1, TURN + 1), None);
        for rank in 0..4 {
            no_restore(&mut s);
            assert!(s.hostkv_restore_cancelled(old.batch_id), "never revived");
            assert!(s.schedule_next().is_none(), "active limit {active}");
            assert_eq!(s.reject_unadmittable_waiting(), 0);
            assert_eq!(vote(&mut s, &old, rank, true), (rank == 3).then_some(false));
        }
        let new = restore(&mut s);
        assert_ne!(new.batch_id, old.batch_id);
        finish(&mut s, &new, 4);
        let w = step(&mut s, 2);
        assert_eq!(w.input.positions, [TURN as i32]);
        commit(&mut s, &w, EOS);
        let stats = s.hostkv_recall_stats();
        assert_eq!((stats.submitted, stats.published, stats.used), (2, 1, 1));
    }
}

#[test]
fn a_failed_restore_is_not_repeated_and_releases_only_its_own_requests() {
    let mut s = sized(4, 128, 4, 8);
    ram_turn(&mut s, 4, &prompt(1, TURN));
    ram_turn(&mut s, 4, &prompt(2, TURN));
    let _a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
    let _b = enqueue(&mut s, 2, prompt(2, TURN + 1), None);
    let a = restore(&mut s);
    for rank in 0..4 {
        vote(&mut s, &a, rank, rank != 2);
    }
    assert!(!s.hostkv_waiting(1) && s.hostkv_waiting(2));
    let b = restore(&mut s);
    let mut firsts = Firsts::default();
    firsts.step(&mut s, &[1]);
    assert_eq!(firsts.0, [(1, 0)]);
    finish(&mut s, &b, 4);
    firsts.step(&mut s, &[1, 2]);
    firsts.step(&mut s, &[1, 2]);
    assert_eq!(firsts.get(2), Some(TURN as i32));
}

/// Four small requests overlap at all times, with two more queued behind request 1.
/// Returns how many of them started before the revisit did, and where that one started.
fn overtakers(
    s: &mut ContinuousScheduler,
    mut next: impl FnMut(&mut ContinuousScheduler, u64) -> Client,
) -> (usize, i32) {
    let mut firsts = Firsts::default();
    let mut clients: Vec<_> = (100..104).map(|id| next(s, id)).collect();
    while s.waiting_count() > 0 {
        if let Some(b) = s.hostkv_next_restore().unwrap() {
            finish(s, &b, 4);
        }
        firsts.step(s, &[]);
    }
    clients.push(enqueue(s, 1, prompt(1, 48 * PAGE + 1), None));
    let earlier = firsts.0.len();
    let mut batch = None;
    for _ in 0..300 {
        while s.waiting.iter().filter(|w| w.req.id != 1).count() < 2 {
            let id = 100 + clients.len() as u64;
            clients.push(next(s, id));
        }
        if let Some(b) = batch.take() {
            finish(s, &b, 4);
        }
        batch = s.hostkv_next_restore().unwrap();
        let oldest: Vec<_> = s.running.iter().map(|r| r.req.id).take(1).collect();
        firsts.step(s, &oldest);
        while let Some(b) = s.hostkv_next_save() {
            finish(s, &b, 4);
        }
        if let Some(first) = firsts.get(1) {
            return (firsts.0.len() - earlier - 1, first);
        }
    }
    panic!("still waiting after {} others", firsts.0.len() - earlier);
}

#[test]
fn capacity_wait_is_bounded_under_a_stream_of_smaller_requests() {
    for policy in [SchedulePolicy::Fcfs, SchedulePolicy::Lpm] {
        for revisits in [false, true] {
            // 48 of 64 blocks for the long revisit, while small ones keep about 24 in use.
            let mut s = sized(4, 64, 8, 8).with_schedule_policy(policy);
            ram_turn(&mut s, 4, &prompt(1, 48 * PAGE));
            let (others, first) = overtakers(&mut s, |s, id| {
                let tokens = prompt(id as usize, 5 * PAGE + 1);
                if revisits {
                    ram_turn(s, 4, &tokens[..5 * PAGE]);
                }
                enqueue(s, id, tokens, None)
            });
            assert!(others <= 8, "{policy:?} {revisits}: overtaken by {others}");
            assert_eq!(first, 48 * PAGE as i32, "{policy:?} {revisits}");
        }
    }
}

#[test]
fn steps_during_another_copy_count_for_a_request_that_lacks_blocks() {
    let mut s = sized(4, 64, 8, 8);
    ram_turn(&mut s, 4, &prompt(1, 48 * PAGE));
    ram_turn(&mut s, 4, &prompt(2, TURN));
    ram_turn(&mut s, 4, &prompt(3, TURN));
    let mut firsts = Firsts::default();
    let decoder = long_running(&mut s, 9, prompt(9, 18 * PAGE));
    firsts.step(&mut s, &[]);
    while let Some(b) = s.hostkv_next_save() {
        finish(&mut s, &b, 4);
    }
    let _a = enqueue(&mut s, 1, prompt(1, 48 * PAGE + 1), None);
    let _b = enqueue(&mut s, 2, prompt(2, TURN + 1), None);
    let b = restore(&mut s);
    assert_eq!(b.indices.len(), 4);
    let _c = enqueue(&mut s, 3, prompt(3, TURN + 1), None);
    for _ in 0..s.lpm_max_wait_steps {
        no_restore(&mut s);
        firsts.step(&mut s, &[]);
    }
    // The limit is reached in the middle of the copy. Only its taker still goes first.
    let _cold = enqueue(&mut s, 4, prompt(4, 3), None);
    for _ in 0..5 {
        no_restore(&mut s);
        firsts.step(&mut s, &[]);
    }
    assert_eq!(firsts.0, [(9, 0)]);
    finish(&mut s, &b, 4);
    no_restore(&mut s);
    assert_eq!(firsts.until(&mut s, 2), TURN as i32);
    no_restore(&mut s);
    firsts.step(&mut s, &[2]);
    assert_eq!(firsts.0.len(), 2);
    decoder.0.cancel();
    s.evict_cancelled();
    let a = restore(&mut s);
    assert_eq!(a.indices.len(), 48);
    finish(&mut s, &a, 4);
    no_restore(&mut s);
    while firsts.get(1).is_none() {
        firsts.step(&mut s, &[2, 4]).expect("something can run");
    }
    assert_eq!(firsts.get(1), Some(48 * PAGE as i32));
}

#[test]
fn a_restore_does_not_take_the_blocks_an_overdue_native_request_waits_for() {
    let mut s = sized(4, 64, 8, 8);
    ram_turn(&mut s, 4, &prompt(2, 5 * PAGE));
    let mut firsts = Firsts::default();
    let _decoder = long_running(&mut s, 9, prompt(9, 8 * PAGE - 8));
    let small = long_running(&mut s, 8, prompt(8, 8 * PAGE - 8));
    while s.waiting_count() > 0 || s.running.iter().any(|r| r.is_prefilling()) {
        firsts.step(&mut s, &[]);
    }
    while let Some(b) = s.hostkv_next_save() {
        finish(&mut s, &b, 4);
    }
    // Needs 50 of the 48 free blocks. It has nothing in RAM.
    let _cold = enqueue(&mut s, 1, prompt(1, 50 * PAGE - 8), None);
    for _ in 0..s.lpm_max_wait_steps {
        no_restore(&mut s);
        firsts.step(&mut s, &[]);
    }
    let _revisit = enqueue(&mut s, 2, prompt(2, 5 * PAGE + 1), None);
    no_restore(&mut s);
    assert!(s.hostkv_waiting(2));
    small.0.cancel();
    assert_eq!(firsts.until(&mut s, 1), 0);
    assert_eq!(s.running_count(), 2, "without waiting for the decoder");
}

#[test]
fn waiting_past_the_limit_for_a_slot_that_a_save_holds_still_hits_ram() {
    for policy in [SchedulePolicy::Fcfs, SchedulePolicy::Lpm] {
        let mut s = sized(2, 128, 1, 8).with_schedule_policy(policy);
        ram_turn(&mut s, 2, &prompt(1, TURN));
        run_turn(&mut s, 2, &prompt(2, 2 * PAGE + 1), None);
        let saving = s.hostkv_next_save().unwrap();
        let mut firsts = Firsts::default();
        let _decoder = long_running(&mut s, 9, prompt(9, 3));
        firsts.step(&mut s, &[]);
        let _a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
        for _ in 0..s.lpm_max_wait_steps {
            no_restore(&mut s);
            assert!(firsts.step(&mut s, &[]).is_some());
        }
        // From here on nobody may pass, and the decoder still runs.
        let _late = enqueue(&mut s, 3, prompt(3, 3), None);
        for _ in 0..10 {
            no_restore(&mut s);
            assert_eq!(firsts.step(&mut s, &[]).unwrap().seqs[0].seq_id, 9);
        }
        assert_eq!(firsts.0, [(9, 0)]);
        finish(&mut s, &saving, 2);
        let b = restore(&mut s);
        // A started copy holds nobody else.
        assert_eq!(firsts.until(&mut s, 3), 0);
        finish(&mut s, &b, 2);
        assert_eq!(firsts.until(&mut s, 1), TURN as i32);
    }
}

#[test]
fn a_long_shortage_on_one_owner_falls_back_to_native_admission() {
    let mut s = sized(4, 64, 4, 8);
    // 24 pages on owner 0. The decoder holds 10 blocks there, so 22 are left.
    ram_endpoint(&mut s, 4, &prompt(1, 24 * PAGE), &[0; 24]);
    let mut firsts = Firsts::default();
    let _decoder = long_running(&mut s, 9, prompt(9, 20 * PAGE - 8));
    firsts.step(&mut s, &[]);
    while let Some(b) = s.hostkv_next_save() {
        finish(&mut s, &b, 4);
    }
    let _a = enqueue(&mut s, 1, prompt(1, 24 * PAGE + 1), None);
    no_restore(&mut s);
    assert!(s.hostkv_waiting(1));
    for _ in 0..s.lpm_max_wait_steps {
        no_restore(&mut s);
        firsts.step(&mut s, &[]);
    }
    assert_eq!(firsts.0, [(9, 0)]);
    no_restore(&mut s);
    assert_eq!(firsts.until(&mut s, 1), 0);
}

#[test]
fn the_lane_does_not_pass_a_capacity_wait_that_reached_the_limit() {
    let mut s = scheduler(4, 512, 4, true, false);
    ram_turn(&mut s, 4, &prompt(1, 400 * PAGE));
    let mut firsts = Firsts::default();
    let _decoder = long_running(&mut s, 9, prompt(9, 150 * PAGE - 8));
    firsts.step(&mut s, &[]);
    let _a = enqueue(&mut s, 1, prompt(1, 400 * PAGE + 1), None);
    let mut passed = 0;
    let mut clients = Vec::new();
    for id in 100..130 {
        clients.push(enqueue(&mut s, id, prompt(id as usize, 130 * PAGE), None));
        no_restore(&mut s);
        passed += s.try_admit_to_lane();
        while let Some(task) = s.next_lane_chunk(PrefillLaneTier::Full) {
            take_bindings(&mut s, true);
            s.complete_lane_chunk(task.req_id, task.next_computed_tokens);
        }
        let short: Vec<_> = s.running.iter().map(|r| r.req.id).collect();
        let short: Vec<_> = short.into_iter().filter(|&id| id != 9).collect();
        firsts.step(&mut s, &short);
        while let Some(b) = s.hostkv_next_save() {
            finish(&mut s, &b, 4);
        }
    }
    assert!((1..=8).contains(&passed), "{passed} passed on the lane");
    assert_eq!(s.lane.jobs.len(), 0);
    assert_eq!(s.running_count(), 1);
}

#[test]
fn while_pausing_only_the_current_restore_is_waited_for() {
    let mut s = sized(4, 256, 8, 8);
    let mut long = prompt(1, TURN);
    ram_turn(&mut s, 4, &long);
    long.extend(prompt(2, TURN));
    ram_turn(&mut s, 4, &long);
    long.push(7);
    ram_turn(&mut s, 4, &prompt(3, TURN));
    let _a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
    let _b = enqueue(&mut s, 2, long, None);
    let _c = enqueue(&mut s, 3, prompt(3, TURN + 1), None);
    let a = restore(&mut s);
    s.hostkv_pause_restore();
    let waiting = [1, 2, 3].map(|id| s.hostkv_waiting(id));
    assert_eq!(waiting, [true, true, false]);
    finish(&mut s, &a, 4);
    s.hostkv_pause_restore();
    assert!([1, 2, 3].iter().all(|&id| !s.hostkv_waiting(id)));
}

/// An embedding that needs every free block takes the native copies of idle prefixes.
fn embed_over_idle_prefixes(s: &mut ContinuousScheduler) {
    let tokens = s.kv_pool.free_blocks() * PAGE;
    let (id, slot, ..) = s.alloc_temp_embed_seq(tokens).unwrap();
    take_bindings(s, false);
    s.free_temp_embed_seq(id, slot);
}

/// Request 2 is first looked up while its only copy is native. The save that puts it in
/// RAM ends during the restore for request 1, or while that one waits for its taker.
fn save_ends_after_a_miss(tp: usize, policy: SchedulePolicy, ready: bool, adopted: bool) {
    let mut s = sized(tp, 64, 3, 8).with_schedule_policy(policy);
    ram_turn(&mut s, tp, &prompt(1, TURN));
    let key = run_turn(&mut s, 11, &prompt(2, TURN + 1), None);
    let save = s.hostkv_next_save().unwrap();
    let _a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
    let _b = enqueue(&mut s, 2, prompt(2, TURN + 1), None);
    let _same = enqueue(&mut s, 3, prompt(2, TURN + 5), None);
    let _other = enqueue(&mut s, 4, prompt(4, TURN + 1), None);
    let a = restore(&mut s);
    assert!(s.hostkv_waiting(1));
    assert!((2..=4).all(|id| !s.hostkv_waiting(id)));
    if ready {
        finish(&mut s, &a, tp);
        no_restore(&mut s);
    }
    for rank in 0..tp {
        let verdict = (rank == tp - 1).then_some(adopted);
        assert_eq!(vote(&mut s, &save, rank, adopted || rank != 0), verdict);
    }
    // The native copy is still there, so nobody has to wait for the new one in RAM.
    no_restore(&mut s);
    assert!((2..=4).all(|id| !s.hostkv_waiting(id)));
    embed_over_idle_prefixes(&mut s);
    assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 0);
    no_restore(&mut s);
    assert_eq!([2, 3].map(|id| s.hostkv_waiting(id)), [adopted; 2]);
    assert!(!s.hostkv_waiting(4), "still a miss");

    let mut firsts = Firsts::default();
    if !ready {
        while firsts.get(4).is_none() {
            no_restore(&mut s);
            firsts.step(&mut s, &[]).expect("an unrelated request runs");
        }
        assert_eq!(firsts.get(1), None);
        finish(&mut s, &a, tp);
    }
    for _ in 0..20 {
        if let Some(b) = s.hostkv_next_restore().unwrap() {
            finish(&mut s, &b, tp);
        }
        firsts.step(&mut s, &[]).expect("something can run");
        if s.waiting_count() == 0 {
            break;
        }
    }
    let reused = if adopted { TURN as i32 } else { 0 };
    assert_eq!(firsts.get(1), Some(TURN as i32));
    assert_eq!(firsts.get(2), Some(reused));
    assert_eq!(firsts.get(4), Some(0));
    if adopted {
        assert_eq!(firsts.get(3), Some(reused));
    }
    let copies = 1 + u64::from(adopted);
    assert_eq!(s.hostkv_recall_stats().submitted, copies, "one per key");
}

#[test]
fn a_save_that_ends_during_another_restore_replaces_an_earlier_miss() {
    for tp in [2, 4] {
        for policy in [SchedulePolicy::Fcfs, SchedulePolicy::Lpm] {
            for ready in [false, true] {
                save_ends_after_a_miss(tp, policy, ready, true);
            }
        }
    }
}

#[test]
fn a_failed_save_leaves_an_earlier_miss_free_to_run() {
    for ready in [false, true] {
        save_ends_after_a_miss(2, SchedulePolicy::Fcfs, ready, false);
    }
}

/// All running slots are taken and no restore is under way, so every poll could start one.
/// An endpoint put into the directory behind the scheduler's back shows whether a poll
/// looks up an earlier miss again.
#[test]
fn a_published_save_extends_a_miss_or_partial_match_between_restores() {
    for (tp, policy, adopted) in [
        (2, SchedulePolicy::Fcfs, true),
        (4, SchedulePolicy::Lpm, true),
        (2, SchedulePolicy::Lpm, false),
        (4, SchedulePolicy::Fcfs, false),
    ] {
        let mut s = sized(tp, 64, 3, 1).with_schedule_policy(policy);
        if tp == 4 && adopted {
            // An existing short match must not hide a later longer checkpoint.
            ram_turn(&mut s, tp, &prompt(2, PAGE));
        }
        let key = run_turn(&mut s, 11, &prompt(2, TURN + 1), None);
        let save = s.hostkv_next_save().unwrap();
        let mut firsts = Firsts::default();
        let decoder = long_running(&mut s, 9, prompt(9, 3));
        firsts.step(&mut s, &[]);
        let _b = enqueue(&mut s, 2, prompt(2, TURN + 1), None);
        let _same = enqueue(&mut s, 3, prompt(2, TURN + 5), None);
        let _other = enqueue(&mut s, 4, prompt(4, TURN + 1), None);
        no_restore(&mut s);
        for rank in 0..tp {
            let verdict = (rank == tp - 1).then_some(adopted);
            assert_eq!(vote(&mut s, &save, rank, adopted || rank != 0), verdict);
        }
        ram_turn(&mut s, tp, &prompt(4, TURN));
        // Requests 2 and 3 still have the native copy, and nobody looks for request 4.
        for _ in 0..12 {
            no_restore(&mut s);
            assert!((2..=4).all(|id| !s.hostkv_waiting(id)));
            firsts.step(&mut s, &[]).expect("the decoder can run");
        }
        assert_eq!(firsts.0, [(9, 0)]);

        embed_over_idle_prefixes(&mut s);
        assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 0);
        no_restore_unless(&mut s, adopted, |s, b| {
            assert_eq!(
                [2, 3, 4].map(|id| s.hostkv_waiting(id)),
                [true, true, false]
            );
            finish(s, &b, tp);
        });
        no_restore(&mut s);
        decoder.0.cancel();
        s.evict_cancelled();
        let reused = if adopted { TURN as i32 } else { 0 };
        assert_eq!(firsts.until(&mut s, 2), reused, "TP{tp} {policy:?}");
        assert_eq!(s.hostkv_recall_stats().submitted, u64::from(adopted));
    }
}

#[test]
fn long_waiting_prompts_cannot_fill_the_host_budget_or_hide_a_later_match() {
    let mut s = sized(4, 64, 4, 4);
    ram_turn(&mut s, 4, &prompt(128, TURN));
    let _clients: Vec<_> = (1..=128)
        .map(|n| enqueue(&mut s, n, prompt(n as usize, PAGE * 32 + 1), None))
        .collect();
    let batch = restore(&mut s);
    assert!(s.hostkv_waiting(128));
    for _ in 0..2 {
        no_restore(&mut s);
        let words = s.hostkv.as_ref().unwrap().recall.cached_key_words();
        assert!((1..=64).contains(&words), "cached {words} words");
    }
    finish(&mut s, &batch, 4);
    assert_eq!(s.hostkv_recall_stats().published, 1);
}

#[test]
fn no_room_for_a_checkpoint_needs_no_waiting_keys() {
    let mut s = scheduler_with_budget(2, 64, 3, false, false, STATE_BYTES - 1);
    let _client = enqueue(&mut s, 7, prompt(7, TURN + 1), None);
    no_restore(&mut s);
    s.hostkv_pause_restore();
    assert_eq!(s.hostkv.as_ref().unwrap().recall.cached_key_words(), 0);
}

#[test]
fn an_uncached_miss_is_rechecked_only_on_publication() {
    let mut s = sized(4, 64, 4, 4);
    ram_turn(&mut s, 4, &prompt(1, TURN));
    let _a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
    let _b = enqueue(&mut s, 2, prompt(2, 56 * PAGE + 1), None);
    let batch = restore(&mut s);
    assert_eq!(s.hostkv.as_ref().unwrap().recall.cached_key_words(), 4);
    let tokens = prompt(2, TURN);
    ram_turn(&mut s, 4, &tokens);
    // A directory entry alone is not a notification. Do not hash the long prompt again.
    no_restore(&mut s);
    assert!(!s.hostkv_waiting(2));
    let key = PrefixKey::from_tokens(&tokens, PAGE);
    let state = s.hostkv.as_mut().unwrap();
    state.recall.saved(key.as_slice(), &mut s.waiting);
    no_restore(&mut s);
    assert!(s.hostkv_waiting(2));
    finish(&mut s, &batch, 4);
    assert!(s.hostkv_yield_published());
    let b = restore(&mut s);
    finish(&mut s, &b, 4);
}

#[test]
fn one_restore_serves_more_requests_than_the_full_key_budget() {
    let mut s = sized(4, 64, 4, 4);
    ram_turn(&mut s, 4, &prompt(1, TURN));
    let _clients: Vec<_> = (1..=1024)
        .map(|n| enqueue(&mut s, n, prompt(1, TURN + 1), None))
        .collect();
    let batch = restore(&mut s);
    assert!(s.waiting.iter().all(|w| s.hostkv_waits(w)));
    finish(&mut s, &batch, 4);
    no_restore(&mut s);
    assert!(s.waiting.iter().all(|w| !s.hostkv_waits(w)));
    assert_eq!(s.hostkv_recall_stats().published, 1);
}
