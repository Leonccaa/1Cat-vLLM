// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Polls while every running slot is taken: no repeated hashing, and restores that still
//! start ahead of time.

use super::super::super::vision_prefix::KEY_BLOCKS;
use super::*;

fn hashed(f: impl FnOnce()) -> usize {
    let before = KEY_BLOCKS.with(|n| n.get());
    f();
    KEY_BLOCKS.with(|n| n.get()) - before
}

/// One slot, taken by request 99, which keeps decoding.
fn full(blocks: usize, policy: SchedulePolicy) -> (ContinuousScheduler, Firsts, Client) {
    let mut s = sized(4, blocks, 4, 1).with_schedule_policy(policy);
    s.max_context = blocks * PAGE;
    let mut firsts = Firsts::default();
    let decoder = long_running(&mut s, 99, prompt(99, 3));
    firsts.step(&mut s, &[]);
    (s, firsts, decoder)
}

/// Has nothing in RAM. Its key and one minimum charge leave no room for 20 blocks.
fn fill_budget(s: &mut ContinuousScheduler) -> Client {
    let tokens = prompt(50, (s.kv_pool.total_blocks() - 16) * PAGE);
    enqueue(s, 50, tokens, None)
}

fn cached(s: &ContinuousScheduler) -> usize {
    s.hostkv.as_ref().unwrap().recall.cached_key_words()
}

/// Fifteen overdue cold prompts that fit, then a revisit that has to wait for blocks.
#[test]
fn a_long_queue_is_not_hashed_again_while_every_slot_is_taken() {
    for mtp in [false, true] {
        let mut s = scheduler(4, 512, 8, false, mtp);
        (s.max_concurrency, s.max_context) = (1, 512 * PAGE);
        let _decoder = long_running(&mut s, 99, prompt(99, 20 * PAGE));
        s.schedule_next().unwrap();
        let _cold: Vec<_> = (0..15)
            .map(|n| enqueue(&mut s, n, prompt(n as usize, 200 * PAGE), None))
            .collect();
        for _ in 0..s.lpm_max_wait_steps {
            s.age_waiting();
        }
        for n in [50, 51] {
            let key = s.admission_prefix_key(&prompt(n, TURN + 1), &[], 0, usize::MAX);
            ram_key(&mut s, 4, &key, &[0, 1, 0, 1]);
        }
        let mut tokens = prompt(50, TURN + 1);
        tokens.resize(511 * PAGE, 7);
        let _revisit = enqueue(&mut s, 50, tokens, None);

        assert_eq!(hashed(|| no_restore(&mut s)), 15 * 199 + 510);
        assert_eq!(cached(&s), 2 * 199);
        assert!(s.hostkv_waiting(50));
        for _ in 0..10 {
            assert_eq!(hashed(|| no_restore(&mut s)), 0, "MTP {mtp}");
            s.age_waiting();
        }
        // Overdue by now. Nobody else may start a restore ahead of it.
        let _later = enqueue(&mut s, 51, prompt(51, TURN + 1), None);
        no_restore(&mut s);
        assert!(s.hostkv_waiting(50));
    }
}

#[test]
fn a_copy_and_its_taker_do_not_make_the_rest_of_the_queue_hash_again() {
    let (mut s, mut firsts, decoder) = full(256, SchedulePolicy::Fcfs);
    for n in 1..=6 {
        ram_turn(&mut s, 4, &prompt(n, 100 * PAGE));
    }
    let _clients: Vec<_> = (1..=6)
        .map(|n| enqueue(&mut s, n, prompt(n as usize, 100 * PAGE + 1), None))
        .collect();
    let batch = restore(&mut s);
    let quiet = |s: &mut ContinuousScheduler, firsts: &mut Firsts| {
        for _ in 0..4 {
            let n = hashed(|| {
                no_restore(s);
                s.hostkv_poll_cancellations();
            });
            assert_eq!(n, 0);
            firsts.step(s, &[]).expect("the decoder can run");
        }
    };
    quiet(&mut s, &mut firsts);
    assert!((1..=6).all(|id| s.hostkv_waiting(id)));
    finish(&mut s, &batch, 4);
    quiet(&mut s, &mut firsts);
    assert!(!s.hostkv_waiting(1) && (2..=6).all(|id| s.hostkv_waiting(id)));
    decoder.0.cancel();
    no_restore(&mut s);
    assert_eq!(firsts.until(&mut s, 1), 100 * PAGE as i32);
}

#[test]
fn a_copy_is_kept_for_its_owner_without_hashing_the_prompts_ahead_of_it() {
    let (mut s, _, _decoder) = full(256, SchedulePolicy::Fcfs);
    for n in [1, 2] {
        ram_turn(&mut s, 4, &prompt(n, TURN));
    }
    let _cold = enqueue(&mut s, 50, prompt(50, 100 * PAGE), None);
    let mut tokens = prompt(1, TURN);
    tokens.resize(255 * PAGE, 7);
    let _short_of_blocks = enqueue(&mut s, 1, tokens, None);
    let _owner = enqueue(&mut s, 2, prompt(2, TURN + 1), None);
    let batch = restore(&mut s);
    no_restore(&mut s);
    assert_eq!(cached(&s), 99 + 4);
    assert_eq!(hashed(|| s.hostkv_poll_cancellations()), 0);
    finish(&mut s, &batch, 4);
    assert_eq!(hashed(|| no_restore(&mut s)), 0);
    assert_eq!(s.hostkv_restore_ready(), 1);
}

/// Each copy overlaps the request before it, also for prompts outside the key budget.
#[test]
fn restores_still_start_before_a_slot_is_free() {
    for policy in [SchedulePolicy::Fcfs, SchedulePolicy::Lpm] {
        let (mut s, mut firsts, decoder) = full(256, policy);
        for n in 1..=4 {
            ram_turn(&mut s, 4, &prompt(n, 100 * PAGE));
        }
        let _clients: Vec<_> = (1..=4)
            .map(|n| long_running(&mut s, n, prompt(n as usize, 100 * PAGE + 1)))
            .collect();
        let mut current = 99;
        decoder.0.cancel();
        let first = restore(&mut s);
        finish(&mut s, &first, 4);
        for id in 1..=4 {
            no_restore(&mut s);
            let start = firsts.until(&mut s, id);
            assert_eq!(start, 100 * PAGE as i32, "{policy:?} {id}");
            assert_eq!((s.running_count(), s.running[0].req.id), (1, id));
            assert_ne!(current, id);
            current = id;
            if id < 4 {
                let next = restore(&mut s);
                assert_eq!(s.running_count(), 1, "started with no slot free");
                finish(&mut s, &next, 4);
                firsts.step(&mut s, &[id]);
            }
        }
        assert_eq!(s.hostkv_recall_stats().submitted, 4);
    }
}

/// The request outside the budget was looked up while somebody else's copy was under way.
#[test]
fn a_copy_that_fails_or_loses_its_taker_leaves_the_next_one_to_start() {
    for cancel in [false, true] {
        let (mut s, _, _decoder) = full(256, SchedulePolicy::Fcfs);
        ram_turn(&mut s, 4, &prompt(1, TURN));
        ram_turn(&mut s, 4, &prompt(2, 20 * PAGE));
        let a = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
        let _cold = fill_budget(&mut s);
        let _b = enqueue(&mut s, 2, prompt(2, 20 * PAGE + 1), None);
        let first = restore(&mut s);
        no_restore(&mut s);
        assert_eq!(cached(&s), 4 + 239);
        assert!(s.hostkv_waiting(2));
        if cancel {
            a.0.cancel();
            s.evict_cancelled();
            assert!(s.hostkv_restore_cancelled(first.batch_id));
        }
        for rank in 0..4 {
            vote(&mut s, &first, rank, cancel || rank != 0);
        }
        let next = restore(&mut s);
        assert_eq!((next.indices.len(), s.running_count()), (20, 1));
    }
}

/// Published or refused, a save returns what it held. An unrelated endpoint is enough.
#[test]
fn the_end_of_a_save_gives_a_capacity_wait_another_look() {
    for adopted in [false, true] {
        let mut s = sized(4, 256, 1, 1);
        ram_turn(&mut s, 4, &prompt(2, 20 * PAGE));
        run_turn(&mut s, 11, &prompt(11, 2 * PAGE + 1), None);
        let save = s.hostkv_next_save().unwrap();
        let _decoder = long_running(&mut s, 99, prompt(99, 3));
        Firsts::default().step(&mut s, &[]);
        let _cold = fill_budget(&mut s);
        let _b = enqueue(&mut s, 2, prompt(2, 20 * PAGE + 1), None);
        // The save holds the only checkpoint slot.
        for _ in 0..3 {
            no_restore(&mut s);
        }
        assert_eq!(cached(&s), 239);
        assert!(s.hostkv_waiting(2));
        for rank in 0..4 {
            vote(&mut s, &save, rank, adopted);
        }
        assert_eq!(restore(&mut s).indices.len(), 20);
    }
}

/// The native copy was enough at the last look and is gone by the time the slot frees.
#[test]
fn a_cancelled_request_does_not_let_an_old_answer_through() {
    let mut s = sized(4, 256, 4, 1);
    let key = save_turn(&mut s, 4, 11, &prompt(2, 20 * PAGE + 1));
    let mut firsts = Firsts::default();
    let decoder = long_running(&mut s, 99, prompt(99, 3));
    firsts.step(&mut s, &[]);
    let cold = fill_budget(&mut s);
    let _b = enqueue(&mut s, 2, prompt(2, 20 * PAGE + 1), None);
    no_restore(&mut s);
    assert_eq!(cached(&s), 239);
    assert!(!s.hostkv_waiting(2));
    embed_over_idle_prefixes(&mut s);
    assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 0);
    cold.0.cancel();
    decoder.0.cancel();
    // The cancelled request is still in the running set here.
    let b = restore(&mut s);
    assert!(s.schedule_next().is_none());
    finish(&mut s, &b, 4);
    assert_eq!(firsts.until(&mut s, 2), 20 * PAGE as i32);
}

/// One checkpoint slot. Request 2 has a copy in RAM and the only native one. The restore for
/// request 1, right behind it in the queue, takes that slot. Request 2 is outside the key
/// budget unless `cached`.
struct Displaced {
    s: ContinuousScheduler,
    firsts: Firsts,
    /// Requests 99 (running), 50 (cold), 2 and 1.
    clients: [Client; 4],
    batch: HostKvSnapshotBatch,
}

const LONG: usize = 20 * PAGE;

fn displaced(cached_key: bool) -> Displaced {
    let mut s = sized(4, 512, 1, 1);
    s.max_context = 512 * PAGE;
    ram_turn(&mut s, 4, &prompt(1, TURN));
    let key = save_turn(&mut s, 4, 11, &prompt(2, LONG + 1));
    let mut firsts = Firsts::default();
    let decoder = long_running(&mut s, 99, prompt(99, 3));
    firsts.step(&mut s, &[]);
    let cold = if cached_key {
        enqueue(&mut s, 50, prompt(50, 470 * PAGE), None)
    } else {
        fill_budget(&mut s)
    };
    let revisit = enqueue(&mut s, 2, prompt(2, LONG + 1), None);
    no_restore(&mut s);
    assert_eq!(s.peek_matched_prefix_blocks(key.as_slice()), 20);
    assert!(!s.hostkv_waiting(2));
    let other = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
    let batch = restore(&mut s);
    assert_eq!(batch.indices.len(), 4);
    assert_eq!(s.peek_matched_prefix_blocks(key.as_slice()), 0);
    assert_eq!(cached(&s), if cached_key { 469 + 20 + 4 } else { 495 + 4 });
    Displaced {
        s,
        firsts,
        clients: [decoder, cold, revisit, other],
        batch,
    }
}

/// Also without another poll in between, and for a key that is looked up every time.
#[test]
fn a_native_copy_displaced_by_a_later_restore_is_no_longer_relied_on() {
    for cached_key in [false, true] {
        for polls in [0, 1, 3] {
            let mut d = displaced(cached_key);
            let (s, [decoder, cold, ..]) = (&mut d.s, &d.clients);
            cold.0.cancel();
            for _ in 0..polls {
                no_restore(s);
            }
            assert!(s.hostkv_waiting(2), "{cached_key} {polls}");
            decoder.0.cancel();
            assert!(s.schedule_next().is_none(), "{cached_key} {polls}");
            finish(s, &d.batch, 4);
            no_restore(s);
            assert_eq!(d.firsts.until(s, 1), TURN as i32);
            let own = restore(s);
            assert!(own.indices.is_empty()); // Only the state slot was lost.
            finish(s, &own, 4);
            d.firsts.step(s, &[1]);
            assert_eq!(d.firsts.until(s, 2), LONG as i32);
        }
    }
}

/// The slot comes back with every running slot still taken, and nobody saves anything.
#[test]
fn a_displaced_request_restores_first_once_the_copy_ahead_of_it_is_drained() {
    for adopted in [false, true] {
        let mut d = displaced(false);
        let s = &mut d.s;
        ram_turn(s, 4, &prompt(3, TURN));
        let _later = enqueue(s, 3, prompt(3, TURN + 1), None);
        no_restore(s);
        // It knows what it waits for.
        assert_eq!(hashed(|| no_restore(s)), 0);
        d.clients[3].0.cancel();
        s.evict_cancelled();
        for rank in 0..4 {
            vote(s, &d.batch, rank, true);
        }
        let own = restore(s);
        assert_eq!((own.indices.len(), s.running_count()), (0, 1));
        for rank in 0..4 {
            vote(s, &own, rank, adopted);
        }
        d.clients[0].0.cancel();
        d.clients[1].0.cancel();
        no_restore_unless(s, !adopted, |_, b| assert_eq!(b.indices.len(), 4));
        let start = if adopted { LONG as i32 } else { 0 };
        assert_eq!(d.firsts.until(s, 2), start);
    }
}

/// A native hit outside the key budget is checked by its checkpoint, not hashed again.
#[test]
fn a_native_hit_is_looked_up_again_only_after_it_is_gone() {
    let mut s = sized(4, 256, 4, 1);
    save_turn(&mut s, 4, 11, &prompt(2, LONG + 1));
    let _decoder = long_running(&mut s, 99, prompt(99, 3));
    Firsts::default().step(&mut s, &[]);
    let _cold = fill_budget(&mut s);
    let _b = enqueue(&mut s, 2, prompt(2, LONG + 1), None);
    assert_eq!(hashed(|| no_restore(&mut s)), 239 + 20);
    for _ in 0..4 {
        assert_eq!(hashed(|| no_restore(&mut s)), 0);
        assert!(!s.hostkv_waiting(2));
    }
    embed_over_idle_prefixes(&mut s);
    assert_eq!(restore(&mut s).indices.len(), 20);
}

/// Its own restore was refused. It starts no other, but another caller's still helps.
#[test]
fn a_refused_request_joins_a_later_restore_of_the_same_key() {
    for outside in [false, true] {
        for poll in [false, true] {
            for cancel_owner in [false, true] {
                for publish in [false, true] {
                    join_retry(outside, poll, cancel_owner, publish);
                }
            }
        }
    }
}

fn join_retry(outside: bool, poll: bool, cancel_owner: bool, publish: bool) {
    let (mut s, mut firsts, decoder) = full(256, SchedulePolicy::Fcfs);
    ram_turn(&mut s, 4, &prompt(2, LONG));
    let cold = outside.then(|| fill_budget(&mut s));
    let _a = enqueue(&mut s, 2, prompt(2, LONG + 1), None);
    let first = restore(&mut s);
    for rank in 0..4 {
        vote(&mut s, &first, rank, rank != 2);
    }
    for _ in 0..3 {
        no_restore(&mut s);
        assert!(!s.hostkv_waiting(2));
    }
    let b = enqueue(&mut s, 3, prompt(2, LONG + 1), None);
    let second = restore(&mut s);
    if poll {
        no_restore(&mut s);
        if outside {
            assert_eq!(hashed(|| no_restore(&mut s)), 0);
        }
    }
    assert!(s.hostkv_waiting(2));
    if cancel_owner {
        b.0.cancel();
    }
    if let Some(cold) = cold {
        cold.0.cancel();
    }
    decoder.0.cancel();
    assert!(s.schedule_next().is_none());
    assert!(!s.hostkv_restore_cancelled(second.batch_id));
    for rank in 0..4 {
        vote(&mut s, &second, rank, publish || rank != 2);
    }
    assert_eq!(
        firsts.until(&mut s, 2),
        if publish { LONG as i32 } else { 0 }
    );
    assert_eq!(s.hostkv_recall_stats().submitted, 2);
}

/// With every slot taken, an overdue native request keeps its turn only if it lacks blocks.
#[test]
fn an_overdue_native_request_is_weighed_with_its_resident_prefix() {
    for (resident, starts) in [(false, false), (true, true)] {
        let mut s = sized(4, 256, 4, 1);
        if resident {
            save_turn(&mut s, 4, 11, &prompt(1, 60 * PAGE + 1));
        }
        let mut firsts = Firsts::default();
        // The prefix is shared with the running request, so it needs no blocks of its own.
        let mut tokens = prompt(1, 60 * PAGE + 1);
        tokens.extend(prompt(99, 60 * PAGE));
        let _decoder = long_running(&mut s, 99, tokens);
        firsts.step(&mut s, &[]);
        while let Some(b) = s.hostkv_next_save() {
            finish(&mut s, &b, 4);
        }
        let mut tokens = prompt(if resident { 1 } else { 3 }, 60 * PAGE + 1);
        tokens.extend(prompt(3, 90 * PAGE));
        let _native = enqueue(&mut s, 1, tokens, None);
        for _ in 0..s.lpm_max_wait_steps {
            s.age_waiting();
        }
        assert!(!s.whole_prompt_fits(&s.waiting[0].req));
        assert_eq!(s.can_admit_request(&s.waiting[0].req), resident);
        ram_turn(&mut s, 4, &prompt(2, TURN));
        let _revisit = enqueue(&mut s, 2, prompt(2, TURN + 1), None);
        no_restore_unless(&mut s, starts, |_, _| {});
        assert!(s.hostkv_waiting(2) && !s.hostkv_waiting(1));
    }
}

/// A refused long caller can benefit from a short copy but cannot keep it alive.
#[test]
fn a_short_restore_can_help_a_refused_long_request_without_changing_its_owner() {
    for (cancel, publish) in [(false, true), (false, false), (true, true)] {
        let (mut s, mut firsts, decoder) = full(256, SchedulePolicy::Fcfs);
        for n in [TURN, LONG] {
            ram_turn(&mut s, 4, &prompt(2, n));
        }
        let cold = fill_budget(&mut s);
        let _long = enqueue(&mut s, 2, prompt(2, LONG + 1), None);
        let first = restore(&mut s);
        assert_eq!(first.indices.len(), LONG / PAGE);
        for rank in 0..4 {
            vote(&mut s, &first, rank, rank != 2);
        }
        no_restore(&mut s);
        let short = enqueue(&mut s, 3, prompt(2, TURN + 1), None);
        let second = restore(&mut s);
        assert_eq!(second.indices.len(), TURN / PAGE);
        no_restore(&mut s);
        cold.0.cancel();
        decoder.0.cancel();
        assert!(
            s.schedule_next().is_none(),
            "lost the shorter in-flight prefix"
        );
        if cancel {
            short.0.cancel();
            s.hostkv_poll_cancellations();
            assert!(s.hostkv_restore_cancelled(second.batch_id));
        }
        for rank in 0..4 {
            vote(&mut s, &second, rank, publish || rank != 2);
        }
        assert!(!s.hostkv_waiting(2));
        no_restore(&mut s);
        assert_eq!(
            firsts.until(&mut s, 2),
            if !cancel && publish { TURN as i32 } else { 0 }
        );
        assert_eq!(s.hostkv_recall_stats().submitted, 2);
    }
}

/// Only the longer native checkpoint exists. The shorter restore must not stall it.
#[test]
fn a_short_restore_never_blocks_a_refused_long_request_with_a_native_hit() {
    for poll in [false, true] {
        let mut s = sized(4, 256, 4, 1);
        ram_turn(&mut s, 4, &prompt(2, TURN));
        let _a = enqueue(&mut s, 1, prompt(2, LONG + 1), None);
        let _b = enqueue(&mut s, 2, prompt(2, LONG + 1), None);
        let first = restore(&mut s);
        for rank in 0..4 {
            vote(&mut s, &first, rank, rank != 2);
        }
        let mut firsts = Firsts::default();
        firsts.step(&mut s, &[1]).unwrap();
        assert_eq!(firsts.get(1), Some(0));
        if s.running_count() != 0 {
            firsts.step(&mut s, &[1]).unwrap();
        }
        assert_eq!(s.running_count(), 0);
        let _short = enqueue(&mut s, 3, prompt(2, TURN + 1), None);
        let second = restore(&mut s);
        assert!(second.indices.is_empty());
        let key = s.admission_prefix_key(&prompt(2, LONG + 1), &[], 0, usize::MAX);
        assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), LONG / PAGE);
        assert_eq!(s.peek_matched_prefix_blocks(key.as_slice()), LONG / PAGE);
        assert!(!s.hostkv_waiting(2), "blocked before poll={poll}");
        if poll {
            no_restore(&mut s);
        }
        assert_eq!(firsts.until(&mut s, 2), LONG as i32);
        finish(&mut s, &second, 4);
    }
}

#[test]
fn cancelling_a_short_copy_preserves_fcfs_before_the_next_poll() {
    let (mut s, mut firsts, _decoder) = full(256, SchedulePolicy::Fcfs);
    for n in [TURN, LONG] {
        ram_turn(&mut s, 4, &prompt(2, n));
    }
    let _long = enqueue(&mut s, 2, prompt(2, LONG + 1), None);
    let first = restore(&mut s);
    assert_eq!(first.indices.len(), LONG / PAGE);
    for rank in 0..4 {
        vote(&mut s, &first, rank, rank != 2);
    }
    firsts.step(&mut s, &[99]).unwrap();
    assert_eq!(s.running_count(), 0);
    let short = enqueue(&mut s, 3, prompt(2, TURN + 1), None);
    let _cold = enqueue(&mut s, 4, prompt(4, 3), None);
    let second = restore(&mut s);
    assert_eq!(second.indices.len(), TURN / PAGE);
    assert!(s.hostkv_waiting(2));
    short.0.cancel();
    let step = firsts.step(&mut s, &[]).unwrap();
    assert!(s.hostkv_restore_cancelled(second.batch_id));
    assert!(s.hostkv_restore_in_flight());
    assert_eq!(step.seqs[0].seq_id, 2);
    assert_eq!(step.input.positions[0], 0);
    for rank in 0..4 {
        vote(&mut s, &second, rank, true);
    }
    assert!(!s.hostkv_restore_in_flight());
    assert_eq!(s.hostkv_recall_stats().published, 0);
}

#[test]
fn a_long_native_hit_can_run_during_an_unrelated_restore() {
    let mut s = sized(4, 256, 4, 1);
    for conversation in [1, 2] {
        ram_turn(&mut s, 4, &prompt(conversation, TURN));
    }
    run_turn(&mut s, 11, &prompt(2, LONG + 1), None);
    let save = s.hostkv_next_save().unwrap();
    for rank in 0..4 {
        vote(&mut s, &save, rank, rank != 2);
    }
    let _other = enqueue(&mut s, 1, prompt(1, TURN + 1), None);
    let _long = enqueue(&mut s, 2, prompt(2, LONG + 1), None);
    let other = restore(&mut s);
    assert!(!s.hostkv_waiting(2));
    no_restore(&mut s);
    assert_eq!(Firsts::default().until(&mut s, 2), LONG as i32);
    finish(&mut s, &other, 4);
}

/// The shortest prompt the Lane takes, in one chunk up to its last token.
const LANE_LONG: usize = 128 * PAGE;

/// Request 5 is the only one running and registers a long native checkpoint. Request 2 has
/// the same prompt, and its last answer, "wait for the copy", is from before that.
/// The two callers of another key ahead of it charge `filler` words each to the key budget.
/// Returns the first request to start after 5 is cancelled, and where it starts.
fn first_after_a_new_checkpoint(lane: bool, filler: usize, cancel_before_poll: bool) -> (u64, i32) {
    let (blocks, long) = if lane { (512, LANE_LONG) } else { (256, LONG) };
    let mut s = scheduler(4, blocks, 4, lane, false);
    s.max_concurrency = 1;
    for n in [1, 2] {
        ram_turn(&mut s, 4, &prompt(n, TURN));
    }
    let a = enqueue(&mut s, 5, prompt(2, long + 1), None);
    let refused = restore(&mut s);
    for rank in 0..4 {
        vote(&mut s, &refused, rank, rank != 2);
    }
    no_restore(&mut s);

    // Dispatched, not yet committed.
    let (main, chunk) = if lane {
        assert_eq!(s.try_admit_to_lane(), 1);
        let task = s.next_lane_chunk(PrefillLaneTier::Full).unwrap();
        assert_eq!((task.req_id, task.next_computed_tokens), (5, long));
        (None, Some(task))
    } else {
        let w = step(&mut s, 5);
        assert_eq!(w.input.seq_lens, [long as i32]);
        (Some(w), None)
    };
    take_bindings(&mut s, lane);
    let _others = [50, 51].map(|id| enqueue(&mut s, id, prompt(1, filler * PAGE + 1), None));
    let _revisit = enqueue(&mut s, 2, prompt(2, long + 1), None);
    let _cold = enqueue(&mut s, 4, prompt(4, 3), None);
    let copy = restore(&mut s);
    assert_eq!(copy.indices.len(), TURN / PAGE);
    let own = long / PAGE;
    let fits = 2 * filler + own <= blocks;
    assert_eq!(cached(&s), 2 * filler + if fits { own } else { 0 });
    assert!([50, 51, 2].iter().all(|&id| s.hostkv_waiting(id)));
    // Nothing new to find yet.
    assert_eq!(hashed(|| no_restore(&mut s)), 0);

    if let Some(w) = main {
        s.commit_step_fast(&w, &[42]);
    }
    if let Some(task) = chunk {
        assert!(s.complete_lane_chunk(task.req_id, task.next_computed_tokens));
    }
    let key = s.admission_prefix_key(&prompt(2, long + 1), &[], 0, usize::MAX);
    assert_eq!(s.peek_matched_prefix_blocks(key.as_slice()), own);
    // It still holds the only slot, for its last prompt token.
    assert!(s.running_count() == 1 && s.running[0].is_prefilling());
    if cancel_before_poll {
        a.0.cancel();
    }
    no_restore(&mut s);
    // Neither direction is answered before the slot is free. A cancelled owner saves nothing.
    assert_eq!(s.hostkv_next_save().is_some(), !cancel_before_poll);
    if !cancel_before_poll {
        assert_eq!(hashed(|| no_restore(&mut s)), 0, "looked up more than once");
        a.0.cancel();
    }
    let w = Firsts::default().step(&mut s, &[]).unwrap();
    assert!(s.hostkv_restore_in_flight() && !s.hostkv_restore_cancelled(copy.batch_id));
    assert!([50, 51].iter().all(|&id| s.hostkv_waiting(id)));
    (w.seqs[0].seq_id, w.input.positions[0])
}

#[test]
fn a_checkpoint_registered_on_main_frees_a_waiter_outside_the_key_budget() {
    let first = first_after_a_new_checkpoint(false, 128, false);
    assert_eq!(first, (2, LONG as i32), "(request, first position)");
}

#[test]
fn a_checkpoint_registered_on_the_lane_frees_a_waiter_outside_the_key_budget() {
    let first = first_after_a_new_checkpoint(true, 256, false);
    assert_eq!(first, (2, LANE_LONG as i32), "(request, first position)");
}

/// The same order of events, but with room for the key, or with the slot free at the poll.
#[test]
fn a_new_checkpoint_is_found_with_a_cached_key_or_a_free_slot() {
    for (lane, long, outside, inside) in [(false, LONG, 128, 112), (true, LANE_LONG, 256, 192)] {
        for (filler, cancel_before_poll) in [(inside, false), (outside, true)] {
            let first = first_after_a_new_checkpoint(lane, filler, cancel_before_poll);
            assert_eq!(first, (2, long as i32), "Lane {lane}, {filler} words");
        }
    }
}

#[test]
fn the_second_destination_leaves_the_first_prompt_room_to_finish() {
    let mut s = sized(2, 10, 3, 2);
    for n in 1..=2 {
        ram_turn(&mut s, 2, &prompt(n, TURN));
    }
    // Four restored blocks each. The first prompt needs two further
    // blocks and the second needs one. Only one can start in a ten-block pool.
    let _a = long_running(&mut s, 1, prompt(1, TURN + PAGE + 1));
    let _b = long_running(&mut s, 2, prompt(2, TURN + 1));
    let mut offered = [None, None];
    s.hostkv_poll_restore(&mut offered);
    assert!(offered[1].is_none());
    finish(&mut s, offered[0].as_ref().unwrap(), 2);
    let w = step(&mut s, 1);
    assert_eq!(w.input.positions[0], TURN as i32);
}
