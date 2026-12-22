// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Choices of one prompt follow a leader that can be cancelled on its own.

use super::*;
use crate::engine::LoraAdapter;

type Client = (CancellationToken, UnboundedReceiver<TokenOutput>);

/// The first ID leads the others, as in `submit_choices_with_lora`.
fn choices(s: &mut ContinuousScheduler, ids: &[u64], prompt: &[i32]) -> Vec<Client> {
    ids.iter()
        .map(|&id| {
            let client = enqueue(s, id, prompt.to_vec(), None);
            if id != ids[0] {
                s.waiting.back_mut().unwrap().req.prefix_leader_id = Some(ids[0]);
            }
            client
        })
        .collect()
}

fn nothing_runs(s: &mut ContinuousScheduler) {
    assert!(s.schedule_next().is_none());
    assert_eq!(s.reject_unadmittable_waiting(), 0);
}

fn restore_counts(s: &ContinuousScheduler) -> (u64, u64, u64, u64) {
    let r = s.hostkv_recall_stats();
    (r.submitted, r.published, r.used, r.ram_hit_tokens)
}

/// When the leader goes away, relative to the restore that its choices need.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cancel {
    BeforeFirstPoll,
    /// The poll that starts the copy is the last one before scheduling.
    AfterStart,
    /// Still queued, but already cancelled, in the next poll.
    BeforeSecondPoll,
    BeforeLastVote,
}

fn leader_cancelled(tp: usize, mtp: bool, policy: SchedulePolicy, cancel: Cancel, adopted: bool) {
    let case = format!("TP{tp}, MTP {mtp}, {policy:?}, {cancel:?}, adopted {adopted}");
    let mut s = scheduler(tp, 64, 2, false, mtp).with_schedule_policy(policy);
    save_turn(&mut s, tp, 1, &[11; 65]);
    evict_native(&mut s);
    let clients = choices(&mut s, &[2, 3, 4], &[11; 65]);
    if cancel == Cancel::BeforeFirstPoll {
        clients[0].0.cancel();
    }
    let batch = s.hostkv_next_restore().unwrap().expect(&case);
    assert_eq!(batch.indices.len(), 4, "{case}");
    match cancel {
        Cancel::BeforeFirstPoll => {}
        Cancel::AfterStart => clients[0].0.cancel(),
        Cancel::BeforeSecondPoll => {
            clients[0].0.cancel();
            assert!(s.hostkv_next_restore().unwrap().is_none(), "{case}");
        }
        Cancel::BeforeLastVote => {
            for rank in 1..tp {
                assert_eq!(vote(&mut s, &batch, rank, true), None, "{case}");
            }
            clients[0].0.cancel();
        }
    }
    assert!(s.schedule_next().is_none(), "computed early: {case}");
    nothing_runs(&mut s);
    assert_eq!(s.waiting_count(), 2, "{case}");
    assert!(!s.hostkv_restore_cancelled(batch.batch_id), "{case}");
    assert!(s.hostkv_next_restore().unwrap().is_none(), "{case}");
    nothing_runs(&mut s);

    if cancel != Cancel::BeforeLastVote {
        for rank in 1..tp {
            assert_eq!(vote(&mut s, &batch, rank, true), None, "{case}");
        }
    }
    assert_eq!(vote(&mut s, &batch, 0, adopted), Some(adopted), "{case}");
    if adopted {
        assert!(s.hostkv_next_restore().unwrap().is_none(), "{case}");
        let Some(ScheduledWork::Standard(w)) = s.schedule_next() else {
            panic!("the choices can run: {case}");
        };
        // The endpoint is native by now, so both only compute their last token.
        assert_eq!(w.input.positions, [64, 64], "{case}");
        assert_eq!(restore_counts(&s), (1, 1, 0, 0), "{case}");
        take_bindings(&mut s, false);
        s.commit_step_fast(&w, &[EOS, EOS]);
        assert_eq!(restore_counts(&s), (1, 1, 1, 64), "{case}");
    } else {
        // A refusal is not retried. One choice computes the prompt for both.
        assert!(s.hostkv_next_restore().unwrap().is_none(), "{case}");
        let w = step(&mut s, 3);
        assert_eq!(w.input.positions[0], 0, "{case}");
        assert_eq!(restore_counts(&s), (1, 0, 0, 0), "{case}");
    }
}

fn every_setup(cancel: Cancel) {
    for (tp, mtp, policy) in [
        (2, false, SchedulePolicy::Lpm),
        (4, false, SchedulePolicy::Fcfs),
        (4, true, SchedulePolicy::Fcfs),
    ] {
        for adopted in [true, false] {
            leader_cancelled(tp, mtp, policy, cancel, adopted);
        }
    }
}

#[test]
fn a_choice_starts_the_restore_if_its_leader_is_cancelled_before_the_first_poll() {
    every_setup(Cancel::BeforeFirstPoll);
}

#[test]
fn a_choice_takes_over_if_its_leader_is_cancelled_right_after_the_start() {
    every_setup(Cancel::AfterStart);
}

#[test]
fn a_choice_takes_over_if_a_poll_still_sees_its_cancelled_leader() {
    every_setup(Cancel::BeforeSecondPoll);
}

#[test]
fn a_choice_takes_over_if_its_leader_is_cancelled_before_the_last_vote() {
    every_setup(Cancel::BeforeLastVote);
}

#[test]
fn choices_wait_for_their_turn_after_the_leader_leaves_the_queue_behind_another_copy() {
    let mut s = scheduler(4, 64, 3, false, false);
    save_turn(&mut s, 4, 1, &[11; 65]);
    save_turn(&mut s, 4, 2, &[22; 65]);
    evict_native(&mut s);
    let _other = enqueue(&mut s, 3, vec![22; 65], None);
    let clients = choices(&mut s, &[4, 5], &[11; 65]);
    let other = s.hostkv_next_restore().unwrap().unwrap();
    clients[0].0.cancel();
    nothing_runs(&mut s);
    finish(&mut s, &other, 4);
    let w = step(&mut s, 3);
    assert_eq!(w.input.positions, [64]);
    commit(&mut s, &w, EOS);
    let own = s.hostkv_next_restore().unwrap().unwrap();
    finish(&mut s, &own, 4);
    let w = step(&mut s, 5);
    assert_eq!(w.input.positions, [64]);
    commit(&mut s, &w, EOS);
    assert_eq!(restore_counts(&s), (2, 2, 2, 128));
}

#[test]
fn the_lane_does_not_start_a_choice_early_either() {
    let mut s = scheduler(4, 512, 3, true, false);
    save_turn(&mut s, 4, 1, &[11; 65]);
    evict_native(&mut s);
    let mut prompt = vec![11; 65];
    prompt.resize(2113, 12);
    let clients = choices(&mut s, &[2, 3], &prompt);
    let batch = s.hostkv_next_restore().unwrap().unwrap();
    clients[0].0.cancel();
    s.evict_cancelled();
    assert_eq!(s.try_admit_to_lane(), 0);
    finish(&mut s, &batch, 4);
    assert_eq!(s.try_admit_to_lane(), 1);
    let chunk = s.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!((chunk.req_id, chunk.input.step.positions[0]), (3, 64));
}

#[test]
fn choices_that_do_not_need_the_copy_run_as_soon_as_their_leader_is_cancelled() {
    #[derive(Debug)]
    enum Other {
        Prompt,
        Tenant,
        Native,
    }
    for other in [Other::Prompt, Other::Tenant, Other::Native] {
        let mut s = scheduler(4, 128, 4, false, false);
        save_turn(&mut s, 4, 1, &[11; 65]);
        evict_native(&mut s);
        let tokens = match other {
            Other::Tenant => 11,
            _ => 33,
        };
        if matches!(other, Other::Native) {
            // In RAM too, but the native copy is complete.
            save_turn(&mut s, 4, 2, &[33; 65]);
        }
        let _owner = enqueue(&mut s, 3, vec![11; 65], None);
        let clients = choices(&mut s, &[4, 5, 6], &vec![tokens; 65]);
        if matches!(other, Other::Tenant) {
            for w in s.waiting.iter_mut().filter(|w| w.req.id != 3) {
                w.req.lora_adapter = Some(LoraAdapter::for_test(1, 7));
            }
        }
        let batch = s.hostkv_next_restore().unwrap().unwrap();
        clients[0].0.cancel();
        let Some(ScheduledWork::Standard(w)) = s.schedule_next() else {
            panic!("{other:?} can run during the copy");
        };
        let ids: Vec<_> = w.seqs.iter().map(|q| q.seq_id).collect();
        if matches!(other, Other::Native) {
            assert_eq!((ids, w.input.positions), (vec![5, 6], vec![64, 64]));
        } else {
            assert_eq!((ids, w.input.positions[0]), (vec![5], 0), "{other:?}");
        }
        assert!(s.hostkv_waiting(3));
        finish(&mut s, &batch, 4);
        assert_eq!(s.hostkv_recall_stats().submitted, 1, "{other:?}");
    }
}

#[test]
fn a_leader_that_stays_shares_one_restore_with_its_choices() {
    let mut s = scheduler(4, 64, 2, false, false);
    save_turn(&mut s, 4, 1, &[11; 65]);
    evict_native(&mut s);
    let _clients = choices(&mut s, &[2, 3, 4], &[11; 65]);
    let batch = s.hostkv_next_restore().unwrap().unwrap();
    nothing_runs(&mut s);
    finish(&mut s, &batch, 4);
    assert!(s.hostkv_next_restore().unwrap().is_none());
    let Some(ScheduledWork::Standard(w)) = s.schedule_next() else {
        panic!("all choices can run");
    };
    assert_eq!(w.input.positions, [64, 64, 64]);
    take_bindings(&mut s, false);
    s.commit_step_fast(&w, &[EOS, EOS, EOS]);
    assert_eq!(restore_counts(&s), (1, 1, 1, 64));
}

#[test]
fn the_copy_is_revoked_only_when_every_choice_is_gone() {
    let mut s = scheduler(4, 64, 2, false, false);
    save_turn(&mut s, 4, 1, &[11; 65]);
    evict_native(&mut s);
    let clients = choices(&mut s, &[2, 3], &[11; 65]);
    let batch = s.hostkv_next_restore().unwrap().unwrap();
    clients[0].0.cancel();
    nothing_runs(&mut s);
    assert!(!s.hostkv_restore_cancelled(batch.batch_id));
    clients[1].0.cancel();
    nothing_runs(&mut s);
    assert!(s.hostkv_restore_cancelled(batch.batch_id));
    for rank in 0..4 {
        assert_eq!(
            vote(&mut s, &batch, rank, true),
            (rank == 3).then_some(false)
        );
    }
    assert_eq!(s.kv_pool.free_blocks(), 64);
    assert_eq!(restore_counts(&s), (1, 0, 0, 0));
}
