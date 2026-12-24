// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

fn history(tp: usize, n: usize, cap: usize) -> History {
    History::new(
        tp,
        Budget {
            pages_per_owner: n,
            index_bytes: 1,
            state_bytes: 10,
            prefix_bytes: cap,
        },
    )
    .unwrap()
}

fn finish(h: &mut History, id: u64) {
    let tp = h.rank_mask.count_ones() as usize;
    for rank in (0..tp).rev() {
        assert_eq!(h.complete(id, rank, true), (rank == 0).then_some(true));
    }
}

#[test]
fn published_only_after_distinct_ranks_complete() {
    for tp in [2, 4] {
        let mut h = history(tp, 1, 11);
        assert_eq!(h.bind_fresh(0), Some(0));
        let t = h
            .begin_save(&[10], &[0], &[0], 2, (SaveKind::Turn, None))
            .unwrap();
        assert_eq!(h.usage(), (0, 1, 11));
        assert_eq!(h.complete(t.batch_id, tp, true), None);
        for rank in 0..tp - 1 {
            assert_eq!(h.complete(t.batch_id, rank, true), None);
            assert_eq!(h.complete(t.batch_id, rank, true), None);
            assert!(h.longest(&[10]).is_none());
            assert!(h.pages(&[10]).is_none());
            assert!(h.bind_fresh(0).is_none());
        }
        assert_eq!(h.complete(t.batch_id, tp - 1, true), Some(true));
        assert_eq!(h.complete(t.batch_id, tp - 1, true), None);
        h.release(Page { owner: 0, local: 0 });
        assert_eq!(h.longest(&[10, 20]), Some(1));
        assert_eq!(h.bind_fresh(0), Some(0));
        assert_eq!(h.take_retired(), [t.state, t.indices[0].1]);
    }
}

#[test]
fn declined_extension_preserves_session_and_shared_fallback() {
    let mut h = history(2, 5, 35);
    let b: Vec<_> = (0..5).map(|_| h.bind_fresh(0).unwrap()).collect();
    for (session, keys, ids) in [
        (1, &[1, 2][..], &b[..2]),
        (2, &[1, 2, 3][..], &b[..3]),
        (3, &[9][..], &b[4..]),
    ] {
        let t = h
            .begin_save(keys, ids, &b, 0, (SaveKind::Turn, Some(session)))
            .unwrap();
        finish(&mut h, t.batch_id);
    }
    let a = h.endpoints[&2].state;
    let shared = h.endpoints[&3].state;
    let unrelated = h.endpoints[&9].state;
    let t = h
        .begin_save(&[1, 2, 3, 4], &b, &b, 0, (SaveKind::Turn, Some(1)))
        .unwrap();
    assert_eq!(t.indices.len(), 1);
    let release = h.take_retired();
    assert!(release.contains(&unrelated));
    assert!(!release.contains(&a) && !release.contains(&shared));
    assert_eq!(h.complete(t.batch_id, 0, false), None);
    assert_eq!(h.take_cancellations().next(), None);
    assert!(h.take_retired().is_empty());
    assert_eq!(h.complete(t.batch_id, 1, true), Some(false));
    assert_eq!(h.take_retired(), [t.state, t.indices[0].1]);
    assert_eq!(h.usage(), (2, 3, 23));
    assert_eq!(h.longest(&[1, 2, 3, 4]), Some(3));
    let r = h.begin_restore(&[1, 2], 0, &b[..2], 1).unwrap();
    assert_eq!(r.state, a);
    finish(&mut h, r.batch_id);
}

#[test]
fn cancel_does_not_release_a_live_reader_or_revoke_the_next_batch() {
    let mut h = history(2, 2, 22);
    let b = [h.bind_fresh(0).unwrap(), h.bind_fresh(0).unwrap()];
    let t = h
        .begin_save(&[1], &[0], &b, 0, (SaveKind::Turn, None))
        .unwrap();
    finish(&mut h, t.batch_id);
    let r = h.begin_restore(&[1], 0, &[1], 1).unwrap();
    assert_eq!(r.indices[0].1, t.indices[0].1);
    h.release(Page { owner: 0, local: 0 });
    let w = h
        .begin_save(&[2], &[1], &b, 2, (SaveKind::Turn, None))
        .unwrap();
    h.cancel(r.batch_id);
    assert!(h.take_cancellations().eq([r.batch_id]));
    assert_eq!(h.take_cancellations().next(), None);
    assert!(h.save_in_flight() && h.restore_in_flight());
    assert_eq!(h.complete(r.batch_id, 0, true), None);
    finish(&mut h, w.batch_id);
    assert_eq!(h.longest(&[2]), Some(1));
    assert_eq!(h.longest(&[1]), Some(1));
    assert_eq!(h.complete(r.batch_id, 1, true), Some(false));
    let retry = h.begin_restore(&[1], 1, &[], 3).unwrap();
    assert!(retry.indices.is_empty());
    h.cancel(r.batch_id);
    assert_eq!(h.complete(r.batch_id, 1, false), None);
    finish(&mut h, retry.batch_id);
    assert_eq!(h.bind_fresh(0), Some(0));
}

#[test]
fn cancelled_save_releases_on_last_reply() {
    let mut h = history(2, 1, 11);
    let b = [h.bind_fresh(0).unwrap()];
    let t = h
        .begin_save(&[1], &[0], &b, 0, (SaveKind::Turn, None))
        .unwrap();
    h.release(Page { owner: 0, local: 0 });
    h.cancel(t.batch_id);
    assert_eq!(h.complete(t.batch_id, 1, true), None);
    assert_eq!(h.occupied_pages(), 1);
    assert_eq!(h.complete(t.batch_id, 0, true), Some(false));
    assert_eq!(h.take_cancellations().next(), None);
    assert_eq!(h.occupied_pages(), 0);
    assert_eq!(h.usage(), (0, 0, 0));
}

#[test]
fn restore_uses_original_owner_and_only_missing_indices() {
    let mut h = history(4, 2, 12);
    let b = [h.bind_fresh(0).unwrap(), h.bind_fresh(1).unwrap()];
    let t = h
        .begin_save(&[1, 2], &[0, 1], &b, 0, (SaveKind::Turn, None))
        .unwrap();
    finish(&mut h, t.batch_id);
    assert!(h.begin_restore(&[1, 2], 1, &[4], 1).is_none());
    let r = h.begin_restore(&[1, 2], 1, &[3], 1).unwrap();
    assert_eq!(r.indices, [(3, t.indices[1].1)]);
    finish(&mut h, r.batch_id);
    assert_eq!(h.longest(&[4, 2]), None);
}

#[test]
fn one_state_cannot_replace_itself_in_place() {
    let mut h = history(2, 2, 12);
    let b = [h.bind_fresh(0).unwrap(), h.bind_fresh(0).unwrap()];
    let src = (SaveKind::Turn, Some(1));
    let t = h.begin_save(&[1], &[0], &b, 1, src).unwrap();
    finish(&mut h, t.batch_id);
    assert!(h.begin_save(&[1, 2], &b, &b, 2, src).is_none());
    assert_eq!(h.longest(&[1, 2]), Some(1));
    assert_eq!(h.capacity_skips(), 1);
}

#[test]
fn restore_blocks_impossible_save_without_collateral_eviction() {
    for cancel in [false, true] {
        let mut h = history(2, 4, 22);
        let b: Vec<_> = (0..4).map(|_| h.bind_fresh(0).unwrap()).collect();
        for i in 0..2 {
            let t = h
                .begin_save(&[i + 1], &[i as i32], &b, i as i32, (SaveKind::Turn, None))
                .unwrap();
            finish(&mut h, t.batch_id);
        }
        let r = h.begin_restore(&[1], 1, &[], 2).unwrap();
        if cancel {
            h.cancel(r.batch_id);
        }
        assert_eq!(h.complete(r.batch_id, 0, true), None);
        assert!(
            h.begin_save(&[3, 4], &b[2..], &b, 3, (SaveKind::Turn, None))
                .is_none()
        );
        assert_eq!(h.longest(&[2]), Some(1));
        assert_eq!(h.usage(), (2, 2, 22));
        assert!(h.take_retired().is_empty());
        assert_eq!(h.complete(r.batch_id, 1, true), Some(!cancel));
    }
}

#[test]
fn edited_turn_protects_previous_endpoint_until_success() {
    for cap in [12, 22, 23] {
        let mut h = history(2, 3, cap);
        let b: Vec<_> = (0..3).map(|_| h.bind_fresh(0).unwrap()).collect();
        let src = (SaveKind::Turn, Some(9));
        let t = h.begin_save(&[1, 2], &b, &b, 0, src).unwrap();
        finish(&mut h, t.batch_id);
        let next = h.begin_save(&[1, 3], &[0, 2], &b, 1, src);
        assert_eq!(next.is_some(), cap == 23);
        assert_eq!(h.longest(&[1, 2]), Some(2));
        assert!(h.take_retired().is_empty());
        if let Some(t) = next {
            h.cancel(t.batch_id);
            h.complete(t.batch_id, 0, true);
            assert_eq!(h.complete(t.batch_id, 1, true), Some(false));
            assert!(!h.endpoints[&2].superseded);
            let retry = h.begin_save(&[1, 3], &[0, 2], &b, 1, src).unwrap();
            finish(&mut h, retry.batch_id);
            assert!(h.endpoints[&2].superseded);
        }
    }
}

#[test]
fn discovering_a_fork_does_not_require_another_copy() {
    let mut h = history(2, 2, 22);
    let b = [h.bind_fresh(0).unwrap(), h.bind_fresh(0).unwrap()];
    let t = h
        .begin_save(&[1], &b, &b, 0, (SaveKind::Turn, Some(9)))
        .unwrap();
    finish(&mut h, t.batch_id);
    let t = h
        .begin_save(&[1, 2], &b, &b, 1, (SaveKind::Turn, Some(9)))
        .unwrap();
    finish(&mut h, t.batch_id);
    assert!(
        h.begin_save(&[1], &b, &b, 0, (SaveKind::Fork, Some(9)))
            .is_none()
    );
    assert!(!h.endpoints[&1].fork);
    h.used(1, &[2], None);
    h.used(1, &[3], None);
    assert!(h.endpoints[&1].fork && !h.endpoints[&1].superseded);
}

#[test]
fn shard_pressure_retains_unrelated_pages_and_records_in_transit() {
    for restoring in [false, true] {
        let mut h = history(4, 2, 33);
        let b = [
            h.bind_fresh(0).unwrap(),
            h.bind_fresh(1).unwrap(),
            h.bind_fresh(0).unwrap(),
        ];
        for i in [1, 2, 0] {
            let t = h
                .begin_save(&[10 + i], &[i as i32], &b, i as i32, (SaveKind::Turn, None))
                .unwrap();
            finish(&mut h, t.batch_id);
            if i != 2 {
                h.release(Page {
                    owner: i as usize,
                    local: 0,
                });
            }
        }
        let r = restoring.then(|| h.begin_restore(&[10], 0, &[2], 3).unwrap());
        assert_eq!(h.bind_fresh(0), Some(0));
        assert_eq!(h.longest(&[11]), Some(1));
        assert_eq!(h.longest(&[12]), Some(1));
        assert_eq!(h.longest(&[10]), None);
        if let Some(r) = r {
            // The copy still reads its state and index, so they stay and stay counted.
            assert_eq!(h.usage(), (2, 3, 33));
            for rank in 0..3 {
                assert_eq!(h.complete(r.batch_id, rank, true), None);
                assert!(h.take_retired().is_empty());
            }
            assert_eq!(h.complete(r.batch_id, 3, true), Some(false));
            assert_eq!(h.take_retired(), [r.state, r.indices[0].1]);
        }
        assert_eq!(h.usage(), (2, 2, 22));
    }
}

#[test]
fn last_shard_page_can_be_shared_by_multiple_endpoints() {
    let mut h = history(4, 1, 22);
    let b = [h.bind_fresh(0).unwrap(), h.bind_fresh(1).unwrap()];
    for keys in [&[1][..], &[1, 2]] {
        let t = h
            .begin_save(keys, &[0, 1], &b, 0, (SaveKind::Turn, None))
            .unwrap();
        finish(&mut h, t.batch_id);
    }
    h.release(Page { owner: 0, local: 0 });
    let r = h.begin_restore(&[1, 2], 2, &[], 3).unwrap();
    assert_eq!(h.usage(), (2, 2, 22));
    finish(&mut h, r.batch_id);
    assert_eq!(h.bind_fresh(0), Some(0));
    assert_eq!(h.usage(), (0, 0, 0));
}

#[test]
fn free_and_unknown_pages_cannot_change_the_free_list() {
    let mut h = history(2, 1, 11);
    let p = Page {
        owner: 0,
        local: h.bind_fresh(0).unwrap(),
    };
    assert!(h.release(p));
    for invalid in [p, Page { local: -1, ..p }, Page { owner: 1, ..p }] {
        assert!(!h.acquire(invalid));
        assert!(!h.release(invalid));
    }
    assert_eq!(h.bind_fresh(0), Some(0));
    assert!(h.bind_fresh(0).is_none());
}

#[test]
fn optional_fork_never_displaces_the_current_turn() {
    for cap in [22, 23] {
        let mut h = history(2, 3, cap);
        let b: Vec<_> = (0..3).map(|_| h.bind_fresh(0).unwrap()).collect();
        let a = h
            .begin_save(&[1, 2, 3], &b, &b, 0, (SaveKind::Turn, Some(9)))
            .unwrap();
        finish(&mut h, a.batch_id);
        let fork = h.begin_save(&[1, 2], &b, &b, 1, (SaveKind::Fork, Some(9)));
        if let Some(t) = &fork {
            assert_eq!(h.complete(t.batch_id, 0, false), None);
            assert_eq!(h.complete(t.batch_id, 1, true), Some(false));
        }
        assert_eq!(h.usage(), (1, 3, 13));
        assert_eq!(h.longest(&[1, 2, 3]), Some(3));
        assert_eq!(fork.is_some(), cap == 23);
        if let Some(t) = fork {
            assert!(t.indices.is_empty());
            assert_eq!(h.take_retired(), [t.state]);
        } else {
            assert!(h.take_retired().is_empty());
        }
    }
}

#[test]
fn promoted_turn_survives_an_edit_until_every_rank_accepts() {
    for cap in [23, 24] {
        let mut h = history(2, 4, cap);
        let b: Vec<_> = (0..4).map(|_| h.bind_fresh(0).unwrap()).collect();
        let src = (SaveKind::Turn, Some(9));
        let a = h.begin_save(&[1, 2, 3], &b, &b, 0, src).unwrap();
        finish(&mut h, a.batch_id);
        assert!(
            h.begin_save(&[1, 2, 3], &b, &b, 0, (SaveKind::Fork, Some(9)))
                .is_none()
        );
        let edit = h.begin_save(&[1, 2, 4], &[0, 1, 3], &b, 1, src);
        assert_eq!(h.longest(&[1, 2, 3]), Some(3));
        assert_eq!(edit.is_some(), cap == 24);
        assert!(h.take_retired().is_empty());
        if let Some(t) = edit {
            assert_eq!(t.indices.len(), 1);
            assert_eq!(h.complete(t.batch_id, 1, true), None);
            assert_eq!(h.complete(t.batch_id, 0, false), Some(false));
            assert_eq!(h.take_retired(), [t.state, t.indices[0].1]);
            assert_eq!(h.longest(&[1, 2, 3]), Some(3));
        }
    }
}

#[test]
fn a_newer_fork_is_not_the_sessions_latest_turn() {
    let mut h = history(2, 4, 24);
    let b: Vec<_> = (0..4).map(|_| h.bind_fresh(0).unwrap()).collect();
    let src = (SaveKind::Turn, Some(9));
    let a = h.begin_save(&[1, 2, 3], &b, &b, 0, src).unwrap();
    finish(&mut h, a.batch_id);
    let fork = h
        .begin_save(&[1, 2], &b, &b, 1, (SaveKind::Fork, Some(9)))
        .unwrap();
    finish(&mut h, fork.batch_id);
    // New input differs before the fork. Only the latest turn and edit fit.
    let t = h.begin_save(&[4], &[3], &b, 2, src).unwrap();
    assert_eq!(h.take_retired(), [fork.state]);
    assert_eq!(h.longest(&[1, 2, 3]), Some(3));
    finish(&mut h, t.batch_id);
    assert!(h.endpoints[&3].superseded);
}

#[test]
fn current_turn_can_reuse_an_earlier_fork_without_copying() {
    for cap in [24, 23] {
        for pending in [false, true] {
            let mut h = history(2, 4, cap);
            let b: Vec<_> = (0..4).map(|_| h.bind_fresh(0).unwrap()).collect();
            let turn = (SaveKind::Turn, Some(9));
            let fork = (SaveKind::Fork, Some(9));
            let a = h.begin_save(&[1, 2, 3], &b, &b, 0, turn).unwrap();
            finish(&mut h, a.batch_id);
            assert!(h.begin_save(&[1, 2, 3], &b, &b, 0, fork).is_none());
            let f = h.begin_save(&[1, 2], &b, &b, 1, fork).unwrap();
            h.used(2, &[3], None);
            h.used(2, &[4], None);
            if !pending {
                finish(&mut h, f.batch_id);
            }
            assert!(h.begin_save(&[1, 2], &b, &b, 1, turn).is_none());
            if pending {
                assert_eq!(h.complete(f.batch_id, 1, true), None);
                assert_eq!(h.longest(&[1, 2]), None);
                assert_eq!(h.endpoints[&3].latest_for, Some(9));
                assert_eq!(h.complete(f.batch_id, 0, true), Some(true));
            }
            assert_eq!(h.usage(), (2, 3, 23));
            let e = h.begin_save(&[1, 4], &[0, 3], &b, 2, turn).unwrap();
            assert_eq!(h.longest(&[1, 2]), Some(2));
            assert!(h.endpoints[&2].fork);
            assert_eq!(h.take_retired(), [a.state, a.indices[2].1]);
            assert_eq!(h.complete(e.batch_id, 0, false), None);
            assert_eq!(h.complete(e.batch_id, 1, true), Some(false));
            assert_eq!(h.take_retired(), [e.state, e.indices[0].1]);
            assert_eq!(h.longest(&[1, 2]), Some(2));
            assert_eq!(h.usage(), (1, 2, 12));
        }
    }
}

#[test]
fn rejected_fork_promotion_keeps_the_previous_turn() {
    let mut h = history(2, 3, 23);
    let b: Vec<_> = (0..3).map(|_| h.bind_fresh(0).unwrap()).collect();
    let turn = (SaveKind::Turn, Some(9));
    let a = h.begin_save(&[1, 2, 3], &b, &b, 0, turn).unwrap();
    finish(&mut h, a.batch_id);
    let f = h
        .begin_save(&[1, 2], &b, &b, 1, (SaveKind::Fork, Some(9)))
        .unwrap();
    assert!(h.begin_save(&[1, 2], &b, &b, 1, turn).is_none());
    assert_eq!(h.complete(f.batch_id, 1, false), None);
    assert_eq!(h.complete(f.batch_id, 0, true), Some(false));
    assert_eq!(h.endpoints[&3].latest_for, Some(9));
    assert_eq!(h.longest(&[1, 2, 3]), Some(3));
}

#[test]
fn a_late_save_does_not_advance_past_a_newer_resident_turn() {
    for (first, late) in [
        (SaveKind::Fork, SaveKind::Turn),
        (SaveKind::TurnAtFork, SaveKind::Turn),
        (SaveKind::Fork, SaveKind::TurnAtFork),
    ] {
        let mut h = history(2, 4, 24);
        let b: Vec<_> = (0..4).map(|_| h.bind_fresh(0).unwrap()).collect();
        let turn = (SaveKind::Turn, Some(9));
        let f = h.begin_save(&[1, 2], &b, &b, 0, (first, Some(9))).unwrap();
        finish(&mut h, f.batch_id);
        let x = h
            .begin_save(&[1, 2, 3], &b, &b, 1, (late, Some(9)))
            .unwrap();
        assert_eq!(h.complete(x.batch_id, 0, true), None);
        assert!(h.begin_save(&[1, 2], &b, &b, 0, turn).is_none());
        assert_eq!(h.complete(x.batch_id, 1, true), Some(true));
        let edit = h.begin_save(&[1, 4], &[0, 3], &b, 2, turn).unwrap();
        assert_eq!(h.complete(edit.batch_id, 1, false), None);
        assert_eq!(h.complete(edit.batch_id, 0, true), Some(false));
        assert_eq!(h.longest(&[1, 2]), Some(2));
        assert_eq!(h.endpoints[&2].latest_for, Some(9));
    }
}

#[test]
fn reusing_a_published_fork_updates_eviction_order() {
    let mut h = history(2, 4, 23);
    let b: Vec<_> = (0..4).map(|_| h.bind_fresh(0).unwrap()).collect();
    let f = h
        .begin_save(&[1, 2], &b, &b, 0, (SaveKind::Fork, Some(9)))
        .unwrap();
    finish(&mut h, f.batch_id);
    let g = h
        .begin_save(&[3], &[2], &b, 1, (SaveKind::Turn, Some(4)))
        .unwrap();
    finish(&mut h, g.batch_id);
    assert!(
        h.begin_save(&[1, 2], &b, &b, 0, (SaveKind::Turn, Some(9)))
            .is_none()
    );
    let z = h
        .begin_save(&[4], &[3], &b, 2, (SaveKind::Turn, Some(5)))
        .unwrap();
    finish(&mut h, z.batch_id);
    assert_eq!(h.longest(&[1, 2]), Some(2));
    assert_eq!(h.longest(&[3]), None);
}

#[test]
fn same_key_save_eviction_follows_request_not_reply_order() {
    // A replay only makes X newer if it arrives after G's refresh.
    for (early_replay, late_replay_before_reply) in [
        (false, Some(true)),
        (false, Some(false)),
        (false, None),
        (true, None),
        (true, Some(true)),
    ] {
        let mut h = history(2, 3, 22);
        let b: Vec<_> = (0..3).map(|_| h.bind_fresh(0).unwrap()).collect();
        let g = h
            .begin_save(&[10], &[0], &b, 8, (SaveKind::Turn, Some(4)))
            .unwrap();
        finish(&mut h, g.batch_id);
        let x = h
            .begin_save(&[11], &[1], &b, 9, (SaveKind::Fork, Some(9)))
            .unwrap();
        assert_eq!(h.complete(x.batch_id, 0, true), None);
        let x_turn = (SaveKind::Turn, Some(9));
        if early_replay {
            assert!(h.begin_save(&[11], &[1], &b, 9, x_turn).is_none());
        }
        assert!(
            h.begin_save(&[10], &[0], &b, 8, (SaveKind::Turn, Some(4)))
                .is_none()
        );
        if late_replay_before_reply == Some(false) {
            assert_eq!(h.complete(x.batch_id, 1, true), Some(true));
        }
        if late_replay_before_reply.is_some() {
            assert!(h.begin_save(&[11], &[1], &b, 9, x_turn).is_none());
        }
        if late_replay_before_reply != Some(false) {
            assert_eq!(h.longest(&[11]), None);
            assert_eq!(h.complete(x.batch_id, 1, true), Some(true));
        }
        let new = h
            .begin_save(&[12], &[2], &b, 10, (SaveKind::Turn, Some(5)))
            .unwrap();
        finish(&mut h, new.batch_id);
        let x_is_newer = late_replay_before_reply.is_some();
        let victim = if x_is_newer { &g } else { &x };
        assert_eq!(h.take_retired(), [victim.state, victim.indices[0].1]);
        assert_eq!(h.longest(&[10]), (!x_is_newer).then_some(1));
        assert_eq!(h.longest(&[11]), x_is_newer.then_some(1));
        assert_eq!(h.longest(&[12]), Some(1));
        assert_eq!(h.usage(), (2, 2, 22));
    }
}

#[test]
fn shard_reclaim_uses_the_current_turn_not_the_original_fallback() {
    for claim_before_save in [false, true] {
        for claim_pending_again in [false, true] {
            let mut h = history(2, 3, 33);
            let b: Vec<_> = (0..3).map(|_| h.bind_fresh(0).unwrap()).collect();
            let turn = (SaveKind::Turn, Some(9));
            let a = h.begin_save(&[10], &[0], &b, 8, turn).unwrap();
            finish(&mut h, a.batch_id);
            let f = h
                .begin_save(&[11], &[1], &b, 9, (SaveKind::Fork, Some(9)))
                .unwrap();
            finish(&mut h, f.batch_id);
            if claim_before_save {
                assert!(h.begin_save(&[11], &[1], &b, 9, turn).is_none());
            }
            let x = h
                .begin_save(&[12], &[2], &b, 10, (SaveKind::TurnAtFork, Some(9)))
                .unwrap();
            assert_eq!(h.complete(x.batch_id, 0, true), None);
            if !claim_before_save {
                assert!(h.begin_save(&[11], &[1], &b, 9, turn).is_none());
            }
            if claim_pending_again {
                assert!(h.begin_save(&[12], &[2], &b, 10, turn).is_none());
            }
            for local in [0, 1] {
                assert!(h.release(Page { owner: 0, local }));
            }
            assert_eq!(h.bind_fresh(0), Some(0));
            assert_eq!(h.take_retired(), [a.state, a.indices[0].1]);
            assert_eq!(h.complete(x.batch_id, 1, false), Some(false));
            assert_eq!(h.take_retired(), [x.state, x.indices[0].1]);
            assert_eq!(h.longest(&[10]), None);
            assert_eq!(h.longest(&[11]), Some(1));
            assert_eq!(h.usage(), (1, 1, 11));
        }
    }
}

#[test]
fn shard_pressure_takes_cache_then_turn_then_save_then_restore() {
    let mut h = history(2, 6, 66);
    let b: Vec<_> = (0..6).map(|_| h.bind_fresh(0).unwrap()).collect();
    let turn = (SaveKind::Turn, Some(9));
    let fork = (SaveKind::Fork, Some(9));
    let mut published = Vec::new();
    for (i, source) in [
        turn,
        fork,
        fork,
        (SaveKind::Turn, None),
        (SaveKind::Turn, None),
    ]
    .into_iter()
    .enumerate()
    {
        let t = h
            .begin_save(&[i as u64 + 1], &[i as i32], &b, i as i32, source)
            .unwrap();
        finish(&mut h, t.batch_id);
        published.push(t);
    }
    let x = h
        .begin_save(&[1, 6], &[0, 5], &b, 5, (SaveKind::TurnAtFork, Some(9)))
        .unwrap();
    assert_eq!(h.complete(x.batch_id, 0, true), None);
    let r = h.begin_restore(&[4], 1, &[], 6).unwrap();
    h.cancel(r.batch_id);
    assert_eq!(h.complete(r.batch_id, 0, true), None);
    for (key, block) in [(2, 1), (3, 2)] {
        assert!(h.begin_save(&[key], &[block], &b, block, turn).is_none());
        assert!(h.begin_save(&[1, 6], &[0, 5], &b, 5, turn).is_none());
    }
    // Make the unrelated victim newer than the current turn.
    assert!(
        h.begin_save(&[5], &[4], &b, 4, (SaveKind::Turn, None))
            .is_none()
    );
    for local in 0..5 {
        assert!(h.release(Page { owner: 0, local }));
    }
    for victim in [1, 4] {
        assert_eq!(h.bind_fresh(0), Some(victim));
        let t = &published[victim as usize];
        assert_eq!(h.take_retired(), [t.state, t.indices[0].1]);
    }
    // Nothing else is left, so the current turn goes, then the save together with the
    // older endpoint it shared, then the restore. Page 5 stays bound throughout.
    for (page, retired) in [
        (2, vec![published[2].state, published[2].indices[0].1]),
        (0, vec![published[0].state]),
        (3, vec![]),
    ] {
        assert_eq!(h.bind_fresh(0), Some(page));
        assert_eq!(h.take_retired(), retired);
    }
    assert_eq!(h.bind_fresh(0), None);
    assert_eq!(h.usage(), (0, 3, 23));
    assert_eq!(h.complete(r.batch_id, 1, true), Some(false));
    assert_eq!(
        h.take_retired(),
        [published[3].state, published[3].indices[0].1]
    );
    assert_eq!(h.complete(x.batch_id, 1, true), Some(false));
    assert_eq!(
        h.take_retired(),
        [x.state, published[0].indices[0].1, x.indices[0].1]
    );
    assert_eq!(h.usage(), (0, 0, 0));
}

#[test]
fn no_save_starts_while_a_yielded_restore_drains() {
    let mut h = history(2, 2, 99);
    let b = [h.bind_fresh(0).unwrap(), h.bind_fresh(0).unwrap()];
    let turn = (SaveKind::Turn, None);
    let t = h.begin_save(&[1], &[0], &b, 0, turn).unwrap();
    finish(&mut h, t.batch_id);
    h.release(Page { owner: 0, local: 0 });
    let r = h.begin_restore(&[1], 0, &[2], 1).unwrap();
    assert_eq!(h.bind_fresh(0), Some(0));
    // Key 1 has an index but no page. A new chain must not adopt that index.
    assert!(h.begin_save(&[1, 2], &[0, 1], &b, 2, turn).is_none());
    assert_eq!(h.capacity_skips(), 1);
    finish_yielded(&mut h, r.batch_id);
    let t = h.begin_save(&[1, 2], &[0, 1], &b, 2, turn).unwrap();
    assert_eq!(t.indices.len(), 2);
}

fn finish_yielded(h: &mut History, id: u64) {
    let tp = h.rank_mask.count_ones() as usize;
    for rank in 0..tp {
        let last = rank + 1 == tp;
        assert_eq!(h.complete(id, rank, true), last.then_some(false));
    }
}

/// Random native reuse, saves and restores with exactly one page per native block.
#[test]
fn every_active_block_gets_a_page_whatever_the_copies_keep() {
    const BLOCKS: usize = 12;
    /// Batch, blocks the native pool holds for it, and the keys of restore targets.
    type Copy = (u64, Vec<usize>, Vec<u64>);
    let mut outcomes = [0; 4];
    for seed in 0..64u64 {
        let tp = if seed % 2 == 0 { 2 } else { 4 };
        let dcp = tp / 2;
        let mut h = history(tp, BLOCKS / dcp, 80);
        // The page of each block and, once saved or restored, its content key.
        let mut bound = [(-1, 0); BLOCKS];
        let mut copies: [Option<Copy>; 2 * COPY_DEPTH] = Default::default();
        let mut x = seed * 7919 + 1;
        let mut rand = |n: usize| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as usize % n
        };
        for _ in 0..400 {
            let held: Vec<_> = copies.iter().flatten().flat_map(|c| c.1.clone()).collect();
            let unbind = |h: &mut History, b: usize, local: i32| {
                let owner = b % dcp;
                assert!(local < 0 || h.release(Page { owner, local }));
            };
            let slot = if COPY_DEPTH == 1 {
                0
            } else {
                2 * rand(COPY_DEPTH)
            };
            match rand(8) {
                0..=3 => {
                    let b = rand(BLOCKS);
                    if !held.contains(&b) {
                        unbind(&mut h, b, bound[b].0);
                        bound[b] = (h.bind_fresh(b % dcp).expect("no page for a block"), 0);
                    }
                }
                // A few short chains, computed again in arbitrary blocks and owners.
                4 if copies[slot].is_none() => {
                    let (n, start) = (1 + rand(4), rand(BLOCKS));
                    let mut keys: Vec<_> = (1..=n as u64).collect();
                    keys[n - 1] += 10 * rand(3) as u64;
                    let blocks: Vec<_> = (start..start + n).map(|b| b % BLOCKS).collect();
                    let ready = |(&b, &k): (&usize, &u64)| {
                        bound[b].0 >= 0 && (bound[b].1 == 0 || bound[b].1 == k)
                    };
                    if blocks.iter().zip(&keys).all(ready) {
                        let ids: Vec<_> = blocks.iter().map(|&b| b as i32).collect();
                        let source = (SaveKind::Turn, Some(rand(2) as u64));
                        if let Some(t) =
                            h.begin_save(&keys, &ids, &bound.map(|b| b.0), slot as i32, source)
                        {
                            for (&b, &k) in blocks.iter().zip(&keys) {
                                bound[b].1 = k;
                            }
                            copies[slot] = Some((t.batch_id, blocks, Vec::new()));
                        }
                    }
                }
                5 if copies[slot + 1].is_none() && !h.endpoints.is_empty() => {
                    let mut chains: Vec<_> = h.endpoints.values().map(|e| &e.keys).collect();
                    chains.sort_unstable();
                    let keys = chains[rand(chains.len())].clone();
                    let first = rand(keys.len() + 1);
                    let mut targets = Vec::new();
                    for page in &h.pages(&keys).unwrap()[first..] {
                        let mut ids = (page.owner..BLOCKS).step_by(dcp);
                        targets.extend(ids.find(|b| !held.contains(b) && !targets.contains(b)));
                    }
                    let ids: Vec<_> = targets.iter().map(|&b| b as i32).collect();
                    if let Some(t) = h.begin_restore(&keys, first, &ids, slot as i32 + 1) {
                        for &b in &targets {
                            unbind(&mut h, b, bound[b].0);
                            bound[b] = (-1, 0);
                        }
                        copies[slot + 1] = Some((t.batch_id, targets, keys[first..].to_vec()));
                    }
                }
                n @ (6 | 7) => {
                    if let Some((id, blocks, keys)) = copies[slot + n - 6].take() {
                        let done = (0..tp).find_map(|rank| h.complete(id, rank, true));
                        outcomes[2 * (n - 6) + usize::from(done.unwrap())] += 1;
                        for (&b, &k) in blocks.iter().zip(&keys).filter(|_| done == Some(true)) {
                            assert!(h.acquire(h.records[&k].page));
                            bound[b] = (h.records[&k].page.local, k);
                        }
                    }
                }
                _ => {}
            }
            // References agree with the bindings and with the directory.
            for (owner, shard) in h.owners.iter().enumerate() {
                let mut refs = vec![0; shard.refs.len()];
                for (page, _) in bound.iter().skip(owner).step_by(dcp).filter(|b| b.0 >= 0) {
                    refs[*page as usize] += 1;
                }
                let kept = |r: &&Record| r.page.owner == owner && r.page_users > 0;
                for r in h.records.values().filter(kept) {
                    refs[r.page.local as usize] += 1;
                }
                assert_eq!(refs, shard.refs);
            }
            // The query agrees with a visit of every endpoint.
            let keys = h.endpoints.values().flat_map(|e| e.keys.iter());
            let indexed: std::collections::HashSet<_> = keys.collect();
            assert_eq!(h.indexed_blocks(), indexed.len());
        }
    }
    // Saves and restores, each both given up and completed.
    assert!(outcomes.iter().all(|&n| n > 0), "{outcomes:?}");
}

#[path = "prefix/retention_tests.rs"]
mod retention;

#[cfg(feature = "two-batches")]
#[path = "prefix/batches_tests.rs"]
mod batches;
