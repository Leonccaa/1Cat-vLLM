// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

fn bound(cap: usize) -> (History, Vec<i32>) {
    let mut h = history(2, 7, cap);
    let b = (0..7).map(|_| h.bind_fresh(0).unwrap()).collect();
    (h, b)
}

fn publish(h: &mut History, b: &[i32], key: u64, session: Option<u64>) {
    let t = h
        .begin_save(&[key], &[key as i32], b, 1, (SaveKind::Turn, session))
        .unwrap();
    finish(h, t.batch_id);
}

#[test]
fn evict_superseded_then_anonymous_then_current_then_fork() {
    for pages in [false, true] {
        let (mut h, b) = bound(44);
        publish(&mut h, &b, 0, Some(1));
        h.used(0, &[1], None);
        h.used(0, &[2], None);
        publish(&mut h, &b, 1, Some(2));
        publish(&mut h, &b, 2, Some(2));
        publish(&mut h, &b, 3, None);
        // Release only for physical pressure. Snapshot victims keep their active bindings.
        if pages {
            for key in [0, 1, 2, 3] {
                h.release(Page {
                    owner: 0,
                    local: key,
                });
            }
        }
        for (i, victim) in [1, 3, 2].into_iter().enumerate() {
            if pages {
                assert_eq!(h.bind_fresh(0), Some(victim));
            } else {
                publish(&mut h, &b, 4 + i as u64, Some(3 + i as u64));
            }
            assert_eq!(h.take_lost_endpoints(), [victim as u64]);
        }
        assert!(h.has_endpoint(0));
    }
}

#[test]
fn probing_or_failing_a_restore_cannot_make_an_endpoint_younger() {
    for fail in [true, false] {
        let (mut h, b) = bound(22);
        publish(&mut h, &b, 0, None);
        publish(&mut h, &b, 1, None);
        assert_eq!(h.longest(&[0]), Some(1));
        let r = h.begin_restore(&[0], 1, &[], 1).unwrap();
        if fail {
            assert_eq!(h.complete(r.batch_id, 0, false), None);
            assert_eq!(h.complete(r.batch_id, 1, true), Some(false));
        } else {
            h.cancel(r.batch_id);
            finish_yielded(&mut h, r.batch_id);
        }
        publish(&mut h, &b, 2, None);
        assert_eq!(h.take_lost_endpoints(), [0]);
    }
}

#[test]
fn the_same_split_hint_is_not_evidence_of_a_branch() {
    let (mut h, b) = bound(22);
    let c = Checkpoint {
        kind: SaveKind::TurnAtFork,
        request: 1,
        session: Some(1),
        next: Box::new([7, 8]),
    };
    let t = h.begin_save(&[0], &[0], &b, 0, c).unwrap();
    finish(&mut h, t.batch_id);
    for next in [&[7, 8][..], &[7], &[], &[7, 8, 9]] {
        h.used(0, next, None);
        assert!(!h.endpoints[&0].fork);
    }
    h.used(0, &[7, 8, 10], None);
    assert!(h.endpoints[&0].fork);
    assert_eq!(h.usage(), (1, 1, 11));
}

#[test]
fn cold_children_only_protect_a_real_checkpoint_with_two_distinct_successors() {
    for order in [[0, 1, 2], [1, 2, 0], [1, 0, 2]] {
        let (mut h, b) = bound(34);
        let chains = [&[0][..], &[0, 1], &[0, 2]];
        for i in order {
            let k = chains[i];
            let blocks = [0, i as i32];
            let t = h
                .begin_save(k, &blocks, &b, 0, (SaveKind::Turn, None))
                .unwrap();
            if i == 2 {
                assert!(!h.endpoints.get(&0).is_some_and(|e| e.fork));
            }
            finish(&mut h, t.batch_id);
        }
        assert_eq!(h.usage(), (3, 3, 33));
        assert!(h.endpoints[&0].fork);
        for key in [3, 4] {
            publish(&mut h, &b, key, Some(key));
        }
        assert_eq!(h.longest(&[0, 1]), Some(1));
        assert_eq!(h.longest(&[0, 2]), Some(1));
        assert_eq!(h.usage(), (3, 3, 33));
    }
}

#[test]
fn a_slow_request_cannot_displace_the_later_turn() {
    let (mut h, b) = bound(33);
    for (request, key) in [(7, 0), (5, 1), (3, 1)] {
        let c = Checkpoint {
            request,
            ..(SaveKind::Turn, Some(3)).into()
        };
        if let Some(t) = h.begin_save(&[key], &[key as i32], &b, 0, c) {
            finish(&mut h, t.batch_id);
        }
        assert_eq!(h.published_turn(3), Some(0));
    }
    assert!(h.endpoints[&1].superseded);
    h.used(1, &[], Some((3, 8)));
    assert_eq!(h.published_turn(3), Some(1));
    assert!(h.endpoints[&0].superseded);
}

#[test]
fn a_mapped_state_sharing_all_indices_cannot_fix_a_pageable_shortfall() {
    // Three pageable index pages, three loan slots and no pageable state.
    let segment = StateSegment {
        first: 4,
        pages: 1,
        page_bytes: 16384,
        state_bytes: 16384,
    };
    let mut h = History::new_with_segment(
        2,
        Budget {
            pages_per_owner: 7,
            index_bytes: 8192,
            state_bytes: 32768,
            prefix_bytes: 3 * (32768 + 8192),
        },
        Some(segment),
    )
    .unwrap();
    let b: Vec<_> = (0..4).map(|_| h.bind_fresh(0).unwrap()).collect();
    publish(&mut h, &b, 0, None);
    let long = h
        .begin_save(&[0, 1], &b, &b, 1, (SaveKind::Turn, Some(1)))
        .unwrap();
    finish(&mut h, long.batch_id);
    publish(&mut h, &b, 2, None);
    publish(&mut h, &b, 3, Some(2));
    assert_eq!(h.take_lost_endpoints(), [2]);
    assert_eq!(h.usage().0, 3);
}

#[test]
fn a_shared_page_costs_the_most_valuable_checkpoint_it_would_remove() {
    for fork_at in [0, 2] {
        let (mut h, b) = bound(64);
        publish(&mut h, &b, 0, None);
        let t = h
            .begin_save(&[0, 1], &b, &b, 0, (SaveKind::Turn, None))
            .unwrap();
        finish(&mut h, t.batch_id);
        publish(&mut h, &b, 2, Some(2));
        h.used(fork_at, &[5], None);
        h.used(fork_at, &[6], None);
        // Both unbound pages help. Block 1 stays active, so reclaiming 0 costs both states.
        for local in [0, 2] {
            h.release(Page { owner: 0, local });
        }
        assert_eq!(h.bind_fresh(0), Some(2 - fork_at as i32));
        assert!(h.has_endpoint(fork_at));
        assert_eq!(h.has_endpoint(0), h.has_endpoint(1));
    }
}

#[test]
fn resubmitting_the_same_request_does_not_refresh_its_state() {
    let (mut h, b) = bound(22);
    for (request, key) in [(1, 0), (2, 1), (1, 0), (3, 2)] {
        let c = Checkpoint {
            request,
            ..(SaveKind::Turn, None).into()
        };
        if let Some(t) = h.begin_save(&[key], &[key as i32], &b, 0, c) {
            finish(&mut h, t.batch_id);
        }
    }
    assert_eq!(h.take_lost_endpoints(), [0]);
}
