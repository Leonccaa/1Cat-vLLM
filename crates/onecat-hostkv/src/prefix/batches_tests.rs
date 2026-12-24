// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

#[test]
fn two_batches_in_each_direction_settle_independently() {
    let mut h = history(4, 8, 77);
    let b: Vec<_> = (0..8).map(|i| h.bind_fresh(i % 2).unwrap()).collect();
    let turn = (SaveKind::Turn, None);
    for k in 0..2 {
        let t = h.begin_save(&[k], &[k as i32], &b, 0, turn).unwrap();
        finish(&mut h, t.batch_id);
    }
    let a = h.begin_save(&[2], &[2], &b, 0, turn).unwrap();
    let c = h.begin_save(&[3], &[3], &b, 1, turn).unwrap();
    assert!(h.begin_save(&[4], &[4], &b, 4, turn).is_none());
    let x = h.begin_restore(&[0], 0, &[6], 2).unwrap();
    assert!(h.begin_restore(&[0], 0, &[4], 3).is_none());
    let y = h.begin_restore(&[1], 0, &[7], 3).unwrap();
    assert_eq!(h.usage(), (2, 4, 44));
    assert_eq!(h.indexed_blocks(), 2);
    for id in [a.batch_id, x.batch_id] {
        for rank in 0..3 {
            assert_eq!(h.complete(id, rank, true), None);
        }
    }
    finish(&mut h, y.batch_id);
    finish(&mut h, c.batch_id);
    assert_eq!(h.indexed_blocks(), 3);
    assert!(!h.has_endpoint(2) && h.has_endpoint(3));
    for id in [x.batch_id, a.batch_id] {
        h.cancel(id);
        assert_eq!(h.complete(id, 2, true), None);
        assert!(h.take_retired().is_empty());
        assert_eq!(h.complete(id, 3, true), Some(false));
        assert_eq!(h.complete(id, 3, true), None);
    }
    assert_eq!(h.take_retired(), [a.state, a.indices[0].1]);
    assert_eq!(h.usage(), (3, 3, 33));
}

#[test]
fn writers_share_only_published_indices() {
    let mut h = history(2, 5, 55);
    let b: Vec<_> = (0..5).map(|_| h.bind_fresh(0).unwrap()).collect();
    let turn = (SaveKind::Turn, None);
    let a = h.begin_save(&[1, 2], &[0, 1], &b, 0, turn).unwrap();
    assert!(!h.save_ready(&[1, 3]));
    assert!(!h.save_ready(&[1]));
    assert!(h.begin_save(&[4], &[3], &b, 0, turn).is_none());
    finish(&mut h, a.batch_id);
    let x = h.begin_save(&[1, 3], &[0, 2], &b, 0, turn).unwrap();
    let y = h.begin_save(&[1, 4], &[0, 3], &b, 1, turn).unwrap();
    assert_eq!((x.indices.len(), y.indices.len()), (1, 1));
    finish(&mut h, y.batch_id);
    h.cancel(x.batch_id);
    assert_eq!(h.complete(x.batch_id, 0, true), None);
    assert_eq!(h.complete(x.batch_id, 1, true), Some(false));
    assert_eq!(h.longest(&[1, 4]), Some(2));
    assert_eq!(h.usage(), (2, 3, 23));
}

#[test]
fn the_latest_turn_wins_even_when_its_save_finishes_first() {
    let mut h = history(2, 2, 22);
    let b = [h.bind_fresh(0).unwrap(), h.bind_fresh(0).unwrap()];
    let turn = |request| Checkpoint {
        request,
        ..(SaveKind::Turn, Some(9)).into()
    };
    let a = h.begin_save(&[1], &[0], &b, 0, turn(1)).unwrap();
    let b = h.begin_save(&[2], &[1], &b, 1, turn(2)).unwrap();
    finish(&mut h, b.batch_id);
    finish(&mut h, a.batch_id);
    assert_eq!(h.published_turn(9), Some(2));
    assert!(h.endpoints[&1].superseded);
}
