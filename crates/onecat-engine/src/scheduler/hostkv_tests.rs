// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use onecat_hostkv::prefix::Budget;
use onecat_kv::{HybridStateKind, abort_restore};

fn history(cap: usize) -> History {
    History::new(
        4,
        Budget {
            pages_per_owner: 8,
            index_bytes: 1,
            state_bytes: 10,
            prefix_bytes: cap,
        },
    )
    .unwrap()
}

fn complete(h: &mut History, batch: &HostKvSnapshotBatch, ok: bool) {
    for r in (0..4).rev() {
        assert_eq!(
            h.complete(batch.batch_id, r, ok || r != 2),
            (r == 0).then_some(ok)
        );
    }
}

fn save<'a>(keys: &'a [u64], blocks: &'a [i32], kind: SaveKind) -> SaveRequest<'a> {
    SaveRequest {
        keys,
        blocks,
        slot: 9,
        checkpoint: (kind, Some(3)).into(),
    }
}

#[test]
fn a_turn_at_a_fork_is_saved_once_and_survives_a_failed_edit() {
    let mut h = history(24);
    let bindings: Vec<_> = (0..4).map(|id| h.bind_fresh(id % 2).unwrap()).collect();
    let submit = |h: &mut History, req: SaveRequest<'_>| {
        req.prepare(h, &bindings, DraftWindow { pages: 2 }, |_| true)
            .unwrap()
    };
    let a = submit(&mut h, save(&[1, 2, 3], &[0, 1, 2], SaveKind::Turn));
    complete(&mut h, &a, true);
    let b = submit(&mut h, save(&[1, 2], &[0, 1, 2], SaveKind::TurnAtFork));
    assert_eq!(b.states.len(), 1);
    assert!(b.indices.is_empty());
    assert_eq!(b.direction, HostKvSnapshotDirection::Save);
    assert_eq!(b.draft_blocks, [0, 1]);
    complete(&mut h, &b, true);
    let edit = submit(&mut h, save(&[1, 4], &[0, 3], SaveKind::Turn));
    complete(&mut h, &edit, false);
    assert_eq!(h.longest(&[1, 2]), Some(2));
    assert_eq!(h.usage(), (1, 2, 12));
}

fn key() -> PrefixKey {
    PrefixKey::from_tokens(&(0..64).collect::<Vec<_>>(), 16)
}

#[test]
fn owner_shortfall_cannot_evict_even_the_last_unpinned_checkpoint() {
    let key = key();
    let mut h = history(14);
    let mut bindings = vec![-1; 8];
    for id in [1, 3, 5, 7] {
        bindings[id] = h.bind_fresh(1).unwrap();
    }
    let draft = DraftWindow { pages: 0 };
    let b = save(key.as_slice(), &[1, 3, 5, 7], SaveKind::Turn)
        .prepare(&mut h, &bindings, draft, |_| true)
        .unwrap();
    complete(&mut h, &b, true);
    let mut pool = PagedKvPool::new(6, 16, true).with_dcp_size(2);
    let mut cache = HybridPrefixCache::new_gdn(10, 1);
    let slot = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint(42, 16, HybridStateKind::GdnSlot(slot));
    let req = RestoreRequest {
        seq_id: 27,
        key: &key,
        blocks: 4,
        lora_adapter_hash: 0,
    };
    assert!(
        req.prepare(&mut h, &mut pool, &mut cache, req.blocks, draft, |_, _| {
            true
        })
        .is_none()
    );
    assert!(pool.block_table(27).is_none());
    assert_eq!(pool.free_blocks(), 6);
    assert!(cache.get(42).is_some());
    assert_eq!(cache.evictions(), 0);
    assert!(!h.restore_in_flight());
}

#[test]
fn partial_native_hit_restores_only_private_pages_and_does_not_count_admission() {
    let key = key();
    let mut h = history(14);
    let bindings: Vec<_> = (0..4).map(|id| h.bind_fresh(id % 2).unwrap()).collect();
    let draft = DraftWindow { pages: 3 };
    let b = save(key.as_slice(), &[0, 1, 2, 3], SaveKind::Turn)
        .prepare(&mut h, &bindings, draft, |_| true)
        .unwrap();
    complete(&mut h, &b, true);
    let mut pool = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    pool.register_sequence_with_key(1, &key, 65, 4).unwrap();
    pool.append_slots(1, 32).unwrap();
    pool.commit_prefix_keys(1, key.as_slice());
    pool.free_sequence(1);
    let mut cache = HybridPrefixCache::new_gdn(10, 1);
    let req = RestoreRequest {
        seq_id: 27,
        key: &key,
        blocks: 4,
        lora_adapter_hash: 0,
    };
    assert!(
        req.prepare(&mut h, &mut pool, &mut cache, req.blocks, draft, |_, _| {
            false
        })
        .is_none()
    );
    assert_eq!(cache.free_gdn_slots(), 1);
    let r = req
        .prepare(&mut h, &mut pool, &mut cache, req.blocks, draft, |_, _| {
            true
        })
        .unwrap();
    assert_eq!(r.direction, HostKvSnapshotDirection::Restore);
    assert_eq!(pool.prefix_hit_rate(), 0.0);
    assert_eq!(r.indices.len(), 2);
    assert_eq!(r.draft_blocks[0], -1);
    assert_eq!(&r.draft_blocks[1..], &pool.block_table(27).unwrap()[2..]);
    assert_eq!(pool.match_prefix_len(key.as_slice()), 2);
    complete(&mut h, &r, false);
    abort_restore(&mut pool, &mut cache, 27, r.states[0].0);
    assert_eq!(cache.free_gdn_slots(), 1);
    assert_eq!(pool.free_blocks(), 12);
    assert_eq!(pool.match_prefix_len(key.as_slice()), 2);
    assert!(!h.restore_in_flight());
}

#[test]
fn retired_ids_exclude_every_record_read_by_an_unanswered_restore() {
    let mut h = history(14);
    let key = key();
    let draft = DraftWindow { pages: 0 };
    let mut bindings: Vec<_> = (0..4).map(|id| h.bind_fresh(id % 2).unwrap()).collect();
    let saved = save(key.as_slice(), &[0, 1, 2, 3], SaveKind::Turn)
        .prepare(&mut h, &bindings, draft, |_| true)
        .unwrap();
    complete(&mut h, &saved, true);
    for p in h.pages(key.as_slice()).unwrap() {
        assert!(h.release(p));
    }
    // Exhaust owner zero. A new active page would need to reclaim this endpoint.
    for _ in 0..6 {
        bindings.push(h.bind_fresh(0).unwrap());
    }
    let mut pool = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut cache = HybridPrefixCache::new_gdn(10, 1);
    let req = RestoreRequest {
        seq_id: 27,
        key: &key,
        blocks: 4,
        lora_adapter_hash: 0,
    };
    let r = req
        .prepare(&mut h, &mut pool, &mut cache, req.blocks, draft, |_, _| {
            true
        })
        .unwrap();
    h.cancel(r.batch_id);
    // It takes the KV page at once. The state and index records are still being read.
    assert!(h.bind_fresh(0).is_some());
    let replacement = || {
        let mut req = save(&[999], &[4], SaveKind::Turn);
        req.checkpoint.session = Some(4);
        req
    };
    for rank in [2, 1, 0] {
        assert_eq!(h.complete(r.batch_id, rank, rank != 2), None);
        assert!(
            replacement()
                .prepare(&mut h, &bindings, draft, |_| true)
                .is_none()
        );
        assert!(h.take_retired().is_empty());
    }
    assert_eq!(h.complete(r.batch_id, 3, true), Some(false));
    abort_restore(&mut pool, &mut cache, 27, r.states[0].0);
    let next = replacement()
        .prepare(&mut h, &bindings, draft, |_| true)
        .unwrap();
    let mut expected = vec![r.states[0].1];
    expected.extend(r.indices.iter().map(|&(_, id)| id));
    assert_eq!(h.take_retired(), expected);
    assert!(h.take_retired().is_empty());
    complete(&mut h, &next, true);
}

fn native_chain(
    pool: &mut PagedKvPool,
    cache: &mut HybridPrefixCache,
    tokens: &[i32],
) -> PrefixKey {
    let key = PrefixKey::from_tokens(tokens, 16);
    pool.register_sequence_with_key(1, &key, tokens.len() + 1, 0)
        .unwrap();
    pool.append_slots(1, tokens.len()).unwrap();
    pool.commit_prefix_keys(1, key.as_slice());
    pool.free_sequence(1);
    let slot = cache.alloc_checkpoint_slot().unwrap();
    let hash = *key.as_slice().last().unwrap();
    cache.insert_checkpoint(hash, tokens.len(), HybridStateKind::GdnSlot(slot));
    assert!(pool.attach_state_anchor(hash));
    key
}

fn saved_history(key: &PrefixKey) -> History {
    let mut h = History::new(
        2,
        Budget {
            pages_per_owner: 8,
            index_bytes: 1,
            state_bytes: 10,
            prefix_bytes: 20,
        },
    )
    .unwrap();
    let ids: Vec<_> = (0..key.as_slice().len())
        .map(|_| h.bind_fresh(0).unwrap())
        .collect();
    let t = h
        .begin_save(key.as_slice(), &ids, &ids, 0, (SaveKind::Turn, Some(9)))
        .unwrap();
    assert_eq!(h.complete(t.batch_id, 0, true), None);
    assert_eq!(h.complete(t.batch_id, 1, true), Some(true));
    h
}

#[test]
fn restore_reuses_the_state_slot_of_the_evicted_block() {
    let mut pool = PagedKvPool::new(66, 16, true);
    pool.enable_state_unit_eviction();
    let mut cache = HybridPrefixCache::new_gdn(8, 2);
    let x = native_chain(&mut pool, &mut cache, &[1; 64 * 16]);
    let a = native_chain(&mut pool, &mut cache, &[2; 2 * 16]);
    let key = PrefixKey::from_tokens(&[3; 16], 16);
    let mut h = saved_history(&key);
    let req = RestoreRequest {
        seq_id: 27,
        key: &key,
        blocks: 1,
        lora_adapter_hash: 0,
    };
    let b = req
        .prepare(
            &mut h,
            &mut pool,
            &mut cache,
            req.blocks,
            DraftWindow { pages: 0 },
            |_, _| true,
        )
        .unwrap();
    assert_eq!(pool.match_prefix_len(x.as_slice()), 63);
    assert_eq!(b.states[0].0, 8);
    assert!(cache.get(a.as_slice()[1]).is_some());
    assert_eq!(cache.sync_evictions(&mut pool), 0);
}

#[test]
fn draft_holes_only_cut_a_branch_if_every_child_is_idle() {
    use onecat_kv::hostkv_restore::prepare_draft_prefix;
    let mut pool = PagedKvPool::new(16, 16, true);
    pool.enable_state_unit_eviction();
    let mut cache = HybridPrefixCache::new_gdn(8, 3);
    let key = native_chain(&mut pool, &mut cache, &[1; 8 * 16]);
    let keys = key.as_slice();
    let probe = |pool: &mut PagedKvPool, cache: &HybridPrefixCache| {
        prepare_draft_prefix(pool, cache, &keys[..5], 2, None, |_, _| false)
    };
    assert_eq!(probe(&mut pool, &cache), None);
    cache.invalidate_hash(keys[7]).unwrap();
    pool.register_prefix_unmetered(22, &key, 5, 0).unwrap();
    assert_eq!(probe(&mut pool, &cache), None);
    pool.free_sequence(22);
    let mut fork = [1; 6 * 16];
    fork[4 * 16..].fill(2);
    let branch = native_chain(&mut pool, &mut cache, &fork);
    assert_eq!(probe(&mut pool, &cache), None);
    cache.invalidate_hash(branch.as_slice()[5]).unwrap();
    pool.register_prefix_unmetered(23, &branch, 6, 0).unwrap();
    assert_eq!(probe(&mut pool, &cache), None);
    pool.free_sequence(23);
    assert_eq!(pool.match_prefix_len(keys), 8);
    assert_eq!(pool.match_prefix_len(branch.as_slice()), 6);
    // Both children and the rest of their shared edge can be reclaimed.
    assert_eq!(probe(&mut pool, &cache), Some(2));
    assert_eq!(pool.match_prefix_len(keys), 8);
    pool.register_prefix_unmetered(99, &key, 2, 0).unwrap();
    pool.append_slots(99, 3 * 16).unwrap();
    assert_eq!(
        prepare_draft_prefix(&mut pool, &cache, &keys[..5], 2, Some(99), |p, id| p
            .is_private_block(id as usize)),
        Some(2)
    );
    pool.free_sequence(99);
    assert_eq!(pool.match_prefix_len(keys), 2);
    assert_eq!(pool.match_prefix_len(branch.as_slice()), 2);
    assert_eq!(pool.free_blocks(), 16);
    assert_eq!(
        pool.register_prefix_unmetered(33, &key, 8, 0)
            .unwrap()
            .cached_blocks,
        2
    );
    pool.append_slots(33, 14 * 16).unwrap();
    assert_eq!(pool.free_blocks(), 0);
    pool.free_sequence(33);
}
