// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

const BS: usize = 16;
const TOTAL: usize = 4096;
// 63,489 tokens = 3,968 full blocks + 1 token: 128 blocks stay free after publication.
const INPUT: usize = 63_489;
const BLOCKS: usize = INPUT / BS;
const TEMP: u64 = 100;
const SLOT0: i32 = 10;

fn key_of(tokens: &[i32]) -> PrefixKey {
    PrefixKey::from_tokens_with_next(tokens, &[], BS, 0)
}

fn big_key() -> PrefixKey {
    let tokens: Vec<i32> = (0..INPUT as i32).collect();
    let key = key_of(&tokens);
    assert_eq!(key.len(), BLOCKS);
    key
}

/// Engine side of a restore: register the temporary sequence over the native hit, extend
/// it to the boundary and take a checkpoint slot for the batch.
fn stage(
    pool: &mut PagedKvPool,
    cache: &mut HybridPrefixCache,
    seq: u64,
    key: &PrefixKey,
    blocks: usize,
) -> Option<i32> {
    let hit = pool
        .register_sequence_with_key(seq, key, blocks * BS + 1, blocks)
        .unwrap()
        .cached_blocks;
    let slot = cache.alloc_checkpoint_slot();
    if slot.is_none() || pool.append_slots(seq, (blocks - hit) * BS).is_err() {
        pool.free_sequence(seq);
        if let Some(s) = slot {
            cache.recycle_gdn_slot(s);
        }
        return None;
    }
    slot
}

fn boundary(seq_id: u64, key: &PrefixKey, blocks: usize, slot: i32) -> RestoredBoundary<'_> {
    RestoredBoundary {
        seq_id,
        key,
        blocks,
        slot,
        is_fork: false,
        session_id: None,
        parent_hash: None,
        rebuild_tokens: blocks * BS,
    }
}

fn setup(dcp: usize, slots: usize) -> (PagedKvPool, HybridPrefixCache) {
    let pool = PagedKvPool::new(TOTAL, BS, true).with_dcp_size(dcp);
    (pool, HybridPrefixCache::new_gdn(SLOT0, slots))
}

fn publish_big(
    pool: &mut PagedKvPool,
    cache: &mut HybridPrefixCache,
    key: &PrefixKey,
) -> RestoreLease {
    let slot = stage(pool, cache, TEMP, key, BLOCKS).unwrap();
    // Targets stay private while the batch is in flight.
    assert_eq!(pool.match_prefix_len(key.as_slice()), 0);
    assert_eq!(pool.free_blocks(), TOTAL - BLOCKS);
    let b = boundary(TEMP, key, BLOCKS, slot);
    publish_restored(pool, cache, b, |_, _| true).unwrap()
}

/// Native admission math from the public directory: (matched blocks, extra blocks).
fn admit_need(
    pool: &PagedKvPool,
    cache: &mut HybridPrefixCache,
    key: &PrefixKey,
) -> (usize, usize) {
    let keys = key.as_slice();
    let matched = cache
        .lookup_longest_prefix_with_pool(pool, keys)
        .map_or(0, |m| m.0);
    let tail = (INPUT - BS * matched).div_ceil(BS);
    let extra = pool.count_unpinned_prefix_blocks(&keys[..matched]) + tail;
    (matched, extra)
}

/// A taker adopts through native admission: own block refs and checkpoint pin first.
fn take_over(
    pool: &mut PagedKvPool,
    cache: &mut HybridPrefixCache,
    seq: u64,
    key: &PrefixKey,
    lease: &RestoreLease,
) {
    let m = pool.register_sequence_with_key(seq, key, INPUT, BLOCKS);
    assert_eq!(m.unwrap().cached_tokens, lease.tokens());
    assert!(cache.pin(lease.anchor()));
}

fn pinned_slot(cache: &HybridPrefixCache, anchor: u64) -> Option<(i32, u32)> {
    let e = cache.get(anchor)?;
    match e.state {
        HybridStateKind::GdnSlot(s) => Some((s, e.ref_count)),
        HybridStateKind::CompactBoundary(_) | HybridStateKind::HostStateSlot(_) => None,
    }
}

#[test]
fn publish_63489_admits_with_one_extra_block_then_hands_over() {
    for dcp in [1, 2] {
        let (mut pool, mut cache) = setup(dcp, 1);
        let key = big_key();
        let lease = publish_big(&mut pool, &mut cache, &key);
        assert_eq!((lease.slot(), lease.tokens()), (SLOT0, BLOCKS * BS));
        assert_eq!(lease.anchor(), key.as_slice()[BLOCKS - 1]);
        assert_eq!(pinned_slot(&cache, lease.anchor()), Some((SLOT0, 1)));
        // Visible to same-domain requests right away, without waiting for the original one.
        assert_eq!(pool.match_prefix_len(key.as_slice()), BLOCKS);
        assert_eq!(admit_need(&pool, &mut cache, &key), (BLOCKS, 1));
        assert_eq!(pool.free_blocks(), TOTAL - BLOCKS);
        // The kept slot is pinned.
        assert_eq!(cache.alloc_checkpoint_slot(), None);

        take_over(&mut pool, &mut cache, 1, &key, &lease);
        lease.release(&mut pool, &mut cache);
        assert_eq!(pool.free_blocks(), TOTAL - BLOCKS);
        // The taker still pins the slot.
        assert_eq!(cache.alloc_checkpoint_slot(), None);
        pool.append_slots(1, 1).unwrap();
        assert_eq!(pool.free_blocks(), TOTAL - BLOCKS - 1);
        pool.free_sequence(1);
        cache.unpin(key.as_slice()[BLOCKS - 1]);
        assert_eq!(pool.free_blocks(), TOTAL);
        assert_eq!(cache.alloc_checkpoint_slot(), Some(SLOT0));
    }
}

#[test]
fn both_protections_hold_under_pressure_and_each_alone_is_insufficient() {
    for dcp in [1, 2] {
        // Both protections: block pressure and slot pressure leave the boundary intact.
        let (mut pool, mut cache) = setup(dcp, 1);
        let key = big_key();
        let lease = publish_big(&mut pool, &mut cache, &key);
        pool.register_sequence(300, &[], false).unwrap();
        pool.append_slots(300, (TOTAL - BLOCKS) * BS).unwrap();
        // The protected chain is not evictable.
        assert!(pool.append_slots(300, BS).is_err());
        assert_eq!(cache.alloc_checkpoint_slot(), None);
        assert_eq!(pool.match_prefix_len(key.as_slice()), BLOCKS);
        assert_eq!(pinned_slot(&cache, lease.anchor()), Some((SLOT0, 1)));
        pool.free_sequence(300);
        lease.release(&mut pool, &mut cache);
        assert_eq!(pool.free_blocks(), TOTAL);

        // Control: dropping only the slot pin lets slot pressure evict the state.
        let (mut pool, mut cache) = setup(dcp, 1);
        let lease = publish_big(&mut pool, &mut cache, &key);
        cache.release_hold(lease.anchor());
        assert_eq!(cache.alloc_checkpoint_slot(), Some(SLOT0));
        assert!(!cache.contains(lease.anchor()));
        assert_eq!(pool.match_prefix_len(key.as_slice()), BLOCKS);

        // Control: dropping only the sequence lets block pressure break the full chain.
        let (mut pool, mut cache) = setup(dcp, 1);
        let lease = publish_big(&mut pool, &mut cache, &key);
        pool.free_sequence(lease.seq_id());
        pool.register_sequence(300, &[], false).unwrap();
        pool.append_slots(300, BS * 130).unwrap();
        assert!(pool.match_prefix_len(key.as_slice()) < BLOCKS);
        assert_eq!(admit_need(&pool, &mut cache, &key).0, 0);
    }
}

#[test]
fn shared_ancestors_canonicalize_and_pinned_same_key_peer_keeps_its_slot() {
    for dcp in [1, 2] {
        let (mut pool, mut cache) = setup(dcp, 2);
        let key = big_key();
        let slot = stage(&mut pool, &mut cache, TEMP, &key, BLOCKS).unwrap();
        // A native request publishes 4 shared ancestor blocks while the restore is in flight.
        pool.register_sequence(200, &[], false).unwrap();
        pool.append_slots(200, 4 * BS).unwrap();
        pool.commit_prefix_keys(200, key.as_slice());
        assert_eq!(pool.match_prefix_len(key.as_slice()), 4);
        // ... and a pinned same-key checkpoint already sits in the directory.
        let peer = cache.alloc_checkpoint_slot().unwrap();
        let anchor = key.as_slice()[BLOCKS - 1];
        let _ = cache.insert_checkpoint(anchor, BLOCKS * BS, HybridStateKind::GdnSlot(peer));
        assert!(cache.pin(anchor));

        let b = boundary(TEMP, &key, BLOCKS, slot);
        let lease = publish_restored(&mut pool, &mut cache, b, |_, _| true).unwrap();
        // The directory keeps the pinned peer.
        assert_eq!(lease.slot(), peer);
        assert_eq!(pinned_slot(&cache, anchor), Some((peer, 2)));
        let shared = &pool.block_table(TEMP).unwrap()[..4];
        assert_eq!(shared, pool.block_table(200).unwrap());
        // The 4 duplicate restore targets went back to the free list.
        assert_eq!(pool.free_blocks(), TOTAL - BLOCKS);
        // Our batch slot was recycled.
        assert_eq!(cache.alloc_checkpoint_slot(), Some(slot));
        cache.recycle_gdn_slot(slot);

        pool.free_sequence(200);
        cache.unpin(anchor);
        assert_eq!(pinned_slot(&cache, anchor), Some((peer, 1)));
        lease.release(&mut pool, &mut cache);
        assert_eq!(pool.free_blocks(), TOTAL);
        assert_eq!(pinned_slot(&cache, anchor), Some((peer, 0)));
    }
}

#[test]
fn unpinned_same_key_peer_is_replaced_and_full_native_duplicate_reuses_blocks() {
    for dcp in [1, 2] {
        let (mut pool, mut cache) = setup(dcp, 2);
        let tokens: Vec<i32> = (0..(1000 * BS) as i32 + 1).collect();
        let key = key_of(&tokens);
        let anchor = key.as_slice()[999];
        let slot = stage(&mut pool, &mut cache, TEMP, &key, 1000).unwrap();
        // A native request publishes the whole chain and an unpinned checkpoint meanwhile.
        pool.register_sequence(300, &[], false).unwrap();
        pool.append_slots(300, 1000 * BS).unwrap();
        pool.commit_prefix_keys(300, key.as_slice());
        let old = cache.alloc_checkpoint_slot().unwrap();
        let _ = cache.insert_checkpoint(anchor, 1000 * BS, HybridStateKind::GdnSlot(old));
        assert_eq!(pool.free_blocks(), TOTAL - 2000);

        let b = boundary(TEMP, &key, 1000, slot);
        let lease = publish_restored(&mut pool, &mut cache, b, |_, _| true).unwrap();
        // Native dedup replaces an unpinned peer.
        assert_eq!(lease.slot(), slot);
        assert_eq!(pinned_slot(&cache, anchor), Some((slot, 1)));
        let table = pool.block_table(TEMP).unwrap();
        assert_eq!(table, pool.block_table(300).unwrap());
        // Every restore target was a duplicate and went back to the free list.
        assert_eq!(pool.free_blocks(), TOTAL - 1000);
        assert_eq!(cache.alloc_checkpoint_slot(), Some(old));
        cache.recycle_gdn_slot(old);
        pool.free_sequence(300);
        lease.release(&mut pool, &mut cache);
        assert_eq!(pool.free_blocks(), TOTAL);
    }
}

#[test]
fn cancel_before_and_after_publication() {
    for dcp in [1, 2] {
        let key = big_key();
        let anchor = key.as_slice()[BLOCKS - 1];

        // Before publication: nothing registered, every batch resource returned.
        let (mut pool, mut cache) = setup(dcp, 1);
        let slot = stage(&mut pool, &mut cache, TEMP, &key, BLOCKS).unwrap();
        abort_restore(&mut pool, &mut cache, TEMP, slot);
        assert_eq!(pool.match_prefix_len(key.as_slice()), 0);
        assert!(!cache.contains(anchor));
        assert_eq!(pool.free_blocks(), TOTAL);
        assert_eq!(cache.alloc_checkpoint_slot(), Some(slot));

        // After publication, no taker: protection goes, the prefix follows native retention.
        let (mut pool, mut cache) = setup(dcp, 1);
        let lease = publish_big(&mut pool, &mut cache, &key);
        lease.release(&mut pool, &mut cache);
        assert_eq!(pool.free_blocks(), TOTAL);
        assert_eq!(pool.match_prefix_len(key.as_slice()), BLOCKS);
        assert_eq!(pinned_slot(&cache, anchor), Some((SLOT0, 0)));
        assert_eq!(admit_need(&pool, &mut cache, &key).0, BLOCKS);
        // The unpinned slot is reclaimable.
        assert_eq!(cache.alloc_checkpoint_slot(), Some(SLOT0));

        // After publication, another request took over and then cancels: shared prefix stays.
        let (mut pool, mut cache) = setup(dcp, 1);
        let lease = publish_big(&mut pool, &mut cache, &key);
        take_over(&mut pool, &mut cache, 333, &key, &lease);
        lease.release(&mut pool, &mut cache);
        pool.free_sequence(333);
        cache.unpin(anchor);
        assert_eq!(pool.match_prefix_len(key.as_slice()), BLOCKS);
        assert_eq!(pinned_slot(&cache, anchor), Some((SLOT0, 0)));
        assert_eq!(pool.free_blocks(), TOTAL);
    }
}

#[test]
fn misses_release_the_batch() {
    for dcp in [1, 2] {
        let key = big_key();
        // The temporary sequence does not end at the claimed boundary.
        let (mut pool, mut cache) = setup(dcp, 1);
        let slot = stage(&mut pool, &mut cache, TEMP, &key, BLOCKS).unwrap();
        let b = boundary(TEMP, &key, BLOCKS - 1, slot);
        let miss = publish_restored(&mut pool, &mut cache, b, |_, _| true);
        assert_eq!(miss, Err(RestoreMiss::Boundary));
        assert_eq!(pool.free_blocks(), TOTAL);
        assert_eq!(pool.match_prefix_len(key.as_slice()), 0);
        assert_eq!(cache.alloc_checkpoint_slot(), Some(slot));
        let b = boundary(TEMP, &key, 0, slot);
        let miss = publish_restored(&mut pool, &mut cache, b, |_, _| true);
        assert_eq!(miss, Err(RestoreMiss::Boundary));

        // Prefix caching disabled: the chain never becomes matchable.
        let mut pool = PagedKvPool::new(TOTAL, BS, false).with_dcp_size(dcp);
        let mut cache = HybridPrefixCache::new_gdn(SLOT0, 1);
        let slot = stage(&mut pool, &mut cache, TEMP, &key, BLOCKS).unwrap();
        let b = boundary(TEMP, &key, BLOCKS, slot);
        let miss = publish_restored(&mut pool, &mut cache, b, |_, _| true);
        assert_eq!(miss, Err(RestoreMiss::NotResident));
        assert_eq!(pool.free_blocks(), TOTAL);
        assert!(cache.is_empty());
        assert_eq!(cache.alloc_checkpoint_slot(), Some(slot));
    }
}

/// Deterministic mix of shared-ancestor restores, aborts, takers, releases and native
/// block and slot pressure. Every live lease must keep its full chain and winning slot.
#[test]
fn stress_shared_ancestors_cancel_and_takeover() {
    for dcp in [1, 2] {
        let mut pool = PagedKvPool::new(256, BS, true).with_dcp_size(dcp);
        let mut cache = HybridPrefixCache::new_gdn(SLOT0, 4);
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut live: Vec<(RestoreLease, PrefixKey)> = Vec::new();
        let (mut published, mut aborted, mut taken, mut short) = (0u32, 0u32, 0u32, 0u32);
        for i in 0..600u64 {
            // 4 roots share 0..40 ancestor blocks; each branch adds 1..40 private blocks.
            let base = (next() % 4) as i32 * 1_000_000;
            let shared = (next() % 41) as usize * BS;
            let tail = (1 + next() % 40) as usize * BS;
            let own = 1_000_000_000 + i as i32 * 1_000;
            let mut tokens: Vec<i32> = (0..shared as i32).map(|t| base + t).collect();
            tokens.extend((0..tail as i32).map(|t| own + t));
            tokens.push(-1);
            let key = key_of(&tokens);
            let blocks = key.len();
            let seq = 10_000 + i;
            let staged = stage(&mut pool, &mut cache, seq, &key, blocks);
            let _ = cache.sync_evictions(&mut pool);
            match staged {
                None => short += 1,
                Some(slot) if next() % 4 == 0 => {
                    abort_restore(&mut pool, &mut cache, seq, slot);
                    aborted += 1;
                }
                Some(slot) => {
                    let b = boundary(seq, &key, blocks, slot);
                    let lease = publish_restored(&mut pool, &mut cache, b, |_, _| true).unwrap();
                    published += 1;
                    live.push((lease, key));
                }
            }
            for (lease, key) in &live {
                assert_eq!(pool.match_prefix_len(key.as_slice()), key.len());
                let (slot, refs) = pinned_slot(&cache, lease.anchor()).unwrap();
                assert_eq!(slot, lease.slot());
                assert!(refs >= 1);
            }
            if live.len() > 5 || (!live.is_empty() && next() % 3 == 0) {
                let (lease, key) = live.remove((next() as usize) % live.len());
                if next() % 2 == 0 {
                    let (real, total) = (900_000 + i, lease.tokens() + 1);
                    let m = pool.register_sequence_with_key(real, &key, total, key.len());
                    assert_eq!(m.unwrap().cached_tokens, lease.tokens());
                    assert!(cache.pin(lease.anchor()));
                    let anchor = lease.anchor();
                    lease.release(&mut pool, &mut cache);
                    assert_eq!(pool.match_prefix_len(key.as_slice()), key.len());
                    pool.free_sequence(real);
                    cache.unpin(anchor);
                    taken += 1;
                } else {
                    lease.release(&mut pool, &mut cache);
                }
            }
        }
        for (lease, _) in live.drain(..) {
            lease.release(&mut pool, &mut cache);
        }
        let _ = cache.sync_evictions(&mut pool);
        let counts = (published, aborted, taken, short);
        println!("dcp={dcp} published/aborted/taken/short={counts:?}");
        assert!(published > 100 && aborted.min(taken).min(short) > 30);
        assert_eq!(pool.used_blocks(), 0);
        assert_eq!(pool.free_blocks(), 256);
        // Every slot is free or reclaimable.
        assert!((0..4).all(|_| cache.alloc_checkpoint_slot().is_some()));
    }
}

#[test]
fn canonical_winner_without_draft_context_cannot_publish_a_checkpoint() {
    for dcp in [1, 2] {
        let (mut pool, mut cache) = setup(dcp, 1);
        let key = big_key();
        let slot = stage(&mut pool, &mut cache, TEMP, &key, 8).unwrap();
        let target = pool.block_table(TEMP).unwrap()[7];
        // A concurrent native sequence published the same chain during the copy.
        pool.register_sequence_with_key(200, &key, 129, 0).unwrap();
        pool.append_slots(200, 128).unwrap();
        pool.commit_prefix_keys(200, key.as_slice());
        let peer = pool.block_table(200).unwrap()[7];
        assert_ne!(peer, target);
        let b = boundary(TEMP, &key, 8, slot);
        let result = publish_restored(&mut pool, &mut cache, b, |pool, table| {
            assert_eq!(table, pool.block_table(200).unwrap());
            table[7] == target
        });
        assert_eq!(result, Err(RestoreMiss::IncompleteContext));
        assert!(pool.block_table(TEMP).is_none());
        assert!(cache.is_empty());
        assert_eq!(cache.alloc_checkpoint_slot(), Some(slot));
        assert_eq!(pool.free_blocks(), TOTAL - 8);
        assert_eq!(pool.block_table(200).unwrap()[7], peer);
        pool.free_sequence(200);
        assert_eq!(pool.free_blocks(), TOTAL);
    }
}

#[test]
fn rejected_partial_canonical_chain_never_publishes_suffix() {
    for dcp in [1, 2] {
        let (mut pool, mut cache) = setup(dcp, 1);
        let key = big_key();
        let slot = stage(&mut pool, &mut cache, TEMP, &key, 8).unwrap();
        let targets = pool.block_table(TEMP).unwrap().to_vec();
        pool.register_sequence_with_key(200, &key, 65, 0).unwrap();
        pool.append_slots(200, 64).unwrap();
        pool.commit_prefix_keys(200, key.as_slice());
        assert_eq!(pool.match_prefix_len(key.as_slice()), 4);
        let b = boundary(TEMP, &key, 8, slot);
        let result = publish_restored(&mut pool, &mut cache, b, |pool, table| {
            assert_eq!(&table[..4], pool.block_table(200).unwrap());
            assert_eq!(&table[4..], &targets[4..]);
            table[3] == targets[3]
        });
        assert_eq!(result, Err(RestoreMiss::IncompleteContext));
        assert_eq!(pool.match_prefix_len(key.as_slice()), 4);
        assert!(pool.block_table(TEMP).is_none());
        assert!(cache.is_empty());
        assert_eq!(cache.alloc_checkpoint_slot(), Some(slot));
        assert_eq!(pool.free_blocks(), TOTAL - 4);
    }
}

#[test]
fn restored_hold_is_not_a_fork_but_a_concurrent_request_is() {
    let (mut pool, mut cache) = setup(2, 2);
    let key = big_key();
    let slot = stage(&mut pool, &mut cache, TEMP, &key, 4).unwrap();
    let mut b = boundary(TEMP, &key, 4, slot);
    b.session_id = Some(42);
    let lease = publish_restored(&mut pool, &mut cache, b, |_, _| true).unwrap();
    let hash = lease.anchor();
    let (_, entry) = cache
        .lookup_longest_prefix_mut(&pool, key.as_slice())
        .unwrap();
    assert!(!entry.is_fork);
    assert_eq!(entry.session_id, Some(42));
    assert!(cache.pin(hash));
    let (_, entry) = cache
        .lookup_longest_prefix_mut(&pool, key.as_slice())
        .unwrap();
    assert!(entry.is_fork);
    lease.release(&mut pool, &mut cache);
    assert_eq!(cache.get(hash).unwrap().ref_count, 1);
    cache.unpin(hash);
}

#[test]
fn restored_linear_continuation_demotes_its_parent() {
    let (mut pool, mut cache) = setup(2, 2);
    let key = big_key();
    let slot = stage(&mut pool, &mut cache, TEMP, &key, 4).unwrap();
    let parent = publish_restored(
        &mut pool,
        &mut cache,
        boundary(TEMP, &key, 4, slot),
        |_, _| true,
    )
    .unwrap();
    let slot = stage(&mut pool, &mut cache, 201, &key, 8).unwrap();
    let mut b = boundary(201, &key, 8, slot);
    b.parent_hash = Some(parent.anchor());
    let child = publish_restored(&mut pool, &mut cache, b, |_, _| true).unwrap();
    let entry = cache.get(parent.anchor()).unwrap();
    assert_eq!(entry.last_child_hash, Some(child.anchor()));
    assert!(!entry.is_fork);
    assert_eq!(entry.tier, CheckpointTier::Superseded);
    assert!(cache.alloc_checkpoint_slot().is_none());
    child.release(&mut pool, &mut cache);
    parent.release(&mut pool, &mut cache);
}

#[test]
fn session_rollover_distinguishes_handoffs_from_active_readers() {
    for real_reader in [false, true] {
        let (mut pool, mut cache) = setup(2, 2);
        cache.set_session_soft_protect_turns(1);
        let key = big_key();
        let slot = stage(&mut pool, &mut cache, TEMP, &key, 4).unwrap();
        let mut b = boundary(TEMP, &key, 4, slot);
        b.session_id = Some(42);
        let old = publish_restored(&mut pool, &mut cache, b, |_, _| true).unwrap();
        if real_reader {
            assert!(cache.pin(old.anchor()));
        }
        let slot = stage(&mut pool, &mut cache, 201, &key, 8).unwrap();
        let mut b = boundary(201, &key, 8, slot);
        b.session_id = Some(42);
        let next = publish_restored(&mut pool, &mut cache, b, |_, _| true).unwrap();
        let expected = if real_reader {
            CheckpointTier::Endpoint
        } else {
            CheckpointTier::Superseded
        };
        assert_eq!(cache.get(old.anchor()).unwrap().tier, expected);
        assert!(cache.alloc_checkpoint_slot().is_none());
        if real_reader {
            cache.unpin(old.anchor());
        }
        next.release(&mut pool, &mut cache);
        old.release(&mut pool, &mut cache);
    }
}
