// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use crate::PrefixKey;

const BS: usize = 16;
const TEMP: u64 = 100;

fn pool(blocks: usize, dcp: usize) -> PagedKvPool {
    PagedKvPool::new(blocks, BS, true).with_dcp_size(dcp)
}

/// Key of a `blocks`-block boundary. The first `shared` blocks are the same for every `salt`.
fn key(blocks: usize, shared: usize, salt: i32) -> PrefixKey {
    let tokens: Vec<i32> = (0..blocks * BS)
        .map(|t| t as i32 + if t < shared * BS { 0 } else { salt })
        .collect();
    PrefixKey::from_tokens(&tokens, BS)
}

/// Registers `seq` over the native hit up to the boundary and returns the matched blocks.
fn register(pool: &mut PagedKvPool, seq: u64, key: &PrefixKey) -> usize {
    pool.register_sequence_with_key(seq, key, key.len() * BS + 1, key.len())
        .unwrap()
        .cached_blocks
}

/// Publishes `key` through native allocation and leaves it cached without a holder.
fn cache_native(pool: &mut PagedKvPool, seq: u64, key: &PrefixKey) {
    let hit = register(pool, seq, key);
    pool.append_slots(seq, (key.len() - hit) * BS).unwrap();
    pool.commit_prefix_keys(seq, key.as_slice());
    pool.free_sequence(seq);
}

fn owners_of(pool: &PagedKvPool, seq: u64) -> Vec<usize> {
    let table = pool.block_table(seq).unwrap();
    table.iter().map(|&b| b as usize % pool.dcp_size).collect()
}

fn free_per_owner(pool: &PagedKvPool) -> Vec<usize> {
    let shards = pool.free_unhashed_shards.iter();
    shards.map(|s| s.len()).collect()
}

fn refs(pool: &PagedKvPool, ids: &[i32]) -> Vec<u32> {
    let blocks = ids.iter().map(|&b| &pool.blocks[b as usize]);
    blocks.map(|b| b.ref_count).collect()
}

fn assert_idle(pool: &PagedKvPool) {
    assert_eq!(pool.free_blocks(), pool.total_blocks());
    assert!(pool.blocks.iter().all(|b| b.ref_count == 0));
    pool.radix.assert_invariants();
}

#[test]
fn keeps_the_saved_owner_when_logical_block_zero_lives_on_owner_one() {
    let mut p = pool(16, 2);
    let k = key(4, 0, 0);
    // Native parity would be [0, 1, 0, 1].
    let saved = [1, 1, 0, 1];
    assert_eq!(register(&mut p, TEMP, &k), 0);
    append_blocks_on_owners(&mut p, TEMP, &saved).unwrap();
    assert_eq!(owners_of(&p, TEMP), saved);
    assert_eq!(p.seq_len(TEMP), 4 * BS);
    assert_eq!(p.used_blocks(), 4);
    // Nothing is public until the caller commits.
    assert_eq!(p.match_prefix_len(k.as_slice()), 0);
    p.free_sequence(TEMP);
    assert_idle(&p);
}

#[test]
fn full_owner_fails_even_while_another_owner_has_free_blocks() {
    let mut p = pool(8, 2);
    let k = key(1, 0, 0);
    let held: Vec<_> = (0..4)
        .map(|_| p.alloc_block_for_dcp_shard(1).unwrap() as i32)
        .collect();
    assert_eq!(free_per_owner(&p), [4, 0]);
    register(&mut p, TEMP, &k);
    assert!(append_blocks_on_owners(&mut p, TEMP, &[1]).is_err());
    assert_eq!(free_per_owner(&p), [4, 0]);
    assert!(p.block_table(TEMP).unwrap().is_empty());
    assert_eq!(p.seq_len(TEMP), 0);

    // The same sequence can retry once the owner has room again.
    p.release_block(held[0]);
    append_blocks_on_owners(&mut p, TEMP, &[1]).unwrap();
    assert_eq!(p.block_table(TEMP).unwrap(), &held[..1]);
    p.free_sequence(TEMP);
    held[1..].iter().for_each(|&b| p.release_block(b));
    assert_idle(&p);
}

#[test]
fn insufficient_capacity_keeps_the_shared_chain() {
    let mut p = pool(8, 2);
    cache_native(&mut p, 1, &key(2, 2, 0));
    let k = key(6, 2, 1000);
    // A peer shares the matched chain with the temporary sequence.
    assert_eq!(register(&mut p, 2, &k), 2);
    assert_eq!(register(&mut p, TEMP, &k), 2);
    let shared = p.block_table(TEMP).unwrap().to_vec();
    assert_eq!(free_per_owner(&p), [3, 3]);

    // The fourth block on owner 1 cannot fit.
    assert!(append_blocks_on_owners(&mut p, TEMP, &[1, 0, 1, 1, 1]).is_err());
    assert_eq!(free_per_owner(&p), [3, 3]);
    assert_eq!(p.block_table(TEMP).unwrap(), shared);
    assert_eq!(p.seq_len(TEMP), 2 * BS);
    assert_eq!(refs(&p, &shared), [2, 2]);
    assert_eq!(p.match_prefix_len(k.as_slice()), 2);

    append_blocks_on_owners(&mut p, TEMP, &[1, 0, 1, 1]).unwrap();
    assert_eq!(p.block_table(TEMP).unwrap()[..2], shared);
    assert_eq!(owners_of(&p, TEMP), [0, 1, 1, 0, 1, 1]);
    p.free_sequence(TEMP);
    assert_eq!(refs(&p, &shared), [1, 1]);
    p.free_sequence(2);
    assert_idle(&p);
}

#[test]
fn impossible_owner_request_preserves_evictable_prefixes() {
    let mut p = pool(8, 2);
    let old = key(4, 0, 5000);
    cache_native(&mut p, 1, &old);
    cache_native(&mut p, 2, &key(2, 2, 0));
    let k = key(6, 2, 1000);
    assert_eq!(register(&mut p, TEMP, &k), 2);
    let shared = p.block_table(TEMP).unwrap().to_vec();
    assert_eq!(free_per_owner(&p), [1, 1]);
    p.take_evicted_hashes();

    // Owner 1 can supply one free and two evicted blocks, never the pinned shared one.
    // Even a feasible owner must not start evicting before we check the last one.
    assert!(append_blocks_on_owners(&mut p, TEMP, &[0, 0, 1, 1, 1, 1]).is_err());
    assert!(append_blocks_on_owners(&mut p, TEMP, &[1, 1, 1, 1]).is_err());
    assert!(p.take_evicted_hashes().is_empty());
    assert_eq!(p.match_prefix_len(old.as_slice()), 4);
    assert_eq!(free_per_owner(&p), [1, 1]);
    assert_eq!(p.block_table(TEMP).unwrap(), shared);
    assert_eq!(p.match_prefix_len(k.as_slice()), 2);

    append_blocks_on_owners(&mut p, TEMP, &[1, 1, 1]).unwrap();
    let evicted = p.take_evicted_hashes();
    assert!(!evicted.is_empty());
    assert!(evicted.iter().all(|h| old.as_slice().contains(h)));
    assert_eq!(owners_of(&p, TEMP), [0, 1, 1, 1, 1]);
    p.free_sequence(TEMP);
    assert_idle(&p);
}

/// TP2 runs with one owner, TP4 with two.
#[test]
fn full_share_needs_no_block_even_in_a_full_pool() {
    for dcp in [1, 2] {
        let mut p = pool(4, dcp);
        let k = key(4, 0, 0);
        cache_native(&mut p, 1, &k);
        // The match covers the whole boundary, including its last block.
        assert_eq!(register(&mut p, TEMP, &k), 4);
        assert_eq!(p.free_blocks(), 0);
        let shared = p.block_table(TEMP).unwrap().to_vec();
        append_blocks_on_owners(&mut p, TEMP, &[]).unwrap();
        assert_eq!(p.block_table(TEMP).unwrap(), shared);
        assert_eq!(p.seq_len(TEMP), 4 * BS);
        assert_eq!(refs(&p, &shared), [1; 4]);
        assert!(p.take_evicted_hashes().is_empty());
        p.free_sequence(TEMP);
        assert_idle(&p);
    }
}

#[test]
fn restored_63489_token_prompt_is_taken_over_with_one_extra_block() {
    const INPUT: usize = 63_489;
    const BLOCKS: usize = INPUT / BS; // 3,968 full blocks + 1 token
    const NATIVE: usize = 1_001;
    for dcp in [1, 2] {
        for native in [0, NATIVE, BLOCKS - 1] {
            let mut p = pool(4096, dcp);
            let k = key(BLOCKS, BLOCKS, 0);
            if native > 0 {
                cache_native(&mut p, 1, &key(native, native, 0));
            }
            assert_eq!(register(&mut p, TEMP, &k), native);
            // Saved owners are the opposite of native parity on TP4.
            let saved: Vec<_> = (native..BLOCKS).map(|b| (b + 1) % dcp).collect();
            append_blocks_on_owners(&mut p, TEMP, &saved).unwrap();
            assert_eq!(owners_of(&p, TEMP)[native..], saved);
            assert_eq!(p.seq_len(TEMP), BLOCKS * BS);
            assert_eq!(p.used_blocks(), BLOCKS);
            assert_eq!(p.match_prefix_len(k.as_slice()), native);

            p.commit_prefix_keys(TEMP, k.as_slice());
            let table = p.block_table(TEMP).unwrap().to_vec();
            let taken = p
                .register_sequence_with_key(7, &k, INPUT, BLOCKS)
                .unwrap()
                .cached_tokens;
            assert_eq!(taken, BLOCKS * BS);
            p.free_sequence(TEMP);
            p.append_slots(7, INPUT - taken).unwrap();
            assert_eq!(p.block_table(7).unwrap()[..BLOCKS], table);
            assert_eq!(p.used_blocks(), BLOCKS + 1);
            p.free_sequence(7);
            assert_idle(&p);
        }
    }
}

#[test]
fn rejects_calls_outside_the_contract_without_taking_blocks() {
    let mut p = pool(8, 2);
    let k = key(2, 0, 0);
    assert!(append_blocks_on_owners(&mut p, TEMP, &[0]).is_err());
    register(&mut p, TEMP, &k);
    // Owner 2 would wrap to owner 0 inside the allocator.
    assert!(append_blocks_on_owners(&mut p, TEMP, &[0, 2]).is_err());
    assert_eq!(free_per_owner(&p), [4, 4]);
    // A partial tail, then a whole block that is not part of the match.
    for tokens in [1, BS - 1] {
        p.append_slots(TEMP, tokens).unwrap();
        assert!(append_blocks_on_owners(&mut p, TEMP, &[0]).is_err());
        assert_eq!(p.used_blocks(), 1);
    }
    p.free_sequence(TEMP);
    assert_idle(&p);
}

#[test]
fn only_real_requests_count_native_prefix_lookups() {
    let mut p = pool(8, 2);
    let k = key(4, 4, 0);
    // A real request leaves its first two pages resident.
    assert_eq!(register(&mut p, 1, &k), 0);
    p.append_slots(1, 2 * BS).unwrap();
    p.commit_prefix_keys(1, k.as_slice());
    p.free_sequence(1);
    assert_eq!((p.prefix_hits, p.prefix_lookups), (0, 1));
    for limit in [1, 4] {
        let hit = p.register_prefix_unmetered(TEMP, &k, limit, 0).unwrap();
        assert_eq!(hit.cached_blocks, limit.min(2));
        p.free_sequence(TEMP);
        assert_eq!((p.prefix_hits, p.prefix_lookups), (0, 1));
    }
    assert_eq!(register(&mut p, 2, &k), 2);
    assert_eq!((p.prefix_hits, p.prefix_lookups), (2, 4));
    p.free_sequence(2);
    assert_idle(&p);
}
