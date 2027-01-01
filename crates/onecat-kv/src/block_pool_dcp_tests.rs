// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for DCP2-parity-preserving RadixCache eviction.

use super::PagedKvPool;

fn scan_free(pool: &PagedKvPool) -> usize {
    pool.blocks.iter().filter(|b| b.ref_count == 0).count()
}

#[test]
fn dcp2_radix_eviction_preserves_exact_parity_when_lru_leaf_has_opposite_parity() {
    // 6 blocks total (`0..6`), block_size=4, DCP=2 -> shards {0, 2, 4} (even) and {1, 3, 5} (odd).
    let mut pool = PagedKvPool::new(6, 4, true).with_dcp_size(2);

    // Fill all 6 blocks across 3 distinct 2-block prefixes in RadixCache so `free_unhashed_count`
    // drops to 0. Each 2-block sequence takes [even, odd], so LRU leaf eviction pops an ODD block
    // first (`lp=1` leaf tail before `lp=0` root!).
    for seq in 1..=3u64 {
        let base = (seq as i32) * 100;
        let prompt: Vec<i32> = (0..8).map(|i| base + i).collect();
        pool.register_sequence(seq, &prompt, true).unwrap();
        pool.append_slots(seq, prompt.len()).unwrap();
        pool.commit_prefix_blocks(seq, &prompt);
        let bt = pool.block_table(seq).unwrap();
        assert_eq!(bt.len(), 2);
        assert_eq!((bt[0] as usize) % 2, 0);
        assert_eq!((bt[1] as usize) % 2, 1);
        pool.free_sequence(seq);
    }
    assert_eq!(pool.free_unhashed_count, 0);
    assert_eq!(pool.free_blocks(), 6);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    // Allocate a new 4-block sequence (16 tokens): without parity-preserving eviction, `lp=0`
    // would receive the first evicted ODD leaf block (breaking DCP2 parity!). With the parity
    // loop, the evicted odd block lands in shard 1 and the next evicted even block satisfies
    // `lp=0`, then `lp=1` immediately reuses the parked odd block in shard 1.
    let new_prompt: Vec<i32> = (0..16).map(|i| 900 + i).collect();
    pool.register_sequence(10, &new_prompt, true).unwrap();
    pool.append_slots(10, new_prompt.len()).unwrap();
    let bt = pool.block_table(10).unwrap().to_vec();
    assert_eq!(bt.len(), 4);
    for (lp, &phys_id) in bt.iter().enumerate() {
        assert_eq!(
            (phys_id as usize) % 2,
            lp % 2,
            "DCP2 eviction parity broken at lp={lp}: got phys_id={phys_id}"
        );
    }
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    pool.commit_prefix_blocks(10, &new_prompt);
    pool.free_sequence(10);
    assert_eq!(pool.free_blocks(), 6);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}

#[test]
fn dcp2_eviction_falls_back_cleanly_when_only_opposite_parity_remains_evictable() {
    // 4 blocks total (`0..4`), DCP=2. Pin both EVEN blocks (`0`, `2`) in active sequences while
    // caching an ODD block (`1`) in RadixCache; verify a new `lp=0` allocation still succeeds by
    // falling back to an available odd block instead of falsely reporting OOM.
    let mut pool = PagedKvPool::new(4, 4, true).with_dcp_size(2);
    // Seq 1 takes [0, 1], commits [0, 1] to RadixCache, and keeps active pin on block 0 via Seq 2.
    let p1 = vec![1, 2, 3, 4, 5, 6, 7, 8];
    pool.register_sequence(1, &p1, true).unwrap();
    pool.append_slots(1, p1.len()).unwrap();
    pool.commit_prefix_blocks(1, &p1);
    pool.free_sequence(1);

    // Pin even block 0 via Seq 2 (5 tokens -> hits block 0, allocates odd block 3 for lp=1),
    // and pin even block 2 via Seq 3 (3 tokens -> allocates even block 2 for lp=0).
    let p2 = vec![1, 2, 3, 4, 99];
    let m2 = pool.register_sequence(2, &p2, true).unwrap();
    assert_eq!(m2.cached_blocks, 1);
    pool.append_slots(2, 1).unwrap(); // takes odd block 3
    let p3 = vec![50, 51, 52];
    pool.register_sequence(3, &p3, true).unwrap();
    pool.append_slots(3, 3).unwrap(); // takes even block 2

    // Only odd block 1 remains (evictable in RadixCache); both even blocks (0, 2) are pinned!
    assert_eq!(pool.free_blocks(), 1);
    let p4 = vec![70, 71, 72];
    pool.register_sequence(4, &p4, true).unwrap();
    pool.append_slots(4, 3).unwrap();
    assert_eq!(pool.block_table(4).unwrap(), &[1]);
    assert_eq!(pool.free_blocks(), 0);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    for sid in 2..=4u64 {
        pool.free_sequence(sid);
    }
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}

/// A full pool, one prompt after the other, with and without HiCache: every page keeps its shard, also
/// when an odd number of pages has left a free block of the other one. Nothing more is evicted for it
/// than one block a shard.
#[test]
fn a_page_keeps_its_dcp_shard_in_a_full_pool_with_hicache() {
    for hicache in [false, true] {
        let mut pool = PagedKvPool::new(64, 4, true).with_dcp_size(2);
        if hicache {
            pool.enable_hicache(1 << 20, 64);
        }
        let (mut pages, mut copies) = (0, 0);
        for seq in 0..200u64 {
            let len = 4 * (1 + (seq as usize * 7) % 9);
            let prompt: Vec<i32> = (0..len as i32).map(|i| seq as i32 * 100 + i).collect();
            pool.register_sequence(seq, &prompt, true).unwrap();
            pool.append_slots(seq, len).unwrap();
            for (page, &block) in pool.block_table(seq).unwrap().iter().enumerate() {
                assert_eq!(
                    block as usize % 2,
                    page % 2,
                    "HiCache {hicache}, prompt {seq}, page {page}"
                );
            }
            pages += len / 4;
            copies += std::mem::take(&mut pool.pending_evict_ops).len();
            pool.commit_prefix_blocks(seq, &prompt);
            pool.free_sequence(seq);
        }
        assert_eq!(pool.free_blocks(), scan_free(&pool));
        assert!(
            copies <= pages,
            "{copies} copies to the host for {pages} pages"
        );
        assert_eq!(copies > 0, hicache);
        pool.radix.assert_invariants();
    }
}

#[test]
fn dcp2_alloc_block_for_logical_does_not_over_evict_other_shards_when_preferred_pinned() {
    // 8 blocks (`0..8`), block_size=4, DCP=2 -> even shard {0,2,4,6}, odd shard {1,3,5,7}.
    let mut pool = PagedKvPool::new(8, 4, true).with_dcp_size(2);

    // Populate RadixCache with 4 distinct 2-block prefixes ([even, odd]) so all 8 blocks live
    // in RadixCache and `free_unhashed_count == 0`.
    let prefixes: Vec<Vec<i32>> = (1..=4i32)
        .map(|k| (0..8).map(|i| k * 100 + i).collect())
        .collect();
    for (idx, p) in prefixes.iter().enumerate() {
        let sid = (idx + 1) as u64;
        pool.register_sequence(sid, p, true).unwrap();
        pool.append_slots(sid, p.len()).unwrap();
        pool.commit_prefix_blocks(sid, p);
        pool.free_sequence(sid);
    }
    assert_eq!(pool.free_unhashed_count, 0);
    assert_eq!(pool.radix.evictable_blocks(), 8);

    // Pin ALL 4 even root blocks via 4 active 5-token sequences (1 full cached block + 1 uncached
    // token so `register_sequence` pins the root block) while leaving all 4 odd leaf blocks
    // (`1, 3, 5, 7`) unpinned and cached in RadixCache.
    for (idx, p) in prefixes.iter().enumerate() {
        let sid = (10 + idx) as u64;
        let m = pool.register_sequence(sid, &p[..5], true).unwrap();
        assert_eq!(m.cached_blocks, 1);
    }
    assert_eq!(pool.free_unhashed_count, 0);
    assert_eq!(pool.radix.evictable_blocks(), 4);

    // Request a single `lp=0` (preferred shard 0 = even) block when shard 0 has ZERO free and
    // ZERO evictable blocks. Must evict AT MOST ONE odd fallback block instead of wiping all 4
    // cached odd blocks across shard 1.
    let alloc = pool.alloc_block_for_logical(0).unwrap();
    assert_eq!((alloc as usize) % 2, 1);
    assert_eq!(pool.free_unhashed_count, 0);
    assert_eq!(pool.radix.evictable_blocks(), 3);
    pool.release_block(alloc);

    // Now shard 1 has 1 unhashed free block (`alloc`) and 3 cached RadixCache blocks.
    // Another `lp=0` request must take the unhashed fallback block with ZERO RadixCache evictions.
    assert_eq!(pool.free_unhashed_count, 1);
    let alloc2 = pool.alloc_block_for_logical(0).unwrap();
    assert_eq!(alloc2, alloc);
    assert_eq!(pool.radix.evictable_blocks(), 3);
    pool.release_block(alloc2);

    // All 3 remaining cached 2-block prefixes must still hit both blocks in RadixCache.
    for idx in 0..4 {
        pool.free_sequence((10 + idx) as u64);
    }
    let full_hits = prefixes
        .iter()
        .enumerate()
        .filter(|(idx, p)| {
            let sid = (30 + idx) as u64;
            let mut probe = p.to_vec();
            probe.push(999);
            let m = pool.register_sequence(sid, &probe, true).unwrap();
            pool.free_sequence(sid);
            m.cached_blocks == 2
        })
        .count();
    assert_eq!(full_hits, 3);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}
