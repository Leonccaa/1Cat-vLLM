// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Unit tests for L2 Pinned CPU RAM HiCache, 8x capacity extension,
// L1->L2 offload, L2->L1 prefetch restore, and hybrid GDN snapshot consistency.

use std::collections::HashMap;

use crate::block_pool::PagedKvPool;
use crate::hicache::{
    HICACHE_DROP_GDN_ONLY_L1_BLOCK, HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp,
    HiCachePrefetchOp, L2HostHiCache,
};
use crate::prefix_state::{HybridPrefixCache, HybridStateKind};
use crate::radix_cache::PrefixKey;

fn scan_free_blocks(pool: &PagedKvPool) -> usize {
    pool.blocks.iter().filter(|b| b.ref_count == 0).count()
}

#[test]
fn l2_hicache_o1_lru_eviction_slot_reuse_and_metrics() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(3 * bpb, bpb);
    assert_eq!(l2.max_slots(), 3);
    assert!(l2.is_empty());

    let op1 = l2.record_evict(0x101, 0, None, None).unwrap();
    let op2 = l2
        .record_evict(0x102, 1, Some(7), Some(vec![0xAA; 16]))
        .unwrap();
    assert_eq!(
        op1,
        HiCacheEvictOp {
            block_hash: 0x101,
            l1_block_id: 0,
            l2_slot_id: 0,
            gdn_snapshot_slot: None,
            src_state_slab_slot: None,
        }
    );
    assert_eq!(op2.l2_slot_id, 1);
    assert_eq!(op2.gdn_snapshot_slot, Some(7));
    assert_eq!(l2.gdn_payload(0x102), Some(&[0xAAu8; 16][..]));
    assert_eq!(l2.l2_blocks_stored(), 2);
    assert_eq!(l2.l2_bytes_used(), 2 * bpb + 16);

    // Touch 0x101 via prefetch so 0x102 becomes LRU; inserting 0x103 + 0x104 must evict 0x102 first.
    let pf = l2.plan_prefetch(0x101, 4, None).unwrap();
    assert_eq!(
        pf,
        HiCachePrefetchOp {
            block_hash: 0x101,
            l2_slot_id: 0,
            dst_l1_block_id: 4,
            dst_gdn_snapshot_slot: None,
        }
    );
    assert!(l2.plan_prefetch(0x999, 5, None).is_none());

    // 3rd block exceeds 3*1024 because of 16B GDN payload on 0x102 -> evicts LRU 0x102 (slot 1)
    // and immediately reuses recycled slot 1!
    let op3 = l2.record_evict(0x103, 2, None, None).unwrap();
    assert!(!l2.contains(0x102));
    assert!(l2.contains(0x101));
    assert!(l2.contains(0x103));
    assert_eq!(op3.l2_slot_id, 1);

    // 4th block allocates remaining fresh slot 2!
    let op4 = l2.record_evict(0x104, 3, None, None).unwrap();
    assert_eq!(op4.l2_slot_id, 2);
    assert_eq!(l2.l2_blocks_stored(), 3);
    assert_eq!(l2.l2_bytes_used(), 3 * bpb);

    let m = l2.metrics();
    assert_eq!(m.l2_blocks_stored, 3);
    assert_eq!(m.l2_evict_writes, 4);
    assert_eq!(m.l2_prefetch_hits, 1);
    assert_eq!(m.l2_prefetch_misses, 1);
    assert_eq!(m.l2_evictions, 1);
    assert!((m.hit_rate() - 0.5).abs() < 1e-12);

    // Hot hashes ordered by recency (0x104 newest, then 0x103, then 0x101).
    assert_eq!(l2.hot_hashes(2), vec![0x104, 0x103]);
}

#[test]
fn hicache_extends_capacity_8x_l1_evict_l2_hit_and_prefetch_restore() {
    // Tiny L1 VRAM: 4 blocks (block_size=4 => 16 tokens).
    // L2 CPU HiCache: 32 blocks (8x L1 capacity!).
    let bpb = 4096usize;
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_hicache(32 * bpb, bpb);

    // Run 6 distinct 10-token prompts (each commits 2 full blocks = 12 unique cached blocks = 3x L1).
    let mut prompts = Vec::new();
    for p in 0..6i32 {
        let base = (p + 1) * 100;
        let prompt: Vec<i32> = (base..base + 10).collect();
        let seq_id = (p + 1) as u64;
        pool.register_sequence(seq_id, &prompt, true).unwrap();
        pool.append_slots(seq_id, prompt.len()).unwrap();
        pool.commit_prefix_blocks(seq_id, &prompt);
        pool.free_sequence(seq_id);
        prompts.push(prompt);
    }

    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    pool.radix.assert_invariants();

    // Prompt 0 was evicted from L1 long ago, but MUST be resident in L2 CPU HiCache!
    let evict_ops = pool.take_evict_ops();
    assert!(evict_ops.len() >= 8);
    assert!(pool.l2_cached_blocks() >= 8);
    assert_eq!(pool.match_prompt_prefix_blocks(&prompts[0]), 0); // L1 miss!

    let l2_peek = pool.peek_prefix_with_l2(&prompts[0]);
    assert_eq!(l2_peek.l1_blocks, 0);
    assert_eq!(l2_peek.l2_blocks, 2);
    assert_eq!(l2_peek.total_blocks(), 2);

    // Register seq 100 for Prompt 0 -> restores both blocks from L2 into L1 with exact prefetch ops!
    let (pm, prefetch_ops) = pool
        .register_sequence_with_l2(100, &prompts[0], usize::MAX)
        .unwrap();
    assert_eq!(pm.cached_blocks, 2);
    assert_eq!(pm.cached_tokens, 8);
    assert_eq!(prefetch_ops.len(), 2);
    assert_eq!(prefetch_ops[0].block_hash, l2_peek.hashes[0]);
    assert_eq!(prefetch_ops[1].block_hash, l2_peek.hashes[1]);
    // Prefetch ops are returned directly to caller without double-queueing into pending_prefetch_ops.
    assert!(pool.take_prefetch_ops().is_empty());
    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    pool.radix.assert_invariants();

    // Appending the remaining 2 uncached tail tokens succeeds with zero eviction deadlock.
    let tail_slots = pool.append_slots(100, 2).unwrap();
    assert_eq!(tail_slots.len(), 2);
    assert_eq!(pool.seq_len(100), 10);
    pool.free_sequence(100);
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    pool.radix.assert_invariants();

    // Prompt 0 is now hot in L1 again!
    assert_eq!(pool.match_prompt_prefix_blocks(&prompts[0]), 2);
    let digest = pool.radix_digest(16);
    assert!(digest.contains(&l2_peek.hashes[0]));
    assert!(digest.contains(&l2_peek.hashes[1]));
    // Earlier L2-only prompts are also visible in the L1+L2 digest!
    let p1_hashes = pool.compute_block_hashes(&prompts[1]);
    assert!(digest.contains(&p1_hashes[0]));
    assert!(pool.hicache_metrics().l2_prefetch_hits >= 2);
}

#[test]
fn hicache_hybrid_gdn_snapshot_eviction_and_bit_exact_restore() {
    let bpb = 2048usize;
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_hicache(16 * bpb, bpb);
    let mut hybrid = HybridPrefixCache::new_gdn(10, 4);

    // Prompt A (10 tokens -> blocks 0, 1 cached in L1 + GDN checkpoint at block 1).
    let prompt_a: Vec<i32> = (1..=10).collect();
    pool.register_sequence(1, &prompt_a, true).unwrap();
    pool.append_slots(1, prompt_a.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt_a);
    let hashes_a = pool.compute_block_hashes(&prompt_a);
    let gdn_slot_a = hybrid.alloc_checkpoint_slot().unwrap();
    let expected_gdn_bytes = vec![0x5Au8, 0xC3, 0x7E, 0x11, 0x42, 0x99, 0x01, 0xFF];
    hybrid.insert_checkpoint(hashes_a[1], 8, HybridStateKind::GdnSlot(gdn_slot_a));
    pool.free_sequence(1);

    // Fill L1 with unrelated 16-token Prompt B -> evicts Prompt A's blocks into L2!
    let prompt_b: Vec<i32> = (500..516).collect();
    pool.register_sequence(2, &prompt_b, true).unwrap();
    pool.append_slots(2, prompt_b.len()).unwrap();
    for ev_hash in pool.take_evicted_hashes() {
        if let Some(removed) = hybrid.invalidate_hash(ev_hash)
            && let HybridStateKind::GdnSlot(old_slot) = removed.state
        {
            assert!(pool.attach_evicted_gdn_snapshot(
                ev_hash,
                old_slot as usize,
                Some(expected_gdn_bytes.clone()),
            ));
        }
    }
    let evict_ops = pool.take_evict_ops();
    let gdn_evict = evict_ops
        .iter()
        .find(|op| op.block_hash == hashes_a[1])
        .unwrap();
    assert_eq!(gdn_evict.gdn_snapshot_slot, Some(gdn_slot_a as usize));
    assert_eq!(
        pool.hicache().unwrap().gdn_payload(hashes_a[1]),
        Some(expected_gdn_bytes.as_slice())
    );
    pool.free_sequence(2);

    // Prompt A' shares [1..=8] + new tail [40, 41, 42]: L1 miss, L2 hit with GDN snapshot!
    let mut prompt_a2: Vec<i32> = (1..=8).collect();
    prompt_a2.extend_from_slice(&[40, 41, 42]);
    let peek = pool.peek_prefix_with_l2(&prompt_a2);
    assert_eq!((peek.l1_blocks, peek.l2_blocks), (0, 2));
    assert!(pool.hicache().unwrap().has_gdn_snapshot(hashes_a[1]));

    let dst_gdn_slot = hybrid.alloc_checkpoint_slot().unwrap();
    let key = PrefixKey::from_tokens(&prompt_a2[..8], 4);
    let (pm, prefetch_ops) = pool
        .register_sequence_with_l2_key(3, &key, prompt_a2.len(), 2, |h| {
            (h == hashes_a[1]).then_some(dst_gdn_slot as usize)
        })
        .unwrap();
    assert_eq!((pm.cached_blocks, pm.cached_tokens), (2, 8));
    assert_eq!(prefetch_ops.len(), 2);
    assert_eq!(prefetch_ops[0].dst_gdn_snapshot_slot, None);
    assert_eq!(
        prefetch_ops[1].dst_gdn_snapshot_slot,
        Some(dst_gdn_slot as usize)
    );
    assert_eq!(
        pool.hicache().unwrap().gdn_payload(hashes_a[1]),
        Some(expected_gdn_bytes.as_slice())
    );
    hybrid.insert_checkpoint(hashes_a[1], 8, HybridStateKind::GdnSlot(dst_gdn_slot));
    assert_eq!(
        hybrid.get(hashes_a[1]).map(|e| &e.state),
        Some(&HybridStateKind::GdnSlot(dst_gdn_slot))
    );
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    pool.radix.assert_invariants();
}

#[test]
fn l2_in_flight_prefetch_pin_prevents_lru_eviction_and_clobbering_until_unpinned() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(2 * bpb, bpb);
    let op1 = l2.record_evict(0x11, 0, None, None).unwrap();
    let op2 = l2.record_evict(0x22, 1, None, None).unwrap();
    assert_eq!((op1.l2_slot_id, op2.l2_slot_id), (0, 1));

    // Pin BOTH entries via in-flight prefetch planning: LRU eviction must skip pinned entries
    // rather than clobbering their L2 slots before the GPU H2D DMA executes!
    let pf1 = l2.plan_prefetch(0x11, 10, None).unwrap();
    let pf2 = l2.plan_prefetch(0x22, 11, None).unwrap();
    assert_eq!(l2.in_flight_pins(0x11), 1);
    assert_eq!(l2.in_flight_pins(0x22), 1);

    assert!(
        l2.record_evict(0x33, 2, None, None).is_none(),
        "must not evict any L2 block while all resident L2 blocks have in_flight_pins > 0"
    );
    assert!(l2.contains(0x11) && l2.contains(0x22) && !l2.contains(0x33));

    // Unpin ONLY 0x11 -> inserting 0x33 must evict 0x11 (slot 0) and keep pinned 0x22 (slot 1)!
    l2.unpin_prefetch_ops(&[pf1]);
    assert_eq!(l2.in_flight_pins(0x11), 0);
    assert_eq!(l2.in_flight_pins(0x22), 1);
    let op3 = l2.record_evict(0x33, 2, None, None).unwrap();
    assert_eq!(op3.l2_slot_id, op1.l2_slot_id);
    assert!(!l2.contains(0x11));
    assert!(l2.contains(0x22));
    assert!(l2.contains(0x33));

    // Unpin 0x22 so it becomes evictable again.
    l2.unpin_prefetch_ops(&[pf2]);
    assert_eq!(l2.in_flight_pins(0x22), 0);
    let op4 = l2.record_evict(0x44, 3, None, None).unwrap();
    assert_eq!(op4.l2_slot_id, op2.l2_slot_id);
    assert!(!l2.contains(0x22));
    assert!(l2.contains(0x44));
}

#[test]
fn l2_re_evict_of_resident_block_skips_redundant_overwrite_and_preserves_gdn() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(4 * bpb, bpb);

    // 1. Initial evict of 0xAA WITH GDN snapshot slot 5.
    let op1 = l2.record_evict(0xAA, 0, Some(5), None).unwrap();
    assert_eq!(op1.l2_slot_id, 0);
    assert_eq!(op1.gdn_snapshot_slot, Some(5));
    assert!(l2.has_gdn_snapshot(0xAA));
    assert_eq!(l2.l2_evict_writes(), 1);

    // 2. Re-evict SAME immutable hash 0xAA WITHOUT a GDN slot -> must NOT emit an overwrite
    //    HiCacheEvictOp (which would delete the host GDN buffer!) and must preserve has_gdn.
    assert!(l2.record_evict(0xAA, 7, None, None).is_none());
    assert!(l2.has_gdn_snapshot(0xAA));
    assert_eq!(l2.gdn_snapshot_slot(0xAA), Some(5));
    assert_eq!(l2.l2_evict_writes(), 1);

    // 3. Initial evict of 0xBB WITHOUT GDN, followed by re-evict WITH GDN slot 9 ->
    //    must attach GDN and emit the evict op once, then skip further duplicates.
    let op_b1 = l2.record_evict(0xBB, 1, None, None).unwrap();
    assert!(!l2.has_gdn_snapshot(0xBB));
    let op_b2 = l2.record_evict(0xBB, 2, Some(9), None).unwrap();
    assert_eq!(op_b2.l2_slot_id, op_b1.l2_slot_id);
    assert_eq!(op_b2.gdn_snapshot_slot, Some(9));
    assert!(l2.has_gdn_snapshot(0xBB));
    assert!(l2.record_evict(0xBB, 3, Some(10), None).is_none());
}

#[test]
fn attach_evicted_gdn_emits_gdn_only_op_when_kv_already_resident_in_l2() {
    let bpb = 1024usize;
    let mut pool = PagedKvPool::new(2, 4, true);
    pool.enable_hicache(8 * bpb, bpb);

    // Seed block H into L1 then evict it into L2 WITHOUT GDN.
    let prompt_a: Vec<i32> = vec![1, 2, 3, 4, 5];
    pool.register_sequence(1, &prompt_a, true).unwrap();
    pool.append_slots(1, 5).unwrap();
    pool.commit_prefix_blocks(1, &prompt_a);
    let hash_a = pool.compute_block_hashes(&prompt_a)[0];
    pool.free_sequence(1);

    let prompt_b: Vec<i32> = vec![50, 51, 52, 53, 54, 55, 56, 57];
    pool.register_sequence(2, &prompt_b, true).unwrap();
    pool.append_slots(2, 8).unwrap();
    let _ = pool.take_evicted_hashes();
    let ev1 = pool.take_evict_ops();
    assert_eq!(ev1.len(), 1);
    assert_eq!(ev1[0].block_hash, hash_a);
    assert_eq!(ev1[0].gdn_snapshot_slot, None);
    let l2_slot = ev1[0].l2_slot_id;
    pool.free_sequence(2);

    // Later, H is in L2 without GDN; attaching a newly evicted GDN slot 12 when no KV evict
    // op is pending must emit a GDN-only HiCacheEvictOp (HICACHE_SKIP_KV_EVICT_L1_BLOCK).
    assert!(pool.attach_evicted_gdn_snapshot(hash_a, 12, None));
    let ev2 = pool.take_evict_ops();
    assert_eq!(ev2.len(), 1);
    assert_eq!(ev2[0].block_hash, hash_a);
    assert_eq!(ev2[0].l1_block_id, HICACHE_SKIP_KV_EVICT_L1_BLOCK);
    assert_eq!(ev2[0].l2_slot_id, l2_slot);
    assert_eq!(ev2[0].gdn_snapshot_slot, Some(12));

    // A second attach on the same hash (already GDN-backed in L2) must NOT emit a duplicate op.
    assert!(pool.attach_evicted_gdn_snapshot(hash_a, 13, None));
    assert!(pool.take_evict_ops().is_empty());
}

#[test]
fn hicache_dcp4_eviction_records_shard_and_prefetch_preserves_exact_parity() {
    let bpb = 1024usize;
    let mut pool = PagedKvPool::new(8, 4, true).with_dcp_size(4);
    pool.enable_hicache(32 * bpb, bpb);
    assert_eq!(pool.hicache().unwrap().dcp_size(), 4);

    // Seed 4 full blocks (shards 0, 1, 2, 3) into L1 RadixCache, then evict them all to L2.
    let prompt_a: Vec<i32> = (1..=17).collect();
    pool.register_sequence(1, &prompt_a, true).unwrap();
    pool.append_slots(1, prompt_a.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt_a);
    let hashes_a = pool.compute_block_hashes(&prompt_a[..16]);
    assert_eq!(hashes_a.len(), 4);
    pool.free_sequence(1);

    let prompt_b: Vec<i32> = (500..532).collect();
    pool.register_sequence(2, &prompt_b, true).unwrap();
    pool.append_slots(2, prompt_b.len()).unwrap();
    let evict_ops = pool.take_evict_ops();
    assert_eq!(evict_ops.len(), 4);
    let src_by_hash: HashMap<u64, usize> = evict_ops
        .iter()
        .map(|op| (op.block_hash, op.l1_block_id))
        .collect();
    for &h in &hashes_a {
        let src_id = src_by_hash[&h];
        assert_eq!(
            pool.hicache().unwrap().dcp_shard_of(h),
            Some((src_id % 4) as u8)
        );
    }
    pool.free_sequence(2);

    // Pin one block on shard 0 and one on shard 1 so free lists have uneven occupancy before
    // restoring Prompt A from L2; every prefetched block must keep exact `dst_l1 % 4 == src % 4`.
    let prompt_c: Vec<i32> = vec![900, 901, 902, 903, 904];
    pool.register_sequence(3, &prompt_c, true).unwrap();
    pool.append_slots(3, prompt_c.len()).unwrap();

    let (pm, prefetch_ops) = pool
        .register_sequence_with_l2(10, &prompt_a, usize::MAX)
        .unwrap();
    assert_eq!(pm.cached_blocks, 4);
    assert_eq!(pm.cached_tokens, 16);
    assert_eq!(prefetch_ops.len(), 4);
    for op in &prefetch_ops {
        let src_id = src_by_hash[&op.block_hash];
        assert_eq!(
            op.dst_l1_block_id % 4,
            src_id % 4,
            "DCP=4 prefetch shard mismatch for hash {:#x}: src={src_id}, dst={}",
            op.block_hash,
            op.dst_l1_block_id
        );
    }
    pool.free_sequence(10);
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 8);
    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    pool.radix.assert_invariants();

    // When DCP is disabled (`dcp_size <= 1`), `dcp_shard` is always recorded as 0.
    let mut l2_single = L2HostHiCache::new(4 * bpb, bpb);
    l2_single.record_evict(0x55, 7, None, None).unwrap();
    assert_eq!(l2_single.dcp_shard_of(0x55), Some(0));
}

#[test]
fn hicache_dcp4_prefetch_aborts_cleanly_when_required_shard_exhausted() {
    let bpb = 1024usize;
    let mut pool = PagedKvPool::new(8, 4, true).with_dcp_size(4);
    pool.enable_hicache(32 * bpb, bpb);

    // Seed Prompt A (4 blocks on shards 0, 1, 2, 3) and evict all 4 into L2.
    let prompt_a: Vec<i32> = (1..=17).collect();
    pool.register_sequence(1, &prompt_a, true).unwrap();
    pool.append_slots(1, prompt_a.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt_a);
    pool.free_sequence(1);

    let prompt_b: Vec<i32> = (500..532).collect();
    pool.register_sequence(2, &prompt_b, true).unwrap();
    pool.append_slots(2, prompt_b.len()).unwrap();
    let _ = pool.take_evict_ops();
    pool.free_sequence(2);

    // 1. Exhaust ONLY shard 0 (blocks 0 and 4) while shards 1, 2, 3 still have 6 free blocks.
    //    Prefetching block 0 (requires shard 0) must cleanly abort with 0 wrong-parity allocations.
    pool.register_sequence(3, &[800, 801, 802], false).unwrap();
    pool.append_slots(3, 3).unwrap();
    pool.register_sequence(4, &[810, 811, 812], false).unwrap();
    pool.append_slots(4, 3).unwrap();
    assert_eq!(pool.free_blocks(), 6);

    let (pm0, ops0) = pool
        .register_sequence_with_l2(10, &prompt_a, usize::MAX)
        .unwrap();
    assert_eq!(pm0.cached_blocks, 0);
    assert_eq!(pm0.cached_tokens, 0);
    assert!(ops0.is_empty());
    assert_eq!(pool.free_blocks(), 6);
    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    pool.free_sequence(10);
    pool.free_sequence(3);
    pool.free_sequence(4);

    // 2. Exhaust ONLY shard 1 while shard 0 is free: block 0 (shard 0) restores cleanly, then
    //    block 1 (shard 1) aborts cleanly without allocating a mismatched shard.
    let s1_a = pool.alloc_block_for_dcp_shard(1).unwrap();
    let s1_b = pool.alloc_block_for_dcp_shard(1).unwrap();
    assert_eq!((s1_a % 4, s1_b % 4), (1, 1));
    assert!(pool.alloc_block_for_dcp_shard(1).is_none());

    let (pm1, ops1) = pool
        .register_sequence_with_l2(11, &prompt_a, usize::MAX)
        .unwrap();
    assert_eq!(pm1.cached_blocks, 1);
    assert_eq!(pm1.cached_tokens, 4);
    assert_eq!(ops1.len(), 1);
    assert_eq!(ops1[0].dst_l1_block_id % 4, 0);
    pool.free_sequence(11);
    pool.release_block(s1_a as i32);
    pool.release_block(s1_b as i32);
    assert_eq!(pool.free_blocks(), 8);

    // 3. With block 0 resident in L1 RadixCache (shard 0) and shard 1 fully pinned,
    //    `alloc_block_for_dcp_shard(1)` returns `None` without evicting shard 0's RadixCache block.
    assert_eq!(pool.radix_cached_blocks(), 1);
    let p1_a = pool.alloc_block_for_dcp_shard(1).unwrap();
    let p1_b = pool.alloc_block_for_dcp_shard(1).unwrap();
    assert!(pool.alloc_block_for_dcp_shard(1).is_none());
    assert_eq!(pool.radix_cached_blocks(), 1);
    pool.release_block(p1_a as i32);
    pool.release_block(p1_b as i32);
    assert_eq!(pool.free_blocks(), 8);
    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    pool.radix.assert_invariants();
}

#[test]
fn state_slab_unit_eviction_spills_kv_and_host_state_atomically_to_l2() {
    let bpb = 1024usize;
    let mut pool = PagedKvPool::new(8, 4, true).with_l1_hot_blocks(1);
    pool.enable_state_unit_eviction();
    pool.enable_hicache(32 * bpb, bpb);
    pool.set_hicache_max_gdn_snapshots(2);

    let p1 = vec![10, 11, 12, 13, 14, 15, 16, 17, 18];
    let _ = pool.register_sequence(1, &p1, true).unwrap();
    pool.append_slots(1, p1.len()).unwrap();
    pool.commit_prefix_blocks(1, &p1);
    let hashes1 = pool.peek_prefix_hashes(&p1);
    assert_eq!(hashes1.len(), 2);
    assert!(pool.attach_state_anchor(hashes1[1]));
    pool.free_sequence(1);

    // Spill from Premix HostStateSlab slot 7 into L2HostHiCache (#2086).
    let reclaimed = pool.reclaim_unit_evicted_state(
        hashes1[1],
        &crate::HybridStateKind::HostStateSlot(7),
        true,
    );
    assert_eq!(reclaimed, 2);
    assert_eq!(pool.l2_cached_blocks(), 2);
    assert!(pool.hicache().unwrap().has_gdn_snapshot(hashes1[1]));
    let evict_ops = pool.take_evict_ops();
    // Workers synchronize the tier before saving. Even the last evicted block
    // must still read the host page, not the GPU slot with the same number.
    assert!(
        evict_ops
            .iter()
            .any(|op| op.l1_block_id >= 1 && op.l1_block_id < 8)
    );
    assert!(pool.has_active_overflow());
    let anchor_op = evict_ops
        .iter()
        .find(|op| op.block_hash == hashes1[1])
        .expect("anchor block must emit HiCacheEvictOp");
    assert_eq!(anchor_op.gdn_snapshot_slot, None);
    assert_eq!(anchor_op.src_state_slab_slot, Some(7));
    pool.register_sequence(2, &[1], true).unwrap();
    pool.free_sequence(2);
    assert!(!pool.has_active_overflow());

    // Verify bounded snapshot cap stays strictly <= 2 as additional snapshots arrive.
    let mut l2 = L2HostHiCache::new(16 * bpb, bpb);
    l2.set_max_gdn_snapshots(2);
    for h in [0xA1u64, 0xA2, 0xA3] {
        let _ = l2.record_evict(h, 0, Some(1), None);
    }
    assert_eq!(l2.gdn_snapshot_count(), 2);
    assert!(!l2.has_gdn_snapshot(0xA1));
    assert!(l2.has_gdn_snapshot(0xA2));
    assert!(l2.has_gdn_snapshot(0xA3));
}

#[test]
fn enforce_gdn_snapshot_cap_emits_explicit_drop_op_and_skips_pinned_entries() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(16 * bpb, bpb);
    l2.set_max_gdn_snapshots(2);

    let op1 = l2.record_evict(0xD1, 0, Some(1), None).unwrap();
    let op2 = l2.record_evict(0xD2, 1, Some(2), None).unwrap();
    // Pin oldest snapshot 0xD1 so cap enforcement MUST skip 0xD1 and drop 0xD2 instead!
    let pf1 = l2.plan_prefetch(0xD1, 5, Some(9)).unwrap();
    let _op3 = l2.record_evict(0xD3, 2, Some(3), None).unwrap();

    assert!(l2.has_gdn_snapshot(0xD1));
    assert!(!l2.has_gdn_snapshot(0xD2));
    assert!(l2.has_gdn_snapshot(0xD3));

    let drops = l2.take_pending_gdn_drops();
    assert_eq!(drops.len(), 1);
    assert_eq!(drops[0].block_hash, 0xD2);
    assert_eq!(drops[0].l1_block_id, HICACHE_DROP_GDN_ONLY_L1_BLOCK);
    assert_eq!(drops[0].l2_slot_id, op2.l2_slot_id);
    assert_ne!(drops[0].l2_slot_id, op1.l2_slot_id);
    l2.unpin_prefetch_ops(&[pf1]);
}

#[test]
fn atomic_l2_restore_rolls_back_partial_alloc_with_zero_orphans_or_dangling_prefetches() {
    let bpb = 1024usize;
    // L1 has 4 blocks (block_size=4). Seed 3 blocks into L2.
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_hicache(16 * bpb, bpb);

    let prompt_a: Vec<i32> = (1..=13).collect(); // 3 full blocks
    pool.register_sequence(1, &prompt_a, true).unwrap();
    pool.append_slots(1, prompt_a.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt_a);
    let hashes_a = pool.compute_block_hashes(&prompt_a);
    assert_eq!(hashes_a.len(), 3);
    pool.free_sequence(1);

    // Evict all 3 blocks into L2 using Prompt B.
    let prompt_b: Vec<i32> = (500..516).collect();
    pool.register_sequence(2, &prompt_b, true).unwrap();
    pool.append_slots(2, prompt_b.len()).unwrap();
    let _ = pool.take_evict_ops();
    pool.free_sequence(2);
    assert_eq!(pool.l2_cached_blocks(), 3);

    // Hold 2 L1 blocks with active seq 3, leaving only 2 free blocks (< 3 needed + 1 tail).
    pool.register_sequence(3, &[900, 901, 902, 903, 904], false)
        .unwrap();
    pool.append_slots(3, 5).unwrap();
    assert_eq!(pool.free_blocks(), 2);

    let key_a = PrefixKey::from_tokens(&prompt_a[..12], 4);
    let (pm, prefetch_ops) = pool
        .register_sequence_with_l2_key_atomic_for_lora(
            10,
            &key_a,
            prompt_a.len(),
            3,
            0,
            true,
            |_| None,
        )
        .unwrap();
    // Atomic rollback MUST leave 0 cached blocks, 0 prefetch ops, 0 Radix entries, and 0 L2 pins!
    assert_eq!(pm.cached_blocks, 0);
    assert!(prefetch_ops.is_empty());
    assert_eq!(pool.radix_cached_blocks(), 0);
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(pool.free_blocks(), scan_free_blocks(&pool));
    for &h in &hashes_a {
        assert_eq!(pool.hicache().unwrap().in_flight_pins(h), 0);
    }
    pool.free_sequence(10);
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 4);
    pool.radix.assert_invariants();
}

#[test]
fn a_displaced_pending_snapshot_does_not_reclaim_a_busy_buffer() {
    let mut pool = PagedKvPool::new(2, 4, true);
    pool.enable_hicache(2 * 1024, 1024);
    pool.set_hicache_max_gdn_snapshots(1);
    let l2 = pool.hicache_mut().unwrap();
    l2.record_evict(1, 0, None, None).unwrap();
    l2.record_evict(2, 1, None, None).unwrap();
    assert!(pool.attach_evicted_gdn_snapshot(1, 7, None));
    assert!(pool.attach_evicted_gdn_snapshot(2, 8, None));
    let ops = pool.take_evict_ops();
    assert_eq!(ops.len(), 2);
    assert_eq!(ops[0].l1_block_id, HICACHE_DROP_GDN_ONLY_L1_BLOCK);
    assert_eq!(ops[1].gdn_snapshot_slot, Some(8));
    let l2 = pool.hicache_mut().unwrap();
    assert!(l2.plan_prefetch(1, 0, Some(9)).is_none());
    let read = l2.plan_prefetch(2, 0, Some(9)).unwrap();
    assert!(!l2.attach_gdn_snapshot(1, 7, None));
    l2.unpin_prefetch_ops(&[read]);
    assert!(l2.attach_gdn_snapshot(1, 7, None));
}

#[test]
fn requeued_drop_cannot_consume_a_new_checkpoint() {
    let mut pool = PagedKvPool::new(2, 4, true);
    pool.enable_hicache(2048, 1024);
    pool.set_hicache_max_gdn_snapshots(1);
    let l2 = pool.hicache_mut().unwrap();
    l2.record_evict(1, 0, None, None).unwrap();
    l2.record_evict(2, 1, None, None).unwrap();
    assert!(pool.attach_evicted_gdn_snapshot(1, 7, None));
    pool.take_evict_ops();
    assert!(pool.attach_evicted_state_slab_snapshot(2, 0));
    let ops = pool.take_evict_ops();
    pool.requeue_evict_ops(&ops);
    assert!(pool.attach_evicted_gdn_snapshot(1, 8, None));
    let ops = pool.take_evict_ops();
    let save = ops.last().unwrap();
    assert_eq!(save.l1_block_id, HICACHE_SKIP_KV_EVICT_L1_BLOCK);
    assert_eq!(save.gdn_snapshot_slot, Some(8));
    assert_eq!(save.block_hash, 1);
}

#[test]
fn a_reused_slot_keeps_the_last_host_checkpoint() {
    let mut pool = PagedKvPool::new(2, 4, true);
    pool.enable_hicache(1024, 1024);
    pool.set_hicache_max_gdn_snapshots(1);
    for hash in 1..=4 {
        let op = pool
            .hicache_mut()
            .unwrap()
            .record_evict(hash, 0, None, None)
            .unwrap();
        pool.requeue_evict_ops(&[op]);
        assert!(pool.attach_evicted_state_slab_snapshot(hash, hash as usize));
    }
    let ops = pool.take_evict_ops();
    let (save, drops) = ops.split_last().unwrap();
    assert!(
        drops
            .iter()
            .all(|op| op.l1_block_id == HICACHE_DROP_GDN_ONLY_L1_BLOCK)
    );
    assert_eq!(save.src_state_slab_slot, Some(4));
    assert_eq!(save.block_hash, 4);
    let l2 = pool.hicache_mut().unwrap();
    assert_eq!(l2.gdn_snapshot_order.len(), 1);
    assert_eq!(l2.plan_prefetch(4, 1, Some(1)).unwrap().l2_slot_id, 0);
}

#[test]
fn striped_pool_exhaustion_respects_pins_and_owner() {
    let mut l = L2HostHiCache::new(4 * 64, 64).with_dcp_size(2);
    l.enable_stripes(1, 4);
    l.set_max_gdn_snapshots(2);
    for i in 0..2 {
        let op = l
            .record_evict(i, i as usize, Some(i as usize), None)
            .unwrap();
        assert_eq!(op.l2_slot_id, i as usize);
    }
    l.pin_hashes(&[0]);
    assert!(l.record_evict(2, 2, None, None).is_none());
    assert_eq!(l.slot_of(1), Some(1));
    l.unpin_hashes(&[0]);
    assert_eq!(l.record_evict(2, 2, None, None).unwrap().l2_slot_id, 0);
    // The discarded checkpoint freed one segment for more striped pages.
    assert_eq!(l.record_evict(3, 3, None, None).unwrap().l2_slot_id, 3);
    assert_eq!(l.slot_of(1), Some(1));
}

#[test]
fn striped_eviction_preserves_other_owners_order_even_at_the_byte_limit() {
    let mut l = L2HostHiCache::new(4 * 64, 64).with_dcp_size(2);
    l.enable_stripes(1, 4);
    for i in (0..4).rev() {
        l.record_evict(i, i as usize, None, None).unwrap();
    }
    for i in 4..=5 {
        l.record_evict(i, i as usize, None, None).unwrap();
        assert_eq!(l.l2_blocks_stored(), 4);
    }
    assert!(l.contains(0) && l.contains(1));
    assert!(!l.contains(2) && !l.contains(3));
}

#[test]
fn pinned_owner_does_not_spend_a_checkpoint_on_a_partial_chain() {
    for source in ["unit", "host", "gpu", "split"] {
        for pinned in [true, false] {
            let mut pool = PagedKvPool::new(8, 4, true).with_dcp_size(2);
            pool.enable_state_unit_eviction();
            pool.enable_hicache(4 * 64, 64);
            pool.set_hicache_max_gdn_snapshots(1);
            let p = [10, 11, 12, 13, 14, 15, 16, 17, 18];
            pool.register_sequence(1, &p, true).unwrap();
            pool.append_slots(1, p.len()).unwrap();
            pool.commit_prefix_blocks(1, &p);
            let h = pool.peek_prefix_hashes(&p);
            assert!(pool.attach_state_anchor(h[1]));
            pool.free_sequence(1);
            if source == "split" {
                pool.radix.match_and_pin(&h, 1);
                pool.radix.unpin_hash(h[0]);
            }
            let l = pool.hicache_mut().unwrap();
            l.enable_stripes(2, 3);
            l.record_evict(1, 1, Some(1), None).unwrap();
            l.record_evict(2, 2, None, None).unwrap();
            l.record_evict(3, 4, None, None).unwrap();
            if pinned {
                l.pin_hashes(&[2, 3]);
            }
            let state = HybridStateKind::HostStateSlot(2);
            if source == "unit" {
                assert_eq!(pool.reclaim_unit_evicted_state(h[1], &state, true), 2);
            } else {
                // Drain both DCP owners evenly. Repeated even requests would
                // evict the prefix while odd blocks were still free.
                for logical in 0..pool.free_unhashed_count {
                    pool.alloc_block_for_logical(logical).unwrap();
                }
                assert_eq!(pool.free_unhashed_count, 0);
                assert!(pool.take_evicted_hashes().is_empty());
                // Only this even allocation pops the odd tip and even parent.
                pool.alloc_block_for_logical(0).unwrap();
                assert_eq!(pool.take_evicted_hashes(), [h[1], h[0]]);
                if source == "host" {
                    assert_eq!(pool.reclaim_unit_evicted_state(h[1], &state, true), 0);
                } else {
                    pool.attach_evicted_gdn_snapshot(h[1], 2, None);
                }
            }
            let l = pool.hicache().unwrap();
            assert!(l.contains(h[1]));
            assert_eq!(l.contains(h[0]), !pinned);
            assert_eq!(l.has_gdn_snapshot(1), pinned);
            assert_eq!(l.has_gdn_snapshot(h[1]), !pinned);
        }
    }
}

#[test]
fn broken_spill_does_not_veto_an_unrelated_leaf_or_the_next_dispatch() {
    let mut l = L2HostHiCache::new(4 * 64, 64).with_dcp_size(2);
    l.enable_stripes(2, 3);
    l.record_evict(1, 1, None, None).unwrap();
    l.record_evict(3, 3, None, None).unwrap();
    l.note_leaf_pop(1, Some(0), true);
    l.note_leaf_pop(3, Some(2), true);
    l.note_leaf_pop(2, None, false);
    assert!(l.attach_gdn_snapshot(1, 1, None));
    assert!(!l.attach_gdn_snapshot(3, 3, None));
    l.take_pending_gdn_drops();
    l.record_evict(2, 2, None, None).unwrap();
    assert!(l.attach_gdn_snapshot(3, 3, None));
}
