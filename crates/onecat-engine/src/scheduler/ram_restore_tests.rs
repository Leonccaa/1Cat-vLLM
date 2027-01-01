// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

#[test]
fn making_room_for_an_attached_restore_keeps_the_whole_candidate() {
    for spill in [false, true] {
        restore_with_full_history(spill);
    }
}

fn restore_with_full_history(spill: bool) {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(3, 1)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let budget = s.kv_pool.stripe_history(1, 4).unwrap();
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    let victim = if spill {
        let x = [17; 16];
        let pool = &mut s.kv_pool;
        pool.register_sequence(2, &x, true).unwrap();
        pool.append_slots(2, x.len()).unwrap();
        pool.commit_prefix_blocks(2, &x);
        let (_, h) = pool.sequence_last_block_hash(2).unwrap();
        assert!(pool.attach_state_anchor(h));
        pool.free_sequence(2);
        h
    } else {
        10
    };
    st.record_demote(victim, 16, 16, false, 1, &[], &[]);
    let prompt: Vec<i32> = (100..133).collect();
    let hashes = s.kv_pool.compute_block_hashes(&prompt);
    let l2 = s.kv_pool.hicache_mut().unwrap();
    // Leaf first: B has its state in stripe 0, A is alone in stripe 1.
    l2.record_evict(9, 0, None, None).unwrap();
    l2.record_evict(hashes[1], 1, Some(2), None).unwrap();
    assert_eq!(
        l2.record_evict(hashes[0], 2, None, None)
            .unwrap()
            .l2_slot_id,
        2
    );
    assert!(l2.touch(9)); // A would be the oldest row on the spilling owner.
    let l1 = s.hybrid_cache.as_mut().unwrap();
    let slot = l1.alloc_checkpoint_slot().unwrap();
    l1.insert_checkpoint(11, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    let result = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(result.cached_tokens, 32);
    assert_eq!(s.pending_hicache_prefetch.len(), 2);
    assert_eq!(
        s.pending_hicache_prefetch[1].dst_gdn_snapshot_slot,
        Some(slot as usize)
    );
}

#[test]
fn restore_keeps_the_resident_parent_during_demotion() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(3, 1)
        .with_hicache(2 * 64, 64)
        .with_l2_state_cache(1);
    let budget = s.kv_pool.stripe_history(1, 3).unwrap();
    let prompt: Vec<i32> = (100..149).collect();
    let hashes = s.kv_pool.compute_block_hashes(&prompt);
    let pool = &mut s.kv_pool;
    let a = &prompt[..16];
    pool.register_sequence(2, a, true).unwrap();
    pool.append_slots(2, a.len()).unwrap();
    pool.commit_prefix_blocks(2, a);
    assert!(pool.attach_state_anchor(hashes[0]));
    pool.free_sequence(2);
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    st.record_demote(hashes[0], 16, 16, false, 0, &[], &[]);
    let l2 = pool.hicache_mut().unwrap();
    l2.record_evict(hashes[1], 1, None, None).unwrap();
    l2.record_evict(hashes[2], 2, Some(2), None).unwrap();
    let l1 = s.hybrid_cache.as_mut().unwrap();
    let slot = l1.alloc_checkpoint_slot().unwrap();
    l1.insert_checkpoint(11, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    let plan = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(plan.cached_tokens, 48);
    assert_eq!(s.pending_hicache_prefetch.len(), 2);
}

#[test]
fn restore_from_attached_snapshot_reestablishes_the_mirror() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(3, 2)
        .with_hicache(2 * 64, 64)
        .with_l2_state_cache(1);
    let budget = s.kv_pool.stripe_history(1, 3).unwrap();
    let p = [44; 17];
    let h = s.kv_pool.compute_block_hashes(&p)[0];
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    st.record_demote(h, 16, 16, false, 0, &[], &[]);
    s.kv_pool
        .hicache_mut()
        .unwrap()
        .record_evict(h, 0, Some(1), None)
        .unwrap();
    let plan = s.register_admitted_prefix(1, &p, &[], 0).unwrap();
    assert_eq!(plan.cached_tokens, 16);
    let st = s.l2_state_cache.as_mut().unwrap();
    assert!(st.get(h).unwrap().mirrored_in_l1);
    let (_, detach) = st.record_demote(99, 16, 16, false, 1, &[], &[]);
    assert!(detach.is_none());
}

#[test]
fn failed_restore_can_still_reuse_the_parent() {
    let kv = PagedKvPool::new(16, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 12, 16, 64, 128, true, 5, 0, vec![999])
        .with_mtp_prefix_next(true)
        .with_hybrid_prefix_cache(16, 2)
        .with_hicache(2 * 64, 64)
        .with_l2_state_cache(1);
    let budget = s.kv_pool.stripe_history(1, 3).unwrap();
    let prompt: Vec<i32> = (100..133).collect();
    let hashes = s.admission_prefix_key(&prompt, &[], 0, 2);
    let a = hashes.as_slice()[0];
    let b = hashes.as_slice()[1];
    let p = &mut s.kv_pool;
    p.register_sequence(20, &[], false).unwrap();
    p.append_slots(20, 16).unwrap();
    p.commit_prefix_keys(20, &[a]);
    assert!(p.attach_state_anchor(a));
    p.free_sequence(20);
    // Eight requests share one first page and hold all eight odd pages.
    for id in 10..18 {
        let tokens = [17; 32];
        p.register_sequence(id, &tokens, true).unwrap();
        p.append_slots(id, if id == 10 { 32 } else { 16 }).unwrap();
        if id == 10 {
            p.commit_prefix_blocks(id, &tokens[..16]);
        }
        assert_eq!(p.block_table(id).unwrap()[1] % 2, 1);
    }
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    st.record_demote(b, 32, 32, false, 0, &[], &[]);
    p.hicache_mut()
        .unwrap()
        .record_evict(b, 1, None, None)
        .unwrap();
    let l1 = s.hybrid_cache.as_mut().unwrap();
    for h in [a, 11] {
        let slot = l1.alloc_checkpoint_slot().unwrap();
        l1.insert_checkpoint(h, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    }
    let first = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(first.cached_tokens, 0);
    let next = s
        .register_admitted_prefix(2, &prompt[..17], &[], 0)
        .unwrap();
    assert_eq!(next.cached_tokens, 16);
    assert_eq!(s.pending_hicache_prefetch.len(), 1);
}

#[test]
fn stale_private_state_does_not_cost_a_history_parent() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 5, 0, vec![999])
        .with_mtp_prefix_next(true)
        .with_hybrid_prefix_cache(3, 2)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let prompt: Vec<_> = (100..133).collect();
    let hashes = s.admission_prefix_key(&prompt, &[], 0, 2);
    let [a, b] = hashes.as_slice()[..2] else {
        unreachable!()
    };
    let p = &mut s.kv_pool;
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(p.stripe_history(1, 4).unwrap());
    st.record_demote(9, 16, 16, false, 0, &[], &[]);
    let l = p.hicache_mut().unwrap();
    l.record_evict(9, 0, None, None).unwrap();
    l.record_evict(b, 1, Some(2), None).unwrap();
    l.record_evict(a, 2, None, None).unwrap();
    l.record_evict(10, 0, None, None).unwrap();
    assert!(!l.contains(9));
    p.prepare_private_segment(st, 11, &[], &[]);
    let (op, _) = st.record_demote(11, 16, 16, false, 1, &[], &[]);
    let result = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(result.cached_tokens, 32);
    assert_eq!(s.pending_hicache_prefetch.len(), 2);
    assert_eq!(op.unwrap().l2_state_slot, 0);
    assert!(s.kv_pool.take_evict_ops().is_empty());
}

#[test]
fn state_only_eviction_uses_pressure_before_dispatch_clears_it() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 5, 0, vec![999])
        .with_hybrid_prefix_cache(3, 2)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let p = &mut s.kv_pool;
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(p.stripe_history(1, 4).unwrap());
    st.record_demote(9, 16, 16, false, 0, &[], &[]);
    st.record_demote(10, 16, 16, false, 1, &[], &[]);
    // A unit eviction displaced hash 10 on the even shard. No radix pops.
    let l = p.hicache_mut().unwrap();
    l.record_evict(10, 0, None, None).unwrap();
    l.record_evict(9, 2, None, None).unwrap();
    assert!(!l.contains(10));
    let ops = s.take_hicache_evict_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].l1_block_id, onecat_kv::hicache::DROP_PRIVATE_SEGMENT);
    assert_eq!(ops[0].l2_slot_id, 1);
    let l = s.kv_pool.hicache_mut().unwrap();
    l.record_evict(11, 4, None, None).unwrap();
    assert!(l.contains(9));
}

#[test]
fn replacing_a_superseded_turn_keeps_another_sessions_only_checkpoint() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 5, 0, vec![999])
        .with_hybrid_prefix_cache(3, 1)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let p = &mut s.kv_pool;
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(p.stripe_history(1, 4).unwrap());
    st.record_demote(11, 16, 16, false, 0, &[], &[]);
    st.outdate(11);
    let l = p.hicache_mut().unwrap();
    l.record_evict(10, 0, Some(2), None).unwrap();
    for id in 1..4 {
        l.record_evict(10 + id, id as usize, None, None).unwrap();
    }
    let l1 = s.hybrid_cache.as_mut().unwrap();
    let slot = l1.alloc_checkpoint_slot().unwrap();
    l1.insert_checkpoint(14, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    l1.alloc_checkpoint_slot().unwrap();
    s.sync_state_unit_evictions(true);
    assert_eq!(s.pending_state_l2_demotes.len(), 1);
    let l = s.kv_pool.hicache().unwrap();
    assert!(l.has_gdn_snapshot(10));
    assert!(!l.has_gdn_snapshot(11));
}
