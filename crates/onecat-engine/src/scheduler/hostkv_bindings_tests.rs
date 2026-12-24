// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use onecat_hostkv::prefix::{Budget, SaveKind};
use onecat_kv::{PrefixKey, hostkv_reserve::append_blocks_on_owners};

fn history(dcp: usize, pages_per_owner: usize) -> History {
    History::new(
        2 * dcp,
        Budget {
            pages_per_owner,
            index_bytes: 1,
            state_bytes: 1,
            prefix_bytes: 16,
        },
    )
    .unwrap()
}

fn allocate(pool: &mut PagedKvPool, seq: u64, tokens: usize) -> Vec<i32> {
    pool.register_sequence(seq, &[], false).unwrap();
    pool.append_slots(seq, tokens).unwrap();
    pool.block_table(seq).unwrap().to_vec()
}

#[test]
fn rollback_keeps_the_tail_generation_and_refreshes_same_number_reallocation() {
    for dcp in [1, 2] {
        let mut pool = PagedKvPool::new(2, 16, false).with_dcp_size(dcp);
        let mut history = history(dcp, 2 / dcp);
        let mut bindings = HostKvBindings::new(&mut pool, true);
        let blocks = allocate(&mut pool, 1, 14);
        bindings.sync(&mut pool, &mut history).unwrap();
        let first = bindings.take(false)[0];
        assert_eq!(first.block, blocks[0]);
        pool.append_slots(1, 6).unwrap();
        bindings.sync(&mut pool, &mut history).unwrap();
        let rejected = bindings.take(false)[0];
        assert_eq!(pool.rollback_seq_len(1, 15), 1);
        bindings.trim(&pool, 1, 15);
        pool.append_slots(1, 6).unwrap();
        assert_eq!(pool.block_table(1).unwrap(), &[first.block, rejected.block]);
        bindings.sync(&mut pool, &mut history).unwrap();
        let main = bindings.take(false);
        let lane = bindings.take(true);
        assert_eq!(main.len(), 2);
        assert_eq!(main[0], HostKvBinding { page: -15, ..first });
        let main = &main[1..];
        assert_eq!(lane, [first, main[0]]);
        assert_eq!(main[0].block, rejected.block);
        assert!(main[0].generation > rejected.generation);
        assert_eq!(
            main[0].generation,
            pool.block_generation(rejected.block as usize)
        );
        assert_eq!(history.occupied_pages(), 2);
        assert!(pool.drain_dirty_generations().is_empty());
    }
}

#[test]
fn rollback_inside_a_block_is_main_only_and_never_trims_its_next_owner() {
    let mut pool = PagedKvPool::new(1, 16, false);
    let mut history = history(1, 1);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    allocate(&mut pool, 1, 16);
    bindings.sync(&mut pool, &mut history).unwrap();
    let first = bindings.take(false)[0];
    assert_eq!(bindings.take(true), [first]);
    assert_eq!(pool.rollback_seq_len(1, 15), 0);
    bindings.trim(&pool, 1, 15);
    assert_eq!(bindings.take(false), [HostKvBinding { page: -15, ..first }]);
    assert!(bindings.take(true).is_empty());
    bindings.trim(&pool, 1, 15);
    pool.free_sequence(1);
    allocate(&mut pool, 2, 16);
    bindings.sync(&mut pool, &mut history).unwrap();
    let next = bindings.take(false);
    assert_eq!(next.len(), 1);
    assert!(next[0].generation > first.generation && next[0].page >= 0);
    assert_eq!(next, bindings.take(true));
}

fn unbound(block: i32) -> HostKvBinding {
    HostKvBinding {
        block,
        page: 0,
        generation: 0,
    }
}

#[test]
fn a_rejected_block_is_unbound_even_if_nothing_reuses_its_number() {
    for (dcp, first_lane) in [(1, false), (1, true), (2, false), (2, true)] {
        let mut pool = PagedKvPool::new(4, 16, false).with_dcp_size(dcp);
        let mut history = history(dcp, 4 / dcp);
        let mut bindings = HostKvBindings::new(&mut pool, true);
        let kept = allocate(&mut pool, 1, 14)[0];
        // Verify positions 14..20. Another decoder owns the other two blocks.
        pool.append_slots(1, 6).unwrap();
        let rejected = pool.block_table(1).unwrap()[1];
        let other = allocate(&mut pool, 2, 32);
        bindings.sync(&mut pool, &mut history).unwrap();
        let old = bindings.take(false);
        assert_eq!(bindings.take(true), old);

        // One token is accepted and the decoder finishes. Its blocks now head the free
        // list, so a long Lane prompt reserves them and leaves the rejected one idle.
        assert_eq!(pool.rollback_seq_len(1, 15), 1);
        bindings.trim(&pool, 1, 15);
        pool.free_sequence(2);
        let lane = allocate(&mut pool, 3, 32);
        assert!(lane.iter().all(|id| other.contains(id)));
        bindings.sync(&mut pool, &mut history).unwrap();
        assert_eq!(history.occupied_pages(), 3);
        for path in [first_lane, !first_lane] {
            let updates = bindings.take(path);
            assert_eq!(updates.len(), if path { 3 } else { 4 });
            assert!(updates.contains(&unbound(rejected)));
            let tail = updates.iter().find(|u| u.block == kept);
            assert_eq!(tail.map(|u| u.page), (!path).then_some(-15));
        }

        // The next round takes the same number again under a new generation.
        pool.append_slots(1, 6).unwrap();
        assert_eq!(pool.block_table(1).unwrap(), [kept, rejected]);
        bindings.sync(&mut pool, &mut history).unwrap();
        let main = bindings.take(false);
        assert_eq!(bindings.take(true), main);
        assert_eq!((main.len(), main[0].block), (1, rejected));
        assert!(old.iter().all(|u| u.generation < main[0].generation));
    }
}

#[test]
fn a_finished_request_unbinds_its_private_blocks_but_not_its_cached_prefix() {
    let mut pool = PagedKvPool::new(4, 16, true);
    let mut history = history(1, 4);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    let key = PrefixKey::from_tokens(&[7; 32], 16);
    // Verify positions 42..48, accept one token and stop there.
    let blocks = allocate(&mut pool, 1, 42);
    pool.append_slots(1, 6).unwrap();
    pool.commit_prefix_keys(1, key.as_slice());
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(bindings.take(false).len(), 3);
    bindings.take(true);
    assert_eq!(pool.rollback_seq_len(1, 43), 0);
    pool.free_sequence(1);
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(bindings.take(false), [unbound(blocks[2])]);
    assert_eq!(bindings.take(true), [unbound(blocks[2])]);
    assert_eq!(history.occupied_pages(), 2);
    // Taking the cached blocks again needs no update, and the idle one is not revisited.
    let hit = pool.register_prefix_unmetered(2, &key, 2, 0).unwrap();
    assert_eq!(hit.cached_blocks, 2);
    assert!(pool.new_allocations().is_empty());
}

#[test]
fn rejections_cost_no_update_beyond_the_reallocation_that_follows() {
    for lane_between in [false, true] {
        let mut pool = PagedKvPool::new(16, 16, false);
        let mut history = history(1, 16);
        let mut bindings = HostKvBindings::new(&mut pool, true);
        allocate(&mut pool, 1, 1);
        let (mut allocated, mut rebound) = (1, 0);
        for len in 1..=160 {
            // Verify six rows and accept one.
            let held = pool.block_table(1).unwrap().len();
            pool.append_slots(1, 6).unwrap();
            allocated += pool.block_table(1).unwrap().len() - held;
            bindings.sync(&mut pool, &mut history).unwrap();
            let main = bindings.take(false);
            assert!(main.iter().all(|u| u.generation != 0));
            rebound += main.iter().filter(|u| u.page >= 0).count();
            pool.rollback_seq_len(1, len + 1);
            bindings.trim(&pool, 1, len + 1);
            if lane_between {
                // A Lane chunk overlaps. It may see the block idle, Main only the result.
                bindings.sync(&mut pool, &mut history).unwrap();
                assert!(bindings.take(true).len() <= 2);
                let live = pool.block_table(1).unwrap().len();
                assert_eq!(history.occupied_pages(), live);
            }
        }
        assert_eq!(rebound, allocated);

        // Leaving takes one update per block that was still bound, once.
        let bound = history.occupied_pages();
        pool.free_sequence(1);
        bindings.sync(&mut pool, &mut history).unwrap();
        assert_eq!(history.occupied_pages(), 0);
        let last = bindings.take(false);
        assert_eq!(last.len(), bound);
        assert!(last.iter().all(|u| u.generation == 0));
        bindings.sync(&mut pool, &mut history).unwrap();
        assert!(bindings.take(false).is_empty());
    }
}

#[test]
fn zero_chunk_ttft_handoff_keeps_both_views_current() {
    for first_lane in [false, true] {
        let mut pool = PagedKvPool::new(132, 16, false).with_dcp_size(2);
        let mut history = history(2, 66);
        let mut bindings = HostKvBindings::new(&mut pool, true);
        let former = allocate(&mut pool, 1, 2049);
        bindings.sync(&mut pool, &mut history).unwrap();
        let old_main = bindings.take(false);
        bindings.take(true);
        pool.free_sequence(1);
        // Reserve the entire Lane span and transfer it with zero completed chunks.
        let handed_off = allocate(&mut pool, 2, 2049);
        bindings.sync(&mut pool, &mut history).unwrap();
        let first = bindings.take(first_lane);
        assert_eq!(first.len(), handed_off.len());
        assert_eq!(bindings.take(!first_lane), first);
        let mut reused = 0;
        for update in first {
            let id = update.block as usize;
            assert_eq!(update.generation, pool.block_generation(id));
            assert_eq!(update.page, bindings.pages()[id]);
            if let Some(index) = former.iter().position(|&block| block == update.block) {
                assert_ne!(update.generation, old_main[index].generation);
                reused += 1;
            }
        }
        assert!(reused > 0);
        assert!(bindings.take(false).is_empty());
        assert!(bindings.take(true).is_empty());
    }
}

#[test]
fn restore_uses_the_saved_owner_local_page_in_a_never_bound_block_and_a_new_generation() {
    let mut pool = PagedKvPool::new(2, 16, true).with_dcp_size(2);
    let mut history = history(2, 1);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    let source = Page {
        owner: 1,
        local: history.bind_fresh(1).unwrap(),
    };
    let key = PrefixKey::from_tokens(&[12; 16], 16);
    let mut previous_generation = 0;
    for seq in 1..=2 {
        pool.register_prefix_unmetered(seq, &key, 0, 0).unwrap();
        append_blocks_on_owners(&mut pool, seq, &[source.owner]).unwrap();
        let block = pool.block_table(seq).unwrap()[0];
        assert_eq!(block, 1);
        assert_eq!(
            bindings.pages()[1],
            if seq == 1 { -1 } else { source.local }
        );
        let wrong_owner = Page { owner: 0, ..source };
        assert!(
            bindings
                .restore(&pool, &mut history, block, wrong_owner)
                .is_err()
        );
        bindings
            .restore(&pool, &mut history, block, source)
            .unwrap();
        // Owner one has no spare RAM page, so sync cannot allocate a fresh page here.
        bindings.sync(&mut pool, &mut history).unwrap();
        let main = bindings.take(false);
        assert_eq!(main.len(), 1);
        assert_eq!(main[0].page, source.local);
        assert_eq!(main[0].generation, pool.block_generation(1));
        assert!(main[0].generation > previous_generation);
        previous_generation = main[0].generation;
        assert_eq!(history.occupied_pages(), 1);
        if seq == 1 {
            pool.free_sequence(seq);
        }
    }
    let lane = bindings.take(true);
    assert_eq!(lane.len(), 1);
    assert_eq!(lane[0].generation, previous_generation);
    assert!(history.release(source));
    // A published block remains live and cannot subsequently be rebound as a private target.
    pool.commit_prefix_keys(2, key.as_slice());
    assert!(bindings.restore(&pool, &mut history, 1, source).is_err());
    assert_eq!(history.occupied_pages(), 1);

    pool.free_sequence(2);
    pool.register_prefix_unmetered(3, &key, 0, 0).unwrap();
    append_blocks_on_owners(&mut pool, 3, &[source.owner]).unwrap();
    // The same-page restore left exactly one binding reference. Replacing that
    // binding can therefore recycle the sole page of its owner.
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(bindings.take(false)[0].page, source.local);
}

#[test]
fn same_id_reallocation_preserves_published_history_and_in_flight_references() {
    let mut pool = PagedKvPool::new(1, 16, true);
    let mut history = history(1, 2);
    let mut bindings = HostKvBindings::new(&mut pool, false);
    let original = allocate(&mut pool, 1, 16);
    bindings.sync(&mut pool, &mut history).unwrap();
    let saved = history
        .begin_save(
            &[42],
            &original,
            bindings.pages(),
            0,
            (SaveKind::Fork, None),
        )
        .unwrap();
    assert_eq!(history.complete(saved.batch_id, 0, true), None);
    assert_eq!(history.complete(saved.batch_id, 1, true), Some(true));
    let old = history.pages(&[42]).unwrap()[0];
    assert!(history.acquire(old)); // An independent in-flight use.
    pool.free_sequence(1);
    assert_eq!(allocate(&mut pool, 2, 16), original);
    bindings.sync(&mut pool, &mut history).unwrap();
    let current = bindings.take(false)[0];
    assert_ne!(current.page, old.local);
    assert_eq!(history.occupied_pages(), 2);
    assert_eq!(history.pages(&[42]).unwrap(), [old]);
    assert!(bindings.take(true).is_empty());

    assert!(history.bind_fresh(0).is_none());
    assert!(history.release(old));
    assert_eq!(history.bind_fresh(0), Some(old.local));
    assert!(history.pages(&[42]).is_none());
}

#[test]
fn capacity_failure_is_retryable_and_cancelled_allocations_need_no_page() {
    let mut pool = PagedKvPool::new(4, 16, false).with_dcp_size(2);
    let mut history = history(2, 2);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    let pinned = Page {
        owner: 1,
        local: history.bind_fresh(1).unwrap(),
    };
    let blocks = allocate(&mut pool, 1, 64);
    let error = bindings.sync(&mut pool, &mut history).unwrap_err();
    assert!(error.to_string().contains("owner 1"));
    assert_eq!(pool.new_allocations(), blocks);
    assert_eq!(history.occupied_pages(), 4);
    assert!(history.release(pinned));
    bindings.sync(&mut pool, &mut history).unwrap();
    let main = bindings.take(false);
    assert_eq!(main.len(), 4);
    assert_eq!(bindings.take(true), main);
    assert_eq!(history.occupied_pages(), 4);
    assert!(pool.new_allocations().is_empty());

    pool.free_sequence(1);
    let mut cancelled = allocate(&mut pool, 2, 64);
    cancelled.sort_unstable();
    assert_eq!(cancelled, blocks);
    pool.free_sequence(2);
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(history.occupied_pages(), 0);
    let expected: Vec<_> = main
        .iter()
        .map(|old| HostKvBinding {
            block: old.block,
            page: 0,
            generation: 0,
        })
        .collect();
    let mut main = bindings.take(false);
    main.sort_unstable_by_key(|item| item.block);
    let mut lane = bindings.take(true);
    lane.sort_unstable_by_key(|item| item.block);
    assert_eq!(main, expected);
    assert_eq!(lane, expected);
}

#[test]
fn cancelled_reservation_unbinds_the_old_block_when_another_block_reuses_its_page() {
    for first_lane in [false, true] {
        let mut pool = PagedKvPool::new(4, 16, false);
        let mut history = history(1, 1);
        let mut bindings = HostKvBindings::new(&mut pool, true);
        assert_eq!(allocate(&mut pool, 1, 5), [0]);
        bindings.sync(&mut pool, &mut history).unwrap();
        let old = bindings.take(false)[0];
        assert_eq!(bindings.take(true), [old]);
        pool.free_sequence(1);

        assert_eq!(allocate(&mut pool, 2, 32), [0, 1]);
        pool.free_sequence(2);
        assert_eq!(allocate(&mut pool, 3, 16), [1]);
        bindings.sync(&mut pool, &mut history).unwrap();
        assert_eq!(bindings.pages(), [-1, old.page, -1, -1]);
        assert_eq!(history.occupied_pages(), 1);

        // Both paths had block 0's old generation. Block 1 alone cannot invalidate it.
        let expected = [
            HostKvBinding {
                block: old.block,
                page: 0,
                generation: 0,
            },
            HostKvBinding {
                block: 1,
                page: old.page,
                generation: pool.block_generation(1),
            },
        ];
        assert_eq!(bindings.take(first_lane), expected);
        assert!(bindings.take(first_lane).is_empty());
        assert_eq!(bindings.take(!first_lane), expected);
        assert!(bindings.take(!first_lane).is_empty());
    }
}

#[test]
fn canonical_prefix_keeps_its_binding_and_unbound_duplicate_takes_no_page() {
    let mut pool = PagedKvPool::new(2, 16, true);
    let mut history = history(1, 1);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    let key = PrefixKey::from_tokens(&[7; 16], 16);
    let winner = allocate(&mut pool, 1, 16)[0];
    pool.commit_prefix_keys(1, key.as_slice());
    pool.free_sequence(1);
    bindings.sync(&mut pool, &mut history).unwrap();
    let canonical = bindings.take(false);
    assert_eq!(canonical[0].block, winner);

    let duplicate = allocate(&mut pool, 2, 16)[0];
    assert_ne!(duplicate, winner);
    pool.commit_prefix_keys(2, key.as_slice());
    assert_eq!(pool.block_table(2).unwrap(), &[winner]);
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(history.occupied_pages(), 1);
    assert_eq!(bindings.pages()[duplicate as usize], -1);
    assert!(bindings.take(false).is_empty());
    assert_eq!(bindings.take(true), canonical);
}

#[test]
fn allocation_and_dispatch_worklists_stay_bounded_during_churn() {
    let blocks = 128;
    let mut pool = PagedKvPool::new(blocks, 16, false).with_dcp_size(2);
    let mut history = history(2, blocks / 2);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    for seq in 0..1024 {
        allocate(&mut pool, seq, blocks * 16);
        assert_eq!(pool.new_allocations().len(), blocks);
        let cancelled = seq % 16 == 15;
        if cancelled {
            pool.free_sequence(seq);
        }
        if seq % 8 == 7 {
            bindings.sync(&mut pool, &mut history).unwrap();
            let updates = bindings.take(false);
            assert_eq!(updates.len(), blocks);
            assert!(
                updates
                    .iter()
                    .all(|item| (item.generation == 0) == cancelled)
            );
            assert_eq!(history.occupied_pages(), if cancelled { 0 } else { blocks });
        }
        if !cancelled {
            pool.free_sequence(seq);
        }
    }
    let lane = bindings.lane.as_ref().unwrap();
    assert_eq!(lane.ids.len(), blocks);
    let buffers = [&bindings.main, lane];
    for dirty in buffers {
        assert_eq!(dirty.ids.capacity(), blocks);
        assert_eq!(dirty.pending.capacity(), blocks);
    }
    let lane = bindings.take(true);
    assert_eq!(lane.len(), blocks);
    assert!(
        lane.iter()
            .all(|item| item.generation == 0 && item.page == 0)
    );
    assert!(bindings.take(true).is_empty());
    assert!(pool.drain_dirty_generations().is_empty());
}

#[test]
fn native_and_unified_keep_their_generation_deltas_without_binding_tracking() {
    for hot in [1, 2] {
        let mut pool = PagedKvPool::new(2, 16, false).with_l1_hot_blocks(hot);
        let blocks = allocate(&mut pool, 1, 32);
        assert!(pool.new_allocations().is_empty());
        let expected: Vec<_> = blocks
            .iter()
            .map(|&id| (id, pool.block_generation(id as usize)))
            .collect();
        assert_eq!(pool.drain_dirty_generations(), expected);
        assert_eq!(pool.has_active_overflow(), hot < 2);
        pool.free_sequence(1);
        assert!(pool.new_allocations().is_empty() && pool.drain_dirty_generations().is_empty());
    }
}

#[test]
fn an_unrelated_dispatch_does_not_allocate_ram_for_private_restore_destinations() {
    let mut pool = PagedKvPool::new(2, 16, true).with_dcp_size(2);
    let mut history = history(2, 1);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    let source = Page {
        owner: 1,
        local: history.bind_fresh(1).unwrap(),
    };
    let key = PrefixKey::from_tokens(&[42; 16], 16);
    for (id, owner) in [(1, 1), (2, 0)] {
        pool.register_prefix_unmetered(id, &key, 0, 0).unwrap();
        append_blocks_on_owners(&mut pool, id, &[owner]).unwrap();
    }
    bindings.reserve_restore(&pool, &mut history, 1);
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(bindings.pages(), [0, -1]);
    for lane in [false, true] {
        let updates = bindings.take(lane);
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].block, 0);
    }
    bindings.restore(&pool, &mut history, 1, source).unwrap();
    assert!(history.release(source));
    bindings.sync(&mut pool, &mut history).unwrap();
    for lane in [false, true] {
        let updates = bindings.take(lane);
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].block, 1);
        assert_eq!(updates[0].page, source.local);
    }
    assert_eq!(history.occupied_pages(), 2);
}

#[test]
fn reserving_a_previously_bound_restore_target_invalidates_both_paths_even_on_cancel() {
    let mut pool = PagedKvPool::new(1, 16, false);
    let mut history = history(1, 1);
    let mut bindings = HostKvBindings::new(&mut pool, true);
    let block = allocate(&mut pool, 1, 16)[0];
    bindings.sync(&mut pool, &mut history).unwrap();
    let old = bindings.take(false);
    assert_eq!(bindings.take(true), old);
    pool.free_sequence(1);

    assert_eq!(allocate(&mut pool, 2, 16), [block]);
    let generation = pool.block_generation(block as usize);
    assert_ne!(generation, old[0].generation);
    bindings.reserve_restore(&pool, &mut history, block);
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(bindings.pages(), [-1]);
    assert_eq!(history.occupied_pages(), 0);
    let unbound = [HostKvBinding {
        block,
        page: 0,
        generation: 0,
    }];
    assert_eq!(bindings.take(false), unbound);

    // The other path still has the old binding when the restore is cancelled.
    pool.free_sequence(2);
    bindings.sync(&mut pool, &mut history).unwrap();
    assert_eq!(bindings.take(true), unbound);
    assert!(bindings.take(false).is_empty());
    assert!(bindings.take(true).is_empty());
}

/// A pool with exactly one RAM page per native block, or `extra` more on each owner.
struct Tight {
    tp: usize,
    pool: PagedKvPool,
    history: History,
    bindings: HostKvBindings,
}

impl Tight {
    fn new(tp: usize, blocks: usize, extra: usize) -> Self {
        let dcp = tp / 2;
        let mut pool = PagedKvPool::new(blocks, 16, true).with_dcp_size(dcp);
        Self {
            tp,
            history: History::new(
                tp,
                Budget {
                    pages_per_owner: blocks / dcp + extra,
                    index_bytes: 1,
                    state_bytes: 1,
                    prefix_bytes: 64,
                },
            )
            .unwrap(),
            bindings: HostKvBindings::new(&mut pool, true),
            pool,
        }
    }

    /// Match the native prefix and place the missing blocks on `owners`.
    fn reserve(&mut self, seq: u64, keys: &[u64], owners: &[usize]) -> usize {
        let key = PrefixKey {
            block_hashes: keys.to_vec(),
        };
        let hit = self
            .pool
            .register_prefix_unmetered(seq, &key, keys.len(), 0)
            .unwrap()
            .cached_blocks;
        append_blocks_on_owners(&mut self.pool, seq, &owners[hit..]).unwrap();
        hit
    }

    fn dispatch(&mut self) -> Result<()> {
        self.bindings.sync(&mut self.pool, &mut self.history)
    }

    fn compute(&mut self, seq: u64, keys: &[u64], owners: &[usize]) {
        self.reserve(seq, keys, owners);
        self.dispatch().unwrap();
        let key = PrefixKey {
            block_hashes: keys.to_vec(),
        };
        self.pool.commit_prefix_keys(seq, key.as_slice());
    }

    fn save(&mut self, seq: u64, keys: &[u64], session: u64) -> u64 {
        let blocks = self.pool.block_table(seq).unwrap();
        let source = (SaveKind::Turn, Some(session));
        self.history
            .begin_save(keys, blocks, self.bindings.pages(), 0, source)
            .unwrap()
            .batch_id
    }

    fn restore(&mut self, seq: u64, keys: &[u64]) -> u64 {
        let pages = self.history.pages(keys).unwrap();
        let owners: Vec<_> = pages.iter().map(|p| p.owner).collect();
        let first = self.reserve(seq, keys, &owners);
        let targets = &self.pool.block_table(seq).unwrap()[first..];
        let t = self.history.begin_restore(keys, first, targets, 1).unwrap();
        for (block, _) in t.indices {
            self.bindings
                .reserve_restore(&self.pool, &mut self.history, block);
        }
        t.batch_id
    }

    fn finish(&mut self, id: u64) -> bool {
        (0..self.tp)
            .filter_map(|rank| self.history.complete(id, rank, true))
            .next_back()
            .unwrap()
    }

    /// Save a chain, then drop it from the native pool only.
    fn remember(&mut self, keys: &[u64], owners: &[usize], session: u64) {
        self.compute(1, keys, owners);
        let id = self.save(1, keys, session);
        assert!(self.finish(id));
        self.pool.free_sequence(1);
        let all = self.pool.total_blocks() * 16;
        self.pool.register_sequence(1, &[], false).unwrap();
        self.pool.append_slots(1, all).unwrap();
        self.pool.free_sequence(1);
        self.dispatch().unwrap();
        assert_eq!(self.history.pages(keys).unwrap().len(), keys.len());
    }

    /// Take every free native block and require a distinct page for each live block.
    fn fill(&mut self, seq: u64) {
        let free = self.pool.free_blocks();
        self.pool.register_sequence(seq, &[], false).unwrap();
        self.pool.append_slots(seq, free * 16).unwrap();
        self.dispatch().unwrap();
        let table = self.pool.block_table(seq).unwrap();
        assert_eq!(table.len(), free);
        let dcp = self.tp / 2;
        for &block in table {
            let id = block as usize;
            assert!(self.bindings.pages()[id] >= 0);
            for other in (id % dcp..self.pool.total_blocks()).step_by(dcp) {
                let shared = self.bindings.pages()[other] == self.bindings.pages()[id];
                assert!(other == id || !shared);
            }
        }
    }
}

#[test]
fn a_recomputed_prefix_cannot_keep_the_last_page_of_an_active_block() {
    for extra in [0, 1] {
        let mut t = Tight::new(2, 4, extra);
        t.remember(&[10, 11], &[0; 2], 1);
        t.compute(2, &[10, 12], &[0; 2]);
        let old = t.history.pages(&[10, 11]).unwrap()[0].local;
        let own = t.pool.block_table(2).unwrap()[0] as usize;
        assert_ne!(t.bindings.pages()[own], old);
        let save = t.save(2, &[10, 12], 2);
        t.fill(3);
        // The save keeps one spare page. It survives exactly when there is one.
        assert_eq!(t.finish(save), extra == 1);
        assert!(t.history.pages(&[10, 11]).is_none());
        let saved = t.history.pages(&[10, 12]);
        assert_eq!(saved.map(|p| p[0].local), (extra == 1).then_some(old));
    }
}

#[test]
fn an_edited_turn_yields_its_old_suffix_and_the_save_still_completes() {
    let mut t = Tight::new(2, 4, 0);
    t.compute(1, &[10, 11], &[0; 2]);
    let old = t.save(1, &[10, 11], 9);
    assert!(t.finish(old));
    t.pool.free_sequence(1);
    t.compute(2, &[10, 12], &[0; 2]);
    let save = t.save(2, &[10, 12], 9);
    t.fill(3);
    assert!(t.history.pages(&[10, 11]).is_none());
    assert!(t.finish(save));
    assert_eq!(t.history.longest(&[10, 12]), Some(2));
}

#[test]
fn a_restore_yields_only_if_its_recomputed_front_costs_an_active_page() {
    for (recomputed, extra) in [(false, 0), (true, 0), (true, 1)] {
        let mut t = Tight::new(2, 4, extra);
        t.remember(&[10, 11], &[0; 2], 1);
        if recomputed {
            t.compute(2, &[10], &[0]);
            t.pool.free_sequence(2);
        }
        let restore = t.restore(3, &[10, 11]);
        t.fill(4);
        let kept = !recomputed || extra == 1;
        assert_eq!(t.finish(restore), kept);
        assert_eq!(t.history.pages(&[10, 11]).is_some(), kept);
        if !kept {
            // The aborted targets become ordinary blocks and find pages as well.
            t.pool.free_sequence(3);
            t.fill(5);
        }
    }
}

#[test]
fn with_two_owners_only_the_copy_short_of_a_page_yields() {
    // Three blocks and three pages per owner. Key 10 was saved on owner one and computed
    // again on owner zero, so its old page is a spare one on owner one. Either the save
    // or the restore keeps it. The other copy needs nothing extra.
    for spare_in_save in [true, false] {
        for (owner, count, short) in [(0, 1, false), (1, 1, false), (1, 2, true)] {
            let mut t = Tight::new(4, 6, 0);
            let (save, restore) = if spare_in_save {
                t.remember(&[10], &[1], 1);
                t.remember(&[20], &[0], 2);
                t.compute(2, &[10, 12], &[0, 1]);
                (t.save(2, &[10, 12], 3), t.restore(3, &[20]))
            } else {
                t.remember(&[10, 20], &[1, 0], 1);
                t.compute(2, &[10], &[0]);
                t.compute(3, &[30], &[1]);
                (t.save(3, &[30], 3), t.restore(4, &[10, 20]))
            };
            t.reserve(5, &[40, 41][..count], &[owner; 2][..count]);
            t.dispatch().unwrap();
            assert_eq!(t.finish(save), !(short && spare_in_save));
            assert_eq!(t.finish(restore), !short || spare_in_save);
        }
    }
}

#[test]
fn an_idle_block_cannot_make_a_saved_prefix_give_up_its_page() {
    let mut t = Tight::new(2, 4, 0);
    t.remember(&[10, 11], &[0; 2], 1);
    let saved = t.history.pages(&[10, 11]).unwrap();
    let held = allocate(&mut t.pool, 2, 32);
    t.dispatch().unwrap();
    assert_eq!(t.history.occupied_pages(), 4);
    // The rejected block queues behind one that was never dispatched. The next request
    // takes the latter, so only an unbind can free a page for it.
    let spare = allocate(&mut t.pool, 3, 16);
    assert_eq!(t.pool.rollback_seq_len(2, 16), 1);
    t.pool.free_sequence(3);
    assert_eq!(allocate(&mut t.pool, 4, 16), spare);
    t.dispatch().unwrap();
    assert_eq!(t.history.pages(&[10, 11]), Some(saved.clone()));
    assert_eq!(t.bindings.pages()[held[1] as usize], -1);

    // Both idle blocks can still take the saved prefix back on its original pages.
    let restore = t.restore(5, &[10, 11]);
    assert!(t.finish(restore));
    for (&block, &page) in t.pool.block_table(5).unwrap().iter().zip(&saved) {
        let bound = t.bindings.restore(&t.pool, &mut t.history, block, page);
        assert!(bound.is_ok() && t.bindings.pages()[block as usize] == page.local);
    }
    // Dropping the native copy returns the binding's reference, never the prefix's.
    t.pool.free_sequence(5);
    t.dispatch().unwrap();
    assert_eq!(t.history.pages(&[10, 11]), Some(saved));
    assert_eq!(t.history.occupied_pages(), 4);
}
