// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use onecat_hostkv::prefix::Budget;
use onecat_kv::CheckpointTier;

struct Rig {
    history: History,
    pool: PagedKvPool,
    cache: HybridPrefixCache,
    bindings: Vec<i32>,
    saves: HostKvSaves,
}

impl Rig {
    fn new(tp: usize, ram: usize, slots: usize) -> Self {
        Self::with_blocks(tp, ram, slots, 8, 4)
    }

    fn with_blocks(tp: usize, ram: usize, slots: usize, blocks: usize, max_blocks: usize) -> Self {
        let mut pool = PagedKvPool::new(blocks, 16, true).with_dcp_size(tp / 2);
        pool.enable_state_unit_eviction();
        Self {
            history: History::new(
                tp,
                Budget {
                    pages_per_owner: blocks,
                    index_bytes: 1,
                    state_bytes: 8,
                    prefix_bytes: ram,
                },
            )
            .unwrap(),
            pool,
            cache: HybridPrefixCache::new_gdn(20, slots),
            bindings: vec![-1; blocks],
            saves: HostKvSaves::new(slots, max_blocks),
        }
    }

    fn boundary(&mut self, id: u64, token: i32, session: u64) -> (PrefixKey, i32) {
        self.checkpoint(id, &[token; 32], SaveKind::Turn, session)
    }

    fn checkpoint(
        &mut self,
        id: u64,
        tokens: &[i32],
        kind: SaveKind,
        session: u64,
    ) -> (PrefixKey, i32) {
        let key = PrefixKey::from_tokens(tokens, 16);
        let anchor = *key.as_slice().last().unwrap();
        self.pool
            .register_sequence_with_key(id, &key, tokens.len() + 1, 0)
            .unwrap();
        self.pool.append_slots(id, tokens.len()).unwrap();
        self.pool.commit_prefix_keys(id, key.as_slice());
        for &b in self.pool.block_table(id).unwrap() {
            if self.bindings[b as usize] < 0 {
                self.bindings[b as usize] = self
                    .history
                    .bind_fresh(b as usize % self.pool.dcp_size())
                    .unwrap();
            }
        }
        let slot = self
            .cache
            .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
            .unwrap();
        self.cache
            .insert_checkpoint(anchor, tokens.len(), HybridStateKind::GdnSlot(slot));
        assert!(self.pool.attach_state_anchor(anchor));
        let HybridStateKind::GdnSlot(winner) = self.cache.get(anchor).unwrap().state else {
            panic!("expected the canonical GDN slot");
        };
        self.saves.enqueue(
            &mut self.pool,
            &mut self.cache,
            key.clone(),
            Checkpoint {
                request: id,
                ..(kind, Some(session)).into()
            },
        );
        self.pool.free_sequence(id);
        (key, winner)
    }

    fn next(&mut self, draft: DraftWindow, ready: bool) -> Option<HostKvSnapshotBatch> {
        let source = self.saves.queue.pending.pop_front().unwrap();
        self.saves.submit(
            source,
            &mut self.history,
            &mut self.pool,
            &mut self.cache,
            &self.bindings,
            draft,
            ready,
        )
    }

    fn finish(&mut self, id: u64, adopted: bool) {
        self.saves
            .finish(&mut self.pool, &mut self.cache, id, adopted);
    }

    fn publish(&mut self, batch: &HostKvSnapshotBatch, tp: usize) {
        for rank in 0..tp {
            assert_eq!(
                self.history.complete(batch.batch_id, rank, true),
                (rank + 1 == tp).then_some(true),
            );
        }
        self.finish(batch.batch_id, true);
    }
}

#[test]
fn two_producers_drain_in_order_and_keep_sources_until_the_last_rank() {
    for tp in [2, 4] {
        let mut r = Rig::new(tp, 48, 2);
        let (a, slot_a) = r.boundary(1, 1, 1);
        let (b, slot_b) = r.boundary(2, 2, 2);
        let draft = DraftWindow { pages: 2 };
        let first = r.next(draft, true).unwrap();
        assert_eq!(first.states[0].0, slot_a);
        assert_eq!(
            first.draft_blocks,
            first.indices.iter().map(|&(id, _)| id).collect::<Vec<_>>()
        );
        assert_eq!(r.saves.queue.pending.len(), 1);
        assert_eq!(r.pool.free_blocks(), 4);
        assert_eq!(r.cache.alloc_checkpoint_slot(), None);

        // Unrelated allocation proceeds while the lowest rank is held back.
        r.pool.register_sequence(3, &[], false).unwrap();
        for rank in (1..tp).rev() {
            assert_eq!(r.history.complete(first.batch_id, rank, true), None);
        }
        assert_eq!(r.history.complete(first.batch_id, tp - 1, true), None);
        r.finish(first.batch_id + 1, false);
        r.pool.append_slots(3, 16).unwrap();
        assert_eq!(r.pool.free_blocks(), 3);
        assert_eq!(r.cache.alloc_checkpoint_slot(), None);
        assert_eq!(r.history.longest(a.as_slice()), None);
        assert_eq!(r.history.complete(first.batch_id, 0, true), Some(true));
        r.finish(first.batch_id, true);
        assert_eq!(r.history.longest(a.as_slice()), Some(2));
        assert_eq!(r.pool.free_blocks(), 5);

        let second = r.next(draft, true).unwrap();
        assert_eq!(second.states[0].0, slot_b);
        for rank in 0..tp {
            assert_eq!(
                r.history.complete(second.batch_id, rank, true),
                (rank == tp - 1).then_some(true),
            );
        }
        r.finish(second.batch_id, true);
        r.finish(second.batch_id, false);
        assert_eq!(r.history.longest(b.as_slice()), Some(2));
        assert_eq!(r.saves.stats.published, 2);
        assert_eq!(r.pool.free_blocks(), 7);
    }
}

#[test]
fn cancelling_a_queued_and_a_submitted_source_releases_at_the_right_boundaries() {
    let mut r = Rig::new(4, 48, 2);
    let (a, _) = r.boundary(1, 1, 1);
    r.boundary(2, 2, 2);
    let batch = r.next(DraftWindow { pages: 0 }, true).unwrap();
    assert_eq!(r.history.complete(batch.batch_id, 1, false), None);
    r.saves
        .cancel(&mut r.history, &mut r.pool, &mut r.cache, |_| true);
    assert_eq!(r.saves.stats.cancelled, 2);
    assert_eq!(r.pool.free_blocks(), 6);
    assert!(r.saves.queue.pending.is_empty());
    for rank in [2, 0] {
        assert_eq!(r.history.complete(batch.batch_id, rank, true), None);
        assert_eq!(r.pool.free_blocks(), 6);
    }
    assert_eq!(r.history.complete(batch.batch_id, 3, true), Some(false));
    r.finish(batch.batch_id, false);
    assert_eq!(r.history.longest(a.as_slice()), None);
    assert_eq!(r.pool.free_blocks(), 8);
    assert_eq!(r.saves.stats.failed, 0);
}

#[test]
fn refusal_and_draft_holes_release_sources_and_count_the_reason() {
    let mut r = Rig::new(2, 9, 2);
    r.boundary(1, 1, 1);
    r.boundary(2, 2, 2);
    assert!(r.next(DraftWindow { pages: 1 }, false).is_none());
    assert!(r.next(DraftWindow { pages: 0 }, true).is_none());
    assert_eq!(r.saves.stats.draft_unavailable, 1);
    assert_eq!(r.saves.stats.ram_budget, 1);
    assert_eq!(r.saves.stats.submitted, 0);
    assert_eq!(r.pool.free_blocks(), 8);
    assert_eq!(r.history.usage(), (0, 0, 0));
}

#[test]
fn same_key_holds_the_winning_slot_and_still_obeys_the_candidate_cap() {
    let mut r = Rig::with_blocks(2, 48, 2, 8, 6);
    let (key, first) = r.boundary(1, 1, 1);
    let (_, winner) = r.boundary(2, 1, 2);
    assert_eq!(winner, first);
    r.boundary(3, 1, 3);
    assert_eq!(r.saves.stats.source_budget, 1, "only the count is full");
    assert_eq!(r.saves.queue.pending.len(), 2);
    assert_eq!(r.pool.free_blocks(), 6);
    assert_eq!(r.cache.free_gdn_slots(), 1);
    r.saves
        .cancel(&mut r.history, &mut r.pool, &mut r.cache, |id| id == 1);
    assert_eq!(r.pool.free_blocks(), 6);
    let batch = r.next(DraftWindow { pages: 0 }, true).unwrap();
    assert_eq!(batch.states[0].0, first);
    r.publish(&batch, 2);
    assert_eq!(r.history.longest(key.as_slice()), Some(2));
    assert_eq!(r.pool.free_blocks(), 8);
}

#[test]
fn newer_queued_turn_replaces_old_source_without_removing_other_sessions() {
    let mut r = Rig::new(2, 48, 2);
    r.boundary(1, 1, 11);
    let first = r.next(DraftWindow { pages: 0 }, true).unwrap();
    // One slot is already in flight. Let the other queued request reuse its slot,
    // so a new snapshot can still be allocated for the replacement.
    r.boundary(2, 1, 22);
    let (new, _) = r.boundary(3, 3, 22);
    assert_eq!(r.saves.stats.superseded, 1);
    assert_eq!(r.saves.queue.pending.front().unwrap().key, new);
    assert_eq!(r.saves.in_flight.first().unwrap().batch_id, first.batch_id);

    // A later recognition that cannot pin its source must not remove the queued turn.
    r.saves.enqueue(
        &mut r.pool,
        &mut r.cache,
        PrefixKey::from_tokens(&[4; 32], 16),
        Checkpoint {
            request: 4,
            ..(SaveKind::Turn, Some(22)).into()
        },
    );
    assert_eq!(r.saves.stats.source_unavailable, 1);
    assert_eq!(r.saves.queue.pending.front().unwrap().key, new);
    r.publish(&first, 2);
    let second = r.next(DraftWindow { pages: 0 }, true).unwrap();
    r.publish(&second, 2);
    assert_eq!(r.history.longest(new.as_slice()), Some(2));
    assert_eq!(r.pool.free_blocks(), 8);
}

#[test]
fn shared_sources_spend_separate_chain_budget_until_a_cancelled_copy_drains() {
    let mut r = Rig::with_blocks(2, 48, 3, 8, 3);
    let draft = DraftWindow { pages: 0 };
    let (key, _) = r.boundary(1, 1, 1);
    r.boundary(2, 1, 2);
    assert_eq!(r.saves.queued(), 1, "two 2-block chains exceed three");
    let batch = r.next(draft, true).unwrap();
    r.saves
        .cancel(&mut r.history, &mut r.pool, &mut r.cache, |id| id == 1);
    assert_eq!(r.history.complete(batch.batch_id, 1, true), None);
    r.boundary(3, 1, 3);
    assert_eq!(r.saves.queued(), 0, "cancelled still holds the source");
    assert_eq!(r.saves.stats.source_budget, 2);
    assert_eq!(r.pool.free_blocks(), 6);
    assert_eq!(r.history.complete(batch.batch_id, 0, true), Some(false));
    r.finish(batch.batch_id, false);
    assert_eq!(r.pool.free_blocks(), 8);
    assert_eq!(r.history.longest(key.as_slice()), None);

    r.boundary(4, 1, 4);
    let batch = r.next(draft, true).unwrap();
    r.publish(&batch, 2);
    assert_eq!(r.history.longest(key.as_slice()), Some(2));
    assert_eq!(r.pool.free_blocks(), 8);
}

#[test]
fn sixteen_full_chains_fit_and_publish_at_the_block_limit() {
    const C: usize = 16;
    const W: usize = 4;
    for tp in [2, 4] {
        let mut r = Rig::with_blocks(tp, C * (W + 8), C, C * W, C * W);
        let mut keys = Vec::new();
        for id in 1..=C as u64 {
            let (key, _) = r.checkpoint(id, &[id as i32; 16 * W], SaveKind::Turn, id);
            keys.push(key);
        }
        assert_eq!(r.saves.queued(), C);
        assert_eq!(r.saves.stats.peak_held, C as u64);
        assert_eq!(r.pool.free_blocks(), 0);
        for key in keys {
            let batch = r.next(DraftWindow { pages: 0 }, true).unwrap();
            assert_eq!(batch.indices.len(), W);
            r.publish(&batch, tp);
            assert_eq!(r.history.longest(key.as_slice()), Some(W));
        }
        assert_eq!(r.saves.stats.source_budget, 0);
        assert_eq!(r.saves.stats.published, C as u64);
        assert_eq!(r.pool.free_blocks(), C * W);
    }
}

#[test]
fn shared_fork_and_two_turns_still_publish_with_one_copy_of_the_ancestor() {
    let mut r = Rig::with_blocks(4, 48, 3, 8, 5);
    let (fork, _) = r.checkpoint(1, &[7; 16], SaveKind::Fork, 1);
    let mut tokens = [7; 32];
    tokens[16..].fill(1);
    let (a, _) = r.checkpoint(2, &tokens, SaveKind::Turn, 2);
    tokens[16..].fill(2);
    let (b, _) = r.checkpoint(3, &tokens, SaveKind::Turn, 3);
    assert_eq!(r.saves.queued(), 3);
    assert_eq!(r.pool.free_blocks(), 5);
    for (key, fresh) in [(&a, 2), (&b, 1), (&fork, 0)] {
        let batch = r.next(DraftWindow { pages: 0 }, true).unwrap();
        assert_eq!(batch.indices.len(), fresh);
        r.publish(&batch, 4);
        assert_eq!(r.history.longest(key.as_slice()), Some(key.len()));
    }
    let pages = |key: &PrefixKey| r.history.pages(key.as_slice()).unwrap();
    assert_eq!(pages(&fork), pages(&a)[..1]);
    assert_eq!(pages(&fork), pages(&b)[..1]);
    assert_ne!(pages(&a)[1], pages(&b)[1]);
    assert_eq!(r.history.usage(), (3, 3, 27));
    assert_eq!(r.pool.free_blocks(), 8);
}

#[test]
fn new_turn_displaces_only_the_queued_fork_under_chain_pressure() {
    let mut r = Rig::with_blocks(2, 48, 4, 8, 3);
    let (protected, _) = r.checkpoint(1, &[7; 16], SaveKind::TurnAtFork, 1);
    r.checkpoint(2, &[8; 16], SaveKind::Fork, 2);
    let mut tokens = [7; 32];
    tokens[16..].fill(9);
    let (latest, _) = r.checkpoint(3, &tokens, SaveKind::Turn, 1);
    assert_eq!(r.saves.queued(), 2);
    assert_eq!(r.saves.queue.pending[0].key, protected);
    assert_eq!(r.saves.queue.pending[1].key, latest);
    assert_eq!(r.saves.stats.source_budget, 1);
    assert_eq!(r.saves.stats.superseded, 0);
    assert_eq!(r.pool.free_blocks(), 6);

    for key in [&protected, &latest] {
        let batch = r.next(DraftWindow { pages: 0 }, true).unwrap();
        r.publish(&batch, 2);
        assert_eq!(r.history.longest(key.as_slice()), Some(key.len()));
    }
    assert_eq!(r.pool.free_blocks(), 8);
}

#[test]
fn zero_snapshot_ram_skips_only_the_save_and_counts_the_attempt() {
    use crate::request::{CancellationToken, SamplingParams};
    use crate::scheduler::ScheduledWork;
    use onecat_kv::HybridCheckpointLevel;

    const PAGE: usize = 16;
    const BLOCKS: usize = 8;
    const EOS: i32 = 63;
    for tp in [2, 4] {
        for (cap_per_rank, fits) in [(0, false), (12288, true)] {
            let mut s = ContinuousScheduler::new(
                PagedKvPool::new(BLOCKS, PAGE, true).with_dcp_size(tp / 2),
                16,
                8,
                4096,
                100_000,
                true,
                0,
                4,
                vec![EOS],
            )
            .with_hybrid_prefix_cache(16, 2)
            .with_hybrid_checkpoint_level(HybridCheckpointLevel::Minimal);
            s.enable_hostkv(
                tp,
                Budget {
                    pages_per_owner: BLOCKS,
                    state_bytes: 4097 * tp,
                    index_bytes: 512 * tp,
                    prefix_bytes: cap_per_rank * tp,
                },
                None,
                DraftWindow { pages: 0 },
                false,
            )
            .unwrap();
            let tokens = vec![11; PAGE + 1];
            let key = s.admission_prefix_key(&tokens, &[], 0, usize::MAX);
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
            s.enqueue(GenerateRequest {
                id: 1,
                prompt_tokens: tokens,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams::default(),
                token_mask: None,
                prefix_leader_id: None,
                lora_adapter: None,
                cancel: CancellationToken::new(),
                tx,
            });
            let mut bound = 0;
            for _ in 0..2 {
                let Some(ScheduledWork::Standard(w)) = s.schedule_next() else {
                    panic!("expected native checkpoint and tail to dispatch");
                };
                bound += s
                    .hostkv_take_bindings(false)
                    .unwrap()
                    .iter()
                    .filter(|b| b.generation != 0)
                    .count();
                s.commit_step_fast(&w, &[EOS]);
                if s.running_count() == 0 {
                    break;
                }
            }
            assert_eq!(s.running_count(), 0);
            assert_eq!(bound, 2);
            assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 1);
            assert!(
                s.hybrid_cache
                    .as_ref()
                    .unwrap()
                    .get(key.as_slice()[0])
                    .is_some()
            );
            assert_eq!(
                s.hostkv_has_saves(),
                fits,
                "TP{tp}, cap/rank={cap_per_rank}"
            );
            let stats = s.hostkv_stats().unwrap();
            assert_eq!(stats.save.candidates, 1);
            assert_eq!(stats.save.skipped.ram_budget, u64::from(!fits));
            assert_eq!(stats.save.skipped.source_budget, 0);
            assert_eq!(stats.save.skipped.source_unavailable, 0);
            if let Some(batch) = s.hostkv_next_save() {
                for rank in 0..tp {
                    assert_eq!(
                        s.hostkv_rank_complete(batch.batch_id, rank, true, true)
                            .unwrap(),
                        (rank + 1 == tp).then_some(true),
                    );
                }
            }
            assert_eq!(s.hostkv_save_stats().unwrap().published, u64::from(fits));
            assert_eq!(s.kv_pool.free_blocks(), BLOCKS);
        }
    }
}

#[test]
fn rank_refusal_keeps_the_source_until_drain_and_preserves_the_next_candidate() {
    let mut r = Rig::new(4, 48, 2);
    let (a, _) = r.boundary(1, 1, 1);
    let (b, _) = r.boundary(2, 2, 2);
    let draft = DraftWindow { pages: 0 };
    let first = r.next(draft, true).unwrap();
    for rank in 0..3 {
        assert_eq!(r.history.complete(first.batch_id, rank, rank != 0), None);
        assert_eq!(r.pool.free_blocks(), 4);
    }
    assert_eq!(r.history.complete(first.batch_id, 3, true), Some(false));
    r.finish(first.batch_id, false);
    assert_eq!(r.saves.stats.failed, 1);
    assert_eq!(r.history.longest(a.as_slice()), None);
    assert_eq!(r.pool.free_blocks(), 6);

    let second = r.next(draft, true).unwrap();
    for rank in 0..4 {
        assert_eq!(
            r.history.complete(second.batch_id, rank, true),
            (rank == 3).then_some(true)
        );
    }
    r.finish(second.batch_id, true);
    assert_eq!(r.history.longest(b.as_slice()), Some(2));
    assert_eq!(r.pool.free_blocks(), 8);
}

#[test]
fn a_late_older_turn_cannot_displace_its_queued_successor() {
    let mut r = Rig::new(2, 48, 3);
    let (new, _) = r.boundary(7, 1, 22);
    r.boundary(3, 2, 22);
    assert_eq!(r.saves.queued(), 1);
    assert_eq!(r.saves.stats.superseded, 1);
    assert_eq!(r.saves.queue.pending[0].key, new);
    let batch = r.next(DraftWindow { pages: 0 }, true).unwrap();
    r.publish(&batch, 2);
    assert_eq!(r.history.longest(new.as_slice()), Some(new.len()));
    assert_eq!(r.pool.free_blocks(), 8);
}
