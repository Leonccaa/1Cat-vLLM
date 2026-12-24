// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::super::hostkv_stats::HostKvStats;
use super::*;

const PAGE_BYTES: u64 = 100;

fn metered(tp: usize, blocks: usize, slots: usize) -> ContinuousScheduler {
    let mut s = scheduler(tp, blocks, slots, false, false);
    s.hostkv_set_ram_sizes(1 << 30, PAGE_BYTES);
    s
}

fn stats(s: &ContinuousScheduler) -> HostKvStats {
    s.hostkv_stats().unwrap()
}

fn next_save(s: &mut ContinuousScheduler) -> HostKvSnapshotBatch {
    let batch = s.hostkv_next_save().unwrap();
    s.hostkv_batch_sent();
    batch
}

fn copied(s: &mut ContinuousScheduler, batch: &HostKvSnapshotBatch, rank: usize, bytes: u64) {
    s.hostkv_bytes_copied(
        batch.batch_id,
        batch.direction == HostKvSnapshotDirection::Save,
        bytes,
    );
    vote(s, batch, rank, true);
}

#[test]
fn a_saved_and_recalled_prefix_is_counted_from_queue_to_use() {
    let mut s = metered(4, 64, 3);
    let empty = stats(&s);
    assert_eq!(empty.ram_budget_bytes, 1 << 30);
    assert_eq!(empty.ram_kv_bytes, 2 * 128 * PAGE_BYTES);
    assert_eq!(empty.snapshot_budget_bytes, 1 << 24);
    assert_eq!((empty.active_kv_bytes, empty.prefix_kv_bytes), (0, 0));

    run_turn(&mut s, 1, &[11; 65], None);
    let st = stats(&s);
    assert_eq!((st.save.candidates, st.save.queued, st.pending), (1, 1, 1));
    // The queued source holds its four blocks after the request has gone.
    assert_eq!(st.active_kv_bytes, 4 * PAGE_BYTES);
    assert_eq!(st.prefix.saves, 0);

    let save = next_save(&mut s);
    for rank in 0..3 {
        copied(&mut s, &save, rank, 10);
    }
    let st = stats(&s);
    assert_eq!((st.save.copy.submitted, st.save.copy.in_flight), (1, 1));
    assert_eq!((st.save.queued, st.pending), (0, 1));
    assert_eq!((st.save.copy.completed, st.save.copy.copied_bytes), (0, 30));
    // Nothing is indexed until the last rank, though the new records already take space.
    assert_eq!((st.ram_endpoints, st.indexed_blocks), (0, 0));
    assert_eq!(
        st.snapshot_used_bytes,
        (STATE_BYTES + 4 * INDEX_BYTES) as u64
    );
    copied(&mut s, &save, 3, 10);
    let st = stats(&s);
    assert_eq!((st.save.copy.completed, st.save.copy.in_flight), (1, 0));
    assert_eq!(
        (st.save.copy.copied_bytes, st.save.copy.peak_batch_bytes),
        (40, 40)
    );
    assert_eq!((st.prefix.saves, st.pending, st.save.peak_held), (1, 0, 1));
    assert_eq!((st.ram_endpoints, st.indexed_blocks), (1, 4));
    assert_eq!(
        st.snapshot_used_bytes,
        (STATE_BYTES + 4 * INDEX_BYTES) as u64
    );
    assert_eq!(st.active_kv_bytes, 0);
    assert_eq!(st.prefix_kv_bytes, st.reclaimable_prefix_kv_bytes);

    evict_native(&mut s);
    let idle = stats(&s);
    let _client = enqueue(&mut s, 2, vec![11; 65], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    s.hostkv_batch_sent();
    // Targets gave up the pages of their last use and have no new ones yet. The RAM sources
    // stay, but cannot be reclaimed.
    let st = stats(&s);
    assert_eq!(s.kv_pool.used_blocks(), 4);
    assert_eq!(st.active_kv_bytes, 0);
    assert_eq!(st.prefix_kv_bytes, idle.prefix_kv_bytes - 4 * PAGE_BYTES);
    assert_eq!(
        st.reclaimable_prefix_kv_bytes,
        st.prefix_kv_bytes - 4 * PAGE_BYTES
    );
    assert_eq!((st.restore.copy.in_flight, st.pending), (1, 1));
    for rank in 0..4 {
        copied(&mut s, &restore, rank, 5);
    }
    take_bindings(&mut s, false);
    let st = stats(&s);
    assert_eq!((st.restore.copy.completed, st.restore.published), (1, 1));
    assert_eq!(st.restore.copy.copied_bytes, 20);
    assert_eq!((st.restore.waiting_for_use, st.pending), (1, 1));
    assert_eq!(st.active_kv_bytes, 4 * PAGE_BYTES);
    // Registration alone is not a hit.
    assert_eq!((st.prefix.restores, st.prefix.extra_tokens), (0, 0));

    let tail = step(&mut s, 2);
    commit(&mut s, &tail, EOS);
    let st = stats(&s);
    assert_eq!((st.prefix.restores, st.prefix.extra_tokens), (1, 64));
    assert_eq!((st.prefix.native_tokens, st.pending), (0, 0));

    // The boundary is in the GPU cache now, so the next hit is a native one.
    let _again = enqueue(&mut s, 3, vec![11; 65], None);
    let tail = step(&mut s, 3);
    commit(&mut s, &tail, EOS);
    let st = stats(&s);
    assert_eq!((st.prefix.extra_tokens, st.prefix.native_tokens), (64, 64));
    assert_eq!(st.restore.copy.submitted, 1);
    assert_eq!(st.prefix.errors, 0);
}

#[test]
fn every_save_attempt_ends_in_exactly_one_outcome() {
    let mut s = metered(2, 64, 4);

    // A rank declines.
    run_turn(&mut s, 1, &[1; 33], None);
    let save = next_save(&mut s);
    vote(&mut s, &save, 0, false);
    vote(&mut s, &save, 1, true);
    let st = stats(&s);
    assert_eq!((st.save.copy.failed, st.save.candidates), (1, 1));

    // Cancelled in flight: the finished rank still moved its bytes.
    run_turn(&mut s, 2, &[2; 33], None);
    let save = next_save(&mut s);
    copied(&mut s, &save, 0, 7);
    s.hostkv_cancel_save(2);
    let st = stats(&s);
    assert_eq!((st.save.copy.in_flight, st.save.copy.cancelled), (1, 0));
    assert_eq!((st.save.withdrawn, st.save.candidates), (0, 2));
    vote(&mut s, &save, 1, false);
    let st = stats(&s);
    assert_eq!((st.save.copy.in_flight, st.save.copy.cancelled), (0, 1));
    assert_eq!((st.save.copy.failed, st.save.copy.copied_bytes), (1, 7));

    // Cancelled in the queue, then one that gives way to running work.
    run_turn(&mut s, 3, &[3; 33], None);
    s.hostkv_cancel_save(3);
    run_turn(&mut s, 4, &[4; 33], None);
    assert!(!s.hostkv_wait_for_save_on_idle());
    let st = stats(&s);
    assert_eq!((st.save.withdrawn, st.save.skipped.native_pressure), (1, 1));

    // RAM keeps an endpoint that the GPU cache lost, so the recomputed one is not copied.
    run_turn(&mut s, 5, &[5; 33], None);
    let save = next_save(&mut s);
    finish(&mut s, &save, 2);
    evict_native(&mut s);
    run_turn(&mut s, 6, &[5; 33], None);
    assert!(s.hostkv_next_save().is_none());

    let st = stats(&s);
    assert_eq!((st.save.merged.reused, st.save.copy.completed), (1, 1));
    assert_eq!(st.save.candidates, 6);
    let copy = st.save.copy;
    assert_eq!(copy.submitted, 3);
    assert_eq!(copy.completed + copy.cancelled + copy.failed, 3);
    assert_eq!(st.pending, 0);
}

#[test]
fn a_waiter_that_leaves_cancels_the_restore_without_a_hit() {
    let mut s = metered(2, 64, 2);
    save_turn(&mut s, 2, 1, &[11; 65]);
    evict_native(&mut s);
    let waiter = enqueue(&mut s, 2, vec![11; 65], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    s.hostkv_batch_sent();
    copied(&mut s, &restore, 0, 9);
    waiter.0.cancel();
    s.evict_cancelled();
    // Cancelled, but one rank may still write to the targets.
    assert_eq!(stats(&s).restore.copy.in_flight, 1);
    vote(&mut s, &restore, 1, false);
    let st = stats(&s);
    let copy = st.restore.copy;
    assert_eq!((copy.cancelled, copy.failed, copy.completed), (1, 0, 0));
    assert_eq!((copy.in_flight, copy.copied_bytes), (0, 9));
    assert_eq!((st.restore.published, st.prefix.extra_tokens), (0, 0));
    assert_eq!(st.reclaimable_prefix_kv_bytes, st.prefix_kv_bytes);
}

#[test]
fn sleep_removes_the_counters_and_other_backends_never_have_them() {
    let mut s = metered(2, 64, 2);
    save_turn(&mut s, 2, 1, &[11; 65]);
    assert_eq!(stats(&s).prefix.saves, 1);
    s.release_hostkv();
    assert_eq!(s.hostkv_stats(), None);

    let pool = PagedKvPool::new(8, PAGE, true);
    let native = ContinuousScheduler::new(pool, 16, 8, 4096, 100_000, true, 0, 4, vec![EOS]);
    assert_eq!(native.hostkv_stats(), None);
}

#[test]
fn an_idle_sample_distinguishes_zero_reads_from_missing_data() {
    let mut s = metered(2, 64, 4);
    assert_eq!(stats(&s).page_in_bytes, None);
    s.hostkv_set_traffic(Some(onecat_models::HostKvTraffic {
        write_back_bytes: 128,
        read_calls: 10,
        full_hit_calls: 10,
        ..Default::default()
    }));
    let sample = stats(&s);
    assert_eq!(sample.page_in_bytes, Some(0));
    assert_eq!(sample.write_back_bytes, Some(128));
    assert_eq!(sample.layer_reads, sample.layer_full_hits);
    assert!(!s.hostkv_traffic_pending());
    // Embeddings take the same path as a regular Main dispatch.
    assert!(s.hostkv_take_bindings(false).unwrap().is_empty());
    assert!(s.hostkv_traffic_pending());
    assert_eq!(stats(&s).page_in_bytes, None);
    s.hostkv_set_traffic(None);
    assert!(!s.hostkv_traffic_pending());
    assert_eq!(stats(&s).write_back_bytes, None);
}

#[test]
fn a_yielded_restore_frees_its_sources_and_leaves_the_index_count_at_once() {
    // One RAM page per native block, the least a plan can offer.
    let mut s = scheduler(2, 4, 3, false, false);
    let budget = Budget {
        pages_per_owner: 4,
        index_bytes: INDEX_BYTES,
        state_bytes: STATE_BYTES,
        prefix_bytes: 1 << 24,
    };
    s.enable_hostkv(2, budget, None, DraftWindow { pages: 0 }, false)
        .unwrap();
    s.hostkv_set_ram_sizes(1 << 30, PAGE_BYTES);
    let snapshots = |states, rows| (states * STATE_BYTES + rows * INDEX_BYTES) as u64;
    let long = [vec![11; PAGE], vec![12; PAGE + 1]].concat();

    save_turn(&mut s, 2, 1, &long);
    // Reuse every native block without a dispatch, so RAM keeps its pages.
    s.kv_pool.register_sequence(10_000, &[], false).unwrap();
    s.kv_pool.append_slots(10_000, 4 * PAGE).unwrap();
    s.sync_hybrid_evictions();
    s.kv_pool.free_sequence(10_000);
    // The first page is computed again, in a RAM page of its own.
    run_turn(&mut s, 2, &[11; PAGE + 1], None);
    let save = next_save(&mut s);
    finish(&mut s, &save, 2);

    let _waiter = enqueue(&mut s, 3, long, None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    s.hostkv_batch_sent();
    assert_eq!(restore.indices.len(), 1);
    let st = stats(&s);
    assert_eq!((st.ram_endpoints, st.indexed_blocks), (2, 2));
    assert_eq!(
        st.reclaimable_prefix_kv_bytes,
        st.prefix_kv_bytes - PAGE_BYTES
    );

    // The rest of the pool goes to another request, which needs the page of a source.
    let _other = enqueue(&mut s, 4, vec![14; PAGE + 4], None);
    let w = step(&mut s, 4);
    commit(&mut s, &w, 42);
    let w = step(&mut s, 4);
    commit(&mut s, &w, 42);
    for rank in 0..2 {
        // Before the last reply, the old first page belongs to the short endpoint alone.
        let st = stats(&s);
        assert_eq!(st.restore.copy.in_flight, 1);
        assert_eq!(st.active_kv_bytes, 3 * PAGE_BYTES);
        assert_eq!(st.prefix_kv_bytes, PAGE_BYTES);
        assert_eq!(st.reclaimable_prefix_kv_bytes, PAGE_BYTES);
        assert_eq!((st.ram_endpoints, st.indexed_blocks), (1, 1));
        // The copy still reads the state and both index rows.
        assert_eq!(st.snapshot_used_bytes, snapshots(2, 2));
        copied(&mut s, &restore, rank, 5);
    }
    let st = stats(&s);
    assert_eq!((st.restore.copy.in_flight, st.restore.copy.failed), (0, 1));
    assert_eq!(st.reclaimable_prefix_kv_bytes, st.prefix_kv_bytes);
    assert_eq!((st.ram_endpoints, st.indexed_blocks), (1, 1));
    assert_eq!(st.snapshot_used_bytes, snapshots(1, 1));
}

#[test]
fn saves_dropped_for_a_sleep_that_times_out_stay_counted_as_withdrawn() {
    let mut s = metered(2, 64, 4);
    let mut withdrawn = 0;
    for cancel in [false, true] {
        let id = 1 + 3 * withdrawn;
        run_turn(&mut s, id, &[id as i32; 33], None);
        let save = next_save(&mut s);
        run_turn(&mut s, id + 1, &[id as i32 + 1; 33], None);
        let before = stats(&s).save;
        assert_eq!((before.queued, before.withdrawn), (1, withdrawn));
        if cancel {
            s.hostkv_cancel_save(id);
        }

        // Sleep drops the queue on every pass while the issued batch drains.
        assert!(s.hostkv_discard_queued_saves());
        assert!(!s.hostkv_discard_queued_saves());
        withdrawn += 1;
        let st = stats(&s);
        assert_eq!((st.save.queued, st.save.copy.in_flight), (0, 1));
        assert_eq!(st.save.withdrawn, withdrawn);
        assert_eq!(st.save.candidates, before.candidates);

        // The deadline passes, and the last rank answers in the same instance.
        vote(&mut s, &save, 0, true);
        vote(&mut s, &save, 1, true);
        let st = stats(&s).save;
        assert_eq!((st.withdrawn, st.candidates), (withdrawn, 2 * withdrawn));
        assert_eq!(st.copy.completed, 1);
        assert_eq!(st.copy.cancelled, u64::from(cancel));
    }
}

/// Request hits and their tokens, then the restores, extra and native tokens behind them.
type Hits = (u64, u64, u64, u64, u64);
const NO_HIT: Hits = (0, 0, 0, 0, 0);
const RAM_HIT: Hits = (1, 64, 1, 64, 0);

fn hits(s: &ContinuousScheduler) -> Hits {
    let p = stats(s).prefix;
    (
        s.prefix_cache_hits(),
        s.prefix_cache_hit_tokens(),
        p.restores,
        p.extra_tokens,
        p.native_tokens,
    )
}

/// 64 tokens that end in RAM only, and a tail of several prefill steps.
fn long_revisit() -> Vec<i32> {
    [vec![11; 64], vec![12; 6_000]].concat()
}

/// Request 2 can start from a published restore that nobody has used.
fn revisit(s: &mut ContinuousScheduler) -> (CancellationToken, UnboundedReceiver<TokenOutput>) {
    save_turn(s, 4, 1, &[11; 65]);
    evict_native(s);
    let client = enqueue(s, 2, long_revisit(), None);
    let restore = next_restore(s);
    finish(s, &restore, 4);
    assert_eq!((hits(s), stats(s).restore.waiting_for_use), (NO_HIT, 1));
    client
}

fn next_restore(s: &mut ContinuousScheduler) -> HostKvSnapshotBatch {
    let batch = s.hostkv_next_restore().unwrap().unwrap();
    s.hostkv_batch_sent();
    batch
}

#[test]
fn only_a_committed_first_prefill_claims_the_prefix() {
    for (commits, abort) in [(0, true), (1, true), (1, false)] {
        let case = format!("{commits} commits, abort {abort}");
        let mut s = metered(4, 1024, 4);
        let (cancel, _rx) = revisit(&mut s);
        let mut w = step(&mut s, 2);
        assert_eq!(w.input.positions[0], 64);
        assert!(!w.seqs[0].produces_output);
        // The engine can publish its counters while this step runs.
        assert_eq!(hits(&s), NO_HIT, "{case}");
        if !abort {
            // The reply won the race against the cancellation, so the prefix was used.
            cancel.cancel();
        }
        if commits == 1 {
            commit(&mut s, &w, EOS);
            assert_eq!(hits(&s), RAM_HIT, "{case}");
        }
        if abort {
            if commits == 1 {
                w = step(&mut s, 2);
            }
            cancel.cancel();
            assert!(s.all_step_seqs_cancelled(&w));
            assert_eq!(s.commit_aborted_step(&w), [2]);
        }
        let before = if commits == 0 { NO_HIT } else { RAM_HIT };
        assert_eq!((hits(&s), s.running_count()), (before, 0), "{case}");

        // A reconnect finds the boundary in the GPU cache, with or without an earlier hit.
        let _again = enqueue(&mut s, 3, long_revisit()[..65].to_vec(), None);
        assert!(s.hostkv_next_restore().unwrap().is_none());
        let w = step(&mut s, 3);
        assert_eq!(hits(&s), before, "{case}");
        commit(&mut s, &w, EOS);
        let (requests, tokens, restores, extra, native) = before;
        let native_hit = (requests + 1, tokens + 64, restores, extra, native + 64);
        assert_eq!(hits(&s), native_hit, "{case}");
    }
}

#[test]
fn a_preempted_revisit_claims_the_prefix_once() {
    for (used, evicted) in [(false, false), (true, false), (false, true)] {
        let case = format!("used {used}, evicted {evicted}");
        let mut s = metered(4, 1024, 4);
        let _client = revisit(&mut s);
        if used {
            let w = step(&mut s, 2);
            commit(&mut s, &w, EOS);
        } else {
            s.admit_waiting();
        }
        assert_eq!(s.running_count(), 1);
        let before = if used { RAM_HIT } else { NO_HIT };
        assert_eq!(hits(&s), before, "{case}");
        s.preempt_running_at(0);
        if evicted {
            evict_native(&mut s);
        }
        assert!(s.hostkv_next_restore().unwrap().is_none());

        let w = step(&mut s, 2);
        if !used {
            // The credit belongs to the restored blocks, which may be gone by now.
            assert_eq!(w.input.positions[0], if evicted { 0 } else { 64 });
        }
        assert_eq!(hits(&s), before, "{case}");
        commit(&mut s, &w, EOS);
        let after = if evicted { NO_HIT } else { RAM_HIT };
        assert_eq!(hits(&s), after, "{case}");
    }
}

#[test]
fn a_lane_chunk_claims_the_prefix_when_it_completes() {
    for (commits, cancelled) in [(0, false), (1, false), (1, true)] {
        let case = format!("{commits} commits, cancelled {cancelled}");
        let mut s = scheduler(4, 1024, 4, true, false);
        s.hostkv_set_ram_sizes(1 << 30, PAGE_BYTES);
        let (cancel, _rx) = revisit(&mut s);
        assert_eq!(s.try_admit_to_lane(), 1);
        let chunk = s.next_lane_chunk(PrefillLaneTier::Restricted).unwrap();
        assert_eq!(chunk.input.step.positions[0], 64);
        take_bindings(&mut s, true);
        assert_eq!(hits(&s), NO_HIT, "{case}");
        if cancelled {
            cancel.cancel();
            assert_eq!(s.cancel_idle_lane_jobs(), 0);
        }
        if commits == 1 {
            assert!(!s.complete_lane_chunk(2, chunk.next_computed_tokens));
            assert_eq!(hits(&s), RAM_HIT, "{case}");
        }
        if cancelled {
            assert!(!s.has_active_lane_jobs());
            continue;
        }
        if commits == 1 {
            s.next_lane_chunk(PrefillLaneTier::Restricted).unwrap();
            take_bindings(&mut s, true);
        }

        // The chunk in flight fails, and Main takes the request over.
        s.disable_prefill_lane_and_requeue("test");
        let before = if commits == 0 { NO_HIT } else { RAM_HIT };
        assert_eq!(hits(&s), before, "{case}");
        assert!(s.hostkv_next_restore().unwrap().is_none());
        let w = step(&mut s, 2);
        if commits == 0 {
            assert_eq!(w.input.positions[0], 64);
        }
        assert_eq!(hits(&s), before, "{case}");
        commit(&mut s, &w, EOS);
        assert_eq!(hits(&s), RAM_HIT, "{case}");
    }
}

// Only a different accepted continuation makes the reused state worth
// keeping ahead of a current turn. Leave just enough RAM for two states.
#[test]
fn real_prompt_successors_decide_whether_a_replay_survives_pressure() {
    for mtp in [false, true] {
        for change in [false, true] {
            let mut s =
                scheduler_with_budget(2, 32, 6, false, mtp, 2 * (STATE_BYTES + 2 * INDEX_BYTES));
            let mut tokens = vec![11; 2 * PAGE + 3];
            let a = save_turn(&mut s, 2, 1, &tokens);
            if change {
                tokens[2 * PAGE + usize::from(mtp)] += 1;
            }
            let _client = enqueue(&mut s, 2, tokens, None);
            let w = step(&mut s, 2);
            assert_eq!(w.restore_gdn_copies.len(), 1);
            commit(&mut s, &w, EOS);
            assert!(!s.hostkv_has_saves());
            for id in [3, 4] {
                run_turn(&mut s, id, &[id as i32; 2 * PAGE + 3], Some(id));
                let batch = s.hostkv_next_save().unwrap();
                finish(&mut s, &batch, 2);
            }
            assert_eq!(history(&mut s).longest(a.as_slice()).is_some(), change);
        }
    }
}

#[test]
fn a_second_restore_can_finish_while_a_shared_one_drains() {
    let mut s = metered(4, 64, 6);
    save_turn(&mut s, 4, 1, &[11; 33]);
    save_turn(&mut s, 4, 2, &[22; 49]);
    evict_native(&mut s);
    let a = enqueue(&mut s, 3, vec![11; 33], None);
    let peer = enqueue(&mut s, 4, vec![11; 33], None);
    let _b = enqueue(&mut s, 5, vec![22; 49], None);
    let mut pair = [None, None];
    s.hostkv_poll_restore(&mut pair);
    s.hostkv_batch_sent();
    let first = pair[0].take().unwrap();
    assert_eq!(first.indices.len(), 2);
    assert_eq!(
        stats(&s).restore.copy.in_flight as usize,
        onecat_hostkv::prefix::COPY_DEPTH
    );
    a.0.cancel();
    s.evict_cancelled();
    for rank in 0..3 {
        copied(&mut s, &first, rank, 7);
    }
    peer.0.cancel();
    s.evict_cancelled();
    if onecat_hostkv::prefix::COPY_DEPTH == 1 {
        assert!(pair[1].is_none());
        assert_eq!(vote(&mut s, &first, 3, true), Some(false));
        pair[1] = s.hostkv_next_restore().unwrap();
    }
    let other = pair[1].take().unwrap();
    assert_eq!(other.indices.len(), 3);
    for rank in 0..4 {
        copied(&mut s, &other, rank, 10);
    }
    let work = step(&mut s, 5);
    assert_eq!(work.input.positions, [48]);
    commit(&mut s, &work, EOS);
    if onecat_hostkv::prefix::COPY_DEPTH == 2 {
        assert_eq!(vote(&mut s, &first, 3, true), Some(false));
    }
    let st = stats(&s);
    assert_eq!(
        (st.restore.copy.submitted, st.restore.published, st.pending),
        (2, 1, 0)
    );
    assert_eq!((st.prefix.restores, st.prefix.extra_tokens), (1, 48));
    assert_eq!(st.restore.copy.peak_batch_bytes, 40);
}
