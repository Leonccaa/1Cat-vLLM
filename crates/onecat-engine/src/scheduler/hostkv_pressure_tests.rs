// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

/// Install as many RAM pages as native blocks, the least a plan can offer.
fn tight_scheduler(blocks: usize, slots: usize) -> ContinuousScheduler {
    let mut s = scheduler(2, blocks, slots, false, false);
    let budget = Budget {
        pages_per_owner: blocks,
        index_bytes: INDEX_BYTES,
        state_bytes: STATE_BYTES,
        prefix_bytes: 1 << 24,
    };
    s.enable_hostkv(2, budget, None, DraftWindow { pages: 0 }, false)
        .unwrap();
    s
}

fn prompt(pages: &[i32], tail: usize) -> Vec<i32> {
    let mut tokens: Vec<_> = pages.iter().flat_map(|&t| [t; PAGE]).collect();
    tokens.resize(tokens.len() + tail, 1);
    tokens
}

// Reuse every native block without a dispatch, so the RAM history keeps its pages.
fn evict_native_only(s: &mut ContinuousScheduler) {
    let blocks = s.kv_pool.total_blocks();
    s.kv_pool.register_sequence(10_000, &[], false).unwrap();
    s.kv_pool.append_slots(10_000, blocks * PAGE).unwrap();
    s.sync_hybrid_evictions();
    s.kv_pool.free_sequence(10_000);
}

fn run_until_decode(s: &mut ContinuousScheduler, id: u64) {
    for _ in 0..4 {
        let w = step(s, id);
        commit(s, &w, 42);
        if w.input.is_pure_decode {
            return;
        }
    }
    panic!("request {id} did not reach decode");
}

#[test]
fn a_full_pool_dispatches_while_a_save_keeps_a_recomputed_prefix() {
    let mut s = tight_scheduler(5, 3);
    let old = save_turn(&mut s, 2, 1, &prompt(&[11, 12], 1));
    evict_native_only(&mut s);
    let new = run_turn(&mut s, 2, &prompt(&[11, 13], 1), None);
    let save = s.hostkv_next_save().unwrap();
    assert_eq!(save.indices.len(), 1);
    assert_eq!(vote(&mut s, &save, 0, true), None);

    // The save holds two blocks. This request fills the other three and starts decoding.
    let _client = enqueue(&mut s, 3, prompt(&[14, 15], 4), None);
    run_until_decode(&mut s, 3);
    assert_eq!(s.kv_pool.free_blocks(), 0);
    assert_eq!(vote(&mut s, &save, 1, true), Some(false));
    assert_eq!(history(&mut s).longest(new.as_slice()), None);
    assert_eq!(history(&mut s).longest(old.as_slice()), None);
}

#[test]
fn a_yielded_restore_never_stalls_other_work_and_its_waiter_recomputes() {
    let mut s = tight_scheduler(4, 3);
    let key = save_turn(&mut s, 2, 1, &prompt(&[11, 12], 1));
    evict_native_only(&mut s);
    // Another request computes the first page again, in a different RAM page.
    run_turn(&mut s, 2, &prompt(&[11], 1), None);
    let peer = s.hostkv_next_save().unwrap();
    finish(&mut s, &peer, 2);
    let _waiter = enqueue(&mut s, 3, prompt(&[11, 12], 1), None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    assert_eq!(restore.indices.len(), 1);

    let decoder = enqueue(&mut s, 4, prompt(&[14], 4), None);
    run_until_decode(&mut s, 4);
    assert!(s.hostkv_waiting(3));
    assert!(s.hostkv_next_restore().unwrap().is_none());

    assert_eq!(vote(&mut s, &restore, 0, true), None);
    assert_eq!(vote(&mut s, &restore, 1, true), Some(false));
    // The shorter endpoint of the other request is still there.
    assert_eq!(history(&mut s).longest(key.as_slice()), Some(1));
    decoder.0.cancel();
    s.evict_cancelled();
    assert!(s.hostkv_next_restore().unwrap().is_none());
    assert!(!s.hostkv_waiting(3));
    let w = step(&mut s, 3);
    assert_eq!(w.input.positions[0], PAGE as i32);
    commit(&mut s, &w, 42);
}

/// A restore for request 3 gave its pages to request 4 and has one rank left to answer.
/// Since then request 3 recomputed its last page, next to the new request 5. Both queued a
/// save in the same step and now decode.
struct Yielded {
    s: ContinuousScheduler,
    restore: HostKvSnapshotBatch,
    keys: [PrefixKey; 2],
    clients: Vec<Client>,
}

type Client = (CancellationToken, UnboundedReceiver<TokenOutput>);

fn long_running(s: &mut ContinuousScheduler, id: u64, tokens: Vec<i32>) -> Client {
    let client = enqueue(s, id, tokens, None);
    s.waiting.back_mut().unwrap().req.sampling.max_tokens = 100;
    client
}

impl Yielded {
    fn new() -> Self {
        let mut s = tight_scheduler(10, 4);
        save_turn(&mut s, 2, 1, &prompt(&[11, 12, 13, 14, 15], 1));
        evict_native_only(&mut s);
        // Computing four pages again leaves four spare ones that only RAM history keeps.
        run_turn(&mut s, 2, &prompt(&[11, 12, 13, 14], 1), None);
        let peer = s.hostkv_next_save().unwrap();
        finish(&mut s, &peer, 2);
        let prompts = [prompt(&[11, 12, 13, 14, 15], 1), prompt(&[21], 1)];
        let keys = prompts
            .each_ref()
            .map(|p| s.admission_prefix_key(p, &[], 0, usize::MAX));
        let [waiter, other] = prompts;
        let mut clients = vec![long_running(&mut s, 3, waiter)];
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        assert_eq!(vote(&mut s, &restore, 0, true), None);

        // Request 4 takes the last spare page. Its own save completes before the others queue.
        let _client = enqueue(&mut s, 4, prompt(&[20], 1), None);
        let page = step(&mut s, 4);
        commit(&mut s, &page, 42);
        let save = s.hostkv_next_save().unwrap();
        assert!(!history(&mut s).restore_yielded());
        let tail = step(&mut s, 4);
        commit(&mut s, &tail, EOS);
        assert!(history(&mut s).restore_yielded());
        finish(&mut s, &save, 2);

        clients.push(long_running(&mut s, 5, other));
        let mut t = Self {
            s,
            restore,
            keys,
            clients,
        };
        while t.s.running_count() < 2 || t.s.running.iter().any(|r| r.is_prefilling()) {
            assert_eq!(t.step(&[]), 2);
        }
        assert_eq!(t.queued(), 2);
        t
    }

    /// What the coordinator does around a dispatch. Returns the number of rows that ran.
    fn step(&mut self, finish: &[u64]) -> usize {
        assert!(self.s.hostkv_next_restore().unwrap().is_none());
        assert!(self.s.hostkv_next_save().is_none());
        let Some(ScheduledWork::Standard(w)) = self.s.schedule_next() else {
            return 0;
        };
        take_bindings(&mut self.s, false);
        let ends = |id| finish.contains(&id);
        let tokens: Vec<_> = w
            .seqs
            .iter()
            .map(|q| if ends(q.seq_id) { EOS } else { 42 })
            .collect();
        self.s.commit_step_fast(&w, &tokens);
        w.seqs.len()
    }

    fn queued(&self) -> u64 {
        self.s.hostkv_stats().unwrap().save.queued
    }

    fn drain_restore(&mut self) {
        assert_eq!(vote(&mut self.s, &self.restore, 1, true), Some(false));
        assert!(self.s.hostkv_next_restore().unwrap().is_none());
    }

    fn save_next(&mut self, key: usize) {
        let save = self.s.hostkv_next_save().expect("the save was kept");
        let key = self.keys[key].as_slice();
        assert_eq!(save.indices.len(), key.len());
        finish(&mut self.s, &save, 2);
        assert_eq!(history(&mut self.s).longest(key), Some(key.len()));
    }
}

#[test]
fn queued_saves_outlive_a_yielded_restore_and_are_all_published() {
    let mut t = Yielded::new();
    // One request ends normally. Its save does not depend on it any more.
    assert_eq!(t.step(&[5]), 2);
    assert_eq!(t.step(&[]), 1);
    assert_eq!(t.queued(), 2);
    t.drain_restore();
    t.save_next(0);
    t.save_next(1);
    assert!(t.s.hostkv_next_save().is_none());
    let save = t.s.hostkv_stats().unwrap().save;
    assert_eq!(save.skipped, Default::default());
    assert_eq!((save.candidates, save.copy.completed), (5, 5));
}

#[test]
fn cancelling_a_request_withdraws_its_save_while_the_yielded_restore_drains() {
    let mut t = Yielded::new();
    let free = t.s.kv_pool.free_blocks();
    t.clients[0].0.cancel();
    assert_eq!(t.step(&[]), 1);
    // The recomputed page and the tail. The restore still holds its own target.
    assert_eq!(t.s.kv_pool.free_blocks(), free + 2);
    assert!(t.s.hostkv_restore_cancelled(t.restore.batch_id));
    assert_eq!(t.queued(), 1);
    t.drain_restore();
    t.save_next(1);
    assert!(t.s.hostkv_next_save().is_none());
    let save = t.s.hostkv_stats().unwrap().save;
    assert_eq!((save.withdrawn, save.queued), (1, 0));
    assert_eq!(save.skipped, Default::default());
}

#[test]
fn sleep_drops_the_queue_and_waits_only_for_the_yielded_restore() {
    let mut t = Yielded::new();
    assert_eq!(t.step(&[3, 5]), 2);
    assert_eq!(t.queued(), 2);
    t.s.hostkv_pause_restore();
    t.s.hostkv_discard_queued_saves();
    assert!(!t.s.hostkv_has_saves() && t.s.hostkv_busy());
    assert_eq!(vote(&mut t.s, &t.restore, 1, true), Some(false));
    assert!(!t.s.hostkv_busy());
    assert_eq!(t.s.kv_pool.free_blocks(), 10);
}

#[test]
fn a_decoder_takes_the_blocks_of_a_queued_save_instead_of_waiting_for_the_restore() {
    let mut t = Yielded::new();
    assert_eq!(t.step(&[5]), 2);
    // Request 3 grows past the last free block. Only the save of request 5 can give one.
    while t.s.running[0].kv_len <= 8 * PAGE {
        assert_eq!(t.step(&[]), 1, "at {} tokens", t.s.running[0].kv_len);
    }
    assert!(history(&mut t.s).restore_yielded());
    let save = t.s.hostkv_stats().unwrap().save;
    assert_eq!((save.queued, save.skipped.native_pressure), (1, 1));
    t.drain_restore();
    t.save_next(0);
}

#[test]
fn busy_handoff_finishes_the_prompt_before_saving_its_checkpoint() {
    for cancel in [false, true] {
        let mut s = scheduler(4, 512, 3, true, false);
        let _bg = enqueue(&mut s, 1, vec![9], None);
        let bg = step(&mut s, 1);
        commit(&mut s, &bg, 42);

        let client = enqueue(&mut s, 2, vec![7; 2048 + PAGE], None);
        assert_eq!(s.try_admit_to_lane(), 1);
        let chunk = s.next_lane_chunk(PrefillLaneTier::Full).unwrap();
        assert_eq!(chunk.next_computed_tokens, 2048);
        take_bindings(&mut s, true);
        assert!(s.complete_lane_chunk(2, 2048));
        assert!(s.hostkv_has_saves());
        assert!(s.hostkv_next_save().is_none());
        if cancel {
            client.0.cancel();
            s.evict_cancelled();
            assert!(s.hostkv_next_save().is_none());
            assert!(!s.hostkv_has_saves());
            continue;
        }
        let tail = step(&mut s, 2);
        assert_eq!(tail.input.positions[0], 2048);
        commit(&mut s, &tail, 42);
        let save = s.hostkv_next_save().unwrap();
        assert_eq!(save.indices.len(), 128);
        finish(&mut s, &save, 4);
        assert_eq!(s.hostkv_save_stats().unwrap().published, 1);
    }
}

#[test]
fn evicting_an_archived_checkpoint_keeps_resident_kv_until_block_pressure() {
    for tp in [2, 4] {
        let mut s = scheduler(tp, 256, 2, false, true);
        let prompt = vec![11; 1025];
        let key = save_turn(&mut s, tp, 1, &prompt);
        save_turn(&mut s, tp, 2, &[22; 1025]);
        save_turn(&mut s, tp, 3, &[33; 1025]);

        // A third state displaced the first of two slots. The KV and index
        // blocks still fit, so only the missing checkpoint should travel.
        let _client = enqueue(&mut s, 4, prompt.clone(), None);
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        assert_eq!(restore.indices.len(), 0);
        assert_eq!(restore.states.len(), 1);
        finish(&mut s, &restore, tp);
        let w = step(&mut s, 4);
        assert_eq!(w.restore_gdn_copies[0].0, restore.states[0].0);
        commit(&mut s, &w, EOS);
        assert!(!s.hostkv_has_saves());

        // Reclaiming physical blocks must still work, including the orphan leaves.
        evict_native(&mut s);
        let _client = enqueue(&mut s, 5, prompt, None);
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        assert_eq!(restore.indices.len(), key.len());
        finish(&mut s, &restore, tp);
    }
}

#[test]
fn a_rejected_save_does_not_keep_an_unusable_prefix_resident() {
    let mut s = scheduler(2, 256, 1, false, true);
    let key = run_turn(&mut s, 1, &[11; 1025], None);
    let save = s.hostkv_next_save().unwrap();
    assert_eq!(vote(&mut s, &save, 0, true), None);
    assert_eq!(vote(&mut s, &save, 1, false), Some(false));
    assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), key.len());
    save_turn(&mut s, 2, 2, &[22; 1025]);
    assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 0);
    assert_eq!(history(&mut s).longest(key.as_slice()), None);
}

#[test]
fn state_lifetime_a_cached_parent_survives_its_unarchived_child() {
    let mut s = scheduler_with_budget(4, 256, 2, false, false, 256)
        .with_radix_eviction_policy(onecat_kv::RadixEvictionPolicy::Lru);
    let key = save_turn(&mut s, 4, 1, &[11; 65]);
    for (i, t) in [11, 22, 33].into_iter().enumerate() {
        run_turn(&mut s, i as u64 + 2, &[t; 129], None);
        assert!(s.hostkv_next_save().is_none());
        s.hostkv_retired();
    }
    assert_eq!(history(&mut s).longest(key.as_slice()), Some(4));
    assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 4);
    let _client = enqueue(&mut s, 5, vec![11; 65], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    assert!(restore.indices.is_empty());
    finish(&mut s, &restore, 4);
    assert_eq!(step(&mut s, 5).input.positions[0], 64);
}

#[test]
fn state_lifetime_a_last_copy_releases_idle_kv() {
    let mut s = scheduler_with_budget(4, 256, 2, false, false, 512)
        .with_radix_eviction_policy(onecat_kv::RadixEvictionPolicy::Lru);
    let key = save_turn(&mut s, 4, 1, &[11; 65]);
    save_turn(&mut s, 4, 2, &[22; 65]);
    save_turn(&mut s, 4, 3, &[33; 65]);
    assert_eq!(history(&mut s).longest(key.as_slice()), None);
    assert!(!s.hostkv_retired().is_empty());
    assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 0);
}

#[test]
fn state_lifetime_ram_eviction_preserves_a_live_gpu_checkpoint() {
    let mut s = scheduler_with_budget(4, 256, 2, false, false, 256);
    let key = save_turn(&mut s, 4, 1, &[11; 65]);
    save_turn(&mut s, 4, 2, &[22; 65]);
    assert_eq!(history(&mut s).longest(key.as_slice()), None);
    assert!(!s.hostkv_retired().is_empty());
    assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 4);
    let _client = enqueue(&mut s, 3, vec![11; 65], None);
    assert!(s.hostkv_next_restore().unwrap().is_none());
    assert_eq!(step(&mut s, 3).input.positions[0], 64);
}

#[test]
fn state_lifetime_a_rebuilt_chain_recovers_its_ram_parent_anchor() {
    let mut s = scheduler_with_budget(4, 256, 2, false, false, 512)
        .with_radix_eviction_policy(onecat_kv::RadixEvictionPolicy::Lru);
    let a = run_turn(&mut s, 1, &[11; 65], Some(9));
    let save = s.hostkv_next_save().unwrap();
    finish(&mut s, &save, 4);
    let b = run_turn(&mut s, 2, &[11; 129], None);
    let save = s.hostkv_next_save().unwrap();
    assert_eq!(save.indices.len(), 4);
    finish(&mut s, &save, 4);
    evict_native(&mut s);
    // Restore B, including A's four blocks, without restoring A's state.
    let _long = enqueue(&mut s, 3, vec![11; 129], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    assert_eq!(restore.indices.len(), 8);
    finish(&mut s, &restore, 4);
    let w = step(&mut s, 3);
    assert_eq!(w.input.positions[0], 128);
    commit(&mut s, &w, EOS);
    // A large uncached turn and a new turn in A's session displace B.
    run_turn(&mut s, 4, &[33; 273], None);
    assert!(s.hostkv_next_save().is_none());
    run_turn(&mut s, 5, &[22; 65], Some(9));
    let save = s.hostkv_next_save().unwrap();
    finish(&mut s, &save, 4);
    s.hostkv_retired();
    assert_eq!(history(&mut s).longest(b.as_slice()), Some(4));
    assert_eq!(s.kv_pool.match_prefix_len(a.as_slice()), 4);
    let _parent = enqueue(&mut s, 6, vec![11; 65], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    assert!(restore.indices.is_empty());
    finish(&mut s, &restore, 4);
    assert_eq!(step(&mut s, 6).input.positions[0], 64);
}

#[test]
fn state_lifetime_busy_saves_do_not_displace_kv_for_an_unstarted_restore() {
    let mut seen = Vec::new();
    for blocks in [256, 295, 296] {
        let mut s = scheduler(2, blocks, 2, false, false)
            .with_radix_eviction_policy(onecat_kv::RadixEvictionPolicy::Lru);
        s.hostkv.as_mut().unwrap().draft = DraftWindow { pages: 128 };
        save_turn(&mut s, 2, 1, &[11; 2049]);
        let long = run_turn(&mut s, 2, &[11; 2561], None);
        let save = s.hostkv_next_save().unwrap();
        assert_eq!(save.indices.len(), 32);
        finish(&mut s, &save, 2);
        evict_native(&mut s);
        let _long = enqueue(&mut s, 3, vec![11; 2561], None);
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        finish(&mut s, &restore, 2);
        let w = step(&mut s, 3);
        assert_eq!(w.input.positions[0], 2560);
        commit(&mut s, &w, EOS);

        run_turn(&mut s, 4, &[22; 65], None);
        let x = s.hostkv_next_save().unwrap();
        run_turn(&mut s, 5, &[33; 65], None);
        let (cancel, _short) = enqueue(&mut s, 6, vec![11; 2049], None);
        assert_eq!(s.kv_pool.match_prefix_len(long.as_slice()), 160);
        assert!(s.hostkv_next_restore().unwrap().is_none());
        assert_eq!(s.hostkv_recall_stats().submitted, 1);
        assert_eq!(s.kv_pool.free_blocks(), blocks - 8);
        let resident = s.kv_pool.match_prefix_len(long.as_slice());
        cancel.cancel();
        s.evict_cancelled();
        finish(&mut s, &x, 2);
        let y = s.hostkv_next_save().unwrap();
        finish(&mut s, &y, 2);
        let _again = enqueue(&mut s, 7, vec![11; 2561], None);
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        seen.push((resident, restore.indices.len()));
        finish(&mut s, &restore, 2);
        assert_eq!(step(&mut s, 7).input.positions[0], 2560);
    }
    assert_eq!(seen, [(160, 0); 3]);
}

/// A decoder takes the blocks of a Lane job whose checkpoint is on its way to RAM.
#[test]
fn a_lane_job_that_gives_way_leaves_its_save_alone() {
    let mut s = scheduler(4, 700, 6, true, false);
    let _decoder = long_running(&mut s, 1, vec![9; 40]);
    s.waiting.back_mut().unwrap().req.sampling.max_tokens = 20_000;
    let mut word = 100;
    let mut main = |s: &mut ContinuousScheduler| {
        let Some(ScheduledWork::Standard(w)) = s.schedule_next() else {
            return false;
        };
        word += 1;
        commit(s, &w, word);
        true
    };
    while s.active_generated_len(1).unwrap_or(0) < 2 {
        assert!(main(&mut s));
    }
    let own = s.hostkv_next_save().unwrap();
    finish(&mut s, &own, 4);
    // Both prompts share 128 blocks, so the first job saves a checkpoint there.
    let long = |end: i32| -> Vec<i32> {
        (0..4400)
            .map(|p| if p < 2048 { p } else { end + p })
            .collect()
    };
    let clients = [
        enqueue(&mut s, 2, long(10_000), None),
        enqueue(&mut s, 3, long(20_000), None),
    ];
    let mut save = None;
    for _ in 0..40 {
        s.try_admit_to_lane();
        let Some(c) = s.next_lane_chunk(PrefillLaneTier::Restricted) else {
            break;
        };
        take_bindings(&mut s, true);
        assert!(!s.complete_lane_chunk(c.req_id, c.next_computed_tokens));
        save = s.hostkv_next_save();
        if save.is_some() {
            break;
        }
    }
    let save = save.expect("a checkpoint inside the prompt");
    assert_eq!(save.indices.len(), 128);
    for rank in 0..3 {
        assert_eq!(vote(&mut s, &save, rank, true), None);
    }
    let jobs = s.lane_active_jobs();
    while s.lane_active_jobs() > 0 {
        assert!(main(&mut s), "{} of {jobs} jobs left", s.lane_active_jobs());
    }
    // Neither prompt comes back, so only the decoder asks for blocks.
    clients.iter().for_each(|c| c.0.cancel());
    // The job is gone and its other blocks are free. Those 128 are not, and nobody got them.
    assert!(s.hostkv_save_cancelled(save.batch_id));
    let held = |s: &ContinuousScheduler| {
        let table = s.kv_pool.block_table(1).unwrap();
        save.indices.iter().filter(|x| table.contains(&x.0)).count()
    };
    let own = s.kv_pool.block_table(1).unwrap().len();
    assert!(s.kv_pool.free_blocks() <= 700 - own - 128);
    while s.decoders_fit() {
        assert!(main(&mut s));
        assert_eq!(held(&s), 0);
    }
    assert_eq!(s.kv_pool.free_blocks(), 0);
    let made = s.active_generated_len(1);
    assert!(!main(&mut s), "the last rank still reads them");
    assert_eq!((s.running_count(), s.active_generated_len(1)), (1, made));
    assert_eq!(vote(&mut s, &save, 3, true), Some(false));
    assert_eq!(s.kv_pool.free_blocks(), 128);
    assert!(main(&mut s));
    assert_eq!(held(&s), 1);
}

#[test]
fn only_the_conflicting_save_waits_for_a_yielded_restore_in_a_wider_window() {
    let mut t = Yielded::new();
    let mut batches = [None, None];
    t.s.hostkv_poll_saves(&mut batches);
    let mut issued = batches.into_iter().flatten();
    if onecat_hostkv::prefix::COPY_DEPTH == 2 {
        let other = issued.next().unwrap();
        assert_eq!(other.indices.len(), 1);
        finish(&mut t.s, &other, 2);
        assert_eq!(history(&mut t.s).longest(t.keys[1].as_slice()), Some(1));
    }
    assert!(issued.next().is_none());
    t.drain_restore();
    t.save_next(0);
}
