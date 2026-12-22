// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_hostkv::prefix::{Budget, Page, SaveKind};
use onecat_kv::PrefixKey;
use onecat_models::HostKvSnapshotBatch;
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use super::*;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::vision_prefix::KEY_BLOCKS;
use crate::scheduler::{ContinuousScheduler, SchedulePolicy, ScheduledStep, ScheduledWork};

const BS: usize = 16;
const TP: usize = 4;
const LONG: usize = 160;
const SHORT: usize = 128;

fn scheduler(pages: usize, chunk: usize, lane: bool) -> ContinuousScheduler {
    let blocks = 1024;
    let mut pool = PagedKvPool::new(blocks, BS, true).with_dcp_size(TP / 2);
    let budget = Budget {
        pages_per_owner: blocks,
        index_bytes: 1,
        state_bytes: 1,
        prefix_bytes: 1 << 20,
    };
    let state = HostKvState {
        history: History::new(TP, budget).unwrap(),
        bindings: HostKvBindings::new(&mut pool, lane),
        draft: DraftWindow { pages },
        recall: Default::default(),
        saves: HostKvSaves::new(8, blocks),
        draft_blocks: Default::default(),
        transfers: Default::default(),
    };
    let mut s = ContinuousScheduler::new(pool, 16, 8, chunk, 100_000, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(16, 16)
        .with_schedule_policy(SchedulePolicy::Fcfs);
    if lane {
        let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 << 30, 4, true, 8, true);
        plan.prefer_main_when_idle = false;
        s = s.with_prefill_lane(plan);
    }
    s.hostkv = Some(state);
    s
}

fn host(s: &mut ContinuousScheduler) -> &mut HostKvState {
    s.hostkv.as_mut().unwrap()
}

type Client = (CancellationToken, UnboundedReceiver<TokenOutput>);

fn request(s: &mut ContinuousScheduler, id: u64, prompt: &[i32]) -> Client {
    let (tx, rx) = unbounded_channel();
    let cancel = CancellationToken::new();
    s.enqueue(GenerateRequest {
        id,
        prompt_tokens: prompt.to_vec(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 64,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        lora_adapter: None,
        cancel: cancel.clone(),
        tx,
    });
    (cancel, rx)
}

fn step(s: &mut ContinuousScheduler) -> ScheduledStep {
    let Some(ScheduledWork::Standard(w)) = s.schedule_next() else {
        panic!("expected a standard step")
    };
    w
}

fn commit(s: &mut ContinuousScheduler, w: &ScheduledStep) {
    s.commit_step_fast(w, &vec![5; w.seqs.len()]);
}

/// Prefill the whole prompt. Returns the first computed position.
fn prefill(s: &mut ContinuousScheduler, id: u64, lane: bool) -> i32 {
    let mut first = None;
    if lane {
        assert_eq!(s.try_admit_to_lane(), 1);
        while let Some(task) = s.next_lane_chunk(PrefillLaneTier::Full) {
            assert_eq!(task.req_id, id);
            first.get_or_insert(task.input.step.positions[0]);
            s.complete_lane_chunk(id, task.next_computed_tokens);
        }
    }
    loop {
        let w = step(s);
        assert!(!w.input.is_pure_decode);
        first.get_or_insert(w.input.positions[0]);
        commit(s, &w);
        if w.seqs[0].produces_output {
            return first.unwrap();
        }
    }
}

fn close(s: &mut ContinuousScheduler, client: Client) {
    client.0.cancel();
    s.evict_cancelled();
}

fn table(s: &ContinuousScheduler, id: u64) -> Vec<i32> {
    s.kv_pool.block_table(id).unwrap().to_vec()
}

fn covered(s: &ContinuousScheduler, blocks: &[i32]) -> Vec<bool> {
    let state = s.hostkv.as_ref().unwrap();
    let valid = |&id: &i32| state.draft_blocks.valid(&s.kv_pool, id);
    blocks.iter().map(valid).collect()
}

/// An endpoint that only exists in RAM.
fn ram_endpoint(s: &mut ContinuousScheduler, tokens: &[i32]) {
    let key = PrefixKey::from_tokens(tokens, BS);
    let h = &mut host(s).history;
    let blocks: Vec<i32> = (0..key.len() as i32).collect();
    let owner = |b: i32| b as usize % (TP / 2);
    let pages: Vec<_> = blocks
        .iter()
        .map(|&b| h.bind_fresh(owner(b)).unwrap())
        .collect();
    let t = h
        .begin_save(key.as_slice(), &blocks, &pages, 16, (SaveKind::Turn, None))
        .unwrap();
    for rank in 0..TP {
        assert_eq!(
            h.complete(t.batch_id, rank, true),
            (rank == TP - 1).then_some(true)
        );
    }
    for (&b, local) in blocks.iter().zip(pages) {
        assert!(h.release(Page {
            owner: owner(b),
            local
        }));
    }
}

fn vote(s: &mut ContinuousScheduler, b: &HostKvSnapshotBatch, rank: usize, ok: bool) {
    if let Some(adopted) = host(s).history.complete(b.batch_id, rank, ok) {
        s.hostkv_finish_restore(b.batch_id, adopted).unwrap();
    }
}

fn next_save(s: &mut ContinuousScheduler) -> Option<HostKvSnapshotBatch> {
    let state = s.hostkv.as_mut().unwrap();
    state
        .bindings
        .sync(&mut s.kv_pool, &mut state.history)
        .unwrap();
    s.hostkv_next_save()
}

/// Shares SHORT blocks with the long endpoint, then adds `more` of its own.
fn branch(more: usize) -> Vec<i32> {
    let mut tokens = vec![11; SHORT * BS];
    tokens.extend(vec![22; more * BS + 1]);
    tokens
}

#[test]
fn a_reallocated_or_partly_written_block_is_not_covered() {
    let mut pool = PagedKvPool::new(1, BS, true);
    let mut draft = DraftBlocks::default();
    let valid = |d: &DraftBlocks, p: &PagedKvPool| d.rows(p, 0) == BS;
    pool.register_sequence(1, &[], false).unwrap();
    pool.append_slots(1, BS).unwrap();
    draft.write(&pool, &[0], 0, 5);
    assert!(!valid(&draft, &pool));
    draft.write(&pool, &[0], 5, BS);
    assert!(valid(&draft, &pool));
    // Same ID, next owner: rows 0..5 come from a forward without draft context.
    pool.free_sequence(1);
    pool.register_sequence(2, &[], false).unwrap();
    pool.append_slots(2, BS).unwrap();
    assert!(!valid(&draft, &pool));
    draft.write(&pool, &[0], 5, BS);
    assert!(!valid(&draft, &pool));
    draft.restored(&pool, &[-1, 0]);
    assert!(valid(&draft, &pool));
}

#[test]
fn completed_main_and_lane_prefill_is_saved_and_decode_is_not_covered() {
    for lane in [false, true] {
        let mut s = scheduler(2, 700, lane);
        let _client = request(&mut s, 1, &branch(8));
        assert_eq!(prefill(&mut s, 1, lane), 0);
        let n = SHORT + 8;
        let blocks = table(&s, 1);
        assert_eq!(covered(&s, &blocks[..n]), vec![true; n]);
        let mut last = None;
        while let Some(b) = next_save(&mut s) {
            for rank in 0..TP {
                let done = host(&mut s).history.complete(b.batch_id, rank, true);
                assert_eq!(done, (rank == TP - 1).then_some(true));
            }
            s.hostkv_finish_save(b.batch_id, true);
            last = Some(b.draft_blocks);
        }
        assert_eq!(last.unwrap(), blocks[n - 2..n]);
        assert_eq!(s.hostkv_save_stats().unwrap().draft_unavailable, 0);
        // Ordinary decode fills the prompt's last block, without draft context.
        for _ in 0..BS {
            let w = step(&mut s);
            assert!(w.input.is_pure_decode);
            commit(&mut s, &w);
        }
        assert_eq!(covered(&s, &table(&s, 1)[n..]), [false, false]);
    }
}

#[test]
fn a_short_revisit_keeps_its_own_blocks_over_the_holes_of_a_long_restore() {
    for lane in [false, true] {
        let mut s = scheduler(2, 700, lane);
        ram_endpoint(&mut s, &[11; LONG * BS]);
        let long = request(&mut s, 1, &[11; LONG * BS + 1]);
        let b = s.hostkv_next_restore().unwrap().unwrap();
        for rank in 0..TP {
            assert!(
                !s.hostkv
                    .as_ref()
                    .unwrap()
                    .draft_blocks
                    .valid(&s.kv_pool, b.draft_blocks[0])
            );
            vote(&mut s, &b, rank, true);
        }
        assert_eq!(prefill(&mut s, 1, false), (LONG * BS) as i32);
        let restored = table(&s, 1);
        assert_eq!(b.draft_blocks, restored[LONG - 2..LONG]);
        let mut expected = vec![false; LONG];
        expected[LONG - 2..].fill(true);
        assert_eq!(covered(&s, &restored[..LONG]), expected);
        close(&mut s, long);

        // Same leading blocks, but the draft would read the restored holes.
        let short = request(&mut s, 2, &[11; SHORT * BS + 1]);
        assert!(s.hostkv_next_restore().unwrap().is_none());
        assert_eq!(prefill(&mut s, 2, lane), 0);
        let own = table(&s, 2);
        assert!(
            own[..SHORT]
                .iter()
                .all(|&id| s.kv_pool.is_private_block(id as usize))
        );
        assert_eq!(covered(&s, &own[..SHORT]), vec![true; SHORT]);
        assert!(s.hostkv_save_stats().unwrap().draft_unavailable > 0);
        let key = PrefixKey::from_tokens(&[11; SHORT * BS], BS);
        let anchor = key.as_slice()[SHORT - 1];
        assert!(!s.hybrid_cache.as_ref().unwrap().contains(anchor));
        assert!(next_save(&mut s).is_none());
        close(&mut s, short);

        // Once the window lies past the holes, the shared history is safe to reuse.
        let fork = request(&mut s, 3, &branch(8));
        assert_eq!(prefill(&mut s, 3, lane), 0);
        let blocks = table(&s, 3);
        assert_eq!(blocks[..SHORT], restored[..SHORT]);
        let saved = next_save(&mut s).unwrap();
        assert_eq!(saved.draft_blocks, blocks[SHORT + 6..SHORT + 8]);
        close(&mut s, fork);
        let _again = request(&mut s, 4, &branch(8));
        assert_eq!(prefill(&mut s, 4, false), ((SHORT + 8) * BS) as i32);
    }
}

/// Its RAM endpoint cannot be used over the holes, and there is no native checkpoint. That
/// answer stands until the running request leaves.
#[test]
fn a_revisit_that_has_to_recompute_is_not_hashed_again_while_every_slot_is_taken() {
    let looked_up = |s: &mut ContinuousScheduler| {
        let before = KEY_BLOCKS.with(|n| n.get());
        assert!(s.hostkv_next_restore().unwrap().is_none());
        KEY_BLOCKS.with(|n| n.get()) - before
    };
    for evicted in [false, true] {
        let mut s = scheduler(SHORT, 4096, false);
        s.max_concurrency = 1;
        ram_endpoint(&mut s, &[11; SHORT * BS]);
        ram_endpoint(&mut s, &[11; LONG * BS]);
        let long = request(&mut s, 1, &[11; LONG * BS + 1]);
        let b = s.hostkv_next_restore().unwrap().unwrap();
        (0..TP).for_each(|rank| vote(&mut s, &b, rank, true));
        assert_eq!(prefill(&mut s, 1, false), (LONG * BS) as i32);
        let valid = covered(&s, &table(&s, 1)[..SHORT]);
        assert_eq!(valid.iter().filter(|&&v| v).count(), 2 * SHORT - LONG);

        // The cold prompt leaves no room in the key budget for the revisit.
        let cold = request(&mut s, 2, &[22; 1000 * BS + 1]);
        let first = request(&mut s, 3, &[11; SHORT * BS + 1]);
        let _next = request(&mut s, 4, &[11; SHORT * BS + 1]);
        s.waiting.back_mut().unwrap().req.prefix_leader_id = Some(3);
        assert_eq!(looked_up(&mut s), 1000 + 2 * SHORT);
        assert_eq!(host(&mut s).recall.cached_key_words(), 1000);
        // Promote the sibling before the large cold request reaches its wait limit.
        for round in 0..10 {
            if round == 3 {
                first.0.cancel();
                s.evict_cancelled();
                assert_eq!(looked_up(&mut s), SHORT);
            }
            assert_eq!(looked_up(&mut s), 0);
            assert!(!s.hostkv_waiting(if round < 3 { 3 } else { 4 }));
            let w = step(&mut s);
            assert!(w.input.is_pure_decode);
            commit(&mut s, &w);
        }
        close(&mut s, cold);
        close(&mut s, long);
        let mut start = 0;
        if evicted {
            // Without the holes in the way, the same endpoint can be restored after all.
            let tokens = s.kv_pool.free_blocks() * BS;
            let (id, slot, ..) = s.alloc_temp_embed_seq(tokens).unwrap();
            s.free_temp_embed_seq(id, slot);
            let b = s.hostkv_next_restore().unwrap().unwrap();
            assert_eq!(b.indices.len(), SHORT);
            assert!(s.schedule_next().is_none());
            (0..TP).for_each(|rank| vote(&mut s, &b, rank, true));
            start = SHORT * BS;
        } else {
            assert_eq!(looked_up(&mut s), SHORT);
        }
        assert_eq!(prefill(&mut s, 4, false), start as i32);
    }
}

#[test]
fn only_a_restore_adopted_by_every_rank_marks_its_targets() {
    for (refuse, cancel) in [(true, false), (false, true)] {
        let mut s = scheduler(2, 4096, false);
        ram_endpoint(&mut s, &[11; LONG * BS]);
        let client = request(&mut s, 1, &[11; LONG * BS + 1]);
        let b = s.hostkv_next_restore().unwrap().unwrap();
        vote(&mut s, &b, 0, !refuse);
        if cancel {
            client.0.cancel();
        }
        for rank in 1..TP {
            vote(&mut s, &b, rank, true);
        }
        assert!(!s.hostkv_restore_in_flight());
        assert_eq!(covered(&s, &b.draft_blocks), [false, false]);
        assert_eq!(s.kv_pool.free_blocks(), 1024);
    }
}

#[test]
fn no_paged_draft_keeps_native_deduplication_and_tracks_nothing() {
    let mut s = scheduler(0, 4096, false);
    ram_endpoint(&mut s, &[11; LONG * BS]);
    let long = request(&mut s, 1, &[11; LONG * BS + 1]);
    let b = s.hostkv_next_restore().unwrap().unwrap();
    (0..TP).for_each(|rank| vote(&mut s, &b, rank, true));
    prefill(&mut s, 1, false);
    let restored = table(&s, 1);
    close(&mut s, long);
    let _short = request(&mut s, 2, &[11; SHORT * BS + 1]);
    assert_eq!(prefill(&mut s, 2, false), 0);
    assert_eq!(table(&s, 2)[..SHORT], restored[..SHORT]);
    assert!(next_save(&mut s).is_some());
    assert!(host(&mut s).draft_blocks.0.is_empty());
}

#[test]
fn state_lifetime_a_short_revisit_can_replace_idle_blocks_with_missing_draft() {
    for fork in [false, true] {
        let mut s = scheduler(SHORT, 4096, false)
            .with_hybrid_prefix_cache(16, 2)
            .with_radix_eviction_policy(onecat_kv::RadixEvictionPolicy::Lru);
        let mut runs = vec![vec![11; LONG * BS + 1]];
        if fork {
            // This window begins beyond the holes in the shared prefix.
            runs.push(branch(SHORT));
        }
        runs.extend([
            vec![33; 4 * BS + 1],
            vec![44; 4 * BS + 1],
            vec![11; SHORT * BS + 1],
        ]);
        for t in &runs {
            ram_endpoint(&mut s, &t[..t.len() - 1]);
        }
        for (id, t) in (1..).zip(&runs) {
            let client = request(&mut s, id, t);
            let b = s
                .hostkv_next_restore()
                .unwrap()
                .unwrap_or_else(|| panic!("no restore for {id}, fork={fork}"));
            (0..TP).for_each(|rank| vote(&mut s, &b, rank, true));
            assert_eq!(prefill(&mut s, id, false), (t.len() - 1) as i32);
            close(&mut s, client);
        }
    }
}

#[test]
fn state_lifetime_first_short_prefill_can_publish_over_idle_draft_holes() {
    for lane in [false, true] {
        let mut s = scheduler(SHORT, 4096, lane)
            .with_hybrid_prefix_cache(16, 2)
            .with_radix_eviction_policy(onecat_kv::RadixEvictionPolicy::Lru);
        for (id, t) in (1..).zip([vec![11; LONG * BS + 1], vec![22; 65], vec![33; 65]]) {
            ram_endpoint(&mut s, &t[..t.len() - 1]);
            let c = request(&mut s, id, &t);
            let b = s.hostkv_next_restore().unwrap().unwrap();
            (0..TP).for_each(|rank| vote(&mut s, &b, rank, true));
            assert_eq!(prefill(&mut s, id, false), (t.len() - 1) as i32);
            close(&mut s, c);
        }
        // No RAM copy of S. Its first prefill must establish a usable native checkpoint.
        let short = [11; SHORT * BS + 1];
        let c = request(&mut s, 4, &short);
        assert!(s.hostkv_next_restore().unwrap().is_none());
        assert_eq!(prefill(&mut s, 4, lane), 0);
        let b = next_save(&mut s).expect("fresh short endpoint");
        for rank in 0..TP {
            host(&mut s).history.complete(b.batch_id, rank, true);
        }
        s.hostkv_finish_save(b.batch_id, true);
        close(&mut s, c);
        let _again = request(&mut s, 5, &short);
        assert!(s.hostkv_next_restore().unwrap().is_none());
        assert_eq!(prefill(&mut s, 5, false), (SHORT * BS) as i32);
    }
}
