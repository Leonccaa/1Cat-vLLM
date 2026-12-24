// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! CPU integration: use native dispatch, checkpoints, bindings and history.
//! Model forward results and per-rank copy completions are supplied by the test.

use onecat_hostkv::{
    draft::DraftWindow,
    prefix::{Budget, History},
};
use onecat_kv::{HybridCheckpointLevel, PrefixKey};
use onecat_models::{HostKvBinding, HostKvSnapshotBatch, HostKvSnapshotDirection};
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use super::{
    ContinuousScheduler, GenerateRequest, PagedKvPool, SchedulePolicy, ScheduledStep, ScheduledWork,
};
use crate::request::{CancellationToken, FinishReason, SamplingParams, TokenOutput};

const PAGE: usize = 16;
const INDEX_BYTES: usize = 32;
const STATE_BYTES: usize = 128;
const EOS: i32 = 63;

#[path = "hostkv_stats_tests.rs"]
mod stats;

fn scheduler(tp: usize, blocks: usize, slots: usize, lane: bool, mtp: bool) -> ContinuousScheduler {
    scheduler_with_budget(tp, blocks, slots, lane, mtp, 1 << 24)
}

fn scheduler_with_budget(
    tp: usize,
    blocks: usize,
    slots: usize,
    lane: bool,
    mtp: bool,
    bytes: usize,
) -> ContinuousScheduler {
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(blocks, PAGE, true).with_dcp_size(tp / 2),
        16,
        8,
        4096,
        100_000,
        true,
        if mtp { 3 } else { 0 },
        4,
        vec![EOS],
    )
    .with_hybrid_prefix_cache(16, slots)
    .with_hybrid_checkpoint_level(HybridCheckpointLevel::Minimal)
    .with_schedule_policy(SchedulePolicy::Fcfs)
    .with_mtp_prefix_next(mtp);
    if lane {
        let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 << 30, 4, true, 8, true);
        plan.prefer_main_when_idle = false;
        s = s.with_prefill_lane(plan);
    }
    s.enable_hostkv(
        tp,
        Budget {
            pages_per_owner: 2 * blocks,
            index_bytes: INDEX_BYTES,
            state_bytes: STATE_BYTES,
            prefix_bytes: bytes,
        },
        None,
        DraftWindow { pages: 0 },
        lane,
    )
    .unwrap();
    s
}

fn take_bindings(s: &mut ContinuousScheduler, lane: bool) -> Vec<HostKvBinding> {
    s.hostkv_take_bindings(lane).unwrap()
}

fn history(s: &mut ContinuousScheduler) -> &mut History {
    &mut s.hostkv.as_mut().unwrap().history
}

fn enqueue(
    s: &mut ContinuousScheduler,
    id: u64,
    prompt_tokens: Vec<i32>,
    session_id: Option<u64>,
) -> (CancellationToken, UnboundedReceiver<TokenOutput>) {
    enqueue_sampled(
        s,
        id,
        prompt_tokens,
        SamplingParams {
            max_tokens: 4,
            session_id,
            ..SamplingParams::default()
        },
    )
}

fn enqueue_sampled(
    s: &mut ContinuousScheduler,
    id: u64,
    prompt_tokens: Vec<i32>,
    sampling: SamplingParams,
) -> (CancellationToken, UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = unbounded_channel();
    let cancel = CancellationToken::new();
    s.enqueue(GenerateRequest {
        id,
        prompt_tokens,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling,
        token_mask: None,
        prefix_leader_id: None,
        lora_adapter: None,
        cancel: cancel.clone(),
        tx,
    });
    (cancel, rx)
}

fn step(s: &mut ContinuousScheduler, id: u64) -> ScheduledStep {
    let Some(ScheduledWork::Standard(w)) = s.schedule_next() else {
        panic!("expected Main work for request {id}");
    };
    assert_eq!(w.seqs.len(), 1);
    assert_eq!(w.seqs[0].seq_id, id);
    w
}

fn commit(s: &mut ContinuousScheduler, w: &ScheduledStep, token: i32) {
    take_bindings(s, false);
    s.commit_step_fast(w, &[token]);
}

fn run_turn(
    s: &mut ContinuousScheduler,
    id: u64,
    prompt: &[i32],
    session: Option<u64>,
) -> PrefixKey {
    let key = s.admission_prefix_key(prompt, &[], 0, usize::MAX);
    let _client = enqueue(s, id, prompt.to_vec(), session);
    for _ in 0..=prompt.len().div_ceil(PAGE) {
        let w = step(s, id);
        commit(s, &w, EOS);
        if s.running_count() == 0 {
            assert!(s.hostkv_has_saves());
            return key;
        }
    }
    panic!("turn did not finish");
}

fn vote(
    s: &mut ContinuousScheduler,
    batch: &HostKvSnapshotBatch,
    rank: usize,
    ok: bool,
) -> Option<bool> {
    s.hostkv_poll_cancellations();
    s.hostkv_rank_complete(
        batch.batch_id,
        rank,
        batch.direction == HostKvSnapshotDirection::Save,
        ok,
    )
    .unwrap()
}

fn finish(s: &mut ContinuousScheduler, batch: &HostKvSnapshotBatch, tp: usize) {
    for rank in (0..tp).rev() {
        assert_eq!(vote(s, batch, rank, true), (rank == 0).then_some(true));
    }
}

fn save_turn(s: &mut ContinuousScheduler, tp: usize, id: u64, prompt: &[i32]) -> PrefixKey {
    let key = run_turn(s, id, prompt, None);
    let save = s.hostkv_next_save().unwrap();
    assert_eq!(save.indices.len(), key.len());
    finish(s, &save, tp);
    assert_eq!(history(s).longest(key.as_slice()), Some(key.len()));
    key
}

// Native allocation pressure, with no model step or checkpoint creation. Do not
// rebuild the scheduler: the original binding table and RAM history must survive.
fn evict_native(s: &mut ContinuousScheduler) {
    let id = 10_000;
    let blocks = s.kv_pool.total_blocks();
    assert_eq!(s.kv_pool.free_blocks(), blocks);
    s.kv_pool.register_sequence(id, &[], false).unwrap();
    s.kv_pool.append_slots(id, blocks * PAGE).unwrap();
    take_bindings(s, false);
    s.sync_hybrid_evictions();
    s.kv_pool.free_sequence(id);
    assert_eq!(s.kv_pool.radix_cached_blocks(), 0);
}

#[test]
fn delayed_restore_blocks_only_dependents_and_survives_unrelated_binding_sync() {
    for tp in [2, 4] {
        let mut s = scheduler(tp, 64, 3, false, false);
        let key = save_turn(&mut s, tp, 1, &[11; 65]);
        let pages = history(&mut s).pages(key.as_slice()).unwrap();
        evict_native(&mut s);
        let _a = enqueue(&mut s, 2, vec![11; 65], None);
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        let active_slots = s.free_gdn_slots.len();
        let decoder = enqueue(&mut s, 3, vec![22; 1], None);
        for rank in 1..tp {
            assert_eq!(vote(&mut s, &restore, rank, true), None);
        }
        assert_eq!(vote(&mut s, &restore, tp - 1, true), None);

        let w = step(&mut s, 3);
        assert_eq!(s.free_gdn_slots.len(), active_slots - 1);
        let (fresh, revoked): (Vec<_>, Vec<_>) = take_bindings(&mut s, false)
            .into_iter()
            .partition(|b| b.generation != 0);
        // Everything the eviction left idle, and the private targets among it.
        assert_eq!(revoked.len(), s.kv_pool.total_blocks() - 1);
        for &(block, _) in &restore.indices {
            assert!(revoked.iter().any(|b| b.block == block && b.page == 0));
        }
        assert_eq!(
            fresh.len(),
            1,
            "only the decoder gets a binding during the transfer"
        );
        assert_eq!(Some(&[fresh[0].block][..]), s.kv_pool.block_table(3));
        s.commit_step_fast(&w, &[42]);
        let w = step(&mut s, 3);
        assert!(w.input.is_pure_decode);
        let (stats, _) = s.commit_step_fast(&w, &[43]);
        assert_eq!(stats.decode_tokens, 1);
        assert!(s.hostkv_next_restore().unwrap().is_none());
        assert!(s.hostkv_waiting(2));
        assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 0);
        assert_eq!(s.hostkv_recall_stats().ram_hit_tokens, 0);

        assert_eq!(vote(&mut s, &restore, 0, true), Some(true));
        assert_eq!(vote(&mut s, &restore, 0, true), None);
        assert_eq!(s.kv_pool.match_prefix_len(key.as_slice()), 4);
        assert_eq!(s.kv_pool.count_unpinned_prefix_blocks(key.as_slice()), 0);
        assert_eq!(s.prefix_cache_hits(), 0);
        let updates = take_bindings(&mut s, false);
        assert_eq!(updates.len(), 4);
        for ((binding, &(block, _)), page) in updates.iter().zip(&restore.indices).zip(pages) {
            assert_eq!((binding.block, binding.page), (block, page.local));
            assert_eq!(block as usize % (tp / 2), page.owner);
            assert_eq!(
                binding.generation,
                s.kv_pool.block_generation(block as usize)
            );
        }
        decoder.0.cancel();
        let w = step(&mut s, 2);
        assert_eq!(w.input.positions, [64]);
        assert_eq!(w.restore_gdn_copies[0].0, restore.states[0].0);
        assert_eq!(s.hostkv_recall_stats().published, 1);
        assert_eq!(s.hostkv_recall_stats().ram_hit_tokens, 0);
        commit(&mut s, &w, EOS);
        assert_eq!(s.hostkv_recall_stats().ram_hit_tokens, 64);
    }
}

#[test]
fn same_key_follower_takes_over_after_original_waiter_cancels() {
    let mut s = scheduler(4, 64, 1, false, false);
    save_turn(&mut s, 4, 1, &[11; 65]);
    evict_native(&mut s);
    let a = enqueue(&mut s, 2, vec![11; 65], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    let _b = enqueue(&mut s, 3, vec![11; 70], None);
    a.0.cancel();
    s.evict_cancelled();
    assert!(s.hostkv_next_restore().unwrap().is_none());
    assert!(!s.hostkv_restore_cancelled(restore.batch_id));
    assert!(s.schedule_next().is_none());
    assert_eq!(s.reject_unadmittable_waiting(), 0);
    finish(&mut s, &restore, 4);
    assert_eq!(s.hostkv_recall_stats().used, 0);
    let w = step(&mut s, 3);
    assert_eq!(w.input.positions, [64, 65, 66, 67, 68, 69]);
    commit(&mut s, &w, EOS);
    assert_eq!(s.hostkv_recall_stats().submitted, 1);
    assert_eq!(s.hostkv_recall_stats().used, 1);
}

#[test]
fn last_waiter_cancel_reclaims_only_its_restore_hold() {
    for published in [false, true] {
        let mut s = scheduler(2, 64, 1, false, false);
        let key = save_turn(&mut s, 2, 1, &[11; 65]);
        evict_native(&mut s);
        let a = enqueue(&mut s, 2, vec![11; 65], None);
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        if published {
            finish(&mut s, &restore, 2);
        } else {
            assert_eq!(vote(&mut s, &restore, 0, true), None);
        }
        a.0.cancel();
        s.evict_cancelled();
        if !published {
            assert!(s.hostkv_restore_cancelled(restore.batch_id));
            assert_eq!(s.kv_pool.free_blocks(), 60);
            assert!(s.hostkv_restore_in_flight());
            assert_eq!(s.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 0);
            assert_eq!(vote(&mut s, &restore, 1, true), Some(false));
        }
        assert!(!s.hostkv_restore_in_flight());
        assert_eq!(s.kv_pool.free_blocks(), 64);
        assert_eq!(
            s.kv_pool.match_prefix_len(key.as_slice()),
            if published { 4 } else { 0 }
        );
        assert_eq!(s.hostkv_recall_stats().ram_hit_tokens, 0);
        let cache = s.hybrid_cache.as_mut().unwrap();
        assert_eq!(cache.alloc_checkpoint_slot(), Some(restore.states[0].0));
    }
}

#[test]
fn native_peer_wins_common_blocks_and_only_the_missing_suffix_earns_ram_credit() {
    for native_len in [32, 64] {
        let mut s = scheduler(4, 128, 3, false, false);
        let key = save_turn(&mut s, 4, 1, &[11; 65]);
        evict_native(&mut s);
        let _peer = enqueue(&mut s, 2, vec![11; native_len + 1], None);
        let w = step(&mut s, 2);
        let peer_slot = w.save_gdn_copies[0].1;
        let peer_blocks = s.kv_pool.block_table(2).unwrap().to_vec();
        take_bindings(&mut s, false);
        let _a = enqueue(&mut s, 3, vec![11; 65], None);
        let restore = s.hostkv_next_restore().unwrap().unwrap();
        s.commit_step_fast(&w, &[42]);
        assert_eq!(
            s.kv_pool.match_prefix_len(key.as_slice()),
            native_len / PAGE
        );
        // Finish the peer while the follower still waits. The queued save holds
        // the peer's exact checkpoint slot even after the request has exited.
        let tail = step(&mut s, 2);
        commit(&mut s, &tail, EOS);
        finish(&mut s, &restore, 4);
        // The finished peer also gives up its private tail.
        let (rebound, retired): (Vec<_>, Vec<_>) = take_bindings(&mut s, false)
            .into_iter()
            .partition(|b| b.generation != 0);
        assert_eq!(retired.len(), 1);
        assert!(!s.kv_pool.is_live_block(retired[0].block as usize));
        assert_eq!(rebound.len(), (64 - native_len) / PAGE);
        assert!(rebound.iter().all(|b| !peer_blocks.contains(&b.block)));
        let w = step(&mut s, 3);
        assert_eq!(w.input.positions, [64]);
        assert_eq!(
            w.restore_gdn_copies[0].0,
            if native_len == 64 {
                peer_slot
            } else {
                restore.states[0].0
            }
        );
        assert_eq!(
            &s.kv_pool.block_table(3).unwrap()[..peer_blocks.len()],
            peer_blocks
        );
        commit(&mut s, &w, EOS);
        let stats = s.hostkv_recall_stats();
        assert_eq!(
            (stats.native_hit_tokens, stats.ram_hit_tokens),
            (native_len as u64, (64 - native_len) as u64)
        );
    }
}

#[test]
fn concurrent_save_failure_retires_only_its_records_and_only_after_drain() {
    let mut s = scheduler(4, 64, 2, false, false);
    let a = save_turn(&mut s, 4, 1, &[11; 33]);
    evict_native(&mut s);
    let b = run_turn(&mut s, 2, &[22; 33], None);
    let save = s.hostkv_next_save().unwrap();
    let _recall = enqueue(&mut s, 3, vec![11; 33], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    assert_eq!(s.kv_pool.free_blocks(), 60);
    let mut retired = vec![save.states[0].1];
    retired.extend(save.indices.iter().map(|&(_, record)| record));
    assert_eq!(vote(&mut s, &save, 0, false), None);
    assert_eq!(vote(&mut s, &restore, 0, true), None);
    assert_eq!(vote(&mut s, &save, 1, true), None);
    assert_eq!(vote(&mut s, &save, 2, true), None);
    assert!(history(&mut s).take_retired().is_empty());
    assert_eq!(history(&mut s).longest(b.as_slice()), None);
    assert_eq!(s.kv_pool.free_blocks(), 60);
    assert_eq!(vote(&mut s, &save, 3, true), Some(false));
    assert_eq!(s.kv_pool.free_blocks(), 62);
    let mut removed = history(&mut s).take_retired();
    removed.sort_unstable();
    retired.sort_unstable();
    assert_eq!(removed, retired);
    assert!(s.hostkv_restore_in_flight());
    assert_eq!(history(&mut s).longest(a.as_slice()), Some(2));
    for rank in 1..4 {
        assert_eq!(
            vote(&mut s, &restore, rank, true),
            (rank == 3).then_some(true)
        );
    }
    assert!(history(&mut s).take_retired().is_empty());
    assert_eq!(step(&mut s, 3).input.positions, [32]);
}

#[test]
fn save_pressure_does_not_age_waiting_requests_without_a_main_step() {
    let mut s = scheduler(2, 4096, 2, false, false);
    s.max_concurrency = 1;
    run_turn(&mut s, 1, &[11; 32_753], None);
    let save = s.hostkv_next_save().unwrap();
    assert_eq!(save.indices.len(), 2047);
    let _a = enqueue(&mut s, 2, vec![22; 49_152], None);
    for _ in 0..8 {
        let work = step(&mut s, 2);
        assert_eq!(work.input.num_tokens, 4096);
        commit(&mut s, &work, EOS);
    }
    assert_eq!(s.kv_pool.free_blocks(), 1);
    let _b = enqueue(&mut s, 3, vec![33], None);
    assert_eq!(vote(&mut s, &save, 0, true), None);
    for _ in 0..3 {
        assert!(s.schedule_next().is_none());
        assert_eq!(s.running_count(), 1);
        assert_eq!(s.waiting[0].wait_steps, 0);
    }
    assert_eq!(vote(&mut s, &save, 1, true), Some(true));
    assert_eq!(step(&mut s, 2).input.positions[0], 32_768);
    assert_eq!(s.waiting[0].wait_steps, 1);
}

#[test]
fn restored_63489_token_prompt_uses_only_one_more_page_on_main() {
    let mut s = scheduler(4, 4096, 2, true, false);
    let prompt = vec![11; 63_489];
    let key = save_turn(&mut s, 4, 1, &prompt);
    evict_native(&mut s);
    let _a = enqueue(&mut s, 2, prompt, None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    assert_eq!(restore.indices.len(), 3968);
    assert_eq!(s.try_admit_to_lane(), 0);
    finish(&mut s, &restore, 4);
    assert_eq!(s.kv_pool.count_unpinned_prefix_blocks(key.as_slice()), 0);
    assert_eq!(s.kv_pool.free_blocks(), 128);
    assert_eq!(s.try_admit_to_lane(), 0);
    assert_eq!(s.reject_unadmittable_waiting(), 0);
    assert_eq!(step(&mut s, 2).input.positions, [63_488]);
    assert_eq!(s.kv_pool.free_blocks(), 127);
}

#[test]
fn two_busy_checkpoint_slots_queue_multiple_revisits_without_partial_reservations() {
    let mut s = scheduler(2, 64, 2, false, false);
    save_turn(&mut s, 2, 1, &[11; 33]);
    save_turn(&mut s, 2, 2, &[22; 33]);
    evict_native(&mut s);
    run_turn(&mut s, 3, &[33; 33], None);
    let saving = s.hostkv_next_save().unwrap();
    run_turn(&mut s, 4, &[44; 33], None);
    let _a = enqueue(&mut s, 5, vec![11; 33], None);
    let _b = enqueue(&mut s, 6, vec![22; 33], None);
    let _follower = enqueue(&mut s, 7, vec![22; 34], None);
    s.max_concurrency = 1;

    assert_eq!(s.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 0);
    assert!(s.hostkv_next_restore().unwrap().is_none());
    assert_eq!(s.kv_pool.free_blocks(), 60);
    assert!(s.hostkv_next_save().is_none());
    assert!(s.schedule_next().is_none());
    assert_eq!(s.reject_unadmittable_waiting(), 0);
    assert_eq!(s.waiting_count(), 3);
    assert_eq!(s.hostkv_recall_stats().submitted, 0);

    finish(&mut s, &saving, 2);
    let a = s.hostkv_next_restore().unwrap().unwrap();
    finish(&mut s, &a, 2);
    let tail = step(&mut s, 5);
    assert_eq!(tail.input.positions, [32]);
    commit(&mut s, &tail, EOS);
    let b = s.hostkv_next_restore().unwrap().unwrap();
    assert!(s.hostkv_waiting(6) && s.hostkv_waiting(7));
    finish(&mut s, &b, 2);
    for (id, positions) in [(6, &[32][..]), (7, &[32, 33][..])] {
        let tail = step(&mut s, id);
        assert_eq!(tail.input.positions, positions);
        commit(&mut s, &tail, EOS);
    }
    let stats = s.hostkv_recall_stats();
    assert_eq!(
        (
            stats.submitted,
            stats.used,
            stats.ram_hit_tokens,
            stats.native_hit_tokens
        ),
        (2, 2, 64, 32)
    );
    let second_save = s.hostkv_next_save().unwrap();
    finish(&mut s, &second_save, 2);
    assert_eq!(s.hostkv_save_stats().unwrap().published, 4);
}

#[test]
fn mtp_restore_to_lane_hands_off_the_final_token_and_bindings_to_main() {
    let mut s = scheduler(4, 512, 3, true, true);
    let key = save_turn(&mut s, 4, 1, &[11; 65]);
    evict_native(&mut s);
    let exact = enqueue(&mut s, 2, vec![11; 64], None);
    let mut shifted = vec![11; 65];
    shifted[64] = 12;
    let wrong_successor = enqueue(&mut s, 3, shifted, None);
    assert!(s.hostkv_next_restore().unwrap().is_none());
    exact.0.cancel();
    wrong_successor.0.cancel();
    s.evict_cancelled();

    let mut prompt = vec![11; 2113];
    prompt[2112] = 13;
    let extended = s.admission_prefix_key(&prompt, &[], 0, usize::MAX);
    let _a = enqueue(&mut s, 4, prompt, None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    let cold = enqueue(&mut s, 5, vec![22; 2049], None);
    assert_eq!(s.try_admit_to_lane(), 1);
    let cold_chunk = s.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(cold_chunk.req_id, 5);
    take_bindings(&mut s, true);
    cold.0.cancel();
    assert!(!s.complete_lane_chunk(5, cold_chunk.next_computed_tokens));

    finish(&mut s, &restore, 4);
    assert_eq!(s.try_admit_to_lane(), 1);
    assert_eq!(s.hostkv_recall_stats().used, 0);
    let chunk = s.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(chunk.req_id, 4);
    assert_eq!(chunk.input.step.positions[0], 64);
    assert_eq!(chunk.next_computed_tokens, 2112);
    assert_eq!(chunk.input.step.mtp_shifted_tokens.last(), Some(&13));
    assert_eq!(chunk.input.restore_gdn_copies[0].0, restore.states[0].0);
    let lane = take_bindings(&mut s, true);
    assert!(
        restore
            .indices
            .iter()
            .all(|&(block, _)| lane.iter().any(|b| b.block == block))
    );
    assert!(s.complete_lane_chunk(4, chunk.next_computed_tokens));
    let save = s.hostkv_next_save().unwrap();
    assert_eq!(save.indices.len(), 132 - key.len());
    assert_eq!(vote(&mut s, &save, 0, true), None);

    let final_token = step(&mut s, 4);
    assert_eq!(final_token.input.positions, [2112]);
    assert_eq!(final_token.input.token_ids, [13]);
    assert!(final_token.restore_gdn_copies.is_empty());
    let main = take_bindings(&mut s, false);
    for (block, _) in restore.indices {
        assert_eq!(
            main.iter().find(|b| b.block == block),
            lane.iter().find(|b| b.block == block)
        );
    }
    s.commit_step_fast(&final_token, &[EOS]);
    assert_eq!(history(&mut s).longest(extended.as_slice()), Some(4));
    for rank in 1..4 {
        assert_eq!(vote(&mut s, &save, rank, true), (rank == 3).then_some(true));
    }
    assert_eq!(history(&mut s).longest(extended.as_slice()), Some(132));
    assert_eq!(s.hostkv_recall_stats().ram_hit_tokens, 64);
    assert_eq!(s.hostkv_save_stats().unwrap().published, 2);
}

#[derive(Clone, Copy, Debug)]
enum SpecClientExit {
    CancelBeforeReply,
    CloseBeforeReply,
    CloseAfterEos,
}

fn check_spec_save_at_eos(exit: SpecClientExit, stop_strings: bool) {
    let tokenizer = tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
    let publish = matches!(exit, SpecClientExit::CloseAfterEos);
    let outcomes = [0, 2].map(|draft_pages| {
        let case = format!("{exit:?}, draft_pages={draft_pages}, stop_strings={stop_strings}");
        // Native MTP uses the successor key; DFlash2 tracks a separate draft window.
        let mut s = scheduler(2, 64, 4, false, true)
            .with_spec_dynamic(false)
            .with_mtp_prefix_next(draft_pages == 0);
        s.hostkv.as_mut().unwrap().draft = DraftWindow { pages: draft_pages };
        let prompt = vec![11; 65];
        let key = s.admission_prefix_key(&prompt, &[], 0, usize::MAX);
        let (cancel, mut rx) = enqueue_sampled(
            &mut s,
            1,
            prompt,
            SamplingParams {
                max_tokens: 16,
                temperature: 0.0,
                stop_strings: if stop_strings {
                    vec!["never".into()]
                } else {
                    Vec::new()
                },
                ..SamplingParams::default()
            },
        );
        loop {
            let prefill = step(&mut s, 1);
            take_bindings(&mut s, false);
            let (_, pending) = s.commit_step_fast(&prefill, &[42]);
            s.flush_emissions(pending, &tokenizer);
            if prefill.seqs[0].produces_output {
                break;
            }
        }
        assert_eq!(rx.try_recv().unwrap().finish_reason, None, "{case}");
        let save = s.hostkv_next_save().unwrap();
        assert_eq!(save.indices.len(), 4, "{case}");
        assert_eq!(save.draft_blocks.len(), draft_pages, "{case}");
        let Some(ScheduledWork::MtpRound(round)) = s.schedule_next() else {
            panic!("expected a speculative verify round: {case}");
        };
        assert_eq!(round.has_stop_strings, stop_strings, "{case}");
        assert_eq!(round.round.mtp_steps, 3, "{case}");
        take_bindings(&mut s, false);
        // Phase B sees one rank's completion while the source is still live.
        assert_eq!(vote(&mut s, &save, 0, true), None, "{case}");
        match exit {
            SpecClientExit::CancelBeforeReply => cancel.cancel(),
            SpecClientExit::CloseBeforeReply => rx.close(),
            SpecClientExit::CloseAfterEos => {}
        }

        // Rank 0 verify arrives before the next Host KV pump, with EOS first.
        let drafts = [20, 21, 22];
        let verify = [EOS, 21, 22, 23];
        let (stats, sync) = if stop_strings {
            s.commit_mtp_round(&round, &drafts, &verify, None, &tokenizer)
        } else {
            let (stats, sync, pending) = s.commit_mtp_round_fast(&round, &drafts, &verify, None);
            s.flush_emissions(pending, &tokenizer);
            (stats, sync)
        };
        assert_eq!(stats.mtp_rounds, 1, "{case}");
        assert_eq!(stats.decode_tokens, 1, "{case}");
        assert_eq!(s.running_count(), 0, "{case}");
        assert!(sync.is_none(), "{case}");
        if publish {
            assert_eq!(
                rx.try_recv().unwrap().finish_reason,
                Some(FinishReason::Stop),
                "{case}"
            );
        }
        drop(rx);

        assert!(
            s.hostkv_has_saves(),
            "keep the source held until the last rank: {case}"
        );
        assert_eq!(history(&mut s).longest(key.as_slice()), None, "{case}");
        let verdict = vote(&mut s, &save, 1, true);
        let pages = history(&mut s).longest(key.as_slice());
        let stats = s.hostkv_save_stats().unwrap();
        assert!(!s.hostkv_has_saves(), "{case}");
        (verdict, pages, stats.cancelled, stats.published)
    });
    let expected = (
        Some(publish),
        publish.then_some(4),
        u64::from(!publish),
        u64::from(publish),
    );
    assert_eq!(
        outcomes, [expected; 2],
        "{exit:?}, stop_strings={stop_strings}; MTP then DFlash2"
    );
}

#[test]
fn speculative_eos_fast_does_not_publish_after_cancel() {
    check_spec_save_at_eos(SpecClientExit::CancelBeforeReply, false);
}

#[test]
fn speculative_eos_sync_does_not_publish_after_cancel() {
    check_spec_save_at_eos(SpecClientExit::CancelBeforeReply, true);
}

#[test]
fn speculative_eos_fast_does_not_publish_after_early_disconnect() {
    check_spec_save_at_eos(SpecClientExit::CloseBeforeReply, false);
}

#[test]
fn speculative_eos_sync_does_not_publish_after_early_disconnect() {
    check_spec_save_at_eos(SpecClientExit::CloseBeforeReply, true);
}

#[test]
fn speculative_eos_save_survives_receiver_exit_after_terminal_token() {
    for stop_strings in [false, true] {
        check_spec_save_at_eos(SpecClientExit::CloseAfterEos, stop_strings);
    }
}

#[test]
fn exact_ancestor_and_previous_turn_both_survive_a_replacement_save() {
    let budget = 3 * STATE_BYTES + 4 * INDEX_BYTES;
    let mut s = scheduler_with_budget(2, 64, 4, false, true, budget);
    let fork = save_turn(&mut s, 2, 1, &[11; 17]);
    let old = run_turn(&mut s, 2, &[22; 33], Some(9));
    let save_old = s.hostkv_next_save().unwrap();
    finish(&mut s, &save_old, 2);
    let victim = save_turn(&mut s, 2, 3, &[33; 17]);
    assert_eq!(history(&mut s).usage().2, budget);

    // The only eligible victim is being restored. Refuse the replacement
    // rather than retire its live copy or either of the two exact fallbacks.
    evict_native(&mut s);
    let _client = enqueue(&mut s, 4, vec![33; 17], None);
    let restore = s.hostkv_next_restore().unwrap().unwrap();
    let next = run_turn(&mut s, 5, &[11; 33], Some(9));
    assert_eq!(vote(&mut s, &restore, 1, true), None);
    assert!(s.hostkv_next_save().is_none());
    assert_eq!(s.hostkv_save_stats().unwrap().ram_budget, 1);
    assert!(history(&mut s).take_retired().is_empty());
    assert_eq!(history(&mut s).longest(victim.as_slice()), Some(1));
    assert_eq!(vote(&mut s, &restore, 0, true), Some(true));
    let tail = step(&mut s, 4);
    assert_eq!(tail.input.positions, [16]);
    commit(&mut s, &tail, EOS);

    evict_native(&mut s);
    assert_eq!(run_turn(&mut s, 6, &[11; 33], Some(9)), next);
    let save_next = s.hostkv_next_save().unwrap();
    assert_eq!(
        save_next.indices.len(),
        1,
        "the exact common ancestor is shared"
    );
    assert_eq!(history(&mut s).longest(fork.as_slice()), Some(1));
    assert_eq!(history(&mut s).longest(old.as_slice()), Some(2));
    assert_eq!(history(&mut s).longest(victim.as_slice()), None);
    assert_eq!(history(&mut s).take_retired().len(), 2);
    assert_eq!(vote(&mut s, &save_next, 1, true), None);
    assert_eq!(history(&mut s).longest(next.as_slice()), Some(1));
    assert_eq!(history(&mut s).longest(old.as_slice()), Some(2));
    assert!(history(&mut s).take_retired().is_empty());
    assert_eq!(vote(&mut s, &save_next, 0, true), Some(true));
    assert_eq!(history(&mut s).longest(next.as_slice()), Some(2));
    assert_eq!(s.hostkv_save_stats().unwrap().published, 4);
}

#[path = "hostkv_recall_tests.rs"]
mod recall;

#[path = "hostkv_pressure_tests.rs"]
mod pressure;

#[path = "hostkv_leader_tests.rs"]
mod leader;

#[test]
fn running_cancellation_after_the_save_poll_still_withdraws_the_endpoint() {
    for disconnect in [false, true] {
        let mut s = scheduler(2, 64, 2, false, false);
        let (cancel, rx) = enqueue(&mut s, 1, vec![22; 65], None);
        let w = step(&mut s, 1);
        commit(&mut s, &w, 7);
        let batch = s.hostkv_next_save().unwrap();
        assert_eq!(vote(&mut s, &batch, 0, true), None);
        // The client leaves between the first poll and the removal pass.
        s.hostkv_poll_save_cancellations();
        if disconnect {
            drop(rx)
        } else {
            cancel.cancel()
        }
        s.evict_cancelled_running();
        assert_eq!(s.running_count(), 0);
        assert!(history(&mut s).take_retired().is_empty());
        assert_eq!(vote(&mut s, &batch, 1, true), Some(false));
        assert!(!history(&mut s).take_retired().is_empty());
    }
}
