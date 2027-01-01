// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The end of an answer becomes a checkpoint, so the next turn reuses the answer from cache.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::super::{ContinuousScheduler, ScheduledStep, ScheduledWork};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenOutput,
};

const ACTIVE: usize = 16;
const PREFIX_START: i32 = 16;

fn tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn sched(tail: bool) -> ContinuousScheduler {
    drafting_sched(tail, 0)
}

fn drafting_sched(tail: bool, mtp_steps: usize) -> ContinuousScheduler {
    ContinuousScheduler::new(
        PagedKvPool::new(4096, 16, true),
        ACTIVE,
        4,
        4096,
        262_144,
        true,
        mtp_steps,
        4,
        vec![63],
    )
    .with_hybrid_prefix_cache(PREFIX_START, 16)
    .with_sparse_checkpoint_policy(
        SparseCheckpointPolicy::sparse_default()
            .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
    )
    .with_tail_snapshots(tail)
}

#[derive(Default)]
struct Run {
    cached: usize,
    restored_from: Vec<i32>,
    tail_saves: Vec<(i32, i32, i32)>,
}

fn request(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
    tx: mpsc::UnboundedSender<TokenOutput>,
) -> GenerateRequest {
    GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    }
}

fn run(s: &mut ContinuousScheduler, id: u64, prompt: Vec<i32>, max_tokens: usize) -> Run {
    let mut r = steps(s, id, prompt, max_tokens);
    r.tail_saves.extend(s.take_tail_saves());
    r
}

/// [`run`] that leaves the answer's copy to the next request's first step, as the engine does.
fn steps(s: &mut ContinuousScheduler, id: u64, prompt: Vec<i32>, max_tokens: usize) -> Run {
    let (tx, mut rx) = mpsc::unbounded_channel();
    s.enqueue(request(id, prompt, max_tokens, tx));
    let tok = tokenizer();
    let mut r = Run::default();
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        r.restored_from
            .extend(step.restore_gdn_copies.iter().map(|&(src, _)| src));
        r.tail_saves.extend_from_slice(&step.tail_saves);
        let sampled = vec![7i32; step.seqs.len()];
        s.commit_step(&step, &sampled, &tok);
    }
    while let Ok(out) = rx.try_recv() {
        r.cached = out.cached_tokens;
    }
    r
}

fn prompt(len: usize, seed: i32) -> Vec<i32> {
    (0..len as i32)
        .map(|i| ((i * 31 + seed) % 59) + 1)
        .collect()
}

#[test]
fn follow_up_turn_reuses_the_answer_up_to_its_last_full_block() {
    let mut s = sched(true);
    let p1 = prompt(100, 3);
    let first = run(&mut s, 1, p1.clone(), 60);
    // 100 prompt + 60 answer tokens, the last one not yet in the KV cache: 159 -> 144.
    // The prompt's checkpoint (96) is copied after its step, the answer's (144) at the end.
    let tokens: Vec<i32> = first.tail_saves.iter().map(|s| s.2).collect();
    assert_eq!(tokens, vec![96, 144], "{:?}", first.tail_saves);
    let (src, dst, _) = first.tail_saves[1];
    assert!((0..ACTIVE as i32).contains(&src));
    assert!((PREFIX_START..PREFIX_START + 16).contains(&dst));

    let mut p2 = p1;
    p2.extend(std::iter::repeat_n(7, 60));
    p2.extend(prompt(20, 11));
    let second = run(&mut s, 2, p2, 1);
    assert_eq!(second.cached, 144);
    assert_eq!(second.restored_from, vec![dst]);
}

#[test]
fn without_tail_snapshots_the_follow_up_stops_at_the_prompt() {
    let mut s = sched(false);
    let p1 = prompt(100, 3);
    let first = run(&mut s, 1, p1.clone(), 60);
    assert!(first.tail_saves.is_empty());
    let mut p2 = p1;
    p2.extend(std::iter::repeat_n(7, 60));
    p2.extend(prompt(20, 11));
    let second = run(&mut s, 2, p2, 1);
    assert!(second.cached <= 96, "cached {}", second.cached);
}

#[test]
fn an_answer_inside_the_prompt_block_saves_only_the_prompt() {
    let mut s = sched(true);
    let first = run(&mut s, 1, prompt(100, 5), 2);
    let tokens: Vec<i32> = first.tail_saves.iter().map(|s| s.2).collect();
    assert_eq!(tokens, vec![96]);
}

#[test]
fn prompt_checkpoints_do_not_cut_the_prefill_chunk() {
    let tok = tokenizer();
    for tail in [false, true] {
        let mut s = sched(tail);
        let (tx, _rx) = mpsc::unbounded_channel();
        s.enqueue(GenerateRequest {
            lora_adapter: None,
            id: 1,
            prompt_tokens: prompt(100, 9),
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 1,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        });
        let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
            panic!("no step");
        };
        let first_chunk = step.seqs[0].chunk_tokens;
        // Without tail copies the chunk stops at the checkpoint (96); with them it reads all 100.
        assert_eq!(first_chunk, if tail { 100 } else { 96 });
        s.commit_step(&step, &[7], &tok);
    }
}

/// The rows of a pass behind which it saves a state on its way.
fn saved_rows(step: &ScheduledStep) -> Vec<i32> {
    step.split_saves.iter().map(|c| c.2).collect()
}

#[test]
fn a_split_save_keeps_the_prompt_in_one_pass_and_the_next_turn_starts_from_it() {
    // Four tokens follow the checkpoint: 3 allowed cut the pass, 4 do not.
    for (rows, split) in [(0, false), (3, false), (4, true), (usize::MAX, true)] {
        let mut s = sched(false).with_split_saves(rows);
        let (tx, _rx) = mpsc::unbounded_channel();
        s.enqueue(request(1, prompt(100, 9), 1, tx));
        let mut passes = Vec::new();
        while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
            passes.push((step.input.num_tokens, saved_rows(&step)));
            s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
        }
        let want = if split {
            vec![(100, vec![96])]
        } else {
            vec![(96, vec![]), (4, vec![])]
        };
        assert_eq!(passes, want);
        let mut next = prompt(100, 9);
        next.extend(prompt(50, 21));
        assert_eq!(run(&mut s, 2, next, 1).cached, 96);
    }
}

/// A native MTP drafter writes the KV of a position once it knows the next token, so its prefixes are
/// keyed by that token too. A pass that runs past the checkpoint knows it.
#[test]
fn a_native_mtp_drafter_keeps_the_prompt_in_one_pass_too() {
    let mut s = drafting_sched(false, 5)
        .with_mtp_prefix_next(true)
        .with_split_saves(usize::MAX);
    let (tx, _rx) = mpsc::unbounded_channel();
    s.enqueue(request(1, prompt(100, 9), 1, tx));
    let mut passes = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        passes.push((step.input.num_tokens, saved_rows(&step)));
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
    }
    assert_eq!(passes, vec![(100, vec![96])]);
    let mut other = prompt(100, 9);
    other[96] += 1;
    assert_eq!(run(&mut s, 2, other, 1).cached, 0);
    let mut next = prompt(100, 9);
    next.extend(prompt(50, 21));
    assert_eq!(run(&mut s, 3, next, 1).cached, 96);
}

#[test]
fn two_prompts_in_one_step_save_their_states_on_the_way() {
    let mut s = sched(false).with_split_saves(64);
    let mut keep = Vec::new();
    for id in 1..=2 {
        let (tx, rx) = mpsc::unbounded_channel();
        s.enqueue(request(id, prompt(100, id as i32 * 7), 1, tx));
        keep.push(rx);
    }
    let mut passes = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        let slots: Vec<_> = step.split_saves.iter().map(|c| c.0).collect();
        assert_eq!(slots, step.input.state_slots);
        passes.push((step.input.num_tokens, saved_rows(&step)));
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
    }
    assert_eq!(passes, vec![(200, vec![96, 196])]);
    for id in 1..=2 {
        let mut next = prompt(100, id as i32 * 7);
        next.extend(prompt(50, 21));
        assert_eq!(run(&mut s, 2 + id, next, 1).cached, 96);
    }
}

/// The first turn's prompt is cached whole; the next one leaves it 48 tokens before its own last
/// whole block.
#[test]
fn a_pass_runs_no_further_past_a_saved_state_than_qwen4_can_go_back() {
    let rows = onecat_plan::ModelFamily::Qwen4Moe.max_rows_after_saved_state(None);
    let mut s = sched(false).with_split_saves(rows);
    let first = prompt(1000, 9);
    run(&mut s, 1, first.clone(), 1);
    let mut next = first[..950].to_vec();
    next.extend(prompt(50, 21));
    let (tx, _rx) = mpsc::unbounded_channel();
    s.enqueue(request(2, next, 1, tx));
    let mut passes = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        let past = saved_rows(&step).first().map(|r| step.input.num_tokens - r);
        assert!(
            past.is_none_or(|n| n as usize <= rows),
            "{past:?} tokens past the save"
        );
        passes.push(step.input.num_tokens);
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
    }
    assert!(!passes.is_empty());
}

#[test]
fn a_loaded_runner_goes_before_its_family_on_rows_past_a_saved_state() {
    let qwen4 = onecat_plan::ModelFamily::Qwen4Moe;
    let family = qwen4.max_rows_after_saved_state(None);
    for (own, rows) in [(None, family), (Some(5), 5), (Some(64), 64)] {
        let s = sched(false).with_drafter(qwen4, None, own);
        assert_eq!(s.split_saves, rows);
    }
}

#[test]
fn a_checkpoint_evicted_after_the_cut_was_chosen_is_not_saved_in_that_pass() {
    let mut s = sched(false).with_split_saves(16);
    run(&mut s, 1, prompt(100, 9), 1);
    let mut next = prompt(100, 9);
    next.extend(prompt(50, 21));
    let (tx, _rx) = mpsc::unbounded_channel();
    s.enqueue(request(2, next, 1, tx));
    let Some(ScheduledWork::Standard(_)) = s.schedule_next() else {
        panic!("no step");
    };
    // Back to the start of a prompt whose first checkpoint, 96, is still cached.
    s.running[0].prompt_processed = 0;
    s.running[0].checkpoint_targets = vec![96, 144];
    let (chunk, passed) = s.choose_prefill_chunk(0, 150, 4096);
    assert_eq!((chunk, &passed[..]), (150, &[144][..]));
    let hash = s.checkpoint_hash(&s.running[0].req, 96).unwrap();
    s.hybrid_cache.as_mut().unwrap().invalidate_hash(hash);
    let mut saves = Vec::new();
    s.plan_split_saves(0, 0, 0, &passed, &mut None, &mut saves, &mut Vec::new());
    assert_eq!(saves.iter().map(|c| c.2).collect::<Vec<_>>(), [144]);
}

/// Four turns of one conversation; `keep_answers` false is a chat template that drops each answer's
/// reasoning, so the next turn starts from the prompt's state and not from the answer's.
fn talk(keep_answers: bool) -> onecat_kv::HybridCacheTierMetrics {
    let mut s = sched(true);
    let mut p = prompt(100, 3);
    for turn in 0..4 {
        let r = steps(&mut s, turn, p.clone(), 60);
        assert!(
            turn == 0 || r.cached > 0,
            "turn {turn} read everything again"
        );
        if keep_answers {
            p.extend(std::iter::repeat_n(7, 60));
        }
        p.extend(prompt(40, 11 + turn as i32));
    }
    s.hybrid_cache
        .as_ref()
        .expect("prefix cache")
        .tier_metrics()
}

#[test]
fn a_turn_leaves_two_states_and_neither_makes_its_start_a_fork() {
    for keep_answers in [true, false] {
        let m = talk(keep_answers);
        // Only the last turn's two states are worth protecting, one of them will be continued.
        assert_eq!(
            (m.fork_count, m.endpoint_count),
            (0, 2),
            "{keep_answers} {m:?}"
        );
    }
}

#[test]
fn gdn_l2_state_eviction_spills_unit_into_l2_hicache_and_restores_on_reprobe() {
    // Reproduces #2086: tight L1 GDN slots (2) + tight L2 HostStateSlab (2) + L2 HostHiCache.
    // Pushing 6 unique prompts overflows L1 -> L2 HostStateSlab -> L2HostHiCache without dropping KV.
    let kv = PagedKvPool::new(256, 16, true);
    let mut s = ContinuousScheduler::new(kv, ACTIVE, 4, 4096, 4096, true, 0, 1, vec![])
        .with_hybrid_prefix_cache(PREFIX_START, 2)
        .with_l2_state_cache(2)
        .with_hicache(512 * 1024, 1024);
    s.set_hicache_max_gdn_snapshots(32);

    let mut prompts = Vec::new();
    let mut saw_state_slab_spill = false;
    for i in 0..6u64 {
        let p = prompt(80, 100 + (i as i32) * 37);
        prompts.push(p.clone());
        let (tx, _rx) = mpsc::unbounded_channel();
        s.enqueue(request(i + 1, p, 1, tx));
        while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
            if step
                .hicache_evict_ops
                .iter()
                .any(|op| op.src_state_slab_slot.is_some())
            {
                saw_state_slab_spill = true;
            }
            s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
        }
    }
    assert!(
        saw_state_slab_spill,
        "overflowing L2 HostStateSlab must emit host-to-host HiCacheEvictOp spillover (#2086)"
    );
    assert!(
        s.kv_pool.l2_cached_blocks() > 0,
        "GDN L2 HiCache KV blocks must be > 0 after HostStateSlab overflow"
    );

    // Re-probe the oldest spilled prompt (prompts[0]) -> must restore BOTH KV blocks and GDN snapshot from L2!
    let (tx, mut rx) = mpsc::unbounded_channel();
    s.enqueue(request(99, prompts[0].clone(), 1, tx));
    let mut restored_from_l2 = false;
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        if step
            .hicache_prefetch_ops
            .iter()
            .any(|op| op.dst_gdn_snapshot_slot.is_some())
        {
            restored_from_l2 = true;
        }
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
    }
    let mut cached_on_reprobe = 0usize;
    while let Ok(out) = rx.try_recv() {
        cached_on_reprobe = cached_on_reprobe.max(out.cached_tokens);
    }
    assert!(
        restored_from_l2,
        "re-probing spilled GDN prompt must prefetch KV + state snapshot from L2 HiCache"
    );
    assert_eq!(cached_on_reprobe, 64);
    assert!(s.kv_pool.hicache_metrics().l2_prefetch_hits > 0);
}

#[test]
fn pending_tail_save_pins_kv_radix_leaf_until_gpu_copy_completes() {
    // Tiny KV pool (12 blocks * 16 = 192 tokens) with tail snapshots enabled.
    let kv = PagedKvPool::new(12, 16, true);
    let mut s = ContinuousScheduler::new(kv, ACTIVE, 4, 4096, 4096, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(PREFIX_START, 16)
        .with_tail_snapshots(true);

    // Run request 1 (80 prompt + 20 generated -> tail checkpoint at 96 tokens = 6 blocks).
    // Leave pending tail save queued (not yet executed by GPU worker).
    let p1 = prompt(80, 17);
    let _ = steps(&mut s, 1, p1, 20);
    assert!(
        !s.pending_tail_saves.is_empty(),
        "answer tail save must be queued until next GPU step executes it"
    );
    let (_, pending_dst, _) = s.pending_tail_saves[0];
    let pending_hash = s
        .pending_tail_save_pins
        .iter()
        .find(|&&(slot, _, _)| slot == pending_dst)
        .map(|&(_, h, pinned_kv)| {
            assert!(pinned_kv, "pending tail save must pin KV radix leaf");
            h
        })
        .expect("pending tail save pin must exist");

    // Enqueue a second unrelated prompt (80 tokens = 5 blocks) forcing KV pressure; because
    // the pending tail-save leaf is pinned in UnifiedRadixCache, its KV block + GDN slot cannot
    // be evicted before the next step drains `pending_tail_saves`!
    let (tx2, _rx2) = mpsc::unbounded_channel();
    s.enqueue(request(2, prompt(80, 91), 1, tx2));
    let Some(ScheduledWork::Standard(step2)) = s.schedule_next() else {
        panic!("expected step for req 2");
    };
    assert!(
        step2
            .tail_saves
            .iter()
            .any(|&(_, dst, _)| dst == pending_dst),
        "pending tail save must still be intact and dispatched on next step"
    );
    assert!(
        s.hybrid_cache
            .as_ref()
            .is_some_and(|hc| hc.contains(pending_hash)),
        "pending tail-save checkpoint must not be invalidated before GPU execution"
    );
    s.commit_step(&step2, &vec![7i32; step2.seqs.len()], &tokenizer());
    assert!(
        !s.pending_tail_save_pins
            .iter()
            .any(|&(slot, _, _)| slot == pending_dst),
        "req 1 tail save pin must be released after step commit"
    );
}

fn small_pool(blocks: usize, chunk: usize) -> ContinuousScheduler {
    let kv = PagedKvPool::new(blocks, 16, true);
    ContinuousScheduler::new(kv, ACTIVE, 4, chunk, 4096, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(PREFIX_START, 16)
        .with_tail_snapshots(true)
}

/// Runs `requests` (prompt, answer length) side by side until nothing is left to schedule and checks
/// that each gets its whole answer. Returns whether a pending copy ever held the last free blocks.
fn all_are_answered(s: &mut ContinuousScheduler, requests: Vec<(Vec<i32>, usize)>) -> bool {
    let mut rxs = Vec::new();
    for (i, (prompt, max_tokens)) in requests.into_iter().enumerate() {
        let (tx, rx) = mpsc::unbounded_channel();
        s.enqueue(request(100 + i as u64, prompt, max_tokens, tx));
        rxs.push((rx, max_tokens));
    }
    let mut full = false;
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
        full |= !s.pending_tail_save_pins.is_empty() && s.kv_pool.free_blocks() == 0;
    }
    for (i, (rx, max_tokens)) in rxs.iter_mut().enumerate() {
        let mut last = None;
        while let Ok(out) = rx.try_recv() {
            last = Some(out);
        }
        let last = last.unwrap_or_else(|| panic!("request {i} got no answer"));
        assert_eq!(
            last.finish_reason,
            Some(FinishReason::Length),
            "request {i}"
        );
        assert_eq!(last.completion_tokens, *max_tokens, "request {i}");
    }
    full
}

#[test]
fn an_idle_engine_reads_a_prompt_that_needs_the_blocks_of_a_pending_copy() {
    let mut s = small_pool(12, 4096);
    // 80 prompt + 20 answer tokens: the state at 96 waits for its copy and holds six blocks.
    let _ = steps(&mut s, 1, prompt(80, 17), 20);
    assert!(!s.pending_tail_saves.is_empty(), "a copy must be pending");
    // The next prompt needs nine, and so does the one after it, for which the state of that one waits.
    for seed in [91, 53, 37] {
        all_are_answered(&mut s, vec![(prompt(130, seed), 1)]);
    }
}

#[test]
fn a_prompt_read_halfway_goes_on_when_its_neighbour_ends() {
    // Prompt and answer steps take turns, 16 tokens each prompt step. The answer ends when the
    // prompt still needs up to three blocks more than the pool has left; the sizes around that
    // point let it end a little earlier and later too.
    let mut full = false;
    for blocks in 66..=74 {
        let mut s = small_pool(blocks, 16);
        let requests = vec![(prompt(32, 17), 65), (prompt((blocks - 3) * 16, 91), 1)];
        full |= all_are_answered(&mut s, requests);
    }
    assert!(full, "a pending copy must have held the last free blocks");
}

#[test]
fn an_answer_goes_on_when_its_neighbours_copy_holds_the_last_blocks() {
    // Both read 80 tokens. The first ends at 96 of them, just when the other needs a new block.
    let mut s = small_pool(12, 4096);
    let two = vec![(prompt(80, 17), 17), (prompt(80, 91), 40)];
    assert!(all_are_answered(&mut s, two));
}

#[test]
fn no_answer_is_preempted_for_the_blocks_of_a_pending_copy() {
    // As above with two answers that go on.
    let mut s = small_pool(18, 4096);
    let three = vec![
        (prompt(80, 17), 17),
        (prompt(80, 91), 40),
        (prompt(80, 53), 40),
    ];
    assert!(all_are_answered(&mut s, three));
    assert_eq!(s.policy.telemetry_snapshot(&s.running).preemptions_total, 0);
}

#[test]
fn pure_sliding_window_cache_skips_state_unit_eviction_of_global_kv() {
    let kv = PagedKvPool::new(64, 16, true);
    let mut s = ContinuousScheduler::new(kv, ACTIVE, 4, 4096, 4096, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache_kind(PREFIX_START, 2, true)
        .with_tail_snapshots(true);
    let p1 = prompt(80, 1);
    let p2 = prompt(80, 100);
    let p3 = prompt(80, 200);
    let _ = run(&mut s, 1, p1.clone(), 1);
    let _ = run(&mut s, 2, p2, 1);
    let _ = run(&mut s, 3, p3, 1);
    // Even though SWA snapshot slots (cap=2) evicted p1's state, Global KV blocks MUST remain
    // resident in L1 RadixCache (not destroyed by state-unit eviction).
    assert!(
        s.kv_pool.match_prompt_prefix_blocks(&p1) >= 4,
        "pure SWA models must not unit-evict Global KV when SWA snapshot slots roll over"
    );
}

#[test]
fn prefill_lane_defers_prompts_with_premix_l2_state_hit_to_main_path() {
    let kv = PagedKvPool::new(256, 16, true);
    let mut s = ContinuousScheduler::new(kv, ACTIVE, 4, 4096, 4096, true, 0, 1, vec![])
        .with_hybrid_prefix_cache(PREFIX_START, 1)
        .with_l2_state_cache(4)
        .with_prefill_lane(onecat_plan::PrefillLanePlan {
            enabled: true,
            restricted_sms: 16,
            full_sms: 64,
            min_prompt_tokens: 64,
            chunk_restricted: 64,
            chunk_full: 64,
            max_concurrent_jobs: 2,
            prefer_main_when_idle: false,
            estimated_vram_reserve_bytes: 0,
            disabled_reason: None,
        });

    // Seed p1 (128 tokens) into L1 GDN slot 0, then push p2 (128 tokens) to demote p1's state
    // into Premix CPU L2 state cache while keeping p1's KV blocks warm in GPU L1.
    let p1 = prompt(128, 7);
    let p2 = prompt(128, 55);
    let _ = run(&mut s, 1, p1.clone(), 1);
    let _ = run(&mut s, 2, p2, 1);
    assert!(
        s.l2_state_metrics().used >= 1,
        "p1 state must be demoted to Premix L2 state cache"
    );

    // Enqueue p1_ext (p1 + 128 new tokens = 256 tokens >= min_prompt_tokens).
    // `try_admit_to_lane` MUST reject it so Main Path runs `StateL2PromoteOp` first!
    let mut p1_ext = p1;
    p1_ext.extend(prompt(128, 88));
    let (tx, _rx) = mpsc::unbounded_channel();
    s.enqueue(request(3, p1_ext, 1, tx));
    assert_eq!(
        s.try_admit_to_lane(),
        0,
        "Prefill Lane must not admit a prompt requiring Premix L2 state promotion"
    );
}

#[test]
fn long_window_prompt_reuses_the_block_before_an_edited_suffix_when_slots_allow() {
    for (slots, expected) in [(3, 65_536), (8, 131_056)] {
        let pool = PagedKvPool::new(34_525, 16, true);
        let mut s = ContinuousScheduler::new(pool, 1, 1, 4096, 266_240, true, 0, 0, vec![63])
            .with_hybrid_prefix_cache_kind(1, slots, true)
            .with_tail_snapshots(true)
            .with_sparse_checkpoint_policy(
                SparseCheckpointPolicy::sparse_default()
                    .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
            );
        let mut first = prompt(131_078, 3);
        first[131_075] = 63;
        let mut next = first[..131_062].to_vec();
        next.extend(prompt(65_546, 11));
        let saved = run(&mut s, 1, first, 39);
        let hit = run(&mut s, 2, next, 1);
        assert_eq!(hit.cached, expected, "{:?}", saved.tail_saves);
        assert!(saved.tail_saves.iter().any(|s| s.2 == 131_072));
        assert!(saved.tail_saves.iter().any(|s| s.2 == 65_536));
    }
}
