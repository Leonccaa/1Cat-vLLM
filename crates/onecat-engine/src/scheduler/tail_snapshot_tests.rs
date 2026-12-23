// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The end of an answer becomes a checkpoint, so the next turn reuses the answer from cache.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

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
    ContinuousScheduler::new(
        PagedKvPool::new(4096, 16, true),
        ACTIVE,
        4,
        4096,
        262_144,
        true,
        0,
        0,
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

#[test]
fn a_split_save_keeps_the_prompt_in_one_pass_and_the_next_turn_starts_from_it() {
    // Four tokens follow the checkpoint: 3 allowed cut the pass, 4 do not.
    for (rows, split) in [(0, false), (3, false), (4, true), (usize::MAX, true)] {
        let mut s = sched(false).with_split_saves(rows);
        let (tx, _rx) = mpsc::unbounded_channel();
        s.enqueue(request(1, prompt(100, 9), 1, tx));
        let mut passes = Vec::new();
        while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
            passes.push((step.input.num_tokens, step.split_save.map(|c| c.2)));
            s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
        }
        let want = if split {
            vec![(100, Some(96))]
        } else {
            vec![(96, None), (4, None)]
        };
        assert_eq!(passes, want);
        let mut next = prompt(100, 9);
        next.extend(prompt(50, 21));
        assert_eq!(run(&mut s, 2, next, 1).cached, 96);
    }
}

#[test]
fn two_prompts_in_one_step_are_cut_at_their_checkpoints() {
    let mut s = sched(false).with_split_saves(64);
    let mut keep = Vec::new();
    for id in 1..=2 {
        let (tx, rx) = mpsc::unbounded_channel();
        s.enqueue(request(id, prompt(100, id as i32 * 7), 1, tx));
        keep.push(rx);
    }
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        assert!(step.split_save.is_none() || step.input.num_seqs == 1);
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
    }
}

/// The first turn's prompt is cached whole; the next one leaves it 48 tokens before its own last
/// whole block.
#[test]
fn a_pass_runs_no_further_past_a_saved_state_than_qwen4_can_go_back() {
    let rows = onecat_plan::ModelFamily::Qwen4Moe.max_rows_after_saved_state();
    let mut s = sched(false).with_split_saves(rows);
    let first = prompt(1000, 9);
    run(&mut s, 1, first.clone(), 1);
    let mut next = first[..950].to_vec();
    next.extend(prompt(50, 21));
    let (tx, _rx) = mpsc::unbounded_channel();
    s.enqueue(request(2, next, 1, tx));
    let mut passes = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        let past = step.split_save.map(|c| step.input.num_tokens - c.2);
        assert!(
            past.is_none_or(|n| n <= 16),
            "{past:?} tokens past the save"
        );
        passes.push(step.input.num_tokens);
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tokenizer());
    }
    assert!(!passes.is_empty());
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
    assert_eq!((chunk, passed), (150, Some(144)));
    let hash = s.checkpoint_hash(&s.running[0].req, 96).unwrap();
    s.hybrid_cache.as_mut().unwrap().invalidate_hash(hash);
    let saved = s.plan_split_save(0, 0, passed.unwrap(), &mut Vec::new());
    assert_eq!(saved.map(|c| c.2), Some(144));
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
