// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The end of an answer becomes a checkpoint, so the next turn reuses the answer from cache.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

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

fn run(s: &mut ContinuousScheduler, id: u64, prompt: Vec<i32>, max_tokens: usize) -> Run {
    let mut r = steps(s, id, prompt, max_tokens);
    r.tail_saves.extend(s.take_tail_saves());
    r
}

/// [`run`] that leaves the answer's copy to the next request's first step, as the engine does.
fn steps(s: &mut ContinuousScheduler, id: u64, prompt: Vec<i32>, max_tokens: usize) -> Run {
    let (tx, mut rx) = mpsc::unbounded_channel();
    s.enqueue(GenerateRequest {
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
    });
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
