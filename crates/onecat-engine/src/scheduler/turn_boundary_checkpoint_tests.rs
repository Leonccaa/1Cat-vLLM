// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for trailing turn-delimiter hybrid GDN prefix checkpointing.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{
    DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, plan_multiscale_boundaries_with_turn,
    trailing_turn_boundary,
};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

const EOS_TURN: i32 = 63;

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_doc(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(31) ^ seed.wrapping_mul(997)) % 59) + 1) as i32)
        .collect()
}

fn run_req_with_session(
    sched: &mut ContinuousScheduler,
    id: u64,
    prompt: Vec<i32>,
    session_id: Option<u64>,
    tok: &Tokenizer,
) -> usize {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            session_id,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    sched.enqueue(req);
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, tok);
    }
    let mut cached = 0;
    while let Ok(out) = rx.try_recv() {
        cached = out.cached_tokens;
    }
    cached
}

#[test]
fn trailing_turn_boundary_detects_block_crossing_generation_prompt() {
    // Shared prefix of 5002 tokens (5002 % 16 == 10), ending with turn delimiter at 5000,
    // followed by a 7-token assistant/thinking header -> total 5009, replay = 5008.
    let mut prompt = make_doc(1, 5002);
    prompt[5000] = EOS_TURN;
    prompt.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(
        trailing_turn_boundary(&prompt, &[EOS_TURN], 16, 0),
        Some(4992)
    );

    // Non-crossing: prefix 5000 (5000 % 16 == 8) + 7 tokens = 5007 -> replay = 4992,
    // EOS at 4998 is already inside replay block 4992 -> no extra checkpoint needed.
    let mut non_crossing = make_doc(2, 5000);
    non_crossing[4998] = EOS_TURN;
    non_crossing.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(
        trailing_turn_boundary(&non_crossing, &[EOS_TURN], 16, 0),
        None
    );

    // Delimiter on the very last token of a block (`last_eos_idx % 16 == 15`): the whole block
    // ending at `last_eos_idx + 1` is shared prefix. With a 7-token header (`replay == 5008`),
    // `replay` already lands on that exact turn boundary -> None (keep 5008, do not back up to 4992).
    let mut block_end_short = make_doc(4, 5009);
    block_end_short[5007] = EOS_TURN;
    block_end_short.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(
        trailing_turn_boundary(&block_end_short, &[EOS_TURN], 16, 0),
        None
    );

    // Same block-end delimiter followed by a longer header that crosses into the next block
    // (`replay == 5024`): boundary is 5008 (not 4992).
    let mut block_end_long = make_doc(5, 5009);
    block_end_long[5007] = EOS_TURN;
    block_end_long.extend_from_slice(&[10; 17]);
    assert_eq!(
        trailing_turn_boundary(&block_end_long, &[EOS_TURN], 16, 0),
        Some(5008)
    );

    // No turn delimiter near the tail -> None (zero overhead on raw completions).
    let raw = make_doc(3, 5009);
    assert_eq!(trailing_turn_boundary(&raw, &[EOS_TURN], 16, 0), None);

    // Respects min_offset = cached_tokens + 2 * block_size.
    assert_eq!(trailing_turn_boundary(&prompt, &[EOS_TURN], 16, 4976), None);
}

#[test]
fn turn_boundary_replaces_adjacent_replay_as_fork_within_slot_budget() {
    let policy = SparseCheckpointPolicy::sparse_default()
        .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);

    // Tight 1-slot-per-prompt budget: turn boundary 4992 replaces adjacent replay 5008 (no M=16
    // chop, 1 slot total) and is marked as a fork-protected split.
    let (targets_1, periodic_1, splits_1) =
        plan_multiscale_boundaries_with_turn(5009, 16, 0, &[], Some(4992), policy, 1, 1, 0);
    assert_eq!(targets_1, vec![4992]);
    assert!(periodic_1.is_empty());
    assert_eq!(splits_1, vec![4992]);

    // Multi-slot budget: periodic checkpoints stay >= MIN_PERIODIC_BOUNDARY_GAP_TOKENS below 4992
    // and adjacent replay 5008 is omitted.
    let (targets_n, periodic_n, splits_n) =
        plan_multiscale_boundaries_with_turn(20_009, 16, 0, &[], Some(19_984), policy, 16, 2, 4096);
    assert!(targets_n.contains(&19_984));
    assert!(!targets_n.contains(&20_000));
    assert_eq!(splits_n, vec![19_984]);
    assert!(periodic_n.iter().all(|&p| p + 256 <= 19_984));
}

/// A turn that is read in one pass is not cut in two where a periodic checkpoint is due. The one at its
/// end takes that rank, so that it stays when the next turn supersedes it.
#[test]
fn a_turn_read_in_one_pass_is_not_cut_for_a_periodic_checkpoint() {
    let policy = SparseCheckpointPolicy::sparse_default()
        .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);
    let plan = |prompt, cached, turn_end| {
        plan_multiscale_boundaries_with_turn(
            prompt,
            16,
            cached,
            &[],
            turn_end,
            policy,
            256,
            8,
            4096,
        )
    };
    // It crosses 24,576.
    assert_eq!(
        plan(25_121, 23_280, None),
        (vec![25_120], vec![25_120], vec![])
    );
    // It does not.
    assert_eq!(plan(24_001, 23_280, None), (vec![24_000], vec![], vec![]));
    // The end of a turn stays anyway.
    assert_eq!(
        plan(25_125, 23_280, Some(25_104)),
        (vec![25_104], vec![], vec![25_104])
    );
    // Two passes: the first may as well end there.
    assert_eq!(
        plan(28_001, 23_280, None),
        (vec![24_576, 28_000], vec![24_576], vec![])
    );
}

#[test]
fn warm_turn_crossing_block_boundary_survives_session_demotion_and_tight_pool() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(4096, 16, true);
    let session = Some(0x5E55_1042u64);
    // Tight 2-slot pool with 1-turn session soft protection: if the turn-boundary checkpoint were
    // not fork-protected (or consumed 2 slots alongside replay), subsequent same-session turns
    // would demote/evict it before the fork arrives.
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 4096, 32_768, true, 0, 0, vec![EOS_TURN])
        .with_hybrid_prefix_cache(8, 2)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        );
    sched
        .hybrid_cache
        .as_mut()
        .unwrap()
        .set_session_soft_protect_turns(1);

    // 5002-token shared conversation prefix ending with `<|im_end|>\n` (EOS at 5000).
    let mut shared_prefix = make_doc(42, 5002);
    shared_prefix[5000] = EOS_TURN;

    // Request 1 (warm): shared_prefix + 7-token generation header -> 5009 tokens (replay = 5008).
    // Replaces replay with fork-protected turn checkpoint at 4992, consuming only 1 of 2 GDN slots.
    let mut warm = shared_prefix.clone();
    warm.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26]);
    assert_eq!(run_req_with_session(&mut sched, 1, warm, session, &tok), 0);
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 1);

    // Request 2 (same session, non-crossing prompt): saves a normal Endpoint replay in slot 2 and
    // triggers `record_session_checkpoint` under `session_soft_protect_turns == 1`. Must NOT
    // demote the fork-protected 4992 checkpoint.
    let other_same_session = make_doc(99, 600);
    assert_eq!(
        run_req_with_session(&mut sched, 2, other_same_session, session, &tok),
        0
    );

    // Request 3 (first forked user turn): diverges at 5002 (< 5008). Must hit 4992 immediately.
    let mut fork1 = shared_prefix.clone();
    fork1.extend_from_slice(&[30, 31, 32, 33, 34, 35, 36, 37, 38, 39]);
    assert_eq!(
        run_req_with_session(&mut sched, 3, fork1, session, &tok),
        4992
    );

    // Request 4 (second forked turn): still hits 4992 cleanly.
    let mut fork2 = shared_prefix;
    fork2.extend_from_slice(&[40, 41, 42, 43, 44, 45, 46, 47, 48, 49]);
    assert_eq!(
        run_req_with_session(&mut sched, 4, fork2, session, &tok),
        4992
    );
}

#[test]
fn block_end_turn_delimiter_keeps_full_replay_block() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(4096, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 4096, 32_768, true, 0, 0, vec![EOS_TURN])
        .with_hybrid_prefix_cache(8, 2)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        );

    // 5009-token shared prefix ending with `<|im_end|>\n` where `<|im_end|>` is at index 5007
    // (`5007 % 16 == 15`, last token of block ending at 5008).
    let mut shared_prefix = make_doc(77, 5009);
    shared_prefix[5007] = EOS_TURN;

    // Warm turn appends 7-token assistant header -> total 5016, replay = 5008.
    let mut warm = shared_prefix.clone();
    warm.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26]);
    assert_eq!(run_req_with_session(&mut sched, 1, warm, None, &tok), 0);

    // Forked turn diverges at 5009 -> must reuse the full 5008 tokens (not 4992).
    let mut fork = shared_prefix;
    fork.extend_from_slice(&[30, 31, 32, 33, 34, 35, 36, 37, 38, 39]);
    assert_eq!(run_req_with_session(&mut sched, 2, fork, None, &tok), 5008);
}

#[test]
fn tekken_inst_close_delimiter_enables_turn_boundary_checkpoint() {
    const TEKKEN_EOS: i32 = 2;
    const TEKKEN_INST_CLOSE: i32 = 4;

    // 5006 tokens ending with `[/INST]` at index 5005, followed by a 3-token assistant header
    // crossing the 5008 block edge -> total 5009, replay = 5008 -> checkpoint at 4992.
    let mut prompt = vec![10i32; 5006];
    prompt[5005] = TEKKEN_INST_CLOSE;
    prompt.extend_from_slice(&[34, 35, 37]);
    assert_eq!(
        trailing_turn_boundary(&prompt, &[TEKKEN_EOS], 16, 0),
        Some(4992)
    );
    // Multi-EOS Tekken generation_config.json (e.g. `[2, 36]`) also recognizes `[/INST]`.
    assert_eq!(
        trailing_turn_boundary(&prompt, &[TEKKEN_EOS, 36], 16, 0),
        Some(4992)
    );

    // Non-Tekken EOS sets must not treat token id 4 as a turn delimiter.
    assert_eq!(trailing_turn_boundary(&prompt, &[EOS_TURN], 16, 0), None);

    // `[/INST]` on the final token of a block (`5007 % 16 == 15`) with a 2-token header ->
    // replay is already 5008, so keep 5008 (`None`); a 17-token header (`replay == 5024`)
    // checkpoints at 5008.
    let mut block_end_short = vec![10i32; 5008];
    block_end_short[5007] = TEKKEN_INST_CLOSE;
    block_end_short.extend_from_slice(&[34, 35]);
    assert_eq!(
        trailing_turn_boundary(&block_end_short, &[TEKKEN_EOS], 16, 0),
        None
    );

    let mut block_end_long = vec![10i32; 5008];
    block_end_long[5007] = TEKKEN_INST_CLOSE;
    block_end_long.extend_from_slice(&[34; 17]);
    assert_eq!(
        trailing_turn_boundary(&block_end_long, &[TEKKEN_EOS], 16, 0),
        Some(5008)
    );
}
