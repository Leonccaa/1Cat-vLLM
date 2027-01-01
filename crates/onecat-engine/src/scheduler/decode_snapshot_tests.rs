// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Unit tests for rolling decode-frontier prefix checkpoints on recurrent hybrid models.

use onecat_kv::{CheckpointTier, PagedKvPool};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

const BLOCK: usize = 16;
const ACTIVE_SLOTS: usize = 32;
const PREFIX_START: i32 = 33;
const PREFIX_SLOTS: usize = 16;
const EOS: i32 = 63;

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(
    id: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
    temperature: f32,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

fn make_scheduler(mtp_steps: usize, enable_decode_frontier: bool) -> ContinuousScheduler {
    let kv = PagedKvPool::new(512, BLOCK, true);
    ContinuousScheduler::new(
        kv,
        ACTIVE_SLOTS,
        4,
        256,
        2048,
        true,
        mtp_steps,
        if mtp_steps > 0 { 4 } else { 0 },
        vec![EOS],
    )
    .with_hybrid_prefix_cache(PREFIX_START, PREFIX_SLOTS)
    .with_decode_frontier_checkpoints(enable_decode_frontier)
}

fn run_standard(
    s: &mut ContinuousScheduler,
    tok: &Tokenizer,
    gen_stream: &[i32],
) -> (Vec<i32>, Vec<(i32, i32)>) {
    let mut cursor = 0usize;
    let mut emitted = Vec::new();
    let mut decode_saves = Vec::new();
    for _ in 0..512 {
        let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
            break;
        };
        if step.input.is_pure_decode {
            decode_saves.extend_from_slice(&step.save_gdn_copies);
        }
        let sampled: Vec<i32> = step
            .seqs
            .iter()
            .map(|meta| {
                if meta.produces_output {
                    let t = gen_stream
                        .get(cursor)
                        .copied()
                        .unwrap_or_else(|| ((cursor % 50) + 1) as i32);
                    cursor += 1;
                    emitted.push(t);
                    t
                } else {
                    0
                }
            })
            .collect();
        s.commit_step(&step, &sampled, tok);
    }
    (emitted, decode_saves)
}

#[test]
fn standard_decode_frontier_caches_answer_and_supersedes_unused_twin() {
    let tok = dummy_tokenizer();
    let mut s = make_scheduler(0, true);
    // 70-token prompt (replay = 64) + 70-token generated answer -> total 140, kv_len at finish = 139,
    // last block-aligned decode frontier = 128 (> 70 + 16 = 86).
    let prompt1: Vec<i32> = (1..=70).map(|i| (i % 50) + 1).collect();
    let answer: Vec<i32> = (0..70).map(|i| ((i * 7 + 3) % 50) + 1).collect();
    let (r1, _rx1) = make_req(1, prompt1.clone(), answer.len(), 0.0);
    s.enqueue(r1);
    let (emitted, decode_saves) = run_standard(&mut s, &tok, &answer);
    assert_eq!(emitted, answer);
    // Reused a single rolling prefix slot across boundaries 96, 112, 128 (3 updates, 1 slot).
    assert_eq!(decode_saves.len(), 3);
    let rolling_slot = decode_saves[0].1;
    assert!(decode_saves.iter().all(|&(_, dst)| dst == rolling_slot));
    // Two checkpoints committed for Turn 1: prompt replay (64) + decode frontier (128).
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!(hc.len(), 2);
    assert_eq!(hc.endpoint_count(), 2);
    assert_eq!(hc.free_gdn_slots(), PREFIX_SLOTS - 2);

    // Turn 2 echoes the full answer + appends new user message -> must hit all 128 tokens!
    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&answer);
    prompt2.extend((0..24).map(|i| ((i + 11) % 50) + 1));
    let (r2, mut rx2) = make_req(2, prompt2, 1, 0.0);
    s.enqueue(r2);
    let _ = run_standard(&mut s, &tok, &[5]);
    let out2 = rx2.try_recv().unwrap();
    assert_eq!(out2.cached_tokens, 128);
    // Extending the decode frontier automatically superseded its prompt-end twin (64).
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!(
        hc.superseded_count(),
        2,
        "extending Turn 1 decode frontier must supersede both Turn 1 twins (64 & 128)"
    );

    // Control check: a Turn 2 that strips reasoning (diverging right after prompt1) hits 64!
    let mut s_strip = make_scheduler(0, true);
    let (ra, _rxa) = make_req(10, prompt1.clone(), answer.len(), 0.0);
    s_strip.enqueue(ra);
    let _ = run_standard(&mut s_strip, &tok, &answer);
    let mut stripped_t2 = prompt1;
    stripped_t2.extend((0..30).map(|i| ((i * 5 + 19) % 50) + 1));
    let (rb, mut rxb) = make_req(11, stripped_t2, 1, 0.0);
    s_strip.enqueue(rb);
    let _ = run_standard(&mut s_strip, &tok, &[6]);
    assert_eq!(rxb.try_recv().unwrap().cached_tokens, 64);
    assert_eq!(
        s_strip.hybrid_cache.as_ref().unwrap().superseded_count(),
        2,
        "extending prompt-end twin must also supersede unused decode-frontier twin"
    );
}

#[test]
fn mtp_decode_frontier_captures_mid_round_and_final_boundaries_without_slot_leaks() {
    let tok = dummy_tokenizer();
    let mut s = make_scheduler(3, true);
    // Prompt len = 69 (replay = 64). With k=3 (4 tokens/round), verify crosses boundaries at
    // 80, 96, 112, 128 via BOTH `t_b != j` (mid-round) and `t_b == j` (winner).
    let prompt1: Vec<i32> = (1..=69).map(|i| (i % 50) + 1).collect();
    // Case A: max_gen = 61 -> final round 15 crosses boundary 128 (old_kv_len=125, new_kv_len=129,
    // t_b = 2 != j = 3!), so its tail_save is queued and pinned until Turn 2 flushes it!
    let max_gen = 61usize;
    let (r1, _rx1) = make_req(1, prompt1.clone(), max_gen, 0.0);
    s.enqueue(r1);

    let mut generated = Vec::new();
    let mut next_tok_id = 10i32;
    let mut saw_tail_saves = Vec::new();
    for _ in 0..64 {
        let Some(work) = s.schedule_next() else {
            break;
        };
        match work {
            ScheduledWork::Standard(step) => {
                saw_tail_saves.extend_from_slice(&step.tail_saves);
                let t = next_tok_id;
                if step.seqs.first().is_some_and(|m| m.produces_output) {
                    next_tok_id = (next_tok_id % 45) + 1;
                    generated.push(t);
                }
                s.commit_step(&step, &[t], &tok);
            }
            ScheduledWork::MtpRound(mtp) => {
                saw_tail_saves.extend_from_slice(&mtp.tail_saves);
                let k = mtp.round.mtp_steps as usize;
                let drafts: Vec<i32> = (0..k)
                    .map(|off| ((next_tok_id + off as i32) % 45) + 1)
                    .collect();
                let mut verify = drafts.clone();
                verify.push(((next_tok_id + k as i32) % 45) + 1);
                let before_len = generated.len();
                let (stats, _) = s.commit_mtp_round(&mtp, &drafts, &verify, None, &tok);
                let added = stats.decode_tokens;
                generated.extend_from_slice(&verify[..added]);
                next_tok_id = ((next_tok_id + added as i32) % 45) + 1;
                assert!(generated.len() > before_len);
            }
        }
    }
    assert_eq!(generated.len(), max_gen);
    assert!(
        !saw_tail_saves.is_empty(),
        "MTP decode rounds must queue tail_saves at block boundaries"
    );
    // Final boundary 128 was crossed on the final MTP round -> its tail_save is queued and pinned
    // until Turn 2's prefill step executes `save_state_tails` BEFORE `restore_gdn_states`!
    assert!(!s.pending_tail_saves.is_empty());

    // Turn 2 echoes prompt1 + generated + user follow-up -> hits all 128 tokens immediately!
    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&generated);
    prompt2.extend((0..20).map(|i| ((i + 15) % 45) + 1));
    let (r2, mut rx2) = make_req(2, prompt2, 1, 0.0);
    s.enqueue(r2);
    let Some(ScheduledWork::Standard(t2_step)) = s.schedule_next() else {
        panic!("expected Turn 2 prefill step");
    };
    assert!(
        !t2_step.tail_saves.is_empty(),
        "Turn 2 prefill step must flush Turn 1 final decode save before restore_gdn_copies"
    );
    assert!(
        !t2_step.restore_gdn_copies.is_empty(),
        "Turn 2 must restore the 128-token decode frontier checkpoint"
    );
    assert_eq!(
        t2_step.tail_saves[0].1, t2_step.restore_gdn_copies[0].0,
        "Turn 2 must restore from the exact prefix slot materialized by tail_saves"
    );
    s.commit_step(&t2_step, &[7], &tok);
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        s.commit_step(&step, &[7], &tok);
    }
    let out2 = rx2.try_recv().unwrap();
    assert_eq!(out2.cached_tokens, 128);
    assert!(s.pending_tail_saves.is_empty());
    assert!(s.pending_tail_save_pins.is_empty());
    assert!(s.pending_decode_src_recycles.is_empty());
    assert_eq!(
        s.free_gdn_slots.len(),
        ACTIVE_SLOTS,
        "all active GDN slots must return with zero leaks"
    );

    // Case B: max_gen = 64 -> boundary 128 crossed on round 15 and ALREADY materialized during
    // round 16, so finishing leaves zero pending_tail_saves and Turn 2 still hits 128 directly!
    let mut s2 = make_scheduler(3, true);
    let (r3, _rx3) = make_req(3, prompt1.clone(), 64, 0.0);
    s2.enqueue(r3);
    let mut gen2 = Vec::new();
    let mut ntok2 = 20i32;
    for _ in 0..64 {
        let Some(work) = s2.schedule_next() else {
            break;
        };
        match work {
            ScheduledWork::Standard(step) => {
                let t = ntok2;
                if step.seqs.first().is_some_and(|m| m.produces_output) {
                    ntok2 = (ntok2 % 45) + 1;
                    gen2.push(t);
                }
                s2.commit_step(&step, &[t], &tok);
            }
            ScheduledWork::MtpRound(mtp) => {
                let k = mtp.round.mtp_steps as usize;
                let drafts: Vec<i32> = (0..k).map(|off| ((ntok2 + off as i32) % 45) + 1).collect();
                let mut verify = drafts.clone();
                verify.push(((ntok2 + k as i32) % 45) + 1);
                let (stats, _) = s2.commit_mtp_round(&mtp, &drafts, &verify, None, &tok);
                gen2.extend_from_slice(&verify[..stats.decode_tokens]);
                ntok2 = ((ntok2 + stats.decode_tokens as i32) % 45) + 1;
            }
        }
    }
    assert_eq!(gen2.len(), 64);
    assert!(s2.pending_tail_saves.is_empty());
    assert!(s2.pending_tail_save_pins.is_empty());
    assert_eq!(s2.free_gdn_slots.len(), ACTIVE_SLOTS);
    let mut p2_b = prompt1;
    p2_b.extend_from_slice(&gen2);
    p2_b.extend((0..20).map(|i| ((i + 5) % 45) + 1));
    let (r4, mut rx4) = make_req(4, p2_b, 1, 0.0);
    s2.enqueue(r4);
    while let Some(ScheduledWork::Standard(step)) = s2.schedule_next() {
        s2.commit_step(&step, &[7], &tok);
    }
    assert_eq!(rx4.try_recv().unwrap().cached_tokens, 128);
}

/// Without the capability (a runner that keeps the trait default, GLM among them) neither plain
/// nor speculative decoding saves any state: the checkpoint of the prefill stays the only one and
/// the next turn resumes there, although it echoes the whole answer.
#[test]
fn without_decode_frontier_checkpoints_only_the_prefill_checkpoint_is_saved() {
    let tok = dummy_tokenizer();
    let prompt1: Vec<i32> = (1..=70).map(|i| (i % 50) + 1).collect();
    let token_at = |n: usize| ((n * 7 + 3) % 45) as i32 + 1;
    for mtp_steps in [0, 3] {
        let mut s = make_scheduler(mtp_steps, false);
        let (r1, _rx1) = make_req(1, prompt1.clone(), 61, 0.0);
        s.enqueue(r1);
        let mut answer: Vec<i32> = Vec::new();
        let mut rounds = 0;
        for _ in 0..256 {
            match s.schedule_next() {
                Some(ScheduledWork::Standard(step)) => {
                    assert!(step.tail_saves.is_empty());
                    assert!(!step.input.is_pure_decode || step.save_gdn_copies.is_empty());
                    let t = token_at(answer.len());
                    if step.seqs.first().is_some_and(|m| m.produces_output) {
                        answer.push(t);
                    }
                    s.commit_step(&step, &[t], &tok);
                }
                Some(ScheduledWork::MtpRound(mtp)) => {
                    assert!(mtp.tail_saves.is_empty());
                    rounds += 1;
                    let k = mtp.round.mtp_steps as usize;
                    let verify: Vec<i32> =
                        (0..=k).map(|off| token_at(answer.len() + off)).collect();
                    let (stats, _) = s.commit_mtp_round(&mtp, &verify[..k], &verify, None, &tok);
                    answer.extend_from_slice(&verify[..stats.decode_tokens]);
                }
                None => break,
            }
            assert!(s.running.iter().all(|seq| seq.decode_checkpoint.is_none()));
        }
        assert_eq!(answer.len(), 61);
        assert_eq!(rounds > 0, mtp_steps > 0);
        assert!(s.pending_tail_saves.is_empty());
        let hc = s.hybrid_cache.as_ref().unwrap();
        assert_eq!(
            (hc.len(), hc.free_gdn_slots()),
            (1, PREFIX_SLOTS - 1),
            "mtp_steps {mtp_steps}"
        );

        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&answer);
        prompt2.extend((0..20).map(|i| ((i + 15) % 45) + 1));
        let (r2, mut rx2) = make_req(2, prompt2, 1, 0.0);
        s.enqueue(r2);
        while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
            s.commit_step(&step, &[7], &tok);
        }
        assert_eq!(rx2.try_recv().unwrap().cached_tokens, 64);
    }
}

#[test]
fn cancel_and_preempt_recycle_rolling_decode_slot_without_leaks() {
    let tok = dummy_tokenizer();
    let mut s = make_scheduler(0, true);
    let prompt: Vec<i32> = (1..=65).map(|i| (i % 50) + 1).collect();
    let (r1, _rx1) = make_req(1, prompt, 100, 0.0);
    let cancel = r1.cancel.clone();
    s.enqueue(r1);

    // Run prefill + 32 decode steps so boundary 96 allocates a rolling prefix slot.
    for step_i in 0..33i32 {
        let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
            panic!("expected step {step_i}");
        };
        s.commit_step(&step, &[(step_i % 40) + 1], &tok);
    }
    assert_eq!(s.running.len(), 1);
    assert!(s.running[0].decode_checkpoint.is_some());
    assert_eq!(
        s.hybrid_cache.as_ref().unwrap().free_gdn_slots(),
        PREFIX_SLOTS - 2
    );

    // Cancel mid-decode -> rolling prefix slot must be returned immediately, never committed!
    cancel.cancel();
    s.evict_cancelled();
    assert!(s.running.is_empty());
    assert!(s.pending_tail_saves.is_empty());
    assert!(s.pending_decode_src_recycles.is_empty());
    assert_eq!(s.free_gdn_slots.len(), ACTIVE_SLOTS);
    assert_eq!(
        s.hybrid_cache.as_ref().unwrap().free_gdn_slots(),
        PREFIX_SLOTS - 1,
        "only the prompt-end checkpoint remains; cancelled decode frontier slot was recycled"
    );
    assert_eq!(s.hybrid_cache.as_ref().unwrap().len(), 1);
}

#[test]
fn decode_frontier_respects_l2_state_tier_and_demotes_cleanly() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(512, BLOCK, true);
    let mut s = ContinuousScheduler::new(kv, ACTIVE_SLOTS, 4, 256, 2048, true, 0, 0, vec![EOS])
        .with_hybrid_prefix_cache(PREFIX_START, 4)
        .with_l2_state_cache(16)
        .with_decode_frontier_checkpoints(true);

    let prompt1: Vec<i32> = (1..=68).map(|i| (i % 50) + 1).collect();
    let answer: Vec<i32> = (0..40).map(|i| ((i * 3 + 7) % 50) + 1).collect();
    let (r1, _rx1) = make_req(1, prompt1.clone(), answer.len(), 0.0);
    s.enqueue(r1);
    let _ = run_standard(&mut s, &tok, &answer);

    // Push 4 unrelated prompts through to evict Turn 1's decode frontier from 4-slot L1 to L2.
    for id in 2..=5u64 {
        let p: Vec<i32> = (0..68)
            .map(|i| (((i + id as usize * 13) % 50) + 1) as i32)
            .collect();
        let (r, _rx) = make_req(id, p, 1, 0.0);
        s.enqueue(r);
        let _ = run_standard(&mut s, &tok, &[9]);
    }
    assert!(s.l2_state_metrics().demotes >= 2);

    // Turn 2 extending Turn 1's answer promotes the 96-token decode frontier back from L2!
    let mut prompt2 = prompt1;
    prompt2.extend_from_slice(&answer);
    prompt2.extend((0..20).map(|i| ((i + 2) % 50) + 1));
    let (r6, mut rx6) = make_req(6, prompt2, 1, 0.0);
    s.enqueue(r6);
    let _ = run_standard(&mut s, &tok, &[8]);
    assert_eq!(rx6.try_recv().unwrap().cached_tokens, 96);
    assert!(s.l2_state_metrics().promotes >= 1);
    assert_eq!(s.unit_eviction_stats().unit_evictions, 0);
    let _ = CheckpointTier::Endpoint;
}

/// A conversation that pauses finds its state again, however many turns another one has meanwhile:
/// of those only the newest is still needed.
#[test]
fn old_turns_of_a_busy_conversation_do_not_push_out_an_idle_one() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(16_384, BLOCK, true);
    let mut s = ContinuousScheduler::new(kv, ACTIVE_SLOTS, 4, 4096, 65_536, true, 0, 0, vec![EOS])
        .with_hybrid_prefix_cache(PREFIX_START, 4)
        .with_l2_state_cache(8)
        .with_decode_frontier_checkpoints(true);
    let text = |seed: usize, n: usize| -> Vec<i32> {
        let word = |i: usize| ((i * 31) ^ (seed * 997)) % 58 + 1;
        (0..n).map(|i| word(i) as i32).collect()
    };
    // A user's message and the start of the answer to it.
    let message = |seed: usize, n: usize| [text(seed, n), vec![EOS], text(9, 7)].concat();
    let ask = |s: &mut ContinuousScheduler, id: usize, prompt: &[i32], answer: &[i32]| {
        let (r, mut rx) = make_req(id as u64, prompt.to_vec(), answer.len(), 0.0);
        s.enqueue(r);
        let _ = run_standard(s, &tok, answer);
        rx.try_recv().expect("an answer").cached_tokens
    };
    let (mut idle, said) = (message(1, 3000), text(2, 40));
    ask(&mut s, 1, &idle, &said);
    // The busy one thinks before it says something, and only what it said comes back.
    let mut busy = message(3, 6000);
    for n in 0..20 {
        let (thought, said) = (text(100 + n, 48), text(200 + n, 30));
        let cached = ask(&mut s, 10 + n, &busy, &[thought, said.clone()].concat());
        let new = if n == 0 { busy.len() } else { 180 };
        assert!(busy.len() - cached <= new, "turn {n} found {cached}");
        busy = [busy, said, vec![EOS], message(300 + n, 100)].concat();
    }
    idle = [idle, said, vec![EOS], message(4, 100)].concat();
    let cached = ask(&mut s, 99, &idle, &[5]);
    assert!(cached >= 2976, "the idle one found {cached} tokens");
}

#[test]
fn superseded_state_keeps_a_retained_turn_reachable() {
    // Either the obsolete turn itself or the next turn is in host history.
    check_retained_turn(1, true);
    check_retained_turn(2, true);
    check_retained_turn(2, false);
}

fn check_retained_turn(retained_blocks: usize, shared: bool) {
    use onecat_kv::HybridStateKind::GdnSlot;
    let kv = PagedKvPool::new(12, BLOCK, true);
    let mut s = ContinuousScheduler::new(kv, 2, BLOCK, 64, 128, true, 0, 0, vec![EOS])
        .with_hybrid_prefix_cache(3, 2)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    if shared {
        s = s.with_ram_stripes(2, 5);
    }
    let turn = [11; 33];
    let other = [12; 17];
    let keys = s.kv_pool.compute_block_hashes(&turn);
    let a = keys[0];
    let x = s.kv_pool.compute_block_hashes(&other)[0];
    for (id, hash) in [(7, a), (8, x), (9, 19)] {
        s.kv_pool.register_sequence(id, &[], false).unwrap();
        s.kv_pool.append_slots(id, BLOCK).unwrap();
        s.kv_pool.commit_prefix_keys(id, &[hash]);
        assert!(s.kv_pool.attach_state_anchor(hash));
        s.kv_pool.free_sequence(id);
    }
    s.kv_pool
        .hicache_mut()
        .unwrap()
        .record_evict(keys[retained_blocks - 1], 1, Some(1), None)
        .unwrap();
    let st = s.l2_state_cache.as_mut().unwrap();
    st.record_demote(x, BLOCK, BLOCK, false, 0, &[], &[]);
    st.outdate(x);
    st.record_demote(19, BLOCK, BLOCK, false, 1, &[], &[]);
    st.set_l1_mirror(19, true);
    let l1 = s.hybrid_cache.as_mut().unwrap();
    for (h, tier) in [
        (a, CheckpointTier::Superseded),
        (19, CheckpointTier::Endpoint),
    ] {
        let slot = l1.alloc_checkpoint_slot().unwrap();
        l1.insert_checkpoint_with_tier(h, BLOCK, GdnSlot(slot), tier);
    }
    assert_eq!(
        s.register_admitted_prefix(1, &other, &[], 0)
            .unwrap()
            .cached_tokens,
        16
    );
    assert_eq!(
        s.pending_state_l2_demotes.len(),
        usize::from(!shared),
        "shared={shared}"
    );
    let expected = retained_blocks * BLOCK;
    assert_eq!(
        s.register_admitted_prefix(2, &turn[..=expected], &[], 0)
            .unwrap()
            .cached_tokens,
        expected,
        "retained blocks {retained_blocks}, shared={shared}"
    );
}
