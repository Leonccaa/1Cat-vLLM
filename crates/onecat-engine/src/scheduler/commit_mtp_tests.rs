// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for RSI-0019 speculative accepted vs verified token accounting
// across max_tokens, EOS, stop_token_ids, stop_strings, max_context, bonus-only, PP spec, and non-MTP.

use onecat_kv::PagedKvPool;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

fn mtp_test_tokenizer() -> Tokenizer {
    let mut entries: Vec<String> = (0..128u32)
        .map(|i| match i {
            20 => "\"he\":20".to_string(),
            21 => "\"llo\":21".to_string(),
            22 => "\"STOP\":22".to_string(),
            23 => "\"world\":23".to_string(),
            _ => format!("\"t{i}\":{i}"),
        })
        .collect();
    entries.sort();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_mtp_req(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
) -> (
    GenerateRequest,
    mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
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
        },
        rx,
    )
}

#[test]
fn rsi_0019_short_max_tokens_and_exact_full_round_report_delivered_accepted_count() {
    let tok = mtp_test_tokenizer();
    let kv = PagedKvPool::new(64, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 64, 256, true, 4, 4, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false);

    // Case 1: max_tokens=3 -> prefill emits 1 token, MTP K=4 verifies 5 (j=4) but delivers only 2!
    let (req3, mut rx3) = make_mtp_req(1, vec![1, 2, 3, 4], 3);
    sched.enqueue(req3);
    let ScheduledWork::Standard(p1) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p1, &[10], &tok);

    let ScheduledWork::MtpRound(r1) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round for max_tokens=3");
    };
    let (cs3, sync3, def3) =
        sched.commit_mtp_round_fast(&r1, &[20, 21, 23, 24], &[20, 21, 23, 24, 25], Some(1));
    sched.flush_emissions(def3, &tok);
    assert!(sync3.is_none());
    assert_eq!(cs3.mtp_rounds, 1);
    assert_eq!(cs3.mtp_verified_tokens, 5);
    assert_eq!(cs3.decode_tokens, 2);
    assert_eq!(cs3.mtp_accepted_tokens, 2);
    assert_eq!(sched.running_count(), 0);
    let mut out3 = Vec::new();
    while let Ok(t) = rx3.try_recv() {
        out3.push((t.token_id, t.finish_reason));
    }
    assert_eq!(
        out3,
        vec![(10, None), (20, None), (21, Some(FinishReason::Length))]
    );

    // Case 2: max_tokens=6 -> prefill emits 1 token, MTP K=4 verifies 5 and delivers all 5!
    let (req6, mut rx6) = make_mtp_req(2, vec![5, 6, 7, 8], 6);
    sched.enqueue(req6);
    let ScheduledWork::Standard(p2) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p2, &[11], &tok);

    let ScheduledWork::MtpRound(r2) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round for max_tokens=6");
    };
    let (cs6, sync6, def6) =
        sched.commit_mtp_round_fast(&r2, &[20, 21, 23, 24], &[20, 21, 23, 24, 25], Some(1));
    sched.flush_emissions(def6, &tok);
    assert!(sync6.is_none());
    assert_eq!(cs6.mtp_rounds, 1);
    assert_eq!(cs6.mtp_verified_tokens, 5);
    assert_eq!(cs6.decode_tokens, 5);
    assert_eq!(cs6.mtp_accepted_tokens, 5);
    let mut out6 = Vec::new();
    while let Ok(t) = rx6.try_recv() {
        out6.push((t.token_id, t.finish_reason));
    }
    assert_eq!(out6.len(), 6);
    assert_eq!(out6.last().unwrap().1, Some(FinishReason::Length));
}

#[test]
fn rsi_0019_eos_stop_token_stop_string_max_context_and_bonus_only_counts_are_exact() {
    let tok = mtp_test_tokenizer();

    // 1. Early EOS mid-verify (drafts match past EOS -> verified=5, delivered=2).
    let mut sched = ContinuousScheduler::new(
        PagedKvPool::new(64, 16, false),
        32,
        4,
        64,
        256,
        false,
        4,
        4,
        vec![127],
    )
    .with_model_family(ModelFamily::Qwen35Dense)
    .with_spec_dynamic(false);
    let (req_eos, _rx_eos) = make_mtp_req(1, vec![1, 2, 3, 4], 16);
    sched.enqueue(req_eos);
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p, &[10], &tok);
    let ScheduledWork::MtpRound(r) = sched.schedule_next().unwrap() else {
        panic!();
    };
    let (cs_eos, _) = sched.commit_mtp_round(
        &r,
        &[20, 127, 23, 24],
        &[20, 127, 23, 24, 25],
        Some(1),
        &tok,
    );
    assert_eq!(cs_eos.mtp_verified_tokens, 5);
    assert_eq!(cs_eos.mtp_accepted_tokens, 2);
    assert_eq!(cs_eos.decode_tokens, 2);

    // 2. Early stop_token_ids mid-verify (stop token 22 at index 0 -> verified=5, delivered=1).
    let (mut req_stop_id, _rx_sid) = make_mtp_req(2, vec![1, 2, 3, 4], 16);
    req_stop_id.sampling.stop_token_ids = vec![22];
    sched.enqueue(req_stop_id);
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p, &[10], &tok);
    let ScheduledWork::MtpRound(r) = sched.schedule_next().unwrap() else {
        panic!();
    };
    let (cs_sid, _) =
        sched.commit_mtp_round(&r, &[22, 23, 24, 25], &[22, 23, 24, 25, 26], Some(1), &tok);
    assert_eq!(cs_sid.mtp_verified_tokens, 5);
    assert_eq!(cs_sid.mtp_accepted_tokens, 1);
    assert_eq!(cs_sid.decode_tokens, 1);

    // 3. Synchronous stop_strings mid-verify ("STOP" at index 2 -> verified=5, delivered=3).
    let (mut req_stop_str, mut rx_sstr) = make_mtp_req(3, vec![1, 2, 3, 4], 16);
    req_stop_str.sampling.stop_strings = vec!["STOP".to_string()];
    sched.enqueue(req_stop_str);
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p, &[10], &tok);
    let ScheduledWork::MtpRound(r) = sched.schedule_next().unwrap() else {
        panic!();
    };
    assert!(r.has_stop_strings);
    let (cs_sstr, sync_sstr) =
        sched.commit_mtp_round(&r, &[20, 21, 22, 23], &[20, 21, 22, 23, 24], Some(1), &tok);
    assert!(sync_sstr.is_none());
    assert_eq!(cs_sstr.mtp_verified_tokens, 5);
    assert_eq!(cs_sstr.mtp_accepted_tokens, 3);
    assert_eq!(cs_sstr.decode_tokens, 3);
    let mut text = String::new();
    let mut final_reason = None;
    while let Ok(t) = rx_sstr.try_recv() {
        text.push_str(&t.text_delta);
        if t.finish_reason.is_some() {
            final_reason = t.finish_reason;
        }
    }
    assert_eq!(text, "t10hello");
    assert_eq!(final_reason, Some(FinishReason::Stop));

    // 4. Bonus-only round (j=0: 0 drafts accepted, 1 bonus token emitted -> verified=1, accepted=1).
    let (req_bonus, _rx_bonus) = make_mtp_req(4, vec![1, 2, 3, 4], 16);
    sched.enqueue(req_bonus);
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p, &[10], &tok);
    let ScheduledWork::MtpRound(r) = sched.schedule_next().unwrap() else {
        panic!();
    };
    let (cs_bonus, sync_bonus) =
        sched.commit_mtp_round(&r, &[20, 21, 23, 24], &[30, 21, 23, 24, 25], Some(1), &tok);
    assert!(sync_bonus.is_some());
    assert_eq!(cs_bonus.mtp_verified_tokens, 1);
    assert_eq!(cs_bonus.mtp_accepted_tokens, 1);
    assert_eq!(cs_bonus.decode_tokens, 1);

    // 5. max_context cut mid-verify (prompt=4, prefill=+1 => all_tokens=5; max_context=7 -> delivers 2 of 5).
    let mut sched_ctx = ContinuousScheduler::new(
        PagedKvPool::new(16, 4, false),
        16,
        2,
        16,
        9,
        false,
        2,
        2,
        vec![127],
    )
    .with_model_family(ModelFamily::Qwen35Dense)
    .with_spec_dynamic(false);
    // prompt=5, prefill emits 1 => all_tokens=6, kv_len=5; k=2 needs kv_len+3=8<=9;
    // max_context=9 allows 3 more tokens (6->7->8->9 -> finishes at 3rd token = full round),
    // while prompt=6, prefill emits 1 => all_tokens=7, kv_len=6; k=2 needs 6+3=9<=9 -> finishes at 2nd token!
    let (req_ctx, _rx_ctx) = make_mtp_req(5, vec![1, 2, 3, 4, 5, 6], 16);
    sched_ctx.enqueue(req_ctx);
    let ScheduledWork::Standard(p) = sched_ctx.schedule_next().unwrap() else {
        panic!();
    };
    sched_ctx.commit_step(&p, &[10], &tok);
    let ScheduledWork::MtpRound(r) = sched_ctx.schedule_next().unwrap() else {
        panic!();
    };
    let (cs_ctx, sync_ctx) =
        sched_ctx.commit_mtp_round(&r, &[20, 21], &[20, 21, 23], Some(1), &tok);
    assert!(sync_ctx.is_none());
    assert_eq!(cs_ctx.mtp_verified_tokens, 3);
    assert_eq!(cs_ctx.mtp_accepted_tokens, 2);
    assert_eq!(cs_ctx.decode_tokens, 2);
}

#[test]
fn rsi_0019_pp_spec_commit_and_non_spec_decode_counts_are_exact() {
    let tok = mtp_test_tokenizer();

    // 1. PP DSpark speculative commit truncated by max_tokens=3 (5 verified, 2 delivered).
    let mut sched_pp = ContinuousScheduler::new(
        PagedKvPool::new(32, 16, false),
        8,
        4,
        32,
        128,
        false,
        0,
        0,
        vec![127],
    );
    let (req_pp, _rx_pp) = make_mtp_req(1, vec![1, 2, 3, 4], 3);
    sched_pp.enqueue(req_pp);
    let ScheduledWork::Standard(p) = sched_pp.schedule_next().unwrap() else {
        panic!();
    };
    sched_pp.commit_step(&p, &[10], &tok);
    let ScheduledWork::Standard(d) = sched_pp.schedule_next().unwrap() else {
        panic!();
    };
    let cs_pp = sched_pp.commit_pp_spec_step(&d, &[vec![20, 21, 23, 24, 25]], None, &[6], &tok);
    assert_eq!(cs_pp.mtp_rounds, 1);
    assert_eq!(cs_pp.mtp_verified_tokens, 5);
    assert_eq!(cs_pp.mtp_accepted_tokens, 2);
    assert_eq!(cs_pp.decode_tokens, 2);
    // The PP scheduler has no draft slots (mtp_steps == 0): the draft counters follow the verify
    // round of 6 positions (5 draft tokens), 4 of them accepted, 2 delivered before max_tokens.
    assert_eq!(cs_pp.mtp_draft_proposed, 5);
    assert_eq!(cs_pp.mtp_draft_accepted, 4);
    assert_eq!(cs_pp.mtp_draft_delivered, 2);

    // 2. Non-speculative decode (mtp_steps=0): zero speculative rounds and zero accepted tokens.
    let (req_plain, _rx_plain) = make_mtp_req(2, vec![1, 2, 3, 4], 3);
    sched_pp.enqueue(req_plain);
    let ScheduledWork::Standard(p2) = sched_pp.schedule_next().unwrap() else {
        panic!();
    };
    let cs_p2 = sched_pp.commit_step(&p2, &[10], &tok);
    assert_eq!(
        (
            cs_p2.mtp_rounds,
            cs_p2.mtp_accepted_tokens,
            cs_p2.mtp_verified_tokens
        ),
        (0, 0, 0)
    );
    let ScheduledWork::Standard(d2) = sched_pp.schedule_next().unwrap() else {
        panic!();
    };
    let cs_d2 = sched_pp.commit_step(&d2, &[20], &tok);
    assert_eq!(
        (
            cs_d2.mtp_rounds,
            cs_d2.mtp_accepted_tokens,
            cs_d2.mtp_verified_tokens
        ),
        (0, 0, 0)
    );
}

#[test]
fn rsi_0049_draft_proposed_accepted_delivered_and_cancelled_seq_accounting() {
    let tok = mtp_test_tokenizer();
    let kv = PagedKvPool::new(64, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 64, 256, false, 7, 7, vec![127])
        .with_model_family(ModelFamily::Qwen4Moe)
        .with_spec_dynamic(false);

    // 1. Partial accept (K=7, j=3 -> verified=4, delivered=4, draft_delivered=3, accept_rate=3/7).
    let (req_part, _rx_part) = make_mtp_req(10, vec![1, 2, 3, 4], 32);
    let cancel_part = req_part.cancel.clone();
    sched.enqueue(req_part);
    let ScheduledWork::Standard(p1) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p1, &[10], &tok);
    let ScheduledWork::MtpRound(r1) = sched.schedule_next().unwrap() else {
        panic!();
    };
    let (cs_part, _, def_part) = sched.commit_mtp_round_fast(
        &r1,
        &[20, 21, 22, 23, 24, 25, 26],
        &[20, 21, 22, 99, 24, 25, 26, 27],
        Some(1),
    );
    sched.flush_emissions(def_part, &tok);
    assert_eq!(cs_part.mtp_rounds, 1);
    assert_eq!(cs_part.mtp_draft_proposed, 7);
    assert_eq!(cs_part.mtp_draft_accepted, 3);
    assert_eq!(cs_part.mtp_draft_delivered, 3);
    assert_eq!(cs_part.mtp_verified_tokens, 4);
    assert_eq!(cs_part.mtp_accepted_tokens, 4);

    // 2. Full accept K=7 truncated by short max_tokens=4 (prefill emitted 1 -> 3 remaining,
    //    so j=7, verified=8, emitted=3 -> draft_proposed=7, draft_accepted=7, draft_delivered=3!).
    cancel_part.cancel();
    let (req_trunc, _rx_trunc) = make_mtp_req(11, vec![5, 6, 7, 8], 4);
    sched.enqueue(req_trunc);
    let ScheduledWork::Standard(p2) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p2, &[11], &tok);
    let ScheduledWork::MtpRound(r2) = sched.schedule_next().unwrap() else {
        panic!();
    };
    let (cs_trunc, sync_trunc, def_trunc) = sched.commit_mtp_round_fast(
        &r2,
        &[20, 21, 22, 23, 24, 25, 26],
        &[20, 21, 22, 23, 24, 25, 26, 27],
        Some(1),
    );
    sched.flush_emissions(def_trunc, &tok);
    assert!(sync_trunc.is_none());
    assert_eq!(cs_trunc.mtp_draft_proposed, 7);
    assert_eq!(cs_trunc.mtp_draft_accepted, 7);
    assert_eq!(cs_trunc.mtp_draft_delivered, 3);
    assert_eq!(cs_trunc.mtp_verified_tokens, 8);
    assert_eq!(cs_trunc.mtp_accepted_tokens, 3);

    // 3. Full accept K=7 NOT truncated (j=7, emitted=8 -> draft_delivered == 7, NOT 8; 8th is bonus).
    let (req_full, _rx_full) = make_mtp_req(12, vec![9, 10, 11, 12], 32);
    let cancel_full = req_full.cancel.clone();
    sched.enqueue(req_full);
    let ScheduledWork::Standard(p3) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p3, &[12], &tok);
    let ScheduledWork::MtpRound(r3) = sched.schedule_next().unwrap() else {
        panic!();
    };
    let (cs_full, _, def_full) = sched.commit_mtp_round_fast(
        &r3,
        &[20, 21, 22, 23, 24, 25, 26],
        &[20, 21, 22, 23, 24, 25, 26, 27],
        Some(1),
    );
    sched.flush_emissions(def_full, &tok);
    assert_eq!(cs_full.mtp_draft_proposed, 7);
    assert_eq!(cs_full.mtp_draft_accepted, 7);
    assert_eq!(cs_full.mtp_draft_delivered, 7);
    assert_eq!(cs_full.mtp_verified_tokens, 8);
    assert_eq!(cs_full.mtp_accepted_tokens, 8);

    // 4. Synchronous stop_strings path + bonus-only (j=0 -> draft_accepted=0, draft_delivered=0).
    cancel_full.cancel();
    let (mut req_stop, _rx_stop) = make_mtp_req(13, vec![1, 2, 3, 4], 32);
    let cancel_stop = req_stop.cancel.clone();
    req_stop.sampling.stop_strings = vec!["STOP".to_string()];
    sched.enqueue(req_stop);
    let ScheduledWork::Standard(p4) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p4, &[10], &tok);
    let ScheduledWork::MtpRound(r4) = sched.schedule_next().unwrap() else {
        panic!();
    };
    assert!(r4.has_stop_strings);
    let (cs_bonus_sync, _) = sched.commit_mtp_round(
        &r4,
        &[20, 21, 23, 24, 25, 26, 27],
        &[30, 21, 23, 24, 25, 26, 27, 28],
        Some(1),
        &tok,
    );
    assert_eq!(cs_bonus_sync.mtp_draft_proposed, 7);
    assert_eq!(cs_bonus_sync.mtp_draft_accepted, 0);
    assert_eq!(cs_bonus_sync.mtp_draft_delivered, 0);
    assert_eq!(cs_bonus_sync.mtp_verified_tokens, 1);
    assert_eq!(cs_bonus_sync.mtp_accepted_tokens, 1);

    // 5. Sequence cancelled while round is in flight must not count toward proposed/rounds.
    let ScheduledWork::MtpRound(r5) = sched.schedule_next().unwrap() else {
        panic!();
    };
    cancel_stop.cancel();
    sched.evict_cancelled();
    let (cs_cancel, sync_cancel) = sched.commit_mtp_round(
        &r5,
        &[20, 21, 22, 23, 24, 25, 26],
        &[20, 21, 22, 23, 24, 25, 26, 27],
        Some(1),
        &tok,
    );
    assert!(sync_cancel.is_none());
    assert_eq!(cs_cancel.mtp_rounds, 0);
    assert_eq!(cs_cancel.mtp_draft_proposed, 0);
    assert_eq!(cs_cancel.mtp_draft_accepted, 0);
    assert!(!cs_cancel.rolled_back_kv_blocks);
    assert!(cs_cancel.freed_gdn_slots);
}

#[test]
fn mtp_commit_tracks_rolled_back_kv_blocks_and_freed_gdn_slots() {
    let tok = mtp_test_tokenizer();
    let kv = PagedKvPool::new(32, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 32, 128, false, 3, 3, vec![127])
        .with_model_family(ModelFamily::Mistral5)
        .with_spec_dynamic(false);

    // 1. Fast path rejection crossing a block boundary (kv_len 3 -> 7 allocated -> rolled back to 4).
    let (req1, _rx1) = make_mtp_req(100, vec![1, 2, 3], 32);
    let cancel1 = req1.cancel.clone();
    sched.enqueue(req1);
    let ScheduledWork::Standard(p1) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p1, &[10], &tok);

    let ScheduledWork::MtpRound(r1) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 1");
    };
    let (cs1, sync1, def1) =
        sched.commit_mtp_round_fast(&r1, &[20, 21, 22], &[99, 21, 22, 23], Some(1));
    sched.flush_emissions(def1, &tok);
    assert!(sync1.is_some());
    assert_eq!(cs1.finished_seqs, 0);
    assert!(cs1.rolled_back_kv_blocks);
    assert!(cs1.freed_gdn_slots);

    // 2. Full accept K=3 (kv_len 4 -> 8): zero KV blocks rolled back, physical GDN slots still freed.
    let ScheduledWork::MtpRound(r2) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 2");
    };
    let (cs2, sync2, def2) =
        sched.commit_mtp_round_fast(&r2, &[20, 21, 22], &[20, 21, 22, 23], Some(1));
    sched.flush_emissions(def2, &tok);
    assert!(sync2.is_some());
    assert_eq!(cs2.finished_seqs, 0);
    assert!(!cs2.rolled_back_kv_blocks);
    assert!(cs2.freed_gdn_slots);

    // 3. Rejection within the same block (kv_len 8 -> 12 -> 9 stays on 3 blocks): no KV block freed.
    let ScheduledWork::MtpRound(r3) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 3");
    };
    let (cs3, sync3, def3) =
        sched.commit_mtp_round_fast(&r3, &[20, 21, 22], &[99, 21, 22, 23], Some(1));
    sched.flush_emissions(def3, &tok);
    assert!(sync3.is_some());
    assert_eq!(cs3.finished_seqs, 0);
    assert!(!cs3.rolled_back_kv_blocks);
    assert!(cs3.freed_gdn_slots);

    // 4. Cancelled sequence in flight still flags recycled candidate GDN slots.
    let ScheduledWork::MtpRound(r4) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 4");
    };
    cancel1.cancel();
    sched.evict_cancelled();
    let (cs4, sync4, _def4) =
        sched.commit_mtp_round_fast(&r4, &[20, 21, 22], &[20, 21, 22, 23], Some(1));
    assert!(sync4.is_none());
    assert_eq!(cs4.mtp_rounds, 0);
    assert!(!cs4.rolled_back_kv_blocks);
    assert!(cs4.freed_gdn_slots);

    // 5. Synchronous stop_strings commit path also flags KV block rollback and freed GDN slots.
    let (mut req2, _rx2) = make_mtp_req(101, vec![1, 2, 3], 32);
    req2.sampling.stop_strings = vec!["STOP".to_string()];
    sched.enqueue(req2);
    let ScheduledWork::Standard(p2) = sched.schedule_next().unwrap() else {
        panic!("expected prefill 2");
    };
    sched.commit_step(&p2, &[10], &tok);
    let ScheduledWork::MtpRound(r5) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 5");
    };
    assert!(r5.has_stop_strings);
    let (cs5, sync5) = sched.commit_mtp_round(&r5, &[20, 21, 23], &[30, 21, 23, 24], Some(1), &tok);
    assert!(sync5.is_some());
    assert_eq!(cs5.finished_seqs, 0);
    assert!(cs5.rolled_back_kv_blocks);
    assert!(cs5.freed_gdn_slots);
}

#[test]
fn issue_1944_scheduler_attaches_per_request_spec_and_timing_telemetry_on_eos() {
    let tok = mtp_test_tokenizer();
    let kv = PagedKvPool::new(32, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 32, 128, false, 3, 3, vec![127])
        .with_model_family(ModelFamily::Qwen4Moe)
        .with_spec_dynamic(false);

    let (req, mut rx) = make_mtp_req(202, vec![1, 2, 3], 32);
    sched.enqueue(req);
    let ScheduledWork::Standard(p1) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p1, &[10], &tok);
    let t0 = rx.try_recv().unwrap();
    assert!(t0.telemetry.is_none());

    // Round 1: propose 3 drafts, accept 2 (tokens [20, 21] + bonus 22).
    let ScheduledWork::MtpRound(r1) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 1");
    };
    let (_, _, def1) = sched.commit_mtp_round_fast(&r1, &[20, 21, 23], &[20, 21, 22, 24], Some(1));
    sched.flush_emissions(def1, &tok);
    for _ in 0..3 {
        assert!(rx.try_recv().unwrap().telemetry.is_none());
    }

    // Round 2: propose 3 drafts ([25, 127, 26]), accept 2 drafts ([25, 127]) hitting EOS at pos 1.
    let ScheduledWork::MtpRound(r2) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 2");
    };
    let (_, _, def2) =
        sched.commit_mtp_round_fast(&r2, &[25, 127, 26], &[25, 127, 27, 28], Some(1));
    sched.flush_emissions(def2, &tok);
    assert!(rx.try_recv().unwrap().telemetry.is_none());
    let last = rx.try_recv().unwrap();
    assert_eq!(last.finish_reason, Some(FinishReason::Stop));
    let tel = last.telemetry.expect("terminal token must carry telemetry");
    assert_eq!(tel.num_spec_steps, 2);
    assert_eq!(tel.num_draft_tokens, 6);
    assert_eq!(tel.num_accepted_draft_tokens, 4);
    assert!(tel.prefill_s >= 0.0 && tel.decode_s >= 0.0 && tel.ttft_s >= tel.prefill_s);
}

#[test]
fn pp_spec_commit_counts_each_sequence_by_its_own_verify_round() {
    let tok = mtp_test_tokenizer();
    let mut sched = ContinuousScheduler::new(
        PagedKvPool::new(64, 16, false),
        8,
        4,
        32,
        128,
        false,
        0,
        0,
        vec![127],
    );
    let mut receivers = Vec::new();
    for id in [1, 2, 3] {
        let (req, rx) = make_mtp_req(id, vec![1, 2, 3, 4], 32);
        receivers.push(rx);
        sched.enqueue(req);
    }
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&p, &[10, 10, 10], &tok);
    let ScheduledWork::Standard(d) = sched.schedule_next().unwrap() else {
        panic!();
    };
    // Sequence 0: verify round of 7 positions, 3 drafts accepted. Sequence 1: a round of 3
    // positions, no draft accepted. Sequence 2: decoded without a round (one token, length 0).
    let accepted = [vec![20, 21, 22, 23], vec![30], vec![40]];
    let cs = sched.commit_pp_spec_step(&d, &accepted, None, &[7, 3, 0], &tok);
    assert_eq!(cs.mtp_rounds, 2);
    assert_eq!(cs.mtp_draft_proposed, 6 + 2);
    assert_eq!(cs.mtp_draft_accepted, 3);
    assert_eq!(cs.mtp_draft_delivered, 3);
    assert_eq!(cs.mtp_verified_tokens, 4 + 1);
    assert_eq!(cs.mtp_accepted_tokens, 4 + 1);
    assert_eq!(cs.decode_tokens, 4 + 1 + 1);
}

#[test]
fn commit_driven_thinking_budget_keeps_mtp_fast_path_before_and_after_boundary() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::request::TokenMaskProvider;

    struct CommitDrivenBudgetMask {
        budget: usize,
        close_tok: i32,
        steps: AtomicUsize,
        closed: AtomicBool,
    }

    impl TokenMaskProvider for CommitDrivenBudgetMask {
        fn on_token_committed(&self, token_id: i32) {
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            if token_id == self.close_tok {
                self.closed.store(true, Ordering::Release);
            } else {
                self.steps.fetch_add(1, Ordering::AcqRel);
            }
        }

        fn is_unconstrained_for_next(&self, _prefix: &str, num_positions: usize) -> bool {
            self.closed.load(Ordering::Acquire)
                || self.steps.load(Ordering::Acquire) + num_positions <= self.budget
        }

        fn supports_spec_verify(&self, _prefix: &str) -> bool {
            true
        }

        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            if !self.closed.load(Ordering::Acquire)
                && self.steps.load(Ordering::Acquire) >= self.budget
            {
                let mut m = vec![0u8; vocab_size];
                m[self.close_tok as usize] = 1;
                Some(m)
            } else {
                None
            }
        }

        fn spec_verify_bitmasks(
            &self,
            _prefix: &str,
            draft_tokens: &[i32],
            vocab_size: usize,
        ) -> Option<Vec<Option<Vec<u32>>>> {
            if self.closed.load(Ordering::Acquire) {
                return None;
            }
            let base = self.steps.load(Ordering::Acquire);
            let words = vocab_size.div_ceil(32);
            let mut out = Vec::with_capacity(draft_tokens.len() + 1);
            for j in 0..=draft_tokens.len() {
                if j > 0 && draft_tokens[j - 1] == self.close_tok {
                    out.resize_with(draft_tokens.len() + 1, || None);
                    break;
                }
                if base + j >= self.budget {
                    let mut bits = vec![0u32; words];
                    bits[(self.close_tok as usize) >> 5] |=
                        1u32 << ((self.close_tok as usize) & 31);
                    out.push(Some(bits));
                } else {
                    out.push(None);
                }
            }
            out.iter().any(Option::is_some).then_some(out)
        }
    }

    let tok = mtp_test_tokenizer();
    let mask = Arc::new(CommitDrivenBudgetMask {
        budget: 8,
        close_tok: 99,
        steps: AtomicUsize::new(0),
        closed: AtomicBool::new(false),
    });
    let kv = PagedKvPool::new(64, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 32, 128, false, 4, 4, vec![127]);
    let (mut req, _rx) = make_mtp_req(1, vec![1, 2, 3], 32);
    req.token_mask = Some(Arc::clone(&mask) as Arc<dyn TokenMaskProvider>);
    sched.enqueue(req);

    // 1. Prefill (step 0 < 8): stays on unconstrained fast path (no token_mask, no sync detok).
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    assert!(p.seqs[0].token_mask.is_none());
    assert!(!p.needs_sync_detok());
    let _ = sched.commit_step_fast(&p, &[10]);
    assert_eq!(mask.steps.load(Ordering::Acquire), 1);

    // 2. MTP round 1 (1 + 5 = 6 <= 8): pure greedy fast path, zero bitmask overhead!
    let ScheduledWork::MtpRound(r1) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 1");
    };
    assert!(r1.all_pure_greedy);
    assert!(r1.token_masks.is_empty());
    assert!(!r1.has_stop_strings);
    let _ = sched.commit_mtp_round_fast(&r1, &[11, 12, 13, 14], &[11, 12, 13, 14, 15], Some(1));
    assert_eq!(mask.steps.load(Ordering::Acquire), 6);

    // 3. MTP round 2 (6 + 5 = 11 > 8, boundary round): activates spec_verify_bitmasks!
    let ScheduledWork::MtpRound(r2) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 2");
    };
    assert!(!r2.all_pure_greedy);
    assert_eq!(r2.token_masks.len(), 1);
    let (prov, pfx) = r2.token_masks[0].as_ref().unwrap();
    let per_pos = prov
        .spec_verify_bitmasks(pfx, &[16, 17, 18, 19], 128)
        .unwrap();
    assert!(per_pos[0].is_none());
    assert!(per_pos[1].is_none());
    assert!(per_pos[2].is_some());
    let _ = sched.commit_mtp_round(&r2, &[16, 17, 18, 19], &[16, 17, 99, 0, 0], Some(1), &tok);
    assert!(mask.closed.load(Ordering::Acquire));

    // 4. MTP round 3 (post-</think> answer): immediately returns to pure greedy fast path!
    let ScheduledWork::MtpRound(r3) = sched.schedule_next().unwrap() else {
        panic!("expected MTP round 3");
    };
    assert!(r3.all_pure_greedy);
    assert!(r3.token_masks.is_empty());
    assert!(!r3.has_stop_strings);
}
