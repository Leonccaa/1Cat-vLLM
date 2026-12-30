// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Regression tests for DPxEP anti-starvation decode duty-cycle, per-DP prefill wave capping,
// and cold sibling prefix serialization.

use anyhow::Result;
use onecat_ops::{CompiledStepOutcome, OnecatCompiledStepKind, OnecatDpSeqOutput};
use onecat_plan::TopologyConfig;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::tokenizer::TokenizerDecode;

use super::dp_coordinator::{DpLockstepScheduler, DpSchedulerConfig};
use super::dp_policy::DpSotaPolicyConfig;

struct DummyTokenizer;

impl TokenizerDecode for DummyTokenizer {
    fn decode_ids(&self, ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
        Ok(ids.iter().map(|id| format!("t{id} ")).collect())
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        Some(format!("t{id}"))
    }
}

fn make_req(
    id: u64,
    tokens: Vec<i32>,
    max_tokens: usize,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: tokens,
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
    };
    (req, rx)
}

fn make_out(seq_id: u64, req_slot: i32, dp_rank: u32, tok: i32) -> OnecatDpSeqOutput {
    OnecatDpSeqOutput {
        seq_id,
        req_slot,
        dp_rank,
        num_accepted: 1,
        draft_proposed: 0,
        tokens: [tok, 0, 0, 0, 0, 0, 0, 0],
        logprobs: [0.0; 8],
        reserved: [0; 4],
    }
}

fn fairness_cfg(dp_size: usize) -> DpSchedulerConfig {
    DpSchedulerConfig {
        topology: TopologyConfig {
            dp_size,
            ep_size: 8,
            dp_kv_migrate: true,
            dp_kv_migrate_min_tokens: 1024,
            l3_nvme_gb: 0.0,
            phase_separated_only: true,
        },
        usable_kv_pages_per_dp: 2048,
        block_size: 512,
        max_slots_per_dp: 64,
        max_context: 131_072,
        prefill_chunk_per_dp: 2048,
        spec_max_k: 4,
        eos_token_ids: vec![2],
        enable_prefix_cache: true,
        sota: DpSotaPolicyConfig {
            max_consec_prefill_with_decoders: 2,
            ..DpSotaPolicyConfig::default()
        },
    }
}

#[test]
fn marathon_cold_prefill_yields_decode_quantum_to_active_decoders() {
    let mut sched = DpLockstepScheduler::new(fairness_cfg(2));

    // Step 1: admit and finish prefill of a short request (seq 1) so it enters active Decode.
    let (r1, mut rx1) = make_req(1, vec![10; 128], 6);
    sched.enqueue(r1);
    let pf1 = sched.build_next_step().expect("seq 1 prefill");
    let s1 = pf1
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter().map(move |s| (b.dp_rank, s)))
        .next()
        .unwrap();
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: pf1.step_req.step_id,
            outputs: vec![make_out(1, s1.1.req_slot, s1.0, 100)],
            device_step_ms: 5.0,
            comm_ms: 0.1,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );

    // Enqueue a heavy 16K cold prompt (8 prefill chunks of 2048!) while seq 1 is actively decoding.
    let (r_big, _rx_big) = make_req(2, (0..16_384).collect(), 8);
    sched.enqueue(r_big);

    // Run steps and verify Decode is NOT starved until all 8 chunks complete:
    // Decode quantum runs first, then at most 2 prefill chunks before yielding Decode again!
    let mut max_consec_pf = 0u32;
    let mut cur_consec_pf = 0u32;
    let mut decode_steps_seen = 0u32;
    let mut seq1_finished = false;
    for _ in 0..20 {
        let Some(step) = sched.build_next_step() else {
            break;
        };
        let is_pf = step.step_req.step_kind == OnecatCompiledStepKind::ONECAT_STEP_PREFILL;
        if is_pf {
            cur_consec_pf += 1;
            max_consec_pf = max_consec_pf.max(cur_consec_pf);
        } else {
            cur_consec_pf = 0;
            decode_steps_seen += 1;
        }
        let outs: Vec<OnecatDpSeqOutput> = step
            .step_req
            .dp_batches
            .iter()
            .flat_map(|b| {
                b.seqs.iter().filter_map(move |s| {
                    if !is_pf || (s.flags & 1) != 0 {
                        Some(make_out(s.seq_id, s.req_slot, b.dp_rank, 101))
                    } else {
                        None
                    }
                })
            })
            .collect();
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: step.step_req.step_id,
                outputs: outs,
                device_step_ms: 8.0,
                comm_ms: 0.1,
                bucket_used: 1,
            },
            &DummyTokenizer,
            is_pf,
        );
        while let Ok(tok) = rx1.try_recv() {
            if tok.finish_reason.is_some() {
                seq1_finished = true;
            }
        }
        if seq1_finished {
            break;
        }
    }
    assert!(
        seq1_finished,
        "active decoder must finish without waiting for 16K cold prefill"
    );
    assert!(
        decode_steps_seen >= 5,
        "expected regular decode steps, got {decode_steps_seen}"
    );
    assert!(
        max_consec_pf <= 2,
        "must not exceed max_consec_prefill_with_decoders=2, got {max_consec_pf}"
    );
}

#[test]
fn concurrent_cold_sibling_turns_serialize_leader_and_hit_prefix_cache() {
    let mut sched = DpLockstepScheduler::new(fairness_cfg(2));

    // Three concurrent turns of the same conversation sharing 4096 tokens (8 blocks).
    let base: Vec<i32> = (1000..5096).collect();
    let mut p1 = base.clone();
    p1.extend_from_slice(&[1, 2, 3, 4]);
    let mut p2 = p1.clone();
    p2.extend_from_slice(&[5, 6, 7, 8, 9, 10]);
    let mut p3 = p2.clone();
    p3.extend_from_slice(&[11, 12, 13, 14, 15, 16]);

    let (r1, _rx1) = make_req(1, p1, 4);
    let (r2, _rx2) = make_req(2, p2, 4);
    let (r3, _rx3) = make_req(3, p3, 4);
    sched.enqueue(r1);
    sched.enqueue(r2);
    sched.enqueue(r3);

    // Step 1: ONLY leader (seq 1) must be admitted; siblings 2 & 3 stay queued in `waiting`!
    let step1 = sched.build_next_step().expect("leader chunk 1");
    assert_eq!(sched.snapshot().running_reqs, 1);
    assert_eq!(sched.snapshot().waiting_reqs, 2);

    // Finish leader prefill (2 chunks at solo CP2 = 4096 + 4 tokens).
    let finish_step = |sched: &mut DpLockstepScheduler,
                       step: super::dp_coordinator::PlannedLockstepStep| {
        let is_pf = step.step_req.step_kind == OnecatCompiledStepKind::ONECAT_STEP_PREFILL;
        let outs: Vec<OnecatDpSeqOutput> = step
            .step_req
            .dp_batches
            .iter()
            .flat_map(|b| {
                b.seqs.iter().filter_map(move |s| {
                    if !is_pf || (s.flags & 1) != 0 {
                        Some(make_out(s.seq_id, s.req_slot, b.dp_rank, 77))
                    } else {
                        None
                    }
                })
            })
            .collect();
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: step.step_req.step_id,
                outputs: outs,
                device_step_ms: 8.0,
                comm_ms: 0.1,
                bucket_used: 1,
            },
            &DummyTokenizer,
            is_pf,
        );
    };
    finish_step(&mut sched, step1);

    // Drain remaining chunks + decode quantum until seq 2 & seq 3 admit and hit L1 cache!
    let mut seq2_start_pos = 0i32;
    let mut seq3_start_pos = 0i32;
    for _ in 0..12 {
        let Some(step) = sched.build_next_step() else {
            break;
        };
        if step.step_req.step_kind == OnecatCompiledStepKind::ONECAT_STEP_PREFILL {
            for b in &step.step_req.dp_batches {
                for s in &b.seqs {
                    if s.seq_id == 2 && seq2_start_pos == 0 {
                        seq2_start_pos = s.start_pos;
                    }
                    if s.seq_id == 3 && seq3_start_pos == 0 {
                        seq3_start_pos = s.start_pos;
                    }
                }
            }
        }
        finish_step(&mut sched, step);
        if seq2_start_pos > 0 && seq3_start_pos > 0 {
            break;
        }
    }
    assert_eq!(
        seq2_start_pos, 4096,
        "sibling seq 2 must hit 4096-tok L1 anchor"
    );
    assert_eq!(
        seq3_start_pos, 4096,
        "sibling seq 3 must hit 4096-tok L1 anchor"
    );
    assert!(sched.snapshot().prefix_cache_hit_tokens >= 8192);
}

#[test]
fn heavy_cold_on_dp0_redirects_independent_cold_to_idle_dp1() {
    let mut sched = DpLockstepScheduler::new(fairness_cfg(2));

    // Two completely independent 8K cold prompts -> must spread across DP0 & DP1, never double-pack DP0.
    let (r1, _rx1) = make_req(1, (10_000..18_192).collect(), 4);
    let (r2, _rx2) = make_req(2, (50_000..58_192).collect(), 4);
    sched.enqueue(r1);
    sched.enqueue(r2);

    let step = sched.build_next_step().expect("dual-DP cold wave");
    let dp0_cnt = step.step_req.dp_batches[0].seqs.len();
    let dp1_cnt = step.step_req.dp_batches[1].seqs.len();
    assert_eq!(
        (dp0_cnt, dp1_cnt),
        (1, 1),
        "independent cold prompts must occupy DP0 and DP1"
    );
}
