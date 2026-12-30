// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Unit tests for Wave-4C burst coalescing, live rebalance, ring-tail safety,
//! and 128K+ long-context DP balancing.

use anyhow::Result;
use onecat_ops::{CompiledStepOutcome, OnecatDpSeqOutput};
use onecat_plan::TopologyConfig;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::tokenizer::TokenizerDecode;

use super::dp_coordinator::{DpLockstepScheduler, DpSchedulerConfig};
use super::dp_policy::{DpSotaPolicyConfig, should_live_rebalance};

struct DummyTokenizer;

impl TokenizerDecode for DummyTokenizer {
    fn decode_ids(&self, ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
        Ok(ids.iter().map(|id| format!("t{id} ")).collect())
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        Some(format!("t{id}"))
    }
}

fn test_cfg(dp_size: usize) -> DpSchedulerConfig {
    DpSchedulerConfig {
        topology: TopologyConfig {
            dp_size,
            ep_size: 8,
            dp_kv_migrate: true,
            dp_kv_migrate_min_tokens: 1024,
            l3_nvme_gb: 64.0,
            phase_separated_only: true,
        },
        block_size: 512,
        max_slots_per_dp: 128,
        usable_kv_pages_per_dp: 256,
        prefill_chunk_per_dp: 4096,
        max_context: 131_072,
        spec_max_k: 5,
        eos_token_ids: vec![2],
        enable_prefix_cache: true,
        sota: DpSotaPolicyConfig::default(),
    }
}

fn make_req(
    id: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens,
            temperature: 0.0,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

fn make_single_out(seq_id: u64, req_slot: i32, dp_rank: u32, tok: i32) -> OnecatDpSeqOutput {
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

#[test]
fn should_live_rebalance_steps_down_multi_bucket_skew() {
    let buckets = vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64];
    // dp0=42 (bucket 48), dp1=22 -> balanced target=32 < 48 => MUST rebalance immediately!
    assert_eq!(
        should_live_rebalance(&[42, 22], &buckets, 4, 4, 2),
        Some((0, 1))
    );
    // dp0=33 (bucket 40), dp1=31 -> balanced target=32 < 40 => MUST rebalance!
    assert_eq!(
        should_live_rebalance(&[33, 31], &buckets, 4, 4, 2),
        Some((0, 1))
    );
    // dp0=30 (bucket 32), dp1=26 -> balanced target=28 (bucket 32 == 32) => NO churn!
    assert_eq!(should_live_rebalance(&[30, 26], &buckets, 4, 4, 2), None);
}

#[test]
fn l1_free_block_ratio_and_idle_burst_coalesce_tiers() {
    let mut sched = DpLockstepScheduler::new(test_cfg(2));
    assert!((sched.l1_free_block_ratio() - 1.0).abs() < 1e-6);

    // 4K solo prompt -> tiny 2ms blind wait, 25ms peer wait when HTTP peer is tokenizing
    let (r0, _rx0) = make_req(10, vec![1; 4_096], 4);
    sched.enqueue(r0);
    assert_eq!(sched.idle_burst_coalesce_target(), Some((10, 2, 25)));

    // 16K solo prompt -> 0ms blind wait (solo C=1 instant launch), 60ms peer wait
    sched.abort_all();
    let (r1, _rx1) = make_req(1, vec![42; 16_384], 4);
    sched.enqueue(r1);
    assert_eq!(sched.idle_burst_coalesce_target(), Some((1, 0, 60)));

    // 256K solo prompt -> 0ms blind wait, 200ms peer wait for C2 long-context burst lockstep
    sched.abort_all();
    let (r2, _rx2) = make_req(2, vec![7; 262_144], 4);
    sched.enqueue(r2);
    assert_eq!(sched.idle_burst_coalesce_target(), Some((2, 0, 200)));
}

#[test]
fn wrapped_ring_tail_never_emits_corrupted_l1_save_on_release() {
    let mut cfg = test_cfg(1);
    cfg.block_size = 512;
    cfg.usable_kv_pages_per_dp = 16;
    cfg.spec_max_k = 0;
    let mut sched = DpLockstepScheduler::new(cfg);

    // 700-tok prompt = 1 block (512) + 188 tail (>128 ring headroom), <2*bs so no prefill split.
    // Releasing at kv_len=700 MUST NOT emit a wrapped-around L1_SAVE for block 512.
    let p: Vec<i32> = (5000..5700).collect();
    for seq_id in 1..=2u64 {
        let (r, _rx) = make_req(seq_id, p.clone(), 1);
        sched.enqueue(r);
        let s = sched.build_next_step().unwrap();
        let d = &s.step_req.dp_batches[0].seqs[0];
        assert_eq!(d.start_pos, 0);
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: s.step_req.step_id,
                outputs: vec![make_single_out(seq_id, d.req_slot, 0, 2)],
                device_step_ms: 2.0,
                comm_ms: 0.0,
                bucket_used: 1,
            },
            &DummyTokenizer,
            true,
        );
        let saves = sched.take_pending_kv_transfers();
        assert!(
            saves.is_empty(),
            "wrapped tail (188 > 128) must never emit corrupted L1_SAVE: {:?}",
            saves
        );
    }
}

#[test]
fn cold_long_ctx_requests_spread_evenly_across_dps() {
    let mut cfg = test_cfg(2);
    cfg.usable_kv_pages_per_dp = 4096;
    cfg.max_context = 262_144;
    let mut sched = DpLockstepScheduler::new(cfg);

    // Enqueue two distinct 140K-token cold prompts (>= 128K LONG_CTX_THRESH) together.
    let p0: Vec<i32> = (0..140_000).map(|i| (i % 10_000) + 100).collect();
    let p1: Vec<i32> = (0..140_000).map(|i| (i % 10_000) + 20_000).collect();
    let (r0, _rx0) = make_req(101, p0, 8);
    let (r1, _rx1) = make_req(102, p1, 8);
    sched.enqueue(r0);
    sched.enqueue(r1);

    let step = sched.build_next_step().expect("prefill step");
    assert_eq!(
        step.step_req.active_dp_mask, 0b11,
        "both DPs must share the two >=128K cold requests"
    );
    assert_eq!(step.step_req.dp_batches[0].seqs.len(), 1);
    assert_eq!(step.step_req.dp_batches[1].seqs.len(), 1);
}
