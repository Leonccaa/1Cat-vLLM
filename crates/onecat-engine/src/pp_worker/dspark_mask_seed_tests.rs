// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Regression tests for P0-1 (deferred/latent masks in DSpark5) & P1-1 (PP4 seeds).

use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use anyhow::Result;
use onecat_models::StepInput;
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;

use crate::engine::sampler::derive_seq_seed;
use crate::pp_worker::PpStepResult;
use crate::pp_worker::adaptive_verify::PrefetchedVerifyResult;
use crate::pp_worker::pipeline::advance_prelaunch_seed;
use crate::pp_worker::suffix_draft::{DraftOrigin, HybridSuffixDrafter};
use crate::pp_worker::wire::{
    REPLY_STATUS_ERR, STEP_MODE_PREFILL_DSPARK, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK,
};
use crate::request::TokenLogprobInfo;

use super::*;

const BLOCK_SIZE: usize = 16;
const STAGING_BASE: i32 = 10_000;

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedFrame {
    mode: u8,
    slots: Vec<i32>,
    seeds: Vec<u64>,
    step_offset: u64,
    num_tokens: i32,
}

struct RecordingStage {
    accept_cap: usize,
    frames: Vec<RecordedFrame>,
}

impl RecordingStage {
    fn step(&mut self, frame: &PpWireFrame) -> StageStepReply {
        let input = &frame.step.input;
        self.frames.push(RecordedFrame {
            mode: frame.mode,
            slots: input.state_slots.clone(),
            seeds: frame.step.seeds.clone(),
            step_offset: frame.step.step_offset,
            num_tokens: input.num_tokens,
        });

        let mut counts = Vec::new();
        let mut tokens = Vec::new();
        let mut drafts = Vec::new();
        for (s, &slot) in input.state_slots.iter().enumerate() {
            let from = input.query_start_loc[s] as usize;
            let to = input.query_start_loc[s + 1] as usize;
            if frame.mode == STEP_MODE_VERIFY6_DSPARK {
                let take = (to - from).min(self.accept_cap).max(1);
                counts.push(take as i32);
                for &pos in &input.positions[from..from + take] {
                    tokens.push(1000 * (slot + 1) + pos + 1);
                }
                let last_pos = input.positions[from + take - 1] + 1;
                for d in 1..=DSPARK_BLOCK_SIZE as i32 {
                    drafts.push(1000 * (slot + 1) + last_pos + d);
                }
            } else {
                let last_pos = input.positions[to - 1];
                tokens.push(1000 * (slot + 1) + last_pos + 1);
                for d in 1..=DSPARK_BLOCK_SIZE as i32 {
                    drafts.push(1000 * (slot + 1) + last_pos + 1 + d);
                }
            }
        }

        let logprobs = if frame.step.requests_logprobs() {
            (0..input.state_slots.len())
                .map(|i| {
                    let want = frame.step.want_logprobs.get(i).copied().unwrap_or(false)
                        || frame.step.top_logprobs.get(i).copied().unwrap_or(0) > 0;
                    want.then_some(TokenLogprobInfo {
                        logprob: -0.25,
                        top_logprobs: Vec::new(),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        match frame.mode {
            STEP_MODE_VERIFY6_DSPARK => StageStepReply::Verify6Dspark {
                accepted_counts: counts,
                accepted_tokens: tokens,
                new_drafts: drafts,
                logprobs,
            },
            STEP_MODE_PREFILL_DSPARK => StageStepReply::PrefillDspark {
                tokens,
                drafts,
                logprobs,
            },
            _ => StageStepReply::Standard { tokens, logprobs },
        }
    }
}

fn serve_recording(mut sock: TcpStream, stage: &Mutex<RecordingStage>) -> Result<()> {
    let mut block_tables = SlotBlockTableSync::default();
    loop {
        let (tag, payload) = read_frame(&mut sock)?;
        if tag != TAG_STEP {
            return Ok(());
        }
        let (mut frame, deltas) = PpWireFrame::decode_with_bt_deltas(&payload)?;
        block_tables.apply_or_record(&mut frame.step.input, &deltas, BLOCK_SIZE)?;
        let reply = stage
            .lock()
            .map_err(|_| anyhow::anyhow!("recording stage poisoned"))?
            .step(&frame);
        let bytes = reply.encode_tagged(frame.micro_batch_id);
        if write_frame(&mut sock, TAG_TOKENS, &bytes).is_err() {
            let mut w = WireWriter::with_capacity(8);
            w.u8(REPLY_STATUS_ERR);
            w.u32(0);
            let _ = write_frame(&mut sock, TAG_TOKENS, &w.buf);
            return Ok(());
        }
    }
}

struct TestCluster {
    coord: PpCoordinator,
    stage: Arc<Mutex<RecordingStage>>,
    next_pos: HashMap<i32, i32>,
    next_tok: HashMap<i32, i32>,
    gen_len: HashMap<i32, u64>,
}

impl TestCluster {
    fn new(accept_cap: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let sock = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (peer, _) = listener.accept().unwrap();
        let stage = Arc::new(Mutex::new(RecordingStage {
            accept_cap,
            frames: Vec::new(),
        }));
        let served = Arc::clone(&stage);
        thread::spawn(move || {
            let _ = serve_recording(peer, &served);
        });
        let coord = PpCoordinator {
            stage0_pool: LocalPpStagePool::simulated(),
            peer_streams: vec![sock],
            pp_size: 4,
            dcp_size: 1,
            vocab_size: 1 << 16,
            block_size: BLOCK_SIZE,
            graph_max_kv_len: 1 << 16,
            captured_buckets: vec![1, 2, 4],
            captured_verify_shapes: Vec::new(),
            dspark_enabled: true,
            spec_dynamic: false,
            uses_looped_pp: false,
            loop_b_pending: false,
            interactive_pp: true,
            prices: Default::default(),
            adaptive_verify: AdaptiveVerifyController::default(),
            staging_base: STAGING_BASE,
            staging_per_slot: STAGING_BLOCKS_PER_SLOT,
            spec_slots: vec![SpecSlotState::default(); 4],
            in_flight: VecDeque::new(),
            in_flight_prefill_replies: 0,
            in_flight_prefill_slots: Vec::new(),
            maintenance: FrameMaintenance::default(),
            radix_tracker: DistributedRadixTracker::new(BLOCK_SIZE),
            bt_tx_sync: SlotBlockTableSync::default(),
            suffix_drafter: HybridSuffixDrafter::new(false, 4),
            dspark_rounds: 0,
            dspark_accepted_tokens: 0,
            _dma_latency_guard: CpuDmaLatencyGuard::acquire_zero_latency(),
            shutdown_sent: false,
        };
        Self {
            coord,
            stage,
            next_pos: HashMap::new(),
            next_tok: HashMap::new(),
            gen_len: HashMap::new(),
        }
    }

    fn prefill(&mut self, slot: i32, prompt_len: i32, base_seed: u64, temp: f32) {
        let blocks = (prompt_len as usize).div_ceil(BLOCK_SIZE);
        let token_ids: Vec<i32> = (0..prompt_len).map(|p| 1000 * (slot + 1) + p).collect();
        let positions: Vec<i32> = (0..prompt_len).collect();
        let block_table: Vec<i32> = (0..blocks).map(|i| slot * 100 + i as i32).collect();
        let greedy = temp <= 0.0;
        let step = PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: blocks as i32,
                seq_lens: vec![prompt_len],
                query_start_loc: vec![0, prompt_len],
                state_slots: vec![slot],
                reset_state_slots: vec![slot],
                logit_token_indices: vec![prompt_len - 1],
                num_seqs: 1,
                num_tokens: prompt_len,
                max_q_len: prompt_len,
                max_kv_len: prompt_len,
                is_pure_decode: false,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: None,
            temperatures: vec![temp],
            top_ps: vec![1.0],
            top_ks: vec![-1],
            min_ps: vec![0.0],
            repetition_penalties: vec![1.0],
            presence_penalties: vec![0.0],
            frequency_penalties: vec![0.0],
            logit_bias: Vec::new(),
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds: Vec::new(),
            all_greedy: greedy,
            seeds: vec![derive_seq_seed(base_seed, 0)],
            step_offset: 0,
        };
        let res = self
            .coord
            .execute_step_multi(Arc::new(step), true, &[false], &[base_seed])
            .unwrap();
        let first_tok = res.accepted_per_seq[0][0];
        self.next_pos.insert(slot, prompt_len);
        self.next_tok.insert(slot, first_tok);
        self.gen_len.insert(slot, 1);
    }

    fn decode_step(
        &mut self,
        slots: &[i32],
        base_seeds: &[u64],
        temp: f32,
        allow_dspark: bool,
        has_mask_provider: &[bool],
        want_logprobs: Vec<bool>,
    ) -> PpStepResult {
        let n = slots.len();
        let positions: Vec<i32> = slots.iter().map(|s| self.next_pos[s]).collect();
        let token_ids: Vec<i32> = slots.iter().map(|s| self.next_tok[s]).collect();
        let seq_lens: Vec<i32> = positions.iter().map(|&p| p + 1).collect();
        let known = |len: i32| (len as usize).div_ceil(BLOCK_SIZE);
        let stride = seq_lens.iter().map(|&l| known(l)).max().unwrap();
        let mut block_table = vec![-1; n * stride];
        for (s, &slot) in slots.iter().enumerate() {
            for b in 0..known(seq_lens[s]) {
                block_table[s * stride + b] = slot * 100 + b as i32;
            }
        }
        let seeds: Vec<u64> = slots
            .iter()
            .zip(base_seeds.iter())
            .map(|(slot, &base)| derive_seq_seed(base, self.gen_len[slot]))
            .collect();
        let greedy = temp <= 0.0;
        let step = PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: stride as i32,
                seq_lens: seq_lens.clone(),
                query_start_loc: (0..=n).map(|i| i as i32).collect(),
                state_slots: slots.to_vec(),
                reset_state_slots: Vec::new(),
                logit_token_indices: (0..n).map(|i| i as i32).collect(),
                num_seqs: n as i32,
                num_tokens: n as i32,
                max_q_len: 1,
                max_kv_len: seq_lens.iter().copied().max().unwrap(),
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: None,
            temperatures: vec![temp; n],
            top_ps: vec![1.0; n],
            top_ks: vec![-1; n],
            min_ps: vec![0.0; n],
            repetition_penalties: vec![1.0; n],
            presence_penalties: vec![0.0; n],
            frequency_penalties: vec![0.0; n],
            logit_bias: Vec::new(),
            token_mask_bitmasks: Vec::new(),
            want_logprobs,
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds: Vec::new(),
            all_greedy: greedy,
            seeds,
            step_offset: 0,
        };
        let res = self
            .coord
            .execute_step_multi(Arc::new(step), allow_dspark, has_mask_provider, base_seeds)
            .unwrap();
        for (&slot, accepted) in slots.iter().zip(&res.accepted_per_seq) {
            let cnt = accepted.len();
            *self.next_pos.get_mut(&slot).unwrap() += cnt as i32;
            self.next_tok.insert(slot, accepted[cnt - 1]);
            *self.gen_len.get_mut(&slot).unwrap() += cnt as u64;
        }
        res
    }

    fn take_frames(&self) -> Vec<RecordedFrame> {
        std::mem::take(&mut self.stage.lock().unwrap().frames)
    }
}

#[test]
fn latent_mask_provider_excluded_from_verify_and_prelaunch_while_sibling_verifies() {
    let mut cluster = TestCluster::new(4);
    cluster.prefill(0, 8, 11, 0.0);
    cluster.prefill(1, 8, 22, 0.0);
    cluster.take_frames();

    // Slot 0 is unconstrained (`has_mask_provider = false`); slot 1 has a latent/deferred mask
    // provider (`has_mask_provider = true` with EMPTY `token_mask_bitmasks`, e.g. `LlGuidance`
    // during `<think>`). Across 4 decode rounds, slot 1 must NEVER enter DSpark5 verify or
    // prelaunch, while sibling slot 0 continues verifying multi-token rounds normally.
    for _ in 0..4 {
        let res = cluster.decode_step(&[0, 1], &[11, 22], 0.0, true, &[false, true], Vec::new());
        assert!(res.is_dspark_round);
        assert_eq!(res.accepted_per_seq[0].len(), 4);
        assert_eq!(res.accepted_per_seq[1].len(), 1);
        assert_eq!(res.verify_len_per_seq[1], 0);
        assert!(
            !cluster
                .coord
                .in_flight
                .iter()
                .any(|mb| mb.seqs.iter().any(|s| s.slot == 1)),
            "latent-masked slot 1 must never be prelaunched into in_flight"
        );
    }

    cluster.coord.drain_in_flight_if_any();
    let frames = cluster.take_frames();
    assert!(
        frames
            .iter()
            .any(|f| f.mode == STEP_MODE_VERIFY6_DSPARK && f.slots == [0]),
        "unmasked sibling slot 0 must still run DSpark5 verify"
    );
    assert!(
        !frames
            .iter()
            .any(|f| f.mode == STEP_MODE_VERIFY6_DSPARK && f.slots.contains(&1)),
        "latent-masked slot 1 must never appear in STEP_MODE_VERIFY6_DSPARK frames"
    );
    assert_eq!(
        frames
            .iter()
            .filter(|f| f.mode == STEP_MODE_STANDARD && f.slots == [1])
            .count(),
        4,
        "latent-masked slot 1 must execute every step via 1-token STEP_MODE_STANDARD"
    );
}

#[test]
fn section3_and_section4_never_consume_prefetched_result_when_masked_or_logprobs() {
    let mut cluster = TestCluster::new(4);
    cluster.prefill(0, 8, 77, 0.7);
    // Run 1 unconstrained decode step so slot 0 prelaunches round 2 into `in_flight`.
    let r1 = cluster.decode_step(&[0], &[77], 0.7, true, &[false], Vec::new());
    assert_eq!(r1.accepted_per_seq[0].len(), 4);
    assert_eq!(cluster.coord.in_flight.len(), 1);
    cluster.take_frames();

    // Case A (in_flight_matches_step + Section 3): mask provider activates (even with empty
    // `token_mask_bitmasks`). `in_flight` must be drained without matching, `prefetched_result`
    // must NOT be consumed, and slot 0 must run a fresh 1-token STEP_MODE_STANDARD step.
    let r2 = cluster.decode_step(&[0], &[77], 0.7, true, &[true], Vec::new());
    assert_eq!(r2.accepted_per_seq[0].len(), 1);
    assert_eq!(r2.verify_len_per_seq[0], 0);
    assert!(cluster.coord.in_flight.is_empty());
    assert!(cluster.coord.spec_slots[0].prefetched_result.is_none());
    let frames_a = cluster.take_frames();
    assert!(
        frames_a
            .iter()
            .any(|f| f.mode == STEP_MODE_STANDARD && f.slots == [0]),
        "Section 3 must run STEP_MODE_STANDARD rather than consuming prefetched_result"
    );

    // Case B (Section 4, allow_dspark = false): seed matching `prefetched_result`, then call with
    // `has_mask_provider = [true]`. Section 4 must reject `prefetched_result` and run standard.
    let pos_b = cluster.next_pos[&0];
    let tok_b = cluster.next_tok[&0];
    let seed_b = derive_seq_seed(77, cluster.gen_len[&0]);
    cluster.coord.spec_slots[0].prefetched_result = Some(PrefetchedVerifyResult {
        expected_pos: pos_b,
        expected_tok: tok_b,
        expected_seed: seed_b,
        accepted_tokens: vec![9999, 9998, 9997],
        new_drafts: None,
        new_draft_origin: DraftOrigin::DsparkOnly,
        verify_len: 6,
    });
    let r3 = cluster.decode_step(&[0], &[77], 0.7, false, &[true], Vec::new());
    assert_eq!(r3.accepted_per_seq[0].len(), 1);
    assert_ne!(r3.accepted_per_seq[0][0], 9999);
    assert!(cluster.coord.spec_slots[0].prefetched_result.is_none());
    assert_eq!(cluster.take_frames().len(), 1);

    // Case C (Section 4, allow_dspark = false): seed matching `prefetched_result`, then call with
    // `want_logprobs = [true]`. Section 4 must reject `prefetched_result` and return logprobs.
    let pos_c = cluster.next_pos[&0];
    let tok_c = cluster.next_tok[&0];
    let seed_c = derive_seq_seed(77, cluster.gen_len[&0]);
    cluster.coord.spec_slots[0].prefetched_result = Some(PrefetchedVerifyResult {
        expected_pos: pos_c,
        expected_tok: tok_c,
        expected_seed: seed_c,
        accepted_tokens: vec![8888, 8887],
        new_drafts: None,
        new_draft_origin: DraftOrigin::DsparkOnly,
        verify_len: 6,
    });
    let r4 = cluster.decode_step(&[0], &[77], 0.7, false, &[false], vec![true]);
    assert_eq!(r4.accepted_per_seq[0].len(), 1);
    assert_ne!(r4.accepted_per_seq[0][0], 8888);
    assert!(r4.logprobs.as_ref().is_some_and(|lps| lps[0].is_some()));
    assert!(cluster.coord.spec_slots[0].prefetched_result.is_none());
}

#[test]
fn advance_prelaunch_seed_matches_derive_seq_seed_across_arbitrary_steps() {
    let bases = [0u64, 1, 42, 0x1234_5678_9ABC_DEF0, u64::MAX];
    let steps = [0u64, 1, 2, 7, 1024, u64::MAX - 3];
    for &base in &bases {
        for &s in &steps {
            let cur = derive_seq_seed(base, s);
            for acc_cnt in 1..=6usize {
                let advanced = advance_prelaunch_seed(cur, base, acc_cnt);
                let expected = derive_seq_seed(base, s.wrapping_add(acc_cnt as u64));
                assert_eq!(
                    advanced, expected,
                    "seed mismatch for base={base:#x} step={s} acc_cnt={acc_cnt}"
                );
            }
        }
        // Chained multi-round prelaunch advancement matches direct step derivation.
        let mut cur = derive_seq_seed(base, 1);
        let mut total = 1u64;
        for acc_cnt in [3usize, 6, 1, 4, 2, 5] {
            cur = advance_prelaunch_seed(cur, base, acc_cnt);
            total += acc_cnt as u64;
            assert_eq!(cur, derive_seq_seed(base, total));
        }
    }
}

#[test]
fn sequential_requests_with_same_seed_emit_identical_verify_and_prelaunch_seeds() {
    const REQ_SEED: u64 = 0xCAFE_BABE_1337;
    let mut cluster = TestCluster::new(3);

    // Request A at step 0: prefill + 4 non-greedy DSpark5 decode rounds (with prelaunch!).
    cluster.prefill(0, 8, REQ_SEED, 0.8);
    for _ in 0..4 {
        let res = cluster.decode_step(&[0], &[REQ_SEED], 0.8, true, &[false], Vec::new());
        assert_eq!(res.accepted_per_seq[0].len(), 3);
    }
    cluster.coord.release_finished_slot(0);
    let frames_a = cluster.take_frames();

    // Unrelated filler request advancing cluster work between Request A and Request B.
    cluster.prefill(1, 10, 0x9999, 0.8);
    for _ in 0..5 {
        let _ = cluster.decode_step(&[1], &[0x9999], 0.8, true, &[false], Vec::new());
    }
    cluster.coord.release_finished_slot(1);
    cluster.take_frames();

    // Request B with identical `REQ_SEED` after arbitrary prior traffic.
    cluster.prefill(0, 8, REQ_SEED, 0.8);
    for _ in 0..4 {
        let res = cluster.decode_step(&[0], &[REQ_SEED], 0.8, true, &[false], Vec::new());
        assert_eq!(res.accepted_per_seq[0].len(), 3);
    }
    cluster.coord.release_finished_slot(0);
    let frames_b = cluster.take_frames();

    assert_eq!(
        frames_a, frames_b,
        "identical-seed sequential requests must produce bit-identical wire frames"
    );
    assert!(
        frames_a.iter().all(|f| f.step_offset == 0),
        "every PP frame must keep step_offset == 0"
    );

    // Verify exact seed progression across prefill (step 0) + initial verify (step 1) +
    // prelaunched verify rounds (steps 4, 7, 10, 13).
    let expected_steps = [0u64, 1, 4, 7, 10, 13];
    let observed_seeds: Vec<u64> = frames_a.iter().map(|f| f.seeds[0]).collect();
    let expected_seeds: Vec<u64> = expected_steps
        .iter()
        .map(|&s| derive_seq_seed(REQ_SEED, s))
        .collect();
    assert_eq!(observed_seeds, expected_seeds);
}
