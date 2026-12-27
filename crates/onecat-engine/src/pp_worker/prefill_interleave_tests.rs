// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for Looped PP4 Interleaved Prefill Pipelining.

use std::collections::VecDeque;

use anyhow::Result;

use super::super::looped_pp_async::{LoopedForwardRecvTicket, LoopedRecvPlanner};
use super::super::prefill_pipe::{
    PrefillSplitPolicy, build_prefill_sub_step, next_prefill_frame_mode, plan_prefill_sub_chunks,
    plan_prefill_sub_chunks_with_policy, prefill_interleave_enabled, prefill_max_in_flight,
    prefill_should_split_balanced, prefill_split_policy, prefill_step_conflicts_with_in_flight,
};
use super::super::wire::{
    STEP_LOOP_OP_BOTH, STEP_LOOP_OP_FLUSH_B, STEP_LOOP_OP_INTERLEAVE, STEP_LOOP_OP_MASK,
    STEP_LOOP_OP_PASS_A_ONLY, STEP_MODE_BASE_MASK, STEP_MODE_PREFILL_DSPARK,
    STEP_MODE_PREFILL_DSPARK_CTX_ONLY, STEP_MODE_STANDARD,
};
use super::make_test_step;

/// Simulates Stage 3's `mod.rs` TCP reply emission contract for `PASS_A_ONLY / INTERLEAVE / FLUSH_B`
/// alongside Stage 0's `in_flight_prefill_replies` & backpressure drain.
struct Stage3ReplySim {
    stashed_mb: Option<u32>,
    emitted_mbs: Vec<u32>,
    consumed: usize,
}

impl Stage3ReplySim {
    fn new() -> Self {
        Self {
            stashed_mb: None,
            emitted_mbs: Vec::new(),
            consumed: 0,
        }
    }

    fn on_step(&mut self, mode: u8, mb_id: u32) {
        match mode & STEP_LOOP_OP_MASK {
            STEP_LOOP_OP_PASS_A_ONLY => {
                assert!(
                    self.stashed_mb.is_none(),
                    "double PASS_A_ONLY without flush"
                );
                self.stashed_mb = Some(mb_id);
            }
            STEP_LOOP_OP_INTERLEAVE => {
                let prev = self
                    .stashed_mb
                    .replace(mb_id)
                    .expect("INTERLEAVE with empty Stage-3 stash");
                self.emitted_mbs.push(prev);
            }
            STEP_LOOP_OP_FLUSH_B => {
                let prev = self
                    .stashed_mb
                    .take()
                    .expect("FLUSH_B with empty Stage-3 stash");
                self.emitted_mbs.push(prev);
            }
            STEP_LOOP_OP_BOTH => {
                assert!(self.stashed_mb.is_none(), "BOTH while stash is non-empty");
                self.emitted_mbs.push(mb_id);
            }
            other => panic!("unexpected loop_op {other:#x}"),
        }
    }

    fn unread_replies(&self) -> usize {
        self.emitted_mbs.len().saturating_sub(self.consumed)
    }

    fn read_one(&mut self) -> u32 {
        assert!(
            self.unread_replies() >= 1,
            "Stage 0 deadlocked waiting for TAG_TOKENS (emitted={}, consumed={})",
            self.emitted_mbs.len(),
            self.consumed
        );
        let id = self.emitted_mbs[self.consumed];
        self.consumed += 1;
        id
    }
}

#[test]
fn streamed_can_stream_whole_interleave_backpressure_and_drain() {
    assert!(prefill_interleave_enabled(true, 4));
    assert!(!prefill_interleave_enabled(false, 4));
    assert!(!prefill_interleave_enabled(true, 2));
    assert_eq!(prefill_max_in_flight(true, 4), 6);
    assert_eq!(prefill_max_in_flight(false, 4), 5);

    // 12-step 48K streamed prefill (11 CTX_ONLY + 1 final output): exercises backpressure
    // at max_in_flight = 6 repeatedly and proves Stage 3 always has >= 1 emitted reply ready.
    let interleave = prefill_interleave_enabled(true, 4);
    let max_in_flight = prefill_max_in_flight(true, 4);
    let mut loop_b_pending = false;
    let mut in_flight_replies = 0usize;
    let mut s3 = Stage3ReplySim::new();
    let mut wire_ops = Vec::new();
    let mut read_ids = Vec::new();

    for step_idx in 0..12u32 {
        let is_output = step_idx == 11;
        while in_flight_replies >= max_in_flight {
            read_ids.push(s3.read_one());
            in_flight_replies -= 1;
        }
        let base_mode = if is_output {
            STEP_MODE_PREFILL_DSPARK
        } else {
            STEP_MODE_PREFILL_DSPARK_CTX_ONLY
        };
        let mode =
            next_prefill_frame_mode(base_mode, interleave, 4096, !is_output, &mut loop_b_pending);
        assert_eq!(mode & STEP_MODE_BASE_MASK, base_mode);
        wire_ops.push(mode & STEP_LOOP_OP_MASK);
        s3.on_step(mode, step_idx);

        if !is_output {
            in_flight_replies += 1;
        } else {
            if loop_b_pending {
                loop_b_pending = false;
                wire_ops.push(STEP_LOOP_OP_FLUSH_B);
                s3.on_step(STEP_MODE_VERIFY6_FLUSH_DUMMY, 0);
            }
            while in_flight_replies > 0 {
                read_ids.push(s3.read_one());
                in_flight_replies -= 1;
            }
            read_ids.push(s3.read_one());
        }
    }

    assert!(!loop_b_pending);
    assert!(s3.stashed_mb.is_none());
    assert_eq!(s3.unread_replies(), 0);
    assert_eq!(read_ids, (0..12u32).collect::<Vec<_>>());
    assert_eq!(wire_ops[0], STEP_LOOP_OP_PASS_A_ONLY);
    assert!(
        wire_ops[1..12]
            .iter()
            .all(|&op| op == STEP_LOOP_OP_INTERLEAVE)
    );
    assert_eq!(wire_ops[12], STEP_LOOP_OP_FLUSH_B);

    // Preemptive `drain_in_flight_prefill` after 1 chunk (PASS_A_ONLY -> FLUSH_B) and 3 chunks.
    for num_ctx in [1u32, 3u32] {
        let mut pending_b = false;
        let mut inflight = 0usize;
        let mut sim = Stage3ReplySim::new();
        for i in 0..num_ctx {
            let mode = next_prefill_frame_mode(
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
                true,
                2048,
                true,
                &mut pending_b,
            );
            sim.on_step(mode, i);
            inflight += 1;
        }
        assert!(pending_b);
        assert_eq!(inflight, num_ctx as usize);
        // drain_in_flight_prefill: flushes loop_b_pending then drains exact `inflight` replies.
        if inflight > 0 && pending_b {
            pending_b = false;
            sim.on_step(STEP_MODE_VERIFY6_FLUSH_DUMMY, 0);
        }
        let mut drained = Vec::new();
        while inflight > 0 {
            drained.push(sim.read_one());
            inflight -= 1;
        }
        assert!(!pending_b);
        assert!(sim.stashed_mb.is_none());
        assert_eq!(sim.unread_replies(), 0);
        assert_eq!(drained, (0..num_ctx).collect::<Vec<_>>());
    }

    // Non-looped PP4 keeps STEP_LOOP_OP_BOTH unconditionally with zero loop_b_pending.
    let mut non_loop_pending = false;
    for is_out in [false, false, true] {
        let mode = next_prefill_frame_mode(
            if is_out {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            },
            false,
            4096,
            !is_out,
            &mut non_loop_pending,
        );
        assert_eq!(mode & STEP_LOOP_OP_MASK, STEP_LOOP_OP_BOTH);
        assert!(!non_loop_pending);
    }
}

const STEP_MODE_VERIFY6_FLUSH_DUMMY: u8 =
    super::super::wire::STEP_MODE_VERIFY6_DSPARK | STEP_LOOP_OP_FLUSH_B;

#[test]
fn standalone_short_single_4k_split_interleave_and_single_chunk_fast_path() {
    for (seq_len, exp_lens) in [
        (4096usize, vec![1024usize, 1024, 1024, 1024]),
        (3072, vec![768, 768, 768, 768]),
        (2048, vec![512, 512, 512, 512]),
    ] {
        let plan = plan_prefill_sub_chunks(&[0, seq_len as i32], true, true, 4, 4096);
        let lens: Vec<usize> = plan.iter().map(|c| c.range.len()).collect();
        assert_eq!(lens, exp_lens, "seq_len={seq_len}");
        assert!(plan[0].is_seq_first && !plan[0].emits_output);
        assert!(plan[3].is_seq_last && plan[3].emits_output);

        let mut loop_b_pending = false;
        let mut s3 = Stage3ReplySim::new();
        let mut ops = Vec::new();
        for (idx, item) in plan.iter().enumerate() {
            let base = if item.emits_output {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            };
            let has_more = idx + 1 < plan.len();
            let mode = next_prefill_frame_mode(
                base,
                true,
                item.range.len(),
                has_more,
                &mut loop_b_pending,
            );
            ops.push(mode & STEP_LOOP_OP_MASK);
            s3.on_step(mode, idx as u32);
        }
        assert!(loop_b_pending);
        loop_b_pending = false;
        s3.on_step(STEP_MODE_VERIFY6_FLUSH_DUMMY, 0);
        assert_eq!(
            ops,
            vec![
                STEP_LOOP_OP_PASS_A_ONLY,
                STEP_LOOP_OP_INTERLEAVE,
                STEP_LOOP_OP_INTERLEAVE,
                STEP_LOOP_OP_INTERLEAVE,
            ]
        );
        let got: Vec<u32> = (0..plan.len()).map(|_| s3.read_one()).collect();
        assert_eq!(got, vec![0, 1, 2, 3]);
        assert!(!loop_b_pending && s3.stashed_mb.is_none() && s3.unread_replies() == 0);
    }

    // Standalone single output frame (no prior stash, no following frames) stays BOTH (0 flush).
    let mut pending = false;
    let single_mode = next_prefill_frame_mode(STEP_MODE_STANDARD, true, 1536, false, &mut pending);
    assert_eq!(single_mode, STEP_MODE_STANDARD);
    assert!(!pending);

    // Short 17-token final tail continuing a streamed CTX_ONLY sequence still interleaves!
    let mut tail_pending = true;
    let tail_mode =
        next_prefill_frame_mode(STEP_MODE_PREFILL_DSPARK, true, 17, false, &mut tail_pending);
    assert_eq!(
        tail_mode,
        STEP_MODE_PREFILL_DSPARK | STEP_LOOP_OP_INTERLEAVE
    );
    assert!(tail_pending);
}

#[test]
fn looped_recv_planner_eager_prefill_defers_stage2_pass_b_and_keeps_decode_async() -> Result<()> {
    fn tk(o: Option<LoopedForwardRecvTicket>) -> Option<(u64, Option<u64>, i32)> {
        o.map(|t| (t.recv_seq, t.async_gen, t.xfer_tokens))
    }
    let bpt_s1 = 6144 * 2;
    let bpt_s2 = 6144 * 4 + 4 + 2048 * 4;
    let bpt_s3 = 6144 * 6;
    let mut p1 = LoopedRecvPlanner::new(1, bpt_s1, 4096 * bpt_s1);
    let mut p2 = LoopedRecvPlanner::new(2, bpt_s2, 4096 * bpt_s2);
    let mut p3 = LoopedRecvPlanner::new(3, bpt_s3, 4096 * bpt_s3);

    // 1. Eager 4-chunk prefill (`is_graph = false`): PASS_A_ONLY(1024) -> INTERLEAVE(2048) ->
    //    INTERLEAVE(4096) -> INTERLEAVE(512) -> FLUSH_B.
    let (s1_0, _, _) = p1.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 1024, true, false)?;
    let (s2_0, _, _) = p2.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 1024, true, false)?;
    let (s3_0, _, _) = p3.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 1024, true, false)?;
    assert_eq!(tk(s1_0.pass_a), Some((0, Some(0), 1024)));
    assert!(s1_0.pass_b.is_none());
    assert_eq!(tk(s2_0.pass_a), Some((0, Some(0), 1024)));
    assert!(s2_0.pass_b.is_none());
    assert!(s3_0.pass_a.is_none() && s3_0.pass_b.is_none());

    // INTERLEAVE(2048, prev=1024): Stage 2 Pass A is async, Pass B MUST be deferred (None) so
    // no spinning ncclRecv occupies Stage 2 GPU 0 SMs during 200+ ms eager Pass A!
    let (s1_1, _, _) = p1.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 2048, true, false)?;
    let (s2_1, _, _) = p2.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 2048, true, false)?;
    let (s3_1, _, _) = p3.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 2048, true, false)?;
    assert_eq!(tk(s1_1.pass_a), Some((1, Some(1), 2048)));
    assert!(s1_1.pass_b.is_none());
    assert_eq!(tk(s2_1.pass_a), Some((1, Some(1), 2048)));
    assert_eq!(tk(s2_1.pass_b), Some((2, None, 1024)));
    assert_eq!(tk(s3_1.pass_a), Some((0, Some(0), 1024)));
    assert!(s3_1.pass_b.is_none());

    let (s1_2, _, _) = p1.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 4096, true, false)?;
    let (s2_2, _, _) = p2.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 4096, true, false)?;
    let (s3_2, _, _) = p3.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 4096, true, false)?;
    assert_eq!(tk(s1_2.pass_a), Some((2, Some(2), 4096)));
    assert_eq!(tk(s2_2.pass_a), Some((3, Some(2), 4096)));
    assert_eq!(tk(s2_2.pass_b), Some((4, None, 2048)));
    assert_eq!(tk(s3_2.pass_a), Some((1, Some(1), 2048)));

    let (s1_3, _, _) = p1.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 512, true, false)?;
    let (s2_3, _, _) = p2.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 512, true, false)?;
    let (s3_3, _, _) = p3.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 512, true, false)?;
    assert_eq!(tk(s1_3.pass_a), Some((3, Some(3), 512)));
    assert_eq!(tk(s2_3.pass_a), Some((5, Some(3), 512)));
    assert_eq!(tk(s2_3.pass_b), Some((6, None, 4096)));
    assert_eq!(tk(s3_3.pass_a), Some((2, Some(2), 4096)));

    let (s1_f, _, _) = p1.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
    let (s2_f, _, _) = p2.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
    let (s3_f, _, _) = p3.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
    assert!(s1_f.pass_a.is_none() && s1_f.pass_b.is_none());
    assert!(s2_f.pass_a.is_none());
    assert_eq!(tk(s2_f.pass_b), Some((7, None, 512)));
    assert_eq!(tk(s3_f.pass_a), Some((3, Some(3), 512)));

    // 2. Single-chunk eager preemptive drain (`PASS_A_ONLY -> FLUSH_B`): Stage 2 FLUSH_B defers
    //    Pass B (`async_gen == None`), preventing cyclic deadlock with Stage 2 Pass A!
    let (s2_pre, _, _) = p2.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 1024, true, false)?;
    let (s2_pre_f, _, _) = p2.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
    assert_eq!(tk(s2_pre.pass_a), Some((8, Some(4), 1024)));
    assert_eq!(tk(s2_pre_f.pass_b), Some((9, None, 1024)));

    // 3. Captured CUDA-Graph decode (`is_graph = true`) still uses async ring slots for Stage 2
    //    Pass B in BOTH INTERLEAVE and FLUSH_B (zero decode regression!).
    let (d2_0, _, _) = p2.plan_tickets(STEP_LOOP_OP_PASS_A_ONLY, 6, true, true)?;
    let (d2_1, _, _) = p2.plan_tickets(STEP_LOOP_OP_INTERLEAVE, 12, true, true)?;
    let (d2_f, _, _) = p2.plan_tickets(STEP_LOOP_OP_FLUSH_B, 0, false, false)?;
    assert_eq!(tk(d2_0.pass_a), Some((10, Some(5), 6)));
    assert_eq!(tk(d2_1.pass_a), Some((11, Some(6), 12)));
    assert_eq!(tk(d2_1.pass_b), Some((12, Some(7), 6)));
    assert_eq!(tk(d2_f.pass_b), Some((13, Some(8), 12)));
    Ok(())
}

#[test]
fn prefill_slot_reuse_conflict_detects_reset_and_restore_without_false_positives() {
    let base = |reset: Vec<i32>, restore: Vec<(i32, i32)>| {
        let mut step = make_test_step(
            false,
            vec![0],
            reset,
            vec![0, 1],
            vec![2],
            vec![0, 2],
            vec![0],
            1,
            Vec::new(),
        );
        step.restore_state_copies = restore;
        step
    };

    // Empty in-flight set never conflicts.
    assert!(!prefill_step_conflicts_with_in_flight(
        &base(vec![0], vec![(64, 0)]),
        &[]
    ));

    // Same-sequence continuation chunk (`reset == []`, `restore == []`) never conflicts.
    assert!(!prefill_step_conflicts_with_in_flight(
        &base(Vec::new(), Vec::new()),
        &[0, 1]
    ));

    // Disjoint concurrent new sequence (reset or prefix-hit restore on slot 2/3) never conflicts.
    assert!(!prefill_step_conflicts_with_in_flight(
        &base(vec![2], vec![(64, 3)]),
        &[0, 1]
    ));

    // Reused slot in `reset_state_slots` MUST flush & drain before Pass A runs.
    assert!(prefill_step_conflicts_with_in_flight(
        &base(vec![1], Vec::new()),
        &[0, 1]
    ));

    // Reused slot in `restore_state_copies` (`dst`) MUST flush & drain before Pass A runs.
    assert!(prefill_step_conflicts_with_in_flight(
        &base(Vec::new(), vec![(64, 0)]),
        &[0, 1]
    ));
}

#[test]
fn cold_prime_ramp_4k_plus_68_interleaves_and_drains_cleanly() {
    let interleave = prefill_interleave_enabled(true, 4);
    let max_in_flight = prefill_max_in_flight(true, 4);
    assert!(interleave);

    // Cold-start 4096 non-output step triggers balanced 4x1024 prime ramp.
    assert!(prefill_should_split_balanced(
        true, 1, 4096, false, 0, false
    ));
    assert!(prefill_should_split_balanced(
        true, 1, 2048, false, 0, false
    ));
    // Middle steady-state 4096 chunks, <2048 chunks, and multi-seq batches stay intact.
    assert!(!prefill_should_split_balanced(
        true, 1, 4096, false, 4, true
    ));
    assert!(!prefill_should_split_balanced(
        true, 1, 4096, false, 0, true
    ));
    assert!(!prefill_should_split_balanced(true, 1, 68, true, 4, true));
    assert!(!prefill_should_split_balanced(
        true, 2, 4096, false, 0, false
    ));
    assert!(!prefill_should_split_balanced(true, 2, 4096, true, 4, true));

    // Step 1: 4096 non-output cold prime ramp -> [1024, 1024, 1024, 1024].
    let plan = plan_prefill_sub_chunks(&[0, 4096], false, true, 4, 4096);
    let lens: Vec<usize> = plan.iter().map(|c| c.range.len()).collect();
    assert_eq!(lens, vec![1024, 1024, 1024, 1024]);
    assert!(plan[0].is_seq_first && !plan[0].is_seq_last && !plan[0].emits_output);
    assert!(!plan[3].is_seq_first && plan[3].is_seq_last && !plan[3].emits_output);

    let mut loop_b_pending = false;
    let mut s3 = Stage3ReplySim::new();
    let mut wire_ops = Vec::new();
    let mut next_mb = 0u32;

    let mut pending: VecDeque<Option<usize>> = VecDeque::new();
    for item in &plan {
        assert!(pending.len() < max_in_flight);
        let mode = next_prefill_frame_mode(
            STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
            interleave,
            item.range.len(),
            true,
            &mut loop_b_pending,
        );
        assert_eq!(
            mode & STEP_MODE_BASE_MASK,
            STEP_MODE_PREFILL_DSPARK_CTX_ONLY
        );
        wire_ops.push(mode & STEP_LOOP_OP_MASK);
        s3.on_step(mode, next_mb);
        next_mb += 1;
        pending.push_back(None);
    }
    let mut in_flight_replies = pending.len();
    assert_eq!(in_flight_replies, 4);
    assert!(loop_b_pending);
    assert_eq!(s3.unread_replies(), 3);
    assert_eq!(s3.stashed_mb, Some(3));
    assert_eq!(
        wire_ops,
        vec![
            STEP_LOOP_OP_PASS_A_ONLY,
            STEP_LOOP_OP_INTERLEAVE,
            STEP_LOOP_OP_INTERLEAVE,
            STEP_LOOP_OP_INTERLEAVE,
        ]
    );

    // Step 2: 68-token final output step stays whole (INTERLEAVE -> FLUSH_B) and drains all 5.
    assert!(!prefill_should_split_balanced(
        true,
        1,
        68,
        true,
        in_flight_replies,
        loop_b_pending
    ));
    let tail_mode = next_prefill_frame_mode(
        STEP_MODE_PREFILL_DSPARK,
        interleave,
        68,
        false,
        &mut loop_b_pending,
    );
    assert_eq!(
        tail_mode,
        STEP_MODE_PREFILL_DSPARK | STEP_LOOP_OP_INTERLEAVE
    );
    assert!(loop_b_pending);
    s3.on_step(tail_mode, next_mb);
    next_mb += 1;
    assert_eq!(next_mb, 5);

    loop_b_pending = false;
    s3.on_step(STEP_MODE_VERIFY6_FLUSH_DUMMY, 0);

    let mut read_ids = Vec::new();
    while in_flight_replies > 0 {
        read_ids.push(s3.read_one());
        in_flight_replies -= 1;
    }
    read_ids.push(s3.read_one());

    assert!(!loop_b_pending);
    assert!(s3.stashed_mb.is_none());
    assert_eq!(s3.unread_replies(), 0);
    assert_eq!(read_ids, vec![0, 1, 2, 3, 4]);
}

#[test]
fn continuation_large_final_chunk_tail_drain_seeds_pending_without_bubble() {
    let interleave = prefill_interleave_enabled(true, 4);
    let max_in_flight = prefill_max_in_flight(true, 4);

    // Exercise prior in-flight depths 1, 4, and 6 (max_in_flight backpressure boundary) with
    // exact 4096, 2943 (120K remainder), and 2048 final output chunks.
    for (prior_in_flight, final_tokens, exp_lens) in [
        (4usize, 4096usize, vec![1024usize, 1024, 1024, 1024]),
        (6, 2943, vec![736, 736, 736, 735]),
        (1, 2048, vec![512, 512, 512, 512]),
    ] {
        let mut loop_b_pending = false;
        let mut s3 = Stage3ReplySim::new();
        let mut next_mb = 0u32;

        // Prime `prior_in_flight` in-flight CTX_ONLY chunks (leaving `loop_b_pending == true`).
        for _ in 0..prior_in_flight {
            let mode = next_prefill_frame_mode(
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
                interleave,
                4096,
                true,
                &mut loop_b_pending,
            );
            s3.on_step(mode, next_mb);
            next_mb += 1;
        }
        assert!(loop_b_pending);
        assert_eq!(s3.unread_replies(), prior_in_flight - 1);

        // Final large output chunk splits into 4 balanced sub-chunks without premature drain.
        assert!(prefill_should_split_balanced(
            interleave,
            1,
            final_tokens,
            true,
            prior_in_flight,
            loop_b_pending
        ));
        let plan = plan_prefill_sub_chunks(&[0, final_tokens as i32], true, true, 4, 4096);
        let lens: Vec<usize> = plan.iter().map(|c| c.range.len()).collect();
        assert_eq!(lens, exp_lens);

        // Seed `pending` with `prior_in_flight` `None` entries (mirrors `run_pipelined_prefill`).
        let mut pending: VecDeque<Option<usize>> =
            VecDeque::with_capacity(prior_in_flight + max_in_flight);
        for _ in 0..prior_in_flight {
            pending.push_back(None);
        }

        let mut tail_ops = Vec::new();
        let mut read_ids = Vec::new();
        let mut output_mb = None;
        for (c_idx, item) in plan.iter().enumerate() {
            while pending.len() >= max_in_flight {
                let expected = pending.pop_front().expect("pending underflow");
                let id = s3.read_one();
                read_ids.push(id);
                if expected.is_some() {
                    output_mb = Some(id);
                }
            }
            let base = if item.emits_output {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            };
            let has_more = c_idx + 1 < plan.len();
            let mode = next_prefill_frame_mode(
                base,
                interleave,
                item.range.len(),
                has_more,
                &mut loop_b_pending,
            );
            tail_ops.push(mode & STEP_LOOP_OP_MASK);
            s3.on_step(mode, next_mb);
            next_mb += 1;
            pending.push_back(item.emits_output.then_some(item.seq_idx));
        }

        // Single FLUSH_B only after all 4 interleaved tail sub-chunks have been dispatched.
        assert!(loop_b_pending);
        loop_b_pending = false;
        s3.on_step(STEP_MODE_VERIFY6_FLUSH_DUMMY, 0);

        while let Some(expected) = pending.pop_front() {
            let id = s3.read_one();
            read_ids.push(id);
            if expected.is_some() {
                assert!(output_mb.is_none(), "expected exactly one output reply");
                output_mb = Some(id);
            }
        }

        let total_frames = (prior_in_flight + plan.len()) as u32;
        assert_eq!(tail_ops, vec![STEP_LOOP_OP_INTERLEAVE; 4]);
        assert_eq!(read_ids, (0..total_frames).collect::<Vec<_>>());
        assert_eq!(output_mb, Some(total_frames - 1));
        assert!(!loop_b_pending && s3.stashed_mb.is_none() && s3.unread_replies() == 0);
    }
}

#[test]
fn split_sub_step_metadata_preserves_prefix_state_and_penalties() {
    // 1. Cold prime ramp Step 1 (0..4096, !is_output_step): reset/restore on c0 only, save on c3.
    let mut step1 = make_test_step(
        false,
        vec![2],
        vec![2],
        (0..4096).collect(),
        vec![4096],
        vec![0, 4096],
        (0..64).collect(),
        64,
        Vec::new(),
    );
    step1.input.logit_token_indices.clear();
    step1.restore_state_copies = vec![(64, 2)];
    step1.save_state_copies = vec![(2, 65)];

    let plan1 = plan_prefill_sub_chunks(&step1.input.query_start_loc, false, true, 4, 4096);
    assert_eq!(plan1.len(), 4);
    for (idx, item) in plan1.iter().enumerate() {
        let sub = build_prefill_sub_step(&step1, item, 64, idx == 0);
        assert_eq!(sub.input.num_tokens, 1024);
        assert_eq!(sub.input.seq_lens, vec![((idx + 1) * 1024) as i32]);
        assert_eq!(sub.input.positions[0], (idx * 1024) as i32);
        assert!(sub.input.logit_token_indices.is_empty());
        assert_eq!(
            sub.input.reset_state_slots,
            if idx == 0 { vec![2] } else { Vec::new() }
        );
        assert_eq!(
            sub.restore_state_copies,
            if idx == 0 { vec![(64, 2)] } else { Vec::new() }
        );
        assert_eq!(
            sub.save_state_copies,
            if idx == 3 { vec![(2, 65)] } else { Vec::new() }
        );
    }

    // 2. Continuation final output Step N (16384..20480, is_output_step): logits/penalties/save on c3.
    let mut step_tail = make_test_step(
        false,
        vec![2],
        Vec::new(),
        (16384..20480).collect(),
        vec![20480],
        vec![0, 4096],
        (0..320).collect(),
        320,
        Vec::new(),
    );
    step_tail.input.logit_token_indices = vec![4095];
    step_tail.save_state_copies = vec![(2, 70)];
    step_tail.penalty_history_seeds = vec![(2, vec![(99, 3)])];

    let plan_tail = plan_prefill_sub_chunks(&step_tail.input.query_start_loc, true, true, 4, 4096);
    assert_eq!(plan_tail.len(), 4);
    for (idx, item) in plan_tail.iter().enumerate() {
        let sub = build_prefill_sub_step(&step_tail, item, 320, idx == 0);
        assert_eq!(sub.input.num_tokens, 1024);
        assert_eq!(sub.input.seq_lens, vec![16384 + ((idx + 1) * 1024) as i32]);
        assert_eq!(sub.input.positions[0], 16384 + (idx * 1024) as i32);
        assert!(sub.input.reset_state_slots.is_empty());
        assert!(sub.restore_state_copies.is_empty());
        assert_eq!(
            sub.input.logit_token_indices,
            if idx == 3 { vec![1023] } else { Vec::new() }
        );
        assert_eq!(
            sub.save_state_copies,
            if idx == 3 { vec![(2, 70)] } else { Vec::new() }
        );
        assert_eq!(
            sub.penalty_history_seeds,
            if idx == 3 {
                vec![(2, vec![(99, 3)])]
            } else {
                Vec::new()
            }
        );
    }
}

#[test]
fn non_looped_pp4_standalone_balanced_and_streamed_whole() {
    use PrefillSplitPolicy::{Balanced, Whole};

    let interleave = prefill_interleave_enabled(false, 4);
    assert!(!interleave);
    assert_eq!(prefill_max_in_flight(false, 4), 5);
    let plan_pol = |len: usize, is_out: bool, pol: PrefillSplitPolicy| {
        plan_prefill_sub_chunks_with_policy(&[0, len as i32], is_out, pol, 4, 4096)
    };
    let lens_of = |p: &[super::super::prefill_pipe::PrefillSubChunk]| -> Vec<usize> {
        p.iter().map(|c| c.range.len()).collect()
    };

    // 1. Standalone short output step (e.g. 4K/3264 tok) keeps balanced 4-way split (+62% 4K).
    assert!(prefill_should_split_balanced(
        false, 1, 4096, true, 0, false
    ));
    assert_eq!(
        prefill_split_policy(false, 4, 1, 3264, true, 0, false),
        Balanced
    );
    assert_eq!(
        prefill_split_policy(false, 1, 1, 4096, true, 0, false),
        Whole
    );
    let bal = plan_pol(3264, true, Balanced);
    assert_eq!(lens_of(&bal), vec![816, 816, 816, 816]);

    // 2. Multi-chunk cold first chunk stays Whole (avoids Flow-Shop +2*a ramp overhead).
    for seq_len in [4096usize, 2560] {
        let pol = prefill_split_policy(false, 4, 1, seq_len, false, 0, false);
        assert_eq!(pol, Whole, "seq_len={seq_len}");
        let plan = plan_pol(seq_len, false, pol);
        assert_eq!(lens_of(&plan), vec![seq_len]);
        assert!(plan[0].is_seq_first && plan[0].is_seq_last && !plan[0].emits_output);
    }

    // 3. Steady-state middle chunk (in_flight > 0) and multi-seq stay Whole ([4096]).
    assert_eq!(
        prefill_split_policy(false, 4, 1, 4096, false, 3, false),
        Whole
    );
    assert_eq!(
        prefill_split_policy(false, 4, 2, 4096, false, 0, false),
        Whole
    );
    let mid = plan_pol(4096, false, Whole);
    assert_eq!(lens_of(&mid), vec![4096]);
    assert!(mid[0].is_seq_first && mid[0].is_seq_last && !mid[0].emits_output);

    // 4. Continuation final tails stay Whole (avoids Flow-Shop +2*a reverse-drain overhead).
    for seq_len in [4096usize, 3200, 2000, 800] {
        let pol = prefill_split_policy(false, 4, 1, seq_len, true, 3, false);
        assert_eq!(pol, Whole, "seq_len={seq_len}");
        let plan = plan_pol(seq_len, true, pol);
        assert_eq!(lens_of(&plan), vec![seq_len]);
        let mut loop_b_pending = false;
        let item = &plan[0];
        assert!(item.is_seq_first && item.is_seq_last && item.emits_output);
        let mode = next_prefill_frame_mode(
            STEP_MODE_PREFILL_DSPARK,
            interleave,
            item.range.len(),
            false,
            &mut loop_b_pending,
        );
        assert_eq!(mode & STEP_LOOP_OP_MASK, STEP_LOOP_OP_BOTH);
        assert!(!loop_b_pending);
    }
}
