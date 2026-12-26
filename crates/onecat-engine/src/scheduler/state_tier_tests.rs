// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Unit tests for Premix L1/L2 decoupled prefix-state tiering & tail-save pin safety.

use anyhow::Result;
use onecat_kv::{PagedKvPool, StateL2DemoteOp, StateL2PromoteOp};

use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::tokenizer::TokenizerDecode;

use super::{ContinuousScheduler, ScheduledWork};

struct TestTok;
impl TokenizerDecode for TestTok {
    fn decode_ids(&self, ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
        Ok(ids.iter().map(|id| format!("t{id}")).collect())
    }
    fn id_to_token_str(&self, id: u32) -> Option<String> {
        Some(format!("t{id}"))
    }
}

fn make_req(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
) -> (
    GenerateRequest,
    tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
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
        },
        rx,
    )
}

fn run_to_completion(
    sched: &mut ContinuousScheduler,
    tok: &TestTok,
    demotes: &mut Vec<StateL2DemoteOp>,
    promotes: &mut Vec<StateL2PromoteOp>,
) {
    let mut guard = 0usize;
    while let Some(work) = sched.schedule_next() {
        guard += 1;
        assert!(guard < 200, "scheduler loop did not terminate");
        let ScheduledWork::Standard(step) = work else {
            panic!("expected Standard step");
        };
        demotes.extend_from_slice(&step.state_l2_demote_ops);
        promotes.extend_from_slice(&step.state_l2_promote_ops);
        let tokens = vec![99i32; step.seqs.len()];
        sched.commit_step(&step, &tokens, tok);
    }
}

#[test]
fn premix_l1_to_l2_demotion_preserves_l1_kv_and_promotes_with_zero_unit_evictions() {
    let tok = TestTok;
    // Ample GPU KV (128 blocks x 4 tokens = 512 tokens), tiny GPU L1 state pool (2 slots),
    // and bounded Premix L2 CPU state pool (8 slots).
    let kv = PagedKvPool::new(128, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(9, 2)
        .with_l2_state_cache(8);

    let p1: Vec<i32> = (100..112).collect();
    let p2: Vec<i32> = (200..212).collect();
    let p3: Vec<i32> = (300..312).collect();

    let mut demotes = Vec::new();
    let mut promotes = Vec::new();

    // Run 3 distinct 12-token prompts through a 2-slot L1 pool -> forces p1 state to demote to L2
    // while keeping ALL of p1's GPU KV blocks warm in UnifiedRadixCache!
    let mut rxs = Vec::new();
    for (id, p) in [(1, p1.clone()), (2, p2.clone()), (3, p3.clone())] {
        let (req, rx) = make_req(id, p, 1);
        rxs.push(rx);
        sched.enqueue(req);
        run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    }

    assert!(
        !demotes.is_empty(),
        "overflowing 2-slot L1 with 3 prompts must emit at least one L1->L2 state demotion"
    );
    assert_eq!(
        sched.unit_eviction_stats().unit_evictions,
        0,
        "Premix L2 demotion MUST NOT trigger FlashStates KV Unit Eviction"
    );
    assert!(
        sched.l2_state_metrics().used >= 1,
        "demoted p1 state must remain resident in L2"
    );

    // Re-submit p1: its GPU KV blocks are still warm in L1, so Premix promotes ONLY its state
    // back from L2 -> L1 (`StateL2PromoteOp`), achieving a full prefix hit with 0 KV recompute!
    let hits_before = sched.prefix_cache_hit_tokens();
    let promotes_before = promotes.len();
    let (req4, rx4) = make_req(4, p1, 1);
    rxs.push(rx4);
    sched.enqueue(req4);
    run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);

    assert!(
        promotes.len() > promotes_before,
        "re-submitting p1 must emit an L2->L1 state promotion"
    );
    assert!(
        sched.prefix_cache_hit_tokens() > hits_before,
        "p1 must achieve a prefix cache hit after Premix L2 state promotion"
    );
    assert_eq!(
        sched.unit_eviction_stats().unit_evictions,
        0,
        "promoting p1 must demote victim to L2 without any KV Unit Eviction"
    );
    assert!(sched.l2_state_metrics().hits >= 1);

    // Re-submit p2 (whose state was demoted to L2 when p1 promoted) to verify zero-copy mirror
    // re-demotion when p1 is evicted back to L2 (p1 is still mirrored in L2!).
    let zc_before = sched.l2_state_metrics().zero_copy_demotes;
    let (req5, rx5) = make_req(5, p2, 1);
    rxs.push(rx5);
    sched.enqueue(req5);
    run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    let (req6, rx6) = make_req(6, p3, 1);
    rxs.push(rx6);
    sched.enqueue(req6);
    run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    drop(rxs);
    assert!(
        sched.l2_state_metrics().zero_copy_demotes > zc_before,
        "re-demoting a still-mirrored L1/L2 state must use zero-copy demotion"
    );
}

/// A conversation whose state left the GPU first and whose KV blocks followed later has one half in
/// each host tier (`L2StateCache` and HiCache). Its next turn must find both.
#[test]
fn a_prefix_with_its_state_in_one_host_tier_and_its_kv_in_the_other_is_found_again() {
    let tok = TestTok;
    let bpb = 4096usize;
    // 12 KV blocks of 4 tokens and 2 state slots on the GPU, ample room for both on the host.
    let kv = PagedKvPool::new(12, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(9, 2)
        .with_hicache(64 * bpb, bpb)
        .with_l2_state_cache(8);

    let mut rxs = Vec::new();
    let mut run = |sched: &mut ContinuousScheduler, id: u64, prompt: Vec<i32>| {
        let (req, rx) = make_req(id, prompt, 1);
        rxs.push(rx);
        sched.enqueue(req);
        let (mut demotes, mut promotes, mut fetched) = (Vec::new(), Vec::new(), Vec::new());
        while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            demotes.extend_from_slice(&step.state_l2_demote_ops);
            promotes.extend_from_slice(&step.state_l2_promote_ops);
            fetched.extend_from_slice(&step.hicache_prefetch_ops);
            let tokens = vec![99i32; step.seqs.len()];
            sched.commit_step(&step, &tokens, &tok);
        }
        (demotes, promotes, fetched)
    };

    let p1: Vec<i32> = (100..113).collect();
    run(&mut sched, 1, p1.clone());
    // Other prompts take p1's state slot first and then its KV blocks.
    let mut state_left = false;
    for (id, first) in [(2, 200), (3, 300), (4, 400), (5, 500)] {
        let (demotes, _, _) = run(&mut sched, id, (first..first + 13).collect());
        state_left |= !demotes.is_empty();
    }
    assert!(
        state_left,
        "p1's state must have moved to the host state tier"
    );
    assert!(
        sched.l2_cached_blocks() >= 3,
        "p1's KV blocks must have moved to HiCache"
    );

    let hit_before = sched.prefix_cache_hit_tokens();
    let (_, promotes, fetched) = run(&mut sched, 6, p1);
    assert_eq!(sched.prefix_cache_hit_tokens() - hit_before, 12);
    assert_eq!(
        fetched.len(),
        3,
        "all three KV blocks come back from HiCache"
    );
    assert!(fetched.iter().all(|op| op.dst_gdn_snapshot_slot.is_none()));
    assert_eq!(
        promotes.len(),
        1,
        "the state comes back from the host state tier"
    );
    assert_eq!(promotes[0].block_hash, fetched[2].block_hash);
}

#[test]
fn l2_overflow_triggers_unit_eviction_only_when_l2_is_full_and_protects_promoted_hash() {
    let tok = TestTok;
    let kv = PagedKvPool::new(128, 4, true);
    // Tiny L1 (2 slots) + tiny L2 (2 slots) -> 5 distinct prompts must overflow BOTH L1 and L2.
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(9, 2)
        .with_l2_state_cache(2);

    let mut demotes = Vec::new();
    let mut promotes = Vec::new();
    let mut rxs = Vec::new();
    for id in 1..=5u64 {
        let base = (id as i32) * 100;
        let prompt: Vec<i32> = (base..base + 12).collect();
        let (req, rx) = make_req(id, prompt, 1);
        rxs.push(rx);
        sched.enqueue(req);
        run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    }

    let l2 = sched.l2_state_metrics();
    assert!(
        l2.evictions >= 1,
        "overflowing 2-slot L1 + 2-slot L2 with 5 prompts must evict from L2"
    );
    assert!(
        sched.unit_eviction_stats().unit_evictions >= 1,
        "evicting from L2 must trigger true FlashStates Unit Eviction"
    );

    // Now re-submit prompt 3 (currently in L2 while L2 is completely full at 2/2).
    // Promoting prompt 3 evicts an L1 slot into the full L2; the `protected_hash` guard must
    // ensure prompt 3 itself is NOT evicted from L2 during its own promotion!
    let p3: Vec<i32> = (300..312).collect();
    let hits_before = sched.prefix_cache_hit_tokens();
    let (req6, rx6) = make_req(6, p3, 1);
    rxs.push(rx6);
    sched.enqueue(req6);
    run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    drop(rxs);
    assert!(
        sched.prefix_cache_hit_tokens() > hits_before,
        "prompt 3 must still promote cleanly even when L2 is 100% full"
    );
}

#[test]
fn tail_snapshot_pins_unmaterialized_slot_against_premature_l2_demotion() {
    let tok = TestTok;
    let kv = PagedKvPool::new(128, 4, true);
    // Muse-Glimmer style tail snapshots enabled with tight 2-slot L1 + 4-slot L2.
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(9, 2)
        .with_l2_state_cache(4)
        .with_tail_snapshots(true);

    // Run prompt 1 to completion with 5 generated tokens -> commit_step queues a `tail_save`
    // for the end-of-answer checkpoint into an L1 prefix slot and pins it until the next step.
    let (req1, _rx1) = make_req(1, (10..22).collect(), 5);
    sched.enqueue(req1);
    let mut saw_tail_save = false;
    while let Some(work) = sched.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("expected Standard step");
        };
        if !step.tail_saves.is_empty() {
            saw_tail_save = true;
        }
        sched.commit_step(&step, &vec![42i32; step.seqs.len()], &tok);
    }

    // Immediately enqueue prompts 2 & 3 so the very next step both drains `tail_saves` from
    // prompt 1 AND pressures L1 slots. No `state_l2_demote_ops` in that step may demote a slot
    // that is being written for the FIRST time by the SAME step's `tail_saves`!
    let (req2, _rx2) = make_req(2, (50..62).collect(), 1);
    let (req3, _rx3) = make_req(3, (80..92).collect(), 1);
    sched.enqueue(req2);
    sched.enqueue(req3);
    while let Some(work) = sched.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("expected Standard step");
        };
        if !step.tail_saves.is_empty() {
            saw_tail_save = true;
            // Any demote on a `tail_save` dst MUST be for an OLD entry displaced BEFORE the
            // tail_save was queued; there must never be TWO demotes for the same slot or a
            // newly queued tail_save being evicted before its GPU copy executes.
            assert!(
                step.tail_saves.iter().all(|&(_, dst, _)| {
                    step.state_l2_demote_ops
                        .iter()
                        .filter(|op| op.src_l1_slot == dst as usize)
                        .count()
                        <= 1
                }),
                "unmaterialized tail_save slot must stay pinned until its GPU copy runs"
            );
        }
        sched.commit_step(&step, &vec![42i32; step.seqs.len()], &tok);
    }
    assert!(
        saw_tail_save,
        "tail_snapshots must have produced at least one tail_save"
    );
}

#[test]
fn reasoning_turn_prompt_checkpoint_survives_via_l2_when_turn2_strips_thought_tokens() {
    let tok = TestTok;
    let kv = PagedKvPool::new(128, 4, true);
    // Reasoning models (e.g. Muse-Glimmer / Qwen4 / DeepSeek) emit `<think>...</think>` during
    // Turn 1 answer, then Turn 2's chat template strips `<think>` so Turn 2 branches directly off
    // Turn 1's prompt boundary `P` rather than Turn 1's end-of-answer boundary `P + answer`.
    // Premix L2 must retain `P` across L1 eviction so Turn 2 still promotes `P` with 100% hit!
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(9, 2)
        .with_l2_state_cache(8)
        .with_tail_snapshots(true);

    let mut demotes = Vec::new();
    let mut promotes = Vec::new();
    let mut rxs = Vec::new();

    // Turn 1: prompt P = 10..22 (12 tokens, prompt checkpoint at 8), generates 5 tokens (total 17,
    // end-of-answer tail snapshot at 16).
    let (r1, rx1) = make_req(1, (10..22).collect(), 5);
    rxs.push(rx1);
    sched.enqueue(r1);
    run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);

    // Unrelated prompts evict Turn 1's checkpoints from 2-slot L1 into 8-slot L2.
    for (id, base) in [(2, 100), (3, 200)] {
        let (req, rx) = make_req(id, (base..base + 12).collect(), 1);
        rxs.push(rx);
        sched.enqueue(req);
        run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    }

    // Turn 2: same prompt prefix `10..18` followed by stripped-thinking continuation `500..508`.
    let mut turn2: Vec<i32> = (10..18).collect();
    turn2.extend(500..508);
    let hits_before = sched.prefix_cache_hit_tokens();
    let (r4, rx4) = make_req(4, turn2, 1);
    rxs.push(rx4);
    sched.enqueue(r4);
    run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    drop(rxs);

    assert!(
        sched.prefix_cache_hit_tokens() > hits_before,
        "Turn 2 branching from prompt boundary P must promote P from L2 and hit prefix cache"
    );
    assert_eq!(
        sched.unit_eviction_stats().unit_evictions,
        0,
        "Premix L2 must preserve GPU L1 KV with zero unit evictions"
    );
}

#[test]
fn a_step_never_writes_the_host_slot_one_of_its_promotions_reads() {
    let tok = TestTok;
    // Two GPU state slots, three host ones: p4 and p5 end on the GPU, p1, p2 and p3 on the host.
    let kv = PagedKvPool::new(128, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(9, 2)
        .with_l2_state_cache(3);
    let prompt = |n: i32| (100 * n..100 * n + 12).collect::<Vec<i32>>();
    let (mut demotes, mut promotes, mut rxs) = (Vec::new(), Vec::new(), Vec::new());
    for n in 1..=5 {
        let (req, rx) = make_req(n as u64, prompt(n), 1);
        rxs.push(rx);
        sched.enqueue(req);
        run_to_completion(&mut sched, &tok, &mut demotes, &mut promotes);
    }
    assert_eq!(sched.l2_state_metrics().used, 3);

    // p1 and p3 come back in one step. A worker runs its demotions before its promotions, so the
    // room made for p3 must not be the slot p1's state is still read from.
    for (id, n) in [(6, 1), (7, 3)] {
        let (req, rx) = make_req(id, prompt(n), 1);
        rxs.push(rx);
        sched.enqueue(req);
    }
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected Standard step");
    };
    assert_eq!(step.state_l2_promote_ops.len(), 2);
    for up in &step.state_l2_promote_ops {
        for down in &step.state_l2_demote_ops {
            assert!(
                down.l2_state_slot != up.l2_state_slot,
                "{down:?} overwrites what {up:?} reads"
            );
        }
    }
}

#[test]
fn prefill_lane_never_drops_checkpoints_when_l1_slots_fill_under_l2_offload() {
    let tok = TestTok;
    let kv = PagedKvPool::new(512, 16, true);
    let lane_plan = onecat_plan::PrefillLanePlan {
        enabled: true,
        min_prompt_tokens: 64,
        restricted_sms: 48,
        full_sms: 80,
        chunk_restricted: 64,
        chunk_full: 64,
        prefer_main_when_idle: false,
        max_concurrent_jobs: 4,
        estimated_vram_reserve_bytes: 0,
        disabled_reason: None,
    };
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 128, 1024, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(17, 2)
        .with_l2_state_cache(8)
        .with_prefill_lane(lane_plan);

    let run_with_lane = |sched: &mut ContinuousScheduler| {
        for _ in 0..64 {
            let _ = sched.try_admit_to_lane();
            if let Some(task) = sched.next_lane_chunk(onecat_plan::PrefillLaneTier::Full) {
                sched.complete_lane_chunk(task.req_id, task.next_computed_tokens);
                continue;
            }
            if let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
                let sampled = vec![7i32; step.seqs.len()];
                sched.commit_step(&step, &sampled, &tok);
                continue;
            }
            if !sched.has_work() && !sched.has_active_lane_jobs() {
                break;
            }
        }
        assert!(!sched.has_work() && !sched.has_active_lane_jobs());
    };

    // Two concurrent long prompts admitted to Lane while 2 L1 slots are free -> both fill L1.
    let p1: Vec<i32> = (1000..1080).collect();
    let p2: Vec<i32> = (2000..2080).collect();
    let (r1, _rx1) = make_req(1, p1.clone(), 1);
    let (r2, _rx2) = make_req(2, p2, 1);
    sched.enqueue(r1);
    sched.enqueue(r2);
    run_with_lane(&mut sched);
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 0);

    // Third long prompt (>= min_prompt_tokens) arrives after L1 is full with L2 active:
    // must route to Main Path (triggering L1->L2 demote) and STILL save its 64-token checkpoint!
    let p3: Vec<i32> = (3000..3080).collect();
    let (r3, _rx3) = make_req(3, p3.clone(), 1);
    sched.enqueue(r3);
    assert_eq!(sched.try_admit_to_lane(), 0);
    run_with_lane(&mut sched);
    assert!(sched.l2_state_metrics().demotes >= 1);

    // Follow-up extending p3 must hit all 64 cached tokens (previously dropped to 0 on Lane!).
    let mut p3_next = p3;
    p3_next.extend(4000..4016);
    let hits_before = sched.prefix_cache_hit_tokens();
    let (r4, mut rx4) = make_req(4, p3_next, 1);
    sched.enqueue(r4);
    run_with_lane(&mut sched);
    let out4 = rx4.try_recv().unwrap();
    assert_eq!(out4.cached_tokens, 64);
    assert_eq!(sched.prefix_cache_hit_tokens() - hits_before, 64);

    // Race case: 1 free L1 slot left, 2 concurrent lane jobs admitted together; the second job
    // must hand off to Main Path before its checkpoint chunk instead of silently dropping it.
    let kv2 = PagedKvPool::new(512, 16, true);
    let lane_plan2 = onecat_plan::PrefillLanePlan {
        enabled: true,
        min_prompt_tokens: 64,
        restricted_sms: 48,
        full_sms: 80,
        chunk_restricted: 64,
        chunk_full: 64,
        prefer_main_when_idle: false,
        max_concurrent_jobs: 4,
        estimated_vram_reserve_bytes: 0,
        disabled_reason: None,
    };
    let mut sched2 = ContinuousScheduler::new(kv2, 16, 4, 128, 1024, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(17, 1)
        .with_l2_state_cache(8)
        .with_prefill_lane(lane_plan2);
    let pa: Vec<i32> = (5000..5080).collect();
    let pb: Vec<i32> = (6000..6080).collect();
    let (ra, _rxa) = make_req(10, pa, 1);
    let (rb, _rxb) = make_req(11, pb.clone(), 1);
    sched2.enqueue(ra);
    sched2.enqueue(rb);
    assert_eq!(sched2.try_admit_to_lane(), 2);
    run_with_lane(&mut sched2);

    let mut pb_next = pb;
    pb_next.extend(7000..7016);
    let (rc, mut rxc) = make_req(12, pb_next, 1);
    sched2.enqueue(rc);
    run_with_lane(&mut sched2);
    let out_c = rxc.try_recv().unwrap();
    assert_eq!(out_c.cached_tokens, 64);
}

#[test]
fn making_room_for_an_attached_restore_keeps_the_whole_candidate() {
    for spill in [false, true] {
        restore_with_full_history(spill);
    }
}

fn restore_with_full_history(spill: bool) {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(3, 1)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let budget = s.kv_pool.stripe_history(1, 4).unwrap();
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    let victim = if spill {
        let x = [17; 16];
        let pool = &mut s.kv_pool;
        pool.register_sequence(2, &x, true).unwrap();
        pool.append_slots(2, x.len()).unwrap();
        pool.commit_prefix_blocks(2, &x);
        let (_, h) = pool.sequence_last_block_hash(2).unwrap();
        assert!(pool.attach_state_anchor(h));
        pool.free_sequence(2);
        h
    } else {
        10
    };
    st.record_demote(victim, 16, 16, false, 1, &[], &[]);
    let prompt: Vec<i32> = (100..133).collect();
    let hashes = s.kv_pool.compute_block_hashes(&prompt);
    let l2 = s.kv_pool.hicache_mut().unwrap();
    // Leaf first: B has its state in stripe 0, A is alone in stripe 1.
    l2.record_evict(9, 0, None, None).unwrap();
    l2.record_evict(hashes[1], 1, Some(2), None).unwrap();
    assert_eq!(
        l2.record_evict(hashes[0], 2, None, None)
            .unwrap()
            .l2_slot_id,
        2
    );
    assert!(l2.touch(9)); // A would be the oldest row on the spilling owner.
    let l1 = s.hybrid_cache.as_mut().unwrap();
    let slot = l1.alloc_checkpoint_slot().unwrap();
    l1.insert_checkpoint(11, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    let result = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(result.cached_tokens, 32);
    assert_eq!(s.pending_hicache_prefetch.len(), 2);
    assert_eq!(
        s.pending_hicache_prefetch[1].dst_gdn_snapshot_slot,
        Some(slot as usize)
    );
}

#[test]
fn restore_keeps_the_resident_parent_during_demotion() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(3, 1)
        .with_hicache(2 * 64, 64)
        .with_l2_state_cache(1);
    let budget = s.kv_pool.stripe_history(1, 3).unwrap();
    let prompt: Vec<i32> = (100..149).collect();
    let hashes = s.kv_pool.compute_block_hashes(&prompt);
    let pool = &mut s.kv_pool;
    let a = &prompt[..16];
    pool.register_sequence(2, a, true).unwrap();
    pool.append_slots(2, a.len()).unwrap();
    pool.commit_prefix_blocks(2, a);
    assert!(pool.attach_state_anchor(hashes[0]));
    pool.free_sequence(2);
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    st.record_demote(hashes[0], 16, 16, false, 0, &[], &[]);
    let l2 = pool.hicache_mut().unwrap();
    l2.record_evict(hashes[1], 1, None, None).unwrap();
    l2.record_evict(hashes[2], 2, Some(2), None).unwrap();
    let l1 = s.hybrid_cache.as_mut().unwrap();
    let slot = l1.alloc_checkpoint_slot().unwrap();
    l1.insert_checkpoint(11, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    let plan = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(plan.cached_tokens, 48);
    assert_eq!(s.pending_hicache_prefetch.len(), 2);
}

#[test]
fn restore_from_attached_snapshot_reestablishes_the_mirror() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 0, 0, vec![999])
        .with_hybrid_prefix_cache(3, 2)
        .with_hicache(2 * 64, 64)
        .with_l2_state_cache(1);
    let budget = s.kv_pool.stripe_history(1, 3).unwrap();
    let p = [44; 17];
    let h = s.kv_pool.compute_block_hashes(&p)[0];
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    st.record_demote(h, 16, 16, false, 0, &[], &[]);
    s.kv_pool
        .hicache_mut()
        .unwrap()
        .record_evict(h, 0, Some(1), None)
        .unwrap();
    let plan = s.register_admitted_prefix(1, &p, &[], 0).unwrap();
    assert_eq!(plan.cached_tokens, 16);
    let st = s.l2_state_cache.as_mut().unwrap();
    assert!(st.get(h).unwrap().mirrored_in_l1);
    let (_, detach) = st.record_demote(99, 16, 16, false, 1, &[], &[]);
    assert!(detach.is_none());
}

#[test]
fn failed_restore_can_still_reuse_the_parent() {
    let kv = PagedKvPool::new(16, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 12, 16, 64, 128, true, 5, 0, vec![999])
        .with_mtp_prefix_next(true)
        .with_hybrid_prefix_cache(16, 2)
        .with_hicache(2 * 64, 64)
        .with_l2_state_cache(1);
    let budget = s.kv_pool.stripe_history(1, 3).unwrap();
    let prompt: Vec<i32> = (100..133).collect();
    let hashes = s.admission_prefix_key(&prompt, &[], 0, 2);
    let a = hashes.as_slice()[0];
    let b = hashes.as_slice()[1];
    let p = &mut s.kv_pool;
    p.register_sequence(20, &[], false).unwrap();
    p.append_slots(20, 16).unwrap();
    p.commit_prefix_keys(20, &[a]);
    assert!(p.attach_state_anchor(a));
    p.free_sequence(20);
    // Eight requests share one first page and hold all eight odd pages.
    for id in 10..18 {
        let tokens = [17; 32];
        p.register_sequence(id, &tokens, true).unwrap();
        p.append_slots(id, if id == 10 { 32 } else { 16 }).unwrap();
        if id == 10 {
            p.commit_prefix_blocks(id, &tokens[..16]);
        }
        assert_eq!(p.block_table(id).unwrap()[1] % 2, 1);
    }
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(budget);
    st.record_demote(b, 32, 32, false, 0, &[], &[]);
    p.hicache_mut()
        .unwrap()
        .record_evict(b, 1, None, None)
        .unwrap();
    let l1 = s.hybrid_cache.as_mut().unwrap();
    for h in [a, 11] {
        let slot = l1.alloc_checkpoint_slot().unwrap();
        l1.insert_checkpoint(h, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    }
    let first = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(first.cached_tokens, 0);
    let next = s
        .register_admitted_prefix(2, &prompt[..17], &[], 0)
        .unwrap();
    assert_eq!(next.cached_tokens, 16);
    assert_eq!(s.pending_hicache_prefetch.len(), 1);
}

#[test]
fn stale_private_state_does_not_cost_a_history_parent() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 5, 0, vec![999])
        .with_mtp_prefix_next(true)
        .with_hybrid_prefix_cache(3, 2)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let prompt: Vec<_> = (100..133).collect();
    let hashes = s.admission_prefix_key(&prompt, &[], 0, 2);
    let [a, b] = hashes.as_slice()[..2] else {
        unreachable!()
    };
    let p = &mut s.kv_pool;
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(p.stripe_history(1, 4).unwrap());
    st.record_demote(9, 16, 16, false, 0, &[], &[]);
    let l = p.hicache_mut().unwrap();
    l.record_evict(9, 0, None, None).unwrap();
    l.record_evict(b, 1, Some(2), None).unwrap();
    l.record_evict(a, 2, None, None).unwrap();
    l.record_evict(10, 0, None, None).unwrap();
    assert!(!l.contains(9));
    p.prepare_private_segment(st, 11, &[], &[]);
    let (op, _) = st.record_demote(11, 16, 16, false, 1, &[], &[]);
    let result = s.register_admitted_prefix(1, &prompt, &[], 0).unwrap();
    assert_eq!(result.cached_tokens, 32);
    assert_eq!(s.pending_hicache_prefetch.len(), 2);
    assert_eq!(op.unwrap().l2_state_slot, 0);
    assert!(s.kv_pool.take_evict_ops().is_empty());
}

#[test]
fn state_only_eviction_uses_pressure_before_dispatch_clears_it() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 5, 0, vec![999])
        .with_hybrid_prefix_cache(3, 2)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let p = &mut s.kv_pool;
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(p.stripe_history(1, 4).unwrap());
    st.record_demote(9, 16, 16, false, 0, &[], &[]);
    st.record_demote(10, 16, 16, false, 1, &[], &[]);
    // A unit eviction displaced hash 10 on the even shard. No radix pops.
    let l = p.hicache_mut().unwrap();
    l.record_evict(10, 0, None, None).unwrap();
    l.record_evict(9, 2, None, None).unwrap();
    assert!(!l.contains(10));
    let ops = s.take_hicache_evict_ops();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].l1_block_id, onecat_kv::hicache::DROP_PRIVATE_SEGMENT);
    assert_eq!(ops[0].l2_slot_id, 1);
    let l = s.kv_pool.hicache_mut().unwrap();
    l.record_evict(11, 4, None, None).unwrap();
    assert!(l.contains(9));
}

#[test]
fn temporary_embed_enters_overflow_without_prefix_history() {
    for hot in [4, 8] {
        let kv = PagedKvPool::new(8, 16, true)
            .with_dcp_size(2)
            .with_l1_hot_blocks(hot);
        let mut s = ContinuousScheduler::new(kv, 2, 16, 128, 128, true, 5, 0, vec![999]);
        let (id, slot, _, blocks, _) = s.alloc_temp_embed_seq(97).unwrap();
        let update = s.kv_pool.embed_kv_updates();
        if hot == 4 {
            let (gens, overflow) = update.unwrap();
            assert!(overflow);
            assert_eq!(gens.len(), blocks.len());
            assert!(s.kv_pool.drain_dirty_generations().is_empty());
        } else {
            assert!(update.is_none());
        }
        s.free_temp_embed_seq(id, slot);
    }
}

#[test]
fn replacing_a_superseded_turn_keeps_another_sessions_only_checkpoint() {
    let kv = PagedKvPool::new(12, 16, true).with_dcp_size(2);
    let mut s = ContinuousScheduler::new(kv, 2, 16, 64, 128, true, 5, 0, vec![999])
        .with_hybrid_prefix_cache(3, 1)
        .with_hicache(4 * 64, 64)
        .with_l2_state_cache(2);
    let p = &mut s.kv_pool;
    let st = s.l2_state_cache.as_mut().unwrap();
    st.share_segments(p.stripe_history(1, 4).unwrap());
    st.record_demote(11, 16, 16, false, 0, &[], &[]);
    st.outdate(11);
    let l = p.hicache_mut().unwrap();
    l.record_evict(10, 0, Some(2), None).unwrap();
    for id in 1..4 {
        l.record_evict(10 + id, id as usize, None, None).unwrap();
    }
    let l1 = s.hybrid_cache.as_mut().unwrap();
    let slot = l1.alloc_checkpoint_slot().unwrap();
    l1.insert_checkpoint(14, 16, onecat_kv::HybridStateKind::GdnSlot(slot));
    l1.alloc_checkpoint_slot().unwrap();
    s.sync_state_unit_evictions(true);
    assert_eq!(s.pending_state_l2_demotes.len(), 1);
    let l = s.kv_pool.hicache().unwrap();
    assert!(l.has_gdn_snapshot(10));
    assert!(!l.has_gdn_snapshot(11));
}
