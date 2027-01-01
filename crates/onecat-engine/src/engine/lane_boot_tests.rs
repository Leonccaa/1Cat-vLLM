// SPDX-License-Identifier: Apache-2.0
// Unit tests for `CapturedGraphTracker` and `MainStreamDirty` in `lane_boot.rs`.

use super::*;
use onecat_models::{MtpRoundInput, StepInput};

fn dummy_step(num_seqs: i32, is_pure_decode: bool) -> ScheduledWork {
    ScheduledWork::Standard(crate::scheduler::ScheduledStep {
        input: StepInput {
            token_ids: vec![1; num_seqs as usize],
            positions: vec![1; num_seqs as usize],
            slot_mapping: vec![0; num_seqs as usize],
            block_table: vec![0; num_seqs as usize],
            max_blocks_per_seq: 1,
            seq_lens: vec![2; num_seqs as usize],
            query_start_loc: (0..=num_seqs).collect(),
            state_slots: vec![0; num_seqs as usize],
            reset_state_slots: Vec::new(),
            logit_token_indices: (0..num_seqs).collect(),
            num_seqs,
            num_tokens: num_seqs,
            max_q_len: 1,
            max_kv_len: 16,
            is_pure_decode,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        },
        next_tokens: Vec::new(),
        seqs: Vec::new(),
        restore_gdn_copies: Vec::new(),
        save_gdn_copies: Vec::new(),
        split_saves: Vec::new(),
        pending_gdn_saves: Vec::new(),
        deferred_tail_saves: Vec::new(),
        pinned_restore_hashes: Vec::new(),
        released_gdn_slots: Vec::new(),
        tail_saves: Vec::new(),
        hicache_evict_ops: Vec::new(),
        hicache_prefetch_ops: Vec::new(),
        state_l2_demote_ops: Vec::new(),
        state_l2_promote_ops: Vec::new(),
        ngram_prefix_seeds: Vec::new(),
        penalty_csr: None,
    })
}

fn dummy_mtp(num_seqs: i32, mtp_steps: i32) -> ScheduledWork {
    ScheduledWork::MtpRound(crate::scheduler::ScheduledMtpRound {
        round: MtpRoundInput {
            num_seqs,
            mtp_steps,
            last_accepted_tokens: vec![1; num_seqs as usize],
            base_kv_lens: vec![16; num_seqs as usize],
            verify_slot_mapping: vec![0; (num_seqs * (mtp_steps + 1)) as usize],
            block_table: vec![0; num_seqs as usize],
            max_blocks_per_seq: 1,
            max_kv_len: 32,
            state_slots: vec![0; num_seqs as usize],
            out_state_slots: vec![0; (num_seqs * (mtp_steps + 1)) as usize],
            mtp_seq_slots: vec![0; num_seqs as usize],
            materialize_logits: false,
            rope_pos_deltas: Vec::new(),
            draft_sampling: Vec::new(),
            plain: false,
        },
        seq_ids: vec![1; num_seqs as usize],
        sampling: Vec::new(),
        penalty_csr: None,
        token_masks: Vec::new(),
        all_pure_greedy: true,
        seeds: Vec::new(),
        has_stop_strings: false,
        old_gdn_slots: Vec::new(),
        released_gdn_slots: Vec::new(),
        tail_saves: Vec::new(),
        hicache_evict_ops: Vec::new(),
        hicache_prefetch_ops: Vec::new(),
        state_l2_demote_ops: Vec::new(),
        state_l2_promote_ops: Vec::new(),
    })
}

#[test]
fn captured_graph_tracker_guards_only_first_capture_of_a_bucket_boot_leaves_out() {
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen4Moe);
    let buckets = [1, 2, 4, 8, 16];
    // Boot captures 1, 2 and 4; these and prefill steps never trigger a lazy-capture lane drain.
    assert!(!tracker.needs_lazy_capture(&dummy_step(4, true), &buckets, &buckets, 128));
    assert!(!tracker.needs_lazy_capture(&dummy_step(8, false), &buckets, &buckets, 128));
    assert!(!tracker.needs_lazy_capture(&dummy_mtp(4, 7), &buckets, &buckets, 128));
    // First dispatch of bucket 8 triggers once, then subsequent dispatches skip drain.
    assert!(tracker.needs_lazy_capture(&dummy_step(8, true), &buckets, &buckets, 128));
    assert!(!tracker.needs_lazy_capture(&dummy_step(8, true), &buckets, &buckets, 128));
    assert!(tracker.needs_lazy_capture(&dummy_mtp(8, 7), &buckets, &buckets, 128));
    assert!(!tracker.needs_lazy_capture(&dummy_mtp(8, 7), &buckets, &buckets, 128));
    // Reset after Sleep/Wake re-arms lazy capture guard.
    tracker.reset();
    assert!(tracker.needs_lazy_capture(&dummy_mtp(8, 7), &buckets, &buckets, 128));
}

#[test]
fn a_bucket_of_three_is_captured_at_first_use_and_drains_the_lane() {
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen4Moe);
    let buckets = [1, 2, 3, 4];
    assert!(tracker.needs_lazy_capture(&dummy_mtp(3, 7), &buckets, &buckets, 128));
    assert!(!tracker.needs_lazy_capture(&dummy_mtp(3, 7), &buckets, &buckets, 128));
    assert!(tracker.needs_lazy_capture(&dummy_step(3, true), &buckets, &buckets, 128));
    assert!(!tracker.needs_lazy_capture(&dummy_step(3, true), &buckets, &buckets, 128));
}

#[test]
fn a_step_its_rope_offsets_keep_off_the_graph_is_not_the_first_use() {
    let buckets = [1, 2, 4, 8];
    let mut with_offsets = dummy_step(8, true);
    if let ScheduledWork::Standard(s) = &mut with_offsets {
        s.input.rope_pos_deltas = vec![3; 8];
    }
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen4Moe);
    assert!(!tracker.needs_lazy_capture(&with_offsets, &buckets, &buckets, 128));
    assert!(tracker.needs_lazy_capture(&dummy_step(8, true), &buckets, &buckets, 128));
    // A family whose graph takes rope offsets records at that step.
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen35Dense);
    assert!(tracker.needs_lazy_capture(&with_offsets, &buckets, &buckets, 128));
}

#[test]
fn needs_exclusive_primary_guards_vision_and_lora_steps() {
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen4Moe);
    let buckets = [1, 2, 4, 8];
    let mut vision_step = dummy_step(1, false);
    if let ScheduledWork::Standard(ref mut s) = vision_step {
        let img = std::sync::Arc::new(onecat_vision::RgbImage::solid(28, 28, [1, 2, 3]).unwrap());
        s.input.vision_inputs.push(onecat_models::VisionStepInput {
            image: img,
            video_frames: Vec::new(),
            content_hash: 1,
            grid_thw: Some([1, 2, 2]),
            step_token_positions: vec![0],
            precomputed_embeds_fp16: None,
        });
    }
    assert!(tracker.needs_exclusive_primary(&vision_step, &buckets, &buckets, 128));

    let mut lora_step = dummy_step(1, true);
    if let ScheduledWork::Standard(ref mut s) = lora_step {
        s.input.lora_adapter_ids.push(0);
    }
    assert!(tracker.needs_exclusive_primary(&lora_step, &buckets, &buckets, 128));

    let plain_decode = dummy_step(2, true);
    assert!(!tracker.needs_exclusive_primary(&plain_decode, &buckets, &buckets, 128));
}

#[test]
fn main_stream_dirty_drains_restricted_only_before_full_tier() {
    let mut dirty = MainStreamDirty::default();
    assert!(!dirty.needs_drain(PrefillLaneTier::Restricted));
    assert!(!dirty.needs_drain(PrefillLaneTier::Full));

    // DualDisjoint: no sync before Restricted (48 SMs), drain before Full (80 SMs).
    dirty.mark(false);
    assert!(!dirty.needs_drain(PrefillLaneTier::Restricted));
    assert!(dirty.needs_drain(PrefillLaneTier::Full));

    // MainOnly (primary 80 SMs) must drain before both Restricted and Full tiers.
    dirty.mark(true);
    assert!(dirty.needs_drain(PrefillLaneTier::Restricted));
    assert!(dirty.needs_drain(PrefillLaneTier::Full));
    assert!(!dirty.restricted);

    dirty.clear();
    assert!(!dirty.needs_drain(PrefillLaneTier::Full));
}

fn dummy_evict_op() -> onecat_kv::HiCacheEvictOp {
    onecat_kv::HiCacheEvictOp {
        block_hash: 42,
        l1_block_id: 0,
        l2_slot_id: 0,
        gdn_snapshot_slot: None,
        src_state_slab_slot: None,
    }
}

#[test]
fn needs_exclusive_primary_guards_vision_reclaim_once_after_vision_prefill() {
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen4Moe);
    let buckets = [1, 2, 4, 8];
    let mut vision_step = dummy_step(1, false);
    if let ScheduledWork::Standard(ref mut s) = vision_step {
        let img = std::sync::Arc::new(onecat_vision::RgbImage::solid(28, 28, [1, 2, 3]).unwrap());
        s.input.vision_inputs.push(onecat_models::VisionStepInput {
            image: img,
            video_frames: Vec::new(),
            content_hash: 1,
            grid_thw: Some([1, 2, 2]),
            step_token_positions: vec![0],
            precomputed_embeds_fp16: None,
        });
    }
    assert!(tracker.needs_exclusive_primary(&vision_step, &buckets, &buckets, 128));
    // Pure decode does not release VisionWorkspace, so it stays non-exclusive and armed.
    assert!(!tracker.needs_exclusive_primary(&dummy_step(1, true), &buckets, &buckets, 128));
    // First text prefill after vision drains the lane once and disarms.
    assert!(tracker.needs_exclusive_primary(&dummy_step(1, false), &buckets, &buckets, 128));
    assert!(!tracker.needs_exclusive_primary(&dummy_step(1, false), &buckets, &buckets, 128));

    // Reset (e.g., KV overflow graph-key flip) preserves the follow-up vision reclaim guard
    // because GPU VisionWorkspace scratch remains allocated across graph resets.
    assert!(tracker.needs_exclusive_primary(&vision_step, &buckets, &buckets, 128));
    tracker.reset();
    assert!(tracker.needs_exclusive_primary(&dummy_step(1, false), &buckets, &buckets, 128));
    assert!(!tracker.needs_exclusive_primary(&dummy_step(1, false), &buckets, &buckets, 128));
}

#[test]
fn arm_vision_scratch_guards_next_text_prefill_and_survives_reset() {
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen4Moe);
    let buckets = [1, 2, 4, 8];

    // Before arming, a plain text prefill does not require exclusive primary.
    assert!(!tracker.needs_exclusive_primary(&dummy_step(1, false), &buckets, &buckets, 128));

    // Idle WarmVisionCache arms the guard; graph reset must preserve it.
    tracker.arm_vision_scratch();
    tracker.reset();
    // Pure decode does not consume the guard.
    assert!(!tracker.needs_exclusive_primary(&dummy_step(1, true), &buckets, &buckets, 128));
    // First text prefill drains the lane once and disarms.
    assert!(tracker.needs_exclusive_primary(&dummy_step(1, false), &buckets, &buckets, 128));
    assert!(!tracker.needs_exclusive_primary(&dummy_step(1, false), &buckets, &buckets, 128));
}

#[test]
fn needs_exclusive_primary_guards_hicache_evict_ops_on_standard_and_mtp() {
    let mut tracker = CapturedGraphTracker::new(ModelFamily::Qwen4Moe);
    let buckets = [1, 2, 4, 8];

    let mut std_evict = dummy_step(1, true);
    if let ScheduledWork::Standard(ref mut s) = std_evict {
        s.hicache_evict_ops.push(dummy_evict_op());
    }
    assert!(tracker.needs_exclusive_primary(&std_evict, &buckets, &buckets, 128));
    assert!(!tracker.needs_exclusive_primary(&dummy_step(1, true), &buckets, &buckets, 128));

    let mut mtp_evict = dummy_mtp(1, 3);
    if let ScheduledWork::MtpRound(ref mut m) = mtp_evict {
        m.hicache_evict_ops.push(dummy_evict_op());
    }
    assert!(tracker.needs_exclusive_primary(&mtp_evict, &buckets, &buckets, 128));
    assert!(!tracker.needs_exclusive_primary(&dummy_mtp(1, 3), &buckets, &buckets, 128));
}
