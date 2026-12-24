// SPDX-License-Identifier: Apache-2.0

use super::{
    ContinuousScheduler, PREFIX_GDN_START, PagedKvPool, dummy_tokenizer, lane_plan, run_hybrid_req,
};
use crate::scheduler::vision_prefix::commit_prefill_prefix_at;

fn scheduler(native_mtp: bool) -> ContinuousScheduler {
    let mut plan = lane_plan();
    plan.min_prompt_tokens = 1;
    plan.prefer_main_when_idle = false;
    ContinuousScheduler::new(
        PagedKvPool::new(128, 16, true).with_dcp_size(2),
        8,
        4,
        256,
        4096,
        true,
        if native_mtp { 5 } else { 0 },
        4,
        vec![63],
    )
    .with_hybrid_prefix_cache(PREFIX_GDN_START, 8)
    .with_mtp_prefix_next(native_mtp)
    .with_prefill_lane(plan)
}

#[test]
fn native_mtp_prefix_main_distinguishes_successors_but_hits_same_prompt() {
    let tok = dummy_tokenizer();
    let a: Vec<i32> = (1..=33).collect();
    let mut b = a.clone();
    b[32] = 34;

    for native_mtp in [false, true] {
        let mut sched = scheduler(native_mtp);
        let cold = run_hybrid_req(&mut sched, 1, a.clone(), false, &tok);
        assert_eq!((cold.cached_tokens, cold.saves), (0, 1));
        let other = run_hybrid_req(&mut sched, 2, b.clone(), false, &tok);
        let again = run_hybrid_req(&mut sched, 3, b.clone(), false, &tok);
        assert_eq!(again.cached_tokens, 32);
        if native_mtp {
            assert_eq!(
                (other.cached_tokens, other.saves, other.restores),
                (0, 1, 0)
            );
            assert_eq!(again.restore_slots, other.save_slots);
            assert_ne!(again.restore_slots, cold.save_slots);
        } else {
            assert_eq!((other.cached_tokens, other.saves), (32, 0));
            assert_eq!(again.restore_slots, cold.save_slots);
        }
    }
}

#[test]
fn native_mtp_prefix_lane_and_main_share_checkpoint_identity() {
    let tok = dummy_tokenizer();
    let mut sched = scheduler(true);
    let a: Vec<i32> = (1..=33).collect();
    let lane_a = run_hybrid_req(&mut sched, 1, a.clone(), true, &tok);
    assert_eq!(
        (lane_a.lane_chunks, lane_a.cached_tokens, lane_a.saves),
        (1, 0, 1)
    );
    let warm_a = run_hybrid_req(&mut sched, 2, a.clone(), false, &tok);
    assert_eq!(warm_a.cached_tokens, 32);
    assert_eq!(warm_a.restore_slots, lane_a.save_slots);

    // Leave two uncached tokens on a hit so the Lane actually runs a chunk rather
    // than handing the last token straight to Main.
    let mut b = a;
    b[32] = 34;
    b.push(35);
    let main_b = run_hybrid_req(&mut sched, 3, b.clone(), false, &tok);
    assert_eq!((main_b.cached_tokens, main_b.saves), (0, 1));
    let warm_b = run_hybrid_req(&mut sched, 4, b, true, &tok);
    assert_eq!((warm_b.lane_chunks, warm_b.cached_tokens), (1, 32));
    assert_eq!(warm_b.restore_slots, main_b.save_slots);
}

#[test]
fn native_mtp_prefix_canonicalizes_only_blocks_with_matching_successors() {
    let mut sched = scheduler(true);
    let a: Vec<i32> = (1..=33).collect();
    let mut b = a.clone();
    b[32] = 34;
    let mut publish = |id, prompt: &[i32]| {
        // All sequences compute their own blocks (e.g. admitted before a peer published).
        sched.register_kv_prefix(id, prompt, &[], 0, 0).unwrap();
        sched.kv_pool.append_slots(id, 32).unwrap();
        let private = sched.kv_pool.block_table(id).unwrap().to_vec();
        let keys = &sched.prompt_keys;
        commit_prefill_prefix_at(&mut sched.kv_pool, keys, id, prompt, 32, &[], true);
        let published = sched.kv_pool.block_table(id).unwrap().to_vec();
        let count = sched.kv_pool.sequence_last_block_hash(id).unwrap().0;
        (private, published, count)
    };

    let (_, a_blocks, _) = publish(1, &a);
    let (private_b, b_blocks, count) = publish(2, &b);
    assert_eq!(count, 2);
    assert_eq!(b_blocks[0], a_blocks[0]);
    assert_eq!(b_blocks[1], private_b[1]);
    assert_ne!(b_blocks[1], a_blocks[1]);

    let (_, repeat_blocks, count) = publish(3, &b);
    assert_eq!(count, 2);
    assert_eq!(repeat_blocks, b_blocks);

    let (private_tail, tail_blocks, count) = publish(4, &b[..32]);
    assert_eq!(count, 1);
    assert_eq!(tail_blocks[0], b_blocks[0]);
    assert_eq!(tail_blocks[1], private_tail[1]);
}
