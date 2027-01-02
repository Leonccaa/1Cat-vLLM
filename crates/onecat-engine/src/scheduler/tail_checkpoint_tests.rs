// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The spare checkpoints near the end of a prompt: where they lie, what they save, and that no other
// checkpoint pays for them.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};

use super::last_pass_boundary;
use crate::scheduler::ContinuousScheduler;
use crate::scheduler::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS as INTERVAL;
use crate::scheduler::turn_start::tests::{BLOCK, EOS, first_turn, run_turn, text};

const SYSTEM: usize = 200;
const QUESTION: usize = 30;
const CHUNK: usize = 2_048;
const LENGTHS: [usize; 6] = [9_000, 15_000, 29_800, 62_372, 69_034, 200_000];

/// Device slots, host slots and pipeline stages.
const POOLS: [(usize, usize, usize); 4] = [(3, 11, 3), (16, 14, 3), (16, 0, 1), (64, 0, 1)];

struct Server {
    sched: ContinuousScheduler,
    id: u64,
}

impl Server {
    fn new((slots, host, stages): (usize, usize, usize)) -> Self {
        let kv = PagedKvPool::new(65_536, BLOCK, true);
        let sched = ContinuousScheduler::new(kv, 3, 3, CHUNK, 262_144, true, 0, 0, vec![EOS])
            .with_hybrid_prefix_cache(3, slots)
            .with_sparse_checkpoint_policy(
                SparseCheckpointPolicy::sparse_default().with_retention_interval(INTERVAL),
            )
            .with_l2_state_cache(host)
            .with_pp_stages(stages);
        Self { sched, id: 0 }
    }

    /// Asks `question` at the end of a document of its own and returns what was computed again.
    fn ask(&mut self, document: usize, question: usize, len: usize) -> usize {
        let prompt = [
            text(9, SYSTEM),
            text(document, len - SYSTEM - QUESTION),
            text(document * 100 + question, QUESTION),
        ]
        .concat();
        let turn = Some(first_turn(SYSTEM));
        len - run_turn(&mut self.sched, &mut self.id, &prompt, turn)
    }
}

#[test]
fn another_question_computes_no_more_than_one_pass_again() {
    for pool in POOLS {
        for len in LENGTHS {
            let mut server = Server::new(pool);
            server.ask(1, 1, len);
            let again = server.ask(1, 2, len);
            assert!(again <= CHUNK + BLOCK, "{pool:?}, {len} tokens: {again}");
            let third = server.ask(1, 3, len);
            assert!(third <= QUESTION + 2 * BLOCK, "{pool:?}, {len}: {third}");
        }
    }
}

#[test]
fn the_last_pass_boundary_costs_no_pass() {
    for chunk in [256, 1_024, 2_048, 4_096, 8_192] {
        let passes = |tokens: usize| tokens.div_ceil(chunk);
        for start in [0, 192, 55_296] {
            for blocks in (1..1_500).chain([4_000, 12_000]) {
                let end = start + blocks * BLOCK;
                let targets = if start == 0 {
                    vec![end]
                } else {
                    vec![start, end]
                };
                let at = last_pass_boundary(&targets, end + 4, BLOCK, 0, chunk, 0);
                assert_eq!(at, None, "no checkpoints on the way, none here");
                let Some(at) = last_pass_boundary(&targets, end + 4, BLOCK, 0, chunk, INTERVAL)
                else {
                    continue;
                };
                let (before, tail) = (at - start, end - at);
                assert_eq!(passes(before) + passes(tail), passes(end - start));
                assert!(
                    tail >= 1_024 && tail < 1_024 + chunk,
                    "{chunk} {start} {end}"
                );
                assert!(before >= 1_024 && at % BLOCK == 0);
            }
        }
    }
}

#[test]
fn a_prompt_of_one_pass_or_with_a_short_open_turn_gets_none() {
    let at = |targets: &[usize], len, cached| {
        last_pass_boundary(targets, len, BLOCK, cached, CHUNK, INTERVAL)
    };
    assert_eq!(at(&[30_000], 30_010, 28_000), None, "one pass is left");
    assert_eq!(at(&[29_000, 30_000], 30_010, 0), None, "a state is close");
    assert_eq!(at(&[29_000], 30_010, 0), None, "no state at the end");
    assert_eq!(at(&[8_000], 8_010, 0), None, "a short prompt");
    assert_eq!(at(&[30_000], 30_010, 0), Some(28_672));
}

#[test]
fn spare_checkpoints_cost_no_other_prompt_its_state() {
    // As many documents as the two tiers hold with two states each, and the system prompt.
    let mut server = Server::new((3, 11, 3));
    for round in 0..3 {
        for document in 1..=6 {
            let again = server.ask(document, 1, 30_000);
            assert!(round == 0 || again <= BLOCK, "{document}: {again}");
        }
    }
}

#[test]
fn the_ends_of_many_questions_to_one_text_do_not_fill_the_pool() {
    let mut server = Server::new((3, 11, 3));
    for question in 1..=2 {
        for document in 1..=6 {
            server.ask(document, question, 30_000);
        }
    }
    for question in [1, 3] {
        for document in 1..=6 {
            let again = server.ask(document, question, 30_000);
            assert!(again <= QUESTION + 2 * BLOCK, "{document}: {again}");
        }
    }
}

#[test]
fn a_full_pool_without_room_on_the_host_saves_no_spare_state() {
    let mut server = Server::new((3, 2, 3));
    for document in 1..=4 {
        server.ask(document, 1, 7_000);
    }
    let states = |server: &Server| {
        let on_gpu = server.sched.hybrid_cache.as_ref().unwrap();
        (on_gpu.superseded_count(), on_gpu.free_gdn_slots())
    };
    assert_eq!(states(&server), (0, 0));
    assert_eq!(server.sched.alloc_spare_checkpoint(), None);
    assert_eq!(states(&server), (0, 0));
}
