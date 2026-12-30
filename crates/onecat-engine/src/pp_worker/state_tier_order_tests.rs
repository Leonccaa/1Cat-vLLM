// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Host state copies against the simulated stage: the scheduler counts them as done
// once it has handed them over, so every one has to reach the stages, in the order handed over.

use onecat_kv::{StateL2DemoteOp, StateL2PromoteOp};

use super::kv_copy_order_tests::{Cluster, StateOps};
use crate::pp_worker::wire::PrefixControlDelta;
use crate::pp_worker::wire_ext::{StateTierOps, refuse_state_tier};

fn demote(block_hash: u64) -> StateOps {
    let op = StateL2DemoteOp {
        block_hash,
        src_l1_slot: 9,
        l2_state_slot: block_hash as usize,
        ahead: false,
    };
    (vec![op], Vec::new())
}

fn promote(block_hash: u64) -> StateOps {
    let op = StateL2PromoteOp {
        block_hash,
        l2_state_slot: block_hash as usize,
        dst_l1_slot: 9,
    };
    (Vec::new(), vec![op])
}

fn received(cluster: &Cluster) -> Vec<StateOps> {
    let stage = cluster.stage.lock().unwrap();
    stage.state_ops.iter().map(|(_, ops)| ops.clone()).collect()
}

/// Two decoding sequences whose next rounds both run ahead.
fn two_sequences_with_rounds_ahead() -> Cluster {
    let mut cluster = Cluster::new(i32::MAX);
    cluster.prefill(0, 11);
    cluster.prefill(1, 9);
    for _ in 0..3 {
        cluster.decode(&[0, 1]);
    }
    let ahead: usize = cluster.coord.in_flight.iter().map(|mb| mb.seqs.len()).sum();
    assert_eq!(ahead, 2);
    cluster
}

/// Hands `ops` over with a decode step that the rounds ahead answer in full.
fn hand_over_with_every_answer_ahead(ops: &[StateOps]) {
    for ops in ops {
        let mut cluster = two_sequences_with_rounds_ahead();
        cluster.state_ops = ops.clone();
        for _ in 0..3 {
            cluster.decode(&[0, 1]);
        }
        assert_eq!(received(&cluster), std::slice::from_ref(ops));
    }
}

#[test]
fn a_demotion_reaches_the_stages_when_every_sequence_has_a_round_ahead() {
    hand_over_with_every_answer_ahead(&[demote(1)]);
}

#[test]
fn a_promotion_reaches_the_stages_when_every_sequence_has_a_round_ahead() {
    hand_over_with_every_answer_ahead(&[promote(1)]);
}

#[test]
fn copies_that_wait_for_a_frame_arrive_in_the_order_handed_over() {
    let mut cluster = two_sequences_with_rounds_ahead();
    // A slot release reads the rounds ahead; the next step needs no frame of its own.
    cluster.coord.drain_in_flight_if_any();
    let frames = cluster.stage.lock().unwrap().frames;
    cluster.state_ops = promote(1);
    cluster.decode(&[0, 1]);
    assert_eq!(cluster.stage.lock().unwrap().frames, frames);
    // The demotion overwrites the host slot the promotion reads.
    cluster.state_ops = demote(1);
    for _ in 0..3 {
        cluster.decode(&[0, 1]);
    }
    assert_eq!(received(&cluster), [promote(1), demote(1)]);
}

#[test]
fn a_step_with_state_copies_keeps_the_rounds_ahead() {
    let mut cluster = two_sequences_with_rounds_ahead();
    cluster.state_ops = demote(1);
    cluster.decode(&[0, 1]);
    let ahead: usize = cluster.coord.in_flight.iter().map(|mb| mb.seqs.len()).sum();
    assert_eq!(ahead, 2);
    // Reading the replies waits until the stage has run every frame.
    cluster.coord.drain_in_flight_if_any();
    assert_eq!(received(&cluster), [demote(1)]);
}

#[test]
fn a_waiting_promotion_travels_with_the_first_frame_of_a_new_sequence() {
    let mut cluster = two_sequences_with_rounds_ahead();
    cluster.coord.drain_in_flight_if_any();
    cluster.state_ops = promote(1);
    cluster.decode(&[0, 1]);
    cluster.coord.release_finished_slot(1);
    cluster.prefill(2, 7);
    assert_eq!(received(&cluster), [promote(1)]);
}

#[test]
fn a_stage_without_host_slots_refuses_state_copies() {
    let (demotes, promotes) = demote(1);
    let copies = PrefixControlDelta::StateTier(StateTierOps { demotes, promotes });
    let release = PrefixControlDelta::ReleaseSlot { slot: 1 };
    assert!(refuse_state_tier(std::slice::from_ref(&release)).is_ok());
    assert!(refuse_state_tier(&[release, copies]).is_err());
}
