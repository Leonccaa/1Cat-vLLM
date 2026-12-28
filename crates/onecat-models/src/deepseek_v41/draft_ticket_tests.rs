// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test: a draft round keeps its ring slot until its drafts are read.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Event, Session};

use super::{DSPARK_BLOCK_SIZE, DraftD2hRing, DsparkDraftTicket};

const SEQS: usize = 2;
const ROUNDS: usize = 3;

#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn a_round_that_is_not_read_yet_keeps_its_drafts_while_later_rounds_are_queued() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let ids = SEQS * DSPARK_BLOCK_SIZE;
    let ring = DraftD2hRing::alloc(&sess, ROUNDS, ids, 0)?;
    let d_draft_out = sess.alloc_zeroed(ids * 4, stream)?;
    let ev_compute = Event::new(&sess, false)?;
    let ev_prev_d2h = Event::new(&sess, false)?;
    let rounds: Vec<Vec<i32>> = (1..=ROUNDS)
        .map(|round| (0..ids).map(|id| (100 * round + id) as i32).collect())
        .collect();

    let mut tickets = Vec::new();
    for (round, drafts) in rounds.iter().enumerate() {
        // The drafters overwrite the device drafts only after the previous round's copy.
        if round > 0 {
            ops_mem::stream_wait_event(stream, &ev_prev_d2h)?;
        }
        d_draft_out.copy_from_host_slice(drafts, stream)?;
        tickets.push(DsparkDraftTicket::enqueue_draft_d2h(
            &ring,
            &d_draft_out,
            &ev_compute,
            &ev_prev_d2h,
            SEQS,
            DSPARK_BLOCK_SIZE,
            stream,
            sess.copy_stream(),
        )?);
    }
    for (ticket, drafts) in tickets.into_iter().zip(&rounds) {
        assert_eq!(&ticket.finish()?, drafts);
    }
    Ok(())
}
