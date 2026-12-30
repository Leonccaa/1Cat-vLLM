// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! N-gram embedding rows of a whole step, and of the prompt chunk expected after it.

use std::ops::Range;

use anyhow::Result;
use onecat_ops::OnecatStream;
use onecat_ops::mem as ops_mem;

use super::types::{PleScratch, PleShared, PleTable};
use super::{
    PlePrefetchYieldGuard, decode_ple_rows_parallel, decode_ple_rows_serial, decodes_in_parallel,
};

/// Fewer tokens than this are looked up in a fraction of a millisecond: nothing to gain ahead.
const MIN_AHEAD_TOKENS: usize = 256;

/// Tokens whose rows lie in `PleScratch::ahead_ring` before their step has come.
pub(super) struct AheadRows {
    /// The two tokens before the first one.
    ctx: [i64; 2],
    tokens: Vec<i32>,
}

impl AheadRows {
    /// How many tokens at the start of a sequence find their rows here. A row depends on its token
    /// and the two before it, so equal tokens after an equal start have equal rows.
    fn covers(&self, ctx: [i64; 2], tokens: &[i32]) -> usize {
        if self.ctx != ctx {
            return 0;
        }
        let same = self.tokens.iter().zip(tokens).take_while(|(a, b)| a == b);
        same.count()
    }
}

impl PleTable {
    /// Writes the rows of `token_ids` to `h_buf`, except the first `ready`, which it holds already.
    /// `ctx_of(s)` gives the two tokens before sequence `s`; `after` hears, token by token, the
    /// two before the next one.
    #[allow(clippy::too_many_arguments)]
    fn lookup_rows(
        &self,
        token_ids: &[i32],
        seqs: impl Iterator<Item = Range<usize>>,
        ctx_of: impl Fn(usize) -> [i64; 2],
        mut after: impl FnMut(usize, usize, [i64; 2]),
        ready: usize,
        row_offs: &mut Vec<usize>,
        h_buf: &mut [u16],
        warming_up: bool,
    ) -> Result<()> {
        let left = token_ids.len() - ready;
        if left * 16 > row_offs.len() {
            row_offs.resize(left * 16, 0);
        }
        let row_offs = &mut row_offs[..left * 16];
        for (s, toks) in seqs.enumerate() {
            let mut ctx = ctx_of(s);
            for tok in toks {
                let cur = token_ids[tok] as i64;
                if tok >= ready {
                    let base = (tok - ready) * 16;
                    let out = &mut row_offs[base..base + 16];
                    self.compute_token_row_offs(cur, ctx[1], ctx[0], out);
                }
                ctx = [ctx[1], cur];
                after(s, tok, ctx);
            }
        }
        let table = self.mmap.as_slice();
        let h_buf = &mut h_buf[ready * 16 * self.row_dim..];
        if decodes_in_parallel(&self.mmap, left, warming_up) {
            decode_ple_rows_parallel(table, row_offs, self.row_dim, &self.decoder, h_buf)
        } else {
            decode_ple_rows_serial(table, row_offs, self.row_dim, &self.decoder, h_buf)
        }
    }
}

impl PleShared {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_batch_embeddings(
        &self,
        scratch: &mut PleScratch,
        token_ids: &[i32],
        query_start_loc: &[i32],
        state_slots: &[i32],
        out_state_slots: Option<&[i32]>,
        num_seqs: usize,
        num_tokens: usize,
        compute_stream: OnecatStream,
        h2d_stream: OnecatStream,
        overlap_layer0: bool,
    ) -> Result<()> {
        let emb_dim = 16 * self.table.row_dim;
        let span = |s: usize| query_start_loc[s] as usize..query_start_loc[s + 1] as usize;
        let ready = match scratch.ahead {
            Some(ref a) if num_seqs > 0 => {
                a.covers(self.ctx_at(state_slots[0]), &token_ids[span(0)])
            }
            _ => 0,
        };
        let ready = if ready < MIN_AHEAD_TOKENS { 0 } else { ready };
        let ring = if ready > 0 {
            scratch.ahead = None;
            &mut scratch.ahead_ring
        } else {
            &mut scratch.pinned_ring
        };
        let slot_idx = {
            let ple_yield = PlePrefetchYieldGuard::enter();
            // `ahead_ring` has one slot, so this is the memory `prepare_ahead` wrote.
            let (slot_idx, h_buf) =
                ops_mem::pinned_ring_acquire_slice::<u16>(ring, num_tokens * emb_dim)?;
            self.table.lookup_rows(
                &token_ids[..num_tokens],
                (0..num_seqs).map(span),
                |s| self.ctx_at(state_slots[s]),
                |s, tok, ctx| match out_state_slots {
                    Some(out_slots) => self.set_ctx(out_slots[tok], ctx),
                    None if tok + 1 == span(s).end => self.set_ctx(state_slots[s], ctx),
                    None => {}
                },
                ready,
                &mut scratch.row_offs,
                h_buf,
                ple_yield.is_active(),
            )?;
            slot_idx
        };
        scratch.submit_ple_h2d(
            if ready > 0 {
                &scratch.ahead_ring
            } else {
                &scratch.pinned_ring
            },
            slot_idx,
            num_tokens * emb_dim * 2,
            Some(compute_stream),
            h2d_stream,
            overlap_layer0,
        )
    }

    /// Looks up the rows of `next`, the tokens expected after those of the step just launched for
    /// the sequence in `state_slot`, while the GPU still works on that step.
    pub(super) fn prepare_ahead(
        &self,
        scratch: &mut PleScratch,
        state_slot: i32,
        next: &[i32],
    ) -> Result<()> {
        let emb_dim = 16 * self.table.row_dim;
        let next = &next[..next
            .len()
            .min(scratch.ahead_ring.slot_bytes() / (emb_dim * 2))];
        if next.len() < MIN_AHEAD_TOKENS {
            return Ok(());
        }
        scratch.ahead = None;
        let ctx = self.ctx_at(state_slot);
        let ple_yield = PlePrefetchYieldGuard::enter();
        let (_, h_buf) = ops_mem::pinned_ring_acquire_slice::<u16>(
            &mut scratch.ahead_ring,
            next.len() * emb_dim,
        )?;
        self.table.lookup_rows(
            next,
            std::iter::once(0..next.len()),
            |_| ctx,
            |_, _, _| {},
            0,
            &mut scratch.row_offs,
            h_buf,
            ple_yield.is_active(),
        )?;
        scratch.ahead = Some(AheadRows {
            ctx,
            tokens: next.to_vec(),
        });
        Ok(())
    }
}

#[cfg(test)]
#[path = "ple_batch_tests.rs"]
mod tests;
