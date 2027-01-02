// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A tree of drafts instead of one chain. The candidate selector of a DFlash2 drafter scores every way
//! through its candidates; the target then checks the likeliest places of all ways and not only those of
//! the best one. Every row of the target pass sees the cached tokens and its own way, and what it says is
//! drawn as it would be without drafts, so the text stays the same. When a side way is taken, its tokens
//! are moved to where the next round expects them ([`DraftTree::move_kept`]).

use anyhow::{Result, ensure};
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatKvMoveDesc, OnecatKvMoveLayer,
    OnecatSpecTreeDesc, OnecatSpecTreeRowsDesc, OnecatStream, PinnedBuf, Session, comm as ops_comm,
    mem as ops_mem,
};

use crate::DraftTrees;

/// The drafter's scores are too sure of themselves for a tree: this share of them gives chances that
/// hold. Of 66,000 nodes of Glimmer's trees those with a chance of 0.12, 0.25, 0.45, 0.65 and 0.94 were
/// right in 0.11, 0.26, 0.44, 0.64 and 0.93 of all cases, at temperature 0 and 1 alike.
const FLAT: f32 = 0.6;

/// Rows of a sequence that the attention can mask one by one.
const MOST_ROWS: usize = 8;

/// Tokens that one launch moves at most.
const MOST_MOVES: usize = 32;

/// One layer's cache of keys and values, for the move.
pub struct CacheLayer {
    pub k: DeviceMutPtr,
    pub v: DeviceMutPtr,
    /// Null without scales.
    pub k_scales: DeviceMutPtr,
    pub v_scales: DeviceMutPtr,
    /// Of the keys of one token, and as many of its values.
    pub token_bytes: usize,
    /// 32-bit words of scales that belong to the keys of one token, and as many to its values.
    pub scale_words: usize,
    /// Its slots are those of the window's ring and not those of the pool.
    pub in_ring: bool,
}

/// Where the rows of the last round lie, `[sequence][K + 1]`: in the pool, and in the window's ring.
struct LastRound {
    rows: usize,
    slots: [Vec<i32>; 2],
}

pub struct DraftTree {
    /// Sequences of a round.
    most: usize,
    tp_size: usize,
    d_own: DeviceBuffer,
    /// Every rank's. All go by rank 0's: theirs may differ in the last bit.
    d_all: Option<DeviceBuffer>,
    d_take: DeviceBuffer,
    h_take: PinnedBuf<i32>,
    d_row_sees: DeviceBuffer,
    h_grown: PinnedBuf<i32>,
    d_layers: DeviceBuffer,
    num_layers: usize,
    d_pairs: DeviceBuffer,
    h_pairs: PinnedBuf<i32>,
    last: Option<LastRound>,
    /// The round under way checks its trees.
    pub taken: bool,
}

/// Numbers of a round's trees: tokens `[b][k]`, then ways `[b][k + 1]`.
fn grown_len(b: usize, k: usize) -> usize {
    b * (2 * k + 1)
}

impl DraftTree {
    /// `None` if the caches can't be moved token by token.
    pub fn alloc(
        sess: &Session,
        most: usize,
        steps: usize,
        tp_size: usize,
        layers: &[CacheLayer],
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let fits = |l: &CacheLayer| {
            l.token_bytes > 0
                && l.token_bytes.is_multiple_of(16)
                && l.token_bytes <= 512
                && l.scale_words <= 16
        };
        if steps < 2 || steps + 1 > MOST_ROWS || layers.is_empty() || !layers.iter().all(fits) {
            return Ok(None);
        }
        let of = |l: &CacheLayer| OnecatKvMoveLayer {
            k: l.k.as_mut_ptr(),
            v: l.v.as_mut_ptr(),
            k_scales: l.k_scales.as_typed_mut_ptr::<f32>(),
            v_scales: l.v_scales.as_typed_mut_ptr::<f32>(),
            token_bytes: l.token_bytes as i32,
            scales: if l.k_scales.is_null() {
                0
            } else {
                l.scale_words as i32
            },
            list: i32::from(l.in_ring),
            reserved: 0,
        };
        let table: Vec<OnecatKvMoveLayer> = layers.iter().map(of).collect();
        let words = grown_len(most, steps);
        let d_layers = sess.alloc_buffer(std::mem::size_of_val(&table[..]))?;
        ops_spec::kv_move_layers_upload(&d_layers, &table, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(Some(Self {
            most,
            tp_size,
            d_own: sess.alloc_zeroed(words * 4, stream)?,
            d_all: match tp_size {
                1 => None,
                _ => Some(sess.alloc_zeroed(tp_size * words * 4, stream)?),
            },
            d_take: sess.alloc_zeroed(most * 4, stream)?,
            h_take: PinnedBuf::filled(most, 0)?,
            d_row_sees: sess.alloc_zeroed(most * (steps + 1) * 4, stream)?,
            h_grown: PinnedBuf::filled(words, 0)?,
            d_layers,
            num_layers: table.len(),
            d_pairs: sess.alloc_zeroed(4 * most * steps * 4, stream)?,
            h_pairs: PinnedBuf::filled(4 * most * steps, 0)?,
            last: None,
            taken: false,
        }))
    }

    /// Whether a round of `b` sequences with `k` drafts each grows trees.
    pub fn grows(&self, b: usize, k: usize) -> bool {
        k >= 2 && b <= self.most && k < MOST_ROWS
    }

    /// Rank 0's trees.
    fn grown(&self) -> DevicePtr {
        DevicePtr::from_buf(self.d_all.as_ref().unwrap_or(&self.d_own))
    }

    /// What each verify row sees, for the target's attention.
    pub fn row_sees(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_row_sees)
    }

    /// Grows the trees of a round from the selector's `scores`. Can be recorded in a graph.
    #[allow(clippy::too_many_arguments)]
    pub fn grow(
        &self,
        comm: Option<&Comm>,
        scores: DevicePtr,
        candidate_ids: DevicePtr,
        (b, k): (usize, usize),
        top_k: i32,
        head_scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let own = |words: usize| DeviceMutPtr::from_buf_offset(&self.d_own, words * 4);
        ops_spec::spec_selector_tree(
            &OnecatSpecTreeDesc {
                scores: scores.as_typed_ptr::<f32>(),
                candidate_ids: candidate_ids.as_typed_ptr::<i32>(),
                out_ids: own(0).as_typed_mut_ptr::<i32>(),
                out_sees: own(b * k).as_typed_mut_ptr::<u32>(),
                out_order: std::ptr::null_mut(),
                out_chance: std::ptr::null_mut(),
                batch_size: b as i32,
                steps: k as i32,
                top_k,
                score_scale: head_scale / FLAT,
            },
            stream,
        )?;
        let Some(all) = &self.d_all else {
            return Ok(());
        };
        let comm = comm.ok_or_else(|| anyhow::anyhow!("trees of {} ranks", self.tp_size))?;
        let (own, all) = (
            DevicePtr::from_buf(&self.d_own),
            DeviceMutPtr::from_buf(all),
        );
        let int = OnecatDtype::ONECAT_DTYPE_INT32;
        ops_comm::all_gather(comm, own, all, grown_len(b, k), int, stream)
    }

    /// Says on `copies` whether the round's first `live` sequences check their trees.
    pub fn choose(
        &mut self,
        take: bool,
        live: usize,
        b: usize,
        copies: OnecatStream,
    ) -> Result<()> {
        self.taken = take;
        for (s, h) in self.h_take[..b].iter_mut().enumerate() {
            *h = i32::from(take && s < live);
        }
        Ok(self
            .d_take
            .copy_from_host_slice(&self.h_take[..b], copies)?)
    }

    /// Fills the verify rows with every sequence's tree or chain. Can be recorded in a graph.
    pub fn fill_rows(
        &self,
        chain_ids: DevicePtr,
        tokens: DeviceMutPtr,
        positions: DeviceMutPtr,
        rope_positions: DeviceMutPtr,
        (b, k): (usize, usize),
        stream: OnecatStream,
    ) -> Result<()> {
        ops_spec::spec_tree_rows(
            &OnecatSpecTreeRowsDesc {
                chain_ids: chain_ids.as_typed_ptr::<i32>(),
                tree_ids: self.grown().as_typed_ptr::<i32>(),
                tree_sees: self.grown().elem_add::<i32>(b * k).as_typed_ptr::<u32>(),
                take_tree: DevicePtr::from_buf(&self.d_take).as_typed_ptr::<i32>(),
                tokens: tokens.as_typed_mut_ptr::<i32>(),
                positions: positions.as_typed_mut_ptr::<i32>(),
                rope_positions: rope_positions.as_typed_mut_ptr::<i32>(),
                row_sees: DeviceMutPtr::from_buf(&self.d_row_sees).as_typed_mut_ptr::<u32>(),
                num_seqs: b as i32,
                k: k as i32,
            },
            stream,
        )
    }

    /// Queues the copy of the trees to the host on `stream`.
    pub fn read(&mut self, (b, k): (usize, usize), stream: OnecatStream) -> Result<()> {
        let words = grown_len(b, k);
        let from = self.d_all.as_ref().unwrap_or(&self.d_own);
        Ok(from.copy_to_host_slice(&mut self.h_grown[..words], stream)?)
    }

    /// The drafts of the first `live` of `b` sequences, `[sequence][k]`, and their trees, once the copy
    /// is there.
    pub fn grown_on_host(&self, live: usize, (b, k): (usize, usize)) -> (Vec<i32>, DraftTrees) {
        let grown = &self.h_grown[..grown_len(b, k)];
        let ways = grown[b * k..][..live * (k + 1)].iter().map(|&w| w as u32);
        (
            grown[..live * k].to_vec(),
            DraftTrees::new(k + 1, ways.collect()),
        )
    }

    /// Remembers where the rows of the round lie, `[sequence][rows]`.
    pub fn remember(&mut self, rows: usize, pool: &[i32], ring: &[i32]) {
        self.last = Some(LastRound {
            rows,
            slots: [pool.to_vec(), ring.to_vec()],
        });
    }

    /// Moves the cached tokens of the ways that were taken: `kept[sequence][n]` is the row whose token
    /// is the n-th behind the cached ones, or -1.
    pub fn move_kept(&mut self, kept: &[i32], stream: OnecatStream) -> Result<()> {
        let Some(last) = &self.last else {
            return Ok(());
        };
        let places = moved(kept, last.rows);
        ensure!(
            4 * places.len() <= self.h_pairs.len(),
            "{} tokens to move",
            places.len()
        );
        // A model without a ring has no layer that reads the second list.
        let slot = |list: usize, row: usize| last.slots[list].get(row).copied().unwrap_or(0);
        let mut at = 0;
        for some in places.chunks(MOST_MOVES) {
            let pairs = |list| {
                some.iter()
                    .flat_map(move |&(from, to)| [(list, from), (list, to)])
            };
            for (list, row) in pairs(0).chain(pairs(1)) {
                self.h_pairs[at] = slot(list, row);
                at += 1;
            }
        }
        if at == 0 {
            return Ok(());
        }
        self.d_pairs
            .copy_from_host_slice(&self.h_pairs[..at], stream)?;
        // One launch after another: a way's tokens go down in their order, so what a launch writes is
        // nothing that a later one reads.
        for (n, some) in places.chunks(MOST_MOVES).enumerate() {
            let pairs = DevicePtr::from_buf_offset(&self.d_pairs, 4 * n * MOST_MOVES * 4);
            ops_spec::kv_move_tokens(
                &OnecatKvMoveDesc {
                    layers: DevicePtr::from_buf(&self.d_layers).as_typed_ptr::<OnecatKvMoveLayer>(),
                    pairs: pairs.as_typed_ptr::<i32>(),
                    num_layers: self.num_layers as i32,
                    moves: some.len() as i32,
                },
                stream,
            )?;
        }
        Ok(())
    }
}

/// The rows of a round whose tokens have to move, as (from, to).
fn moved(kept: &[i32], rows: usize) -> Vec<(usize, usize)> {
    let of = |(s, way): (usize, &[i32])| {
        let own = way.iter().enumerate().take_while(|&(_, &row)| row >= 0);
        let elsewhere = own.filter(|&(n, &row)| row as usize != n);
        let pairs = elsewhere.map(|(n, &row)| (s * rows + row as usize, s * rows + n));
        pairs.collect::<Vec<_>>()
    };
    kept.chunks_exact(rows).enumerate().flat_map(of).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_tokens_in_another_place_move() {
        // The chain; a side way at its end; nothing but the last token; two in a row.
        let kept = [0, 1, 2, 3, 0, 1, 3, -1, 0, -1, -1, -1, 0, 2, 3, -1];
        assert_eq!(moved(&kept, 4), [(7, 6), (14, 13), (15, 14)]);
        assert_eq!(moved(&[], 4), []);
    }
}
