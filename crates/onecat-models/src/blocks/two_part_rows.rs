// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The rows of a two-part prompt pass (`two_part_prefill`): where the pass is cut, and which rank
//! finishes which of them.

use std::cell::Cell;

use anyhow::Result;
use onecat_ops::comm::{self as ops_comm, AsyncAllReduceToken};
use onecat_ops::{
    Comm, DeviceMutPtr, OnecatCommSandwichNormDesc, OnecatCommTransport, OnecatStream,
};

use super::two_part_prefill::{TwoPartId, TwoPartSublayer};

/// Rows and outputs of a cuBLASLt tile on Volta, and how many of these tiles a V100 has room for.
const TILE: i32 = 128;
const WAVE_TILES: u32 = 160;

/// Where a pass of `rows` rows is cut in two: where its dense products of `(outputs, inputs)` numbers
/// take the fewest waves of tiles, and among such rows nearest to `middle`. A wave takes as long as
/// it has inputs, and some 264 more to begin and to end. Neither part gets less than a third of the
/// rows, since each has to cover the other one's exchange. Without matrices it is `middle`.
pub(super) fn cut_by_waves(rows: i32, middle: i32, matrices: &[(i32, i32)]) -> i32 {
    let tiles = |numbers: i32| numbers.unsigned_abs().div_ceil(TILE.unsigned_abs());
    let time = |rows: i32| -> u64 {
        let waves = |out: i32| (tiles(rows) * tiles(out)).div_ceil(WAVE_TILES);
        let time =
            |&(out, k): &(i32, i32)| u64::from(waves(out)) * u64::from(k.unsigned_abs() + 264);
        matrices.iter().map(time).sum()
    };
    (TILE..rows)
        .step_by(TILE as usize)
        .filter(|&cut| cut == middle || (3 * cut >= rows && 3 * (rows - cut) >= rows))
        .min_by_key(|&cut| (time(cut) + time(rows - cut), (cut - middle).abs()))
        .unwrap_or(middle)
}

/// The norms behind an exchange, for a rank that finishes only its own rows, and where the finished
/// residual of all rows goes (null: nowhere).
type NormsBehind<'a> =
    &'a dyn Fn(usize, TwoPartSublayer, TwoPartId) -> (OnecatCommSandwichNormDesc, DeviceMutPtr);

/// Exchanges in which every rank sums and norms a share of the rows and sends them on. Both ways are
/// hidden behind the other part's sublayer if the model calls [`Self::finish`] in the middle of it:
/// the partial sums travel during its first half, the finished rows during the second.
pub struct OwnRows<'a> {
    norms: NormsBehind<'a>,
    /// The exchange whose rows this rank has not finished.
    open: Cell<Option<AsyncAllReduceToken>>,
}

impl<'a> OwnRows<'a> {
    pub fn new(norms: NormsBehind<'a>) -> Self {
        Self {
            norms,
            open: Cell::new(None),
        }
    }

    /// Sends the partial sums behind a sublayer to the ranks that finish them.
    pub(super) fn begin(
        &self,
        comm: &Comm,
        layer: usize,
        sublayer: TwoPartSublayer,
        part: TwoPartId,
        stream: OnecatStream,
    ) -> Result<AsyncAllReduceToken> {
        self.finish(comm, stream)?;
        let (desc, residual_out) = (self.norms)(layer, sublayer, part);
        let token = ops_comm::sandwich_norm_begin(comm, &desc, residual_out, stream)?;
        self.open.set(Some(token));
        Ok(token)
    }

    /// Finishes this rank's rows of the last exchange, unless that is done.
    pub fn finish(&self, comm: &Comm, stream: OnecatStream) -> Result<()> {
        match self.open.take() {
            Some(token) => ops_comm::sandwich_norm_finish(comm, token, stream),
            None => Ok(()),
        }
    }
}

/// What a rank's staging buffers hold of each peer's partial sums (`onecat_comm_sandwich_norm_begin`).
const STAGED_BYTES: usize = 32 << 20;

/// Whether the exchange can finish the `rows` rows of a part, of `hidden_size` numbers each, on the
/// ranks that sum them.
pub fn own_rows_serve(comm: &Comm, tp_size: usize, rows: i32, hidden_size: i32) -> bool {
    let copies = matches!(
        comm.transport(),
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH
            | OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P
    );
    copies
        && matches!(tp_size, 2 | 4)
        && hidden_size % 8 == 0
        && (8..=8192).contains(&hidden_size)
        && share_fits(tp_size, rows, hidden_size)
}

/// A rank's share of the rows lies in two pieces of whole rows.
fn share_fits(tp_size: usize, rows: i32, hidden_size: i32) -> bool {
    let row_bytes = hidden_size.max(1) as usize * 2;
    let piece = STAGED_BYTES / 2 / (tp_size - 1) / row_bytes;
    (rows.max(0) as usize).div_ceil(tp_size) <= 2 * piece
}

#[cfg(test)]
mod tests {
    use super::{cut_by_waves, share_fits};

    #[test]
    fn a_pass_is_cut_where_its_products_fill_whole_waves() {
        // Muse Glimmer 1.5 30B on four cards: q, gate, k and v; o; gate and up; down.
        let glimmer = [(2176, 6656), (6656, 1024), (9984, 6656), (6656, 4992)];
        assert_eq!(cut_by_waves(4096, 2048, &glimmer), 1792);
        assert_eq!(cut_by_waves(2048, 1024, &glimmer), 1024);
        assert_eq!(cut_by_waves(4096, 2048, &[]), 2048);
        for rows in [1025, 1500, 2867, 3072, 4000, 8192] {
            let cut = cut_by_waves(rows, rows / 256 * 128, &glimmer);
            assert!(
                cut % 128 == 0 && 3 * cut >= rows && 3 * (rows - cut) >= rows,
                "{rows}: {cut}"
            );
        }
    }
    #[test]
    fn a_share_has_to_fit_the_staging_buffers() {
        // Muse Glimmer: 420 rows of each of three peers in a piece.
        assert!(share_fits(4, 2304, 6656));
        assert!(share_fits(4, 3360, 6656) && !share_fits(4, 3361, 6656));
        assert!(share_fits(2, 4096, 6656) && !share_fits(2, 8192, 6656));
    }
}
