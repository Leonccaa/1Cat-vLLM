// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rows of a round that are read whole: their scores for every word, from all shards, on the host.

use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Result, anyhow};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSliceCopyDesc, OnecatStream,
    stream_sync,
};

use super::spec::full_vocab_chunks;

/// Where the logits of a round are, and the room to gather them in.
pub(super) struct WholeRows<'a> {
    pub(super) comm: Option<&'a Comm>,
    /// This rank's logits, `[rows, words of a shard]`; all words if they are not sharded.
    pub(super) logits: DevicePtr,
    /// Twice `most` rows of all words (once if a shard has no equal share); `None`: not sharded.
    pub(super) gathered: Option<&'a DeviceBuffer>,
    pub(super) shards: usize,
    /// Words of a shard and of all of them.
    pub(super) words: (usize, usize),
    /// Rows gathered at once.
    pub(super) most: usize,
    pub(super) stream: OnecatStream,
}

impl WholeRows<'_> {
    /// Puts the rows `wanted` into `whole` if this rank `reads` them. All ranks have to call it with
    /// the same rows, because it gathers them.
    pub(super) fn read(
        &self,
        wanted: &[Range<usize>],
        reads: bool,
        whole: &mut HashMap<usize, Vec<u16>>,
    ) -> Result<()> {
        let all = self.words.1;
        for (first, rows) in full_vocab_chunks(wanted, self.most) {
            let from = self.gather(first, rows, reads)?;
            if reads {
                let mut host = vec![0u16; rows * all];
                ops_mem::memcpy_d2h_slice_async(&mut host, from, self.stream)?;
                stream_sync(self.stream)?;
                whole.extend((first..).zip(host.chunks_exact(all).map(<[u16]>::to_vec)));
            }
        }
        Ok(())
    }

    /// Where the rows `first..first + rows` are once the shards are together.
    fn gather(&self, first: usize, rows: usize, reads: bool) -> Result<DevicePtr> {
        let (mine, all) = self.words;
        let Some(gathered) = self.gathered else {
            return Ok(self.logits.byte_add(first * all * 2));
        };
        let comm = self.comm.ok_or_else(|| anyhow!("TP > 1 requires Comm"))?;
        let part = |from: usize, to: usize, words: usize| {
            let src = self.logits.byte_add(from * mine * 2);
            let dst = DeviceMutPtr::from_buf_offset(gathered, to * all * 2);
            let dtype = OnecatDtype::ONECAT_DTYPE_FP16;
            ops_comm::all_gather(comm, src, dst, words, dtype, self.stream)
        };
        if rows > 1 && self.shards * mine == all {
            part(first, 0, rows * mine)?;
            if !reads {
                return Ok(DevicePtr::from_buf(gathered));
            }
            let ordered = (self.most * all * 2).next_multiple_of(256);
            transpose_gathered_shards_fp16(
                gathered,
                ordered,
                self.shards,
                rows,
                mine,
                all,
                self.stream,
            )?;
            return Ok(DevicePtr::from_buf_offset(gathered, ordered));
        }
        for row in 0..rows {
            part(first + row, row, mine)?;
        }
        Ok(DevicePtr::from_buf(gathered))
    }
}

/// Rows in rising order as runs of neighbours.
pub(super) fn runs_of(rows: &[usize]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for &row in rows {
        match runs.last_mut() {
            Some(run) if run.end == row => run.end += 1,
            _ => runs.push(row..row + 1),
        }
    }
    runs
}

pub(super) fn transpose_gathered_shards_fp16(
    full_buf: &DeviceBuffer,
    dst_byte_off: usize,
    world_size: usize,
    chunk_rows: usize,
    local_v: usize,
    full_v: usize,
    stream: OnecatStream,
) -> Result<()> {
    let shard_bytes = chunk_rows * local_v * 2;
    let dst = DeviceMutPtr::from_buf_offset(full_buf, dst_byte_off).as_mut_ptr();
    for r in 0..world_size {
        let desc = OnecatSliceCopyDesc {
            src: DevicePtr::from_buf_offset(full_buf, r * shard_bytes).as_ptr(),
            dst,
            num_rows: chunk_rows as i32,
            copy_cols: local_v as i32,
            src_stride: local_v as i32,
            src_col_off: 0,
            dst_stride: full_v as i32,
            dst_col_off: (r * local_v) as i32,
        };
        ops_tensor::tensor_slice_copy_fp16(&desc, stream)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::runs_of;

    #[test]
    fn neighbouring_rows_are_one_run() {
        assert_eq!(runs_of(&[3]), std::slice::from_ref(&(3..4)));
        assert_eq!(runs_of(&[0, 1, 2, 7, 9, 10]), [0..3, 7..8, 9..11]);
        assert!(runs_of(&[]).is_empty());
    }
}
