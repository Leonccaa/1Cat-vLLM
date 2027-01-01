// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
//! Where the cos/sin rows of a step's positions come from. A table of every position up to the
//! context costs `context * head_dim * 4` bytes, 512 MiB at 1M tokens, while a step reads only the
//! rows of its own positions. Those are computed when the step runs, bit for bit the table's rows
//! (`onecat_ops::attention::rope_fill_fp64_rows`), and the kernels that read them take the row
//! numbers in place of the positions. Used by the shared drafter and by Muse Glimmer.

use anyhow::{Result, ensure};
use onecat_ops::attention::{self as ops_attn, RopeFp64Table};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

/// What the rows of a step are computed from.
pub struct DFlash2Rope {
    /// `0..max_rows` as i32: the positions a kernel reads the rows of a step with.
    row_numbers: DeviceBuffer,
    max_rows: usize,
    /// The table the rows are rows of.
    table: RopeFp64Table,
}

/// What the kernels of one step read: the cos/sin rows and the positions into them.
#[derive(Debug, Clone, Copy)]
pub struct StepRope {
    pub cos_sin_cache: DevicePtr,
    pub positions: DevicePtr,
}

impl DFlash2Rope {
    /// For positions below `max_position` and steps of up to `max_step_rows` of them.
    pub(crate) fn init(
        sess: &Session,
        max_position: usize,
        max_step_rows: usize,
        rotary_dim: i32,
        theta: f64,
        stream: OnecatStream,
    ) -> Result<Self> {
        // These positions are not YaRN-scaled.
        let table = RopeFp64Table {
            max_position: i32::try_from(max_position)?,
            rotary_dim,
            rope_theta: theta,
            yarn_factor: 1.0,
            yarn_original_max_position: 0,
        };
        let numbers: Vec<i32> = (0..i32::try_from(max_step_rows)?).collect();
        let row_numbers = sess.alloc_buffer(max_step_rows * 4)?;
        row_numbers.copy_from_host_slice(&numbers, stream)?;
        // The copy reads `numbers`: it has to be through before they go.
        ops_mem::stream_sync(stream)?;
        Ok(Self {
            row_numbers,
            max_rows: max_step_rows,
            table,
        })
    }

    /// A buffer for the rows of steps of up to `rows` positions.
    pub(crate) fn alloc_step_rows(&self, sess: &Session, rows: usize) -> Result<DeviceBuffer> {
        ensure!(
            rows <= self.max_rows,
            "a step of {rows} positions is longer than the {} that cos/sin rows are numbered for",
            self.max_rows
        );
        Ok(sess.alloc_buffer(rows * self.row_bytes()?)?)
    }

    /// Computes the rows of the `num` positions at `positions` into `rows` (from `alloc_step_rows`)
    /// on `stream`, ahead of the kernels that follow on it, and returns what these read.
    pub(crate) fn fill_step(
        &self,
        positions: DevicePtr,
        num: i32,
        rows: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<StepRope> {
        let count = usize::try_from(num)?;
        // A buffer of `alloc_step_rows` holds no more rows than are numbered.
        ensure!(
            count * self.row_bytes()? <= rows.len(),
            "a step of {count} positions does not fit the buffer for its cos/sin rows ({} B)",
            rows.len()
        );
        ops_attn::rope_fill_fp64_rows(
            DeviceMutPtr::from_buf(rows),
            positions,
            num,
            &self.table,
            stream,
        )?;
        Ok(StepRope {
            cos_sin_cache: DevicePtr::from_buf(rows),
            positions: DevicePtr::from_buf(&self.row_numbers),
        })
    }

    /// Bytes of the cos/sin row of one position.
    fn row_bytes(&self) -> Result<usize> {
        Ok(usize::try_from(self.table.rotary_dim)? * 4)
    }
}

#[cfg(test)]
#[path = "rope_tests.rs"]
mod card_tests;
