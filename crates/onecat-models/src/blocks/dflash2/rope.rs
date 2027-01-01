// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
//! Where the cos/sin rows of the drafter's positions come from. A family whose target table holds
//! the very same rows lends it (`SharedDFlash2Rope`), and the drafter reads it with the positions.
//! Without it the drafter keeps no table of its own: a table of every position up to the context
//! costs `context * head_dim * 4` bytes, which a long context cannot spare, while a step reads
//! only the rows of its own positions. Those are computed when the step runs, bit for bit the
//! table's rows (`onecat_ops::attention::rope_fill_fp64_rows`), and the kernels that read them
//! take the row numbers in place of the positions.

use std::sync::Arc;

use anyhow::{Result, ensure};
use onecat_ops::attention::{self as ops_attn, RopeFp64Table};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

/// Exact identity for the plain FP64-initialized, FP32 stored rotary table.
/// A different RoPE representation or initializer must not use this key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RopeTableKey {
    device: i32,
    max_pos: usize,
    head_dim: i32,
    theta_bits: u64,
    scale_bits: u64,
}

impl RopeTableKey {
    pub(crate) fn new(device: i32, max_pos: usize, head_dim: i32, theta: f64, scale: f64) -> Self {
        Self {
            device,
            max_pos,
            head_dim,
            theta_bits: theta.to_bits(),
            scale_bits: scale.to_bits(),
        }
    }

    fn bytes(self) -> Option<usize> {
        self.max_pos
            .checked_mul(usize::try_from(self.head_dim).ok()?)?
            .checked_mul(4)
    }
}

/// Owns a reference to an already initialized same-device rotary table.
/// The caller and drafter use the same stream during initialization and retain the table
/// through all captured graphs via Arc ownership. Neither path writes it after creation.
pub(crate) struct SharedDFlash2Rope {
    pub(crate) buffer: Arc<DeviceBuffer>,
    pub(crate) key: RopeTableKey,
}

impl SharedDFlash2Rope {
    pub(crate) fn into_matching(self, key: RopeTableKey) -> Option<Arc<DeviceBuffer>> {
        (self.key == key && key.bytes() == Some(self.buffer.len())).then_some(self.buffer)
    }
}

/// The cos/sin rows of the drafter's positions.
pub enum DFlash2Rope {
    /// The target's table, lent by the family.
    Shared(Arc<DeviceBuffer>),
    /// No table: the rows of a step are computed into a buffer of the step's owner
    /// (`alloc_step_rows`).
    PerStep(RopeRowSource),
}

/// What the rows of a step are computed from.
pub struct RopeRowSource {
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
    /// The rows for positions below `max_position`: the `lent` table, or else the source of the
    /// rows of steps of up to `max_step_rows` positions.
    pub(crate) fn init(
        sess: &Session,
        lent: Option<Arc<DeviceBuffer>>,
        max_position: usize,
        max_step_rows: usize,
        rotary_dim: i32,
        theta: f64,
        stream: OnecatStream,
    ) -> Result<Self> {
        if let Some(table) = lent {
            return Ok(Self::Shared(table));
        }
        // The drafter's positions are not YaRN-scaled.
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
        Ok(Self::PerStep(RopeRowSource {
            row_numbers,
            max_rows: max_step_rows,
            table,
        }))
    }

    /// A buffer for the rows of steps of up to `rows` positions; empty where a lent table holds
    /// the rows of every position.
    pub(crate) fn alloc_step_rows(&self, sess: &Session, rows: usize) -> Result<DeviceBuffer> {
        let bytes = match self {
            Self::Shared(_) => 0,
            Self::PerStep(source) => {
                ensure!(
                    rows <= source.max_rows,
                    "a step of {rows} positions is longer than the {} the drafter's cos/sin rows \
                     are numbered for",
                    source.max_rows
                );
                rows * source.row_bytes()?
            }
        };
        Ok(sess.alloc_buffer(bytes)?)
    }

    /// What the kernels of a step over the `num` positions at `positions` read. Without a table
    /// their rows are computed into `rows` (from `alloc_step_rows`) on `stream`, ahead of the
    /// kernels that follow on it.
    pub(crate) fn fill_step(
        &self,
        positions: DevicePtr,
        num: i32,
        rows: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<StepRope> {
        let source = match self {
            Self::Shared(table) => {
                return Ok(StepRope {
                    cos_sin_cache: DevicePtr::from_buf(table),
                    positions,
                });
            }
            Self::PerStep(source) => source,
        };
        let count = usize::try_from(num)?;
        // A buffer of `alloc_step_rows` holds no more rows than are numbered.
        ensure!(
            count * source.row_bytes()? <= rows.len(),
            "a step of {count} positions does not fit the buffer for its cos/sin rows ({} B)",
            rows.len()
        );
        ops_attn::rope_fill_fp64_rows(
            DeviceMutPtr::from_buf(rows),
            positions,
            num,
            &source.table,
            stream,
        )?;
        Ok(StepRope {
            cos_sin_cache: DevicePtr::from_buf(rows),
            positions: DevicePtr::from_buf(&source.row_numbers),
        })
    }
}

impl RopeRowSource {
    /// Bytes of the cos/sin row of one position.
    fn row_bytes(&self) -> Result<usize> {
        Ok(usize::try_from(self.table.rotary_dim)? * 4)
    }
}

#[cfg(test)]
mod tests {
    use super::RopeTableKey;

    #[test]
    fn shared_dflash2_rope_identity_requires_exact_geometry_and_bits() {
        let k = RopeTableKey::new(0, 768_000, 128, 10_000.0, 1.0);
        assert_eq!(k, RopeTableKey::new(0, 768_000, 128, 10_000.0, 1.0));
        assert_ne!(k, RopeTableKey::new(1, 768_000, 128, 10_000.0, 1.0));
        assert_ne!(k, RopeTableKey::new(0, 767_999, 128, 10_000.0, 1.0));
        assert_ne!(k, RopeTableKey::new(0, 768_000, 64, 10_000.0, 1.0));
        assert_ne!(
            k,
            RopeTableKey::new(
                0,
                768_000,
                128,
                f64::from_bits(10_000.0f64.to_bits() + 1),
                1.0
            )
        );
        assert_ne!(k, RopeTableKey::new(0, 768_000, 128, 10_000.0, 0.5));
        assert_eq!(k.bytes(), Some(375 * 1024 * 1024));
        assert_eq!(
            RopeTableKey::new(0, 655_360, 128, 10_000.0, 1.0).bytes(),
            Some(320 * 1024 * 1024)
        );
        assert_eq!(
            RopeTableKey::new(0, usize::MAX, 128, 10_000.0, 1.0).bytes(),
            None
        );
    }
}

#[cfg(test)]
#[path = "rope_tests.rs"]
mod card_tests;
