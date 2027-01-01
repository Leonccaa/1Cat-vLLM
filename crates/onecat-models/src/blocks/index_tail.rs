// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

// Each layer owns a zeroed index buffer. A group holds a compact page and
// its generation tag. Groups count backwards from (but exclude) the virtual
// dummy. The initial high-water mark also excludes the hot capture dummy.
pub(super) struct IndexTail {
    pub(super) ends: Vec<DeviceMutPtr>,
    pub(super) stride: i32,
    pub(super) limit: DeviceBuffer,
    width: usize,
}

fn remaining(total: usize, highest: usize, width: usize) -> usize {
    total.saturating_sub(highest + 1) / width
}

impl TieredKvShared {
    pub(crate) fn attach_index_tail(
        &mut self,
        sess: &Session,
        indices: &[DeviceBuffer],
        block_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let total = self.total_virtual_blocks;
        let width = (self.compact_page_bytes + 8).div_ceil(block_bytes);
        let count = remaining(total, self.l1_hot_virtual_blocks, width);
        if count == 0 {
            return Ok(());
        }
        let end = total * block_bytes;
        anyhow::ensure!(indices.len() == self.num_layers && indices.iter().all(|b| b.len() > end));
        let limit = sess.alloc_buffer(4)?;
        let count = u32::try_from(count)?;
        limit.copy_from_host_slice(&[count], stream)?;
        self.state
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .tail_groups = count;
        self.index_tail = Some(IndexTail {
            ends: indices
                .iter()
                .map(|b| DeviceMutPtr::from_buf_offset(b, end))
                .collect(),
            stride: (width * block_bytes).try_into()?,
            limit,
            width,
        });
        info!(
            width,
            count, "using untouched QSA index tail for sealed KV reads"
        );
        Ok(())
    }
}

impl IndexTail {
    // Use the same stream as the generation updates. Captured graphs read
    // the fixed device address, including on the step that claims a group.
    pub(super) fn retire(
        &self,
        current: &mut u32,
        total: usize,
        highest: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let next = remaining(total, highest, self.width) as u32;
        if next < *current {
            self.limit.copy_from_host_slice(&[next], stream)?;
            *current = next;
        }
        Ok(())
    }
}

#[test]
fn complete_groups_exclude_both_dummies_and_retire_on_first_touch() {
    let width = (8320usize + 8).div_ceil(256);
    assert_eq!(width, 33);
    assert_eq!(remaining(101, 34, width), 2);
    assert_eq!(remaining(101, 35, width), 1);
    assert_eq!(remaining(101, 67, width), 1);
    assert_eq!(remaining(101, 68, width), 0);
    assert_eq!(remaining(101, 100, width), 0);
}
