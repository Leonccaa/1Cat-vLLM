// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

/// Fixed groups counted backwards from the end of each layer's QSA storage.
/// Keep both capture dummy blocks (hot and virtual) outside every group.
#[derive(Default)]
pub(super) struct Groups {
    pub(super) width: usize,
    live: Vec<usize>,
    changed: Vec<usize>,
    returned: u64,
    reloaned: u64,
}

impl Groups {
    pub(super) fn new(cfg: &TieredKvConfig, page: usize, layers: usize) -> Self {
        let bytes = cfg.loan_block_bytes;
        if bytes == 0 || !bytes.is_multiple_of(16) || layers > 63 {
            return Self::default();
        }
        let width = (page + 8).div_ceil(bytes);
        let count = cfg
            .total_virtual_blocks
            .saturating_sub(cfg.l1_hot_virtual_blocks + 1)
            / width;
        if count == 0 {
            return Self::default();
        }
        info!(width, groups = count, "enabled read-only QSA index loans");
        Self {
            width,
            live: vec![0; count],
            ..Self::default()
        }
    }

    pub(super) fn len(&self) -> usize {
        self.live.len()
    }

    // The scheduler emits a zero generation only after the last user,
    // including cached prefixes and pending copies, releases a block.
    pub(super) fn update(&mut self, reverse_block: usize, was_live: bool, live: bool) {
        if was_live == live {
            return;
        }
        let group = reverse_block / self.width;
        let Some(n) = self.live.get_mut(group) else {
            return;
        };
        if live {
            *n += 1;
            if *n == 1 {
                self.changed.push(group);
                self.returned += 1;
            }
        } else {
            *n -= 1;
            if *n == 0 {
                self.changed.push(group);
                self.reloaned += 1;
            }
        }
    }

    // Reset only groups that crossed zero. Even 0 -> busy -> 0 in the
    // same batch must clear every layer's valid bit before publication.
    pub(super) fn sync(
        &mut self,
        buf: &DeviceBuffer,
        offset: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.changed.sort_unstable();
        self.changed.dedup();
        for run in self
            .changed
            .chunk_by(|a, b| *b == *a + 1 && (self.live[*a] == 0) == (self.live[*b] == 0))
        {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf_offset(buf, (offset + run[0]) * 8),
                if self.live[run[0]] == 0 { 0 } else { 0xff },
                run.len() * 8,
                stream,
            )?;
        }
        self.changed.clear();
        Ok(())
    }
}

impl TieredKvShared {
    pub(crate) fn enable_index_loans(
        &mut self,
        indices: &[DeviceBuffer],
        block_bytes: usize,
    ) -> Result<()> {
        if self.loan_stride == 0 {
            return Ok(());
        }
        anyhow::ensure!(indices.len() == self.num_layers);
        let n = self.total_virtual_blocks;
        for buf in indices {
            anyhow::ensure!(buf.len() >= (n + 1) * block_bytes);
            self.loan_index_ends
                .push(DeviceMutPtr::from_buf_offset(buf, n * block_bytes));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_borrow_requires_every_member_and_excludes_capture_dummies() {
        let cfg = TieredKvConfig {
            total_virtual_blocks: 101,
            l1_hot_virtual_blocks: 34,
            max_step_tokens: 4096,
            max_miss_capacity: 1024,
            loan_block_bytes: 256,
        };
        // [35, 68), [68, 101). Block 34 is the hot capture dummy.
        let mut g = Groups::new(&cfg, 8320, 12);
        assert_eq!((g.width, g.len()), (33, 2));
        g.update(100 - 34, false, true);
        assert!(g.changed.is_empty());
        g.update(100 - 35, false, true);
        g.update(100 - 67, false, true);
        g.update(100 - 68, false, true);
        assert_eq!(g.changed, [1, 0]);
        g.changed.clear();
        // Release one member, leave an active prefix at block 67.
        g.update(100 - 35, true, false);
        g.update(100 - 67, true, true);
        assert!(g.changed.is_empty());
        g.update(100 - 67, true, false);
        assert_eq!(g.changed, [1]);
        g.changed.clear();
        // A whole allocate/free cycle within one batch must clear old tags.
        g.update(100 - 67, false, true);
        g.update(100 - 67, true, false);
        assert_eq!(g.changed, [1, 1]);
        assert_eq!(g.live, [1, 0]);
        g.update(100 - 68, true, false);
        assert_eq!((g.returned, g.reloaned), (3, 3));
        assert_eq!(g.live, [0, 0]);
    }

    #[test]
    fn group_counts_match_full_rescan_after_shuffled_reuse() {
        let mut cfg = TieredKvConfig {
            total_virtual_blocks: 305,
            l1_hot_virtual_blocks: 17,
            max_step_tokens: 4096,
            max_miss_capacity: 1024,
            loan_block_bytes: 256,
        };
        assert_eq!(Groups::new(&cfg, 8320, 64).len(), 0);
        for bytes in [0, 132, 264, 256, 512, 1024] {
            cfg.loan_block_bytes = bytes;
            let mut g = Groups::new(&cfg, 8320, 12);
            if bytes == 0 || bytes % 16 != 0 {
                assert_eq!(g.len(), 0);
                continue;
            }
            let mut live = vec![false; cfg.total_virtual_blocks];
            let mut seed = 99u64;
            for _ in 0..1000 {
                g.changed.clear();
                for _ in 0..64 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let vb = ((seed >> 16) as usize) % live.len();
                    g.update(live.len() - vb - 1, live[vb], seed & 4 != 0);
                    live[vb] = seed & 4 != 0;
                }
                for (i, &count) in g.live.iter().enumerate() {
                    let end = live.len() - i * g.width;
                    assert_eq!(
                        count,
                        live[end - g.width..end].iter().filter(|x| **x).count()
                    );
                }
            }
        }
    }
}
