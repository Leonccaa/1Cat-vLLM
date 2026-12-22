// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Copy plans for page-aligned draft checkpoints. A window uses global native
//! block numbers on every rank, independent of DCP and QSA index deduplication.

/// Fixed-width slots in a snapshot's state payload. Pass the complete native
/// table up to the endpoint, without preallocated or speculative tail blocks.
/// On restore, only the suffix after 'shared' is writable. On save, every
/// source must be valid, including pages shared with another RAM record.
#[derive(Clone, Copy)]
pub struct DraftWindow {
    pub pages: usize,
}

impl DraftWindow {
    pub fn save(self, table: &[i32], valid: impl Fn(i32) -> bool) -> Option<Vec<i32>> {
        self.ready(table, valid).then(|| self.blocks(table))
    }

    pub fn restore(
        self,
        table: &[i32],
        shared: usize,
        valid: impl Fn(i32) -> bool,
    ) -> Option<Vec<i32>> {
        let private = table.get(shared..)?;
        // An earlier long restore can leave older native blocks without draft
        // data. Fall back instead of overwriting a potentially live reader.
        if table
            .iter()
            .enumerate()
            .rev()
            .take(self.pages)
            .any(|(i, &id)| id < 0 || (i < shared && !valid(id)))
        {
            return None;
        }
        Some(self.blocks(private))
    }

    /// Check the winning blocks before native canonicalization. The caller
    /// verifies each block against the current allocation and draft coverage.
    pub fn ready(self, table: &[i32], valid: impl Fn(i32) -> bool) -> bool {
        table
            .iter()
            .rev()
            .take(self.pages)
            .all(|&id| id >= 0 && valid(id))
    }

    fn blocks(self, table: &[i32]) -> Vec<i32> {
        let count = self.pages.min(table.len());
        let mut blocks = vec![-1; self.pages];
        blocks[self.pages - count..].copy_from_slice(&table[table.len() - count..]);
        blocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_is_right_aligned_and_only_private_targets_are_written() {
        let window = DraftWindow { pages: 4 };
        let ids = [70_000, 11, 800, 31, 70_006, 1];
        assert_eq!(
            window.save(&ids[..2], |_| true).unwrap(),
            [-1, -1, 70_000, 11]
        );
        assert_eq!(window.save(&ids, |_| true).unwrap(), [800, 31, 70_006, 1]);
        for shared in 0..=ids.len() {
            let targets = window
                .restore(&ids, shared, |id| ids[..shared].contains(&id))
                .unwrap();
            let expected: Vec<_> = (2..6)
                .map(|i| if i < shared { -1 } else { ids[i] })
                .collect();
            assert_eq!(targets, expected);
        }
        assert_eq!(
            window.restore(&ids[..2], 1, |_| true).unwrap(),
            [-1, -1, -1, 11]
        );
        assert!(window.restore(&ids, 7, |_| true).is_none());
        assert!(window.restore(&[-1], 0, |_| true).is_none());
    }

    #[test]
    fn a_long_restore_does_not_validate_an_older_draft_window() {
        let window = DraftWindow { pages: 128 };
        let long: Vec<i32> = (0..4096).collect();
        let restored = window.restore(&long, 0, |_| false).unwrap();
        let valid = |id| restored.contains(&id);
        let short = &long[..1024];
        assert!(window.ready(&long, valid));
        assert!(window.restore(short, short.len(), valid).is_none());
        assert!(window.save(short, valid).is_none());
        assert!(!window.ready(short, valid));
        assert!(window.restore(short, short.len() - 128, valid).is_some());
        let mut canonical = long.clone();
        canonical[4095] = 8192;
        assert!(!window.ready(&canonical, valid));
    }
}
