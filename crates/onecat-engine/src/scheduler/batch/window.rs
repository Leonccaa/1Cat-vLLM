// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::ContinuousScheduler;

// QSA selects up to 2048 / 16 history pages plus the forced tail page per query.
const QSA_TOPK_PAGES: usize = 129;

pub(super) fn main_window_pages(end: usize, queries: usize, block_size: usize) -> usize {
    // Dense reads are within the top-k cutoff and charge every visible page.
    // Counting global pages without deduplication bounds even a skewed DCP owner.
    end.div_ceil(block_size)
        .min(queries.saturating_mul(QSA_TOPK_PAGES))
}

impl ContinuousScheduler {
    /// Charge the window only after native KV reservation succeeds.
    pub(super) fn try_ensure_main_kv(
        &mut self,
        window: &mut Option<usize>,
        seq_id: u64,
        start: usize,
        count: usize,
    ) -> Option<Vec<i32>> {
        let next = match *window {
            Some(left) => Some(left.checked_sub(main_window_pages(
                start + count,
                count,
                self.kv_pool.block_size(),
            ))?),
            None => None,
        };
        if !self.can_ensure_kv(seq_id, start, count) {
            self.hostkv.as_ref()?;
            let need = self.extra_kv_blocks_needed(seq_id, start, count);
            self.hostkv_make_native_space(need);
            if !self.can_ensure_kv(seq_id, start, count) {
                return None;
            }
        }
        let slots = self.ensure_kv_slots(seq_id, start, count).ok()?;
        *window = next;
        Some(slots)
    }
}
