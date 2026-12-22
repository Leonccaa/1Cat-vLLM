// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::HybridPrefixCache;

impl HybridPrefixCache {
    /// Pins a cached checkpoint so LRU eviction will not reclaim it while in flight.
    pub fn pin(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.ref_count = e.ref_count.saturating_add(1);
            e.lru_tick = t;
            true
        } else {
            false
        }
    }

    /// A handoff prevents eviction without counting as evidence of a fork.
    pub fn hold(&mut self, block_hash: u64) {
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.ref_count += 1;
            e.holds += 1;
        }
    }

    pub fn release_hold(&mut self, block_hash: u64) {
        if let Some(e) = self.entries.get_mut(&block_hash)
            && e.holds != 0
        {
            e.holds -= 1;
            e.ref_count -= 1;
        }
    }

    /// Releases one pin reference on a cached checkpoint.
    pub fn unpin(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.ref_count = e.ref_count.saturating_sub(1).max(e.holds);
            e.lru_tick = t;
            true
        } else {
            false
        }
    }

    /// Pins a checkpoint whose own copy has not run yet, so that nothing reads or reuses its slot.
    /// Unlike [`Self::pin`] this is no sign of a second reader.
    pub fn pin_for_save(&mut self, block_hash: u64) -> bool {
        let pinned = self.pin(block_hash);
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.save_pins += 1;
        }
        pinned
    }

    /// Releases one [`Self::pin_for_save`].
    pub fn unpin_saved(&mut self, block_hash: u64) -> bool {
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.save_pins = e.save_pins.saturating_sub(1);
        }
        self.unpin(block_hash)
    }
}
