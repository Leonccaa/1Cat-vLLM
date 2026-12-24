// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use crate::{NodeId, PagedKvPool, PrefixKey};

/// An immutable canonical chain held independently of the producing sequence.
#[must_use = "release the prefix source after the last reader finishes"]
pub struct PrefixSource {
    blocks: Vec<i32>,
    leaf: NodeId,
}

impl PrefixSource {
    pub fn blocks(&self) -> &[i32] {
        &self.blocks
    }

    /// Count a canonical shared block once if both saves together free it.
    pub fn reclaimable_blocks(&self, pool: &PagedKvPool, other: Option<&Self>) -> usize {
        let refs = |id: i32| pool.blocks[id as usize].ref_count;
        let private = |ids: &[i32]| ids.iter().filter(|&&id| refs(id) == 1).count();
        let mut total = private(&self.blocks);
        if let Some(b) = other {
            total += private(&b.blocks);
            total += self
                .blocks
                .iter()
                .zip(&b.blocks)
                .filter(|&(a, b)| a == b && refs(*a) == 2)
                .count();
        }
        total
    }

    pub fn release(self, pool: &mut PagedKvPool) {
        pool.radix.dec_lock_ref(self.leaf);
        for id in self.blocks {
            pool.release_block(id);
        }
    }
}

impl PagedKvPool {
    /// Retains exactly the sequence's completed canonical prefix. The Radix
    /// lock protects the chain from eviction, including state-unit eviction.
    pub fn hold_prefix_source(&mut self, seq_id: u64, key: &PrefixKey) -> Option<PrefixSource> {
        let seq = self.seqs.get(&seq_id)?;
        if key.is_empty() || key.len() > seq.hashed_blocks {
            return None;
        }
        let hit = self.radix.match_and_pin(key.as_slice(), key.len());
        let leaf = hit.last_node?;
        if hit.blocks != seq.block_table[..key.len()] {
            self.radix.dec_lock_ref(leaf);
            return None;
        }
        for &id in &hit.blocks {
            self.inc_block_ref(id);
        }
        Some(PrefixSource {
            blocks: hit.blocks,
            leaf,
        })
    }
}
