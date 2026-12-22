// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Target blocks for a Host KV restore, each on the DCP owner that held the saved block.

use anyhow::{Result, bail};

use crate::PagedKvPool;

/// Appends one whole block per entry of `owners` to the temporary sequence `seq_id`.
///
/// `owners` lists only the blocks missing after the native match, in logical order. Entry
/// `i` is the owner (`physical id % dcp_size`) that held the saved copy of logical block
/// `matched + i`. It need not equal `(matched + i) % dcp_size`, because native allocation
/// can fall back to another owner. An empty list means the match already covers the boundary.
///
/// The sequence must be exactly as registered: every block matched and no tail.
///
/// Allocation never falls back to another owner. The block table and length change only once
/// every block is allocated. On error the new blocks are released and the sequence keeps its
/// matched chain. Insufficient owner capacity is rejected before any eviction.
/// Run the usual eviction sync after allocation.
pub fn append_blocks_on_owners(
    pool: &mut PagedKvPool,
    seq_id: u64,
    owners: &[usize],
) -> Result<()> {
    let Some(seq) = pool.seqs.get(&seq_id) else {
        bail!("unknown sequence {seq_id} in PagedKvPool");
    };
    let matched = seq.block_table.len();
    if seq.hashed_blocks != matched || seq.committed_len != matched * pool.block_size {
        bail!(
            "sequence {seq_id} is not at its matched boundary: {matched} blocks, {} matched, {} tokens",
            seq.hashed_blocks,
            seq.committed_len
        );
    }
    // A failed restore cannot roll back evicted prefixes. Check all owners
    // before taking the first block. Only scan a shard when its free list
    // falls short, stopping as soon as we have found enough reclaimable IDs.
    let mut needed = vec![0usize; pool.dcp_size];
    for &owner in owners {
        let Some(count) = needed.get_mut(owner) else {
            bail!("DCP owner {owner} is out of range for {}", pool.dcp_size);
        };
        *count += 1;
    }
    for (owner, count) in needed.into_iter().enumerate() {
        let deficit = count.saturating_sub(pool.free_unhashed_shards[owner].len());
        if deficit > 0
            && pool
                .blocks
                .iter()
                .skip(owner)
                .step_by(pool.dcp_size)
                .filter(|block| block.in_radix && block.ref_count == 0)
                .take(deficit)
                .count()
                < deficit
        {
            bail!("not enough blocks on DCP owner {owner} for restore of {count} blocks");
        }
    }

    let mut fresh = Vec::with_capacity(owners.len());
    for &owner in owners {
        match pool.alloc_block_with_exact_parity(owner) {
            Ok(id) => fresh.push(id),
            Err(error) => {
                fresh.into_iter().for_each(|id| pool.release_block(id));
                return Err(error);
            }
        }
    }
    let Some(seq) = pool.seqs.get_mut(&seq_id) else {
        bail!("unknown sequence {seq_id} in PagedKvPool");
    };
    seq.block_table.extend(fresh);
    seq.committed_len = seq.block_table.len() * pool.block_size;
    Ok(())
}

#[cfg(test)]
#[path = "hostkv_reserve_tests.rs"]
mod tests;
