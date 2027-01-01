// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::{
    ActiveRankState, RankCtx, execute_hicache_evicts_lockstep, execute_hicache_prefetches_lockstep,
    require_state_slab,
};
use anyhow::Result;
use onecat_kv::{HiCacheEvictOp, HiCachePrefetchOp, StateL2PromoteOp};
use onecat_ops::OnecatStream;

// The active pool copies KV through RAM. A state promotion can run on its own
// stream during that copy, provided the intervening work touches no checkpoints.
fn independent_kv_copy(
    evicts: &[HiCacheEvictOp],
    prefetches: &[HiCachePrefetchOp],
    tails: &[(i32, i32, i32)],
) -> bool {
    (!evicts.is_empty() || !prefetches.is_empty())
        && tails.is_empty()
        && evicts.iter().all(|op| op.gdn_snapshot_slot.is_none())
        && prefetches
            .iter()
            .all(|op| op.dst_gdn_snapshot_slot.is_none())
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn execute_prefix_transfers(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    evicts: &[HiCacheEvictOp],
    prefetches: &[HiCachePrefetchOp],
    promotes: &[StateL2PromoteOp],
    tails: &[(i32, i32, i32)],
    released: &[i32],
    stream: OnecatStream,
) -> Result<()> {
    let overlap = !promotes.is_empty()
        && st.runner.tiered_kv_overflow_active()
        && independent_kv_copy(evicts, prefetches, tails);
    if overlap {
        let slab = require_state_slab(st.state_slab.as_ref())?;
        slab.enqueue_promotes(st.runner.as_ref(), promotes, stream)?;
    }
    // Eviction and prefetch can refer to the same virtual block. Keep them
    // ordered, even when a checkpoint is arriving on the other stream.
    execute_hicache_evicts_lockstep(ctx, st, evicts, stream)?;
    if !tails.is_empty() {
        st.runner.save_state_tails(tails, stream)?;
    }
    if !released.is_empty() {
        // These are request slots. Promotions target the separate prefix slots.
        st.runner.release_gdn_slots(released);
    }
    execute_hicache_prefetches_lockstep(ctx, st, prefetches, stream)?;
    if !promotes.is_empty() {
        let slab = require_state_slab(st.state_slab.as_ref())?;
        if !overlap {
            slab.enqueue_promotes(st.runner.as_ref(), promotes, stream)?;
        }
        slab.wait_promotes(stream)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_checkpoint_can_arrive_during_kv_reuse_but_not_another_state_transfer() {
        use super::{HiCacheEvictOp, HiCachePrefetchOp, independent_kv_copy};
        let mut save = HiCacheEvictOp {
            block_hash: 1,
            l1_block_id: 2,
            l2_slot_id: 3,
            gdn_snapshot_slot: None,
            src_state_slab_slot: None,
        };
        let mut load = HiCachePrefetchOp {
            block_hash: 4,
            dst_l1_block_id: 2,
            l2_slot_id: 5,
            dst_gdn_snapshot_slot: None,
        };
        assert!(independent_kv_copy(&[save], &[load], &[]));
        assert!(independent_kv_copy(&[], &[load], &[]));
        assert!(independent_kv_copy(&[save], &[], &[]));
        assert!(!independent_kv_copy(&[], &[], &[]));
        assert!(!independent_kv_copy(&[save], &[load], &[(1, 2, 3)]));
        save.gdn_snapshot_slot = Some(7);
        assert!(!independent_kv_copy(&[save], &[load], &[]));
        load.dst_gdn_snapshot_slot = Some(8);
        assert!(!independent_kv_copy(&[], &[load], &[]));
    }
}
