// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::Qwen4MoeRank;
use crate::blocks::TieredKvShared;

use anyhow::Result;
use onecat_ops::{OnecatStream, Session};

impl Qwen4MoeRank {
    pub(super) fn sync_tiered_kv_state_impl(
        &mut self,
        sess: &Session,
        dirty_generations: &[(i32, u64)],
        overflow_active: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref tkv) = self.shared.tiered_kv else {
            return Ok(());
        };
        let prev = tkv.is_overflow_active();
        tkv.sync_state(
            sess,
            &self.shared.kv_arena,
            dirty_generations,
            overflow_active,
            stream,
        )?;
        if let Some(mtp) = self.shared.mtp.as_deref()
            && let Some(draft) = &mtp.tiered_kv
        {
            draft.sync_state(
                sess,
                &mtp.kv_arena,
                dirty_generations,
                overflow_active,
                stream,
            )?;
        }
        // When crossing between Fast Path and Active Overflow, active_dummy_kv_block() changes,
        // so invalidate cached DFlash2/MTP block-table diffs cleanly.
        if prev != overflow_active {
            if let Some(ref mut df) = self.dflash2 {
                df.invalidate_bt_cache();
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.invalidate_bt_cache();
            }
        }
        Ok(())
    }

    pub(super) fn active_kv_host_bytes_impl(&self) -> usize {
        let sh = &self.shared;
        let draft = sh.mtp.as_ref().and_then(|m| m.tiered_kv.as_ref());
        if let Some(pages) = sh.tiered_kv.as_ref().and_then(|t| t.pages.as_ref()) {
            // Target and MTP share a single page-aligned allocation.
            return pages.registered_bytes();
        }
        sh.tiered_kv
            .iter()
            .chain(draft)
            .map(TieredKvShared::host_bytes)
            .sum()
    }

    pub(super) fn stripe_layout(&self) -> Option<crate::RamStripeLayout> {
        let tier = self.shared.tiered_kv.as_ref()?;
        let draft = self.shared.mtp.as_ref()?.tiered_kv.as_ref()?;
        Some(crate::RamStripeLayout {
            body_bytes: tier.host_bytes_per_virtual_block() + draft.host_bytes_per_virtual_block(),
            index_bytes: self.kv_block_host_layout().qsa_idx_bytes,
            active_registered_bytes: tier.pages.as_ref().map_or_else(
                || tier.registered_bytes() + draft.registered_bytes(),
                |p| p.registered_bytes(),
            ),
            pages: tier.pages.clone(),
        })
    }
}
