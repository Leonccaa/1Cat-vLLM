// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Host KV prefix checkpoints of one Qwen4 rank: GDN and raw-K states, PLE, the active
//! drafter, and the QSA index pages of the main and native MTP layers.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_hostkv::snapshot::CopyResult;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream, Session};

use super::Qwen4MoeRank;
use super::hicache::{decode_ngram_ctx, encode_ngram_ctx};
use super::hostkv_snapshot_draft::DraftWindow;
use super::shared::Qwen4Shared;
use crate::hostkv_snapshot::{self, SnapshotSource, StatePiece};
use crate::{
    HostKvSnapshotBatch, HostKvSnapshotConfig, HostKvSnapshotLayout, HostKvSnapshotReply,
    HostKvSnapshotRunner,
};

/// GDN and draft windows live in the physical slot behind a snapshot. Raw-K rings and PLE
/// use its logical number, as `save_recurrent_slots_shared` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Numbering {
    Logical,
    Physical,
}

/// One buffer holding a fixed-size part of every slot.
#[derive(Clone, Copy, Debug)]
struct StatePart {
    base: DeviceMutPtr,
    slot_bytes: usize,
    slots: usize,
    numbering: Numbering,
}

impl StatePart {
    fn of(buf: &DeviceBuffer, slot_bytes: usize, numbering: Numbering) -> Self {
        Self {
            base: DeviceMutPtr::from_buf(buf),
            slot_bytes,
            slots: buf.len().checked_div(slot_bytes).unwrap_or(0),
            numbering,
        }
    }

    fn at(&self, logical: usize, physical: usize) -> Result<StatePiece> {
        let slot = match self.numbering {
            Numbering::Logical => logical,
            Numbering::Physical => physical,
        };
        ensure!(
            slot < self.slots,
            "Host KV snapshot slot {slot} exceeds a state buffer of {} slots",
            self.slots
        );
        Ok(StatePiece {
            gpu: Some(self.base.byte_add(slot * self.slot_bytes)),
            bytes: self.slot_bytes,
        })
    }
}

/// Keeps every GPU range alive for the copy threads.
struct Qwen4SnapshotSource {
    shared: Arc<Qwen4Shared>,
    parts: Vec<StatePart>,
    draft: Option<DraftWindow>,
    index: Vec<DeviceMutPtr>,
    layout: HostKvSnapshotLayout,
}

impl Qwen4MoeRank {
    fn hostkv_snapshot_source(&self) -> Result<Qwen4SnapshotSource> {
        let sh = &self.shared;
        ensure!(
            sh.has_qsa_indexer && sh.k_idx_caches.len() == sh.qsa_raw_k_rings.len(),
            "Host KV snapshots need the QSA index of every KV layer"
        );
        ensure!(
            sh.tiered_kv.is_none(),
            "Host KV snapshots exclude the tiered KV backend"
        );
        let mtp = sh.mtp.as_deref();
        ensure!(
            mtp.is_none_or(|m| m.k_idx_caches.len() == m.layers.len()
                && m.qsa_raw_k_rings.len() == m.layers.len()),
            "Host KV snapshots need the QSA index of every native MTP layer"
        );

        let gdn = &sh.gdn_pool;
        let mut parts = Vec::new();
        for layer in &gdn.layers {
            for (buf, bytes) in [
                (&layer.conv_state, gdn.conv_slot_bytes),
                (&layer.ssm_state, gdn.ssm_slot_bytes),
            ] {
                parts.push(StatePart::of(buf, bytes, Numbering::Physical));
            }
        }
        let rings = sh
            .qsa_raw_k_rings
            .iter()
            .chain(mtp.into_iter().flat_map(|m| &m.qsa_raw_k_rings));
        parts.extend(rings.map(|b| StatePart::of(b, sh.qsa_ring_slot_bytes, Numbering::Logical)));
        if let Some(ple) = &sh.ple {
            parts.push(StatePart::of(
                &ple.conv_state,
                ple.conv_slot_bytes,
                Numbering::Logical,
            ));
        }
        let mut window = None;
        if let Some(draft) = &self.dflash2 {
            if let Some(ring) = &draft.ring {
                for (base, slot_bytes, slots) in ring.checkpoint_parts(&draft.shared)? {
                    parts.push(StatePart {
                        base,
                        slot_bytes,
                        slots,
                        numbering: Numbering::Physical,
                    });
                }
            } else {
                window = Some(DraftWindow::new(
                    &draft.shared,
                    sh.kv_arena.block_size as usize,
                    sh.kv_arena.usable_blocks,
                    sh.kv_arena.kv_codec_kind,
                )?);
            }
        }
        parts.retain(|part| part.slot_bytes != 0);

        // Bytes that one block's index rows occupy, not the allocation divided by blocks:
        // the buffer also holds the dummy block and may be padded.
        let width = self.kv_block_host_layout().qsa_idx_block_bytes;
        let index: Vec<_> = sh
            .k_idx_caches
            .iter()
            .chain(mtp.into_iter().flat_map(|m| &m.k_idx_caches))
            .collect();
        ensure!(
            width != 0
                && index
                    .iter()
                    .all(|buf| buf.len() / width > sh.kv_arena.usable_blocks),
            "Host KV snapshot index buffers are smaller than the block pool"
        );
        let host = usize::from(sh.ple.is_some()) * super::hicache::PLE_NGRAM_SLOT_BYTES;
        Ok(Qwen4SnapshotSource {
            layout: HostKvSnapshotLayout {
                state_bytes: parts.iter().map(|part| part.slot_bytes).sum::<usize>()
                    + window.as_ref().map_or(0, DraftWindow::bytes)
                    + host,
                draft_window_pages: window.as_ref().map_or(0, |w| w.pages),
                index_layers: index.len(),
                index_block_bytes_per_layer: width,
                index_page_bytes: index.len() * width,
            },
            index: index.into_iter().map(DeviceMutPtr::from_buf).collect(),
            parts,
            draft: window,
            shared: sh.clone(),
        })
    }
}

impl SnapshotSource<DeviceMutPtr> for Qwen4SnapshotSource {
    fn layout(&self) -> HostKvSnapshotLayout {
        self.layout
    }

    fn index(&self) -> (&[DeviceMutPtr], usize) {
        (&self.index, self.shared.kv_arena.usable_blocks)
    }

    fn state_parts(&self, slot: i32, draft_blocks: &[i32]) -> CopyResult<Vec<StatePiece>> {
        let gdn = &self.shared.gdn_pool;
        let logical = usize::try_from(slot).context("negative Host KV snapshot slot")?;
        if !(gdn.usable_slots + 1..gdn.total_slots).contains(&logical) {
            return Err(format!("slot {slot} is not a prefix snapshot slot").into());
        }
        if let Some(ple) = &self.shared.ple
            && logical >= ple.ngram_ctx.len()
        {
            return Err(format!("no PLE context for snapshot slot {slot}").into());
        }
        let physical = gdn.translate_slot(slot);
        if physical <= gdn.phys_dummy_slot {
            return Err(format!("snapshot slot {slot} maps outside the prefix pool").into());
        }
        let mut out = self
            .parts
            .iter()
            .map(|part| part.at(logical, physical as usize))
            .collect::<Result<Vec<_>>>()?;
        if let Some(draft) = &self.draft {
            draft.pieces(draft_blocks, &mut out)?;
        }
        Ok(out)
    }

    fn mapped_range(
        &self,
        layer: usize,
        range: std::ops::Range<usize>,
        visit: &mut dyn FnMut(&mut [u8]),
    ) -> CopyResult<()> {
        Ok(self
            .shared
            .hostkv
            .as_ref()
            .context("missing Host KV mapping")?
            .mapped_range(layer, range, visit)?)
    }

    fn host_state(&self, slot: i32) -> Vec<u8> {
        self.shared
            .ple
            .as_ref()
            .map_or_else(Vec::new, |ple| encode_ngram_ctx(ple.ctx_at(slot)).to_vec())
    }

    fn set_host_state(&self, slot: i32, state: &[u8]) -> CopyResult<()> {
        if let Some(ple) = &self.shared.ple {
            ple.set_ctx(slot, decode_ngram_ctx(state)?);
        }
        Ok(())
    }
}

impl HostKvSnapshotRunner for Qwen4MoeRank {
    fn layout(&self) -> Result<HostKvSnapshotLayout> {
        Ok(self.hostkv_snapshot_source()?.layout)
    }

    fn start(&mut self, sess: &Session, cfg: HostKvSnapshotConfig) -> Result<()> {
        ensure!(
            self.hostkv_snapshots.is_none(),
            "Host KV snapshots already run on this rank"
        );
        let source = Arc::new(self.hostkv_snapshot_source()?);
        self.hostkv_snapshots = Some(hostkv_snapshot::on_device(sess, source, cfg)?);
        Ok(())
    }

    fn submit(
        &mut self,
        sess: &Session,
        batch: HostKvSnapshotBatch,
        ready: OnecatStream,
        reply: HostKvSnapshotReply,
    ) {
        hostkv_snapshot::submit_after(self.hostkv_snapshots.as_ref(), sess, batch, ready, reply);
    }

    fn cancel(&self, batch_id: u64) {
        if let Some(io) = &self.hostkv_snapshots {
            io.cancel(batch_id);
        }
    }

    fn remove(&self, ids: &[u64]) {
        if let Some(io) = &self.hostkv_snapshots {
            io.remove(ids);
        }
    }

    fn stop(&mut self) -> Result<()> {
        self.hostkv_snapshots.take().map_or(Ok(()), |mut io| {
            io.close().map_err(anyhow::Error::from_boxed)
        })
    }
}

#[cfg(test)]
#[path = "hostkv_snapshot_tests.rs"]
mod tests;
