// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One table for target and native draft. A history slot contributes one
//! backing page on its owner. Rebinding a full page leaves a spare for the
//! next writable generation. No refcount is needed for private pages.
use anyhow::Result;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, HostMutPtr, HostPtr, OnecatStream, PinnedBuf, Session, mem,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub struct StripeLayout {
    pub body_bytes: usize,
    pub index_bytes: usize,
    pub active_registered_bytes: usize,
    pub pages: Option<Arc<RamPages>>,
}

#[derive(Default)]
struct Bindings {
    active: Vec<u64>,
    history: HashMap<u64, u64>,
    extra: HashMap<u64, usize>,
    free: Vec<u64>,
    // Generation deltas are delivered before the old generation's evictions.
    old: HashMap<usize, u64>,
}

impl Bindings {
    fn begin_dispatch(&mut self) {
        self.old.clear();
    }
    fn release(&mut self, addr: u64) {
        if let Some(n) = self.extra.get_mut(&addr) {
            *n -= 1;
            if *n == 0 {
                self.extra.remove(&addr);
            }
        } else {
            self.free.push(addr);
        }
    }

    fn detach(&mut self, pb: usize) -> Result<bool> {
        let page = self.active[pb];
        if !self.extra.contains_key(&page) {
            return Ok(false);
        }
        self.old.insert(pb, page);
        self.release(page);
        self.active[pb] = self
            .free
            .pop()
            .ok_or_else(|| anyhow::anyhow!("missing replacement RAM page"))?;
        Ok(true)
    }

    fn save(&mut self, ops: &[(usize, u64)]) -> Result<()> {
        // Capture all previous generations before recycling any destination
        // slot. An earlier eviction can replace a later source in this batch.
        for &(pb, _) in ops {
            if let Some(&page) = self.old.get(&pb) {
                *self.extra.entry(page).or_default() += 1;
            }
        }
        for &(pb, key) in ops {
            let page = self.old.get(&pb).copied().unwrap_or(self.active[pb]);
            let recycled = self.history.insert(key, page).unwrap_or(key);
            self.release(recycled);
        }
        for &(pb, _) in ops {
            if !self.old.contains_key(&pb) {
                self.active[pb] = self
                    .free
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("missing replacement RAM page"))?;
            }
        }
        Ok(())
    }

    fn restore(&mut self, pb: usize, key: u64) -> Result<()> {
        let page = *self
            .history
            .get(&key)
            .ok_or_else(|| anyhow::anyhow!("missing RAM history binding"))?;
        *self.extra.entry(page).or_default() += 1;
        self.release(self.active[pb]);
        self.active[pb] = page;
        Ok(())
    }

    // Only run at an actual role change, after the last reader. Removing
    // N keys leaves a spare outside the stripe for each distinct page still
    // in use. Rebind all aliases together, with no reverse map on save/restore.
    fn retire(
        &mut self,
        first: u64,
        stride: usize,
        rows: usize,
        bytes: usize,
    ) -> Result<(Vec<usize>, usize)> {
        // The first address skips the index header. End at the last body.
        let range = first..first + ((rows - 1) * stride + bytes) as u64;
        for row in 0..rows {
            if let Some(page) = self.history.remove(&(first + (row * stride) as u64)) {
                self.release(page);
            }
        }
        self.free.retain(|addr| !range.contains(addr));
        let mut destinations = vec![None; rows];
        let mut moved = 0;
        let mut changed = Vec::new();
        let active = self
            .active
            .iter_mut()
            .enumerate()
            .map(|(pb, page)| (Some(pb), page));
        let history = self.history.values_mut().map(|page| (None, page));
        for (id, page) in active.chain(history) {
            if !range.contains(page) {
                continue;
            }
            let slot = &mut destinations[(*page - first) as usize / stride];
            if let Some(dst) = *slot {
                *page = dst;
            } else {
                let dst = self
                    .free
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("missing spare for retiring stripe"))?;
                HostMutPtr::from_raw_u64(dst)
                    .copy_nonoverlapping::<u8>(HostPtr::from_raw_u64(*page), bytes);
                if let Some(n) = self.extra.remove(page) {
                    self.extra.insert(dst, n);
                }
                *slot = Some(dst);
                *page = dst;
                moved += bytes;
            }
            if let Some(pb) = id {
                changed.push(pb);
            }
        }
        Ok((changed, moved))
    }
}

pub struct RamPages {
    storage: PinnedBuf<u8>,
    table: DeviceBuffer,
    bindings: Mutex<Bindings>,
    bytes: usize,
    index: usize,
    dcp: usize,
    rank: usize,
}

// In bind mode CUDA reads the history body directly as 16-byte vectors.
// The two packed sharded INT8 indices together need not be 16-byte aligned.
fn body_offset(index: usize, dcp: usize) -> usize {
    (index * dcp).next_multiple_of(16)
}

fn body_delta(index: usize, dcp: usize, rank: usize) -> usize {
    body_offset(index, dcp) - rank * index
}

impl RamPages {
    pub(crate) fn registered_bytes(&self) -> usize {
        mem::prefaulted_bytes(self.storage.len())
    }

    pub fn stride(&self) -> usize {
        body_offset(self.index, self.dcp) + self.bytes
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        sess: &Session,
        blocks: usize,
        dcp: usize,
        rank: usize,
        bytes: usize,
        index: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let pages = blocks / dcp;
        let _guard = super::tiered_kv::NumaInterleaveGuard::enter();
        let storage = PinnedBuf::<u8>::prefaulted(sess.device_id(), pages * bytes)?;
        let base = storage.as_host_ptr().as_u64();
        let active: Vec<u64> = (0..pages).map(|p| base + (p * bytes) as u64).collect();
        let table = sess.alloc_buffer(pages * 8)?;
        table.copy_from_host_slice(&active, stream)?;
        Ok(Self {
            storage,
            table,
            bindings: Mutex::new(Bindings {
                active,
                ..Default::default()
            }),
            bytes,
            index,
            dcp,
            rank,
        })
    }

    /// Release the physical extent before handing it to the state DMA.
    /// Main and MTP join their write-behind streams on the compute stream.
    pub fn retire(&self, buf: &PinnedBuf<u8>, stream: OnecatStream) -> Result<()> {
        let stride = self.stride();
        let first = buf
            .as_host_ptr()
            .byte_add(body_offset(self.index, self.dcp))
            .as_u64();
        let mut b = self.bindings.lock().unwrap_or_else(|e| e.into_inner());
        mem::stream_sync(stream)?;
        let (mut changed, _) = b.retire(first, stride, buf.len() / stride, self.bytes)?;
        self.upload(&b, &mut changed, stream)
    }

    pub(super) fn ptr(&self) -> *const u64 {
        self.table.as_ptr().cast()
    }

    fn local(&self, vb: usize) -> Option<usize> {
        (vb % self.dcp == self.rank).then_some(vb / self.dcp)
    }

    fn upload(&self, b: &Bindings, ids: &mut [usize], stream: OnecatStream) -> Result<()> {
        ids.sort_unstable();
        let mut i = 0;
        while i < ids.len() {
            let start = ids[i];
            let mut end = start;
            i += 1;
            while i < ids.len() && ids[i] <= end + 1 {
                end = ids[i];
                i += 1;
            }
            mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&self.table, start * 8),
                &b.active[start..=end],
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn generations(
        &self,
        dirty: &[(i32, u64)],
        reset: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut b = self.bindings.lock().unwrap_or_else(|e| e.into_inner());
        b.begin_dispatch();
        if b.extra.is_empty() {
            return Ok(());
        }
        let mut changed = Vec::new();
        if reset {
            for pb in 0..b.active.len() {
                if b.detach(pb)? {
                    changed.push(pb)
                }
            }
            b.begin_dispatch();
        } else {
            for &(vb, generation) in dirty {
                if generation == 0 {
                    continue;
                }
                if let Some(pb) = self.local(vb as usize)
                    && pb < b.active.len()
                    && b.detach(pb)?
                {
                    changed.push(pb)
                }
            }
        }
        self.upload(&b, &mut changed, stream)
    }

    // Index rows for all DCP owners precede a single local body in each stripe.
    fn key(&self, ptr: HostPtr) -> u64 {
        ptr.byte_add(body_delta(self.index, self.dcp, self.rank))
            .as_u64()
    }

    pub(crate) fn save(&self, ops: &[(usize, HostMutPtr)], stream: OnecatStream) -> Result<()> {
        let mut b = self.bindings.lock().unwrap_or_else(|e| e.into_inner());
        let transfers: Vec<_> = ops
            .iter()
            .filter_map(|&(vb, dst)| {
                self.local(vb)
                    .map(|pb| (pb, self.key(HostPtr::from_raw_u64(dst.as_u64()))))
            })
            .collect();
        b.save(&transfers)?;
        let mut changed: Vec<_> = transfers.into_iter().map(|(pb, _)| pb).collect();
        self.upload(&b, &mut changed, stream)
    }

    pub(crate) fn restore(&self, ops: &[(HostPtr, usize)], stream: OnecatStream) -> Result<()> {
        let mut b = self.bindings.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = Vec::new();
        for &(src, vb) in ops {
            if let Some(pb) = self.local(vb) {
                b.restore(pb, self.key(src))?;
                changed.push(pb);
            }
        }
        self.upload(&b, &mut changed, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_rows_align_body_after_both_shards() {
        let bytes = 13 * 8320;
        for index in [13 * 132, 13 * 256, 13 * 1024] {
            let offset = body_offset(index, 2);
            let stride = offset + bytes;
            let rows = 29_062_160 / stride;
            assert!((2 * index..2 * index + 16).contains(&offset));
            for row in [0, 1, rows - 1] {
                for rank in [0, 1] {
                    let slot = row * stride + rank * index;
                    let body = slot + body_delta(index, 2, rank);
                    assert_eq!(body % 16, 0);
                    assert!(slot + index <= body && body + bytes <= 29_062_160);
                }
            }
        }
    }
    #[test]
    fn a_restore_can_outlive_its_history_slot() {
        let mut b = Bindings {
            active: vec![10, 20, 30],
            ..Default::default()
        };
        b.save(&[(0, 40)]).unwrap();
        b.restore(1, 40).unwrap();
        b.restore(2, 40).unwrap();
        assert_eq!(b.active, [40, 10, 10]);
        b.save(&[(0, 40)]).unwrap();
        assert_eq!(b.history[&40], 40);
        assert_eq!(b.active[1], 10);
        b.detach(1).unwrap();
        assert_ne!(b.active[1], 10);
        assert_eq!(b.active[2], 10);
        assert!(b.free.is_empty() && b.extra.is_empty());
    }
    #[test]
    fn eviction_with_no_allocations_does_not_use_the_previous_dispatch() {
        let mut b = Bindings {
            active: vec![10, 20],
            ..Default::default()
        };
        b.save(&[(0, 40)]).unwrap();
        b.restore(1, 40).unwrap();
        b.detach(1).unwrap();
        b.begin_dispatch();
        b.save(&[(1, 50)]).unwrap();
        assert_eq!(b.history[&50], 20);
    }
    #[test]
    fn old_generation_survives_recycling_inside_the_same_batch() {
        let mut b = Bindings {
            active: vec![10, 20, 30],
            ..Default::default()
        };
        b.save(&[(0, 40), (2, 50)]).unwrap();
        b.restore(1, 40).unwrap();
        b.detach(1).unwrap();
        b.save(&[(0, 40), (1, 50)]).unwrap();
        assert_eq!(b.history[&50], 10);
        assert!(!b.active.contains(&10));
        assert!(b.extra.is_empty() && b.free.is_empty());
    }
    #[test]
    fn retiring_a_stripe_preserves_other_history_and_all_readers() {
        let mut data = [0u64, 11, 22, 33, 44, 55];
        let base = data.as_mut_ptr() as u64;
        let other = base + 24;
        let tail = base + 32;
        let mut b = Bindings {
            active: vec![base, base + 8, base + 16],
            ..Default::default()
        };
        b.save(&[(0, tail)]).unwrap();
        b.save(&[(0, other)]).unwrap();
        b.restore(1, other).unwrap();
        b.restore(2, other).unwrap();
        assert_eq!(b.active, [other, tail, tail]);
        let (ids, moved) = b.retire(tail, 8, 2, 8).unwrap();
        assert_eq!((ids, moved), (vec![1, 2], 8));
        data[4..].fill(99);
        assert_eq!(b.active[1], b.active[2]);
        assert_eq!(b.history[&other], b.active[1]);
        assert_eq!(data[((b.active[1] - base) / 8) as usize], 44);
        assert_eq!(b.extra[&b.active[1]], 2);
        assert_eq!(b.retire(other, 8, 1, 8).unwrap(), (vec![0], 8));
        data[3..].fill(100);
        assert_eq!(data[((b.active[0] - base) / 8) as usize], 33);
        assert!(b.detach(1).unwrap());
        assert!(b.extra.is_empty() && b.free.is_empty());
        assert!(b.active.iter().all(|addr| *addr < other));
    }

    #[test]
    fn retiring_a_stripe_does_not_rebind_the_next_allocation() {
        let mut data = [0u64; 5];
        let base = data.as_mut_ptr() as u64;
        let mut b = Bindings {
            active: vec![base + 32],
            ..Default::default()
        };
        assert_eq!(b.retire(base + 8, 16, 2, 8).unwrap(), (vec![], 0));
    }

    #[test]
    fn a_retired_spare_can_be_reused_under_the_same_address() {
        let mut data = [3u64, 4, 5, 6];
        let base = data.as_mut_ptr() as u64;
        let tail = base + 16;
        let mut b = Bindings {
            active: vec![base, base + 8],
            ..Default::default()
        };
        for _ in 0..3 {
            b.save(&[(0, tail)]).unwrap();
            b.save(&[(1, tail + 8)]).unwrap();
            b.restore(0, tail).unwrap();
            assert!(b.free.contains(&tail));
            assert_eq!(b.retire(tail, 8, 2, 8).unwrap(), (vec![1], 8));
            assert_eq!(b.active, [base, base + 8]);
            assert!(b.free.is_empty() && b.history.is_empty());
            data[2..].fill(77);
        }
    }
}
