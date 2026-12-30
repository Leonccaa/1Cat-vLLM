// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — A fixed set of buffers that each have one owner at a time.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::{Result, anyhow};

/// Slots that are claimed before they are written and freed when the claim is dropped, so a slot is
/// never overwritten while its last writer still has to be read.
pub(crate) struct SlotRing<T> {
    slots: Vec<Mutex<T>>,
    free: Mutex<Vec<usize>>,
}

/// The ownership of one slot of a `SlotRing`.
pub(crate) struct SlotClaim<T> {
    ring: Arc<SlotRing<T>>,
    index: usize,
}

impl<T> SlotRing<T> {
    pub(crate) fn new(slots: Vec<T>) -> Arc<Self> {
        Arc::new(Self {
            free: Mutex::new((0..slots.len()).collect()),
            slots: slots.into_iter().map(Mutex::new).collect(),
        })
    }

    /// A free slot. The ring is sized for every owner there can be, so none left is an error.
    pub(crate) fn claim(self: &Arc<Self>) -> Result<SlotClaim<T>> {
        let index = self
            .free
            .lock()
            .map_err(|_| anyhow!("slot ring mutex poisoned"))?
            .pop()
            .ok_or_else(|| anyhow!("all {} slots of the ring are claimed", self.slots.len()))?;
        Ok(SlotClaim {
            ring: Arc::clone(self),
            index,
        })
    }
}

impl<T> SlotClaim<T> {
    pub(crate) fn lock(&self) -> Result<MutexGuard<'_, T>> {
        self.ring.slots[self.index]
            .lock()
            .map_err(|_| anyhow!("slot {} mutex poisoned", self.index))
    }
}

impl<T> Drop for SlotClaim<T> {
    fn drop(&mut self) {
        // Freed also when the owner's thread is unwinding.
        self.ring
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(self.index);
    }
}
