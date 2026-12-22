// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use anyhow::{Context, Result, ensure};
use onecat_hostkv::prefix::{History, Page};
use onecat_kv::PagedKvPool;
use onecat_models::HostKvBinding;

// One byte per block: 0 idle, REBIND a new mapping, -1..-15 an accepted tail.
const REBIND: i8 = 1;

struct DirtyBlocks {
    ids: Vec<i32>,
    pending: Vec<i8>,
}

impl DirtyBlocks {
    fn new(blocks: usize) -> Self {
        Self {
            ids: Vec::with_capacity(blocks),
            pending: vec![0; blocks],
        }
    }

    fn mark(&mut self, block: i32, change: i8) {
        let pending = &mut self.pending[block as usize];
        if *pending == 0 {
            self.ids.push(block);
        }
        // A release or reuse supersedes any cut to the old allocation.
        if *pending != REBIND {
            *pending = change;
        }
    }
}

/// One binding table per native pool, with independent updates for each execution path.
/// The scheduler owns this table and its History together.
/// A binding holds one RAM reference until this table sees its block freed or reallocated.
pub(crate) struct HostKvBindings {
    pages: Vec<i32>,
    generations: Vec<u64>,
    main: DirtyBlocks,
    lane: Option<DirtyBlocks>,
}

impl HostKvBindings {
    /// Enable before the first allocation on a high-capacity pool.
    pub(crate) fn new(pool: &mut PagedKvPool, lane: bool) -> Self {
        pool.track_new_allocations();
        let blocks = pool.total_blocks();
        Self {
            pages: vec![-1; blocks],
            generations: vec![0; blocks],
            main: DirtyBlocks::new(blocks),
            lane: lane.then(|| DirtyBlocks::new(blocks)),
        }
    }

    /// Resolve freed and new blocks before dispatch. On capacity failure, the pool keeps
    /// the worklist and bindings already obtained are reused on retry.
    /// The caller must order RAM reuse after old device accesses on both paths.
    pub(crate) fn sync(&mut self, pool: &mut PagedKvPool, history: &mut History) -> Result<()> {
        let dcp = pool.dcp_size();
        // Release displaced references before asking History for any fresh pages.
        // A block can keep its binding while idle in the native prefix tree, but not on the
        // free list: Main could still write its rejected rows back to the old page.
        for &block in pool.new_allocations() {
            let id = block as usize;
            if self.generations[id] != pool.block_generation(id) || !pool.is_live_block(id) {
                self.release(history, block, id % dcp);
            }
        }
        for &block in pool.new_allocations() {
            let id = block as usize;
            if self.generations[id] == pool.block_generation(id) || !pool.is_live_block(id) {
                continue;
            }
            let owner = id % dcp;
            let page = history
                .bind_fresh(owner)
                .with_context(|| format!("no Host KV page for block {block} on owner {owner}"))?;
            self.set_binding(block, page, pool.block_generation(id));
        }
        pool.clear_new_allocations();
        Ok(())
    }

    /// Mark a private restore destination as allocated but unbound. A normal
    /// dispatch will no longer allocate it an unrelated RAM page. Failed and
    /// superseded destinations are returned to the native pool without a binding.
    pub(super) fn reserve_restore(
        &mut self,
        pool: &PagedKvPool,
        history: &mut History,
        block: i32,
    ) {
        let id = block as usize;
        self.release(history, block, id % pool.dcp_size());
        // Remember the allocation for sync, but do not publish this generation.
        self.generations[id] = pool.block_generation(id);
    }

    /// Publish the winning private suffix with its original RAM pages.
    /// The caller holds the source page through this call.
    pub(crate) fn restore(
        &mut self,
        pool: &PagedKvPool,
        history: &mut History,
        block: i32,
        page: Page,
    ) -> Result<()> {
        let id = usize::try_from(block).context("negative Host KV restore block")?;
        let generation = pool.block_generation(id);
        let owner = id % pool.dcp_size();
        ensure!(
            pool.is_private_block(id) && (self.pages[id] < 0 || self.generations[id] != generation),
            "Host KV restore target {block} must be a newly allocated private block"
        );
        ensure!(
            page.owner == owner,
            "Host KV restore owner mismatch for block {block}"
        );
        ensure!(
            history.acquire(page),
            "Host KV restore source {page:?} is unavailable"
        );
        self.release(history, block, owner);
        self.set_binding(block, page.local, generation);
        Ok(())
    }

    /// Main verified past the accepted tail. A same-page rejection changes
    /// neither the allocation generation nor the binding, but it must shorten
    /// the dirty range before Main can displace the slot or lend it to Lane.
    pub(super) fn trim(&mut self, pool: &PagedKvPool, seq: u64, length: usize) {
        let rows = length % pool.block_size();
        if rows != 0
            && let Some(&block) = pool.block_table(seq).and_then(|t| t.last())
        {
            self.main.mark(block, -(rows as i8));
        }
    }

    /// Owner-local page numbers indexed by global block ID.
    pub(crate) fn pages(&self) -> &[i32] {
        &self.pages
    }

    /// Call after sync succeeds. Emit the final value once per dirty ID, using
    /// page and generation zero to invalidate a released binding.
    pub(crate) fn take(&mut self, lane: bool) -> Vec<HostKvBinding> {
        let dirty = if lane {
            let Some(lane) = &mut self.lane else {
                return Vec::new();
            };
            lane
        } else {
            &mut self.main
        };
        let mut updates = Vec::with_capacity(dirty.ids.len());
        for block in dirty.ids.drain(..) {
            let id = block as usize;
            let change = std::mem::take(&mut dirty.pending[id]);
            let (page, generation) = if change < 0 {
                (i32::from(change), self.generations[id])
            } else if self.pages[id] >= 0 {
                (self.pages[id], self.generations[id])
            } else {
                (0, 0)
            };
            updates.push(HostKvBinding {
                block,
                page,
                generation,
            });
        }
        updates
    }

    fn set_binding(&mut self, block: i32, page: i32, generation: u64) {
        self.pages[block as usize] = page;
        self.generations[block as usize] = generation;
        self.main.mark(block, REBIND);
        if let Some(lane) = &mut self.lane {
            lane.mark(block, REBIND);
        }
    }

    fn release(&mut self, history: &mut History, block: i32, owner: usize) {
        let local = self.pages[block as usize];
        if local >= 0 {
            let released = history.release(Page { owner, local });
            debug_assert!(
                released,
                "binding must hold a reference to its Host KV page"
            );
            self.set_binding(block, -1, 0);
        }
    }
}

#[cfg(test)]
#[path = "hostkv_bindings_tests.rs"]
mod tests;
