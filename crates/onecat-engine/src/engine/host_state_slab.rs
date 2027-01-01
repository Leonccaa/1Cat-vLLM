// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Bounded Chunked Lazy-Pinned L2 CPU Prefix-State Slab (`HostStateSlab`).
//
// Eliminates both:
//   1. Unbounded per-slot hot-path `cudaHostAlloc` stalls (`RankHiCacheHost::gdn_bufs`), and
//   2. Startup pinning latency & host RAM lockup when L1 GPU prefix slots never overflow.
//
// Chunks are taken on first L1 -> L2 state demotion from a `ChunkFeeder`, a thread that keeps the next
// one pinned ahead inside a Linux NUMA interleave guard, strictly bounded by
// `plan.prefix_state.l2_host_bytes_per_rank`. Pinned on the rank threads instead, a chunk of 172 MiB
// stopped generation on all four GPUs for about half a second (Muse-Glimmer TP4, 4 slots a chunk).

use anyhow::{Context, Result, bail};
use onecat_kv::{StateL2DemoteOp, StateL2PromoteOp};
use onecat_models::ModelRunner;
use onecat_models::blocks::PagedKvArena;
use onecat_ops::host::{reset_thread_numa_policy, set_thread_numa_interleave};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Event, HostMutPtr, HostPtr, OnecatStream, PinnedBuf, Session, Stream};
use onecat_plan::{ModelConfig, PrefixStateBudget, SM70ExecutionPlan};
use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, sync_channel};
use tracing::{info, warn};

const TARGET_CHUNK_BYTES: usize = 128 * 1024 * 1024;
const MIN_SLOTS_PER_CHUNK: usize = 4;
const MAX_SLOTS_PER_CHUNK: usize = 64;
/// Auto-provisioned per-rank startup pre-pin cap for PP stages when `--hicache-gb` is omitted.
/// Bounds host RAM pinning on multi-stage co-located PP hosts while supplying warm L2 slots
/// with zero runtime `cudaHostAlloc` or pageable DMA fallback.
const AUTO_PREPIN_BYTES_PER_RANK: usize = 1536 * 1024 * 1024;

#[inline]
fn compute_prepinned_budget_bytes(budget: &PrefixStateBudget) -> usize {
    let planned = budget.l2_host_bytes_per_rank as usize;
    if budget.l2_auto_enabled {
        planned.min(AUTO_PREPIN_BYTES_PER_RANK)
    } else {
        planned
    }
}

struct NumaInterleaveGuard(bool);

impl NumaInterleaveGuard {
    fn enter() -> Self {
        Self(set_thread_numa_interleave())
    }
}

impl Drop for NumaInterleaveGuard {
    fn drop(&mut self) {
        if self.0 {
            reset_thread_numa_policy();
        }
    }
}

/// Computes `(slots_per_chunk, num_chunks)` for chunked lazy pinning.
#[inline]
pub(super) fn compute_state_chunk_geometry(slot_bytes: usize, max_slots: usize) -> (usize, usize) {
    if slot_bytes == 0 || max_slots == 0 {
        return (0, 0);
    }
    let spc = (TARGET_CHUNK_BYTES / slot_bytes)
        .clamp(MIN_SLOTS_PER_CHUNK, MAX_SLOTS_PER_CHUNK)
        .min(max_slots)
        .max(1);
    (spc, max_slots.div_ceil(spc))
}

/// The bytes of chunk `index`: the last one holds only the slots that are left, so that the slab never
/// pins more than its `max_slots`.
fn state_chunk_bytes(slot_bytes: usize, max_slots: usize, index: usize) -> usize {
    let (slots_per_chunk, _) = compute_state_chunk_geometry(slot_bytes, max_slots);
    let left = max_slots.saturating_sub(index * slots_per_chunk);
    slots_per_chunk.min(left) * slot_bytes
}

/// Whether a rank keeps an L2 prefix-state slab: the model keeps per-sequence state outside the KV
/// blocks and has a snapshot slot for it (otherwise prefix reuse is off), `plan.prefix_state`
/// enables L2 state tiering (not with `--hicache-gb 0` or tight host RAM), and the runner can
/// offload the state (`gdn_host_bytes_per_slot > 0`).
pub(super) fn rank_state_slab_enabled(
    plan: &SM70ExecutionPlan,
    model_cfg: &ModelConfig,
    num_prefix_state_slots: usize,
    state_host_bytes_per_slot: usize,
) -> bool {
    plan.enable_prefix_cache
        && model_cfg.has_recurrent_prefix_state()
        && num_prefix_state_slots > 0
        && plan.prefix_state.l2_state_enabled()
        && state_host_bytes_per_slot > 0
}

/// Chunk `index`, taking every missing chunk up to it: the feeder hands them out in the order of the
/// slab, and the last one is shorter than the others, so none may land in another one's place.
fn chunk_in_order<'a, T: Send + 'static>(
    chunks: &'a mut [Option<T>],
    index: usize,
    feeder: &ChunkFeeder<T>,
) -> Result<&'a mut T> {
    for chunk in &mut chunks[..index] {
        if chunk.is_none() {
            *chunk = Some(feeder.take()?);
        }
    }
    match &mut chunks[index] {
        Some(chunk) => Ok(chunk),
        empty => Ok(empty.insert(feeder.take()?)),
    }
}

/// Makes chunks on a thread of its own, one ahead of their use. The thread ends after `count` chunks,
/// after an error, or when the feeder is dropped.
pub(super) struct ChunkFeeder<T> {
    ready: Receiver<Result<T>>,
}

impl<T: Send + 'static> ChunkFeeder<T> {
    pub(super) fn start(
        name: String,
        count: usize,
        mut make: impl FnMut() -> Result<T> + Send + 'static,
    ) -> Result<Self> {
        // No room in the channel: the thread holds one finished chunk until it is taken.
        let (tx, ready) = sync_channel(0);
        std::thread::Builder::new().name(name).spawn(move || {
            for _ in 0..count {
                let made = make();
                let last = made.is_err();
                if tx.send(made).is_err() || last {
                    return;
                }
            }
        })?;
        Ok(Self { ready })
    }

    /// The next chunk; waits only when chunks are used up faster than they are made.
    pub(super) fn take(&self) -> Result<T> {
        self.ready
            .recv()
            .map_err(|_| anyhow::anyhow!("HostStateSlab chunk thread has ended"))?
    }
}

/// Host memory chunk for `HostStateSlab`: prefers prefaulted pinned RAM, and degrades
/// cleanly to pageable heap RAM when `RLIMIT_MEMLOCK` or host pin quota is exhausted mid-run
/// (`[V-P0-2]`), so L2 caching never kills an active serving engine.
enum HostChunkBuf {
    Pinned(PinnedBuf<u8>),
    Pageable(Vec<u8>),
}

impl HostChunkBuf {
    #[inline]
    fn as_host_mut_ptr(&mut self) -> HostMutPtr {
        match self {
            Self::Pinned(b) => b.as_host_mut_ptr(),
            Self::Pageable(v) => HostMutPtr::from_mut_slice(v),
        }
    }

    #[inline]
    fn as_host_ptr(&self) -> HostPtr {
        match self {
            Self::Pinned(b) => b.as_host_ptr(),
            Self::Pageable(v) => HostPtr::from_slice(v),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(b) => b,
            Self::Pageable(v) => v,
        }
    }
}

/// The host state slab a state copy needs. The scheduler plans copies only if every rank reported
/// host slots, so a rank without a slab cannot skip one: the state would silently be lost.
pub(crate) fn require_state_slab<T>(slab: Option<T>) -> Result<T> {
    slab.context("host state copy on a rank without a host state slab")
}

/// Per-rank bounded, chunked L2 CPU host slab for Premix decoupled prefix states.
/// Single-node ranks use [`Self::alloc`] (lazy chunk pinning); PP ranks use
/// [`Self::alloc_prepinned`] inside the startup barrier window so runtime DMA never calls
/// `cudaHostAlloc` or pageable `cudaMemcpyAsync` under NVIDIA's process-global UVA rwlock.
pub(crate) struct HostStateSlab {
    slot_bytes: usize,
    max_slots: usize,
    slots_per_chunk: usize,
    chunks: Vec<Option<HostChunkBuf>>,
    feeder: Option<ChunkFeeder<HostChunkBuf>>,
    pool: Option<super::host_kv_slab::Depot>,
    dma_stream: Stream,
    compute_ready_ev: Event,
    dma_done_ev: Event,
    ahead_done_ev: Event,
    /// Copies of [`Self::start_demotes_ahead`] that no pass has waited for yet.
    ahead_running: bool,
}

impl HostStateSlab {
    /// Initializes a lazy-pinned L2 CPU state slab with zero bytes pinned at startup.
    /// Returns `Ok(None)` unless [`rank_state_slab_enabled`] holds for this rank.
    pub(super) fn alloc(
        sess: &Session,
        rank: usize,
        plan: &SM70ExecutionPlan,
        model_cfg: &ModelConfig,
        runner: &mut dyn ModelRunner,
        stream: OnecatStream,
        pool: Option<super::host_kv_slab::Depot>,
    ) -> Result<Option<Self>> {
        let slot_bytes = runner.gdn_host_bytes_per_slot();
        if !rank_state_slab_enabled(plan, model_cfg, runner.num_gdn_prefix_slots(), slot_bytes) {
            return Ok(None);
        }
        let budget_bytes = plan.prefix_state.l2_host_bytes_per_rank as usize;
        let slot_charge = if pool.is_some() {
            onecat_ops::mem::prefaulted_bytes(slot_bytes)
        } else {
            slot_bytes
        };
        let max_slots = (budget_bytes / slot_charge).min(plan.prefix_state.l2_host_slots);
        if max_slots == 0 {
            return Ok(None);
        }

        // Ensure GPU `page_first` staging packer is ready even in State-Only L2 mode (when full
        // KV HiCache is off) so SWA-ring models pack tails in 1 fused kernel + coalesced DMA.
        runner.init_hicache_packer(sess, stream)?;

        let (slots_per_chunk, num_chunks) = if pool.is_some() {
            (1, max_slots)
        } else {
            compute_state_chunk_geometry(slot_bytes, max_slots)
        };
        let dma_stream = Stream::new(sess, false)?;
        let compute_ready_ev = Event::new(sess, false)?;
        let dma_done_ev = Event::new(sess, false)?;
        let ahead_done_ev = Event::new(sess, false)?;

        info!(
            rank,
            max_slots,
            slot_mb = format_args!("{:.2}", slot_bytes as f64 / (1024.0 * 1024.0)),
            ceiling_mb = format_args!("{:.1}", (max_slots * slot_bytes) as f64 / (1024.0 * 1024.0)),
            slots_per_chunk,
            auto_enabled = plan.prefix_state.l2_auto_enabled,
            "initialized lazy-pinned Premix L2 HostStateSlab (one chunk pinned ahead)"
        );

        let mut chunks = Vec::with_capacity(num_chunks);
        chunks.resize_with(num_chunks, || None);
        max_slots
            .checked_mul(slot_bytes)
            .ok_or_else(|| anyhow::anyhow!("HostStateSlab byte size overflow"))?;
        let mut next_chunk = 0;
        let device_id = sess.device_id();
        let feeder = if pool.is_some() {
            None
        } else {
            Some(ChunkFeeder::start(
                format!("state-pin-{rank}"),
                num_chunks,
                move || {
                    let _numa = NumaInterleaveGuard::enter();
                    let chunk_bytes = state_chunk_bytes(slot_bytes, max_slots, next_chunk);
                    next_chunk += 1;
                    match PinnedBuf::prefaulted(device_id, chunk_bytes) {
                        Ok(buf) => Ok(HostChunkBuf::Pinned(buf)),
                        Err(e) => {
                            warn!(
                                rank,
                                chunk_mb = chunk_bytes / (1024 * 1024),
                                error = %e,
                                "HostStateSlab pinned alloc failed (check ulimit -l); degrading chunk to pageable host RAM"
                            );
                            Ok(HostChunkBuf::Pageable(vec![0u8; chunk_bytes]))
                        }
                    }
                },
            )?)
        };
        Ok(Some(Self {
            slot_bytes,
            max_slots,
            slots_per_chunk,
            chunks,
            feeder,
            pool,
            dma_stream,
            compute_ready_ev,
            dma_done_ev,
            ahead_done_ev,
            ahead_running: false,
        }))
    }

    /// Initializes an L2 CPU state slab with all chunks eagerly pre-pinned at startup (inside
    /// the PP rank-init barrier window before any NVLink P2P spin-wait kernels run), avoiding
    /// runtime `cudaHostAlloc` and pageable `cudaMemcpyAsync` stalls under the UVA rwlock.
    /// Truncates cleanly to successfully pre-pinned chunks if `RLIMIT_MEMLOCK` is reached.
    pub(crate) fn alloc_prepinned(
        sess: &Session,
        rank: usize,
        plan: &SM70ExecutionPlan,
        model_cfg: &ModelConfig,
        runner: &mut dyn ModelRunner,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let slot_bytes = runner.gdn_host_bytes_per_slot();
        if !rank_state_slab_enabled(plan, model_cfg, runner.num_gdn_prefix_slots(), slot_bytes) {
            return Ok(None);
        }
        let budget_bytes = compute_prepinned_budget_bytes(&plan.prefix_state);
        let requested_slots = (budget_bytes / slot_bytes).min(plan.prefix_state.l2_host_slots);
        if requested_slots == 0 {
            return Ok(None);
        }

        runner.init_hicache_packer(sess, stream)?;

        let (slots_per_chunk, num_chunks) =
            compute_state_chunk_geometry(slot_bytes, requested_slots);
        requested_slots
            .checked_mul(slot_bytes)
            .ok_or_else(|| anyhow::anyhow!("HostStateSlab byte size overflow"))?;
        let device_id = sess.device_id();
        let mut chunks = Vec::with_capacity(num_chunks);
        {
            let _numa = NumaInterleaveGuard::enter();
            for chunk_idx in 0..num_chunks {
                let chunk_bytes = state_chunk_bytes(slot_bytes, requested_slots, chunk_idx);
                match PinnedBuf::prefaulted(device_id, chunk_bytes) {
                    Ok(buf) => chunks.push(Some(HostChunkBuf::Pinned(buf))),
                    Err(e) => {
                        warn!(
                            rank,
                            chunk_idx,
                            pinned_chunks = chunks.len(),
                            chunk_mb = chunk_bytes / (1024 * 1024),
                            error = %e,
                            "HostStateSlab startup pre-pin stopped at RLIMIT_MEMLOCK/pin ceiling; truncating L2 slab to pre-pinned chunks (0 pageable fallback)"
                        );
                        break;
                    }
                }
            }
        }
        if chunks.is_empty() {
            return Ok(None);
        }
        let max_slots = (chunks.len() * slots_per_chunk).min(requested_slots);
        let dma_stream = Stream::new(sess, false)?;
        let compute_ready_ev = Event::new(sess, false)?;
        let dma_done_ev = Event::new(sess, false)?;
        let ahead_done_ev = Event::new(sess, false)?;

        info!(
            rank,
            max_slots,
            pinned_chunks = chunks.len(),
            slot_mb = format_args!("{:.2}", slot_bytes as f64 / (1024.0 * 1024.0)),
            pinned_mb = format_args!("{:.1}", (max_slots * slot_bytes) as f64 / (1024.0 * 1024.0)),
            slots_per_chunk,
            auto_enabled = plan.prefix_state.l2_auto_enabled,
            "initialized startup-prepinned Premix L2 HostStateSlab (0 runtime cudaHostAlloc)"
        );

        Ok(Some(Self {
            slot_bytes,
            max_slots,
            slots_per_chunk,
            chunks,
            feeder: None,
            pool: None,
            dma_stream,
            compute_ready_ev,
            dma_done_ev,
            ahead_done_ev,
            ahead_running: false,
        }))
    }

    #[inline]
    pub(crate) fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// True iff any target L2 slot in `ops` belongs to a chunk not yet pinned via `cudaHostAlloc`.
    #[inline]
    pub(crate) fn needs_materialization(&self, ops: &[StateL2DemoteOp]) -> bool {
        ops.iter().any(|op| {
            op.l2_state_slot < self.max_slots
                && self.chunks[op.l2_state_slot / self.slots_per_chunk].is_none()
        })
    }

    fn slot_mut_ptr(&mut self, l2_state_slot: usize) -> Result<HostMutPtr> {
        if l2_state_slot >= self.max_slots {
            bail!(
                "HostStateSlab::slot_mut_ptr: slot {l2_state_slot} >= max_slots {}",
                self.max_slots
            );
        }
        let chunk_idx = l2_state_slot / self.slots_per_chunk;
        let in_chunk = l2_state_slot % self.slots_per_chunk;
        if let Some(pool) = &self.pool
            && self.chunks[chunk_idx].is_none()
        {
            self.chunks[chunk_idx] = Some(HostChunkBuf::Pinned(pool.lock().take()?));
        }
        let chunk = match &self.feeder {
            Some(feeder) => chunk_in_order(&mut self.chunks, chunk_idx, feeder)?,
            None => self.chunks[chunk_idx].as_mut().ok_or_else(|| {
                anyhow::anyhow!("HostStateSlab chunk {chunk_idx} was not pre-pinned at startup")
            })?,
        };
        Ok(chunk.as_host_mut_ptr().byte_add(in_chunk * self.slot_bytes))
    }

    pub(super) fn release_private(&mut self, id: usize) {
        if let Some(pool) = &self.pool
            && let Some(HostChunkBuf::Pinned(buf)) = self.chunks.get_mut(id).and_then(Option::take)
        {
            pool.lock().give(buf);
        }
    }

    fn slot_const_ptr(&self, l2_state_slot: usize) -> Result<HostPtr> {
        if l2_state_slot >= self.max_slots {
            bail!(
                "HostStateSlab::slot_const_ptr: slot {l2_state_slot} >= max_slots {}",
                self.max_slots
            );
        }
        let chunk_idx = l2_state_slot / self.slots_per_chunk;
        let in_chunk = l2_state_slot % self.slots_per_chunk;
        let chunk = self.chunks[chunk_idx].as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "HostStateSlab::slot_const_ptr: slot {l2_state_slot} chunk {chunk_idx} never materialized"
            )
        })?;
        Ok(chunk.as_host_ptr().byte_add(in_chunk * self.slot_bytes))
    }

    /// Synchronizes all prior D2H demotions on `dma_stream` so host-to-host spillover reads land
    /// on finished pinned bytes before the slot is overwritten by the next step's demotes.
    pub(super) fn sync_stream(&self) -> Result<()> {
        self.dma_stream.sync()?;
        Ok(())
    }

    /// Copies one materialized host state slot into `dst` (pure CPU RAM-to-RAM memcpy, 0 PCIe).
    pub(super) fn copy_slot_to_slice(&self, l2_state_slot: usize, dst: &mut [u8]) -> Result<()> {
        if l2_state_slot >= self.max_slots {
            bail!(
                "HostStateSlab::copy_slot_to_slice: slot {l2_state_slot} >= max_slots {}",
                self.max_slots
            );
        }
        if dst.len() < self.slot_bytes {
            bail!(
                "HostStateSlab::copy_slot_to_slice: dst len {} < slot_bytes {}",
                dst.len(),
                self.slot_bytes
            );
        }
        let chunk_idx = l2_state_slot / self.slots_per_chunk;
        let in_chunk = l2_state_slot % self.slots_per_chunk;
        let chunk = self.chunks[chunk_idx].as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "HostStateSlab::copy_slot_to_slice: slot {l2_state_slot} chunk {chunk_idx} never materialized"
            )
        })?;
        let off = in_chunk * self.slot_bytes;
        dst[..self.slot_bytes].copy_from_slice(&chunk.as_slice()[off..off + self.slot_bytes]);
        Ok(())
    }

    /// Executes L1 -> L2 state demotions on `dma_stream` BEFORE `tail_saves`, promotes, or
    /// `save_gdn_states` can overwrite the recycled L1 slot (zero WAR hazard).
    pub(crate) fn execute_demotes(
        &mut self,
        runner: &dyn ModelRunner,
        ops: &[StateL2DemoteOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let dma_raw = self.dma_stream.raw();
        ops_mem::event_record(&self.compute_ready_ev, compute_stream)?;
        ops_mem::stream_wait_event(dma_raw, &self.compute_ready_ev)?;
        for op in ops {
            let dst = self.slot_mut_ptr(op.l2_state_slot)?;
            runner.evict_gdn_slot_to_host_async(op.src_l1_slot, dst, dma_raw, &self.dma_done_ev)?;
        }
        ops_mem::event_record(&self.dma_done_ev, dma_raw)?;
        PagedKvArena::wait_dma_event(compute_stream, &self.dma_done_ev)
    }

    /// Starts the demotions of states whose slots are written from the next step on. They run
    /// beside the pass, behind the promotions that it waits for, until [`Self::join_ahead`].
    pub(super) fn start_demotes_ahead(
        &mut self,
        runner: &dyn ModelRunner,
        ops: &[StateL2DemoteOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        let dma_raw = self.dma_stream.raw();
        ops_mem::event_record(&self.compute_ready_ev, compute_stream)?;
        ops_mem::stream_wait_event(dma_raw, &self.compute_ready_ev)?;
        for op in ops {
            let dst = self.slot_mut_ptr(op.l2_state_slot)?;
            runner.evict_gdn_slot_to_host_async(
                op.src_l1_slot,
                dst,
                dma_raw,
                &self.ahead_done_ev,
            )?;
        }
        ops_mem::event_record(&self.ahead_done_ev, dma_raw)?;
        self.ahead_running = true;
        Ok(())
    }

    /// Lets `compute_stream` wait until the slots of [`Self::start_demotes_ahead`] may be written.
    pub(super) fn join_ahead(&mut self, compute_stream: OnecatStream) -> Result<()> {
        if std::mem::take(&mut self.ahead_running) {
            PagedKvArena::wait_dma_event(compute_stream, &self.ahead_done_ev)?;
        }
        Ok(())
    }

    /// Waits on the host for the copies of [`Self::start_demotes_ahead`]: for work that no
    /// [`Self::join_ahead`] stands before, a chunk of the prefill lane or an embedding pass.
    pub(super) fn finish_ahead(&mut self) -> Result<()> {
        if std::mem::take(&mut self.ahead_running) {
            self.dma_stream.sync()?;
        }
        Ok(())
    }

    /// Executes L2 -> L1 state promotions on `dma_stream` BEFORE `restore_gdn_states` reads `dst_l1_slot`.
    pub(crate) fn execute_promotes(
        &mut self,
        runner: &dyn ModelRunner,
        ops: &[StateL2PromoteOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        self.enqueue_promotes(runner, ops, compute_stream)?;
        self.wait_promotes(compute_stream)
    }

    /// Join with `wait_promotes` before any reader uses the restored checkpoint.
    pub(super) fn enqueue_promotes(
        &self,
        runner: &dyn ModelRunner,
        ops: &[StateL2PromoteOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        let dma_raw = self.dma_stream.raw();
        ops_mem::event_record(&self.compute_ready_ev, compute_stream)?;
        ops_mem::stream_wait_event(dma_raw, &self.compute_ready_ev)?;
        for op in ops {
            let src = self.slot_const_ptr(op.l2_state_slot)?;
            runner.prefetch_gdn_slot_from_host_async(
                src,
                op.dst_l1_slot,
                dma_raw,
                &self.dma_done_ev,
            )?;
        }
        ops_mem::event_record(&self.dma_done_ev, dma_raw)
    }

    pub(super) fn wait_promotes(&self, compute_stream: OnecatStream) -> Result<()> {
        PagedKvArena::wait_dma_event(compute_stream, &self.dma_done_ev)
    }

    /// Executes one PP stage step's L2 state demotes (before promotes) and promotes (before
    /// `restore_gdn_states`). Keeps a TP lockstep fallback guard if any chunk were ever unpinned.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_pp_step_ops(
        &mut self,
        runner: &dyn ModelRunner,
        demote_ops: &[StateL2DemoteOp],
        promote_ops: &[StateL2PromoteOp],
        world_size: usize,
        tp_barrier: &Barrier,
        lockstep_failed_gen: &AtomicU64,
        lockstep_gen: &mut u64,
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if !demote_ops.is_empty() {
            if world_size > 1 && self.needs_materialization(demote_ops) {
                *lockstep_gen = lockstep_gen.wrapping_add(1).max(1);
                let sgen = *lockstep_gen;
                tp_barrier.wait();
                let res = self.execute_demotes(runner, demote_ops, compute_stream);
                if res.is_err() {
                    lockstep_failed_gen.store(sgen, Ordering::Release);
                }
                tp_barrier.wait();
                res?;
                if lockstep_failed_gen.load(Ordering::Acquire) == sgen {
                    bail!("peer TP rank failed during PP L2 HostStateSlab chunk materialization");
                }
            } else {
                self.execute_demotes(runner, demote_ops, compute_stream)?;
            }
        }
        if !promote_ops.is_empty() {
            self.execute_promotes(runner, promote_ops, compute_stream)?;
        }
        Ok(())
    }
}

impl Drop for HostStateSlab {
    fn drop(&mut self) {
        let _ = self.dma_stream.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    fn wait_for(made: &AtomicUsize, n: usize) {
        let t = Instant::now();
        while made.load(Ordering::SeqCst) < n && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn feeder_keeps_one_chunk_ahead_and_ends_after_the_last() {
        let made = Arc::new(AtomicUsize::new(0));
        let m = Arc::clone(&made);
        let f = ChunkFeeder::start("t".into(), 3, move || Ok(m.fetch_add(1, Ordering::SeqCst)))
            .expect("thread");
        wait_for(&made, 1);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(made.load(Ordering::SeqCst), 1);
        assert_eq!(f.take().expect("first"), 0);
        wait_for(&made, 2);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(made.load(Ordering::SeqCst), 2);
        assert_eq!(f.take().expect("second"), 1);
        assert_eq!(f.take().expect("third"), 2);
        assert!(f.take().is_err());
        assert_eq!(made.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn feeder_passes_an_error_on_and_stops() {
        let f = ChunkFeeder::<u8>::start("t".into(), 3, || bail!("no memory")).expect("thread");
        assert!(f.take().unwrap_err().to_string().contains("no memory"));
        assert!(f.take().is_err());
    }

    #[test]
    fn dropping_the_feeder_frees_the_chunk_it_holds() {
        let chunk = Arc::new(());
        let c = Arc::clone(&chunk);
        let f = ChunkFeeder::start("t".into(), 2, move || Ok(Arc::clone(&c))).expect("thread");
        let t = Instant::now();
        while Arc::strong_count(&chunk) < 3 && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(f);
        while Arc::strong_count(&chunk) > 1 && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(Arc::strong_count(&chunk), 1);
    }

    #[test]
    fn a_state_copy_without_a_slab_is_an_error() {
        assert!(require_state_slab(None::<()>).is_err());
        assert!(require_state_slab(Some(())).is_ok());
    }

    #[test]
    fn chunk_geometry_bounds_chunk_size_and_slot_coverage() {
        // DeepSeek-V4.1 (~1.5 MiB/slot, 2048 slots) -> 64 slots/chunk (~96 MiB), 32 chunks.
        let (spc, n) = compute_state_chunk_geometry(1_536 * 1024, 2048);
        assert_eq!(spc, 64);
        assert_eq!(n, 32);

        // Muse-Glimmer TP2 (~88 MiB/slot, 64 slots) -> clamped to 4 slots/chunk, 16 chunks.
        let (spc2, n2) = compute_state_chunk_geometry(88 * 1024 * 1024, 64);
        assert_eq!(spc2, 4);
        assert_eq!(n2, 16);

        // Tiny pool (3 slots) -> 3 slots/chunk, 1 chunk.
        let (spc3, n3) = compute_state_chunk_geometry(32 * 1024 * 1024, 3);
        assert_eq!(spc3, 3);
        assert_eq!(n3, 1);
    }

    #[test]
    fn prepinned_budget_caps_auto_pool_but_preserves_explicit_hicache_budget() {
        let mut budget = PrefixStateBudget {
            l2_host_bytes_per_rank: 4 * 1024 * 1024 * 1024,
            l2_auto_enabled: true,
            ..PrefixStateBudget::default()
        };
        assert_eq!(
            compute_prepinned_budget_bytes(&budget),
            AUTO_PREPIN_BYTES_PER_RANK
        );

        budget.l2_auto_enabled = false;
        assert_eq!(
            compute_prepinned_budget_bytes(&budget),
            4 * 1024 * 1024 * 1024
        );

        budget.l2_host_bytes_per_rank = 512 * 1024 * 1024;
        budget.l2_auto_enabled = true;
        assert_eq!(compute_prepinned_budget_bytes(&budget), 512 * 1024 * 1024);
    }

    #[test]
    fn the_chunks_together_hold_exactly_the_slots_of_the_slab() {
        // 13 snapshots of 35 MiB: chunks of 4, and one left over.
        let slot = 35 * 1024 * 1024;
        let chunks: Vec<usize> = (0..4).map(|i| state_chunk_bytes(slot, 13, i)).collect();
        assert_eq!(chunks, [4 * slot, 4 * slot, 4 * slot, slot]);
    }

    /// A slot of the last chunk used first must not put that shorter chunk into the first place.
    #[test]
    fn a_later_chunk_needed_first_keeps_its_place() {
        let mut next = 0;
        let f = ChunkFeeder::start("t".into(), 3, move || {
            next += 1;
            Ok(next - 1)
        })
        .expect("thread");
        let mut chunks = [None, None, None];
        assert_eq!(*chunk_in_order(&mut chunks, 2, &f).expect("chunk"), 2);
        assert_eq!(chunks, [Some(0), Some(1), Some(2)]);
    }
}
