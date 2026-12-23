// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Bounded Chunked Lazy-Pinned L2 CPU Prefix-State Slab (`HostStateSlab`).
//
// Eliminates both:
//   1. Unbounded per-slot hot-path `cudaHostAlloc` stalls (`RankHiCacheHost::gdn_bufs`), and
//   2. Startup pinning latency & host RAM lockup when L1 GPU prefix slots never overflow.
//
// Chunks (`<= 128 MiB` each) are allocated lazily on first L1 -> L2 state demotion inside a
// Linux NUMA interleave guard, strictly bounded by `plan.prefix_state.l2_host_bytes_per_rank`.

use anyhow::{Result, bail};
use onecat_kv::{StateL2DemoteOp, StateL2PromoteOp};
use onecat_models::ModelRunner;
use onecat_models::blocks::PagedKvArena;
use onecat_ops::host::{reset_thread_numa_policy, set_thread_numa_interleave};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Event, HostMutPtr, HostPtr, OnecatStream, PinnedBuf, Session, Stream};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use tracing::info;

const TARGET_CHUNK_BYTES: usize = 128 * 1024 * 1024;
const MIN_SLOTS_PER_CHUNK: usize = 4;
const MAX_SLOTS_PER_CHUNK: usize = 64;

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

/// Per-rank bounded, chunked, lazy-pinned L2 CPU host slab for Premix decoupled prefix states.
pub(super) struct HostStateSlab {
    slot_bytes: usize,
    max_slots: usize,
    slots_per_chunk: usize,
    chunks: Vec<Option<PinnedBuf<u8>>>,
    dma_stream: Stream,
    compute_ready_ev: Event,
    dma_done_ev: Event,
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
    ) -> Result<Option<Self>> {
        let slot_bytes = runner.gdn_host_bytes_per_slot();
        if !rank_state_slab_enabled(plan, model_cfg, runner.num_gdn_prefix_slots(), slot_bytes) {
            return Ok(None);
        }
        let budget_bytes = plan.prefix_state.l2_host_bytes_per_rank as usize;
        let max_slots = (budget_bytes / slot_bytes).min(plan.prefix_state.l2_host_slots);
        if max_slots == 0 {
            return Ok(None);
        }

        // Ensure GPU `page_first` staging packer is ready even in State-Only L2 mode (when full
        // KV HiCache is off) so SWA-ring models pack tails in 1 fused kernel + coalesced DMA.
        runner.init_hicache_packer(sess, stream)?;

        let (slots_per_chunk, num_chunks) = compute_state_chunk_geometry(slot_bytes, max_slots);
        let dma_stream = Stream::new(sess, false)?;
        let compute_ready_ev = Event::new(sess, false)?;
        let dma_done_ev = Event::new(sess, false)?;

        info!(
            rank,
            max_slots,
            slot_mb = format_args!("{:.2}", slot_bytes as f64 / (1024.0 * 1024.0)),
            ceiling_mb = format_args!("{:.1}", (max_slots * slot_bytes) as f64 / (1024.0 * 1024.0)),
            slots_per_chunk,
            auto_enabled = plan.prefix_state.l2_auto_enabled,
            "initialized lazy-pinned Premix L2 HostStateSlab (0B pinned at boot)"
        );

        let mut chunks = Vec::with_capacity(num_chunks);
        chunks.resize_with(num_chunks, || None);
        Ok(Some(Self {
            slot_bytes,
            max_slots,
            slots_per_chunk,
            chunks,
            dma_stream,
            compute_ready_ev,
            dma_done_ev,
        }))
    }

    #[inline]
    pub(super) fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// True iff any target L2 slot in `ops` belongs to a chunk not yet pinned via `cudaHostAlloc`.
    #[inline]
    pub(super) fn needs_materialization(&self, ops: &[StateL2DemoteOp]) -> bool {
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
        if self.chunks[chunk_idx].is_none() {
            let chunk_start = chunk_idx * self.slots_per_chunk;
            let chunk_slots = (self.max_slots - chunk_start).min(self.slots_per_chunk);
            let chunk_bytes = chunk_slots
                .checked_mul(self.slot_bytes)
                .ok_or_else(|| anyhow::anyhow!("HostStateSlab chunk byte size overflow"))?;
            let _numa = NumaInterleaveGuard::enter();
            self.chunks[chunk_idx] = Some(PinnedBuf::zeroed(chunk_bytes)?);
        }
        let chunk = self.chunks[chunk_idx]
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("HostStateSlab chunk {chunk_idx} missing"))?;
        Ok(chunk.as_host_mut_ptr().byte_add(in_chunk * self.slot_bytes))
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

    /// Executes L1 -> L2 state demotions on `dma_stream` BEFORE `tail_saves`, promotes, or
    /// `save_gdn_states` can overwrite the recycled L1 slot (zero WAR hazard).
    pub(super) fn execute_demotes(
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

    /// Executes L2 -> L1 state promotions on `dma_stream` BEFORE `restore_gdn_states` reads `dst_l1_slot`.
    pub(super) fn execute_promotes(
        &mut self,
        runner: &dyn ModelRunner,
        ops: &[StateL2PromoteOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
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
        ops_mem::event_record(&self.dma_done_ev, dma_raw)?;
        PagedKvArena::wait_dma_event(compute_stream, &self.dma_done_ev)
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
}
