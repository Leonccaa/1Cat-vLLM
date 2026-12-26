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

use anyhow::{Result, bail};
use onecat_kv::{StateL2DemoteOp, StateL2PromoteOp};
use onecat_models::ModelRunner;
use onecat_models::blocks::PagedKvArena;
use onecat_ops::host::{reset_thread_numa_policy, set_thread_numa_interleave};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Event, HostMutPtr, HostPtr, OnecatStream, PinnedBuf, Session, Stream};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use std::sync::mpsc::{Receiver, sync_channel};
use tracing::{info, warn};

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

fn chunk_slots(index: usize, width: usize, slots: usize) -> usize {
    width.min(slots - index * width)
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

/// Makes chunks on a thread of its own, one ahead of their use. The thread ends after `count` chunks,
/// after an error, or when the feeder is dropped.
pub(super) struct ChunkFeeder<T> {
    ready: Receiver<Result<T>>,
}

impl<T: Send + 'static> ChunkFeeder<T> {
    pub(super) fn start(
        name: String,
        count: usize,
        mut make: impl FnMut(usize) -> Result<T> + Send + 'static,
    ) -> Result<Self> {
        // No room in the channel: the thread holds one finished chunk until it is taken.
        let (tx, ready) = sync_channel(0);
        std::thread::Builder::new().name(name).spawn(move || {
            for index in 0..count {
                let made = make(index);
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

/// Per-rank bounded, chunked, lazy-pinned L2 CPU host slab for Premix decoupled prefix states.
pub(super) struct HostStateSlab {
    slot_bytes: usize,
    max_slots: usize,
    slots_per_chunk: usize,
    chunks: Vec<Option<HostChunkBuf>>,
    feeder: Option<ChunkFeeder<HostChunkBuf>>,
    pool: Option<super::host_kv_slab::Depot>,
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

        info!(
            rank,
            max_slots,
            slot_mb = format_args!("{:.2}", slot_bytes as f64 / (1024.0 * 1024.0)),
            ceiling_mb = format_args!("{:.1}", (max_slots * slot_bytes) as f64 / (1024.0 * 1024.0)),
            slots_per_chunk,
            auto_enabled = plan.prefix_state.l2_auto_enabled,
            "initialized lazy-pinned Premix L2 HostStateSlab (one chunk pinned ahead)"
        );

        let device_id = sess.device_id();
        let feeder = if pool.is_some() {
            None
        } else {
            Some(ChunkFeeder::start(
                format!("state-pin-{rank}"),
                num_chunks,
                move |index| {
                    let chunk_bytes = chunk_slots(index, slots_per_chunk, max_slots) * slot_bytes;
                    let _numa = NumaInterleaveGuard::enter();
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
            chunks: Vec::with_capacity(num_chunks),
            feeder,
            pool,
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
                && self
                    .chunks
                    .get(op.l2_state_slot / self.slots_per_chunk)
                    .is_none_or(Option::is_none)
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
        if let Some(pool) = &self.pool {
            if chunk_idx >= self.chunks.len() {
                self.chunks.resize_with(chunk_idx + 1, || None);
            }
            if self.chunks[chunk_idx].is_none() {
                self.chunks[chunk_idx] = Some(HostChunkBuf::Pinned(pool.lock().take()?));
            }
        } else {
            // Keep the regular feeder in order: its last chunk can be shorter.
            while self.chunks.len() <= chunk_idx {
                let buf = self
                    .feeder
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing state feeder"))?
                    .take()?;
                self.chunks.push(Some(buf));
            }
        }
        let chunk = self.chunks[chunk_idx]
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("missing private RAM segment {chunk_idx}"))?;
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
        let chunk = self.chunks.get(chunk_idx).and_then(Option::as_ref).ok_or_else(|| {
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
        let chunk = self.chunks.get(chunk_idx).and_then(Option::as_ref).ok_or_else(|| {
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

    /// Join with `wait_promotes` before any reader uses the restored checkpoint.
    pub(super) fn enqueue_promotes(
        &self,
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
        ops_mem::event_record(&self.dma_done_ev, dma_raw)
    }

    pub(super) fn wait_promotes(&self, compute_stream: OnecatStream) -> Result<()> {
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
        let f = ChunkFeeder::start("t".into(), 3, move |_| Ok(m.fetch_add(1, Ordering::SeqCst)))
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
        let f = ChunkFeeder::<u8>::start("t".into(), 3, |_| bail!("no memory")).expect("thread");
        assert!(f.take().unwrap_err().to_string().contains("no memory"));
        assert!(f.take().is_err());
    }

    #[test]
    fn dropping_the_feeder_frees_the_chunk_it_holds() {
        let chunk = Arc::new(());
        let c = Arc::clone(&chunk);
        let f = ChunkFeeder::start("t".into(), 2, move |_| Ok(Arc::clone(&c))).expect("thread");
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
    fn chunk_geometry_bounds_chunk_size_and_slot_coverage() {
        // DeepSeek-V4.1 (~1.5 MiB/slot, 2048 slots) -> 64 slots/chunk (~96 MiB), 32 chunks.
        let (spc, n) = compute_state_chunk_geometry(1_536 * 1024, 2048);
        assert_eq!(spc, 64);
        assert_eq!(n, 32);

        // Muse-Glimmer TP2 (~88 MiB/slot, 64 slots) -> clamped to 4 slots/chunk, 16 chunks.
        let (spc2, n2) = compute_state_chunk_geometry(88 * 1024 * 1024, 64);
        assert_eq!(spc2, 4);
        assert_eq!(n2, 16);

        // 132 states of this size fit in 2 GiB. Rounding up to 136 exceeds it.
        let (width, count) = compute_state_chunk_geometry(16_107_520, 132);
        assert_eq!(chunk_slots(count - 1, width, 132), 4);
        assert_eq!(
            (0..count)
                .map(|i| chunk_slots(i, width, 132))
                .sum::<usize>(),
            132
        );

        // Tiny pool (3 slots) -> 3 slots/chunk, 1 chunk.
        let (spc3, n3) = compute_state_chunk_geometry(32 * 1024 * 1024, 3);
        assert_eq!(spc3, 3);
        assert_eq!(n3, 1);
    }
}
