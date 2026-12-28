// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! The weight arena in physical pieces: one copy of the embedding table for all ranks, and the
//! memory of tensors that a model no longer reads given back to the KV pool.
//!
//! Addresses do not change, so no kernel knows. The embedding table is the same on every rank and
//! a step reads a few rows of it, so each rank keeps every `world`-th piece and reads the others
//! over NVLink. The driver needs about as long for a small piece as for a large one, so the arena
//! is cut only where one is shared or given back (`arena_cuts`). `ONECAT_SHARED_EMBED=0|off|false|no` keeps a full table on every rank;
//! `ONECAT_PAGED_ARENA=0|...` allocates the arena in one piece, which turns both off.

use anyhow::{Context, Result};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, Session};

use crate::format::{OnecwManifest, OnecwTensorMeta};
use crate::loader::{LoadedTensor, WeightArena};

/// Unit of a piece of a paged arena (`paged_vram.cpp`).
const PAGE: u64 = 2 << 20;

/// Pieces of the embedding table that each rank keeps.
const SHARES: u64 = 8;

const EMBED_TABLES: [&str; 4] = [
    "embed_tokens.weight",
    "tok_embeddings.weight",
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
];

fn switched_on(var: &str) -> bool {
    !matches!(
        std::env::var(var).as_deref().map(str::trim),
        Ok("0" | "off" | "false" | "no")
    )
}

/// The weight arena, cut at `cuts` where the driver can (else, or when switched off, in one).
pub(crate) fn alloc_arena(sess: &Session, bytes: usize, cuts: &[usize]) -> Result<DeviceBuffer> {
    if switched_on("ONECAT_PAGED_ARENA")
        && let Some(buf) = sess.alloc_paged(bytes, cuts)?
    {
        return Ok(buf);
    }
    Ok(sess.alloc_buffer(bytes)?)
}

/// The embedding table of a model whose LM head is a tensor of its own: a tied head reads the
/// whole table every step and keeps its copy.
fn shared_table(m: &OnecwManifest) -> Option<&OnecwTensorMeta> {
    let head = |n: &str| {
        ["lm_head.weight", "output.weight", "model.lm_head.weight"]
            .iter()
            .any(|h| n.starts_with(h))
    };
    let table = m.tensors.iter().find(|t| {
        t.replicated
            && EMBED_TABLES.contains(&t.name.as_str())
            && t.offset + t.nbytes <= m.replicated_bytes
    })?;
    m.tensors.iter().any(|t| head(&t.name)).then_some(table)
}

/// Where the arena's physical pieces have to begin: around every run of pages that holds only
/// `releasable` tensors, and `SHARES` times per rank inside the embedding table. The ranks' tables
/// lie at the same place, so they are cut alike.
pub(crate) fn arena_cuts(
    m: &OnecwManifest,
    world: usize,
    releasable: fn(&str) -> bool,
) -> Vec<usize> {
    let world = world.max(1) as u64;
    let mut cuts = Vec::new();
    if let Some(t) = shared_table(m).filter(|_| world > 1) {
        let first = t.offset.div_ceil(PAGE);
        let each = ((t.offset + t.nbytes) / PAGE).saturating_sub(first) / world;
        let mut at = first;
        cuts.push(at);
        // Below one page per share the pieces would not come out alike for all ranks.
        for share in 0..if each >= SHARES { SHARES } else { 0 } {
            let pages = each * (share + 1) / SHARES - each * share / SHARES;
            for _ in 0..world {
                at += pages;
                cuts.push(at);
            }
        }
    }
    let extents = |dead: bool| -> Vec<(u64, u64)> {
        let picked = m.tensors.iter().filter(|t| releasable(&t.name) == dead);
        picked.map(|t| (t.offset, t.offset + t.nbytes)).collect()
    };
    for (from, to) in dead_pages(m.arena_bytes, &extents(true), &extents(false)) {
        cuts.extend([from, to]);
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts.into_iter().map(|c| (c * PAGE) as usize).collect()
}

/// Leaves one copy of the embedding table on the ranks together. Every rank must hold the
/// finished replicated prefix. Returns the bytes this rank gave back.
pub(crate) fn share_embedding(
    sess: &Session,
    comm: Option<&Comm>,
    arena: &DeviceBuffer,
    m: &OnecwManifest,
    rank: usize,
    world: usize,
) -> Result<usize> {
    let (Some(comm), Some(table)) = (comm, shared_table(m)) else {
        return Ok(0);
    };
    // Over PCIe every rank keeps its table: a prompt would read three quarters of it through the bus.
    if world <= 1 || !comm.has_nvlink_p2p() || !switched_on("ONECAT_SHARED_EMBED") {
        return Ok(0);
    }
    let stream = sess.comm_stream();
    let mine = sess.alloc_buffer(8)?;
    let all = sess.alloc_buffer(8 * world)?;
    mine.copy_from_host_slice(&[arena.as_ptr() as u64], stream)?;
    ops_comm::all_gather(
        comm,
        DevicePtr::from_buf(&mine),
        DeviceMutPtr::from_buf(&all),
        8,
        OnecatDtype::ONECAT_DTYPE_UINT8,
        stream,
    )?;
    let mut bases = vec![0u64; world];
    all.copy_to_host_slice(&mut bases, stream)?;
    ops_mem::stream_sync(stream)?;
    arena
        .share_pages(&bases, rank, table.offset as usize, table.nbytes as usize)
        .with_context(|| format!("sharing {} between {world} ranks", table.name))
}

/// Page runs `[from, to)` that hold bytes of a `dead` extent and none of a `live` one.
fn dead_pages(arena_bytes: u64, dead: &[(u64, u64)], live: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let count = arena_bytes.div_ceil(PAGE) as usize;
    let touched = |extents: &[(u64, u64)]| {
        let mut on = vec![false; count];
        for &(lo, hi) in extents.iter().filter(|e| e.1 > e.0) {
            on[(lo / PAGE) as usize..hi.div_ceil(PAGE) as usize].fill(true);
        }
        on
    };
    let (dead, live) = (touched(dead), touched(live));
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for i in (0..count).filter(|&i| dead[i] && !live[i]) {
        let i = i as u64;
        match runs.last_mut() {
            Some(r) if r.1 == i => r.1 = i + 1,
            _ => runs.push((i, i + 1)),
        }
    }
    runs
}

fn extent(t: &LoadedTensor) -> (u64, u64) {
    (t.offset, t.offset + t.nbytes)
}

impl WeightArena {
    /// Bytes of the arena still in this rank's VRAM.
    pub fn resident_bytes(&self) -> usize {
        self.arena_bytes() - self.freed
    }

    /// Forgets `names` and frees the pages that held only them. The model must have copied what
    /// it needs, with that work finished on the GPU. Returns the bytes freed.
    pub fn release(&mut self, names: &[String]) -> Result<usize> {
        let dead: Vec<(u64, u64)> = names
            .iter()
            .filter_map(|n| self.tensors.remove(n))
            .map(|t| extent(&t))
            .collect();
        let live: Vec<(u64, u64)> = self.tensors.values().map(extent).collect();
        let mut freed = 0;
        for (from, to) in dead_pages(self.arena_bytes() as u64, &dead, &live) {
            let (at, len) = ((from * PAGE) as usize, ((to - from) * PAGE) as usize);
            freed += self.buffer().release_pages(at, len)?;
        }
        self.freed += freed;
        Ok(freed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_pages_without_a_live_byte_are_dead() {
        let mb = 1 << 20;
        // Dead [1, 9) and [9, 12) MiB, live [0, 1) and [12, 13): pages 1..6 hold only dead bytes.
        let dead = [(mb, 9 * mb), (9 * mb, 12 * mb)];
        let live = [(0, mb), (12 * mb, 13 * mb)];
        assert_eq!(dead_pages(20 * mb, &dead, &live), vec![(1, 6)]);
        // A live tensor inside a dead run splits it.
        let live = [(0, mb), (5 * mb, 5 * mb + 256), (12 * mb, 13 * mb)];
        assert_eq!(dead_pages(20 * mb, &dead, &live), vec![(1, 2), (3, 6)]);
        assert!(dead_pages(20 * mb, &[], &live).is_empty());
    }

    fn manifest(tensors: &[(&str, bool)]) -> OnecwManifest {
        let mut m: OnecwManifest = serde_json::from_str(
            r#"{"format":"1cw_v1","model_arch":"x","rank":0,"world_size":4,"tp_size":4,"pp_size":1,
                "arena_bytes":0,"data_bytes":0,"tensors":[]}"#,
        )
        .expect("manifest");
        m.replicated_bytes = 1 << 30;
        for (i, (name, replicated)) in tensors.iter().enumerate() {
            m.tensors.push(OnecwTensorMeta {
                name: (*name).to_string(),
                offset: (i as u64) << 28,
                nbytes: 1 << 28,
                dtype: "fp16".to_string(),
                layout: "row_major".to_string(),
                shape: vec![1 << 27],
                replicated: *replicated,
                fnv64: 0,
                global_scale: 1.0,
            });
        }
        m
    }

    #[test]
    fn the_arena_is_cut_only_where_pieces_are_shared_or_given_back() {
        let mut m = manifest(&[("embed_tokens.weight", true), ("lm_head.weight", false)]);
        m.arena_bytes = 1 << 30;
        assert!(arena_cuts(&m, 1, |_| false).is_empty());
        // 128 pages for four ranks: 32 pieces of 4 pages.
        let cuts = arena_cuts(&m, 4, |_| false);
        let want: Vec<usize> = (0..=32).map(|i| i * (8 << 20)).collect();
        assert_eq!(cuts, want);
        // A table that does not divide evenly: every rank still keeps as much.
        m.tensors[0].offset = 100;
        m.tensors[0].nbytes = 79 << 20;
        let cuts = arena_cuts(&m, 4, |_| false);
        let sizes: Vec<usize> = cuts.windows(2).map(|w| (w[1] - w[0]) >> 20).collect();
        for rank in 0..4 {
            let kept: usize = sizes.iter().skip(rank).step_by(4).sum();
            assert_eq!(kept, 18, "rank {rank} of {sizes:?}");
        }
        // The head is given back: a cut on each side of it.
        let cuts = arena_cuts(&m, 1, |n| n.starts_with("lm_head"));
        assert_eq!(cuts, vec![256 << 20, 512 << 20]);
    }

    #[test]
    fn a_tied_or_sharded_embedding_is_not_shared() {
        let name = |m: &OnecwManifest| shared_table(m).map(|t| t.name.clone());
        let own_head = manifest(&[
            ("embed_tokens.weight", true),
            ("lm_head.weight_packed", false),
        ]);
        assert_eq!(name(&own_head).as_deref(), Some("embed_tokens.weight"));
        assert_eq!(name(&manifest(&[("embed_tokens.weight", true)])), None);
        let sharded = manifest(&[("embed_tokens.weight", false), ("lm_head.weight", false)]);
        assert_eq!(name(&sharded), None);
    }
}
