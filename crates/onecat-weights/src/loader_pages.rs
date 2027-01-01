// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! The weight arena in physical pieces: one copy of the embedding table and of the picture encoder's
//! blocks for all ranks, and the memory of tensors that a model no longer reads given back to the
//! KV pool.
//!
//! Addresses do not change, so no kernel knows. The embedding table is the same on every rank and
//! a step reads a few rows of it, so each rank keeps every `world`-th piece and reads the others
//! over NVLink. The blocks of a picture encoder are the same on every rank too and lie idle between
//! pictures; its tower copies one block at a time into its scratch before it runs. The driver needs about as long for a small piece as for a large one, so the arena
//! is cut only where one is shared or given back (`arena_cuts`). `ONECAT_SHARED_EMBED=0|off|false|no` keeps a full table on every rank,
//! `ONECAT_SHARED_VISION=0|...` a full encoder;
//! `ONECAT_PAGED_ARENA=0|...` allocates the arena in one piece, which turns all of it off.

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

/// Pages of a piece of the encoder's blocks. A block has fifteen, so a rank that fetches one reads from
/// all others at once, over all of its links.
const FETCH_PAGES: u64 = 1;

/// Whole pages `[from, to)` that the ranks keep one copy of together, `shares` pieces each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SharedRun {
    from: u64,
    to: u64,
    shares: u64,
}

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

/// The embedding table, and what holds nothing but `shareable` tensors.
fn shared_runs(m: &OnecwManifest, world: u64, shareable: fn(&str) -> bool) -> Vec<SharedRun> {
    let mut runs = Vec::new();
    if let Some(t) = shared_table(m)
        && switched_on("ONECAT_SHARED_EMBED")
    {
        runs.push(SharedRun {
            from: t.offset.div_ceil(PAGE),
            to: (t.offset + t.nbytes) / PAGE,
            shares: SHARES,
        });
    }
    if switched_on("ONECAT_SHARED_VISION") {
        let shared = |t: &OnecwTensorMeta| {
            t.replicated && t.offset + t.nbytes <= m.replicated_bytes && shareable(&t.name)
        };
        let extents = |want: bool| -> Vec<(u64, u64)> {
            let picked = m.tensors.iter().filter(|t| shared(t) == want);
            picked.map(|t| (t.offset, t.offset + t.nbytes)).collect()
        };
        let blocks = dead_pages(m.arena_bytes, &extents(true), &extents(false));
        runs.extend(blocks.into_iter().map(|(from, to)| SharedRun {
            from,
            to,
            shares: (to - from) / world / FETCH_PAGES,
        }));
    }
    // Below one page per share the pieces would not come out alike for all ranks.
    runs.retain(|r| r.shares > 0 && r.to >= r.from + world * r.shares);
    runs
}

/// Where the arena's physical pieces have to begin: around every run of pages that holds only
/// `releasable` tensors, and `shares` times per rank inside every shared run. The ranks' replicated
/// tensors lie at the same place, so they are cut alike.
pub(crate) fn arena_cuts(
    m: &OnecwManifest,
    world: usize,
    releasable: fn(&str) -> bool,
    shareable: fn(&str) -> bool,
) -> Vec<usize> {
    let world = world.max(1) as u64;
    let mut cuts = Vec::new();
    let runs = if world > 1 {
        shared_runs(m, world, shareable)
    } else {
        Vec::new()
    };
    for run in runs {
        let each = (run.to - run.from) / world;
        let mut at = run.from;
        cuts.push(at);
        for share in 0..run.shares {
            let pages = each * (share + 1) / run.shares - each * share / run.shares;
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

/// Leaves one copy of the embedding table and of the `shareable` tensors on the ranks together.
/// Every rank must hold the finished replicated prefix. Returns the bytes this rank gave back, and
/// where the arena holds shared `shareable` tensors.
pub(crate) fn share_replicated(
    sess: &Session,
    comm: Option<&Comm>,
    arena: &DeviceBuffer,
    m: &OnecwManifest,
    (rank, world): (usize, usize),
    shareable: fn(&str) -> bool,
) -> Result<(usize, Vec<(u64, u64)>)> {
    let runs = shared_runs(m, world.max(1) as u64, shareable);
    let (Some(comm), true) = (comm, world > 1 && !runs.is_empty()) else {
        return Ok((0, Vec::new()));
    };
    // Over PCIe every rank keeps its copies: a prompt would read three quarters of the table and of
    // the encoder through the bus.
    if !comm.has_nvlink_p2p() {
        return Ok((0, Vec::new()));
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
    let table = shared_table(m).map(|t| t.offset.div_ceil(PAGE));
    let (mut freed, mut elsewhere) = (0, Vec::new());
    for SharedRun { from, to, .. } in runs {
        let (at, len) = ((from * PAGE) as usize, ((to - from) * PAGE) as usize);
        let bytes = arena
            .share_pages(&bases, rank, at, len)
            .with_context(|| format!("sharing {} MiB between {world} ranks", len >> 20))?;
        if bytes > 0 && Some(from) != table {
            elsewhere.push((from * PAGE, to * PAGE));
        }
        freed += bytes;
    }
    Ok((freed, elsewhere))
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
    pub fn arena_bytes(&self) -> usize {
        self.buffer().len()
    }

    /// Whether parts of `name` lie in the memory of other ranks (`LoadOptions::shareable`), so that
    /// a kernel should not read it more than once.
    pub fn is_shared(&self, name: &str) -> bool {
        self.tensors.get(name).is_some_and(|t| {
            let (from, to) = extent(t);
            self.elsewhere.iter().any(|&(a, b)| from < b && to > a)
        })
    }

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
        assert!(arena_cuts(&m, 1, |_| false, |_| false).is_empty());
        // 128 pages for four ranks: 32 pieces of 4 pages.
        let cuts = arena_cuts(&m, 4, |_| false, |_| false);
        let want: Vec<usize> = (0..=32).map(|i| i * (8 << 20)).collect();
        assert_eq!(cuts, want);
        // A table that does not divide evenly: every rank still keeps as much.
        m.tensors[0].offset = 100;
        m.tensors[0].nbytes = 79 << 20;
        let cuts = arena_cuts(&m, 4, |_| false, |_| false);
        let sizes: Vec<usize> = cuts.windows(2).map(|w| (w[1] - w[0]) >> 20).collect();
        for rank in 0..4 {
            let kept: usize = sizes.iter().skip(rank).step_by(4).sum();
            assert_eq!(kept, 18, "rank {rank} of {sizes:?}");
        }
        // The head is given back: a cut on each side of it.
        let cuts = arena_cuts(&m, 1, |n| n.starts_with("lm_head"), |_| false);
        assert_eq!(cuts, vec![256 << 20, 512 << 20]);
    }

    #[test]
    fn the_blocks_of_a_picture_encoder_are_shared_as_one_run() {
        let blocks: fn(&str) -> bool = |n| n.starts_with("visual.blocks.");
        let mut m = manifest(&[
            ("lm_head.weight", false),
            ("visual.blocks.0.norm1.weight", true),
            ("visual.blocks.1.norm1.weight", true),
            ("visual.merger.norm.weight", true),
        ]);
        m.arena_bytes = 1 << 30;
        assert!(shared_runs(&m, 4, |_| false).is_empty());
        // The two blocks lie side by side from 256 to 768 MiB.
        let runs = |m: &OnecwManifest| -> Vec<(u64, u64)> {
            let runs = shared_runs(m, 4, blocks);
            runs.iter().map(|r| (r.from, r.to)).collect()
        };
        assert_eq!(runs(&m), vec![(128, 384)]);
        // Pieces of one page, so that every block lies on all ranks.
        let cuts = arena_cuts(&m, 4, |_| false, blocks);
        let want: Vec<usize> = (0..=256).map(|i| (256 << 20) + i * (2 << 20)).collect();
        assert_eq!(cuts, want);
        assert!(arena_cuts(&m, 1, |_| false, blocks).is_empty());
        // A page that also holds a byte of another tensor stays on every rank.
        m.tensors[1].offset += 100;
        m.tensors[1].nbytes -= 100;
        m.tensors[3].offset -= 100;
        assert_eq!(runs(&m), vec![(128, 383)]);
        // A tensor that is not in the replicated prefix differs between the ranks.
        m.replicated_bytes = 512 << 20;
        assert_eq!(runs(&m), vec![(128, 256)]);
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
