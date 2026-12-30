// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Block copies `source -> destination` in a paged KV pool that Decode Context Parallelism (DCP)
//! shards over the ranks: virtual block `v` is block `v / dcp_size` of rank `v % dcp_size`. A
//! rank copies the pairs whose ends share a shard in its own memory. A pair whose ends live on two
//! ranks goes through a broadcast, because the shard-local kernel skips it on both.

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, PinnedBuf};

use super::require_comm;

/// One paged buffer of the pool.
///
/// `bytes_per_block` is a multiple of 16: the shard-local kernel copies 16 bytes at a time.
#[derive(Clone, Copy)]
pub struct DcpBlockRegion {
    pub base: DeviceMutPtr,
    pub bytes_per_block: usize,
}

/// The pool a copy works on.
#[derive(Clone, Copy)]
pub struct DcpBlockPool<'a> {
    /// The DCP group, or a wider one whose ranks `0..dcp_size` are the DCP ranks; only read for
    /// cross-shard pairs.
    pub comm: Option<&'a Comm>,
    pub dcp_size: usize,
    pub dcp_rank: usize,
    /// The virtual block every rank holds, and its index in each rank's buffers.
    pub dummy_block: i32,
    pub phys_dummy_block: i32,
    pub regions: &'a [DcpBlockRegion],
}

/// Pre-allocated buffers for the pair lists and for the blocks in transit.
pub struct DcpCopyStaging<'a> {
    pub host_src: &'a mut PinnedBuf<i32>,
    pub host_dst: &'a mut PinnedBuf<i32>,
    pub device_src: &'a DeviceBuffer,
    pub device_dst: &'a DeviceBuffer,
    /// Holds one block of every region; only written for cross-shard pairs.
    pub scratch: &'a DeviceBuffer,
}

/// Copies block `src[i]` to block `dst[i]` in every region of the pool. Negative and identical
/// pairs are skipped. No destination may be the source of another pair.
///
/// Collective when a pair crosses shards: every rank of the group calls it with the same pairs and
/// regions.
pub fn copy_dcp_blocks(
    pool: DcpBlockPool<'_>,
    src: &[i32],
    dst: &[i32],
    staging: DcpCopyStaging<'_>,
    stream: OnecatStream,
) -> Result<()> {
    let dcp = pool.dcp_size.max(1);
    let scratch = staging.scratch;
    let mut local_src = Vec::with_capacity(src.len());
    let mut local_dst = Vec::with_capacity(dst.len());
    let mut cross = Vec::new();
    for (&s, &d) in src.iter().zip(dst) {
        if s < 0 || d < 0 || s == d {
            continue;
        }
        let dummy = s == pool.dummy_block || d == pool.dummy_block;
        if dummy || s as usize % dcp == d as usize % dcp {
            local_src.push(s);
            local_dst.push(d);
        } else {
            cross.push((s, d));
        }
    }
    copy_local(&pool, &local_src, &local_dst, staging, stream)?;
    if cross.is_empty() {
        return Ok(());
    }
    copy_cross(&pool, &cross, scratch, stream)
}

/// Pairs whose ends one rank holds both of, or neither: the kernel filters by shard.
fn copy_local(
    pool: &DcpBlockPool<'_>,
    src: &[i32],
    dst: &[i32],
    staging: DcpCopyStaging<'_>,
    stream: OnecatStream,
) -> Result<()> {
    let cap = staging.host_src.len().min(staging.host_dst.len());
    ensure!(
        src.is_empty() || cap > 0,
        "DCP KV block copy without pair staging"
    );
    for (chunk, (src, dst)) in src
        .chunks(cap.max(1))
        .zip(dst.chunks(cap.max(1)))
        .enumerate()
    {
        // The host buffers are read asynchronously: the previous chunk must be uploaded first.
        if chunk > 0 {
            ops_mem::stream_sync(stream)?;
        }
        staging.host_src[..src.len()].copy_from_slice(src);
        staging.host_dst[..dst.len()].copy_from_slice(dst);
        staging
            .device_src
            .copy_from_host_slice(&staging.host_src[..src.len()], stream)?;
        staging
            .device_dst
            .copy_from_host_slice(&staging.host_dst[..dst.len()], stream)?;
        for region in pool.regions {
            ops_mla::kv_block_copy_bytes(
                &ops_mla::KvBlockCopyBytesArgs {
                    cache_bytes: region.base,
                    src_vblocks: DevicePtr::from_buf(staging.device_src),
                    dst_vblocks: DevicePtr::from_buf(staging.device_dst),
                    num_pairs: src.len() as i32,
                    bytes_per_block: region.bytes_per_block as i32,
                    dcp_size: pool.dcp_size.max(1) as i32,
                    dcp_rank: pool.dcp_rank as i32,
                    virtual_dummy_block: pool.dummy_block,
                    phys_dummy_block: pool.phys_dummy_block,
                },
                stream,
            )?;
        }
    }
    Ok(())
}

/// One broadcast per pair: the owner of the source block packs its regions, the owner of the
/// destination block unpacks them.
fn copy_cross(
    pool: &DcpBlockPool<'_>,
    pairs: &[(i32, i32)],
    scratch: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<()> {
    let comm = require_comm(pool.comm, "DCP cross-rank KV block copy")?;
    let total: usize = pool.regions.iter().map(|r| r.bytes_per_block).sum();
    ensure!(
        total <= scratch.len(),
        "DCP cross-rank KV block copy needs {total} scratch bytes, has {}",
        scratch.len()
    );
    let packed = DeviceMutPtr::from_buf(scratch);
    let dcp = pool.dcp_size;
    for &(src, dst) in pairs {
        let (src, dst) = (src as usize, dst as usize);
        if pool.dcp_rank == src % dcp {
            let mut off = 0;
            for r in pool.regions {
                ops_mem::memcpy_d2d_async(
                    packed.byte_add(off),
                    DevicePtr::from(r.base.byte_add(src / dcp * r.bytes_per_block)),
                    r.bytes_per_block,
                    stream,
                )?;
                off += r.bytes_per_block;
            }
        }
        ops_comm::broadcast(comm, packed, total, (src % dcp) as i32, stream)?;
        if pool.dcp_rank == dst % dcp {
            let mut off = 0;
            for r in pool.regions {
                ops_mem::memcpy_d2d_async(
                    r.base.byte_add(dst / dcp * r.bytes_per_block),
                    DevicePtr::from(packed.byte_add(off)),
                    r.bytes_per_block,
                    stream,
                )?;
                off += r.bytes_per_block;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "dcp_block_copy_tests.rs"]
mod tests;
