// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Card test of [`copy_dcp_blocks`] on a DCP group of two ranks: pairs on one shard and pairs
//! across the shards, checked byte for byte against a host model of the sharded pool.
//!
//! Needs two cards (devices 0 and 1, picked with CUDA_VISIBLE_DEVICES).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, PinnedBuf, Session, stream_sync};

use super::{DcpBlockPool, DcpBlockRegion, DcpCopyStaging, copy_dcp_blocks};

const RANKS: usize = 2;
/// Virtual blocks `0..DUMMY` are sharded; block `DUMMY` is held by both ranks at `PHYS_DUMMY`.
const DUMMY: i32 = 10;
const PHYS_DUMMY: i32 = 5;
const PHYS_BLOCKS: usize = PHYS_DUMMY as usize + 1;
/// Two regions of different block sizes.
const REGION_BYTES: [usize; 2] = [48, 32];
/// Two copies, one after the other. The first goes across the shards in both directions (0 -> 3,
/// 5 -> 2), makes one pair on each shard (4 -> 6, 1 -> 7), reads the dummy block (DUMMY -> 8) and
/// has two pairs that copy nothing. The second writes the dummy block (9 -> DUMMY), which only the
/// holder of block 9 can do.
const COPIES: [(&[i32], &[i32]); 2] = [
    (&[0, 4, 5, -1, 1, DUMMY, 6], &[3, 6, 2, 0, 7, 8, 6]),
    (&[9], &[DUMMY]),
];

fn initial(rank: usize, region: usize) -> Vec<u8> {
    (0..PHYS_BLOCKS * REGION_BYTES[region])
        .map(|i| (rank * 101 + region * 53 + i) as u8)
        .collect()
}

/// Index of block `v` in the buffers of `rank`, if that rank holds it.
fn physical(v: usize, rank: usize) -> Option<usize> {
    if v == DUMMY as usize {
        return Some(PHYS_DUMMY as usize);
    }
    (v % RANKS == rank).then_some(v / RANKS)
}

fn expected(region: usize) -> Vec<Vec<u8>> {
    let bytes = REGION_BYTES[region];
    let mut pools: Vec<Vec<u8>> = (0..RANKS).map(|rank| initial(rank, region)).collect();
    for (src, dst) in COPIES {
        let before = pools.clone();
        for (&s, &d) in src.iter().zip(dst) {
            if s < 0 || s == d {
                continue;
            }
            let (s, d) = (s as usize, d as usize);
            for (rank, pool) in pools.iter_mut().enumerate() {
                let Some(to) = physical(d, rank) else {
                    continue;
                };
                // A block of another shard arrives by broadcast; the dummy block never does.
                let owner = if physical(s, rank).is_some() {
                    rank
                } else if d != DUMMY as usize {
                    s % RANKS
                } else {
                    continue;
                };
                let from = physical(s, owner).expect("owner holds the source") * bytes;
                pool[to * bytes..][..bytes].copy_from_slice(&before[owner][from..from + bytes]);
            }
        }
    }
    pools
}

fn run_rank(session: &Session, comm: &Comm, rank: usize) -> Result<Vec<Vec<u8>>> {
    let stream = session.compute_stream();
    let mut buffers: Vec<DeviceBuffer> = Vec::new();
    for (region, bytes) in REGION_BYTES.into_iter().enumerate() {
        let buffer = session.alloc_buffer(PHYS_BLOCKS * bytes)?;
        buffer.copy_from_host_slice(&initial(rank, region), stream)?;
        stream_sync(stream)?;
        buffers.push(buffer);
    }
    let regions: Vec<DcpBlockRegion> = buffers
        .iter()
        .zip(REGION_BYTES)
        .map(|(buffer, bytes_per_block)| DcpBlockRegion {
            base: DeviceMutPtr::from_buf(buffer),
            bytes_per_block,
        })
        .collect();
    // Room for one pair, so the two local pairs of a shard go in separate chunks.
    let mut host_src = PinnedBuf::<i32>::zeroed(1)?;
    let mut host_dst = PinnedBuf::<i32>::zeroed(1)?;
    let device_src = session.alloc_buffer(4)?;
    let device_dst = session.alloc_buffer(4)?;
    let scratch = session.alloc_buffer(REGION_BYTES.iter().sum())?;
    for (src, dst) in COPIES {
        copy_dcp_blocks(
            DcpBlockPool {
                comm: Some(comm),
                dcp_size: RANKS,
                dcp_rank: rank,
                dummy_block: DUMMY,
                phys_dummy_block: PHYS_DUMMY,
                regions: &regions,
            },
            src,
            dst,
            DcpCopyStaging {
                host_src: &mut host_src,
                host_dst: &mut host_dst,
                device_src: &device_src,
                device_dst: &device_dst,
                scratch: &scratch,
            },
            stream,
        )?;
        // The host pair buffers are reused by the next copy.
        stream_sync(stream)?;
    }
    let mut read = Vec::new();
    for (buffer, bytes) in buffers.iter().zip(REGION_BYTES) {
        let mut host = vec![0u8; PHYS_BLOCKS * bytes];
        ops_mem::memcpy_d2h_slice_async(&mut host, buffer.into(), stream)?;
        stream_sync(stream)?;
        read.push(host);
    }
    Ok(read)
}

#[test]
#[ignore = "needs two cards"]
fn copies_blocks_within_and_across_dcp_shards() -> Result<()> {
    let sessions = vec![Session::new(0)?, Session::new(1)?];
    let comms = Comm::create_local_p2p(&sessions)?;
    let handles: Vec<_> = sessions
        .into_iter()
        .zip(comms)
        .enumerate()
        .map(|(rank, (session, comm))| {
            // The session and communicator outlive both ranks' work: they are handed back.
            std::thread::spawn(move || {
                let read = run_rank(&session, &comm, rank);
                (read, comm, session)
            })
        })
        .collect();
    let results: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().expect("rank thread panicked"))
        .collect();
    for (rank, (read, _, _)) in results.iter().enumerate() {
        let read = read.as_ref().expect("rank failed");
        for (region, bytes) in read.iter().enumerate() {
            assert_eq!(
                *bytes,
                expected(region)[rank],
                "rank {rank} region {region}"
            );
        }
    }
    Ok(())
}
