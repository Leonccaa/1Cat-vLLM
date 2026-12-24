// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Self-check of the copy threads on a real device. No weights, no engine. Run by name:
//! `cargo test -p onecat-models --lib hostkv_snapshot::device::tests:: -- --ignored
//! --test-threads=1 --nocapture`. Uses device 0 and about 1.3 GiB of VRAM.

use std::sync::Mutex;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use anyhow::ensure;
use onecat_ops::{DeviceBuffer, DevicePtr};

use super::super::{HostKvSnapshotDirection, HostKvSnapshotLayout, StatePiece};
use super::*;

use HostKvSnapshotDirection::{Restore, Save};

const HALF: usize = 4 << 20;
const SLOTS: usize = 4;
const HOST: usize = 16;
const LAYERS: usize = 13;
const WIDTH: usize = 132;
const BLOCKS: usize = 640; // the last one is the dummy
const PAGES: usize = 300;
const POISON: u8 = 0xee;
const STALL_BYTES: usize = 512 << 20;
const STALL: Duration = Duration::from_millis(400);

/// Three state buffers whose parts cross half boundaries, then the index layers.
struct Source {
    state: Vec<(DeviceBuffer, usize)>,
    index: Vec<DeviceBuffer>,
    layers: Vec<DeviceMutPtr>,
    host: Mutex<Vec<[u8; HOST]>>,
}

impl SnapshotSource<DeviceMutPtr> for Source {
    fn layout(&self) -> HostKvSnapshotLayout {
        HostKvSnapshotLayout {
            state_bytes: self.state.iter().map(|&(_, n)| n).sum::<usize>() + HOST,
            draft_window_pages: 0,
            index_layers: LAYERS,
            index_block_bytes_per_layer: WIDTH,
            index_page_bytes: LAYERS * WIDTH,
        }
    }

    fn index(&self) -> (&[DeviceMutPtr], usize) {
        (&self.layers, BLOCKS - 1)
    }

    fn state_parts(&self, slot: i32, _: &[i32]) -> CopyResult<Vec<StatePiece>> {
        if !(0..SLOTS as i32).contains(&slot) {
            return Err("bad slot".into());
        }
        Ok(self
            .state
            .iter()
            .map(|(buf, n)| StatePiece {
                gpu: Some(DeviceMutPtr::from_buf_offset(buf, slot as usize * n)),
                bytes: *n,
            })
            .collect())
    }

    fn host_state(&self, slot: i32) -> Vec<u8> {
        self.host.lock().unwrap()[slot as usize].to_vec()
    }

    fn set_host_state(&self, slot: i32, state: &[u8]) -> CopyResult<()> {
        self.host.lock().unwrap()[slot as usize] = state.try_into()?;
        Ok(())
    }
}

/// Device time that keeps a stream busy without touching the tested buffers.
struct Stall {
    buf: DeviceBuffer,
    copies: usize,
}

impl Stall {
    fn new(sess: &Session) -> Result<Self> {
        let stream = sess.compute_stream();
        let mut stall = Self {
            buf: sess.alloc_zeroed(STALL_BYTES * 2, stream)?,
            copies: 32,
        };
        stall.enqueue(stream)?;
        mem::stream_sync(stream)?;
        let start = Instant::now();
        stall.enqueue(stream)?;
        mem::stream_sync(stream)?;
        let each = start.elapsed() / stall.copies as u32;
        // The hardware accepts a bounded number of queued commands without blocking.
        stall.copies = (STALL.as_nanos() / each.as_nanos().max(1) + 1).min(700) as usize;
        println!("stall: {} copies of {:?}", stall.copies, each);
        Ok(stall)
    }

    fn enqueue(&self, stream: OnecatStream) -> Result<()> {
        for _ in 0..self.copies {
            mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&self.buf, STALL_BYTES),
                DevicePtr::from_buf(&self.buf),
                STALL_BYTES,
                stream,
            )?;
        }
        Ok(())
    }
}

struct Rig {
    source: Arc<Source>,
    stall: Stall,
    replies: Receiver<HostKvSnapshotResult>,
    tx: std::sync::mpsc::Sender<HostKvSnapshotResult>,
    io: DeviceSnapshotIo,
    next: u64,
    sess: Session,
}

type Pairs<'a> = &'a [(i32, u64)];

/// Every byte depends on its buffer, its position and the version written.
fn pattern(buf: usize, version: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i * 31 + (i >> 8) * 17 + (i >> 16) * 7 + buf * 13 + version as usize * 101) as u8)
        .collect()
}

fn bytes_of(sess: &Session, buf: &DeviceBuffer) -> Result<Vec<u8>> {
    let mut out = vec![0; buf.len()];
    buf.copy_to_host_slice(&mut out, sess.comm_stream())?;
    mem::stream_sync(sess.comm_stream())?;
    Ok(out)
}

impl Rig {
    /// `tail` sets how far the payload of one endpoint reaches into its last half.
    fn new(tail: usize) -> Result<Self> {
        let sess = Session::new(0)?;
        let index_bytes = PAGES * LAYERS * WIDTH;
        let (a, b) = (3 * (1 << 20) + 48, 2 * (1 << 20) + 16);
        // Three halves and `tail` bytes. Host-side state never passes the staging area.
        let c = 3 * HALF + tail - a - b - index_bytes;
        let stream = sess.compute_stream();
        let state = [a, b, c]
            .into_iter()
            .map(|n| Ok((sess.alloc_zeroed(n * SLOTS, stream)?, n)))
            .collect::<Result<Vec<_>>>()?;
        let index = (0..LAYERS)
            .map(|_| Ok(sess.alloc_zeroed(BLOCKS * WIDTH, stream)?))
            .collect::<Result<Vec<_>>>()?;
        mem::stream_sync(stream)?;
        let source = Arc::new(Source {
            layers: index.iter().map(DeviceMutPtr::from_buf).collect(),
            state,
            index,
            host: Mutex::new((0..SLOTS).map(|s| [s as u8 + 1; HOST]).collect()),
        });
        let cfg = HostKvSnapshotConfig {
            staging_bytes_per_direction: 2 * HALF,
            payload_cap_bytes: 256 << 20,
            save_turn: None,
        };
        let (tx, replies) = channel();
        Ok(Self {
            io: on_device(&sess, source.clone(), cfg)?,
            stall: Stall::new(&sess)?,
            source,
            replies,
            tx,
            next: 0,
            sess,
        })
    }

    fn buffers(&self) -> Vec<&DeviceBuffer> {
        let state = self.source.state.iter().map(|(b, _)| b);
        state.chain(&self.source.index).collect()
    }

    fn fill(&self, value: u8) -> Result<()> {
        let stream = self.sess.compute_stream();
        for buf in self.buffers() {
            buf.memset(i32::from(value), stream)?;
        }
        mem::stream_sync(stream)
    }

    /// Device copies holding `version` of every buffer, to be moved in by a stream.
    fn staged(&self, version: u8) -> Result<Vec<DeviceBuffer>> {
        let stream = self.sess.compute_stream();
        self.buffers()
            .into_iter()
            .enumerate()
            .map(|(i, buf)| {
                let new = self.sess.alloc_buffer(buf.len())?;
                let host = pattern(i, version, buf.len());
                new.copy_from_host_slice(&host, stream)?;
                mem::stream_sync(stream)?;
                Ok(new)
            })
            .collect()
    }

    fn submit(
        &mut self,
        direction: HostKvSnapshotDirection,
        states: Pairs,
        indices: Pairs,
        ready: OnecatStream,
    ) -> u64 {
        self.next += 1;
        let tx = self.tx.clone();
        submit_after(
            Some(&self.io),
            &self.sess,
            HostKvSnapshotBatch {
                segment: None,
                batch_id: self.next,
                direction,
                states: states.to_vec(),
                indices: indices.to_vec(),
                draft_blocks: Vec::new(),
            },
            ready,
            Box::new(move |r| drop(tx.send(r))),
        );
        self.next
    }

    fn done(&self, batch: u64) -> HostKvSnapshotTiming {
        let r = self.replies.recv_timeout(Duration::from_secs(60)).unwrap();
        println!("{r:?}");
        assert_eq!(r.batch_id, batch);
        let layout = self.source.layout();
        let want = (layout.state_bytes - HOST + PAGES * layout.index_page_bytes) as u64;
        assert!(
            matches!(r.outcome, HostKvSnapshotOutcome::Completed { bytes } if bytes == want),
            "expected {want} B"
        );
        r.timing
    }

    fn mark(&self, stream: OnecatStream) -> Result<Event> {
        let event = Event::new(&self.sess, false)?;
        event.record(stream)?;
        Ok(event)
    }

    /// `(state slot, blocks)` of version `from`, now expected at another place.
    fn check(
        &self,
        got: &[Vec<u8>],
        version: u8,
        (from, to): (i32, i32),
        (source, target): (Pairs, Pairs),
        elsewhere: u8,
    ) {
        for (i, (buf, n)) in self.source.state.iter().enumerate() {
            let old = pattern(i, version, buf.len());
            for slot in 0..SLOTS {
                let bytes = &got[i][slot * n..(slot + 1) * n];
                if slot == to as usize {
                    let want = &old[from as usize * n..(from as usize + 1) * n];
                    assert!(bytes == want, "state part {i}");
                } else {
                    assert!(
                        bytes.iter().all(|&b| b == elsewhere),
                        "part {i} slot {slot}"
                    );
                }
            }
        }
        for l in 0..LAYERS {
            let i = self.source.state.len() + l;
            let old = pattern(i, version, BLOCKS * WIDTH);
            let row = |b: i32| b as usize * WIDTH..(b as usize + 1) * WIDTH;
            for b in 0..BLOCKS as i32 {
                let bytes = &got[i][row(b)];
                if let Some(&(_, id)) = target.iter().find(|t| t.0 == b) {
                    let (block, _) = source.iter().find(|s| s.1 == id).unwrap();
                    assert!(bytes == &old[row(*block)], "layer {l} block {b}");
                } else {
                    assert!(bytes.iter().all(|&x| x == elsewhere), "layer {l} block {b}");
                }
            }
        }
    }
}

/// Blocks in two runs with a hole, paired with consecutive records.
fn blocks(start: i32, id: u64) -> Vec<(i32, u64)> {
    let half = PAGES as i32 / 2;
    (start..start + half)
        .chain(start + half + 9..start + 2 * half + 9)
        .zip(id..)
        .collect()
}

/// Every other block, so no two rows can share a copy.
fn scattered(id: u64) -> Vec<(i32, u64)> {
    (0..PAGES as i32).map(|i| 2 * i + 1).zip(id..).collect()
}

fn copy_all(from: &[&DeviceBuffer], to: &[&DeviceBuffer], stream: OnecatStream) -> Result<()> {
    for (from, to) in from.iter().zip(to) {
        let (dst, src) = (DeviceMutPtr::from_buf(to), DevicePtr::from_buf(from));
        mem::memcpy_d2d_async(dst, src, from.len(), stream)?;
    }
    Ok(())
}

/// The stall must outlast the submit, or the order was never put to the test.
fn assert_pending(event: &Event, what: &str) -> Result<()> {
    ensure!(
        !event.is_ready()?,
        "{what}: the stalled stream finished early"
    );
    Ok(())
}

#[test]
#[ignore = "requires SM70"]
fn cuda_copies_keep_bytes_and_order_with_late_sources_and_targets() -> Result<()> {
    // A short last chunk that splits an index row, exactly full halves, one byte less.
    for tail in [100, 0, HALF - 1] {
        let mut rig = Rig::new(tail)?;
        let (writer, reader) = (rig.sess.compute_stream(), rig.sess.copy_stream());
        let (saved, target) = (blocks(3, 100), scattered(100));

        // The sources get their contents only after the stall.
        rig.fill(POISON)?;
        let new = rig.staged(1)?;
        rig.stall.enqueue(writer)?;
        copy_all(&new.iter().collect::<Vec<_>>(), &rig.buffers(), writer)?;
        let written = rig.mark(writer)?;
        let start = Instant::now();
        let batch = rig.submit(Save, &[(1, 1)], &saved, writer);
        let submit = start.elapsed();
        assert_pending(&written, "save")?;
        let t = rig.done(batch);
        assert!(written.is_ready()?, "saved before the last source write");
        assert!(t.ready_wait_us > 10_000, "{t:?}");
        assert_eq!(t.chunks, 3 + tail.div_ceil(HALF), "{t:?}");
        assert!(submit < Duration::from_millis(50), "submit took {submit:?}");

        // The targets still have a reader and a writer queued in front of the restore.
        rig.fill(POISON)?;
        let old: Vec<_> = rig
            .buffers()
            .iter()
            .map(|b| Ok(rig.sess.alloc_buffer(b.len())?))
            .collect::<Result<_>>()?;
        rig.stall.enqueue(writer)?;
        copy_all(&rig.buffers(), &old.iter().collect::<Vec<_>>(), writer)?;
        for buf in rig.buffers() {
            buf.memset(0x33, writer)?;
        }
        let released = rig.mark(writer)?;
        let batch = rig.submit(Restore, &[(2, 1)], &target, writer);
        assert_pending(&released, "restore")?;
        rig.done(batch);

        // Right after the reply, a stream that never met the copy stream reads them.
        let seen: Vec<_> = rig
            .buffers()
            .iter()
            .map(|b| Ok(rig.sess.alloc_buffer(b.len())?))
            .collect::<Result<_>>()?;
        copy_all(&rig.buffers(), &seen.iter().collect::<Vec<_>>(), reader)?;
        mem::stream_sync(reader)?;
        assert!(released.is_ready()?);
        let read = |bufs: &[DeviceBuffer]| -> Result<Vec<Vec<u8>>> {
            bufs.iter().map(|b| bytes_of(&rig.sess, b)).collect()
        };
        rig.check(&read(&seen)?, 1, (1, 2), (&saved, &target), 0x33);
        assert!(
            read(&old)?.iter().flatten().all(|&b| b == POISON),
            "the restore overtook an earlier reader"
        );
        assert_eq!(rig.source.host.lock().unwrap()[2], [2; HOST]);
    }
    Ok(())
}

#[test]
#[ignore = "requires SM70"]
fn cuda_directions_progress_past_each_other() -> Result<()> {
    let mut rig = Rig::new(100)?;
    let (busy, idle) = (rig.sess.compute_stream(), rig.sess.comm_stream());
    let (saved, target) = (blocks(3, 1_000), scattered(1_000));
    let load = |rig: &Rig, version| -> Result<()> {
        let new = rig.staged(version)?;
        copy_all(&new.iter().collect::<Vec<_>>(), &rig.buffers(), idle)?;
        mem::stream_sync(idle)
    };
    load(&rig, 1)?;
    let first = rig.submit(Save, &[(0, 1)], &saved, idle);
    rig.done(first);

    // A save waits for its source. The restore behind it does not.
    rig.stall.enqueue(busy)?;
    let pending = rig.mark(busy)?;
    let save = rig.submit(Save, &[(1, 2)], &blocks(3, 2_000), busy);
    let restore = rig.submit(Restore, &[(3, 1)], &[], idle);
    let r = rig.replies.recv_timeout(Duration::from_secs(60))?;
    ensure!(r.batch_id == restore, "the save finished first: {r:?}");
    assert_pending(&pending, "restore past a waiting save")?;
    rig.done(save);

    // And the reverse.
    rig.stall.enqueue(busy)?;
    let pending = rig.mark(busy)?;
    let restore = rig.submit(Restore, &[(3, 1)], &target, busy);
    let save = rig.submit(Save, &[(2, 3)], &blocks(3, 3_000), idle);
    rig.done(save);
    assert_pending(&pending, "save past a waiting restore")?;
    rig.done(restore);

    // Both at once, over separate slots and blocks, while records come and go.
    let (mut overlap, start) = (0, Instant::now());
    for round in 0..12u8 {
        let version = round + 10;
        load(&rig, version)?;
        let id = 10_000 * (u64::from(round) + 1);
        let low: Vec<_> = (0..PAGES as i32).zip(id..).collect();
        let first = rig.submit(Save, &[(0, id + 9_000)], &low, idle);
        rig.done(first);
        rig.fill(POISON)?;
        let high: Vec<_> = (PAGES as i32 + 20..).zip(low.iter().map(|p| p.1)).collect();
        let high: Vec<_> = high.into_iter().take(PAGES).collect();
        let other: Vec<_> = (0..PAGES as i32).zip(id + 5_000..).collect();
        let save = rig.submit(Save, &[(1, id + 9_001)], &other, idle);
        let restore = rig.submit(Restore, &[(2, id + 9_000)], &high, idle);
        for _ in 0..2 {
            let r = rig.replies.recv_timeout(Duration::from_secs(60))?;
            ensure!(
                matches!(r.outcome, HostKvSnapshotOutcome::Completed { .. })
                    && [save, restore].contains(&r.batch_id),
                "{r:?}"
            );
            overlap += r.timing.copy_wait_us + r.timing.host_copy_us;
        }
        let got = rig
            .buffers()
            .iter()
            .map(|b| bytes_of(&rig.sess, b))
            .collect::<Result<Vec<_>>>()?;
        rig.check(&got, version, (0, 2), (&low, &high), POISON);
        let gone: Vec<_> = low.iter().chain(&other).map(|p| p.1).collect();
        rig.io.remove(&gone);
        rig.io.remove(&[id + 9_000, id + 9_001]);
    }
    println!(
        "12 rounds in {:?}, copy threads busy {overlap} us",
        start.elapsed()
    );
    rig.io.close().map_err(anyhow::Error::from_boxed)
}
