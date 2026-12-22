// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! All RAM of an instance against its budget: mapped pages, slabs and both directories.

use onecat_hostkv::directory::SLAB_META_BYTES;
use onecat_hostkv::layout::{Draft, Geometry, IndexBytes, Layout, MetaBytes, PageBytes, Shape};
use onecat_hostkv::prefix::{Budget, History, Page, SaveKind};

use super::*;

const TP: usize = 4;
const LAYERS: usize = 13;
const WIDTH: usize = 132;
const STATE: usize = 29_062_160;

/// QFN TP4/DCP2 with 512 Ki context, eight requests, MTP5, INT8 KV and index, no Lane.
fn layout() -> Layout {
    let geometry = Geometry {
        tp: TP as u64,
        main_layers: 12,
        draft: Draft::Mtp {
            layers: 1,
            steps: 5,
        },
        page: PageBytes::new(16, 4096, 64).unwrap(),
        index: IndexBytes(WIDTH as u64),
    };
    let shape = Shape {
        context: 524_288,
        decode_seqs: 8,
        topk_pages: 129,
        lane: false,
        read_seqs: 8,
        main_write_rows: 4096,
        lane_write_rows: 0,
    };
    let meta = MetaBytes {
        slot_tag: 16,
        table_entry: 4,
        binding: 16,
        layer_state: 32,
        layer_counters: 96,
        bind_staging: 65_536,
        device_fixed: 8,
        host_per_page: 64,
        host_fixed: (2 << 20) + (64 << 10),
        device_align: 256,
        host_align: 4096,
    };
    Layout::new(geometry, shape, meta).unwrap()
}

/// Slabs, records and page lists that this rank holds now.
fn rank_bytes(s: &SnapshotStore) -> usize {
    let pools = [&s.states, &s.indices];
    let owners: usize = pools
        .iter()
        .flat_map(|p| p.entries())
        .map(|(_, e)| e.owners.capacity() * size_of::<u64>())
        .sum();
    s.bytes() + s.records.allocated_bytes() + owners + s.slabs() * SLAB_META_BYTES as usize
}

struct Instance {
    history: History,
    ranks: Vec<SnapshotStore>,
    pages: usize,
    peak: usize,
}

impl Instance {
    fn new(pages: usize, payload: usize) -> Self {
        let budget = Budget {
            pages_per_owner: pages,
            index_bytes: LAYERS * WIDTH * TP,
            state_bytes: STATE * TP,
            prefix_bytes: payload * TP,
        };
        let store = |_| {
            SnapshotStore::new(
                PageShape::new(STATE, 1).unwrap(),
                PageShape::new(LAYERS * WIDTH, LAYERS).unwrap(),
                payload,
            )
            .unwrap()
        };
        Self {
            history: History::new(TP, budget).unwrap(),
            ranks: (0..TP).map(store).collect(),
            pages,
            peak: 0,
        }
    }

    /// Compute a chain in new blocks, save it as one turn on all ranks and end the request.
    /// Whole slabs only, so their bytes can stay virtual: nothing grows or moves.
    fn turn(&mut self, session: u64, keys: &[u64]) -> bool {
        let n = keys.len();
        let bind = |b| self.history.bind_fresh(b % 2).expect("active blocks first");
        let bindings: Vec<_> = (0..n).map(bind).collect();
        let blocks: Vec<_> = (0..n as i32).collect();
        let turn = (SaveKind::Turn, Some(session));
        let batch = self.history.begin_save(keys, &blocks, &bindings, 0, turn);
        let retired = self.history.take_retired();
        for rank in &mut self.ranks {
            rank.remove(&retired);
        }
        if let Some(batch) = &batch {
            for (rank, s) in self.ranks.iter_mut().enumerate() {
                for (kind, capacity, _) in s.reserve(1, batch.indices.len()).unwrap().slabs {
                    s.add_slab(kind, capacity, Vec::new());
                }
                let state = s.take(Kind::State, 1).unwrap().remove(0).slot;
                let leases = s.take(Kind::Index, batch.indices.len()).unwrap();
                let slots: Vec<_> = leases.into_iter().map(|l| l.slot).collect();
                s.settle(Kind::State, batch.state, state, true);
                for (&(_, id), slot) in batch.indices.iter().zip(slots) {
                    s.settle(Kind::Index, id, slot, true);
                }
                assert!(s.contains(batch.state) && s.records.len() == s.live());
                self.history.complete(batch.batch_id, rank, true);
            }
        }
        for (block, &local) in bindings.iter().enumerate() {
            let owner = block % 2;
            assert!(self.history.release(Page { owner, local }));
        }
        let ranks: usize = self.ranks.iter().map(rank_bytes).sum();
        self.peak = self.peak.max(ranks + self.history.directory_bytes());
        assert!(self.history.occupied_pages() <= 2 * self.pages);
        batch.is_some()
    }
}

impl SnapshotStore {
    fn live(&self) -> usize {
        let pools = [&self.states, &self.indices];
        pools
            .iter()
            .flat_map(|p| p.entries())
            .map(|(_, e)| e.live())
            .sum()
    }
}

fn chain(session: u64, shared: u64, len: u64) -> Vec<u64> {
    let own = |i| if i < shared { i + 1 } else { session << 32 | i };
    (0..len).map(own).collect()
}

/// `--hostkv-ram-gb 55.440185546875` holds the active blocks and the slabs of eight
/// endpoints to the byte. The eighth save used to push the directories over it.
#[test]
fn eight_long_sessions_stay_within_the_ram_limit() {
    const BUDGET: usize = 59_528_445_952;
    const BLOCKS: u64 = 262_144;
    const CHAIN: u64 = 32_300; // 516,801 prompt tokens, 68 full slabs
    let l = layout();
    let arena = l.host(BLOCKS, 0).unwrap();
    let pages = l.geometry.local_blocks(BLOCKS) as usize;
    let room = BUDGET / TP - arena.total() as usize;
    assert_eq!(room, 675_938_304);

    // The whole remainder as payload. Give the directories every reserved byte as well,
    // and leave out what this test does not measure.
    let mut old = Instance::new(pages, room);
    for session in 1..=8 {
        assert!(old.turn(session, &chain(session, 0, CHAIN)));
    }
    assert_eq!(old.history.usage().0, 8);
    let mapped = (arena.kv + arena.snapshot_staging) as usize * TP;
    assert!(mapped + old.peak > BUDGET + 5_220_608);

    let payload = l.snapshot_payload(room as u64, STATE as u64) as usize;
    let limit = BUDGET - arena.total() as usize * TP;
    let mut new = Instance::new(pages, payload);
    for session in 1..=8 {
        assert!(new.turn(session, &chain(session, 0, CHAIN)));
        assert!(new.peak <= limit, "{} B, limit {limit} B", new.peak);
    }
    // The oldest endpoint made room for the eighth.
    assert_eq!(
        (new.history.usage().0, new.history.usage().1),
        (7, 7 * CHAIN as usize)
    );
    assert_eq!(new.history.longest(&chain(1, 0, CHAIN)), None);

    // Then sessions that share 30,400 pages, and independent ones again, in reused slabs.
    for session in 9..=40 {
        let shared = if session <= 28 { 30_400 } else { 0 };
        assert!(new.turn(session, &chain(session, shared, CHAIN)));
        assert!(new.peak <= limit, "{} B, limit {limit} B", new.peak);
        if session == 28 {
            // Many key chains over few records.
            let (endpoints, records, _) = new.history.usage();
            assert!(endpoints >= 15 && endpoints * CHAIN as usize > 6 * records);
        }
    }

    // No room for snapshots: the same requests run, nothing is saved.
    let mut none = Instance::new(pages, l.snapshot_payload(0, STATE as u64) as usize);
    for session in 1..=9 {
        assert!(!none.turn(session, &chain(session, 0, CHAIN)));
    }
    assert!(none.peak <= 1024 && none.history.capacity_skips() == 9);
}

/// Restores that overlap every save keep each partial slab from merging.
#[test]
fn slabs_in_use_cannot_pile_up() {
    // The planner charges headers for two slabs per 512 KiB of payload.
    for bytes in [1_716, 3_328, 3_432, 6_656, 13_312, 26_624, 300_000, STATE] {
        let shape = PageShape::new(bytes, 1).unwrap();
        assert!(2 * shape.slab_bytes(shape.full) > SLAB_BYTES, "{bytes}");
    }
    let cap = 4 * SLAB_BYTES;
    let index = PageShape::new(LAYERS * WIDTH, LAYERS).unwrap();
    let mut s = SnapshotStore::new(PageShape::new(STATE, 1).unwrap(), index, cap).unwrap();
    assert_eq!(s.max_slabs, 2 * (cap / 815_104) + SPARE_SLABS as usize);
    let save = |s: &mut SnapshotStore, id: u64| -> Result<Lease> {
        for (kind, capacity, bytes) in s.reserve(0, 1)?.slabs {
            s.add_slab(kind, capacity, zeroed(bytes)?);
        }
        let slot = s.take(Kind::Index, 1)?.remove(0).slot;
        s.settle(Kind::Index, id, slot, true);
        Ok(s.read(Kind::Index, std::iter::once(id))?.remove(0))
    };
    let mut held = Vec::new();
    while let Ok(lease) = save(&mut s, held.len() as u64) {
        held.push(lease);
    }
    assert_eq!(s.slabs(), s.max_slabs);
    // Idle ones merge, so the store takes records again up to its cap.
    let first = held.len();
    held.clear();
    let more = (first as u64..).take_while(|&id| save(&mut s, id).is_ok());
    assert!(first + more.count() >= 5 * 475);
    assert!(s.slabs() <= s.max_slabs && s.bytes() <= cap);
}
