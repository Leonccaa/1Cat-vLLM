// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Native writers and attention on the unified pool against the native arena.
//! No weights, no engine, one device; DCP ranks run one after the other. Run:
//! `cargo test -p onecat-models --lib hostkv_pool::device_tests:: -- --ignored
//! --test-threads=1 --nocapture`. Uses device 0 and under 1 GiB of VRAM.
//!
//! Read tables hold only the pages `KvReadRequest` names, so a page missing
//! from that rule changes the output.

use std::cmp::Ordering::Less;

use anyhow::{Context, Result, ensure};
use onecat_ops::attention as ops;
use onecat_ops::mem::stream_sync;
use onecat_ops::{DeviceMutPtr, GraphCache, OnecatDcpSlotMapDesc};
use onecat_plan::KvCodecKind;

use super::HostKvPath::{Lane, Main};
use super::*;

#[path = "hostkv_pool_device_rig.rs"]
mod rig;
use rig::*;

/// Slots as the native path computes them, on the device.
fn native_slots(rig: &Rig, pair: &Pair, logical: &[i32]) -> Result<Vec<i32>> {
    if pair.dcp.0 == 1 {
        return Ok(logical.to_vec());
    }
    let (src, dst) = (rig.put(logical)?, rig.put(logical)?);
    ops::attn_dcp_map_slots(
        &OnecatDcpSlotMapDesc {
            virtual_slots: i32s(&src),
            phys_slots: DeviceMutPtr::from_buf(&dst).as_typed_mut_ptr::<i32>(),
            num_tokens: logical.len() as i32,
            block_size: PAGE as i32,
            dcp_size: pair.dcp.0 as i32,
            dcp_rank: pair.dcp.1 as i32,
            virtual_dummy_block: pair.arena.dummy_block,
            phys_dummy_block: pair.arena.phys_dummy_block,
        },
        rig.stream,
    )?;
    rig.get(&dst)
}

const POOL_DUMMY: (i32, i32) = (HOSTKV_VIRTUAL_DUMMY, HOSTKV_PHYS_DUMMY);

/// Owned pages and the padding page hold the native bytes, nothing else moved.
fn same_bytes(rig: &Rig, pair: &Pair, place: &Place) -> Result<()> {
    let (native, pool) = (pair.native.host(rig)?, pair.pool.host(rig)?);
    let mut twin = vec![None; pair.layout.total_pages()];
    twin[place.dummy] = Some(pair.arena.phys_dummy_block as usize);
    for (v, page) in place.page.iter().enumerate() {
        if let Some(page) = *page {
            twin[page] = pair.arena.virtual_to_phys_block(v);
            ensure!(twin[page].is_some(), "block {v} belongs to the peer");
        }
    }
    for (kind, ((want, w), (got, _))) in native.iter().zip(&pool).enumerate() {
        for (page, bytes) in got.chunks_exact(*w).enumerate() {
            match twin[page] {
                Some(phys) => ensure!(
                    bytes == &want[phys * w..][..*w],
                    "buffer {kind}: page {page} differs from native block {phys}"
                ),
                None => ensure!(
                    bytes.iter().all(|&b| b == POISON),
                    "buffer {kind}: page {page} was written"
                ),
            }
        }
    }
    Ok(())
}

/// Bound for the FP16 prefill kernel that attends the union of 16 queries' pages.
/// It visits pages in the order its warps append them, which varies between
/// runs and with physical numbers. Each FP16 weight is rounded against the
/// maximum so far, hence up to 2^-11 of values below 1 on either side, plus the
/// rounding of the result. One wrong row of a 9-page query moves some element
/// by several times this bound.
const REORDER_BOUND: f32 = 1.0 / 512.0;

/// Whether `kernel` ends in that prefill kernel.
fn reorders(pair: &Pair, kernel: Kernel, tokens: usize) -> bool {
    pair.codec == KvCodecKind::Fp16
        && match kernel {
            Kernel::Union => true,
            Kernel::Sparse => tokens >= 32,
            _ => false,
        }
}

fn half(bits: u16) -> f32 {
    let (exp, frac) = (i32::from(bits >> 10 & 31), f32::from(bits & 0x3ff));
    let abs = match exp {
        0 => frac * 2f32.powi(-24),
        31 => f32::NAN,
        _ => (1024.0 + frac) * 2f32.powi(exp - 25),
    };
    if bits >> 15 == 0 { abs } else { -abs }
}

/// Describes how `got` leaves the allowed distance from `want`, if it does.
fn differs(want: &[u16], got: &[u16], bound: f32) -> Option<String> {
    let far = |(&w, &g): (&u16, &u16)| {
        // Exact unless a bound applies; NaN never passes one.
        w != g && (bound == 0.0 || (half(w) - half(g)).abs().partial_cmp(&bound) != Some(Less))
    };
    let first = want.iter().zip(got).position(far)?;
    let count = want.iter().zip(got).filter(|&pair| far(pair)).count();
    let max = want
        .iter()
        .zip(got)
        .map(|(&w, &g)| (half(w) - half(g)).abs())
        .fold(0.0, f32::max);
    let (row, dim) = (first / DIM, first % DIM);
    Some(format!(
        "{count} of {} values, first at query {} head {} dim {dim}: {} against {}, max {max:e}",
        want.len(),
        row / HEADS,
        row % HEADS,
        half(got[first]),
        half(want[first]),
    ))
}

/// Runs every attention call on both stores. Returns the number of calls and
/// a line per disagreement, so one device run shows all of them.
fn compare(rig: &Rig, pair: &Pair, place: &Place) -> Result<(usize, Vec<String>)> {
    let (mut calls, mut faults) = (0, vec![]);
    for (max_q, solo) in [(1, false), (3, false), (64, false), (64, true)] {
        for kernel in Kernel::list(pair.codec, pair.dcp.0, max_q) {
            let batch = if solo {
                Batch::solo(max_q)
            } else {
                Batch::new(max_q, kernel == Kernel::Decode)
            };
            let call = Attention::new(rig, pair, kernel, &batch)?;
            let bound = if reorders(pair, kernel, batch.seq.len()) {
                REORDER_BOUND
            } else {
                0.0
            };
            let want = call.run_native(rig, pair)?;
            let again = call.run_native(rig, pair)?;
            let what = format!("{kernel:?}, {max_q} queries, solo: {solo}");
            ensure!(want.0.iter().any(|&x| x != 0xeeee), "{what}: no output");

            let table = place.table(&pair.layout, &batch, kernel.sparse());
            let own = (0..pages(LENS[0])).filter(|&p| owns(&pair.layout, block(0, p)));
            ensure!(
                !kernel.sparse() || own.clone().any(|p| table[p] < 0),
                "{what}: the case leaves no page unread"
            );
            if place.name == "Main hot" {
                ensure!(
                    own.clone().any(|p| table[p] == pair.layout.read_entry(0)),
                    "{what}: page 0 is not read"
                );
            }
            let got = call.run(rig, pair, &pair.pool.bases(), &table, POOL_DUMMY)?;
            for (name, run) in [("second native run", &again), ("pool", &got)] {
                if bound > 0.0 {
                    let delta = want
                        .0
                        .iter()
                        .zip(&run.0)
                        .map(|(&w, &g)| (half(w) - half(g)).abs())
                        .fold(0.0, f32::max);
                    eprintln!("{what}, {name}: reordered FP16 max_delta={delta:e}");
                }
                if let Some(how) = differs(&want.0, &run.0, bound) {
                    faults.push(format!("{what}, {name}: {how}"));
                }
                if want.1 != run.1 {
                    faults.push(format!("{what}, {name}: LSE differs"));
                }
            }
            calls += 1;
        }
    }
    Ok((calls, faults))
}

#[test]
#[ignore = "requires SM70"]
fn native_kernels_agree_on_the_pool() -> Result<()> {
    let rig = Rig::new()?;
    let mut faults = vec![];
    for codec in CODECS {
        for dcp in DCP {
            let pair = Pair::new(&rig, codec, dcp)?;
            let mut calls = 0;
            for place in Place::all(&pair.layout) {
                let at = || format!("{codec:?}, DCP {dcp:?}, {}", place.name);
                pair.native.poison(&rig)?;
                pair.pool.poison(&rig)?;
                // The plain writer fills every row, the decode writer then
                // replaces the last rows of each sequence.
                let batch = Batch::new(3, false);
                for (fused, rows) in [(false, Rows::all(10)), (true, Rows::queries(&batch, 20))] {
                    let native = native_slots(&rig, &pair, &rows.slots)?;
                    let pool: Vec<_> = rows
                        .slots
                        .iter()
                        .map(|&s| place.slot(&pair.layout, s as usize))
                        .collect();
                    for (slots, store) in [(native, &pair.native), (pool, &pair.pool)] {
                        let io = WriteIo::new(&rig, &rows, &slots)?;
                        if fused {
                            io.write_fused(&rig, &pair, &batch, &store.bases())?;
                        } else {
                            io.write_now(&rig, &pair, &store.bases())?;
                        }
                    }
                    same_bytes(&rig, &pair, &place)
                        .with_context(|| format!("{}, fused writer: {fused}", at()))?;
                }
                let (n, bad) = compare(&rig, &pair, &place).with_context(at)?;
                calls += n;
                faults.extend(bad.into_iter().map(|f| format!("{}: {f}", at())));
            }
            println!("{codec:?}, DCP {dcp:?}: {calls} attention calls compared");
        }
    }
    ensure!(
        faults.is_empty(),
        "{} disagreements:\n{}",
        faults.len(),
        faults.join("\n")
    );
    Ok(())
}

/// Staging packs rows densely: row r of the batch is token slot `start + r`.
#[test]
#[ignore = "requires SM70"]
fn staging_keeps_rows_whole() -> Result<()> {
    let rig = Rig::new()?;
    for codec in CODECS {
        for dcp in DCP {
            let pair = Pair::new(&rig, codec, dcp)?;
            let rows = Rows::all(30);
            let native = native_slots(&rig, &pair, &rows.slots)?;
            WriteIo::new(&rig, &rows, &native)?.write_now(&rig, &pair, &pair.native.bases())?;
            let want = pair.native.host(&rig)?;
            for path in [Main, Lane] {
                pair.pool.poison(&rig)?;
                let start = pair.layout.staging(path).start;
                let staged: Vec<_> = native
                    .iter()
                    .enumerate()
                    .map(|(r, &slot)| {
                        if slot < 0 {
                            -1
                        } else {
                            pair.layout.write_slot(start + r / PAGE, r % PAGE)
                        }
                    })
                    .collect();
                WriteIo::new(&rig, &rows, &staged)?.write_now(&rig, &pair, &pair.pool.bases())?;
                for (kind, ((want, w), (got, _))) in
                    want.iter().zip(&pair.pool.host(&rig)?).enumerate()
                {
                    let row = w / PAGE;
                    let mut left = got.clone();
                    for (&from, &to) in native.iter().zip(&staged).filter(|(s, _)| **s >= 0) {
                        let to = to as usize * row..(to as usize + 1) * row;
                        ensure!(
                            got[to.clone()] == want[from as usize * row..][..row],
                            "{codec:?}, DCP {dcp:?}, {path:?}, buffer {kind}: slot {from} differs"
                        );
                        left[to].fill(POISON);
                    }
                    ensure!(
                        left.iter().all(|&b| b == POISON),
                        "{codec:?}, DCP {dcp:?}, {path:?}, buffer {kind}: stray write"
                    );
                }
            }
        }
    }
    Ok(())
}

/// One captured write and one captured attention call move from hot slots to
/// the window and back by rewriting device tables only.
#[test]
#[ignore = "requires SM70"]
fn one_graph_follows_its_tables() -> Result<()> {
    let rig = Rig::new()?;
    for codec in CODECS {
        for dcp in DCP {
            let what = format!("{codec:?}, DCP {dcp:?}");
            let pair = Pair::new(&rig, codec, dcp)?;
            let places = Place::all(&pair.layout);
            // Different data in hot slots and window tells the tables apart.
            let homes = [(&places[0], Rows::all(40)), (&places[3], Rows::all(50))];
            let kernel = if dcp.0 > 1 {
                Kernel::DcpSparse
            } else {
                Kernel::Sparse
            };
            let batch = Batch::new(3, false);
            let call = Attention::new(&rig, &pair, kernel, &batch)?;
            let mut want = Vec::new();
            for (_, rows) in &homes {
                let slots = native_slots(&rig, &pair, &rows.slots)?;
                WriteIo::new(&rig, rows, &slots)?.write_now(&rig, &pair, &pair.native.bases())?;
                want.push(call.run_native(&rig, &pair)?);
            }
            ensure!(want[0].0 != want[1].0, "{what}: the data sets look alike");

            let kv = pair.pool.bases();
            let slots = |place: &Place, rows: &Rows| -> Vec<i32> {
                let slot = |&s: &i32| place.slot(&pair.layout, s as usize);
                rows.slots.iter().map(slot).collect()
            };
            let io = WriteIo::new(&rig, &homes[0].1, &slots(homes[0].0, &homes[0].1))?;
            let graphs = GraphCache::new(&rig.sess)?;
            graphs.begin_capture(rig.stream)?;
            io.write(&rig, &pair, &kv)?;
            graphs.end_capture(1, rig.stream)?;
            graphs.begin_capture(rig.stream)?;
            call.enqueue(&rig, &pair, &kv, POOL_DUMMY)?;
            graphs.end_capture(2, rig.stream)?;

            pair.pool.poison(&rig)?;
            for (place, rows) in &homes {
                io.load(&rig, rows, &slots(place, rows))?;
                graphs.launch(1, rig.stream)?;
                stream_sync(rig.stream)?;
            }
            for i in [0, 1, 0] {
                call.clear(&rig)?;
                rig.set(&call.table, &homes[i].0.table(&pair.layout, &batch, true))?;
                graphs.launch(2, rig.stream)?;
                let got = call.result(&rig)?;
                ensure!(got == want[i], "{what}: {} differs", homes[i].0.name);
            }
        }
    }
    Ok(())
}

/// The DCP kernels test the dummy number before the owner bit. A native number
/// that equals a pool entry replaces that page without any error.
#[test]
#[ignore = "requires SM70"]
fn a_native_dummy_number_would_replace_a_page() -> Result<()> {
    let rig = Rig::new()?;
    for dcp in [(2, 0), (2, 1)] {
        let pair = Pair::new(&rig, KvCodecKind::Fp16, dcp)?;
        let place = &Place::all(&pair.layout)[0];
        let rows = Rows::all(60);
        let slots: Vec<_> = rows
            .slots
            .iter()
            .map(|&s| place.slot(&pair.layout, s as usize))
            .collect();
        let kv = pair.pool.bases();
        WriteIo::new(&rig, &rows, &slots)?.write_now(&rig, &pair, &kv)?;
        let batch = Batch::new(3, false);
        let call = Attention::new(&rig, &pair, Kernel::DcpSparse, &batch)?;
        let table = place.table(&pair.layout, &batch, true);
        let live = table[..STRIDE]
            .iter()
            .copied()
            .find(|&e| e >= 0)
            .context("sequence 0 reads no page")?;
        let good = call.run(&rig, &pair, &kv, &table, POOL_DUMMY)?;
        let bad = call.run(&rig, &pair, &kv, &table, (live, place.dummy as i32))?;
        ensure!(good != bad, "DCP {dcp:?}: the collision went unnoticed");
    }
    Ok(())
}

#[test]
fn distances_are_judged_by_the_bound() {
    let values = [0x0000u16, 0x3800, 0xb800, 0x3c00];
    assert_eq!(values.map(half), [0.0, 0.5, -0.5, 1.0]);
    let near = [0x0000u16, 0x3801, 0xb800, 0x3c00];
    assert!(differs(&values, &values, 0.0).is_none());
    assert!(differs(&values, &near, 0.0).is_some());
    assert!(differs(&values, &near, REORDER_BOUND).is_none());
    // 2^-9 away, sign flipped, NaN.
    for bad in [0x3804, 0xb800, 0x7e00] {
        assert!(differs(&values, &[0, bad, 0xb800, 0x3c00], REORDER_BOUND).is_some());
    }
}

/// The cases above only mean something if they contain what they claim.
#[test]
fn cases_cover_the_read_rule() {
    let gated = Batch::new(3, true);
    let plain = Batch::new(64, false);
    // Selected, gated and stale, crossing the top-k inside one batch, padding.
    let row = |b: &Batch, s: i32| b.seq.iter().position(|&x| x == s).unwrap();
    assert_eq!(gated.topk[row(&gated, 1) * TOPK], STRIDE as i32 - 1);
    let crossing: Vec<_> = (0..plain.seq.len())
        .filter(|&t| plain.seq[t] == 2)
        .map(|t| pages(plain.pos[t] as usize + 1))
        .collect();
    assert!(crossing.iter().any(|&n| n <= TOPK) && crossing.iter().any(|&n| n > TOPK));
    for batch in [&gated, &plain] {
        for (t, &pos) in batch.pos.iter().enumerate() {
            let n = pages(pos as usize + 1);
            if n > TOPK {
                let mut picks = batch.topk[t * TOPK..][..TOPK].to_vec();
                picks.sort_unstable();
                picks.dedup();
                assert_eq!(picks.len(), TOPK);
                assert_eq!(picks[TOPK - 1], n as i32 - 1, "the tail is always selected");
                assert!(picks[0] >= 0);
            }
        }
    }
    // Blocks are distinct and both DCP ranks own some of every sequence.
    let mut blocks: Vec<_> = (0..PAD)
        .flat_map(|s| (0..pages(LENS[s])).map(move |p| block(s, p)))
        .collect();
    blocks.sort_unstable();
    blocks.dedup();
    assert_eq!(blocks.len(), 36);
    // The claims `compare` relies on, for every rank, place and query count.
    for dcp in DCP {
        let l = layout(dcp, 64, 0).unwrap();
        for place in Place::all(&l) {
            for (max_q, gated) in [(1, true), (3, false), (3, true), (64, false)] {
                let table = place.table(&l, &Batch::new(max_q, gated), true);
                let own = |&p: &usize| owns(&l, block(0, p));
                let mut own = (0..pages(LENS[0])).filter(own).map(|p| table[p]);
                assert!(own.clone().any(|e| e < 0), "{}", place.name);
                let first = place.name != "Main hot" || own.any(|e| e == l.read_entry(0));
                assert!(first, "page 0 is not read");
                assert_eq!(table[PAD * STRIDE], l.read_entry(place.dummy));
            }
        }
    }
}
