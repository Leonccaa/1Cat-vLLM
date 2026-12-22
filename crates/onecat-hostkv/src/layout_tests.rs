// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Figures below are the v1.20 design tables (§5.1, ANNEX A4/B1).

use super::*;

/// Tokens of one Qwen4 QSA page (Page16).
const QWEN4_PAGE_TOKENS: u64 = 16;
/// Pages one Qwen4 QSA query may select, including its own tail page (T).
const QWEN4_TOPK_PAGES: u64 = 129;
/// QSA index groups per Page16 page (one per 4 tokens).
const INDEX_GROUPS_PER_PAGE: u64 = 4;
/// Native replicated FP16 index row and sharded INT8 row (128 codes + FP32).
const INDEX_ROW_FP16: u64 = 256;
const INDEX_ROW_INT8: u64 = 132;

/// Active KV encodings of the high-capacity backend. Mirrors the matching
/// `onecat_plan::KvCodecKind` variants; NVFP4 KV is not admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KvEncoding {
    Fp16,
    Int8PerTokenHead,
    Fp8E4m3,
    Tq4Nc,
}

impl KvEncoding {
    /// Element size times two (FP16 4, INT8/FP8 2, TQ4 1), as the native arena.
    const fn bytes_per_elem_x2(self) -> u64 {
        match self {
            Self::Fp16 => 4,
            Self::Int8PerTokenHead | Self::Fp8E4m3 => 2,
            Self::Tq4Nc => 1,
        }
    }

    /// One FP32 scale per token and head for each of K and V.
    const fn has_scales(self) -> bool {
        !matches!(self, Self::Fp16)
    }
}

impl PageBytes {
    /// The native `PagedKvArena` formula.
    fn from_encoding(
        encoding: KvEncoding,
        tokens: u64,
        local_heads: u64,
        head_dim: u64,
    ) -> Result<Self, LayoutError> {
        bounds(&[
            ("page tokens", tokens, 1, MAX_TOKENS),
            ("local KV heads", local_heads, 1, MAX_DIM),
            ("head dim", head_dim, 1, MAX_DIM),
        ])?;
        let data = tokens * local_heads * head_dim * encoding.bytes_per_elem_x2() / 2;
        let scale = on(encoding.has_scales(), tokens * local_heads * 4);
        Self::new(tokens, data, scale)
    }
}

impl IndexBytes {
    /// Native layout: every rank keeps all four FP16 groups.
    const REPLICATED_FP16: Self = Self(INDEX_GROUPS_PER_PAGE * INDEX_ROW_FP16);

    /// Group g lives on rank `g % tp`: `(4 / tp) * row` bytes per rank.
    fn sharded(tp: u64, row: u64) -> Result<Self, LayoutError> {
        if !INDEX_GROUPS_PER_PAGE.is_multiple_of(tp) {
            return Err(LayoutError::Unsupported(format!(
                "index sharding needs TP dividing 4, got TP{tp}"
            )));
        }
        bounds(&[("index row bytes", row, 1, MAX_DIM)])?;
        Ok(Self(INDEX_GROUPS_PER_PAGE / tp * row))
    }
}

impl Geometry {
    /// RAM of one retained local prefix page plus its d blocks' index rows.
    const fn prefix_page_bytes(&self) -> u64 {
        self.page_bytes() + self.dcp() * self.index_block_bytes()
    }

    /// Index payload alone, before dummy and allocation alignment.
    const fn index_device_bytes(&self, blocks: u64) -> u64 {
        blocks * self.index_block_bytes()
    }
}

impl Layout {
    /// Hot KV payload pages per rank: `N(D+1) + main x E + max(W,D)+1 + Lane x (W+1)`.
    fn hot_payload_pages(&self, extra: u64) -> u64 {
        let g = &self.geometry;
        g.layers() * (self.decode_slots() + 1)
            + g.main_layers * extra
            + self.main_window()
            + 1
            + on(self.shape.lane, self.lane_window() + 1)
    }

    /// Unaligned hot slot and window payload bytes per rank.
    fn hot_payload_bytes(&self, extra: u64) -> u64 {
        self.hot_payload_pages(extra) * self.geometry.page.total()
    }

    /// Write staging payload of one path: `rows x P / page tokens`.
    fn write_staging_bytes(&self, rows: u64) -> u64 {
        (rows * self.geometry.page.total()).div_ceil(self.geometry.page.tokens)
    }
}

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
const K512: u64 = 524_288;
const M1: u64 = 1_048_576;

fn gib(x: f64) -> u64 {
    (x * GIB as f64) as u64
}

fn mib2(bytes: u64) -> f64 {
    (bytes as f64 / MIB as f64 * 100.0).round() / 100.0
}

fn page(enc: KvEncoding) -> PageBytes {
    PageBytes::from_encoding(enc, QWEN4_PAGE_TOKENS, 1, 256).unwrap()
}

fn geometry(tp: u64, main: u64, enc: KvEncoding, index: IndexBytes, steps: u64) -> Geometry {
    Geometry {
        tp,
        main_layers: main,
        draft: Draft::Mtp { layers: 1, steps },
        page: page(enc),
        index,
    }
}

/// Payload-only metadata: no tags, maps or alignment.
fn bare() -> MetaBytes {
    MetaBytes {
        slot_tag: 0,
        table_entry: 0,
        binding: 0,
        layer_state: 0,
        layer_counters: 0,
        bind_staging: 0,
        device_fixed: 0,
        host_per_page: 0,
        host_fixed: 0,
        device_align: 1,
        host_align: 1,
    }
}

/// Element sizes of the device pool as allocated, page-aligned host buffers.
fn real() -> MetaBytes {
    MetaBytes {
        slot_tag: 16,
        table_entry: 4,
        binding: 16,
        layer_state: 32,
        layer_counters: 96,
        bind_staging: 65_536,
        device_fixed: 8,
        host_per_page: 64,
        host_fixed: MIB,
        device_align: 256,
        host_align: 4096,
    }
}

fn shape(context: u64, q: u64, lane: bool) -> Shape {
    Shape {
        context,
        decode_seqs: q,
        topk_pages: QWEN4_TOPK_PAGES,
        lane,
        read_seqs: q,
        main_write_rows: 4096,
        lane_write_rows: 4096,
    }
}

fn qfn(enc: KvEncoding, context: u64, lane: bool) -> Layout {
    let index = IndexBytes::sharded(4, INDEX_ROW_INT8).unwrap();
    let g = geometry(4, 12, enc, index, 5);
    Layout::new(g, shape(context, 16, lane), bare()).unwrap()
}

#[test]
fn four_encodings_match_page_table() {
    let rows = [
        (KvEncoding::Fp16, 16_384, 0),
        (KvEncoding::Int8PerTokenHead, 8_192, 128),
        (KvEncoding::Fp8E4m3, 8_192, 128),
        (KvEncoding::Tq4Nc, 4_096, 128),
    ];
    for (enc, data, scales) in rows {
        let p = page(enc);
        assert_eq!((2 * p.data, 2 * p.scale), (data, scales), "{enc:?}");
        assert_eq!(p.total(), data + scales);
    }
}

#[test]
fn history_per_million_tokens() {
    // 1M full-machine history = 65,536 x 2 x N x P for both topologies.
    let cases = [
        (KvEncoding::Fp16, 12, 26.0),
        (KvEncoding::Fp16, 10, 22.0),
        (KvEncoding::Int8PerTokenHead, 12, 13.203125),
        (KvEncoding::Fp8E4m3, 10, 11.171875),
        (KvEncoding::Tq4Nc, 12, 6.703125),
        (KvEncoding::Tq4Nc, 10, 5.671875),
    ];
    for (enc, main, want) in cases {
        for tp in [2, 4] {
            let g = geometry(tp, main, enc, IndexBytes::REPLICATED_FP16, 5);
            let blocks = M1 / QWEN4_PAGE_TOKENS;
            assert_eq!(tp * g.local_blocks(blocks) * g.page_bytes(), gib(want));
        }
    }
    // 16 x 512 Ki is eight times the 1M history.
    let g = geometry(
        4,
        12,
        KvEncoding::Int8PerTokenHead,
        IndexBytes::REPLICATED_FP16,
        5,
    );
    assert_eq!(4 * g.local_blocks(K512) * g.page_bytes(), gib(105.625));
}

#[test]
fn index_bytes_per_rank() {
    let fp16 = |tp| IndexBytes::sharded(tp, INDEX_ROW_FP16).unwrap();
    let int8 = |tp| IndexBytes::sharded(tp, INDEX_ROW_INT8).unwrap();
    assert_eq!(IndexBytes::REPLICATED_FP16.0, 1024);
    assert_eq!((int8(2).0, int8(4).0, fp16(4).0), (264, 132, 256));
    assert!(IndexBytes::sharded(3, INDEX_ROW_INT8).is_err());
    let blocks = M1 / QWEN4_PAGE_TOKENS;
    // (main, tp, INT8 MiB, FP16 MiB) per 1M per rank.
    for (main, tp, i8_mib, f16_mib) in [
        (12, 2, 214.5, 416.0),
        (12, 4, 107.25, 208.0),
        (10, 2, 181.5, 352.0),
        (10, 4, 90.75, 176.0),
    ] {
        let enc = KvEncoding::Int8PerTokenHead;
        let a = geometry(tp, main, enc, int8(tp), 5).index_device_bytes(blocks);
        let b = geometry(tp, main, enc, fp16(tp), 5).index_device_bytes(blocks);
        assert_eq!((mib2(a), mib2(b)), (i8_mib, f16_mib));
    }
    // 16 x 512 Ki, B = 524,288.
    for (tp, index, want) in [
        (4, IndexBytes::REPLICATED_FP16, 6_656.0),
        (4, fp16(4), 1_664.0),
        (4, int8(4), 858.0),
        (2, IndexBytes::REPLICATED_FP16, 6_656.0),
        (2, fp16(2), 3_328.0),
        (2, int8(2), 1_716.0),
    ] {
        let g = geometry(tp, 12, KvEncoding::Int8PerTokenHead, index, 5);
        assert_eq!(mib2(g.index_device_bytes(K512)), want);
        let locked = g.local_blocks(K512) * g.page_bytes();
        assert_eq!(locked, gib(if tp == 4 { 26.40625 } else { 52.8125 }));
    }
}

#[test]
fn w_d_and_hot_slot_payload() {
    let l = qfn(KvEncoding::Int8PerTokenHead, K512, true);
    assert_eq!((l.context_pages(), l.decode_slots()), (32_768, 12_384));
    assert_eq!(l.main_window(), 32_768);
    assert_eq!(mib2(l.hot_payload_bytes(0)), 1_797.52);
    let mut s = l.shape;
    s.decode_seqs = 32;
    assert_eq!(
        Layout::new(l.geometry, s, bare()).unwrap().decode_slots(),
        24_768
    );
    let mut g = l.geometry;
    g.draft = Draft::Mtp {
        layers: 1,
        steps: 7,
    };
    assert_eq!(
        Layout::new(g, l.shape, bare()).unwrap().decode_slots(),
        16_512
    );
    // Plain decode is one row per path.
    g.draft = Draft::None;
    assert_eq!(
        Layout::new(g, l.shape, bare()).unwrap().decode_slots(),
        16 * 129
    );

    for (enc, want) in [
        (KvEncoding::Fp16, 3_539.73),
        (KvEncoding::Fp8E4m3, 1_797.52),
        (KvEncoding::Tq4Nc, 912.59),
    ] {
        assert_eq!(mib2(qfn(enc, K512, true).hot_payload_bytes(0)), want);
    }
    let l1m = qfn(KvEncoding::Int8PerTokenHead, M1, true);
    assert_eq!(mib2(l1m.hot_payload_bytes(0)), 2_317.52);
    // MTP is not charged E; 12 main layers per 1,024 extra slots.
    assert_eq!(
        l.hot_payload_bytes(1024) - l.hot_payload_bytes(0),
        97 * MIB + MIB / 2
    );
    assert_eq!(
        mib2(l.hot_payload_bytes(5_515) - l.hot_payload_bytes(0)),
        525.11
    );
    // Without a Lane one W+1 window disappears.
    let no_lane = qfn(KvEncoding::Int8PerTokenHead, K512, false);
    let window = (32_768 + 1) * page(KvEncoding::Int8PerTokenHead).total();
    assert_eq!(
        l.hot_payload_bytes(0) - no_lane.hot_payload_bytes(0),
        window
    );
}

#[test]
fn disabled_lane_has_no_write_rows_in_the_device_layout() {
    let mut l = qfn(KvEncoding::Int8PerTokenHead, K512, true);
    l.shape.lane_write_rows = 17;
    let enabled = Layout::new(l.geometry, l.shape, l.meta).unwrap();
    l.shape.lane = false;
    let disabled = Layout::new(l.geometry, l.shape, l.meta).unwrap();
    assert_eq!(enabled.shape.lane_write_rows, 17);
    assert_eq!(disabled.shape.lane_write_rows, 0);
    assert_eq!(
        disabled.shape.main_write_rows,
        enabled.shape.main_write_rows
    );
    let staged = |layout: &Layout| layout.device(K512, 0).unwrap().write_staging;
    assert_eq!(
        staged(&enabled) - staged(&disabled),
        2 * l.geometry.page.total()
    );
}

#[test]
fn write_staging_and_snapshot_staging() {
    for (enc, want) in [
        (KvEncoding::Int8PerTokenHead, 2.03125),
        (KvEncoding::Fp8E4m3, 2.03125),
        (KvEncoding::Tq4Nc, 1.03125),
        (KvEncoding::Fp16, 4.0),
    ] {
        let bytes = qfn(enc, K512, true).write_staging_bytes(4096);
        assert_eq!(bytes as f64 / MIB as f64, want);
    }
    assert_eq!(SNAPSHOT_STAGING_PER_RANK, 16 * MIB);
    // Counted once per instance: TP2 32 MiB, TP4 64 MiB.
    assert_eq!(
        (2 * SNAPSHOT_STAGING_PER_RANK, 4 * SNAPSHOT_STAGING_PER_RANK),
        (32 * MIB, 64 * MIB)
    );
}

/// Every device buffer of the pool and its contexts, one entry per allocation.
fn pool_buffers(l: &Layout, blocks: u64, extra: u64) -> Vec<u64> {
    let (g, s) = (&l.geometry, &l.shape);
    let (main, mtp, d, w) = (
        g.main_layers,
        g.draft.mtp_layers(),
        l.decode_slots(),
        l.context_pages(),
    );
    let (layers, local) = (main + mtp, blocks.div_ceil(g.tp / 2));
    let lane = u64::from(s.lane);
    let rows = |n: u64| n.div_ceil(g.page.tokens);
    let pages = main * (d + extra + 1)
        + mtp * (d + 1)
        + (w.max(d) + 1)
        + lane * (w + 1 + rows(s.lane_write_rows))
        + rows(s.main_write_rows);
    let (data, scale) = (pages * g.page.data, pages * g.page.scale);
    let tags = (main * (d + extra) + mtp * d) * 16;
    let mut out = vec![data, data, scale, scale, tags, 2 * 4];
    let mut path = |window: u64, write_rows: u64| {
        out.extend([
            local * 16,
            layers * local * 4,
            layers * 8 * 4,
            layers * 12 * 8,
            (2 * local + window) * 4,
            s.read_seqs * (w + 1) * 4,
            layers * write_rows * 4,
            4096 * 16,
        ]);
    };
    path(w.max(d), s.main_write_rows);
    if s.lane {
        path(w, s.lane_write_rows);
    }
    out
}

#[test]
fn device_reservation_charges_each_buffer_once() {
    // Odd counts, so that every rounding shows.
    for (tp, enc, layers, context, lane) in [
        (4, KvEncoding::Tq4Nc, 1, 70_001, true),
        (4, KvEncoding::Fp16, 1, 70_001, false),
        (2, KvEncoding::Int8PerTokenHead, 2, K512, true),
        (2, KvEncoding::Fp8E4m3, 0, 16, true),
    ] {
        let mut g = geometry(tp, 12, enc, IndexBytes(132), 5);
        g.draft = match layers {
            0 => Draft::None,
            _ => Draft::Mtp { layers, steps: 5 },
        };
        let mut s = shape(context, 3, lane);
        (s.read_seqs, s.main_write_rows, s.lane_write_rows) = (5, 1_001, 333);
        let l = Layout::new(g, s, real()).unwrap();
        for (blocks, extra) in [(0, 0), (9_001, 0), (9_001, l.lane_window().min(77))] {
            let got = l.device(blocks, extra).unwrap();
            let buffers = pool_buffers(&l, blocks, extra);
            let want: u64 = buffers.iter().map(|&n| align_up(n, 256)).sum();
            assert_eq!(got.total() - got.index, want, "{enc:?} {blocks} {extra}");
            assert_eq!(got.index, g.layers() * align_up((blocks + 1) * 132, 256));
        }
    }
}

#[test]
fn lane_adds_its_own_tables_including_mtp_layers() {
    let l = qfn(KvEncoding::Int8PerTokenHead, K512, true);
    let on = Layout::new(l.geometry, l.shape, real()).unwrap();
    let mut s = l.shape;
    s.lane = false;
    let off = Layout::new(l.geometry, s, real()).unwrap();
    let (a, b) = (on.device(K512, 0).unwrap(), off.device(K512, 0).unwrap());
    let local = K512 / 2;
    assert_eq!(a.mapping - b.mapping, local * 16 + 13 * local * 4);
    let scratch = (2 * local + 32_768) * 4;
    let read_table = align_up(16 * 32_769 * 4, 256);
    let write_slots = align_up(13 * 4096 * 4, 256);
    assert_eq!(
        a.workspace - b.workspace,
        scratch + read_table + write_slots + 65_536
    );
    // State and counters are resident on each path, MTP layer included.
    assert_eq!(
        a.fixed - b.fixed,
        align_up(13 * 32, 256) + align_up(13 * 96, 256)
    );
    // Lent slots carry a tag but belong to no path's tables.
    let lent = on.device(K512, 1024).unwrap();
    assert_eq!(lent.mapping - a.mapping, 12 * 1024 * 16);
    assert_eq!((lent.workspace, lent.fixed), (a.workspace, a.fixed));
}

#[test]
fn payload_and_host_buffers_have_no_padding_copies() {
    let l = qfn(KvEncoding::Tq4Nc, K512, true);
    let bare = l.device(K512, 100).unwrap();
    // Without metadata the reservation is the B1 payload and write staging.
    let staging = 2 * l.write_staging_bytes(4096);
    assert_eq!(bare.index, (K512 + 1) * 13 * 132);
    assert_eq!(bare.write_staging, staging);
    assert_eq!(
        bare.total(),
        l.hot_payload_bytes(100) + staging + bare.index
    );

    let l = Layout::new(l.geometry, l.shape, real()).unwrap();
    // One pinned buffer per layer. Only an odd page count needs rounding.
    for pages in [262_144, 262_145] {
        let h = l.host(K512, pages).unwrap();
        assert_eq!(h.kv, 13 * align_up(pages * 4_224, 4096));
        // Update lists of both paths; padding blocks have no binding.
        assert_eq!(h.mapping, 2 * 262_144 * 16);
        assert_eq!(h.snapshot_staging, 16 * MIB);
        assert_eq!(h.fixed, MIB + pages * 64);
    }
    assert!(l.device(K512, 32_769).is_err());
    assert!(l.device(MAX_BLOCKS + 1, 0).is_err());
}

#[test]
fn ram_prefix_payload_for_16x512k() {
    let checkpoint = 36 * (15_360 + 786_432) + 13 * 1_024 + 184_336;
    assert_eq!(checkpoint, 29_062_160);
    let total = |index: IndexBytes, endpoints: u64| {
        let g = geometry(4, 12, KvEncoding::Int8PerTokenHead, index, 5);
        let pages = 4 * g.local_blocks(K512) * g.prefix_page_bytes();
        (pages + endpoints * 4 * checkpoint) as f64 / GIB as f64
    };
    let int8 = IndexBytes::sharded(4, INDEX_ROW_INT8).unwrap();
    let fp16 = IndexBytes::sharded(4, INDEX_ROW_FP16).unwrap();
    let near = |x: f64, want: f64| (x - want).abs() < 0.005;
    assert!(near(total(int8, 16), 110.71));
    assert!(near(total(int8, 32), 112.44));
    assert!(near(total(fp16, 16), 113.86));
    assert!(near(total(IndexBytes::REPLICATED_FP16, 16), 133.36));
    let l = qfn(KvEncoding::Int8PerTokenHead, K512, true);
    assert_eq!(l.geometry.prefix_page_bytes(), 13 * 8_320 + 2 * 13 * 132);
}

#[test]
fn dflash2_draft_context() {
    let draft_page = PageBytes::new(16, 100, 64).unwrap();
    let ring = DFlash2 {
        steps: 7,
        layers: 2,
        page: draft_page,
        context: DraftContext::Ring {
            window_tokens: 2_048,
            slots: 4,
        },
        extra_bytes: 1_000,
    };
    // ceil((2048 + 7 + 15) / 16) = 130 pages per slot, plus one dummy.
    assert_eq!(ring.pages(4096), 521);
    let kv = align_up(521 * 100, 256) + 521 * 64;
    assert_eq!(ring.device_bytes(4096, 1), 2 * 2 * kv + 1_000);
    let blocks = DFlash2 {
        context: DraftContext::Blocks,
        ..ring
    };
    assert_eq!(blocks.pages(4096), 4_097);
    // DFlash2 adds no host history layer; its K sizes D.
    let mut g = geometry(4, 12, KvEncoding::Tq4Nc, IndexBytes::REPLICATED_FP16, 0);
    g.draft = Draft::DFlash2(ring);
    let l = Layout::new(g, shape(K512, 16, false), bare()).unwrap();
    assert_eq!((g.layers(), l.decode_slots()), (12, 16 * 8 * 129));
}

#[test]
fn plan_bounds_blocks_and_extra() {
    let l = qfn(KvEncoding::Int8PerTokenHead, K512, true);
    let base = |avail| Limits {
        device_avail: avail,
        host_budget: 144 * GIB,
        native_blocks: 1 << 22,
        max_requests: 16,
    };
    let p = l.plan(&base(u64::MAX >> 8)).unwrap();
    assert_eq!(
        (p.blocks, p.bound, p.full_requests),
        (K512, BlockBound::Concurrency, 16)
    );
    assert_eq!(p.extra, l.context_pages());
    // Exactly 1,024 extra slots: each costs 12 main-layer pages here.
    let need = l.device(K512, 0).unwrap().total();
    let p = l.plan(&base(need + 1_024 * 12 * 8_320)).unwrap();
    assert_eq!((p.bound, p.extra), (BlockBound::Concurrency, 1_024));
    assert_eq!(p.device_base.total(), need);
    // 96 GiB is below the 105.625 GiB active payload: fewer full requests.
    let mut lim = base(u64::MAX >> 8);
    lim.host_budget = 96 * GIB;
    let p = l.plan(&lim).unwrap();
    assert_eq!((p.bound, p.full_requests), (BlockBound::Host, 14));
    assert!(p.host_instance <= 96 * GIB);
    lim.host_budget = 4 * GIB;
    assert!(matches!(
        l.plan(&lim),
        Err(LayoutError::Shortfall {
            need: 32_768,
            bound: BlockBound::Host,
            ..
        })
    ));
    // Without a Lane nothing is lent.
    let solo = qfn(KvEncoding::Int8PerTokenHead, K512, false);
    assert_eq!(solo.plan(&base(u64::MAX >> 8)).unwrap().extra, 0);
    assert!(solo.device(K512, 1).is_err());
}

#[test]
fn geometry_and_ownership() {
    let g = geometry(4, 12, KvEncoding::Fp16, IndexBytes::REPLICATED_FP16, 5);
    assert_eq!((g.dcp(), g.layers()), (2, 13));
    // Busiest DCP owner, as `PagedKvArena::alloc_dcp` rank 0.
    assert_eq!(
        (g.local_blocks(5), g.local_blocks(4), g.local_blocks(0)),
        (3, 2, 0)
    );
    let mut bad = g;
    bad.tp = 3;
    assert!(matches!(bad.validate(), Err(LayoutError::Unsupported(_))));
    bad.tp = 4;
    bad.main_layers = 0;
    assert!(matches!(bad.validate(), Err(LayoutError::OutOfRange(..))));
    assert!(PageBytes::new(16, 0, 0).is_err());
    assert!(Layout::new(g, shape(0, 16, true), bare()).is_err());
}

#[test]
fn dflash2_bounds_reject_huge_contexts() {
    let page = PageBytes::new(1, 1 << 22, 0).unwrap();
    let ring = |window_tokens, slots| DFlash2 {
        steps: 7,
        layers: 256,
        page,
        context: DraftContext::Ring {
            window_tokens,
            slots,
        },
        extra_bytes: 0,
    };
    let mut g = geometry(4, 12, KvEncoding::Fp16, IndexBytes::REPLICATED_FP16, 0);
    g.draft = Draft::DFlash2(ring(1 << 24, 4_096));
    assert!(matches!(
        g.validate(),
        Err(LayoutError::OutOfRange("DFlash2 pages", _))
    ));
    g.draft = Draft::DFlash2(ring(0, 4));
    assert!(g.validate().is_err());
    g.draft = Draft::DFlash2(DFlash2 {
        context: DraftContext::Blocks,
        layers: 0,
        ..ring(1, 1)
    });
    assert!(g.validate().is_err());
}

#[test]
fn paged_draft_and_index_reduce_the_block_limit_before_lending() {
    for tp in [2, 4] {
        let mut g = geometry(
            tp,
            12,
            KvEncoding::Tq4Nc,
            IndexBytes::sharded(tp, INDEX_ROW_INT8).unwrap(),
            0,
        );
        let page = PageBytes::from_encoding(KvEncoding::Int8PerTokenHead, 16, 8 / tp, 128).unwrap();
        g.draft = Draft::DFlash2(DFlash2 {
            steps: 7,
            layers: 5,
            page,
            context: DraftContext::Blocks,
            extra_bytes: 0,
        });
        let layout = Layout::new(g, shape(K512, 16, true), bare()).unwrap();
        let device = layout.device(K512, 0).unwrap();
        let per_block = 42_240 * (4 / tp);
        assert_eq!(device.draft, (K512 + 1) * per_block);
        assert_eq!(device.index, (K512 + 1) * 12 * (4 / tp) * 132);
        assert_eq!(128 * per_block * tp, 20 * MIB + 640 * 1024);
        let mut limits = Limits {
            device_avail: device.total(),
            host_budget: 144 * GIB,
            native_blocks: K512,
            max_requests: 16,
        };
        let p = layout.plan(&limits).unwrap();
        assert_eq!((p.blocks, p.full_requests, p.extra), (K512, 16, 0));
        limits.device_avail -= 1;
        let p = layout.plan(&limits).unwrap();
        assert_eq!(
            (p.blocks, p.full_requests, p.bound),
            (K512 - 1, 15, BlockBound::Device)
        );
        assert!(p.device.total() <= limits.device_avail);
    }
}

#[test]
fn prefix_payload_and_extra_mappings_share_one_remaining_budget() {
    let mut l = qfn(KvEncoding::Int8PerTokenHead, K512, true);
    l.meta.host_align = 4096;
    let b = 16 * K512 / QWEN4_PAGE_TOKENS;
    let active = l.geometry.local_blocks(b);
    let limits = Limits {
        device_avail: 16 * GIB,
        host_budget: 144 * GIB,
        native_blocks: b,
        max_requests: 16,
    };
    let plan = l.plan(&limits).unwrap();
    assert_eq!(plan.blocks, b);
    let index = b * l.geometry.index_block_bytes();
    assert_eq!(index, 858 * MIB);
    let snapshots = 16 * 29_062_160 + index;
    let extra = |n| l.host(b, active + n).unwrap().total() - plan.host.total();
    let n = largest_fit(MAX_BLOCKS - active, |n| {
        extra(n) + snapshots <= plan.host_remaining
    });
    assert!(extra(n) + snapshots <= plan.host_remaining);
    assert!(extra(n + 1) + snapshots > plan.host_remaining);
    assert_eq!(plan.host_instance + 4 * plan.host_remaining, 144 * GIB);
    assert!(n > 82000 && n < 82500);
}
