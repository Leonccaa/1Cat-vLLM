// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Fixtures of the device tests: one small batch, stored in the native arena
//! and in the pool, with the writers and attention calls that touch it.

use std::ops::Range;

use anyhow::Result;
use onecat_ops::attention as ops;
use onecat_ops::mem::{read_device_vec, stream_sync};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDcpPagedLseDesc, OnecatPagedAttnDesc,
    OnecatQkNormRopeKvDesc, OnecatQsaDenseDecodeDesc, OnecatQsaFusedPrepDesc,
    OnecatQsaSparseAttnDesc, OnecatStream, Session,
};
use onecat_plan::KvCodecKind;

use super::HostKvPath::{Lane, Main};
use super::{HostKvPoolLayout, HostKvPoolShape};
use crate::blocks::PagedKvArena;
use crate::hostkv_view::KvBases;

pub(super) const CODECS: [KvCodecKind; 4] = [
    KvCodecKind::Fp16,
    KvCodecKind::Int8PerTokenHead,
    KvCodecKind::Fp8E4m3,
    KvCodecKind::Tq4Nc,
];
pub(super) const DCP: [(usize, usize); 3] = [(1, 0), (2, 0), (2, 1)];
pub(super) const PAGE: usize = 16;
pub(super) const DIM: usize = 256;
pub(super) const HEADS: usize = 8;
pub(super) const TOPK: usize = 9;
/// Tokens a sequence may hold and still take the dense pass of a gated step.
pub(super) const BUDGET: i32 = 112;
pub(super) const STRIDE: usize = 24;
pub(super) const USABLE: usize = 64;
/// 19 pages (selected), 7 (gated), 10 (crosses the top-k), then graph padding.
pub(super) const LENS: [usize; 4] = [300, 100, 160, 1];
pub(super) const PAD: usize = 3;
pub(super) const ROWS: usize = 300 + 100 + 160 + PAGE;
pub(super) const WORK: usize = 64 << 20;
pub(super) const POISON: u8 = 0xee;
/// Selection prefers these pages, so some visible pages are never read.
pub(super) const PREFER: [usize; 19] = [
    0, 3, 6, 9, 12, 15, 18, 14, 17, 2, 5, 8, 11, 1, 4, 7, 10, 13, 16,
];

pub(super) fn pages(tokens: usize) -> usize {
    tokens.div_ceil(PAGE)
}

/// Logical block of page `p` of real sequence `s`.
pub(super) fn block(s: usize, p: usize) -> usize {
    let first: usize = LENS[..s].iter().map(|&n| pages(n)).sum();
    ((first + p) * 13 + 5) % USABLE
}

/// Reproducible FP16 values in [-1, 1) that differ between seeds.
pub(super) fn noise(seed: u32, len: usize) -> Vec<u16> {
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let sign = ((x >> 31) as u16) << 15;
            // Exponents 2^-4 to 2^-1 with a random mantissa.
            sign | ((11 + (x >> 8 & 3) as u16) << 10) | (x >> 12 & 0x3ff) as u16
        })
        .collect()
}

pub(super) struct Rig {
    pub(super) sess: Session,
    pub(super) stream: OnecatStream,
    pub(super) work: DeviceBuffer,
    pub(super) rope: DeviceBuffer,
    pub(super) ones: DeviceBuffer,
}

impl Rig {
    pub(super) fn new() -> Result<Self> {
        let sess = Session::new(0)?;
        let stream = sess.compute_stream();
        let rope = sess.alloc_zeroed(1024 * 64 * 4, stream)?;
        ops::rope_init_fp64_cache(DeviceMutPtr::from_buf(&rope), 1024, 64, 1e6, 1.0, stream)?;
        let work = sess.alloc_zeroed(WORK, stream)?;
        let ones = sess.alloc_buffer(DIM * 2)?;
        ones.copy_from_host_slice(&[0x3c00u16; DIM], stream)?;
        stream_sync(stream)?;
        Ok(Self {
            sess,
            stream,
            work,
            rope,
            ones,
        })
    }

    pub(super) fn put<T: Copy>(&self, data: &[T]) -> Result<DeviceBuffer> {
        let buf = self.sess.alloc_buffer(std::mem::size_of_val(data))?;
        self.set(&buf, data)?;
        Ok(buf)
    }

    pub(super) fn set<T: Copy>(&self, buf: &DeviceBuffer, data: &[T]) -> Result<()> {
        buf.copy_from_host_slice(data, self.stream)?;
        stream_sync(self.stream)
    }

    pub(super) fn poisoned(&self, bytes: usize) -> Result<DeviceBuffer> {
        let buf = self.sess.alloc_buffer(bytes)?;
        buf.memset(i32::from(POISON), self.stream)?;
        Ok(buf)
    }

    pub(super) fn get<T: Copy + Default>(&self, buf: &DeviceBuffer) -> Result<Vec<T>> {
        let len = buf.len() / std::mem::size_of::<T>();
        let out = read_device_vec(DevicePtr::from_buf(buf), len, self.stream)?;
        stream_sync(self.stream)?;
        Ok(out)
    }
}

/// K, V and scale buffers with the bytes of one page in each.
pub(super) struct Store {
    pub(super) bufs: Vec<(DeviceBuffer, usize)>,
}

impl Store {
    pub(super) fn new(rig: &Rig, count: usize, data: usize, scale: usize) -> Result<Self> {
        let widths = [data, data, scale, scale];
        let bufs = widths[..if scale > 0 { 4 } else { 2 }]
            .iter()
            .map(|&w| Ok((rig.poisoned(count * w)?, w)))
            .collect::<Result<_>>()?;
        Ok(Self { bufs })
    }

    pub(super) fn poison(&self, rig: &Rig) -> Result<()> {
        for (buf, _) in &self.bufs {
            buf.memset(i32::from(POISON), rig.stream)?;
        }
        Ok(())
    }

    pub(super) fn bases(&self) -> KvBases {
        let at = |i: usize| DeviceMutPtr::from_opt_buf(self.bufs.get(i).map(|(b, _)| b));
        KvBases {
            k: at(0),
            v: at(1),
            k_scales: at(2),
            v_scales: at(3),
        }
    }

    pub(super) fn host(&self, rig: &Rig) -> Result<Vec<(Vec<u8>, usize)>> {
        self.bufs
            .iter()
            .map(|(buf, w)| Ok((rig.get(buf)?, *w)))
            .collect()
    }
}

pub(super) fn layout(dcp: (usize, usize), data: usize, scale: usize) -> Result<HostKvPoolLayout> {
    HostKvPoolLayout::new(HostKvPoolShape {
        main_layers: 3,
        mtp_layers: 1,
        decode_slots: 40,
        extra_slots: 40,
        context_pages: 48,
        lane: true,
        main_write_rows: ROWS,
        lane_write_rows: ROWS,
        page_tokens: PAGE,
        page_data_bytes: data,
        page_scale_bytes: scale,
        dcp_size: dcp.0,
        dcp_rank: dcp.1,
    })
}

/// The same geometry in the native arena's numbering and in the pool's.
pub(super) struct Pair {
    pub(super) codec: KvCodecKind,
    pub(super) dcp: (usize, usize),
    pub(super) arena: PagedKvArena,
    pub(super) native: Store,
    pub(super) layout: HostKvPoolLayout,
    pub(super) pool: Store,
}

impl Pair {
    pub(super) fn new(rig: &Rig, codec: KvCodecKind, dcp: (usize, usize)) -> Result<Self> {
        // Geometry and dummy numbers only; `native` replaces its zeroed layer.
        let arena = PagedKvArena::alloc_dcp(
            &rig.sess,
            1,
            USABLE + 1,
            PAGE,
            1,
            DIM,
            codec,
            dcp.0,
            dcp.1,
            rig.stream,
        )?;
        let (data, scale) = (arena.data_bytes_per_block, arena.scale_bytes_per_block);
        let layout = layout(dcp, data, scale)?;
        Ok(Self {
            codec,
            dcp,
            native: Store::new(rig, arena.phys_total_blocks, data, scale)?,
            pool: Store::new(rig, layout.total_pages(), data, scale)?,
            arena,
            layout,
        })
    }

    pub(super) fn native_table(&self) -> Vec<i32> {
        let mut table = vec![-1; LENS.len() * STRIDE];
        for (s, &len) in LENS.iter().enumerate().take(PAD) {
            for p in 0..pages(len) {
                table[s * STRIDE + p] = block(s, p) as i32;
            }
        }
        table[PAD * STRIDE..].fill(self.arena.dummy_block);
        table
    }
}

/// Whether the rank of `layout` stores block `v`.
pub(super) fn owns(layout: &HostKvPoolLayout, v: usize) -> bool {
    v % layout.shape().dcp_size == layout.shape().dcp_rank
}

/// Pool pages of the owned blocks, and the padding page that goes with them.
pub(super) struct Place {
    pub(super) name: &'static str,
    pub(super) page: Vec<Option<usize>>,
    pub(super) dummy: usize,
}

impl Place {
    pub(super) fn new(
        layout: &HostKvPoolLayout,
        name: &'static str,
        range: Range<usize>,
        dummy: usize,
    ) -> Self {
        let mut owned: Vec<_> = (0..PAD)
            .flat_map(|s| (0..pages(LENS[s])).map(move |p| (p % 3, s, p)))
            .filter(|&(_, s, p)| owns(layout, block(s, p)))
            .collect();
        // Always selected pages first: one of them gets the range's first page.
        owned.sort_unstable();
        assert!(owned.len() <= range.len());
        let mut page = vec![None; USABLE];
        for (i, (_, s, p)) in owned.into_iter().enumerate() {
            page[block(s, p)] = Some(range.start + i * 7 % range.len());
        }
        Self { name, page, dummy }
    }

    /// Hot slots and windows of both paths. The first one starts at page 0.
    pub(super) fn all(layout: &HostKvPoolLayout) -> Vec<Self> {
        let l = layout;
        let split = l.shape().decode_slots;
        let hot = |path, layer| (l.hot(path, layer, split), l.dummy(path, layer, false));
        let window = |path| (l.window(path), l.dummy(path, 0, true));
        [
            ("Main hot", hot(Main, 0)),
            ("Lane hot", hot(Lane, 1)),
            ("MTP hot", hot(Main, 3)),
            ("Main window", window(Main)),
            ("Lane window", window(Lane)),
        ]
        .into_iter()
        .map(|(name, (range, dummy))| Self::new(layout, name, range, dummy))
        .collect()
    }

    pub(super) fn slot(&self, layout: &HostKvPoolLayout, logical: usize) -> i32 {
        let (v, row) = (logical / PAGE, logical % PAGE);
        if v == USABLE {
            layout.write_slot(self.dummy, row)
        } else {
            self.page[v].map_or(-1, |page| layout.write_slot(page, row))
        }
    }

    /// Only pages some query reads by the contract's rule; all others are -1.
    pub(super) fn table(&self, layout: &HostKvPoolLayout, batch: &Batch, sparse: bool) -> Vec<i32> {
        let mut table = vec![-1; LENS.len() * STRIDE];
        for (t, (&s, &pos)) in batch.seq.iter().zip(&batch.pos).enumerate() {
            let s = s as usize;
            let n = pages((pos as usize + 1).min(LENS[s]));
            let mut read = |p: usize| {
                let page = if s == PAD {
                    Some(self.dummy)
                } else {
                    self.page[block(s, p)]
                };
                table[s * STRIDE + p] = page.map_or(-1, |page| layout.read_entry(page));
            };
            if !sparse || n <= TOPK {
                (0..n).for_each(&mut read);
            } else {
                let row = &batch.topk[t * TOPK..][..TOPK];
                row.iter()
                    .filter(|&&p| p >= 0)
                    .for_each(|&p| read(p as usize));
            }
        }
        table
    }
}

/// Queries at the end of every sequence.
pub(super) struct Batch {
    pub(super) max_q: usize,
    pub(super) start: Vec<i32>,
    pub(super) seq: Vec<i32>,
    pub(super) pos: Vec<i32>,
    /// As selection writes it: rows of gated sequences keep what was there.
    pub(super) topk: Vec<i32>,
}

impl Batch {
    pub(super) fn new(max_q: usize, gated: bool) -> Self {
        Self::of(&LENS, max_q, gated)
    }

    /// Sequence 0 alone: long single prefills have kernels of their own.
    pub(super) fn solo(max_q: usize) -> Self {
        Self::of(&LENS[..1], max_q, false)
    }

    fn of(lens: &[usize], max_q: usize, gated: bool) -> Self {
        let (mut start, mut seq, mut pos, mut topk) = (vec![0], vec![], vec![], vec![]);
        for (s, &len) in lens.iter().enumerate() {
            for q in len - max_q.min(len)..len {
                let n = pages(q + 1);
                let row = seq.len();
                seq.push(s as i32);
                pos.push(q as i32);
                let mut picks: Vec<i32> = if gated && len as i32 <= BUDGET {
                    vec![STRIDE as i32 - 1; TOPK]
                } else if n <= TOPK {
                    (0..n as i32).collect()
                } else {
                    let tail = n - 1;
                    let mut picks: Vec<_> = PREFER.into_iter().filter(|&p| p < tail).collect();
                    picks.truncate(TOPK - 1);
                    picks.push(tail);
                    picks.rotate_left(row % TOPK);
                    picks.into_iter().map(|p| p as i32).collect()
                };
                picks.resize(TOPK, -1);
                topk.extend(picks);
            }
            start.push(seq.len() as i32);
        }
        Self {
            max_q,
            start,
            seq,
            pos,
            topk,
        }
    }
}

/// Rows of one write: logical token slots, positions and unnormalized K/V.
pub(super) struct Rows {
    pub(super) slots: Vec<i32>,
    pub(super) pos: Vec<i32>,
    pub(super) seed: u32,
}

impl Rows {
    /// Every row of every sequence, then a full padding page.
    pub(super) fn all(seed: u32) -> Self {
        let (mut slots, mut pos) = (vec![], vec![]);
        for (s, &len) in LENS.iter().enumerate().take(PAD) {
            for t in 0..len {
                slots.push((block(s, t / PAGE) * PAGE + t % PAGE) as i32);
                pos.push(t as i32);
            }
        }
        slots.extend((0..PAGE).map(|r| (USABLE * PAGE + r) as i32));
        pos.extend([0; PAGE]);
        assert_eq!(slots.len(), ROWS);
        Self { slots, pos, seed }
    }

    /// The query rows of `batch`.
    pub(super) fn queries(batch: &Batch, seed: u32) -> Self {
        let slot = |(&s, &t): (&i32, &i32)| {
            let (s, t) = (s as usize, t as usize);
            let v = if s == PAD { USABLE } else { block(s, t / PAGE) };
            (v * PAGE + t % PAGE) as i32
        };
        Self {
            slots: batch.seq.iter().zip(&batch.pos).map(slot).collect(),
            pos: batch.pos.clone(),
            seed,
        }
    }
}

/// Uploaded inputs of a write. The kernels normalize Q and K in place.
pub(super) struct WriteIo {
    pub(super) len: usize,
    pub(super) q: DeviceBuffer,
    pub(super) k: DeviceBuffer,
    pub(super) v: DeviceBuffer,
    pub(super) pos: DeviceBuffer,
    pub(super) slots: DeviceBuffer,
}

impl WriteIo {
    pub(super) fn new(rig: &Rig, rows: &Rows, slots: &[i32]) -> Result<Self> {
        let n = rows.slots.len();
        let io = Self {
            len: n,
            q: rig.sess.alloc_buffer(n * HEADS * DIM * 2)?,
            k: rig.sess.alloc_buffer(n * DIM * 2)?,
            v: rig.sess.alloc_buffer(n * DIM * 2)?,
            pos: rig.put(&rows.pos)?,
            slots: rig.sess.alloc_buffer(n * 4)?,
        };
        io.load(rig, rows, slots)?;
        Ok(io)
    }

    pub(super) fn load(&self, rig: &Rig, rows: &Rows, slots: &[i32]) -> Result<()> {
        rig.set(&self.q, &noise(rows.seed, self.len * HEADS * DIM))?;
        rig.set(&self.k, &noise(rows.seed + 1, self.len * DIM))?;
        rig.set(&self.v, &noise(rows.seed + 2, self.len * DIM))?;
        rig.set(&self.slots, slots)
    }

    pub(super) fn write(&self, rig: &Rig, pair: &Pair, kv: &KvBases) -> Result<()> {
        ops::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                q: self.q.as_mut_ptr(),
                k: self.k.as_mut_ptr(),
                v: self.v.as_ptr(),
                q_norm_w: rig.ones.as_ptr(),
                k_norm_w: rig.ones.as_ptr(),
                cos_sin_cache: rig.rope.as_ptr(),
                positions: i32s(&self.pos),
                slot_mapping: i32s(&self.slots),
                k_cache: kv.k.as_mut_ptr(),
                v_cache: kv.v.as_mut_ptr(),
                k_scales: kv.k_scales.as_mut_ptr(),
                v_scales: kv.v_scales.as_mut_ptr(),
                num_tokens: self.len as i32,
                num_q_heads: HEADS as i32,
                num_kv_heads: 1,
                head_dim: DIM as i32,
                rotary_dim: 64,
                block_size: PAGE as i32,
                rms_eps: 1e-6,
                gemma_norm: false,
                neox_style: true,
                kv_codec: pair.arena.kv_codec,
            },
            rig.stream,
        )
    }

    pub(super) fn write_now(&self, rig: &Rig, pair: &Pair, kv: &KvBases) -> Result<()> {
        self.write(rig, pair, kv)?;
        stream_sync(rig.stream)
    }

    /// The decode writer, which also builds the index from logical blocks.
    pub(super) fn write_fused(
        &self,
        rig: &Rig,
        pair: &Pair,
        batch: &Batch,
        kv: &KvBases,
    ) -> Result<()> {
        let (seqs, n) = (LENS.len(), self.len);
        let raw = rig.put(&noise(900, n * 5 * 128))?;
        let start = rig.put(&batch.start)?;
        let table = rig.put(&pair.native_table())?;
        let state = rig.put(&[0i32, 1, 2, 3])?;
        let ring = rig.sess.alloc_zeroed(seqs * 4 * 128 * 2, rig.stream)?;
        let index = rig
            .sess
            .alloc_zeroed((USABLE + 1) * 4 * 128 * 2, rig.stream)?;
        let q_index = rig.sess.alloc_zeroed(n * 4 * 128 * 2, rig.stream)?;
        ops::qsa_qk_norm_rope_kv_write_and_pre_index_quant(
            &OnecatQsaFusedPrepDesc {
                q: self.q.as_mut_ptr(),
                k: self.k.as_mut_ptr(),
                v: self.v.as_ptr(),
                q_norm_w: rig.ones.as_ptr(),
                k_norm_w: rig.ones.as_ptr(),
                cos_sin_cache: rig.rope.as_ptr(),
                positions: i32s(&self.pos),
                slot_mapping: i32s(&self.slots),
                k_cache: kv.k.as_mut_ptr(),
                v_cache: kv.v.as_mut_ptr(),
                qk_raw: raw.as_ptr(),
                idx_q_norm_w: rig.ones.as_ptr(),
                idx_k_norm_w: rig.ones.as_ptr(),
                query_start_loc: i32s(&start),
                block_table: i32s(&table),
                state_slots: i32s(&state),
                out_state_slots: std::ptr::null(),
                raw_k_ring: ring.as_mut_ptr(),
                k_idx_cache: index.as_mut_ptr(),
                q_idx_out: q_index.as_mut_ptr(),
                num_seqs: seqs as i32,
                num_tokens: n as i32,
                num_q_heads: HEADS as i32,
                num_kv_heads: 1,
                idx_heads: 4,
                page_size_idx: 4,
                max_pages: STRIDE as i32,
                rms_eps: 1e-6,
                gemma_norm: false,
                compute_q: true,
                ..Default::default()
            },
            pair.arena.kv_codec,
            kv.k_scales,
            kv.v_scales,
            rig.stream,
        )?;
        stream_sync(rig.stream)
    }
}

pub(super) fn i32s(buf: &DeviceBuffer) -> *const i32 {
    DevicePtr::from_buf(buf).as_typed_ptr::<i32>()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kernel {
    Paged,
    PagedGated,
    Sparse,
    Union,
    /// Dense pass for short sequences, sparse pass for the others.
    Decode,
    DcpDense,
    DcpSparse,
}

impl Kernel {
    pub(super) fn sparse(self) -> bool {
        !matches!(self, Self::Paged | Self::PagedGated | Self::DcpDense)
    }

    /// Calls the model makes for this codec, DCP width and query count.
    pub(super) fn list(codec: KvCodecKind, dcp: usize, max_q: usize) -> Vec<Self> {
        if dcp > 1 {
            return vec![Self::DcpDense, Self::DcpSparse];
        }
        let mut all = vec![Self::Paged, Self::Sparse];
        if codec == KvCodecKind::Fp16 {
            all.push(Self::PagedGated);
            all.push(if max_q <= 8 {
                Self::Decode
            } else {
                Self::Union
            });
        }
        all
    }
}

/// One attention call with fixed device addresses, so it can be captured.
pub(super) struct Attention {
    pub(super) kernel: Kernel,
    pub(super) max_q: usize,
    pub(super) seqs: usize,
    pub(super) tokens: usize,
    pub(super) q: DeviceBuffer,
    pub(super) gate: DeviceBuffer,
    pub(super) table: DeviceBuffer,
    pub(super) topk: DeviceBuffer,
    pub(super) lens: DeviceBuffer,
    pub(super) start: DeviceBuffer,
    pub(super) pos: DeviceBuffer,
    pub(super) seq: DeviceBuffer,
    pub(super) out: DeviceBuffer,
    pub(super) lse: DeviceBuffer,
}

impl Attention {
    pub(super) fn new(rig: &Rig, pair: &Pair, kernel: Kernel, batch: &Batch) -> Result<Self> {
        let tokens = batch.seq.len();
        let rows = pair.dcp.0 * tokens * HEADS;
        Ok(Self {
            kernel,
            max_q: batch.max_q,
            seqs: batch.start.len() - 1,
            tokens,
            q: rig.put(&noise(77, rows * DIM))?,
            gate: rig.put(&noise(78, rows * DIM))?,
            table: rig.put(&pair.native_table())?,
            topk: rig.put(&batch.topk)?,
            lens: rig.put(&LENS.map(|n| n as i32))?,
            start: rig.put(&batch.start)?,
            pos: rig.put(&batch.pos)?,
            seq: rig.put(&batch.seq)?,
            out: rig.poisoned(rows * DIM * 2)?,
            lse: rig.poisoned(rows * 4)?,
        })
    }

    pub(super) fn enqueue(
        &self,
        rig: &Rig,
        pair: &Pair,
        kv: &KvBases,
        dummy: (i32, i32),
    ) -> Result<()> {
        let (sess, stream) = (&rig.sess, rig.stream);
        let gate = DevicePtr::from_buf(&self.gate);
        let (num_seqs, num_tokens) = (self.seqs as i32, self.tokens as i32);
        // A graph bucket's bound, not the length. The long kernels start here.
        let max_kv_len = 512;
        let softmax_scale = 1.0 / 16.0;
        let paged = OnecatPagedAttnDesc {
            q: self.q.as_ptr(),
            k_cache: kv.k.as_ptr(),
            v_cache: kv.v.as_ptr(),
            k_scales: kv.k_scales.as_ptr(),
            v_scales: kv.v_scales.as_ptr(),
            block_table: i32s(&self.table),
            seq_lens: i32s(&self.lens),
            query_start_loc: i32s(&self.start),
            output: self.out.as_mut_ptr(),
            workspace: rig.work.as_mut_ptr(),
            workspace_bytes: WORK,
            num_seqs,
            num_tokens,
            max_q_len: self.max_q as i32,
            max_kv_len,
            max_blocks_per_seq: STRIDE as i32,
            num_q_heads: HEADS as i32,
            num_kv_heads: 1,
            head_dim: DIM as i32,
            block_size: PAGE as i32,
            sliding_window: 0,
            softmax_scale,
            kv_codec: pair.arena.kv_codec,
            is_causal: true,
        };
        let sparse = OnecatQsaSparseAttnDesc {
            q: self.q.as_ptr(),
            k_cache: kv.k.as_ptr(),
            v_cache: kv.v.as_ptr(),
            k_scales: kv.k_scales.as_ptr(),
            v_scales: kv.v_scales.as_ptr(),
            block_table: i32s(&self.table),
            topk_pages: i32s(&self.topk),
            token_to_seq: i32s(&self.seq),
            seq_lens: i32s(&self.lens),
            query_positions: i32s(&self.pos),
            output: self.out.as_mut_ptr(),
            workspace: rig.work.as_mut_ptr(),
            workspace_bytes: WORK,
            num_seqs,
            num_tokens,
            topk_num_pages: TOPK as i32,
            max_blocks_per_seq: STRIDE as i32,
            num_q_heads: HEADS as i32,
            num_kv_heads: 1,
            head_dim: DIM as i32,
            block_size: PAGE as i32,
            softmax_scale,
            kv_codec: pair.arena.kv_codec,
        };
        match self.kernel {
            Kernel::Paged => ops::paged_attention(sess, &paged, stream),
            Kernel::PagedGated => ops::paged_attention_gated_fp16(sess, &paged, gate, stream),
            Kernel::Sparse => ops::qsa_sparse_attention(sess, &sparse, stream),
            Kernel::Union => ops::qsa_sparse_prefill_union_d256_fp16(sess, &sparse, gate, stream),
            Kernel::Decode => {
                ops::qsa_dense_decode_g4_m8_fp16(
                    &OnecatQsaDenseDecodeDesc {
                        q: self.q.as_ptr(),
                        k_cache: kv.k.as_ptr(),
                        v_cache: kv.v.as_ptr(),
                        block_table: i32s(&self.table),
                        token_to_seq: i32s(&self.seq),
                        seq_lens: i32s(&self.lens),
                        query_positions: i32s(&self.pos),
                        q_gate: gate.as_ptr(),
                        output: self.out.as_mut_ptr(),
                        workspace: rig.work.as_mut_ptr(),
                        workspace_bytes: WORK,
                        num_seqs,
                        num_tokens,
                        max_blocks_per_seq: STRIDE as i32,
                        num_q_heads: HEADS as i32,
                        num_kv_heads: 1,
                        block_size: PAGE as i32,
                        softmax_scale,
                        max_dense_kv_len: BUDGET,
                    },
                    stream,
                )?;
                ops::qsa_sparse_decode_gated(sess, &sparse, gate, BUDGET, stream)
            }
            Kernel::DcpDense | Kernel::DcpSparse => {
                let picks = if self.kernel.sparse() { TOPK } else { 0 };
                ops::attn_dcp_paged_lse(
                    sess,
                    &OnecatDcpPagedLseDesc {
                        q: self.q.as_ptr(),
                        k_cache: kv.k.as_ptr(),
                        v_cache: kv.v.as_ptr(),
                        k_scales: kv.k_scales.as_const().as_typed_ptr::<f32>(),
                        v_scales: kv.v_scales.as_const().as_typed_ptr::<f32>(),
                        block_table: i32s(&self.table),
                        topk_pages: if picks > 0 {
                            i32s(&self.topk)
                        } else {
                            std::ptr::null()
                        },
                        seq_lens: i32s(&self.lens),
                        query_start_loc: i32s(&self.start),
                        query_positions: i32s(&self.pos),
                        out_local: self.out.as_mut_ptr(),
                        lse_local: DeviceMutPtr::from_buf(&self.lse).as_typed_mut_ptr::<f32>(),
                        workspace: rig.work.as_mut_ptr(),
                        workspace_bytes: WORK,
                        peer_stride_bytes: 0,
                        num_seqs,
                        num_tokens,
                        max_q_len: self.max_q as i32,
                        max_kv_len,
                        max_blocks_per_seq: STRIDE as i32,
                        topk_num_pages: picks as i32,
                        dcp_size: pair.dcp.0 as i32,
                        dcp_rank: pair.dcp.1 as i32,
                        virtual_dummy_block: dummy.0,
                        phys_dummy_block: dummy.1,
                        local_q_heads: HEADS as i32,
                        num_kv_heads: 1,
                        head_dim: DIM as i32,
                        block_size: PAGE as i32,
                        softmax_scale,
                        kv_codec: pair.arena.kv_codec,
                        is_causal: true,
                    },
                    stream,
                )
            }
        }
    }

    pub(super) fn clear(&self, rig: &Rig) -> Result<()> {
        self.out.memset(i32::from(POISON), rig.stream)?;
        self.lse
            .memset(i32::from(POISON), rig.stream)
            .map_err(Into::into)
    }

    pub(super) fn result(&self, rig: &Rig) -> Result<(Vec<u16>, Vec<u32>)> {
        Ok((rig.get(&self.out)?, rig.get(&self.lse)?))
    }

    pub(super) fn run(
        &self,
        rig: &Rig,
        pair: &Pair,
        kv: &KvBases,
        table: &[i32],
        dummy: (i32, i32),
    ) -> Result<(Vec<u16>, Vec<u32>)> {
        self.clear(rig)?;
        rig.set(&self.table, table)?;
        self.enqueue(rig, pair, kv, dummy)?;
        self.result(rig)
    }

    pub(super) fn run_native(&self, rig: &Rig, pair: &Pair) -> Result<(Vec<u16>, Vec<u32>)> {
        let dummy = (pair.arena.dummy_block, pair.arena.phys_dummy_block);
        self.run(rig, pair, &pair.native.bases(), &pair.native_table(), dummy)
    }
}
