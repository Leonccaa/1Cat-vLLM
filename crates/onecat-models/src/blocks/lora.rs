// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rank-local PEFT weights. Each active adapter has its own compact matrices, which avoids reserving
//! rank-128 slabs for unused slots and layers.
//!
//! `out += scale * (x A^T) B^T` takes two products. Matrices that read the same rows share the first
//! one. Runs of rows with one adapter get plain products, which are ten times faster for a prompt than
//! the kernel with a mask for every row. That one serves rounds whose adapters alternate.
use crate::{LoraAdapterSummary, StepInput};
use anyhow::{Result, bail, ensure};
use onecat_ops::linear::{
    OnecatLoraBgmvDesc, gemm_fp16, gemm_fp16_strided_batched, lora_bgmv_add_fp16,
};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatGemmFp16StridedBatchedDesc,
    OnecatStream, Session, stream_sync,
};
use onecat_weights::lora::{PeftLoraTarget as Target, load_peft_lora_dir_for_kv_heads};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

const CAPACITY: usize = 16;
/// The highest rank of `lora_bgmv_add_fp16`.
const MASKED_RANK: usize = 128;
/// The first product is kept in FP16 at an eighth, so that no large activation overflows it.
const MID_SCALE: f32 = 0.125;

pub(crate) struct Geometry {
    pub hidden: usize,
    pub head_dim: usize,
    pub q: usize,
    pub kv: usize,
    pub intermediate: usize,
    pub max_tokens: usize,
    /// None for recurrent layers, otherwise whether Q includes an interleaved gate.
    pub attention: Vec<Option<bool>>,
    /// The model's KV heads when it has fewer of them than ranks.
    pub kv_heads: Option<usize>,
    /// Whether the attention's gate is a matrix of its own.
    pub attn_gate: bool,
}

/// The matrices of a layer that read the same rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Site {
    Attention,
    Output,
    Mlp,
    Down,
}

impl Site {
    fn of(target: Target) -> Self {
        match target {
            Target::QProj | Target::AttnGateProj | Target::KProj | Target::VProj => Self::Attention,
            Target::OProj => Self::Output,
            Target::GateProj | Target::UpProj => Self::Mlp,
            Target::DownProj => Self::Down,
        }
    }
}

/// What an output takes from the first product of its site: `rank` columns from `column` on.
struct Second {
    target: Target,
    /// The gate that some models have interleaved with Q.
    of_gate: bool,
    /// [output, rank]
    b: DeviceBuffer,
    output: usize,
    rank: usize,
    column: usize,
}

struct SiteWeights {
    /// [width, input]: the `A` of the site's targets below each other, then rows of zeros.
    a: DeviceBuffer,
    input: usize,
    /// Rows of `a`, and how many of them are not only zeros.
    width: usize,
    ranks: usize,
    targets: Vec<Target>,
    seconds: Vec<Second>,
}

struct Adapter {
    info: LoraAdapterSummary,
    weights: BTreeMap<(usize, Site), SiteWeights>,
    /// The rows of this step that go through the adapter.
    spans: Vec<Range<usize>>,
    scale: f32,
    d_scale: DeviceBuffer,
    no_rank_limit: DeviceBuffer,
    /// The same rows for the kernel that goes row by row.
    mask: DeviceBuffer,
    scratch: DeviceBuffer,
}

/// A target's matrices on the host, [rank, input] and [output, rank]. `a` of an interleaved gate is
/// empty: it is that of Q, the pair before.
struct HostPair {
    target: Target,
    of_gate: bool,
    a: Vec<u16>,
    b: Vec<u16>,
    input: usize,
    output: usize,
}

#[derive(Default)]
pub(crate) struct LoraPool {
    adapters: BTreeMap<i32, Adapter>,
    active: Vec<i32>,
    tokens: usize,
    gate_up: Option<DeviceBuffer>,
}

fn upload<T: Copy>(sess: &Session, data: &[T], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buffer = sess.alloc_buffer(std::mem::size_of_val(data))?;
    buffer.copy_from_host_slice(data, stream)?;
    Ok(buffer)
}

/// Columns of a first product of `ranks` in all. Up to 64 columns of a matrix of whole 512 take a
/// kernel for short rows, which is slower than the products of 128 from some hundred rows on.
fn width_of(ranks: usize, input: usize) -> usize {
    let width = ranks.next_multiple_of(8);
    if input >= 2048 && input.is_multiple_of(512) {
        width.max(128)
    } else {
        width
    }
}

/// `B` of gate and up side by side, [2 * inter, ranks]: each half of the output has columns of its own.
fn stack_gate_up(parts: &[HostPair], rank: usize) -> Vec<u16> {
    let (inter, ranks) = (parts[0].output, parts.len() * rank);
    let mut b = vec![0u16; 2 * inter * ranks];
    for (i, part) in parts.iter().enumerate() {
        let first = if part.target == Target::UpProj {
            inter
        } else {
            0
        };
        for (o, row) in part.b.chunks_exact(rank).enumerate() {
            let at = (first + o) * ranks + i * rank;
            b[at..at + rank].copy_from_slice(row);
        }
    }
    b
}

fn upload_site(
    sess: &Session,
    site: Site,
    parts: Vec<HostPair>,
    rank: usize,
    stream: OnecatStream,
) -> Result<SiteWeights> {
    let input = parts[0].input;
    let mut a: Vec<u16> = parts.iter().flat_map(|p| p.a.iter().copied()).collect();
    let ranks = a.len() / input;
    let width = width_of(ranks, input);
    a.resize(width * input, 0);
    let mut targets: Vec<Target> = parts.iter().map(|p| p.target).collect();
    targets.dedup();
    let seconds = if site == Site::Mlp {
        // Both fused and separate MLPs expose [T, gate | up] before SiLU.
        vec![Second {
            target: Target::GateProj,
            of_gate: false,
            b: upload(sess, &stack_gate_up(&parts, rank), stream)?,
            output: 2 * parts[0].output,
            rank: parts.len() * rank,
            column: 0,
        }]
    } else {
        let mut next = 0;
        let mut seconds = Vec::with_capacity(parts.len());
        for part in &parts {
            if !part.of_gate {
                next += rank;
            }
            seconds.push(Second {
                target: part.target,
                of_gate: part.of_gate,
                b: upload(sess, &part.b, stream)?,
                output: part.output,
                rank,
                column: next - rank,
            });
        }
        seconds
    };
    Ok(SiteWeights {
        a: upload(sess, &a, stream)?,
        input,
        width,
        ranks,
        targets,
        seconds,
    })
}

/// The rows of every run of `slot`.
fn spans_of(slots: &[i32], slot: i32) -> Vec<Range<usize>> {
    let mut spans: Vec<Range<usize>> = Vec::new();
    for (row, _) in slots.iter().enumerate().filter(|&(_, &s)| s == slot) {
        match spans.last_mut() {
            Some(span) if span.end == row => span.end += 1,
            _ => spans.push(row..row + 1),
        }
    }
    spans
}

/// Rows times rank below which Q, K and V are faster one by one and row by row: each of the products
/// has to be launched, and the first one hardly gets shorter with fewer rows.
const ROW_BY_ROW: usize = 3072;

/// Whether one kernel for all rows is faster than two products for every run of them.
fn short_runs(spans: &[Range<usize>]) -> bool {
    spans.len() > 1 && spans.iter().map(Range::len).sum::<usize>() < 32 * spans.len()
}

fn split_gated_b(b: &[u16], head_dim: usize, rank: usize) -> (Vec<u16>, Vec<u16>) {
    let mut q = Vec::with_capacity(b.len() / 2);
    let mut gate = Vec::with_capacity(b.len() / 2);
    for head in b.chunks_exact(2 * head_dim * rank) {
        let (left, right) = head.split_at(head_dim * rank);
        q.extend_from_slice(left);
        gate.extend_from_slice(right);
    }
    (q, gate)
}

fn token_slots(ids: &[i32], offsets: &[i32], tokens: i32) -> Result<Vec<i32>> {
    ensure!(
        offsets.len() == ids.len() + 1
            && offsets.first() == Some(&0)
            && offsets.last() == Some(&tokens)
            && offsets.windows(2).all(|p| p[0] <= p[1]),
        "invalid LoRA sequence offsets"
    );
    let mut slots = Vec::with_capacity(tokens as usize);
    for (&id, span) in ids.iter().zip(offsets.windows(2)) {
        slots.extend(std::iter::repeat_n(id, (span[1] - span[0]) as usize));
    }
    Ok(slots)
}

impl LoraPool {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        &mut self,
        sess: &Session,
        name: &str,
        path: &Path,
        tp: (usize, usize),
        dims: Geometry,
        gate_up_bytes: usize,
        stream: OnecatStream,
    ) -> Result<LoraAdapterSummary> {
        ensure!(
            !self.adapters.values().any(|a| a.info.name == name),
            "duplicate adapter"
        );
        let slot_id = (0..CAPACITY as i32)
            .find(|id| !self.adapters.contains_key(id))
            .ok_or_else(|| anyhow::anyhow!("LoRA capacity exhausted"))?;
        let loaded = load_peft_lora_dir_for_kv_heads(path, tp.0, tp.1, dims.kv_heads)?;
        let r = loaded.config.rank;
        let info = LoraAdapterSummary {
            name: name.into(),
            slot_id,
            rank: r,
            alpha: loaded.config.lora_alpha,
            path: path.display().to_string(),
        };
        let mut sites: BTreeMap<(usize, Site), Vec<HostPair>> = BTreeMap::new();
        for module in loaded.modules {
            let layer = module.layer_idx;
            let target = module.target;
            let attention = dims
                .attention
                .get(layer)
                .ok_or_else(|| anyhow::anyhow!("adapter layer {layer} outside model"))?;
            let gated_q = *attention == Some(true);
            let (expected_in, expected_out) = match target {
                Target::GateProj | Target::UpProj => (dims.hidden, dims.intermediate),
                Target::DownProj => (dims.intermediate, dims.hidden),
                _ if attention.is_none() => bail!("layer {layer} has no full attention"),
                Target::QProj => (dims.hidden, if gated_q { 2 * dims.q } else { dims.q }),
                Target::KProj | Target::VProj => (dims.hidden, dims.kv),
                Target::AttnGateProj if dims.attn_gate => (dims.hidden, dims.q),
                Target::AttnGateProj => bail!("layer {layer} has no attention gate of its own"),
                Target::OProj => (dims.q, dims.hidden),
            };
            ensure!(
                (module.in_features, module.out_features) == (expected_in, expected_out),
                "incompatible layer {layer} {} dimensions, expected {expected_in} -> {expected_out}, got {} -> {}",
                target.as_str(),
                module.in_features,
                module.out_features
            );
            let site = sites.entry((layer, Site::of(target))).or_default();
            let pair = |of_gate, a, b, output| HostPair {
                target,
                of_gate,
                a,
                b,
                input: expected_in,
                output,
            };
            let (a, b) = (module.lora_a_fp16, module.lora_b_fp16);
            if target == Target::QProj && gated_q {
                let (q, gate) = split_gated_b(&b, dims.head_dim, r);
                site.push(pair(false, a, q, dims.q));
                site.push(pair(true, Vec::new(), gate, dims.q));
            } else {
                site.push(pair(false, a, b, expected_out));
            }
        }
        let needs_gate_up = sites.keys().any(|(_, site)| *site == Site::Mlp);
        let mut weights = BTreeMap::new();
        for (key, parts) in sites {
            weights.insert(key, upload_site(sess, key.1, parts, r, stream)?);
        }
        let mid_bytes = |w: &SiteWeights| {
            let masked = w.seconds.iter().map(|s| s.rank.min(MASKED_RANK) * 4).max();
            (w.width * 2).max(masked.unwrap_or(0))
        };
        let row_bytes = weights.values().map(mid_bytes).max().unwrap_or(0);
        let adapter = Adapter {
            info: info.clone(),
            weights,
            spans: Vec::new(),
            no_rank_limit: upload(sess, &[i32::MAX], stream)?,
            scale: loaded.config.scale,
            d_scale: upload(sess, &[loaded.config.scale], stream)?,
            mask: sess.alloc_buffer(dims.max_tokens * 4)?,
            scratch: sess.alloc_buffer(dims.max_tokens * row_bytes)?,
        };
        let bytes = dims.max_tokens * dims.intermediate * 4;
        if needs_gate_up && gate_up_bytes < bytes && self.gate_up.is_none() {
            self.gate_up = Some(sess.alloc_buffer(bytes)?);
        }
        stream_sync(stream)?;
        self.adapters.insert(slot_id, adapter);
        Ok(info)
    }

    pub(crate) fn unload(&mut self, name: &str) -> bool {
        let Some(slot) = self
            .adapters
            .iter()
            .find(|(_, a)| a.info.name == name)
            .map(|(&i, _)| i)
        else {
            return false;
        };
        self.adapters.remove(&slot);
        self.active.retain(|id| *id != slot);
        if self.adapters.is_empty() {
            self.gate_up = None;
        }
        true
    }

    pub(crate) fn list(&self) -> Vec<LoraAdapterSummary> {
        self.adapters.values().map(|a| a.info.clone()).collect()
    }

    pub(crate) fn clear(&mut self) {
        self.active.clear();
        self.tokens = 0;
    }

    pub(crate) fn prepare(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        self.clear();
        if input.lora_adapter_ids.is_empty() {
            return Ok(());
        }
        ensure!(
            input.lora_adapter_ids.len() == input.num_seqs as usize,
            "invalid LoRA sequence count"
        );
        let slots = token_slots(
            &input.lora_adapter_ids,
            &input.query_start_loc,
            input.num_tokens,
        )?;
        self.tokens = slots.len();
        for &slot in &input.lora_adapter_ids {
            if slot == -1 || self.active.contains(&slot) {
                continue;
            }
            let a = self
                .adapters
                .get_mut(&slot)
                .ok_or_else(|| anyhow::anyhow!("invalid adapter slot {slot}"))?;
            a.spans = spans_of(&slots, slot);
            let mask: Vec<i32> = slots
                .iter()
                .map(|&v| if v == slot { 0 } else { -1 })
                .collect();
            a.mask.copy_from_host_slice(&mask, stream)?;
            self.active.push(slot);
        }
        Ok(())
    }

    pub(crate) fn layer(&self, idx: usize) -> LayerLora<'_> {
        if self.active.is_empty() {
            return LayerLora::default();
        }
        LayerLora {
            pool: Some(self),
            idx,
            tokens: self.tokens,
        }
    }
    pub(crate) fn gate_up<'a>(&'a self, fallback: &'a DeviceBuffer) -> &'a DeviceBuffer {
        self.gate_up.as_ref().unwrap_or(fallback)
    }
}

/// Rows `first` to `first + rows` of a buffer with rows of `width` numbers, `None` if it is shorter.
fn rows_at(buf: &DeviceBuffer, first: usize, rows: usize, width: usize) -> Option<DeviceMutPtr> {
    ((first + rows) * width * 2 <= buf.len())
        .then(|| DeviceMutPtr::from_buf_offset(buf, first * width * 2))
}

/// Projection hooks take a view of this step only. The default view never launches a kernel.
#[derive(Clone, Copy, Default)]
pub struct LayerLora<'a> {
    pool: Option<&'a LoraPool>,
    idx: usize,
    tokens: usize,
}
impl LayerLora<'_> {
    pub(crate) fn has(self, target: Target) -> bool {
        self.pool.is_some_and(|p| {
            let key = (self.idx, Site::of(target));
            p.active.iter().any(|id| {
                let site = p.adapters[id].weights.get(&key);
                site.is_some_and(|w| w.targets.contains(&target))
            })
        })
    }
    pub(crate) fn gate_up_active(self) -> bool {
        self.has(Target::GateProj) || self.has(Target::UpProj)
    }
    pub(crate) fn apply<'b>(
        self,
        sess: &Session,
        target: Target,
        input: &'b DeviceBuffer,
        output: &'b DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.add(sess, Site::of(target), input, |_| output, stream)
    }
    /// Adds what the site's matrices make of `input` to the rows that `output_of` names for them.
    fn add<'b>(
        self,
        sess: &Session,
        site: Site,
        input: &'b DeviceBuffer,
        output_of: impl Fn(&Second) -> &'b DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(pool) = self.pool else { return Ok(()) };
        for id in &pool.active {
            let a = &pool.adapters[id];
            let Some(w) = a.weights.get(&(self.idx, site)) else {
                continue;
            };
            let small = w.seconds.len() > 2 && self.tokens * w.seconds[0].rank < ROW_BY_ROW;
            let masked =
                (small || short_runs(&a.spans)) && w.seconds.iter().all(|s| s.rank <= MASKED_RANK);
            if masked {
                self.add_masked(a, w, input, &output_of, stream)?;
                continue;
            }
            for span in &a.spans {
                add_span(sess, a, w, span, input, &output_of, stream)?;
            }
        }
        Ok(())
    }
    /// All rows at once, of which a mask leaves out those of others.
    fn add_masked<'b>(
        self,
        a: &Adapter,
        w: &SiteWeights,
        input: &'b DeviceBuffer,
        output_of: &impl Fn(&Second) -> &'b DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        for s in &w.seconds {
            let input = rows_at(input, 0, self.tokens, w.input);
            let output = rows_at(output_of(s), 0, self.tokens, s.output);
            let (Some(input), Some(output)) = (input, output) else {
                bail!("LoRA activation buffer too small");
            };
            lora_bgmv_add_fp16(
                &OnecatLoraBgmvDesc {
                    input: input.as_const().as_ptr(),
                    output: output.as_mut_ptr(),
                    lora_a: DevicePtr::from_buf_offset(&w.a, s.column * w.input * 2).as_ptr(),
                    lora_b: s.b.as_ptr(),
                    adapter_scales: a.d_scale.as_ptr().cast(),
                    adapter_ranks: a.no_rank_limit.as_ptr().cast(),
                    token_adapters: a.mask.as_ptr().cast(),
                    scratch: a.scratch.as_mut_ptr(),
                    num_tokens: self.tokens as i32,
                    in_features: w.input as i32,
                    out_features: s.output as i32,
                    num_adapters: 1,
                    max_rank: s.rank as i32,
                },
                stream,
            )?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qkv<'b>(
        self,
        sess: &Session,
        hidden: &'b DeviceBuffer,
        q: &'b DeviceBuffer,
        gate: &'b DeviceBuffer,
        k: &'b DeviceBuffer,
        v: &'b DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let output_of = |s: &Second| match s.target {
            Target::KProj => k,
            Target::VProj => v,
            Target::QProj if !s.of_gate => q,
            _ => gate,
        };
        self.add(sess, Site::Attention, hidden, output_of, stream)
    }
    pub(crate) fn gate_up<'b>(
        self,
        sess: &Session,
        hidden: &'b DeviceBuffer,
        output: &'b DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let output_of = |_: &Second| output;
        self.add(sess, Site::Mlp, hidden, output_of, stream)
    }
}

/// The rows of `span` by plain products.
fn add_span<'b>(
    sess: &Session,
    a: &Adapter,
    w: &SiteWeights,
    span: &Range<usize>,
    input: &'b DeviceBuffer,
    output_of: &impl Fn(&Second) -> &'b DeviceBuffer,
    stream: OnecatStream,
) -> Result<()> {
    let count = span.len();
    let Some(x) = rows_at(input, span.start, count, w.input) else {
        bail!("LoRA activation buffer too small");
    };
    // The zeros pay from some hundred rows on.
    let width = if count <= 100 && w.ranks <= 64 {
        w.ranks.next_multiple_of(8)
    } else {
        w.width
    };
    ensure!(
        count * width * 2 <= a.scratch.len(),
        "LoRA pass of {count} rows is larger than the longest one"
    );
    gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a: x.as_const().as_ptr(),
            b: w.a.as_ptr(),
            bias: std::ptr::null(),
            c: a.scratch.as_mut_ptr(),
            m: count as i32,
            n: width as i32,
            k: w.input as i32,
            alpha: MID_SCALE,
            beta: 0.0,
            out_fp32: false,
            accumulate_fp32: true,
            row_invariant: false,
        },
        stream,
    )?;
    for s in &w.seconds {
        let Some(out) = rows_at(output_of(s), span.start, count, s.output) else {
            bail!("LoRA activation buffer too small");
        };
        gemm_fp16_strided_batched(
            sess,
            &OnecatGemmFp16StridedBatchedDesc {
                a: DevicePtr::from_buf_offset(&a.scratch, s.column * 2).as_ptr(),
                b: s.b.as_ptr(),
                c: out.as_mut_ptr(),
                stride_a: 0,
                stride_b: 0,
                stride_c: 0,
                m: count as i32,
                n: s.output as i32,
                k: s.rank as i32,
                lda: width as i32,
                ldb: s.rank as i32,
                ldc: s.output as i32,
                batch_count: 1,
                alpha: a.scale / MID_SCALE,
                beta: 1.0,
            },
            stream,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_prefill_decode_expands_slots_by_token() {
        assert_eq!(
            token_slots(&[0, -1, 3, 0], &[0, 3, 4, 6, 7], 7).unwrap(),
            [0, 0, 0, -1, 3, 3, 0]
        );
        for offsets in [&[1, 2, 3][..], &[0, 2, 1], &[0, 2, 4], &[0, 3], &[0, -1, 3]] {
            assert!(token_slots(&[0, 1], offsets, 3).is_err());
        }
    }

    #[test]
    fn rows_of_an_adapter_follow_each_other_or_not() {
        let slots = [2, 2, -1, 2, 5, 5];
        assert_eq!(spans_of(&slots, 2), vec![0..2, 3..4]);
        assert_eq!(spans_of(&slots, 5), vec![4..6]);
        assert!(spans_of(&slots, 7).is_empty());
        assert!(short_runs(&spans_of(&slots, 2)) && !short_runs(&spans_of(&slots, 5)));
        assert!(!short_runs(&[0..1000, 1100..1108]));
    }
    #[test]
    fn first_products_are_as_wide_as_their_kernels_like() {
        assert_eq!(width_of(64, 6656), 128);
        assert_eq!(width_of(32, 4992), 32);
        assert_eq!(width_of(12, 1024), 16);
        assert_eq!(width_of(4 * 64, 6656), 256);
    }
    #[test]
    fn gate_and_up_have_columns_of_their_own() {
        let part = |target, b: &[u16]| HostPair {
            target,
            of_gate: false,
            a: Vec::new(),
            b: b.to_vec(),
            input: 4,
            output: 2,
        };
        let gate = part(Target::GateProj, &[1, 2, 3, 4]);
        let up = part(Target::UpProj, &[5, 6, 7, 8]);
        #[rustfmt::skip]
        let both = [
            1, 2, 0, 0,
            3, 4, 0, 0,
            0, 0, 5, 6,
            0, 0, 7, 8,
        ];
        assert_eq!(stack_gate_up(&[gate, up], 2), both);
        let up = part(Target::UpProj, &[5, 6, 7, 8]);
        assert_eq!(stack_gate_up(&[up], 2), [0, 0, 0, 0, 5, 6, 7, 8]);
    }
    #[test]
    fn split_interleaved_query_and_gate_by_head() {
        let rows: Vec<u16> = (0..16).collect();
        let (q, g) = split_gated_b(&rows, 2, 2);
        assert_eq!(q, [0, 1, 2, 3, 8, 9, 10, 11]);
        assert_eq!(g, [4, 5, 6, 7, 12, 13, 14, 15]);
    }
}
