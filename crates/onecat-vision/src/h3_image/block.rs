// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use onecat_ops::dense_vision::{DenseAttention, Segment, SegmentNextNorm, SegmentReduce};
use onecat_ops::{Event, Stream, stream_wait_event};

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Text,
    Refine,
    Image(usize),
    Decode,
}
impl Stage {
    fn geometry(self) -> (usize, usize, usize, usize, usize) {
        // hidden, query heads, key/value heads, head width, MLP width
        match self {
            Self::Text => (5120, 64, 8, 128, 25600),
            Self::Refine => (5376, 56, 56, 128, 14336),
            Self::Image(world) => (5376, 56 / world, 56 / world, 128, 14336 / world),
            Self::Decode => (1024, 16, 16, 64, 4096),
        }
    }
}

struct DequantPipe {
    stream: Stream,
    ready: [Event; 2],
    done: [Event; 2],
}

pub(super) struct Work {
    pub x: Buffer,
    pub tmp: Buffer,
    wide: Buffer,
    packed: Buffer,
    attention: Buffer,
    scores: Buffer,
    pub scratch: Buffer,
    scratch_alt: Buffer,
    dequant: Option<DequantPipe>,
    pub batch: usize,
    pub seq: usize,
    pub prefix: usize,
    pub rope: Option<(Buffer, usize)>,
    stage: Stage,
}
impl Work {
    pub fn active_bytes(&self) -> usize {
        self.batch * self.seq * self.stage.geometry().0 * 2
    }
    pub fn zero_pad_tail(&self, s: &Session) -> Result<()> {
        if !matches!(self.stage, Stage::Image(_)) {
            return Ok(());
        }
        let (h, a, _, d, f) = self.stage.geometry();
        let rows = self.batch * self.seq;
        let m_pad = rows.next_multiple_of(8);
        if m_pad == rows {
            return Ok(());
        }
        let tail = m_pad - rows;
        let cu = s.compute_stream();
        mem::memset_async(
            Mut::from_buf_offset(&self.tmp, rows * h * 2),
            0,
            tail * h * 2,
            cu,
        )?;
        let att_cols = f.max(a * d);
        mem::memset_async(
            Mut::from_buf_offset(&self.attention, rows * att_cols * 2),
            0,
            tail * att_cols * 2,
            cu,
        )?;
        Ok(())
    }
    pub fn new(
        s: &Session,
        stage: Stage,
        batch: usize,
        seq: usize,
        prefix: usize,
        compact: bool,
        angles: &[f32],
    ) -> Result<Self> {
        let (h, a, kv, d, f) = stage.geometry();
        let m = batch * seq;
        let m_pad = if matches!(stage, Stage::Image(_)) {
            m.next_multiple_of(8)
        } else {
            m
        };
        let alloc = |n| s.alloc_buffer(2 * n);
        let rope = if angles.is_empty() {
            None
        } else {
            ensure!(
                angles.len().is_multiple_of(2 * seq),
                "invalid rotation shape"
            );
            Some((upload(s, angles)?, angles.len() / 2 / seq))
        };
        let scratch_elems = if compact {
            h * (2 * f).max((a + 2 * kv) * d)
        } else {
            0
        };
        let dequant = if compact {
            Some(DequantPipe {
                stream: Stream::new(s, false)?,
                ready: [Event::new(s, false)?, Event::new(s, false)?],
                done: [Event::new(s, false)?, Event::new(s, false)?],
            })
        } else {
            None
        };
        let work = Self {
            x: alloc(m_pad * h)?,
            tmp: alloc(m_pad * h)?,
            wide: alloc(m_pad * (2 * f).max((a + 2 * kv) * d))?,
            packed: alloc(m * 3 * a * d)?,
            attention: alloc(m_pad * f.max(a * d))?,
            // FlashAttention-2 runs zero-materialization on aligned device buffers.
            scores: alloc(0)?,
            scratch: alloc(scratch_elems)?,
            scratch_alt: alloc(scratch_elems)?,
            dequant,
            batch,
            seq,
            prefix,
            rope,
            stage,
        };
        work.zero_pad_tail(s)?;
        Ok(work)
    }
}

enum Scale {
    Unit,
    Fixed(Buffer, Buffer),
    Time(Vec<Buffer>),
}
pub(super) struct Block {
    n1: Buffer,
    n2: Buffer,
    norms: Option<(Buffer, Buffer)>,
    qkv: Linear,
    out: Linear,
    up: Linear,
    down: Linear,
    scale: Scale,
}
impl Block {
    pub fn load(l: &Loader<'_>, stage: Stage, i: usize, times: &[[f32; 8]]) -> Result<Self> {
        let (h, heads, kv, d, f) = stage.geometry();
        let a = heads * d;
        let base = match stage {
            Stage::Text => format!("model.layers.{i}"),
            Stage::Refine => format!("token_refiner.blocks.{i}"),
            Stage::Image(_) => format!("blocks.{i}"),
            Stage::Decode => format!("decoder.transformer_blocks.{i}"),
        };
        let get = |key: &str, n| l.halves(&format!("{base}.{key}"), &[n]);
        let linear = |key: &str, k, n| {
            l.dense(
                &format!("{base}.{key}"),
                k,
                n,
                matches!(stage, Stage::Decode),
            )
        };
        let (n1, n2, attn) = if matches!(stage, Stage::Text) {
            (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn",
            )
        } else {
            ("norm1.weight", "norm2.weight", "attn")
        };
        let norms = if matches!(stage, Stage::Decode) {
            None
        } else {
            Some((
                get(&format!("{attn}.q_norm.weight"), d)?,
                get(&format!("{attn}.k_norm.weight"), d)?,
            ))
        };
        let (qkv, mut out, up, mut down, scale) = match stage {
            Stage::Text => (
                l.quant(
                    &base,
                    h,
                    &[
                        ("self_attn.q_proj", a),
                        ("self_attn.k_proj", kv * d),
                        ("self_attn.v_proj", kv * d),
                    ],
                )?,
                l.quant(&base, a, &[("self_attn.o_proj", h)])?,
                l.quant(&base, h, &[("mlp.gate_proj", f), ("mlp.up_proj", f)])?,
                l.quant(&base, f, &[("mlp.down_proj", h)])?,
                Scale::Unit,
            ),
            Stage::Refine => (
                linear("attn.qkv_proj", h, a * 3)?,
                linear("attn.out_proj", a, h)?,
                linear("mlp.fc1", h, f * 2)?,
                linear("mlp.fc2", f, h)?,
                Scale::Unit,
            ),
            Stage::Image(world) => (
                l.partitioned(&base, h, &[("attn.qkv_proj", a * 3 * world)], 3, world)?,
                l.partitioned(&base, a * world, &[("attn.out_proj", h)], 0, world)?,
                l.partitioned(&base, h, &[("mlp.fc1", f * 2 * world)], 2, world)?,
                l.partitioned(&base, f * world, &[("mlp.fc2", h)], 0, world)?,
                Scale::Time(modulation(l, &base, times, 18)?),
            ),
            Stage::Decode => (
                linear("attn.to_qkv", h, a * 3)?,
                linear("attn.to_out", a, h)?,
                linear("ff.w1", h, f * 2)?,
                linear("ff.w2", f, h)?,
                Scale::Fixed(get("scale1", h)?, get("scale2", h)?),
            ),
        };
        if matches!(stage, Stage::Refine | Stage::Image(_)) {
            out.alpha = REF_SCALE;
            down.alpha = if matches!(stage, Stage::Image(_)) {
                REF_SCALE / VALUE_SCALE
            } else {
                REF_SCALE
            };
        }
        Ok(Self {
            n1: get(n1, h)?,
            n2: get(n2, h)?,
            norms,
            qkv,
            out,
            up,
            down,
            scale,
        })
    }

    fn time_coeff(&self, step: usize) -> Result<Option<&Buffer>> {
        match &self.scale {
            Scale::Time(v) => Ok(Some(v.get(step).context("invalid PDD step")?)),
            _ => Ok(None),
        }
    }

    /// Executes a contiguous stack of transformer blocks with:
    /// 1) Fused inter-layer AllReduce + gated segment residual add + modulated RMSNorm
    ///    (1-kernel NVLink SP when NVLink P2P is available; seamless PCIe/NCCL/single-GPU fallback).
    /// 2) Double-buffered async stream dequantization when packed weights are active.
    /// 3) Multiple-of-8 GEMM row padding on DiT (`Stage::Image`) for peak Volta Tensor Core MFU.
    pub fn run_layers(
        layers: &[Self],
        s: &Session,
        w: &Work,
        step: usize,
        comm: Option<&onecat_ops::Comm>,
    ) -> Result<()> {
        let Some(first) = layers.first() else {
            return Ok(());
        };
        let (width, heads, kv, dim, f) = w.stage.geometry();
        let rows = w.batch * w.seq;
        let m_gemm = if matches!(w.stage, Stage::Image(_)) {
            rows.next_multiple_of(8)
        } else {
            rows
        };
        let causal = matches!(w.stage, Stage::Text);
        let eps = if causal { 1e-6 } else { 1e-5 };
        let norm_eps = if matches!(w.stage, Stage::Refine | Stage::Image(_)) {
            REF_EPS
        } else {
            eps
        };
        let sp_residual = comm.is_some();
        let base_seg = Segment {
            rows,
            width,
            prefix: w.prefix,
            coefficients: None,
        };
        let first_coeff = first.time_coeff(step)?;
        let init_seg = Segment {
            coefficients: first_coeff.map(|c| (c, 0)),
            ..base_seg
        };
        init_seg.norm(s, &w.x, &first.n1, &w.tmp, norm_eps)?;

        let use_pipe = w.dequant.is_some() && first.qkv.is_packed();
        if let Some(pipe) = w.dequant.as_ref().filter(|_| use_pipe) {
            pipe.done[0].record(s.compute_stream())?;
            pipe.done[1].record(s.compute_stream())?;
            stream_wait_event(pipe.stream.raw(), &pipe.done[0])?;
            first.qkv.unpack_into(s, &w.scratch, pipe.stream.raw())?;
            pipe.ready[0].record(pipe.stream.raw())?;
        }

        let prefetch = |linear: &Linear, slot: usize| -> Result<()> {
            if let Some(pipe) = w.dequant.as_ref().filter(|_| use_pipe) {
                let dst = if slot == 0 {
                    &w.scratch
                } else {
                    &w.scratch_alt
                };
                stream_wait_event(pipe.stream.raw(), &pipe.done[slot])?;
                linear.unpack_into(s, dst, pipe.stream.raw())?;
                pipe.ready[slot].record(pipe.stream.raw())?;
            }
            Ok(())
        };
        let run_gemm = |linear: &Linear, x: &Buffer, out: &Buffer, slot: usize| -> Result<()> {
            if let Some(pipe) = w.dequant.as_ref().filter(|_| use_pipe) {
                let wt = if slot == 0 {
                    &w.scratch
                } else {
                    &w.scratch_alt
                };
                stream_wait_event(s.compute_stream(), &pipe.ready[slot])?;
                linear.gemm(s, x, wt, out, m_gemm)?;
                pipe.done[slot].record(s.compute_stream())?;
                Ok(())
            } else {
                linear.run(s, x, out, m_gemm, &w.scratch)
            }
        };

        for (i, layer) in layers.iter().enumerate() {
            let coeff = layer.time_coeff(step)?;
            // 1. QKV GEMM (slot 0) overlapped with async prefetch of `out` (slot 1)
            prefetch(&layer.out, 1)?;
            run_gemm(&layer.qkv, &w.tmp, &w.wide, 0)?;

            // 2. FlashAttention-2 overlapped with async prefetch of `up` (slot 0)
            prefetch(&layer.up, 0)?;
            DenseAttention {
                batch: w.batch,
                seq: w.seq,
                heads,
                kv,
                dim,
                eps,
                causal,
                interleaved: matches!(w.stage, Stage::Decode),
                norms: layer.norms.as_ref().map(|(q, k)| (q, k)),
                rope: w.rope.as_ref().map(|(r, n)| (r, *n)),
            }
            .forward(s, &w.wide, &w.packed, &w.scores, &w.attention)?;

            // 3. Out GEMM (slot 1) + fused Comm/Add/Norm(n2) overlapped with `down` prefetch
            let x_out = layer.out.smooth_input(s, &w.attention, &w.wide, rows)?;
            run_gemm(&layer.out, x_out, &w.tmp, 1)?;
            prefetch(&layer.down, 1)?;

            let gate1 = match &layer.scale {
                Scale::Fixed(g, _) => Some((g, 0)),
                _ => coeff.map(|c| (c, 2)),
            };
            base_seg.reduce_add_norm(
                s,
                &w.tmp,
                &w.x,
                SegmentReduce {
                    comm,
                    gate: gate1,
                    next_norm: Some(SegmentNextNorm {
                        gamma: &layer.n2,
                        modulation: coeff.map(|c| (c, 3)),
                        eps: norm_eps,
                    }),
                    sp_residual,
                },
            )?;

            // 4. FFN Up GEMM (slot 0) + SwiGLU overlapped with next layer's `qkv` prefetch
            run_gemm(&layer.up, &w.tmp, &w.wide, 0)?;
            if let Some(next) = layers.get(i + 1) {
                prefetch(&next.qkv, 0)?;
            }
            onecat_ops::norm_hc::silu_and_mul_fp16(
                Ptr::from_buf(&w.wide),
                Mut::from_buf(&w.attention),
                rows as i32,
                f as i32,
                0.,
                s.compute_stream(),
            )?;

            // 5. FFN Down GEMM (slot 1) + fused Comm/Add + next layer's Norm(n1) (or finalize)
            let x_down = layer.down.smooth_input(s, &w.attention, &w.wide, rows)?;
            run_gemm(&layer.down, x_down, &w.tmp, 1)?;
            let gate2 = match &layer.scale {
                Scale::Fixed(_, g) => Some((g, 0)),
                _ => coeff.map(|c| (c, 5)),
            };
            let next_norm = if let Some(next) = layers.get(i + 1) {
                let next_coeff = next.time_coeff(step)?;
                Some(SegmentNextNorm {
                    gamma: &next.n1,
                    modulation: next_coeff.map(|c| (c, 0)),
                    eps: norm_eps,
                })
            } else {
                None
            };
            base_seg.reduce_add_norm(
                s,
                &w.tmp,
                &w.x,
                SegmentReduce {
                    comm,
                    gate: gate2,
                    next_norm,
                    sp_residual,
                },
            )?;
        }
        Ok(())
    }
}

// The checkpoint stores a rank-eight approximation to the time embedding.
// Evaluate once in FP32, retain only the image and text modalities.
pub(super) fn modulation(
    l: &Loader<'_>,
    base: &str,
    times: &[[f32; 8]],
    vectors: usize,
) -> Result<Vec<Buffer>> {
    let n = vectors * H;
    let key = format!("{base}.adaln_proj.linear");
    let w = l.floats(&format!("{key}.weight"), &[n, 8])?;
    let b = l.floats(&format!("{key}.bias"), &[n])?;
    times
        .iter()
        .map(|t| {
            let a: Vec<_> = w
                .chunks_exact(8)
                .zip(&b)
                .take(n.min(12 * H))
                .map(|(row, bias)| {
                    f32_to_f16(
                        row.iter()
                            .zip(t)
                            .fold(*bias, |sum, (v, x)| v.mul_add(*x, sum)),
                    )
                })
                .collect();
            upload(l.s, &a)
        })
        .collect()
}
