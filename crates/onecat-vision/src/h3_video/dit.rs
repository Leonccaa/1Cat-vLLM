// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3 Ref2VA Transformer blocks, multi-GPU TP2/TP4 & PP2/PP4 execution,
//! indexed multi-modality AdaLN modulation, chunked MLP for 15s/768p VRAM safety,
//! and Qwen3-VL DeepStack injection.

use super::layout::interp_time_code;
use super::weights::{Linear, Loader, REF_EPS, REF_SCALE, VALUE_SCALE, upload};
use anyhow::{Result, ensure};
use onecat_ops::av_vae::ScatterRows;
use onecat_ops::dense_vision::{
    DenseAttention, IndexedSegmentNorm, SegmentNextNorm, SegmentReduce, indexed_reduce_add_norm,
};
use onecat_ops::{
    Comm, DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, Event, Session, Stream,
    mem, stream_wait_event,
};
use onecat_weights::f32_to_f16;

pub const H_DIT: usize = 5376;
pub const H_TEXT: usize = 5120;
const MLP_CHUNK_TOKENS: usize = 8192;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Text,
    Refine,
    Video(usize),
    VaeDecode,
    SolVae(usize),
}

impl Stage {
    pub fn geometry(self) -> (usize, usize, usize, usize, usize) {
        // (hidden, query_heads, kv_heads, head_dim, mlp_width)
        match self {
            Self::Text => (H_TEXT, 64, 8, 128, 25600),
            Self::Refine => (H_DIT, 56, 56, 128, 14336),
            Self::Video(world) => (H_DIT, 56 / world, 56 / world, 128, 14336 / world),
            Self::VaeDecode => (2048, 32, 32, 64, 8192),
            Self::SolVae(world) => (2048, 32 / world, 32 / world, 64, 8192 / world),
        }
    }
}

struct DequantPipe {
    stream: Stream,
    ready: [Event; 2],
    done: [Event; 2],
}

/// Host-side pruned rank-8 AdaLN projection (`[18 * H, 8]` + `[18 * H]` bias).
/// Evaluated on CPU for each step's `K <= 8` `(t, modality)` slots in < 60 us per layer.
pub struct AdalnTable {
    weight: Vec<f32>,
    bias: Vec<f32>,
    hidden: usize,
    vectors: usize,
}

impl AdalnTable {
    pub fn load(l: &Loader<'_>, base: &str, hidden: usize, vectors: usize) -> Result<Self> {
        let key = format!("{base}.adaln_proj.linear");
        let n = vectors * hidden;
        let weight = l.floats(&format!("{key}.weight"), &[n, 8])?;
        let bias = l.floats(&format!("{key}.bias"), &[n])?;
        Ok(Self {
            weight,
            bias,
            hidden,
            vectors,
        })
    }

    /// Evaluates `[slots.len(), 6, hidden]` FP16 for a DiT block (`vectors == 18`, 3 modalities).
    pub fn eval_block_slots(&self, table: &[f32], slots: &[(f32, usize)]) -> Vec<u16> {
        let h = self.hidden;
        let mut out = Vec::with_capacity(slots.len() * 6 * h);
        for &(t, tag) in slots {
            let code = interp_time_code(table, t);
            // ComfyUI AdalnProj: [3, 6 * H] -> 6 tensors of [3, H], chunked by expand=6!
            // Layout in checkpoint: [modalities=3, expand=6, hidden] -> row = (tag * 6 + vec) * h
            // Verify: `x.view(M * 3, 6 * H).chunk(6, dim=-1)` => for slot `tag`, vector `v` is at
            // `tag * (6 * H) + v * H`!
            let base = tag * 6 * h;
            for j in 0..(6 * h) {
                let row_idx = base + j;
                let w = &self.weight[row_idx * 8..row_idx * 8 + 8];
                let sum = w
                    .iter()
                    .zip(&code)
                    .fold(self.bias[row_idx], |acc, (&a, &b)| a.mul_add(b, acc));
                out.push(f32_to_f16(sum));
            }
        }
        out
    }

    /// Evaluates `[2, hidden]` FP16 for `final_layer` (`vectors == 2`, 1 modality).
    pub fn eval_final(&self, table: &[f32], t: f32) -> Vec<u16> {
        let n = self.vectors * self.hidden;
        let code = interp_time_code(table, t);
        let mut out = Vec::with_capacity(n);
        for row_idx in 0..n {
            let w = &self.weight[row_idx * 8..row_idx * 8 + 8];
            let sum = w
                .iter()
                .zip(&code)
                .fold(self.bias[row_idx], |acc, (&a, &b)| a.mul_add(b, acc));
            out.push(f32_to_f16(sum));
        }
        out
    }
}

pub enum Scale {
    Unit,
    Fixed(Buffer, Buffer),
    Adaln(AdalnTable),
}

pub struct Work {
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
    pub rope: Option<(Buffer, usize)>,
    pub stage: Stage,
}

impl Work {
    pub fn active_bytes(&self) -> usize {
        self.batch * self.seq * self.stage.geometry().0 * 2
    }

    pub fn zero_pad_tail(&self, s: &Session) -> Result<()> {
        if !matches!(self.stage, Stage::Video(_)) {
            return Ok(());
        }
        let (h, a, _, d, _) = self.stage.geometry();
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
        let att_cols = a * d;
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
        compact: bool,
        angles: &[f32],
    ) -> Result<Self> {
        let (h, a, kv, d, f) = stage.geometry();
        let m = batch * seq;
        let m_pad = if matches!(stage, Stage::Video(_)) {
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
        // With chunked MLP (MLP_CHUNK_TOKENS), `wide` only needs max(QKV, chunked 2*f)
        // and `attention` only needs max(attn_out [m_pad, a*d], chunked [chunk, f]).
        let mlp_chunk = m_pad.min(MLP_CHUNK_TOKENS);
        let wide_elems = (m_pad * (a + 2 * kv) * d).max(mlp_chunk * 2 * f);
        let attn_elems = (m_pad * a * d).max(mlp_chunk * f);
        let work = Self {
            x: alloc(m_pad * h)?,
            tmp: alloc(m_pad * h)?,
            wide: alloc(wide_elems)?,
            packed: alloc(m * 3 * a * d)?,
            attention: alloc(attn_elems)?,
            scores: alloc(0)?,
            scratch: alloc(scratch_elems)?,
            scratch_alt: alloc(scratch_elems)?,
            dequant,
            batch,
            seq,
            rope,
            stage,
        };
        work.zero_pad_tail(s)?;
        Ok(work)
    }
}

pub struct DeepStackInput<'a> {
    pub positions: &'a Buffer,
    pub num_vis_tokens: usize,
    pub layers: &'a [Buffer],
}

#[derive(Default)]
pub struct LayerRunCtx<'a> {
    pub step_mods: Option<&'a [Buffer]>,
    pub row_slots: Option<&'a Buffer>,
    pub comm: Option<&'a Comm>,
    pub layer_offset: usize,
    pub deepstack: Option<&'a DeepStackInput<'a>>,
}

pub struct Block {
    pub n1: Buffer,
    pub n2: Buffer,
    pub norms: Option<(Buffer, Buffer)>,
    pub qkv: Linear,
    pub out: Linear,
    pub up: Linear,
    pub down: Linear,
    pub scale: Scale,
}

impl Block {
    pub fn load(l: &Loader<'_>, stage: Stage, i: usize, vae_prefix: &str) -> Result<Self> {
        let (h, heads, kv, d, f) = stage.geometry();
        let a = heads * d;
        let base = match stage {
            Stage::Text => format!("model.layers.{i}"),
            Stage::Refine => format!("token_refiner.blocks.{i}"),
            Stage::Video(_) => format!("blocks.{i}"),
            Stage::VaeDecode | Stage::SolVae(_) => format!("{vae_prefix}.{i}"),
        };
        let get = |key: &str, n| l.halves(&format!("{base}.{key}"), &[n]);
        let linear = |key: &str, k, n| {
            l.dense(
                &format!("{base}.{key}"),
                k,
                n,
                matches!(stage, Stage::VaeDecode | Stage::SolVae(_)),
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
        let norms = if matches!(stage, Stage::VaeDecode | Stage::SolVae(_)) {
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
            Stage::Video(world) => (
                l.partitioned(&base, h, &[("attn.qkv_proj", a * 3 * world)], 3, world)?,
                l.partitioned(&base, a * world, &[("attn.out_proj", h)], 0, world)?,
                l.partitioned(&base, h, &[("mlp.fc1", f * 2 * world)], 2, world)?,
                l.partitioned(&base, f * world, &[("mlp.fc2", h)], 0, world)?,
                Scale::Adaln(AdalnTable::load(l, &base, h, 18)?),
            ),
            Stage::VaeDecode => (
                linear("attn.to_qkv", h, a * 3)?,
                linear("attn.to_out", a, h)?,
                linear("ff.w1", h, f * 2)?,
                linear("ff.w2", f, h)?,
                Scale::Fixed(get("scale1", h)?, get("scale2", h)?),
            ),
            Stage::SolVae(world) => (
                l.dense_sharded(
                    &format!("{base}.attn.to_qkv"),
                    h,
                    a * 3 * world,
                    true,
                    1,
                    world,
                )?,
                l.dense_sharded(&format!("{base}.attn.to_out"), a * world, h, true, 0, world)?,
                l.dense_sharded(&format!("{base}.ff.w1"), h, f * 2 * world, true, 2, world)?,
                l.dense_sharded(&format!("{base}.ff.w2"), f * world, h, true, 0, world)?,
                Scale::Fixed(get("scale1", h)?, get("scale2", h)?),
            ),
        };
        if matches!(stage, Stage::Refine | Stage::Video(_)) {
            out.alpha = REF_SCALE;
            down.alpha = if matches!(stage, Stage::Video(_)) {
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

    /// Runs a contiguous stack of transformer blocks with:
    /// - Arbitrary per-row indexed AdaLN modulation (`row_slots` + `step_mods`)
    /// - 1-kernel NVLink/PCIe fused AllReduce + Gated Residual Add + Modulated RMSNorm
    /// - Double-buffered async stream dequantization + fused LoRA when `compact == true`
    /// - Sequence-chunked MLP (`MLP_CHUNK_TOKENS = 8192`) for 15s / 768p VRAM safety
    /// - Optional Qwen3-VL DeepStack visual injection at LM layers 0, 1, 2
    pub fn run_layers(layers: &[Self], s: &Session, w: &Work, ctx: &LayerRunCtx<'_>) -> Result<()> {
        let LayerRunCtx {
            step_mods,
            row_slots,
            comm,
            layer_offset,
            deepstack,
        } = *ctx;
        let Some(first) = layers.first() else {
            return Ok(());
        };
        let (width, heads, kv, dim, f) = w.stage.geometry();
        let rows = w.batch * w.seq;
        let is_video = matches!(w.stage, Stage::Video(_));
        let m_gemm = if is_video {
            rows.next_multiple_of(8)
        } else {
            rows
        };
        let causal = matches!(w.stage, Stage::Text);
        let eps = if causal { 1e-6 } else { 1e-5 };
        let norm_eps = if matches!(w.stage, Stage::Refine | Stage::Video(_)) {
            REF_EPS
        } else {
            eps
        };
        let sp_residual = comm.is_some();

        let mod_at = |idx: usize| -> Option<&Buffer> { step_mods.and_then(|v| v.get(idx)) };
        IndexedSegmentNorm {
            rows,
            width,
            slot_stride_vecs: 6,
            eps: norm_eps,
            modulation: mod_at(0).map(|c| (c, 0)),
            row_slots,
        }
        .run(s, &w.x, &first.n1, &w.tmp)?;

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

        let wait_slot = |slot: usize| -> Result<&Buffer> {
            if let Some(pipe) = w.dequant.as_ref().filter(|_| use_pipe) {
                stream_wait_event(s.compute_stream(), &pipe.ready[slot])?;
                Ok(if slot == 0 {
                    &w.scratch
                } else {
                    &w.scratch_alt
                })
            } else {
                Ok(&w.scratch)
            }
        };

        let finish_slot = |slot: usize| -> Result<()> {
            if let Some(pipe) = w.dequant.as_ref().filter(|_| use_pipe) {
                pipe.done[slot].record(s.compute_stream())?;
            }
            Ok(())
        };

        let run_gemm = |linear: &Linear, x: &Buffer, out: &Buffer, slot: usize| -> Result<()> {
            if use_pipe {
                let wt = wait_slot(slot)?;
                linear.gemm(s, x, wt, out, m_gemm)?;
                finish_slot(slot)
            } else {
                linear.run(s, x, out, m_gemm, &w.scratch)
            }
        };

        for (i, layer) in layers.iter().enumerate() {
            let coeff = mod_at(i);
            // 1. QKV GEMM
            prefetch(&layer.out, 1)?;
            run_gemm(&layer.qkv, &w.tmp, &w.wide, 0)?;

            // 2. HMMA884 FlashAttention-2
            prefetch(&layer.up, 0)?;
            DenseAttention {
                batch: w.batch,
                seq: w.seq,
                heads,
                kv,
                dim,
                eps,
                causal,
                interleaved: matches!(w.stage, Stage::VaeDecode),
                norms: layer.norms.as_ref().map(|(q, k)| (q, k)),
                rope: w.rope.as_ref().map(|(r, n)| (r, *n)),
            }
            .forward(s, &w.wide, &w.packed, &w.scores, &w.attention)?;

            // 3. Out GEMM + fused Comm/Add/Norm(n2)
            run_gemm(&layer.out, &w.attention, &w.tmp, 1)?;
            prefetch(&layer.down, 1)?;

            let gate1 = match &layer.scale {
                Scale::Fixed(g, _) => Some((g, 0)),
                _ => coeff.map(|c| (c, 2)),
            };
            indexed_reduce_add_norm(
                s,
                &w.tmp,
                &w.x,
                row_slots,
                rows,
                width,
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

            // 4. Chunked MLP (fc1 -> SwiGLU -> fc2) to keep peak VRAM O(1) on 15s / 768p
            let up_wt = if use_pipe {
                wait_slot(0)?
            } else if layer.up.is_packed() {
                layer.up.unpack_into(s, &w.scratch, s.compute_stream())?;
                &w.scratch
            } else {
                &layer.up.weight
            };
            let down_wt = if use_pipe {
                wait_slot(1)?
            } else if layer.down.is_packed() {
                layer
                    .down
                    .unpack_into(s, &w.scratch_alt, s.compute_stream())?;
                &w.scratch_alt
            } else {
                &layer.down.weight
            };

            let mut row_off = 0usize;
            while row_off < rows {
                let chunk_rows = (rows - row_off).min(MLP_CHUNK_TOKENS);
                let chunk_m = if is_video {
                    chunk_rows.next_multiple_of(8)
                } else {
                    chunk_rows
                };
                layer.up.gemm_offset(
                    s,
                    (&w.tmp, row_off * width * 2),
                    up_wt,
                    (&w.wide, 0),
                    chunk_m,
                    0.0,
                )?;
                onecat_ops::norm_hc::silu_and_mul_fp16(
                    Ptr::from_buf(&w.wide),
                    Mut::from_buf(&w.attention),
                    chunk_rows as i32,
                    f as i32,
                    0.0,
                    s.compute_stream(),
                )?;
                if chunk_m > chunk_rows {
                    mem::memset_async(
                        Mut::from_buf_offset(&w.attention, chunk_rows * f * 2),
                        0,
                        (chunk_m - chunk_rows) * f * 2,
                        s.compute_stream(),
                    )?;
                }
                layer.down.gemm_offset(
                    s,
                    (&w.attention, 0),
                    down_wt,
                    (&w.tmp, row_off * width * 2),
                    chunk_m,
                    0.0,
                )?;
                row_off += chunk_rows;
            }
            finish_slot(0)?;
            finish_slot(1)?;
            if let Some(next) = layers.get(i + 1) {
                prefetch(&next.qkv, 0)?;
            }

            // 5. Fused Comm/Add + next layer Norm(n1) (or finalize)
            let gate2 = match &layer.scale {
                Scale::Fixed(_, g) => Some((g, 0)),
                _ => coeff.map(|c| (c, 5)),
            };
            let global_idx = layer_offset + i;
            let has_ds_here =
                deepstack.is_some_and(|ds| global_idx < ds.layers.len() && ds.num_vis_tokens > 0);
            let next_norm = if has_ds_here {
                None
            } else {
                layers.get(i + 1).map(|next| SegmentNextNorm {
                    gamma: &next.n1,
                    modulation: mod_at(i + 1).map(|c| (c, 0)),
                    eps: norm_eps,
                })
            };
            indexed_reduce_add_norm(
                s,
                &w.tmp,
                &w.x,
                row_slots,
                rows,
                width,
                SegmentReduce {
                    comm,
                    gate: gate2,
                    next_norm,
                    sp_residual,
                },
            )?;

            // Qwen3-VL DeepStack injection after LM layers 0, 1, 2
            if has_ds_here && let Some(ds) = deepstack {
                ScatterRows {
                    num_rows: ds.num_vis_tokens,
                    dst_rows: rows,
                    hidden_size: width,
                    accumulate: true,
                }
                .run(s, &ds.layers[global_idx], ds.positions, &w.x)?;
                if let Some(next) = layers.get(i + 1) {
                    IndexedSegmentNorm {
                        rows,
                        width,
                        slot_stride_vecs: 6,
                        eps: norm_eps,
                        modulation: None,
                        row_slots: None,
                    }
                    .run(s, &w.x, &next.n1, &w.tmp)?;
                }
            }
        }
        Ok(())
    }
}
