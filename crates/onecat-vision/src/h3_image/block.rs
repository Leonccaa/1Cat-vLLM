// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use onecat_ops::dense_vision::{DenseAttention, Segment};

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

pub(super) struct Work {
    pub x: Buffer,
    pub tmp: Buffer,
    wide: Buffer,
    packed: Buffer,
    attention: Buffer,
    scores: Buffer,
    pub scratch: Buffer,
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
        let physical = if matches!(stage, Stage::Image(_)) {
            seq.next_multiple_of(8)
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
        Ok(Self {
            x: alloc(m * h)?,
            tmp: alloc(m * h)?,
            wide: alloc(m * (2 * f).max((a + 2 * kv) * d))?,
            packed: alloc(physical * 3 * a * d)?,
            attention: alloc((m * f).max(physical * a * d))?,
            scores: alloc(physical * a * seq.next_multiple_of(8))?,
            scratch: alloc(if compact {
                h * (2 * f).max((a + 2 * kv) * d)
            } else {
                0
            })?,
            batch,
            seq,
            prefix,
            rope,
            stage,
        })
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
    pub fn run(&self, s: &Session, w: &Work, step: usize) -> Result<()> {
        self.run_rank(s, w, step, None)
    }
    pub fn run_rank(
        &self,
        s: &Session,
        w: &Work,
        step: usize,
        comm: Option<&onecat_ops::Comm>,
    ) -> Result<()> {
        let (width, heads, kv, dim, f) = w.stage.geometry();
        let reduce = || -> Result<()> {
            if let Some(c) = comm {
                onecat_ops::comm::all_reduce(
                    c,
                    Ptr::from_buf(&w.tmp),
                    Mut::from_buf(&w.tmp),
                    w.batch * w.seq * width,
                    onecat_ops::OnecatDtype::ONECAT_DTYPE_FP16,
                    s.compute_stream(),
                )?;
            }
            Ok(())
        };
        let rows = w.batch * w.seq;
        let causal = matches!(w.stage, Stage::Text);
        let eps = if causal { 1e-6 } else { 1e-5 };
        let norm_eps = if matches!(w.stage, Stage::Refine | Stage::Image(_)) {
            REF_EPS
        } else {
            eps
        };
        let coeff = match &self.scale {
            Scale::Time(v) => Some(v.get(step).context("invalid PDD step")?),
            _ => None,
        };
        let mut seg = Segment {
            rows,
            width,
            prefix: w.prefix,
            coefficients: coeff.map(|c| (c, 0)),
        };
        seg.norm(s, &w.x, &self.n1, &w.tmp, norm_eps)?;
        self.qkv.run(s, &w.tmp, &w.wide, rows, &w.scratch)?;
        DenseAttention {
            batch: w.batch,
            seq: w.seq,
            heads,
            kv,
            dim,
            eps,
            causal,
            interleaved: matches!(w.stage, Stage::Decode),
            norms: self.norms.as_ref().map(|(q, k)| (q, k)),
            rope: w.rope.as_ref().map(|(r, n)| (r, *n)),
        }
        .forward(s, &w.wide, &w.packed, &w.scores, &w.attention)?;
        let x = self.out.smooth_input(s, &w.attention, &w.wide, rows)?;
        self.out.run(s, x, &w.tmp, rows, &w.scratch)?;
        seg.coefficients = match &self.scale {
            Scale::Fixed(g, _) => Some((g, 0)),
            _ => coeff.map(|c| (c, 2)),
        };
        reduce()?;
        seg.add(s, &w.x, &w.tmp)?;
        seg.coefficients = coeff.map(|c| (c, 3));
        seg.norm(s, &w.x, &self.n2, &w.tmp, norm_eps)?;
        self.up.run(s, &w.tmp, &w.wide, rows, &w.scratch)?;
        onecat_ops::norm_hc::silu_and_mul_fp16(
            Ptr::from_buf(&w.wide),
            Mut::from_buf(&w.attention),
            rows as i32,
            f as i32,
            0.,
            s.compute_stream(),
        )?;
        let x = self.down.smooth_input(s, &w.attention, &w.wide, rows)?;
        self.down.run(s, x, &w.tmp, rows, &w.scratch)?;
        seg.coefficients = match &self.scale {
            Scale::Fixed(_, g) => Some((g, 0)),
            _ => coeff.map(|c| (c, 5)),
        };
        reduce()?;
        seg.add(s, &w.x, &w.tmp)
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
