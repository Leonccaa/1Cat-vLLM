// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Dense image transformer primitives. All sizes are in elements.
use crate::{Comm, DeviceBuffer as Buffer, OnecatCommSegmentRmsDesc, OnecatStream, Session};
use anyhow::{Result, ensure};
use onecat_sys::{check, ffi};
use std::ptr::null;

pub fn unpack(
    sess: &Session,
    codes: &Buffer,
    scales: &Buffer,
    out: &Buffer,
    rows: usize,
    width: usize,
) -> Result<()> {
    unpack_on_stream(codes, scales, out, rows, width, sess.compute_stream())
}

pub fn unpack_on_stream(
    codes: &Buffer,
    scales: &Buffer,
    out: &Buffer,
    rows: usize,
    width: usize,
    stream: OnecatStream,
) -> Result<()> {
    ensure!(
        rows > 0 && width > 0 && width.is_multiple_of(256) && rows <= i32::MAX as usize / width,
        "invalid ConvRot shape"
    );
    ensure!(
        codes.len() >= rows * width && scales.len() >= 4 * rows && out.len() >= 2 * rows * width,
        "short ConvRot buffer"
    );
    check(unsafe {
        ffi::onecat_convrot_i8_unpack(
            codes.as_ptr(),
            scales.as_ptr().cast(),
            out.as_mut_ptr(),
            rows as i32,
            width as i32,
            stream,
        )
    })?;
    Ok(())
}

pub struct Segment<'a> {
    pub rows: usize,
    pub width: usize,
    pub prefix: usize,
    /// Offset in vectors to modulation coefficients for this sublayer.
    pub coefficients: Option<(&'a Buffer, usize)>,
}

pub struct IndexedSegmentNorm<'a> {
    pub rows: usize,
    pub width: usize,
    pub slot_stride_vecs: usize,
    pub eps: f32,
    pub modulation: Option<(&'a Buffer, usize)>,
    pub row_slots: Option<&'a Buffer>,
}

impl IndexedSegmentNorm<'_> {
    pub fn run(&self, sess: &Session, x: &Buffer, gamma: &Buffer, y: &Buffer) -> Result<()> {
        ensure!(
            self.rows > 0
                && self.width > 0
                && self.rows <= i32::MAX as usize / self.width
                && self.eps > 0.0,
            "invalid indexed segment norm shape"
        );
        ensure!(
            x.len() >= self.rows * self.width * 2
                && y.len() >= self.rows * self.width * 2
                && gamma.len() >= self.width * 2,
            "short indexed segment norm buffer"
        );
        let mod_ptr = if let Some((c, off)) = self.modulation {
            ensure!(
                c.len() >= (off + 2) * self.width * 2,
                "short modulation buffer"
            );
            c.as_ptr()
                .cast::<u8>()
                .wrapping_add(off * self.width * 2)
                .cast()
        } else {
            null()
        };
        let slots_ptr = if let Some(s) = self.row_slots {
            ensure!(s.len() >= self.rows * 4, "short row_slots buffer");
            s.as_ptr().cast::<i32>()
        } else {
            null()
        };
        check(unsafe {
            ffi::onecat_vision_indexed_segment_rms(
                x.as_ptr(),
                gamma.as_ptr(),
                mod_ptr,
                slots_ptr,
                y.as_mut_ptr(),
                self.rows as i32,
                self.width as i32,
                self.slot_stride_vecs as i32,
                self.eps,
                sess.compute_stream(),
            )
        })?;
        Ok(())
    }
}

pub fn indexed_reduce_add_norm(
    sess: &Session,
    hidden_inout: &Buffer,
    residual_inout: &Buffer,
    row_slots: Option<&Buffer>,
    rows: usize,
    width: usize,
    op: SegmentReduce<'_>,
) -> Result<()> {
    let SegmentReduce {
        comm,
        gate,
        next_norm,
        sp_residual,
    } = op;
    ensure!(
        rows > 0 && width > 0 && rows <= i32::MAX as usize / width,
        "invalid indexed segment shape"
    );
    ensure!(
        hidden_inout.len() >= rows * width * 2 && residual_inout.len() >= rows * width * 2,
        "short indexed segment buffer"
    );
    let slots_ptr = if let Some(s) = row_slots {
        ensure!(s.len() >= rows * 4, "short row_slots buffer");
        s.as_ptr().cast::<i32>()
    } else {
        null()
    };
    let gate_ptr = if let Some((c, off)) = gate {
        ensure!(c.len() >= (off + 1) * width * 2, "short gate buffer");
        c.as_ptr().cast::<u8>().wrapping_add(off * width * 2).cast()
    } else {
        null()
    };
    let (norm_ptr, mod_ptr, eps) = if let Some(SegmentNextNorm {
        gamma,
        modulation,
        eps,
    }) = next_norm
    {
        ensure!(gamma.len() >= width * 2 && eps > 0.0, "invalid next norm");
        let mp = if let Some((c, off)) = modulation {
            ensure!(c.len() >= (off + 2) * width * 2, "short modulation buffer");
            c.as_ptr().cast::<u8>().wrapping_add(off * width * 2).cast()
        } else {
            null()
        };
        (gamma.as_ptr(), mp, eps)
    } else {
        (null(), null(), 0.0)
    };
    let desc = OnecatCommSegmentRmsDesc {
        hidden_inout: hidden_inout.as_mut_ptr(),
        residual_inout: residual_inout.as_mut_ptr(),
        gate: gate_ptr,
        norm_weight: norm_ptr,
        modulation: mod_ptr,
        row_slots: slots_ptr,
        num_tokens: rows as i32,
        hidden_size: width as i32,
        prefix: 0,
        eps,
        sp_residual,
    };
    crate::comm::all_reduce_segment_rms_fp16(comm, &desc, sess.compute_stream())
}
pub struct SegmentNextNorm<'a> {
    pub gamma: &'a Buffer,
    pub modulation: Option<(&'a Buffer, usize)>,
    pub eps: f32,
}
pub struct SegmentReduce<'a> {
    pub comm: Option<&'a Comm>,
    pub gate: Option<(&'a Buffer, usize)>,
    pub next_norm: Option<SegmentNextNorm<'a>>,
    pub sp_residual: bool,
}

impl Segment<'_> {
    fn validate(&self, x: &Buffer, y: &Buffer, n: usize) -> Result<*const std::ffi::c_void> {
        let Self {
            rows,
            width,
            prefix,
            coefficients,
        } = *self;
        ensure!(
            rows > 0 && width > 0 && rows <= i32::MAX as usize / width && prefix <= rows,
            "invalid segment shape"
        );
        ensure!(
            x.len() >= rows * width * 2 && y.len() >= rows * width * 2,
            "short segment buffer"
        );
        if let Some((c, off)) = coefficients {
            ensure!(
                off <= 6 && c.len() / 2 / width >= off + n + if prefix > 0 { 6 } else { 0 },
                "short modulation buffer"
            );
            Ok(c.as_ptr().cast::<u8>().wrapping_add(off * width * 2).cast())
        } else {
            Ok(null())
        }
    }
    pub fn norm(
        &self,
        sess: &Session,
        x: &Buffer,
        gamma: &Buffer,
        y: &Buffer,
        eps: f32,
    ) -> Result<()> {
        let coeff = self.validate(x, y, 2)?;
        ensure!(gamma.len() >= self.width * 2, "short RMS weights");
        check(unsafe {
            ffi::onecat_vision_segment_rms(
                x.as_ptr(),
                gamma.as_ptr(),
                coeff,
                y.as_mut_ptr(),
                self.rows as i32,
                self.width as i32,
                self.prefix as i32,
                eps,
                sess.compute_stream(),
            )
        })?;
        Ok(())
    }
    pub fn add(&self, sess: &Session, x: &Buffer, update: &Buffer) -> Result<()> {
        let gate = self.validate(x, update, 1)?;
        check(unsafe {
            ffi::onecat_vision_segment_add(
                x.as_mut_ptr(),
                update.as_ptr(),
                gate,
                self.rows as i32,
                self.width as i32,
                self.prefix as i32,
                sess.compute_stream(),
            )
        })?;
        Ok(())
    }
    /// Fused AllReduce + gated segment residual add + optional modulated segment RMSNorm.
    /// When `op.comm` is `Some` with full-mesh NVLink P2P and `op.sp_residual` is true, runs
    /// 1-kernel sequence-parallel PUSH RS+Add+Norm+AG; on PCIe P2P, host-mapped PCIe,
    /// NCCL, or single-GPU (`op.comm == None`), falls back seamlessly to exact AllReduce +
    /// local 1-pass fused segment add+norm.
    pub fn reduce_add_norm(
        &self,
        sess: &Session,
        hidden_inout: &Buffer,
        residual_inout: &Buffer,
        op: SegmentReduce<'_>,
    ) -> Result<()> {
        let SegmentReduce {
            comm,
            gate,
            next_norm,
            sp_residual,
        } = op;
        let Self {
            rows,
            width,
            prefix,
            ..
        } = *self;
        ensure!(
            rows > 0 && width > 0 && rows <= i32::MAX as usize / width && prefix <= rows,
            "invalid segment shape"
        );
        ensure!(
            hidden_inout.len() >= rows * width * 2 && residual_inout.len() >= rows * width * 2,
            "short segment buffer"
        );
        let extra = if prefix > 0 { 6 } else { 0 };
        let gate_ptr = if let Some((c, off)) = gate {
            ensure!(
                off <= 6 && c.len() / 2 / width >= off + 1 + extra,
                "short gate buffer"
            );
            c.as_ptr().cast::<u8>().wrapping_add(off * width * 2).cast()
        } else {
            null()
        };
        let (norm_ptr, mod_ptr, eps) = if let Some(SegmentNextNorm {
            gamma,
            modulation,
            eps,
        }) = next_norm
        {
            ensure!(gamma.len() >= width * 2, "short RMS weights");
            ensure!(eps > 0.0, "invalid RMS eps");
            let mp = if let Some((c, off)) = modulation {
                ensure!(
                    off <= 6 && c.len() / 2 / width >= off + 2 + extra,
                    "short modulation buffer"
                );
                c.as_ptr().cast::<u8>().wrapping_add(off * width * 2).cast()
            } else {
                null()
            };
            (gamma.as_ptr(), mp, eps)
        } else {
            (null(), null(), 0.0)
        };
        let desc = OnecatCommSegmentRmsDesc {
            hidden_inout: hidden_inout.as_mut_ptr(),
            residual_inout: residual_inout.as_mut_ptr(),
            gate: gate_ptr,
            norm_weight: norm_ptr,
            modulation: mod_ptr,
            row_slots: null(),
            num_tokens: rows as i32,
            hidden_size: width as i32,
            prefix: prefix as i32,
            eps,
            sp_residual,
        };
        crate::comm::all_reduce_segment_rms_fp16(comm, &desc, sess.compute_stream())
    }
}

pub struct DenseAttention<'a> {
    pub batch: usize,
    pub seq: usize,
    pub heads: usize,
    pub kv: usize,
    pub dim: usize,
    pub eps: f32,
    pub causal: bool,
    pub interleaved: bool,
    pub norms: Option<(&'a Buffer, &'a Buffer)>,
    pub rope: Option<(&'a Buffer, usize)>,
}
impl DenseAttention<'_> {
    pub fn forward(
        &self,
        sess: &Session,
        input: &Buffer,
        qkv: &Buffer,
        scores: &Buffer,
        output: &Buffer,
    ) -> Result<()> {
        let Self {
            batch,
            seq,
            heads,
            kv,
            dim,
            eps,
            causal,
            interleaved,
            norms,
            rope,
        } = *self;
        ensure!(
            matches!(dim, 64 | 128)
                && seq > 0
                && heads > 0
                && kv > 0
                && heads.is_multiple_of(kv)
                && batch > 0
                && batch <= i32::MAX as usize / 3 / dim / seq / heads,
            "invalid attention geometry"
        );
        let n = batch * seq * heads;
        ensure!(
            input.len() >= 2 * batch * seq * (heads + 2 * kv) * dim
                && qkv.len() >= 6 * n * dim
                && output.len() >= 2 * n * dim,
            "short attention buffer"
        );
        let (q, k) = if let Some((q, k)) = norms {
            ensure!(q.len() >= dim * 2 && k.len() >= dim * 2, "short QK weights");
            (q.as_ptr(), k.as_ptr())
        } else {
            (null(), null())
        };
        let (angles, pairs) = if let Some((r, p)) = rope {
            ensure!(
                p <= dim / 2 && r.len() >= seq * p * 8,
                "invalid rotation table"
            );
            (r.as_ptr().cast(), p as i32)
        } else {
            (null(), 0)
        };
        // FlashAttention-2 runs directly on 16-byte aligned device buffers with
        // zero attention-score matrix materialization (`scores` may be empty).
        let scores_ptr = if scores.len() >= 2 * n * seq.next_multiple_of(8) {
            scores.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        check(unsafe {
            ffi::onecat_vision_dense_sdpa(
                sess.raw(),
                input.as_ptr(),
                q,
                k,
                angles,
                qkv.as_mut_ptr(),
                scores_ptr,
                output.as_mut_ptr(),
                batch as i32,
                seq as i32,
                heads as i32,
                kv as i32,
                dim as i32,
                pairs,
                eps,
                interleaved,
                causal,
                sess.compute_stream(),
            )
        })?;
        Ok(())
    }
}
