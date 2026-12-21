// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Dense image transformer primitives. All sizes are in elements.
use crate::{DeviceBuffer as Buffer, Session};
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
            sess.compute_stream(),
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
                && scores.len() >= 2 * n * seq.next_multiple_of(8)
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
        let padded = seq.next_multiple_of(8);
        let aligned = batch == 1
            && dim == 128
            && !causal
            && padded > seq
            && seq >= 128
            && qkv.len() >= 6 * heads * padded * dim
            && scores.len() >= 2 * heads * padded * padded
            && output.len() >= 2 * heads * padded * dim;
        let run = if aligned {
            ffi::onecat_vision_dense_sdpa_padded
        } else {
            ffi::onecat_vision_dense_sdpa
        };
        check(unsafe {
            run(
                sess.raw(),
                input.as_ptr(),
                q,
                k,
                angles,
                qkv.as_mut_ptr(),
                scores.as_mut_ptr(),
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
