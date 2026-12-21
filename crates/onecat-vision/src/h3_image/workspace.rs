// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One reusable high-water allocation per pipeline. No cached activations
//! or prompt identity. Every render uploads its own text and latent.
use super::*;

pub(super) struct ImageBuffers {
    pub ranks: Vec<Work>,
    pub context: Buffer,
    pub packed: Buffer,
    pub tail: Buffer,
    pub velocity: Buffer,
    grid: (usize, usize),
}

impl Pipeline {
    pub(super) fn image_buffers(
        &self,
        text: &Conditioning,
        w: usize,
        h: usize,
    ) -> Result<ImageBuffers> {
        let prefix = text.tokens();
        let n = w * h;
        let seq = prefix + n;
        let first = &self.sessions[self.dit.start];
        let last = self.sessions.last().context("no image stage")?;
        // Separate upper bounds on prefix and image size also bound the
        // padded sequence length and every per-rank quadratic scratch area.
        if let Some(mut b) = self
            .cache
            .take()
            .filter(|v| v.context.len() >= 2 * prefix * H && v.packed.len() >= 2 * n * PATCH)
        {
            if b.grid != (w, h)
                || b.ranks.first().context("empty image rank group")?.prefix != prefix
            {
                let angles = coordinates(prefix, w, h, &self.inv);
                for (r, s) in b.ranks.iter_mut().zip(&self.sessions[self.dit.start..]) {
                    s.bind_thread()?;
                    let rope = &r.rope.as_ref().context("missing image RoPE")?.0;
                    write(s, rope, 0, &angles)?;
                    r.seq = seq;
                    r.prefix = prefix;
                    r.zero_pad_tail(s)?;
                }
                b.grid = (w, h);
            }
            first.bind_thread()?;
            write(first, &b.context, 0, &text.hidden)?;
            return Ok(b);
        }
        let angles = coordinates(prefix, w, h, &self.inv);
        let ranks = self.dit.work(&self.sessions, seq, prefix, &angles)?;
        first.bind_thread()?;
        let context = upload(first, &text.hidden)?;
        let packed = first.alloc_buffer(n * PATCH * 2)?;
        last.bind_thread()?;
        Ok(ImageBuffers {
            ranks,
            context,
            packed,
            tail: last.alloc_buffer(n * H * 2)?,
            velocity: last.alloc_buffer(n * PATCH * 2)?,
            grid: (w, h),
        })
    }
}
