// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Pictures in two halves, for a tensor-parallel group whose ranks share the encoder's work:
//! device memory first, in lockstep, then the encoding with its exchanges.

use anyhow::Result;
use onecat_ops::{Comm, OnecatStream, Session};
use onecat_vision::MAX_VIT_SUBBATCH_MERGED_TOKENS;

use super::{VisionBridge, resolve_cache_key};
use crate::VisionStepInput;

/// Encoder scratch up to this size is kept whatever the memory left.
pub(super) const IDLE_VISION_BYTES: usize = 64 * 1024 * 1024;

/// Device memory that must stay free beside larger scratch that is kept between pictures: the margin
/// the planner leaves for run-time allocations on tight GPUs.
const VISION_KEEP_FREE_BYTES: u64 = 768 << 20;

/// Whether `held` bytes of encoder scratch stay allocated while text runs, with `free` bytes left
/// beside them. Giving them back and taking them again costs a new picture tens of milliseconds.
pub(super) fn keeps_scratch(held: usize, free: u64) -> bool {
    held <= IDLE_VISION_BYTES || free >= VISION_KEEP_FREE_BYTES
}

/// Whether `held` bytes of encoder scratch should be retired on a text prefill given `free` bytes
/// of free VRAM. Evaluated fresh (never monotonically latched) so later VRAM tightening reclaims.
#[inline]
pub(super) fn should_retire_scratch(held: usize, free: u64) -> bool {
    held > IDLE_VISION_BYTES && !keeps_scratch(held, free)
}

/// Largest batch the encoder gets for a step's new pictures: they run together up to
/// `MAX_VIT_SUBBATCH_MERGED_TOKENS`, and a picture is never cut.
#[derive(Debug, Default)]
pub(super) struct StagedSize {
    pub(super) images: usize,
    tokens: usize,
    largest: usize,
}

impl StagedSize {
    pub(super) fn add(&mut self, tokens: usize, video_frames: usize) {
        self.images += video_frames.max(1);
        self.tokens += tokens;
        self.largest = self.largest.max(tokens);
    }

    pub(super) fn batch_tokens(&self) -> usize {
        self.tokens
            .min(MAX_VIT_SUBBATCH_MERGED_TOKENS)
            .max(self.largest)
    }
}

impl VisionBridge {
    /// First half of `prepare_prefill` for a tensor-parallel group: takes the step's pictures and
    /// all device memory they need. The ranks do this in lockstep, before any of them launches an
    /// exchange, because an allocation can wait for a peer's launch and that launch for us.
    pub fn stage_prefill(
        &mut self,
        sess: &Session,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
        stream: OnecatStream,
    ) -> Result<()> {
        self.clear_pending();
        let (Some(vt), Some(ws)) = (self.tower.as_ref(), self.workspace.as_mut()) else {
            self.prepare_prefill(sess, is_pure_decode, vision_inputs, stream)?;
            return Ok(());
        };
        if is_pure_decode || vision_inputs.is_empty() {
            self.prepare_prefill(sess, is_pure_decode, vision_inputs, stream)?;
            return Ok(());
        }
        let mut new = StagedSize::default();
        let mut tokens = 0usize;
        // The rows the step scatters: those of its pictures that lie inside it.
        let mut step_rows = 0usize;
        let hidden = self.expected_text_hidden as usize;
        for vi in vision_inputs {
            let n = vi.step_token_positions.len();
            tokens += n;
            step_rows += vi.step_token_positions.iter().filter(|&&p| p >= 0).count();
            // As `prepare_prefill_with_cache` decides it: embeddings of another length are no hit.
            let cached = self.embed_cache.peek(resolve_cache_key(vi, vt.config()));
            if vi.precomputed_embeds_fp16.is_none() && cached.is_none_or(|c| c.len() != n * hidden)
            {
                new.add(n, vi.video_frames.len());
            }
        }
        // The step's rows first: growing them gives the encoder's buffers back.
        ws.ensure_step_rows(sess, step_rows, hidden, stream)?;
        let m2 = vt.config().merge_size * vt.config().merge_size;
        if new.images > 0 {
            vt.ensure_batch_capacity(sess, ws, new.batch_tokens() * m2, new.images, stream)?;
        }
        // Positions for every token: rows the encode writes in place keep them all.
        ws.ensure_vision_positions_capacity(sess, tokens, stream)?;
        self.staged = vision_inputs.to_vec();
        Ok(())
    }

    /// Second half: encodes what `stage_prefill` took, shared among the ranks of `comm`.
    pub fn encode_staged(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.staged.is_empty() {
            return Ok(());
        }
        let inputs = std::mem::take(&mut self.staged);
        self.prepare_prefill_with_cache(sess, comm, false, &inputs, None, stream)?;
        Ok(())
    }
}
