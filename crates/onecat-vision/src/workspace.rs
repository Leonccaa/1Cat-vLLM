// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The device buffers of a `VisionTower` encode.
//
// Sizes and roles are `onecat_plan::VisionBuffers`, the one formula the live sub-batch limit
// also uses.
// The scatter of a step reads `step_embeds`. The caller of an encode names where its output goes
// (`EncodeTarget`): into `step_embeds` when they hold the output (the batch, padded to the equal
// shares of `tower_split`), so a step whose images are all fresh scatters the rows where the encode
// wrote them, without a copy; into the encode's own buffer (`vision_embeds`) when they do not, and
// the rows of the step are copied out of it.
// A workspace either owns its buffers and grows them to the batch (`empty`, the families that
// keep a tower of their own: their `step_embeds` always hold the batch), or is cut from views into
// a caller's scratch arena (`from_views`): the intermediates may share that arena with whatever
// the caller runs at other times, `step_embeds` hold the rows of one step, and such a workspace
// never allocates, it refuses a batch larger than its views.

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, DeviceView, OnecatStream, Session};
use onecat_plan::{VisionBufferBytes, VisionBuffers, VisionWorkspaceDims};

use crate::tower::VisionTower;
use crate::tower_split::SPLIT_SLACK_ROWS;
use crate::tower_types::{VisionMlpWeights, VisionTowerConfig, VisionTowerWeights};

/// The workspace's buffers, as device views.
pub type VisionBufferViews = VisionBuffers<DeviceView>;

/// Where an encode writes the projected rows of its batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeTarget {
    /// `step_embeds`, the rows the scatter reads: the batch is scattered where it was written.
    StepRows,
    /// `vision_embeds`, the encode's own buffer: what a step scatters is copied out of it.
    EncodeBuffer,
}

impl EncodeTarget {
    /// The target of an encode whose output is `output_bytes`: the step's rows when they hold it.
    /// `fixed_step_bytes` is the size of `step_embeds` in a workspace on views, which cannot grow;
    /// a workspace that owns its buffers (`None`) grows them to the batch.
    pub fn for_output(output_bytes: usize, fixed_step_bytes: Option<usize>) -> Self {
        match fixed_step_bytes {
            Some(have) if have < output_bytes => Self::EncodeBuffer,
            _ => Self::StepRows,
        }
    }
}

/// Reusable GPU scratch workspace for `VisionTower` execution.
pub struct VisionWorkspace {
    pub(crate) bufs: VisionBufferViews,
    /// Views the caller placed: the buffers never grow.
    fixed: bool,
}

fn owned_view(sess: &Session, bytes: usize) -> Result<DeviceView> {
    Ok(DeviceView::of(Arc::new(sess.alloc_buffer(bytes)?)))
}

/// Grows every buffer of `bufs` that is smaller than `needed` to a fresh allocation. The old one is
/// released first, after the work queued on `stream`, so the card never holds both (`#1956`).
fn grow_to(
    bufs: &mut VisionBufferViews,
    sess: &Session,
    needed: &VisionBufferBytes,
    stream: OnecatStream,
) -> Result<()> {
    let mut synced = false;
    for (view, need) in bufs.fields_mut().into_iter().zip(needed.fields()) {
        if view.len() >= *need {
            continue;
        }
        if !view.is_empty() {
            if !synced {
                ops_mem::stream_sync(stream)?;
                synced = true;
            }
            *view = owned_view(sess, 0)?;
        }
        *view = owned_view(sess, *need)?;
    }
    Ok(())
}

impl VisionTowerConfig {
    /// The shape every buffer of this tower is sized from.
    pub fn workspace_dims(&self, weights: &VisionTowerWeights) -> VisionWorkspaceDims {
        VisionWorkspaceDims {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            head_dim: self.head_dim,
            patch_dim: self.patch_dim(),
            merge_size: self.merge_size,
            projector_hidden_size: self.projector_hidden_size,
            text_hidden_size: self.text_hidden_size,
            rows_per_chunk: self.rows_per_chunk,
            gated_blocks: weights
                .blocks
                .iter()
                .any(|b| matches!(b.mlp, VisionMlpWeights::SwiGlu { .. })),
            gated_merger: weights.has_gated_merger(),
            has_pos_embed: weights.pos_embed.is_some(),
            qk_norm: weights.blocks.iter().any(|b| b.qk_norm.is_some()),
            split_slack_rows: SPLIT_SLACK_ROWS,
            // A property of the loaded tower, not of its shape (`VisionTower::encode_buffer_bytes`).
            fetched_block_bytes: 0,
        }
    }
}

impl VisionWorkspace {
    /// A workspace that owns its buffers and grows them to every batch.
    pub fn empty(sess: &Session) -> Result<Self> {
        let empty = || owned_view(sess, 0);
        Ok(Self {
            bufs: VisionBuffers {
                rgb_u8: empty()?,
                cu_seqlens: empty()?,
                grid_hw: empty()?,
                rope_cos: empty()?,
                rope_sin: empty()?,
                patches_fp16: empty()?,
                pos_embed: empty()?,
                hidden: empty()?,
                normed: empty()?,
                qkv: empty()?,
                q: empty()?,
                k: empty()?,
                v: empty()?,
                attn_out: empty()?,
                mlp_mid: empty()?,
                mlp_aux: empty()?,
                mlp_gate_up: empty()?,
                merged: empty()?,
                proj_mid: empty()?,
                merger_scratch: empty()?,
                block_workspace: empty()?,
                projector_workspace: empty()?,
                vision_embeds: empty()?,
                step_embeds: empty()?,
                vision_positions: empty()?,
                fetched_block: empty()?,
            },
            fixed: false,
        })
    }

    /// A workspace on buffers the caller placed: it never allocates, and
    /// `ensure_capacity` refuses a batch larger than the views.
    pub fn from_views(bufs: VisionBufferViews) -> Self {
        Self { bufs, fixed: true }
    }

    /// Most images one encode batch may hold: views carry per-image buffers of a fixed size; a
    /// workspace of its own grows.
    pub fn max_batch_images(&self) -> usize {
        if !self.fixed {
            return usize::MAX;
        }
        let offsets = (self.bufs.cu_seqlens.len() / 4).saturating_sub(1);
        offsets.min(self.bufs.grid_hw.len() / 8)
    }

    /// Bytes this workspace allocated itself and could give back; 0 on views,
    /// whose memory belongs to the caller.
    pub fn retained_bytes(&self) -> usize {
        if self.fixed {
            return 0;
        }
        self.bufs.map(DeviceView::len).total()
    }

    /// Whether the buffers are views the caller placed, which never grow.
    pub fn is_fixed(&self) -> bool {
        self.fixed
    }

    /// Bytes of the encode's intermediate buffers this workspace allocated itself: neither the
    /// encode's output nor the rows and positions of the step.
    pub fn encode_scratch_bytes(&self) -> usize {
        if self.fixed {
            return 0;
        }
        let have = self.bufs.map(DeviceView::len);
        have.total() - have.vision_embeds - have.persistent_bytes()
    }

    /// Gives the encode's intermediate buffers back, after the work queued on `stream`, and keeps
    /// the encode's output and the rows and positions of the step (`#1956`).
    fn release_encode_scratch(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        if self.encode_scratch_bytes() == 0 {
            return Ok(());
        }
        ops_mem::stream_sync(stream)?;
        let empty = Self::empty(sess)?.bufs;
        let old = std::mem::replace(&mut self.bufs, empty);
        self.bufs.vision_embeds = old.vision_embeds;
        self.bufs.step_embeds = old.step_embeds;
        self.bufs.vision_positions = old.vision_positions;
        Ok(())
    }

    /// Makes the encode's buffers hold a batch of `num_patches` patches in `num_images` images
    /// whose output goes to `target`. The rows a step copies are sized by `ensure_step_rows`.
    pub fn ensure_capacity(
        &mut self,
        sess: &Session,
        tower: &VisionTower,
        num_patches: usize,
        num_images: usize,
        target: EncodeTarget,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut needed = tower.encode_buffer_bytes(num_patches, num_images);
        if target == EncodeTarget::StepRows {
            // The output is written into the step's rows: the encode's own buffer is not used.
            needed.step_embeds = std::mem::take(&mut needed.vision_embeds);
        }
        self.ensure_bytes(sess, &needed, stream)
    }

    /// Bytes of `step_embeds` in a workspace on views, which cannot grow them; `None` in a
    /// workspace that owns its buffers.
    pub(crate) fn fixed_step_bytes(&self) -> Option<usize> {
        self.fixed.then(|| self.bufs.step_embeds.len())
    }

    /// The buffer an encode with `target` writes its projected rows into.
    pub(crate) fn encode_output(&self, target: EncodeTarget) -> DeviceMutPtr {
        match target {
            EncodeTarget::StepRows => self.bufs.step_embeds.mut_ptr(),
            EncodeTarget::EncodeBuffer => self.bufs.vision_embeds.mut_ptr(),
        }
    }

    /// Makes `step_embeds` hold the `rows` rows of `text_hidden` a step scatters. Before they grow,
    /// the encode's intermediate buffers are given back: the card never holds both (`#1956`).
    pub fn ensure_step_rows(
        &mut self,
        sess: &Session,
        rows: usize,
        text_hidden: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let needed = rows
            .checked_mul(text_hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("vision embed byte size overflow"))?;
        if self.bufs.step_embeds.len() < needed {
            self.release_encode_scratch(sess, stream)?;
        }
        let have = self.bufs.map(DeviceView::len);
        self.ensure_bytes(
            sess,
            &VisionBufferBytes {
                step_embeds: needed,
                ..have
            },
            stream,
        )
    }

    /// The buffers hold `needed`: a workspace of its own grows, one on views refuses.
    fn ensure_bytes(
        &mut self,
        sess: &Session,
        needed: &VisionBufferBytes,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.fixed {
            return grow_to(&mut self.bufs, sess, needed, stream);
        }
        let have = self.bufs.map(DeviceView::len);
        let names = VisionBufferBytes::NAMES.iter();
        for ((name, have), need) in names.zip(have.fields()).zip(needed.fields()) {
            if have < need {
                bail!(
                    "the vision workspace is fixed (its caller placed the buffers): \
                     {name} holds {have} B but this step needs {need} B; a batch is larger than \
                     max_image_tokens allows, or the step scatters more rows than it has tokens"
                );
            }
        }
        Ok(())
    }

    /// The rows the step scatters.
    #[inline]
    pub fn step_embeds_ptr(&self) -> DevicePtr {
        self.bufs.step_embeds.ptr()
    }

    #[inline]
    pub fn step_embeds_mut_ptr(&self) -> DeviceMutPtr {
        self.bufs.step_embeds.mut_ptr()
    }

    #[inline]
    pub fn vision_positions_ptr(&self) -> DevicePtr {
        self.bufs.vision_positions.ptr()
    }

    /// Makes `vision_positions` hold `count` positions.
    pub fn ensure_vision_positions_capacity(
        &mut self,
        sess: &Session,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let have = self.bufs.map(DeviceView::len);
        self.ensure_bytes(
            sess,
            &VisionBufferBytes {
                vision_positions: count * 4,
                ..have
            },
            stream,
        )
    }

    pub fn upload_vision_positions(
        &mut self,
        sess: &Session,
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.ensure_vision_positions_capacity(sess, positions.len(), stream)?;
        ops_mem::memcpy_h2d_slice_async(self.bufs.vision_positions.mut_ptr(), positions, stream)
    }
}
