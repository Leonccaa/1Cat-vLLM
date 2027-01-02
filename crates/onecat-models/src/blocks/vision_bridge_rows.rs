// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The rows of a step: what `VisionBridge` hands to the scatter.
//
// A step names every vision item that touches it with all the item's rows; a row outside the step
// (an image a prefill chunk boundary cuts) has position -1 and the scatter skips it. The scatter
// reads the workspace's `step_embeds`. A step whose items are all fresh, in one encode batch the
// step's rows hold, has them there already: the encode wrote them (`EncodeTarget::StepRows`) and
// nothing is copied. Every other step copies the rows inside it, item by item, from a cache, from
// precomputed embeddings or from the encode's output, so a workspace whose `step_embeds` hold one
// step only (views the caller placed) scatters images of any size.

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatStream, Session};
use onecat_vision::{EncodeTarget, VisionWorkspace};

use super::{VisionCacheKey, VisionEmbedCache};
use crate::VisionStepInput;

/// Cuts the items of a step, given by their token counts, into the batches the tower encodes: a
/// batch holds at most `max_tokens` tokens and `max_images` items; one larger item is alone.
pub(super) fn encode_batches(
    tokens: &[usize],
    max_tokens: usize,
    max_images: usize,
) -> Vec<Range<usize>> {
    let mut batches = Vec::new();
    let (mut start, mut sum) = (0, 0usize);
    for (item, &item_tokens) in tokens.iter().enumerate() {
        let full = sum.saturating_add(item_tokens) > max_tokens || item - start >= max_images;
        if item > start && full {
            batches.push(start..item);
            (start, sum) = (item, 0);
        }
        sum = sum.saturating_add(item_tokens);
    }
    if start < tokens.len() {
        batches.push(start..tokens.len());
    }
    batches
}

/// Where the projected rows of one vision item of a step come from.
pub(super) enum ResolvedVisionItem {
    DeviceHit {
        ptr: DevicePtr,
    },
    HostHit {
        key: VisionCacheKey,
    },
    /// `precomputed_embeds_fp16` of the vision input.
    Precomputed,
    Miss {
        miss_idx: usize,
    },
}

/// The rows of the items the tower encoded in this step (`ResolvedVisionItem::Miss`), item
/// `miss_idx` starting at row `offsets[miss_idx]`.
#[derive(Clone, Copy)]
pub(super) enum EncodedRows<'a> {
    /// Every item came from a cache or precomputed.
    Absent,
    /// Every item of the step, in order, where the scatter reads them: the encode wrote them into
    /// `step_embeds`.
    InPlace,
    /// The encode's output in its own buffer, still on the device.
    Device {
        rows: DevicePtr,
        offsets: &'a [usize],
    },
    /// Read back to the host.
    Host {
        rows: &'a [u16],
        offsets: &'a [usize],
    },
}

impl<'a> EncodedRows<'a> {
    /// The output of the one encode batch of a step whose items all missed the caches: in place
    /// when the encode wrote into the step's rows, to be copied out of its own buffer otherwise.
    pub(super) fn of_fresh_batch(
        target: EncodeTarget,
        rows: DevicePtr,
        offsets: &'a [usize],
    ) -> Self {
        match target {
            EncodeTarget::StepRows => Self::InPlace,
            EncodeTarget::EncodeBuffer => Self::Device { rows, offsets },
        }
    }
}

/// `(first row, rows)` of every run of rows of one item whose position lies in the step.
pub(super) fn rows_in_step(positions: &[i32]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    for (row, &position) in positions.iter().enumerate() {
        match (position >= 0, start) {
            (true, None) => start = Some(row),
            (false, Some(first)) => {
                runs.push((first, row - first));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(first) = start {
        runs.push((first, positions.len() - first));
    }
    runs
}

/// One run of rows of an item that is copied into `step_embeds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowCopy {
    /// Index of the item in the step's vision inputs.
    pub item: usize,
    /// First row of the run in the item, and its length.
    pub first: usize,
    pub rows: usize,
}

/// What the scatter of a step reads: the position of every row of `step_embeds`, and the copies
/// that bring the rows there, in the order of the positions.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct StepRows {
    pub positions: Vec<i32>,
    pub copies: Vec<RowCopy>,
}

/// The rows of a step whose items have the positions `item_positions`. Rows the encode wrote in
/// place keep the positions as they came and are not copied; otherwise the rows inside the step
/// are copied run by run.
pub(super) fn step_rows(item_positions: &[&[i32]], encoded: EncodedRows<'_>) -> StepRows {
    if matches!(encoded, EncodedRows::InPlace) {
        return StepRows {
            positions: item_positions.concat(),
            copies: Vec::new(),
        };
    }
    let mut positions = Vec::new();
    let mut copies = Vec::new();
    for (item, item_positions) in item_positions.iter().enumerate() {
        for (first, rows) in rows_in_step(item_positions) {
            positions.extend_from_slice(&item_positions[first..first + rows]);
            copies.push(RowCopy { item, first, rows });
        }
    }
    StepRows { positions, copies }
}

/// The precomputed embeddings of an item: one row of `hidden` values per token of the item.
pub(super) fn precomputed_rows(vi: &VisionStepInput, hidden: usize) -> Result<&[u16]> {
    let tokens = vi.step_token_positions.len();
    let Some(ref embeds) = vi.precomputed_embeds_fp16 else {
        bail!("precomputed multimodal embeddings missing");
    };
    if embeds.len() != tokens.saturating_mul(hidden) {
        bail!(
            "precomputed multimodal embeddings len {} != {tokens} * {hidden}",
            embeds.len()
        );
    }
    Ok(embeds)
}

/// Brings the rows the step scatters into the workspace's `step_embeds` (`step_rows`: no copy
/// when the encode wrote them there) and uploads their positions. Returns the number of rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_step_rows(
    sess: &Session,
    ws: &mut VisionWorkspace,
    embed_cache: &VisionEmbedCache,
    vision_inputs: &[VisionStepInput],
    resolved: &[ResolvedVisionItem],
    encoded: EncodedRows<'_>,
    hidden: usize,
    stream: OnecatStream,
) -> Result<i32> {
    let item_positions: Vec<&[i32]> = vision_inputs
        .iter()
        .map(|vi| vi.step_token_positions.as_slice())
        .collect();
    let StepRows { positions, copies } = step_rows(&item_positions, encoded);
    if positions.is_empty() {
        return Ok(0);
    }
    if !copies.is_empty() {
        ws.ensure_step_rows(sess, positions.len(), hidden, stream)?;
    }
    let dst_base = ws.step_embeds_mut_ptr();
    let mut dst_row = 0usize;
    for &RowCopy { item, first, rows } in &copies {
        let dst = dst_base.elem_add::<u16>(dst_row * hidden);
        let elems = first * hidden..(first + rows) * hidden;
        match (&resolved[item], encoded) {
            (&ResolvedVisionItem::DeviceHit { ptr }, _) => ops_mem::memcpy_d2d_async(
                dst,
                ptr.elem_add::<u16>(elems.start),
                rows * hidden * 2,
                stream,
            )?,
            (&ResolvedVisionItem::HostHit { key }, _) => {
                let Some(cached) = embed_cache.peek(key) else {
                    bail!("VisionEmbedCache hit entry missing before upload");
                };
                ops_mem::memcpy_h2d_slice_async(dst, &cached[elems], stream)?;
            }
            (ResolvedVisionItem::Precomputed, _) => {
                let embeds = precomputed_rows(&vision_inputs[item], hidden)?;
                ops_mem::memcpy_h2d_slice_async(dst, &embeds[elems], stream)?;
            }
            (
                &ResolvedVisionItem::Miss { miss_idx },
                EncodedRows::Device {
                    rows: encoded_rows,
                    offsets,
                },
            ) => ops_mem::memcpy_d2d_async(
                dst,
                encoded_rows.elem_add::<u16>(offsets[miss_idx] * hidden + elems.start),
                rows * hidden * 2,
                stream,
            )?,
            (
                &ResolvedVisionItem::Miss { miss_idx },
                EncodedRows::Host {
                    rows: encoded_rows,
                    offsets,
                },
            ) => {
                let base = offsets[miss_idx] * hidden;
                ops_mem::memcpy_h2d_slice_async(
                    dst,
                    &encoded_rows[base + elems.start..base + elems.end],
                    stream,
                )?;
            }
            (ResolvedVisionItem::Miss { .. }, EncodedRows::Absent | EncodedRows::InPlace) => {
                bail!("a vision item missed the caches but the step holds no rows to copy for it")
            }
        }
        dst_row += rows;
    }
    ws.upload_vision_positions(sess, &positions, stream)?;
    Ok(positions.len() as i32)
}
