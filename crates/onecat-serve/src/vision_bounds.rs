// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Merges a request's pixel bounds into the served model's vision metadata.

use anyhow::{Context, Result, bail};
use onecat_vision::{MAX_IMAGE_PIXELS, VisionArch, VisionModelMetadata};

use super::VisionPixelBounds;

/// Maximum client-supplied `max_pixels` ceiling (16M pixels = 4096x4096) unless model default exceeds it.
pub(super) const MAX_CLIENT_PIXELS_CEILING: usize = 16_777_216;

impl VisionPixelBounds {
    pub fn apply_to(self, meta: &VisionModelMetadata) -> Result<VisionModelMetadata> {
        let mut out = *meta;
        let factor = out
            .patch_size
            .checked_mul(out.merge_size)
            .context("factor overflow")?;
        let floor_px = factor.checked_mul(factor).context("floor_px overflow")?;
        let ceil_px = meta
            .max_pixels
            .max(MAX_CLIENT_PIXELS_CEILING)
            .min(MAX_IMAGE_PIXELS as usize);
        if let (Some(lo), Some(hi)) = (self.min_pixels, self.max_pixels)
            && lo > hi
        {
            bail!("min_pixels ({lo}) must be <= max_pixels ({hi})");
        }
        if let Some(lo) = self.min_pixels {
            if lo < floor_px {
                bail!("min_pixels ({lo}) must be >= {floor_px} (patch_size * merge_size)^2");
            }
            out.min_pixels = lo.min(ceil_px);
        }
        // The DeepSeek tower plans its grid from the checkpoint alone: other bounds would lay out
        // another number of tokens than it encodes.
        if meta.arch == VisionArch::DeepSeekVl {
            return Ok(*meta);
        }
        if let Some(hi) = self.max_pixels {
            out.max_pixels = hi.min(ceil_px);
        }
        if out.min_pixels > out.max_pixels {
            bail!(
                "min_pixels ({}) must be <= max_pixels ({})",
                out.min_pixels,
                out.max_pixels
            );
        }
        Ok(out)
    }
}
