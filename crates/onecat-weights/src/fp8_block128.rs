// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Strict reader for FP8 E4M3 weights with one FP32 `weight_scale_inv` per
// 128x128 block (HuggingFace blockwise FP8, e.g. the GLM-5.3 DFlash2 drafter checkpoint).

use anyhow::{Result, bail};

use crate::pack_ops::dequant_fp8_block_f32_to_fp16;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};

/// Edge of a scale block, rows and columns.
pub(crate) const FP8_BLOCK: usize = 128;

/// FP16 exponent field (all ones = Inf/NaN).
const F16_EXP_MASK: u16 = 0x7C00;

/// Name of the scale tensor that belongs to the weight tensor `weight_key`.
pub(crate) fn scale_inv_key(weight_key: &str) -> String {
    format!("{weight_key}_scale_inv")
}

/// A validated 2D FP8 E4M3 weight with its block scales: value = code * scale of its block.
pub(crate) struct Fp8Block128Weight {
    pub(crate) cols: usize,
    /// Row-major E4M3 codes, `rows * cols` bytes.
    pub(crate) codes: Vec<u8>,
    /// Row-major block scales, `ceil(rows/128) * ceil(cols/128)` values.
    pub(crate) scales: Vec<f32>,
}

impl Fp8Block128Weight {
    /// Reads `weight_key` (`F8_E4M3`, 2D) and `weight_key + "_scale_inv"` (`F32`) and checks that the
    /// scale grid is exactly one value per 128x128 block. Every mismatch is an error.
    pub(crate) fn read(store: &RawSafetensorsStore, weight_key: &str) -> Result<Self> {
        let wm = store
            .meta(weight_key)
            .ok_or_else(|| anyhow::anyhow!("missing safetensors '{weight_key}'"))?;
        if wm.dtype != RawStDtype::Fp8E4m3 {
            bail!("'{weight_key}' is {:?}, expected F8_E4M3", wm.dtype);
        }
        let [rows, cols] = wm.shape[..] else {
            bail!(
                "FP8 weight '{weight_key}' must be 2D, got shape {:?}",
                wm.shape
            );
        };
        let s_key = scale_inv_key(weight_key);
        let sm = store.meta(&s_key).ok_or_else(|| {
            anyhow::anyhow!("FP8 weight '{weight_key}' has no scale tensor '{s_key}'")
        })?;
        if sm.dtype != RawStDtype::F32 {
            bail!("scale '{s_key}' is {:?}, expected F32", sm.dtype);
        }
        let grid = [rows.div_ceil(FP8_BLOCK), cols.div_ceil(FP8_BLOCK)];
        if rows == 0 || cols == 0 || sm.shape != grid {
            bail!(
                "scale '{s_key}' has shape {:?}, but weight '{weight_key}' {:?} needs the \
                 {FP8_BLOCK}x{FP8_BLOCK} block grid {grid:?}",
                sm.shape,
                wm.shape
            );
        }
        let scales: Vec<f32> = store
            .read_tensor(&s_key)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if let Some(i) = scales.iter().position(|s| !s.is_finite()) {
            bail!("scale '{s_key}' element {i} is not finite ({})", scales[i]);
        }
        Ok(Self {
            cols,
            codes: store.read_tensor(weight_key)?,
            scales,
        })
    }

    /// Dequantizes to row-major FP16 bytes: `f16(f32(code) * scale)`, product in FP32, one RNE
    /// rounding to FP16. NaN codes and values beyond the FP16 range are errors, never clamped.
    pub(crate) fn dequant_fp16(&self, name: &str) -> Result<Vec<u8>> {
        let rows = self.codes.len() / self.cols;
        let out = dequant_fp8_block_f32_to_fp16(
            &self.codes,
            &self.scales,
            rows,
            self.cols,
            rows.div_ceil(FP8_BLOCK),
            self.cols.div_ceil(FP8_BLOCK),
        )?;
        ensure_fp16_finite(name, &out)?;
        Ok(out)
    }
}

/// Rejects Inf/NaN in FP16 little-endian bytes: after a narrowing conversion that means a source
/// value outside the FP16 range (or a NaN), which must never be clamped silently.
pub(crate) fn ensure_fp16_finite(name: &str, fp16: &[u8]) -> Result<()> {
    let bad = fp16
        .as_chunks::<2>()
        .0
        .iter()
        .position(|c| u16::from_le_bytes(*c) & F16_EXP_MASK == F16_EXP_MASK);
    if let Some(i) = bad {
        bail!(
            "'{name}' element {i} is not finite or exceeds the FP16 range (max 65504) after conversion"
        );
    }
    Ok(())
}
