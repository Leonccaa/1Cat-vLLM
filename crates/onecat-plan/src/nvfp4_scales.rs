// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Format of the block scales of NVFP4 expert tensors, one source for the packer (which writes
// them) and the loader (which reads them back from the pack).

use anyhow::{Context, Result, ensure};

/// Format of the NVFP4 block scales (one per 16 weights) of an expert tensor `[E][rows][groups]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nvfp4Scales {
    /// FP8 e4m3 raster, one byte per 16 weights.
    Fp8,
    /// Six-bit planes: per row a base byte plus six bits of offset per group, `1 + 3 * groups / 4`
    /// bytes per row. The codec is `onecat-weights/src/scale_planes.rs`.
    S6Planes,
}

/// Scale format of the routed experts of GLM-5.3. No packer uses it yet.
pub const GLM_EXPERT_SCALES: Nvfp4Scales = Nvfp4Scales::S6Planes;
/// Scale format of the routed experts of the Qwen4 family, written by its packer.
pub const QWEN4_EXPERT_SCALES: Nvfp4Scales = Nvfp4Scales::Fp8;
/// Scale format of the routed experts of Gemma 4, which the loader requires as the FP8 raster.
pub const GEMMA4_EXPERT_SCALES: Nvfp4Scales = Nvfp4Scales::Fp8;
/// Scale format of the routed experts of Inkling 2, which the loader requires as the FP8 raster.
pub const INKLING2_EXPERT_SCALES: Nvfp4Scales = Nvfp4Scales::Fp8;

impl Nvfp4Scales {
    /// Scale bytes of one expert with `rows` output rows of `groups` scale groups each.
    pub fn bytes_per_expert(self, rows: usize, groups: usize) -> Result<usize> {
        ensure!(
            rows > 0 && groups > 0,
            "an NVFP4 expert tensor needs rows and scale groups, got {rows} x {groups}"
        );
        // An overflowing shape is an error, not a wrapped size (the loader refuses damaged tensors).
        match self {
            Self::Fp8 => rows
                .checked_mul(groups)
                .with_context(|| format!("{rows} rows of {groups} groups overflow")),
            Self::S6Planes => {
                ensure!(
                    groups.is_multiple_of(4),
                    "six-bit scale planes need a group count divisible by 4, got {groups}"
                );
                // `groups` is divisible by 4, so 3 * groups / 4 is exact; each product is checked.
                let per_row = groups
                    .checked_mul(3)
                    .and_then(|three_groups| three_groups.checked_add(4))
                    .with_context(|| format!("{groups} groups per row overflow"))?
                    / 4;
                rows.checked_mul(per_row)
                    .with_context(|| format!("{rows} rows of {per_row} bytes overflow"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_per_expert_follow_the_format() {
        assert_eq!(
            Nvfp4Scales::Fp8.bytes_per_expert(4096, 256).unwrap(),
            1_048_576
        );
        assert_eq!(
            Nvfp4Scales::S6Planes.bytes_per_expert(4096, 256).unwrap(),
            790_528
        );
        assert_eq!(
            Nvfp4Scales::S6Planes.bytes_per_expert(4096, 128).unwrap(),
            397_312
        );
    }

    #[test]
    fn shapes_a_format_cannot_hold_are_refused() {
        assert!(Nvfp4Scales::S6Planes.bytes_per_expert(4, 6).is_err());
        assert!(Nvfp4Scales::Fp8.bytes_per_expert(0, 4).is_err());
        assert!(Nvfp4Scales::S6Planes.bytes_per_expert(4, 0).is_err());
    }

    #[test]
    fn the_models_name_their_scale_format_here() {
        assert_eq!(GLM_EXPERT_SCALES, Nvfp4Scales::S6Planes);
        assert_eq!(QWEN4_EXPERT_SCALES, Nvfp4Scales::Fp8);
        assert_eq!(GEMMA4_EXPERT_SCALES, Nvfp4Scales::Fp8);
        assert_eq!(INKLING2_EXPERT_SCALES, Nvfp4Scales::Fp8);
    }
}
