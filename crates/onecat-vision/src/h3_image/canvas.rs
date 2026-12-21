// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Separate the H3 generation grid from the requested output size.
use anyhow::{Result, ensure};
use image::{RgbImage, imageops};

/// MiniMax's default generation area. RT limits the floor to the 2K square tier.
pub const DEFAULT_MIN_GENERATION_AREA: u32 = 2048 * 2048;

/// Dimensions of the default 32-pixel patch grid, in pixels.
pub fn canvas(width: usize, height: usize) -> Result<(usize, usize)> {
    Ok(Canvas::new(width, height, DEFAULT_MIN_GENERATION_AREA)?.size)
}

pub(super) struct Canvas {
    pub size: (usize, usize),
    output: (u32, u32),
    resample: bool,
}

impl Canvas {
    pub fn new(width: usize, height: usize, floor: u32) -> Result<Self> {
        ensure!(
            [width, height]
                .into_iter()
                .all(|v| (256..=2048).contains(&v)),
            "width and height must be in 256..=2048"
        );
        ensure!(
            (1024..=DEFAULT_MIN_GENERATION_AREA).contains(&floor),
            "min_generation_area must be in 1024..={DEFAULT_MIN_GENERATION_AREA}"
        );
        let area = width * height;
        let resample = area < floor as usize;
        let size = if resample {
            // Match the H3 serving recipe: one common scale, then nearest patch
            // on each axis. Rounding can put the result just below the floor.
            let scale = (f64::from(floor) / area as f64).sqrt();
            let grid = |n: usize| (n as f64 * scale / 32.).round_ties_even() as usize * 32;
            (grid(width), grid(height))
        } else {
            (width.next_multiple_of(32), height.next_multiple_of(32))
        };
        Ok(Self {
            size,
            output: (width as u32, height as u32),
            resample,
        })
    }

    pub fn finish(&self, image: RgbImage) -> RgbImage {
        let (w, h) = self.output;
        if image.dimensions() == self.output {
            image
        } else if self.resample {
            imageops::resize(&image, w, h, imageops::FilterType::Lanczos3)
        } else {
            let x = (image.width() - w) / 2;
            let y = (image.height() - h) / 2;
            imageops::crop_imm(&image, x, y, w, h).to_image()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn area_and_alignment() -> Result<()> {
        assert_eq!(canvas(512, 512)?, (2048, 2048));
        assert_eq!(canvas(1000, 1500)?, (1664, 2496));
        assert_eq!(canvas(2048, 256)?, (5792, 736));
        assert_eq!(canvas(256, 2048)?, (736, 5792));
        assert_eq!(Canvas::new(512, 512, 1024 * 1024)?.size, (1024, 1024));
        assert_eq!(Canvas::new(512, 512, 512 * 512)?.size, (512, 512));
        assert_eq!(Canvas::new(1920, 1080, 1024)?.size, (1920, 1088));
        assert_eq!(Canvas::new(720, 1280, 1024)?.size, (736, 1280));
        for floor in [0, 1023, DEFAULT_MIN_GENERATION_AREA + 1, u32::MAX] {
            assert!(Canvas::new(512, 512, floor).is_err());
        }
        Ok(())
    }

    #[test]
    fn resize_preserves_edges_and_native_mode_crops() -> Result<()> {
        let ramp = |w, h| RgbImage::from_fn(w, h, |x, y| Rgb([(x / 2) as u8, (y / 2) as u8, 0]));
        let scaled = Canvas::new(257, 257, 512 * 512)?.finish(ramp(512, 512));
        assert_eq!(scaled.dimensions(), (257, 257));
        assert!(scaled[(0, 0)][0] < 2 && scaled[(256, 256)][1] > 253);
        let native = Canvas::new(257, 258, 1024)?.finish(ramp(288, 288));
        assert_eq!(native.dimensions(), (257, 258));
        assert_eq!(native[(0, 0)], Rgb([7, 7, 0]));
        Ok(())
    }
}
