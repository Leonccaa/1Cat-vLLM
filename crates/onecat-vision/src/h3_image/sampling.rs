// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

// Distilled grid in the pruned checkpoint. Each step selects a different
// velocity head. Later heads store offsets relative to the first.
pub(super) const SIGMA: [f32; 7] = [1., 0.9675237, 0.8875485, 0.75, 0.5327739, 0.23200887, 0.];

pub(super) fn time_codes(table: &[f32]) -> Result<Vec<[f32; 8]>> {
    ensure!(table.len() == 1025 * 8, "expected 1025 knots");
    Ok(SIGMA[..6]
        .iter()
        .map(|sigma| {
            let pos = (1. - sigma) * 1024.;
            let low = (pos as usize).min(1023);
            std::array::from_fn(|i| {
                let a = table[low * 8 + i];
                a + (table[(low + 1) * 8 + i] - a) * (pos - low as f32)
            })
        })
        .collect())
}

pub(super) fn coordinates(text: usize, w: usize, h: usize, inv: &[f32]) -> Vec<f32> {
    let area = ((w * h) as f64).sqrt();
    let axis = |i: usize, n: usize| (32. * (i as f64 / area + (1. - n as f64 / area) * 0.5)) as f32;
    let mut angles = Vec::with_capacity((text + w * h) * 96);
    for p in 0..text + w * h {
        let pos = if p < text {
            [p as f32, 0., 0.]
        } else {
            let j = p - text;
            [text as f32, axis(j / w, h), axis(j % w, w)]
        };
        for v in pos {
            for freq in inv {
                let a = v * freq;
                angles.extend([a.cos(), a.sin()]);
            }
        }
    }
    angles
}

// SplitMix64 + Box-Muller in packed patch order. The seed is local to RT.
pub(super) fn noise(mut seed: u64, n: usize) -> Vec<f32> {
    let mut uniform = || {
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 32) as f64 + 0.5) / 4294967296.
    };
    let mut out = Vec::with_capacity(n);
    for _ in 0..n.div_ceil(2) {
        let r = (-2. * uniform().ln()).sqrt();
        let a = std::f64::consts::TAU * uniform();
        out.extend([(r * a.cos()) as f32, (r * a.sin()) as f32]);
    }
    out.truncate(n);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_policy_preserves_precision() {
        let options = Options::default();
        assert!(!pack_weights(options, 25 << 30));
        assert!(pack_weights(options, 16 << 30));
        assert!(pack_weights(
            Options {
                two_devices: true,
                ..options
            },
            32 << 30
        ));
        assert!(pack_weights(
            Options {
                low_vram: true,
                ..options
            },
            32 << 30
        ));
        assert!(!options.nvfp4_dit && !options.nvfp4_text);
    }
    #[test]
    fn composition_hint_is_limited_to_short_subjects() {
        assert!(subject_hint("猫", 1).1.starts_with('，'));
        assert!(subject_hint("A cat", 2).1.starts_with(". "));
        assert!(subject_hint("猫。", 2).1.starts_with('主'));
        assert!(subject_hint("cat.", 2).1.starts_with(' '));
        for text in [
            "",
            "<|endoftext|>",
            "?",
            "123",
            "“ORBIT”",
            "cat, dog",
            "a\nb",
        ] {
            assert_eq!(subject_hint(text, 1), ("", ""));
        }
        assert_eq!(subject_hint("a detailed picture of cats", 5), ("", ""));
        assert_eq!(subject_hint("sunset", 2).0, "A detailed image of ");
        assert!(subject_hint("blue vase", 2).1.contains("fully visible"));
        assert_eq!(subject_hint("“OPEN”", 3), ("", ""));
    }
    #[test]
    fn shape_and_noise_contract() {
        for (w, h) in [
            (512, 512),
            (1024, 1024),
            (768, 1344),
            (1344, 768),
            (2048, 2048),
        ] {
            assert!(canvas(w, h).is_ok());
        }
        assert_eq!(canvas(1920, 1080).ok(), Some((2720, 1536)));
        assert_eq!(canvas(720, 1280).ok(), Some((1536, 2720)));
        for w in [0, 255, 2050, usize::MAX] {
            assert!(canvas(w, 1024).is_err());
        }
        let a = noise(7, 100_001);
        assert_eq!(a, noise(7, a.len()));
        assert_ne!(a, noise(8, a.len()));
        assert!((a.iter().sum::<f32>() / a.len() as f32).abs() < 0.01);
        assert!((a.iter().map(|v| v * v).sum::<f32>() / a.len() as f32 - 1.).abs() < 0.02);
    }
    #[test]
    fn schedule_interpolates_and_has_correct_velocity_sign() -> Result<()> {
        let table: Vec<_> = (0..1025 * 8).map(|i| (i / 8) as f32 / 1024.).collect();
        let t = time_codes(&table)?;
        assert_eq!(t.len(), 6);
        for (i, code) in t.iter().enumerate() {
            assert_eq!(code, &[1. - SIGMA[i]; 8]);
        }
        assert!(SIGMA.windows(2).all(|s| s[0] > s[1]));
        assert_eq!(SIGMA[6], 0.);
        Ok(())
    }
    #[test]
    fn text_then_centered_rectangular_grid() {
        let a = coordinates(2, 8, 2, &[1.]);
        assert_eq!(a.len(), 18 * 6);
        assert_eq!(&a[0..6], &[1., 0., 1., 0., 1., 0.]);
        let angle = |t: f32| [t.cos(), t.sin()];
        assert_eq!(&a[12..14], &angle(2.));
        assert_eq!(&a[14..16], &angle(8.));
        assert_eq!(&a[16..18], &angle(-16.));
        assert_eq!(&a[22..24], &angle(-8.));
    }
}
