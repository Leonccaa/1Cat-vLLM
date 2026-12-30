// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Online throughput calibration for interactive PP verify widths and mixed-decode FIFO overlap.
// Calibration uses delivered sequence tokens per elapsed batch second and excludes mixed widths,
// ordinary subsets, and prefill drains.

#[derive(Debug, Clone, Copy, Default)]
struct Sample {
    tokens: usize,
    seconds: f64,
    rounds: u32,
}

#[derive(Default)]
pub(crate) struct RoundPrices {
    cells: [[Sample; 4]; 8],
}

pub(super) fn overlap_standard(enabled: bool, verify: usize, ordinary: usize, clean: bool) -> bool {
    enabled && clean && verify > 0 && (1..=3).contains(&ordinary)
}

impl RoundPrices {
    pub(crate) fn observe(&mut self, widths: &[usize], tokens: usize, seconds: f64) {
        let Some(&vk) = widths.first() else { return };
        let Some(row) = self.cells.get_mut(widths.len() - 1) else {
            return;
        };
        if !(3..=6).contains(&vk)
            || !widths.iter().all(|&v| v == vk)
            || tokens < widths.len()
            || !seconds.is_finite()
            || !(0.001..0.25).contains(&seconds)
        {
            return;
        }
        let sample = &mut row[vk - 3];
        // Retain an approximately 64-step moving window once calibrated.
        if sample.rounds >= 64 {
            sample.rounds /= 2;
            sample.tokens /= 2;
            sample.seconds *= 0.5;
        }
        sample.rounds += 1;
        sample.tokens += tokens;
        sample.seconds += seconds;
    }

    pub(super) fn select(&self, batch: usize, fallback: usize, enabled: bool) -> usize {
        if !enabled || !(1..=8).contains(&batch) {
            return fallback;
        }
        let row = &self.cells[batch - 1];
        // Start with the existing width. Narrow only for low yield. All candidate
        // verify widths have pre-captured graphs for the target microbatches.
        let base = fallback.clamp(3, 6) - 3;
        if row[base].rounds < 12
            || row[base].tokens * 10 >= (row[base].rounds as usize) * batch * (base + 3) * 7
        {
            return fallback;
        }
        let mut best = base;
        for i in (0..base).rev() {
            if row[i].rounds < 12 {
                return i + 3;
            }
            if row[i].tokens as f64 * row[best].seconds
                > 1.05 * row[best].tokens as f64 * row[i].seconds
            {
                best = i;
            }
        }
        best + 3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrate_only_homogeneous_steps() {
        let mut prices = RoundPrices::default();
        for _ in 0..16 {
            prices.observe(&[6, 0], 3, 0.03);
            prices.observe(&[6, 4], 4, 0.03);
            prices.observe(&[6, 6], 6, f64::NAN);
        }
        assert_eq!(prices.select(2, 6, true), 6);
        for _ in 0..12 {
            prices.observe(&[6, 6], 6, 0.06);
        }
        assert_eq!(prices.select(2, 6, true), 5);
        for _ in 0..12 {
            prices.observe(&[5, 5], 6, 0.045);
            prices.observe(&[4, 4], 6, 0.040);
            prices.observe(&[3, 3], 4, 0.035);
        }
        assert_eq!(prices.select(2, 6, true), 4);
        assert_eq!(prices.select(2, 6, false), 6);
        assert_eq!(prices.select(1, 6, true), 6);
    }

    #[test]
    fn fifo_overlap_requires_disjoint_clean_work() {
        assert!(overlap_standard(true, 1, 1, true));
        for (v, p) in [(0, 1), (1, 0), (1, 4)] {
            assert!(!overlap_standard(true, v, p, true));
        }
        assert!(!overlap_standard(false, 1, 1, true));
        assert!(!overlap_standard(true, 1, 1, false));
    }
}
