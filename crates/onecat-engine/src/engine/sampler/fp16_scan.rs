// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A row of FP16 scores on the host: ordered keys, and scans that skip what has no word that counts.

/// Exact IEEE-754 binary16 -> binary32 decode (handles normals, subnormals, zero, inf, NaN).
#[inline]
pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[inline]
pub(super) fn fp16_finite_key(bits: u16) -> i16 {
    if (bits & 0x7C00) == 0x7C00 {
        i16::MIN
    } else if (bits & 0x8000) != 0 {
        -((bits & 0x7FFF) as i16)
    } else {
        bits as i16
    }
}

#[inline]
pub(super) fn key_to_f16_f32(key: i16) -> f32 {
    let bits = if key < 0 {
        0x8000u16 | ((-key) as u16)
    } else {
        key as u16
    };
    f16_bits_to_f32(bits)
}

#[inline]
pub(super) fn fp16_lower_bound_key(cut_f32: f32) -> i16 {
    if !cut_f32.is_finite() {
        return if cut_f32.is_sign_positive() {
            31744
        } else {
            -31743
        };
    }
    let (mut lo, mut hi) = (-31743i32, 31744i32);
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if key_to_f16_f32(mid as i16) < cut_f32 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    (lo - 1).clamp(-31743, 31744) as i16
}

/// Scores looked at together: most have no word that counts, which one number tells.
const SCAN: usize = 1024;

fn highest_key(scores: &[u16]) -> i16 {
    let highest = |high: i16, &bits: &u16| high.max(fp16_finite_key(bits));
    scores.iter().fold(i16::MIN, highest)
}

/// The highest key of a row and the first word that has it.
pub(super) fn best_word(logits_f16: &[u16]) -> (i16, i32) {
    let mut best = (i16::MIN, 0);
    for (part, scores) in logits_f16.chunks(SCAN).enumerate() {
        let key = highest_key(scores);
        if key > best.0 {
            let at = scores.iter().position(|&bits| fp16_finite_key(bits) == key);
            best = (key, (part * SCAN + at.unwrap_or(0)) as i32);
        }
    }
    best
}

/// Tells `each` the words of a row whose key is at least `least`, in their order.
pub(super) fn words_from(logits_f16: &[u16], least: i16, mut each: impl FnMut(i32, i16, u16)) {
    for (part, scores) in logits_f16.chunks(SCAN).enumerate() {
        if highest_key(scores) < least {
            continue;
        }
        for (at, &bits) in scores.iter().enumerate() {
            let key = fp16_finite_key(bits);
            if key >= least {
                each((part * SCAN + at) as i32, key, bits);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scan_in_parts_finds_what_one_over_every_word_finds() {
        // Every pattern of FP16 once, so NaN and both infinities too, then a row of ties.
        let every: Vec<u16> = (0..=u16::MAX).map(|i| i.wrapping_mul(40503)).collect();
        let ties = vec![0x4900u16; 3 * SCAN + 5];
        for row in [every, ties] {
            let keys: Vec<i16> = row.iter().map(|&bits| fp16_finite_key(bits)).collect();
            let highest = *keys.iter().max().unwrap();
            let first = keys.iter().position(|&key| key == highest).unwrap();
            assert_eq!(best_word(&row), (highest, first as i32));
            for least in [highest, highest - 300, -5, i16::MIN + 1] {
                let mut found = Vec::new();
                words_from(&row, least, |word, key, bits| found.push((word, key, bits)));
                let all = (0i32..).zip(&keys).zip(&row).map(|((w, &k), &b)| (w, k, b));
                let all: Vec<_> = all.filter(|&(_, key, _)| key >= least).collect();
                assert_eq!(found, all, "from {least}");
            }
        }
        assert_eq!(
            best_word(&[0x7E00, 0x7C00, 0xFC00]),
            (i16::MIN, 0),
            "no score"
        );
        assert_eq!(best_word(&[]), (i16::MIN, 0));
    }
}
