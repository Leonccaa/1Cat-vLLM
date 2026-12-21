// SPDX-License-Identifier: Apache-2.0
//! Pillow's LANCZOS resize, bit for bit. Muse-Glimmer's image processor resizes with
//! `PIL.Image.LANCZOS`, and its picture features move a long way with small pixel differences
//! (another Lanczos implementation, within 0.012 of Pillow per 8-bit channel on average, moved a
//! 2451-token picture's features to cosine 0.98 on average, Catmull-Rom to 0.977, bicubic to 0.87),
//! so the engine resizes exactly as Pillow does.

/// Pillow's `Image.resize(..., Image.LANCZOS)` for 8-bit RGB, bit for bit (`libImaging/Resample.c`):
/// separable, horizontal pass first (only over the rows the vertical pass reads), fixed-point
/// coefficients with 22 fractional bits, each pass rounded and clipped to 8 bits.
pub fn pil_lanczos_rgb(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    const PRECISION_BITS: u32 = 32 - 8 - 2;
    fn lanczos(x: f64) -> f64 {
        fn sinc(x: f64) -> f64 {
            if x == 0.0 {
                1.0
            } else {
                let x = x * std::f64::consts::PI;
                x.sin() / x
            }
        }
        if (-3.0..3.0).contains(&x) {
            sinc(x) * sinc(x / 3.0)
        } else {
            0.0
        }
    }
    /// `(xmin, xsize)` per output pixel and `ksize` fixed-point weights per output pixel.
    fn coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = 3.0 * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = Vec::with_capacity(out_size);
        let mut kk = vec![0i32; out_size * ksize];
        let ss = 1.0 / filterscale;
        let mut k = vec![0f64; ksize];
        for xx in 0..out_size {
            let center = (xx as f64 + 0.5) * scale;
            // C casts truncate toward zero.
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
            let mut ww = 0.0;
            for (x, kx) in k.iter_mut().enumerate().take(xmax) {
                let w = lanczos((x as f64 + xmin as f64 - center + 0.5) * ss);
                *kx = w;
                ww += w;
            }
            for (x, kx) in k.iter_mut().enumerate() {
                let v = if x < xmax && ww != 0.0 { *kx / ww } else { 0.0 };
                let f = v * f64::from(1u32 << PRECISION_BITS);
                kk[xx * ksize + x] = if v < 0.0 {
                    (-0.5 + f) as i32
                } else {
                    (0.5 + f) as i32
                };
                *kx = 0.0;
            }
            bounds.push((xmin, xmax));
        }
        (bounds, kk, ksize)
    }
    fn clip8(ss: i64) -> u8 {
        (ss >> PRECISION_BITS).clamp(0, 255) as u8
    }
    let half = 1i64 << (PRECISION_BITS - 1);
    let need_h = out_w != in_w;
    let need_v = out_h != in_h;
    let (vb, vk, vks) = coeffs(in_h, out_h);
    // Rows the vertical pass reads.
    let (y0, y1) = if need_v {
        (vb[0].0, vb[out_h - 1].0 + vb[out_h - 1].1)
    } else {
        (0, in_h)
    };
    let mut cur: Vec<u8>;
    let cur_h;
    if need_h {
        let (hb, hk, hks) = coeffs(in_w, out_w);
        let rows = y1 - y0;
        cur = vec![0u8; rows * out_w * 3];
        for y in 0..rows {
            let row = &src[(y + y0) * in_w * 3..(y + y0 + 1) * in_w * 3];
            for (xx, &(xmin, xsize)) in hb.iter().enumerate() {
                let k = &hk[xx * hks..xx * hks + xsize];
                for c in 0..3 {
                    let mut ss = half;
                    for (x, &w) in k.iter().enumerate() {
                        ss += i64::from(row[(x + xmin) * 3 + c]) * i64::from(w);
                    }
                    cur[(y * out_w + xx) * 3 + c] = clip8(ss);
                }
            }
        }
        cur_h = rows;
    } else {
        cur = src[y0 * in_w * 3..y1 * in_w * 3].to_vec();
        cur_h = y1 - y0;
    }
    if !need_v {
        debug_assert_eq!(cur_h, out_h);
        return cur;
    }
    let mut out = vec![0u8; out_h * out_w * 3];
    for (yy, &(ymin, ysize)) in vb.iter().enumerate() {
        let k = &vk[yy * vks..yy * vks + ysize];
        let ymin = ymin - y0;
        for x in 0..out_w * 3 {
            let mut ss = half;
            for (y, &w) in k.iter().enumerate() {
                ss += i64::from(cur[(y + ymin) * out_w * 3 + x]) * i64::from(w);
            }
            out[yy * out_w * 3 + x] = clip8(ss);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src() -> Vec<u8> {
        let mut a = Vec::with_capacity(7 * 5 * 3);
        for y in 0..5usize {
            for x in 0..7usize {
                for c in 0..3usize {
                    a.push(((x * 37 + y * 11 + c * 5 + (x * y * 13) % 17) % 256) as u8);
                }
            }
        }
        a
    }

    #[test]
    fn matches_pillow_upscale_and_downscale() {
        // Pillow 12.3: Image.fromarray(src).resize((w, h), Image.LANCZOS)
        let up_h: Vec<u8> = vec![
            13, 18, 23, 76, 81, 86, 144, 149, 155, 207, 212, 215, 26, 31, 36, 91, 96, 102, 156,
            161, 163, 221, 226, 249, 38, 43, 48, 103, 108, 109, 166, 171, 190, 252, 255, 158, 43,
            48, 53, 110, 115, 117, 185, 190, 208, 186, 191, 92, 52, 57, 62, 119, 124, 130, 208,
            213, 215, 98, 103, 126, 58, 63, 68, 119, 124, 129, 211, 216, 221, 118, 123, 126,
        ];
        assert_eq!(pil_lanczos_rgb(&src(), 7, 5, 4, 6), up_h);
        let up_w: Vec<u8> = vec![
            2, 6, 11, 23, 28, 33, 58, 63, 68, 80, 85, 90, 104, 109, 114, 127, 132, 137, 154, 159,
            164, 180, 185, 190, 222, 227, 232, 245, 251, 255, 19, 24, 29, 43, 48, 53, 80, 85, 90,
            100, 105, 110, 131, 136, 141, 153, 158, 161, 174, 179, 186, 213, 218, 244, 213, 218,
            149, 197, 201, 54, 39, 44, 49, 57, 62, 67, 91, 96, 101, 118, 123, 128, 147, 152, 157,
            167, 172, 177, 196, 201, 206, 255, 255, 255, 121, 126, 131, 0, 0, 0,
        ];
        assert_eq!(pil_lanczos_rgb(&src(), 7, 5, 10, 3), up_w);
        assert_eq!(pil_lanczos_rgb(&src(), 7, 5, 7, 5), src());
    }
}
