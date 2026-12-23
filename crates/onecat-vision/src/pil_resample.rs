// SPDX-License-Identifier: Apache-2.0
//! Pillow's LANCZOS and BICUBIC resize, bit for bit. Muse-Glimmer's image processor resizes with
//! `PIL.Image.LANCZOS`, and its picture features move a long way with small pixel differences
//! (another Lanczos implementation, within 0.012 of Pillow per 8-bit channel on average, moved a
//! 2451-token picture's features to cosine 0.98 on average, Catmull-Rom to 0.977, bicubic to 0.87),
//! so the engine resizes exactly as Pillow does. Qwen's and Pixtral's processors use BICUBIC, whose
//! kernel widens with the reduction: sampling two pixels a side instead loses thin strokes of text.

/// Pictures and tables smaller than this many elements are not worth a thread.
const MIN_PER_THREAD: usize = 1 << 15;

/// Calls `f(first_row, rows)` on parts of `out`, which holds rows of `row` elements, from up to
/// eight threads. What each row gets must not depend on the others.
pub(crate) fn fill_rows<T: Send>(out: &mut [T], row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8)
        .min(out.len() / MIN_PER_THREAD);
    if threads < 2 || row == 0 {
        return f(0, out);
    }
    let rows = (out.len() / row).div_ceil(threads);
    std::thread::scope(|s| {
        for (i, part) in out.chunks_mut(rows * row).enumerate() {
            let f = &f;
            s.spawn(move || f(i * rows, part));
        }
    });
}

#[derive(Clone, Copy)]
enum Filter {
    Bicubic,
    Lanczos,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        fn sinc(x: f64) -> f64 {
            if x == 0.0 {
                1.0
            } else {
                let x = x * std::f64::consts::PI;
                x.sin() / x
            }
        }
        match self {
            Self::Bicubic => {
                const A: f64 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            Self::Lanczos if (-3.0..3.0).contains(&x) => sinc(x) * sinc(x / 3.0),
            Self::Lanczos => 0.0,
        }
    }
}

const PRECISION_BITS: u32 = 32 - 8 - 2;
const HALF: i32 = 1 << (PRECISION_BITS - 1);

/// Fixed-point weights of one axis: `(first input, count)` per output pixel, `ksize` weights each.
struct Coeffs {
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
    ksize: usize,
}

impl Coeffs {
    fn new(in_size: usize, out_size: usize, filter: Filter) -> Self {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = filter.support() * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = Vec::with_capacity(out_size);
        let mut weights = vec![0i32; out_size * ksize];
        let ss = 1.0 / filterscale;
        let mut k = vec![0f64; ksize];
        for xx in 0..out_size {
            let center = (xx as f64 + 0.5) * scale;
            // C casts truncate toward zero.
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
            let mut ww = 0.0;
            for (x, kx) in k.iter_mut().enumerate().take(xmax) {
                let w = filter.weight((x as f64 + xmin as f64 - center + 0.5) * ss);
                *kx = w;
                ww += w;
            }
            for (x, kx) in k.iter_mut().enumerate() {
                let v = if x < xmax && ww != 0.0 { *kx / ww } else { 0.0 };
                let f = v * f64::from(1u32 << PRECISION_BITS);
                weights[xx * ksize + x] = if v < 0.0 {
                    (-0.5 + f) as i32
                } else {
                    (0.5 + f) as i32
                };
                *kx = 0.0;
            }
            bounds.push((xmin, xmax));
        }
        Self {
            bounds,
            weights,
            ksize,
        }
    }

    /// First input and weights of output pixel `i`.
    fn at(&self, i: usize) -> (usize, &[i32]) {
        let (first, count) = self.bounds[i];
        (first, &self.weights[i * self.ksize..i * self.ksize + count])
    }
}

fn clip8(ss: i32) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Pillow's `Image.resize(..., Image.LANCZOS)` for 8-bit RGB, bit for bit.
pub fn pil_lanczos_rgb(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    resample(src, (in_w, in_h), (out_w, out_h), Filter::Lanczos)
}

/// Pillow's `Image.resize(..., Image.BICUBIC)` for 8-bit RGB, bit for bit.
pub fn pil_bicubic_rgb(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    resample(src, (in_w, in_h), (out_w, out_h), Filter::Bicubic)
}

/// `libImaging/Resample.c`: separable, horizontal pass first (only over the rows the vertical pass
/// reads), fixed-point coefficients with 22 fractional bits, each pass rounded and clipped to 8 bits.
fn resample(
    src: &[u8],
    (in_w, in_h): (usize, usize),
    (out_w, out_h): (usize, usize),
    filter: Filter,
) -> Vec<u8> {
    let vertical = (out_h != in_h).then(|| Coeffs::new(in_h, out_h, filter));
    // Rows the vertical pass reads.
    let (y0, y1) = vertical.as_ref().map_or((0, in_h), |v| {
        let (last, count) = v.bounds[out_h - 1];
        (v.bounds[0].0, last + count)
    });
    let read = &src[y0 * in_w * 3..y1 * in_w * 3];
    let row = out_w * 3;
    let cur = if out_w == in_w {
        read.to_vec()
    } else {
        let c = Coeffs::new(in_w, out_w, filter);
        let mut cur = vec![0u8; (y1 - y0) * row];
        fill_rows(&mut cur, row, |first, part| {
            for (y, dst) in part.chunks_exact_mut(row).enumerate() {
                let line = &read[(first + y) * in_w * 3..(first + y + 1) * in_w * 3];
                for (x, px) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let (xmin, k) = c.at(x);
                    let mut ss = [HALF; 3];
                    for (p, &w) in line[xmin * 3..].as_chunks::<3>().0.iter().zip(k) {
                        for (s, &v) in ss.iter_mut().zip(p) {
                            *s += i32::from(v) * w;
                        }
                    }
                    *px = ss.map(clip8);
                }
            }
        });
        cur
    };
    let Some(c) = vertical else {
        return cur;
    };
    let mut out = vec![0u8; out_h * row];
    fill_rows(&mut out, row, |first, part| {
        let mut ss = vec![0i32; row];
        for (y, dst) in part.chunks_exact_mut(row).enumerate() {
            let (ymin, k) = c.at(first + y);
            ss.fill(HALF);
            for (line, &w) in cur[(ymin - y0) * row..].chunks_exact(row).zip(k) {
                for (s, &v) in ss.iter_mut().zip(line) {
                    *s += i32::from(v) * w;
                }
            }
            for (d, &s) in dst.iter_mut().zip(&ss) {
                *d = clip8(s);
            }
        }
    });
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

    #[test]
    fn bicubic_matches_pillow() {
        // Pillow 12.2: Image.fromarray(src).resize((w, h), Image.BICUBIC)
        assert_eq!(
            pil_bicubic_rgb(&src(), 7, 5, 4, 6),
            vec![
                14, 19, 24, 76, 81, 86, 144, 149, 154, 206, 211, 216, 28, 33, 38, 92, 97, 102, 156,
                161, 165, 224, 229, 244, 38, 43, 48, 101, 106, 111, 167, 172, 184, 244, 249, 158,
                45, 50, 55, 111, 116, 121, 182, 187, 199, 186, 191, 100, 53, 58, 63, 123, 128, 133,
                198, 203, 207, 102, 107, 122, 59, 64, 69, 123, 128, 133, 202, 207, 212, 116, 121,
                126
            ]
        );
        assert_eq!(
            pil_bicubic_rgb(&src(), 7, 5, 10, 3),
            vec![
                3, 6, 11, 24, 29, 34, 55, 60, 65, 80, 85, 90, 104, 109, 114, 129, 134, 139, 154,
                159, 164, 184, 189, 194, 218, 223, 228, 240, 245, 250, 19, 24, 29, 45, 50, 55, 78,
                83, 88, 99, 104, 109, 129, 134, 139, 154, 159, 164, 174, 179, 184, 211, 216, 231,
                212, 217, 152, 197, 201, 56, 38, 43, 48, 59, 64, 69, 90, 95, 100, 117, 122, 127,
                146, 151, 156, 171, 176, 181, 194, 199, 204, 240, 245, 250, 129, 134, 139, 0, 0, 4
            ]
        );
    }

    /// Large enough for every pass to be shared among threads; the hashes are FNV-1a over Pillow
    /// 12.2's bytes.
    #[test]
    fn a_picture_shared_among_threads_matches_pillow() {
        let (w, h) = (331usize, 207usize);
        let mut a = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let v = x * x * 31 + y * 97 * (c + 1) + (x * y) % 251 + (x / 7) * (y / 5) * 13;
                    a.push((v % 256) as u8);
                }
            }
        }
        let fnv = |b: &[u8]| {
            b.iter().fold(14_695_981_039_346_656_037u64, |h, &v| {
                (h ^ u64::from(v)).wrapping_mul(1_099_511_628_211)
            })
        };
        assert_eq!(
            fnv(&pil_lanczos_rgb(&a, w, h, 140, 96)),
            0x398b_c3bf_51a9_f246
        );
        assert_eq!(
            fnv(&pil_lanczos_rgb(&a, w, h, 480, 300)),
            0x69e4_2296_531a_9600
        );
        assert_eq!(
            fnv(&pil_bicubic_rgb(&a, w, h, 140, 96)),
            0x566d_b381_d4e0_94d2
        );
        assert_eq!(
            fnv(&pil_bicubic_rgb(&a, w, h, 480, 300)),
            0x188c_e28f_b961_95fc
        );
    }
}
