// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer 1.5 pictures on the host: token ids, the grid a picture is resized to, the resize
// itself (Pillow LANCZOS) and the layout the tower works in (patches in window order, RoPE angles,
// position-embedding corners, the pixel shuffle's source rows).

use anyhow::{Result, bail};
use onecat_weights::pack_muse_glimmer_vision::MuseGlimmerVisionMeta;

/// `<|patch|>`: one per merged vision token.
pub const MUSE_GLIMMER_IMAGE_TOKEN_ID: i32 = 200_092;
/// `<|image_start|>` / `<|image_end|>` around the patch tokens of one picture.
pub const MUSE_GLIMMER_IMAGE_START_TOKEN_ID: i32 = 200_080;
pub const MUSE_GLIMMER_IMAGE_END_TOKEN_ID: i32 = 200_081;
/// The HF processor's default cap on merged tokens per picture.
pub const MUSE_GLIMMER_MAX_IMAGE_TOKENS: usize = 4096;
pub const MUSE_GLIMMER_PATCH_SIZE: usize = 14;
pub const MUSE_GLIMMER_MERGE_SIZE: usize = 2;
/// The cap on merged tokens per picture: `ONECAT_GLIMMER_MAX_IMAGE_TOKENS`, else the HF default.
/// Read by the server (prompt expansion) and the model (scratch sizing) alike.
pub fn muse_glimmer_max_image_tokens() -> usize {
    std::env::var("ONECAT_GLIMMER_MAX_IMAGE_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 16)
        .map_or(MUSE_GLIMMER_MAX_IMAGE_TOKENS, |v| {
            v.min(4 * MUSE_GLIMMER_MAX_IMAGE_TOKENS)
        })
}

/// HF `smart_resize`: the grid of `cell = patch * merge` pixel cells closest to the picture's
/// aspect ratio with at most `max_tokens` cells. Returns `(cells_h, cells_w)`.
pub fn plan_muse_glimmer_grid(
    height: usize,
    width: usize,
    cell: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let (h, w) = (height as f64, width as f64);
    let mut ih = h / cell as f64;
    let mut iw = w / cell as f64;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt();
        iw = ih * ratio;
    }
    let mut best: Option<(usize, usize)> = None;
    let target = h / w;
    for ph in [ih.floor() as usize, ih.ceil() as usize] {
        for pw in [iw.floor() as usize, iw.ceil() as usize] {
            if ph < 1 || pw < 1 || ph * pw > max_tokens {
                continue;
            }
            let better = match best {
                None => true,
                Some((bh, bw)) => {
                    ((ph as f64 / pw as f64) - target).abs()
                        < ((bh as f64 / bw as f64) - target).abs()
                }
            };
            if better {
                best = Some((ph, pw));
            }
        }
    }
    best.unwrap_or(((ih.round() as usize).max(1), (iw.round() as usize).max(1)))
}

/// Resizes a picture to its grid the way the model's processor does (`PIL.Image.LANCZOS`, exactly).
pub fn resize_muse_glimmer(
    img: &crate::RgbImage,
    target_h: usize,
    target_w: usize,
) -> Result<crate::RgbImage> {
    if target_h == 0 || target_w == 0 {
        bail!("resize_muse_glimmer: target dims must be positive");
    }
    if img.height == target_h && img.width == target_w {
        return Ok(img.clone());
    }
    let out =
        crate::pil_resample::pil_lanczos_rgb(&img.data, img.width, img.height, target_w, target_h);
    crate::RgbImage::new(target_w, target_h, out)
}

/// Host-side layout of one picture: patches in window order and everything that follows from it.
pub(crate) struct PictureLayout {
    /// Raster patch index of each row, in window order.
    pub(crate) order: Vec<usize>,
    /// Window boundaries over the rows (prefix sums).
    pub(crate) cu_window: Vec<i32>,
    /// `[rows, half_head_dim]` RoPE angles' cos / sin.
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
    /// Bilinear position-embedding corners and weights per row.
    pub(crate) pos_idx: Vec<i32>,
    pub(crate) pos_w: Vec<f32>,
    /// Source row (window order) for each `(merged token, k)` of the pixel shuffle.
    pub(crate) shuffle_src: Vec<i32>,
}

pub(crate) fn layout_picture(gh: usize, gw: usize, m: &MuseGlimmerVisionMeta) -> PictureLayout {
    let win = m.pos_side; // window = pos_side * patch pixels = pos_side patches
    let n = gh * gw;
    let nwh = gh / win + 1;
    let nww = gw / win + 1;
    let mut order = Vec::with_capacity(n);
    let mut cu_window = vec![0i32];
    for wh in 0..nwh {
        for ww in 0..nww {
            let before = order.len();
            for r in wh * win..((wh + 1) * win).min(gh) {
                for c in ww * win..((ww + 1) * win).min(gw) {
                    order.push(r * gw + c);
                }
            }
            if order.len() > before {
                cu_window.push(order.len() as i32);
            }
        }
    }
    let mut row_of = vec![0usize; n];
    for (row, &p) in order.iter().enumerate() {
        row_of[p] = row;
    }

    let half = m.head_dim / 2;
    let quarter = half / 2;
    let inv: Vec<f64> = (0..quarter)
        .map(|j| 1.0 / m.rope_theta.powf((2 * j) as f64 / half as f64))
        .collect();
    let side = m.pos_side as f64;
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    let mut pos_idx = Vec::with_capacity(n * 4);
    let mut pos_w = Vec::with_capacity(n * 4);
    for &p in &order {
        let (r, c) = (p / gw, p % gw);
        // RoPE: first quarter by column (w), second by row (h); positions start at 1.
        for j in 0..half {
            let a = if j < quarter {
                (c + 1) as f64 * inv[j]
            } else {
                (r + 1) as f64 * inv[j - quarter]
            } as f32;
            cos.push(a.cos());
            sin.push(a.sin());
        }
        // grid_sample(align_corners=False, padding zeros) over the pos_side x pos_side table.
        let hg = ((r as f32 + 0.5) * (side as f32 / gh as f32)) - 0.5;
        let wg = ((c as f32 + 0.5) * (side as f32 / gw as f32)) - 0.5;
        let (hf, wf) = (hg.floor(), wg.floor());
        let (fh, fw) = (hg - hf, wg - wf);
        let s = m.pos_side as i64;
        let valid = |x: i64| x >= 0 && x < s;
        let clamp = |x: i64| x.clamp(0, s - 1);
        let (h0, w0) = (hf as i64, wf as i64);
        for (dh, dw, wt) in [
            (0i64, 0i64, (1.0 - fh) * (1.0 - fw)),
            (0, 1, (1.0 - fh) * fw),
            (1, 0, fh * (1.0 - fw)),
            (1, 1, fh * fw),
        ] {
            let (hh, ww) = (h0 + dh, w0 + dw);
            pos_idx.push((clamp(hh) * s + clamp(ww)) as i32);
            pos_w.push(if valid(hh) && valid(ww) { wt } else { 0.0 });
        }
    }

    let ms = m.merge_size;
    let mut shuffle_src = Vec::with_capacity(n);
    for bi in 0..gh / ms {
        for bj in 0..gw / ms {
            for di in 0..ms {
                for dj in 0..ms {
                    shuffle_src.push(row_of[(bi * ms + di) * gw + bj * ms + dj] as i32);
                }
            }
        }
    }
    PictureLayout {
        order,
        cu_window,
        cos,
        sin,
        pos_idx,
        pos_w,
        shuffle_src,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> MuseGlimmerVisionMeta {
        MuseGlimmerVisionMeta {
            hidden_size: 1536,
            intermediate_size: 8960,
            num_layers: 2,
            num_heads: 16,
            head_dim: 96,
            patch_size: 14,
            merge_size: 2,
            pos_side: 32,
            layer_is_window: vec![true, false],
            layer_norm_eps: 1e-5,
            rope_theta: 10000.0,
            out_hidden_size: 6144,
            projector_hidden_size: 4096,
            text_hidden_size: 6656,
            text_rms_eps: 1e-5,
            image_token_id: MUSE_GLIMMER_IMAGE_TOKEN_ID,
            tp_size: 4,
        }
    }

    #[test]
    fn smart_resize_matches_hf_examples() {
        // HF: 512x384 -> grid [28, 38] patches (14 x 19 cells), 640x320 -> [22, 44], 448x448 -> [32, 32].
        assert_eq!(plan_muse_glimmer_grid(384, 512, 28, 4096), (14, 19));
        assert_eq!(plan_muse_glimmer_grid(320, 640, 28, 4096), (11, 22));
        assert_eq!(plan_muse_glimmer_grid(448, 448, 28, 4096), (16, 16));
        // 1600x1200 -> [86, 114] patches.
        assert_eq!(plan_muse_glimmer_grid(1200, 1600, 28, 4096), (43, 57));
    }

    #[test]
    fn window_order_covers_every_patch_once() {
        let m = meta();
        let lay = layout_picture(80, 56, &m);
        let mut seen = lay.order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..80 * 56).collect::<Vec<_>>());
        // 80 rows -> windows of 32, 32, 16; 56 cols -> 32, 24.
        assert_eq!(lay.cu_window, vec![0, 1024, 1792, 2816, 3584, 4096, 4480]);
        assert_eq!(lay.shuffle_src.len(), 80 * 56);
        // First merged token takes raster patches 0, 1, 56, 57: all in the first window.
        assert_eq!(&lay.shuffle_src[..4], &[0, 1, 32, 33]);
    }
}
