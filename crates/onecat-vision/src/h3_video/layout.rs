// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3 Ref2VA resolution grid, temporal alignment, packed sequence layout,
//! 3D MM-RoPE coordinates, and dual-stream flow-matching schedule.

use anyhow::{Result, bail, ensure};
use std::collections::BTreeMap;

pub const CANVAS_MULTIPLE: usize = 32;
pub const BASE_SHORT_EDGE: usize = 768;
pub const MAX_CANVAS_PIXELS: usize = 768 * 1344;
pub const REF_IMAGE_MAX_SHORT_EDGE: usize = 2048;
pub const VIDEO_FPS: usize = 24;
pub const AUDIO_LATENT_FPS: usize = 40;
pub const AUDIO_SAMPLE_RATE: usize = 32_000;
pub const AUDIO_HOP_LENGTH: usize = 800;
pub const VIDEO_LATENT_CHANNELS: usize = 24;
pub const AUDIO_LATENT_CHANNELS: usize = 32;
pub const VIDEO_PATCH_DIM: usize = 96; // 24 * 1 * 2 * 2
pub const FRAME_PER_TOKEN: [usize; 5] = [1, 4, 4, 4, 4];
pub const FRAME_RESCALE: f64 = 5.0 / 3.0;
pub const VISUAL_COND_TIMESTEP: f32 = 0.999;
pub const AUDIO_COND_TIMESTEP: f32 = 1.0;

pub const DEFAULT_STEPS: usize = 8;
pub const DEFAULT_SHIFT_VIDEO: f32 = 6.0;
pub const DEFAULT_SHIFT_AUDIO: f32 = 3.0;

/// Supported Ref2VA reference image resizing policies (matches ComfyUI / LightX2V).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefImageSize {
    /// Scale down (never up) keeping aspect ratio so pixel area matches target canvas.
    #[default]
    Match,
    /// Preserve aspect ratio and scale down only if short edge exceeds 2048 px.
    Max,
}

const PIXEL_LADDER_16_9: &[(f64, (usize, usize))] = &[
    (0.2, (608, 352)),
    (0.3, (736, 416)),
    (0.4, (864, 480)),
    (0.5, (960, 544)),
    (0.6, (1056, 608)),
    (0.7, (1152, 640)),
    (0.8, (1216, 672)),
    (0.9, (1280, 736)),
    (0.98, (1344, 768)),
    (1.0, (1376, 768)),
    (1.2, (1504, 832)),
    (1.5, (1664, 928)),
    (1.8, (1824, 1024)),
    (2.0, (1920, 1088)),
];

pub fn parse_aspect_ratio(s: &str) -> Result<f64> {
    match s {
        "21:9" => Ok(21.0 / 9.0),
        "16:9" => Ok(16.0 / 9.0),
        "4:3" => Ok(4.0 / 3.0),
        "1:1" => Ok(1.0),
        "3:4" => Ok(3.0 / 4.0),
        "9:16" => Ok(9.0 / 16.0),
        "9:21" => Ok(9.0 / 21.0),
        _ => {
            bail!("unsupported aspect ratio '{s}' (expected 21:9, 16:9, 4:3, 1:1, 3:4, 9:16, 9:21)")
        }
    }
}

fn round_dim(v: f64) -> usize {
    let r = (v / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE;
    r.max(CANVAS_MULTIPLE)
}

/// Resolves `(width, height)` from `(megapixels, aspect_ratio)` matching `resolution_util.py`.
pub fn resolve_output_size(megapixels: f64, aspect_ratio: &str) -> Result<(usize, usize)> {
    ensure!(
        megapixels.is_finite() && megapixels > 0.0,
        "megapixels must be positive"
    );
    let ratio = parse_aspect_ratio(aspect_ratio)?;
    let nearest = PIXEL_LADDER_16_9
        .iter()
        .copied()
        .min_by(|a, b| {
            (a.0 - megapixels)
                .abs()
                .total_cmp(&(b.0 - megapixels).abs())
        })
        .unwrap_or((0.5, (960, 544)));
    if aspect_ratio == "16:9" && (nearest.0 - megapixels).abs() <= 1e-9 {
        return Ok(nearest.1);
    }
    if aspect_ratio == "9:16" && (nearest.0 - megapixels).abs() <= 1e-9 {
        return Ok((nearest.1.1, nearest.1.0));
    }
    if aspect_ratio == "21:9" && (megapixels - 0.5).abs() <= 1e-9 {
        return Ok((1088, 480));
    }
    if aspect_ratio == "9:21" && (megapixels - 0.5).abs() <= 1e-9 {
        return Ok((480, 1088));
    }
    let target_pixels = (nearest.1.0 * nearest.1.1) as f64;
    Ok((
        round_dim((target_pixels * ratio).sqrt()),
        round_dim((target_pixels / ratio).sqrt()),
    ))
}

pub fn validate_video_canvas(width: usize, height: usize) -> Result<(usize, usize)> {
    ensure!(
        width >= 256
            && height >= 256
            && width <= 2048
            && height <= 2048
            && width.is_multiple_of(CANVAS_MULTIPLE)
            && height.is_multiple_of(CANVAS_MULTIPLE),
        "video size must be multiples of 32 in 256..=2048, got {width}x{height}"
    );
    Ok((width, height))
}

/// Adapts a reference video frame size to the H3 768-short-edge / 768x1344 cap without upscaling.
pub fn adapt_ref_video_canvas(width: usize, height: usize) -> (usize, usize) {
    let ratio = width as f64 / height.max(1) as f64;
    let (mut nom_w, mut nom_h) = if ratio >= 1.0 {
        (BASE_SHORT_EDGE as f64 * ratio, BASE_SHORT_EDGE as f64)
    } else {
        (BASE_SHORT_EDGE as f64, BASE_SHORT_EDGE as f64 / ratio)
    };
    if nom_w * nom_h > MAX_CANVAS_PIXELS as f64 {
        let s = (MAX_CANVAS_PIXELS as f64 / (nom_w * nom_h)).sqrt();
        nom_w *= s;
        nom_h *= s;
    }
    let cw = round_dim(nom_w);
    let ch = round_dim(nom_h);
    if width * height < cw * ch {
        (round_dim(width as f64), round_dim(height as f64))
    } else {
        (cw, ch)
    }
}

/// Computes `(target_width, target_height)` for a reference image under `RefImageSize`.
pub fn resolve_ref_image_size(
    ref_w: usize,
    ref_h: usize,
    target_w: usize,
    target_h: usize,
    mode: RefImageSize,
) -> (usize, usize) {
    let scale = match mode {
        RefImageSize::Match => ((target_w * target_h) as f64
            / (ref_w.max(1) * ref_h.max(1)) as f64)
            .sqrt()
            .min(1.0),
        RefImageSize::Max => {
            (REF_IMAGE_MAX_SHORT_EDGE as f64 / ref_w.min(ref_h).max(1) as f64).min(1.0)
        }
    };
    (
        round_dim(ref_w as f64 * scale),
        round_dim(ref_h as f64 * scale),
    )
}

/// Snaps `frames` up to the H3 `17*k + 5` frame grid.
pub fn align_frame_count(frames: usize) -> usize {
    let mut n = frames.max(5);
    while n % 17 != 5 {
        n += 1;
    }
    n
}

pub fn video_latent_t(frame_count: usize) -> usize {
    if frame_count <= 5 {
        2
    } else {
        ((frame_count - 5) / 17) * 5 + 2
    }
}

/// Returns `(frame_count, latent_t, audio_t)` for a requested duration in seconds (at 24 FPS).
/// Canonical durations: 3s->73f(22lat), 5s->124f(37lat), 8s->192f(57lat),
/// 10s->243f(72lat), 15s->362f(107lat).
pub fn temporal_shape_from_seconds(seconds: f32) -> Result<(usize, usize, usize)> {
    ensure!(
        seconds.is_finite() && seconds > 0.2 && seconds <= 20.0,
        "duration must be in (0.2, 20.0] seconds, got {seconds}"
    );
    let raw_frames = (seconds * VIDEO_FPS as f32).round() as usize;
    Ok(temporal_shape_from_frames(raw_frames))
}

pub fn temporal_shape_from_frames(frames: usize) -> (usize, usize, usize) {
    let fc = align_frame_count(frames);
    let lt = video_latent_t(fc);
    let duration = fc as f64 / VIDEO_FPS as f64;
    let audio_t = (duration * AUDIO_LATENT_FPS as f64).round() as usize;
    (fc, lt, audio_t)
}

/// Flow-matching time shift mapping `sigma` from `from_shift` to `to_shift`.
pub fn time_shift_sigma(sigma: f32, from_shift: f32, to_shift: f32) -> f32 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    to_shift * base / (1.0 + (to_shift - 1.0) * base)
}

/// Returns `(video_sigmas, audio_sigmas)` of length `steps + 1`, descending from 1.0 to 0.0.
pub fn flow_schedules(steps: usize, shift_video: f32, shift_audio: f32) -> (Vec<f32>, Vec<f32>) {
    let mut sv = Vec::with_capacity(steps + 1);
    let mut sa = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let q = (steps - i) as f32 / steps as f32;
        sv.push(time_shift_sigma(q, 1.0, shift_video));
        sa.push(time_shift_sigma(q, 1.0, shift_audio));
    }
    (sv, sa)
}

/// Deterministic Gaussian noise (SplitMix64 + Box-Muller).
pub fn gaussian_noise(mut seed: u64, n: usize) -> Vec<f32> {
    let mut uniform = || {
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 32) as f64 + 0.5) / 4_294_967_296.0
    };
    let mut out = Vec::with_capacity(n);
    for _ in 0..n.div_ceil(2) {
        let r = (-2.0 * uniform().ln()).sqrt();
        let a = std::f64::consts::TAU * uniform();
        out.extend([(r * a.cos()) as f32, (r * a.sin()) as f32]);
    }
    out.truncate(n);
    out
}

#[derive(Debug, Clone)]
pub enum RefBlockSpec {
    Image {
        latent_h: usize,
        latent_w: usize,
    },
    Audio {
        audio_t: usize,
    },
    Video {
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
        audio_t: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentKind {
    Text,
    RefImg,
    RefAudio,
    Audio,
    Video,
}

impl SegmentKind {
    /// AdaLN modality tag: visual=0, text=1, audio=2 (matches ComfyUI `SEG_TAG`).
    pub fn modality_tag(self) -> usize {
        match self {
            Self::Text => 1,
            Self::RefImg | Self::Video => 0,
            Self::RefAudio | Self::Audio => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackedSegment {
    pub start: usize,
    pub end: usize,
    pub kind: SegmentKind,
}

#[derive(Debug, Clone)]
pub struct PackedLayout {
    pub seq_len: usize,
    pub text_len: usize,
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    pub audio_t: usize,
    pub segments: Vec<PackedSegment>,
    /// `[seq_len, 3]` `(t, h, w)` positions in f64 (matches ComfyUI `PackedLayout`).
    pub position_ids: Vec<[f64; 3]>,
    pub audio_range: (usize, usize),
    pub video_range: (usize, usize),
}

fn axis_from_sqrt_area(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / patch;
    (0..n)
        .map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) * 0.5) * 32.0)
        .collect()
}

fn frame_grid(h: usize, w: usize) -> (Vec<[f64; 2]>, (f64, f64)) {
    let area = ((h * w) as f64).sqrt();
    let ha = axis_from_sqrt_area(h, 2, area);
    let wa = axis_from_sqrt_area(w, 2, area);
    let mut grid = Vec::with_capacity(ha.len() * wa.len());
    for &hv in &ha {
        for &wv in &wa {
            grid.push([hv, wv]);
        }
    }
    let w_low = wa.first().copied().unwrap_or(0.0);
    let w_high = wa.last().copied().unwrap_or(0.0);
    (grid, (w_low, w_high))
}

fn video_t_spans(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] as f64)
        .collect()
}

fn push_video_grid(out: &mut Vec<[f64; 3]>, vt: usize, frame: &[[f64; 2]], origin: f64) {
    let spans = video_t_spans(vt);
    let mut t = origin;
    for (idx, &span) in spans.iter().enumerate() {
        if idx > 0 {
            t += spans[idx - 1];
        }
        let _ = span;
        for &[hv, wv] in frame {
            out.push([t, hv, wv]);
        }
    }
}

fn push_audio_grid(out: &mut Vec<[f64; 3]>, cursor: f64, t: usize, w_low: f64, w_high: f64) {
    for ch in 0..2 {
        let w = if ch == 0 { w_low } else { w_high };
        for i in 0..t {
            out.push([cursor + i as f64, 0.0, w]);
        }
    }
}

impl PackedLayout {
    pub fn build(
        text_len: usize,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
        audio_t: usize,
        refs: &[RefBlockSpec],
    ) -> Self {
        let (frame, target_audio_w) = frame_grid(latent_h, latent_w);
        let mut segments = Vec::new();
        let mut pos = Vec::new();

        // 1. Text tokens
        segments.push(PackedSegment {
            start: 0,
            end: text_len,
            kind: SegmentKind::Text,
        });
        for i in 0..text_len {
            pos.push([i as f64, 0.0, 0.0]);
        }

        // 2. Reference blocks in request order
        let mut row = text_len;
        let mut cursor = text_len as f64;
        for blk in refs {
            match *blk {
                RefBlockSpec::Image {
                    latent_h: rh,
                    latent_w: rw,
                } => {
                    let (r_frame, _) = frame_grid(rh, rw);
                    let n = r_frame.len();
                    for &[hv, wv] in &r_frame {
                        pos.push([cursor, hv, wv]);
                    }
                    segments.push(PackedSegment {
                        start: row,
                        end: row + n,
                        kind: SegmentKind::RefImg,
                    });
                    row += n;
                    cursor += 1.0;
                }
                RefBlockSpec::Audio { audio_t: rt } => {
                    if rt > 0 {
                        let n = rt * 2;
                        push_audio_grid(&mut pos, cursor, rt, target_audio_w.0, target_audio_w.1);
                        segments.push(PackedSegment {
                            start: row,
                            end: row + n,
                            kind: SegmentKind::RefAudio,
                        });
                        row += n;
                    }
                    cursor += rt as f64;
                }
                RefBlockSpec::Video {
                    latent_t: vt,
                    latent_h: rh,
                    latent_w: rw,
                    audio_t: rt,
                } => {
                    let (r_frame, r_audio_w) = frame_grid(rh, rw);
                    if rt > 0 {
                        let n = rt * 2;
                        push_audio_grid(&mut pos, cursor, rt, r_audio_w.0, r_audio_w.1);
                        segments.push(PackedSegment {
                            start: row,
                            end: row + n,
                            kind: SegmentKind::RefAudio,
                        });
                        row += n;
                    }
                    let n = vt * r_frame.len();
                    push_video_grid(&mut pos, vt, &r_frame, cursor);
                    segments.push(PackedSegment {
                        start: row,
                        end: row + n,
                        kind: SegmentKind::RefImg,
                    });
                    row += n;
                    let v_span: f64 = video_t_spans(vt).into_iter().sum();
                    cursor += (rt as f64).max(v_span);
                }
            }
        }

        // 3. Target audio
        let audio_start = row;
        if audio_t > 0 {
            let n = audio_t * 2;
            push_audio_grid(
                &mut pos,
                cursor,
                audio_t,
                target_audio_w.0,
                target_audio_w.1,
            );
            segments.push(PackedSegment {
                start: row,
                end: row + n,
                kind: SegmentKind::Audio,
            });
            row += n;
        }
        let audio_end = row;

        // 4. Target video (always last)
        let video_start = row;
        let n_video = latent_t * frame.len();
        push_video_grid(&mut pos, latent_t, &frame, cursor);
        segments.push(PackedSegment {
            start: row,
            end: row + n_video,
            kind: SegmentKind::Video,
        });
        row += n_video;
        let video_end = row;

        Self {
            seq_len: row,
            text_len,
            latent_t,
            latent_h,
            latent_w,
            audio_t,
            segments,
            position_ids: pos,
            audio_range: (audio_start, audio_end),
            video_range: (video_start, video_end),
        }
    }

    /// Computes `[seq_len, 48, 2]` `(cos, sin)` pairs for `DenseAttention` partial split-half RoPE.
    pub fn rope_angles(&self, inv_freq: &[f32]) -> Vec<f32> {
        let mut angles = Vec::with_capacity(self.seq_len * inv_freq.len() * 6);
        for &[t, h, w] in &self.position_ids {
            for coord in [t as f32, h as f32, w as f32] {
                for &freq in inv_freq {
                    let a = coord * freq;
                    angles.extend([a.cos(), a.sin()]);
                }
            }
        }
        angles
    }
}

/// Per-step AdaLN slot layout shared across all 50 DiT blocks and `final_layer`.
#[derive(Debug, Clone)]
pub struct StepModPlan {
    /// Distinct `(t_quantized_bits, modality_tag)` slots; each slot has 6 vectors in DiT blocks.
    pub slots: Vec<(f32, usize)>,
    /// Per-token slot index `[seq_len]` uploaded once per step (or invariant across steps!).
    pub row_slots: Vec<i32>,
    /// `t_v` and `t_a` for `final_layer`.
    pub t_video: f32,
    pub t_audio: f32,
}

impl StepModPlan {
    pub fn build(
        layout: &PackedLayout,
        text_token_tags: &[u8],
        sigma_v: f32,
        sigma_a: f32,
    ) -> Self {
        let t_v = 1.0 - sigma_v;
        let t_a = 1.0 - sigma_a;
        let seg_t = |kind: SegmentKind| -> f32 {
            match kind {
                SegmentKind::Text | SegmentKind::Video => t_v,
                SegmentKind::Audio => t_a,
                SegmentKind::RefImg => t_v.max(VISUAL_COND_TIMESTEP),
                SegmentKind::RefAudio => t_a.max(AUDIO_COND_TIMESTEP),
            }
        };

        let mut map: BTreeMap<(u32, usize), i32> = BTreeMap::new();
        let mut slots: Vec<(f32, usize)> = Vec::new();
        let mut intern = |t: f32, tag: usize| -> i32 {
            let key = (t.to_bits(), tag);
            if let Some(&idx) = map.get(&key) {
                idx
            } else {
                let idx = slots.len() as i32;
                slots.push((t, tag));
                map.insert(key, idx);
                idx
            }
        };

        let mut row_slots = vec![0i32; layout.seq_len];
        for seg in &layout.segments {
            let t = seg_t(seg.kind);
            if seg.kind == SegmentKind::Text && text_token_tags.len() == seg.end - seg.start {
                for (i, &tag) in text_token_tags.iter().enumerate() {
                    row_slots[seg.start + i] = intern(t, tag as usize);
                }
            } else {
                let slot = intern(t, seg.kind.modality_tag());
                row_slots[seg.start..seg.end].fill(slot);
            }
        }
        Self {
            slots,
            row_slots,
            t_video: t_v,
            t_audio: t_a,
        }
    }
}

/// Interpolates `t in [0, 1]` on the pruned `adaln_t_table [1025, 8]`.
pub fn interp_time_code(table: &[f32], t: f32) -> [f32; 8] {
    let knots = table.len() / 8;
    let pos = t.clamp(0.0, 1.0) * (knots - 1) as f32;
    let low = (pos.floor() as usize).min(knots - 2);
    let frac = pos - low as f32;
    std::array::from_fn(|i| {
        let a = table[low * 8 + i];
        let b = table[(low + 1) * 8 + i];
        a + (b - a) * frac
    })
}

/// Patchifies `[24, T, H, W]` -> `[T * (H/2) * (W/2), 96]` (exact match to `patchify_video`).
pub fn patchify_video_latent(latent: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let hp = h / 2;
    let wp = w / 2;
    let mut out = vec![0f32; t * hp * wp * VIDEO_PATCH_DIM];
    for ti in 0..t {
        for hi in 0..hp {
            for wi in 0..wp {
                let row = ((ti * hp + hi) * wp + wi) * VIDEO_PATCH_DIM;
                for c in 0..VIDEO_LATENT_CHANNELS {
                    for ph in 0..2 {
                        for pw in 0..2 {
                            let src = ((c * t + ti) * h + (hi * 2 + ph)) * w + (wi * 2 + pw);
                            out[row + c * 4 + ph * 2 + pw] = latent[src];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Unpatchifies `[T * (H/2) * (W/2), 96]` -> `[24, T, H, W]` (exact match to `unpatchify_video`).
pub fn unpatchify_video_latent(rows: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let hp = h / 2;
    let wp = w / 2;
    let mut out = vec![0f32; VIDEO_LATENT_CHANNELS * t * h * w];
    for ti in 0..t {
        for hi in 0..hp {
            for wi in 0..wp {
                let row = ((ti * hp + hi) * wp + wi) * VIDEO_PATCH_DIM;
                for c in 0..VIDEO_LATENT_CHANNELS {
                    for ph in 0..2 {
                        for pw in 0..2 {
                            let dst = ((c * t + ti) * h + (hi * 2 + ph)) * w + (wi * 2 + pw);
                            out[dst] = rows[row + c * 4 + ph * 2 + pw];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Packs audio `[32, 2, T]` -> `[2*T, 32]` channel-major (ch0 t0..T-1, ch1 t0..T-1).
pub fn pack_audio_latent(latent: &[f32], t: usize) -> Vec<f32> {
    let mut out = vec![0f32; 2 * t * AUDIO_LATENT_CHANNELS];
    for ch in 0..2 {
        for ti in 0..t {
            let row = (ch * t + ti) * AUDIO_LATENT_CHANNELS;
            for c in 0..AUDIO_LATENT_CHANNELS {
                out[row + c] = latent[(c * 2 + ch) * t + ti];
            }
        }
    }
    out
}

/// Unpacks audio `[2*T, 32]` -> `[32, 2, T]`.
pub fn unpack_audio_latent(rows: &[f32], t: usize) -> Vec<f32> {
    let mut out = vec![0f32; AUDIO_LATENT_CHANNELS * 2 * t];
    for ch in 0..2 {
        for ti in 0..t {
            let row = (ch * t + ti) * AUDIO_LATENT_CHANNELS;
            for c in 0..AUDIO_LATENT_CHANNELS {
                out[(c * 2 + ch) * t + ti] = rows[row + c];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_durations_match_h3_grid() -> Result<()> {
        assert_eq!(temporal_shape_from_seconds(3.0)?, (73, 22, 122));
        assert_eq!(temporal_shape_from_seconds(5.0)?, (124, 37, 207));
        assert_eq!(temporal_shape_from_seconds(8.0)?, (192, 57, 320));
        assert_eq!(temporal_shape_from_seconds(10.0)?, (243, 72, 405));
        assert_eq!(temporal_shape_from_seconds(15.0)?, (362, 107, 603));
        Ok(())
    }

    #[test]
    fn resolutions_and_aspect_ratios() -> Result<()> {
        assert_eq!(resolve_output_size(0.5, "16:9")?, (960, 544));
        assert_eq!(resolve_output_size(0.5, "9:16")?, (544, 960));
        assert_eq!(resolve_output_size(0.98, "16:9")?, (1344, 768));
        assert_eq!(resolve_output_size(0.5, "21:9")?, (1088, 480));
        assert_eq!(resolve_output_size(0.5, "1:1")?, (736, 736));
        Ok(())
    }

    #[test]
    fn flow_schedule_8step_endpoints() {
        let (sv, sa) = flow_schedules(8, 6.0, 3.0);
        assert_eq!(sv.len(), 9);
        assert_eq!(sv[0], 1.0);
        assert_eq!(sv[8], 0.0);
        assert_eq!(sa[0], 1.0);
        assert_eq!(sa[8], 0.0);
        assert!(sv.windows(2).all(|w| w[0] > w[1]));
        assert!(sa.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn patchify_and_audio_pack_roundtrip() {
        let v: Vec<f32> = (0..24 * 2 * 4 * 6).map(|i| i as f32).collect();
        let p = patchify_video_latent(&v, 2, 4, 6);
        assert_eq!(p.len(), 2 * 2 * 3 * 96);
        assert_eq!(unpatchify_video_latent(&p, 2, 4, 6), v);

        let a: Vec<f32> = (0..32 * 2 * 10).map(|i| i as f32).collect();
        let pa = pack_audio_latent(&a, 10);
        assert_eq!(unpack_audio_latent(&pa, 10), a);
    }

    #[test]
    fn packed_layout_ref2va_segments_and_slots() {
        let refs = vec![
            RefBlockSpec::Image {
                latent_h: 16,
                latent_w: 16,
            },
            RefBlockSpec::Video {
                latent_t: 7,
                latent_h: 16,
                latent_w: 16,
                audio_t: 40,
            },
        ];
        let layout = PackedLayout::build(12, 22, 34, 60, 122, &refs);
        let expected_seq = 12 + 64 + 80 + 7 * 64 + 244 + 22 * 17 * 30;
        assert_eq!(layout.seq_len, expected_seq);
        assert_eq!(layout.position_ids.len(), expected_seq);
        let tags = vec![1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1];
        let plan = StepModPlan::build(&layout, &tags, 0.9, 0.75);
        assert_eq!(plan.row_slots.len(), expected_seq);
        assert_eq!(plan.row_slots[2], plan.row_slots[layout.video_range.0]);
    }
}
