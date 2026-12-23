// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Media I/O for MiniMax-H3 Video: pure-Rust image/WAV decoding & writing plus
//! `ffmpeg` subprocess bridge for reference video/audio ingestion and MP4 muxing.

use super::layout::{AUDIO_SAMPLE_RATE, VIDEO_FPS};
use anyhow::{Context, Result, bail, ensure};
use image::imageops::FilterType;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

pub struct LoadedImage {
    pub rgb_f32: Vec<f32>, // [H, W, 3] in [0, 1]
    pub width: usize,
    pub height: usize,
}

pub struct LoadedVideo {
    pub frames_rgb_f32: Vec<f32>, // [T, H, W, 3] in [0, 1]
    pub num_frames: usize,
    pub width: usize,
    pub height: usize,
    /// Optional stereo 32 kHz waveform `[2, L]` f32 in `[-1, 1]`.
    pub stereo_audio: Option<(Vec<f32>, usize)>,
}

pub fn load_image_rgb_f32(path: &Path) -> Result<LoadedImage> {
    let img = image::open(path)
        .with_context(|| format!("open reference image {}", path.display()))?
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let rgb_f32 = img.as_raw().iter().map(|&b| b as f32 / 255.0).collect();
    Ok(LoadedImage {
        rgb_f32,
        width: w,
        height: h,
    })
}

pub fn resize_rgb_f32_lanczos(
    src: &[f32],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<f32>> {
    if in_w == out_w && in_h == out_h {
        return Ok(src.to_vec());
    }
    let raw: Vec<u8> = src
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let img = image::RgbImage::from_raw(in_w as u32, in_h as u32, raw)
        .context("construct RgbImage for Lanczos resize")?;
    let resized = image::imageops::resize(&img, out_w as u32, out_h as u32, FilterType::Lanczos3);
    Ok(resized.as_raw().iter().map(|&b| b as f32 / 255.0).collect())
}

/// Resizes `num_frames` contiguous `[H, W, 3]` RGB frames in parallel across CPU cores.
pub fn resize_frames_rgb_f32_lanczos(
    src: &[f32],
    num_frames: usize,
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<f32>> {
    let f_in = in_w * in_h * 3;
    let f_out = out_w * out_h * 3;
    ensure!(src.len() >= num_frames * f_in, "short frame buffer");
    if in_w == out_w && in_h == out_h {
        return Ok(src[..num_frames * f_in].to_vec());
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(num_frames.max(1));
    let mut dst = vec![0f32; num_frames * f_out];
    let chunk_frames = num_frames.div_ceil(workers);
    std::thread::scope(|scope| -> Result<()> {
        let mut jobs = Vec::with_capacity(workers);
        for (wi, dst_chunk) in dst.chunks_mut(chunk_frames * f_out).enumerate() {
            let f0 = wi * chunk_frames;
            let count = dst_chunk.len() / f_out;
            let src_chunk = &src[f0 * f_in..(f0 + count) * f_in];
            jobs.push(scope.spawn(move || -> Result<()> {
                for i in 0..count {
                    let rf = resize_rgb_f32_lanczos(
                        &src_chunk[i * f_in..(i + 1) * f_in],
                        in_w,
                        in_h,
                        out_w,
                        out_h,
                    )?;
                    dst_chunk[i * f_out..(i + 1) * f_out].copy_from_slice(&rf);
                }
                Ok(())
            }));
        }
        for job in jobs {
            job.join()
                .map_err(|_| anyhow::anyhow!("frame resize worker failed"))??;
        }
        Ok(())
    })?;
    Ok(dst)
}

/// Probes `(width, height)` of a video file via `ffprobe`, falling back to `ffmpeg -i`.
fn probe_video_dims(path: &Path) -> Result<(usize, usize)> {
    if let Ok(out) = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
        ])
        .arg(path)
        .output()
        && out.status.success()
    {
        let line = String::from_utf8_lossy(&out.stdout);
        if let Some((ws, hs)) = line.trim().split_once('x')
            && let (Ok(w), Ok(h)) = (ws.parse::<usize>(), hs.parse::<usize>())
            && w > 0
            && h > 0
        {
            return Ok((w, h));
        }
    }
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-i"])
        .arg(path)
        .output()
        .context("run ffmpeg to probe video dimensions")?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    for line in stderr.lines() {
        if line.contains("Video:") {
            for tok in line.split([',', ' ']) {
                if let Some((ws, hs)) = tok.split_once('x')
                    && let (Ok(w), Ok(h)) = (ws.parse::<usize>(), hs.parse::<usize>())
                    && (16..=16384).contains(&w)
                    && (16..=16384).contains(&h)
                {
                    return Ok((w, h));
                }
            }
        }
    }
    bail!("failed to probe video dimensions for {}", path.display())
}

/// Decodes a reference video at 24 FPS RGB + optional 32 kHz stereo soundtrack via `ffmpeg`.
pub fn load_reference_video(path: &Path, max_frames: usize) -> Result<LoadedVideo> {
    let (w, h) = probe_video_dims(path)?;
    let v_out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &format!("fps={VIDEO_FPS}"),
            "-frames:v",
            &max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .context("run ffmpeg to decode reference video")?;
    ensure!(
        v_out.status.success(),
        "ffmpeg video decode failed: {}",
        String::from_utf8_lossy(&v_out.stderr)
    );
    let frame_bytes = w * h * 3;
    let num_frames = v_out.stdout.len() / frame_bytes;
    ensure!(
        num_frames >= 5,
        "reference video {} has only {num_frames} frames (need >= 5 at 24 fps)",
        path.display()
    );
    let frames_rgb_f32: Vec<f32> = v_out.stdout[..num_frames * frame_bytes]
        .iter()
        .map(|&b| b as f32 / 255.0)
        .collect();

    // Try extracting optional stereo audio at 32 kHz
    let max_secs = num_frames as f64 / VIDEO_FPS as f64;
    let stereo_audio = load_audio_stereo_32k_optional(path, Some(max_secs))?;

    Ok(LoadedVideo {
        frames_rgb_f32,
        num_frames,
        width: w,
        height: h,
        stereo_audio,
    })
}

/// Decodes any audio/video file's audio track into `[2, L]` 32 kHz f32 stereo.
pub fn load_audio_stereo_32k(path: &Path, max_secs: Option<f64>) -> Result<(Vec<f32>, usize)> {
    load_audio_stereo_32k_optional(path, max_secs)?
        .with_context(|| format!("no audio stream found in {}", path.display()))
}

fn load_audio_stereo_32k_optional(
    path: &Path,
    max_secs: Option<f64>,
) -> Result<Option<(Vec<f32>, usize)>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"]).arg(path);
    if let Some(secs) = max_secs {
        cmd.args(["-t", &format!("{secs:.4}")]);
    }
    cmd.args([
        "-vn",
        "-ac",
        "2",
        "-ar",
        &AUDIO_SAMPLE_RATE.to_string(),
        "-f",
        "f32le",
        "-",
    ]);
    let out = cmd.output().context("run ffmpeg to decode audio")?;
    if !out.status.success() || out.stdout.len() < 8 {
        return Ok(None);
    }
    let samples = out.stdout.len() / 8; // 2 channels * 4 bytes
    let mut stereo = vec![0f32; 2 * samples];
    for i in 0..samples {
        let l = f32::from_le_bytes([
            out.stdout[i * 8],
            out.stdout[i * 8 + 1],
            out.stdout[i * 8 + 2],
            out.stdout[i * 8 + 3],
        ]);
        let r = f32::from_le_bytes([
            out.stdout[i * 8 + 4],
            out.stdout[i * 8 + 5],
            out.stdout[i * 8 + 6],
            out.stdout[i * 8 + 7],
        ]);
        stereo[i] = l.clamp(-1.0, 1.0);
        stereo[samples + i] = r.clamp(-1.0, 1.0);
    }
    Ok(Some((stereo, samples)))
}

/// Writes a 32 kHz 16-bit stereo PCM WAV file (pure Rust, zero external deps).
pub fn save_wav_stereo_32k(path: &Path, stereo: &[f32]) -> Result<()> {
    ensure!(stereo.len().is_multiple_of(2), "invalid stereo buffer");
    let n = stereo.len() / 2;
    let data_bytes = (n * 4) as u32;
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?,
    );
    f.write_all(b"RIFF")?;
    f.write_all(&(36u32 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&2u16.to_le_bytes())?; // stereo
    f.write_all(&(AUDIO_SAMPLE_RATE as u32).to_le_bytes())?;
    f.write_all(&((AUDIO_SAMPLE_RATE * 4) as u32).to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    for i in 0..n {
        let l = (stereo[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (stereo[n + i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        f.write_all(&l.to_le_bytes())?;
        f.write_all(&r.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

/// Muxes RGB8 video frames (`[F, H, W, 3]`, 24 FPS) + stereo 32 kHz audio into `.mp4` via `ffmpeg`.
pub fn save_mp4_with_audio(
    mp4_path: &Path,
    wav_path: &Path,
    frames_rgb8: &[u8],
    width: usize,
    height: usize,
    stereo_audio: &[f32],
) -> Result<()> {
    save_wav_stereo_32k(wav_path, stereo_audio)?;
    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &VIDEO_FPS.to_string(),
            "-i",
            "-",
            "-i",
        ])
        .arg(wav_path)
        .args([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
        ])
        .arg(mp4_path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn ffmpeg for MP4 muxing")?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(frames_rgb8)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        bail!(
            "ffmpeg MP4 mux failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}
