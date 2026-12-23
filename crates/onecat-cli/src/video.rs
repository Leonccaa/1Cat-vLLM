// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! CLI subcommand `onecat video`: MiniMax-H3 Ref2VA (8-step Turbo LoRA) video+audio generation.

use anyhow::{Context, Result, ensure};
use onecat_vision::h3_video::{
    DEFAULT_SHIFT_AUDIO, DEFAULT_SHIFT_VIDEO, DEFAULT_STEPS, Options, Pipeline, RefImageSize,
    VideoRequest, media, resolve_output_size, validate_video_canvas,
};
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args, Debug)]
pub(crate) struct VideoArgs {
    /// Model directory containing tokenizer.json, diffusion_models/, loras/, text_encoders/, vae/.
    #[arg(long)]
    model: PathBuf,
    /// Prompt describing the video & audio (use <Picture 1>, <Video 1>, <Audio 1> for references).
    #[arg(long)]
    prompt: String,
    /// Explicit WIDTHxHEIGHT (multiples of 32). Overrides --aspect-ratio / --megapixels.
    #[arg(long)]
    size: Option<String>,
    /// Aspect ratio (21:9, 16:9, 4:3, 1:1, 3:4, 9:16, 9:21).
    #[arg(long, default_value = "16:9")]
    aspect_ratio: String,
    /// Target megapixels (e.g. 0.4=864x480, 0.5=960x544, 0.98=1344x768).
    #[arg(long, default_value_t = 0.5)]
    megapixels: f64,
    /// Video duration in seconds (canonical: 3, 5, 8, 10, 15; snapped to 17k+5 frames @ 24fps).
    #[arg(long, default_value_t = 5.0)]
    duration: f32,
    /// Number of flow-matching denoising steps (default: 8 for Turbo 8-step LoRA).
    #[arg(long, default_value_t = DEFAULT_STEPS)]
    steps: usize,
    /// Video flow-matching shift (default: 6.0 for 768p 8-step Turbo).
    #[arg(long, default_value_t = DEFAULT_SHIFT_VIDEO)]
    shift_video: f32,
    /// Audio flow-matching shift (default: 3.0).
    #[arg(long, default_value_t = DEFAULT_SHIFT_AUDIO)]
    shift_audio: f32,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Reference image paths (repeatable, up to 9 images).
    #[arg(long)]
    ref_image: Vec<PathBuf>,
    /// Reference video paths (repeatable, up to 3 videos; paired soundtracks auto-extracted).
    #[arg(long)]
    ref_video: Vec<PathBuf>,
    /// Standalone reference audio paths (repeatable, up to 3 clips).
    #[arg(long)]
    ref_audio: Vec<PathBuf>,
    /// Reference image resize policy: `match` (default, target area) or `max` (2048px short edge).
    #[arg(long, default_value = "match")]
    ref_image_size: String,
    /// Use 2 GPUs (TP2 + packed INT8 weights) instead of 4 GPUs (TP4).
    #[arg(long)]
    compact: bool,
    /// Keep packed INT8 DiT weights on 4 GPUs (auto below 25 GiB free VRAM).
    #[arg(long, conflicts_with = "compact")]
    low_vram: bool,
    /// Override DiT checkpoint path.
    #[arg(long)]
    dit: Option<PathBuf>,
    /// Override Turbo LoRA checkpoint path.
    #[arg(long)]
    lora: Option<PathBuf>,
    /// Disable automatic Turbo LoRA loading.
    #[arg(long)]
    no_lora: bool,
    /// Use fast 24-layer Sol-H3-VAE decoder when present (`vae/minimax_h3_sol_vae_fp16.safetensors`).
    #[arg(long)]
    sol_vae: bool,
    /// Output MP4 path (companion `.wav` is written alongside).
    #[arg(long)]
    out: PathBuf,
}

fn parse_size(s: &str) -> Result<(usize, usize)> {
    let (w, h) = s.split_once('x').context("expected WIDTHxHEIGHT")?;
    validate_video_canvas(w.parse()?, h.parse()?)
}

pub(crate) fn run(args: VideoArgs) -> Result<()> {
    ensure!(!args.prompt.trim().is_empty(), "empty prompt");
    let (width, height) = if let Some(ref s) = args.size {
        parse_size(s)?
    } else {
        resolve_output_size(args.megapixels, &args.aspect_ratio)?
    };
    let ref_image_size = match args.ref_image_size.as_str() {
        "match" => RefImageSize::Match,
        "max" => RefImageSize::Max,
        other => anyhow::bail!("invalid --ref-image-size '{other}' (expected 'match' or 'max')"),
    };
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let t0 = Instant::now();
    let mut engine = Pipeline::load(
        &args.model,
        Options {
            two_devices: args.compact,
            low_vram: args.low_vram,
            dit_path: args.dit,
            lora_path: args.lora,
            no_lora: args.no_lora,
            sol_vae: args.sol_vae,
        },
    )?;
    println!(
        "{}",
        json!({
            "load_ms": t0.elapsed().as_secs_f64() * 1000.0,
            "devices": if args.compact { 2 } else { 4 },
            "packed": engine.packed_weights(),
            "lora": engine.lora_loaded(),
            "sol_vae": engine.uses_sol_vae(),
        })
    );

    let t_gen = Instant::now();
    let res = engine.generate(&VideoRequest {
        prompt: args.prompt,
        width,
        height,
        duration_secs: args.duration,
        steps: args.steps,
        shift_video: args.shift_video,
        shift_audio: args.shift_audio,
        seed: args.seed,
        ref_image_size,
        ref_images: args.ref_image,
        ref_videos: args.ref_video,
        ref_audios: args.ref_audio,
    })?;

    let wav_path = args.out.with_extension("wav");
    let t_mux = Instant::now();
    media::save_mp4_with_audio(
        &args.out,
        &wav_path,
        &res.frames_rgb8,
        res.width,
        res.height,
        &res.stereo_audio,
    )?;
    let mux_ms = t_mux.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{}",
        json!({
            "file": args.out,
            "wav": wav_path,
            "width": res.width,
            "height": res.height,
            "frames": res.num_frames,
            "duration_s": res.num_frames as f64 / 24.0,
            "seq_len": res.seq_len,
            "encode_ms": res.encode_ms,
            "steps_ms": res.steps_ms,
            "denoise_ms": res.denoise_ms,
            "video_decode_ms": res.video_decode_ms,
            "audio_decode_ms": res.audio_decode_ms,
            "mux_ms": mux_ms,
            "total_ms": t_gen.elapsed().as_secs_f64() * 1000.0,
        })
    );
    Ok(())
}
