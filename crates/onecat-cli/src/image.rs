// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use anyhow::{Context, Result, ensure};
use onecat_vision::h3_image::{DEFAULT_MIN_GENERATION_AREA, Options, Pipeline, canvas};
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args, Debug)]
pub(crate) struct ImageArgs {
    /// Directory containing tokenizer.json and the three H3 checkpoint subdirectories.
    #[arg(long)]
    model: PathBuf,
    /// Repeat this flag to run several prompts with one set of resident weights.
    #[arg(long, required = true)]
    prompt: Vec<String>,
    /// Preserve short prompts verbatim, disabling local composition hints.
    #[arg(long)]
    literal_prompt: bool,
    /// Comma-separated output WIDTHxHEIGHT sizes, 256 to 2048 px per side.
    #[arg(long,value_delimiter=',',default_value="1024x1024",value_parser=size)]
    size: Vec<(usize, usize)>,
    /// Minimum generation area in pixels before Lanczos resizing. Use 1024 for native speed and the original crop.
    #[arg(long, default_value_t = DEFAULT_MIN_GENERATION_AREA, value_parser = clap::value_parser!(u32).range(1024..=i64::from(DEFAULT_MIN_GENERATION_AREA)))]
    min_generation_area: u32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Repeat each shape with identical noise for latency and determinism checks.
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
    repeat: u32,
    /// Use two GPUs, with packed weights on each.
    #[arg(long)]
    compact: bool,
    /// Keep packed weights on four GPUs. Automatic below 25 GiB free per GPU.
    #[arg(long, conflicts_with = "compact")]
    low_vram: bool,
    /// Select the NVFP4 diffusion checkpoint (experimental).
    #[arg(long)]
    nvfp4_dit: bool,
    /// Select the NVFP4 AWQ text encoder (experimental).
    #[arg(long)]
    nvfp4_text: bool,
    /// Output directory for numbered PNG files.
    #[arg(long)]
    out: PathBuf,
}
fn size(v: &str) -> Result<(usize, usize)> {
    let (w, h) = v.split_once('x').context("expected WIDTHxHEIGHT")?;
    let shape = (w.parse()?, h.parse()?);
    canvas(shape.0, shape.1)?;
    Ok(shape)
}
pub(crate) fn run(args: ImageArgs) -> Result<()> {
    ensure!(
        args.prompt.iter().all(|s| !s.trim().is_empty()),
        "empty prompt"
    );
    std::fs::create_dir_all(&args.out)?;
    let start = Instant::now();
    let mut engine = Pipeline::with_options(
        &args.model,
        Options {
            two_devices: args.compact,
            low_vram: args.low_vram,
            nvfp4_dit: args.nvfp4_dit,
            nvfp4_text: args.nvfp4_text,
        },
    )?;
    println!(
        "{}",
        json!({"load_ms":ms(start),"devices":if args.compact{2}else{4},
            "packed":engine.packed_weights(),"nvfp4_dit":args.nvfp4_dit,"nvfp4_text":args.nvfp4_text})
    );
    for (p, prompt) in args.prompt.iter().enumerate() {
        let start = Instant::now();
        let cond = if args.literal_prompt {
            engine.encode_literal(prompt)?
        } else {
            engine.encode(prompt)?
        };
        println!(
            "{}",
            json!({"prompt_index":p,"tokens":cond.tokens(),
                "prepended_prefix":cond.prepended_prefix,"appended_suffix":cond.appended_suffix,"encode_ms":ms(start)})
        );
        for (shape, &(w, h)) in args.size.iter().enumerate() {
            for i in 0..args.repeat {
                let file = args
                    .out
                    .join(format!("p{p}-{shape}-{w}x{h}-s{}-{i}.png", args.seed));
                let start = Instant::now();
                let result = engine.render_with_min_area(
                    &cond,
                    w,
                    h,
                    args.seed,
                    args.min_generation_area,
                )?;
                let render_ms = ms(start);
                let mut output = std::io::BufWriter::new(
                    std::fs::File::create_new(&file)
                        .with_context(|| format!("create {}", file.display()))?,
                );
                onecat_vision::h3_image::save_png(&result.image, &mut output)?;
                println!(
                    "{}",
                    json!({"file":file,"width":w,"height":h,"canvas":result.canvas,"min_generation_area":args.min_generation_area,"repeat":i,"steps_ms":result.steps_ms,
                    "denoise_ms":result.denoise_ms,"decode_ms":result.decode_ms,"render_ms":render_ms,"with_png_ms":ms(start)})
                );
            }
        }
    }
    Ok(())
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
