// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3-Image six-step text-to-image inference for the Comfy-Org
//! pruned ConvRot and NVFP4 checkpoints. Device IDs are relative to CUDA_VISIBLE_DEVICES.
mod block;
mod decoder;
mod group;
mod sampling;
mod weights;
mod workspace;
use anyhow::{Context, Result, ensure};
use block::{Block, Stage, Work, modulation};
use decoder::Decoder;
use group::Group;
use onecat_ops::{
    DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, Session, dense_vision::Segment,
    mem,
};
use onecat_weights::{
    RawSafetensorsStore as Store, RawStDtype, bf16_to_f16, f16_to_f32, f32_to_f16,
};
use sampling::{SIGMA, coordinates, noise, time_codes};
use std::cell::Cell;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;
use weights::{Linear, Loader, read, upload, write};
use workspace::ImageBuffers;

// The unnormalized layer-50 states can overflow FP16 at condition_proj.
// Store the complete refiner and DiT residuals in units of 4096. Each residual
// branch has the same GEMM scale, and RMSNorm epsilon follows its variance.
const VALUE_SCALE: f32 = 1. / 128.;
const REF_SCALE: f32 = 1. / 4096.;
const REF_EPS: f32 = 1e-5 * REF_SCALE * REF_SCALE;
const H: usize = 5376;
const TEXT: usize = 5120;
const PATCH: usize = 96;

fn half_vec(x: &[f32]) -> Vec<u16> {
    x.iter().copied().map(f32_to_f16).collect()
}

fn check_finite(values: &[u16], stage: &str) -> Result<()> {
    ensure!(
        values.iter().all(|v| v & 0x7c00 != 0x7c00),
        "non-finite {stage} output"
    );
    Ok(())
}

/// The model's precision is explicit. GPU capacity only chooses where the
/// exact dequantization happens, never a different checkpoint.
#[derive(Default, Clone, Copy)]
pub struct Options {
    pub two_devices: bool,
    pub low_vram: bool,
    pub nvfp4_text: bool,
    pub nvfp4_dit: bool,
}

fn pack_weights(options: Options, free_bytes: u64) -> bool {
    // A fully expanded 4-way run peaks at about 24 GiB per device for 2K.
    options.two_devices || options.low_vram || free_bytes < (25 << 30)
}

/// Four devices split DiT heads and MLP channels. In low-memory mode each
/// GPU retains packed weights and reuses projection scratch space.
pub struct Pipeline {
    tokenizer: Tokenizer,
    packed: bool,
    cache: Cell<Option<ImageBuffers>>,
    te_file: Store,
    te: Group,
    dit: Group,
    decoder: Vec<Decoder>,
    cond: Linear,
    refine: Vec<Block>,
    refine_norm: Buffer,
    inv: Vec<f32>,
    project: Linear,
    final_norm: Buffer,
    final_mod: Vec<Buffer>,
    heads: Vec<Linear>,
    // Device allocations refer to their owner session until they are dropped.
    sessions: Vec<Session>,
}

/// A reusable embedding for a single, unpadded text prompt.
pub struct Conditioning {
    hidden: Vec<u16>,
    pub prepended_prefix: &'static str,
    pub appended_suffix: &'static str,
}

// Bare subjects can produce unrelated poster text, even with punctuation.
// Limit local composition hints to very short English and Chinese phrases.
fn subject_hint(prompt: &str, tokens: usize) -> (&'static str, &'static str) {
    let text = prompt.trim();
    let phrase = text.strip_suffix(['.', '。']).unwrap_or(text);
    let han = |c: char| matches!(c, '\u{3400}'..='\u{9fff}');
    if !(1..=4).contains(&tokens)
        || !phrase.chars().any(char::is_alphabetic)
        || !phrase
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == ' ' || han(c))
    {
        return ("", "");
    }
    let (prefix, suffix) = if phrase.chars().any(han) {
        ("", "，主体清晰可见，细节丰富，构图自然，背景简洁。")
    } else {
        (
            "A detailed image of ",
            ". Natural lighting, fine details, harmonious colors and a balanced composition, with clear focus on the main theme.",
        )
    };
    if phrase == text {
        (prefix, suffix)
    } else {
        (prefix, suffix.trim_start_matches(['.', '，']))
    }
}

impl Conditioning {
    pub fn tokens(&self) -> usize {
        self.hidden.len() / H
    }
}

pub struct Render {
    pub image: image::RgbImage,
    pub steps_ms: Vec<f64>,
    pub denoise_ms: f64,
    pub decode_ms: f64,
}
fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

impl Pipeline {
    pub fn load(root: &Path, compact: bool) -> Result<Self> {
        Self::with_options(
            root,
            Options {
                two_devices: compact,
                ..Options::default()
            },
        )
    }

    pub fn packed_weights(&self) -> bool {
        self.packed
    }

    pub fn with_options(root: &Path, options: Options) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(
            tokenizer.get_truncation().is_none() && tokenizer.get_padding().is_none(),
            "expected unpadded H3 tokenizer without truncation"
        );
        let te_file = Store::open(&root.join(if options.nvfp4_text {
            "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        } else {
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        }))?;
        let dit_file = Store::open(&root.join(if options.nvfp4_dit {
            "diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors"
        } else {
            "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"
        }))?;
        let vae = Store::open(&root.join("vae/minimax_h3_image_vae_fp16.safetensors"))?;
        let count = if options.two_devices { 2 } else { 4 };
        let mut free = u64::MAX;
        for id in 0..count {
            free = free.min(onecat_ops::device_query(id)?.free_vram_bytes);
        }
        let compact = pack_weights(options, free);
        let mut sessions = (0..count)
            .map(Session::new)
            .collect::<Result<Vec<_>, _>>()?;
        let start = usize::from(options.two_devices);
        let te = Group::load(
            &mut sessions,
            &te_file,
            true,
            &[],
            compact,
            options.nvfp4_text,
        )
        .context("text encoder")?;
        let first = &sessions[start];
        first.bind_thread()?;
        let l = Loader {
            s: first,
            file: &dit_file,
            compact,
            nvfp4: options.nvfp4_dit,
        };
        let times = time_codes(&l.floats("adaln_t_table", &[1025, 8])?)?;
        let inv = l.floats("rope.inv_freq", &[16])?;
        let cond = l.residual_projection("condition_proj", TEXT, H)?;
        let refine = (0..2)
            .map(|i| Block::load(&l, Stage::Refine, i, &[]))
            .collect::<Result<_>>()?;
        let refine_norm = l.halves("token_refiner.final_norm.weight", &[H])?;
        let project = l.residual_projection("video_patch_proj", PATCH, H)?;
        let dit = Group::load(
            &mut sessions,
            &dit_file,
            false,
            &times,
            compact,
            options.nvfp4_dit,
        )
        .context("diffusion transformer")?;
        let last = &sessions[sessions.len() - 1];
        last.bind_thread()?;
        let l = Loader {
            s: last,
            file: &dit_file,
            compact,
            nvfp4: options.nvfp4_dit,
        };
        let final_norm = l.halves("final_layer.norm.weight", &[H])?;
        let final_mod = modulation(&l, "final_layer", &times, 2)?;
        let w = l.floats("final_layer.video_out.weight", &[6 * PATCH, H])?;
        let b = l.floats("final_layer.video_out.bias", &[6 * PATCH])?;
        let heads = (0..6)
            .map(|i| {
                let combine = |v: &[f32], size: usize| -> Vec<f32> {
                    (0..size)
                        .map(|j| v[j] + if i == 0 { 0. } else { v[i * size + j] })
                        .collect()
                };
                Linear::from_float(last, &combine(&w, PATCH * H), &combine(&b, PATCH))
            })
            .collect::<Result<_>>()?;
        let decoder = sessions
            .iter()
            .map(|s| {
                s.bind_thread()?;
                Decoder::load(&Loader {
                    s,
                    file: &vae,
                    compact: false,
                    nvfp4: false,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            tokenizer,
            packed: compact,
            cache: Cell::default(),
            te_file,
            te,
            dit,
            decoder,
            cond,
            refine,
            refine_norm,
            inv,
            project,
            final_norm,
            final_mod,
            heads,
            sessions,
        })
    }
    pub fn encode(&self, prompt: &str) -> Result<Conditioning> {
        self.encode_inner(prompt, false)
    }
    /// Use the exact text, bypassing composition hints for short subjects.
    pub fn encode_literal(&self, prompt: &str) -> Result<Conditioning> {
        self.encode_inner(prompt, true)
    }
    fn encode_inner(&self, prompt: &str, literal: bool) -> Result<Conditioning> {
        ensure!(!prompt.trim().is_empty(), "empty prompt");
        let tokenize = |p: &str| {
            self.tokenizer
                .encode(p, false)
                .map_err(|e| anyhow::anyhow!("{e}"))
        };
        let mut encoded = tokenize(prompt)?;
        let (prepended_prefix, appended_suffix) = if literal {
            ("", "")
        } else {
            subject_hint(prompt, encoded.len())
        };
        if !appended_suffix.is_empty() || !prepended_prefix.is_empty() {
            encoded = tokenize(&format!("{prepended_prefix}{prompt}{appended_suffix}"))?;
        }
        let n = encoded.len();
        ensure!((1..=4096).contains(&n), "prompt must have 1..4096 tokens");
        // Leave room for the quadratic workspace of a long text encoder run.
        if n > 512 {
            self.cache.set(None);
        }
        let key = "model.embed_tokens.weight";
        let m = self.te_file.meta(key).context("missing embedding table")?;
        ensure!(
            m.shape == [151936, TEXT] && matches!(m.dtype, RawStDtype::Bf16 | RawStDtype::I8),
            "unexpected embedding table"
        );
        let scales = if m.dtype == RawStDtype::I8 {
            let name = "model.embed_tokens.weight_scale";
            let scale = self
                .te_file
                .meta(name)
                .context("missing embedding scales")?;
            ensure!(
                scale.shape == [151936, 1] && scale.dtype == RawStDtype::F32,
                "invalid embedding scales"
            );
            Some(name)
        } else {
            None
        };
        let mut emb = Vec::with_capacity(n * TEXT);
        for &id in encoded.get_ids() {
            let bytes = self.te_file.read_row_slice(key, id as usize, 1)?;
            if let Some(name) = scales {
                let sc = self.te_file.read_row_slice(name, id as usize, 1)?;
                let v = f32::from_le_bytes(
                    sc.try_into()
                        .map_err(|_| anyhow::anyhow!("invalid embedding scale size"))?,
                );
                ensure!(v.is_finite() && v >= 0., "invalid embedding scale");
                emb.extend(bytes.iter().map(|&b| f32_to_f16((b as i8) as f32 * v)));
                continue;
            }
            emb.extend(
                bytes
                    .chunks_exact(2)
                    .map(|v| bf16_to_f16(u16::from_le_bytes([v[0], v[1]]))),
            );
        }
        let mut angles = Vec::with_capacity(n * 128);
        for pos in 0..n {
            for j in 0..64 {
                let a = pos as f32 * 5_000_000f32.powf(-(j as f32) / 64.);
                angles.extend([a.cos(), a.sin()]);
            }
        }
        let work = self.te.work(&self.sessions, n, 0, &angles)?;
        let first = &self.sessions[0];
        first.bind_thread()?;
        write(first, &work[0].x, 0, &emb)?;
        let states = self.te.text(&self.sessions, &work)?;
        check_finite(&states, "text encoder")?;
        drop(work);
        let s = &self.sessions[self.dit.start];
        s.bind_thread()?;
        let w = Work::new(s, Stage::Refine, 1, n, 0, false, &[])?;
        let input = upload(s, &states)?;
        self.cond.run(s, &input, &w.x, n, &w.scratch)?;
        for layer in &self.refine {
            layer.run(s, &w, 0)?;
        }
        Segment {
            rows: n,
            width: H,
            prefix: 0,
            coefficients: None,
        }
        .norm(s, &w.x, &self.refine_norm, &w.tmp, REF_EPS)?;
        let mut text = read(s, &w.tmp, n * H)?;
        for v in &mut text {
            *v = f32_to_f16(f16_to_f32(*v) * REF_SCALE);
        }
        check_finite(&text, "refiner")?;
        Ok(Conditioning {
            hidden: text,
            prepended_prefix,
            appended_suffix,
        })
    }
    pub fn render(
        &mut self,
        text: &Conditioning,
        width: usize,
        height: usize,
        seed: u64,
    ) -> Result<Render> {
        let t = Instant::now();
        let requested = (width, height);
        let (width, height) = canvas(width, height)?;
        let (w, h) = (width / 32, height / 32);
        let n = w * h;
        let prefix = text.tokens();
        let buffers = self.image_buffers(text, w, h)?;
        let ImageBuffers {
            ranks: work,
            context,
            packed,
            tail,
            velocity,
            ..
        } = &buffers;
        let begin = work.first().context("no image workspace")?;
        let end = work.last().context("no image workspace")?;
        let mut x = noise(seed, n * PATCH);
        let mut steps_ms = Vec::with_capacity(6);
        for (i, head) in self.heads.iter().enumerate() {
            let step = Instant::now();
            let first = &self.sessions[self.dit.start];
            first.bind_thread()?;
            write(first, packed, 0, &half_vec(&x))?;
            self.project
                .run(first, packed, &begin.tmp, n, &begin.scratch)?;
            let offset = prefix * H * 2;
            mem::memcpy_d2d_async(
                Mut::from_buf(&begin.x),
                Ptr::from_buf(context),
                offset,
                first.compute_stream(),
            )?;
            mem::memcpy_d2d_async(
                Mut::from_buf_offset(&begin.x, offset),
                Ptr::from_buf(&begin.tmp),
                n * H * 2,
                first.compute_stream(),
            )?;
            self.dit.image(&mut self.sessions, work, i)?;
            let last = self.sessions.last().context("no image device")?;
            last.bind_thread()?;
            mem::memcpy_d2d_async(
                Mut::from_buf(tail),
                Ptr::from_buf_offset(&end.x, offset),
                n * H * 2,
                last.compute_stream(),
            )?;
            Segment {
                rows: n,
                width: H,
                prefix: 0,
                coefficients: Some((&self.final_mod[i], 0)),
            }
            .norm(last, tail, &self.final_norm, &end.tmp, REF_EPS)?;
            head.run(last, &end.tmp, velocity, n, &end.scratch)?;
            let v = read(last, velocity, n * PATCH)?;
            check_finite(&v, "denoiser")?;
            for (latent, val) in x.iter_mut().zip(v) {
                *latent += (SIGMA[i] - SIGMA[i + 1]) * f16_to_f32(val);
            }
            steps_ms.push(elapsed(step));
        }
        if self.sessions.len() == 4 && prefix <= 512 {
            self.cache.set(Some(buffers));
        } else {
            drop(buffers);
        }
        let denoise_ms = elapsed(t);
        let d = Instant::now();
        let image = Decoder::decode(&mut self.decoder, &mut self.sessions, &x, width, height)?;
        let image = if requested == (width, height) {
            image
        } else {
            let (rw, rh) = requested;
            image::imageops::crop_imm(
                &image,
                ((width - rw) / 2) as u32,
                ((height - rh) / 2) as u32,
                rw as u32,
                rh as u32,
            )
            .to_image()
        };
        Ok(Render {
            image,
            steps_ms,
            denoise_ms,
            decode_ms: elapsed(d),
        })
    }
}

/// Generate the smallest complete patch grid covering the request. Center
/// cropping preserves pixel scale for 720p and 1080p output.
pub fn canvas(width: usize, height: usize) -> Result<(usize, usize)> {
    ensure!(
        [width, height]
            .into_iter()
            .all(|v| (256..=2048).contains(&v)),
        "width and height must be in 256..=2048"
    );
    Ok((width.next_multiple_of(32), height.next_multiple_of(32)))
}

pub fn save_png<W: std::io::Write>(image: &image::RgbImage, output: &mut W) -> Result<()> {
    use image::ImageEncoder;
    image::codecs::png::PngEncoder::new(&mut *output).write_image(
        image.as_raw(),
        image.width(),
        image.height(),
        image::ExtendedColorType::Rgb8,
    )?;
    output.flush()?;
    Ok(())
}
