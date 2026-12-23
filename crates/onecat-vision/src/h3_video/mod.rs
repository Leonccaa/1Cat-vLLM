// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3 Ref2VA (Reference-to-Video + Native 32 kHz Stereo Audio)
//! 8-step Turbo LoRA inference engine for `pruned_int8_convrot` checkpoints on TP2 / TP4 SM70.

pub mod audio_vae;
mod audio_vae_enc;
mod dit;
mod group;
pub mod layout;
pub mod media;
mod qwen_vit;
pub mod video_vae_dec;
pub mod video_vae_enc;
mod video_vae_sol;
mod weights;

use anyhow::{Context, Result, ensure};
use audio_vae::AudioVae;
use dit::{AdalnTable, Block, DeepStackInput, H_DIT, H_TEXT, LayerRunCtx, Stage, Work};
use group::Group;
pub use layout::{
    AUDIO_LATENT_CHANNELS, AUDIO_SAMPLE_RATE, DEFAULT_SHIFT_AUDIO, DEFAULT_SHIFT_VIDEO,
    DEFAULT_STEPS, PackedLayout, RefBlockSpec, RefImageSize, StepModPlan, VIDEO_FPS,
    VIDEO_LATENT_CHANNELS, VIDEO_PATCH_DIM, adapt_ref_video_canvas, align_frame_count,
    flow_schedules, gaussian_noise, pack_audio_latent, patchify_video_latent, resolve_output_size,
    resolve_ref_image_size, temporal_shape_from_frames, temporal_shape_from_seconds,
    unpack_audio_latent, unpatchify_video_latent, validate_video_canvas,
};
use media::{
    load_audio_stereo_32k, load_image_rgb_f32, load_reference_video, resize_frames_rgb_f32_lanczos,
    resize_rgb_f32_lanczos,
};
use onecat_ops::dense_vision::IndexedSegmentNorm;
use onecat_ops::{DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, Session, mem};
use onecat_weights::{RawSafetensorsStore as Store, f16_to_f32, f32_to_f16};
use qwen_vit::{Qwen3VlVision, build_qwen3vl_mrope_angles};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;
use video_vae_dec::VideoVaeDecoder;
use video_vae_enc::VideoVaeEncoder;
use weights::{
    Linear, Loader, REF_EPS, REF_SCALE, apply_cond_noise_aug, check_finite_f16, half_vec,
    lookup_token_embed, read, upload, write,
};

const VISION_START_ID: u32 = 151652;
const VISION_END_ID: u32 = 151653;

#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Use 2 GPUs (TP2 + packed INT8 weights) instead of 4 GPUs (TP4).
    pub two_devices: bool,
    /// Keep packed INT8 weights on 4 GPUs (auto-enabled if free VRAM < 25 GiB).
    pub low_vram: bool,
    /// Optional explicit DiT checkpoint path (defaults to `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`).
    pub dit_path: Option<PathBuf>,
    /// Optional explicit Turbo LoRA path (defaults to `loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` if present).
    pub lora_path: Option<PathBuf>,
    /// Disable automatic Turbo LoRA loading.
    pub no_lora: bool,
    /// Use fast 24-layer Sol-H3-VAE decoder (`vae/minimax_h3_sol_vae_fp16.safetensors`) when present.
    pub sol_vae: bool,
}

#[derive(Debug, Clone)]
pub struct VideoRequest {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub duration_secs: f32,
    pub steps: usize,
    pub shift_video: f32,
    pub shift_audio: f32,
    pub seed: u64,
    pub ref_image_size: RefImageSize,
    pub ref_images: Vec<PathBuf>,
    pub ref_videos: Vec<PathBuf>,
    pub ref_audios: Vec<PathBuf>,
}

pub struct VideoRender {
    pub frames_rgb8: Vec<u8>,
    pub num_frames: usize,
    pub width: usize,
    pub height: usize,
    pub stereo_audio: Vec<f32>,
    pub seq_len: usize,
    pub encode_ms: f64,
    pub steps_ms: Vec<f64>,
    pub denoise_ms: f64,
    pub video_decode_ms: f64,
    pub audio_decode_ms: f64,
}

fn elapsed_ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

pub struct Pipeline {
    tokenizer: Tokenizer,
    packed: bool,
    lora_loaded: bool,
    sol_vae: bool,
    te_file: Store,
    te: Option<Group>,
    qwen_vit: Qwen3VlVision,
    dit: Group,
    video_enc: VideoVaeEncoder,
    video_dec: Vec<VideoVaeDecoder>,
    audio_vae: AudioVae,
    adaln_t_table: Vec<f32>,
    inv_freq: Vec<f32>,
    cond_proj: Linear,
    refine: Vec<Block>,
    refine_norm: Buffer,
    video_patch_proj: Linear,
    audio_patch_proj: Linear,
    final_norm: Buffer,
    final_adaln: AdalnTable,
    video_out: Linear,
    audio_out: Linear,
    sessions: Vec<Session>,
}

impl Pipeline {
    pub fn load(root: &Path, options: Options) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load tokenizer.json: {e}"))?;
        let te_file = Store::open(
            &root.join("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        )?;
        let dit_path = options.dit_path.clone().unwrap_or_else(|| {
            root.join("diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors")
        });
        let dit_file = Store::open(&dit_path)?;
        let lora_file = if options.no_lora {
            None
        } else {
            let p = options.lora_path.clone().unwrap_or_else(|| {
                root.join("loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors")
            });
            if p.exists() {
                Some(Store::open(&p)?)
            } else {
                None
            }
        };
        let vae_path = if options.sol_vae {
            let p = root.join("vae/minimax_h3_sol_vae_fp16.safetensors");
            if p.exists() {
                p
            } else {
                root.join("vae/minimax_h3_video_vae_fp16.safetensors")
            }
        } else {
            root.join("vae/minimax_h3_video_vae_fp16.safetensors")
        };
        let vae_file = Store::open(&vae_path)?;
        let audio_vae_file = Store::open(&root.join("vae/minimax_h3_audio_vae_fp32.safetensors"))?;

        let count = if options.two_devices { 2 } else { 4 };
        let mut free = u64::MAX;
        for id in 0..count {
            free = free.min(onecat_ops::device_query(id)?.free_vram_bytes);
        }
        // On 4x 32GB V100 with >=25 GiB free, unpack DiT INT8 + merge Turbo LoRA into FP16 once
        // at load time for zero runtime dequant/LoRA overhead; keep TE packed INT8 for 15s VRAM headroom.
        let compact_dit = options.two_devices || options.low_vram || free < (25 << 30);
        let mut sessions = (0..count)
            .map(Session::new)
            .collect::<Result<Vec<_>, _>>()?;

        let te = Group::load(&mut sessions, &te_file, None, true, true).context("text encoder")?;
        let qwen_vit = Qwen3VlVision::load(&sessions[0], &te_file).context("qwen3vl vision")?;

        let first = &sessions[0];
        first.bind_thread()?;
        let l0 = Loader {
            s: first,
            file: &dit_file,
            lora: lora_file.as_ref(),
            compact: false,
        };
        let adaln_t_table = l0.floats("adaln_t_table", &[1025, 8])?;
        let inv_freq = l0.floats("rope.inv_freq", &[16])?;
        let cond_proj = l0.residual_projection("condition_proj", H_TEXT, H_DIT)?;
        let refine = (0..2)
            .map(|i| Block::load(&l0, Stage::Refine, i, ""))
            .collect::<Result<Vec<_>>>()?;
        let refine_norm = l0.halves("token_refiner.final_norm.weight", &[H_DIT])?;
        let video_patch_proj =
            l0.residual_projection("video_patch_proj", VIDEO_PATCH_DIM, H_DIT)?;
        let audio_patch_proj =
            l0.residual_projection("audio_patch_proj", AUDIO_LATENT_CHANNELS, H_DIT)?;

        let dit = Group::load(
            &mut sessions,
            &dit_file,
            lora_file.as_ref(),
            false,
            compact_dit,
        )
        .context("diffusion transformer")?;

        let last = sessions.last().context("no devices")?;
        last.bind_thread()?;
        let l_last = Loader {
            s: last,
            file: &dit_file,
            lora: None,
            compact: false,
        };
        let final_norm = l_last.halves("final_layer.norm.weight", &[H_DIT])?;
        let final_adaln = AdalnTable::load(&l_last, "final_layer", H_DIT, 2)?;
        let video_out = Linear::from_float(
            last,
            &l_last.floats("final_layer.video_out.weight", &[VIDEO_PATCH_DIM, H_DIT])?,
            &l_last.floats("final_layer.video_out.bias", &[VIDEO_PATCH_DIM])?,
        )?;
        let audio_out = Linear::from_float(
            last,
            &l_last.floats(
                "final_layer.audio_out.weight",
                &[AUDIO_LATENT_CHANNELS, H_DIT],
            )?,
            &l_last.floats("final_layer.audio_out.bias", &[AUDIO_LATENT_CHANNELS])?,
        )?;

        let video_enc = VideoVaeEncoder::load(&sessions[0], &vae_file).context("video VAE enc")?;
        let sol_vae = vae_file
            .meta("decoder.blocks.0.attn.to_qkv.weight")
            .is_some();
        let video_dec = if sol_vae {
            vec![VideoVaeDecoder::load_sol_tp(&mut sessions, &vae_file).context("video VAE dec")?]
        } else {
            sessions
                .iter_mut()
                .map(|s| VideoVaeDecoder::load(s, &vae_file))
                .collect::<Result<Vec<_>>>()
                .context("video VAE dec")?
        };
        let audio_vae = AudioVae::load(&sessions[0], &audio_vae_file).context("audio VAE")?;

        Ok(Self {
            tokenizer,
            packed: compact_dit,
            lora_loaded: lora_file.is_some(),
            sol_vae,
            te_file,
            te: Some(te),
            qwen_vit,
            dit,
            video_enc,
            video_dec,
            audio_vae,
            adaln_t_table,
            inv_freq,
            cond_proj,
            refine,
            refine_norm,
            video_patch_proj,
            audio_patch_proj,
            final_norm,
            final_adaln,
            video_out,
            audio_out,
            sessions,
        })
    }

    pub fn packed_weights(&self) -> bool {
        self.packed
    }
    pub fn lora_loaded(&self) -> bool {
        self.lora_loaded
    }
    pub fn uses_sol_vae(&self) -> bool {
        self.sol_vae
    }

    pub fn generate(&mut self, req: &VideoRequest) -> Result<VideoRender> {
        let (width, height) = validate_video_canvas(req.width, req.height)?;
        ensure!(
            req.ref_images.len() <= 9 && req.ref_videos.len() <= 3 && req.ref_audios.len() <= 3,
            "exceeds MiniMax-H3 Ref2VA reference limits (max 9 images, 3 videos, 3 audios)"
        );
        let (frame_count, latent_t, audio_t) = temporal_shape_from_seconds(req.duration_secs)?;
        let latent_h = height / 16;
        let latent_w = width / 16;

        let t_enc = Instant::now();
        // 1. Build multimodal Qwen3-VL sequence & Ref2VA DiT conditioning latents in exact ComfyUI order:
        //    ref_images -> ref_videos (paired audio label before video) -> ref_audios -> prompt
        let mut emb_f16: Vec<u16> = Vec::new();
        let mut token_tags: Vec<u8> = Vec::new(); // 1=text, 0=visual
        let mut vision_spans: Vec<(usize, usize, [usize; 3])> = Vec::new();
        let mut vis_positions: Vec<i32> = Vec::new();
        let mut ds_accum: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut ref_specs: Vec<RefBlockSpec> = Vec::new();
        let mut ref_video_rows: Vec<Vec<f32>> = Vec::new();
        let mut ref_audio_rows: Vec<Vec<f32>> = Vec::new();

        let push_text = |text: &str, emb: &mut Vec<u16>, tags: &mut Vec<u8>| -> Result<()> {
            if text.is_empty() {
                return Ok(());
            }
            let enc = self
                .tokenizer
                .encode(text, false)
                .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
            for &id in enc.get_ids() {
                lookup_token_embed(&self.te_file, id, emb)?;
                tags.push(1);
            }
            Ok(())
        };

        let mut img_ord = 0usize;
        let mut vid_ord = 0usize;
        let mut aud_ord = 0usize;

        // 1a. Reference images
        for path in &req.ref_images {
            img_ord += 1;
            let loaded = load_image_rgb_f32(path)?;
            let (tw, th) = resolve_ref_image_size(
                loaded.width,
                loaded.height,
                width,
                height,
                req.ref_image_size,
            );
            let resized =
                resize_rgb_f32_lanczos(&loaded.rgb_f32, loaded.width, loaded.height, tw, th)?;

            push_text(
                &format!("<Picture {img_ord}>: "),
                &mut emb_f16,
                &mut token_tags,
            )?;
            lookup_token_embed(&self.te_file, VISION_START_ID, &mut emb_f16)?;
            token_tags.push(0);
            let start = token_tags.len();
            let vo = self
                .qwen_vit
                .encode_pair(&self.sessions[0], &resized, &resized, th, tw)?;
            let n_vis = vo.merged_f16.len() / H_TEXT;
            emb_f16.extend_from_slice(&vo.merged_f16);
            for idx in 0..n_vis {
                vis_positions.push((start + idx) as i32);
                token_tags.push(0);
            }
            for (dst, src) in ds_accum.iter_mut().zip(vo.deepstack_f16.iter()) {
                dst.extend_from_slice(src);
            }
            vision_spans.push((start, n_vis, vo.grid_thw));
            lookup_token_embed(&self.te_file, VISION_END_ID, &mut emb_f16)?;
            token_tags.push(0);

            // Video VAE encode ref image
            let (z, _) = self
                .video_enc
                .encode(&self.sessions[0], &resized, 1, th, tw)?;
            let mut rows = patchify_video_latent(&z, 1, th / 16, tw / 16);
            apply_cond_noise_aug(&mut rows, layout::VISUAL_COND_TIMESTEP, req.seed);
            ref_video_rows.push(rows);
            ref_specs.push(RefBlockSpec::Image {
                latent_h: th / 16,
                latent_w: tw / 16,
            });
        }

        // 1b. Reference videos (+ paired audio track if present)
        for path in &req.ref_videos {
            let loaded = load_reference_video(path, frame_count)?;
            let (cw, ch) = adapt_ref_video_canvas(loaded.width, loaded.height);
            let mut n = loaded.num_frames.min(frame_count);
            while n > 5 && n % 17 != 5 {
                n -= 1;
            }
            let resized_frames = resize_frames_rgb_f32_lanczos(
                &loaded.frames_rgb_f32,
                n,
                loaded.width,
                loaded.height,
                cw,
                ch,
            )?;
            let mut ref_audio_t = 0usize;
            if let Some((ref wav, samples)) = loaded.stereo_audio {
                aud_ord += 1;
                push_text(
                    &format!("<Audio {aud_ord}>: "),
                    &mut emb_f16,
                    &mut token_tags,
                )?;
                let (az, at) = self.audio_vae.encode(&self.sessions[0], wav, samples)?;
                let rows = pack_audio_latent(&az, at);
                ref_audio_rows.push(rows);
                ref_audio_t = at;
            }
            vid_ord += 1;
            push_text(
                &format!("<Video {vid_ord}>: "),
                &mut emb_f16,
                &mut token_tags,
            )?;
            // 2 FPS pairs for Qwen3-VL
            let step = VIDEO_FPS / 2;
            let mut sample_idx: Vec<usize> = (0..n).step_by(step).collect();
            if sample_idx.len() % 2 == 1
                && let Some(&last_i) = sample_idx.last()
            {
                sample_idx.push(last_i);
            }
            let f_sz = ch * cw * 3;
            for pair_i in (0..sample_idx.len()).step_by(2) {
                let t0 = (pair_i as f32) / 2.0;
                let t1 = if pair_i + 1 < sample_idx.len()
                    && sample_idx[pair_i + 1] != sample_idx[pair_i]
                {
                    (pair_i as f32 + 1.0) / 2.0
                } else {
                    t0
                };
                push_text(
                    &format!("<{:.1} seconds>", (t0 + t1) * 0.5),
                    &mut emb_f16,
                    &mut token_tags,
                )?;
                lookup_token_embed(&self.te_file, VISION_START_ID, &mut emb_f16)?;
                token_tags.push(0);
                let start = token_tags.len();
                let i0 = sample_idx[pair_i];
                let i1 = sample_idx[pair_i + 1];
                let vo = self.qwen_vit.encode_pair(
                    &self.sessions[0],
                    &resized_frames[i0 * f_sz..(i0 + 1) * f_sz],
                    &resized_frames[i1 * f_sz..(i1 + 1) * f_sz],
                    ch,
                    cw,
                )?;
                let n_vis = vo.merged_f16.len() / H_TEXT;
                emb_f16.extend_from_slice(&vo.merged_f16);
                for idx in 0..n_vis {
                    vis_positions.push((start + idx) as i32);
                    token_tags.push(0);
                }
                for (dst, src) in ds_accum.iter_mut().zip(vo.deepstack_f16.iter()) {
                    dst.extend_from_slice(src);
                }
                vision_spans.push((start, n_vis, vo.grid_thw));
                lookup_token_embed(&self.te_file, VISION_END_ID, &mut emb_f16)?;
                token_tags.push(0);
            }

            let (vz, vt) = self
                .video_enc
                .encode(&self.sessions[0], &resized_frames, n, ch, cw)?;
            let mut v_rows = patchify_video_latent(&vz, vt, ch / 16, cw / 16);
            apply_cond_noise_aug(&mut v_rows, layout::VISUAL_COND_TIMESTEP, req.seed);
            ref_video_rows.push(v_rows);
            ref_specs.push(RefBlockSpec::Video {
                latent_t: vt,
                latent_h: ch / 16,
                latent_w: cw / 16,
                audio_t: ref_audio_t,
            });
        }

        // 1c. Standalone reference audio
        for path in &req.ref_audios {
            aud_ord += 1;
            push_text(
                &format!("<Audio {aud_ord}>: "),
                &mut emb_f16,
                &mut token_tags,
            )?;
            let max_s = frame_count as f64 / VIDEO_FPS as f64;
            let (wav, samples) = load_audio_stereo_32k(path, Some(max_s))?;
            let (az, at) = self.audio_vae.encode(&self.sessions[0], &wav, samples)?;
            ref_audio_rows.push(pack_audio_latent(&az, at));
            ref_specs.push(RefBlockSpec::Audio { audio_t: at });
        }

        // 1d. Prompt text
        push_text(&req.prompt, &mut emb_f16, &mut token_tags)?;
        let text_len = token_tags.len();
        ensure!(text_len > 0, "empty prompt and references");

        // 2. Run Qwen3-VL-32B (PP2/PP4) with 3D MRoPE & DeepStack + TokenRefiner
        if self.te.is_none() {
            self.te = Some(
                Group::load(&mut self.sessions, &self.te_file, None, true, true)
                    .context("reload text encoder")?,
            );
        }
        let te = self.te.as_ref().context("text encoder")?;
        let mrope_angles = build_qwen3vl_mrope_angles(text_len, &vision_spans);
        let te_work = te.work(&self.sessions, text_len, &mrope_angles)?;
        self.sessions[0].bind_thread()?;
        write(&self.sessions[0], &te_work[0].x, 0, &emb_f16)?;

        let ds_pos_buf;
        let ds_layer_bufs: Vec<Buffer>;
        let ds_input = if !vis_positions.is_empty() {
            ds_pos_buf = upload(&self.sessions[0], &vis_positions)?;
            ds_layer_bufs = ds_accum
                .iter()
                .map(|v| upload(&self.sessions[0], v))
                .collect::<Result<Vec<_>>>()?;
            Some(DeepStackInput {
                positions: &ds_pos_buf,
                num_vis_tokens: vis_positions.len(),
                layers: &ds_layer_bufs,
            })
        } else {
            None
        };
        let states = te.text(&self.sessions, &te_work, ds_input.as_ref())?;
        check_finite_f16(&states, "Qwen3-VL text encoder")?;
        drop(te_work);

        // Token refiner on device 0 (with Turbo LoRA fused!)
        let s0 = &self.sessions[0];
        s0.bind_thread()?;
        let ref_work = Work::new(s0, Stage::Refine, 1, text_len, false, &[])?;
        let st_gpu = upload(s0, &states)?;
        self.cond_proj
            .run(s0, &st_gpu, &ref_work.x, text_len, &ref_work.scratch)?;
        Block::run_layers(&self.refine, s0, &ref_work, &LayerRunCtx::default())?;
        IndexedSegmentNorm {
            rows: text_len,
            width: H_DIT,
            slot_stride_vecs: 0,
            eps: REF_EPS,
            modulation: None,
            row_slots: None,
        }
        .run(s0, &ref_work.x, &self.refine_norm, &ref_work.tmp)?;
        let mut refined_text = read::<u16>(s0, &ref_work.tmp, text_len * H_DIT)?;
        for v in &mut refined_text {
            *v = f32_to_f16(f16_to_f32(*v) * REF_SCALE);
        }
        check_finite_f16(&refined_text, "token refiner")?;
        drop(ref_work);
        let encode_ms = elapsed_ms(t_enc);

        // 3. Build PackedLayout, pre-embed static text & reference tokens once
        let layout =
            PackedLayout::build(text_len, latent_t, latent_h, latent_w, audio_t, &ref_specs);
        // On 2x 32GB V100 (TP2), release the 13.6 GiB/GPU packed text encoder before allocating
        // long-sequence (>14k tokens) DiT workspaces (5s 768p, 8s-15s); reloads lazily if reused.
        if self.sessions.len() == 2 && layout.seq_len > 14_000 {
            self.te = None;
        }
        let s0 = &self.sessions[0];
        let rope_angles = layout.rope_angles(&self.inv_freq);
        let mut dit_work = self
            .dit
            .work(&self.sessions, layout.seq_len, &rope_angles)?;

        // Pre-embed static prefix [text | refs] on GPU 0 (reused across all 8 steps!)
        s0.bind_thread()?;
        let static_rows = layout.audio_range.0;
        let static_prefix = s0.alloc_buffer(static_rows * H_DIT * 2)?;
        write(s0, &static_prefix, 0, &refined_text)?;
        let mut v_idx = 0usize;
        let mut a_idx = 0usize;
        let empty_scratch = s0.alloc_buffer(0)?;
        for seg in &layout.segments {
            let n = seg.end - seg.start;
            match seg.kind {
                layout::SegmentKind::RefImg => {
                    let rows = &ref_video_rows[v_idx];
                    v_idx += 1;
                    let g = upload(s0, &half_vec(rows))?;
                    let emb = s0.alloc_buffer(n * H_DIT * 2)?;
                    self.video_patch_proj.run(s0, &g, &emb, n, &empty_scratch)?;
                    mem::memcpy_d2d_async(
                        Mut::from_buf_offset(&static_prefix, seg.start * H_DIT * 2),
                        Ptr::from_buf(&emb),
                        n * H_DIT * 2,
                        s0.compute_stream(),
                    )?;
                }
                layout::SegmentKind::RefAudio => {
                    let rows = &ref_audio_rows[a_idx];
                    a_idx += 1;
                    let g = upload(s0, &half_vec(rows))?;
                    let emb = s0.alloc_buffer(n * H_DIT * 2)?;
                    self.audio_patch_proj.run(s0, &g, &emb, n, &empty_scratch)?;
                    mem::memcpy_d2d_async(
                        Mut::from_buf_offset(&static_prefix, seg.start * H_DIT * 2),
                        Ptr::from_buf(&emb),
                        n * H_DIT * 2,
                        s0.compute_stream(),
                    )?;
                }
                _ => {}
            }
        }
        s0.sync()?;

        // 4. Dual-stream 8-step Flow-Matching Euler denoising loop
        let t_den = Instant::now();
        let (sigmas_v, sigmas_a) = flow_schedules(req.steps, req.shift_video, req.shift_audio);
        let n_video = layout.video_range.1 - layout.video_range.0;
        let n_audio = layout.audio_range.1 - layout.audio_range.0;
        let mut x_video = gaussian_noise(req.seed, n_video * VIDEO_PATCH_DIM);
        let mut x_audio = gaussian_noise(req.seed.wrapping_add(1), n_audio * AUDIO_LATENT_CHANNELS);

        let v_in_gpu = s0.alloc_buffer(n_video * VIDEO_PATCH_DIM * 2)?;
        let a_in_gpu = s0.alloc_buffer(n_audio * AUDIO_LATENT_CHANNELS * 2)?;
        let s_last = self.sessions.last().context("no last session")?;
        s_last.bind_thread()?;
        let v_tail = s_last.alloc_buffer(n_video * H_DIT * 2)?;
        let a_tail = s_last.alloc_buffer(n_audio * H_DIT * 2)?;
        let v_vel = s_last.alloc_buffer(n_video * VIDEO_PATCH_DIM * 2)?;
        let a_vel = s_last.alloc_buffer(n_audio * AUDIO_LATENT_CHANNELS * 2)?;
        let last_scratch = s_last.alloc_buffer(0)?;

        let mut steps_ms = Vec::with_capacity(req.steps);
        for step in 0..req.steps {
            let ts = Instant::now();
            let sv = sigmas_v[step];
            let sa = sigmas_a[step];
            let plan = StepModPlan::build(&layout, &token_tags, sv, sa);
            let (step_mods, row_slots) =
                self.dit
                    .build_step_mods(&self.sessions, &self.adaln_t_table, &plan)?;

            // Pack [static_prefix | audio_embed | video_embed] onto rank 0
            let s0 = &self.sessions[0];
            s0.bind_thread()?;
            mem::memcpy_d2d_async(
                Mut::from_buf(&dit_work[0].x),
                Ptr::from_buf(&static_prefix),
                static_rows * H_DIT * 2,
                s0.compute_stream(),
            )?;
            write(s0, &a_in_gpu, 0, &half_vec(&x_audio))?;
            self.audio_patch_proj.gemm_offset(
                s0,
                (&a_in_gpu, 0),
                &self.audio_patch_proj.weight,
                (&dit_work[0].x, layout.audio_range.0 * H_DIT * 2),
                n_audio,
                0.0,
            )?;
            write(s0, &v_in_gpu, 0, &half_vec(&x_video))?;
            self.video_patch_proj.gemm_offset(
                s0,
                (&v_in_gpu, 0),
                &self.video_patch_proj.weight,
                (&dit_work[0].x, layout.video_range.0 * H_DIT * 2),
                n_video,
                0.0,
            )?;

            // 50-layer TP2/TP4 DiT forward
            self.dit
                .video(&mut self.sessions, &mut dit_work, &step_mods, &row_slots)?;

            // FinalLayer modulation + video_out & audio_out heads on last rank
            let s_last = self.sessions.last().context("no last session")?;
            let w_last = dit_work.last().context("no last work")?;
            s_last.bind_thread()?;

            // Video head
            mem::memcpy_d2d_async(
                Mut::from_buf(&v_tail),
                Ptr::from_buf_offset(&w_last.x, layout.video_range.0 * H_DIT * 2),
                n_video * H_DIT * 2,
                s_last.compute_stream(),
            )?;
            let fm_v = upload(
                s_last,
                &self
                    .final_adaln
                    .eval_final(&self.adaln_t_table, plan.t_video),
            )?;
            IndexedSegmentNorm {
                rows: n_video,
                width: H_DIT,
                slot_stride_vecs: 2,
                eps: REF_EPS,
                modulation: Some((&fm_v, 0)),
                row_slots: None,
            }
            .run(s_last, &v_tail, &self.final_norm, &w_last.tmp)?;
            self.video_out
                .run(s_last, &w_last.tmp, &v_vel, n_video, &last_scratch)?;
            let v_out = read::<u16>(s_last, &v_vel, n_video * VIDEO_PATCH_DIM)?;
            check_finite_f16(&v_out, "video velocity")?;

            // Audio head
            mem::memcpy_d2d_async(
                Mut::from_buf(&a_tail),
                Ptr::from_buf_offset(&w_last.x, layout.audio_range.0 * H_DIT * 2),
                n_audio * H_DIT * 2,
                s_last.compute_stream(),
            )?;
            let fm_a = upload(
                s_last,
                &self
                    .final_adaln
                    .eval_final(&self.adaln_t_table, plan.t_audio),
            )?;
            IndexedSegmentNorm {
                rows: n_audio,
                width: H_DIT,
                slot_stride_vecs: 2,
                eps: REF_EPS,
                modulation: Some((&fm_a, 0)),
                row_slots: None,
            }
            .run(s_last, &a_tail, &self.final_norm, &w_last.tmp)?;
            self.audio_out
                .run(s_last, &w_last.tmp, &a_vel, n_audio, &last_scratch)?;
            let a_out = read::<u16>(s_last, &a_vel, n_audio * AUDIO_LATENT_CHANNELS)?;
            check_finite_f16(&a_out, "audio velocity")?;

            // Euler step: x_{i+1} = x_i + (sigma_i - sigma_{i+1}) * v_raw
            let dv = sigmas_v[step] - sigmas_v[step + 1];
            let da = sigmas_a[step] - sigmas_a[step + 1];
            for (lat, val) in x_video.iter_mut().zip(v_out) {
                *lat += dv * f16_to_f32(val);
            }
            for (lat, val) in x_audio.iter_mut().zip(a_out) {
                *lat += da * f16_to_f32(val);
            }
            steps_ms.push(elapsed_ms(ts));
        }
        drop(dit_work);
        let denoise_ms = elapsed_ms(t_den);

        // 5. Decode video (multi-GPU parallel) & audio (FP32 BigVGAN)
        let t_vdec = Instant::now();
        let video_lat = unpatchify_video_latent(&x_video, latent_t, latent_h, latent_w);
        let vae_comm = (!self.dit.comm.is_empty()).then_some(self.dit.comm.as_mut_slice());
        let (frames_rgb8, num_frames) = VideoVaeDecoder::decode(
            &mut self.video_dec,
            &mut self.sessions,
            vae_comm,
            &video_lat,
            latent_t,
            latent_h,
            latent_w,
        )?;
        let video_decode_ms = elapsed_ms(t_vdec);

        let t_adec = Instant::now();
        let audio_lat = unpack_audio_latent(&x_audio, audio_t);
        let stereo_audio = self
            .audio_vae
            .decode(&self.sessions[0], &audio_lat, audio_t)?;
        let audio_decode_ms = elapsed_ms(t_adec);

        Ok(VideoRender {
            frames_rgb8,
            num_frames,
            width,
            height,
            stereo_audio,
            seq_len: layout.seq_len,
            encode_ms,
            steps_ms,
            denoise_ms,
            video_decode_ms,
            audio_decode_ms,
        })
    }
}
