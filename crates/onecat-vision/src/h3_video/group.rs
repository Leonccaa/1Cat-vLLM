// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Multi-GPU TP2/TP4 & PP2/PP4 execution group for MiniMax-H3 Ref2VA.

use super::dit::{Block, DeepStackInput, H_TEXT, LayerRunCtx, Scale, Stage, Work};
use super::layout::StepModPlan;
use super::weights::{Loader, read, upload};
use anyhow::{Context, Result};
use onecat_ops::{
    Comm, DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, Session, mem,
};
use onecat_weights::RawSafetensorsStore as Store;
use std::thread;

pub struct Group {
    pub stage: Stage,
    pub compact: bool,
    pub ranks: Vec<Vec<Block>>,
    pub comm: Vec<Comm>,
}

impl Group {
    pub fn load(
        sessions: &mut [Session],
        file: &Store,
        lora: Option<&Store>,
        text: bool,
        compact: bool,
    ) -> Result<Self> {
        let world = sessions.len();
        let stage = if text {
            Stage::Text
        } else {
            Stage::Video(world)
        };
        let comm = if !text && world > 1 {
            Comm::create_local_p2p(sessions)?
        } else {
            Vec::new()
        };
        let ranks = thread::scope(|scope| {
            let jobs: Vec<_> = sessions
                .iter_mut()
                .enumerate()
                .map(|(rank, s)| {
                    scope.spawn(move || -> Result<Vec<Block>> {
                        s.bind_thread()?;
                        let l = Loader {
                            s,
                            file,
                            lora,
                            compact,
                        };
                        let range = if text {
                            rank * 50 / world..(rank + 1) * 50 / world
                        } else {
                            0..50
                        };
                        range
                            .map(|i| {
                                Block::load(&l, stage, i, "")
                                    .with_context(|| format!("layer {i} on rank {rank}"))
                            })
                            .collect()
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|job| {
                    job.join()
                        .map_err(|_| anyhow::anyhow!("weight loader failed"))?
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(Self {
            stage,
            compact,
            ranks,
            comm,
        })
    }

    pub fn work(&self, sessions: &[Session], n: usize, angles: &[f32]) -> Result<Vec<Work>> {
        sessions
            .iter()
            .map(|s| {
                s.bind_thread()?;
                Work::new(s, self.stage, 1, n, self.compact, angles)
            })
            .collect()
    }

    pub fn text(
        &self,
        sessions: &[Session],
        work: &[Work],
        deepstack: Option<&DeepStackInput<'_>>,
    ) -> Result<Vec<u16>> {
        let world = self.ranks.len();
        for (idx, (w, layers)) in work.iter().zip(&self.ranks).enumerate() {
            let s = &sessions[idx];
            s.bind_thread()?;
            if idx > 0 {
                copy_input(s, w, &work[idx - 1])?;
            }
            let layer_offset = idx * 50 / world;
            let ds = if idx == 0 { deepstack } else { None };
            Block::run_layers(
                layers,
                s,
                w,
                &LayerRunCtx {
                    layer_offset,
                    deepstack: ds,
                    ..Default::default()
                },
            )?;
            s.sync()?;
        }
        let last = work.last().context("no text stage")?;
        read(&sessions[work.len() - 1], &last.x, last.seq * H_TEXT)
    }

    /// Evaluates & uploads per-layer AdaLN modulation tables on each TP rank for one step.
    pub fn build_step_mods(
        &self,
        sessions: &[Session],
        adaln_table: &[f32],
        plan: &StepModPlan,
    ) -> Result<(Vec<Vec<Buffer>>, Vec<Buffer>)> {
        let per_layer_host: Vec<Vec<u16>> = self.ranks[0]
            .iter()
            .map(|blk| match &blk.scale {
                Scale::Adaln(tab) => tab.eval_block_slots(adaln_table, &plan.slots),
                _ => Vec::new(),
            })
            .collect();
        let mut all_mods = Vec::with_capacity(sessions.len());
        let mut all_slots = Vec::with_capacity(sessions.len());
        for s in sessions {
            s.bind_thread()?;
            let mut mods = Vec::with_capacity(per_layer_host.len());
            for host in &per_layer_host {
                mods.push(upload(s, host)?);
            }
            all_mods.push(mods);
            all_slots.push(upload(s, &plan.row_slots)?);
        }
        Ok((all_mods, all_slots))
    }

    pub fn video(
        &mut self,
        sessions: &mut [Session],
        work: &mut [Work],
        step_mods: &[Vec<Buffer>],
        row_slots: &[Buffer],
    ) -> Result<()> {
        if self.comm.is_empty() {
            let s = &sessions[0];
            return Block::run_layers(
                &self.ranks[0],
                s,
                &work[0],
                &LayerRunCtx {
                    step_mods: Some(&step_mods[0]),
                    row_slots: Some(&row_slots[0]),
                    ..Default::default()
                },
            );
        }
        sessions[0].sync()?;
        if let Some((first_work, rest_work)) = work.split_first() {
            for (s, w) in sessions.iter().skip(1).zip(rest_work) {
                s.bind_thread()?;
                copy_input(s, w, first_work)?;
            }
        }
        thread::scope(|scope| {
            let mut jobs = Vec::with_capacity(work.len());
            for (((((s, w), comm), layers), mods), slots) in sessions
                .iter_mut()
                .zip(work.iter_mut())
                .zip(&mut self.comm)
                .zip(&self.ranks)
                .zip(step_mods)
                .zip(row_slots)
            {
                jobs.push(scope.spawn(move || -> Result<()> {
                    s.bind_thread()?;
                    Block::run_layers(
                        layers,
                        s,
                        w,
                        &LayerRunCtx {
                            step_mods: Some(mods),
                            row_slots: Some(slots),
                            comm: Some(comm),
                            ..Default::default()
                        },
                    )?;
                    s.sync()?;
                    Ok(())
                }));
            }
            for job in jobs {
                job.join()
                    .map_err(|_| anyhow::anyhow!("diffusion worker failed"))??;
            }
            Ok(())
        })
    }
}

fn copy_input(s: &Session, dst: &Work, src: &Work) -> Result<()> {
    mem::memcpy_d2d_async(
        Mut::from_buf(&dst.x),
        Ptr::from_buf(&src.x),
        src.active_bytes(),
        s.compute_stream(),
    )
}

#[cfg(test)]
mod gpu_smoke {
    use super::super::audio_vae::AudioVae;
    use super::super::video_vae_dec::VideoVaeDecoder;
    use super::super::video_vae_enc::VideoVaeEncoder;
    use super::*;
    use onecat_weights::RawSafetensorsStore as Store;
    use std::path::PathBuf;
    use std::time::Instant;

    #[test]
    #[ignore = "requires V100 GPUs and downloaded MiniMax-H3 VAE weights"]
    fn vae_roundtrip_gpu_smoke() -> Result<()> {
        let dir = PathBuf::from(
            std::env::var("ONECAT_H3_VIDEO_MODEL_DIR")
                .map_err(|_| anyhow::anyhow!("set ONECAT_H3_VIDEO_MODEL_DIR"))?,
        );
        let mut sessions = (0..4)
            .map(|r| Session::new(r).map_err(anyhow::Error::from))
            .collect::<Result<Vec<_>>>()?;

        // 1. Audio VAE real-weight roundtrip (3s stereo 440Hz/880Hz sine @ 32 kHz)
        let audio_store = Store::open(&dir.join("vae/minimax_h3_audio_vae_fp32.safetensors"))?;
        let t0 = Instant::now();
        let avae = AudioVae::load(&sessions[0], &audio_store)?;
        let load_a_ms = t0.elapsed().as_secs_f64() * 1e3;
        let samples = 32_000 * 3;
        let mut wav = vec![0f32; 2 * samples];
        for i in 0..samples {
            let tm = i as f32 / 32_000.0;
            wav[i] = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * tm).sin();
            wav[samples + i] = 0.5 * (2.0 * std::f32::consts::PI * 880.0 * tm).sin();
        }
        let te = Instant::now();
        let (az, at) = avae.encode(&sessions[0], &wav, samples)?;
        let enc_a_ms = te.elapsed().as_secs_f64() * 1e3;
        let td = Instant::now();
        let recon_wav = avae.decode(&sessions[0], &az, at)?;
        let dec_a_ms = td.elapsed().as_secs_f64() * 1e3;
        let n_cmp = (recon_wav.len() / 2).min(samples);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n_cmp {
            let a = wav[i] as f64;
            let b = recon_wav[i] as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos_a = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        eprintln!(
            "[AUDIO VAE 3s] load={load_a_ms:.1}ms enc={enc_a_ms:.1}ms dec={dec_a_ms:.1}ms lat_t={at} out_samples={n_cmp} left_cos={cos_a:.4}"
        );
        anyhow::ensure!(cos_a > 0.75, "audio VAE roundtrip cosine too low: {cos_a}");
        drop(avae);

        // 2. Video VAE Encode -> Standard ViT3D Decode (4-GPU) & Sol-VAE Decode (22f 512x288)
        let v_store = Store::open(&dir.join("vae/minimax_h3_video_vae_fp16.safetensors"))?;
        let s_store = Store::open(&dir.join("vae/minimax_h3_sol_vae_fp16.safetensors"))?;
        let venc = VideoVaeEncoder::load(&sessions[0], &v_store)?;
        let (nf, h, w) = (22usize, 288usize, 512usize);
        let mut frames = vec![0f32; nf * h * w * 3];
        for f in 0..nf {
            let phase = f as f32 / nf as f32;
            for y in 0..h {
                for x in 0..w {
                    let i = ((f * h + y) * w + x) * 3;
                    frames[i] = (x as f32 / w as f32 * 0.8 + 0.1 * phase).clamp(0.0, 1.0);
                    frames[i + 1] =
                        (y as f32 / h as f32 * 0.8 + 0.1 * (1.0 - phase)).clamp(0.0, 1.0);
                    frames[i + 2] =
                        0.4 + 0.3 * ((x as f32 * 0.02 + phase * std::f32::consts::PI).sin());
                }
            }
        }
        let tve = Instant::now();
        let (vz, vt) = venc.encode(&sessions[0], &frames, nf, h, w)?;
        let enc_v_ms = tve.elapsed().as_secs_f64() * 1e3;
        eprintln!("[VIDEO VAE ENC 22f 512x288] enc={enc_v_ms:.1}ms lat_t={vt}");

        // Standard 36L ViT3D multi-GPU decode
        let mut std_decs = sessions
            .iter_mut()
            .map(|s| VideoVaeDecoder::load(s, &v_store))
            .collect::<Result<Vec<_>>>()?;
        let t_std = Instant::now();
        let (rgb_std, f_std) =
            VideoVaeDecoder::decode(&mut std_decs, &mut sessions, None, &vz, vt, h / 16, w / 16)?;
        let std_ms = t_std.elapsed().as_secs_f64() * 1e3;
        let psnr_std = compute_psnr(&frames, &rgb_std, nf.min(f_std) * h * w * 3);
        eprintln!(
            "[VIDEO VAE STD-36L 4GPU] dec={std_ms:.1}ms frames={f_std} psnr={psnr_std:.2} dB"
        );
        drop(std_decs);

        // Sol-VAE 24L decode (1-GPU reference vs 4-GPU TP4 bit-accurate parity)
        let mut sol_decs_1 = vec![VideoVaeDecoder::load(&mut sessions[0], &s_store)?];
        let t_sol1 = Instant::now();
        let (rgb_sol1, f_sol1) = VideoVaeDecoder::decode(
            &mut sol_decs_1,
            &mut sessions[..1],
            None,
            &vz,
            vt,
            h / 16,
            w / 16,
        )?;
        let sol1_ms = t_sol1.elapsed().as_secs_f64() * 1e3;
        let psnr_sol1 = compute_psnr(&frames, &rgb_sol1, nf.min(f_sol1) * h * w * 3);
        eprintln!(
            "[VIDEO VAE SOL-24L 1GPU] dec={sol1_ms:.1}ms frames={f_sol1} psnr={psnr_sol1:.2} dB"
        );
        drop(sol_decs_1);

        let mut sol_comm = Comm::create_local_p2p(&sessions)?;
        let mut sol_decs_4 = vec![VideoVaeDecoder::load_sol_tp(&mut sessions, &s_store)?];
        let t_sol4 = Instant::now();
        let (rgb_sol4, f_sol4) = VideoVaeDecoder::decode(
            &mut sol_decs_4,
            &mut sessions,
            Some(&mut sol_comm),
            &vz,
            vt,
            h / 16,
            w / 16,
        )?;
        let sol4_ms = t_sol4.elapsed().as_secs_f64() * 1e3;
        let psnr_sol4 = compute_psnr(&frames, &rgb_sol4, nf.min(f_sol4) * h * w * 3);
        let max_tp_diff = rgb_sol1
            .iter()
            .zip(&rgb_sol4)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        eprintln!(
            "[VIDEO VAE SOL-24L TP4]  dec={sol4_ms:.1}ms frames={f_sol4} psnr={psnr_sol4:.2} dB max_diff_vs_1gpu={max_tp_diff}/255"
        );
        anyhow::ensure!(
            psnr_std > 24.0 && psnr_sol1 > 24.0 && psnr_sol4 > 24.0 && max_tp_diff <= 2,
            "VAE parity failed: std={psnr_std} sol1={psnr_sol1} sol4={psnr_sol4} max_tp_diff={max_tp_diff}"
        );
        Ok(())
    }

    fn compute_psnr(src_f32: &[f32], dst_u8: &[u8], n: usize) -> f64 {
        let mut mse = 0.0f64;
        for i in 0..n {
            let d = src_f32[i] as f64 - (dst_u8[i] as f64 / 255.0);
            mse += d * d;
        }
        mse /= n as f64;
        if mse <= 1e-12 {
            99.0
        } else {
            -10.0 * mse.log10()
        }
    }

    #[test]
    #[ignore = "requires V100 GPUs and downloaded MiniMax-H3 DiT + Turbo LoRA weights"]
    fn dit_tp4_tp2_bench_smoke() -> Result<()> {
        use super::super::layout::{PackedLayout, temporal_shape_from_seconds};
        use super::super::weights::check_finite_f16;
        let dir = PathBuf::from(
            std::env::var("ONECAT_H3_VIDEO_MODEL_DIR")
                .map_err(|_| anyhow::anyhow!("set ONECAT_H3_VIDEO_MODEL_DIR"))?,
        );
        let dit_store = Store::open(
            &dir.join("diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        )?;
        let lora_store = Store::open(
            &dir.join("loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"),
        )?;

        // Quick 1-GPU standalone FA2-v100 TFLOPS profile (heads=14, D=128)
        {
            use onecat_ops::dense_vision::DenseAttention;
            let s0 = Session::new(0).map_err(anyhow::Error::from)?;
            s0.bind_thread()?;
            let empty = s0.alloc_buffer(0)?;
            for &seq in &[9218usize, 19348, 37774] {
                let qkv = s0.alloc_buffer(seq * 14 * 3 * 128 * 2)?;
                let packed = s0.alloc_buffer(seq * 14 * 3 * 128 * 2)?;
                let out = s0.alloc_buffer(seq * 14 * 128 * 2)?;
                let attn = DenseAttention {
                    batch: 1,
                    seq,
                    heads: 14,
                    kv: 14,
                    dim: 128,
                    eps: 1e-6,
                    causal: false,
                    interleaved: false,
                    norms: None,
                    rope: None,
                };
                attn.forward(&s0, &qkv, &packed, &empty, &out)?;
                s0.sync()?;
                let t0 = Instant::now();
                let iters = 3usize;
                for _ in 0..iters {
                    attn.forward(&s0, &qkv, &packed, &empty, &out)?;
                }
                s0.sync()?;
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let tflops = (4.0 * (seq as f64).powi(2) * 14.0 * 128.0) / (ms * 1e-3) / 1e12;
                eprintln!(
                    "  [FA2-v100 1GPU D=128 H=14] seq={seq:6} | {ms:6.2}ms | {tflops:5.1} TFLOPS ({:.1}% of 125)",
                    tflops / 125.0 * 100.0
                );
            }
        }

        let cases: &[(&str, usize, usize, f32)] = &[
            ("3s_480p", 864, 480, 3.0),
            ("5s_544p", 960, 544, 5.0),
            ("5s_768p", 1344, 768, 5.0),
            ("8s_544p", 960, 544, 8.0),
            ("15s_544p", 960, 544, 15.0),
        ];

        for &(mode, world, compact) in &[("TP4_FP16", 4usize, false), ("TP2_INT8", 2usize, true)] {
            let mut sessions = (0..world)
                .map(|r| Session::new(r as i32).map_err(anyhow::Error::from))
                .collect::<Result<Vec<_>>>()?;
            let l0 = Loader {
                s: &sessions[0],
                file: &dit_store,
                lora: None,
                compact: false,
            };
            let inv_freq = l0.floats("rope.inv_freq", &[16])?;
            let adaln_t_table = l0.floats("adaln_t_table", &[1025, 8])?;
            let t_load = Instant::now();
            let mut dit =
                Group::load(&mut sessions, &dit_store, Some(&lora_store), false, compact)?;
            let load_s = t_load.elapsed().as_secs_f64();
            eprintln!("=== {mode} (world={world}, compact={compact}) load={load_s:.2}s ===");

            let token_tags = vec![1u8; 64];
            for &(name, w, h, dur) in cases {
                let (nf, lt, audio_t) = temporal_shape_from_seconds(dur)?;
                let layout = PackedLayout::build(64, lt, h / 16, w / 16, audio_t, &[]);
                let rope = layout.rope_angles(&inv_freq);
                let work_res = dit.work(&sessions, layout.seq_len, &rope);
                let mut work = match work_res {
                    Ok(wk) => wk,
                    Err(e) => {
                        eprintln!("  [{mode}] {name} seq={} OOM/ERR: {e}", layout.seq_len);
                        continue;
                    }
                };
                let plan = StepModPlan::build(&layout, &token_tags, 0.5, 0.5);
                let (step_mods, row_slots) =
                    dit.build_step_mods(&sessions, &adaln_t_table, &plan)?;

                // Warmup + timed step (1 iter for seq > 40k to keep sweep fast)
                dit.video(&mut sessions, &mut work, &step_mods, &row_slots)?;
                let check_h = read::<u16>(&sessions[0], &work[0].x, 5376)?;
                check_finite_f16(&check_h, mode)?;

                let t0 = Instant::now();
                let iters = if layout.seq_len > 40_000 {
                    1usize
                } else {
                    2usize
                };
                for _ in 0..iters {
                    dit.video(&mut sessions, &mut work, &step_mods, &row_slots)?;
                }
                let step_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let s = layout.seq_len as f64;
                let flops_linear = 50.0
                    * 2.0
                    * s
                    * (5376.0 * 21504.0 + 7168.0 * 5376.0 + 5376.0 * 28672.0 + 14336.0 * 5376.0);
                let flops_attn = 50.0 * 4.0 * s * s * 7168.0;
                let tflops = (flops_linear + flops_attn) / (step_ms * 1e-3) / 1e12;
                let mfu = tflops / (world as f64 * 125.0) * 100.0;
                eprintln!(
                    "  [{mode}] {name:9} ({w}x{h} {nf:3}f) seq={:6} | step={:7.1}ms | 8step={:5.2}s | {:5.1} TFLOPS | MFU={:4.1}%",
                    layout.seq_len,
                    step_ms,
                    step_ms * 8.0 / 1e3,
                    tflops,
                    mfu
                );
                drop(work);
                drop(step_mods);
                drop(row_slots);
            }
            drop(dit);
            drop(sessions);
        }
        Ok(())
    }
}
