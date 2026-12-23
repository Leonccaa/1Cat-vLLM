// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Sol-H3-VAE Fast 24-Layer Non-Causal Windowed ViT3D Decoder.

use super::dit::{Block, Scale, Stage};
use super::video_vae_enc::{IMAGENET_MEAN, IMAGENET_STD, VAE_RATIO, VAE_RATIO_T};
use super::weights::{Linear, Loader, check_finite_f16, half_vec, read, upload};
use anyhow::{Context, Result, ensure};
use onecat_ops::av_vae::{ScatterRows, TailQuerySdpa};
use onecat_ops::dense_vision::{
    DenseAttention, IndexedSegmentNorm, SegmentNextNorm, SegmentReduce, indexed_reduce_add_norm,
};
use onecat_ops::{
    Comm, DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, OnecatVisionLayerNormDesc,
    Session, mem, norm_hc, vision,
};
use onecat_weights::{RawSafetensorsStore as Store, f16_to_f32, f32_to_f16};
use std::collections::BTreeMap;
use std::thread;

pub struct SolVit3dDecoder {
    post: Linear,
    embed: Linear,
    registers: Vec<u16>, // [5, 2048] FP16 (4 register tokens + 1 zero token)
    blocks_per_rank: Vec<Vec<Block>>,
    gamma: Buffer,
    beta: Buffer,
    out: Linear,
}

impl SolVit3dDecoder {
    pub(super) fn load_tp(sessions: &mut [Session], file: &Store) -> Result<Self> {
        let world = sessions.len();
        ensure!(
            matches!(world, 1 | 2 | 4),
            "Sol-VAE supports world size 1, 2, or 4, got {world}"
        );
        let (post, registers, embed, gamma, beta, out) = {
            let s0 = &sessions[0];
            s0.bind_thread()?;
            let l0 = Loader {
                s: s0,
                file,
                lora: None,
                compact: false,
            };
            let post = Linear::from_float(
                s0,
                &l0.floats("post_quant_conv.weight", &[24, 24, 1, 1, 1])?,
                &l0.floats("post_quant_conv.bias", &[24])?,
            )?;
            let mut regs = l0.floats("decoder.register_tokens", &[1, 4, 2048])?;
            regs.resize(5 * 2048, 0.0);
            let embed = l0.dense("decoder.x_embedder", 24, 2048, true)?;
            let gamma = l0.halves("decoder.norm_out.weight", &[2048])?;
            let beta = l0.halves("decoder.norm_out.bias", &[2048])?;
            let out = l0.dense("decoder.proj_out", 2048, 3072, true)?;
            (post, half_vec(&regs), embed, gamma, beta, out)
        };

        let stage = Stage::SolVae(world);
        let blocks_per_rank = thread::scope(|scope| {
            let jobs: Vec<_> = sessions
                .iter_mut()
                .map(|s| {
                    scope.spawn(move || -> Result<Vec<Block>> {
                        s.bind_thread()?;
                        let l = Loader {
                            s,
                            file,
                            lora: None,
                            compact: false,
                        };
                        (0..24)
                            .map(|i| Block::load(&l, stage, i, "decoder.blocks"))
                            .collect()
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|j| {
                    j.join()
                        .map_err(|_| anyhow::anyhow!("Sol-VAE weight loader failed"))?
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(Self {
            post,
            embed,
            registers,
            blocks_per_rank,
            gamma,
            beta,
            out,
        })
    }

    pub(super) fn decode(
        &self,
        sessions: &mut [Session],
        comm: Option<&mut [Comm]>,
        z_in: &[f32],
        lt: usize,
        lh: usize,
        lw: usize,
    ) -> Result<(Vec<u8>, usize)> {
        // Exact NonCausalViT3DDecoder streaming over 5-latent blocks with 16x16 spatial windows,
        // parallelized across TP1 / TP2 / TP4 ranks with fused NVLink/PCIe AllReduce + RMSNorm.
        let world = self.blocks_per_rank.len();
        ensure!(
            sessions.len() == world,
            "Sol-VAE session count {} != loaded ranks {world}",
            sessions.len()
        );
        let s0 = &sessions[0];
        s0.bind_thread()?;
        let tb = 5usize;
        let ws = 16usize;
        let ng = 5usize;
        let hw = lh * lw;
        let nb = lt.div_ceil(tb);
        let mut starts = Vec::with_capacity(nb + 1);
        for b in 0..=nb {
            starts.push((b * tb).min(lt) * hw + b * ng);
        }
        let total_rows = starts[nb];
        let scratch0 = s0.alloc_buffer(0)?;

        // Embed all video latents + insert 5 global tokens at end of each 5-latent block on rank 0
        let mut z_rows = vec![0u16; lt * hw * 24];
        for t in 0..lt {
            for p in 0..hw {
                let row = t * hw + p;
                for c in 0..24 {
                    z_rows[row * 24 + c] = f32_to_f16(z_in[(c * lt + t) * hw + p]);
                }
            }
        }
        let z_gpu = upload(s0, &z_rows)?;
        let post_gpu = s0.alloc_buffer(lt * hw * 24 * 2)?;
        self.post.run(s0, &z_gpu, &post_gpu, lt * hw, &scratch0)?;
        let emb_gpu = s0.alloc_buffer(lt * hw * 2048 * 2)?;
        self.embed
            .run(s0, &post_gpu, &emb_gpu, lt * hw, &scratch0)?;
        let regs_gpu = upload(s0, &self.registers)?;

        let x0 = s0.alloc_buffer(total_rows * 2048 * 2)?;
        let cu0 = s0.compute_stream();
        for (b, &st) in starts.iter().enumerate().take(nb) {
            let t0 = b * tb;
            let t1 = ((b + 1) * tb).min(lt);
            let n_tok = (t1 - t0) * hw;
            mem::memcpy_d2d_async(
                Mut::from_buf_offset(&x0, st * 2048 * 2),
                Ptr::from_buf_offset(&emb_gpu, t0 * hw * 2048 * 2),
                n_tok * 2048 * 2,
                cu0,
            )?;
            mem::memcpy_d2d_async(
                Mut::from_buf_offset(&x0, (st + n_tok) * 2048 * 2),
                Ptr::from_buf(&regs_gpu),
                ng * 2048 * 2,
                cu0,
            )?;
        }
        s0.sync()?;

        // Broadcast embedded `x0` to ranks 1..world before starting parallel TP execution
        let mut xs = Vec::with_capacity(world);
        xs.push(x0);
        for s in sessions.iter().skip(1) {
            s.bind_thread()?;
            let xr = s.alloc_buffer(total_rows * 2048 * 2)?;
            mem::memcpy_d2d_async(
                Mut::from_buf(&xr),
                Ptr::from_buf(&xs[0]),
                total_rows * 2048 * 2,
                s.compute_stream(),
            )?;
            s.sync()?;
            xs.push(xr);
        }

        // Precompute host window-local index & RoPE tables once for parity 0/1 (shared by all ranks)
        let shift_angles = [
            sol_shift_angles(lt, lh, lw, &starts, 0, 0),
            sol_shift_angles(lt, lh, lw, &starts, ws / 2, 2),
        ];
        let shift_windows = [
            sol_windows(lt, lh, lw, &starts, 0, 0),
            sol_windows(lt, lh, lw, &starts, ws / 2, 2),
        ];

        const MAX_WIN_BATCH: usize = 8;
        struct WinBatchHost {
            batch: usize,
            nk: usize,
            ki_cat: Vec<i32>,
            qi_cat: Vec<i32>,
            ang: Vec<f32>,
        }
        let mut win_host: [Vec<WinBatchHost>; 2] = [Vec::new(), Vec::new()];
        let mut blk_ang_host: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
        let mut max_batch_rows = 1usize;
        type WinPair = (Vec<i32>, Vec<i32>);
        for parity in 0..2 {
            let mut groups: BTreeMap<[usize; 7], Vec<WinPair>> = BTreeMap::new();
            for (key, qi, ki) in &shift_windows[parity] {
                groups
                    .entry(*key)
                    .or_default()
                    .push((qi.clone(), ki.clone()));
            }
            for wins in groups.values() {
                for chunk in wins.chunks(MAX_WIN_BATCH) {
                    let b = chunk.len();
                    let nk = chunk[0].1.len();
                    let nq = chunk[0].0.len();
                    let mut ki_cat = Vec::with_capacity(b * nk);
                    let mut qi_cat = Vec::with_capacity(b * nk);
                    for (qi, ki) in chunk {
                        ki_cat.extend_from_slice(ki);
                        qi_cat.extend_from_slice(qi);
                        qi_cat.resize(qi_cat.len() + (nk - nq), -1);
                    }
                    let mut win_ang = Vec::with_capacity(nk * 48);
                    for &idx in &chunk[0].1 {
                        let off = idx as usize * 48;
                        win_ang.extend_from_slice(&shift_angles[parity][off..off + 48]);
                    }
                    max_batch_rows = max_batch_rows.max(b * nk);
                    win_host[parity].push(WinBatchHost {
                        batch: b,
                        nk,
                        ki_cat,
                        qi_cat,
                        ang: win_ang,
                    });
                }
            }
            for b in 0..nb {
                let r0 = starts[b];
                let r1 = starts[b + 1];
                blk_ang_host[parity].push(shift_angles[parity][r0 * 48..r1 * 48].to_vec());
            }
        }

        let local_heads = 32 / world;
        let local_attn_dim = local_heads * 64;
        let local_qkv_dim = local_attn_dim * 3;
        let local_ffn = 8192 / world;

        let comms_slice = if world > 1 {
            let c = comm.context("TP Sol-VAE requires P2P comm")?;
            ensure!(c.len() == world, "Sol-VAE comm world mismatch");
            Some(c)
        } else {
            None
        };

        // Run all 24 Sol-VAE ViT3D transformer blocks across TP ranks in parallel
        let win_host_ref = &win_host;
        let blk_ang_ref = &blk_ang_host;
        let starts_ref = &starts;
        thread::scope(|scope| -> Result<()> {
            let mut comm_opts: Vec<Option<&mut Comm>> = match comms_slice {
                Some(slice) => slice.iter_mut().map(Some).collect(),
                None => (0..world).map(|_| None).collect(),
            };
            let mut jobs = Vec::with_capacity(world);
            for (((s, x_rank), blocks), comm_r) in sessions
                .iter_mut()
                .zip(xs.iter_mut())
                .zip(self.blocks_per_rank.iter())
                .zip(comm_opts.drain(..))
            {
                jobs.push(scope.spawn(move || -> Result<()> {
                    let s: &Session = s;
                    let x_rank: &Buffer = x_rank;
                    let comm_ref: Option<&Comm> = comm_r.as_deref();
                    s.bind_thread()?;
                    let cu = s.compute_stream();
                    let scratch = s.alloc_buffer(0)?;
                    struct WinBatchGpu {
                        batch: usize,
                        nk: usize,
                        ki_cat: Buffer,
                        qi_cat: Buffer,
                        ang: Buffer,
                    }
                    let mut win_gpu: [Vec<WinBatchGpu>; 2] = [Vec::new(), Vec::new()];
                    let mut blk_ang_gpu: [Vec<Buffer>; 2] = [Vec::new(), Vec::new()];
                    for parity in 0..2 {
                        for wh in &win_host_ref[parity] {
                            win_gpu[parity].push(WinBatchGpu {
                                batch: wh.batch,
                                nk: wh.nk,
                                ki_cat: upload(s, &wh.ki_cat)?,
                                qi_cat: upload(s, &wh.qi_cat)?,
                                ang: upload(s, &wh.ang)?,
                            });
                        }
                        for ang in &blk_ang_ref[parity] {
                            blk_ang_gpu[parity].push(upload(s, ang)?);
                        }
                    }

                    let mut norm_buf = s.alloc_buffer(total_rows * 2048 * 2)?;
                    let mut ffn_out = s.alloc_buffer(total_rows * 2048 * 2)?;
                    let qkv_all = s.alloc_buffer(total_rows * local_qkv_dim * 2)?;
                    let attn_buf = s.alloc_buffer(total_rows * local_attn_dim * 2)?;
                    let qkv_win = s.alloc_buffer(max_batch_rows * local_qkv_dim * 2)?;
                    let packed_win = s.alloc_buffer(max_batch_rows * 3 * local_attn_dim * 2)?;
                    let out_win = s.alloc_buffer(max_batch_rows * local_attn_dim * 2)?;
                    let empty_scores = s.alloc_buffer(0)?;
                    let ffn_wide = s.alloc_buffer(total_rows.min(8192) * (local_ffn * 2) * 2)?;
                    let ffn_mid = s.alloc_buffer(total_rows.min(8192) * local_ffn * 2)?;
                    let sp_residual = comm_ref.is_some();

                    // Initial norm1 for layer 0 (layers 1..23 fuse norm1 into the previous FFN AllReduce!)
                    IndexedSegmentNorm {
                        rows: total_rows,
                        width: 2048,
                        slot_stride_vecs: 0,
                        eps: 1e-5,
                        modulation: None,
                        row_slots: None,
                    }
                    .run(s, x_rank, &blocks[0].n1, &norm_buf)?;

                    for (li, blk) in blocks.iter().enumerate() {
                        let parity = li % 2;
                        blk.qkv.run(s, &norm_buf, &qkv_all, total_rows, &scratch)?;

                        // Batched local windows via HMMA884 Register-P FA2 (D=64)
                        for wg in &win_gpu[parity] {
                            let n_rows = wg.batch * wg.nk;
                            onecat_ops::linear::embedding_lookup_fp16(
                                Ptr::from_buf(&wg.ki_cat),
                                Ptr::from_buf(&qkv_all),
                                Mut::from_buf(&qkv_win),
                                n_rows as i32,
                                local_qkv_dim as i32,
                                total_rows as i32,
                                cu,
                            )?;
                            DenseAttention {
                                batch: wg.batch,
                                seq: wg.nk,
                                heads: local_heads,
                                kv: local_heads,
                                dim: 64,
                                eps: 1e-5,
                                causal: false,
                                interleaved: true,
                                norms: None,
                                rope: Some((&wg.ang, 24)),
                            }
                            .forward(
                                s,
                                &qkv_win,
                                &packed_win,
                                &empty_scores,
                                &out_win,
                            )?;
                            ScatterRows {
                                num_rows: n_rows,
                                dst_rows: total_rows,
                                hidden_size: local_attn_dim,
                                accumulate: false,
                            }
                            .run(s, &out_win, &wg.qi_cat, &attn_buf)?;
                        }
                        // Global rows (5 per native 5-latent block) via TailQuerySdpa
                        for (b, ang_gpu) in blk_ang_gpu[parity].iter().enumerate() {
                            let r0 = starts_ref[b];
                            let r1 = starts_ref[b + 1];
                            TailQuerySdpa {
                                seq: r1 - r0,
                                tail_queries: ng,
                                heads: local_heads,
                                dim: 64,
                                pairs: 24,
                                eps: 1e-5,
                            }
                            .run(
                                s,
                                &qkv_all,
                                r0 * local_qkv_dim * 2,
                                Some(ang_gpu),
                                &attn_buf,
                                (r1 - ng) * local_attn_dim * 2,
                            )?;
                        }

                        // Out proj + fused AllReduce/scale1/norm2
                        blk.out.run(s, &attn_buf, &norm_buf, total_rows, &scratch)?;
                        let Scale::Fixed(ref g1, ref g2) = blk.scale else {
                            anyhow::bail!("expected Fixed scale in Sol-VAE");
                        };
                        indexed_reduce_add_norm(
                            s,
                            &norm_buf,
                            x_rank,
                            None,
                            total_rows,
                            2048,
                            SegmentReduce {
                                comm: comm_ref,
                                gate: Some((g1, 0)),
                                next_norm: Some(SegmentNextNorm {
                                    gamma: &blk.n2,
                                    modulation: None,
                                    eps: 1e-5,
                                }),
                                sp_residual,
                            },
                        )?;

                        // Chunked TP FFN + fused AllReduce/scale2/(next layer norm1)
                        let mut off = 0usize;
                        while off < total_rows {
                            let cur = (total_rows - off).min(8192);
                            blk.up.gemm_offset(
                                s,
                                (&norm_buf, off * 2048 * 2),
                                &blk.up.weight,
                                (&ffn_wide, 0),
                                cur,
                                0.0,
                            )?;
                            norm_hc::silu_and_mul_fp16(
                                Ptr::from_buf(&ffn_wide),
                                Mut::from_buf(&ffn_mid),
                                cur as i32,
                                local_ffn as i32,
                                0.0,
                                cu,
                            )?;
                            blk.down.gemm_offset(
                                s,
                                (&ffn_mid, 0),
                                &blk.down.weight,
                                (&ffn_out, off * 2048 * 2),
                                cur,
                                0.0,
                            )?;
                            off += cur;
                        }
                        let next_norm = blocks.get(li + 1).map(|next| SegmentNextNorm {
                            gamma: &next.n1,
                            modulation: None,
                            eps: 1e-5,
                        });
                        indexed_reduce_add_norm(
                            s,
                            &ffn_out,
                            x_rank,
                            None,
                            total_rows,
                            2048,
                            SegmentReduce {
                                comm: comm_ref,
                                gate: Some((g2, 0)),
                                next_norm,
                                sp_residual,
                            },
                        )?;
                        if li + 1 < blocks.len() {
                            std::mem::swap(&mut norm_buf, &mut ffn_out);
                        }
                    }
                    s.sync()?;
                    Ok(())
                }));
            }
            for job in jobs {
                job.join()
                    .map_err(|_| anyhow::anyhow!("Sol-VAE TP worker failed"))??;
            }
            Ok(())
        })?;

        // Final norm + proj_out on rank 0 + parallel CPU unpatchify (trim 3 frames per 5-latent block)
        let s0 = &sessions[0];
        s0.bind_thread()?;
        let cu0 = s0.compute_stream();
        let scratch0 = s0.alloc_buffer(0)?;
        let x_final = &xs[0];
        let h_px = lh * VAE_RATIO;
        let w_px = lw * VAE_RATIO;
        let frame_bytes = h_px * w_px * 3;
        let out_frames = lt * VAE_RATIO_T - 3 * nb;
        let mut rgb8 = vec![0u8; out_frames * frame_bytes];
        let norm_out_buf = s0.alloc_buffer(tb * hw * 2048 * 2)?;
        let proj_buf = s0.alloc_buffer(tb * hw * 3072 * 2)?;
        let mut frame_cursor = 0usize;
        for b in 0..nb {
            let r0 = starts[b];
            let n_tok = (starts[b + 1] - ng) - r0;
            let ct = n_tok / hw;
            vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: Ptr::from_buf_offset(x_final, r0 * 2048 * 2).as_ptr(),
                    gamma: self.gamma.as_ptr(),
                    beta: self.beta.as_ptr(),
                    output: norm_out_buf.as_mut_ptr(),
                    num_tokens: n_tok as i32,
                    hidden_size: 2048,
                    eps: 1e-5,
                    ..Default::default()
                },
                cu0,
            )?;
            self.out
                .run(s0, &norm_out_buf, &proj_buf, n_tok, &scratch0)?;
            let raw = read::<u16>(s0, &proj_buf, n_tok * 3072)?;
            check_finite_f16(&raw, "Sol-VAE")?;
            let f_blk = ct * 4;
            let keep = f_blk - 3;
            let dst_slice =
                &mut rgb8[frame_cursor * frame_bytes..(frame_cursor + keep) * frame_bytes];
            let raw_ref = &raw;
            thread::scope(|scope| {
                for (fi, frame_dst) in dst_slice.chunks_mut(frame_bytes).enumerate() {
                    let f = fi + 3;
                    scope.spawn(move || {
                        let t = f / 4;
                        let pt = f % 4;
                        for yy in 0..h_px {
                            let y = yy / 16;
                            let py = yy % 16;
                            let row_off = yy * w_px * 3;
                            for xx in 0..w_px {
                                let x_idx = xx / 16;
                                let px = xx % 16;
                                let tok = (t * lh + y) * lw + x_idx;
                                let base = tok * 3072;
                                let out_i = row_off + xx * 3;
                                for c in 0..3 {
                                    let src = base + (((c * 4 + pt) * 16 + py) * 16 + px);
                                    let v = f16_to_f32(raw_ref[src]) * IMAGENET_STD[c]
                                        + IMAGENET_MEAN[c];
                                    frame_dst[out_i + c] =
                                        (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                                }
                            }
                        }
                    });
                }
            });
            frame_cursor += keep;
        }
        Ok((rgb8, out_frames))
    }
}

fn spans(n: usize, shift: usize, size: usize) -> Vec<(usize, usize)> {
    let count = (n + shift).div_ceil(size);
    let mut out = Vec::new();
    for i in 0..count {
        let lo = (i * size).saturating_sub(shift);
        let hi = ((i + 1) * size).saturating_sub(shift).min(n);
        if hi > lo {
            out.push((lo, hi));
        }
    }
    out
}

fn sol_shift_angles(
    lt: usize,
    lh: usize,
    lw: usize,
    starts: &[usize],
    s_xy: usize,
    s_t: usize,
) -> Vec<f32> {
    let total = *starts.last().unwrap_or(&0);
    let mut ids = vec![[0f32; 3]; total];
    let hw = lh * lw;
    for t in 0..lt {
        let b = t / 5;
        let tv = (((t + s_t) % 5) as f32 + 0.5) / 5.0 * 2.0 - 1.0;
        for y in 0..lh {
            let yv = (((y + s_xy) % 16) as f32 + 0.5) / 16.0 * 2.0 - 1.0;
            for x in 0..lw {
                let xv = (((x + s_xy) % 16) as f32 + 0.5) / 16.0 * 2.0 - 1.0;
                let row = starts[b] + (t - b * 5) * hw + y * lw + x;
                ids[row] = [tv, yv, xv];
            }
        }
    }
    let mut angles = Vec::with_capacity(total * 48);
    for id in ids {
        for v in id {
            for j in 0..8 {
                let theta = std::f32::consts::TAU * v * 100.0f32.powf(-(j as f32) / 8.0);
                angles.extend([theta.cos(), theta.sin()]);
            }
        }
    }
    angles
}

fn sol_windows(
    lt: usize,
    lh: usize,
    lw: usize,
    starts: &[usize],
    s_xy: usize,
    s_t: usize,
) -> Vec<([usize; 7], Vec<i32>, Vec<i32>)> {
    let hw = lh * lw;
    let mut wins = Vec::new();
    for (t_lo, t_hi) in spans(lt, s_t, 5) {
        let b0 = t_lo / 5;
        let b1 = (t_hi - 1) / 5;
        let mut gk = Vec::new();
        for b in b0..=b1 {
            let g0 = starts[b + 1] - 5;
            for g in 0..5 {
                gk.push((g0 + g) as i32);
            }
        }
        for (y_lo, y_hi) in spans(lh, s_xy, 16) {
            for (x_lo, x_hi) in spans(lw, s_xy, 16) {
                let mut qi = Vec::new();
                for t in t_lo..t_hi {
                    let b = t / 5;
                    for y in y_lo..y_hi {
                        for x in x_lo..x_hi {
                            qi.push((starts[b] + (t - b * 5) * hw + y * lw + x) as i32);
                        }
                    }
                }
                let mut ki = qi.clone();
                ki.extend_from_slice(&gk);
                let key = [
                    t_hi - t_lo,
                    (t_lo + s_t) % 5,
                    y_hi - y_lo,
                    (y_lo + s_xy) % 16,
                    x_hi - x_lo,
                    (x_lo + s_xy) % 16,
                    gk.len(),
                ];
                wins.push((key, qi, ki));
            }
        }
    }
    wins
}
