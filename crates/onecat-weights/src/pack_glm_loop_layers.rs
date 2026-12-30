// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`GlmLoop`) per-channel FP8, absorbed W_UK/W_UV, and
// streaming MXFP4 expert layer packing helpers.

use anyhow::{Result, bail};

use crate::gguf::f32_to_f16;

use crate::pack_dsv41_layers::{
    Fp8Mode, PreparedRepEntry, PreparedShardedEntry, write_sharded_entries_parallel,
};
use crate::pack_ops::concat_rows;
use crate::pack_qwen4_aux::{
    append_col_split_tp, packer_threads, row_slice_bytes, run_ordered_pipeline, split_cols_tp,
    write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw};

const MXFP4_EXPERT_BATCH: usize = 16;

fn resolve_fp8_scale_key(store: &RawSafetensorsStore, hf_prefix: &str) -> Result<String> {
    for suffix in ["weight_scale", "weight_scale_inv", "scale"] {
        let k = format!("{hf_prefix}.{suffix}");
        if store.has(&k) {
            return Ok(k);
        }
    }
    bail!("GLM-5.4 FP8 module '{hf_prefix}' missing scale tensor")
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as i32;
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    if exp == 0 {
        sign * (mant as f32) * (1.0 / 512.0)
    } else {
        sign * (1.0 + (mant as f32) * 0.125) * 2.0f32.powi(exp - 7)
    }
}

fn normalize_scale_shape(shape: &[usize]) -> Result<(usize, usize)> {
    match shape {
        [r, c] => Ok((*r, *c)),
        [r] => Ok((*r, 1)),
        [] => Ok((1, 1)),
        other => bail!("unsupported FP8 scale shape {other:?}"),
    }
}

pub(crate) fn prepare_glm_rep_fp8_linear(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
) -> Result<[PreparedRepEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk = resolve_fp8_scale_key(store, hf_prefix)?;
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let (sr, sc) = normalize_scale_shape(&sm.shape)?;
    let wb = store.read_tensor(&wk)?;
    let sb = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    Ok([
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight"),
            bytes: wb,
            dtype: wm.dtype.onecw_name(),
            layout: "fp8_block32",
            shape: wm.shape.iter().map(|&d| d as i64).collect(),
        },
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            bytes: sb,
            dtype: "fp32",
            layout: "fp8_block32",
            shape: vec![sr as i64, sc as i64],
        },
    ])
}

pub(crate) fn prepare_glm_sharded_fp8_linear(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
    mode: Fp8Mode,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk = resolve_fp8_scale_key(store, hf_prefix)?;
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let (sr, sc) = normalize_scale_shape(&sm.shape)?;
    let w_dtype = wm.dtype.onecw_name();
    let w_raw = store.read_tensor(&wk)?;
    let s_f32 = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    let w_eb = wm.dtype.elem_bytes();

    match mode {
        Fp8Mode::Col => {
            if !wm.shape[0].is_multiple_of(tp) {
                bail!("'{wk}' rows={} not divisible by tp={tp}", wm.shape[0]);
            }
            let wc = wm.shape[0] / tp;
            let mut w_out = Vec::with_capacity(tp);
            let mut s_out = Vec::with_capacity(tp);
            let s_shape = if sr == 1 {
                for r in 0..tp {
                    w_out.push(row_slice_bytes(&w_raw, &wm.shape, w_eb, r * wc, wc)?.to_vec());
                    s_out.push(s_f32.clone());
                }
                vec![1i64, sc as i64]
            } else {
                if !sr.is_multiple_of(tp) {
                    bail!("'{sk}' scale rows={sr} not divisible by tp={tp}");
                }
                let sc_r = sr / tp;
                for r in 0..tp {
                    w_out.push(row_slice_bytes(&w_raw, &wm.shape, w_eb, r * wc, wc)?.to_vec());
                    s_out.push(row_slice_bytes(&s_f32, &[sr, sc], 4, r * sc_r, sc_r)?.to_vec());
                }
                vec![sc_r as i64, sc as i64]
            };
            Ok([
                PreparedShardedEntry {
                    name: format!("{canon_prefix}.weight"),
                    dtype: w_dtype,
                    layout: "fp8_block32",
                    shape: vec![wc as i64, wm.shape[1] as i64],
                    per_rank: w_out,
                },
                PreparedShardedEntry {
                    name: format!("{canon_prefix}.weight_scale_inv"),
                    dtype: "fp32",
                    layout: "fp8_block32",
                    shape: s_shape,
                    per_rank: s_out,
                },
            ])
        }
        Fp8Mode::Row => {
            if !wm.shape[1].is_multiple_of(tp) {
                bail!("'{wk}' cols={} not divisible by tp={tp}", wm.shape[1]);
            }
            let wc = wm.shape[1] / tp;
            let w_out = split_cols_tp(&w_raw, wm.shape[0], wm.shape[1], w_eb, tp)?;
            let (s_out, s_shape) = if sc == 1 {
                // Per-channel [N, 1] scale is invariant across K -> replicate across TP ranks!
                (vec![s_f32; tp], vec![sr as i64, 1i64])
            } else {
                if !sc.is_multiple_of(tp) {
                    bail!("'{sk}' scale cols={sc} not divisible by tp={tp}");
                }
                let sc_c = sc / tp;
                (
                    split_cols_tp(&s_f32, sr, sc, 4, tp)?,
                    vec![sr as i64, sc_c as i64],
                )
            };
            Ok([
                PreparedShardedEntry {
                    name: format!("{canon_prefix}.weight"),
                    dtype: w_dtype,
                    layout: "fp8_block32",
                    shape: vec![wm.shape[0] as i64, wc as i64],
                    per_rank: w_out,
                },
                PreparedShardedEntry {
                    name: format!("{canon_prefix}.weight_scale_inv"),
                    dtype: "fp32",
                    layout: "fp8_block32",
                    shape: s_shape,
                    per_rank: s_out,
                },
            ])
        }
        Fp8Mode::Replicated => bail!("use prepare_glm_rep_fp8_linear for replicated mode"),
    }
}

/// Fused col-sharded Per-Channel FP8 SwiGLU `gate_up_proj` + row-sharded `down_proj`.
pub(crate) fn prepare_glm_fp8_mlp_entries(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    dst_prefix: &str,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let gk = format!("{src_prefix}.gate_proj.weight");
    let uk = format!("{src_prefix}.up_proj.weight");
    let gsk = resolve_fp8_scale_key(store, &format!("{src_prefix}.gate_proj"))?;
    let usk = resolve_fp8_scale_key(store, &format!("{src_prefix}.up_proj"))?;

    let gm = store
        .meta(&gk)
        .ok_or_else(|| anyhow::anyhow!("missing '{gk}'"))?;
    let um = store
        .meta(&uk)
        .ok_or_else(|| anyhow::anyhow!("missing '{uk}'"))?;
    let gsm = store
        .meta(&gsk)
        .ok_or_else(|| anyhow::anyhow!("missing '{gsk}'"))?;
    let usm = store
        .meta(&usk)
        .ok_or_else(|| anyhow::anyhow!("missing '{usk}'"))?;
    let (gsr, gsc) = normalize_scale_shape(&gsm.shape)?;
    let (usr, usc) = normalize_scale_shape(&usm.shape)?;
    if !gm.shape[0].is_multiple_of(tp)
        || gm.shape != um.shape
        || gsr != usr
        || gsc != usc
        || !gsr.is_multiple_of(tp)
    {
        bail!(
            "GLM-5.4 FP8 MLP '{src_prefix}' incompatible gate/up shapes w={:?}/{:?} s=({gsr},{gsc})/({usr},{usc}) for tp={tp}",
            gm.shape,
            um.shape
        );
    }
    let inter_local = gm.shape[0] / tp;
    let s_local = gsr / tp;
    let w_dtype = gm.dtype.onecw_name();
    let g_raw = store.read_tensor(&gk)?;
    let u_raw = store.read_tensor(&uk)?;
    let gs_f32 = bytes_to_f32_raw(gsm.dtype, &store.read_tensor(&gsk)?)?;
    let us_f32 = bytes_to_f32_raw(usm.dtype, &store.read_tensor(&usk)?)?;
    let w_eb = gm.dtype.elem_bytes();

    let mut gu_w = Vec::with_capacity(tp);
    let mut gu_s = Vec::with_capacity(tp);
    for r in 0..tp {
        let gr = row_slice_bytes(&g_raw, &gm.shape, w_eb, r * inter_local, inter_local)?;
        let ur = row_slice_bytes(&u_raw, &um.shape, w_eb, r * inter_local, inter_local)?;
        gu_w.push(concat_rows(&[gr, ur]));
        let gsr_b = row_slice_bytes(&gs_f32, &[gsr, gsc], 4, r * s_local, s_local)?;
        let usr_b = row_slice_bytes(&us_f32, &[usr, usc], 4, r * s_local, s_local)?;
        gu_s.push(concat_rows(&[gsr_b, usr_b]));
    }
    let down = prepare_glm_sharded_fp8_linear(
        store,
        &format!("{src_prefix}.down_proj"),
        &format!("{dst_prefix}.down_proj"),
        Fp8Mode::Row,
        tp,
    )?;
    let mut out = Vec::with_capacity(4);
    out.push(PreparedShardedEntry {
        name: format!("{dst_prefix}.gate_up_proj.weight"),
        dtype: w_dtype,
        layout: "fp8_block32",
        shape: vec![(2 * inter_local) as i64, gm.shape[1] as i64],
        per_rank: gu_w,
    });
    out.push(PreparedShardedEntry {
        name: format!("{dst_prefix}.gate_up_proj.weight_scale_inv"),
        dtype: "fp32",
        layout: "fp8_block32",
        shape: vec![(2 * s_local) as i64, gsc as i64],
        per_rank: gu_s,
    });
    out.extend(down);
    Ok(out)
}

/// Dequantizes Per-Channel FP8 `kv_b_proj` (`[H*(qk_nope+v_dim), kv_lora]`) into TP-sharded
/// contiguous FP16 absorbed matrices:
///   - `w_uk`: `[local_heads, kv_lora (512), qk_nope (192)]` (transposed for `q_nope @ W_UK_T^T`)
///   - `w_uv`: `[local_heads, v_dim (256), kv_lora (512)]` (for `o_latent @ W_UV^T`)
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_glm_absorbed_kv_b_entries(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    dst_attn_prefix: &str,
    num_heads: usize,
    qk_nope: usize,
    v_dim: usize,
    kv_lora: usize,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk = resolve_fp8_scale_key(store, hf_prefix)?;
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let per_head = qk_nope + v_dim;
    let total_rows = num_heads * per_head;
    if wm.shape != [total_rows, kv_lora] || !num_heads.is_multiple_of(tp) {
        bail!(
            "GLM-5.4 '{wk}' expected [{total_rows}, {kv_lora}], got {:?} (tp={tp})",
            wm.shape
        );
    }
    let (sr, sc) = normalize_scale_shape(&sm.shape)?;
    let w_raw = store.read_tensor(&wk)?;
    let s_raw = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    let s_f32: Vec<f32> = s_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let bn = (total_rows / sr).max(1);
    let bk = (kv_lora / sc).max(1);

    let local_heads = num_heads / tp;
    let mut uk_ranks = Vec::with_capacity(tp);
    let mut uv_ranks = Vec::with_capacity(tp);

    for r in 0..tp {
        let mut uk_bytes = vec![0u8; local_heads * kv_lora * qk_nope * 2];
        let mut uv_bytes = vec![0u8; local_heads * v_dim * kv_lora * 2];
        for lh in 0..local_heads {
            let gh = r * local_heads + lh;
            let row0 = gh * per_head;
            // K_nope rows [0..qk_nope] -> transpose to [kv_lora, qk_nope] FP16
            for d in 0..qk_nope {
                let g_row = row0 + d;
                let w_off = g_row * kv_lora;
                let sb = (g_row / bn) * sc;
                for c in 0..kv_lora {
                    let scale = s_f32[sb + (c / bk)];
                    let val = fp8_e4m3_to_f32(w_raw[w_off + c]) * scale;
                    let bits = f32_to_f16(val).to_le_bytes();
                    let dst = ((lh * kv_lora + c) * qk_nope + d) * 2;
                    uk_bytes[dst] = bits[0];
                    uk_bytes[dst + 1] = bits[1];
                }
            }
            // V rows [qk_nope..qk_nope+v_dim] -> contiguous [v_dim, kv_lora] FP16
            for d in 0..v_dim {
                let g_row = row0 + qk_nope + d;
                let w_off = g_row * kv_lora;
                let sb = (g_row / bn) * sc;
                let dst_row = (lh * v_dim + d) * kv_lora * 2;
                for c in 0..kv_lora {
                    let scale = s_f32[sb + (c / bk)];
                    let val = fp8_e4m3_to_f32(w_raw[w_off + c]) * scale;
                    let bits = f32_to_f16(val).to_le_bytes();
                    uv_bytes[dst_row + c * 2] = bits[0];
                    uv_bytes[dst_row + c * 2 + 1] = bits[1];
                }
            }
        }
        uk_ranks.push(uk_bytes);
        uv_ranks.push(uv_bytes);
    }

    Ok([
        PreparedShardedEntry {
            name: format!("{dst_attn_prefix}.w_uk.weight"),
            dtype: "fp16",
            layout: "row_major",
            shape: vec![local_heads as i64, kv_lora as i64, qk_nope as i64],
            per_rank: uk_ranks,
        },
        PreparedShardedEntry {
            name: format!("{dst_attn_prefix}.w_uv.weight"),
            dtype: "fp16",
            layout: "row_major",
            shape: vec![local_heads as i64, v_dim as i64, kv_lora as i64],
            per_rank: uv_ranks,
        },
    ])
}

struct Mxfp4Batch {
    w_ranks: Vec<Vec<u8>>,
    s_ranks: Vec<Vec<u8>>,
}

/// Streams GLM-5.4 MXFP4 routed experts (`mlp.experts.{e}.{gate,up,down}_proj.{weight,weight_scale}`)
/// into canonical `layers.{l}.mlp.experts.{w13,w2}.{weight,scale}` (`mxfp4_v41` QPN-ready layout).
pub(crate) fn emit_glm_mxfp4_experts_streaming(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    num_experts: usize,
    checksum: bool,
) -> Result<()> {
    let tp = writers.len();
    let ep0 = format!("{src_lp}.mlp.experts.0");
    let w1m = store
        .meta(&format!("{ep0}.gate_proj.weight"))
        .ok_or_else(|| anyhow::anyhow!("missing '{ep0}.gate_proj.weight'"))?;
    let w2m = store
        .meta(&format!("{ep0}.down_proj.weight"))
        .ok_or_else(|| anyhow::anyhow!("missing '{ep0}.down_proj.weight'"))?;
    let inter_full = w1m.shape[0];
    let h_half = w1m.shape[1];
    let hidden = w2m.shape[0];
    let h_groups = h_half / 16;

    if !inter_full.is_multiple_of(tp) {
        bail!("inter_full={inter_full} not divisible by tp={tp}");
    }
    let inter_local = inter_full / tp;
    if !inter_local.is_multiple_of(32) {
        bail!("inter_local={inter_local} must be a multiple of 32 for MXFP4");
    }
    let i_local_half = inter_local / 2;
    let i_local_groups = inter_local / 32;
    let num_batches = num_experts.div_ceil(MXFP4_EXPERT_BATCH);
    let workers = packer_threads().min(4);

    // Pass A: W13 = concat(gate_proj, up_proj) per TP rank.
    let w13_nbytes = (num_experts * 2 * inter_local * h_half) as u64;
    let mut w13_scales: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * 2 * inter_local * h_groups))
        .collect();
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{dst_lp}.mlp.experts.w13.weight"),
            "mxfp4_e2m1",
            "mxfp4_v41",
            vec![num_experts as i64, (2 * inter_local) as i64, h_half as i64],
            w13_nbytes,
            false,
            1.0,
            checksum,
        )?;
    }
    run_ordered_pipeline(
        num_batches,
        3,
        workers,
        |b_idx| -> Result<Mxfp4Batch> {
            let e_start = b_idx * MXFP4_EXPERT_BATCH;
            let e_end = (e_start + MXFP4_EXPERT_BATCH).min(num_experts);
            let cnt = e_end - e_start;
            let mut w_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * 2 * inter_local * h_half))
                .collect();
            let mut s_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * 2 * inter_local * h_groups))
                .collect();
            for e in e_start..e_end {
                let ep = format!("{src_lp}.mlp.experts.{e}");
                let (w1k, w3k) = (
                    format!("{ep}.gate_proj.weight"),
                    format!("{ep}.up_proj.weight"),
                );
                let (s1k, s3k) = (
                    format!("{ep}.gate_proj.weight_scale"),
                    format!("{ep}.up_proj.weight_scale"),
                );
                let m_w1 = store
                    .meta(&w1k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{w1k}'"))?;
                let m_w3 = store
                    .meta(&w3k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{w3k}'"))?;
                let m_s1 = store
                    .meta(&s1k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{s1k}'"))?;
                let m_s3 = store
                    .meta(&s3k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{s3k}'"))?;
                let w1_raw = store.read_tensor(&w1k)?;
                let w3_raw = store.read_tensor(&w3k)?;
                let s1_raw = store.read_tensor(&s1k)?;
                let s3_raw = store.read_tensor(&s3k)?;
                let (w1_eb, w3_eb) = (m_w1.dtype.elem_bytes(), m_w3.dtype.elem_bytes());
                let (s1_eb, s3_eb) = (m_s1.dtype.elem_bytes(), m_s3.dtype.elem_bytes());
                for r in 0..tp {
                    let row0 = r * inter_local;
                    w_ranks[r].extend_from_slice(row_slice_bytes(
                        &w1_raw,
                        &m_w1.shape,
                        w1_eb,
                        row0,
                        inter_local,
                    )?);
                    w_ranks[r].extend_from_slice(row_slice_bytes(
                        &w3_raw,
                        &m_w3.shape,
                        w3_eb,
                        row0,
                        inter_local,
                    )?);
                    s_ranks[r].extend_from_slice(row_slice_bytes(
                        &s1_raw,
                        &m_s1.shape,
                        s1_eb,
                        row0,
                        inter_local,
                    )?);
                    s_ranks[r].extend_from_slice(row_slice_bytes(
                        &s3_raw,
                        &m_s3.shape,
                        s3_eb,
                        row0,
                        inter_local,
                    )?);
                }
            }
            Ok(Mxfp4Batch { w_ranks, s_ranks })
        },
        |_b_idx, batch| {
            write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&batch.w_ranks[r]))?;
            for (dst, src) in w13_scales.iter_mut().zip(&batch.s_ranks) {
                dst.extend_from_slice(src);
            }
            Ok(())
        },
    )?;
    write_ranks_parallel(writers, |r, w| {
        w.end_streamed_tensor()?;
        w.add_tensor(
            format!("{dst_lp}.mlp.experts.w13.scale"),
            Some(&w13_scales[r]),
            "uint8",
            "mxfp4_v41",
            vec![
                num_experts as i64,
                (2 * inter_local) as i64,
                h_groups as i64,
            ],
            w13_scales[r].len() as u64,
            false,
            1.0,
            checksum,
        )
    })?;

    // Pass B: W2 = down_proj col-split across TP ranks.
    let w2_nbytes = (num_experts * hidden * i_local_half) as u64;
    let mut w2_scales: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * hidden * i_local_groups))
        .collect();
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{dst_lp}.mlp.experts.w2.weight"),
            "mxfp4_e2m1",
            "mxfp4_v41",
            vec![num_experts as i64, hidden as i64, i_local_half as i64],
            w2_nbytes,
            false,
            1.0,
            checksum,
        )?;
    }
    run_ordered_pipeline(
        num_batches,
        3,
        workers,
        |b_idx| -> Result<Mxfp4Batch> {
            let e_start = b_idx * MXFP4_EXPERT_BATCH;
            let e_end = (e_start + MXFP4_EXPERT_BATCH).min(num_experts);
            let cnt = e_end - e_start;
            let mut w_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * hidden * i_local_half))
                .collect();
            let mut s_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * hidden * i_local_groups))
                .collect();
            for e in e_start..e_end {
                let ep = format!("{src_lp}.mlp.experts.{e}");
                let (w2k, s2k) = (
                    format!("{ep}.down_proj.weight"),
                    format!("{ep}.down_proj.weight_scale"),
                );
                let m_w2 = store
                    .meta(&w2k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{w2k}'"))?;
                let m_s2 = store
                    .meta(&s2k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{s2k}'"))?;
                let w2_raw = store.read_tensor(&w2k)?;
                let s2_raw = store.read_tensor(&s2k)?;
                append_col_split_tp(
                    &w2_raw,
                    hidden,
                    i_local_half * tp,
                    m_w2.dtype.elem_bytes(),
                    &mut w_ranks,
                )?;
                append_col_split_tp(
                    &s2_raw,
                    hidden,
                    i_local_groups * tp,
                    m_s2.dtype.elem_bytes(),
                    &mut s_ranks,
                )?;
            }
            Ok(Mxfp4Batch { w_ranks, s_ranks })
        },
        |_b_idx, batch| {
            write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&batch.w_ranks[r]))?;
            for (dst, src) in w2_scales.iter_mut().zip(&batch.s_ranks) {
                dst.extend_from_slice(src);
            }
            Ok(())
        },
    )?;
    write_ranks_parallel(writers, |r, w| {
        w.end_streamed_tensor()?;
        w.add_tensor(
            format!("{dst_lp}.mlp.experts.w2.scale"),
            Some(&w2_scales[r]),
            "uint8",
            "mxfp4_v41",
            vec![num_experts as i64, hidden as i64, i_local_groups as i64],
            w2_scales[r].len() as u64,
            false,
            1.0,
            checksum,
        )
    })
}

pub(crate) fn write_glm_sharded_entries(
    writers: &mut [StreamingOnecwWriter],
    entries: &[PreparedShardedEntry],
    checksum: bool,
) -> Result<()> {
    write_sharded_entries_parallel(writers, entries, checksum)
}
