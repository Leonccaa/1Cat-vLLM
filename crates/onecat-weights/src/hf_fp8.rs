// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-Rust HuggingFace Safetensors FP8 linear packing helpers
// (blockwise `weight_scale_inv`, per-channel/per-tensor `weight_scale` for TP1/2/4/8).

use anyhow::{Context, Result, bail};

use crate::hf_linear::{
    RankCtx, ShardMode, dequant_fp8_2d_to_fp16, emit_fp8_pair, emit_fp16_tensor,
    slice_2d_bytes_for_rank, slice_2d_for_rank, slice_gdn_qkv_rows, slice_q_and_gate_2d,
};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_f32, concat_rows, deinterleave_q_and_gate, infer_fp8_block_size};
use crate::source::{SourceDtype, SourceTensorMeta, WeightSource};

/// Resolves the FP8 scale tensor key for `hf_prefix`, preferring official blockwise
/// `.weight_scale_inv` and falling back to compressed-tensors `.weight_scale`.
pub(crate) fn resolve_fp8_scale_key(src: &dyn WeightSource, hf_prefix: &str) -> Result<String> {
    let inv_key = format!("{hf_prefix}.weight_scale_inv");
    if src.meta(&inv_key).is_some() {
        return Ok(inv_key);
    }
    let scale_key = format!("{hf_prefix}.weight_scale");
    if src.meta(&scale_key).is_some() {
        return Ok(scale_key);
    }
    let w_key = format!("{hf_prefix}.weight");
    if let Some(wm) = src.meta(&w_key) {
        bail!(
            "FP8 weight '{w_key}' (dtype={:?}, shape={:?}) missing both '.weight_scale_inv' and '.weight_scale'",
            wm.dtype,
            wm.shape
        );
    }
    bail!("FP8 module '{hf_prefix}' missing scale tensor ('.weight_scale_inv' or '.weight_scale')")
}

/// Normalizes a 2D `[s_rows, s_cols]`, 1D `[s_rows]`, or scalar `[]` FP8 scale shape into
/// `(s_rows, s_cols)`.
pub(crate) fn fp8_scale_dims(meta: &SourceTensorMeta, s_key: &str) -> Result<(usize, usize)> {
    let (s_rows, s_cols) = match meta.shape.as_slice() {
        [sr, sc] => (*sr, *sc),
        [sr] => (*sr, 1),
        [] => (1, 1),
        other => bail!(
            "unsupported FP8 scale shape {other:?} for '{s_key}' (dtype={:?})",
            meta.dtype
        ),
    };
    if s_rows == 0 || s_cols == 0 {
        bail!(
            "invalid zero-sized FP8 scale shape {:?} for '{s_key}' (dtype={:?})",
            meta.shape,
            meta.dtype
        );
    }
    Ok((s_rows, s_cols))
}

fn convert_scale_f32(meta: &SourceTensorMeta, s_key: &str, raw: &[u8]) -> Result<Vec<u8>> {
    bytes_to_f32(meta.dtype, raw).with_context(|| {
        format!(
            "failed to convert FP8 scale '{s_key}' (dtype={:?}, shape={:?}) to FP32",
            meta.dtype, meta.shape
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn can_slice_fp8_scale(
    s_key: &str,
    w_rows: usize,
    w_cols: usize,
    s_rows: usize,
    s_cols: usize,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> bool {
    if ctx.tp_size == 1 {
        return true;
    }
    let bn = infer_fp8_block_size(w_rows, s_rows);
    let bk = infer_fp8_block_size(w_cols, s_cols);
    // Blockwise `.weight_scale_inv` with `[1, 1]` on a small layer preserves legacy FP16 fallback
    // when its scale axis is not divisible by TP; per-channel/per-tensor `.weight_scale` (and
    // per-channel `[N, 1]` `.weight_scale_inv`) safely replicates a singleton axis across TP ranks.
    let replicate_row_unit = s_key.ends_with(".weight_scale");
    let replicate_col_unit = s_key.ends_with(".weight_scale") || (s_rows == w_rows && s_cols == 1);
    match mode {
        ShardMode::Row => {
            (replicate_col_unit && s_cols == 1 && w_cols.is_multiple_of(ctx.tp_size))
                || (w_cols == s_cols * bk && s_cols.is_multiple_of(ctx.tp_size))
        }
        ShardMode::Col => {
            (replicate_row_unit && s_rows == 1 && w_rows.is_multiple_of(ctx.tp_size))
                || (w_rows == s_rows * bn && s_rows.is_multiple_of(ctx.tp_size))
        }
        ShardMode::KvCol => {
            if let Some(kvh) = kv_heads
                && kvh > 0
                && kvh < ctx.tp_size
            {
                ctx.tp_size.is_multiple_of(kvh)
                    && ((replicate_row_unit && s_rows == 1 && w_rows.is_multiple_of(kvh))
                        || (w_rows == s_rows * bn && s_rows.is_multiple_of(kvh)))
            } else {
                (replicate_row_unit && s_rows == 1 && w_rows.is_multiple_of(ctx.tp_size))
                    || (w_rows == s_rows * bn && s_rows.is_multiple_of(ctx.tp_size))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_fp8_scale_for_rank(
    src: &dyn WeightSource,
    s_key: &str,
    s_meta: &SourceTensorMeta,
    s_rows: usize,
    s_cols: usize,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<(Vec<u8>, [usize; 2])> {
    let tp = ctx.tp_size;
    if tp == 1 {
        let raw = src.read_tensor_vec(s_key)?;
        return Ok((convert_scale_f32(s_meta, s_key, &raw)?, [s_rows, s_cols]));
    }
    match mode {
        ShardMode::Row => {
            if s_cols == 1 {
                // Per-channel `[N, 1]` / `[N]` or per-tensor `[1, 1]` scale is constant across K;
                // replicate verbatim across TP ranks while sharding weights along columns.
                let raw = src.read_tensor_vec(s_key)?;
                Ok((convert_scale_f32(s_meta, s_key, &raw)?, [s_rows, 1]))
            } else {
                let (raw, sh, _) = slice_2d_for_rank(src, s_key, ShardMode::Row, ctx, kv_heads)?;
                Ok((convert_scale_f32(s_meta, s_key, &raw)?, sh))
            }
        }
        ShardMode::Col => {
            if s_rows == 1 {
                let raw = src.read_tensor_vec(s_key)?;
                Ok((convert_scale_f32(s_meta, s_key, &raw)?, [1, s_cols]))
            } else {
                let chunk = s_rows / tp;
                let raw = src.read_row_slice(s_key, ctx.rank * chunk, chunk)?;
                Ok((convert_scale_f32(s_meta, s_key, &raw)?, [chunk, s_cols]))
            }
        }
        ShardMode::KvCol => {
            if s_rows == 1 {
                let raw = src.read_tensor_vec(s_key)?;
                return Ok((convert_scale_f32(s_meta, s_key, &raw)?, [1, s_cols]));
            }
            if let Some(kvh) = kv_heads
                && kvh > 0
                && kvh < tp
            {
                let kv_rank = ctx.rank / (tp / kvh);
                let chunk = s_rows / kvh;
                let raw = src.read_row_slice(s_key, kv_rank * chunk, chunk)?;
                return Ok((convert_scale_f32(s_meta, s_key, &raw)?, [chunk, s_cols]));
            }
            let chunk = s_rows / tp;
            let raw = src.read_row_slice(s_key, ctx.rank * chunk, chunk)?;
            Ok((convert_scale_f32(s_meta, s_key, &raw)?, [chunk, s_cols]))
        }
    }
}

/// Emits a TP-sharded FP8 linear projection (blockwise `weight_scale_inv` or per-channel/tensor
/// `weight_scale`), falling back to exact FP16 dequantization only when scales cannot align to TP.
pub(crate) fn emit_fp8_sharded_linear(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canonical_prefix: &str,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<()> {
    let w_key = format!("{hf_prefix}.weight");
    let s_key = resolve_fp8_scale_key(src, hf_prefix)?;
    let w_meta = src
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 weight '{w_key}'"))?;
    if w_meta.shape.len() != 2 {
        bail!(
            "expected 2D FP8 weight '{w_key}' (dtype={:?}), got {:?}",
            w_meta.dtype,
            w_meta.shape
        );
    }
    let s_meta = src
        .meta(&s_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 scale '{s_key}'"))?;
    let (w_rows, w_cols) = (w_meta.shape[0], w_meta.shape[1]);
    let (s_rows, s_cols) = fp8_scale_dims(s_meta, &s_key)?;

    if can_slice_fp8_scale(&s_key, w_rows, w_cols, s_rows, s_cols, mode, ctx, kv_heads) {
        let (w_r, w_sh, w_dt) = slice_2d_for_rank(src, &w_key, mode, ctx, kv_heads)?;
        let (s_f32, s_sh) =
            read_fp8_scale_for_rank(src, &s_key, s_meta, s_rows, s_cols, mode, ctx, kv_heads)?;
        emit_fp8_pair(writer, canonical_prefix, &w_r, w_dt, w_sh, &s_f32, s_sh)
    } else {
        let (full_f16, [r, c]) = dequant_fp8_2d_to_fp16(src, &w_key, &s_key)?;
        let (fp16_r, fp16_sh) = slice_2d_bytes_for_rank(&full_f16, r, c, 2, mode, ctx, kv_heads)?;
        emit_fp16_tensor(
            writer,
            format!("{canonical_prefix}.weight"),
            &fp16_r,
            vec![fp16_sh[0] as i64, fp16_sh[1] as i64],
        )
    }
}

/// Emits a fused SwiGLU `gate_up_proj` for FP8 blockwise, per-channel, or per-tensor weights.
pub(crate) fn emit_fp8_fused_gate_up(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_gate_prefix: &str,
    hf_up_prefix: &str,
    canonical_prefix: &str,
    ctx: RankCtx,
) -> Result<()> {
    let gw_key = format!("{hf_gate_prefix}.weight");
    let uw_key = format!("{hf_up_prefix}.weight");
    let gs_key = resolve_fp8_scale_key(src, hf_gate_prefix)?;
    let us_key = resolve_fp8_scale_key(src, hf_up_prefix)?;

    let gw_meta = src
        .meta(&gw_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 gate weight '{gw_key}'"))?;
    let uw_meta = src
        .meta(&uw_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 up weight '{uw_key}'"))?;
    let gs_meta = src
        .meta(&gs_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 gate scale '{gs_key}'"))?;
    let us_meta = src
        .meta(&us_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 up scale '{us_key}'"))?;

    if gw_meta.shape.len() != 2 || uw_meta.shape.len() != 2 {
        bail!(
            "expected 2D FP8 gate/up weights '{gw_key}' {:?} and '{uw_key}' {:?}",
            gw_meta.shape,
            uw_meta.shape
        );
    }
    let (g_rows, g_cols) = (gw_meta.shape[0], gw_meta.shape[1]);
    let (u_rows, u_cols) = (uw_meta.shape[0], uw_meta.shape[1]);
    let (gs_rows, gs_cols) = fp8_scale_dims(gs_meta, &gs_key)?;
    let (us_rows, us_cols) = fp8_scale_dims(us_meta, &us_key)?;
    let g_bn = infer_fp8_block_size(g_rows, gs_rows);
    let u_bn = infer_fp8_block_size(u_rows, us_rows);
    let g_bk = infer_fp8_block_size(g_cols, gs_cols);
    let u_bk = infer_fp8_block_size(u_cols, us_cols);

    let same_layout = gw_meta.dtype == uw_meta.dtype
        && g_cols == u_cols
        && gs_cols == us_cols
        && g_bk == u_bk
        && ((gs_rows == 1 && us_rows == 1 && g_rows == u_rows)
            || (gs_rows > 1
                && us_rows > 1
                && g_bn == u_bn
                && g_rows == gs_rows * g_bn
                && u_rows == us_rows * u_bn));
    let can_fuse = same_layout
        && can_slice_fp8_scale(
            &gs_key,
            g_rows,
            g_cols,
            gs_rows,
            gs_cols,
            ShardMode::Col,
            ctx,
            None,
        )
        && can_slice_fp8_scale(
            &us_key,
            u_rows,
            u_cols,
            us_rows,
            us_cols,
            ShardMode::Col,
            ctx,
            None,
        );

    if can_fuse {
        let (gw, g_sh, w_dt) = slice_2d_for_rank(src, &gw_key, ShardMode::Col, ctx, None)?;
        let (uw, u_sh, _) = slice_2d_for_rank(src, &uw_key, ShardMode::Col, ctx, None)?;
        let (gs_f32, gs_sh) = read_fp8_scale_for_rank(
            src,
            &gs_key,
            gs_meta,
            gs_rows,
            gs_cols,
            ShardMode::Col,
            ctx,
            None,
        )?;
        let (us_f32, us_sh) = read_fp8_scale_for_rank(
            src,
            &us_key,
            us_meta,
            us_rows,
            us_cols,
            ShardMode::Col,
            ctx,
            None,
        )?;
        emit_fp8_pair(
            writer,
            canonical_prefix,
            &concat_rows(&[&gw, &uw]),
            w_dt,
            [g_sh[0] + u_sh[0], g_sh[1]],
            &concat_rows(&[&gs_f32, &us_f32]),
            [gs_sh[0] + us_sh[0], gs_sh[1]],
        )
    } else {
        let (g_f16, g_sh) = load_fp8_rank_col_fp16(src, hf_gate_prefix, ctx)?;
        let (u_f16, u_sh) = load_fp8_rank_col_fp16(src, hf_up_prefix, ctx)?;
        let fused = concat_rows(&[&g_f16, &u_f16]);
        emit_fp16_tensor(
            writer,
            format!("{canonical_prefix}.weight"),
            &fused,
            vec![(g_sh[0] + u_sh[0]) as i64, g_sh[1] as i64],
        )
    }
}

/// Dequantizes a column-parallel FP8 weight shard for `ctx.rank` into contiguous FP16 bytes.
pub(crate) fn load_fp8_rank_col_fp16(
    src: &dyn WeightSource,
    hf_prefix: &str,
    ctx: RankCtx,
) -> Result<(Vec<u8>, [usize; 2])> {
    let w_key = format!("{hf_prefix}.weight");
    let s_key = resolve_fp8_scale_key(src, hf_prefix)?;
    let (full_f16, [rows, cols]) = dequant_fp8_2d_to_fp16(src, &w_key, &s_key)?;
    if !rows.is_multiple_of(ctx.tp_size) {
        bail!(
            "FP8 '{w_key}' rows={rows} not divisible by tp={}",
            ctx.tp_size
        );
    }
    let rows_local = rows / ctx.tp_size;
    let row_bytes = cols * 2;
    let start = ctx.rank * rows_local * row_bytes;
    Ok((
        full_f16[start..start + rows_local * row_bytes].to_vec(),
        [rows_local, cols],
    ))
}

/// Emits a TP-sharded GDN `in_proj_qkv` FP8 projection (`[Q_r, K_r, V_r]`).
pub(crate) fn emit_fp8_gdn_qkv(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canonical_prefix: &str,
    key_dim: usize,
    val_dim: usize,
    ctx: RankCtx,
) -> Result<()> {
    let w_key = format!("{hf_prefix}.weight");
    let s_key = resolve_fp8_scale_key(src, hf_prefix)?;
    let w_meta = src
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{w_key}'"))?;
    let s_meta = src
        .meta(&s_key)
        .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{s_key}'"))?;
    if w_meta.shape.len() != 2 || w_meta.shape[0] != 2 * key_dim + val_dim {
        bail!("invalid GDN FP8 shape {:?} for '{w_key}'", w_meta.shape);
    }
    let (w_rows, w_cols) = (w_meta.shape[0], w_meta.shape[1]);
    let (s_rows, s_cols) = fp8_scale_dims(s_meta, &s_key)?;
    let bn = infer_fp8_block_size(w_rows, s_rows);
    let can_slice_fp8 = ctx.tp_size == 1
        || (s_rows == 1
            && key_dim.is_multiple_of(ctx.tp_size)
            && val_dim.is_multiple_of(ctx.tp_size))
        || (w_rows == s_rows * bn
            && key_dim.is_multiple_of(ctx.tp_size * bn)
            && val_dim.is_multiple_of(ctx.tp_size * bn));
    if can_slice_fp8 {
        let (w_r, n_loc, w_dt) = slice_gdn_qkv_rows(src, &w_key, key_dim, val_dim, ctx)?;
        let (s_raw, out_s_rows) = if ctx.tp_size == 1 || s_rows == 1 {
            (src.read_tensor_vec(&s_key)?, s_rows)
        } else {
            let (sb, sr, _) = slice_gdn_qkv_rows(src, &s_key, key_dim / bn, val_dim / bn, ctx)?;
            (sb, sr)
        };
        let s_f32 = convert_scale_f32(s_meta, &s_key, &s_raw)?;
        emit_fp8_pair(
            writer,
            canonical_prefix,
            &w_r,
            w_dt,
            [n_loc, w_cols],
            &s_f32,
            [out_s_rows, s_cols],
        )
    } else {
        if !key_dim.is_multiple_of(ctx.tp_size) || !val_dim.is_multiple_of(ctx.tp_size) {
            bail!(
                "GDN dims key_dim={key_dim}, val_dim={val_dim} not divisible by tp={}",
                ctx.tp_size
            );
        }
        let (full_f16, _) = dequant_fp8_2d_to_fp16(src, &w_key, &s_key)?;
        let (kl, vl, rb) = (key_dim / ctx.tp_size, val_dim / ctx.tp_size, w_cols * 2);
        let q = &full_f16[(ctx.rank * kl) * rb..(ctx.rank * kl + kl) * rb];
        let k = &full_f16[(key_dim + ctx.rank * kl) * rb..(key_dim + (ctx.rank + 1) * kl) * rb];
        let v =
            &full_f16[(2 * key_dim + ctx.rank * vl) * rb..(2 * key_dim + (ctx.rank + 1) * vl) * rb];
        emit_fp16_tensor(
            writer,
            format!("{canonical_prefix}.weight"),
            &concat_rows(&[q, k, v]),
            vec![(2 * kl + vl) as i64, w_cols as i64],
        )
    }
}

/// Emits TP-sharded gated `q_proj` and `q_gate_proj` FP8 projections.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp8_gated_q(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canon_q: &str,
    canon_gate: &str,
    num_heads: usize,
    head_dim: usize,
    ctx: RankCtx,
) -> Result<()> {
    let w_key = format!("{hf_prefix}.weight");
    let s_key = resolve_fp8_scale_key(src, hf_prefix)?;
    let w_meta = src
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{w_key}'"))?;
    let s_meta = src
        .meta(&s_key)
        .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{s_key}'"))?;
    if w_meta.shape.len() != 2 {
        bail!(
            "expected 2D FP8 gated q_proj '{w_key}' (dtype={:?}), got {:?}",
            w_meta.dtype,
            w_meta.shape
        );
    }
    let (w_rows, w_cols) = (w_meta.shape[0], w_meta.shape[1]);
    let (s_rows, s_cols) = fp8_scale_dims(s_meta, &s_key)?;
    let bn = infer_fp8_block_size(w_rows, s_rows);
    let can_slice_fp8 = s_rows == 1 || (w_rows == s_rows * bn && head_dim.is_multiple_of(bn));

    if can_slice_fp8 {
        let (qw, gw, w_sh, w_dt) =
            slice_q_and_gate_2d(src, &w_key, num_heads, head_dim, true, ctx)?;
        let gw = gw.ok_or_else(|| anyhow::anyhow!("missing FP8 gate weights '{w_key}'"))?;
        let (qs, gs, s_sh) = if s_rows == 1 {
            let full = convert_scale_f32(s_meta, &s_key, &src.read_tensor_vec(&s_key)?)?;
            (full.clone(), full, [1, s_cols])
        } else {
            let local_heads = num_heads / ctx.tp_size;
            let s_hd = head_dim / bn;
            let chunk_rows = local_heads * 2 * s_hd;
            let raw = src.read_row_slice(&s_key, ctx.rank * chunk_rows, chunk_rows)?;
            let row_bytes = s_meta.dtype.row_bytes(s_cols)?;
            let (qs_raw, gs_raw) = deinterleave_q_and_gate(&raw, local_heads, s_hd, row_bytes)?;
            (
                convert_scale_f32(s_meta, &s_key, &qs_raw)?,
                convert_scale_f32(s_meta, &s_key, &gs_raw)?,
                [local_heads * s_hd, s_cols],
            )
        };
        emit_fp8_pair(writer, canon_q, &qw, w_dt, w_sh, &qs, s_sh)?;
        emit_fp8_pair(writer, canon_gate, &gw, w_dt, w_sh, &gs, s_sh)?;
    } else {
        if !num_heads.is_multiple_of(ctx.tp_size) || w_rows != num_heads * 2 * head_dim {
            bail!(
                "invalid gated q_proj '{w_key}' shape {:?} for heads={num_heads}",
                w_meta.shape
            );
        }
        let (full_f16, _) = dequant_fp8_2d_to_fp16(src, &w_key, &s_key)?;
        let lh = num_heads / ctx.tp_size;
        let chunk = lh * 2 * head_dim * w_cols * 2;
        let (qf, gf) = deinterleave_q_and_gate(
            &full_f16[ctx.rank * chunk..(ctx.rank + 1) * chunk],
            lh,
            head_dim,
            w_cols * 2,
        )?;
        let sh = vec![(lh * head_dim) as i64, w_cols as i64];
        emit_fp16_tensor(writer, format!("{canon_q}.weight"), &qf, sh.clone())?;
        emit_fp16_tensor(writer, format!("{canon_gate}.weight"), &gf, sh)?;
    }
    Ok(())
}

/// Emits a fused FP8 GDN `in_proj_qkvz` (`[Q_r, K_r, V_r, Z_r]`) when `in_proj_qkv` and
/// `in_proj_z` share compatible FP8 block/per-channel scale layouts across TP.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp8_fused_gdn_qkvz(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_qkv_prefix: &str,
    hf_z_prefix: &str,
    canonical_prefix: &str,
    key_dim: usize,
    val_dim: usize,
    ctx: RankCtx,
) -> Result<bool> {
    let qw_key = format!("{hf_qkv_prefix}.weight");
    let zw_key = format!("{hf_z_prefix}.weight");
    let qs_key = resolve_fp8_scale_key(src, hf_qkv_prefix)?;
    let zs_key = resolve_fp8_scale_key(src, hf_z_prefix)?;
    let (Some(qw_m), Some(zw_m), Some(qs_m), Some(zs_m)) = (
        src.meta(&qw_key),
        src.meta(&zw_key),
        src.meta(&qs_key),
        src.meta(&zs_key),
    ) else {
        return Ok(false);
    };
    if qw_m.shape.len() != 2
        || zw_m.shape.len() != 2
        || qw_m.dtype != zw_m.dtype
        || qw_m.shape[0] != 2 * key_dim + val_dim
        || zw_m.shape[0] != val_dim
        || qw_m.shape[1] != zw_m.shape[1]
    {
        return Ok(false);
    }
    let (q_rows, cols) = (qw_m.shape[0], qw_m.shape[1]);
    let z_rows = zw_m.shape[0];
    let (qs_rows, qs_cols) = fp8_scale_dims(qs_m, &qs_key)?;
    let (zs_rows, zs_cols) = fp8_scale_dims(zs_m, &zs_key)?;
    let q_bn = infer_fp8_block_size(q_rows, qs_rows);
    let z_bn = infer_fp8_block_size(z_rows, zs_rows);
    let q_bk = infer_fp8_block_size(cols, qs_cols);
    let z_bk = infer_fp8_block_size(cols, zs_cols);
    if qs_cols != zs_cols
        || q_bk != z_bk
        || q_bn != z_bn
        || qs_rows <= 1
        || zs_rows <= 1
        || q_rows != qs_rows * q_bn
        || z_rows != zs_rows * z_bn
        || !key_dim.is_multiple_of(ctx.tp_size * q_bn)
        || !val_dim.is_multiple_of(ctx.tp_size * q_bn)
    {
        return Ok(false);
    }
    let (qw, q_loc, w_dt) = slice_gdn_qkv_rows(src, &qw_key, key_dim, val_dim, ctx)?;
    let (qs_raw, qs_loc) = if ctx.tp_size == 1 {
        (src.read_tensor_vec(&qs_key)?, qs_rows)
    } else {
        let (sb, sr, _) = slice_gdn_qkv_rows(src, &qs_key, key_dim / q_bn, val_dim / q_bn, ctx)?;
        (sb, sr)
    };
    let qs_f32 = convert_scale_f32(qs_m, &qs_key, &qs_raw)?;
    let (zw, z_sh, _) = slice_2d_for_rank(src, &zw_key, ShardMode::Col, ctx, None)?;
    let (zs_f32, zs_sh) = read_fp8_scale_for_rank(
        src,
        &zs_key,
        zs_m,
        zs_rows,
        zs_cols,
        ShardMode::Col,
        ctx,
        None,
    )?;
    emit_fp8_pair(
        writer,
        canonical_prefix,
        &concat_rows(&[&qw, &zw]),
        w_dt,
        [q_loc + z_sh[0], cols],
        &concat_rows(&[&qs_f32, &zs_f32]),
        [qs_loc + zs_sh[0], qs_cols],
    )?;
    Ok(true)
}

/// Emits a fused FP8 full-attention `qkv_gate_proj` (`[Q, (Gate), K, V]`) when `q/k/v_proj`
/// share compatible FP8 block/per-channel scale layouts across TP.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp8_fused_full_attn_qkv(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_q_prefix: &str,
    hf_k_prefix: &str,
    hf_v_prefix: &str,
    canonical_attn_prefix: &str,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    ctx: RankCtx,
) -> Result<Option<[usize; 3]>> {
    let (qw_k, kw_k, vw_k) = (
        format!("{hf_q_prefix}.weight"),
        format!("{hf_k_prefix}.weight"),
        format!("{hf_v_prefix}.weight"),
    );
    let qs_k = resolve_fp8_scale_key(src, hf_q_prefix)?;
    let ks_k = resolve_fp8_scale_key(src, hf_k_prefix)?;
    let vs_k = resolve_fp8_scale_key(src, hf_v_prefix)?;
    let (Some(qw_m), Some(kw_m), Some(vw_m), Some(qs_m), Some(ks_m), Some(vs_m)) = (
        src.meta(&qw_k),
        src.meta(&kw_k),
        src.meta(&vw_k),
        src.meta(&qs_k),
        src.meta(&ks_k),
        src.meta(&vs_k),
    ) else {
        return Ok(None);
    };
    if qw_m.shape.len() != 2
        || kw_m.shape.len() != 2
        || vw_m.shape.len() != 2
        || qw_m.dtype != kw_m.dtype
        || qw_m.dtype != vw_m.dtype
        || qw_m.shape[1] != kw_m.shape[1]
        || qw_m.shape[1] != vw_m.shape[1]
    {
        return Ok(None);
    }
    let cols = qw_m.shape[1];
    let (q_rows, k_rows, v_rows) = (qw_m.shape[0], kw_m.shape[0], vw_m.shape[0]);
    let exp_q_rows = num_heads * head_dim * if attn_output_gate { 2 } else { 1 };
    let exp_kv_rows = num_kv_heads * head_dim;
    if q_rows != exp_q_rows || k_rows != exp_kv_rows || v_rows != exp_kv_rows {
        return Ok(None);
    }
    let (qs_rows, qs_cols) = fp8_scale_dims(qs_m, &qs_k)?;
    let (ks_rows, ks_cols) = fp8_scale_dims(ks_m, &ks_k)?;
    let (vs_rows, vs_cols) = fp8_scale_dims(vs_m, &vs_k)?;
    let bn = infer_fp8_block_size(q_rows, qs_rows);
    let k_bn = infer_fp8_block_size(k_rows, ks_rows);
    let v_bn = infer_fp8_block_size(v_rows, vs_rows);
    let bk = infer_fp8_block_size(cols, qs_cols);
    if qs_cols != ks_cols
        || qs_cols != vs_cols
        || bk != infer_fp8_block_size(cols, ks_cols)
        || bk != infer_fp8_block_size(cols, vs_cols)
        || bn != k_bn
        || bn != v_bn
        || qs_rows <= 1
        || ks_rows <= 1
        || vs_rows <= 1
        || q_rows != qs_rows * bn
        || k_rows != ks_rows * bn
        || v_rows != vs_rows * bn
        || !num_heads.is_multiple_of(ctx.tp_size)
        || !head_dim.is_multiple_of(bn)
        || !can_slice_fp8_scale(
            &ks_k,
            k_rows,
            cols,
            ks_rows,
            ks_cols,
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )
        || !can_slice_fp8_scale(
            &vs_k,
            v_rows,
            cols,
            vs_rows,
            vs_cols,
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )
    {
        return Ok(None);
    }
    let (qw, gw, q_sh, w_dt) =
        slice_q_and_gate_2d(src, &qw_k, num_heads, head_dim, attn_output_gate, ctx)?;
    let (kw, k_sh, _) = slice_2d_for_rank(src, &kw_k, ShardMode::KvCol, ctx, Some(num_kv_heads))?;
    let (vw, v_sh, _) = slice_2d_for_rank(src, &vw_k, ShardMode::KvCol, ctx, Some(num_kv_heads))?;
    let (ks_f32, ks_sh) = read_fp8_scale_for_rank(
        src,
        &ks_k,
        ks_m,
        ks_rows,
        ks_cols,
        ShardMode::KvCol,
        ctx,
        Some(num_kv_heads),
    )?;
    let (vs_f32, vs_sh) = read_fp8_scale_for_rank(
        src,
        &vs_k,
        vs_m,
        vs_rows,
        vs_cols,
        ShardMode::KvCol,
        ctx,
        Some(num_kv_heads),
    )?;
    let (w_fused, s_fused, n_tot, s_tot) = if attn_output_gate {
        let gw = gw.ok_or_else(|| anyhow::anyhow!("missing FP8 gate weights '{qw_k}'"))?;
        let local_heads = num_heads / ctx.tp_size;
        let s_hd = head_dim / bn;
        let chunk_rows = local_heads * 2 * s_hd;
        let raw = src.read_row_slice(&qs_k, ctx.rank * chunk_rows, chunk_rows)?;
        let row_bytes = qs_m.dtype.row_bytes(qs_cols)?;
        let (qs_raw, gs_raw) = deinterleave_q_and_gate(&raw, local_heads, s_hd, row_bytes)?;
        let qs_f32 = convert_scale_f32(qs_m, &qs_k, &qs_raw)?;
        let gs_f32 = convert_scale_f32(qs_m, &qs_k, &gs_raw)?;
        (
            concat_rows(&[&qw, &gw, &kw, &vw]),
            concat_rows(&[&qs_f32, &gs_f32, &ks_f32, &vs_f32]),
            2 * q_sh[0] + k_sh[0] + v_sh[0],
            2 * (local_heads * s_hd) + ks_sh[0] + vs_sh[0],
        )
    } else {
        let (qs_f32, qs_sh) = read_fp8_scale_for_rank(
            src,
            &qs_k,
            qs_m,
            qs_rows,
            qs_cols,
            ShardMode::Col,
            ctx,
            None,
        )?;
        (
            concat_rows(&[&qw, &kw, &vw]),
            concat_rows(&[&qs_f32, &ks_f32, &vs_f32]),
            q_sh[0] + k_sh[0] + v_sh[0],
            qs_sh[0] + ks_sh[0] + vs_sh[0],
        )
    };
    emit_fp8_pair(
        writer,
        &format!("{canonical_attn_prefix}.qkv_gate_proj"),
        &w_fused,
        w_dt,
        [n_tot, cols],
        &s_fused,
        [s_tot, qs_cols],
    )?;
    Ok(Some([q_sh[0], k_sh[0], v_sh[0]]))
}

/// Returns `true` when `dtype` is an FP8 weight storage dtype (`F8_E4M3` or `F8_E5M2`).
#[inline]
pub(crate) const fn is_fp8_weight_dtype(dtype: SourceDtype) -> bool {
    matches!(dtype, SourceDtype::Fp8E4m3 | SourceDtype::Fp8E5m2)
}

#[cfg(test)]
#[path = "hf_fp8_tests.rs"]
mod tests;
