// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Per-rank dense HuggingFace Safetensors -> `.1cw` emission.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::hf_attn::{
    emit_fused_full_attn_qkv, emit_fused_gdn_ba, emit_fused_gdn_qkvz, emit_gdn_qkv_sharded,
};
use crate::hf_linear::{
    LinearFmt, RankCtx, ShardMode, dequant_fp8_row_slice_to_fp16, dequant_nvfp4_row_slice_to_fp16,
    detect_linear_fmt, emit_fp16_tensor, emit_fused_gate_up, emit_sharded_linear,
    slice_gdn_qkv_rows,
};
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_ops::{bytes_to_f32, bytes_to_fp16};
use crate::pack_vision::emit_vision_tensors_for_rank;
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceDtype, WeightSource};

use super::detect::HfPackSpec;

pub(super) fn create_hf_writer(
    spec: &HfPackSpec,
    rank_path: &Path,
    ctx: RankCtx,
    dedup_replicated: bool,
) -> Result<OnecwWriter> {
    OnecwWriter::create(
        rank_path,
        ctx.rank as u32,
        ctx.tp_size as u32,
        ctx.tp_size as u32,
        1,
        &spec.arch,
        dedup_replicated,
        ctx.prepack_qpn2,
    )
}

pub(super) fn pack_hf_rank(
    src: &SafetensorsSource,
    spec: &HfPackSpec,
    rank_path: &Path,
    ctx: RankCtx,
    dedup_replicated: bool,
) -> Result<OnecwWriteStats> {
    let mut writer = create_hf_writer(spec, rank_path, ctx, dedup_replicated)?;
    emit_hf_replicated_phase(&mut writer, src, spec)?;
    writer.finish_replicated_phase()?;
    emit_hf_sharded_phase(&mut writer, src, spec, ctx)?;
    writer.finish()
}

pub(super) fn emit_hf_replicated_phase(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    spec: &HfPackSpec,
) -> Result<()> {
    // Phase 1: Replicated tensors (contiguous prefix [0..replicated_bytes)).
    emit_replicated_fp16(writer, src, &spec.embed_key, "embed_tokens.weight")?;
    if let Some(ref lmk) = spec.lm_head_key
        && !spec.lm_head_sharded
    {
        emit_replicated_lm_head(writer, src, lmk)?;
    }
    emit_replicated_fp16(writer, src, &spec.norm_key, "norm.weight")?;

    for i in 0..spec.num_layers {
        let lp = format!("{}.layers.{i}", spec.prefix);
        emit_replicated_fp16(
            writer,
            src,
            &format!("{lp}.input_layernorm.weight"),
            &format!("layers.{i}.input_layernorm.weight"),
        )?;
        emit_replicated_fp16(
            writer,
            src,
            &format!("{lp}.post_attention_layernorm.weight"),
            &format!("layers.{i}.post_attention_layernorm.weight"),
        )?;
        if spec.is_linear_layer[i] {
            emit_replicated_fp16(
                writer,
                src,
                &format!("{lp}.linear_attn.norm.weight"),
                &format!("layers.{i}.linear_attn.norm.weight"),
            )?;
        } else {
            let qn = format!("{lp}.self_attn.q_norm.weight");
            if src.meta(&qn).is_some() {
                emit_replicated_fp16(
                    writer,
                    src,
                    &qn,
                    &format!("layers.{i}.self_attn.q_norm.weight"),
                )?;
            }
            let kn = format!("{lp}.self_attn.k_norm.weight");
            if src.meta(&kn).is_some() {
                emit_replicated_fp16(
                    writer,
                    src,
                    &kn,
                    &format!("layers.{i}.self_attn.k_norm.weight"),
                )?;
            }
        }
    }

    if let Some(ref mp) = spec.mtp_prefix {
        for rel in [
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
            "norm.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
        ] {
            emit_replicated_fp16(writer, src, &format!("{mp}.{rel}"), &format!("mtp.{rel}"))?;
        }
        for opt_rel in [
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
        ] {
            let key = format!("{mp}.{opt_rel}");
            if src.meta(&key).is_some() {
                emit_replicated_fp16(writer, src, &key, &format!("mtp.{opt_rel}"))?;
            }
        }
    }
    if src.meta("model.visual.patch_embed.proj.weight").is_some()
        || src.meta("visual.patch_embed.proj.weight").is_some()
    {
        emit_vision_tensors_for_rank(src, writer)?;
    }
    Ok(())
}

pub(super) fn emit_hf_sharded_phase(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    spec: &HfPackSpec,
    ctx: RankCtx,
) -> Result<()> {
    // Phase 2: TP-sharded weights.
    if spec.lm_head_sharded
        && let Some(ref lmk) = spec.lm_head_key
    {
        let meta = src
            .meta(lmk)
            .ok_or_else(|| anyhow::anyhow!("missing sharded lm_head tensor '{lmk}'"))?;
        if !meta.shape[0].is_multiple_of(ctx.tp_size) {
            bail!(
                "sharded lm_head '{lmk}' rows={} not divisible by tp={}",
                meta.shape[0],
                ctx.tp_size
            );
        }
        let vocab_local = meta.shape[0] / ctx.tp_size;
        let (fp16, out_shape) =
            lm_head_rows_to_fp16(src, lmk, ctx.rank * vocab_local, vocab_local)?;
        emit_fp16_tensor(
            writer,
            "lm_head.weight".to_string(),
            &fp16,
            out_shape.iter().map(|&d| d as i64).collect(),
        )?;
    }

    for i in 0..spec.num_layers {
        let lp = format!("{}.layers.{i}", spec.prefix);
        if spec.is_linear_layer[i] {
            if !spec.linear_v_heads.is_multiple_of(ctx.tp_size) {
                bail!(
                    "linear_num_value_heads={} not divisible by tp={}",
                    spec.linear_v_heads,
                    ctx.tp_size
                );
            }
            let nv_local = spec.linear_v_heads / ctx.tp_size;
            emit_gdn_layer(writer, src, spec, &lp, i, nv_local, ctx)?;
        } else {
            emit_fused_full_attn_qkv(
                writer,
                src,
                &format!("{lp}.self_attn.q_proj"),
                &format!("{lp}.self_attn.k_proj"),
                &format!("{lp}.self_attn.v_proj"),
                &format!("layers.{i}.self_attn"),
                spec.num_heads,
                spec.num_kv_heads,
                spec.head_dim,
                spec.attn_output_gate,
                ctx,
            )?;
            emit_sharded_linear(
                writer,
                src,
                &format!("{lp}.self_attn.o_proj"),
                &format!("layers.{i}.self_attn.o_proj"),
                ShardMode::Row,
                ctx,
                None,
            )?;
        }
        emit_fused_gate_up(
            writer,
            src,
            &format!("{lp}.mlp.gate_proj"),
            &format!("{lp}.mlp.up_proj"),
            &format!("layers.{i}.mlp.gate_up_proj"),
            ctx,
        )?;
        emit_sharded_linear(
            writer,
            src,
            &format!("{lp}.mlp.down_proj"),
            &format!("layers.{i}.mlp.down_proj"),
            ShardMode::Row,
            ctx,
            None,
        )?;
    }

    if let Some(ref mp) = spec.mtp_prefix {
        emit_sharded_linear(
            writer,
            src,
            &format!("{mp}.fc"),
            "mtp.fc",
            ShardMode::Row,
            ctx,
            None,
        )?;
        emit_fused_full_attn_qkv(
            writer,
            src,
            &format!("{mp}.layers.0.self_attn.q_proj"),
            &format!("{mp}.layers.0.self_attn.k_proj"),
            &format!("{mp}.layers.0.self_attn.v_proj"),
            "mtp.layers.0.self_attn",
            spec.num_heads,
            spec.num_kv_heads,
            spec.head_dim,
            spec.attn_output_gate,
            ctx,
        )?;
        emit_sharded_linear(
            writer,
            src,
            &format!("{mp}.layers.0.self_attn.o_proj"),
            "mtp.layers.0.self_attn.o_proj",
            ShardMode::Row,
            ctx,
            None,
        )?;
        emit_fused_gate_up(
            writer,
            src,
            &format!("{mp}.layers.0.mlp.gate_proj"),
            &format!("{mp}.layers.0.mlp.up_proj"),
            "mtp.layers.0.mlp.gate_up_proj",
            ctx,
        )?;
        emit_sharded_linear(
            writer,
            src,
            &format!("{mp}.layers.0.mlp.down_proj"),
            "mtp.layers.0.mlp.down_proj",
            ShardMode::Row,
            ctx,
            None,
        )?;
    }

    Ok(())
}

fn emit_gdn_layer(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    spec: &HfPackSpec,
    lp: &str,
    i: usize,
    nv_local: usize,
    ctx: RankCtx,
) -> Result<()> {
    let conv_key = format!("{lp}.linear_attn.conv1d.weight");
    let conv_meta = src
        .meta(&conv_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{conv_key}'"))?;
    let (conv_raw, conv_rows, conv_dt) =
        slice_gdn_qkv_rows(src, &conv_key, spec.key_dim, spec.val_dim, ctx)?;
    let conv_f16 = bytes_to_fp16(conv_dt, &conv_raw)?;
    let conv_shape = if conv_meta.shape.len() == 3 && conv_meta.shape[1] == 1 {
        vec![conv_rows as i64, conv_meta.shape[2] as i64]
    } else {
        let mut s = vec![conv_rows as i64];
        for &d in &conv_meta.shape[1..] {
            s.push(d as i64);
        }
        s
    };
    emit_fp16_tensor(
        writer,
        format!("layers.{i}.linear_attn.conv1d.weight"),
        &conv_f16,
        conv_shape,
    )?;

    let bias_key = format!("{lp}.linear_attn.conv1d.bias");
    if src.meta(&bias_key).is_some() {
        let (b_raw, b_rows, b_dt) =
            slice_gdn_qkv_rows(src, &bias_key, spec.key_dim, spec.val_dim, ctx)?;
        let b_f16 = bytes_to_fp16(b_dt, &b_raw)?;
        emit_fp16_tensor(
            writer,
            format!("layers.{i}.linear_attn.conv1d.bias"),
            &b_f16,
            vec![b_rows as i64],
        )?;
    }

    for field in ["A_log", "dt_bias"] {
        let key = format!("{lp}.linear_attn.{field}");
        let meta = src
            .meta(&key)
            .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
        let raw = src.read_row_slice(&key, ctx.rank * nv_local, nv_local)?;
        let f32_bytes = bytes_to_f32(meta.dtype, &raw)?;
        writer.add_tensor(
            format!("layers.{i}.linear_attn.{field}"),
            Some(&f32_bytes),
            "fp32",
            "row_major",
            vec![nv_local as i64],
            f32_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
    }

    let fused_qkvz = emit_fused_gdn_qkvz(
        writer,
        src,
        &format!("{lp}.linear_attn.in_proj_qkv"),
        &format!("{lp}.linear_attn.in_proj_z"),
        &format!("layers.{i}.linear_attn.in_proj_qkvz"),
        spec.key_dim,
        spec.val_dim,
        ctx,
    )?;
    if !fused_qkvz {
        emit_gdn_qkv_sharded(
            writer,
            src,
            &format!("{lp}.linear_attn.in_proj_qkv"),
            &format!("layers.{i}.linear_attn.in_proj_qkv"),
            spec.key_dim,
            spec.val_dim,
            ctx,
        )?;
        emit_sharded_linear(
            writer,
            src,
            &format!("{lp}.linear_attn.in_proj_z"),
            &format!("layers.{i}.linear_attn.in_proj_z"),
            ShardMode::Col,
            ctx,
            None,
        )?;
    }
    emit_fused_gdn_ba(
        writer,
        src,
        &format!("{lp}.linear_attn.in_proj_b"),
        &format!("{lp}.linear_attn.in_proj_a"),
        &format!("layers.{i}.linear_attn.in_proj_ba"),
        ctx,
    )?;
    emit_sharded_linear(
        writer,
        src,
        &format!("{lp}.linear_attn.out_proj"),
        &format!("layers.{i}.linear_attn.out_proj"),
        ShardMode::Row,
        ctx,
        None,
    )
}

fn lm_head_prefix(lm_key: &str) -> &str {
    lm_key
        .strip_suffix(".weight_packed")
        .or_else(|| lm_key.strip_suffix(".weight"))
        .unwrap_or(lm_key)
}

/// Loads a contiguous row slice of `lm_head` and emits it as dense FP16. Sharded and replicated
/// packing share this path so quantized heads are handled identically at every TP size.
fn lm_head_rows_to_fp16(
    src: &SafetensorsSource,
    lm_key: &str,
    row_start: usize,
    row_count: usize,
) -> Result<(Vec<u8>, [usize; 2])> {
    let prefix = lm_head_prefix(lm_key);
    let fmt = detect_linear_fmt(src, prefix)?;
    if matches!(fmt, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt) {
        return dequant_nvfp4_row_slice_to_fp16(src, prefix, fmt, row_start, row_count)
            .with_context(|| {
                format!("failed to dequantize NVFP4 lm_head '{lm_key}' ({fmt:?}) to FP16")
            });
    }
    let w_key = format!("{prefix}.weight");
    let meta = src
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing lm_head weight '{w_key}'"))?;
    if meta.shape.len() != 2 {
        bail!(
            "expected 2D lm_head weight '{w_key}', got shape {:?}",
            meta.shape
        );
    }
    let fp16 = if meta.dtype == SourceDtype::Fp8E4m3 {
        dequant_fp8_row_slice_to_fp16(src, &w_key, row_start, row_count).with_context(|| {
            format!(
                "failed to dequantize FP8 lm_head '{w_key}' (shape={:?}) to FP16",
                meta.shape
            )
        })?
    } else {
        let raw = src.read_row_slice(&w_key, row_start, row_count)?;
        bytes_to_fp16(meta.dtype, &raw).with_context(|| {
            format!(
                "failed to convert lm_head '{w_key}' (dtype={:?}, shape={:?}) to FP16",
                meta.dtype, meta.shape
            )
        })?
    };
    Ok((fp16, [row_count, meta.shape[1]]))
}

/// Emits a replicated `lm_head` (TP=1, or vocab rows not divisible by TP). For packed NVFP4 the
/// logical output is twice the packed source width; ranks that omit replicated payloads still get
/// the dense FP16 shape and byte count so their manifests match rank 0.
fn emit_replicated_lm_head(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    lm_key: &str,
) -> Result<()> {
    let meta = src
        .meta(lm_key)
        .ok_or_else(|| anyhow::anyhow!("missing replicated lm_head tensor '{lm_key}'"))?;
    if meta.shape.len() != 2 {
        bail!(
            "expected 2D lm_head tensor '{lm_key}', got shape {:?}",
            meta.shape
        );
    }
    let fmt = detect_linear_fmt(src, lm_head_prefix(lm_key))?;
    let rows = meta.shape[0];
    let cols = if matches!(fmt, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt) {
        meta.shape[1].checked_mul(2).ok_or_else(|| {
            anyhow::anyhow!(
                "NVFP4 lm_head width overflow for '{lm_key}': {}",
                meta.shape[1]
            )
        })?
    } else {
        meta.shape[1]
    };
    let nbytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("lm_head FP16 byte size overflow for '{lm_key}'"))?
        as u64;
    let shape = vec![rows as i64, cols as i64];
    if writer.omits_replicated_bytes() {
        return writer.add_tensor(
            "lm_head.weight",
            None,
            "fp16",
            "row_major",
            shape,
            nbytes,
            true,
            1.0,
            false,
        );
    }
    let (fp16, out_shape) = lm_head_rows_to_fp16(src, lm_key, 0, rows)?;
    if out_shape != [rows, cols] {
        bail!(
            "lm_head '{lm_key}' FP16 shape mismatch: got {out_shape:?}, expected [{rows}, {cols}]"
        );
    }
    writer.add_tensor(
        "lm_head.weight",
        Some(&fp16),
        "fp16",
        "row_major",
        shape,
        nbytes,
        true,
        1.0,
        false,
    )
}

fn emit_replicated_fp16(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    src_key: &str,
    canon_name: &str,
) -> Result<()> {
    let meta = src
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing replicated safetensors tensor '{src_key}'"))?;
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    let nbytes = (meta.num_elements() * 2) as u64;
    if writer.omits_replicated_bytes() {
        return writer.add_tensor(
            canon_name,
            None,
            "fp16",
            "row_major",
            shape,
            nbytes,
            true,
            1.0,
            false,
        );
    }
    let fp16 = if meta.dtype == SourceDtype::Fp8E4m3 && meta.shape.len() == 2 {
        dequant_fp8_row_slice_to_fp16(src, src_key, 0, meta.shape[0]).with_context(|| {
            format!(
                "failed to dequantize replicated FP8 tensor '{src_key}' (shape={:?}) to FP16",
                meta.shape
            )
        })?
    } else {
        let raw = src.read_tensor_vec(src_key)?;
        bytes_to_fp16(meta.dtype, &raw).with_context(|| {
            format!(
                "failed to convert replicated tensor '{src_key}' (dtype={:?}, shape={:?}) to FP16",
                meta.dtype, meta.shape
            )
        })?
    };
    writer.add_tensor(
        canon_name,
        Some(&fp16),
        "fp16",
        "row_major",
        shape,
        nbytes,
        true,
        1.0,
        false,
    )
}
