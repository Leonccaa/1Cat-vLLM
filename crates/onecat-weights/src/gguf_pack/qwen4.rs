// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::json;

use super::writer::{RankCtx, dequant_col_slice_fp16};
use crate::gguf::{GgufSource, GgufValue};
use crate::onecw_writer::{TempFileGuard, temp_path_for};
use crate::source::WeightSource;

const TABLE: &str = "per_layer_token_embd.weight";
const SIDECAR: &str = "ple_ngram_gguf.bin";

fn expect_tensor_shape(src: &GgufSource, name: &str, expected: &[usize]) -> Result<()> {
    let actual = &src
        .meta(name)
        .with_context(|| format!("missing GGUF tensor {name}"))?
        .shape;
    ensure!(
        actual.as_slice() == expected,
        "invalid {name} shape {actual:?}, expected {expected:?}"
    );
    Ok(())
}

fn validate_output_hc(src: &GgufSource, hidden: usize, hc: usize, lr: usize) -> Result<usize> {
    ensure!(hc > 1, "invalid Qwen4 HC count {hc}");
    ensure!(lr > 0, "invalid Qwen4 HC lowrank {lr}");
    let wide = hidden
        .checked_mul(hc)
        .filter(|&wide| wide > 0)
        .context("invalid Qwen4 HC width")?;
    expect_tensor_shape(src, "output_hc_norm.weight", &[wide])?;
    expect_tensor_shape(src, "output_hc_down.weight", &[lr, wide])?;
    expect_tensor_shape(src, "output_hc_up.weight", &[wide, lr])?;
    Ok(wide)
}

fn validate_nextn_layer_hc(
    src: &GgufSource,
    layer: usize,
    wide: usize,
    hc: usize,
    lr: usize,
) -> Result<()> {
    let merged_rows = lr
        .checked_add(hc)
        .context("invalid Qwen4 HC down_inject rows")?;
    for branch in ["attn", "ffn"] {
        let prefix = format!("blk.{layer}.hc_{branch}");
        expect_tensor_shape(src, &format!("{prefix}_norm.weight"), &[wide])?;
        expect_tensor_shape(src, &format!("{prefix}_up.weight"), &[wide, lr])?;

        let merged = format!("{prefix}_down_inject.weight");
        let down = format!("{prefix}_down.weight");
        let inject = format!("{prefix}_inject.weight");
        if src.meta(&merged).is_some() {
            ensure!(
                src.meta(&down).is_none() && src.meta(&inject).is_none(),
                "ambiguous merged and split HC weights: {prefix}"
            );
            expect_tensor_shape(src, &merged, &[merged_rows, wide])?;
        } else {
            expect_tensor_shape(src, &down, &[lr, wide])?;
            expect_tensor_shape(src, &inject, &[hc, wide])?;
        }
    }
    Ok(())
}

pub(super) struct PleSpec {
    pub(super) layer: usize,
    rows: usize,
    dim: usize,
    ggml_type: i64,
    eos: i64,
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
}

impl PleSpec {
    pub(super) fn read(
        src: &GgufSource,
        arch: &str,
        layers: usize,
        hidden: usize,
        hc: usize,
        lr: usize,
        embedded_mtp: bool,
    ) -> Result<Option<Self>> {
        let field = |key: &str| src.metadata().get(&format!("{arch}.ple.{key}"));
        let has_ple = field("layers").is_some() || src.meta(TABLE).is_some();
        if !has_ple {
            ensure!(
                !src.tensor_names().iter().any(|n| n.contains(".ple_")),
                "missing GGUF PLE table and metadata"
            );
        }
        if has_ple || embedded_mtp {
            let wide = validate_output_hc(src, hidden, hc, lr)?;
            if embedded_mtp {
                validate_nextn_layer_hc(src, layers, wide, hc, lr)?;
            }
        }
        if !has_ple {
            return Ok(None);
        }
        let array = |key: &str, len| -> Result<Vec<i64>> {
            field(key)
                .and_then(GgufValue::as_array)
                .filter(|a| a.len() == len)
                .and_then(|a| a.iter().map(GgufValue::as_i64).collect())
                .with_context(|| format!("expected {len} integers in {arch}.ple.{key}"))
        };
        let layer = usize::try_from(array("layers", 1)?[0])?;
        ensure!(
            layer < layers && hc > 0,
            "invalid Qwen4 PLE layer {layer} or missing HC"
        );
        for (key, value) in [
            ("ngram_size", 3),
            ("heads_per_ngram", 8),
            ("conv_kernel", 4),
        ] {
            ensure!(
                field(key).and_then(GgufValue::as_usize) == Some(value),
                "unsupported {arch}.ple.{key}, expected {value}"
            );
        }
        let table = src
            .meta(TABLE)
            .context("missing GGUF per_layer_token_embd.weight")?;
        let dim = src
            .metadata()
            .get(&format!("{arch}.embedding_length_per_layer_input"))
            .and_then(GgufValue::as_usize)
            .context("missing GGUF PLE row width")?;
        ensure!(
            dim > 0
                && dim.checked_mul(16) == Some(hidden)
                && table.shape.len() == 2
                && table.shape[1] == dim,
            "invalid GGUF PLE table shape {:?} for hidden_size={hidden}",
            table.shape
        );
        let rows = table.shape[0];
        let ggml_type = table
            .dtype
            .to_onecat_ggml_type()
            .with_context(|| format!("unsupported GGUF PLE table type {:?}", table.dtype))?
            as i64;
        ensure!(
            src.meta("per_layer_token_embd.scale").is_none(),
            "unexpected scale for block-quantized PLE table"
        );
        let offsets = array("head_offsets", 16)?;
        let sizes = array("head_vocab_sizes", 16)?;
        let rows_i64 = i64::try_from(rows).context("GGUF PLE table row count overflows i64")?;
        let mut ranges = Vec::with_capacity(offsets.len());
        for (&off, &size) in offsets.iter().zip(&sizes) {
            let end = off
                .checked_add(size)
                .context("invalid GGUF PLE head range")?;
            ensure!(
                off >= 0 && size > 0 && end <= rows_i64,
                "invalid GGUF PLE head range: offset {off}, size {size}, rows {rows}"
            );
            ranges.push((off, end));
        }
        for a in 0..ranges.len() {
            for b in a + 1..ranges.len() {
                let (off_a, end_a) = ranges[a];
                let (off_b, end_b) = ranges[b];
                ensure!(
                    end_a <= off_b || end_b <= off_a,
                    "overlapping GGUF PLE head ranges: heads {a} [{off_a}, {end_a}) and {b} [{off_b}, {end_b})"
                );
            }
        }
        let eos = field("eos_token_id")
            .and_then(GgufValue::as_usize)
            .context("missing PLE eos_token_id")?;
        Ok(Some(Self {
            layer,
            rows,
            dim,
            ggml_type,
            eos: i32::try_from(eos)? as i64,
            multipliers: array("layer_multipliers", 3)?,
            offsets,
            sizes,
        }))
    }

    pub(super) fn write_table(&self, src: &GgufSource, out_dir: &Path) -> Result<u64> {
        let table = src.meta(TABLE).context("missing GGUF PLE table")?;
        let row_bytes = table.inner_row_bytes()?;
        let chunk = (16 * 1024 * 1024 / row_bytes).max(1);
        let path = out_dir.join(SIDECAR);
        let tmp = temp_path_for(&path);
        let mut file = File::create_new(&tmp)?;
        let mut guard = TempFileGuard::new(tmp);
        for start in (0..self.rows).step_by(chunk) {
            file.write_all(&src.read_row_slice(TABLE, start, chunk.min(self.rows - start))?)?;
        }
        file.sync_data()?;
        fs::rename(guard.path(), path)?;
        guard.disarm();
        let meta = json!({
            "ple_layer_idx": self.layer, "table_file": SIDECAR, "num_rows": self.rows,
            "row_dim": self.dim, "row_bytes": row_bytes, "ggml_type": self.ggml_type,
            "eos_token_id": self.eos, "ngram_size": 3, "heads_per_ngram": 8,
            "conv_kernel_size": 4, "layer_multipliers": self.multipliers,
            "ngram_heads_offsets": self.offsets, "ngram_heads_vocab_sizes": self.sizes,
        });
        fs::write(
            out_dir.join("ple_meta.json"),
            serde_json::to_vec_pretty(&meta)?,
        )?;
        Ok(table.byte_len as u64)
    }

    pub(super) fn emit(&self, ctx: &mut RankCtx<'_>) -> Result<()> {
        let layer = self.layer;
        let h = ctx.spec.hidden_size;
        let hc = ctx.spec.hc_count;
        let wide = h.checked_mul(hc).context("PLE width overflow")?;
        let prefix = format!("layers.{layer}.ple");
        for (src, dst, shape) in [
            ("key", "key_proj", vec![wide, h]),
            ("value", "value_proj", vec![h, h]),
            ("norm_key", "norm_key", vec![wide]),
            ("norm_query", "norm_query", vec![wide]),
            ("norm_conv", "norm_conv", vec![wide]),
            ("conv1d", "conv1d", vec![wide, 4]),
        ] {
            let name = format!("blk.{layer}.ple_{src}.weight");
            expect_tensor_shape(ctx.src, &name, &shape)?;
            ctx.emit_rep_fp16(
                &name,
                &format!("{prefix}.{dst}.weight"),
                src.starts_with("norm_"),
            )?;
        }
        // The first nine fields match Safetensors packs. GGML blocks carry their own scales.
        let meta = [
            layer as i64,
            self.rows as i64,
            self.dim as i64,
            self.eos,
            3,
            8,
            4,
            hc as i64,
            ctx.spec.hc_lowrank as i64,
            self.ggml_type,
        ];
        for (suffix, values) in [
            ("layer_multipliers", self.multipliers.as_slice()),
            ("ngram_heads_offsets", &self.offsets),
            ("ngram_heads_vocab_sizes", &self.sizes),
            ("meta_i64", &meta),
        ] {
            let bytes: Vec<u8> = values.iter().flat_map(|n| n.to_le_bytes()).collect();
            ctx.add_rep(
                format!("{prefix}.{suffix}"),
                Some(&bytes),
                "int64",
                "row_major",
                vec![values.len() as i64],
                bytes.len() as u64,
            )?;
        }
        ctx.add_rep(
            format!("{prefix}.weight_scale"),
            Some(&1f32.to_le_bytes()),
            "fp32",
            "row_major",
            vec![1],
            4,
        )?;
        ctx.add_rep(
            format!("{prefix}.table_path_utf8"),
            Some(SIDECAR.as_bytes()),
            "uint8",
            "row_major",
            vec![SIDECAR.len() as i64],
            SIDECAR.len() as u64,
        )
    }
}

pub(super) fn emit_mtp(ctx: &mut RankCtx<'_>) -> Result<()> {
    let spec = ctx.spec;
    let h = spec.hidden_size;
    let wide = h.checked_mul(spec.hc_count).context("MTP width overflow")?;
    let lr = spec.hc_lowrank;
    let prefix = format!("blk.{}.nextn", spec.num_layers);
    let q = format!("blk.{}.attn_q.weight", spec.num_layers);
    ensure!(
        spec.attn_output_gate && ctx.req_meta(&q)?.shape == [2 * spec.num_heads * spec.head_dim, h],
        "Qwen4 MTP requires gated attention in {q}"
    );
    let eh = format!("{prefix}.eh_proj.weight");
    ensure!(
        wide > 0
            && lr > 0
            && ctx.req_meta(&eh)?.shape
                == [h, h.checked_mul(2).context("MTP projection overflow")?],
        "invalid Qwen4 MTP projection {eh} or HC dimensions"
    );
    let meta: Vec<u8> = [1, 1, 1, i32::try_from(h)?]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    ctx.add_rep(
        "mtp.config_meta",
        Some(&meta),
        "int32",
        "row_major",
        vec![4],
        16,
    )?;
    for (src, dst, shape) in [
        ("enorm", "pre_fc_norm_embedding", vec![h]),
        ("hnorm", "nextn.hnorm", vec![wide]),
        ("hc_head_norm", "hyper_connection_mixer.hc_norm", vec![wide]),
        (
            "hc_head_down",
            "hyper_connection_mixer.input_mix_weight_down",
            vec![lr, wide],
        ),
        (
            "hc_head_up",
            "hyper_connection_mixer.input_mix_weight_up",
            vec![wide, lr],
        ),
    ] {
        let key = format!("{prefix}.{src}.weight");
        expect_tensor_shape(ctx.src, &key, &shape)?;
        ctx.emit_rep_fp16(&key, &format!("mtp.{dst}.weight"), src.ends_with("norm"))?;
    }
    // llama.cpp concatenates [embedding | hidden] along the input axis, not the output rows.
    for (start, dst) in [(0, "fc_embedding"), (h, "fc_hidden")] {
        let data = (!ctx.writer.omits_replicated_bytes())
            .then(|| dequant_col_slice_fp16(ctx.src, &eh, start, h))
            .transpose()?;
        ctx.add_rep(
            format!("mtp.{dst}.weight"),
            data.as_deref(),
            "fp16",
            "row_major",
            vec![h as i64, h as i64],
            (h * h * 2) as u64,
        )?;
    }
    Ok(())
}
