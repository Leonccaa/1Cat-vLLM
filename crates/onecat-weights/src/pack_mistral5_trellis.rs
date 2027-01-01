// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Pure-Rust packer for LookAtMyQuant 32GB row-trellis experts.
//
// Reads `experts_layer_XX.bin`, `codebooks.bin`, `trellis_meta.json` alongside the
// FP8-converted spine and writes trellis codes/scales into `.1cw` rank files.

use std::fs;
use std::path::Path;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::pack_dsv41_layers::{PreparedShardedEntry, write_sharded_entries_parallel};
use crate::stream_writer::StreamingOnecwWriter;

const SG_BITS: [usize; 5] = [64, 72, 80, 88, 96];
const RATE_NAMES: [&str; 5] = ["rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3"];

pub(crate) fn trellis_meta(model_dir: &Path) -> Result<Option<Value>> {
    let p = model_dir.join("trellis_meta.json");
    if !p.is_file() {
        return Ok(None);
    }
    Ok(Some(serde_json::from_slice(&fs::read(p)?)?))
}

fn shard_entry(
    name: String,
    dtype: &'static str,
    shape: Vec<i64>,
    per_rank: Vec<Vec<u8>>,
) -> PreparedShardedEntry {
    PreparedShardedEntry {
        name,
        dtype,
        layout: "row_major",
        shape,
        per_rank,
    }
}

fn extract_bits(raw: &[u32], bit_start: usize, bit_count: usize, max_bits: usize) -> Vec<u32> {
    let words = bit_count.div_ceil(32);
    let mut out = vec![0u32; words];
    for i in 0..bit_count {
        let bp = bit_start + i;
        let w = bp >> 5;
        let sh = bp & 31;
        let bit = if bit_start + i < max_bits && w < raw.len() {
            (raw[w] >> sh) & 1
        } else {
            0
        };
        out[i >> 5] |= bit << (i & 31);
    }
    out
}

fn write_u32_vec(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Emits one MoE layer's trellis expert record into TP ranks, plus codebooks on rank 0.
fn trellis_dims(model_dir: &Path) -> Result<(usize, usize, usize)> {
    let p = model_dir.join("params.json");
    let v: Value = serde_json::from_slice(&fs::read(p)?)?;
    let moe = &v["moe"];
    Ok((
        moe["expert_latent_dim"].as_u64().unwrap_or(768) as usize,
        moe["expert_hidden_dim"].as_u64().unwrap_or(4096) as usize,
        moe["num_experts"].as_u64().unwrap_or(512) as usize,
    ))
}

fn emit_trellis_experts_from(
    writers: &mut [StreamingOnecwWriter],
    model_dir: &Path,
    rate_id: usize,
    record_bytes: usize,
    path: &Path,
    dst_lp: &str,
) -> Result<()> {
    let tp = writers.len();
    let (h, i_full, e_cnt) = trellis_dims(model_dir)?;
    let sg_bits = SG_BITS[rate_id];
    let w1_words = (h * sg_bits / 32) >> 5;
    let w2_words = (i_full * sg_bits / 32) >> 5;
    let inter_loc = i_full / tp;
    let w1_sizes = (i_full * w1_words * 4, i_full * 2);
    let w2_sizes = (h * w2_words * 4, h * 2);
    let expected = w1_sizes.0 + w1_sizes.1 + w2_sizes.0 + w2_sizes.1;
    if expected != record_bytes {
        bail!("trellis {dst_lp} record_bytes={record_bytes} != expected {expected}");
    }
    let blob = fs::read(path)?;
    if blob.len() != expected * e_cnt {
        bail!(
            "{} size {} != {}",
            path.display(),
            blob.len(),
            expected * e_cnt
        );
    }

    let mut w1c = vec![Vec::new(); tp];
    let mut w1s = vec![Vec::new(); tp];
    let mut w2c = vec![Vec::new(); tp];
    let mut w2s = vec![Vec::new(); tp];
    let w2_bits_per_row = i_full * sg_bits / 32;
    let w2_bits_loc = w2_bits_per_row / tp;

    for e in 0..e_cnt {
        let rec = &blob[e * record_bytes..(e + 1) * record_bytes];
        let (w1c_raw, rest) = rec.split_at(w1_sizes.0);
        let (w1s_raw, rest) = rest.split_at(w1_sizes.1);
        let (w2c_raw, w2s_raw) = rest.split_at(w2_sizes.0);
        let w1_words_vec: Vec<u32> = w1c_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let w2_words_vec: Vec<u32> = w2c_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for r in 0..tp {
            let row_beg = r * inter_loc;
            for n in row_beg..row_beg + inter_loc {
                w1c[r].extend_from_slice(&write_u32_vec(
                    &w1_words_vec[n * w1_words..(n + 1) * w1_words],
                ));
                w1s[r].extend_from_slice(&w1s_raw[n * 2..(n + 1) * 2]);
            }
            // Store the local K window plus 11 trailing bits: with reversed
            // periodic offsets the first state of each 32-col group extends at
            // most 10 bits beyond the group window, so no prefix duplication is needed.
            let w2_bits_local = (i_full / tp) * sg_bits / 32;
            let local_bits = w2_bits_local + 11;
            let start_bit = (tp - r - 1) * w2_bits_local;
            for n in 0..h {
                w2c[r].extend_from_slice(&write_u32_vec(&extract_bits(
                    &w2_words_vec,
                    n * w2_bits_per_row + start_bit,
                    local_bits,
                    (n + 1) * w2_bits_per_row,
                )));
                w2s[r].extend_from_slice(&w2s_raw[n * 2..(n + 1) * 2]);
            }
        }
    }

    let entries = vec![
        shard_entry(
            format!("{dst_lp}.experts.w1.codes"),
            "int32",
            vec![e_cnt as i64, inter_loc as i64, w1_words as i64],
            w1c,
        ),
        shard_entry(
            format!("{dst_lp}.experts.w1.weight_scale"),
            "fp16",
            vec![e_cnt as i64, inter_loc as i64],
            w1s,
        ),
        shard_entry(
            format!("{dst_lp}.experts.w2.codes"),
            "int32",
            vec![
                e_cnt as i64,
                h as i64,
                (w2_bits_loc + 11).div_ceil(32) as i64,
            ],
            w2c,
        ),
        shard_entry(
            format!("{dst_lp}.experts.w2.weight_scale"),
            "fp16",
            vec![e_cnt as i64, h as i64],
            w2s,
        ),
    ];
    write_sharded_entries_parallel(writers, &entries, false)?;
    Ok(())
}

pub(crate) fn emit_mistral5_trellis_experts(
    writers: &mut [StreamingOnecwWriter],
    model_dir: &Path,
    meta: &Value,
    dst_lp: &str,
    layer_id: usize,
) -> Result<()> {
    let layer_key = layer_id.to_string();
    let layer = meta["layers"]
        .get(&layer_key)
        .ok_or_else(|| anyhow::anyhow!("trellis_meta.json missing layer {layer_id}"))?;
    let rate_id = RATE_NAMES
        .iter()
        .position(|&r| r == layer["rate"].as_str().unwrap_or(""))
        .ok_or_else(|| anyhow::anyhow!("unsupported trellis rate"))?;
    let record_bytes = layer["record_bytes"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("missing record_bytes"))? as usize;
    let path = model_dir.join(format!("experts_layer_{layer_id:02}.bin"));
    emit_trellis_experts_from(writers, model_dir, rate_id, record_bytes, &path, dst_lp)
}

/// Emits the MTP layer's trellis expert record when `trellis_meta.json` has an `mtp` entry.
pub(crate) fn emit_mistral5_trellis_mtp(
    writers: &mut [StreamingOnecwWriter],
    model_dir: &Path,
    meta: &Value,
    dst_lp: &str,
) -> Result<bool> {
    let Some(entry) = meta.get("mtp") else {
        return Ok(false);
    };
    let rate_id = RATE_NAMES
        .iter()
        .position(|&r| r == entry["rate"].as_str().unwrap_or(""))
        .ok_or_else(|| anyhow::anyhow!("unsupported trellis mtp rate"))?;
    let record_bytes = entry["record_bytes"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("missing trellis mtp record_bytes"))?
        as usize;
    let file = entry["file"].as_str().unwrap_or("experts_mtp.bin");
    let path = model_dir.join(file);
    emit_trellis_experts_from(writers, model_dir, rate_id, record_bytes, &path, dst_lp)?;
    Ok(true)
}

/// Writes trellis codebooks once (rank 0) and per-layer metadata into the pack.
pub(crate) fn emit_mistral5_trellis_support(
    writers: &mut [StreamingOnecwWriter],
    model_dir: &Path,
    meta: &Value,
    num_layers: usize,
) -> Result<()> {
    let books = fs::read(model_dir.join("codebooks.bin"))?;
    let expected_books = (6 * 4096 + 64 + 256) * 2;
    if books.len() != expected_books {
        bail!("unexpected codebooks.bin size {}", books.len());
    }
    for writer in writers.iter_mut() {
        writer.add_tensor(
            "trellis.codebooks",
            Some(&books),
            "fp16",
            "row_major",
            vec![(expected_books / 2) as i64],
            books.len() as u64,
            false,
            1.0,
            false,
        )?;
        for i in 0..num_layers {
            if let Some(layer) = meta["layers"].get(i.to_string()) {
                let rate_id = RATE_NAMES
                    .iter()
                    .position(|&r| r == layer["rate"].as_str().unwrap_or(""))
                    .ok_or_else(|| anyhow::anyhow!("unsupported trellis rate"))?;
                let bytes = (rate_id as i32).to_le_bytes().to_vec();
                writer.add_tensor(
                    format!("layers.{i}.experts.rate"),
                    Some(&bytes),
                    "int32",
                    "row_major",
                    vec![1],
                    4,
                    false,
                    1.0,
                    false,
                )?;
            }
        }
    }
    Ok(())
}
