// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-Rust `.1cw` v1 PP4 stage rebalancer (`rebalance_onecw_pp4`).
//
// Streams already-packed 256B-aligned tensor payloads from existing stage `.1cw` files
// (opened & verified via `OnecwFile`) into rebalanced PP stage directories (e.g.,
// 10,10,10,10 -> 8,12,12,8 or 22,18,19,19 -> 25,16,17,20) with bounded 8 MiB RAM.

use std::collections::HashSet;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::format::{ONECW_FLAG_REPLICATED_OMITTED, OnecwTensorMeta};
use crate::onecw_writer::OnecwFile;
use crate::pack_dsv41::resolve_pp_partition;
use crate::stream_writer::StreamingOnecwWriter;

const STREAM_COPY_BUF: usize = 8 * 1024 * 1024;
const DEFAULT_LOOP_GATE_LAYER: usize = 26;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShardPlan {
    Copy,
    RowFp16,
    ColFp16,
}

fn is_loop_region_gate(name: &str) -> bool {
    name.starts_with("loop_region_gate_")
}

fn resolve_loop_gate_layer(sources: &[PathBuf]) -> usize {
    sources
        .iter()
        .find_map(|d| {
            let v: serde_json::Value =
                serde_json::from_slice(&fs::read(d.join("config.json")).ok()?).ok()?;
            v.get("loop_prelude_layers")
                .or_else(|| v.get("text_config")?.get("loop_prelude_layers"))
                .and_then(serde_json::Value::as_u64)
                .filter(|&n| n > 0)
                .map(|n| n as usize)
        })
        .unwrap_or(DEFAULT_LOOP_GATE_LAYER)
}

fn shard_plan_for_replicated(name: &str, req: &RebalanceStageRequest) -> Option<ShardPlan> {
    if req.shard_embed_tokens
        && matches!(
            name,
            "embed_tokens.weight" | "model.embed_tokens.weight" | "dflash2.embed_tokens.weight"
        )
    {
        return Some(ShardPlan::RowFp16);
    }
    if req.shard_dflash2_fc && name == "dflash2.fc.weight" {
        return Some(ShardPlan::ColFp16);
    }
    if req.shard_dflash2_conv
        && name.starts_with("dflash2.layers.")
        && (name.ends_with(".attention_conv.kernel_projection.weight")
            || name.ends_with(".mlp_conv.kernel_projection.weight"))
    {
        return Some(ShardPlan::RowFp16);
    }
    None
}

/// Resolves per-stage layer counts for `.1cw` PP rebalancing, defaulting 40-layer PP4
/// (DeepSeek-V4.1-Flash) to `[8, 12, 12, 8]` while honoring any explicit `--layer-split`.
pub fn resolve_rebalance_partition(
    num_layers: usize,
    pp_size: usize,
    layer_split: Option<&str>,
) -> Result<Vec<usize>> {
    resolve_pp_partition(num_layers, pp_size, layer_split)
}

/// Builds per-stage `RebalanceStageRequest` plans for all `pp_size` output stages using the
/// resolved PP partition (`[8, 12, 12, 8]` default for 40L PP4, or explicit `layer_split`).
pub fn plan_rebalance_stages(
    sources: &[PathBuf],
    out_dirs: &[PathBuf],
    num_layers: usize,
    tp_size: usize,
    layer_split: Option<&str>,
) -> Result<Vec<RebalanceStageRequest>> {
    if sources.is_empty() {
        bail!("plan_rebalance_stages requires at least one source .1cw directory");
    }
    let pp_size = out_dirs.len();
    let counts = resolve_rebalance_partition(num_layers, pp_size, layer_split)?;
    let mut plans = Vec::with_capacity(pp_size);
    let mut start = 0usize;
    for (stage, (&cnt, out_dir)) in counts.iter().zip(out_dirs.iter()).enumerate() {
        let end = start + cnt;
        let keep_non_layer_from = if stage == 0 {
            Some(0)
        } else if stage + 1 == pp_size {
            Some(sources.len() - 1)
        } else {
            None
        };
        plans.push(RebalanceStageRequest {
            sources: sources.to_vec(),
            out_dir: out_dir.clone(),
            pp_stage: stage,
            start_layer: start,
            end_layer: end,
            tp_size,
            keep_non_layer_from,
            shard_embed_tokens: false,
            shard_dflash2_fc: false,
            shard_dflash2_conv: false,
        });
        start = end;
    }
    Ok(plans)
}

#[derive(Debug, Clone)]
pub struct RebalanceStageRequest {
    pub sources: Vec<PathBuf>,
    pub out_dir: PathBuf,
    pub pp_stage: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub tp_size: usize,
    /// Source index from which non-layer tensors (e.g. embed_tokens, norm, lm_head) are kept;
    /// `None` omits all non-layer tensors (equivalent to `--keep-non-layer-from -1`).
    pub keep_non_layer_from: Option<usize>,
    /// Row-shard `embed_tokens` / `model.embed_tokens` / `dflash2.embed_tokens` weights.
    pub shard_embed_tokens: bool,
    /// Column-shard `dflash2.fc.weight` (`[H, K_total]` -> `[H, K_total / tp_size]`).
    pub shard_dflash2_fc: bool,
    /// Row-shard `dflash2.layers.*.{attention,mlp}_conv.kernel_projection.weight`.
    pub shard_dflash2_conv: bool,
}

#[derive(Debug, Clone)]
pub struct RebalanceRankSummary {
    pub rank: usize,
    pub num_tensors: usize,
    pub arena_bytes: u64,
    pub data_bytes: u64,
    pub replicated_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct RebalanceSummary {
    pub out_dir: PathBuf,
    pub pp_stage: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub elapsed_s: f64,
    pub ranks: Vec<RebalanceRankSummary>,
}

/// Resolves `--keep-non-layer-from` for `onecat rebalance-pp`, validating stage bounds and
/// selecting the stage-appropriate source when omitted (`explicit == None`):
/// - `pp_size <= 1`: `Some(0)`
/// - `pp_stage == 0`: the source holding `embed_tokens` (fallback `0`)
/// - `pp_stage + 1 == pp_size`: the source holding `lm_head` / `norm` (fallback `sources.len() - 1`)
/// - intermediate stages: `None` (no non-layer tensors).
pub fn resolve_rebalance_keep_non_layer_from(
    sources: &[PathBuf],
    pp_stage: usize,
    explicit: Option<i32>,
) -> Result<Option<usize>> {
    if sources.is_empty() {
        bail!("rebalance-pp requires at least one source .1cw directory");
    }
    let primary = OnecwFile::open(&sources[0].join("rank0.1cw"))?;
    let pp_size = primary.manifest().pp_size.max(1) as usize;
    if pp_stage >= pp_size {
        bail!("invalid --pp-stage {pp_stage} for pp_size={pp_size}");
    }
    if let Some(v) = explicit {
        if v < 0 {
            return Ok(None);
        }
        let idx = v as usize;
        if idx >= sources.len() {
            bail!(
                "--keep-non-layer-from {idx} out of range for {} source directories",
                sources.len()
            );
        }
        return Ok(Some(idx));
    }
    if pp_size <= 1 {
        return Ok(Some(0));
    }
    if pp_stage == 0 {
        for (idx, dir) in sources.iter().enumerate() {
            let f = OnecwFile::open(&dir.join("rank0.1cw"))?;
            if f.manifest()
                .tensors
                .iter()
                .any(|t| tensor_layer_idx(&t.name).is_none() && is_first_stage_only_tensor(&t.name))
            {
                return Ok(Some(idx));
            }
        }
        return Ok(Some(0));
    }
    if pp_stage + 1 == pp_size {
        for (idx, dir) in sources.iter().enumerate() {
            let f = OnecwFile::open(&dir.join("rank0.1cw"))?;
            if f.manifest()
                .tensors
                .iter()
                .any(|t| tensor_layer_idx(&t.name).is_none() && is_last_stage_only_tensor(&t.name))
            {
                return Ok(Some(idx));
            }
        }
        return Ok(Some(sources.len() - 1));
    }
    Ok(None)
}

fn is_first_stage_only_tensor(name: &str) -> bool {
    // Sidecar drafters (`dflash2.embed_tokens.weight`, `mtp.*`, `dspark.*`) belong to the final PP stage.
    !name.starts_with("dflash2.")
        && !name.starts_with("mtp.")
        && !name.starts_with("dspark.")
        && (name == "embed_tokens.weight"
            || name.ends_with(".embed_tokens.weight")
            || name == "tok_embeddings.weight"
            || name.ends_with(".tok_embeddings.weight"))
}

fn is_last_stage_only_tensor(name: &str) -> bool {
    name.starts_with("lm_head.")
        || name == "norm.weight"
        || name.ends_with(".norm.weight")
        || name.starts_with("hyper_connection_mixer.")
        || name.starts_with("mtp.")
        || name.starts_with("dspark.")
        || name.starts_with("dflash2.")
}

/// Extracts the decoder layer index from canonical tensor names matching `(?:^|\.)layers\.(\d+)\.`.
pub fn tensor_layer_idx(name: &str) -> Option<usize> {
    // Sidecar drafters (DFlash2/MTP/DSpark) and vision towers have their own `layers.0..`
    // indices and must be treated as stage-bound non-layer tensors, not decoder layers.
    if name.starts_with("dflash2.")
        || name.starts_with("mtp.")
        || name.starts_with("dspark.")
        || name.starts_with("visual.")
        || name.starts_with("vision_tower.")
        || name.starts_with("vision.")
    {
        return None;
    }
    let rest = if let Some(r) = name.strip_prefix("layers.") {
        r
    } else {
        let pos = name.find(".layers.")?;
        &name[pos + ".layers.".len()..]
    };
    let dot = rest.find('.')?;
    if dot == 0 {
        return None;
    }
    rest[..dot].parse::<usize>().ok()
}

/// Repartitions existing PP `.1cw` stage directories into one rebalanced output stage directory.
pub fn rebalance_onecw_pp4(req: &RebalanceStageRequest) -> Result<RebalanceSummary> {
    let t0 = Instant::now();
    if req.sources.is_empty() {
        bail!("rebalance_onecw_pp4 requires at least one source .1cw directory");
    }
    if req.start_layer >= req.end_layer {
        bail!(
            "invalid layer range [{}..{}) for stage {}",
            req.start_layer,
            req.end_layer,
            req.pp_stage
        );
    }
    fs::create_dir_all(&req.out_dir)
        .with_context(|| format!("failed creating '{}'", req.out_dir.display()))?;

    for fname in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "pack_meta.json",
    ] {
        let src_f = req.sources[0].join(fname);
        if src_f.is_file() {
            let dst_f = req.out_dir.join(fname);
            if src_f != dst_f {
                fs::write(&dst_f, fs::read(&src_f)?)?;
            }
        }
    }

    let mut ranks = Vec::with_capacity(req.tp_size);
    for r in 0..req.tp_size {
        ranks.push(build_stage_rank(r, req)?);
    }

    Ok(RebalanceSummary {
        out_dir: req.out_dir.clone(),
        pp_stage: req.pp_stage,
        start_layer: req.start_layer,
        end_layer: req.end_layer,
        elapsed_s: t0.elapsed().as_secs_f64(),
        ranks,
    })
}

fn sort_key(name: &str) -> (i64, &str) {
    match tensor_layer_idx(name) {
        None => (
            if name.contains("embed") {
                -1
            } else {
                1_000_000
            },
            name,
        ),
        Some(lidx) => (lidx as i64, name),
    }
}

fn open_rank_sources(sources: &[PathBuf], rank: usize) -> Result<(Vec<OnecwFile>, Vec<File>)> {
    let mut files = Vec::with_capacity(sources.len());
    let mut fds = Vec::with_capacity(sources.len());
    for sdir in sources {
        let spath = sdir.join(format!("rank{rank}.1cw"));
        files.push(OnecwFile::open(&spath)?);
        fds.push(
            File::open(&spath)
                .with_context(|| format!("failed opening '{}' for copy", spath.display()))?,
        );
    }
    Ok((files, fds))
}

fn copy_tensor_passthrough(
    sf: &OnecwFile,
    fd: &File,
    tm: &OnecwTensorMeta,
    replicated: bool,
    writer: &mut StreamingOnecwWriter,
    copy_buf: &mut [u8],
) -> Result<()> {
    writer.begin_streamed_tensor(
        tm.name.clone(),
        tm.dtype.clone(),
        tm.layout.clone(),
        tm.shape.clone(),
        tm.nbytes,
        replicated,
        tm.global_scale,
        false,
    )?;
    if !(replicated && writer.omits_replicated_bytes()) {
        let off = sf.header().data_offset + (tm.offset - sf.manifest().file_data_offset_in_arena);
        stream_copy_exact(fd, off, tm.nbytes, writer, copy_buf)?;
    }
    writer.end_streamed_tensor_with(tm.fnv64)
}

fn build_stage_rank(rank: usize, req: &RebalanceStageRequest) -> Result<RebalanceRankSummary> {
    let (src_files, raw_fds) = open_rank_sources(&req.sources, rank)?;
    let primary_hdr = *src_files[0].header();
    let primary_man = src_files[0].manifest();
    let (tp_size, pp_size, world_size) = (
        primary_man.tp_size,
        primary_man.pp_size,
        primary_man.world_size,
    );
    let model_arch = primary_man.model_arch.clone();
    let dedup_replicated = (primary_hdr.flags & ONECW_FLAG_REPLICATED_OMITTED) != 0 && tp_size > 1;
    let tp = tp_size as usize;
    if rank >= tp {
        bail!("rank {rank} out of bounds for source tp_size {tp}");
    }
    let pp_size_usize = pp_size.max(1) as usize;
    if req.pp_stage >= pp_size_usize {
        bail!(
            "rebalance_onecw_pp4: pp_stage={} out of range for pp_size={pp_size_usize}",
            req.pp_stage
        );
    }
    if let Some(sidx) = req.keep_non_layer_from {
        if sidx >= src_files.len() {
            bail!(
                "rebalance_onecw_pp4: keep_non_layer_from={sidx} out of range for {} sources",
                src_files.len()
            );
        }
        if pp_size_usize > 1 {
            for tm in &src_files[sidx].manifest().tensors {
                if tensor_layer_idx(&tm.name).is_some() || is_loop_region_gate(&tm.name) {
                    continue;
                }
                if req.pp_stage > 0 && is_first_stage_only_tensor(&tm.name) {
                    bail!(
                        "rebalance_onecw_pp4: refusing to copy first-stage tensor '{}' from sources[{sidx}] into pp_stage={} (corrupts PP topology and triggers `missing PP recv ring info`); omit --keep-non-layer-from (auto-selected per stage) or pass --keep-non-layer-from -1 for intermediate stages",
                        tm.name,
                        req.pp_stage
                    );
                }
                if req.pp_stage + 1 < pp_size_usize && is_last_stage_only_tensor(&tm.name) {
                    bail!(
                        "rebalance_onecw_pp4: refusing to copy final-stage tensor '{}' from sources[{sidx}] into non-final pp_stage={} (pp_size={pp_size_usize}); omit --keep-non-layer-from (auto-selected per stage) or pass --keep-non-layer-from -1 for intermediate stages",
                        tm.name,
                        req.pp_stage
                    );
                }
            }
        }
    }
    let loop_gate_layer = resolve_loop_gate_layer(&req.sources);

    let mut selected_rep: Vec<(usize, usize)> = Vec::new();
    let mut selected_shd: Vec<(usize, usize, ShardPlan)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for (sidx, sf) in src_files.iter().enumerate() {
        for (tidx, tm) in sf.manifest().tensors.iter().enumerate() {
            if seen.contains(&tm.name) {
                continue;
            }
            if let Some(lidx) = tensor_layer_idx(&tm.name) {
                if !(req.start_layer..req.end_layer).contains(&lidx) {
                    continue;
                }
            } else if is_loop_region_gate(&tm.name) {
                if !(req.start_layer..req.end_layer).contains(&loop_gate_layer) {
                    continue;
                }
            } else if req.keep_non_layer_from != Some(sidx) {
                continue;
            }
            seen.insert(tm.name.clone());
            if tm.replicated {
                if tp > 1
                    && let Some(plan) = shard_plan_for_replicated(&tm.name, req)
                {
                    selected_shd.push((sidx, tidx, plan));
                } else {
                    selected_rep.push((sidx, tidx));
                }
            } else {
                selected_shd.push((sidx, tidx, ShardPlan::Copy));
            }
        }
    }

    selected_rep.sort_by_key(|&(s, t)| sort_key(&src_files[s].manifest().tensors[t].name));
    selected_shd.sort_by_key(|&(s, t, _)| sort_key(&src_files[s].manifest().tensors[t].name));

    // When sharding previously-replicated tensors on rank > 0, payload bytes only exist in rank0.
    let needs_rep_rank0 = rank > 0 && selected_shd.iter().any(|&(_, _, p)| p != ShardPlan::Copy);
    let rep_sources = if needs_rep_rank0 {
        Some(open_rank_sources(&req.sources, 0)?)
    } else {
        None
    };

    let out_path = req.out_dir.join(format!("rank{rank}.1cw"));
    let mut writer = StreamingOnecwWriter::create(
        &out_path,
        rank as u32,
        world_size,
        tp_size,
        pp_size,
        req.pp_stage as u32,
        Some(req.start_layer),
        Some(req.end_layer),
        &model_arch,
        dedup_replicated,
    )?;

    let mut copy_buf = vec![0u8; STREAM_COPY_BUF];

    for &(sidx, tidx) in &selected_rep {
        let sf = &src_files[sidx];
        let tm = &sf.manifest().tensors[tidx];
        copy_tensor_passthrough(sf, &raw_fds[sidx], tm, true, &mut writer, &mut copy_buf)?;
    }
    writer.finish_replicated_phase()?;

    for &(sidx, tidx, plan) in &selected_shd {
        let sf = &src_files[sidx];
        let tm = &sf.manifest().tensors[tidx];
        if plan == ShardPlan::Copy {
            copy_tensor_passthrough(sf, &raw_fds[sidx], tm, false, &mut writer, &mut copy_buf)?;
        } else {
            let (rep_sf, rep_fd) = match &rep_sources {
                Some((files, fds)) => (&files[sidx], &fds[sidx]),
                None => (sf, &raw_fds[sidx]),
            };
            stream_shard_replicated_fp16(
                rep_sf,
                rep_fd,
                &tm.name,
                plan,
                (rank, tp),
                &mut writer,
                &mut copy_buf,
            )?;
        }
    }

    writer.flush_data()?;
    let stats = writer.finish()?;
    let _verified = OnecwFile::open(&out_path)?;

    Ok(RebalanceRankSummary {
        rank,
        num_tensors: stats.tensor_count,
        arena_bytes: stats.arena_bytes,
        data_bytes: stats.data_bytes,
        replicated_bytes: stats.replicated_bytes,
    })
}

fn stream_shard_replicated_fp16(
    rep_sf: &OnecwFile,
    rep_fd: &File,
    name: &str,
    plan: ShardPlan,
    rank_tp: (usize, usize),
    dst: &mut StreamingOnecwWriter,
    buf: &mut [u8],
) -> Result<()> {
    let (rank, tp) = rank_tp;
    let tm = rep_sf
        .tensor(name)
        .ok_or_else(|| anyhow::anyhow!("replicated tensor '{name}' missing in rank0.1cw"))?;
    if tm.dtype != "fp16" || tm.layout != "row_major" || tm.shape.len() != 2 {
        bail!(
            "cannot shard '{name}': expected 2D fp16/row_major, got {}/{} {:?}",
            tm.dtype,
            tm.layout,
            tm.shape
        );
    }
    let rows = usize::try_from(tm.shape[0]).context("negative row dim")?;
    let cols = usize::try_from(tm.shape[1]).context("negative col dim")?;
    let expected = (rows as u64)
        .checked_mul(cols as u64)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("byte-size overflow for '{name}'"))?;
    if tm.nbytes != expected || tm.offset < rep_sf.manifest().file_data_offset_in_arena {
        bail!(
            "invalid replicated tensor '{name}' payload ({} vs {expected})",
            tm.nbytes
        );
    }
    let src_base =
        rep_sf.header().data_offset + (tm.offset - rep_sf.manifest().file_data_offset_in_arena);

    let (out_shape, out_nbytes) = match plan {
        ShardPlan::RowFp16 => {
            if rows % tp != 0 {
                bail!("cannot row-shard '{name}' rows={rows} by tp_size={tp}");
            }
            (
                vec![(rows / tp) as i64, cols as i64],
                ((rows / tp) * cols * 2) as u64,
            )
        }
        ShardPlan::ColFp16 => {
            if cols % tp != 0 {
                bail!("cannot col-shard '{name}' cols={cols} by tp_size={tp}");
            }
            (
                vec![rows as i64, (cols / tp) as i64],
                (rows * (cols / tp) * 2) as u64,
            )
        }
        ShardPlan::Copy => bail!("internal error: unexpected Copy plan for '{name}'"),
    };

    dst.begin_streamed_tensor(
        tm.name.clone(),
        tm.dtype.clone(),
        tm.layout.clone(),
        out_shape,
        out_nbytes,
        false,
        tm.global_scale,
        true,
    )?;
    match plan {
        ShardPlan::RowFp16 => {
            stream_copy_exact(
                rep_fd,
                src_base + (rank as u64) * out_nbytes,
                out_nbytes,
                dst,
                buf,
            )?;
        }
        ShardPlan::ColFp16 => {
            stream_col_slice_fp16(rep_fd, src_base, (rows, cols), (rank, tp), dst, buf)?;
        }
        ShardPlan::Copy => bail!("internal error: unexpected Copy plan for '{name}'"),
    }
    dst.end_streamed_tensor()
}

fn stream_col_slice_fp16(
    src: &File,
    src_base: u64,
    dims: (usize, usize),
    rank_tp: (usize, usize),
    dst: &mut StreamingOnecwWriter,
    buf: &mut [u8],
) -> Result<()> {
    let ((rows, cols), (rank, tp)) = (dims, rank_tp);
    let (src_row_b, dst_row_b) = (cols * 2, (cols / tp) * 2);
    let col_off = rank * dst_row_b;
    if src_row_b <= buf.len() {
        let chunk_rows = (buf.len() / src_row_b).max(1);
        for row in (0..rows).step_by(chunk_rows) {
            let take = (rows - row).min(chunk_rows);
            src.read_exact_at(
                &mut buf[..take * src_row_b],
                src_base + (row * src_row_b) as u64,
            )?;
            for i in 0..take {
                let s = i * src_row_b + col_off;
                dst.write_streamed_chunk(&buf[s..s + dst_row_b])?;
            }
        }
    } else {
        for r in 0..rows {
            let off = src_base + (r * src_row_b + col_off) as u64;
            stream_copy_exact(src, off, dst_row_b as u64, dst, buf)?;
        }
    }
    Ok(())
}

fn stream_copy_exact(
    src: &File,
    mut src_off: u64,
    mut rem: u64,
    dst: &mut StreamingOnecwWriter,
    buf: &mut [u8],
) -> Result<()> {
    while rem > 0 {
        let want = (rem as usize).min(buf.len());
        src.read_exact_at(&mut buf[..want], src_off)?;
        dst.write_streamed_chunk(&buf[..want])?;
        src_off += want as u64;
        rem -= want as u64;
    }
    Ok(())
}

#[cfg(test)]
#[path = "rebalance_pp_tests.rs"]
mod tests;
