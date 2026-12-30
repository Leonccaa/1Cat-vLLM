// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Pure-Rust parallel streaming per-PP-stage `.1cw` packer for GLM-5.4
// (`GlmLoopForConditionalGeneration`: Per-Channel FP8 MLA + Absorbed FP16 W_UK/W_UV +
// 256 MXFP4 routed experts + Loop Damp Gates + optional Stage-last DFlash2-5 sidecar).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_plan::GlmLoopConfig;
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::pack_dflash2::{pack_dflash2_replicated_phase, pack_dflash2_sharded_phase};
use crate::pack_dsv41_layers::{
    Fp8Mode, PreparedRepEntry, PreparedShardedEntry, emit_rep_bytes, emit_rep_fp16, emit_rep_fp32,
    finalize_and_verify, prepare_rep_fp16_entry, prepare_rep_fp32_entry,
};
use crate::pack_glm_loop_layers::{
    emit_glm_mxfp4_experts_streaming, prepare_glm_absorbed_kv_b_entries,
    prepare_glm_fp8_mlp_entries, prepare_glm_rep_fp8_linear, prepare_glm_sharded_fp8_linear,
    write_glm_sharded_entries,
};
use crate::pack_qwen4_aux::{
    packer_threads, parallel_bytes_to_fp16_with_threads, row_slice_bytes, run_ordered_pipeline,
    write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, copy_support_files_with_compat};

#[derive(Debug, Clone)]
pub struct GlmLoopPackOptions {
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub layer_split: Option<String>,
    pub dflash2_dir: Option<PathBuf>,
    pub dedup_replicated: bool,
    pub shard_lm_head: bool,
    pub checksum: bool,
    pub skip_verify: bool,
}

impl Default for GlmLoopPackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            pp_size: 4,
            pp_stage: 0,
            layer_split: None,
            dflash2_dir: None,
            dedup_replicated: true,
            shard_lm_head: true,
            checksum: false,
            skip_verify: false,
        }
    }
}

pub fn resolve_glm_pp_partition(
    num_layers: usize,
    pp_size: usize,
    layer_split: Option<&str>,
) -> Result<Vec<usize>> {
    if pp_size == 0 {
        bail!("invalid pp_size=0");
    }
    if let Some(raw) = layer_split.map(str::trim).filter(|s| !s.is_empty()) {
        let mut counts = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let c = tok
                .parse::<usize>()
                .with_context(|| format!("invalid --layer-split entry '{tok}' in '{raw}'"))?;
            if c == 0 {
                bail!("--layer-split '{raw}' must contain only positive integers");
            }
            counts.push(c);
        }
        if counts.len() != pp_size {
            bail!(
                "--layer-split '{raw}' has {} entries, expected pp_size={pp_size}",
                counts.len()
            );
        }
        let total: usize = counts.iter().sum();
        if total != num_layers {
            bail!("--layer-split '{raw}' sums to {total}, expected num_layers={num_layers}");
        }
        return Ok(counts);
    }
    Ok(GlmLoopConfig::default_pp_partition(num_layers, pp_size))
}

fn detect_src_prefix(store: &RawSafetensorsStore) -> &'static str {
    if store.has("model.language_model.layers.0.input_layernorm.weight") {
        "model.language_model"
    } else if store.has("model.layers.0.input_layernorm.weight") {
        "model"
    } else {
        "model.language_model"
    }
}

fn prepare_glm_rep_layer(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    l: usize,
    is_moe: bool,
) -> Result<Vec<PreparedRepEntry>> {
    let src_lp = format!("{src_prefix}.layers.{l}");
    let dst_lp = format!("layers.{l}");
    let mut out = Vec::with_capacity(18);
    for suffix in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_a_layernorm.weight",
        "self_attn.kv_a_layernorm.weight",
    ] {
        out.push(prepare_rep_fp16_entry(
            store,
            &format!("{src_lp}.{suffix}"),
            format!("{dst_lp}.{suffix}"),
        )?);
    }
    out.extend(prepare_glm_rep_fp8_linear(
        store,
        &format!("{src_lp}.self_attn.q_a_proj"),
        &format!("{dst_lp}.self_attn.q_a_proj"),
    )?);
    out.extend(prepare_glm_rep_fp8_linear(
        store,
        &format!("{src_lp}.self_attn.kv_a_proj_with_mqa"),
        &format!("{dst_lp}.self_attn.kv_a_proj_with_mqa"),
    )?);
    if store.has(&format!("{src_lp}.self_attn.indexer.wk.weight")) {
        out.extend(prepare_glm_rep_fp8_linear(
            store,
            &format!("{src_lp}.self_attn.indexer.wk"),
            &format!("{dst_lp}.self_attn.indexer.wk"),
        )?);
        out.extend(prepare_glm_rep_fp8_linear(
            store,
            &format!("{src_lp}.self_attn.indexer.wq_b"),
            &format!("{dst_lp}.self_attn.indexer.wq_b"),
        )?);
        for sub in ["k_norm.weight", "k_norm.bias", "weights_proj.weight"] {
            let sk = format!("{src_lp}.self_attn.indexer.{sub}");
            if store.has(&sk) {
                out.push(prepare_rep_fp16_entry(
                    store,
                    &sk,
                    format!("{dst_lp}.self_attn.indexer.{sub}"),
                )?);
            }
        }
    }
    if is_moe {
        out.push(prepare_rep_fp16_entry(
            store,
            &format!("{src_lp}.mlp.gate.weight"),
            format!("{dst_lp}.mlp.gate.weight"),
        )?);
        out.push(prepare_rep_fp32_entry(
            store,
            &format!("{src_lp}.mlp.gate.e_score_correction_bias"),
            format!("{dst_lp}.mlp.gate.e_score_correction_bias"),
        )?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn prepare_glm_sharded_layer(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    l: usize,
    is_moe: bool,
    num_heads: usize,
    qk_nope: usize,
    v_dim: usize,
    kv_lora: usize,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let src_lp = format!("{src_prefix}.layers.{l}");
    let dst_lp = format!("layers.{l}");
    std::thread::scope(|s| -> Result<Vec<PreparedShardedEntry>> {
        let h_qb = s.spawn(|| {
            prepare_glm_sharded_fp8_linear(
                store,
                &format!("{src_lp}.self_attn.q_b_proj"),
                &format!("{dst_lp}.self_attn.q_b_proj"),
                Fp8Mode::Col,
                tp,
            )
        });
        let h_kvb = s.spawn(|| {
            prepare_glm_absorbed_kv_b_entries(
                store,
                &format!("{src_lp}.self_attn.kv_b_proj"),
                &format!("{dst_lp}.self_attn"),
                num_heads,
                qk_nope,
                v_dim,
                kv_lora,
                tp,
            )
        });
        let h_o = s.spawn(|| {
            prepare_glm_sharded_fp8_linear(
                store,
                &format!("{src_lp}.self_attn.o_proj"),
                &format!("{dst_lp}.self_attn.o_proj"),
                Fp8Mode::Row,
                tp,
            )
        });
        let h_mlp = s.spawn(|| {
            if is_moe {
                prepare_glm_fp8_mlp_entries(
                    store,
                    &format!("{src_lp}.mlp.shared_experts"),
                    &format!("{dst_lp}.mlp.shared_experts"),
                    tp,
                )
            } else {
                prepare_glm_fp8_mlp_entries(
                    store,
                    &format!("{src_lp}.mlp"),
                    &format!("{dst_lp}.mlp"),
                    tp,
                )
            }
        });

        let mut out = Vec::with_capacity(12);
        out.extend(
            h_qb.join()
                .map_err(|_| anyhow::anyhow!("q_b_proj worker panicked"))??,
        );
        out.extend(
            h_kvb
                .join()
                .map_err(|_| anyhow::anyhow!("kv_b_proj worker panicked"))??,
        );
        out.extend(
            h_o.join()
                .map_err(|_| anyhow::anyhow!("o_proj worker panicked"))??,
        );
        out.extend(
            h_mlp
                .join()
                .map_err(|_| anyhow::anyhow!("mlp worker panicked"))??,
        );
        Ok(out)
    })
}

/// Packs one PP stage of GLM-5.4 (`GlmLoopForConditionalGeneration`) into `tp_size` `.1cw` files.
pub fn pack_glm_loop_stage(
    model_dir: &Path,
    out_dir: &Path,
    opts: &GlmLoopPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    if opts.tp_size == 0 || opts.pp_size == 0 || opts.pp_stage >= opts.pp_size {
        bail!(
            "invalid TP/PP config: tp={}, pp={}, stage={}",
            opts.tp_size,
            opts.pp_size,
            opts.pp_stage
        );
    }
    let cfg_path = model_dir.join("config.json");
    let root: Value = serde_json::from_str(
        &fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed reading '{}'", cfg_path.display()))?,
    )?;
    let text = root.get("text_config").unwrap_or(&root);
    let num_layers = text
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(78) as usize;
    let num_experts = text
        .get("n_routed_experts")
        .or_else(|| text.get("num_experts"))
        .and_then(Value::as_u64)
        .unwrap_or(256) as usize;
    let num_heads = text
        .get("num_attention_heads")
        .and_then(Value::as_u64)
        .unwrap_or(64) as usize;
    let glm_cfg = GlmLoopConfig::from_json(text, num_layers);

    let counts = resolve_glm_pp_partition(num_layers, opts.pp_size, opts.layer_split.as_deref())?;
    let layer_start: usize = counts[..opts.pp_stage].iter().sum();
    let layer_end = layer_start + counts[opts.pp_stage];
    let has_embed = opts.pp_stage == 0;
    let has_lm_head = opts.pp_stage + 1 == opts.pp_size;
    let has_loop_gates =
        layer_start <= glm_cfg.loop_prelude_layers && glm_cfg.loop_prelude_layers < layer_end;
    let attach_dflash2 = has_lm_head && opts.dflash2_dir.is_some();

    let store = RawSafetensorsStore::open(model_dir)?;
    let src_prefix = detect_src_prefix(&store);

    fs::create_dir_all(out_dir)?;
    let tp = opts.tp_size;
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("GlmLoopForConditionalGeneration");

    let mut writers = Vec::with_capacity(tp);
    for r in 0..tp {
        writers.push(StreamingOnecwWriter::create(
            out_dir.join(format!("rank{r}.1cw")),
            r as u32,
            tp as u32,
            tp as u32,
            opts.pp_size as u32,
            opts.pp_stage as u32,
            Some(layer_start),
            Some(layer_end),
            arch,
            opts.dedup_replicated,
        )?);
    }

    // ---- Phase 1: Replicated Tensors ----
    if has_embed {
        emit_rep_fp16(
            &mut writers,
            &store,
            &format!("{src_prefix}.embed_tokens.weight"),
            "embed_tokens.weight",
            opts.checksum,
        )?;
    } else if attach_dflash2 {
        emit_rep_fp16(
            &mut writers,
            &store,
            &format!("{src_prefix}.embed_tokens.weight"),
            "dflash2.embed_tokens.weight",
            opts.checksum,
        )?;
    }
    if has_loop_gates {
        for c in 0..glm_cfg.loop_cycles {
            for suf in ["weight", "bias"] {
                let k = format!("loop_region_gate_1_{c}.{suf}");
                if store.has(&k) {
                    emit_rep_fp32(&mut writers, &store, &k, &k, opts.checksum)?;
                }
            }
        }
    }
    if has_lm_head {
        emit_rep_fp16(
            &mut writers,
            &store,
            &format!("{src_prefix}.norm.weight"),
            "norm.weight",
            opts.checksum,
        )?;
    }

    let local_count = layer_end - layer_start;
    let rep_workers = packer_threads().min(4);
    run_ordered_pipeline(
        local_count,
        2,
        rep_workers,
        |idx| {
            let l = layer_start + idx;
            prepare_glm_rep_layer(&store, src_prefix, l, l >= glm_cfg.first_k_dense_replace)
        },
        |_idx, entries| {
            for e in entries {
                emit_rep_bytes(
                    &mut writers,
                    &e.name,
                    &e.bytes,
                    e.dtype,
                    e.layout,
                    e.shape,
                    opts.checksum,
                )?;
            }
            Ok(())
        },
    )?;

    if attach_dflash2 && let Some(ref df_dir) = opts.dflash2_dir {
        let _ = pack_dflash2_replicated_phase(df_dir, &mut writers, tp)?;
    }

    for w in writers.iter_mut() {
        w.finish_replicated_phase()?;
    }

    // ---- Phase 2: Sharded Tensors ----
    if has_lm_head {
        let lm_k = "lm_head.weight";
        let lm_m = store
            .meta(lm_k)
            .ok_or_else(|| anyhow::anyhow!("missing '{lm_k}'"))?;
        let lm_raw = store.read_tensor(lm_k)?;
        let lm_f16 = parallel_bytes_to_fp16_with_threads(lm_m.dtype, &lm_raw, packer_threads())?;
        if opts.shard_lm_head && tp > 1 {
            if !lm_m.shape[0].is_multiple_of(tp) {
                bail!("lm_head rows={} not divisible by tp={tp}", lm_m.shape[0]);
            }
            let vl = lm_m.shape[0] / tp;
            write_ranks_parallel(&mut writers, |r, w| {
                let sl = row_slice_bytes(&lm_f16, &lm_m.shape, 2, r * vl, vl)?;
                w.add_tensor(
                    "lm_head.weight",
                    Some(sl),
                    "fp16",
                    "row_major",
                    vec![vl as i64, lm_m.shape[1] as i64],
                    sl.len() as u64,
                    false,
                    1.0,
                    opts.checksum,
                )
            })?;
        } else {
            emit_rep_bytes(
                &mut writers,
                "lm_head.weight",
                &lm_f16,
                "fp16",
                "row_major",
                lm_m.shape.iter().map(|&d| d as i64).collect(),
                opts.checksum,
            )?;
        }
    }

    for l in layer_start..layer_end {
        let is_moe = l >= glm_cfg.first_k_dense_replace;
        let entries = prepare_glm_sharded_layer(
            &store,
            src_prefix,
            l,
            is_moe,
            num_heads,
            glm_cfg.qk_nope_head_dim,
            glm_cfg.v_head_dim,
            glm_cfg.kv_lora_rank,
            tp,
        )?;
        write_glm_sharded_entries(&mut writers, &entries, opts.checksum)?;
        if is_moe {
            emit_glm_mxfp4_experts_streaming(
                &mut writers,
                &store,
                &format!("{src_prefix}.layers.{l}"),
                &format!("layers.{l}"),
                num_experts,
                opts.checksum,
            )?;
        }
        info!(
            stage = opts.pp_stage,
            layer = l,
            is_moe,
            elapsed_s = format!("{:.1}", t0.elapsed().as_secs_f64()),
            "packed GLM-5.4 layer"
        );
    }

    if attach_dflash2 && let Some(ref df_dir) = opts.dflash2_dir {
        let _ = pack_dflash2_sharded_phase(df_dir, &mut writers, tp)?;
    }

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    copy_support_files_with_compat(model_dir, out_dir)?;
    let stage_info = json!({
        "family": "glm_loop",
        "pp_size": opts.pp_size,
        "pp_stage": opts.pp_stage,
        "tp_size": tp,
        "layer_start": layer_start,
        "layer_end": layer_end,
        "layer_split": counts,
        "has_embed": has_embed,
        "has_lm_head": has_lm_head,
        "has_loop_gates": has_loop_gates,
        "has_dflash2": attach_dflash2,
    });
    fs::write(
        out_dir.join("stage_info.json"),
        serde_json::to_string_pretty(&stage_info)?,
    )?;
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_string_pretty(&json!({
            "family": "glm_loop",
            "has_dflash2": attach_dflash2,
            "tp_size": tp,
            "pp_size": opts.pp_size,
            "pp_stage": opts.pp_stage,
        }))?,
    )?;

    let total_disk_bytes: u64 = stats.iter().map(|s| s.data_bytes).sum();
    let arena_bytes: u64 = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes: u64 = stats.first().map_or(0, |s| s.replicated_bytes);
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch.to_string(),
        tp_size: tp,
        pp_size: opts.pp_size,
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s: t0.elapsed().as_secs_f64(),
        has_mtp: false,
        has_dflash2: attach_dflash2,
    })
}
