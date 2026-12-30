// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.1 — HuggingFace `config.json` synthesized from GGUF metadata (moved out of
// `gguf_pack/mod.rs`), plus the optional mmproj vision keys of a vision-enabled GGUF pack.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use super::{GgufModelSpec, extract_gguf_spec};
use crate::gguf::{GgufMetadata, GgufSource};
use crate::gguf_mmproj::{MmprojSource, add_mmproj_vision_config};

/// Read-only GGUF metadata inspection that synthesizes HuggingFace `config.json` in memory
/// without writing any `.1cw` pack files or loading tensor payloads (used by `onecat plan`).
pub fn synthesize_gguf_config_json(gguf_path: &Path, tp_size: usize) -> Result<Value> {
    if !matches!(tp_size, 1 | 2 | 4 | 8) {
        bail!("tp_size must be 1, 2, 4, or 8 (got {tp_size})");
    }
    let src = GgufSource::open(gguf_path)?;
    let spec = extract_gguf_spec(&src, tp_size)?;
    Ok(build_gguf_config_json(&spec))
}

fn build_gguf_config_json(spec: &GgufModelSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("architectures".into(), json!([spec.hf_arch]));
    obj.insert("model_type".into(), json!(spec.model_type));
    obj.insert("gguf_architecture".into(), json!(spec.gguf_arch));
    obj.insert("vocab_size".into(), json!(spec.vocab_size));
    obj.insert("hidden_size".into(), json!(spec.hidden_size));
    obj.insert("intermediate_size".into(), json!(spec.intermediate_size));
    obj.insert("num_hidden_layers".into(), json!(spec.num_layers));
    if spec.embedded_mtp {
        obj.insert("mtp_num_hidden_layers".into(), json!(1));
    }
    if let Some(ple) = &spec.ple {
        obj.insert("ple_layer_ids".into(), json!([ple.layer + 1]));
        obj.insert("ngram_size".into(), json!(3));
        obj.insert("heads_per_ngram".into(), json!(8));
        obj.insert("ple_conv_kernel_size".into(), json!(4));
    }
    obj.insert("num_attention_heads".into(), json!(spec.num_heads));
    obj.insert("num_key_value_heads".into(), json!(spec.num_kv_heads));
    obj.insert("head_dim".into(), json!(spec.head_dim));
    obj.insert("rms_norm_eps".into(), json!(spec.rms_norm_eps));
    obj.insert("rope_theta".into(), json!(spec.rope_theta));
    obj.insert(
        "partial_rotary_factor".into(),
        json!(spec.partial_rotary_factor),
    );
    obj.insert(
        "max_position_embeddings".into(),
        json!(spec.max_position_embeddings),
    );
    obj.insert("tie_word_embeddings".into(), json!(!spec.has_output_weight));
    obj.insert("attn_output_gate".into(), json!(spec.attn_output_gate));
    obj.insert("layer_types".into(), json!(spec.layer_types));
    obj.insert("torch_dtype".into(), json!("float16"));
    if spec.num_experts > 0 {
        obj.insert("num_experts".into(), json!(spec.num_experts));
        obj.insert(
            "num_experts_per_tok".into(),
            json!(spec.num_experts_per_tok),
        );
        obj.insert(
            "moe_intermediate_size".into(),
            json!(spec.moe_intermediate_size),
        );
        if spec.shared_expert_intermediate_size > 0 {
            obj.insert(
                "shared_expert_intermediate_size".into(),
                json!(spec.shared_expert_intermediate_size),
            );
        }
    }
    if spec.linear_num_value_heads > 0 {
        obj.insert(
            "linear_num_key_heads".into(),
            json!(spec.linear_num_key_heads),
        );
        obj.insert(
            "linear_num_value_heads".into(),
            json!(spec.linear_num_value_heads),
        );
        obj.insert(
            "linear_key_head_dim".into(),
            json!(spec.linear_key_head_dim),
        );
        obj.insert(
            "linear_value_head_dim".into(),
            json!(spec.linear_value_head_dim),
        );
        obj.insert(
            "linear_conv_kernel_dim".into(),
            json!(spec.linear_conv_kernel_dim),
        );
    }
    if spec.hc_count > 0 {
        obj.insert("hc_count".into(), json!(spec.hc_count));
        obj.insert("hc_lowrank".into(), json!(spec.hc_lowrank));
    }
    if let Some(ref qname) = spec.primary_ggml_quant {
        obj.insert(
            "quantization_config".into(),
            json!({
                "quant_method": "gguf",
                "ggml_type": qname,
                "avg_bits_per_weight": (spec.avg_bits_per_weight * 100.0).round() / 100.0,
            }),
        );
    }
    if let Some(bos) = spec.bos_token_id {
        obj.insert("bos_token_id".into(), json!(bos));
    }
    if spec.eos_token_ids.len() == 1 {
        obj.insert("eos_token_id".into(), json!(spec.eos_token_ids[0]));
    } else if !spec.eos_token_ids.is_empty() {
        obj.insert("eos_token_id".into(), json!(spec.eos_token_ids));
    }
    Value::Object(obj)
}

/// Writes `config.json`; with an mmproj, also its `vision_config`, image token ids and M-RoPE.
pub(super) fn write_gguf_config_json(
    out_dir: &Path,
    spec: &GgufModelSpec,
    text_md: &GgufMetadata,
    mmproj: Option<&MmprojSource>,
) -> Result<()> {
    let mut val = build_gguf_config_json(spec);
    if let Some(mm) = mmproj {
        add_mmproj_vision_config(&mut val, mm.spec(), text_md)?;
    }
    fs::write(
        out_dir.join("config.json"),
        serde_json::to_vec_pretty(&val)?,
    )
    .context("failed to write synthesized config.json from GGUF metadata")
}
