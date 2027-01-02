// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Preflight of `--qsa-index` on checkpoints that are not packed yet.

use std::fs;

use onecat_plan::QsaIndexMode;
use serde_json::json;

use super::tests::{TmpGuard, full_mesh_v100s, write_dummy_1cw, write_min_st};
use super::*;

/// `layer_types` calls every attention layer `full_attention`; the tensors decide.
#[test]
fn sharded_qsa_index_is_admitted_from_raw_tensors() {
    let tmp = TmpGuard::new("qsa_index");
    let cfg = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text", "vocab_size": 248320, "hidden_size": 2048,
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "max_position_embeddings": 262144,
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention"
            ],
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512
        }
    });
    let qk = "model.layers.3.self_attn.indexer.index_qk_proj.weight";
    let norm = "model.layers.3.self_attn.indexer.q_layernorm.weight";
    let plan_from = |name: &str, file: &str, tensors: &[(&str, Vec<usize>)], qsa_index| {
        let dir = tmp.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        write_min_st(&dir.join("model.safetensors"), tensors);
        let pre = preflight_model_and_overlays(&PreflightInput {
            model: &dir.join(file),
            pack_dir: None,
            layout: &onecat_plan::StageLayout::uniform(2, 1).unwrap(),
            strict_stage: true,
            overlays: &PackOverlayArgs::default(),
        })?;
        let engine = EngineConfig {
            stage_layout: onecat_plan::StageLayout::uniform(2, 1).unwrap(),
            max_concurrency: 4,
            ..EngineConfig::default()
        };
        let policy = SchedulerPolicyConfig {
            qsa_index,
            ..Default::default()
        };
        resolve_preflight_plan_with_scheduler(
            &pre,
            engine,
            Some(0),
            &full_mesh_v100s(2),
            policy,
            &onecat_plan::ArchBackend::Sm70.backend_info(),
        )
    };
    let plan = |name: &str, tensors: &[(&str, Vec<usize>)], qsa_index| {
        plan_from(name, "", tensors, qsa_index)
    };
    let indexer = [(qk, vec![640, 2048]), (norm, vec![128])];
    let whole = plan("a", &indexer, QsaIndexMode::ReplicatedFp16).unwrap();
    for (mode, bytes) in [
        (QsaIndexMode::ShardedFp16, 512),
        (QsaIndexMode::ShardedInt8, 264),
    ] {
        let sharded = plan("a", &indexer, mode).unwrap();
        let saved = whole.vram.kv_block_bytes - sharded.vram.kv_block_bytes;
        assert_eq!(saved, 1024 - bytes, "{mode:?}");
    }
    let none = [("model.norm.weight", vec![2048])];
    plan("b", &none, QsaIndexMode::ReplicatedFp16).unwrap();
    let err = plan("b", &none, QsaIndexMode::ShardedFp16).unwrap_err();
    assert!(err.to_string().contains("QSA indexer"), "{err}");

    // A file named on the command line is read even next to a pack.
    for (name, tensors) in [("c", &indexer[..]), ("d", &none[..])] {
        fs::create_dir_all(tmp.0.join(name)).unwrap();
        write_dummy_1cw(&tmp.0.join(name).join("rank0.1cw"), 0, 2);
        for mode in [
            QsaIndexMode::ReplicatedFp16,
            QsaIndexMode::ShardedFp16,
            QsaIndexMode::ShardedInt8,
        ] {
            let bytes = |r: Result<SM70ExecutionPlan>| {
                r.map(|p| p.vram.kv_block_bytes).map_err(|e| e.to_string())
            };
            let alone = if name == "c" { "a" } else { "b" };
            assert_eq!(
                bytes(plan_from(name, "model.safetensors", tensors, mode)),
                bytes(plan(alone, tensors, mode)),
                "{name} {mode:?}"
            );
        }
    }
}
