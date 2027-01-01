// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::*;
use crate::{EngineConfig, HostKvTierMode, KvCodecKind, SM70ExecutionPlan};

const GIB: u64 = 1024 * 1024 * 1024;

fn flash_next_json() -> Value {
    json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_exp_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "mtp_num_hidden_layers": 1,
            "max_position_embeddings": FLASH_NEXT_NATIVE,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": true
            }
        }
    })
}

fn qwen4_35b_json() -> Value {
    let mut raw = flash_next_json();
    raw["architectures"][0] = json!("Qwen4MoeForConditionalGeneration");
    let text = &mut raw["text_config"];
    text["model_type"] = json!("qwen4_moe_text");
    text["hidden_size"] = json!(2048);
    text["num_hidden_layers"] = json!(40);
    text["num_attention_heads"] = json!(16);
    text["linear_num_value_heads"] = json!(32);
    text["num_experts"] = json!(256);
    text["num_experts_per_tok"] = json!(8);
    text["moe_intermediate_size"] = json!(512);
    text["shared_expert_intermediate_size"] = json!(512);
    text["max_position_embeddings"] = json!(MAX_POSITIONS);
    raw
}

/// The same 35B config in both published weight formats.
fn qwen4_35b_weight_formats(declared: usize) -> [Value; 2] {
    [
        json!({"quant_method": "modelopt", "quant_algo": "NVFP4"}),
        json!({"quant_method": "fp8"}),
    ]
    .map(|quant| {
        let mut raw = qwen4_35b_json();
        raw["quantization_config"] = quant;
        raw["text_config"]["max_position_embeddings"] = json!(declared);
        raw
    })
}

fn parse(raw: &Value) -> ModelConfig {
    ModelConfig::from_json_value(raw).unwrap()
}

fn resolve(model: &ModelConfig, requested: usize) -> Qwen4Rope {
    model.resolve_qwen4_rope(requested).unwrap().unwrap()
}

fn resolve_err(model: &ModelConfig, requested: usize) -> String {
    model.resolve_qwen4_rope(requested).unwrap_err().to_string()
}

fn v100s() -> Vec<DeviceInfo> {
    (0..4)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: Some(31 * GIB),
            nvlink_peers_mask: 15 & !(1 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
}

fn engine_cfg(max_context: usize) -> EngineConfig {
    EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context,
        max_concurrency: 1,
        mtp_steps: 5,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..EngineConfig::default()
    }
}

#[test]
fn flash_next_default_yarn_follows_requested_length() {
    let model = parse(&flash_next_json());
    for (requested, factor) in [
        (0, 1),
        (4_096, 1),
        (262_144, 1),
        (262_145, 2),
        (524_288, 2),
        (524_289, 4),
        (1_048_576, 4),
    ] {
        let expected = Qwen4Rope {
            max_position_embeddings: FLASH_NEXT_NATIVE * factor,
            original_max_position_embeddings: FLASH_NEXT_NATIVE,
            yarn_factor: factor as f64,
            source: if factor == 1 {
                Qwen4RopeSource::CheckpointNative
            } else {
                Qwen4RopeSource::FlashNextDefaultYarn
            },
        };
        assert_eq!(resolve(&model, requested), expected, "L={requested}");
    }
    assert!(resolve_err(&model, MAX_POSITIONS + 1).contains("coverage 1048576"));

    // The parsed checkpoint values stay untouched.
    assert_eq!(model.max_position_embeddings, FLASH_NEXT_NATIVE);
    assert_eq!((model.yarn_factor, model.rope_theta), (1.0, 10_000_000.0));
    assert_eq!(model.rotary_dim, 64);
    assert_eq!(model.mrope_section, Some([11, 11, 10]));
    assert_eq!(model.mrope_interleaved, Some(true));
}

#[test]
fn checkpoint_yarn_wins_and_is_never_stacked() {
    // Deployed 512K view: both blocks are scaled and max_position_embeddings stays native.
    let mut raw = flash_next_json();
    let text = &mut raw["text_config"];
    text["rope_parameters"]["rope_type"] = json!("yarn");
    text["rope_parameters"]["factor"] = json!(2);
    text["rope_parameters"]["original_max_position_embeddings"] = json!(FLASH_NEXT_NATIVE);
    text["rope_scaling"] = text["rope_parameters"].clone();
    for declared in [FLASH_NEXT_NATIVE, 2 * FLASH_NEXT_NATIVE] {
        raw["text_config"]["max_position_embeddings"] = json!(declared);
        let model = parse(&raw);
        let rope = resolve(&model, 0);
        assert_eq!(rope.source, Qwen4RopeSource::CheckpointYarn);
        assert_eq!(rope.yarn_factor, 2.0);
        assert_eq!(rope.original_max_position_embeddings, FLASH_NEXT_NATIVE);
        assert_eq!(rope.max_position_embeddings, 524_288);
        // Short instances keep the same table.
        assert_eq!(resolve(&model, 4_096), rope);
        assert_eq!(resolve(&model, 524_288), rope);
        assert!(resolve_err(&model, 524_289).contains("coverage 524288"));
    }

    // An explicit factor of 1 also opts out of the default extension.
    raw["text_config"]["max_position_embeddings"] = json!(FLASH_NEXT_NATIVE);
    raw["text_config"]["rope_parameters"]["factor"] = json!(1.0);
    assert!(resolve_err(&parse(&raw), 524_288).contains("coverage 262144"));
}

#[test]
fn legacy_scaling_is_not_hidden_and_its_original_ignores_table_rows() {
    let mut raw = flash_next_json();
    raw["text_config"]["rope_scaling"] = json!({"type": "yarn", "factor": 4.0});
    let hidden = parse(&raw);
    raw["text_config"]["rope_parameters"] = Value::Null;
    let null_block = parse(&raw);
    for model in [hidden, null_block] {
        for requested in [0, 8_192, MAX_POSITIONS] {
            let rope = resolve(&model, requested);
            assert_eq!(rope.source, Qwen4RopeSource::CheckpointYarn);
            assert_eq!(rope.yarn_factor, 4.0);
            assert_eq!(rope.original_max_position_embeddings, FLASH_NEXT_NATIVE);
        }
    }

    // A type-only MRoPE block and factor=1 carry no scaling.
    raw = flash_next_json();
    raw["text_config"]["rope_scaling"] = json!({"type": "mrope", "mrope_section": [11, 11, 10]});
    raw["text_config"]["rope_parameters"]["factor"] = json!(1.0);
    assert_eq!(
        resolve(&parse(&raw), 524_288).source,
        Qwen4RopeSource::FlashNextDefaultYarn
    );
}

#[test]
fn unsupported_explicit_scaling_is_rejected() {
    for (block, needle) in [
        (json!({"rope_type": "linear", "factor": 2.0}), "linear"),
        (json!({"rope_type": "yarn"}), "numeric factor"),
        (
            json!({"rope_type": "yarn", "factor": "2"}),
            "numeric factor",
        ),
        (
            json!({"rope_type": "yarn", "factor": 0.5}),
            "numeric factor",
        ),
        (
            json!({"rope_type": "yarn", "factor": 2.0, "beta_fast": 16}),
            "beta_fast",
        ),
        (
            json!({"rope_type": "yarn", "factor": 2.0, "attention_factor": 1.0}),
            "attention_factor",
        ),
        (
            json!({"rope_type": "yarn", "factor": 2.0, "mscale": 1.0}),
            "mscale",
        ),
        (
            json!({"rope_type": "yarn", "factor": 2.0, "truncate": false}),
            "truncate",
        ),
        (
            json!({"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 0}),
            "original_max_position_embeddings",
        ),
    ] {
        let mut raw = flash_next_json();
        raw["text_config"]["rope_scaling"] = block;
        let err = resolve_err(&parse(&raw), 0);
        assert!(err.contains(needle), "{needle}: {err}");
    }

    // Spelled-out defaults are fine.
    let mut raw = flash_next_json();
    raw["text_config"]["rope_scaling"] = json!({
        "rope_type": "yarn", "factor": 2.0, "beta_fast": 32, "beta_slow": 1,
        "attention_factor": 1.069_314_718_055_994_6, "truncate": true, "mscale": null
    });
    assert_eq!(resolve(&parse(&raw), 0).yarn_factor, 2.0);
}

#[test]
fn qwen4_35b_uses_native_1m_for_both_weight_formats() {
    let native = Qwen4Rope {
        max_position_embeddings: MAX_POSITIONS,
        original_max_position_embeddings: MAX_POSITIONS,
        yarn_factor: 1.0,
        source: Qwen4RopeSource::CheckpointNative,
    };
    for raw in qwen4_35b_weight_formats(MAX_POSITIONS) {
        let model = parse(&raw);
        for requested in [0, 32_768, 524_288, MAX_POSITIONS] {
            assert_eq!(resolve(&model, requested), native);
        }
        assert!(resolve_err(&model, MAX_POSITIONS + 1).contains("coverage 1048576"));
    }
}

#[test]
fn qwen4_35b_short_declaration_is_a_limit_without_default_yarn() {
    const DECLARED: usize = 262_144;
    for raw in qwen4_35b_weight_formats(DECLARED) {
        let model = parse(&raw);
        let native = Qwen4Rope {
            max_position_embeddings: DECLARED,
            original_max_position_embeddings: DECLARED,
            yarn_factor: 1.0,
            source: Qwen4RopeSource::CheckpointNative,
        };
        for requested in [0, 32_768, DECLARED] {
            assert_eq!(resolve(&model, requested), native);
        }
        for requested in [DECLARED + 1, 524_288, MAX_POSITIONS] {
            assert!(resolve_err(&model, requested).contains("coverage 262144"));
        }
    }

    // Either name identifies Qwen4 when the other one is missing.
    for (arch, model_type) in [
        (json!("Qwen4MoeForConditionalGeneration"), Value::Null),
        (Value::Null, json!("qwen4_moe_text")),
    ] {
        let mut raw = qwen4_35b_json();
        raw["architectures"][0] = arch;
        raw["text_config"]["model_type"] = model_type;
        raw["text_config"]["max_position_embeddings"] = json!(DECLARED);
        assert!(resolve_err(&parse(&raw), DECLARED + 1).contains("coverage 262144"));
    }
}

#[test]
fn qwen4_35b_explicit_yarn_sets_the_coverage() {
    let yarn = json!({
        "rope_type": "yarn", "factor": 2, "original_max_position_embeddings": 262_144
    });
    for mut raw in qwen4_35b_weight_formats(262_144) {
        // The geometry-only `rope_parameters` block must not hide it.
        raw["text_config"]["rope_scaling"] = yarn.clone();
        let model = parse(&raw);
        assert_eq!(model.yarn_factor, 1.0);
        let expected = Qwen4Rope {
            max_position_embeddings: 524_288,
            original_max_position_embeddings: 262_144,
            yarn_factor: 2.0,
            source: Qwen4RopeSource::CheckpointYarn,
        };
        for requested in [0, 262_145, 524_288] {
            assert_eq!(resolve(&model, requested), expected);
        }
        assert!(resolve_err(&model, 524_289).contains("coverage 524288"));

        for (key, value, needle) in [
            ("rope_type", json!("linear"), "linear"),
            ("factor", json!("2"), "numeric factor"),
            ("beta_fast", json!(16), "beta_fast"),
        ] {
            let mut bad = raw.clone();
            bad["text_config"]["rope_scaling"][key] = value;
            assert!(resolve_err(&parse(&bad), 0).contains(needle), "{key}");
        }
    }

    // Without an original length the declared one stays the limit, also for factor 3.
    for (declared, factor, original) in [
        (262_144, 2, 131_072),
        (262_144, 3, 87_381),
        (MAX_POSITIONS, 4, 262_144),
    ] {
        for mut raw in qwen4_35b_weight_formats(declared) {
            raw["text_config"]["rope_scaling"] = json!({"rope_type": "yarn", "factor": factor});
            let model = parse(&raw);
            let rope = resolve(&model, 0);
            assert_eq!(rope.original_max_position_embeddings, original);
            assert_eq!(rope.max_position_embeddings, declared);
            assert!(resolve_err(&model, declared + 1).contains(&format!("coverage {declared}")));
        }
    }
}

#[test]
fn other_models_keep_their_parsed_config() {
    let scaling = json!({
        "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32_768
    });
    let dense = json!({
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
        "hidden_size": 3584, "intermediate_size": 18944, "num_hidden_layers": 28,
        "num_attention_heads": 28, "num_key_value_heads": 4, "head_dim": 128,
        "max_position_embeddings": 131_072, "rope_scaling": scaling
    });
    let mut other_moe = qwen4_35b_json();
    other_moe["architectures"][0] = json!("Qwen3_5MoeForConditionalGeneration");
    other_moe["text_config"]["model_type"] = json!("qwen3_5_moe_text");
    other_moe["text_config"]["max_position_embeddings"] = json!(131_072);
    other_moe["text_config"]["rope_parameters"] = scaling;
    // Same shape and declared length as native Qwen4-35B, only the name differs.
    let mut other_moe_1m = other_moe.clone();
    other_moe_1m["text_config"]["max_position_embeddings"] = json!(MAX_POSITIONS);
    for raw in [dense, other_moe, other_moe_1m] {
        let model = parse(&raw);
        // No coverage check either, as before.
        for requested in [0, 32_768, 2 * MAX_POSITIONS] {
            assert_eq!(model.resolve_qwen4_rope(requested).unwrap(), None);
        }
        assert_eq!(model.yarn_factor, 4.0);
        assert_eq!(model.yarn_original_max_position_embeddings, 32_768);
    }
    let dense =
        parse(&json!({"architectures": ["Qwen2ForCausalLM"], "rope_scaling": {"factor": 2}}));
    assert_eq!(dense.rope_scaling, None);
}

#[test]
fn gpu_only_and_unified_plans_share_one_policy() {
    let model = parse(&flash_next_json());
    for (max_context, factor) in [(0, 1.0), (262_144, 1.0), (524_288, 2.0), (1_048_576, 4.0)] {
        let gpu = SM70ExecutionPlan::resolve(&engine_cfg(max_context), &v100s(), &model).unwrap();
        let unified = SM70ExecutionPlan::resolve(
            &EngineConfig {
                hicache_cpu_gb: 64.0,
                ..engine_cfg(max_context)
            },
            &v100s(),
            &model,
        )
        .unwrap();
        assert_eq!(unified.host_kv.mode, HostKvTierMode::UnifiedActiveSparse);
        let rope = gpu.qwen4_rope.unwrap();
        assert_eq!(unified.qwen4_rope, Some(rope));
        assert_eq!(rope.yarn_factor, factor);
        let length = if max_context == 0 {
            262_144
        } else {
            max_context
        };
        assert_eq!((gpu.max_context, unified.max_context), (length, length));
        let manifest = gpu.manifest_string();
        assert!(manifest.contains(&format!("max_ctx={length} ")));
        assert!(manifest.contains(&format!(
            "RoPE: factor={factor} original=262144 coverage={} source={}",
            rope.max_position_embeddings,
            rope.source.as_str()
        )));
    }
}

#[test]
fn capacity_clamps_keep_the_requested_position_policy() {
    let model = parse(&flash_next_json());
    let cfg = EngineConfig {
        strict_plan: false,
        ..engine_cfg(524_288)
    };
    let mut plan = SM70ExecutionPlan::resolve(&cfg, &v100s(), &model).unwrap();
    let rope = plan.qwen4_rope;
    plan.reconcile_context(&cfg, 200_000 / plan.block_size)
        .unwrap();
    assert_eq!(plan.max_context, 200_000);
    assert_eq!(plan.qwen4_rope, rope);

    // Omitting --max-context still limits the instance to resident capacity.
    let auto = engine_cfg(0);
    let mut plan = SM70ExecutionPlan::resolve(&auto, &v100s(), &model).unwrap();
    plan.reconcile_context(&auto, 1_000).unwrap();
    assert_eq!(plan.max_context, 1_000 * plan.block_size);
    assert_eq!(plan.qwen4_rope.unwrap().yarn_factor, 1.0);
}

#[test]
fn short_35b_plans_reject_undeclared_lengths_on_gpu_and_unified() {
    for raw in qwen4_35b_weight_formats(262_144) {
        let model = parse(&raw);
        for hicache_cpu_gb in [0.0, 64.0] {
            let plan = |max_context| {
                let cfg = EngineConfig {
                    hicache_cpu_gb,
                    ..engine_cfg(max_context)
                };
                SM70ExecutionPlan::resolve(&cfg, &v100s(), &model)
            };
            for max_context in [0, 262_144] {
                let plan = plan(max_context).unwrap();
                assert_eq!(plan.max_context, 262_144);
                assert_eq!(plan.qwen4_rope.unwrap().yarn_factor, 1.0);
            }
            let err = plan(524_288).unwrap_err().to_string();
            assert!(err.contains("coverage 262144"), "{err}");
        }
    }
}

#[test]
fn native_35b_plan_reaches_1m_without_scaling() {
    let model = parse(&qwen4_35b_json());
    for max_context in [0, MAX_POSITIONS] {
        let plan = SM70ExecutionPlan::resolve(&engine_cfg(max_context), &v100s(), &model).unwrap();
        assert_eq!(plan.max_context, MAX_POSITIONS);
        assert_eq!(plan.qwen4_rope.unwrap().yarn_factor, 1.0);
        let json = serde_json::to_string(&plan).unwrap();
        let back: SM70ExecutionPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(back.qwen4_rope, plan.qwen4_rope);
    }
}
