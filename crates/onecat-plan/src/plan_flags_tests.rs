// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Planner tests for `--kv-codec` / `--hicache-gb` on a fixed-layout family.

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::SM70ExecutionPlan;
use crate::{EngineConfig, KvCodecKind, ModelConfig};

const GIB: u64 = 1024 * 1024 * 1024;

fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: Some(31 * GIB),
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
}

fn deepseek_v41_cfg() -> ModelConfig {
    crate::fixtures::deepseek_config().unwrap()
}

fn qwen4_moe_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }
    }))
    .unwrap()
}

fn qwen25_fp16_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": false
    }))
    .unwrap()
}

fn dsv41_plan(cfg: &EngineConfig) -> anyhow::Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve(cfg, &full_mesh_v100s(4), &deepseek_v41_cfg())
}

fn dsv41_pp4_tp4_cfg() -> EngineConfig {
    EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 4).unwrap(),
        ..EngineConfig::default()
    }
}

#[test]
fn dsv41_reports_the_fixed_int8_kv_codec_and_rejects_other_codecs() {
    // The CLI default `fp16` is a no-op here: the plan reports the INT8 layout the rank stores.
    let default_plan = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    assert_eq!(default_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(default_plan.kernels.kv_codec, "int8_per_token_head");
    assert_eq!(
        default_plan.kernels.attention,
        "flash_v100_mla_dcp_int8_sm70"
    );
    let manifest = default_plan.manifest_string();
    let kv_line = manifest
        .lines()
        .find(|l| l.contains("[7] KV Codec"))
        .expect("[7] KV Codec line must be present");
    assert!(
        kv_line.contains("[7] KV Codec   : int8_per_token_head"),
        "got: {kv_line}"
    );
    let plan_json = serde_json::to_value(&default_plan).unwrap();
    assert_eq!(plan_json["kv_codec"], "int8_per_token_head");

    // `--kv-codec int8` matches the fixed layout, so it changes nothing.
    let int8_plan = dsv41_plan(&EngineConfig {
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();
    assert_eq!(int8_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(
        int8_plan.vram.num_kv_blocks,
        default_plan.vram.num_kv_blocks
    );

    // Any other codec used to be accepted and silently ignored.
    for codec in [KvCodecKind::Fp8E4m3, KvCodecKind::Nvfp4Planar] {
        let err = dsv41_plan(&EngineConfig {
            kv_codec: codec,
            ..dsv41_pp4_tp4_cfg()
        })
        .expect_err("a codec the family cannot store must be rejected");
        assert!(
            err.to_string().contains(&format!(
                "deepseek_v41 stores a fixed int8_per_token_head KV cache, so it does not support --kv-codec {}",
                codec.as_str()
            )),
            "got: {err:#}"
        );
    }

    // A family with a selectable codec keeps echoing the request.
    let q4_int8 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_int8.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(q4_int8.kernels.kv_codec, "int8_per_token_head");
}

#[test]
fn dsv41_drops_the_hicache_budget_and_reports_zero() {
    let plain = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    let with_hicache = dsv41_plan(&EngineConfig {
        hicache_cpu_gb: 64.0,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();

    // The family has no host KV offload path, so rank init never allocates an L2 slab.
    assert_eq!(with_hicache.hicache_cpu_gb, 0.0);
    assert_eq!(with_hicache.vram.num_kv_blocks, plain.vram.num_kv_blocks);
    assert_eq!(with_hicache.vram.kv_cache_bytes, plain.vram.kv_cache_bytes);
    assert_eq!(
        with_hicache.vram.activation_workspace_bytes,
        plain.vram.activation_workspace_bytes
    );
    assert_eq!(
        with_hicache.vram.gdn_state_bytes,
        plain.vram.gdn_state_bytes
    );
    assert_eq!(
        serde_json::to_value(&with_hicache).unwrap()["hicache_cpu_gb"],
        0.0
    );

    // A family with a host offload path keeps the requested budget untouched.
    let q4_hicache = SM70ExecutionPlan::resolve(
        &EngineConfig {
            stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
            hicache_cpu_gb: 64.0,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_hicache.hicache_cpu_gb, 64.0);
}

#[test]
fn max_context_error_only_suggests_a_kv_codec_switch_while_fp16() {
    // A fixed INT8 family cannot gain capacity from `--kv-codec int8`.
    let err = dsv41_plan(&EngineConfig {
        max_context: 100_000_000,
        strict_plan: true,
        ..dsv41_pp4_tp4_cfg()
    })
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        err.contains("requested max_context=100000000"),
        "got: {err}"
    );
    assert!(!err.contains("switch --kv-codec int8"), "got: {err}");

    // An FP16 family still gets the hint, and it is real advice: the same request fits once INT8.
    let hw2 = full_mesh_v100s(2);
    let million = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        max_context: 1_048_576,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let fp16_err = SM70ExecutionPlan::resolve(&million, &hw2, &qwen25_fp16_cfg())
        .expect_err("a 1M FP16 context must exceed the hard ceiling")
        .to_string();
    assert!(
        fp16_err.contains("requested max_context=1048576"),
        "got: {fp16_err}"
    );
    assert!(
        fp16_err.contains("switch --kv-codec int8"),
        "got: {fp16_err}"
    );
    assert!(
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                kv_codec: KvCodecKind::Int8PerTokenHead,
                ..million
            },
            &hw2,
            &qwen25_fp16_cfg(),
        )
        .is_ok()
    );

    // A family that already stores INT8 cannot gain from the hint, so it is left out.
    let impossible = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        max_context: 100_000_000,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let int8_err = SM70ExecutionPlan::resolve(
        &EngineConfig {
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..impossible
        },
        &hw2,
        &qwen25_fp16_cfg(),
    )
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        int8_err.contains("requested max_context=100000000"),
        "got: {int8_err}"
    );
    assert!(
        !int8_err.contains("switch --kv-codec int8"),
        "got: {int8_err}"
    );
}

#[test]
fn yarn_parses_original_max_position_embeddings_independently_of_max_context() {
    let flash_next = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 262144,
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    }))
    .unwrap();
    assert!((flash_next.yarn_factor - 4.0).abs() < 1e-9);
    assert_eq!(flash_next.yarn_original_max_position_embeddings, 262_144);
    assert_eq!(flash_next.rotary_dim, 64);

    let rope_scaling = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "max_position_embeddings": 131072,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768
        }
    }))
    .unwrap();
    assert!((rope_scaling.yarn_factor - 4.0).abs() < 1e-9);
    assert_eq!(rope_scaling.yarn_original_max_position_embeddings, 32_768);
}

#[test]
fn muse_glimmer_plan_resolves_nvfp4_and_bf16_defaults() {
    use crate::{CommAccelPolicy, ModelFamily, QuantScheme, SpecAccelPolicy};

    let hw4 = full_mesh_v100s(4);
    let mut nvfp4 = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "quantization_config": {"quant_algo": "MIXED_PRECISION", "producer": "modelopt",
            "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "W4A16_NVFP4"}}},
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 202048,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128
        }
    }))
    .unwrap();
    assert_eq!(nvfp4.family, ModelFamily::MuseGlimmer);
    assert_eq!(nvfp4.quant_scheme, QuantScheme::Nvfp4);
    assert_eq!(
        (nvfp4.unpadded_vocab_size, nvfp4.vocab_size),
        (202048, 202240)
    );
    assert!(nvfp4.attn_output_gate && nvfp4.gemma_rms_norm);
    assert_eq!(crate::capacity::extra_mtp_kv_layers(&nvfp4, 7, 4, None), 10);
    assert_eq!(crate::capacity::extra_mtp_kv_layers(&nvfp4, 0, 4, None), 0);

    nvfp4.has_dflash2 = true;
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw4, &nvfp4).unwrap();
    assert_eq!(plan.dcp_size, 1);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::DirectPushArRmsNorm);
    assert_eq!(plan.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert_eq!(plan.mtp_steps, 7);

    let bad_kv = EngineConfig {
        kv_codec: KvCodecKind::Tq4Nc,
        ..cfg.clone()
    };
    assert!(SM70ExecutionPlan::resolve(&bad_kv, &hw4, &nvfp4).is_err());

    let bf16 = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForCausalLM"],
        "model_type": "muse_glimmer",
        "vocab_size": 202048,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 52,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128
    }))
    .unwrap();
    assert_eq!(bf16.quant_scheme, QuantScheme::Fp16);
    let plan_bf16 = SM70ExecutionPlan::resolve(&cfg, &hw4, &bf16).unwrap();
    assert_eq!(
        plan_bf16.accel.comm.policy,
        CommAccelPolicy::DirectPushArRmsNorm
    );
    assert_eq!(plan_bf16.accel.spec.policy, SpecAccelPolicy::None);
    assert_eq!(plan_bf16.dcp_size, 1);
}
#[test]
fn sm86_tp2_nvlink_plan_and_mixed_sm_rejection() {
    use crate::{CommAccelPolicy, GemmAccelPolicy, QuantScheme};

    let hw2: Vec<DeviceInfo> = (0..2)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 8,
            sm_minor: 6,
            sm_count: 82,
            sm_clock_mhz: 1695,
            mem_clock_mhz: 9751,
            total_vram_bytes: 48 * GIB,
            free_vram_bytes: Some(47 * GIB),
            nvlink_peers_mask: 0b11 & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "NVIDIA GeForce RTX 3090".to_string(),
        })
        .collect();

    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "vocab_size": 248320,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
    }))
    .unwrap();
    assert_eq!(model.quant_scheme, QuantScheme::Fp8Block);

    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        strict_plan: true,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw2, &model).unwrap();
    assert_eq!(plan.sm_version, "SM86");
    assert!(plan.kernels.gemm.contains("sm86"));
    assert_eq!(plan.accel.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::P2pLl1Rtt);

    // Mixed SM70 + SM86 device group must fail strictly.
    let mut mixed = hw2;
    mixed[1].sm_major = 7;
    mixed[1].sm_minor = 0;
    assert!(SM70ExecutionPlan::resolve(&cfg, &mixed, &model).is_err());
}

#[test]
fn sm80_a100_plan_and_mixed_sm_rejection() {
    use crate::{CommAccelPolicy, GemmAccelPolicy, QuantScheme};

    let hw1 = vec![DeviceInfo {
        device_id: 0,
        sm_major: 8,
        sm_minor: 0,
        sm_count: 108,
        sm_clock_mhz: 1410,
        mem_clock_mhz: 1593,
        total_vram_bytes: 80 * GIB,
        free_vram_bytes: Some(79 * GIB),
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "NVIDIA A100-SXM4-80GB".to_string(),
    }];

    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "vocab_size": 248320,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
    }))
    .unwrap();
    assert_eq!(model.quant_scheme, QuantScheme::Fp8Block);

    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(1, 1).unwrap(),
        strict_plan: true,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw1, &model).unwrap();
    assert_eq!(plan.sm_version, "SM80");
    assert!(plan.kernels.gemm.contains("sm80"));
    assert!(plan.kernels.attention.contains("sm80"));
    assert_eq!(plan.accel.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::SingleGpu);

    // Mixed SM80 + SM86 device group must fail strictly.
    let mut hw2 = vec![hw1[0].clone(), hw1[0].clone()];
    hw2[1].device_id = 1;
    hw2[1].sm_minor = 6;
    let cfg_tp2 = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        strict_plan: true,
        ..EngineConfig::default()
    };
    assert!(SM70ExecutionPlan::resolve(&cfg_tp2, &hw2, &model).is_err());
}

#[test]
fn sm75_tp2_nvlink_plan_and_mixed_sm_rejection() {
    use crate::{CommAccelPolicy, GemmAccelPolicy, QuantScheme};

    let hw2: Vec<DeviceInfo> = (0..2)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 5,
            sm_count: 68,
            sm_clock_mhz: 1545,
            mem_clock_mhz: 7000,
            total_vram_bytes: 22 * GIB,
            free_vram_bytes: Some(21 * GIB),
            nvlink_peers_mask: 0b11 & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "NVIDIA GeForce RTX 2080 Ti".to_string(),
        })
        .collect();

    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "vocab_size": 248320,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
    }))
    .unwrap();
    assert_eq!(model.quant_scheme, QuantScheme::Fp8Block);

    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        max_concurrency: 8,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw2, &model).unwrap();
    assert_eq!(plan.sm_version, "SM75");
    assert!(plan.kernels.gemm.contains("sm75"));
    assert!(plan.kernels.attention.contains("sm75"));
    assert_eq!(plan.accel.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::P2pLl1Rtt);

    // Mixed SM75 + SM70 device group must fail strictly.
    let mut mixed = hw2;
    mixed[1].sm_major = 7;
    mixed[1].sm_minor = 0;
    assert!(SM70ExecutionPlan::resolve(&cfg, &mixed, &model).is_err());
}

#[test]
fn sharded_qsa_needs_the_sm70_scorer_on_every_rank() {
    let mut hw = full_mesh_v100s(2);
    let mut model = qwen4_moe_cfg();
    model.qsa_indexer = crate::QsaIndexer::Present {
        rows: 640,
        dim: 128,
    };
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        strict_plan: false,
        max_context: 4096,
        ..EngineConfig::default()
    };
    let plan = |devices: &[DeviceInfo], qsa_index| {
        let policy = crate::SchedulerPolicyConfig {
            qsa_index,
            ..Default::default()
        };
        SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, devices, &model, true, policy)
    };
    use crate::QsaIndexMode::{ReplicatedFp16, ShardedFp16, ShardedInt8};
    plan(&hw, ShardedFp16).unwrap();
    for i in [1, 0] {
        (hw[i].sm_major, hw[i].sm_minor) = (8, 6);
        for mode in [ShardedFp16, ShardedInt8] {
            let err = plan(&hw, mode).unwrap_err();
            assert!(err.to_string().contains("requires SM70"), "{err}");
        }
    }
    plan(&hw, ReplicatedFp16).unwrap();
}

/// With the KV pool itself backed by host RAM, cached text stays in that pool, and what runs out
/// first is the recurrent states that make it usable. The prefix share of the budget is theirs.
#[test]
fn a_host_backed_kv_pool_leaves_its_prefix_share_to_the_states() {
    let q4 = |hicache_cpu_gb: f32| {
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
                hicache_cpu_gb,
                ..EngineConfig::default()
            },
            &full_mesh_v100s(4),
            &qwen4_moe_cfg(),
        )
        .unwrap()
    };
    let plan = q4(120.0);
    assert!(plan.host_kv.active_sparse_enabled());
    let share = plan.host_kv.prefix_hicache_bytes_per_rank;
    assert_eq!(share * 4, 30 * GIB, "a quarter of the budget");
    assert_eq!(plan.host_text_bytes_per_rank(true), 0);
    // The runner measures again and may keep the pool on the GPU: evicted text then needs its
    // copies, and has the share the pool would have taken.
    assert_eq!(plan.host_text_bytes_per_rank(false) * 4, 90 * GIB);
    let state = &plan.prefix_state;
    assert!(state.l2_host_bytes_per_rank <= share);
    assert!(state.l2_host_bytes_per_rank + state.host_bytes_per_slot > share);

    // A budget too small to back the pool keeps both kinds of entries in the prefix share.
    // Startup can shrink the explicit budget after the model was planned.
    let mut clamped = plan.clone();
    for available in [40 * GIB, 4 * GIB] {
        clamped
            .clamp_host_kv_to_available_ram(&qwen4_moe_cfg(), std::path::Path::new(""), available)
            .unwrap();
        let expected = q4(clamped.hicache_cpu_gb);
        if clamped.hicache_cpu_gb > 0.0 {
            assert_eq!(
                clamped.prefix_state.l2_host_slots,
                expected.prefix_state.l2_host_slots
            );
            assert_eq!(
                clamped.prefix_state.l2_host_bytes_per_rank,
                expected.prefix_state.l2_host_bytes_per_rank
            );
        } else {
            assert_eq!(clamped.prefix_state.l2_host_bytes_per_rank, 0);
            assert_eq!(clamped.prefix_state.l2_host_slots, 0);
        }
    }
    // A budget too small to back the pool pays for both kinds of entries: what the states do not
    // take is for text.
    let small = q4(2.0);
    assert!(!small.host_kv.active_sparse_enabled());
    assert_eq!(
        small.host_text_bytes_per_rank(false) + small.prefix_state.l2_host_bytes_per_rank,
        small.host_kv.prefix_hicache_bytes_per_rank
    );
    assert!(
        small.prefix_state.l2_host_bytes_per_rank * 2
            <= small.host_kv.prefix_hicache_bytes_per_rank
    );
}

#[test]
fn replicated_kv_does_not_multiply_private_state_when_clamped() {
    const GIB: u64 = 1 << 30;
    let model = qwen4_moe_cfg();
    let mut plan = SM70ExecutionPlan::resolve_with_dcp(
        &EngineConfig {
            stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
            hicache_cpu_gb: 120.0,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &model,
        false,
    )
    .unwrap();
    plan.clamp_host_kv_to_available_ram(&model, std::path::Path::new(""), 6 * GIB)
        .unwrap();
    assert_eq!(plan.host_kv.total_host_ram_bytes, 2 * GIB);
    assert_eq!(plan.host_kv.kv_replica_group_size, 2);
    let state = &plan.prefix_state;
    assert_eq!(
        state.l2_host_slots,
        (GIB / 4 / state.host_bytes_per_slot) as usize
    );
}

#[test]
fn rejects_duplicate_devices_within_a_tp_group() {
    let hw = full_mesh_v100s(2);
    let model = qwen25_fp16_cfg();
    let mut cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        max_context: 4096,
        devices: vec![1, 0],
        ..EngineConfig::default()
    };
    SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap();
    cfg.devices = vec![0, 0];
    let err = SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap_err();
    assert!(err.to_string().contains("duplicate GPU device 0"));
}

#[test]
fn pipeline_stages_can_reuse_local_device_ids() {
    let mut cfg = dsv41_pp4_tp4_cfg();
    cfg.devices = [0, 1, 2, 3].repeat(4);
    dsv41_plan(&cfg).unwrap();
    cfg.devices[7] = 0;
    let err = dsv41_plan(&cfg).unwrap_err();
    assert!(err.to_string().contains("duplicate GPU device 0"));
}

#[test]
fn a_card_whose_free_vram_was_not_measured_is_refused() {
    let mut cards = full_mesh_v100s(4);
    cards[2].free_vram_bytes = None;
    let config = EngineConfig {
        devices: vec![0, 1, 2, 3],
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        ..EngineConfig::default()
    };
    let err = SM70ExecutionPlan::resolve(&config, &cards, &deepseek_v41_cfg())
        .unwrap_err()
        .to_string();
    assert!(err.contains("free VRAM of GPU 2 was not measured"), "{err}");
}

#[test]
fn k8v4_is_rejected_for_unsupported_families_and_bad_head_dims() {
    let hw = full_mesh_v100s(2);
    let k8v4_cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        max_context: 4096,
        kv_codec: KvCodecKind::K8V4,
        ..EngineConfig::default()
    };

    // Qwen35Dense (covers Llama/Qwen2/Qwen3.5 dense): must fail-fast.
    let err = SM70ExecutionPlan::resolve(&k8v4_cfg, &hw, &qwen25_fp16_cfg())
        .unwrap_err()
        .to_string();
    assert!(err.contains("muse_glimmer"), "unexpected err: {err}");

    // Gemma4: must fail-fast.
    let gemma4 = ModelConfig::from_json_value(&json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "vocab_size": 262144, "hidden_size": 3072, "intermediate_size": 12288,
            "num_hidden_layers": 30, "num_attention_heads": 16,
            "num_key_value_heads": 8, "head_dim": 256, "global_head_dim": 512
        }
    }))
    .unwrap();
    let err = SM70ExecutionPlan::resolve(&k8v4_cfg, &hw, &gemma4)
        .unwrap_err()
        .to_string();
    assert!(err.contains("muse_glimmer"), "unexpected err: {err}");

    // Inkling2: must fail-fast (swa_ring_ops assumes symmetric planes).
    let inkling2 = ModelConfig::from_json_value(&json!({
        "architectures": ["Inkling2ForCausalLM"],
        "model_type": "inkling2",
        "vocab_size": 131072, "hidden_size": 4096, "intermediate_size": 14336,
        "num_hidden_layers": 32, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128
    }))
    .unwrap();
    let err = SM70ExecutionPlan::resolve(&k8v4_cfg, &hw, &inkling2)
        .unwrap_err()
        .to_string();
    assert!(err.contains("muse_glimmer"), "unexpected err: {err}");

    // MuseGlimmer with head_dim % 64 != 0: must fail-fast instead of silently truncating.
    let bad_dim_glimmer = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "vocab_size": 262144, "hidden_size": 3072, "intermediate_size": 8192,
            "num_hidden_layers": 16, "num_attention_heads": 32,
            "num_key_value_heads": 2, "head_dim": 96
        }
    }))
    .unwrap();
    let err = SM70ExecutionPlan::resolve(&k8v4_cfg, &hw, &bad_dim_glimmer)
        .unwrap_err()
        .to_string();
    assert!(err.contains("head_dim % 64 == 0"), "unexpected err: {err}");

    // MuseGlimmer with head_dim = 128: accepted.
    let good_glimmer = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "vocab_size": 262144, "hidden_size": 5120, "intermediate_size": 16384,
            "num_hidden_layers": 16, "num_attention_heads": 32,
            "num_key_value_heads": 2, "head_dim": 128
        }
    }))
    .unwrap();
    let plan = SM70ExecutionPlan::resolve(&k8v4_cfg, &hw, &good_glimmer).unwrap();
    assert_eq!(plan.kv_codec, KvCodecKind::K8V4);
}
