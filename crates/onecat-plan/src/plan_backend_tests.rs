// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// `SM70ExecutionPlan::resolve_for_backend`: every selected GPU must belong to the
// architecture of the loaded backend library (`onecat_query_backend_info`).

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::tests::{full_mesh_v100s, inkling2_cfg};
use super::*;
use crate::backend::ArchBackend;

const GIB: u64 = 1024 * 1024 * 1024;

/// Plan for V100 fixtures on the sm_70 backend library, whatever library is linked.
pub(crate) fn resolve_on_volta(
    config: &EngineConfig,
    hw_infos: &[DeviceInfo],
    model_cfg: &ModelConfig,
) -> Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, config, hw_infos, model_cfg)
}

/// Like [`resolve_on_volta`], with an explicit DCP choice and scheduler policy.
pub(crate) fn resolve_on_volta_with(
    config: &EngineConfig,
    hw_infos: &[DeviceInfo],
    model_cfg: &ModelConfig,
    enable_dcp: bool,
    scheduler: SchedulerPolicyConfig,
) -> Result<SM70ExecutionPlan> {
    let volta = ArchBackend::Sm70.backend_info();
    SM70ExecutionPlan::resolve_for_backend(
        config, hw_infos, model_cfg, enable_dcp, scheduler, &volta,
    )
}

fn resolve_on(
    cfg: &EngineConfig,
    hw: &[DeviceInfo],
    model: &ModelConfig,
    arch: ArchBackend,
) -> Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve_for_arch_with_dcp(arch, cfg, hw, model, true)
}

#[test]
fn strict_plan_requires_the_gpus_to_match_the_linked_backend_library() {
    let model = inkling2_cfg();
    let mut cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        ..EngineConfig::default()
    };
    let v100s = full_mesh_v100s(2);
    let mut turing = full_mesh_v100s(2);
    for card in &mut turing {
        card.sm_minor = 5;
        card.name = "Quadro RTX 8000".to_string();
    }

    // Each architecture plans with its own library.
    assert!(resolve_on(&cfg, &v100s, &model, ArchBackend::Sm70).is_ok());
    assert!(resolve_on(&cfg, &turing, &model, ArchBackend::Sm75).is_ok());

    // The other way round is refused, naming the library the cards need.
    let err = resolve_on(&cfg, &turing, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("SM75") && err.contains("lib1cat_sm75.so"),
        "{err}"
    );
    assert!(err.contains("process's own stage"), "{err}");
    let err = resolve_on(&cfg, &v100s, &model, ArchBackend::Sm75)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("SM70") && err.contains("lib1cat_sm70.so"),
        "{err}"
    );

    // An architecture without a library is refused as well, and strict_plan=false only warns.
    let mut ampere = full_mesh_v100s(2);
    ampere[1].sm_major = 8;
    ampere[1].sm_minor = 0;
    let err = resolve_on(&cfg, &ampere, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(err.contains("lib1cat_sm80.so"), "{err}");
    cfg.strict_plan = false;
    assert!(resolve_on(&cfg, &turing, &model, ArchBackend::Sm70).is_ok());
}

/// TP4 PP2 on eight cards, the first stage on four V100 and the second on four Turing cards. Every
/// stage is its own process with the library of its own architecture, so each one is checked against
/// the cards of its own stage only, even though `--devices` lists all eight.
#[test]
fn a_pipeline_stage_is_checked_against_the_cards_of_its_own_stage() {
    let model = crate::fixtures::deepseek_config().unwrap();
    let mut cards = full_mesh_v100s(8);
    for card in &mut cards[4..] {
        card.sm_minor = 5;
        card.name = "Quadro RTX 8000".to_string();
    }
    let stage = |pp_stage: usize| EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 2)
            .unwrap()
            .at_stage(pp_stage)
            .unwrap(),
        mtp_steps: 0,
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        devices: (0..8).collect(),
        ..EngineConfig::default()
    };

    assert!(resolve_on(&stage(0), &cards, &model, ArchBackend::Sm70).is_ok());
    assert!(resolve_on(&stage(1), &cards, &model, ArchBackend::Sm75).is_ok());

    // A stage whose own cards the library does not serve is still refused, naming the card.
    let err = resolve_on(&stage(1), &cards, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("Quadro RTX 8000") && err.contains("lib1cat_sm75.so"),
        "{err}"
    );
    let err = resolve_on(&stage(0), &cards, &model, ArchBackend::Sm75)
        .unwrap_err()
        .to_string();
    assert!(err.contains("lib1cat_sm70.so"), "{err}");

    // The cards of the other stages are still held to the clock and ECC checks of the plan.
    let mut ecc = cards.clone();
    ecc[6].ecc_uncorrected = 3;
    let err = resolve_on(&stage(0), &ecc, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(err.contains("uncorrected ECC"), "{err}");

    // A process that lists only its own stage's cards behaves as before.
    let own_list = EngineConfig {
        devices: (4..8).collect(),
        ..stage(1)
    };
    let err = resolve_on(&own_list, &cards, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(err.contains("lib1cat_sm75.so"), "{err}");
}

/// Every architecture with a library plans strictly on its own cards, one device group each.
#[test]
fn every_architecture_with_a_library_plans_on_its_own_cards() {
    let model = inkling2_cfg();
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        ..EngineConfig::default()
    };
    for arch in [
        ArchBackend::Sm70,
        ArchBackend::Sm75,
        ArchBackend::Sm80,
        ArchBackend::Sm86,
    ] {
        let mut cards = full_mesh_v100s(2);
        for card in &mut cards {
            card.sm_major = arch.min_sm() as i32 / 10;
            card.sm_minor = arch.min_sm() as i32 % 10;
        }
        let plan = resolve_on(&cfg, &cards, &model, arch).unwrap();
        assert_eq!(plan.sm_version, format!("SM{}", arch.min_sm()));
    }
}

/// A process of a mixed pipeline that lists the cards of all stages picks its kernels and names
/// its GPU after the cards of its own stage, like a process that lists only those.
#[test]
fn a_stage_of_a_mixed_pipeline_plans_like_its_own_cards() {
    let model = crate::fixtures::deepseek_config().unwrap();
    let mut cards = full_mesh_v100s(8);
    for card in &mut cards[4..] {
        card.sm_minor = 5;
        card.name = "Quadro RTX 8000".to_string();
    }
    let second_stage = |devices: std::ops::Range<i32>| EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 2)
            .unwrap()
            .at_stage(1)
            .unwrap(),
        mtp_steps: 0,
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        devices: devices.collect(),
        ..EngineConfig::default()
    };
    let all = resolve_on(&second_stage(0..8), &cards, &model, ArchBackend::Sm75).unwrap();
    let own = resolve_on(&second_stage(4..8), &cards, &model, ArchBackend::Sm75).unwrap();
    assert_eq!(all.sm_version, "SM75");
    assert_eq!(all.gpu_name, "Quadro RTX 8000");
    assert_eq!(
        serde_json::to_value(&all.kernels).unwrap(),
        serde_json::to_value(&own.kernels).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&all.accel).unwrap(),
        serde_json::to_value(&own.accel).unwrap()
    );
}

/// The check of the engine and the stage worker after planning (it does not depend on
/// `strict_plan`): three V100 stages and two Turing stages in one `--devices` list, as on the
/// development host. Each stage passes with the library of its own card and is refused with the
/// other one.
#[test]
fn the_engine_check_holds_a_stage_to_its_own_cards_only() {
    use crate::backend::ensure_backend_serves_stage;

    let mut cards = full_mesh_v100s(5);
    for card in &mut cards[3..] {
        card.sm_minor = 5;
        card.name = "Quadro RTX 8000".to_string();
    }
    let stage = |pp_stage: usize| EngineConfig {
        stage_layout: crate::StageLayout::uniform(1, 5)
            .unwrap()
            .at_stage(pp_stage)
            .unwrap(),
        devices: (0..5).collect(),
        ..EngineConfig::default()
    };
    let volta = ArchBackend::Sm70.backend_info();
    let turing = ArchBackend::Sm75.backend_info();

    for pp_stage in 0..3 {
        assert!(ensure_backend_serves_stage(&volta, &stage(pp_stage), &cards).is_ok());
        let err = ensure_backend_serves_stage(&turing, &stage(pp_stage), &cards)
            .unwrap_err()
            .to_string();
        assert!(err.contains("lib1cat_sm70.so"), "{err}");
    }
    for pp_stage in 3..5 {
        assert!(ensure_backend_serves_stage(&turing, &stage(pp_stage), &cards).is_ok());
        let err = ensure_backend_serves_stage(&volta, &stage(pp_stage), &cards)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!("GPU {pp_stage} ")) && err.contains("lib1cat_sm75.so"),
            "{err}"
        );
    }

    // Without pipeline stages every listed card belongs to the process.
    let all_in_one = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        devices: (0..4).collect(),
        ..EngineConfig::default()
    };
    let err = ensure_backend_serves_stage(&volta, &all_in_one, &cards)
        .unwrap_err()
        .to_string();
    assert!(err.contains("GPU 3 "), "{err}");
}

#[test]
fn a_non_cuda_backend_plans_its_own_devices() {
    let model = inkling2_cfg();
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        ..EngineConfig::default()
    };
    let mut gaudi = full_mesh_v100s(2);
    for card in &mut gaudi {
        card.sm_major = 0;
        card.sm_minor = 0;
        card.name = "HL-225".to_string();
    }
    let plan = resolve_on(&cfg, &gaudi, &model, ArchBackend::Gaudi2).unwrap();
    assert_eq!(plan.sm_version, "compiled");
    // A backend without an SM range holds no card to one, whatever the card reports.
    let gaudi_backend = ArchBackend::Gaudi2.backend_info();
    assert_eq!(
        crate::backend_mismatch(&gaudi_backend, &full_mesh_v100s(1)[0]),
        None
    );
    // A CUDA library does not serve them.
    assert!(resolve_on(&cfg, &gaudi, &model, ArchBackend::Sm70).is_err());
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
    let plan =
        SM70ExecutionPlan::resolve_for_arch(crate::ArchBackend::Sm86, &cfg, &hw2, &model).unwrap();
    assert_eq!(plan.sm_version, "SM86");
    assert!(plan.kernels.gemm.contains("sm86"));
    assert_eq!(plan.accel.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::P2pLl1Rtt);

    // Mixed SM70 + SM86 device group must fail strictly.
    let mut mixed = hw2;
    mixed[1].sm_major = 7;
    mixed[1].sm_minor = 0;
    assert!(
        SM70ExecutionPlan::resolve_for_arch(crate::ArchBackend::Sm86, &cfg, &mixed, &model)
            .is_err()
    );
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
    let plan =
        SM70ExecutionPlan::resolve_for_arch(crate::ArchBackend::Sm80, &cfg, &hw1, &model).unwrap();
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
    assert!(
        SM70ExecutionPlan::resolve_for_arch(crate::ArchBackend::Sm80, &cfg_tp2, &hw2, &model)
            .is_err()
    );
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
    let plan =
        SM70ExecutionPlan::resolve_for_arch(crate::ArchBackend::Sm75, &cfg, &hw2, &model).unwrap();
    assert_eq!(plan.sm_version, "SM75");
    assert!(plan.kernels.gemm.contains("sm75"));
    assert!(plan.kernels.attention.contains("sm75"));
    assert_eq!(plan.accel.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::P2pLl1Rtt);

    // Mixed SM75 + SM70 device group must fail strictly.
    let mut mixed = hw2;
    mixed[1].sm_major = 7;
    mixed[1].sm_minor = 0;
    assert!(
        SM70ExecutionPlan::resolve_for_arch(crate::ArchBackend::Sm75, &cfg, &mixed, &model)
            .is_err()
    );
}
