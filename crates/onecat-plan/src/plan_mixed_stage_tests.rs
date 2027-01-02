// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Plans of pipelines whose stages have different tensor-parallel widths.

use crate::plan::{resolve_on_volta, resolve_on_volta_with};
use serde_json::json;

use super::*;
use crate::model_config::ModelConfig;
use crate::scheduler_config::PdRole;

const GIB: u64 = 1024 * 1024 * 1024;

/// The cards of a 1,2,2 run in stage order: card 1 alone, cards 3 and 4, cards 0 and 2.
const DEVICE_ORDER: [i32; 5] = [1, 3, 4, 0, 2];

fn v100(id: i32, nvlink_peers_mask: u32) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: Some(31 * GIB),
        nvlink_peers_mask,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

/// `n` fully NVLink-meshed 32 GiB cards.
fn cards(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| v100(id, all_bits & !(1u32 << id)))
        .collect()
}

fn mixed_config(widths: &str, devices: Vec<i32>) -> EngineConfig {
    EngineConfig {
        stage_layout: StageLayout::parse(widths).unwrap(),
        devices,
        max_concurrency: 4,
        max_context: 8192,
        mtp_steps: 0,
        strict_plan: false,
        ..EngineConfig::default()
    }
}

/// DeepSeek-V4.1 (the family with pipeline parallelism) cut down to 32 experts, so that one
/// stage of a third of its layers fits a single card.
fn small_deepseek(num_attention_heads: usize) -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "intermediate_size": 12288,
        "num_hidden_layers": 40, "num_attention_heads": num_attention_heads,
        "num_key_value_heads": 64, "head_dim": 192, "n_routed_experts": 32,
        "num_experts_per_tok": 8, "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

/// Plans without decode context parallelism, whose size follows the stage width (see
/// `one_dcp_size_has_to_serve_every_stage`).
fn plan_without_dcp(config: &EngineConfig, model: &ModelConfig) -> Result<SM70ExecutionPlan> {
    resolve_on_volta_with(config, &cards(5), model, false, Default::default())
}

#[test]
fn stages_of_different_widths_take_their_cards_from_the_device_list_in_order() {
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    assert_eq!(config.world_size(), 5);
    assert_eq!(config.pp_size(), 3);
    for (stage, expected) in [(0, vec![1]), (1, vec![3, 4]), (2, vec![0, 2])] {
        let own = config.for_stage(stage).unwrap();
        assert_eq!(own.stage_devices(), expected);
        assert_eq!(own.tp_size(), expected.len());
    }
}

#[test]
fn a_card_twice_in_one_stage_of_a_mixed_layout_is_refused() {
    let model = small_deepseek(64);
    // Stage 0 has one card, so groups of its width would never hold the repeated card twice.
    let twice = mixed_config("1,2,2", vec![1, 3, 3, 0, 2]);
    let error = plan_without_dcp(&twice, &model).unwrap_err().to_string();
    assert!(error.contains("duplicate GPU device 3"), "{error}");
}

#[test]
fn a_mixed_layout_resolves_to_a_plan_that_reports_every_stage_width() {
    let model = small_deepseek(64);
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let plan = plan_without_dcp(&config, &model).unwrap();
    assert_eq!(plan.stage_layout.widths(), [1, 2, 2]);
    assert_eq!(plan.pp_size(), 3);
    assert_eq!(plan.tp_size(), 1, "stage 0 plans its own width");
    assert!(plan.manifest_string().contains("TP=1,2,2 PP=3"));
    let stage1 = plan_without_dcp(&config.for_stage(1).unwrap(), &model).unwrap();
    assert_eq!(stage1.tp_size(), 2);
    assert_eq!(stage1.stage_layout.widths(), plan.stage_layout.widths());
}

#[test]
fn a_stage_plans_with_the_memory_of_its_own_cards_only() {
    let model = small_deepseek(64);
    let mut config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let plan = |config: &EngineConfig, cards: &[DeviceInfo]| {
        SM70ExecutionPlan::resolve_with_dcp(config, cards, &model, false)
    };
    let expected = plan(&config, &cards(5)).unwrap().vram.num_kv_blocks;
    // Stage 0 runs on card 1. The other stages are smaller, busy or not measured at all.
    let mut hw = cards(5);
    for card in hw.iter_mut().filter(|card| card.device_id != 1) {
        card.free_vram_bytes = None;
        card.total_vram_bytes = 1;
    }
    assert_eq!(plan(&config, &hw).unwrap().vram.num_kv_blocks, expected);
    config = config.for_stage(1).unwrap();
    let error = plan(&config, &hw).unwrap_err().to_string();
    assert!(error.contains("was not measured"), "{error}");
}

#[test]
fn every_stage_is_priced_with_its_own_width() {
    let model = small_deepseek(64);
    let mixed = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let weights = |config: &EngineConfig, stage: usize| {
        let plan = plan_without_dcp(&config.for_stage(stage).unwrap(), &model).unwrap();
        plan.vram.estimated_weights_bytes
    };
    // The two-card stages hold their share of the vocabulary and the drafter on two cards.
    assert!(weights(&mixed, 1) <= weights(&mixed, 0));
    assert_eq!(weights(&mixed, 1), weights(&mixed, 2));
    // The layer split follows the number of stages only, so the one-card stage holds as much as a
    // stage of a pipeline of single cards, whatever the widths of the other stages are.
    let single = mixed_config("1,1,1", vec![1, 3, 0]);
    assert_eq!(weights(&mixed, 0), weights(&single, 0));
    // The KV heads of a two-card stage are split over its cards.
    let block = |stage: usize| {
        let plan = plan_without_dcp(&mixed.for_stage(stage).unwrap(), &model).unwrap();
        plan.vram.kv_block_bytes
    };
    assert!(block(1) <= block(0));
}

#[test]
fn a_card_list_that_is_neither_the_own_stage_nor_all_stages_is_refused() {
    let model = small_deepseek(64);
    // Three cards: neither the one card of stage 0 nor the five of the whole pipeline.
    let err = plan_without_dcp(&mixed_config("1,2,2", vec![0, 1, 2]), &model)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("count 3 != local tp_size (1) or world_size (5)"),
        "{err}"
    );
    // One card is the own stage of stage 0, but not of stage 1, which is two cards wide.
    let stage1 = mixed_config("1,2,2", vec![0]).for_stage(1).unwrap();
    let err = plan_without_dcp(&stage1, &model).unwrap_err().to_string();
    assert!(
        err.contains("count 1 != local tp_size (2) or world_size (5)"),
        "{err}"
    );
}

#[test]
fn every_wide_stage_needs_its_own_nvlink_mesh() {
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let mut hw = cards(5);
    // The one-card stage needs no link at all.
    hw[1].nvlink_peers_mask = 0;
    assert!(config.nvlink_full_mesh(&hw));
    // Stage 2 runs on cards 0 and 2; without a link between them its group is not meshed.
    hw[0].nvlink_peers_mask &= !(1 << 2);
    hw[2].nvlink_peers_mask &= !1;
    assert!(!config.nvlink_full_mesh(&hw));
}

#[test]
fn a_uniform_layout_prints_the_width_once() {
    let model = small_deepseek(64);
    let config = EngineConfig {
        stage_layout: StageLayout::uniform(1, 4).unwrap(),
        ..mixed_config("1", (0..4).collect())
    };
    let plan = plan_without_dcp(&config, &model).unwrap();
    assert!(plan.manifest_string().contains("TP=1 PP=4"));
}

#[test]
fn heads_that_a_stage_width_does_not_divide_name_the_stage() {
    // Six attention heads split over two cards, not over four.
    let model = small_deepseek(6);
    let err = plan_without_dcp(&mixed_config("1,4", vec![0, 1, 2, 3, 4]), &model)
        .unwrap_err()
        .to_string();
    assert!(err.contains("pipeline stage 1 (TP4)"), "{err}");
    assert!(err.contains("num_attention_heads (6)"), "{err}");
    // The same model plans when every stage width divides the heads.
    plan_without_dcp(&mixed_config("1,2,2", DEVICE_ORDER.to_vec()), &model).unwrap();
}

#[test]
fn one_dcp_size_has_to_serve_every_stage() {
    let model = small_deepseek(64);
    // DeepSeek follows the stage width with its decode context parallelism: TP1 needs 1, TP2 2.
    let err = resolve_on_volta(
        &mixed_config("1,2,2", DEVICE_ORDER.to_vec()),
        &cards(5),
        &model,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("pipeline stage 1 (TP2)") && err.contains("DCP"),
        "{err}"
    );
    // Widths that resolve to the same DCP size plan with it: TP4 and TP8 both use DCP 4.
    let plan =
        resolve_on_volta(&mixed_config("4,8", (0..12).collect()), &cards(12), &model).unwrap();
    assert_eq!(plan.dcp_size, 4);
}

#[test]
fn disaggregated_prefill_decode_needs_equal_stage_widths() {
    let model = small_deepseek(64);
    let scheduler = SchedulerPolicyConfig {
        pd_role: PdRole::Prefill,
        ..SchedulerPolicyConfig::default()
    };
    let err = resolve_on_volta_with(
        &mixed_config("1,2,2", DEVICE_ORDER.to_vec()),
        &cards(5),
        &model,
        false,
        scheduler,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("equal width") && err.contains("TP=1,2,2"),
        "{err}"
    );
}

#[test]
fn a_stage_outside_the_layout_cannot_become_a_config() {
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let err = config.for_stage(3).unwrap_err().to_string();
    assert!(
        err.contains("pipeline stage 3") && err.contains("1,2,2"),
        "{err}"
    );
}
