// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Unit tests for exact Qwen4/Flash-Next VRAM budgeting, VRAM-aware default
// concurrency (`RSI-0094`), explicit override preservation, and actionable capacity warnings.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use serde_json::json;

use crate::QsaIndexMode;
use crate::{
    DEFAULT_AUTO_MAX_CONCURRENCY, EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan,
    format_tight_capacity_warning,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn v100_ecc_on_32gb(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    // Exact ECC-ON 32GB V100 physical VRAM (31.73 GiB).
    let total = 34_069_626_880u64;
    let free = 33_600_000_000u64;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: total,
            free_vram_bytes: Some(free),
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
}

fn v100_16gb(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 16 * GIB,
            free_vram_bytes: Some(15 * GIB + 512 * MIB),
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-16GB".to_string(),
        })
        .collect()
}

fn write_fake_onecw(pack_dir: &Path, arena_bytes: u64, tensors: &[(&str, &str, &str)]) {
    fs::create_dir_all(pack_dir).unwrap();
    let tensor_json: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, layout)| {
            json!({
                "name": name,
                "offset": 0,
                "nbytes": 256,
                "dtype": dtype,
                "layout": layout,
                "shape": [1]
            })
        })
        .collect();
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw_v1",
        "model_arch": "qwen4_moe",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": arena_bytes,
        "data_bytes": 0,
        "tensors": tensor_json
    }))
    .unwrap();
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
    hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
    let mut buf = Vec::with_capacity(data_off as usize);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    fs::write(pack_dir.join("rank0.1cw"), buf).unwrap();
}

fn flash_next_model_cfg() -> ModelConfig {
    let mut layer_types = Vec::with_capacity(48);
    for i in 0..48 {
        layer_types.push(if (i + 1) % 4 == 0 {
            "qsa_attention"
        } else {
            "linear_attention"
        });
    }
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap()
}

fn qwen25_7b_awq_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "max_position_embeddings": 32768
    }))
    .unwrap()
}

fn qwen4_35b_cfg(nvfp4: bool) -> ModelConfig {
    let qc = if nvfp4 {
        json!({"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"})
    } else {
        json!({"quant_method": "fp8", "weight_block_size": [128, 128]})
    };
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": qc,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap()
}

fn qwen35_27b_nvfp4_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap()
}

#[test]
fn rsi_0094_flash_next_auto_concurrency_matches_exact_arena_and_preserves_overrides() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_rsi0094_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    // Exact Flash-Next rank0 arena size on 4x V100-32GB (`23,821,057,280 B = 22,717.5 MiB`).
    let arena_bytes = 23_821_057_280u64;
    write_fake_onecw(
        &tmp,
        arena_bytes,
        &[
            ("hyper_connection_mixer.hc_norm.weight", "fp16", "row_major"),
            (
                "layers.3.self_attn.indexer.index_qk_proj.weight",
                "fp16",
                "row_major",
            ),
            ("mtp.fc_embedding.weight", "fp16", "row_major"),
            ("mtp.layers.0.self_attn.q_proj.weight", "fp16", "row_major"),
        ],
    );

    let hw = v100_ecc_on_32gb(4);
    let model = flash_next_model_cfg();

    // 1. Default auto (`max_concurrency = 0`): resolves to 32 on V100-80SM (no 16-SM lane -> ~358K KV).
    let auto_cfg = EngineConfig {
        pack_dir: tmp.clone(),
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context: 0,
        max_concurrency: 0,
        kv_codec: KvCodecKind::Fp16,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let auto_plan = SM70ExecutionPlan::resolve(&auto_cfg, &hw, &model).unwrap();
    assert_eq!(auto_plan.max_concurrency, 32);
    assert_eq!(auto_plan.kv_codec, KvCodecKind::Fp16);
    assert_eq!(auto_plan.max_context, 262_144);
    assert_eq!(auto_plan.vram.estimated_weights_bytes, arena_bytes);
    assert!(!auto_plan.prefill_lane.enabled);
    assert!(
        (345_000..=370_000).contains(&auto_plan.vram.kv_capacity_tokens),
        "expected tight pre-load KV match around ~358K, got {}",
        auto_plan.vram.kv_capacity_tokens
    );

    // 2. Explicit `--max-concurrency 4`: ~600K without the lane (4x V100-32GB measured 405,344 with it).
    let c4_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            max_concurrency: 4,
            ..auto_cfg.clone()
        },
        &hw,
        &model,
    )
    .unwrap();
    assert_eq!(c4_plan.max_concurrency, 4);
    assert_eq!(c4_plan.max_context, 262_144);
    assert_eq!(c4_plan.kv_codec, KvCodecKind::Fp16);
    assert!(
        (590_000..=610_000).contains(&c4_plan.vram.kv_capacity_tokens),
        "expected C=4 KV close to 600K, got {}",
        c4_plan.vram.kv_capacity_tokens
    );

    // 3. Explicit `--max-concurrency 64`: MUST be respected verbatim and never silently change KV.
    //    Because true pre-lane free VRAM is ~2.04 GiB, Mini-PD cleanly disables instead of
    //    starving KV down to 100K/0 prefix slots!
    let c64_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            max_concurrency: 64,
            ..auto_cfg.clone()
        },
        &hw,
        &model,
    )
    .unwrap();
    assert_eq!(c64_plan.max_concurrency, 64);
    assert_eq!(c64_plan.kv_codec, KvCodecKind::Fp16);
    assert!(!c64_plan.prefill_lane.enabled);
    assert_eq!(c64_plan.max_context, 262_144);
    assert!(c64_plan.vram.kv_capacity_tokens >= 262_144);

    // 4. Raw pre-pack (no rank0.1cw): analytic estimate still auto-sizes cleanly to <= 32.
    let raw_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            pack_dir: Default::default(),
            ..auto_cfg
        },
        &hw,
        &model,
    )
    .unwrap();
    assert!(
        (8..=32).contains(&raw_plan.max_concurrency),
        "expected raw Flash-Next auto concurrency in 8..=32, got {}",
        raw_plan.max_concurrency
    );
    assert_eq!(raw_plan.max_context, 262_144);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn rsi_0094_non_regression_7b_27b_35b_keep_default_64_concurrency() {
    let hw32_4 = v100_ecc_on_32gb(4);
    let hw32_2 = v100_ecc_on_32gb(2);
    let hw16_4 = v100_16gb(4);

    let auto_tp4 = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context: 0,
        max_concurrency: 0,
        kv_codec: KvCodecKind::Fp16,
        ..EngineConfig::default()
    };

    // 7B AWQ TP4 and TP2 stay at 64.
    let p_7b_tp4 = SM70ExecutionPlan::resolve(&auto_tp4, &hw32_4, &qwen25_7b_awq_cfg()).unwrap();
    assert_eq!(p_7b_tp4.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_7b_tp4.max_context, 32_768);
    let p_7b_tp2 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
            ..auto_tp4.clone()
        },
        &hw32_2,
        &qwen25_7b_awq_cfg(),
    )
    .unwrap();
    assert_eq!(p_7b_tp2.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);

    // 27B NVFP4 TP4 & TP2 on 32GB stay at 64 with full 262,144 context.
    let p_27b_tp4 =
        SM70ExecutionPlan::resolve(&auto_tp4, &hw32_4, &qwen35_27b_nvfp4_cfg()).unwrap();
    assert_eq!(p_27b_tp4.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_27b_tp4.max_context, 262_144);
    let p_27b_tp2 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
            ..auto_tp4.clone()
        },
        &hw32_2,
        &qwen35_27b_nvfp4_cfg(),
    )
    .unwrap();
    assert_eq!(p_27b_tp2.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_27b_tp2.max_context, 262_144);

    // 35B FP8 on 4x32GB and 35B NVFP4 on 4x16GB stay at 64 with full 262,144 context.
    let p_35b_fp8 = SM70ExecutionPlan::resolve(&auto_tp4, &hw32_4, &qwen4_35b_cfg(false)).unwrap();
    assert_eq!(p_35b_fp8.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_35b_fp8.max_context, 262_144);
    let p_35b_nv16 = SM70ExecutionPlan::resolve(&auto_tp4, &hw16_4, &qwen4_35b_cfg(true)).unwrap();
    assert_eq!(p_35b_nv16.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_35b_nv16.max_context, 262_144);
}

#[test]
fn tight_capacity_warnings_report_actionable_fixes_only_when_constrained() {
    // Healthy default: no warning.
    assert!(
        format_tight_capacity_warning(
            true,
            true,
            false,
            16,
            0,
            262_144,
            262_144,
            18,
            KvCodecKind::Fp16
        )
        .is_none()
    );
    // Zero prefix GDN slots: concrete fix commands included.
    let w0 = format_tight_capacity_warning(
        true,
        true,
        true,
        64,
        0,
        262_144,
        100_608,
        0,
        KvCodecKind::Fp16,
    )
    .unwrap();
    assert!(w0.contains("0 GDN prefix snapshot slots"));
    assert!(w0.contains("--max-concurrency 16"));
    assert!(w0.contains("--kv-codec int8"));

    // Context clamped below native: concrete fix commands included.
    let wc = format_tight_capacity_warning(
        false,
        true,
        true,
        64,
        0,
        262_144,
        100_608,
        0,
        KvCodecKind::Int8PerTokenHead,
    )
    .unwrap();
    assert!(wc.contains("clamped below model native 262144"));
    assert!(!wc.contains("--kv-codec int8"));

    // Explicit concurrency higher than warm prefix streams: warns cleanly.
    let ww = format_tight_capacity_warning(
        true,
        true,
        true,
        64,
        0,
        262_144,
        262_144,
        8,
        KvCodecKind::Fp16,
    )
    .unwrap();
    assert!(ww.contains("warm_prefix_streams=8"));
    assert!(ww.contains("--max-concurrency 64"));
}

#[test]
fn rsi_0094_dflash2_config_meta_kv_heads_prevent_fp16_prefix_starvation() {
    static SEQ: AtomicU64 = AtomicU64::new(100);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_rsi0094_df_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    // Exact Flash-Next DFlash2 pack (`flashpack.05avnDhE`): arena=22,838,847,744 B,
    // dflash2.config_meta = [5, 2560, 7680, 32, 8, 128, 8, ...] -> 188 KiB/block FP16.
    let meta_i32s: [i32; 8] = [5, 2560, 7680, 32, 8, 128, 8, 248077];
    let mut meta_bytes = Vec::with_capacity(32);
    for v in meta_i32s {
        meta_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw_v1",
        "model_arch": "qwen4_moe",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": 22_838_847_744u64,
        "data_bytes": 32u64,
        "tensors": [
            {"name": "hyper_connection_mixer.hc_norm.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "layers.3.self_attn.indexer.index_qk_proj.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "dflash2.config_meta", "offset": 0, "nbytes": 32, "dtype": "int32", "layout": "row_major", "shape": [8]},
            {"name": "dflash2.fc.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]}
        ]
    }))
    .unwrap();
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
    hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
    hdr[40..48].copy_from_slice(&32u64.to_le_bytes());
    let mut buf = Vec::with_capacity(data_off as usize + 32);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    buf.extend_from_slice(&meta_bytes);
    fs::write(tmp.join("rank0.1cw"), buf).unwrap();

    let hw = v100_ecc_on_32gb(4);
    let mut model = flash_next_model_cfg();
    model.has_dflash2 = true;
    let cfg = EngineConfig {
        pack_dir: tmp.clone(),
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context: 0,
        max_concurrency: 0,
        kv_codec: KvCodecKind::Fp16,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap();
    assert_eq!(plan.vram.kv_block_bytes, 188 * 1024);
    // No Mini-PD lane on V100-80SM (16 SMs beside HC partition): resolves to 32.
    assert_eq!(plan.max_concurrency, 32);
    assert_eq!(plan.max_context, 262_144);
    assert!(plan.vram.kv_capacity_tokens >= 262_144);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn qwen4_budget_syncs_tq4_nc_dflash2_int8_and_sliding_ring() {
    static SEQ: AtomicU64 = AtomicU64::new(200);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_q4_tq4_ring_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    // 11-int32 dflash2.config_meta with meta[10] = 2048 sliding window.
    let meta_i32s: [i32; 11] = [5, 2560, 7680, 32, 8, 128, 8, 248077, 4, 16, 2048];
    let mut meta_bytes = Vec::with_capacity(44);
    for v in meta_i32s {
        meta_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw_v1",
        "model_arch": "qwen4_moe",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": 22_838_847_744u64,
        "data_bytes": 44u64,
        "tensors": [
            {"name": "hyper_connection_mixer.hc_norm.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "layers.3.self_attn.indexer.index_qk_proj.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "dflash2.config_meta", "offset": 0, "nbytes": 44, "dtype": "int32", "layout": "row_major", "shape": [11]},
            {"name": "dflash2.fc.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]}
        ]
    }))
    .unwrap();
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
    hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
    hdr[40..48].copy_from_slice(&44u64.to_le_bytes());
    let mut buf = Vec::with_capacity(data_off as usize + 44);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    buf.extend_from_slice(&meta_bytes);
    fs::write(tmp.join("rank0.1cw"), buf).unwrap();

    let mut model = flash_next_model_cfg();
    model.has_dflash2 = true;

    // 1. NVLink + opt-in Mini-PD enabled on 108-SM card -> DFlash2 INT8 under TQ4-NC (79,872 B/block).
    let mut hw_nv = v100_ecc_on_32gb(4);
    hw_nv.iter_mut().for_each(|d| d.sm_count = 108);
    let cfg_nv = EngineConfig {
        pack_dir: tmp.clone(),
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context: 262_144,
        max_concurrency: 32,
        kv_codec: KvCodecKind::Tq4Nc,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let lane_on = crate::SchedulerPolicyConfig {
        prefill_lane: true,
        ..Default::default()
    };
    let plan_nv =
        SM70ExecutionPlan::resolve_with_scheduler_config(&cfg_nv, &hw_nv, &model, true, lane_on)
            .unwrap();
    assert!(plan_nv.prefill_lane.enabled);
    assert_eq!(plan_nv.vram.kv_block_bytes, 79_872);

    // 2. PCIe (Mini-PD disabled) + C=8 -> DFlash2 2048 sliding ring activates, dropping per-block
    //    cost to main TQ4-NC + QSA idx = 37,632 B and expanding resident KV pool past 100K blocks.
    let mut hw_pcie = v100_ecc_on_32gb(4);
    for d in &mut hw_pcie {
        d.nvlink_peers_mask = 0;
    }
    let cfg_ring = EngineConfig {
        pack_dir: tmp.clone(),
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context: 262_144,
        max_concurrency: 8,
        kv_codec: KvCodecKind::Tq4Nc,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan_ring = SM70ExecutionPlan::resolve(&cfg_ring, &hw_pcie, &model).unwrap();
    assert!(!plan_ring.prefill_lane.enabled);
    assert_eq!(plan_ring.vram.kv_block_bytes, 37_632);
    assert!(plan_ring.vram.num_kv_blocks > 100_000);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn issue_1930_4x16gb_pcie_plan_fits_and_occupied_vram_oom_reports_free_breakdown() {
    let mut hw_pcie16 = v100_16gb(4);
    for d in &mut hw_pcie16 {
        d.nvlink_peers_mask = 0;
    }
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context: 32_768,
        max_concurrency: 4,
        kv_codec: KvCodecKind::Fp8E4m3,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw_pcie16, &qwen4_35b_cfg(true)).unwrap();
    assert!(plan.vram.num_kv_blocks >= 4096);
    assert!(plan.vram.kv_capacity_tokens >= 32_768);

    // When another process occupies most of a 16GB GPU, the OOM error must report total/free VRAM
    // and warn about external occupancy rather than blaming weights alone.
    let mut hw_busy = hw_pcie16;
    for d in &mut hw_busy {
        d.free_vram_bytes = Some(6 * GIB);
    }
    let err = SM70ExecutionPlan::resolve(&cfg, &hw_busy, &qwen4_35b_cfg(true))
        .unwrap_err()
        .to_string();
    assert!(err.contains("insufficient VRAM for KV cache"), "{err}");
    assert!(err.contains("free"), "{err}");
    assert!(err.contains("another process"), "{err}");

    // #1951: 4x16GB NVLink ECC-ON (16,150 MiB total) at --gpu-memory-util 0.90 must cap
    // usable_vram_bytes below raw 0.90*total to reserve CUDA ctx + post-KV m8 packs + 1 GiB
    // runtime safety headroom, while still holding >= 3x 196K INT8 KV context.
    let mut hw_nv16 = v100_16gb(4);
    for d in &mut hw_nv16 {
        d.total_vram_bytes = 16_150 * MIB;
        d.free_vram_bytes = Some(15_850 * MIB);
    }
    let nv16_cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_context: 196_608,
        max_concurrency: 4,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let nv16_plan = SM70ExecutionPlan::resolve(&nv16_cfg, &hw_nv16, &qwen4_35b_cfg(true)).unwrap();
    assert!(
        nv16_plan.vram.usable_vram_bytes <= 14_150 * MIB,
        "16GB NVLink usable budget must reserve >=1.7 GiB physical headroom, got {} MiB",
        nv16_plan.vram.usable_vram_bytes / MIB
    );
    assert!(nv16_plan.vram.kv_capacity_tokens >= 3 * 196_608);
}

#[test]
fn compact_lane_reclaims_kv_without_changing_main_chunk_or_topology() {
    // Compact lane checked on 108-SM cards (V100-80SM leaves only 16 SMs beside 64-SM HC).
    let mut hw = v100_ecc_on_32gb(4);
    hw.iter_mut().for_each(|d| d.sm_count = 108);
    let model = flash_next_model_cfg();
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        max_concurrency: 8,
        max_context: 32768,
        gpu_memory_util: 0.956,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..EngineConfig::default()
    };
    let resolve = |hw: &[DeviceInfo], compact_prefill_lane| {
        let scheduler = crate::SchedulerPolicyConfig {
            prefill_lane: true,
            compact_prefill_lane,
            ..Default::default()
        };
        SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, hw, &model, true, scheduler).unwrap()
    };
    let base = resolve(&hw, false);
    let compact = resolve(&hw, true);
    assert_eq!(base.prefill_lane.chunk_full, 4096);
    assert_eq!(compact.prefill_chunk, base.prefill_chunk);
    assert_eq!(compact.prefill_lane.chunk_full, 1024);
    assert_eq!(compact.prefill_lane.chunk_restricted, 1024);
    assert_eq!(compact.prefill_lane.decode_reserved_sms(), 64);
    assert!(compact.prefill_lane.prefer_main_when_idle);
    assert!(compact.vram.num_kv_blocks > base.vram.num_kv_blocks);

    hw[1].nvlink_peers_mask = 0;
    let fallback = resolve(&hw, true);
    assert!(!fallback.prefill_lane.enabled);
    assert_eq!(fallback.prefill_lane, resolve(&hw, false).prefill_lane);
}

#[test]
fn compact_lane_preserves_wider_restricted_chunks_and_explicit_small_caps() {
    let gpu = &v100_ecc_on_32gb(1)[0];
    let model = qwen35_27b_nvfp4_cfg();
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(1, 1).unwrap(),
        ..Default::default()
    };
    let policy = crate::lane_policy::LanePolicy {
        nvlink_full_mesh: true,
        compact: true,
        enabled: true,
    };
    let plan = policy.resolve(&cfg, gpu, &model, 4096, 16 * GIB);
    assert!(plan.enabled);
    assert_eq!((plan.chunk_full, plan.chunk_restricted), (2048, 2048));
    let small = policy.resolve(&cfg, gpu, &model, 512, 16 * GIB);
    assert_eq!((small.chunk_full, small.chunk_restricted), (512, 512));
    assert!(!small.prefer_main_when_idle);
}

#[test]
fn sharded_index_frees_kv_blocks_and_never_shares_host_copies() {
    let hw = v100_ecc_on_32gb(4);
    let model = flash_next_model_cfg();
    let resolve = |tp_size: usize, block_size: usize, dcp: bool, qsa_index: QsaIndexMode| {
        let cfg = EngineConfig {
            stage_layout: crate::StageLayout::uniform(tp_size, 1).unwrap(),
            block_size,
            max_concurrency: 8,
            max_context: 32768,
            gpu_memory_util: 0.956,
            hicache_cpu_gb: 2.0,
            mtp_steps: 0,
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        };
        let scheduler = crate::SchedulerPolicyConfig {
            qsa_index,
            ..Default::default()
        };
        SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, &hw, &model, dcp, scheduler)
    };
    let [full, fp16, int8] = [
        QsaIndexMode::ReplicatedFp16,
        QsaIndexMode::ShardedFp16,
        QsaIndexMode::ShardedInt8,
    ]
    .map(|mode| resolve(4, 16, true, mode).unwrap());
    // 12 QSA layers: 1024 B per layer and block against 256 B and 132 B.
    let layers = model.num_kv_layers() as u64;
    let saved = |p: &SM70ExecutionPlan| full.vram.kv_block_bytes - p.vram.kv_block_bytes;
    assert_eq!(saved(&fp16), layers * (1024 - 256));
    assert_eq!(saved(&int8), layers * (1024 - 132));
    assert!(full.vram.num_kv_blocks < fp16.vram.num_kv_blocks);
    assert!(fp16.vram.num_kv_blocks < int8.vram.num_kv_blocks);
    // Without DCP two ranks hold the same KV, but different index shards.
    let copies = |mode| {
        resolve(4, 16, false, mode)
            .unwrap()
            .host_kv
            .kv_replica_group_size
    };
    assert_eq!(copies(QsaIndexMode::ReplicatedFp16), 2);
    assert_eq!(copies(QsaIndexMode::ShardedFp16), 1);
    assert_eq!(copies(QsaIndexMode::ShardedInt8), 1);

    // Shapes the shards cannot serve are refused with the option's name.
    let refused = |r: anyhow::Result<SM70ExecutionPlan>| r.unwrap_err().to_string();
    let err = refused(resolve(1, 16, true, QsaIndexMode::ShardedFp16));
    assert!(
        err.contains("--qsa-index sharded-fp16 needs TP2 or TP4"),
        "{err}"
    );
    let err = refused(resolve(4, 32, true, QsaIndexMode::ShardedInt8));
    assert!(err.contains("16-token KV blocks"), "{err}");
}

#[test]
fn sharded_index_needs_a_qsa_model() {
    let (hw, model) = (v100_ecc_on_32gb(4), qwen35_27b_nvfp4_cfg());
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 1).unwrap(),
        ..Default::default()
    };
    let sched = crate::SchedulerPolicyConfig {
        qsa_index: QsaIndexMode::ShardedFp16,
        ..Default::default()
    };
    let err = SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, &hw, &model, true, sched)
        .unwrap_err()
        .to_string();
    assert!(err.contains("QSA indexer"), "{err}");
}
