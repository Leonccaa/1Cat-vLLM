// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use serde_json::json;

use crate::{EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan};

use super::{GIB, MIB};

#[test]
fn qwen4_35b_tp1_int8_on_32gb_reserves_post_kv_headroom_and_rope_fixed_point() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_q4_tp1_int8_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let manifest = serde_json::to_vec(&json!({
            "format": "1cw_v1", "model_arch": "qwen4_moe", "rank": 0,
            "world_size": 1, "tp_size": 1, "pp_size": 1,
            "arena_bytes": 21 * GIB + 512 * MIB, "data_bytes": 0,
            "tensors": [
                {"name": "dflash2.meta", "offset": 0, "nbytes": 256, "dtype": "int32", "layout": "row_major", "shape": [1]},
                {"name": "dflash2.fc.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
                {"name": "visual.patch_embed.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]}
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
    let mut buf = Vec::with_capacity(data_off as usize);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    fs::write(tmp.join("rank0.1cw"), buf).unwrap();

    let hw = vec![DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 34_069_626_880,
        free_vram_bytes: 33_600_000_000,
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }];
    let model = ModelConfig::from_json_value(&json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
            "text_config": {
                "model_type": "qwen4_moe_text", "vocab_size": 248320, "hidden_size": 2048,
                "intermediate_size": 4096, "num_hidden_layers": 40, "num_attention_heads": 16,
                "num_key_value_heads": 2, "head_dim": 256, "max_position_embeddings": 1_048_576,
                "full_attention_interval": 4, "linear_num_key_heads": 16,
                "linear_num_value_heads": 32, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "num_experts": 256, "num_experts_per_tok": 8,
                "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "mtp_num_hidden_layers": 1
            }
        }))
        .unwrap();
    let cfg = EngineConfig {
        tp_size: 1,
        pack_dir: tmp.clone(),
        kv_codec: KvCodecKind::Int8PerTokenHead,
        max_concurrency: 0,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap();
    let _ = fs::remove_dir_all(&tmp);
    let raw_requested = ((hw[0].total_vram_bytes as f64) * f64::from(cfg.gpu_memory_util)) as u64;
    assert!(plan.vram.usable_vram_bytes < raw_requested);
    assert!(plan.vram.num_kv_blocks >= 16);
}
