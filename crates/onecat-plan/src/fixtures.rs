// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Model configs shared by the planner tests here and by the tests of crates that
// resolve real plans (feature `test-support`).

use anyhow::Result;
use serde_json::json;

use crate::model_config::ModelConfig;

pub fn deepseek_config() -> Result<ModelConfig> {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "intermediate_size": 12288,
        "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 64,
        "head_dim": 192, "n_routed_experts": 384, "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536, "shared_expert_intermediate_size": 1536
    }))
}
