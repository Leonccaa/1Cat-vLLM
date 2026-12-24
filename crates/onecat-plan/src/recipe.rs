// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Hardware-Agnostic Declarative ModelRecipe & 9 Macro-Block IR.
//
// Single Source of Truth for model topology shared across NVIDIA CUDA eager/graph backends
// and whole-step compiled graph accelerator backends.

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::model_config::{LayerKind, ModelConfig, ModelFamily, QuantScheme};

/// Canonical attention mechanism variant for [`MacroBlockDesc::PagedAttention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKind {
    Gqa,
    Swa,
    Mla,
    MlaSparseIdx,
    Qsa,
}

/// Canonical residual/stream-mixing topology for [`MacroBlockDesc::CommResidual`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualKind {
    StandardRmsNorm,
    GemmaRmsNorm,
    MhcFourStream,
    WideResidual,
}

/// Canonical speculative draft head family for [`MacroBlockDesc::SpecDraft`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecDraftKind {
    None,
    Mtp,
    DFlash2,
    DSpark,
}

/// One coarse-grained semantic Transformer macro-block lowered identically across backends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MacroBlockDesc {
    EmbedEngram {
        vocab_size: usize,
        hidden_size: usize,
        engram_layers: Vec<usize>,
    },
    PagedAttention {
        layer_idx: usize,
        attn_kind: AttentionKind,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f64,
        yarn_factor: f64,
        sliding_window: usize,
        kv_group_id: i32,
        idx_group_id: i32,
        idx_topk: usize,
    },
    LinearSsm {
        layer_idx: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        conv_kernel: usize,
        per_key_decay: bool,
    },
    FusedMoe {
        layer_idx: usize,
        hidden_size: usize,
        moe_intermediate_size: usize,
        shared_intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
        quant: QuantScheme,
        norm_topk_prob: bool,
        routed_scale: f32,
    },
    DenseFfn {
        layer_idx: usize,
        hidden_size: usize,
        intermediate_size: usize,
        quant: QuantScheme,
    },
    CommResidual {
        layer_idx: usize,
        residual_kind: ResidualKind,
        num_streams: usize,
        rms_eps: f32,
    },
    SpecDraft {
        draft_kind: SpecDraftKind,
        num_layers: usize,
        max_k: usize,
    },
    LmHeadSample {
        vocab_size: usize,
        hidden_size: usize,
        tie_word_embeddings: bool,
    },
    VisionEncoder {
        enabled: bool,
        hidden_size: usize,
    },
}

/// Hardware-agnostic declarative model topology recipe consumed by compiled backends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRecipe {
    pub schema_version: u32,
    pub family: ModelFamily,
    pub architecture: String,
    pub quant_scheme: QuantScheme,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub blocks: Vec<MacroBlockDesc>,
}

impl ModelRecipe {
    pub const SCHEMA_VERSION: u32 = 1;

    /// Lowers a parsed [`ModelConfig`] into a backend-neutral [`ModelRecipe`].
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers * 3 + 4);
        let is_v41 = cfg.family == ModelFamily::DeepseekV41;

        let engram_layers = if is_v41 { vec![1, 14] } else { Vec::new() };
        blocks.push(MacroBlockDesc::EmbedEngram {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            engram_layers,
        });

        let residual_kind = if is_v41 {
            ResidualKind::MhcFourStream
        } else if cfg.wide_residual_streams > 1 {
            ResidualKind::WideResidual
        } else if cfg.gemma_rms_norm {
            ResidualKind::GemmaRmsNorm
        } else {
            ResidualKind::StandardRmsNorm
        };
        let num_streams = if is_v41 {
            4
        } else {
            cfg.wide_residual_streams.max(1)
        };

        for layer_idx in 0..cfg.num_hidden_layers {
            let layer_kind = cfg
                .layer_types
                .get(layer_idx)
                .copied()
                .unwrap_or(LayerKind::FullAttention);

            match layer_kind {
                LayerKind::LinearAttention => {
                    blocks.push(MacroBlockDesc::LinearSsm {
                        layer_idx,
                        num_key_heads: cfg.linear_num_key_heads,
                        num_value_heads: cfg.linear_num_value_heads,
                        key_head_dim: cfg.linear_key_head_dim,
                        value_head_dim: cfg.linear_value_head_dim,
                        conv_kernel: cfg.linear_conv_kernel_dim,
                        per_key_decay: false,
                    });
                }
                LayerKind::MlaAttention => {
                    let (kv_group_id, idx_group_id, swa_win, attn_kind) = if is_v41 {
                        let kv_g = match layer_idx {
                            0..=1 => -1,
                            2..=7 => 0,
                            8..=13 => 1,
                            14..=19 => 2,
                            _ => 3,
                        };
                        let idx_g = match layer_idx {
                            0..=1 => -1,
                            2..=7 => 0,
                            8..=13 => 1,
                            14..=19 => 2,
                            20..=23 => 3,
                            24..=27 => 4,
                            28..=31 => 5,
                            32..=35 => 6,
                            _ => 7,
                        };
                        let kind = if layer_idx < 2 {
                            AttentionKind::Swa
                        } else {
                            AttentionKind::MlaSparseIdx
                        };
                        (kv_g, idx_g, 128usize, kind)
                    } else {
                        (layer_idx as i32, -1, 0, AttentionKind::Mla)
                    };
                    blocks.push(MacroBlockDesc::PagedAttention {
                        layer_idx,
                        attn_kind,
                        num_q_heads: cfg.num_attention_heads,
                        num_kv_heads: cfg.num_key_value_heads.max(1),
                        head_dim: cfg.head_dim,
                        rotary_dim: cfg.rotary_dim,
                        rope_theta: cfg.rope_theta,
                        yarn_factor: cfg.yarn_factor,
                        sliding_window: swa_win,
                        kv_group_id,
                        idx_group_id,
                        idx_topk: if is_v41 { 512 } else { cfg.dsa_topk },
                    });
                }
                LayerKind::QsaAttention => {
                    blocks.push(MacroBlockDesc::PagedAttention {
                        layer_idx,
                        attn_kind: AttentionKind::Qsa,
                        num_q_heads: cfg.num_attention_heads,
                        num_kv_heads: cfg.num_key_value_heads,
                        head_dim: cfg.head_dim,
                        rotary_dim: cfg.rotary_dim,
                        rope_theta: cfg.rope_theta,
                        yarn_factor: cfg.yarn_factor,
                        sliding_window: 0,
                        kv_group_id: layer_idx as i32,
                        idx_group_id: layer_idx as i32,
                        idx_topk: cfg.dsa_topk,
                    });
                }
                LayerKind::FullAttention | LayerKind::MoeFfn | LayerKind::DenseFfn => {
                    blocks.push(MacroBlockDesc::PagedAttention {
                        layer_idx,
                        attn_kind: AttentionKind::Gqa,
                        num_q_heads: cfg.num_attention_heads,
                        num_kv_heads: cfg.num_key_value_heads,
                        head_dim: cfg.head_dim,
                        rotary_dim: cfg.rotary_dim,
                        rope_theta: cfg.rope_theta,
                        yarn_factor: cfg.yarn_factor,
                        sliding_window: 0,
                        kv_group_id: layer_idx as i32,
                        idx_group_id: -1,
                        idx_topk: 0,
                    });
                }
            }

            blocks.push(MacroBlockDesc::CommResidual {
                layer_idx,
                residual_kind,
                num_streams,
                rms_eps: cfg.rms_norm_eps,
            });

            if cfg.num_experts > 1 {
                blocks.push(MacroBlockDesc::FusedMoe {
                    layer_idx,
                    hidden_size: cfg.hidden_size,
                    moe_intermediate_size: cfg.moe_intermediate_size,
                    shared_intermediate_size: cfg.shared_expert_intermediate_size,
                    num_experts: cfg.num_experts,
                    top_k: cfg.num_experts_per_tok,
                    quant: cfg.quant_scheme,
                    norm_topk_prob: cfg.norm_topk_prob,
                    routed_scale: if is_v41 { 1.5 } else { cfg.moe_routed_scale },
                });
            } else {
                blocks.push(MacroBlockDesc::DenseFfn {
                    layer_idx,
                    hidden_size: cfg.hidden_size,
                    intermediate_size: cfg.intermediate_size,
                    quant: cfg.quant_scheme,
                });
            }
        }

        let (draft_kind, draft_layers, max_k) = if is_v41 {
            (SpecDraftKind::DSpark, 3, 5)
        } else if cfg.has_dflash2 {
            (SpecDraftKind::DFlash2, 5, 7)
        } else if cfg.mtp_num_hidden_layers > 0 {
            (
                SpecDraftKind::Mtp,
                cfg.mtp_num_hidden_layers,
                cfg.mtp_depth.max(cfg.mtp_num_hidden_layers),
            )
        } else {
            (SpecDraftKind::None, 0, 0)
        };
        if draft_kind != SpecDraftKind::None {
            blocks.push(MacroBlockDesc::SpecDraft {
                draft_kind,
                num_layers: draft_layers,
                max_k,
            });
        }

        blocks.push(MacroBlockDesc::LmHeadSample {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            tie_word_embeddings: cfg.tie_word_embeddings,
        });

        Self {
            schema_version: Self::SCHEMA_VERSION,
            family: cfg.family,
            architecture: cfg.architecture.clone(),
            quant_scheme: cfg.quant_scheme,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            num_hidden_layers: cfg.num_hidden_layers,
            max_position_embeddings: cfg.max_position_embeddings,
            rms_norm_eps: cfg.rms_norm_eps,
            blocks,
        }
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}
