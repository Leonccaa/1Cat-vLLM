// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Rank Runner Module & Constructor.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

mod buffers;
mod dsa;
mod embed;
mod layers;
mod m8_pack;
mod moe;
mod mtp;
mod mtp_stochastic;
mod mtp_sync;
mod prefill_lane;
mod runner;
pub mod types;
mod vision;
mod warmup;
mod weights;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatStream, Session};
use onecat_plan::{LayerKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::{ModelContext, SpecGpuTimer, SplitSavePlan};

use buffers::MIB;
use m8_pack::{MIN_FREE_AFTER_STATIC_M8, estimate_static_m8_bytes};
pub use types::{Mistral5BlockSpec, Mistral5Rank, build_mistral5_blocks};
use types::{Mistral5Shared, Mistral5Weights, StaticM8Dims};
use vision::Mistral5VisionState;

const GIB: usize = 1024 * 1024 * 1024;

fn resolve_hybrid_pattern(model_cfg: &ModelConfig) -> Result<String> {
    if !model_cfg.hybrid_layer_pattern.is_empty() {
        return Ok(model_cfg.hybrid_layer_pattern.clone());
    }
    if model_cfg.layer_types.is_empty() {
        bail!("Mistral5 requires non-empty hybrid_layer_pattern or layer_types");
    }
    let mut pat = String::with_capacity(model_cfg.layer_types.len());
    for &kind in &model_cfg.layer_types {
        let ch = match kind {
            LayerKind::LinearAttention => 'M',
            LayerKind::FullAttention | LayerKind::QsaAttention | LayerKind::MlaAttention => '*',
            LayerKind::MoeFfn => 'E',
            LayerKind::DenseFfn => '-',
        };
        pat.push(ch);
    }
    Ok(pat)
}

/// Validates Mistral 5 model/plan invariants before allocating weights or runtime buffers.
pub(super) fn validate_mistral5_config(
    model_cfg: &ModelConfig,
    tp_size: usize,
    rank: usize,
) -> Result<Vec<Mistral5BlockSpec>> {
    let tp = tp_size.max(1);
    ensure!(rank < tp, "Mistral5 rank {rank} >= tp_size {tp}");
    ensure!(
        model_cfg.hidden_size > 0,
        "Mistral5 hidden_size must be positive"
    );
    ensure!(
        model_cfg.num_key_value_heads == 1,
        "Mistral5 currently requires MQA-1 (num_key_value_heads == 1), got {}",
        model_cfg.num_key_value_heads
    );
    ensure!(
        model_cfg.num_attention_heads > 0 && model_cfg.num_attention_heads.is_multiple_of(tp),
        "Mistral5 num_attention_heads ({}) must be divisible by tp_size ({tp})",
        model_cfg.num_attention_heads
    );

    let pattern = resolve_hybrid_pattern(model_cfg)?;
    let blocks = build_mistral5_blocks(&pattern)?;
    let num_gdp_layers = blocks.iter().filter(|b| b.is_gdp).count();
    let has_moe = blocks.iter().any(|b| b.is_moe);
    let has_dense = blocks.iter().any(|b| b.has_ffn && !b.is_moe);

    if num_gdp_layers > 0 {
        ensure!(
            model_cfg.linear_num_key_heads.is_multiple_of(tp)
                && model_cfg.linear_num_value_heads.is_multiple_of(tp),
            "Mistral5 GDP heads (k={}, v={}) must be divisible by tp_size ({tp})",
            model_cfg.linear_num_key_heads,
            model_cfg.linear_num_value_heads
        );
    }
    if has_moe {
        ensure!(
            model_cfg.moe_latent_dim > 0 && model_cfg.moe_latent_dim.is_multiple_of(tp),
            "Mistral5 moe_latent_dim ({}) must be divisible by tp_size ({tp})",
            model_cfg.moe_latent_dim
        );
        ensure!(
            model_cfg.moe_intermediate_size > 0
                && model_cfg.moe_intermediate_size.is_multiple_of(tp),
            "Mistral5 moe_intermediate_size ({}) must be divisible by tp_size ({tp})",
            model_cfg.moe_intermediate_size
        );
        ensure!(
            model_cfg.shared_expert_intermediate_size > 0
                && model_cfg.shared_expert_intermediate_size.is_multiple_of(tp),
            "Mistral5 shared_expert_intermediate_size ({}) must be divisible by tp_size ({tp})",
            model_cfg.shared_expert_intermediate_size
        );
    }
    if has_dense {
        ensure!(
            model_cfg.intermediate_size > 0 && model_cfg.intermediate_size.is_multiple_of(tp),
            "Mistral5 intermediate_size ({}) must be divisible by tp_size ({tp})",
            model_cfg.intermediate_size
        );
    }
    Ok(blocks)
}

/// Exact `(qpn8_bytes, qpn4_bytes)` for a vocab-owned FP16 LM head matching `lm_head_quant.rs`.
#[inline]
pub(super) fn qpn8_qpn4_bytes(vocab_local: i32, hidden_size: i32) -> (usize, usize) {
    if vocab_local <= 0 || (vocab_local % 32) != 0 || hidden_size <= 0 || (hidden_size % 128) != 0 {
        return (0, 0);
    }
    let (n, k) = (vocab_local as usize, hidden_size as usize);
    let q8 = n.saturating_mul(k).saturating_add((k / 128) * n * 2);
    let q4 = (n.saturating_mul(k) / 2).saturating_add((k / 64) * n * 2);
    (q8, q4)
}

/// Minimum VRAM headroom required after allocating `down_rep_cache` (`down_proj_rep` + fused
/// `down_gate_shared_m8`) during TP>1 warmup.
pub(super) const MIN_FREE_AFTER_DOWN_REP: usize = 2 * GIB;

/// Exact per-rank VRAM needed by `down_rep_cache` for TP>1 LatentMoE layers.
pub(super) fn estimate_down_rep_bytes(
    moe_count: usize,
    moe_latent_dim: usize,
    num_experts: usize,
    shared_inter_local: usize,
    hidden_size: usize,
) -> usize {
    if moe_count == 0 || moe_latent_dim == 0 || hidden_size == 0 {
        return 0;
    }
    let rows = 2 * moe_latent_dim + num_experts.max(1) + shared_inter_local.max(1);
    moe_count
        .saturating_mul(rows)
        .saturating_mul(hidden_size)
        .saturating_mul(2)
        .next_multiple_of(MIB)
}

/// Computes total VRAM to reserve before GDP prefix & DSA KV sizing for deferred TP>1
/// `warmup_comm` allocations (`down_rep_cache`, static M8 packs, and QPN8/QPN4 LM-head).
fn compute_warmup_vram_reserve(
    weights: &Mistral5Weights,
    model_cfg: &ModelConfig,
    tp_size: usize,
    rank: usize,
    has_mtp: bool,
    lm_active: bool,
    pre_kv_free: usize,
) -> usize {
    if tp_size <= 1 {
        return 0;
    }
    let hidden = model_cfg.hidden_size.max(1);
    let num_moe_total =
        weights.blocks.iter().filter(|b| b.spec.is_moe).count() + usize::from(has_mtp);
    let shared_loc = (model_cfg.shared_expert_intermediate_size / tp_size).max(1);
    let raw_down_rep = estimate_down_rep_bytes(
        num_moe_total,
        model_cfg.moe_latent_dim,
        model_cfg.num_experts,
        shared_loc,
        hidden,
    );
    let down_rep_res = if raw_down_rep > 0
        && pre_kv_free >= raw_down_rep.saturating_add(MIN_FREE_AFTER_DOWN_REP)
    {
        raw_down_rep
    } else {
        0
    };
    let est_m8 = estimate_static_m8_bytes(
        weights,
        StaticM8Dims::from_model_cfg(model_cfg, tp_size, rank),
    );
    let static_m8_res =
        if est_m8 > 0 && pre_kv_free >= est_m8.saturating_add(MIN_FREE_AFTER_STATIC_M8) {
            est_m8.next_multiple_of(MIB)
        } else {
            0
        };
    let qpn_lm_res = if lm_active && weights.lm_head_weight.as_fp16_ptr().is_some() {
        let (q8, q4) = qpn8_qpn4_bytes(weights.vocab_local, hidden as i32);
        let rem = pre_kv_free.saturating_sub(down_rep_res.saturating_add(static_m8_res));
        if q8 > 0 && rem >= q8.saturating_add(2 * GIB) {
            (if rem >= q8 + q4 + 2 * GIB {
                q8 + q4
            } else {
                q8
            })
            .next_multiple_of(MIB)
        } else {
            0
        }
    } else {
        0
    };
    down_rep_res + static_m8_res + qpn_lm_res
}

/// True for the tensors that `load_mistral5_weights` copies into fused matrices.
pub(crate) fn is_fused_at_load(name: &str) -> bool {
    const FUSED: [&str; 14] = [
        "wq.weight",
        "wk.weight",
        "wv.weight",
        "wo_gate.weight",
        "w_decay.weight",
        "w_beta.weight",
        "q_conv1d.weight",
        "k_conv1d.weight",
        "v_conv1d.weight",
        "q_conv1d.bias",
        "k_conv1d.bias",
        "v_conv1d.bias",
        "indexer.wk.weight",
        "indexer.weights_proj.weight",
    ];
    (name.starts_with("layers.") || name.starts_with("mtp.layers."))
        && name
            .split_once(".attention.")
            .is_some_and(|(_, tensor)| FUSED.contains(&tensor))
}

/// Frees the arena's copy of the fused tensors before the KV pool is sized.
fn release_fused_tensors(
    weights: &mut Mistral5Weights,
    rank: usize,
    stream: OnecatStream,
) -> Result<usize> {
    ops_mem::stream_sync(stream)?;
    let fused: Vec<String> = weights
        ._arena
        .tensors
        .keys()
        .filter(|n| is_fused_at_load(n))
        .cloned()
        .collect();
    let freed = weights._arena.release(&fused)?;
    info!(
        rank,
        tensors = fused.len(),
        freed_mib = freed >> 20,
        "freed the weight arena's copy of Mistral 5's fused projections"
    );
    Ok(freed)
}

impl Mistral5Rank {
    /// Loads Mistral 5 (`NemoChonk`) weights, fuses projections, prepacks QPN routed experts,
    /// allocates DCP-DSA KV + GDP recurrent state + optional MTP3 runtime pools, and returns
    /// a ready-to-serve rank runner.
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let tp = plan.tp_size.max(1);
        let blocks = validate_mistral5_config(model_cfg, tp, rank)?;
        let num_gdp_layers = blocks.iter().filter(|b| b.is_gdp).count();
        let num_dsa_layers = blocks.iter().filter(|b| !b.is_gdp).count();

        let stream = sess.compute_stream();
        let mut vision = Mistral5VisionState::from_arena(&arena, tp)?;
        vision.preallocate(sess)?;
        let mut weights =
            weights::load_mistral5_weights(sess, arena, model_cfg, plan, &blocks, rank, stream)?;
        let freed = release_fused_tensors(&mut weights, rank, stream)?;
        let mut plan = plan.clone();
        plan.vram = plan.vram.with_freed_weights(freed as u64, plan.block_size);
        let plan = &plan;
        let alloc = buffers::alloc_mistral5_runtime(
            sess,
            model_cfg,
            plan,
            &weights,
            num_gdp_layers,
            num_dsa_layers,
            rank,
            stream,
        )?;

        let local_q_heads = (model_cfg.num_attention_heads / tp).max(1) as i32;
        let head_dim = model_cfg.head_dim.max(1) as i32;
        let local_k_heads = (model_cfg.linear_num_key_heads / tp).max(1) as i32;
        let local_v_heads = (model_cfg.linear_num_value_heads / tp).max(1) as i32;
        let gdp_k_dim = model_cfg.linear_key_head_dim.max(1) as i32;
        let gdp_v_dim = model_cfg.linear_value_head_dim.max(1) as i32;
        let gdp_rank = model_cfg.gdp_householder_rank.max(1) as i32;
        let gdp_conv_kernel = model_cfg.linear_conv_kernel_dim.max(1) as i32;
        let gdp_conv_dim_local =
            local_k_heads * gdp_k_dim * (1 + gdp_rank) + local_v_heads * gdp_rank * gdp_v_dim;
        let moe_latent_dim = model_cfg.moe_latent_dim.max(1) as i32;
        let moe_latent_local = (model_cfg.moe_latent_dim / tp).max(1) as i32;
        let moe_inter_local = (model_cfg.moe_intermediate_size / tp).max(1) as i32;
        let shared_inter_local = (model_cfg.shared_expert_intermediate_size / tp).max(1) as i32;
        let dense_inter_local = (model_cfg.intermediate_size / tp).max(1) as i32;
        let moe_routed_scale = if model_cfg.moe_routed_scale > 0.0 {
            model_cfg.moe_routed_scale
        } else {
            1.0
        };
        let dsa_norm_eps = if model_cfg.dsa_norm_eps > 0.0 {
            model_cfg.dsa_norm_eps
        } else {
            1e-6
        };
        let dcp_size = alloc.dsa_kv.dcp_size;
        let dcp_rank = alloc.dsa_kv.dcp_rank;

        let ctx = ModelContext::from_plan(
            rank,
            model_cfg.vocab_size as i32,
            model_cfg.hidden_size as i32,
            model_cfg.rms_norm_eps,
            false,
            plan,
        );

        let shared = Arc::new(Mistral5Shared {
            ctx,
            weights,
            gdn_pool: alloc.gdn_pool,
            dsa_kv: alloc.dsa_kv,
            mtp_kv_layer: alloc.mtp_kv_layer,
            num_gdp_layers,
            num_dsa_layers,
            dcp_size,
            dcp_rank,
            local_q_heads,
            local_kv_heads: alloc.local_kv_heads,
            head_dim,
            local_k_heads,
            local_v_heads,
            gdp_k_dim,
            gdp_v_dim,
            gdp_rank,
            gdp_conv_kernel,
            gdp_conv_dim_local,
            num_experts: model_cfg.num_experts.max(1) as i32,
            top_k: model_cfg.num_experts_per_tok.max(1) as i32,
            moe_latent_dim,
            moe_latent_local,
            moe_inter_local,
            shared_inter_local,
            dense_inter_local,
            moe_routed_scale,
            moe_clamp_limit: model_cfg.moe_act_tanh_clamp,
            wide_streams: model_cfg.wide_residual_streams.max(1) as i32,
            wide_max_forget: model_cfg.wide_residual_max_forget,
            dsa_topk: model_cfg.dsa_topk.max(1) as i32,
            dsa_heads: model_cfg.dsa_num_heads.max(1) as i32,
            dsa_head_dim: model_cfg.dsa_head_dim.max(64) as i32,
            dsa_norm_eps,
            graph_max_kv_len: alloc.graph_max_kv_len,
            max_blocks_per_seq_cap: alloc.max_blocks_per_seq_cap,
            idx_score_stride: alloc.idx_score_stride,
        });

        Ok(Self {
            shared,
            lm_head: alloc.lm_head,
            step_io: alloc.step_io,
            scratch: alloc.scratch,
            mtp: alloc.mtp,
            spec_timer: SpecGpuTimer::default(),
            max_step_tokens: alloc.max_step_tokens,
            max_batch: alloc.max_batch,
            d_gdn_state_slots: alloc.d_gdn_state_slots,
            h_gdn_state_slots: alloc.h_gdn_state_slots,
            d_verify_out_gdn_slots: alloc.d_verify_out_gdn_slots,
            split: SplitSavePlan::alloc(sess, stream)?,
            pre_kv_free_bytes: alloc.pre_kv_free_bytes,
            warmup_floor_bytes: alloc.warmup_floor_bytes,
            vision,
        })
    }

    /// Number of Gated DeltaProduct (GDP) linear-attention layers in this Mistral 5 model.
    #[inline]
    pub fn num_gdp_layers(&self) -> usize {
        self.shared.num_gdp_layers
    }

    /// Number of trunk Token-Sparse DSA attention layers in this Mistral 5 model.
    #[inline]
    pub fn num_dsa_layers(&self) -> usize {
        self.shared.num_dsa_layers
    }

    /// Copies paged DSA KV + INT8 indexer blocks across all trunk DSA layers and optional MTP3.
    pub fn copy_kv_blocks(
        &self,
        src_blocks: DevicePtr,
        dst_blocks: DevicePtr,
        num_pairs: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.shared.dsa_kv.copy_blocks(
            src_blocks,
            dst_blocks,
            num_pairs,
            self.shared.mtp_kv_layer.as_ref(),
            stream,
        )
    }
}
