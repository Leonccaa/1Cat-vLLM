// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Qwen4-MoE KV/GDN budgeting math and prepack workspace sizing (safe Rust).

use onecat_ops::OnecatQuantLayout;
use onecat_plan::KvCodecKind;

use crate::blocks::gdn_pool::prefix_slots_with_ratio;
use crate::blocks::{DcpAttentionState, verify_replay_dims_eligible};

use super::types::{MoeExpertFormat, MoeOrDenseMlp, Qwen4Layer};

/// Computes the exact minimum workspace bytes required for in-place load-time MoE weight
/// prepacking (NVFP4 QPN2 and/or FP8 block-128 QPN8) so `d_workspace` is sized BEFORE KV
/// budgeting and completely decoupled from `prefill_chunk`.
pub(super) fn required_moe_prepack_workspace_bytes(
    num_experts: usize,
    hidden_size: usize,
    moe_inter_local: usize,
    has_nvfp4: bool,
    has_fp8: bool,
) -> usize {
    if num_experts == 0 || hidden_size == 0 || moe_inter_local == 0 {
        return 0;
    }
    let mut need = 0usize;
    if has_nvfp4 && hidden_size.is_multiple_of(32) && moe_inter_local.is_multiple_of(32) {
        let w13_codes = num_experts
            .saturating_mul(2 * moe_inter_local)
            .saturating_mul(hidden_size / 2);
        let w13_scales = num_experts
            .saturating_mul(2 * moe_inter_local)
            .saturating_mul(hidden_size / 16);
        let w2_codes = num_experts
            .saturating_mul(hidden_size)
            .saturating_mul(moe_inter_local / 2);
        let w2_scales = num_experts
            .saturating_mul(hidden_size)
            .saturating_mul(moe_inter_local / 16);
        let nvfp4_need = (w13_codes.next_multiple_of(256).saturating_add(w13_scales))
            .max(w2_codes.next_multiple_of(256).saturating_add(w2_scales));
        need = need.max(nvfp4_need);
    }
    if has_fp8 && hidden_size.is_multiple_of(128) && moe_inter_local.is_multiple_of(32) {
        let w13_bytes = num_experts
            .saturating_mul(2 * moe_inter_local)
            .saturating_mul(hidden_size);
        let w2_bytes = num_experts
            .saturating_mul(hidden_size)
            .saturating_mul(moe_inter_local);
        need = need.max(w13_bytes.max(w2_bytes));
    }
    need
}

/// Inspects resolved target layers to determine the minimum in-place MoE prepack workspace bytes.
pub(super) fn detect_moe_prepack_workspace_bytes(
    layers: &[Qwen4Layer],
    num_experts: usize,
    hidden_size: usize,
    moe_inter_local: usize,
) -> usize {
    let has_nvfp4 = layers.iter().any(|l| {
        matches!(
            &l.mlp,
            MoeOrDenseMlp::Moe(m)
                if matches!(
                    m.format,
                    MoeExpertFormat::Nvfp4 {
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
                        ..
                    }
                )
        )
    });
    let has_fp8 = layers.iter().any(|l| {
        matches!(
            &l.mlp,
            MoeOrDenseMlp::Moe(m)
                if matches!(
                    m.format,
                    MoeExpertFormat::Fp8Block {
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
                        block_n: 128,
                        block_k: 128,
                        w13_scales,
                        w2_scales,
                        ..
                    } if !w13_scales.is_null() && !w2_scales.is_null()
                )
        )
    });
    required_moe_prepack_workspace_bytes(
        num_experts,
        hidden_size,
        moe_inter_local,
        has_nvfp4,
        has_fp8,
    )
}

/// Maps the main QSA KV codec to the codec used by DFlash2's 5-layer context KV cache.
#[inline]
pub(super) fn effective_df_kv_codec(kv_codec: KvCodecKind) -> KvCodecKind {
    onecat_plan::resolve_dflash2_draft_kv_codec(kv_codec, true, false)
}

/// Computes `(total_bytes, scale_byte_offset, scale_bytes)` for one DFlash2 K or V layer buffer.
#[inline]
pub(super) fn df_kv_buffer_layout(
    total_kv_blocks: usize,
    block_size: usize,
    df_local_kv: usize,
    df_head_dim: usize,
    kv_codec: KvCodecKind,
) -> (usize, usize, usize) {
    let data_bytes =
        (total_kv_blocks * block_size * df_local_kv * df_head_dim * kv_codec.bytes_per_elem_x2())
            / 2;
    if kv_codec.has_scales() {
        let scale_offset = data_bytes.next_multiple_of(256);
        let scale_bytes = total_kv_blocks * block_size * df_local_kv * std::mem::size_of::<f32>();
        (scale_offset + scale_bytes, scale_offset, scale_bytes)
    } else {
        (data_bytes, 0, 0)
    }
}

pub(super) struct Qwen4KvBudgetArgs {
    pub usable_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub nvlink_full_mesh: bool,
    pub arena_bytes: usize,
    pub tp_size: usize,
    pub dcp_size: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub local_q_heads: usize,
    pub local_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub kv_codec: KvCodecKind,
    pub top_k: usize,
    pub use_hc: bool,
    pub num_kv_layers: usize,
    pub num_gdn_layers: usize,
    pub has_qsa_indexer: bool,
    pub qsa_idx_block_bytes: usize,
    #[cfg_attr(not(test), expect(dead_code))]
    pub qsa_indexer_dim: usize,
    pub gdn_k_heads_local: usize,
    pub gdn_v_heads_local: usize,
    pub gdn_k_head_dim: usize,
    pub gdn_v_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub phys_gdn_slots: usize,
    pub enable_prefix_cache: bool,
    pub max_step_tokens: usize,
    pub max_batch: usize,
    pub spec_steps: usize,
    pub spec_rbuf_nmax: usize,
    pub df_kv_per_block: usize,
    pub has_dflash2: bool,
    pub mtp_kv_layers: usize,
    pub min_prepack_workspace_bytes: usize,
    pub prefill_lane_reserve_bytes: usize,
    pub prefix_ratio: f32,
    pub min_kv_tokens_for_ctx: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Qwen4KvBudgetResult {
    pub workspace_bytes: usize,
    pub total_per_block: usize,
    pub gdn_phys_vram_bytes: usize,
    pub prefix_gdn_slots: usize,
    pub prefix_gdn_budget_bytes: usize,
    pub runtime_and_scratch_bytes: usize,
    pub avail_kv_bytes: usize,
    pub total_kv_blocks: usize,
}

/// Computes logical and physical GDN slot counts for `Qwen4MoeRank`.
#[inline]
pub(super) fn compute_qwen4_gdn_slots(
    max_batch: usize,
    spec_steps: usize,
    spec_max_batch: usize,
    lane_extra_gdn_slots: usize,
    replay_eligible: bool,
) -> (usize, usize) {
    let active_base = max_batch + 4 + lane_extra_gdn_slots;
    let usable = if spec_steps > 0 {
        active_base + spec_max_batch * (spec_steps + 1)
    } else {
        active_base
    };
    let phys = if replay_eligible {
        active_base.min(usable)
    } else {
        usable
    };
    (usable, phys)
}

/// Computes deterministic per-rank Qwen4-MoE KV/GDN budget (fallback when live GPU query is
/// unavailable, plus exact per-block/base-GDN arithmetic).
pub(super) fn compute_qwen4_kv_budget(a: &Qwen4KvBudgetArgs) -> Qwen4KvBudgetResult {
    let dcp_div = a.dcp_size.max(1);
    let main_kv_data_per_block =
        (a.block_size * a.local_kv_heads * a.head_dim * a.kv_codec.bytes_per_elem_x2()) / 2;
    let main_kv_scale_per_block = if a.kv_codec.has_scales() {
        a.block_size * a.local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let main_kv_per_block =
        (a.num_kv_layers * 2 * (main_kv_data_per_block + main_kv_scale_per_block)) / dcp_div;
    let idx_per_block = if a.has_qsa_indexer {
        (a.num_kv_layers + a.mtp_kv_layers) * a.qsa_idx_block_bytes
    } else {
        0
    };
    let mtp_kv_per_block =
        (a.mtp_kv_layers * 2 * (main_kv_data_per_block + main_kv_scale_per_block)) / dcp_div;
    let total_per_block =
        (main_kv_per_block + idx_per_block + a.df_kv_per_block + mtp_kv_per_block).max(1);

    let gdn_qkv_local =
        2 * a.gdn_k_heads_local * a.gdn_k_head_dim + a.gdn_v_heads_local * a.gdn_v_head_dim;
    let gdn_conv_slot = gdn_qkv_local * a.gdn_conv_kernel.saturating_sub(1) * 2;
    let gdn_ssm_slot = a.gdn_v_heads_local * a.gdn_k_head_dim * a.gdn_v_head_dim * 4;
    let gdn_slot_bytes = a.num_gdn_layers * (gdn_conv_slot + gdn_ssm_slot);
    let replay_eligible = a.spec_steps > 0
        && verify_replay_dims_eligible(
            a.num_gdn_layers,
            a.gdn_k_head_dim as i32,
            a.gdn_v_head_dim as i32,
            a.gdn_conv_kernel as i32,
            a.gdn_v_heads_local as i32,
            a.spec_rbuf_nmax,
            a.spec_steps + 1,
        );
    let replay_bytes = if replay_eligible {
        let rbuf_layer = 2
            * a.spec_rbuf_nmax
            * 8
            * (a.gdn_k_heads_local * 128 + a.gdn_v_heads_local * 128 + a.gdn_v_heads_local * 2)
            * 4;
        let chist_layer = 2 * a.spec_rbuf_nmax * 8 * gdn_qkv_local * 2;
        a.num_gdn_layers * (rbuf_layer + chist_layer)
    } else {
        0
    };
    let base_gdn_phys_bytes = (a.phys_gdn_slots + 1) * gdn_slot_bytes + replay_bytes;

    let runtime_ws = ((a.max_step_tokens * a.top_k * a.hidden_size * 2) + 32 * 1024 * 1024)
        .clamp(160 * 1024 * 1024, 320 * 1024 * 1024);
    let workspace_bytes = runtime_ws.max(a.min_prepack_workspace_bytes);
    let q_dim_local = a.local_q_heads * a.head_dim;
    let kv_dim_local = a.local_kv_heads * a.head_dim;
    let qkv_cols = gdn_qkv_local.max(q_dim_local);
    let z_cols = (a.gdn_v_heads_local * a.gdn_v_head_dim).max(q_dim_local);
    let hc_act_mult = if a.use_hc { 16usize } else { 0usize };
    let act_bytes = a.max_step_tokens
        * (a.hidden_size * (5 + hc_act_mult) + qkv_cols + 2 * z_cols + 2 * kv_dim_local + 6144)
        * 2;
    let max_logit_rows = a
        .max_batch
        .max(a.spec_rbuf_nmax * (a.spec_steps + 1))
        .max(1);
    let logits_bytes = max_logit_rows * a.vocab_size * 4;
    let hot_lm_bytes = if a.spec_steps > 0 {
        let local_v = a.vocab_size / a.tp_size.max(1);
        if a.hidden_size == 2560 {
            (local_v * a.hidden_size * 3) / 2
        } else {
            local_v * a.hidden_size * 2
        }
    } else {
        0
    };
    let dcp_scratch_bytes = DcpAttentionState::scratch_vram_bytes(
        a.tp_size,
        dcp_div,
        a.max_step_tokens,
        a.local_q_heads,
        a.head_dim,
    );
    let total_layers = a.num_kv_layers + a.num_gdn_layers;
    let moe_router_pack_bytes = total_layers * 1024 * 1024;
    let use_hc_1hop = a.tp_size == 4 && a.nvlink_full_mesh;
    let skip_optional_hc_m8 =
        !use_hc_1hop && a.total_vram_bytes > 0 && a.total_vram_bytes < 24 * 1024 * 1024 * 1024;
    let hc_m8_pack_bytes = if a.use_hc {
        if use_hc_1hop {
            ((2 * total_layers + 3) * ((a.hidden_size * a.hidden_size) / 2 + 32 * 1024))
                .min(512 * 1024 * 1024)
        } else if skip_optional_hc_m8 {
            0
        } else {
            let lowrank = if a.hidden_size >= 2560 { 320 } else { 256 };
            ((2 * total_layers + 1) * 8 * a.hidden_size * lowrank)
                .clamp(512 * 1024 * 1024, 768 * 1024 * 1024)
        }
    } else {
        0
    };
    let df_aux_pack_bytes = if a.has_dflash2 { 384 * 1024 * 1024 } else { 0 };
    let spec_multitier_graph_headroom = if a.spec_steps > 1 {
        48 * 1024 * 1024
    } else {
        0
    };
    let runtime_graph_headroom = if a.has_dflash2 {
        if a.max_batch <= 4 {
            288 * 1024 * 1024
        } else {
            384 * 1024 * 1024
        }
    } else {
        256 * 1024 * 1024
    } + spec_multitier_graph_headroom;
    let runtime_and_scratch_bytes = workspace_bytes
        + act_bytes
        + logits_bytes
        + hot_lm_bytes
        + dcp_scratch_bytes
        + moe_router_pack_bytes
        + hc_m8_pack_bytes
        + df_aux_pack_bytes
        + runtime_graph_headroom;

    let free_vram_after_base = a
        .usable_vram_bytes
        .saturating_sub(a.arena_bytes.saturating_add(base_gdn_phys_bytes))
        .saturating_sub(runtime_and_scratch_bytes)
        .saturating_sub(a.prefill_lane_reserve_bytes);
    let min_kv_bytes = if a.min_kv_tokens_for_ctx > 0 && a.block_size > 0 {
        a.min_kv_tokens_for_ctx
            .div_ceil(a.block_size)
            .saturating_add(1)
            .saturating_mul(total_per_block)
    } else {
        0
    };
    let (prefix_gdn_slots, prefix_gdn_budget_bytes) = prefix_slots_with_ratio(
        a.enable_prefix_cache,
        a.num_gdn_layers,
        gdn_conv_slot,
        gdn_ssm_slot,
        free_vram_after_base,
        a.max_batch,
        min_kv_bytes,
        a.prefix_ratio,
    );
    let gdn_phys_vram_bytes = base_gdn_phys_bytes.saturating_add(prefix_gdn_budget_bytes);
    let avail_kv_bytes = free_vram_after_base.saturating_sub(prefix_gdn_budget_bytes);
    let max_indexable_blocks = (i32::MAX as usize) / a.block_size.max(1) - 1;
    let total_kv_blocks = (avail_kv_bytes / total_per_block).min(max_indexable_blocks);
    Qwen4KvBudgetResult {
        workspace_bytes,
        total_per_block,
        gdn_phys_vram_bytes,
        prefix_gdn_slots,
        prefix_gdn_budget_bytes,
        runtime_and_scratch_bytes,
        avail_kv_bytes,
        total_kv_blocks,
    }
}

#[cfg(test)]
pub(super) fn post_kv_physical_headroom_bytes(a: &Qwen4KvBudgetArgs) -> usize {
    let gdn_qkv =
        2 * a.gdn_k_heads_local * a.gdn_k_head_dim + a.gdn_v_heads_local * a.gdn_v_head_dim;
    let gdn_v = a.gdn_v_heads_local * a.gdn_v_head_dim;
    let gdn_m8 = a.num_gdn_layers * ((gdn_qkv + 2 * gdn_v) * a.hidden_size + 128 * 1024);
    let q_dim = a.local_q_heads * a.head_dim;
    let kv_dim = a.local_kv_heads * a.head_dim;
    let idx_dim = if a.has_qsa_indexer {
        a.qsa_indexer_dim * 2
    } else {
        0
    };
    let attn_m8 =
        a.num_kv_layers * ((3 * q_dim + 2 * kv_dim + idx_dim) * a.hidden_size + 128 * 1024);
    let sw_pack =
        (a.num_kv_layers + a.num_gdn_layers) * (4 / a.tp_size.max(1)).clamp(1, 4) * 1024 * 1024;
    let safety = if a.total_vram_bytes > 0 && a.total_vram_bytes < 24 * 1024 * 1024 * 1024 {
        768 * 1024 * 1024
    } else {
        384 * 1024 * 1024
    };
    gdn_m8 + attn_m8 + sw_pack + 280 * 1024 * 1024 + safety
}

#[cfg(test)]
#[path = "buffers_tests.rs"]
mod tests;
