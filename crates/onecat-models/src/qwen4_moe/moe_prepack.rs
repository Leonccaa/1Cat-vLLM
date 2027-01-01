// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Qwen4-MoE load-time expert prepack workspace sizing (safe Rust).

use onecat_ops::OnecatQuantLayout;

use super::types::{MoeExpertFormat, MoeOrDenseMlp, Qwen4Layer};

/// Computes the exact minimum workspace bytes required for in-place load-time MoE weight
/// prepacking (NVFP4 QPN2 and/or FP8 block-128 QPN8) so `d_workspace` is sized BEFORE KV
/// budgeting and completely decoupled from `prefill_chunk`.
///
/// The NVFP4 prepack itself brings a buffer of one expert. Its share stays reserved because the
/// grouped forward runs in the same workspace after the load: a smaller one splits its prefill
/// into column strips. `estimate_moe_prepack_ws` of the planner reserves the same bytes.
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
