// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Automated C<->Rust ABI Layout Verification.
// Queries `onecat_abi_layout_table` from the backend library and asserts exact
// equality against Rust's `size_of::<T>()` and `offset_of!(T, field)`
// for every `Onecat*Desc` struct and every field.

use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::{offset_of, size_of};

use crate::ffi;

const EXPECTED_LAYOUT: &[(&str, Option<&str>, usize)] = &[
    (
        "OnecatCommRmsNormDesc",
        None,
        size_of::<ffi::OnecatCommRmsNormDesc>(),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("hidden_inout"),
        offset_of!(ffi::OnecatCommRmsNormDesc, hidden_inout),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("residual_inout"),
        offset_of!(ffi::OnecatCommRmsNormDesc, residual_inout),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatCommRmsNormDesc, norm_weight),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("k16_output"),
        offset_of!(ffi::OnecatCommRmsNormDesc, k16_output),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatCommRmsNormDesc, num_tokens),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatCommRmsNormDesc, hidden_size),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatCommRmsNormDesc, eps),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("gemma_style"),
        offset_of!(ffi::OnecatCommRmsNormDesc, gemma_style),
    ),
    (
        "OnecatCommRmsNormDesc",
        Some("recv_only"),
        offset_of!(ffi::OnecatCommRmsNormDesc, recv_only),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        None,
        size_of::<ffi::OnecatCommSegmentRmsDesc>(),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("hidden_inout"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, hidden_inout),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("residual_inout"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, residual_inout),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("gate"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, gate),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, norm_weight),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("modulation"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, modulation),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("row_slots"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, row_slots),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, num_tokens),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, hidden_size),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("prefix"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, prefix),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("eps"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, eps),
    ),
    (
        "OnecatCommSegmentRmsDesc",
        Some("sp_residual"),
        offset_of!(ffi::OnecatCommSegmentRmsDesc, sp_residual),
    ),
    (
        "OnecatCommSandwichNormDesc",
        None,
        size_of::<ffi::OnecatCommSandwichNormDesc>(),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("hidden_inout"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, hidden_inout),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("residual_inout"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, residual_inout),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("post_norm_weight"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, post_norm_weight),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("next_norm_weight"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, next_norm_weight),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("k16_output"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, k16_output),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, num_tokens),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, hidden_size),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("post_eps"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, post_eps),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("next_eps"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, next_eps),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("post_gemma_style"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, post_gemma_style),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("next_gemma_style"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, next_gemma_style),
    ),
    (
        "OnecatCommSandwichNormDesc",
        Some("recv_only"),
        offset_of!(ffi::OnecatCommSandwichNormDesc, recv_only),
    ),
    (
        "OnecatCommWideResDesc",
        None,
        size_of::<ffi::OnecatCommWideResDesc>(),
    ),
    (
        "OnecatCommWideResDesc",
        Some("streams_in"),
        offset_of!(ffi::OnecatCommWideResDesc, streams_in),
    ),
    (
        "OnecatCommWideResDesc",
        Some("streams_out"),
        offset_of!(ffi::OnecatCommWideResDesc, streams_out),
    ),
    (
        "OnecatCommWideResDesc",
        Some("update_partial"),
        offset_of!(ffi::OnecatCommWideResDesc, update_partial),
    ),
    (
        "OnecatCommWideResDesc",
        Some("write_logit"),
        offset_of!(ffi::OnecatCommWideResDesc, write_logit),
    ),
    (
        "OnecatCommWideResDesc",
        Some("retention_logit"),
        offset_of!(ffi::OnecatCommWideResDesc, retention_logit),
    ),
    (
        "OnecatCommWideResDesc",
        Some("read_logit1"),
        offset_of!(ffi::OnecatCommWideResDesc, read_logit1),
    ),
    (
        "OnecatCommWideResDesc",
        Some("norm_weight1"),
        offset_of!(ffi::OnecatCommWideResDesc, norm_weight1),
    ),
    (
        "OnecatCommWideResDesc",
        Some("out1"),
        offset_of!(ffi::OnecatCommWideResDesc, out1),
    ),
    (
        "OnecatCommWideResDesc",
        Some("read_logit2"),
        offset_of!(ffi::OnecatCommWideResDesc, read_logit2),
    ),
    (
        "OnecatCommWideResDesc",
        Some("norm_weight2"),
        offset_of!(ffi::OnecatCommWideResDesc, norm_weight2),
    ),
    (
        "OnecatCommWideResDesc",
        Some("out2"),
        offset_of!(ffi::OnecatCommWideResDesc, out2),
    ),
    (
        "OnecatCommWideResDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatCommWideResDesc, num_tokens),
    ),
    (
        "OnecatCommWideResDesc",
        Some("num_streams"),
        offset_of!(ffi::OnecatCommWideResDesc, num_streams),
    ),
    (
        "OnecatCommWideResDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatCommWideResDesc, hidden_size),
    ),
    (
        "OnecatCommWideResDesc",
        Some("max_forget"),
        offset_of!(ffi::OnecatCommWideResDesc, max_forget),
    ),
    (
        "OnecatCommWideResDesc",
        Some("eps1"),
        offset_of!(ffi::OnecatCommWideResDesc, eps1),
    ),
    (
        "OnecatCommWideResDesc",
        Some("eps2"),
        offset_of!(ffi::OnecatCommWideResDesc, eps2),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        None,
        size_of::<ffi::OnecatCommMoeRouteSumRmsNormDesc>(),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("down_f32"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, down_f32),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, expert_ids),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, expert_weights),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, norm_weight),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("output"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, output),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, num_tokens),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, num_experts),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, top_k),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, hidden_size),
    ),
    (
        "OnecatCommMoeRouteSumRmsNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatCommMoeRouteSumRmsNormDesc, eps),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        None,
        size_of::<ffi::OnecatP2pArConvRmsNormDesc>(),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("partial"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, partial),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("delta"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, delta),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("base"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, base),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("residual_f32"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, residual_f32),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, norm_weight),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("row_scales"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, row_scales),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("out_norm"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, out_norm),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("out_res_f32"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, out_res_f32),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, num_tokens),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, hidden_size),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, block_size),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("d_stride0"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, d_stride0),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("d_stride1"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, d_stride1),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("residual_scale"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, residual_scale),
    ),
    (
        "OnecatP2pArConvRmsNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatP2pArConvRmsNormDesc, eps),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        None,
        size_of::<ffi::OnecatQkNormRopeKvDesc>(),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("q"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, q),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("k"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, k),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("v"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, v),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("q_norm_w"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, q_norm_w),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("k_norm_w"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, k_norm_w),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, cos_sin_cache),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("positions"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, positions),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("slot_mapping"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, slot_mapping),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, k_cache),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, v_cache),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, k_scales),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, v_scales),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, num_tokens),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, num_q_heads),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, num_kv_heads),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, head_dim),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("rotary_dim"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, rotary_dim),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, block_size),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("rms_eps"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, rms_eps),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("gemma_norm"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, gemma_norm),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("neox_style"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, neox_style),
    ),
    (
        "OnecatQkNormRopeKvDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatQkNormRopeKvDesc, kv_codec),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        None,
        size_of::<ffi::OnecatQkNormMropeKvDesc>(),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("q"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, q),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("k"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, k),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("v"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, v),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("q_norm_w"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, q_norm_w),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("k_norm_w"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, k_norm_w),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, cos_sin_cache),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("mrope_positions"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, mrope_positions),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("slot_mapping"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, slot_mapping),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, k_cache),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, v_cache),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, k_scales),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, v_scales),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("rope_theta"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, rope_theta),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("mrope_section"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, mrope_section),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, num_tokens),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, num_q_heads),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, num_kv_heads),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, head_dim),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("rotary_dim"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, rotary_dim),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("qkv_stride"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, qkv_stride),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("kv_block_size"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, kv_block_size),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("eps"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, eps),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, kv_codec),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("gemma_norm"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, gemma_norm),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("neox_style"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, neox_style),
    ),
    (
        "OnecatQkNormMropeKvDesc",
        Some("interleaved_mrope"),
        offset_of!(ffi::OnecatQkNormMropeKvDesc, interleaved_mrope),
    ),
    (
        "OnecatPagedAttnDesc",
        None,
        size_of::<ffi::OnecatPagedAttnDesc>(),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("q"),
        offset_of!(ffi::OnecatPagedAttnDesc, q),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatPagedAttnDesc, k_cache),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatPagedAttnDesc, v_cache),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatPagedAttnDesc, k_scales),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatPagedAttnDesc, v_scales),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatPagedAttnDesc, block_table),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatPagedAttnDesc, seq_lens),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatPagedAttnDesc, query_start_loc),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("output"),
        offset_of!(ffi::OnecatPagedAttnDesc, output),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatPagedAttnDesc, workspace),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatPagedAttnDesc, workspace_bytes),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatPagedAttnDesc, num_seqs),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatPagedAttnDesc, num_tokens),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("max_q_len"),
        offset_of!(ffi::OnecatPagedAttnDesc, max_q_len),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("max_kv_len"),
        offset_of!(ffi::OnecatPagedAttnDesc, max_kv_len),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatPagedAttnDesc, max_blocks_per_seq),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatPagedAttnDesc, num_q_heads),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatPagedAttnDesc, num_kv_heads),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatPagedAttnDesc, head_dim),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatPagedAttnDesc, block_size),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("sliding_window"),
        offset_of!(ffi::OnecatPagedAttnDesc, sliding_window),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatPagedAttnDesc, softmax_scale),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatPagedAttnDesc, kv_codec),
    ),
    (
        "OnecatPagedAttnDesc",
        Some("is_causal"),
        offset_of!(ffi::OnecatPagedAttnDesc, is_causal),
    ),
    (
        "OnecatQsaScorerDesc",
        None,
        size_of::<ffi::OnecatQsaScorerDesc>(),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("q_idx"),
        offset_of!(ffi::OnecatQsaScorerDesc, q_idx),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("k_idx_cache"),
        offset_of!(ffi::OnecatQsaScorerDesc, k_idx_cache),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatQsaScorerDesc, block_table),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatQsaScorerDesc, token_to_seq),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatQsaScorerDesc, seq_lens),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("out_scores"),
        offset_of!(ffi::OnecatQsaScorerDesc, out_scores),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("out_topk_indices"),
        offset_of!(ffi::OnecatQsaScorerDesc, out_topk_indices),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatQsaScorerDesc, num_rows),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatQsaScorerDesc, idx_heads),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("idx_dim"),
        offset_of!(ffi::OnecatQsaScorerDesc, idx_dim),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("page_size"),
        offset_of!(ffi::OnecatQsaScorerDesc, page_size),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("max_pages"),
        offset_of!(ffi::OnecatQsaScorerDesc, max_pages),
    ),
    (
        "OnecatQsaScorerDesc",
        Some("topk"),
        offset_of!(ffi::OnecatQsaScorerDesc, topk),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        None,
        size_of::<ffi::OnecatQsaSparseAttnDesc>(),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("q"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, q),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, k_cache),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, v_cache),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, k_scales),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, v_scales),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, block_table),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("topk_pages"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, topk_pages),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, token_to_seq),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, seq_lens),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("query_positions"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, query_positions),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("output"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, output),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, workspace),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, workspace_bytes),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, num_seqs),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, num_tokens),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("topk_num_pages"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, topk_num_pages),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, max_blocks_per_seq),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, num_q_heads),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, num_kv_heads),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, head_dim),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, block_size),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, softmax_scale),
    ),
    (
        "OnecatQsaSparseAttnDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatQsaSparseAttnDesc, kv_codec),
    ),
    (
        "OnecatQsaPreIndexDesc",
        None,
        size_of::<ffi::OnecatQsaPreIndexDesc>(),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("qk_raw"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, qk_raw),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("q_norm_w"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, q_norm_w),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("k_norm_w"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, k_norm_w),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, cos_sin_cache),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("positions"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, positions),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, query_start_loc),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, block_table),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, state_slots),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("out_state_slots"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, out_state_slots),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("raw_k_ring"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, raw_k_ring),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("k_idx_cache"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, k_idx_cache),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("q_idx_out"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, q_idx_out),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, num_seqs),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, num_tokens),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, idx_heads),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("idx_dim"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, idx_dim),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("rotary_dim"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, rotary_dim),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("page_size_idx"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, page_size_idx),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("max_pages"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, max_pages),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("rms_eps"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, rms_eps),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("compute_q"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, compute_q),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("write_ring"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, write_ring),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("idx_codec"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, idx_codec),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("idx_shard_rank"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, idx_shard_rank),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("idx_shard_count"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, idx_shard_count),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("rope_positions"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, rope_positions),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("mrope_positions"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, mrope_positions),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("mrope_section"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, mrope_section),
    ),
    (
        "OnecatQsaPreIndexDesc",
        Some("interleaved_mrope"),
        offset_of!(ffi::OnecatQsaPreIndexDesc, interleaved_mrope),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        None,
        size_of::<ffi::OnecatQsaTopkPagesDesc>(),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("scores"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, scores),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, token_to_seq),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("query_positions"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, query_positions),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, seq_lens),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("out_topk_pages"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, out_topk_pages),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, num_seqs),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, num_tokens),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("max_pages"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, max_pages),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("page_size_idx"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, page_size_idx),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, block_size),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("topk_num_pages"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, topk_num_pages),
    ),
    (
        "OnecatQsaTopkPagesDesc",
        Some("min_sparse_kv_len"),
        offset_of!(ffi::OnecatQsaTopkPagesDesc, min_sparse_kv_len),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        None,
        size_of::<ffi::OnecatQsaDenseDecodeDesc>(),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("q"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, q),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, k_cache),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, v_cache),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, block_table),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, token_to_seq),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, seq_lens),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("query_positions"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, query_positions),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("q_gate"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, q_gate),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("output"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, output),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, workspace),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, workspace_bytes),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, num_seqs),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, num_tokens),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, max_blocks_per_seq),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, num_q_heads),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, num_kv_heads),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, block_size),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, softmax_scale),
    ),
    (
        "OnecatQsaDenseDecodeDesc",
        Some("max_dense_kv_len"),
        offset_of!(ffi::OnecatQsaDenseDecodeDesc, max_dense_kv_len),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        None,
        size_of::<ffi::OnecatSpecPagedGqaDesc>(),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("q"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, q),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, k_cache),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, v_cache),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, block_table),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, seq_lens),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("output"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, output),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, workspace),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, workspace_bytes),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("split_counters"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, split_counters),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("split_counter_slots"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, split_counter_slots),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, num_seqs),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, max_blocks_per_seq),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, num_q_heads),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, num_kv_heads),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, block_size),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("sliding_window"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, sliding_window),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, softmax_scale),
    ),
    (
        "OnecatSpecPagedGqaDesc",
        Some("is_causal"),
        offset_of!(ffi::OnecatSpecPagedGqaDesc, is_causal),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        None,
        size_of::<ffi::OnecatQsaFusedPrepDesc>(),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("q"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, q),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("k"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, k),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("v"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, v),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("q_norm_w"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, q_norm_w),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("k_norm_w"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, k_norm_w),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, cos_sin_cache),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("positions"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, positions),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("slot_mapping"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, slot_mapping),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, k_cache),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, v_cache),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("qk_raw"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, qk_raw),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("idx_q_norm_w"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, idx_q_norm_w),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("idx_k_norm_w"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, idx_k_norm_w),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, query_start_loc),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, block_table),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, state_slots),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("out_state_slots"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, out_state_slots),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("raw_k_ring"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, raw_k_ring),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("k_idx_cache"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, k_idx_cache),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("q_idx_out"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, q_idx_out),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, num_seqs),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, num_tokens),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, num_q_heads),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, num_kv_heads),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, idx_heads),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("page_size_idx"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, page_size_idx),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("max_pages"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, max_pages),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("rms_eps"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, rms_eps),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("gemma_norm"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, gemma_norm),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("compute_q"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, compute_q),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("idx_codec"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, idx_codec),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("idx_shard_rank"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, idx_shard_rank),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("idx_shard_count"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, idx_shard_count),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("rope_positions"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, rope_positions),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("mrope_section"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, mrope_section),
    ),
    (
        "OnecatQsaFusedPrepDesc",
        Some("interleaved_mrope"),
        offset_of!(ffi::OnecatQsaFusedPrepDesc, interleaved_mrope),
    ),
    (
        "OnecatQsaRingSlot",
        None,
        size_of::<ffi::OnecatQsaRingSlot>(),
    ),
    (
        "OnecatQsaRingSlot",
        Some("rows"),
        offset_of!(ffi::OnecatQsaRingSlot, rows),
    ),
    (
        "OnecatQsaRingSlot",
        Some("group_start"),
        offset_of!(ffi::OnecatQsaRingSlot, group_start),
    ),
    (
        "OnecatQsaRingSlot",
        Some("pad"),
        offset_of!(ffi::OnecatQsaRingSlot, pad),
    ),
    (
        "OnecatQsaShardSelectDesc",
        None,
        size_of::<ffi::OnecatQsaShardSelectDesc>(),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("q_idx"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, q_idx),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("k_idx_shard"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, k_idx_shard),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, block_table),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, token_to_seq),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("query_positions"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, query_positions),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, seq_lens),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("seq_lens_cb"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, seq_lens_cb),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("scores"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, scores),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("local_pairs"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, local_pairs),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("gathered_pairs"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, gathered_pairs),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("out_topk_pages"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, out_topk_pages),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, num_seqs),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, num_rows),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("max_pages"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, max_pages),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, block_size),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("topk_num_pages"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, topk_num_pages),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("min_sparse_kv_len"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, min_sparse_kv_len),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("shard_rank"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, shard_rank),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("shard_count"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, shard_count),
    ),
    (
        "OnecatQsaShardSelectDesc",
        Some("idx_codec"),
        offset_of!(ffi::OnecatQsaShardSelectDesc, idx_codec),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        None,
        size_of::<ffi::OnecatSpecCtxKvWriteDesc>(),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("ctx_kv_all"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, ctx_kv_all),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("k_norm_ptrs"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, k_norm_ptrs),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("k_cache_ptrs"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, k_cache_ptrs),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("v_cache_ptrs"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, v_cache_ptrs),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, cos_sin_cache),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("positions"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, positions),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("slot_mapping"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, slot_mapping),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("num_layers"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, num_layers),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, num_tokens),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, num_kv_heads),
    ),
    (
        "OnecatSpecCtxKvWriteDesc",
        Some("rms_eps"),
        offset_of!(ffi::OnecatSpecCtxKvWriteDesc, rms_eps),
    ),
    (
        "OnecatMlaIndexerDesc",
        None,
        size_of::<ffi::OnecatMlaIndexerDesc>(),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("q_idx"),
        offset_of!(ffi::OnecatMlaIndexerDesc, q_idx),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("k_idx_cache"),
        offset_of!(ffi::OnecatMlaIndexerDesc, k_idx_cache),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("q_weights"),
        offset_of!(ffi::OnecatMlaIndexerDesc, q_weights),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaIndexerDesc, block_table),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaIndexerDesc, token_to_seq),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatMlaIndexerDesc, seq_lens),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("out_scores"),
        offset_of!(ffi::OnecatMlaIndexerDesc, out_scores),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("out_topk_indices"),
        offset_of!(ffi::OnecatMlaIndexerDesc, out_topk_indices),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatMlaIndexerDesc, num_rows),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatMlaIndexerDesc, idx_heads),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("idx_dim"),
        offset_of!(ffi::OnecatMlaIndexerDesc, idx_dim),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("page_size"),
        offset_of!(ffi::OnecatMlaIndexerDesc, page_size),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("max_pages"),
        offset_of!(ffi::OnecatMlaIndexerDesc, max_pages),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("max_kv_len"),
        offset_of!(ffi::OnecatMlaIndexerDesc, max_kv_len),
    ),
    (
        "OnecatMlaIndexerDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaIndexerDesc, topk),
    ),
    (
        "OnecatRopeTailDesc",
        None,
        size_of::<ffi::OnecatRopeTailDesc>(),
    ),
    (
        "OnecatRopeTailDesc",
        Some("x_inout"),
        offset_of!(ffi::OnecatRopeTailDesc, x_inout),
    ),
    (
        "OnecatRopeTailDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatRopeTailDesc, cos_sin_cache),
    ),
    (
        "OnecatRopeTailDesc",
        Some("positions"),
        offset_of!(ffi::OnecatRopeTailDesc, positions),
    ),
    (
        "OnecatRopeTailDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatRopeTailDesc, num_tokens),
    ),
    (
        "OnecatRopeTailDesc",
        Some("num_heads"),
        offset_of!(ffi::OnecatRopeTailDesc, num_heads),
    ),
    (
        "OnecatRopeTailDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatRopeTailDesc, head_dim),
    ),
    (
        "OnecatRopeTailDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatRopeTailDesc, max_position),
    ),
    (
        "OnecatRopeTailDesc",
        Some("pos_offset"),
        offset_of!(ffi::OnecatRopeTailDesc, pos_offset),
    ),
    (
        "OnecatRopeTailDesc",
        Some("inverse"),
        offset_of!(ffi::OnecatRopeTailDesc, inverse),
    ),
    (
        "OnecatC2PoolNormDesc",
        None,
        size_of::<ffi::OnecatC2PoolNormDesc>(),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("kv_fp32"),
        offset_of!(ffi::OnecatC2PoolNormDesc, kv_fp32),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("score_fp32"),
        offset_of!(ffi::OnecatC2PoolNormDesc, score_fp32),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("norm_w_fp16"),
        offset_of!(ffi::OnecatC2PoolNormDesc, norm_w_fp16),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("positions"),
        offset_of!(ffi::OnecatC2PoolNormDesc, positions),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatC2PoolNormDesc, token_to_seq),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatC2PoolNormDesc, query_start_loc),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatC2PoolNormDesc, state_slots),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("partial_state_fp32"),
        offset_of!(ffi::OnecatC2PoolNormDesc, partial_state_fp32),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatC2PoolNormDesc, out_fp16),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatC2PoolNormDesc, num_seqs),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatC2PoolNormDesc, num_tokens),
    ),
    (
        "OnecatC2PoolNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatC2PoolNormDesc, eps),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        None,
        size_of::<ffi::OnecatPagedLatentWriteDesc>(),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("src_fp16"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, src_fp16),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("kv_cache_fp16"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, kv_cache_fp16),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, block_table),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, token_to_seq),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("positions"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, positions),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, num_tokens),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, max_blocks_per_seq),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, block_size),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("ratio"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, ratio),
    ),
    (
        "OnecatPagedLatentWriteDesc",
        Some("dim"),
        offset_of!(ffi::OnecatPagedLatentWriteDesc, dim),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        None,
        size_of::<ffi::OnecatMlaIndexPartialDesc>(),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("q_idx_fp16"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, q_idx_fp16),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("k_idx_cache_fp16"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, k_idx_cache_fp16),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("q_weights_fp32"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, q_weights_fp32),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, block_table),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, token_to_seq),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, positions),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("out_scores"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, out_scores),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, num_rows),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, idx_heads),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("page_size_comp"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, page_size_comp),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("ratio"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, ratio),
    ),
    (
        "OnecatMlaIndexPartialDesc",
        Some("max_comp_len"),
        offset_of!(ffi::OnecatMlaIndexPartialDesc, max_comp_len),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        None,
        size_of::<ffi::OnecatMlaTopkCausalDesc>(),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("scores"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, scores),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, positions),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("out_topk_i32"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, out_topk_i32),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, num_rows),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("ratio"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, ratio),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("max_comp_len"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, max_comp_len),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("max_pages_cap"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, max_pages_cap),
    ),
    (
        "OnecatMlaTopkCausalDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaTopkCausalDesc, topk),
    ),
    (
        "OnecatMlaAttnDesc",
        None,
        size_of::<ffi::OnecatMlaAttnDesc>(),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("q_fp16"),
        offset_of!(ffi::OnecatMlaAttnDesc, q_fp16),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("win_cache_fp16"),
        offset_of!(ffi::OnecatMlaAttnDesc, win_cache_fp16),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("comp_cache_fp16"),
        offset_of!(ffi::OnecatMlaAttnDesc, comp_cache_fp16),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaAttnDesc, block_table),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaAttnDesc, token_to_seq),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaAttnDesc, positions),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("topk_indices"),
        offset_of!(ffi::OnecatMlaAttnDesc, topk_indices),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("attn_sink_fp32"),
        offset_of!(ffi::OnecatMlaAttnDesc, attn_sink_fp32),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatMlaAttnDesc, cos_sin_cache),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatMlaAttnDesc, max_position),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatMlaAttnDesc, out_fp16),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMlaAttnDesc, workspace),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMlaAttnDesc, workspace_bytes),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaAttnDesc, num_tokens),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatMlaAttnDesc, num_q_heads),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatMlaAttnDesc, head_dim),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaAttnDesc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaAttnDesc, block_size),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("ratio"),
        offset_of!(ffi::OnecatMlaAttnDesc, ratio),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("window_size"),
        offset_of!(ffi::OnecatMlaAttnDesc, window_size),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaAttnDesc, topk),
    ),
    (
        "OnecatMlaAttnDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatMlaAttnDesc, softmax_scale),
    ),
    (
        "OnecatMlaPrepDesc",
        None,
        size_of::<ffi::OnecatMlaPrepDesc>(),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("q_inout"),
        offset_of!(ffi::OnecatMlaPrepDesc, q_inout),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("kv_raw_fp16"),
        offset_of!(ffi::OnecatMlaPrepDesc, kv_raw_fp16),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("kv_norm_w_fp16"),
        offset_of!(ffi::OnecatMlaPrepDesc, kv_norm_w_fp16),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("win_cache_fp16"),
        offset_of!(ffi::OnecatMlaPrepDesc, win_cache_fp16),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatMlaPrepDesc, cos_sin_cache),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaPrepDesc, block_table),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaPrepDesc, token_to_seq),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaPrepDesc, positions),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaPrepDesc, num_tokens),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatMlaPrepDesc, num_q_heads),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatMlaPrepDesc, head_dim),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaPrepDesc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaPrepDesc, block_size),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatMlaPrepDesc, max_position),
    ),
    (
        "OnecatMlaPrepDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatMlaPrepDesc, norm_eps),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        None,
        size_of::<ffi::OnecatSpecDraftPrepDesc>(),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("q_inout"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, q_inout),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("kv_raw_fp16"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, kv_raw_fp16),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("kv_norm_w_fp16"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, kv_norm_w_fp16),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("out_kv_fp16"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, out_kv_fp16),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, cos_sin_cache),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, state_slots),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("positions"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, positions),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("count"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, count),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, num_q_heads),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, head_dim),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("ring_len"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, ring_len),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, max_position),
    ),
    (
        "OnecatSpecDraftPrepDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatSpecDraftPrepDesc, norm_eps),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        None,
        size_of::<ffi::OnecatSpecDraftAttnDesc>(),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("q_fp16"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, q_fp16),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("ring_fp16"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, ring_fp16),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("query_kv_fp16"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, query_kv_fp16),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, state_slots),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("anchor_positions"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, anchor_positions),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("attn_sink_fp32"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, attn_sink_fp32),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, cos_sin_cache),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, out_fp16),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, num_seqs),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, block_size),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("ring_len"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, ring_len),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, num_q_heads),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, head_dim),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, max_position),
    ),
    (
        "OnecatSpecDraftAttnDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatSpecDraftAttnDesc, softmax_scale),
    ),
    (
        "OnecatGemmFp16Desc",
        None,
        size_of::<ffi::OnecatGemmFp16Desc>(),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("a"),
        offset_of!(ffi::OnecatGemmFp16Desc, a),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("b"),
        offset_of!(ffi::OnecatGemmFp16Desc, b),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("bias"),
        offset_of!(ffi::OnecatGemmFp16Desc, bias),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("c"),
        offset_of!(ffi::OnecatGemmFp16Desc, c),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16Desc, m),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("n"),
        offset_of!(ffi::OnecatGemmFp16Desc, n),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16Desc, k),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("alpha"),
        offset_of!(ffi::OnecatGemmFp16Desc, alpha),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("beta"),
        offset_of!(ffi::OnecatGemmFp16Desc, beta),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("out_fp32"),
        offset_of!(ffi::OnecatGemmFp16Desc, out_fp32),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("accumulate_fp32"),
        offset_of!(ffi::OnecatGemmFp16Desc, accumulate_fp32),
    ),
    (
        "OnecatGemmFp16Desc",
        Some("row_invariant"),
        offset_of!(ffi::OnecatGemmFp16Desc, row_invariant),
    ),
    (
        "OnecatGemmNvfp4Desc",
        None,
        size_of::<ffi::OnecatGemmNvfp4Desc>(),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("input"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, input),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("weight_codes"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, weight_codes),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("weight_scales"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, weight_scales),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("global_scale"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, global_scale),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("global_scale_host"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, global_scale_host),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("bias"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, bias),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("output"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, output),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, workspace),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, workspace_bytes),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("m"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, m),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("n"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, n),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("k"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, k),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("layout"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, layout),
    ),
    (
        "OnecatGemmNvfp4Desc",
        Some("fuse_silu_mul"),
        offset_of!(ffi::OnecatGemmNvfp4Desc, fuse_silu_mul),
    ),
    (
        "OnecatDequantNvfp4Desc",
        None,
        size_of::<ffi::OnecatDequantNvfp4Desc>(),
    ),
    (
        "OnecatDequantNvfp4Desc",
        Some("weight_codes"),
        offset_of!(ffi::OnecatDequantNvfp4Desc, weight_codes),
    ),
    (
        "OnecatDequantNvfp4Desc",
        Some("weight_scales"),
        offset_of!(ffi::OnecatDequantNvfp4Desc, weight_scales),
    ),
    (
        "OnecatDequantNvfp4Desc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatDequantNvfp4Desc, out_fp16),
    ),
    (
        "OnecatDequantNvfp4Desc",
        Some("global_scale"),
        offset_of!(ffi::OnecatDequantNvfp4Desc, global_scale),
    ),
    (
        "OnecatDequantNvfp4Desc",
        Some("n"),
        offset_of!(ffi::OnecatDequantNvfp4Desc, n),
    ),
    (
        "OnecatDequantNvfp4Desc",
        Some("k"),
        offset_of!(ffi::OnecatDequantNvfp4Desc, k),
    ),
    (
        "OnecatDequantNvfp4Desc",
        Some("layout"),
        offset_of!(ffi::OnecatDequantNvfp4Desc, layout),
    ),
    (
        "OnecatGemmFp8Desc",
        None,
        size_of::<ffi::OnecatGemmFp8Desc>(),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("input"),
        offset_of!(ffi::OnecatGemmFp8Desc, input),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("weight_codes"),
        offset_of!(ffi::OnecatGemmFp8Desc, weight_codes),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("weight_scales"),
        offset_of!(ffi::OnecatGemmFp8Desc, weight_scales),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("bias"),
        offset_of!(ffi::OnecatGemmFp8Desc, bias),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("output"),
        offset_of!(ffi::OnecatGemmFp8Desc, output),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatGemmFp8Desc, workspace),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatGemmFp8Desc, workspace_bytes),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp8Desc, m),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("n"),
        offset_of!(ffi::OnecatGemmFp8Desc, n),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp8Desc, k),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("block_n"),
        offset_of!(ffi::OnecatGemmFp8Desc, block_n),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("block_k"),
        offset_of!(ffi::OnecatGemmFp8Desc, block_k),
    ),
    (
        "OnecatGemmFp8Desc",
        Some("layout"),
        offset_of!(ffi::OnecatGemmFp8Desc, layout),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        None,
        size_of::<ffi::OnecatQuantizeNvfp4Desc>(),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        Some("src_fp16"),
        offset_of!(ffi::OnecatQuantizeNvfp4Desc, src_fp16),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        Some("row_indices"),
        offset_of!(ffi::OnecatQuantizeNvfp4Desc, row_indices),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        Some("out_codes"),
        offset_of!(ffi::OnecatQuantizeNvfp4Desc, out_codes),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        Some("out_scales"),
        offset_of!(ffi::OnecatQuantizeNvfp4Desc, out_scales),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        Some("num_rows"),
        offset_of!(ffi::OnecatQuantizeNvfp4Desc, num_rows),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        Some("k"),
        offset_of!(ffi::OnecatQuantizeNvfp4Desc, k),
    ),
    (
        "OnecatQuantizeNvfp4Desc",
        Some("global_scale"),
        offset_of!(ffi::OnecatQuantizeNvfp4Desc, global_scale),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        None,
        size_of::<ffi::OnecatBoundedLmHeadDesc>(),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("x_fp16"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, x_fp16),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("w_fp16"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, w_fp16),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("w_i8"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, w_i8),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("s_g128_fp16"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, s_g128_fp16),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("e_row_l2"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, e_row_l2),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("gather_packed"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, gather_packed),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, workspace),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, workspace_bytes),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("out_packed"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, out_packed),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("tp_size"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, tp_size),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("m"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, m),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("n_local"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, n_local),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("k"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, k),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("vocab_offset"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, vocab_offset),
    ),
    (
        "OnecatBoundedLmHeadDesc",
        Some("unpadded_vocab_size"),
        offset_of!(ffi::OnecatBoundedLmHeadDesc, unpadded_vocab_size),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        None,
        size_of::<ffi::OnecatNvfp4Qpn2ExDesc>(),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("a_fp16"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, a_fp16),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("a_k16"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, a_k16),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("w_codes"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, w_codes),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("w_scales"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, w_scales),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("global_scale"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, global_scale),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, out_fp16),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("out_k16"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, out_k16),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, workspace),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, workspace_bytes),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("m"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, m),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("n"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, n),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("k"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, k),
    ),
    (
        "OnecatNvfp4Qpn2ExDesc",
        Some("fuse_silu_mul"),
        offset_of!(ffi::OnecatNvfp4Qpn2ExDesc, fuse_silu_mul),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        None,
        size_of::<ffi::OnecatNvfp4DirectPushDesc>(),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("a_fp16"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, a_fp16),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("a_k16"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, a_k16),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("w_codes"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, w_codes),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("w_scales"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, w_scales),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("global_scale"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, global_scale),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, out_fp16),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, workspace),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, workspace_bytes),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("m"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, m),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("n"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, n),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("k"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, k),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("slot0_peer0"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, slot0_peer0),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("slot0_peer1"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, slot0_peer1),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("slot0_peer2"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, slot0_peer2),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("slot1_peer0"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, slot1_peer0),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("slot1_peer1"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, slot1_peer1),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("slot1_peer2"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, slot1_peer2),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("push_gen"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, push_gen),
    ),
    (
        "OnecatNvfp4DirectPushDesc",
        Some("push_world_size"),
        offset_of!(ffi::OnecatNvfp4DirectPushDesc, push_world_size),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        None,
        size_of::<ffi::OnecatGemmFp16HmmaDesc>(),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("a"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, a),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("b"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, b),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("c"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, c),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, workspace),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, workspace_bytes),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, m),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("n"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, n),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, k),
    ),
    (
        "OnecatGemmFp16HmmaDesc",
        Some("alpha"),
        offset_of!(ffi::OnecatGemmFp16HmmaDesc, alpha),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        None,
        size_of::<ffi::OnecatGemmFp16MultiDesc>(),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("a"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, a),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("weights"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, weights),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("outputs"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, outputs),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("n_list"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, n_list),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("num_outs"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, num_outs),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("w_tail16"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, w_tail16),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("out_tail16"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, out_tail16),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, m),
    ),
    (
        "OnecatGemmFp16MultiDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16MultiDesc, k),
    ),
    (
        "OnecatGemmFp16StackDesc",
        None,
        size_of::<ffi::OnecatGemmFp16StackDesc>(),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("a"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, a),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("weights"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, weights),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("outputs"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, outputs),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("weight_rows"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, weight_rows),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("num_weights"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, num_weights),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, m),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, k),
    ),
    (
        "OnecatGemmFp16StackDesc",
        Some("shape"),
        offset_of!(ffi::OnecatGemmFp16StackDesc, shape),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        None,
        size_of::<ffi::OnecatGemmFp16M8PackedDesc>(),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("a"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, a),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("w_packed"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, w_packed),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("c"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, c),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("outputs"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, outputs),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("n_list"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, n_list),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("num_outs"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, num_outs),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, m),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("n"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, n),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, k),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("tile"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, tile),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("warps"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, warps),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("alpha"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, alpha),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("beta"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, beta),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("clamp_limit"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, clamp_limit),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("a_row_stride"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, a_row_stride),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("out_fp32"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, out_fp32),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("a1"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, a1),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("k0"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, k0),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("k1"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, k1),
    ),
    (
        "OnecatGemmFp16M8PackedDesc",
        Some("a1_row_stride"),
        offset_of!(ffi::OnecatGemmFp16M8PackedDesc, a1_row_stride),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        None,
        size_of::<ffi::OnecatGemmFp16RowsDesc>(),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("a"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, a),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("a1"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, a1),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("weights"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, weights),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("weight1"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, weight1),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("outputs"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, outputs),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("weight_rows"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, weight_rows),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("n_list"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, n_list),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("num_outs"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, num_outs),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, m),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, k),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("k0"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, k0),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("split_a"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, split_a),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("a_row_stride"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, a_row_stride),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("a1_row_stride"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, a1_row_stride),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("out_fp32"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, out_fp32),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("shape"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, shape),
    ),
    (
        "OnecatGemmFp16RowsDesc",
        Some("clamp_limit"),
        offset_of!(ffi::OnecatGemmFp16RowsDesc, clamp_limit),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        None,
        size_of::<ffi::OnecatNvfp4QkvzBaDesc>(),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("a_fp16"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, a_fp16),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("qkvz_codes"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, qkvz_codes),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("qkvz_scales"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, qkvz_scales),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("qkvz_global_scale"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, qkvz_global_scale),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("ba_fp16_weight"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, ba_fp16_weight),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("out_qkvz"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, out_qkvz),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("out_ba"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, out_ba),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("m"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, m),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("n_qkvz"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, n_qkvz),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("n_ba"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, n_ba),
    ),
    (
        "OnecatNvfp4QkvzBaDesc",
        Some("k"),
        offset_of!(ffi::OnecatNvfp4QkvzBaDesc, k),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        None,
        size_of::<ffi::OnecatNvfp4Qpn2Split4Desc>(),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("a_fp16"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, a_fp16),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("a_k16"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, a_k16),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("w_codes"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, w_codes),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("w_scales"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, w_scales),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("global_scale"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, global_scale),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("out0"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, out0),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("out1"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, out1),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("out2"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, out2),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("out3"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, out3),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("w0"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, w0),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("w1"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, w1),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("w2"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, w2),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("w3"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, w3),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, workspace),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, workspace_bytes),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("m"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, m),
    ),
    (
        "OnecatNvfp4Qpn2Split4Desc",
        Some("k"),
        offset_of!(ffi::OnecatNvfp4Qpn2Split4Desc, k),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        None,
        size_of::<ffi::OnecatNvfp4ArgmaxRemapDesc>(),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("a_fp16"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, a_fp16),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("w_codes"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, w_codes),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("w_scales"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, w_scales),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("global_scale"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, global_scale),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("vocab_map"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, vocab_map),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("out_packed"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, out_packed),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, workspace),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, workspace_bytes),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("n"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, n),
    ),
    (
        "OnecatNvfp4ArgmaxRemapDesc",
        Some("k"),
        offset_of!(ffi::OnecatNvfp4ArgmaxRemapDesc, k),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        None,
        size_of::<ffi::OnecatGemmInt8Qpn8Desc>(),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("a"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, a),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("codes"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, codes),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("scales_f16"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, scales_f16),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("outputs"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, outputs),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("n_list"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, n_list),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("num_outs"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, num_outs),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("ba_weight"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, ba_weight),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("b_out"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, b_out),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("a_out"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, a_out),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("ba_n"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, ba_n),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("m"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, m),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("k"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, k),
    ),
    (
        "OnecatGemmInt8Qpn8Desc",
        Some("alpha"),
        offset_of!(ffi::OnecatGemmInt8Qpn8Desc, alpha),
    ),
    (
        "OnecatLmHeadQpnDesc",
        None,
        size_of::<ffi::OnecatLmHeadQpnDesc>(),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("input"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, input),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("codes"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, codes),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("scales_f16"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, scales_f16),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("fp16_weight"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, fp16_weight),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("hot_ids"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, hot_ids),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("out_vals"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, out_vals),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("out_ids"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, out_ids),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("m"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, m),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("n"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, n),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("k"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, k),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("vocab_offset"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, vocab_offset),
    ),
    (
        "OnecatLmHeadQpnDesc",
        Some("unpadded_vocab_size"),
        offset_of!(ffi::OnecatLmHeadQpnDesc, unpadded_vocab_size),
    ),
    (
        "OnecatGemmWna16Desc",
        None,
        size_of::<ffi::OnecatGemmWna16Desc>(),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("input"),
        offset_of!(ffi::OnecatGemmWna16Desc, input),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("qweight"),
        offset_of!(ffi::OnecatGemmWna16Desc, qweight),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("scales"),
        offset_of!(ffi::OnecatGemmWna16Desc, scales),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("qzeros"),
        offset_of!(ffi::OnecatGemmWna16Desc, qzeros),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("bias"),
        offset_of!(ffi::OnecatGemmWna16Desc, bias),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("output"),
        offset_of!(ffi::OnecatGemmWna16Desc, output),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatGemmWna16Desc, workspace),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatGemmWna16Desc, workspace_bytes),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("m"),
        offset_of!(ffi::OnecatGemmWna16Desc, m),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("n"),
        offset_of!(ffi::OnecatGemmWna16Desc, n),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("k"),
        offset_of!(ffi::OnecatGemmWna16Desc, k),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("bits"),
        offset_of!(ffi::OnecatGemmWna16Desc, bits),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("group_size"),
        offset_of!(ffi::OnecatGemmWna16Desc, group_size),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("has_zero_point"),
        offset_of!(ffi::OnecatGemmWna16Desc, has_zero_point),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("zeros_are_fp16"),
        offset_of!(ffi::OnecatGemmWna16Desc, zeros_are_fp16),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("fuse_silu_mul"),
        offset_of!(ffi::OnecatGemmWna16Desc, fuse_silu_mul),
    ),
    (
        "OnecatGemmWna16Desc",
        Some("layout"),
        offset_of!(ffi::OnecatGemmWna16Desc, layout),
    ),
    (
        "OnecatDequantWna16Desc",
        None,
        size_of::<ffi::OnecatDequantWna16Desc>(),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("qweight"),
        offset_of!(ffi::OnecatDequantWna16Desc, qweight),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("scales"),
        offset_of!(ffi::OnecatDequantWna16Desc, scales),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("qzeros"),
        offset_of!(ffi::OnecatDequantWna16Desc, qzeros),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatDequantWna16Desc, out_fp16),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("n"),
        offset_of!(ffi::OnecatDequantWna16Desc, n),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("k"),
        offset_of!(ffi::OnecatDequantWna16Desc, k),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("bits"),
        offset_of!(ffi::OnecatDequantWna16Desc, bits),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("group_size"),
        offset_of!(ffi::OnecatDequantWna16Desc, group_size),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("has_zero_point"),
        offset_of!(ffi::OnecatDequantWna16Desc, has_zero_point),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("zeros_are_fp16"),
        offset_of!(ffi::OnecatDequantWna16Desc, zeros_are_fp16),
    ),
    (
        "OnecatDequantWna16Desc",
        Some("layout"),
        offset_of!(ffi::OnecatDequantWna16Desc, layout),
    ),
    (
        "OnecatGemmGgufDesc",
        None,
        size_of::<ffi::OnecatGemmGgufDesc>(),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("input"),
        offset_of!(ffi::OnecatGemmGgufDesc, input),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("weight"),
        offset_of!(ffi::OnecatGemmGgufDesc, weight),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("bias"),
        offset_of!(ffi::OnecatGemmGgufDesc, bias),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("output"),
        offset_of!(ffi::OnecatGemmGgufDesc, output),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatGemmGgufDesc, workspace),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatGemmGgufDesc, workspace_bytes),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmGgufDesc, m),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("n"),
        offset_of!(ffi::OnecatGemmGgufDesc, n),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmGgufDesc, k),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("ggml_type"),
        offset_of!(ffi::OnecatGemmGgufDesc, ggml_type),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("input_is_q8_1"),
        offset_of!(ffi::OnecatGemmGgufDesc, input_is_q8_1),
    ),
    (
        "OnecatGemmGgufDesc",
        Some("fuse_silu_mul"),
        offset_of!(ffi::OnecatGemmGgufDesc, fuse_silu_mul),
    ),
    (
        "OnecatGemmBf16Desc",
        None,
        size_of::<ffi::OnecatGemmBf16Desc>(),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("input"),
        offset_of!(ffi::OnecatGemmBf16Desc, input),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("weight"),
        offset_of!(ffi::OnecatGemmBf16Desc, weight),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("bias"),
        offset_of!(ffi::OnecatGemmBf16Desc, bias),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("output"),
        offset_of!(ffi::OnecatGemmBf16Desc, output),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatGemmBf16Desc, workspace),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatGemmBf16Desc, workspace_bytes),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("m"),
        offset_of!(ffi::OnecatGemmBf16Desc, m),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("n"),
        offset_of!(ffi::OnecatGemmBf16Desc, n),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("k"),
        offset_of!(ffi::OnecatGemmBf16Desc, k),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("alpha"),
        offset_of!(ffi::OnecatGemmBf16Desc, alpha),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("input_fp32"),
        offset_of!(ffi::OnecatGemmBf16Desc, input_fp32),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("out_fp32"),
        offset_of!(ffi::OnecatGemmBf16Desc, out_fp32),
    ),
    (
        "OnecatGemmBf16Desc",
        Some("bias_fp32"),
        offset_of!(ffi::OnecatGemmBf16Desc, bias_fp32),
    ),
    (
        "OnecatMoeRouterDesc",
        None,
        size_of::<ffi::OnecatMoeRouterDesc>(),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("logits"),
        offset_of!(ffi::OnecatMoeRouterDesc, logits),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("e_score_bias"),
        offset_of!(ffi::OnecatMoeRouterDesc, e_score_bias),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("out_expert_ids"),
        offset_of!(ffi::OnecatMoeRouterDesc, out_expert_ids),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("out_expert_weights"),
        offset_of!(ffi::OnecatMoeRouterDesc, out_expert_weights),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeRouterDesc, num_tokens),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeRouterDesc, num_experts),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeRouterDesc, top_k),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("scoring_func"),
        offset_of!(ffi::OnecatMoeRouterDesc, scoring_func),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("norm_topk_prob"),
        offset_of!(ffi::OnecatMoeRouterDesc, norm_topk_prob),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("routed_scaling_factor"),
        offset_of!(ffi::OnecatMoeRouterDesc, routed_scaling_factor),
    ),
    (
        "OnecatMoeRouterDesc",
        Some("logits_fp32"),
        offset_of!(ffi::OnecatMoeRouterDesc, logits_fp32),
    ),
    (
        "OnecatMoeFusedDesc",
        None,
        size_of::<ffi::OnecatMoeFusedDesc>(),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeFusedDesc, hidden_states),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("w13_codes"),
        offset_of!(ffi::OnecatMoeFusedDesc, w13_codes),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("w13_scales"),
        offset_of!(ffi::OnecatMoeFusedDesc, w13_scales),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("w2_codes"),
        offset_of!(ffi::OnecatMoeFusedDesc, w2_codes),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("w2_scales"),
        offset_of!(ffi::OnecatMoeFusedDesc, w2_scales),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeFusedDesc, expert_ids),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeFusedDesc, expert_weights),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeFusedDesc, output),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeFusedDesc, workspace),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeFusedDesc, workspace_bytes),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeFusedDesc, num_tokens),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeFusedDesc, num_experts),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeFusedDesc, top_k),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeFusedDesc, hidden_size),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeFusedDesc, intermediate_size),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeFusedDesc, swiglu_limit),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("layout"),
        offset_of!(ffi::OnecatMoeFusedDesc, layout),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("block_n"),
        offset_of!(ffi::OnecatMoeFusedDesc, block_n),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("block_k"),
        offset_of!(ffi::OnecatMoeFusedDesc, block_k),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("per_expert_scale"),
        offset_of!(ffi::OnecatMoeFusedDesc, per_expert_scale),
    ),
    (
        "OnecatMoeFusedDesc",
        Some("activation"),
        offset_of!(ffi::OnecatMoeFusedDesc, activation),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        None,
        size_of::<ffi::OnecatMoeSkinnyW13Desc>(),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("x"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, x),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("w13_qcodes"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, w13_qcodes),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("w13_scales_f16"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, w13_scales_f16),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("perm"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, perm),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("gids"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, gids),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("goff"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, goff),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("inter_slots"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, inter_slots),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, num_tokens),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, num_experts),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, hidden_size),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("inter_size"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, inter_size),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, top_k),
    ),
    (
        "OnecatMoeSkinnyW13Desc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeSkinnyW13Desc, swiglu_limit),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        None,
        size_of::<ffi::OnecatMoeSkinnyW2Desc>(),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("p2p_ll_handle"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, p2p_ll_handle),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("inter_slots"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, inter_slots),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("w2_qcodes"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, w2_qcodes),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("w2_scales_f16"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, w2_scales_f16),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("topk_weights"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, topk_weights),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("perm"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, perm),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("gids"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, gids),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("goff"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, goff),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("hidden_x"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, hidden_x),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("shared_act"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, shared_act),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("shared_down_w"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, shared_down_w),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("shared_gate_w"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, shared_gate_w),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("output"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, output),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, workspace),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, workspace_bytes),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, num_tokens),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, hidden_size),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("inter_size"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, inter_size),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, top_k),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, num_experts),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("tile_counters"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, tile_counters),
    ),
    (
        "OnecatMoeSkinnyW2Desc",
        Some("tile_counter_bytes"),
        offset_of!(ffi::OnecatMoeSkinnyW2Desc, tile_counter_bytes),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        None,
        size_of::<ffi::OnecatMoeSkinnyPrefillDesc>(),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("x"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, x),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("w13_qcodes"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, w13_qcodes),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("w13_scales_f16"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, w13_scales_f16),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("w2_qcodes"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, w2_qcodes),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("w2_scales_f16"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, w2_scales_f16),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("topk_ids"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, topk_ids),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("topk_weights"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, topk_weights),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("shared_out"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, shared_out),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("shared_gate_logits"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, shared_gate_logits),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, output),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, workspace),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, workspace_bytes),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, num_tokens),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, num_experts),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, top_k),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, hidden_size),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("inter_size"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, inter_size),
    ),
    (
        "OnecatMoeSkinnyPrefillDesc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeSkinnyPrefillDesc, swiglu_limit),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        None,
        size_of::<ffi::OnecatMoeRouterPlanDesc>(),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("x"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, x),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("rw_packed"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, rw_packed),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("sw_packed"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, sw_packed),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("router_out"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, router_out),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("shared_out"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, shared_out),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("weights"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, weights),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("perm"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, perm),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("gids"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, gids),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("goff"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, goff),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, num_tokens),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, num_experts),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, hidden_size),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("shared_inter"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, shared_inter),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, top_k),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("scratch"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, scratch),
    ),
    (
        "OnecatMoeRouterPlanDesc",
        Some("scratch_bytes"),
        offset_of!(ffi::OnecatMoeRouterPlanDesc, scratch_bytes),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        None,
        size_of::<ffi::OnecatMoeMxfp4PrepackDesc>(),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("codes_inout"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, codes_inout),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("scales_inout"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, scales_inout),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("gscales_out"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, gscales_out),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, workspace),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, workspace_bytes),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, num_experts),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("n_rows"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, n_rows),
    ),
    (
        "OnecatMoeMxfp4PrepackDesc",
        Some("k_cols"),
        offset_of!(ffi::OnecatMoeMxfp4PrepackDesc, k_cols),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        None,
        size_of::<ffi::OnecatMoeMxfp4ForwardDesc>(),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, hidden_states),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("w13_qcodes"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, w13_qcodes),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("w13_qscales"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, w13_qscales),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("w13_gscales"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, w13_gscales),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("w2_qcodes"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, w2_qcodes),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("w2_qscales"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, w2_qscales),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("w2_gscales"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, w2_gscales),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, expert_ids),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, expert_weights),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("shared_out_fp16"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, shared_out_fp16),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("shared_done_event"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, shared_done_event),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("output_fp32"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, output_fp32),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, workspace),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, workspace_bytes),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, num_tokens),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, num_experts),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, top_k),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, hidden_size),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, intermediate_size),
    ),
    (
        "OnecatMoeMxfp4ForwardDesc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeMxfp4ForwardDesc, swiglu_limit),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        None,
        size_of::<ffi::OnecatMoeRouterSqrtSpDesc>(),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("logits_fp32"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, logits_fp32),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("x_fp16"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, x_fp16),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("w_fp16"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, w_fp16),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("bias_fp32"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, bias_fp32),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("ws_scores_fp32"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, ws_scores_fp32),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("out_ids"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, out_ids),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("out_weights"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, out_weights),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, num_tokens),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, num_experts),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, hidden_size),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, top_k),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("routed_scaling_factor"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, routed_scaling_factor),
    ),
    (
        "OnecatMoeRouterSqrtSpDesc",
        Some("norm_topk_prob"),
        offset_of!(ffi::OnecatMoeRouterSqrtSpDesc, norm_topk_prob),
    ),
    (
        "OnecatMoeWna16Desc",
        None,
        size_of::<ffi::OnecatMoeWna16Desc>(),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeWna16Desc, hidden_states),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("w13_qweight"),
        offset_of!(ffi::OnecatMoeWna16Desc, w13_qweight),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("w13_scales"),
        offset_of!(ffi::OnecatMoeWna16Desc, w13_scales),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("w13_qzeros"),
        offset_of!(ffi::OnecatMoeWna16Desc, w13_qzeros),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("w2_qweight"),
        offset_of!(ffi::OnecatMoeWna16Desc, w2_qweight),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("w2_scales"),
        offset_of!(ffi::OnecatMoeWna16Desc, w2_scales),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("w2_qzeros"),
        offset_of!(ffi::OnecatMoeWna16Desc, w2_qzeros),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeWna16Desc, expert_ids),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeWna16Desc, expert_weights),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("output"),
        offset_of!(ffi::OnecatMoeWna16Desc, output),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeWna16Desc, workspace),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeWna16Desc, workspace_bytes),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeWna16Desc, num_tokens),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeWna16Desc, num_experts),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeWna16Desc, top_k),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeWna16Desc, hidden_size),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeWna16Desc, intermediate_size),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("bits"),
        offset_of!(ffi::OnecatMoeWna16Desc, bits),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("group_size"),
        offset_of!(ffi::OnecatMoeWna16Desc, group_size),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("has_zero_point"),
        offset_of!(ffi::OnecatMoeWna16Desc, has_zero_point),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("zeros_are_fp16"),
        offset_of!(ffi::OnecatMoeWna16Desc, zeros_are_fp16),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeWna16Desc, swiglu_limit),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("layout"),
        offset_of!(ffi::OnecatMoeWna16Desc, layout),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("per_expert_scale"),
        offset_of!(ffi::OnecatMoeWna16Desc, per_expert_scale),
    ),
    (
        "OnecatMoeWna16Desc",
        Some("activation"),
        offset_of!(ffi::OnecatMoeWna16Desc, activation),
    ),
    (
        "OnecatMoeGgufDesc",
        None,
        size_of::<ffi::OnecatMoeGgufDesc>(),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeGgufDesc, hidden_states),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("w13_weight"),
        offset_of!(ffi::OnecatMoeGgufDesc, w13_weight),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("w2_weight"),
        offset_of!(ffi::OnecatMoeGgufDesc, w2_weight),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeGgufDesc, expert_ids),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeGgufDesc, expert_weights),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeGgufDesc, output),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeGgufDesc, workspace),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeGgufDesc, workspace_bytes),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeGgufDesc, num_tokens),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeGgufDesc, num_experts),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeGgufDesc, top_k),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeGgufDesc, hidden_size),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeGgufDesc, intermediate_size),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeGgufDesc, swiglu_limit),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("w13_type"),
        offset_of!(ffi::OnecatMoeGgufDesc, w13_type),
    ),
    (
        "OnecatMoeGgufDesc",
        Some("w2_type"),
        offset_of!(ffi::OnecatMoeGgufDesc, w2_type),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        None,
        size_of::<ffi::OnecatMoeNvfp4PrepackDesc>(),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("raw_codes"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, raw_codes),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("raw_scales"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, raw_scales),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("dst_qcodes"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, dst_qcodes),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("dst_qscales"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, dst_qscales),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, num_experts),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("n_rows"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, n_rows),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("k_cols"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, k_cols),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("vec4_interleaved"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, vec4_interleaved),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("is_w13"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, is_w13),
    ),
    (
        "OnecatMoeNvfp4PrepackDesc",
        Some("scale_format"),
        offset_of!(ffi::OnecatMoeNvfp4PrepackDesc, scale_format),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        None,
        size_of::<ffi::OnecatMoeSkinnyNvfp4W13Desc>(),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("x"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, x),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("w13_qcodes"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, w13_qcodes),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("w13_qscales"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, w13_qscales),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("w13_gscales"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, w13_gscales),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("w13_global_scale_host"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, w13_global_scale_host),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("perm"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, perm),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("gids"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, gids),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("goff"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, goff),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("inter_slots"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, inter_slots),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, num_tokens),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, num_experts),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, hidden_size),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("inter_size"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, inter_size),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, top_k),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, swiglu_limit),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("vec4_interleaved"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, vec4_interleaved),
    ),
    (
        "OnecatMoeSkinnyNvfp4W13Desc",
        Some("scale_format"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W13Desc, scale_format),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        None,
        size_of::<ffi::OnecatMoeSkinnyNvfp4W2Desc>(),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("p2p_ll_handle"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, p2p_ll_handle),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("inter_slots"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, inter_slots),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("w2_qcodes"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, w2_qcodes),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("w2_qscales"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, w2_qscales),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("w2_gscales"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, w2_gscales),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("w2_global_scale_host"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, w2_global_scale_host),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("topk_weights"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, topk_weights),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("perm"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, perm),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("gids"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, gids),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("goff"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, goff),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("hidden_x"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, hidden_x),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("shared_act"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, shared_act),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("shared_down_w"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, shared_down_w),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("shared_gate_w"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, shared_gate_w),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("output"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, output),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, workspace),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, workspace_bytes),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, num_tokens),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, hidden_size),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("inter_size"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, inter_size),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, top_k),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, num_experts),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("vec4_packed"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, vec4_packed),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("tile_counters"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, tile_counters),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("tile_counter_bytes"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, tile_counter_bytes),
    ),
    (
        "OnecatMoeSkinnyNvfp4W2Desc",
        Some("scale_format"),
        offset_of!(ffi::OnecatMoeSkinnyNvfp4W2Desc, scale_format),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        None,
        size_of::<ffi::OnecatMoeNvfp4GroupedDesc>(),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, hidden_states),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w13_codes"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w13_codes),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w13_scales"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w13_scales),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w13_gscales"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w13_gscales),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w13_global_scale_host"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w13_global_scale_host),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w2_codes"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w2_codes),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w2_scales"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w2_scales),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w2_gscales"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w2_gscales),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("w2_global_scale_host"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, w2_global_scale_host),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, expert_ids),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, expert_weights),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("shared_out"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, shared_out),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("shared_gate_logits"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, shared_gate_logits),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, output),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, workspace),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, workspace_bytes),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, num_tokens),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, num_experts),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, top_k),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, hidden_size),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, intermediate_size),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, swiglu_limit),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("layout"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, layout),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("vec4_interleaved"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, vec4_interleaved),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("per_expert_scale"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, per_expert_scale),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("activation"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, activation),
    ),
    (
        "OnecatMoeNvfp4GroupedDesc",
        Some("scale_format"),
        offset_of!(ffi::OnecatMoeNvfp4GroupedDesc, scale_format),
    ),
    (
        "OnecatMoeDenseDesc",
        None,
        size_of::<ffi::OnecatMoeDenseDesc>(),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeDenseDesc, hidden_states),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("w13_weight"),
        offset_of!(ffi::OnecatMoeDenseDesc, w13_weight),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("w2_weight"),
        offset_of!(ffi::OnecatMoeDenseDesc, w2_weight),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeDenseDesc, expert_ids),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeDenseDesc, expert_weights),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeDenseDesc, output),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeDenseDesc, workspace),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeDenseDesc, workspace_bytes),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeDenseDesc, num_tokens),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeDenseDesc, num_experts),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeDenseDesc, top_k),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeDenseDesc, hidden_size),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeDenseDesc, intermediate_size),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeDenseDesc, swiglu_limit),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("weight_dtype"),
        offset_of!(ffi::OnecatMoeDenseDesc, weight_dtype),
    ),
    (
        "OnecatMoeDenseDesc",
        Some("out_fp32"),
        offset_of!(ffi::OnecatMoeDenseDesc, out_fp32),
    ),
    (
        "OnecatRmsNormDesc",
        None,
        size_of::<ffi::OnecatRmsNormDesc>(),
    ),
    (
        "OnecatRmsNormDesc",
        Some("input"),
        offset_of!(ffi::OnecatRmsNormDesc, input),
    ),
    (
        "OnecatRmsNormDesc",
        Some("hidden_inout"),
        offset_of!(ffi::OnecatRmsNormDesc, hidden_inout),
    ),
    (
        "OnecatRmsNormDesc",
        Some("residual_inout"),
        offset_of!(ffi::OnecatRmsNormDesc, residual_inout),
    ),
    (
        "OnecatRmsNormDesc",
        Some("gate_z"),
        offset_of!(ffi::OnecatRmsNormDesc, gate_z),
    ),
    (
        "OnecatRmsNormDesc",
        Some("weight"),
        offset_of!(ffi::OnecatRmsNormDesc, weight),
    ),
    (
        "OnecatRmsNormDesc",
        Some("output"),
        offset_of!(ffi::OnecatRmsNormDesc, output),
    ),
    (
        "OnecatRmsNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatRmsNormDesc, num_tokens),
    ),
    (
        "OnecatRmsNormDesc",
        Some("num_heads"),
        offset_of!(ffi::OnecatRmsNormDesc, num_heads),
    ),
    (
        "OnecatRmsNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatRmsNormDesc, hidden_size),
    ),
    (
        "OnecatRmsNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatRmsNormDesc, eps),
    ),
    (
        "OnecatRmsNormDesc",
        Some("gemma_style"),
        offset_of!(ffi::OnecatRmsNormDesc, gemma_style),
    ),
    ("OnecatHcNormDesc", None, size_of::<ffi::OnecatHcNormDesc>()),
    (
        "OnecatHcNormDesc",
        Some("x"),
        offset_of!(ffi::OnecatHcNormDesc, x),
    ),
    (
        "OnecatHcNormDesc",
        Some("weight"),
        offset_of!(ffi::OnecatHcNormDesc, weight),
    ),
    (
        "OnecatHcNormDesc",
        Some("w_inj"),
        offset_of!(ffi::OnecatHcNormDesc, w_inj),
    ),
    (
        "OnecatHcNormDesc",
        Some("output"),
        offset_of!(ffi::OnecatHcNormDesc, output),
    ),
    (
        "OnecatHcNormDesc",
        Some("out_inj"),
        offset_of!(ffi::OnecatHcNormDesc, out_inj),
    ),
    (
        "OnecatHcNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatHcNormDesc, num_tokens),
    ),
    (
        "OnecatHcNormDesc",
        Some("hc_count"),
        offset_of!(ffi::OnecatHcNormDesc, hc_count),
    ),
    (
        "OnecatHcNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatHcNormDesc, hidden_size),
    ),
    (
        "OnecatHcNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatHcNormDesc, eps),
    ),
    (
        "OnecatHcNormDesc",
        Some("per_branch_weight"),
        offset_of!(ffi::OnecatHcNormDesc, per_branch_weight),
    ),
    (
        "OnecatHcCombineDesc",
        None,
        size_of::<ffi::OnecatHcCombineDesc>(),
    ),
    (
        "OnecatHcCombineDesc",
        Some("x_residual"),
        offset_of!(ffi::OnecatHcCombineDesc, x_residual),
    ),
    (
        "OnecatHcCombineDesc",
        Some("block_out"),
        offset_of!(ffi::OnecatHcCombineDesc, block_out),
    ),
    (
        "OnecatHcCombineDesc",
        Some("inj_logits"),
        offset_of!(ffi::OnecatHcCombineDesc, inj_logits),
    ),
    (
        "OnecatHcCombineDesc",
        Some("norm_w"),
        offset_of!(ffi::OnecatHcCombineDesc, norm_w),
    ),
    (
        "OnecatHcCombineDesc",
        Some("next_w_inj"),
        offset_of!(ffi::OnecatHcCombineDesc, next_w_inj),
    ),
    (
        "OnecatHcCombineDesc",
        Some("out_hyper"),
        offset_of!(ffi::OnecatHcCombineDesc, out_hyper),
    ),
    (
        "OnecatHcCombineDesc",
        Some("out_normed"),
        offset_of!(ffi::OnecatHcCombineDesc, out_normed),
    ),
    (
        "OnecatHcCombineDesc",
        Some("out_next_inj"),
        offset_of!(ffi::OnecatHcCombineDesc, out_next_inj),
    ),
    (
        "OnecatHcCombineDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatHcCombineDesc, num_tokens),
    ),
    (
        "OnecatHcCombineDesc",
        Some("hc_count"),
        offset_of!(ffi::OnecatHcCombineDesc, hc_count),
    ),
    (
        "OnecatHcCombineDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatHcCombineDesc, hidden_size),
    ),
    (
        "OnecatHcCombineDesc",
        Some("eps"),
        offset_of!(ffi::OnecatHcCombineDesc, eps),
    ),
    (
        "OnecatHcCombineDesc",
        Some("per_branch_weight"),
        offset_of!(ffi::OnecatHcCombineDesc, per_branch_weight),
    ),
    (
        "OnecatNgramGateDesc",
        None,
        size_of::<ffi::OnecatNgramGateDesc>(),
    ),
    (
        "OnecatNgramGateDesc",
        Some("key"),
        offset_of!(ffi::OnecatNgramGateDesc, key),
    ),
    (
        "OnecatNgramGateDesc",
        Some("query"),
        offset_of!(ffi::OnecatNgramGateDesc, query),
    ),
    (
        "OnecatNgramGateDesc",
        Some("value"),
        offset_of!(ffi::OnecatNgramGateDesc, value),
    ),
    (
        "OnecatNgramGateDesc",
        Some("norm_key_w"),
        offset_of!(ffi::OnecatNgramGateDesc, norm_key_w),
    ),
    (
        "OnecatNgramGateDesc",
        Some("norm_query_w"),
        offset_of!(ffi::OnecatNgramGateDesc, norm_query_w),
    ),
    (
        "OnecatNgramGateDesc",
        Some("norm_conv_w"),
        offset_of!(ffi::OnecatNgramGateDesc, norm_conv_w),
    ),
    (
        "OnecatNgramGateDesc",
        Some("q_weight_fp32"),
        offset_of!(ffi::OnecatNgramGateDesc, q_weight_fp32),
    ),
    (
        "OnecatNgramGateDesc",
        Some("k_weight_fp32"),
        offset_of!(ffi::OnecatNgramGateDesc, k_weight_fp32),
    ),
    (
        "OnecatNgramGateDesc",
        Some("hidden_inout_fp32"),
        offset_of!(ffi::OnecatNgramGateDesc, hidden_inout_fp32),
    ),
    (
        "OnecatNgramGateDesc",
        Some("out_gated"),
        offset_of!(ffi::OnecatNgramGateDesc, out_gated),
    ),
    (
        "OnecatNgramGateDesc",
        Some("out_normalized"),
        offset_of!(ffi::OnecatNgramGateDesc, out_normalized),
    ),
    (
        "OnecatNgramGateDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatNgramGateDesc, num_tokens),
    ),
    (
        "OnecatNgramGateDesc",
        Some("hc_count"),
        offset_of!(ffi::OnecatNgramGateDesc, hc_count),
    ),
    (
        "OnecatNgramGateDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatNgramGateDesc, hidden_size),
    ),
    (
        "OnecatNgramGateDesc",
        Some("tp_size"),
        offset_of!(ffi::OnecatNgramGateDesc, tp_size),
    ),
    (
        "OnecatNgramGateDesc",
        Some("local_cols"),
        offset_of!(ffi::OnecatNgramGateDesc, local_cols),
    ),
    (
        "OnecatNgramGateDesc",
        Some("eps"),
        offset_of!(ffi::OnecatNgramGateDesc, eps),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        None,
        size_of::<ffi::OnecatNgramDilatedConvDesc>(),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("conv_in"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, conv_in),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("gated_value"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, gated_value),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("conv_weight"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, conv_weight),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("conv_state"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, conv_state),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, state_slots),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("out_state_slots"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, out_state_slots),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, query_start_loc),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("hyper_inout"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, hyper_inout),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, num_seqs),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, num_tokens),
    ),
    (
        "OnecatNgramDilatedConvDesc",
        Some("channels"),
        offset_of!(ffi::OnecatNgramDilatedConvDesc, channels),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        None,
        size_of::<ffi::OnecatSpecGroupedConvDesc>(),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("x"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, x),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("delta_full"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, delta_full),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("base"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, base),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("out"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, out),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("in_row_scales"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, in_row_scales),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, num_tokens),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, hidden_size),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, block_size),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("num_groups"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, num_groups),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("group_size"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, group_size),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("taps"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, taps),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("delta_row_stride"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, delta_row_stride),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("delta_side_offset"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, delta_side_offset),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("output_scale"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, output_scale),
    ),
    (
        "OnecatSpecGroupedConvDesc",
        Some("in_residual_scale"),
        offset_of!(ffi::OnecatSpecGroupedConvDesc, in_residual_scale),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        None,
        size_of::<ffi::OnecatSpecRmsNormResDesc>(),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("x"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, x),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("residual_f32"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, residual_f32),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("weight"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, weight),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("out"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, out),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, num_tokens),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, hidden_size),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("eps"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, eps),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("residual_scale"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, residual_scale),
    ),
    (
        "OnecatSpecRmsNormResDesc",
        Some("has_residual"),
        offset_of!(ffi::OnecatSpecRmsNormResDesc, has_residual),
    ),
    (
        "OnecatConcat5WayDesc",
        None,
        size_of::<ffi::OnecatConcat5WayDesc>(),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("src0"),
        offset_of!(ffi::OnecatConcat5WayDesc, src0),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("src1"),
        offset_of!(ffi::OnecatConcat5WayDesc, src1),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("src2"),
        offset_of!(ffi::OnecatConcat5WayDesc, src2),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("src3"),
        offset_of!(ffi::OnecatConcat5WayDesc, src3),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("src4"),
        offset_of!(ffi::OnecatConcat5WayDesc, src4),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("dst"),
        offset_of!(ffi::OnecatConcat5WayDesc, dst),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatConcat5WayDesc, num_rows),
    ),
    (
        "OnecatConcat5WayDesc",
        Some("cols_per_src"),
        offset_of!(ffi::OnecatConcat5WayDesc, cols_per_src),
    ),
    (
        "OnecatHcPack1HopDesc",
        None,
        size_of::<ffi::OnecatHcPack1HopDesc>(),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("w_down"),
        offset_of!(ffi::OnecatHcPack1HopDesc, w_down),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("w_inj"),
        offset_of!(ffi::OnecatHcPack1HopDesc, w_inj),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("w_up"),
        offset_of!(ffi::OnecatHcPack1HopDesc, w_up),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("dst_wd_fp16"),
        offset_of!(ffi::OnecatHcPack1HopDesc, dst_wd_fp16),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("dst_inj_w"),
        offset_of!(ffi::OnecatHcPack1HopDesc, dst_inj_w),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("dst_wu_fp16"),
        offset_of!(ffi::OnecatHcPack1HopDesc, dst_wu_fp16),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("rank"),
        offset_of!(ffi::OnecatHcPack1HopDesc, rank),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("world_size"),
        offset_of!(ffi::OnecatHcPack1HopDesc, world_size),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatHcPack1HopDesc, hidden_size),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("lora_dim"),
        offset_of!(ffi::OnecatHcPack1HopDesc, lora_dim),
    ),
    (
        "OnecatHcPack1HopDesc",
        Some("hc_count"),
        offset_of!(ffi::OnecatHcPack1HopDesc, hc_count),
    ),
    ("OnecatHc1HopDesc", None, size_of::<ffi::OnecatHc1HopDesc>()),
    (
        "OnecatHc1HopDesc",
        Some("p2p_ll_handle"),
        offset_of!(ffi::OnecatHc1HopDesc, p2p_ll_handle),
    ),
    (
        "OnecatHc1HopDesc",
        Some("partial"),
        offset_of!(ffi::OnecatHc1HopDesc, partial),
    ),
    (
        "OnecatHc1HopDesc",
        Some("oproj_codes"),
        offset_of!(ffi::OnecatHc1HopDesc, oproj_codes),
    ),
    (
        "OnecatHc1HopDesc",
        Some("oproj_scales"),
        offset_of!(ffi::OnecatHc1HopDesc, oproj_scales),
    ),
    (
        "OnecatHc1HopDesc",
        Some("qpn8_mode"),
        offset_of!(ffi::OnecatHc1HopDesc, qpn8_mode),
    ),
    (
        "OnecatHc1HopDesc",
        Some("res_in"),
        offset_of!(ffi::OnecatHc1HopDesc, res_in),
    ),
    (
        "OnecatHc1HopDesc",
        Some("inj_in"),
        offset_of!(ffi::OnecatHc1HopDesc, inj_in),
    ),
    (
        "OnecatHc1HopDesc",
        Some("norm_w"),
        offset_of!(ffi::OnecatHc1HopDesc, norm_w),
    ),
    (
        "OnecatHc1HopDesc",
        Some("wd_fp16"),
        offset_of!(ffi::OnecatHc1HopDesc, wd_fp16),
    ),
    (
        "OnecatHc1HopDesc",
        Some("inj_w"),
        offset_of!(ffi::OnecatHc1HopDesc, inj_w),
    ),
    (
        "OnecatHc1HopDesc",
        Some("wu_fp16"),
        offset_of!(ffi::OnecatHc1HopDesc, wu_fp16),
    ),
    (
        "OnecatHc1HopDesc",
        Some("res_out"),
        offset_of!(ffi::OnecatHc1HopDesc, res_out),
    ),
    (
        "OnecatHc1HopDesc",
        Some("blk_out"),
        offset_of!(ffi::OnecatHc1HopDesc, blk_out),
    ),
    (
        "OnecatHc1HopDesc",
        Some("inj_out"),
        offset_of!(ffi::OnecatHc1HopDesc, inj_out),
    ),
    (
        "OnecatHc1HopDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatHc1HopDesc, num_tokens),
    ),
    (
        "OnecatHc1HopDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatHc1HopDesc, hidden_size),
    ),
    (
        "OnecatHc1HopDesc",
        Some("lora_dim"),
        offset_of!(ffi::OnecatHc1HopDesc, lora_dim),
    ),
    (
        "OnecatHc1HopDesc",
        Some("hc_count"),
        offset_of!(ffi::OnecatHc1HopDesc, hc_count),
    ),
    (
        "OnecatHc1HopDesc",
        Some("per_branch_norm"),
        offset_of!(ffi::OnecatHc1HopDesc, per_branch_norm),
    ),
    (
        "OnecatHc1HopDesc",
        Some("prepushed"),
        offset_of!(ffi::OnecatHc1HopDesc, prepushed),
    ),
    (
        "OnecatHc1HopDesc",
        Some("eps"),
        offset_of!(ffi::OnecatHc1HopDesc, eps),
    ),
    (
        "OnecatHcMixesDesc",
        None,
        size_of::<ffi::OnecatHcMixesDesc>(),
    ),
    (
        "OnecatHcMixesDesc",
        Some("hidden_fp32"),
        offset_of!(ffi::OnecatHcMixesDesc, hidden_fp32),
    ),
    (
        "OnecatHcMixesDesc",
        Some("fn_weight_fp16"),
        offset_of!(ffi::OnecatHcMixesDesc, fn_weight_fp16),
    ),
    (
        "OnecatHcMixesDesc",
        Some("scale_fp32"),
        offset_of!(ffi::OnecatHcMixesDesc, scale_fp32),
    ),
    (
        "OnecatHcMixesDesc",
        Some("base_fp32"),
        offset_of!(ffi::OnecatHcMixesDesc, base_fp32),
    ),
    (
        "OnecatHcMixesDesc",
        Some("out_pre_fp32"),
        offset_of!(ffi::OnecatHcMixesDesc, out_pre_fp32),
    ),
    (
        "OnecatHcMixesDesc",
        Some("out_post_fp32"),
        offset_of!(ffi::OnecatHcMixesDesc, out_post_fp32),
    ),
    (
        "OnecatHcMixesDesc",
        Some("out_comb_fp32"),
        offset_of!(ffi::OnecatHcMixesDesc, out_comb_fp32),
    ),
    (
        "OnecatHcMixesDesc",
        Some("ws_mixes_fp32"),
        offset_of!(ffi::OnecatHcMixesDesc, ws_mixes_fp32),
    ),
    (
        "OnecatHcMixesDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatHcMixesDesc, num_tokens),
    ),
    (
        "OnecatHcMixesDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatHcMixesDesc, hidden_size),
    ),
    (
        "OnecatHcMixesDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatHcMixesDesc, norm_eps),
    ),
    (
        "OnecatHcMixesDesc",
        Some("hc_eps"),
        offset_of!(ffi::OnecatHcMixesDesc, hc_eps),
    ),
    (
        "OnecatHcMixesDesc",
        Some("sinkhorn_iters"),
        offset_of!(ffi::OnecatHcMixesDesc, sinkhorn_iters),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        None,
        size_of::<ffi::OnecatHcCollapseExpandDesc>(),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("block_out"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, block_out),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("hidden_fp32"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, hidden_fp32),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("hidden_inout_fp32"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, hidden_inout_fp32),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("pre_fp32"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, pre_fp32),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("post_fp32"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, post_fp32),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("comb_fp32"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, comb_fp32),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("norm_w_fp16"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, norm_w_fp16),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, out_fp16),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, num_tokens),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, hidden_size),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("eps"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, eps),
    ),
    (
        "OnecatHcCollapseExpandDesc",
        Some("block_out_fp32"),
        offset_of!(ffi::OnecatHcCollapseExpandDesc, block_out_fp32),
    ),
    (
        "OnecatSliceCopyDesc",
        None,
        size_of::<ffi::OnecatSliceCopyDesc>(),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("src"),
        offset_of!(ffi::OnecatSliceCopyDesc, src),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("dst"),
        offset_of!(ffi::OnecatSliceCopyDesc, dst),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatSliceCopyDesc, num_rows),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("copy_cols"),
        offset_of!(ffi::OnecatSliceCopyDesc, copy_cols),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("src_stride"),
        offset_of!(ffi::OnecatSliceCopyDesc, src_stride),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("src_col_off"),
        offset_of!(ffi::OnecatSliceCopyDesc, src_col_off),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("dst_stride"),
        offset_of!(ffi::OnecatSliceCopyDesc, dst_stride),
    ),
    (
        "OnecatSliceCopyDesc",
        Some("dst_col_off"),
        offset_of!(ffi::OnecatSliceCopyDesc, dst_col_off),
    ),
    (
        "OnecatHcTransitionDesc",
        None,
        size_of::<ffi::OnecatHcTransitionDesc>(),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("prev_block_out"),
        offset_of!(ffi::OnecatHcTransitionDesc, prev_block_out),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("hidden_inout_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, hidden_inout_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("prev_post_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, prev_post_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("prev_comb_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, prev_comb_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("collapse_pre_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, collapse_pre_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("collapse_norm_w_fp16"),
        offset_of!(ffi::OnecatHcTransitionDesc, collapse_norm_w_fp16),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("collapse_out_fp16"),
        offset_of!(ffi::OnecatHcTransitionDesc, collapse_out_fp16),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("collapse_cbuf_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, collapse_cbuf_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("collapse_inv_rms_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, collapse_inv_rms_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("next_fn_weight_fp16"),
        offset_of!(ffi::OnecatHcTransitionDesc, next_fn_weight_fp16),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("next_scale_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, next_scale_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("next_base_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, next_base_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("out_pre_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, out_pre_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("out_post_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, out_post_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("out_comb_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, out_comb_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("ws_mixes_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, ws_mixes_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatHcTransitionDesc, num_tokens),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatHcTransitionDesc, hidden_size),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("prev_block_out_fp32"),
        offset_of!(ffi::OnecatHcTransitionDesc, prev_block_out_fp32),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatHcTransitionDesc, norm_eps),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("hc_eps"),
        offset_of!(ffi::OnecatHcTransitionDesc, hc_eps),
    ),
    (
        "OnecatHcTransitionDesc",
        Some("sinkhorn_iters"),
        offset_of!(ffi::OnecatHcTransitionDesc, sinkhorn_iters),
    ),
    (
        "OnecatSplit4WayDesc",
        None,
        size_of::<ffi::OnecatSplit4WayDesc>(),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("src"),
        offset_of!(ffi::OnecatSplit4WayDesc, src),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("out0"),
        offset_of!(ffi::OnecatSplit4WayDesc, out0),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("out1"),
        offset_of!(ffi::OnecatSplit4WayDesc, out1),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("out2"),
        offset_of!(ffi::OnecatSplit4WayDesc, out2),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("out3"),
        offset_of!(ffi::OnecatSplit4WayDesc, out3),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSplit4WayDesc, num_tokens),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("d0"),
        offset_of!(ffi::OnecatSplit4WayDesc, d0),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("d1"),
        offset_of!(ffi::OnecatSplit4WayDesc, d1),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("d2"),
        offset_of!(ffi::OnecatSplit4WayDesc, d2),
    ),
    (
        "OnecatSplit4WayDesc",
        Some("d3"),
        offset_of!(ffi::OnecatSplit4WayDesc, d3),
    ),
    ("OnecatSampleDesc", None, size_of::<ffi::OnecatSampleDesc>()),
    (
        "OnecatSampleDesc",
        Some("logits"),
        offset_of!(ffi::OnecatSampleDesc, logits),
    ),
    (
        "OnecatSampleDesc",
        Some("out_token_ids"),
        offset_of!(ffi::OnecatSampleDesc, out_token_ids),
    ),
    (
        "OnecatSampleDesc",
        Some("temperatures"),
        offset_of!(ffi::OnecatSampleDesc, temperatures),
    ),
    (
        "OnecatSampleDesc",
        Some("top_ps"),
        offset_of!(ffi::OnecatSampleDesc, top_ps),
    ),
    (
        "OnecatSampleDesc",
        Some("top_ks"),
        offset_of!(ffi::OnecatSampleDesc, top_ks),
    ),
    (
        "OnecatSampleDesc",
        Some("seed"),
        offset_of!(ffi::OnecatSampleDesc, seed),
    ),
    (
        "OnecatSampleDesc",
        Some("step_offset"),
        offset_of!(ffi::OnecatSampleDesc, step_offset),
    ),
    (
        "OnecatSampleDesc",
        Some("batch_size"),
        offset_of!(ffi::OnecatSampleDesc, batch_size),
    ),
    (
        "OnecatSampleDesc",
        Some("vocab_size"),
        offset_of!(ffi::OnecatSampleDesc, vocab_size),
    ),
    (
        "OnecatSampleDesc",
        Some("logits_fp32"),
        offset_of!(ffi::OnecatSampleDesc, logits_fp32),
    ),
    (
        "OnecatSampleDesc",
        Some("min_ps"),
        offset_of!(ffi::OnecatSampleDesc, min_ps),
    ),
    (
        "OnecatSampleDesc",
        Some("seeds"),
        offset_of!(ffi::OnecatSampleDesc, seeds),
    ),
    (
        "OnecatSampleDesc",
        Some("out_token_logprobs"),
        offset_of!(ffi::OnecatSampleDesc, out_token_logprobs),
    ),
    (
        "OnecatSampleDesc",
        Some("out_top_logprob_vals"),
        offset_of!(ffi::OnecatSampleDesc, out_top_logprob_vals),
    ),
    (
        "OnecatSampleDesc",
        Some("out_top_logprob_ids"),
        offset_of!(ffi::OnecatSampleDesc, out_top_logprob_ids),
    ),
    (
        "OnecatSampleDesc",
        Some("top_logprobs_n"),
        offset_of!(ffi::OnecatSampleDesc, top_logprobs_n),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        None,
        size_of::<ffi::OnecatMtpPrepRoundDesc>(),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("meta"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, meta),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("d_token_ids"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, d_token_ids),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("d_positions"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, d_positions),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("d_slot_mapping"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, d_slot_mapping),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("d_seq_lens"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, d_seq_lens),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("d_query_start_loc"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, d_query_start_loc),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("d_state_slots"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, d_state_slots),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_out_state_slots"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_out_state_slots),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_token_ids"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_token_ids),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_positions"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_positions),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_slot_mapping"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_slot_mapping),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_seq_lens"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_seq_lens),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_query_start_loc"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_query_start_loc),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_draft_out"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_draft_out),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_seq_hidden"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_seq_hidden),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_seq_draft0"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_seq_draft0),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("mtp_d_in_hidden"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, mtp_d_in_hidden),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("actual_b"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, actual_b),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("eff_b"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, eff_b),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("k"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, k),
    ),
    (
        "OnecatMtpPrepRoundDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMtpPrepRoundDesc, hidden_size),
    ),
    (
        "OnecatMtpAdvanceDesc",
        None,
        size_of::<ffi::OnecatMtpAdvanceDesc>(),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("meta"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, meta),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("mtp_d_draft_next_tok"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, mtp_d_draft_next_tok),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("mtp_d_token_ids"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, mtp_d_token_ids),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("d_token_ids"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, d_token_ids),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("mtp_d_draft_out"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, mtp_d_draft_out),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("mtp_d_positions"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, mtp_d_positions),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("mtp_d_slot_mapping"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, mtp_d_slot_mapping),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("mtp_d_seq_lens"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, mtp_d_seq_lens),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("actual_b"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, actual_b),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("eff_b"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, eff_b),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("k"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, k),
    ),
    (
        "OnecatMtpAdvanceDesc",
        Some("step_s"),
        offset_of!(ffi::OnecatMtpAdvanceDesc, step_s),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        None,
        size_of::<ffi::OnecatMtpCommitSyncDesc>(),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("sync_meta"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, sync_meta),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("d_last_hidden"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, d_last_hidden),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("mtp_d_draft_next_tok"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, mtp_d_draft_next_tok),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("mtp_d_seq_hidden"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, mtp_d_seq_hidden),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("mtp_d_seq_draft0"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, mtp_d_seq_draft0),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("slots_offset"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, slots_offset),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("actual_b"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, actual_b),
    ),
    (
        "OnecatMtpCommitSyncDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMtpCommitSyncDesc, hidden_size),
    ),
    (
        "OnecatSpecMarkovDesc",
        None,
        size_of::<ffi::OnecatSpecMarkovDesc>(),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("base_logits_fp16"),
        offset_of!(ffi::OnecatSpecMarkovDesc, base_logits_fp16),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("markov_embed_fp16"),
        offset_of!(ffi::OnecatSpecMarkovDesc, markov_embed_fp16),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("markov_head_bf16"),
        offset_of!(ffi::OnecatSpecMarkovDesc, markov_head_bf16),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("prev_or_anchor_tokens"),
        offset_of!(ffi::OnecatSpecMarkovDesc, prev_or_anchor_tokens),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("gathered_pairs_fp32"),
        offset_of!(ffi::OnecatSpecMarkovDesc, gathered_pairs_fp32),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("out_pair_fp32"),
        offset_of!(ffi::OnecatSpecMarkovDesc, out_pair_fp32),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("prev_tokens_inout"),
        offset_of!(ffi::OnecatSpecMarkovDesc, prev_tokens_inout),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("draft_out"),
        offset_of!(ffi::OnecatSpecMarkovDesc, draft_out),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatSpecMarkovDesc, workspace),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatSpecMarkovDesc, workspace_bytes),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("p2p_ll_handle"),
        offset_of!(ffi::OnecatSpecMarkovDesc, p2p_ll_handle),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSpecMarkovDesc, num_seqs),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("tp_size"),
        offset_of!(ffi::OnecatSpecMarkovDesc, tp_size),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatSpecMarkovDesc, block_size),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("step"),
        offset_of!(ffi::OnecatSpecMarkovDesc, step),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("local_vocab"),
        offset_of!(ffi::OnecatSpecMarkovDesc, local_vocab),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("full_vocab"),
        offset_of!(ffi::OnecatSpecMarkovDesc, full_vocab),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("vocab_start"),
        offset_of!(ffi::OnecatSpecMarkovDesc, vocab_start),
    ),
    (
        "OnecatSpecMarkovDesc",
        Some("rank_dim"),
        offset_of!(ffi::OnecatSpecMarkovDesc, rank_dim),
    ),
    (
        "OnecatPenaltyMaskDesc",
        None,
        size_of::<ffi::OnecatPenaltyMaskDesc>(),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("logits"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, logits),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, num_rows),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("local_vocab_size"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, local_vocab_size),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("vocab_offset"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, vocab_offset),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("full_vocab_size"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, full_vocab_size),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("logits_fp32"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, logits_fp32),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("row_to_seq"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, row_to_seq),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, num_seqs),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("repetition_penalties"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, repetition_penalties),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("presence_penalties"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, presence_penalties),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("frequency_penalties"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, frequency_penalties),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("hist_offsets"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, hist_offsets),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("hist_token_ids"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, hist_token_ids),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("hist_token_counts"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, hist_token_counts),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("spec_draft_tokens"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, spec_draft_tokens),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("verify_k"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, verify_k),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("draft_row_stride"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, draft_row_stride),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("draft_col_offset"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, draft_col_offset),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("bias_offsets"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, bias_offsets),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("bias_token_ids"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, bias_token_ids),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("bias_values"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, bias_values),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("grammar_bitmask"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, grammar_bitmask),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("row_bitmask_indices"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, row_bitmask_indices),
    ),
    (
        "OnecatPenaltyMaskDesc",
        Some("bitmask_words"),
        offset_of!(ffi::OnecatPenaltyMaskDesc, bitmask_words),
    ),
    (
        "OnecatLocalTopkDesc",
        None,
        size_of::<ffi::OnecatLocalTopkDesc>(),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("logits"),
        offset_of!(ffi::OnecatLocalTopkDesc, logits),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("temperatures"),
        offset_of!(ffi::OnecatLocalTopkDesc, temperatures),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("probe_token_ids"),
        offset_of!(ffi::OnecatLocalTopkDesc, probe_token_ids),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("out_topk_vals"),
        offset_of!(ffi::OnecatLocalTopkDesc, out_topk_vals),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("out_topk_ids"),
        offset_of!(ffi::OnecatLocalTopkDesc, out_topk_ids),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("out_local_lse"),
        offset_of!(ffi::OnecatLocalTopkDesc, out_local_lse),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("out_probe_vals"),
        offset_of!(ffi::OnecatLocalTopkDesc, out_probe_vals),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("out_packed"),
        offset_of!(ffi::OnecatLocalTopkDesc, out_packed),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatLocalTopkDesc, num_rows),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("local_vocab_size"),
        offset_of!(ffi::OnecatLocalTopkDesc, local_vocab_size),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("vocab_offset"),
        offset_of!(ffi::OnecatLocalTopkDesc, vocab_offset),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("k"),
        offset_of!(ffi::OnecatLocalTopkDesc, k),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("rows_per_seq"),
        offset_of!(ffi::OnecatLocalTopkDesc, rows_per_seq),
    ),
    (
        "OnecatLocalTopkDesc",
        Some("logits_fp32"),
        offset_of!(ffi::OnecatLocalTopkDesc, logits_fp32),
    ),
    (
        "OnecatTpMergeSampleDesc",
        None,
        size_of::<ffi::OnecatTpMergeSampleDesc>(),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("gathered_packed"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, gathered_packed),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("gathered_vals"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, gathered_vals),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("gathered_ids"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, gathered_ids),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("gathered_lse"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, gathered_lse),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("temperatures"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, temperatures),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("top_ps"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, top_ps),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("top_ks"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, top_ks),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("min_ps"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, min_ps),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_token_ids"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_token_ids),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_token_logprobs"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_token_logprobs),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_top_logprob_vals"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_top_logprob_vals),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_top_logprob_ids"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_top_logprob_ids),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_merged_vals"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_merged_vals),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_merged_ids"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_merged_ids),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_global_lse"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_global_lse),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("seed"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, seed),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("step_offset"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, step_offset),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("tp_size"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, tp_size),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, num_rows),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("k"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, k),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("top_logprobs_n"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, top_logprobs_n),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("seeds"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, seeds),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("out_merged_probs"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, out_merged_probs),
    ),
    (
        "OnecatTpMergeSampleDesc",
        Some("gathered_rows"),
        offset_of!(ffi::OnecatTpMergeSampleDesc, gathered_rows),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        None,
        size_of::<ffi::OnecatSpecRejectionTopkDesc>(),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("gathered_packed"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, gathered_packed),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("gathered_vals"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, gathered_vals),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("gathered_ids"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, gathered_ids),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("gathered_lse"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, gathered_lse),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("gathered_probe_vals"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, gathered_probe_vals),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("draft_tokens"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, draft_tokens),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("draft_probs"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, draft_probs),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("temperatures"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, temperatures),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("top_ps"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, top_ps),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("top_ks"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, top_ks),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("min_ps"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, min_ps),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("out_accepted_counts"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, out_accepted_counts),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("out_accepted_tokens"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, out_accepted_tokens),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("out_accepted_logprobs"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, out_accepted_logprobs),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("seed"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, seed),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("step_offset"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, step_offset),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("tp_size"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, tp_size),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, num_seqs),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("verify_k"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, verify_k),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("k"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, k),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("draft_row_stride"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, draft_row_stride),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("draft_col_offset"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, draft_col_offset),
    ),
    (
        "OnecatSpecRejectionTopkDesc",
        Some("seeds"),
        offset_of!(ffi::OnecatSpecRejectionTopkDesc, seeds),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        None,
        size_of::<ffi::OnecatDecodeRingAdvanceDesc>(),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("d_sampled_tokens"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, d_sampled_tokens),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("d_positions"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, d_positions),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("d_seq_lens"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, d_seq_lens),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, block_table),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("d_next_token_ids"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, d_next_token_ids),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("d_next_positions"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, d_next_positions),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("d_next_seq_lens"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, d_next_seq_lens),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("d_next_slot_mapping"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, d_next_slot_mapping),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("batch_size"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, batch_size),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, max_blocks_per_seq),
    ),
    (
        "OnecatDecodeRingAdvanceDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatDecodeRingAdvanceDesc, block_size),
    ),
    (
        "OnecatGdnStepDesc",
        None,
        size_of::<ffi::OnecatGdnStepDesc>(),
    ),
    (
        "OnecatGdnStepDesc",
        Some("qkv"),
        offset_of!(ffi::OnecatGdnStepDesc, qkv),
    ),
    (
        "OnecatGdnStepDesc",
        Some("z"),
        offset_of!(ffi::OnecatGdnStepDesc, z),
    ),
    (
        "OnecatGdnStepDesc",
        Some("b"),
        offset_of!(ffi::OnecatGdnStepDesc, b),
    ),
    (
        "OnecatGdnStepDesc",
        Some("a"),
        offset_of!(ffi::OnecatGdnStepDesc, a),
    ),
    (
        "OnecatGdnStepDesc",
        Some("conv_weight"),
        offset_of!(ffi::OnecatGdnStepDesc, conv_weight),
    ),
    (
        "OnecatGdnStepDesc",
        Some("conv_bias"),
        offset_of!(ffi::OnecatGdnStepDesc, conv_bias),
    ),
    (
        "OnecatGdnStepDesc",
        Some("a_log"),
        offset_of!(ffi::OnecatGdnStepDesc, a_log),
    ),
    (
        "OnecatGdnStepDesc",
        Some("dt_bias"),
        offset_of!(ffi::OnecatGdnStepDesc, dt_bias),
    ),
    (
        "OnecatGdnStepDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatGdnStepDesc, norm_weight),
    ),
    (
        "OnecatGdnStepDesc",
        Some("conv_state"),
        offset_of!(ffi::OnecatGdnStepDesc, conv_state),
    ),
    (
        "OnecatGdnStepDesc",
        Some("ssm_state"),
        offset_of!(ffi::OnecatGdnStepDesc, ssm_state),
    ),
    (
        "OnecatGdnStepDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatGdnStepDesc, state_slots),
    ),
    (
        "OnecatGdnStepDesc",
        Some("out_state_slots"),
        offset_of!(ffi::OnecatGdnStepDesc, out_state_slots),
    ),
    (
        "OnecatGdnStepDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatGdnStepDesc, query_start_loc),
    ),
    (
        "OnecatGdnStepDesc",
        Some("output"),
        offset_of!(ffi::OnecatGdnStepDesc, output),
    ),
    (
        "OnecatGdnStepDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatGdnStepDesc, workspace),
    ),
    (
        "OnecatGdnStepDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatGdnStepDesc, workspace_bytes),
    ),
    (
        "OnecatGdnStepDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatGdnStepDesc, num_seqs),
    ),
    (
        "OnecatGdnStepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatGdnStepDesc, num_tokens),
    ),
    (
        "OnecatGdnStepDesc",
        Some("num_k_heads"),
        offset_of!(ffi::OnecatGdnStepDesc, num_k_heads),
    ),
    (
        "OnecatGdnStepDesc",
        Some("num_v_heads"),
        offset_of!(ffi::OnecatGdnStepDesc, num_v_heads),
    ),
    (
        "OnecatGdnStepDesc",
        Some("k_head_dim"),
        offset_of!(ffi::OnecatGdnStepDesc, k_head_dim),
    ),
    (
        "OnecatGdnStepDesc",
        Some("v_head_dim"),
        offset_of!(ffi::OnecatGdnStepDesc, v_head_dim),
    ),
    (
        "OnecatGdnStepDesc",
        Some("conv_kernel"),
        offset_of!(ffi::OnecatGdnStepDesc, conv_kernel),
    ),
    (
        "OnecatGdnStepDesc",
        Some("rms_eps"),
        offset_of!(ffi::OnecatGdnStepDesc, rms_eps),
    ),
    (
        "OnecatGdnStepDesc",
        Some("dt_bias_fp32"),
        offset_of!(ffi::OnecatGdnStepDesc, dt_bias_fp32),
    ),
    (
        "OnecatGdnStepDesc",
        Some("gemma_norm"),
        offset_of!(ffi::OnecatGdnStepDesc, gemma_norm),
    ),
    (
        "OnecatGdnSplitDesc",
        None,
        size_of::<ffi::OnecatGdnSplitDesc>(),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("mixed_qkvz"),
        offset_of!(ffi::OnecatGdnSplitDesc, mixed_qkvz),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("mixed_ba"),
        offset_of!(ffi::OnecatGdnSplitDesc, mixed_ba),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("out_qkv"),
        offset_of!(ffi::OnecatGdnSplitDesc, out_qkv),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("out_z"),
        offset_of!(ffi::OnecatGdnSplitDesc, out_z),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("out_b"),
        offset_of!(ffi::OnecatGdnSplitDesc, out_b),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("out_a"),
        offset_of!(ffi::OnecatGdnSplitDesc, out_a),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatGdnSplitDesc, num_tokens),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("qkv_dim"),
        offset_of!(ffi::OnecatGdnSplitDesc, qkv_dim),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("z_dim"),
        offset_of!(ffi::OnecatGdnSplitDesc, z_dim),
    ),
    (
        "OnecatGdnSplitDesc",
        Some("ba_dim"),
        offset_of!(ffi::OnecatGdnSplitDesc, ba_dim),
    ),
    (
        "OnecatSconvStepDesc",
        None,
        size_of::<ffi::OnecatSconvStepDesc>(),
    ),
    (
        "OnecatSconvStepDesc",
        Some("input"),
        offset_of!(ffi::OnecatSconvStepDesc, input),
    ),
    (
        "OnecatSconvStepDesc",
        Some("weight"),
        offset_of!(ffi::OnecatSconvStepDesc, weight),
    ),
    (
        "OnecatSconvStepDesc",
        Some("bias"),
        offset_of!(ffi::OnecatSconvStepDesc, bias),
    ),
    (
        "OnecatSconvStepDesc",
        Some("conv_state"),
        offset_of!(ffi::OnecatSconvStepDesc, conv_state),
    ),
    (
        "OnecatSconvStepDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatSconvStepDesc, state_slots),
    ),
    (
        "OnecatSconvStepDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatSconvStepDesc, query_start_loc),
    ),
    (
        "OnecatSconvStepDesc",
        Some("output"),
        offset_of!(ffi::OnecatSconvStepDesc, output),
    ),
    (
        "OnecatSconvStepDesc",
        Some("replay_inputs"),
        offset_of!(ffi::OnecatSconvStepDesc, replay_inputs),
    ),
    (
        "OnecatSconvStepDesc",
        Some("replay_lens"),
        offset_of!(ffi::OnecatSconvStepDesc, replay_lens),
    ),
    (
        "OnecatSconvStepDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSconvStepDesc, num_seqs),
    ),
    (
        "OnecatSconvStepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSconvStepDesc, num_tokens),
    ),
    (
        "OnecatSconvStepDesc",
        Some("channels"),
        offset_of!(ffi::OnecatSconvStepDesc, channels),
    ),
    (
        "OnecatSconvStepDesc",
        Some("kernel_size"),
        offset_of!(ffi::OnecatSconvStepDesc, kernel_size),
    ),
    (
        "OnecatSconvStepDesc",
        Some("replay_capacity"),
        offset_of!(ffi::OnecatSconvStepDesc, replay_capacity),
    ),
    (
        "OnecatSconvStepDesc",
        Some("apply_silu"),
        offset_of!(ffi::OnecatSconvStepDesc, apply_silu),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        None,
        size_of::<ffi::OnecatGdnVerify3In1Desc>(),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("qkv_ptr"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, qkv_ptr),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("z_ptr"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, z_ptr),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("b_ptr"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, b_ptr),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("a_ptr"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, a_ptr),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("conv_weight"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, conv_weight),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("conv_bias"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, conv_bias),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("a_log"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, a_log),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("dt_bias"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, dt_bias),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, norm_weight),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("conv_state"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, conv_state),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("ssm_state"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, ssm_state),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("rbuf"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, rbuf),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("conv_hist"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, conv_hist),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("state_slots"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, state_slots),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, query_start_loc),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("replay_lens"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, replay_lens),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("rmap"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, rmap),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("output"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, output),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("out_k16"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, out_k16),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("o_f32_scratch"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, o_f32_scratch),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, num_seqs),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, num_tokens),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("num_k_heads"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, num_k_heads),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("num_v_heads"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, num_v_heads),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("num_slots"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, num_slots),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("rbuf_nmax"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, rbuf_nmax),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("qkv_row_stride"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, qkv_row_stride),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("z_row_stride"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, z_row_stride),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("ba_row_stride"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, ba_row_stride),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("rms_eps"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, rms_eps),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("dt_bias_fp32"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, dt_bias_fp32),
    ),
    (
        "OnecatGdnVerify3In1Desc",
        Some("gemma_norm"),
        offset_of!(ffi::OnecatGdnVerify3In1Desc, gemma_norm),
    ),
    (
        "OnecatVisionPatchifyDesc",
        None,
        size_of::<ffi::OnecatVisionPatchifyDesc>(),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("src_rgb_u8"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, src_rgb_u8),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("dst_fp16"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, dst_fp16),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("num_patches"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, num_patches),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("patch_dim"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, patch_dim),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("mean_r"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, mean_r),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("mean_g"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, mean_g),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("mean_b"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, mean_b),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("std_r"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, std_r),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("std_g"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, std_g),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("std_b"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, std_b),
    ),
    (
        "OnecatVisionPatchifyDesc",
        Some("dst_channel_first"),
        offset_of!(ffi::OnecatVisionPatchifyDesc, dst_channel_first),
    ),
    (
        "OnecatVisionLayerNormDesc",
        None,
        size_of::<ffi::OnecatVisionLayerNormDesc>(),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("input"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, input),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("residual_in"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, residual_in),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("gamma"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, gamma),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("beta"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, beta),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("output"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, output),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("residual_out"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, residual_out),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, num_tokens),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, hidden_size),
    ),
    (
        "OnecatVisionLayerNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatVisionLayerNormDesc, eps),
    ),
    (
        "OnecatVisionRope2dDesc",
        None,
        size_of::<ffi::OnecatVisionRope2dDesc>(),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("q_inout"),
        offset_of!(ffi::OnecatVisionRope2dDesc, q_inout),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("k_inout"),
        offset_of!(ffi::OnecatVisionRope2dDesc, k_inout),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("rotary_pos_cos"),
        offset_of!(ffi::OnecatVisionRope2dDesc, rotary_pos_cos),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("rotary_pos_sin"),
        offset_of!(ffi::OnecatVisionRope2dDesc, rotary_pos_sin),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("total_tokens"),
        offset_of!(ffi::OnecatVisionRope2dDesc, total_tokens),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("num_heads"),
        offset_of!(ffi::OnecatVisionRope2dDesc, num_heads),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatVisionRope2dDesc, head_dim),
    ),
    (
        "OnecatVisionRope2dDesc",
        Some("neox_style"),
        offset_of!(ffi::OnecatVisionRope2dDesc, neox_style),
    ),
    (
        "OnecatVisionSdpaDesc",
        None,
        size_of::<ffi::OnecatVisionSdpaDesc>(),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("q"),
        offset_of!(ffi::OnecatVisionSdpaDesc, q),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("k"),
        offset_of!(ffi::OnecatVisionSdpaDesc, k),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("v"),
        offset_of!(ffi::OnecatVisionSdpaDesc, v),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("cu_seqlens"),
        offset_of!(ffi::OnecatVisionSdpaDesc, cu_seqlens),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("output"),
        offset_of!(ffi::OnecatVisionSdpaDesc, output),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("total_tokens"),
        offset_of!(ffi::OnecatVisionSdpaDesc, total_tokens),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("num_images"),
        offset_of!(ffi::OnecatVisionSdpaDesc, num_images),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("num_heads"),
        offset_of!(ffi::OnecatVisionSdpaDesc, num_heads),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatVisionSdpaDesc, head_dim),
    ),
    (
        "OnecatVisionSdpaDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatVisionSdpaDesc, softmax_scale),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        None,
        size_of::<ffi::OnecatVisionSpatialMergeDesc>(),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("input"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, input),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("output"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, output),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("grid_hw"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, grid_hw),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("cu_seqlens"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, cu_seqlens),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("num_images"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, num_images),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("num_patches"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, num_patches),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, hidden_size),
    ),
    (
        "OnecatVisionSpatialMergeDesc",
        Some("merge_size"),
        offset_of!(ffi::OnecatVisionSpatialMergeDesc, merge_size),
    ),
    ("OnecatDeviceInfo", None, size_of::<ffi::OnecatDeviceInfo>()),
    (
        "OnecatDeviceInfo",
        Some("device_id"),
        offset_of!(ffi::OnecatDeviceInfo, device_id),
    ),
    (
        "OnecatDeviceInfo",
        Some("sm_major"),
        offset_of!(ffi::OnecatDeviceInfo, sm_major),
    ),
    (
        "OnecatDeviceInfo",
        Some("sm_minor"),
        offset_of!(ffi::OnecatDeviceInfo, sm_minor),
    ),
    (
        "OnecatDeviceInfo",
        Some("sm_count"),
        offset_of!(ffi::OnecatDeviceInfo, sm_count),
    ),
    (
        "OnecatDeviceInfo",
        Some("sm_clock_mhz"),
        offset_of!(ffi::OnecatDeviceInfo, sm_clock_mhz),
    ),
    (
        "OnecatDeviceInfo",
        Some("mem_clock_mhz"),
        offset_of!(ffi::OnecatDeviceInfo, mem_clock_mhz),
    ),
    (
        "OnecatDeviceInfo",
        Some("total_vram_bytes"),
        offset_of!(ffi::OnecatDeviceInfo, total_vram_bytes),
    ),
    (
        "OnecatDeviceInfo",
        Some("nvlink_peers_mask"),
        offset_of!(ffi::OnecatDeviceInfo, nvlink_peers_mask),
    ),
    (
        "OnecatDeviceInfo",
        Some("ecc_uncorrected"),
        offset_of!(ffi::OnecatDeviceInfo, ecc_uncorrected),
    ),
    (
        "OnecatDeviceInfo",
        Some("name"),
        offset_of!(ffi::OnecatDeviceInfo, name),
    ),
    (
        "OnecatVramPoolStats",
        None,
        size_of::<ffi::OnecatVramPoolStats>(),
    ),
    (
        "OnecatVramPoolStats",
        Some("capacity_bytes"),
        offset_of!(ffi::OnecatVramPoolStats, capacity_bytes),
    ),
    (
        "OnecatVramPoolStats",
        Some("allocated_bytes"),
        offset_of!(ffi::OnecatVramPoolStats, allocated_bytes),
    ),
    (
        "OnecatVramPoolStats",
        Some("peak_bytes"),
        offset_of!(ffi::OnecatVramPoolStats, peak_bytes),
    ),
    (
        "OnecatVramPoolStats",
        Some("num_live_blocks"),
        offset_of!(ffi::OnecatVramPoolStats, num_live_blocks),
    ),
    (
        "OnecatVramPoolStats",
        Some("num_free_blocks"),
        offset_of!(ffi::OnecatVramPoolStats, num_free_blocks),
    ),
    (
        "OnecatAbiLayoutEntry",
        None,
        size_of::<ffi::OnecatAbiLayoutEntry>(),
    ),
    (
        "OnecatAbiLayoutEntry",
        Some("struct_name"),
        offset_of!(ffi::OnecatAbiLayoutEntry, struct_name),
    ),
    (
        "OnecatAbiLayoutEntry",
        Some("field_name"),
        offset_of!(ffi::OnecatAbiLayoutEntry, field_name),
    ),
    (
        "OnecatAbiLayoutEntry",
        Some("size_or_offset"),
        offset_of!(ffi::OnecatAbiLayoutEntry, size_or_offset),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        None,
        size_of::<ffi::OnecatSpecConvPrepareDesc>(),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("input"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, input),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("weight"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, weight),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("packed_weight"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, packed_weight),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("base_s0"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, base_s0),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("conv_out"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, conv_out),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("coeff_side1"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, coeff_side1),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, num_tokens),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, hidden_size),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("num_groups"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, num_groups),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, block_size),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("tile"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, tile),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("warps"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, warps),
    ),
    (
        "OnecatSpecConvPrepareDesc",
        Some("output_scale"),
        offset_of!(ffi::OnecatSpecConvPrepareDesc, output_scale),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        None,
        size_of::<ffi::OnecatSpecGateUpSiluDesc>(),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("x"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, x),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("gate_up_weight"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, gate_up_weight),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("output"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, output),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("output_scales"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, output_scales),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, workspace),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, workspace_bytes),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, num_tokens),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("inter_size"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, inter_size),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("k"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, k),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("inv_input_scale"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, inv_input_scale),
    ),
    (
        "OnecatSpecGateUpSiluDesc",
        Some("gate_up_scale"),
        offset_of!(ffi::OnecatSpecGateUpSiluDesc, gate_up_scale),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        None,
        size_of::<ffi::OnecatSpecGemmWmmaDesc>(),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("input"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, input),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("weight"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, weight),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("output"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, output),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, workspace),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, workspace_bytes),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("m"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, m),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("n"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, n),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("k"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, k),
    ),
    (
        "OnecatSpecGemmWmmaDesc",
        Some("inv_input_scale"),
        offset_of!(ffi::OnecatSpecGemmWmmaDesc, inv_input_scale),
    ),
    (
        "OnecatHcPeerReduceDesc",
        None,
        size_of::<ffi::OnecatHcPeerReduceDesc>(),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("first"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, first),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("second"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, second),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("x_residual"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, x_residual),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("inj_logits"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, inj_logits),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("norm_w"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, norm_w),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("next_w_inj"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, next_w_inj),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("out_hyper"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, out_hyper),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("out_normed"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, out_normed),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("out_next_inj"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, out_next_inj),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("valid_rows"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, valid_rows),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("stride_rows"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, stride_rows),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("local_rows"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, local_rows),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("eps"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, eps),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("per_branch_weight"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, per_branch_weight),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("skip_stage"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, skip_stage),
    ),
    (
        "OnecatHcPeerReduceDesc",
        Some("pre_scaled8"),
        offset_of!(ffi::OnecatHcPeerReduceDesc, pre_scaled8),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        None,
        size_of::<ffi::OnecatHcPeerUpMixDesc>(),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        Some("x_normed"),
        offset_of!(ffi::OnecatHcPeerUpMixDesc, x_normed),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        Some("lora"),
        offset_of!(ffi::OnecatHcPeerUpMixDesc, lora),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        Some("w_up"),
        offset_of!(ffi::OnecatHcPeerUpMixDesc, w_up),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        Some("out_hidden"),
        offset_of!(ffi::OnecatHcPeerUpMixDesc, out_hidden),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        Some("stride_rows"),
        offset_of!(ffi::OnecatHcPeerUpMixDesc, stride_rows),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        Some("local_rows"),
        offset_of!(ffi::OnecatHcPeerUpMixDesc, local_rows),
    ),
    (
        "OnecatHcPeerUpMixDesc",
        Some("out_rows"),
        offset_of!(ffi::OnecatHcPeerUpMixDesc, out_rows),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        None,
        size_of::<ffi::OnecatHcPeerExchangeDesc>(),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("partial"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, partial),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("x_hyper"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, x_hyper),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("inj_logits"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, inj_logits),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("norm_w"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, norm_w),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("w_down"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, w_down),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("w_up"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, w_up),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("w_inj"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, w_inj),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, workspace),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, workspace_bytes),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("valid_rows"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, valid_rows),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("stride_rows"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, stride_rows),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("local_rows"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, local_rows),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("eps"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, eps),
    ),
    (
        "OnecatHcPeerExchangeDesc",
        Some("per_branch_weight"),
        offset_of!(ffi::OnecatHcPeerExchangeDesc, per_branch_weight),
    ),
    (
        "OnecatSconvResidualDesc",
        None,
        size_of::<ffi::OnecatSconvResidualDesc>(),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("input"),
        offset_of!(ffi::OnecatSconvResidualDesc, input),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("weight"),
        offset_of!(ffi::OnecatSconvResidualDesc, weight),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("residual"),
        offset_of!(ffi::OnecatSconvResidualDesc, residual),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("addend"),
        offset_of!(ffi::OnecatSconvResidualDesc, addend),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("conv_state"),
        offset_of!(ffi::OnecatSconvResidualDesc, conv_state),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatSconvResidualDesc, state_slots),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatSconvResidualDesc, query_start_loc),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("output"),
        offset_of!(ffi::OnecatSconvResidualDesc, output),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSconvResidualDesc, num_seqs),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSconvResidualDesc, num_tokens),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("channels"),
        offset_of!(ffi::OnecatSconvResidualDesc, channels),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("kernel_size"),
        offset_of!(ffi::OnecatSconvResidualDesc, kernel_size),
    ),
    (
        "OnecatSconvResidualDesc",
        Some("output_scale"),
        offset_of!(ffi::OnecatSconvResidualDesc, output_scale),
    ),
    (
        "OnecatSconvDynamicDesc",
        None,
        size_of::<ffi::OnecatSconvDynamicDesc>(),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("input"),
        offset_of!(ffi::OnecatSconvDynamicDesc, input),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("static_weight"),
        offset_of!(ffi::OnecatSconvDynamicDesc, static_weight),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("dyn_weight"),
        offset_of!(ffi::OnecatSconvDynamicDesc, dyn_weight),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("conv_state"),
        offset_of!(ffi::OnecatSconvDynamicDesc, conv_state),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatSconvDynamicDesc, state_slots),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatSconvDynamicDesc, query_start_loc),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("output"),
        offset_of!(ffi::OnecatSconvDynamicDesc, output),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSconvDynamicDesc, num_seqs),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatSconvDynamicDesc, num_tokens),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("num_heads"),
        offset_of!(ffi::OnecatSconvDynamicDesc, num_heads),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatSconvDynamicDesc, head_dim),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("kernel_size"),
        offset_of!(ffi::OnecatSconvDynamicDesc, kernel_size),
    ),
    (
        "OnecatSconvDynamicDesc",
        Some("output_scale"),
        offset_of!(ffi::OnecatSconvDynamicDesc, output_scale),
    ),
    (
        "OnecatAttnResStackDesc",
        None,
        size_of::<ffi::OnecatAttnResStackDesc>(),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("stack"),
        offset_of!(ffi::OnecatAttnResStackDesc, stack),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("last"),
        offset_of!(ffi::OnecatAttnResStackDesc, last),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("addend"),
        offset_of!(ffi::OnecatAttnResStackDesc, addend),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("queries_fp32"),
        offset_of!(ffi::OnecatAttnResStackDesc, queries_fp32),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatAttnResStackDesc, norm_weight),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("output"),
        offset_of!(ffi::OnecatAttnResStackDesc, output),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatAttnResStackDesc, num_tokens),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("num_stack"),
        offset_of!(ffi::OnecatAttnResStackDesc, num_stack),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("num_queries"),
        offset_of!(ffi::OnecatAttnResStackDesc, num_queries),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatAttnResStackDesc, hidden_size),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("stack_stride_tokens"),
        offset_of!(ffi::OnecatAttnResStackDesc, stack_stride_tokens),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("eps"),
        offset_of!(ffi::OnecatAttnResStackDesc, eps),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatAttnResStackDesc, norm_eps),
    ),
    (
        "OnecatAttnResStackDesc",
        Some("normalize_values"),
        offset_of!(ffi::OnecatAttnResStackDesc, normalize_values),
    ),
    (
        "OnecatLoopControllerDesc",
        None,
        size_of::<ffi::OnecatLoopControllerDesc>(),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("dest_fp32"),
        offset_of!(ffi::OnecatLoopControllerDesc, dest_fp32),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("msg_fp32"),
        offset_of!(ffi::OnecatLoopControllerDesc, msg_fp32),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("gain_forget_fp32"),
        offset_of!(ffi::OnecatLoopControllerDesc, gain_forget_fp32),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatLoopControllerDesc, norm_weight),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("output_fp16"),
        offset_of!(ffi::OnecatLoopControllerDesc, output_fp16),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("num_streams"),
        offset_of!(ffi::OnecatLoopControllerDesc, num_streams),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("num_dest_streams"),
        offset_of!(ffi::OnecatLoopControllerDesc, num_dest_streams),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("num_norm_streams"),
        offset_of!(ffi::OnecatLoopControllerDesc, num_norm_streams),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatLoopControllerDesc, num_tokens),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatLoopControllerDesc, hidden_size),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("eps"),
        offset_of!(ffi::OnecatLoopControllerDesc, eps),
    ),
    (
        "OnecatLoopControllerDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatLoopControllerDesc, norm_eps),
    ),
    (
        "OnecatQrClipScaleDesc",
        None,
        size_of::<ffi::OnecatQrClipScaleDesc>(),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("q_inout"),
        offset_of!(ffi::OnecatQrClipScaleDesc, q_inout),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("r_inout"),
        offset_of!(ffi::OnecatQrClipScaleDesc, r_inout),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("q_scale"),
        offset_of!(ffi::OnecatQrClipScaleDesc, q_scale),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("r_scale"),
        offset_of!(ffi::OnecatQrClipScaleDesc, r_scale),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("tau_fp32"),
        offset_of!(ffi::OnecatQrClipScaleDesc, tau_fp32),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatQrClipScaleDesc, num_tokens),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatQrClipScaleDesc, num_q_heads),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatQrClipScaleDesc, head_dim),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("d_rel"),
        offset_of!(ffi::OnecatQrClipScaleDesc, d_rel),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("qk_clip_threshold"),
        offset_of!(ffi::OnecatQrClipScaleDesc, qk_clip_threshold),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("rel_clip_threshold"),
        offset_of!(ffi::OnecatQrClipScaleDesc, rel_clip_threshold),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("eps"),
        offset_of!(ffi::OnecatQrClipScaleDesc, eps),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("q_scale_per_head_only"),
        offset_of!(ffi::OnecatQrClipScaleDesc, q_scale_per_head_only),
    ),
    (
        "OnecatQrClipScaleDesc",
        Some("r_scale_per_head_only"),
        offset_of!(ffi::OnecatQrClipScaleDesc, r_scale_per_head_only),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        None,
        size_of::<ffi::OnecatKvClipNormWriteDesc>(),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("k"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, k),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("v"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, v),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("slot_mapping"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, slot_mapping),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, k_cache),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, v_cache),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, k_scales),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, v_scales),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, num_tokens),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, num_kv_heads),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, head_dim),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, block_size),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("qk_clip_threshold"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, qk_clip_threshold),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("eps"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, eps),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("normalize_v_no_gamma"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, normalize_v_no_gamma),
    ),
    (
        "OnecatKvClipNormWriteDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatKvClipNormWriteDesc, kv_codec),
    ),
    (
        "OnecatRelPagedAttnDesc",
        None,
        size_of::<ffi::OnecatRelPagedAttnDesc>(),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("q"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, q),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("r"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, r),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("rel_logits_proj"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, rel_logits_proj),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, k_cache),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, v_cache),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, k_scales),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, v_scales),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, block_table),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, seq_lens),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, query_start_loc),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("gate"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, gate),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("sinks"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, sinks),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("output"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, output),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, workspace),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, workspace_bytes),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, num_seqs),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, num_tokens),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("max_q_len"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, max_q_len),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("max_kv_len"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, max_kv_len),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, max_blocks_per_seq),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, num_q_heads),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, num_kv_heads),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, head_dim),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("d_rel"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, d_rel),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("rel_extent"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, rel_extent),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, block_size),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("sliding_window"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, sliding_window),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, softmax_scale),
    ),
    (
        "OnecatRelPagedAttnDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatRelPagedAttnDesc, kv_codec),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        None,
        size_of::<ffi::OnecatMoeNvfp4SoftcapDesc>(),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, hidden_states),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w13_codes"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w13_codes),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w13_scales"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w13_scales),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w13_gscales"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w13_gscales),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w13_global_scale_host"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w13_global_scale_host),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w2_codes"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w2_codes),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w2_scales"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w2_scales),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w2_gscales"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w2_gscales),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("w2_global_scale_host"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, w2_global_scale_host),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, expert_ids),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, expert_weights),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, output),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, workspace),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, workspace_bytes),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, num_tokens),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, num_experts),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, top_k),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, hidden_size),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, intermediate_size),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("gate_softcap"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, gate_softcap),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("up_softcap"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, up_softcap),
    ),
    (
        "OnecatMoeNvfp4SoftcapDesc",
        Some("layout"),
        offset_of!(ffi::OnecatMoeNvfp4SoftcapDesc, layout),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        None,
        size_of::<ffi::OnecatMoeDenseSoftcapDesc>(),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, hidden_states),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("w13_weight"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, w13_weight),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("w2_weight"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, w2_weight),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, expert_ids),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, expert_weights),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, output),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, workspace),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, workspace_bytes),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, num_tokens),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, num_experts),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, top_k),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, hidden_size),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, intermediate_size),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("gate_softcap"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, gate_softcap),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("up_softcap"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, up_softcap),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("weight_dtype"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, weight_dtype),
    ),
    (
        "OnecatMoeDenseSoftcapDesc",
        Some("out_fp32"),
        offset_of!(ffi::OnecatMoeDenseSoftcapDesc, out_fp32),
    ),
    (
        "OnecatLogitSoftcapDesc",
        None,
        size_of::<ffi::OnecatLogitSoftcapDesc>(),
    ),
    (
        "OnecatLogitSoftcapDesc",
        Some("logits"),
        offset_of!(ffi::OnecatLogitSoftcapDesc, logits),
    ),
    (
        "OnecatLogitSoftcapDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatLogitSoftcapDesc, num_rows),
    ),
    (
        "OnecatLogitSoftcapDesc",
        Some("local_vocab_size"),
        offset_of!(ffi::OnecatLogitSoftcapDesc, local_vocab_size),
    ),
    (
        "OnecatLogitSoftcapDesc",
        Some("vocab_offset"),
        offset_of!(ffi::OnecatLogitSoftcapDesc, vocab_offset),
    ),
    (
        "OnecatLogitSoftcapDesc",
        Some("unpadded_vocab_size"),
        offset_of!(ffi::OnecatLogitSoftcapDesc, unpadded_vocab_size),
    ),
    (
        "OnecatLogitSoftcapDesc",
        Some("softcap"),
        offset_of!(ffi::OnecatLogitSoftcapDesc, softcap),
    ),
    (
        "OnecatLogitSoftcapDesc",
        Some("logits_fp32"),
        offset_of!(ffi::OnecatLogitSoftcapDesc, logits_fp32),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        None,
        size_of::<ffi::OnecatSpecMixRmsNormDesc>(),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("taps"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, taps),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("row_indices"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, row_indices),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("alpha_fp32"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, alpha_fp32),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("norm_weight"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, norm_weight),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("output"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, output),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, num_rows),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("num_taps"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, num_taps),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("tap_stride_tokens"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, tap_stride_tokens),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, hidden_size),
    ),
    (
        "OnecatSpecMixRmsNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatSpecMixRmsNormDesc, eps),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        None,
        size_of::<ffi::OnecatSpecRnnMarkovDesc>(),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("ctx_fp32"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, ctx_fp32),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("w_state_fp16"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, w_state_fp16),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("markov_w1_fp16"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, markov_w1_fp16),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("prev_tokens"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, prev_tokens),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("state_inout_fp32"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, state_inout_fp32),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("latent_out_fp16"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, latent_out_fp16),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("base_logits"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, base_logits),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("fold_weight_fp16"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, fold_weight_fp16),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("fold_bias_fp32"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, fold_bias_fp32),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("out_max_vals"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, out_max_vals),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("out_max_ids"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, out_max_ids),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, workspace),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, workspace_bytes),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, num_seqs),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("rank_dim"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, rank_dim),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("local_vocab_size"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, local_vocab_size),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("vocab_offset"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, vocab_offset),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("unpadded_vocab_size"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, unpadded_vocab_size),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("base_row_stride"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, base_row_stride),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("softcap"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, softcap),
    ),
    (
        "OnecatSpecRnnMarkovDesc",
        Some("base_logits_fp32"),
        offset_of!(ffi::OnecatSpecRnnMarkovDesc, base_logits_fp32),
    ),
    (
        "OnecatDenseLinearExDesc",
        None,
        size_of::<ffi::OnecatDenseLinearExDesc>(),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("a_fp16"),
        offset_of!(ffi::OnecatDenseLinearExDesc, a_fp16),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("a_k16"),
        offset_of!(ffi::OnecatDenseLinearExDesc, a_k16),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("w_codes"),
        offset_of!(ffi::OnecatDenseLinearExDesc, w_codes),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("w_scales"),
        offset_of!(ffi::OnecatDenseLinearExDesc, w_scales),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("w_zeros"),
        offset_of!(ffi::OnecatDenseLinearExDesc, w_zeros),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("global_scales"),
        offset_of!(ffi::OnecatDenseLinearExDesc, global_scales),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("ba_fp16_weight"),
        offset_of!(ffi::OnecatDenseLinearExDesc, ba_fp16_weight),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("outputs"),
        offset_of!(ffi::OnecatDenseLinearExDesc, outputs),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("out_k16"),
        offset_of!(ffi::OnecatDenseLinearExDesc, out_k16),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("out_ba"),
        offset_of!(ffi::OnecatDenseLinearExDesc, out_ba),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("w_n_list"),
        offset_of!(ffi::OnecatDenseLinearExDesc, w_n_list),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("out_n_list"),
        offset_of!(ffi::OnecatDenseLinearExDesc, out_n_list),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatDenseLinearExDesc, workspace),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatDenseLinearExDesc, workspace_bytes),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("slot0_peer0"),
        offset_of!(ffi::OnecatDenseLinearExDesc, slot0_peer0),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("slot0_peer1"),
        offset_of!(ffi::OnecatDenseLinearExDesc, slot0_peer1),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("slot0_peer2"),
        offset_of!(ffi::OnecatDenseLinearExDesc, slot0_peer2),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("slot1_peer0"),
        offset_of!(ffi::OnecatDenseLinearExDesc, slot1_peer0),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("slot1_peer1"),
        offset_of!(ffi::OnecatDenseLinearExDesc, slot1_peer1),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("slot1_peer2"),
        offset_of!(ffi::OnecatDenseLinearExDesc, slot1_peer2),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("push_gen"),
        offset_of!(ffi::OnecatDenseLinearExDesc, push_gen),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("push_world_size"),
        offset_of!(ffi::OnecatDenseLinearExDesc, push_world_size),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("num_weights"),
        offset_of!(ffi::OnecatDenseLinearExDesc, num_weights),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("num_outs"),
        offset_of!(ffi::OnecatDenseLinearExDesc, num_outs),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("n_ba"),
        offset_of!(ffi::OnecatDenseLinearExDesc, n_ba),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("m"),
        offset_of!(ffi::OnecatDenseLinearExDesc, m),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("k"),
        offset_of!(ffi::OnecatDenseLinearExDesc, k),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("block_n"),
        offset_of!(ffi::OnecatDenseLinearExDesc, block_n),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("block_k"),
        offset_of!(ffi::OnecatDenseLinearExDesc, block_k),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("weight_dtype"),
        offset_of!(ffi::OnecatDenseLinearExDesc, weight_dtype),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("layout"),
        offset_of!(ffi::OnecatDenseLinearExDesc, layout),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("ggml_type"),
        offset_of!(ffi::OnecatDenseLinearExDesc, ggml_type),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("fuse_silu_mul"),
        offset_of!(ffi::OnecatDenseLinearExDesc, fuse_silu_mul),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("has_zero_point"),
        offset_of!(ffi::OnecatDenseLinearExDesc, has_zero_point),
    ),
    (
        "OnecatDenseLinearExDesc",
        Some("zeros_are_fp16"),
        offset_of!(ffi::OnecatDenseLinearExDesc, zeros_are_fp16),
    ),
    (
        "OnecatDcpSlotMapDesc",
        None,
        size_of::<ffi::OnecatDcpSlotMapDesc>(),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("virtual_slots"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, virtual_slots),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("phys_slots"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, phys_slots),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, num_tokens),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, block_size),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, dcp_size),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, dcp_rank),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, virtual_dummy_block),
    ),
    (
        "OnecatDcpSlotMapDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatDcpSlotMapDesc, phys_dummy_block),
    ),
    (
        "OnecatDcpPagedLseDesc",
        None,
        size_of::<ffi::OnecatDcpPagedLseDesc>(),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("q"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, q),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, k_cache),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, v_cache),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, k_scales),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, v_scales),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, block_table),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("topk_pages"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, topk_pages),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, seq_lens),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, query_start_loc),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("query_positions"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, query_positions),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("out_local"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, out_local),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("lse_local"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, lse_local),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, workspace),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, workspace_bytes),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("peer_stride_bytes"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, peer_stride_bytes),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, num_seqs),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, num_tokens),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("max_q_len"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, max_q_len),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("max_kv_len"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, max_kv_len),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, max_blocks_per_seq),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("topk_num_pages"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, topk_num_pages),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, dcp_size),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, dcp_rank),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, virtual_dummy_block),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, phys_dummy_block),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("local_q_heads"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, local_q_heads),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, num_kv_heads),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, head_dim),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, block_size),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, softmax_scale),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, kv_codec),
    ),
    (
        "OnecatDcpPagedLseDesc",
        Some("is_causal"),
        offset_of!(ffi::OnecatDcpPagedLseDesc, is_causal),
    ),
    (
        "OnecatDcpLseCombineDesc",
        None,
        size_of::<ffi::OnecatDcpLseCombineDesc>(),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("out_partials"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, out_partials),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("lse_partials"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, lse_partials),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("peer_out_base"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, peer_out_base),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("peer_lse_base"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, peer_lse_base),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("q_gate"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, q_gate),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("output"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, output),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("peer_stride_bytes"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, peer_stride_bytes),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, num_tokens),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, num_q_heads),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, head_dim),
    ),
    (
        "OnecatDcpLseCombineDesc",
        Some("num_shards"),
        offset_of!(ffi::OnecatDcpLseCombineDesc, num_shards),
    ),
    (
        "OnecatLoraBgmvDesc",
        None,
        size_of::<ffi::OnecatLoraBgmvDesc>(),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("input"),
        offset_of!(ffi::OnecatLoraBgmvDesc, input),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("output"),
        offset_of!(ffi::OnecatLoraBgmvDesc, output),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("lora_a"),
        offset_of!(ffi::OnecatLoraBgmvDesc, lora_a),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("lora_b"),
        offset_of!(ffi::OnecatLoraBgmvDesc, lora_b),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("adapter_scales"),
        offset_of!(ffi::OnecatLoraBgmvDesc, adapter_scales),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("adapter_ranks"),
        offset_of!(ffi::OnecatLoraBgmvDesc, adapter_ranks),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("token_adapters"),
        offset_of!(ffi::OnecatLoraBgmvDesc, token_adapters),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("scratch"),
        offset_of!(ffi::OnecatLoraBgmvDesc, scratch),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatLoraBgmvDesc, num_tokens),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("in_features"),
        offset_of!(ffi::OnecatLoraBgmvDesc, in_features),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("out_features"),
        offset_of!(ffi::OnecatLoraBgmvDesc, out_features),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("num_adapters"),
        offset_of!(ffi::OnecatLoraBgmvDesc, num_adapters),
    ),
    (
        "OnecatLoraBgmvDesc",
        Some("max_rank"),
        offset_of!(ffi::OnecatLoraBgmvDesc, max_rank),
    ),
    (
        "OnecatBackendInfo",
        None,
        size_of::<ffi::OnecatBackendInfo>(),
    ),
    (
        "OnecatBackendInfo",
        Some("abi_version"),
        offset_of!(ffi::OnecatBackendInfo, abi_version),
    ),
    (
        "OnecatBackendInfo",
        Some("min_sm"),
        offset_of!(ffi::OnecatBackendInfo, min_sm),
    ),
    (
        "OnecatBackendInfo",
        Some("max_sm"),
        offset_of!(ffi::OnecatBackendInfo, max_sm),
    ),
    (
        "OnecatBackendInfo",
        Some("caps_mask"),
        offset_of!(ffi::OnecatBackendInfo, caps_mask),
    ),
    (
        "OnecatBackendInfo",
        Some("arch_name"),
        offset_of!(ffi::OnecatBackendInfo, arch_name),
    ),
    (
        "OnecatBackendInfo",
        Some("backend_lib"),
        offset_of!(ffi::OnecatBackendInfo, backend_lib),
    ),
    (
        "OnecatSmPartitionInfo",
        None,
        size_of::<ffi::OnecatSmPartitionInfo>(),
    ),
    (
        "OnecatSmPartitionInfo",
        Some("device_id"),
        offset_of!(ffi::OnecatSmPartitionInfo, device_id),
    ),
    (
        "OnecatSmPartitionInfo",
        Some("requested_sms"),
        offset_of!(ffi::OnecatSmPartitionInfo, requested_sms),
    ),
    (
        "OnecatSmPartitionInfo",
        Some("granted_sms"),
        offset_of!(ffi::OnecatSmPartitionInfo, granted_sms),
    ),
    (
        "OnecatSmPartitionInfo",
        Some("total_sms"),
        offset_of!(ffi::OnecatSmPartitionInfo, total_sms),
    ),
    (
        "OnecatSmPartitionInfo",
        Some("driver_version"),
        offset_of!(ffi::OnecatSmPartitionInfo, driver_version),
    ),
    (
        "OnecatSmPartitionInfo",
        Some("green_ctx_active"),
        offset_of!(ffi::OnecatSmPartitionInfo, green_ctx_active),
    ),
    (
        "OnecatSpecTreeDesc",
        None,
        size_of::<ffi::OnecatSpecTreeDesc>(),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("scores"),
        offset_of!(ffi::OnecatSpecTreeDesc, scores),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("candidate_ids"),
        offset_of!(ffi::OnecatSpecTreeDesc, candidate_ids),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("out_ids"),
        offset_of!(ffi::OnecatSpecTreeDesc, out_ids),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("out_sees"),
        offset_of!(ffi::OnecatSpecTreeDesc, out_sees),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("out_order"),
        offset_of!(ffi::OnecatSpecTreeDesc, out_order),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("out_chance"),
        offset_of!(ffi::OnecatSpecTreeDesc, out_chance),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("batch_size"),
        offset_of!(ffi::OnecatSpecTreeDesc, batch_size),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("steps"),
        offset_of!(ffi::OnecatSpecTreeDesc, steps),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatSpecTreeDesc, top_k),
    ),
    (
        "OnecatSpecTreeDesc",
        Some("score_scale"),
        offset_of!(ffi::OnecatSpecTreeDesc, score_scale),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        None,
        size_of::<ffi::OnecatSpecTreeRowsDesc>(),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("chain_ids"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, chain_ids),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("tree_ids"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, tree_ids),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("tree_sees"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, tree_sees),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("take_tree"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, take_tree),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("tokens"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, tokens),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("positions"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, positions),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("rope_positions"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, rope_positions),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("row_sees"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, row_sees),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, num_seqs),
    ),
    (
        "OnecatSpecTreeRowsDesc",
        Some("k"),
        offset_of!(ffi::OnecatSpecTreeRowsDesc, k),
    ),
    (
        "OnecatKvMoveLayer",
        None,
        size_of::<ffi::OnecatKvMoveLayer>(),
    ),
    (
        "OnecatKvMoveLayer",
        Some("k"),
        offset_of!(ffi::OnecatKvMoveLayer, k),
    ),
    (
        "OnecatKvMoveLayer",
        Some("v"),
        offset_of!(ffi::OnecatKvMoveLayer, v),
    ),
    (
        "OnecatKvMoveLayer",
        Some("k_scales"),
        offset_of!(ffi::OnecatKvMoveLayer, k_scales),
    ),
    (
        "OnecatKvMoveLayer",
        Some("v_scales"),
        offset_of!(ffi::OnecatKvMoveLayer, v_scales),
    ),
    (
        "OnecatKvMoveLayer",
        Some("token_bytes"),
        offset_of!(ffi::OnecatKvMoveLayer, token_bytes),
    ),
    (
        "OnecatKvMoveLayer",
        Some("scales"),
        offset_of!(ffi::OnecatKvMoveLayer, scales),
    ),
    (
        "OnecatKvMoveLayer",
        Some("list"),
        offset_of!(ffi::OnecatKvMoveLayer, list),
    ),
    (
        "OnecatKvMoveLayer",
        Some("reserved"),
        offset_of!(ffi::OnecatKvMoveLayer, reserved),
    ),
    ("OnecatKvMoveDesc", None, size_of::<ffi::OnecatKvMoveDesc>()),
    (
        "OnecatKvMoveDesc",
        Some("layers"),
        offset_of!(ffi::OnecatKvMoveDesc, layers),
    ),
    (
        "OnecatKvMoveDesc",
        Some("pairs"),
        offset_of!(ffi::OnecatKvMoveDesc, pairs),
    ),
    (
        "OnecatKvMoveDesc",
        Some("num_layers"),
        offset_of!(ffi::OnecatKvMoveDesc, num_layers),
    ),
    (
        "OnecatKvMoveDesc",
        Some("moves"),
        offset_of!(ffi::OnecatKvMoveDesc, moves),
    ),
    (
        "OnecatSpecSelectorDesc",
        None,
        size_of::<ffi::OnecatSpecSelectorDesc>(),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("hidden_proj"),
        offset_of!(ffi::OnecatSpecSelectorDesc, hidden_proj),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("unary_logits"),
        offset_of!(ffi::OnecatSpecSelectorDesc, unary_logits),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("lookup_reduced"),
        offset_of!(ffi::OnecatSpecSelectorDesc, lookup_reduced),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("pred_table"),
        offset_of!(ffi::OnecatSpecSelectorDesc, pred_table),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("succ_table"),
        offset_of!(ffi::OnecatSpecSelectorDesc, succ_table),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("candidate_ids"),
        offset_of!(ffi::OnecatSpecSelectorDesc, candidate_ids),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("anchor_ids"),
        offset_of!(ffi::OnecatSpecSelectorDesc, anchor_ids),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("out_lookup"),
        offset_of!(ffi::OnecatSpecSelectorDesc, out_lookup),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("out_scores"),
        offset_of!(ffi::OnecatSpecSelectorDesc, out_scores),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("out_draft_ids"),
        offset_of!(ffi::OnecatSpecSelectorDesc, out_draft_ids),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("batch_size"),
        offset_of!(ffi::OnecatSpecSelectorDesc, batch_size),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("steps"),
        offset_of!(ffi::OnecatSpecSelectorDesc, steps),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatSpecSelectorDesc, top_k),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("rank_dim"),
        offset_of!(ffi::OnecatSpecSelectorDesc, rank_dim),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("vocab_size"),
        offset_of!(ffi::OnecatSpecSelectorDesc, vocab_size),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("vocab_start"),
        offset_of!(ffi::OnecatSpecSelectorDesc, vocab_start),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("rows_per_rank"),
        offset_of!(ffi::OnecatSpecSelectorDesc, rows_per_rank),
    ),
    (
        "OnecatSpecSelectorDesc",
        Some("anchor_stride"),
        offset_of!(ffi::OnecatSpecSelectorDesc, anchor_stride),
    ),
    (
        "OnecatMlaRingPrepDesc",
        None,
        size_of::<ffi::OnecatMlaRingPrepDesc>(),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("q_inout"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, q_inout),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("kv_raw_fp16"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, kv_raw_fp16),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("kv_norm_w_fp16"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, kv_norm_w_fp16),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("kv_normed_out_fp16"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, kv_normed_out_fp16),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("win_ring_fp16"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, win_ring_fp16),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, cos_sin_cache),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, token_to_seq),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, state_slots),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, positions),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, num_tokens),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, num_q_heads),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, head_dim),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("win_ring_len"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, win_ring_len),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, max_position),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, norm_eps),
    ),
    (
        "OnecatMlaRingPrepDesc",
        Some("direct_ring_write"),
        offset_of!(ffi::OnecatMlaRingPrepDesc, direct_ring_write),
    ),
    (
        "OnecatMlaRingCommitDesc",
        None,
        size_of::<ffi::OnecatMlaRingCommitDesc>(),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("kv_normed_fp16"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, kv_normed_fp16),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("win_ring_fp16"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, win_ring_fp16),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, query_start_loc),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, state_slots),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, positions),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, num_seqs),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("window_size"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, window_size),
    ),
    (
        "OnecatMlaRingCommitDesc",
        Some("win_ring_len"),
        offset_of!(ffi::OnecatMlaRingCommitDesc, win_ring_len),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        None,
        size_of::<ffi::OnecatPagedLatentInt8WriteDesc>(),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("src_fp16"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, src_fp16),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("kv_cache_i8"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, kv_cache_i8),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("kv_scales_fp32"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, kv_scales_fp32),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, block_table),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, token_to_seq),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("positions"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, positions),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, num_tokens),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, max_blocks_per_seq),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, block_size),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("ratio"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, ratio),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("dim"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, dim),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, dcp_size),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, dcp_rank),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, virtual_dummy_block),
    ),
    (
        "OnecatPagedLatentInt8WriteDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatPagedLatentInt8WriteDesc, phys_dummy_block),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        None,
        size_of::<ffi::OnecatMlaIndexInt8Desc>(),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("q_idx_fp16"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, q_idx_fp16),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("k_idx_cache_i8"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, k_idx_cache_i8),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("k_idx_scales_fp32"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, k_idx_scales_fp32),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("q_weights_fp32"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, q_weights_fp32),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, block_table),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, token_to_seq),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, positions),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("cand_blocks"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, cand_blocks),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("out_scores_fp16"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, out_scores_fp16),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("out_blk_max_fp16"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, out_blk_max_fp16),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("out_owned_lb"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, out_owned_lb),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("out_owned_counts"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, out_owned_counts),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, num_seqs),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("num_rows"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, num_rows),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, idx_heads),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("page_size_comp"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, page_size_comp),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("max_owned_blocks"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, max_owned_blocks),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("ratio"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, ratio),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("max_comp_len"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, max_comp_len),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("score_stride"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, score_stride),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("num_cand_blocks"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, num_cand_blocks),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, dcp_size),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, dcp_rank),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, virtual_dummy_block),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, phys_dummy_block),
    ),
    (
        "OnecatMlaIndexInt8Desc",
        Some("q_is_ag_layout"),
        offset_of!(ffi::OnecatMlaIndexInt8Desc, q_is_ag_layout),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        None,
        size_of::<ffi::OnecatMlaTopkLocalDesc>(),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("scores_fp16"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, scores_fp16),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, token_to_seq),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, positions),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("owned_lb"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, owned_lb),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("owned_counts"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, owned_counts),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("cand_blocks"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, cand_blocks),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("out_topk_i32"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, out_topk_i32),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("out_pairs_u64"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, out_pairs_u64),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, num_rows),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("score_stride"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, score_stride),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("max_owned_blocks"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, max_owned_blocks),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("page_size_comp"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, page_size_comp),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("ratio"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, ratio),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("elem_group_size"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, elem_group_size),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("num_cand_blocks"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, num_cand_blocks),
    ),
    (
        "OnecatMlaTopkLocalDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaTopkLocalDesc, topk),
    ),
    (
        "OnecatMlaTopkMergeDesc",
        None,
        size_of::<ffi::OnecatMlaTopkMergeDesc>(),
    ),
    (
        "OnecatMlaTopkMergeDesc",
        Some("gathered_pairs_u64"),
        offset_of!(ffi::OnecatMlaTopkMergeDesc, gathered_pairs_u64),
    ),
    (
        "OnecatMlaTopkMergeDesc",
        Some("out_topk_i32"),
        offset_of!(ffi::OnecatMlaTopkMergeDesc, out_topk_i32),
    ),
    (
        "OnecatMlaTopkMergeDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatMlaTopkMergeDesc, num_rows),
    ),
    (
        "OnecatMlaTopkMergeDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatMlaTopkMergeDesc, dcp_size),
    ),
    (
        "OnecatMlaTopkMergeDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaTopkMergeDesc, topk),
    ),
    (
        "OnecatMlaTopkMergeDesc",
        Some("sort_ascending"),
        offset_of!(ffi::OnecatMlaTopkMergeDesc, sort_ascending),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        None,
        size_of::<ffi::OnecatMlaDcpInt8AttnDesc>(),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("q_fp16"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, q_fp16),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("win_ring_fp16"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, win_ring_fp16),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("kv_normed_fp16"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, kv_normed_fp16),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("comp_cache_i8"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, comp_cache_i8),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("comp_scales_fp32"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, comp_scales_fp32),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, block_table),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, token_to_seq),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, query_start_loc),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, state_slots),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, positions),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("topk_indices"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, topk_indices),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("out_local_fp16"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, out_local_fp16),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("lse_local_fp32"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, lse_local_fp32),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, workspace),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, workspace_bytes),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("peer_stride_bytes"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, peer_stride_bytes),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, num_tokens),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("token_offset"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, token_offset),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("local_q_heads"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, local_q_heads),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, head_dim),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, block_size),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("ratio"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, ratio),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("window_size"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, window_size),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("win_ring_len"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, win_ring_len),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, topk),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, dcp_size),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, dcp_rank),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, virtual_dummy_block),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, phys_dummy_block),
    ),
    (
        "OnecatMlaDcpInt8AttnDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatMlaDcpInt8AttnDesc, softmax_scale),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        None,
        size_of::<ffi::OnecatMlaDcpCombineDesc>(),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("out_partials_fp16"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, out_partials_fp16),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("lse_partials_fp32"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, lse_partials_fp32),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("attn_sink_fp32"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, attn_sink_fp32),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, cos_sin_cache),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, positions),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, out_fp16),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("peer_stride_bytes"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, peer_stride_bytes),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, num_tokens),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, num_q_heads),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, head_dim),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("num_shards"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, num_shards),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, max_position),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("group2_layout"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, group2_layout),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("out_group_stride_tokens"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, out_group_stride_tokens),
    ),
    (
        "OnecatMlaDcpCombineDesc",
        Some("out_token_offset"),
        offset_of!(ffi::OnecatMlaDcpCombineDesc, out_token_offset),
    ),
    (
        "OnecatKvBlockTransferDesc",
        None,
        size_of::<ffi::OnecatKvBlockTransferDesc>(),
    ),
    (
        "OnecatKvBlockTransferDesc",
        Some("cache_bytes"),
        offset_of!(ffi::OnecatKvBlockTransferDesc, cache_bytes),
    ),
    (
        "OnecatKvBlockTransferDesc",
        Some("linear_bytes"),
        offset_of!(ffi::OnecatKvBlockTransferDesc, linear_bytes),
    ),
    (
        "OnecatKvBlockTransferDesc",
        Some("phys_blocks"),
        offset_of!(ffi::OnecatKvBlockTransferDesc, phys_blocks),
    ),
    (
        "OnecatKvBlockTransferDesc",
        Some("num_blocks"),
        offset_of!(ffi::OnecatKvBlockTransferDesc, num_blocks),
    ),
    (
        "OnecatKvBlockTransferDesc",
        Some("bytes_per_block"),
        offset_of!(ffi::OnecatKvBlockTransferDesc, bytes_per_block),
    ),
    (
        "OnecatKvBlockTransferDesc",
        Some("is_scatter"),
        offset_of!(ffi::OnecatKvBlockTransferDesc, is_scatter),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        None,
        size_of::<ffi::OnecatMoeMxfp4LatentDesc>(),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("hidden_states"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, hidden_states),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("w1_qcodes"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, w1_qcodes),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("w1_qscales"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, w1_qscales),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("w1_gscales"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, w1_gscales),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("w2_qcodes"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, w2_qcodes),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("w2_qscales"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, w2_qscales),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("w2_gscales"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, w2_gscales),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, expert_ids),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, expert_weights),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("output"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, output),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, workspace),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, workspace_bytes),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, num_tokens),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, num_experts),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, top_k),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, hidden_size),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, intermediate_size),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("clamp_limit"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, clamp_limit),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("scale_mode"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, scale_mode),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("out_fp32"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, out_fp32),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("defer_route_sum"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, defer_route_sum),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("router_logits_fp32"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, router_logits_fp32),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("router_biases"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, router_biases),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("out_expert_ids"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, out_expert_ids),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("out_expert_weights"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, out_expert_weights),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("routed_scale"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, routed_scale),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_codebooks"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_codebooks),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_rate_id"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_rate_id),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_words_per_sg"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_words_per_sg),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_w2_bit_offset"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_w2_bit_offset),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_inter_gathered"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_inter_gathered),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_phase"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_phase),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_tp_rank"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_tp_rank),
    ),
    (
        "OnecatMoeMxfp4LatentDesc",
        Some("trellis_tp_size"),
        offset_of!(ffi::OnecatMoeMxfp4LatentDesc, trellis_tp_size),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        None,
        size_of::<ffi::OnecatMoeTrellisPrepackDesc>(),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("raw_w1_codes"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, raw_w1_codes),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("raw_w1_scales"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, raw_w1_scales),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("raw_w2_codes"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, raw_w2_codes),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("raw_w2_scales"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, raw_w2_scales),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("dst_w1_codes"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, dst_w1_codes),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("dst_w1_scales"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, dst_w1_scales),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("dst_w2_codes"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, dst_w2_codes),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("dst_w2_scales"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, dst_w2_scales),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, num_experts),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, hidden_size),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, intermediate_size),
    ),
    (
        "OnecatMoeTrellisPrepackDesc",
        Some("rate_id"),
        offset_of!(ffi::OnecatMoeTrellisPrepackDesc, rate_id),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        None,
        size_of::<ffi::OnecatDcpTokenSparseMqaDesc>(),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("q"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, q),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, k_cache),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, v_cache),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, k_scales),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, v_scales),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, block_table),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("topk_tokens"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, topk_tokens),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, token_to_seq),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, seq_lens),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("query_positions"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, query_positions),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("out_local"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, out_local),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("lse_local"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, lse_local),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, workspace),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, workspace_bytes),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("peer_stride_bytes"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, peer_stride_bytes),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, num_seqs),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, num_tokens),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("max_q_len"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, max_q_len),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, top_k),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("topk_stride"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, topk_stride),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, max_blocks_per_seq),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, num_q_heads),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, num_kv_heads),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, head_dim),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, block_size),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, dcp_size),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, dcp_rank),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, virtual_dummy_block),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, phys_dummy_block),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("q_is_ag_layout"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, q_is_ag_layout),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, softmax_scale),
    ),
    (
        "OnecatDcpTokenSparseMqaDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatDcpTokenSparseMqaDesc, kv_codec),
    ),
    (
        "OnecatGdpStepDesc",
        None,
        size_of::<ffi::OnecatGdpStepDesc>(),
    ),
    (
        "OnecatGdpStepDesc",
        Some("qkv_raw"),
        offset_of!(ffi::OnecatGdpStepDesc, qkv_raw),
    ),
    (
        "OnecatGdpStepDesc",
        Some("gate_z"),
        offset_of!(ffi::OnecatGdpStepDesc, gate_z),
    ),
    (
        "OnecatGdpStepDesc",
        Some("decay_raw"),
        offset_of!(ffi::OnecatGdpStepDesc, decay_raw),
    ),
    (
        "OnecatGdpStepDesc",
        Some("beta_raw"),
        offset_of!(ffi::OnecatGdpStepDesc, beta_raw),
    ),
    (
        "OnecatGdpStepDesc",
        Some("conv_weight"),
        offset_of!(ffi::OnecatGdpStepDesc, conv_weight),
    ),
    (
        "OnecatGdpStepDesc",
        Some("conv_bias"),
        offset_of!(ffi::OnecatGdpStepDesc, conv_bias),
    ),
    (
        "OnecatGdpStepDesc",
        Some("a_log"),
        offset_of!(ffi::OnecatGdpStepDesc, a_log),
    ),
    (
        "OnecatGdpStepDesc",
        Some("dt_bias"),
        offset_of!(ffi::OnecatGdpStepDesc, dt_bias),
    ),
    (
        "OnecatGdpStepDesc",
        Some("o_norm_weight"),
        offset_of!(ffi::OnecatGdpStepDesc, o_norm_weight),
    ),
    (
        "OnecatGdpStepDesc",
        Some("conv_state"),
        offset_of!(ffi::OnecatGdpStepDesc, conv_state),
    ),
    (
        "OnecatGdpStepDesc",
        Some("ssm_state"),
        offset_of!(ffi::OnecatGdpStepDesc, ssm_state),
    ),
    (
        "OnecatGdpStepDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatGdpStepDesc, state_slots),
    ),
    (
        "OnecatGdpStepDesc",
        Some("out_state_slots"),
        offset_of!(ffi::OnecatGdpStepDesc, out_state_slots),
    ),
    (
        "OnecatGdpStepDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatGdpStepDesc, query_start_loc),
    ),
    (
        "OnecatGdpStepDesc",
        Some("qkv_conv_scratch"),
        offset_of!(ffi::OnecatGdpStepDesc, qkv_conv_scratch),
    ),
    (
        "OnecatGdpStepDesc",
        Some("o_f32_scratch"),
        offset_of!(ffi::OnecatGdpStepDesc, o_f32_scratch),
    ),
    (
        "OnecatGdpStepDesc",
        Some("output"),
        offset_of!(ffi::OnecatGdpStepDesc, output),
    ),
    (
        "OnecatGdpStepDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatGdpStepDesc, num_seqs),
    ),
    (
        "OnecatGdpStepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatGdpStepDesc, num_tokens),
    ),
    (
        "OnecatGdpStepDesc",
        Some("num_k_heads"),
        offset_of!(ffi::OnecatGdpStepDesc, num_k_heads),
    ),
    (
        "OnecatGdpStepDesc",
        Some("num_v_heads"),
        offset_of!(ffi::OnecatGdpStepDesc, num_v_heads),
    ),
    (
        "OnecatGdpStepDesc",
        Some("k_head_dim"),
        offset_of!(ffi::OnecatGdpStepDesc, k_head_dim),
    ),
    (
        "OnecatGdpStepDesc",
        Some("v_head_dim"),
        offset_of!(ffi::OnecatGdpStepDesc, v_head_dim),
    ),
    (
        "OnecatGdpStepDesc",
        Some("householder_rank"),
        offset_of!(ffi::OnecatGdpStepDesc, householder_rank),
    ),
    (
        "OnecatGdpStepDesc",
        Some("conv_kernel"),
        offset_of!(ffi::OnecatGdpStepDesc, conv_kernel),
    ),
    (
        "OnecatGdpStepDesc",
        Some("qkv_row_stride"),
        offset_of!(ffi::OnecatGdpStepDesc, qkv_row_stride),
    ),
    (
        "OnecatGdpStepDesc",
        Some("z_row_stride"),
        offset_of!(ffi::OnecatGdpStepDesc, z_row_stride),
    ),
    (
        "OnecatGdpStepDesc",
        Some("decay_row_stride"),
        offset_of!(ffi::OnecatGdpStepDesc, decay_row_stride),
    ),
    (
        "OnecatGdpStepDesc",
        Some("beta_row_stride"),
        offset_of!(ffi::OnecatGdpStepDesc, beta_row_stride),
    ),
    (
        "OnecatGdpStepDesc",
        Some("out_row_stride"),
        offset_of!(ffi::OnecatGdpStepDesc, out_row_stride),
    ),
    (
        "OnecatGdpStepDesc",
        Some("rms_eps"),
        offset_of!(ffi::OnecatGdpStepDesc, rms_eps),
    ),
    (
        "OnecatGdpStepDesc",
        Some("qk_l2_eps"),
        offset_of!(ffi::OnecatGdpStepDesc, qk_l2_eps),
    ),
    (
        "OnecatGdpStepDesc",
        Some("decay_lower_bound"),
        offset_of!(ffi::OnecatGdpStepDesc, decay_lower_bound),
    ),
    (
        "OnecatGdpStepDesc",
        Some("dt_bias_fp32"),
        offset_of!(ffi::OnecatGdpStepDesc, dt_bias_fp32),
    ),
    (
        "OnecatGdpStepDesc",
        Some("norm_before_gate"),
        offset_of!(ffi::OnecatGdpStepDesc, norm_before_gate),
    ),
    (
        "OnecatGdpStepDesc",
        Some("per_channel_norm_weight"),
        offset_of!(ffi::OnecatGdpStepDesc, per_channel_norm_weight),
    ),
    (
        "OnecatWideResDesc",
        None,
        size_of::<ffi::OnecatWideResDesc>(),
    ),
    (
        "OnecatWideResDesc",
        Some("streams_in"),
        offset_of!(ffi::OnecatWideResDesc, streams_in),
    ),
    (
        "OnecatWideResDesc",
        Some("streams_out"),
        offset_of!(ffi::OnecatWideResDesc, streams_out),
    ),
    (
        "OnecatWideResDesc",
        Some("update"),
        offset_of!(ffi::OnecatWideResDesc, update),
    ),
    (
        "OnecatWideResDesc",
        Some("extra_update"),
        offset_of!(ffi::OnecatWideResDesc, extra_update),
    ),
    (
        "OnecatWideResDesc",
        Some("write_logit"),
        offset_of!(ffi::OnecatWideResDesc, write_logit),
    ),
    (
        "OnecatWideResDesc",
        Some("retention_logit"),
        offset_of!(ffi::OnecatWideResDesc, retention_logit),
    ),
    (
        "OnecatWideResDesc",
        Some("read_logit1"),
        offset_of!(ffi::OnecatWideResDesc, read_logit1),
    ),
    (
        "OnecatWideResDesc",
        Some("norm_weight1"),
        offset_of!(ffi::OnecatWideResDesc, norm_weight1),
    ),
    (
        "OnecatWideResDesc",
        Some("out1"),
        offset_of!(ffi::OnecatWideResDesc, out1),
    ),
    (
        "OnecatWideResDesc",
        Some("read_logit2"),
        offset_of!(ffi::OnecatWideResDesc, read_logit2),
    ),
    (
        "OnecatWideResDesc",
        Some("norm_weight2"),
        offset_of!(ffi::OnecatWideResDesc, norm_weight2),
    ),
    (
        "OnecatWideResDesc",
        Some("out2"),
        offset_of!(ffi::OnecatWideResDesc, out2),
    ),
    (
        "OnecatWideResDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatWideResDesc, num_tokens),
    ),
    (
        "OnecatWideResDesc",
        Some("num_streams"),
        offset_of!(ffi::OnecatWideResDesc, num_streams),
    ),
    (
        "OnecatWideResDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatWideResDesc, hidden_size),
    ),
    (
        "OnecatWideResDesc",
        Some("max_forget"),
        offset_of!(ffi::OnecatWideResDesc, max_forget),
    ),
    (
        "OnecatWideResDesc",
        Some("eps1"),
        offset_of!(ffi::OnecatWideResDesc, eps1),
    ),
    (
        "OnecatWideResDesc",
        Some("eps2"),
        offset_of!(ffi::OnecatWideResDesc, eps2),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        None,
        size_of::<ffi::OnecatMoeSigmoidTopkDesc>(),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("hidden_fp16"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, hidden_fp16),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("gate_weight_fp16"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, gate_weight_fp16),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("logits_fp32"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, logits_fp32),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("router_biases"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, router_biases),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("logits_scratch"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, logits_scratch),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("out_topk_ids"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, out_topk_ids),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("out_topk_weights"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, out_topk_weights),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, num_tokens),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, hidden_size),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, num_experts),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, top_k),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("routed_scale"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, routed_scale),
    ),
    (
        "OnecatMoeSigmoidTopkDesc",
        Some("bias_on_logits"),
        offset_of!(ffi::OnecatMoeSigmoidTopkDesc, bias_on_logits),
    ),
    (
        "OnecatLayerNormDesc",
        None,
        size_of::<ffi::OnecatLayerNormDesc>(),
    ),
    (
        "OnecatLayerNormDesc",
        Some("input"),
        offset_of!(ffi::OnecatLayerNormDesc, input),
    ),
    (
        "OnecatLayerNormDesc",
        Some("weight"),
        offset_of!(ffi::OnecatLayerNormDesc, weight),
    ),
    (
        "OnecatLayerNormDesc",
        Some("bias"),
        offset_of!(ffi::OnecatLayerNormDesc, bias),
    ),
    (
        "OnecatLayerNormDesc",
        Some("output"),
        offset_of!(ffi::OnecatLayerNormDesc, output),
    ),
    (
        "OnecatLayerNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatLayerNormDesc, num_tokens),
    ),
    (
        "OnecatLayerNormDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatLayerNormDesc, hidden_size),
    ),
    (
        "OnecatLayerNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatLayerNormDesc, eps),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        None,
        size_of::<ffi::OnecatDsaIndexerPrepDesc>(),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("k_raw_fp16"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, k_raw_fp16),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("k_norm_weight_fp16"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, k_norm_weight_fp16),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("k_norm_bias_fp16"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, k_norm_bias_fp16),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("weights_raw_fp16"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, weights_raw_fp16),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("k_cache_i8"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, k_cache_i8),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("k_scales_fp32"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, k_scales_fp32),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("q_weights_out_fp32"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, q_weights_out_fp32),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, block_table),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, token_to_seq),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("positions"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, positions),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, num_tokens),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, idx_heads),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, max_blocks_per_seq),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, block_size),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, dcp_size),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, dcp_rank),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, virtual_dummy_block),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, phys_dummy_block),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, norm_eps),
    ),
    (
        "OnecatDsaIndexerPrepDesc",
        Some("weights_scale"),
        offset_of!(ffi::OnecatDsaIndexerPrepDesc, weights_scale),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        None,
        size_of::<ffi::OnecatDcpMqaKvWriteDesc>(),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("k_src_fp16"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, k_src_fp16),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("v_src_fp16"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, v_src_fp16),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("k_cache"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, k_cache),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("v_cache"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, v_cache),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("k_scales"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, k_scales),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("v_scales"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, v_scales),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, block_table),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, token_to_seq),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("positions"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, positions),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, num_tokens),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("k_row_stride"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, k_row_stride),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("v_row_stride"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, v_row_stride),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("num_kv_heads"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, num_kv_heads),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, head_dim),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, max_blocks_per_seq),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, block_size),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, dcp_size),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, dcp_rank),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, virtual_dummy_block),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, phys_dummy_block),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("kv_codec"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, kv_codec),
    ),
    (
        "OnecatDcpMqaKvWriteDesc",
        Some("fp8_amax_floor"),
        offset_of!(ffi::OnecatDcpMqaKvWriteDesc, fp8_amax_floor),
    ),
    (
        "OnecatTieredKvPackDesc",
        None,
        size_of::<ffi::OnecatTieredKvPackDesc>(),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("layer_k_ptrs"),
        offset_of!(ffi::OnecatTieredKvPackDesc, layer_k_ptrs),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("layer_v_ptrs"),
        offset_of!(ffi::OnecatTieredKvPackDesc, layer_v_ptrs),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("layer_ks_ptrs"),
        offset_of!(ffi::OnecatTieredKvPackDesc, layer_ks_ptrs),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("layer_vs_ptrs"),
        offset_of!(ffi::OnecatTieredKvPackDesc, layer_vs_ptrs),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("phys_block_ids"),
        offset_of!(ffi::OnecatTieredKvPackDesc, phys_block_ids),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("packed_staging"),
        offset_of!(ffi::OnecatTieredKvPackDesc, packed_staging),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("num_blocks"),
        offset_of!(ffi::OnecatTieredKvPackDesc, num_blocks),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("num_layers"),
        offset_of!(ffi::OnecatTieredKvPackDesc, num_layers),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("data_bytes_per_block"),
        offset_of!(ffi::OnecatTieredKvPackDesc, data_bytes_per_block),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("scale_bytes_per_block"),
        offset_of!(ffi::OnecatTieredKvPackDesc, scale_bytes_per_block),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("v_data_bytes_per_block"),
        offset_of!(ffi::OnecatTieredKvPackDesc, v_data_bytes_per_block),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("v_scale_bytes_per_block"),
        offset_of!(ffi::OnecatTieredKvPackDesc, v_scale_bytes_per_block),
    ),
    (
        "OnecatTieredKvPackDesc",
        Some("pack_to_staging"),
        offset_of!(ffi::OnecatTieredKvPackDesc, pack_to_staging),
    ),
    (
        "OnecatTieredKvLayerDesc",
        None,
        size_of::<ffi::OnecatTieredKvLayerDesc>(),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_k"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_k),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_v"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_v),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_ks"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_ks),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_vs"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_vs),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("host_pages_base"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, host_pages_base),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("generations"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, generations),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_tags"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_tags),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_owners"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_owners),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_pin_epoch"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_pin_epoch),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_write_epoch"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_write_epoch),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("pb_to_slot"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, pb_to_slot),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("seen_epoch"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, seen_epoch),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("miss_list"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, miss_list),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("state_hdr"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, state_hdr),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("counters"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, counters),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("lane_boundary"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, lane_boundary),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("lane_id"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, lane_id),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("hot_capacity"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, hot_capacity),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("host_pages"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, host_pages),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("miss_capacity"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, miss_capacity),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, block_size),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("data_bytes_per_page"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, data_bytes_per_page),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("scale_bytes_per_page"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, scale_bytes_per_page),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, dcp_size),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, dcp_rank),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("virtual_host_dummy"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, virtual_host_dummy),
    ),
    (
        "OnecatTieredKvLayerDesc",
        Some("phys_hot_dummy"),
        offset_of!(ffi::OnecatTieredKvLayerDesc, phys_hot_dummy),
    ),
    (
        "OnecatTieredKvWriteDesc",
        None,
        size_of::<ffi::OnecatTieredKvWriteDesc>(),
    ),
    (
        "OnecatTieredKvWriteDesc",
        Some("virtual_slots"),
        offset_of!(ffi::OnecatTieredKvWriteDesc, virtual_slots),
    ),
    (
        "OnecatTieredKvWriteDesc",
        Some("phys_write_slots"),
        offset_of!(ffi::OnecatTieredKvWriteDesc, phys_write_slots),
    ),
    (
        "OnecatTieredKvWriteDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatTieredKvWriteDesc, num_tokens),
    ),
    (
        "OnecatTieredKvResolveDesc",
        None,
        size_of::<ffi::OnecatTieredKvResolveDesc>(),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("src_block_table"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, src_block_table),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("dst_block_table"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, dst_block_table),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("topk_pages"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, topk_pages),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("seq_lens"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, seq_lens),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, query_start_loc),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("query_positions"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, query_positions),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, num_seqs),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, num_tokens),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, max_blocks_per_seq),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("topk_num_pages"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, topk_num_pages),
    ),
    (
        "OnecatTieredKvResolveDesc",
        Some("is_causal"),
        offset_of!(ffi::OnecatTieredKvResolveDesc, is_causal),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        None,
        size_of::<ffi::OnecatTemporalGnSiluDesc>(),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("input"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, input),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("gamma"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, gamma),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("beta"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, beta),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("output"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, output),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("num_frames"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, num_frames),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("spatial_size"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, spatial_size),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("channels"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, channels),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("num_groups"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, num_groups),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("eps"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, eps),
    ),
    (
        "OnecatTemporalGnSiluDesc",
        Some("apply_silu"),
        offset_of!(ffi::OnecatTemporalGnSiluDesc, apply_silu),
    ),
    (
        "OnecatPad3dIm2colDesc",
        None,
        size_of::<ffi::OnecatPad3dIm2colDesc>(),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("input"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, input),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("output"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, output),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("in_t"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, in_t),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("in_h"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, in_h),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("in_w"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, in_w),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("channels"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, channels),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("kt"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, kt),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("kh"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, kh),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("kw"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, kw),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("stride_t"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, stride_t),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("stride_h"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, stride_h),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("stride_w"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, stride_w),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("pad_t_front"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, pad_t_front),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("pad_h_top"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, pad_h_top),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("pad_h_bottom"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, pad_h_bottom),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("pad_w_left"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, pad_w_left),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("pad_w_right"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, pad_w_right),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("out_row_start"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, out_row_start),
    ),
    (
        "OnecatPad3dIm2colDesc",
        Some("out_row_count"),
        offset_of!(ffi::OnecatPad3dIm2colDesc, out_row_count),
    ),
    (
        "OnecatAudioConv1dDesc",
        None,
        size_of::<ffi::OnecatAudioConv1dDesc>(),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("input"),
        offset_of!(ffi::OnecatAudioConv1dDesc, input),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("weight"),
        offset_of!(ffi::OnecatAudioConv1dDesc, weight),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("bias"),
        offset_of!(ffi::OnecatAudioConv1dDesc, bias),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("output"),
        offset_of!(ffi::OnecatAudioConv1dDesc, output),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatAudioConv1dDesc, workspace),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatAudioConv1dDesc, workspace_bytes),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("batch"),
        offset_of!(ffi::OnecatAudioConv1dDesc, batch),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("in_channels"),
        offset_of!(ffi::OnecatAudioConv1dDesc, in_channels),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("out_channels"),
        offset_of!(ffi::OnecatAudioConv1dDesc, out_channels),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("in_len"),
        offset_of!(ffi::OnecatAudioConv1dDesc, in_len),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("kernel_size"),
        offset_of!(ffi::OnecatAudioConv1dDesc, kernel_size),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("stride"),
        offset_of!(ffi::OnecatAudioConv1dDesc, stride),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("dilation"),
        offset_of!(ffi::OnecatAudioConv1dDesc, dilation),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("pad_left"),
        offset_of!(ffi::OnecatAudioConv1dDesc, pad_left),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("pad_right"),
        offset_of!(ffi::OnecatAudioConv1dDesc, pad_right),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("groups"),
        offset_of!(ffi::OnecatAudioConv1dDesc, groups),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("replicate_pad"),
        offset_of!(ffi::OnecatAudioConv1dDesc, replicate_pad),
    ),
    (
        "OnecatAudioConv1dDesc",
        Some("residual_add"),
        offset_of!(ffi::OnecatAudioConv1dDesc, residual_add),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        None,
        size_of::<ffi::OnecatAudioConvTranspose1dDesc>(),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("input"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, input),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("weight"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, weight),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("bias"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, bias),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("output"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, output),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, workspace),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, workspace_bytes),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("batch"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, batch),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("in_channels"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, in_channels),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("out_channels"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, out_channels),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("in_len"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, in_len),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("kernel_size"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, kernel_size),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("stride"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, stride),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("pad_left"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, pad_left),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("pad_right"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, pad_right),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("pre_replicate_pad"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, pre_replicate_pad),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("groups"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, groups),
    ),
    (
        "OnecatAudioConvTranspose1dDesc",
        Some("output_scale"),
        offset_of!(ffi::OnecatAudioConvTranspose1dDesc, output_scale),
    ),
    (
        "OnecatCompiledCreateDesc",
        None,
        size_of::<ffi::OnecatCompiledCreateDesc>(),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("struct_size"),
        offset_of!(ffi::OnecatCompiledCreateDesc, struct_size),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("dp_size"),
        offset_of!(ffi::OnecatCompiledCreateDesc, dp_size),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("tp_size"),
        offset_of!(ffi::OnecatCompiledCreateDesc, tp_size),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("ep_size"),
        offset_of!(ffi::OnecatCompiledCreateDesc, ep_size),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("kv_page_tokens"),
        offset_of!(ffi::OnecatCompiledCreateDesc, kv_page_tokens),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("max_concurrency_per_dp"),
        offset_of!(ffi::OnecatCompiledCreateDesc, max_concurrency_per_dp),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("max_context"),
        offset_of!(ffi::OnecatCompiledCreateDesc, max_context),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("spec_max_k"),
        offset_of!(ffi::OnecatCompiledCreateDesc, spec_max_k),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("l2_host_kv_gib"),
        offset_of!(ffi::OnecatCompiledCreateDesc, l2_host_kv_gib),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("l3_nvme_kv_gib"),
        offset_of!(ffi::OnecatCompiledCreateDesc, l3_nvme_kv_gib),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("recipe_json_len"),
        offset_of!(ffi::OnecatCompiledCreateDesc, recipe_json_len),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("flags"),
        offset_of!(ffi::OnecatCompiledCreateDesc, flags),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("model_dir"),
        offset_of!(ffi::OnecatCompiledCreateDesc, model_dir),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("pack_dir"),
        offset_of!(ffi::OnecatCompiledCreateDesc, pack_dir),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("l3_nvme_dir"),
        offset_of!(ffi::OnecatCompiledCreateDesc, l3_nvme_dir),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("recipe_json"),
        offset_of!(ffi::OnecatCompiledCreateDesc, recipe_json),
    ),
    (
        "OnecatCompiledCreateDesc",
        Some("reserved"),
        offset_of!(ffi::OnecatCompiledCreateDesc, reserved),
    ),
    (
        "OnecatCompiledInfo",
        None,
        size_of::<ffi::OnecatCompiledInfo>(),
    ),
    (
        "OnecatCompiledInfo",
        Some("dp_size"),
        offset_of!(ffi::OnecatCompiledInfo, dp_size),
    ),
    (
        "OnecatCompiledInfo",
        Some("usable_kv_pages_per_dp"),
        offset_of!(ffi::OnecatCompiledInfo, usable_kv_pages_per_dp),
    ),
    (
        "OnecatCompiledInfo",
        Some("l1_prefix_slots_per_dp"),
        offset_of!(ffi::OnecatCompiledInfo, l1_prefix_slots_per_dp),
    ),
    (
        "OnecatCompiledInfo",
        Some("max_slots_per_dp"),
        offset_of!(ffi::OnecatCompiledInfo, max_slots_per_dp),
    ),
    (
        "OnecatCompiledInfo",
        Some("num_decode_buckets"),
        offset_of!(ffi::OnecatCompiledInfo, num_decode_buckets),
    ),
    (
        "OnecatCompiledInfo",
        Some("spec_max_k"),
        offset_of!(ffi::OnecatCompiledInfo, spec_max_k),
    ),
    (
        "OnecatCompiledInfo",
        Some("vision_ready"),
        offset_of!(ffi::OnecatCompiledInfo, vision_ready),
    ),
    (
        "OnecatCompiledInfo",
        Some("kv_page_tokens"),
        offset_of!(ffi::OnecatCompiledInfo, kv_page_tokens),
    ),
    (
        "OnecatCompiledInfo",
        Some("decode_buckets"),
        offset_of!(ffi::OnecatCompiledInfo, decode_buckets),
    ),
    (
        "OnecatCompiledInfo",
        Some("reserved"),
        offset_of!(ffi::OnecatCompiledInfo, reserved),
    ),
    ("OnecatDpSeqDesc", None, size_of::<ffi::OnecatDpSeqDesc>()),
    (
        "OnecatDpSeqDesc",
        Some("seq_id"),
        offset_of!(ffi::OnecatDpSeqDesc, seq_id),
    ),
    (
        "OnecatDpSeqDesc",
        Some("seed"),
        offset_of!(ffi::OnecatDpSeqDesc, seed),
    ),
    (
        "OnecatDpSeqDesc",
        Some("media_handle"),
        offset_of!(ffi::OnecatDpSeqDesc, media_handle),
    ),
    (
        "OnecatDpSeqDesc",
        Some("req_slot"),
        offset_of!(ffi::OnecatDpSeqDesc, req_slot),
    ),
    (
        "OnecatDpSeqDesc",
        Some("start_pos"),
        offset_of!(ffi::OnecatDpSeqDesc, start_pos),
    ),
    (
        "OnecatDpSeqDesc",
        Some("token_offset"),
        offset_of!(ffi::OnecatDpSeqDesc, token_offset),
    ),
    (
        "OnecatDpSeqDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDpSeqDesc, num_tokens),
    ),
    (
        "OnecatDpSeqDesc",
        Some("prompt_total"),
        offset_of!(ffi::OnecatDpSeqDesc, prompt_total),
    ),
    (
        "OnecatDpSeqDesc",
        Some("prev3"),
        offset_of!(ffi::OnecatDpSeqDesc, prev3),
    ),
    (
        "OnecatDpSeqDesc",
        Some("kv_pages_offset"),
        offset_of!(ffi::OnecatDpSeqDesc, kv_pages_offset),
    ),
    (
        "OnecatDpSeqDesc",
        Some("num_kv_pages"),
        offset_of!(ffi::OnecatDpSeqDesc, num_kv_pages),
    ),
    (
        "OnecatDpSeqDesc",
        Some("flags"),
        offset_of!(ffi::OnecatDpSeqDesc, flags),
    ),
    (
        "OnecatDpSeqDesc",
        Some("temperature"),
        offset_of!(ffi::OnecatDpSeqDesc, temperature),
    ),
    (
        "OnecatDpSeqDesc",
        Some("top_p"),
        offset_of!(ffi::OnecatDpSeqDesc, top_p),
    ),
    (
        "OnecatDpSeqDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatDpSeqDesc, top_k),
    ),
    (
        "OnecatDpSeqDesc",
        Some("repetition_penalty"),
        offset_of!(ffi::OnecatDpSeqDesc, repetition_penalty),
    ),
    (
        "OnecatDpSeqDesc",
        Some("presence_penalty"),
        offset_of!(ffi::OnecatDpSeqDesc, presence_penalty),
    ),
    (
        "OnecatDpSeqDesc",
        Some("frequency_penalty"),
        offset_of!(ffi::OnecatDpSeqDesc, frequency_penalty),
    ),
    (
        "OnecatDpSeqDesc",
        Some("reserved"),
        offset_of!(ffi::OnecatDpSeqDesc, reserved),
    ),
    (
        "OnecatDpBatchDesc",
        None,
        size_of::<ffi::OnecatDpBatchDesc>(),
    ),
    (
        "OnecatDpBatchDesc",
        Some("dp_rank"),
        offset_of!(ffi::OnecatDpBatchDesc, dp_rank),
    ),
    (
        "OnecatDpBatchDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatDpBatchDesc, num_seqs),
    ),
    (
        "OnecatDpBatchDesc",
        Some("total_tokens"),
        offset_of!(ffi::OnecatDpBatchDesc, total_tokens),
    ),
    (
        "OnecatDpBatchDesc",
        Some("kv_pages_len"),
        offset_of!(ffi::OnecatDpBatchDesc, kv_pages_len),
    ),
    (
        "OnecatDpBatchDesc",
        Some("seqs"),
        offset_of!(ffi::OnecatDpBatchDesc, seqs),
    ),
    (
        "OnecatDpBatchDesc",
        Some("token_ids"),
        offset_of!(ffi::OnecatDpBatchDesc, token_ids),
    ),
    (
        "OnecatDpBatchDesc",
        Some("kv_page_ids"),
        offset_of!(ffi::OnecatDpBatchDesc, kv_page_ids),
    ),
    (
        "OnecatDpBatchDesc",
        Some("reserved"),
        offset_of!(ffi::OnecatDpBatchDesc, reserved),
    ),
    (
        "OnecatCompiledStepDesc",
        None,
        size_of::<ffi::OnecatCompiledStepDesc>(),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("struct_size"),
        offset_of!(ffi::OnecatCompiledStepDesc, struct_size),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("step_kind"),
        offset_of!(ffi::OnecatCompiledStepDesc, step_kind),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("step_id"),
        offset_of!(ffi::OnecatCompiledStepDesc, step_id),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("dp_size"),
        offset_of!(ffi::OnecatCompiledStepDesc, dp_size),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("active_dp_mask"),
        offset_of!(ffi::OnecatCompiledStepDesc, active_dp_mask),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("spec_k"),
        offset_of!(ffi::OnecatCompiledStepDesc, spec_k),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("flags"),
        offset_of!(ffi::OnecatCompiledStepDesc, flags),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("dp_batches"),
        offset_of!(ffi::OnecatCompiledStepDesc, dp_batches),
    ),
    (
        "OnecatCompiledStepDesc",
        Some("reserved"),
        offset_of!(ffi::OnecatCompiledStepDesc, reserved),
    ),
    (
        "OnecatDpSeqOutput",
        None,
        size_of::<ffi::OnecatDpSeqOutput>(),
    ),
    (
        "OnecatDpSeqOutput",
        Some("seq_id"),
        offset_of!(ffi::OnecatDpSeqOutput, seq_id),
    ),
    (
        "OnecatDpSeqOutput",
        Some("req_slot"),
        offset_of!(ffi::OnecatDpSeqOutput, req_slot),
    ),
    (
        "OnecatDpSeqOutput",
        Some("dp_rank"),
        offset_of!(ffi::OnecatDpSeqOutput, dp_rank),
    ),
    (
        "OnecatDpSeqOutput",
        Some("num_accepted"),
        offset_of!(ffi::OnecatDpSeqOutput, num_accepted),
    ),
    (
        "OnecatDpSeqOutput",
        Some("draft_proposed"),
        offset_of!(ffi::OnecatDpSeqOutput, draft_proposed),
    ),
    (
        "OnecatDpSeqOutput",
        Some("tokens"),
        offset_of!(ffi::OnecatDpSeqOutput, tokens),
    ),
    (
        "OnecatDpSeqOutput",
        Some("logprobs"),
        offset_of!(ffi::OnecatDpSeqOutput, logprobs),
    ),
    (
        "OnecatDpSeqOutput",
        Some("reserved"),
        offset_of!(ffi::OnecatDpSeqOutput, reserved),
    ),
    (
        "OnecatCompiledStepResult",
        None,
        size_of::<ffi::OnecatCompiledStepResult>(),
    ),
    (
        "OnecatCompiledStepResult",
        Some("step_id"),
        offset_of!(ffi::OnecatCompiledStepResult, step_id),
    ),
    (
        "OnecatCompiledStepResult",
        Some("num_outputs"),
        offset_of!(ffi::OnecatCompiledStepResult, num_outputs),
    ),
    (
        "OnecatCompiledStepResult",
        Some("capacity_outputs"),
        offset_of!(ffi::OnecatCompiledStepResult, capacity_outputs),
    ),
    (
        "OnecatCompiledStepResult",
        Some("outputs"),
        offset_of!(ffi::OnecatCompiledStepResult, outputs),
    ),
    (
        "OnecatCompiledStepResult",
        Some("device_step_ms"),
        offset_of!(ffi::OnecatCompiledStepResult, device_step_ms),
    ),
    (
        "OnecatCompiledStepResult",
        Some("comm_ms"),
        offset_of!(ffi::OnecatCompiledStepResult, comm_ms),
    ),
    (
        "OnecatCompiledStepResult",
        Some("bucket_used"),
        offset_of!(ffi::OnecatCompiledStepResult, bucket_used),
    ),
    (
        "OnecatCompiledStepResult",
        Some("reserved"),
        offset_of!(ffi::OnecatCompiledStepResult, reserved),
    ),
    (
        "OnecatKvTransferOp",
        None,
        size_of::<ffi::OnecatKvTransferOp>(),
    ),
    (
        "OnecatKvTransferOp",
        Some("kind"),
        offset_of!(ffi::OnecatKvTransferOp, kind),
    ),
    (
        "OnecatKvTransferOp",
        Some("src_dp"),
        offset_of!(ffi::OnecatKvTransferOp, src_dp),
    ),
    (
        "OnecatKvTransferOp",
        Some("dst_dp"),
        offset_of!(ffi::OnecatKvTransferOp, dst_dp),
    ),
    (
        "OnecatKvTransferOp",
        Some("src_slot"),
        offset_of!(ffi::OnecatKvTransferOp, src_slot),
    ),
    (
        "OnecatKvTransferOp",
        Some("dst_slot"),
        offset_of!(ffi::OnecatKvTransferOp, dst_slot),
    ),
    (
        "OnecatKvTransferOp",
        Some("num_pages"),
        offset_of!(ffi::OnecatKvTransferOp, num_pages),
    ),
    (
        "OnecatKvTransferOp",
        Some("prefix_hash"),
        offset_of!(ffi::OnecatKvTransferOp, prefix_hash),
    ),
    (
        "OnecatKvTransferOp",
        Some("src_pages"),
        offset_of!(ffi::OnecatKvTransferOp, src_pages),
    ),
    (
        "OnecatKvTransferOp",
        Some("dst_pages"),
        offset_of!(ffi::OnecatKvTransferOp, dst_pages),
    ),
    (
        "OnecatKvTransferOp",
        Some("reserved"),
        offset_of!(ffi::OnecatKvTransferOp, reserved),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        None,
        size_of::<ffi::OnecatMlaLatentInt8Desc>(),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("q_fp16"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, q_fp16),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("comp_cache_i8"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, comp_cache_i8),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("comp_scales_fp32"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, comp_scales_fp32),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, block_table),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, token_to_seq),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, positions),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("topk_indices"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, topk_indices),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, out_fp16),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("workspace"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, workspace),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, workspace_bytes),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, num_tokens),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, num_q_heads),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("head_dim"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, head_dim),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, block_size),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, topk),
    ),
    (
        "OnecatMlaLatentInt8Desc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatMlaLatentInt8Desc, softmax_scale),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        None,
        size_of::<ffi::OnecatGemmFp16StridedBatchedDesc>(),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("a"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, a),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("b"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, b),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("c"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, c),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("stride_a"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, stride_a),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("stride_b"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, stride_b),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("stride_c"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, stride_c),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, m),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("n"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, n),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, k),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("lda"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, lda),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("ldb"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, ldb),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("ldc"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, ldc),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("batch_count"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, batch_count),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("alpha"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, alpha),
    ),
    (
        "OnecatGemmFp16StridedBatchedDesc",
        Some("beta"),
        offset_of!(ffi::OnecatGemmFp16StridedBatchedDesc, beta),
    ),
    (
        "OnecatDampGateDesc",
        None,
        size_of::<ffi::OnecatDampGateDesc>(),
    ),
    (
        "OnecatDampGateDesc",
        Some("x_in"),
        offset_of!(ffi::OnecatDampGateDesc, x_in),
    ),
    (
        "OnecatDampGateDesc",
        Some("x_entry"),
        offset_of!(ffi::OnecatDampGateDesc, x_entry),
    ),
    (
        "OnecatDampGateDesc",
        Some("gate_w_fp32"),
        offset_of!(ffi::OnecatDampGateDesc, gate_w_fp32),
    ),
    (
        "OnecatDampGateDesc",
        Some("gate_b_fp32"),
        offset_of!(ffi::OnecatDampGateDesc, gate_b_fp32),
    ),
    (
        "OnecatDampGateDesc",
        Some("beta_fp32"),
        offset_of!(ffi::OnecatDampGateDesc, beta_fp32),
    ),
    (
        "OnecatDampGateDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatDampGateDesc, out_fp16),
    ),
    (
        "OnecatDampGateDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatDampGateDesc, num_tokens),
    ),
    (
        "OnecatDampGateDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatDampGateDesc, hidden_size),
    ),
    (
        "OnecatDampGateDesc",
        Some("eps"),
        offset_of!(ffi::OnecatDampGateDesc, eps),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        None,
        size_of::<ffi::OnecatMlaIdxHadamardPrepDesc>(),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("q_inout_fp16"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, q_inout_fp16),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("k_raw_fp16"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, k_raw_fp16),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("k_norm_weight_fp16"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, k_norm_weight_fp16),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("k_norm_bias_fp16"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, k_norm_bias_fp16),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("weights_raw_fp16"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, weights_raw_fp16),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("k_cache_i8"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, k_cache_i8),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("k_scales_fp32"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, k_scales_fp32),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("q_weights_out_fp32"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, q_weights_out_fp32),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, cos_sin_cache),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, block_table),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, token_to_seq),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, positions),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, num_tokens),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("idx_heads"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, idx_heads),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, max_position),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, block_size),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, dcp_size),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, dcp_rank),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, virtual_dummy_block),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, phys_dummy_block),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, norm_eps),
    ),
    (
        "OnecatMlaIdxHadamardPrepDesc",
        Some("weights_scale"),
        offset_of!(ffi::OnecatMlaIdxHadamardPrepDesc, weights_scale),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        None,
        size_of::<ffi::OnecatMlaLatent576PrepDesc>(),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("q_rope_in_fp16"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, q_rope_in_fp16),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("q_rope_out_fp16"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, q_rope_out_fp16),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("kv_a_raw_fp16"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, kv_a_raw_fp16),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("kv_norm_w_fp16"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, kv_norm_w_fp16),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("kv_normed_out_fp16"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, kv_normed_out_fp16),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("win_ring_fp16"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, win_ring_fp16),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("c_kv_cache_i8"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, c_kv_cache_i8),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("c_kv_scales_fp32"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, c_kv_scales_fp32),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("k_rope_cache_fp16"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, k_rope_cache_fp16),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("cos_sin_cache"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, cos_sin_cache),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, block_table),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, token_to_seq),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, state_slots),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, positions),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, num_tokens),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("num_q_heads"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, num_q_heads),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("q_in_stride"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, q_in_stride),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("q_in_offset"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, q_in_offset),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("q_out_stride"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, q_out_stride),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("q_out_offset"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, q_out_offset),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("max_position"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, max_position),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, block_size),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("win_ring_len"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, win_ring_len),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, dcp_size),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, dcp_rank),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, virtual_dummy_block),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, phys_dummy_block),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("write_paged"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, write_paged),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("direct_ring_write"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, direct_ring_write),
    ),
    (
        "OnecatMlaLatent576PrepDesc",
        Some("norm_eps"),
        offset_of!(ffi::OnecatMlaLatent576PrepDesc, norm_eps),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        None,
        size_of::<ffi::OnecatMlaDcpLatent576AttnDesc>(),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("q_fp16"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, q_fp16),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("win_ring_fp16"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, win_ring_fp16),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("kv_cur_fp16"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, kv_cur_fp16),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("c_kv_cache_i8"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, c_kv_cache_i8),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("c_kv_scales_fp32"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, c_kv_scales_fp32),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("k_rope_cache_fp16"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, k_rope_cache_fp16),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("block_table"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, block_table),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, token_to_seq),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, query_start_loc),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, state_slots),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, positions),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("topk_indices"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, topk_indices),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("out_local_fp16"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, out_local_fp16),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("lse_local_fp32"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, lse_local_fp32),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, workspace),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, workspace_bytes),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("peer_stride_bytes"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, peer_stride_bytes),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, num_tokens),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("token_offset"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, token_offset),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("local_q_heads"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, local_q_heads),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("max_blocks_per_seq"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, max_blocks_per_seq),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, block_size),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("window_size"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, window_size),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("win_ring_len"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, win_ring_len),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, topk),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("dcp_size"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, dcp_size),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("dcp_rank"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, dcp_rank),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("virtual_dummy_block"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, virtual_dummy_block),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("phys_dummy_block"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, phys_dummy_block),
    ),
    (
        "OnecatMlaDcpLatent576AttnDesc",
        Some("softmax_scale"),
        offset_of!(ffi::OnecatMlaDcpLatent576AttnDesc, softmax_scale),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        None,
        size_of::<ffi::OnecatMlaIdxWkWprojDesc>(),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("normed_fp16"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, normed_fp16),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("wk_fp8_codes"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, wk_fp8_codes),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("wk_scales"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, wk_scales),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("wproj_fp16"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, wproj_fp16),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("out_wk_fp16"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, out_wk_fp16),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("out_weights_fp32"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, out_weights_fp32),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, workspace),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, workspace_bytes),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, num_tokens),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("k"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, k),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("n_wk"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, n_wk),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("n_wproj"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, n_wproj),
    ),
    (
        "OnecatMlaIdxWkWprojDesc",
        Some("weight_scale"),
        offset_of!(ffi::OnecatMlaIdxWkWprojDesc, weight_scale),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        None,
        size_of::<ffi::OnecatMlaDcpTopkCoalDesc>(),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("scores_fp16"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, scores_fp16),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, token_to_seq),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("positions"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, positions),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("owned_lb"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, owned_lb),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("owned_counts"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, owned_counts),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("local_pairs_u64"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, local_pairs_u64),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("scratch_buf"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, scratch_buf),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("scratch_bytes"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, scratch_bytes),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("out_topk_i32"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, out_topk_i32),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, num_rows),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("score_stride"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, score_stride),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("max_owned_blocks"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, max_owned_blocks),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("block_size"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, block_size),
    ),
    (
        "OnecatMlaDcpTopkCoalDesc",
        Some("topk"),
        offset_of!(ffi::OnecatMlaDcpTopkCoalDesc, topk),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        None,
        size_of::<ffi::OnecatMoeMxfp4QpnGuRepackDesc>(),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        Some("qcodes"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuRepackDesc, qcodes),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        Some("qscales"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuRepackDesc, qscales),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuRepackDesc, workspace),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuRepackDesc, workspace_bytes),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuRepackDesc, num_experts),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuRepackDesc, intermediate_size),
    ),
    (
        "OnecatMoeMxfp4QpnGuRepackDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuRepackDesc, hidden_size),
    ),
    (
        "OnecatMoeFp8Qpn8GuRepackDesc",
        None,
        size_of::<ffi::OnecatMoeFp8Qpn8GuRepackDesc>(),
    ),
    (
        "OnecatMoeFp8Qpn8GuRepackDesc",
        Some("qpn8_codes"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuRepackDesc, qpn8_codes),
    ),
    (
        "OnecatMoeFp8Qpn8GuRepackDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuRepackDesc, workspace),
    ),
    (
        "OnecatMoeFp8Qpn8GuRepackDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuRepackDesc, workspace_bytes),
    ),
    (
        "OnecatMoeFp8Qpn8GuRepackDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuRepackDesc, intermediate_size),
    ),
    (
        "OnecatMoeFp8Qpn8GuRepackDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuRepackDesc, hidden_size),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        None,
        size_of::<ffi::OnecatMoeRouterCoopPlanDesc>(),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("hidden_fp16"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, hidden_fp16),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("gate_weight_fp16"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, gate_weight_fp16),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("bias_fp32"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, bias_fp32),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("ws_logits_zeroed"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, ws_logits_zeroed),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("ctrl_zeroed"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, ctrl_zeroed),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("out_ids"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, out_ids),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("out_weights"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, out_weights),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("out_perm"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, out_perm),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("out_gids"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, out_gids),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("out_goff"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, out_goff),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, num_tokens),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, hidden_size),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, num_experts),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, top_k),
    ),
    (
        "OnecatMoeRouterCoopPlanDesc",
        Some("routed_scale"),
        offset_of!(ffi::OnecatMoeRouterCoopPlanDesc, routed_scale),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        None,
        size_of::<ffi::OnecatMoeMxfp4QpnGuForwardDesc>(),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("w13_qcodes_qpngu"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, w13_qcodes_qpngu),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("w13_qscales_qpngu"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, w13_qscales_qpngu),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("w13_gscales"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, w13_gscales),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("w2_qcodes_qpn"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, w2_qcodes_qpn),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("w2_qscales_qpn"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, w2_qscales_qpn),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("w2_gscales"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, w2_gscales),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("hidden_fp16"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, hidden_fp16),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("expert_ids"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, expert_ids),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("expert_weights"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, expert_weights),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("perm"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, perm),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("gids"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, gids),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("goff"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, goff),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("shared_out_fp16"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, shared_out_fp16),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("moe_out_f32"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, moe_out_f32),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, workspace),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, workspace_bytes),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, num_tokens),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("num_experts"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, num_experts),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("top_k"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, top_k),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, hidden_size),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, intermediate_size),
    ),
    (
        "OnecatMoeMxfp4QpnGuForwardDesc",
        Some("swiglu_limit"),
        offset_of!(ffi::OnecatMoeMxfp4QpnGuForwardDesc, swiglu_limit),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        None,
        size_of::<ffi::OnecatMoeFp8Qpn8GuSharedDesc>(),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("gu_qpn8gu_codes"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, gu_qpn8gu_codes),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("gu_scales"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, gu_scales),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("dn_qpn8_codes"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, dn_qpn8_codes),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("dn_scales"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, dn_scales),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("input_fp16"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, input_fp16),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("ws_gu_atom_zeroed"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, ws_gu_atom_zeroed),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("tile_done_zeroed"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, tile_done_zeroed),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("mid_fp16"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, mid_fp16),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("moe_out_f32"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, moe_out_f32),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("out_fp16"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, out_fp16),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, workspace),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, workspace_bytes),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, num_tokens),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, hidden_size),
    ),
    (
        "OnecatMoeFp8Qpn8GuSharedDesc",
        Some("intermediate_size"),
        offset_of!(ffi::OnecatMoeFp8Qpn8GuSharedDesc, intermediate_size),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        None,
        size_of::<ffi::OnecatGemmFp8Qpn8StridedDpDesc>(),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("qpn8_codes"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, qpn8_codes),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("w_scales"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, w_scales),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("input_fp16"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, input_fp16),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("local_out_fp16"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, local_out_fp16),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, m),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("n"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, n),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, k),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("lda"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, lda),
    ),
    (
        "OnecatGemmFp8Qpn8StridedDpDesc",
        Some("col_off"),
        offset_of!(ffi::OnecatGemmFp8Qpn8StridedDpDesc, col_off),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        None,
        size_of::<ffi::OnecatCommQkvRecvSplitRmsNormDesc>(),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("local_in_fp16"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, local_in_fp16),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("q_norm_weight_fp16"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, q_norm_weight_fp16),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("out_q_latent_fp16"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, out_q_latent_fp16),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("out_kv_raw_fp16"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, out_kv_raw_fp16),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, num_tokens),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("q_lora_rank"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, q_lora_rank),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("kv_dim"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, kv_dim),
    ),
    (
        "OnecatCommQkvRecvSplitRmsNormDesc",
        Some("eps"),
        offset_of!(ffi::OnecatCommQkvRecvSplitRmsNormDesc, eps),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        None,
        size_of::<ffi::OnecatCommPushRmsNormF32Desc>(),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("src_f32"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, src_f32),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("hidden_out_fp16"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, hidden_out_fp16),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("residual_inout_fp16"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, residual_inout_fp16),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("norm_weight_fp16"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, norm_weight_fp16),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, num_tokens),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("hidden_size"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, hidden_size),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("eps"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, eps),
    ),
    (
        "OnecatCommPushRmsNormF32Desc",
        Some("zero_src_f32"),
        offset_of!(ffi::OnecatCommPushRmsNormF32Desc, zero_src_f32),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        None,
        size_of::<ffi::OnecatGemmFp16HeadBatchedDesc>(),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        Some("x"),
        offset_of!(ffi::OnecatGemmFp16HeadBatchedDesc, x),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        Some("w"),
        offset_of!(ffi::OnecatGemmFp16HeadBatchedDesc, w),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        Some("out"),
        offset_of!(ffi::OnecatGemmFp16HeadBatchedDesc, out),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        Some("m"),
        offset_of!(ffi::OnecatGemmFp16HeadBatchedDesc, m),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        Some("heads"),
        offset_of!(ffi::OnecatGemmFp16HeadBatchedDesc, heads),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        Some("k"),
        offset_of!(ffi::OnecatGemmFp16HeadBatchedDesc, k),
    ),
    (
        "OnecatGemmFp16HeadBatchedDesc",
        Some("n"),
        offset_of!(ffi::OnecatGemmFp16HeadBatchedDesc, n),
    ),
    (
        "OnecatHadamard128Desc",
        None,
        size_of::<ffi::OnecatHadamard128Desc>(),
    ),
    (
        "OnecatHadamard128Desc",
        Some("input_fp16"),
        offset_of!(ffi::OnecatHadamard128Desc, input_fp16),
    ),
    (
        "OnecatHadamard128Desc",
        Some("output_fp16"),
        offset_of!(ffi::OnecatHadamard128Desc, output_fp16),
    ),
    (
        "OnecatHadamard128Desc",
        Some("num_rows"),
        offset_of!(ffi::OnecatHadamard128Desc, num_rows),
    ),
    (
        "OnecatHadamard128Desc",
        Some("scale"),
        offset_of!(ffi::OnecatHadamard128Desc, scale),
    ),
    (
        "OnecatPooledKeyDesc",
        None,
        size_of::<ffi::OnecatPooledKeyDesc>(),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("k_fp16"),
        offset_of!(ffi::OnecatPooledKeyDesc, k_fp16),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("gate_fp16"),
        offset_of!(ffi::OnecatPooledKeyDesc, gate_fp16),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("ape_fp16"),
        offset_of!(ffi::OnecatPooledKeyDesc, ape_fp16),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("positions"),
        offset_of!(ffi::OnecatPooledKeyDesc, positions),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("token_to_seq"),
        offset_of!(ffi::OnecatPooledKeyDesc, token_to_seq),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatPooledKeyDesc, state_slots),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("ring_k_fp16"),
        offset_of!(ffi::OnecatPooledKeyDesc, ring_k_fp16),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("ring_gate_fp16"),
        offset_of!(ffi::OnecatPooledKeyDesc, ring_gate_fp16),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("pooled_fp16"),
        offset_of!(ffi::OnecatPooledKeyDesc, pooled_fp16),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatPooledKeyDesc, num_tokens),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("pool_size"),
        offset_of!(ffi::OnecatPooledKeyDesc, pool_size),
    ),
    (
        "OnecatPooledKeyDesc",
        Some("ring_size"),
        offset_of!(ffi::OnecatPooledKeyDesc, ring_size),
    ),
    (
        "OnecatPooledKeyExpandDesc",
        None,
        size_of::<ffi::OnecatPooledKeyExpandDesc>(),
    ),
    (
        "OnecatPooledKeyExpandDesc",
        Some("pool_topk"),
        offset_of!(ffi::OnecatPooledKeyExpandDesc, pool_topk),
    ),
    (
        "OnecatPooledKeyExpandDesc",
        Some("positions"),
        offset_of!(ffi::OnecatPooledKeyExpandDesc, positions),
    ),
    (
        "OnecatPooledKeyExpandDesc",
        Some("out_topk"),
        offset_of!(ffi::OnecatPooledKeyExpandDesc, out_topk),
    ),
    (
        "OnecatPooledKeyExpandDesc",
        Some("num_rows"),
        offset_of!(ffi::OnecatPooledKeyExpandDesc, num_rows),
    ),
    (
        "OnecatPooledKeyExpandDesc",
        Some("topk_pools"),
        offset_of!(ffi::OnecatPooledKeyExpandDesc, topk_pools),
    ),
    (
        "OnecatPooledKeyExpandDesc",
        Some("pool_size"),
        offset_of!(ffi::OnecatPooledKeyExpandDesc, pool_size),
    ),
    (
        "OnecatKdaRecurrentDesc",
        None,
        size_of::<ffi::OnecatKdaRecurrentDesc>(),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("qkv"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, qkv),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("g_raw"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, g_raw),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("beta_raw"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, beta_raw),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("a_log"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, a_log),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("dt_bias"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, dt_bias),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("ssm_state"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, ssm_state),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, state_slots),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, query_start_loc),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("output"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, output),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("replay_inputs"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, replay_inputs),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("replay_lens"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, replay_lens),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("replay_sides"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, replay_sides),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, num_seqs),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, num_tokens),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("num_heads"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, num_heads),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, head_dim),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("qkv_row_stride"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, qkv_row_stride),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("beta_row_stride"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, beta_row_stride),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("replay_capacity"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, replay_capacity),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("chunk_tokens"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, chunk_tokens),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("lower_bound"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, lower_bound),
    ),
    (
        "OnecatKdaRecurrentDesc",
        Some("scale"),
        offset_of!(ffi::OnecatKdaRecurrentDesc, scale),
    ),
    (
        "OnecatKdaChunkDesc",
        None,
        size_of::<ffi::OnecatKdaChunkDesc>(),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("qkv"),
        offset_of!(ffi::OnecatKdaChunkDesc, qkv),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("g_raw"),
        offset_of!(ffi::OnecatKdaChunkDesc, g_raw),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("beta_raw"),
        offset_of!(ffi::OnecatKdaChunkDesc, beta_raw),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("a_log"),
        offset_of!(ffi::OnecatKdaChunkDesc, a_log),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("dt_bias"),
        offset_of!(ffi::OnecatKdaChunkDesc, dt_bias),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("ssm_state"),
        offset_of!(ffi::OnecatKdaChunkDesc, ssm_state),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("state_slots"),
        offset_of!(ffi::OnecatKdaChunkDesc, state_slots),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("query_start_loc"),
        offset_of!(ffi::OnecatKdaChunkDesc, query_start_loc),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("output"),
        offset_of!(ffi::OnecatKdaChunkDesc, output),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("workspace"),
        offset_of!(ffi::OnecatKdaChunkDesc, workspace),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("workspace_bytes"),
        offset_of!(ffi::OnecatKdaChunkDesc, workspace_bytes),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("num_seqs"),
        offset_of!(ffi::OnecatKdaChunkDesc, num_seqs),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("num_tokens"),
        offset_of!(ffi::OnecatKdaChunkDesc, num_tokens),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("num_heads"),
        offset_of!(ffi::OnecatKdaChunkDesc, num_heads),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("head_dim"),
        offset_of!(ffi::OnecatKdaChunkDesc, head_dim),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("qkv_row_stride"),
        offset_of!(ffi::OnecatKdaChunkDesc, qkv_row_stride),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("beta_row_stride"),
        offset_of!(ffi::OnecatKdaChunkDesc, beta_row_stride),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("window_chunks"),
        offset_of!(ffi::OnecatKdaChunkDesc, window_chunks),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("num_chunk_seqs"),
        offset_of!(ffi::OnecatKdaChunkDesc, num_chunk_seqs),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("num_chunks"),
        offset_of!(ffi::OnecatKdaChunkDesc, num_chunks),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("lower_bound"),
        offset_of!(ffi::OnecatKdaChunkDesc, lower_bound),
    ),
    (
        "OnecatKdaChunkDesc",
        Some("scale"),
        offset_of!(ffi::OnecatKdaChunkDesc, scale),
    ),
];

/// The `scale_format` values are ABI: the C header pins the same numbers in `test_abi_layout.cu`.
const _: () = assert!(ffi::ONECAT_NVFP4_SCALES_FP8 == 0 && ffi::ONECAT_NVFP4_SCALES_S6_PLANES == 1);

#[test]
fn test_abi_layout() {
    let mut expected: HashMap<(String, Option<String>), usize> = EXPECTED_LAYOUT
        .iter()
        .map(|&(s, f, v)| ((s.to_owned(), f.map(str::to_owned)), v))
        .collect();
    assert_eq!(
        expected.len(),
        EXPECTED_LAYOUT.len(),
        "duplicate entry in Rust EXPECTED_LAYOUT"
    );

    let mut count: usize = 0;
    let table_ptr = unsafe { ffi::onecat_abi_layout_table(&mut count) };
    assert!(
        !table_ptr.is_null(),
        "onecat_abi_layout_table returned NULL"
    );
    assert_eq!(
        count,
        expected.len(),
        "C ABI layout table entry count ({count}) != Rust expected count ({})",
        expected.len()
    );

    let entries = unsafe { std::slice::from_raw_parts(table_ptr, count) };
    for (idx, entry) in entries.iter().enumerate() {
        assert!(
            !entry.struct_name.is_null(),
            "ABI layout entry {idx} has NULL struct_name"
        );
        let struct_name = unsafe { CStr::from_ptr(entry.struct_name) }
            .to_str()
            .expect("struct_name must be valid UTF-8");
        let field_name = if entry.field_name.is_null() {
            None
        } else {
            Some(
                unsafe { CStr::from_ptr(entry.field_name) }
                    .to_str()
                    .expect("field_name must be valid UTF-8"),
            )
        };
        let key = (struct_name.to_owned(), field_name.map(str::to_owned));
        let rust_val = expected.remove(&key).unwrap_or_else(|| {
            panic!("C ABI layout table contains unexpected entry ({struct_name}, {field_name:?})")
        });
        assert_eq!(
            entry.size_or_offset, rust_val,
            "ABI layout mismatch for {struct_name}.{field_name:?}: C={} vs Rust={rust_val}",
            entry.size_or_offset
        );
    }

    assert!(
        expected.is_empty(),
        "Rust expects ABI layout entries missing from C table: {expected:?}"
    );
}

#[test]
fn test_abi_layout_k8v4() {
    assert_eq!(ffi::OnecatKvCodec::ONECAT_KV_K8V4 as i32, 5);
    assert_eq!(size_of::<ffi::OnecatTieredKvPackDesc>(), 80);
    assert_eq!(
        offset_of!(ffi::OnecatTieredKvPackDesc, v_data_bytes_per_block),
        64
    );
    assert_eq!(
        offset_of!(ffi::OnecatTieredKvPackDesc, v_scale_bytes_per_block),
        68
    );
    assert_eq!(offset_of!(ffi::OnecatTieredKvPackDesc, pack_to_staging), 72);
}
