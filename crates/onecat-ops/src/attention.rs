// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for RoPE, KV-write, Paged Attention, QSA Sparse/Dense, and Spec GQA.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatDcpLseCombineDesc, OnecatDcpPagedLseDesc, OnecatDcpSlotMapDesc,
    OnecatKvClipNormWriteDesc, OnecatKvCodec, OnecatPagedAttnDesc, OnecatQkNormMropeKvDesc,
    OnecatQkNormRopeKvDesc, OnecatQrClipScaleDesc, OnecatQsaDenseDecodeDesc,
    OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc, OnecatQsaScorerDesc, OnecatQsaShardSelectDesc,
    OnecatQsaSparseAttnDesc, OnecatQsaTopkPagesDesc, OnecatRelPagedAttnDesc,
    OnecatSpecCtxKvWriteDesc, OnecatSpecPagedGqaDesc, OnecatStream, OnecatTieredKvLayerDesc,
    OnecatTieredKvPackDesc, OnecatTieredKvResolveDesc, OnecatTieredKvWriteDesc,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};
use crate::{
    OnecatHostKvBinding, OnecatHostKvLayerDesc, OnecatHostKvReadDesc, OnecatHostKvWriteDesc,
};

pub use crate::mla::*;
pub use onecat_sys::ffi::OnecatDcpTokenSparseMqaDesc;

// ============================================================================
// RoPE, QK-Norm+KV-Write, and Paged Attention
// ============================================================================

#[inline]
pub fn rope_init_fp64_cache(
    cos_sin_cache_fp32: DeviceMutPtr,
    max_position: i32,
    rotary_dim: i32,
    rope_theta: f64,
    yarn_factor: f64,
    stream: OnecatStream,
) -> Result<()> {
    rope_init_fp64_cache_ex(
        cos_sin_cache_fp32,
        max_position,
        rotary_dim,
        rope_theta,
        yarn_factor,
        0,
        stream,
    )
}

#[inline]
pub fn rope_init_fp64_cache_ex(
    cos_sin_cache_fp32: DeviceMutPtr,
    max_position: i32,
    rotary_dim: i32,
    rope_theta: f64,
    yarn_factor: f64,
    yarn_original_max_position: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_rope_init_fp64_cache_ex(
            cos_sin_cache_fp32.as_mut_ptr(),
            max_position,
            rotary_dim,
            rope_theta,
            yarn_factor,
            yarn_original_max_position,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qk_norm_rope_kv_write(desc: &OnecatQkNormRopeKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_qk_norm_rope_kv_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qk_norm_mrope_kv_write(desc: &OnecatQkNormMropeKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qk_norm_mrope_kv_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn paged_attention(
    sess: &Session,
    desc: &OnecatPagedAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_paged_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn paged_attention_gated_fp16(
    sess: &Session,
    desc: &OnecatPagedAttnDesc,
    gate: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_paged_attention_gated_fp16(sess.raw(), desc, gate.as_ptr(), stream)
    })?;
    Ok(())
}

// ============================================================================
// QSA Indexer & Sparse / Dense Attention
// ============================================================================

#[inline]
pub fn qsa_index_score(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_index_score(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_index_score_gated(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    min_sparse_cblocks: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_index_score_gated(sess.raw(), desc, min_sparse_cblocks, stream)
    })?;
    Ok(())
}

#[inline]
pub fn qsa_index_score_sharded(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    min_sparse_cblocks: i32,
    shard_rank: i32,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_index_score_sharded(
            sess.raw(),
            desc,
            min_sparse_cblocks,
            shard_rank,
            shard_count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_attention(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_sparse_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_decode_gated(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    q_gate: DevicePtr,
    min_sparse_kv_len: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_sparse_decode_gated(
            sess.raw(),
            desc,
            q_gate.as_ptr(),
            min_sparse_kv_len,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_prefill_union_d256_fp16(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    q_gate: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_sparse_prefill_union_d256_fp16(sess.raw(), desc, q_gate.as_ptr(), stream)
    })?;
    Ok(())
}

#[inline]
pub fn qsa_dense_decode_g4_m8_fp16(
    desc: &OnecatQsaDenseDecodeDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_dense_decode_g4_m8_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_qsa_pre_index_fp16(desc: &OnecatQsaPreIndexDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qsa_pre_index_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_qsa_scores_to_topk_pages(
    desc: &OnecatQsaTopkPagesDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qsa_scores_to_topk_pages(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_scores_to_topk_pages_gated(
    desc: &OnecatQsaTopkPagesDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_scores_to_topk_pages_gated(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_topk_pages_local_sharded(
    desc: &OnecatQsaTopkPagesDesc,
    out_local_pairs: DeviceMutPtr,
    shard_rank: i32,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_topk_pages_local_sharded(
            desc,
            out_local_pairs.as_mut_ptr(),
            shard_rank,
            shard_count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_topk_pages_merge_sharded(
    desc: &OnecatQsaTopkPagesDesc,
    gathered_pairs: DevicePtr,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_topk_pages_merge_sharded(desc, gathered_pairs.as_ptr(), shard_count, stream)
    })?;
    Ok(())
}

/// Scores the index groups this rank stores.
#[inline]
pub fn qsa_shard_select_score(
    sess: &Session,
    desc: &OnecatQsaShardSelectDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_shard_select_score(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Lists this rank's best pages, tail page excluded, as `(score, page)` pairs.
#[inline]
pub fn qsa_shard_select_local(desc: &OnecatQsaShardSelectDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_shard_select_local(desc, stream) })?;
    Ok(())
}

/// Merges the candidates of all ranks: the tail page, then the best pages.
#[inline]
pub fn qsa_shard_select_merge(desc: &OnecatQsaShardSelectDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_shard_select_merge(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_qk_norm_rope_kv_write_and_pre_index_fp16(
    desc: &OnecatQsaFusedPrepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_qk_norm_rope_kv_write_and_pre_index_quant(
    desc: &OnecatQsaFusedPrepDesc,
    kv_codec: OnecatKvCodec,
    k_scales: DeviceMutPtr,
    v_scales: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
            desc,
            kv_codec,
            k_scales.as_typed_mut_ptr::<f32>(),
            v_scales.as_typed_mut_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

// ============================================================================
// Speculative Paged GQA & Multi-Layer Context KV Write
// ============================================================================

#[inline]
pub fn spec_paged_gqa_fp16(desc: &OnecatSpecPagedGqaDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_paged_gqa_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_ctx_kv_norm_rope_write(
    desc: &OnecatSpecCtxKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_ctx_kv_norm_rope_write(desc, stream) })?;
    Ok(())
}

// ============================================================================
// Relative-Bias Paged Attention, Log-Scaling Tau & Per-Head L2-Clip
// ============================================================================

#[inline]
pub fn attn_log_scaling_tau(
    positions: DevicePtr,
    out_tau_fp32: DeviceMutPtr,
    num_tokens: i32,
    n_floor: i32,
    alpha: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_log_scaling_tau(
            positions.as_typed_ptr::<i32>(),
            out_tau_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            n_floor,
            alpha,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_qr_l2_clip_scale(desc: &OnecatQrClipScaleDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qr_l2_clip_scale(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_kv_clip_norm_write(
    desc: &OnecatKvClipNormWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_kv_clip_norm_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn rel_paged_attention(
    sess: &Session,
    desc: &OnecatRelPagedAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_rel_paged_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Decode Context Parallelism (DCP): Sharded KV Slot Map, Paged LSE & Combine
// ============================================================================

#[inline]
pub fn attn_dcp_map_slots(desc: &OnecatDcpSlotMapDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_map_slots(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_dcp_paged_lse(
    sess: &Session,
    desc: &OnecatDcpPagedLseDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_paged_lse(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_dcp_lse_combine(desc: &OnecatDcpLseCombineDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_lse_combine(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_dcp_token_sparse_mqa(
    desc: &OnecatDcpTokenSparseMqaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_token_sparse_mqa(desc, stream) })?;
    Ok(())
}

/// Apply binding changes to the rank-local device table.
/// Both buffers must remain valid until the stream completes the operation.
#[inline]
pub fn hostkv_bind(
    changes: DevicePtr,
    count: i32,
    bindings: DeviceMutPtr,
    blocks: i32,
    dcp_size: i32,
    dcp_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hostkv_bind(
            changes.as_typed_ptr::<OnecatHostKvBinding>(),
            count,
            bindings.as_typed_mut_ptr::<OnecatHostKvBinding>(),
            blocks,
            dcp_size,
            dcp_rank,
            stream,
        )
    })?;
    Ok(())
}

/// Apply accepted row limits to private Main tails before eviction or handoff.
#[inline]
pub fn hostkv_trim(
    trims: DevicePtr,
    count: i32,
    first: &OnecatHostKvLayerDesc,
    main_layers: i32,
    mtp_layers: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hostkv_trim(
            trims.as_typed_ptr(),
            count,
            first,
            main_layers,
            mtp_layers,
            stream,
        )
    })?;
    Ok(())
}

/// Prepare physical slots for the KV writer, preserving needed tail rows.
#[inline]
pub fn hostkv_prepare(
    layer: &OnecatHostKvLayerDesc,
    write: &OnecatHostKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hostkv_prepare(layer, write, stream) })?;
    Ok(())
}

/// Write back KV after the writer has populated the prepared slots.
#[inline]
pub fn hostkv_writeback(
    layer: &OnecatHostKvLayerDesc,
    write: &OnecatHostKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hostkv_writeback(layer, write, stream) })?;
    Ok(())
}

/// Resolve the sparse selection or dense visible range to physical pages.
#[inline]
pub fn hostkv_resolve(
    layer: &OnecatHostKvLayerDesc,
    read: &OnecatHostKvReadDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hostkv_resolve(layer, read, stream) })?;
    Ok(())
}

/// Enqueue a drain for the specified range on the stream.
#[inline]
pub fn hostkv_drain(
    layer: &OnecatHostKvLayerDesc,
    first: i32,
    end: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hostkv_drain(layer, first, end, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_pack_blocks(desc: &OnecatTieredKvPackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_pack_blocks(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_init_directory(
    layer: &OnecatTieredKvLayerDesc,
    identity_seed_pages: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_init_directory(layer, identity_seed_pages, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_prepare_writes(
    layer: &OnecatTieredKvLayerDesc,
    write_desc: &OnecatTieredKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_prepare_writes(layer, write_desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_flush_writes(
    layer: &OnecatTieredKvLayerDesc,
    write_desc: &OnecatTieredKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_flush_writes(layer, write_desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_resolve_read(
    layer: &OnecatTieredKvLayerDesc,
    resolve_desc: &OnecatTieredKvResolveDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_resolve_read(layer, resolve_desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_invalidate_pages(
    layer: &OnecatTieredKvLayerDesc,
    virtual_block_ids: DevicePtr,
    num_blocks: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tiered_kv_invalidate_pages(
            layer,
            virtual_block_ids.as_typed_ptr::<i32>(),
            num_blocks,
            stream,
        )
    })?;
    Ok(())
}
