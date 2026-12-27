// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for MLA indexer, compressor (C2), latent KV cache, and MLA attention.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatC2PoolNormDesc, OnecatDcpMqaKvWriteDesc, OnecatDsaIndexerPrepDesc,
    OnecatKvBlockTransferDesc, OnecatLayerNormDesc, OnecatMlaAttnDesc, OnecatMlaDcpCombineDesc,
    OnecatMlaDcpInt8AttnDesc, OnecatMlaDcpLatent576AttnDesc, OnecatMlaDcpTopkCoalDesc,
    OnecatMlaIdxHadamardPrepDesc, OnecatMlaIdxWkWprojDesc, OnecatMlaIndexInt8Desc,
    OnecatMlaIndexPartialDesc, OnecatMlaIndexerDesc, OnecatMlaLatent576PrepDesc, OnecatMlaPrepDesc,
    OnecatMlaRingCommitDesc, OnecatMlaRingPrepDesc, OnecatMlaTopkCausalDesc,
    OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatPagedLatentInt8WriteDesc,
    OnecatPagedLatentWriteDesc, OnecatRopeTailDesc, OnecatStream,
};
use onecat_sys::{Comm, Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn mla_index_score(
    sess: &Session,
    desc: &OnecatMlaIndexerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_mla_index_score(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn rope_init_cache(
    cos_sin_cache_fp32: DeviceMutPtr,
    max_position: i32,
    compressed: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_rope_init_cache(
            cos_sin_cache_fp32.as_typed_mut_ptr::<f32>(),
            max_position,
            compressed,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn rope_apply_tail64_fp16(desc: &OnecatRopeTailDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_rope_apply_tail64_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_c2_pool_norm_fp16(desc: &OnecatC2PoolNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_c2_pool_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_c2_save_verify_fp32(
    kv_fp32: DevicePtr,
    score_fp32: DevicePtr,
    hist_fp32: DeviceMutPtr,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_c2_save_verify_fp32(
            kv_fp32.as_typed_ptr::<f32>(),
            score_fp32.as_typed_ptr::<f32>(),
            hist_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_c2_commit_accept_fp32(
    hist_fp32: DevicePtr,
    state_slots: DevicePtr,
    accept_idx: DevicePtr,
    partial_state_fp32: DeviceMutPtr,
    num_seqs: i32,
    verify_k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_c2_commit_accept_fp32(
            hist_fp32.as_typed_ptr::<f32>(),
            state_slots.as_typed_ptr::<i32>(),
            accept_idx.as_typed_ptr::<i32>(),
            partial_state_fp32.as_typed_mut_ptr::<f32>(),
            num_seqs,
            verify_k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_paged_latent_write_fp16(
    desc: &OnecatPagedLatentWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_paged_latent_write_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_score_partial(
    sess: &Session,
    desc: &OnecatMlaIndexPartialDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_score_partial(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_causal(
    desc: &OnecatMlaTopkCausalDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_causal(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_score_partial_fp16(
    sess: &Session,
    desc: &OnecatMlaIndexPartialDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_score_partial_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_causal_fp16(
    desc: &OnecatMlaTopkCausalDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_causal_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_fp16(sess: &Session, desc: &OnecatMlaAttnDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_invrope_fp16(
    sess: &Session,
    desc: &OnecatMlaAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_invrope_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_prep_fp16(desc: &OnecatMlaPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_prep_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn kv_block_copy_fp16(
    cache_fp16: DeviceMutPtr,
    src_blocks: DevicePtr,
    dst_blocks: DevicePtr,
    num_pairs: i32,
    elems_per_block: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_kv_block_copy_fp16(
            cache_fp16.as_mut_ptr(),
            src_blocks.as_typed_ptr::<i32>(),
            dst_blocks.as_typed_ptr::<i32>(),
            num_pairs,
            elems_per_block,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_ring_prep_fp16(desc: &OnecatMlaRingPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_ring_prep_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_ring_prep_dcp_ag_fp16(
    comm: &Comm,
    desc: &OnecatMlaRingPrepDesc,
    q_ag_out_fp16: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_ring_prep_dcp_ag_fp16(
            comm.raw(),
            desc,
            q_ag_out_fp16.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_ring_commit_fp16(
    desc: &OnecatMlaRingCommitDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_ring_commit_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_paged_latent_write_int8(
    desc: &OnecatPagedLatentInt8WriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_paged_latent_write_int8(desc, stream) })?;
    Ok(())
}

#[derive(Clone, Copy)]
pub struct KvBlockCopyBytesArgs {
    pub cache_bytes: DeviceMutPtr,
    pub src_vblocks: DevicePtr,
    pub dst_vblocks: DevicePtr,
    pub num_pairs: i32,
    pub bytes_per_block: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
}

#[inline]
pub fn kv_block_copy_bytes(args: &KvBlockCopyBytesArgs, stream: OnecatStream) -> Result<()> {
    check(unsafe {
        ffi::onecat_kv_block_copy_bytes(
            args.cache_bytes.as_mut_ptr(),
            args.src_vblocks.as_typed_ptr::<i32>(),
            args.dst_vblocks.as_typed_ptr::<i32>(),
            args.num_pairs,
            args.bytes_per_block,
            args.dcp_size,
            args.dcp_rank,
            args.virtual_dummy_block,
            args.phys_dummy_block,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn kv_block_transfer_bytes(
    desc: &OnecatKvBlockTransferDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_kv_block_transfer_bytes(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_score_int8_dcp(
    sess: &Session,
    desc: &OnecatMlaIndexInt8Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_score_int8_dcp(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_local(
    desc: &OnecatMlaTopkLocalDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_local(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_local_pruned(
    desc: &OnecatMlaTopkLocalDesc,
    blk_max_fp16: DevicePtr,
    blk_max_stride: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_index_topk_local_pruned(
            desc,
            blk_max_fp16.as_ptr(),
            blk_max_stride,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_merge(
    desc: &OnecatMlaTopkMergeDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_merge(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_int8(
    sess: &Session,
    desc: &OnecatMlaDcpInt8AttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_int8(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_int8_p2p(
    sess: &Session,
    comm: &Comm,
    desc: &OnecatMlaDcpInt8AttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_int8_p2p(sess.raw(), comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_combine_invrope(
    desc: &OnecatMlaDcpCombineDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_combine_invrope(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_int8_ll_fused(
    sess: &Session,
    comm: &Comm,
    attn_desc: &OnecatMlaDcpInt8AttnDesc,
    combine_desc: &OnecatMlaDcpCombineDesc,
    precompact_cache_buf: DeviceMutPtr,
    reuse_precompact: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_dcp_int8_ll_fused(
            sess.raw(),
            comm.raw(),
            attn_desc,
            combine_desc,
            precompact_cache_buf.as_mut_ptr(),
            i32::from(reuse_precompact),
            stream,
        )
    })?;
    Ok(())
}

#[derive(Copy, Clone)]
pub struct MlaIdxRopeQwDcpAgArgs {
    pub q_in_fp16: DevicePtr,
    pub x_hidden_fp16: DevicePtr,
    pub weights_proj_fp16: DevicePtr,
    pub cos_sin_cache: DevicePtr,
    pub positions: DevicePtr,
    pub q_ag_out_fp16: DeviceMutPtr,
    pub w_ag_out_fp32: DeviceMutPtr,
    pub num_tokens: i32,
    pub max_position: i32,
    pub weight_scale: f32,
}

#[inline]
pub fn attn_mla_idx_rope_qw_dcp_ag(
    comm: &Comm,
    args: &MlaIdxRopeQwDcpAgArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_idx_rope_qw_dcp_ag(
            comm.raw(),
            args.q_in_fp16.as_ptr(),
            args.x_hidden_fp16.as_ptr(),
            args.weights_proj_fp16.as_ptr(),
            args.cos_sin_cache.as_typed_ptr::<f32>(),
            args.positions.as_typed_ptr::<i32>(),
            args.q_ag_out_fp16.as_mut_ptr(),
            args.w_ag_out_fp32.as_typed_mut_ptr::<f32>(),
            args.num_tokens,
            args.max_position,
            args.weight_scale,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_ll_all_gather_u64(
    comm: &Comm,
    src_u64: DevicePtr,
    dst_u64: DeviceMutPtr,
    count_u64: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_dcp_ll_all_gather_u64(
            comm.raw(),
            src_u64.as_typed_ptr::<u64>(),
            dst_u64.as_typed_mut_ptr::<u64>(),
            count_u64,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn layernorm_fp16(desc: &OnecatLayerNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_layernorm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dsa_indexer_prep_int8(desc: &OnecatDsaIndexerPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_dsa_indexer_prep_int8(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dcp_mqa_kv_write(desc: &OnecatDcpMqaKvWriteDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_dcp_mqa_kv_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_idx_prep_hadamard_fp16(
    desc: &OnecatMlaIdxHadamardPrepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_idx_prep_hadamard_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_latent576_prep_fp16(
    desc: &OnecatMlaLatent576PrepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_latent576_prep_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_ring576_commit_fp16(
    desc: &OnecatMlaRingCommitDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_ring576_commit_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_latent576(
    sess: &Session,
    desc: &OnecatMlaDcpLatent576AttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_latent576(sess.raw(), desc, stream) })?;
    Ok(())
}

pub fn attn_mla_dcp_latent576_p2p(
    sess: &Session,
    comm: &Comm,
    desc: &OnecatMlaDcpLatent576AttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_latent576_p2p(sess.raw(), comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_latent576_ll_fused(
    sess: &Session,
    comm: &Comm,
    desc: &OnecatMlaDcpLatent576AttnDesc,
    combine_desc: &OnecatMlaDcpCombineDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_dcp_latent576_ll_fused(
            sess.raw(),
            comm.raw(),
            desc,
            combine_desc,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_idx_wk_wproj_fused_fp8(
    desc: &OnecatMlaIdxWkWprojDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_idx_wk_wproj_fused_fp8(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_dcp_coal(
    comm: &Comm,
    desc: &OnecatMlaDcpTopkCoalDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_dcp_coal(comm.raw(), desc, stream) })?;
    Ok(())
}
