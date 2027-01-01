// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for MoE routers, fused/skinny FP8 MoE, and MXFP4 QPN MoE ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatMoeFusedDesc, OnecatMoeGgufDesc, OnecatMoeMxfp4ForwardDesc, OnecatMoeMxfp4PrepackDesc,
    OnecatMoeRouterDesc, OnecatMoeRouterPlanDesc, OnecatMoeRouterSqrtSpDesc,
    OnecatMoeSkinnyPrefillDesc, OnecatMoeSkinnyW2Desc, OnecatMoeSkinnyW13Desc, OnecatMoeWna16Desc,
    OnecatStream,
};
use onecat_sys::{Comm, Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use onecat_sys::ffi::{
    OnecatMoeActivation, OnecatMoeDenseDesc, OnecatMoeDenseSoftcapDesc,
    OnecatMoeFp8Qpn8GuRepackDesc, OnecatMoeFp8Qpn8GuSharedDesc, OnecatMoeMxfp4LatentDesc,
    OnecatMoeMxfp4QpnGuForwardDesc, OnecatMoeMxfp4QpnGuRepackDesc, OnecatMoeNvfp4GroupedDesc,
    OnecatMoeNvfp4PrepackDesc, OnecatMoeNvfp4SoftcapDesc, OnecatMoeRouterCoopPlanDesc,
    OnecatMoeSkinnyNvfp4W2Desc, OnecatMoeSkinnyNvfp4W13Desc, OnecatMoeTrellisPrepackDesc,
};

// ============================================================================
// Descriptor-Based Routers & Fused MoE
// ============================================================================

#[inline]
pub fn moe_router_topk(desc: &OnecatMoeRouterDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_topk(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fused_forward(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fused_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fused_forward_fp32(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fused_forward_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_block128_prefill(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fp8_block128_prefill(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_wna16_forward(
    sess: &Session,
    desc: &OnecatMoeWna16Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_wna16_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_gguf_forward(
    sess: &Session,
    desc: &OnecatMoeGgufDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_gguf_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_qpn_prepack(desc: &OnecatMoeNvfp4PrepackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_qpn_prepack(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_nvfp4_w13_swiglu(
    desc: &OnecatMoeSkinnyNvfp4W13Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_nvfp4_w13_swiglu(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_nvfp4_w2(desc: &OnecatMoeSkinnyNvfp4W2Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_nvfp4_w2(desc, stream) })?;
    Ok(())
}

/// Workspace bytes with which [`moe_nvfp4_grouped_forward`] runs `num_tokens` tokens as with any
/// larger workspace (same kernels, no smaller chunks or strips). It does not shrink as
/// `num_tokens` grows. 0 for an argument that is not positive.
#[inline]
pub fn moe_nvfp4_grouped_workspace_bytes(
    num_tokens: i32,
    num_experts: i32,
    top_k: i32,
    hidden_size: i32,
    intermediate_size: i32,
) -> usize {
    unsafe {
        ffi::onecat_moe_nvfp4_grouped_workspace_bytes(
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
        )
    }
}

#[inline]
pub fn moe_nvfp4_grouped_forward(
    sess: &Session,
    desc: &OnecatMoeNvfp4GroupedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_grouped_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_dense_forward(
    sess: &Session,
    desc: &OnecatMoeDenseDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_dense_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp16_geglu_forward(
    sess: &Session,
    desc: &OnecatMoeDenseDesc,
    per_expert_scale: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp16_geglu_forward(
            sess.raw(),
            desc,
            per_expert_scale.as_typed_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_softcap_forward(
    sess: &Session,
    desc: &OnecatMoeNvfp4SoftcapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_softcap_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_dense_softcap_forward(
    sess: &Session,
    desc: &OnecatMoeDenseSoftcapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_dense_softcap_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Skinny FP8 QPN8 MoE & Fused Router+SharedUp Plan
// ============================================================================

#[inline]
pub fn moe_fp8_qpn8_prepack(
    src_qweight: DevicePtr,
    dst_qcodes: DeviceMutPtr,
    num_experts: i32,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp8_qpn8_prepack(
            src_qweight.as_ptr(),
            dst_qcodes.as_mut_ptr(),
            num_experts,
            n,
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_prescale_f32_to_f16(
    src_scale_inv: DevicePtr,
    dst_scale_f16: DeviceMutPtr,
    count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp8_prescale_f32_to_f16(
            src_scale_inv.as_typed_ptr::<f32>(),
            dst_scale_f16.as_mut_ptr(),
            count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w13_silu(desc: &OnecatMoeSkinnyW13Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w13_silu(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w2_fused(desc: &OnecatMoeSkinnyW2Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w2_fused(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w2_fused_hcx(
    desc: &OnecatMoeSkinnyW2Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w2_fused_hcx(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_prefill(
    desc: &OnecatMoeSkinnyPrefillDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_prefill(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn router_pack_fp16_weights(
    src_rw: DevicePtr,
    dst_rw: DeviceMutPtr,
    src_sw: DevicePtr,
    dst_sw: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_router_pack_fp16_weights(
            src_rw.as_ptr(),
            dst_rw.as_mut_ptr(),
            src_sw.as_ptr(),
            dst_sw.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

/// Scratch bytes `moe_router_plan_shared_up` needs for a model shape (0: none), enough for every row
/// count (the one formula, owned by the kernel). Allocate it zeroed, one per stream that can run the
/// op concurrently on a card.
#[inline]
pub fn moe_router_scratch_bytes(
    num_experts: i32,
    hidden_size: i32,
    shared_inter: i32,
    top_k: i32,
) -> usize {
    unsafe { ffi::onecat_moe_router_scratch_bytes(num_experts, hidden_size, shared_inter, top_k) }
}

/// Bytes of the arrival counters the skinny W2 ops need for a model shape (0: none; the one formula,
/// owned by the kernels). Allocate them zeroed, one per stream that can run the ops concurrently on a
/// card.
#[inline]
pub fn moe_skinny_w2_counter_bytes(hidden_size: i32, inter_size: i32, top_k: i32) -> usize {
    unsafe { ffi::onecat_moe_skinny_w2_counter_bytes(hidden_size, inter_size, top_k) }
}

#[inline]
pub fn moe_router_plan_shared_up(
    desc: &OnecatMoeRouterPlanDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_plan_shared_up(desc, stream) })?;
    Ok(())
}

// ============================================================================
// MXFP4 QPN MoE & SqrtSoftplus Routers
// ============================================================================

#[inline]
pub fn moe_mxfp4_qpn_prepack(
    sess: &Session,
    desc: &OnecatMoeMxfp4PrepackDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_prepack(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_fp32(
    sess: &Session,
    desc: &OnecatMoeMxfp4ForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_forward_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_overlap_fp32(
    sess: &Session,
    desc: &OnecatMoeMxfp4ForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_forward_overlap_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_overlap_ar_fp32(
    sess: &Session,
    comm: &crate::Comm,
    desc: &OnecatMoeMxfp4ForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_mxfp4_qpn_forward_overlap_ar_fp32(sess.raw(), comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_sg4_planned_fp32(
    sess: &Session,
    desc: &OnecatMoeMxfp4ForwardDesc,
    pre_perm: DevicePtr,
    pre_gids: DevicePtr,
    pre_goff: DevicePtr,
    w2_part_out_fp32: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
            sess.raw(),
            desc,
            pre_perm.as_typed_ptr::<i32>(),
            pre_gids.as_typed_ptr::<i32>(),
            pre_goff.as_typed_ptr::<i32>(),
            w2_part_out_fp32.as_typed_mut_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_latent_forward(
    desc: &OnecatMoeMxfp4LatentDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_latent_forward(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_trellis_qpn_prepack(
    desc: &OnecatMoeTrellisPrepackDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_trellis_qpn_prepack(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_router_topk_sqrtsoftplus_fp32(
    desc: &OnecatMoeRouterSqrtSpDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_topk_sqrtsoftplus_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_router_gemv_topk_sqrtsoftplus_fp32(
    desc: &OnecatMoeRouterSqrtSpDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(desc, stream) })?;
    Ok(())
}

pub struct MoeMxfp4FusedSharedArgs<'a> {
    pub desc: &'a OnecatMoeMxfp4ForwardDesc,
    pub pre_perm: DevicePtr,
    pub pre_gids: DevicePtr,
    pub pre_goff: DevicePtr,
    pub shared_dn_codes: DevicePtr,
    pub shared_dn_scales: DevicePtr,
    pub shared_mid_fp16: DevicePtr,
    pub shared_block_n: i32,
    pub shared_block_k: i32,
    pub w2_part_out_fp32: DeviceMutPtr,
}

#[inline]
pub fn moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
    sess: &Session,
    args: &MoeMxfp4FusedSharedArgs<'_>,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
            sess.raw(),
            args.desc,
            args.pre_perm.as_typed_ptr::<i32>(),
            args.pre_gids.as_typed_ptr::<i32>(),
            args.pre_goff.as_typed_ptr::<i32>(),
            args.shared_dn_codes.as_ptr(),
            args.shared_dn_scales.as_typed_ptr::<f32>(),
            args.shared_mid_fp16.as_ptr(),
            args.shared_block_n,
            args.shared_block_k,
            args.w2_part_out_fp32.as_typed_mut_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

pub struct MoeV41SharedGuRouterArgs<'a> {
    pub router_desc: &'a OnecatMoeRouterSqrtSpDesc,
    pub shared_gu_codes: DevicePtr,
    pub shared_gu_scales: DevicePtr,
    pub shared_mid_fp16: DeviceMutPtr,
    pub ws_sh_part_fp32: DeviceMutPtr,
    pub ws_sh_bytes: usize,
    pub shared_inter: i32,
    pub block_n: i32,
    pub block_k: i32,
    pub swiglu_limit: f32,
    pub out_perm: DeviceMutPtr,
    pub out_gids: DeviceMutPtr,
    pub out_goff: DeviceMutPtr,
}

#[inline]
pub fn moe_v41_shared_gu_router_plan_m8(
    sess: &Session,
    args: &MoeV41SharedGuRouterArgs<'_>,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_shared_gu_router_plan_sqrtsp_m8(
            sess.raw(),
            args.router_desc,
            args.shared_gu_codes.as_ptr(),
            args.shared_gu_scales.as_typed_ptr::<f32>(),
            args.shared_mid_fp16.as_mut_ptr(),
            args.ws_sh_part_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_sh_bytes,
            args.shared_inter,
            args.block_n,
            args.block_k,
            args.swiglu_limit,
            args.out_perm.as_typed_mut_ptr::<i32>(),
            args.out_gids.as_typed_mut_ptr::<i32>(),
            args.out_goff.as_typed_mut_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_v41_shared_gu_router_tp8_plan_m8(
    sess: &Session,
    comm: &Comm,
    args: &MoeV41SharedGuRouterArgs<'_>,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
            sess.raw(),
            comm.raw(),
            args.router_desc,
            args.shared_gu_codes.as_ptr(),
            args.shared_gu_scales.as_typed_ptr::<f32>(),
            args.shared_mid_fp16.as_mut_ptr(),
            args.ws_sh_part_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_sh_bytes,
            args.shared_inter,
            args.block_n,
            args.block_k,
            args.swiglu_limit,
            args.out_perm.as_typed_mut_ptr::<i32>(),
            args.out_gids.as_typed_mut_ptr::<i32>(),
            args.out_goff.as_typed_mut_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
    desc: &OnecatMoeRouterSqrtSpDesc,
    out_perm: DeviceMutPtr,
    out_gids: DeviceMutPtr,
    out_goff: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
            desc,
            out_perm.as_typed_mut_ptr::<i32>(),
            out_gids.as_typed_mut_ptr::<i32>(),
            out_goff.as_typed_mut_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpngu_repack(
    desc: &OnecatMoeMxfp4QpnGuRepackDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpngu_repack(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_qpn8gu_repack(
    desc: &OnecatMoeFp8Qpn8GuRepackDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fp8_qpn8gu_repack(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_router_sigmoid_topk_plan_fp16(
    desc: &OnecatMoeRouterCoopPlanDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_sigmoid_topk_plan_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpngu_forward_f32(
    sess: &Session,
    desc: &OnecatMoeMxfp4QpnGuForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpngu_forward_f32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_qpn8gu_shared_atom_f32(
    sess: &Session,
    desc: &OnecatMoeFp8Qpn8GuSharedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fp8_qpn8gu_shared_atom_f32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_f32_to_f16_zero(
    moe_out_f32: DeviceMutPtr,
    out_f16: DeviceMutPtr,
    numel: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_f32_to_f16_zero(
            moe_out_f32.as_typed_mut_ptr::<f32>(),
            out_f16.as_mut_ptr(),
            numel,
            stream,
        )
    })?;
    Ok(())
}
