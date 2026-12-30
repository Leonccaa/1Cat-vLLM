// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for SM70 FP16, FP8, NVFP4, INT8-QPN8, and INT4-QPN4 GEMM/repack ops.

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_sys::ffi::{
    OnecatDequantNvfp4Desc, OnecatDequantWna16Desc, OnecatGemmFp8Desc, OnecatGemmFp16Desc,
    OnecatGemmFp16HeadBatchedDesc, OnecatGemmFp16HmmaDesc, OnecatGemmFp16M8PackedDesc,
    OnecatGemmFp16MultiDesc, OnecatGemmFp16RowsDesc, OnecatGemmFp16StackDesc,
    OnecatGemmFp16StridedBatchedDesc, OnecatGemmGgufDesc, OnecatGemmInt8Qpn8Desc,
    OnecatGemmNvfp4Desc, OnecatGemmWna16Desc, OnecatGgmlType, OnecatNvfp4DirectPushDesc,
    OnecatNvfp4QkvzBaDesc, OnecatNvfp4Qpn2ExDesc, OnecatNvfp4Qpn2Split4Desc, OnecatStatus,
    OnecatStream,
};
use onecat_sys::{Comm, Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use crate::lm_head::*;
pub use crate::tensor::*;
pub use onecat_sys::ffi::{
    OnecatDenseLinearExDesc, OnecatGemmBf16Desc, OnecatGemmFp8Qpn8StridedDpDesc, OnecatLoraBgmvDesc,
};

/// Typed parameter bundle for WNA16 QPN repacking.
#[derive(Debug, Copy, Clone)]
pub struct Wna16RepackArgs {
    pub src_qweight: DevicePtr,
    pub src_scales: DevicePtr,
    pub src_qzeros: DevicePtr,
    pub dst_qweight: DeviceMutPtr,
    pub dst_scales: DeviceMutPtr,
    pub dst_qzeros: DeviceMutPtr,
    pub n: i32,
    pub k: i32,
    pub bits: i32,
    pub group_size: i32,
    pub has_zero_point: bool,
    pub zeros_are_fp16: bool,
}

// ============================================================================
// Descriptor-Based GEMM & Quantization Repack / Dequant
// ============================================================================

#[inline]
pub fn gemm_fp16(sess: &Session, desc: &OnecatGemmFp16Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Has cuBLAS load the code that [`gemm_fp16`] needs, which it otherwise does in the middle of a pass:
/// there a rank that loads and one that spins in an exchange would wait for each other. For every rank,
/// before the first exchange.
pub fn load_gemm_code(sess: &Session, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_load_code(sess.raw(), stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_head_batched(
    sess: &Session,
    desc: &OnecatGemmFp16HeadBatchedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_head_batched(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_nvfp4(sess: &Session, desc: &OnecatGemmNvfp4Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_nvfp4(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Workspace FP16 weight-cache mode for [`gemm_nvfp4_cached`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Nvfp4CacheMode {
    Normal = 0,
    Write = 1,
    Reuse = 2,
}

#[inline]
pub fn gemm_nvfp4_cached(
    sess: &Session,
    desc: &OnecatGemmNvfp4Desc,
    mode: Nvfp4CacheMode,
    stream: OnecatStream,
) -> Result<usize> {
    let mut kept_bytes = 0usize;
    check(unsafe {
        ffi::onecat_gemm_nvfp4_cached(sess.raw(), desc, mode as i32, &mut kept_bytes, stream)
    })?;
    Ok(kept_bytes)
}

#[inline]
pub fn gemm_fp8(sess: &Session, desc: &OnecatGemmFp8Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp8(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp8_grouped2_sm70(
    sess: &Session,
    desc: &OnecatGemmFp8Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp8_grouped2_sm70(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_wna16(sess: &Session, desc: &OnecatGemmWna16Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_wna16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn repack_wna16_to_qpn(
    sess: &Session,
    args: &Wna16RepackArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_repack_wna16_to_qpn(
            sess.raw(),
            args.src_qweight.as_ptr(),
            args.src_scales.as_ptr(),
            args.src_qzeros.as_ptr(),
            args.dst_qweight.as_mut_ptr(),
            args.dst_scales.as_mut_ptr(),
            args.dst_qzeros.as_mut_ptr(),
            args.n,
            args.k,
            args.bits,
            args.group_size,
            args.has_zero_point,
            args.zeros_are_fp16,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn dequant_wna16_to_fp16(
    sess: &Session,
    desc: &OnecatDequantWna16Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_dequant_wna16_to_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gguf_quantize_q8_1(
    input_fp16: DevicePtr,
    out_q8_1: DeviceMutPtr,
    m: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_gguf_quantize_q8_1(input_fp16.as_ptr(), out_q8_1.as_mut_ptr(), m, k, stream)
    })?;
    Ok(())
}

#[inline]
pub fn gemm_gguf(sess: &Session, desc: &OnecatGemmGgufDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_gguf(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_bf16(sess: &Session, desc: &OnecatGemmBf16Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_bf16_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dense_linear_ex(
    sess: &Session,
    desc: &OnecatDenseLinearExDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_dense_linear_ex(sess.raw(), desc, stream) })?;
    Ok(())
}

pub struct DenseFp8Qpn8Chain2Args {
    pub a_fp16: DevicePtr,
    pub w1_codes: DevicePtr,
    pub w1_scales: DevicePtr,
    pub w2_codes: DevicePtr,
    pub w2_scales: DevicePtr,
    pub mid_fp16: DeviceMutPtr,
    pub out_fp16: DeviceMutPtr,
    pub ws_part_fp32: DeviceMutPtr,
    pub ws_bytes: usize,
    pub m: i32,
    pub k1: i32,
    pub n1: i32,
    pub n2: i32,
    pub block_n: i32,
    pub block_k: i32,
}

#[inline]
pub fn dense_fp8_qpn8_chain2_m8(
    sess: &Session,
    args: &DenseFp8Qpn8Chain2Args,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dense_fp8_qpn8_chain2_m8(
            sess.raw(),
            args.a_fp16.as_ptr(),
            args.w1_codes.as_ptr(),
            args.w1_scales.as_typed_ptr::<f32>(),
            args.w2_codes.as_ptr(),
            args.w2_scales.as_typed_ptr::<f32>(),
            args.mid_fp16.as_mut_ptr(),
            args.out_fp16.as_mut_ptr(),
            args.ws_part_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_bytes,
            args.m,
            args.k1,
            args.n1,
            args.n2,
            args.block_n,
            args.block_k,
            stream,
        )
    })?;
    Ok(())
}

pub struct DenseFp8Qpn8QkvChainArgs {
    pub x_fp16: DevicePtr,
    pub wqa_codes: DevicePtr,
    pub wqa_scales: DevicePtr,
    pub wkv_codes: DevicePtr,
    pub wkv_scales: DevicePtr,
    pub q_norm_w_fp16: DevicePtr,
    pub wqb_codes: DevicePtr,
    pub wqb_scales: DevicePtr,
    pub idx_codes: DevicePtr,
    pub idx_scales: DevicePtr,
    pub q_lat_fp16: DeviceMutPtr,
    pub kv_lat_fp16: DeviceMutPtr,
    pub q_out_fp16: DeviceMutPtr,
    pub idx_out_fp16: DeviceMutPtr,
    pub ws_part_fp32: DeviceMutPtr,
    pub ws_bytes: usize,
    pub m: i32,
    pub block_n: i32,
    pub block_k: i32,
    pub norm_eps: f32,
}

#[inline]
pub fn dense_fp8_qpn8_qkv_chain_m8(
    sess: &Session,
    args: &DenseFp8Qpn8QkvChainArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dense_fp8_qpn8_qkv_chain_m8(
            sess.raw(),
            args.x_fp16.as_ptr(),
            args.wqa_codes.as_ptr(),
            args.wqa_scales.as_typed_ptr::<f32>(),
            args.wkv_codes.as_ptr(),
            args.wkv_scales.as_typed_ptr::<f32>(),
            args.q_norm_w_fp16.as_ptr(),
            args.wqb_codes.as_ptr(),
            args.wqb_scales.as_typed_ptr::<f32>(),
            args.idx_codes.as_ptr(),
            args.idx_scales.as_typed_ptr::<f32>(),
            args.q_lat_fp16.as_mut_ptr(),
            args.kv_lat_fp16.as_mut_ptr(),
            args.q_out_fp16.as_mut_ptr(),
            args.idx_out_fp16.as_mut_ptr(),
            args.ws_part_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_bytes,
            args.m,
            args.block_n,
            args.block_k,
            args.norm_eps,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn dense_fp8_qpn8_qkv_chain_tp8_m8(
    sess: &Session,
    comm: &Comm,
    args: &DenseFp8Qpn8QkvChainArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
            sess.raw(),
            comm.raw(),
            args.x_fp16.as_ptr(),
            args.wqa_codes.as_ptr(),
            args.wqa_scales.as_typed_ptr::<f32>(),
            args.wkv_codes.as_ptr(),
            args.wkv_scales.as_typed_ptr::<f32>(),
            args.q_norm_w_fp16.as_ptr(),
            args.wqb_codes.as_ptr(),
            args.wqb_scales.as_typed_ptr::<f32>(),
            args.idx_codes.as_ptr(),
            args.idx_scales.as_typed_ptr::<f32>(),
            args.q_lat_fp16.as_mut_ptr(),
            args.kv_lat_fp16.as_mut_ptr(),
            args.q_out_fp16.as_mut_ptr(),
            args.idx_out_fp16.as_mut_ptr(),
            args.ws_part_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_bytes,
            args.m,
            args.block_n,
            args.block_k,
            args.norm_eps,
            stream,
        )
    })?;
    Ok(())
}

pub struct DenseFp8Qpn8Tp8ShardedAgArgs {
    pub a_fp16: DevicePtr,
    pub w_codes: DevicePtr,
    pub w_scales: DevicePtr,
    pub out_fp16: DeviceMutPtr,
    pub ws_part_fp32: DeviceMutPtr,
    pub ws_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub block_n: i32,
    pub block_k: i32,
}

#[inline]
pub fn dense_fp8_qpn8_tp8_sharded_ag_m8(
    sess: &Session,
    comm: &Comm,
    args: &DenseFp8Qpn8Tp8ShardedAgArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dense_fp8_qpn8_sharded_ag_m8(
            sess.raw(),
            comm.raw(),
            args.a_fp16.as_ptr(),
            args.w_codes.as_ptr(),
            args.w_scales.as_typed_ptr::<f32>(),
            args.out_fp16.as_mut_ptr(),
            args.ws_part_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_bytes,
            args.m,
            args.n,
            args.k,
            args.block_n,
            args.block_k,
            stream,
        )
    })?;
    Ok(())
}

pub struct DenseFp16CompressorTp8Args {
    pub x_fp16: DevicePtr,
    pub wkv_fp16: DevicePtr,
    pub wgate_fp16: DevicePtr,
    pub out_kv_fp32: DeviceMutPtr,
    pub out_score_fp32: DeviceMutPtr,
    pub ws_part_fp32: DeviceMutPtr,
    pub ws_bytes: usize,
    pub m: i32,
}

#[inline]
pub fn dense_fp16_compressor_tp8_m8(
    sess: &Session,
    comm: &Comm,
    args: &DenseFp16CompressorTp8Args,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dense_fp16_compressor_sharded_m8(
            sess.raw(),
            comm.raw(),
            args.x_fp16.as_ptr(),
            args.wkv_fp16.as_ptr(),
            args.wgate_fp16.as_ptr(),
            args.out_kv_fp32.as_typed_mut_ptr::<f32>(),
            args.out_score_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_part_fp32.as_typed_mut_ptr::<f32>(),
            args.ws_bytes,
            args.m,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn dense_linear_ex_rmsnorm(
    sess: &Session,
    desc: &OnecatDenseLinearExDesc,
    norm_weight_fp16: DevicePtr,
    norm_eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dense_linear_ex_rmsnorm(
            sess.raw(),
            desc,
            norm_weight_fp16.as_ptr(),
            norm_eps,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn dequant_gguf_to_fp16(
    weight: DevicePtr,
    out_fp16: DeviceMutPtr,
    n: i32,
    k: i32,
    ggml_type: OnecatGgmlType,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dequant_gguf_to_fp16(
            weight.as_ptr(),
            out_fp16.as_mut_ptr(),
            n,
            k,
            ggml_type,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn repack_nvfp4_to_qpn2(
    sess: &Session,
    raw_codes: DevicePtr,
    raw_scales: DevicePtr,
    out_qpn2_codes: DeviceMutPtr,
    out_qpn2_scales: DeviceMutPtr,
    shape: (i32, i32),
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_repack_nvfp4_to_qpn2(
            sess.raw(),
            raw_codes.as_ptr(),
            raw_scales.as_ptr(),
            out_qpn2_codes.as_mut_ptr(),
            out_qpn2_scales.as_mut_ptr(),
            shape.0,
            shape.1,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn dequant_nvfp4_to_fp16(
    sess: &Session,
    desc: &OnecatDequantNvfp4Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_dequant_nvfp4_to_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Specialized SM70 FP16 / NVFP4 / INT8-QPN8 / INT4-QPN4 GEMMs & Packers
// ============================================================================

#[inline]
pub fn nvfp4_gemm_qpn2_ex(
    sess: &Session,
    desc: &OnecatNvfp4Qpn2ExDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qpn2_ex(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_direct_push(
    sess: &Session,
    desc: &OnecatNvfp4DirectPushDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_direct_push(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_qkvz_ba_m8(
    sess: &Session,
    desc: &OnecatNvfp4QkvzBaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qkvz_ba_m8(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_qpn2_split4(
    sess: &Session,
    desc: &OnecatNvfp4Qpn2Split4Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qpn2_split4(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_hmma_sm70(
    sess: &Session,
    desc: &OnecatGemmFp16HmmaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_hmma_sm70(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_multi5_sm70(desc: &OnecatGemmFp16MultiDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_multi5_sm70(desc, stream) })?;
    Ok(())
}

/// Up to five FP16 weights that read the same input, in one launch, for the 17 to 256 rows of a
/// pass that checks drafts. Returns `false`, having done nothing, for a shape or a backend it is
/// not made for.
#[inline]
pub fn gemm_fp16_stack(desc: &OnecatGemmFp16StackDesc, stream: OnecatStream) -> Result<bool> {
    let status = unsafe { ffi::onecat_gemm_fp16_stack(desc, stream) };
    if status == OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(status)?;
    Ok(true)
}

#[inline]
pub fn fp16_pack_m8_concat(
    srcs: &[DevicePtr],
    n_list: &[i32],
    dst_packed: DeviceMutPtr,
    k: i32,
    tile: i32,
    stream: OnecatStream,
) -> Result<()> {
    if srcs.len() != n_list.len() {
        bail!(
            "fp16_pack_m8_concat slice length mismatch: srcs={}, n_list={}",
            srcs.len(),
            n_list.len()
        );
    }
    check(unsafe {
        ffi::onecat_fp16_pack_m8_concat(
            srcs.as_ptr() as *const *const c_void,
            n_list.as_ptr(),
            n_list.len() as i32,
            dst_packed.as_mut_ptr(),
            k,
            tile,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_m8_packed(desc: &OnecatGemmFp16M8PackedDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_m8_packed(desc, stream) })?;
    Ok(())
}

/// Whether the loaded backend has the kernel of [`gemm_fp16_rows`] (written for SM70). A product of no
/// rows is done at once where it is there; the other backends refuse whatever they are asked.
pub fn has_gemm_fp16_rows() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| {
        let nothing = OnecatGemmFp16RowsDesc::default();
        let status = unsafe { ffi::onecat_gemm_fp16_rows(&nothing, OnecatStream::null()) };
        status == OnecatStatus::ONECAT_OK
    })
}

/// Exact FP16 GEMM for 1 to 32 tokens over row-major weights (no packed copy).
#[inline]
pub fn gemm_fp16_rows(desc: &OnecatGemmFp16RowsDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_rows(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_m8_packed_split(
    desc: &OnecatGemmFp16M8PackedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_m8_packed_split(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn int8_qpn8_quant_pack_fp16(
    srcs: &[DevicePtr],
    n_list: &[i32],
    dst_codes: DeviceMutPtr,
    dst_scales_f16: DeviceMutPtr,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    if srcs.len() != n_list.len() {
        bail!(
            "int8_qpn8_quant_pack_fp16 slice length mismatch: srcs={}, n_list={}",
            srcs.len(),
            n_list.len()
        );
    }
    check(unsafe {
        ffi::onecat_int8_qpn8_quant_pack_fp16(
            srcs.as_ptr() as *const *const c_void,
            n_list.as_ptr(),
            n_list.len() as i32,
            dst_codes.as_mut_ptr(),
            dst_scales_f16.as_mut_ptr(),
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn gemm_int8_qpn8_sm70(desc: &OnecatGemmInt8Qpn8Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_int8_qpn8_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_int4_qpn4_sm70(desc: &OnecatGemmInt8Qpn8Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_int4_qpn4_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn int4_qpn4_quant_pack_fp16(
    src_fp16: DevicePtr,
    dst_codes: DeviceMutPtr,
    dst_scales_f16: DeviceMutPtr,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_int4_qpn4_quant_pack_fp16(
            src_fp16.as_ptr(),
            dst_codes.as_mut_ptr(),
            dst_scales_f16.as_mut_ptr(),
            n,
            k,
            stream,
        )
    })?;
    Ok(())
}

/// Apply dynamic multi-tenant FP16 LoRA adapters in-place (`output += scale * (x @ A^T) @ B^T`).
#[inline]
pub fn lora_bgmv_add_fp16(desc: &OnecatLoraBgmvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_lora_bgmv_add_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_strided_batched(
    sess: &Session,
    desc: &OnecatGemmFp16StridedBatchedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_strided_batched(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp8_qpn8_strided_dp(
    comm: &Comm,
    desc: &OnecatGemmFp8Qpn8StridedDpDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp8_qpn8_strided_dp(comm.raw(), desc, stream) })?;
    Ok(())
}
