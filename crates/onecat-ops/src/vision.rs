// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe Rust wrappers for L2 Pure-SM70 Vision Tower kernels.
//
// Exposes typed descriptor and `DevicePtr` / `DeviceMutPtr` entrypoints for all
// `onecat_vision_*` C ABI operations so `crates/onecat-vision/` runs end-to-end ViTs
// with zero `unsafe`.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatStream, OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc,
};
use onecat_sys::{check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

/// Converts packed uint8 RGB patch pixels into FP16 normalized patch vectors.
#[inline]
pub fn normalize_patchify_fp16(
    desc: &OnecatVisionPatchifyDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_vision_normalize_patchify_fp16(desc, stream) })?;
    Ok(())
}

/// Exact FP32-accumulated LayerNorm on FP16 tokens with optional fused residual add and bias.
#[inline]
pub fn layernorm_fp16(desc: &OnecatVisionLayerNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_layernorm_fp16(desc, stream) })?;
    Ok(())
}

/// Fast exact tanh-approx GELU activation on `[numel]` FP16 (supports in-place & out-of-place).
#[inline]
pub fn gelu_fp16(
    input: DevicePtr,
    output: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_gelu_fp16(input.as_ptr(), output.as_mut_ptr(), numel, stream)
    })?;
    Ok(())
}

/// Applies 2D Rotary Position Embedding in-place to `q_inout` and optional `k_inout`.
#[inline]
pub fn rope_2d_fp16(desc: &OnecatVisionRope2dDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_rope_2d_fp16(desc, stream) })?;
    Ok(())
}

/// Variable-length multi-image Flash-style Vision Self-Attention (bidirectional, FP32 softmax).
#[inline]
pub fn varlen_sdpa_fp16(desc: &OnecatVisionSdpaDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_varlen_sdpa_fp16(desc, stream) })?;
    Ok(())
}

/// `varlen_sdpa_fp16` for query rows `[first_row, first_row + num_rows)` only: `q` and `output`
/// hold those rows, everything else in `desc` describes the whole batch. Same bits per row.
#[inline]
pub fn varlen_sdpa_rows_fp16(
    desc: &OnecatVisionSdpaDesc,
    first_row: i32,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_vision_varlen_sdpa_rows_fp16(desc, first_row, num_rows, stream) })?;
    Ok(())
}

/// Smallest `total_tokens` for which the tensor-core kernel is faster than the FP32 kernel on both
/// architectures: measured with one image of 1, 2, 4, 8, 16 and 32 patches (16 heads), the FP32
/// kernel is faster up to 16 patches on a Tesla V100 and up to 4 on a Quadro RTX 8000, the tensor-core
/// kernel from 32 patches on both (test_vision_attn_tc).
pub const VARLEN_SDPA_TC_MIN_TOKENS: i32 = 32;

/// Variable-length multi-image vision self-attention for the vision towers. head_dim 64 runs on tensor
/// cores (the Volta HMMA.884 kernel of lib1cat_sm70.so or the Turing m16n8k8 kernel of lib1cat_sm75.so;
/// FP32 accumulation, FP16 probabilities into the PV product) from [`VARLEN_SDPA_TC_MIN_TOKENS`]
/// tokens on; every other shape runs the FP32 kernel of [`varlen_sdpa_fp16`]. On Ampere
/// (lib1cat_sm86.so) the tensor-core entry itself runs the FP32 kernel. In lib1cat_sm70.so the
/// tensor-core entry takes the Volta flash kernel of [`varlen_sdpa_fp16`] (same precision) for the
/// image sizes at which that one is faster; that depends on the device and is decided there. The
/// towers do not choose.
#[inline]
pub fn varlen_sdpa(desc: &OnecatVisionSdpaDesc, stream: OnecatStream) -> Result<()> {
    if desc.head_dim == 64 && desc.total_tokens >= VARLEN_SDPA_TC_MIN_TOKENS {
        check(unsafe { ffi::onecat_vision_varlen_sdpa_tc_fp16(desc, stream) })?;
        Ok(())
    } else {
        varlen_sdpa_fp16(desc, stream)
    }
}

/// Spatial patch merger (`[num_patches, hidden_size]` -> `[num_patches/(m*m), m*m*hidden_size]`).
#[inline]
pub fn spatial_merge_fp16(desc: &OnecatVisionSpatialMergeDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_spatial_merge_fp16(desc, stream) })?;
    Ok(())
}

/// Scatters projected vision embeddings `[num_vision_tokens, hidden_size]` FP16 into
/// `text_embeds_inout` `[num_text_tokens, hidden_size]` FP16 at `vision_positions`.
#[inline]
pub fn scatter_embed_fp16(
    vision_embeds: DevicePtr,
    vision_positions: DevicePtr,
    text_embeds_inout: DeviceMutPtr,
    num_vision_tokens: i32,
    num_text_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_scatter_embed_fp16(
            vision_embeds.as_ptr(),
            vision_positions.as_typed_ptr::<i32>(),
            text_embeds_inout.as_mut_ptr(),
            num_vision_tokens,
            num_text_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

/// Fused LayerScale + residual add: `residual_inout[t, d] += gamma[d] * x[t, d]` (FP32 acc).
#[inline]
pub fn layerscale_add_fp16(
    residual_inout: DeviceMutPtr,
    x: DevicePtr,
    gamma: DevicePtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_layerscale_add_fp16(
            residual_inout.as_mut_ptr(),
            x.as_ptr(),
            gamma.as_ptr(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

/// Muse-Glimmer vision: LayerNorm / RMSNorm of FP32 rows with an optional FP32 residual add.
#[inline]
pub fn mgv_norm_f32(desc: &onecat_sys::ffi::OnecatMgvNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_mgv_norm_f32(desc, stream) })?;
    Ok(())
}

/// Muse-Glimmer vision: bilinear position embedding added to FP32 rows.
#[inline]
pub fn mgv_pos_embed_add(
    hidden_f32: DeviceMutPtr,
    table_f16: DevicePtr,
    idx4: DevicePtr,
    w4: DevicePtr,
    rows: i32,
    hidden: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_mgv_pos_embed_add(
            hidden_f32.as_mut_ptr(),
            table_f16.as_ptr(),
            idx4.as_typed_ptr::<i32>(),
            w4.as_typed_ptr::<f32>(),
            rows,
            hidden,
            stream,
        )
    })?;
    Ok(())
}

/// Exact erf GELU on FP16.
#[inline]
pub fn mgv_gelu_erf_fp16(
    input: DevicePtr,
    output: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_mgv_gelu_erf_fp16(input.as_ptr(), output.as_mut_ptr(), numel, stream)
    })?;
    Ok(())
}

/// Muse-Glimmer vision: 2x2 merge by source-row list, `out[m, d * group + k]`.
#[inline]
pub fn mgv_pixel_shuffle(
    input: DevicePtr,
    src_rows: DevicePtr,
    output: DeviceMutPtr,
    merged: i32,
    hidden: i32,
    group: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_mgv_pixel_shuffle(
            input.as_ptr(),
            src_rows.as_typed_ptr::<i32>(),
            output.as_mut_ptr(),
            merged,
            hidden,
            group,
            stream,
        )
    })?;
    Ok(())
}

/// GPU Conv1d (`k=3, stride=2, pad=1`) im2col: `input[t_in, channels]` -> `output[t_out, 3*channels]` FP16.
#[inline]
pub fn conv1d_im2col_s2_fp16(
    input: DevicePtr,
    output: DeviceMutPtr,
    t_in: i32,
    t_out: i32,
    channels: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_conv1d_im2col_s2_fp16(
            input.as_ptr(),
            output.as_mut_ptr(),
            t_in,
            t_out,
            channels,
            stream,
        )
    })?;
    Ok(())
}

/// Arguments for single-query multi-head FP16 decode attention (`head_dim <= 128`).
pub struct AttnDecodeArgs {
    pub q: DevicePtr,
    pub k: DevicePtr,
    pub v: DevicePtr,
    pub output: DeviceMutPtr,
    pub seq_kv: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub softmax_scale: f32,
}

/// Single-query multi-head FP16 decode attention with exact FP32 online softmax (`head_dim <= 128`).
#[inline]
pub fn attn_decode_fp16(args: &AttnDecodeArgs, stream: OnecatStream) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_attn_decode_fp16(
            args.q.as_ptr(),
            args.k.as_ptr(),
            args.v.as_ptr(),
            args.output.as_mut_ptr(),
            args.seq_kv,
            args.num_heads,
            args.head_dim,
            args.softmax_scale,
            stream,
        )
    })?;
    Ok(())
}
