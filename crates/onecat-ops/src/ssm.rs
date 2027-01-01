// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for GDN delta-rule and sconv/residual-blend ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatAttnResStackDesc, OnecatGdnSplitDesc, OnecatGdnStepDesc, OnecatGdnVerify3In1Desc,
    OnecatGdpStepDesc, OnecatKdaChunkDesc, OnecatKdaRecurrentDesc, OnecatLoopControllerDesc,
    OnecatSconvDynamicDesc, OnecatSconvResidualDesc, OnecatSconvStepDesc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn gdn_forward(sess: &Session, desc: &OnecatGdnStepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_forward_vk(
    sess: &Session,
    desc: &OnecatGdnStepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_forward_vk(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_split_qkvz_ba(desc: &OnecatGdnSplitDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_split_qkvz_ba(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_verify_fused_3in1(
    sess: &Session,
    desc: &OnecatGdnVerify3In1Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_verify_fused_3in1(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ssm_gdn_sigmoid_gate_fp16(
    out_inout: DeviceMutPtr,
    z: DevicePtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ssm_gdn_sigmoid_gate_fp16(out_inout.as_mut_ptr(), z.as_ptr(), numel, stream)
    })?;
    Ok(())
}

#[inline]
pub fn sconv_forward(
    sess: &Session,
    desc: &OnecatSconvStepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Bytes of one state slot of `OnecatSconvStepDesc::replay_inputs`: the inputs of up to
/// `capacity` verify tokens over `channels` channels, which the next verify step replays.
#[inline]
pub fn sconv_replay_slot_bytes(channels: i32, capacity: i32) -> usize {
    unsafe { ffi::onecat_sconv_replay_slot_bytes(channels, capacity) }
}

#[inline]
pub fn attn_res_blend_fp16(
    prev: DevicePtr,
    cur: DevicePtr,
    alpha: DevicePtr,
    out: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_res_blend_fp16(
            prev.as_ptr(),
            cur.as_ptr(),
            alpha.as_ptr(),
            out.as_mut_ptr(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn sconv_residual_forward(
    sess: &Session,
    desc: &OnecatSconvResidualDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_residual_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn sconv_residual_verify(
    sess: &Session,
    desc: &OnecatSconvResidualDesc,
    out_state_slots: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_sconv_residual_verify(
            sess.raw(),
            desc,
            out_state_slots.as_typed_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn sconv_dynamic_forward(
    sess: &Session,
    desc: &OnecatSconvDynamicDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_dynamic_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn sconv_dynamic_verify(
    sess: &Session,
    desc: &OnecatSconvDynamicDesc,
    out_state_slots: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_sconv_dynamic_verify(
            sess.raw(),
            desc,
            out_state_slots.as_typed_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_res_stack_mix(desc: &OnecatAttnResStackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_res_stack_mix(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_controller_pair_norm(
    desc: &OnecatLoopControllerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_loop_controller_pair_norm(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_controller_blend_norm(
    desc: &OnecatLoopControllerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_loop_controller_blend_norm(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdp_forward(sess: &Session, desc: &OnecatGdpStepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdp_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

/// The delta rule token by token. With `desc.replay_inputs` set it is a verify step: it replays the
/// accepted tokens of the previous verify into the state first and leaves its own tokens recorded
/// instead of applied (see `ops_ssm.h`).
#[inline]
pub fn kda_recurrent_forward(desc: &OnecatKdaRecurrentDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_kda_recurrent_forward(desc, stream) })?;
    Ok(())
}

/// Bytes of one state slot of `OnecatKdaRecurrentDesc::replay_inputs` for `num_heads` heads and up
/// to `capacity` verify tokens.
#[inline]
pub fn kda_replay_slot_bytes(num_heads: i32, capacity: i32) -> usize {
    unsafe { ffi::onecat_kda_replay_slot_bytes(num_heads, capacity) }
}

/// Tokens of one chunk of the chunked KDA prefill (the kernel's chunk length). The chunk kernel
/// computes the full chunks of every sequence of a step that has enough of them (`kda_chunk_count`);
/// the tokens behind them, and every token of a shorter sequence, are the recurrent kernel's
/// (`OnecatKdaRecurrentDesc::chunk_tokens`).
pub const KDA_CHUNK_TOKENS: i32 = ffi::ONECAT_KDA_CHUNK_TOKENS;

/// Whether the loaded library has the chunked KDA prefill (sm70 and sm75 do, sm80 and sm86 have no
/// kernel for it yet). Without it every token is the recurrent kernel's.
#[inline]
pub fn kda_chunk_prefill_available() -> bool {
    unsafe { ffi::onecat_kda_chunk_prefill_available() == 1 }
}

/// What the chunk kernel takes of a step: the sequences with enough full chunks and the full
/// chunks of those sequences in total (`OnecatKdaChunkDesc::num_chunk_seqs` and `num_chunks`).
/// The default is a step it takes nothing of.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KdaChunkCount {
    pub seqs: i32,
    pub chunks: i32,
}

impl KdaChunkCount {
    /// Tokens of a step of `num_tokens` tokens that are not in those chunks: the recurrent
    /// kernel's.
    pub fn rest_tokens(self, num_tokens: i32) -> i64 {
        i64::from(num_tokens) - i64::from(self.chunks) * i64::from(KDA_CHUNK_TOKENS)
    }
}

/// Counts what the chunk kernel takes of a step from the host copy of its token offsets
/// (`query_start_loc`, the first `num_seqs + 1` entries; a step without sequences needs none).
/// The library applies its own rule, so the caller launches the chunk kernel exactly where it has
/// a chunk to compute, with grids of that size, and the recurrent kernel exactly where a token is
/// left for it.
///
/// When the count returns 0 chunks, launch the recurrent kernel with `chunk_tokens` = 0. With
/// `KDA_CHUNK_TOKENS` it would skip full chunks that nobody computed.
pub fn kda_chunk_count(query_start_loc: &[i32], num_seqs: i32) -> Result<KdaChunkCount> {
    // The library reads an entry behind every sequence and none without one; a negative count is
    // the library's to refuse.
    let needed = if num_seqs > 0 {
        num_seqs as usize + 1
    } else {
        0
    };
    if query_start_loc.len() < needed {
        anyhow::bail!(
            "kda_chunk_count: {num_seqs} sequences need {needed} offsets, got {}",
            query_start_loc.len()
        );
    }
    let mut count = KdaChunkCount::default();
    check(unsafe {
        ffi::onecat_kda_chunk_count(
            query_start_loc.as_ptr(),
            num_seqs,
            &mut count.seqs,
            &mut count.chunks,
        )
    })?;
    Ok(count)
}

/// Chunked KDA prefill: the maths and the state update of `kda_recurrent_forward` for the full
/// chunks of 64 tokens of every sequence `kda_chunk_count` counts, on the tensor cores.
/// `desc.num_chunk_seqs` and `desc.num_chunks` must not be below that count, `desc.workspace` must
/// hold `kda_chunk_workspace_bytes`, the gate floor must be at least -5.4 and the library must have
/// the kernel (`kda_chunk_prefill_available`); otherwise the call fails (there is no fallback to
/// the recurrent kernel).
#[inline]
pub fn kda_chunk_prefill_forward(desc: &OnecatKdaChunkDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_kda_chunk_prefill_forward(desc, stream) })?;
    Ok(())
}

/// Workspace bytes `kda_chunk_prefill_forward` needs for `num_tokens` tokens (over all sequences)
/// in windows of `window_chunks` chunks (`desc.window_chunks`): the kernel works through a call
/// window by window, so the size stops growing where the call is longer than the window. The
/// window changes no bit of the result. 0 where a sequence of `num_tokens` tokens is too short for
/// the kernel to take it.
#[inline]
pub fn kda_chunk_workspace_bytes(num_tokens: i32, num_heads: i32, window_chunks: i32) -> usize {
    unsafe { ffi::onecat_kda_chunk_workspace_bytes(num_tokens, num_heads, window_chunks) }
}

/// The largest window, in chunks, a workspace of `workspace_bytes` holds; 0 when it holds no chunk.
#[inline]
pub fn kda_chunk_window_chunks(workspace_bytes: usize, num_heads: i32) -> i32 {
    unsafe { ffi::onecat_kda_chunk_window_chunks(workspace_bytes, num_heads) }
}

#[inline]
pub fn kda_gated_rmsnorm(
    x_fp32: DevicePtr,
    gate: DevicePtr,
    weight: DevicePtr,
    out: DeviceMutPtr,
    num_rows: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_kda_gated_rmsnorm(
            x_fp32.as_ptr(),
            gate.as_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            num_rows,
            eps,
            stream,
        )
    })?;
    Ok(())
}
