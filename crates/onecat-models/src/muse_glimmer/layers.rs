// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Muse-Glimmer 1.5 52-layer forward backbone (safe Rust, zero `unsafe`).
//
// Implements exact upstream math:
//   - Weightless RMSNorm on target embeddings (`embed_tokens` stays raw for DFlash-2), then the
//     picture features over the `<|patch|>` rows when vision is on
//   - 4-Norm Gemma2-style sandwich (`1 + w`; pre `rms_norm_eps=1e-5`, post `post_norm_eps=1e-8`)
//   - Standard final RMSNorm (`w`, no `+1` offset, `eps=1e-5`)
//   - 4-way fused `[q, gate, k, v]` via `DenseLinearExCall` (preserving per-proj `weight_scale_2`)
//   - Weightless QK-Norm (`d_ones_d`) + `qk_scale_factor / sqrt(head_dim)` exact FP32 pre-scale
//   - iRoPE 3:1: SWA layers (`rotary_dim=128, sliding_window=2048`), full layers (NoPE `rotary_dim=0`)
//   - Gated PagedAttention (`sigmoid(gate) * attn_out`), `o_proj`/`down_proj` DirectPush + 1-stage AR
//   - DFlash-2 post-layer residual taps after `residual += post_ffn_ln(mlp_out)`

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatCommSandwichNormDesc,
    OnecatDtype, OnecatRmsNormDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::dense_ops::{
    DenseLinearExCall, supports_k16_activation, try_forward_dense_linear_ex,
};
use crate::blocks::dflash2::DFlash2Shared;
use crate::blocks::lora::{LayerLora, LoraPool};
use crate::blocks::{LayerCancelPacer, PagedKvArena, StepCancelContext, require_comm};
use onecat_weights::LinearWeight;
use onecat_weights::lora::PeftLoraTarget as Target;

use super::attention::{StepShape, write_kv_and_attend};
use super::two_part::{StagedParts, run_layers_in_two_parts};
use super::types::{MuseGlimmerLayerWeights, MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_backbone(
    sess: &Session,
    comm: Option<&Comm>,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    swa_kv: Option<&PagedKvArena>,
    df_shared: Option<&DFlash2Shared>,
    df_aux_taps: Option<&[DeviceBuffer]>,
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    max_kv_len: i32,
    max_blocks_per_seq: i32,
    ptrs: &StepPtrs,
    cancel: Option<StepCancelContext<'_>>,
    stream: OnecatStream,
    vision: Option<&mut super::vision::MuseGlimmerVisionState>,
    two_part: Option<&StagedParts>,
    lora: Option<&LoraPool>,
) -> Result<bool> {
    if num_tokens <= 0 || num_seqs <= 0 {
        return Ok(true);
    }
    let h = sh.hidden_size;
    let q_dim = sh.local_q_heads * sh.head_dim;
    let kv_dim = sh.local_kv_heads * sh.head_dim;
    let pre_eps = sh.meta.rms_norm_eps;
    let post_eps = sh.meta.post_norm_eps;
    let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
    let ws_bytes = sc.d_workspace.len();
    // Decided once a pass: both kinds of sandwich norm cannot share one residual.
    let split_rows = splits_rows(
        sh.tp_size,
        comm.is_some_and(Comm::has_nvlink_p2p),
        num_tokens as usize,
        h as usize,
        df_aux_taps
            .unwrap_or_default()
            .iter()
            .map(DeviceBuffer::len)
            .fold(sc.d_residual.len(), usize::min),
    );
    let dp = if sh.use_direct_push && sh.tp_size > 1 && !split_rows {
        comm.and_then(DirectPushMailbox::query)
    } else {
        None
    };
    let mut pacer = LayerCancelPacer::new(cancel, num_tokens);
    if pacer.before_layer(0)? {
        return Ok(false);
    }
    // The cos/sin rows of this pass, once for all layers.
    let rope = sh
        .rope
        .fill_step(ptrs.positions, num_tokens, &sc.d_rope_rows, stream)?;
    let ptrs = &StepPtrs {
        positions: rope.positions,
        cos_sin_rows: rope.cos_sin_cache,
        ..*ptrs
    };

    // 1. Raw embedding lookup -> weightless RMSNorm (`embed_norm`) -> layer 0 `input_layernorm`.
    ops_tensor::embedding_lookup_fp16(
        ptrs.token_ids,
        sh.embed_tokens,
        DeviceMutPtr::from_buf(&sc.d_residual),
        num_tokens,
        h,
        sh.vocab_size,
        stream,
    )?;
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_residual),
        sh.d_ones_h.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_residual),
        num_tokens,
        h,
        pre_eps,
        false,
        stream,
    )?;
    // Pictures: projected (and RMS-normed) features replace the normed `<|patch|>` embeddings.
    if let Some(vis) = vision {
        vis.encode_and_scatter(
            sess,
            comm,
            DeviceMutPtr::from_buf(&sc.d_residual),
            num_tokens,
            stream,
        )?;
    }
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_residual),
        sh.layers[0].input_layernorm.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_hidden),
        num_tokens,
        h,
        pre_eps,
        true,
        stream,
    )?;

    if let (Some(staged), Some(comm)) = (two_part, comm) {
        return run_layers_in_two_parts(
            sess,
            comm,
            sh,
            sc,
            swa_kv,
            df_shared.zip(df_aux_taps),
            ptrs,
            staged,
            max_blocks_per_seq,
            &mut pacer,
            stream,
        );
    }

    let num_layers = sh.layers.len();
    let in_k16_range = (9..=40).contains(&num_tokens) && !split_rows;
    let mut hidden_k16_valid = false;
    for (i, l) in sh.layers.iter().enumerate() {
        if i > 0 && pacer.before_layer(i)? {
            return Ok(false);
        }

        let lora = lora.map_or_else(LayerLora::default, |pool| pool.layer(i));

        // 2a. Q / Gate / K / V projection (4-way fused EX on M <= 512, exact fallback otherwise).
        project_qkvg(
            sess,
            l,
            sc,
            hidden_k16_valid,
            num_tokens,
            q_dim,
            kv_dim,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        lora.qkv(
            sess,
            &sc.d_hidden,
            &sc.d_q,
            &sc.d_gate,
            &sc.d_k,
            &sc.d_v,
            stream,
        )?;

        // 2b, 2c. QK-Norm, RoPE and KV write, then the gated PagedAttention.
        write_kv_and_attend(
            sess,
            sh,
            sc,
            swa_kv,
            i,
            ptrs,
            StepShape {
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
            },
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 2d. `o_proj` (DirectPush when eligible) -> post-attn norm (1e-8) -> res add -> pre-FFN norm.
        let did_attn_dp = forward_row_parallel_dp(
            sess,
            dp.as_ref().filter(|_| !lora.has(Target::OProj)),
            &l.o_proj,
            DevicePtr::from_buf(&sc.d_attn_out),
            DevicePtr::null(),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            h,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        lora.apply(sess, Target::OProj, &sc.d_attn_out, &sc.d_hidden, stream)?;
        let want_mlp_k16 = in_k16_range && supports_k16_activation(&l.mlp_gate_up_proj);
        let mlp_in_k16_valid = ar_sandwich_norm(
            comm,
            sh.tp_size,
            sc,
            l.post_attention_layernorm,
            l.pre_feedforward_layernorm,
            post_eps,
            pre_eps,
            true,
            num_tokens,
            h,
            did_attn_dp,
            want_mlp_k16,
            split_rows,
            stream,
        )?;

        // 2e. SwiGLU MLP (`gate_proj`, `up_proj`) with fused SiLU-mul + optional K16 twin -> `down_proj`.
        let mid_k16_valid = project_swiglu_mlp(
            sess,
            l,
            sc,
            mlp_in_k16_valid,
            in_k16_range,
            sh.inter_local,
            num_tokens,
            lora,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        let did_mlp_dp = forward_row_parallel_dp(
            sess,
            dp.as_ref().filter(|_| !lora.has(Target::DownProj)),
            &l.mlp_down_proj,
            DevicePtr::from_buf(&sc.d_mlp_mid),
            if mid_k16_valid {
                DevicePtr::from_buf(&sc.d_mlp_mid_k16)
            } else {
                DevicePtr::null()
            },
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            h,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        lora.apply(sess, Target::DownProj, &sc.d_mlp_mid, &sc.d_hidden, stream)?;

        // 2f. Post-FFN norm (1e-8, 1+w) -> res add -> next `input_layernorm` (1+w) OR `final_norm` (w).
        let (next_norm, next_gemma, want_next_k16) = if i + 1 < num_layers {
            (
                sh.layers[i + 1].input_layernorm,
                true,
                in_k16_range && supports_k16_activation(&sh.layers[i + 1].qkvg_proj),
            )
        } else {
            (sh.final_norm, false, false)
        };
        hidden_k16_valid = ar_sandwich_norm(
            comm,
            sh.tp_size,
            sc,
            l.post_feedforward_layernorm,
            next_norm,
            post_eps,
            pre_eps,
            next_gemma,
            num_tokens,
            h,
            did_mlp_dp,
            want_next_k16,
            split_rows,
            stream,
        )?;

        // 2g. Tap post-layer residual stream for DFlash-2 when layer `i` is in `target_layer_ids`.
        if let (Some(df_sh), Some(taps)) = (df_shared, df_aux_taps) {
            df_sh.capture_target_hidden_into(
                i,
                &sc.d_residual,
                taps,
                num_tokens,
                split_rows,
                comm,
                stream,
            )?;
        }
        pacer.after_layer(i, stream)?;
    }
    Ok(!pacer.check_before_head(num_layers))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn project_qkvg(
    sess: &Session,
    l: &MuseGlimmerLayerWeights,
    sc: &MuseGlimmerScratch,
    hidden_k16_valid: bool,
    num_tokens: i32,
    q_dim: i32,
    kv_dim: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let a = DevicePtr::from_buf(&sc.d_hidden);
    let a_k16 = if hidden_k16_valid {
        DevicePtr::from_buf(&sc.d_hidden_k16)
    } else {
        DevicePtr::null()
    };
    if num_tokens <= 512 {
        let ws = [&l.qkvg_proj];
        let outs = [
            (DeviceMutPtr::from_buf(&sc.d_q), q_dim),
            (DeviceMutPtr::from_buf(&sc.d_gate), q_dim),
            (DeviceMutPtr::from_buf(&sc.d_k), kv_dim),
            (DeviceMutPtr::from_buf(&sc.d_v), kv_dim),
        ];
        let (ran, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16: a,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran {
            return Ok(());
        }
    }
    l.qkvg_proj.forward(
        sess,
        a.as_ptr(),
        sc.d_gate_up.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    split_qkvg(sc, num_tokens, q_dim, kv_dim, stream)
}

/// `[q, gate, k, v]` of `num_tokens` rows from `d_gate_up` to their buffers.
pub(super) fn split_qkvg(
    sc: &MuseGlimmerScratch,
    num_tokens: i32,
    q_dim: i32,
    kv_dim: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_tensor::split_4way_fp16(
        &OnecatSplit4WayDesc {
            src: sc.d_gate_up.as_ptr(),
            out0: sc.d_q.as_mut_ptr(),
            out1: sc.d_gate.as_mut_ptr(),
            out2: sc.d_k.as_mut_ptr(),
            out3: sc.d_v.as_mut_ptr(),
            num_tokens,
            d0: q_dim,
            d1: q_dim,
            d2: kv_dim,
            d3: kv_dim,
        },
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn project_swiglu_mlp(
    sess: &Session,
    l: &MuseGlimmerLayerWeights,
    sc: &MuseGlimmerScratch,
    hidden_k16_valid: bool,
    want_k16: bool,
    inter_local: i32,
    num_tokens: i32,
    lora: LayerLora<'_>,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<bool> {
    let a = DevicePtr::from_buf(&sc.d_hidden);
    let a_k16 = if hidden_k16_valid {
        DevicePtr::from_buf(&sc.d_hidden_k16)
    } else {
        DevicePtr::null()
    };
    if num_tokens <= 512 && !lora.gate_up_active() {
        let ws = [&l.mlp_gate_up_proj];
        let outs = [(DeviceMutPtr::from_buf(&sc.d_mlp_mid), inter_local)];
        let (ran, wrote_k16) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16: a,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: if want_k16 {
                    DeviceMutPtr::from_buf(&sc.d_mlp_mid_k16)
                } else {
                    DeviceMutPtr::null()
                },
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: true,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran {
            return Ok(wrote_k16);
        }
    }
    l.mlp_gate_up_proj.forward(
        sess,
        a.as_ptr(),
        sc.d_gate_up.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    lora.gate_up(sess, &sc.d_hidden, &sc.d_gate_up, stream)?;
    ops_norm::silu_and_mul_fp16(
        DevicePtr::from_buf(&sc.d_gate_up),
        DeviceMutPtr::from_buf(&sc.d_mlp_mid),
        num_tokens,
        inter_local,
        0.0,
        stream,
    )?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn forward_row_parallel_dp(
    sess: &Session,
    dp: Option<&DirectPushMailbox>,
    w: &LinearWeight,
    a_fp16: DevicePtr,
    a_k16: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<bool> {
    if let Some(mb) = dp
        && num_tokens > 0
        && num_tokens <= MAX_PUSH_ROWS as i32
        && (num_tokens as i64) * (hidden_size as i64) <= mb.max_elems
    {
        let ws = [w];
        let outs = [(out_fp16, hidden_size)];
        let (ran_dp, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: Some(mb),
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran_dp {
            return Ok(true);
        }
    }
    if num_tokens <= 512 {
        let ws = [w];
        let outs = [(out_fp16, hidden_size)];
        let (ran_ex, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran_ex {
            return Ok(false);
        }
    }
    w.forward(
        sess,
        a_fp16.as_ptr(),
        out_fp16.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    Ok(false)
}

/// The most rows `o_proj` and `down_proj` push straight into the peers' mailboxes.
const MAX_PUSH_ROWS: usize = 256;

/// The fewest rows the ranks share out: below, pushing all partial sums to all ranks costs less.
const MIN_SHARED_ROWS: usize = 33;

/// Whether the ranks share out the rows of a pass in its sandwich norms
/// (`ops_comm::prefill_sandwich_norm_fp16`): every rank finishes `ceil(num_tokens / tp_size)` rows
/// for all of them and keeps the residual of these rows only, and no projection pushes.
/// `buffer_bytes` is the smallest of the residual and the drafter's taps, which are gathered in
/// equal shares.
fn splits_rows(
    tp_size: usize,
    nvlink: bool,
    num_tokens: usize,
    hidden_size: usize,
    buffer_bytes: usize,
) -> bool {
    let rows = num_tokens.div_ceil(tp_size.max(1)) * tp_size;
    matches!(tp_size, 2 | 4)
        && nvlink
        && num_tokens >= MIN_SHARED_ROWS
        && hidden_size.is_multiple_of(8)
        && hidden_size <= 8192
        && rows * hidden_size * 2 <= buffer_bytes
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn ar_sandwich_norm(
    comm: Option<&Comm>,
    tp_size: usize,
    sc: &MuseGlimmerScratch,
    post_ln_w: DevicePtr,
    next_ln_w: DevicePtr,
    post_eps: f32,
    next_eps: f32,
    next_gemma: bool,
    num_tokens: i32,
    hidden_size: i32,
    did_direct_push: bool,
    want_k16: bool,
    split_rows: bool,
    stream: OnecatStream,
) -> Result<bool> {
    if tp_size > 1 {
        let comm_ref = require_comm(comm, "MuseGlimmer ar_sandwich_norm")?;
        if split_rows {
            ops_comm::prefill_sandwich_norm_fp16(
                comm_ref,
                &OnecatCommSandwichNormDesc {
                    hidden_inout: sc.d_hidden.as_mut_ptr(),
                    residual_inout: sc.d_residual.as_mut_ptr(),
                    post_norm_weight: post_ln_w.as_ptr(),
                    next_norm_weight: next_ln_w.as_ptr(),
                    num_tokens,
                    hidden_size,
                    post_eps,
                    next_eps,
                    post_gemma_style: true,
                    next_gemma_style: next_gemma,
                    ..Default::default()
                },
                stream,
            )?;
            return Ok(false);
        }
        if (did_direct_push || num_tokens <= 64)
            && (num_tokens as i64) * (hidden_size as i64) <= 1_310_720
        {
            match ops_comm::push_1stage_sandwich_norm_fp16(
                comm_ref,
                &OnecatCommSandwichNormDesc {
                    hidden_inout: sc.d_hidden.as_mut_ptr(),
                    residual_inout: sc.d_residual.as_mut_ptr(),
                    post_norm_weight: post_ln_w.as_ptr(),
                    next_norm_weight: next_ln_w.as_ptr(),
                    k16_output: if want_k16 {
                        sc.d_hidden_k16.as_mut_ptr()
                    } else {
                        ptr::null_mut()
                    },
                    num_tokens,
                    hidden_size,
                    post_eps,
                    next_eps,
                    post_gemma_style: true,
                    next_gemma_style: next_gemma,
                    recv_only: did_direct_push,
                },
                stream,
            ) {
                Ok(()) => return Ok(want_k16),
                Err(err) if did_direct_push => return Err(err),
                Err(_) => {}
            }
        }
        ops_comm::all_reduce(
            comm_ref,
            DevicePtr::from_buf(&sc.d_hidden),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            (num_tokens as usize) * (hidden_size as usize),
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
    }
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_hidden),
        post_ln_w.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_hidden),
        num_tokens,
        hidden_size,
        post_eps,
        true,
        stream,
    )?;
    ops_norm::fused_add_rms_norm_fp16(
        &OnecatRmsNormDesc {
            hidden_inout: sc.d_hidden.as_mut_ptr(),
            residual_inout: sc.d_residual.as_mut_ptr(),
            weight: next_ln_w.as_ptr(),
            num_tokens,
            hidden_size,
            eps: next_eps,
            gemma_style: next_gemma,
            ..Default::default()
        },
        stream,
    )?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn rms_norm_inplace_or_copy(
    input: DevicePtr,
    weight: *const std::ffi::c_void,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    gemma_style: bool,
    stream: OnecatStream,
) -> Result<()> {
    ops_norm::rms_norm_fp16(
        &OnecatRmsNormDesc {
            input: input.as_ptr(),
            weight,
            output: output.as_mut_ptr(),
            num_tokens,
            hidden_size,
            eps,
            gemma_style,
            ..Default::default()
        },
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::splits_rows;

    const H: usize = 6_656;
    const BUFFER: usize = 4_096 * H * 2;

    #[test]
    fn rows_are_shared_out_once_that_beats_pushing_them() {
        assert!(!splits_rows(4, true, 32, H, BUFFER));
        assert!(splits_rows(4, true, 33, H, BUFFER));
        assert!(splits_rows(2, true, 48, H, BUFFER));
        assert!(splits_rows(4, true, 4_096, H, BUFFER));
    }

    #[test]
    fn equal_shares_must_fit_the_residual_and_the_taps() {
        assert!(splits_rows(4, true, 4_093, H, BUFFER));
        assert!(!splits_rows(4, true, 4_093, H, 4_095 * H * 2));
    }

    #[test]
    fn needs_nvlink_between_two_or_four_ranks_and_a_width_the_kernel_takes() {
        assert!(!splits_rows(4, false, 4_096, H, BUFFER));
        assert!(!splits_rows(1, true, 4_096, H, BUFFER));
        assert!(!splits_rows(8, true, 4_096, H, BUFFER));
        assert!(!splits_rows(4, true, 1_024, H + 4, BUFFER));
        assert!(!splits_rows(4, true, 1_024, 8_200, BUFFER));
    }
}
