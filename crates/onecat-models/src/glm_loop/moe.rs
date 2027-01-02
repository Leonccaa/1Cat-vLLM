// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 Dense FP8 MLP (layers 0..2) & Phase-3 QPN_GU Cooperative MoE + Shared AtomF32.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCommPushRmsNormF32Desc, OnecatDtype,
    OnecatMoeFp8Qpn8GuSharedDesc, OnecatMoeMxfp4ForwardDesc, OnecatMoeMxfp4QpnGuForwardDesc,
    OnecatMoeRouterCoopPlanDesc, OnecatMoeSigmoidTopkDesc, OnecatStream, Session,
    stream_wait_event,
};

use crate::blocks::require_comm;
use onecat_weights::LinearWeight;

use super::GlmLoopRank;
use super::types::{
    GLM_RMS_EPS, GLM_ROUTED_SCALING_FACTOR, GlmFfnWeights, GlmLayer, GlmMoeWeights,
};

impl GlmLoopRank {
    /// Executes the layer's Dense MLP (layers `0..2`) or Phase-3 QPN_GU Routed MoE + overlapped
    /// Shared FP8 QPN8_GU AtomF32 (`3..77`), finishing with 1-kernel self-zeroing `f32_in`
    /// TP4 DirectPush AR+Residual+RMSNorm when `next_norm_w` is `Some`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_ffn_block(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        layer: &GlmLayer,
        num_tokens: i32,
        next_norm_w: Option<DevicePtr>,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = self.d_workspace.as_mut_ptr();
        let ws_bytes = self.d_workspace.len();
        let numel = (num_tokens as i64) * (self.hidden_size as i64);
        let numel_i32 = numel as i32;
        let direct_normed = self.tp_size > 1 && next_norm_w.is_some();
        let out_dst = if direct_normed {
            self.d_normed.as_mut_ptr()
        } else {
            self.d_block_out.as_mut_ptr()
        };

        match &layer.ffn {
            GlmFfnWeights::Dense(dense) => {
                dense.gate_up.forward(
                    sess,
                    self.d_normed.as_ptr(),
                    self.dense_gate_up_ptr().as_mut_ptr(),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_norm::silu_and_mul_fp16(
                    self.dense_gate_up_ptr().as_const(),
                    self.dense_mid_ptr(),
                    num_tokens,
                    self.dense_inter_local,
                    0.0,
                    stream,
                )?;
                dense.down.forward(
                    sess,
                    self.dense_mid_ptr().as_ptr(),
                    out_dst,
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            GlmFfnWeights::Moe(moe) => {
                if moe.w13_is_qpngu
                    && moe.shared_is_qpn8gu
                    && let (
                        LinearWeight::Fp8 {
                            codes: gu_codes,
                            scales: gu_scales,
                            ..
                        },
                        LinearWeight::Fp8 {
                            codes: dn_codes,
                            scales: dn_scales,
                            ..
                        },
                    ) = (moe.shared_gate_up, moe.shared_down)
                {
                    let done_epilogue = self.run_moe_qpngu(
                        sess,
                        tp_comm,
                        moe,
                        gu_codes,
                        gu_scales,
                        dn_codes,
                        dn_scales,
                        num_tokens,
                        numel_i32,
                        out_dst,
                        next_norm_w,
                        stream,
                    )?;
                    if done_epilogue {
                        return Ok(());
                    }
                } else {
                    self.run_moe_legacy_fallback(
                        sess, moe, num_tokens, numel_i32, out_dst, stream,
                    )?;
                }
            }
        }

        if let Some(nw) = next_norm_w {
            self.allreduce_add_rmsnorm(tp_comm, nw, num_tokens, stream)
        } else {
            if self.tp_size > 1 {
                let c = require_comm(tp_comm, "GLM-5.4 ffn all_reduce")?;
                ops_comm::all_reduce(
                    c,
                    DevicePtr::from_buf(&self.d_block_out),
                    DeviceMutPtr::from_buf(&self.d_block_out),
                    numel as usize,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            ops_norm::add_fp16(
                DevicePtr::from_buf(&self.d_hidden),
                DevicePtr::from_buf(&self.d_block_out),
                DeviceMutPtr::from_buf(&self.d_hidden),
                numel,
                stream,
            )
        }
    }

    /// Runs Phase-3 `QPN_GU` Routed MoE + `QPN8_GU` Shared Expert.
    /// Returns `Ok(true)` when the 1-kernel self-zeroing `f32_in` AR+Residual+RMSNorm epilogue
    /// already completed the layer; `Ok(false)` when `out_dst` holds FP16 local partials and
    /// `d_moe_out_f32` has been zeroed via `moe_f32_to_f16_zero`.
    #[allow(clippy::too_many_arguments)]
    fn run_moe_qpngu(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        moe: &GlmMoeWeights,
        gu_codes: DevicePtr,
        gu_scales: DevicePtr,
        dn_codes: DevicePtr,
        dn_scales: DevicePtr,
        num_tokens: i32,
        numel_i32: i32,
        out_dst: *mut std::ffi::c_void,
        next_norm_w: Option<DevicePtr>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let ws_ptr = self.d_workspace.as_mut_ptr();
        let ws_bytes = self.d_workspace.len();

        // Decode fast path (`M <= 16`, H=6144, E=256, K=8, I=512):
        //   1. Cooperative 1-kernel router + route plan alone on `stream` (100% SM residency).
        //   2. Fork `aux_stream` (low-priority) for Shared QPN8_GU AtomF32 overlapping W13+W2 tails.
        //   3. Routed QPN_GU W13+W2 AtomF32 on `stream` concurrently -> join `ev_shared_done`.
        //   4. 1-kernel `f32_in` DirectPush AR+Residual+RMSNorm with `zero_src_f32 = true`!
        let can_decode = num_tokens > 0
            && num_tokens <= 16
            && self.hidden_size == 6144
            && self.num_experts == 256
            && self.top_k == 8
            && self.moe_inter_local == 512
            && self.shared_inter_local == 512;

        if can_decode
            && ops_moe::moe_router_sigmoid_topk_plan_fp16(
                &OnecatMoeRouterCoopPlanDesc {
                    hidden_fp16: self.d_normed.as_ptr(),
                    gate_weight_fp16: moe.gate_w.as_ptr(),
                    bias_fp32: moe.gate_bias_f32.as_typed_ptr::<f32>(),
                    ws_logits_zeroed: DeviceMutPtr::from_buf(&self.d_router_ws_zeroed)
                        .as_typed_mut_ptr::<f32>(),
                    ctrl_zeroed: DeviceMutPtr::from_buf(&self.d_router_ctrl_zeroed)
                        .as_typed_mut_ptr::<u32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.d_router_ids).as_typed_mut_ptr::<i32>(),
                    out_weights: DeviceMutPtr::from_buf(&self.d_router_weights)
                        .as_typed_mut_ptr::<f32>(),
                    out_perm: DeviceMutPtr::from_buf(&self.d_router_perm).as_typed_mut_ptr::<i32>(),
                    out_gids: DeviceMutPtr::from_buf(&self.d_router_gids).as_typed_mut_ptr::<i32>(),
                    out_goff: DeviceMutPtr::from_buf(&self.d_router_goff).as_typed_mut_ptr::<i32>(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    num_experts: self.num_experts,
                    top_k: self.top_k,
                    routed_scale: GLM_ROUTED_SCALING_FACTOR,
                },
                stream,
            )
            .is_ok()
        {
            self.ev_router_done.record(stream)?;
            stream_wait_event(self.aux_stream.raw(), &self.ev_router_done)?;

            ops_moe::moe_fp8_qpn8gu_shared_atom_f32(
                sess,
                &OnecatMoeFp8Qpn8GuSharedDesc {
                    gu_qpn8gu_codes: gu_codes.as_ptr(),
                    gu_scales: gu_scales.as_typed_ptr::<f32>(),
                    dn_qpn8_codes: dn_codes.as_ptr(),
                    dn_scales: dn_scales.as_typed_ptr::<f32>(),
                    input_fp16: self.d_normed.as_ptr(),
                    ws_gu_atom_zeroed: DeviceMutPtr::from_buf(&self.d_shared_gu_atom_zeroed)
                        .as_typed_mut_ptr::<f32>(),
                    tile_done_zeroed: DeviceMutPtr::from_buf(&self.d_shared_tile_done_zeroed)
                        .as_typed_mut_ptr::<u32>(),
                    mid_fp16: self.shared_mid_ptr().as_mut_ptr(),
                    moe_out_f32: DeviceMutPtr::from_buf(&self.d_moe_out_f32)
                        .as_typed_mut_ptr::<f32>(),
                    out_fp16: ptr::null_mut(),
                    workspace: ptr::null_mut(),
                    workspace_bytes: 0,
                    num_tokens,
                    hidden_size: self.hidden_size,
                    intermediate_size: self.shared_inter_local,
                },
                self.aux_stream.raw(),
            )?;
            self.ev_shared_done.record(self.aux_stream.raw())?;

            ops_moe::moe_mxfp4_qpngu_forward_f32(
                sess,
                &OnecatMoeMxfp4QpnGuForwardDesc {
                    w13_qcodes_qpngu: moe.w13_qcodes.as_ptr(),
                    w13_qscales_qpngu: moe.w13_qscales.as_ptr(),
                    w13_gscales: DevicePtr::from_buf(&moe.w13_gscales).as_typed_ptr::<f32>(),
                    w2_qcodes_qpn: moe.w2_qcodes.as_ptr(),
                    w2_qscales_qpn: moe.w2_qscales.as_ptr(),
                    w2_gscales: DevicePtr::from_buf(&moe.w2_gscales).as_typed_ptr::<f32>(),
                    hidden_fp16: self.d_normed.as_ptr(),
                    expert_ids: DevicePtr::from_buf(&self.d_router_ids).as_typed_ptr::<i32>(),
                    expert_weights: DevicePtr::from_buf(&self.d_router_weights)
                        .as_typed_ptr::<f32>(),
                    perm: DevicePtr::from_buf(&self.d_router_perm).as_typed_ptr::<i32>(),
                    gids: DevicePtr::from_buf(&self.d_router_gids).as_typed_ptr::<i32>(),
                    goff: DevicePtr::from_buf(&self.d_router_goff).as_typed_ptr::<i32>(),
                    shared_out_fp16: ptr::null(),
                    moe_out_f32: DeviceMutPtr::from_buf(&self.d_moe_out_f32)
                        .as_typed_mut_ptr::<f32>(),
                    workspace: ws_ptr,
                    workspace_bytes: ws_bytes,
                    num_tokens,
                    num_experts: self.num_experts,
                    top_k: self.top_k,
                    hidden_size: self.hidden_size,
                    intermediate_size: self.moe_inter_local,
                    swiglu_limit: 0.0,
                },
                stream,
            )?;

            stream_wait_event(stream, &self.ev_shared_done)?;

            if self.try_push_rms_norm_f32_in(tp_comm, next_norm_w, num_tokens, stream) {
                return Ok(true);
            }

            ops_moe::moe_f32_to_f16_zero(
                DeviceMutPtr::from_buf(&self.d_moe_out_f32),
                DeviceMutPtr::from_raw(out_dst),
                numel_i32,
                stream,
            )?;
            return Ok(false);
        }

        // Prefill / general QPN_GU path (`M > 16` or router fallback):
        // Overlap QPN8_GU shared FFN on `aux_stream` (`d_workspace` + `d_q_full`) with custom-kernel
        // router (`moe_gate_sigmoid_bias_topk_fp16` on `stream`: touches only `d_router_*`, zero cuBLAS),
        // then join `ev_shared_done` strictly before `moe_mxfp4_qpngu_forward_f32`!
        self.ev_router_done.record(stream)?;
        stream_wait_event(self.aux_stream.raw(), &self.ev_router_done)?;
        ops_moe::moe_fp8_qpn8gu_shared_atom_f32(
            sess,
            &OnecatMoeFp8Qpn8GuSharedDesc {
                gu_qpn8gu_codes: gu_codes.as_ptr(),
                gu_scales: gu_scales.as_typed_ptr::<f32>(),
                dn_qpn8_codes: dn_codes.as_ptr(),
                dn_scales: dn_scales.as_typed_ptr::<f32>(),
                input_fp16: self.d_normed.as_ptr(),
                ws_gu_atom_zeroed: ptr::null_mut(),
                tile_done_zeroed: ptr::null_mut(),
                mid_fp16: self.shared_mid_ptr().as_mut_ptr(),
                moe_out_f32: ptr::null_mut(),
                out_fp16: self.shared_out_ptr().as_mut_ptr(),
                workspace: ws_ptr,
                workspace_bytes: ws_bytes,
                num_tokens,
                hidden_size: self.hidden_size,
                intermediate_size: self.shared_inter_local,
            },
            self.aux_stream.raw(),
        )?;
        self.ev_shared_done.record(self.aux_stream.raw())?;
        ops_norm::moe_gate_sigmoid_bias_topk_fp16(
            &OnecatMoeSigmoidTopkDesc {
                hidden_fp16: self.d_normed.as_ptr(),
                gate_weight_fp16: moe.gate_w.as_ptr(),
                logits_fp32: ptr::null(),
                router_biases: moe.gate_bias_f32.as_typed_ptr::<f32>(),
                logits_scratch: DeviceMutPtr::from_buf(&self.d_router_logits)
                    .as_typed_mut_ptr::<f32>(),
                out_topk_ids: DeviceMutPtr::from_buf(&self.d_router_ids).as_typed_mut_ptr::<i32>(),
                out_topk_weights: DeviceMutPtr::from_buf(&self.d_router_weights)
                    .as_typed_mut_ptr::<f32>(),
                num_tokens,
                hidden_size: self.hidden_size,
                num_experts: self.num_experts,
                top_k: self.top_k,
                routed_scale: GLM_ROUTED_SCALING_FACTOR,
                bias_on_logits: false,
            },
            stream,
        )?;
        stream_wait_event(stream, &self.ev_shared_done)?;
        ops_moe::moe_mxfp4_qpngu_forward_f32(
            sess,
            &OnecatMoeMxfp4QpnGuForwardDesc {
                w13_qcodes_qpngu: moe.w13_qcodes.as_ptr(),
                w13_qscales_qpngu: moe.w13_qscales.as_ptr(),
                w13_gscales: DevicePtr::from_buf(&moe.w13_gscales).as_typed_ptr::<f32>(),
                w2_qcodes_qpn: moe.w2_qcodes.as_ptr(),
                w2_qscales_qpn: moe.w2_qscales.as_ptr(),
                w2_gscales: DevicePtr::from_buf(&moe.w2_gscales).as_typed_ptr::<f32>(),
                hidden_fp16: self.d_normed.as_ptr(),
                expert_ids: DevicePtr::from_buf(&self.d_router_ids).as_typed_ptr::<i32>(),
                expert_weights: DevicePtr::from_buf(&self.d_router_weights).as_typed_ptr::<f32>(),
                perm: ptr::null(),
                gids: ptr::null(),
                goff: ptr::null(),
                shared_out_fp16: self.shared_out_ptr().as_ptr(),
                moe_out_f32: DeviceMutPtr::from_buf(&self.d_moe_out_f32).as_typed_mut_ptr::<f32>(),
                workspace: ws_ptr,
                workspace_bytes: ws_bytes,
                num_tokens,
                num_experts: self.num_experts,
                top_k: self.top_k,
                hidden_size: self.hidden_size,
                intermediate_size: self.moe_inter_local,
                swiglu_limit: 0.0,
            },
            stream,
        )?;
        if self.try_push_rms_norm_f32_in(tp_comm, next_norm_w, num_tokens, stream) {
            return Ok(true);
        }
        ops_moe::moe_f32_to_f16_zero(
            DeviceMutPtr::from_buf(&self.d_moe_out_f32),
            DeviceMutPtr::from_raw(out_dst),
            numel_i32,
            stream,
        )?;
        Ok(false)
    }

    #[inline]
    fn try_push_rms_norm_f32_in(
        &self,
        tp_comm: Option<&Comm>,
        next_norm_w: Option<DevicePtr>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> bool {
        self.tp_size == 4
            && num_tokens > 0
            && num_tokens <= 32
            && next_norm_w.zip(tp_comm).is_some_and(|(nw, c)| {
                ops_comm::comm_1stage_push_rms_norm_f32_in(
                    c,
                    &OnecatCommPushRmsNormF32Desc {
                        src_f32: DeviceMutPtr::from_buf(&self.d_moe_out_f32)
                            .as_typed_mut_ptr::<f32>(),
                        hidden_out_fp16: self.d_normed.as_mut_ptr(),
                        residual_inout_fp16: self.d_hidden.as_mut_ptr(),
                        norm_weight_fp16: nw.as_ptr(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        eps: GLM_RMS_EPS,
                        zero_src_f32: true,
                    },
                    stream,
                )
                .is_ok()
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_legacy_fallback(
        &self,
        sess: &Session,
        moe: &GlmMoeWeights,
        num_tokens: i32,
        numel_i32: i32,
        out_dst: *mut std::ffi::c_void,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = self.d_workspace.as_mut_ptr();
        let ws_bytes = self.d_workspace.len();
        moe.shared_gate_up.forward(
            sess,
            self.d_normed.as_ptr(),
            self.shared_gate_up_ptr().as_mut_ptr(),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            self.shared_gate_up_ptr().as_const(),
            self.shared_mid_ptr(),
            num_tokens,
            self.shared_inter_local,
            0.0,
            stream,
        )?;
        moe.shared_down.forward(
            sess,
            self.shared_mid_ptr().as_ptr(),
            self.shared_out_ptr().as_mut_ptr(),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_norm::moe_gate_sigmoid_bias_topk_fp16(
            &OnecatMoeSigmoidTopkDesc {
                hidden_fp16: self.d_normed.as_ptr(),
                gate_weight_fp16: moe.gate_w.as_ptr(),
                logits_fp32: ptr::null(),
                router_biases: moe.gate_bias_f32.as_typed_ptr::<f32>(),
                logits_scratch: DeviceMutPtr::from_buf(&self.d_router_logits)
                    .as_typed_mut_ptr::<f32>(),
                out_topk_ids: DeviceMutPtr::from_buf(&self.d_router_ids).as_typed_mut_ptr::<i32>(),
                out_topk_weights: DeviceMutPtr::from_buf(&self.d_router_weights)
                    .as_typed_mut_ptr::<f32>(),
                num_tokens,
                hidden_size: self.hidden_size,
                num_experts: self.num_experts,
                top_k: self.top_k,
                routed_scale: GLM_ROUTED_SCALING_FACTOR,
                bias_on_logits: false,
            },
            stream,
        )?;
        ops_moe::moe_mxfp4_qpn_forward_overlap_fp32(
            sess,
            &OnecatMoeMxfp4ForwardDesc {
                hidden_states: self.d_normed.as_ptr(),
                w13_qcodes: moe.w13_qcodes.as_ptr(),
                w13_qscales: moe.w13_qscales.as_ptr(),
                w13_gscales: DevicePtr::from_buf(&moe.w13_gscales).as_typed_ptr::<f32>(),
                w2_qcodes: moe.w2_qcodes.as_ptr(),
                w2_qscales: moe.w2_qscales.as_ptr(),
                w2_gscales: DevicePtr::from_buf(&moe.w2_gscales).as_typed_ptr::<f32>(),
                expert_ids: DevicePtr::from_buf(&self.d_router_ids).as_typed_ptr::<i32>(),
                expert_weights: DevicePtr::from_buf(&self.d_router_weights).as_typed_ptr::<f32>(),
                shared_out_fp16: self.shared_out_ptr().as_ptr(),
                shared_done_event: ptr::null_mut(),
                output_fp32: DeviceMutPtr::from_buf(&self.d_moe_out_f32).as_typed_mut_ptr::<f32>(),
                workspace: ws_ptr,
                workspace_bytes: ws_bytes,
                num_tokens,
                num_experts: self.num_experts,
                top_k: self.top_k,
                hidden_size: self.hidden_size,
                intermediate_size: self.moe_inter_local,
                swiglu_limit: 0.0,
            },
            stream,
        )?;
        ops_moe::moe_f32_to_f16_zero(
            DeviceMutPtr::from_buf(&self.d_moe_out_f32),
            DeviceMutPtr::from_raw(out_dst),
            numel_i32,
            stream,
        )
    }
}
