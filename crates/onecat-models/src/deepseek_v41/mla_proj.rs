// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 Parallel Q/KV & Grouped `wo_a` Projections (Volta 80-SM Overlap).

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDenseLinearExDesc, OnecatDtype, OnecatGemmFp8Desc,
    OnecatQuantLayout, OnecatRmsNormDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::linear_weight::fp8_scale_offset;

use super::DeepseekV41Rank;
use super::types::{
    DSV41_RMS_EPS, V41_QPN8_DIRECT_MAX_M, is_qpn8_direct, is_qpn8_prefill, linear_forward_fast,
};

#[inline]
fn qpn8_fp8(w: &LinearWeight) -> Option<(DevicePtr, DevicePtr, i32, i32, i32, i32)> {
    match *w {
        LinearWeight::Fp8 {
            codes,
            scales,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            block_n,
            block_k,
            n,
            k,
        } => Some((codes, scales, block_n, block_k, n, k)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_fp8_qpn8_ex(
    sess: &Session,
    a_fp16: *const std::ffi::c_void,
    w_codes: &[*const std::ffi::c_void],
    w_scales: &[*const std::ffi::c_void],
    outputs: &[*mut std::ffi::c_void],
    w_n: &[i32],
    (ws_ptr, ws_bytes): (DeviceMutPtr, usize),
    (m, k, block_n, block_k): (i32, i32, i32, i32),
    norm_weight: Option<DevicePtr>,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatDenseLinearExDesc {
        a_fp16,
        w_codes: w_codes.as_ptr(),
        w_scales: w_scales.as_ptr(),
        outputs: outputs.as_ptr(),
        w_n_list: w_n.as_ptr(),
        out_n_list: w_n.as_ptr(),
        workspace: ws_ptr.as_mut_ptr(),
        workspace_bytes: ws_bytes,
        num_weights: w_codes.len() as i32,
        num_outs: outputs.len() as i32,
        m,
        k,
        block_n,
        block_k,
        weight_dtype: OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
        ..Default::default()
    };
    match norm_weight {
        Some(nw) => ops_linear::dense_linear_ex_rmsnorm(sess, &desc, nw, DSV41_RMS_EPS, stream),
        None => ops_linear::dense_linear_ex(sess, &desc, stream),
    }
}

#[inline]
fn qpn8_lt_no_splitk(w: &LinearWeight, m: i32, ws_bytes: usize, fit_full: bool) -> bool {
    m > 0
        && is_qpn8_prefill(w, ws_bytes)
        && qpn8_fp8(w).is_some_and(|(_, _, _, _, n, k)| {
            n > 0
                && k > 0
                && (!fit_full || (n as usize) * (k as usize) * 2 <= ws_bytes)
                && (n as usize).div_ceil(64) * (m as usize).div_ceil(64) >= 80
        })
}

impl DeepseekV41Rank {
    /// Runs `wq_a -> q_norm -> wq_b` and `wkv` for both target MLA and DSpark5 layers.
    /// When `wq_a` and `wkv` are both FP8-QPN8 with matching `block_n/block_k` and `M <= 512`,
    /// executes them as ONE fused Multi-Weight/Multi-Out SM70 HMMA884 kernel (zero `shared_stream`
    /// fork/join events, 2x activation reuse, full 128-CTA V100 occupancy!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_qkv_proj(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        wq_a: &LinearWeight,
        q_norm: DevicePtr,
        wq_b: &LinearWeight,
        wkv: &LinearWeight,
        idx_wq_b: Option<&LinearWeight>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        // Wave-10c/11f TP4/TP8-sharded QKV Chain (`M <= 24` TP4, `M <= 8` TP8):
        let is_tp4_qkv =
            self.tp_size == 4 && comm.is_some_and(|c| c.world_size() == 4 && c.has_nvlink_p2p());
        let qkv_max_m = if is_tp4_qkv { 24 } else { 8 };
        let wqb_n_exp = if is_tp4_qkv { 8192 } else { 4096 };
        if (1..=qkv_max_m).contains(&num_tokens)
            && self.q_lora_rank == 1280
            && let (
                Some((wqa_c, wqa_s, bn, bk, 1280, 5120)),
                Some((wkv_c, wkv_s, kv_bn, kv_bk, 512, 5120)),
                Some((wqb_c, wqb_s, qb_bn, qb_bk, wqb_n, 1280)),
            ) = (qpn8_fp8(wq_a), qpn8_fp8(wkv), qpn8_fp8(wq_b))
            && wqb_n == wqb_n_exp
            && bn == kv_bn
            && bn == qb_bn
            && bk == kv_bk
            && bk == qb_bk
            && (bn & 31) == 0
            && (bk & 15) == 0
            && (80 % (bk >> 4)) == 0
            && (!is_tp4_qkv || (32 % (bk >> 4)) == 0)
        {
            let idx_spec = match idx_wq_b {
                None => Some((
                    DevicePtr::null(),
                    DevicePtr::null(),
                    DeviceMutPtr::null(),
                    false,
                )),
                Some(w) => match qpn8_fp8(w) {
                    Some((ic, isc, ibn, ibk, 1024, 1280)) if ibn == bn && ibk == bk => {
                        Some((ic, isc, DeviceMutPtr::from_buf(&self.d_idx_q), true))
                    }
                    _ => None,
                },
            };
            if let Some((idx_codes, idx_scales, idx_out_fp16, idx_ok)) = idx_spec {
                let qkv_args = ops_linear::DenseFp8Qpn8QkvChainArgs {
                    x_fp16: DevicePtr::from_buf(&self.d_block_in),
                    wqa_codes: wqa_c,
                    wqa_scales: wqa_s,
                    wkv_codes: wkv_c,
                    wkv_scales: wkv_s,
                    q_norm_w_fp16: q_norm,
                    wqb_codes: wqb_c,
                    wqb_scales: wqb_s,
                    idx_codes,
                    idx_scales,
                    q_lat_fp16: DeviceMutPtr::from_buf(&self.d_q_latent),
                    kv_lat_fp16: DeviceMutPtr::from_buf(&self.d_kv_latent),
                    q_out_fp16: DeviceMutPtr::from_buf(&self.d_q_full),
                    idx_out_fp16,
                    ws_part_fp32: ws_ptr,
                    ws_bytes,
                    m: num_tokens,
                    block_n: bn,
                    block_k: bk,
                    norm_eps: DSV41_RMS_EPS,
                };
                let ok_sharded = comm
                    .filter(|c| matches!(c.world_size(), 4 | 8) && c.has_nvlink_p2p())
                    .is_some_and(|c| {
                        ops_linear::dense_fp8_qpn8_qkv_chain_tp8_m8(sess, c, &qkv_args, stream)
                            .is_ok()
                    });
                if ok_sharded
                    || (!is_tp4_qkv
                        && ops_linear::dense_fp8_qpn8_qkv_chain_m8(sess, &qkv_args, stream).is_ok())
                {
                    return Ok(idx_ok);
                }
            }
        }

        let fused_q_kv = match (qpn8_fp8(wq_a), qpn8_fp8(wkv)) {
            (Some((qc, qs, qbn, qbk, qn, qk)), Some((kvc, kvs, kvbn, kvbk, kvn, kvk)))
                if num_tokens <= 512
                    && qk == kvk
                    && (qk % 128) == 0
                    && qbn == kvbn
                    && qbk == kvbk
                    && (qbn % 32) == 0
                    && (qbk % 16) == 0
                    && (qn % 32) == 0
                    && (kvn % 32) == 0 =>
            {
                run_fp8_qpn8_ex(
                    sess,
                    self.d_block_in.as_ptr(),
                    &[qc.as_ptr(), kvc.as_ptr()],
                    &[qs.as_ptr(), kvs.as_ptr()],
                    &[self.d_q_latent.as_mut_ptr(), self.d_kv_latent.as_mut_ptr()],
                    &[qn, kvn],
                    (ws_ptr, ws_bytes),
                    (num_tokens, qk, qbn, qbk),
                    None,
                    stream,
                )?;
                true
            }
            _ => false,
        };

        let sh_ws = self.d_shared_workspace.len();
        let ws_a16 = (DevicePtr::from_buf(&self.d_shared_workspace).as_u64() & 15) == 0
            && (ws_ptr.as_u64() & 15) == 0;
        let parallel_kv_direct = !fused_q_kv
            && is_qpn8_direct(wkv, num_tokens)
            && is_qpn8_direct(wq_a, num_tokens)
            && is_qpn8_direct(wq_b, num_tokens);
        // Overlap prefill `wkv` (5 MiB <= 16 MiB `d_shared_workspace`, cuBLASLt NN split_k=1)
        // on `shared_stream` behind `wq_a -> q_norm -> wq_b` (disjoint buffers).
        let parallel_kv_prefill = !fused_q_kv
            && !parallel_kv_direct
            && num_tokens > 512
            && ws_a16
            && qpn8_lt_no_splitk(wkv, num_tokens, sh_ws, true)
            && qpn8_lt_no_splitk(wq_a, num_tokens, ws_bytes, false)
            && qpn8_lt_no_splitk(wq_b, num_tokens, ws_bytes, false);
        let parallel_kv = parallel_kv_direct || parallel_kv_prefill;

        if parallel_kv {
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            linear_forward_fast(
                wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_shared_workspace),
                self.d_shared_workspace.len(),
                self.shared_stream.raw(),
            )?;
            ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
        }

        if !fused_q_kv {
            linear_forward_fast(
                wq_a,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_q_latent),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        let (fused_qnorm_wqb, idx_q_precomputed) = if num_tokens <= 8 && self.q_lora_rank == 1280 {
            match (qpn8_fp8(wq_b), idx_wq_b.and_then(qpn8_fp8)) {
                (Some((qbc, qbs, qbn, qbk, qn, 1280)), Some((ic, isc, ibn, ibk, inn, 1280)))
                    if qbn == ibn
                        && qbk == ibk
                        && (qbn % 32) == 0
                        && (qbk % 16) == 0
                        && (qn % 32) == 0
                        && (inn % 32) == 0 =>
                {
                    run_fp8_qpn8_ex(
                        sess,
                        self.d_q_latent.as_ptr(),
                        &[qbc.as_ptr(), ic.as_ptr()],
                        &[qbs.as_ptr(), isc.as_ptr()],
                        &[self.d_q_full.as_mut_ptr(), self.d_idx_q.as_mut_ptr()],
                        &[qn, inn],
                        (ws_ptr, ws_bytes),
                        (num_tokens, 1280, qbn, qbk),
                        Some(q_norm),
                        stream,
                    )?;
                    (true, true)
                }
                (Some((qbc, qbs, qbn, qbk, qn, 1280)), None)
                    if idx_wq_b.is_none()
                        && (qbn % 32) == 0
                        && (qbk % 16) == 0
                        && (qn % 32) == 0 =>
                {
                    run_fp8_qpn8_ex(
                        sess,
                        self.d_q_latent.as_ptr(),
                        &[qbc.as_ptr()],
                        &[qbs.as_ptr()],
                        &[self.d_q_full.as_mut_ptr()],
                        &[qn],
                        (ws_ptr, ws_bytes),
                        (num_tokens, 1280, qbn, qbk),
                        Some(q_norm),
                        stream,
                    )?;
                    (true, false)
                }
                _ => (false, false),
            }
        } else {
            (false, false)
        };
        let mut idx_q_precomputed = idx_q_precomputed;
        if !fused_qnorm_wqb {
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.d_q_latent.as_ptr(),
                    weight: q_norm.as_ptr(),
                    output: self.d_q_latent.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.q_lora_rank,
                    eps: DSV41_RMS_EPS,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            let fused_wq_b_idx = match (qpn8_fp8(wq_b), idx_wq_b.and_then(qpn8_fp8)) {
                (Some((qc, qs, qbn, qbk, qn, qk)), Some((ic, isc, ibn, ibk, in_, ik)))
                    if num_tokens <= 512
                        && qk == ik
                        && (qk % 128) == 0
                        && qbn == ibn
                        && qbk == ibk
                        && (qbn % 32) == 0
                        && (qbk % 16) == 0
                        && (qn % 32) == 0
                        && (in_ % 32) == 0 =>
                {
                    run_fp8_qpn8_ex(
                        sess,
                        self.d_q_latent.as_ptr(),
                        &[qc.as_ptr(), ic.as_ptr()],
                        &[qs.as_ptr(), isc.as_ptr()],
                        &[self.d_q_full.as_mut_ptr(), self.d_idx_q.as_mut_ptr()],
                        &[qn, in_],
                        (ws_ptr, ws_bytes),
                        (num_tokens, qk, qbn, qbk),
                        None,
                        stream,
                    )?;
                    true
                }
                _ => false,
            };
            if fused_wq_b_idx {
                idx_q_precomputed = true;
            } else {
                linear_forward_fast(
                    wq_b,
                    sess,
                    DevicePtr::from_buf(&self.d_q_latent),
                    DeviceMutPtr::from_buf(&self.d_q_full),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
        }

        if parallel_kv {
            ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
        } else if !fused_q_kv {
            linear_forward_fast(
                wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        Ok(idx_q_precomputed)
    }

    /// Runs grouped low-rank output projection `wo_a`.
    /// On standard TP4 geometry (`local_o_groups == 2`, `local_q_heads == 16`), attention writes
    /// `d_attn_out` in 2-group-major `[2, T, 8, 512]` layout (zero input slice copy!). When
    /// `wo_a` uses direct SM70 QPN8 (`M <= 64`), runs Group 0 (`stream`) and Group 1
    /// (`shared_stream`) concurrently across Volta's 80 SMs inside CUDA Graphs.
    pub(super) fn run_grouped_wo_a(
        &self,
        sess: &Session,
        wo_a: &LinearWeight,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        if self.local_o_groups <= 1 {
            return linear_forward_fast(
                wo_a,
                sess,
                DevicePtr::from_buf(&self.d_attn_out),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            );
        }

        let g_out = self.o_lora_rank;
        let g_in = self.wo_a_in_dim;
        let full_in_cols = self.local_q_heads * self.head_dim;
        let full_out_cols = self.wo_a_out_dim;

        let slice_group_weight = |g: usize| -> LinearWeight {
            match *wo_a {
                LinearWeight::Fp8 {
                    codes,
                    scales,
                    layout,
                    block_n,
                    block_k,
                    k,
                    ..
                } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize);
                    let scale_row_off =
                        fp8_scale_offset(layout, g * (g_out as usize), k, block_n, block_k);
                    LinearWeight::Fp8 {
                        codes: codes.byte_add(row_byte_off),
                        scales: scales.byte_add(scale_row_off),
                        layout,
                        block_n,
                        block_k,
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Fp16 { weight, k, .. } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize) * 2;
                    LinearWeight::Fp16 {
                        weight: weight.byte_add(row_byte_off),
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Bf16 { weight, k, .. } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize) * 2;
                    LinearWeight::Bf16 {
                        weight: weight.byte_add(row_byte_off),
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Nvfp4 { .. }
                | LinearWeight::Wna16 { .. }
                | LinearWeight::GgufNative { .. } => *wo_a,
            }
        };

        let parallel_groups = self.local_o_groups == 2 && is_qpn8_direct(wo_a, num_tokens);

        if num_tokens > 1
            && self.local_o_groups == 2
            && self.local_q_heads == 16
            && (g_out & 7) == 0
        {
            // Direct-strided 2-group FP8-QPN8 prefill (`ldc = 2 * g_out = 2048`, zero concat2,
            // zero 2-stream L2 thrashing) when each group fills >= 75% of Volta 256x128 waves.
            if num_tokens > V41_QPN8_DIRECT_MAX_M
                && let Some((codes, scales, bn, bk, n_tot, k)) = qpn8_fp8(wo_a)
                && n_tot == full_out_cols
                && k == g_in
                && (n_tot % 64) == 0
                && (g_out % bn) == 0
                && (codes.as_u64() & 15) == 0
                && (ws_ptr.as_u64() & 15) == 0
            {
                let c24 = (g_out as usize).div_ceil(256) * (num_tokens as usize).div_ceil(128);
                let w24 = c24.div_ceil(80);
                let min_ws = (g_out as usize) * (k as usize) * 2
                    + (num_tokens as usize) * (g_out as usize) * 2
                    + 4096;
                if c24 * 100 >= w24 * 80 * 75 && ws_bytes >= min_ws {
                    ops_linear::gemm_fp8_grouped2_sm70(
                        sess,
                        &OnecatGemmFp8Desc {
                            input: self.d_attn_out.as_ptr(),
                            weight_codes: codes.as_ptr(),
                            weight_scales: scales.as_ptr(),
                            bias: std::ptr::null(),
                            output: self.d_o_mid.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            m: num_tokens,
                            n: full_out_cols,
                            k,
                            block_n: bn,
                            block_k: bk,
                            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                        },
                        stream,
                    )?;
                    return Ok(());
                }
            }
            let in_group_bytes = (num_tokens as usize) * (g_in as usize) * 2;
            let out_group_bytes = (num_tokens as usize) * (g_out as usize) * 2;
            let (w0, w1) = (slice_group_weight(0), slice_group_weight(1));
            let sh_ws = self.d_shared_workspace.len();
            let ws_a16 = (DevicePtr::from_buf(&self.d_shared_workspace).as_u64() & 15) == 0
                && (ws_ptr.as_u64() & 15) == 0;
            let parallel_groups_prefill = !parallel_groups
                && num_tokens > V41_QPN8_DIRECT_MAX_M
                && ws_a16
                && qpn8_lt_no_splitk(&w0, num_tokens, ws_bytes, false)
                && qpn8_lt_no_splitk(&w1, num_tokens, sh_ws, true);
            if parallel_groups || parallel_groups_prefill {
                ops_mem::event_record(&self.ev_shared_start, stream)?;
                ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
                linear_forward_fast(
                    &w1,
                    sess,
                    DevicePtr::from_buf_offset(&self.d_attn_out, in_group_bytes),
                    DeviceMutPtr::from_buf_offset(&self.d_q_full, out_group_bytes),
                    num_tokens,
                    DeviceMutPtr::from_buf(&self.d_shared_workspace),
                    sh_ws,
                    self.shared_stream.raw(),
                )?;
                ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
                linear_forward_fast(
                    &w0,
                    sess,
                    DevicePtr::from_buf(&self.d_attn_out),
                    DeviceMutPtr::from_buf(&self.d_q_full),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
            } else {
                for (g, gw) in [(0usize, w0), (1usize, w1)] {
                    linear_forward_fast(
                        &gw,
                        sess,
                        DevicePtr::from_buf_offset(&self.d_attn_out, g * in_group_bytes),
                        DeviceMutPtr::from_buf_offset(&self.d_q_full, g * out_group_bytes),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
            ops_tensor::tensor_concat2_fp16(
                DevicePtr::from_buf(&self.d_q_full),
                DevicePtr::from_buf_offset(&self.d_q_full, out_group_bytes),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                num_tokens,
                g_out,
                stream,
            )?;
            return Ok(());
        }

        if num_tokens == 1 && parallel_groups {
            let w0 = slice_group_weight(0);
            let w1 = slice_group_weight(1);
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            linear_forward_fast(
                &w1,
                sess,
                DevicePtr::from_buf_offset(&self.d_attn_out, (g_in as usize) * 2),
                DeviceMutPtr::from_buf_offset(&self.d_o_mid, (g_out as usize) * 2),
                1,
                DeviceMutPtr::from_buf(&self.d_shared_workspace),
                self.d_shared_workspace.len(),
                self.shared_stream.raw(),
            )?;
            ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
            linear_forward_fast(
                &w0,
                sess,
                DevicePtr::from_buf(&self.d_attn_out),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                1,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
            return Ok(());
        }

        for g in 0..(self.local_o_groups as usize) {
            let group_weight = slice_group_weight(g);
            if num_tokens == 1 {
                let in_ptr = DevicePtr::from_buf_offset(&self.d_attn_out, g * (g_in as usize) * 2);
                let out_ptr =
                    DeviceMutPtr::from_buf_offset(&self.d_o_mid, g * (g_out as usize) * 2);
                linear_forward_fast(
                    &group_weight,
                    sess,
                    in_ptr,
                    out_ptr,
                    1,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            } else {
                // Reuse dead post-attention scratch buffers `d_q_full` (8192>=4096) & `d_q_latent` (1280>=1024).
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: self.d_attn_out.as_ptr(),
                        dst: self.d_q_full.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: g_in,
                        src_stride: full_in_cols,
                        src_col_off: (g as i32) * g_in,
                        dst_stride: g_in,
                        dst_col_off: 0,
                    },
                    stream,
                )?;
                linear_forward_fast(
                    &group_weight,
                    sess,
                    DevicePtr::from_buf(&self.d_q_full),
                    DeviceMutPtr::from_buf(&self.d_q_latent),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: self.d_q_latent.as_ptr(),
                        dst: self.d_o_mid.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: g_out,
                        src_stride: g_out,
                        src_col_off: 0,
                        dst_stride: full_out_cols,
                        dst_col_off: (g as i32) * g_out,
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Wave-10 Mega-Fusion (`M <= 8` TP8 `local_o_groups <= 1`, or `M <= 24` TP4 2-group
    /// `local_o_groups == 2`): runs `wo_a -> wo_b` without `shared_stream` events or `concat2`.
    pub(super) fn try_run_fused_wo_ab(
        &self,
        sess: &Session,
        wo_a: &LinearWeight,
        wo_b: &LinearWeight,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let is_tp4_2grp = self.local_o_groups == 2
            && self.local_q_heads == 16
            && self.o_lora_rank == 1024
            && self.wo_a_in_dim == 4096;
        let max_m = if is_tp4_2grp { 24 } else { 8 };
        if (self.local_o_groups > 1 && !is_tp4_2grp) || num_tokens <= 0 || num_tokens > max_m {
            return Ok(false);
        }
        let (Some((c1, s1, bn1, bk1, n1, k1)), Some((c2, s2, bn2, bk2, n2, k2))) =
            (qpn8_fp8(wo_a), qpn8_fp8(wo_b))
        else {
            return Ok(false);
        };
        let shape_ok = if is_tp4_2grp {
            n1 == 2048 && k1 == 4096 && k2 == 2048 && (16 % (bk1 >> 4)) == 0
        } else {
            n1 == k2 && (k1 & 511) == 0 && (n1 & 31) == 0 && n1 <= 1024
        };
        if !shape_ok
            || bn1 != bn2
            || bk1 != bk2
            || (n2 & 31) != 0
            || (bn1 & 31) != 0
            || (bk1 & 15) != 0
        {
            return Ok(false);
        }
        Ok(ops_linear::dense_fp8_qpn8_chain2_m8(
            sess,
            &ops_linear::DenseFp8Qpn8Chain2Args {
                a_fp16: DevicePtr::from_buf(&self.d_attn_out),
                w1_codes: c1,
                w1_scales: s1,
                w2_codes: c2,
                w2_scales: s2,
                mid_fp16: DeviceMutPtr::from_buf(&self.d_o_mid),
                out_fp16: DeviceMutPtr::from_buf(&self.d_block_out_fp16),
                ws_part_fp32: DeviceMutPtr::from_buf(&self.d_workspace),
                ws_bytes: self.d_workspace.len(),
                m: num_tokens,
                k1,
                n1,
                n2,
                block_n: bn1,
                block_k: bk1,
            },
            stream,
        )
        .is_ok())
    }

    /// Fuses DSpark5's `main_norm` (optional, `M <= 8, K = 5120`) + 3 per-layer `wkv` FP8-QPN8
    /// projections (`[count, 5120] -> 3 x [count, 512]`) into ONE Multi-Weight/Multi-Out kernel!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_dspark_fused_3wkv(
        &self,
        sess: &Session,
        wkv: [&LinearWeight; 3],
        out_ptrs: [DeviceMutPtr; 3],
        norm_weight: Option<DevicePtr>,
        count: i32,
        ws_offset: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        if count <= 0 || count > 512 || ws_offset >= self.d_workspace.len() {
            return Ok(false);
        }
        let mut w_codes = [std::ptr::null(); 3];
        let mut w_scales = [std::ptr::null(); 3];
        let mut w_n = [0i32; 3];
        let mut common_k = 0i32;
        let mut common_bn = 0i32;
        let mut common_bk = 0i32;
        for (i, w) in wkv.iter().enumerate() {
            match *w {
                LinearWeight::Fp8 {
                    codes,
                    scales,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    block_n,
                    block_k,
                    n,
                    k,
                } if (*n % 32) == 0
                    && (*k % 128) == 0
                    && (*block_n % 32) == 0
                    && (*block_k % 16) == 0 =>
                {
                    if i == 0 {
                        common_k = *k;
                        common_bn = *block_n;
                        common_bk = *block_k;
                    } else if *k != common_k || *block_n != common_bn || *block_k != common_bk {
                        return Ok(false);
                    }
                    w_codes[i] = codes.as_ptr();
                    w_scales[i] = scales.as_ptr();
                    w_n[i] = *n;
                }
                _ => return Ok(false),
            }
        }
        if norm_weight.is_some() && !(count <= 8 && common_k == 5120) {
            return Ok(false);
        }
        run_fp8_qpn8_ex(
            sess,
            self.d_block_in.as_ptr(),
            &w_codes,
            &w_scales,
            &[
                out_ptrs[0].as_mut_ptr(),
                out_ptrs[1].as_mut_ptr(),
                out_ptrs[2].as_mut_ptr(),
            ],
            &w_n,
            (
                DeviceMutPtr::from_buf_offset(&self.d_workspace, ws_offset),
                self.d_workspace.len() - ws_offset,
            ),
            (count, common_k, common_bn, common_bk),
            norm_weight,
            stream,
        )?;
        Ok(true)
    }
}
