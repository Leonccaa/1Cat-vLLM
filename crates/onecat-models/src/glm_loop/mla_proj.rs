// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 MLA QKV Projection & Hadamard DSA Indexer Helpers (`qkv_a_sharded` DirectPush & 65.5K DSA Indexer).

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCommQkvRecvSplitRmsNormDesc, OnecatDtype,
    OnecatGemmFp8Qpn8StridedDpDesc, OnecatGemmFp16Desc, OnecatMlaDcpTopkCoalDesc,
    OnecatMlaIdxHadamardPrepDesc, OnecatMlaIdxWkWprojDesc, OnecatMlaIndexInt8Desc,
    OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatQuantLayout, OnecatRmsNormDesc,
    OnecatSliceCopyDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;
use onecat_weights::LinearWeight;

use super::GlmLoopRank;
use super::types::{
    GLM_IDX_DIM, GLM_IDX_HEADS, GLM_IDX_TOPK, GLM_IDX_WEIGHT_SCALE, GLM_KV_DIM, GLM_RMS_EPS,
    GlmIndexerWeights, GlmLayer,
};

impl GlmLoopRank {
    /// Executes Q & KV compressed projections (`q_a_proj + q_a_layernorm + q_b_proj + kv_a_proj`),
    /// using the 2-kernel fused `qkv_a_sharded` DirectPush path for TP4 `M <= 16` (`2624` cols),
    /// falling back to the 5-kernel K-sharded path for `M > 16` or unsharded projections.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qkv_a_proj(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        layer: &GlmLayer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = self.d_workspace.as_mut_ptr();
        let ws_bytes = self.d_workspace.len();
        if let Some((ref qkv_a, _)) = layer.qkv_a_sharded {
            if self.tp_size == 4
                && num_tokens > 0
                && num_tokens <= 16
                && self.q_lora_rank == 2048
                && GLM_KV_DIM == 576
                && let LinearWeight::Fp8 {
                    codes,
                    scales,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    block_n: 1,
                    n,
                    k,
                    ..
                } = *qkv_a
                && n == 2624
                && let Some(c) = tp_comm
                && c.has_nvlink_p2p()
            {
                let dp_res = ops_linear::gemm_fp8_qpn8_strided_dp(
                    c,
                    &OnecatGemmFp8Qpn8StridedDpDesc {
                        qpn8_codes: codes.as_ptr(),
                        w_scales: scales.as_typed_ptr::<f32>(),
                        input_fp16: self.d_normed.as_ptr(),
                        local_out_fp16: self.d_block_out.as_mut_ptr(),
                        m: num_tokens,
                        n,
                        k,
                        lda: self.hidden_size,
                        col_off: (self.rank as i32) * k,
                    },
                    stream,
                );
                if dp_res.is_ok() {
                    ops_comm::comm_1stage_qkv_recv_split_rmsnorm_fp16(
                        c,
                        &OnecatCommQkvRecvSplitRmsNormDesc {
                            local_in_fp16: self.d_block_out.as_ptr(),
                            q_norm_weight_fp16: layer.q_a_layernorm.as_ptr(),
                            out_q_latent_fp16: self.d_q_latent.as_mut_ptr(),
                            out_kv_raw_fp16: self.d_kv_raw.as_mut_ptr(),
                            num_tokens,
                            q_lora_rank: self.q_lora_rank,
                            kv_dim: GLM_KV_DIM,
                            eps: GLM_RMS_EPS,
                        },
                        stream,
                    )?;
                    return layer.q_b_proj.forward(
                        sess,
                        self.d_q_latent.as_ptr(),
                        self.d_q_b.as_mut_ptr(),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    );
                }
            }

            let k_local = self.hidden_size / (self.tp_size as i32);
            let n_fused = self.q_lora_rank + GLM_KV_DIM;
            let c = require_comm(tp_comm, "GLM-5.4 qkv_a_sharded all_reduce")?;
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: self.d_normed.as_ptr(),
                    dst: self.d_q_latent.as_mut_ptr(),
                    num_rows: num_tokens,
                    copy_cols: k_local,
                    src_stride: self.hidden_size,
                    src_col_off: (self.rank as i32) * k_local,
                    dst_stride: k_local,
                    dst_col_off: 0,
                },
                stream,
            )?;
            qkv_a.forward(
                sess,
                self.d_q_latent.as_ptr(),
                self.d_q_b.as_mut_ptr(),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_comm::all_reduce(
                c,
                DevicePtr::from_buf(&self.d_q_b),
                DeviceMutPtr::from_buf(&self.d_q_b),
                (num_tokens as usize) * (n_fused as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: self.d_q_b.as_ptr(),
                    out0: self.d_q_latent.as_mut_ptr(),
                    out1: self.d_kv_raw.as_mut_ptr(),
                    out2: ptr::null_mut(),
                    out3: ptr::null_mut(),
                    num_tokens,
                    d0: self.q_lora_rank,
                    d1: GLM_KV_DIM,
                    d2: 0,
                    d3: 0,
                },
                stream,
            )?;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.d_q_latent.as_ptr(),
                    weight: layer.q_a_layernorm.as_ptr(),
                    output: self.d_q_latent.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.q_lora_rank,
                    eps: GLM_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
            return layer.q_b_proj.forward(
                sess,
                self.d_q_latent.as_ptr(),
                self.d_q_b.as_mut_ptr(),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            );
        }

        layer.q_a_proj.forward(
            sess,
            self.d_normed.as_ptr(),
            self.d_q_latent.as_mut_ptr(),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_q_latent.as_ptr(),
                weight: layer.q_a_layernorm.as_ptr(),
                output: self.d_q_latent.as_mut_ptr(),
                num_tokens,
                hidden_size: self.q_lora_rank,
                eps: GLM_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;
        layer.q_b_proj.forward(
            sess,
            self.d_q_latent.as_ptr(),
            self.d_q_b.as_mut_ptr(),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        layer.kv_a_proj.forward(
            sess,
            self.d_normed.as_ptr(),
            self.d_kv_raw.as_mut_ptr(),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }

    /// Runs 32-head x 128-dim Hadamard DSA Indexer writing Top-2048 indices directly into `topk_dst`.
    /// Uses fused FP8 `wk + weights_proj` (`M <= 16`), `reuse_owned` (`0x10`) across full-indexer
    /// layers, and 2-kernel Coalesced-DP TopK on DCP4 (`cur <= 20`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_indexer_dcp(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        idx: &GlmIndexerWeights,
        idx_slot: usize,
        topk_dst: DeviceMutPtr,
        reuse_owned: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = self.d_workspace.as_mut_ptr();
        let ws_bytes = self.d_workspace.len();

        let used_fused_wk_wproj = if num_tokens > 0
            && num_tokens <= 16
            && self.hidden_size == 6144
            && let LinearWeight::Fp8 {
                codes,
                scales,
                layout:
                    OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
                    | OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
                block_n: 1,
                block_k,
                n: 128,
                k: 6144,
            } = idx.wk
            && block_k >= 6144
        {
            ops_mla::attn_mla_idx_wk_wproj_fused_fp8(
                &OnecatMlaIdxWkWprojDesc {
                    normed_fp16: self.d_normed.as_ptr(),
                    wk_fp8_codes: codes.as_ptr(),
                    wk_scales: scales.as_typed_ptr::<f32>(),
                    wproj_fp16: idx.weights_proj.as_ptr(),
                    out_wk_fp16: self.d_idx_k.as_mut_ptr(),
                    out_weights_fp32: DeviceMutPtr::from_buf(&self.d_idx_w_fp32)
                        .as_typed_mut_ptr::<f32>(),
                    workspace: ws_ptr,
                    workspace_bytes: ws_bytes,
                    num_tokens,
                    k: self.hidden_size,
                    n_wk: GLM_IDX_DIM,
                    n_wproj: GLM_IDX_HEADS,
                    weight_scale: GLM_IDX_WEIGHT_SCALE,
                },
                stream,
            )
            .is_ok()
        } else {
            false
        };

        if !used_fused_wk_wproj {
            idx.wk.forward(
                sess,
                self.d_normed.as_ptr(),
                self.d_idx_k.as_mut_ptr(),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        idx.wq_b.forward(
            sess,
            self.d_q_latent.as_ptr(),
            self.idx_q_ptr().as_mut_ptr(),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        if !used_fused_wk_wproj {
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_normed.as_ptr(),
                    b: idx.weights_proj.as_ptr(),
                    c: self.d_idx_w_fp16.as_mut_ptr(),
                    m: num_tokens,
                    n: GLM_IDX_HEADS,
                    k: self.hidden_size,
                    alpha: 1.0,
                    beta: 0.0,
                    ..Default::default()
                },
                stream,
            )?;
        }

        ops_mla::attn_mla_idx_prep_hadamard_fp16(
            &OnecatMlaIdxHadamardPrepDesc {
                q_inout_fp16: self.idx_q_ptr().as_mut_ptr(),
                k_raw_fp16: self.d_idx_k.as_ptr(),
                k_norm_weight_fp16: idx.k_norm_w.as_ptr(),
                k_norm_bias_fp16: idx.k_norm_b.as_ptr(),
                weights_raw_fp16: if used_fused_wk_wproj {
                    ptr::null()
                } else {
                    self.d_idx_w_fp16.as_ptr()
                },
                k_cache_i8: self.k_idx_i8[idx_slot].as_mut_ptr(),
                k_scales_fp32: DeviceMutPtr::from_buf(&self.k_idx_scales[idx_slot])
                    .as_typed_mut_ptr::<f32>(),
                q_weights_out_fp32: if used_fused_wk_wproj {
                    ptr::null_mut()
                } else {
                    DeviceMutPtr::from_buf(&self.d_idx_w_fp32).as_typed_mut_ptr::<f32>()
                },
                cos_sin_cache: DevicePtr::from_buf(&self.rope_cache).as_typed_ptr::<f32>(),
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                idx_heads: GLM_IDX_HEADS,
                max_position: self.max_rope_pos,
                max_blocks_per_seq,
                block_size: self.block_size,
                dcp_size: self.dcp_size as i32,
                dcp_rank: self.dcp_rank as i32,
                virtual_dummy_block: self.dummy_kv_block,
                phys_dummy_block: self.phys_dummy_kv_block,
                norm_eps: 1e-6,
                weights_scale: GLM_IDX_WEIGHT_SCALE,
            },
            stream,
        )?;

        let dcp = self.dcp_size.max(1);
        let dcp_comm = self.dcp_comm.as_ref().or(tp_comm);
        let max_keys = max_kv_len.min(max_blocks_per_seq * self.block_size).max(1) as usize;
        let score_stride = if dcp == 1 {
            max_keys.next_multiple_of(64).min(self.idx_score_stride)
        } else {
            let est = if max_keys <= 16_384 {
                max_keys
            } else {
                (max_keys / dcp + max_keys / 4 + 2048).min(max_keys)
            };
            est.next_multiple_of(64).min(self.idx_score_stride)
        };
        let chunk = self.idx_score_chunk_rows.min(
            (self.d_idx_scores.len() / 2)
                .checked_div(score_stride)
                .unwrap_or(1)
                .max(1),
        );
        let total = num_tokens as usize;
        let q_row_bytes = (GLM_IDX_HEADS as usize) * (GLM_IDX_DIM as usize) * 2;
        let w_row_bytes = (GLM_IDX_HEADS as usize) * 4;
        let use_ll_u64 =
            dcp == 4 && dcp_comm.is_some_and(|c| c.has_nvlink_p2p() && c.world_size() == 4);

        let mut off = 0usize;
        while off < total {
            let cur = (total - off).min(chunk);
            let cur_i32 = cur as i32;
            let q_is_ag_layout = if reuse_owned || off > 0 { 0x10 } else { 0 };
            ops_mla::attn_mla_index_score_int8_dcp(
                sess,
                &OnecatMlaIndexInt8Desc {
                    q_idx_fp16: DevicePtr::from_buf_offset(&self.d_o_latent, off * q_row_bytes)
                        .as_ptr(),
                    k_idx_cache_i8: self.k_idx_i8[idx_slot].as_ptr(),
                    k_idx_scales_fp32: DevicePtr::from_buf(&self.k_idx_scales[idx_slot])
                        .as_typed_ptr::<f32>(),
                    q_weights_fp32: DevicePtr::from_buf_offset(
                        &self.d_idx_w_fp32,
                        off * w_row_bytes,
                    )
                    .as_typed_ptr::<f32>(),
                    block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                        .as_typed_ptr::<i32>(),
                    token_to_seq: DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, off * 4)
                        .as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf_offset(&self.step_io.d_positions, off * 4)
                        .as_typed_ptr::<i32>(),
                    cand_blocks: ptr::null(),
                    out_scores_fp16: self.d_idx_scores.as_mut_ptr(),
                    out_blk_max_fp16: ptr::null_mut(),
                    out_owned_lb: DeviceMutPtr::from_buf(&self.d_idx_owned_lb)
                        .as_typed_mut_ptr::<i32>(),
                    out_owned_counts: DeviceMutPtr::from_buf(&self.d_idx_owned_counts)
                        .as_typed_mut_ptr::<i32>(),
                    num_seqs,
                    num_rows: cur_i32,
                    idx_heads: GLM_IDX_HEADS,
                    page_size_comp: self.block_size,
                    max_blocks_per_seq,
                    max_owned_blocks: self.max_owned_blocks as i32,
                    ratio: 1,
                    max_comp_len: max_keys as i32,
                    score_stride: score_stride as i32,
                    num_cand_blocks: 0,
                    dcp_size: dcp as i32,
                    dcp_rank: self.dcp_rank as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.phys_dummy_kv_block,
                    q_is_ag_layout,
                },
                stream,
            )?;

            let topk_out = topk_dst.byte_add(off * (GLM_IDX_TOPK as usize) * 4);
            let used_coal = if dcp == 4
                && cur_i32 <= 20
                && self.block_size == 16
                && GLM_IDX_TOPK == 2048
                && let Some(c) = dcp_comm
            {
                ops_mla::attn_mla_index_topk_dcp_coal(
                    c,
                    &OnecatMlaDcpTopkCoalDesc {
                        scores_fp16: self.d_idx_scores.as_ptr(),
                        token_to_seq: DevicePtr::from_buf_offset(
                            &self.step_io.d_token_to_seq,
                            off * 4,
                        )
                        .as_typed_ptr::<i32>(),
                        positions: DevicePtr::from_buf_offset(&self.step_io.d_positions, off * 4)
                            .as_typed_ptr::<i32>(),
                        owned_lb: DevicePtr::from_buf(&self.d_idx_owned_lb).as_typed_ptr::<i32>(),
                        owned_counts: DevicePtr::from_buf(&self.d_idx_owned_counts)
                            .as_typed_ptr::<i32>(),
                        local_pairs_u64: DeviceMutPtr::from_buf(&self.d_idx_pairs_local)
                            .as_typed_mut_ptr::<u64>(),
                        scratch_buf: self.d_idx_topk_coal_scratch.as_mut_ptr(),
                        scratch_bytes: self.d_idx_topk_coal_scratch.len(),
                        out_topk_i32: topk_out.as_typed_mut_ptr::<i32>(),
                        num_rows: cur_i32,
                        score_stride: score_stride as i32,
                        max_owned_blocks: self.max_owned_blocks as i32,
                        block_size: self.block_size,
                        topk: GLM_IDX_TOPK,
                    },
                    stream,
                )
                .is_ok()
            } else {
                false
            };

            if !used_coal {
                ops_mla::attn_mla_index_topk_local(
                    &OnecatMlaTopkLocalDesc {
                        scores_fp16: self.d_idx_scores.as_ptr(),
                        token_to_seq: DevicePtr::from_buf_offset(
                            &self.step_io.d_token_to_seq,
                            off * 4,
                        )
                        .as_typed_ptr::<i32>(),
                        positions: DevicePtr::from_buf_offset(&self.step_io.d_positions, off * 4)
                            .as_typed_ptr::<i32>(),
                        owned_lb: DevicePtr::from_buf(&self.d_idx_owned_lb).as_typed_ptr::<i32>(),
                        owned_counts: DevicePtr::from_buf(&self.d_idx_owned_counts)
                            .as_typed_ptr::<i32>(),
                        cand_blocks: ptr::null(),
                        out_topk_i32: if dcp == 1 {
                            topk_out.as_typed_mut_ptr::<i32>()
                        } else {
                            ptr::null_mut()
                        },
                        out_pairs_u64: if dcp > 1 {
                            DeviceMutPtr::from_buf(&self.d_idx_pairs_local)
                                .as_typed_mut_ptr::<u64>()
                        } else {
                            ptr::null_mut()
                        },
                        num_rows: cur_i32,
                        score_stride: score_stride as i32,
                        max_owned_blocks: self.max_owned_blocks as i32,
                        page_size_comp: self.block_size,
                        ratio: 1,
                        elem_group_size: 1,
                        num_cand_blocks: 0,
                        topk: GLM_IDX_TOPK,
                    },
                    stream,
                )?;

                if dcp > 1 {
                    let c = require_comm(dcp_comm, "GLM-5.4 indexer topk all_gather")?;
                    let count_u64 = cur * (GLM_IDX_TOPK as usize);
                    if use_ll_u64 && cur <= 16 {
                        ops_mla::attn_mla_dcp_ll_all_gather_u64(
                            c,
                            DevicePtr::from_buf(&self.d_idx_pairs_local),
                            DeviceMutPtr::from_buf(&self.d_idx_pairs_ag),
                            count_u64 as i32,
                            stream,
                        )?;
                    } else {
                        ops_comm::all_gather(
                            c,
                            DevicePtr::from_buf(&self.d_idx_pairs_local),
                            DeviceMutPtr::from_buf(&self.d_idx_pairs_ag),
                            count_u64 * 2,
                            OnecatDtype::ONECAT_DTYPE_FP32,
                            stream,
                        )?;
                    }
                    ops_mla::attn_mla_index_topk_merge(
                        &OnecatMlaTopkMergeDesc {
                            gathered_pairs_u64: DevicePtr::from_buf(&self.d_idx_pairs_ag)
                                .as_typed_ptr::<u64>(),
                            out_topk_i32: topk_out.as_typed_mut_ptr::<i32>(),
                            num_rows: cur_i32,
                            dcp_size: dcp as i32,
                            topk: GLM_IDX_TOPK,
                            sort_ascending: 0,
                        },
                        stream,
                    )?;
                }
            }
            off += cur;
        }
        Ok(())
    }
}
