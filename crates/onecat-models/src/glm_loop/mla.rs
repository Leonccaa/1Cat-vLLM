// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 Absorbed 576-Dim MLA (1-RTT LL Fused) + Zero-Copy TopK + DirectPush O-Proj.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatDtype,
    OnecatGemmFp8Qpn8StridedDpDesc, OnecatGemmFp16StridedBatchedDesc, OnecatMlaDcpCombineDesc,
    OnecatMlaDcpLatent576AttnDesc, OnecatMlaLatent576PrepDesc, OnecatMlaRingCommitDesc,
    OnecatQuantLayout, OnecatRmsNormDesc, OnecatStream, Session, stream_wait_event,
};

use crate::blocks::require_comm;
use onecat_weights::LinearWeight;

use super::GlmLoopRank;
use super::types::{
    GLM_IDX_TOPK, GLM_KV_DIM, GLM_LATENT_DIM, GLM_QK_NOPE_DIM, GLM_RMS_EPS, GLM_ROPE_DIM,
    GLM_SWA_WINDOW, GLM_V_DIM, GLM_WIN_RING_LEN, GlmLayer,
};

impl GlmLoopRank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_block(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        layer: &GlmLayer,
        cycle: usize,
        cur_topk_ptr: &mut DevicePtr,
        reuse_owned: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_q_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = self.d_workspace.as_mut_ptr();
        let ws_bytes = self.d_workspace.len();
        let is_cycle1 = cycle > 0 && layer.is_loop;
        let direct_ring_write = i32::from(is_cycle1 && max_q_len <= 16);

        // 1. Q & KV compressed projections (2-kernel DirectPush on TP4 M <= 16).
        self.run_qkv_a_proj(sess, tp_comm, layer, num_tokens, stream)?;

        // 2. Overlap `prep` on `aux_stream` with `w_uk` BMM + `run_indexer_dcp` on `stream`:
        //    - `prep` writes `d_q_full[:, :, 512..576]` (128B aligned) + paged KV / ring cache.
        //    - `w_uk` reads `d_q_b[:, :, 0..192]` and writes `d_q_full[:, :, 0..512]` (disjoint).
        //    - `run_indexer_dcp` touches only `d_normed`/`d_q_latent`/`d_idx_*`/`k_idx_*` (disjoint).
        //    - Reuses `ev_router_done`/`ev_shared_done` (idle during MLA; MoE runs after MLA).
        self.ev_router_done.record(stream)?;
        stream_wait_event(self.aux_stream.raw(), &self.ev_router_done)?;
        let win_ring_ptr = if is_cycle1 {
            layer
                .win_ring_slot
                .map_or(ptr::null_mut(), |s| self.win_ring_fp16[s].as_mut_ptr())
        } else {
            ptr::null_mut()
        };
        ops_mla::attn_mla_latent576_prep_fp16(
            &OnecatMlaLatent576PrepDesc {
                q_rope_in_fp16: self.d_q_b.as_ptr(),
                q_rope_out_fp16: self.d_q_full.as_mut_ptr(),
                kv_a_raw_fp16: self.d_kv_raw.as_ptr(),
                kv_norm_w_fp16: layer.kv_a_layernorm.as_ptr(),
                kv_normed_out_fp16: if is_cycle1 && direct_ring_write == 0 {
                    self.d_kv_normed.as_mut_ptr()
                } else {
                    ptr::null_mut()
                },
                win_ring_fp16: win_ring_ptr,
                c_kv_cache_i8: if is_cycle1 {
                    ptr::null_mut()
                } else {
                    self.c_kv_i8[layer.kv_slot].as_mut_ptr()
                },
                c_kv_scales_fp32: if is_cycle1 {
                    ptr::null_mut()
                } else {
                    DeviceMutPtr::from_buf(&self.c_kv_scales[layer.kv_slot])
                        .as_typed_mut_ptr::<f32>()
                },
                k_rope_cache_fp16: if is_cycle1 {
                    ptr::null_mut()
                } else {
                    self.k_rope_fp16[layer.kv_slot].as_mut_ptr()
                },
                cos_sin_cache: DevicePtr::from_buf(&self.rope_cache).as_typed_ptr::<f32>(),
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                num_q_heads: self.local_q_heads,
                q_in_stride: GLM_QK_NOPE_DIM + GLM_ROPE_DIM,
                q_in_offset: GLM_QK_NOPE_DIM,
                q_out_stride: GLM_KV_DIM,
                q_out_offset: GLM_LATENT_DIM,
                max_position: self.max_rope_pos,
                max_blocks_per_seq,
                block_size: self.block_size,
                win_ring_len: GLM_WIN_RING_LEN,
                dcp_size: self.dcp_size as i32,
                dcp_rank: self.dcp_rank as i32,
                virtual_dummy_block: self.dummy_kv_block,
                phys_dummy_block: self.phys_dummy_kv_block,
                write_paged: i32::from(!is_cycle1),
                direct_ring_write,
                norm_eps: GLM_RMS_EPS,
            },
            self.aux_stream.raw(),
        )?;
        self.ev_shared_done.record(self.aux_stream.raw())?;

        // 3. Absorbed Q_nope projection directly into d_q_full[:, :, 0..512] (zero transpose!).
        ops_linear::gemm_fp16_strided_batched(
            sess,
            &OnecatGemmFp16StridedBatchedDesc {
                a: self.d_q_b.as_ptr(),
                b: layer.w_uk.as_ptr(),
                c: self.d_q_full.as_mut_ptr(),
                stride_a: (GLM_QK_NOPE_DIM + GLM_ROPE_DIM) as i64,
                stride_b: (GLM_LATENT_DIM * GLM_QK_NOPE_DIM) as i64,
                stride_c: GLM_KV_DIM as i64,
                m: num_tokens,
                n: GLM_LATENT_DIM,
                k: GLM_QK_NOPE_DIM,
                lda: self.local_q_heads * (GLM_QK_NOPE_DIM + GLM_ROPE_DIM),
                ldb: GLM_QK_NOPE_DIM,
                ldc: self.local_q_heads * GLM_KV_DIM,
                batch_count: self.local_q_heads,
                alpha: 1.0,
                beta: 0.0,
            },
            stream,
        )?;

        // 4. Zero-copy Indexer TopK tracking:
        //    - Cycle 0 loop full-idx layers write straight into `d_saved_loop_topk[tslot]`.
        //    - Cycle 1 loop full-idx layers point `cur_topk_ptr` straight at `d_saved_loop_topk[tslot]`.
        //    - Shared layers read `*cur_topk_ptr` directly with zero intermediate D2D copies!
        if is_cycle1 {
            if let Some(tslot) = layer.loop_topk_slot {
                *cur_topk_ptr = DevicePtr::from_buf(&self.d_saved_loop_topk[tslot]);
            }
        } else if let (Some(idx), Some(idx_slot)) = (layer.indexer.as_ref(), layer.idx_slot) {
            let topk_dst = if let Some(tslot) = layer.loop_topk_slot {
                DeviceMutPtr::from_buf(&self.d_saved_loop_topk[tslot])
            } else {
                DeviceMutPtr::from_buf(&self.d_cur_topk)
            };
            self.run_indexer_dcp(
                sess,
                tp_comm,
                idx,
                idx_slot,
                topk_dst,
                reuse_owned,
                num_seqs,
                num_tokens,
                max_kv_len,
                max_blocks_per_seq,
                stream,
            )?;
            *cur_topk_ptr = topk_dst.as_const();
        }
        let active_topk_ptr = *cur_topk_ptr;

        // 5. Join `prep` (`d_q_full[:, :, 512..576]` + KV/ring writes), then run MLA attention.
        stream_wait_event(stream, &self.ev_shared_done)?;
        self.run_latent576_attn_dcp(
            sess,
            tp_comm,
            layer,
            is_cycle1,
            direct_ring_write != 0,
            active_topk_ptr,
            num_tokens,
            max_blocks_per_seq,
            stream,
        )?;

        // 6. Commit Cycle-1 prefill ring tail when max_q_len > 16.
        if is_cycle1
            && direct_ring_write == 0
            && let Some(ws) = layer.win_ring_slot
        {
            ops_mla::attn_mla_ring576_commit_fp16(
                &OnecatMlaRingCommitDesc {
                    kv_normed_fp16: self.d_kv_normed.as_ptr(),
                    win_ring_fp16: self.win_ring_fp16[ws].as_mut_ptr(),
                    query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                        .as_typed_ptr::<i32>(),
                    state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots)
                        .as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    num_seqs,
                    window_size: GLM_SWA_WINDOW,
                    win_ring_len: GLM_WIN_RING_LEN,
                },
                stream,
            )?;
        }

        // 7. Absorbed V projection: o_latent [M, H_loc, 512] @ w_uv [H_loc, 256, 512]^T -> [M, H_loc*256].
        ops_linear::gemm_fp16_strided_batched(
            sess,
            &OnecatGemmFp16StridedBatchedDesc {
                a: self.d_o_latent.as_ptr(),
                b: layer.w_uv.as_ptr(),
                c: self.attn_out_ptr().as_mut_ptr(),
                stride_a: GLM_LATENT_DIM as i64,
                stride_b: (GLM_V_DIM * GLM_LATENT_DIM) as i64,
                stride_c: GLM_V_DIM as i64,
                m: num_tokens,
                n: GLM_V_DIM,
                k: GLM_LATENT_DIM,
                lda: self.local_q_heads * GLM_LATENT_DIM,
                ldb: GLM_LATENT_DIM,
                ldc: self.local_q_heads * GLM_V_DIM,
                batch_count: self.local_q_heads,
                alpha: 1.0,
                beta: 0.0,
            },
            stream,
        )?;

        // 8. Output projection + Fused TP4 DirectPush (`M <= 16`) or AllReduce + Residual + RMSNorm.
        if self.tp_size == 4
            && num_tokens > 0
            && num_tokens <= 16
            && self.hidden_size == 6144
            && let LinearWeight::Fp8 {
                codes,
                scales,
                layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                block_n: 1,
                n: 6144,
                k: 4096,
                ..
            } = layer.o_proj
            && let Some(c) = tp_comm
            && c.has_nvlink_p2p()
        {
            let dp_res = ops_linear::gemm_fp8_qpn8_strided_dp(
                c,
                &OnecatGemmFp8Qpn8StridedDpDesc {
                    qpn8_codes: codes.as_ptr(),
                    w_scales: scales.as_typed_ptr::<f32>(),
                    input_fp16: self.attn_out_ptr().as_ptr(),
                    local_out_fp16: self.d_normed.as_mut_ptr(),
                    m: num_tokens,
                    n: 6144,
                    k: 4096,
                    lda: 4096,
                    col_off: 0,
                },
                stream,
            );
            if dp_res.is_ok() {
                return ops_comm::push_1stage_rms_norm_fp16(
                    c,
                    &OnecatCommRmsNormDesc {
                        hidden_inout: self.d_normed.as_mut_ptr(),
                        residual_inout: self.d_hidden.as_mut_ptr(),
                        norm_weight: layer.post_attention_layernorm.as_ptr(),
                        k16_output: ptr::null_mut(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        eps: GLM_RMS_EPS,
                        gemma_style: false,
                        recv_only: true,
                    },
                    stream,
                );
            }
        }

        let o_dst = if self.tp_size > 1 {
            self.d_normed.as_mut_ptr()
        } else {
            self.d_block_out.as_mut_ptr()
        };
        layer.o_proj.forward(
            sess,
            self.attn_out_ptr().as_ptr(),
            o_dst,
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        self.allreduce_add_rmsnorm(tp_comm, layer.post_attention_layernorm, num_tokens, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_latent576_attn_dcp(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        layer: &GlmLayer,
        is_cycle1: bool,
        direct_ring_write: bool,
        topk_ptr: DevicePtr,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let dcp = self.dcp_size.max(1);
        let dcp_comm = self.dcp_comm.as_ref().or(tp_comm);
        let total = num_tokens as usize;
        let q_row_elems = (self.local_q_heads as usize) * (GLM_KV_DIM as usize);
        let o_row_elems = (self.local_q_heads as usize) * (GLM_LATENT_DIM as usize);
        let win_ring_ptr = if is_cycle1 {
            layer
                .win_ring_slot
                .map_or(ptr::null(), |s| self.win_ring_fp16[s].as_ptr())
        } else {
            ptr::null()
        };
        let kv_cur_ptr = if is_cycle1 && !direct_ring_write {
            self.d_kv_normed.as_ptr()
        } else {
            ptr::null()
        };

        if dcp == 4
            && self.local_q_heads == 16
            && total > 0
            && total <= 28
            && kv_cur_ptr.is_null()
            && let Some(c) = dcp_comm
        {
            let fixed_o_bytes = (self.dcp_chunk_rows * o_row_elems * 2).next_multiple_of(256);
            let fixed_lse_bytes =
                (self.dcp_chunk_rows * (self.local_q_heads as usize) * 4).next_multiple_of(256);
            let fixed_stride = (fixed_o_bytes + fixed_lse_bytes) as i64;
            let attn_desc = OnecatMlaDcpLatent576AttnDesc {
                q_fp16: self.d_q_full.as_ptr(),
                win_ring_fp16: win_ring_ptr,
                kv_cur_fp16: kv_cur_ptr,
                c_kv_cache_i8: self.c_kv_i8[layer.kv_slot].as_ptr(),
                c_kv_scales_fp32: DevicePtr::from_buf(&self.c_kv_scales[layer.kv_slot])
                    .as_typed_ptr::<f32>(),
                k_rope_cache_fp16: self.k_rope_fp16[layer.kv_slot].as_ptr(),
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                    .as_typed_ptr::<i32>(),
                state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                topk_indices: topk_ptr.as_typed_ptr::<i32>(),
                out_local_fp16: self.d_o_a2a.as_mut_ptr(),
                lse_local_fp32: DeviceMutPtr::from_buf_offset(&self.d_o_a2a, fixed_o_bytes)
                    .as_typed_mut_ptr::<f32>(),
                workspace: self.d_workspace.as_mut_ptr(),
                workspace_bytes: self.d_workspace.len(),
                peer_stride_bytes: fixed_stride,
                num_tokens,
                token_offset: 0,
                local_q_heads: self.local_q_heads,
                max_blocks_per_seq,
                block_size: self.block_size,
                window_size: if is_cycle1 { GLM_SWA_WINDOW } else { 0 },
                win_ring_len: GLM_WIN_RING_LEN,
                topk: GLM_IDX_TOPK,
                dcp_size: 4,
                dcp_rank: self.dcp_rank as i32,
                virtual_dummy_block: self.dummy_kv_block,
                phys_dummy_block: self.phys_dummy_kv_block,
                softmax_scale: self.softmax_scale,
            };
            let combine_desc = OnecatMlaDcpCombineDesc {
                out_partials_fp16: self.d_o_a2a.as_ptr(),
                lse_partials_fp32: DevicePtr::from_buf_offset(&self.d_o_a2a, fixed_o_bytes)
                    .as_typed_ptr::<f32>(),
                attn_sink_fp32: ptr::null(),
                cos_sin_cache: ptr::null(),
                positions: ptr::null(),
                out_fp16: self.d_o_latent.as_mut_ptr(),
                peer_stride_bytes: fixed_stride,
                num_tokens,
                num_q_heads: self.local_q_heads,
                head_dim: GLM_LATENT_DIM,
                num_shards: 4,
                max_position: self.max_rope_pos,
                group2_layout: 0,
                out_group_stride_tokens: 0,
                out_token_offset: 0,
            };
            if total <= 20
                && ops_mla::attn_mla_dcp_latent576_ll_fused(
                    sess,
                    c,
                    &attn_desc,
                    &combine_desc,
                    stream,
                )
                .is_ok()
            {
                return Ok(());
            }
            if ops_mla::attn_mla_dcp_latent576_p2p(sess, c, &attn_desc, stream).is_ok() {
                return ops_mla::attn_mla_dcp_combine_invrope(&combine_desc, stream);
            }
        }

        let fixed_o_bytes = (self.dcp_chunk_rows * o_row_elems * 2).next_multiple_of(256);
        let fixed_lse_bytes =
            (self.dcp_chunk_rows * (self.local_q_heads as usize) * 4).next_multiple_of(256);
        let fixed_stride = (fixed_o_bytes + fixed_lse_bytes) as i64;

        let mut off = 0usize;
        while off < total {
            let cur = (total - off).min(self.dcp_chunk_rows);
            let cur_i32 = cur as i32;
            let o_chunk_dst =
                DeviceMutPtr::from_buf_offset(&self.d_o_latent, off * o_row_elems * 2);
            let topk_chunk = topk_ptr.byte_add(off * (GLM_IDX_TOPK as usize) * 4);

            if dcp == 4
                && self.local_q_heads == 16
                && cur >= 40
                && let Some(c) = dcp_comm
                && c.has_nvlink_p2p()
            {
                ops_mla::attn_mla_dcp_latent576_p2p(
                    sess,
                    c,
                    &OnecatMlaDcpLatent576AttnDesc {
                        q_fp16: self.d_q_full.as_ptr(),
                        win_ring_fp16: win_ring_ptr,
                        kv_cur_fp16: kv_cur_ptr,
                        c_kv_cache_i8: self.c_kv_i8[layer.kv_slot].as_ptr(),
                        c_kv_scales_fp32: DevicePtr::from_buf(&self.c_kv_scales[layer.kv_slot])
                            .as_typed_ptr::<f32>(),
                        k_rope_cache_fp16: self.k_rope_fp16[layer.kv_slot].as_ptr(),
                        block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                            .as_typed_ptr::<i32>(),
                        token_to_seq: DevicePtr::from_buf_offset(
                            &self.step_io.d_token_to_seq,
                            off * 4,
                        )
                        .as_typed_ptr::<i32>(),
                        query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                            .as_typed_ptr::<i32>(),
                        state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots)
                            .as_typed_ptr::<i32>(),
                        positions: DevicePtr::from_buf(&self.step_io.d_positions)
                            .as_typed_ptr::<i32>(),
                        topk_indices: topk_chunk.as_typed_ptr::<i32>(),
                        out_local_fp16: self.d_o_a2a.as_mut_ptr(),
                        lse_local_fp32: DeviceMutPtr::from_buf_offset(&self.d_o_a2a, fixed_o_bytes)
                            .as_typed_mut_ptr::<f32>(),
                        workspace: self.d_workspace.as_mut_ptr(),
                        workspace_bytes: self.d_workspace.len(),
                        peer_stride_bytes: fixed_stride,
                        num_tokens: cur_i32,
                        token_offset: off as i32,
                        local_q_heads: self.local_q_heads,
                        max_blocks_per_seq,
                        block_size: self.block_size,
                        window_size: if is_cycle1 { GLM_SWA_WINDOW } else { 0 },
                        win_ring_len: GLM_WIN_RING_LEN,
                        topk: GLM_IDX_TOPK,
                        dcp_size: 4,
                        dcp_rank: self.dcp_rank as i32,
                        virtual_dummy_block: self.dummy_kv_block,
                        phys_dummy_block: self.phys_dummy_kv_block,
                        softmax_scale: self.softmax_scale,
                    },
                    stream,
                )?;
                ops_mla::attn_mla_dcp_combine_invrope(
                    &OnecatMlaDcpCombineDesc {
                        out_partials_fp16: self.d_o_a2a.as_ptr(),
                        lse_partials_fp32: DevicePtr::from_buf_offset(&self.d_o_a2a, fixed_o_bytes)
                            .as_typed_ptr::<f32>(),
                        attn_sink_fp32: ptr::null(),
                        cos_sin_cache: ptr::null(),
                        positions: ptr::null(),
                        out_fp16: o_chunk_dst.as_mut_ptr(),
                        peer_stride_bytes: fixed_stride,
                        num_tokens: cur_i32,
                        num_q_heads: self.local_q_heads,
                        head_dim: GLM_LATENT_DIM,
                        num_shards: 4,
                        max_position: self.max_rope_pos,
                        group2_layout: 0,
                        out_group_stride_tokens: 0,
                        out_token_offset: 0,
                    },
                    stream,
                )?;
                off += cur;
                continue;
            }

            let q_chunk = DevicePtr::from_buf_offset(&self.d_q_full, off * q_row_elems * 2);

            let (q_in_ptr, out_ptr, lse_ptr, peer_stride_bytes) = if dcp > 1 {
                let c = require_comm(dcp_comm, "GLM-5.4 MLA Q all_gather")?;
                ops_comm::all_gather(
                    c,
                    q_chunk,
                    DeviceMutPtr::from_buf(&self.d_q_ag),
                    cur * q_row_elems,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                let o_bytes = (cur * o_row_elems * 2).next_multiple_of(256);
                let lse_bytes = (cur * (self.local_q_heads as usize) * 4).next_multiple_of(256);
                let p_stride = o_bytes + lse_bytes;
                (
                    self.d_q_ag.as_ptr(),
                    self.o_peer_ptr().as_mut_ptr(),
                    DeviceMutPtr::from_buf_offset(&self.d_q_b, o_bytes).as_typed_mut_ptr::<f32>(),
                    p_stride as i64,
                )
            } else {
                (
                    q_chunk.as_ptr(),
                    o_chunk_dst.as_mut_ptr(),
                    ptr::null_mut(),
                    0i64,
                )
            };

            ops_mla::attn_mla_dcp_latent576(
                sess,
                &OnecatMlaDcpLatent576AttnDesc {
                    q_fp16: q_in_ptr,
                    win_ring_fp16: win_ring_ptr,
                    kv_cur_fp16: kv_cur_ptr,
                    c_kv_cache_i8: self.c_kv_i8[layer.kv_slot].as_ptr(),
                    c_kv_scales_fp32: DevicePtr::from_buf(&self.c_kv_scales[layer.kv_slot])
                        .as_typed_ptr::<f32>(),
                    k_rope_cache_fp16: self.k_rope_fp16[layer.kv_slot].as_ptr(),
                    block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                        .as_typed_ptr::<i32>(),
                    token_to_seq: DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, off * 4)
                        .as_typed_ptr::<i32>(),
                    query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                        .as_typed_ptr::<i32>(),
                    state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots)
                        .as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    topk_indices: topk_chunk.as_typed_ptr::<i32>(),
                    out_local_fp16: out_ptr,
                    lse_local_fp32: lse_ptr,
                    workspace: self.d_workspace.as_mut_ptr(),
                    workspace_bytes: self.d_workspace.len(),
                    peer_stride_bytes,
                    num_tokens: cur_i32,
                    token_offset: off as i32,
                    local_q_heads: self.local_q_heads,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    window_size: if is_cycle1 { GLM_SWA_WINDOW } else { 0 },
                    win_ring_len: GLM_WIN_RING_LEN,
                    topk: GLM_IDX_TOPK,
                    dcp_size: dcp as i32,
                    dcp_rank: self.dcp_rank as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.phys_dummy_kv_block,
                    softmax_scale: self.softmax_scale,
                },
                stream,
            )?;

            if dcp > 1 {
                let c = require_comm(dcp_comm, "GLM-5.4 MLA O/LSE all_to_all")?;
                let o_bytes = (cur * o_row_elems * 2).next_multiple_of(256);
                let p_stride = peer_stride_bytes as usize;
                ops_comm::all_to_all(
                    c,
                    self.o_peer_ptr().as_const(),
                    DeviceMutPtr::from_buf(&self.d_o_a2a),
                    p_stride / 2,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                ops_mla::attn_mla_dcp_combine_invrope(
                    &OnecatMlaDcpCombineDesc {
                        out_partials_fp16: self.d_o_a2a.as_ptr(),
                        lse_partials_fp32: DevicePtr::from_buf_offset(&self.d_o_a2a, o_bytes)
                            .as_typed_ptr::<f32>(),
                        attn_sink_fp32: ptr::null(),
                        cos_sin_cache: ptr::null(),
                        positions: ptr::null(),
                        out_fp16: o_chunk_dst.as_mut_ptr(),
                        peer_stride_bytes,
                        num_tokens: cur_i32,
                        num_q_heads: self.local_q_heads,
                        head_dim: GLM_LATENT_DIM,
                        num_shards: dcp as i32,
                        max_position: self.max_rope_pos,
                        group2_layout: 0,
                        out_group_stride_tokens: 0,
                        out_token_offset: 0,
                    },
                    stream,
                )?;
            }
            off += cur;
        }
        Ok(())
    }

    pub(super) fn allreduce_add_rmsnorm(
        &self,
        tp_comm: Option<&Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.tp_size > 1 {
            let c = require_comm(tp_comm, "GLM-5.4 allreduce_add_rmsnorm")?;
            ops_comm::all_reduce_rms_norm_fp16(
                c,
                &OnecatCommRmsNormDesc {
                    hidden_inout: self.d_normed.as_mut_ptr(),
                    residual_inout: self.d_hidden.as_mut_ptr(),
                    norm_weight: norm_weight.as_ptr(),
                    k16_output: ptr::null_mut(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: GLM_RMS_EPS,
                    gemma_style: false,
                    recv_only: false,
                },
                stream,
            )
        } else {
            ops_norm::fused_add_rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.d_block_out.as_ptr(),
                    residual_inout: self.d_hidden.as_mut_ptr(),
                    weight: norm_weight.as_ptr(),
                    output: self.d_normed.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: GLM_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )
        }
    }
}
