// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 DCP-Sharded INT8 MLA Indexer (Mode A / Layer-20 Pruning Mode B)
// and DCP-Sharded FP16 Window Ring + INT8 Group-64 MLA Attention + LSE/InvRoPE Combine.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc,
    OnecatMlaDcpCombineDesc, OnecatMlaDcpInt8AttnDesc, OnecatMlaIndexInt8Desc,
    OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatRopeTailDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::types::{
    DSV41_CAND_SOURCE_LAYER, DSV41_CAND_TOPK_BLOCKS, DSV41_DCP_CHUNK_ROWS, DSV41_SLIDING_WINDOW,
    DSV41_WIN_RING_LEN, DeepseekV41Layer, MlaIndexerWeights, dsv41_uses_cand_pruning,
    linear_forward_fast,
};

impl DeepseekV41Rank {
    fn fork_shared(
        &self,
        stream: OnecatStream,
        f: impl FnOnce(OnecatStream) -> Result<()>,
    ) -> Result<()> {
        ops_mem::event_record(&self.ev_shared_start, stream)?;
        ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
        f(self.shared_stream.raw())?;
        ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_indexer_dcp(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        idx: &MlaIndexerWeights,
        idx_q_precomputed: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        mode_a_compacted: &mut bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let dcp_comm = self.dcp_comm.as_ref().or(comm);
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let has_ll_dcp = self.dcp_size == 4
            && dcp_comm.is_some_and(|c| c.has_nvlink_p2p() && c.world_size() == 4);
        let use_ll_idx = has_ll_dcp
            && self.local_idx_heads == 8
            && self.idx_dim == 128
            && self.hidden_size == 5120
            && (1..=64).contains(&num_tokens);

        if !idx_q_precomputed {
            let (q_in, q_out) = (
                DevicePtr::from_buf(&self.d_q_latent),
                DeviceMutPtr::from_buf(&self.d_idx_q),
            );
            linear_forward_fast(
                &idx.wq_b, sess, q_in, q_out, num_tokens, ws_ptr, ws_bytes, stream,
            )?;
        }
        if !use_ll_idx {
            ops_mla::rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: self.d_idx_q.as_mut_ptr(),
                    cos_sin_cache: DevicePtr::from_buf(&self.compressed_rope_cache)
                        .as_typed_ptr::<f32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    num_tokens,
                    num_heads: self.local_idx_heads,
                    head_dim: self.idx_dim,
                    max_position: self.max_rope_pos,
                    pos_offset: 0,
                    inverse: false,
                },
                stream,
            )?;
        }

        let ratio = layer.ratio.max(1);
        let page_size_comp = self.block_size / ratio;
        let max_pages_cap = max_blocks_per_seq * page_size_comp;
        let max_comp_len = ((max_kv_len + ratio - 1) / ratio).min(max_pages_cap).max(1);

        // Enable Layer-20 candidate-block pruning (`2048 x 8 = 16,384` keys) when compressed KV > 16K.
        let cand_prune_active = max_comp_len > 16_384;
        let use_cand_prune = cand_prune_active && dsv41_uses_cand_pruning(layer.global_id);
        let is_cand_source = cand_prune_active && layer.global_id == DSV41_CAND_SOURCE_LAYER;
        let dcp = self.dcp_size.max(1);
        let total_idx_heads = self.local_idx_heads * (dcp as i32);

        let active_score_stride = if use_cand_prune {
            ((DSV41_CAND_TOPK_BLOCKS as usize) * 8).min(self.idx_score_stride)
        } else if dcp == 1 {
            (max_comp_len as usize)
                .next_multiple_of(64)
                .min(self.idx_score_stride)
        } else {
            let mc = max_comp_len as usize;
            // `1/dcp + 12.5% + 2048` skew headroom (+50% over uniform DCP=4 parity).
            let est = if mc <= 16_384 {
                mc
            } else {
                ((mc / dcp) + (mc / 8) + 2048).min(mc)
            };
            est.next_multiple_of(64).min(self.idx_score_stride)
        };

        let max_rows_by_scores = (self.d_idx_scores.len() / 2)
            .checked_div(active_score_stride)
            .unwrap_or(1)
            .max(1);
        let default_chunk = self.idx_score_chunk_rows.min(max_rows_by_scores).max(1);
        let total = num_tokens as usize;

        // Overlay idle `d_workspace` (~275 MiB) & `d_idx_scores` (>= 64 MiB) on large prefill.
        let emit_blk_max = !use_cand_prune
            && (is_cand_source
                || (total <= 80
                    && active_score_stride >= 8_192
                    && active_score_stride.is_multiple_of(8)
                    && active_score_stride / 8 <= 65_536
                    && !self.d_idx_blk_max.is_empty()));
        let align256 = |x: usize| (x + 255) & !255;
        let lh = self.local_idx_heads as usize;
        let idx_q_row = lh * (self.idx_dim as usize) * 2;
        let idx_qw_row = idx_q_row + lh * 4;
        let (q_ag_row, w_ag_row) = if dcp > 1 {
            (dcp * idx_q_row, dcp * lh * 4)
        } else {
            (0, 0)
        };
        let scores_row = active_score_stride * 2;
        let bm_cols = (active_score_stride / 8).max(1);
        let blk_max_row = if emit_blk_max { bm_cols * 2 } else { 0 };
        let tok_pl_row = usize::from(dcp > 1) * (self.idx_topk as usize) * 8;
        let tok_pa_row = dcp * tok_pl_row;
        let cand_active = is_cand_source && !use_cand_prune;
        let cand_pl_row =
            usize::from(cand_active && dcp > 1) * (DSV41_CAND_TOPK_BLOCKS as usize) * 8;
        let cand_pa_row = dcp * cand_pl_row;
        let (aux_len, ws_len) = (self.d_idx_scores.len(), self.d_workspace.len());
        let ws_p12_row = blk_max_row + scores_row.max(tok_pa_row);
        let ws_cap_rows = if total > self.idx_score_chunk_rows && ws_p12_row > 0 {
            let c_p12 = ws_len.saturating_sub(256) / ws_p12_row;
            let c_p3 = ws_len.checked_div(cand_pa_row).unwrap_or(usize::MAX);
            let c_qw = aux_len
                .saturating_sub(256)
                .checked_div(q_ag_row + w_ag_row)
                .unwrap_or(usize::MAX);
            let c_pl = aux_len
                .checked_div(tok_pl_row.max(cand_pl_row))
                .unwrap_or(usize::MAX);
            let raw_cap = c_p12.min(c_p3).min(c_qw).min(c_pl).min(total.min(4096));
            if raw_cap > default_chunk && raw_cap < total {
                let n_chunks = total.div_ceil(raw_cap);
                total.div_ceil(n_chunks).next_multiple_of(8).min(raw_cap)
            } else {
                raw_cap
            }
        } else {
            0
        };
        let (chunk, ws_layout) = if ws_cap_rows > default_chunk {
            let o_w = align256(ws_cap_rows * q_ag_row);
            let o_sc = align256(ws_cap_rows * blk_max_row);
            let aux_need = (o_w + ws_cap_rows * w_ag_row)
                .max(ws_cap_rows * tok_pl_row)
                .max(ws_cap_rows * cand_pl_row);
            let ws_need =
                (o_sc + ws_cap_rows * scores_row.max(tok_pa_row)).max(ws_cap_rows * cand_pa_row);
            if aux_need <= aux_len && ws_need <= ws_len {
                (ws_cap_rows, Some((o_w, o_sc)))
            } else {
                (default_chunk, None)
            }
        } else {
            (default_chunk, None)
        };

        // Pack Q+W contiguously in `d_idx_q` on single-chunk DCP decode/verify (M=11..240)
        // to cut 2x AG -> 1x AG (hitting 1-RTT NVLink LL AG via FP16 element count).
        let use_packed_qw = !use_ll_idx
            && dcp > 1
            && ws_layout.is_none()
            && total > 0
            && total <= chunk
            && idx_q_row.is_multiple_of(16)
            && (total * idx_qw_row).is_multiple_of(16)
            && total * idx_qw_row <= self.d_idx_q.len()
            && dcp * total * idx_qw_row <= self.d_idx_q_ag.len();
        if !use_ll_idx {
            let wp_dst = if use_packed_qw {
                DeviceMutPtr::from_buf_offset(&self.d_idx_q, total * idx_q_row).as_mut_ptr()
            } else {
                self.d_idx_q_weights.as_mut_ptr()
            };
            let wp_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: idx.weights_proj.as_ptr(),
                bias: ptr::null(),
                c: wp_dst,
                m: num_tokens,
                n: self.local_idx_heads,
                k: self.hidden_size,
                alpha: 1.0 / 64.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
                row_invariant: false,
            };
            ops_linear::gemm_fp16(sess, &wp_desc, stream)?;
        }

        let (owned_lb_ptr, owned_cnt_ptr, owned_lb_mut, owned_cnt_mut, max_owned, num_cand) =
            if use_cand_prune {
                let (np, nm) = (ptr::null(), ptr::null_mut());
                (np, np, nm, nm, 0, DSV41_CAND_TOPK_BLOCKS)
            } else {
                (
                    DevicePtr::from_buf(&self.d_idx_owned_lb).as_typed_ptr::<i32>(),
                    DevicePtr::from_buf(&self.d_idx_owned_counts).as_typed_ptr::<i32>(),
                    DeviceMutPtr::from_buf(&self.d_idx_owned_lb).as_typed_mut_ptr::<i32>(),
                    DeviceMutPtr::from_buf(&self.d_idx_owned_counts).as_typed_mut_ptr::<i32>(),
                    max_blocks_per_seq,
                    0,
                )
            };
        let mut row_start = 0usize;
        let mut pending_cand_merge = false;
        while row_start < total {
            let rows = (total - row_start).min(chunk);
            let q_ptr = DevicePtr::from_buf_offset(&self.d_idx_q, row_start * idx_q_row);
            let w_ptr = DevicePtr::from_buf_offset(
                &self.d_idx_q_weights,
                row_start * (self.local_idx_heads as usize) * 4,
            );
            let t2s_ptr = DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, row_start * 4);
            let pos_ptr = DevicePtr::from_buf_offset(&self.step_io.d_positions, row_start * 4);
            let tk_out = DeviceMutPtr::from_buf_offset(
                &self.d_idx_topk,
                row_start * (self.idx_topk as usize) * 4,
            );
            let cand_ptr = if use_cand_prune {
                DevicePtr::from_buf_offset(
                    &self.d_cand_blocks,
                    row_start * (DSV41_CAND_TOPK_BLOCKS as usize) * 4,
                )
                .as_typed_ptr::<i32>()
            } else {
                ptr::null()
            };

            let bp = |off: Option<usize>, ov: &DeviceBuffer, fb: &DeviceBuffer| match off {
                Some(o) => (
                    DeviceMutPtr::from_buf_offset(ov, o),
                    DevicePtr::from_buf_offset(ov, o),
                ),
                None => (DeviceMutPtr::from_buf(fb), DevicePtr::from_buf(fb)),
            };
            let buf_rw = |b: &DeviceBuffer, o: usize| {
                (
                    DeviceMutPtr::from_buf_offset(b, o),
                    DevicePtr::from_buf_offset(b, o),
                )
            };
            let (aux, ws) = (&self.d_idx_scores, &self.d_workspace);
            let (q_ag_dst, q_ag_src) = bp(ws_layout.map(|_| 0), aux, &self.d_idx_q_ag);
            let (w_ag_dst, w_ag_src) = bp(ws_layout.map(|l| l.0), aux, &self.d_idx_w_ag);
            let (sc_dst, sc_src) = bp(ws_layout.map(|l| l.1), ws, &self.d_idx_scores);
            let (bm_dst, bm_src) = bp(ws_layout.map(|_| 0), ws, &self.d_idx_blk_max);
            let (pl_dst, pl_src) = bp(ws_layout.map(|_| 0), aux, &self.d_idx_pairs_local);

            let (q_for_score, w_for_score, q_is_ag) = if dcp > 1 {
                let tp_comm = require_comm(dcp_comm, "DCP MLA indexer Q/W all_gather")?;
                if use_ll_idx {
                    ops_mla::attn_mla_idx_rope_qw_dcp_ag(
                        tp_comm,
                        &ops_mla::MlaIdxRopeQwDcpAgArgs {
                            q_in_fp16: q_ptr,
                            x_hidden_fp16: DevicePtr::from_buf_offset(
                                &self.d_block_in,
                                row_start * (self.hidden_size as usize) * 2,
                            ),
                            weights_proj_fp16: idx.weights_proj,
                            cos_sin_cache: DevicePtr::from_buf(&self.compressed_rope_cache),
                            positions: pos_ptr,
                            q_ag_out_fp16: q_ag_dst,
                            w_ag_out_fp32: w_ag_dst,
                            num_tokens: rows as i32,
                            max_position: self.max_rope_pos,
                            weight_scale: 1.0 / 64.0,
                        },
                        stream,
                    )?;
                    (q_ag_src, w_ag_src, 1i32)
                } else if use_packed_qw {
                    ops_comm::all_gather(
                        tp_comm,
                        q_ptr,
                        q_ag_dst,
                        (rows * idx_qw_row) / 2,
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                    (q_ag_src, q_ag_src, 2i32)
                } else {
                    ops_comm::all_gather(
                        tp_comm,
                        q_ptr,
                        q_ag_dst,
                        rows * (self.local_idx_heads as usize) * (self.idx_dim as usize),
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                    ops_comm::all_gather(
                        tp_comm,
                        w_ptr,
                        w_ag_dst,
                        rows * (self.local_idx_heads as usize),
                        OnecatDtype::ONECAT_DTYPE_FP32,
                        stream,
                    )?;
                    (q_ag_src, w_ag_src, 1i32)
                }
            } else {
                (q_ptr, w_ptr, 0i32)
            };
            if pending_cand_merge {
                // Prior chunk's `merge(CandBlocks)` ran on `shared_stream` behind `Q+W AllGather`
                // (`aux`); join before `idx_p16` overwrites `d_workspace`.
                ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
                pending_cand_merge = false;
            }
            let reuse_owned = !use_cand_prune && (*mode_a_compacted || row_start > 0);
            let q_layout_flags = q_is_ag | if reuse_owned { 0x10 } else { 0 };

            ops_mla::attn_mla_index_score_int8_dcp(
                sess,
                &OnecatMlaIndexInt8Desc {
                    q_idx_fp16: q_for_score.as_ptr(),
                    k_idx_cache_i8: self.k_idx_i8[idx.idx_cache_slot].as_ptr(),
                    k_idx_scales_fp32: DevicePtr::from_buf(&self.k_idx_scales[idx.idx_cache_slot])
                        .as_typed_ptr::<f32>(),
                    q_weights_fp32: w_for_score.as_typed_ptr::<f32>(),
                    block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                        .as_typed_ptr::<i32>(),
                    token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                    positions: pos_ptr.as_typed_ptr::<i32>(),
                    cand_blocks: cand_ptr,
                    out_scores_fp16: sc_dst.as_mut_ptr(),
                    out_blk_max_fp16: if emit_blk_max {
                        bm_dst.as_mut_ptr()
                    } else {
                        ptr::null_mut()
                    },
                    out_owned_lb: owned_lb_mut,
                    out_owned_counts: owned_cnt_mut,
                    num_seqs,
                    num_rows: rows as i32,
                    idx_heads: total_idx_heads,
                    page_size_comp,
                    max_blocks_per_seq,
                    max_owned_blocks: max_owned,
                    ratio,
                    max_comp_len,
                    score_stride: active_score_stride as i32,
                    num_cand_blocks: num_cand,
                    dcp_size: dcp as i32,
                    dcp_rank: self.dcp_rank as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.phys_dummy_kv_block,
                    q_is_ag_layout: q_layout_flags,
                },
                stream,
            )?;
            if !use_cand_prune {
                *mode_a_compacted = true;
            }

            let dcp_ag_pairs =
                |topk: i32, src: DevicePtr, pa_off: Option<usize>| -> Result<DevicePtr> {
                    let tp_comm = require_comm(dcp_comm, "DCP MLA indexer topk pairs all_gather")?;
                    let (pa_dst, pa_src) = bp(pa_off, ws, &self.d_idx_pairs_ag);
                    let pair_cnt = rows * (topk as usize);
                    if has_ll_dcp && pair_cnt <= 245_760 && (pair_cnt & 1) == 0 {
                        ops_mla::attn_mla_dcp_ll_all_gather_u64(
                            tp_comm,
                            src,
                            pa_dst,
                            pair_cnt as i32,
                            stream,
                        )?;
                    } else {
                        ops_comm::all_gather(
                            tp_comm,
                            src,
                            pa_dst,
                            pair_cnt * 8,
                            OnecatDtype::ONECAT_DTYPE_UINT8,
                            stream,
                        )?;
                    }
                    Ok(pa_src)
                };
            let run_merge = |topk: i32,
                             pa_src: DevicePtr,
                             out: DeviceMutPtr,
                             sort: i32,
                             m_stream: OnecatStream|
             -> Result<()> {
                ops_mla::attn_mla_index_topk_merge(
                    &OnecatMlaTopkMergeDesc {
                        gathered_pairs_u64: pa_src.as_typed_ptr::<u64>(),
                        out_topk_i32: out.as_typed_mut_ptr::<i32>(),
                        num_rows: rows as i32,
                        dcp_size: dcp as i32,
                        topk,
                        sort_ascending: sort,
                    },
                    m_stream,
                )
            };

            // Disjoint `tok_pl` vs `cand_pl` lets Layer-20 `cand_topk_local` (zero P2P!) overlap
            // on `shared_stream` concurrently with `topk_local_pruned + AG(Top-512) + merge(Top-512)`.
            let (tok_pl, cand_pl, ovl_cand_local) = if cand_active && dcp > 1 && ws_layout.is_some()
            {
                let cand_off = align256(rows * tok_pl_row);
                let tok_b = rows * tok_pl_row;
                let cand_b = rows * cand_pl_row;
                if cand_off + cand_b <= aux_len {
                    (buf_rw(aux, 0), buf_rw(aux, cand_off), true)
                } else if tok_b <= self.d_shared_workspace.len() && cand_b <= aux_len {
                    (buf_rw(&self.d_shared_workspace, 0), buf_rw(aux, 0), true)
                } else {
                    ((pl_dst, pl_src), (pl_dst, pl_src), false)
                }
            } else {
                ((pl_dst, pl_src), (pl_dst, pl_src), false)
            };
            let out_sel = |out: DeviceMutPtr, pl: DeviceMutPtr| {
                if dcp > 1 {
                    (ptr::null_mut(), pl.as_typed_mut_ptr::<u64>())
                } else {
                    (out.as_typed_mut_ptr::<i32>(), ptr::null_mut())
                }
            };
            let (tok_out_i32, tok_out_u64) = out_sel(tk_out, tok_pl.0);
            let topk_desc = OnecatMlaTopkLocalDesc {
                scores_fp16: sc_src.as_ptr(),
                token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                positions: pos_ptr.as_typed_ptr::<i32>(),
                owned_lb: owned_lb_ptr,
                owned_counts: owned_cnt_ptr,
                cand_blocks: cand_ptr,
                out_topk_i32: tok_out_i32,
                out_pairs_u64: tok_out_u64,
                num_rows: rows as i32,
                score_stride: active_score_stride as i32,
                max_owned_blocks: max_owned,
                page_size_comp,
                ratio,
                elem_group_size: 1,
                num_cand_blocks: num_cand,
                topk: self.idx_topk,
            };
            let cand_out = DeviceMutPtr::from_buf_offset(
                &self.d_cand_blocks,
                row_start * (DSV41_CAND_TOPK_BLOCKS as usize) * 4,
            );
            let (cand_out_i32, cand_out_u64) = out_sel(cand_out, cand_pl.0);
            let cand_desc = OnecatMlaTopkLocalDesc {
                scores_fp16: bm_src.as_ptr(),
                cand_blocks: ptr::null(),
                out_topk_i32: cand_out_i32,
                out_pairs_u64: cand_out_u64,
                score_stride: bm_cols as i32,
                elem_group_size: 8,
                num_cand_blocks: 0,
                topk: DSV41_CAND_TOPK_BLOCKS,
                ..topk_desc
            };

            if ovl_cand_local {
                self.fork_shared(stream, |s| {
                    ops_mla::attn_mla_index_topk_local(&cand_desc, s)
                })?;
            }
            if emit_blk_max {
                ops_mla::attn_mla_index_topk_local_pruned(
                    &topk_desc,
                    bm_src,
                    bm_cols as i32,
                    stream,
                )?;
            } else {
                ops_mla::attn_mla_index_topk_local(&topk_desc, stream)?;
            }
            if dcp > 1 {
                let pa = dcp_ag_pairs(self.idx_topk, tok_pl.1, ws_layout.map(|l| l.1))?;
                run_merge(self.idx_topk, pa, tk_out, 1, stream)?;
            }
            if cand_active {
                if ovl_cand_local {
                    ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
                } else {
                    ops_mla::attn_mla_index_topk_local(&cand_desc, stream)?;
                }
                if dcp > 1 {
                    let k_cand = DSV41_CAND_TOPK_BLOCKS;
                    let pa = dcp_ag_pairs(k_cand, cand_pl.1, ws_layout.map(|_| 0))?;
                    if row_start + rows < total && ws_layout.is_some() {
                        // Non-last chunk: overlap `merge(CandBlocks)` behind next chunk's Q+W AG.
                        self.fork_shared(stream, |s| run_merge(k_cand, pa, cand_out, 0, s))?;
                        pending_cand_merge = true;
                    } else {
                        run_merge(k_cand, pa, cand_out, 0, stream)?;
                    }
                }
            }

            row_start += rows;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_dcp_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        direct_ring_write: bool,
        rope_cache_ptr: DevicePtr,
        softmax_scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let dcp_comm = self.dcp_comm.as_ref().or(comm);
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let (comp_i8_ptr, comp_sc_ptr, has_comp) = match (layer.ratio > 0, layer.comp_cache_slot) {
            (true, Some(cslot)) => (
                DevicePtr::from_buf(&self.comp_kv_i8[cslot]),
                DevicePtr::from_buf(&self.comp_kv_scales[cslot]),
                true,
            ),
            _ => (DevicePtr::null(), DevicePtr::null(), false),
        };

        let use_dcp = has_comp && self.dcp_size > 1;
        let active_dcp = if use_dcp { self.dcp_size } else { 1 };
        let active_rank = if use_dcp { self.dcp_rank } else { 0 };
        let group2_layout = i32::from(
            self.local_o_groups == 2 && self.local_q_heads == 16 && (self.o_lora_rank & 7) == 0,
        );
        let q_row_bytes = (self.local_q_heads as usize) * (self.head_dim as usize) * 2;
        let lse_row_bytes = (self.local_q_heads as usize) * 4;
        let kv_normed_ptr = if direct_ring_write {
            ptr::null()
        } else {
            self.d_kv_latent.as_ptr()
        };

        let total = num_tokens as usize;
        let base_attn = OnecatMlaDcpInt8AttnDesc {
            q_fp16: ptr::null(),
            win_ring_fp16: self.win_ring_caches[layer.win_cache_slot].as_ptr(),
            kv_normed_fp16: kv_normed_ptr,
            comp_cache_i8: comp_i8_ptr.as_ptr(),
            comp_scales_fp32: comp_sc_ptr.as_typed_ptr::<f32>(),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
            token_to_seq: ptr::null(),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                .as_typed_ptr::<i32>(),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr::<i32>(),
            positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
            topk_indices: ptr::null(),
            out_local_fp16: ptr::null_mut(),
            lse_local_fp32: ptr::null_mut(),
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            peer_stride_bytes: 0,
            num_tokens: 0,
            token_offset: 0,
            local_q_heads: self.local_q_heads,
            head_dim: self.head_dim,
            max_blocks_per_seq,
            block_size: self.block_size,
            ratio: if has_comp { layer.ratio } else { 0 },
            window_size: DSV41_SLIDING_WINDOW,
            win_ring_len: DSV41_WIN_RING_LEN,
            topk: if has_comp { self.idx_topk } else { 0 },
            dcp_size: active_dcp as i32,
            dcp_rank: active_rank as i32,
            virtual_dummy_block: self.dummy_kv_block,
            phys_dummy_block: self.phys_dummy_kv_block,
            softmax_scale,
        };
        let run_combine = |out_p: DevicePtr,
                           lse_p: DevicePtr,
                           pos_c: DevicePtr,
                           stride: i64,
                           rows: usize,
                           off: usize,
                           shards: i32|
         -> Result<()> {
            ops_mla::attn_mla_dcp_combine_invrope(
                &OnecatMlaDcpCombineDesc {
                    out_partials_fp16: out_p.as_ptr(),
                    lse_partials_fp32: lse_p.as_typed_ptr::<f32>(),
                    attn_sink_fp32: layer.attn_sink.as_typed_ptr::<f32>(),
                    cos_sin_cache: rope_cache_ptr.as_typed_ptr::<f32>(),
                    positions: pos_c.as_typed_ptr::<i32>(),
                    out_fp16: self.d_attn_out.as_mut_ptr(),
                    peer_stride_bytes: stride,
                    num_tokens: rows as i32,
                    num_q_heads: self.local_q_heads,
                    head_dim: self.head_dim,
                    num_shards: shards,
                    max_position: self.max_rope_pos,
                    group2_layout,
                    out_group_stride_tokens: num_tokens,
                    out_token_offset: off as i32,
                },
                stream,
            )
        };

        // Direct-P2P zero-AG/A2A fast path (4-GPU intra-island NVLink, CUDA-Graph safe).
        let use_direct_p2p = use_dcp
            && active_dcp == 4
            && (total >= 16 || (self.local_q_heads == 8 && total >= 1))
            && dcp_comm.is_some_and(|c| c.has_nvlink_p2p());
        let mut row_start = 0usize;
        if use_direct_p2p {
            let tp_comm = require_comm(dcp_comm, "DCP MLA direct-P2P attention")?;
            let use_recv_buf = total <= DSV41_DCP_CHUNK_ROWS && !self.d_dcp_o_lse_recv.is_empty();
            let per_row_all = active_dcp * (q_row_bytes + lse_row_bytes + 16);
            let p2p_max_rows = if use_recv_buf {
                DSV41_DCP_CHUNK_ROWS
            } else {
                ws_bytes.checked_div(per_row_all).unwrap_or(0)
            };
            if p2p_max_rows >= 1 {
                let recv_buf = if use_recv_buf {
                    &self.d_dcp_o_lse_recv
                } else {
                    &self.d_workspace
                };
                let (p2p_ws_ptr, p2p_ws_bytes) = if use_recv_buf {
                    (ws_ptr.as_mut_ptr(), ws_bytes)
                } else {
                    (ptr::null_mut(), 0)
                };
                while row_start < total {
                    let rows = (total - row_start).min(p2p_max_rows);
                    let o_slice = rows * q_row_bytes;
                    let slot_bytes = (o_slice + rows * lse_row_bytes).next_multiple_of(16);
                    let q_c = DevicePtr::from_buf_offset(&self.d_q_full, row_start * q_row_bytes);
                    let t2s_c =
                        DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, row_start * 4);
                    let pos_c =
                        DevicePtr::from_buf_offset(&self.step_io.d_positions, row_start * 4);
                    let topk_c = DevicePtr::from_buf_offset(
                        &self.d_idx_topk,
                        row_start * (self.idx_topk as usize) * 4,
                    );
                    ops_mla::attn_mla_dcp_int8_p2p(
                        sess,
                        tp_comm,
                        &OnecatMlaDcpInt8AttnDesc {
                            q_fp16: q_c.as_ptr(),
                            token_to_seq: t2s_c.as_typed_ptr::<i32>(),
                            topk_indices: topk_c.as_typed_ptr::<i32>(),
                            out_local_fp16: DeviceMutPtr::from_buf(recv_buf).as_mut_ptr(),
                            lse_local_fp32: DeviceMutPtr::from_buf_offset(recv_buf, o_slice)
                                .as_typed_mut_ptr::<f32>(),
                            workspace: p2p_ws_ptr,
                            workspace_bytes: p2p_ws_bytes,
                            peer_stride_bytes: slot_bytes as i64,
                            num_tokens: rows as i32,
                            token_offset: row_start as i32,
                            ratio: layer.ratio,
                            topk: self.idx_topk,
                            dcp_size: 4,
                            ..base_attn
                        },
                        stream,
                    )?;
                    run_combine(
                        DevicePtr::from_buf(recv_buf),
                        DevicePtr::from_buf_offset(recv_buf, o_slice),
                        pos_c,
                        slot_bytes as i64,
                        rows,
                        row_start,
                        4,
                    )?;
                    row_start += rows;
                }
                return Ok(());
            }
        }
        while row_start < total {
            let rows = (total - row_start).min(DSV41_DCP_CHUNK_ROWS);
            let o_slice = rows * q_row_bytes;
            let slot_bytes = (o_slice + rows * lse_row_bytes).next_multiple_of(16);
            let q_chunk = DevicePtr::from_buf_offset(&self.d_q_full, row_start * q_row_bytes);
            let q_for_attn = if use_dcp {
                let tp_comm = require_comm(dcp_comm, "DCP MLA Q all_gather")?;
                ops_comm::all_gather(
                    tp_comm,
                    q_chunk,
                    DeviceMutPtr::from_buf(&self.d_dcp_q_ag),
                    rows * (self.local_q_heads as usize) * (self.head_dim as usize),
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_dcp_q_ag)
            } else {
                q_chunk
            };
            let t2s_c = DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, row_start * 4);
            let pos_c = DevicePtr::from_buf_offset(&self.step_io.d_positions, row_start * 4);
            let topk_c = if has_comp {
                DevicePtr::from_buf_offset(
                    &self.d_idx_topk,
                    row_start * (self.idx_topk as usize) * 4,
                )
                .as_typed_ptr::<i32>()
            } else {
                ptr::null()
            };
            ops_mla::attn_mla_dcp_int8(
                sess,
                &OnecatMlaDcpInt8AttnDesc {
                    q_fp16: q_for_attn.as_ptr(),
                    token_to_seq: t2s_c.as_typed_ptr::<i32>(),
                    topk_indices: topk_c,
                    out_local_fp16: self.d_dcp_o_lse_send.as_mut_ptr(),
                    lse_local_fp32: DeviceMutPtr::from_buf_offset(&self.d_dcp_o_lse_send, o_slice)
                        .as_typed_mut_ptr::<f32>(),
                    peer_stride_bytes: slot_bytes as i64,
                    num_tokens: rows as i32,
                    token_offset: row_start as i32,
                    ..base_attn
                },
                stream,
            )?;
            let out_buf = if use_dcp {
                let tp_comm = require_comm(dcp_comm, "DCP MLA O+LSE all_to_all")?;
                ops_comm::all_to_all(
                    tp_comm,
                    DevicePtr::from_buf(&self.d_dcp_o_lse_send),
                    DeviceMutPtr::from_buf(&self.d_dcp_o_lse_recv),
                    slot_bytes,
                    OnecatDtype::ONECAT_DTYPE_UINT8,
                    stream,
                )?;
                &self.d_dcp_o_lse_recv
            } else {
                &self.d_dcp_o_lse_send
            };
            run_combine(
                DevicePtr::from_buf(out_buf),
                DevicePtr::from_buf_offset(out_buf, o_slice),
                pos_c,
                slot_bytes as i64,
                rows,
                row_start,
                active_dcp as i32,
            )?;
            row_start += rows;
        }
        Ok(())
    }
}
