// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 PP4 stage topology queries, IB NCCL send/recv, and payload pack/unpack.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::mla as ops_mla;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatHcCollapseExpandDesc, OnecatHcTransitionDesc,
    OnecatPagedLatentInt8WriteDesc, OnecatStream,
};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::types::{
    DSV41_CAND_TOPK_BLOCKS, DSV41_HC_EPS, DSV41_HC_SINKHORN_ITERS, DSV41_RMS_EPS, PP_RING_SLOTS,
};

/// Fail-closed stage boundary validation so a mis-packed or mis-rebalanced PP stage fails
/// immediately with an actionable message instead of producing a corrupted PP ring topology.
pub(super) fn validate_pp_stage_boundaries(
    pp_stage: usize,
    pp_size: usize,
    has_embed_tokens: bool,
    has_lm_head: bool,
) -> Result<()> {
    if pp_size <= 1 {
        return Ok(());
    }
    if pp_stage == 0 && !has_embed_tokens {
        bail!("PP stage 0 pack is missing embed_tokens.weight");
    }
    if pp_stage > 0 && has_embed_tokens {
        bail!(
            "PP stage {pp_stage} pack unexpectedly contains embed_tokens.weight (corrupts PP ring topology); re-pack or re-run `onecat rebalance-pp` without `--keep-non-layer-from 0`"
        );
    }
    if pp_stage + 1 == pp_size && !has_lm_head {
        bail!(
            "final PP stage {pp_stage} (pp_size={pp_size}) pack is missing lm_head.weight; re-pack or re-run `onecat rebalance-pp` without overriding `--keep-non-layer-from`"
        );
    }
    if pp_stage + 1 < pp_size && has_lm_head {
        bail!(
            "non-final PP stage {pp_stage} (pp_size={pp_size}) pack unexpectedly contains lm_head.weight; re-pack or re-run `onecat rebalance-pp` without overriding `--keep-non-layer-from`"
        );
    }
    Ok(())
}

impl DeepseekV41Rank {
    #[inline]
    pub(super) fn pp_bytes_per_token(
        hidden_size: usize,
        hc_count: usize,
        has_kv_mirror: bool,
        has_topk: bool,
        topk: usize,
        has_cand_blocks: bool,
    ) -> usize {
        // FP16-scaled per-stream mHC payload: [T, hc, H] FP16 + [T, hc] FP32 scales + [T, 4] pre_a.
        let mut bytes = hc_count * hidden_size * 2 + hc_count * 4 + 4 * 4;
        if has_kv_mirror {
            bytes += 512 * 2 + 128 * 2;
        }
        if has_topk {
            bytes += topk * 4;
        }
        if has_cand_blocks {
            bytes += (DSV41_CAND_TOPK_BLOCKS as usize) * 4;
        }
        bytes
    }

    /// Attaches separate inter-stage recv/send NCCL communicators (rank 0 only) for full-duplex
    /// multi-node PP4 x TP4 handoff on dedicated `pp_recv_stream` and `pp_send_stream`.
    pub fn attach_pp_comms(
        &mut self,
        pp_recv_comm: Option<Comm>,
        pp_send_comm: Option<Comm>,
        pp_recv_peer: i32,
        pp_send_peer: i32,
        pp_stage: usize,
        pp_size: usize,
    ) {
        self.pp_recv_comm = pp_recv_comm;
        self.pp_send_comm = pp_send_comm;
        self.pp_recv_peer = pp_recv_peer;
        self.pp_send_peer = pp_send_peer;
        self.pp_stage = pp_stage;
        self.pp_size = pp_size.max(1);
    }

    /// Enables external PP send/recv control so local stage forward can be captured in CUDA Graphs.
    pub fn set_pp_external_io(&mut self, enabled: bool) {
        self.pp_external_io = enabled;
    }

    #[inline]
    pub fn stage_layer_range(&self) -> (usize, usize) {
        (self.start_layer, self.end_layer)
    }

    #[inline]
    pub fn is_first_stage(&self) -> bool {
        !self.embed_tokens.is_null()
    }

    #[inline]
    pub fn has_c2_states(&self) -> bool {
        !self.c2_partial_states.is_empty()
    }

    #[inline]
    pub fn has_stage_engram(&self) -> bool {
        !self.engram_channels.is_empty()
    }

    #[inline]
    pub fn is_last_stage(&self) -> bool {
        self.lm_head.is_active()
    }

    #[inline]
    pub fn pp_recv_bytes_per_token(&self) -> usize {
        if self.is_first_stage() || self.pp_size <= 1 {
            return 0;
        }
        Self::pp_bytes_per_token(
            self.hidden_size as usize,
            self.hc_count as usize,
            self.import_kv_source.is_some(),
            self.import_topk,
            self.idx_topk as usize,
            self.import_cand_blocks,
        )
    }

    #[inline]
    pub fn pp_recv_nbytes(&self, num_tokens: i32) -> usize {
        if num_tokens <= 0 {
            0
        } else {
            (num_tokens as usize) * self.pp_recv_bytes_per_token()
        }
    }

    #[inline]
    pub fn pp_send_nbytes(&self, num_tokens: i32) -> usize {
        if self.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 {
            return 0;
        }
        (num_tokens as usize)
            * Self::pp_bytes_per_token(
                self.hidden_size as usize,
                self.hc_count as usize,
                self.export_kv_source.is_some(),
                self.export_topk,
                self.idx_topk as usize,
                self.export_cand_blocks,
            )
    }

    /// Returns rank-0 double-buffered `[2]` async IB recv ring pointers, full `d_pp_recv` pointer,
    /// and per-slot async capacity in bytes for a dedicated non-blocking IB receiver thread.
    #[inline]
    pub fn pp_recv_ring_ptrs(&self) -> ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize) {
        let slot_bytes = self.d_pp_recv_ring[0]
            .len()
            .min(self.d_pp_recv_ring[1].len());
        (
            [
                DeviceMutPtr::from_buf(&self.d_pp_recv_ring[0]),
                DeviceMutPtr::from_buf(&self.d_pp_recv_ring[1]),
            ],
            DeviceMutPtr::from_buf(&self.d_pp_recv),
            slot_bytes,
        )
    }

    /// Copies received activations from rank-0 async ring slot `slot & 1` into the fixed
    /// CUDA-Graph ingress buffer `d_pp_recv` on `stream` (~0.5-2 us HBM D2D).
    pub fn pp_stage_recv_slot_to_graph(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = self.pp_recv_nbytes(num_tokens);
        let ring_buf = &self.d_pp_recv_ring[slot & 1];
        if nbytes == 0 || nbytes > ring_buf.len() || nbytes > self.d_pp_recv.len() {
            return Ok(());
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.d_pp_recv),
            DevicePtr::from_buf(ring_buf),
            nbytes,
            stream,
        )
    }

    /// Copies egress activations from the fixed CUDA-Graph output buffer `d_pp_send` into
    /// rank-0 double-buffered async send ring slot `slot & 1` on `stream` (~0.5-2 us HBM D2D)
    /// so `compute_stream` can immediately start the next micro-batch without stalling on IB send.
    pub fn pp_stage_graph_to_send_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(false);
        }
        let nbytes = self.pp_send_nbytes(num_tokens);
        let ring_buf = &self.d_pp_send_ring[slot & 1];
        if nbytes == 0 || nbytes > ring_buf.len() || nbytes > self.d_pp_send.len() {
            return Ok(false);
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(ring_buf),
            DevicePtr::from_buf(&self.d_pp_send),
            nbytes,
            stream,
        )?;
        Ok(true)
    }

    /// Receives upstream stage activations on rank 0 over 56G FDR IB NCCL into `d_pp_recv`.
    pub fn pp_recv_ib_rank0(&mut self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        if self.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = self.pp_recv_nbytes(num_tokens);
        let pp_comm = self.pp_recv_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!("PP stage {} rank 0 missing pp_recv_comm", self.pp_stage)
        })?;
        ops_comm::recv(
            pp_comm,
            DeviceMutPtr::from_buf(&self.d_pp_recv),
            nbytes,
            self.pp_recv_peer,
            stream,
        )
    }

    /// Broadcasts the already-received `d_pp_recv` buffer from rank 0 across local TP4 NVLink P2P.
    pub fn pp_broadcast_recv_tp(
        &mut self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.tp_size <= 1 {
            return Ok(());
        }
        let nbytes = self.pp_recv_nbytes(num_tokens);
        let tp_comm = require_comm(tp_comm, "PP broadcast_recv_tp")?;
        ops_comm::broadcast(
            tp_comm,
            DeviceMutPtr::from_buf(&self.d_pp_recv),
            nbytes,
            0,
            stream,
        )
    }

    /// Convenience combined IB recv (rank 0) + NVLink P2P broadcast (all local TP ranks).
    pub fn pp_recv_before_forward(
        &mut self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.pp_recv_ib_rank0(num_tokens, stream)?;
        self.pp_broadcast_recv_tp(tp_comm, num_tokens, stream)
    }

    /// Sends this stage's double-buffered async slot `d_pp_send_ring[slot & 1]` from rank 0
    /// over 56G FDR IB NCCL on `pp_send_stream`.
    pub fn pp_send_ib_rank0_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = self.pp_send_nbytes(num_tokens);
        let pp_comm = self.pp_send_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!("PP stage {} rank 0 missing pp_send_comm", self.pp_stage)
        })?;
        ops_comm::send(
            pp_comm,
            DevicePtr::from_buf(&self.d_pp_send_ring[slot & 1]),
            nbytes,
            self.pp_send_peer,
            stream,
        )
    }

    /// Sends this stage's packed activations from rank 0 to `pp_stage + 1` over 56G FDR IB NCCL.
    pub fn pp_send_after_forward(&mut self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        if self.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = self.pp_send_nbytes(num_tokens);
        let pp_comm = self.pp_send_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!("PP stage {} rank 0 missing pp_send_comm", self.pp_stage)
        })?;
        ops_comm::send(
            pp_comm,
            DevicePtr::from_buf(&self.d_pp_send),
            nbytes,
            self.pp_send_peer,
            stream,
        )
    }

    /// Unpacks upstream PP boundary payload (`hidden_fp32`, `pre_a`, optional mirrored KV & topk).
    /// When `allow_fuse_layer0_attn` holds on prefill (`M >= 64`, `H == 5120`, `hc == 4`), fuses
    /// unpack + Layer 0 pre-attn mHC mixes + delayed-pre collapse RMSNorm into one pass and returns
    /// `Ok(true)` so Layer 0 skips its unfused mHC prologue.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unpack_pp_ingress(
        &mut self,
        comm: Option<&Comm>,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        hidden_fp32_bytes: usize,
        pre_bytes: usize,
        allow_fuse_layer0_attn: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        if !self.pp_external_io && self.pp_size > 1 {
            self.pp_recv_before_forward(comm, num_tokens, stream)?;
        }
        let mut attn_mhc_precomputed = false;
        if !self.d_pp_recv.is_empty() {
            let mut off = 0usize;
            let num_hc_rows = num_tokens * self.hc_count;
            let hidden_fp16_bytes = (num_hc_rows as usize) * (self.hidden_size as usize) * 2;
            let hidden_scale_bytes = (num_hc_rows as usize) * 4;
            let pre_off = hidden_fp16_bytes + hidden_scale_bytes;
            let fuse_entry = allow_fuse_layer0_attn
                && num_tokens >= 64
                && self.hc_count == 4
                && self.hidden_size == 5120
                && !self.layers.is_empty();
            if fuse_entry {
                let layer0 = &self.layers[0];
                ops_mhc::hc_unpack_mixes_collapse_norm_fp16(
                    DevicePtr::from_buf_offset(&self.d_pp_recv, off),
                    DevicePtr::from_buf_offset(&self.d_pp_recv, off + hidden_fp16_bytes),
                    &OnecatHcTransitionDesc {
                        hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                            .as_typed_mut_ptr::<f32>(),
                        collapse_pre_fp32: DevicePtr::from_buf_offset(&self.d_pp_recv, pre_off)
                            .as_typed_ptr::<f32>(),
                        collapse_norm_w_fp16: layer0.attn_norm.as_ptr(),
                        collapse_out_fp16: self.d_block_in.as_mut_ptr(),
                        next_fn_weight_fp16: layer0.hc_attn.fn_weight.as_ptr(),
                        next_scale_fp32: layer0.hc_attn.scale.as_typed_ptr::<f32>(),
                        next_base_fp32: layer0.hc_attn.base.as_typed_ptr::<f32>(),
                        out_pre_fp32: DeviceMutPtr::from_buf(&self.d_pre_b)
                            .as_typed_mut_ptr::<f32>(),
                        out_post_fp32: DeviceMutPtr::from_buf(&self.d_post_fp32)
                            .as_typed_mut_ptr::<f32>(),
                        out_comb_fp32: DeviceMutPtr::from_buf(&self.d_comb_fp32)
                            .as_typed_mut_ptr::<f32>(),
                        ws_mixes_fp32: DeviceMutPtr::from_buf(&self.d_hc_mixes_ws)
                            .as_typed_mut_ptr::<f32>(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        norm_eps: DSV41_RMS_EPS,
                        hc_eps: DSV41_HC_EPS,
                        sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
                        ..Default::default()
                    },
                    stream,
                )?;
                off = pre_off + pre_bytes;
                attn_mhc_precomputed = true;
            } else {
                ops_tensor::tensor_unpack_fp16_scaled_to_fp32(
                    DevicePtr::from_buf_offset(&self.d_pp_recv, off),
                    DevicePtr::from_buf_offset(&self.d_pp_recv, off + hidden_fp16_bytes),
                    DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                    num_hc_rows,
                    self.hidden_size,
                    stream,
                )?;
                off += hidden_fp16_bytes + hidden_scale_bytes;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&self.d_pre_a),
                    DevicePtr::from_buf_offset(&self.d_pp_recv, off),
                    pre_bytes,
                    stream,
                )?;
                off += pre_bytes;
            }
            if let Some((imp_layer, ratio, comp_slot, idx_slot)) = self.import_kv_source {
                let kv_bytes = (num_tokens as usize) * 512 * 2;
                let ik_bytes = (num_tokens as usize) * 128 * 2;
                let pass_through_kv = self.rank == 0
                    && self
                        .export_kv_source
                        .is_some_and(|(exp_layer, _)| exp_layer == imp_layer);
                if pass_through_kv {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.d_export_kv),
                        DevicePtr::from_buf_offset(&self.d_pp_recv, off),
                        kv_bytes,
                        stream,
                    )?;
                }
                ops_mla::attn_paged_latent_write_int8(
                    &OnecatPagedLatentInt8WriteDesc {
                        src_fp16: DevicePtr::from_buf_offset(&self.d_pp_recv, off).as_ptr(),
                        kv_cache_i8: self.comp_kv_i8[comp_slot].as_mut_ptr(),
                        kv_scales_fp32: DeviceMutPtr::from_buf(&self.comp_kv_scales[comp_slot])
                            .as_typed_mut_ptr::<f32>(),
                        block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                            .as_typed_ptr::<i32>(),
                        token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                            .as_typed_ptr::<i32>(),
                        positions: DevicePtr::from_buf(&self.step_io.d_positions)
                            .as_typed_ptr::<i32>(),
                        num_tokens,
                        max_blocks_per_seq,
                        block_size: self.block_size,
                        ratio,
                        dim: 512,
                        dcp_size: self.dcp_size as i32,
                        dcp_rank: self.dcp_rank as i32,
                        virtual_dummy_block: self.dummy_kv_block,
                        phys_dummy_block: self.phys_dummy_kv_block,
                    },
                    stream,
                )?;
                off += kv_bytes;
                if pass_through_kv {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.d_export_idx_k),
                        DevicePtr::from_buf_offset(&self.d_pp_recv, off),
                        ik_bytes,
                        stream,
                    )?;
                }
                ops_mla::attn_paged_latent_write_int8(
                    &OnecatPagedLatentInt8WriteDesc {
                        src_fp16: DevicePtr::from_buf_offset(&self.d_pp_recv, off).as_ptr(),
                        kv_cache_i8: self.k_idx_i8[idx_slot].as_mut_ptr(),
                        kv_scales_fp32: DeviceMutPtr::from_buf(&self.k_idx_scales[idx_slot])
                            .as_typed_mut_ptr::<f32>(),
                        block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                            .as_typed_ptr::<i32>(),
                        token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                            .as_typed_ptr::<i32>(),
                        positions: DevicePtr::from_buf(&self.step_io.d_positions)
                            .as_typed_ptr::<i32>(),
                        num_tokens,
                        max_blocks_per_seq,
                        block_size: self.block_size,
                        ratio,
                        dim: 128,
                        dcp_size: self.dcp_size as i32,
                        dcp_rank: self.dcp_rank as i32,
                        virtual_dummy_block: self.dummy_kv_block,
                        phys_dummy_block: self.phys_dummy_kv_block,
                    },
                    stream,
                )?;
                off += ik_bytes;
            }
            if self.import_topk {
                let tk_bytes = (num_tokens as usize) * (self.idx_topk as usize) * 4;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&self.d_idx_topk),
                    DevicePtr::from_buf_offset(&self.d_pp_recv, off),
                    tk_bytes,
                    stream,
                )?;
                off += tk_bytes;
            }
            if self.import_cand_blocks {
                let cb_bytes = (num_tokens as usize) * (DSV41_CAND_TOPK_BLOCKS as usize) * 4;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&self.d_cand_blocks),
                    DevicePtr::from_buf_offset(&self.d_pp_recv, off),
                    cb_bytes,
                    stream,
                )?;
            }
        } else {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                0,
                hidden_fp32_bytes,
                stream,
            )?;
            ops_mem::memset_async(DeviceMutPtr::from_buf(&self.d_pre_a), 0, pre_bytes, stream)?;
            if self.import_topk {
                let tk_bytes = (num_tokens as usize) * (self.idx_topk as usize) * 4;
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf(&self.d_idx_topk),
                    0,
                    tk_bytes,
                    stream,
                )?;
            }
            if self.import_cand_blocks {
                let cb_bytes = (num_tokens as usize) * (DSV41_CAND_TOPK_BLOCKS as usize) * 4;
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf(&self.d_cand_blocks),
                    0xFF,
                    cb_bytes,
                    stream,
                )?;
            }
        }
        Ok(attn_mhc_precomputed)
    }

    /// Completes a layer's non-fused post-FFN mHC expand. At a non-last PP stage's final layer
    /// egress (`pp_exit == true`, after TP AR has already finished), Rank 0 fuses expand + scaled
    /// FP16 pack directly into `d_pp_send` (skipping HBM2 writeback to `d_hidden_fp32`), while
    /// Ranks 1..TP-1 skip the dead expand completely because `d_hidden_fp32` is never read again.
    pub(super) fn finish_layer_expand_or_pp_pack(
        &self,
        num_tokens: i32,
        pp_exit: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        if pp_exit {
            if self.rank == 0 {
                let num_hc_rows = num_tokens * self.hc_count;
                let hidden_fp16_bytes = (num_hc_rows as usize) * (self.hidden_size as usize) * 2;
                ops_mhc::hc_expand_pack_fp16_scaled(
                    &OnecatHcCollapseExpandDesc {
                        block_out: self.d_block_out_fp32.as_ptr(),
                        hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                        post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                        comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        block_out_fp32: true,
                        ..Default::default()
                    },
                    DeviceMutPtr::from_buf(&self.d_pp_send),
                    DeviceMutPtr::from_buf_offset(&self.d_pp_send, hidden_fp16_bytes),
                    stream,
                )?;
                return Ok(true);
            }
            return Ok(false);
        }
        ops_mhc::hc_expand_fp32(
            &OnecatHcCollapseExpandDesc {
                block_out: self.d_block_out_fp32.as_ptr(),
                hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                    .as_typed_mut_ptr::<f32>(),
                post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                num_tokens,
                hidden_size: self.hidden_size,
                block_out_fp32: true,
                ..Default::default()
            },
            stream,
        )?;
        Ok(false)
    }

    /// Packs this stage's egress payload into `d_pp_send` (rank 0) and sends if internal I/O.
    pub(super) fn pack_pp_egress(
        &mut self,
        num_tokens: i32,
        _hidden_fp32_bytes: usize,
        pre_bytes: usize,
        hidden_already_packed: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.d_pp_send.is_empty() && self.rank == 0 {
            let mut off = 0usize;
            let num_hc_rows = num_tokens * self.hc_count;
            let hidden_fp16_bytes = (num_hc_rows as usize) * (self.hidden_size as usize) * 2;
            let hidden_scale_bytes = (num_hc_rows as usize) * 4;
            if !hidden_already_packed {
                ops_tensor::tensor_pack_fp32_to_fp16_scaled(
                    DevicePtr::from_buf(&self.d_hidden_fp32),
                    DeviceMutPtr::from_buf_offset(&self.d_pp_send, off),
                    DeviceMutPtr::from_buf_offset(&self.d_pp_send, off + hidden_fp16_bytes),
                    num_hc_rows,
                    self.hidden_size,
                    stream,
                )?;
            }
            off += hidden_fp16_bytes + hidden_scale_bytes;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&self.d_pp_send, off),
                DevicePtr::from_buf(&self.d_pre_a),
                pre_bytes,
                stream,
            )?;
            off += pre_bytes;
            if self.export_kv_source.is_some() {
                let kv_bytes = (num_tokens as usize) * 512 * 2;
                let ik_bytes = (num_tokens as usize) * 128 * 2;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_pp_send, off),
                    DevicePtr::from_buf(&self.d_export_kv),
                    kv_bytes,
                    stream,
                )?;
                off += kv_bytes;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_pp_send, off),
                    DevicePtr::from_buf(&self.d_export_idx_k),
                    ik_bytes,
                    stream,
                )?;
                off += ik_bytes;
            }
            if self.export_topk {
                let tk_bytes = (num_tokens as usize) * (self.idx_topk as usize) * 4;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_pp_send, off),
                    DevicePtr::from_buf(&self.d_idx_topk),
                    tk_bytes,
                    stream,
                )?;
                off += tk_bytes;
            }
            if self.export_cand_blocks {
                let cb_bytes = (num_tokens as usize) * (DSV41_CAND_TOPK_BLOCKS as usize) * 4;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_pp_send, off),
                    DevicePtr::from_buf(&self.d_cand_blocks),
                    cb_bytes,
                    stream,
                )?;
            }
        }
        if !self.pp_external_io && self.pp_size > 1 {
            self.pp_send_after_forward(num_tokens, stream)?;
        }
        Ok(())
    }
}
