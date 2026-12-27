// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 PP4 Loop IB activation I/O, Cycle-0 return link, & KV/SWA state copy.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session, stream_sync};

use crate::StepInput;
use crate::blocks::require_comm;
use crate::deepseek_v41::PP_RING_SLOTS;

use super::GlmLoopRank;
use super::types::{
    GLM_IDX_DIM, GLM_IDX_TOPK, GLM_KV_DIM, GLM_LATENT_DIM, GLM_ROPE_DIM, GLM_WIN_RING_LEN,
};

#[inline]
fn d2d_off(
    dst: &DeviceBuffer,
    dst_off: usize,
    src: &DeviceBuffer,
    src_off: usize,
    n: usize,
    stream: OnecatStream,
) -> Result<()> {
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_buf_offset(dst, dst_off),
        DevicePtr::from_buf_offset(src, src_off),
        n,
        stream,
    )
}

#[inline]
fn d2d_checked(dst: &DeviceBuffer, src: &DeviceBuffer, n: usize, s: OnecatStream) -> Result<bool> {
    if n == 0 || n > dst.len() || n > src.len() {
        return Ok(false);
    }
    d2d_off(dst, 0, src, 0, n, s)?;
    Ok(true)
}

impl GlmLoopRank {
    #[inline]
    pub fn stage_layer_range(&self) -> (usize, usize) {
        (self.start_layer, self.end_layer)
    }

    #[inline]
    pub fn is_first_stage(&self) -> bool {
        !self.embed_tokens.is_null()
    }

    #[inline]
    pub fn is_last_stage(&self) -> bool {
        self.lm_head.is_active()
    }

    #[inline]
    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    #[inline]
    pub fn pp_stage(&self) -> usize {
        self.pp_stage
    }

    #[inline]
    pub fn pp_size(&self) -> usize {
        self.pp_size
    }

    #[inline]
    pub fn max_batch_cap(&self) -> usize {
        self.step_io.max_batch
    }

    pub fn set_pp_external_io(&mut self, enabled: bool) {
        self.pp_external_io = enabled;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_pp_comms(
        &mut self,
        pp_recv_comm: Option<Comm>,
        pp_send_comm: Option<Comm>,
        pp_loop_comm: Option<Comm>,
        pp_recv_peer: i32,
        pp_send_peer: i32,
        pp_loop_peer: i32,
        pp_stage: usize,
        pp_size: usize,
    ) {
        self.pp_recv_comm = pp_recv_comm;
        self.pp_send_comm = pp_send_comm;
        self.pp_loop_comm = pp_loop_comm;
        self.pp_recv_peer = pp_recv_peer;
        self.pp_send_peer = pp_send_peer;
        self.pp_loop_peer = pp_loop_peer;
        self.pp_stage = pp_stage;
        self.pp_size = pp_size.max(1);
    }

    #[inline]
    pub(super) fn pp_send_needs_topk(&self) -> bool {
        !self.is_last_stage() && self.pp_size > 1 && !self.glm_cfg.is_full_indexer(self.end_layer)
    }

    #[inline]
    pub(super) fn pp_recv_needs_topk(&self) -> bool {
        !self.is_first_stage()
            && self.pp_size > 1
            && !self.glm_cfg.is_full_indexer(self.start_layer)
    }

    #[inline]
    fn pp_link_bpt(&self, link_idx: usize, has_aux87: bool, needs_topk: bool) -> usize {
        let h = self.hidden_size as usize;
        let base = match link_idx {
            0 => h * 2,
            1 => h * 4 + 4,
            2 if has_aux87 => h * 6,
            2 => h * 4,
            _ => h * 2,
        };
        base + if needs_topk {
            (GLM_IDX_TOPK as usize) * 4
        } else {
            0
        }
    }

    /// Bytes per token sent on forward link `stage -> stage + 1` (hidden + aux + optional topk).
    #[inline]
    pub fn pp_send_bytes_per_token(&self) -> usize {
        if self.is_last_stage() || self.pp_size <= 1 {
            return 0;
        }
        self.pp_link_bpt(
            self.pp_stage,
            self.end_layer > 59,
            self.pp_send_needs_topk(),
        )
    }

    /// Bytes per token received on forward link `stage - 1 -> stage`.
    #[inline]
    pub fn pp_recv_bytes_per_token(&self) -> usize {
        if self.is_first_stage() || self.pp_size <= 1 {
            return 0;
        }
        self.pp_link_bpt(
            self.pp_stage.saturating_sub(1),
            self.start_layer > 59,
            self.pp_recv_needs_topk(),
        )
    }

    #[inline]
    pub fn pp_recv_nbytes(&self, num_tokens: i32) -> usize {
        (num_tokens.max(0) as usize) * self.pp_recv_bytes_per_token()
    }

    #[inline]
    pub fn pp_send_nbytes(&self, num_tokens: i32) -> usize {
        (num_tokens.max(0) as usize) * self.pp_send_bytes_per_token()
    }

    /// Bytes transferred on the Stage-2 -> Stage-1 Cycle-0 return link (`hidden [M, H]` FP16).
    #[inline]
    pub fn pp_loop_nbytes(&self, num_tokens: i32) -> usize {
        if num_tokens <= 0 || self.pp_size <= 1 {
            0
        } else {
            (num_tokens as usize) * (self.hidden_size as usize) * 2
        }
    }

    #[inline]
    pub fn pp_recv_ring_ptrs(&self) -> ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize) {
        let cap = self.d_pp_recv_ring[0]
            .len()
            .min(self.d_pp_recv_ring[1].len());
        let ptrs = [
            DeviceMutPtr::from_buf(&self.d_pp_recv_ring[0]),
            DeviceMutPtr::from_buf(&self.d_pp_recv_ring[1]),
        ];
        (ptrs, DeviceMutPtr::from_buf(&self.d_pp_recv), cap)
    }

    pub fn pp_stage_recv_slot_to_graph(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let n = self.pp_recv_nbytes(num_tokens);
        let _ = d2d_checked(&self.d_pp_recv, &self.d_pp_recv_ring[slot & 1], n, stream)?;
        Ok(())
    }

    pub fn pp_stage_graph_to_send_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(false);
        }
        let n = self.pp_send_nbytes(num_tokens);
        d2d_checked(&self.d_pp_send_ring[slot & 1], &self.d_pp_send, n, stream)
    }

    fn send_fwd_buf(&self, buf: &DeviceBuffer, ntok: i32, s: OnecatStream) -> Result<()> {
        if self.is_last_stage() || self.pp_size <= 1 || ntok <= 0 || self.rank != 0 {
            return Ok(());
        }
        let c = self.pp_send_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "GLM-5.4 stage {} rank 0 missing pp_send_comm",
                self.pp_stage
            )
        })?;
        ops_comm::send(
            c,
            DevicePtr::from_buf(buf),
            self.pp_send_nbytes(ntok),
            self.pp_send_peer,
            s,
        )
    }

    fn send_loop_buf(&self, buf: &DeviceBuffer, ntok: i32, s: OnecatStream) -> Result<()> {
        if self.pp_stage != 2 || self.pp_size <= 1 || ntok <= 0 || self.rank != 0 {
            return Ok(());
        }
        let c = self
            .pp_loop_comm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GLM-5.4 stage 2 rank 0 missing pp_loop_comm"))?;
        ops_comm::send(
            c,
            DevicePtr::from_buf(buf),
            self.pp_loop_nbytes(ntok),
            self.pp_loop_peer,
            s,
        )
    }

    fn recv_loop_buf(&self, buf: &DeviceBuffer, ntok: i32, s: OnecatStream) -> Result<()> {
        if self.pp_stage != 1 || self.pp_size <= 1 || ntok <= 0 || self.rank != 0 {
            return Ok(());
        }
        let c = self
            .pp_loop_comm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GLM-5.4 stage 1 rank 0 missing pp_loop_comm"))?;
        ops_comm::recv(
            c,
            DeviceMutPtr::from_buf(buf),
            self.pp_loop_nbytes(ntok),
            self.pp_loop_peer,
            s,
        )
    }

    pub fn pp_recv_ib_rank0(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        if self.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let c = self.pp_recv_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "GLM-5.4 stage {} rank 0 missing pp_recv_comm",
                self.pp_stage
            )
        })?;
        let n = self.pp_recv_nbytes(num_tokens);
        ops_comm::recv(
            c,
            DeviceMutPtr::from_buf(&self.d_pp_recv),
            n,
            self.pp_recv_peer,
            stream,
        )
    }

    pub fn pp_broadcast_recv_tp(
        &self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.tp_size <= 1 {
            return Ok(());
        }
        let c = require_comm(tp_comm, "GLM-5.4 pp_broadcast_recv_tp")?;
        let n = self.pp_recv_nbytes(num_tokens);
        ops_comm::broadcast(c, DeviceMutPtr::from_buf(&self.d_pp_recv), n, 0, stream)
    }

    pub fn pp_send_ib_rank0_direct(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        self.send_fwd_buf(&self.d_pp_send, num_tokens, stream)
    }

    pub fn pp_send_ib_rank0_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.send_fwd_buf(&self.d_pp_send_ring[slot & 1], num_tokens, stream)
    }

    #[inline]
    fn can_async_loop_ring(
        &self,
        want_stage: usize,
        ring: &[DeviceBuffer; PP_RING_SLOTS],
        num_tokens: i32,
    ) -> bool {
        if self.pp_stage != want_stage || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return false;
        }
        let n = self.pp_loop_nbytes(num_tokens);
        n > 0 && n <= ring[0].len().min(ring[1].len()) && n <= self.d_pp_loop_buf.len()
    }

    #[inline]
    pub fn can_async_loop_send(&self, num_tokens: i32) -> bool {
        self.can_async_loop_ring(2, &self.d_pp_loop_send_ring, num_tokens)
    }

    #[inline]
    pub fn can_async_loop_recv(&self, num_tokens: i32) -> bool {
        self.can_async_loop_ring(1, &self.d_pp_loop_recv_ring, num_tokens)
    }

    /// Stage 2 rank 0 copies `d_pp_loop_buf -> d_pp_loop_send_ring[slot]` (~3 us) for async IB send.
    pub fn pp_stage_loop_to_send_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if !self.can_async_loop_send(num_tokens) {
            return Ok(false);
        }
        let n = self.pp_loop_nbytes(num_tokens);
        d2d_checked(
            &self.d_pp_loop_send_ring[slot & 1],
            &self.d_pp_loop_buf,
            n,
            stream,
        )
    }

    /// Stage 2 rank 0 sends `d_pp_loop_send_ring[slot]` back to Stage 1 on `pp_loop_send_stream`.
    pub fn pp_loop_send_ib_rank0_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.send_loop_buf(&self.d_pp_loop_send_ring[slot & 1], num_tokens, stream)
    }

    /// Stage 2 rank 0 sends Cycle-0 post-gate `d_pp_loop_buf` (`hidden`) back to Stage 1 rank 0.
    pub fn pp_loop_send_ib_rank0(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        self.send_loop_buf(&self.d_pp_loop_buf, num_tokens, stream)
    }

    /// Stage 1 rank 0 posts async `ncclRecv` into `d_pp_loop_recv_ring[slot]` on `pp_loop_recv_stream`.
    pub fn pp_loop_recv_ib_rank0_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if !self.can_async_loop_recv(num_tokens) {
            return Ok(false);
        }
        self.recv_loop_buf(&self.d_pp_loop_recv_ring[slot & 1], num_tokens, stream)?;
        Ok(true)
    }

    /// Stage 1 rank 0 copies `d_pp_loop_recv_ring[slot] -> d_pp_loop_buf` before TP4 broadcast.
    pub fn pp_stage_loop_recv_slot_to_buf(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.can_async_loop_recv(num_tokens) {
            return Ok(());
        }
        let n = self.pp_loop_nbytes(num_tokens);
        let _ = d2d_checked(
            &self.d_pp_loop_buf,
            &self.d_pp_loop_recv_ring[slot & 1],
            n,
            stream,
        )?;
        Ok(())
    }

    /// Stage 1 rank 0 receives Cycle-0 post-gate `d_pp_loop_buf` (`hidden`) from Stage 2 rank 0.
    pub fn pp_loop_recv_ib_rank0(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        self.recv_loop_buf(&self.d_pp_loop_buf, num_tokens, stream)
    }

    /// Stage 1 broadcasts `d_pp_loop_buf` from rank 0 across local TP4 ranks over NVLink.
    pub fn pp_loop_broadcast_tp(
        &self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pp_stage != 1 || self.pp_size <= 1 || num_tokens <= 0 || self.tp_size <= 1 {
            return Ok(());
        }
        let c = require_comm(tp_comm, "GLM-5.4 pp_loop_broadcast_tp")?;
        let n = self.pp_loop_nbytes(num_tokens);
        ops_comm::broadcast(c, DeviceMutPtr::from_buf(&self.d_pp_loop_buf), n, 0, stream)
    }

    /// Returns `true` when alternate Pass-B metadata staging (`step_io_b`) is allocated on this stage.
    #[inline]
    pub fn has_step_io_alt(&self) -> bool {
        self.step_io_b.is_some()
    }

    /// Uploads Pass-B padded metadata into `step_io_b` (on `copy_stream` overlapped with Pass A).
    pub fn prepare_step_io_alt(
        &mut self,
        input: &StepInput,
        bucket_batch: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(ref mut alt) = self.step_io_b else {
            return Ok(false);
        };
        alt.prepare_verify_step_replay(
            input,
            bucket_batch,
            verify_k.max(1),
            self.dummy_kv_block,
            self.dummy_state_slot,
            stream,
        )?;
        Ok(true)
    }

    /// Copies Pass-B device metadata `step_io_b -> step_io` on `compute_stream`, skipping unused
    /// (`d_token_ids`, `d_seq_lens`) and shape-invariant (`d_query_start_loc`, `d_token_to_seq`
    /// when `same_shape`) fields and coalescing multi-row `d_block_table` D2D.
    pub fn copy_step_io_alt_to_main(
        &mut self,
        bucket_batch: usize,
        actual_b: usize,
        verify_k: usize,
        max_blocks_per_seq: usize,
        same_shape: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(ref alt) = self.step_io_b else {
            return Ok(false);
        };
        if bucket_batch == 0 {
            return Ok(true);
        }
        let (ntok, main) = (bucket_batch * verify_k.max(1), &mut self.step_io);
        let (stride, real_b) = (main.max_blocks_per_seq_cap, actual_b.min(bucket_batch));
        let copy_cols = max_blocks_per_seq.max(1).min(stride);
        main.invalidate_bt_shadow();
        let _ = d2d_checked(&main.d_positions, &alt.d_positions, ntok * 4, stream)?;
        let _ = d2d_checked(
            &main.d_state_slots,
            &alt.d_state_slots,
            bucket_batch * 4,
            stream,
        )?;
        if !same_shape {
            let qs_nb = (bucket_batch + 1) * 4;
            let _ = d2d_checked(
                &main.d_query_start_loc,
                &alt.d_query_start_loc,
                qs_nb,
                stream,
            )?;
            let _ = d2d_checked(&main.d_token_to_seq, &alt.d_token_to_seq, ntok * 4, stream)?;
        }
        // `alt.d_block_table` keeps `-1` in `[row_len..stride]`; coalesce <= 512 KiB into 1 D2D.
        let last = bucket_batch - 1;
        let last_cols = if last < real_b { copy_cols } else { 1 };
        let last_span = last_cols.max(main.row_bt_len(last)).min(stride);
        let coal_nb = (last * stride + last_span) * 4;
        let bt_cap = main.d_block_table.len().min(alt.d_block_table.len());
        if bucket_batch > 1 && coal_nb > 0 && coal_nb <= (512 * 1024).min(bt_cap) {
            d2d_off(
                &main.d_block_table,
                0,
                &alt.d_block_table,
                0,
                coal_nb,
                stream,
            )?;
            for s in 0..bucket_batch {
                main.set_row_bt_len(s, if s < real_b { copy_cols } else { 1 });
            }
            return Ok(true);
        }
        for s in 0..bucket_batch {
            let row_cols = if s < real_b { copy_cols } else { 1 };
            let nb = row_cols.max(main.row_bt_len(s)).min(stride) * 4;
            let off = s * stride * 4;
            if off + nb <= bt_cap {
                d2d_off(
                    &main.d_block_table,
                    off,
                    &alt.d_block_table,
                    off,
                    nb,
                    stream,
                )?;
            }
            main.set_row_bt_len(s, row_cols);
        }
        Ok(true)
    }

    fn xfer_pp_forward(&self, pack: bool, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        let link = if pack {
            self.pp_stage
        } else if self.pp_stage > 0 {
            self.pp_stage - 1
        } else {
            return Ok(());
        };
        if link > 2 {
            return Ok(());
        }
        let h_bytes = (num_tokens as usize) * (self.hidden_size as usize) * 2;
        let beta_bytes = (num_tokens as usize) * 4;
        let topk_bytes = (num_tokens as usize) * (GLM_IDX_TOPK as usize) * 4;
        let mut off = 0usize;
        let mut copy = |buf: &DeviceBuffer, nb: usize| -> Result<()> {
            if pack {
                d2d_off(&self.d_pp_send, off, buf, 0, nb, stream)?;
            } else {
                d2d_off(buf, 0, &self.d_pp_recv, off, nb, stream)?;
            }
            off += nb;
            Ok(())
        };
        copy(&self.d_hidden, h_bytes)?;
        match link {
            0 => {}
            1 => {
                copy(&self.d_x_entry, h_bytes)?;
                copy(&self.d_beta_f32, beta_bytes)?;
            }
            2 => {
                copy(&self.d_aux_81, h_bytes)?;
                let has_aux87 = if pack {
                    self.end_layer > 59
                } else {
                    self.start_layer > 59
                };
                if has_aux87 {
                    copy(&self.d_aux_87, h_bytes)?;
                }
            }
            _ => {}
        }
        let needs_topk = if pack {
            self.pp_send_needs_topk()
        } else {
            self.pp_recv_needs_topk()
        };
        if needs_topk {
            copy(&self.d_cur_topk, topk_bytes)?;
        }
        Ok(())
    }

    pub(super) fn pack_pp_forward_send(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        self.xfer_pp_forward(true, num_tokens, stream)
    }

    pub(super) fn unpack_pp_forward_recv(
        &self,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.xfer_pp_forward(false, num_tokens, stream)
    }

    /// Copies physical KV + Indexer blocks `(src_vblock -> dst_vblock)` across DCP=4 ranks.
    pub fn copy_kv_blocks(
        &mut self,
        _tp_comm: Option<&Comm>,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let n = src_blocks.len().min(dst_blocks.len());
        if n == 0 {
            return Ok(());
        }
        let (cap, bs) = (self.h_kv_copy_src.len(), self.block_size);
        let mut off = 0usize;
        while off < n {
            let cur = (n - off).min(cap);
            self.h_kv_copy_src.as_mut_slice()[..cur].copy_from_slice(&src_blocks[off..off + cur]);
            self.h_kv_copy_dst.as_mut_slice()[..cur].copy_from_slice(&dst_blocks[off..off + cur]);
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&self.d_kv_copy_src),
                &self.h_kv_copy_src.as_slice()[..cur],
                stream,
            )?;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&self.d_kv_copy_dst),
                &self.h_kv_copy_dst.as_slice()[..cur],
                stream,
            )?;
            let run_dcp = |buf: &DeviceBuffer, bpb: i32| -> Result<()> {
                ops_mla::kv_block_copy_bytes(
                    &ops_mla::KvBlockCopyBytesArgs {
                        cache_bytes: DeviceMutPtr::from_buf(buf),
                        src_vblocks: DevicePtr::from_buf(&self.d_kv_copy_src),
                        dst_vblocks: DevicePtr::from_buf(&self.d_kv_copy_dst),
                        num_pairs: cur as i32,
                        bytes_per_block: bpb,
                        dcp_size: self.dcp_size as i32,
                        dcp_rank: self.dcp_rank as i32,
                        virtual_dummy_block: self.dummy_kv_block,
                        phys_dummy_block: self.phys_dummy_kv_block,
                    },
                    stream,
                )
            };
            for li in 0..self.layers.len() {
                run_dcp(&self.c_kv_i8[li], bs * GLM_LATENT_DIM)?;
                run_dcp(&self.c_kv_scales[li], bs * 32)?;
                run_dcp(&self.k_rope_fp16[li], bs * GLM_ROPE_DIM * 2)?;
            }
            for ii in 0..self.k_idx_i8.len() {
                run_dcp(&self.k_idx_i8[ii], bs * GLM_IDX_DIM)?;
                run_dcp(&self.k_idx_scales[ii], bs * 8)?;
            }
            if let Some(ref df) = self.dflash2 {
                let sh = df.shared();
                let data_bpb = ((bs as usize)
                    * (sh.local_kv_heads as usize)
                    * (sh.head_dim as usize)
                    * sh.host.kv_codec.bytes_per_elem_x2())
                    / 2;
                let scale_bpb = if sh.host.kv_codec.has_scales() {
                    (bs as usize) * (sh.local_kv_heads as usize) * 4
                } else {
                    0
                };
                let run_df = |buf: &DeviceBuffer, byte_off: usize, bpb: usize| -> Result<()> {
                    ops_mla::kv_block_copy_bytes(
                        &ops_mla::KvBlockCopyBytesArgs {
                            cache_bytes: DeviceMutPtr::from_buf_offset(buf, byte_off),
                            src_vblocks: DevicePtr::from_buf(&self.d_kv_copy_src),
                            dst_vblocks: DevicePtr::from_buf(&self.d_kv_copy_dst),
                            num_pairs: cur as i32,
                            bytes_per_block: bpb as i32,
                            dcp_size: 1,
                            dcp_rank: 0,
                            virtual_dummy_block: self.dummy_kv_block,
                            phys_dummy_block: self.dummy_kv_block,
                        },
                        stream,
                    )
                };
                for d in 0..sh.num_layers {
                    run_df(&sh.k_caches[d], 0, data_bpb)?;
                    run_df(&sh.v_caches[d], 0, data_bpb)?;
                    if scale_bpb > 0 {
                        run_df(&sh.k_caches[d], sh.df_scale_off, scale_bpb)?;
                        run_df(&sh.v_caches[d], sh.df_scale_off, scale_bpb)?;
                    }
                }
            }
            off += cur;
        }
        Ok(())
    }

    fn copy_loop_topk_bank(
        &self,
        save: bool,
        bank: usize,
        ntok: i32,
        s: OnecatStream,
    ) -> Result<()> {
        if self.d_saved_loop_topk.is_empty() || ntok <= 0 {
            return Ok(());
        }
        let bytes = (ntok as usize) * (GLM_IDX_TOPK as usize) * 4;
        for (main, slot) in self
            .d_saved_loop_topk
            .iter()
            .zip(self.d_saved_loop_topk_banks[bank & 1].iter())
        {
            let (src, dst) = if save { (main, slot) } else { (slot, main) };
            let _ = d2d_checked(dst, src, bytes.min(src.len()).min(dst.len()), s)?;
        }
        Ok(())
    }

    pub fn save_loop_topk_bank(
        &self,
        bank: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.copy_loop_topk_bank(true, bank, num_tokens, stream)
    }

    pub fn load_loop_topk_bank(
        &self,
        bank: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.copy_loop_topk_bank(false, bank, num_tokens, stream)
    }

    pub(super) fn copy_win_ring_slots(
        &self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if copies.is_empty() || self.win_ring_fp16.is_empty() {
            return Ok(());
        }
        let slot_bytes = (GLM_WIN_RING_LEN as usize) * (GLM_KV_DIM as usize) * 2;
        for &(src, dst) in copies {
            if src < 0 || dst < 0 || src == dst {
                continue;
            }
            let (src_off, dst_off) = ((src as usize) * slot_bytes, (dst as usize) * slot_bytes);
            for ring in &self.win_ring_fp16 {
                if src_off + slot_bytes <= ring.len() && dst_off + slot_bytes <= ring.len() {
                    d2d_off(ring, dst_off, ring, src_off, slot_bytes, stream)?;
                }
            }
        }
        Ok(())
    }

    pub fn warmup_comm(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(c) = tp_comm {
            let _ = self.lm_head.ensure_p2p_ll_ready(Some(c), false)?;
            if self.dcp_size == 4 && self.local_q_heads == 16 {
                let dcp_c = self.dcp_comm.as_ref().unwrap_or(c);
                let o_row_elems = (self.local_q_heads as usize) * (GLM_LATENT_DIM as usize);
                let fixed_o_bytes = (self.dcp_chunk_rows * o_row_elems * 2).next_multiple_of(256);
                let _ = ops_mla::attn_mla_dcp_latent576_p2p(
                    sess,
                    dcp_c,
                    &onecat_ops::OnecatMlaDcpLatent576AttnDesc {
                        q_fp16: self.d_q_full.as_ptr(),
                        out_local_fp16: self.d_o_a2a.as_mut_ptr(),
                        lse_local_fp32: DeviceMutPtr::from_buf_offset(&self.d_o_a2a, fixed_o_bytes)
                            .as_typed_mut_ptr::<f32>(),
                        num_tokens: 0,
                        ..Default::default()
                    },
                    stream,
                );
            }
            c.barrier(stream)?;
        }
        stream_sync(stream)?;
        Ok(())
    }
}
