// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Qwen3.5 / Qwen3.8 Dense Native MTP Lossless Leviathan Stochastic Drafting.
// Delegates QPN8 Top-32 sampling to shared `blocks/spec_stochastic`. Zero unsafe.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::blocks::{STOCHASTIC_DRAFT_TOPK, sample_qpn8_draft_step};
use crate::{DraftSamplingSpec, DraftTopKDist};

use super::super::Qwen35DenseRank;
use super::super::mtp_layer::MtpPostKvMode;

impl Qwen35DenseRank {
    /// Executes lossless Leviathan stochastic drafting (`step 0..k`) for native Qwen3.5 /
    /// Qwen3.8 Dense MTP using shared QPN8 Top-32 sampling, populating `step_io.d_token_ids`,
    /// `mtp.h_round_out`, and `mtp.last_draft_dist`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen35_dense) fn run_mtp_draft_steps_stochastic(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        actual_b: usize,
        eff_b: usize,
        k: usize,
        max_kv_len: i32,
        dst_stride: i32,
        specs: &[DraftSamplingSpec],
        stream: OnecatStream,
    ) -> Result<()> {
        let total_drafts = actual_b * k;
        let mut dist = DraftTopKDist {
            draft_tokens: vec![0i32; total_drafts],
            ids: vec![-1i32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            probs: vec![0.0f32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            top_k: STOCHASTIC_DRAFT_TOPK,
        };
        {
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MTP not initialized"))?;
            let h0 = DevicePtr::from_buf(&mtp.d_in_hidden);
            let out_tok = DeviceMutPtr::from_buf(&mtp.d_draft_next_tok);
            sample_qpn8_draft_step(
                &mut mtp.stochastic,
                sess,
                comm,
                &self.lm_head,
                h0,
                specs,
                actual_b,
                k,
                0,
                None,
                out_tok,
                &mut dist,
                stream,
            )?;
        }
        self.launch_mtp_advance_draft(eff_b as i32, k as i32, 0, stream)?;
        for s in 1..k {
            let (tok_p, in_h, pos_p, slot_p, sl_p, qs_p) = {
                let mtp = self.mtp_ref()?;
                (
                    DevicePtr::from_buf(&mtp.d_token_ids),
                    DevicePtr::from_buf(&mtp.d_in_hidden),
                    DevicePtr::from_buf(&mtp.d_positions),
                    DevicePtr::from_buf(&mtp.d_slot_mapping),
                    DevicePtr::from_buf(&mtp.d_seq_lens),
                    DevicePtr::from_buf(&mtp.d_query_start_loc),
                )
            };
            self.forward_mtp_layer_core(
                sess,
                comm,
                tok_p,
                in_h,
                pos_p,
                slot_p,
                DevicePtr::from_buf(&self.step_io.d_block_table),
                sl_p,
                qs_p,
                eff_b as i32,
                eff_b as i32,
                1,
                max_kv_len,
                dst_stride,
                MtpPostKvMode::Full,
                stream,
            )?;
            let h_s = DevicePtr::from_buf(&self.scratch.d_hidden);
            {
                let mtp = self
                    .mtp
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("MTP not initialized"))?;
                let out_tok = DeviceMutPtr::from_buf(&mtp.d_draft_next_tok);
                sample_qpn8_draft_step(
                    &mut mtp.stochastic,
                    sess,
                    comm,
                    &self.lm_head,
                    h_s,
                    specs,
                    actual_b,
                    k,
                    s,
                    None,
                    out_tok,
                    &mut dist,
                    stream,
                )?;
            }
            self.launch_mtp_advance_draft(eff_b as i32, k as i32, s as i32, stream)?;
            if s + 1 < k {
                let mtp = self.mtp_ref()?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&mtp.d_in_hidden),
                    h_s,
                    eff_b * (self.shared.hidden_size as usize) * 2,
                    stream,
                )?;
            }
        }
        let mtp = self.mtp_mut()?;
        mtp.h_round_out[..total_drafts].copy_from_slice(&dist.draft_tokens[..total_drafts]);
        mtp.last_draft_dist = Some(dist);
        Ok(())
    }

    /// Byte footprint per physical KV block of paged speculative draft KV (`DFlash2` or standalone `MTP`).
    pub(crate) fn paged_draft_kv_bytes(&self) -> usize {
        if let Some(ref df) = self.dflash2 {
            return df.shared.paged_kv_bytes_per_block();
        }
        if let Some(ref mtp) = self.mtp {
            let (data, scale) = self.mtp_kv_block_strides(mtp.shared.kv_codec);
            return mtp.shared.kv.host_bytes_per_block(data, scale);
        }
        0
    }

    pub(crate) fn evict_paged_draft_kv_async(
        &self,
        block_id: usize,
        dst_host_buf: onecat_ops::HostMutPtr,
        dma_stream: OnecatStream,
    ) -> Result<usize> {
        if let Some(ref df) = self.dflash2 {
            return df.shared.evict_paged_kv_block_to_host_async(
                block_id,
                dst_host_buf,
                dma_stream,
            );
        }
        if let Some(ref mtp) = self.mtp {
            let (data, scale) = self.mtp_kv_block_strides(mtp.shared.kv_codec);
            return mtp.shared.kv.evict_block_to_host_async(
                block_id,
                data,
                scale,
                dst_host_buf,
                dma_stream,
            );
        }
        Ok(0)
    }

    pub(crate) fn prefetch_paged_draft_kv_async(
        &self,
        src_host_buf: onecat_ops::HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
    ) -> Result<usize> {
        if let Some(ref df) = self.dflash2 {
            return df.shared.prefetch_paged_kv_block_from_host_async(
                src_host_buf,
                block_id,
                dma_stream,
            );
        }
        if let Some(ref mtp) = self.mtp {
            let (data, scale) = self.mtp_kv_block_strides(mtp.shared.kv_codec);
            return mtp.shared.kv.prefetch_block_from_host_async(
                src_host_buf,
                block_id,
                data,
                scale,
                dma_stream,
            );
        }
        Ok(0)
    }

    #[inline]
    fn mtp_kv_block_strides(&self, codec: onecat_ops::OnecatKvCodec) -> (usize, usize) {
        let bs = self.shared.kv_arena.block_size as usize;
        let kv_h = self.shared.kv_arena.local_kv_heads as usize;
        let hd = self.shared.kv_arena.head_dim as usize;
        let elem_x2 = match codec {
            onecat_ops::OnecatKvCodec::ONECAT_KV_FP16 => 4,
            _ => 2,
        };
        let data = (bs * kv_h * hd * elem_x2) / 2;
        let scale = if codec == onecat_ops::OnecatKvCodec::ONECAT_KV_FP16 {
            0
        } else {
            bs * kv_h * std::mem::size_of::<f32>()
        };
        (data, scale)
    }
}
