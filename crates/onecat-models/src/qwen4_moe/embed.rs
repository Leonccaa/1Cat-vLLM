// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Embeddings: one pass without sampling, its hidden states pooled.

use anyhow::Result;
use onecat_ops::{Comm, DevicePtr, OnecatStream, Session};

use crate::blocks::{
    PoolingStrategy, build_dummy_embed_step, pool_and_normalize, read_fp16_hidden_f32,
};
use crate::{ModelRunner, StepInput};

use super::Qwen4MoeRank;

impl Qwen4MoeRank {
    pub(super) fn embed_step_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        step: &StepInput,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        self.vision.encode_staged(sess, comm, stream)?;
        let dims = step.forward_dims();
        self.forward_target_layers(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            DevicePtr::null(),
            false,
            stream,
        )?;
        self.vision.clear_pending();
        let hidden = read_fp16_hidden_f32(
            &self.scratch.d_hidden,
            dims.num_tokens as usize,
            self.shared.hidden_size as usize,
            self.shared.rank,
            stream,
        )?;
        Ok(Some(hidden))
    }

    pub(super) fn embed_tokens_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        token_ids: &[i32],
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let step = build_dummy_embed_step(
            token_ids,
            self.active_dummy_kv_block(),
            self.shared.kv_arena.block_size,
            self.shared.gdn_pool.dummy_slot,
        )?;
        self.prepare_step(sess, &step, stream)?;
        let Some(hidden) = self.embed_step_impl(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.shared.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.shared.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }

    pub(super) fn warmup_comm_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head
            .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        if let Some(ref mut mtp) = self.mtp
            && let Some(ref mut own) = mtp.own_lm_head
        {
            own.reconcile_optional_packs_lockstep(sess, comm, stream)?;
        }
        let sh = &self.shared;
        if sh.use_hc
            && sh.tp_size == 4
            && matches!(sh.hidden_size, 2048 | 2560)
            && let Some(c) = comm
        {
            let _ = self.exec_view(false).ensure_hc_peer_pool(sess, c, stream);
        }
        if self.lm_head.is_sharded() || self.dflash2.is_some() || sh.use_hc {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        if let Some(ref mtp) = self.mtp
            && let Some(ref own) = mtp.own_lm_head
            && own.is_sharded()
        {
            let _ = own.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    }
}
