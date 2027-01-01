// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Embeddings: one pass without sampling, its hidden states pooled.

use anyhow::Result;
use onecat_ops::{Comm, OnecatStream, Session};

use crate::blocks::{
    PoolingStrategy, build_dummy_embed_step, pool_and_normalize, read_fp16_hidden_f32,
};
use crate::{ModelRunner, StepInput};

use super::decode_rows::DECODE_ROWS_MAX_TOKENS;
use super::types::{Mistral5ExecView, Mistral5Rank};

impl Mistral5Rank {
    pub(super) fn embed_step_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        step: &StepInput,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        let dims = step.forward_dims();
        let ev = Mistral5ExecView {
            split: None,
            shared: &self.shared,
            scratch: &self.scratch,
            step_io: &self.step_io,
            d_gdn_state_slots: &self.d_gdn_state_slots,
            d_embed_local_ids: None,
            allow_fused_1stage_ar: true,
            rows_max: DECODE_ROWS_MAX_TOKENS,
        };
        ev.forward_backbone(sess, comm, dims, None, Some(&mut self.vision), None, stream)?;
        let hidden = read_fp16_hidden_f32(
            &self.scratch.d_hidden,
            dims.num_tokens as usize,
            self.shared.ctx.hidden_size as usize,
            self.shared.ctx.rank,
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
            self.shared.dsa_kv.virtual_dummy_block,
            self.shared.dsa_kv.block_size,
            self.shared.gdn_pool.dummy_slot,
        )?;
        self.prepare_step(sess, &step, stream)?;
        let Some(hidden) = self.embed_step_impl(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.shared.ctx.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.shared.ctx.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }
}
