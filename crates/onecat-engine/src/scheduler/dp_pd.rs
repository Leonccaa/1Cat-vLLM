// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Intra-Node Disaggregated PD SHM Handoff on `DpLockstepScheduler`.

use std::time::Instant;

use onecat_kv::PrefixKey;
use onecat_ops::{CompiledKvTransfer, CompiledRunner, OnecatKvTransferKind};
use tokio::sync::oneshot;

use crate::pd_wire::{CompiledPdActivateOutcome, CompiledPdActivateSpec};
use crate::request::{TokenLogprobInfo, VisionImageInput};
use crate::tokenizer::TokenizerDecode;

use super::detokenizer::SeqDetokState;
use super::dp_commit::apply_seq_tokens;
use super::dp_coordinator::{DpActiveSeq, DpLockstepScheduler};
use super::dp_policy::vision_salted_prefix_tokens;
use super::pd_handoff::PdPrefillReady;

/// Pending Prefill-role request registered on `DpLockstepScheduler` until final prefill completes.
pub(crate) struct PendingCompiledPdPrefill {
    pub(crate) xfer_id: u64,
    pub(crate) skip_blocks: usize,
    pub(crate) ready_tx: oneshot::Sender<anyhow::Result<PdPrefillReady>>,
}

/// Completed Prefill-role request awaiting `PD_EXPORT` completion before replying to Decode node.
pub(crate) struct CompletedCompiledPdPrefill {
    pub(crate) ready_tx: oneshot::Sender<anyhow::Result<PdPrefillReady>>,
    pub(crate) ready: PdPrefillReady,
}

impl DpLockstepScheduler {
    /// Read-only peek of resident full prefix blocks on DP 0 for delta-only PD KV transfer.
    pub fn pd_peek_prefix_blocks(
        &self,
        prompt_tokens: &[i32],
        vision_images: &[VisionImageInput],
        lora_hash: u64,
    ) -> usize {
        if !self.cfg.enable_prefix_cache || prompt_tokens.len() <= self.cfg.block_size {
            return 0;
        }
        let bs = self.cfg.block_size.max(1);
        let max_blocks = (prompt_tokens.len() - 1) / bs;
        if max_blocks == 0 {
            return 0;
        }
        let salted = vision_salted_prefix_tokens(prompt_tokens, vision_images, bs);
        let Some(part) = self.partitions.first() else {
            return 0;
        };
        part.kv_pool
            .match_prompt_prefix_blocks_for_lora(&salted, lora_hash)
            .min(max_blocks)
    }

    /// Registers a Prefill-role request so completion exports delta KV to shared POSIX SHM.
    pub fn pd_register_prefill(
        &mut self,
        seq_id: u64,
        xfer_id: u64,
        decode_cached_blocks: usize,
        ready_tx: oneshot::Sender<anyhow::Result<PdPrefillReady>>,
    ) {
        self.pd_pending_prefills.insert(
            seq_id,
            PendingCompiledPdPrefill {
                xfer_id,
                skip_blocks: decode_cached_blocks,
                ready_tx,
            },
        );
    }

    /// Captures final prefill outputs and queues `ONECAT_KV_XFER_PD_EXPORT` before slot release.
    pub(super) fn pd_on_prefill_done(
        &mut self,
        seq_id: u64,
        first_token: i32,
        first_logprob: Option<TokenLogprobInfo>,
    ) -> bool {
        let Some(pending) = self.pd_pending_prefills.remove(&seq_id) else {
            return false;
        };
        let Some(seq) = self.active.get(&seq_id) else {
            let _ = pending
                .ready_tx
                .send(Err(anyhow::anyhow!("PD prefill seq missing at commit")));
            return true;
        };
        let dp = seq.dp_rank;
        let bs = self.cfg.block_size.max(1);
        let prompt_len = seq.req.prompt_tokens.len();
        let total_blocks = prompt_len.div_ceil(bs);
        let skip_blocks = pending.skip_blocks.min(total_blocks.saturating_sub(1));
        let src_pages = self.partitions[dp]
            .kv_pool
            .block_table(seq_id)
            .map(<[i32]>::to_vec)
            .unwrap_or_default();
        if src_pages.len() < total_blocks {
            let _ = pending.ready_tx.send(Err(anyhow::anyhow!(
                "PD prefill block table len {} < total_blocks {}",
                src_pages.len(),
                total_blocks
            )));
            return true;
        }
        self.pending_kv_transfers.push(CompiledKvTransfer {
            kind: OnecatKvTransferKind::ONECAT_KV_XFER_PD_EXPORT,
            src_dp: dp as u32,
            dst_dp: 0,
            src_slot: seq.req_slot,
            dst_slot: -1,
            prefix_hash: pending.xfer_id,
            src_pages: src_pages[..total_blocks].to_vec(),
            dst_pages: Vec::new(),
            pd_params: [prompt_len as u32, skip_blocks as u32, 0],
        });
        let cached_tokens = seq.detok.cached_tokens;
        self.completed_pd_prefills.push(CompletedCompiledPdPrefill {
            ready_tx: pending.ready_tx,
            ready: PdPrefillReady {
                xfer_id: pending.xfer_id,
                first_token,
                first_logprob,
                initial_drafts: None,
                has_dspark_ctx: true,
                prefill_cached_tokens: cached_tokens,
                total_blocks,
                block_parities: vec![0u8; total_blocks],
            },
        });
        self.total_completion_tokens = self.total_completion_tokens.saturating_add(1);
        true
    }

    /// Replies to all Decode peers whose `PD_EXPORT` SHM transfer just finished.
    pub fn pd_flush_completed_prefills(&mut self, kv_ok: bool) {
        for done in self.completed_pd_prefills.drain(..) {
            if kv_ok {
                let _ = done.ready_tx.send(Ok(done.ready));
            } else {
                let _ = done
                    .ready_tx
                    .send(Err(anyhow::anyhow!("Gaudi2 PD_EXPORT SHM transfer failed")));
            }
        }
    }

    /// Fails any pending PD prefills on shutdown/abort.
    pub fn pd_abort_pending_prefills(&mut self, msg: &str) {
        for (_, p) in self.pd_pending_prefills.drain() {
            let _ = p.ready_tx.send(Err(anyhow::anyhow!("{msg}")));
        }
        for c in self.completed_pd_prefills.drain(..) {
            let _ = c.ready_tx.send(Err(anyhow::anyhow!("{msg}")));
        }
    }

    /// Imports an exported SHM KV payload into DP 0 on Decode node and activates immediate Decode.
    pub(crate) fn pd_try_activate_compiled_decode<T: TokenizerDecode>(
        &mut self,
        spec: Box<CompiledPdActivateSpec>,
        runner: &CompiledRunner,
        tokenizer: &T,
    ) -> CompiledPdActivateOutcome {
        let dp = 0usize;
        let bs = self.cfg.block_size.max(1);
        let prompt_len = spec.req.prompt_tokens.len();
        let total_blocks = prompt_len.div_ceil(bs);
        if total_blocks == 0 || total_blocks != spec.total_blocks {
            return CompiledPdActivateOutcome::Fatal(format!(
                "PD decode block count mismatch: local={total_blocks} remote={}",
                spec.total_blocks
            ));
        }
        let Some(dst_slot) = self.partitions[dp].alloc_slot() else {
            return CompiledPdActivateOutcome::Busy(spec);
        };

        let lora_hash = spec.req.lora_hash();
        let skip_blocks = spec.skip_blocks.min(total_blocks.saturating_sub(1));
        let salted =
            vision_salted_prefix_tokens(&spec.req.prompt_tokens, &spec.req.vision_images, bs);
        let key = if skip_blocks > 0 && self.cfg.enable_prefix_cache {
            PrefixKey::from_tokens_for_lora(&salted[..skip_blocks * bs], bs, lora_hash)
        } else {
            PrefixKey::default()
        };
        let parities = vec![0u8; total_blocks];
        let reserve = match self.partitions[dp]
            .kv_pool
            .reserve_remote_sequence_with_key(spec.req.id, prompt_len, &key, &parities, lora_hash)
        {
            Ok(r) => r,
            Err(_) => {
                self.partitions[dp].free_slot(dst_slot);
                return CompiledPdActivateOutcome::Busy(spec);
            }
        };
        self.drain_evicted_dp(dp);

        if reserve.cached_blocks < skip_blocks {
            // Rare eviction race between PeekPrefix and Activate: rollback cleanly and ask caller for full export.
            self.partitions[dp].kv_pool.free_sequence(spec.req.id);
            self.drain_evicted_dp(dp);
            self.partitions[dp].free_slot(dst_slot);
            return CompiledPdActivateOutcome::NeedFullExport(spec);
        }

        let t_imp = Instant::now();
        let import_op = CompiledKvTransfer {
            kind: OnecatKvTransferKind::ONECAT_KV_XFER_PD_IMPORT,
            src_dp: 0,
            dst_dp: dp as u32,
            src_slot: -1,
            dst_slot,
            prefix_hash: spec.xfer_id,
            src_pages: Vec::new(),
            dst_pages: reserve.all_block_ids.clone(),
            pd_params: [prompt_len as u32, skip_blocks as u32, 1u32],
        };
        if let Err(e) = runner.kv_transfer(&[import_op]) {
            self.partitions[dp].kv_pool.free_sequence(spec.req.id);
            self.drain_evicted_dp(dp);
            self.partitions[dp].free_slot(dst_slot);
            return CompiledPdActivateOutcome::Fatal(format!("Gaudi2 PD_IMPORT failed: {e}"));
        }
        let xfer_ms = t_imp.elapsed().as_secs_f64() * 1e3;

        let seq_id = spec.req.id;
        let first_token = spec.first_token;
        let first_lp = spec
            .first_logprob
            .as_ref()
            .map_or(f32::NAN, |lp| lp.logprob);
        let cached_reported = spec.prefill_cached_tokens.max(reserve.cached_tokens);
        let all_tokens = spec.req.prompt_tokens.clone();
        let detok = SeqDetokState::new(
            prompt_len,
            cached_reported,
            spec.req.sampling.stop_strings.clone(),
            spec.req.tx.clone(),
        );
        self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(prompt_len as u64);
        let mut seq = DpActiveSeq {
            req: spec.req,
            dp_rank: dp,
            req_slot: dst_slot,
            prompt_processed: prompt_len,
            kv_len: prompt_len,
            parent_prefix_hash: None,
            last_token_at: Some(Instant::now()),
            generated_tokens: Vec::new(),
            all_tokens,
            detok,
        };
        let done = apply_seq_tokens(
            &mut seq,
            &[first_token],
            &[first_lp],
            &self.cfg.eos_token_ids,
            self.cfg.max_context,
            tokenizer,
            &mut self.total_completion_tokens,
        );
        let delta_blocks = total_blocks.saturating_sub(skip_blocks);
        let xfer_bytes = 5_812_224u64 + (delta_blocks as u64) * 532_480u64;
        self.active.insert(seq_id, seq);
        if done {
            self.release_seq(seq_id, self.cfg.enable_prefix_cache);
        }
        CompiledPdActivateOutcome::Activated {
            xfer_ms,
            delta_blocks,
            cached_blocks: skip_blocks,
            xfer_bytes,
        }
    }

    /// Releases an unclaimed SHM transfer slot without performing H2D.
    pub fn pd_release_compiled_shm(runner: &CompiledRunner, xfer_id: u64) {
        let op = CompiledKvTransfer {
            kind: OnecatKvTransferKind::ONECAT_KV_XFER_PD_IMPORT,
            src_dp: 0,
            dst_dp: 0,
            src_slot: -1,
            dst_slot: -1,
            prefix_hash: xfer_id,
            src_pages: Vec::new(),
            dst_pages: Vec::new(),
            pd_params: [0, 0, 1u32],
        };
        let _ = runner.kv_transfer(&[op]);
    }
}
