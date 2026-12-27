// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 Stage-3 DFlash2-5 Graph Capture, Context KV Commit & Drafting.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, PinnedBuf, Session};

use crate::{MTP_DRAFT_GRAPH_BASE, StepInput, spec_graph_key};

use super::GlmLoopRank;

impl GlmLoopRank {
    pub fn dflash2_set_aux_capture(&mut self, enabled: bool) {
        self.dflash2_capture_aux = enabled && self.dflash2.is_some();
    }

    pub fn set_dflash2_graph_buckets(&mut self, mut buckets: Vec<usize>) {
        buckets.sort_unstable();
        buckets.dedup();
        self.df_graph_buckets = buckets;
    }

    /// Prepares fixed metadata for capturing a Stage-3 DFlash2 draft CUDA Graph at `(bucket, draft_k)`.
    pub fn prepare_dflash2_draft_capture(
        &mut self,
        bucket_size: usize,
        draft_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref mut df) = self.dflash2 else {
            return Ok(());
        };
        let stride = df.shared().host.max_blocks_per_seq_cap;
        let mut h_bt = PinnedBuf::filled(bucket_size * stride, self.dummy_kv_block)?;
        df.prepare_draft_capture_with_k(
            bucket_size,
            draft_k,
            &self.step_io.d_block_table,
            &mut h_bt,
            stream,
        )
    }

    /// Capturable Stage-3 DFlash2 draft forward at `(bucket, draft_k)`.
    pub fn forward_dflash2_draft_captured(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        bucket_size: usize,
        draft_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref df) = self.dflash2 else {
            return Ok(());
        };
        let stride = df.shared().host.max_blocks_per_seq_cap as i32;
        df.forward_draft_with_embed(
            sess,
            tp_comm,
            self.dflash2_embed_tokens,
            self.dflash2_vocab_embed.as_ref(),
            &self.lm_head,
            &self.step_io.d_block_table,
            &self.d_workspace,
            bucket_size,
            draft_k.clamp(1, df.max_steps()),
            self.graph_max_kv_len,
            stride,
            stream,
        )
    }

    /// Computes exact virtual DFlash2 KV slot_mapping from `(block_table, positions)` and uploads
    /// it into `step_io.d_slot_mapping` (`PpWireFrame` elides `slot_mapping` on the wire).
    fn upload_dflash2_slot_mapping(
        &mut self,
        input: &StepInput,
        verify_k: Option<usize>,
        accepted_counts: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<()> {
        let bs = self.block_size.max(1);
        let dummy_slot = self.dummy_kv_block * bs;
        let stride = input.max_blocks_per_seq as usize;
        let b = input.num_seqs as usize;
        let cap = self.h_df_slots.len();
        let n = match verify_k {
            Some(vk) => (b * vk).min(cap),
            None => (input.num_tokens.max(0) as usize).min(cap),
        };
        if n == 0 {
            return Ok(());
        }
        let dst = &mut self.h_df_slots.as_mut_slice()[..n];
        dst.fill(dummy_slot);
        let resolve = |s: usize, pos: i32| -> i32 {
            if pos < 0 || stride == 0 {
                return dummy_slot;
            }
            let lb = (pos / bs) as usize;
            let off = pos % bs;
            let idx = s * stride + lb;
            let pb = input
                .block_table
                .get(idx)
                .copied()
                .unwrap_or(self.dummy_kv_block);
            if pb >= 0 { pb * bs + off } else { dummy_slot }
        };
        if let Some(vk) = verify_k {
            for s in 0..b {
                let acc = accepted_counts
                    .and_then(|c| c.get(s).copied())
                    .map(|v| (v.max(1) as usize).min(vk))
                    .unwrap_or(vk);
                for j in 0..acc {
                    let t = s * vk + j;
                    if t < n {
                        let pos = input.positions.get(t).copied().unwrap_or(-1);
                        dst[t] = resolve(s, pos);
                    }
                }
            }
        } else {
            for s in 0..b {
                let start = input.query_start_loc.get(s).copied().unwrap_or(0).max(0) as usize;
                let end = input
                    .query_start_loc
                    .get(s + 1)
                    .copied()
                    .unwrap_or(n as i32)
                    .max(start as i32) as usize;
                for (t, slot_out) in dst.iter_mut().enumerate().take(end.min(n)).skip(start) {
                    let pos = input.positions.get(t).copied().unwrap_or(-1);
                    *slot_out = resolve(s, pos);
                }
            }
        }
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&self.step_io.d_slot_mapping),
            &self.h_df_slots.as_slice()[..n],
            stream,
        )
    }

    /// Commits prefill aux hidden states into Stage 3's DFlash2 paged KV cache, and optionally
    /// produces the first `K` draft tokens for every sequence in `input`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_commit_prefill_and_draft(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        graph_cache: &GraphCache,
        input: &StepInput,
        first_tokens: Option<&[i32]>,
        draft_k: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        if self.dflash2.is_none() {
            return Ok(Vec::new());
        }
        let n = input.num_tokens;
        if n > 0 {
            self.upload_dflash2_slot_mapping(input, None, None, stream)?;
            if let Some(ref mut df) = self.dflash2 {
                df.populate_context_kv_comm(
                    sess,
                    tp_comm,
                    n,
                    DevicePtr::from_buf(&self.step_io.d_positions),
                    DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                    &self.d_workspace,
                    stream,
                )?;
            }
        }
        let Some(anchors) = first_tokens else {
            return Ok(Vec::new());
        };
        let b = input.num_seqs as usize;
        let k = draft_k.clamp(1, self.dflash2.as_ref().map_or(1, |d| d.max_steps()));
        if b == 0 || anchors.len() < b {
            return Ok(Vec::new());
        }
        let mut base_kv_lens = Vec::with_capacity(b);
        for s in 0..b {
            let last_tok = (input.query_start_loc[s + 1] - 1).max(0) as usize;
            let next_pos = input.positions.get(last_tok).copied().unwrap_or(0) + 1;
            base_kv_lens.push(next_pos);
        }
        self.dflash2_run_draft(
            sess,
            tp_comm,
            graph_cache,
            anchors,
            &base_kv_lens,
            &input.block_table,
            input.max_blocks_per_seq as usize,
            k,
            false,
            stream,
        )
    }

    fn extract_verify_anchors_and_lens(
        input: &StepInput,
        b: usize,
        vk: usize,
        accepted_counts: &[i32],
        accepted_tokens: &[i32],
    ) -> (Vec<i32>, Vec<i32>) {
        let mut anchors = Vec::with_capacity(b);
        let mut base_kv_lens = Vec::with_capacity(b);
        let mut acc_off = 0usize;
        for (s, &raw_acc) in accepted_counts.iter().enumerate().take(b) {
            let acc = (raw_acc.max(1) as usize).min(vk);
            let last_tok = accepted_tokens.get(acc_off + acc - 1).copied().unwrap_or(0);
            acc_off += acc;
            anchors.push(last_tok);
            let p0 = input.positions.get(s * vk).copied().unwrap_or(0);
            base_kv_lens.push(p0 + acc as i32);
        }
        (anchors, base_kv_lens)
    }

    /// Token-independent Phase-1 context KV projection (`aux_cat + fc + norm + fused 5L k/v_proj`),
    /// safe to run BEFORE `ev_vtoks_ready.sync()` overlapped behind `vtoks` D2H.
    pub fn dflash2_prepare_ctx_proj(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(ref df) = self.dflash2 else {
            return Ok(false);
        };
        df.prepare_ctx_kv_proj_comm(sess, tp_comm, num_tokens, &self.d_workspace, stream)
    }

    /// Phase-2 context KV write + DFlash2 draft + non-blocking `copy_stream` D2H ticket.
    /// Returns `Ok(Some(ticket))` on Rank 0 (zero tail `stream_sync`!) and `Ok(None)` on Ranks 1..3.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_commit_ctx_and_enqueue_draft(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        graph_cache: &GraphCache,
        input: &StepInput,
        verify_k: usize,
        accepted_counts: &[i32],
        accepted_tokens: &[i32],
        draft_k: usize,
        ctx_proj_ready: bool,
        stream: OnecatStream,
    ) -> Result<Option<crate::deepseek_v41::DsparkDraftTicket>> {
        let Some(df_max_steps) = self.dflash2.as_ref().map(|d| d.max_steps()) else {
            return Ok(None);
        };
        let b = input.num_seqs as usize;
        let vk = verify_k.max(1);
        if b == 0 || accepted_counts.len() < b {
            return Ok(None);
        }
        self.upload_dflash2_slot_mapping(input, Some(vk), Some(accepted_counts), stream)?;
        let n = (b * vk) as i32;
        if let Some(ref df) = self.dflash2 {
            if ctx_proj_ready {
                df.commit_preprojected_ctx_kv(
                    n,
                    DevicePtr::from_buf(&self.step_io.d_positions),
                    DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                    stream,
                )?;
            } else {
                df.populate_context_kv_comm(
                    sess,
                    tp_comm,
                    n,
                    DevicePtr::from_buf(&self.step_io.d_positions),
                    DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                    &self.d_workspace,
                    stream,
                )?;
            }
        }
        let (anchors, base_kv_lens) =
            Self::extract_verify_anchors_and_lens(input, b, vk, accepted_counts, accepted_tokens);
        let k = draft_k.clamp(1, df_max_steps.min(crate::deepseek_v41::DSPARK_BLOCK_SIZE));
        let Some(layout) = self.dflash2_launch_draft_only(
            sess,
            tp_comm,
            graph_cache,
            &anchors,
            &base_kv_lens,
            &input.block_table,
            input.max_blocks_per_seq as usize,
            k,
            true,
            stream,
        )?
        else {
            return Ok(None);
        };
        if self.rank != 0 {
            return Ok(None);
        }
        let Some(ref mut df) = self.dflash2 else {
            return Ok(None);
        };
        let slot = df.next_draft_slot & 1;
        df.next_draft_slot = df.next_draft_slot.wrapping_add(1);
        let ticket = df.draft_d2h_ring.enqueue_draft_d2h(
            &df.d_draft_out_ids,
            &df.ev_draft_compute[slot],
            &df.ev_prev_draft_d2h,
            slot,
            layout.actual_b,
            layout.active_k,
            stream,
            sess.copy_stream(),
        )?;
        df.has_prev_draft_d2h = true;
        Ok(Some(ticket))
    }

    /// Commits accepted tokens' aux hidden states from a verify round into DFlash2's paged KV
    /// cache and immediately drafts the next `K` tokens per sequence!
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_commit_verify_and_draft(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        graph_cache: &GraphCache,
        input: &StepInput,
        verify_k: usize,
        accepted_counts: &[i32],
        accepted_tokens: &[i32],
        draft_k: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        if self.dflash2.is_none() {
            return Ok(Vec::new());
        }
        let b = input.num_seqs as usize;
        let vk = verify_k.max(1);
        if b == 0 || accepted_counts.len() < b {
            return Ok(Vec::new());
        }
        self.upload_dflash2_slot_mapping(input, Some(vk), Some(accepted_counts), stream)?;
        let n = (b * vk) as i32;
        if let Some(ref mut df) = self.dflash2 {
            df.populate_context_kv_comm(
                sess,
                tp_comm,
                n,
                DevicePtr::from_buf(&self.step_io.d_positions),
                DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                &self.d_workspace,
                stream,
            )?;
        }

        let (anchors, base_kv_lens) =
            Self::extract_verify_anchors_and_lens(input, b, vk, accepted_counts, accepted_tokens);
        let k = draft_k.clamp(1, self.dflash2.as_ref().map_or(1, |d| d.max_steps()));
        self.dflash2_run_draft(
            sess,
            tp_comm,
            graph_cache,
            &anchors,
            &base_kv_lens,
            &input.block_table,
            input.max_blocks_per_seq as usize,
            k,
            true,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash2_run_draft(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        graph_cache: &GraphCache,
        anchors: &[i32],
        base_kv_lens: &[i32],
        block_table: &[i32],
        max_blocks_per_seq: usize,
        draft_k: usize,
        bt_resident_in_step_io: bool,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let Some(layout) = self.dflash2_launch_draft_only(
            sess,
            tp_comm,
            graph_cache,
            anchors,
            base_kv_lens,
            block_table,
            max_blocks_per_seq,
            draft_k,
            bt_resident_in_step_io,
            stream,
        )?
        else {
            return Ok(Vec::new());
        };
        if self.rank == 0 {
            let Some(ref mut df) = self.dflash2 else {
                return Ok(Vec::new());
            };
            df.read_draft_ids_to_host(layout.eff_b, layout.active_k, stream)?;
            df.has_prev_draft_d2h = false;
            Ok(df.collect_draft_tokens(layout.actual_b, layout.active_k))
        } else {
            Ok(Vec::new())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash2_launch_draft_only(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        graph_cache: &GraphCache,
        anchors: &[i32],
        base_kv_lens: &[i32],
        block_table: &[i32],
        max_blocks_per_seq: usize,
        draft_k: usize,
        bt_resident_in_step_io: bool,
        stream: OnecatStream,
    ) -> Result<Option<crate::blocks::DFlash2RoundLayout>> {
        let Some(df_ref) = self.dflash2.as_ref() else {
            return Ok(None);
        };
        let (df_max_batch, max_k) = (df_ref.max_batch(), df_ref.max_steps());
        let b = anchors.len();
        if b == 0 || b > df_max_batch {
            return Ok(None);
        }
        let k = draft_k.clamp(1, max_k);
        let k1 = k + 1;
        let bs = self.block_size.max(1);
        let max_kv_len = base_kv_lens.iter().copied().max().unwrap_or(1) + k1 as i32;
        let need_blocks = ((max_kv_len as usize).div_ceil(bs as usize))
            .max(max_blocks_per_seq)
            .max(1);
        let bucket = if max_kv_len <= self.graph_max_kv_len {
            self.df_graph_buckets.iter().copied().find(|&bk| {
                bk >= b
                    && bk <= df_max_batch
                    && graph_cache.has(spec_graph_key(MTP_DRAFT_GRAPH_BASE, bk, k, max_k))
            })
        } else {
            None
        };
        let cap_stride = self.step_io.max_blocks_per_seq_cap;
        let use_resident_bt = bt_resident_in_step_io
            && self.step_io.has_strided_bt_cap()
            && need_blocks <= cap_stride;

        let layout = if use_resident_bt {
            let mut verify_slot_mapping = Vec::with_capacity(b * k1);
            let mut bt_patches: Vec<(usize, usize, i32)> = Vec::with_capacity(b * 2);
            for (s, &base) in base_kv_lens.iter().enumerate().take(b) {
                let tail_scratch_blk = self.df_scratch_block_base + (s as i32);
                let row_src_off = s * max_blocks_per_seq;
                let mut last_patched_lb = usize::MAX;
                for j in 0..k1 {
                    let pos = base + j as i32;
                    let lb = (pos / bs) as usize;
                    let off = pos % bs;
                    let cur_blk = if lb < max_blocks_per_seq && row_src_off + lb < block_table.len()
                    {
                        block_table[row_src_off + lb]
                    } else {
                        self.dummy_kv_block
                    };
                    let pb = if cur_blk >= 0 && cur_blk != self.dummy_kv_block {
                        cur_blk
                    } else {
                        if lb != last_patched_lb {
                            bt_patches.push((s, lb, tail_scratch_blk));
                            last_patched_lb = lb;
                        }
                        tail_scratch_blk
                    };
                    verify_slot_mapping.push(pb * bs + off);
                }
            }
            let eff_b_est = bucket.unwrap_or(b);
            for s in self.step_io.strided_bt_bucket().max(b)..eff_b_est {
                bt_patches.push((s, 0, self.dummy_kv_block));
            }
            let layout = {
                let Some(ref mut df) = self.dflash2 else {
                    return Ok(None);
                };
                df.prepare_draft_round_resident_bt(
                    sess,
                    graph_cache,
                    anchors,
                    base_kv_lens,
                    &verify_slot_mapping,
                    &bt_patches,
                    k,
                    bucket,
                    &self.step_io.d_block_table,
                    stream,
                )?
            };
            for &(row, col, _) in &bt_patches {
                self.step_io.mark_bt_row_dirty(row, col + 1);
            }
            layout
        } else {
            let mut draft_bt = vec![self.dummy_kv_block; b * need_blocks];
            let mut verify_slot_mapping = Vec::with_capacity(b * k1);
            for s in 0..b {
                let copy_len = max_blocks_per_seq.min(need_blocks);
                if copy_len > 0 && (s + 1) * max_blocks_per_seq <= block_table.len() {
                    draft_bt[s * need_blocks..s * need_blocks + copy_len].copy_from_slice(
                        &block_table[s * max_blocks_per_seq..s * max_blocks_per_seq + copy_len],
                    );
                }
                let base = base_kv_lens[s];
                let tail_scratch_blk = self.df_scratch_block_base + (s as i32);
                for j in 0..k1 {
                    let pos = base + j as i32;
                    let lb = (pos / bs) as usize;
                    let off = pos % bs;
                    let cur_blk = draft_bt[s * need_blocks + lb];
                    let pb = if cur_blk >= 0 && cur_blk != self.dummy_kv_block {
                        cur_blk
                    } else {
                        draft_bt[s * need_blocks + lb] = tail_scratch_blk;
                        tail_scratch_blk
                    };
                    verify_slot_mapping.push(pb * bs + off);
                }
            }
            let round = crate::MtpRoundInput {
                num_seqs: b as i32,
                mtp_steps: k as i32,
                max_kv_len,
                max_blocks_per_seq: need_blocks as i32,
                last_accepted_tokens: anchors.to_vec(),
                base_kv_lens: base_kv_lens.to_vec(),
                block_table: draft_bt,
                verify_slot_mapping,
                state_slots: vec![self.dummy_state_slot; b],
                out_state_slots: vec![self.dummy_state_slot; b * k1],
                mtp_seq_slots: (0..b as i32).collect(),
                materialize_logits: false,
                rope_pos_deltas: Vec::new(),
                draft_sampling: Vec::new(),
            };
            let layout = {
                let Some(ref mut df) = self.dflash2 else {
                    return Ok(None);
                };
                df.prepare_draft_round(
                    sess,
                    graph_cache,
                    &round,
                    bucket,
                    &self.step_io.d_block_table,
                    stream,
                )?
            };
            if layout.dst_stride == cap_stride {
                for s in 0..layout.eff_b {
                    self.step_io.mark_bt_row_dirty(s, need_blocks);
                }
            } else {
                self.step_io
                    .mark_bt_written_flat(layout.eff_b * layout.dst_stride);
            }
            layout
        };

        let Some(ref mut df) = self.dflash2 else {
            return Ok(None);
        };
        if self.rank == 0 && df.has_prev_draft_d2h {
            ops_mem::stream_wait_event(stream, &df.ev_prev_draft_d2h)?;
        }
        if layout.use_graph {
            let gkey = spec_graph_key(MTP_DRAFT_GRAPH_BASE, layout.eff_b, layout.active_k, max_k);
            graph_cache.launch(gkey, stream)?;
        } else {
            df.forward_draft_with_embed(
                sess,
                tp_comm,
                self.dflash2_embed_tokens,
                self.dflash2_vocab_embed.as_ref(),
                &self.lm_head,
                &self.step_io.d_block_table,
                &self.d_workspace,
                layout.eff_b,
                layout.active_k,
                max_kv_len,
                layout.dst_stride as i32,
                stream,
            )?;
        }
        Ok(Some(layout))
    }
}
