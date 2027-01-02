// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Muse Glimmer's long prompt passes in two parts of their rows (`blocks::two_part_prefill`): the
//! copy engines sum one part over the ranks while the other one computes.

use anyhow::Result;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Nvfp4CacheMode, OnecatCommSandwichNormDesc,
    OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::blocks::dflash2::DFlash2Shared;
use crate::blocks::{
    LayerCancelPacer, OwnRows, PagedKvArena, PartSliceMeta, TwoPartDeviceMeta, TwoPartId,
    TwoPartMetaBuf, TwoPartPlan, TwoPartPolicy, TwoPartSublayer, TwoPartWsPartition,
    own_rows_serve, run_two_part_layers,
};
use onecat_weights::LinearWeight;

use super::attention::{StepShape, write_kv_and_attend};
use super::layers::{rms_norm_inplace_or_copy, split_qkvg};
use super::types::{MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};

/// What the attention kernels get of the workspace at least, between the two kept matrices.
const ATTENTION_BYTES: usize = 8 << 20;

/// The two parts of a pass, with their `query_start_loc` and `seq_lens` on the device.
pub(super) struct StagedParts {
    plan: TwoPartPlan,
    meta: TwoPartDeviceMeta,
}

impl StagedParts {
    /// The parts of the step that `meta` has staged, `None` if it runs whole.
    pub(super) fn stage(
        meta: &mut TwoPartMetaBuf,
        comm: Option<&Comm>,
        sh: &MuseGlimmerShared,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let policy = TwoPartPolicy::PcieAndNvlink;
        let l = &sh.layers[0];
        let matrices = [
            &l.qkvg_proj,
            &l.o_proj,
            &l.mlp_gate_up_proj,
            &l.mlp_down_proj,
        ]
        .map(|w| (w.out_features(), w.in_features()));
        let Some(plan) = meta.try_plan(
            comm,
            policy,
            sh.tp_size,
            num_tokens,
            sh.hidden_size,
            &matrices,
        ) else {
            return Ok(None);
        };
        let meta = meta.upload_plan(&plan, stream)?;
        Ok(Some(Self { plan, meta }))
    }

    fn part(&self, part: TwoPartId) -> &PartSliceMeta {
        match part {
            TwoPartId::A => &self.plan.part_a,
            TwoPartId::B => &self.plan.part_b,
        }
    }

    /// The step pointers `ptrs` moved to the rows and sequences of `part`.
    fn ptrs_of(&self, part: TwoPartId, ptrs: &StepPtrs, max_blocks_per_seq: i32) -> StepPtrs {
        let (query_start_loc, seq_lens) = match part {
            TwoPartId::A => (self.meta.q_start_a, self.meta.seq_lens_a),
            TwoPartId::B => (self.meta.q_start_b, self.meta.seq_lens_b),
        };
        let slice = self.part(part);
        let row = slice.tok_offset as usize;
        let table = slice.seq_offset as usize * max_blocks_per_seq.max(0) as usize;
        // Null without the ring of the sliding layers.
        let moved = |ptr: DevicePtr, by: usize| {
            if ptr.is_null() {
                ptr
            } else {
                ptr.elem_add::<i32>(by)
            }
        };
        StepPtrs {
            token_ids: moved(ptrs.token_ids, row),
            positions: moved(ptrs.positions, row),
            cos_sin_rows: ptrs.cos_sin_rows,
            slot_mapping: moved(ptrs.slot_mapping, row),
            block_table: moved(ptrs.block_table, table),
            seq_lens,
            query_start_loc,
            swa_slot_mapping: moved(ptrs.swa_slot_mapping, row),
            swa_block_table: moved(ptrs.swa_block_table, table),
            row_sees: DevicePtr::null(), // Only rounds have trees.
        }
    }
}

/// The first and the last matrix of a sublayer: part A leaves them unpacked in the workspace, part B
/// multiplies with them.
struct KeptPair<'a> {
    sess: &'a Session,
    workspace: &'a DeviceBuffer,
    ws: TwoPartWsPartition,
    part: TwoPartId,
    rows: i32,
    head_bytes: usize,
    tail_bytes: usize,
    stream: OnecatStream,
}

impl<'a> KeptPair<'a> {
    fn new(
        sess: &'a Session,
        workspace: &'a DeviceBuffer,
        first: &LinearWeight,
        last: &LinearWeight,
        between: usize,
        stream: OnecatStream,
    ) -> Self {
        Self {
            sess,
            workspace,
            ws: TwoPartWsPartition::plan(
                DeviceMutPtr::from_buf(workspace),
                workspace.len(),
                first.nvfp4_fp16_bytes(),
                last.nvfp4_fp16_bytes(),
                between,
            ),
            part: TwoPartId::A,
            rows: 0,
            head_bytes: 0,
            tail_bytes: 0,
            stream,
        }
    }

    fn first(&mut self, weight: &LinearWeight, input: DevicePtr, out: DeviceMutPtr) -> Result<()> {
        let mode = match self.part {
            TwoPartId::A if self.ws.can_keep_head => Nvfp4CacheMode::Write,
            TwoPartId::B if self.head_bytes > 0 => Nvfp4CacheMode::Reuse,
            _ => Nvfp4CacheMode::Normal,
        };
        let kept = weight.forward_cached(
            self.sess,
            input.as_ptr(),
            out.as_mut_ptr(),
            self.rows,
            self.ws.head_ptr.as_mut_ptr(),
            self.ws.head_bytes,
            mode,
            self.stream,
        )?;
        if self.part == TwoPartId::A {
            self.head_bytes = kept;
        }
        Ok(())
    }

    fn between(&mut self, bytes: usize) -> (DeviceMutPtr, usize) {
        self.ws.select_mid_ws(
            self.part,
            &mut self.head_bytes,
            &mut self.tail_bytes,
            bytes,
            DeviceMutPtr::from_buf(self.workspace),
            self.workspace.len(),
        )
    }

    fn last(&mut self, weight: &LinearWeight, input: DevicePtr, out: DeviceMutPtr) -> Result<()> {
        let (ws_ptr, ws_bytes, mode) = self.ws.select_proj2_ws(
            self.part,
            &mut self.head_bytes,
            &mut self.tail_bytes,
            weight.prefill_workspace_bytes(),
            true,
            DeviceMutPtr::from_buf(self.workspace),
            self.workspace.len(),
        );
        let kept = weight.forward_cached(
            self.sess,
            input.as_ptr(),
            out.as_mut_ptr(),
            self.rows,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            mode,
            self.stream,
        )?;
        if self.part == TwoPartId::A && self.ws.can_keep_tail {
            self.tail_bytes = kept;
        }
        Ok(())
    }
}

/// Runs all layers on the normed input in `d_hidden` and the residual in `d_residual`, up to the
/// final norm. `false`: given up between two layers.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_layers_in_two_parts(
    sess: &Session,
    comm: &Comm,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    swa_kv: Option<&PagedKvArena>,
    taps: Option<(&DFlash2Shared, &[DeviceBuffer])>,
    ptrs: &StepPtrs,
    staged: &StagedParts,
    max_blocks_per_seq: i32,
    pacer: &mut LayerCancelPacer<'_>,
    stream: OnecatStream,
) -> Result<bool> {
    let num_tokens = staged.plan.part_a.num_tokens + staged.plan.part_b.num_tokens;
    let (q_dim, kv_dim) = (
        sh.local_q_heads * sh.head_dim,
        sh.local_kv_heads * sh.head_dim,
    );
    let first_byte = |part| staged.part(part).tok_offset as usize * sh.hidden_size as usize * 2;
    let hidden = |part| DeviceMutPtr::from_buf_offset(&sc.d_hidden, first_byte(part));
    let residual = |part| DeviceMutPtr::from_buf_offset(&sc.d_residual, first_byte(part));
    let part_ptrs =
        [TwoPartId::A, TwoPartId::B].map(|p| staged.ptrs_of(p, ptrs, max_blocks_per_seq));
    let l0 = &sh.layers[0];
    let keep =
        |first, last, between| KeptPair::new(sess, &sc.d_workspace, first, last, between, stream);
    // The matrices of all layers have the same sizes, so one plan of the workspace serves them all.
    let mut attention = keep(&l0.qkvg_proj, &l0.o_proj, ATTENTION_BYTES);
    let mut mlp = keep(&l0.mlp_gate_up_proj, &l0.mlp_down_proj, 0);
    let norms_behind = |layer: usize, sublayer| {
        let l = &sh.layers[layer];
        match (sublayer, sh.layers.get(layer + 1)) {
            (TwoPartSublayer::Attn, _) => (
                l.post_attention_layernorm,
                l.pre_feedforward_layernorm,
                true,
            ),
            (_, Some(n)) => (l.post_feedforward_layernorm, n.input_layernorm, true),
            (_, None) => (l.post_feedforward_layernorm, sh.final_norm, false),
        }
    };
    let norms = |layer, sublayer, part| {
        let (post, next, next_gemma) = norms_behind(layer, sublayer);
        // The drafter reads the residual behind some layers, of all rows.
        let tap = taps
            .filter(|_| sublayer == TwoPartSublayer::Mlp)
            .and_then(|(df, taps)| taps.get(df.tap_of_layer(layer)?));
        let desc = OnecatCommSandwichNormDesc {
            hidden_inout: hidden(part).as_mut_ptr(),
            residual_inout: residual(part).as_mut_ptr(),
            post_norm_weight: post.as_ptr(),
            next_norm_weight: next.as_ptr(),
            num_tokens: staged.part(part).num_tokens,
            hidden_size: sh.hidden_size,
            post_eps: sh.meta.post_norm_eps,
            next_eps: sh.meta.rms_norm_eps,
            post_gemma_style: true,
            next_gemma_style: next_gemma,
            ..Default::default()
        };
        let all_rows = tap.map(|t| DeviceMutPtr::from_buf_offset(t, first_byte(part)));
        (desc, all_rows.unwrap_or(DeviceMutPtr::null()))
    };
    let own_rows = OwnRows::new(&norms);
    let most = (staged.plan.part_a.num_tokens).max(staged.plan.part_b.num_tokens);
    let owned = own_rows_serve(comm, sh.tp_size, most, sh.hidden_size);
    run_two_part_layers(
        comm,
        sh.layers.len(),
        &sc.d_hidden,
        sh.hidden_size,
        staged.plan.part_a.num_tokens,
        num_tokens,
        pacer,
        stream,
        owned.then_some(&own_rows),
        |layer, part| {
            let (l, slice) = (&sh.layers[layer], staged.part(part));
            (attention.part, attention.rows) = (part, slice.num_tokens);
            let input = hidden(part).as_const();
            attention.first(&l.qkvg_proj, input, DeviceMutPtr::from_buf(&sc.d_gate_up))?;
            own_rows.finish(comm, stream)?;
            split_qkvg(sc, slice.num_tokens, q_dim, kv_dim, stream)?;
            let (ws_ptr, ws_bytes) = attention.between(ATTENTION_BYTES);
            write_kv_and_attend(
                sess,
                sh,
                sc,
                swa_kv,
                layer,
                &part_ptrs[usize::from(part == TwoPartId::B)],
                StepShape {
                    num_seqs: slice.num_seqs,
                    num_tokens: slice.num_tokens,
                    max_q_len: slice.max_q_len,
                    max_kv_len: slice.max_kv_len,
                    max_blocks_per_seq,
                },
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            attention.last(&l.o_proj, DevicePtr::from_buf(&sc.d_attn_out), hidden(part))
        },
        |layer, part| {
            let (l, rows) = (&sh.layers[layer], staged.part(part).num_tokens);
            (mlp.part, mlp.rows) = (part, rows);
            let (fused, mid) = (
                DeviceMutPtr::from_buf(&sc.d_gate_up),
                DeviceMutPtr::from_buf(&sc.d_mlp_mid),
            );
            mlp.first(&l.mlp_gate_up_proj, hidden(part).as_const(), fused)?;
            own_rows.finish(comm, stream)?;
            ops_norm::silu_and_mul_fp16(fused.as_const(), mid, rows, sh.inter_local, 0.0, stream)?;
            mlp.last(&l.mlp_down_proj, mid.as_const(), hidden(part))
        },
        |layer, sublayer, part| {
            let (post, next, next_gemma) = norms_behind(layer, sublayer);
            let rows = staged.part(part).num_tokens;
            rms_norm_inplace_or_copy(
                hidden(part).as_const(),
                post.as_ptr(),
                hidden(part),
                rows,
                sh.hidden_size,
                sh.meta.post_norm_eps,
                true,
                stream,
            )?;
            ops_norm::fused_add_rms_norm_fp16(
                &OnecatRmsNormDesc {
                    hidden_inout: hidden(part).as_mut_ptr(),
                    residual_inout: residual(part).as_mut_ptr(),
                    weight: next.as_ptr(),
                    num_tokens: rows,
                    hidden_size: sh.hidden_size,
                    eps: sh.meta.rms_norm_eps,
                    gemma_style: next_gemma,
                    ..Default::default()
                },
                stream,
            )?;
            Ok(())
        },
        |layer, part| {
            // Part A's residual stays the layer's until the next attention is added to it, and that
            // comes after part B's: here both are there.
            if let (TwoPartId::B, Some((df, taps))) = (part, taps) {
                df.capture_target_hidden_into(
                    layer,
                    &sc.d_residual,
                    taps,
                    num_tokens,
                    false,
                    Some(comm),
                    stream,
                )?;
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use onecat_ops::OnecatCommTransport;

    use super::*;

    fn at(address: usize) -> DevicePtr {
        DevicePtr::from_raw(address as *const std::ffi::c_void)
    }

    /// 700, 2,500 and 800 new tokens, cut in the middle of the second sequence.
    fn staged() -> StagedParts {
        let plan = TwoPartPlan::build(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
            TwoPartPolicy::PcieAndNvlink,
            4,
            &[0, 700, 3200, 4000],
            &[700, 9000, 800],
            4000,
            6656,
            &[],
        );
        StagedParts {
            plan: plan.expect("long enough"),
            meta: TwoPartDeviceMeta {
                q_start_a: at(0x10),
                seq_lens_a: at(0x20),
                q_start_b: at(0x30),
                seq_lens_b: at(0x40),
            },
        }
    }

    fn whole(swa: DevicePtr) -> StepPtrs {
        StepPtrs {
            token_ids: at(0x10_0000),
            positions: at(0x20_0000),
            cos_sin_rows: at(0x80_0000),
            slot_mapping: at(0x30_0000),
            block_table: at(0x40_0000),
            seq_lens: at(0x50_0000),
            query_start_loc: at(0x60_0000),
            swa_slot_mapping: swa,
            swa_block_table: swa,
            row_sees: DevicePtr::null(),
        }
    }

    #[test]
    fn part_b_goes_on_at_its_first_row_and_with_the_table_of_its_first_sequence() {
        let staged = staged();
        let (row, seq) = (staged.plan.part_b.tok_offset, staged.plan.part_b.seq_offset);
        assert_eq!((row % 128, seq), (0, 1));
        let b = staged.ptrs_of(TwoPartId::B, &whole(at(0x70_0000)), 512);
        let (rows, table) = (row as usize * 4, 512 * 4);
        assert_eq!(b.token_ids.as_ptr() as usize, 0x10_0000 + rows);
        assert_eq!(b.positions.as_ptr() as usize, 0x20_0000 + rows);
        // Part B finds its rows by their numbers.
        assert_eq!(b.cos_sin_rows.as_ptr() as usize, 0x80_0000);
        assert_eq!(b.slot_mapping.as_ptr() as usize, 0x30_0000 + rows);
        assert_eq!(b.block_table.as_ptr() as usize, 0x40_0000 + table);
        assert_eq!(b.swa_slot_mapping.as_ptr() as usize, 0x70_0000 + rows);
        assert_eq!(b.swa_block_table.as_ptr() as usize, 0x70_0000 + table);
        assert_eq!(b.query_start_loc.as_ptr() as usize, 0x30);
        assert_eq!(b.seq_lens.as_ptr() as usize, 0x40);
    }

    #[test]
    fn part_a_starts_where_the_step_does_and_no_ring_stays_no_ring() {
        let a = staged().ptrs_of(TwoPartId::A, &whole(DevicePtr::null()), 512);
        assert_eq!(a.positions.as_ptr() as usize, 0x20_0000);
        assert_eq!(a.block_table.as_ptr() as usize, 0x40_0000);
        assert_eq!(a.query_start_loc.as_ptr() as usize, 0x10);
        let b = staged().ptrs_of(TwoPartId::B, &whole(DevicePtr::null()), 512);
        assert!(a.swa_slot_mapping.is_null() && a.swa_block_table.is_null());
        assert!(b.swa_slot_mapping.is_null() && b.swa_block_table.is_null());
    }
}
