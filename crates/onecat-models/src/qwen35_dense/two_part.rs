// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Single-Stream Two-Part Prefill Compute/Comm Overlap for Qwen3.5 / Qwen3.8 Dense
// (safe Rust, zero extra KV VRAM, unified across NVLink full-mesh, Direct PCIe P2P, & Host-Mapped PCIe).

use anyhow::Result;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Nvfp4CacheMode, OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::blocks::{
    DenseMlpWeights, LayerCancelPacer, PartSliceMeta, StepCancelContext, TwoPartDeviceMeta,
    TwoPartId, TwoPartPlan, TwoPartPolicy, TwoPartSublayer, TwoPartWsPartition,
    forward_linear_opt_bias, run_two_part_layers,
};

use super::Qwen35DenseRank;
use super::types::{AttnBlockWeights, Qwen35ExecView, TargetForwardPtrs};

#[derive(Default, Clone, Copy)]
pub(super) struct KeptPair {
    pub(super) head_bytes: usize,
    pub(super) tail_bytes: usize,
    pub(super) ws: Option<TwoPartWsPartition>,
}

impl Qwen35DenseRank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_two_part_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<Option<bool>> {
        let Some(comm_ref) = comm else {
            return Ok(None);
        };
        let Some(plan) = self.two_part_meta.try_plan(
            Some(comm_ref),
            TwoPartPolicy::PcieOnly,
            self.shared.tp_size,
            num_tokens,
        ) else {
            return Ok(None);
        };
        let meta = self.two_part_meta.upload_plan(&plan, stream)?;
        let ptrs = TargetForwardPtrs {
            token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
            replay_lens: DevicePtr::null(),
            rmap: DevicePtr::null(),
            out_state_slots: DevicePtr::null(),
        };
        let done = self.exec_view().forward_target_layers_two_part(
            sess,
            comm_ref,
            &plan,
            &meta,
            max_blocks_per_seq,
            &ptrs,
            cancel,
            stream,
        )?;
        Ok(Some(done))
    }
}

impl Qwen35ExecView<'_> {
    /// Executes all target decoder layers in single-stream two-part compute/comm overlap mode,
    /// hiding L1 Copy-Engine AllReduce behind Part B / next-sublayer compute and reusing unpacked
    /// NVFP4 FP16 weights inside `d_workspace` via `KeepDequant` (0 B extra VRAM).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_two_part(
        &self,
        sess: &Session,
        comm: &Comm,
        plan: &TwoPartPlan,
        meta: &TwoPartDeviceMeta,
        max_blocks_per_seq: i32,
        ptrs: &TargetForwardPtrs,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sh = self.shared;
        let sc = self.scratch;
        let num_tokens = plan.part_a.num_tokens + plan.part_b.num_tokens;
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        // 1. Embedding -> d_residual [num_tokens, hidden_size]
        ops_tensor::embedding_lookup_fp16(
            ptrs.token_ids,
            sh.embed_tokens,
            DeviceMutPtr::from_buf(&sc.d_residual),
            num_tokens,
            sh.hidden_size,
            sh.vocab_size,
            stream,
        )?;
        if let Some(vision) = self.vision {
            vision.scatter_if_pending(
                DeviceMutPtr::from_buf(&sc.d_residual),
                num_tokens,
                stream,
            )?;
        }

        // 2. Layer 0 input_layernorm -> d_hidden [num_tokens, hidden_size]
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: sc.d_residual.as_ptr(),
                weight: sh.layers[0].input_layernorm.as_ptr(),
                output: sc.d_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: sh.hidden_size,
                eps: sh.rms_eps,
                gemma_style: sh.gemma_rms_norm,
                ..Default::default()
            },
            stream,
        )?;

        let num_layers = sh.layers.len();
        let softmax_scale = 1.0f32 / (sh.head_dim as f32).sqrt();
        let row_bytes = (sh.hidden_size as usize) * 2;
        let bt_row_bytes = (max_blocks_per_seq.max(0) as usize) * 4;

        let part_ptrs = |part: TwoPartId| -> (&PartSliceMeta, TargetForwardPtrs) {
            let (pm, q_start, seq_lens) = match part {
                TwoPartId::A => (&plan.part_a, meta.q_start_a, meta.seq_lens_a),
                TwoPartId::B => (&plan.part_b, meta.q_start_b, meta.seq_lens_b),
            };
            let tok_off_b = (pm.tok_offset as usize) * 4;
            let seq_off_b = (pm.seq_offset as usize) * 4;
            let bt_off_b = (pm.seq_offset as usize) * bt_row_bytes;
            (
                pm,
                TargetForwardPtrs {
                    token_ids: ptrs.token_ids.byte_add(tok_off_b),
                    positions: ptrs.positions.byte_add(tok_off_b),
                    slot_mapping: ptrs.slot_mapping.byte_add(tok_off_b),
                    block_table: ptrs.block_table.byte_add(bt_off_b),
                    seq_lens,
                    query_start_loc: q_start,
                    state_slots: ptrs.state_slots.byte_add(seq_off_b),
                    replay_lens: DevicePtr::null(),
                    rmap: DevicePtr::null(),
                    out_state_slots: DevicePtr::null(),
                },
            )
        };

        let mut attn_kept = KeptPair::default();
        let mut mlp_kept = KeptPair::default();

        run_two_part_layers(
            comm,
            num_layers,
            &sc.d_hidden,
            sh.hidden_size,
            plan.part_a.num_tokens,
            num_tokens,
            &mut pacer,
            stream,
            |layer_idx, part| {
                let (pm, pp) = part_ptrs(part);
                let h_off_b = (pm.tok_offset as usize) * row_bytes;
                let h_in = DevicePtr::from_buf_offset(&sc.d_hidden, h_off_b);
                let h_out = DeviceMutPtr::from_buf_offset(&sc.d_hidden, h_off_b);
                match &sh.layers[layer_idx].attn {
                    AttnBlockWeights::Gdn(gdn) => self.forward_gdn_part(
                        sess,
                        gdn,
                        part,
                        &mut attn_kept,
                        h_in,
                        h_out,
                        pm.num_seqs,
                        pm.num_tokens,
                        &pp,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    ),
                    AttnBlockWeights::Full(attn) => self.forward_full_attn_part(
                        sess,
                        attn,
                        part,
                        &mut attn_kept,
                        h_in,
                        h_out,
                        pm.num_seqs,
                        pm.num_tokens,
                        pm.max_q_len,
                        pm.max_kv_len,
                        max_blocks_per_seq,
                        softmax_scale,
                        &pp,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    ),
                }
            },
            |layer_idx, part| {
                let pm = match part {
                    TwoPartId::A => &plan.part_a,
                    TwoPartId::B => &plan.part_b,
                };
                let h_off_b = (pm.tok_offset as usize) * row_bytes;
                let h_in = DevicePtr::from_buf_offset(&sc.d_hidden, h_off_b);
                let h_out = DeviceMutPtr::from_buf_offset(&sc.d_hidden, h_off_b);
                self.forward_mlp_part(
                    sess,
                    &sh.layers[layer_idx].mlp,
                    part,
                    &mut mlp_kept,
                    h_in,
                    h_out,
                    pm.num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            },
            |layer_idx, sublayer, part| {
                let pm = match part {
                    TwoPartId::A => &plan.part_a,
                    TwoPartId::B => &plan.part_b,
                };
                let off_b = (pm.tok_offset as usize) * row_bytes;
                let norm_w = match sublayer {
                    TwoPartSublayer::Attn => sh.layers[layer_idx].post_attention_layernorm,
                    TwoPartSublayer::Mlp => {
                        if layer_idx + 1 < num_layers {
                            sh.layers[layer_idx + 1].input_layernorm
                        } else {
                            sh.final_norm
                        }
                    }
                };
                ops_norm::fused_add_rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        hidden_inout: DeviceMutPtr::from_buf_offset(&sc.d_hidden, off_b)
                            .as_mut_ptr(),
                        residual_inout: DeviceMutPtr::from_buf_offset(&sc.d_residual, off_b)
                            .as_mut_ptr(),
                        weight: norm_w.as_ptr(),
                        num_tokens: pm.num_tokens,
                        hidden_size: sh.hidden_size,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
                Ok(())
            },
            |layer_idx, part| {
                if let (Some(df_sh), Some(aux_taps)) =
                    (sh.dflash2_shared.as_deref(), self.df_aux_taps)
                {
                    let pm = match part {
                        TwoPartId::A => &plan.part_a,
                        TwoPartId::B => &plan.part_b,
                    };
                    let _ = df_sh.capture_target_hidden_slice_into(
                        layer_idx,
                        &sc.d_residual,
                        aux_taps,
                        pm.tok_offset,
                        pm.num_tokens,
                        stream,
                    )?;
                }
                Ok(())
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mlp_part(
        &self,
        sess: &Session,
        mlp: &DenseMlpWeights,
        part: TwoPartId,
        kept: &mut KeptPair,
        h_in: DevicePtr,
        h_out: DeviceMutPtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        // Reserve enough middle scratch for >= 1024-row fused Gate+Up waves while keeping both
        // Gate+Up (head) and Down (tail) FP16 weights cached inside `d_workspace` when they fit.
        let min_gu_mid = (num_tokens.clamp(128, 1024) as usize) * (2 * sh.inter_local as usize) * 2;

        if part == TwoPartId::A {
            let (head_w, tail_w) = match mlp {
                DenseMlpWeights::FusedGateUp {
                    gate_up_proj,
                    down_proj,
                    down_bias,
                } => (
                    gate_up_proj.nvfp4_fp16_bytes(),
                    if down_bias.is_null() {
                        down_proj.nvfp4_fp16_bytes()
                    } else {
                        None
                    },
                ),
                DenseMlpWeights::Separate {
                    down_proj,
                    down_bias,
                    ..
                } => (
                    None,
                    if down_bias.is_null() {
                        down_proj.nvfp4_fp16_bytes()
                    } else {
                        None
                    },
                ),
            };
            let wp = TwoPartWsPartition::plan(ws_ptr, ws_bytes, head_w, tail_w, min_gu_mid);
            *kept = KeptPair {
                head_bytes: 0,
                tail_bytes: 0,
                ws: Some(wp),
            };
        }
        let wp = kept.ws.unwrap_or(TwoPartWsPartition {
            head_ptr: ws_ptr,
            head_bytes: ws_bytes,
            tail_ptr: ws_ptr,
            tail_bytes: ws_bytes,
            can_keep_head: false,
            can_keep_tail: false,
        });

        let (down_proj, down_bias) = match mlp {
            DenseMlpWeights::FusedGateUp {
                gate_up_proj,
                down_proj,
                down_bias,
            } => {
                let mode = match part {
                    TwoPartId::A if wp.can_keep_head => Nvfp4CacheMode::Write,
                    TwoPartId::B if kept.head_bytes > 0 => Nvfp4CacheMode::Reuse,
                    _ => Nvfp4CacheMode::Normal,
                };
                let (fused, kb) = gate_up_proj.try_forward_fused_silu_mul_cached(
                    sess,
                    h_in.as_ptr(),
                    sc.d_mlp_mid.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    mode,
                    stream,
                )?;
                if part == TwoPartId::A {
                    kept.head_bytes = kb;
                }
                if !fused {
                    let kb2 = gate_up_proj.forward_cached(
                        sess,
                        h_in.as_ptr(),
                        sc.d_gate_up.as_mut_ptr(),
                        num_tokens,
                        wp.head_ptr.as_mut_ptr(),
                        wp.head_bytes,
                        mode,
                        stream,
                    )?;
                    if part == TwoPartId::A {
                        kept.head_bytes = kb2;
                    }
                    ops_norm::silu_and_mul_fp16(
                        DevicePtr::from_buf(&sc.d_gate_up),
                        DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                        num_tokens,
                        sh.inter_local,
                        0.0,
                        stream,
                    )?;
                }
                (down_proj, *down_bias)
            }
            DenseMlpWeights::Separate {
                gate_proj,
                up_proj,
                down_proj,
                down_bias,
            } => {
                gate_proj.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_mlp_mid.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    stream,
                )?;
                up_proj.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_mlp_aux.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    stream,
                )?;
                ops_tensor::concat_2way_fp16(
                    DevicePtr::from_buf(&sc.d_mlp_mid),
                    DevicePtr::from_buf(&sc.d_mlp_aux),
                    DeviceMutPtr::from_buf(&sc.d_gate_up),
                    num_tokens,
                    sh.inter_local,
                    sh.inter_local,
                    stream,
                )?;
                ops_norm::silu_and_mul_fp16(
                    DevicePtr::from_buf(&sc.d_gate_up),
                    DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                    num_tokens,
                    sh.inter_local,
                    0.0,
                    stream,
                )?;
                (down_proj, *down_bias)
            }
        };

        if !down_bias.is_null() {
            let eff_bias = if sh.rank == 0 {
                down_bias
            } else {
                DevicePtr::null()
            };
            forward_linear_opt_bias(
                sess,
                down_proj,
                eff_bias,
                DevicePtr::from_buf(&sc.d_mlp_mid),
                h_out,
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            return Ok(());
        }

        let down_mode = match part {
            TwoPartId::A if wp.can_keep_tail => Nvfp4CacheMode::Write,
            TwoPartId::B if kept.tail_bytes > 0 => Nvfp4CacheMode::Reuse,
            _ => Nvfp4CacheMode::Normal,
        };
        let mid_ptr = wp.head_ptr.byte_add(kept.head_bytes);
        let mid_bytes = wp.head_bytes.saturating_sub(kept.head_bytes);
        let (down_ws_ptr, down_ws_bytes) = if wp.can_keep_tail {
            (wp.tail_ptr, wp.tail_bytes)
        } else if kept.head_bytes > 0 && mid_bytes >= 8 * 1024 * 1024 {
            (mid_ptr, mid_bytes)
        } else {
            (ws_ptr, ws_bytes)
        };
        let tb = down_proj.forward_cached(
            sess,
            sc.d_mlp_mid.as_ptr(),
            h_out.as_mut_ptr(),
            num_tokens,
            down_ws_ptr.as_mut_ptr(),
            down_ws_bytes,
            down_mode,
            stream,
        )?;
        if part == TwoPartId::A && wp.can_keep_tail {
            kept.tail_bytes = tb;
        }
        Ok(())
    }
}
