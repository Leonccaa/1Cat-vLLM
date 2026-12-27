// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Single-Stream Two-Part Prefill Compute/Comm Overlap for Generic Llama / Qwen / Mistral
// Dense GQA models (safe Rust, zero extra KV VRAM, unified across PCIe & NVLink).

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Nvfp4CacheMode, OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc,
    OnecatRmsNormDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::{
    DenseKvProj, DenseMlpWeights, DenseQkvProj, LayerCancelPacer, StepCancelContext, TwoPartId,
    TwoPartPolicy, TwoPartSublayer, TwoPartWsPartition, forward_linear_opt_bias,
    run_two_part_layers,
};

use super::LlamaQwenRank;

#[derive(Default, Clone, Copy)]
struct KeptPair {
    head_bytes: usize,
    tail_bytes: usize,
    ws: Option<TwoPartWsPartition>,
}

impl LlamaQwenRank {
    /// Runs `LlamaQwenRank` dense GQA backbone via shared `run_two_part_layers` when the current
    /// prefill step qualifies on PCIe (returns `Ok(None)` to use the whole-pass backbone otherwise).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_backbone_two_part(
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
            self.tp_size,
            num_tokens,
        ) else {
            return Ok(None);
        };
        let meta = self.two_part_meta.upload_plan(&plan, stream)?;
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&self.step_io.d_token_ids),
            self.embed_tokens,
            DeviceMutPtr::from_buf(&self.d_residual),
            num_tokens,
            self.hidden_size,
            self.vocab_size,
            stream,
        )?;
        if !self.pending_vision.is_empty() {
            let vision_inputs = std::mem::take(&mut self.pending_vision);
            let Some(ref mut vb) = self.vision_bridge else {
                bail!(
                    "received {} multimodal item(s) in prefill, but loaded .1cw pack has no VisionTower weights",
                    vision_inputs.len()
                );
            };
            vb.encode_and_scatter(
                sess,
                false,
                &vision_inputs,
                DeviceMutPtr::from_buf(&self.d_residual),
                num_tokens,
                stream,
            )?;
        }
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_residual.as_ptr(),
                weight: self.layers[0].input_layernorm.as_ptr(),
                output: self.d_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: self.hidden_size,
                eps: self.rms_eps,
                gemma_style: self.gemma_rms_norm,
                ..Default::default()
            },
            stream,
        )?;

        let num_layers = self.layers.len();
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let row_bytes = (self.hidden_size as usize) * 2;
        let bt_row_bytes = (max_blocks_per_seq.max(0) as usize) * 4;
        let q_dim = self.local_q_heads * self.head_dim;
        let kv_dim = self.local_kv_heads * self.head_dim;
        let mut attn_kept = KeptPair::default();
        let mut mlp_kept = KeptPair::default();

        let done = run_two_part_layers(
            comm_ref,
            num_layers,
            &self.d_hidden,
            self.hidden_size,
            plan.part_a.num_tokens,
            num_tokens,
            &mut pacer,
            stream,
            |layer_idx, part| {
                let (pm, q_start, seq_lens) = match part {
                    TwoPartId::A => (&plan.part_a, meta.q_start_a, meta.seq_lens_a),
                    TwoPartId::B => (&plan.part_b, meta.q_start_b, meta.seq_lens_b),
                };
                let layer = &self.layers[layer_idx];
                let h_off = (pm.tok_offset as usize) * row_bytes;
                let h_in = DevicePtr::from_buf_offset(&self.d_hidden, h_off);
                let h_out = DeviceMutPtr::from_buf_offset(&self.d_hidden, h_off);
                let tok_off_b = (pm.tok_offset as usize) * 4;
                let bt_off_b = (pm.seq_offset as usize) * bt_row_bytes;
                const ATTN_MID: usize = 8 * 1024 * 1024;

                if part == TwoPartId::A {
                    let head_w = match &layer.qkv {
                        DenseQkvProj::FusedAll { qkv_proj, bias, .. } if bias.is_null() => {
                            qkv_proj.nvfp4_fp16_bytes()
                        }
                        _ => None,
                    };
                    let tail_w = if layer.o_bias.is_null() {
                        layer.o_proj.nvfp4_fp16_bytes()
                    } else {
                        None
                    };
                    attn_kept = KeptPair {
                        head_bytes: 0,
                        tail_bytes: 0,
                        ws: Some(TwoPartWsPartition::plan(
                            ws_ptr, ws_bytes, head_w, tail_w, ATTN_MID,
                        )),
                    };
                }
                let wp = attn_kept.ws.unwrap_or(TwoPartWsPartition {
                    head_ptr: ws_ptr,
                    head_bytes: ws_bytes,
                    tail_ptr: ws_ptr,
                    tail_bytes: ws_bytes,
                    can_keep_head: false,
                    can_keep_tail: false,
                });

                match &layer.qkv {
                    DenseQkvProj::FusedAll {
                        qkv_proj,
                        bias,
                        has_gate,
                    } => {
                        if bias.is_null() {
                            let mode = match part {
                                TwoPartId::A if wp.can_keep_head => Nvfp4CacheMode::Write,
                                TwoPartId::B if attn_kept.head_bytes > 0 => Nvfp4CacheMode::Reuse,
                                _ => Nvfp4CacheMode::Normal,
                            };
                            let kb = qkv_proj.forward_cached(
                                sess,
                                h_in.as_ptr(),
                                self.d_fused_proj.as_mut_ptr(),
                                pm.num_tokens,
                                wp.head_ptr.as_mut_ptr(),
                                wp.head_bytes,
                                mode,
                                stream,
                            )?;
                            if part == TwoPartId::A {
                                attn_kept.head_bytes = kb;
                            }
                        } else {
                            forward_linear_opt_bias(
                                sess,
                                qkv_proj,
                                *bias,
                                h_in,
                                DeviceMutPtr::from_buf(&self.d_fused_proj),
                                pm.num_tokens,
                                wp.head_ptr,
                                wp.head_bytes,
                                stream,
                            )?;
                        }
                        let (o1, o2, o3, d1, d2, d3) = if *has_gate {
                            (
                                self.d_gate.as_mut_ptr(),
                                self.d_k.as_mut_ptr(),
                                self.d_v.as_mut_ptr(),
                                q_dim,
                                kv_dim,
                                kv_dim,
                            )
                        } else {
                            (
                                self.d_k.as_mut_ptr(),
                                self.d_v.as_mut_ptr(),
                                DeviceMutPtr::null().as_mut_ptr(),
                                kv_dim,
                                kv_dim,
                                0,
                            )
                        };
                        ops_tensor::split_4way_fp16(
                            &OnecatSplit4WayDesc {
                                src: self.d_fused_proj.as_ptr(),
                                out0: self.d_q.as_mut_ptr(),
                                out1: o1,
                                out2: o2,
                                out3: o3,
                                num_tokens: pm.num_tokens,
                                d0: q_dim,
                                d1,
                                d2,
                                d3,
                            },
                            stream,
                        )?;
                    }
                    DenseQkvProj::Separate {
                        q_proj,
                        q_bias,
                        q_gate_proj,
                        kv,
                    } => {
                        forward_linear_opt_bias(
                            sess,
                            q_proj,
                            *q_bias,
                            h_in,
                            DeviceMutPtr::from_buf(&self.d_q),
                            pm.num_tokens,
                            wp.head_ptr,
                            wp.head_bytes,
                            stream,
                        )?;
                        if let Some(qg) = q_gate_proj {
                            qg.forward(
                                sess,
                                h_in.as_ptr(),
                                self.d_gate.as_mut_ptr(),
                                pm.num_tokens,
                                wp.head_ptr.as_mut_ptr(),
                                wp.head_bytes,
                                stream,
                            )?;
                        }
                        match kv {
                            DenseKvProj::Fused { kv_proj, bias } => {
                                forward_linear_opt_bias(
                                    sess,
                                    kv_proj,
                                    *bias,
                                    h_in,
                                    DeviceMutPtr::from_buf(&self.d_fused_proj),
                                    pm.num_tokens,
                                    wp.head_ptr,
                                    wp.head_bytes,
                                    stream,
                                )?;
                                ops_tensor::split_4way_fp16(
                                    &OnecatSplit4WayDesc {
                                        src: self.d_fused_proj.as_ptr(),
                                        out0: self.d_k.as_mut_ptr(),
                                        out1: self.d_v.as_mut_ptr(),
                                        out2: DeviceMutPtr::null().as_mut_ptr(),
                                        out3: DeviceMutPtr::null().as_mut_ptr(),
                                        num_tokens: pm.num_tokens,
                                        d0: kv_dim,
                                        d1: kv_dim,
                                        d2: 0,
                                        d3: 0,
                                    },
                                    stream,
                                )?;
                            }
                            DenseKvProj::Separate {
                                k_proj,
                                k_bias,
                                v_proj,
                                v_bias,
                            } => {
                                forward_linear_opt_bias(
                                    sess,
                                    k_proj,
                                    *k_bias,
                                    h_in,
                                    DeviceMutPtr::from_buf(&self.d_k),
                                    pm.num_tokens,
                                    wp.head_ptr,
                                    wp.head_bytes,
                                    stream,
                                )?;
                                forward_linear_opt_bias(
                                    sess,
                                    v_proj,
                                    *v_bias,
                                    h_in,
                                    DeviceMutPtr::from_buf(&self.d_v),
                                    pm.num_tokens,
                                    wp.head_ptr,
                                    wp.head_bytes,
                                    stream,
                                )?;
                            }
                        }
                    }
                }

                let kv = self.kv_arena.layer(layer_idx);
                ops_attention::qk_norm_rope_kv_write(
                    &OnecatQkNormRopeKvDesc {
                        q: self.d_q.as_mut_ptr(),
                        k: self.d_k.as_mut_ptr(),
                        v: self.d_v.as_ptr(),
                        q_norm_w: layer.q_norm_w.as_ptr(),
                        k_norm_w: layer.k_norm_w.as_ptr(),
                        cos_sin_cache: self.cos_sin_cache.as_ptr(),
                        positions: DevicePtr::from_buf_offset(&self.step_io.d_positions, tok_off_b)
                            .as_typed_ptr::<i32>(),
                        slot_mapping: DevicePtr::from_buf_offset(
                            &self.step_io.d_slot_mapping,
                            tok_off_b,
                        )
                        .as_typed_ptr::<i32>(),
                        k_cache: kv.k_cache.as_mut_ptr(),
                        v_cache: kv.v_cache.as_mut_ptr(),
                        k_scales: kv.k_scales_mut_ptr(),
                        v_scales: kv.v_scales_mut_ptr(),
                        num_tokens: pm.num_tokens,
                        num_q_heads: self.local_q_heads,
                        num_kv_heads: self.local_kv_heads,
                        head_dim: self.head_dim,
                        rotary_dim: self.rotary_dim,
                        block_size: self.kv_arena.block_size,
                        rms_eps: self.rms_eps,
                        gemma_norm: self.gemma_rms_norm,
                        neox_style: true,
                        kv_codec: self.kv_arena.kv_codec,
                    },
                    stream,
                )?;

                let mid_ptr = wp.head_ptr.byte_add(attn_kept.head_bytes);
                let mid_bytes = wp.head_bytes.saturating_sub(attn_kept.head_bytes);
                let (pa_ws, pa_ws_b) = if mid_bytes >= ATTN_MID {
                    (mid_ptr, mid_bytes)
                } else {
                    if part == TwoPartId::A {
                        attn_kept.head_bytes = 0;
                    }
                    (ws_ptr, ws_bytes)
                };
                let pa_desc = OnecatPagedAttnDesc {
                    q: self.d_q.as_ptr(),
                    k_cache: kv.k_cache.as_ptr(),
                    v_cache: kv.v_cache.as_ptr(),
                    k_scales: kv.k_scales_ptr(),
                    v_scales: kv.v_scales_ptr(),
                    block_table: DevicePtr::from_buf_offset(&self.step_io.d_block_table, bt_off_b)
                        .as_typed_ptr::<i32>(),
                    seq_lens: seq_lens.as_typed_ptr::<i32>(),
                    query_start_loc: q_start.as_typed_ptr::<i32>(),
                    output: self.d_attn_out.as_mut_ptr(),
                    workspace: pa_ws.as_mut_ptr(),
                    workspace_bytes: pa_ws_b,
                    num_seqs: pm.num_seqs,
                    num_tokens: pm.num_tokens,
                    max_q_len: pm.max_q_len,
                    max_kv_len: pm.max_kv_len,
                    max_blocks_per_seq,
                    num_q_heads: self.local_q_heads,
                    num_kv_heads: self.local_kv_heads,
                    head_dim: self.head_dim,
                    block_size: self.kv_arena.block_size,
                    sliding_window: 0,
                    softmax_scale,
                    kv_codec: self.kv_arena.kv_codec,
                    is_causal: true,
                };
                if layer.qkv.has_output_gate() {
                    ops_attention::paged_attention_gated_fp16(
                        sess,
                        &pa_desc,
                        DevicePtr::from_buf(&self.d_gate),
                        stream,
                    )?;
                } else {
                    ops_attention::paged_attention(sess, &pa_desc, stream)?;
                }

                if !layer.o_bias.is_null() {
                    let eff_bias = if self.rank == 0 {
                        layer.o_bias
                    } else {
                        DevicePtr::null()
                    };
                    forward_linear_opt_bias(
                        sess,
                        &layer.o_proj,
                        eff_bias,
                        DevicePtr::from_buf(&self.d_attn_out),
                        h_out,
                        pm.num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )
                } else {
                    let mode = match part {
                        TwoPartId::A if wp.can_keep_tail => Nvfp4CacheMode::Write,
                        TwoPartId::B if attn_kept.tail_bytes > 0 => Nvfp4CacheMode::Reuse,
                        _ => Nvfp4CacheMode::Normal,
                    };
                    let (ow, ow_b) = if wp.can_keep_tail {
                        (wp.tail_ptr, wp.tail_bytes)
                    } else if attn_kept.head_bytes > 0 && mid_bytes >= ATTN_MID {
                        (mid_ptr, mid_bytes)
                    } else {
                        (ws_ptr, ws_bytes)
                    };
                    let tb = layer.o_proj.forward_cached(
                        sess,
                        self.d_attn_out.as_ptr(),
                        h_out.as_mut_ptr(),
                        pm.num_tokens,
                        ow.as_mut_ptr(),
                        ow_b,
                        mode,
                        stream,
                    )?;
                    if part == TwoPartId::A && wp.can_keep_tail {
                        attn_kept.tail_bytes = tb;
                    }
                    Ok(())
                }
            },
            |layer_idx, part| {
                let pm = match part {
                    TwoPartId::A => &plan.part_a,
                    TwoPartId::B => &plan.part_b,
                };
                let h_off = (pm.tok_offset as usize) * row_bytes;
                let h_in = DevicePtr::from_buf_offset(&self.d_hidden, h_off);
                let h_out = DeviceMutPtr::from_buf_offset(&self.d_hidden, h_off);
                let mlp = &self.layers[layer_idx].mlp;
                let min_gu_mid =
                    (pm.num_tokens.clamp(128, 1024) as usize) * (2 * self.inter_local as usize) * 2;
                if part == TwoPartId::A {
                    let (hw, tw) = match mlp {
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
                    mlp_kept = KeptPair {
                        head_bytes: 0,
                        tail_bytes: 0,
                        ws: Some(TwoPartWsPartition::plan(
                            ws_ptr, ws_bytes, hw, tw, min_gu_mid,
                        )),
                    };
                }
                let wp = mlp_kept.ws.unwrap_or(TwoPartWsPartition {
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
                            TwoPartId::B if mlp_kept.head_bytes > 0 => Nvfp4CacheMode::Reuse,
                            _ => Nvfp4CacheMode::Normal,
                        };
                        let (fused, kb) = gate_up_proj.try_forward_fused_silu_mul_cached(
                            sess,
                            h_in.as_ptr(),
                            self.d_mlp_mid.as_mut_ptr(),
                            pm.num_tokens,
                            wp.head_ptr.as_mut_ptr(),
                            wp.head_bytes,
                            mode,
                            stream,
                        )?;
                        if part == TwoPartId::A {
                            mlp_kept.head_bytes = kb;
                        }
                        if !fused {
                            let kb2 = gate_up_proj.forward_cached(
                                sess,
                                h_in.as_ptr(),
                                self.d_gate_up.as_mut_ptr(),
                                pm.num_tokens,
                                wp.head_ptr.as_mut_ptr(),
                                wp.head_bytes,
                                mode,
                                stream,
                            )?;
                            if part == TwoPartId::A {
                                mlp_kept.head_bytes = kb2;
                            }
                            ops_norm::silu_and_mul_fp16(
                                DevicePtr::from_buf(&self.d_gate_up),
                                DeviceMutPtr::from_buf(&self.d_mlp_mid),
                                pm.num_tokens,
                                self.inter_local,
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
                            self.d_mlp_mid.as_mut_ptr(),
                            pm.num_tokens,
                            wp.head_ptr.as_mut_ptr(),
                            wp.head_bytes,
                            stream,
                        )?;
                        up_proj.forward(
                            sess,
                            h_in.as_ptr(),
                            self.d_mlp_aux.as_mut_ptr(),
                            pm.num_tokens,
                            wp.head_ptr.as_mut_ptr(),
                            wp.head_bytes,
                            stream,
                        )?;
                        ops_tensor::concat_2way_fp16(
                            DevicePtr::from_buf(&self.d_mlp_mid),
                            DevicePtr::from_buf(&self.d_mlp_aux),
                            DeviceMutPtr::from_buf(&self.d_gate_up),
                            pm.num_tokens,
                            self.inter_local,
                            self.inter_local,
                            stream,
                        )?;
                        ops_norm::silu_and_mul_fp16(
                            DevicePtr::from_buf(&self.d_gate_up),
                            DeviceMutPtr::from_buf(&self.d_mlp_mid),
                            pm.num_tokens,
                            self.inter_local,
                            0.0,
                            stream,
                        )?;
                        (down_proj, *down_bias)
                    }
                };
                if !down_bias.is_null() {
                    let eff_bias = if self.rank == 0 {
                        down_bias
                    } else {
                        DevicePtr::null()
                    };
                    return forward_linear_opt_bias(
                        sess,
                        down_proj,
                        eff_bias,
                        DevicePtr::from_buf(&self.d_mlp_mid),
                        h_out,
                        pm.num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    );
                }
                let down_mode = match part {
                    TwoPartId::A if wp.can_keep_tail => Nvfp4CacheMode::Write,
                    TwoPartId::B if mlp_kept.tail_bytes > 0 => Nvfp4CacheMode::Reuse,
                    _ => Nvfp4CacheMode::Normal,
                };
                let mid_ptr = wp.head_ptr.byte_add(mlp_kept.head_bytes);
                let mid_bytes = wp.head_bytes.saturating_sub(mlp_kept.head_bytes);
                let (dw, dw_b) = if wp.can_keep_tail {
                    (wp.tail_ptr, wp.tail_bytes)
                } else if mlp_kept.head_bytes > 0 && mid_bytes >= 8 * 1024 * 1024 {
                    (mid_ptr, mid_bytes)
                } else {
                    (ws_ptr, ws_bytes)
                };
                let tb = down_proj.forward_cached(
                    sess,
                    self.d_mlp_mid.as_ptr(),
                    h_out.as_mut_ptr(),
                    pm.num_tokens,
                    dw.as_mut_ptr(),
                    dw_b,
                    down_mode,
                    stream,
                )?;
                if part == TwoPartId::A && wp.can_keep_tail {
                    mlp_kept.tail_bytes = tb;
                }
                Ok(())
            },
            |layer_idx, sublayer, part| {
                let pm = match part {
                    TwoPartId::A => &plan.part_a,
                    TwoPartId::B => &plan.part_b,
                };
                let off = (pm.tok_offset as usize) * row_bytes;
                let norm_w = match sublayer {
                    TwoPartSublayer::Attn => self.layers[layer_idx].post_attention_layernorm,
                    TwoPartSublayer::Mlp => {
                        if layer_idx + 1 < num_layers {
                            self.layers[layer_idx + 1].input_layernorm
                        } else {
                            self.final_norm
                        }
                    }
                };
                ops_norm::fused_add_rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        hidden_inout: DeviceMutPtr::from_buf_offset(&self.d_hidden, off)
                            .as_mut_ptr(),
                        residual_inout: DeviceMutPtr::from_buf_offset(&self.d_residual, off)
                            .as_mut_ptr(),
                        weight: norm_w.as_ptr(),
                        num_tokens: pm.num_tokens,
                        hidden_size: self.hidden_size,
                        eps: self.rms_eps,
                        gemma_style: self.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
                Ok(())
            },
            |_layer_idx, _part| Ok(()),
        )?;
        Ok(Some(done))
    }
}
