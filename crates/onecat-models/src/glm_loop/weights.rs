// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`GlmLoop`) weight loading, MXFP4 QPN_GU / FP8 QPN8_GU prepack & stage probing.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatMoeFp8Qpn8GuRepackDesc, OnecatMoeMxfp4PrepackDesc,
    OnecatMoeMxfp4QpnGuRepackDesc, OnecatQuantLayout, OnecatSliceCopyDesc, OnecatStream, Session,
};
use onecat_plan::{GlmLoopConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::dense_ops::prepack_fp8_qpn8_in_place;
use crate::blocks::{
    LmHeadConfig, LmHeadWeight, UnifiedLmHead, VocabParallelEmbed, is_unsupported,
};

use super::types::{
    GlmDampGate, GlmDenseMlpWeights, GlmFfnWeights, GlmIndexerWeights, GlmLayer, GlmMoeWeights,
};

pub(super) struct LoadedStageWeights {
    pub(super) start_layer: usize,
    pub(super) end_layer: usize,
    pub(super) embed_tokens: DevicePtr,
    pub(super) dflash2_embed_tokens: DevicePtr,
    pub(super) vocab_embed: Option<VocabParallelEmbed>,
    pub(super) dflash2_vocab_embed: Option<VocabParallelEmbed>,
    pub(super) final_norm: DevicePtr,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) loop_gates: Vec<GlmDampGate>,
    pub(super) layers: Vec<GlmLayer>,
    pub(super) num_idx_slots: usize,
    pub(super) num_win_ring_slots: usize,
    pub(super) num_loop_topk_slots: usize,
}

/// Probes the contiguous `[start_layer..end_layer)` present in `arena`.
pub(super) fn detect_stage_layer_range(
    arena: &WeightArena,
    total_layers: usize,
) -> Result<(usize, usize)> {
    let mut start = None;
    let mut end = 0usize;
    for l in 0..total_layers {
        if arena.has(&format!("layers.{l}.input_layernorm.weight")) {
            if start.is_none() {
                start = Some(l);
            }
            end = l + 1;
        } else if start.is_some() {
            break;
        }
    }
    let Some(s) = start else {
        bail!("GLM-5.4 WeightArena contains no layers.*.input_layernorm.weight");
    };
    Ok((s, end))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_stage_weights(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    glm_cfg: &GlmLoopConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    max_batch: usize,
    max_step_tokens: usize,
    max_verify_rows: usize,
    stream: OnecatStream,
) -> Result<LoadedStageWeights> {
    let (start_layer, end_layer) = detect_stage_layer_range(arena, model_cfg.num_hidden_layers)?;
    let vocab_size = model_cfg.vocab_size as i32;
    let hidden_size = model_cfg.hidden_size as i32;
    let vocab_embed = if arena.has("embed_tokens.weight") {
        let mut ve = VocabParallelEmbed::resolve_from_arena(
            arena,
            "embed_tokens.weight",
            vocab_size,
            hidden_size,
            rank,
            plan.tp_size(),
        )?;
        ve.alloc_scratch(sess, max_step_tokens, stream)?;
        Some(ve)
    } else {
        None
    };
    let embed_tokens = vocab_embed
        .as_ref()
        .map_or(DevicePtr::null(), VocabParallelEmbed::weight_ptr);

    let df_embed_key = if arena.has("dflash2.embed_tokens.weight") {
        Some("dflash2.embed_tokens.weight")
    } else if arena.has("embed_tokens.weight") {
        Some("embed_tokens.weight")
    } else {
        None
    };
    let dflash2_vocab_embed = if let Some(key) = df_embed_key {
        let mut ve = VocabParallelEmbed::resolve_from_arena(
            arena,
            key,
            vocab_size,
            hidden_size,
            rank,
            plan.tp_size(),
        )?;
        ve.alloc_scratch(sess, max_step_tokens.max(max_verify_rows), stream)?;
        Some(ve)
    } else {
        None
    };
    let dflash2_embed_tokens = dflash2_vocab_embed
        .as_ref()
        .map_or(DevicePtr::null(), VocabParallelEmbed::weight_ptr);

    let final_norm = arena
        .get_opt("norm.weight")
        .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));

    let tp_size = plan.tp_size().max(1);
    let (lm_weight, lm_sharded, vocab_local, vocab_offset) = match LinearWeight::resolve_opt(
        arena, "lm_head",
    )? {
        Some(w) => {
            let vl = w.out_features();
            if vl == vocab_size {
                (LmHeadWeight::from_linear(w), false, vocab_size, 0)
            } else if vl > 0 && vl * (tp_size as i32) == vocab_size {
                (LmHeadWeight::from_linear(w), true, vl, (rank as i32) * vl)
            } else {
                bail!(
                    "unexpected lm_head out_features={vl} for vocab_size={vocab_size} tp={tp_size}"
                );
            }
        }
        None => (LmHeadWeight::Inactive, false, 0, 0),
    };

    let max_logit_rows = max_batch.max(max_verify_rows).max(1);
    let lm_head = UnifiedLmHead::new(
        sess,
        LmHeadConfig {
            rank,
            tp_size: plan.tp_size(),
            vocab_size,
            hidden_size,
            vocab_local,
            vocab_offset,
            sharded: lm_sharded,
            max_logit_rows,
            max_full_logit_rows: max_logit_rows,
            max_last_hidden_rows: max_logit_rows,
            alloc_packed_argmax: lm_weight.is_active(),
            alloc_verify_tokens: max_verify_rows,
            lm_head_policy: plan.accel.lm_head.policy,
            top1_policy: plan.accel.lm_head_top1.policy,
            weight: lm_weight,
        },
        stream,
    )?;

    let mut loop_gates = Vec::new();
    for c in 0..glm_cfg.loop_cycles {
        let wk = format!("loop_region_gate_1_{c}.weight");
        let bk = format!("loop_region_gate_1_{c}.bias");
        if let Some((_, wp)) = arena.get_opt(&wk) {
            let bp = arena
                .get_opt(&bk)
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
            loop_gates.push(GlmDampGate {
                weight_f32: DevicePtr::from_raw(wp),
                bias_f32: bp,
            });
        }
    }

    let num_experts = model_cfg.num_experts as i32;
    let moe_inter_local = (model_cfg.moe_intermediate_size / plan.tp_size().max(1)) as i32;
    let shared_inter_local = moe_inter_local;

    // Temporary prepack workspace (reused across all local MoE layers, freed immediately after load).
    let prepack_ws_bytes = 64usize * 1024 * 1024;
    let d_prepack_ws = sess.alloc_buffer(prepack_ws_bytes)?;

    let mut layers = Vec::with_capacity(end_layer - start_layer);
    let mut num_idx_slots = 0usize;
    let mut num_win_ring_slots = 0usize;
    let mut num_loop_topk_slots = 0usize;

    for (local_idx, l) in (start_layer..end_layer).enumerate() {
        let lp = format!("layers.{l}");
        let is_loop = glm_cfg.is_loop_layer(l);
        let is_full_idx = glm_cfg.is_full_indexer(l);

        let idx_slot = if is_full_idx {
            let s = num_idx_slots;
            num_idx_slots += 1;
            Some(s)
        } else {
            None
        };
        let win_ring_slot = if is_loop {
            let s = num_win_ring_slots;
            num_win_ring_slots += 1;
            Some(s)
        } else {
            None
        };
        let loop_topk_slot = if is_loop && is_full_idx {
            let s = num_loop_topk_slots;
            num_loop_topk_slots += 1;
            Some(s)
        } else {
            None
        };

        let indexer = if is_full_idx {
            let ip = format!("{lp}.self_attn.indexer");
            Some(GlmIndexerWeights {
                wk: LinearWeight::resolve(arena, &format!("{ip}.wk"))?,
                wq_b: LinearWeight::resolve(arena, &format!("{ip}.wq_b"))?,
                k_norm_w: DevicePtr::from_raw(arena.get(&format!("{ip}.k_norm.weight"))?.1),
                k_norm_b: DevicePtr::from_raw(arena.get(&format!("{ip}.k_norm.bias"))?.1),
                weights_proj: DevicePtr::from_raw(
                    arena.get(&format!("{ip}.weights_proj.weight"))?.1,
                ),
            })
        } else {
            None
        };

        let ffn = if l < glm_cfg.first_k_dense_replace {
            GlmFfnWeights::Dense(GlmDenseMlpWeights {
                gate_up: LinearWeight::resolve(arena, &format!("{lp}.mlp.gate_up_proj"))?,
                down: LinearWeight::resolve(arena, &format!("{lp}.mlp.down_proj"))?,
            })
        } else {
            let (_, w13_c_raw) = arena.get(&format!("{lp}.mlp.experts.w13.weight"))?;
            let (_, w13_s_raw) = arena.get(&format!("{lp}.mlp.experts.w13.scale"))?;
            let (_, w2_c_raw) = arena.get(&format!("{lp}.mlp.experts.w2.weight"))?;
            let (_, w2_s_raw) = arena.get(&format!("{lp}.mlp.experts.w2.scale"))?;
            let w13_gscales = sess.alloc_buffer((num_experts as usize) * 4)?;
            let w2_gscales = sess.alloc_buffer((num_experts as usize) * 4)?;

            ops_moe::moe_mxfp4_qpn_prepack(
                sess,
                &OnecatMoeMxfp4PrepackDesc {
                    codes_inout: w13_c_raw as *mut _,
                    scales_inout: w13_s_raw as *mut _,
                    gscales_out: DeviceMutPtr::from_buf(&w13_gscales).as_typed_mut_ptr::<f32>(),
                    workspace: d_prepack_ws.as_mut_ptr(),
                    workspace_bytes: prepack_ws_bytes,
                    num_experts,
                    n_rows: 2 * moe_inter_local,
                    k_cols: hidden_size,
                },
                stream,
            )?;
            let w13_is_qpngu = if (moe_inter_local % 32) == 0 && (hidden_size % 32) == 0 {
                repacked_to_gu(ops_moe::moe_mxfp4_qpngu_repack(
                    &OnecatMoeMxfp4QpnGuRepackDesc {
                        qcodes: w13_c_raw as *mut _,
                        qscales: w13_s_raw as *mut _,
                        workspace: d_prepack_ws.as_mut_ptr(),
                        workspace_bytes: prepack_ws_bytes,
                        num_experts,
                        intermediate_size: moe_inter_local,
                        hidden_size,
                    },
                    stream,
                ))?
            } else {
                false
            };
            ops_moe::moe_mxfp4_qpn_prepack(
                sess,
                &OnecatMoeMxfp4PrepackDesc {
                    codes_inout: w2_c_raw as *mut _,
                    scales_inout: w2_s_raw as *mut _,
                    gscales_out: DeviceMutPtr::from_buf(&w2_gscales).as_typed_mut_ptr::<f32>(),
                    workspace: d_prepack_ws.as_mut_ptr(),
                    workspace_bytes: prepack_ws_bytes,
                    num_experts,
                    n_rows: hidden_size,
                    k_cols: moe_inter_local,
                },
                stream,
            )?;

            GlmFfnWeights::Moe(GlmMoeWeights {
                gate_w: DevicePtr::from_raw(arena.get(&format!("{lp}.mlp.gate.weight"))?.1),
                gate_bias_f32: DevicePtr::from_raw(
                    arena
                        .get(&format!("{lp}.mlp.gate.e_score_correction_bias"))?
                        .1,
                ),
                shared_gate_up: LinearWeight::resolve(
                    arena,
                    &format!("{lp}.mlp.shared_experts.gate_up_proj"),
                )?,
                shared_down: LinearWeight::resolve(
                    arena,
                    &format!("{lp}.mlp.shared_experts.down_proj"),
                )?,
                shared_is_qpn8gu: false,
                w13_qcodes: DevicePtr::from_raw(w13_c_raw),
                w13_qscales: DevicePtr::from_raw(w13_s_raw),
                w13_gscales,
                w13_is_qpngu,
                w2_qcodes: DevicePtr::from_raw(w2_c_raw),
                w2_qscales: DevicePtr::from_raw(w2_s_raw),
                w2_gscales,
            })
        };

        let q_a_proj = LinearWeight::resolve(arena, &format!("{lp}.self_attn.q_a_proj"))?;
        let mut q_b_proj = LinearWeight::resolve(arena, &format!("{lp}.self_attn.q_b_proj"))?;
        let kv_a_proj =
            LinearWeight::resolve(arena, &format!("{lp}.self_attn.kv_a_proj_with_mqa"))?;
        let mut o_proj = LinearWeight::resolve(arena, &format!("{lp}.self_attn.o_proj"))?;
        let mut indexer = indexer;
        let mut ffn = ffn;
        // Fuse & K-shard replicated per-channel FP8 `q_a_proj + kv_a_proj` across TP ranks:
        // turns 2 replicated reads (13 MB) into 1 K-local QPN8 read (3.24 MB) + 1 small AllReduce,
        // storing packed codes in-place inside `q_a_proj`'s own arena buffer (zero extra code VRAM).
        let qkv_a_sharded = match (&q_a_proj, &kv_a_proj) {
            (
                LinearWeight::Fp8 {
                    codes: q_codes,
                    scales: q_scales,
                    layout:
                        OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
                        | OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
                    block_n: 1,
                    block_k: q_bk,
                    n: q_n,
                    k: q_k,
                },
                LinearWeight::Fp8 {
                    codes: kv_codes,
                    scales: kv_scales,
                    layout:
                        OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
                        | OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
                    block_n: 1,
                    block_k: kv_bk,
                    n: kv_n,
                    k: kv_k,
                },
            ) if plan.tp_size() > 1
                && *q_k == hidden_size
                && *kv_k == hidden_size
                && *q_bk >= *q_k
                && *kv_bk >= *kv_k
                && (hidden_size as usize).is_multiple_of(plan.tp_size()) =>
            {
                let k_local = hidden_size / (plan.tp_size() as i32);
                let n_fused = *q_n + *kv_n;
                let fused_bytes = (n_fused as usize) * (k_local as usize);
                let qa_bytes = (*q_n as usize) * (*q_k as usize);
                let local_q_heads = (model_cfg.num_attention_heads / plan.tp_size()) as i32;
                let qb_dim =
                    local_q_heads * (super::types::GLM_QK_NOPE_DIM + super::types::GLM_ROPE_DIM);
                if (k_local % 32) == 0
                    && (n_fused % 32) == 0
                    && k_local <= (*q_n)
                    && n_fused <= qb_dim
                    && fused_bytes <= qa_bytes
                    && fused_bytes <= prepack_ws_bytes
                {
                    let half_k = hidden_size / 2;
                    let half_k_local = k_local / 2;
                    let half_col_off = (rank as i32) * half_k_local;
                    ops_tensor::tensor_slice_copy_fp16(
                        &OnecatSliceCopyDesc {
                            src: q_codes.as_ptr(),
                            dst: d_prepack_ws.as_mut_ptr(),
                            num_rows: *q_n,
                            copy_cols: half_k_local,
                            src_stride: half_k,
                            src_col_off: half_col_off,
                            dst_stride: half_k_local,
                            dst_col_off: 0,
                        },
                        stream,
                    )?;
                    let kv_ws_off = (*q_n as usize) * (k_local as usize);
                    ops_tensor::tensor_slice_copy_fp16(
                        &OnecatSliceCopyDesc {
                            src: kv_codes.as_ptr(),
                            dst: DeviceMutPtr::from_buf_offset(&d_prepack_ws, kv_ws_off)
                                .as_mut_ptr(),
                            num_rows: *kv_n,
                            copy_cols: half_k_local,
                            src_stride: half_k,
                            src_col_off: half_col_off,
                            dst_stride: half_k_local,
                            dst_col_off: 0,
                        },
                        stream,
                    )?;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_raw_u64(q_codes.as_u64()),
                        DevicePtr::from_buf(&d_prepack_ws),
                        fused_bytes,
                        stream,
                    )?;
                    let scales_buf = sess.alloc_buffer((n_fused as usize) * 4)?;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&scales_buf),
                        *q_scales,
                        (*q_n as usize) * 4,
                        stream,
                    )?;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&scales_buf, (*q_n as usize) * 4),
                        *kv_scales,
                        (*kv_n as usize) * 4,
                        stream,
                    )?;
                    let mut fused = LinearWeight::Fp8 {
                        codes: *q_codes,
                        scales: DevicePtr::from_buf(&scales_buf),
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
                        block_n: 1,
                        block_k: k_local,
                        n: n_fused,
                        k: k_local,
                    };
                    if prepack_fp8_qpn8_in_place(&mut fused, &d_prepack_ws, stream)? {
                        Some((fused, scales_buf))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        // Prepack wide per-channel FP8 weights (N >= 3072 -> >=96 QPN8 tiles saturate 80 V100 SMs
        // at 712 GB/s); keep narrow `idx.wk` (N=128) row-major for fused `wk+wproj` HMMA Split-K!
        prepack_fp8_qpn8_in_place(&mut q_b_proj, &d_prepack_ws, stream)?;
        prepack_fp8_qpn8_in_place(&mut o_proj, &d_prepack_ws, stream)?;
        if let Some(ref mut idx) = indexer {
            prepack_fp8_qpn8_in_place(&mut idx.wq_b, &d_prepack_ws, stream)?;
        }
        match &mut ffn {
            GlmFfnWeights::Dense(d) => {
                prepack_fp8_qpn8_in_place(&mut d.gate_up, &d_prepack_ws, stream)?;
                prepack_fp8_qpn8_in_place(&mut d.down, &d_prepack_ws, stream)?;
            }
            GlmFfnWeights::Moe(m) => {
                let dn_packed =
                    prepack_fp8_qpn8_in_place(&mut m.shared_down, &d_prepack_ws, stream)?;
                let gu_packed =
                    prepack_fp8_qpn8_in_place(&mut m.shared_gate_up, &d_prepack_ws, stream)?;
                if dn_packed
                    && gu_packed
                    && let LinearWeight::Fp8 {
                        codes: gu_codes,
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                        block_n: 1,
                        n: gu_n,
                        k: gu_k,
                        ..
                    } = m.shared_gate_up
                    && let LinearWeight::Fp8 {
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                        block_n: 1,
                        ..
                    } = m.shared_down
                    && gu_n == 2 * shared_inter_local
                    && (shared_inter_local % 32) == 0
                    && (gu_k % 16) == 0
                {
                    m.shared_is_qpn8gu = repacked_to_gu(ops_moe::moe_fp8_qpn8gu_repack(
                        &OnecatMoeFp8Qpn8GuRepackDesc {
                            qpn8_codes: DeviceMutPtr::from_raw_u64(gu_codes.as_u64()).as_mut_ptr(),
                            workspace: d_prepack_ws.as_mut_ptr(),
                            workspace_bytes: prepack_ws_bytes,
                            intermediate_size: shared_inter_local,
                            hidden_size: gu_k,
                        },
                        stream,
                    ))?;
                }
            }
        }
        layers.push(GlmLayer {
            global_id: l,
            is_loop,
            kv_slot: local_idx,
            idx_slot,
            win_ring_slot,
            loop_topk_slot,
            input_layernorm: DevicePtr::from_raw(
                arena.get(&format!("{lp}.input_layernorm.weight"))?.1,
            ),
            post_attention_layernorm: DevicePtr::from_raw(
                arena
                    .get(&format!("{lp}.post_attention_layernorm.weight"))?
                    .1,
            ),
            q_a_proj,
            q_a_layernorm: DevicePtr::from_raw(
                arena
                    .get(&format!("{lp}.self_attn.q_a_layernorm.weight"))?
                    .1,
            ),
            q_b_proj,
            kv_a_proj,
            qkv_a_sharded,
            kv_a_layernorm: DevicePtr::from_raw(
                arena
                    .get(&format!("{lp}.self_attn.kv_a_layernorm.weight"))?
                    .1,
            ),
            w_uk: DevicePtr::from_raw(arena.get(&format!("{lp}.self_attn.w_uk.weight"))?.1),
            w_uv: DevicePtr::from_raw(arena.get(&format!("{lp}.self_attn.w_uv.weight"))?.1),
            o_proj,
            indexer,
            ffn,
        });
    }

    Ok(LoadedStageWeights {
        start_layer,
        end_layer,
        embed_tokens,
        dflash2_embed_tokens,
        vocab_embed,
        dflash2_vocab_embed,
        final_norm,
        lm_head,
        loop_gates,
        layers,
        num_idx_slots,
        num_win_ring_slots,
        num_loop_topk_slots,
    })
}

/// The interleaved gate/up layouts (`QPN_GU`, `QPN8_GU`) exist only where the backend has the
/// kernels that read them. `Ok(false)` means the repack was refused without touching the codes,
/// so the weights stay in the QPN layout that the per-expert path reads.
fn repacked_to_gu(repack: Result<()>) -> Result<bool> {
    match repack {
        Ok(()) => Ok(true),
        Err(err) if is_unsupported(&err) => Ok(false),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_ops::{OnecatError, OnecatStatus};

    fn abi(status: OnecatStatus) -> Result<()> {
        Err(OnecatError::Abi {
            status,
            detail: String::new(),
        }
        .into())
    }

    #[test]
    fn refused_gu_repack_keeps_the_qpn_layout() {
        assert!(repacked_to_gu(Ok(())).unwrap());
        assert!(!repacked_to_gu(abi(OnecatStatus::ONECAT_ERR_UNSUPPORTED)).unwrap());
        assert!(repacked_to_gu(abi(OnecatStatus::ONECAT_ERR_INVALID_ARG)).is_err());
    }
}
