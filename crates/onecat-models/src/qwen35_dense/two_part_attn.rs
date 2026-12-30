// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Two-Part Prefill Attention Blocks (GDN + Full GQA) with KeepDequant weight reuse.

use anyhow::Result;
use onecat_ops::attention as ops_attention;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, Nvfp4CacheMode, OnecatGdnSplitDesc, OnecatGdnStepDesc,
    OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::{TwoPartId, TwoPartWsPartition};

use super::two_part::KeptPair;
use super::types::{
    FullAttnLayerWeights, FullAttnQkvProj, GdnBaProj, GdnLayerWeights, GdnQkvzProj, KvProj,
    Qwen35ExecView, TargetForwardPtrs,
};

impl Qwen35ExecView<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_gdn_part(
        &self,
        sess: &Session,
        gdn: &GdnLayerWeights,
        part: TwoPartId,
        kept: &mut KeptPair,
        h_in: DevicePtr,
        h_out: DeviceMutPtr,
        num_seqs: i32,
        num_tokens: i32,
        max_part_tokens: i32,
        ptrs: &TargetForwardPtrs,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let gdn_ws_for = |t: i32| -> usize {
            let pt = t.max(1) as usize;
            2 * (sh.gdn_pool.k_heads_local as usize) * pt * 128 * 2
                + (sh.gdn_pool.v_heads_local as usize)
                    * pt
                    * (2 * 128 * 2 + 64 * 2 + 128 * 4 + 2 * 4)
                + 4096
        };
        let ba_ws_need = match &gdn.in_proj_ba {
            GdnBaProj::Fused(ba) => ba.prefill_workspace_bytes(),
            GdnBaProj::Separate {
                in_proj_a,
                in_proj_b,
            } => in_proj_a
                .prefill_workspace_bytes()
                .max(in_proj_b.prefill_workspace_bytes()),
        };
        let gdn_ws_need = gdn_ws_for(num_tokens);
        let plan_mid_need = gdn_ws_for(max_part_tokens).max(ba_ws_need);

        if part == TwoPartId::A {
            let head_w = match &gdn.in_proj_qkvz {
                GdnQkvzProj::Fused(w) => w.nvfp4_fp16_bytes(),
                GdnQkvzProj::Separate { .. } => None,
            };
            let tail_w = gdn.out_proj.nvfp4_fp16_bytes();
            let wp = TwoPartWsPartition::plan(ws_ptr, ws_bytes, head_w, tail_w, plan_mid_need);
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

        let fused_qkvz = match &gdn.in_proj_qkvz {
            GdnQkvzProj::Fused(qkvz) => {
                let mode = match part {
                    TwoPartId::A if wp.can_keep_head => Nvfp4CacheMode::Write,
                    TwoPartId::B if kept.head_bytes > 0 => Nvfp4CacheMode::Reuse,
                    _ => Nvfp4CacheMode::Normal,
                };
                let kb = qkvz.forward_cached(
                    sess,
                    h_in.as_ptr(),
                    sc.d_fused_proj.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    mode,
                    stream,
                )?;
                if part == TwoPartId::A {
                    kept.head_bytes = kb;
                }
                true
            }
            GdnQkvzProj::Separate {
                in_proj_qkv,
                in_proj_z,
            } => {
                in_proj_qkv.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_qkv.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    stream,
                )?;
                in_proj_z.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_z_or_gate.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    stream,
                )?;
                false
            }
        };

        let (ba_ws_ptr, ba_ws_bytes) = wp.select_mid_ws(
            part,
            &mut kept.head_bytes,
            &mut kept.tail_bytes,
            ba_ws_need,
            ws_ptr,
            ws_bytes,
        );
        let fused_ba = match &gdn.in_proj_ba {
            GdnBaProj::Fused(ba) => {
                ba.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_ba_fused.as_mut_ptr(),
                    num_tokens,
                    ba_ws_ptr.as_mut_ptr(),
                    ba_ws_bytes,
                    stream,
                )?;
                true
            }
            GdnBaProj::Separate {
                in_proj_a,
                in_proj_b,
            } => {
                in_proj_a.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_a.as_mut_ptr(),
                    num_tokens,
                    ba_ws_ptr.as_mut_ptr(),
                    ba_ws_bytes,
                    stream,
                )?;
                in_proj_b.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_b.as_mut_ptr(),
                    num_tokens,
                    ba_ws_ptr.as_mut_ptr(),
                    ba_ws_bytes,
                    stream,
                )?;
                false
            }
        };

        if fused_qkvz || fused_ba {
            ops_ssm::gdn_split_qkvz_ba(
                &OnecatGdnSplitDesc {
                    mixed_qkvz: if fused_qkvz {
                        sc.d_fused_proj.as_ptr()
                    } else {
                        DevicePtr::null().as_ptr()
                    },
                    mixed_ba: if fused_ba {
                        sc.d_ba_fused.as_ptr()
                    } else {
                        DevicePtr::null().as_ptr()
                    },
                    out_qkv: if fused_qkvz {
                        sc.d_qkv.as_mut_ptr()
                    } else {
                        DeviceMutPtr::null().as_mut_ptr()
                    },
                    out_z: if fused_qkvz {
                        sc.d_z_or_gate.as_mut_ptr()
                    } else {
                        DeviceMutPtr::null().as_mut_ptr()
                    },
                    out_b: if fused_ba {
                        sc.d_b.as_mut_ptr()
                    } else {
                        DeviceMutPtr::null().as_mut_ptr()
                    },
                    out_a: if fused_ba {
                        sc.d_a.as_mut_ptr()
                    } else {
                        DeviceMutPtr::null().as_mut_ptr()
                    },
                    num_tokens,
                    qkv_dim: if fused_qkvz {
                        sh.gdn_pool.qkv_dim_local
                    } else {
                        0
                    },
                    z_dim: if fused_qkvz {
                        sh.gdn_pool.v_dim_local
                    } else {
                        0
                    },
                    ba_dim: if fused_ba {
                        sh.gdn_pool.v_heads_local
                    } else {
                        0
                    },
                },
                stream,
            )?;
        }
        let (gdn_ws_ptr, gdn_ws_bytes) = wp.select_mid_ws(
            part,
            &mut kept.head_bytes,
            &mut kept.tail_bytes,
            gdn_ws_need,
            ws_ptr,
            ws_bytes,
        );
        let state = &sh.gdn_pool.layers[gdn.gdn_state_idx];
        let gdn_desc = OnecatGdnStepDesc {
            qkv: sc.d_qkv.as_ptr(),
            z: sc.d_z_or_gate.as_ptr(),
            b: sc.d_b.as_ptr(),
            a: sc.d_a.as_ptr(),
            conv_weight: gdn.conv_weight.as_ptr(),
            conv_bias: gdn.conv_bias.as_ptr(),
            a_log: gdn.a_log.as_ptr(),
            dt_bias: gdn.dt_bias.as_ptr(),
            norm_weight: gdn.norm_weight.as_ptr(),
            conv_state: state.conv_state.as_mut_ptr(),
            ssm_state: state.ssm_state.as_mut_ptr(),
            state_slots: ptrs.state_slots.as_typed_ptr::<i32>(),
            out_state_slots: ptrs.out_state_slots.as_typed_ptr::<i32>(),
            query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
            output: sc.d_attn_out.as_mut_ptr(),
            workspace: gdn_ws_ptr.as_mut_ptr(),
            workspace_bytes: gdn_ws_bytes,
            num_seqs,
            num_tokens,
            num_k_heads: sh.gdn_pool.k_heads_local,
            num_v_heads: sh.gdn_pool.v_heads_local,
            k_head_dim: sh.gdn_pool.k_head_dim,
            v_head_dim: sh.gdn_pool.v_head_dim,
            conv_kernel: sh.gdn_pool.conv_kernel,
            rms_eps: sh.rms_eps,
            dt_bias_fp32: true,
            gemma_norm: false,
        };
        if sh.gdn_pool.verify_replay_enabled() {
            ops_ssm::gdn_forward_vk(sess, &gdn_desc, stream)?;
        } else {
            ops_ssm::gdn_forward(sess, &gdn_desc, stream)?;
        }

        let (out_ws_ptr, out_ws_bytes, out_mode) = wp.select_proj2_ws(
            part,
            &mut kept.head_bytes,
            &mut kept.tail_bytes,
            gdn.out_proj.prefill_workspace_bytes(),
            true,
            ws_ptr,
            ws_bytes,
        );
        let tb = gdn.out_proj.forward_cached(
            sess,
            sc.d_attn_out.as_ptr(),
            h_out.as_mut_ptr(),
            num_tokens,
            out_ws_ptr.as_mut_ptr(),
            out_ws_bytes,
            out_mode,
            stream,
        )?;
        if part == TwoPartId::A && wp.can_keep_tail {
            kept.tail_bytes = tb;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_full_attn_part(
        &self,
        sess: &Session,
        attn: &FullAttnLayerWeights,
        part: TwoPartId,
        kept: &mut KeptPair,
        h_in: DevicePtr,
        h_out: DeviceMutPtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        softmax_scale: f32,
        ptrs: &TargetForwardPtrs,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let q_dim_local = sh.local_q_heads * sh.head_dim;
        let kv_dim_local = sh.local_kv_heads * sh.head_dim;
        const ATTN_MID_SCRATCH: usize = 8 * 1024 * 1024;

        if part == TwoPartId::A {
            let head_w = match &attn.qkv {
                FullAttnQkvProj::FusedAll { qkv_gate, .. } => qkv_gate.nvfp4_fp16_bytes(),
                FullAttnQkvProj::FusedQGate { q_qgate, .. } => q_qgate.nvfp4_fp16_bytes(),
                FullAttnQkvProj::Separate { .. } => None,
            };
            let tail_w = attn.o_proj.nvfp4_fp16_bytes();
            let wp = TwoPartWsPartition::plan(ws_ptr, ws_bytes, head_w, tail_w, ATTN_MID_SCRATCH);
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

        let head_mode = match part {
            TwoPartId::A if wp.can_keep_head => Nvfp4CacheMode::Write,
            TwoPartId::B if kept.head_bytes > 0 => Nvfp4CacheMode::Reuse,
            _ => Nvfp4CacheMode::Normal,
        };
        let run_kv = |kv: &KvProj, k_ws: DeviceMutPtr, k_ws_b: usize| -> Result<()> {
            match kv {
                KvProj::Fused(kv_proj) => {
                    kv_proj.forward(
                        sess,
                        h_in.as_ptr(),
                        sc.d_fused_proj.as_mut_ptr(),
                        num_tokens,
                        k_ws.as_mut_ptr(),
                        k_ws_b,
                        stream,
                    )?;
                    ops_tensor::split_4way_fp16(
                        &OnecatSplit4WayDesc {
                            src: sc.d_fused_proj.as_ptr(),
                            out0: sc.d_k.as_mut_ptr(),
                            out1: sc.d_v.as_mut_ptr(),
                            out2: DeviceMutPtr::null().as_mut_ptr(),
                            out3: DeviceMutPtr::null().as_mut_ptr(),
                            num_tokens,
                            d0: kv_dim_local,
                            d1: kv_dim_local,
                            d2: 0,
                            d3: 0,
                        },
                        stream,
                    )?;
                }
                KvProj::Separate { k_proj, v_proj } => {
                    k_proj.forward(
                        sess,
                        h_in.as_ptr(),
                        sc.d_k.as_mut_ptr(),
                        num_tokens,
                        k_ws.as_mut_ptr(),
                        k_ws_b,
                        stream,
                    )?;
                    v_proj.forward(
                        sess,
                        h_in.as_ptr(),
                        sc.d_v.as_mut_ptr(),
                        num_tokens,
                        k_ws.as_mut_ptr(),
                        k_ws_b,
                        stream,
                    )?;
                }
            }
            Ok(())
        };

        match &attn.qkv {
            FullAttnQkvProj::FusedAll { qkv_gate, has_gate } => {
                let kb = qkv_gate.forward_cached(
                    sess,
                    h_in.as_ptr(),
                    sc.d_fused_proj.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    head_mode,
                    stream,
                )?;
                if part == TwoPartId::A {
                    kept.head_bytes = kb;
                }
                let split_desc = if *has_gate {
                    OnecatSplit4WayDesc {
                        src: sc.d_fused_proj.as_ptr(),
                        out0: sc.d_qkv.as_mut_ptr(),
                        out1: sc.d_z_or_gate.as_mut_ptr(),
                        out2: sc.d_k.as_mut_ptr(),
                        out3: sc.d_v.as_mut_ptr(),
                        num_tokens,
                        d0: q_dim_local,
                        d1: q_dim_local,
                        d2: kv_dim_local,
                        d3: kv_dim_local,
                    }
                } else {
                    OnecatSplit4WayDesc {
                        src: sc.d_fused_proj.as_ptr(),
                        out0: sc.d_qkv.as_mut_ptr(),
                        out1: sc.d_k.as_mut_ptr(),
                        out2: sc.d_v.as_mut_ptr(),
                        out3: DeviceMutPtr::null().as_mut_ptr(),
                        num_tokens,
                        d0: q_dim_local,
                        d1: kv_dim_local,
                        d2: kv_dim_local,
                        d3: 0,
                    }
                };
                ops_tensor::split_4way_fp16(&split_desc, stream)?;
            }
            FullAttnQkvProj::FusedQGate { q_qgate, kv } => {
                let kb = q_qgate.forward_cached(
                    sess,
                    h_in.as_ptr(),
                    sc.d_fused_proj.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    head_mode,
                    stream,
                )?;
                if part == TwoPartId::A {
                    kept.head_bytes = kb;
                }
                ops_tensor::split_4way_fp16(
                    &OnecatSplit4WayDesc {
                        src: sc.d_fused_proj.as_ptr(),
                        out0: sc.d_qkv.as_mut_ptr(),
                        out1: sc.d_z_or_gate.as_mut_ptr(),
                        out2: DeviceMutPtr::null().as_mut_ptr(),
                        out3: DeviceMutPtr::null().as_mut_ptr(),
                        num_tokens,
                        d0: q_dim_local,
                        d1: q_dim_local,
                        d2: 0,
                        d3: 0,
                    },
                    stream,
                )?;
                let kv_need = match kv {
                    KvProj::Fused(kv_proj) => kv_proj.prefill_workspace_bytes(),
                    KvProj::Separate { k_proj, v_proj } => k_proj
                        .prefill_workspace_bytes()
                        .max(v_proj.prefill_workspace_bytes()),
                };
                let (kv_ws, kv_ws_b) = wp.select_mid_ws(
                    part,
                    &mut kept.head_bytes,
                    &mut kept.tail_bytes,
                    kv_need,
                    ws_ptr,
                    ws_bytes,
                );
                run_kv(kv, kv_ws, kv_ws_b)?;
            }
            FullAttnQkvProj::Separate {
                q_proj,
                q_gate_proj,
                kv,
            } => {
                q_proj.forward(
                    sess,
                    h_in.as_ptr(),
                    sc.d_qkv.as_mut_ptr(),
                    num_tokens,
                    wp.head_ptr.as_mut_ptr(),
                    wp.head_bytes,
                    stream,
                )?;
                if let Some(qg) = q_gate_proj {
                    qg.forward(
                        sess,
                        h_in.as_ptr(),
                        sc.d_z_or_gate.as_mut_ptr(),
                        num_tokens,
                        wp.head_ptr.as_mut_ptr(),
                        wp.head_bytes,
                        stream,
                    )?;
                }
                run_kv(kv, wp.head_ptr, wp.head_bytes)?;
            }
        }

        let kv = sh.kv_arena.layer(attn.kv_layer_idx);
        ops_attention::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                q: sc.d_qkv.as_mut_ptr(),
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                q_norm_w: attn.q_norm_w.as_ptr(),
                k_norm_w: attn.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: ptrs.positions.as_typed_ptr::<i32>(),
                slot_mapping: ptrs.slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr(),
                v_scales: kv.v_scales_mut_ptr(),
                num_tokens,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.rotary_dim,
                block_size: sh.kv_arena.block_size,
                rms_eps: sh.rms_eps,
                gemma_norm: sh.gemma_rms_norm,
                neox_style: true,
                kv_codec: sh.kv_arena.kv_codec,
            },
            stream,
        )?;

        let (pa_ws_ptr, pa_ws_bytes) = wp.select_mid_ws(
            part,
            &mut kept.head_bytes,
            &mut kept.tail_bytes,
            ATTN_MID_SCRATCH,
            ws_ptr,
            ws_bytes,
        );
        let pa_desc = OnecatPagedAttnDesc {
            q: sc.d_qkv.as_ptr(),
            k_cache: kv.k_cache.as_ptr(),
            v_cache: kv.v_cache.as_ptr(),
            k_scales: kv.k_scales_ptr(),
            v_scales: kv.v_scales_ptr(),
            block_table: ptrs.block_table.as_typed_ptr::<i32>(),
            seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
            query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
            output: sc.d_attn_out.as_mut_ptr(),
            workspace: pa_ws_ptr.as_mut_ptr(),
            workspace_bytes: pa_ws_bytes,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            num_q_heads: sh.local_q_heads,
            num_kv_heads: sh.local_kv_heads,
            head_dim: sh.head_dim,
            block_size: sh.kv_arena.block_size,
            sliding_window: 0,
            softmax_scale,
            kv_codec: sh.kv_arena.kv_codec,
            is_causal: true,
        };
        if attn.qkv.has_output_gate() {
            ops_attention::paged_attention_gated_fp16(
                sess,
                &pa_desc,
                DevicePtr::from_buf(&sc.d_z_or_gate),
                stream,
            )?;
        } else {
            ops_attention::paged_attention(sess, &pa_desc, stream)?;
        }

        let (out_ws_ptr, out_ws_bytes, out_mode) = wp.select_proj2_ws(
            part,
            &mut kept.head_bytes,
            &mut kept.tail_bytes,
            attn.o_proj.prefill_workspace_bytes(),
            true,
            ws_ptr,
            ws_bytes,
        );
        let tb = attn.o_proj.forward_cached(
            sess,
            sc.d_attn_out.as_ptr(),
            h_out.as_mut_ptr(),
            num_tokens,
            out_ws_ptr.as_mut_ptr(),
            out_ws_bytes,
            out_mode,
            stream,
        )?;
        if part == TwoPartId::A && wp.can_keep_tail {
            kept.tail_bytes = tb;
        }
        Ok(())
    }
}
