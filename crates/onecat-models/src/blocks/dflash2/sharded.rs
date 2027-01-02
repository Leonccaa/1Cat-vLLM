// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Shared DFlash2 TP-sharded embedding & N-sharded `conv_proj` helpers (safe Rust).

use anyhow::{Result, bail};
use std::ptr;

use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, GraphCache, OnecatCommRmsNormDesc,
    OnecatConcat5WayDesc, OnecatDtype, OnecatGemmInt8Qpn8Desc, OnecatKvCodec, OnecatSliceCopyDesc,
    OnecatSpecCtxKvWriteDesc, OnecatSpecRmsNormResDesc, OnecatStream, P2pLlHandle, Session,
};

use crate::blocks::{UnifiedLmHead, VocabParallelEmbed, require_comm};
use crate::{MTP_DRAFT_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, spec_graph_key};
use onecat_weights::LinearWeight;

use super::ctx_kv::dflash2_allow_qpn8_ctx_gemm;
use super::weights::linear_forward_m8_or_fast;
use super::{
    DFlash2CtxScratchRef, DFlash2DraftHeadMode, DFlash2RoundLayout, DFlash2Shared, PackedM8Weight,
    SharedDFlash2Engine, StepRope,
};

/// Looks up DFlash2 draft query token embeddings, transparently handling both TP vocab-sharded
/// (`VocabParallelEmbed`) and replicated FP16 embedding tables.
#[allow(clippy::too_many_arguments)]
pub(super) fn embed_draft_tokens(
    vocab_embed: Option<&VocabParallelEmbed>,
    embed_tokens: DevicePtr,
    comm: Option<&Comm>,
    token_ids: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    vocab_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    if let Some(ve) = vocab_embed {
        ve.lookup(comm, token_ids, out_fp16, num_tokens, stream)
    } else {
        ops_tensor::embedding_lookup_fp16(
            token_ids,
            embed_tokens,
            out_fp16,
            num_tokens,
            hidden_size,
            vocab_size,
            stream,
        )
    }
}

/// Fused draft query token embedding + FP32 residual init + layer-0 BF16-RNE RMSNorm.
/// On TP4 NVLink P2P with vocab-sharded embeddings (`H in {2048, 6144}`), collapses 4 kernels
/// (`dcp_map_slots + embedding_lookup + all_reduce + spec_rmsnorm_f32_res`) into 1 single 1-hop launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn embed_and_norm_draft_tokens(
    vocab_embed: Option<&VocabParallelEmbed>,
    embed_tokens: DevicePtr,
    comm: Option<&Comm>,
    p2p_ll: Option<&P2pLlHandle>,
    tp_size: usize,
    token_ids: DevicePtr,
    norm_weight: DevicePtr,
    embed_scratch_fp16: &DeviceBuffer,
    out_norm_fp16: DeviceMutPtr,
    out_res_f32: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    vocab_size: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    if tp_size == 4
        && (hidden_size == 2048 || hidden_size == 6144)
        && let (Some(ve), Some(handle)) = (vocab_embed, p2p_ll)
        && ve.is_sharded()
    {
        return ops_comm::p2p_ll_vocab_embed_rmsnorm(
            handle,
            &ops_comm::P2pLlVocabEmbedNormArgs {
                token_ids,
                embed_weight: ve.weight_ptr(),
                norm_weight,
                out_norm: out_norm_fp16,
                out_res_f32,
                num_tokens,
                hidden_size,
                vocab_local: ve.vocab_local(),
                vocab_offset: ve.vocab_offset(),
                eps,
            },
            stream,
        );
    }
    embed_draft_tokens(
        vocab_embed,
        embed_tokens,
        comm,
        token_ids,
        DeviceMutPtr::from_buf(embed_scratch_fp16),
        num_tokens,
        hidden_size,
        vocab_size,
        stream,
    )?;
    ops_spec::spec_rmsnorm_f32_res(
        &OnecatSpecRmsNormResDesc {
            x: embed_scratch_fp16.as_ptr(),
            residual_f32: out_res_f32.as_mut_ptr(),
            weight: norm_weight.as_ptr(),
            out: out_norm_fp16.as_mut_ptr(),
            num_tokens,
            hidden_size,
            eps,
            residual_scale: 1.0,
            has_residual: false,
        },
        stream,
    )
}

impl SharedDFlash2Engine {
    /// Projects `d_draft_hidden` through `attention_conv` or `mlp_conv` `kernel_projection` into
    /// `self.d_draft_conv_delta` (`[num_tokens, 2 * taps * num_groups]` row-major FP16).
    /// When `conv_proj_is_n_sharded`, runs the local N-sharded GEMM into `d_draft_conv_local`,
    /// AllGathers across TP ranks, and unpacks `[tp, M, n_local]` -> `[M, tp * n_local]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_draft_conv_delta(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        proj: &LinearWeight,
        packed: Option<&PackedM8Weight>,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = &self.shared;
        let tp = sh.host.tp_size;
        if !sh.conv_proj_is_n_sharded || tp <= 1 {
            return linear_forward_m8_or_fast(
                proj,
                packed,
                sess,
                DevicePtr::from_buf(&self.d_draft_hidden),
                DeviceMutPtr::from_buf(&self.d_draft_conv_delta),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            );
        }

        let n_local = proj.out_features();
        let full_n = n_local * (tp as i32);
        let count = (num_tokens as usize) * (n_local as usize);
        linear_forward_m8_or_fast(
            proj,
            packed,
            sess,
            DevicePtr::from_buf(&self.d_draft_hidden),
            DeviceMutPtr::from_buf(&self.d_draft_conv_local),
            num_tokens,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        // 1-hop TP4 NVLink P2P-LL strided column AllGather: kills `all_gather` + 4x `slice_copy`!
        const P2P_AG_COLS_MAX_BYTES: usize = 96 * 6144 * 2;
        if tp == 4
            && (n_local & 7) == 0
            && count * 2 <= P2P_AG_COLS_MAX_BYTES
            && let Some(handle) = p2p_ll
        {
            return ops_comm::p2p_ll_all_gather_cols_fp16(
                handle,
                DevicePtr::from_buf(&self.d_draft_conv_local),
                DeviceMutPtr::from_buf(&self.d_draft_conv_delta),
                num_tokens,
                n_local,
                stream,
            );
        }
        let comm_ref = require_comm(comm, "DFlash2 N-sharded conv_proj all_gather")?;
        if num_tokens == 1 {
            return ops_comm::all_gather(
                comm_ref,
                DevicePtr::from_buf(&self.d_draft_conv_local),
                DeviceMutPtr::from_buf(&self.d_draft_conv_delta),
                count,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            );
        }
        ops_comm::all_gather(
            comm_ref,
            DevicePtr::from_buf(&self.d_draft_conv_local),
            DeviceMutPtr::from_buf(&self.d_draft_conv_gather),
            count,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        for r in 0..tp {
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: DevicePtr::from_buf_offset(&self.d_draft_conv_gather, r * count * 2)
                        .as_ptr(),
                    dst: self.d_draft_conv_delta.as_mut_ptr(),
                    num_rows: num_tokens,
                    copy_cols: n_local,
                    src_stride: n_local,
                    src_col_off: 0,
                    dst_stride: full_n,
                    dst_col_off: (r as i32) * n_local,
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Runs DFlash2 parallel-block draft forward + greedy draft LM head into `self.d_draft_out_ids`,
    /// accepting an optional `VocabParallelEmbed` for TP vocab-sharded `dflash2.embed_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_draft_with_embed(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        embed_tokens: DevicePtr,
        vocab_embed: Option<&VocabParallelEmbed>,
        lm_head: &UnifiedLmHead,
        d_block_table: &DeviceBuffer,
        d_workspace: &DeviceBuffer,
        eff_b: usize,
        active_k: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mask_hidden_ptr = self.forward_draft_backbone_with_embed(
            sess,
            comm,
            embed_tokens,
            vocab_embed,
            lm_head,
            d_block_table,
            d_workspace,
            eff_b,
            active_k,
            max_kv_len,
            max_blocks_per_seq,
            stream,
        )?;
        let sh = &self.shared;
        let (k1, num_draft_rows) = (active_k + 1, (eff_b * active_k) as i32);
        let (ws_ptr, ws_bytes) = (DeviceMutPtr::from_buf(d_workspace), d_workspace.len());
        let out_draft_ptr = DeviceMutPtr::from_buf(&self.d_draft_out_ids);
        if let Some(ref selector) = self.candidate_selector
            && lm_head.vocab_owned()
        {
            return selector.select_greedy(
                sess,
                comm,
                lm_head,
                mask_hidden_ptr,
                self.df_slot_ptr(0),
                k1 as i32,
                eff_b,
                active_k,
                out_draft_ptr,
                self.tree.as_ref(),
                ws_ptr,
                ws_bytes,
                stream,
            );
        }
        match sh.host.draft_head_mode {
            DFlash2DraftHeadMode::QpnOrCertify => {
                lm_head.run_qpn_draft_argmax(
                    sess,
                    comm,
                    mask_hidden_ptr,
                    num_draft_rows,
                    out_draft_ptr,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            DFlash2DraftHeadMode::HotNvfp4OrFp16 => {
                lm_head.run_hot_nvfp4_draft_and_local_argmax(
                    sess,
                    mask_hidden_ptr,
                    num_draft_rows,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                lm_head.finish_hot_nvfp4_draft_argmax(
                    comm,
                    num_draft_rows,
                    out_draft_ptr,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Prepares the 5-slot DFlash2 draft metadata slab when `d_block_table` already holds all
    /// active sequence rows at stride `max_blocks_per_seq_cap` (e.g. GLM-5.4 Stage-3 right after
    /// `prepare_verify_step_replay`). Uploads only the 5-slot slab plus `bt_patches` (0..=2 tail
    /// entries/seq, ~4 B) on `copy_stream` overlapped behind `populate_context_kv_comm`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_draft_round_resident_bt(
        &mut self,
        sess: &Session,
        graph_cache: &GraphCache,
        anchors: &[i32],
        base_kv_lens: &[i32],
        verify_slot_mapping: &[i32],
        bt_patches: &[(usize, usize, i32)],
        draft_k: usize,
        bucket_size: Option<usize>,
        d_block_table: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<DFlash2RoundLayout> {
        let actual_b = anchors.len();
        self.finish_pending_draft_d2h(sess)?;
        if actual_b == 0 || actual_b > self.shared.max_batch {
            bail!(
                "DFlash2 prepare_draft_round_resident_bt: num_seqs {actual_b} out of 1..={}",
                self.shared.max_batch
            );
        }
        let active_k = draft_k.clamp(1, self.shared.steps);
        let k1 = active_k + 1;
        if base_kv_lens.len() < actual_b || verify_slot_mapping.len() < actual_b * k1 {
            bail!("DFlash2 prepare_draft_round_resident_bt: metadata slice too short");
        }
        let use_graph = bucket_size.is_some_and(|b| {
            let draft_key = spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, active_k, self.shared.steps);
            let verify_key = spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, active_k, self.shared.steps);
            b >= actual_b
                && b <= self.shared.max_batch
                && graph_cache.has(draft_key)
                && (self.draft_only_graph || graph_cache.has(verify_key))
        });
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        let dst_stride = self.shared.host.max_blocks_per_seq_cap;
        let dummy_kv = self.shared.host.dummy_kv_block;
        let block_size_i32 = self.shared.host.block_size;
        let dummy_slot = dummy_kv * block_size_i32;

        self.last_verify_eff_b = eff_b;
        self.last_verify_k = active_k;
        self.sync_launched_in_round = false;
        self.prev_round_synced_async = false;

        let s = self.meta_slot_elems;
        let mask_id = self.shared.mask_token_id;
        for i in 0..actual_b {
            let base_len = base_kv_lens[i];
            self.h_df_meta_slab[3 * s + i] = base_len + k1 as i32;
            self.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            for j in 0..k1 {
                self.h_df_meta_slab[i * k1 + j] = if j == 0 { anchors[i] } else { mask_id };
                self.h_df_meta_slab[s + i * k1 + j] = (base_len + j as i32).max(0);
                self.h_df_meta_slab[2 * s + i * k1 + j] = verify_slot_mapping[i * k1 + j];
            }
        }
        for i in actual_b..eff_b {
            self.h_df_meta_slab[3 * s + i] = k1 as i32;
            self.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            for j in 0..k1 {
                self.h_df_meta_slab[i * k1 + j] = if j == 0 { 0 } else { mask_id };
                self.h_df_meta_slab[s + i * k1 + j] = j as i32;
                self.h_df_meta_slab[2 * s + i * k1 + j] =
                    dummy_slot + (j as i32).min(block_size_i32 - 1);
            }
        }
        self.h_df_meta_slab[4 * s + eff_b] = (eff_b * k1) as i32;
        if self.draft_ring.is_some() {
            let n = eff_b * k1;
            if self.draft_ring_slots.len() < n {
                bail!(
                    "DFlash2 draft ring: {} staged slots < {n}",
                    self.draft_ring_slots.len()
                );
            }
            self.h_df_meta_slab[2 * s..2 * s + n].copy_from_slice(&self.draft_ring_slots[..n]);
        }

        let cp = sess.copy_stream();
        let use_copy = !cp.is_null() && cp != stream;
        let upload_stream = if use_copy { cp } else { stream };

        self.d_df_meta_slab
            .copy_from_host_slice(&self.h_df_meta_slab[..5 * s], upload_stream)?;
        for &(row, col, val) in bt_patches {
            let idx = row * dst_stride + col;
            if idx < self.h_ver_block_table.len() && (idx + 1) * 4 <= d_block_table.len() {
                self.h_ver_block_table[idx] = val;
                ops_mem::memcpy_h2d_slice_async(
                    DeviceMutPtr::from_buf_offset(d_block_table, idx * 4),
                    &self.h_ver_block_table[idx..idx + 1],
                    upload_stream,
                )?;
            }
        }
        if use_copy {
            self.df_meta_h2d_done_ev.record(upload_stream)?;
            ops_mem::stream_wait_event(stream, &self.df_meta_h2d_done_ev)?;
        }
        self.invalidate_bt_cache();

        Ok(DFlash2RoundLayout {
            actual_b,
            eff_b,
            active_k,
            k1,
            dst_stride,
            use_graph,
            has_rope_delta: false,
        })
    }
}

impl DFlash2Shared {
    #[inline]
    pub(super) fn can_use_fused_all_ctx_kv(
        &self,
        cur_toks: usize,
        allow_global_bss: bool,
        has_buf: bool,
    ) -> bool {
        matches!(
            self.kv_codec,
            OnecatKvCodec::ONECAT_KV_FP16
                | OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
                | OnecatKvCodec::ONECAT_KV_FP8_E4M3
        ) && cur_toks > 0
            && cur_toks <= 128
            && cur_toks <= self.max_df_toks
            && dflash2_allow_qpn8_ctx_gemm(allow_global_bss, cur_toks as i32)
            && (self.head_dim == 64 || self.head_dim == 128)
            && self.m8_all_ctx_kv.is_some()
            && has_buf
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_aux_to_ctx_hidden(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scratch: &DFlash2CtxScratchRef<'_>,
        cur_toks: usize,
        tap_byte_off: usize,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let h = self.hidden_size;
        let cur_toks_i32 = cur_toks as i32;
        let num_targets = scratch.d_aux_taps.len();
        if self.fc_is_k_sharded {
            let k_local = self.fc.in_features();
            let my_start = (self.host.rank as i32) * k_local;
            let my_end = my_start + k_local;
            for (slot, tap) in scratch.d_aux_taps.iter().enumerate() {
                let tap_start = (slot as i32) * h;
                let lo = tap_start.max(my_start);
                let hi = (tap_start + h).min(my_end);
                if lo < hi {
                    ops_tensor::tensor_slice_copy_fp16(
                        &OnecatSliceCopyDesc {
                            src: DevicePtr::from_buf_offset(tap, tap_byte_off).as_ptr(),
                            dst: scratch.d_aux_cat.as_mut_ptr(),
                            num_rows: cur_toks_i32,
                            copy_cols: hi - lo,
                            src_stride: h,
                            src_col_off: lo - tap_start,
                            dst_stride: k_local,
                            dst_col_off: lo - my_start,
                        },
                        stream,
                    )?;
                }
            }
        } else if num_targets == 5 {
            ops_tensor::concat_5way_fp16(
                &OnecatConcat5WayDesc {
                    src0: DevicePtr::from_buf_offset(&scratch.d_aux_taps[0], tap_byte_off).as_ptr(),
                    src1: DevicePtr::from_buf_offset(&scratch.d_aux_taps[1], tap_byte_off).as_ptr(),
                    src2: DevicePtr::from_buf_offset(&scratch.d_aux_taps[2], tap_byte_off).as_ptr(),
                    src3: DevicePtr::from_buf_offset(&scratch.d_aux_taps[3], tap_byte_off).as_ptr(),
                    src4: DevicePtr::from_buf_offset(&scratch.d_aux_taps[4], tap_byte_off).as_ptr(),
                    dst: scratch.d_aux_cat.as_mut_ptr(),
                    num_rows: cur_toks_i32,
                    cols_per_src: h,
                },
                stream,
            )?;
        } else {
            let dst_stride = (num_targets as i32) * h;
            for (slot, tap) in scratch.d_aux_taps.iter().enumerate() {
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: DevicePtr::from_buf_offset(tap, tap_byte_off).as_ptr(),
                        dst: scratch.d_aux_cat.as_mut_ptr(),
                        num_rows: cur_toks_i32,
                        copy_cols: h,
                        src_stride: h,
                        src_col_off: 0,
                        dst_stride,
                        dst_col_off: (slot as i32) * h,
                    },
                    stream,
                )?;
            }
        }

        let m8_fc = if scratch.allow_global_bss {
            self.m8_fc.as_ref()
        } else {
            None
        };
        linear_forward_m8_or_fast(
            &self.fc,
            m8_fc,
            sess,
            DevicePtr::from_buf(scratch.d_aux_cat),
            DeviceMutPtr::from_buf(scratch.d_ctx_hidden),
            cur_toks_i32,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        if self.fc_is_k_sharded {
            let comm_ref = require_comm(comm, "DFlash2 K-sharded fc all_reduce")?;
            let can_1stage = scratch.allow_global_bss
                && comm_ref.has_nvlink_p2p()
                && (comm_ref.world_size() == 2 || comm_ref.world_size() == 4)
                && cur_toks_i32 <= 64
                && (h & 15) == 0
                && ((DevicePtr::from_buf(scratch.d_ctx_hidden).as_u64()
                    | self.hidden_norm.as_u64())
                    & 15)
                    == 0
                && cur_toks * (h as usize) <= 1_310_720;
            if can_1stage {
                return ops_comm::push_1stage_rms_norm_fp16(
                    comm_ref,
                    &OnecatCommRmsNormDesc {
                        hidden_inout: scratch.d_ctx_hidden.as_mut_ptr(),
                        residual_inout: ptr::null_mut(),
                        norm_weight: self.hidden_norm.as_ptr(),
                        k16_output: ptr::null_mut(),
                        num_tokens: cur_toks_i32,
                        hidden_size: h,
                        eps: self.host.rms_eps,
                        gemma_style: false,
                        recv_only: false,
                    },
                    stream,
                );
            }
            ops_comm::all_reduce(
                comm_ref,
                DevicePtr::from_buf(scratch.d_ctx_hidden),
                DeviceMutPtr::from_buf(scratch.d_ctx_hidden),
                cur_toks * (h as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        ops_spec::spec_rmsnorm_f32_res(
            &OnecatSpecRmsNormResDesc {
                x: scratch.d_ctx_hidden.as_ptr(),
                residual_f32: ptr::null_mut(),
                weight: self.hidden_norm.as_ptr(),
                out: scratch.d_ctx_hidden.as_mut_ptr(),
                num_tokens: cur_toks_i32,
                hidden_size: h,
                eps: self.host.rms_eps,
                residual_scale: 1.0,
                has_residual: false,
            },
            stream,
        )
    }

    pub(super) fn project_all_ctx_kv_gemm(
        &self,
        pw: &super::PackedM8Weight,
        d_ctx_hidden: &DeviceBuffer,
        d_ctx_kv_all: &DeviceBuffer,
        cur_toks_i32: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let outs_arr = [DeviceMutPtr::from_buf(d_ctx_kv_all)];
        let ns_arr = [pw.n];
        ops_linear::gemm_int8_qpn8_sm70(
            &OnecatGemmInt8Qpn8Desc {
                a: d_ctx_hidden.as_ptr(),
                codes: pw.codes.as_ptr(),
                scales_f16: pw.scales_f16.as_ptr(),
                outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                n_list: ns_arr.as_ptr(),
                num_outs: 1,
                ba_weight: ptr::null(),
                b_out: ptr::null_mut(),
                a_out: ptr::null_mut(),
                ba_n: 0,
                m: cur_toks_i32,
                k: pw.k,
                alpha: 1.0,
            },
            stream,
        )
    }

    pub(super) fn write_preprojected_ctx_kv_chunk(
        &self,
        d_ctx_kv_all: &DeviceBuffer,
        cur_toks_i32: i32,
        rope: StepRope,
        slot_chunk_ptr: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let has_scales = self.host.kv_codec.has_scales();
        let n_layers = self.num_layers;
        let k_norm_ptrs: Vec<DevicePtr> = self.layers.iter().map(|l| l.k_norm_w).collect();
        let k_cache_ptrs: Vec<DeviceMutPtr> =
            self.k_caches.iter().map(DeviceMutPtr::from_buf).collect();
        let v_cache_ptrs: Vec<DeviceMutPtr> =
            self.v_caches.iter().map(DeviceMutPtr::from_buf).collect();
        let desc = OnecatSpecCtxKvWriteDesc {
            ctx_kv_all: d_ctx_kv_all.as_ptr(),
            k_norm_ptrs: DevicePtr::slice_as_raw_ptrs(&k_norm_ptrs),
            k_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&k_cache_ptrs),
            v_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&v_cache_ptrs),
            cos_sin_cache: rope.cos_sin_cache.as_ptr(),
            positions: rope.positions.as_typed_ptr::<i32>(),
            slot_mapping: slot_chunk_ptr.as_typed_ptr::<i32>(),
            num_layers: n_layers as i32,
            num_tokens: cur_toks_i32,
            num_kv_heads: self.local_kv_heads,
            rms_eps: self.host.rms_eps,
        };
        if self.kv_codec == OnecatKvCodec::ONECAT_KV_FP16 && self.head_dim == 128 {
            return ops_attn::spec_ctx_kv_norm_rope_write(&desc, stream);
        }
        let (ks_vec, vs_vec) = if has_scales {
            let mut ks = Vec::with_capacity(n_layers);
            let mut vs = Vec::with_capacity(n_layers);
            for d in 0..n_layers {
                if self.k_caches[d].len() < self.df_kv_bytes
                    || self.v_caches[d].len() < self.df_kv_bytes
                {
                    bail!(
                        "DFlash2 layer {d} quantized KV buffer ({} B) smaller than expected ({} B)",
                        self.k_caches[d].len(),
                        self.df_kv_bytes
                    );
                }
                ks.push(DeviceMutPtr::from_buf_offset(
                    &self.k_caches[d],
                    self.df_scale_off,
                ));
                vs.push(DeviceMutPtr::from_buf_offset(
                    &self.v_caches[d],
                    self.df_scale_off,
                ));
            }
            (Some(ks), Some(vs))
        } else {
            (None, None)
        };
        ops_attn::spec_ctx_kv_norm_rope_write_quant(
            &desc,
            ks_vec.as_deref(),
            vs_vec.as_deref(),
            self.head_dim,
            self.kv_codec,
            stream,
        )
    }
}
