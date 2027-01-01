// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Muse Glimmer's KV write and attention of one layer, for a whole pass or for one part of it.

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc, OnecatStream, Session,
};

use crate::blocks::PagedKvArena;

use super::types::{MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};

/// The sizes of a pass, or of one part of it.
#[derive(Clone, Copy)]
pub(super) struct StepShape {
    pub(super) num_seqs: i32,
    pub(super) num_tokens: i32,
    pub(super) max_q_len: i32,
    pub(super) max_kv_len: i32,
    pub(super) max_blocks_per_seq: i32,
}

/// Weightless QK-Norm + optional RoPE (iRoPE: SWA uses RoPE, global is NoPE) + KV write, then the
/// gated PagedAttention (`sigmoid(gate) * attn_out`) with the layer's sliding window, from `d_q`,
/// `d_k`, `d_v` and `d_gate` to `d_attn_out`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_kv_and_attend(
    sess: &Session,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    swa_kv: Option<&PagedKvArena>,
    layer: usize,
    ptrs: &StepPtrs,
    shape: StepShape,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let l = &sh.layers[layer];
    let (arena, slot_mapping, block_table) = if l.in_swa_ring {
        let Some(ring) = swa_kv else {
            bail!("MuseGlimmer layer {layer} keeps its KV in the SWA ring, but no ring was given");
        };
        (ring, ptrs.swa_slot_mapping, ptrs.swa_block_table)
    } else {
        (&sh.kv_arena, ptrs.slot_mapping, ptrs.block_table)
    };
    let kv = arena.layer(l.kv_layer);
    ops_attention::qk_norm_rope_kv_write(
        &OnecatQkNormRopeKvDesc {
            q: sc.d_q.as_mut_ptr(),
            k: sc.d_k.as_mut_ptr(),
            v: sc.d_v.as_ptr(),
            q_norm_w: sh.d_ones_d.as_ptr(),
            k_norm_w: sh.d_ones_d.as_ptr(),
            cos_sin_cache: ptrs.cos_sin_rows.as_ptr(),
            positions: ptrs.positions.as_typed_ptr::<i32>(),
            slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
            k_cache: kv.k_cache.as_mut_ptr(),
            v_cache: kv.v_cache.as_mut_ptr(),
            k_scales: kv.k_scales_mut_ptr(),
            v_scales: kv.v_scales_mut_ptr(),
            num_tokens: shape.num_tokens,
            num_q_heads: sh.local_q_heads,
            num_kv_heads: sh.local_kv_heads,
            head_dim: sh.head_dim,
            rotary_dim: l.rotary_dim,
            block_size: arena.block_size,
            rms_eps: sh.meta.rms_norm_eps,
            gemma_norm: false,
            neox_style: true,
            kv_codec: arena.kv_codec,
        },
        stream,
    )?;
    let pa_desc = OnecatPagedAttnDesc {
        q: sc.d_q.as_ptr(),
        k_cache: kv.k_cache.as_ptr(),
        v_cache: kv.v_cache.as_ptr(),
        k_scales: kv.k_scales_ptr(),
        v_scales: kv.v_scales_ptr(),
        block_table: block_table.as_typed_ptr::<i32>(),
        seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
        query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
        output: sc.d_attn_out.as_mut_ptr(),
        workspace: ws_ptr.as_mut_ptr(),
        workspace_bytes: ws_bytes,
        num_seqs: shape.num_seqs,
        num_tokens: shape.num_tokens,
        max_q_len: shape.max_q_len,
        max_kv_len: shape.max_kv_len,
        max_blocks_per_seq: shape.max_blocks_per_seq,
        num_q_heads: sh.local_q_heads,
        num_kv_heads: sh.local_kv_heads,
        head_dim: sh.head_dim,
        block_size: arena.block_size,
        sliding_window: l.sliding_window,
        softmax_scale: sh.softmax_scale,
        kv_codec: arena.kv_codec,
        is_causal: true,
    };
    let gate = DevicePtr::from_buf(&sc.d_gate);
    if ptrs.row_sees.is_null() {
        ops_attention::paged_attention_gated_fp16(sess, &pa_desc, gate, stream)
    } else {
        ops_attention::spec_tree_attention(sess, &pa_desc, gate, ptrs.row_sees, stream)
    }
}
