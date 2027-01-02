// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.1 — Shared DFlash2 multi-codec context KV cache population (safe Rust).

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::linear as ops_linear;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc,
    OnecatQkNormRopeKvDesc, OnecatStream, Session,
};

use crate::blocks::dense_ops::{DenseLinearExCall, try_forward_dense_linear_ex};
use onecat_weights::LinearWeight;

use super::weights::linear_forward_fast;
use super::{DFlash2CtxScratchRef, DFlash2Shared, SharedDFlash2Engine};

/// Returns `true` when `gemm_int8_qpn8_sm70` can execute without cross-stream global BSS
/// contention (`g_qpn8_ctask_*` for `m <= 8` and `g_qpn8_wmma_*` for `9 <= m <= 64`).
/// For `65..=512`, `onecat_gemm_int8_qpn8_sm70` dispatches the zero-BSS `dense_tiled_hmma` path.
#[inline]
pub(super) fn dflash2_allow_qpn8_ctx_gemm(allow_global_bss: bool, num_tokens: i32) -> bool {
    allow_global_bss || num_tokens > 64
}

impl DFlash2Shared {
    /// Populates DFlash2's context KV caches across all draft layers from caller-owned
    /// `scratch.d_aux_taps` using private projection buffers (`scratch`). Backward-compatible
    /// wrapper for replicated `dflash2.fc` hosts (passes `comm = None`).
    #[allow(clippy::too_many_arguments)]
    pub fn populate_context_kv_with_scratch(
        &self,
        sess: &Session,
        scratch: &DFlash2CtxScratchRef<'_>,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.populate_context_kv_with_scratch_comm(
            sess,
            None,
            scratch,
            num_tokens,
            positions_ptr,
            slot_mapping_ptr,
            d_workspace,
            stream,
        )
    }

    /// Populates DFlash2's context KV caches across all draft layers from caller-owned
    /// `scratch.d_aux_taps`, supporting both replicated and TP K-sharded `dflash2.fc` (with 1x
    /// FP16 AllReduce before `hidden_norm`), automatic sub-chunking by `scratch.ctx_chunk_cap`,
    /// fused 2-launch FP16 context KV, and FP16 / FP8_E4M3 / INT8_PER_TOKEN_HEAD codecs.
    #[allow(clippy::too_many_arguments)]
    pub fn populate_context_kv_with_scratch_comm(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scratch: &DFlash2CtxScratchRef<'_>,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_targets = scratch.d_aux_taps.len();
        if num_tokens <= 0 || num_targets == 0 {
            return Ok(());
        }
        if num_targets != self.target_layer_ids.len() {
            bail!(
                "DFlash2 populate_context_kv_with_scratch: tap count {} != expected {}",
                num_targets,
                self.target_layer_ids.len()
            );
        }
        let h = self.hidden_size;
        let tap_row_bytes = (h as usize) * 2;
        let ws_ptr = DeviceMutPtr::from_buf(d_workspace);
        let ws_bytes = d_workspace.len();
        let has_scales = self.host.kv_codec.has_scales();
        let total = num_tokens as usize;
        let chunk_cap = scratch.ctx_chunk_cap.max(1);

        let mut tok_off = 0usize;
        while tok_off < total {
            let rem = total - tok_off;
            // Balance the penultimate sub-chunk when a tiny tail (`< 65` tokens) would remain so
            // concurrent Prefill Lane chunks stay out of decode-only global-BSS GEMM kernels.
            let cur_toks = if chunk_cap >= 128 && rem > chunk_cap && rem - chunk_cap < 65 {
                rem / 2
            } else {
                rem.min(chunk_cap)
            };
            let cur_toks_i32 = cur_toks as i32;
            let tap_byte_off = tok_off * tap_row_bytes;
            let pos_chunk_ptr = positions_ptr.byte_add(tok_off * 4);
            let slot_chunk_ptr = slot_mapping_ptr.byte_add(tok_off * 4);

            // 1-2. Gather tapped target hidden states -> `fc` -> fused 1-stage NVLink push+norm
            //      (or AR + BF16-RNE RMSNorm).
            self.project_aux_to_ctx_hidden(
                sess,
                comm,
                scratch,
                cur_toks,
                tap_byte_off,
                ws_ptr,
                ws_bytes,
                stream,
            )?;

            // The chunk's cos/sin rows, once for all layers.
            let rope =
                self.rope
                    .fill_step(pos_chunk_ptr, cur_toks_i32, scratch.d_rope_rows, stream)?;

            // 3. Fast 2-launch fused all-layer context KV path (FP16 / INT8 / FP8, D=64/128, M<=128).
            if self.can_use_fused_all_ctx_kv(
                cur_toks,
                scratch.allow_global_bss,
                scratch.d_ctx_kv_all.is_some(),
            ) && let (Some(pw), Some(d_ctx_kv_all)) =
                (self.m8_all_ctx_kv.as_ref(), scratch.d_ctx_kv_all)
            {
                self.project_all_ctx_kv_gemm(
                    pw,
                    scratch.d_ctx_hidden,
                    d_ctx_kv_all,
                    cur_toks_i32,
                    stream,
                )?;
                self.write_preprojected_ctx_kv_chunk(
                    d_ctx_kv_all,
                    cur_toks_i32,
                    rope,
                    slot_chunk_ptr,
                    stream,
                )?;
                tok_off += cur_toks;
                continue;
            }

            // 4. General per-layer context KV path supporting FP16, FP8_E4M3, and INT8_PER_TOKEN_HEAD
            //    for arbitrary `cur_toks` (including long prefill chunks!).
            for (d, l) in self.layers.iter().enumerate() {
                let mut kv_fused = false;
                if dflash2_allow_qpn8_ctx_gemm(scratch.allow_global_bss, cur_toks_i32)
                    && let Some(ref pw) = l.m8_kv_ctx
                    && (cur_toks_i32 <= 40 || (cur_toks_i32 <= 128 && pw.n >= 4096))
                {
                    let outs_arr = [
                        DeviceMutPtr::from_buf(scratch.d_draft_k),
                        DeviceMutPtr::from_buf(scratch.d_draft_v),
                    ];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: scratch.d_ctx_hidden.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: l.m8_kv_ctx_ns.as_ptr(),
                            num_outs: l.m8_kv_ctx_ns.len() as i32,
                            ba_weight: ptr::null(),
                            b_out: ptr::null_mut(),
                            a_out: ptr::null_mut(),
                            ba_n: 0,
                            m: cur_toks_i32,
                            k: pw.k,
                            alpha: 1.0,
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused
                    && cur_toks_i32 <= 8
                    && let (
                        LinearWeight::Fp16 {
                            weight: kw,
                            n: kn,
                            k: kk,
                        },
                        LinearWeight::Fp16 {
                            weight: vw,
                            n: vn,
                            k: vk,
                        },
                    ) = (&l.k_proj, &l.v_proj)
                    && *kk == *vk
                    && (*kk % 64) == 0
                    && (*kn % 16) == 0
                    && (*vn % 16) == 0
                {
                    let ws_arr = [*kw, *vw];
                    let outs_arr = [
                        DeviceMutPtr::from_buf(scratch.d_draft_k),
                        DeviceMutPtr::from_buf(scratch.d_draft_v),
                    ];
                    let ns_arr = [*kn, *vn];
                    ops_linear::gemm_fp16_multi5_sm70(
                        &OnecatGemmFp16MultiDesc {
                            a: scratch.d_ctx_hidden.as_ptr(),
                            weights: DevicePtr::slice_as_raw_ptrs(&ws_arr),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: ns_arr.as_ptr(),
                            num_outs: ns_arr.len() as i32,
                            w_tail16: ptr::null(),
                            out_tail16: ptr::null_mut(),
                            m: cur_toks_i32,
                            k: *kk,
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused && (16..=512).contains(&cur_toks_i32) {
                    let ws = [&l.k_proj, &l.v_proj];
                    let outs = [
                        (
                            DeviceMutPtr::from_buf(scratch.d_draft_k),
                            l.k_proj.out_features(),
                        ),
                        (
                            DeviceMutPtr::from_buf(scratch.d_draft_v),
                            l.v_proj.out_features(),
                        ),
                    ];
                    let (ran, _) = try_forward_dense_linear_ex(
                        sess,
                        &DenseLinearExCall {
                            a_fp16: DevicePtr::from_buf(scratch.d_ctx_hidden),
                            a_k16: DevicePtr::null(),
                            weights: &ws,
                            outputs: &outs,
                            out_k16: DeviceMutPtr::null(),
                            ba_tail: None,
                            dp: None,
                            num_tokens: cur_toks_i32,
                            fuse_silu_mul: false,
                            ws_ptr,
                            ws_bytes,
                        },
                        stream,
                    )?;
                    kv_fused = ran;
                }
                if !kv_fused {
                    linear_forward_fast(
                        &l.k_proj,
                        sess,
                        DevicePtr::from_buf(scratch.d_ctx_hidden),
                        DeviceMutPtr::from_buf(scratch.d_draft_k),
                        cur_toks_i32,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    linear_forward_fast(
                        &l.v_proj,
                        sess,
                        DevicePtr::from_buf(scratch.d_ctx_hidden),
                        DeviceMutPtr::from_buf(scratch.d_draft_v),
                        cur_toks_i32,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }

                let (k_scales, v_scales) = if has_scales {
                    if self.k_caches[d].len() < self.df_kv_bytes
                        || self.v_caches[d].len() < self.df_kv_bytes
                    {
                        bail!(
                            "DFlash2 layer {d} quantized KV buffer ({} B) smaller than expected layout ({} B)",
                            self.k_caches[d].len(),
                            self.df_kv_bytes
                        );
                    }
                    (
                        DeviceMutPtr::from_buf_offset(&self.k_caches[d], self.df_scale_off)
                            .as_mut_ptr(),
                        DeviceMutPtr::from_buf_offset(&self.v_caches[d], self.df_scale_off)
                            .as_mut_ptr(),
                    )
                } else {
                    (ptr::null_mut(), ptr::null_mut())
                };

                let qk_desc = OnecatQkNormRopeKvDesc {
                    q: ptr::null_mut(),
                    k: scratch.d_draft_k.as_mut_ptr(),
                    v: scratch.d_draft_v.as_ptr(),
                    q_norm_w: ptr::null(),
                    k_norm_w: l.k_norm_w.as_ptr(),
                    cos_sin_cache: rope.cos_sin_cache.as_ptr(),
                    positions: rope.positions.as_typed_ptr::<i32>(),
                    slot_mapping: slot_chunk_ptr.as_typed_ptr::<i32>(),
                    k_cache: self.k_caches[d].as_mut_ptr(),
                    v_cache: self.v_caches[d].as_mut_ptr(),
                    k_scales,
                    v_scales,
                    num_tokens: cur_toks_i32,
                    num_q_heads: 0,
                    num_kv_heads: self.local_kv_heads,
                    head_dim: self.head_dim,
                    rotary_dim: self.head_dim,
                    block_size: self.host.block_size,
                    rms_eps: self.host.rms_eps,
                    gemma_norm: false,
                    neox_style: true,
                    kv_codec: self.kv_codec,
                };
                ops_attn::qk_norm_rope_kv_write(&qk_desc, stream)?;
            }
            tok_off += cur_toks;
        }
        Ok(())
    }
}

/// Per-block byte strides `(data_per_block, scale_per_block)` for one paged DFlash2 K or V buffer.
#[inline]
pub fn dflash2_paged_kv_block_strides(
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    kv_codec: onecat_plan::KvCodecKind,
) -> (usize, usize) {
    let data = (block_size * local_kv_heads * head_dim * kv_codec.bytes_per_elem_x2()) / 2;
    let scale = if kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    (data, scale)
}

/// Copies one paged physical KV block across all DFlash2 draft layers (K + V + optional scales)
/// from GPU into `dst_host_buf` on `dma_stream`.
#[allow(clippy::too_many_arguments)]
pub fn evict_dflash2_paged_kv_block_async(
    k_caches: &[DeviceBuffer],
    v_caches: &[DeviceBuffer],
    block_id: usize,
    data_per_block: usize,
    scale_offset: usize,
    scale_per_block: usize,
    dst_host_buf: onecat_ops::HostMutPtr,
    dma_stream: OnecatStream,
) -> Result<usize> {
    let data_off = block_id * data_per_block;
    let scale_off = scale_offset + block_id * scale_per_block;
    let mut host_off = 0usize;
    for (kc, vc) in k_caches.iter().zip(v_caches.iter()) {
        onecat_ops::mem::memcpy_d2h_host_async(
            dst_host_buf.byte_add(host_off),
            DevicePtr::from_buf_offset(kc, data_off),
            data_per_block,
            dma_stream,
        )?;
        host_off += data_per_block;
        onecat_ops::mem::memcpy_d2h_host_async(
            dst_host_buf.byte_add(host_off),
            DevicePtr::from_buf_offset(vc, data_off),
            data_per_block,
            dma_stream,
        )?;
        host_off += data_per_block;
        if scale_per_block > 0 {
            onecat_ops::mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(kc, scale_off),
                scale_per_block,
                dma_stream,
            )?;
            host_off += scale_per_block;
            onecat_ops::mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(vc, scale_off),
                scale_per_block,
                dma_stream,
            )?;
            host_off += scale_per_block;
        }
    }
    Ok(host_off)
}

/// Restores one paged physical KV block across all DFlash2 draft layers (K + V + optional scales)
/// from `src_host_buf` onto GPU on `dma_stream`.
#[allow(clippy::too_many_arguments)]
pub fn prefetch_dflash2_paged_kv_block_async(
    k_caches: &[DeviceBuffer],
    v_caches: &[DeviceBuffer],
    src_host_buf: onecat_ops::HostPtr,
    block_id: usize,
    data_per_block: usize,
    scale_offset: usize,
    scale_per_block: usize,
    dma_stream: OnecatStream,
) -> Result<usize> {
    let data_off = block_id * data_per_block;
    let scale_off = scale_offset + block_id * scale_per_block;
    let mut host_off = 0usize;
    for (kc, vc) in k_caches.iter().zip(v_caches.iter()) {
        onecat_ops::mem::memcpy_h2d_host_async(
            DeviceMutPtr::from_buf_offset(kc, data_off),
            src_host_buf.byte_add(host_off),
            data_per_block,
            dma_stream,
        )?;
        host_off += data_per_block;
        onecat_ops::mem::memcpy_h2d_host_async(
            DeviceMutPtr::from_buf_offset(vc, data_off),
            src_host_buf.byte_add(host_off),
            data_per_block,
            dma_stream,
        )?;
        host_off += data_per_block;
        if scale_per_block > 0 {
            onecat_ops::mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(kc, scale_off),
                src_host_buf.byte_add(host_off),
                scale_per_block,
                dma_stream,
            )?;
            host_off += scale_per_block;
            onecat_ops::mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(vc, scale_off),
                src_host_buf.byte_add(host_off),
                scale_per_block,
                dma_stream,
            )?;
            host_off += scale_per_block;
        }
    }
    Ok(host_off)
}

impl DFlash2Shared {
    /// Total paged context KV bytes per physical block across all draft layers (K + V + scales).
    #[inline]
    pub fn paged_kv_bytes_per_block(&self) -> usize {
        let (data, scale) = dflash2_paged_kv_block_strides(
            self.host.block_size as usize,
            self.local_kv_heads as usize,
            self.head_dim as usize,
            self.host.kv_codec,
        );
        self.num_layers * 2 * (data + scale)
    }

    pub fn evict_paged_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: onecat_ops::HostMutPtr,
        dma_stream: OnecatStream,
    ) -> Result<usize> {
        let (data, scale) = dflash2_paged_kv_block_strides(
            self.host.block_size as usize,
            self.local_kv_heads as usize,
            self.head_dim as usize,
            self.host.kv_codec,
        );
        evict_dflash2_paged_kv_block_async(
            &self.k_caches,
            &self.v_caches,
            block_id,
            data,
            self.df_scale_off,
            scale,
            dst_host_buf,
            dma_stream,
        )
    }

    pub fn prefetch_paged_kv_block_from_host_async(
        &self,
        src_host_buf: onecat_ops::HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
    ) -> Result<usize> {
        let (data, scale) = dflash2_paged_kv_block_strides(
            self.host.block_size as usize,
            self.local_kv_heads as usize,
            self.head_dim as usize,
            self.host.kv_codec,
        );
        prefetch_dflash2_paged_kv_block_async(
            &self.k_caches,
            &self.v_caches,
            src_host_buf,
            block_id,
            data,
            self.df_scale_off,
            scale,
            dma_stream,
        )
    }
}

impl SharedDFlash2Engine {
    /// Populates DFlash2's context KV caches across all draft layers from Main Path's `d_aux_taps`.
    #[allow(clippy::too_many_arguments)]
    pub fn populate_context_kv(
        &self,
        sess: &Session,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.populate_context_kv_comm(
            sess,
            None,
            num_tokens,
            positions_ptr,
            slot_mapping_ptr,
            d_workspace,
            stream,
        )
    }

    /// Populates DFlash2's context KV caches with `tp_comm` support for K-sharded `dflash2.fc`.
    #[allow(clippy::too_many_arguments)]
    pub fn populate_context_kv_comm(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let scratch = self.ctx_scratch_ref();
        self.shared.populate_context_kv_with_scratch_comm(
            sess,
            comm,
            &scratch,
            num_tokens,
            positions_ptr,
            slot_mapping_ptr,
            d_workspace,
            stream,
        )
    }

    /// Phase-1 token-independent context KV projection (`aux_cat + fc + norm + fused 5L k/v_proj`)
    /// into `self.d_ctx_kv_all`. Returns `Ok(true)` when pre-projected, `Ok(false)` to fall back.
    pub fn prepare_ctx_kv_proj_comm(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_tokens: i32,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<bool> {
        if num_tokens <= 0 {
            return Ok(false);
        }
        let n = num_tokens as usize;
        if n > self.ctx_chunk_cap
            || self.d_aux_taps.len() != self.shared.target_layer_ids.len()
            || !self
                .shared
                .can_use_fused_all_ctx_kv(n, true, !self.d_ctx_kv_all.is_empty())
        {
            return Ok(false);
        }
        let Some(ref pw) = self.shared.m8_all_ctx_kv else {
            return Ok(false);
        };
        let scratch = self.ctx_scratch_ref();
        self.shared.project_aux_to_ctx_hidden(
            sess,
            comm,
            &scratch,
            n,
            0,
            DeviceMutPtr::from_buf(d_workspace),
            d_workspace.len(),
            stream,
        )?;
        self.shared.project_all_ctx_kv_gemm(
            pw,
            &self.d_ctx_hidden,
            &self.d_ctx_kv_all,
            num_tokens,
            stream,
        )?;
        Ok(true)
    }

    /// Phase-2 single-launch fused 5-layer K-Norm + NeoX RoPE + quantized KV cache write consuming
    /// `self.d_ctx_kv_all` pre-projected by `prepare_ctx_kv_proj_comm`.
    pub fn commit_preprojected_ctx_kv(
        &self,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }
        let rope =
            self.shared
                .rope
                .fill_step(positions_ptr, num_tokens, &self.d_ctx_rope_rows, stream)?;
        self.shared.write_preprojected_ctx_kv_chunk(
            &self.d_ctx_kv_all,
            num_tokens,
            rope,
            slot_mapping_ptr,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::dflash2_allow_qpn8_ctx_gemm;

    #[test]
    fn dflash2_qpn8_ctx_gemm_isolates_prefill_lane_small_chunks() {
        for m in [1, 8, 16, 32, 64, 65, 128] {
            assert!(dflash2_allow_qpn8_ctx_gemm(true, m));
        }
        for m in [1, 8, 9, 16, 32, 64] {
            assert!(
                !dflash2_allow_qpn8_ctx_gemm(false, m),
                "Prefill Lane DFlash2 ctx KV must skip global-BSS QPN8 at m={m}"
            );
        }
        for m in [65, 96, 128] {
            assert!(
                dflash2_allow_qpn8_ctx_gemm(false, m),
                "Prefill Lane DFlash2 ctx KV keeps zero-BSS tiled QPN8 at m={m}"
            );
        }
    }
}
