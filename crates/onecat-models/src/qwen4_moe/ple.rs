// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Qwen4 Layer-1 PLE N-gram table, async DMA, and dilated conv layer (safe Rust).

use std::sync::Arc;
use std::sync::atomic::AtomicI64;

use anyhow::{Context, Result};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc, OnecatHcNormDesc,
    OnecatNgramGateDesc, OnecatStream, PinnedRing, Session,
};
use onecat_weights::{SourceDtype, WeightArena};
use tracing::info;

use onecat_weights::LinearWeight;

use super::linear::{linear_forward_fast, pack_m8_concat};
use super::ple_lock::{lock_table_when_warm, open_shared_table};
use super::ple_prefetch::PleRowDecoder;
use super::shared::Qwen4ExecView;
use super::types::{PleScratch, PleShared, PleTable};
use super::{PlePrefetchYieldGuard, decode_ple_rows_serial, start_ple_prefetch_if_cold};

// ============================================================================
// Exact OCP FP8 E4M3FN -> IEEE FP16 Conversion for Precomputed PLE LUT
// (reuses `onecat_weights` shared FP8/FP16 helpers with exact NaN->0 & +-65504 clamp)
// ============================================================================

fn build_ple_fp8_to_fp16_lut(weight_scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for (b, slot) in lut.iter_mut().enumerate() {
        let raw = onecat_weights::pack_ops::fp8_e4m3_to_f32(b as u8);
        let scaled = if raw.is_nan() {
            0.0f32
        } else {
            (raw * weight_scale).clamp(-65504.0, 65504.0)
        };
        *slot = onecat_weights::f32_to_f16(scaled);
    }
    lut
}

#[allow(clippy::too_many_arguments)]
pub(super) fn init_ple_state(
    sess: &Session,
    arena: &WeightArena,
    num_layers: usize,
    rank: usize,
    hidden_size: i32,
    hyper_dim: i32,
    max_step_tokens: usize,
    total_gdn_slots: usize,
    stream: OnecatStream,
) -> Result<Option<(Arc<PleShared>, PleScratch)>> {
    let mut found_meta = None;
    for li in 0..num_layers.max(2) {
        if let Some(m) = arena.get_opt(&format!("layers.{li}.ple.meta_i64")) {
            found_meta = Some((li, m));
            break;
        }
    }
    let Some((ple_layer_idx, (meta_t, meta_ptr))) = found_meta else {
        return Ok(None);
    };
    anyhow::ensure!(
        matches!(meta_t.shape.as_slice(), [4..=10]) && meta_t.nbytes == meta_t.shape[0] as u64 * 8,
        "invalid PLE metadata size"
    );
    let meta_vals: Vec<i64> = ops_mem::read_device_vec(
        DevicePtr::from_raw(meta_ptr),
        meta_t.shape[0] as usize,
        stream,
    )?;
    anyhow::ensure!(
        meta_vals[0] == ple_layer_idx as i64 && ple_layer_idx < num_layers,
        "invalid PLE layer index"
    );
    let ple_num_rows = usize::try_from(meta_vals[1])?;
    let ple_row_dim = usize::try_from(meta_vals[2])?;
    let eos_token_id = meta_vals[3];
    anyhow::ensure!(
        ple_num_rows > 0 && ple_row_dim.checked_mul(16) == Some(hidden_size as usize),
        "invalid PLE table shape"
    );
    let ggml = meta_vals
        .get(9)
        .map(|&id| {
            SourceDtype::from_ggml_id(u32::try_from(id)?)
                .filter(|dt| dt.is_quantized())
                .context("invalid PLE GGML type")
        })
        .transpose()?;
    let row_bytes = match ggml {
        Some(dtype) => dtype.row_bytes(ple_row_dim)?,
        None => ple_row_dim,
    };

    let (_, mult_ptr) = arena.get(&format!("layers.{ple_layer_idx}.ple.layer_multipliers"))?;
    let (_, offs_ptr) = arena.get(&format!("layers.{ple_layer_idx}.ple.ngram_heads_offsets"))?;
    let (_, vsiz_ptr) = arena.get(&format!(
        "layers.{ple_layer_idx}.ple.ngram_heads_vocab_sizes"
    ))?;
    let (_, ws_ptr) = arena.get(&format!("layers.{ple_layer_idx}.ple.weight_scale"))?;
    let (path_meta, path_ptr) =
        arena.get(&format!("layers.{ple_layer_idx}.ple.table_path_utf8"))?;

    let mult_v: Vec<i64> = ops_mem::read_device_vec(DevicePtr::from_raw(mult_ptr), 3, stream)?;
    let offs_v: Vec<i64> = ops_mem::read_device_vec(DevicePtr::from_raw(offs_ptr), 16, stream)?;
    let vsiz_v: Vec<i64> = ops_mem::read_device_vec(DevicePtr::from_raw(vsiz_ptr), 16, stream)?;
    for (&off, &size) in offs_v.iter().zip(&vsiz_v) {
        anyhow::ensure!(
            off >= 0 && size > 0 && off.checked_add(size).is_some_and(|end| end <= meta_vals[1]),
            "invalid PLE head range"
        );
    }
    let ws_v: Vec<f32> = ops_mem::read_device_vec(DevicePtr::from_raw(ws_ptr), 1, stream)?;
    let path_bytes: Vec<u8> = ops_mem::read_device_vec(
        DevicePtr::from_raw(path_ptr),
        path_meta.shape[0] as usize,
        stream,
    )?;
    let path_str = String::from_utf8(path_bytes)
        .with_context(|| format!("invalid UTF-8 in layers.{ple_layer_idx}.ple.table_path_utf8"))?;
    let table_path = onecat_weights::validate_local_ple_sidecar(
        arena.pack_dir(),
        &path_str,
        ple_num_rows,
        row_bytes,
    )?;
    let expected_bytes = ple_num_rows
        .checked_mul(row_bytes)
        .filter(|&n| n > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid PLE table shape {ple_num_rows}x{ple_row_dim}"))?;
    let mmap = open_shared_table(&table_path).with_context(|| {
        format!(
            "failed to mmap local PLE sidecar '{}'",
            table_path.display()
        )
    })?;
    anyhow::ensure!(
        mmap.len() == expected_bytes,
        "local PLE sidecar '{}' mapped {} bytes, expected {} bytes ({} rows x {} dim)",
        table_path.display(),
        mmap.len(),
        expected_bytes,
        ple_num_rows,
        ple_row_dim
    );
    if rank == 0 {
        start_ple_prefetch_if_cold(&table_path, &mmap);
        lock_table_when_warm(&table_path, &mmap);
    }

    let mut multipliers = [0i64; 3];
    multipliers.copy_from_slice(&mult_v);
    let mut head_offsets = [0i64; 16];
    head_offsets.copy_from_slice(&offs_v);
    let mut head_vocab_sizes = [0i64; 16];
    head_vocab_sizes.copy_from_slice(&vsiz_v);

    let ple_conv_slot_bytes = (hyper_dim as usize) * 9 * 2;
    let conv_state = sess.alloc_zeroed(total_gdn_slots * ple_conv_slot_bytes, stream)?;
    let scratch = PleScratch::alloc(sess, hidden_size, hyper_dim, max_step_tokens, stream)?;

    let key_proj = LinearWeight::resolve(arena, &format!("layers.{ple_layer_idx}.ple.key_proj"))?;
    let value_proj =
        LinearWeight::resolve(arena, &format!("layers.{ple_layer_idx}.ple.value_proj"))?;
    let (_, norm_key) = arena.get(&format!("layers.{ple_layer_idx}.ple.norm_key.weight"))?;
    let (_, norm_query) = arena.get(&format!("layers.{ple_layer_idx}.ple.norm_query.weight"))?;
    let (_, norm_conv) = arena.get(&format!("layers.{ple_layer_idx}.ple.norm_conv.weight"))?;
    let (_, conv_weight) = arena.get(&format!("layers.{ple_layer_idx}.ple.conv1d.weight"))?;

    if rank == 0 {
        info!(
            ple_layer_idx,
            rows = ple_num_rows,
            row_dim = ple_row_dim,
            weight_scale = ws_v[0],
            table = %table_path.display(),
            dtype = ggml.map_or("FP8", SourceDtype::as_str),
            "mapped RAM-resident PLE ngram table (0 VRAM)"
        );
    }

    let (m8_kv_proj, m8_kv_ns) = if let (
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
    ) = (&key_proj, &value_proj)
    {
        if *kk == *vk {
            (
                pack_m8_concat(sess, &[(*kw, *kn), (*vw, *vn)], *kk, stream)?,
                [*kn, *vn],
            )
        } else {
            (None, [0, 0])
        }
    } else {
        (None, [0, 0])
    };

    let ngram_ctx = (0..total_gdn_slots)
        .map(|_| [AtomicI64::new(eos_token_id), AtomicI64::new(eos_token_id)])
        .collect();
    let shared = Arc::new(PleShared {
        layer_idx: ple_layer_idx,
        key_proj,
        value_proj,
        m8_kv_proj,
        m8_kv_ns,
        norm_key: DevicePtr::from_raw(norm_key),
        norm_query: DevicePtr::from_raw(norm_query),
        norm_conv: DevicePtr::from_raw(norm_conv),
        conv_weight: DevicePtr::from_raw(conv_weight),
        conv_state,
        conv_slot_bytes: ple_conv_slot_bytes,
        table: PleTable {
            mmap,
            num_rows: ple_num_rows,
            row_dim: ple_row_dim,
            eos_token_id,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            decoder: PleRowDecoder {
                row_bytes,
                ggml,
                fp8_lut: build_ple_fp8_to_fp16_lut(ws_v[0]),
            },
        },
        ngram_ctx,
    });
    Ok(Some((shared, scratch)))
}

impl PleTable {
    #[inline(always)]
    pub(super) fn compute_token_row_offs(
        &self,
        current: i64,
        prev1: i64,
        prev2: i64,
        out_offs: &mut [usize],
    ) {
        let eos = self.eos_token_id;
        let p2 = if prev1 == eos { eos } else { prev2 };
        let mixed2 =
            current.wrapping_mul(self.multipliers[0]) ^ prev1.wrapping_mul(self.multipliers[1]);
        let mixed3 = mixed2 ^ p2.wrapping_mul(self.multipliers[2]);
        let max_rows = self.num_rows;
        for (h, offset) in out_offs.iter_mut().take(16).enumerate() {
            let mixed = if h < 8 { mixed2 } else { mixed3 };
            let idx = if self.decoder.ggml.is_some() {
                (mixed as u64 % self.head_vocab_sizes[h] as u64) as i64
            } else {
                mixed.rem_euclid(self.head_vocab_sizes[h])
            };
            let row = (idx + self.head_offsets[h]) as usize;
            *offset = row.min(max_rows - 1) * self.decoder.row_bytes;
        }
    }

    #[inline]
    fn fill_token_embedding_into(
        &self,
        dst: &mut [u16],
        current: i64,
        prev1: i64,
        prev2: i64,
    ) -> Result<()> {
        let mut row_offs = [0usize; 16];
        self.compute_token_row_offs(current, prev1, prev2, &mut row_offs);
        decode_ple_rows_serial(
            self.mmap.as_slice(),
            &row_offs,
            self.row_dim,
            &self.decoder,
            dst,
        )
    }
}

impl PleScratch {
    #[inline]
    pub(super) fn submit_ple_h2d(
        &self,
        ring: &PinnedRing,
        slot_idx: u32,
        nbytes: usize,
        wait_compute_stream: Option<OnecatStream>,
        h2d_stream: OnecatStream,
        overlap_layer0: bool,
    ) -> Result<()> {
        if let Some(comp_stream) = wait_compute_stream
            && comp_stream != h2d_stream
        {
            // Wait on `d_emb_safe` (recorded right after Layer 1 consumes `self.d_emb`
            // in `run_ple_layer`) so back-to-back multi-chunk prefills overlap next-chunk
            // PLE H2D across Layers 2..39 without overwriting live Layer-1 inputs.
            ops_mem::stream_wait_event(h2d_stream, &self.d_emb_safe)?;
        }
        ops_mem::pinned_ring_submit_h2d(
            ring,
            slot_idx,
            DeviceMutPtr::from_buf(&self.d_emb),
            nbytes,
            h2d_stream,
        )?;
        if overlap_layer0 {
            self.h2d_done.record(h2d_stream)?;
            self.pending_async_wait.set(true);
        } else {
            self.pending_async_wait.set(false);
        }
        Ok(())
    }
}

impl PleShared {
    /// Split-Verify zero-bubble PLE preparation: hides yield-guard entry, `pinned_ring.acquire`,
    /// anchor (`j == 0`) tokens, and padded bucket rows inside `MTP_DRAFT_GRAPH` BEFORE
    /// `wait_for_draft_ids()` syncs `copy_stream`, leaving only `actual_b * k` drafted tokens
    /// on the Layer-0 overlap critical path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_split_verify_embeddings<'a, F>(
        &self,
        scratch: &mut PleScratch,
        anchor_tokens: &[i32],
        state_slots: &[i32],
        out_state_slots: &[i32],
        actual_b: usize,
        eff_b: usize,
        k: usize,
        h2d_stream: OnecatStream,
        wait_for_draft_ids: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<&'a [i32]>,
    {
        let k1 = k + 1;
        let total = eff_b * k1;
        let row_dim = self.table.row_dim;
        let emb_dim = 16 * row_dim;
        let eos = self.table.eos_token_id;
        let slot_idx = {
            let _ple_yield = PlePrefetchYieldGuard::enter();
            let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u16>(
                &mut scratch.pinned_ring,
                total * emb_dim,
            )?;
            let draft_tokens = actual_b * k;
            if actual_b <= 64 && draft_tokens <= 512 {
                let mut anchor_ctx = [[eos, eos]; 64];
                for s in 0..actual_b {
                    let ctx = self.ctx_at(state_slots[s]);
                    let cur = anchor_tokens[s] as i64;
                    let tok = s * k1;
                    self.table.fill_token_embedding_into(
                        &mut h_buf[tok * emb_dim..(tok + 1) * emb_dim],
                        cur,
                        ctx[1],
                        ctx[0],
                    )?;
                    anchor_ctx[s] = [ctx[1], cur];
                }
                for (s, &ctx) in anchor_ctx.iter().enumerate().take(actual_b) {
                    self.set_ctx(out_state_slots[s * k1], ctx);
                }
                for (s, &slot) in state_slots.iter().enumerate().take(eff_b).skip(actual_b) {
                    let mut ctx = self.ctx_at(slot);
                    for j in 0..k1 {
                        let tok = s * k1 + j;
                        self.table.fill_token_embedding_into(
                            &mut h_buf[tok * emb_dim..(tok + 1) * emb_dim],
                            0,
                            ctx[1],
                            ctx[0],
                        )?;
                        ctx = [ctx[1], 0];
                        self.set_ctx(out_state_slots[tok], ctx);
                    }
                }

                let draft_ids = wait_for_draft_ids()?;
                for (s, &init_ctx) in anchor_ctx.iter().enumerate().take(actual_b) {
                    let mut ctx = init_ctx;
                    for j in 0..k {
                        let cur = draft_ids[s * k + j] as i64;
                        let base = (s * k + j) * 16;
                        self.table.compute_token_row_offs(
                            cur,
                            ctx[1],
                            ctx[0],
                            &mut scratch.row_offs[base..base + 16],
                        );
                        ctx = [ctx[1], cur];
                        self.set_ctx(out_state_slots[s * k1 + 1 + j], ctx);
                    }
                }

                for s in 0..actual_b {
                    // Each sequence starts with an anchor already decoded above.
                    decode_ple_rows_serial(
                        self.table.mmap.as_slice(),
                        &scratch.row_offs[s * k * 16..(s + 1) * k * 16],
                        row_dim,
                        &self.table.decoder,
                        &mut h_buf[(s * k1 + 1) * emb_dim..(s + 1) * k1 * emb_dim],
                    )?;
                }
            } else {
                let draft_ids = wait_for_draft_ids()?;
                for s in 0..eff_b {
                    let mut ctx = self.ctx_at(state_slots[s]);
                    for j in 0..k1 {
                        let tok = s * k1 + j;
                        let cur = if s >= actual_b {
                            0i64
                        } else if j == 0 {
                            anchor_tokens[s] as i64
                        } else {
                            draft_ids[s * k + (j - 1)] as i64
                        };
                        self.table.fill_token_embedding_into(
                            &mut h_buf[tok * emb_dim..(tok + 1) * emb_dim],
                            cur,
                            ctx[1],
                            ctx[0],
                        )?;
                        ctx = [ctx[1], cur];
                        self.set_ctx(out_state_slots[tok], ctx);
                    }
                }
            }
            slot_idx
        };

        scratch.submit_ple_h2d(
            &scratch.pinned_ring,
            slot_idx,
            total * emb_dim * 2,
            None,
            h2d_stream,
            true,
        )
    }

    pub(super) fn prepare_padded_decode_embeddings(
        &self,
        scratch: &mut PleScratch,
        token_ids: &[i32],
        state_slots: &[i32],
        actual_b: usize,
        bucket_size: usize,
        h2d_stream: OnecatStream,
    ) -> Result<()> {
        let emb_dim = 16 * self.table.row_dim;
        let slot_idx = {
            let _ple_yield = PlePrefetchYieldGuard::enter();
            let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u16>(
                &mut scratch.pinned_ring,
                bucket_size * emb_dim,
            )?;
            for i in 0..actual_b {
                let slot = state_slots[i];
                let cur = token_ids[i] as i64;
                let ctx = self.ctx_at(slot);
                self.table.fill_token_embedding_into(
                    &mut h_buf[i * emb_dim..(i + 1) * emb_dim],
                    cur,
                    ctx[1],
                    ctx[0],
                )?;
                self.set_ctx(slot, [ctx[1], cur]);
            }
            for i in actual_b..bucket_size {
                h_buf[i * emb_dim..(i + 1) * emb_dim].fill(0);
            }
            slot_idx
        };
        scratch.submit_ple_h2d(
            &scratch.pinned_ring,
            slot_idx,
            bucket_size * emb_dim * 2,
            None,
            h2d_stream,
            false,
        )
    }
}

impl Qwen4ExecView<'_> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_ple_layer(
        &self,
        sess: &Session,
        ple: &PleShared,
        ple_scratch: &PleScratch,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        state_slots_ptr: DevicePtr,
        out_state_slots: DevicePtr,
        query_start_loc_ptr: DevicePtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        // Wait for overlapped async PCIe DMA of PLE embeddings before Layer 1.
        let was_async = ple_scratch.pending_async_wait.replace(false);
        if was_async {
            ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
        }
        // Fused key + value projection (1 INT8 QPN8 launch at 1 <= M <= 32, cuBLAS for M > 32)
        let mut kv_fused = false;
        if self.allow_m8_decode_proj(max_q_len)
            && num_tokens <= 32
            && let Some(ref pw) = ple.m8_kv_proj
        {
            let outs_arr = [
                DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                self.hidden(),
            ];
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: self.ple_emb(ple_scratch).as_ptr(),
                    codes: pw.codes.as_ptr(),
                    scales_f16: pw.scales_f16.as_ptr(),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                    n_list: ple.m8_kv_ns.as_ptr(),
                    num_outs: ple.m8_kv_ns.len() as i32,
                    m: num_tokens,
                    k: pw.k,
                    alpha: 1.0,
                    ..Default::default()
                },
                stream,
            )?;
            kv_fused = true;
        }
        if !kv_fused
            && num_tokens <= 8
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
            ) = (&ple.key_proj, &ple.value_proj)
            && *kk == *vk
            && (*kk % 64) == 0
            && (*kn % 16) == 0
            && (*vn % 16) == 0
        {
            let ws_arr = [*kw, *vw];
            let outs_arr = [
                DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                self.hidden(),
            ];
            let ns_arr = [*kn, *vn];
            ops_linear::gemm_fp16_multi5_sm70(
                &OnecatGemmFp16MultiDesc {
                    a: self.ple_emb(ple_scratch).as_ptr(),
                    weights: DevicePtr::slice_as_raw_ptrs(&ws_arr),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                    n_list: ns_arr.as_ptr(),
                    num_outs: ns_arr.len() as i32,
                    m: num_tokens,
                    k: *kk,
                    ..Default::default()
                },
                stream,
            )?;
            kv_fused = true;
        }
        if !kv_fused {
            linear_forward_fast(
                &ple.key_proj,
                sess,
                self.ple_emb(ple_scratch).as_const(),
                DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            linear_forward_fast(
                &ple.value_proj,
                sess,
                self.ple_emb(ple_scratch).as_const(),
                self.hidden(),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        // The second part of a split pass reads `d_emb` after the first one has released it, so it
        // releases it again.
        if was_async || self.window.is_later_part() {
            // Layer 1's key/value projections are the sole consumer of `d_emb`;
            // release it now so next-chunk PLE H2D overlaps Layers 2..39.
            ple_scratch.d_emb_safe.record(stream)?;
        }
        // Fused norm_key + norm_query + ple_gate_mul + norm_conv (1 pass, H=2048 HC=4)
        if self.shared.hidden_size == 2048 && self.shared.hc_count == 4 {
            ops_hc::ngram_embed_gate_norm_fp16(
                &OnecatNgramGateDesc {
                    key: self.scratch.d_hc_gate_logits.as_ptr(),
                    query: self.hyper().as_ptr(),
                    value: self.hidden().as_ptr(),
                    norm_key_w: ple.norm_key.as_ptr(),
                    norm_query_w: ple.norm_query.as_ptr(),
                    norm_conv_w: ple.norm_conv.as_ptr(),
                    out_gated: ple_scratch.d_gated_val.as_mut_ptr(),
                    out_normalized: self.hc_normed().as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            ops_hc::hc_rms_norm_fp16(
                &OnecatHcNormDesc {
                    x: self.scratch.d_hc_gate_logits.as_ptr(),
                    weight: ple.norm_key.as_ptr(),
                    output: self.scratch.d_hc_gate_logits.as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    per_branch_weight: true,
                    ..Default::default()
                },
                stream,
            )?;
            ops_hc::hc_rms_norm_fp16(
                &OnecatHcNormDesc {
                    x: self.hyper().as_ptr(),
                    weight: ple.norm_query.as_ptr(),
                    output: self.hc_normed().as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    per_branch_weight: true,
                    ..Default::default()
                },
                stream,
            )?;
            ops_hc::ngram_embed_gate_mul_fp16(
                &OnecatNgramGateDesc {
                    key: self.scratch.d_hc_gate_logits.as_ptr(),
                    query: self.hc_normed().as_ptr(),
                    value: self.hidden().as_ptr(),
                    out_gated: ple_scratch.d_gated_val.as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    ..Default::default()
                },
                stream,
            )?;
            ops_hc::hc_rms_norm_fp16(
                &OnecatHcNormDesc {
                    x: ple_scratch.d_gated_val.as_ptr(),
                    weight: ple.norm_conv.as_ptr(),
                    output: self.hc_normed().as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    per_branch_weight: true,
                    ..Default::default()
                },
                stream,
            )?;
        }
        self.ple_dilated_conv(
            ple,
            &ple_scratch.d_gated_val,
            num_seqs,
            num_tokens,
            [state_slots_ptr, out_state_slots, query_start_loc_ptr],
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::{decode_ple_rows_parallel, decode_ple_rows_serial};
    use super::*;

    #[test]
    fn cold_parallel_ple_decode_matches_serial_and_direct_bit_for_bit() {
        let (num_rows, row_dim, eos, n) = (512usize, 128usize, 151_645i64, 2071usize);
        let bytes: Vec<u8> = (0..512 * 128).map(|i| (i % 251) as u8).collect();
        let name = format!("onecat_ple_par_{}.bin", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, &bytes).unwrap();
        let mmap = Arc::new(ops_mem::MmapReadOnly::open_random(&path).unwrap());
        let _ = std::fs::remove_file(&path);
        let table = PleTable {
            mmap,
            num_rows,
            row_dim,
            eos_token_id: eos,
            multipliers: [1_000_003, 1_000_033, 1_000_037],
            head_offsets: std::array::from_fn(|h| (h as i64) * 32),
            head_vocab_sizes: [32i64; 16],
            decoder: PleRowDecoder {
                row_bytes: row_dim,
                ggml: None,
                fp8_lut: build_ple_fp8_to_fp16_lut(0.5),
            },
        };
        let (emb_dim, qsl) = (16 * row_dim, [0usize, 36, 548, n]);
        let (mut row_offs, mut direct) = (vec![0usize; n * 16], vec![0u16; n * emb_dim]);
        for win in qsl.windows(2) {
            let mut ctx = [eos, eos];
            for tok in win[0]..win[1] {
                let is_eos = tok.is_multiple_of(101);
                let cur = if is_eos { eos } else { tok as i64 + 7 };
                let out = &mut row_offs[tok * 16..(tok + 1) * 16];
                table.compute_token_row_offs(cur, ctx[1], ctx[0], out);
                let dst = &mut direct[tok * emb_dim..(tok + 1) * emb_dim];
                table
                    .fill_token_embedding_into(dst, cur, ctx[1], ctx[0])
                    .unwrap();
                ctx = [ctx[1], cur];
            }
        }
        let (mut serial, mut par) = (vec![0u16; n * emb_dim], vec![0u16; n * emb_dim]);
        let raw = table.mmap.as_slice();
        decode_ple_rows_serial(raw, &row_offs, row_dim, &table.decoder, &mut serial).unwrap();
        decode_ple_rows_parallel(raw, &row_offs, row_dim, &table.decoder, &mut par).unwrap();
        assert!(par.iter().any(|&v| v != 0));
        assert_eq!(par, serial);
        assert_eq!(par, direct);
    }
}
