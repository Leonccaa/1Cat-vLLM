// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Reusable Low-Rank Bilinear Speculative Candidate Path Selector
// (`blocks/spec_selector`, safe Rust, zero `unsafe`, CUDA-Graph-capturable).
//
// Shared across `qwen4_moe` (Flash-Next / Qwen4-35B DFlash2) and `blocks/dflash2`
// (`Qwen3.8-27B-DFlash2`). Loads the `dflash2.candidate_selector.*` weights
// directly from existing `.1cw` packs with zero repacking. A pack that carries none of them has no
// selector (`None`, logged once); a pack that carries some of them or ill-fitting ones is an error.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmInt8Qpn8Desc,
    OnecatLmHeadQpnDesc, OnecatLocalTopkDesc, OnecatSpecSelectorDesc, OnecatStream, Session,
};
use onecat_weights::WeightArena;
use tracing::info;

use onecat_weights::LinearWeight;

use super::draft_tree::DraftTree;
use super::{PackedM8Weight, UnifiedLmHead, require_comm};

/// Canonical DFlash2 candidate selector lattice width (`selector_top_k`).
pub const DEFAULT_SELECTOR_TOP_K: usize = 16;

const HIDDEN_PROJECTION: &str = "dflash2.candidate_selector.hidden_projection.weight";
const PREDECESSOR_CODEBOOK: &str = "dflash2.candidate_selector.predecessor_codebook";
const SUCCESSOR_CODEBOOK: &str = "dflash2.candidate_selector.successor_codebook";

/// What the selector tensors of a pack and the run say about the selector: the shapes it works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectorLayout {
    pub rank_dim: i32,
    pub top_k: i32,
    pub rows_per_rank: i32,
    pub sharded: bool,
    pub vocab_start: i32,
}

impl SelectorLayout {
    /// The layout of the selector whose tensor shapes `shape_of` returns by name; `Ok(None)` when
    /// the pack holds none of the three tensors. A pack with only some of them, or with shapes that
    /// do not fit the model (`vocab_size`, `hidden_size`) or the run (`tp_size`, `top_k`), is an
    /// error: the drafts would silently be the plain argmax of each mask row.
    pub fn resolve(
        shape_of: impl Fn(&str) -> Option<Vec<i64>>,
        rank: usize,
        tp_size: usize,
        vocab_size: i32,
        hidden_size: i32,
        top_k: usize,
    ) -> Result<Option<Self>> {
        let names = [HIDDEN_PROJECTION, PREDECESSOR_CODEBOOK, SUCCESSOR_CODEBOOK];
        let shapes: Vec<Option<Vec<i64>>> = names.iter().map(|name| shape_of(name)).collect();
        if shapes.iter().all(Option::is_none) {
            return Ok(None);
        }
        let [Some(hp), Some(pred), Some(succ)] = &shapes[..] else {
            bail!("DFlash2 candidate selector: the pack holds only some of {names:?}");
        };
        if hp.len() != 2 || pred.len() != 2 || succ != pred {
            bail!(
                "DFlash2 candidate selector: shapes hidden_projection {hp:?}, predecessor {pred:?}, successor {succ:?}"
            );
        }
        let rank_dim = hp[0] as i32;
        let rows_per_rank = pred[0] as i32;
        if hp[1] as i32 != hidden_size
            || rank_dim <= 0
            || rank_dim % 8 != 0
            || pred[1] as i32 != rank_dim
            || rows_per_rank <= 0
            || (rows_per_rank as i64) * (tp_size as i64) < i64::from(vocab_size)
        {
            bail!(
                "DFlash2 candidate selector: hidden_projection {hp:?} and codebooks {pred:?} do not fit hidden size {hidden_size}, vocabulary {vocab_size} over TP{tp_size}"
            );
        }
        let top_k_usize = top_k.clamp(1, 32);
        if tp_size * top_k_usize > 256 || vocab_size < top_k_usize as i32 {
            bail!(
                "DFlash2 candidate selector: top-{top_k_usize} over TP{tp_size} and {vocab_size} tokens is not supported"
            );
        }
        let sharded = tp_size > 1 && rows_per_rank < vocab_size;
        Ok(Some(Self {
            rank_dim,
            top_k: top_k_usize as i32,
            rows_per_rank,
            sharded,
            vocab_start: if sharded {
                (rank as i32) * rows_per_rank
            } else {
                0
            },
        }))
    }
}

/// Bytes of the selector's device buffers for a batch of `max_batch` sequences of `max_steps`
/// drafts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectorBufferBytes {
    pub local_vals: usize,
    pub local_ids: usize,
    pub packed_local: usize,
    pub packed_gather: usize,
    pub global_vals: usize,
    pub global_ids: usize,
    pub hidden_proj: usize,
    pub lookup: usize,
    pub scores: usize,
}

impl SelectorBufferBytes {
    pub fn new(
        max_batch: usize,
        max_steps: usize,
        top_k: usize,
        rank_dim: usize,
        tp_size: usize,
        sharded: bool,
    ) -> Self {
        let max_b = max_batch.max(1);
        let max_k = max_steps.max(1);
        let rows = max_b * max_k;
        let (packed_local, packed_gather, global_vals, global_ids) = if tp_size > 1 {
            (
                rows * top_k * 8,
                tp_size * rows * top_k * 8,
                rows * top_k * 4,
                rows * top_k * 4,
            )
        } else {
            (0, 0, 0, 0)
        };
        let rows_per_b_max = max_k * top_k + 1 + max_k.saturating_sub(1) * top_k;
        Self {
            local_vals: rows * top_k * 4,
            local_ids: rows * top_k * 4,
            packed_local,
            packed_gather,
            global_vals,
            global_ids,
            hidden_proj: rows * rank_dim * 2,
            lookup: if sharded {
                max_b * rows_per_b_max * rank_dim * 2
            } else {
                0
            },
            scores: rows * top_k * top_k * 4,
        }
    }

    pub fn total(&self) -> usize {
        self.local_vals
            + self.local_ids
            + self.packed_local
            + self.packed_gather
            + self.global_vals
            + self.global_ids
            + self.hidden_proj
            + self.lookup
            + self.scores
    }
}

/// Pre-allocated GPU state for DFlash2 low-rank bilinear candidate path selection:
///   `Score[b, l, p, c] = U[b, l, c] + <P(pred[b, l, p]) * (W_h h[b, l]), S(cand[b, l, c])>`.
pub struct SpecCandidateSelector {
    pub rank_dim: i32,
    pub top_k: i32,
    pub vocab_size: i32,
    pub vocab_start: i32,
    pub rows_per_rank: i32,
    pub sharded: bool,
    pub tp_size: usize,
    pub max_batch: usize,
    pub max_steps: usize,
    /// Factor of the head's scores that the learnt transitions know nothing of (`follow_head_scale`).
    head_scale: f32,

    hidden_proj: LinearWeight,
    m8_hidden_proj: Option<PackedM8Weight>,
    pred_table: DevicePtr,
    succ_table: DevicePtr,

    d_local_vals: DeviceBuffer,
    d_local_ids: DeviceBuffer,
    d_packed_local: DeviceBuffer,
    d_packed_gather: DeviceBuffer,
    d_global_vals: DeviceBuffer,
    d_global_ids: DeviceBuffer,
    d_hidden_proj: DeviceBuffer,
    d_lookup: DeviceBuffer,
    d_scores: DeviceBuffer,
}

impl SpecCandidateSelector {
    /// Loads `dflash2.candidate_selector.{hidden_projection,predecessor_codebook,
    /// successor_codebook}` from `arena`. Returns `Ok(None)` (and logs it once) when the pack holds
    /// none of them: its drafts are then the argmax of each mask row. Whether the model's
    /// draft head can serve the selector is not asked here: any pack that carries the tensors
    /// gets the selector, for every model.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        sess: &Session,
        arena: &WeightArena,
        rank: usize,
        tp_size: usize,
        vocab_size: i32,
        hidden_size: i32,
        max_batch: usize,
        max_steps: usize,
        top_k: usize,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let Some(layout) = SelectorLayout::resolve(
            |name| arena.get_opt(name).map(|(meta, _)| meta.shape.clone()),
            rank,
            tp_size,
            vocab_size,
            hidden_size,
            top_k,
        )?
        else {
            if rank == 0 {
                info!(
                    "the pack carries no DFlash2 candidate selector: each draft is the argmax of its own mask row"
                );
            }
            return Ok(None);
        };
        let SelectorLayout {
            rank_dim,
            top_k: top_k_i32,
            rows_per_rank,
            sharded,
            vocab_start,
        } = layout;
        let (_, pred_ptr) = arena.get(PREDECESSOR_CODEBOOK)?;
        let (_, succ_ptr) = arena.get(SUCCESSOR_CODEBOOK)?;
        let hidden_proj =
            LinearWeight::resolve(arena, "dflash2.candidate_selector.hidden_projection")?;
        let m8_hidden_proj = super::dflash2::weights::pack_m8_single(sess, &hidden_proj, stream)?;
        let top_k_usize = top_k_i32 as usize;

        let max_b = max_batch.max(1);
        let max_k = max_steps.max(1);
        let bytes = SelectorBufferBytes::new(
            max_b,
            max_k,
            top_k_usize,
            rank_dim as usize,
            tp_size,
            sharded,
        );
        let d_local_vals = sess.alloc_zeroed(bytes.local_vals, stream)?;
        let d_local_ids = sess.alloc_zeroed(bytes.local_ids, stream)?;
        let (d_packed_local, d_packed_gather, d_global_vals, d_global_ids) = if tp_size > 1 {
            (
                sess.alloc_zeroed(bytes.packed_local, stream)?,
                sess.alloc_zeroed(bytes.packed_gather, stream)?,
                sess.alloc_zeroed(bytes.global_vals, stream)?,
                sess.alloc_zeroed(bytes.global_ids, stream)?,
            )
        } else {
            (
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
            )
        };
        let d_hidden_proj = sess.alloc_buffer(bytes.hidden_proj)?;
        let d_lookup = sess.alloc_buffer(bytes.lookup)?;
        let d_scores = sess.alloc_buffer(bytes.scores)?;

        if rank == 0 {
            info!(
                selector_rank = rank_dim,
                selector_top_k = top_k_i32,
                rows_per_rank,
                sharded,
                "enabled DFlash2 low-rank bilinear CandidateSelector (full-vocab top-K)"
            );
        }

        Ok(Some(Self {
            rank_dim,
            top_k: top_k_i32,
            vocab_size,
            vocab_start,
            rows_per_rank,
            sharded,
            tp_size,
            max_batch: max_b,
            max_steps: max_k,
            head_scale: 1.0,
            hidden_proj,
            m8_hidden_proj,
            pred_table: DevicePtr::from_raw(pred_ptr),
            succ_table: DevicePtr::from_raw(succ_ptr),
            d_local_vals,
            d_local_ids,
            d_packed_local,
            d_packed_gather,
            d_global_vals,
            d_global_ids,
            d_hidden_proj,
            d_lookup,
            d_scores,
        }))
    }

    /// The transitions were trained beside a head without the model's own factor on its scores
    /// (`output_multiplier`). A head that carries that factor gives smaller scores, so the
    /// transitions take it too: what is added up is then `scale` times what was trained, and the
    /// best path is the same.
    pub fn follow_head_scale(&mut self, scale: f32) {
        self.head_scale = scale;
    }

    /// Runs full-vocabulary Top-K unary projection + TP merge + low-rank bilinear
    /// `CandidateSelector` edge scoring + greedy sequential path walk into `out_draft_ids`, and the
    /// likeliest places of all paths into `tree`.
    /// 100% CUDA-Graph-capturable (zero host sync, zero dynamic allocation).
    #[allow(clippy::too_many_arguments)]
    pub fn select_greedy(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_head: &UnifiedLmHead,
        mask_hidden: DevicePtr,
        anchor_ids: DevicePtr,
        anchor_stride: i32,
        eff_b: usize,
        active_k: usize,
        out_draft_ids: DeviceMutPtr,
        tree: Option<&DraftTree>,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if eff_b == 0 || active_k == 0 {
            return Ok(());
        }
        if eff_b > self.max_batch || active_k > self.max_steps {
            bail!(
                "SpecCandidateSelector batch/steps ({eff_b}x{active_k}) exceed capacity ({}x{})",
                self.max_batch,
                self.max_steps
            );
        }
        let total_rows = eff_b * active_k;
        let top_k = self.top_k as usize;
        let h_bytes = (lm_head.hidden_size as usize) * 2;
        if !lm_head.vocab_owned() {
            bail!("SpecCandidateSelector requires vocab-owned (sharded or TP1) LM head");
        }
        let use_qpn4_topk = lm_head.qpn4_draft().is_some()
            && lm_head.weight.as_fp16_ptr().is_some()
            && lm_head.hidden_size >= 1024
            && (lm_head.hidden_size % 128) == 0
            && (lm_head.vocab_local % 32) == 0
            && lm_head.vocab_local >= 10_240;
        let use_qpn8_topk = !use_qpn4_topk
            && lm_head.qpn8_target().is_some()
            && (lm_head.vocab_local % 32) == 0
            && (lm_head.hidden_size % 128) == 0
            && lm_head.vocab_local >= self.top_k;

        // 1. Local full-vocabulary Top-K unary logits (FP16-exact via QPN4/QPN8 Stage-2 certify).
        if use_qpn4_topk
            && let (Some(pw4), Some(fp16_ptr)) =
                (lm_head.qpn4_draft(), lm_head.weight.as_fp16_ptr())
        {
            let mut row_off = 0usize;
            while row_off < total_rows {
                let chunk = (total_rows - row_off).min(64);
                ops_lm_head::lm_head_int4_qpn4_topk_sm70(
                    &OnecatLmHeadQpnDesc {
                        input: mask_hidden.byte_add(row_off * h_bytes).as_ptr(),
                        codes: pw4.codes.as_ptr(),
                        scales_f16: pw4.scales_f16.as_ptr(),
                        fp16_weight: fp16_ptr.as_ptr(),
                        out_vals: DeviceMutPtr::from_buf_offset(
                            &self.d_local_vals,
                            row_off * top_k * 4,
                        )
                        .as_typed_mut_ptr::<f32>(),
                        out_ids: DeviceMutPtr::from_buf_offset(
                            &self.d_local_ids,
                            row_off * top_k * 4,
                        )
                        .as_typed_mut_ptr::<i32>(),
                        m: chunk as i32,
                        n: lm_head.vocab_local,
                        k: lm_head.hidden_size,
                        vocab_offset: lm_head.vocab_offset,
                        unpadded_vocab_size: lm_head.unpadded_vocab_size,
                        ..Default::default()
                    },
                    self.top_k,
                    stream,
                )?;
                row_off += chunk;
            }
        } else if use_qpn8_topk && let Some(pw8) = lm_head.qpn8_target() {
            let fp16_w = lm_head
                .weight
                .as_fp16_ptr()
                .map_or(ptr::null(), |p| p.as_ptr());
            let mut row_off = 0usize;
            while row_off < total_rows {
                let chunk = (total_rows - row_off).min(64);
                ops_lm_head::lm_head_int8_qpn8_topk_sm70(
                    &OnecatLmHeadQpnDesc {
                        input: mask_hidden.byte_add(row_off * h_bytes).as_ptr(),
                        codes: pw8.codes.as_ptr(),
                        scales_f16: pw8.scales_f16.as_ptr(),
                        fp16_weight: fp16_w,
                        out_vals: DeviceMutPtr::from_buf_offset(
                            &self.d_local_vals,
                            row_off * top_k * 4,
                        )
                        .as_typed_mut_ptr::<f32>(),
                        out_ids: DeviceMutPtr::from_buf_offset(
                            &self.d_local_ids,
                            row_off * top_k * 4,
                        )
                        .as_typed_mut_ptr::<i32>(),
                        m: chunk as i32,
                        n: lm_head.vocab_local,
                        k: lm_head.hidden_size,
                        vocab_offset: lm_head.vocab_offset,
                        unpadded_vocab_size: lm_head.unpadded_vocab_size,
                        ..Default::default()
                    },
                    self.top_k,
                    stream,
                )?;
                row_off += chunk;
            }
        } else {
            let chunk_cap = lm_head.max_logit_rows_cap().max(1);
            let mut row_off = 0usize;
            while row_off < total_rows {
                let chunk = (total_rows - row_off).min(chunk_cap);
                lm_head.project_logits_only(
                    sess,
                    mask_hidden.byte_add(row_off * h_bytes),
                    chunk as i32,
                    ws_ptr,
                    ws_bytes,
                    8,
                    0,
                    stream,
                )?;
                lm_head.mask_padded_tail_fp16(chunk as i32, stream)?;
                let local_vocab = if lm_head.is_sharded() {
                    lm_head.vocab_local
                } else {
                    lm_head.vocab_size
                };
                let vocab_off = if lm_head.is_sharded() {
                    lm_head.vocab_offset
                } else {
                    0
                };
                ops_spec::local_topk_fp16(
                    &OnecatLocalTopkDesc {
                        logits: lm_head.logits_ptr(),
                        temperatures: ptr::null(),
                        probe_token_ids: ptr::null(),
                        out_topk_vals: DeviceMutPtr::from_buf_offset(
                            &self.d_local_vals,
                            row_off * top_k * 4,
                        )
                        .as_typed_mut_ptr::<f32>(),
                        out_topk_ids: DeviceMutPtr::from_buf_offset(
                            &self.d_local_ids,
                            row_off * top_k * 4,
                        )
                        .as_typed_mut_ptr::<i32>(),
                        out_local_lse: ptr::null_mut(),
                        out_probe_vals: ptr::null_mut(),
                        out_packed: ptr::null_mut(),
                        num_rows: chunk as i32,
                        local_vocab_size: local_vocab,
                        vocab_offset: vocab_off,
                        k: self.top_k,
                        rows_per_seq: 1,
                        logits_fp32: false,
                    },
                    stream,
                )?;
                row_off += chunk;
            }
        }

        // 2. TP Top-K AllGather + deterministic merge (1-hop TP4 NVLink P2P-LL when eligible).
        let (cand_vals_ptr, cand_ids_ptr) = if lm_head.is_sharded() && self.tp_size > 1 {
            let pair_count = total_rows * top_k;
            let p2p_ll = lm_head.ensure_p2p_ll_ready(comm, false)?;
            if self.tp_size == 4
                && (1..=32).contains(&self.top_k)
                && pair_count <= 512
                && let Some(handle) = p2p_ll
            {
                ops_comm::p2p_ll_topk_merge(
                    handle,
                    &ops_comm::P2pLlTopkMergeArgs {
                        local_vals: DevicePtr::from_buf(&self.d_local_vals),
                        local_ids: DevicePtr::from_buf(&self.d_local_ids),
                        out_vals: DeviceMutPtr::from_buf(&self.d_global_vals),
                        out_ids: DeviceMutPtr::from_buf(&self.d_global_ids),
                        num_rows: total_rows as i32,
                        top_k: self.top_k,
                    },
                    stream,
                )?;
            } else {
                let comm_ref = require_comm(comm, "SpecCandidateSelector top-K all_gather")?;
                ops_spec::spec_topk_pack_pairs_u64(
                    DevicePtr::from_buf(&self.d_local_vals),
                    DevicePtr::from_buf(&self.d_local_ids),
                    DeviceMutPtr::from_buf(&self.d_packed_local),
                    pair_count as i32,
                    stream,
                )?;
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&self.d_packed_local),
                    DeviceMutPtr::from_buf(&self.d_packed_gather),
                    pair_count * 2,
                    OnecatDtype::ONECAT_DTYPE_INT32,
                    stream,
                )?;
                ops_spec::spec_topk_merge_packed_u64(
                    DevicePtr::from_buf(&self.d_packed_gather),
                    DeviceMutPtr::from_buf(&self.d_global_vals),
                    DeviceMutPtr::from_buf(&self.d_global_ids),
                    self.tp_size as i32,
                    total_rows as i32,
                    self.top_k,
                    stream,
                )?;
            }
            (
                DevicePtr::from_buf(&self.d_global_vals),
                DevicePtr::from_buf(&self.d_global_ids),
            )
        } else {
            (
                DevicePtr::from_buf(&self.d_local_vals),
                DevicePtr::from_buf(&self.d_local_ids),
            )
        };

        // 3. Project draft mask hidden states: `[eff_b * active_k, H] -> [eff_b * active_k, rank]`.
        if (9..=40).contains(&total_rows)
            && let Some(ref pw) = self.m8_hidden_proj
        {
            let outs = [DeviceMutPtr::from_buf(&self.d_hidden_proj)];
            let ns = [pw.n];
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: mask_hidden.as_ptr(),
                    codes: pw.codes.as_ptr(),
                    scales_f16: pw.scales_f16.as_ptr(),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs),
                    n_list: ns.as_ptr(),
                    num_outs: 1,
                    ba_weight: ptr::null(),
                    b_out: ptr::null_mut(),
                    a_out: ptr::null_mut(),
                    ba_n: 0,
                    m: total_rows as i32,
                    k: pw.k,
                    alpha: self.head_scale,
                },
                stream,
            )?;
        } else if self.head_scale != 1.0 {
            super::dflash2::weights::linear_forward_fast(
                &self.hidden_proj,
                sess,
                mask_hidden,
                DeviceMutPtr::from_buf(&self.d_hidden_proj),
                total_rows as i32,
                self.head_scale,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        } else {
            self.hidden_proj.forward(
                sess,
                mask_hidden.as_ptr(),
                self.d_hidden_proj.as_mut_ptr(),
                total_rows as i32,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
        }

        // 4. Sharded codebook lookup + single TP AllReduce (when codebooks are vocab-sharded).
        let mut desc = OnecatSpecSelectorDesc {
            hidden_proj: self.d_hidden_proj.as_ptr(),
            unary_logits: cand_vals_ptr.as_typed_ptr::<f32>(),
            lookup_reduced: ptr::null(),
            pred_table: self.pred_table.as_ptr(),
            succ_table: self.succ_table.as_ptr(),
            candidate_ids: cand_ids_ptr.as_typed_ptr::<i32>(),
            anchor_ids: anchor_ids.as_typed_ptr::<i32>(),
            out_lookup: self.d_lookup.as_mut_ptr(),
            out_scores: DeviceMutPtr::from_buf(&self.d_scores).as_typed_mut_ptr::<f32>(),
            out_draft_ids: out_draft_ids.as_typed_mut_ptr::<i32>(),
            batch_size: eff_b as i32,
            steps: active_k as i32,
            top_k: self.top_k,
            rank_dim: self.rank_dim,
            vocab_size: self.vocab_size,
            vocab_start: self.vocab_start,
            rows_per_rank: self.rows_per_rank,
            anchor_stride,
        };
        if self.sharded {
            let comm_ref = require_comm(comm, "SpecCandidateSelector codebook all_reduce")?;
            ops_spec::spec_selector_lookup_sharded(&desc, stream)?;
            let rows_per_b = active_k * top_k + 1 + active_k.saturating_sub(1) * top_k;
            let elem_count = eff_b * rows_per_b * (self.rank_dim as usize);
            ops_comm::all_reduce(
                comm_ref,
                DevicePtr::from_buf(&self.d_lookup),
                DeviceMutPtr::from_buf(&self.d_lookup),
                elem_count,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            desc.lookup_reduced = self.d_lookup.as_ptr();
        }

        // 5. Score bilinear transition lattice & run greedy path walk into `out_draft_ids`.
        ops_spec::spec_selector_score_and_walk_greedy(&desc, stream)?;
        match tree.filter(|t| t.grows(eff_b, active_k)) {
            Some(tree) => tree.grow(
                comm,
                DevicePtr::from_buf(&self.d_scores),
                cand_ids_ptr,
                (eff_b, active_k),
                self.top_k,
                self.head_scale,
                stream,
            ),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    const VOCAB: i32 = 154_880;
    const HIDDEN: i32 = 4096;

    /// The selector tensors of a drafter pack with a 154 880-token vocabulary and hidden size 4096.
    fn pack_shapes() -> HashMap<&'static str, Vec<i64>> {
        HashMap::from([
            (HIDDEN_PROJECTION, vec![256, 4096]),
            (PREDECESSOR_CODEBOOK, vec![154_880, 256]),
            (SUCCESSOR_CODEBOOK, vec![154_880, 256]),
        ])
    }

    fn resolve(
        shapes: &HashMap<&'static str, Vec<i64>>,
        rank: usize,
        tp_size: usize,
    ) -> Result<Option<SelectorLayout>> {
        SelectorLayout::resolve(
            |name| shapes.get(name).cloned(),
            rank,
            tp_size,
            VOCAB,
            HIDDEN,
            DEFAULT_SELECTOR_TOP_K,
        )
    }

    #[test]
    fn a_pack_with_the_selector_tensors_has_a_selector() {
        let layout = resolve(&pack_shapes(), 0, 1).unwrap().unwrap();
        assert_eq!(
            layout,
            SelectorLayout {
                rank_dim: 256,
                top_k: 16,
                rows_per_rank: VOCAB,
                sharded: false,
                vocab_start: 0,
            }
        );
    }

    #[test]
    fn a_pack_without_the_selector_tensors_has_none() {
        assert_eq!(resolve(&HashMap::new(), 0, 1).unwrap(), None);
    }

    #[test]
    fn a_pack_with_some_of_the_selector_tensors_is_an_error() {
        for dropped in [HIDDEN_PROJECTION, PREDECESSOR_CODEBOOK, SUCCESSOR_CODEBOOK] {
            let mut shapes = pack_shapes();
            shapes.remove(dropped);
            let err = resolve(&shapes, 0, 1).unwrap_err().to_string();
            assert!(err.contains("only some"), "{dropped}: {err}");
        }
    }

    #[test]
    fn selector_tensors_that_do_not_fit_the_model_are_an_error() {
        let mut shapes = pack_shapes();
        shapes.insert(HIDDEN_PROJECTION, vec![256, 2048]);
        assert!(resolve(&shapes, 0, 1).is_err(), "other hidden size");
        let mut shapes = pack_shapes();
        shapes.insert(PREDECESSOR_CODEBOOK, vec![100_000, 256]);
        shapes.insert(SUCCESSOR_CODEBOOK, vec![100_000, 256]);
        assert!(resolve(&shapes, 0, 1).is_err(), "codebooks miss tokens");
        let mut shapes = pack_shapes();
        shapes.insert(SUCCESSOR_CODEBOOK, vec![154_880, 128]);
        assert!(resolve(&shapes, 0, 1).is_err(), "codebooks of two ranks");
    }

    #[test]
    fn codebooks_split_over_the_ranks_start_at_the_rank_slice() {
        let mut shapes = pack_shapes();
        shapes.insert(PREDECESSOR_CODEBOOK, vec![38_720, 256]);
        shapes.insert(SUCCESSOR_CODEBOOK, vec![38_720, 256]);
        let layout = resolve(&shapes, 2, 4).unwrap().unwrap();
        assert!(layout.sharded);
        assert_eq!((layout.rows_per_rank, layout.vocab_start), (38_720, 77_440));
    }

    #[test]
    fn the_buffers_of_a_tp1_selector_are_lists_projection_and_scores() {
        let bytes = SelectorBufferBytes::new(2, 6, 16, 256, 1, false);
        let rows = 12;
        assert_eq!(bytes.local_vals, rows * 16 * 4);
        assert_eq!(bytes.local_ids, rows * 16 * 4);
        assert_eq!(bytes.hidden_proj, rows * 256 * 2);
        assert_eq!(bytes.scores, rows * 16 * 16 * 4);
        assert_eq!(bytes.total(), rows * (2 * 64 + 512 + 1024));
        assert_eq!(bytes.packed_gather + bytes.lookup, 0);
    }

    #[test]
    fn the_buffers_of_a_tp2_sharded_selector_add_the_gather_and_the_codebook_lookup() {
        let bytes = SelectorBufferBytes::new(2, 6, 16, 256, 2, true);
        let rows = 12;
        let rows_per_sequence = 6 * 16 + 1 + 5 * 16;
        assert_eq!(bytes.packed_local, rows * 16 * 8);
        assert_eq!(bytes.packed_gather, 2 * rows * 16 * 8);
        assert_eq!(bytes.global_vals, rows * 16 * 4);
        assert_eq!(bytes.global_ids, rows * 16 * 4);
        assert_eq!(bytes.lookup, 2 * rows_per_sequence * 256 * 2);
        let tp1 = SelectorBufferBytes::new(2, 6, 16, 256, 1, false);
        assert_eq!(
            bytes.total() - tp1.total(),
            bytes.packed_local
                + bytes.packed_gather
                + bytes.global_vals
                + bytes.global_ids
                + bytes.lookup
        );
    }
}
