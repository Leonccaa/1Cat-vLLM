// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Shared Single-Stream Two-Part Prefill Compute/Comm Overlap Block (safe Rust).
//
// Splits long prefill passes into two balanced row slices (Part A, Part B) on ONE compute stream,
// ONE session, and ONE scratch workspace (0% KV VRAM loss) while L1 `all_reduce_begin/end` drives
// the Copy Engines in parallel across NVLink full-mesh, direct PCIe P2P, and host-mapped PCIe.

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    AsyncAllReduceToken, Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Nvfp4CacheMode,
    OnecatCommTransport, OnecatDtype, OnecatStream, PinnedBuf, Session,
};

use crate::StepInput;
use crate::blocks::LayerCancelPacer;
use crate::blocks::two_part_rows::{OwnRows, cut_by_waves};

/// Minimum token count to activate two-part prefill on PCIe transports (Host-Mapped & Direct P2P).
pub const TWO_PART_MIN_TOKENS_PCIE: i32 = 256;
/// Minimum element count per half-pass (`part_tokens * hidden_size`) required by L1
/// `onecat_comm_all_reduce_begin` (`rs_ag_serves(count)` => `count > 131_072`).
pub const TWO_PART_MIN_ELEMS_PER_PART: usize = 131_073;
/// Minimum token count to activate two-part prefill on full-mesh NVLink.
/// Passes of <= 1,024 tokens already fill whole Volta 128x128 cuBLASLt waves with minimal NVLink
/// latency, whereas > 1,024 tokens gain +6-13% by hiding peer-DMA behind Part B compute.
pub const TWO_PART_MIN_TOKENS_NVLINK: i32 = 1025;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoPartPolicy {
    /// Activate on PCIe transports (`PCIE_HOST_MAPPED`, `PCIE_DIRECT_P2P`) only; keep NVLink on
    /// its single-kernel fused SP-residual prefill fast path (0% NVLink regression on hybrid GDN).
    PcieOnly,
    /// Activate on both PCIe transports (`M >= 256`) and full-mesh NVLink (`M >= 1025`).
    PcieAndNvlink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoPartId {
    A,
    B,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoPartSublayer {
    Attn,
    Mlp,
}

/// Exact causal token & sequence metadata for one half of a two-part prefill chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartSliceMeta {
    pub tok_offset: i32,
    pub num_tokens: i32,
    pub seq_offset: i32,
    pub num_seqs: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub query_start_loc: Vec<i32>,
    pub seq_lens: Vec<i32>,
}

/// Complete two-part split plan for a single prefill step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwoPartPlan {
    pub part_a: PartSliceMeta,
    pub part_b: PartSliceMeta,
}

impl TwoPartPlan {
    #[inline]
    pub fn should_enable(
        transport: OnecatCommTransport,
        policy: TwoPartPolicy,
        tp_size: usize,
        num_tokens: i32,
        hidden_size: i32,
    ) -> bool {
        if tp_size < 2 || num_tokens <= 0 || hidden_size <= 0 {
            return false;
        }
        match transport {
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED
            | OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P => {
                num_tokens >= TWO_PART_MIN_TOKENS_PCIE
            }
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH => {
                policy == TwoPartPolicy::PcieAndNvlink
                    && (tp_size == 2 || tp_size == 4)
                    && num_tokens >= TWO_PART_MIN_TOKENS_NVLINK
            }
            _ => false,
        }
    }

    /// Splits a causal ragged batch `[0..num_tokens)` into two balanced parts `[0..split)` and
    /// `[split..num_tokens)`. Any sequence straddling `split` keeps its exact causal prefix in
    /// Part A (`seq_len - b_toks`) and its full causal length (`seq_len`) in Part B so both
    /// Paged Attention KV writes and GDN recurrent states remain 100% causally exact on a single
    /// compute stream.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        transport: OnecatCommTransport,
        policy: TwoPartPolicy,
        tp_size: usize,
        query_start_loc: &[i32],
        seq_lens: &[i32],
        num_tokens: i32,
        hidden_size: i32,
        matrices: &[(i32, i32)],
    ) -> Option<Self> {
        if !Self::should_enable(transport, policy, tp_size, num_tokens, hidden_size) {
            return None;
        }
        let num_seqs = seq_lens.len();
        if num_seqs == 0 || query_start_loc.len() != num_seqs + 1 {
            return None;
        }
        if query_start_loc[0] != 0 || query_start_loc[num_seqs] != num_tokens {
            return None;
        }

        // Align split to 128-row cuBLASLt tiles for large chunks (>= 512) or 64 rows for 256..511.
        let split_tok = if num_tokens >= 512 {
            let middle = ((num_tokens / 2 + 63) & !127).clamp(128, num_tokens - 128);
            cut_by_waves(num_tokens, middle, matrices)
        } else {
            ((num_tokens / 2 + 31) & !63).clamp(64, num_tokens - 64)
        };
        if split_tok <= 0 || split_tok >= num_tokens {
            return None;
        }
        let h = hidden_size as usize;
        if (split_tok as usize).saturating_mul(h) < TWO_PART_MIN_ELEMS_PER_PART
            || ((num_tokens - split_tok) as usize).saturating_mul(h) < TWO_PART_MIN_ELEMS_PER_PART
        {
            return None;
        }

        let mut a_q_start = Vec::with_capacity(num_seqs + 1);
        let mut a_seq_lens = Vec::with_capacity(num_seqs);
        let mut b_q_start = Vec::with_capacity(num_seqs + 1);
        let mut b_seq_lens = Vec::with_capacity(num_seqs);
        a_q_start.push(0);
        b_q_start.push(0);

        let mut a_seq_offset: Option<i32> = None;
        let mut b_seq_offset: Option<i32> = None;
        let mut a_acc = 0i32;
        let mut b_acc = 0i32;
        let mut a_max_q = 0i32;
        let mut a_max_kv = 0i32;
        let mut b_max_q = 0i32;
        let mut b_max_kv = 0i32;

        for s in 0..num_seqs {
            let q0 = query_start_loc[s];
            let q1 = query_start_loc[s + 1];
            let q_len = q1 - q0;
            let sl = seq_lens[s];
            if q_len <= 0 || sl < q_len {
                return None;
            }
            let a_hi = q1.min(split_tok);
            if q0 < a_hi {
                let a_toks = a_hi - q0;
                let b_toks = q1 - a_hi;
                let sl_a = sl - b_toks;
                if sl_a < a_toks {
                    return None;
                }
                if a_seq_offset.is_none() {
                    a_seq_offset = Some(s as i32);
                }
                a_acc += a_toks;
                a_q_start.push(a_acc);
                a_seq_lens.push(sl_a);
                a_max_q = a_max_q.max(a_toks);
                a_max_kv = a_max_kv.max(sl_a);
            }
            let b_lo = q0.max(split_tok);
            if b_lo < q1 {
                let b_toks = q1 - b_lo;
                if b_seq_offset.is_none() {
                    b_seq_offset = Some(s as i32);
                }
                b_acc += b_toks;
                b_q_start.push(b_acc);
                b_seq_lens.push(sl);
                b_max_q = b_max_q.max(b_toks);
                b_max_kv = b_max_kv.max(sl);
            }
        }

        let a_off = a_seq_offset?;
        let b_off = b_seq_offset?;
        if a_off != 0 || a_acc != split_tok || b_acc != num_tokens - split_tok {
            return None;
        }
        Some(Self {
            part_a: PartSliceMeta {
                tok_offset: 0,
                num_tokens: split_tok,
                seq_offset: a_off,
                num_seqs: a_seq_lens.len() as i32,
                max_q_len: a_max_q,
                max_kv_len: a_max_kv,
                query_start_loc: a_q_start,
                seq_lens: a_seq_lens,
            },
            part_b: PartSliceMeta {
                tok_offset: split_tok,
                num_tokens: num_tokens - split_tok,
                seq_offset: b_off,
                num_seqs: b_seq_lens.len() as i32,
                max_q_len: b_max_q,
                max_kv_len: b_max_kv,
                query_start_loc: b_q_start,
                seq_lens: b_seq_lens,
            },
        })
    }
}

/// Device pointers for Part A and Part B ragged metadata uploaded in one coalesced H2D copy.
#[derive(Debug, Clone, Copy)]
pub struct TwoPartDeviceMeta {
    pub q_start_a: DevicePtr,
    pub seq_lens_a: DevicePtr,
    pub q_start_b: DevicePtr,
    pub seq_lens_b: DevicePtr,
}

/// Tiny reusable metadata staging buffer (~2 KiB) for two-part prefill steps.
pub struct TwoPartMetaBuf {
    d_meta: DeviceBuffer,
    h_meta: PinnedBuf<i32>,
    max_ints: usize,
    staged_q_start: Vec<i32>,
    staged_seq_lens: Vec<i32>,
    staged_num_tokens: i32,
    staged_eligible: bool,
}

impl TwoPartMetaBuf {
    pub fn alloc(sess: &Session, max_batch: usize, stream: OnecatStream) -> Result<Self> {
        let cap_seqs = max_batch.max(16);
        let max_ints = 4 * (cap_seqs + 1);
        Ok(Self {
            d_meta: sess.alloc_zeroed(max_ints * std::mem::size_of::<i32>(), stream)?,
            h_meta: PinnedBuf::filled(max_ints, 0)?,
            max_ints,
            staged_q_start: Vec::with_capacity(cap_seqs + 1),
            staged_seq_lens: Vec::with_capacity(cap_seqs),
            staged_num_tokens: 0,
            staged_eligible: false,
        })
    }

    #[inline]
    pub fn clear(&mut self) {
        self.staged_eligible = false;
        self.staged_num_tokens = 0;
    }

    /// Records the current step's ragged batch metadata for optional two-part prefill dispatch.
    pub fn stage_step(&mut self, input: &StepInput) {
        if input.is_pure_decode
            || input.mrope_positions.is_some()
            || !input.lora_adapter_ids.is_empty()
            || input.num_tokens < TWO_PART_MIN_TOKENS_PCIE
            || input.seq_lens.is_empty()
            || input.query_start_loc.len() != input.seq_lens.len() + 1
        {
            self.clear();
            return;
        }
        let needed = 2 * (input.query_start_loc.len() + input.seq_lens.len());
        if needed > self.max_ints {
            self.clear();
            return;
        }
        self.staged_q_start.clear();
        self.staged_q_start
            .extend_from_slice(&input.query_start_loc);
        self.staged_seq_lens.clear();
        self.staged_seq_lens.extend_from_slice(&input.seq_lens);
        self.staged_num_tokens = input.num_tokens;
        self.staged_eligible = true;
    }

    /// Builds a `TwoPartPlan` if the staged step qualifies for the active communicator transport. It
    /// is cut in the middle, or where the dense products `(outputs, inputs)` in `matrices` take least.
    pub fn try_plan(
        &self,
        comm: Option<&Comm>,
        policy: TwoPartPolicy,
        tp_size: usize,
        num_tokens: i32,
        hidden_size: i32,
        matrices: &[(i32, i32)],
    ) -> Option<TwoPartPlan> {
        if !self.staged_eligible || self.staged_num_tokens != num_tokens {
            return None;
        }
        let comm_ref = comm?;
        TwoPartPlan::build(
            comm_ref.transport(),
            policy,
            tp_size,
            &self.staged_q_start,
            &self.staged_seq_lens,
            num_tokens,
            hidden_size,
            matrices,
        )
    }

    /// Uploads Part A and Part B ragged metadata in one coalesced async H2D memcpy.
    pub fn upload_plan(
        &mut self,
        plan: &TwoPartPlan,
        stream: OnecatStream,
    ) -> Result<TwoPartDeviceMeta> {
        let la_q = plan.part_a.query_start_loc.len();
        let la_s = plan.part_a.seq_lens.len();
        let lb_q = plan.part_b.query_start_loc.len();
        let lb_s = plan.part_b.seq_lens.len();
        let total = la_q + la_s + lb_q + lb_s;
        ensure!(
            total <= self.max_ints,
            "TwoPartMetaBuf overflow: needed {total} ints > cap {}",
            self.max_ints
        );
        let o0 = 0usize;
        let o1 = o0 + la_q;
        let o2 = o1 + la_s;
        let o3 = o2 + lb_q;
        let h = self.h_meta.as_mut_slice();
        h[o0..o1].copy_from_slice(&plan.part_a.query_start_loc);
        h[o1..o2].copy_from_slice(&plan.part_a.seq_lens);
        h[o2..o3].copy_from_slice(&plan.part_b.query_start_loc);
        h[o3..total].copy_from_slice(&plan.part_b.seq_lens);
        self.d_meta.copy_from_host_slice(&h[..total], stream)?;
        Ok(TwoPartDeviceMeta {
            q_start_a: DevicePtr::from_buf_offset(&self.d_meta, o0 * 4),
            seq_lens_a: DevicePtr::from_buf_offset(&self.d_meta, o1 * 4),
            q_start_b: DevicePtr::from_buf_offset(&self.d_meta, o2 * 4),
            seq_lens_b: DevicePtr::from_buf_offset(&self.d_meta, o3 * 4),
        })
    }
}

/// Head/middle/tail partitioning of an existing `d_workspace` so Part A unpacks Projection 1 at the
/// head and Projection 2 at the tail while keeping the middle free for GDN/FlashAttn/SiLU-mul
/// scratch, allowing Part B to reuse both unpacked FP16 weights with 0 B extra VRAM.
#[derive(Debug, Clone, Copy)]
pub struct TwoPartWsPartition {
    pub head_ptr: DeviceMutPtr,
    pub head_bytes: usize,
    pub tail_ptr: DeviceMutPtr,
    pub tail_bytes: usize,
    pub can_keep_head: bool,
    pub can_keep_tail: bool,
}

impl TwoPartWsPartition {
    pub fn plan(
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        head_weight_bytes: Option<usize>,
        tail_weight_bytes: Option<usize>,
        min_mid_scratch: usize,
    ) -> Self {
        let head_need = head_weight_bytes.unwrap_or(0);
        let tail_need = tail_weight_bytes.unwrap_or(0);
        let mid_aligned = (min_mid_scratch + 255) & !255;

        if head_need > 0 && tail_need > 0 && head_need + mid_aligned + tail_need <= ws_bytes {
            let tail_off = (ws_bytes - tail_need) & !255;
            if tail_off >= head_need + mid_aligned {
                return Self {
                    head_ptr: ws_ptr,
                    head_bytes: tail_off,
                    tail_ptr: ws_ptr.byte_add(tail_off),
                    tail_bytes: ws_bytes - tail_off,
                    can_keep_head: true,
                    can_keep_tail: true,
                };
            }
        }
        if head_need > 0 && head_need + mid_aligned <= ws_bytes {
            return Self {
                head_ptr: ws_ptr,
                head_bytes: ws_bytes,
                tail_ptr: ws_ptr.byte_add(head_need),
                tail_bytes: ws_bytes - head_need,
                can_keep_head: true,
                can_keep_tail: false,
            };
        }
        if tail_need > 0 && mid_aligned + tail_need <= ws_bytes {
            let tail_off = (ws_bytes - tail_need) & !255;
            if tail_off >= mid_aligned {
                return Self {
                    head_ptr: ws_ptr,
                    head_bytes: tail_off,
                    tail_ptr: ws_ptr.byte_add(tail_off),
                    tail_bytes: ws_bytes - tail_off,
                    can_keep_head: false,
                    can_keep_tail: true,
                };
            }
        }
        Self {
            head_ptr: ws_ptr,
            head_bytes: ws_bytes,
            tail_ptr: ws_ptr,
            tail_bytes: ws_bytes,
            can_keep_head: false,
            can_keep_tail: false,
        }
    }

    /// Selects non-aliasing middle scratch (`need` bytes) between Projection 1 (head) and
    /// Projection 2 (tail), invalidating `head_bytes` / `tail_bytes` before any full-workspace
    /// fallback so cached FP16 weights are never overwritten while still marked reusable.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn select_mid_ws(
        &self,
        part: TwoPartId,
        head_bytes: &mut usize,
        tail_bytes: &mut usize,
        need: usize,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
    ) -> (DeviceMutPtr, usize) {
        let rem = self.head_bytes.saturating_sub(*head_bytes);
        if rem >= need {
            return (self.head_ptr.byte_add(*head_bytes), rem);
        }
        if part == TwoPartId::B && self.head_bytes >= need {
            *head_bytes = 0;
            return (self.head_ptr, self.head_bytes);
        }
        *head_bytes = 0;
        *tail_bytes = 0;
        (ws_ptr, ws_bytes)
    }

    /// Selects workspace and `Nvfp4CacheMode` for Projection 2 (`out_proj` / `o_proj` /
    /// `down_proj`), guaranteeing zero aliasing against a cached Projection 1 weight in Part A.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn select_proj2_ws(
        &self,
        part: TwoPartId,
        head_bytes: &mut usize,
        tail_bytes: &mut usize,
        need: usize,
        allow_keep_tail: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
    ) -> (DeviceMutPtr, usize, Nvfp4CacheMode) {
        if allow_keep_tail && self.can_keep_tail {
            let mode = match part {
                TwoPartId::A => Nvfp4CacheMode::Write,
                TwoPartId::B if *tail_bytes > 0 => Nvfp4CacheMode::Reuse,
                TwoPartId::B => Nvfp4CacheMode::Normal,
            };
            return (self.tail_ptr, self.tail_bytes, mode);
        }
        if part == TwoPartId::A && *head_bytes > 0 {
            let rem = self.head_bytes.saturating_sub(*head_bytes);
            if rem >= need {
                return (
                    self.head_ptr.byte_add(*head_bytes),
                    rem,
                    Nvfp4CacheMode::Normal,
                );
            }
            *head_bytes = 0;
        }
        (ws_ptr, ws_bytes, Nvfp4CacheMode::Normal)
    }
}

/// Runs all decoder layers using the single-stream two-part compute/comm overlap pipeline:
///   L[i] Attn_A (overlapped with L[i-1] AR(MLP_B)) -> begin AR(Attn_A) -> end AR(L[i-1] MLP_B) + Norm_B
///   -> L[i] Attn_B (overlapped with AR(Attn_A)) -> begin AR(Attn_B) -> end AR(Attn_A) + Norm_A
///   -> L[i] MLP_A  (overlapped with AR(Attn_B)) -> begin AR(MLP_A)  -> end AR(Attn_B) + Norm_B
///   -> L[i] MLP_B  (overlapped with AR(MLP_A))  -> begin AR(MLP_B)  -> end AR(MLP_A)  + Norm_A
///
/// Strict FIFO with at most 2 async AllReduce tokens in flight and 100% disjoint `H_A` / `H_B`
/// halves of `d_hidden` and `d_residual`.
///
/// With `own_rows` every rank finishes a share of the rows with the norms it names and the peers get
/// finished rows; `run_norm_add` and `on_layer_residual_slice` are not called then. Without it every
/// rank gets the sums and runs both norms on all rows.
#[allow(clippy::too_many_arguments)]
pub fn run_two_part_layers<FA, FM, FN, FC>(
    comm: &Comm,
    num_layers: usize,
    d_hidden: &DeviceBuffer,
    hidden_size: i32,
    split_tok: i32,
    num_tokens: i32,
    pacer: &mut LayerCancelPacer<'_>,
    stream: OnecatStream,
    own_rows: Option<&OwnRows<'_>>,
    mut run_attn: FA,
    mut run_mlp: FM,
    mut run_norm_add: FN,
    mut on_layer_residual_slice: FC,
) -> Result<bool>
where
    FA: FnMut(usize, TwoPartId) -> Result<()>,
    FM: FnMut(usize, TwoPartId) -> Result<()>,
    FN: FnMut(usize, TwoPartSublayer, TwoPartId) -> Result<()>,
    FC: FnMut(usize, TwoPartId) -> Result<()>,
{
    let h = hidden_size as usize;
    let begin = |layer: usize, sublayer: TwoPartSublayer, part: TwoPartId| {
        if let Some(own_rows) = own_rows {
            return own_rows.begin(comm, layer, sublayer, part, stream);
        }
        let (first, rows) = match part {
            TwoPartId::A => (0, split_tok),
            TwoPartId::B => (split_tok, num_tokens - split_tok),
        };
        let at = first as usize * h * 2;
        ops_comm::all_reduce_begin(
            comm,
            DevicePtr::from_buf_offset(d_hidden, at),
            DeviceMutPtr::from_buf_offset(d_hidden, at),
            rows as usize * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    };
    let mut finish = |token, layer: usize, sublayer: TwoPartSublayer, part: TwoPartId| {
        ops_comm::all_reduce_end(comm, token, stream)?;
        if own_rows.is_some() {
            return Ok(());
        }
        run_norm_add(layer, sublayer, part)?;
        match sublayer {
            TwoPartSublayer::Attn => Ok(()),
            TwoPartSublayer::Mlp => on_layer_residual_slice(layer, part),
        }
    };

    let mut pending_prev_mlp_b: Option<(usize, AsyncAllReduceToken)> = None;

    for i in 0..num_layers {
        if pacer.before_layer(i)? {
            if let Some((_, tok)) = pending_prev_mlp_b.take() {
                ops_comm::all_reduce_end(comm, tok, stream)?;
            }
            return Ok(false);
        }

        // 1. Attention Part A (overlaps with previous layer's MLP_B exchange on H_B)
        run_attn(i, TwoPartId::A)?;
        let tok_aa = begin(i, TwoPartSublayer::Attn, TwoPartId::A)?;

        // 2. Finish previous layer's MLP_B exchange + input_layernorm for layer i Part B
        if let Some((prev_i, tok_prev_mb)) = pending_prev_mlp_b.take() {
            finish(tok_prev_mb, prev_i, TwoPartSublayer::Mlp, TwoPartId::B)?;
        }

        // 3. Attention Part B (overlaps with Attn_A exchange on H_A)
        run_attn(i, TwoPartId::B)?;
        let tok_ab = begin(i, TwoPartSublayer::Attn, TwoPartId::B)?;

        // 4. Finish Attn_A exchange + post_attention_layernorm for Part A
        finish(tok_aa, i, TwoPartSublayer::Attn, TwoPartId::A)?;

        // 5. MLP Part A (overlaps with Attn_B exchange on H_B)
        run_mlp(i, TwoPartId::A)?;
        let tok_ma = begin(i, TwoPartSublayer::Mlp, TwoPartId::A)?;

        // 6. Finish Attn_B exchange + post_attention_layernorm for Part B
        finish(tok_ab, i, TwoPartSublayer::Attn, TwoPartId::B)?;

        // 7. MLP Part B (overlaps with MLP_A exchange on H_A)
        run_mlp(i, TwoPartId::B)?;
        let tok_mb = begin(i, TwoPartSublayer::Mlp, TwoPartId::B)?;

        // 8. Finish MLP_A exchange + next_norm for Part A (before layer i+1 reads H_A / R_A)
        finish(tok_ma, i, TwoPartSublayer::Mlp, TwoPartId::A)?;

        pending_prev_mlp_b = Some((i, tok_mb));
        pacer.after_layer(i, stream)?;
    }

    if let Some((last_i, tok_last_mb)) = pending_prev_mlp_b.take() {
        finish(tok_last_mb, last_i, TwoPartSublayer::Mlp, TwoPartId::B)?;
    }

    Ok(!pacer.check_before_head(num_layers))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_seq_and_prefix_cached_split_is_causally_exact() {
        // 1 sequence of 4096 new tokens on top of 8192 cached prefix tokens (total seq_len = 12288).
        let plan = TwoPartPlan::build(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
            TwoPartPolicy::PcieOnly,
            4,
            &[0, 4096],
            &[12288],
            4096,
            5120,
            &[],
        )
        .expect("plan should build");
        assert_eq!(plan.part_a.tok_offset, 0);
        assert_eq!(plan.part_a.num_tokens, 2048);
        assert_eq!(plan.part_a.seq_offset, 0);
        assert_eq!(plan.part_a.num_seqs, 1);
        assert_eq!(plan.part_a.query_start_loc, vec![0, 2048]);
        assert_eq!(plan.part_a.seq_lens, vec![10240]);
        assert_eq!(plan.part_a.max_kv_len, 10240);

        assert_eq!(plan.part_b.tok_offset, 2048);
        assert_eq!(plan.part_b.num_tokens, 2048);
        assert_eq!(plan.part_b.seq_offset, 0);
        assert_eq!(plan.part_b.num_seqs, 1);
        assert_eq!(plan.part_b.query_start_loc, vec![0, 2048]);
        assert_eq!(plan.part_b.seq_lens, vec![12288]);
        assert_eq!(plan.part_b.max_kv_len, 12288);
    }

    #[test]
    fn ragged_multi_seq_with_straddling_sequence_splits_cleanly() {
        // 3 sequences: lengths [700, 1500, 800] (total = 3000), seq 1 straddles split = 1536.
        let plan = TwoPartPlan::build(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
            TwoPartPolicy::PcieAndNvlink,
            4,
            &[0, 700, 2200, 3000],
            &[700, 2500, 1000],
            3000,
            5120,
            &[],
        )
        .expect("plan should build");
        assert_eq!(plan.part_a.num_tokens, 1536);
        assert_eq!(plan.part_a.seq_offset, 0);
        assert_eq!(plan.part_a.query_start_loc, vec![0, 700, 1536]);
        // seq 1 has 836 toks in A and 664 toks in B -> seq_len_a = 2500 - 664 = 1836
        assert_eq!(plan.part_a.seq_lens, vec![700, 1836]);

        assert_eq!(plan.part_b.tok_offset, 1536);
        assert_eq!(plan.part_b.num_tokens, 1464);
        assert_eq!(plan.part_b.seq_offset, 1);
        assert_eq!(plan.part_b.query_start_loc, vec![0, 664, 1464]);
        assert_eq!(plan.part_b.seq_lens, vec![2500, 1000]);
    }

    #[test]
    fn small_hidden_size_respects_async_rs_ag_element_floor() {
        // 128 * 1024 == 131_072 <= kOneShotMaxElems: must decline two-part to avoid UNSUPPORTED.
        assert!(
            TwoPartPlan::build(
                OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
                TwoPartPolicy::PcieOnly,
                4,
                &[0, 256],
                &[256],
                256,
                1024,
                &[],
            )
            .is_none()
        );
        // 192 * 1024 == 196_608 > 131_072: safely accepted.
        assert!(
            TwoPartPlan::build(
                OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
                TwoPartPolicy::PcieOnly,
                4,
                &[0, 384],
                &[384],
                384,
                1024,
                &[],
            )
            .is_some()
        );
    }

    #[test]
    fn transport_thresholds_gate_nvlink_pcie_and_single_gpu() {
        assert!(!TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_SINGLE_GPU,
            TwoPartPolicy::PcieAndNvlink,
            1,
            4096,
            5120,
        ));
        assert!(!TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NCCL,
            TwoPartPolicy::PcieAndNvlink,
            4,
            4096,
            5120,
        ));
        assert!(TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
            TwoPartPolicy::PcieOnly,
            4,
            256,
            5120,
        ));
        assert!(TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P,
            TwoPartPolicy::PcieOnly,
            2,
            512,
            5120,
        ));
        assert!(!TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
            TwoPartPolicy::PcieOnly,
            4,
            4096,
            5120,
        ));
        assert!(!TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
            TwoPartPolicy::PcieAndNvlink,
            4,
            1024,
            5120,
        ));
        assert!(TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
            TwoPartPolicy::PcieAndNvlink,
            4,
            1025,
            5120,
        ));
    }

    #[test]
    fn ws_partition_invalidates_kept_weights_before_full_fallback() {
        let base = DeviceMutPtr::from_raw(0x1000_0000usize as *mut std::ffi::c_void);
        let ws_bytes = 100 << 20;
        // Only head (80 MiB) + mid (16 MiB) fit; tail (40 MiB) cannot be kept.
        let wp = TwoPartWsPartition::plan(base, ws_bytes, Some(80 << 20), Some(40 << 20), 16 << 20);
        assert!(wp.can_keep_head && !wp.can_keep_tail);
        let (mut hb, mut tb) = (80 << 20, 0usize);
        // Proj2 needing 40 MiB cannot fit in 20 MiB remainder -> falls back to full ws and clears head_bytes!
        let (p2, b2, m2) = wp.select_proj2_ws(
            TwoPartId::A,
            &mut hb,
            &mut tb,
            40 << 20,
            true,
            base,
            ws_bytes,
        );
        assert_eq!(
            (p2.as_mut_ptr(), b2, m2, hb),
            (base.as_mut_ptr(), ws_bytes, Nvfp4CacheMode::Normal, 0)
        );

        // When both head (40 MiB) and tail (40 MiB) fit with 20 MiB mid, Part B needing 50 MiB mid
        // reuses [0..head_bytes) (60 MiB) without clobbering tail_bytes!
        let wp2 =
            TwoPartWsPartition::plan(base, ws_bytes, Some(40 << 20), Some(40 << 20), 20 << 20);
        assert!(wp2.can_keep_head && wp2.can_keep_tail);
        let (mut hb2, mut tb2) = (40 << 20, 40 << 20);
        let (pm, bm) =
            wp2.select_mid_ws(TwoPartId::B, &mut hb2, &mut tb2, 50 << 20, base, ws_bytes);
        assert_eq!(
            (pm.as_mut_ptr(), bm, hb2, tb2),
            (base.as_mut_ptr(), 60 << 20, 0, 40 << 20)
        );
        // Part B needing 70 MiB mid must fall back to full ws and clear tail_bytes!
        let (pm2, bm2) =
            wp2.select_mid_ws(TwoPartId::B, &mut hb2, &mut tb2, 70 << 20, base, ws_bytes);
        assert_eq!(
            (pm2.as_mut_ptr(), bm2, tb2),
            (base.as_mut_ptr(), ws_bytes, 0)
        );
    }
}
