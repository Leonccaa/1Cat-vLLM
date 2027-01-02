// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Row-sharded HyperConnection: which passes share their rows out over the ranks, and the exchange
// that runs a step of a verify pass in one launch instead of eight.

use std::ops::RangeInclusive;

use anyhow::Result;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{DeviceMutPtr, DevicePtr, HcPeerPool, OnecatHcPeerExchangeDesc, OnecatStream};
use onecat_weights::LinearWeight;

use super::shared::Qwen4ExecView;
use super::types::HcWeights;

/// Minimum row count owned by any rank in TP=4 SP-HC sharding (owned by rank 3).
/// Used for collective eligibility checks so all 4 ranks always enter or skip SP-HC together.
#[inline]
pub(super) fn tp4_sp_hc_min_rows(num_tokens: usize) -> usize {
    let sp_lt = num_tokens.div_ceil(4);
    num_tokens.saturating_sub(3 * sp_lt)
}

/// Rank-invariant TP=4 SP-HC geometry and scratch-buffer bounds check (shared by Qwen4-35B
/// `H=2048, LORA=256`, Flash-Next 48L `H=2560, LORA=320`, and standalone HC-MTP models).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn tp4_sp_hc_dims_eligible(
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    hyper_dim: i32,
    mtp_needs_hyper: bool,
    num_tokens: i32,
    min_rows: usize,
    max_step_tokens: usize,
    (d_hidden_bytes, d_hyper_bytes, d_hc_gate_logits_bytes): (usize, usize, usize),
) -> bool {
    if hidden_size <= 0
        || (hidden_size % 8) != 0
        || hc_count != 4
        || hc_lowrank <= 0
        || hc_count.checked_mul(hidden_size) != Some(hyper_dim)
        || num_tokens < 4 * min_rows as i32
    {
        return false;
    }
    let nt = num_tokens as usize;
    let sp_lt = nt.div_ceil(4);
    let h_bytes = (hidden_size as usize) * 2;
    let hyper_bytes = (hyper_dim as usize) * 2;
    4 * sp_lt <= max_step_tokens
        && sp_lt * h_bytes <= 16 * 1024 * 1024
        && 4 * sp_lt * h_bytes <= d_hidden_bytes
        && sp_lt * hyper_bytes <= d_hc_gate_logits_bytes
        && (!mtp_needs_hyper || 4 * sp_lt * hyper_bytes <= d_hyper_bytes)
        && tp4_sp_hc_min_rows(nt) >= min_rows
}

/// Rows of a verify pass whose HyperConnection steps are cheaper with the rows shared out over the
/// four ranks. Below, the one-launch step that shares out the columns wins; above, a rank has more
/// rows than the exchange takes.
pub(super) fn hc_exchange_rows(hidden_size: i32) -> RangeInclusive<i32> {
    (if hidden_size == 2560 { 17 } else { 48 })..=256
}

/// The three matrices of a step as the exchange reads them, if all are plain FP16.
fn fp16_weights(hc: &HcWeights) -> Option<[DevicePtr; 3]> {
    let fp16 = |w: &LinearWeight| match w {
        LinearWeight::Fp16 { weight, .. } => Some(*weight),
        _ => None,
    };
    Some([fp16(&hc.down)?, fp16(&hc.up)?, fp16(hc.inject.as_ref()?)?])
}

impl Qwen4ExecView<'_> {
    /// Whether every step from layer `first` on can run as one exchange. The same on all ranks.
    pub(super) fn can_hc_exchange(&self, first: usize, num_tokens: i32) -> bool {
        let sh = self.shared;
        let takes = |hc: &Option<HcWeights>| hc.as_ref().is_some_and(|h| fp16_weights(h).is_some());
        let bytes = ops_hc::hc_peer_exchange_workspace_bytes(sh.hidden_size);
        sh.hc_count == 4
            && sh.hc_lowrank == sh.hidden_size / 8
            && bytes > 0
            && bytes <= self.scratch.d_hc_normed.len()
            && hc_exchange_rows(sh.hidden_size).contains(&num_tokens)
            && sh.layers[first..]
                .iter()
                .all(|l| takes(&l.attn_hc) && takes(&l.mlp_hc))
    }

    /// ReduceScatter of a block's partial sums, residual update, and the next block's input on every
    /// rank. `partial` is `None` when the block has written into [`HcPeerPool::rs_slot_ptr`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_exchange(
        &self,
        peer: &HcPeerPool,
        partial: Option<DevicePtr>,
        next: &HcWeights,
        num_tokens: i32,
        sp_row_start: usize,
        sp_my_rows: i32,
        sp_lt: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let (sh, sc) = (self.shared, self.scratch);
        let [down, up, inject] = fp16_weights(next)
            .ok_or_else(|| anyhow::anyhow!("HC exchange needs plain FP16 weights"))?;
        let own = sp_row_start * (sh.hyper_dim as usize) * 2;
        peer.exchange(
            &OnecatHcPeerExchangeDesc {
                partial: partial.unwrap_or_else(DevicePtr::null).as_ptr(),
                x_hyper: DeviceMutPtr::from_buf_offset(&sc.d_hyper, own).as_mut_ptr(),
                inj_logits: sc.d_hc_inj.as_mut_ptr(),
                norm_w: next.hc_norm.as_ptr(),
                w_down: down.as_ptr(),
                w_up: up.as_ptr(),
                w_inj: inject.as_ptr(),
                workspace: sc.d_hc_normed.as_mut_ptr(),
                workspace_bytes: sc.d_hc_normed.len(),
                valid_rows: num_tokens,
                stride_rows: sp_lt as i32,
                local_rows: sp_my_rows,
                eps: sh.rms_eps,
                per_branch_weight: next.per_branch_norm,
            },
            stream,
        )
    }
}
