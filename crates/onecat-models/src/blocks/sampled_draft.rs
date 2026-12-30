// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Drafts of a one-token-at-a-time MTP head, drawn on the GPU (Top-32).
//
// `spec_stochastic.rs` draws on the host: the GPUs stop after every drafted token and the draft
// cannot be recorded. Here each step is kernels only (head, gather, merge, filter, draw), so a whole
// draft is one CUDA Graph, and the distribution `q` it was drawn from follows to the host while the
// target verifies. The verdict is the same (Leviathan et al. 2023: accept with `min(1, p(d)/q(d))`,
// else draw from `norm(max(0, p - q))`), so the output keeps the target's exact distribution.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use anyhow::{Result, anyhow, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec::{self as ops_spec, OnecatTpMergeSampleDesc};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatLmHeadQpnDesc, OnecatStream,
    PinnedBuf, Session,
};

use crate::{DraftSamplingSpec, DraftTopKDist};

use super::spec_stochastic::{DRAFT_SEED_DOMAIN, DRAFT_STEP_MIX, can_run_stochastic_qpn8};
use super::{STOCHASTIC_DRAFT_MAX_ROWS, STOCHASTIC_DRAFT_TOPK, UnifiedLmHead};

/// 32-bit words of one row's candidates: 32 scores (or probabilities) and 32 token ids.
const ROW_WORDS: usize = 2 * STOCHASTIC_DRAFT_TOPK;

/// Buffers of a draft drawn on the GPU, allocated once: the recorded graph holds their addresses.
pub struct SampledDraft {
    rows: usize,
    steps: usize,
    /// `[steps, rows]` u64 seeds, then `[rows]` each of temperature, top_p, top_k and min_p.
    d_params: DeviceBuffer,
    h_params: PinnedBuf<u32>,
    /// `[rows, 32]` scores then `[rows, 32]` ids of this rank, and the same of every rank.
    d_local: DeviceBuffer,
    d_gathered: DeviceBuffer,
    /// Per step `[eff_b, 32]` token ids then `[eff_b, 32]` probabilities.
    d_dist: DeviceBuffer,
    h_dist: PinnedBuf<u32>,
}

impl SampledDraft {
    pub fn alloc(
        sess: &Session,
        max_batch: usize,
        steps: usize,
        tp_size: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let (rows, steps) = (max_batch.clamp(1, STOCHASTIC_DRAFT_MAX_ROWS), steps.max(1));
        let (params, local, dist) = (
            (2 * steps + 4) * rows,
            rows * ROW_WORDS,
            steps * rows * ROW_WORDS,
        );
        Ok(Self {
            rows,
            steps,
            d_params: sess.alloc_zeroed(params * 4, stream)?,
            h_params: PinnedBuf::zeroed(params)?,
            d_local: sess.alloc_zeroed(local * 4, stream)?,
            d_gathered: sess.alloc_zeroed(tp_size.max(1) * local * 4, stream)?,
            d_dist: sess.alloc_zeroed(dist * 4, stream)?,
            h_dist: PinnedBuf::zeroed(dist)?,
        })
    }

    /// Whether drafts of `eff_b` rows can be drawn from `head`.
    pub fn fits(&self, head: &UnifiedLmHead, eff_b: usize) -> bool {
        (1..=self.rows).contains(&eff_b) && head.vocab_owned() && can_run_stochastic_qpn8(head)
    }

    /// Uploads one round's sampling parameters; rows past `specs` draft their likeliest token.
    pub fn upload(&mut self, specs: &[DraftSamplingSpec], stream: OnecatStream) -> Result<()> {
        let (rows, steps) = (self.rows, self.steps);
        ensure!(specs.len() <= rows, "draft sampling rows exceed {rows}");
        fill_params(&mut self.h_params, specs, rows, steps);
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&self.d_params),
            &self.h_params[..],
            stream,
        )
    }

    /// Draws draft `step` of `eff_b` rows from the exact scores of `head`'s Top-32 for `hidden` under
    /// each row's sampling parameters, and writes the tokens to `out_tok`. Kernels only, so it can be
    /// part of a CUDA Graph.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        comm: Option<&Comm>,
        head: &UnifiedLmHead,
        hidden: DevicePtr,
        eff_b: usize,
        step: usize,
        out_tok: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(
            eff_b <= self.rows && step < self.steps,
            "drawn draft out of range"
        );
        let int8 = head
            .qpn8_target()
            .ok_or_else(|| anyhow!("INT8-QPN8 head missing for drawn drafts"))?;
        let half = eff_b * STOCHASTIC_DRAFT_TOPK;
        let fp16 = head.weight.as_fp16_ptr();
        // The 4-bit head reads half the bytes to find the candidates, which are then scored from
        // the FP16 rows. One it misses only leaves the proposal, never the output.
        let coarse = head
            .qpn4_draft()
            .filter(|_| fp16.is_some() && coarse_head_fits(int8.n, head.hidden_size));
        let (codes, scales_f16) = coarse
            .map_or((int8.codes.as_ptr(), int8.scales_f16.as_ptr()), |q4| {
                (q4.codes.as_ptr(), q4.scales_f16.as_ptr())
            });
        let desc = OnecatLmHeadQpnDesc {
            input: hidden.as_ptr(),
            codes,
            scales_f16,
            fp16_weight: fp16.map_or(std::ptr::null(), |p| p.as_ptr()),
            out_vals: DeviceMutPtr::from_buf(&self.d_local).as_typed_mut_ptr::<f32>(),
            out_ids: DeviceMutPtr::from_buf_offset(&self.d_local, half * 4)
                .as_typed_mut_ptr::<i32>(),
            m: eff_b as i32,
            n: int8.n,
            k: head.hidden_size,
            vocab_offset: head.vocab_offset,
            ..Default::default()
        };
        if coarse.is_some() {
            ops_lm_head::lm_head_int4_qpn4_topk_sm70(&desc, STOCHASTIC_DRAFT_TOPK as i32, stream)?;
        } else {
            ops_lm_head::lm_head_int8_qpn8_topk_sm70(&desc, STOCHASTIC_DRAFT_TOPK as i32, stream)?;
        }
        let tp = head.tp_size.max(1);
        let gathered = if tp > 1 {
            ops_comm::all_gather(
                comm.ok_or_else(|| anyhow!("TP > 1 requires Comm"))?,
                DevicePtr::from_buf(&self.d_local),
                DeviceMutPtr::from_buf(&self.d_gathered),
                2 * half,
                // Not FP32: that gather takes the bits of id -1 for its empty mark.
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            &self.d_gathered
        } else {
            &self.d_local
        };
        let knob = |i: usize| {
            DevicePtr::from_buf_offset(&self.d_params, (2 * self.steps + i) * self.rows * 4)
        };
        let dist = step * 2 * half * 4;
        ops_spec::tp_merge_topk_and_sample(
            &OnecatTpMergeSampleDesc {
                gathered_vals: DevicePtr::from_buf(gathered).as_typed_ptr::<f32>(),
                gathered_ids: DevicePtr::from_buf_offset(gathered, half * 4).as_typed_ptr::<i32>(),
                // Each rank's part holds `eff_b` rows of scores, then as many of ids.
                gathered_rows: 2 * eff_b as i32,
                seeds: DevicePtr::from_buf_offset(&self.d_params, step * self.rows * 8)
                    .as_typed_ptr::<u64>(),
                temperatures: knob(0).as_typed_ptr::<f32>(),
                top_ps: knob(1).as_typed_ptr::<f32>(),
                top_ks: knob(2).as_typed_ptr::<i32>(),
                min_ps: knob(3).as_typed_ptr::<f32>(),
                out_token_ids: out_tok.as_typed_mut_ptr::<i32>(),
                out_merged_ids: DeviceMutPtr::from_buf_offset(&self.d_dist, dist)
                    .as_typed_mut_ptr::<i32>(),
                out_merged_probs: DeviceMutPtr::from_buf_offset(&self.d_dist, dist + half * 4)
                    .as_typed_mut_ptr::<f32>(),
                tp_size: tp as i32,
                num_rows: eff_b as i32,
                k: STOCHASTIC_DRAFT_TOPK as i32,
                ..OnecatTpMergeSampleDesc::default()
            },
            stream,
        )
    }

    /// Starts copying the distributions of `k` drawn steps of `eff_b` rows to the host.
    pub fn download(&mut self, eff_b: usize, k: usize, stream: OnecatStream) -> Result<()> {
        let words = k * eff_b * ROW_WORDS;
        ensure!(words <= self.h_dist.len(), "draft distribution overflow");
        ops_mem::memcpy_d2h_slice_async(
            &mut self.h_dist[..words],
            DevicePtr::from_buf(&self.d_dist),
            stream,
        )
    }

    /// The distributions copied by [`Self::download`], once that copy is done.
    pub fn distribution(
        &self,
        drafts: &[i32],
        actual_b: usize,
        eff_b: usize,
        k: usize,
    ) -> DraftTopKDist {
        read_distribution(&self.h_dist, drafts, actual_b, eff_b, k)
    }
}

/// The shapes `lm_head_int4_qpn4_topk_sm70` takes.
fn coarse_head_fits(n: i32, k: i32) -> bool {
    n >= 10_240 && n % 32 == 0 && k >= 1024 && k % 128 == 0
}

fn fill_params(out: &mut [u32], specs: &[DraftSamplingSpec], rows: usize, steps: usize) {
    out.fill(0);
    let (seeds, knobs) = out.split_at_mut(2 * steps * rows);
    for (b, spec) in specs.iter().enumerate() {
        for step in 0..steps {
            let seed = (spec.seed ^ DRAFT_SEED_DOMAIN)
                .wrapping_add((step as u64).wrapping_mul(DRAFT_STEP_MIX));
            let at = 2 * (step * rows + b);
            seeds[at] = seed as u32;
            seeds[at + 1] = (seed >> 32) as u32;
        }
        knobs[b] = spec.temperature.to_bits();
        knobs[rows + b] = spec.top_p.to_bits();
        knobs[2 * rows + b] = spec.top_k as u32;
        knobs[3 * rows + b] = spec.min_p.to_bits();
    }
}

/// Reorders `[step][eff_b][ids 32 | probs 32]` into the `[seq][step][32]` rows of [`DraftTopKDist`].
fn read_distribution(
    raw: &[u32],
    drafts: &[i32],
    actual_b: usize,
    eff_b: usize,
    k: usize,
) -> DraftTopKDist {
    let top = STOCHASTIC_DRAFT_TOPK;
    let mut dist = DraftTopKDist {
        draft_tokens: drafts.to_vec(),
        ids: vec![-1i32; actual_b * k * top],
        probs: vec![0.0f32; actual_b * k * top],
        top_k: top,
    };
    for b in 0..actual_b {
        for step in 0..k {
            let ids = (step * 2 * eff_b + b) * top;
            let probs = ids + eff_b * top;
            let row = (b * k + step) * top;
            let mut any = false;
            for i in 0..top {
                let p = f32::from_bits(raw[probs + i]);
                if p > 0.0 {
                    dist.ids[row + i] = raw[ids + i] as i32;
                    dist.probs[row + i] = p;
                    any = true;
                }
            }
            if !any {
                // No finite score at all: the kernel still names a token, drawn with certainty.
                dist.ids[row] = drafts[b * k + step];
                dist.probs[row] = 1.0;
            }
        }
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameters_land_where_the_graph_reads_them() {
        let (rows, steps) = (4, 3);
        let mut out = vec![7u32; (2 * steps + 4) * rows];
        let spec = DraftSamplingSpec {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.01,
            seed: 42,
        };
        fill_params(&mut out, &[DraftSamplingSpec::default(), spec], rows, steps);
        let seed = |step: usize, b: usize| {
            let at = 2 * (step * rows + b);
            u64::from(out[at]) | (u64::from(out[at + 1]) << 32)
        };
        assert_eq!(seed(0, 1), spec.seed ^ DRAFT_SEED_DOMAIN);
        assert_eq!(
            seed(2, 1),
            (spec.seed ^ DRAFT_SEED_DOMAIN).wrapping_add(DRAFT_STEP_MIX.wrapping_mul(2))
        );
        assert_ne!(seed(1, 1), seed(1, 0));
        let knobs = &out[2 * steps * rows..];
        assert_eq!(f32::from_bits(knobs[1]), 0.7);
        assert_eq!(f32::from_bits(knobs[rows + 1]), 0.9);
        assert_eq!(knobs[2 * rows + 1], 20);
        assert_eq!(f32::from_bits(knobs[3 * rows + 1]), 0.01);
        assert_eq!(knobs[2], 0, "a row without a request drafts greedily");
    }

    #[test]
    fn distribution_is_read_back_per_sequence_and_step() {
        let (actual_b, eff_b, k, top) = (2, 4, 3, STOCHASTIC_DRAFT_TOPK);
        let mut raw = vec![0u32; k * eff_b * ROW_WORDS];
        for step in 0..k {
            for b in 0..eff_b {
                let ids = (step * 2 * eff_b + b) * top;
                for i in 0..top {
                    raw[ids + i] = (1000 * step + 100 * b + i) as u32;
                }
                raw[ids + eff_b * top] = 0.75f32.to_bits();
                raw[ids + eff_b * top + 2] = 0.25f32.to_bits();
            }
        }
        // Sequence 1, step 2 had no finite score.
        let empty = (2 * 2 * eff_b + 1 + eff_b) * top;
        raw[empty..empty + top].fill(0);
        let drafts = [0, 1000, 2002, 100, 1102, 9];
        let dist = read_distribution(&raw, &drafts, actual_b, eff_b, k);
        for b in 0..actual_b {
            for step in 0..k {
                let row = (b * k + step) * top;
                let base = (1000 * step + 100 * b) as i32;
                if (b, step) == (1, 2) {
                    assert_eq!((dist.ids[row], dist.probs[row]), (9, 1.0));
                    continue;
                }
                assert_eq!(&dist.ids[row..row + 4], &[base, -1, base + 2, -1]);
                assert_eq!(&dist.probs[row..row + 4], &[0.75, 0.0, 0.25, 0.0]);
            }
        }
        assert_eq!(dist.draft_tokens, drafts);
    }
}
