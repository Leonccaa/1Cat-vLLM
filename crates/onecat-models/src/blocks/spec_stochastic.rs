// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Shared Lossless Leviathan Stochastic Draft Sampling (INT8-QPN8 Top-32).
//
// Theorem 1 (Leviathan et al. 2023): drawing `d_s ~ q_s` from ANY discrete proposal `q_s`
// (here exact normalized Top-32 QPN8 draft logits filtered with the request's T/min_p/top_k/top_p
// and optional logit softcap) and verifying against target `p` with `accept w.p. min(1, p(d)/q(d))`,
// residual `norm(max(0, p - q))` preserves the EXACT target output distribution `p` with
// 0.000000 shift while lifting `T > 0` speculative acceptance across all V2 draft families:
//   - Autoregressive 1-step MTP (`Mistral5`, `Qwen4`/`Flash-Next`, `Qwen3.5/3.8`, `Gemma4`)
//   - Parallel-block DFlash2 (`Qwen4`, `Muse-Glimmer`, `Qwen3.8-27B`, `Inkling2`)
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::ptr;

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatLmHeadQpnDesc, OnecatStream,
    PinnedBuf, Session, device_query,
};

use crate::{DraftSamplingSpec, DraftTopKDist};

use super::UnifiedLmHead;

pub const STOCHASTIC_DRAFT_TOPK: usize = 32;
/// Matches `kQpn8TopkMaxM = 64` in `qpn8_lm_head_topk.cu`; larger batches are chunked transparently.
pub const STOCHASTIC_DRAFT_MAX_ROWS: usize = 64;
const DRAFT_SEED_DOMAIN: u64 = 0xD4AF_75EE_D000_0001;
const DRAFT_STEP_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Lazily allocated scratch for QPN8 Top-32 stochastic drafting (`<= 80 KiB` total).
pub struct SpecStochasticScratch {
    d_local_u32: DeviceBuffer,
    d_gather_u32: Option<DeviceBuffer>,
    h_gather_u32: PinnedBuf<u32>,
    h_next_tok: PinnedBuf<i32>,
    world_size: usize,
}

impl SpecStochasticScratch {
    fn alloc(sess: &Session, world_size: usize) -> Result<Self> {
        let ws = world_size.max(1);
        let local_u32s = STOCHASTIC_DRAFT_MAX_ROWS * STOCHASTIC_DRAFT_TOPK * 2;
        let gather_u32s = ws * local_u32s;
        Ok(Self {
            d_local_u32: sess.alloc_buffer(local_u32s * 4)?,
            d_gather_u32: if ws > 1 {
                Some(sess.alloc_buffer(gather_u32s * 4)?)
            } else {
                None
            },
            h_gather_u32: PinnedBuf::zeroed(gather_u32s)?,
            h_next_tok: PinnedBuf::filled(STOCHASTIC_DRAFT_MAX_ROWS, 0i32)?,
            world_size: ws,
        })
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn uniform_f32(seed: u64) -> f32 {
    let bits = (splitmix64(seed) >> 40) as u32;
    (bits as f32) * (1.0f32 / 16_777_216.0f32)
}

#[inline]
fn better_cand(va: f32, ia: i32, vb: f32, ib: i32) -> bool {
    (va > vb) || (va == vb && ia < ib)
}

/// Returns `true` when `lm_head` has a valid INT8-QPN8 weight compatible with
/// `lm_head_int8_qpn8_topk_sm70` for lossless stochastic drafting.
#[inline]
pub fn can_run_stochastic_qpn8(lm_head: &UnifiedLmHead) -> bool {
    let Some(pw8) = lm_head.qpn8_target() else {
        return false;
    };
    let n = pw8.n as usize;
    let k = lm_head.hidden_size as usize;
    lm_head.tp_size <= 16
        && n >= STOCHASTIC_DRAFT_TOPK
        && n.is_multiple_of(32)
        && k >= 128
        && k.is_multiple_of(128)
}

/// Returns `true` when this speculative round should run lossless stochastic drafting (`T > 0`).
#[inline]
pub fn should_run_stochastic_draft(
    materialize_logits: bool,
    draft_sampling: &[DraftSamplingSpec],
    lm_head: &UnifiedLmHead,
) -> bool {
    materialize_logits
        && !draft_sampling.is_empty()
        && draft_sampling.iter().any(|s| s.temperature > 0.0)
        && can_run_stochastic_qpn8(lm_head)
}

/// Initializes INT8-QPN8 (and optionally INT4-QPN4) copies of `lm_head` only when every TP rank
/// agrees via lockstep `all_gather` that free VRAM exceeds `needed + reserve_bytes`.
pub fn init_qpn8_qpn4_lockstep_if_headroom(
    sess: &Session,
    comm: Option<&Comm>,
    lm_head: &mut UnifiedLmHead,
    reserve_bytes: usize,
    allow_qpn4: bool,
    stream: OnecatStream,
) -> Result<()> {
    if !lm_head.is_active()
        || !lm_head.vocab_owned()
        || lm_head.qpn8_target().is_some()
        || lm_head.weight.as_fp16_ptr().is_none()
    {
        return Ok(());
    }
    let n = lm_head.vocab_local.max(0) as usize;
    let k = lm_head.hidden_size.max(0) as usize;
    if n < STOCHASTIC_DRAFT_TOPK || !n.is_multiple_of(32) || k < 128 || !k.is_multiple_of(128) {
        return Ok(());
    }
    let groups = k / 128;
    let qpn8_bytes = n * k + n * groups * 2;
    let qpn4_bytes = if allow_qpn4 {
        (n * k) / 2 + n * groups * 2
    } else {
        0
    };
    let live_free = device_query(sess.device_id())?.free_vram_bytes as usize;
    let local_q8_ok = i32::from(live_free >= qpn8_bytes.saturating_add(reserve_bytes));
    let local_q4_ok = i32::from(
        allow_qpn4
            && live_free
                >= qpn8_bytes
                    .saturating_add(qpn4_bytes)
                    .saturating_add(reserve_bytes),
    );
    let (all_q8_ok, all_q4_ok) = if lm_head.tp_size > 1
        && let Some(c) = comm
    {
        let tp = lm_head.tp_size;
        let d_local = sess.alloc_buffer(8)?;
        let d_gather = sess.alloc_buffer(tp * 8)?;
        d_local.copy_from_host_slice(&[local_q8_ok, local_q4_ok], stream)?;
        ops_comm::all_gather(
            c,
            DevicePtr::from_buf(&d_local),
            DeviceMutPtr::from_buf(&d_gather),
            2,
            OnecatDtype::ONECAT_DTYPE_INT32,
            stream,
        )?;
        let mut h = vec![0i32; tp * 2];
        d_gather.copy_to_host_slice(&mut h, stream)?;
        ops_mem::stream_sync(stream)?;
        let q8 = (0..tp).all(|r| h[r * 2] != 0);
        let q4 = (0..tp).all(|r| h[r * 2 + 1] != 0);
        (q8, q4)
    } else {
        (local_q8_ok != 0, local_q4_ok != 0)
    };
    if all_q8_ok {
        lm_head.init_qpn8_qpn4_heads(sess, all_q4_ok, stream)?;
        ops_mem::stream_sync(stream)?;
        lm_head.reconcile_optional_packs_lockstep(sess, comm, stream)?;
    }
    Ok(())
}

/// Merges `tp_size` sorted Top-32 shard slices for one row into a sorted global Top-32,
/// masks any padded vocabulary tail (`unpadded_vocab_size > 0`), optionally applies
/// `logit_softcap`, applies `(temperature, min_p, top_k, top_p)` filtering, normalizes to
/// exact sum `1.0`, and draws one draft token `d ~ q`.
#[allow(clippy::too_many_arguments)]
pub fn merge_filter_sample_draft_row(
    gathered: &[u32],
    tp_size: usize,
    num_rows: usize,
    row: usize,
    unpadded_vocab_size: i32,
    logit_softcap: Option<f32>,
    spec: DraftSamplingSpec,
    step: usize,
    out_ids: &mut [i32],
    out_probs: &mut [f32],
) -> i32 {
    let k = STOCHASTIC_DRAFT_TOPK;
    let rank_stride = num_rows * 2 * k;
    let mut cands: [(f32, i32); STOCHASTIC_DRAFT_TOPK] = [(f32::NEG_INFINITY, i32::MAX); 32];
    let mut cursors = [0usize; 16];
    let n_shards = tp_size.clamp(1, cursors.len());

    let mut n_valid = 0usize;
    for slot in cands.iter_mut().take(k) {
        let mut best_r: Option<(usize, f32, i32)> = None;
        for (r, cur) in cursors.iter_mut().enumerate().take(n_shards) {
            while *cur < k {
                let base = r * rank_stride;
                let v = f32::from_bits(gathered[base + row * k + *cur]);
                let id = gathered[base + num_rows * k + row * k + *cur] as i32;
                if id < 0
                    || id == i32::MAX
                    || !v.is_finite()
                    || v <= -1.0e38
                    || (unpadded_vocab_size > 0 && id >= unpadded_vocab_size)
                {
                    *cur += 1;
                    continue;
                }
                if best_r.is_none_or(|(_, bv, bi)| better_cand(v, id, bv, bi)) {
                    best_r = Some((r, v, id));
                }
                break;
            }
        }
        let Some((r, v, id)) = best_r else {
            break;
        };
        *slot = (v, id);
        cursors[r] += 1;
        n_valid += 1;
    }

    out_ids.fill(-1);
    out_probs.fill(0.0);
    if n_valid == 0 {
        out_ids[0] = 0;
        out_probs[0] = 1.0;
        return 0;
    }

    if let Some(cap) = logit_softcap.filter(|&c| c > 0.0 && c.is_finite()) {
        let inv_cap = cap.recip();
        for c in cands.iter_mut().take(n_valid) {
            c.0 = cap * (c.0 * inv_cap).tanh();
        }
    }

    let raw_inv_t = if spec.temperature > 0.0 {
        spec.temperature.recip()
    } else {
        1.0
    };
    let greedy = spec.temperature.is_nan()
        || spec.temperature <= 0.0
        || !raw_inv_t.is_finite()
        || spec.top_k == 1;
    if greedy {
        out_ids[0] = cands[0].1;
        out_probs[0] = 1.0;
        return cands[0].1;
    }

    let eff_k = if spec.top_k > 0 && (spec.top_k as usize) < n_valid {
        spec.top_k as usize
    } else {
        n_valid
    };
    let max_v = cands[0].0;
    let mut weights = [0.0f32; STOCHASTIC_DRAFT_TOPK];
    let mut sum_w = 0.0f32;
    for i in 0..eff_k {
        let mut w = ((cands[i].0 - max_v) * raw_inv_t).exp();
        if spec.min_p > 0.0 && i > 0 && w < spec.min_p {
            w = 0.0;
        }
        weights[i] = w;
        sum_w += w;
    }

    if spec.top_p > 0.0 && spec.top_p < 1.0 && sum_w > 0.0 {
        let inv_sum = sum_w.recip();
        let mut cum = 0.0f32;
        for i in 0..eff_k {
            if weights[i] <= 0.0 {
                continue;
            }
            let keep = i == 0
                || cum < spec.top_p
                || (cands[i].0 == cands[i - 1].0 && weights[i - 1] > 0.0);
            cum += weights[i] * inv_sum;
            if !keep {
                weights[i] = 0.0;
            }
        }
    }

    let mut filt_sum = 0.0f64;
    let mut kept = 0usize;
    for i in 0..eff_k {
        if weights[i] > 0.0 {
            out_ids[kept] = cands[i].1;
            out_probs[kept] = weights[i];
            filt_sum += weights[i] as f64;
            kept += 1;
        }
    }
    if filt_sum <= 0.0 || kept == 0 {
        out_ids[0] = cands[0].1;
        out_probs[0] = 1.0;
        return cands[0].1;
    }

    let inv_filt = 1.0 / filt_sum;
    for p in out_probs.iter_mut().take(kept) {
        *p = ((*p as f64) * inv_filt) as f32;
    }

    let draw_seed =
        (spec.seed ^ DRAFT_SEED_DOMAIN).wrapping_add((step as u64).wrapping_mul(DRAFT_STEP_MIX));
    let u = uniform_f32(draw_seed);
    let mut acc = 0.0f32;
    let mut chosen = out_ids[kept - 1];
    for i in 0..kept {
        acc += out_probs[i];
        if u < acc {
            chosen = out_ids[i];
            break;
        }
    }
    chosen
}

#[allow(clippy::too_many_arguments)]
fn sample_qpn8_chunk(
    scratch: &mut Option<SpecStochasticScratch>,
    sess: &Session,
    comm: Option<&Comm>,
    lm_head: &UnifiedLmHead,
    lm_input: DevicePtr,
    chunk_rows: usize,
    row_meta: impl Fn(usize) -> (usize, DraftSamplingSpec, usize),
    logit_softcap: Option<f32>,
    out_tok_dev: DeviceMutPtr,
    dist: &mut DraftTopKDist,
    stream: OnecatStream,
) -> Result<()> {
    ensure!(
        chunk_rows > 0 && chunk_rows <= STOCHASTIC_DRAFT_MAX_ROWS,
        "chunk_rows {chunk_rows} out of 1..={STOCHASTIC_DRAFT_MAX_ROWS}"
    );
    let tp = lm_head.tp_size.max(1);
    let sharded = lm_head.is_sharded();
    let active_tp = if sharded { tp } else { 1 };
    let pw8 = lm_head
        .qpn8_target()
        .ok_or_else(|| anyhow::anyhow!("QPN8 target head missing for stochastic drafting"))?;
    let (codes_ptr, scales_ptr, vocab_local, vocab_offset) = (
        pw8.codes.as_ptr(),
        pw8.scales_f16.as_ptr(),
        pw8.n,
        lm_head.vocab_offset,
    );
    let (hidden, rank, unpadded) = (
        lm_head.hidden_size,
        lm_head.rank,
        lm_head.unpadded_vocab_size,
    );

    if scratch.as_ref().is_none_or(|s| s.world_size != active_tp) {
        *scratch = Some(SpecStochasticScratch::alloc(sess, active_tp)?);
    }
    let st = scratch
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("SpecStochasticScratch uninitialized"))?;

    let k_top = STOCHASTIC_DRAFT_TOPK;
    let vals_u32 = chunk_rows * k_top;
    let local_u32s = vals_u32 * 2;
    let compute_local = sharded || rank == 0;
    if compute_local {
        let desc = OnecatLmHeadQpnDesc {
            input: lm_input.as_ptr(),
            codes: codes_ptr,
            scales_f16: scales_ptr,
            fp16_weight: ptr::null(),
            out_vals: st.d_local_u32.as_mut_ptr() as *mut f32,
            out_ids: DeviceMutPtr::from_buf_offset(&st.d_local_u32, vals_u32 * 4)
                .as_typed_mut_ptr::<i32>(),
            m: chunk_rows as i32,
            n: vocab_local,
            k: hidden,
            vocab_offset,
            unpadded_vocab_size: unpadded,
            ..Default::default()
        };
        ops_lm_head::lm_head_int8_qpn8_topk_sm70(&desc, k_top as i32, stream)?;
    }

    if sharded || rank == 0 {
        let gather_u32s = active_tp * local_u32s;
        let gather_buf = if active_tp > 1 {
            let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
            let dst = st
                .d_gather_u32
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing d_gather_u32"))?;
            ops_comm::all_gather(
                c,
                DevicePtr::from_buf(&st.d_local_u32),
                DeviceMutPtr::from_buf(dst),
                local_u32s,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            dst
        } else {
            &st.d_local_u32
        };

        gather_buf.copy_to_host_slice(&mut st.h_gather_u32[..gather_u32s], stream)?;
        ops_mem::stream_sync(stream)?;

        let host_slice = &st.h_gather_u32[..gather_u32s];
        for r in 0..chunk_rows {
            let (dist_slot, spec, step) = row_meta(r);
            let off = dist_slot * k_top;
            let tok = merge_filter_sample_draft_row(
                host_slice,
                active_tp,
                chunk_rows,
                r,
                unpadded,
                logit_softcap,
                spec,
                step,
                &mut dist.ids[off..off + k_top],
                &mut dist.probs[off..off + k_top],
            );
            dist.draft_tokens[dist_slot] = tok;
            st.h_next_tok[r] = tok;
        }
        ops_mem::memcpy_h2d_slice_async(out_tok_dev, &st.h_next_tok[..chunk_rows], stream)?;
    }

    if !sharded && tp > 1 {
        let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 replicated draft requires Comm"))?;
        ops_comm::broadcast(c, out_tok_dev, chunk_rows * 4, 0, stream)?;
    }
    Ok(())
}

/// Autoregressive 1-step stochastic draft sampling (`actual_b` sequences at speculative `step`).
/// Projects `lm_input [actual_b, hidden]` through QPN8 Top-32, merges across TP ranks, filters by
/// `specs`, writes `(d_step, q_step)` into `dist`, and uploads `d_step` into `out_tok_dev`.
#[allow(clippy::too_many_arguments)]
pub fn sample_qpn8_draft_step(
    scratch: &mut Option<SpecStochasticScratch>,
    sess: &Session,
    comm: Option<&Comm>,
    lm_head: &UnifiedLmHead,
    lm_input: DevicePtr,
    specs: &[DraftSamplingSpec],
    actual_b: usize,
    k_steps: usize,
    step: usize,
    logit_softcap: Option<f32>,
    out_tok_dev: DeviceMutPtr,
    dist: &mut DraftTopKDist,
    stream: OnecatStream,
) -> Result<()> {
    ensure!(
        specs.len() >= actual_b,
        "draft_sampling len {} < actual_b {actual_b}",
        specs.len()
    );
    let row_bytes = (lm_head.hidden_size as usize) * 2;
    let mut off = 0usize;
    while off < actual_b {
        let chunk = (actual_b - off).min(STOCHASTIC_DRAFT_MAX_ROWS);
        sample_qpn8_chunk(
            scratch,
            sess,
            comm,
            lm_head,
            lm_input.byte_add(off * row_bytes),
            chunk,
            |r| {
                let b = off + r;
                (b * k_steps + step, specs[b], step)
            },
            logit_softcap,
            out_tok_dev.byte_add(off * 4),
            dist,
            stream,
        )?;
        off += chunk;
    }
    Ok(())
}

/// Parallel-block stochastic draft sampling for DFlash2 (`actual_b * active_k` mask positions in
/// row-major `[seq, step]` order). Projects `mask_hidden` in `<= 64`-row QPN8 Top-32 chunks,
/// draws exact filtered `q_s`, uploads sampled draft IDs into `out_draft_ids_dev`, and returns
/// the populated `DraftTopKDist` for exact Leviathan verification.
#[allow(clippy::too_many_arguments)]
pub fn sample_qpn8_draft_parallel(
    scratch: &mut Option<SpecStochasticScratch>,
    sess: &Session,
    comm: Option<&Comm>,
    lm_head: &UnifiedLmHead,
    mask_hidden: DevicePtr,
    specs: &[DraftSamplingSpec],
    actual_b: usize,
    active_k: usize,
    logit_softcap: Option<f32>,
    out_draft_ids_dev: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<DraftTopKDist> {
    ensure!(
        specs.len() >= actual_b,
        "draft_sampling len {} < actual_b {actual_b}",
        specs.len()
    );
    let total_rows = actual_b * active_k;
    let mut dist = DraftTopKDist {
        draft_tokens: vec![0i32; total_rows],
        ids: vec![-1i32; total_rows * STOCHASTIC_DRAFT_TOPK],
        probs: vec![0.0f32; total_rows * STOCHASTIC_DRAFT_TOPK],
        top_k: STOCHASTIC_DRAFT_TOPK,
    };
    let row_bytes = (lm_head.hidden_size as usize) * 2;
    let mut off = 0usize;
    while off < total_rows {
        let chunk = (total_rows - off).min(STOCHASTIC_DRAFT_MAX_ROWS);
        sample_qpn8_chunk(
            scratch,
            sess,
            comm,
            lm_head,
            mask_hidden.byte_add(off * row_bytes),
            chunk,
            |r| {
                let flat = off + r;
                let seq = flat / active_k;
                let step = flat % active_k;
                (flat, specs[seq], step)
            },
            logit_softcap,
            out_draft_ids_dev.byte_add(off * 4),
            &mut dist,
            stream,
        )?;
        off += chunk;
    }
    Ok(dist)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_gathered(tp: usize, num_rows: usize) -> Vec<u32> {
        let k = STOCHASTIC_DRAFT_TOPK;
        let mut g = vec![f32::NEG_INFINITY.to_bits(); tp * num_rows * 2 * k];
        for r in 0..tp {
            let base = r * num_rows * 2 * k;
            for i in 0..(num_rows * k) {
                g[base + num_rows * k + i] = (-1i32) as u32;
            }
        }
        g
    }

    #[test]
    fn merge_filter_sample_draft_row_merges_tp4_and_normalizes_exact() {
        let k = STOCHASTIC_DRAFT_TOPK;
        let tp = 4;
        let mut gathered = empty_gathered(tp, 1);
        gathered[0] = 10.0f32.to_bits();
        gathered[k] = 5u32;
        gathered[1] = 8.0f32.to_bits();
        gathered[k + 1] = 7u32;
        let b2 = 2 * 2 * k;
        gathered[b2] = 9.5f32.to_bits();
        gathered[b2 + k] = 200u32;
        gathered[b2 + 1] = 2.0f32.to_bits();
        gathered[b2 + k + 1] = 201u32;

        let spec = DraftSamplingSpec {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.005,
            seed: 42,
        };
        let mut ids = [-1i32; STOCHASTIC_DRAFT_TOPK];
        let mut probs = [0.0f32; STOCHASTIC_DRAFT_TOPK];
        let tok = merge_filter_sample_draft_row(
            &gathered, tp, 1, 0, 0, None, spec, 0, &mut ids, &mut probs,
        );
        assert_eq!(&ids[..3], &[5, 200, 7]);
        assert_eq!(ids[3], -1);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum={sum}");
        assert!(ids[..3].contains(&tok));
    }

    #[test]
    fn merge_filter_masks_unpadded_vocab_and_applies_softcap() {
        let k = STOCHASTIC_DRAFT_TOPK;
        let mut gathered = empty_gathered(1, 1);
        // Candidate 0 is padded tail id=1000 (>= unpadded 512) and must be masked out.
        gathered[0] = 50.0f32.to_bits();
        gathered[k] = 1000u32;
        gathered[1] = 60.0f32.to_bits();
        gathered[k + 1] = 12u32;
        gathered[2] = 30.0f32.to_bits();
        gathered[k + 2] = 34u32;

        let spec = DraftSamplingSpec {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            min_p: 0.0,
            seed: 99,
        };
        let mut ids = [-1i32; STOCHASTIC_DRAFT_TOPK];
        let mut probs = [0.0f32; STOCHASTIC_DRAFT_TOPK];
        let tok = merge_filter_sample_draft_row(
            &gathered,
            1,
            1,
            0,
            512,
            Some(30.0),
            spec,
            1,
            &mut ids,
            &mut probs,
        );
        assert_eq!(&ids[..2], &[12, 34]);
        assert_eq!(ids[2], -1);
        assert!((probs[0] + probs[1] - 1.0).abs() < 1e-6);
        // With softcap=30: tanh(2)*30=28.92 vs tanh(1)*30=22.85 -> non-trivial p[1] > 0.002!
        assert!(probs[1] > 0.001, "expected softcap mass, got {}", probs[1]);
        assert!(tok == 12 || tok == 34);
    }

    #[test]
    fn merge_filter_greedy_returns_top1_delta_distribution() {
        let k = STOCHASTIC_DRAFT_TOPK;
        let mut gathered = empty_gathered(1, 1);
        gathered[0] = 7.5f32.to_bits();
        gathered[k] = 42u32;
        gathered[1] = 7.4f32.to_bits();
        gathered[k + 1] = 43u32;
        let spec = DraftSamplingSpec {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 7,
        };
        let mut ids = [-1i32; STOCHASTIC_DRAFT_TOPK];
        let mut probs = [0.0f32; STOCHASTIC_DRAFT_TOPK];
        let tok = merge_filter_sample_draft_row(
            &gathered, 1, 1, 0, 0, None, spec, 0, &mut ids, &mut probs,
        );
        assert_eq!(tok, 42);
        assert_eq!(ids[0], 42);
        assert_eq!(probs[0], 1.0);
        assert_eq!(ids[1], -1);
    }
}
