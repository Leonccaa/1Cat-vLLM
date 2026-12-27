// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Serialized TP lockstep VRAM warmup phases for Mistral 5 (NemoChonk).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session, device_query};

use crate::LinearWeight;

use super::m8_pack::{
    MIN_FREE_AFTER_STATIC_M8, estimate_static_m8_bytes, has_static_m8, pack_m8_pair,
    pack_m8_single, pack_m8_triple, pack_mistral5_static_m8_unchecked,
};
use super::types::{
    DownProjRepCache, Mistral5FfnWeights, Mistral5LatentMoEWeights, Mistral5Rank, StaticM8Dims,
};
use super::{MIN_FREE_AFTER_DOWN_REP, estimate_down_rep_bytes, qpn8_qpn4_bytes};

/// Runs one warmup phase without allowing an early error return to strand peers at a later
/// barrier. The post-phase barrier also covers Rust drops during closure unwinding.
pub(super) fn lockstep_phase<T>(
    barrier: &Barrier,
    abort: &AtomicBool,
    phase: impl FnOnce() -> Result<T>,
) -> Result<T> {
    barrier.wait();
    let result = phase();
    if result.is_err() {
        abort.store(true, Ordering::Release);
    }
    barrier.wait();
    // Fixed schedule: every rank executes this barrier on success and failure.
    barrier.wait();
    if abort.load(Ordering::Acquire) {
        return match result {
            Err(e) => Err(e),
            Ok(value) => {
                drop(value);
                Err(anyhow::anyhow!("peer rank failed during Mistral5 warmup"))
            }
        };
    }
    result
}

/// Synchronizes `[pre_kv_free, live_free, req_a, req_b, floor]` across all TP ranks via
/// `all_gather`, returning global `(min_pre, min_live, max_a, max_b, max_floor)` so optional
/// VRAM-gated allocations (QPN8/QPN4 LM-head, static M8 packs) decide in 100% lockstep.
pub(super) fn comm_sync_vram_bounds(
    sess: &Session,
    comm: Option<&Comm>,
    tp_size: usize,
    local: [usize; 5],
    stream: OnecatStream,
    barrier: &Barrier,
    abort: &AtomicBool,
) -> Result<[usize; 5]> {
    if tp_size <= 1 {
        return Ok(local);
    }
    let Some(comm_ref) = comm else {
        return Ok(local);
    };
    // Fixed four-phase schedule: preceding work, preparation, collective/D2H, then destruction.
    // Every rank executes every barrier on both success and failure.
    barrier.wait();
    let send = local.map(|v| v as u64);
    let msg_bytes = std::mem::size_of_val(&send);
    let prep = (|| -> Result<_> {
        let d_in = sess.alloc_buffer(msg_bytes)?;
        let d_out = sess.alloc_buffer(tp_size * msg_bytes)?;
        d_in.copy_from_host_slice(&send, stream)?;
        Ok((d_in, d_out))
    })();
    if prep.is_err() {
        abort.store(true, Ordering::Release);
    }
    barrier.wait();
    let mut buffers = None;
    let mut prep_error = None;
    match prep {
        Ok((d_in, d_out)) => buffers = Some((d_in, d_out)),
        Err(e) => prep_error = Some(e),
    }
    let mut gather_error = None;
    let mut gathered = Vec::new();
    if !abort.load(Ordering::Acquire)
        && let Some((d_in, d_out)) = &buffers
    {
        let gather = (|| -> Result<Vec<u64>> {
            ops_comm::all_gather(
                comm_ref,
                DevicePtr::from_buf(d_in),
                DeviceMutPtr::from_buf(d_out),
                msg_bytes,
                OnecatDtype::ONECAT_DTYPE_UINT8,
                stream,
            )?;
            let mut values = vec![0u64; tp_size * 5];
            d_out.copy_to_host_slice(&mut values, stream)?;
            ops_mem::stream_sync(stream)?;
            Ok(values)
        })();
        match gather {
            Ok(values) => gathered = values,
            Err(e) => {
                abort.store(true, Ordering::Release);
                gather_error = Some(e);
            }
        }
    }
    barrier.wait();
    // No peer may enter QPN/static-M8 allocation or graph capture until every rank has finished
    // these cudaFree calls (including partial preparation cleanup on the error path).
    drop(buffers);
    barrier.wait();
    if abort.load(Ordering::Acquire) {
        if let Some(e) = prep_error {
            return Err(e);
        }
        if let Some(e) = gather_error {
            return Err(e);
        }
        return Err(anyhow::anyhow!(
            "peer rank failed during VRAM synchronization"
        ));
    }
    let mut out = send;
    for chunk in gathered.chunks_exact(5) {
        out[0] = out[0].min(chunk[0]);
        out[1] = out[1].min(chunk[1]);
        out[2] = out[2].max(chunk[2]);
        out[3] = out[3].max(chunk[3]);
        out[4] = out[4].max(chunk[4]);
    }
    Ok(out.map(|v| v as usize))
}

pub(super) fn warmup_mistral5_lockstep(
    rank: &mut Mistral5Rank,
    sess: &Session,
    comm: Option<&Comm>,
    stream: OnecatStream,
    barrier: &Barrier,
    abort: &AtomicBool,
) -> Result<()> {
    let tp = rank.shared.ctx.tp_size;
    let Some(comm_ref) = comm.filter(|_| tp > 1) else {
        rank.lm_head
            .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        if rank.lm_head.is_sharded() || rank.mtp.is_some() {
            let _ = rank.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        return Ok(());
    };

    lockstep_phase(barrier, abort, || {
        rank.lm_head
            .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        if rank.lm_head.is_sharded() || rank.mtp.is_some() {
            let _ = rank.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    })?;

    // Cross-rank lockstep `down_rep_cache` init (all TP ranks sync global min free VRAM so
    // tight-VRAM setups skip `down_rep_cache` consistently instead of OOMing during warmup).
    let sh = &rank.shared;
    let latent_dim = sh.moe_latent_dim.max(0) as usize;
    let latent_local = sh.moe_latent_local.max(0) as usize;
    let hidden = sh.ctx.hidden_size.max(0) as usize;
    let per_layer_bytes = latent_dim.saturating_mul(hidden).saturating_mul(2);
    let moe_count = sh
        .weights
        .blocks
        .iter()
        .filter(|b| matches!(b.ffn, Mistral5FfnWeights::LatentMoE(_)))
        .count()
        + usize::from(sh.weights.mtp.is_some());
    let down_rep_est = estimate_down_rep_bytes(
        moe_count,
        latent_dim,
        sh.num_experts.max(1) as usize,
        sh.shared_inter_local.max(1) as usize,
        hidden,
    );
    let live_free_down = lockstep_phase(barrier, abort, || {
        Ok(device_query(sess.device_id())?.free_vram_bytes as usize)
    })?;
    let [min_pre_down, min_live_down, max_down_est, _, max_floor_down] = comm_sync_vram_bounds(
        sess,
        Some(comm_ref),
        tp,
        [
            rank.pre_kv_free_bytes,
            live_free_down,
            down_rep_est,
            0,
            rank.warmup_floor_bytes,
        ],
        stream,
        barrier,
        abort,
    )?;
    let allow_down_rep = per_layer_bytes > 0
        && down_rep_est > 0
        && min_pre_down >= max_down_est.saturating_add(MIN_FREE_AFTER_DOWN_REP)
        && min_live_down >= max_down_est.saturating_add(max_floor_down);
    lockstep_phase(barrier, abort, || {
        if allow_down_rep {
            let gather_one = |moe: &Mistral5LatentMoEWeights| -> Result<()> {
                if moe.down_rep_cache.get().is_some() {
                    return Ok(());
                }
                if let LinearWeight::Fp16 { weight, n, k } = moe.down_proj
                    && (n as usize) == latent_local
                    && (k as usize) == hidden
                {
                    let dst = sess.alloc_buffer(per_layer_bytes)?;
                    ops_comm::all_gather(
                        comm_ref,
                        weight,
                        DeviceMutPtr::from_buf(&dst),
                        latent_local * hidden,
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                    let down_gate_shared_m8 = if let LinearWeight::Fp16 {
                        weight: sw1_w,
                        n: sw1_n,
                        k: sw1_k,
                    } = moe.shared_w1
                        && sw1_k == (hidden as i32)
                    {
                        pack_m8_triple(
                            sess,
                            DevicePtr::from_buf(&dst),
                            latent_dim as i32,
                            moe.gate_weight,
                            sh.num_experts,
                            sw1_w,
                            sw1_n,
                            hidden as i32,
                            stream,
                        )?
                    } else {
                        None
                    };
                    let down_gate_m8 = if down_gate_shared_m8.is_none() {
                        pack_m8_pair(
                            sess,
                            DevicePtr::from_buf(&dst),
                            latent_dim as i32,
                            moe.gate_weight,
                            sh.num_experts,
                            hidden as i32,
                            stream,
                        )?
                    } else {
                        None
                    };
                    let rep_m8 = if down_gate_shared_m8.is_none() && down_gate_m8.is_none() {
                        pack_m8_single(
                            sess,
                            DevicePtr::from_buf(&dst),
                            latent_dim as i32,
                            hidden as i32,
                            stream,
                        )?
                    } else {
                        None
                    };
                    let _ = moe.down_rep_cache.set(DownProjRepCache {
                        rep: dst,
                        rep_m8,
                        down_gate_m8,
                        down_gate_shared_m8,
                    });
                }
                Ok(())
            };
            for block in &sh.weights.blocks {
                if let Mistral5FfnWeights::LatentMoE(ref moe) = block.ffn {
                    gather_one(moe)?;
                }
            }
            if let Some(ref mtp_w) = sh.weights.mtp {
                gather_one(&mtp_w.moe)?;
            }
            ops_mem::stream_sync(stream)?;
        }
        Ok(())
    })?;

    // Cross-rank lockstep QPN8/QPN4 LM-head init (all TP ranks sync global min free VRAM).
    const TWO_GIB: usize = 2 * 1024 * 1024 * 1024;
    let (qpn8_b, qpn4_b) = if rank.lm_head.is_active()
        && rank.lm_head.qpn8_target().is_none()
        && rank.shared.weights.lm_head_weight.as_fp16_ptr().is_some()
    {
        qpn8_qpn4_bytes(rank.shared.weights.vocab_local, rank.shared.ctx.hidden_size)
    } else {
        (0, 0)
    };
    let live_free = lockstep_phase(barrier, abort, || {
        Ok(device_query(sess.device_id())?.free_vram_bytes as usize)
    })?;
    let down_rep_used = if allow_down_rep { down_rep_est } else { 0 };
    let [min_pre, min_live, max_q8, max_q4_tot, max_floor] = comm_sync_vram_bounds(
        sess,
        Some(comm_ref),
        tp,
        [
            rank.pre_kv_free_bytes.saturating_sub(down_rep_used),
            live_free,
            qpn8_b,
            qpn8_b.saturating_add(qpn4_b),
            rank.warmup_floor_bytes,
        ],
        stream,
        barrier,
        abort,
    )?;
    lockstep_phase(barrier, abort, || {
        if qpn8_b > 0
            && min_pre >= max_q8.saturating_add(TWO_GIB)
            && min_live >= max_q8.saturating_add(max_floor)
        {
            let enable_qpn4 = qpn4_b > 0
                && min_pre >= max_q4_tot.saturating_add(TWO_GIB)
                && min_live >= max_q4_tot.saturating_add(max_floor);
            rank.lm_head
                .init_qpn8_qpn4_heads(sess, enable_qpn4, stream)?;
            ops_mem::stream_sync(stream)?;
        }
        Ok(())
    })?;

    // Cross-rank lockstep static M8 weight packing (all TP ranks sync global min free VRAM).
    let m8_dims = StaticM8Dims::from_shared(&rank.shared);
    let m8_est = if has_static_m8(&rank.shared.weights) {
        0
    } else {
        estimate_static_m8_bytes(&rank.shared.weights, m8_dims)
    };
    let live_after_qpn = lockstep_phase(barrier, abort, || {
        Ok(device_query(sess.device_id())?.free_vram_bytes as usize)
    })?;
    let [min_pre_m8, min_live_m8, max_est_m8, _, max_floor_m8] = comm_sync_vram_bounds(
        sess,
        Some(comm_ref),
        tp,
        [
            rank.pre_kv_free_bytes,
            live_after_qpn,
            m8_est,
            0,
            rank.warmup_floor_bytes,
        ],
        stream,
        barrier,
        abort,
    )?;
    lockstep_phase(barrier, abort, || {
        if max_est_m8 > 0
            && min_pre_m8 >= max_est_m8.saturating_add(MIN_FREE_AFTER_STATIC_M8)
            && min_live_m8 >= max_est_m8.saturating_add(max_floor_m8)
            && let Some(shared_mut) = Arc::get_mut(&mut rank.shared)
        {
            pack_mistral5_static_m8_unchecked(sess, &mut shared_mut.weights, m8_dims, stream)?;
        }
        Ok(())
    })
}
