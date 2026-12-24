// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Rank-lockstep collective warmup before CUDA Graph capture.

use std::sync::atomic::Ordering;

use anyhow::Result;
use onecat_models::ModelRunner;
use onecat_ops::{OnecatStream, stream_sync};

use super::RankCtx;

pub(super) fn warmup(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    stream: OnecatStream,
) -> Result<()> {
    // Eagerly initialize rank-lockstep P2P collective pools before concurrent Mini-PD lanes.
    // Wake reuses RankCtx. Join after the previous generation, clear its abort, then join again
    // before any rank starts the new warmup generation.
    ctx.graph_barrier.wait();
    ctx.graph_abort.store(false, Ordering::Release);
    ctx.graph_barrier.wait();
    let warmup_res = runner.warmup_comm_lockstep(
        &ctx.sess,
        ctx.comm.as_ref(),
        stream,
        &ctx.graph_barrier,
        &ctx.graph_abort,
    );
    if warmup_res.is_err() {
        ctx.graph_abort.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();
    if ctx.graph_abort.load(Ordering::Acquire) {
        return match warmup_res {
            Err(e) => Err(e),
            Ok(()) => Err(anyhow::anyhow!("peer rank failed during collective warmup")),
        };
    }
    warmup_res?;
    let sync_res = stream_sync(stream);
    if sync_res.is_err() {
        ctx.graph_abort.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();
    if ctx.graph_abort.load(Ordering::Acquire) {
        return match sync_res {
            Err(e) => Err(e.into()),
            Ok(()) => Err(anyhow::anyhow!(
                "peer rank failed during post-warmup stream sync"
            )),
        };
    }
    sync_res?;
    Ok(())
}
