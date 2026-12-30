// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Per-step PP profiling log and the host readbacks of stage outputs.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, Event, OnecatStream, stream_sync};
use tracing::info;

use super::stage_worker::PinnedI32Buf;
use super::wire::PpStepWire;

#[inline]
pub(super) fn pp_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("ONECAT_PP_PROFILE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

static PP_PROF_COUNT: AtomicU64 = AtomicU64::new(0);

pub(super) fn log_pp_prof(
    kind: &'static str,
    step: &PpStepWire,
    ts: [Option<Instant>; 4],
    every: u64,
) {
    if let [Some(t0), Some(tp), Some(tr), Some(tf)] = ts {
        let cnt = PP_PROF_COUNT.fetch_add(1, Ordering::Relaxed);
        if every <= 1 || cnt.is_multiple_of(every) {
            let now = Instant::now();
            info!(
                kind,
                num_seqs = step.input.num_seqs,
                num_tokens = step.input.num_tokens,
                max_kv = step.input.max_kv_len,
                prep_ms = format_args!("{:.2}", tp.duration_since(t0).as_secs_f64() * 1e3),
                recv_ms = format_args!("{:.2}", tr.duration_since(tp).as_secs_f64() * 1e3),
                fwd_ms = format_args!("{:.2}", tf.duration_since(tr).as_secs_f64() * 1e3),
                tail_ms = format_args!("{:.2}", now.duration_since(tf).as_secs_f64() * 1e3),
                tot_ms = format_args!("{:.2}", now.duration_since(t0).as_secs_f64() * 1e3),
                "PP_PROF stage"
            );
        }
    }
}

pub(super) fn read_dev_i32_event(
    dev: &DeviceBuffer,
    pinned: &mut PinnedI32Buf,
    n: usize,
    stream: OnecatStream,
    ev_ready: &Event,
) -> Result<Vec<i32>> {
    let mut out = vec![0i32; n];
    if n <= pinned.len {
        let dst = &mut pinned.as_mut_slice()[..n];
        dev.copy_to_host_slice(dst, stream)?;
        ev_ready.record(stream)?;
        ev_ready.sync()?;
        out.copy_from_slice(dst);
    } else {
        dev.copy_to_host_slice(&mut out, stream)?;
        stream_sync(stream)?;
    }
    Ok(out)
}

pub(super) fn read_dev_i32(
    dev: &DeviceBuffer,
    pinned: &mut PinnedI32Buf,
    n: usize,
    stream: OnecatStream,
) -> Result<Vec<i32>> {
    let mut out = vec![0i32; n];
    if n <= pinned.len {
        let dst = &mut pinned.as_mut_slice()[..n];
        dev.copy_to_host_slice(dst, stream)?;
        stream_sync(stream)?;
        out.copy_from_slice(dst);
    } else {
        dev.copy_to_host_slice(&mut out, stream)?;
        stream_sync(stream)?;
    }
    Ok(out)
}
