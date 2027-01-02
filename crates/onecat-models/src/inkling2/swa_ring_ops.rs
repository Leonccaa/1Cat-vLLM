// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Pure block-range arithmetic and D2D block-copy helpers for SwaRingManager.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream};

use crate::blocks::PagedKvArena;

#[inline]
pub(crate) fn live_tail_block_range(
    seq_len: usize,
    window: usize,
    block_size: usize,
    max_tail_blocks: usize,
) -> Result<(usize, usize)> {
    if seq_len == 0 || block_size == 0 || max_tail_blocks == 0 {
        return Ok((0, 0));
    }
    let hi_blk = seq_len.div_ceil(block_size);
    let lo_tok = seq_len.saturating_sub(window);
    let lo_blk = lo_tok / block_size;
    let needed = hi_blk.saturating_sub(lo_blk);
    if needed > max_tail_blocks {
        bail!(
            "SwaRingManager::live_tail_block_range: undersized tail arena (needed={needed} > max_tail_blocks={max_tail_blocks}, seq_len={seq_len}, window={window}, block_size={block_size})"
        );
    }
    Ok((hi_blk.saturating_sub(needed), needed))
}

/// Splits a `[start_blk .. end_blk)` logical block range into at most 2 contiguous physical
#[inline]
pub(crate) fn ring_tail_runs(
    ring_base: usize,
    ring_blocks: usize,
    start_blk: usize,
    count: usize,
) -> [(usize, usize, usize); 2] {
    if count == 0 || ring_blocks == 0 {
        return [(0, 0, 0), (0, 0, 0)];
    }
    let ring_off = start_blk % ring_blocks;
    let first = count.min(ring_blocks - ring_off);
    let second = count - first;
    [(ring_base + ring_off, 0, first), (ring_base, first, second)]
}

/// Copies the runs of one tail across every layer, all of it in one launch or two. A run is `(src block, dst
/// block, blocks)`.
pub(crate) fn copy_kv_runs_d2d(
    src: &PagedKvArena,
    dst: &PagedKvArena,
    runs: [(usize, usize, usize); 2],
    stream: OnecatStream,
) -> Result<()> {
    let mut spans = Vec::with_capacity(src.layers.len() * 8);
    let mut add = |to: &DeviceBuffer, from: &DeviceBuffer, to_block: usize, of_block: usize| {
        for (src_blk, dst_blk, blocks) in runs {
            if blocks * of_block > 0 {
                spans.push((
                    DeviceMutPtr::from_buf_offset(to, dst_blk * to_block),
                    DevicePtr::from_buf_offset(from, src_blk * of_block),
                    blocks * of_block,
                ));
            }
        }
    };
    let [to_data, of_data] = [dst.data_bytes_per_block, src.data_bytes_per_block];
    let [to_scale, of_scale] = [dst.scale_bytes_per_block, src.scale_bytes_per_block];
    for (sl, dl) in src.layers.iter().zip(dst.layers.iter()) {
        add(&dl.k_cache, &sl.k_cache, to_data, of_data);
        add(&dl.v_cache, &sl.v_cache, to_data, of_data);
        if let (Some(sk), Some(dk)) = (sl.k_scales.as_ref(), dl.k_scales.as_ref()) {
            add(dk, sk, to_scale, of_scale);
        }
        if let (Some(sv), Some(dv)) = (sl.v_scales.as_ref(), dl.v_scales.as_ref()) {
            add(dv, sv, to_scale, of_scale);
        }
    }
    ops_mem::copy_spans_async(&spans, stream)
}

/// Uploads only the SWA block-table rows `[lo, hi)` that changed ring (a row is
/// `max_blocks_per_seq` entries, 256 KiB at a 1M-token context).
pub(crate) fn upload_bt_rows(
    d_block_table: &DeviceBuffer,
    h_block_table: &[i32],
    rows: Option<(usize, usize)>,
    stride: usize,
    stream: OnecatStream,
) -> Result<()> {
    let Some((lo, hi)) = rows else {
        return Ok(());
    };
    if hi <= lo {
        return Ok(());
    }
    ops_mem::memcpy_h2d_slice_async(
        DeviceMutPtr::from_buf_offset(d_block_table, lo * stride * 4),
        &h_block_table[lo * stride..hi * stride],
        stream,
    )?;
    Ok(())
}
