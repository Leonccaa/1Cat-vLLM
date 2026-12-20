// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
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

/// Copies `num_blks` contiguous blocks across every layer from `src[src_blk..]` to `dst[dst_blk..]`.
pub(crate) fn copy_kv_blocks_d2d(
    src: &PagedKvArena,
    src_blk: usize,
    dst: &PagedKvArena,
    dst_blk: usize,
    num_blks: usize,
    stream: OnecatStream,
) -> Result<()> {
    if num_blks == 0 {
        return Ok(());
    }
    let data_bytes = num_blks * src.data_bytes_per_block;
    let scale_bytes = num_blks * src.scale_bytes_per_block;
    let src_data_off = src_blk * src.data_bytes_per_block;
    let dst_data_off = dst_blk * dst.data_bytes_per_block;
    let src_scale_off = src_blk * src.scale_bytes_per_block;
    let dst_scale_off = dst_blk * dst.scale_bytes_per_block;
    for (sl, dl) in src.layers.iter().zip(dst.layers.iter()) {
        if data_bytes > 0 {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dl.k_cache, dst_data_off),
                DevicePtr::from_buf_offset(&sl.k_cache, src_data_off),
                data_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dl.v_cache, dst_data_off),
                DevicePtr::from_buf_offset(&sl.v_cache, src_data_off),
                data_bytes,
                stream,
            )?;
        }
        if scale_bytes > 0
            && let (Some(sk), Some(dk)) = (sl.k_scales.as_ref(), dl.k_scales.as_ref())
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dk, dst_scale_off),
                DevicePtr::from_buf_offset(sk, src_scale_off),
                scale_bytes,
                stream,
            )?;
        }
        if scale_bytes > 0
            && let (Some(sv), Some(dv)) = (sl.v_scales.as_ref(), dl.v_scales.as_ref())
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dv, dst_scale_off),
                DevicePtr::from_buf_offset(sv, src_scale_off),
                scale_bytes,
                stream,
            )?;
        }
    }
    Ok(())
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
