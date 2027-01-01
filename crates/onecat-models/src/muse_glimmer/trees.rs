// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Muse Glimmer: trees of drafts over its caches (pure safe Rust).

use anyhow::Result;
use onecat_ops::{DeviceMutPtr, OnecatKvCodec, OnecatStream, Session, device_query};

use crate::blocks::PagedKvArena;
use crate::blocks::SharedDFlash2Engine;
use crate::blocks::dflash2::ctx_kv::dflash2_paged_kv_block_strides;
use crate::blocks::draft_tree::{CacheLayer, DraftTree};
use crate::inkling2::swa_ring::SwaRingManager;

use super::types::MuseGlimmerLayerWeights;

/// Room for trees if the attention over few rows can mask them and every cache can be moved token by
/// token: the target's layers in the pool and in the window's ring, and the drafter's.
pub(super) fn alloc(
    sess: &Session,
    df: &SharedDFlash2Engine,
    layers: &[MuseGlimmerLayerWeights],
    pool: &PagedKvArena,
    ring: Option<&SwaRingManager>,
    tp_size: usize,
    stream: OnecatStream,
) -> Result<Option<DraftTree>> {
    let ring = ring.map(|r| &r.arena);
    let masks =
        matches!(pool.head_dim, 64 | 128) && pool.kv_codec != OnecatKvCodec::ONECAT_KV_TQ4_NC;
    // The other backends' attention has no masks.
    let gpu = device_query(sess.device_id())?;
    let masks = masks && (gpu.sm_major, gpu.sm_minor) == (7, 0);
    if !masks || (ring.is_none() && layers.iter().any(|l| l.in_swa_ring)) {
        return Ok(None);
    }
    let mut caches = Vec::with_capacity(layers.len() + df.shared.k_caches.len());
    for l in layers {
        let arena = ring.filter(|_| l.in_swa_ring).unwrap_or(pool);
        let kv = arena.layer(l.kv_layer);
        let scales = |s: &Option<onecat_ops::DeviceBuffer>| {
            s.as_ref()
                .map_or(DeviceMutPtr::null(), DeviceMutPtr::from_buf)
        };
        caches.push(CacheLayer {
            k: DeviceMutPtr::from_buf(&kv.k_cache),
            v: DeviceMutPtr::from_buf(&kv.v_cache),
            k_scales: scales(&kv.k_scales),
            v_scales: scales(&kv.v_scales),
            token_bytes: arena.data_bytes_per_block / arena.block_size as usize,
            heads: arena.local_kv_heads as usize,
            in_ring: l.in_swa_ring,
        });
    }
    let own = &df.shared;
    let (block, heads) = (own.host.block_size as usize, own.local_kv_heads as usize);
    let (data, scale) =
        dflash2_paged_kv_block_strides(block, heads, own.head_dim as usize, own.host.kv_codec);
    for (k, v) in own.k_caches.iter().zip(&own.v_caches) {
        let scales = |buf| match scale {
            0 => DeviceMutPtr::null(),
            _ => DeviceMutPtr::from_buf_offset(buf, own.df_scale_off),
        };
        caches.push(CacheLayer {
            k: DeviceMutPtr::from_buf(k),
            v: DeviceMutPtr::from_buf(v),
            k_scales: scales(k),
            v_scales: scales(v),
            token_bytes: data / block,
            heads,
            in_ring: df.draft_ring.is_some(),
        });
    }
    DraftTree::alloc(
        sess,
        df.max_batch(),
        df.max_steps(),
        tp_size,
        &caches,
        stream,
    )
}
