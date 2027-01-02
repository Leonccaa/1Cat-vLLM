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

/// What one token takes in a plane of keys or values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Width {
    token_bytes: usize,
    scale_words: usize,
}

/// The widths of an arena's keys and values.
fn arena_widths(arena: &PagedKvArena) -> [Width; 2] {
    let block = arena.block_size as usize;
    let width = |data: usize, scales: usize| Width {
        token_bytes: data / block,
        scale_words: scales / (4 * block),
    };
    [
        width(arena.data_bytes_per_block, arena.scale_bytes_per_block),
        width(arena.v_data_bytes_per_block, arena.v_scale_bytes_per_block),
    ]
}

/// The moves of one layer's keys and values, as `(keys first, keys second, width)`. One move takes two
/// planes of one width. K8V4 keeps its values in half the room and with other scales: there each
/// plane is a move of its own, in both places.
fn moved_together([keys, values]: [Width; 2]) -> Vec<(bool, bool, Width)> {
    if keys == values {
        vec![(true, false, keys)]
    } else {
        vec![(true, true, keys), (false, false, values)]
    }
}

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
        let keys = (DeviceMutPtr::from_buf(&kv.k_cache), scales(&kv.k_scales));
        let values = (DeviceMutPtr::from_buf(&kv.v_cache), scales(&kv.v_scales));
        for (of_keys, of_values, width) in moved_together(arena_widths(arena)) {
            let of = |is_keys: bool| if is_keys { keys } else { values };
            let ((k, k_scales), (v, v_scales)) = (of(of_keys), of(of_values));
            caches.push(CacheLayer {
                k,
                v,
                k_scales,
                v_scales,
                token_bytes: width.token_bytes,
                scale_words: width.scale_words,
                in_ring: l.in_swa_ring,
            });
        }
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
            scale_words: heads,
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

#[cfg(test)]
mod tests {
    use onecat_plan::KvCodecKind;

    use super::{Width, moved_together};

    /// Two KV heads of 128 on one rank, blocks of 16 tokens.
    fn moves(codec: KvCodecKind) -> Vec<(bool, bool, [usize; 2])> {
        let width = |data: usize, scales: usize| Width {
            token_bytes: data / 16,
            scale_words: scales / 64,
        };
        let keys = width(
            codec.k_data_bytes_per_block(16, 2, 128),
            codec.k_scale_bytes_per_block(16, 2, 128),
        );
        let values = width(
            codec.v_data_bytes_per_block(16, 2, 128),
            codec.v_scale_bytes_per_block(16, 2, 128),
        );
        let moves = moved_together([keys, values]).into_iter();
        moves
            .map(|(a, b, w)| (a, b, [w.token_bytes, w.scale_words]))
            .collect()
    }

    #[test]
    fn keys_and_values_of_unequal_width_are_moved_apart() {
        assert_eq!(moves(KvCodecKind::Fp16), [(true, false, [512, 0])]);
        assert_eq!(
            moves(KvCodecKind::Int8PerTokenHead),
            [(true, false, [256, 2])]
        );
        // Keys in INT8 with an FP16 scale for 64 of them, values in 4 bits with an FP8 one for 16.
        assert_eq!(
            moves(KvCodecKind::K8V4),
            [(true, true, [256, 2]), (false, false, [128, 4])]
        );
    }
}
