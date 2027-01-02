// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Shared Multimodal Vision Bridge (`VisionBridge`) & Bounded LRU `VisionEmbedCache`.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session, device_free_vram};
use onecat_vision::{
    MAX_VIT_SUBBATCH_MERGED_TOKENS, MediaStepItem, RgbImage, VisionTower, VisionTowerConfig,
    VisionWorkspace, fnv1a_64_image, smart_resize_grid,
};
use onecat_weights::WeightArena;

use crate::VisionStepInput;

#[path = "vision_bridge_inkling2.rs"]
mod inkling2_bridge;
#[path = "vision_bridge_rows.rs"]
mod rows;
#[path = "vision_bridge_budget.rs"]
mod vision_bridge_budget;
#[path = "vision_bridge_cache.rs"]
mod vision_bridge_cache;
use inkling2_bridge::Inkling2BridgeState;
use rows::{EncodedRows, ResolvedVisionItem, encode_batches, stage_step_rows};
use vision_bridge_budget::resolve_live_subbatch_limit;
pub use vision_bridge_cache::{
    DEFAULT_VISION_CACHE_MAX_BYTES, DEFAULT_VISION_CACHE_MAX_ENTRIES, VisionCacheKey,
    VisionEmbedCache,
};

#[path = "vision_bridge_staged.rs"]
mod staged;
use staged::{IDLE_VISION_BYTES, should_retire_scratch};

/// Optional external cache hook for projected image embeddings (device-resident override seam).
pub trait VisionEmbedCacheHook: Send {
    /// Looks up a previously projected image embedding on device by content hash.
    /// Returns `(device_ptr, merged_token_count)` on cache hit.
    fn lookup_device(&self, image_hash: u64) -> Option<(DevicePtr, usize)>;

    /// Records a newly encoded image embedding slice for subsequent reuse.
    fn record_device(
        &mut self,
        _image_hash: u64,
        _src_ptr: DevicePtr,
        _merged_tokens: usize,
        _hidden_size: i32,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }
}

fn resolve_cache_key(vi: &VisionStepInput, cfg: &VisionTowerConfig) -> VisionCacheKey {
    let content_hash = if vi.content_hash != 0 {
        vi.content_hash
    } else if !vi.video_frames.is_empty() {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for f in &vi.video_frames {
            h ^= fnv1a_64_image(f);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    } else {
        fnv1a_64_image(&vi.image)
    };
    let grid_thw = vi.grid_thw.unwrap_or_else(|| {
        let tp = cfg.temporal_patch_size.max(1);
        let factor = cfg.patch_size.saturating_mul(cfg.merge_size).max(1);
        let (img, t) = match vi.video_frames.first() {
            Some(first) => (first.as_ref(), vi.video_frames.len().div_ceil(tp)),
            None => (vi.image.as_ref(), 1),
        };
        let (mh, mw) = if img.height.is_multiple_of(factor) && img.width.is_multiple_of(factor) {
            (img.height / factor, img.width / factor)
        } else if let Ok(g) = smart_resize_grid(
            img.height,
            img.width,
            cfg.patch_size,
            cfg.merge_size,
            cfg.min_pixels,
            cfg.max_pixels,
        ) {
            (g.merged_h, g.merged_w)
        } else {
            (1, vi.step_token_positions.len() / t.max(1))
        };
        [t as i32, mh as i32, mw as i32]
    });
    VisionCacheKey {
        content_hash,
        grid_thw,
    }
}

/// Consolidated VisionTower loader, cross-prompt `VisionEmbedCache`, multi-frame video encoder,
/// and `<|image_pad|>` / `<|video_pad|>` scatter injector.
pub struct VisionBridge {
    tower: Option<VisionTower>,
    workspace: Option<VisionWorkspace>,
    inkling2: Option<Inkling2BridgeState>,
    embed_cache: VisionEmbedCache,
    expected_text_hidden: i32,
    pending_vision_tokens: i32,
    /// Pictures of the prepared step, encoded once its forward pass begins.
    staged: Vec<VisionStepInput>,
}

impl VisionBridge {
    #[inline]
    pub fn estimated_post_kv_workspace_bytes(arena: &WeightArena) -> usize {
        if onecat_vision::has_vision_weights(arena) {
            onecat_plan::VISION_WORKSPACE_HEADROOM_BYTES
        } else {
            0
        }
    }

    /// Auto-loads `VisionTower` or `Inkling2VisionTower` weights from `arena` when present.
    pub fn from_arena(
        sess: &Session,
        arena: &WeightArena,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let tower = VisionTower::from_arena(sess, arena, stream)?;
        let workspace = if tower.is_some() {
            Some(VisionWorkspace::empty(sess)?)
        } else {
            None
        };
        let inkling2 = if tower.is_none() {
            Inkling2BridgeState::try_from_arena(arena, stream)?
        } else {
            None
        };
        Ok(Self {
            tower,
            workspace,
            inkling2,
            embed_cache: VisionEmbedCache::default(),
            expected_text_hidden,
            pending_vision_tokens: 0,
            staged: Vec::new(),
        })
    }

    /// Loads `Some(VisionBridge)` only when `.1cw` contains `visual.*` weights; returns `Ok(None)`
    /// with zero allocations when absent.
    pub fn try_from_arena(
        sess: &Session,
        arena: &WeightArena,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if !onecat_vision::has_vision_weights(arena) {
            return Ok(None);
        }
        let bridge = Self::from_arena(sess, arena, expected_text_hidden, stream)?;
        if bridge.has_vision() {
            Ok(Some(bridge))
        } else {
            Ok(None)
        }
    }

    #[inline]
    pub fn has_vision(&self) -> bool {
        self.tower.is_some() || self.inkling2.is_some()
    }

    #[inline]
    pub fn workspace_retained_bytes(&self) -> usize {
        self.workspace
            .as_ref()
            .map_or(0, VisionWorkspace::retained_bytes)
    }

    #[inline]
    pub fn pending_tokens(&self) -> i32 {
        self.pending_vision_tokens
    }

    #[inline]
    pub fn clear_pending(&mut self) {
        self.pending_vision_tokens = 0;
        self.staged.clear();
    }

    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.embed_cache.cache_hits()
    }

    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.embed_cache.cache_misses()
    }

    #[inline]
    pub fn embed_cache(&self) -> &VisionEmbedCache {
        &self.embed_cache
    }

    #[inline]
    pub fn embed_cache_mut(&mut self) -> &mut VisionEmbedCache {
        &mut self.embed_cache
    }

    /// Runs the SM70 VisionTower during prefill for uncached `vision_inputs` (skipping ViT entirely
    /// on `VisionEmbedCache` hits) and stages the rows the step scatters, with their positions, in
    /// `workspace`. Returns the number of staged rows. The rows of an item that lie outside the
    /// step (position -1) are encoded and cached with the item; they are staged, and skipped by
    /// the scatter, only where the encode wrote the batch into the staged rows itself.
    pub fn prepare_prefill(
        &mut self,
        sess: &Session,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
        stream: OnecatStream,
    ) -> Result<i32> {
        self.prepare_prefill_with_cache(sess, None, is_pure_decode, vision_inputs, None, stream)
    }

    /// Same as `prepare_prefill`, also consulting an optional external `VisionEmbedCacheHook`
    /// ahead of the built-in bounded LRU `VisionEmbedCache`.
    pub fn prepare_prefill_with_cache(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
        mut cache: Option<&mut dyn VisionEmbedCacheHook>,
        stream: OnecatStream,
    ) -> Result<i32> {
        self.pending_vision_tokens = 0;
        if is_pure_decode {
            return Ok(0);
        }
        if vision_inputs.is_empty() {
            // Reuse the workspace across media prefills. Retire large ViT scratch only on a text
            // prefill, after the preceding scatter, and only if device memory is short. Decode
            // graphs never own these buffers.
            if let Some(ws) = self.workspace.as_mut() {
                let held = ws.retained_bytes();
                if held > IDLE_VISION_BYTES
                    && should_retire_scratch(held, device_free_vram(sess.device_id())?)
                {
                    ops_mem::stream_sync(stream)?;
                    *ws = VisionWorkspace::empty(sess)?;
                }
            }
            return Ok(0);
        }
        if let Some(ref mut ink) = self.inkling2 {
            let n = ink.prepare_prefill(sess, vision_inputs, self.expected_text_hidden, stream)?;
            self.pending_vision_tokens = n;
            return Ok(n);
        }
        let (Some(vt), Some(ws)) = (self.tower.as_ref(), self.workspace.as_mut()) else {
            bail!(
                "received {} multimodal item(s) in prefill, but loaded .1cw pack has no VisionTower weights",
                vision_inputs.len()
            );
        };
        if vt.config().text_hidden_size as i32 != self.expected_text_hidden {
            bail!(
                "VisionTower out_hidden_size ({}) != model hidden_size ({})",
                vt.config().text_hidden_size,
                self.expected_text_hidden
            );
        }

        let hidden = self.expected_text_hidden as usize;
        let mut resolved: Vec<ResolvedVisionItem> = Vec::with_capacity(vision_inputs.len());
        let mut miss_entries: Vec<(usize, VisionCacheKey, usize)> = Vec::new();
        let mut total_miss_tokens = 0usize;
        let mut has_any_hit = false;

        for (i, vi) in vision_inputs.iter().enumerate() {
            let tokens = vi.step_token_positions.len();
            if vi.precomputed_embeds_fp16.is_some() {
                has_any_hit = true;
                resolved.push(ResolvedVisionItem::Precomputed);
                continue;
            }
            let key = resolve_cache_key(vi, vt.config());
            let expected_elems = tokens.saturating_mul(hidden);

            if let Some(ref ext) = cache
                && let Some((ptr, n_toks)) = ext.lookup_device(key.content_hash)
                && n_toks == tokens
            {
                has_any_hit = true;
                resolved.push(ResolvedVisionItem::DeviceHit { ptr });
                continue;
            }
            if let Some(cached) = self.embed_cache.get(key)
                && cached.len() == expected_elems
            {
                has_any_hit = true;
                resolved.push(ResolvedVisionItem::HostHit { key });
                continue;
            }

            let miss_idx = miss_entries.len();
            miss_entries.push((i, key, tokens));
            total_miss_tokens = total_miss_tokens.saturating_add(tokens);
            resolved.push(ResolvedVisionItem::Miss { miss_idx });
        }

        if vision_inputs
            .iter()
            .all(|vi| vi.step_token_positions.is_empty())
        {
            return Ok(0);
        }

        // Fast path: 100% VisionEmbedCache / precomputed hit — skip ALL ViT layers in 0 ms!
        if miss_entries.is_empty() {
            self.pending_vision_tokens = stage_step_rows(
                sess,
                ws,
                &self.embed_cache,
                vision_inputs,
                &resolved,
                EncodedRows::Absent,
                hidden,
                stream,
            )?;
            return Ok(self.pending_vision_tokens);
        }

        // Encode only cache misses (supporting both static images and multi-frame videos).
        let frame_refs: Vec<Vec<&RgbImage>> = miss_entries
            .iter()
            .map(|&(vi_idx, _, _)| {
                vision_inputs[vi_idx]
                    .video_frames
                    .iter()
                    .map(AsRef::as_ref)
                    .collect()
            })
            .collect();
        let mut media_items: Vec<MediaStepItem<'_>> = Vec::with_capacity(miss_entries.len());
        for (m_idx, &(vi_idx, _, tokens)) in miss_entries.iter().enumerate() {
            let vi = &vision_inputs[vi_idx];
            if !frame_refs[m_idx].is_empty() {
                media_items.push(MediaStepItem::Video {
                    frames: &frame_refs[m_idx],
                    expected_merged: tokens,
                });
            } else {
                media_items.push(MediaStepItem::Image {
                    image: vi.image.as_ref(),
                    expected_merged: tokens,
                });
            }
        }
        // Bound simultaneous scratch allocations to the same budget as a single image and to the
        // memory the card has left, and the images of a batch to what the workspace holds. Ranks
        // that share a batch must cut it alike, whatever each has free: `stage_prefill` has taken
        // the memory for the largest one.
        let miss_tokens: Vec<usize> = miss_entries.iter().map(|&(_, _, tokens)| tokens).collect();
        let subbatch_limit = match comm {
            Some(_) => MAX_VIT_SUBBATCH_MERGED_TOKENS,
            None => resolve_live_subbatch_limit(sess, vt, ws, MAX_VIT_SUBBATCH_MERGED_TOKENS),
        };
        let batches = encode_batches(&miss_tokens, subbatch_limit, ws.max_batch_images());
        if batches.len() > 1 {
            let mut miss_host = vec![0u16; total_miss_tokens.saturating_mul(hidden)];
            let mut miss_offsets: Vec<usize> = Vec::with_capacity(miss_entries.len());
            let mut m_off = 0usize;
            for &(_, _, m_toks) in &miss_entries {
                miss_offsets.push(m_off);
                m_off += m_toks;
            }
            for items in batches {
                let sb_start = items.start;
                let sb_tokens: usize = miss_tokens[items.clone()].iter().sum();
                let batch = vt.prepare_step_media_batch(&media_items[items.clone()])?;
                if batch.total_merged_tokens != sb_tokens {
                    bail!(
                        "VisionTower sub-batch produced {} merged tokens != {} expected",
                        batch.total_merged_tokens,
                        sb_tokens
                    );
                }
                let target = vt.encode_target(ws, &batch);
                let sub_ptr = vt.encode_prepared(sess, comm, ws, &batch, target, stream)?;
                let mut local_off = 0usize;
                for &(_, key, m_toks) in &miss_entries[items] {
                    if let Some(ref mut ext) = cache {
                        ext.record_device(
                            key.content_hash,
                            sub_ptr.elem_add::<u16>(local_off * hidden),
                            m_toks,
                            self.expected_text_hidden,
                            stream,
                        )?;
                    }
                    local_off += m_toks;
                }
                let dst_start = miss_offsets[sb_start] * hidden;
                let dst_end = dst_start + sb_tokens * hidden;
                ops_mem::memcpy_d2h_slice_async(
                    &mut miss_host[dst_start..dst_end],
                    sub_ptr,
                    stream,
                )?;
                ops_mem::stream_sync(stream)?;
            }
            self.pending_vision_tokens = stage_step_rows(
                sess,
                ws,
                &self.embed_cache,
                vision_inputs,
                &resolved,
                EncodedRows::Host {
                    rows: &miss_host,
                    offsets: &miss_offsets,
                },
                hidden,
                stream,
            )?;
            if self.embed_cache.max_entries() > 0 {
                for (m_idx, &(_, key, m_toks)) in miss_entries.iter().enumerate() {
                    let start = miss_offsets[m_idx] * hidden;
                    let end = start + m_toks * hidden;
                    if (end - start) * 2 <= self.embed_cache.max_bytes() {
                        self.embed_cache.insert(
                            key,
                            m_toks,
                            hidden,
                            miss_host[start..end].to_vec(),
                        );
                    }
                }
            }
            return Ok(self.pending_vision_tokens);
        }

        let batch = vt.prepare_step_media_batch(&media_items)?;
        if batch.total_merged_tokens != total_miss_tokens {
            bail!(
                "VisionTower produced {} merged tokens != {} step_token_positions",
                batch.total_merged_tokens,
                total_miss_tokens
            );
        }
        // Into the rows the scatter reads when they hold the batch: a step of fresh images then
        // scatters them where they were written.
        let target = vt.encode_target(ws, &batch);
        let miss_out_ptr = vt.encode_prepared(sess, comm, ws, &batch, target, stream)?;

        let mut miss_offsets: Vec<usize> = Vec::with_capacity(miss_entries.len());
        let mut m_off = 0usize;
        for &(_, key, m_toks) in &miss_entries {
            miss_offsets.push(m_off);
            if let Some(ref mut ext) = cache {
                ext.record_device(
                    key.content_hash,
                    miss_out_ptr.elem_add::<u16>(m_off * hidden),
                    m_toks,
                    self.expected_text_hidden,
                    stream,
                )?;
            }
            m_off += m_toks;
        }

        if !has_any_hit {
            // All misses: the rows are in place, or the step's rows are copied on the device out of
            // the encode's own buffer.
            self.pending_vision_tokens = stage_step_rows(
                sess,
                ws,
                &self.embed_cache,
                vision_inputs,
                &resolved,
                EncodedRows::of_fresh_batch(target, miss_out_ptr, &miss_offsets),
                hidden,
                stream,
            )?;
            // Optionally copy cacheable slices to host LRU cache with a single sync.
            if self.embed_cache.max_entries() > 0 && self.embed_cache.max_bytes() > 0 {
                let mut pending_cache: Vec<(VisionCacheKey, usize, Vec<u16>)> = Vec::new();
                for (m_idx, &(_, key, m_toks)) in miss_entries.iter().enumerate() {
                    let elems = m_toks.saturating_mul(hidden);
                    let bytes = elems.saturating_mul(2);
                    if key.content_hash != 0 && m_toks > 0 && bytes <= self.embed_cache.max_bytes()
                    {
                        let mut host = vec![0u16; elems];
                        ops_mem::memcpy_d2h_slice_async(
                            &mut host,
                            miss_out_ptr.elem_add::<u16>(miss_offsets[m_idx] * hidden),
                            stream,
                        )?;
                        pending_cache.push((key, m_toks, host));
                    }
                }
                if !pending_cache.is_empty() {
                    ops_mem::stream_sync(stream)?;
                    for (key, m_toks, host) in pending_cache {
                        self.embed_cache.insert(key, m_toks, hidden, host);
                    }
                }
            }
        } else {
            // Mixed hits + misses: read back misses and assemble ordered embeds BEFORE inserting
            // into LRU (so no active hit entry is evicted mid-assembly).
            let miss_host =
                ops_mem::read_device_vec::<u16>(miss_out_ptr, total_miss_tokens * hidden, stream)?;
            self.pending_vision_tokens = stage_step_rows(
                sess,
                ws,
                &self.embed_cache,
                vision_inputs,
                &resolved,
                EncodedRows::Host {
                    rows: &miss_host,
                    offsets: &miss_offsets,
                },
                hidden,
                stream,
            )?;
            if self.embed_cache.max_entries() > 0 {
                for (m_idx, &(_, key, m_toks)) in miss_entries.iter().enumerate() {
                    let start = miss_offsets[m_idx] * hidden;
                    let end = start + m_toks * hidden;
                    if (end - start) * 2 <= self.embed_cache.max_bytes() {
                        self.embed_cache.insert(
                            key,
                            m_toks,
                            hidden,
                            miss_host[start..end].to_vec(),
                        );
                    }
                }
            }
        }

        Ok(self.pending_vision_tokens)
    }

    /// Scatters pending projected vision embeddings into `text_embeds_inout` `[num_tokens, hidden_size]`
    /// if any vision tokens were staged for this prefill step.
    #[inline]
    pub fn scatter_if_pending(
        &self,
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.staged.is_empty() {
            bail!("{} staged picture(s) were never encoded", self.staged.len());
        }
        if self.pending_vision_tokens > 0 {
            if let Some(ref ink) = self.inkling2 {
                return ink.scatter(
                    self.pending_vision_tokens,
                    text_embeds_inout,
                    num_text_tokens,
                    self.expected_text_hidden,
                    stream,
                );
            }
            if let Some(ref ws) = self.workspace {
                ops_vision::scatter_embed_fp16(
                    ws.step_embeds_ptr(),
                    ws.vision_positions_ptr(),
                    text_embeds_inout,
                    self.pending_vision_tokens,
                    num_text_tokens,
                    self.expected_text_hidden,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Pre-encodes uncached `vision_inputs` into `VisionEmbedCache` during idle cycles
    /// without staging scatter tokens (`pending_vision_tokens` stays 0). Bit-exact with prefill.
    pub fn warm_cache(
        &mut self,
        sess: &Session,
        vision_inputs: &[VisionStepInput],
        stream: OnecatStream,
    ) -> Result<usize> {
        if vision_inputs.is_empty() || !self.has_vision() {
            return Ok(0);
        }
        if let Some(vt) = self.tower.as_ref() {
            let all_cached = vision_inputs.iter().all(|vi| {
                vi.precomputed_embeds_fp16.is_some()
                    || self
                        .embed_cache
                        .peek(resolve_cache_key(vi, vt.config()))
                        .is_some()
            });
            if all_cached {
                return Ok(0);
            }
        }
        let n = self.prepare_prefill(sess, false, vision_inputs, stream)?;
        self.clear_pending();
        Ok(n as usize)
    }

    /// One-shot encode (with `VisionEmbedCache` skip) and scatter into `text_embeds_inout`.
    pub fn encode_and_scatter(
        &mut self,
        sess: &Session,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        stream: OnecatStream,
    ) -> Result<i32> {
        let count = self.prepare_prefill(sess, is_pure_decode, vision_inputs, stream)?;
        if count > 0 {
            self.scatter_if_pending(text_embeds_inout, num_text_tokens, stream)?;
            self.clear_pending();
        }
        Ok(count)
    }
}

#[cfg(test)]
#[path = "vision_bridge_tests.rs"]
mod tests;
