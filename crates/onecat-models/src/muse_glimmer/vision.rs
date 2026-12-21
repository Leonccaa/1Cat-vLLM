// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer 1.5 pictures: the vision sidecar arena, staging of a prefill step's pictures, the
// SM70 tower (`onecat_vision::muse_glimmer_vit`) on cache misses, and the scatter of the projected
// embeddings over the `<|patch|>` rows after the weightless embedding norm.
//
// On when the pack directory holds `vision_tp{N}/` and `ONECAT_VISION` is not `0` / `off`; the
// sidecar is made at start by the CLI (`ensure_muse_glimmer_vision_pack`) when vision is on.

use std::path::Path;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_vision::muse_glimmer_vit::{MuseGlimmerVisionTower, MuseGlimmerVisionWorkspace};
use onecat_weights::pack_muse_glimmer_vision::{muse_glimmer_vision_dir, vision_switched_on};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::{info, warn};

use crate::VisionStepInput;
use crate::blocks::vision_bridge::{VisionCacheKey, VisionEmbedCache};

use onecat_vision::muse_glimmer_vit::muse_glimmer_max_image_tokens as max_image_tokens;

pub(super) struct MuseGlimmerVisionState {
    _arena: WeightArena,
    tower: MuseGlimmerVisionTower,
    ws: MuseGlimmerVisionWorkspace,
    cache: VisionEmbedCache,
    pending: Vec<VisionStepInput>,
    d_embeds: Option<DeviceBuffer>,
    cap_embeds: usize,
    d_pos: Option<DeviceBuffer>,
    cap_pos: usize,
    dump_dir: Option<String>,
}

impl MuseGlimmerVisionState {
    /// Loads the sidecar when vision is on and it exists. Returns the state, the bytes the KV
    /// budget must leave for its scratch, and the sidecar's weight bytes.
    pub(super) fn load(
        sess: &Session,
        comm: Option<&Comm>,
        pack_dir: &Path,
        rank: usize,
        tp: usize,
        stream: OnecatStream,
    ) -> Result<Option<(Self, usize, usize)>> {
        if !vision_switched_on() {
            if rank == 0 {
                info!("Muse-Glimmer vision off (ONECAT_VISION)");
            }
            return Ok(None);
        }
        let dir = muse_glimmer_vision_dir(pack_dir, tp);
        if !dir.join(format!("rank{rank}.1cw")).is_file() {
            if rank == 0 {
                warn!(dir = %dir.display(), "Muse-Glimmer vision sidecar not found; pictures are refused");
            }
            return Ok(None);
        }
        let arena = WeightArena::load_rank(sess, comm, &dir, rank, tp, &LoadOptions::default())?;
        let tower = MuseGlimmerVisionTower::from_arena(&arena, rank, tp, stream)?;
        let m = &tower.meta;
        let rows = max_image_tokens() * m.merge_size * m.merge_size;
        let ws_bytes = MuseGlimmerVisionWorkspace::bytes_for(&tower, rows) + (64 << 20);
        if rank == 0 {
            info!(
                weights_mib = arena.arena_bytes() >> 20,
                scratch_mib = ws_bytes >> 20,
                max_image_tokens = max_image_tokens(),
                "Muse-Glimmer vision on"
            );
        }
        let dump_dir = std::env::var("ONECAT_GLIMMER_VISION_DUMP")
            .ok()
            .filter(|_| rank == 0);
        let weight_bytes = arena.arena_bytes();
        Ok(Some((
            Self {
                _arena: arena,
                tower,
                ws: MuseGlimmerVisionWorkspace::default(),
                cache: VisionEmbedCache::default(),
                pending: Vec::new(),
                d_embeds: None,
                cap_embeds: 0,
                d_pos: None,
                cap_pos: 0,
                dump_dir,
            },
            ws_bytes,
            weight_bytes,
        )))
    }

    pub(super) fn stage_and_ensure(
        &mut self,
        sess: &Session,
        is_pure_decode: bool,
        inputs: &[VisionStepInput],
    ) -> Result<()> {
        self.pending.clear();
        if is_pure_decode || inputs.is_empty() {
            return Ok(());
        }
        self.pending.extend(inputs.iter().cloned());
        let th = self.tower.meta.text_hidden_size;
        let (mut max_rows, mut max_merged, mut max_windows) = (0usize, 0usize, 0usize);
        for vi in &self.pending {
            if !vi.video_frames.is_empty() {
                continue;
            }
            let img = vi.image.as_ref();
            let dims = self.tower.dims_for_image(img.height, img.width);
            if let Some((rows, merged, windows)) = dims {
                max_rows = max_rows.max(rows);
                max_merged = max_merged.max(merged);
                max_windows = max_windows.max(windows);
            }
        }
        if max_merged > 0 {
            self.ensure_pos(sess, max_merged)?;
            self.ensure_embeds(sess, max_merged * th)?;
            self.ws
                .ensure_for_dims(sess, &self.tower, max_rows, max_merged, max_windows)?;
        }
        Ok(())
    }

    pub(super) fn clear_pending(&mut self) {
        self.pending.clear();
    }

    fn ensure_pos(&mut self, sess: &Session, n: usize) -> Result<&DeviceBuffer> {
        if n > self.cap_pos || self.d_pos.is_none() {
            self.d_pos = Some(sess.alloc_buffer(n.max(1) * 4)?);
            self.cap_pos = n.max(1);
        }
        self.d_pos
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("vision positions buffer missing"))
    }

    fn ensure_embeds(&mut self, sess: &Session, elems: usize) -> Result<&DeviceBuffer> {
        if elems > self.cap_embeds || self.d_embeds.is_none() {
            self.d_embeds = Some(sess.alloc_buffer(elems.max(1) * 2)?);
            self.cap_embeds = elems.max(1);
        }
        self.d_embeds
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("vision embeds buffer missing"))
    }

    /// Encodes the staged pictures that touch this step (cache misses only) and writes their
    /// embeddings over the `<|patch|>` rows of `d_rows` (`[num_tokens, text_hidden]` FP16).
    pub(super) fn encode_and_scatter(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        d_rows: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending.is_empty() || num_tokens <= 0 {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        let th = self.tower.meta.text_hidden_size;
        let ps = self.tower.meta.patch_size;
        let ms = self.tower.meta.merge_size;
        for vi in &pending {
            if !vi.video_frames.is_empty() {
                bail!("Muse-Glimmer vision on 1Cat V2 takes pictures, not video");
            }
            let img = vi.image.as_ref();
            let cell = ps * ms;
            if img.height % cell != 0 || img.width % cell != 0 {
                bail!(
                    "Muse-Glimmer picture {}x{} is not a multiple of {cell}",
                    img.height,
                    img.width
                );
            }
            let (mh, mw) = (img.height / cell, img.width / cell);
            let tokens = mh * mw;
            if vi.step_token_positions.len() != tokens {
                bail!(
                    "Muse-Glimmer picture has {} prompt rows for {tokens} merged tokens",
                    vi.step_token_positions.len()
                );
            }
            if !vi
                .step_token_positions
                .iter()
                .any(|&p| p >= 0 && p < num_tokens)
            {
                continue;
            }
            let key = VisionCacheKey {
                content_hash: vi.content_hash,
                grid_thw: [1, mh as i32, mw as i32],
            };
            let cached = self
                .cache
                .get(key)
                .filter(|c| c.len() == tokens * th)
                .map(<[u16]>::to_vec);
            let src = if let Some(host) = cached {
                let d = self.ensure_embeds(sess, host.len())?;
                d.copy_from_host_slice(&host, stream)?;
                DevicePtr::from_buf(d)
            } else {
                let t0 = std::time::Instant::now();
                let (out, produced) = self.tower.encode(sess, comm, &mut self.ws, img, stream)?;
                if produced != tokens {
                    bail!("Muse-Glimmer tower gave {produced} tokens for {tokens}");
                }
                if self.cache.max_entries() > 0 || self.dump_dir.is_some() {
                    let mut host = vec![0u16; tokens * th];
                    ops_mem::memcpy_d2h_slice_async(&mut host, out, stream)?;
                    ops_mem::stream_sync(stream)?;
                    if self.tower.rank == 0 {
                        let bad = host.iter().filter(|&&b| (b & 0x7C00) == 0x7C00).count();
                        info!(
                            grid = format!("{}x{}", mh * ms, mw * ms),
                            tokens,
                            ms = t0.elapsed().as_secs_f64() * 1000.0,
                            non_finite = bad,
                            "Muse-Glimmer picture encoded"
                        );
                    }
                    if let Some(dir) = &self.dump_dir {
                        let path = format!("{dir}/mgv_{:016x}_{}x{}.f16", vi.content_hash, mh, mw);
                        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
                        if let Err(e) = std::fs::write(&path, bytes) {
                            warn!(error = %e, path, "vision dump failed");
                        }
                    }
                    if tokens * th * 2 <= self.cache.max_bytes() {
                        self.cache.insert(key, tokens, th, host);
                    }
                }
                out
            };
            let pos = self.ensure_pos(sess, tokens)?;
            pos.copy_from_host_slice(&vi.step_token_positions, stream)?;
            ops_vision::scatter_embed_fp16(
                src,
                DevicePtr::from_buf(pos),
                d_rows,
                tokens as i32,
                num_tokens,
                th as i32,
                stream,
            )?;
            // The next picture may overwrite the tower's output or the position list.
            ops_mem::stream_sync(stream)?;
        }
        Ok(())
    }
}
