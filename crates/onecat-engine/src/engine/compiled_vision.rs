// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Hardware-agnostic compiled-backend vision bridge (`ONECAT_STEP_VISION`, ABI 20400).
// Performs lightweight pixel resize/patchify only, dispatching all ViT + aligner neural compute
// strictly to the accelerator via `ONECAT_STEP_VISION` with bounded content-hash LRU dedup.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_ops::{
    CompiledDpBatch, CompiledRunner, CompiledStepRequest, OnecatCompiledStepKind, OnecatDpSeqDesc,
};
use onecat_vision::VisionModelMetadata;
use onecat_vision::deepseek_vit::{DeepseekV41VisionConfig, prepare_deepseek_v41_patches_bf16};

use crate::request::GenerateRequest;

const VISION_CACHE_CAP: usize = 512;

/// Coordinator-side tracker mirroring the backend's on-accelerator vision embedding cache.
pub(super) struct CompiledVisionBridge {
    enabled: bool,
    cfg: DeepseekV41VisionConfig,
    cached: HashMap<u64, u64>,
    lru: VecDeque<(u64, u64)>,
    tick: u64,
    next_step_id: u64,
}

impl CompiledVisionBridge {
    pub(super) fn new(enabled: bool, model_dir: &Path, pack_dir: &Path) -> Self {
        let meta = VisionModelMetadata::from_model_dirs(model_dir, pack_dir);
        let cfg = DeepseekV41VisionConfig {
            patch_size: meta.patch_size.max(1),
            downsample_ratio: meta.merge_size.max(1),
            max_image_tokens: meta.max_image_tokens.max(1024),
            min_pixels: meta.min_pixels.max(1),
            image_token_id: meta.image_token_id,
            ..DeepseekV41VisionConfig::default()
        };
        Self {
            enabled,
            cfg,
            cached: HashMap::with_capacity(VISION_CACHE_CAP),
            lru: VecDeque::with_capacity(VISION_CACHE_CAP),
            tick: 1,
            next_step_id: 1u64 << 60,
        }
    }

    fn mark_cached(&mut self, hash: u64) {
        self.tick = self.tick.wrapping_add(1).max(1);
        let t = self.tick;
        if let Some(entry) = self.cached.get_mut(&hash) {
            *entry = t;
            self.lru.push_back((hash, t));
            return;
        }
        while self.cached.len() >= VISION_CACHE_CAP {
            let Some((old_h, old_t)) = self.lru.pop_front() else {
                break;
            };
            if self.cached.get(&old_h).copied() == Some(old_t) {
                self.cached.remove(&old_h);
            }
        }
        self.cached.insert(hash, t);
        self.lru.push_back((hash, t));
    }

    fn next_step_id(&mut self) -> u64 {
        let id = self.next_step_id;
        self.next_step_id = self.next_step_id.wrapping_add(1);
        id
    }

    /// Encodes all uncached images in `req` on the accelerator (`ONECAT_STEP_VISION`, `flags=0`)
    /// and binds the request's image spans (`flags=1`) before lockstep prefill admission.
    pub(super) fn prepare_and_bind(
        &mut self,
        runner: &CompiledRunner,
        req: &GenerateRequest,
    ) -> Result<()> {
        if req.vision_images.is_empty() {
            return Ok(());
        }
        if !self.enabled {
            bail!(
                "vision_unsupported: compiled backend does not have an active accelerator vision tower"
            );
        }

        let mut bind_seqs = Vec::with_capacity(req.vision_images.len());
        for img in &req.vision_images {
            if img.content_hash == 0 || img.num_vision_tokens == 0 {
                continue;
            }
            if !self.cached.contains_key(&img.content_hash) {
                let (grid, patches_bf16) = prepare_deepseek_v41_patches_bf16(&img.image, &self.cfg)
                    .context("failed to prepare BF16 vision patches")?;
                let packed_i32 = pack_bf16_pairs_to_i32(&patches_bf16);
                let step_id = self.next_step_id();
                let seq_desc = OnecatDpSeqDesc {
                    seq_id: img.content_hash,
                    seed: 0,
                    media_handle: img.content_hash,
                    req_slot: 0,
                    start_pos: 0,
                    token_offset: 0,
                    num_tokens: patches_bf16.len() as u32,
                    prompt_total: grid.num_tokens as u32,
                    prev3: [-1, -1, -1],
                    kv_pages_offset: 0,
                    num_kv_pages: 0,
                    flags: 0,
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    repetition_penalty: 1.0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                    reserved: [
                        grid.n_vit_h as u32,
                        grid.n_vit_w as u32,
                        grid.num_tokens as u32,
                        0,
                    ],
                };
                let step = CompiledStepRequest {
                    step_kind: OnecatCompiledStepKind::ONECAT_STEP_VISION,
                    step_id,
                    active_dp_mask: 1,
                    spec_k: 0,
                    flags: 0,
                    dp_batches: vec![CompiledDpBatch {
                        dp_rank: 0,
                        seqs: vec![seq_desc],
                        token_ids: packed_i32,
                        kv_page_ids: Vec::new(),
                    }],
                };
                runner
                    .submit_step(&step)
                    .context("compiled backend ONECAT_STEP_VISION(encode) submit failed")?;
                let _ = runner
                    .wait_step(0)
                    .context("compiled backend ONECAT_STEP_VISION(encode) wait failed")?;
                self.mark_cached(img.content_hash);
            } else {
                self.mark_cached(img.content_hash);
            }

            bind_seqs.push(OnecatDpSeqDesc {
                seq_id: req.id,
                seed: 0,
                media_handle: img.content_hash,
                req_slot: 0,
                start_pos: img.token_offset as i32,
                token_offset: 0,
                num_tokens: img.num_vision_tokens as u32,
                prompt_total: req.prompt_tokens.len() as u32,
                prev3: [-1, -1, -1],
                kv_pages_offset: 0,
                num_kv_pages: 0,
                flags: 0,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                reserved: [0; 4],
            });
        }

        if !bind_seqs.is_empty() {
            let step_id = self.next_step_id();
            let bind_step = CompiledStepRequest {
                step_kind: OnecatCompiledStepKind::ONECAT_STEP_VISION,
                step_id,
                active_dp_mask: 1,
                spec_k: 0,
                flags: 1,
                dp_batches: vec![CompiledDpBatch {
                    dp_rank: 0,
                    seqs: bind_seqs,
                    token_ids: Vec::new(),
                    kv_page_ids: Vec::new(),
                }],
            };
            runner
                .submit_step(&bind_step)
                .context("compiled backend ONECAT_STEP_VISION(bind) submit failed")?;
            let _ = runner
                .wait_step(0)
                .context("compiled backend ONECAT_STEP_VISION(bind) wait failed")?;
        }
        Ok(())
    }
}

fn pack_bf16_pairs_to_i32(bf16: &[u16]) -> Vec<i32> {
    let n_words = bf16.len().div_ceil(2);
    let mut out = Vec::with_capacity(n_words);
    let mut i = 0;
    while i < bf16.len() {
        let lo = bf16[i] as u32;
        let hi = if i + 1 < bf16.len() {
            bf16[i + 1] as u32
        } else {
            0u32
        };
        out.push(((hi << 16) | lo) as i32);
        i += 2;
    }
    out
}
