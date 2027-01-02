// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-SM70 Vision Tower Execution (memory-safe, zero raw FFI).
//
// Full multi-layer ViT pipeline for unlimited multi-image batches:
//   NormalizePatchify -> PatchEmbed -> N x (LayerNorm -> QKV -> 2D-RoPE ->
//   VarlenSDPA -> OutProj -> FusedResidual+LayerNorm -> MLP-fc1 -> GELU ->
//   MLP-fc2) -> PostLayerNorm -> SpatialMerge -> Projector -> ScatterEmbed

use anyhow::{Context, Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatRmsNormDesc, OnecatStream,
    OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionSpatialMergeDesc, Session,
};
use onecat_plan::{VisionBufferBytes, VisionWorkspaceDims};

use crate::load::interpolate_pos_embed_rows_fp16;
use crate::preprocess::{
    MediaStepItem, PreparedVisionBatch, RgbImage, prepare_media_step_batch,
    prepare_step_vision_batch, prepare_video_batch, prepare_vision_batch,
};
use crate::tower_blocks::BatchRows;

use crate::tower_fetch::BlockFetch;
use crate::tower_split::{PatchShare, split_group};
use crate::workspace::{EncodeTarget, VisionWorkspace};

pub use crate::tower_types::{
    VISION_ROWS_PER_CHUNK, VISION_ROWS_UNCHUNKED, VisionBlockWeights, VisionGatedMerger,
    VisionLayerNormWeights, VisionLinear, VisionMlpWeights, VisionProjector, VisionQkNormWeights,
    VisionTowerConfig, VisionTowerWeights,
};

/// Pure-SM70 Vision Tower executor (zero raw FFI).
pub struct VisionTower {
    pub(crate) config: VisionTowerConfig,
    pub(crate) weights: VisionTowerWeights,
    /// Set when the ranks keep one copy of the blocks together.
    pub(crate) fetch: Option<BlockFetch>,
}

impl VisionTower {
    pub fn new(config: VisionTowerConfig, weights: VisionTowerWeights) -> Result<Self> {
        config.validate()?;
        if weights.blocks.len() != config.num_layers {
            bail!(
                "VisionTowerWeights has {} blocks, expected {}",
                weights.blocks.len(),
                config.num_layers
            );
        }
        weights
            .patch_embed
            .check_dims("patch_embed", config.hidden_size, config.patch_dim())?;
        for (i, blk) in weights.blocks.iter().enumerate() {
            if blk.norm1.gamma.is_null() || blk.norm2.gamma.is_null() {
                bail!("VisionBlock {i} has null LayerNorm gamma pointer");
            }
            blk.qkv.check_dims(
                &format!("blocks.{i}.qkv"),
                config.hidden_size * 3,
                config.hidden_size,
            )?;
            blk.out_proj.check_dims(
                &format!("blocks.{i}.out_proj"),
                config.hidden_size,
                config.hidden_size,
            )?;
            if let Some(qk) = &blk.qk_norm
                && (qk.q.is_null() || qk.k.is_null())
            {
                bail!("VisionBlock {i} has a null q/k norm gamma pointer");
            }
            match &blk.mlp {
                VisionMlpWeights::Gelu { fc1, fc2 } => {
                    fc1.check_dims(
                        &format!("blocks.{i}.mlp_fc1"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    fc2.check_dims(
                        &format!("blocks.{i}.mlp_fc2"),
                        config.hidden_size,
                        config.intermediate_size,
                    )?;
                }
                VisionMlpWeights::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                    ..
                } => {
                    gate_proj.check_dims(
                        &format!("blocks.{i}.mlp.gate_proj"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    up_proj.check_dims(
                        &format!("blocks.{i}.mlp.up_proj"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    down_proj.check_dims(
                        &format!("blocks.{i}.mlp.down_proj"),
                        config.hidden_size,
                        config.intermediate_size,
                    )?;
                }
            }
        }
        if let Some(pn) = &weights.post_norm
            && pn.gamma.is_null()
        {
            bail!("VisionTowerWeights post_norm has null gamma pointer");
        }
        if let Some(pe) = &weights.pos_embed
            && pe.hidden_size != config.hidden_size
        {
            bail!(
                "VisionTowerWeights pos_embed hidden_size ({}) != config ({})",
                pe.hidden_size,
                config.hidden_size
            );
        }
        crate::tower_blocks::check_projector(&config, &weights.projector)?;
        Ok(Self {
            config,
            weights,
            fetch: None,
        })
    }

    #[inline]
    pub fn config(&self) -> &VisionTowerConfig {
        &self.config
    }

    /// Scratch for the block that runs, when the ranks keep one copy of the blocks together.
    #[inline]
    pub fn fetch_bytes(&self) -> usize {
        self.fetch.as_ref().map_or(0, BlockFetch::bytes)
    }

    #[inline]
    pub fn has_pos_embed(&self) -> bool {
        self.weights.pos_embed.is_some()
    }

    /// Packs pre-resized (or raw) step images paired with their expected merged token counts.
    pub fn prepare_step_batch(&self, images: &[(&RgbImage, usize)]) -> Result<PreparedVisionBatch> {
        prepare_step_vision_batch(images, &self.config.preprocess_config())
    }

    /// Packs pre-resized (or raw) step images with optional per-request pixel bounds override.
    pub fn prepare_step_batch_with_bounds(
        &self,
        images: &[(&RgbImage, usize)],
        min_pixels: Option<usize>,
        max_pixels: Option<usize>,
    ) -> Result<PreparedVisionBatch> {
        let cfg = self
            .config
            .preprocess_config()
            .with_pixel_bounds(min_pixels, max_pixels)?;
        prepare_step_vision_batch(images, &cfg)
    }

    /// Packs an ordered multi-frame video clip into `grid_t = frames.len().div_ceil(temporal_patch_size)`
    /// temporal slices paired across adjacent frames.
    pub fn prepare_video_batch(&self, frames: &[&RgbImage]) -> Result<PreparedVisionBatch> {
        prepare_video_batch(frames, &self.config.preprocess_config())
    }

    /// Packs a mixed list of static images and multi-frame video clips into one GPU batch.
    pub fn prepare_step_media_batch(
        &self,
        items: &[MediaStepItem<'_>],
    ) -> Result<PreparedVisionBatch> {
        prepare_media_step_batch(items, &self.config.preprocess_config())
    }

    /// Where the encode of `batch` writes for a caller that scatters its rows: into the rows the
    /// step scatters when `ws` holds the batch there, into the encode's own buffer when it does
    /// not (`EncodeTarget::for_output`).
    pub fn encode_target(&self, ws: &VisionWorkspace, batch: &PreparedVisionBatch) -> EncodeTarget {
        let output = self
            .encode_buffer_bytes(batch.total_patches, batch.num_images)
            .vision_embeds;
        EncodeTarget::for_output(output, ws.fixed_step_bytes())
    }

    /// The buffers an encode of `patches` patches in `images` images needs, its output among them.
    pub fn encode_buffer_bytes(&self, patches: usize, images: usize) -> VisionBufferBytes {
        let dims = VisionWorkspaceDims {
            fetched_block_bytes: self.fetch_bytes(),
            ..self.config.workspace_dims(&self.weights)
        };
        dims.buffer_bytes(patches, images, 0, self.weights.dequant_bytes())
    }

    /// Runs the full Vision Tower on a prepared multi-image batch and returns a `DevicePtr`
    /// to projected FP16 embeddings `[total_merged_tokens, text_hidden_size]`, which it wrote into
    /// `target`.
    ///
    /// With `comm`, its ranks share the patches of a batch that is large enough (`tower_split`).
    /// They must then all call this with the same batch, and none may allocate device memory
    /// meanwhile: grow the workspace first (`ensure_batch_capacity`).
    pub fn encode_prepared(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        ws: &mut VisionWorkspace,
        batch: &PreparedVisionBatch,
        target: EncodeTarget,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        if batch.total_patches == 0 || batch.num_images == 0 {
            return Ok(ws.encode_output(target).as_const());
        }
        if batch.patch_dim != self.config.patch_dim() {
            bail!(
                "batch patch_dim ({}) != config ({})",
                batch.patch_dim,
                self.config.patch_dim()
            );
        }
        ws.ensure_capacity(
            sess,
            self,
            batch.total_patches,
            batch.num_images,
            target,
            stream,
        )?;
        let output = ws.encode_output(target);
        let group = split_group(&self.config, batch, comm);
        let share = match group {
            Some(c) => PatchShare::of(
                batch.total_patches,
                c.rank().max(0) as usize,
                c.world_size().max(1) as usize,
            ),
            None => PatchShare::whole(batch.total_patches),
        };
        let own = share.first..share.first + share.rows;

        let half_dim = self.config.head_dim / 2;
        // 1. Async H2D upload of packed RGB pixels, varlen boundaries, grids, 2D RoPE, and pos_embed.
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from(&ws.bufs.rgb_u8),
            &batch.packed_rgb_u8[own.start * batch.patch_dim..own.end * batch.patch_dim],
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from(&ws.bufs.cu_seqlens),
            &batch.cu_seqlens,
            stream,
        )?;
        if !batch.merge_grouped {
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from(&ws.bufs.grid_hw),
                &batch.grid_hw,
                stream,
            )?;
        }
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from(&ws.bufs.rope_cos),
            &batch.rope_cos[own.start * half_dim..own.end * half_dim],
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from(&ws.bufs.rope_sin),
            &batch.rope_sin[own.start * half_dim..own.end * half_dim],
            stream,
        )?;

        let mut pos_embed_pending = false;
        if let Some(ref pe) = self.weights.pos_embed {
            let pos_f16 = interpolate_pos_embed_rows_fp16(
                pe,
                &batch.grid_hw,
                self.config.merge_size,
                batch.merge_grouped,
                own.clone(),
            )?;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from(&ws.bufs.pos_embed),
                &pos_f16,
                stream,
            )?;
            pos_embed_pending = true;
        }

        let total_patches = i32::try_from(batch.total_patches).context("total_patches > i32")?;
        let own_patches = share.rows as i32;
        let num_images = i32::try_from(batch.num_images).context("num_images > i32")?;
        let m2 = (self.config.merge_size * self.config.merge_size).max(1);
        let own_merged = match group {
            Some(_) => share.rows / m2,
            None => batch.total_merged_tokens,
        };
        let total_merged = i32::try_from(own_merged).context("merged > i32")?;
        let hidden = self.config.hidden_size as i32;
        let eps = self.config.layer_norm_eps;

        // 2. Normalize & patchify uint8 RGB -> FP16 patch vectors + PatchEmbed GEMM (with bias).
        ops_vision::normalize_patchify_fp16(
            &OnecatVisionPatchifyDesc {
                src_rgb_u8: DevicePtr::from(&ws.bufs.rgb_u8).as_typed_ptr::<u8>(),
                dst_fp16: ws.bufs.patches_fp16.as_mut_ptr(),
                num_patches: own_patches,
                patch_dim: batch.patch_dim as i32,
                mean_r: self.config.image_mean[0],
                mean_g: self.config.image_mean[1],
                mean_b: self.config.image_mean[2],
                std_r: self.config.image_std[0],
                std_g: self.config.image_std[1],
                std_b: self.config.image_std[2],
                dst_channel_first: self.config.dst_channel_first_patches,
            },
            stream,
        )?;
        self.weights.patch_embed.forward(
            sess,
            DevicePtr::from(&ws.bufs.patches_fp16),
            DeviceMutPtr::from(&ws.bufs.hidden),
            own_patches,
            0.0,
            &ws.bufs.block_workspace,
            stream,
        )?;

        // 3. N x Vision Transformer encoder blocks.
        //    Block 0 fuses `hidden = patch_embed + pos_embed` directly into `norm1`!
        let rows = BatchRows {
            total_patches,
            num_images,
            share,
            group,
        };
        if let Some(f) = &self.fetch {
            f.prepare(&ws.bufs.fetched_block, stream)?;
        }
        for (i, kept) in self.weights.blocks.iter().enumerate() {
            let here = match &self.fetch {
                Some(f) => Some(f.fetch(i, kept, &ws.bufs.fetched_block, stream)?),
                None => None,
            };
            let blk = here.as_ref().unwrap_or(kept);
            let add_pos_embed = std::mem::take(&mut pos_embed_pending);
            self.encode_attention(sess, ws, blk, add_pos_embed, rows, stream)?;
            self.encode_mlp(sess, ws, blk, own_patches, stream)?;
        }

        // 4. Optional Post-LayerNorm / Post-RMSNorm (pre-merge, matching Qwen2.5/3.5/4 merger norm)
        //    into `k`, which is free after a block's attention, + Spatial Patch Merge + projector.
        let merge_src = if let Some(pn) = &self.weights.post_norm {
            let res_in = if pos_embed_pending {
                Some(DevicePtr::from(&ws.bufs.pos_embed))
            } else {
                None
            };
            apply_vision_norm(
                pn,
                DevicePtr::from(&ws.bufs.hidden),
                res_in,
                DeviceMutPtr::from(&ws.bufs.k),
                None,
                own_patches,
                hidden,
                eps,
                stream,
            )?;
            DevicePtr::from(&ws.bufs.k)
        } else {
            DevicePtr::from(&ws.bufs.hidden)
        };
        let (grid_hw_opt, cu_opt) = if batch.merge_grouped {
            (None, None)
        } else {
            (
                Some(DevicePtr::from(&ws.bufs.grid_hw)),
                Some(DevicePtr::from(&ws.bufs.cu_seqlens)),
            )
        };
        ops_vision::spatial_merge_fp16(
            &OnecatVisionSpatialMergeDesc {
                input: merge_src.as_ptr(),
                output: ws.bufs.merged.as_mut_ptr(),
                grid_hw: DevicePtr::from_opt(grid_hw_opt).as_typed_ptr::<i32>(),
                cu_seqlens: DevicePtr::from_opt(cu_opt).as_typed_ptr::<i32>(),
                num_images,
                num_patches: own_patches,
                hidden_size: hidden,
                merge_size: self.config.merge_size as i32,
            },
            stream,
        )?;
        let own_embeds = output.elem_add::<u16>(share.first / m2 * self.config.text_hidden_size);
        match &self.weights.projector {
            VisionProjector::GeluMlp { fc1, fc2 } => {
                fc1.forward(
                    sess,
                    DevicePtr::from(&ws.bufs.merged),
                    DeviceMutPtr::from(&ws.bufs.proj_mid),
                    total_merged,
                    0.0,
                    &ws.bufs.projector_workspace,
                    stream,
                )?;
                let proj_numel = (own_merged * self.config.projector_hidden_size) as i64;
                ops_vision::gelu_fp16(
                    DevicePtr::from(&ws.bufs.proj_mid),
                    DeviceMutPtr::from(&ws.bufs.proj_mid),
                    proj_numel,
                    stream,
                )?;
                fc2.forward(
                    sess,
                    DevicePtr::from(&ws.bufs.proj_mid),
                    own_embeds,
                    total_merged,
                    0.0,
                    &ws.bufs.projector_workspace,
                    stream,
                )?;
            }
            VisionProjector::GatedMerger(merger) => {
                self.encode_gated_merger(sess, ws, merger, total_merged, own_embeds, stream)?;
            }
        }
        if let Some(c) = group {
            ops_comm::all_gather(
                c,
                own_embeds.as_const(),
                output,
                share.stride / m2 * self.config.text_hidden_size,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        Ok(output.as_const())
    }

    /// Grows `ws` to hold a batch, so that `encode_prepared` into `encode_target` allocates nothing
    /// for it.
    pub fn ensure_batch_capacity(
        &self,
        sess: &Session,
        ws: &mut VisionWorkspace,
        patches: usize,
        images: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let output = self.encode_buffer_bytes(patches, images).vision_embeds;
        let target = EncodeTarget::for_output(output, ws.fixed_step_bytes());
        ws.ensure_capacity(sess, self, patches, images, target, stream)
    }

    /// Preprocesses raw RGB images on host and encodes them on GPU in one call.
    pub fn encode_images(
        &self,
        sess: &Session,
        ws: &mut VisionWorkspace,
        images: &[RgbImage],
        stream: OnecatStream,
    ) -> Result<(DevicePtr, PreparedVisionBatch)> {
        let batch = prepare_vision_batch(images, &self.config.preprocess_config())?;
        let ptr =
            self.encode_prepared(sess, None, ws, &batch, EncodeTarget::EncodeBuffer, stream)?;
        Ok((ptr, batch))
    }

    /// Runs `encode_prepared` and scatters projected vision embeddings directly into
    /// `target.text_embeds_inout` `[target.num_text_tokens, text_hidden_size]` at `target.vision_positions`.
    pub fn encode_and_scatter(
        &self,
        sess: &Session,
        ws: &mut VisionWorkspace,
        batch: &PreparedVisionBatch,
        target: VisionScatterTarget<'_>,
        stream: OnecatStream,
    ) -> Result<usize> {
        if target.vision_positions.len() != batch.total_merged_tokens {
            bail!(
                "vision_positions len ({}) != total_merged_tokens ({})",
                target.vision_positions.len(),
                batch.total_merged_tokens
            );
        }
        if batch.total_merged_tokens == 0 {
            return Ok(0);
        }
        let vis_embeds =
            self.encode_prepared(sess, None, ws, batch, EncodeTarget::EncodeBuffer, stream)?;
        ws.upload_vision_positions(sess, target.vision_positions, stream)?;
        ops_vision::scatter_embed_fp16(
            vis_embeds,
            DevicePtr::from(&ws.bufs.vision_positions),
            target.text_embeds_inout,
            i32::try_from(batch.total_merged_tokens).context("merged tokens > i32")?,
            target.num_text_tokens,
            self.config.text_hidden_size as i32,
            stream,
        )?;
        Ok(batch.total_merged_tokens)
    }
}

/// Applies LayerNorm (when `norm.beta.is_some()`, Qwen3.5/Qwen4 ViT) or RMSNorm (when
/// `norm.beta.is_none()`, Qwen2.5-VL ViT) with optional fused residual addition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_vision_norm(
    norm: &VisionLayerNormWeights,
    input: DevicePtr,
    residual_in: Option<DevicePtr>,
    output: DeviceMutPtr,
    residual_out: Option<DeviceMutPtr>,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    if norm.beta.is_some() {
        return ops_vision::layernorm_fp16(
            &OnecatVisionLayerNormDesc {
                input: input.as_ptr(),
                residual_in: DevicePtr::from_opt(residual_in).as_ptr(),
                gamma: norm.gamma.as_ptr(),
                beta: DevicePtr::from_opt(norm.beta).as_ptr(),
                output: output.as_mut_ptr(),
                residual_out: DeviceMutPtr::from_opt(residual_out).as_mut_ptr(),
                num_tokens,
                hidden_size,
                eps,
            },
            stream,
        );
    }
    if let (Some(res_in), Some(res_out)) = (residual_in, residual_out) {
        ops_norm::add_fp16(
            res_in,
            input,
            res_out,
            (num_tokens as i64) * (hidden_size as i64),
            stream,
        )?;
        return ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: res_out.as_const().as_ptr(),
                weight: norm.gamma.as_ptr(),
                output: output.as_mut_ptr(),
                num_tokens,
                hidden_size,
                eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        );
    }
    if let Some(res_in) = residual_in {
        ops_norm::add_fp16(
            res_in,
            input,
            output,
            (num_tokens as i64) * (hidden_size as i64),
            stream,
        )?;
        return ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: output.as_const().as_ptr(),
                weight: norm.gamma.as_ptr(),
                output: output.as_mut_ptr(),
                num_tokens,
                hidden_size,
                eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        );
    }
    ops_norm::rms_norm_fp16(
        &OnecatRmsNormDesc {
            input: input.as_ptr(),
            weight: norm.gamma.as_ptr(),
            output: output.as_mut_ptr(),
            num_tokens,
            hidden_size,
            eps,
            gemma_style: false,
            ..Default::default()
        },
        stream,
    )
}

/// Destination text embedding buffer and token positions for `VisionTower::encode_and_scatter`.
pub struct VisionScatterTarget<'a> {
    pub vision_positions: &'a [i32],
    pub text_embeds_inout: DeviceMutPtr,
    pub num_text_tokens: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation() {
        let cfg = VisionTowerConfig {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            head_dim: 72,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            projector_hidden_size: 4608,
            text_hidden_size: 5120,
            layer_norm_eps: 1e-6,
            rope_theta: 10000.0,
            neox_rope: true,
            merge_grouped_patches: true,
            dst_channel_first_patches: true,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 256 * 1024,
            max_pixels: 1280 * 1024,
            rows_per_chunk: VISION_ROWS_UNCHUNKED,
        };
        cfg.validate().unwrap();
        assert_eq!((cfg.patch_dim(), cfg.merged_dim()), (1536, 4608));
        // An FP16 tower with the GELU projector: no dequantization workspace, no merger scratch.
        let fp16 = VisionLinear::fp16(DevicePtr::null(), None, 0, 0);
        let weights = VisionTowerWeights {
            patch_embed: fp16,
            pos_embed: None,
            blocks: Vec::new(),
            post_norm: None,
            projector: VisionProjector::GeluMlp {
                fc1: fp16,
                fc2: fp16,
            },
        };
        // The formula of `VisionBuffers` gives the bytes of a tower with a plain MLP, less the
        // positions of its 576 rows, which belong to the step's rows now; a tower without a
        // position embedding holds no buffer for it.
        let encode_bytes = 102_549_812 - 576 * 4;
        let mut dims = cfg.workspace_dims(&weights);
        assert!(!dims.gated_blocks && !dims.gated_merger);
        let mut gated = weights.clone();
        let norm = VisionLayerNormWeights {
            gamma: DevicePtr::null(),
            beta: None,
        };
        gated.blocks = vec![VisionBlockWeights {
            norm1: norm,
            qkv: fp16,
            qk_norm: None,
            out_proj: fp16,
            norm2: norm,
            mlp: VisionMlpWeights::SwiGlu {
                gate_proj: fp16,
                up_proj: fp16,
                down_proj: fp16,
                limit: 0.0,
            },
        }];
        assert!(cfg.workspace_dims(&gated).gated_blocks);
        let dequant = weights.dequant_bytes();
        assert_eq!(dequant, onecat_plan::VisionDequantBytes::default());
        let without_pos_embed = dims.buffer_bytes(2304, 4, 0, dequant).total();
        dims.has_pos_embed = true;
        let encode = dims.buffer_bytes(2304, 4, 0, dequant);
        assert_eq!(encode.total(), encode_bytes);
        assert_eq!(without_pos_embed, encode_bytes - 2304 * 1152 * 2);
        // The rows a step scatters and their positions are sized by the step alone.
        let step = dims.buffer_bytes(2304, 4, 100, dequant);
        assert_eq!(step.persistent_bytes(), 100 * 5120 * 2 + 100 * 4);
        assert_eq!(step.total(), encode_bytes + step.persistent_bytes());

        let mut bad = cfg.clone();
        bad.head_dim = 64;
        assert!(bad.validate().is_err());
    }
}
