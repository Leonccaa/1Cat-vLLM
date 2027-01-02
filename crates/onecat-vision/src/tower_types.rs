// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — VisionTower configuration, weight descriptors & reusable GPU workspace.

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{DeviceMutPtr, DevicePtr, DeviceView, OnecatGemmFp16Desc, OnecatStream, Session};
use onecat_plan::{ModelConfig, ModelFamily, VisionDequantBytes};
use onecat_weights::LinearWeight;

use crate::load::VisionPosEmbed;
use crate::preprocess::PreprocessConfig;

pub use onecat_plan::VISION_ROWS_PER_CHUNK;

/// `rows_per_chunk` of a tower whose encode batch is capped (`MAX_VIT_SUBBATCH_MERGED_TOKENS`): one
/// chunk however many rows there are, so the QKV projection, the MLP and the projector stay one
/// launch each and the activation buffers are bounded by the cap.
pub const VISION_ROWS_UNCHUNKED: usize = usize::MAX;

/// Configuration for a pure-SM70 Vision Transformer + spatial merger + MLP projector.
#[derive(Debug, Clone)]
pub struct VisionTowerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub projector_hidden_size: usize,
    pub text_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f64,
    pub neox_rope: bool,
    pub merge_grouped_patches: bool,
    pub dst_channel_first_patches: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// Patch rows per chunk of the norms, the QKV projection and the MLP of a block; the gated
    /// merger takes `VisionWorkspaceDims::merger_rows_per_chunk` merge groups.
    pub rows_per_chunk: usize,
}

impl VisionTowerConfig {
    /// Derives default ViT architecture settings matched to a `onecat-plan::ModelConfig`.
    pub fn from_model_config(model_cfg: &ModelConfig) -> Self {
        match model_cfg.family {
            ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe => Self {
                hidden_size: 1152,
                intermediate_size: 4304,
                num_layers: 27,
                num_heads: 16,
                head_dim: 72,
                patch_size: 16,
                temporal_patch_size: 2,
                merge_size: 2,
                projector_hidden_size: 1152 * 4,
                text_hidden_size: model_cfg.hidden_size,
                layer_norm_eps: 1e-6,
                rope_theta: 10000.0,
                neox_rope: true,
                merge_grouped_patches: true,
                dst_channel_first_patches: true,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                min_pixels: 256 * 32 * 32,
                max_pixels: 1280 * 32 * 32,
                rows_per_chunk: VISION_ROWS_UNCHUNKED,
            },
            ModelFamily::DeepseekV41 => Self {
                hidden_size: 1152,
                intermediate_size: 4304,
                num_layers: 27,
                num_heads: 16,
                head_dim: 72,
                patch_size: 14,
                temporal_patch_size: 1,
                merge_size: 2,
                projector_hidden_size: 1152 * 4,
                text_hidden_size: model_cfg.hidden_size,
                layer_norm_eps: 1e-6,
                rope_theta: 10000.0,
                neox_rope: true,
                merge_grouped_patches: false,
                dst_channel_first_patches: true,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                min_pixels: 256 * 28 * 28,
                max_pixels: 1280 * 28 * 28,
                rows_per_chunk: VISION_ROWS_UNCHUNKED,
            },
            _ => Self {
                hidden_size: 1024,
                intermediate_size: 4096,
                num_layers: 24,
                num_heads: 16,
                head_dim: 64,
                patch_size: 14,
                temporal_patch_size: 1,
                merge_size: 2,
                projector_hidden_size: 1024 * 4,
                text_hidden_size: model_cfg.hidden_size,
                layer_norm_eps: 1e-6,
                rope_theta: 10000.0,
                neox_rope: true,
                merge_grouped_patches: false,
                dst_channel_first_patches: true,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.261_302_6, 0.275_777_1],
                min_pixels: 256 * 28 * 28,
                max_pixels: 1024 * 28 * 28,
                rows_per_chunk: VISION_ROWS_UNCHUNKED,
            },
        }
    }

    #[inline]
    pub fn patch_dim(&self) -> usize {
        self.temporal_patch_size * self.patch_size * self.patch_size * 3
    }

    #[inline]
    pub fn merged_dim(&self) -> usize {
        self.hidden_size * self.merge_size * self.merge_size
    }

    #[inline]
    pub fn preprocess_config(&self) -> PreprocessConfig {
        PreprocessConfig {
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            merge_size: self.merge_size,
            min_pixels: self.min_pixels,
            max_pixels: self.max_pixels,
            head_dim: self.head_dim,
            rope_theta: self.rope_theta,
            merge_grouped: self.merge_grouped_patches,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.rows_per_chunk == 0 {
            bail!("VisionTowerConfig rows_per_chunk must be > 0");
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.text_hidden_size == 0
            || self.projector_hidden_size == 0
        {
            bail!("VisionTowerConfig dimensions must be > 0");
        }
        if self.num_heads == 0
            || self.head_dim == 0
            || self.num_heads * self.head_dim != self.hidden_size
        {
            bail!(
                "VisionTowerConfig num_heads ({}) * head_dim ({}) != hidden_size ({})",
                self.num_heads,
                self.head_dim,
                self.hidden_size
            );
        }
        if self.head_dim < 4 || !self.head_dim.is_multiple_of(4) || self.head_dim > 256 {
            bail!(
                "VisionTowerConfig head_dim ({}) must be in [4, 256] and divisible by 4",
                self.head_dim
            );
        }
        if self.patch_size == 0 || self.temporal_patch_size == 0 || self.merge_size == 0 {
            bail!("VisionTowerConfig patch_size, temporal_patch_size, merge_size must be > 0");
        }
        if !(self.layer_norm_eps >= 0.0 && self.layer_norm_eps.is_finite()) {
            bail!("VisionTowerConfig layer_norm_eps must be finite >= 0");
        }
        if !self.image_std.iter().all(|&s| s > 0.0 && s.is_finite()) {
            bail!("VisionTowerConfig image_std entries must be > 0");
        }
        Ok(())
    }
}

/// Linear layer of a vision tower: a weight in any format `LinearWeight` knows (FP16, NVFP4, MXFP8,
/// block FP8, ...) with an optional FP16 bias (`[out_features]`).
#[derive(Debug, Clone, Copy)]
pub struct VisionLinear {
    pub weight: LinearWeight,
    pub bias: Option<DevicePtr>,
}

impl VisionLinear {
    /// An FP16 weight `[out_features, in_features]`.
    pub fn fp16(
        weight: DevicePtr,
        bias: Option<DevicePtr>,
        out_features: i32,
        in_features: i32,
    ) -> Self {
        Self {
            weight: LinearWeight::Fp16 {
                weight,
                n: out_features,
                k: in_features,
            },
            bias,
        }
    }

    pub fn out_features(&self) -> i32 {
        self.weight.out_features()
    }

    pub fn in_features(&self) -> i32 {
        self.weight.in_features()
    }

    /// Bytes of the GEMM workspace this layer needs at a large row count: a quantized weight is
    /// dequantized to FP16 first (`onecat_plan::dequant_workspace_bytes`), an FP16 weight
    /// needs none.
    pub fn gemm_workspace_bytes(&self) -> usize {
        match self.weight {
            LinearWeight::Fp16 { .. } => 0,
            _ => onecat_plan::dequant_workspace_bytes(
                self.out_features() as usize,
                self.in_features() as usize,
            ),
        }
    }

    /// `output = input * weight^T + bias` (`beta` 0), or `output += ...` (`beta` 1, FP16 weights only:
    /// the quantized GEMMs have no accumulate form, so a quantized layer is refused with `beta` != 0).
    /// `workspace` is the dequantization workspace (see [`Self::gemm_workspace_bytes`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        sess: &Session,
        input: DevicePtr,
        output: DeviceMutPtr,
        m: i32,
        beta: f32,
        workspace: &DeviceView,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_alpha(sess, input, output, m, 1.0, beta, workspace, stream)
    }

    /// [`Self::forward`] with the product scaled by `alpha` (FP16 weights only, like `beta` != 0).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_alpha(
        &self,
        sess: &Session,
        input: DevicePtr,
        output: DeviceMutPtr,
        m: i32,
        alpha: f32,
        beta: f32,
        workspace: &DeviceView,
        stream: OnecatStream,
    ) -> Result<()> {
        match self.weight {
            LinearWeight::Fp16 { weight, n, k } => {
                let desc = OnecatGemmFp16Desc {
                    a: input.as_ptr(),
                    b: weight.as_ptr(),
                    bias: DevicePtr::from_opt(self.bias).as_ptr(),
                    c: output.as_mut_ptr(),
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                    out_fp32: false,
                    accumulate_fp32: true,
                    row_invariant: false,
                };
                ops_linear::gemm_fp16(sess, &desc, stream)
            }
            _ => {
                if alpha != 1.0 || beta != 0.0 {
                    bail!(
                        "a quantized VisionLinear computes input * weight^T + bias only \
                         (alpha {alpha}, beta {beta})"
                    );
                }
                self.weight.forward_bias(
                    sess,
                    input.as_ptr(),
                    DevicePtr::from_opt(self.bias).as_ptr(),
                    output.as_mut_ptr(),
                    m,
                    workspace.as_mut_ptr(),
                    workspace.len(),
                    stream,
                )
            }
        }
    }

    pub(crate) fn check_dims(
        &self,
        name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<()> {
        if let LinearWeight::Fp16 { weight, .. } = self.weight
            && weight.is_null()
        {
            bail!("VisionLinear '{name}' has null weight pointer");
        }
        if self.out_features() as usize != expected_out
            || self.in_features() as usize != expected_in
        {
            bail!(
                "VisionLinear '{name}' [{}x{}] != expected [{expected_out}x{expected_in}]",
                self.out_features(),
                self.in_features()
            );
        }
        Ok(())
    }
}

impl VisionLinear {
    /// `accum += input * W^T (+ bias)` for `m` rows. An FP16 layer accumulates in the GEMM; a
    /// quantized layer cannot, so it writes `scratch` and adds it to `accum`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_accumulate(
        &self,
        sess: &Session,
        input: DevicePtr,
        accum: DeviceMutPtr,
        scratch: DeviceMutPtr,
        m: i32,
        workspace: &DeviceView,
        stream: OnecatStream,
    ) -> Result<()> {
        if matches!(self.weight, LinearWeight::Fp16 { .. }) {
            return self.forward(sess, input, accum, m, 1.0, workspace, stream);
        }
        self.forward(sess, input, scratch, m, 0.0, workspace, stream)?;
        ops_norm::add_fp16(
            accum.as_const(),
            scratch.as_const(),
            accum,
            i64::from(m) * i64::from(self.out_features()),
            stream,
        )
    }
}

/// FP16 LayerNorm (when `beta.is_some()`) or RMSNorm (when `beta.is_none()`) parameters.
#[derive(Debug, Clone, Copy)]
pub struct VisionLayerNormWeights {
    pub gamma: DevicePtr,
    pub beta: Option<DevicePtr>,
}

/// Vision Transformer FFN weight layout (standard GELU 2-layer MLP or Qwen2.5-VL SwiGLU 3-layer MLP).
#[derive(Debug, Clone, Copy)]
pub enum VisionMlpWeights {
    Gelu {
        fc1: VisionLinear,
        fc2: VisionLinear,
    },
    SwiGlu {
        gate_proj: VisionLinear,
        up_proj: VisionLinear,
        down_proj: VisionLinear,
        /// Clamp of the gate (upper) and the up projection (both sides); `0.0` = no clamp.
        limit: f32,
    },
}

/// RMSNorm weights of the query and the key, applied per head before the rotary embedding.
#[derive(Debug, Clone, Copy)]
pub struct VisionQkNormWeights {
    /// `[head_dim]` FP16 gamma of the query norm.
    pub q: DevicePtr,
    /// `[head_dim]` FP16 gamma of the key norm.
    pub k: DevicePtr,
    pub eps: f32,
}

/// Weights for one Vision Transformer encoder block.
#[derive(Debug, Clone, Copy)]
pub struct VisionBlockWeights {
    pub norm1: VisionLayerNormWeights,
    pub qkv: VisionLinear,
    pub qk_norm: Option<VisionQkNormWeights>,
    pub out_proj: VisionLinear,
    pub norm2: VisionLayerNormWeights,
    pub mlp: VisionMlpWeights,
}

/// Merger of the GLM tower: a downsample GEMM over each merge group, a projection, LayerNorm,
/// exact GELU, then a clamped SwiGLU MLP.
#[derive(Debug, Clone, Copy)]
pub struct VisionGatedMerger {
    /// `[text_hidden, merged_dim]`, `merged_dim = hidden * merge * merge`.
    pub downsample: VisionLinear,
    /// `[text_hidden, text_hidden]`.
    pub proj: VisionLinear,
    /// LayerNorm over `text_hidden`; `beta` is required.
    pub norm: VisionLayerNormWeights,
    pub norm_eps: f32,
    /// `[projector_hidden, text_hidden]`.
    pub gate_proj: VisionLinear,
    pub up_proj: VisionLinear,
    /// `[text_hidden, projector_hidden]`.
    pub down_proj: VisionLinear,
    /// See `VisionMlpWeights::SwiGlu::limit`.
    pub limit: f32,
}

/// The tower's output stage after the spatial merge.
#[derive(Debug, Clone)]
pub enum VisionProjector {
    /// `fc1 -> tanh GELU -> fc2`.
    GeluMlp {
        fc1: VisionLinear,
        fc2: VisionLinear,
    },
    GatedMerger(Box<VisionGatedMerger>),
}

impl VisionProjector {
    fn linears(&self) -> Vec<&VisionLinear> {
        match self {
            Self::GeluMlp { fc1, fc2 } => vec![fc1, fc2],
            Self::GatedMerger(m) => vec![
                &m.downsample,
                &m.proj,
                &m.gate_proj,
                &m.up_proj,
                &m.down_proj,
            ],
        }
    }

    fn is_gated(&self) -> bool {
        matches!(self, Self::GatedMerger(_))
    }
}

/// Full weight set for a Vision Transformer tower and its projector.
#[derive(Debug, Clone)]
pub struct VisionTowerWeights {
    pub patch_embed: VisionLinear,
    pub pos_embed: Option<VisionPosEmbed>,
    pub blocks: Vec<VisionBlockWeights>,
    pub post_norm: Option<VisionLayerNormWeights>,
    pub projector: VisionProjector,
}

impl VisionTowerWeights {
    /// The dequantization workspaces the tower needs: the largest quantized layer of the patch
    /// embedding and the blocks, and the largest of the projector.
    pub fn dequant_bytes(&self) -> VisionDequantBytes {
        let largest = |linears: &[&VisionLinear]| {
            linears
                .iter()
                .map(|lin| lin.gemm_workspace_bytes())
                .max()
                .unwrap_or(0)
        };
        let mut linears = vec![&self.patch_embed];
        for blk in &self.blocks {
            linears.extend([&blk.qkv, &blk.out_proj]);
            match &blk.mlp {
                VisionMlpWeights::Gelu { fc1, fc2 } => linears.extend([fc1, fc2]),
                VisionMlpWeights::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                    ..
                } => linears.extend([gate_proj, up_proj, down_proj]),
            }
        }
        VisionDequantBytes {
            blocks: largest(&linears),
            projector: largest(&self.projector.linears()),
        }
    }

    /// Whether the projector is the gated merger (which sizes the workspace differently).
    pub fn has_gated_merger(&self) -> bool {
        self.projector.is_gated()
    }
}
