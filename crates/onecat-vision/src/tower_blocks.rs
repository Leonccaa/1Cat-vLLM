// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The parts of one Vision Tower pass that run in row chunks: the attention half and
// the MLP half of an encoder block, and the GLM gated merger.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, DeviceView, OnecatDtype, OnecatRmsNormDesc, OnecatSplit4WayDesc,
    OnecatStream, OnecatVisionLayerNormDesc, OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, Session,
};

use crate::tower::{VisionTower, apply_vision_norm};
use crate::tower_split::PatchShare;
use crate::tower_types::{
    VisionBlockWeights, VisionGatedMerger, VisionLinear, VisionMlpWeights, VisionProjector,
    VisionTowerConfig,
};
use crate::workspace::VisionWorkspace;

/// The rows of an encode batch that a block runs on this rank.
#[derive(Clone, Copy)]
pub(crate) struct BatchRows<'a> {
    /// Patches and images of the whole batch: what the attention reads.
    pub total_patches: i32,
    pub num_images: i32,
    /// The patches this rank runs, and the group the batch is split over, if it is.
    pub share: PatchShare,
    pub group: Option<&'a Comm>,
}

impl VisionTower {
    /// Attention half of one block: in row chunks the first norm and the QKV projection, then the
    /// optional per-head q/k RMSNorm, the 2D rotary embedding, the varlen attention and the output
    /// projection into `q`. The norm writes one chunk of rows (`normed`), which the projection
    /// reads before the next chunk: no buffer of the whole batch holds the normalized rows.
    /// `add_pos_embed` (the first block of a tower with a position embedding) fuses
    /// `hidden += pos_embed` into the norm.
    ///
    /// Every buffer holds this rank's rows from its start, but `k` and `v` hold those of the whole
    /// batch: a rank of a split batch writes its share at its place, gathers the others' and
    /// attends with its own queries.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_attention(
        &self,
        sess: &Session,
        ws: &VisionWorkspace,
        blk: &VisionBlockWeights,
        add_pos_embed: bool,
        batch: BatchRows<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let BatchRows {
            total_patches,
            num_images,
            share,
            group,
        } = batch;
        let own_patches = share.rows as i32;
        let hidden = self.config.hidden_size as i32;
        let num_heads = self.config.num_heads as i32;
        let head_dim = self.config.head_dim as i32;
        let row_bytes = self.config.hidden_size * 2;
        let own_offset = share.first * row_bytes;
        let own_k = DeviceMutPtr::from(&ws.bufs.k).byte_add(own_offset);
        let own_v = DeviceMutPtr::from(&ws.bufs.v).byte_add(own_offset);
        for (start, rows) in row_chunks(own_patches, self.config.rows_per_chunk) {
            let residual = DeviceMutPtr::from(&ws.bufs.hidden).byte_add(start * row_bytes);
            let (res_in, res_out) = if add_pos_embed {
                (
                    Some(DevicePtr::from(&ws.bufs.pos_embed).byte_add(start * row_bytes)),
                    Some(residual),
                )
            } else {
                (None, None)
            };
            apply_vision_norm(
                &blk.norm1,
                residual.as_const(),
                res_in,
                DeviceMutPtr::from(&ws.bufs.normed),
                res_out,
                rows,
                hidden,
                self.config.layer_norm_eps,
                stream,
            )?;
            blk.qkv.forward(
                sess,
                DevicePtr::from(&ws.bufs.normed),
                DeviceMutPtr::from(&ws.bufs.qkv),
                rows,
                0.0,
                &ws.bufs.block_workspace,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: ws.bufs.qkv.as_ptr(),
                    out0: DeviceMutPtr::from(&ws.bufs.q)
                        .byte_add(start * row_bytes)
                        .as_mut_ptr(),
                    out1: own_k.byte_add(start * row_bytes).as_mut_ptr(),
                    out2: own_v.byte_add(start * row_bytes).as_mut_ptr(),
                    out3: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens: rows,
                    d0: hidden,
                    d1: hidden,
                    d2: hidden,
                    d3: 0,
                },
                stream,
            )?;
        }
        // The norm, GEMM and attention calls get distinct input and output buffers: each result
        // goes to one that is free at that point. With the q/k norm: the normalized q to
        // `attn_out`, the normalized k to `q` (dead once its norm has read it), the attention
        // output to `k`. Without it, q and k stay put and the attention output goes to
        // `attn_out`. Either way the output projection writes `q`, whose content is dead by then.
        // `k_buf` holds the keys of the whole batch, `own_k_buf` is this rank's place in it.
        let (q_buf, k_buf, own_k_buf, out_buf) = if let Some(qk) = &blk.qk_norm {
            let normed_k = DeviceMutPtr::from(&ws.bufs.q).byte_add(own_offset);
            for (gamma, src, dst) in [
                (
                    qk.q,
                    DevicePtr::from(&ws.bufs.q),
                    DeviceMutPtr::from(&ws.bufs.attn_out),
                ),
                (qk.k, own_k.as_const(), normed_k),
            ] {
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: src.as_ptr(),
                        weight: gamma.as_ptr(),
                        output: dst.as_mut_ptr(),
                        num_tokens: own_patches * num_heads,
                        hidden_size: head_dim,
                        eps: qk.eps,
                        gemma_style: false,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            (&ws.bufs.attn_out, &ws.bufs.q, normed_k, &ws.bufs.k)
        } else {
            (&ws.bufs.q, &ws.bufs.k, own_k, &ws.bufs.attn_out)
        };
        ops_vision::rope_2d_fp16(
            &OnecatVisionRope2dDesc {
                q_inout: q_buf.as_mut_ptr(),
                k_inout: own_k_buf.as_mut_ptr(),
                rotary_pos_cos: DevicePtr::from(&ws.bufs.rope_cos).as_typed_ptr::<f32>(),
                rotary_pos_sin: DevicePtr::from(&ws.bufs.rope_sin).as_typed_ptr::<f32>(),
                total_tokens: own_patches,
                num_heads,
                head_dim,
                neox_style: self.config.neox_rope,
            },
            stream,
        )?;
        let sdpa = OnecatVisionSdpaDesc {
            q: q_buf.as_ptr(),
            k: k_buf.as_ptr(),
            v: ws.bufs.v.as_ptr(),
            cu_seqlens: DevicePtr::from(&ws.bufs.cu_seqlens).as_typed_ptr::<i32>(),
            output: out_buf.as_mut_ptr(),
            total_tokens: total_patches,
            num_images,
            num_heads,
            head_dim,
            softmax_scale: 1.0f32 / (head_dim as f32).sqrt(),
        };
        if let Some(c) = group {
            for (own, all) in [(own_k_buf, k_buf), (own_v, &ws.bufs.v)] {
                ops_comm::all_gather(
                    c,
                    own.as_const(),
                    DeviceMutPtr::from(all),
                    share.stride * self.config.hidden_size,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            ops_vision::varlen_sdpa_rows_fp16(&sdpa, share.first as i32, own_patches, stream)?;
        } else {
            ops_vision::varlen_sdpa(&sdpa, stream)?;
        }
        blk.out_proj.forward(
            sess,
            DevicePtr::from(out_buf),
            DeviceMutPtr::from(&ws.bufs.q),
            own_patches,
            0.0,
            &ws.bufs.block_workspace,
            stream,
        )
    }

    /// MLP half of one block in row chunks: the second norm, which adds the attention's output
    /// projection (`q`) to `hidden` and normalizes the sum into the chunk `normed`, and the MLP,
    /// which adds its output to `hidden`. Once the MLP's first layer has read `normed`, the chunk
    /// takes the quantized last layer's output.
    pub(crate) fn encode_mlp(
        &self,
        sess: &Session,
        ws: &VisionWorkspace,
        blk: &VisionBlockWeights,
        patches: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let row_bytes = self.config.hidden_size * 2;
        let inter = self.config.intermediate_size as i32;
        let workspace = &ws.bufs.block_workspace;
        for (start, rows) in row_chunks(patches, self.config.rows_per_chunk) {
            let accum = DeviceMutPtr::from(&ws.bufs.hidden).byte_add(start * row_bytes);
            let scratch = DeviceMutPtr::from(&ws.bufs.normed);
            let input = scratch.as_const();
            apply_vision_norm(
                &blk.norm2,
                DevicePtr::from(&ws.bufs.q).byte_add(start * row_bytes),
                Some(accum.as_const()),
                scratch,
                Some(accum),
                rows,
                self.config.hidden_size as i32,
                self.config.layer_norm_eps,
                stream,
            )?;
            match &blk.mlp {
                VisionMlpWeights::Gelu { fc1, fc2 } => {
                    fc1.forward(
                        sess,
                        input,
                        DeviceMutPtr::from(&ws.bufs.mlp_mid),
                        rows,
                        0.0,
                        workspace,
                        stream,
                    )?;
                    ops_vision::gelu_fp16(
                        DevicePtr::from(&ws.bufs.mlp_mid),
                        DeviceMutPtr::from(&ws.bufs.mlp_mid),
                        i64::from(rows) * i64::from(inter),
                        stream,
                    )?;
                    fc2.forward_accumulate(
                        sess,
                        DevicePtr::from(&ws.bufs.mlp_mid),
                        accum,
                        scratch,
                        rows,
                        workspace,
                        stream,
                    )?;
                }
                VisionMlpWeights::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                    limit,
                } => {
                    self.encode_swiglu(
                        sess,
                        ws,
                        (gate_proj, up_proj),
                        *limit,
                        input,
                        rows,
                        workspace,
                        stream,
                    )?;
                    down_proj.forward_accumulate(
                        sess,
                        DevicePtr::from(&ws.bufs.mlp_mid),
                        accum,
                        scratch,
                        rows,
                        workspace,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// `mlp_mid = silu(clamp(gate(input))) * clamp(up(input))` for `rows` rows, with the gate and
    /// up widths of `gate_up`; `workspace` is the dequantization workspace of their part of the
    /// tower.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_swiglu(
        &self,
        sess: &Session,
        ws: &VisionWorkspace,
        gate_up: (&VisionLinear, &VisionLinear),
        limit: f32,
        input: DevicePtr,
        rows: i32,
        workspace: &DeviceView,
        stream: OnecatStream,
    ) -> Result<()> {
        let (gate_proj, up_proj) = gate_up;
        let width = gate_proj.out_features();
        gate_proj.forward(
            sess,
            input,
            DeviceMutPtr::from(&ws.bufs.mlp_mid),
            rows,
            0.0,
            workspace,
            stream,
        )?;
        up_proj.forward(
            sess,
            input,
            DeviceMutPtr::from(&ws.bufs.mlp_aux),
            rows,
            0.0,
            workspace,
            stream,
        )?;
        ops_tensor::concat_2way_fp16(
            DevicePtr::from(&ws.bufs.mlp_mid),
            DevicePtr::from(&ws.bufs.mlp_aux),
            DeviceMutPtr::from(&ws.bufs.mlp_gate_up),
            rows,
            width,
            width,
            stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            DevicePtr::from(&ws.bufs.mlp_gate_up),
            DeviceMutPtr::from(&ws.bufs.mlp_mid),
            rows,
            width,
            limit,
            stream,
        )
    }

    /// The GLM merger over `total_merged` merge groups in `merged`, in row chunks, into
    /// `output`. A chunk is as many groups as fill the MLP buffers of the blocks
    /// (`VisionWorkspaceDims::merger_rows_per_chunk`), in which its SwiGLU runs.
    pub(crate) fn encode_gated_merger(
        &self,
        sess: &Session,
        ws: &VisionWorkspace,
        merger: &VisionGatedMerger,
        total_merged: i32,
        output: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let text_hidden = self.config.text_hidden_size;
        let merged_row_bytes = self.config.merged_dim() * 2;
        let text_row_bytes = text_hidden * 2;
        let rows_per_chunk = self
            .config
            .workspace_dims(&self.weights)
            .merger_rows_per_chunk();
        let workspace = &ws.bufs.projector_workspace;
        let chunk_rows = (total_merged as usize).min(rows_per_chunk);
        let scratch_a = DeviceMutPtr::from(&ws.bufs.merger_scratch);
        let scratch_b = scratch_a.byte_add(chunk_rows * text_row_bytes);
        for (start, rows) in row_chunks(total_merged, rows_per_chunk) {
            let n = i64::from(rows) * text_hidden as i64;
            merger.downsample.forward(
                sess,
                DevicePtr::from(&ws.bufs.merged).byte_add(start * merged_row_bytes),
                scratch_a,
                rows,
                0.0,
                workspace,
                stream,
            )?;
            merger.proj.forward(
                sess,
                scratch_a.as_const(),
                scratch_b,
                rows,
                0.0,
                workspace,
                stream,
            )?;
            ops_vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: scratch_b.as_const().as_ptr(),
                    residual_in: DevicePtr::null().as_ptr(),
                    gamma: merger.norm.gamma.as_ptr(),
                    beta: DevicePtr::from_opt(merger.norm.beta).as_ptr(),
                    output: scratch_a.as_mut_ptr(),
                    residual_out: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens: rows,
                    hidden_size: text_hidden as i32,
                    eps: merger.norm_eps,
                },
                stream,
            )?;
            ops_vision::mgv_gelu_erf_fp16(scratch_a.as_const(), scratch_a, n, stream)?;
            self.encode_swiglu(
                sess,
                ws,
                (&merger.gate_proj, &merger.up_proj),
                merger.limit,
                scratch_a.as_const(),
                rows,
                workspace,
                stream,
            )?;
            merger.down_proj.forward(
                sess,
                DevicePtr::from(&ws.bufs.mlp_mid),
                output.byte_add(start * text_row_bytes),
                rows,
                0.0,
                workspace,
                stream,
            )?;
        }
        Ok(())
    }
}

/// `(first row, rows)` of each chunk of `total` rows.
fn row_chunks(total: i32, chunk_rows: usize) -> impl Iterator<Item = (usize, i32)> {
    let total = total as usize;
    (0..total).step_by(chunk_rows).map(move |start| {
        let rows = (total - start).min(chunk_rows);
        (start, rows as i32)
    })
}

pub(crate) fn check_projector(
    config: &VisionTowerConfig,
    projector: &VisionProjector,
) -> Result<()> {
    match projector {
        VisionProjector::GeluMlp { fc1, fc2 } => {
            fc1.check_dims(
                "projector_fc1",
                config.projector_hidden_size,
                config.merged_dim(),
            )?;
            fc2.check_dims(
                "projector_fc2",
                config.text_hidden_size,
                config.projector_hidden_size,
            )
        }
        VisionProjector::GatedMerger(m) => {
            let (text, wide) = (config.text_hidden_size, config.projector_hidden_size);
            m.downsample
                .check_dims("merger.downsample", text, config.merged_dim())?;
            m.proj.check_dims("merger.proj", text, text)?;
            m.gate_proj.check_dims("merger.gate_proj", wide, text)?;
            m.up_proj.check_dims("merger.up_proj", wide, text)?;
            m.down_proj.check_dims("merger.down_proj", text, wide)?;
            if m.norm.gamma.is_null() || m.norm.beta.is_none_or(DevicePtr::is_null) {
                bail!("the merger LayerNorm needs both gamma and beta");
            }
            Ok(())
        }
    }
}
