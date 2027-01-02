// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The buffers of a vision tower's encode and the one formula that sizes them.
//
// The runtime (`onecat-vision`, whose `VisionWorkspace` is a `VisionBuffers` of device views)
// sizes every buffer by `VisionWorkspaceDims::buffer_bytes`, and a caller that places the buffers
// itself sizes them by the same formula. The activations of the blocks' norms, QKV projection and
// MLP and of the gated merger are chunks of rows, so they do not grow with the image; what holds
// the whole batch is the residual stream, q, k, v, the attention's output and the encode's output.

/// Patch rows per chunk of the norms, the QKV projection and the MLP of a block: the activation
/// buffers of those stay at this many rows however large the image is. The gated merger takes the
/// rows that fill the same MLP buffers (`VisionWorkspaceDims::merger_rows_per_chunk`).
pub const VISION_ROWS_PER_CHUNK: usize = 4096;
/// Merged tokens one encode batch holds at most, unless a single image is larger: more images are
/// encoded in several batches (`VisionBridge`). It is also the largest picture a Qwen checkpoint is
/// read at.
pub const VISION_BATCH_MERGED_TOKENS: usize = 4096;

/// Bytes of the workspace a quantized linear `[out, inn]` is dequantized into for its GEMM: the
/// weight in FP16.
pub const fn dequant_workspace_bytes(out: usize, inn: usize) -> usize {
    out * inn * 2
}

/// Every buffer of the encode, by role; `VisionBufferBytes` sizes them and the runtime's workspace
/// holds device views of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionBuffers<T> {
    pub rgb_u8: T,
    pub cu_seqlens: T,
    pub grid_hw: T,
    pub rope_cos: T,
    pub rope_sin: T,
    pub patches_fp16: T,
    pub pos_embed: T,
    /// The residual stream `[patches, hidden]`.
    pub hidden: T,
    /// One chunk of normalized rows: the input of the QKV projection, then of the MLP.
    pub normed: T,
    pub qkv: T,
    /// `[patches, hidden]`: the query, then the attention's output projection, which the second
    /// norm of the block reads. With a q/k norm it also takes the normalized key of the whole
    /// batch, and is then padded as `k` is.
    pub q: T,
    /// `[patches + split slack, hidden]`: the key; after the blocks, the post norm's output, which
    /// the merge reads. `k` and `v` hold the keys and values of the whole batch, which the ranks of
    /// a split batch exchange in equal shares.
    pub k: T,
    pub v: T,
    pub attn_out: T,
    pub mlp_mid: T,
    /// With `mlp_gate_up`, the two further buffers of a SwiGLU: empty without one.
    pub mlp_aux: T,
    pub mlp_gate_up: T,
    pub merged: T,
    pub proj_mid: T,
    pub merger_scratch: T,
    /// Dequantization workspace of the patch embedding and the blocks.
    pub block_workspace: T,
    /// Dequantization workspace of the projector.
    pub projector_workspace: T,
    /// The projected rows `[merged tokens, text hidden]` of one encode batch, padded to the equal
    /// shares the ranks of a split batch exchange: the encode's output when `step_embeds` do not
    /// hold it.
    pub vision_embeds: T,
    /// The rows a step scatters `[step rows, text hidden]`, in the order of `vision_positions`:
    /// the encode's output when they hold the batch, copies of the step's rows otherwise.
    pub step_embeds: T,
    pub vision_positions: T,
    /// The block that runs, when the ranks keep one copy of the encoder's blocks together:
    /// empty when every block lies on this GPU.
    pub fetched_block: T,
}

/// Dequantization workspaces of a tower, in bytes. The blocks and the projector never run
/// together, and the projector's linears are far larger, so each part has its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionDequantBytes {
    /// The largest quantized linear of the patch embedding and the blocks.
    pub blocks: usize,
    /// The largest quantized linear of the projector.
    pub projector: usize,
}

pub type VisionBufferBytes = VisionBuffers<usize>;

/// The fields of `VisionBuffers` in one list: the accessors that visit every buffer are generated
/// from it, so a buffer added here cannot be missed by one of them.
macro_rules! vision_fields {
    ($($field:ident),+ $(,)?) => {
        impl<T> VisionBuffers<T> {
            /// The buffers' names, in the order of `fields`.
            pub const NAMES: &'static [&'static str] = &[$(stringify!($field)),+];
            pub fn fields(&self) -> Vec<&T> {
                vec![$(&self.$field),+]
            }

            pub fn fields_mut(&mut self) -> Vec<&mut T> {
                vec![$(&mut self.$field),+]
            }

            pub fn map<U>(&self, mut f: impl FnMut(&T) -> U) -> VisionBuffers<U> {
                VisionBuffers { $($field: f(&self.$field)),+ }
            }

        }
    };
}

vision_fields!(
    rgb_u8,
    cu_seqlens,
    grid_hw,
    rope_cos,
    rope_sin,
    patches_fp16,
    pos_embed,
    hidden,
    normed,
    qkv,
    q,
    k,
    v,
    attn_out,
    mlp_mid,
    mlp_aux,
    mlp_gate_up,
    merged,
    proj_mid,
    merger_scratch,
    block_workspace,
    projector_workspace,
    vision_embeds,
    step_embeds,
    vision_positions,
    fetched_block,
);

impl VisionBufferBytes {
    /// Bytes of the buffers that outlive the encode.
    pub fn persistent_bytes(&self) -> usize {
        self.step_embeds + self.vision_positions
    }

    /// Bytes of every buffer, each one of its own.
    pub fn total(&self) -> usize {
        self.fields().into_iter().sum()
    }
}

/// The shape of a tower's encode, from which every buffer is sized.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionWorkspaceDims {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    /// Values of one patch (`channels * temporal * patch * patch`).
    pub patch_dim: usize,
    pub merge_size: usize,
    pub projector_hidden_size: usize,
    pub text_hidden_size: usize,
    pub rows_per_chunk: usize,
    /// The blocks' MLP is a SwiGLU.
    pub gated_blocks: bool,
    /// The projector is the gated merger (GLM), not the GELU MLP (Qwen).
    pub gated_merger: bool,
    /// The tower adds a learned position embedding (Qwen), a buffer of its own.
    pub has_pos_embed: bool,
    /// The blocks normalize q and k per head.
    pub qk_norm: bool,
    /// Patches that the equal shares of a batch split over the ranks of a group can add to it, at
    /// most: what the ranks exchange is padded by them.
    pub split_slack_rows: usize,
    /// Bytes to which one block is fetched before it runs, when the ranks keep one copy of the
    /// blocks together; 0 when every block lies on this GPU.
    pub fetched_block_bytes: usize,
}

impl VisionWorkspaceDims {
    /// Merge groups per chunk of the gated merger. Its SwiGLU runs in the MLP buffers of the
    /// blocks, which hold `rows_per_chunk` rows of the blocks' MLP width: the merger, whose SwiGLU
    /// is `projector_hidden_size` wide, takes as many rows as fit the same bytes, so it does not
    /// widen those buffers.
    pub fn merger_rows_per_chunk(&self) -> usize {
        // In `u128`: `rows_per_chunk` is `usize::MAX` for a tower that does not chunk.
        let width = self
            .projector_hidden_size
            .max(self.intermediate_size)
            .max(1);
        let rows = self.rows_per_chunk as u128 * self.intermediate_size as u128 / width as u128;
        usize::try_from(rows).unwrap_or(usize::MAX).max(1)
    }

    /// Size of every buffer for a batch of `patches` patches in `images` images and a step that
    /// scatters `step_rows` rows.
    pub fn buffer_bytes(
        &self,
        patches: usize,
        images: usize,
        step_rows: usize,
        dequant: VisionDequantBytes,
    ) -> VisionBufferBytes {
        let merged = patches.div_ceil(self.merge_size * self.merge_size);
        let patch_chunk = patches.min(self.rows_per_chunk);
        let merged_chunk = merged.min(self.merger_rows_per_chunk());
        // Values of one chunk in the MLP buffers: the blocks' MLP, or the gated merger's SwiGLU
        // (the larger only when the batch is smaller than a chunk of the blocks).
        let mlp_values = (patch_chunk * self.intermediate_size).max(if self.gated_merger {
            merged_chunk * self.projector_hidden_size
        } else {
            0
        });
        let hidden = patches * self.hidden_size * 2;
        // What the ranks exchange comes in equal shares, the last one padded.
        let gathered = patches + self.split_slack_rows;
        let gathered_hidden = gathered * self.hidden_size * 2;
        let gathered_merged = gathered.div_ceil(self.merge_size * self.merge_size);
        // Values the two further SwiGLU buffers hold: the blocks' or the gated merger's.
        let gated_values = if self.gated_blocks || self.gated_merger {
            mlp_values
        } else {
            0
        };
        VisionBufferBytes {
            rgb_u8: patches * self.patch_dim,
            cu_seqlens: (images + 1) * 4,
            grid_hw: images * 8,
            rope_cos: patches * (self.head_dim / 2) * 4,
            rope_sin: patches * (self.head_dim / 2) * 4,
            patches_fp16: patches * self.patch_dim * 2,
            pos_embed: if self.has_pos_embed { hidden } else { 0 },
            hidden,
            normed: patch_chunk * self.hidden_size * 2,
            qkv: patch_chunk * self.hidden_size * 3 * 2,
            q: if self.qk_norm {
                gathered_hidden
            } else {
                hidden
            },
            k: gathered_hidden,
            v: gathered_hidden,
            attn_out: hidden,
            mlp_mid: mlp_values * 2,
            mlp_aux: gated_values * 2,
            mlp_gate_up: gated_values * 4,
            merged: merged * self.hidden_size * self.merge_size * self.merge_size * 2,
            proj_mid: if self.gated_merger {
                0
            } else {
                merged * self.projector_hidden_size * 2
            },
            merger_scratch: if self.gated_merger {
                2 * merged_chunk * self.text_hidden_size * 2
            } else {
                0
            },
            block_workspace: dequant.blocks,
            projector_workspace: dequant.projector,
            vision_embeds: gathered_merged * self.text_hidden_size * 2,
            step_embeds: step_rows * self.text_hidden_size * 2,
            vision_positions: step_rows * 4,
            fetched_block: self.fetched_block_bytes,
        }
    }
}
