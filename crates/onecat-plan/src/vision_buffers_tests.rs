// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The sizes of a vision tower's buffers for the shape of the GLM-5.3-Flash
// checkpoint. No GPU.

use crate::vision_buffers::{
    VISION_ROWS_PER_CHUNK, VisionBufferBytes, VisionDequantBytes, VisionWorkspaceDims,
};

/// The tower of the GLM-5.3-Flash checkpoint (`vision_config` of its `config.json`).
pub(crate) fn glm_dims() -> VisionWorkspaceDims {
    VisionWorkspaceDims {
        fetched_block_bytes: 0,
        hidden_size: 1024,
        intermediate_size: 4096,
        head_dim: 64,
        patch_dim: 3 * 2 * 14 * 14,
        merge_size: 2,
        projector_hidden_size: 10240,
        text_hidden_size: 4096,
        rows_per_chunk: VISION_ROWS_PER_CHUNK,
        gated_blocks: true,
        gated_merger: true,
        has_pos_embed: false,
        qk_norm: false,
        split_slack_rows: 256,
    }
}

/// Its largest linears: 4096 x 1024 in the blocks, 10240 x 4096 in the projector.
pub(crate) const GLM_DEQUANT: VisionDequantBytes = VisionDequantBytes {
    blocks: 4096 * 1024 * 2,
    projector: 10240 * 4096 * 2,
};

/// The tower's buffers for the checkpoint's largest image, 8000 merged tokens (32000 patches), in
/// a step of 4096 tokens.
#[test]
fn the_tower_buffers_follow_the_real_checkpoint_numbers() {
    let dims = glm_dims();
    let bytes = dims.buffer_bytes(32000, 1, 4096, GLM_DEQUANT);
    assert_eq!(bytes.hidden, 32000 * 1024 * 2);
    assert_eq!(bytes.rgb_u8, 32000 * 1176);
    assert_eq!(bytes.rope_cos, 32000 * 32 * 4);
    // The encode's output holds the batch; the rows a step keeps are its own tokens at most,
    // however many rows the images it cuts have.
    assert_eq!(bytes.vision_embeds, (8000 + 64) * 4096 * 2);
    assert_eq!(bytes.step_embeds, 4096 * 4096 * 2);
    assert_eq!(bytes.vision_positions, 4096 * 4);
    let step_1024 = dims.buffer_bytes(32000, 1, 1024, GLM_DEQUANT);
    assert_eq!(step_1024.step_embeds, 1024 * 4096 * 2);
    // The normalized rows and the QKV projection are one chunk, not the batch.
    assert_eq!(bytes.normed, 4096 * 1024 * 2);
    assert_eq!(bytes.qkv, 4096 * 1024 * 3 * 2);
    // The merger, 10240 wide, takes the 1638 merge groups that fill the MLP buffers of a chunk of
    // the blocks, 4096 wide: it does not widen them.
    assert_eq!(dims.merger_rows_per_chunk(), 1638);
    assert_eq!(bytes.mlp_mid, 4096 * 4096 * 2);
    assert_eq!(bytes.mlp_aux, 4096 * 4096 * 2);
    assert_eq!(bytes.mlp_gate_up, 4096 * 4096 * 4);
    assert_eq!(bytes.merger_scratch, 2 * 1638 * 4096 * 2);
    // The blocks dequantize 4096 x 1024 at most, the projector 10240 x 4096.
    assert_eq!(bytes.block_workspace, 4096 * 1024 * 2);
    assert_eq!(bytes.projector_workspace, 10240 * 4096 * 2);
    // GLM has no position embedding and a gated merger.
    assert_eq!(bytes.pos_embed, 0);
    assert_eq!(bytes.proj_mid, 0);
}

/// A tower that does not chunk (`usize::MAX` rows) runs its merger in one chunk too, and a merger
/// no wider than the blocks' MLP takes the blocks' rows.
#[test]
fn the_merger_chunk_follows_the_width_of_the_mlp_buffers() {
    let mut dims = glm_dims();
    dims.rows_per_chunk = usize::MAX;
    assert!(dims.merger_rows_per_chunk() > usize::MAX / 4);
    dims.rows_per_chunk = 4096;
    dims.projector_hidden_size = dims.intermediate_size / 2;
    assert_eq!(dims.merger_rows_per_chunk(), 4096);
    // A batch smaller than a chunk: the buffers take the rows of the batch, and the wider of the
    // blocks' MLP (1600 patches of 4096) and the merger's (400 groups of 10240) sizes them.
    let dims = glm_dims();
    let small = dims.buffer_bytes(1600, 1, 0, VisionDequantBytes::default());
    assert_eq!(small.mlp_mid, 1600 * 4096 * 2);
    assert_eq!(small.merger_scratch, 2 * 400 * 4096 * 2);
    // A merger four times as wide as the checkpoint's sizes them instead.
    let mut wide = dims;
    wide.projector_hidden_size *= 4;
    let small = wide.buffer_bytes(1600, 1, 0, VisionDequantBytes::default());
    assert_eq!(small.mlp_mid, 400 * 40960 * 2);
}

/// The two further SwiGLU buffers exist only where a SwiGLU runs: in the blocks or in the merger.
#[test]
fn the_swiglu_buffers_follow_the_gated_parts_of_the_tower() {
    let mut dims = glm_dims();
    for (gated_blocks, gated_merger) in [(false, false), (false, true), (true, false)] {
        (dims.gated_blocks, dims.gated_merger) = (gated_blocks, gated_merger);
        let bytes = dims.buffer_bytes(1600, 1, 0, VisionDequantBytes::default());
        let gated = usize::from(gated_blocks || gated_merger);
        assert_eq!(bytes.mlp_aux, gated * bytes.mlp_mid);
        assert_eq!(bytes.mlp_gate_up, gated * bytes.mlp_mid * 2);
        assert!(bytes.mlp_mid > 0);
    }
}

/// The ranks of a split batch exchange keys, values and projected rows in equal shares: those
/// buffers hold the padded shares, and `q` does too where the normalized keys are built in it.
#[test]
fn what_the_ranks_exchange_is_padded_to_equal_shares() {
    let mut dims = glm_dims();
    let padded = (1600 + 256) * 1024 * 2;
    for qk_norm in [false, true] {
        dims.qk_norm = qk_norm;
        let bytes = dims.buffer_bytes(1600, 1, 0, VisionDequantBytes::default());
        assert_eq!((bytes.k, bytes.v), (padded, padded));
        assert_eq!(bytes.q, if qk_norm { padded } else { bytes.hidden });
        assert_eq!(bytes.attn_out, bytes.hidden);
        assert_eq!(bytes.vision_embeds, (400 + 64) * 4096 * 2);
    }
}

/// The tower's buffers are all accounted for: the named list covers every field.
#[test]
fn every_tower_buffer_is_named_and_counted() {
    let bytes = glm_dims().buffer_bytes(32000, 1, 1024, GLM_DEQUANT);
    assert_eq!(VisionBufferBytes::NAMES.len(), bytes.fields().len());
    assert_eq!(bytes.total(), bytes.fields().into_iter().sum::<usize>());
    assert!(bytes.total() > bytes.persistent_bytes());
}
