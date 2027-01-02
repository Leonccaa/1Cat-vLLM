// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-Rust Safe Vision Preprocessing & SM70 ViT Tower Crate.
//
// Strictly memory-safe: delegates every GPU operation to `onecat-ops::vision::*`
// and `onecat-ops::linear::gemm_fp16`.

#![forbid(unsafe_code)]

pub mod arch;
pub mod audio;
pub mod audio_tower;
mod audio_tower_load;
pub mod deepseek_vit;
pub mod gemma4_vit;
pub mod inkling2_vit;
pub mod load;
pub mod mrope;
mod muse_glimmer_layout;
pub mod muse_glimmer_vit;
pub mod pil_resample;
mod pixtral_preprocess;
pub mod pixtral_vit;
pub mod preprocess;
mod preprocess_decode;
mod preprocess_video;
pub mod tower;
mod tower_blocks;
mod tower_fetch;
mod tower_split;
mod tower_types;
mod whisper_decoder;
mod whisper_decoder_load;
mod workspace;

#[cfg(test)]
mod sdpa_select_tests;
#[cfg(test)]
mod tower_workspace_tests;
#[cfg(test)]
mod vision_linear_tests;

/// The ViT batcher can split between items, never inside a single image or video.
pub const MAX_VIT_SUBBATCH_MERGED_TOKENS: usize = onecat_plan::VISION_BATCH_MERGED_TOKENS;

pub use arch::{VisionAdapterConfig, VisionArch};
pub use audio::{
    AudioFeatures, AudioMelConfig, DEFAULT_AUDIO_SAMPLE_RATE, DecodedAudio, MAX_AUDIO_BYTES,
    MAX_AUDIO_SAMPLES, MAX_AUDIO_SECS, MelScale, decode_wav_mono_f32, decode_wav_mono_f32_to_rate,
    extract_log_mel_spectrogram,
};
pub use inkling2_vit::{
    INKLING2_CONTENT_IMAGE_TOKEN_ID, INKLING2_CONTENT_TEXT_TOKEN_ID, INKLING2_IMAGE_TOKEN_ID,
    INKLING2_MAX_IMAGE_TOKENS, INKLING2_MERGE_SIZE, INKLING2_PATCH_SIZE, INKLING2_TILE_SIZE,
    Inkling2VisionTower, detect_inkling2_vision_prefix, prepare_inkling2_image,
};
pub use load::{
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, DEFAULT_VISION_END_TOKEN_ID,
    DEFAULT_VISION_START_TOKEN_ID, VisionModelMetadata, VisionPosEmbed, has_vision_weights,
    interpolate_pos_embed_fp16, interpolate_pos_embed_rows_fp16,
};
pub use mrope::{build_mrope_3d_positions, default_mrope_section, resolve_mrope_config};
pub use pixtral_vit::{
    PIXTRAL_CLIP_MEAN, PIXTRAL_CLIP_STD, PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID,
    PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID, PIXTRAL_DEFAULT_IMAGE_TOKEN_ID,
    PIXTRAL_DEFAULT_MAX_IMAGE_EDGE, PIXTRAL_DEFAULT_MERGE_SIZE, PIXTRAL_DEFAULT_NORM_EPS,
    PIXTRAL_DEFAULT_PATCH_SIZE, PIXTRAL_DEFAULT_ROPE_THETA, PixtralGrid, PixtralVisionConfig,
    PixtralVisionTower, PixtralWorkspace, build_pixtral_rope_2d, plan_pixtral_grid,
    resize_rgb_bicubic,
};
pub use preprocess::{
    MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, MediaStepItem, PreparedVisionBatch, PreprocessConfig,
    ResizedGrid, RgbImage, Rope2DTables, Transparency, build_rope_2d_tables,
    decode_base64_data_url, decode_image_bytes, decode_image_data_url, decode_ppm, decode_raw_rgb,
    fnv1a_64_bytes, fnv1a_64_image, pack_rgb_patches, pack_rgb_video_slice,
    prepare_media_step_batch, prepare_step_vision_batch, prepare_video_batch, prepare_vision_batch,
    resize_rgb_bilinear, smart_resize_grid,
};
pub use tower::{
    VISION_ROWS_PER_CHUNK, VISION_ROWS_UNCHUNKED, VisionBlockWeights, VisionGatedMerger,
    VisionLayerNormWeights, VisionLinear, VisionMlpWeights, VisionProjector, VisionQkNormWeights,
    VisionTower, VisionTowerConfig, VisionTowerWeights,
};
pub use tower_fetch::is_tower_block_tensor;
pub use workspace::{EncodeTarget, VisionBufferViews, VisionWorkspace};
pub mod h3_image;
pub mod h3_video;

pub use audio_tower::{AudioTower, MIN_WHISPER_MEL_FRAMES};
pub use audio_tower_load::AudioTowerConfig;
pub use whisper_decoder::WhisperTranscription;
