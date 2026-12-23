// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Pure multimodal placeholder splitting, content-hash salting,
// DeepSeek-V4.1 / Qwen-VL / SigLIP grid planning, and span expansion helpers (0 unsafe).

use std::sync::Arc;

use anyhow::{Context, Result};
use onecat_engine::VisionImageInput;
use onecat_vision::deepseek_vit::plan_deepseek_v41_grid;
use onecat_vision::{
    PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID, PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID,
    PIXTRAL_DEFAULT_MAX_IMAGE_EDGE, RgbImage, VisionArch, VisionModelMetadata, fnv1a_64_image,
    plan_pixtral_grid, resize_rgb_bicubic, smart_resize_grid,
};

use super::vision_cache::PreparedPicture;
use super::{AUDIO_PLACEHOLDER, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER};

pub(super) fn split_media_placeholders(text: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut rest = text;
    loop {
        let next = [VISION_PLACEHOLDER, VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER]
            .into_iter()
            .filter_map(|ph| rest.find(ph).map(|pos| (pos, ph.len())))
            .min_by_key(|&(pos, _)| pos);
        match next {
            Some((pos, len)) => {
                segments.push(&rest[..pos]);
                rest = &rest[pos + len..];
            }
            None => {
                segments.push(rest);
                return segments;
            }
        }
    }
}

/// Hashes and resizes one decoded picture or video and lays out its tokens.
pub(super) fn prepare_media_item(
    is_video: bool,
    frames: Vec<RgbImage>,
    eff: &VisionModelMetadata,
) -> Result<PreparedPicture> {
    let first = frames
        .first()
        .context("video media item contains zero frames")?;
    let base_hash = if is_video {
        hash_video_frames(&frames)
    } else {
        fnv1a_64_image(first)
    };
    let decoded_bytes = frames.iter().map(|f| f.data.len()).sum();
    let mut tokens = Vec::new();
    let (input, grid_thw) =
        expand_single_media_item(is_video, frames, eff, base_hash, &mut tokens)?;
    Ok(PreparedPicture {
        tokens,
        input,
        grid_thw,
        decoded_bytes,
    })
}

fn hash_video_frames(frames: &[RgbImage]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64 ^ (frames.len() as u64);
    for frame in frames {
        acc ^= fnv1a_64_image(frame);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    acc
}

fn salt_content_hash(base_hash: u64, width: usize, height: usize, grid_thw: [i32; 3]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = base_hash;
    for v in [
        width as u64,
        height as u64,
        grid_thw[0] as u64,
        grid_thw[1] as u64,
        grid_thw[2] as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
    }
    h
}

fn resize_if_needed(img: RgbImage, h: usize, w: usize) -> Result<RgbImage> {
    if img.height == h && img.width == w {
        Ok(img)
    } else {
        resize_rgb_bicubic(&img, h, w)
    }
}

fn push_pixtral_grid_span(
    tokens: &mut Vec<i32>,
    meta: &VisionModelMetadata,
    merged_h: usize,
    merged_w: usize,
) -> usize {
    let offset = tokens.len();
    let img_tok = meta.image_token_id;
    let brk_tok = if meta.image_break_token_id >= 0 {
        meta.image_break_token_id
    } else {
        PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID
    };
    let end_tok = if meta.vision_end_token_id >= 0 {
        meta.vision_end_token_id
    } else {
        PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID
    };
    tokens.reserve(merged_h * (merged_w + 1));
    for r in 0..merged_h {
        tokens.resize(tokens.len() + merged_w, img_tok);
        tokens.push(if r + 1 == merged_h { end_tok } else { brk_tok });
    }
    offset
}

fn push_vision_span(tokens: &mut Vec<i32>, meta: &VisionModelMetadata, count: usize) -> usize {
    if meta.vision_start_token_id >= 0 {
        tokens.push(meta.vision_start_token_id);
    }
    let offset = tokens.len();
    tokens.resize(offset + count, meta.image_token_id);
    if meta.vision_end_token_id >= 0 {
        tokens.push(meta.vision_end_token_id);
    }
    offset
}

fn expand_single_media_item(
    is_video: bool,
    mut frames: Vec<RgbImage>,
    eff: &VisionModelMetadata,
    base_hash: u64,
    prompt_tokens: &mut Vec<i32>,
) -> Result<(VisionImageInput, [i32; 3])> {
    let first = frames
        .first()
        .context("video media item contains zero frames")?;
    if !is_video && eff.image_token_id == onecat_vision::INKLING2_IMAGE_TOKEN_ID {
        let tile = onecat_vision::INKLING2_TILE_SIZE;
        let max_toks = (eff.max_pixels / (tile * tile)).max(1);
        let (prepped, gthw, n_tok) = onecat_vision::prepare_inkling2_image(first, max_toks)?;
        let chash = salt_content_hash(base_hash, prepped.width, prepped.height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, n_tok);
        let mut v = VisionImageInput::new(prepped, chash, toff, n_tok);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    if !is_video && eff.arch == VisionArch::MistralPixtral {
        let max_edge = if eff.max_image_edge > 0 {
            eff.max_image_edge
        } else {
            PIXTRAL_DEFAULT_MAX_IMAGE_EDGE
        };
        let default_cap = max_edge.saturating_mul(max_edge);
        let max_px_override =
            (eff.max_pixels > 0 && eff.max_pixels < default_cap).then_some(eff.max_pixels);
        let pg = plan_pixtral_grid(
            first.height,
            first.width,
            eff.patch_size,
            eff.merge_size,
            max_edge,
            max_px_override,
        )?;
        let gthw = [1i32, pg.merged_h as i32, pg.merged_w as i32];
        let chash = salt_content_hash(base_hash, pg.width, pg.height, gthw);
        let n_prompt = pg.num_prompt_tokens();
        let toff = push_pixtral_grid_span(prompt_tokens, eff, pg.merged_h, pg.merged_w);
        let resized = resize_rgb_bicubic(&frames.remove(0), pg.height, pg.width)?;
        let mut v = VisionImageInput::new(resized, chash, toff, n_prompt);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    if eff.arch == VisionArch::MuseGlimmer {
        anyhow::ensure!(
            !is_video,
            "video input is not supported for this model; send pictures"
        );
        let cell = eff.patch_size * eff.merge_size;
        let max_tok = eff.max_image_tokens.max(1);
        let (ch, cw) = onecat_vision::muse_glimmer_vit::plan_muse_glimmer_grid(
            first.height,
            first.width,
            cell,
            max_tok,
        );
        let (h, w) = (ch * cell, cw * cell);
        let n_tok = ch * cw;
        let gthw = [1i32, ch as i32, cw as i32];
        let chash = salt_content_hash(base_hash, w, h, gthw);
        let toff = push_vision_span(prompt_tokens, eff, n_tok);
        let img = frames.remove(0);
        let img = if img.height == h && img.width == w {
            img
        } else {
            onecat_vision::muse_glimmer_vit::resize_muse_glimmer(&img, h, w)?
        };
        let mut v = VisionImageInput::new(img, chash, toff, n_tok);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    if !is_video && eff.arch == VisionArch::DeepSeekVl {
        let dg = plan_deepseek_v41_grid(
            first.width,
            first.height,
            eff.patch_size,
            eff.merge_size,
            eff.min_pixels,
            eff.max_image_tokens.max(1024),
            None,
        )?;
        let gthw = [1i32, dg.n_llm_h as i32, dg.n_llm_w as i32];
        let chash = salt_content_hash(base_hash, dg.best_width, dg.best_height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, dg.num_tokens);
        let mut v = VisionImageInput::new(frames.remove(0), chash, toff, dg.num_tokens);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    let g = smart_resize_grid(
        first.height,
        first.width,
        eff.patch_size,
        eff.merge_size,
        eff.min_pixels,
        eff.max_pixels,
    )?;
    let grid_t = if is_video {
        frames.len().div_ceil(eff.temporal_patch_size.max(1))
    } else {
        1
    };
    let n_tok = grid_t
        .checked_mul(g.num_merged_tokens())
        .context("vision token count overflow")?;
    if eff.arch == VisionArch::QwenVl {
        check_vit_item(n_tok)?;
    }
    let gthw = [grid_t as i32, g.merged_h as i32, g.merged_w as i32];
    let chash = salt_content_hash(base_hash, g.width, g.height, gthw);
    let toff = push_vision_span(prompt_tokens, eff, n_tok);
    let entry = if is_video {
        let resized = frames
            .into_iter()
            .map(|f| Ok(Arc::new(resize_if_needed(f, g.height, g.width)?)))
            .collect::<Result<Vec<_>>>()?;
        VisionImageInput::new_video(resized, gthw, chash, toff, n_tok)?
    } else {
        let mut v = VisionImageInput::new(
            resize_if_needed(frames.remove(0), g.height, g.width)?,
            chash,
            toff,
            n_tok,
        );
        v.grid_thw = Some(gthw);
        v
    };
    Ok((entry, gthw))
}

fn check_vit_item(tokens: usize) -> Result<()> {
    use onecat_vision::MAX_VIT_SUBBATCH_MERGED_TOKENS as LIMIT;
    anyhow::ensure!(
        tokens <= LIMIT,
        "single vision item requires {tokens} merged tokens (limit {LIMIT}); reduce max_pixels or send fewer video frames"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_item_must_fit_one_vision_subbatch() {
        for tokens in [1, 1280, 4096] {
            check_vit_item(tokens).unwrap();
        }
        for tokens in [4097, 33 * 256, 16384] {
            let err = check_vit_item(tokens).unwrap_err().to_string();
            assert!(err.contains("max_pixels") && err.contains("frames"));
        }
    }

    #[test]
    fn a_picture_made_smaller_keeps_its_thin_lines() {
        // One white column in four: a quarter of the light, wherever the samples fall.
        let (w, h) = (1024usize, 256usize);
        let data = (0..h * w * 3)
            .map(|i| if (i / 3) % w % 4 == 1 { 255 } else { 0 })
            .collect();
        let img = resize_if_needed(RgbImage::new(w, h, data).unwrap(), 64, 256).unwrap();
        let inner = |y: usize, x: usize| i32::from(img.data[(y * 256 + x) * 3]);
        for x in 8..248 {
            assert!(
                (inner(32, x) - 64).abs() <= 24,
                "column {x}: {}",
                inner(32, x)
            );
        }
    }

    #[test]
    fn video_container_is_not_an_encoded_frame() {
        for url in [
            "data:video/mp4;base64,AQID",
            "https://example.org/v.MP4?x=1",
        ] {
            let part = serde_json::json!({"video_url":{"url":url}});
            let error = crate::media_parse::try_parse_video_part(&part, 0).unwrap_err();
            assert!(error.contains("frames"));
        }
    }
}
