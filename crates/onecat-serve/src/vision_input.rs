// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Multimodal image/video extraction, bounded async decode pool,
// SSRF-pinned streaming HTTP fetch, FNV-1a content hashing, smart-resize token budgeting,
// and 3D M-RoPE prompt expansion (0 unsafe).

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use futures::future::try_join_all;
use onecat_engine::VisionImageInput;
use onecat_vision::{
    RgbImage, Transparency, VisionAdapterConfig, VisionModelMetadata, build_mrope_3d_positions,
    decode_base64_data_url, decode_image_bytes,
};
use tokio::sync::Semaphore;

use crate::ServeState;
use crate::chat_template::{ImagePart, TemplateMessage};
use crate::media_policy::{
    MediaSecurityPolicy, parse_and_validate_remote_media_url, validate_local_media_path,
    validate_resolved_addrs,
};

#[path = "audio_input.rs"]
mod audio_input;
#[path = "vision_bounds.rs"]
mod vision_bounds;
#[cfg(test)]
use vision_bounds::MAX_CLIENT_PIXELS_CEILING;
#[path = "vision_cache.rs"]
mod vision_cache;
#[path = "vision_expand.rs"]
pub(crate) mod vision_expand;

pub(crate) use self::vision_expand::build_vision_cache_warm_input;

pub use crate::chat_template::{
    MediaPart, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER, VisionPixelBounds, extract_content_and_media,
    parse_video_part,
};
pub use audio_input::{
    AUDIO_PLACEHOLDER, AudioPart, decode_audio_part, decode_audio_part_with_policy,
    parse_audio_part, parse_audio_url, unsupported_audio_encoder_error,
};
pub use onecat_vision::{AudioFeatures, AudioMelConfig, MAX_AUDIO_BYTES};
pub use vision_cache::{PictureCache, PreparedPicture};

/// Safety cap on fetched/decoded single media frame payloads & max concurrent CPU decode tasks.
/// Note: there is intentionally NO cap on the number of images or frames per prompt.
const MAX_IMAGE_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;
/// Hard per-request cap on total decoded RGB pixel bytes (1 GiB) preventing decompression-bomb OOM
/// while supporting multi-turn GUI-agent prompts carrying 25+ full-resolution screenshots.
pub const MAX_REQUEST_DECODED_BYTES: usize = 1024 * 1024 * 1024;
/// Maximum concurrent remote media fetches/decodes per request.
const MEDIA_FETCH_CONCURRENCY: usize = 4;
pub const VISION_DECODE_MAX_CONCURRENCY: usize = 8;

static VISION_DECODE_SEMAPHORE: OnceLock<Arc<Semaphore>> = OnceLock::new();

#[inline]
pub fn vision_decode_semaphore() -> Arc<Semaphore> {
    Arc::clone(
        VISION_DECODE_SEMAPHORE
            .get_or_init(|| Arc::new(Semaphore::new(VISION_DECODE_MAX_CONCURRENCY))),
    )
}

pub(super) async fn run_bounded_blocking<F, T>(f: F) -> Result<T>
where
    F: FnOnce() -> Result<T> + Send + 'static,
    T: Send + 'static,
{
    let _permit = vision_decode_semaphore()
        .acquire_owned()
        .await
        .map_err(|_| anyhow::anyhow!("vision decode semaphore closed"))?;
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| anyhow::anyhow!("vision decode blocking task failed: {e}"))?
}

pub(super) fn check_payload_size_capped(label: &str, len: usize, max_bytes: usize) -> Result<()> {
    if len > max_bytes {
        bail!("{label} ({len} bytes) exceeds {max_bytes}-byte limit");
    }
    Ok(())
}

fn check_payload_size(label: &str, len: usize) -> Result<()> {
    check_payload_size_capped(label, len, MAX_IMAGE_PAYLOAD_BYTES)
}

pub(super) fn reserve_decoded_bytes(budget: &AtomicUsize, add: usize, cap: usize) -> Result<()> {
    let mut cur = budget.load(Ordering::Acquire);
    loop {
        let next = cur
            .checked_add(add)
            .ok_or_else(|| anyhow::anyhow!("decoded media byte count overflow"))?;
        if next > cap {
            bail!("total decoded media bytes ({next}) exceeds {cap}-byte per-request limit");
        }
        match budget.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Ok(()),
            Err(observed) => cur = observed,
        }
    }
}

/// Decoded multimodal media item ready for smart-resize, hashing, token expansion, and 3D M-RoPE.
#[derive(Debug, Clone)]
pub enum DecodedMedia {
    Image {
        image: RgbImage,
        bounds: VisionPixelBounds,
    },
    Video {
        frames: Vec<RgbImage>,
        bounds: VisionPixelBounds,
    },
    Audio(AudioFeatures),
    AudioEmbed {
        embeds_fp16: Arc<Vec<u16>>,
        num_tokens: usize,
        content_hash: u64,
        ple_media_token_id: i32,
    },
    /// A picture that came inside the request, prepared now or for an earlier one.
    Prepared(Arc<PreparedPicture>),
}

/// Where the pictures inside a request are looked up, and how new ones are prepared.
#[derive(Debug, Clone, Copy)]
struct PictureDesk<'a> {
    cache: &'a PictureCache,
    meta: &'a VisionModelMetadata,
    request_bounds: VisionPixelBounds,
}

/// Fully expanded multimodal prompt ready for `OnecatEngine::submit_multimodal_mrope_with_delta`.
#[derive(Debug, Clone)]
pub struct PreparedMultimodalPrompt {
    pub prompt_tokens: Vec<i32>,
    pub vision_images: Vec<VisionImageInput>,
    pub mrope_positions: Vec<[i32; 3]>,
    pub mrope_position_delta: i32,
    pub audio_tokens: usize,
}

#[inline]
pub fn has_images(msgs: &[TemplateMessage]) -> bool {
    msgs.iter().any(|m| !m.images.is_empty())
}

#[inline]
pub fn has_media(msgs: &[TemplateMessage]) -> bool {
    msgs.iter()
        .any(|m| !m.media.is_empty() || !m.images.is_empty())
}

pub fn collect_message_images(msgs: &[TemplateMessage]) -> Vec<&ImagePart> {
    msgs.iter().flat_map(|m| m.images.iter()).collect()
}

fn push_message_media(m: &TemplateMessage, out: &mut Vec<MediaPart>) {
    if !m.media.is_empty() {
        out.extend(m.media.iter().cloned());
    } else {
        for img in &m.images {
            out.push(MediaPart::Image {
                part: img.clone(),
                bounds: VisionPixelBounds::default(),
            });
        }
    }
}

/// Collects all ordered `MediaPart`s across messages (images + videos + per-part pixel bounds),
/// falling back to `m.images` for messages constructed directly without populating `m.media`.
pub fn collect_message_media(msgs: &[TemplateMessage]) -> Vec<MediaPart> {
    let mut out = Vec::new();
    for m in msgs {
        push_message_media(m, &mut out);
    }
    out
}

/// Collects `MediaPart`s following an optional rendered message index order (e.g., Qwen4's
/// reordered `tool` messages) so placeholder positions match extracted media 1:1.
pub fn collect_message_media_ordered(
    msgs: &[TemplateMessage],
    order: Option<&[usize]>,
) -> Vec<MediaPart> {
    let Some(indices) = order else {
        return collect_message_media(msgs);
    };
    let mut out = Vec::new();
    for &idx in indices {
        if let Some(m) = msgs.get(idx) {
            push_message_media(m, &mut out);
        }
    }
    out
}

async fn decode_bytes_blocking(
    bytes: Vec<u8>,
    label: String,
    transparency: Transparency,
) -> Result<RgbImage> {
    run_bounded_blocking(move || {
        decode_image_bytes(&bytes, None, transparency)
            .with_context(|| format!("failed to decode {label}"))
    })
    .await
}

async fn decode_base64_blocking(b64: String, transparency: Transparency) -> Result<RgbImage> {
    run_bounded_blocking(move || {
        let bytes = if b64.bytes().any(|b| b.is_ascii_whitespace()) {
            let cleaned: Vec<u8> = b64.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
            base64::engine::general_purpose::STANDARD
                .decode(&cleaned)
                .context("failed to decode base64 image payload")?
        } else {
            base64::engine::general_purpose::STANDARD
                .decode(&b64)
                .context("failed to decode base64 image payload")?
        };
        check_payload_size("base64 image payload", bytes.len())?;
        decode_image_bytes(&bytes, None, transparency)
            .context("failed to decode base64 image payload")
    })
    .await
}

pub(super) fn is_http_scheme(url: &str) -> bool {
    url.as_bytes()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"))
        || url
            .as_bytes()
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"))
}

/// Fetches a remote `http(s)://` media payload with DNS-rebinding pinning, no HTTP redirects,
/// and streaming byte-cap enforcement (`max_bytes`, even for chunked bodies).
pub(super) async fn fetch_remote_media_bytes_capped(
    url: &str,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    max_bytes: usize,
    kind: &str,
) -> Result<Vec<u8>> {
    let validated = parse_and_validate_remote_media_url(url, policy)?;
    let mut resp = if !policy.allow_private_urls {
        let mut builder = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none());
        if validated.literal_ip.is_none() {
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((validated.host.as_str(), validated.port))
                    .await
                    .with_context(|| {
                        format!(
                            "failed to resolve remote media host '{}:{}'",
                            validated.host, validated.port
                        )
                    })?
                    .collect();
            validate_resolved_addrs(&validated.host, &addrs, policy)?;
            builder = builder.resolve_to_addrs(&validated.host, &addrs);
        }
        let pinned = builder
            .build()
            .context("failed to build pinned HTTP client for remote media fetch")?;
        pinned
            .get(validated.url.clone())
            .send()
            .await
            .with_context(|| format!("failed to fetch remote {kind} URL '{url}'"))?
    } else {
        http.get(validated.url.clone())
            .send()
            .await
            .with_context(|| format!("failed to fetch remote {kind} URL '{url}'"))?
    };

    if resp.status().is_redirection() {
        bail!(
            "remote {kind} URL '{url}' returned HTTP {} redirect (automatic redirects are disabled)",
            resp.status().as_u16()
        );
    }
    if !resp.status().is_success() {
        bail!(
            "remote {kind} URL '{url}' returned HTTP {}",
            resp.status().as_u16()
        );
    }
    let label = format!("remote {kind} '{url}'");
    if let Some(len) = resp.content_length() {
        let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
        check_payload_size_capped(&label, len_usize, max_bytes)?;
    }

    let init_cap = resp
        .content_length()
        .and_then(|n| usize::try_from(n).ok())
        .map_or(0, |n| n.min(max_bytes));
    let mut bytes = Vec::with_capacity(init_cap);
    while let Some(chunk) = resp
        .chunk()
        .await
        .with_context(|| format!("failed to read remote {kind} body '{url}'"))?
    {
        let next_len = bytes.len().saturating_add(chunk.len());
        check_payload_size_capped(&label, next_len, max_bytes)?;
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn fetch_remote_media_bytes(
    url: &str,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
) -> Result<Vec<u8>> {
    fetch_remote_media_bytes_capped(url, http, policy, MAX_IMAGE_PAYLOAD_BYTES, "image").await
}

/// Decodes one `ImagePart` enforcing `policy` for remote `http(s)://` SSRF and `file://` allowlist.
pub async fn decode_image_part_with_policy(
    part: &ImagePart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    transparency: Transparency,
) -> Result<RgbImage> {
    if let Some(ref raw) = part.raw_bytes {
        check_payload_size("base64 image payload", raw.len())?;
        let label = "base64 image payload".into();
        return decode_bytes_blocking(raw.clone(), label, transparency).await;
    }
    if let Some(ref b64) = part.base64_data {
        let est = part
            .decoded_bytes
            .unwrap_or_else(|| (b64.len() / 4).saturating_mul(3).saturating_add(3));
        check_payload_size("base64 image payload", est)?;
        return decode_base64_blocking(b64.clone(), transparency).await;
    }
    let Some(ref url) = part.url else {
        bail!("image block has neither valid base64 image data nor an image URL");
    };
    if url.starts_with("data:") {
        if let Some((_, payload)) = url.split_once(";base64,") {
            let est = (payload.len() / 4).saturating_mul(3).saturating_add(3);
            check_payload_size("data URL image payload", est)?;
        }
        let owned_url = url.clone();
        return run_bounded_blocking(move || {
            let (_mime, bytes) =
                decode_base64_data_url(&owned_url).context("failed to decode image data URL")?;
            check_payload_size("data URL image payload", bytes.len())?;
            decode_image_bytes(&bytes, None, transparency)
                .context("failed to decode image data URL")
        })
        .await;
    }
    if is_http_scheme(url) {
        let bytes = fetch_remote_media_bytes(url, http, policy).await?;
        let label = format!("remote image '{url}'");
        return decode_bytes_blocking(bytes, label, transparency).await;
    }
    if let Some(path) = url.strip_prefix("file://") {
        let safe_path = validate_local_media_path(path, policy)?;
        let meta = tokio::fs::metadata(&safe_path)
            .await
            .with_context(|| format!("failed to stat local image '{path}'"))?;
        let file_len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
        check_payload_size(&format!("local image '{path}'"), file_len)?;
        let bytes = tokio::fs::read(&safe_path)
            .await
            .with_context(|| format!("failed to read local image '{path}'"))?;
        check_payload_size(&format!("local image '{path}'"), bytes.len())?;
        let label = format!("local image '{path}'");
        return decode_bytes_blocking(bytes, label, transparency).await;
    }
    bail!("unsupported image URL scheme '{url}' (expected data:, http://, https://, or file://)")
}

#[derive(Clone, Copy)]
struct MediaDecodeCtx<'a> {
    http: &'a reqwest::Client,
    policy: &'a MediaSecurityPolicy,
    mel_cfg: &'a AudioMelConfig,
    transparency: Transparency,
    fetch_sem: &'a Semaphore,
    decoded_budget: &'a AtomicUsize,
    max_decoded_bytes: usize,
    desk: Option<PictureDesk<'a>>,
}

async fn decode_image_part_bounded(part: &ImagePart, ctx: &MediaDecodeCtx<'_>) -> Result<RgbImage> {
    if ctx.decoded_budget.load(Ordering::Acquire) >= ctx.max_decoded_bytes {
        bail!(
            "total decoded media bytes exceeds {}-byte per-request limit",
            ctx.max_decoded_bytes
        );
    }
    let _permit = ctx
        .fetch_sem
        .acquire()
        .await
        .map_err(|_| anyhow::anyhow!("media fetch semaphore closed"))?;
    if ctx.decoded_budget.load(Ordering::Acquire) >= ctx.max_decoded_bytes {
        bail!(
            "total decoded media bytes exceeds {}-byte per-request limit",
            ctx.max_decoded_bytes
        );
    }
    let img = decode_image_part_with_policy(part, ctx.http, ctx.policy, ctx.transparency).await?;
    reserve_decoded_bytes(ctx.decoded_budget, img.data.len(), ctx.max_decoded_bytes)?;
    Ok(img)
}

async fn decode_media_part_bounded(
    part: &MediaPart,
    ctx: &MediaDecodeCtx<'_>,
) -> Result<DecodedMedia> {
    let sent = match part {
        MediaPart::Image { part, bounds } => vision_cache::inline_payload(part).zip(Some(*bounds)),
        _ => None,
    };
    let Some((desk, (payload, bounds))) = ctx.desk.zip(sent) else {
        return decode_media_part_unprepared(part, ctx).await;
    };
    let bounds = bounds.or(desk.request_bounds);
    if let Some(picture) = desk.cache.get(payload, bounds) {
        reserve_decoded_bytes(
            ctx.decoded_budget,
            picture.decoded_bytes,
            ctx.max_decoded_bytes,
        )?;
        return Ok(DecodedMedia::Prepared(picture));
    }
    let decoded = decode_media_part_unprepared(part, ctx).await?;
    let DecodedMedia::Image { image, .. } = decoded else {
        return Ok(decoded);
    };
    let eff = bounds.apply_to(desk.meta)?;
    let picture = Arc::new(
        run_bounded_blocking(move || vision_expand::prepare_media_item(false, vec![image], &eff))
            .await?,
    );
    desk.cache.insert(payload, bounds, &picture);
    Ok(DecodedMedia::Prepared(picture))
}

async fn decode_media_part_unprepared(
    part: &MediaPart,
    ctx: &MediaDecodeCtx<'_>,
) -> Result<DecodedMedia> {
    match part {
        MediaPart::Image { part, bounds } => Ok(DecodedMedia::Image {
            image: decode_image_part_bounded(part, ctx).await?,
            bounds: *bounds,
        }),
        MediaPart::Video { frames, bounds } => {
            if frames.is_empty() {
                bail!("video content part contains zero frames");
            }
            let decoded =
                try_join_all(frames.iter().map(|f| decode_image_part_bounded(f, ctx))).await?;
            Ok(DecodedMedia::Video {
                frames: decoded,
                bounds: *bounds,
            })
        }
        MediaPart::Audio(audio) => Ok(DecodedMedia::Audio(
            audio_input::decode_audio_part_bounded(
                audio,
                ctx.http,
                ctx.policy,
                ctx.mel_cfg,
                ctx.fetch_sem,
                ctx.decoded_budget,
                ctx.max_decoded_bytes,
            )
            .await?,
        )),
    }
}

/// Decodes a batch of `MediaPart`s with bounded concurrency (`MEDIA_FETCH_CONCURRENCY`) and a
/// strict total decoded-RGB-bytes ceiling (`max_decoded_bytes`).
pub async fn decode_media_parts_with_budget(
    media_parts: &[MediaPart],
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    max_decoded_bytes: usize,
    transparency: Transparency,
) -> Result<Vec<DecodedMedia>> {
    let mel = AudioMelConfig::default();
    decode_media_parts(
        media_parts,
        http,
        policy,
        &mel,
        transparency,
        max_decoded_bytes,
        None,
    )
    .await
}

async fn decode_media_parts(
    media_parts: &[MediaPart],
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    mel_cfg: &AudioMelConfig,
    transparency: Transparency,
    max_decoded_bytes: usize,
    desk: Option<PictureDesk<'_>>,
) -> Result<Vec<DecodedMedia>> {
    let fetch_sem = Semaphore::new(MEDIA_FETCH_CONCURRENCY);
    let decoded_budget = AtomicUsize::new(0);
    let ctx = MediaDecodeCtx {
        http,
        policy,
        mel_cfg,
        transparency,
        fetch_sem: &fetch_sem,
        decoded_budget: &decoded_budget,
        max_decoded_bytes,
        desk,
    };
    try_join_all(
        media_parts
            .iter()
            .map(|p| decode_media_part_bounded(p, &ctx)),
    )
    .await
}

/// Decodes one `MediaPart` enforcing `policy` on all image/video frame URLs and local paths.
pub async fn decode_media_part_with_policy(
    part: &MediaPart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    transparency: Transparency,
) -> Result<DecodedMedia> {
    let fetch_sem = Semaphore::new(MEDIA_FETCH_CONCURRENCY);
    let decoded_budget = AtomicUsize::new(0);
    let mel_cfg = AudioMelConfig::default();
    let ctx = MediaDecodeCtx {
        http,
        policy,
        mel_cfg: &mel_cfg,
        transparency,
        fetch_sem: &fetch_sem,
        decoded_budget: &decoded_budget,
        max_decoded_bytes: MAX_REQUEST_DECODED_BYTES,
        desk: None,
    };
    decode_media_part_bounded(part, &ctx).await
}

/// Pure prompt expansion core for mixed images and multi-frame videos: replaces each vision/video
/// placeholder, smart-resizes frames with optional pixel-bound overrides, builds exact 3D M-RoPE
/// `[T, H, W]` coordinates, and records exact spans for `RadixCache` + `VisionTower`.
pub fn expand_media_prompt_with<F>(
    rendered_text: &str,
    decoded_media: Vec<DecodedMedia>,
    meta: &VisionModelMetadata,
    request_bounds: VisionPixelBounds,
    mut encode_segment: F,
) -> Result<PreparedMultimodalPrompt>
where
    F: FnMut(&str) -> Result<Vec<i32>>,
{
    let mut prompt_tokens = Vec::new();
    let mut vision_images = Vec::with_capacity(decoded_media.len());
    let mut media_spans: Vec<(usize, [i32; 3])> = Vec::with_capacity(decoded_media.len());
    let mut audio_tokens = 0usize;

    if decoded_media.is_empty() {
        prompt_tokens.extend(encode_segment(
            &vision_expand::unescape_literal_media_placeholders(rendered_text),
        )?);
    } else {
        let segments = vision_expand::split_media_placeholders(rendered_text);
        let placeholder_count = segments.len().saturating_sub(1);
        if placeholder_count != decoded_media.len() {
            bail!(
                "multimodal prompt mismatch: template has {placeholder_count} media placeholder(s) for {} item(s)",
                decoded_media.len()
            );
        }
        for (idx, item) in decoded_media.into_iter().enumerate() {
            if !segments[idx].is_empty() {
                prompt_tokens.extend(encode_segment(
                    &vision_expand::unescape_literal_media_placeholders(segments[idx]),
                )?);
            }
            let prepare = |is_video, frames, bounds: VisionPixelBounds| {
                let eff = bounds.or(request_bounds).apply_to(meta)?;
                vision_expand::prepare_media_item(is_video, frames, &eff).map(Arc::new)
            };
            let picture = match item {
                DecodedMedia::Prepared(picture) => picture,
                DecodedMedia::Image { image, bounds } => prepare(false, vec![image], bounds)?,
                DecodedMedia::Video { frames, bounds } => prepare(true, frames, bounds)?,
                DecodedMedia::AudioEmbed {
                    embeds_fp16,
                    num_tokens,
                    content_hash,
                    ple_media_token_id,
                } => {
                    let token_offset = prompt_tokens.len();
                    prompt_tokens.extend(std::iter::repeat_n(ple_media_token_id, num_tokens));
                    vision_images.push(VisionImageInput::new_precomputed_embeds(
                        embeds_fp16,
                        content_hash,
                        token_offset,
                        num_tokens,
                    )?);
                    audio_tokens = audio_tokens.saturating_add(num_tokens);
                    continue;
                }
                DecodedMedia::Audio(feat) => {
                    return Err(unsupported_audio_encoder_error(None, &feat));
                }
            };
            let mut entry = picture.input.clone();
            entry.token_offset += prompt_tokens.len();
            prompt_tokens.extend_from_slice(&picture.tokens);
            if meta.image_token_id != onecat_vision::INKLING2_IMAGE_TOKEN_ID {
                media_spans.push((entry.token_offset, picture.grid_thw));
            }
            vision_images.push(entry);
        }
        if let Some(tail) = segments.last()
            && !tail.is_empty()
        {
            prompt_tokens.extend(encode_segment(
                &vision_expand::unescape_literal_media_placeholders(tail),
            )?);
        }
    }
    let (mrope_positions, mrope_position_delta) =
        if VisionAdapterConfig::for_arch(meta.arch).use_mrope_3d {
            build_mrope_3d_positions(prompt_tokens.len(), &media_spans)
        } else {
            (Vec::new(), 0)
        };
    Ok(PreparedMultimodalPrompt {
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta,
        audio_tokens,
    })
}

/// Backward-compatible image-only prompt expansion core returning `(prompt_tokens, vision_images)`.
pub fn expand_multimodal_prompt_with<F>(
    rendered_text: &str,
    decoded_images: Vec<RgbImage>,
    meta: &VisionModelMetadata,
    encode_segment: F,
) -> Result<(Vec<i32>, Vec<VisionImageInput>)>
where
    F: FnMut(&str) -> Result<Vec<i32>>,
{
    let b = VisionPixelBounds::default();
    let media = decoded_images
        .into_iter()
        .map(|image| DecodedMedia::Image { image, bounds: b })
        .collect();
    let prep = expand_media_prompt_with(rendered_text, media, meta, b, encode_segment)?;
    Ok((prep.prompt_tokens, prep.vision_images))
}

pub(crate) async fn expand_decoded_media_async(
    state: &ServeState,
    decoded_media: Vec<DecodedMedia>,
    rendered_text: &str,
    request_bounds: VisionPixelBounds,
) -> Result<PreparedMultimodalPrompt> {
    let resolved = audio_input::resolve_audio_media_items(state, decoded_media).await?;
    let engine = Arc::clone(&state.engine);
    let meta = state.vision_meta;
    let text = rendered_text.to_owned();
    run_bounded_blocking(move || {
        expand_media_prompt_with(&text, resolved, &meta, request_bounds, |seg| {
            vision_expand::encode_rendered_text_safe(&engine, seg, false)
        })
    })
    .await
}

pub async fn prepare_multimodal_prompt_async(
    state: &ServeState,
    msgs: &[TemplateMessage],
    rendered_text: &str,
    request_bounds: VisionPixelBounds,
) -> Result<PreparedMultimodalPrompt> {
    let media_parts = collect_message_media(msgs);
    prepare_media_prompt_async(state, &media_parts, rendered_text, request_bounds).await
}

/// Rejects image/video media parts when the running model has no vision tower.
pub fn validate_media_support(
    media_parts: &[MediaPart],
    has_vision_tower: bool,
    served_name: &str,
) -> Result<()> {
    let has_visual_media = media_parts
        .iter()
        .any(|p| matches!(p, MediaPart::Image { .. } | MediaPart::Video { .. }));
    if has_visual_media && !has_vision_tower {
        bail!(
            "vision_unsupported: model '{served_name}' does not have a loaded vision tower; image/video inputs are not supported"
        );
    }
    Ok(())
}

/// Non-blocking async preparation for mixed `MediaPart` lists with bounded fetch concurrency.
pub async fn prepare_media_prompt_async(
    state: &ServeState,
    media_parts: &[MediaPart],
    rendered_text: &str,
    request_bounds: VisionPixelBounds,
) -> Result<PreparedMultimodalPrompt> {
    validate_media_support(
        media_parts,
        state.engine.has_vision_tower(),
        &state.served_name,
    )?;
    let policy = &state.ops.config.media_policy;
    let mel_cfg = if state.audio_tower.is_some() {
        AudioMelConfig::whisper_128()
    } else {
        AudioMelConfig::default()
    };
    let desk = PictureDesk {
        cache: &state.pictures,
        meta: &state.vision_meta,
        request_bounds,
    };
    let decoded_media = decode_media_parts(
        media_parts,
        &state.http_client,
        policy,
        &mel_cfg,
        state.vision_meta.arch.transparency(),
        MAX_REQUEST_DECODED_BYTES,
        Some(desk),
    )
    .await?;
    expand_decoded_media_async(state, decoded_media, rendered_text, request_bounds).await
}

/// Backward-compatible wrapper returning `(prompt_tokens, Vec<VisionImageInput>)`.
pub async fn prepare_multimodal_prompt(
    state: &ServeState,
    msgs: &[TemplateMessage],
    rendered_text: &str,
) -> Result<(Vec<i32>, Vec<VisionImageInput>)> {
    let p =
        prepare_multimodal_prompt_async(state, msgs, rendered_text, VisionPixelBounds::default())
            .await?;
    Ok((p.prompt_tokens, p.vision_images))
}

#[cfg(test)]
#[path = "picture_cache_tests.rs"]
mod picture_cache_tests;
#[cfg(test)]
#[path = "vision_input_tests.rs"]
mod tests;
