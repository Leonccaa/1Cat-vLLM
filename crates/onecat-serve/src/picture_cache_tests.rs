// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — a picture that was sent before is not prepared again.

use super::tests::{encode_solid_png, test_vision_meta};
use super::*;

#[tokio::test]
async fn test_a_picture_sent_again_is_prepared_once_and_reads_the_same() {
    let sent = |rgb| MediaPart::Image {
        part: ImagePart {
            url: Some(format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(encode_solid_png(100, 60, rgb))
            )),
            media_type: None,
            decoded_bytes: None,
            raw_bytes: None,
            base64_data: None,
        },
        bounds: VisionPixelBounds::default(),
    };
    let parts = [sent([200, 10, 10]), sent([10, 10, 200])];
    let (client, policy) = (reqwest::Client::new(), MediaSecurityPolicy::default());
    let (cache, meta) = (PictureCache::default(), test_vision_meta());
    let prompt = async |desk: Option<PictureDesk<'_>>, limit: usize| {
        let mel = AudioMelConfig::default();
        let media = decode_media_parts(
            &parts,
            &client,
            &policy,
            &mel,
            Transparency::OverWhite,
            limit,
            desk,
        )
        .await?;
        let bounds = desk.map_or_else(VisionPixelBounds::default, |d| d.request_bounds);
        let text = format!("A{VISION_PLACEHOLDER}BC{VISION_PLACEHOLDER}D");
        expand_media_prompt_with(&text, media, &meta, bounds, |s| {
            Ok(s.bytes().map(i32::from).collect())
        })
    };
    let desk = PictureDesk {
        cache: &cache,
        meta: &meta,
        request_bounds: VisionPixelBounds::default(),
    };
    let plain = prompt(None, MAX_REQUEST_DECODED_BYTES).await.unwrap();
    let first = prompt(Some(desk), MAX_REQUEST_DECODED_BYTES).await.unwrap();
    let again = prompt(Some(desk), MAX_REQUEST_DECODED_BYTES).await.unwrap();
    for got in [&first, &again] {
        assert_eq!(got.prompt_tokens, plain.prompt_tokens);
        assert_eq!(got.mrope_positions, plain.mrope_positions);
        assert_eq!(got.mrope_position_delta, plain.mrope_position_delta);
        for (g, p) in got.vision_images.iter().zip(&plain.vision_images) {
            assert_eq!(g.image, p.image);
            assert_eq!(
                (
                    g.token_offset,
                    g.num_vision_tokens,
                    g.content_hash,
                    g.grid_thw
                ),
                (
                    p.token_offset,
                    p.num_vision_tokens,
                    p.content_hash,
                    p.grid_thw
                )
            );
        }
    }
    for (a, b) in first.vision_images.iter().zip(&again.vision_images) {
        assert!(Arc::ptr_eq(&a.image, &b.image), "prepared twice");
    }

    // The limit on decoded bytes does not depend on what was prepared before.
    let one = 100 * 60 * 3;
    assert!(prompt(None, 2 * one - 1).await.is_err());
    assert!(prompt(Some(desk), 2 * one - 1).await.is_err());
    // Other bounds make another picture of the same text.
    let small = PictureDesk {
        request_bounds: VisionPixelBounds {
            min_pixels: None,
            max_pixels: Some(32 * 32),
        },
        ..desk
    };
    let tiny = prompt(Some(small), MAX_REQUEST_DECODED_BYTES)
        .await
        .unwrap();
    assert!(tiny.prompt_tokens.len() < first.prompt_tokens.len());
}
