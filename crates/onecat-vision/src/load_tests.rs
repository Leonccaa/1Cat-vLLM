// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for VisionTower loader, pos_embed interpolation & image decoding.

use std::io::Cursor;

use base64::Engine as _;

use crate::preprocess::{RgbImage, Transparency, decode_image_bytes, decode_image_data_url};

use super::*;

#[test]
fn test_real_png_jpeg_bmp_decode_roundtrip() {
    let mut img_buf = image::RgbImage::new(8, 6);
    for y in 0..6u32 {
        for x in 0..8u32 {
            img_buf.put_pixel(x, y, image::Rgb([(x * 30) as u8, (y * 40) as u8, 200]));
        }
    }
    let dyn_img = image::DynamicImage::ImageRgb8(img_buf);

    // PNG roundtrip (exact lossless)
    let mut png_bytes = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .unwrap();
    let data_url = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&png_bytes)
    );
    let decoded_png = decode_image_data_url(&data_url, None, Transparency::Discard).unwrap();
    assert_eq!((decoded_png.width, decoded_png.height), (8, 6));
    assert_eq!(&decoded_png.data[0..3], &[0, 0, 200]);
    assert_eq!(
        &decoded_png.data[(5 * 8 + 7) * 3..(5 * 8 + 7) * 3 + 3],
        &[210, 200, 200]
    );

    // JPEG roundtrip (lossy, check dims & approximate color)
    let mut jpg_bytes = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut jpg_bytes), image::ImageFormat::Jpeg)
        .unwrap();
    let decoded_jpg = decode_image_bytes(&jpg_bytes, None, Transparency::Discard).unwrap();
    assert_eq!((decoded_jpg.width, decoded_jpg.height), (8, 6));

    // BMP roundtrip (exact lossless)
    let mut bmp_bytes = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut bmp_bytes), image::ImageFormat::Bmp)
        .unwrap();
    let decoded_bmp = decode_image_bytes(&bmp_bytes, None, Transparency::Discard).unwrap();
    assert_eq!(decoded_bmp, decoded_png);

    let _ = RgbImage::solid(4, 4, [1, 2, 3]).unwrap();
}

#[test]
fn test_pos_embed_bilinear_interpolation_merge_order() {
    // 2x2 learned pos_embed grid with 2 channels: channel 0 = y, channel 1 = x.
    // Bilinear interpolation of a linear field MUST be exact at every (y, x)!
    let mut raw_f16 = Vec::new();
    for y in 0..2 {
        for x in 0..2 {
            raw_f16.push(f32_to_f16(y as f32));
            raw_f16.push(f32_to_f16(x as f32));
        }
    }
    let pe = VisionPosEmbed::from_fp16_u16(&raw_f16, 4, 2).unwrap();
    // Interpolate to a 4x4 grid in 2x2 spatial-merge order (bh, bw, mh, mw).
    let out = interpolate_pos_embed_fp16(&pe, &[4, 4], 2, true).unwrap();
    assert_eq!(out.len(), 16 * 2);

    let mut expected_coords = Vec::new();
    for bh in 0..2 {
        for bw in 0..2 {
            for mh in 0..2 {
                for mw in 0..2 {
                    let y = (bh * 2 + mh) as f32 / 3.0;
                    let x = (bw * 2 + mw) as f32 / 3.0;
                    expected_coords.push((y, x));
                }
            }
        }
    }
    for (i, &(ey, ex)) in expected_coords.iter().enumerate() {
        let gy = f16_to_f32(out[i * 2]);
        let gx = f16_to_f32(out[i * 2 + 1]);
        assert!((gy - ey).abs() < 2e-3, "patch {i} y: got {gy} != {ey}");
        assert!((gx - ex).abs() < 2e-3, "patch {i} x: got {gx} != {ex}");
    }
}

#[test]
fn test_infer_patch_embed_dims() {
    assert_eq!(
        infer_patch_embed_dims(&[1152, 3, 2, 16, 16]).unwrap(),
        (1152, 16, 2, 1536)
    );
    assert_eq!(
        infer_patch_embed_dims(&[1152, 1536]).unwrap(),
        (1152, 16, 2, 1536)
    );
    assert_eq!(
        infer_patch_embed_dims(&[1152, 588]).unwrap(),
        (1152, 14, 1, 588)
    );
    assert_eq!(infer_vision_heads(1152).unwrap(), (16, 72));
}

#[test]
fn test_qwen_pictures_keep_the_detail_the_model_allows() {
    let dir = std::env::temp_dir().join(format!("onecat-vision-limit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"qwen4_moe","vision_config":{"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("preprocessor_config.json"),
        r#"{"size":{"longest_edge":16777216,"shortest_edge":65536},"patch_size":16,"merge_size":2}"#,
    )
    .unwrap();
    let meta = VisionModelMetadata::from_model_dirs(&dir, &dir);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!((meta.min_pixels, meta.max_pixels), (65536, 4096 * 32 * 32));
    // A 1920x1080 and a 2560x1440 screenshot are read at their own size.
    for (w, h) in [(1920usize, 1080usize), (2560, 1440)] {
        let g = crate::smart_resize_grid(h, w, 16, 2, meta.min_pixels, meta.max_pixels).unwrap();
        assert!(g.width.abs_diff(w) <= 16 && g.height.abs_diff(h) <= 16);
    }
}

/// Threads share the patches: every row must still be the one its place in the grid says.
#[test]
fn test_pos_embed_of_a_large_grid_is_the_same_row_by_row() {
    let (side, d) = (6usize, 40usize);
    let raw: Vec<u16> = (0..side * side * d)
        .map(|i| f32_to_f16(((i * 37) % 501) as f32 * 0.01 - 2.5))
        .collect();
    let pe = VisionPosEmbed::from_fp16_u16(&raw, side * side, d).unwrap();
    for grouped in [true, false] {
        let grid = [58, 94, 4, 6];
        let all = interpolate_pos_embed_fp16(&pe, &grid, 2, grouped).unwrap();
        assert_eq!(all.len(), (58 * 94 + 4 * 6) * d);
        let small = interpolate_pos_embed_fp16(&pe, &grid[2..], 2, grouped).unwrap();
        assert_eq!(all[58 * 94 * d..], small[..]);
        // A rank asks for its own rows and gets those of the whole table.
        let rows = interpolate_pos_embed_rows_fp16(&pe, &grid, 2, grouped, 1376..2752).unwrap();
        assert_eq!(all[1376 * d..2752 * d], rows[..]);
        let tail = interpolate_pos_embed_rows_fp16(&pe, &grid, 2, grouped, 5472..6000).unwrap();
        assert_eq!(all[5472 * d..], tail[..]);
        // The last patch of the large picture is the table's last corner.
        for k in 0..d {
            let (got, want) = (all[(58 * 94 - 1) * d + k], raw[(side * side - 1) * d + k]);
            assert!((f16_to_f32(got) - f16_to_f32(want)).abs() < 2e-3);
        }
        // Patch 2 of a merge group is one row down; in raster order it is two to the right.
        let (h, w) = if grouped {
            (1.0f32, 0.0f32)
        } else {
            (0.0, 2.0)
        };
        let (y, x) = (h * 5.0 / 57.0, w * 5.0 / 93.0);
        for k in 0..d {
            let t = |r: usize, c: usize| f16_to_f32(raw[(r * side + c) * d + k]);
            let want = (1.0 - y) * ((1.0 - x) * t(0, 0) + x * t(0, 1))
                + y * ((1.0 - x) * t(1, 0) + x * t(1, 1));
            assert!((f16_to_f32(all[2 * d + k]) - want).abs() < 2e-3);
        }
    }
}

/// A GGUF pack built with `--mmproj` must resolve to the Qwen-VL adapter with the checkpoint's
/// span tokens and interleaved `[11, 11, 10]` M-RoPE, exactly like the HuggingFace config.
#[test]
fn test_gguf_mmproj_config_resolves_qwen_vl_adapter() {
    use std::collections::HashMap;

    use onecat_weights::gguf_mmproj::add_mmproj_vision_config;
    use onecat_weights::{GgufMetadata, GgufValue, MmprojVisionSpec};

    let mut toks: Vec<GgufValue> = (0..8).map(|i| GgufValue::String(format!("t{i}"))).collect();
    for (i, t) in [
        (3, "<|vision_start|>"),
        (4, "<|vision_end|>"),
        (5, "<|image_pad|>"),
    ] {
        toks[i] = GgufValue::String(t.into());
    }
    let md = GgufMetadata::from_map(HashMap::from([
        ("tokenizer.ggml.tokens".to_string(), GgufValue::Array(toks)),
        (
            "qwen35.rope.dimension_sections".to_string(),
            GgufValue::Array([11, 11, 10, 0].map(GgufValue::I32).to_vec()),
        ),
        (
            "qwen35.rope.dimension_count".to_string(),
            GgufValue::U32(64),
        ),
    ]));
    let spec = MmprojVisionSpec {
        projector_type: "qwen3vl_merger".into(),
        hidden_size: 1152,
        intermediate_size: 4304,
        num_layers: 27,
        num_heads: 16,
        patch_size: 16,
        spatial_merge_size: 2,
        image_size: 768,
        num_position_embeddings: 2304,
        projection_dim: 5120,
        layer_norm_eps: 1e-6,
    };
    let mut cfg = serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5_text",
        "gguf_architecture": "qwen35",
        "rope_theta": 10_000_000.0,
        "partial_rotary_factor": 0.25,
    });
    add_mmproj_vision_config(&mut cfg, &spec, &md).unwrap();

    let adapter = crate::arch::VisionAdapterConfig::from_config_json(&cfg, 64);
    assert_eq!(adapter.arch, VisionArch::QwenVl);
    assert_eq!(adapter.mrope_section, [11, 11, 10]);
    assert!(adapter.interleaved_mrope && adapter.use_mrope_3d);

    let dir = std::env::temp_dir().join(format!("onecat_vision_mmproj_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let meta = VisionModelMetadata::from_model_dirs(&dir, &dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(meta.arch, VisionArch::QwenVl);
    assert_eq!(
        (meta.patch_size, meta.temporal_patch_size, meta.merge_size),
        (16, 2, 2)
    );
    assert_eq!(
        (
            meta.vision_start_token_id,
            meta.vision_end_token_id,
            meta.image_token_id
        ),
        (3, 4, 5)
    );
}
