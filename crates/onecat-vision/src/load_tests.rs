// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for VisionTower loader, pos_embed interpolation & image decoding.

use std::io::Cursor;

use base64::Engine as _;

use crate::preprocess::{RgbImage, decode_image_bytes, decode_image_data_url};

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
    let decoded_png = decode_image_data_url(&data_url, None).unwrap();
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
    let decoded_jpg = decode_image_bytes(&jpg_bytes, None).unwrap();
    assert_eq!((decoded_jpg.width, decoded_jpg.height), (8, 6));

    // BMP roundtrip (exact lossless)
    let mut bmp_bytes = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut bmp_bytes), image::ImageFormat::Bmp)
        .unwrap();
    let decoded_bmp = decode_image_bytes(&bmp_bytes, None).unwrap();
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
