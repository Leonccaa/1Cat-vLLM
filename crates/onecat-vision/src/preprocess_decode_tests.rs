// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! EXIF orientation and transparency of encoded pictures. The expected values are Pillow's
//! (`ImageOps.exif_transpose`, `Image.paste` with a mask, `Image.convert("RGB")`).

use std::io::Cursor;

use image::codecs::bmp::BmpEncoder;
use image::codecs::gif::GifEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder};

use super::{Transparency, decode_image_bytes};
use crate::arch::VisionArch;

/// Little-endian TIFF block holding only the orientation tag (0x0112).
fn exif(orientation: u8) -> Vec<u8> {
    let mut tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    tiff.extend_from_slice(&[orientation, 0, 0, 0, 0, 0, 0, 0]);
    tiff
}

fn encode(
    mut encoder: impl ImageEncoder,
    pixels: &[u8],
    (width, height): (u32, u32),
    color: ExtendedColorType,
    orientation: Option<u8>,
) {
    if let Some(o) = orientation {
        encoder.set_exif_metadata(exif(o)).unwrap();
    }
    encoder.write_image(pixels, width, height, color).unwrap();
}

fn png(pixels: &[u8], dims: (u32, u32), color: ExtendedColorType, o: Option<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    encode(PngEncoder::new(&mut out), pixels, dims, color, o);
    out
}

fn jpeg(pixels: &[u8], dims: (u32, u32), o: Option<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut out, 95);
    encode(encoder, pixels, dims, ExtendedColorType::Rgb8, o);
    out
}

fn webp(pixels: &[u8], dims: (u32, u32), color: ExtendedColorType, o: Option<u8>) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    let encoder = WebPEncoder::new_lossless(&mut out);
    encode(encoder, pixels, dims, color, o);
    out.into_inner()
}

/// A PNG from raw chunks, for the colour types the `image` encoder cannot write (palette, tRNS).
fn raw_png(width: u32, color_type: u8, chunks: &[(&[u8; 4], &[u8])], row: &[u8]) -> Vec<u8> {
    fn crc32(bytes: &[u8]) -> u32 {
        !bytes.iter().fold(u32::MAX, |mut c, &b| {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
            }
            c
        })
    }
    fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    // One unfiltered row in one stored deflate block.
    let mut scanline = vec![0u8];
    scanline.extend_from_slice(row);
    let (mut a, mut b) = (1u32, 0u32);
    for &v in &scanline {
        a = (a + u32::from(v)) % 65_521;
        b = (b + a) % 65_521;
    }
    let len = scanline.len() as u16;
    let mut zlib = vec![0x78, 0x01, 0x01];
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&scanline);
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut header = width.to_be_bytes().to_vec();
    header.extend_from_slice(&1u32.to_be_bytes());
    header.extend_from_slice(&[8, color_type, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &header);
    for (tag, body) in chunks {
        chunk(&mut out, tag, body);
    }
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// The stored 3x2 picture `abc/def` as each EXIF orientation shows it, row by row.
const UPRIGHT: [(u8, usize, &[u8; 6]); 8] = [
    (1, 3, b"abcdef"),
    (2, 3, b"cbafed"),
    (3, 3, b"fedcba"),
    (4, 3, b"defabc"),
    (5, 2, b"adbecf"),
    (6, 2, b"daebfc"),
    (7, 2, b"fcebda"),
    (8, 2, b"cfbead"),
];

/// Takes the pixels of the 3x2 `plain` picture in the order `names` lists them.
fn rearranged(plain: &[u8], names: &[u8; 6]) -> Vec<u8> {
    names
        .iter()
        .flat_map(|&n| {
            let at = usize::from(n - b'a') * 3;
            plain[at..at + 3].to_vec()
        })
        .collect()
}

fn check_all_orientations(picture: impl Fn(&[u8], Option<u8>) -> Vec<u8>) {
    let stored: Vec<u8> = (0..18).map(|i| i * 14).collect();
    let decode = |o| decode_image_bytes(&picture(&stored, o), None, Transparency::Discard).unwrap();
    let plain = decode(None);
    for (orientation, width, names) in UPRIGHT {
        let got = decode(Some(orientation));
        assert_eq!(
            (got.width, got.height),
            (width, 6 / width),
            "orientation {orientation}"
        );
        assert_eq!(
            got.data,
            rearranged(&plain.data, names),
            "orientation {orientation}"
        );
    }
}

#[test]
fn png_is_shown_as_each_exif_orientation_says() {
    check_all_orientations(|p, o| png(p, (3, 2), ExtendedColorType::Rgb8, o));
}

#[test]
fn jpeg_is_shown_as_each_exif_orientation_says() {
    check_all_orientations(|p, o| jpeg(p, (3, 2), o));
}

#[test]
fn webp_is_shown_as_each_exif_orientation_says() {
    check_all_orientations(|p, o| webp(p, (3, 2), ExtendedColorType::Rgb8, o));
}

#[test]
fn opaque_pictures_without_rotation_decode_as_before() {
    let pixels: Vec<u8> = (0..16 * 8 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let dims = (16, 8);
    for bytes in [
        jpeg(&pixels, dims, None),
        jpeg(&pixels, dims, Some(1)),
        png(&pixels, dims, ExtendedColorType::Rgb8, None),
        webp(&pixels, dims, ExtendedColorType::Rgb8, None),
    ] {
        let before = image::load_from_memory(&bytes).unwrap().to_rgb8();
        for transparency in [Transparency::Discard, Transparency::OverWhite] {
            let got = decode_image_bytes(&bytes, None, transparency).unwrap();
            assert_eq!(got.data, before.as_raw().as_slice());
        }
    }
}

#[test]
fn unreadable_exif_leaves_the_picture_as_stored() {
    let mut out = Vec::new();
    let mut encoder = PngEncoder::new(&mut out);
    encoder
        .set_exif_metadata(b"not a tiff block".to_vec())
        .unwrap();
    let pixels = [1, 2, 3, 4, 5, 6];
    encoder
        .write_image(&pixels, 2, 1, ExtendedColorType::Rgb8)
        .unwrap();
    let got = decode_image_bytes(&out, None, Transparency::Discard).unwrap();
    assert_eq!((got.width, got.height, got.data), (2, 1, pixels.to_vec()));
}

#[test]
fn alpha_is_laid_over_white_or_dropped() {
    let rgba = [
        [200, 100, 50, 128],
        [0, 0, 0, 0],
        [0, 0, 0, 255],
        [10, 20, 30, 1],
        [90, 60, 30, 200],
        [255, 0, 128, 254],
    ]
    .concat();
    let white = [
        [227, 177, 152],
        [255, 255, 255],
        [0, 0, 0],
        [254, 254, 254],
        [126, 102, 79],
        [255, 1, 128],
    ]
    .concat();
    let dropped = [
        [200, 100, 50],
        [0, 0, 0],
        [0, 0, 0],
        [10, 20, 30],
        [90, 60, 30],
        [255, 0, 128],
    ]
    .concat();
    let color = ExtendedColorType::Rgba8;
    for bytes in [
        png(&rgba, (6, 1), color, None),
        webp(&rgba, (6, 1), color, None),
    ] {
        let on_white = decode_image_bytes(&bytes, None, Transparency::OverWhite).unwrap();
        assert_eq!(on_white.data, white);
        let discarded = decode_image_bytes(&bytes, None, Transparency::Discard).unwrap();
        assert_eq!(discarded.data, dropped);
    }
}

#[test]
fn gray_alpha_palette_and_colour_key_transparency() {
    // Each picture: one black transparent pixel, one black opaque pixel.
    let gray_alpha = png(&[0, 0, 0, 255], (2, 1), ExtendedColorType::La8, None);
    let palette = raw_png(
        2,
        3,
        &[(b"PLTE", &[0, 0, 0, 0, 0, 0]), (b"tRNS", &[0, 255])],
        &[0, 1],
    );
    let black_and_white_key = raw_png(2, 2, &[(b"tRNS", &[0, 7, 0, 7, 0, 7])], &[7, 7, 7, 0, 0, 0]);
    for (bytes, kept) in [(gray_alpha, 0), (palette, 0), (black_and_white_key, 7)] {
        let on_white = decode_image_bytes(&bytes, None, Transparency::OverWhite).unwrap();
        assert_eq!(on_white.data, [255, 255, 255, 0, 0, 0]);
        let discarded = decode_image_bytes(&bytes, None, Transparency::Discard).unwrap();
        assert_eq!(discarded.data, [kept, kept, kept, 0, 0, 0]);
    }
}

#[test]
fn only_deepseek_drops_the_alpha_channel() {
    assert_eq!(VisionArch::DeepSeekVl.transparency(), Transparency::Discard);
    for arch in [
        VisionArch::QwenVl,
        VisionArch::SiglipLlava,
        VisionArch::Inkling2,
        VisionArch::MistralPixtral,
        VisionArch::MuseGlimmer,
    ] {
        assert_eq!(arch.transparency(), Transparency::OverWhite, "{arch:?}");
    }
    // Gemma 4 has no family of its own, and a "pixtral" hint lands on the SigLIP family.
    for hint in ["Gemma4ForConditionalGeneration", "pixtral"] {
        let arch = VisionArch::from_model_hint(hint);
        assert_eq!(arch.transparency(), Transparency::OverWhite, "{hint}");
    }
}

#[test]
fn sixteen_bit_alpha_is_laid_over_white() {
    // Multiples of 257 are exact in 8 bits.
    let rgba: Vec<u8> = [200u16, 100, 50, 128, 0, 0, 0, 0]
        .iter()
        .flat_map(|v| (v * 257).to_ne_bytes())
        .collect();
    let bytes = png(&rgba, (2, 1), ExtendedColorType::Rgba16, None);
    let on_white = decode_image_bytes(&bytes, None, Transparency::OverWhite).unwrap();
    assert_eq!(on_white.data, [227, 177, 152, 255, 255, 255]);
    let discarded = decode_image_bytes(&bytes, None, Transparency::Discard).unwrap();
    assert_eq!(discarded.data, [200, 100, 50, 0, 0, 0]);
}

#[test]
fn transparent_gif_and_bmp_are_laid_over_white() {
    // One black transparent pixel, one black opaque pixel.
    let rgba = [0, 0, 0, 0, 0, 0, 0, 255];
    let mut gif = Vec::new();
    GifEncoder::new(&mut gif)
        .encode(&rgba, 2, 1, ExtendedColorType::Rgba8)
        .unwrap();
    let mut bmp = Vec::new();
    BmpEncoder::new(&mut bmp)
        .encode(&rgba, 2, 1, ExtendedColorType::Rgba8)
        .unwrap();
    for bytes in [gif, bmp] {
        let on_white = decode_image_bytes(&bytes, None, Transparency::OverWhite).unwrap();
        assert_eq!(on_white.data, [255, 255, 255, 0, 0, 0]);
        let discarded = decode_image_bytes(&bytes, None, Transparency::Discard).unwrap();
        assert_eq!(discarded.data, [0; 6]);
    }
}

#[test]
fn exif_chunk_with_the_jpeg_prefix_is_read() {
    let mut tiff = b"Exif\0\0".to_vec();
    tiff.extend_from_slice(&exif(6));
    let pixels = [1, 2, 3, 4, 5, 6];
    let mut out_png = Vec::new();
    let mut out_webp = Cursor::new(Vec::new());
    let mut png_encoder = PngEncoder::new(&mut out_png);
    png_encoder.set_exif_metadata(tiff.clone()).unwrap();
    png_encoder
        .write_image(&pixels, 2, 1, ExtendedColorType::Rgb8)
        .unwrap();
    let mut webp_encoder = WebPEncoder::new_lossless(&mut out_webp);
    webp_encoder.set_exif_metadata(tiff).unwrap();
    webp_encoder
        .write_image(&pixels, 2, 1, ExtendedColorType::Rgb8)
        .unwrap();
    for bytes in [out_png, out_webp.into_inner()] {
        let got = decode_image_bytes(&bytes, None, Transparency::Discard).unwrap();
        assert_eq!((got.width, got.height, got.data), (1, 2, pixels.to_vec()));
    }
}
