// SPDX-License-Identifier: Apache-2.0
// Round trips and rejections of the six-bit scale planes; the real-pack test is `#[ignore]`d and
// needs `GLM_PACKS_DIR`.

use super::*;
use crate::format::OnecwTensorMeta;
use crate::loader::LoadedTensor;
use crate::nvfp4_layout::{expert_scale_tag, expert_scales_of};
use crate::onecw_writer::OnecwFile;

/// Deterministic xorshift so the tests need no random-number crate.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Rows whose span is exactly `span` (base at `first`, one group at the top, one at the base).
fn rows_with_span(rng: &mut Rng, experts: usize, rows: usize, groups: usize, span: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(experts * rows * groups);
    for _ in 0..experts * rows {
        let base = (rng.next() % (0x7F - u64::from(span))) as u8;
        let mut row: Vec<u8> = (0..groups)
            .map(|_| base + (rng.next() % (u64::from(span) + 1)) as u8)
            .collect();
        row[0] = base;
        row[groups - 1] = base + span;
        out.extend(row);
    }
    out
}

#[test]
fn round_trip_is_bit_exact_at_the_span_limits() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for span in [0u8, 1, 15, 16, 31, 32, 47, 63] {
        let scales = rows_with_span(&mut rng, 3, 5, 8, span);
        let planes = encode_scale_planes(&scales, 3, 5, 8).unwrap();
        assert_eq!(
            decode_scale_planes(&planes, 3, 5, 8).unwrap(),
            scales,
            "span {span}"
        );
    }
}

#[test]
fn round_trip_is_bit_exact_for_random_rows() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for groups in [4usize, 8, 128, 256] {
        let mut scales = Vec::new();
        for _ in 0..4 * 7 {
            let span = (rng.next() % 64) as u8;
            scales.extend(rows_with_span(&mut rng, 1, 1, groups, span));
        }
        let planes = encode_scale_planes(&scales, 4, 7, groups).unwrap();
        assert_eq!(
            decode_scale_planes(&planes, 4, 7, groups).unwrap(),
            scales,
            "G {groups}"
        );
    }
}

#[test]
fn bit_positions_follow_the_documented_layout() {
    // Row 0: base 0x10, deltas 0, 1, 32, 63 -> nibbles 0, 1, 0, 15 and high bits 0, 0, 2, 3.
    let planes =
        encode_scale_planes(&[0x10, 0x11, 0x30, 0x4F, 0x10, 0x10, 0x10, 0x10], 1, 2, 4).unwrap();
    assert_eq!(planes[..2], [0x10, 0x10]);
    assert_eq!(planes[2..6], [0x10, 0xF0, 0x00, 0x00]);
    assert_eq!(planes[6..], [0b1110_0000, 0x00]);
}

#[test]
fn size_is_rows_times_one_plus_three_quarters_groups() {
    assert_eq!(plane_bytes_per_expert(4096, 256).unwrap(), 790_528);
    assert_eq!(plane_bytes_per_expert(4096, 128).unwrap(), 397_312);
    let planes = encode_scale_planes(&[0x38; 2 * 6 * 8], 2, 6, 8).unwrap();
    assert_eq!(planes.len(), 2 * 6 * (1 + 3 * 8 / 4));
}

#[test]
fn span_of_64_is_rejected_with_expert_and_row() {
    let mut scales = vec![0x30u8; 2 * 3 * 4];
    scales[(3 + 2) * 4 + 1] = 0x30 + 64; // expert 1, row 2
    let err = encode_scale_planes(&scales, 2, 3, 4)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("expert 1 row 2") && err.contains("span 64"),
        "{err}"
    );
}

#[test]
fn bytes_from_0x7f_on_are_rejected() {
    for bad in [0x7Fu8, 0x80, 0xFF] {
        let mut scales = vec![0x7Eu8; 2 * 2 * 4];
        scales[4 + 3] = bad; // expert 0, row 1
        let err = encode_scale_planes(&scales, 2, 2, 4)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("expert 0 row 1") && err.contains("0x7f"),
            "{bad:#x}: {err}"
        );
    }
}

#[test]
fn damaged_planes_fail_instead_of_wrapping() {
    // One row of four groups: base 0xFF plus any delta leaves the byte range.
    let mut planes = encode_scale_planes(&[10u8, 11, 12, 13], 1, 1, 4).unwrap();
    planes[0] = 0xFF;
    assert!(decode_scale_planes(&planes, 1, 1, 4).is_err());
    // A base that fits but pushes base + delta to the e4m3 NaN byte 0x7F is refused too.
    planes[0] = 0x7F - 1;
    planes[1] = 0x01; // group 0 gets delta 1, 0x7E + 1 = 0x7F
    assert!(decode_scale_planes(&planes, 1, 1, 4).is_err());
}

#[test]
fn a_shape_whose_byte_count_overflows_is_refused() {
    assert!(decode_scale_planes(&[], usize::MAX, 1, 4).is_err());
    assert!(encode_scale_planes(&[], usize::MAX, 1, 4).is_err());
}

#[test]
fn a_row_count_whose_products_overflow_is_refused() {
    // 3 * groups overflows.
    assert!(plane_bytes_per_expert(2, usize::MAX - 3).is_err());
    // rows * per_row overflows.
    assert!(plane_bytes_per_expert(usize::MAX, 4).is_err());
    // The raw layout fits (7 bytes per row of 8 groups) but the raster rows * groups does not.
    assert!(plane_bytes_per_expert(1 << 61, 8).is_ok());
    assert!(encode_scale_planes(&[], 1, 1 << 61, 8).is_err());
    assert!(decode_scale_planes(&[], 1, 1 << 61, 8).is_err());
}

#[test]
fn shapes_and_lengths_are_checked() {
    assert!(plane_bytes_per_expert(4, 6).is_err());
    assert!(encode_scale_planes(&[0u8; 12], 1, 2, 6).is_err());
    assert!(encode_scale_planes(&[0u8; 7], 1, 2, 4).is_err());
    assert!(decode_scale_planes(&[0u8; 7], 1, 2, 4).is_err());
}

/// `OnecwTensorMeta` the way the loader's tensor table holds it.
fn loaded_tensor(meta: &OnecwTensorMeta) -> LoadedTensor {
    LoadedTensor {
        name: meta.name.clone(),
        offset: meta.offset,
        nbytes: meta.nbytes,
        dtype: meta.parse_dtype().unwrap(),
        ggml_type: meta.parse_ggml_type(),
        layout: meta.parse_layout().unwrap(),
        shape: meta.shape.clone(),
        replicated: meta.replicated,
        global_scale: meta.global_scale,
        quant_group_size: 0,
    }
}

/// The expert scales of finished GLM-5.3 PP5 packs (`GLM_PACKS_DIR`, read-only) survive the round
/// trip byte for byte, `w13` and `w2` alike: layer 43 of stage 4 holds the widest row span of all
/// (56, in `w2`), layer 3 of stage 0 the narrow ones. The pack may hold the scales in either
/// format: the loader's own `expert_scales_of` says which (dtype tag and byte count), and the
/// manifest dtype and shape are the ones `expert_scale_tag` writes for that format. An FP8 raster
/// is encoded and must decode to itself, stored planes are decoded and must encode to the stored
/// bytes. Ignored without the packs, so that a green run never means "nothing was checked".
#[test]
#[ignore = "needs GLM_PACKS_DIR: finished GLM-5.3 PP5 packs (FP8 raster or six-bit planes)"]
fn real_pack_widest_scales_round_trip() {
    let packs = onecat_plan::test_env::require_path("GLM_PACKS_DIR").unwrap();
    let mut widest = 0;
    for (stage, layer) in [(4, 43), (0, 3)] {
        let file = OnecwFile::open(&packs.join(format!("stage{stage}/rank0.1cw"))).unwrap();
        let meta_of = |name: &str| {
            file.tensor(name)
                .unwrap_or_else(|| panic!("missing '{name}'"))
        };
        for proj in ["w13", "w2"] {
            let prefix = format!("layers.{layer}.mlp.experts.{proj}");
            // The codes `[E, N, K / 2]` give the shape in both scale formats.
            let codes = &meta_of(&format!("{prefix}.weight_packed")).shape;
            let [experts, rows, half_k] = codes[..] else {
                panic!("the codes of {prefix} have shape {codes:?}, expected [E, N, K / 2]");
            };
            let (experts, rows, groups) = (experts as usize, rows as usize, half_k as usize / 8);
            let name = format!("{prefix}.weight_scale");
            let meta = meta_of(&name);
            let stored_as = expert_scales_of(
                &loaded_tensor(meta),
                experts,
                rows as i32,
                (groups * 16) as i32,
            )
            .unwrap();
            let (dtype, shape) = expert_scale_tag(stored_as, experts, rows, groups).unwrap();
            assert_eq!(
                (meta.dtype.as_str(), &meta.shape),
                (dtype, &shape),
                "{name}"
            );

            let stored = file.read_tensor_bytes(&name).unwrap().unwrap();
            let (scales, planes) = match stored_as {
                Nvfp4Scales::Fp8 => {
                    let planes = encode_scale_planes(&stored, experts, rows, groups).unwrap();
                    (stored, planes)
                }
                Nvfp4Scales::S6Planes => (
                    decode_scale_planes(&stored, experts, rows, groups).unwrap(),
                    stored,
                ),
            };
            assert_eq!(
                planes.len(),
                experts * plane_bytes_per_expert(rows, groups).unwrap(),
                "{name}"
            );
            assert!(
                encode_scale_planes(&scales, experts, rows, groups).unwrap() == planes,
                "{name}: encoding the scales gives other planes"
            );
            assert!(
                decode_scale_planes(&planes, experts, rows, groups).unwrap() == scales,
                "{name}: decoding the planes gives other scales"
            );
            let span = scales
                .chunks_exact(groups)
                .map(|r| r.iter().max().unwrap() - r.iter().min().unwrap())
                .max()
                .unwrap();
            eprintln!(
                "{name}: {experts} x {rows} x {groups} as {stored_as:?}, widest row span {span}"
            );
            widest = widest.max(span);
        }
    }
    assert_eq!(widest, 56, "the widest row span of the real scales");
}
