// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// FP8 block-128 DFlash2 drafter packing: bit-exact dequantization against an
// independent reference, loud rejection of malformed blocks/scales, and the real GLM-5.3 drafter.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use serde_json::json;

use super::tests::{TmpGuard, bf16, write_st};
use super::*;
use crate::fp8_block128::{FP8_BLOCK, Fp8Block128Weight};
use crate::onecw_writer::{OnecwFile, OnecwWriter};

const NAN_CODE_MASK: u8 = 0x7F;

// ---------------------------------------------------------------------------------------------
// Independent reference: E4M3FN decode from the format definition (no shared code with the packer)
// and FP16 round-to-nearest-even by searching a table of every finite FP16 magnitude.
// ---------------------------------------------------------------------------------------------

fn ref_e4m3(code: u8) -> f64 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((code >> 3) & 0xF);
    let man = f64::from(code & 7);
    if exp == 0 {
        sign * man / 8.0 * 2f64.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2f64.powi(exp - 7)
    }
}

/// Magnitude of FP16 bit pattern `b` (finite, `b < 0x7C00`); the table index equals the bit pattern.
fn f16_magnitudes() -> Vec<f64> {
    (0u16..0x7C00)
        .map(|b| {
            let e = i32::from(b >> 10);
            let m = f64::from(b & 0x3FF);
            if e == 0 {
                m / 1024.0 * 2f64.powi(-14)
            } else {
                (1.0 + m / 1024.0) * 2f64.powi(e - 15)
            }
        })
        .collect()
}

/// Nearest FP16 (ties to even bit pattern) or `None` when the value rounds to Inf.
fn ref_round_f16(mags: &[f64], v: f32) -> Option<u16> {
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = f64::from(v.abs());
    let hi = mags.partition_point(|&t| t < a);
    if hi == mags.len() {
        // Above 65504: below the 65520 midpoint it rounds down, at the tie the even neighbour is 65536.
        return (a < 65520.0).then_some(sign | 0x7BFF);
    }
    if mags[hi] == a {
        return Some(sign | hi as u16);
    }
    let lo = hi - 1;
    let (d_lo, d_hi) = (a - mags[lo], mags[hi] - a);
    let pick = if d_lo < d_hi || (d_lo == d_hi && lo % 2 == 0) {
        lo
    } else {
        hi
    };
    Some(sign | pick as u16)
}

/// Reference dequantization: FP32 product (one RNE rounding of the exact product), one FP16 rounding.
fn ref_dequant(codes: &[u8], scales: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let mags = f16_magnitudes();
    let grid_cols = cols.div_ceil(FP8_BLOCK);
    let mut out = vec![0u8; rows * cols * 2];
    for br in 0..rows.div_ceil(FP8_BLOCK) {
        for bc in 0..grid_cols {
            let scale = f64::from(scales[br * grid_cols + bc]);
            let table: Vec<Option<u16>> = (0..=255u8)
                .map(|c| {
                    (c & NAN_CODE_MASK != NAN_CODE_MASK)
                        .then(|| ref_round_f16(&mags, (ref_e4m3(c) * scale) as f32))
                        .flatten()
                })
                .collect();
            for r in br * FP8_BLOCK..rows.min((br + 1) * FP8_BLOCK) {
                for c in bc * FP8_BLOCK..cols.min((bc + 1) * FP8_BLOCK) {
                    let h = table[usize::from(codes[r * cols + c])].expect("reference overflow");
                    out[(r * cols + c) * 2..][..2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
    }
    out
}

/// Reference BF16 -> FP16 for every finite BF16 bit pattern (65536 entries; `u16::MAX` marks values
/// that are NaN/Inf or round to Inf, which the packer must reject).
fn ref_bf16_table() -> Vec<u16> {
    let mags = f16_magnitudes();
    (0..=u16::MAX)
        .map(|b| {
            let v = f32::from_bits(u32::from(b) << 16);
            if v.is_finite() {
                ref_round_f16(&mags, v).unwrap_or(u16::MAX)
            } else {
                u16::MAX
            }
        })
        .collect()
}

fn ref_bf16_to_f16_bytes(table: &[u16], bf16_bytes: &[u8]) -> Vec<u8> {
    bf16_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|c| table[usize::from(u16::from_le_bytes(*c))].to_le_bytes())
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Synthetic data
// ---------------------------------------------------------------------------------------------

const SCALE_CYCLE: [f32; 8] = [
    0.0123,
    1.0,
    3.5e-5,
    0.333_333_34,
    7.0,
    2.5e-7,
    100.0,
    0.0625,
];

/// Codes cycle through all 254 non-NaN E4M3 codes (shifted per row); scales vary per block.
fn synthetic_fp8(rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let valid: Vec<u8> = (0..=255u8)
        .filter(|c| c & NAN_CODE_MASK != NAN_CODE_MASK)
        .collect();
    let codes = (0..rows * cols)
        .map(|i| valid[(i + i / cols * 7) % valid.len()])
        .collect();
    let blocks = rows.div_ceil(FP8_BLOCK) * cols.div_ceil(FP8_BLOCK);
    let scales = (0..blocks)
        .map(|i| SCALE_CYCLE[i % SCALE_CYCLE.len()])
        .collect();
    (codes, scales)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

type StItem = (String, &'static str, Vec<usize>, Vec<u8>);

fn fp8_items(name: &str, rows: usize, cols: usize) -> (Vec<StItem>, Vec<u8>) {
    let (codes, scales) = synthetic_fp8(rows, cols);
    let reference = ref_dequant(&codes, &scales, rows, cols);
    let grid = vec![rows.div_ceil(FP8_BLOCK), cols.div_ceil(FP8_BLOCK)];
    let items = vec![
        (name.to_string(), "F8_E4M3", vec![rows, cols], codes),
        (format!("{name}_scale_inv"), "F32", grid, f32_bytes(&scales)),
    ];
    (items, reference)
}

fn write_items(tag: &str, items: &[StItem]) -> (TmpGuard, RawSafetensorsStore) {
    let tmp = TmpGuard::new(tag);
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = items
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&tmp.0.join("model.safetensors"), &refs);
    let store = RawSafetensorsStore::open(&tmp.0).unwrap();
    (tmp, store)
}

fn read_error(items: &[StItem]) -> String {
    let (_tmp, store) = write_items("fp8_err", items);
    let err = Fp8Block128Weight::read(&store, "w.weight")
        .and_then(|w| w.dequant_fp16("w.weight"))
        .expect_err("malformed FP8 weight must be rejected");
    format!("{err:#}")
}

#[test]
fn fp8_block_dequant_is_bit_identical_to_independent_reference() {
    // Full grid, partial edge blocks in both directions, and a single row of blocks.
    for (rows, cols) in [(256, 384), (130, 200), (128, 128), (1, 129)] {
        let (items, reference) = fp8_items("w.weight", rows, cols);
        let (_tmp, store) = write_items("fp8_ref", &items);
        let w = Fp8Block128Weight::read(&store, "w.weight").unwrap();
        assert_eq!((w.codes.len() / w.cols, w.cols), (rows, cols));
        assert_eq!(w.codes, items[0].3, "the codes are read unchanged");
        assert_eq!(w.scales.len(), rows.div_ceil(128) * cols.div_ceil(128));
        let got = w.dequant_fp16("w.weight").unwrap();
        assert_eq!(got, reference, "{rows}x{cols}");
    }
}

#[test]
fn fp8_dequant_covers_signed_zero_and_fp16_subnormals() {
    let mut codes = vec![0u8; 128];
    codes[0] = 0x80; // -0.0
    codes[1] = 0x01; // smallest E4M3 subnormal 2^-9
    codes[2] = 0x81;
    codes[3] = 0x7E; // 448
    // 2^-9 * 1e-4 is 3.3 steps of the FP16 subnormals (2^-24).
    let scales = [1.0e-4f32];
    let items: Vec<StItem> = vec![
        ("w.weight".into(), "F8_E4M3", vec![1, 128], codes.clone()),
        (
            "w.weight_scale_inv".into(),
            "F32",
            vec![1, 1],
            f32_bytes(&scales),
        ),
    ];
    let (_tmp, store) = write_items("fp8_zero", &items);
    let got = Fp8Block128Weight::read(&store, "w.weight")
        .unwrap()
        .dequant_fp16("w.weight")
        .unwrap();
    assert_eq!(got, ref_dequant(&codes, &scales, 1, 128));
    let value = |i: usize| u16::from_le_bytes([got[2 * i], got[2 * i + 1]]);
    assert_eq!(
        [value(0), value(1), value(2)],
        [0x8000, 0x0003, 0x8003],
        "-0.0 and the two FP16 subnormals"
    );
}

#[test]
fn fp8_malformed_blocks_and_scales_are_rejected_loudly() {
    let (base, _) = fp8_items("w.weight", 256, 256);
    let with_scale = |dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>| -> Vec<StItem> {
        vec![
            base[0].clone(),
            ("w.weight_scale_inv".into(), dtype, shape, bytes),
        ]
    };
    let four = f32_bytes(&[1.0; 4]);

    assert!(read_error(&base[..1]).contains("no scale tensor 'w.weight_scale_inv'"));
    for shape in [vec![1, 2], vec![2, 1], vec![3, 2], vec![4], vec![1, 2, 2]] {
        let n: usize = shape.iter().product();
        let e = read_error(&with_scale("F32", shape.clone(), f32_bytes(&vec![1.0; n])));
        assert!(e.contains("block grid"), "{shape:?}: {e}");
    }
    let e = read_error(&with_scale("BF16", vec![2, 2], bf16(&[1.0; 4])));
    assert!(e.contains("expected F32"), "{e}");
    // E8M0 scales (power-of-2 bytes of other checkpoints) are not this checkpoint's format.
    let e = read_error(&with_scale("F8_E8M0", vec![2, 2], vec![127; 4]));
    assert!(e.contains("expected F32"), "{e}");
    let e = read_error(&with_scale(
        "F32",
        vec![2, 2],
        f32_bytes(&[1.0, f32::NAN, 1.0, 1.0]),
    ));
    assert!(
        e.contains("'w.weight_scale_inv' element 1 is not finite"),
        "{e}"
    );
    let e = read_error(&with_scale(
        "F32",
        vec![2, 2],
        f32_bytes(&[1.0, f32::INFINITY, 1.0, 1.0]),
    ));
    assert!(
        e.contains("'w.weight_scale_inv' element 1 is not finite"),
        "{e}"
    );

    let mut nan_code = base[0].clone();
    nan_code.3[5] = 0x7F;
    assert!(
        read_error(&[
            nan_code,
            ("w.weight_scale_inv".into(), "F32", vec![2, 2], four.clone())
        ])
        .contains("exceeds the FP16 range")
    );

    let mut huge = base[0].clone();
    huge.3[9] = 0x7E; // 448 * 200 = 89600 > 65504
    let e = read_error(&[
        huge,
        (
            "w.weight_scale_inv".into(),
            "F32",
            vec![2, 2],
            f32_bytes(&[200.0; 4]),
        ),
    ]);
    assert!(e.contains("exceeds the FP16 range"), "{e}");

    let mut one_d = base[0].clone();
    one_d.2 = vec![256 * 256];
    let e = read_error(&[
        one_d,
        ("w.weight_scale_inv".into(), "F32", vec![2, 2], four.clone()),
    ]);
    assert!(e.contains("must be 2D"), "{e}");

    let mut wrong_dtype = base[0].clone();
    wrong_dtype.1 = "BF16";
    wrong_dtype.3 = bf16(&vec![1.0; 256 * 256]);
    let e = read_error(&[
        wrong_dtype,
        ("w.weight_scale_inv".into(), "F32", vec![2, 2], four),
    ]);
    assert!(e.contains("expected F8_E4M3"), "{e}");
}

#[test]
fn bf16_value_beyond_fp16_range_is_rejected_not_clamped() {
    for bad in [1.0e30f32, f32::INFINITY, f32::NAN] {
        let items: Vec<StItem> = vec![(
            "n.weight".into(),
            "BF16",
            vec![4],
            bf16(&[1.0, bad, 2.0, 3.0]),
        )];
        let (_tmp, store) = write_items("bf16_range", &items);
        let e = format!("{:#}", read_st_fp16(&store, "n.weight").err().unwrap());
        assert!(e.contains("'n.weight' element 1"), "{e}");
    }
    let items: Vec<StItem> = vec![("n.weight".into(), "BF16", vec![2], bf16(&[65504.0, -0.5]))];
    let (_tmp, store) = write_items("bf16_max", &items);
    assert!(read_st_fp16(&store, "n.weight").is_ok());
}

// ---------------------------------------------------------------------------------------------
// Whole-drafter packing, synthetic (hidden 128, one layer) and real (GLM-5.3 drafter)
// ---------------------------------------------------------------------------------------------

/// Names of the tensors a drafter pack contains for `layers` layers with FP8 projections.
fn drafter_fp8_names(layers: usize) -> Vec<(String, usize, usize)> {
    // (name, rows, cols) for hidden 128, 2 heads, 1 KV head, head_dim 128, intermediate 128, 5 taps.
    let mut v = vec![("fc.weight".to_string(), 128, 640)];
    for d in 0..layers {
        for (n, r, c) in [
            ("self_attn.q_proj", 256, 128),
            ("self_attn.k_proj", 128, 128),
            ("self_attn.v_proj", 128, 128),
            ("self_attn.o_proj", 128, 256),
            ("mlp.gate_proj", 128, 128),
            ("mlp.up_proj", 128, 128),
            ("mlp.down_proj", 128, 128),
        ] {
            v.push((format!("layers.{d}.{n}.weight"), r, c));
        }
    }
    v
}

fn synthetic_drafter(tag: &str, skip_scale: Option<&str>) -> (TmpGuard, Vec<(String, Vec<u8>)>) {
    let tmp = TmpGuard::new(tag);
    let cfg = json!({
        "architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": 128,
        "intermediate_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 128, "is_causal": false, "rope_parameters": {"rope_theta": 10000.0},
        "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
                          "mask_token_id": 154856, "target_layer_ids": [5, 14, 24, 33, 42]}
    });
    fs::write(tmp.0.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut items: Vec<StItem> = Vec::new();
    let mut refs = Vec::new();
    for (name, rows, cols) in drafter_fp8_names(1) {
        let (mut it, reference) = fp8_items(&name, rows, cols);
        if skip_scale == Some(name.as_str()) {
            it.pop();
        }
        items.extend(it);
        refs.push((name, reference));
    }
    for (n, shape) in [
        ("hidden_norm.weight", vec![128]),
        ("norm.weight", vec![128]),
        ("layers.0.input_layernorm.weight", vec![128]),
        ("layers.0.post_attention_layernorm.weight", vec![128]),
        ("layers.0.self_attn.q_norm.weight", vec![128]),
        ("layers.0.self_attn.k_norm.weight", vec![128]),
        ("layers.0.attention_conv.base_kernel", vec![2, 2, 128]),
        (
            "layers.0.attention_conv.kernel_projection.weight",
            vec![8, 128],
        ),
        ("layers.0.mlp_conv.base_kernel", vec![2, 2, 128]),
        ("layers.0.mlp_conv.kernel_projection.weight", vec![8, 128]),
    ] {
        let n_el: usize = shape.iter().product();
        items.push((n.into(), "BF16", shape, bf16(&vec![0.75; n_el])));
    }
    let refs_st: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = items
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&tmp.0.join("model.safetensors"), &refs_st);
    (tmp, refs)
}

fn pack_tp1(dir: &std::path::Path, out: PathBuf) -> Result<OnecwFile> {
    let mut writers = vec![OnecwWriter::create(
        &out, 0, 1, 1, 1, "dflash2", true, false,
    )?];
    pack_dflash2_sidecar(dir, &mut writers, 1)?;
    for w in writers {
        w.finish()?;
    }
    OnecwFile::open(&out)
}

#[test]
fn synthetic_fp8_drafter_packs_dequantized_fp16() {
    let (tmp, refs) = synthetic_drafter("fp8_pack", None);
    let f = pack_tp1(&tmp.0, tmp.0.join("out.1cw")).unwrap();
    let get = |n: &str| {
        f.read_tensor_bytes(&format!("dflash2.{n}"))
            .unwrap()
            .unwrap()
    };
    let reference = |n: &str| refs.iter().find(|(k, _)| k == n).unwrap().1.clone();
    for n in [
        "fc.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.0.self_attn.o_proj.weight",
        "layers.0.mlp.down_proj.weight",
    ] {
        assert_eq!(get(n), reference(n), "{n}");
    }
    let fused = [
        reference("layers.0.mlp.gate_proj.weight"),
        reference("layers.0.mlp.up_proj.weight"),
    ]
    .concat();
    assert_eq!(get("layers.0.mlp.gate_up_proj.weight"), fused);
    assert_eq!(f.tensor("dflash2.fc.weight").unwrap().dtype, "fp16");
}

#[test]
fn drafter_pack_with_missing_scale_fails_and_names_the_tensor() {
    let (tmp, _) = synthetic_drafter("fp8_noscale", Some("layers.0.mlp.up_proj.weight"));
    let err = pack_tp1(&tmp.0, tmp.0.join("out.1cw")).err().unwrap();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("layers.0.mlp.up_proj.weight_scale_inv"),
        "{msg}"
    );
}

/// Real GLM-5.3 drafter checkpoint directory (`GLM_DFLASH2_DRAFTER_DIR`).
fn real_drafter_dir() -> PathBuf {
    std::env::var_os("GLM_DFLASH2_DRAFTER_DIR")
        .map(PathBuf::from)
        .expect("GLM_DFLASH2_DRAFTER_DIR must point at the GLM DFlash2 FP8-Block128 drafter")
}

fn fp8_weight_keys(store: &RawSafetensorsStore) -> Vec<String> {
    let mut keys: Vec<String> = store
        .keys()
        .iter()
        .filter(|k| store.meta(k).unwrap().dtype == RawStDtype::Fp8E4m3)
        .cloned()
        .collect();
    keys.sort();
    keys
}

#[test]
#[ignore = "needs GLM_DFLASH2_DRAFTER_DIR (real 1.3 GB drafter); run with --ignored --release"]
fn real_drafter_all_36_fp8_weights_dequantize_bit_identically() {
    let store = RawSafetensorsStore::open(&real_drafter_dir()).unwrap();
    let keys = fp8_weight_keys(&store);
    let scale_keys = store
        .keys()
        .iter()
        .filter(|k| k.ends_with("_scale_inv"))
        .count();
    assert_eq!(
        (keys.len(), scale_keys),
        (36, 36),
        "5 layers x 7 + fc, each with a scale"
    );
    let mut elements = 0usize;
    for k in &keys {
        let w = Fp8Block128Weight::read(&store, k).unwrap();
        let got = w.dequant_fp16(k).unwrap();
        let reference = ref_dequant(&w.codes, &w.scales, w.codes.len() / w.cols, w.cols);
        assert!(
            got == reference,
            "{k}: dequantization differs from the reference"
        );
        elements += w.codes.len();
        eprintln!(
            "fp8 {k:<48} {:>6} x {:<6} bit-identical",
            w.codes.len() / w.cols,
            w.cols
        );
    }
    eprintln!("36 FP8 weights, {elements} elements, 0 differences");
}

#[test]
#[ignore = "needs GLM_DFLASH2_DRAFTER_DIR and GLM_DFLASH2_PACK_TEST_OUT; run with --ignored --release"]
fn real_drafter_full_pack_matches_reference_for_every_tensor() {
    let src = real_drafter_dir();
    let out_dir = PathBuf::from(
        std::env::var_os("GLM_DFLASH2_PACK_TEST_OUT")
            .expect("GLM_DFLASH2_PACK_TEST_OUT must name the test output folder"),
    );
    fs::create_dir_all(&out_dir).unwrap();
    let out = out_dir.join("glm53-dflash2-drafter.1cw");
    let f = pack_tp1(&src, out.clone()).unwrap();

    let spec = inspect_dflash2_spec(&src).unwrap();
    assert_eq!(
        (
            spec.num_layers,
            spec.hidden_size,
            spec.intermediate_size,
            spec.num_attention_heads
        ),
        (5, 4096, 12288, 32)
    );
    assert_eq!(
        (spec.num_key_value_heads, spec.head_dim, spec.block_size),
        (8, 128, 8)
    );
    assert_eq!(
        (
            spec.mask_token_id,
            spec.conv_kernel_size,
            spec.conv_group_size
        ),
        (154_856, 2, 16)
    );
    assert_eq!(spec.sliding_window, 2048);
    assert_eq!(spec.target_layer_ids, vec![5, 14, 24, 33, 42]);
    assert!(!spec.is_causal);
    assert_eq!(spec.rope_theta, Some(10_000.0));
    let meta: Vec<i32> = f
        .read_tensor_bytes("dflash2.meta")
        .unwrap()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    assert_eq!(meta, spec.encode_meta_i32());
    assert_eq!(f32::from_bits(meta[21] as u32), 10_000.0);

    let store = RawSafetensorsStore::open(&src).unwrap();
    let bf16_table = ref_bf16_table();
    let mut expected_names: BTreeSet<String> = ["dflash2.meta", "dflash2.config_meta"]
        .map(String::from)
        .into();
    let (mut n_fp8, mut n_bf16) = (0, 0);
    let mut total_bytes = 0u64;
    let mut rows_out = Vec::new();
    for key in store.keys() {
        if key.ends_with("_scale_inv")
            || (key.ends_with("up_proj.weight") && key.starts_with("layers."))
        {
            continue; // scales are consumed by their weight; up_proj is fused with gate_proj below
        }
        let m = store.meta(key).unwrap();
        let reference = if m.dtype == RawStDtype::Fp8E4m3 {
            n_fp8 += 1;
            let w = Fp8Block128Weight::read(&store, key).unwrap();
            ref_dequant(&w.codes, &w.scales, w.codes.len() / w.cols, w.cols)
        } else {
            assert_eq!(m.dtype, RawStDtype::Bf16, "{key}");
            n_bf16 += 1;
            ref_bf16_to_f16_bytes(&bf16_table, &store.read_tensor(key).unwrap())
        };
        let (dst, expected, shape) = if let Some(prefix) = key.strip_suffix("gate_proj.weight") {
            let up = format!("{prefix}up_proj.weight");
            let w = Fp8Block128Weight::read(&store, &up).unwrap();
            n_fp8 += 1;
            let up_ref = ref_dequant(&w.codes, &w.scales, w.codes.len() / w.cols, w.cols);
            let shape = vec![(m.shape[0] * 2) as i64, m.shape[1] as i64];
            (
                format!("dflash2.{prefix}gate_up_proj.weight"),
                [reference, up_ref].concat(),
                shape,
            )
        } else {
            (
                format!("dflash2.{key}"),
                reference,
                m.shape.iter().map(|&d| d as i64).collect(),
            )
        };
        let tm = f
            .tensor(&dst)
            .unwrap_or_else(|| panic!("pack lacks '{dst}'"));
        assert_eq!((tm.dtype.as_str(), &tm.shape), ("fp16", &shape), "{dst}");
        let got = f.read_tensor_bytes(&dst).unwrap().unwrap();
        assert!(
            got == expected,
            "{dst}: pack differs from the independent reference"
        );
        total_bytes += tm.nbytes;
        rows_out.push((dst.clone(), shape, tm.nbytes));
        expected_names.insert(dst);
    }
    assert_eq!((n_fp8, n_bf16), (36, 45));
    let actual: BTreeSet<String> = f.tensor_names().into_iter().map(String::from).collect();
    assert_eq!(
        actual, expected_names,
        "pack must hold exactly the expected tensors"
    );
    for (name, shape, nbytes) in &rows_out {
        eprintln!("pack {name:<62} {shape:?} {nbytes}");
    }
    eprintln!(
        "pack tensors: {} (36 FP8 -> fp16 [5x7 + fc], 45 BF16 -> fp16, 2 meta), payload {total_bytes} B, file {} B",
        actual.len(),
        fs::metadata(&out).unwrap().len()
    );
}
