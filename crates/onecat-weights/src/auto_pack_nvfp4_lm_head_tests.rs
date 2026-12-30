// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Regression tests for quantized NVFP4 lm_head auto-packing at TP1/TP2/TP4.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;
use crate::pack_ops::{dequant_nvfp4_to_fp16, f32_to_fp8_e4m3};
use crate::{ONECW_FLAG_REPLICATED_OMITTED, pack_hf_safetensors_to_onecw};

const HIDDEN: usize = 32;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "onecat_apack_nvfp4_lmhead_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy)]
enum HeadFormat {
    ModelOpt,
    CompressedTensors,
}

impl HeadFormat {
    const ALL: [Self; 2] = [Self::ModelOpt, Self::CompressedTensors];

    fn name(self) -> &'static str {
        match self {
            Self::ModelOpt => "modelopt",
            Self::CompressedTensors => "compressed-tensors",
        }
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

/// Tiny Qwen3 dense model with an NVFP4-quantized output head.
///
/// Row 0 group 0 is `[0x21, ...]` (E2M1 0.5, 1.0) with E4M3 scale 1.0;
/// row 0 group 1 starts with `0x43` (E2M1 1.5, 2.0) with E4M3 scale 2.0.
/// The global decode multiplier is 0.5 for both checkpoint conventions, so the first two
/// elements of each group are 0.25, 0.5 and 1.5, 2.0 respectively.
fn write_dense_model_with_nvfp4_head(
    model_dir: &Path,
    vocab: usize,
    format: HeadFormat,
) -> Vec<u8> {
    fs::create_dir_all(model_dir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "vocab_size": vocab, "tie_word_embeddings": false
    });
    fs::write(model_dir.join("config.json"), cfg.to_string()).unwrap();

    let k_half = HIDDEN / 2;
    let k_groups = HIDDEN / 16;
    let mut codes = vec![0u8; vocab * k_half];
    let mut scales = vec![0u8; vocab * k_groups];
    for row in 0..vocab {
        for byte in 0..k_half {
            let packed = if row == 0 && byte == 0 {
                0x21
            } else if row == 0 && byte == 8 {
                0x43
            } else {
                let lo = ((row + byte + 1) % 16) as u8;
                let hi = ((row * 3 + byte + 5) % 16) as u8;
                lo | (hi << 4)
            };
            codes[row * k_half + byte] = packed;
        }
        for group in 0..k_groups {
            // Every value is exactly representable in E4M3FN; varying by row detects a wrong
            // scale-slice offset for TP ranks > 0.
            let scale = [1.0f32, 2.0, 0.5, 4.0][(row + group) % 4];
            scales[row * k_groups + group] = f32_to_fp8_e4m3(scale);
        }
    }
    let eff_scale = 0.5f32;
    let reference = dequant_nvfp4_to_fp16(&codes, &scales, vocab, HIDDEN, eff_scale).unwrap();

    let mut tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![vocab, HIDDEN],
            bf16_bytes(&vec![0.125; vocab * HIDDEN]),
        ),
        (
            "model.norm.weight",
            "BF16",
            vec![HIDDEN],
            bf16_bytes(&[1.0; HIDDEN]),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![HIDDEN],
            bf16_bytes(&[1.0; HIDDEN]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![HIDDEN],
            bf16_bytes(&[1.0; HIDDEN]),
        ),
    ];
    for (name, r, c) in [
        ("model.layers.0.self_attn.q_proj.weight", 32, 32),
        ("model.layers.0.self_attn.k_proj.weight", 16, 32),
        ("model.layers.0.self_attn.v_proj.weight", 16, 32),
        ("model.layers.0.self_attn.o_proj.weight", 32, 32),
        ("model.layers.0.mlp.gate_proj.weight", 64, 32),
        ("model.layers.0.mlp.up_proj.weight", 64, 32),
        ("model.layers.0.mlp.down_proj.weight", 32, 64),
    ] {
        tensors.push((name, "BF16", vec![r, c], bf16_bytes(&vec![0.5; r * c])));
    }
    match format {
        HeadFormat::ModelOpt => {
            tensors.push(("lm_head.weight", "U8", vec![vocab, k_half], codes));
            tensors.push((
                "lm_head.weight_scale",
                "F8_E4M3",
                vec![vocab, k_groups],
                scales,
            ));
            tensors.push((
                "lm_head.weight_scale_2",
                "F32",
                vec![],
                f32_bytes(&[eff_scale]),
            ));
            // Present in NVIDIA QAD checkpoints; irrelevant once the weight is dense FP16.
            tensors.push(("lm_head.input_scale", "F32", vec![], f32_bytes(&[2.25])));
        }
        HeadFormat::CompressedTensors => {
            tensors.push(("lm_head.weight_packed", "U8", vec![vocab, k_half], codes));
            tensors.push((
                "lm_head.weight_scale",
                "F8_E4M3",
                vec![vocab, k_groups],
                scales,
            ));
            // Compressed-tensors stores the global encode scale; dequantization inverts it.
            tensors.push((
                "lm_head.weight_global_scale",
                "F32",
                vec![1],
                f32_bytes(&[1.0 / eff_scale]),
            ));
        }
    }
    write_safetensors(&model_dir.join("model.safetensors"), &tensors);
    reference
}

fn read_f16(bytes: &[u8], index: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]))
}

fn assert_nvfp4_head_packs_for_tp(format: HeadFormat, tp: usize) {
    let tmp = TempDirGuard::new(&format!("{}_tp{}", format.name(), tp));
    let model_dir = tmp.0.join("model");
    let out_dir = tmp.0.join("packed");
    let reference = write_dense_model_with_nvfp4_head(&model_dir, 16, format);
    assert_eq!(
        (
            read_f16(&reference, 0),
            read_f16(&reference, 1),
            read_f16(&reference, 16),
            read_f16(&reference, 17),
        ),
        (0.25, 0.5, 1.5, 2.0),
        "dequantization reference must apply E4M3 group scale and ModelOpt global multiplier"
    );

    pack_hf_safetensors_to_onecw(&model_dir, &out_dir, tp, 1, false, true).unwrap();
    let rows_per_rank = 16 / tp;
    let rank_bytes = rows_per_rank * HIDDEN * 2;
    let mut assembled = Vec::with_capacity(reference.len());
    for rank in 0..tp {
        let f = OnecwFile::open(&out_dir.join(format!("rank{rank}.1cw"))).unwrap();
        let meta = f.tensor("lm_head.weight").unwrap();
        assert_eq!(meta.dtype, "fp16", "{} tp={tp} rank={rank}", format.name());
        assert_eq!(
            meta.shape,
            vec![rows_per_rank as i64, HIDDEN as i64],
            "{} tp={tp} rank={rank}",
            format.name()
        );
        assert_eq!(meta.nbytes, rank_bytes as u64);
        let bytes = f.read_tensor_bytes("lm_head.weight").unwrap().unwrap();
        assert_eq!(bytes.len(), rank_bytes);
        assembled.extend_from_slice(&bytes);
    }
    assert_eq!(
        assembled,
        reference,
        "{} TP{tp} lm_head must equal the full NVFP4 dequantization",
        format.name()
    );
}

#[test]
fn auto_pack_dequantizes_nvfp4_lm_head_for_tp1_tp2_tp4() {
    for format in HeadFormat::ALL {
        for tp in [1, 2, 4] {
            assert_nvfp4_head_packs_for_tp(format, tp);
        }
    }
}

#[test]
fn auto_pack_replicates_nvfp4_lm_head_when_vocab_not_divisible_by_tp() {
    for format in HeadFormat::ALL {
        let tmp = TempDirGuard::new(&format!("{}_replicated", format.name()));
        let model_dir = tmp.0.join("model");
        let out_dir = tmp.0.join("packed");
        let reference = write_dense_model_with_nvfp4_head(&model_dir, 10, format);
        pack_hf_safetensors_to_onecw(&model_dir, &out_dir, 4, 1, false, true).unwrap();

        for rank in 0..4 {
            let f = OnecwFile::open(&out_dir.join(format!("rank{rank}.1cw"))).unwrap();
            let meta = f.tensor("lm_head.weight").unwrap();
            assert_eq!(meta.dtype, "fp16");
            assert_eq!(meta.shape, vec![10, HIDDEN as i64]);
            assert_eq!(meta.nbytes, reference.len() as u64);
            assert_ne!(f.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
            let bytes = f.read_tensor_bytes("lm_head.weight").unwrap();
            if rank == 0 {
                assert_eq!(bytes.unwrap(), reference, "{}", format.name());
            } else {
                // Non-zero ranks omit replicated payload bytes but keep the logical FP16 manifest.
                assert!(bytes.is_none(), "{} rank={rank}", format.name());
            }
        }
    }
}
