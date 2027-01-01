// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use crate::gguf_dequant::f16_to_f32;

use super::*;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("onecat_lora_{tag}_{}_{n}", std::process::id()));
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

fn write_st(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&hdr_bytes).unwrap();
    f.write_all(&payload).unwrap();
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn fp16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect()
}

fn lora_matvec(
    x: &[f32],
    a_fp16: &[u16],
    b_fp16: &[u16],
    r: usize,
    in_f: usize,
    out_f: usize,
    scale: f32,
) -> Vec<f32> {
    let mut mid = vec![0.0f32; r];
    for ri in 0..r {
        let mut acc = 0.0f32;
        for k in 0..in_f {
            acc += x[k] * f16_to_f32(a_fp16[ri * in_f + k]);
        }
        mid[ri] = acc;
    }
    let mut out = vec![0.0f32; out_f];
    for o in 0..out_f {
        let mut acc = 0.0f32;
        for ri in 0..r {
            acc += f16_to_f32(b_fp16[o * r + ri]) * mid[ri];
        }
        out[o] = scale * acc;
    }
    out
}

#[test]
fn key_parser_handles_hf_peft_wrappers_and_ignores_vision_or_mtp() {
    assert_eq!(
        parse_peft_tensor_key("base_model.model.model.layers.4.self_attn.q_proj.lora_A.weight"),
        Some((4, PeftLoraTarget::QProj, LoraMatrixKind::A))
    );
    assert_eq!(
        parse_peft_tensor_key(
            "base_model.model.model.language_model.layers.12.mlp.down_proj.lora_B.default.weight"
        ),
        Some((12, PeftLoraTarget::DownProj, LoraMatrixKind::B))
    );
    assert_eq!(
        parse_peft_tensor_key("model.layers.0.mlp.gate_proj.lora_A.weight"),
        Some((0, PeftLoraTarget::GateProj, LoraMatrixKind::A))
    );
    assert_eq!(
        parse_peft_tensor_key("base_model.model.visual.blocks.0.attn.q_proj.lora_A.weight"),
        None
    );
    assert_eq!(
        parse_peft_tensor_key("base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight"),
        None
    );
}

#[test]
fn the_gate_of_the_attention_is_not_the_gate_of_the_mlp() {
    assert_eq!(
        parse_peft_tensor_key("model.layers.2.self_attn.gate_proj.lora_B.weight"),
        Some((2, PeftLoraTarget::AttnGateProj, LoraMatrixKind::B))
    );
    assert_eq!(
        parse_peft_tensor_key("model.layers.2.mlp.gate_proj.lora_B.weight"),
        Some((2, PeftLoraTarget::GateProj, LoraMatrixKind::B))
    );
    assert_eq!(
        parse_peft_tensor_key("model.layers.2.mlp.q_proj.lora_B.weight"),
        None
    );
}

/// Two KV heads on four ranks: ranks 0 and 1 hold the first whole, 2 and 3 the second. Queries are
/// split in four all the same.
#[test]
fn ranks_share_kv_heads_when_there_are_fewer_heads_than_ranks() {
    let tmp = TempDirGuard::new("kv_heads");
    let cfg = serde_json::json!({"peft_type": "LORA", "r": 1, "lora_alpha": 1.0, "bias": "none"});
    fs::write(
        tmp.0.join("adapter_config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let row: Vec<f32> = vec![1.0, 2.0];
    let b: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let (a_bytes, b_bytes) = (f32_bytes(&row), f32_bytes(&b));
    let key = |m: &str, x: &str| format!("model.layers.0.self_attn.{m}.lora_{x}.weight");
    let names: Vec<(String, String)> = ["q_proj", "k_proj", "v_proj"]
        .iter()
        .map(|m| (key(m, "A"), key(m, "B")))
        .collect();
    let mut tensors: Vec<(&str, &str, &[usize], &[u8])> = Vec::new();
    for (a, b) in &names {
        tensors.push((a, "F32", &[1, 2], &a_bytes));
        tensors.push((b, "F32", &[8, 1], &b_bytes));
    }
    write_st(&tmp.0.join("adapter_model.safetensors"), &tensors);
    let bits = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| f32_to_f16(x)).collect() };
    for rank in 0..4 {
        let got = load_peft_lora_dir_for_kv_heads(&tmp.0, rank, 4, Some(2)).unwrap();
        for m in &got.modules {
            let want = match m.target {
                PeftLoraTarget::QProj => &b[2 * rank..2 * rank + 2],
                _ => &b[4 * (rank / 2)..4 * (rank / 2) + 4],
            };
            assert_eq!(m.lora_b_fp16, bits(want), "rank {rank} {:?}", m.target);
            assert_eq!(m.out_features, want.len());
        }
        // As many heads as ranks or more: split like the queries.
        let split = load_peft_lora_dir_for_kv_heads(&tmp.0, rank, 4, Some(4)).unwrap();
        assert!(split.modules.iter().all(|m| m.out_features == 2));
    }
}

#[test]
fn load_peft_dir_converts_dtypes_rslora_and_tp2_sharding_is_mathematically_exact() {
    let tmp = TempDirGuard::new("tp2");
    let cfg = serde_json::json!({
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8.0,
        "use_rslora": true,
        "target_modules": ["q_proj", "o_proj", "gate_proj"]
    });
    fs::write(
        tmp.0.join("adapter_config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    // q_proj (col-parallel): in=4, out=6, r=4 (F32 A, BF16 B)
    let q_a: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let q_b: Vec<f32> = (0..24).map(|i| ((i as f32) - 10.0) * 0.5).collect();
    // o_proj (row-parallel): in=6, out=4, r=4 (F16 A, F32 B)
    let o_a: Vec<f32> = (0..24).map(|i| ((i as f32) - 8.0) * 0.25).collect();
    let o_b: Vec<f32> = (0..16).map(|i| (i as f32 + 2.0) * 0.125).collect();

    write_st(
        &tmp.0.join("adapter_model.safetensors"),
        &[
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                "F32",
                &[4, 4],
                &f32_bytes(&q_a),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                "BF16",
                &[6, 4],
                &bf16_bytes(&q_b),
            ),
            (
                "model.layers.0.self_attn.o_proj.lora_A.default.weight",
                "F16",
                &[4, 6],
                &fp16_bytes(&o_a),
            ),
            (
                "model.layers.0.self_attn.o_proj.lora_B.default.weight",
                "F32",
                &[4, 4],
                &f32_bytes(&o_b),
            ),
        ],
    );

    let tp1 = load_peft_lora_dir(&tmp.0, 0, 1).unwrap();
    assert_eq!(tp1.config.rank, 4);
    assert!(tp1.config.use_rslora);
    // use_rslora: 8.0 / sqrt(4.0) == 4.0
    assert!((tp1.config.scale - 4.0).abs() < 1e-6);
    assert_eq!(tp1.modules.len(), 2);

    let r0 = load_peft_lora_dir(&tmp.0, 0, 2).unwrap();
    let r1 = load_peft_lora_dir(&tmp.0, 1, 2).unwrap();

    // 1. Verify col-parallel q_proj: concat(y_rank0, y_rank1) == y_tp1!
    let x_q = [1.0f32, -0.5, 0.25, 2.0];
    let q1 = &tp1.modules[0];
    let q_r0 = &r0.modules[0];
    let q_r1 = &r1.modules[0];
    assert_eq!(q_r0.in_features, 4);
    assert_eq!(q_r0.out_features, 3);
    let y_q_full = lora_matvec(
        &x_q,
        &q1.lora_a_fp16,
        &q1.lora_b_fp16,
        4,
        4,
        6,
        tp1.config.scale,
    );
    let mut y_q_tp2 = lora_matvec(
        &x_q,
        &q_r0.lora_a_fp16,
        &q_r0.lora_b_fp16,
        4,
        4,
        3,
        r0.config.scale,
    );
    y_q_tp2.extend(lora_matvec(
        &x_q,
        &q_r1.lora_a_fp16,
        &q_r1.lora_b_fp16,
        4,
        4,
        3,
        r1.config.scale,
    ));
    for (a, b) in y_q_full.iter().zip(y_q_tp2.iter()) {
        assert!((a - b).abs() < 1e-4, "col-parallel mismatch: {a} vs {b}");
    }

    // 2. Verify row-parallel o_proj: sum_r ((x_r @ A_r^T) @ B^T) == (x @ A^T) @ B^T!
    let x_o = [0.5f32, -1.0, 1.5, -0.25, 0.75, 2.0];
    let o1 = &tp1.modules[1];
    let o_r0 = &r0.modules[1];
    let o_r1 = &r1.modules[1];
    assert_eq!(o_r0.in_features, 3);
    assert_eq!(o_r0.out_features, 4);
    let y_o_full = lora_matvec(
        &x_o,
        &o1.lora_a_fp16,
        &o1.lora_b_fp16,
        4,
        6,
        4,
        tp1.config.scale,
    );
    let y_o_r0 = lora_matvec(
        &x_o[0..3],
        &o_r0.lora_a_fp16,
        &o_r0.lora_b_fp16,
        4,
        3,
        4,
        r0.config.scale,
    );
    let y_o_r1 = lora_matvec(
        &x_o[3..6],
        &o_r1.lora_a_fp16,
        &o_r1.lora_b_fp16,
        4,
        3,
        4,
        r1.config.scale,
    );
    for i in 0..4 {
        let sum_tp2 = y_o_r0[i] + y_o_r1[i];
        assert!(
            (y_o_full[i] - sum_tp2).abs() < 1e-4,
            "row-parallel mismatch at {i}: {} vs {sum_tp2}",
            y_o_full[i]
        );
    }
}

#[test]
fn sharded_adapter_index_and_invalid_config_rejection() {
    let tmp = TempDirGuard::new("sharded");
    let cfg = serde_json::json!({
        "r": 2,
        "lora_alpha": 16.0,
        "target_modules": "all-linear"
    });
    fs::write(
        tmp.0.join("adapter_config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let a = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let b = f32_bytes(&[0.5, -0.5, 1.0, -1.0, 0.25, 0.75, -0.25, 0.5]);
    write_st(
        &tmp.0.join("adapter_model-00001-of-00002.safetensors"),
        &[("layers.2.mlp.up_proj.lora_A.weight", "F32", &[2, 4], &a)],
    );
    write_st(
        &tmp.0.join("adapter_model-00002-of-00002.safetensors"),
        &[("layers.2.mlp.up_proj.lora_B.weight", "F32", &[4, 2], &b)],
    );
    let idx = serde_json::json!({
        "weight_map": {
            "layers.2.mlp.up_proj.lora_A.weight": "adapter_model-00001-of-00002.safetensors",
            "layers.2.mlp.up_proj.lora_B.weight": "adapter_model-00002-of-00002.safetensors"
        }
    });
    fs::write(
        tmp.0.join("adapter_model.safetensors.index.json"),
        serde_json::to_vec(&idx).unwrap(),
    )
    .unwrap();

    let loaded = load_peft_lora_dir(&tmp.0, 0, 1).unwrap();
    assert!((loaded.config.scale - 8.0).abs() < 1e-6);
    assert_eq!(loaded.modules.len(), 1);
    assert_eq!(loaded.modules[0].layer_idx, 2);
    assert_eq!(loaded.modules[0].target, PeftLoraTarget::UpProj);

    // Invalid configs must fail closed.
    assert!(parse_peft_adapter_config(r#"{"r":0,"lora_alpha":16}"#).is_err());
    assert!(parse_peft_adapter_config(r#"{"r":257,"lora_alpha":16}"#).is_err());
    assert!(parse_peft_adapter_config(r#"{"r":8,"lora_alpha":16,"peft_type":"IA3"}"#).is_err());
    assert!(parse_peft_adapter_config(r#"{"r":8,"lora_alpha":16,"fan_in_fan_out":true}"#).is_err());
    assert!(load_peft_lora_dir(&tmp.0, 2, 2).is_err());
    assert!(load_peft_lora_dir(&tmp.0, 0, 3).is_err()); // out=4 not divisible by tp=3
}

#[test]
fn reject_unsupported_peft_modifiers() {
    for field in [
        r#""use_dora":true"#,
        r#""bias":"all""#,
        r#""lora_bias":true"#,
        r#""rank_pattern":{"q_proj":8}"#,
        r#""alpha_pattern":{"o_proj":3.0}"#,
    ] {
        let json = format!(r#"{{"r":4,"lora_alpha":4,{field}}}"#);
        assert!(parse_peft_adapter_config(&json).is_err(), "{field}");
    }
    assert!(
        parse_peft_adapter_config(
            r#"{"r":4,"lora_alpha":4,"rank_pattern":{},"alpha_pattern":{},"bias":"none"}"#
        )
        .is_ok()
    );
}
