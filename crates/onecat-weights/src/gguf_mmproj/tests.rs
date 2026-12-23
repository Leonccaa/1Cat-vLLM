// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.1 — Unit tests for the llama.cpp mmproj -> `visual.*` view and its GGUF packing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use super::*;
use crate::auto_pack::HfPackOptions;
use crate::cache::pack_tag;
use crate::format::align_up;
use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::gguf_pack::{GgufPackSidecars, pack_gguf_to_onecw_with_sidecars};
use crate::onecw_writer::OnecwFile;

// Tiny tower: hidden 144 (2 heads of 72), ffn 64, 2 blocks, patch 2, image 4 (2x2 positions),
// merge 2 (merged 576), projecting into a 64-wide text model.
const H: usize = 144;
const F: usize = 64;
const L: usize = 2;
const P: usize = 2;
const M: usize = H * 4;
const D: usize = 64;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_mmproj_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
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

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn kv_str(s: &str) -> (u32, Vec<u8>) {
    let mut v = Vec::new();
    push_str(&mut v, s);
    (8, v)
}

fn kv_u32(x: u32) -> (u32, Vec<u8>) {
    (4, x.to_le_bytes().to_vec())
}

fn kv_f32(x: f32) -> (u32, Vec<u8>) {
    (6, x.to_le_bytes().to_vec())
}

fn kv_bool(x: bool) -> (u32, Vec<u8>) {
    (7, vec![u8::from(x)])
}

/// GGUF array: element type, count, then elements (each already encoded).
fn kv_arr(elem_ty: u32, elems: &[Vec<u8>]) -> (u32, Vec<u8>) {
    let mut v = elem_ty.to_le_bytes().to_vec();
    v.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    for e in elems {
        v.extend_from_slice(e);
    }
    (9, v)
}

fn kv_strs(items: &[&str]) -> (u32, Vec<u8>) {
    let elems: Vec<Vec<u8>> = items
        .iter()
        .map(|s| {
            let mut v = Vec::new();
            push_str(&mut v, s);
            v
        })
        .collect();
    kv_arr(8, &elems)
}

struct Tensor {
    name: String,
    shape: Vec<usize>,
    ggml_type: u32,
    bytes: Vec<u8>,
}

fn write_gguf(path: &Path, kvs: &[(String, (u32, Vec<u8>))], tensors: &[Tensor]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, (ty, val)) in kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(val);
    }
    let mut blob = Vec::new();
    for t in tensors {
        let off = align_up(blob.len() as u64, 32);
        blob.resize(off as usize, 0);
        blob.extend_from_slice(&t.bytes);
        push_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for &d in t.shape.iter().rev() {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&t.ggml_type.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    hdr.resize(align_up(hdr.len() as u64, 32) as usize, 0);
    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&blob).unwrap();
}

fn f16_tensor(name: &str, shape: &[usize], val: impl Fn(usize) -> f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor {
        name: name.into(),
        shape: shape.to_vec(),
        ggml_type: 1,
        bytes: (0..n)
            .flat_map(|i| f32_to_f16(val(i)).to_le_bytes())
            .collect(),
    }
}

fn f32_tensor(name: &str, shape: &[usize], val: impl Fn(usize) -> f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor {
        name: name.into(),
        shape: shape.to_vec(),
        ggml_type: 0,
        bytes: (0..n).flat_map(|i| val(i).to_le_bytes()).collect(),
    }
}

/// Q8_0 rows: one 0.5 scale per 32-wide block, quants `(i % 7) - 3`.
fn q8_tensor(name: &str, rows: usize, cols: usize) -> Tensor {
    let mut bytes = Vec::new();
    for r in 0..rows {
        for b in 0..cols / 32 {
            bytes.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
            for j in 0..32 {
                bytes.push((((r * cols + b * 32 + j) % 7) as i8 - 3) as u8);
            }
        }
    }
    Tensor {
        name: name.into(),
        shape: vec![rows, cols],
        ggml_type: 8,
        bytes,
    }
}

fn mmproj_kvs() -> Vec<(String, (u32, Vec<u8>))> {
    let half = || kv_f32(0.5).1;
    vec![
        ("general.architecture".into(), kv_str("clip")),
        ("general.alignment".into(), kv_u32(32)),
        ("clip.has_vision_encoder".into(), kv_bool(true)),
        ("clip.projector_type".into(), kv_str("qwen3vl_merger")),
        ("clip.use_gelu".into(), kv_bool(true)),
        ("clip.vision.embedding_length".into(), kv_u32(H as u32)),
        ("clip.vision.feed_forward_length".into(), kv_u32(F as u32)),
        ("clip.vision.block_count".into(), kv_u32(L as u32)),
        ("clip.vision.attention.head_count".into(), kv_u32(2)),
        ("clip.vision.patch_size".into(), kv_u32(P as u32)),
        ("clip.vision.image_size".into(), kv_u32(4)),
        ("clip.vision.spatial_merge_size".into(), kv_u32(2)),
        ("clip.vision.projection_dim".into(), kv_u32(D as u32)),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            kv_f32(1e-6),
        ),
        (
            "clip.vision.image_mean".into(),
            kv_arr(6, &[half(), half(), half()]),
        ),
        (
            "clip.vision.image_std".into(),
            kv_arr(6, &[half(), half(), half()]),
        ),
        (
            "clip.vision.is_deepstack_layers".into(),
            kv_arr(7, &[vec![0], vec![0]]),
        ),
    ]
}

/// Patch halves hold `k` (t=0) and `-k-1` (t=1) at flat index `k`, so restacking is checkable.
fn mmproj_tensors(q8_fc1: bool) -> Vec<Tensor> {
    let w = |i: usize| ((i % 7) as f32 - 3.0) * 0.125;
    let mut t = vec![
        f16_tensor("v.patch_embd.weight", &[H, 3, P, P], |k| k as f32),
        f16_tensor("v.patch_embd.weight.1", &[H, 3, P, P], |k| {
            -(k as f32) - 1.0
        }),
        f32_tensor("v.patch_embd.bias", &[H], w),
        f32_tensor("v.position_embd.weight", &[4, H], w),
        f32_tensor("v.post_ln.weight", &[H], |_| 1.0),
        f32_tensor("v.post_ln.bias", &[H], |_| 0.0),
        f32_tensor("mm.0.bias", &[M], w),
        f16_tensor("mm.2.weight", &[D, M], w),
        f32_tensor("mm.2.bias", &[D], w),
    ];
    t.push(if q8_fc1 {
        q8_tensor("mm.0.weight", M, M)
    } else {
        f16_tensor("mm.0.weight", &[M, M], w)
    });
    for i in 0..L {
        let b = format!("v.blk.{i}");
        t.extend([
            f16_tensor(&format!("{b}.attn_qkv.weight"), &[3 * H, H], w),
            f32_tensor(&format!("{b}.attn_qkv.bias"), &[3 * H], w),
            f16_tensor(&format!("{b}.attn_out.weight"), &[H, H], w),
            f32_tensor(&format!("{b}.attn_out.bias"), &[H], w),
            f16_tensor(&format!("{b}.ffn_up.weight"), &[F, H], w),
            f32_tensor(&format!("{b}.ffn_up.bias"), &[F], w),
            f16_tensor(&format!("{b}.ffn_down.weight"), &[H, F], w),
            f32_tensor(&format!("{b}.ffn_down.bias"), &[H], w),
            f32_tensor(&format!("{b}.ln1.weight"), &[H], |_| 1.0),
            f32_tensor(&format!("{b}.ln1.bias"), &[H], |_| 0.0),
            f32_tensor(&format!("{b}.ln2.weight"), &[H], |_| 1.0),
            f32_tensor(&format!("{b}.ln2.bias"), &[H], |_| 0.0),
        ]);
    }
    t
}

fn write_mmproj(dir: &Path, kvs: &[(String, (u32, Vec<u8>))], tensors: &[Tensor]) -> PathBuf {
    let path = dir.join("mmproj-F16.gguf");
    write_gguf(&path, kvs, tensors);
    path
}

fn set_kv(kvs: &mut Vec<(String, (u32, Vec<u8>))>, key: &str, val: (u32, Vec<u8>)) {
    kvs.retain(|(k, _)| k != key);
    kvs.push((key.into(), val));
}

/// One-layer full-attention `qwen35` text GGUF (hidden 64) whose vocabulary holds the
/// Qwen-VL span tokens at ids 3..=6.
fn write_text_gguf(dir: &Path, with_vision_tokens: bool) -> PathBuf {
    let path = dir.join("tiny-qwen35.gguf");
    let toks: Vec<&str> = if with_vision_tokens {
        vec![
            "a",
            "b",
            "</s>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "h",
        ]
    } else {
        vec!["a", "b", "</s>", "d", "e", "f", "g", "h"]
    };
    let kvs: Vec<(String, (u32, Vec<u8>))> = vec![
        ("general.architecture".into(), kv_str("qwen35")),
        ("general.alignment".into(), kv_u32(32)),
        ("qwen35.embedding_length".into(), kv_u32(64)),
        ("qwen35.block_count".into(), kv_u32(1)),
        ("qwen35.attention.head_count".into(), kv_u32(4)),
        ("qwen35.attention.head_count_kv".into(), kv_u32(2)),
        ("qwen35.attention.key_length".into(), kv_u32(16)),
        ("qwen35.feed_forward_length".into(), kv_u32(64)),
        ("qwen35.rope.freq_base".into(), kv_f32(10_000_000.0)),
        ("qwen35.rope.dimension_count".into(), kv_u32(8)),
        (
            "qwen35.rope.dimension_sections".into(),
            kv_arr(5, &[2i32, 1, 1, 0].map(|x| x.to_le_bytes().to_vec())),
        ),
        (
            "qwen35.attention.layer_norm_rms_epsilon".into(),
            kv_f32(1e-6),
        ),
        ("tokenizer.ggml.eos_token_id".into(), kv_u32(2)),
        ("tokenizer.ggml.tokens".into(), kv_strs(&toks)),
    ];
    let w = |i: usize| ((i % 5) as f32 - 2.0) * 0.25;
    let tensors = vec![
        f16_tensor("token_embd.weight", &[8, 64], w),
        f16_tensor("output.weight", &[8, 64], w),
        f32_tensor("output_norm.weight", &[64], |_| 1.0),
        f32_tensor("blk.0.attn_norm.weight", &[64], |_| 1.0),
        f32_tensor("blk.0.post_attention_norm.weight", &[64], |_| 1.0),
        f16_tensor("blk.0.attn_q.weight", &[64, 64], w),
        f16_tensor("blk.0.attn_k.weight", &[32, 64], w),
        f16_tensor("blk.0.attn_v.weight", &[32, 64], w),
        f16_tensor("blk.0.attn_output.weight", &[64, 64], w),
        f16_tensor("blk.0.ffn_gate.weight", &[64, 64], w),
        f16_tensor("blk.0.ffn_up.weight", &[64, 64], w),
        f16_tensor("blk.0.ffn_down.weight", &[64, 64], w),
    ];
    write_gguf(&path, &kvs, &tensors);
    path
}

fn f16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

#[test]
fn hf_vision_name_inverts_llama_cpp_qwen3vl_names() {
    let cases = [
        ("v.blk.0.attn_qkv.weight", "visual.blocks.0.attn.qkv.weight"),
        ("v.blk.26.attn_out.bias", "visual.blocks.26.attn.proj.bias"),
        (
            "v.blk.3.ffn_up.weight",
            "visual.blocks.3.mlp.linear_fc1.weight",
        ),
        (
            "v.blk.3.ffn_down.bias",
            "visual.blocks.3.mlp.linear_fc2.bias",
        ),
        ("v.blk.1.ln1.weight", "visual.blocks.1.norm1.weight"),
        ("v.blk.1.ln2.bias", "visual.blocks.1.norm2.bias"),
        ("v.patch_embd.weight", "visual.patch_embed.proj.weight"),
        ("v.patch_embd.bias", "visual.patch_embed.proj.bias"),
        ("v.position_embd.weight", "visual.pos_embed.weight"),
        ("v.post_ln.weight", "visual.merger.norm.weight"),
        ("mm.0.weight", "visual.merger.linear_fc1.weight"),
        ("mm.2.bias", "visual.merger.linear_fc2.bias"),
    ];
    for (g, hf) in cases {
        assert_eq!(hf_vision_name(g).as_deref(), Some(hf), "{g}");
    }
    for g in [
        "v.blk.0.attn_q.weight",
        "v.blk.x.ln1.weight",
        "v.position_embd.bias",
        "v.deepstack.8.fc1.weight",
        "mm.1.weight",
        "v.patch_embd.weight.1",
        "token_embd.weight",
    ] {
        assert_eq!(hf_vision_name(g), None, "{g}");
    }
}

#[test]
fn restack_temporal_interleaves_planes_and_rejects_bad_sizes() {
    let (a, b) = ([1u8, 2, 3, 4], [5u8, 6, 7, 8]);
    let mut out = [0u8; 8];
    restack_temporal(&a, &b, 2, &mut out).unwrap();
    assert_eq!(out, [1, 2, 5, 6, 3, 4, 7, 8]);
    assert!(restack_temporal(&a, &b[..2], 2, &mut out).is_err());
    assert!(restack_temporal(&a, &b, 3, &mut out).is_err());
    assert!(restack_temporal(&a, &b, 2, &mut out[..6]).is_err());
}

#[test]
fn mmproj_view_exposes_tower_names_shapes_and_restacked_patch_embed() {
    let tmp = TempDirGuard::new("view");
    let path = write_mmproj(&tmp.0, &mmproj_kvs(), &mmproj_tensors(false));
    let src = MmprojSource::open(&path).unwrap();
    let spec = src.spec();
    assert_eq!(
        (spec.hidden_size, spec.num_heads, spec.num_layers),
        (H, 2, L)
    );
    assert_eq!((spec.num_position_embeddings, spec.merged_dim()), (4, M));
    assert_eq!(src.tensor_names().len(), 9 + 12 * L);
    assert!(src.tensor_names().iter().all(|n| n.starts_with("visual.")));

    let pe = src.meta("visual.patch_embed.proj.weight").unwrap();
    assert_eq!(pe.shape, vec![H, 3, 2, P, P]);
    assert_eq!(
        (pe.dtype, pe.byte_len),
        (SourceDtype::F16, H * 3 * 2 * P * P * 2)
    );
    let vals = f16_values(
        &src.read_tensor_vec("visual.patch_embed.proj.weight")
            .unwrap(),
    );
    for o in [0, 7, H - 1] {
        for c in 0..3 {
            for hw in 0..P * P {
                let k = ((o * 3 + c) * P * P + hw) as f32;
                let base = ((o * 3 + c) * 2) * P * P + hw;
                assert_eq!(vals[base], k, "t=0 o={o} c={c} hw={hw}");
                assert_eq!(vals[base + P * P], -k - 1.0, "t=1 o={o} c={c} hw={hw}");
            }
        }
    }
    let bias = src.meta("visual.blocks.1.attn.qkv.bias").unwrap();
    assert_eq!(
        (bias.dtype, bias.shape.clone()),
        (SourceDtype::F32, vec![3 * H])
    );
    assert_eq!(
        src.meta("visual.merger.linear_fc2.weight").unwrap().shape,
        vec![D, M]
    );
    assert_eq!(
        src.meta("visual.pos_embed.weight").unwrap().shape,
        vec![4, H]
    );
    assert!(
        src.read_row_slice("visual.blocks.0.attn.qkv.weight", 0, 2)
            .is_ok()
    );
    assert!(
        src.read_row_slice("visual.patch_embed.proj.weight", 0, 1)
            .is_err()
    );

    let entries = crate::pack_vision::collect_vision_tensors(&src).unwrap();
    let pe_entry = entries
        .iter()
        .find(|e| e.canon_name == "visual.patch_embed.proj.weight")
        .unwrap();
    assert_eq!(pe_entry.shape, vec![H as i64, (3 * 2 * P * P) as i64]);
}

#[test]
fn mmproj_block_quantized_tensors_are_dequantized_to_f16() {
    let tmp = TempDirGuard::new("q8");
    let path = write_mmproj(&tmp.0, &mmproj_kvs(), &mmproj_tensors(true));
    let src = MmprojSource::open(&path).unwrap();
    let meta = src.meta("visual.merger.linear_fc1.weight").unwrap();
    assert_eq!((meta.dtype, meta.byte_len), (SourceDtype::F16, M * M * 2));
    let vals = f16_values(
        &src.read_tensor_vec("visual.merger.linear_fc1.weight")
            .unwrap(),
    );
    for i in [0usize, 1, 31, 32, 1000, M * M - 1] {
        assert_eq!(vals[i], ((i % 7) as f32 - 3.0) * 0.5, "elem {i}");
    }
    assert!(
        src.read_col_slice("visual.merger.linear_fc1.weight", 0, 32)
            .is_err()
    );
}

#[test]
fn mmproj_rejects_layouts_the_tower_cannot_run() {
    let tmp = TempDirGuard::new("reject");
    let expect_err = |kvs: &[(String, (u32, Vec<u8>))], tensors: &[Tensor], needle: &str| {
        let path = write_mmproj(&tmp.0, kvs, tensors);
        let err = match MmprojSource::open(&path) {
            Ok(_) => panic!("expected an error containing '{needle}'"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains(needle), "'{err}' lacks '{needle}'");
    };
    let mut kvs = mmproj_kvs();
    set_kv(&mut kvs, "clip.projector_type", kv_str("qwen2.5vl_merger"));
    expect_err(&kvs, &mmproj_tensors(false), "not supported");

    let mut kvs = mmproj_kvs();
    set_kv(&mut kvs, "general.architecture", kv_str("qwen35"));
    expect_err(&kvs, &mmproj_tensors(false), "expected 'clip'");

    let mut kvs = mmproj_kvs();
    set_kv(
        &mut kvs,
        "clip.vision.is_deepstack_layers",
        kv_arr(7, &[vec![1], vec![0]]),
    );
    expect_err(&kvs, &mmproj_tensors(false), "DeepStack");

    let mut kvs = mmproj_kvs();
    set_kv(
        &mut kvs,
        "clip.vision.attention.layer_norm_epsilon",
        kv_f32(1e-5),
    );
    expect_err(&kvs, &mmproj_tensors(false), "epsilon");

    let mut kvs = mmproj_kvs();
    set_kv(
        &mut kvs,
        "clip.vision.image_mean",
        kv_arr(6, &[kv_f32(0.48).1, kv_f32(0.45).1, kv_f32(0.4).1]),
    );
    expect_err(&kvs, &mmproj_tensors(false), "image_mean");

    let mut kvs = mmproj_kvs();
    set_kv(&mut kvs, "clip.vision.attention.head_count", kv_u32(4));
    expect_err(&kvs, &mmproj_tensors(false), "head layout");

    let mut extra = mmproj_tensors(false);
    extra.push(f32_tensor("v.deepstack.0.norm.weight", &[H], |_| 1.0));
    expect_err(&mmproj_kvs(), &extra, "no Qwen-VL tower counterpart");

    let mut missing = mmproj_tensors(false);
    missing.retain(|t| t.name != "v.blk.1.ln2.bias");
    expect_err(&mmproj_kvs(), &missing, "needs");

    let mut no_t1 = mmproj_tensors(false);
    no_t1.retain(|t| t.name != "v.patch_embd.weight.1");
    expect_err(&mmproj_kvs(), &no_t1, "v.patch_embd.weight.1");

    let mut bad_shape = mmproj_tensors(false);
    bad_shape.retain(|t| t.name != "v.blk.0.ffn_up.weight");
    bad_shape.push(f16_tensor("v.blk.0.ffn_up.weight", &[F + 32, H], |_| 0.0));
    expect_err(&mmproj_kvs(), &bad_shape, "expected [64, 144]");
}

#[test]
fn gguf_pack_with_mmproj_embeds_visual_tensors_and_vision_config() {
    let tmp = TempDirGuard::new("pack");
    let text = write_text_gguf(&tmp.0, true);
    let mmproj = write_mmproj(&tmp.0, &mmproj_kvs(), &mmproj_tensors(false));
    let out = tmp.0.join("packed");
    let sidecars = GgufPackSidecars {
        dflash2_dir: None,
        mmproj: Some(&mmproj),
    };
    pack_gguf_to_onecw_with_sidecars(&text, &out, 2, 1, true, sidecars).unwrap();

    let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out.join("rank1.1cw")).unwrap();
    let pe = f0.tensor("visual.patch_embed.proj.weight").unwrap();
    assert_eq!(pe.shape, vec![H as i64, (3 * 2 * P * P) as i64]);
    assert!(pe.replicated && pe.dtype == "fp16");
    let row0 = f16_values(
        &f0.read_tensor_bytes("visual.patch_embed.proj.weight")
            .unwrap()
            .unwrap(),
    );
    assert_eq!(
        row0[..12].to_vec(),
        vec![
            0.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0, -4.0, 4.0, 5.0, 6.0, 7.0
        ]
    );
    assert_eq!(
        f1.read_tensor_bytes("visual.patch_embed.proj.weight")
            .unwrap(),
        None
    );
    for i in 0..L {
        assert!(f0.has_tensor(&format!("visual.blocks.{i}.mlp.linear_fc2.weight")));
        assert!(f1.has_tensor(&format!("visual.blocks.{i}.attn.qkv.weight")));
    }
    assert_eq!(
        f0.tensor("visual.merger.linear_fc2.weight").unwrap().shape,
        vec![D as i64, M as i64]
    );

    let cfg: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
    let vc = &cfg["vision_config"];
    assert_eq!(vc["model_type"], "qwen3_5");
    assert_eq!(
        (vc["depth"].as_u64(), vc["out_hidden_size"].as_u64()),
        (Some(2), Some(64))
    );
    assert_eq!(vc["spatial_merge_size"], 2);
    assert_eq!(vc["temporal_patch_size"], 2);
    assert_eq!(vc["num_position_embeddings"], 4);
    assert_eq!(
        (
            cfg["vision_start_token_id"].as_u64(),
            cfg["vision_end_token_id"].as_u64(),
            cfg["image_token_id"].as_u64(),
            cfg["video_token_id"].as_u64(),
        ),
        (Some(3), Some(4), Some(5), Some(6))
    );
    let rp = &cfg["rope_parameters"];
    assert_eq!(rp["mrope_section"], serde_json::json!([2, 1, 1]));
    assert_eq!(rp["mrope_interleaved"], true);
    assert_eq!(rp["rope_theta"], cfg["rope_theta"]);
    assert_eq!(rp["partial_rotary_factor"], cfg["partial_rotary_factor"]);

    let meta: Value =
        serde_json::from_slice(&fs::read(out.join("pack_meta.json")).unwrap()).unwrap();
    assert_eq!(meta["has_vision"], true);
    assert!(
        meta["mmproj"]
            .as_str()
            .unwrap()
            .ends_with("mmproj-F16.gguf")
    );
}

#[test]
fn gguf_pack_without_mmproj_keeps_text_only_config() {
    let tmp = TempDirGuard::new("textonly");
    let text = write_text_gguf(&tmp.0, true);
    let out = tmp.0.join("packed");
    pack_gguf_to_onecw_with_sidecars(&text, &out, 2, 1, true, GgufPackSidecars::default()).unwrap();
    let cfg: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
    for key in ["vision_config", "rope_parameters", "image_token_id"] {
        assert!(cfg.get(key).is_none(), "{key} must stay absent");
    }
    let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    assert!(!f0.has_tensor("visual.patch_embed.proj.weight"));
    let meta: Value =
        serde_json::from_slice(&fs::read(out.join("pack_meta.json")).unwrap()).unwrap();
    assert_eq!(meta["has_vision"], false);
}

#[test]
fn mmproj_is_checked_against_the_text_backbone() {
    let tmp = TempDirGuard::new("compat");
    let text = write_text_gguf(&tmp.0, true);
    let mut kvs = mmproj_kvs();
    set_kv(&mut kvs, "clip.vision.projection_dim", kv_u32(128));
    let mut tensors = mmproj_tensors(false);
    tensors.retain(|t| !t.name.starts_with("mm.2."));
    tensors.push(f16_tensor("mm.2.weight", &[128, M], |_| 0.0));
    tensors.push(f32_tensor("mm.2.bias", &[128], |_| 0.0));
    let wrong = write_mmproj(&tmp.0, &kvs, &tensors);
    let sidecars = GgufPackSidecars {
        dflash2_dir: None,
        mmproj: Some(&wrong),
    };
    let err = pack_gguf_to_onecw_with_sidecars(&text, &tmp.0.join("p"), 2, 1, true, sidecars)
        .err()
        .map(|e| format!("{e:#}"))
        .unwrap();
    assert!(
        err.contains("projection_dim 128 != text hidden_size 64"),
        "{err}"
    );
    assert!(
        MmprojVisionSpec::from_metadata(GgufSource::open(&wrong).unwrap().metadata())
            .unwrap()
            .ensure_text_compatible("llama", 128)
            .is_err()
    );
}

#[test]
fn validate_mmproj_for_model_rejects_misuse() {
    let tmp = TempDirGuard::new("validate");
    let text = write_text_gguf(&tmp.0, true);
    let mmproj = write_mmproj(&tmp.0, &mmproj_kvs(), &mmproj_tensors(false));
    let spec = validate_mmproj_for_model(&text, None, &mmproj).unwrap();
    assert_eq!(spec.projection_dim, 64);

    let err = |r: Result<MmprojVisionSpec>| format!("{:#}", r.err().unwrap());
    let e = err(validate_mmproj_for_model(
        &text,
        None,
        &tmp.0.join("nope.gguf"),
    ));
    assert!(e.contains("is not a file"), "{e}");
    let e = err(validate_mmproj_for_model(&text, Some(&tmp.0), &mmproj));
    assert!(e.contains("pre-packed .1cw"), "{e}");

    let no_tokens_dir = tmp.0.join("novis");
    fs::create_dir_all(&no_tokens_dir).unwrap();
    let plain = write_text_gguf(&no_tokens_dir, false);
    let e = err(validate_mmproj_for_model(&plain, None, &mmproj));
    assert!(e.contains("<|vision_start|>"), "{e}");
}

#[test]
fn pack_cache_tag_changes_only_when_mmproj_is_set() {
    let tmp = TempDirGuard::new("tag");
    let mmproj = write_mmproj(&tmp.0, &mmproj_kvs(), &mmproj_tensors(false));
    let base = HfPackOptions::default();
    assert_eq!(pack_tag("auto_v22_gguf", &base).unwrap(), "auto_v22_gguf");
    let with = HfPackOptions {
        mmproj: Some(mmproj.clone()),
        ..HfPackOptions::default()
    };
    let tag = pack_tag("auto_v22_gguf", &with).unwrap();
    assert!(tag.starts_with("auto_v22_gguf_") && tag.len() > "auto_v22_gguf_".len());
    assert_eq!(tag, pack_tag("auto_v22_gguf", &with).unwrap());

    let draft = tmp.0.join("draft");
    fs::create_dir_all(&draft).unwrap();
    let df = HfPackOptions {
        dflash2_dir: Some(draft.clone()),
        ..HfPackOptions::default()
    };
    let df_mm = HfPackOptions {
        dflash2_dir: Some(draft),
        mmproj: Some(mmproj),
        ..HfPackOptions::default()
    };
    assert_ne!(pack_tag("x", &df).unwrap(), pack_tag("x", &df_mm).unwrap());
}
