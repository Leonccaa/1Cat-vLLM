// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A checkpoint and the pack made from it must give the plan the same QSA indexer.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use onecat_plan::{
    EngineConfig, HostKvTierMode, QsaIndexMode, SM70ExecutionPlan, SchedulerPolicyConfig,
};
use serde_json::{Value, json};

use super::*;
use crate::{pack_gguf_to_onecw, pack_hf_safetensors_to_onecw, synthesize_gguf_config_json};

const GIB: u64 = 1 << 30;
const H: usize = 64;
const TP: usize = 2;

struct Tmp(PathBuf);
impl Tmp {
    fn new() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("onecat_qsa_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Which indexer the checkpoint carries.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Has {
    Nothing,
    /// Main attention layer, with this many query heads.
    Main(usize),
    /// Only a layer the target model does not run.
    DraftOnly,
}

type Tensors = Vec<(String, Vec<usize>)>;

fn hf_tensors(has: Has) -> Tensors {
    let mut t: Tensors = vec![
        ("model.embed_tokens.weight".into(), vec![8, H]),
        ("lm_head.weight".into(), vec![8, H]),
        ("model.norm.weight".into(), vec![H]),
    ];
    for i in 0..2 {
        let mut add = |name: &str, shape: &[usize]| {
            t.push((format!("model.layers.{i}.{name}.weight"), shape.to_vec()));
        };
        add("input_layernorm", &[H]);
        add("post_attention_layernorm", &[H]);
        add("mlp.gate", &[2, H]);
        add("mlp.shared_expert_gate", &[1, H]);
        for part in ["gate_proj", "up_proj", "down_proj"] {
            add(&format!("mlp.shared_expert.{part}"), &[H, H]);
            add(&format!("mlp.experts.0.{part}"), &[H, H]);
            add(&format!("mlp.experts.1.{part}"), &[H, H]);
        }
    }
    let mut add = |name: &str, shape: &[usize]| t.push((name.into(), shape.to_vec()));
    let gdn = "model.layers.0.linear_attn";
    add(&format!("{gdn}.norm.weight"), &[16]);
    add(&format!("{gdn}.in_proj_qkv.weight"), &[192, H]);
    add(&format!("{gdn}.conv1d.weight"), &[192, 1, 4]);
    add(&format!("{gdn}.in_proj_z.weight"), &[64, H]);
    add(&format!("{gdn}.in_proj_a.weight"), &[4, H]);
    add(&format!("{gdn}.in_proj_b.weight"), &[4, H]);
    add(&format!("{gdn}.A_log"), &[4]);
    add(&format!("{gdn}.dt_bias"), &[4]);
    add(&format!("{gdn}.out_proj.weight"), &[H, 64]);
    let attn = "model.layers.1.self_attn";
    add(&format!("{attn}.q_norm.weight"), &[16]);
    add(&format!("{attn}.k_norm.weight"), &[16]);
    add(&format!("{attn}.q_proj.weight"), &[128, H]);
    add(&format!("{attn}.k_proj.weight"), &[32, H]);
    add(&format!("{attn}.v_proj.weight"), &[32, H]);
    add(&format!("{attn}.o_proj.weight"), &[H, 64]);
    let (owner, heads) = match has {
        Has::Nothing => return t,
        Has::Main(heads) => (attn, heads),
        Has::DraftOnly => ("mtp.layers.0.self_attn", 4),
    };
    let mut add = |name: &str, shape: &[usize]| {
        t.push((format!("{owner}.indexer.{name}.weight"), shape.to_vec()));
    };
    add("index_qk_proj", &[(heads + 1) * 128, H]);
    add("q_layernorm", &[128]);
    add("k_layernorm", &[128]);
    t
}

fn write_hf(dir: &Path, has: Has, layer_types: Option<[&str; 2]>) {
    fs::create_dir_all(dir).unwrap();
    let mut text = json!({
        "model_type": "qwen4_moe_text", "hidden_size": H, "vocab_size": 8,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "full_attention_interval": 2, "attn_output_gate": true,
        "linear_num_key_heads": 4, "linear_num_value_heads": 4,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16, "num_experts": 2,
        "num_experts_per_tok": 2, "moe_intermediate_size": H,
        "shared_expert_intermediate_size": H, "eos_token_id": 1
    });
    if let Some(kinds) = layer_types {
        text["layer_types"] = json!(kinds);
    }
    let cfg = json!({"architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": text});
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let (mut header, mut end) = (serde_json::Map::new(), 0);
    for (name, shape) in hf_tensors(has) {
        let start = end;
        end += shape.iter().product::<usize>() * 2;
        let entry = json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]});
        header.insert(name, entry);
    }
    let header = Value::Object(header).to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len() + end, 0);
    fs::write(dir.join("model.safetensors"), file).unwrap();
}

fn write_gguf(path: &Path, has: Has) {
    let mut tensors: Tensors = vec![
        ("token_embd.weight".into(), vec![8, H]),
        ("output.weight".into(), vec![8, H]),
        ("output_norm.weight".into(), vec![H]),
    ];
    for i in 0..2 {
        let mut add = |name: &str, shape: &[usize]| {
            tensors.push((format!("blk.{i}.{name}"), shape.to_vec()));
        };
        add("attn_norm.weight", &[H]);
        add("ffn_norm.weight", &[H]);
        add("ffn_gate_inp.weight", &[2, H]);
        for part in ["gate", "up", "down"] {
            add(&format!("ffn_{part}_exps.weight"), &[2, H, H]);
        }
    }
    let mut add = |name: &str, shape: &[usize]| tensors.push((name.into(), shape.to_vec()));
    add("blk.0.attn_qkv_gate.weight", &[192, H]);
    add("blk.0.ssm_beta_alpha.weight", &[8, H]);
    add("blk.0.ssm_conv1d.weight", &[128, 4]);
    add("blk.0.ssm_norm.weight", &[16]);
    add("blk.0.ssm_a", &[4]);
    add("blk.0.ssm_dt.bias", &[4]);
    add("blk.0.ssm_out.weight", &[H, 64]);
    add("blk.1.attn_q_norm.weight", &[16]);
    add("blk.1.attn_k_norm.weight", &[16]);
    add("blk.1.attn_q.weight", &[128, H]);
    add("blk.1.attn_k.weight", &[32, H]);
    add("blk.1.attn_v.weight", &[32, H]);
    add("blk.1.attn_output.weight", &[H, 64]);
    // Block 2 lies past `block_count`, where GGUF files keep draft layers.
    let owner = match has {
        Has::Nothing => None,
        Has::Main(heads) => Some((1, heads)),
        Has::DraftOnly => Some((2, 4)),
    };
    if let Some((blk, heads)) = owner {
        add(
            &format!("blk.{blk}.indexer.q_proj.weight"),
            &[heads * 128, H],
        );
        add(&format!("blk.{blk}.indexer.k_proj.weight"), &[128, H]);
        add(&format!("blk.{blk}.indexer.q_norm.weight"), &[128]);
        add(&format!("blk.{blk}.indexer.k_norm.weight"), &[128]);
    }

    let numbers = [
        ("embedding_length", H as u32),
        ("block_count", 2),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 16),
        ("expert_count", 2),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", H as u32),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 16),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("ssm.inner_size", 64),
    ];
    let mut out = b"GGUF".to_vec();
    let put = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(numbers.len() as u64 + 1).to_le_bytes());
    put(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    put(&mut out, "qwen4exp");
    for (key, value) in numbers {
        put(&mut out, &format!("qwen4exp.{key}"));
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    let mut end = 0usize;
    for (name, shape) in &tensors {
        put(&mut out, name);
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&(end as u64).to_le_bytes());
        end = (end + shape.iter().product::<usize>() * 4).next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32) + end, 0);
    fs::write(path, out).unwrap();
}

/// What admission, the native KV budget and the host tier make of one mode.
fn planned(cfg: &ModelConfig, pack: &Path, mode: QsaIndexMode) -> Result<(u64, HostKvTierMode)> {
    let hw: Vec<_> = (0..TP as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: Some(31 * GIB),
            nvlink_peers_mask: 0b11 & !(1 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".into(),
        })
        .collect();
    let engine = EngineConfig {
        stage_layout: onecat_plan::StageLayout::uniform(TP, 1).unwrap(),
        pack_dir: pack.to_owned(),
        max_context: 1024,
        max_concurrency: 1,
        hicache_cpu_gb: 64.0,
        mtp_steps: 0,
        ..EngineConfig::default()
    };
    let scheduler = SchedulerPolicyConfig {
        qsa_index: mode,
        ..Default::default()
    };
    let plan = SM70ExecutionPlan::resolve_for_backend(
        &engine,
        &hw,
        cfg,
        true,
        scheduler,
        &onecat_plan::ArchBackend::Sm70.backend_info(),
    )?;
    Ok((plan.vram.kv_block_bytes, plan.host_kv.mode))
}

/// Compares the unpacked `raw` with its pack and returns the KV block bytes, or
/// the refusal, of each index mode.
fn agree(raw: &ModelConfig, pack: &Path, what: &str) -> [Result<u64, String>; 3] {
    let packed = ModelConfig::from_model_dir(pack).unwrap();
    assert_eq!(packed.qsa_indexer, QsaIndexer::Unknown, "{what}");
    [
        QsaIndexMode::ReplicatedFp16,
        QsaIndexMode::ShardedFp16,
        QsaIndexMode::ShardedInt8,
    ]
    .map(|mode| {
        let before = planned(raw, Path::new(""), mode).map_err(|e| e.to_string());
        let after = planned(&packed, pack, mode).map_err(|e| e.to_string());
        assert_eq!(before, after, "{what} {mode:?}");
        before.map(|(bytes, tier)| {
            let expected = match raw.qsa_indexer {
                QsaIndexer::Absent => HostKvTierMode::PrefixHiCacheOnly,
                _ => HostKvTierMode::UnifiedActiveSparse,
            };
            assert_eq!(tier, expected, "{what} {mode:?}");
            bytes
        })
    })
}

fn check(has: Has, what: &str, got: [Result<u64, String>; 3]) {
    let [full, fp16, int8] = got;
    let full = full.unwrap();
    match has {
        Has::Main(4) => {
            // One attention layer: 1024 B whole, 512 B and 264 B per TP2 shard.
            assert_eq!(full - fp16.unwrap(), 512, "{what}");
            assert_eq!(full - int8.unwrap(), 1024 - 264, "{what}");
        }
        _ => {
            let why = match has {
                Has::Main(_) => "needs a 4-head QSA indexer, got 2 heads",
                _ => "needs a Qwen4 model with a QSA indexer",
            };
            for refused in [fp16.unwrap_err(), int8.unwrap_err()] {
                assert!(refused.contains(why), "{what}: {refused}");
            }
        }
    }
}

const CASES: [Has; 4] = [Has::Nothing, Has::Main(4), Has::Main(2), Has::DraftOnly];

#[test]
fn hf_checkpoint_and_its_pack_agree_on_the_indexer() {
    let tmp = Tmp::new();
    for (n, has) in CASES.into_iter().enumerate() {
        // Named layers, layers named QSA, and no list at all.
        for (k, kinds) in [
            Some(["linear_attention", "full_attention"]),
            Some(["linear_attention", "qsa_attention"]),
            None,
        ]
        .into_iter()
        .enumerate()
        {
            let what = format!("{has:?} {kinds:?}");
            let (src, pack) = (
                tmp.0.join(format!("hf{n}{k}")),
                tmp.0.join(format!("hf{n}{k}-pack")),
            );
            write_hf(&src, has, kinds);
            pack_hf_safetensors_to_onecw(&src, &pack, TP, 1, false, true).unwrap();
            let mut raw = ModelConfig::from_model_dir(&src).unwrap();
            raw.qsa_indexer =
                probe_source_qsa_indexer(&src, SourceFormat::Safetensors, &raw).unwrap();
            check(has, &what, agree(&raw, &pack, &what));
        }
    }
}

#[test]
fn gguf_checkpoint_and_its_pack_agree_on_the_indexer() {
    let tmp = Tmp::new();
    for (n, has) in CASES.into_iter().enumerate() {
        let what = format!("{has:?}");
        let (src, pack) = (
            tmp.0.join(format!("m{n}.gguf")),
            tmp.0.join(format!("gguf{n}-pack")),
        );
        write_gguf(&src, has);
        pack_gguf_to_onecw(&src, &pack, TP, 1, true).unwrap();
        let cfg = synthesize_gguf_config_json(&src, TP).unwrap();
        let mut raw = ModelConfig::from_json_value(&cfg).unwrap();
        assert!(!raw.has_qsa_layers(), "GGUF configs never name QSA layers");
        raw.qsa_indexer = probe_source_qsa_indexer(&src, SourceFormat::Gguf, &raw).unwrap();
        check(has, &what, agree(&raw, &pack, &what));
    }
}

#[test]
fn a_checkpoint_nobody_inspected_is_left_to_loading() {
    let tmp = Tmp::new();
    let src = tmp.0.join("m.gguf");
    write_gguf(&src, Has::Nothing);
    let cfg = synthesize_gguf_config_json(&src, TP).unwrap();
    let raw = ModelConfig::from_json_value(&cfg).unwrap();
    assert_eq!(raw.qsa_indexer, QsaIndexer::Unknown);
    planned(&raw, Path::new(""), QsaIndexMode::ShardedInt8).unwrap();
}
