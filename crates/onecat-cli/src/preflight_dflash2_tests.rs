// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One external DFlash2 draft through source preflight, auto-pack, cache hit and explicit pack.

use std::fs;
use std::path::{Path, PathBuf};

use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, KvCodecKind, SM70ExecutionPlan, SchedulerPolicyConfig};
use serde_json::{Value, json};

use super::{PreflightInput, preflight_model_and_overlays, resolve_preflight_plan_with_scheduler};
use crate::cache_cmd::{PackOverlayArgs, resolve_model_and_pack};

const H: usize = 128;

struct Tmp(PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes `config.json` and zero-filled tensors `(name, dtype, shape)`.
fn write_checkpoint(dir: &Path, config: &Value, tensors: &[(String, &str, Vec<usize>)]) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (name, dtype, shape) in tensors {
        let width = match *dtype {
            "F32" => 4,
            "BF16" => 2,
            _ => 1,
        };
        let start = end;
        end += shape.iter().product::<usize>() * width;
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header = Value::Object(header).to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.resize(out.len() + end, 0);
    fs::write(dir.join("model.safetensors"), out).unwrap();
}

/// One GDN and one QSA layer with the Host KV attention shape, everything else minimal.
fn write_target(dir: &Path) {
    let config = json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "quantization_config": {"quant_method": "fp8"},
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": H, "vocab_size": 64,
            "intermediate_size": H, "num_hidden_layers": 2, "layer_types": ["gdn", "qsa"],
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": H,
            "shared_expert_intermediate_size": 64, "max_position_embeddings": 4096
        }
    });
    let mut tensors = Vec::new();
    let mut add = |name: String, dtype, shape: &[usize]| {
        tensors.push((format!("model.{name}"), dtype, shape.to_vec()));
    };
    add("embed_tokens.weight".into(), "BF16", &[64, H]);
    add("norm.weight".into(), "BF16", &[H]);
    for i in 0..2 {
        for (name, shape) in [
            ("input_layernorm", &[H][..]),
            ("post_attention_layernorm", &[H]),
            ("mlp.gate", &[2, H]),
            ("mlp.shared_expert_gate", &[1, H]),
            ("mlp.shared_expert.gate_proj", &[64, H]),
            ("mlp.shared_expert.up_proj", &[64, H]),
            ("mlp.shared_expert.down_proj", &[H, 64]),
        ] {
            add(format!("layers.{i}.{name}.weight"), "BF16", shape);
        }
        for e in 0..2 {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("layers.{i}.mlp.experts.{e}.{proj}.weight");
                add(format!("{name}_scale_inv"), "F32", &[2, 2]);
                add(name, "F8_E4M3", &[H, H]);
            }
        }
    }
    for (name, shape) in [
        ("0.linear_attn.norm.weight", &[128][..]),
        ("0.linear_attn.in_proj_qkv.weight", &[768, H]),
        ("0.linear_attn.conv1d.weight", &[768, 1, 4]),
        ("0.linear_attn.in_proj_z.weight", &[256, H]),
        ("0.linear_attn.in_proj_a.weight", &[2, H]),
        ("0.linear_attn.in_proj_b.weight", &[2, H]),
        ("0.linear_attn.A_log", &[2]),
        ("0.linear_attn.dt_bias", &[2]),
        ("0.linear_attn.out_proj.weight", &[H, 256]),
        ("1.self_attn.q_norm.weight", &[256]),
        ("1.self_attn.k_norm.weight", &[256]),
        ("1.self_attn.indexer.index_qk_proj.weight", &[256, H]),
        ("1.self_attn.indexer.q_layernorm.weight", &[128]),
        ("1.self_attn.indexer.k_layernorm.weight", &[128]),
        ("1.self_attn.q_proj.weight", &[512, H]),
        ("1.self_attn.k_proj.weight", &[512, H]),
        ("1.self_attn.v_proj.weight", &[512, H]),
        ("1.self_attn.o_proj.weight", &[H, 512]),
    ] {
        add(format!("layers.{name}"), "BF16", shape);
    }
    tensors.push(("lm_head.weight".into(), "BF16", vec![64, H]));
    write_checkpoint(dir, &config, &tensors);
}

/// Two layers of four 64-wide KV heads. `dflash_config` overrides the top-level block and window,
/// as in the Qwen4 packer, so the widest K is 3.
fn draft_config() -> Value {
    json!({
        "architectures": ["Qwen3DFlash2ForCausalLM"],
        "hidden_size": H, "intermediate_size": H, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64,
        "block_size": 8, "sliding_window": 2048,
        "dflash_config": {"target_layer_ids": [0, 1], "block_size": 4, "sliding_window": 1024}
    })
}

fn write_draft(dir: &Path, config: &Value) {
    let mut tensors = vec![
        ("fc.weight".to_string(), "BF16", vec![H, 2 * H]),
        ("hidden_norm.weight".to_string(), "BF16", vec![H]),
        ("norm.weight".to_string(), "BF16", vec![H]),
    ];
    for d in 0..2 {
        for (name, shape) in [
            ("input_layernorm.weight", vec![H]),
            ("post_attention_layernorm.weight", vec![H]),
            ("self_attn.q_norm.weight", vec![64]),
            ("self_attn.k_norm.weight", vec![64]),
            ("attention_conv.base_kernel", vec![H, 2]),
            ("attention_conv.kernel_projection.weight", vec![32, H]),
            ("mlp_conv.base_kernel", vec![H, 2]),
            ("mlp_conv.kernel_projection.weight", vec![32, H]),
            ("self_attn.q_proj.weight", vec![256, H]),
            ("self_attn.k_proj.weight", vec![256, H]),
            ("self_attn.v_proj.weight", vec![256, H]),
            ("self_attn.o_proj.weight", vec![H, 256]),
            ("mlp.gate_proj.weight", vec![H, H]),
            ("mlp.up_proj.weight", vec![H, H]),
            ("mlp.down_proj.weight", vec![H, H]),
        ] {
            tensors.push((format!("layers.{d}.{name}"), "BF16", shape));
        }
    }
    write_checkpoint(dir, config, &tensors);
}

fn plan(
    model: &Path,
    pack_dir: Option<&Path>,
    overlays: &PackOverlayArgs,
    hostkv: bool,
    k: Option<usize>,
) -> anyhow::Result<SM70ExecutionPlan> {
    let pre = preflight_model_and_overlays(&PreflightInput {
        model,
        pack_dir,
        tp: 2,
        pp: 1,
        pp_stage: 0,
        strict_stage: true,
        overlays,
    })?;
    let hw: Vec<_> = (0..2)
        .map(|device_id| DeviceInfo {
            device_id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 << 30,
            free_vram_bytes: 31 << 30,
            nvlink_peers_mask: 0,
            ecc_uncorrected: 0,
            name: "Synthetic SM70".into(),
        })
        .collect();
    let cfg = EngineConfig {
        tp_size: 2,
        max_context: 4096,
        max_concurrency: 1,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..EngineConfig::default()
    };
    let policy = SchedulerPolicyConfig {
        hostkv_ram_gb: hostkv.then_some(1.0),
        ..Default::default()
    };
    resolve_preflight_plan_with_scheduler(&pre, cfg, k, &hw, policy)
}

const REQUESTS: [(Option<usize>, usize); 4] = [(None, 3), (Some(7), 3), (Some(2), 2), (Some(0), 0)];

fn with_draft(dir: &Path) -> PackOverlayArgs {
    PackOverlayArgs {
        dflash2_dir: Some(dir.to_path_buf()),
        ..Default::default()
    }
}

/// One start of `serve`: returns the model and pack directories the engine would open.
fn start(model: &Path, cache: &Path, overlays: &PackOverlayArgs) -> (PathBuf, PathBuf) {
    let (dir, pack, _) =
        resolve_model_and_pack(model, None, Some(cache), None, 2, 1, 0, overlays.clone()).unwrap();
    (dir, pack)
}

/// Draft layout, pages sized by K and the snapshot bytes sized by the window.
fn geometry(plan: &SM70ExecutionPlan) -> impl PartialEq + std::fmt::Debug + use<> {
    let fit = plan.high_capacity.as_ref().unwrap();
    let geometry = fit.layout().unwrap().geometry;
    (geometry, fit.decode_slots, fit.checkpoint_bytes)
}

/// Source preflight before packing, on a cache hit, and every way to open the finished pack agree.
fn assert_starts_alike(model: &Path, cache: &Path, overlays: &PackOverlayArgs) {
    let none = PackOverlayArgs::default();
    let source = || REQUESTS.map(|(k, _)| plan(model, None, overlays, true, k).unwrap());
    let cold = source();
    let (dir, pack) = start(model, cache, overlays);
    let warm = source();
    assert_eq!(
        start(model, cache, overlays),
        (dir.clone(), pack.clone()),
        "second start must hit the cache"
    );

    for (((k, expected), cold), warm) in REQUESTS.into_iter().zip(&cold).zip(&warm) {
        let engine = plan(&dir, Some(&pack), &none, true, k).unwrap();
        let explicit = plan(model, Some(&pack), &none, true, k).unwrap();
        let direct = plan(&pack, None, &none, true, k).unwrap();
        for p in [cold, warm, &engine, &explicit, &direct] {
            assert_eq!(
                (p.mtp_steps, p.accel.spec_draft_steps),
                (expected, expected),
                "{} --mtp-steps {k:?}",
                model.display()
            );
            assert_eq!(p.accel.spec.reason, cold.accel.spec.reason);
            assert_eq!(geometry(p), geometry(cold));
        }
    }
}

#[test]
fn external_dflash2_plans_alike_before_and_after_packing() {
    let tmp =
        Tmp(std::env::temp_dir().join(format!("onecat_cli_hostkv_dflash2_{}", std::process::id())));
    let _ = fs::remove_dir_all(&tmp.0);
    let (target, draft) = (tmp.0.join("target"), tmp.0.join("draft"));
    write_target(&target);
    write_draft(&draft, &draft_config());
    let overlays = with_draft(&draft);
    assert_starts_alike(&target, &tmp.0.join("cache"), &overlays);

    // Host KV names a field the packer would also miss. Native preflight stays as it was.
    let mut config = draft_config();
    config.as_object_mut().unwrap().remove("head_dim");
    fs::write(draft.join("config.json"), config.to_string()).unwrap();
    let error = plan(&target, None, &overlays, true, None).unwrap_err();
    assert!(format!("{error:#}").contains("'head_dim'"), "{error:#}");
    assert!(plan(&target, None, &overlays, true, Some(0)).is_ok());
    assert_eq!(
        plan(&target, None, &overlays, false, None)
            .unwrap()
            .mtp_steps,
        7
    );
}

/// Naming the source file selects it over a pack in the same directory, for the draft too.
#[test]
fn named_source_next_to_an_old_pack_plans_like_its_own_pack() {
    let tmp =
        Tmp(std::env::temp_dir().join(format!("onecat_cli_named_dflash2_{}", std::process::id())));
    let _ = fs::remove_dir_all(&tmp.0);
    let (target, draft, old) = (
        tmp.0.join("target"),
        tmp.0.join("draft"),
        tmp.0.join("old_draft"),
    );
    write_target(&target);
    write_draft(&draft, &draft_config());
    let overlays = with_draft(&draft);
    let alone = plan(&target, None, &overlays, true, None).unwrap();

    // The old pack holds another draft: block 8 and window 2048 without an override.
    let mut config = draft_config();
    config["dflash_config"] = json!({"target_layer_ids": [0, 1]});
    write_draft(&old, &config);
    let (_, old_pack) = start(&target, &tmp.0.join("old_cache"), &with_draft(&old));
    for rank in ["rank0.1cw", "rank1.1cw"] {
        fs::copy(old_pack.join(rank), target.join(rank)).unwrap();
    }
    let index = target.join("model.safetensors.index.json");
    let header = fs::read(target.join("model.safetensors")).unwrap();
    let len = u64::from_le_bytes(header[..8].try_into().unwrap()) as usize;
    let names: Value = serde_json::from_slice(&header[8..8 + len]).unwrap();
    let map: serde_json::Map<_, _> = names
        .as_object()
        .unwrap()
        .keys()
        .map(|name| (name.clone(), json!("model.safetensors")))
        .collect();
    fs::write(&index, json!({"weight_map": map}).to_string()).unwrap();

    // The directory itself still means the old pack.
    let none = PackOverlayArgs::default();
    let dir = plan(&target, None, &none, true, None).unwrap();
    assert_eq!(dir.mtp_steps, 7);
    let error = plan(&target, None, &overlays, true, None).unwrap_err();
    assert!(
        format!("{error:#}").contains("pre-packed .1cw"),
        "{error:#}"
    );

    let file = target.join("model.safetensors");
    for (model, cache) in [(&file, "file_cache"), (&index, "index_cache")] {
        assert_starts_alike(model, &tmp.0.join(cache), &overlays);
        let named = plan(model, None, &overlays, true, None).unwrap();
        assert_eq!(geometry(&named), geometry(&alone));
    }

    // Only the window the packer records has to be positive.
    let mut config = draft_config();
    config["sliding_window"] = json!(0);
    fs::write(draft.join("config.json"), config.to_string()).unwrap();
    let unused = plan(&file, None, &overlays, true, None).unwrap();
    assert_eq!(geometry(&unused), geometry(&alone));
}
