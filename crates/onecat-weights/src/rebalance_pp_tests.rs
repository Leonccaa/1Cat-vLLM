// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for `.1cw` PP stage rebalancing & stage-boundary guards.

use super::*;
use crate::format::fnv1a_64;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_rebal_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TmpGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_stage_dir(dir: &Path, stage: u32, layers: &[usize], has_embed: bool, has_head: bool) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), br#"{"num_hidden_layers":4}"#).unwrap();
    for rank in 0..2u32 {
        let mut w = StreamingOnecwWriter::create(
            dir.join(format!("rank{rank}.1cw")),
            rank,
            2,
            2,
            2,
            stage,
            layers.first().copied(),
            layers.last().map(|l| l + 1),
            "DeepseekV41ForCausalLM",
            true,
        )
        .unwrap();
        if has_embed {
            let d = vec![0x11u8; 64];
            w.add_tensor(
                "embed_tokens.weight",
                (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                "fp16",
                "row_major",
                vec![4, 8],
                64,
                true,
                1.0,
                true,
            )
            .unwrap();
        }
        if has_head {
            let d = vec![0x22u8; 32];
            w.add_tensor(
                "norm.weight",
                (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                "fp16",
                "row_major",
                vec![16],
                32,
                true,
                1.0,
                true,
            )
            .unwrap();
        }
        for &l in layers {
            let d = vec![(l as u8) + 1; 32];
            w.add_tensor(
                format!("layers.{l}.attn_norm.weight"),
                (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                "fp16",
                "row_major",
                vec![16],
                32,
                true,
                1.0,
                true,
            )
            .unwrap();
        }
        w.finish_replicated_phase().unwrap();
        for &l in layers {
            let d = vec![(l as u8) * 10 + (rank as u8) + 1; 64];
            w.add_tensor(
                format!("layers.{l}.attn.wq_b.weight"),
                Some(&d),
                "fp8_e4m3",
                "fp8_block32",
                vec![8, 8],
                64,
                false,
                1.0,
                true,
            )
            .unwrap();
        }
        if has_head {
            let d = vec![0x55u8 + rank as u8; 64];
            w.add_tensor(
                "lm_head.weight",
                Some(&d),
                "fp16",
                "row_major",
                vec![4, 8],
                64,
                false,
                1.0,
                true,
            )
            .unwrap();
        }
        w.finish().unwrap();
    }
}

#[test]
fn rebalances_stage_layers_bit_exact_with_zero_hf_repack() {
    assert_eq!(tensor_layer_idx("layers.12.attn.wq_b.weight"), Some(12));
    assert_eq!(tensor_layer_idx("model.layers.3.norm.weight"), Some(3));
    assert_eq!(tensor_layer_idx("embed_tokens.weight"), None);

    let tmp = TmpGuard::new("pp");
    let s0 = tmp.0.join("stage0");
    let s1 = tmp.0.join("stage1");
    let out = tmp.0.join("rebalanced_stage1");
    write_stage_dir(&s0, 0, &[0, 1], true, false);
    write_stage_dir(&s1, 1, &[2, 3], false, true);

    // Rebalance layers [1..3) spanning both s0 and s1, omitting non-layer tensors.
    let summary = rebalance_onecw_pp4(&RebalanceStageRequest {
        sources: vec![s0, s1],
        out_dir: out.clone(),
        pp_stage: 1,
        start_layer: 1,
        end_layer: 3,
        tp_size: 2,
        keep_non_layer_from: None,
    })
    .unwrap();
    assert_eq!(summary.ranks.len(), 2);

    let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out.join("rank1.1cw")).unwrap();
    assert_eq!(f0.header().reserved, 1);
    assert!(!f0.has_tensor("embed_tokens.weight"));
    assert!(!f0.has_tensor("lm_head.weight"));
    assert!(!f0.has_tensor("layers.0.attn_norm.weight"));
    assert!(f0.has_tensor("layers.1.attn_norm.weight"));
    assert!(f0.has_tensor("layers.2.attn_norm.weight"));
    assert!(!f0.has_tensor("layers.3.attn_norm.weight"));
    assert_eq!(
        f0.read_tensor_bytes("layers.1.attn_norm.weight").unwrap(),
        Some(vec![2u8; 32])
    );
    assert_eq!(
        f1.read_tensor_bytes("layers.1.attn_norm.weight").unwrap(),
        None
    );
    assert_eq!(
        f0.read_tensor_bytes("layers.2.attn.wq_b.weight").unwrap(),
        Some(vec![21u8; 64])
    );
    assert_eq!(
        f1.read_tensor_bytes("layers.2.attn.wq_b.weight").unwrap(),
        Some(vec![22u8; 64])
    );
    // The copied tensors keep the hashes their sources recorded.
    let hash = |f: &OnecwFile, name: &str| f.tensor(name).unwrap().fnv64;
    assert_eq!(hash(&f0, "layers.1.attn_norm.weight"), fnv1a_64(&[2u8; 32]));
    assert_eq!(
        hash(&f0, "layers.2.attn.wq_b.weight"),
        fnv1a_64(&[21u8; 64])
    );
    assert_eq!(
        hash(&f1, "layers.2.attn.wq_b.weight"),
        fnv1a_64(&[22u8; 64])
    );
}

#[test]
fn rebalance_plan_defaults_40l_pp4_to_8_12_12_8_and_preserves_override() {
    let sources: Vec<PathBuf> = (0..4)
        .map(|s| PathBuf::from(format!("/src/s{s}")))
        .collect();
    let outs: Vec<PathBuf> = (0..4)
        .map(|s| PathBuf::from(format!("/out/s{s}")))
        .collect();

    let default_plan = plan_rebalance_stages(&sources, &outs, 40, 4, None).unwrap();
    let default_ranges: Vec<(usize, usize, Option<usize>)> = default_plan
        .iter()
        .map(|p| (p.start_layer, p.end_layer, p.keep_non_layer_from))
        .collect();
    assert_eq!(
        default_ranges,
        vec![
            (0, 8, Some(0)),
            (8, 20, None),
            (20, 32, None),
            (32, 40, Some(3)),
        ]
    );

    let override_plan = plan_rebalance_stages(&sources, &outs, 40, 4, Some("10,10,10,10")).unwrap();
    let override_ranges: Vec<(usize, usize)> = override_plan
        .iter()
        .map(|p| (p.start_layer, p.end_layer))
        .collect();
    assert_eq!(override_ranges, vec![(0, 10), (10, 20), (20, 30), (30, 40)]);
}

fn write_pp4_stage_dir(dir: &Path, stage: u32, layers: &[usize], embed: bool, head: bool) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), br#"{"num_hidden_layers":8}"#).unwrap();
    for rank in 0..2u32 {
        let mut w = StreamingOnecwWriter::create(
            dir.join(format!("rank{rank}.1cw")),
            rank,
            8,
            2,
            4,
            stage,
            layers.first().copied(),
            layers.last().map(|l| l + 1),
            "DeepseekV41ForCausalLM",
            true,
        )
        .unwrap();
        if embed {
            let d = vec![0x11u8; 64];
            w.add_tensor(
                "embed_tokens.weight",
                (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                "fp16",
                "row_major",
                vec![4, 8],
                64,
                true,
                1.0,
                true,
            )
            .unwrap();
        }
        if head {
            let d = vec![0x22u8; 32];
            w.add_tensor(
                "norm.weight",
                (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                "fp16",
                "row_major",
                vec![16],
                32,
                true,
                1.0,
                true,
            )
            .unwrap();
        }
        for &l in layers {
            let d = vec![(l as u8) + 1; 32];
            w.add_tensor(
                format!("layers.{l}.attn_norm.weight"),
                (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                "fp16",
                "row_major",
                vec![16],
                32,
                true,
                1.0,
                true,
            )
            .unwrap();
        }
        w.finish_replicated_phase().unwrap();
        if head {
            let d = vec![0x55u8 + rank as u8; 64];
            w.add_tensor(
                "lm_head.weight",
                Some(&d),
                "fp16",
                "row_major",
                vec![4, 8],
                64,
                false,
                1.0,
                true,
            )
            .unwrap();
        }
        w.finish().unwrap();
    }
}

#[test]
fn pp4_rebalance_auto_places_non_layer_tensors_and_rejects_stage_corruption() {
    let tmp = TmpGuard::new("pp4_guard");
    let s: Vec<PathBuf> = (0..4).map(|i| tmp.0.join(format!("src_s{i}"))).collect();
    write_pp4_stage_dir(&s[0], 0, &[0], true, false);
    write_pp4_stage_dir(&s[1], 1, &[1, 2, 3], false, false);
    write_pp4_stage_dir(&s[2], 2, &[4, 5, 6], false, false);
    write_pp4_stage_dir(&s[3], 3, &[7], false, true);

    // Auto-resolution places embed_tokens ONLY on stage 0, none on stages 1..2, lm_head on 3.
    assert_eq!(
        resolve_rebalance_keep_non_layer_from(&s, 0, None).unwrap(),
        Some(0)
    );
    assert_eq!(
        resolve_rebalance_keep_non_layer_from(&s, 1, None).unwrap(),
        None
    );
    assert_eq!(
        resolve_rebalance_keep_non_layer_from(&s, 2, None).unwrap(),
        None
    );
    assert_eq!(
        resolve_rebalance_keep_non_layer_from(&s, 3, None).unwrap(),
        Some(3)
    );

    // Rebalance all 4 stages into [2, 2, 2, 2] using auto resolution.
    for stage in 0..4usize {
        let out = tmp.0.join(format!("bal_s{stage}"));
        let keep = resolve_rebalance_keep_non_layer_from(&s, stage, None).unwrap();
        rebalance_onecw_pp4(&RebalanceStageRequest {
            sources: s.clone(),
            out_dir: out.clone(),
            pp_stage: stage,
            start_layer: stage * 2,
            end_layer: stage * 2 + 2,
            tp_size: 2,
            keep_non_layer_from: keep,
        })
        .unwrap();
        let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
        assert_eq!(f0.has_tensor("embed_tokens.weight"), stage == 0);
        assert_eq!(f0.has_tensor("lm_head.weight"), stage == 3);
        assert_eq!(f0.has_tensor("norm.weight"), stage == 3);
    }

    // Regression (#2015): explicitly copying source 0 (embed_tokens) into stage 1 MUST error.
    let bad_embed = rebalance_onecw_pp4(&RebalanceStageRequest {
        sources: s.clone(),
        out_dir: tmp.0.join("bad_s1"),
        pp_stage: 1,
        start_layer: 2,
        end_layer: 4,
        tp_size: 2,
        keep_non_layer_from: Some(0),
    })
    .expect_err("copying embed_tokens into pp_stage=1 must fail closed");
    assert!(
        bad_embed.to_string().contains("embed_tokens.weight"),
        "unexpected error: {bad_embed}"
    );

    // Copying final-stage source 3 (lm_head/norm) into non-final stage 2 MUST also error.
    let bad_head = rebalance_onecw_pp4(&RebalanceStageRequest {
        sources: s,
        out_dir: tmp.0.join("bad_s2"),
        pp_stage: 2,
        start_layer: 4,
        end_layer: 6,
        tp_size: 2,
        keep_non_layer_from: Some(3),
    })
    .expect_err("copying lm_head/norm into pp_stage=2 must fail closed");
    assert!(
        bad_head.to_string().contains("final-stage tensor"),
        "unexpected error: {bad_head}"
    );
}
