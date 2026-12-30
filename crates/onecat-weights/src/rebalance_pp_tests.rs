// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for `.1cw` PP stage rebalancing, stage-boundary guards & Tier-1 sharding.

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

fn mk_writer_pp(
    dir: &Path,
    rank: u32,
    pp_size: u32,
    stage: u32,
    span: (usize, usize),
    arch: &str,
) -> StreamingOnecwWriter {
    StreamingOnecwWriter::create(
        dir.join(format!("rank{rank}.1cw")),
        rank,
        2 * pp_size,
        2,
        pp_size,
        stage,
        Some(span.0),
        Some(span.1),
        arch,
        true,
    )
    .unwrap()
}

fn add_rep(w: &mut StreamingOnecwWriter, name: &str, d: &[u8], dt: &str, shape: Vec<i64>) {
    let pay = (!w.omits_replicated_bytes()).then_some(d);
    w.add_tensor(
        name,
        pay,
        dt,
        "row_major",
        shape,
        d.len() as u64,
        true,
        1.0,
        true,
    )
    .unwrap();
}

fn add_shd(
    w: &mut StreamingOnecwWriter,
    name: &str,
    d: &[u8],
    dt: &str,
    lay: &str,
    shape: Vec<i64>,
) {
    w.add_tensor(
        name,
        Some(d),
        dt,
        lay,
        shape,
        d.len() as u64,
        false,
        1.0,
        true,
    )
    .unwrap();
}

fn mk_req(
    sources: Vec<PathBuf>,
    out_dir: PathBuf,
    pp_stage: usize,
    layers: (usize, usize),
    keep_non_layer_from: Option<usize>,
) -> RebalanceStageRequest {
    RebalanceStageRequest {
        sources,
        out_dir,
        pp_stage,
        start_layer: layers.0,
        end_layer: layers.1,
        tp_size: 2,
        keep_non_layer_from,
        shard_embed_tokens: false,
        shard_dflash2_fc: false,
        shard_dflash2_conv: false,
    }
}

fn write_stage_dir(
    dir: &Path,
    pp_size: u32,
    stage: u32,
    layers: &[usize],
    has_embed: bool,
    has_head: bool,
    with_wq_b: bool,
) {
    fs::create_dir_all(dir).unwrap();
    let total_l = if pp_size == 4 { 8 } else { 4 };
    fs::write(
        dir.join("config.json"),
        format!("{{\"num_hidden_layers\":{total_l}}}"),
    )
    .unwrap();
    let span = (layers[0], layers[layers.len() - 1] + 1);
    for rank in 0..2u32 {
        let mut w = mk_writer_pp(dir, rank, pp_size, stage, span, "DeepseekV41ForCausalLM");
        if has_embed {
            add_rep(
                &mut w,
                "embed_tokens.weight",
                &[0x11u8; 64],
                "fp16",
                vec![4, 8],
            );
        }
        if has_head {
            add_rep(&mut w, "norm.weight", &[0x22u8; 32], "fp16", vec![16]);
        }
        for &l in layers {
            let d = vec![(l as u8) + 1; 32];
            add_rep(
                &mut w,
                &format!("layers.{l}.attn_norm.weight"),
                &d,
                "fp16",
                vec![16],
            );
        }
        w.finish_replicated_phase().unwrap();
        if with_wq_b {
            for &l in layers {
                let d = vec![(l as u8) * 10 + (rank as u8) + 1; 64];
                let nm = format!("layers.{l}.attn.wq_b.weight");
                add_shd(&mut w, &nm, &d, "fp8_e4m3", "fp8_block32", vec![8, 8]);
            }
        }
        if has_head {
            let d = vec![0x55u8 + rank as u8; 64];
            add_shd(
                &mut w,
                "lm_head.weight",
                &d,
                "fp16",
                "row_major",
                vec![4, 8],
            );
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
    let (s0, s1, out) = (
        tmp.0.join("stage0"),
        tmp.0.join("stage1"),
        tmp.0.join("rebal_s1"),
    );
    write_stage_dir(&s0, 2, 0, &[0, 1], true, false, true);
    write_stage_dir(&s1, 2, 1, &[2, 3], false, true, true);

    let summary = rebalance_onecw_pp4(&mk_req(vec![s0, s1], out.clone(), 1, (1, 3), None)).unwrap();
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
    let norm1 = "layers.1.attn_norm.weight";
    let wq = "layers.2.attn.wq_b.weight";
    assert_eq!(f0.read_tensor_bytes(norm1).unwrap(), Some(vec![2u8; 32]));
    assert_eq!(f1.read_tensor_bytes(norm1).unwrap(), None);
    assert_eq!(f0.read_tensor_bytes(wq).unwrap(), Some(vec![21u8; 64]));
    assert_eq!(f1.read_tensor_bytes(wq).unwrap(), Some(vec![22u8; 64]));
    let hash = |f: &OnecwFile, name: &str| f.tensor(name).unwrap().fnv64;
    assert_eq!(hash(&f0, norm1), fnv1a_64(&[2u8; 32]));
    assert_eq!(hash(&f0, wq), fnv1a_64(&[21u8; 64]));
    assert_eq!(hash(&f1, wq), fnv1a_64(&[22u8; 64]));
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
    let default_ranges: Vec<_> = default_plan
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
    let ov = plan_rebalance_stages(&sources, &outs, 40, 4, Some("10,10,10,10")).unwrap();
    let ov_ranges: Vec<_> = ov.iter().map(|p| (p.start_layer, p.end_layer)).collect();
    assert_eq!(ov_ranges, vec![(0, 10), (10, 20), (20, 30), (30, 40)]);
}

#[test]
fn pp4_rebalance_auto_places_non_layer_tensors_and_rejects_stage_corruption() {
    let tmp = TmpGuard::new("pp4_guard");
    let s: Vec<PathBuf> = (0..4).map(|i| tmp.0.join(format!("src_s{i}"))).collect();
    write_stage_dir(&s[0], 4, 0, &[0], true, false, false);
    write_stage_dir(&s[1], 4, 1, &[1, 2, 3], false, false, false);
    write_stage_dir(&s[2], 4, 2, &[4, 5, 6], false, false, false);
    write_stage_dir(&s[3], 4, 3, &[7], false, true, false);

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
        rebalance_onecw_pp4(&mk_req(
            s.clone(),
            out.clone(),
            stage,
            (stage * 2, stage * 2 + 2),
            keep,
        ))
        .unwrap();
        let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
        assert_eq!(f0.has_tensor("embed_tokens.weight"), stage == 0);
        assert_eq!(f0.has_tensor("lm_head.weight"), stage == 3);
        assert_eq!(f0.has_tensor("norm.weight"), stage == 3);
    }

    // Regression (#2015): explicitly copying source 0 (embed_tokens) into stage 1 MUST error.
    let bad_embed =
        rebalance_onecw_pp4(&mk_req(s.clone(), tmp.0.join("bad_s1"), 1, (2, 4), Some(0)))
            .expect_err("copying embed_tokens into pp_stage=1 must fail closed");
    assert!(
        bad_embed.to_string().contains("embed_tokens.weight"),
        "unexpected error: {bad_embed}"
    );

    // Copying final-stage source 3 (lm_head/norm) into non-final stage 2 MUST also error.
    let bad_head = rebalance_onecw_pp4(&mk_req(s, tmp.0.join("bad_s2"), 2, (4, 6), Some(3)))
        .expect_err("copying lm_head/norm into pp_stage=2 must fail closed");
    assert!(
        bad_head.to_string().contains("final-stage tensor"),
        "unexpected error: {bad_head}"
    );
}

#[test]
fn tensor_layer_idx_ignores_sidecar_and_vision_layers() {
    assert_eq!(
        tensor_layer_idx("model.layers.40.self_attn.q_a_proj.weight"),
        Some(40)
    );
    assert_eq!(tensor_layer_idx("layers.0.mlp.gate.weight"), Some(0));
    assert_eq!(
        tensor_layer_idx("dflash2.layers.0.self_attn.q_proj.weight"),
        None
    );
    assert_eq!(tensor_layer_idx("mtp.layers.0.eh_proj.weight"), None);
    assert_eq!(tensor_layer_idx("visual.blocks.3.attn.weight"), None);
}

#[test]
fn routes_loop_gates_and_shards_replicated_tier1_tensors_across_ranks() {
    let tmp = TmpGuard::new("tier1");
    let (s0, s1) = (tmp.0.join("src_s0"), tmp.0.join("src_s1"));
    fs::create_dir_all(&s0).unwrap();
    fs::create_dir_all(&s1).unwrap();
    fs::write(s0.join("config.json"), br#"{"num_hidden_layers":30}"#).unwrap();
    fs::write(s1.join("config.json"), br#"{"num_hidden_layers":30}"#).unwrap();

    let (embed, fc, conv): (Vec<u8>, Vec<u8>, Vec<u8>) = (
        (0u8..32).collect(),
        (100u8..132).collect(),
        (200u8..216).collect(),
    );
    let gate = vec![0x77u8; 16];
    let a_conv = "dflash2.layers.0.attention_conv.kernel_projection.weight";
    let m_conv = "dflash2.layers.0.mlp_conv.kernel_projection.weight";
    for rank in 0..2u32 {
        let mut w0 = mk_writer_pp(&s0, rank, 2, 0, (24, 27), "GlmLoopForConditionalGeneration");
        add_rep(
            &mut w0,
            "model.embed_tokens.weight",
            &embed,
            "fp16",
            vec![4, 4],
        );
        add_rep(
            &mut w0,
            "loop_region_gate_1_0.weight",
            &gate,
            "fp32",
            vec![4],
        );
        add_rep(
            &mut w0,
            "layers.24.attn_norm.weight",
            &gate,
            "fp16",
            vec![8],
        );
        add_rep(
            &mut w0,
            "layers.26.attn_norm.weight",
            &gate,
            "fp16",
            vec![8],
        );
        w0.finish_replicated_phase().unwrap();
        w0.finish().unwrap();

        let mut w1 = mk_writer_pp(&s1, rank, 2, 1, (27, 29), "GlmLoopForConditionalGeneration");
        add_rep(
            &mut w1,
            "dflash2.embed_tokens.weight",
            &embed,
            "fp16",
            vec![4, 4],
        );
        add_rep(&mut w1, "dflash2.fc.weight", &fc, "fp16", vec![2, 8]);
        add_rep(&mut w1, a_conv, &conv, "fp16", vec![4, 2]);
        add_rep(&mut w1, m_conv, &conv, "fp16", vec![4, 2]);
        add_rep(
            &mut w1,
            "layers.27.attn_norm.weight",
            &gate,
            "fp16",
            vec![8],
        );
        w1.finish_replicated_phase().unwrap();
        w1.finish().unwrap();
    }

    // Auto-select must pick s0 for stage 0 (ignoring dflash2.embed_tokens on s1) and s1 for stage 1.
    assert_eq!(
        resolve_rebalance_keep_non_layer_from(&[s1.clone(), s0.clone()], 0, None).unwrap(),
        Some(1)
    );
    assert_eq!(
        resolve_rebalance_keep_non_layer_from(&[s0.clone(), s1.clone()], 1, None).unwrap(),
        Some(1)
    );

    // Layer-26 stage keeps loop_region_gate_* even when keep_non_layer_from is None.
    let out_gate = tmp.0.join("out_gate");
    rebalance_onecw_pp4(&mk_req(
        vec![s0.clone()],
        out_gate.clone(),
        1,
        (25, 28),
        None,
    ))
    .unwrap();
    let g0 = OnecwFile::open(&out_gate.join("rank0.1cw")).unwrap();
    assert!(g0.has_tensor("loop_region_gate_1_0.weight"));
    assert!(!g0.has_tensor("model.embed_tokens.weight"));

    // Non-layer-26 stage omits loop_region_gate_* even when keep_non_layer_from is Some(0).
    let out_ng = tmp.0.join("out_nogate");
    rebalance_onecw_pp4(&mk_req(
        vec![s0.clone()],
        out_ng.clone(),
        0,
        (24, 25),
        Some(0),
    ))
    .unwrap();
    let ng0 = OnecwFile::open(&out_ng.join("rank0.1cw")).unwrap();
    assert!(!ng0.has_tensor("loop_region_gate_1_0.weight"));
    assert!(ng0.has_tensor("model.embed_tokens.weight"));

    // Tier-1 sharding on Stage 0 shards `model.embed_tokens.weight`.
    let out_s0 = tmp.0.join("out_shd_s0");
    let mut s0_req = mk_req(vec![s0.clone()], out_s0.clone(), 0, (24, 26), Some(0));
    s0_req.shard_embed_tokens = true;
    rebalance_onecw_pp4(&s0_req).unwrap();
    let s0_r0 = OnecwFile::open(&out_s0.join("rank0.1cw")).unwrap();
    let s0_r1 = OnecwFile::open(&out_s0.join("rank1.1cw")).unwrap();
    let ek = "model.embed_tokens.weight";
    assert!(!s0_r1.tensor(ek).unwrap().replicated);
    assert_eq!(s0_r1.tensor(ek).unwrap().shape, vec![2, 4]);
    assert_eq!(s0_r0.read_tensor_bytes(ek).unwrap().unwrap(), embed[..16]);
    assert_eq!(s0_r1.read_tensor_bytes(ek).unwrap().unwrap(), embed[16..]);
    assert_eq!(s0_r1.tensor(ek).unwrap().fnv64, fnv1a_64(&embed[16..]));

    // Tier-1 sharding on final Stage 1 keeps & shards `dflash2.embed_tokens`, `dflash2.fc`, and convs.
    let out_s1 = tmp.0.join("out_shd_s1");
    let mut s1_req = mk_req(vec![s0, s1], out_s1.clone(), 1, (26, 28), Some(1));
    s1_req.shard_embed_tokens = true;
    s1_req.shard_dflash2_fc = true;
    s1_req.shard_dflash2_conv = true;
    rebalance_onecw_pp4(&s1_req).unwrap();

    let r0 = OnecwFile::open(&out_s1.join("rank0.1cw")).unwrap();
    let r1 = OnecwFile::open(&out_s1.join("rank1.1cw")).unwrap();
    assert!(r0.has_tensor("loop_region_gate_1_0.weight"));
    let dk = "dflash2.embed_tokens.weight";
    assert!(!r1.tensor(dk).unwrap().replicated);
    assert_eq!(r1.tensor(dk).unwrap().shape, vec![2, 4]);
    assert_eq!(r0.read_tensor_bytes(dk).unwrap().unwrap(), embed[..16]);
    assert_eq!(r1.read_tensor_bytes(dk).unwrap().unwrap(), embed[16..]);
    assert_eq!(r1.tensor(dk).unwrap().fnv64, fnv1a_64(&embed[16..]));
    let fc_r1 = [fc[8..16].to_vec(), fc[24..32].to_vec()].concat();
    let fk = "dflash2.fc.weight";
    assert_eq!(r1.tensor(fk).unwrap().shape, vec![2, 4]);
    assert_eq!(r1.read_tensor_bytes(fk).unwrap().unwrap(), fc_r1);
    assert_eq!(r1.tensor(fk).unwrap().fnv64, fnv1a_64(&fc_r1));
    for ck in [a_conv, m_conv] {
        assert_eq!(r1.tensor(ck).unwrap().shape, vec![2, 2]);
        assert_eq!(r1.read_tensor_bytes(ck).unwrap().unwrap(), conv[8..]);
        assert_eq!(r1.tensor(ck).unwrap().fnv64, fnv1a_64(&conv[8..]));
    }
}
