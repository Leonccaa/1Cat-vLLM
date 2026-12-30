// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

fn array(values: &[i64]) -> Vec<u8> {
    let mut buf = 11u32.to_le_bytes().to_vec();
    buf.extend((values.len() as u64).to_le_bytes());
    buf.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    buf
}

#[test]
fn qwen4_separates_nextn_and_preserves_sharded_iq4_ple() {
    let tmp = TempDirGuard::new("nextn_ple");
    let model = tmp.0.join("test-00001-of-00002.gguf");
    let shard = tmp.0.join("test-00002-of-00002.gguf");
    let out = tmp.0.join("out");
    let u = |n: u32| n.to_le_bytes().to_vec();
    let mult = [23703573157769, 20109073645365, 8052911324071];
    let mut kv = vec![
        ("general.architecture", 8, str_val("qwen4exp")),
        ("qwen4exp.block_count", 4, u(2)),
        ("qwen4exp.nextn_predict_layers", 4, u(1)),
        ("qwen4exp.attention.head_count", 4, u(2)),
        ("qwen4exp.attention.key_length", 4, u(16)),
        ("qwen4exp.hyper_connection.count", 4, u(2)),
        ("qwen4exp.hyper_connection.low_rank", 4, u(8)),
        ("qwen4exp.embedding_length_per_layer_input", 4, u(32)),
        ("qwen4exp.ple.layers", 9, array(&[0])),
        ("qwen4exp.ple.ngram_size", 4, u(3)),
        ("qwen4exp.ple.heads_per_ngram", 4, u(8)),
        ("qwen4exp.ple.conv_kernel", 4, u(4)),
        ("qwen4exp.ple.eos_token_id", 4, u(7)),
        ("qwen4exp.ple.layer_multipliers", 9, array(&mult)),
        (
            "qwen4exp.ple.head_offsets",
            9,
            array(&(0..16).collect::<Vec<_>>()),
        ),
        ("qwen4exp.ple.head_vocab_sizes", 9, array(&[1; 16])),
    ];
    let norm = f32_vec_bytes(&[1.25; 1024]);
    let proj = encode_q8_rows(512, 1024, |_, c| if c < 512 { 2 } else { 4 });
    let small = vec![0; 512 * 32 * 2];
    let gated = vec![0; 512 * 64 * 2];
    let mut specs: Vec<(&str, &[u64], u32, &[u8])> = vec![
        ("token_embd.weight", &[512, 8], 1, &small[..8192]),
        ("output_hc_norm.weight", &[1024], 0, &norm),
        ("output_hc_down.weight", &[1024, 8], 1, &small[..16384]),
        ("output_hc_up.weight", &[8, 1024], 1, &small[..16384]),
        ("blk.0.ple_key.weight", &[512, 1024], 8, &proj),
        (
            "blk.0.ple_value.weight",
            &[512, 512],
            8,
            &proj[..proj.len() / 2],
        ),
        ("blk.0.ple_norm_key.weight", &[1024], 0, &norm),
        ("blk.0.ple_norm_query.weight", &[1024], 0, &norm),
        ("blk.0.ple_norm_conv.weight", &[1024], 0, &norm),
        ("blk.0.ple_conv1d.weight", &[4, 1024], 1, &small[..8192]),
        ("blk.1.hc_attn_norm.weight", &[1024], 0, &norm),
        ("blk.1.hc_attn_up.weight", &[8, 1024], 1, &small[..16384]),
        (
            "blk.1.hc_attn_down_inject.weight",
            &[1024, 10],
            1,
            &small[..20480],
        ),
        ("blk.1.hc_ffn_norm.weight", &[1024], 0, &norm),
        ("blk.1.hc_ffn_up.weight", &[8, 1024], 1, &small[..16384]),
        ("blk.1.hc_ffn_down.weight", &[1024, 8], 1, &small[..16384]),
        ("blk.1.hc_ffn_inject.weight", &[1024, 2], 1, &small[..4096]),
        ("blk.1.nextn.eh_proj.weight", &[1024, 512], 8, &proj),
        ("blk.1.nextn.enorm.weight", &[512], 0, &norm[..2048]),
        ("blk.1.nextn.hnorm.weight", &[1024], 0, &norm),
        ("blk.1.nextn.hc_head_norm.weight", &[1024], 0, &norm),
        (
            "blk.1.nextn.hc_head_down.weight",
            &[1024, 8],
            1,
            &small[..16384],
        ),
        (
            "blk.1.nextn.hc_head_up.weight",
            &[8, 1024],
            1,
            &small[..16384],
        ),
    ];
    let names: Vec<_> = (0..2)
        .flat_map(|i| {
            [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ]
            .map(|s| format!("blk.{i}.{s}.weight"))
        })
        .collect();
    for name in &names {
        if name.ends_with("attn_q.weight") {
            specs.push((name, &[512, 64], 1, &gated));
            continue;
        }
        let shape: &[u64] = if name.contains("output") || name.contains("down") {
            &[32, 512]
        } else {
            &[512, 32]
        };
        specs.push((name, shape, 1, &small));
    }
    let table: Vec<u8> = (0..16 * 18).map(|i| i as u8).collect();
    write_gguf(
        &shard,
        &[],
        &[("per_layer_token_embd.weight", &[32, 16], 20, &table)],
    );
    write_gguf(&model, &kv, &specs);
    let cfg = synthesize_gguf_config_json(&model, 2).unwrap();
    assert_eq!(cfg["num_hidden_layers"], 1);
    assert_eq!(cfg["mtp_num_hidden_layers"], 1);
    assert_eq!(cfg["layer_types"], json!(["full_attention"]));
    assert_eq!(cfg["ple_layer_ids"], json!([1]));
    let summary = pack_gguf_to_onecw(&model, &out, 2, 1, true).unwrap();
    assert!(summary.has_mtp);
    assert_eq!(fs::read(out.join("ple_ngram_gguf.bin")).unwrap(), table);
    let replacement = vec![0; table.len()];
    write_gguf(
        &shard,
        &[],
        &[("per_layer_token_embd.weight", &[32, 16], 20, &replacement)],
    );
    assert!(pack_gguf_to_onecw(&model, &out, 2, 1, true).is_err());
    assert_eq!(fs::read(out.join("ple_ngram_gguf.bin")).unwrap(), table);
    for rank in 0..2 {
        let f = OnecwFile::open(&out.join(format!("rank{rank}.1cw"))).unwrap();
        assert!(!f.tensor_names().iter().any(|n| n.starts_with("layers.1.")));
        assert!(f.has_tensor("mtp.layers.0.self_attn.q_proj.weight"));
        assert!(f.has_tensor("layers.0.ple.key_proj.weight"));
        let read = |name| f.read_tensor_bytes(name).unwrap().unwrap();
        if rank == 0 {
            assert_eq!(read("layers.0.ple.layer_multipliers"), array(&mult)[12..]);
            assert_eq!(
                read("layers.0.ple.meta_i64"),
                array(&[0, 16, 32, 7, 3, 8, 4, 2, 8, 20])[12..]
            );
            for (key, expected) in [
                ("mtp.fc_embedding.weight", 1.0),
                ("mtp.fc_hidden.weight", 2.0),
                ("layers.0.ple.norm_key.weight", 0.25),
                ("mtp.nextn.hnorm.weight", 0.25),
            ] {
                assert!(
                    read(key)
                        .chunks_exact(2)
                        .all(|v| v == f32_to_f16(expected).to_le_bytes())
                );
            }
        } else {
            assert!(
                f.read_tensor_bytes("layers.0.ple.meta_i64")
                    .unwrap()
                    .is_none()
            );
        }
    }
    for (key, invalid) in [
        ("qwen4exp.nextn_predict_layers", u(2)),
        ("qwen4exp.ple.layers", array(&[1])),
        ("qwen4exp.ple.head_offsets", array(&[0; 16])),
        ("qwen4exp.ple.head_vocab_sizes", array(&[2; 16])),
        ("qwen4exp.ple.layer_multipliers", array(&[1, 2])),
    ] {
        let pos = kv.iter().position(|v| v.0 == key).unwrap();
        let valid = std::mem::replace(&mut kv[pos].2, invalid);
        write_gguf(&model, &kv, &specs);
        assert!(synthesize_gguf_config_json(&model, 1).is_err(), "{key}");
        kv[pos].2 = valid;
    }

    let up_pos = specs
        .iter()
        .position(|spec| spec.0 == "output_hc_up.weight")
        .unwrap();
    let valid_up_shape = specs[up_pos].1;
    specs[up_pos].1 = &[16, 512];
    write_gguf(&model, &kv, &specs);
    assert!(synthesize_gguf_config_json(&model, 1).is_err());
    specs[up_pos].1 = valid_up_shape;

    let missing_nextn_hc: Vec<_> = specs
        .iter()
        .copied()
        .filter(|spec| spec.0 != "blk.1.hc_attn_up.weight")
        .collect();
    write_gguf(&model, &kv, &missing_nextn_hc);
    assert!(synthesize_gguf_config_json(&model, 1).is_err());

    write_gguf(
        &shard,
        &[],
        &[("per_layer_token_embd.weight", &[32, 16], 20, &table)],
    );
    let trunk_only: Vec<_> = specs
        .iter()
        .copied()
        .filter(|spec| !spec.0.starts_with("blk.1."))
        .collect();
    write_gguf(&model, &kv, &trunk_only);
    let cfg = synthesize_gguf_config_json(&model, 2).unwrap();
    assert_eq!(cfg["num_hidden_layers"], 1);
    assert!(cfg.get("mtp_num_hidden_layers").is_none());
    assert_eq!(cfg["ple_layer_ids"], json!([1]));

    let out_trunk = tmp.0.join("out-trunk");
    let summary = pack_gguf_to_onecw(&model, &out_trunk, 2, 1, true).unwrap();
    assert!(!summary.has_mtp);
    assert_eq!(
        fs::read(out_trunk.join("ple_ngram_gguf.bin")).unwrap(),
        table
    );
    for rank in 0..2 {
        let f = OnecwFile::open(&out_trunk.join(format!("rank{rank}.1cw"))).unwrap();
        assert!(f.has_tensor("layers.0.self_attn.q_proj.weight"));
        assert!(f.has_tensor("layers.0.ple.key_proj.weight"));
        assert!(
            !f.tensor_names()
                .iter()
                .any(|n| n.starts_with("layers.1.") || n.starts_with("mtp."))
        );
    }
}
