// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for the analytic MFU estimation model (Issue #2315).

use onecat_models::{MtpRoundInput, StepInput};
use onecat_plan::{EngineConfig, KvCodecKind, ModelConfig, StageLayout};
use serde_json::json;

use crate::request::{CancellationToken, SamplingParams};
use crate::scheduler::ScheduledSeqMeta;

use super::*;

/// Tiny dense FP16 model with hand-computable geometry: 2 KV-attention layers, hidden 64,
/// 4 query / 2 key-value heads of dim 16, dense FFN 128, vocab 1000.
fn dense_model() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 1000,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 4096
    }))
    .expect("dense test config must parse")
}

/// Qwen4-35B-A3B-scale hybrid MoE shapes (same JSON as the plan-crate flag tests).
fn qwen4_model() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }
    }))
    .expect("qwen4 test config must parse")
}

fn engine_cfg(tp: usize, pp: usize, codec: KvCodecKind) -> EngineConfig {
    EngineConfig {
        stage_layout: StageLayout::uniform(tp, pp).expect("test layout"),
        kv_codec: codec,
        ..EngineConfig::default()
    }
}

/// An enabled [`MfuShared`] carrying the estimator for the given topology.
fn shared_with(model: &ModelConfig, tp: usize, pp: usize, codec: KvCodecKind) -> MfuShared {
    let mfu = MfuShared::default();
    mfu.set_estimator(MfuEstimator::new(model, &engine_cfg(tp, pp, codec)));
    mfu
}

/// Minimal varlen step descriptor: cumulative `query_start_loc` over per-sequence query lengths.
fn step_input(q_lens: &[i32], kv_lens: &[i32], pure_decode: bool) -> StepInput {
    let n = q_lens.len();
    let mut qsl = vec![0i32; n + 1];
    for i in 0..n {
        qsl[i + 1] = qsl[i] + q_lens[i];
    }
    let num_tokens: i32 = q_lens.iter().sum();
    StepInput {
        token_ids: vec![0; num_tokens.max(0) as usize],
        positions: (0..num_tokens.max(0)).collect(),
        slot_mapping: vec![0; num_tokens.max(0) as usize],
        block_table: vec![0; n * 4],
        max_blocks_per_seq: 4,
        seq_lens: kv_lens.to_vec(),
        query_start_loc: qsl,
        state_slots: vec![0; n],
        reset_state_slots: Vec::new(),
        logit_token_indices: q_lens
            .iter()
            .scan(0, |end, len| {
                *end += len;
                Some(*end - 1)
            })
            .collect(),
        num_seqs: n as i32,
        num_tokens,
        max_q_len: q_lens.iter().max().copied().unwrap_or(1),
        max_kv_len: kv_lens.iter().max().copied().unwrap_or(1),
        is_pure_decode: pure_decode,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

fn seq_meta(chunk_tokens: usize, produces_output: bool) -> ScheduledSeqMeta {
    ScheduledSeqMeta {
        seq_id: 0,
        seed: 0,
        lora_slot: -1,
        chunk_tokens,
        produces_output,
        sampling: SamplingParams::default(),
        token_mask: None,
        generated_prefix: String::new(),
        jump_forward_tokens: Vec::new(),
        cancel: CancellationToken::new(),
        needs_penalty_seed: false,
    }
}

// Per-GPU constants for `dense_model()` at tp=2, pp=1, FP16 KV, FP16 weights:
//   L_kv=2, d=64, q=2, kv=1, head_dim=16, dense_inter=64, vocab=500,
//   weight_B=2.0, act_B=2.0, kv_B=2.0.
const F_ATTN_PROJ: f64 = 16_384.0 + 8_192.0; // QKV + output projection
const F_SCORES: f64 = 4.0 * 2.0 * 16.0 * 2.0; // 256 / TC unit
const F_FFN: f64 = 6.0 * 64.0 * 64.0 * 2.0; // 49_152 / token
const F_UNEMBED: f64 = 2.0 * 64.0 * 500.0; // 64_000 / logits token
const R_ATTN_W: f64 = (64.0 * 4.0 * 16.0 * 2.0 + 2.0 * 16.0 * 64.0 * 2.0) * 2.0; // 24_576 / step
const R_ATTN_ACTS: f64 = 64.0 * 2.0 * 2.0 + 2.0 * 16.0 * 2.0 * 2.0; // 384 / token
const R_DENSE_W: f64 = 3.0 * 64.0 * 64.0 * 2.0 * 2.0; // 49_152 / step
const R_DENSE_ACTS: f64 = (64.0 + 3.0 * 64.0) * 2.0 * 2.0; // 1_024 / token
const R_KV_DEC: f64 = 2.0 * 1.0 * 16.0 * 2.0 * 2.0; // 128 / decode-TC unit
const R_UNEMBED_W: f64 = 64.0 * 500.0 * 2.0; // 64_000 / step (unembed weights)
const R_UNEMBED_IN: f64 = 64.0 * 2.0; // 128 / logits token (hidden input)
const W_KV: f64 = 2.0 * 1.0 * 16.0 * 2.0 * 2.0; // 128 / token
const W_ATTN: f64 = ((2.0 + 2.0) * 16.0 + 64.0) * 2.0 * 2.0; // 512 / token
const W_DENSE: f64 = (3.0 * 64.0 + 64.0) * 2.0 * 2.0; // 1_024 / token
const W_UNEMBED: f64 = 500.0 * 2.0; // 1_000 / logits token

#[test]
fn dense_prefill_step_matches_hand_computed_constants() {
    let mfu = shared_with(&dense_model(), 2, 1, KvCodecKind::Fp16);
    let input = step_input(&[8], &[8], false);
    let seqs = vec![seq_meta(8, true)];
    record_standard_step(&mfu, &input, &seqs);

    // TC = 8×8 = 64; TC_decode = 0 (no decode tokens); logits = 1 producing + 0 = 1.
    let acc = mfu.snapshot().unwrap();
    let flops = F_ATTN_PROJ * 8.0 + F_SCORES * 64.0 + F_FFN * 8.0 + F_UNEMBED * 1.0;
    let read =
        R_ATTN_W + R_ATTN_ACTS * 8.0 + R_DENSE_W + R_DENSE_ACTS * 8.0 + R_UNEMBED_W + R_UNEMBED_IN;
    let write = (W_KV + W_ATTN) * 8.0 + W_DENSE * 8.0 + W_UNEMBED * 1.0;
    assert_eq!(acc.flops, flops as u64, "flops {}", acc.flops);
    assert_eq!(acc.read_bytes, read as u64, "read {}", acc.read_bytes);
    assert_eq!(acc.write_bytes, write as u64, "write {}", acc.write_bytes);
    // Hand-computed literals (guards against constant typos above).
    assert_eq!(flops as u64, 670_208);
    assert_eq!(read as u64, 149_120);
    assert_eq!(write as u64, 14_312);
}

#[test]
fn qwen4_moe_decode_step_is_order_correct_and_monotonic() {
    let mfu = shared_with(&qwen4_model(), 4, 1, KvCodecKind::Fp16);
    let input = step_input(&[1i32; 8], &[8192i32; 8], true);
    let seqs: Vec<ScheduledSeqMeta> = (0..8).map(|_| seq_meta(1, true)).collect();
    record_standard_step(&mfu, &input, &seqs);

    // 8 decode tokens at ~8K context on TP4: per-GPU FLOPs land in the 1e9..1e11 band
    // (A3B active ≈ 3e9 params → 2·3e9·8 ≈ 4.8e10 engine-wide upper reference).
    let acc = mfu.snapshot().unwrap();
    assert!(
        acc.flops > 1_000_000_000 && acc.flops < 100_000_000_000,
        "flops={}",
        acc.flops
    );
    // Per-step reads: active routed/shared expert weights + decode KV + unembed → GB scale.
    assert!(
        acc.read_bytes > 1_000_000_000 && acc.read_bytes < 100_000_000_000,
        "read={}",
        acc.read_bytes
    );
    assert!(acc.write_bytes < acc.read_bytes);

    // More decode tokens → strictly more work in both terms.
    let mfu16 = shared_with(&qwen4_model(), 4, 1, KvCodecKind::Fp16);
    let input16 = step_input(&[1i32; 16], &[8192i32; 16], true);
    let seqs16: Vec<ScheduledSeqMeta> = (0..16).map(|_| seq_meta(1, true)).collect();
    record_standard_step(&mfu16, &input16, &seqs16);
    let acc16 = mfu16.snapshot().unwrap();
    assert!(acc16.flops > acc.flops);
    assert!(acc16.read_bytes > acc.read_bytes);
}

#[test]
fn mtp_charges_all_target_rows_even_when_drafts_are_rejected() {
    let mfu = shared_with(&dense_model(), 2, 1, KvCodecKind::Fp16);
    let round = MtpRoundInput {
        num_seqs: 1,
        mtp_steps: 1,
        last_accepted_tokens: vec![1],
        base_kv_lens: vec![10],
        verify_slot_mapping: vec![0; 2],
        block_table: vec![0],
        max_blocks_per_seq: 1,
        max_kv_len: 12,
        state_slots: vec![0],
        out_state_slots: vec![0; 2],
        mtp_seq_slots: vec![0],
        materialize_logits: false,
        rope_pos_deltas: Vec::new(),
        draft_sampling: Vec::new(),
        plain: false,
    };
    // No acceptance count is passed to the estimator, even zero acceptance costs K+1 rows.
    record_mtp_round(&mfu, &round);

    // Two verification rows at KV lengths 11 and 12, both requiring the LM head.
    let acc = mfu.snapshot().unwrap();
    let flops = F_ATTN_PROJ * 2.0 + F_SCORES * 23.0 + F_FFN * 2.0 + F_UNEMBED * 2.0;
    let read = R_ATTN_W
        + R_ATTN_ACTS * 2.0
        + R_DENSE_W
        + R_DENSE_ACTS * 2.0
        + R_KV_DEC * 23.0
        + R_UNEMBED_W
        + R_UNEMBED_IN * 2.0;
    let write = (W_KV + W_ATTN) * 2.0 + W_DENSE * 2.0 + W_UNEMBED * 2.0;
    assert_eq!(acc.flops, flops as u64);
    assert_eq!(acc.read_bytes, read as u64);
    assert_eq!(acc.write_bytes, write as u64);
    assert_eq!(flops as u64, 281_344);
    assert_eq!(read as u64, 143_744);
    assert_eq!(write as u64, 5_328);
}

#[test]
fn empty_and_disabled_states_accumulate_nothing() {
    // Disabled estimator: no family export at all (the #1532 registration-gating lesson).
    assert_eq!(MfuShared::default().snapshot(), None);

    let mfu = shared_with(&dense_model(), 2, 1, KvCodecKind::Fp16);
    let input = step_input(&[], &[], false);
    let seqs = vec![];
    record_standard_step(&mfu, &input, &seqs);
    assert_eq!(mfu.snapshot(), Some(MfuCounters::default()));

    let empty_round = MtpRoundInput {
        num_seqs: 0,
        mtp_steps: 0,
        last_accepted_tokens: Vec::new(),
        base_kv_lens: Vec::new(),
        verify_slot_mapping: Vec::new(),
        block_table: Vec::new(),
        max_blocks_per_seq: 0,
        max_kv_len: 0,
        state_slots: Vec::new(),
        out_state_slots: Vec::new(),
        mtp_seq_slots: Vec::new(),
        materialize_logits: false,
        rope_pos_deltas: Vec::new(),
        draft_sampling: Vec::new(),
        plain: false,
    };
    record_mtp_round(&mfu, &empty_round);
    assert_eq!(mfu.snapshot(), Some(MfuCounters::default()));
}

#[test]
fn huge_steps_and_accumulation_never_panic_or_wrap() {
    let est = MfuEstimator::new(&dense_model(), &engine_cfg(2, 1, KvCodecKind::Fp16));
    let mfu = MfuShared::default();

    // Direct saturating path: maximal MfuStep fields cast per-component (every term exceeds
    // u64::MAX and saturates), recorded twice — the cumulative counters must saturate, never
    // wrap around to a small value.
    let huge = MfuStep {
        tokens: u64::MAX,
        token_context_product: u64::MAX,
        decode_context_product: u64::MAX,
        logits_tokens: u64::MAX,
        state_units: u64::MAX,
    };
    let delta = est.step(&huge);
    mfu.set_estimator(est);
    mfu.record(delta);
    mfu.record(delta);
    let acc = mfu.snapshot().unwrap();
    assert_eq!(acc.flops, u64::MAX);
    assert_eq!(acc.read_bytes, u64::MAX);
}

#[test]
fn tp_pp_sharding_and_kv_codec_scale_per_gpu_estimates() {
    let model = dense_model();
    let m1 = shared_with(&model, 1, 1, KvCodecKind::Fp16);
    let m2 = shared_with(&model, 2, 1, KvCodecKind::Fp16);
    let mp = shared_with(&model, 1, 2, KvCodecKind::Fp16);
    let mint8 = shared_with(&model, 2, 1, KvCodecKind::Int8PerTokenHead);

    let input = step_input(&[8], &[8], false);
    let seqs = vec![seq_meta(8, true)];
    record_standard_step(&m1, &input, &seqs);
    record_standard_step(&m2, &input, &seqs);
    record_standard_step(&mp, &input, &seqs);
    let a1 = m1.snapshot().unwrap();
    let a2 = m2.snapshot().unwrap();
    let ap = mp.snapshot().unwrap();

    // TP shards heads/FFN/vocab: strictly less per-GPU work and traffic than TP1.
    assert!(a2.flops < a1.flops);
    assert!(a2.read_bytes < a1.read_bytes);
    // PP halves per-stage layers; unembed stays whole (final stage), so between 1/2× and 1×.
    assert!(ap.flops < a1.flops && ap.flops * 2 > a1.flops);

    // INT8 KV halves cache bytes vs FP16 on a decode step (reads and writes).
    let din = step_input(&[1], &[4096], true);
    let dseqs = vec![seq_meta(1, true)];
    record_standard_step(&m2, &din, &dseqs);
    record_standard_step(&mint8, &din, &dseqs);
    let af16 = m2.snapshot().unwrap();
    let ai8 = mint8.snapshot().unwrap();
    assert!(ai8.read_bytes < af16.read_bytes);
    assert!(ai8.write_bytes < af16.write_bytes);
}

#[test]
fn qwen4_layer_taxonomy_is_family_aware() {
    // The Qwen4 hybrid JSON carries linear-attention layers; the estimator must charge GDN
    // layers separately from KV-attention layers (and the dense fallback must not trigger).
    let model = qwen4_model();
    let est = MfuEstimator::new(&model, &engine_cfg(4, 1, KvCodecKind::Fp16));
    let summary = est.summary();
    assert!(summary.contains("kv_attn="), "{}", summary);
    assert!(summary.contains("gdn="), "{}", summary);
    // MoE family: all-MoE fallback → dense layer count 0, experts charged.
    assert!(summary.contains("moe=40"), "{}", summary);
    assert!(summary.contains("dense=0"), "{}", summary);
    assert!(summary.contains("experts=256"), "{}", summary);
    assert!(summary.contains("top_k=8"), "{}", summary);
}

#[test]
fn decode_charges_one_logit_row_per_sequence() {
    let mfu = shared_with(&dense_model(), 2, 1, KvCodecKind::Fp16);
    let input = step_input(&[1, 1], &[9, 21], true);
    record_standard_step(&mfu, &input, &[seq_meta(1, true), seq_meta(1, true)]);
    let acc = mfu.snapshot().unwrap();
    assert_eq!(acc.flops, 2 * (24_576 + 49_152 + 64_000) + 30 * 256);
    assert_eq!(
        acc.read_bytes,
        24_576 + 49_152 + 64_000 + 2 * (384 + 1024 + 128) + 30 * 128
    );
    assert_eq!(acc.write_bytes, 2 * (128 + 512 + 1024 + 1000));
}

#[test]
fn prefill_uses_dispatched_logit_indices_even_for_mixed_chunks() {
    let mut input = step_input(&[8, 1], &[8, 50], false);
    let run = |input: &StepInput, finished| {
        let mfu = shared_with(&dense_model(), 2, 1, KvCodecKind::Fp16);
        record_standard_step(&mfu, input, &[seq_meta(8, false), seq_meta(1, finished)]);
        mfu.snapshot().unwrap()
    };
    let mixed = run(&input, true);
    input.logit_token_indices.clear();
    let intermediate = run(&input, false);
    assert_eq!(intermediate.read_bytes, 24_576 + 49_152 + 9 * (384 + 1024));
    assert_eq!(mixed.read_bytes - intermediate.read_bytes, 64_000 + 2 * 128);
    assert_eq!(mixed.flops - intermediate.flops, 2 * 64_000);
    assert_eq!(mixed.write_bytes - intermediate.write_bytes, 2 * 1000);
}

#[test]
fn gdn_state_matches_fp32_matrix_per_local_value_head() {
    let est = MfuEstimator::new(&qwen4_model(), &engine_cfg(4, 1, KvCodecKind::Fp16));
    let bytes = 30.0 * 8.0 * 128.0 * 128.0 * 4.0;
    assert_eq!(est.r_gdn_state, bytes);
    assert_eq!(est.w_gdn_state, bytes);
}
