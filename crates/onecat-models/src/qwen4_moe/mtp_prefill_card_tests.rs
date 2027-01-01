// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The draft's prompt pass behind a picture, through a real Qwen4-MoE pack: it has to turn every
//! token as a draft step does, by the position of the token in the picture-aware numbering.

use std::path::PathBuf;

use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DevicePtr, OnecatStream, Session};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};

use crate::{ModelRunner, StepInput};

use crate::blocks::embed_pool::f16_to_f32;
use crate::qwen4_moe::Qwen4MoeRank;
use crate::qwen4_moe::types::Qwen4AttnBlock;

/// Above the index budget, so that the last token scores pages and turns its index query too.
const TOKENS: i32 = 3072;
/// Rotary minus KV position of every token of the prompt "behind a picture".
const SHIFT: i32 = 1000;

/// How a prompt step carries its rotary positions.
#[derive(Clone, Copy)]
enum Rotary {
    /// Text: the KV positions.
    Kv,
    /// A prompt with a picture: [T, H, W] per token, as the scheduler sends it.
    Triples,
    /// The same numbering as one shift per request, as draft steps carry it.
    Delta,
}

/// One prompt of `TOKENS` tokens in state slot `1 + place`, with KV blocks of its own.
fn prompt_step(block_size: i32, place: i32, rotary: Rotary) -> StepInput {
    let blocks = (TOKENS + block_size - 1) / block_size;
    let table: Vec<i32> = (0..blocks).map(|b| 1 + place * blocks + b).collect();
    let token = |p: i32| 1000 + (p * 7919) % 30000;
    let triples = (0..TOKENS).map(|p| [p + SHIFT; 3]).collect();
    StepInput {
        token_ids: (0..TOKENS).map(token).collect(),
        slot_mapping: (0..TOKENS)
            .map(|p| table[(p / block_size) as usize] * block_size + p % block_size)
            .collect(),
        reset_state_slots: vec![1 + place],
        positions: (0..TOKENS).collect(),
        block_table: table,
        max_blocks_per_seq: blocks,
        seq_lens: vec![TOKENS],
        query_start_loc: vec![0, TOKENS],
        state_slots: vec![1 + place],
        logit_token_indices: vec![TOKENS - 1],
        num_seqs: 1,
        num_tokens: TOKENS,
        max_q_len: TOKENS,
        max_kv_len: TOKENS,
        is_pure_decode: false,
        mtp_shifted_tokens: (1..=TOKENS).map(token).collect(),
        mtp_seq_slots: vec![place],
        mtp_produces_output: vec![true],
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: matches!(rotary, Rotary::Triples).then_some(triples),
        rope_pos_deltas: if matches!(rotary, Rotary::Delta) {
            vec![SHIFT]
        } else {
            Vec::new()
        },
        lora_adapter_ids: Vec::new(),
    }
}

/// `bytes` of `buf` from `offset` on, read as FP16.
fn values(buf: &DeviceBuffer, offset: usize, bytes: usize, stream: OnecatStream) -> Vec<f32> {
    let mut out = vec![0u16; bytes / 2];
    ops_mem::memcpy_d2h_slice_async(&mut out, DevicePtr::from_buf_offset(buf, offset), stream)
        .unwrap();
    ops_mem::stream_sync(stream).unwrap();
    out.into_iter().map(f16_to_f32).collect()
}

/// What the draft's prompt pass leaves of one prompt.
struct DraftState {
    k_cache: Vec<f32>,
    index: Vec<f32>,
    /// Hidden state of the output token, which the first draft step goes on from.
    hidden: Vec<f32>,
}

/// The target reads the prompt as a prompt with a picture, the draft's pass then takes its
/// positions from `draft`: the same target output goes into every form.
fn run_prompt(
    runner: &mut Qwen4MoeRank,
    (sess, comm, stream): (&Session, &Comm, OnecatStream),
    target: &StepInput,
    draft: &StepInput,
) -> DraftState {
    runner.prepare_step(sess, target, stream).unwrap();
    runner.two_part.clear();
    runner
        .forward_prepared(sess, Some(comm), target.forward_dims(), None, stream)
        .unwrap();
    runner.prepare_step(sess, draft, stream).unwrap();
    runner
        .mtp_prefill_sync(sess, Some(comm), draft, &[1000], stream)
        .unwrap();
    let mtp = runner.mtp.as_ref().expect("the pack has a draft");
    let Qwen4AttnBlock::FullOrQsa(ref attn) = mtp.shared.layers[0].attn else {
        panic!("draft layer expected FullOrQsa attention");
    };
    let li = attn.kv_layer_idx;
    let arena = &mtp.shared.kv_arena;
    let index_block = runner.shared.qsa_index.block_bytes();
    let (first, blocks) = (draft.block_table[0] as usize, draft.block_table.len());
    let k_block = arena.data_bytes_per_block;
    let seq_bytes = mtp.shared.seq_hidden_dim as usize * 2;
    DraftState {
        k_cache: values(
            &arena.layers[li].k_cache,
            first * k_block,
            blocks * k_block,
            stream,
        ),
        index: values(
            &mtp.shared.k_idx_caches[li],
            first * index_block,
            blocks * index_block,
            stream,
        ),
        hidden: values(
            &mtp.d_seq_hidden,
            draft.mtp_seq_slots[0] as usize * seq_bytes,
            seq_bytes,
            stream,
        ),
    }
}

/// Euclidean distance of `a` from `b`, relative to the length of `b`.
fn distance(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let square = |v: f32| f64::from(v) * f64::from(v);
    let apart: f64 = a.iter().zip(b).map(|(&a, &b)| square(a - b)).sum();
    let length: f64 = b.iter().map(|&b| square(b)).sum();
    assert!(length > 0.0, "nothing was written");
    (apart / length).sqrt() as f32
}

#[test]
#[ignore = "requires two SM70 or SM75 cards and a TP2 Qwen4-MoE pack in ONECAT_TEST_QWEN4_PACK"]
fn draft_prompt_pass_turns_by_the_positions_behind_a_picture() {
    let pack = PathBuf::from(std::env::var("ONECAT_TEST_QWEN4_PACK").expect("pack directory"));
    let cfg = EngineConfig {
        model_path: pack.clone(),
        pack_dir: pack.clone(),
        stage_layout: onecat_plan::StageLayout::uniform(2, 1).unwrap(),
        max_context: 16384,
        max_concurrency: 4,
        prefill_chunk: TOKENS as usize,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let hw = SM70ExecutionPlan::probe_devices(&cfg).unwrap();
    let model_cfg = ModelConfig::from_engine_config(&cfg).unwrap();
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model_cfg).unwrap();
    let sessions: Vec<Session> = (0..2).map(|dev| Session::new(dev).unwrap()).collect();
    let comms = Comm::create_local_p2p(&sessions).unwrap();

    std::thread::scope(|scope| {
        for (rank, (sess, comm)) in sessions.into_iter().zip(comms).enumerate() {
            let (pack, model_cfg, plan) = (&pack, &model_cfg, &plan);
            scope.spawn(move || {
                sess.bind_thread().unwrap();
                let stream = sess.compute_stream();
                let load = LoadOptions {
                    loader_threads: 4,
                    ring_slots: 4,
                    chunk_bytes: 16 * 1024 * 1024,
                    repack_qpn2: false,
                    strict_plan: false,
                    releasable: crate::tensors_freed_after_load(model_cfg),
                    shareable: crate::tensors_kept_once(model_cfg),
                };
                let arena =
                    WeightArena::load_rank(&sess, Some(&comm), pack, rank, 2, &load).unwrap();
                let mut runner = Qwen4MoeRank::new(&sess, arena, model_cfg, plan, rank).unwrap();
                assert!(!runner.shared.qsa_index.mode().is_int8(), "FP16 index rows");
                let on = (&sess, &comm, stream);
                let block_size = plan.block_size as i32;
                let [text, triples, delta] = [Rotary::Kv, Rotary::Triples, Rotary::Delta]
                    .into_iter()
                    .enumerate()
                    .map(|(place, rotary)| {
                        let target = prompt_step(block_size, place as i32, Rotary::Triples);
                        let draft = prompt_step(block_size, place as i32, rotary);
                        run_prompt(&mut runner, on, &target, &draft)
                    })
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap_or_else(|_| panic!("three runs"));
                let parts = [
                    ("K cache", &text.k_cache, &triples.k_cache, &delta.k_cache),
                    ("index rows", &text.index, &triples.index, &delta.index),
                    ("hidden", &text.hidden, &triples.hidden, &delta.hidden),
                ];
                let mut failures = Vec::new();
                for (name, text, triples, delta) in parts {
                    let (same, other) = (distance(triples, delta), distance(text, delta));
                    println!(
                        "rank {rank}, draft {name}: [T,H,W] to shift {same:.5}, KV to shift {other:.5}"
                    );
                    // Both forms of the shifted numbering run through kernels that round
                    // differently. Keys are stored turned by their absolute positions, so those
                    // of the KV run are others. A shift common to all tokens changes no angle
                    // between two of them: the hidden state of the KV run is the same value,
                    // and its distance is what rounding alone moves it.
                    let apart = if name == "hidden" {
                        same > 2.0 * other
                    } else {
                        same * 10.0 >= other
                    };
                    if apart {
                        failures.push(name);
                    }
                }
                assert!(failures.is_empty(), "rank {rank}: {failures:?}");
            });
        }
    });
}
