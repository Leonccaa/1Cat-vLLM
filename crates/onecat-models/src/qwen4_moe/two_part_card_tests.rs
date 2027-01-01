// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One prompt pass in two parts against the same prompt in two passes, through a real Qwen4-MoE pack,
//! without and with prefix states saved on the way.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::Ordering;

use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};

use crate::blocks::TwoPartPolicy;
use crate::{ModelRunner, StepInput};

use super::super::Qwen4MoeRank;

const TOKENS: i32 = 1024;
/// Tokens of each sequence after the pass: they read the KV, the recurrent states and the embedding
/// context it left.
const NEXT_TOKENS: i32 = 64;

/// The prompt lengths of the sequences one pass holds. The pass is cut behind token 512: inside the
/// only sequence, inside the second of two, and exactly where the second of two begins.
const CASES: [&[i32]; 3] = [&[TOKENS], &[300, 724], &[512, 512]];

/// The prompt lengths of the sequences of a pass and the rows after which it saves the state of the
/// sequence that is read there.
type SavingPass = (&'static [i32], &'static [i32]);

/// One state near the end, right behind the cut, inside the first part and on the cut; several of one
/// sequence; one or more of several sequences. No two of a sequence lie `NEXT_TOKENS` apart: what is
/// read after the first would end in the second.
const SAVING: [SavingPass; 8] = [
    (&[TOKENS], &[1008]),
    (&[TOKENS], &[516]),
    (&[TOKENS], &[256]),
    (&[TOKENS], &[512]),
    (&[TOKENS], &[256, 768, 960, 1008]),
    (&[TOKENS], &[256, 512, 1008]),
    (&[300, 724], &[256, 1008]),
    (&[200, 312, 512], &[128, 176, 496, 1008]),
];

/// What a prefix slot holds before a run: a part the run has to save and leaves like this was not
/// written.
const UNWRITTEN_BYTE: u8 = 0xA5;
const UNWRITTEN_TOKEN: i64 = -7;

/// Tokens of one sequence of a case, by their positions.
type Chunk = (usize, Range<i32>);

/// The chunks of the sequences that the tokens `range` of the pass over `lengths` consist of.
fn chunks(lengths: &[i32], range: Range<i32>) -> Vec<Chunk> {
    let mut first = 0;
    let mut out = Vec::new();
    for (seq, &len) in lengths.iter().enumerate() {
        let (from, to) = ((range.start - first).max(0), (range.end - first).min(len));
        if from < to {
            out.push((seq, from..to));
        }
        first += len;
    }
    out
}

/// One step over `chunks`. Sequence `seq` takes state slot `1 + place + seq` and KV blocks of its
/// own, so that the same sequences run side by side in two places.
fn prompt_step(block_size: i32, place: i32, chunks: &[Chunk]) -> StepInput {
    let blocks = (TOKENS + NEXT_TOKENS + block_size - 1) / block_size;
    let mut step = StepInput {
        token_ids: Vec::new(),
        slot_mapping: Vec::new(),
        reset_state_slots: Vec::new(),
        positions: Vec::new(),
        block_table: Vec::new(),
        max_blocks_per_seq: blocks,
        seq_lens: Vec::new(),
        query_start_loc: vec![0],
        state_slots: Vec::new(),
        logit_token_indices: Vec::new(),
        num_seqs: chunks.len() as i32,
        num_tokens: 0,
        max_q_len: 0,
        max_kv_len: 0,
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    };
    for (seq, range) in chunks {
        let slot = place + *seq as i32;
        let table: Vec<i32> = (0..blocks).map(|b| 1 + slot * blocks + b).collect();
        // Every sequence has a prompt of its own: KV read from the wrong one changes the result.
        step.token_ids.extend(
            range
                .clone()
                .map(|i| 1000 + (i * 7919 + *seq as i32 * 104_729) % 30000),
        );
        step.slot_mapping.extend(
            range
                .clone()
                .map(|p| table[(p / block_size) as usize] * block_size + p % block_size),
        );
        step.positions.extend(range.clone());
        step.block_table.extend(table);
        step.seq_lens.push(range.end);
        step.state_slots.push(1 + slot);
        if range.start == 0 {
            step.reset_state_slots.push(1 + slot);
        }
        step.num_tokens += range.end - range.start;
        step.query_start_loc.push(step.num_tokens);
        step.logit_token_indices.push(step.num_tokens - 1);
        step.max_q_len = step.max_q_len.max(range.end - range.start);
        step.max_kv_len = step.max_kv_len.max(range.end);
    }
    step
}

/// Runs one step and appends its final hidden states to `out`. When the pass was split, which
/// `split` allows, returns the length of the first part and the first sequence of the later one.
fn run_pass(
    runner: &mut Qwen4MoeRank,
    (sess, comm, stream): (&Session, &Comm, OnecatStream),
    step: &StepInput,
    split: bool,
    saves: &[(i32, i32, i32)],
    out: &mut Vec<u16>,
) -> Option<(i32, i32)> {
    runner.prepare_step(sess, step, stream).unwrap();
    if !split {
        runner.two_part.clear();
    }
    runner.plan_split_saves(saves, step).unwrap();
    let hidden = runner.shared.hidden_size;
    let policy = TwoPartPolicy::PcieOnly;
    let meta = &runner.two_part.meta;
    let plan = meta.try_plan(Some(comm), policy, 2, step.num_tokens, hidden, &[]);
    runner
        .forward_prepared(sess, Some(comm), step.forward_dims(), None, stream)
        .unwrap();
    let mut rows = vec![0u16; (step.num_tokens * hidden) as usize];
    runner
        .scratch
        .d_hidden
        .copy_to_host_slice(&mut rows, stream)
        .unwrap();
    ops_mem::stream_sync(stream).unwrap();
    out.extend(rows);
    plan.map(|p| (p.part_a.num_tokens, p.part_b.seq_offset))
}

/// The bytes of one slot of a per-slot buffer.
fn slot_bytes(buf: &DeviceBuffer, slot: usize, bytes: usize, stream: OnecatStream) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    ops_mem::memcpy_d2h_slice_async(
        &mut out,
        DevicePtr::from_buf_offset(buf, slot * bytes),
        stream,
    )
    .unwrap();
    ops_mem::stream_sync(stream).unwrap();
    out
}

/// Everything a state slot holds, by name. `slot` is the scheduler's number, `physical` the slot of
/// the recurrent pool behind it.
fn slot_state(
    runner: &Qwen4MoeRank,
    slot: usize,
    physical: usize,
    stream: OnecatStream,
) -> Vec<(String, Vec<u8>)> {
    let sh = &runner.shared;
    let pool = &sh.gdn_pool;
    let mut out = Vec::new();
    for (i, layer) in pool.layers.iter().enumerate() {
        let conv = slot_bytes(&layer.conv_state, physical, pool.conv_slot_bytes, stream);
        out.push((format!("gdn conv {i}"), conv));
        let ssm = slot_bytes(&layer.ssm_state, physical, pool.ssm_slot_bytes, stream);
        out.push((format!("gdn ssm {i}"), ssm));
    }
    for (i, ring) in sh.qsa_raw_k_rings.iter().enumerate() {
        let k = slot_bytes(ring, slot, sh.qsa_ring_slot_bytes, stream);
        out.push((format!("qsa ring {i}"), k));
    }
    for (i, ring) in sh.mtp.iter().flat_map(|m| &m.qsa_raw_k_rings).enumerate() {
        let k = slot_bytes(ring, slot, sh.qsa_ring_slot_bytes, stream);
        out.push((format!("mtp qsa ring {i}"), k));
    }
    let ple = sh.ple.as_ref().expect("Qwen4 has a per-layer embedding");
    let conv = slot_bytes(&ple.conv_state, slot, ple.conv_slot_bytes, stream);
    out.push(("ple conv".to_string(), conv));
    let ctx = &ple.ngram_ctx[slot];
    let ctx: Vec<u8> = ctx
        .iter()
        .flat_map(|c| c.load(Ordering::Relaxed).to_le_bytes())
        .collect();
    out.push(("ple ngram context".to_string(), ctx));
    out
}

/// Overwrites everything a prefix slot holds, so that nothing an earlier run left there can stand in
/// for a save.
fn spoil_slot(runner: &Qwen4MoeRank, slot: usize, physical: usize, stream: OnecatStream) {
    let sh = &runner.shared;
    let pool = &sh.gdn_pool;
    let ple = sh.ple.as_ref().expect("Qwen4 has a per-layer embedding");
    let fill = |buf: &DeviceBuffer, slot: usize, bytes: usize| {
        let dst = DeviceMutPtr::from_buf_offset(buf, slot * bytes);
        ops_mem::memcpy_h2d_slice_async(dst, &vec![UNWRITTEN_BYTE; bytes], stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
    };
    for layer in &pool.layers {
        fill(&layer.conv_state, physical, pool.conv_slot_bytes);
        fill(&layer.ssm_state, physical, pool.ssm_slot_bytes);
    }
    let mtp_rings = sh.mtp.iter().flat_map(|m| &m.qsa_raw_k_rings);
    for ring in sh.qsa_raw_k_rings.iter().chain(mtp_rings) {
        fill(ring, slot, sh.qsa_ring_slot_bytes);
    }
    fill(&ple.conv_state, slot, ple.conv_slot_bytes);
    ple.set_ctx(slot as i32, [UNWRITTEN_TOKEN; 2]);
}

/// The recurrent parts of a saved state that no run has written. The QSA rings are not saved on the
/// way through a pass.
fn unwritten(state: &[(String, Vec<u8>)]) -> Vec<&str> {
    let token = UNWRITTEN_TOKEN.to_le_bytes();
    state
        .iter()
        .filter(|(name, bytes)| {
            if name == "ple ngram context" {
                bytes.chunks_exact(8).any(|c| c == token)
            } else {
                recurrent(name) && bytes.iter().all(|&b| b == UNWRITTEN_BYTE)
            }
        })
        .map(|(name, _)| name.as_str())
        .collect()
}

/// Whether a state part is one a pass has to save on its way.
fn recurrent(name: &str) -> bool {
    name.starts_with("gdn") || name.starts_with("ple")
}

/// Names of the state parts that differ.
fn differing(a: &[(String, Vec<u8>)], b: &[(String, Vec<u8>)]) -> Vec<String> {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(a, b)| a.1 != b.1)
        .map(|(a, _)| a.0.clone())
        .collect()
}

/// What one run over the prompts with saved states leaves behind.
struct Saved {
    /// Hidden states of the pass, then of the passes that go on from each saved state.
    pass: Vec<u16>,
    resumed: Vec<u16>,
    /// The saved states, then those the sequences end with.
    states: Vec<Vec<(String, Vec<u8>)>>,
    prepared: Option<(i32, [usize; 2])>,
}

/// How a run reads the prompts.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Reading {
    /// One step, split where the runner allows it.
    TwoParts,
    /// One step over the whole pass.
    Whole,
    /// Two steps cut behind token 512, each saving the states inside it and at its end.
    Chunks,
    /// A step up to each saved state, which is copied behind it, as without saves inside a pass.
    Cuts,
}

/// Reads the prompts in the state slots from `1 + place` on, saves the states into the prefix slots
/// from `prefix` on, then restores each and reads the tokens that follow it.
fn run_saved(
    runner: &mut Qwen4MoeRank,
    on: (&Session, &Comm, OnecatStream),
    block_size: i32,
    place: i32,
    prefix: i32,
    (lengths, rows): SavingPass,
    reading: Reading,
) -> Saved {
    let stream = on.2;
    // Per save its slots, its row in the pass, and its sequence with the tokens read of it.
    let saves: Vec<_> = (prefix..)
        .zip(rows)
        .map(|(dst, &row)| {
            let (seq, read) = chunks(lengths, 0..row).pop().unwrap();
            (1 + place + seq as i32, dst, row, seq, read.end)
        })
        .collect();
    // An active slot has a physical one only from the first step of its sequence on.
    let physical = |runner: &Qwen4MoeRank, slot: i32| {
        let physical = runner.shared.gdn_pool.translate_slot(slot);
        usize::try_from(physical).expect("a slot in use")
    };
    for &(_, dst, ..) in &saves {
        spoil_slot(runner, dst as usize, physical(runner, dst), stream);
    }
    let mut stops: Vec<i32> = match reading {
        Reading::TwoParts | Reading::Whole => Vec::new(),
        Reading::Chunks => vec![512],
        Reading::Cuts => rows.to_vec(),
    };
    stops.push(TOKENS);
    let (mut pass, mut prepared, mut from) = (Vec::new(), None, 0);
    for to in stops {
        let step = prompt_step(block_size, place, &chunks(lengths, from..to));
        let ends = |row: i32| row == to;
        let inside: Vec<_> = saves
            .iter()
            .filter(|s| from < s.2 && s.2 < to)
            .map(|&(src, dst, row, ..)| (src, dst, row - from))
            .collect();
        let split = reading == Reading::TwoParts;
        run_pass(runner, on, &step, split, &inside, &mut pass);
        prepared = runner.two_part.prepared;
        let behind: Vec<_> = saves
            .iter()
            .filter(|s| ends(s.2))
            .map(|&(src, dst, ..)| (src, dst))
            .collect();
        runner.save_gdn_states(&behind, stream).unwrap();
        from = to;
    }
    let mut states = Vec::new();
    for &(_, dst, row, ..) in &saves {
        let saved = slot_state(runner, dst as usize, physical(runner, dst), stream);
        let left = unwritten(&saved);
        assert!(left.is_empty(), "save after {row}: not written: {left:?}");
        states.push(saved);
    }
    for seq in 0..lengths.len() as i32 {
        let active = 1 + place + seq;
        let at = physical(runner, active);
        states.push(slot_state(runner, active as usize, at, stream));
    }
    let mut resumed = Vec::new();
    for (&(src, dst, _, seq, read), saved) in saves.iter().zip(&states) {
        let device = |name: &String| recurrent(name) && name != "ple ngram context";
        let at = physical(runner, src);
        let before = slot_state(runner, src as usize, at, stream);
        runner.restore_gdn_states(&[(dst, src)], stream).unwrap();
        let restored = slot_state(runner, src as usize, at, stream);
        // The restore brought the saved recurrent state back, what ran before had left another one.
        assert!(!differing(saved, &restored).iter().any(device));
        assert!(differing(saved, &before).iter().any(device));
        let step = prompt_step(block_size, place, &[(seq, read..read + NEXT_TOKENS)]);
        run_pass(runner, on, &step, false, &[], &mut resumed);
    }
    Saved {
        pass,
        resumed,
        states,
        prepared,
    }
}

/// How two runs differ: whether the hidden states are equal, those of the resumed passes too, and the
/// recurrent state parts that are not.
fn compare(a: &Saved, b: &Saved) -> (bool, bool, Vec<String>) {
    let states = a.states.iter().zip(&b.states).enumerate();
    let parts = states.flat_map(|(n, (a, b))| {
        let names = differing(a, b).into_iter().filter(|name| recurrent(name));
        names.map(move |name| format!("{n}: {name}"))
    });
    (a.pass == b.pass, a.resumed == b.resumed, parts.collect())
}

/// States saved on the way through a split pass, by either part and at the cut, are the ones two
/// consecutive chunks save, and so is everything read after them.
fn saved_states(
    runner: &mut Qwen4MoeRank,
    on: (&Session, &Comm, OnecatStream),
    block_size: i32,
    rank: usize,
    failures: &mut Vec<String>,
) {
    // Every run overwrites its prefix slots first.
    let prefix = (runner.shared.gdn_pool.usable_slots + 1) as i32;
    for case in SAVING {
        let rows = case.1;
        let got = run_saved(runner, on, block_size, 0, prefix, case, Reading::TwoParts);
        // A part that saves runs its recurrent steps up to each state and then to its end.
        let steps = |from: i32, to: i32| {
            let inside: Vec<_> = rows.iter().filter(|&&r| from < r && r <= to).collect();
            inside.len() + usize::from(inside.last().is_some_and(|&&r| r < to))
        };
        let expected = Some((512, [steps(0, 512), steps(512, TOKENS)]));
        if got.prepared != expected {
            failures.push(format!("{case:?}: prepared {:?}", got.prepared));
        }
        for reading in [Reading::Chunks, Reading::Whole, Reading::Cuts] {
            let want = run_saved(runner, on, block_size, 3, prefix, case, reading);
            let (pass, resumed, parts) = compare(&got, &want);
            println!(
                "rank {rank}, {case:?}, two parts against {reading:?}: hidden equal {pass}, resumed equal {resumed}, {} of {} state parts differ",
                parts.len(),
                got.states
                    .iter()
                    .flatten()
                    .filter(|p| recurrent(&p.0))
                    .count()
            );
            // For the record only: kernels may round differently for passes of other shapes.
            if reading == Reading::Chunks && !(pass && resumed && parts.is_empty()) {
                failures.push(format!("{case:?}: differs from {reading:?} in {parts:?}"));
            }
        }
        let whole = run_saved(runner, on, block_size, 0, prefix, case, Reading::Whole);
        let cuts = run_saved(runner, on, block_size, 3, prefix, case, Reading::Cuts);
        let (pass, resumed, parts) = compare(&whole, &cuts);
        println!(
            "rank {rank}, {case:?}, Whole against Cuts: hidden equal {pass}, resumed equal {resumed}, {} state parts differ",
            parts.len()
        );
    }
}

/// The parts of a split pass are two consecutive prompt chunks, interleaved layer by layer. Running
/// the chunks one after the other calls the same kernels with the same shapes, so every hidden state
/// has to come out bit for bit, and so do those of the tokens that follow.
#[test]
#[ignore = "requires two SM70 or SM75 cards and a TP2 Qwen4-MoE pack in ONECAT_TEST_QWEN4_PACK"]
fn two_parts_leave_the_hidden_states_of_two_consecutive_passes() {
    let pack = PathBuf::from(std::env::var("ONECAT_TEST_QWEN4_PACK").expect("pack directory"));
    let cfg = EngineConfig {
        model_path: pack.clone(),
        pack_dir: pack.clone(),
        stage_layout: onecat_plan::StageLayout::uniform(2, 1).unwrap(),
        max_context: 16384,
        max_concurrency: 8,
        prefill_chunk: TOKENS as usize,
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
                let on = (&sess, &comm, stream);
                let block_size = plan.block_size as i32;
                let hidden = runner.shared.hidden_size as usize;
                let mut failures = Vec::new();
                // Without a slot for each state of a pass the run must not start.
                let prefix_slots = runner.num_gdn_prefix_slots();
                println!("rank {rank}: {prefix_slots} prefix state slots");
                assert!(prefix_slots >= 4, "rank {rank}: {prefix_slots} prefix state slots");

                for lengths in CASES {
                    // The split run has slots 1 and 2, the run in passes 3 and 4; every case resets them.
                    let (split_place, passes_place) = (0, 2);
                    let next: Vec<Chunk> = lengths
                        .iter()
                        .enumerate()
                        .map(|(seq, &len)| (seq, len..len + NEXT_TOKENS))
                        .collect();

                    let mut split = Vec::new();
                    let step = prompt_step(block_size, split_place, &chunks(lengths, 0..TOKENS));
                    let (cut, later_seq) = run_pass(&mut runner, on, &step, true, &[], &mut split)
                        .expect("this transport splits the pass");
                    assert_eq!((cut, later_seq), (512, lengths.len() as i32 - 1));
                    let step = prompt_step(block_size, split_place, &next);
                    run_pass(&mut runner, on, &step, false, &[], &mut split);

                    let mut passes = Vec::new();
                    let ahead = [chunks(lengths, 0..cut), chunks(lengths, cut..TOKENS)];
                    for part in ahead.iter().chain([&next]) {
                        let step = prompt_step(block_size, passes_place, part);
                        let cut = run_pass(&mut runner, on, &step, false, &[], &mut passes);
                        assert!(cut.is_none());
                    }

                    let rows = split.chunks_exact(hidden).zip(passes.chunks_exact(hidden));
                    let wrong: Vec<usize> = rows
                        .enumerate()
                        .filter_map(|(row, (a, b))| (a != b).then_some(row))
                        .collect();
                    let total = split.len() / hidden;
                    assert_eq!(split.len(), passes.len());
                    match wrong.first() {
                        Some(first) => failures.push(format!(
                            "sequences {lengths:?}: {} of {total} rows differ, the first is row {first}",
                            wrong.len()
                        )),
                        None => println!("rank {rank}, sequences {lengths:?}: {total} rows equal"),
                    }
                }
                saved_states(&mut runner, on, block_size, rank, &mut failures);
                assert!(failures.is_empty(), "rank {rank}: {failures:#?}");
            });
        }
    });
}
