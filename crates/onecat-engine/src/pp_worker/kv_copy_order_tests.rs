// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — The coordinator against a last stage without cards that keeps the token written
// at every position of every physical KV block. Each sequence has a fixed text the stage reads from,
// so every step can check that the blocks of its sequences still hold their own tokens.

use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use anyhow::{Context, Result, ensure};
use onecat_kv::{StateL2DemoteOp, StateL2PromoteOp};
use onecat_models::StepInput;
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;

use super::*;
use crate::pp_worker::wire::{
    PrefixControlDelta, REPLY_STATUS_ERR, STEP_MODE_PREFILL_DSPARK, STEP_MODE_VERIFY6_DSPARK,
};

pub(super) const BLOCK_SIZE: usize = 16;
const STAGING_BASE: i32 = 10_000;
const END_TOKEN: i32 = 1;

/// Token of the sequence in `slot` at position `pos`; the one in slot 0 ends at position `end`.
fn text(slot: i32, pos: i32, end: i32) -> i32 {
    if slot == 0 && pos == end {
        END_TOKEN
    } else {
        1000 * (slot + 1) + pos
    }
}

/// The host state copies of one frame.
pub(super) type StateOps = (Vec<StateL2DemoteOp>, Vec<StateL2PromoteOp>);

pub(super) struct Stage {
    /// The host state copies received, in order: `(step offset of their frame, copies)`.
    pub(super) state_ops: Vec<(u64, StateOps)>,
    /// Frames received.
    pub(super) frames: usize,
    /// Where the sequence in slot 0 ends.
    end: i32,
    kv: HashMap<i32, [i32; BLOCK_SIZE]>,
    /// Every copy received: `(step offset of its frame, source, destination)`.
    copies: Vec<(u64, i32, i32)>,
}

impl Stage {
    /// The copies ahead of a step. The kernel runs all pairs at once, so no block may be the
    /// destination of two.
    fn copy_kv_blocks(&mut self, frame: &PpWireFrame) -> Result<()> {
        let mut copied = HashMap::new();
        for (&src, &dst) in frame.kv_copy_src.iter().zip(&frame.kv_copy_dst) {
            let block = self.kv.get(&src).copied();
            let block = block.with_context(|| format!("copy from the unwritten block {src}"))?;
            ensure!(
                copied.insert(dst, block).is_none(),
                "two copies into block {dst} in one frame"
            );
            self.copies.push((frame.step.step_offset, src, dst));
        }
        self.kv.extend(copied);
        Ok(())
    }

    /// Checks the KV of the sequences of the step up to their first token, writes the tokens of the
    /// step and accepts every draft.
    fn step(&mut self, frame: &PpWireFrame) -> Result<StageStepReply> {
        self.frames += 1;
        for delta in &frame.prefix_deltas {
            if let PrefixControlDelta::StateTier(ops) = delta {
                let ops = (ops.demotes.clone(), ops.promotes.clone());
                self.state_ops.push((frame.step.step_offset, ops));
            }
        }
        self.copy_kv_blocks(frame)?;
        let input = &frame.step.input;
        let stride = input.max_blocks_per_seq as usize;
        let (mut counts, mut tokens, mut drafts) = (Vec::new(), Vec::new(), Vec::new());
        for (s, &slot) in input.state_slots.iter().enumerate() {
            let row = &input.block_table[s * stride..(s + 1) * stride];
            let (from, to) = (
                input.query_start_loc[s] as usize,
                input.query_start_loc[s + 1] as usize,
            );
            for pos in 0..input.positions[from] {
                let block = row[pos as usize / BLOCK_SIZE];
                let held = self.kv.get(&block).map(|b| b[pos as usize % BLOCK_SIZE]);
                let token = text(slot, pos, self.end);
                ensure!(
                    held == Some(token),
                    "slot {slot}: block {block} holds {held:?} at position {pos}, not {token}"
                );
            }
            for i in from..to {
                let pos = input.positions[i] as usize;
                let block = self.kv.entry(row[pos / BLOCK_SIZE]);
                block.or_insert([-1; BLOCK_SIZE])[pos % BLOCK_SIZE] = input.token_ids[i];
            }
            let answers = if frame.mode == STEP_MODE_VERIFY6_DSPARK {
                &input.positions[from..to]
            } else {
                &input.positions[to - 1..to]
            };
            counts.push(answers.len() as i32);
            tokens.extend(answers.iter().map(|&pos| text(slot, pos + 1, self.end)));
            let last = input.positions[to - 1] + 1;
            drafts.extend((1..=DSPARK_BLOCK_SIZE as i32).map(|d| text(slot, last + d, self.end)));
        }
        let logprobs = Vec::new();
        Ok(match frame.mode {
            STEP_MODE_VERIFY6_DSPARK => StageStepReply::Verify6Dspark {
                accepted_counts: counts,
                accepted_tokens: tokens,
                new_drafts: drafts,
                logprobs,
            },
            STEP_MODE_PREFILL_DSPARK => StageStepReply::PrefillDspark {
                tokens,
                drafts,
                logprobs,
            },
            _ => StageStepReply::Standard { tokens, logprobs },
        })
    }
}

fn serve(mut sock: TcpStream, stage: &Mutex<Stage>) -> Result<()> {
    let mut block_tables = SlotBlockTableSync::default();
    loop {
        let (tag, payload) = read_frame(&mut sock)?;
        if tag != TAG_STEP {
            return Ok(());
        }
        let (mut frame, deltas) = PpWireFrame::decode_with_bt_deltas(&payload)?;
        block_tables.apply_or_record(&mut frame.step.input, &deltas, BLOCK_SIZE)?;
        let reply = stage
            .lock()
            .map_err(|_| anyhow::anyhow!("simulated stage poisoned"))?
            .step(&frame);
        let bytes = match reply {
            Ok(reply) => reply.encode_tagged(frame.micro_batch_id),
            Err(error) => {
                let message = format!("{error:#}");
                let mut w = WireWriter::with_capacity(8 + message.len());
                w.u8(REPLY_STATUS_ERR);
                w.u32(message.len() as u32);
                w.buf.extend_from_slice(message.as_bytes());
                w.buf
            }
        };
        write_frame(&mut sock, TAG_TOKENS, &bytes)?;
    }
}

pub(super) struct Cluster {
    pub(super) coord: PpCoordinator,
    pub(super) stage: Arc<Mutex<Stage>>,
    /// Host state copies the scheduler hands over with the next step.
    pub(super) state_ops: StateOps,
    end: i32,
    step_offset: u64,
    /// Position of the next input token per slot.
    next: HashMap<i32, i32>,
    /// Blocks a sequence got from another one instead of its own: `(slot, index) -> block`.
    moved_blocks: HashMap<(i32, usize), i32>,
}

impl Cluster {
    pub(super) fn new(end: i32) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let sock = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (peer, _) = listener.accept().unwrap();
        let stage = Arc::new(Mutex::new(Stage {
            end,
            state_ops: Vec::new(),
            frames: 0,
            kv: HashMap::new(),
            copies: Vec::new(),
        }));
        let served = Arc::clone(&stage);
        // The thread ends with the coordinator's socket.
        thread::spawn(move || {
            let _ = serve(peer, &served);
        });
        let coord = PpCoordinator {
            stage0_pool: LocalPpStagePool::simulated(),
            peer_streams: vec![sock],
            pp_size: 3,
            interactive_pp: true,
            prices: Default::default(),
            dcp_size: 1,
            vocab_size: 1 << 20,
            block_size: BLOCK_SIZE,
            graph_max_kv_len: 1 << 20,
            captured_buckets: vec![1, 2, 4],
            captured_verify_shapes: Vec::new(),
            dspark_enabled: true,
            spec_dynamic: false,
            adaptive_verify: AdaptiveVerifyController::default(),
            staging_base: STAGING_BASE,
            staging_per_slot: STAGING_BLOCKS_PER_SLOT,
            spec_slots: vec![SpecSlotState::default(); 4],
            in_flight: VecDeque::new(),
            in_flight_prefill_replies: 0,
            in_flight_prefill_slots: Vec::new(),
            uses_looped_pp: false,
            loop_b_pending: false,
            maintenance: FrameMaintenance::default(),
            radix_tracker: DistributedRadixTracker::new(BLOCK_SIZE),
            bt_tx_sync: SlotBlockTableSync::default(),
            suffix_drafter: crate::pp_worker::suffix_draft::HybridSuffixDrafter::new(false, 4),
            dspark_rounds: 0,
            dspark_accepted_tokens: 0,
            _dma_latency_guard: CpuDmaLatencyGuard::acquire_zero_latency(),
            shutdown_sent: false,
        };
        Self {
            coord,
            stage,
            state_ops: StateOps::default(),
            end,
            step_offset: 0,
            next: HashMap::new(),
            moved_blocks: HashMap::new(),
        }
    }

    /// The physical block `index` of the sequence in `slot`.
    fn block(&self, slot: i32, index: usize) -> i32 {
        let own = slot * 100 + index as i32;
        *self.moved_blocks.get(&(slot, index)).unwrap_or(&own)
    }

    /// Feeds each slot its text up to and including `ends`, from position `starts` on.
    fn step(&mut self, slots: &[i32], starts: &[i32], ends: &[i32], decode: bool) {
        let seq_lens: Vec<i32> = ends.iter().map(|end| end + 1).collect();
        let known = |len: i32| (len as usize).div_ceil(BLOCK_SIZE);
        let stride = seq_lens.iter().map(|&len| known(len)).max().unwrap();
        let (mut token_ids, mut positions, mut query_start_loc) = (vec![], vec![], vec![0]);
        let mut block_table = vec![-1; slots.len() * stride];
        for (s, &slot) in slots.iter().enumerate() {
            for pos in starts[s]..=ends[s] {
                token_ids.push(text(slot, pos, self.end));
                positions.push(pos);
            }
            query_start_loc.push(positions.len() as i32);
            for i in 0..known(seq_lens[s]) {
                block_table[s * stride + i] = self.block(slot, i);
            }
        }
        let num_tokens = positions.len() as i32;
        self.step_offset += 1;
        let (demotes, promotes) = std::mem::take(&mut self.state_ops);
        self.coord.queue_state_tier_ops(demotes, promotes);
        let step = PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: stride as i32,
                max_kv_len: seq_lens.iter().copied().max().unwrap(),
                seq_lens,
                logit_token_indices: query_start_loc[1..].iter().map(|&end| end - 1).collect(),
                query_start_loc,
                state_slots: slots.to_vec(),
                reset_state_slots: if decode { Vec::new() } else { slots.to_vec() },
                num_seqs: slots.len() as i32,
                num_tokens,
                max_q_len: if decode { 1 } else { num_tokens },
                is_pure_decode: decode,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: None,
            temperatures: Vec::new(),
            top_ps: Vec::new(),
            top_ks: Vec::new(),
            min_ps: Vec::new(),
            repetition_penalties: Vec::new(),
            presence_penalties: Vec::new(),
            frequency_penalties: Vec::new(),
            logit_bias: Vec::new(),
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds: Vec::new(),
            all_greedy: true,
            seeds: vec![0; slots.len()],
            step_offset: self.step_offset,
        };
        let result = self
            .coord
            .execute_step_multi(Arc::new(step), true, &[], &[])
            .unwrap();
        for ((&slot, &end), accepted) in slots.iter().zip(ends).zip(&result.accepted_per_seq) {
            self.next.insert(slot, end + accepted.len() as i32);
        }
    }

    pub(super) fn prefill(&mut self, slot: i32, tokens: i32) {
        self.step(&[slot], &[0], &[tokens - 1], false);
    }

    pub(super) fn decode(&mut self, slots: &[i32]) {
        let at: Vec<i32> = slots.iter().map(|slot| self.next[slot]).collect();
        self.step(slots, &at, &at, true);
    }
}

#[derive(Clone, Copy, Debug)]
enum Ending {
    /// The sequence outputs its end token at this position.
    EndToken(i32),
    /// A prompt of `prompt` tokens fills the context of `limit` tokens.
    ContextLimit { prompt: i32, limit: i32 },
}

#[derive(Clone, Copy, Debug)]
enum NextOwner {
    /// The other running sequence; the new request arrives after this many of its steps.
    Survivor { steps_before_request: usize },
    /// The new request, which arrives at once.
    NewRequest,
}

const NEXT_OWNERS: [NextOwner; 3] = [
    NextOwner::NewRequest,
    NextOwner::Survivor {
        steps_before_request: 0,
    },
    NextOwner::Survivor {
        steps_before_request: 8,
    },
];

// A sequence ends in a round that crossed into a new block ahead of the scheduler: the copy of its
// staging block has no round of its own to travel with. Whoever gets the block next, no late copy
// may touch what it wrote there.

#[test]
fn a_block_freed_by_an_end_token_keeps_the_kv_of_its_next_owner() {
    let endings: Vec<Ending> = (18..66).map(Ending::EndToken).collect();
    hand_blocks_over(&endings);
}

#[test]
fn a_block_freed_at_the_context_limit_keeps_the_kv_of_its_next_owner() {
    let endings: Vec<Ending> = (193..=208)
        .flat_map(|limit| (176..192).map(move |prompt| Ending::ContextLimit { prompt, limit }))
        .collect();
    hand_blocks_over(&endings);
}

/// Every ending with every next owner and in both orders of the replies.
fn hand_blocks_over(endings: &[Ending]) {
    for owner in NEXT_OWNERS {
        let mut late_copies = 0;
        for &ending in endings {
            for slots in [[0, 1], [1, 0]] {
                late_copies += usize::from(hand_a_block_over(ending, &slots, owner));
            }
        }
        assert!(late_copies > 0, "{owner:?}: no block had a copy waiting");
    }
}

/// Returns whether the ended sequence left a copy into the block it hands over.
fn hand_a_block_over(ending: Ending, slots: &[i32; 2], owner: NextOwner) -> bool {
    let (mut cluster, prompt, end) = match ending {
        Ending::EndToken(end) => (Cluster::new(end), 11, end),
        Ending::ContextLimit { prompt, limit } => {
            let mut cluster = Cluster::new(i32::MAX);
            cluster.coord.graph_max_kv_len = limit;
            (cluster, prompt, limit)
        }
    };
    cluster.prefill(0, prompt);
    cluster.prefill(1, 9);
    let mut last_known = [0; 2];
    while cluster.next[&0] < end {
        for (slot, known) in last_known.iter_mut().enumerate() {
            *known = (cluster.next[&(slot as i32)] as usize + 1).div_ceil(BLOCK_SIZE);
        }
        cluster.decode(slots);
    }
    let last_step = cluster.step_offset;
    // The pool hands out the block freed last first.
    let block = cluster.block(0, last_known[0] - 1);
    if slots[0] == 0 && !cluster.coord.in_flight.is_empty() {
        // The survivor's next round left after the copy was queued, so it took the copy along.
        assert!(!cluster.coord.maintenance.has_kv_copy_into(block));
    }
    cluster.coord.release_finished_slot(0);
    match owner {
        NextOwner::NewRequest => {
            cluster.moved_blocks.insert((2, 0), block);
        }
        NextOwner::Survivor {
            steps_before_request,
        } => {
            cluster.moved_blocks.insert((1, last_known[1]), block);
            for _ in 0..steps_before_request {
                cluster.decode(&[1]);
            }
        }
    }
    cluster.prefill(2, 7);
    for _ in 0..8 {
        cluster.decode(&[1, 2]);
    }
    let staging_of_ended = STAGING_BASE..STAGING_BASE + STAGING_BLOCKS_PER_SLOT as i32;
    let stage = cluster.stage.lock().unwrap();
    stage
        .copies
        .iter()
        .any(|(at, src, dst)| *at > last_step && staging_of_ended.contains(src) && *dst == block)
}

#[test]
fn hybrid_suffix_tracks_pp_prelaunch_and_drain_attribution() {
    let mut cluster = Cluster::new(200);
    cluster.coord.suffix_drafter =
        crate::pp_worker::suffix_draft::HybridSuffixDrafter::new(true, 4);

    let prompt: Vec<i32> = (0..11).map(|p| text(0, p, 200)).collect();
    cluster.coord.seed_suffix_slot(0, 77, &prompt, &[]);
    assert!(cluster.coord.suffix_slot_matches_seq(0, 77));
    assert!(!cluster.coord.suffix_slot_matches_seq(0, 78));

    cluster.prefill(0, 11);
    for _ in 0..4 {
        cluster.decode(&[0]);
    }
    // Trigger drain_in_flight() via a new prefill on slot 1 (completing the 5th prelaunched
    // verify round into `prefetched_result`), then consume it + run one fresh decode round.
    let prompt1: Vec<i32> = (0..9).map(|p| text(1, p, 200)).collect();
    cluster.coord.seed_suffix_slot(1, 88, &prompt1, &[]);
    cluster.prefill(1, 9);
    cluster.decode(&[0]); // consumes prefetched round 5 without double-counting
    cluster.decode(&[0]); // runs round 6 + prelaunches round 7

    let st = cluster.coord.hybrid_suffix_stats();
    assert!(st.is_active());
    assert_eq!(st.suffix_rounds + st.dspark_only_rounds, 6);
    assert!(st.dspark_only_draft_accepted > 0);

    // Verify slot release drains in-flight round 7 and clears sequence ownership.
    cluster.coord.release_finished_slot(0);
    assert!(!cluster.coord.suffix_slot_matches_seq(0, 77));
    let st_after = cluster.coord.hybrid_suffix_stats();
    assert_eq!(st_after.suffix_rounds + st_after.dspark_only_rounds, 7);
}
