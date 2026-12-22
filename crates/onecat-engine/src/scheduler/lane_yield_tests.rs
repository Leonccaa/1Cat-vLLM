// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Lane prompts reserve all their blocks at admission. A request that already produces output
//! gets the blocks it needs from them instead of ending early.

use onecat_kv::PagedKvPool;
use onecat_plan::PrefillLanePlan;
use tokio::sync::mpsc;

use super::{LaneChunkTask, PrefillLaneTier};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenOutput,
};
use crate::scheduler::{ContinuousScheduler, DeferredToken, ScheduledWork};
use crate::tokenizer::TokenizerDecode;

const PAGE: usize = 16;
const BLOCKS: usize = 1024;

struct Tok;
impl TokenizerDecode for Tok {
    fn decode_ids(&self, ids: &[u32], _skip_special_tokens: bool) -> anyhow::Result<String> {
        Ok("x".repeat(ids.len()))
    }
    fn id_to_token_str(&self, _id: u32) -> Option<String> {
        Some("x".into())
    }
}

struct Run {
    s: ContinuousScheduler,
    clients: Vec<(u64, CancellationToken, mpsc::UnboundedReceiver<TokenOutput>)>,
    word: i32,
}

/// Tokens that never repeat in a row, so that no repetition guard ends the request.
fn text(seed: i32, len: usize) -> Vec<i32> {
    (0..len as i32).map(|p| 1000 + seed * 20_000 + p).collect()
}

impl Run {
    fn new(mtp: bool, reuse: bool) -> Self {
        let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 << 30, 4, true, 8, true);
        plan.min_prompt_tokens = 2048;
        plan.max_concurrent_jobs = 4;
        plan.chunk_full = 2048;
        plan.chunk_restricted = 512;
        let pool = PagedKvPool::new(BLOCKS, PAGE, reuse);
        let steps = if mtp { 3 } else { 0 };
        let s = ContinuousScheduler::new(pool, 64, 8, 2048, 65_536, reuse, steps, 8, vec![63])
            .with_spec_dynamic(false)
            .with_mtp_prefix_next(mtp && reuse)
            .with_prefill_lane(plan);
        Self {
            s,
            clients: Vec::new(),
            word: 0,
        }
    }

    fn ask(&mut self, id: u64, len: usize, max_tokens: usize) {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        self.s.enqueue(GenerateRequest {
            id,
            prompt_tokens: text(id as i32, len),
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            lora_adapter: None,
            cancel: cancel.clone(),
            tx,
        });
        self.clients.push((id, cancel, rx));
    }

    fn words(&mut self, n: usize) -> Vec<i32> {
        (0..n)
            .map(|_| {
                self.word += 1;
                1000 + self.word * 7919 % 90_000
            })
            .collect()
    }

    /// One Main step. False if there was nothing to run.
    fn main(&mut self) -> bool {
        let work = self.s.schedule_next();
        let done: Vec<DeferredToken> = match work {
            Some(ScheduledWork::Standard(w)) => {
                let tokens = self.words(w.seqs.len());
                self.s.commit_step_fast(&w, &tokens).1
            }
            Some(ScheduledWork::MtpRound(w)) => {
                let (b, k) = (w.seq_ids.len(), w.round.mtp_steps as usize);
                let verify = self.words(b * (k + 1));
                self.s
                    .commit_mtp_round_fast(&w, &vec![7; b * k], &verify, None)
                    .2
            }
            None => return false,
        };
        self.s.flush_emissions(done, &Tok);
        true
    }

    fn admit(&mut self) {
        self.s.demote_running_long_prefills_to_lane();
        self.s.try_admit_to_lane();
        self.s.flush_ready_lane_jobs_if_needed();
    }

    fn chunk(&mut self) -> Option<LaneChunkTask> {
        self.s.next_lane_chunk(PrefillLaneTier::Restricted)
    }

    fn done(&mut self, c: &LaneChunkTask) {
        self.s.complete_lane_chunk(c.req_id, c.next_computed_tokens);
    }

    fn jobs(&self) -> Vec<(u64, usize)> {
        let jobs = self.s.lane.jobs.iter();
        jobs.map(|j| (j.req.id, j.computed_tokens)).collect()
    }

    /// Request 1 decodes, 2 and 3 hold 900 blocks on the Lane.
    fn start(mtp: bool, max_tokens: usize) -> Self {
        let mut r = Self::new(mtp, true);
        r.ask(1, 1000, max_tokens);
        while r.s.active_generated_len(1).unwrap_or(0) < 2 {
            r.admit();
            assert!(r.main());
        }
        r.ask(2, 7200, 8);
        r.ask(3, 7200, 8);
        r.admit();
        assert_eq!(r.jobs(), [(2, 0), (3, 0)]);
        r
    }

    fn end(&mut self, id: u64) -> Option<TokenOutput> {
        let rx = &mut self.clients.iter_mut().find(|c| c.0 == id).unwrap().2;
        std::iter::from_fn(|| rx.try_recv().ok()).find(|o| o.finish_reason.is_some())
    }

    /// Main steps until request 1 cannot get its next block.
    fn until_full(&mut self) {
        while self.s.decoders_fit() {
            assert!(self.main());
            assert!(self.s.running_count() == 1 && self.end(1).is_none());
        }
    }

    /// Everything runs to its end, the Lane one chunk for every `pace` Main steps.
    fn finish(&mut self, pace: usize) -> Vec<TokenOutput> {
        let mut ends = Vec::new();
        for round in 0..200_000 {
            self.admit();
            if round % pace == 0
                && let Some(c) = self.chunk()
            {
                self.done(&c);
            }
            self.main();
            for id in 1..=self.clients.len() as u64 {
                ends.extend(self.end(id));
            }
            if ends.len() == self.clients.len() {
                assert_eq!((self.s.waiting_count(), self.s.lane_active_jobs()), (0, 0));
                assert_eq!(self.s.kv_blocks_free(), BLOCKS);
                assert_eq!(self.s.free_gdn_slots.len(), 64);
                assert!(self.s.detok_states.is_empty());
                return ends;
            }
        }
        panic!("{} of {} requests ended", ends.len(), self.clients.len());
    }
}

fn check_ends(ends: &[TokenOutput], want: &[(usize, usize)]) {
    let mut got: Vec<_> = ends
        .iter()
        .map(|o| {
            assert_eq!(o.finish_reason, Some(FinishReason::Length));
            (o.prompt_tokens, o.completion_tokens)
        })
        .collect();
    got.sort_unstable();
    assert_eq!(got, want);
}

#[test]
fn a_decoder_takes_blocks_back_from_idle_lane_jobs() {
    for mtp in [false, true] {
        for pace in [1000, 1] {
            let mut r = Run::start(mtp, 6000);
            let ends = r.finish(pace);
            check_ends(&ends, &[(1000, 6000), (7200, 8), (7200, 8)]);
        }
    }
}

#[test]
fn the_job_with_the_least_work_goes_first() {
    for mtp in [false, true] {
        let mut r = Run::start(mtp, 6000);
        let c = r.chunk().unwrap();
        assert_eq!(c.req_id, 2);
        r.done(&c);
        r.until_full();
        let made = r.s.active_generated_len(1);
        assert!(r.main(), "the decoder runs in the same call");
        assert_eq!(r.jobs(), [(2, 512)], "{mtp}");
        assert_eq!((r.s.running_count(), r.s.waiting_count()), (1, 1));
        assert!(r.s.active_generated_len(1) > made);
        // The blocks it got are not enough to let the other prompt back in at once.
        r.admit();
        assert_eq!(r.jobs(), [(2, 512)]);
    }
}

#[test]
fn a_chunk_in_flight_keeps_its_blocks_and_no_other_starts() {
    for mtp in [false, true] {
        let mut r = Run::start(mtp, 9000);
        let c = r.chunk().unwrap();
        r.until_full();
        assert!(r.main(), "request 3 gave way");
        assert_eq!(r.jobs(), [(2, 0)]);
        r.until_full();
        let free = r.s.kv_blocks_free();
        for _ in 0..3 {
            r.admit();
            assert!(!r.main(), "nothing to run until the chunk is back");
            assert!(r.chunk().is_none());
            assert_eq!((r.jobs(), r.s.running_count()), (vec![(2, 0)], 1));
            assert_eq!(r.s.kv_blocks_free(), free);
        }
        assert!(r.end(1).is_none() && r.s.decode_waits_for_lane());
        r.done(&c);
        assert!(r.chunk().is_none(), "the decoder goes first");
        assert!(r.main());
        assert!(r.jobs().is_empty());
        assert!(!r.s.decode_waits_for_lane());
    }
}

#[test]
fn a_request_beyond_the_pool_still_ends() {
    for mtp in [false, true] {
        let mut r = Run::start(mtp, 50_000);
        let ends = r.finish(50);
        let one = ends.iter().find(|o| o.prompt_tokens == 1000).unwrap();
        assert_eq!(one.finish_reason, Some(FinishReason::Length));
        // It had the whole pool by then.
        let made = 1000 + one.completion_tokens;
        assert!(
            (BLOCKS * PAGE..=BLOCKS * PAGE + 1).contains(&made),
            "{made}"
        );
        assert_eq!(ends.iter().filter(|o| o.completion_tokens == 8).count(), 2);
    }
}

/// A preempted request computes its own output again as part of its prompt, on the Lane if
/// that is long. Sent back from there, it still knows what the client has.
#[test]
fn output_from_before_a_preemption_survives_the_way_back() {
    for mtp in [false, true] {
        // Without prefix reuse, or the way back would find most of the prompt on the GPU.
        let mut r = Run::new(mtp, false);
        r.ask(1, 3000, 40);
        while r.s.active_generated_len(1).unwrap_or(0) < 10 {
            assert!(r.main());
        }
        r.ask(2, 100, 5000);
        while r.s.active_generated_len(2).unwrap_or(0) < 2 {
            assert!(r.main());
        }
        let at = r.s.running.iter().position(|q| q.req.id == 1).unwrap();
        r.s.preempt_running_at(at);
        r.admit();
        assert_eq!(r.jobs().len(), 1, "{mtp}");
        assert!(r.s.requeue_idle_lane_job());
        assert!(!r.s.requeue_idle_lane_job());
        let ends = r.finish(3);
        check_ends(&ends, &[(100, 5000), (3000, 40)]);
    }
}
