// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Short prompts that wait for each other while answers are written.
//!
//! A prompt pass has a part that takes the same time for one short turn of an agent as for four, and
//! every answer stands still for it. So with many answers it pays to let a short prompt wait until
//! others have come, as long as they come often enough: a prompt that joins a pass saves that part of
//! a pass of its own to all running answers, and the prompts that wait for it lose the time until it
//! comes. Both sides are known here, so nothing has to be set; `--no-gather-prompts` turns it off.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::ActiveSequence;

/// Below this share of all time the fixed parts of the passes are not worth a later first token.
const LEAST_SHARE: f64 = 0.17;
/// A second of a prompt that waits counts as much as so many seconds of a running answer.
const WAITING_COUNTS: f64 = 3.0;
/// No prompt waits longer. The first ones to come together save the most.
const LONGEST_WAIT: Duration = Duration::from_millis(150);
/// How far back arrivals say how often prompts come. Those of agents come in bursts.
const ARRIVALS: Duration = Duration::from_secs(10);

/// A line through the durations of the latest prompt passes over their tokens.
#[derive(Default)]
struct PassTimes {
    /// The seconds of a pass that do not depend on its tokens, as of the last time the passes before
    /// differed enough to tell.
    fixed: Option<f64>,
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
}

impl PassTimes {
    fn add(&mut self, tokens: usize, seconds: f64) {
        let x = tokens as f64 / 1000.0;
        for (sum, new) in [
            (&mut self.n, 1.0),
            (&mut self.x, x),
            (&mut self.y, seconds),
            (&mut self.xx, x * x),
            (&mut self.xy, x * seconds),
        ] {
            *sum = *sum * 0.98 + new;
        }
        let spread = self.n * self.xx - self.x * self.x;
        // At least a standard deviation of 300 tokens.
        if self.n >= 4.0 && spread >= 0.09 * self.n * self.n {
            let slope = ((self.n * self.xy - self.x * self.y) / spread).max(0.0);
            self.fixed = Some(((self.y - slope * self.x) / self.n).clamp(0.0, 0.1));
        }
    }
}

/// What is known about prompt passes and arrivals, and the rule.
pub(super) struct Gathering {
    passes: PassTimes,
    arrivals: VecDeque<Instant>,
    enabled: bool,
}

impl Default for Gathering {
    fn default() -> Self {
        Self {
            passes: PassTimes::default(),
            arrivals: VecDeque::new(),
            enabled: true,
        }
    }
}

impl Gathering {
    /// `--no-gather-prompts` turns the rule off.
    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub(super) fn observe_pass(&mut self, tokens: usize, seconds: f64) {
        self.passes.add(tokens, seconds);
    }

    pub(super) fn arrived(&mut self, at: Instant) {
        self.arrivals.push_back(at);
        if self.arrivals.len() > 1024 {
            self.arrivals.pop_front();
        }
    }

    fn arrivals_per_second(&mut self, now: Instant) -> f64 {
        while self
            .arrivals
            .front()
            .is_some_and(|&at| now.saturating_duration_since(at) > ARRIVALS)
        {
            self.arrivals.pop_front();
        }
        self.arrivals.len() as f64 / ARRIVALS.as_secs_f64()
    }

    /// Whether the prompts that wait are better computed later, with others.
    pub(super) fn waits(
        &mut self,
        running: &[ActiveSequence],
        prefill_chunk: usize,
        now: Instant,
    ) -> bool {
        let Some(fixed) = self.passes.fixed.filter(|_| self.enabled) else {
            return false;
        };
        let (mut prompts, mut tokens) = (0usize, 0usize);
        for s in running.iter().filter(|s| s.is_prefilling()) {
            let left = s.req.prompt_tokens.len() - s.prompt_processed;
            (prompts, tokens) = (prompts + 1, tokens + left);
            // One that has begun goes on, and in half a full pass the fixed part is small.
            if left < s.initial_uncached_tokens
                || tokens >= prefill_chunk / 2
                || now.saturating_duration_since(s.admitted_at) >= LONGEST_WAIT
            {
                return false;
            }
        }
        let answers = (running.len() - prompts) as f64;
        let share = self.arrivals_per_second(now) * fixed;
        prompts > 0 && share >= LEAST_SHARE && share * answers > WAITING_COUNTS * prompts as f64
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ContinuousScheduler, ScheduledWork};
    use super::*;
    use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

    #[test]
    fn the_fixed_part_of_a_pass_comes_from_passes_of_different_sizes() {
        let mut passes = PassTimes::default();
        for _ in 0..8 {
            passes.add(550, 0.020 + 0.55 * 0.045);
        }
        assert!(passes.fixed.is_none(), "all alike");
        for tokens in [1100, 550, 4096, 1650, 550, 2200] {
            passes.add(tokens, 0.020 + tokens as f64 / 1000.0 * 0.045);
        }
        let right = |p: &PassTimes| (p.fixed.unwrap() - 0.020).abs() < 1e-6;
        assert!(right(&passes), "{:?}", passes.fixed);
        for i in 0..400 {
            let noise = if i % 2 == 0 { 0.01 } else { -0.01 };
            passes.add(900, 0.020 + 0.9 * 0.045 + noise);
        }
        let kept = passes.fixed.unwrap();
        assert!((kept - 0.020).abs() < 0.01, "{kept}");
    }

    #[test]
    fn arrivals_are_counted_over_the_last_seconds() {
        let mut g = Gathering::default();
        let start = Instant::now();
        for i in 0..100u32 {
            g.arrived(start + Duration::from_millis(100) * i);
        }
        let end = start + Duration::from_millis(9900);
        assert_eq!(g.arrivals_per_second(end), 10.0);
        assert_eq!(g.arrivals_per_second(end + Duration::from_secs(11)), 0.0);
    }

    /// A scheduler that writes `answers` answers, whose passes have a fixed part of 30 ms, and to which
    /// `per_second` prompts have come lately.
    fn busy(answers: u64, per_second: u32) -> (ContinuousScheduler, Vec<Listener>) {
        let kv = onecat_kv::PagedKvPool::new(8192, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 64, 64, 4096, 65_536, false, 0, 0, vec![-1]);
        let mut listeners = Vec::new();
        for id in 0..answers {
            listeners.push(ask(&mut sched, id, 20));
        }
        while sched.running.is_empty() || sched.running.iter().any(ActiveSequence::is_prefilling) {
            step(&mut sched);
        }
        for tokens in [600, 1200, 4096, 600, 2400, 600] {
            sched.observe_prefill(tokens, 0.030 + tokens as f64 * 45e-6);
        }
        sched.policy.gathering.arrivals.clear();
        let now = Instant::now();
        for _ in 0..10 * per_second {
            sched.policy.gathering.arrived(now);
        }
        (sched, listeners)
    }

    type Listener = tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>;

    fn ask(sched: &mut ContinuousScheduler, id: u64, tokens: usize) -> Listener {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: vec![7; tokens],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 1000,
                temperature: 0.0,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        });
        rx
    }

    /// Runs the next step and returns its prompts' tokens; 0 for a step of the answers.
    fn step(sched: &mut ContinuousScheduler) -> i32 {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            panic!("a step");
        };
        let tokens = vec![7; step.seqs.len()];
        sched.commit_step_fast(&step, &tokens);
        if step.input.is_pure_decode {
            0
        } else {
            step.input.num_tokens
        }
    }

    #[test]
    fn a_short_prompt_waits_for_others_while_many_answers_are_written() {
        let (mut sched, mut listeners) = busy(40, 10);
        step(&mut sched);
        listeners.push(ask(&mut sched, 100, 600));
        assert_eq!(step(&mut sched), 0, "it waits");
        for id in 101..104 {
            listeners.push(ask(&mut sched, id, 600));
        }
        assert_eq!(step(&mut sched), 2400, "four of them fill half a pass");
        step(&mut sched);
        listeners.push(ask(&mut sched, 104, 600));
        assert_eq!(step(&mut sched), 0);
        std::thread::sleep(LONGEST_WAIT);
        assert_eq!(step(&mut sched), 600, "no longer than that");
    }

    #[test]
    fn a_prompt_does_not_wait_without_a_reason() {
        for (answers, per_second, tokens, why) in [
            (40, 10, 3000, "a long prompt"),
            (40, 2, 600, "others come too seldom"),
            (4, 10, 600, "few answers stand still for a pass"),
        ] {
            let (mut sched, mut listeners) = busy(answers, per_second);
            step(&mut sched);
            listeners.push(ask(&mut sched, 100, tokens));
            assert_eq!(step(&mut sched), tokens as i32, "{why}");
        }
        let (mut sched, mut listeners) = busy(40, 10);
        sched.policy.gathering.set_enabled(false);
        step(&mut sched);
        listeners.push(ask(&mut sched, 100, 600));
        assert_eq!(step(&mut sched), 600, "turned off");
    }
}
