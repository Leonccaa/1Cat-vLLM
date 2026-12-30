// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The pause a prefill chunk puts into running answers, and the Decode time they get after it.

use std::time::{Duration, Instant};

/// A prefill chunk that made running answers wait.
#[derive(Debug, Clone, Copy)]
pub(super) struct DecodeInterruption {
    started_at: Instant,
    /// Time from `started_at` before the next small prefill may interrupt Decode again; `None`
    /// until the chunk has been timed.
    interval: Option<Duration>,
}

impl DecodeInterruption {
    pub(super) fn new(started_at: Instant) -> Self {
        Self {
            started_at,
            interval: None,
        }
    }

    /// Gives the answers `decode_per_prefill` times the length of the chunk, at most `longest`,
    /// from its end. Only the first step after the chunk is the chunk itself: a jump-forward step
    /// is not a pure Decode step either, and must not shorten the interval.
    pub(super) fn observe_prefill(
        &mut self,
        prefill: Duration,
        decode_per_prefill: u32,
        longest: Duration,
    ) {
        if self.interval.is_none() {
            let decode = prefill.saturating_mul(decode_per_prefill).min(longest);
            self.interval = Some(prefill.saturating_add(decode));
        }
    }

    /// Whether the interval is over at `now`; `untimed` stands in until the chunk has been timed.
    pub(super) fn answers_had_their_time(&self, now: Instant, untimed: Duration) -> bool {
        now.saturating_duration_since(self.started_at) >= self.interval.unwrap_or(untimed)
    }
}
