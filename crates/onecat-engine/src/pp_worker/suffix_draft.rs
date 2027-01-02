// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Stage-0 Hybrid Suffix / Prompt-Lookup + DSpark5 Speculative Drafter.
//
// Maintains an O(1)-query dual-anchor (4-gram + 6-gram) hash-chain index over each active
// sequence's full prompt + accepted output history (up to 512K tokens) on Stage 0 CPU.
// Supplements DSpark5's 256-token sliding ring by overriding `pending_drafts` ONLY on
// high-confidence long-range suffix matches (exact >= 5-token matches, unambiguous 4-grams,
// or 4-gram neural+suffix token-0 consensus), with per-slot miss-streak cooldown and exact
// attribution telemetry. Zero GPU/CUDA/wire changes; verification remains 100% lossless.

use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;

/// Maximum per-sequence token history retained in the Stage-0 suffix index (512K tokens).
const MAX_HISTORY_TOKENS: usize = 524_288;
const ANCHOR_SHORT: usize = 4;
const ANCHOR_LONG: usize = 6;
const STRONG_MATCH_LEN: usize = 5;
const MAX_MATCH_LEN: usize = 32;
const MAX_CHAIN_STEPS: usize = 32;
const MIN_HASH_BUCKETS: usize = 4_096;
const MAX_HASH_BUCKETS: usize = 1 << 19; // 524,288 buckets (~2 MiB max per active 337K+ slot)
const COOLDOWN_MISS_STREAK: u8 = 2;
const COOLDOWN_ROUNDS: u8 = 3;
const EMPTY_LINK: u32 = u32::MAX;

/// Provenance of a sequence slot's drafted tokens for exact per-round telemetry & cooldown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum DraftOrigin {
    #[default]
    DsparkOnly,
    SuffixOverride,
}

/// Cumulative Stage-0 attribution counters comparing suffix-overridden vs pure-DSpark5 rounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HybridSuffixStats {
    pub enabled: bool,
    pub suffix_rounds: u64,
    pub suffix_draft_proposed: u64,
    pub suffix_draft_accepted: u64,
    pub dspark_only_rounds: u64,
    pub dspark_only_draft_proposed: u64,
    pub dspark_only_draft_accepted: u64,
    pub cooldown_skips: u64,
}

impl HybridSuffixStats {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.enabled || self.suffix_rounds > 0 || self.dspark_only_rounds > 0
    }

    pub fn delta(&self, before: &Self) -> Self {
        Self {
            enabled: self.enabled,
            suffix_rounds: self.suffix_rounds.saturating_sub(before.suffix_rounds),
            suffix_draft_proposed: self
                .suffix_draft_proposed
                .saturating_sub(before.suffix_draft_proposed),
            suffix_draft_accepted: self
                .suffix_draft_accepted
                .saturating_sub(before.suffix_draft_accepted),
            dspark_only_rounds: self
                .dspark_only_rounds
                .saturating_sub(before.dspark_only_rounds),
            dspark_only_draft_proposed: self
                .dspark_only_draft_proposed
                .saturating_sub(before.dspark_only_draft_proposed),
            dspark_only_draft_accepted: self
                .dspark_only_draft_accepted
                .saturating_sub(before.dspark_only_draft_accepted),
            cooldown_skips: self.cooldown_skips.saturating_sub(before.cooldown_skips),
        }
    }

    #[inline]
    pub fn suffix_accept_rate(&self) -> Option<f64> {
        (self.suffix_draft_proposed > 0)
            .then(|| self.suffix_draft_accepted as f64 / self.suffix_draft_proposed as f64)
    }

    #[inline]
    pub fn dspark_only_accept_rate(&self) -> Option<f64> {
        (self.dspark_only_draft_proposed > 0).then(|| {
            self.dspark_only_draft_accepted as f64 / self.dspark_only_draft_proposed as f64
        })
    }

    #[inline]
    pub fn override_share(&self) -> Option<f64> {
        let total = self.suffix_rounds.saturating_add(self.dspark_only_rounds);
        (total > 0).then(|| self.suffix_rounds as f64 / total as f64)
    }
}

#[inline]
fn hash4(a: i32, b: i32, c: i32, d: i32) -> u64 {
    let mut h = (a as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= (c as u32 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h = h.rotate_left(31).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= d as u32 as u64;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 27)
}

#[inline]
fn hash6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> u64 {
    let mut h = hash4(a, b, c, d);
    h ^= (e as u32 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h = h.rotate_left(29).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= f as u32 as u64;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 27)
}

#[derive(Debug, Default)]
struct SlotSuffixIndex {
    seq_id: Option<u64>,
    base_pos: usize,
    tokens: Vec<i32>,
    prev4: Vec<u32>,
    head4: Vec<u32>,
    prev6: Vec<u32>,
    head6: Vec<u32>,
    miss_streak: u8,
    cooldown: u8,
}

impl SlotSuffixIndex {
    fn clear(&mut self) {
        self.seq_id = None;
        self.base_pos = 0;
        self.tokens = Vec::new();
        self.prev4 = Vec::new();
        self.head4 = Vec::new();
        self.prev6 = Vec::new();
        self.head6 = Vec::new();
        self.miss_streak = 0;
        self.cooldown = 0;
    }

    fn seed(&mut self, seq_id: u64, prompt: &[i32], generated: &[i32]) {
        self.clear();
        self.seq_id = Some(seq_id);
        let total = prompt.len().saturating_add(generated.len());
        let skip = total.saturating_sub(MAX_HISTORY_TOKENS);
        let kept = total.saturating_sub(skip);
        self.base_pos = skip;

        let buckets = kept
            .saturating_mul(2)
            .clamp(MIN_HASH_BUCKETS, MAX_HASH_BUCKETS)
            .next_power_of_two()
            .min(MAX_HASH_BUCKETS);
        let cap = kept.saturating_add(1024).min(MAX_HISTORY_TOKENS);
        self.tokens = Vec::with_capacity(cap);
        self.prev4 = Vec::with_capacity(cap);
        self.prev6 = Vec::with_capacity(cap);
        self.head4 = vec![EMPTY_LINK; buckets];
        self.head6 = vec![EMPTY_LINK; buckets];

        if skip < prompt.len() {
            self.push_slice(&prompt[skip..]);
            self.push_slice(generated);
        } else {
            let gen_skip = skip - prompt.len();
            if gen_skip < generated.len() {
                self.push_slice(&generated[gen_skip..]);
            }
        }
    }

    fn append_at(&mut self, start_pos: usize, new_tokens: &[i32]) {
        if self.seq_id.is_none() || new_tokens.is_empty() || self.head4.is_empty() {
            return;
        }
        let expected_next = self.base_pos.saturating_add(self.tokens.len());
        if start_pos == expected_next {
            self.push_slice(new_tokens);
        } else if start_pos < expected_next {
            let overlap = expected_next - start_pos;
            if overlap < new_tokens.len() {
                self.push_slice(&new_tokens[overlap..]);
            }
        }
    }

    fn push_slice(&mut self, slice: &[i32]) {
        if slice.is_empty() || self.head4.is_empty() {
            return;
        }
        let mask4 = self.head4.len() - 1;
        let mask6 = self.head6.len() - 1;
        let remain = MAX_HISTORY_TOKENS.saturating_sub(self.tokens.len());
        let take = slice.len().min(remain);
        for &tok in &slice[..take] {
            let idx = self.tokens.len();
            self.tokens.push(tok);
            let p4 = if idx >= ANCHOR_SHORT - 1 {
                let b = (hash4(
                    self.tokens[idx - 3],
                    self.tokens[idx - 2],
                    self.tokens[idx - 1],
                    tok,
                ) as usize)
                    & mask4;
                let prev = self.head4[b];
                self.head4[b] = idx as u32;
                prev
            } else {
                EMPTY_LINK
            };
            self.prev4.push(p4);

            let p6 = if idx >= ANCHOR_LONG - 1 {
                let b = (hash6(
                    self.tokens[idx - 5],
                    self.tokens[idx - 4],
                    self.tokens[idx - 3],
                    self.tokens[idx - 2],
                    self.tokens[idx - 1],
                    tok,
                ) as usize)
                    & mask6;
                let prev = self.head6[b];
                self.head6[b] = idx as u32;
                prev
            } else {
                EMPTY_LINK
            };
            self.prev6.push(p6);
        }
    }

    #[inline]
    fn extend_backward(&self, cur: usize, end: usize, known_len: usize) -> usize {
        let mut len = known_len;
        let max_len = MAX_MATCH_LEN.min(cur + 1).min(end + 1);
        while len < max_len && self.tokens[cur - len] == self.tokens[end - len] {
            len += 1;
        }
        len
    }

    /// Searches the dual 6-gram + 4-gram hash chains from the latest token `end` and returns
    /// `(best_len, best_cur, distinct_next_toks_on_4gram)`.
    fn find_best_match(&self) -> Option<(usize, usize, u8)> {
        let n = self.tokens.len();
        if n <= ANCHOR_SHORT {
            return None;
        }
        let end = n - 1;
        let mut best_len = 0usize;
        let mut best_cur = 0usize;

        // 1. Walk the 6-gram chain first: immune to common 4-gram boilerplate collisions.
        if n > ANCHOR_LONG {
            let mut cur_u32 = self.prev6[end];
            let mut steps = 0usize;
            while cur_u32 != EMPTY_LINK && steps < MAX_CHAIN_STEPS {
                let cur = cur_u32 as usize;
                cur_u32 = self.prev6[cur];
                steps += 1;
                if cur < ANCHOR_LONG - 1 || cur >= end {
                    continue;
                }
                if self.tokens[cur] == self.tokens[end]
                    && self.tokens[cur - 1] == self.tokens[end - 1]
                    && self.tokens[cur - 2] == self.tokens[end - 2]
                    && self.tokens[cur - 3] == self.tokens[end - 3]
                    && self.tokens[cur - 4] == self.tokens[end - 4]
                    && self.tokens[cur - 5] == self.tokens[end - 5]
                {
                    let mlen = self.extend_backward(cur, end, ANCHOR_LONG);
                    if mlen > best_len {
                        best_len = mlen;
                        best_cur = cur;
                        if best_len >= MAX_MATCH_LEN {
                            return Some((best_len, best_cur, 1));
                        }
                    }
                }
            }
        }

        // 2. Walk the 4-gram chain to catch 4-5 token matches and measure 4-gram ambiguity.
        let mut cur_u32 = self.prev4[end];
        let mut steps = 0usize;
        let mut first_next_tok: Option<i32> = None;
        let mut distinct_next: u8 = 0;
        while cur_u32 != EMPTY_LINK && steps < MAX_CHAIN_STEPS {
            let cur = cur_u32 as usize;
            cur_u32 = self.prev4[cur];
            steps += 1;
            if cur < ANCHOR_SHORT - 1 || cur >= end {
                continue;
            }
            if self.tokens[cur] == self.tokens[end]
                && self.tokens[cur - 1] == self.tokens[end - 1]
                && self.tokens[cur - 2] == self.tokens[end - 2]
                && self.tokens[cur - 3] == self.tokens[end - 3]
            {
                let next_tok = self.tokens[cur + 1];
                match first_next_tok {
                    None => {
                        first_next_tok = Some(next_tok);
                        distinct_next = 1;
                    }
                    Some(prev_tok) if prev_tok != next_tok => {
                        distinct_next = 2;
                    }
                    _ => {}
                }
                let mlen = self.extend_backward(cur, end, ANCHOR_SHORT);
                if mlen > best_len || (mlen == best_len && cur > best_cur) {
                    best_len = mlen;
                    best_cur = cur;
                }
            }
        }

        (best_len >= ANCHOR_SHORT).then_some((best_len, best_cur, distinct_next))
    }

    fn refine_draft(&self, dspark_drafts: &mut [i32; DSPARK_BLOCK_SIZE]) -> DraftOrigin {
        let Some((best_len, best_cur, distinct_next)) = self.find_best_match() else {
            return DraftOrigin::DsparkOnly;
        };
        let end = self.tokens.len() - 1;
        let avail = end.saturating_sub(best_cur);
        if avail == 0 {
            return DraftOrigin::DsparkOnly;
        }

        let mut cand = [0i32; DSPARK_BLOCK_SIZE];
        if avail >= DSPARK_BLOCK_SIZE {
            cand.copy_from_slice(&self.tokens[best_cur + 1..best_cur + 1 + DSPARK_BLOCK_SIZE]);
        } else if best_len >= STRONG_MATCH_LEN {
            // Repeating tail pattern (e.g. separators or repeated delimiters): extend cyclically.
            for (j, dst) in cand.iter_mut().enumerate() {
                *dst = self.tokens[best_cur + 1 + (j % avail)];
            }
        } else {
            return DraftOrigin::DsparkOnly;
        }

        if cand == *dspark_drafts {
            return DraftOrigin::DsparkOnly;
        }

        // Tier 1: High-specificity match (>= 5 tokens).
        if best_len >= STRONG_MATCH_LEN {
            *dspark_drafts = cand;
            return DraftOrigin::SuffixOverride;
        }

        // Tier 2a: 4-token match with neural+suffix consensus on token 0 -> trust long-range tail.
        if cand[0] == dspark_drafts[0] && avail >= 2 {
            let take = avail.min(DSPARK_BLOCK_SIZE);
            dspark_drafts[1..take].copy_from_slice(&cand[1..take]);
            return DraftOrigin::SuffixOverride;
        }

        // Tier 2b: Unambiguous 4-token match across recent history with full continuation.
        if distinct_next == 1 && avail >= DSPARK_BLOCK_SIZE {
            *dspark_drafts = cand;
            return DraftOrigin::SuffixOverride;
        }

        DraftOrigin::DsparkOnly
    }
}

/// Stage-0 per-slot hybrid suffix drafter layered cleanly in front of DSpark5 `pending_drafts`.
pub(crate) struct HybridSuffixDrafter {
    enabled: bool,
    slots: Vec<SlotSuffixIndex>,
    stats: HybridSuffixStats,
}

impl HybridSuffixDrafter {
    pub(crate) fn new(enabled: bool, num_slots: usize) -> Self {
        let slots = if enabled {
            (0..num_slots).map(|_| SlotSuffixIndex::default()).collect()
        } else {
            Vec::new()
        };
        Self {
            enabled,
            slots,
            stats: HybridSuffixStats {
                enabled,
                ..HybridSuffixStats::default()
            },
        }
    }

    #[inline]
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub(crate) fn stats(&self) -> HybridSuffixStats {
        self.stats
    }

    #[inline]
    pub(crate) fn slot_matches_seq(&self, slot: i32, seq_id: u64) -> bool {
        if !self.enabled || slot < 0 {
            return true;
        }
        self.slots
            .get(slot as usize)
            .is_some_and(|st| st.seq_id == Some(seq_id))
    }

    pub(crate) fn seed_slot(&mut self, slot: i32, seq_id: u64, prompt: &[i32], generated: &[i32]) {
        if !self.enabled || slot < 0 {
            return;
        }
        let idx = slot as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, SlotSuffixIndex::default);
        }
        self.slots[idx].seed(seq_id, prompt, generated);
    }

    pub(crate) fn clear_slot(&mut self, slot: i32) {
        if !self.enabled || slot < 0 {
            return;
        }
        if let Some(st) = self.slots.get_mut(slot as usize) {
            st.clear();
        }
    }

    pub(crate) fn append_at(&mut self, slot: i32, start_pos: usize, new_tokens: &[i32]) {
        if !self.enabled || slot < 0 || new_tokens.is_empty() {
            return;
        }
        if let Some(st) = self.slots.get_mut(slot as usize) {
            st.append_at(start_pos, new_tokens);
        }
    }

    pub(crate) fn refine_draft(
        &mut self,
        slot: i32,
        dspark_drafts: &mut [i32; DSPARK_BLOCK_SIZE],
    ) -> DraftOrigin {
        if !self.enabled || slot < 0 {
            return DraftOrigin::DsparkOnly;
        }
        let Some(st) = self.slots.get(slot as usize) else {
            return DraftOrigin::DsparkOnly;
        };
        if st.cooldown > 0 {
            self.stats.cooldown_skips += 1;
            return DraftOrigin::DsparkOnly;
        }
        st.refine_draft(dspark_drafts)
    }

    pub(crate) fn observe_round(
        &mut self,
        slot: i32,
        origin: DraftOrigin,
        proposed_drafts: usize,
        accepted_drafts: usize,
    ) {
        if !self.enabled || proposed_drafts == 0 {
            return;
        }
        let accepted = accepted_drafts.min(proposed_drafts);
        match origin {
            DraftOrigin::SuffixOverride => {
                self.stats.suffix_rounds += 1;
                self.stats.suffix_draft_proposed += proposed_drafts as u64;
                self.stats.suffix_draft_accepted += accepted as u64;
                if let Some(st) = (slot >= 0)
                    .then(|| self.slots.get_mut(slot as usize))
                    .flatten()
                {
                    if accepted == 0 {
                        st.miss_streak = st.miss_streak.saturating_add(1);
                        if st.miss_streak >= COOLDOWN_MISS_STREAK {
                            st.cooldown = COOLDOWN_ROUNDS;
                            st.miss_streak = 0;
                        }
                    } else {
                        st.miss_streak = 0;
                        st.cooldown = 0;
                    }
                }
            }
            DraftOrigin::DsparkOnly => {
                self.stats.dspark_only_rounds += 1;
                self.stats.dspark_only_draft_proposed += proposed_drafts as u64;
                self.stats.dspark_only_draft_accepted += accepted as u64;
                if let Some(st) = (slot >= 0)
                    .then(|| self.slots.get_mut(slot as usize))
                    .flatten()
                    && st.cooldown > 0
                {
                    st.cooldown -= 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_range_match_beyond_256_tokens_overrides_dspark() {
        let mut dr = HybridSuffixDrafter::new(true, 4);
        let mut prompt = vec![10, 20, 30, 40, 50, 101, 102, 103, 104, 105];
        for i in 0..40_000i32 {
            prompt.push(1000 + (i % 7000));
        }
        // Prompt ends with the same 5-token prefix from 40,000 tokens earlier.
        prompt.extend_from_slice(&[10, 20, 30, 40, 50]);
        dr.seed_slot(1, 42, &prompt, &[]);

        let mut dspark = [999, 998, 997, 996, 995];
        let origin = dr.refine_draft(1, &mut dspark);
        assert_eq!(origin, DraftOrigin::SuffixOverride);
        assert_eq!(dspark, [101, 102, 103, 104, 105]);
    }

    #[test]
    fn six_gram_anchor_bypasses_common_four_gram_boilerplate() {
        let mut dr = HybridSuffixDrafter::new(true, 2);
        // Unique 6-gram [1, 2, 3, 4, 5, 6] followed by [77, 78, 79, 80, 81].
        let mut prompt = vec![1, 2, 3, 4, 5, 6, 77, 78, 79, 80, 81];
        // Insert 50 more recent copies of the trailing 4-gram [3, 4, 5, 6] with noise,
        // exceeding MAX_CHAIN_STEPS=32 on the 4-gram chain.
        for i in 0..50i32 {
            prompt.extend_from_slice(&[500 + i, 600 + i, 3, 4, 5, 6, 900 + i, 901 + i]);
        }
        prompt.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        dr.seed_slot(0, 7, &prompt, &[]);

        let mut dspark = [0; 5];
        let origin = dr.refine_draft(0, &mut dspark);
        assert_eq!(origin, DraftOrigin::SuffixOverride);
        assert_eq!(dspark, [77, 78, 79, 80, 81]);
    }

    #[test]
    fn ambiguous_four_gram_defers_to_dspark_unless_token0_consensus() {
        let mut dr = HybridSuffixDrafter::new(true, 2);
        let prompt = vec![
            10, 11, 12, 13, 200, 201, 202, 203, 204, 99, 10, 11, 12, 13, 300, 301, 302, 303, 304,
            88, 10, 11, 12, 13,
        ];
        dr.seed_slot(0, 1, &prompt, &[]);

        // Disagreement on token 0 with ambiguous 4-gram -> keep DSpark5 untouched.
        let mut disagree = [555, 556, 557, 558, 559];
        assert_eq!(dr.refine_draft(0, &mut disagree), DraftOrigin::DsparkOnly);
        assert_eq!(disagree, [555, 556, 557, 558, 559]);

        // Consensus on token 0 (most recent match has 300) -> fill tail from suffix.
        let mut agree = [300, 556, 557, 558, 559];
        assert_eq!(dr.refine_draft(0, &mut agree), DraftOrigin::SuffixOverride);
        assert_eq!(agree, [300, 301, 302, 303, 304]);
    }

    #[test]
    fn identical_proposal_counts_as_dspark_only() {
        let mut dr = HybridSuffixDrafter::new(true, 2);
        let prompt = vec![1, 2, 3, 4, 5, 60, 61, 62, 63, 64, 99, 1, 2, 3, 4, 5];
        dr.seed_slot(0, 1, &prompt, &[]);

        let mut dspark = [60, 61, 62, 63, 64];
        assert_eq!(dr.refine_draft(0, &mut dspark), DraftOrigin::DsparkOnly);
    }

    #[test]
    fn append_at_is_position_guarded_and_idempotent() {
        let mut dr = HybridSuffixDrafter::new(true, 2);
        dr.seed_slot(0, 1, &[1, 2, 3, 4, 5, 50, 51, 52, 53, 54], &[]);
        // Append first token at pos 10, then replay overlapping [10, 11, 12, 13, 14].
        dr.append_at(0, 10, &[1]);
        dr.append_at(0, 10, &[1, 2, 3, 4, 5]);
        // Duplicate append is a no-op.
        dr.append_at(0, 12, &[3, 4, 5]);
        assert_eq!(dr.slots[0].tokens.len(), 15);

        let mut dspark = [0; 5];
        assert_eq!(dr.refine_draft(0, &mut dspark), DraftOrigin::SuffixOverride);
        assert_eq!(dspark, [50, 51, 52, 53, 54]);
    }

    #[test]
    fn cooldown_activates_on_consecutive_zero_accepts_and_recovers() {
        let mut dr = HybridSuffixDrafter::new(true, 2);
        let prompt = vec![1, 2, 3, 4, 5, 70, 71, 72, 73, 74, 99, 1, 2, 3, 4, 5];
        dr.seed_slot(0, 1, &prompt, &[]);

        // Two consecutive 0-accept suffix overrides trigger cooldown=3.
        dr.observe_round(0, DraftOrigin::SuffixOverride, 5, 0);
        dr.observe_round(0, DraftOrigin::SuffixOverride, 5, 0);

        for _ in 0..COOLDOWN_ROUNDS {
            let mut d = [9; 5];
            assert_eq!(dr.refine_draft(0, &mut d), DraftOrigin::DsparkOnly);
            assert_eq!(d, [9; 5]);
            dr.observe_round(0, DraftOrigin::DsparkOnly, 5, 3);
        }
        assert_eq!(dr.stats().cooldown_skips, COOLDOWN_ROUNDS as u64);

        // Cooldown expired -> suffix override resumes.
        let mut d = [9; 5];
        assert_eq!(dr.refine_draft(0, &mut d), DraftOrigin::SuffixOverride);
        assert_eq!(d, [70, 71, 72, 73, 74]);
    }

    #[test]
    fn slot_clear_and_seq_id_check_prevent_cross_session_leakage() {
        let mut dr = HybridSuffixDrafter::new(true, 2);
        dr.seed_slot(
            0,
            100,
            &[1, 2, 3, 4, 5, 80, 81, 82, 83, 84, 1, 2, 3, 4, 5],
            &[],
        );
        assert!(dr.slot_matches_seq(0, 100));
        assert!(!dr.slot_matches_seq(0, 101));

        dr.clear_slot(0);
        assert!(!dr.slot_matches_seq(0, 100));
        let mut d = [7; 5];
        assert_eq!(dr.refine_draft(0, &mut d), DraftOrigin::DsparkOnly);
    }

    #[test]
    fn disabled_drafter_allocates_nothing_and_is_noop() {
        let mut dr = HybridSuffixDrafter::new(false, 64);
        assert!(!dr.enabled());
        assert!(dr.slots.is_empty());
        assert!(dr.slot_matches_seq(0, 1));
        dr.seed_slot(0, 1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], &[]);
        let mut d = [1, 2, 3, 4, 5];
        assert_eq!(dr.refine_draft(0, &mut d), DraftOrigin::DsparkOnly);
        assert!(!dr.stats().is_active());
    }
}
