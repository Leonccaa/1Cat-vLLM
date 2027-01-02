// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 #1690 Batch-Adaptive Verify Widths & Multi-Block Staging Ring.

use onecat_models::PP_ASYNC_MAX_TOKENS;
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};

use super::suffix_draft::DraftOrigin;
use super::wire::{
    PpWireFrame, STEP_MODE_BASE_MASK, STEP_MODE_VERIFY6_DSPARK, VERIFY_GRAPH_KEY_BASE,
};

/// Maximum decode concurrency eligible for DSpark5 PP4 pipelined speculative verify (`C=1..64`).
pub(super) const DSPARK_MAX_CONCURRENCY: usize = 64;

/// Number of reserved physical staging blocks per sequence slot (multiple of DCP=4 so each slot
/// owns 2 staging blocks per DCP shard for zero-broadcast local copy on 16-token boundary crossings).
pub(super) const STAGING_BLOCKS_PER_SLOT: usize = 8;

/// `#1690` batch-adaptive draft-width breakpoints `(min_total_batch, draft_k)`:
/// `B=1: 5, B=2: 5, B=4: 4, B=8: 3, B=16: 2, B=32: 2, B=64: 1` (`verify_k = 1 + draft_k`).
pub(super) const ADAPTIVE_DSPARK_WIDTHS: [(usize, usize); 7] =
    [(1, 5), (2, 5), (4, 4), (8, 3), (16, 2), (32, 2), (64, 1)];

/// Looped-PP speculative draft-width breakpoints `(min_total_batch, draft_k)`:
/// `C1..4: 5, C5..11: 3, C12..63: 2, C64+: 1` (`verify_k = 1 + draft_k`).
/// Preserves `C1:5, C2:5, C4:5, C8:3, C16:2` while eliminating `C=5..7` (`M=12`) and
/// `C=12..15` (`M=16`) ramp/tail latency spikes.
pub(super) const LOOPED_PP_SPEC_WIDTHS: [(usize, usize); 7] =
    [(1, 5), (2, 5), (4, 5), (5, 3), (12, 2), (32, 2), (64, 1)];

#[inline]
pub(super) fn resolve_looped_pp_verify_k(total_batch: usize, spec_dynamic: bool) -> usize {
    if !spec_dynamic {
        return DSPARK_VERIFY_K;
    }
    let b = total_batch.max(1);
    let mut chosen = LOOPED_PP_SPEC_WIDTHS[0].1;
    for &(min_b, width) in &LOOPED_PP_SPEC_WIDTHS {
        if b >= min_b {
            chosen = width;
        } else {
            break;
        }
    }
    chosen.clamp(1, DSPARK_BLOCK_SIZE) + 1
}

/// Resolves the active speculative draft width `k_draft` in `1..=DSPARK_BLOCK_SIZE`:
/// - Track A (`spec_dynamic == false`, `--no-spec-dynamic`): exact Fixed-K (`5`).
/// - Track B (`spec_dynamic == true`): `#1690` breakpoints `1:5, 2:5, 4:4, 8:3, 16:2, 32:2, 64:1`.
#[inline]
pub(super) fn resolve_dspark_draft_width(total_batch: usize, spec_dynamic: bool) -> usize {
    if !spec_dynamic {
        return DSPARK_BLOCK_SIZE;
    }
    let b = total_batch.max(1);
    let mut chosen = ADAPTIVE_DSPARK_WIDTHS[0].1;
    for &(min_b, width) in &ADAPTIVE_DSPARK_WIDTHS {
        if b >= min_b {
            chosen = width;
        } else {
            break;
        }
    }
    chosen.clamp(1, DSPARK_BLOCK_SIZE)
}

/// Resolves the baseline target verify query length `verify_k = 1 + draft_width` (`2..=DSPARK_VERIFY_K`).
#[cfg(test)]
#[inline]
pub(super) fn resolve_dspark_verify_k(total_batch: usize, spec_dynamic: bool) -> usize {
    resolve_dspark_draft_width(total_batch, spec_dynamic) + 1
}

/// Returns all `(verify_batch, verify_k)` CUDA Graph shapes to capture across PP stages.
/// Covers `C=1..64` including exact non-power-of-two commercial micro-batch sizes (`3, 5, 6` for
/// `C=5..6, 9..12`) and Track B 2D acceptance-adaptive widths (`verify_k = 2..6`).
pub(super) fn verify_capture_shapes(spec_dynamic: bool) -> Vec<(usize, usize)> {
    let mut shapes = vec![
        (1, DSPARK_VERIFY_K),
        (2, DSPARK_VERIFY_K),
        (3, DSPARK_VERIFY_K),
        (4, DSPARK_VERIFY_K),
        (5, DSPARK_VERIFY_K),
        (6, DSPARK_VERIFY_K),
        (8, DSPARK_VERIFY_K),
        (16, DSPARK_VERIFY_K),
    ];
    if spec_dynamic {
        shapes.extend_from_slice(&[
            (1, 5),
            (1, 4),
            (1, 3),
            (2, 5),
            (2, 4),
            (2, 3),
            (3, 5),
            (3, 4),
            (3, 3),
            (4, 5),
            (4, 4),
            (4, 3),
            (5, 5),
            (5, 4),
            (5, 3),
            (5, 2),
            (6, 5),
            (6, 4),
            (6, 3),
            (6, 2),
            (8, 5),
            (8, 4),
            (8, 3),
            (8, 2),
            (16, 3),
            (16, 2),
        ]);
    }
    shapes
}

/// Per-regime EMA controller for Track B (`spec_dynamic == true`) acceptance-aware DSpark5
/// draft-width promotion/demotion (`±1` around `#1690` base width with cooldown hysteresis).
#[derive(Debug, Clone)]
pub(super) struct AdaptiveVerifyController {
    fill_ema: [f32; 4],
    delta: [i8; 4],
    cooldown: [u8; 4],
}

impl Default for AdaptiveVerifyController {
    fn default() -> Self {
        Self {
            fill_ema: [0.55; 4],
            delta: [0; 4],
            cooldown: [0; 4],
        }
    }
}

impl AdaptiveVerifyController {
    const EMA_ALPHA: f32 = 0.20;
    const COOLDOWN_ROUNDS: u8 = 6;

    #[inline]
    fn regime(total_batch: usize) -> usize {
        match total_batch {
            0..=3 => 0,
            4..=6 => 1,
            7..=12 => 2,
            _ => 3,
        }
    }

    /// Returns `true` when promoting `base_draft -> base_draft + 1` stays within both the
    /// `M <= 24` W2-SG4 MoE fusion ceiling and does not cross the Volta `M = 8` single-HMMA-tile /
    /// `S = 48` W13 `NW=4` cliff (e.g. PP4 C=8 `mb_vb=2`: `M=8 -> M=10` adds +4.6 ms/round).
    #[inline]
    fn can_promote_width(total_batch: usize, pp_size: usize, base_draft: usize) -> bool {
        if !(4..=8).contains(&total_batch) || base_draft >= DSPARK_BLOCK_SIZE {
            return false;
        }
        let mb_vb = total_batch.div_ceil(pp_size.max(1));
        let base_m = mb_vb * (base_draft + 1);
        let promo_m = mb_vb * (base_draft + 2);
        promo_m <= 24 && !(base_m <= 8 && promo_m > 8)
    }

    /// Resolves the active verify width `verify_k = 1 + draft_k`.
    /// Track A (`spec_dynamic == false`) always returns exact `DSPARK_VERIFY_K`.
    #[inline]
    pub(super) fn resolve_verify_k(
        &self,
        total_batch: usize,
        pp_size: usize,
        spec_dynamic: bool,
    ) -> usize {
        if !spec_dynamic {
            return DSPARK_VERIFY_K;
        }
        let base_draft = resolve_dspark_draft_width(total_batch, true) as i32;
        let r = Self::regime(total_batch);
        let d = i32::from(self.delta[r]);
        let allow_promote = Self::can_promote_width(total_batch, pp_size, base_draft as usize);
        let max_d = if allow_promote {
            (base_draft + 1).min(DSPARK_BLOCK_SIZE as i32)
        } else {
            base_draft
        };
        let min_d = (base_draft - 1).max(1);
        let eff_draft = (base_draft + d).clamp(min_d, max_d) as usize;
        eff_draft + 1
    }

    /// Updates per-regime acceptance-fill EMA from one completed verify micro-batch and applies
    /// hysteresis-gated `±1` draft-width adaptation for high-acceptance code/JSON or low-acceptance
    /// high-temperature traffic.
    pub(super) fn observe(
        &mut self,
        total_batch: usize,
        pp_size: usize,
        verify_k: usize,
        accepted_counts: &[i32],
    ) {
        let draft_k = verify_k.saturating_sub(1);
        if draft_k == 0 || accepted_counts.is_empty() {
            return;
        }
        let r = Self::regime(total_batch);
        let sum_draft_acc: f32 = accepted_counts
            .iter()
            .map(|&c| ((c.max(1) as usize).min(verify_k) - 1) as f32)
            .sum();
        let batch_fill = sum_draft_acc / ((accepted_counts.len() * draft_k) as f32);
        self.fill_ema[r] =
            self.fill_ema[r] * (1.0 - Self::EMA_ALPHA) + batch_fill * Self::EMA_ALPHA;
        if self.cooldown[r] > 0 {
            self.cooldown[r] -= 1;
            return;
        }
        let ema = self.fill_ema[r];
        let base_draft = resolve_dspark_draft_width(total_batch, true);
        let can_promote = Self::can_promote_width(total_batch, pp_size, base_draft);
        let can_demote = total_batch >= 4 && base_draft >= 2;
        match self.delta[r] {
            0 => {
                if can_promote && ema >= 0.78 {
                    self.delta[r] = 1;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                } else if can_demote && ema <= 0.36 {
                    self.delta[r] = -1;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                }
            }
            1 => {
                if ema < 0.60 {
                    self.delta[r] = 0;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                }
            }
            -1 => {
                if ema > 0.56 {
                    self.delta[r] = 0;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                }
            }
            _ => {
                self.delta[r] = 0;
            }
        }
    }
}

/// Deterministic `GraphCache` key for `(verify_batch, verify_k)` verify CUDA Graphs.
#[inline]
pub(super) const fn verify_graph_key(vb: usize, verify_k: usize) -> u64 {
    VERIFY_GRAPH_KEY_BASE + ((verify_k as u64) * 1024) + (vb as u64)
}

/// Bit flag identifying Stage 0's pre-Engram CUDA Graph (`embed + Layer 0`), which runs while
/// CPU overlaps Layer-1 Engram peer fetch before launching the main `[Layer 1..end]` graph.
pub(super) const ENGRAM_PRE_GRAPH_FLAG: u64 = 1u64 << 62;

#[inline]
pub(super) const fn engram_pre_graph_key(main_key: u64) -> u64 {
    main_key | ENGRAM_PRE_GRAPH_FLAG
}

/// Shared deterministic resolver used by BOTH the non-blocking IB receiver queue and TP rank
/// workers so both sides agree 100% on `(graph_key, xfer_tokens, is_async_ring)`.
pub(super) fn resolve_step_graph_and_xfer<FD, FV>(
    frame: &PpWireFrame,
    has_decode: FD,
    has_verify: FV,
) -> (Option<(u64, usize)>, i32, bool)
where
    FD: Fn(usize) -> bool,
    FV: Fn(usize, usize) -> bool,
{
    let step = &frame.step;
    if (frame.mode & STEP_MODE_BASE_MASK) == STEP_MODE_VERIFY6_DSPARK {
        let verify_k = (step.input.max_q_len as usize).clamp(1, DSPARK_VERIFY_K);
        if let Some(vb) = step.graph_bucket
            && has_verify(vb, verify_k)
        {
            let xfer = (vb * verify_k) as i32;
            let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
            return (Some((verify_graph_key(vb, verify_k), vb)), xfer, is_async);
        }
        let xfer = step.input.num_tokens;
        let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (None, xfer, is_async);
    }

    if let Some(b) = step.graph_bucket
        && has_decode(b)
    {
        let xfer = b as i32;
        let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (Some((b as u64, b)), xfer, is_async);
    }
    let xfer = step.input.num_tokens;
    let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
    (None, xfer, is_async)
}

#[derive(Debug, Clone)]
pub(super) struct PrefetchedVerifyResult {
    pub(super) expected_pos: i32,
    pub(super) expected_tok: i32,
    pub(super) expected_seed: u64,
    pub(super) accepted_tokens: Vec<i32>,
    pub(super) new_drafts: Option<[i32; DSPARK_BLOCK_SIZE]>,
    pub(super) new_draft_origin: DraftOrigin,
    /// Positions the verify round that produced this result checked.
    pub(super) verify_len: usize,
}

#[derive(Debug, Default, Clone)]
pub(super) struct SpecSlotState {
    /// Next 5 drafted tokens `[d1..d5]` anchored at `(expected_anchor_pos, expected_anchor_tok)`.
    pub(super) pending_drafts: Option<(i32, i32, [i32; DSPARK_BLOCK_SIZE])>,
    pub(super) pending_draft_origin: DraftOrigin,
    pub(super) in_flight_draft_origin: DraftOrigin,
    /// Live `(logical_blk, phys_staging_blk)` mappings holding speculative KV for logical blocks
    /// crossed ahead of scheduler allocation (up to `staging_per_slot` concurrent blocks).
    pub(super) staged_blocks: Vec<(usize, i32)>,
    pub(super) staging_parity: usize,
    /// Cached verified output when a speculatively pre-launched PP micro-batch was drained
    /// ahead of a prefill / batch-shape transition.
    pub(super) prefetched_result: Option<PrefetchedVerifyResult>,
}

impl SpecSlotState {
    pub(super) fn clear(&mut self) {
        self.pending_drafts = None;
        self.pending_draft_origin = DraftOrigin::DsparkOnly;
        self.in_flight_draft_origin = DraftOrigin::DsparkOnly;
        self.staged_blocks.clear();
        self.prefetched_result = None;
    }

    #[inline]
    pub(super) fn staged_block_for(&self, lblk: usize) -> Option<i32> {
        self.staged_blocks
            .iter()
            .find(|&&(l, _)| l == lblk)
            .map(|&(_, sblk)| sblk)
    }

    #[inline]
    pub(super) fn free_staging_blocks(&self, cap: usize) -> usize {
        cap.saturating_sub(self.staged_blocks.len())
    }

    /// Allocates an unused physical staging block from `[staging_base + slot * cap .. + cap]`
    /// without evicting still-live staged logical blocks. Under `dcp_size > 1`, prefers a candidate
    /// whose DCP shard matches `lblk % dcp_size` so later `sblk -> real_blk` copies stay local.
    pub(super) fn allocate_staging_block(
        &mut self,
        staging_base: i32,
        slot: i32,
        cap: usize,
        lblk: usize,
        dcp_size: usize,
    ) -> Option<i32> {
        if let Some(existing) = self.staged_block_for(lblk) {
            return Some(existing);
        }
        if cap == 0 || self.staged_blocks.len() >= cap {
            return None;
        }
        let base = staging_base + slot * (cap as i32);
        let dcp = dcp_size.max(1);
        if dcp > 1 {
            let want_shard = lblk % dcp;
            for off in 0..cap {
                let idx = (self.staging_parity + off) % cap;
                let cand = base + (idx as i32);
                if (cand as usize) % dcp == want_shard
                    && !self.staged_blocks.iter().any(|&(_, sb)| sb == cand)
                {
                    self.staging_parity = (idx + 1) % cap;
                    self.staged_blocks.push((lblk, cand));
                    return Some(cand);
                }
            }
        }
        for off in 0..cap {
            let idx = (self.staging_parity + off) % cap;
            let cand = base + (idx as i32);
            if !self.staged_blocks.iter().any(|&(_, sb)| sb == cand) {
                self.staging_parity = (idx + 1) % cap;
                self.staged_blocks.push((lblk, cand));
                return Some(cand);
            }
        }
        None
    }

    /// Drops staged entries for logical blocks beyond `last_accepted_pos` (never committed).
    pub(super) fn prune_unreached(&mut self, last_accepted_pos: usize, block_size: usize) {
        let bs = block_size.max(1);
        self.staged_blocks
            .retain(|&(lblk, _)| last_accepted_pos >= lblk * bs);
    }

    /// The KV block copies `(staging block, real block)` of every staged logical block that now has
    /// a real physical block in `known_blocks`; their staging blocks are free again.
    pub(super) fn drain_ready_copies(&mut self, known_blocks: &[i32]) -> Vec<(i32, i32)> {
        let mut copies = Vec::new();
        self.staged_blocks.retain(|&(lblk, sblk)| {
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                let real_blk = known_blocks[lblk];
                if real_blk != sblk {
                    copies.push((sblk, real_blk));
                }
                false
            } else {
                true
            }
        });
        copies
    }

    /// Returns `true` when enough free staging blocks exist to prelaunch `[next_pos .. next_pos + draft_k]`
    /// across any 16-token KV block boundary without stalling the PP4 pipeline.
    pub(super) fn can_prelaunch_blocks(
        &self,
        next_pos: usize,
        draft_k: usize,
        block_size: usize,
        cap: usize,
        known_blocks: &[i32],
    ) -> bool {
        let bs = block_size.max(1);
        let start_lblk = next_pos / bs;
        let end_lblk = (next_pos + draft_k) / bs;
        let mut needed = 0usize;
        for lblk in start_lblk..=end_lblk {
            if self.staged_block_for(lblk).is_some() {
                continue;
            }
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                continue;
            }
            needed += 1;
        }
        self.free_staging_blocks(cap) >= needed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looped_pp_verify_k_ramp_and_tail_breakpoints() {
        let cases: &[(usize, usize)] = &[
            (1, 6),
            (2, 6),
            (3, 6),
            (4, 6),
            (5, 4),
            (6, 4),
            (7, 4),
            (8, 4),
            (9, 4),
            (11, 4),
            (12, 3),
            (15, 3),
            (16, 3),
            (32, 3),
            (64, 2),
        ];
        for &(c, exp_vk) in cases {
            assert_eq!(resolve_looped_pp_verify_k(c, true), exp_vk, "C={c}");
            assert_eq!(
                resolve_looped_pp_verify_k(c, false),
                DSPARK_VERIFY_K,
                "C={c} fixed"
            );
        }
    }
}
