// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Multi-Scale & Turn-Boundary Recurrent-State Checkpoint Planning.

use onecat_kv::{CheckpointTier, HybridPrefixCache, SparseCheckpointPolicy};

use crate::request::VisionImageInput;

/// Default base periodic checkpoint stride for long hybrid/SWA prefills.
///
/// Short prompts (`<= 8192` tokens, `replay <= 8176`) add zero periodic overhead beyond their
/// replay boundary and any detected shared-prefix split boundaries. Long prompts (`> 8K` up to
/// `256K+`) scale this stride upward by powers of two to fit cleanly inside the finite
/// `prefix_state_slots` pool without self-eviction or chunk chopping.
pub(crate) const DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS: usize = 8_192;

/// Hard upper bound on total state checkpoint slots (periodic + replay) per single prompt
/// (prevents a single multi-hundred-K prompt from consuming the entire pool).
const MAX_CHECKPOINT_SLOTS_PER_PROMPT: usize = 16;

/// Minimum distance (in tokens) between a periodic checkpoint and `cached_tokens`, `replay`,
/// or a detected shared-prefix split boundary (`>= 129`, preventing Mini-PD `< 129`-token
/// tail chunks and avoiding wasted slots adjacent to existing boundaries).
pub(super) const MIN_PERIODIC_BOUNDARY_GAP_TOKENS: usize = 256;

/// Least distance of the spare checkpoint of a long prompt from its end: a question of that length
/// behind a document leaves it usable.
const END_CHECKPOINT_TOKENS: usize = 1_024;

/// State pools with fewer slots than this hold hardly more than the ends of the running chats.
pub(crate) const SMALL_STATE_POOL_SLOTS: usize = 8;

/// Adds one periodic checkpoint near the end of a long prompt, so that a prompt which differs only
/// at its end can resume there. It lies a whole number of prefill chunks after the target before
/// it, so that no pass is cut for it, and at least a retention interval minus a chunk before the
/// end: a difference in that last stretch then costs at most one interval.
pub(crate) fn add_tail_boundary(
    targets: &mut Vec<usize>,
    periodic: &mut Vec<usize>,
    prompt_len: usize,
    block_size: usize,
    cached_tokens: usize,
    chunk: usize,
    interval: usize,
) {
    if interval == 0 || chunk == 0 || block_size == 0 || prompt_len <= interval {
        return;
    }
    let replay = ((prompt_len - 1) / block_size) * block_size;
    let margin = interval
        .saturating_sub(chunk)
        .max(MIN_PERIODIC_BOUNDARY_GAP_TOKENS);
    let limit = replay.saturating_sub(margin);
    let anchor = targets
        .iter()
        .copied()
        .filter(|&t| t <= limit)
        .fold(cached_tokens, usize::max);
    let Some(span) = limit.checked_sub(anchor) else {
        return;
    };
    let at = (anchor + span / chunk * chunk) / block_size * block_size;
    if at >= cached_tokens + MIN_PERIODIC_BOUNDARY_GAP_TOKENS
        && targets
            .iter()
            .all(|&t| t.abs_diff(at) >= MIN_PERIODIC_BOUNDARY_GAP_TOKENS)
        && let Err(pos) = targets.binary_search(&at)
    {
        targets.insert(pos, at);
        let pos = periodic.partition_point(|&t| t < at);
        periodic.insert(pos, at);
    }
}

/// Where the last pass of a long prompt with these checkpoint `targets` can start so that a question
/// of [`END_CHECKPOINT_TOKENS`] at its end lies in it, and the passes from the target before to the
/// end stay as many: there, or further back if the last pass reads more anyway.
pub(crate) fn last_pass_boundary(
    targets: &[usize],
    prompt_len: usize,
    block_size: usize,
    cached_tokens: usize,
    chunk: usize,
    interval: usize,
) -> Option<usize> {
    let (&end, before) = targets.split_last()?;
    // Without a state at the end of the prompt, the last one is the start of a short open turn.
    let ends_prompt = end + 3 * block_size >= prompt_len;
    if interval == 0 || chunk == 0 || block_size == 0 || prompt_len <= interval || !ends_prompt {
        return None;
    }
    let before = before
        .last()
        .map_or(cached_tokens, |&t| t.max(cached_tokens));
    let left = end.saturating_sub(before);
    if left <= chunk {
        return None;
    }
    // Tokens in the last pass, if all before it are full: of the whole stretch, and of the wanted one.
    let in_last_pass = |tokens: usize| (tokens - 1) % chunk + 1;
    let tail = END_CHECKPOINT_TOKENS
        + in_last_pass(left).saturating_sub(in_last_pass(END_CHECKPOINT_TOKENS));
    (left >= tail + END_CHECKPOINT_TOKENS).then(|| (end - tail) / block_size * block_size)
}

/// Returns the block-aligned turn-end boundary strictly before `replay` when a prompt ends
/// with a short generation-prompt suffix after the final turn-delimiter token (`eos_token_ids`).
///
/// Multi-turn chat templates (e.g. ChatML `<|im_end|>`, Llama `<|eot_id|>`, Gemma `<end_of_turn>`)
/// append a short assistant/thinking header after the last turn delimiter. When that suffix crosses
/// a `block_size` (16-token) boundary, `replay` lands one or two blocks past the delimiter, so the
/// next turn diverging at that delimiter cannot rewind recurrent GDN/SSM state back from `replay`.
pub(crate) fn trailing_turn_boundary(
    prompt_tokens: &[i32],
    eos_token_ids: &[i32],
    block_size: usize,
    cached_tokens: usize,
) -> Option<usize> {
    if block_size == 0 || prompt_tokens.len() <= block_size || eos_token_ids.is_empty() {
        return None;
    }
    let replay = ((prompt_tokens.len() - 1) / block_size) * block_size;
    let scan_start = replay.saturating_sub(block_size.saturating_mul(2));
    // Tekken/Mistral models use `</s>` (2) in `eos_token_ids` and `[/INST]` (4) to close a user
    // turn; when an assistant header (e.g. `[THINK][/THINK]`) crosses a block edge after `[/INST]`,
    // the previous `</s>` is outside the scan window.
    let tekken_inst_close = eos_token_ids.contains(&2).then_some(4i32);
    let last_eos_idx = prompt_tokens[scan_start..]
        .iter()
        .rposition(|t| eos_token_ids.contains(t) || tekken_inst_close == Some(*t))
        .map(|rel| scan_start + rel)?;
    // A delimiter on the last token of a block (`(last_eos_idx + 1) % block_size == 0`) closes
    // that block completely inside the shared prefix; the boundary after it is the next block edge.
    let boundary = (last_eos_idx.saturating_add(1) / block_size) * block_size;
    let min_offset = cached_tokens.saturating_add(block_size.saturating_mul(2));
    (boundary >= min_offset && boundary < replay).then_some(boundary)
}

/// Plans sorted, deduplicated recurrent-state checkpoint offsets strictly inside
/// `(cached_tokens, prompt_len)` using pool-bounded multi-scale spacing.
#[cfg(test)]
pub(crate) fn plan_multiscale_boundaries(
    prompt_len: usize,
    block_size: usize,
    cached_tokens: usize,
    split_boundaries: &[usize],
    policy: SparseCheckpointPolicy,
    gdn_slot_capacity: usize,
    max_concurrency: usize,
) -> Vec<usize> {
    plan_multiscale_boundaries_with_roles(
        prompt_len,
        block_size,
        cached_tokens,
        split_boundaries,
        policy,
        gdn_slot_capacity,
        max_concurrency,
    )
    .0
}

/// Plans `(all_targets, periodic_targets, split_targets)` strictly inside `(cached_tokens, prompt_len)`.
///
/// - `split_targets`: detected shared-prefix fork boundaries (protected `is_fork = true`, never
///   demoted to `Superseded`).
/// - `periodic_targets`: interior periodic mid-prompt checkpoints (`CheckpointTier::Periodic`).
/// - Remaining entries in `all_targets`: terminal replay endpoint (`CheckpointTier::Endpoint`).
#[cfg(test)]
fn plan_multiscale_boundaries_with_roles(
    prompt_len: usize,
    block_size: usize,
    cached_tokens: usize,
    split_boundaries: &[usize],
    policy: SparseCheckpointPolicy,
    gdn_slot_capacity: usize,
    max_concurrency: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    plan_multiscale_boundaries_with_turn(
        prompt_len,
        block_size,
        cached_tokens,
        split_boundaries,
        None,
        policy,
        gdn_slot_capacity,
        max_concurrency,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_multiscale_boundaries_with_turn(
    prompt_len: usize,
    block_size: usize,
    cached_tokens: usize,
    split_boundaries: &[usize],
    turn_boundary: Option<usize>,
    policy: SparseCheckpointPolicy,
    gdn_slot_capacity: usize,
    max_concurrency: usize,
    pass_tokens: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if block_size == 0 || prompt_len <= block_size {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let replay = ((prompt_len - 1) / block_size) * block_size;
    let min_split_offset = cached_tokens.saturating_add(block_size.saturating_mul(2));
    let mut split_targets = Vec::new();
    if policy.retain_split_boundaries {
        // Require >= 2 blocks past `cached_tokens` so 1-block RadixTree leaf stubs never chop
        // prefill into a decode-path M=16 step or consume an extra state endpoint slot.
        for &b in split_boundaries {
            if b >= min_split_offset && b <= replay && b.is_multiple_of(block_size) {
                split_targets.push(b);
            }
        }
    }
    // A trailing turn-delimiter block strictly before `replay` (within <= 2*block_size) replaces
    // the adjacent `replay` endpoint as a fork-protected split target: zero extra slot over
    // `max_total_slots`, zero M=16 prefill chop, and immune to session `Superseded` demotion.
    let active_turn = turn_boundary.filter(|&tb| {
        policy.retain_replay_boundary
            && tb >= min_split_offset
            && tb < replay
            && tb.is_multiple_of(block_size)
    });
    if let Some(tb) = active_turn {
        split_targets.push(tb);
    }
    split_targets.sort_unstable();
    split_targets.dedup();
    if policy.retention_interval_tokens == 0 {
        let mut targets =
            policy.plan_boundaries(prompt_len, block_size, cached_tokens, &split_targets);
        if let Some(tb) = active_turn {
            targets.retain(|&t| t != replay);
            if targets.binary_search(&tb).is_err() {
                targets.push(tb);
                targets.sort_unstable();
            }
        }
        return (targets, Vec::new(), split_targets);
    }

    let mut targets = split_targets.clone();
    let mut periodic_targets = Vec::new();
    let terminal_endpoint = if let Some(tb) = active_turn {
        tb
    } else {
        if policy.retain_replay_boundary && replay > cached_tokens && replay > 0 {
            targets.push(replay);
        }
        replay
    };

    let target_docs = max_concurrency.max(1);
    let max_total_slots = if gdn_slot_capacity < 2 {
        1
    } else {
        (gdn_slot_capacity / target_docs).clamp(1, MAX_CHECKPOINT_SLOTS_PER_PROMPT)
    };
    let max_periodic = max_total_slots.saturating_sub(1);
    if max_periodic == 0 {
        targets.sort_unstable();
        targets.dedup();
        return (targets, Vec::new(), split_targets);
    }

    let base_grid = (policy.retention_interval_tokens / block_size).max(1) * block_size;
    let min_gap = MIN_PERIODIC_BOUNDARY_GAP_TOKENS
        .min(base_grid)
        .max(block_size);
    let periodic_limit = terminal_endpoint.saturating_sub(min_gap);
    if periodic_limit >= base_grid {
        let mut stride = base_grid;
        while periodic_limit / stride > max_periodic {
            let next = stride.saturating_mul(2);
            if next <= stride {
                break;
            }
            stride = next;
        }

        // A turn that one pass reads is not cut in two for a checkpoint on its way: the one at its end
        // takes the rank of a periodic one, so that it stays when the next turn supersedes it.
        let one_pass = prompt_len.saturating_sub(cached_tokens) <= pass_tokens;
        let mut passed = false;
        let mut last_periodic = 0usize;
        let mut periodic_count = 0usize;
        let mut pos = stride;
        while pos <= periodic_limit && periodic_count < max_periodic {
            last_periodic = pos;
            periodic_count += 1;
            if pos >= cached_tokens.saturating_add(min_gap)
                && targets.iter().all(|&t| t.abs_diff(pos) >= min_gap)
            {
                passed = true;
                if !one_pass {
                    targets.push(pos);
                    periodic_targets.push(pos);
                }
            }
            match pos.checked_add(stride) {
                Some(next) => pos = next,
                None => break,
            }
        }

        // Multi-scale tail refinement: when coarse doubling leaves unused budget, bisect the
        // trailing span `(last_periodic, periodic_limit]` down to `base_grid`.
        let mut step = stride / 2;
        while step >= base_grid && periodic_count < max_periodic {
            let cand = last_periodic.saturating_add(step);
            if cand <= periodic_limit {
                last_periodic = cand;
                periodic_count += 1;
                if cand >= cached_tokens.saturating_add(min_gap)
                    && targets.iter().all(|&t| t.abs_diff(cand) >= min_gap)
                {
                    passed = true;
                    if !one_pass {
                        targets.push(cand);
                        periodic_targets.push(cand);
                    }
                }
            }
            step /= 2;
        }
        if one_pass && passed && active_turn.is_none() && targets.contains(&terminal_endpoint) {
            periodic_targets.push(terminal_endpoint);
        }
    }

    targets.sort_unstable();
    targets.dedup();
    periodic_targets.sort_unstable();
    periodic_targets.dedup();
    (targets, periodic_targets, split_targets)
}

/// Refreshes recency & FlashStates `state_cost` priority on ALL resident `Periodic` and shared
/// `is_fork` ancestors strictly before `matched_blocks`, skipping obsolete `Superseded` parents.
pub(crate) fn touch_resident_ancestors(
    hc: &mut HybridPrefixCache,
    resident: &[u64],
    matched_blocks: usize,
    block_size: usize,
) {
    hc.touch_resident_ancestors_fast(resident, matched_blocks, block_size);
}

/// Where a prompt's states are saved that others may go on from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SharedCheckpoints {
    /// Where another prompt left the same path, sorted.
    forks: Vec<usize>,
    /// Where the last message ends, if a state is saved there in place of one at the prompt's end.
    turn_end: Option<usize>,
    /// A state shortly before or behind another one of the prompt. It never costs one that may still
    /// be asked for its place, and gives way to all of them.
    spare: Option<usize>,
}

impl SharedCheckpoints {
    /// `planned` are the protected ones of a plan, `detected` those of them where paths part.
    pub(super) fn new(planned: Vec<usize>, turn_end: Option<usize>, detected: &[usize]) -> Self {
        let turn_end = turn_end.filter(|t| planned.contains(t) && !detected.contains(t));
        let mut forks = planned;
        forks.retain(|&t| Some(t) != turn_end);
        Self {
            forks,
            turn_end,
            spare: None,
        }
    }

    pub(super) fn set_spare(&mut self, at: usize) {
        self.spare = Some(at);
    }

    pub(super) fn add_fork(&mut self, at: usize) {
        self.turn_end = self.turn_end.filter(|&t| t != at);
        self.spare = self.spare.filter(|&t| t != at);
        if let Err(place) = self.forks.binary_search(&at) {
            self.forks.insert(place, at);
        }
    }

    /// Leaves only those for which `keep` holds; a state saved at another one is no longer protected.
    pub(super) fn retain(&mut self, keep: impl Fn(&usize) -> bool) {
        self.forks.retain(&keep);
        self.turn_end = self.turn_end.filter(&keep);
    }

    /// The rank of the state saved at `at`, one of `periodic` or not.
    pub(super) fn tier(&self, periodic: &[usize], at: usize) -> CheckpointTier {
        if self.spare == Some(at) {
            CheckpointTier::Superseded
        } else if periodic.binary_search(&at).is_ok() {
            CheckpointTier::Periodic
        } else {
            CheckpointTier::Endpoint
        }
    }

    pub(super) fn is_fork(&self, at: usize) -> bool {
        self.forks.binary_search(&at).is_ok()
    }

    pub(super) fn turn_end(&self) -> Option<usize> {
        self.turn_end
    }
}

/// Where a prompt is cut at one of its pictures: at the last block boundary up to the picture's end,
/// which every prompt with this picture at this place shares whatever text follows, and at the first
/// one behind it, which also a prompt reaches that repeats that text up to there.
pub(crate) fn picture_boundaries(
    img: &VisionImageInput,
    prompt_len: usize,
    block_size: usize,
) -> impl Iterator<Item = usize> {
    let end = img.token_offset.saturating_add(img.num_vision_tokens);
    let within = end.min(prompt_len - 1) / block_size * block_size;
    let behind = end.div_ceil(block_size) * block_size;
    [
        (within > 0).then_some(within),
        (behind > within && behind < prompt_len).then_some(behind),
    ]
    .into_iter()
    .flatten()
}

/// Computes the FlashStates incremental rebuild span for a checkpoint at `token_count`.
#[inline]
pub(crate) fn checkpoint_rebuild_tokens(
    token_count: usize,
    tier: CheckpointTier,
    is_fork: bool,
    checkpoint_targets: &[usize],
) -> usize {
    if tier == CheckpointTier::Periodic && !is_fork {
        let prev = checkpoint_targets
            .iter()
            .copied()
            .take_while(|&t| t < token_count)
            .last()
            .unwrap_or(0);
        token_count.saturating_sub(prev).max(1)
    } else {
        token_count
    }
}
