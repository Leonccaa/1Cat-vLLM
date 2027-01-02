// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The recurrent-state checkpoint where the open turn of a chat starts.
//!
//! The next prompt of a chat repeats this one up to the end of its last finished answer. What follows, the
//! open turn, often comes back changed: clients wrap the current question in instructions or context
//! that they leave out of the history. The checkpoint at the end of the prompt is then of no use, the
//! one at the start of the open turn is.
//!
//! Which of the two a chat needs shows with a later turn: either that prompt still contains the end of
//! an earlier one, or it only shares what came before an open turn that followed an answer, which the
//! third turn of a chat is the first to show. Until then both are planned,
//! the turn start as a checkpoint that costs no other one its slot, unless chats branch off there.
//! Only the turns whose history a prompt contains are asked: what one chat does says nothing about
//! another, which may come from another client.

use std::collections::VecDeque;

use onecat_kv::CheckpointTier;

use super::ContinuousScheduler;
use super::prefix::{AdmittedPrefixPlan, picture_boundaries};
use super::prefix_boundaries::{MIN_PERIODIC_BOUNDARY_GAP_TOKENS, trailing_turn_boundary};
use crate::request::GenerateRequest;

/// Turns remembered to recognise how a client repeats its history. A turn is two hashes, and only
/// the latest one of a chat matters, so this covers far more chats than any state pool holds.
const REMEMBERED_TURNS: usize = 256;

/// A block boundary of a prompt: its token count and the hash of everything before it.
#[derive(Clone, Copy)]
struct Boundary {
    tokens: usize,
    hash: u64,
}

struct SeenTurn {
    turn_start: Boundary,
    end: Boundary,
    /// Whether its prompt continues an earlier one of the same turn, as after a tool call.
    continued: bool,
    /// Whether it starts behind an answer, and not where the turns of other chats can start too.
    after_answer: bool,
}

/// The end and the start of the open turn of the latest prompts, one entry per turn.
#[derive(Default)]
pub(super) struct SeenTurns {
    turns: VecDeque<SeenTurn>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum History {
    /// No earlier turn of this prompt is known.
    Unknown,
    /// An earlier prompt is part of this one: the client sends back what it sent.
    Repeated,
    /// This prompt shares the history of an earlier one, but not that one's open turn.
    Rewritten,
}

/// What the remembered turns say about a prompt.
struct Recognised {
    history: History,
    /// Hashes and lengths of open turns that this prompt left out of its history.
    left_out: Vec<(u64, usize)>,
    /// Where the earlier turns of this chat started, but for one that other chats can start too.
    earlier_starts: Vec<usize>,
    /// Whether another chat started its first turn at the same place.
    shares_start: bool,
    /// The entry of the same turn that this prompt continues.
    continues: Option<usize>,
}

impl SeenTurns {
    /// How the prompt with the block hashes `keys`, whose open turn starts at `turn_start` tokens,
    /// repeats the turns before it. Prompts of the same turn, as in a tool loop, say nothing. A turn
    /// that this prompt left out counts only if no other chat can start one there.
    fn recognise(&self, keys: &[u64], block_size: usize, turn_start: usize) -> Recognised {
        let contains = |b: Boundary| keys.get(b.tokens / block_size - 1) == Some(&b.hash);
        let (mut left_out, mut earlier_starts) = (Vec::new(), Vec::new());
        let (mut repeated, mut rewritten) = (false, false);
        for t in &self.turns {
            if t.turn_start.tokens >= turn_start {
                continue;
            }
            if t.after_answer && contains(t.turn_start) {
                earlier_starts.push(t.turn_start.tokens);
            }
            if contains(t.end) {
                repeated = true;
            } else if t.after_answer && contains(t.turn_start) {
                rewritten = true;
                left_out.push((t.end.hash, t.end.tokens - t.turn_start.tokens));
            }
        }
        let history = if repeated {
            left_out.clear();
            History::Repeated
        } else if rewritten {
            History::Rewritten
        } else {
            History::Unknown
        };
        let continues = self.turns.iter().position(|t| {
            t.turn_start.tokens == turn_start && contains(t.turn_start) && contains(t.end)
        });
        let shares_start = self.turns.iter().any(|t| {
            !t.after_answer
                && t.turn_start.tokens == turn_start
                && contains(t.turn_start)
                && !contains(t.end)
        });
        Recognised {
            history,
            left_out,
            earlier_starts,
            shares_start,
            continues,
        }
    }

    fn remember(
        &mut self,
        turn_start: Boundary,
        after_answer: bool,
        end: Boundary,
        seen: &Recognised,
    ) {
        // A prompt that is planned again, or the choices of one request, continues nothing: only a
        // longer prompt of the turn shows that it is a loop.
        let continued = seen.continues.is_some_and(|entry| {
            let earlier = &self.turns[entry];
            earlier.continued || earlier.end.tokens < end.tokens
        });
        if let Some(entry) = seen.continues {
            self.turns.remove(entry);
        } else if self.turns.len() == REMEMBERED_TURNS {
            self.turns.pop_front();
        }
        self.turns.push_back(SeenTurn {
            turn_start,
            end,
            continued,
            after_answer,
        });
    }

    /// Whether the prompt that ends at the block `end` continues an earlier one of its turn.
    fn continues_turn(&self, end: u64) -> bool {
        self.turns.iter().any(|t| t.continued && t.end.hash == end)
    }
}

fn insert_sorted(targets: &mut Vec<usize>, at: usize) {
    if let Err(pos) = targets.binary_search(&at) {
        targets.insert(pos, at);
    }
}

impl ContinuousScheduler {
    /// The last block boundary at or before the open turn of `req`, if its state can be cached there.
    fn turn_start_checkpoint(&self, req: &GenerateRequest) -> Option<usize> {
        self.hybrid_cache.as_ref()?;
        let bs = self.kv_pool.block_size();
        // A drafter that lags one token behind also needs the token after the checkpoint.
        let shared = req
            .sampling
            .turn_start?
            .tokens
            .min(req.prompt_tokens.len())
            .checked_sub(usize::from(self.mtp_prefix_next))?;
        let at = shared.checked_div(bs)? * bs;
        (at > 0).then_some(at)
    }

    /// Adds the start of the open turn to the checkpoints of a newly admitted prompt, as far as its
    /// chat is known to need it.
    ///
    /// A chat that repeats its prompts needs nothing but their ends. For one that rewrites the open
    /// turn, the end only serves another prompt of the same turn: it is left out if that saves less
    /// than the smallest checkpoint distance, and otherwise takes no slot from a turn start, however
    /// long the open turn is ([`Self::turn_end_slot`] has the one exception). It stays all the same
    /// if the turn start is skipped because saving it would cost a pass. While the chat has
    /// shown neither, the end stays as it is and the turn start gives way to every other
    /// checkpoint, unless other chats branch off there.
    ///
    /// A request that `resumed` after a preemption ends with the answer it had got so far. It is not
    /// remembered: that prompt is no longer one the client sent. `saves_inside` tells whether a pass
    /// of this prompt can save a state on its way.
    pub(super) fn plan_turn_start(
        &mut self,
        req: &GenerateRequest,
        plan: &mut AdmittedPrefixPlan,
        resumed: bool,
        saves_inside: bool,
    ) {
        let Some(at) = self.turn_start_checkpoint(req) else {
            return;
        };
        let Some(&end) = plan.checkpoint_targets.last() else {
            return;
        };
        let block_size = self.kv_pool.block_size();
        // The delimiter near the end of a short turn is not a point that chats branch from: with the
        // turn start known, the checkpoint there gives way to the one of the next turn.
        let delimiter = trailing_turn_boundary(
            &req.prompt_tokens,
            &self.eos_token_ids,
            block_size,
            plan.cached_tokens,
        );
        if delimiter == Some(end) {
            plan.split_checkpoints.retain(|&t| t != end);
        }
        self.drop_picture_checkpoints(req, plan, at);
        // What tells the next prompt that this one came back unchanged must lie in the open turn.
        let last_block = (req.prompt_tokens.len() - 1) / block_size * block_size;
        let told_by = if end > at { end } else { last_block };
        if told_by <= at {
            return;
        }
        let seen = self.with_admission_keys(
            &req.prompt_tokens,
            &req.vision_images,
            req.lora_hash(),
            |keys| {
                let hash = |tokens: usize| keys.get(tokens / block_size - 1).copied();
                let seen = self.seen_turns.recognise(keys, block_size, at);
                (seen, hash(at), hash(told_by))
            },
        );
        let (seen, Some(at_hash), Some(end_hash)) = seen else {
            return;
        };
        let boundary = |tokens, hash| Boundary { tokens, hash };
        if !resumed {
            let after_answer = req.sampling.turn_start.is_some_and(|t| t.after_answer);
            self.seen_turns.remember(
                boundary(at, at_hash),
                after_answer,
                boundary(told_by, end_hash),
                &seen,
            );
        }
        // The ends saved before this chat had shown how it goes on, or in a tool loop that is over.
        if let Some(hc) = self.hybrid_cache.as_mut() {
            // This prompt resumes at the state behind the system prompt, so nothing else shows that
            // chats branch off there. The next turn of one of them must not take its slot.
            if seen.shares_start {
                hc.mark_fork(at_hash);
            }
            for &(end, open_turn) in &seen.left_out {
                hc.make_periodic(end, open_turn);
            }
        }
        let history = seen.history;
        if at >= end || history == History::Repeated {
            return;
        }
        // A rewritten turn leaves a branch in the prefix tree where it started. Behind an answer,
        // no other chat takes it, so this prompt saves no state there.
        let own_branch = |t: &usize| *t != end && seen.earlier_starts.contains(t);
        plan.checkpoint_targets.retain(|t| !own_branch(t));
        plan.split_checkpoints.retain(|t| !own_branch(t));
        let end_left_out =
            history == History::Rewritten && end - at < MIN_PERIODIC_BOUNDARY_GAP_TOKENS;
        // A state this close behind the one the prompt resumes from saves less than a pass costs.
        let resumed_at = plan.cached_tokens;
        let close = |t: usize| t < resumed_at + MIN_PERIODIC_BOUNDARY_GAP_TOKENS;
        let far_enough = at >= resumed_at + 2 * block_size;
        let left_out = far_enough
            && close(at)
            && self.costs_a_pass(req.prompt_tokens.len(), resumed_at, at, saves_inside);
        if far_enough && !left_out {
            if resumed_at > 0 {
                plan.checkpoint_targets.retain(|&t| t >= at || !close(t));
                plan.split_checkpoints.retain(|&t| t >= at || !close(t));
            }
            // The end of a turn that one pass reads can have the rank of a periodic checkpoint, in place
            // of one on the way. Here the turn start is the state that stays.
            plan.periodic_checkpoints.retain(|&t| t != end);
            let too_close =
                |t: &usize| *t != at && t.abs_diff(at) < MIN_PERIODIC_BOUNDARY_GAP_TOKENS;
            let periodic = std::mem::take(&mut plan.periodic_checkpoints);
            plan.checkpoint_targets
                .retain(|t| !(too_close(t) && periodic.binary_search(t).is_ok()));
            plan.periodic_checkpoints = periodic
                .into_iter()
                .filter(|t| *t != at && !too_close(t))
                .collect();
            insert_sorted(&mut plan.checkpoint_targets, at);
            // Where other chats branch off, as behind a shared system prompt, the checkpoint keeps
            // the rank it has without a turn start.
            if history == History::Unknown && !plan.split_checkpoints.is_fork(at) {
                insert_sorted(&mut plan.periodic_checkpoints, at);
            }
            self.keep_within_state_slots(plan, at);
        }
        if history == History::Unknown {
            return;
        }
        plan.split_checkpoints.retain(|&t| t != end);
        if end_left_out && !left_out {
            plan.checkpoint_targets.retain(|&t| t != end);
        } else {
            insert_sorted(&mut plan.periodic_checkpoints, end);
        }
    }

    /// Whether the state at `at`, inside the first pass of a prompt that resumes at `resumed_at`, cuts
    /// that pass, also if it `saves_inside`.
    fn costs_a_pass(
        &self,
        prompt_len: usize,
        resumed_at: usize,
        at: usize,
        saves_inside: bool,
    ) -> bool {
        let pass_end = prompt_len.min(resumed_at + self.prefill_chunk_limit(prompt_len));
        !self.tail_snapshots && (!saves_inside || pass_end.saturating_sub(at) > self.split_saves)
    }

    /// Prompts whose checkpoints the state pool should hold at the same time.
    pub(super) fn prompts_sharing_pool(&self) -> usize {
        self.max_concurrency.max(4)
    }

    /// Leaves out the checkpoints at pictures in a pool without a slot for one beside the start and
    /// the end of the open turn of every prompt: they only serve another question about the same
    /// picture, and as points to branch from they would outlive the turn starts of other chats. The
    /// first one at a picture stays if it saves at least as much again as the turn start.
    fn drop_picture_checkpoints(
        &self,
        req: &GenerateRequest,
        plan: &mut AdmittedPrefixPlan,
        at: usize,
    ) {
        let slots = self
            .hybrid_cache
            .as_ref()
            .map_or(0, |hc| hc.gdn_slot_capacity());
        if slots >= 3 * self.prompts_sharing_pool() {
            return;
        }
        let end = plan.checkpoint_targets.last().copied();
        for img in &req.vision_images {
            let cuts =
                || picture_boundaries(img, req.prompt_tokens.len(), self.kv_pool.block_size());
            let kept = cuts().next().filter(|&t| t >= 2 * at);
            for cut in cuts().filter(|&t| Some(t) != kept) {
                plan.split_checkpoints.retain(|&t| t != cut);
                if cut != at && Some(cut) != end {
                    plan.checkpoint_targets.retain(|&t| t != cut);
                }
            }
        }
    }

    /// Leaves out the oldest periodic checkpoints of a plan that has more of them than the pool has
    /// state slots: the pool would otherwise keep those and drop the turn start at `at`.
    fn keep_within_state_slots(&self, plan: &mut AdmittedPrefixPlan, at: usize) {
        let Some(hc) = self.hybrid_cache.as_ref() else {
            return;
        };
        while plan.checkpoint_targets.len() > hc.gdn_slot_capacity() {
            let Some(i) = plan.periodic_checkpoints.iter().position(|&t| t != at) else {
                return;
            };
            let oldest = plan.periodic_checkpoints.remove(i);
            plan.checkpoint_targets.retain(|&t| t != oldest);
        }
    }

    /// Tokens of the open turn of `req` before `token_count`, if that lies behind the turn start.
    pub(super) fn open_turn_tokens(
        &self,
        req: &GenerateRequest,
        token_count: usize,
    ) -> Option<usize> {
        let at = self.turn_start_checkpoint(req)?;
        (token_count > at).then(|| token_count - at)
    }

    /// [`Self::open_turn_tokens`] if the state at the turn start is kept too: all that a checkpoint at
    /// `token_count` then saves on top of it.
    pub(super) fn kept_beside_turn_start(
        &self,
        req: &GenerateRequest,
        token_count: usize,
    ) -> Option<usize> {
        let open_turn = self.open_turn_tokens(req, token_count)?;
        let start = self.checkpoint_hash(req, token_count - open_turn)?;
        self.hybrid_cache
            .as_ref()?
            .contains(start)
            .then_some(open_turn)
    }

    /// A slot for the end of the open turn in a pool whose slots all hold turn starts. A tool loop
    /// comes back to that end, so once the turn is known to be one, its end may displace a
    /// checkpoint that saves less than its `open_turn` tokens.
    pub(super) fn turn_end_slot(&mut self, end: u64, open_turn: usize) -> Option<i32> {
        if !self.seen_turns.continues_turn(end) {
            return None;
        }
        let hc = self.hybrid_cache.as_mut()?;
        hc.outweighs_an_endpoint(open_turn)
            .then(|| hc.alloc_checkpoint_slot())?
    }

    /// The slot for a new state checkpoint at `end_len` of this sequence, and the tier it is saved
    /// with. `restore_pin`: see `maybe_plan_gdn_save`.
    pub(super) fn alloc_state_checkpoint(
        &mut self,
        seq_idx: usize,
        end_len: usize,
        tier: CheckpointTier,
        boundary_hash: u64,
        restore_pin: &mut Option<u64>,
    ) -> (Option<i32>, CheckpointTier) {
        if tier == CheckpointTier::Superseded {
            return (self.alloc_spare_checkpoint(), tier);
        }
        let predecessor = self.replaced_checkpoint(seq_idx, end_len, tier);
        // With a host tier a periodic checkpoint need not give way to the states on the GPU: one of
        // them moves to the host instead.
        let demote_for_it = tier == CheckpointTier::Periodic && self.host_tier_backs_small_pool();
        let mut tier = tier;
        let mut allocated = if let Some(ref mut hc) = self.hybrid_cache {
            // The end of a tool round takes the place of the one before it, whatever that holds.
            // Unless another continuation has superseded that one meanwhile.
            if tier == CheckpointTier::Periodic
                && let Some(old) = predecessor.and_then(|h| hc.get(h))
                && old.tier != CheckpointTier::Superseded
            {
                tier = old.tier;
            }
            match predecessor {
                Some(old) => hc
                    .alloc_successor_slot(tier, old, boundary_hash, *restore_pin == Some(old))
                    .map(|(slot, taken)| {
                        if taken && *restore_pin == Some(old) {
                            *restore_pin = None;
                        }
                        slot
                    }),
                None => hc
                    .alloc_checkpoint_slot_with_tier(tier)
                    .or_else(|| demote_for_it.then(|| hc.alloc_checkpoint_slot()).flatten()),
            }
        } else {
            None
        };
        if allocated.is_none()
            && let Some(open_turn) = self.open_turn_tokens(&self.running[seq_idx].req, end_len)
        {
            allocated = self.turn_end_slot(boundary_hash, open_turn);
            tier = CheckpointTier::Endpoint;
        }
        self.sync_state_unit_evictions(true);
        (allocated, tier)
    }

    /// The checkpoint that the one at `token_count` of `req` makes obsolete: for the start of a turn
    /// the start of the turn before it, whichever checkpoint the request itself was restored from.
    /// The end of a turn never replaces a turn start that is kept beside it.
    pub(super) fn extended_checkpoint(
        &self,
        req: &GenerateRequest,
        token_count: usize,
        restored: Option<u64>,
    ) -> Option<u64> {
        let hc = self.hybrid_cache.as_ref()?;
        let at = self.turn_start_checkpoint(req);
        if at != Some(token_count) {
            let restored = restored?;
            let start_is_kept = self.kept_beside_turn_start(req, token_count).is_some();
            let same_turn = hc.get(restored).is_some_and(|e| Some(e.token_count) > at);
            return (same_turn || !start_is_kept).then_some(restored);
        }
        let before = token_count / self.kv_pool.block_size() - 1;
        self.with_admission_keys(
            &req.prompt_tokens,
            &req.vision_images,
            req.lora_hash(),
            |keys| {
                keys.iter().take(before).rev().copied().find(|&h| {
                    hc.get(h)
                        .is_some_and(|e| e.tier != CheckpointTier::Periodic)
                })
            },
        )
    }

    /// The checkpoint that the one at `end_len` of this sequence will supersede when it commits, if
    /// its slot may be given to that one. Not with a host tier: an evicted state is kept there, and
    /// copying the predecessor out would run before a copy that brings it in the same step.
    pub(super) fn replaced_checkpoint(
        &self,
        seq_idx: usize,
        end_len: usize,
        tier: CheckpointTier,
    ) -> Option<u64> {
        let seq = &self.running[seq_idx];
        if self.l2_state_cache.is_some()
            || self.kv_pool.has_hicache()
            || seq.split_checkpoints.is_fork(end_len)
        {
            return None;
        }
        let old = self.extended_checkpoint(&seq.req, end_len, seq.restored_prefix_hash)?;
        // Of the periodic checkpoints only the end of a turn replaces one: the end it continues.
        let continues_turn = || {
            let restored = self.hybrid_cache.as_ref()?.get(old)?.token_count;
            self.open_turn_tokens(&seq.req, restored)
        };
        let replaces = tier == CheckpointTier::Endpoint
            || (seq.checkpoint_targets.last() == Some(&end_len) && continues_turn().is_some());
        replaces.then_some(old)
    }
}

#[cfg(test)]
#[path = "turn_start_tests.rs"]
pub(super) mod tests;

#[cfg(test)]
#[path = "turn_start_picture_tests.rs"]
mod picture_tests;

#[cfg(test)]
#[path = "turn_start_client_tests.rs"]
mod client_tests;
