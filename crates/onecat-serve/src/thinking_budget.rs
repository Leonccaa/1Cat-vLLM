// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Commit-driven `ThinkingBudgetMask` with native MTP/DFlash2 speculative verify
// and 0%-overhead unconstrained fast-path bypass.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use onecat_engine::request::TokenMaskProvider;

use crate::parsers::{DSML_V32_IMPLICIT_TOOL_OPENS, DSML_V41_IMPLICIT_TOOL_OPENS};

const THINK_PHASE_PENDING_OPEN: u8 = 0;
const THINK_PHASE_IN_THINKING: u8 = 1;
const THINK_PHASE_CLOSED: u8 = 2;

pub(crate) fn single_token_bitmask(token_id: i32, vocab_size: usize) -> Vec<u32> {
    let mut bits = vec![0u32; vocab_size.div_ceil(32)];
    if token_id >= 0 && (token_id as usize) < vocab_size {
        let idx = token_id as usize;
        bits[idx >> 5] |= 1u32 << (idx & 31);
    }
    bits
}

/// Forces the model's reasoning close tag at `budget_tokens`, then delegates to any inner grammar.
///
/// State transitions are driven strictly by [`TokenMaskProvider::on_token_committed`] (never by
/// mutating state inside mask queries), so speculative verify rounds (`MTP` / `DFlash2`) stay
/// active throughout thinking and answering, and [`TokenMaskProvider::is_unconstrained_for_next`]
/// keeps every non-boundary step on the 0%-overhead unconstrained fast path.
pub struct ThinkingBudgetMask {
    budget_tokens: usize,
    close_token_id: i32,
    close_tag: &'static str,
    open_token_id: Option<i32>,
    implicit_thinking: bool,
    inner: Option<Arc<dyn TokenMaskProvider>>,
    phase: AtomicU8,
    thinking_steps: AtomicUsize,
    committed_tokens: AtomicUsize,
}

impl ThinkingBudgetMask {
    pub fn new(
        budget_tokens: usize,
        close_token_id: i32,
        close_tag: &'static str,
        implicit_thinking: bool,
        inner: Option<Arc<dyn TokenMaskProvider>>,
    ) -> Self {
        let initial_phase = if implicit_thinking {
            THINK_PHASE_IN_THINKING
        } else {
            THINK_PHASE_PENDING_OPEN
        };
        Self {
            budget_tokens: budget_tokens.max(1),
            close_token_id,
            close_tag,
            open_token_id: None,
            implicit_thinking,
            inner,
            phase: AtomicU8::new(initial_phase),
            thinking_steps: AtomicUsize::new(0),
            committed_tokens: AtomicUsize::new(0),
        }
    }

    pub fn with_open_think_token(mut self, open_token_id: Option<i32>) -> Self {
        self.open_token_id = open_token_id;
        self
    }

    fn prefix_opens_thinking(prefix: &str) -> bool {
        let trimmed = prefix.trim_start();
        trimmed.starts_with("<think>")
            || trimmed.starts_with("<thinking>")
            || trimmed.starts_with("[THINK]")
            || trimmed.starts_with("<|content_thinking|>")
            || trimmed.starts_with("<|message_model|><|content_thinking|>")
            || trimmed.starts_with("<|channel>thought")
            || trimmed.starts_with("<|channel>")
            || trimmed.starts_with("<|start|>assistant to=self<|message|>")
            || trimmed.starts_with("to=self<|message|>")
    }

    fn prefix_closes_thinking(&self, prefix: &str) -> bool {
        if prefix.contains(self.close_tag) {
            return true;
        }
        if self.close_tag == "</think>"
            && prefix
                .trim_start()
                .strip_prefix("<thinking>")
                .is_some_and(|rest| rest.contains("</thinking>"))
        {
            return true;
        }
        if DSML_V41_IMPLICIT_TOOL_OPENS
            .iter()
            .chain(DSML_V32_IMPLICIT_TOOL_OPENS.iter())
            .any(|tag| prefix.contains(tag))
        {
            return true;
        }
        if self.implicit_thinking
            && ((self.close_tag == "</think>" && prefix.contains("<tool_call>"))
                || (self.close_tag == "[/THINK]" && prefix.contains("[TOOL_CALLS]")))
        {
            return true;
        }
        false
    }

    fn effective_phase(&self, prefix: &str) -> u8 {
        let p = self.phase.load(Ordering::Acquire);
        if p == THINK_PHASE_CLOSED || self.prefix_closes_thinking(prefix) {
            return THINK_PHASE_CLOSED;
        }
        if p == THINK_PHASE_IN_THINKING {
            return THINK_PHASE_IN_THINKING;
        }
        if Self::prefix_opens_thinking(prefix) {
            let _ = self.phase.compare_exchange(
                THINK_PHASE_PENDING_OPEN,
                THINK_PHASE_IN_THINKING,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            return THINK_PHASE_IN_THINKING;
        }
        THINK_PHASE_PENDING_OPEN
    }

    fn should_allow_open_think(&self, prefix: &str) -> bool {
        !self.implicit_thinking
            && self.phase.load(Ordering::Acquire) == THINK_PHASE_PENDING_OPEN
            && prefix.is_empty()
            && self.committed_tokens.load(Ordering::Acquire) == 0
    }

    fn open_tag_for_close(&self) -> &'static str {
        if self.close_tag == "[/THINK]" {
            "[THINK]"
        } else {
            "<think>"
        }
    }

    fn build_thinking_spec_masks(
        &self,
        closed_prefix: &str,
        draft_tokens: &[i32],
        base_step: usize,
        vocab_size: usize,
    ) -> Vec<Option<Vec<u32>>> {
        let mut masks: Vec<Option<Vec<u32>>> = Vec::with_capacity(draft_tokens.len() + 1);
        for j in 0..=draft_tokens.len() {
            if j > 0 && draft_tokens[j - 1] == self.close_token_id {
                if let Some(ref inner) = self.inner
                    && let Some(tail) =
                        inner.spec_verify_bitmasks(closed_prefix, &draft_tokens[j..], vocab_size)
                {
                    masks.extend(tail);
                } else {
                    masks.resize_with(draft_tokens.len() + 1, || None);
                }
                return masks;
            }
            if base_step + j >= self.budget_tokens {
                masks.push(Some(single_token_bitmask(self.close_token_id, vocab_size)));
            } else {
                masks.push(None);
            }
        }
        masks
    }
}

impl TokenMaskProvider for ThinkingBudgetMask {
    fn set_pending_tokens(&self, tokens: &[u32]) {
        if let Some(inner) = &self.inner {
            inner.set_pending_tokens(tokens);
        }
    }

    fn on_token_committed(&self, token_id: i32) {
        if let Some(inner) = &self.inner {
            inner.on_token_committed(token_id);
        }
        let prev_committed = self.committed_tokens.fetch_add(1, Ordering::AcqRel);
        match self.phase.load(Ordering::Acquire) {
            THINK_PHASE_CLOSED => {}
            THINK_PHASE_IN_THINKING => {
                if token_id == self.close_token_id {
                    self.phase.store(THINK_PHASE_CLOSED, Ordering::Release);
                } else {
                    self.thinking_steps.fetch_add(1, Ordering::AcqRel);
                }
            }
            _ => {
                if token_id == self.close_token_id {
                    self.phase.store(THINK_PHASE_CLOSED, Ordering::Release);
                } else if self.open_token_id == Some(token_id) {
                    self.phase.store(THINK_PHASE_IN_THINKING, Ordering::Release);
                } else if self.inner.is_some()
                    || (self.open_token_id.is_some() && prev_committed >= 3)
                {
                    self.phase.store(THINK_PHASE_CLOSED, Ordering::Release);
                }
            }
        }
    }

    fn is_unconstrained_for_next(&self, prefix: &str, num_positions: usize) -> bool {
        match self.effective_phase(prefix) {
            THINK_PHASE_CLOSED => self
                .inner
                .as_ref()
                .is_none_or(|m| m.is_unconstrained_for_next(prefix, num_positions)),
            THINK_PHASE_IN_THINKING => {
                if self.inner.is_some() {
                    return false;
                }
                let step = self.thinking_steps.load(Ordering::Acquire);
                step.saturating_add(num_positions) <= self.budget_tokens
            }
            _ => {
                if self.inner.is_some() || self.open_token_id.is_none() {
                    return false;
                }
                num_positions <= self.budget_tokens
            }
        }
    }

    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        if self.effective_phase(prefix) == THINK_PHASE_IN_THINKING {
            let step = self.thinking_steps.load(Ordering::Acquire);
            if step >= self.budget_tokens {
                let mut mask = vec![0u8; vocab_size];
                if self.close_token_id >= 0 && (self.close_token_id as usize) < vocab_size {
                    mask[self.close_token_id as usize] = 1;
                }
                return Some(mask);
            }
            return None;
        }
        let mut mask = self
            .inner
            .as_ref()
            .and_then(|m| m.allowed_token_mask(prefix, vocab_size))?;
        if self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
            && open_id >= 0
            && (open_id as usize) < mask.len()
        {
            mask[open_id as usize] = 1;
        }
        Some(mask)
    }

    fn allowed_token_bitmask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        if self.effective_phase(prefix) == THINK_PHASE_IN_THINKING {
            let step = self.thinking_steps.load(Ordering::Acquire);
            if step >= self.budget_tokens {
                return Some(single_token_bitmask(self.close_token_id, vocab_size));
            }
            return None;
        }
        let mut bits = self
            .inner
            .as_ref()
            .and_then(|m| m.allowed_token_bitmask(prefix, vocab_size))?;
        if self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
            && open_id >= 0
            && (open_id as usize) < vocab_size
        {
            let idx = open_id as usize;
            bits[idx >> 5] |= 1u32 << (idx & 31);
        }
        Some(bits)
    }

    fn forced_tokens(&self, prefix: &str, vocab_size: usize) -> Vec<i32> {
        if self.effective_phase(prefix) == THINK_PHASE_IN_THINKING {
            if self.thinking_steps.load(Ordering::Acquire) >= self.budget_tokens {
                return vec![self.close_token_id];
            }
            return Vec::new();
        }
        if self.should_allow_open_think(prefix) && self.open_token_id.is_some() {
            return Vec::new();
        }
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |m| m.forced_tokens(prefix, vocab_size))
    }

    fn spec_verify_bitmasks(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        let phase = self.effective_phase(prefix);
        if phase == THINK_PHASE_IN_THINKING {
            let base_step = self.thinking_steps.load(Ordering::Acquire);
            let closed_prefix = format!("{prefix}{}", self.close_tag);
            let masks =
                self.build_thinking_spec_masks(&closed_prefix, draft_tokens, base_step, vocab_size);
            return masks.iter().any(Option::is_some).then_some(masks);
        }
        if phase == THINK_PHASE_PENDING_OPEN
            && self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
        {
            if draft_tokens.first().copied() == Some(open_id) {
                let mut pos0 = self
                    .inner
                    .as_ref()
                    .and_then(|m| m.allowed_token_bitmask(prefix, vocab_size));
                if let Some(ref mut bits) = pos0
                    && open_id >= 0
                    && (open_id as usize) < vocab_size
                {
                    let idx = open_id as usize;
                    bits[idx >> 5] |= 1u32 << (idx & 31);
                }
                let closed_prefix = format!("{}{}", self.open_tag_for_close(), self.close_tag);
                let tail = self.build_thinking_spec_masks(
                    &closed_prefix,
                    &draft_tokens[1..],
                    0,
                    vocab_size,
                );
                let mut masks = Vec::with_capacity(draft_tokens.len() + 1);
                masks.push(pos0);
                masks.extend(tail);
                return masks.iter().any(Option::is_some).then_some(masks);
            }
            let mut masks = self
                .inner
                .as_ref()
                .and_then(|m| m.spec_verify_bitmasks(prefix, draft_tokens, vocab_size))?;
            if let Some(Some(bits)) = masks.first_mut()
                && open_id >= 0
                && (open_id as usize) < vocab_size
            {
                let idx = open_id as usize;
                bits[idx >> 5] |= 1u32 << (idx & 31);
            }
            return Some(masks);
        }
        self.inner
            .as_ref()
            .and_then(|m| m.spec_verify_bitmasks(prefix, draft_tokens, vocab_size))
    }

    fn supports_spec_verify(&self, prefix: &str) -> bool {
        self.inner
            .as_ref()
            .is_none_or(|m| m.supports_spec_verify(prefix))
    }
}

/// Resolves `(enable_thinking, thinking_budget)` for OpenAI `/v1/chat/completions`, honoring
/// `enable_thinking`, `thinking_token_budget` (aliases `thinking_budget` / `max_thinking_tokens`),
/// and optional Anthropic-style `thinking: { type, budget_tokens }` (#1862).
pub fn resolve_openai_thinking_controls(
    enable_thinking: Option<bool>,
    thinking_token_budget: Option<usize>,
    thinking: Option<&crate::anthropic_types::AnthropicThinkingConfig>,
) -> (Option<bool>, Option<usize>) {
    let eff_enable = enable_thinking
        .or_else(|| thinking.map(|th| !th.kind.eq_ignore_ascii_case("disabled")))
        .or_else(|| (thinking_token_budget == Some(0)).then_some(false));
    if eff_enable == Some(false) {
        return (Some(false), None);
    }
    let budget = thinking_token_budget.filter(|&b| b > 0).or_else(|| {
        thinking
            .filter(|th| !th.kind.eq_ignore_ascii_case("disabled"))
            .and_then(|th| th.budget_tokens)
            .filter(|&b| b > 0)
    });
    (eff_enable, budget)
}

/// Wraps an optional base token mask with [`ThinkingBudgetMask`] when a positive budget and
/// model closing-reasoning token are both present.
pub fn wrap_thinking_budget(
    base_mask: Option<Arc<dyn TokenMaskProvider>>,
    budget: Option<usize>,
    close_think_token: Option<(i32, &'static str)>,
    open_think_token: Option<i32>,
    implicit_thinking: bool,
) -> Option<Arc<dyn TokenMaskProvider>> {
    if let (Some(b), Some((close_id, close_tag))) = (budget.filter(|&n| n > 0), close_think_token) {
        Some(Arc::new(
            ThinkingBudgetMask::new(b, close_id, close_tag, implicit_thinking, base_mask)
                .with_open_think_token(open_think_token),
        ))
    } else {
        base_mask
    }
}
