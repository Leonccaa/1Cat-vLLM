// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Harmony may send several messages to self. Charge body IDs at commit,
//! including IDs accepted in the same draft as the opening header.
use crate::ServeState;
use crate::parsers::ParserFamily;
use crate::thinking_budget::{single_token_bitmask, wrap_thinking_budget};
use onecat_engine::request::TokenMaskProvider;
use std::sync::{Arc, Mutex};

type Mask = Option<Arc<dyn TokenMaskProvider>>;
pub(crate) type Counter = Option<Arc<GlimmerBudget>>;

impl ServeState {
    pub(crate) fn budget_mask(
        &self,
        inner: Mask,
        limit: Option<usize>,
        implicit: bool,
    ) -> (Mask, Counter) {
        if self.parser_family == ParserFamily::MuseGlimmer
            && let Some(limit) = limit.filter(|n| *n > 0)
            && let Some((close, "<|eom|>")) = self.close_think_token
        {
            let mask = Arc::new(GlimmerBudget {
                limit,
                close,
                inner,
                pieces: self.vocab_pieces.clone(),
                recipient: self.self_recipient,
                cursor: Mutex::new(Cursor::new(implicit)),
            });
            return (Some(mask.clone()), Some(mask));
        }
        (
            wrap_thinking_budget(
                inner,
                limit,
                self.close_think_token,
                self.open_think_token,
                implicit,
            ),
            None,
        )
    }
}

pub(crate) struct GlimmerBudget {
    pub limit: usize,
    close: i32,
    inner: Mask,
    pieces: Arc<Vec<String>>,
    recipient: Option<usize>,
    cursor: Mutex<Cursor>,
}

const INITIAL: &str = " to=self<|message|>";
const REOPEN: &str = "assistant to=self<|message|>";

#[derive(Clone, Copy)]
struct Cursor {
    header: Option<&'static str>,
    inside: bool,
    used: usize,
    segments: usize,
}

impl Cursor {
    fn new(implicit: bool) -> Self {
        Self {
            header: (!implicit).then_some(INITIAL),
            inside: implicit,
            used: 0,
            segments: usize::from(implicit),
        }
    }

    fn advance(&mut self, piece: &str) {
        if self.inside {
            if matches!(piece, "<|eom|>" | "<|eot|>") {
                self.inside = false;
            } else {
                self.used += 1;
            }
        } else if piece == "<|start|>" {
            self.header = Some(REOPEN);
        } else if let Some(rest) = self.header {
            let rest = if rest == INITIAL && !piece.starts_with(' ') {
                INITIAL.trim_start()
            } else {
                rest
            };
            self.header = rest.strip_prefix(piece);
            if self.header == Some("") {
                self.header = None;
                self.inside = true;
                self.segments += 1;
            }
        }
    }
}

impl GlimmerBudget {
    fn snapshot(&self) -> Cursor {
        *self.cursor.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn counts(&self) -> (usize, usize) {
        let c = self.snapshot();
        (c.used, c.segments)
    }

    fn advance(&self, c: &mut Cursor, id: i32) {
        if let Some(piece) = self.pieces.get(id as usize) {
            c.advance(piece);
        }
    }

    fn constrain(&self, c: Cursor, size: usize, base: Option<Vec<u32>>) -> Option<Vec<u32>> {
        if c.inside {
            return (c.used >= self.limit).then(|| single_token_bitmask(self.close, size));
        }
        // Keep user and tool recipients available. Even a split spelling
        // of the self header has zero body allowance after exhaustion.
        if c.used >= self.limit
            && c.header == Some("=self<|message|>")
            && let Some(id) = self.recipient.filter(|&id| id < size)
        {
            let mut bits = base.unwrap_or_else(|| vec![u32::MAX; size.div_ceil(32)]);
            bits[id / 32] &= !(1 << (id % 32));
            return Some(bits);
        }
        base
    }
}

impl TokenMaskProvider for GlimmerBudget {
    fn set_pending_tokens(&self, ids: &[u32]) {
        if let Some(inner) = &self.inner {
            inner.set_pending_tokens(ids);
        }
    }

    fn on_token_committed(&self, id: i32) {
        if let Some(inner) = &self.inner {
            inner.on_token_committed(id);
        }
        self.advance(
            &mut self.cursor.lock().unwrap_or_else(|e| e.into_inner()),
            id,
        );
    }

    fn is_unconstrained_for_next(&self, _: &str, positions: usize) -> bool {
        self.inner.is_none() && self.snapshot().used.saturating_add(positions) <= self.limit
    }

    fn allowed_token_mask(&self, prefix: &str, size: usize) -> Option<Vec<u8>> {
        let bits = self.allowed_token_bitmask(prefix, size)?;
        Some(
            (0..size)
                .map(|i| ((bits[i / 32] >> (i % 32)) & 1) as u8)
                .collect(),
        )
    }

    fn allowed_token_bitmask(&self, prefix: &str, size: usize) -> Option<Vec<u32>> {
        let c = self.snapshot();
        let base = self
            .inner
            .as_ref()
            .filter(|_| !c.inside)
            .and_then(|m| m.allowed_token_bitmask(prefix, size));
        self.constrain(c, size, base)
    }

    fn supports_spec_verify(&self, _: &str) -> bool {
        self.inner.is_none()
    }

    fn spec_verify_bitmasks(
        &self,
        _: &str,
        drafts: &[i32],
        size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        // Verify on a copy. A rejected suffix must never consume real budget.
        let mut c = self.snapshot();
        let mut masks = Vec::with_capacity(drafts.len() + 1);
        for &id in drafts {
            masks.push(self.constrain(c, size, None));
            self.advance(&mut c, id);
        }
        masks.push(self.constrain(c, size, None));
        masks.iter().any(Option::is_some).then_some(masks)
    }
}

#[cfg(test)]
#[path = "glimmer_budget_tests.rs"]
mod tests;
