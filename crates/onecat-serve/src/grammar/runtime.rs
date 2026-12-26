// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Keep the matcher aligned with both visible text and committed UTF-8 fragments.
use llguidance::Matcher;
use llguidance::toktrie::{SimpleVob, TokEnv};

pub(super) struct MatcherRuntime {
    pub(super) matcher: Matcher,
    pub(super) initial: Matcher,
    pub(super) tok_env: TokEnv,
    pub(super) consumed_prefix: Vec<u8>,
    pub(super) pending: Vec<u32>,
    pub(super) committed: Vec<u32>,
    pub(super) has_explicit_eos: bool,
}

impl MatcherRuntime {
    pub(super) fn sync_to_prefix(&mut self, active: &str) -> Result<(), String> {
        let visible = active.as_bytes();
        if self.pending.is_empty() {
            return self.sync_bytes(visible);
        }
        // The detokenizer withholds whole tokens, including any leading ASCII
        // in a token ending in a partial code point. Apply that suffix exactly once.
        let mut full = visible.to_vec();
        for &id in &self.pending {
            let trie = self.tok_env.tok_trie();
            if id >= trie.vocab_size() as u32 {
                return Err("out-of-range pending token".into());
            }
            full.extend_from_slice(trie.token(id));
        }
        self.sync_bytes(&full)
    }

    fn sync_bytes(&mut self, active: &[u8]) -> Result<(), String> {
        if !self.matcher.is_error()
            && let Some(delta) = active.strip_prefix(self.consumed_prefix.as_slice())
        {
            if delta.is_empty() {
                return Ok(());
            }
            if let Some(toks) = self.tokens_for(delta)
                && self.matcher.consume_tokens(&toks).is_ok()
            {
                self.consumed_prefix.extend_from_slice(delta);
                return Ok(());
            }
        }
        // Rewind, noncanonical token boundaries or an earlier failed transition.
        // llguidance discards the parser on a failed consume, so reset()
        // on that matcher cannot recover. The initial snapshot shares lexer caches.
        self.matcher = self.initial.clone();
        self.consumed_prefix.clear();
        if !active.is_empty() {
            let toks = self
                .tokens_for(active)
                .ok_or("prefix bytes cannot be represented in active vocabulary")?;
            self.matcher
                .consume_tokens(&toks)
                .map_err(|e| format!("llguidance consume_tokens failed: {e}"))?;
            self.consumed_prefix.extend_from_slice(active);
        }
        Ok(())
    }

    /// Reads `bytes` as the ids the model committed, as far back as they match. Text alone
    /// cannot tell a control token from the same characters spelled out.
    fn tokens_for(&self, bytes: &[u8]) -> Option<Vec<u32>> {
        let trie = self.tok_env.tok_trie();
        let mut rest = bytes;
        let mut from = self.committed.len();
        while from > 0
            && !rest.is_empty()
            && let Some(head) =
                rest.strip_suffix(trie.decode(&[self.committed[from - 1]]).as_slice())
        {
            rest = head;
            from -= 1;
        }
        let mut toks = self.tok_env.tokenize_bytes(rest);
        if trie.decode_raw(&toks) != rest {
            return None;
        }
        toks.extend_from_slice(&self.committed[from..]);
        Some(toks)
    }

    pub(super) fn compute_vob(&mut self) -> Result<SimpleVob, String> {
        if self.matcher.is_error() {
            return Err(self
                .matcher
                .get_error()
                .unwrap_or_else(|| "llguidance matcher entered error state".to_string()));
        }
        if self.matcher.is_stopped() {
            let mut vob = self.tok_env.tok_trie().eos_token_set();
            if !self.has_explicit_eos {
                vob.set_all(false);
            }
            return Ok(vob);
        }
        self.matcher
            .compute_mask_or_eos()
            .map_err(|e| format!("llguidance compute_mask failed: {e}"))
    }
}
