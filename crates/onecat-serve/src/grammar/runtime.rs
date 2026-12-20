// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
//! Keep the matcher aligned with both visible text and committed UTF-8 fragments.
use llguidance::Matcher;
use llguidance::toktrie::{SimpleVob, TokEnv};

pub(super) struct MatcherRuntime {
    pub(super) matcher: Matcher,
    pub(super) initial: Matcher,
    pub(super) tok_env: TokEnv,
    pub(super) consumed_prefix: Vec<u8>,
    pub(super) pending: Vec<u32>,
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
            let toks = self.tok_env.tokenize_bytes(delta);
            if self.tok_env.tok_trie().decode_raw(&toks) == delta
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
            let toks = self.tok_env.tokenize_bytes(active);
            if self.tok_env.tok_trie().decode_raw(&toks) != active {
                return Err("prefix bytes cannot be represented in active vocabulary".into());
            }
            self.matcher
                .consume_tokens(&toks)
                .map_err(|e| format!("llguidance consume_tokens failed: {e}"))?;
            self.consumed_prefix.extend_from_slice(active);
        }
        Ok(())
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
