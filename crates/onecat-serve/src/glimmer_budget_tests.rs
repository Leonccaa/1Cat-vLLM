// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

fn mask(limit: usize) -> GlimmerBudget {
    GlimmerBudget {
        limit,
        close: 4,
        inner: None,
        recipient: Some(1),
        pieces: Arc::new(
            [
                " to",
                "=self",
                "<|message|>",
                "body",
                "<|eom|>",
                "<|start|>",
                "assistant",
                "=user",
                "to",
                "=",
                "self",
            ]
            .map(str::to_owned)
            .to_vec(),
        ),
        cursor: Mutex::new(Cursor::new(false)),
    }
}

fn commit(m: &GlimmerBudget, ids: &[i32]) {
    for &id in ids {
        m.on_token_committed(id);
    }
}

#[test]
fn opening_draft_charges_body_and_discards_rejected_suffix() {
    let m = mask(2);
    let drafts = [0, 1, 2, 3, 3, 3];
    let bits = m.spec_verify_bitmasks("", &drafts, 11).unwrap();
    assert_eq!(bits[5], Some(vec![1 << 4]));
    assert_eq!(m.counts(), (0, 0));
    commit(&m, &drafts[..4]);
    assert_eq!(m.counts(), (1, 1));
    assert!(m.is_unconstrained_for_next("", 1));
    assert!(!m.is_unconstrained_for_next("", 2));
    commit(&m, &[3]);
    assert_eq!(m.allowed_token_bitmask("", 11), Some(vec![1 << 4]));
}

#[test]
fn reentry_shares_remaining_budget_and_keeps_user_available() {
    let m = mask(3);
    commit(&m, &[8, 1, 2, 3, 4]);
    let draft = [5, 6, 0, 1, 2, 3, 3, 4, 5, 6, 0, 7, 2, 3];
    let bits = m.spec_verify_bitmasks("", &draft, 11).unwrap();
    assert_eq!(bits[7], Some(vec![1 << 4]));
    let recipient = bits[11].as_ref().unwrap()[0];
    assert_eq!(recipient & (1 << 1), 0);
    assert_ne!(recipient & (1 << 7), 0);
    commit(&m, &draft);
    assert_eq!(m.counts(), (3, 2));
    assert!(m.allowed_token_mask("", 11).is_none());
}

#[test]
fn split_recipient_cannot_replenish_exhausted_budget() {
    let m = mask(1);
    commit(&m, &[0, 1, 2, 3, 4, 5, 6, 0, 9, 10, 2]);
    assert_eq!(m.allowed_token_bitmask("", 11), Some(vec![1 << 4]));
    assert_eq!(m.counts(), (1, 2));
}

#[test]
fn usage_distinguishes_natural_close_and_exhaustion() {
    use crate::openai_types::Usage;
    let m = Arc::new(mask(2));
    commit(&m, &[0, 1, 2, 3, 4]);
    let usage =
        || serde_json::to_value(Usage::with_cache(3, 0, 15).with_budget(&Some(m.clone()))).unwrap();
    assert_eq!(
        usage()["completion_tokens_details"]["thinking_budget_hit"],
        false
    );
    commit(&m, &[5, 6, 0, 1, 2, 3, 4]);
    assert_eq!(
        usage()["completion_tokens_details"],
        serde_json::json!({
            "reasoning_tokens":2,"reasoning_segments":2,"thinking_budget":2,
            "thinking_budget_hit":true,"thinking_budget_enforced":true
        })
    );
}
