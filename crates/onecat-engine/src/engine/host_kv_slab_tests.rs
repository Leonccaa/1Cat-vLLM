// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

#[test]
fn overflow_requires_every_rank_and_wake_recomputes_the_limit() {
    let registry = SharedHostKvRegistry::new();
    registry.register_capacity(36_096, 37_682, 12);
    registry.register_capacity(37_773, 37_773, 0);
    assert_eq!(registry.rank_limits(36_096, 37_682), (36_096, 36_096, 0));
    assert_eq!(registry.rank_limits(37_773, 37_773), (36_096, 37_773, 0));

    registry.clear();
    registry.register_capacity(49_904, 60_000, 16);
    registry.register_capacity(49_324, 60_000, 13);
    assert_eq!(registry.rank_limits(49_904, 60_000), (49_324, 60_000, 13));
    assert_eq!(registry.rank_limits(49_324, 60_000), (49_324, 60_000, 13));
}

#[test]
fn hicache_gives_text_all_that_its_state_snapshots_cannot_take() {
    // Mistral 5 Nano with FP8 KV, `--hicache-gb 64`: 17 GB per rank, half of it for the state
    // tier.
    let (kv, state) = (102_528usize, 7_102_464usize);
    let budget = 17_179_869_184usize - 1209 * state;
    for (state_tier, blocks, snapshots) in [(true, 73_350, 151), (false, 41_970, 604)] {
        let (text, cap) = hicache_limits(budget, state, 1, state_tier);
        assert_eq!(text / kv, blocks);
        assert_eq!(cap, snapshots);
        assert!(text + cap * state <= budget);
    }
    assert_eq!(hicache_limits(budget, 0, 1, false), (budget, 0));
}
