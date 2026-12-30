// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — A slot of a `SlotRing` has one owner until its claim is dropped.

use std::sync::Arc;

use anyhow::Result;

use super::slot_ring::SlotRing;

#[test]
fn a_claim_fails_while_every_slot_is_owned_and_gets_the_one_that_is_dropped() -> Result<()> {
    let ring = SlotRing::new(vec![10, 20]);
    let first = ring.claim()?;
    let second = ring.claim()?;
    // One lock per statement: a slot with two owners has to fail the test, not block it.
    let first_value = *first.lock()?;
    let second_value = *second.lock()?;
    assert_ne!(first_value, second_value, "two owners of one slot");

    let Err(error) = ring.claim() else {
        panic!("a slot was handed out while both were owned");
    };
    assert_eq!(error.to_string(), "all 2 slots of the ring are claimed");
    drop(second);
    assert_eq!(*ring.claim()?.lock()?, second_value);
    drop(first);
    Ok(())
}

#[test]
fn a_claim_dropped_by_a_panicking_owner_frees_its_slot() -> Result<()> {
    let ring = SlotRing::new(vec![1]);
    let owner = Arc::clone(&ring);
    let panicked = std::thread::spawn(move || {
        let claim = owner.claim().expect("the only slot is free");
        let _guard = claim.lock().expect("unpoisoned");
        panic!("the owner fails while it holds the slot");
    })
    .join();
    assert!(panicked.is_err());
    let claim = ring.claim()?;
    // The slot's own mutex is poisoned, which the next owner reports.
    assert!(claim.lock().is_err());
    Ok(())
}
