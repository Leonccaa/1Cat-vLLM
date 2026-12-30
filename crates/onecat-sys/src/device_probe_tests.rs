// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A pipeline stage runs on one card and must put a CUDA context (and its VRAM) on that card only:
// not on the cards of the other stages that its device probe looks at, and not on card 0, the
// device a thread has before it chose one.

use std::process::Command;

use super::*;

/// Cards (PCI bus ids) on which `nvidia-smi` lists this process as a compute process.
fn cards_holding_a_context_of_this_process() -> Vec<String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,gpu_bus_id",
            "--format=csv,noheader",
        ])
        .output()
        .expect("nvidia-smi must run for this test");
    let pid = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let (app_pid, bus) = line.split_once(',')?;
            (app_pid.trim() == pid).then(|| bus.trim().to_string())
        })
        .collect()
}

/// One test, not several: the contexts of a process outlive the call that made them, so a second
/// test in the same process would see the first one's.
#[test]
#[ignore = "needs two visible GPUs and nvidia-smi"]
fn a_stage_start_up_creates_a_context_only_on_its_own_card() -> Result<()> {
    let mut devices = probe_all_devices()?;
    assert!(devices.len() >= 2, "the test needs two visible GPUs");
    let own = devices.len() - 1;
    let mut contexts_after = Vec::new();
    let mut note = |step: &str| {
        contexts_after.push((
            step.to_string(),
            cards_holding_a_context_of_this_process().len(),
        ))
    };

    note("probe_all_devices");
    let free = devices[own].measure_free()?;
    assert!(free <= devices[own].total_vram_bytes);
    note("measure_free of the own card");
    let own_id = own as i32;
    let sess = Session::new(own_id)?;
    note("Session::new");
    sess.bind_thread()?;
    note("bind_thread");
    let _pool = VramPool::new(&sess, 64 << 20)?;
    note("VramPool::new");
    let _pages = sess.alloc_paged(64 << 20, &[])?;
    note("Session::alloc_paged");
    let _ring = PinnedRing::new(&sess, 2, 1 << 20)?;
    note("PinnedRing::new");
    sess.sync()?;
    note("Session::sync");

    assert_eq!(
        contexts_after[0].1, 0,
        "probe_all_devices created a context"
    );
    for (step, count) in &contexts_after[1..] {
        assert_eq!(
            *count, 1,
            "{step}: {count} cards hold a context of this process, the own card only is allowed"
        );
    }
    Ok(())
}
