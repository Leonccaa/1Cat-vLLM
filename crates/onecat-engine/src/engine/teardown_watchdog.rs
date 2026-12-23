// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Teardown watchdog shared by the pipeline stages, the coordinator and the
// single-process engine: a process whose rank threads never come back still gives its cards back.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use tracing::error;

use super::types::{SharedState, WorkerCmd};

/// Teardown bound and exit code after a failure.
const ABNORMAL_EXIT: (u64, i32) = (5, 1);
/// Teardown bound and exit code of a requested shutdown.
const REQUESTED_EXIT: (u64, i32) = (10, 0);

/// Ends the process if a teardown has not finished in time.
pub(crate) struct TeardownWatchdog {
    finished: Arc<AtomicBool>,
}

impl TeardownWatchdog {
    /// Arms the watchdog with the bound and the exit code of the stage teardown: 5 s and code 1
    /// after a failure, 10 s and code 0 for a requested shutdown.
    pub(crate) fn for_exit(pp_stage: usize, abnormal_exit: bool) -> Self {
        let (timeout_secs, exit_code) = if abnormal_exit {
            ABNORMAL_EXIT
        } else {
            REQUESTED_EXIT
        };
        Self::arm(pp_stage, timeout_secs, exit_code)
    }

    /// Ends the process with `exit_code` if the watchdog is still armed `timeout_secs` from now.
    /// Dropping the handle leaves it armed, which is what a process on its way out wants: the
    /// exit handlers that run after `main` are then covered as well.
    pub(crate) fn arm(pp_stage: usize, timeout_secs: u64, exit_code: i32) -> Self {
        let finished = Arc::new(AtomicBool::new(false));
        let finished_c = Arc::clone(&finished);
        let _ = std::thread::Builder::new()
            .name("onecat-teardown-wd".to_string())
            .spawn(move || {
                std::thread::sleep(Duration::from_secs(timeout_secs));
                if finished_c.load(Ordering::Acquire) {
                    return;
                }
                error!(
                    pp_stage,
                    timeout_secs, "teardown timed out; forcing process exit to release VRAM"
                );
                // Not `std::process::exit`: the teardown may be stuck inside the driver, and the exit
                // handlers of the CUDA runtime would wait for it.
                onecat_ops::host::exit_without_handlers(exit_code);
            });
        Self { finished }
    }

    /// Runs a teardown that joins rank threads under the watchdog. A rank that is stuck inside
    /// the driver, or that waits for a peer that failed, never comes back, and the process would
    /// keep its cards; the watchdog ends the process then. If the teardown comes back, the
    /// process lives on.
    pub(crate) fn bounded(pp_stage: usize, abnormal_exit: bool, teardown: impl FnOnce()) {
        let watchdog = Self::for_exit(pp_stage, abnormal_exit);
        teardown();
        watchdog.disarm();
    }

    /// The teardown has finished and the process lives on.
    pub(crate) fn disarm(self) {
        self.finished.store(true, Ordering::Release);
    }
}

/// Own TP threads during all fallible boot operations. On failure the CUDA resources
/// must be released before the caller can retry or the process starts unloading CUDA.
pub(super) struct StartingRanks {
    pub(super) pp_stage: usize,
    pub(super) txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    pub(super) handles: Vec<JoinHandle<()>>,
}

pub(super) fn stop_ranks(txs: &[std_mpsc::Sender<WorkerCmd>], handles: &mut Vec<JoinHandle<()>>) {
    for tx in txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for worker in handles.drain(..) {
        let _ = worker.join();
    }
}

impl Drop for StartingRanks {
    fn drop(&mut self) {
        // Ranks are left only when the boot failed. One that waits for a failed peer never
        // comes back, so the join is bounded like the teardown of a stage.
        if !self.handles.is_empty() {
            TeardownWatchdog::bounded(self.pp_stage, true, || {
                stop_ranks(&self.txs, &mut self.handles);
            });
        }
    }
}

/// The shutdown of an engine: stops the transport to other groups, then stops and joins the
/// coordinator and the rank threads, all of it under the watchdog. On a pipeline the coordinator
/// joins the ranks of stage 0; without a pipeline it is the scheduler.
pub(super) fn shutdown_engine(
    shared: &SharedState,
    pp_stage: usize,
    stop_transport: impl FnOnce(),
    coordinator: &mut Option<JoinHandle<()>>,
    txs: &[std_mpsc::Sender<WorkerCmd>],
    workers: &mut Vec<JoinHandle<()>>,
) {
    // A coordinator that ended before the shutdown was requested ended on a failure.
    let abnormal_exit = shared.coordinator_exited.load(Ordering::Acquire);
    if shared.shutdown.swap(true, Ordering::SeqCst) {
        return;
    }
    TeardownWatchdog::bounded(pp_stage, abnormal_exit, || {
        stop_transport();
        shared.wake.notify_all();
        if let Some(coordinator) = coordinator.take() {
            let _ = coordinator.join();
        }
        stop_ranks(txs, workers);
    });
}

#[cfg(test)]
#[path = "teardown_watchdog_tests.rs"]
pub(crate) mod tests;
