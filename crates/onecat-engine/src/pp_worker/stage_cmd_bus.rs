// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Broadcast FIFO command bus for local TP stage worker threads.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::{Result, bail};
use tracing::error;

use super::wire::PpWireFrame;
use crate::engine::teardown_watchdog::TeardownWatchdog;

#[derive(Clone)]
pub(super) enum StageRankCmd {
    Step {
        step_seq: u64,
        async_recv_gen: Option<u64>,
        frame: Arc<PpWireFrame>,
    },
    Shutdown,
}

const STAGE_CMD_SPIN_ITERS: usize = 4096;

struct StageCmdQueue {
    base_seq: u64,
    waiters: usize,
    shutdown: bool,
    cmds: VecDeque<(usize, StageRankCmd)>,
}

/// Broadcast FIFO command bus for local TP rank threads: replaces `W` sequential `mpsc::send`
/// futex wakes with a single `Condvar::notify_all()` plus a brief bounded spin-wait.
pub(super) struct StageCmdBus {
    published: AtomicU64,
    world_size: usize,
    queue: Mutex<StageCmdQueue>,
    cv: Condvar,
}

impl StageCmdBus {
    pub(super) fn new(world_size: usize) -> Self {
        Self {
            published: AtomicU64::new(0),
            world_size,
            queue: Mutex::new(StageCmdQueue {
                base_seq: 0,
                waiters: 0,
                shutdown: false,
                cmds: VecDeque::with_capacity(8),
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn push(&self, cmd: StageRankCmd) -> Result<()> {
        let mut q = self
            .queue
            .lock()
            .map_err(|_| anyhow::anyhow!("PP stage command bus mutex poisoned"))?;
        if q.shutdown {
            bail!("PP stage command bus already shut down");
        }
        q.cmds.push_back((self.world_size, cmd));
        self.published.fetch_add(1, Ordering::Release);
        if q.waiters > 0 {
            self.cv.notify_all();
        }
        Ok(())
    }

    pub(super) fn shutdown(&self) {
        if let Ok(mut q) = self.queue.lock()
            && !q.shutdown
        {
            q.shutdown = true;
            q.cmds.push_back((self.world_size, StageRankCmd::Shutdown));
            self.published.fetch_add(1, Ordering::Release);
            if q.waiters > 0 {
                self.cv.notify_all();
            }
        }
    }

    /// Stops and joins the ranks of a start that failed in one rank, so the error leaves no
    /// thread behind. A rank that finished its init waits at this bus and comes back. A peer of
    /// the failed rank that is inside a collective or at the barrier never does, and the exit
    /// handlers of the process would wait for it inside the driver: the join is bounded like the
    /// teardown of a stage after a failure, and the process then ends with the code its error
    /// would give. The cause is logged first, because the caller never gets to report it then.
    pub(super) fn stop_ranks_of_failed_start(
        &self,
        pp_stage: usize,
        cause: &anyhow::Error,
        ranks: Vec<JoinHandle<()>>,
    ) {
        error!(pp_stage, error = %format_args!("{cause:#}"), "PP stage start failed; stopping its ranks");
        TeardownWatchdog::bounded(pp_stage, true, || {
            self.shutdown();
            for rank in ranks {
                let _ = rank.join();
            }
        });
    }

    pub(super) fn recv(&self, next_seq: &mut u64) -> Option<StageRankCmd> {
        let want = *next_seq;
        for _ in 0..STAGE_CMD_SPIN_ITERS {
            if self.published.load(Ordering::Acquire) > want {
                break;
            }
            std::hint::spin_loop();
        }
        let mut q = self.queue.lock().ok()?;
        if want >= q.base_seq + (q.cmds.len() as u64) {
            q.waiters += 1;
            while want >= q.base_seq + (q.cmds.len() as u64) {
                q = self.cv.wait(q).ok()?;
            }
            q.waiters -= 1;
        }
        let idx = want.checked_sub(q.base_seq)? as usize;
        let cmd = {
            let entry = q.cmds.get_mut(idx)?;
            entry.0 = entry.0.saturating_sub(1);
            entry.1.clone()
        };
        while q.cmds.front().is_some_and(|(rem, _)| *rem == 0) {
            q.cmds.pop_front();
            q.base_seq += 1;
        }
        *next_seq = want + 1;
        Some(cmd)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;
    use std::time::Duration;

    use anyhow::ensure;

    use super::*;
    use crate::engine::teardown_watchdog::tests as watchdog;

    #[test]
    fn stage_cmd_bus_wakes_all_and_drains_on_shutdown() {
        let (bus, bar) = (Arc::new(StageCmdBus::new(4)), Arc::new(Barrier::new(5)));
        let hs: Vec<_> = (0..4)
            .map(|_| {
                let (b, br) = (Arc::clone(&bus), Arc::clone(&bar));
                thread::spawn(move || {
                    br.wait();
                    let mut seq = 0u64;
                    assert!(matches!(b.recv(&mut seq), Some(StageRankCmd::Shutdown)) && seq == 1);
                })
            })
            .collect();
        bar.wait();
        thread::sleep(std::time::Duration::from_millis(2));
        bus.shutdown();
        bus.shutdown();
        assert!(bus.push(StageRankCmd::Shutdown).is_err());
        hs.into_iter().for_each(|h| h.join().unwrap());
        let q = bus.queue.lock().unwrap();
        assert_eq!((q.base_seq, q.cmds.len()), (1, 0));
    }

    const CHILD_TEST: &str = "pp_worker::stage_cmd_bus::tests::a_failed_start_in_a_child_process";
    const GPU_CHILD_TEST: &str =
        "pp_worker::stage_cmd_bus::tests::a_failed_start_with_a_stuck_rank_in_a_child_process";

    /// Stops the given rank threads of a failed start together with one rank that waits at
    /// the bus.
    fn stop_with_a_rank_at_the_bus(mut ranks: Vec<JoinHandle<()>>) {
        let bus = Arc::new(StageCmdBus::new(1));
        let bus_c = Arc::clone(&bus);
        ranks.push(thread::spawn(move || {
            let mut seq = 0u64;
            while !matches!(bus_c.recv(&mut seq), Some(StageRankCmd::Shutdown) | None) {}
        }));
        bus.stop_ranks_of_failed_start(0, &anyhow::anyhow!("a rank failed"), ranks);
    }

    /// Runs only as the child of the two tests below; the watchdog ends the process it runs in.
    #[test]
    fn a_failed_start_in_a_child_process() -> Result<()> {
        match watchdog::child_case().as_deref() {
            None => Ok(()),
            Some("hangs") => {
                stop_with_a_rank_at_the_bus(vec![thread::spawn(watchdog::hang)]);
                bail!("the watchdog did not end the process")
            }
            // The rank at the bus is told to stop and comes back.
            Some("comes_back") => {
                stop_with_a_rank_at_the_bus(Vec::new());
                thread::sleep(watchdog::LIVES_ON);
                Ok(())
            }
            other => bail!("unknown case {other:?}"),
        }
    }

    #[test]
    fn a_failed_start_whose_ranks_do_not_come_back_ends() -> Result<()> {
        watchdog::run_child(CHILD_TEST, "hangs")?.ended_with(1, Duration::from_secs(5))
    }

    #[test]
    fn a_failed_start_whose_ranks_come_back_leaves_the_process_alone() -> Result<()> {
        watchdog::run_child(CHILD_TEST, "comes_back")?.ended_with(0, watchdog::LIVES_ON)
    }

    /// Runs only as the child of the GPU test below: rank 1 failed and returned, rank 0 is
    /// inside its first kernel launch when the ranks are stopped and joined.
    #[test]
    #[ignore = "requires two SM70 cards; the child process of the test below"]
    fn a_failed_start_with_a_stuck_rank_in_a_child_process() -> Result<()> {
        if watchdog::child_case().is_none() {
            return Ok(());
        }
        stop_with_a_rank_at_the_bus(watchdog::ranks_of_a_failed_start()?);
        bail!("rank 0 was not stuck")
    }

    #[test]
    #[ignore = "requires two SM70 cards"]
    fn a_failed_start_with_a_rank_stuck_in_the_driver_still_ends() -> Result<()> {
        let run = watchdog::run_gpu_child(GPU_CHILD_TEST, "failed_start")?;
        ensure!(
            run.rank_0_alone_was_stuck(),
            "rank 0 of the child was not stuck, so the run shows nothing"
        );
        run.ended_with(1, Duration::from_secs(5))
    }
}
