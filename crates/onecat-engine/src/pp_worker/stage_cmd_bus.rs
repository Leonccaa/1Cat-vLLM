// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Broadcast FIFO command bus for local TP stage worker threads.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Result, bail};

use super::wire::PpWireFrame;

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

    use super::*;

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
}
