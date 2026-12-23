// SPDX-License-Identifier: Apache-2.0
// Tests of the teardown watchdog: a process whose rank threads never come back must still end,
// and a process whose teardown finished must be left alone.
//
// Every case runs in a child process, because the watchdog ends the process it runs in. The
// parent checks how and when the child ended.
//
// The GPU cases bring two ranks into a stuck state first, on two cards with lazy module loading
// (the default of a stage process): rank 0 launches an all-gather, whose kernel waits inside the
// kernel for the kernel of rank 1, and then launches a kernel for the first time. That first
// launch loads the module, waits for the card to drain and holds a driver lock meanwhile. Rank 1
// has not launched its all-gather yet: it first makes its stream wait for an event of rank 0's
// card, which needs that lock. Neither call returns. The exit handlers of the CUDA runtime wait
// for these threads, so a process that ends itself with `std::process::exit` in this state never
// ends. In the failed-start case rank 1 fails instead and returns, and rank 0 alone is stuck in
// its first launch. The GPU cases use the cards 0 and 1 and are ignored.

use std::io::Read;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatDtype, Session};

use super::super::pp_loop::end_pp_coordinator;
use super::super::single_node_control::CoordinatorExitGuard;
use super::super::types::{SharedState, WorkerCmd};
use super::super::{EngineStats, StartingRanks};
use super::{TeardownWatchdog, shutdown_engine};

/// Names the case for the child process; without it the child tests do nothing.
const CHILD_VARIABLE: &str = "ONECAT_TEARDOWN_WATCHDOG_CHILD";
const CHILD_TEST: &str = "engine::teardown_watchdog::tests::a_case_in_a_child_process";
const GPU_CHILD_TEST: &str =
    "engine::teardown_watchdog::tests::a_case_with_stuck_ranks_in_a_child_process";
const FIRST_LAUNCH_ENTERED: &str = "rank 0: first launch entered";
const FIRST_LAUNCH_RETURNED: &str = "rank 0: first launch returned";
const PEER_WAIT_ENTERED: &str = "rank 1: wait for the peer's event entered";
const PEER_WAIT_RETURNED: &str = "rank 1: wait for the peer's event returned";
const RANK_FAILED: &str = "rank 1: failed";
/// Neither 0 nor 1 nor the code of a failed test.
const WATCHDOG_EXIT_CODE: i32 = 4;
/// How long after its bound a watchdog may end the child, the start of the child and of its
/// ranks included. Less than the distance between the two bounds of the rule.
const LATEST_AFTER_BOUND: Duration = Duration::from_secs(4);
/// How long a child whose teardown came back lives on: longer than the bound after a failure.
pub(crate) const LIVES_ON: Duration = Duration::from_secs(7);
/// Both ranks are stuck well within this time after the watchdog is armed.
const WATCHDOG_SECS: u64 = 3;
/// How far rank 1 is behind rank 0.
const LATE: Duration = Duration::from_millis(500);
/// Time for both ranks to create their sessions and finish the first round.
const READY_TIMEOUT: Duration = Duration::from_secs(60);
/// Time for the child to boot, get stuck and be ended by its watchdog.
const CHILD_TIMEOUT: Duration = Duration::from_secs(90);
/// Elements one rank contributes to the all-gather.
const GATHER_ELEMENTS: usize = 1 << 18;
const ABSMAX_ELEMENTS: usize = 4096;

/// What a rank shares with its peer and with the thread that started it.
struct RankLink {
    /// Hands an event of this rank's card to the peer, and takes the peer's.
    to_peer: mpsc::Sender<Event>,
    from_peer: mpsc::Receiver<Event>,
    /// Tells the starting thread that this rank has finished the first round.
    ready: mpsc::Sender<usize>,
}

fn all_gather(comm: &Comm, rank: usize, gathered: &DeviceBuffer, session: &Session) -> Result<()> {
    ops_comm::all_gather(
        comm,
        DevicePtr::from_buf(gathered).byte_add(rank * GATHER_ELEMENTS * 4),
        DeviceMutPtr::from_buf(gathered),
        GATHER_ELEMENTS,
        OnecatDtype::ONECAT_DTYPE_INT32,
        session.compute_stream(),
    )
}

fn rank_run(
    rank: usize,
    session: &Session,
    comm: &Comm,
    link: RankLink,
    rank_1_fails: bool,
) -> Result<()> {
    session.bind_thread()?;
    let stream = session.compute_stream();
    let comm_stream = session.comm_stream();
    let gathered = session.alloc_zeroed(2 * GATHER_ELEMENTS * 4, stream)?;
    let halves = session.alloc_zeroed(ABSMAX_ELEMENTS * 2, stream)?;
    let absmax = session.alloc_zeroed(4, stream)?;
    let own_event = Event::new(session, false)?;

    // First round: both ranks meet, so the kernels of the all-gather are loaded on both cards.
    all_gather(comm, rank, &gathered, session)?;
    own_event.record(comm_stream)?;
    ops_mem::stream_sync(stream)?;
    ops_mem::stream_sync(comm_stream)?;
    link.to_peer
        .send(own_event)
        .map_err(|_| anyhow!("the peer rank is gone"))?;
    let peer_event = link.from_peer.recv()?;
    link.ready
        .send(rank)
        .map_err(|_| anyhow!("the starting thread is gone"))?;

    if rank == 0 {
        all_gather(comm, rank, &gathered, session)?;
        eprintln!("{FIRST_LAUNCH_ENTERED}");
        ops_tensor::fp16_absmax(
            DevicePtr::from_buf(&halves),
            ABSMAX_ELEMENTS as i64,
            DeviceMutPtr::from_buf(&absmax),
            comm_stream,
        )?;
        eprintln!("{FIRST_LAUNCH_RETURNED}");
    } else if rank_1_fails {
        eprintln!("{RANK_FAILED}");
        // A failed rank holds no event of its peer's card; destroying one here is not the case.
        std::mem::forget(peer_event);
        return Ok(());
    } else {
        std::thread::sleep(LATE);
        eprintln!("{PEER_WAIT_ENTERED}");
        ops_mem::stream_wait_event(stream, &peer_event)?;
        eprintln!("{PEER_WAIT_RETURNED}");
        all_gather(comm, rank, &gathered, session)?;
    }
    ops_mem::stream_sync(stream)?;
    ops_mem::stream_sync(comm_stream)?;
    Ok(())
}

/// Starts two rank threads and returns them once both have finished the first round. They get
/// stuck right after.
fn stuck_ranks(rank_1_fails: bool) -> Result<Vec<JoinHandle<()>>> {
    let sessions = vec![Session::new(0)?, Session::new(1)?];
    let comms = Comm::create_local_p2p(&sessions)?;
    let (ready, ready_receiver) = mpsc::channel();
    let (to_rank_1, from_rank_0) = mpsc::channel();
    let (to_rank_0, from_rank_1) = mpsc::channel();
    let event_links = [(to_rank_1, from_rank_1), (to_rank_0, from_rank_0)];
    let mut ranks = Vec::new();
    for (rank, ((session, comm), (to_peer, from_peer))) in
        sessions.into_iter().zip(comms).zip(event_links).enumerate()
    {
        let link = RankLink {
            to_peer,
            from_peer,
            ready: ready.clone(),
        };
        ranks.push(std::thread::spawn(move || {
            if let Err(error) = rank_run(rank, &session, &comm, link, rank_1_fails) {
                eprintln!("rank {rank}: error: {error:#}");
            }
        }));
    }
    drop(ready);
    for _ in 0..2 {
        ready_receiver
            .recv_timeout(READY_TIMEOUT)
            .context("a rank did not finish the first round")?;
    }
    Ok(ranks)
}

/// Runs only as the child of the GPU tests below.
#[test]
#[ignore = "requires two SM70 cards; the child process of the watchdog tests"]
fn a_case_with_stuck_ranks_in_a_child_process() -> Result<()> {
    let Some(case) = std::env::var_os(CHILD_VARIABLE) else {
        return Ok(());
    };
    match case.to_str() {
        // The teardown of a stage: the watchdog stays armed, the rank threads are joined.
        Some("stage") => {
            let ranks = stuck_ranks(false)?;
            let _stays_armed = TeardownWatchdog::arm(0, WATCHDOG_SECS, WATCHDOG_EXIT_CODE);
            for rank in ranks {
                let _ = rank.join();
            }
        }
        // A boot without a pipeline that failed: the ranks that were started are dropped.
        Some("starting_ranks") => {
            let ranks = stuck_ranks(false)?;
            drop(StartingRanks {
                pp_stage: 0,
                txs: Vec::new(),
                handles: ranks,
            });
        }
        // The shutdown of stage 0: the coordinator thread joins the ranks of its stage.
        Some("coordinator") => {
            let ranks = stuck_ranks(false)?;
            let coordinator = std::thread::spawn(move || {
                for rank in ranks {
                    let _ = rank.join();
                }
            });
            shutdown_engine(
                &new_shared(),
                0,
                || {},
                &mut Some(coordinator),
                &[],
                &mut Vec::new(),
            );
        }
        other => bail!("unknown case {other:?}"),
    }
    bail!("the ranks were not stuck")
}

/// Runs only as the child of the tests without a card below.
#[test]
fn a_case_in_a_child_process() -> Result<()> {
    let Some(case) = std::env::var_os(CHILD_VARIABLE) else {
        return Ok(());
    };
    match case.to_str() {
        Some("hangs") => {
            let _stays_armed = TeardownWatchdog::arm(0, 1, WATCHDOG_EXIT_CODE);
            std::thread::sleep(CHILD_TIMEOUT);
            bail!("the watchdog did not end the process")
        }
        Some("finishes") => {
            TeardownWatchdog::arm(0, 1, WATCHDOG_EXIT_CODE).disarm();
            std::thread::sleep(Duration::from_secs(3));
            Ok(())
        }
        Some("failure_rule") => {
            let _stays_armed = TeardownWatchdog::for_exit(0, true);
            std::thread::sleep(CHILD_TIMEOUT);
            bail!("the watchdog did not end the process")
        }
        Some("request_rule") => {
            let _stays_armed = TeardownWatchdog::for_exit(0, false);
            std::thread::sleep(CHILD_TIMEOUT);
            bail!("the watchdog did not end the process")
        }
        Some("bounded_comes_back") => {
            TeardownWatchdog::bounded(0, true, || {});
            std::thread::sleep(LIVES_ON);
            Ok(())
        }
        // The stop of the transport to other groups joins transfer threads and can hang.
        Some("engine_transport_hangs") => {
            shutdown_engine(&new_shared(), 0, hang, &mut None, &[], &mut Vec::new());
            bail!("the watchdog did not end the process")
        }
        // A stage 0 coordinator that failed and hangs in the teardown of its stage.
        Some("engine_coordinator_failed") => {
            let shared = Arc::new(new_shared());
            let shared_c = Arc::clone(&shared);
            let coordinator = std::thread::spawn(move || {
                let exit_guard = CoordinatorExitGuard::new(&shared_c);
                end_pp_coordinator(&exit_guard, hang);
            });
            // Time for the coordinator to get into its teardown.
            std::thread::sleep(2 * LATE);
            shutdown_engine(
                &shared,
                0,
                || {},
                &mut Some(coordinator),
                &[],
                &mut Vec::new(),
            );
            bail!("the watchdog did not end the process")
        }
        // A coordinator and a rank that follow the shutdown: the engine is gone, the process is
        // not, and a second shutdown does nothing.
        Some("engine_comes_back") => {
            let shared = Arc::new(new_shared());
            let shared_c = Arc::clone(&shared);
            let coordinator = std::thread::spawn(move || {
                while !shared_c.shutdown.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            });
            let (tx, rx) = mpsc::channel();
            let mut workers = vec![std::thread::spawn(move || {
                while !matches!(rx.recv(), Ok(WorkerCmd::Shutdown) | Err(_)) {}
            })];
            let mut coordinator = Some(coordinator);
            shutdown_engine(&shared, 0, || {}, &mut coordinator, &[tx], &mut workers);
            ensure!(
                coordinator.is_none() && workers.is_empty(),
                "the shutdown did not join the threads of the engine"
            );
            shutdown_engine(&shared, 0, hang, &mut None, &[], &mut Vec::new());
            std::thread::sleep(Duration::from_secs(12));
            Ok(())
        }
        Some("starting_ranks_hang") => {
            drop(StartingRanks {
                pp_stage: 0,
                txs: Vec::new(),
                handles: vec![std::thread::spawn(hang)],
            });
            bail!("the watchdog did not end the process")
        }
        other => bail!("unknown case {other:?}"),
    }
}

fn new_shared() -> SharedState {
    SharedState::new(EngineStats::default())
}

/// A teardown that never comes back.
pub(crate) fn hang() {
    std::thread::sleep(CHILD_TIMEOUT);
}

/// The case a child process was started for; `None` in a process that is no child.
pub(crate) fn child_case() -> Option<String> {
    std::env::var(CHILD_VARIABLE).ok()
}

/// The two ranks of a start that failed in rank 1: rank 1 has returned and rank 0 is inside its
/// first launch.
pub(crate) fn ranks_of_a_failed_start() -> Result<Vec<JoinHandle<()>>> {
    let ranks = stuck_ranks(true)?;
    std::thread::sleep(2 * LATE);
    Ok(ranks)
}

/// How a child process ended: its status if it ended by itself, its run time and its output.
pub(crate) struct ChildRun {
    status: Option<ExitStatus>,
    ran_for: Duration,
    output: String,
}

impl ChildRun {
    /// Requires that the child ended by itself with `code`, not before `not_before` and not
    /// much later.
    pub(crate) fn ended_with(&self, code: i32, not_before: Duration) -> Result<()> {
        let status = self
            .status
            .with_context(|| format!("the process did not end itself within {CHILD_TIMEOUT:?}"))?;
        ensure!(
            self.ran_for <= not_before + LATEST_AFTER_BOUND,
            "the process ran for {:?}, too long after {not_before:?}",
            self.ran_for
        );
        ensure!(
            status.code() == Some(code),
            "the process ended with {status} instead of code {code}"
        );
        ensure!(
            self.ran_for >= not_before,
            "the process ended after {:?}, before the watchdog's {not_before:?}",
            self.ran_for
        );
        Ok(())
    }

    fn both_ranks_were_stuck(&self) -> Result<()> {
        ensure!(
            self.output.contains(FIRST_LAUNCH_ENTERED)
                && self.output.contains(PEER_WAIT_ENTERED)
                && !self.output.contains(FIRST_LAUNCH_RETURNED)
                && !self.output.contains(PEER_WAIT_RETURNED),
            "the ranks of the child were not stuck, so the run shows nothing"
        );
        Ok(())
    }

    /// The state of the failed start: rank 1 failed, rank 0 entered its first launch and did
    /// not come back.
    pub(crate) fn rank_0_alone_was_stuck(&self) -> bool {
        self.output.contains(FIRST_LAUNCH_ENTERED)
            && self.output.contains(RANK_FAILED)
            && !self.output.contains(FIRST_LAUNCH_RETURNED)
    }
}

/// Runs `case` of the test `child_test` in a child process, without a card.
pub(crate) fn run_child(child_test: &str, case: &str) -> Result<ChildRun> {
    run(Command::new(std::env::current_exe()?), child_test, case)
}

/// Runs `case` of the ignored test `child_test` in a child process with lazy module loading.
pub(crate) fn run_gpu_child(child_test: &str, case: &str) -> Result<ChildRun> {
    let mut command = Command::new(std::env::current_exe()?);
    command.arg("--ignored").env("CUDA_MODULE_LOADING", "LAZY");
    run(command, child_test, case)
}

fn run(mut command: Command, child_test: &str, case: &str) -> Result<ChildRun> {
    let mut child = command
        .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
        .env(CHILD_VARIABLE, case)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // The pipes are drained while the child runs, so it never blocks on a full pipe.
    let mut pipes: Vec<Box<dyn Read + Send>> = Vec::new();
    if let Some(pipe) = child.stdout.take() {
        pipes.push(Box::new(pipe));
    }
    if let Some(pipe) = child.stderr.take() {
        pipes.push(Box::new(pipe));
    }
    let readers: Vec<_> = pipes
        .into_iter()
        .map(|mut pipe| {
            std::thread::spawn(move || {
                let mut text = String::new();
                let _ = pipe.read_to_string(&mut text);
                text
            })
        })
        .collect();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if started.elapsed() > CHILD_TIMEOUT {
            child.kill()?;
            child.wait()?;
            break None;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let ran_for = started.elapsed();
    let output = readers
        .into_iter()
        .map(|reader| reader.join().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    eprintln!("child {case}: {status:?} after {ran_for:.1?}\n{output}");
    Ok(ChildRun {
        status,
        ran_for,
        output,
    })
}

#[test]
fn the_watchdog_ends_a_process_whose_teardown_hangs() -> Result<()> {
    run_child(CHILD_TEST, "hangs")?.ended_with(WATCHDOG_EXIT_CODE, Duration::from_secs(1))
}

#[test]
fn a_disarmed_watchdog_leaves_the_process_alone() -> Result<()> {
    run_child(CHILD_TEST, "finishes")?.ended_with(0, Duration::from_secs(3))
}

#[test]
fn a_teardown_after_a_failure_is_bound_to_five_seconds_and_code_one() -> Result<()> {
    run_child(CHILD_TEST, "failure_rule")?.ended_with(1, Duration::from_secs(5))
}

#[test]
fn a_requested_teardown_is_bound_to_ten_seconds_and_code_zero() -> Result<()> {
    run_child(CHILD_TEST, "request_rule")?.ended_with(0, Duration::from_secs(10))
}

#[test]
fn a_bounded_teardown_that_comes_back_leaves_the_process_alone() -> Result<()> {
    run_child(CHILD_TEST, "bounded_comes_back")?.ended_with(0, LIVES_ON)
}

/// The stop of the transport is part of the bounded shutdown, not ahead of it.
#[test]
fn an_engine_shutdown_whose_transport_stop_hangs_is_ended() -> Result<()> {
    run_child(CHILD_TEST, "engine_transport_hangs")?.ended_with(0, Duration::from_secs(10))
}

/// A coordinator that marked itself as ended before its teardown ended on a failure: the bound
/// and the code of a failure, not those of a requested shutdown.
#[test]
fn a_failed_coordinator_that_hangs_in_its_teardown_ends_as_a_failure() -> Result<()> {
    run_child(CHILD_TEST, "engine_coordinator_failed")?.ended_with(1, Duration::from_secs(5))
}

#[test]
fn an_engine_shutdown_that_comes_back_leaves_the_process_alone() -> Result<()> {
    run_child(CHILD_TEST, "engine_comes_back")?.ended_with(0, Duration::from_secs(12))
}

#[test]
fn starting_ranks_that_do_not_come_back_do_not_keep_the_process() -> Result<()> {
    run_child(CHILD_TEST, "starting_ranks_hang")?.ended_with(1, Duration::from_secs(5))
}

/// A stage with a rank stuck inside the driver must be ended by its watchdog, or its cards are
/// never given back.
#[test]
#[ignore = "requires two SM70 cards"]
fn a_stage_stuck_in_the_driver_is_ended_by_the_watchdog() -> Result<()> {
    let run = run_gpu_child(GPU_CHILD_TEST, "stage")?;
    run.both_ranks_were_stuck()?;
    run.ended_with(WATCHDOG_EXIT_CODE, Duration::from_secs(WATCHDOG_SECS))
}

/// The ranks of a failed boot without a pipeline are joined; stuck ones must not keep the process.
#[test]
#[ignore = "requires two SM70 cards"]
fn starting_ranks_stuck_in_the_driver_do_not_keep_the_process() -> Result<()> {
    let run = run_gpu_child(GPU_CHILD_TEST, "starting_ranks")?;
    run.both_ranks_were_stuck()?;
    run.ended_with(1, Duration::from_secs(5))
}

/// The shutdown of an engine joins its coordinator, which on stage 0 joins the ranks of the stage.
#[test]
#[ignore = "requires two SM70 cards"]
fn an_engine_shutdown_stuck_in_the_driver_is_ended_by_the_watchdog() -> Result<()> {
    let run = run_gpu_child(GPU_CHILD_TEST, "coordinator")?;
    run.both_ranks_were_stuck()?;
    run.ended_with(0, Duration::from_secs(10))
}
