// SPDX-License-Identifier: Apache-2.0
// GPU test of the teardown watchdog of a pipeline stage: a stage whose rank threads are stuck
// inside the driver must still end.
//
// The stuck state, on two cards with lazy module loading (the default of a stage process):
// rank 0 launches an all-gather, whose kernel waits inside the kernel for the kernel of rank 1,
// and then launches a kernel for the first time. That first launch loads the module, waits for
// the card to drain and holds a driver lock meanwhile. Rank 1 has not launched its all-gather yet:
// it first makes its stream wait for an event of rank 0's card, which needs that lock. Neither
// call returns. The exit handlers of the CUDA runtime wait for these threads, so a process that
// ends itself with `std::process::exit` in this state never ends.
//
// The state is made in a child process, which then arms the watchdog and joins its rank threads
// like the teardown of a stage does. The parent checks that the child was stuck and that it ended
// by itself with the watchdog's exit code. Both tests use the cards 0 and 1 and are ignored.

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatDtype, Session};

use super::spawn_teardown_watchdog;

/// Set for the child process; without it the child test does nothing.
const CHILD_VARIABLE: &str = "ONECAT_EXIT_WATCHDOG_CHILD";
const CHILD_TEST: &str = "pp_worker::exit_watchdog_tests::a_stuck_stage_in_a_child_process";
const FIRST_LAUNCH_ENTERED: &str = "rank 0: first launch entered";
const FIRST_LAUNCH_RETURNED: &str = "rank 0: first launch returned";
const PEER_WAIT_ENTERED: &str = "rank 1: wait for the peer's event entered";
const PEER_WAIT_RETURNED: &str = "rank 1: wait for the peer's event returned";
/// Neither 0 nor the code of a failed test.
const WATCHDOG_EXIT_CODE: i32 = 4;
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

fn rank_run(rank: usize, session: &Session, comm: &Comm, link: RankLink) -> Result<()> {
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

/// Runs only as the child of `a_stage_stuck_in_the_driver_is_ended_by_the_watchdog`.
#[test]
#[ignore = "requires two SM70 cards; the child process of the watchdog test"]
fn a_stuck_stage_in_a_child_process() -> Result<()> {
    if std::env::var_os(CHILD_VARIABLE).is_none() {
        return Ok(());
    }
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
            if let Err(error) = rank_run(rank, &session, &comm, link) {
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
    spawn_teardown_watchdog(0, WATCHDOG_SECS, WATCHDOG_EXIT_CODE);
    // The teardown of a stage joins its rank threads; here they never return.
    for rank in ranks {
        let _ = rank.join();
    }
    bail!("the ranks were not stuck")
}

/// A stage with a rank stuck inside the driver must be ended by its watchdog, or its cards are
/// never given back.
#[test]
#[ignore = "requires two SM70 cards"]
fn a_stage_stuck_in_the_driver_is_ended_by_the_watchdog() -> Result<()> {
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "--ignored",
            "--exact",
            CHILD_TEST,
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_VARIABLE, "1")
        .env("CUDA_MODULE_LOADING", "LAZY")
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
    eprintln!("child: {status:?} after {ran_for:.1?}\n{output}");

    ensure!(
        output.contains(FIRST_LAUNCH_ENTERED)
            && output.contains(PEER_WAIT_ENTERED)
            && !output.contains(FIRST_LAUNCH_RETURNED)
            && !output.contains(PEER_WAIT_RETURNED),
        "the ranks of the child were not stuck, so the run shows nothing"
    );
    let status = status.with_context(|| {
        format!("the stuck process did not end itself within {CHILD_TIMEOUT:?}")
    })?;
    ensure!(
        status.code() == Some(WATCHDOG_EXIT_CODE),
        "the stuck process ended with {status} instead of code {WATCHDOG_EXIT_CODE}"
    );
    Ok(())
}
