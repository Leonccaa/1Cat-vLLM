// SPDX-License-Identifier: Apache-2.0
// Card tests of `comm::abort`: when a rank of a local P2P group fails, the peers that wait inside a
// comm kernel for its data must end loudly and quickly instead of spinning for ever.
//
// One case per spin-waiting comm kernel that a pair without NVLink can reach (the kernels that need
// full-mesh NVLink or eight ranks are not run). The two LL cases reach the LL kernels only under
// direct P2P; on a host-mapped pair they run through the kernels of other cases (17 distinct
// kernels), and the kernel named in their log line is the target, not the kernel that ran.
//
// The launching rank runs the collective alone, so its kernel waits for a peer that never comes;
// the other rank then calls `abort`, and the launching rank's next stream synchronisation must
// report the trap within `MAX_ABORT_LATENCY`, and the library must have said (`LOUD_MESSAGE`) who
// aborted the group. A trapped kernel leaves the device context unusable, so every case runs in a
// child process: the parent test starts this test binary again for each case, with the case in the
// environment.
//
// Needs two cards (devices 0 and 1, picked with CUDA_VISIBLE_DEVICES); the tests are `#[ignore]`d.

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatDtype, OnecatStream,
    Session, stream_sync,
};

const CASE_VARIABLE: &str = "ONECAT_COMM_ABORT_CASE";
const CHILD_TEST: &str = "one_case_in_a_child_process";
/// How long the launching rank waits before its peer aborts: the kernel is then surely spinning.
const WAIT_BEFORE_ABORT: Duration = Duration::from_millis(300);
/// The longest time from the abort to the error at the stream synchronisation that counts as quick.
const MAX_ABORT_LATENCY: Duration = Duration::from_secs(2);
/// How long the child waits for the launching rank after the abort before it reports a hang.
const HANG_AFTER: Duration = Duration::from_secs(10);
/// A child that has not ended by then is killed.
const CHILD_TIMEOUT: Duration = Duration::from_secs(60);
/// What the library prints when a rank aborts its group.
const LOUD_MESSAGE: &str = "[1cat-comm] TP group aborted by rank";
const BUFFER_BYTES: usize = 4 << 20;
/// A byte offset that is not a multiple of 16 keeps the vectorised kernels away.
const LEAD: usize = 2;
const FP16: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP16;
const FP32: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP32;

/// The buffers one case works on, on the launching rank's card.
struct Buffers {
    a: DeviceBuffer,
    b: DeviceBuffer,
    c: DeviceBuffer,
}

struct Case {
    name: &'static str,
    /// The kernel the dispatch picks for the case, for the report.
    kernel: &'static str,
    /// The rank that launches alone (the other rank aborts).
    rank: usize,
    launch: fn(&Comm, &Buffers, OnecatStream) -> Result<()>,
}

fn at(buffer: &DeviceBuffer, bytes: usize) -> DevicePtr {
    DevicePtr::from_buf_offset(buffer, bytes)
}

fn at_mut(buffer: &DeviceBuffer, bytes: usize) -> DeviceMutPtr {
    DeviceMutPtr::from_buf_offset(buffer, bytes)
}

fn norm_desc(buffers: &Buffers, offset: usize, hidden_size: i32) -> OnecatCommRmsNormDesc {
    OnecatCommRmsNormDesc {
        hidden_inout: at_mut(&buffers.a, offset).as_mut_ptr(),
        residual_inout: at_mut(&buffers.b, offset).as_mut_ptr(),
        norm_weight: at(&buffers.c, offset).as_ptr(),
        num_tokens: 4,
        hidden_size,
        eps: 1e-6,
        ..Default::default()
    }
}

fn all_reduce(
    comm: &Comm,
    buffers: &Buffers,
    offset: usize,
    count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    ops_comm::all_reduce(
        comm,
        at(&buffers.a, offset),
        at_mut(&buffers.b, offset),
        count,
        dtype,
        stream,
    )
}

const CASES: &[Case] = &[
    Case {
        name: "ll_allreduce",
        kernel: "p2p_ll_allreduce_kernel",
        rank: 0,
        launch: |comm, b, s| all_reduce(comm, b, 0, 4096, FP16, s),
    },
    Case {
        name: "oneshot_fp16",
        kernel: "p2p_allreduce_oneshot_fp16_kernel",
        rank: 0,
        launch: |comm, b, s| all_reduce(comm, b, LEAD, 4096, FP16, s),
    },
    Case {
        name: "oneshot_fp32",
        kernel: "p2p_allreduce_oneshot_fp32_kernel",
        rank: 0,
        launch: |comm, b, s| all_reduce(comm, b, 4, 4096, FP32, s),
    },
    Case {
        name: "rs_ag_fp16",
        kernel: "p2p_allreduce_rs_ag_fp16_kernel",
        rank: 0,
        launch: |comm, b, s| all_reduce(comm, b, LEAD, 200_000, FP16, s),
    },
    Case {
        name: "rs_ag_fp32",
        kernel: "p2p_allreduce_rs_ag_fp32_kernel",
        rank: 0,
        launch: |comm, b, s| all_reduce(comm, b, 4, 200_000, FP32, s),
    },
    Case {
        name: "ll_allgather",
        kernel: "p2p_ll_allgather_fp_kernel",
        rank: 0,
        launch: |comm, b, s| {
            ops_comm::all_gather(comm, at(&b.a, 0), at_mut(&b.b, 0), 4096, FP16, s)
        },
    },
    Case {
        name: "allgather_ll",
        kernel: "p2p_allgather_ll_kernel",
        rank: 0,
        launch: |comm, b, s| {
            ops_comm::all_gather(comm, at(&b.a, 8), at_mut(&b.b, 8), 4096, FP16, s)
        },
    },
    Case {
        name: "allgather_oneshot",
        kernel: "p2p_allgather_oneshot_kernel",
        rank: 0,
        launch: |comm, b, s| ops_comm::all_gather(comm, at(&b.a, 0), at_mut(&b.b, 0), 6, FP16, s),
    },
    Case {
        name: "alltoall_ll",
        kernel: "p2p_alltoall_ll_kernel",
        rank: 0,
        launch: |comm, b, s| {
            ops_comm::all_to_all(comm, at(&b.a, 0), at_mut(&b.b, 0), 4096, FP16, s)
        },
    },
    Case {
        name: "alltoall_chunked",
        kernel: "p2p_alltoall_chunked_kernel",
        rank: 0,
        launch: |comm, b, s| ops_comm::all_to_all(comm, at(&b.a, 0), at_mut(&b.b, 0), 6, FP16, s),
    },
    Case {
        name: "pair_exchange",
        kernel: "p2p_pair_exchange_kernel",
        rank: 0,
        launch: |comm, b, s| {
            ops_comm::pair_exchange(
                comm,
                at(&b.a, 0),
                at_mut(&b.b, 0),
                at_mut(&b.c, 0),
                4096,
                1,
                s,
            )
        },
    },
    Case {
        name: "pair_exchange_bulk",
        kernel: "p2p_pair_exchange_bulk_kernel",
        rank: 0,
        launch: |comm, b, s| {
            ops_comm::pair_exchange(
                comm,
                at(&b.a, 0),
                at_mut(&b.b, 0),
                at_mut(&b.c, 0),
                1 << 20,
                1,
                s,
            )
        },
    },
    Case {
        name: "broadcast_push",
        kernel: "p2p_broadcast_push_kernel",
        // The root pushes and goes on; the rank that waits is the one that is not the root.
        rank: 1,
        launch: |comm, b, s| ops_comm::broadcast(comm, at_mut(&b.a, 0), 4096, 0, s),
    },
    Case {
        name: "device_barrier",
        kernel: "p2p_device_barrier_kernel",
        rank: 0,
        launch: |comm, _, s| ops_comm::barrier(comm, s),
    },
    Case {
        name: "push_rms_norm",
        kernel: "p2p_allreduce_push_rms_norm_fp16_kernel",
        rank: 0,
        launch: |comm, b, s| ops_comm::all_reduce_rms_norm_fp16(comm, &norm_desc(b, 0, 4096), s),
    },
    Case {
        name: "rms_norm",
        kernel: "p2p_allreduce_rms_norm_fp16_kernel",
        rank: 0,
        launch: |comm, b, s| ops_comm::all_reduce_rms_norm_fp16(comm, &norm_desc(b, LEAD, 4096), s),
    },
    Case {
        name: "prefill_push",
        kernel: "p2p_prefill_push_rs_rms_norm_ag_fp16_kernel",
        rank: 0,
        launch: |comm, b, s| {
            ops_comm::prefill_push_rs_rms_norm_ag_fp16(comm, &norm_desc(b, 0, 4096), s)
        },
    },
    Case {
        name: "prefill_push_h5120",
        kernel: "p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel",
        rank: 0,
        launch: |comm, b, s| {
            ops_comm::prefill_push_rs_rms_norm_ag_fp16(comm, &norm_desc(b, 0, 5120), s)
        },
    },
    Case {
        name: "top1x_argmax",
        kernel: "p2p_top1x_argmax_kernel",
        rank: 0,
        launch: |comm, b, s| ops_comm::top1x_argmax(comm, at(&b.a, 0), at_mut(&b.b, 0), 8, s),
    },
];

/// The launching rank: allocates, launches the collective alone and waits for the stream.
fn launch_and_wait(session: &Session, comm: &Comm, case: &Case) -> Result<()> {
    session.bind_thread()?;
    let stream = session.compute_stream();
    let buffers = Buffers {
        a: session.alloc_zeroed(BUFFER_BYTES, stream)?,
        b: session.alloc_zeroed(BUFFER_BYTES, stream)?,
        c: session.alloc_zeroed(BUFFER_BYTES, stream)?,
    };
    stream_sync(stream)?;
    (case.launch)(comm, &buffers, stream)?;
    stream_sync(stream)?;
    Ok(())
}

/// Runs in the child process: the case named by the environment. Prints its result line and exits;
/// it does not return, because the context of a trapped card cannot be torn down cleanly.
#[test]
#[ignore = "runs only as the child of the parent test"]
fn one_case_in_a_child_process() -> Result<()> {
    let Ok(name) = std::env::var(CASE_VARIABLE) else {
        return Ok(());
    };
    let case = CASES
        .iter()
        .find(|case| case.name == name)
        .with_context(|| format!("no case {name}"))?;
    let mut sessions = vec![Session::new(0)?, Session::new(1)?];
    let mut comms = Comm::create_local_p2p(&sessions)?;
    let launcher_session = sessions.remove(case.rank);
    let launcher_comm = comms.remove(case.rank);
    let aborting_comm = comms.remove(0);
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let outcome = launch_and_wait(&launcher_session, &launcher_comm, case);
        let ended_at = Instant::now();
        // As in the engine, the rank whose step failed (here: because it trapped) aborts the group
        // too; it was aborted already, so this abort must stay silent.
        let second_abort = ops_comm::abort(&launcher_comm);
        let _ = sender.send((ended_at, outcome.and(second_abort)));
    });
    std::thread::sleep(WAIT_BEFORE_ABORT);
    let aborted_at = Instant::now();
    ops_comm::abort(&aborting_comm)?;
    match receiver.recv_timeout(HANG_AFTER) {
        Ok((ended_at, Err(error))) => {
            // A second abort from the same rank is silent too.
            ops_comm::abort(&aborting_comm)?;
            println!(
                "ABORTED-OK {} latency_ms={:.1}: {error:#}",
                case.kernel,
                (ended_at - aborted_at).as_secs_f64() * 1000.0
            );
            std::process::exit(0);
        }
        Ok((_, Ok(()))) => {
            println!(
                "ABORTED-NOT {}: the stream ended without an error",
                case.kernel
            );
            std::process::exit(3);
        }
        Err(_) => {
            println!(
                "HANG {}: no error {HANG_AFTER:?} after the abort",
                case.kernel
            );
            std::process::exit(4);
        }
    }
}

/// Starts this test binary again with only the child test and `case` in the environment, and
/// returns everything it printed. A child that has not ended within `CHILD_TIMEOUT` is killed.
fn child_output(case: &Case) -> Result<String> {
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "--include-ignored",
            "--exact",
            CHILD_TEST,
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CASE_VARIABLE, case.name)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // The pipes are drained while the child runs, or a chatty child would block on a full pipe.
    let readers: Vec<_> = [
        child
            .stdout
            .take()
            .map(|pipe| Box::new(pipe) as Box<dyn Read + Send>),
        child
            .stderr
            .take()
            .map(|pipe| Box::new(pipe) as Box<dyn Read + Send>),
    ]
    .into_iter()
    .flatten()
    .map(|mut pipe| {
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = pipe.read_to_string(&mut text);
            text
        })
    })
    .collect();
    let started = Instant::now();
    while child.try_wait()?.is_none() {
        if started.elapsed() > CHILD_TIMEOUT {
            child.kill()?;
            child.wait()?;
            bail!(
                "{}: the child process hung for {CHILD_TIMEOUT:?}",
                case.name
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(readers
        .into_iter()
        .map(|reader| reader.join().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n"))
}

/// One case in a child process; its result line, or an error when it hangs or does not abort.
fn run_in_child(case: &Case) -> Result<String> {
    let output = child_output(case)?;
    // The harness prints "test <name> ... " in front of the child's first line of output.
    let result = output
        .lines()
        .find_map(|line| {
            line.find("ABORTED-")
                .or_else(|| line.find("HANG "))
                .map(|at| &line[at..])
        })
        .with_context(|| format!("{}: no result line:\n{output}", case.name))?
        .to_owned();
    let messages = output.matches(LOUD_MESSAGE).count();
    eprintln!("{}: {result} (abort messages: {messages})", case.name);
    // The result line is the proof; the exit status is not: the driver may fail while it tears down
    // the context of a card whose kernel trapped.
    ensure!(result.starts_with("ABORTED-OK"), "{}: {result}", case.name);
    // Three aborts of the group (the peer, the trapped rank, the peer again): one message.
    ensure!(
        messages == 1,
        "{}: {messages} abort messages instead of one",
        case.name
    );
    let latency_ms: f64 = result
        .split("latency_ms=")
        .nth(1)
        .and_then(|rest| rest.split(':').next())
        .context("no latency")?
        .parse()?;
    ensure!(
        Duration::from_secs_f64(latency_ms / 1000.0) < MAX_ABORT_LATENCY,
        "{}: the error came {latency_ms} ms after the abort",
        case.name
    );
    Ok(result)
}

#[test]
#[ignore = "needs two cards"]
fn every_spin_waiting_comm_kernel_ends_loudly_when_a_peer_aborts() -> Result<()> {
    let failures: Vec<String> = CASES
        .iter()
        .filter_map(|case| run_in_child(case).err().map(|error| format!("{error:#}")))
        .collect();
    ensure!(
        failures.is_empty(),
        "{} of {} cases failed:\n{}",
        failures.len(),
        CASES.len(),
        failures.join("\n")
    );
    Ok(())
}
