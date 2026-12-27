// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Send-Gated Prefill IB Recv Channel (Eliminates GPU-0 ncclRecv Spin).
//
// Large prefill IB transfers (`nbytes >= 4 MiB`) wait on a lightweight per-link `TCP_NODELAY`
// readiness token emitted by upstream Stage `s` Rank 0's dedicated `onecat-pp{s}-ib-send` OS
// thread right after `compute_stream` finishes packing `d_pp_send_ring[slot]`. Decode/Verify
// transfers (`nbytes < 4 MiB`) bypass the gate completely for zero extra RTT.

use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::PP_RING_SLOTS;
use onecat_ops::host::set_tcp_busy_poll;
use onecat_ops::{Event, OnecatStream, Session};

/// Minimum IB payload size (4 MiB) that activates send-gated prefill IB recv.
/// Prefill chunks (`M >= 128`, `>= 5 MiB`) gate `ncclRecv` until upstream compute finishes;
/// Decode/Verify (`M <= 64`, `< 2.6 MiB`) stays 100% immediate pre-posted with zero extra RTT.
pub(super) const PP_SEND_GATE_MIN_BYTES: usize = 4 * 1024 * 1024;

const GATE_MAGIC: [u8; 4] = *b"1CGT";
const GATE_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const GATE_ACCEPT_TIMEOUT: Duration = Duration::from_secs(60);
const GATE_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const GATE_READ_TIMEOUT: Duration = Duration::from_secs(300);
const GATE_WRITE_TIMEOUT: Duration = Duration::from_secs(60);
const GATE_EVENT_POLL_SLEEP: Duration = Duration::from_micros(25);

/// Returns `true` when an IB transfer of `nbytes` should use the send-gated prefill channel.
#[inline]
pub(super) const fn should_gate_prefill_ib(nbytes: usize) -> bool {
    nbytes >= PP_SEND_GATE_MIN_BYTES
}

/// Startup wiring passed into [`super::stage_worker::LocalPpStagePool::start`] for direct
/// adjacent-stage (`s -> s+1`) TCP readiness sockets.
#[derive(Default)]
pub(super) struct PpGateInit {
    pub(super) recv_listener: Option<TcpListener>,
    pub(super) next_stage_addr: Option<SocketAddr>,
}

/// Binds an ephemeral local TCP listener for upstream Stage `s-1` to connect its send-gate socket.
pub(super) fn bind_recv_gate_listener(is_ipv6: bool) -> Result<(TcpListener, u16)> {
    let bind_addr = if is_ipv6 { "[::]:0" } else { "0.0.0.0:0" };
    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("failed binding PP IB send-gate listener on {bind_addr}"))?;
    let port = listener
        .local_addr()
        .context("failed querying PP IB send-gate listener local_addr")?
        .port();
    Ok((listener, port))
}

/// Appends a compact binary `SocketAddr` (7 bytes for IPv4, 19 bytes for IPv6).
pub(super) fn encode_gate_addr(addr: SocketAddr, out: &mut Vec<u8>) {
    match addr.ip() {
        IpAddr::V4(ip) => {
            out.push(4);
            out.extend_from_slice(&ip.octets());
        }
        IpAddr::V6(ip) => {
            out.push(6);
            out.extend_from_slice(&ip.octets());
        }
    }
    out.extend_from_slice(&addr.port().to_le_bytes());
}

/// Decodes an optional compact binary `SocketAddr` trailing `TAG_NCCL_INIT` (empty => `Ok(None)`).
pub(super) fn decode_gate_addr(buf: &[u8]) -> Result<Option<SocketAddr>> {
    if buf.is_empty() {
        return Ok(None);
    }
    let (ip, port_bytes) = match buf[0] {
        4 => {
            if buf.len() != 7 {
                bail!(
                    "invalid IPv4 PP IB gate address payload length {} (expected 7)",
                    buf.len()
                );
            }
            (
                IpAddr::V4(Ipv4Addr::new(buf[1], buf[2], buf[3], buf[4])),
                [buf[5], buf[6]],
            )
        }
        6 => {
            if buf.len() != 19 {
                bail!(
                    "invalid IPv6 PP IB gate address payload length {} (expected 19)",
                    buf.len()
                );
            }
            let mut octets = [0u8; 16];
            octets.copy_from_slice(&buf[1..17]);
            (IpAddr::V6(Ipv6Addr::from(octets)), [buf[17], buf[18]])
        }
        other => bail!("invalid PP IB gate address family tag {other}"),
    };
    let port = u16::from_le_bytes(port_bytes);
    if port == 0 {
        bail!("invalid PP IB gate address port 0");
    }
    Ok(Some(SocketAddr::new(ip, port)))
}

fn connect_gate_peer(addr: SocketAddr, pp_stage: usize, timeout: Duration) -> Result<TcpStream> {
    let deadline = Instant::now() + timeout;
    let mut sock = loop {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(2)) {
            Ok(s) => break s,
            Err(e) => {
                if Instant::now() >= deadline {
                    bail!(
                        "PP stage {pp_stage} timed out connecting send-gate socket to {addr}: {e}"
                    );
                }
                thread::sleep(Duration::from_millis(50));
            }
        }
    };
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(GATE_HANDSHAKE_TIMEOUT));
    let _ = sock.set_write_timeout(Some(GATE_HANDSHAKE_TIMEOUT));

    let mut hello = [0u8; 8];
    hello[0..4].copy_from_slice(&GATE_MAGIC);
    hello[4..8].copy_from_slice(&(pp_stage as u32).to_le_bytes());
    sock.write_all(&hello).with_context(|| {
        format!("PP stage {pp_stage} failed writing send-gate handshake to {addr}")
    })?;

    let mut ack = [0u8; 8];
    sock.read_exact(&mut ack).with_context(|| {
        format!("PP stage {pp_stage} failed reading send-gate handshake ACK from {addr}")
    })?;
    let expected_peer = (pp_stage + 1) as u32;
    let got_peer = u32::from_le_bytes([ack[4], ack[5], ack[6], ack[7]]);
    if ack[0..4] != GATE_MAGIC || got_peer != expected_peer {
        bail!(
            "PP stage {pp_stage} invalid send-gate ACK from {addr}: expected stage {expected_peer}, got {got_peer}"
        );
    }

    let _ = sock.set_read_timeout(None);
    let _ = sock.set_write_timeout(Some(GATE_WRITE_TIMEOUT));
    Ok(sock)
}

fn accept_gate_peer(
    listener: TcpListener,
    pp_stage: usize,
    timeout: Duration,
) -> Result<PpIbRecvGate> {
    listener
        .set_nonblocking(true)
        .with_context(|| format!("PP stage {pp_stage} failed setting gate listener nonblocking"))?;
    let deadline = Instant::now() + timeout;
    let (mut sock, peer_addr) = loop {
        match listener.accept() {
            Ok(pair) => break pair,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    bail!(
                        "PP stage {pp_stage} timed out waiting for upstream stage {} gate connect",
                        pp_stage.saturating_sub(1)
                    );
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("PP stage {pp_stage} failed accepting upstream gate socket")
                });
            }
        }
    };
    sock.set_nonblocking(false).with_context(|| {
        format!("PP stage {pp_stage} failed setting accepted gate socket blocking")
    })?;
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(GATE_HANDSHAKE_TIMEOUT));
    let _ = sock.set_write_timeout(Some(GATE_HANDSHAKE_TIMEOUT));

    let mut hello = [0u8; 8];
    sock.read_exact(&mut hello).with_context(|| {
        format!("PP stage {pp_stage} failed reading recv-gate handshake from {peer_addr}")
    })?;
    let expected_from = (pp_stage - 1) as u32;
    let got_from = u32::from_le_bytes([hello[4], hello[5], hello[6], hello[7]]);
    if hello[0..4] != GATE_MAGIC || got_from != expected_from {
        bail!(
            "PP stage {pp_stage} invalid recv-gate hello from {peer_addr}: expected stage {expected_from}, got {got_from}"
        );
    }

    let mut ack = [0u8; 8];
    ack[0..4].copy_from_slice(&GATE_MAGIC);
    ack[4..8].copy_from_slice(&(pp_stage as u32).to_le_bytes());
    sock.write_all(&ack).with_context(|| {
        format!("PP stage {pp_stage} failed writing recv-gate ACK to {peer_addr}")
    })?;

    let _ = sock.set_read_timeout(Some(GATE_READ_TIMEOUT));
    let _ = sock.set_write_timeout(Some(GATE_WRITE_TIMEOUT));
    let _ = set_tcp_busy_poll(&sock, 500);
    PpIbRecvGate::new(sock)
}

/// Establishes direct adjacent-stage TCP send-gate links (`0->1`, `1->2`, ...) in deadlock-free
/// even-links-first / odd-links-second parity order (matching `create_pp_link_comms`).
pub(super) fn establish_pp_gate_links(
    pp_stage: usize,
    pp_size: usize,
    init: PpGateInit,
) -> Result<(Option<PpIbRecvGate>, Option<TcpStream>)> {
    if pp_size < 2 {
        return Ok((None, None));
    }
    let mut recv_listener = init.recv_listener;
    let next_stage_addr = init.next_stage_addr;
    let has_recv = pp_stage > 0 && recv_listener.is_some();
    let has_send = pp_stage + 1 < pp_size && next_stage_addr.is_some();
    let mut recv_gate: Option<PpIbRecvGate> = None;
    let mut send_sock: Option<TcpStream> = None;

    for parity in 0..2usize {
        if has_send
            && pp_stage % 2 == parity
            && let Some(addr) = next_stage_addr
        {
            send_sock = Some(connect_gate_peer(addr, pp_stage, GATE_CONNECT_TIMEOUT)?);
        }
        if has_recv
            && (pp_stage - 1) % 2 == parity
            && let Some(lis) = recv_listener.take()
        {
            recv_gate = Some(accept_gate_peer(lis, pp_stage, GATE_ACCEPT_TIMEOUT)?);
        }
    }
    Ok((recv_gate, send_sock))
}

/// Cloneable shutdown wake handle for a receiver gate socket so `PpIbRecvShared::abort`
/// unblocks a pending `PpIbRecvGate::wait_ready` immediately on error or teardown.
pub(super) struct PpIbRecvGateWake {
    sock: TcpStream,
}

impl PpIbRecvGateWake {
    pub(super) fn wake_shutdown(&self) {
        let _ = self.sock.shutdown(Shutdown::Both);
    }
}

/// Receiver-side prefill readiness gate owned exclusively by `PpIbRecvWorker`.
pub(super) struct PpIbRecvGate {
    sock: TcpStream,
    wake: Arc<PpIbRecvGateWake>,
}

impl PpIbRecvGate {
    pub(super) fn new(sock: TcpStream) -> Result<Self> {
        let wake_sock = sock
            .try_clone()
            .context("failed cloning PP IB recv-gate socket for shutdown wake")?;
        Ok(Self {
            sock,
            wake: Arc::new(PpIbRecvGateWake { sock: wake_sock }),
        })
    }

    pub(super) fn wake_handle(&self) -> Arc<PpIbRecvGateWake> {
        Arc::clone(&self.wake)
    }

    /// Blocks on the CPU (zero GPU SM occupancy) until upstream Stage `s-1` signals that
    /// `expected_step_seq`'s activation payload is packed and ready for `ncclRecv`.
    pub(super) fn wait_ready(&mut self, expected_step_seq: u64) -> Result<()> {
        let mut buf = [0u8; 8];
        self.sock.read_exact(&mut buf).with_context(|| {
            format!("PP IB recv gate closed while waiting for step_seq={expected_step_seq}")
        })?;
        let got = u64::from_le_bytes(buf);
        if got != expected_step_seq {
            bail!("PP IB recv gate seq mismatch: expected {expected_step_seq}, got {got}");
        }
        Ok(())
    }
}

/// Pure-Rust double-buffered `[2]` send-gate FIFO slot ordering state machine
/// (unit-testable without a GPU).
#[derive(Debug, Default)]
pub(super) struct SendGateSlotState {
    slot_in_flight: [bool; PP_RING_SLOTS],
    slot_step_seq: [Option<u64>; PP_RING_SLOTS],
    last_submitted_seq: Option<u64>,
    last_notified_seq: Option<u64>,
    aborted: Option<String>,
}

impl SendGateSlotState {
    #[inline]
    pub(super) fn can_acquire_slot(&self, slot: usize) -> Result<bool> {
        if let Some(ref msg) = self.aborted {
            bail!("PP IB send gate aborted: {msg}");
        }
        Ok(!self.slot_in_flight[slot & 1])
    }

    pub(super) fn mark_slot_submitted(&mut self, slot: usize, step_seq: u64) -> Result<()> {
        if let Some(ref msg) = self.aborted {
            bail!("PP IB send gate aborted: {msg}");
        }
        let s = slot & 1;
        if self.slot_in_flight[s] {
            bail!("PP IB send gate slot {s} already in flight for step_seq={step_seq}");
        }
        if let Some(prev) = self.last_submitted_seq
            && step_seq <= prev
        {
            bail!("PP IB send gate non-monotonic submission step_seq={step_seq} (prev={prev})");
        }
        self.slot_in_flight[s] = true;
        self.slot_step_seq[s] = Some(step_seq);
        self.last_submitted_seq = Some(step_seq);
        Ok(())
    }

    pub(super) fn mark_slot_notified(&mut self, slot: usize, step_seq: u64) -> Result<()> {
        let s = slot & 1;
        if !self.slot_in_flight[s] || self.slot_step_seq[s] != Some(step_seq) {
            bail!(
                "PP IB send gate completion mismatch on slot {s}: got step_seq={step_seq}, expected {:?}",
                self.slot_step_seq[s]
            );
        }
        if let Some(prev) = self.last_notified_seq
            && step_seq <= prev
        {
            bail!("PP IB send gate non-monotonic completion step_seq={step_seq} (prev={prev})");
        }
        self.slot_in_flight[s] = false;
        self.slot_step_seq[s] = None;
        self.last_notified_seq = Some(step_seq);
        Ok(())
    }

    pub(super) fn abort(&mut self, msg: &str) {
        if self.aborted.is_none() {
            self.aborted = Some(msg.to_string());
        }
    }
}

pub(super) enum SendGateCmd {
    Notify { slot: usize, step_seq: u64 },
    Shutdown,
}

/// Cross-thread CUDA event & FIFO ordering bridge between Rank 0's `compute_stream` worker and
/// Stage `s`'s dedicated `onecat-pp{s}-ib-send` OS thread.
pub(super) struct PpIbSendGateShared {
    ev_gate_ready: [Mutex<Event>; PP_RING_SLOTS],
    state: Mutex<SendGateSlotState>,
    cv: Condvar,
    aborted: AtomicBool,
    tx: Mutex<Option<std_mpsc::Sender<SendGateCmd>>>,
    wake_sock: TcpStream,
}

impl PpIbSendGateShared {
    pub(super) fn new(
        sess: &Session,
        send_sock: &TcpStream,
    ) -> Result<(Arc<Self>, std_mpsc::Receiver<SendGateCmd>)> {
        let wake_sock = send_sock
            .try_clone()
            .context("failed cloning PP IB send-gate socket for shutdown wake")?;
        let (tx, rx) = std_mpsc::channel::<SendGateCmd>();
        let shared = Arc::new(Self {
            ev_gate_ready: [
                Mutex::new(Event::new(sess, false)?),
                Mutex::new(Event::new(sess, false)?),
            ],
            state: Mutex::new(SendGateSlotState::default()),
            cv: Condvar::new(),
            aborted: AtomicBool::new(false),
            tx: Mutex::new(Some(tx)),
            wake_sock,
        });
        Ok((shared, rx))
    }

    /// Records `ev_gate_ready[slot]` on `compute_stream` (zero CPU wait on the current step!) and
    /// enqueues `onecat-pp{s}-ib-send` to emit the 8-byte readiness token to Stage `s+1` as soon
    /// as `compute_stream` completes packing `d_pp_send_ring[slot]`.
    pub(super) fn notify_when_ready(
        &self,
        slot: usize,
        step_seq: u64,
        compute_stream: OnecatStream,
    ) -> Result<()> {
        let slot = slot & 1;
        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("PpIbSendGateShared state mutex poisoned"))?;
            while !st.can_acquire_slot(slot)? {
                st = self
                    .cv
                    .wait(st)
                    .map_err(|_| anyhow::anyhow!("PpIbSendGateShared condvar poisoned"))?;
            }
        }
        {
            let ev = self.ev_gate_ready[slot]
                .lock()
                .map_err(|_| anyhow::anyhow!("ev_gate_ready mutex poisoned"))?;
            ev.record(compute_stream)?;
        }
        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("PpIbSendGateShared state mutex poisoned"))?;
            st.mark_slot_submitted(slot, step_seq)?;
        }
        let send_res = {
            let guard = self
                .tx
                .lock()
                .map_err(|_| anyhow::anyhow!("PpIbSendGateShared tx mutex poisoned"))?;
            match guard.as_ref() {
                Some(tx) => tx
                    .send(SendGateCmd::Notify { slot, step_seq })
                    .map_err(|_| anyhow::anyhow!("PP IB send-gate worker disconnected")),
                None => Err(anyhow::anyhow!("PP IB send-gate worker already shut down")),
            }
        };
        if let Err(e) = send_res {
            self.abort(&e.to_string());
            return Err(e);
        }
        Ok(())
    }

    fn mark_notified(&self, slot: usize, step_seq: u64) -> Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("PpIbSendGateShared state mutex poisoned"))?;
        st.mark_slot_notified(slot, step_seq)?;
        self.cv.notify_all();
        Ok(())
    }

    pub(super) fn abort(&self, msg: &str) {
        self.aborted.store(true, Ordering::Release);
        let _ = self.wake_sock.shutdown(Shutdown::Both);
        if let Ok(mut tx) = self.tx.lock()
            && let Some(sender) = tx.take()
        {
            let _ = sender.send(SendGateCmd::Shutdown);
        }
        if let Ok(mut st) = self.state.lock() {
            st.abort(msg);
            self.cv.notify_all();
        }
    }
}

/// Dedicated `onecat-pp{s}-ib-send` OS thread on Stages `0..PP-2`: polls `ev_gate_ready[slot]`
/// off the compute thread (zero GPU/compute stall, ~0% CPU) and writes the 8-byte `step_seq`
/// readiness token to Stage `s+1`'s `PpIbRecvWorker`.
pub(super) struct PpIbSendGateWorker {
    shared: Arc<PpIbSendGateShared>,
    handle: Option<JoinHandle<()>>,
}

impl PpIbSendGateWorker {
    pub(super) fn spawn(
        pp_stage: usize,
        bind_sess: Option<Session>,
        send_sock: TcpStream,
        shared: Arc<PpIbSendGateShared>,
        rx: std_mpsc::Receiver<SendGateCmd>,
    ) -> Result<Self> {
        let shared_c = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("onecat-pp{pp_stage}-ib-send"))
            .spawn(move || ib_send_gate_worker_main(bind_sess, send_sock, shared_c, rx))
            .with_context(|| format!("failed spawning PP stage {pp_stage} IB send-gate worker"))?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    pub(super) fn shutdown(&mut self) {
        self.shared.abort("shutdown");
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for PpIbSendGateWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn wait_event_ready_or_abort(ev_lock: &Mutex<Event>, aborted: &AtomicBool) -> Result<()> {
    loop {
        if aborted.load(Ordering::Acquire) {
            bail!("PP IB send-gate aborted while waiting for compute event");
        }
        let ready = {
            let ev = ev_lock
                .lock()
                .map_err(|_| anyhow::anyhow!("ev_gate_ready mutex poisoned"))?;
            ev.is_ready()?
        };
        if ready {
            return Ok(());
        }
        thread::sleep(GATE_EVENT_POLL_SLEEP);
    }
}

fn ib_send_gate_worker_main(
    bind_sess: Option<Session>,
    mut send_sock: TcpStream,
    shared: Arc<PpIbSendGateShared>,
    rx: std_mpsc::Receiver<SendGateCmd>,
) {
    if let Some(ref s) = bind_sess
        && let Err(e) = s.bind_thread()
    {
        shared.abort(&format!("IB send-gate thread device bind failed: {e}"));
        return;
    }
    while let Ok(cmd) = rx.recv() {
        match cmd {
            SendGateCmd::Shutdown => break,
            SendGateCmd::Notify { slot, step_seq } => {
                let res = (|| -> Result<()> {
                    wait_event_ready_or_abort(&shared.ev_gate_ready[slot & 1], &shared.aborted)?;
                    send_sock
                        .write_all(&step_seq.to_le_bytes())
                        .with_context(|| {
                            format!("failed sending PP IB readiness token for step_seq={step_seq}")
                        })?;
                    shared.mark_notified(slot, step_seq)?;
                    Ok(())
                })();
                if let Err(e) = res {
                    shared.abort(&e.to_string());
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_send_gate_threshold_skips_decode_and_gates_prefill() {
        // Zero and Decode/Verify transfers (< 4 MiB) MUST bypass the gate (0 extra RTT).
        assert!(!should_gate_prefill_ib(0));
        assert!(!should_gate_prefill_ib(40_960)); // M=1 decode (~40 KiB)
        assert!(!should_gate_prefill_ib(64 * 40_960)); // M=64 (~2.62 MiB)
        assert!(!should_gate_prefill_ib(PP_SEND_GATE_MIN_BYTES - 1));

        // Prefill chunks (>= 4 MiB, M >= 128) MUST activate send-gated IB recv.
        assert!(should_gate_prefill_ib(PP_SEND_GATE_MIN_BYTES));
        assert!(should_gate_prefill_ib(128 * 40_960)); // M=128 (~5.24 MiB)
        assert!(should_gate_prefill_ib(4096 * 40_960)); // M=4096 (~167.8 MiB)
    }

    #[test]
    fn gate_addr_binary_codec_roundtrips_ipv4_ipv6_and_fails_closed() {
        assert_eq!(decode_gate_addr(&[]).unwrap(), None);

        let v4: SocketAddr = "10.0.1.42:49152".parse().unwrap();
        let mut buf4 = Vec::new();
        encode_gate_addr(v4, &mut buf4);
        assert_eq!(buf4.len(), 7);
        assert_eq!(decode_gate_addr(&buf4).unwrap(), Some(v4));

        let v6: SocketAddr = "[2001:db8::7]:31337".parse().unwrap();
        let mut buf6 = Vec::new();
        encode_gate_addr(v6, &mut buf6);
        assert_eq!(buf6.len(), 19);
        assert_eq!(decode_gate_addr(&buf6).unwrap(), Some(v6));

        // Truncated, unknown tag, and port 0 MUST fail closed.
        assert!(decode_gate_addr(&buf4[..6]).is_err());
        assert!(decode_gate_addr(&buf6[..18]).is_err());
        assert!(decode_gate_addr(&[9, 1, 2, 3, 4, 0, 1]).is_err());
        assert!(decode_gate_addr(&[4, 127, 0, 0, 1, 0, 0]).is_err());
    }

    #[test]
    fn send_gate_slot_state_enforces_fifo_double_buffering_and_mixed_sequences() {
        let mut st = SendGateSlotState::default();

        // Prefill chunks 0 (slot 0) and 1 (slot 1) overlap concurrently.
        assert!(st.can_acquire_slot(0).unwrap());
        st.mark_slot_submitted(0, 0).unwrap();
        assert!(!st.can_acquire_slot(0).unwrap());
        assert!(st.can_acquire_slot(1).unwrap());
        st.mark_slot_submitted(1, 1).unwrap();
        assert!(!st.can_acquire_slot(1).unwrap());

        // Submitting into busy slot 0 must fail until chunk 0 finishes notification.
        assert!(st.mark_slot_submitted(0, 2).is_err());
        // Out-of-order completion on wrong step_seq must fail closed.
        assert!(st.mark_slot_notified(0, 99).is_err());

        // Complete chunk 0 -> slot 0 becomes reusable for chunk 2.
        st.mark_slot_notified(0, 0).unwrap();
        assert!(st.can_acquire_slot(0).unwrap());
        st.mark_slot_submitted(0, 2).unwrap();

        // Complete chunk 1 and chunk 2; then skip ungated decode steps 3..99 and gate step 100.
        st.mark_slot_notified(1, 1).unwrap();
        st.mark_slot_notified(0, 2).unwrap();
        st.mark_slot_submitted(0, 100).unwrap();
        st.mark_slot_notified(0, 100).unwrap();

        // Non-monotonic step_seq must fail closed.
        assert!(st.mark_slot_submitted(1, 100).is_err());
        assert!(st.mark_slot_submitted(1, 50).is_err());

        // Abort immediately propagates as Err on acquire and submit.
        st.abort("peer disconnected");
        assert!(st.can_acquire_slot(0).is_err());
        assert!(st.mark_slot_submitted(1, 101).is_err());
    }

    #[test]
    fn establish_pp4_gate_links_parity_handshake_and_token_streaming() {
        const PP_SIZE: usize = 4;
        let mut listeners = Vec::with_capacity(PP_SIZE);
        let mut addrs = Vec::with_capacity(PP_SIZE);
        listeners.push(None);
        addrs.push(None);
        for _ in 1..PP_SIZE {
            let (lis, port) = bind_recv_gate_listener(false).unwrap();
            listeners.push(Some(lis));
            addrs.push(Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)));
        }

        let mut handles = Vec::with_capacity(PP_SIZE);
        for (stage, listener_slot) in listeners.iter_mut().enumerate().take(PP_SIZE) {
            let init = PpGateInit {
                recv_listener: listener_slot.take(),
                next_stage_addr: addrs.get(stage + 1).copied().flatten(),
            };
            handles.push(thread::spawn(move || {
                let (mut recv_gate, mut send_sock) =
                    establish_pp_gate_links(stage, PP_SIZE, init).unwrap();
                assert_eq!(recv_gate.is_some(), stage > 0);
                assert_eq!(send_sock.is_some(), stage + 1 < PP_SIZE);

                // Stream 5 gated prefill tokens (skipping ungated decode seqs) across all 4 stages.
                for step_seq in [0u64, 1, 2, 17, 18] {
                    if let Some(gate) = recv_gate.as_mut() {
                        gate.wait_ready(step_seq).unwrap();
                    }
                    if let Some(sock) = send_sock.as_mut() {
                        sock.write_all(&step_seq.to_le_bytes()).unwrap();
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn recv_gate_rejects_seq_mismatch_and_unblocks_immediately_on_abort() {
        let (lis, port) = bind_recv_gate_listener(false).unwrap();
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
        let timeout = Duration::from_secs(5);
        let s0 = thread::spawn(move || connect_gate_peer(addr, 0, timeout).unwrap());
        let mut gate = accept_gate_peer(lis, 1, timeout).unwrap();
        let mut sender = s0.join().unwrap();

        // Valid token passes; mismatched seq fails closed.
        sender.write_all(&7u64.to_le_bytes()).unwrap();
        gate.wait_ready(7).unwrap();
        sender.write_all(&99u64.to_le_bytes()).unwrap();
        let err = gate.wait_ready(8).unwrap_err();
        assert!(err.to_string().contains("mismatch"), "{err}");

        // Blocking wait_ready unblocks immediately when wake_handle triggers shutdown.
        let wake = gate.wake_handle();
        let waiter = thread::spawn(move || gate.wait_ready(9));
        thread::sleep(Duration::from_millis(20));
        wake.wake_shutdown();
        assert!(waiter.join().unwrap().is_err());
    }
}
