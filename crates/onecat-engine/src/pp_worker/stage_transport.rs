// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Model-neutral PP stage handover transport: double-buffered rank-0 transfer rings,
// NCCL send to the next stage and TP broadcast of the received activations.

use anyhow::Result;
use onecat_models::blocks::require_comm;
use onecat_models::{PP_RING_SLOTS, PipelineStage, handover_ring_slot_bytes};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::stage_worker::RecvRingInfo;

/// Peer rank of the downstream stage inside the 2-rank link communicator
/// (`create_pp_link_comms`: the sending side is rank 0, the receiving side rank 1).
const PP_LINK_SEND_PEER: i32 = 1;

/// Moves the packed activations of one PP stage between the model's fixed graph buffers and the
/// neighbouring stages. The model only supplies the byte counts and the two fixed buffers; what is
/// packed into them stays model-specific.
pub(super) struct StageTransport {
    // Declared first so the communicator is destroyed before the buffers it transfers.
    send_comm: Option<Comm>,
    recv_ring: [DeviceBuffer; PP_RING_SLOTS],
    send_ring: [DeviceBuffer; PP_RING_SLOTS],
    ingress: (DeviceMutPtr, usize),
    egress: (DevicePtr, usize),
    rank: usize,
    tp_size: usize,
    pp_stage: usize,
    pp_size: usize,
}

impl StageTransport {
    /// Allocates the rank-0 rings (zeroed on the compute stream) sized from the runner's handover
    /// buffers; every other rank gets empty rings.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new<R: PipelineStage>(
        sess: &Session,
        runner: &R,
        send_comm: Option<Comm>,
        rank: usize,
        tp_size: usize,
        pp_stage: usize,
        pp_size: usize,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let ingress = runner.handover_ingress();
        let egress = runner.handover_egress();
        let rings_here = rank == 0 && pp_size > 1;
        let alloc_ring = |present: bool,
                          bytes_per_token: usize,
                          capacity: usize|
         -> Result<[DeviceBuffer; PP_RING_SLOTS]> {
            if rings_here && present {
                let slot_bytes = handover_ring_slot_bytes(bytes_per_token, capacity);
                Ok([
                    sess.alloc_zeroed(slot_bytes, stream)?,
                    sess.alloc_zeroed(slot_bytes, stream)?,
                ])
            } else {
                Ok([sess.alloc_buffer(0)?, sess.alloc_buffer(0)?])
            }
        };
        let recv_ring = alloc_ring(
            ingress.1 > 0,
            runner.handover_recv_bytes_per_token(),
            ingress.1,
        )?;
        let send_ring = alloc_ring(egress.1 > 0, runner.handover_send_nbytes(1), egress.1)?;
        Ok(Self {
            send_comm,
            recv_ring,
            send_ring,
            ingress,
            egress,
            rank,
            tp_size,
            pp_stage,
            pp_size,
        })
    }

    /// Rank-0 receive ring slots, the fixed graph-ingress buffer, the per-slot capacity in bytes and
    /// the handover bytes per token, for the dedicated IB receiver thread.
    pub(super) fn recv_ring_info<R: PipelineStage>(&self, runner: &R) -> RecvRingInfo {
        let slot_bytes = self.recv_ring[0].len().min(self.recv_ring[1].len());
        (
            [
                DeviceMutPtr::from_buf(&self.recv_ring[0]),
                DeviceMutPtr::from_buf(&self.recv_ring[1]),
            ],
            self.ingress.0,
            slot_bytes,
            runner.handover_recv_bytes_per_token(),
        )
    }

    /// Copies the received activations of rank-0 ring slot `slot` into the fixed graph-ingress
    /// buffer on `stream` (~0.5-2 us HBM D2D).
    pub(super) fn stage_recv_slot_to_graph<R: PipelineStage>(
        &self,
        runner: &R,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = runner.handover_recv_nbytes(num_tokens);
        let ring_buf = &self.recv_ring[slot % PP_RING_SLOTS];
        if nbytes == 0 || nbytes > ring_buf.len() || nbytes > self.ingress.1 {
            return Ok(());
        }
        ops_mem::memcpy_d2d_async(
            self.ingress.0,
            DevicePtr::from_buf(ring_buf),
            nbytes,
            stream,
        )
    }

    /// Broadcasts the received graph-ingress buffer from TP rank 0 to the other TP ranks.
    pub(super) fn broadcast_recv_tp<R: PipelineStage>(
        &self,
        runner: &R,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.tp_size <= 1 {
            return Ok(());
        }
        let nbytes = runner.handover_recv_nbytes(num_tokens);
        let tp_comm = require_comm(tp_comm, "PP broadcast_recv_tp")?;
        ops_comm::broadcast(tp_comm, self.ingress.0, nbytes, 0, stream)
    }

    /// Copies the fixed graph-egress buffer into rank-0 send ring slot `slot` on `stream` so the
    /// compute stream can start the next micro-batch without waiting for the send; `false` when
    /// nothing was staged.
    pub(super) fn stage_graph_to_send_slot<R: PipelineStage>(
        &self,
        runner: &R,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if runner.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(false);
        }
        let nbytes = runner.handover_send_nbytes(num_tokens);
        let ring_buf = &self.send_ring[slot % PP_RING_SLOTS];
        if nbytes == 0 || nbytes > ring_buf.len() || nbytes > self.egress.1 {
            return Ok(false);
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(ring_buf),
            self.egress.0,
            nbytes,
            stream,
        )?;
        Ok(true)
    }

    /// Sends rank-0 send ring slot `slot` to the downstream stage.
    pub(super) fn send_ring_slot<R: PipelineStage>(
        &self,
        runner: &R,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = runner.handover_send_nbytes(num_tokens);
        ops_comm::send(
            self.require_send_comm()?,
            DevicePtr::from_buf(&self.send_ring[slot % PP_RING_SLOTS]),
            nbytes,
            PP_LINK_SEND_PEER,
            stream,
        )
    }

    /// Sends the fixed graph-egress buffer from rank 0 to the downstream stage.
    pub(super) fn send_graph_egress<R: PipelineStage>(
        &self,
        runner: &R,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = runner.handover_send_nbytes(num_tokens);
        ops_comm::send(
            self.require_send_comm()?,
            self.egress.0,
            nbytes,
            PP_LINK_SEND_PEER,
            stream,
        )
    }

    fn require_send_comm(&self) -> Result<&Comm> {
        self.send_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!("PP stage {} rank 0 missing pp_send_comm", self.pp_stage)
        })
    }
}
