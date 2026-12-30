// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Type-erased rank step of the pipeline stages driven through `PipelineStage`.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicU64};

use anyhow::Result;
use onecat_models::{PipelineStage, PipelineStageVisitor, StageBuilder};
use onecat_ops::{Comm, GraphCache, OnecatStream, Session};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};

use crate::engine::host_state_slab::HostStateSlab;

use super::ib_gate::PpIbSendGateShared;
use super::ib_ring::PpIbRecvShared;
use super::stage_step::execute_pp_rank_step;
use super::stage_transport::StageTransport;
use super::stage_worker::{StageAsyncState, StageRankInit, StageRankReply, StageSamplerBufs};
use super::stage_worker_init::stage_rank_init;
use super::wire::PpWireFrame;

/// One rank's step on a stage driven through [`PipelineStage`], with the model type erased so the
/// rank worker names no family.
pub(super) trait TraitStageStep {
    #[allow(clippy::too_many_arguments)]
    fn execute_step(
        &mut self,
        rank: usize,
        world_size: usize,
        sess: &Session,
        tp_comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sb: &mut StageSamplerBufs,
        state_slab: &mut Option<HostStateSlab>,
        async_state: &mut StageAsyncState,
        tp_barrier: &Barrier,
        recv_ok: &AtomicBool,
        lockstep_failed_gen: &AtomicU64,
        lockstep_gen: &mut u64,
        step_seq: u64,
        async_recv_gen: Option<u64>,
        ib_recv_shared: Option<&PpIbRecvShared>,
        ib_send_gate: Option<&PpIbSendGateShared>,
        frame: &PpWireFrame,
        vocab_size: i32,
        stream: OnecatStream,
        pp_send_stream: Option<OnecatStream>,
    ) -> Result<StageRankReply>;
}

struct TraitStage<R: PipelineStage> {
    // Declared first so its send communicator is destroyed before the runner's send buffer.
    transport: StageTransport,
    runner: R,
}

impl<R: PipelineStage> TraitStageStep for TraitStage<R> {
    fn execute_step(
        &mut self,
        rank: usize,
        world_size: usize,
        sess: &Session,
        tp_comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sb: &mut StageSamplerBufs,
        state_slab: &mut Option<HostStateSlab>,
        async_state: &mut StageAsyncState,
        tp_barrier: &Barrier,
        recv_ok: &AtomicBool,
        lockstep_failed_gen: &AtomicU64,
        lockstep_gen: &mut u64,
        step_seq: u64,
        async_recv_gen: Option<u64>,
        ib_recv_shared: Option<&PpIbRecvShared>,
        ib_send_gate: Option<&PpIbSendGateShared>,
        frame: &PpWireFrame,
        vocab_size: i32,
        stream: OnecatStream,
        pp_send_stream: Option<OnecatStream>,
    ) -> Result<StageRankReply> {
        execute_pp_rank_step(
            rank,
            world_size,
            sess,
            tp_comm,
            &mut self.runner,
            &self.transport,
            graph_cache,
            sb,
            state_slab,
            async_state,
            tp_barrier,
            recv_ok,
            lockstep_failed_gen,
            lockstep_gen,
            step_seq,
            async_recv_gen,
            ib_recv_shared,
            ib_send_gate,
            frame,
            vocab_size,
            stream,
            pp_send_stream,
        )
    }
}

type TraitStageInit = (
    Box<dyn TraitStageStep>,
    GraphCache,
    StageSamplerBufs,
    Option<HostStateSlab>,
    StageRankInit,
);

/// Loads and captures one rank of whatever stage runner the model family maps to.
pub(super) struct InitTraitStage<'a> {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) sess: &'a Session,
    pub(super) tp_comm: Option<&'a Comm>,
    pub(super) dcp_comm: Option<Comm>,
    pub(super) pp_send_comm: Option<Comm>,
    pub(super) config: &'a EngineConfig,
    pub(super) dspark_dir: Option<&'a std::path::Path>,
    pub(super) model_cfg: &'a ModelConfig,
    pub(super) plan: &'a SM70ExecutionPlan,
    pub(super) tp_barrier: &'a Barrier,
    pub(super) graph_abort: &'a AtomicBool,
}

impl PipelineStageVisitor for InitTraitStage<'_> {
    type Output = Result<TraitStageInit>;

    fn visit<R: PipelineStage + 'static>(self, build: StageBuilder<R>) -> Self::Output {
        let (runner, graph_cache, sampler_bufs, state_slab, transport, report) = stage_rank_init(
            self.rank,
            self.world_size,
            self.sess,
            self.tp_comm,
            self.dcp_comm,
            self.pp_send_comm,
            self.config,
            self.dspark_dir,
            self.model_cfg,
            self.plan,
            self.tp_barrier,
            self.graph_abort,
            build,
        )?;
        let stage = Box::new(TraitStage { transport, runner });
        Ok((stage, graph_cache, sampler_bufs, state_slab, report))
    }
}
