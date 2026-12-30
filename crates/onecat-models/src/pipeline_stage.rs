// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pipeline-parallel stage and stage-local speculation traits used by the PP engine.

use std::ops::Range;
use std::path::Path;
use std::sync::Barrier;

use anyhow::{Result, anyhow, bail};
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, Session};

use onecat_plan::{ModelConfig, ModelFamily, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::deepseek_v41::{DraftTicket, PdStageKvView};
use crate::{DeepseekV41Rank, GraphCaptureDims, ModelRunner, StepInput};

/// Depth of the double-buffered receive and send rings between the stages.
pub const PP_RING_SLOTS: usize = 2;

/// Largest PP micro-batch (tokens) handed over asynchronously through the transfer rings; larger
/// steps are chunked by the prefill pipe or handed over eagerly through the fixed graph buffers.
pub const PP_ASYNC_MAX_TOKENS: usize = 4096;

/// Bytes of one transfer-ring slot: a full async micro-batch (`PP_ASYNC_MAX_TOKENS` tokens) of
/// `bytes_per_token`, capped by the fixed graph buffer `buffer_capacity` it is copied from or into.
/// Shared by the engine's rings and by models that reserve VRAM for them before sizing their KV pool.
pub fn handover_ring_slot_bytes(bytes_per_token: usize, buffer_capacity: usize) -> usize {
    (PP_ASYNC_MAX_TOKENS * bytes_per_token).min(buffer_capacity)
}

/// One pipeline-parallel stage of a model: stage role, inter-stage handover and the optional
/// split of the stage graph. The engine drives its PP stages through this trait; the looped
/// GLM-5.4 pipeline (two passes per middle stage, loop link) runs through
/// [`LoopedPpStage`](crate::looped_pp::LoopedPpStage).
pub trait PipelineStage: ModelRunner {
    /// Whether this stage embeds tokens (no upstream handover to receive).
    fn is_first_stage(&self) -> bool;
    /// Whether this stage owns the LM head (no downstream handover to send).
    fn is_last_stage(&self) -> bool;
    /// Global layer range `[start, end)` executed by this stage.
    fn stage_layers(&self) -> Range<usize>;
    /// Bytes of upstream handover per token (0 on the first stage or without PP).
    fn handover_recv_bytes_per_token(&self) -> usize;
    /// Bytes received from the upstream stage for `num_tokens` tokens.
    fn handover_recv_nbytes(&self, num_tokens: i32) -> usize;
    /// Bytes sent to the downstream stage for `num_tokens` tokens.
    fn handover_send_nbytes(&self, num_tokens: i32) -> usize;

    /// Fixed graph-ingress buffer (pointer, capacity in bytes); empty on the first stage and without PP.
    fn handover_ingress(&self) -> (DeviceMutPtr, usize);
    /// Fixed graph-egress buffer (pointer, capacity in bytes); empty on the last stage and without PP.
    fn handover_egress(&self) -> (DevicePtr, usize);

    /// Pointer view of the stage's persistent KV caches and states for prefill/decode disaggregation transfers.
    fn pd_stage_kv_view(&self) -> Result<PdStageKvView> {
        bail!("this pipeline stage has no prefill/decode disaggregation KV view")
    }

    /// Prepares a graph replay for a stage whose handover is pipelined with the forward.
    fn prepare_pipelined_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_graph_replay(sess, input, bucket_size, stream)
    }

    /// Local layer index at which the stage graph is captured in two segments, if any.
    fn graph_split_layer(&self) -> Option<usize> {
        None
    }

    /// Runs the local layer slice `layers` (relative to the stage) for split graph capture.
    #[allow(clippy::too_many_arguments)]
    fn forward_graph_segment(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _dims: GraphCaptureDims,
        _layers: Range<usize>,
        _run_ingress: bool,
        _run_egress: bool,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("forward_graph_segment called on a stage without a graph split layer")
    }

    /// Completes the asynchronous host work the head segment of a split graph needs on the stream
    /// before it launches (see [`PipelineStage::graph_split_layer`]).
    fn before_graph_head_launch(&self, _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    /// Completes the remaining asynchronous host work that must be on the stream before the graph
    /// (or the tail segment of a split graph) launches.
    fn before_graph_launch(&self, _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    /// Copies KV blocks `src[i] -> dst[i]` (speculative verify crossing a page boundary).
    fn copy_kv_blocks(
        &mut self,
        _comm: Option<&Comm>,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        _stream: OnecatStream,
    ) -> Result<()> {
        if src_blocks.is_empty() && dst_blocks.is_empty() {
            return Ok(());
        }
        bail!("copy_kv_blocks is not implemented for this pipeline stage")
    }

    /// Stage-local speculation (draft + verify), `None` when the model has none.
    fn speculator(&mut self) -> Option<&mut dyn StageSpeculator> {
        None
    }

    /// Shared-borrow variant of [`PipelineStage::speculator`].
    fn speculator_ref(&self) -> Option<&dyn StageSpeculator> {
        None
    }
}

/// Draft and verify calls the PP engine makes on the speculating (final) stage.
pub trait StageSpeculator {
    /// Whether a draft model is loaded on this stage.
    fn has_draft(&self) -> bool;
    /// Maximum verify query length per sequence (target token plus drafted tokens).
    fn verify_k(&self) -> usize;
    /// Largest sequence batch the verify graphs and draft buffers support.
    fn verify_max_batch(&self) -> usize;
    /// Whether the stage keeps per-slot rollback state that verify must snapshot and commit.
    fn has_verify_rollback_state(&self) -> bool;
    /// Enables saving rollback state during an eager verify forward.
    fn set_verify_save_rollback_state(&mut self, enabled: bool);
    /// Snapshots the verify rollback state per state slot so pipelined micro-batches never overwrite it.
    fn snapshot_verify_rollback_by_slot(
        &self,
        state_slots: &[i32],
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()>;
    /// Commits rollback state after `accept_idx[s]` drafted tokens were accepted per slot.
    fn verify_commit_accept(
        &mut self,
        state_slots: &[i32],
        accept_idx: &[i32],
        verify_k: i32,
        stream: OnecatStream,
    ) -> Result<()>;
    /// Prepares a verify graph replay for `batch_bucket` sequences of `verify_k` query tokens.
    fn prepare_verify_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()>;
    /// Prepares the dummy metadata for capturing a verify graph.
    fn prepare_verify_capture(
        &mut self,
        sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims>;
    /// Ends a verify graph capture started by `prepare_verify_capture`.
    fn end_verify_capture(&mut self);
    /// Verify token IDs produced inside the verify graph, when the graph fuses the argmax.
    fn verify_tokens_buf(&self) -> Option<&DeviceBuffer>;
    /// Materializes FP16 verify logits for non-greedy sampling.
    fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Loads the draft model from `dir`; `false` when the stage has no draft weights.
    fn load_draft(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        dir: &Path,
        loader_threads: usize,
    ) -> Result<bool>;
    /// Captures the draft graphs for `buckets`; returns the buckets captured.
    fn capture_draft_graphs(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        buckets: &[usize],
        tp_barrier: Option<&Barrier>,
        stream: OnecatStream,
    ) -> Result<Vec<usize>>;
    /// Enables direct capture of target features for the first `num_tokens` tokens (eager verify).
    fn draft_set_direct_aux_capture(&mut self, num_tokens: i32);
    /// Disables target feature capture for non-speculative steps.
    fn draft_clear_aux_capture(&mut self);
    /// Stages the draft context metadata for a verify step; returns the staged token count.
    fn draft_stage_verify_ctx_meta(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize>;
    /// Configures feature capture for a prefill chunk; returns `(ctx_slots, ctx_positions)` to commit after forward.
    fn draft_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)>;
    /// Waits for the previous step's verify-token device-to-host copy.
    fn draft_wait_prev_verify_tokens(&self, stream: OnecatStream) -> Result<()>;
    /// Records that the verify tokens are ready on `stream`.
    fn draft_record_verify_done(&self, stream: OnecatStream) -> Result<()>;
    /// Launches the context commit staged by `draft_stage_verify_ctx_meta` without host sync.
    fn draft_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()>;
    /// Commits target context into the draft model for the given slots and positions.
    fn draft_commit_context(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        state_slots: &[i32],
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()>;
    /// Enqueues a draft round whose anchor tokens come from the verify forward on the GPU (greedy);
    /// `staged_ctx_count` tokens of staged context are committed first, fused into the round when possible.
    #[allow(clippy::too_many_arguments)]
    fn draft_enqueue_greedy(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        vtoks_external: Option<&DeviceBuffer>,
        actual_b: usize,
        verify_k: usize,
        draft_steps: usize,
        staged_ctx_count: usize,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>>;
    /// Enqueues a draft round from host-provided anchors; the ticket completes the device-to-host copy.
    #[allow(clippy::too_many_arguments)]
    fn draft_enqueue(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        draft_steps: usize,
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<Option<DraftTicket>>;
    /// Runs a blocking draft round; returns the drafted tokens on rank 0 (empty on other TP ranks).
    fn draft_block(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Vec<i32>>;
}

/// Position of a rank's pipeline stage. The inter-stage transfer is owned by the engine; the
/// optional `dcp_comm` holds the 4-GPU intra-island full-mesh communicator for TP8 (`DCP=4`) MLA
/// attention and indexer collectives.
pub struct PipelineStageConfig {
    pub dcp_comm: Option<Comm>,
    pub pp_stage: usize,
    pub pp_size: usize,
}

/// Builds one rank's stage runner from its loaded weights.
pub type StageBuilder<R> = fn(
    &Session,
    WeightArena,
    &ModelConfig,
    &SM70ExecutionPlan,
    usize,
    PipelineStageConfig,
) -> Result<R>;

/// Receives the concrete stage runner type of a model family. The engine runs the same
/// monomorphised stage init and step for every family behind this trait; this is how it learns the
/// type without naming a family or a runner.
pub trait PipelineStageVisitor {
    type Output;

    fn visit<R: PipelineStage + 'static>(self, build: StageBuilder<R>) -> Self::Output;
}

/// Rejection of a model family that a pipeline stage factory does not serve.
pub(crate) fn unserved_family(family: ModelFamily) -> anyhow::Error {
    anyhow!("model family {family:?} has no pipeline stage runner")
}

/// The one place that maps a model family to its pipeline stage runner.
pub fn visit_pipeline_stage<V: PipelineStageVisitor>(
    model_cfg: &ModelConfig,
    visitor: V,
) -> Result<V::Output> {
    match model_cfg.family {
        ModelFamily::DeepseekV41 => Ok(visitor.visit(|sess, arena, cfg, plan, rank, stage| {
            DeepseekV41Rank::new_with_pp(sess, arena, cfg, plan, rank, Some(stage))
        })),
        other => Err(unserved_family(other)),
    }
}
