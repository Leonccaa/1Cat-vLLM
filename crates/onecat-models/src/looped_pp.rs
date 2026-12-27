// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Looped Pipeline-Parallel (PP4) stage capability trait & factory.

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, GraphCache, OnecatStream, Session};
use onecat_plan::{ModelConfig, ModelFamily, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::deepseek_v41::{DsparkDraftTicket, PP_RING_SLOTS};
use crate::glm_loop::{GLM_LOOP_PASS_B_GRAPH_BIT, GlmLoopPass, GlmLoopRank, GlmPipelineConfig};
use crate::{GraphCaptureDims, ModelRunner, StepInput};

/// Graph-key bit distinguishing Pass B (Cycle 1 / Coda) from Pass A on looped middle stages.
pub const LOOPED_PP_PASS_B_GRAPH_BIT: u64 = GLM_LOOP_PASS_B_GRAPH_BIT;

/// Pipeline-parallel topology and communicators for a looped PP stage rank.
pub type LoopedPpConfig = GlmPipelineConfig;

/// Segment of a looped pipeline-parallel forward graph executed in one pass.
pub type LoopedPpPass = GlmLoopPass;

/// Per-call CUDA execution context shared across looped PP stage operations.
#[derive(Clone, Copy)]
pub struct LoopedExecEnv<'a> {
    pub sess: &'a Session,
    pub tp_comm: Option<&'a Comm>,
    pub stream: OnecatStream,
}

/// Immutable per-stage topology and activation transfer sizing for a looped PP stage rank.
#[derive(Debug, Clone, Copy)]
pub struct LoopedPpStageInfo {
    pub pp_stage: usize,
    pub is_first_stage: bool,
    pub is_last_stage: bool,
    pub max_batch_cap: usize,
    pub recv_bytes_per_token: usize,
    pub send_bytes_per_token: usize,
    pub loop_bytes_per_token: usize,
    pub has_step_io_alt: bool,
}

impl LoopedPpStageInfo {
    #[inline]
    pub fn recv_nbytes(self, num_tokens: i32) -> usize {
        (num_tokens.max(0) as usize) * self.recv_bytes_per_token
    }
    #[inline]
    pub fn send_nbytes(self, num_tokens: i32) -> usize {
        (num_tokens.max(0) as usize) * self.send_bytes_per_token
    }
    #[inline]
    pub fn loop_nbytes(self, num_tokens: i32) -> usize {
        (num_tokens.max(0) as usize) * self.loop_bytes_per_token
    }
}

/// Shape descriptor for copying alternate Pass-B device metadata into main `step_io`.
#[derive(Debug, Clone, Copy)]
pub struct LoopedAltIoShape {
    pub bucket_batch: usize,
    pub actual_b: usize,
    pub verify_k: usize,
    pub max_blocks_per_seq: usize,
    pub same_shape: bool,
}

/// Inputs for committing accepted verify context and enqueueing the next speculative draft.
pub struct LoopedSpecVerifyCommit<'a> {
    pub input: &'a StepInput,
    pub verify_k: usize,
    pub accepted_counts: &'a [i32],
    pub accepted_tokens: &'a [i32],
    pub draft_k: usize,
    pub ctx_proj_ready: bool,
}

/// Model-agnostic capability interface for looped PP4 stage workers in `onecat-engine`.
pub trait LoopedPpStage: ModelRunner + Send {
    fn as_model_runner(&self) -> &dyn ModelRunner;
    fn as_model_runner_mut(&mut self) -> &mut dyn ModelRunner;
    fn stage_info(&self) -> LoopedPpStageInfo;

    fn forward_pass(
        &mut self,
        env: LoopedExecEnv<'_>,
        pass: LoopedPpPass,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
    ) -> Result<*const c_void>;
    fn prepare_verify_capture(
        &mut self,
        env: LoopedExecEnv<'_>,
        batch_size: usize,
        verify_k: usize,
    ) -> Result<GraphCaptureDims>;
    fn prepare_verify_replay(
        &mut self,
        env: LoopedExecEnv<'_>,
        input: &StepInput,
        bucket_batch: usize,
        verify_k: usize,
    ) -> Result<()>;
    fn verify_tokens_buf(&self) -> Option<&DeviceBuffer>;
    fn materialize_verify_logits(&self, env: LoopedExecEnv<'_>, num_tokens: i32) -> Result<()>;

    fn pp_recv_ring_ptrs(&self) -> ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize);
    fn pp_stage_recv_slot_to_graph(&self, slot: usize, n: i32, s: OnecatStream) -> Result<()>;
    fn pp_stage_graph_to_send_slot(&self, slot: usize, n: i32, s: OnecatStream) -> Result<bool>;
    fn pp_recv_ib_rank0(&self, num_tokens: i32, stream: OnecatStream) -> Result<()>;
    fn pp_broadcast_recv_tp(&self, comm: Option<&Comm>, n: i32, s: OnecatStream) -> Result<()>;
    fn pp_send_ib_rank0(&self, slot: Option<usize>, n: i32, s: OnecatStream) -> Result<()>;

    fn can_async_loop(&self, is_send: bool, num_tokens: i32) -> bool;
    fn pp_stage_loop_to_send_slot(&self, slot: usize, n: i32, s: OnecatStream) -> Result<bool>;
    fn pp_loop_send_ib_rank0(&self, slot: Option<usize>, n: i32, s: OnecatStream) -> Result<()>;
    fn pp_loop_recv_ib_rank0(&self, slot: Option<usize>, n: i32, s: OnecatStream) -> Result<bool>;
    fn pp_stage_loop_recv_slot_to_buf(&self, slot: usize, n: i32, s: OnecatStream) -> Result<()>;
    fn pp_loop_broadcast_tp(&self, comm: Option<&Comm>, n: i32, s: OnecatStream) -> Result<()>;

    fn prepare_step_io_alt(
        &mut self,
        input: &StepInput,
        bucket_batch: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<bool>;
    fn copy_step_io_alt_to_main(&mut self, sh: LoopedAltIoShape, s: OnecatStream) -> Result<bool>;

    fn copy_kv_blocks(&mut self, env: LoopedExecEnv<'_>, src: &[i32], dst: &[i32]) -> Result<()>;
    fn loop_topk_bank(&self, save: bool, bank: usize, n: i32, s: OnecatStream) -> Result<()>;

    fn set_spec_aux_capture(&mut self, enabled: bool);
    fn set_spec_draft_graph_buckets(&mut self, buckets: Vec<usize>);
    fn prepare_spec_draft_capture(&mut self, b: usize, k: usize, s: OnecatStream) -> Result<()>;
    fn forward_spec_draft(&self, env: LoopedExecEnv<'_>, b: usize, k: usize) -> Result<()>;
    fn commit_spec_prefill_and_draft(
        &mut self,
        env: LoopedExecEnv<'_>,
        graph_cache: &GraphCache,
        input: &StepInput,
        first_tokens: Option<&[i32]>,
        draft_k: usize,
    ) -> Result<Vec<i32>>;
    fn prepare_spec_ctx_proj(&mut self, env: LoopedExecEnv<'_>, num_tokens: i32) -> Result<bool>;
    fn commit_spec_ctx_and_enqueue_draft(
        &mut self,
        env: LoopedExecEnv<'_>,
        graph_cache: &GraphCache,
        commit: &LoopedSpecVerifyCommit<'_>,
    ) -> Result<Option<DsparkDraftTicket>>;
}

impl LoopedPpStage for GlmLoopRank {
    fn as_model_runner(&self) -> &dyn ModelRunner {
        self
    }
    fn as_model_runner_mut(&mut self) -> &mut dyn ModelRunner {
        self
    }
    fn stage_info(&self) -> LoopedPpStageInfo {
        LoopedPpStageInfo {
            pp_stage: self.pp_stage(),
            is_first_stage: self.is_first_stage(),
            is_last_stage: self.is_last_stage(),
            max_batch_cap: self.max_batch_cap(),
            recv_bytes_per_token: self.pp_recv_bytes_per_token(),
            send_bytes_per_token: self.pp_send_bytes_per_token(),
            loop_bytes_per_token: self.pp_loop_nbytes(1),
            has_step_io_alt: self.has_step_io_alt(),
        }
    }

    fn forward_pass(
        &mut self,
        env: LoopedExecEnv<'_>,
        pass: LoopedPpPass,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
    ) -> Result<*const c_void> {
        self.forward_pass(
            env.sess,
            env.tp_comm,
            pass,
            dims,
            logit_token_indices,
            env.stream,
        )
    }
    fn prepare_verify_capture(
        &mut self,
        env: LoopedExecEnv<'_>,
        batch_size: usize,
        verify_k: usize,
    ) -> Result<GraphCaptureDims> {
        self.prepare_verify_capture(env.sess, batch_size, verify_k, env.stream)
    }
    fn prepare_verify_replay(
        &mut self,
        env: LoopedExecEnv<'_>,
        input: &StepInput,
        bucket_batch: usize,
        verify_k: usize,
    ) -> Result<()> {
        self.prepare_verify_replay(env.sess, input, bucket_batch, verify_k, env.stream)
    }
    fn verify_tokens_buf(&self) -> Option<&DeviceBuffer> {
        self.verify_tokens_buf()
    }
    fn materialize_verify_logits(&self, env: LoopedExecEnv<'_>, num_tokens: i32) -> Result<()> {
        self.materialize_verify_logits_fp16(env.sess, num_tokens, env.stream)
    }

    fn pp_recv_ring_ptrs(&self) -> ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize) {
        self.pp_recv_ring_ptrs()
    }
    fn pp_stage_recv_slot_to_graph(&self, slot: usize, n: i32, s: OnecatStream) -> Result<()> {
        self.pp_stage_recv_slot_to_graph(slot, n, s)
    }
    fn pp_stage_graph_to_send_slot(&self, slot: usize, n: i32, s: OnecatStream) -> Result<bool> {
        self.pp_stage_graph_to_send_slot(slot, n, s)
    }
    fn pp_recv_ib_rank0(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        self.pp_recv_ib_rank0(num_tokens, stream)
    }
    fn pp_broadcast_recv_tp(&self, comm: Option<&Comm>, n: i32, s: OnecatStream) -> Result<()> {
        self.pp_broadcast_recv_tp(comm, n, s)
    }
    fn pp_send_ib_rank0(&self, slot: Option<usize>, n: i32, s: OnecatStream) -> Result<()> {
        match slot {
            Some(slot) => self.pp_send_ib_rank0_slot(slot, n, s),
            None => self.pp_send_ib_rank0_direct(n, s),
        }
    }

    fn can_async_loop(&self, is_send: bool, num_tokens: i32) -> bool {
        if is_send {
            self.can_async_loop_send(num_tokens)
        } else {
            self.can_async_loop_recv(num_tokens)
        }
    }
    fn pp_stage_loop_to_send_slot(&self, slot: usize, n: i32, s: OnecatStream) -> Result<bool> {
        self.pp_stage_loop_to_send_slot(slot, n, s)
    }
    fn pp_loop_send_ib_rank0(&self, slot: Option<usize>, n: i32, s: OnecatStream) -> Result<()> {
        match slot {
            Some(slot) => self.pp_loop_send_ib_rank0_slot(slot, n, s),
            None => self.pp_loop_send_ib_rank0(n, s),
        }
    }
    fn pp_loop_recv_ib_rank0(&self, slot: Option<usize>, n: i32, s: OnecatStream) -> Result<bool> {
        match slot {
            Some(slot) => self.pp_loop_recv_ib_rank0_slot(slot, n, s),
            None => self.pp_loop_recv_ib_rank0(n, s).map(|()| true),
        }
    }
    fn pp_stage_loop_recv_slot_to_buf(&self, slot: usize, n: i32, s: OnecatStream) -> Result<()> {
        self.pp_stage_loop_recv_slot_to_buf(slot, n, s)
    }
    fn pp_loop_broadcast_tp(&self, comm: Option<&Comm>, n: i32, s: OnecatStream) -> Result<()> {
        self.pp_loop_broadcast_tp(comm, n, s)
    }

    fn prepare_step_io_alt(
        &mut self,
        input: &StepInput,
        bucket_batch: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        self.prepare_step_io_alt(input, bucket_batch, verify_k, stream)
    }
    fn copy_step_io_alt_to_main(&mut self, sh: LoopedAltIoShape, s: OnecatStream) -> Result<bool> {
        self.copy_step_io_alt_to_main(
            sh.bucket_batch,
            sh.actual_b,
            sh.verify_k,
            sh.max_blocks_per_seq,
            sh.same_shape,
            s,
        )
    }

    fn copy_kv_blocks(&mut self, env: LoopedExecEnv<'_>, src: &[i32], dst: &[i32]) -> Result<()> {
        self.copy_kv_blocks(env.tp_comm, src, dst, env.stream)
    }
    fn loop_topk_bank(&self, save: bool, bank: usize, n: i32, s: OnecatStream) -> Result<()> {
        if save {
            self.save_loop_topk_bank(bank, n, s)
        } else {
            self.load_loop_topk_bank(bank, n, s)
        }
    }

    fn set_spec_aux_capture(&mut self, enabled: bool) {
        self.dflash2_set_aux_capture(enabled);
    }
    fn set_spec_draft_graph_buckets(&mut self, buckets: Vec<usize>) {
        self.set_dflash2_graph_buckets(buckets);
    }
    fn prepare_spec_draft_capture(&mut self, b: usize, k: usize, s: OnecatStream) -> Result<()> {
        self.prepare_dflash2_draft_capture(b, k, s)
    }
    fn forward_spec_draft(&self, env: LoopedExecEnv<'_>, b: usize, k: usize) -> Result<()> {
        self.forward_dflash2_draft_captured(env.sess, env.tp_comm, b, k, env.stream)
    }
    fn commit_spec_prefill_and_draft(
        &mut self,
        env: LoopedExecEnv<'_>,
        graph_cache: &GraphCache,
        input: &StepInput,
        first_tokens: Option<&[i32]>,
        draft_k: usize,
    ) -> Result<Vec<i32>> {
        self.dflash2_commit_prefill_and_draft(
            env.sess,
            env.tp_comm,
            graph_cache,
            input,
            first_tokens,
            draft_k,
            env.stream,
        )
    }
    fn prepare_spec_ctx_proj(&mut self, env: LoopedExecEnv<'_>, num_tokens: i32) -> Result<bool> {
        self.dflash2_prepare_ctx_proj(env.sess, env.tp_comm, num_tokens, env.stream)
    }
    fn commit_spec_ctx_and_enqueue_draft(
        &mut self,
        env: LoopedExecEnv<'_>,
        graph_cache: &GraphCache,
        commit: &LoopedSpecVerifyCommit<'_>,
    ) -> Result<Option<DsparkDraftTicket>> {
        self.dflash2_commit_ctx_and_enqueue_draft(
            env.sess,
            env.tp_comm,
            graph_cache,
            commit.input,
            commit.verify_k,
            commit.accepted_counts,
            commit.accepted_tokens,
            commit.draft_k,
            commit.ctx_proj_ready,
            env.stream,
        )
    }
}

/// Initializes a looped PP stage rank behind the model-agnostic [`LoopedPpStage`] trait.
pub fn init_looped_pp_stage(
    sess: &Session,
    arena: WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    pp_cfg: Option<LoopedPpConfig>,
) -> Result<Box<dyn LoopedPpStage>> {
    match model_cfg.family {
        ModelFamily::GlmLoop => {
            let external_io = pp_cfg.is_some();
            let mut runner = GlmLoopRank::new_with_pp(sess, arena, model_cfg, plan, rank, pp_cfg)?;
            if external_io {
                runner.set_pp_external_io(true);
            }
            Ok(Box::new(runner))
        }
        other => bail!("looped PP stage is not supported for model family {other:?}"),
    }
}
