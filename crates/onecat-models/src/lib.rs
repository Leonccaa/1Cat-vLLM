// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Model abstractions, LinearWeight dispatch, and ModelRunner trait.

pub mod blocks;
pub mod deepseek_v41;
mod draft_trees;
pub mod gemma4;
pub mod glm_loop;
pub mod inkling2;
mod linear_weight;
pub mod llama_qwen;
pub mod looped_pp;
pub mod mistral5;
pub mod muse_glimmer;
mod pipeline_stage;
pub use pipeline_stage::{
    PP_ASYNC_MAX_TOKENS, PP_RING_SLOTS, PipelineStage, PipelineStageConfig, PipelineStageVisitor,
    StageBuilder, StageSpeculator, handover_ring_slot_bytes, visit_pipeline_stage,
};
#[cfg(test)]
mod pipeline_stage_tests;
pub mod qwen35_dense;
pub mod qwen4_moe;
pub mod recipe;
mod runner_io;

use std::sync::{Barrier, atomic::AtomicBool};
use std::{ffi::c_void, path::Path};

use anyhow::{Result, bail};
use onecat_ops::{Comm, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session};
use onecat_plan::{AccelerationProfile, ModelConfig, ModelFamily, SM70ExecutionPlan};
use onecat_weights::WeightArena;

pub use blocks::{
    CANCEL_PACER_MIN_TOKENS, ForwardOutcome, LayerCancelPacer, PoolingStrategy, SpecGpuTiming,
    StepCancelContext, StepCancelGate, decode_f32_base64, encode_f32_base64, pool_and_normalize,
};
pub use deepseek_v41::{DeepseekV41Rank, DraftTicket};
pub use draft_trees::DraftTrees;
pub use gemma4::Gemma4Rank;
pub use glm_loop::GlmLoopRank;
pub use inkling2::Inkling2Rank;
pub use linear_weight::LinearWeight;
pub use llama_qwen::LlamaQwenRank;
pub use looped_pp::{
    LOOPED_PP_PASS_B_GRAPH_BIT, LoopedAltIoShape, LoopedExecEnv, LoopedPpConfig, LoopedPpPass,
    LoopedPpStage, LoopedPpStageInfo, LoopedSpecVerifyCommit, init_looped_pp_stage,
};
pub use mistral5::Mistral5Rank;
pub use muse_glimmer::MuseGlimmerRank;
pub use qwen4_moe::{PleWarmupSnapshot, Qwen4MoeRank, ple_warmup_status};
pub use qwen35_dense::Qwen35DenseRank;
pub use recipe::{AttentionKind, MacroBlockDesc, ModelRecipe, ResidualKind, SpecDraftKind};
pub use runner_io::{
    DraftSamplingSpec, DraftTopKDist, GraphCaptureDims, LoraAdapterSummary, MtpRoundInput,
    MtpSyncInput, PrefillLaneChunkInput, PrefillLaneRunner, StepInput, VisionStepInput,
};

/// CUDA Graph bucket key bases for MTP draft, target verify, and MTP post-verify sync.
pub const MTP_DRAFT_GRAPH_BASE: u64 = 0x10000;
pub const MTP_VERIFY_GRAPH_BASE: u64 = 0x20000;
pub const MTP_SYNC_GRAPH_BASE: u64 = 0x30000;
/// The MTP draft whose tokens are drawn on the GPU under each request's sampling parameters.
pub const MTP_SAMPLED_DRAFT_GRAPH_BASE: u64 = 0x40000;

/// Two-dimensional CUDA Graph cache key for `(bucket_size, k)` speculative tiers.
/// Keeps `base + bucket_size` for `k == max_k` and separates secondary tiers `k < max_k`
/// inside each phase's `0x10000`-key range (`k <= 7`, `bucket_size <= 255`).
#[inline]
pub const fn spec_graph_key(base: u64, bucket_size: usize, k: usize, max_k: usize) -> u64 {
    if k == max_k {
        base + bucket_size as u64
    } else {
        base + ((k as u64) << 8) + bucket_size as u64
    }
}

/// Per-rank costs of storing one local body and both DCP owners' indices.
pub struct RamStripeLayout {
    pub body_bytes: usize,
    pub index_bytes: usize,
    pub active_registered_bytes: usize,
}

/// Common per-rank model execution interface used by `onecat-engine`.
pub trait ModelRunner: Send {
    /// Copies host step metadata into fixed device buffers and zeroes any newly allocated GDN slots.
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Executes the full model forward pass on `stream` (capturable inside CUDA Graph for pure decode).
    /// Returns the device pointer to FP16 logits `[num_seqs, vocab_size]` on rank 0 (null on other ranks).
    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void>;

    /// Executes a non-graph forward pass with optional cooperative inter-layer cancellation pacing.
    /// Returns `Ok(ForwardOutcome::Aborted)` when every sequence in the step was cancelled and
    /// remaining decoder layers + LM-head were skipped cleanly across all TP ranks in lockstep.
    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        _cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let ptr = self.forward_prepared(sess, comm, dims, logit_token_indices, stream)?;
        Ok(ForwardOutcome::Completed(ptr))
    }

    /// Prepares fixed dummy metadata for capturing a CUDA Graph decode bucket `bucket_size`.
    fn prepare_graph_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims>;

    /// Prepares real decode inputs padded up to `bucket_size` into the exact fixed device buffers
    /// referenced by the captured CUDA Graph (padding sequences safely target reserved dummy slots!).
    fn prepare_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Device pointer to FP16 logits `[bucket_size_or_num_seqs, local_or_full_vocab]` on rank 0 (or all ranks when sharded).
    fn logits_ptr(&self) -> *const c_void;

    /// Whether `lm_head.weight` is vocab-sharded across TP ranks.
    fn lm_head_is_sharded(&self) -> bool {
        false
    }

    /// Completes deterministic greedy argmax over the already-computed logits on `stream`,
    /// writing `[num_rows]` global token IDs into `out_token_ids` (replicated on all ranks when sharded or MTP active).
    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Gathers full `[num_rows, vocab_size]` FP16 logits for non-greedy sampling.
    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void>;

    /// Maximum rows per chunk supported by [`Self::gather_full_logits_range`].
    fn lm_head_max_full_logit_rows(&self) -> usize {
        1
    }

    /// Gathers full `[num_rows, vocab_size]` FP16 logits starting at `row_start`.
    fn gather_full_logits_range(
        &self,
        _comm: Option<&Comm>,
        _row_start: usize,
        _num_rows: usize,
        _stream: OnecatStream,
    ) -> Result<*const c_void> {
        Ok(self.logits_ptr())
    }

    /// Maximum `max_kv_len` valid for captured decode CUDA Graphs.
    fn graph_max_kv_len(&self) -> i32;

    /// Number of usable KV blocks available to the scheduler (excluding the reserved dummy block).
    fn usable_kv_blocks(&self) -> usize;

    /// GPU L1 hot KV capacity (virtual blocks) for zero-overhead Fast Path scheduling.
    /// Equals `usable_kv_blocks()` unless Active Sparse Host KV overflow is enabled.
    fn l1_hot_kv_blocks(&self) -> usize {
        self.usable_kv_blocks()
    }

    /// Cap sparse prefill splits by the common L1 budget, measured in virtual blocks.
    fn limit_tiered_prefill(&mut self, _blocks: usize) {}

    fn ram_stripe_layout(&self) -> Option<RamStripeLayout> {
        None
    }

    /// Switch copy offsets only after the engine has allocated shared segments.
    fn enable_ram_stripes(&mut self) {}

    /// Pinned RAM already allocated to the active KV pool on this rank.
    fn active_kv_host_bytes(&self) -> usize {
        0
    }

    /// Number of usable GDN recurrent state slots (excluding reserved dummy & prefix-snapshot slots).
    fn usable_gdn_slots(&self) -> usize;

    /// Number of dedicated GDN prefix-cache snapshot slots `[gdn_prefix_slot_start() .. total)`.
    fn num_gdn_prefix_slots(&self) -> usize {
        0
    }

    /// Starting physical slot index of dedicated GDN prefix-cache snapshot slots.
    fn gdn_prefix_slot_start(&self) -> i32 {
        (self.usable_gdn_slots() + 1) as i32
    }

    /// Restores recurrent states from dedicated prefix-snapshot slots `(src_prefix, dst_active_log)`
    /// via async D2D copies BEFORE a step prepares/executes.
    fn restore_gdn_states(&mut self, _copies: &[(i32, i32)], _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    /// Called once the passes of prompt step `input` are launched, with the prompt tokens that most
    /// likely follow those of its first sequence: time to prepare host data for them while the GPU
    /// works. The next step may still bring other tokens.
    fn prepare_ahead(&mut self, _input: &StepInput, _next: &[i32]) -> Result<()> {
        Ok(())
    }

    /// Saves recurrent states from active slots into dedicated prefix-snapshot slots
    /// `(src_active_log, dst_prefix)` via async D2D copies AFTER forward completes.
    fn save_gdn_states(&mut self, _copies: &[(i32, i32)], _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    /// Runtime override for `max_rows_after_saved_state` (tokens a prefill chunk may run past an
    /// inline `split_saves` checkpoint). `None` inherits `ModelFamily::max_rows_after_saved_state`.
    fn max_rows_after_saved_state(&self) -> Option<usize> {
        None
    }

    /// Makes the next forward pass copy recurrent states into prefix slots on its way: for each
    /// `(active slot, prefix slot, rows)`, in the order of their rows, the state as it stands after
    /// the first `rows` tokens of `input`. Called after `prepare_step(input)`, only for families whose
    /// `max_rows_after_saved_state` is not 0.
    fn plan_split_saves(&mut self, _saves: &[(i32, i32, i32)], _input: &StepInput) -> Result<()> {
        anyhow::bail!("this model cannot save its state inside a pass")
    }

    /// Whether [`Self::save_gdn_states`] alone captures a complete, self-contained recurrent
    /// prefix checkpoint at any block-aligned decode boundary (enabling rolling decode-frontier
    /// prefix caching across turns without extra prefill-only draft/ring syncs).
    #[inline]
    fn supports_decode_frontier_checkpoints(&self) -> bool {
        false
    }

    /// Saves the state snapshot of `src_active` as it stood at `token_count` into `dst_prefix`,
    /// for each `(src_active, dst_prefix, token_count)`, before those slots are released.
    ///
    /// - Sliding-window families (`MuseGlimmer`) override this to slice the ring tail at `token_count`.
    /// - Recurrent families reporting [`Self::supports_decode_frontier_checkpoints`] delegate
    ///   directly to [`Self::save_gdn_states`].
    fn save_state_tails(&mut self, saves: &[(i32, i32, i32)], stream: OnecatStream) -> Result<()> {
        if saves.is_empty() || !self.supports_decode_frontier_checkpoints() {
            return Ok(());
        }
        let pairs: Vec<(i32, i32)> = saves.iter().map(|&(src, dst, _)| (src, dst)).collect();
        self.save_gdn_states(&pairs, stream)
    }

    /// Releases physical recurrent-state slots owned by finished, cancelled, or preempted
    /// logical active slots back to the decoupled physical GDN pool.
    fn release_gdn_slots(&mut self, _slots: &[i32]) {}

    /// Active acceleration profile resolved for this model runner.
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        None
    }

    /// Whether MTP speculative decoding is active (plan enabled AND `mtp.*` weights loaded).
    fn has_mtp(&self) -> bool {
        false
    }

    /// Whether this runner actually loaded an executable vision tower / multimodal embedder.
    fn has_vision_tower(&self) -> bool {
        false
    }

    /// Bytes currently retained in lazy runtime vision scratch buffers (used to avoid double-counting
    /// the post-KV vision headroom when gating lazy CUDA Graph capture).
    fn vision_workspace_retained_bytes(&self) -> usize {
        0
    }

    /// Pre-encodes uncached images into the runner's `VisionEmbedCache` while idle.
    fn warm_vision_cache(
        &mut self,
        _sess: &Session,
        _vision_inputs: &[VisionStepInput],
        _stream: OnecatStream,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Number of speculative MTP draft tokens per round (0 when disabled).
    fn mtp_steps(&self) -> usize {
        0
    }

    /// Maximum batch size supported by MTP speculative decoding.
    fn mtp_max_batch(&self) -> usize {
        0
    }

    /// Can any speculative round replay its graphs on this communicator?
    /// All ranks must agree before starting a collective capture.
    fn can_replay_mtp_graphs(&self, _comm: Option<&Comm>) -> bool {
        true
    }

    /// Discrete speculative draft widths (`k`, sorted descending starting with `mtp_steps()`)
    /// eligible for multi-tier Zero-Eager CUDA Graph capture.
    fn spec_capture_widths(&self) -> Vec<usize> {
        let k = self.mtp_steps();
        if k > 0 { vec![k] } else { Vec::new() }
    }

    /// Optional per-bucket override for Track B (`spec_dynamic == true`) speculative draft widths.
    /// Defaults to [`Self::spec_capture_widths`]; families whose decode-to-verify crossover drops
    /// at higher concurrency (e.g. `MuseGlimmer`: `C<=4 -> K=7`, `C=8 -> K=4`, `C>=16 -> K=3/2`)
    /// can return narrower sorted-descending tiers for larger buckets without model-name checks
    /// in `onecat-engine`. Track A (`spec_dynamic == false`) always keeps `[mtp_steps()]`.
    fn spec_capture_widths_for_bucket(&self, _bucket_size: usize) -> Vec<usize> {
        self.spec_capture_widths()
    }

    /// Selects the active draft width `k` for subsequent `prepare_mtp_*_capture` and
    /// `forward_mtp_*_prepared` calls during multi-tier CUDA Graph warmup.
    fn set_mtp_capture_width(&mut self, _k: usize) {}

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP draft capture not supported by this model runner")
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP draft forward not supported by this model runner")
    }

    /// Whether a draft of `bucket_size` rows can be sampled on the GPU. Its graph is then
    /// captured beside the greedy one, after the same `prepare_mtp_draft_capture`.
    fn has_sampled_mtp_draft(&self, _bucket_size: usize) -> bool {
        false
    }

    fn forward_sampled_mtp_draft_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("sampled MTP draft not supported by this model runner")
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP verify capture not supported by this model runner")
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP verify forward not supported by this model runner")
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP sync capture not supported by this model runner")
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP sync forward not supported by this model runner")
    }

    /// Restore before and snapshot after the draft consumes the target's prefill taps.
    fn draft_prefix_sync(
        &self,
        _input: &StepInput,
        _copies: &[(i32, i32)],
        _restore: bool,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Populates MTP KV cache after a target prefill chunk and saves `m_{L-1}` + `draft_0`
    /// for every sequence that finished prefill on this step.
    fn mtp_prefill_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _input: &StepInput,
        _sampled_tokens: &[i32],
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Runs `K-1` MTP draft steps + 1 Target Verify step (`B*(K+1)` tokens with `out_state_slots`),
    /// returning `(draft_tokens [B*K], verify_tokens [B*(K+1)])` after a single stream sync.
    fn execute_mtp_round(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        _round: &MtpRoundInput,
        _bucket_size: Option<usize>,
        _stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        bail!("MTP speculative round not supported by this model runner")
    }

    /// Runs post-verify MTP Sync (`B*(K+1)` tokens) to overwrite MTP KV slots with true target
    /// hidden states and save the next round's `(m_{L'}, draft_0)` asynchronously on `stream`.
    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        _sync: &MtpSyncInput,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP post-verify sync not supported by this model runner")
    }

    /// Returns `true` when the immediately preceding `execute_mtp_round` already launched
    /// post-verify MTP/DFlash2 sync on GPU so `execute_mtp_sync` only needs host-side GDN
    /// acceptance commit and can be piggybacked onto the next `WorkerCmd::MtpRound`.
    fn mtp_sync_launched_in_round(&self) -> bool {
        false
    }

    /// Runs the post-verify sync of a sampled round as soon as this rank knows the verdict, so the
    /// coordinator's own sync for that round has nothing left to do. A runner without support does
    /// nothing here and syncs on the coordinator's word.
    fn launch_mtp_sync_in_round(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        _sync: &MtpSyncInput,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// The trees of the last round's drafts, once, if it checked trees and not chains.
    fn take_draft_trees(&mut self) -> Option<DraftTrees> {
        None
    }

    /// Consumes the sparse draft distribution `q` recorded during the immediately preceding
    /// stochastic `execute_mtp_round` call (if any) for exact Leviathan rejection sampling.
    fn take_last_draft_dist(&mut self) -> Option<DraftTopKDist> {
        None
    }

    /// Enables or disables optional zero-extra-sync CUDA Event stage timing for speculative rounds.
    fn set_spec_gpu_timing(&mut self, _enabled: bool) {}

    /// Consumes the pure-GPU speculative round timing recorded during the most recent
    /// `execute_mtp_round` call (called after host readback sync; never forces extra sync).
    fn finish_spec_gpu_timing(&mut self) -> Option<blocks::SpecGpuTiming> {
        None
    }

    /// Contiguous host bytes required to serialize one physical KV block across all layers
    /// for L2 pinned CPU RAM HiCache DMA transfers (`0` when unsupported by this runner).
    fn kv_host_bytes_per_block(&self) -> usize {
        0
    }

    /// Asynchronously evicts one L1 GPU KV block into a caller-owned pinned host buffer on
    /// `dma_stream` and records `done_event`.
    fn evict_kv_block_to_host_async(
        &self,
        _block_id: usize,
        _dst_host_buf: HostMutPtr,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Asynchronously prefetches one L2 CPU KV block from a pinned host buffer into L1 GPU
    /// `block_id` on `dma_stream` and records `done_event`.
    fn prefetch_kv_block_from_host_async(
        &self,
        _src_host_buf: HostPtr,
        _block_id: usize,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Lazily initializes GPU `page_first` staging buffers for batched L2 HiCache DMA.
    fn init_hicache_packer(&mut self, _sess: &Session, _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    /// Batched `page_first` L1->L2 eviction across `ops` (`(block_id, dst_host_buf)`).
    fn evict_kv_blocks_batch_to_host_async(
        &self,
        ops: &[(usize, HostMutPtr)],
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let mut total = 0usize;
        for &(block_id, dst) in ops {
            total += self.evict_kv_block_to_host_async(block_id, dst, dma_stream, done_event)?;
        }
        Ok(total)
    }

    /// Batched `page_first` L2->L1 prefetch across `ops` (`(src_host_buf, block_id)`).
    fn prefetch_kv_blocks_batch_from_host_async(
        &self,
        ops: &[(HostPtr, usize)],
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let mut total = 0usize;
        for &(src, block_id) in ops {
            total +=
                self.prefetch_kv_block_from_host_async(src, block_id, dma_stream, done_event)?;
        }
        Ok(total)
    }

    /// Syncs dirty block generations and toggles Active Sparse Host KV overflow mode.
    fn sync_tiered_kv_state(
        &mut self,
        _sess: &Session,
        _dirty_generations: &[(i32, u64)],
        _overflow_active: bool,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Whether Active Sparse Host KV overflow is currently engaged (selects overflow graph bit).
    fn tiered_kv_overflow_active(&self) -> bool {
        false
    }

    /// Contiguous host bytes required to serialize one hybrid GDN checkpoint slot for L2 HiCache
    /// (`0` on pure-attention models without GDN recurrent state).
    fn gdn_host_bytes_per_slot(&self) -> usize {
        0
    }

    /// Asynchronously evicts one GPU GDN checkpoint slot into a pinned host buffer on `dma_stream`.
    fn evict_gdn_slot_to_host_async(
        &self,
        _slot: usize,
        _dst_host_buf: HostMutPtr,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Asynchronously restores one GPU GDN checkpoint slot from a pinned host buffer on `dma_stream`.
    fn prefetch_gdn_slot_from_host_async(
        &self,
        _src_host_buf: HostPtr,
        _slot: usize,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Whether this model runner natively extracts last-layer hidden-state embeddings.
    fn supports_embeddings(&self) -> bool {
        false
    }

    /// Executes one backbone-only forward pass (no LM head) for `step`, which `prepare_step` has
    /// taken in, using caller-managed temporary KV/state slots and returns `[step.num_tokens * hidden_size]` FP32 final
    /// normalized hidden states on rank 0 (empty `Some(Vec::new())` on rank > 0, or `Ok(None)`
    /// when unsupported).
    fn embed_step(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _step: &StepInput,
        _stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Extracts a pooled, L2-normalized embedding vector for `token_ids` on `stream`.
    /// Returns `Ok(None)` when the runner does not implement native hidden-state embedding extraction.
    fn embed_tokens(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _token_ids: &[i32],
        _pooling: PoolingStrategy,
        _dimensions: Option<usize>,
        _stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Whether this model runner supports dynamic multi-tenant LoRA adapters (`lora_bgmv_add_fp16`).
    fn supports_lora(&self) -> bool {
        false
    }

    /// Hot-loads a HuggingFace PEFT LoRA adapter directory onto this rank and returns its
    /// deterministic adapter slot metadata (`slot_id >= 0`).
    fn load_lora_adapter(
        &mut self,
        _sess: &Session,
        _name: &str,
        _adapter_dir: &Path,
        _stream: OnecatStream,
    ) -> Result<LoraAdapterSummary> {
        bail!("lora_unsupported: dynamic LoRA is not supported by this model runner")
    }

    /// Unloads a loaded LoRA adapter by name, freeing its slot for future reuse.
    /// Returns `Ok(true)` if removed or `Ok(false)` if not found.
    fn unload_lora_adapter(&mut self, _name: &str) -> Result<bool> {
        bail!("lora_unsupported: dynamic LoRA is not supported by this model runner")
    }

    /// Lists all currently loaded LoRA adapters sorted by slot ID.
    fn list_lora_adapters(&self) -> Vec<LoraAdapterSummary> {
        Vec::new()
    }

    /// Optional eager collective warmup (e.g. Qwen4 TP4 `HcPeerPool` P2P allocation) called once
    /// in lockstep across all TP ranks at boot/wake BEFORE any concurrent Prefill Lane runs.
    fn warmup_comm(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Optional collective warmup with explicit TP lockstep around driver allocations and copies.
    /// Other model families retain their existing warmup behavior.
    fn warmup_comm_lockstep(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
        _barrier: &Barrier,
        _abort: &AtomicBool,
    ) -> Result<()> {
        self.warmup_comm(sess, comm, stream)
    }

    /// Creates a concurrent Same-GPU Mini-PD `PrefillLaneRunner` sharing this rank's read-only
    /// weights and disjoint-slot KV/GDN arenas while allocating private scratch sized for
    /// `max_chunk_tokens` (`<= plan.prefill_lane.chunk_full`).
    /// Returns `Ok(None)` when this model family does not support Prefill Lane offload.
    fn create_prefill_lane_runner(
        &self,
        _lane_sess: &Session,
        _max_chunk_tokens: usize,
        _stream: OnecatStream,
    ) -> Result<Option<Box<dyn PrefillLaneRunner>>> {
        Ok(None)
    }
}

/// Starts optional rank-local sidecar prefetch (e.g., PLE n-gram page-cache warm-up)
/// prior to `WeightArena::load_rank` so host I/O overlaps with `.1cw` H2D loading.
/// `pinned_later`: host RAM the engine pins after the weights (`HostKvPlan::total_host_ram_bytes`).
pub fn start_rank_sidecar_prefetch(
    model_cfg: &ModelConfig,
    pack_dir: &Path,
    rank: usize,
    pinned_later: u64,
) {
    if rank == 0 && model_cfg.family == ModelFamily::Qwen4Moe {
        qwen4_moe::start_ple_prefetch_for_pack_dir(pack_dir, pinned_later);
    }
}

/// Which tensors of the weight arena the model copies while it loads and then gives back.
pub fn tensors_freed_after_load(model_cfg: &ModelConfig) -> fn(&str) -> bool {
    match model_cfg.family {
        ModelFamily::Mistral5 => mistral5::is_fused_at_load,
        _ => |_| false,
    }
}

/// Which replicated tensors the ranks may keep one copy of together: the blocks of a picture encoder
/// that copies each of them before it runs (`onecat_vision::VisionTower`).
pub fn tensors_kept_once(model_cfg: &ModelConfig) -> fn(&str) -> bool {
    match model_cfg.family {
        ModelFamily::Qwen4Moe | ModelFamily::Qwen35Dense => onecat_vision::is_tower_block_tensor,
        _ => |_| false,
    }
}

/// Instantiates the right rank model runner for the resolved `SM70ExecutionPlan`.
pub fn build_model_runner(
    sess: &Session,
    arena: WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
) -> Result<Box<dyn ModelRunner>> {
    match model_cfg.family {
        ModelFamily::Qwen35Dense => {
            if model_cfg.num_gdn_layers() == 0 {
                let runner = LlamaQwenRank::new(sess, arena, model_cfg, plan, rank)?;
                Ok(Box::new(runner))
            } else {
                let runner = Qwen35DenseRank::new(sess, arena, model_cfg, plan, rank)?;
                Ok(Box::new(runner))
            }
        }
        ModelFamily::Inkling2 => {
            let runner = Inkling2Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Qwen4Moe => {
            let runner = Qwen4MoeRank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::DeepseekV41 => {
            let runner = DeepseekV41Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::GlmLoop => {
            let runner = GlmLoopRank::new_with_pp(sess, arena, model_cfg, plan, rank, None)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Gemma4 => {
            let runner = Gemma4Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Mistral5 => {
            let runner = Mistral5Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::MuseGlimmer => {
            let runner = MuseGlimmerRank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
    }
}
